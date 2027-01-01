//! Direct two-pass QSA over a global code and five pair bands.
use super::*;

const G: usize = 256;
const B: usize = 768;
const W: usize = PLANES * WIDTH;
const DEC: usize = 4 * W * (1 + G + B);
pub(super) const SIZE: usize = DEC + 4 * (W * (G + B) + 5 * G * B);
const TILE: usize = 1024;
const CELLS: usize = 2052;

pub(in crate::gpu_model) struct Direct {
    stream: Arc<CudaStream>,
    fold: CudaFunction,
    phases: CudaFunction,
    angles: Buf,
    scores: CudaFunction,
    softmax: CudaFunction,
    pool: CudaFunction,
    merge: CudaFunction,
    output: CudaFunction,
    append: CudaFunction,
    weights: Buf,
    global: Buf,
    bands: Vec<Buf>,
    exact: Vec<Buf>,
    query: Buf,
    logits: Buf,
    parts: Buf,
    pooled: Buf,
    base: i32,
    heads: i32,
}

struct Encoder {
    stream: Arc<CudaStream>,
    project: Projector,
    center: CudaFunction,
    pack: CudaFunction,
    unpack: CudaFunction,
    weights: Buf,
    x: Buf,
    z: Buf,
}

impl Encoder {
    fn encode(
        &self,
        src: &[Buf],
        mean: u64,
        global: &Buf,
        band: Option<usize>,
        base: usize,
        out: &Buf,
    ) -> Result<()> {
        let rank = if band.is_some() { B } else { G };
        let first = band.unwrap_or(0) * 4;
        let count = if band.is_some() { 4 } else { PLANES };
        for start in (SINKS..base).step_by(TILE) {
            let rows = TILE.min(base - start);
            if let Some(pair) = band {
                launch!(
                    self,
                    unpack,
                    rows,
                    1,
                    128,
                    global.addr(),
                    self.x.addr(),
                    start as i32
                );
                let corr = self.weights.addr() + (4 * (W * (G + B) + pair * G * B)) as u64;
                self.project
                    .project(corr, self.x.addr(), self.z.addr(), rows, G, B)?;
            }
            for p in first..first + count {
                launch!(
                    self,
                    center,
                    rows,
                    2,
                    256,
                    src[p].addr(),
                    mean + (p * WIDTH * 4) as u64,
                    self.x.addr(),
                    start as i32,
                    (p % 2 == 0) as i32
                );
                let offset = if band.is_some() {
                    W * G + p * WIDTH * B
                } else {
                    p * WIDTH * G
                };
                self.project.matmul(
                    self.weights.addr() + (4 * offset) as u64,
                    self.x.addr(),
                    self.z.addr(),
                    rows,
                    WIDTH,
                    rank,
                    p != 0 || band.is_some(),
                )?;
            }
            launch!(
                self,
                pack,
                rows,
                1,
                rank / 2,
                self.z.addr(),
                out.addr(),
                start as i32
            );
        }
        Ok(())
    }
}

impl Direct {
    pub(super) fn compact(model: &mut GpuModel<'_>, data: &[u8]) -> Result<Self> {
        let c = &model.m.cfg;
        ensure!(
            c.q_gate
                && c.n_head > 0
                && c.n_head <= 128
                && c.n_head % 2 == 0
                && c.rope_base == 1e7
                && model.rope_offset == 0
                && !model.mrope
                && model.rows.is_empty(),
            "unsupported shared QSA geometry"
        );
        let heads = c.n_head;
        let g = &*model.gpu;
        let gpu = g.cuda_device().context("Q4SHR001 needs CUDA")?;
        let cc = gpu.ctx.compute_capability()?;
        let module = gpu.ctx.load_module(crate::cuda::ptx(
            include_str!("../../cuda/qwen4_shared.cu"),
            &format!("sm_{}{}", cc.0, cc.1),
            cc,
        )?)?;
        let stream = gpu.stream.clone();
        let base = model.pos - TAIL;
        let weights = g.alloc(DEC)?;
        g.put(&data[..DEC], &weights, 0)?;
        let enc = Encoder {
            stream: stream.clone(),
            project: Projector {
                blas: CudaBlas::new(stream.clone())?,
            },
            center: module.load_function("shared_center")?,
            pack: module.load_function("shared_pack")?,
            unpack: module.load_function("shared_global")?,
            weights: g.alloc(SIZE - DEC)?,
            x: g.alloc(TILE * WIDTH * 4)?,
            z: g.alloc(TILE * B * 4)?,
        };
        g.put(&data[DEC..], &enc.weights, 0)?;
        let global = g.alloc((base - SINKS) * G / 2)?;
        let mut exact = Vec::new();
        let mut src = Vec::new();
        let mut bands = Vec::new();
        // Detach the F16 planes. After encoding the global band each completed
        // pair releases its own four full-length planes before the next allocation.
        let empty = g.alloc(1)?;
        for il in LAYERS {
            let Mixer::Attn { kc, vc, .. } = &mut model.layers[il].mixer else {
                unreachable!()
            };
            for raw in [&mut kc[0], &mut vc[0]] {
                let b = g.alloc((TAIL + SINKS + (model.ctx - model.pos).min(128)) * ROW)?;
                g.dtod(raw, 0, &b, 0, SINKS * ROW)?;
                g.dtod(raw, base * ROW, &b, SINKS * ROW, TAIL * ROW)?;
                exact.push(b);
                src.push(std::mem::replace(raw, empty.clone()));
            }
        }
        enc.encode(&src, weights.addr(), &global, None, base, &global)?;
        for pair in 0..5 {
            let out = g.alloc((base - SINKS) * B / 2)?;
            enc.encode(&src, weights.addr(), &global, Some(pair), base, &out)?;
            bands.push(out);
            g.sync()?;
            src[4 * pair..4 * pair + 4].fill(empty.clone());
            g.sync_freed()?;
        }
        drop(enc);
        g.sync_freed()?;
        Self::new(
            g, &module, stream, weights, global, bands, exact, base, heads,
        )
    }

    fn new(
        g: &dyn Backend,
        module: &Arc<cudarc::driver::CudaModule>,
        stream: Arc<CudaStream>,
        weights: Buf,
        global: Buf,
        bands: Vec<Buf>,
        exact: Vec<Buf>,
        base: usize,
        heads: usize,
    ) -> Result<Self> {
        Ok(Self {
            stream,
            fold: module.load_function("shared_fold")?,
            phases: module.load_function("shared_phases")?,
            angles: g.alloc(CELLS * 32 * 8)?,
            scores: module.load_function("shared_scores")?,
            softmax: module.load_function("shared_softmax")?,
            pool: module.load_function("shared_pool")?,
            merge: module.load_function("shared_merge")?,
            output: module.load_function("shared_output")?,
            append: module.load_function("shared_append")?,
            weights,
            global,
            bands,
            exact,
            query: g.alloc(heads * 1024 * 4)?,
            logits: g.alloc(heads * CELLS * 4)?,
            parts: g.alloc(heads * 17 * 1281 * 4)?,
            pooled: g.alloc(heads * 1281 * 4)?,
            base: base as i32,
            heads: heads as i32,
        })
    }

    pub(in crate::gpu_model) fn attend(
        &self,
        il: usize,
        q: u64,
        k: u64,
        v: u64,
        gate: u64,
        out: u64,
        step: u64,
        sel: u64,
        sst: usize,
        heads: usize,
    ) -> Result<()> {
        ensure!(
            sst == CELLS + 1 && sel != 0 && heads == self.heads as usize,
            "unexpected QSA dimensions"
        );
        let i = LAYERS
            .iter()
            .position(|&x| x == il)
            .context("not a shared attention layer")?;
        let band = self.bands[i / 2].addr();
        let ek = self.exact[2 * i].addr();
        let ev = self.exact[2 * i + 1].addr();
        let mk = self.weights.addr() + (2 * i * WIDTH * 4) as u64;
        let wk = self.weights.addr() + ((W + 2 * i * WIDTH * 1024) * 4) as u64;
        launch!(self, append, 2, 1, 256, k, ek, step, self.base);
        launch!(self, append, 2, 1, 256, v, ev, step, self.base);
        launch!(
            self,
            fold,
            128,
            heads,
            256,
            q,
            wk,
            self.query.addr(),
            self.heads
        );
        launch!(
            self,
            phases,
            CELLS.div_ceil(8),
            1,
            256,
            sel,
            step,
            self.angles.addr(),
            self.base
        );
        launch!(
            self,
            scores,
            CELLS.div_ceil(8),
            heads,
            256,
            q,
            self.query.addr(),
            mk,
            self.global.addr(),
            band,
            ek,
            sel,
            step,
            self.angles.addr(),
            self.logits.addr(),
            self.base,
            self.heads
        );
        launch!(self, softmax, heads, 1, 256, self.logits.addr(), sel, step);
        launch!(
            self,
            pool,
            17,
            heads,
            256,
            self.logits.addr(),
            self.global.addr(),
            band,
            ev,
            sel,
            step,
            self.parts.addr(),
            self.base,
            self.heads
        );
        launch!(
            self,
            merge,
            6,
            heads,
            256,
            self.parts.addr(),
            self.pooled.addr()
        );
        launch!(
            self,
            output,
            32,
            heads,
            256,
            self.pooled.addr(),
            wk + (WIDTH * 1024 * 4) as u64,
            mk + (WIDTH * 4) as u64,
            gate,
            out,
            self.heads
        );
        Ok(())
    }
    /// Grow the exact suffix as tokens arrive, independent of the configured context.
    pub(super) fn reserve(&mut self, g: &dyn Backend, pos: usize, ctx: usize) -> Result<()> {
        let need = SINKS + pos - self.base as usize + 1;
        let old = self.exact[0].len() / ROW;
        if need > old {
            let capacity = (2 * old).min(SINKS + ctx - self.base as usize);
            ensure!(capacity >= need, "codec context exhausted");
            for buf in &mut self.exact {
                let b = g.alloc(capacity * ROW)?;
                g.dtod(buf, 0, &b, 0, buf.len())?;
                *buf = b;
            }
        }
        Ok(())
    }

    pub(super) fn bytes(&self) -> usize {
        let codes = self.global.len() + self.bands.iter().map(|b| b.len()).sum::<usize>();
        let exact = self.exact.iter().map(|b| b.len()).sum::<usize>();
        let scratch = 1
            + self.angles.len()
            + self.query.len()
            + self.logits.len()
            + self.parts.len()
            + self.pooled.len();
        let weights = self.weights.len();
        codes + exact + scratch + weights
    }
}

#[test]
#[ignore = "requires CUDA and NVRTC"]
fn packed_attention_matches_explicit_rows() -> Result<()> {
    let gpu = crate::cuda::Gpu::new(0)?;
    let g: &dyn Backend = &gpu;
    let cc = gpu.ctx.compute_capability()?;
    let module = gpu.ctx.load_module(crate::cuda::ptx(
        include_str!("../../cuda/qwen4_shared.cu"),
        &format!("sm_{}{}", cc.0, cc.1),
        cc,
    )?)?;
    let upload = |x: &[f32]| -> Result<Buf> {
        let b = g.alloc(x.len() * 4)?;
        g.put(x, &b, 0)?;
        Ok(b)
    };
    let mut w = vec![0f32; W + 2 * WIDTH * 1024];
    let mut q = vec![0f32; 512];
    for j in [0, 256] {
        q[j] = 16.;
        w[j] = 0.5;
        w[WIDTH + j] = 2.;
        w[W + j] = 0.1;
        w[W + 257 * WIDTH + j] = 0.2;
        w[W + WIDTH * 1024 + j * 1024 + 1] = 1.;
        w[W + WIDTH * 1024 + j * 1024 + 1023] = 2.;
    }
    let global = g.alloc(256)?;
    g.put(&[vec![0x87u8; 128], vec![0x78; 128]].concat(), &global, 0)?;
    let local = g.alloc(768)?;
    g.put(&[vec![0x97u8; 384], vec![0x68; 384]].concat(), &local, 0)?;
    let exact = g.alloc(6 * ROW)?;
    g.put(&vec![0u16; 6 * WIDTH], &exact, 0)?;
    let d = Direct::new(
        g,
        &module,
        gpu.stream.clone(),
        upload(&w)?,
        global,
        vec![local],
        vec![exact.clone(), exact],
        6,
        2,
    )?;
    let step = g.alloc(8)?;
    g.put(&[7i32, 0], &step, 0)?;
    let q = upload(&q)?;
    let gate = upload(&[0.; 1024])?;
    let cur = upload(&[1.; 512])?;
    let out = g.alloc(512 * 4)?;
    // Repeat the two coded cells to exercise all 17 reduction blocks.
    let mut full = vec![CELLS as i32, 1, 6, 7, 0];
    for _ in 0..1024 {
        full.extend([4, 5]);
    }
    for (selection, zeros, repeats) in [
        (vec![-1i32], 5., 1.),
        (vec![5, 1, 5, 4, 6, 7], 2., 1.),
        (full, 3., 1024.),
    ] {
        let sel = g.alloc(4 * selection.len())?;
        g.put(&selection, &sel, 0)?;
        d.attend(
            3,
            q.addr(),
            cur.addr(),
            cur.addr(),
            gate.addr(),
            out.addr(),
            step.addr(),
            sel.addr(),
            2053,
            2,
        )?;
        let got = g.get::<f32>(&out, 0, 512)?;
        // Explicit K,V for cells 4 and 5, plus exact zeros and the current (1,1).
        let a = (0.5 + 0.5 * 4f32.cos()).exp();
        let b = (-0.5 + 0.5 * 5f32.cos()).exp();
        let (a, b) = (a * repeats, b * repeats);
        let expected = 0.5 * (9. * a - 5. * b + 1f32.exp()) / (a + b + zeros + 1f32.exp());
        for i in [0, 256] {
            assert!((got[i] - expected).abs() < 1e-5, "{} vs {expected}", got[i]);
        }
    }
    Ok(())
}
