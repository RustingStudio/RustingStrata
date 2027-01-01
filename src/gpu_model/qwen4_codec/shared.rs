//! Direct two-pass QSA over a global code and five pair bands.
use super::*;

const G: usize = 256;
const B: usize = 768;
const W: usize = PLANES * WIDTH;
const DEC: usize = 4 * W * (1 + G + B);
pub(super) const SIZE: usize = DEC + 4 * (W * (G + B) + 5 * G * B);
const TILE: usize = 1024;
const CELLS: usize = 2052;

pub(super) fn packing_reserve(pos: usize) -> usize {
    // All weights, the global and first residual bands, two projection
    // tiles, the initial reply buffers, and room for the BLAS workspace.
    SIZE + (pos - SINKS - TAIL) * (G + B) / 2
        + TILE * (WIDTH + B) * 4
        + (SINKS + TAIL + 256) * ROW * PLANES
        + (128 << 20)
}

pub(in crate::gpu_model) struct Direct {
    fold: Kernel,
    phases: Kernel,
    angles: Buf,
    scores: Kernel,
    softmax: Kernel,
    pool: Kernel,
    merge: Kernel,
    output: Kernel,
    append: Kernel,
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

struct Encoder<'a> {
    input: Input,
    keep: Kernel,
    project: Projector<'a>,
    center: Kernel,
    pack: Kernel,
    unpack: Kernel,
    weights: Buf,
    x: Buf,
    z: Buf,
}

impl Encoder<'_> {
    fn encode(
        &self,
        g: &dyn Backend,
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
                    g,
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
                    g,
                    center,
                    rows,
                    2,
                    256,
                    src[p].addr(),
                    mean + (p * WIDTH * 4) as u64,
                    self.x.addr(),
                    start as i32,
                    (p % 2 == 0) as i32,
                    self.input.mode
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
                g,
                pack,
                rows,
                1,
                rank / 2,
                self.z.addr(),
                out.addr(),
                start as i32,
                (rank / 2) as u32
            );
        }
        Ok(())
    }
}

impl Direct {
    pub(super) fn compact(model: &mut GpuModel<'_>, data: &[u8], input: Input) -> Result<Self> {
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
        let module = Program::new(g)?;
        let base = model.pos - TAIL;
        let weights = g.alloc(DEC)?;
        g.put(&data[..DEC], &weights, 0)?;
        let enc = Encoder {
            input,
            keep: module.load_function("shared_keep")?,
            project: match &module {
                Program::Cuda(stream, _) => Projector::Cuda(CudaBlas::new(stream.clone())?),
                Program::Vulkan => Projector::Vulkan(g.vulkan_device().unwrap()),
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
                let b = g.alloc((TAIL + SINKS + (model.ctx - model.pos).min(256)) * ROW)?;
                launch!(
                    enc,
                    g,
                    keep,
                    SINKS + TAIL,
                    2,
                    256,
                    raw.addr(),
                    b.addr(),
                    base as u32,
                    input.mode
                );
                exact.push(b);
                src.push(std::mem::replace(raw, empty.clone()));
            }
        }
        enc.encode(g, &src, weights.addr(), &global, None, base, &global)?;
        for pair in 0..5 {
            let out = g.alloc((base - SINKS) * B / 2)?;
            enc.encode(g, &src, weights.addr(), &global, Some(pair), base, &out)?;
            bands.push(out);
            g.sync()?;
            src[4 * pair..4 * pair + 4].fill(empty.clone());
            g.sync_freed()?;
        }
        drop(enc);
        g.sync_freed()?;
        Self::new(g, &module, weights, global, bands, exact, base, heads)
    }

    fn new(
        g: &dyn Backend,
        module: &Program,
        weights: Buf,
        global: Buf,
        bands: Vec<Buf>,
        exact: Vec<Buf>,
        base: usize,
        heads: usize,
    ) -> Result<Self> {
        Ok(Self {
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
        g: &dyn Backend,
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
        let groups = match &self.fold {
            Kernel::Cuda(..) => 2 * (heads / 2).div_ceil(4),
            Kernel::Vulkan(_) => heads,
        };
        let pairs = match &self.scores {
            Kernel::Cuda(..) => 2 * (heads / 2).div_ceil(2),
            Kernel::Vulkan(_) => heads,
        };
        let band = self.bands[i / 2].addr();
        let ek = self.exact[2 * i].addr();
        let ev = self.exact[2 * i + 1].addr();
        let mk = self.weights.addr() + (2 * i * WIDTH * 4) as u64;
        let wk = self.weights.addr() + ((W + 2 * i * WIDTH * 1024) * 4) as u64;
        launch!(self, g, append, 2, 1, 256, k, ek, step, self.base);
        launch!(self, g, append, 2, 1, 256, v, ev, step, self.base);
        launch!(
            self,
            g,
            fold,
            128,
            groups,
            256,
            q,
            wk,
            self.query.addr(),
            self.heads
        );
        launch!(
            self,
            g,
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
            g,
            scores,
            CELLS.div_ceil(8),
            pairs,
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
        launch!(
            self,
            g,
            softmax,
            heads,
            1,
            256,
            self.logits.addr(),
            sel,
            step
        );
        launch!(
            self,
            g,
            pool,
            17,
            pairs,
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
            g,
            merge,
            6,
            heads,
            256,
            self.parts.addr(),
            self.pooled.addr()
        );
        launch!(
            self,
            g,
            output,
            32,
            groups,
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
    check_attention(&crate::cuda::Gpu::new(0)?)
}

#[test]
#[ignore = "requires Vulkan"]
fn vulkan_packed_attention_matches_explicit_rows() -> Result<()> {
    check_attention(&crate::vulkan::Vk::new(0)?)
}
#[cfg(test)]
fn check_inputs(g: &dyn Backend, module: &Program) -> Result<()> {
    struct Read {
        keep: Kernel,
        center: Kernel,
    }
    let read = Read {
        keep: module.load_function("shared_keep")?,
        center: module.load_function("shared_center")?,
    };
    let zero = g.alloc(WIDTH * 4)?;
    g.put(&[0f32; WIDTH], &zero, 0)?;
    for mode in 0u32..=2 {
        // Six positions, skip position 4 when retaining the suffix.
        let mut bytes = vec![];
        let mut expected = vec![];
        for head in 0..12 {
            let swap = head % 3 == 0;
            let values = if swap {
                [0x3e00u16, 0xbc00]
            } else {
                [0xbc00, 0x3e00]
            };
            let half = values.repeat(128);
            expected.extend_from_slice(&half);
            match mode {
                0 => bytes.extend(half.iter().flat_map(|x| x.to_le_bytes())),
                1 => bytes.extend(if swap { [3u8, 254] } else { [254u8, 3] }.repeat(128)),
                _ => bytes.extend([if swap { 0x6b } else { 0xb6 }; 128]),
            }
            if mode != 0 {
                bytes.extend([0u8, 0x38].repeat(8)); // 0.5 per 32 values
            }
        }
        let src = g.alloc(bytes.len())?;
        g.put(&bytes, &src, 0)?;
        let exact = g.alloc(5 * ROW)?;
        let tile = g.alloc(2 * WIDTH * 4)?;
        launch!(
            read,
            g,
            keep,
            5,
            2,
            256,
            src.addr(),
            exact.addr(),
            5u32,
            mode
        );
        launch!(
            read,
            g,
            center,
            2,
            2,
            256,
            src.addr(),
            zero.addr(),
            tile.addr(),
            4i32,
            0i32,
            mode
        );
        let got = g.get::<u16>(&exact, 0, 5 * WIDTH)?;
        assert_eq!(&got[..4 * WIDTH], &expected[..4 * WIDTH]);
        assert_eq!(&got[4 * WIDTH..], &expected[5 * WIDTH..]);
        let got = g.get::<f32>(&tile, 0, 2 * WIDTH)?;
        for (&value, &bits) in got.iter().zip(&expected[4 * WIDTH..]) {
            assert_eq!(value, if bits == 0xbc00 { -1.0 } else { 1.5 });
        }
    }
    Ok(())
}

#[cfg(test)]
fn check_attention(g: &dyn Backend) -> Result<()> {
    let module = Program::new(g)?;
    check_inputs(g, &module)?;
    let upload = |x: &[f32]| -> Result<Buf> {
        let b = g.alloc(x.len() * 4)?;
        g.put(x, &b, 0)?;
        Ok(b)
    };
    let mut w = vec![0f32; W + 2 * WIDTH * 1024];
    // Five heads per KV group exercises both full and partial CUDA tiles.
    const HEADS: usize = 10;
    let mut q = vec![0f32; HEADS * 256];
    for h in 0..HEADS {
        q[h * 256] = (h + 1) as f32;
    }
    for j in [0, 256] {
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
        upload(&w)?,
        global,
        vec![local],
        vec![exact.clone(), exact],
        6,
        HEADS,
    )?;
    let step = g.alloc(8)?;
    g.put(&[7i32, 0], &step, 0)?;
    let q = upload(&q)?;
    let gate = upload(&[0.; HEADS * 512])?;
    let cur = upload(&[1.; 512])?;
    let out = g.alloc(HEADS * 256 * 4)?;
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
            g,
            3,
            q.addr(),
            cur.addr(),
            cur.addr(),
            gate.addr(),
            out.addr(),
            step.addr(),
            sel.addr(),
            2053,
            HEADS,
        )?;
        let got = g.get::<f32>(&out, 0, HEADS * 256)?;
        // Explicit K,V for cells 4 and 5, plus exact zeros and the current (1,1).
        for h in 0..HEADS {
            let scale = (h + 1) as f32 / 16.;
            let a = ((0.5 + 0.5 * 4f32.cos()) * scale).exp() * repeats;
            let b = ((-0.5 + 0.5 * 5f32.cos()) * scale).exp() * repeats;
            let expected = 0.5 * (9. * a - 5. * b + scale.exp()) / (a + b + zeros + scale.exp());
            let actual = got[h * 256];
            assert!(
                (actual - expected).abs() < 1e-5,
                "head {h}: {actual} vs {expected}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn vulkan_projects_partial_tile_and_accumulates() -> Result<()> {
    let g = crate::vulkan::Vk::new(0)?;
    let project = Projector::Vulkan(&g);
    let g: &dyn Backend = &g;
    let (n, k, m) = (35, 32, 64);
    let x = g.alloc(n * k * 4)?;
    let w = g.alloc(k * m * 4)?;
    let y = g.alloc(n * m * 4)?;
    let rows: Vec<f32> = (0..n * k).map(|i| (i % 71) as f32).collect();
    let weights: Vec<f32> = (0..k * m)
        .map(|i| if i / m == i % k { 2. } else { 0. })
        .collect();
    g.put(&rows, &x, 0)?;
    g.put(&weights, &w, 0)?;
    for add in [false, true] {
        project.matmul(w.addr(), x.addr(), y.addr(), n, k, m, add)?;
        let result = g.get::<f32>(&y, 0, n * m)?;
        for (i, &v) in result.iter().enumerate() {
            assert_eq!(v, rows[i / m * k + i % k] * if add { 4. } else { 2. });
        }
    }
    Ok(())
}
