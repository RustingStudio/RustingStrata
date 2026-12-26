//! SparkV1.1 uses a single CUDA stream. The host supplies embeddings and
//! sparse memory rows. Only the final token needs the tied vocabulary head.
use super::*;
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg, sys,
};
use std::{collections::HashMap, sync::Arc};

pub(crate) const BATCH: usize = 512;
type Ptr = u64;
struct Storage {
    stream: Arc<CudaStream>,
    buffers: Vec<CudaSlice<f32>>,
}
impl Storage {
    fn keep(&mut self, buf: CudaSlice<f32>) -> Ptr {
        let p = buf.device_ptr(&self.stream).0;
        self.buffers.push(buf);
        p
    }
    fn alloc(&mut self, n: usize) -> Result<Ptr> {
        Ok(self.keep(self.stream.alloc_zeros(n)?))
    }
    fn upload(&mut self, x: &[f32]) -> Result<Ptr> {
        Ok(self.keep(self.stream.clone_htod(x)?))
    }
    fn stack(&mut self, ms: &[&Matrix]) -> Result<Ptr> {
        let mut data = Vec::new();
        for m in ms {
            data.extend_from_slice(&m.data);
        }
        self.upload(&data)
    }
}
enum Mix {
    Delta {
        qkv: Ptr,
        conv: Ptr,
        decay: Ptr,
        write: Ptr,
        bias: Ptr,
        scale: Ptr,
        down: Ptr,
        up: Ptr,
        norm: Ptr,
    },
    Mla {
        q: Ptr,
        kv: Ptr,
        norm: Ptr,
        rope: Ptr,
        kb: Ptr,
        vb: Ptr,
    },
    Window {
        q: Ptr,
        k: Ptr,
        v: Ptr,
    },
}
struct Layer {
    mix: Mix,
    output: Ptr,
    attn_norm: Ptr,
    ffn_norm: Ptr,
    gate: Ptr,
    up: Ptr,
    down: Ptr,
}
impl Layer {
    fn new(s: &mut Storage, b: &Block) -> Result<Self> {
        let (mix, out) = match &b.mixer {
            Mixer::Delta(d) => (
                Mix::Delta {
                    qkv: s.stack(&[&d.q, &d.k, &d.v])?,
                    conv: s.upload(&d.conv.data)?,
                    decay: s.upload(&d.decay.data)?,
                    write: s.upload(&d.write.data)?,
                    bias: s.upload(&d.bias)?,
                    scale: s.upload(&d.scale)?,
                    down: s.upload(&d.down.data)?,
                    up: s.upload(&d.up.data)?,
                    norm: s.upload(&d.norm)?,
                },
                &d.output,
            ),
            Mixer::Mla(m) => (
                Mix::Mla {
                    q: s.upload(&m.q.data)?,
                    kv: s.upload(&m.kv.data)?,
                    norm: s.upload(&m.norm)?,
                    rope: s.upload(&m.rope.data)?,
                    kb: s.upload(&m.kb.data)?,
                    vb: s.upload(&m.vb.data)?,
                },
                &m.output,
            ),
            Mixer::Attention(a) => (
                Mix::Window {
                    q: s.upload(&a.q.data)?,
                    k: s.upload(&a.k.data)?,
                    v: s.upload(&a.v.data)?,
                },
                &a.output,
            ),
        };
        Ok(Self {
            mix,
            output: s.upload(&out.data)?,
            attn_norm: s.upload(&b.attn_norm)?,
            ffn_norm: s.upload(&b.ffn_norm)?,
            gate: s.upload(&b.shared.gate.data)?,
            up: s.upload(&b.shared.up.data)?,
            down: s.upload(&b.shared.down.data)?,
        })
    }
}
struct Fuse {
    key: Ptr,
    value: Ptr,
    kb: Ptr,
    vb: Ptr,
    qn: Ptr,
    kn: Ptr,
}
pub(crate) struct Gpu {
    storage: Storage,
    kernels: HashMap<&'static str, CudaFunction>,
    layers: Vec<Layer>,
    fusion: Vec<Fuse>,
    cache: Vec<Ptr>,
    ctx: usize,
    router: Ptr,
    threshold: f32,
    norm: Ptr,
    embedding: Ptr,
    input: CudaSlice<f32>,
    logits: CudaSlice<f32>,
    saved: Ptr,
    gate: Ptr,
    tmp: Ptr,
    a: Ptr,
    b: Ptr,
    c: Ptr,
    d: Ptr,
}

// All addresses belong to storage, input or logits, live until the stream's
// last use. Dimensions are fixed by the validated spark11 configuration.
macro_rules! run {
    ($g:expr,$name:literal,$gx:expr,$gy:expr,$threads:expr,$($arg:expr),+ $(,)?)=>{{
        let mut launch=$g.storage.stream.launch_builder(&$g.kernels[$name]);
        $(let arg=$arg;launch.arg(&arg);)+
        unsafe {launch.launch(LaunchConfig{grid_dim:($gx as u32,$gy as u32,1),block_dim:($threads as u32,1,1),shared_mem_bytes:0})}.context($name)?;
    }}
}

impl Gpu {
    pub(crate) fn new(m: &Spark, device: usize) -> Result<Self> {
        ensure!(unsafe { sys::is_culib_present() }, "no NVIDIA driver");
        let ctx = CudaContext::new(device)?;
        let cc = ctx.compute_capability()?;
        let arch = format!("sm_{}{}", cc.0, cc.1);
        let module = ctx.load_module(crate::cuda::ptx(include_str!("kernels.cu"), &arch, cc)?)?;
        let mut kernels = HashMap::new();
        for name in [
            "mv",
            "mm",
            "spark_norm",
            "residual",
            "swiglu",
            "route",
            "fuse",
            "conv",
            "history",
            "delta",
            "delta_gate",
            "rope",
            "attention",
            "merge",
        ] {
            kernels.insert(name, module.load_function(name)?);
        }
        let mut s = Storage {
            stream: ctx.new_stream()?,
            buffers: Vec::new(),
        };
        let layers = m
            .blocks
            .iter()
            .map(|b| Layer::new(&mut s, b))
            .collect::<Result<Vec<_>>>()?;
        let mut fusion = Vec::new();
        for f in &m.fusion {
            fusion.push(Fuse {
                key: s.upload(&f.key.data)?,
                value: s.upload(&f.value.data)?,
                kb: s.upload(&f.kbias)?,
                vb: s.upload(&f.vbias)?,
                qn: s.upload(&f.qn)?,
                kn: s.upload(&f.kn)?,
            });
        }
        let mut cache = Vec::new();
        for i in SCHEDULE11 {
            cache.push(s.alloc(match layers[i].mix {
                Mix::Delta { .. } => 512 * 64 + 1024 * (BATCH + 3),
                Mix::Mla { .. } => m.ctx * (256 + 512 + 64),
                Mix::Window { .. } => m.ctx * 256,
            })?);
        }
        Ok(Self {
            layers,
            fusion,
            cache,
            ctx: m.ctx,
            kernels,
            router: s.upload(&m.routers[1])?,
            threshold: m.thresholds[0],
            norm: s.upload(&m.norm)?,
            embedding: s.upload(&m.embedding.data)?,
            input: s.stream.alloc_zeros(BATCH * 640)?,
            logits: s.stream.alloc_zeros(16384)?,
            saved: s.alloc(BATCH * 512)?,
            gate: s.alloc(BATCH)?,
            tmp: s.alloc(BATCH * 512)?,
            a: s.alloc(BATCH * 2208)?,
            b: s.alloc(BATCH * 2208)?,
            c: s.alloc(BATCH * 512)?,
            d: s.alloc(BATCH * 512)?,
            storage: s,
        })
    }
    fn linear(&self, w: Ptr, x: Ptr, y: Ptr, k: i32, m: i32, n: i32) -> Result<()> {
        if n < 8 || m < 32 {
            run!(self, "mv", (m + 3) / 4, n, 128, w, x, y, k, m);
        } else {
            debug_assert_eq!(m % 32, 0);
            run!(self, "mm", m / 32, (n + 31) / 32, 64, w, x, y, k, m, n);
        }
        Ok(())
    }
    fn block(&self, i: usize, x: Ptr, pos: i32, n: i32) -> Result<()> {
        let layer = &self.layers[SCHEDULE11[i]];
        let cache = self.cache[i];
        let (a, b, c, d, tmp) = (self.a, self.b, self.c, self.d, self.tmp);
        let mode = (7..11).contains(&i) as i32;
        run!(self, "spark_norm", n, 1, 512, x, layer.attn_norm, tmp);
        // Single-query attention needs more parallelism than 4 or 8 heads.
        // Scratch b is free after projecting K/V. At most 8*64*130 floats.
        let attend = |k: Ptr, v: Ptr, rot: Ptr, mla: bool| -> Result<()> {
            let heads = if mla { 4 } else { 8 };
            let parts = if n == 1 && pos >= 256 {
                if mla && pos >= 2048 { 64 } else { 16 }
            } else {
                1
            };
            let dst = if parts == 1 { d } else { b };
            run!(
                self,
                "attention",
                n,
                heads * parts,
                256,
                a,
                k,
                v,
                rot,
                dst,
                pos,
                mla as i32,
                parts
            );
            if parts > 1 {
                run!(self, "merge", heads, 1, 512 / heads, b, d, parts);
            }
            Ok(())
        };
        match layer.mix {
            Mix::Delta {
                qkv,
                conv,
                decay,
                write,
                bias,
                scale,
                down,
                up,
                norm,
            } => {
                let raw = cache + 512 * 64 * 4;
                self.linear(qkv, tmp, raw + 3 * 1024 * 4, 512, 1024, n)?;
                run!(self, "conv", n, 16, 64, raw, conv, a);
                run!(self, "history", 1, 1, 1024, raw, n);
                self.linear(decay, tmp, b, 512, 4, n)?;
                self.linear(write, tmp, c, 512, 4, n)?;
                run!(
                    self, "delta", 128, 1, 128, a, b, c, bias, scale, cache, d, n
                );
                self.linear(down, tmp, a, 512, 32, n)?;
                self.linear(up, a, b, 32, 512, n)?;
                run!(self, "delta_gate", 4 * n, 1, 128, d, b, norm);
            }
            Mix::Mla {
                q,
                kv,
                norm,
                rope,
                kb,
                vb,
            } => {
                let v = cache + self.ctx as u64 * 256 * 4;
                let rot = v + self.ctx as u64 * 512 * 4;
                let p = pos as u64 * 4;
                self.linear(q, tmp, a, 512, 512, n)?;
                run!(self, "rope", n, 4, 32, a, pos, 512, 64);
                self.linear(kv, tmp, b, 512, 128, n)?;
                run!(self, "spark_norm", n, 1, 128, b, norm, b);
                self.linear(kb, b, cache + p * 256, 128, 256, n)?;
                self.linear(vb, b, v + p * 512, 128, 512, n)?;
                self.linear(rope, tmp, rot + p * 64, 512, 64, n)?;
                run!(self, "rope", n, 1, 32, rot + p * 64, pos, 64, 0);
                attend(cache, v, rot, true)?;
            }
            Mix::Window { q, k, v } => {
                let values = cache + self.ctx as u64 * 128 * 4;
                let p = pos as u64 * 128 * 4;
                self.linear(q, tmp, a, 512, 512, n)?;
                self.linear(k, tmp, cache + p, 512, 128, n)?;
                self.linear(v, tmp, values + p, 512, 128, n)?;
                run!(self, "rope", n, 8, 32, a, pos, 512, 0);
                run!(self, "rope", n, 2, 32, cache + p, pos, 128, 0);
                attend(cache, values, cache, false)?;
            }
        }
        self.linear(layer.output, d, a, 512, 512, n)?;
        run!(self, "residual", n, 1, 512, x, a, self.gate, mode);
        run!(self, "spark_norm", n, 1, 512, x, layer.ffn_norm, tmp);
        self.linear(layer.gate, tmp, a, 512, 2208, n)?;
        self.linear(layer.up, tmp, b, 512, 2208, n)?;
        run!(self, "swiglu", n * 23, 1, 96, a, b);
        self.linear(layer.down, a, c, 2208, 512, n)?;
        run!(self, "residual", n, 1, 512, x, c, self.gate, mode);
        Ok(())
    }
    pub(crate) fn forward(&mut self, input: &[f32], pos: usize, last: bool) -> Result<Vec<f32>> {
        let n = (input.len() / 640) as i32;
        ensure!(
            input.len() == 640 * n as usize
                && (1..=BATCH as i32).contains(&n)
                && pos + n as usize <= self.ctx,
            "invalid Spark batch"
        );
        let st = &self.storage.stream;
        st.memcpy_htod(input, &mut self.input)?;
        let mut x = self.input.device_ptr(st).0;
        let mem = x + n as u64 * 512 * 4;
        for i in 0..14 {
            if pos == 0 && matches!(self.layers[SCHEDULE11[i]].mix, Mix::Delta { .. }) {
                unsafe {
                    cudarc::driver::result::memset_d8_async(
                        self.cache[i],
                        0,
                        (512 * 64 + 3 * 1024) * 4,
                        st.cu_stream(),
                    )?
                };
            }
            if i == 7 {
                run!(
                    self,
                    "route",
                    n,
                    1,
                    512,
                    x,
                    self.router,
                    self.threshold,
                    self.gate,
                    self.saved
                );
            }
            if matches!(i, 1 | 3 | 7) {
                let f = &self.fusion[(i != 1) as usize];
                self.linear(f.key, mem, self.a, 128, 512, n)?;
                self.linear(f.value, mem, self.b, 128, 512, n)?;
                run!(
                    self,
                    "fuse",
                    n,
                    1,
                    512,
                    x,
                    self.a,
                    self.b,
                    f.kb,
                    f.vb,
                    f.qn,
                    f.kn,
                    self.gate,
                    (i == 7) as i32
                );
            }
            self.block(i, x, pos as i32, n)?;
            if i == 10 {
                run!(self, "residual", n, 1, 512, self.saved, x, self.gate, 2);
                x = self.saved;
            }
        }
        if !last {
            st.synchronize()?;
            return Ok(Vec::new());
        }
        run!(
            self,
            "spark_norm",
            1,
            1,
            512,
            x + (n - 1) as u64 * 512 * 4,
            self.norm,
            self.tmp
        );
        self.linear(
            self.embedding,
            self.tmp,
            self.logits.device_ptr(st).0,
            512,
            16384,
            1,
        )?;
        let logits = st.clone_dtoh(&self.logits)?;
        st.synchronize()?;
        ensure!(
            logits.iter().all(|v| v.is_finite()),
            "nonfinite Spark logits"
        );
        Ok(logits)
    }
}
