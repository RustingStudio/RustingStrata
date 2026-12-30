//! The Pixtral tower of NemoChonk Nano (`pixtral`) on the GPU, from the patches to the projector's rows. Up to 12,100 patches
//! see each other in every layer, so the products run on matrix cores in f16 with sums in f32, everything of an image stays on
//! the card, and the 3 GB of weights wait in host memory and come a layer at a time beside the kernels of the one before.
use super::*;
use crate::backend::Buf;
use anyhow::{Result, ensure};

/// Layers whose products also take what rounding their input to f16 drops, as those of the patch embedding do: the tower
/// amplifies noise of its start most. On three images the error against f32 was 2 to 90 times lower with 3 than with none, and
/// hardly lower with 5.
pub(super) const FINE: usize = 3;
/// The rows of a layer the FFN takes at a time (its middle is three times as wide as the rest): 2048 take 100 MB less for
/// the largest image, and 2 % longer.
const FFN_ROWS: usize = 4096;
/// The factor of that rest (`Backend::to_f16`).
const REST: f32 = 2048.0;
/// The last layer's gated middle goes up to about 4e4 (NemoChonk Nano), near the end of f16's range at 65504, and beyond it in
/// some images: it is kept smaller by this.
const SMALLER: f32 = 1.0 / 32.0;

/// A layer's weights as they lie in one buffer: names, columns, rows (of one of the names). Matrices with the same input
/// are one, their rows below each other. The norms are f32, the matrices f16.
fn layer_parts(d: usize, ff: usize) -> [(&'static [&'static str], usize, usize); 6] {
    [(&["ln1"], d, 1), (&["ln2"], d, 1), (&["attn_q", "attn_k", "attn_v"], d, d), (&["attn_out"], d, d), (&["ffn_gate", "ffn_up"], d, ff), (&["ffn_down"], ff, d)]
}

fn part_bytes((names, cols, rows): (&[&str], usize, usize)) -> usize { (if rows == 1 { 4 } else { 2 * rows * names.len() } * cols).next_multiple_of(256) }

fn layer_bytes(d: usize, ff: usize) -> usize { layer_parts(d, ff).into_iter().map(part_bytes).sum() }

/// The matrices `ws`, one below the other, as f16 times the power of two that brings their largest value to 2^14 .. 2^15, into
/// `to` (rows of `cols` halves, zeros past the matrices' own columns, column `j` from `col(j)`): the matrix cores work in f16,
/// and many weights are too small for it. BF16 values keep all their bits that way but for the smallest. Returns the factor that
/// undoes it.
fn lift(ws: &[Tensor], cols: usize, col: &(dyn Fn(usize) -> usize + Sync), to: &mut [u8]) -> f32 {
    use half::slice::HalfFloatSliceExt;
    let own = ws[0].cols;
    let row = |r: usize, f: &mut [f32]| ws[r / ws[0].rows].row(r % ws[0].rows, f);
    let rows = ws.len() * ws[0].rows;
    let top = (0..rows).into_par_iter().map_init(|| vec![0f32; own], |f, r| { row(r, f); f.iter().fold(0f32, |m, v| m.max(v.abs())) }).reduce(|| 0.0, f32::max);
    let k = if top > 0.0 && top.is_finite() { 2f32.powi(14 - top.log2().floor() as i32) } else { 1.0 };
    to[..2 * rows * cols].par_chunks_mut(2 * cols).enumerate().for_each_init(|| (vec![0f32; own], vec![0f32; cols], vec![half::f16::ZERO; cols]), |(f, g, h), (r, d)| {
        row(r, f);
        for j in 0..own { g[j] = f[col(j)] * k; }
        h.convert_from_f32_slice(g);
        for (d, v) in d.chunks_exact_mut(2).zip(h.iter()) { d.copy_from_slice(&v.to_le_bytes()); }
    });
    1.0 / k
}

/// The matrices outside the layers as the GPU takes them (rows, columns, f16 values, scale): patches, merger and the projector's
/// two.
pub(super) type Ends = [(usize, usize, Vec<u8>, f32); 4];

fn ends(proj: &VisionProjector) -> Result<&Ends> {
    if let Some(e) = proj.ends.get() { return Ok(e); }
    let c = proj.cfg();
    let (d, out, cell, pixels) = (c.n_embd, c.projection_dim, c.n_merge * c.n_merge, 3 * c.patch_size * c.patch_size);
    let ready = |name: &str, cols: usize, rows: usize, col: &(dyn Fn(usize) -> usize + Sync)| -> Result<(usize, usize, Vec<u8>, f32)> {
        let w = proj.model.tensor_as(name, Some(cols))?;
        ensure!(w.rows == rows, "vision: {name} has {} rows, not {rows}", w.rows);
        let wide = cols.next_multiple_of(64);
        let mut raw = vec![0u8; 2 * rows * wide];
        let scale = lift(&[w], wide, col, &mut raw);
        Ok((rows, wide, raw, scale))
    };
    // The merger's columns are (channel, dy, dx); on the GPU a block's rows follow one another, (dy, dx, channel).
    let e = [ready("v.patch_embd.weight", pixels, d, &|j| j)?, ready("mm.patch_merger.weight", d * cell, d, &|j| j % d * cell + j / d)?,
        ready("mm.1.weight", d, out, &|j| j)?, ready("mm.2.weight", out, out, &|j| j)?];
    Ok(proj.ends.get_or_init(|| e))
}

/// Write layer `il` to `to` as `layer_parts` has it; the scales of the parts come back.
fn stage_layer(model: &ClipModel, il: usize, d: usize, ff: usize, to: &mut [u8]) -> Result<[f32; 6]> {
    let (mut at, mut scales) = (0, [1.0; 6]);
    for (part, scale) in layer_parts(d, ff).into_iter().zip(&mut scales) {
        let (names, cols, rows) = part;
        let ws = names.iter().map(|name| {
            let t = model.tensor(&format!("v.blk.{il}.{name}.weight"))?;
            ensure!(t.cols == cols && t.rows == rows, "vision: {name} is {}x{}, not {cols}x{rows}", t.cols, t.rows);
            Ok(t)
        }).collect::<Result<Vec<_>>>()?;
        if rows == 1 { to[at..at + 4 * cols].copy_from_slice(f32_bytes(&ws[0].to_f32())); }
        else { *scale = lift(&ws, cols, &|j| j, &mut to[at..]); }
        at += part_bytes(part);
    }
    Ok(scales)
}

/// The layers' weights in host memory the card copies from in place, for the life of the projector: made from the file for each
/// image they take longer than a small image does on the card. `on` is the backend it belongs to.
pub(super) struct Home { on: usize, layers: Vec<(Place, [f32; 6])> }

/// A layer's bytes: memory of the backend (Vulkan), or pages of ours that it registered (HIP, CUDA).
enum Place { Mapped { _buf: Buf, at: usize }, Pages { at: usize, len: usize } }

const PAGE: usize = 4096;

fn backend_id(b: &dyn Backend) -> usize { b as *const dyn Backend as *const () as usize }

impl Place {
    fn at(&self) -> usize { match *self { Place::Mapped { at, .. } | Place::Pages { at, .. } => at } }

    fn new(b: &dyn Backend, bytes: usize) -> Result<Option<Place>> {
        if let Some((buf, at)) = b.alloc_host_mapped(bytes)? { return Ok(Some(Place::Mapped { _buf: buf, at: at as usize })); }
        let len = bytes.next_multiple_of(PAGE);
        let layout = std::alloc::Layout::from_size_align(len, PAGE)?;
        // SAFETY: the size is not zero.
        let at = unsafe { std::alloc::alloc_zeroed(layout) };
        if at.is_null() { return Ok(None); }
        // SAFETY: just allocated, zeroed.
        if b.pin_host_rw(unsafe { std::slice::from_raw_parts(at, len) }).unwrap_or(false) { return Ok(Some(Place::Pages { at: at as usize, len })); }
        // SAFETY: the same layout, and nobody else has it.
        unsafe { std::alloc::dealloc(at, layout) };
        Ok(None)
    }
}

impl Home {
    /// Give registered pages back to the driver, then free them.
    pub(super) fn release(&mut self, b: &dyn Backend) {
        if b.sync().is_err() { return; }
        for (place, _) in self.layers.drain(..) {
            if let Place::Pages { at, len } = place {
                b.unpin_host_at(at, len);
                // SAFETY: allocated in `Place::new` with this layout; no copy from it is queued (`sync`).
                unsafe { std::alloc::dealloc(at as *mut u8, std::alloc::Layout::from_size_align(len, PAGE).unwrap()) };
            }
        }
    }
}

impl Drop for Home {
    /// Registered pages whose backend cannot be reached stay: the driver may still use them.
    fn drop(&mut self) {
        if !self.layers.iter().any(|l| matches!(l.0, Place::Pages { .. })) { return; }
        let Ok(gpu) = GPU.try_lock() else { return };
        if let Some(b) = gpu.backend.as_ref().and_then(|b| b.as_deref()).filter(|b| backend_id(*b) == self.on) { self.release(b); }
    }
}

/// RAM that stays free beside a `Home`.
const RAM_LEFT: u64 = 3 << 30;

/// Read the layers into a `Home`; false where the backend has no such memory or there is no room for them.
fn settle(b: &dyn Backend, proj: &VisionProjector) -> Result<bool> {
    let c = proj.cfg();
    let mut home = proj.home.lock().unwrap_or_else(|e| e.into_inner());
    if home.as_ref().is_some_and(|h| h.on == backend_id(b)) { return Ok(true); }
    *home = None;
    let bytes = layer_bytes(c.n_embd, c.n_ff);
    if crate::memory::available_ram().is_some_and(|r| r < (bytes * c.n_layer) as u64 + RAM_LEFT) { return Ok(false); }
    let mut new = Home { on: backend_id(b), layers: Vec::with_capacity(c.n_layer) };
    for il in 0..c.n_layer {
        let staged = Place::new(b, bytes).and_then(|place| {
            let Some(place) = place else { return Ok(false) };
            // SAFETY: `bytes` long, just allocated, and nothing else knows of it yet.
            let to = unsafe { std::slice::from_raw_parts_mut(place.at() as *mut u8, bytes) };
            new.layers.push((place, [1.0; 6]));
            new.layers[il].1 = stage_layer(&proj.model, il, c.n_embd, c.n_ff, to)?;
            Ok(true)
        });
        if !matches!(staged, Ok(true)) { new.release(b); return staged; }
    }
    *home = Some(new);
    Ok(true)
}

/// Before the first image, after a model took the RAM it needs: the weights into a `Home`.
pub(super) fn prepare(proj: &VisionProjector) {
    static OFF: AtomicBool = AtomicBool::new(false);
    on_gpu(&OFF, |b| { if !fits(b, proj.cfg()) { return Ok(false); } ends(proj)?; settle(b, proj) });
}

/// The sizes the encoder's memory follows from.
struct Shape { n: usize, d: usize, ff: usize, hd: usize, pixels: usize }

impl Shape {
    fn of(c: &ClipConfig, n: usize) -> Shape { Shape { n, d: c.n_embd, ff: c.n_ff, hd: c.d_head, pixels: (3 * c.patch_size * c.patch_size).next_multiple_of(64) } }
    fn ffn_rows(&self) -> usize { FFN_ROWS.min(self.n) }
    /// Floats of a third of `y` (see `encode`): a row set of the tower, or the FFN's middle.
    fn third(&self) -> usize { self.n * self.d.max(self.pixels).max(if self.n > FFN_ROWS { 0 } else { self.ff }).max((self.ffn_rows() * self.ff).div_ceil(self.n)) }
    /// Bytes of each buffer of `encode`, in its order.
    fn buffers(&self) -> [usize; 9] {
        let (n, d) = (self.n, self.d);
        // a also takes K and V of the attention as f16, V in tiles of 64 keys.
        let layer = layer_bytes(d, self.ff);
        [4 * n * d, 4 * n * d + 128 * d, 12 * self.third(), 2 * n * d.max(self.pixels), 8 * self.ffn_rows() * self.ff, 4 * n * self.hd, layer, layer, 2 * d * self.pixels + 4 * (2 * d + 4096)]
            .map(|b| b.next_multiple_of(1 << 16))
    }
}

/// Whether `b` has the f16 kernels `encode` is made of.
pub(super) fn fits(b: &dyn Backend, c: &ClipConfig) -> bool { b.vit_x16_ok(c.d_head) }

/// The GPU memory `encode` works in for `n` patches; the steps of `pixtral::encode_steps` need less.
pub(super) fn room(c: &ClipConfig, n: usize) -> usize { Shape::of(c, n).buffers().iter().sum() }

/// Encode the image on `b`; `proj`'s rows without the line breaks come back.
pub(super) fn encode(b: &dyn Backend, proj: &VisionProjector, img: &PreprocessedImage) -> Result<Vec<f32>> {
    let (model, c) = (&proj.model, proj.cfg());
    let (p, d, hd, m, ff, out) = (c.patch_size, c.n_embd, c.d_head, c.n_merge, c.n_ff, c.projection_dim);
    let (w, h) = (img.width / p, img.height / p);
    let (n, bw, cell) = (w * h, w / m, m * m);
    let shape = Shape::of(c, n);
    let (pw, r, third) = (shape.pixels, shape.ffn_rows(), shape.third());
    ensure!(fits(b, c) && n <= 65535 && c.n_head * hd == d && d % 64 == 0 && ff % 512 == 0 && c.n_layer > 0 && out <= 4096 && n / cell * out <= n * d,
        "vision: {n} patches or the model's shape do not fit the GPU encoder");
    let start = std::time::Instant::now();
    // x: the tower's rows. a: their norm in f32 where that is needed, K and V in f16, what the attention adds. y: Q, K and V side by
    // side in f32, or its thirds: the attention's result and the FFN's middle; what the FFN adds; rests and second products.
    // x16: a product's input. gu: gate and input of the FFN side by side, and before it rests and second products.
    let sizes = shape.buffers();
    let block = b.alloc(sizes.iter().sum())?;
    let mut end = 0;
    let [x, a, y, x16, gu, tab, place0, place1, small] = sizes.map(|s| { end += s; block.view(end - s, s) });
    let (x, a, y, x16, gu, tab, places, small) = (x?.addr(), a?.addr(), y?.addr(), x16?.addr(), gu?.addr(), tab?, [place0?, place1?], small?);
    let (y1, y2, y3) = (y, y + 4 * third as u64, y + 8 * third as u64);

    let bytes = layer_bytes(d, ff);
    b.enable_stream_copy();
    let settled = settle(b, proj)?;
    let home = proj.home.lock().unwrap_or_else(|e| e.into_inner());
    let home = home.as_ref().filter(|_| settled);
    // Queue the copy of a layer from `st` into its place, after the kernels queued so far (the last reader of that place).
    let copy = |il: usize, st: usize| -> Result<()> {
        // SAFETY: `bytes` long: a layer of `home`, which stays locked and is never written again, or one of `stages` below, which
        // the staging thread gets back only after the copy ran.
        let from = unsafe { std::slice::from_raw_parts(st as *const u8, bytes) };
        b.copy_beside(&mut || b.htod(from, &places[il % 2], 0))
    };
    // The first layer comes while the host makes the patches ready.
    if let Some(h) = home { copy(0, h.layers[0].0.at())?; }

    // The patches are in the order of the merged blocks from the start, so a block's rows lie side by side for the merger:
    // patch t is (dx, dy) in block t / m^2; (column, row) of it.
    let at = |t: usize| ((t / cell % bw) * m + t % m, (t / cell / bw) * m + t / m % m);
    let mut patches = vec![0f32; n * pw];
    patches.par_chunks_mut(pw).enumerate().for_each(|(t, row)| {
        let (px, py) = at(t);
        for i in 0..p * p {
            let from = ((py * p + i / p) * img.width + px * p + i % p) * 3;
            for ch in 0..3 { row[i + ch * p * p] = img.rgb[from + ch]; }
        }
    });
    let plain = pixtral::angles(w, h, hd, c.rope_theta);
    let turns: Vec<f32> = (0..n).into_par_iter().flat_map_iter(|t| {
        let (px, py) = at(t);
        plain[(py * w + px) * hd / 2..][..hd / 2].iter().flat_map(|&(s, c)| [c, s])
    }).collect();

    let add = |x: u64, y: u64, n: usize| -> Result<()> {
        // Launches of at most 65535 workgroups of 256 (what every device takes).
        const STEP: usize = 65535 * 256;
        for i in (0..n).step_by(STEP) { b.add(x + 4 * i as u64, y + 4 * i as u64, STEP.min(n - i))?; }
        Ok(())
    };
    // y = W x for `n` rows side by side, x in f16. With `rest` (what x lost by that; room for a product's result, its floats) a
    // second product adds what the rest gives.
    let product = |w: &GpuTensor, n: usize, x: u64, y: u64, rest: Option<(u64, u64, usize)>| -> Result<()> {
        ensure!(b.gemm_x16_ok(w), "vision: this GPU has no product for {}x{} f16", w.rows, w.cols);
        b.gemm_x16(w, n, x, w.cols, y, w.rows)?;
        let Some((rest, part, room)) = rest else { return Ok(()) };
        let (low, step) = (w.clone().with_scale(w.scale / REST), room / w.rows);
        for i in (0..n).step_by(step) {
            let rows = step.min(n - i);
            b.gemm_x16(&low, rows, rest + (2 * i * w.cols) as u64, w.cols, part, w.rows)?;
            add(y + (4 * i * w.rows) as u64, part, rows * w.rows)?;
        }
        Ok(())
    };
    let matrix = |i: usize, buf: &Buf, at: &mut usize| -> Result<GpuTensor> {
        let (rows, cols, raw, scale) = &ends(proj)?[i];
        let v = buf.view(*at, raw.len())?;
        *at += raw.len().next_multiple_of(256);
        b.htod(raw, &v, 0)?;
        Ok(GpuTensor::new(GgmlType::F16, *rows, *cols, v).with_scale(*scale))
    };
    let vector = |name: &str, buf: &Buf, at: &mut usize| -> Result<Buf> {
        let f = model.to_f32(name)?;
        ensure!(f.len() == d, "vision: {name} has {} values, not {d}", f.len());
        let v = buf.view(*at, 4 * d)?;
        *at += 4 * d;
        b.htod(f32_bytes(&f), &v, 0)?;
        Ok(v)
    };

    let mut used = 0;
    let (embed, pre, last) = (matrix(0, &small, &mut used)?, vector("v.pre_ln.weight", &small, &mut used)?, vector("mm.input_norm.weight", &small, &mut used)?);
    let zero = small.view(used, 4 * out)?;
    b.memset(&zero)?;
    b.htod(f32_bytes(&turns), &tab, 0)?;
    b.htod(f32_bytes(&patches), &block.view((y - block.addr()) as usize, 4 * n * pw)?, 0)?;
    // Rests go to the start of gu, results of second products behind them.
    let in_gu = |rest: usize| (gu, gu + 2 * rest as u64, 2 * r * ff - rest.div_ceil(2));
    b.to_f16(y, x16, gu, n * pw)?;
    product(&embed, n, x16, a, Some(in_gu(n * pw)))?;
    b.rms_norm(a, d, pre.addr(), x, d, d, n, c.eps)?;

    // Without a home a thread makes the layers ready in plain memory, a few ahead.
    let mut stages: Vec<Vec<u8>> = if home.is_some() { vec![] } else { (0..3.min(c.n_layer)).map(|_| vec![0u8; bytes]).collect() };
    let stages: Vec<usize> = stages.iter_mut().map(|s| s.as_mut_ptr() as usize).collect();
    let scale = 1.0 / (hd as f32).sqrt();
    std::thread::scope(|s| -> Result<()> {
        let (free_tx, free_rx) = std::sync::mpsc::channel::<usize>();
        let (full_tx, full_rx) = std::sync::mpsc::channel::<Result<(usize, [f32; 6])>>();
        for &st in &stages { free_tx.send(st)?; }
        if home.is_none() { s.spawn(move || for il in 0..c.n_layer {
            let Ok(st) = free_rx.recv() else { return };
            // SAFETY: `st` is one of `stages`, `bytes` long and alive until the scope ends, and it is this thread's alone
            // from the moment it comes through `free_rx` (no copy from it is queued) until it goes out below.
            let to = unsafe { std::slice::from_raw_parts_mut(st as *mut u8, bytes) };
            if full_tx.send(stage_layer(model, il, d, ff, to).map(|x| (st, x))).is_err() { return; }
        }); }
        // Layer il on its way to its place (`copy`), and its matrices there.
        let fetch = |il: usize| -> Result<(usize, Vec<GpuTensor>)> {
            let (st, scales) = match home { Some(h) => (h.layers[il].0.at(), h.layers[il].1), None => full_rx.recv()?? };
            let place = &places[il % 2];
            if il > 0 || home.is_none() { copy(il, st)?; }
            let mut at = 0;
            let ws = layer_parts(d, ff).into_iter().zip(scales).map(|(part, scale)| {
                let (from, (names, cols, rows)) = (at, part);
                at += part_bytes(part);
                Ok(GpuTensor::new(if rows == 1 { GgmlType::F32 } else { GgmlType::F16 }, names.len() * rows, cols, place.view(from, part_bytes(part))?).with_scale(scale))
            }).collect::<Result<_>>()?;
            Ok((st, ws))
        };
        let mut next = Some(fetch(0)?);
        for il in 0..c.n_layer {
            let (st, ws) = next.take().unwrap();
            b.copy_join()?;
            if il + 1 < c.n_layer { next = Some(fetch(il + 1)?); }
            let [ln1, ln2, wqkv, wo, wgu, wd] = &ws[..] else { unreachable!() };
            let fine = il < FINE;
            // x += `more`, and x16 = the norm of x, what it loses by that at `rest`.
            let norm = |more: Option<u64>, w: &GpuTensor, rest: u64| -> Result<()> {
                if let (Some(more), false) = (more, fine) { return b.add_norm_f16(x, more, w.ptr, x16, d, n, c.eps); }
                if let Some(more) = more { add(x, more, n * d)?; }
                b.rms_norm(x, d, w.ptr, a, d, d, n, c.eps)?;
                b.to_f16(a, x16, if fine { rest } else { 0 }, n * d)
            };
            norm((il > 0).then_some(y2), ln1, gu)?;
            product(wqkv, n, x16, y, fine.then(|| in_gu(n * d)))?;
            // Q, K, V: halves in x16 and a.
            let (k16, v16) = (a, a + (2 * n * d) as u64);
            b.vit_rope_tab(y, 3 * d, tab.addr(), x16, n, c.n_head, hd)?;
            b.vit_rope_tab(y + 4 * d as u64, 3 * d, tab.addr(), k16, n, c.n_head, hd)?;
            b.vit_v_tiles(y + 8 * d as u64, 3 * d, v16, n, c.n_head, hd)?;
            b.vit_attn_x16(x16, k16, v16, y1, !fine, n, c.n_head, hd, scale)?;
            // Rests now go to the last third of y, results of second products to its end.
            let rests = |rest: u64| (rest, y3 + (2 * n * d) as u64, third - (n * d).div_ceil(2));
            if fine { b.to_f16(y1, x16, y3, n * d)?; }
            product(wo, n, if fine { x16 } else { y1 }, a, fine.then(|| rests(y3)))?;
            norm(Some(a), ln2, y3)?;
            let wd = wd.clone().with_scale(wd.scale / SMALLER);
            let (mid, mid_rest) = (y1, y1 + (2 * r * ff) as u64);
            for i in (0..n).step_by(FFN_ROWS) {
                let (rows, at) = (FFN_ROWS.min(n - i), (2 * i * d) as u64);
                product(wgu, rows, x16 + at, gu, fine.then(|| rests(y3 + at)))?;
                b.swiglu_f16(gu, mid, if fine { mid_rest } else { 0 }, ff, rows, SMALLER)?;
                product(&wd, rows, mid, y2 + 2 * at, fine.then(|| rests(mid_rest)))?;
            }
            if home.is_none() {
                // The kernels that waited for this layer's copy are done after this: its staging is free.
                b.sync()?;
                let _ = free_tx.send(st);
            }
        }
        // `stages` goes when this returns.
        b.sync()
    })?;
    let rows = n / cell;
    let mut used = 0;
    let (merge, up1, up2) = (matrix(1, &places[0], &mut used)?, matrix(2, &places[0], &mut used)?, matrix(3, &places[0], &mut used)?);
    add(x, y2, n * d)?;
    b.rms_norm(x, d, last.addr(), a, d, d, n, c.eps)?;
    b.to_f16(a, x16, 0, n * d)?;
    product(&merge, rows, x16, y, None)?;
    b.to_f16(y, x16, 0, rows * d)?;
    product(&up1, rows, x16, a, None)?;
    b.vit_bias(a, out, zero.addr(), rows, out, 1)?;
    b.to_f16(a, x16, 0, rows * out)?;
    product(&up2, rows, x16, y, None)?;
    b.sync()?;
    let mut f = vec![0f32; rows * out];
    get(b, &block.view((y - block.addr()) as usize, 4 * rows * out)?, &mut f)?;
    crate::detail!("vision: {n} patches in {:.0} ms on {}, {} MB of its memory{}", start.elapsed().as_secs_f64() * 1e3, b.name(), block.len() >> 20,
        if home.is_some() { "" } else { ", the weights from the file" });
    Ok(f)
}
