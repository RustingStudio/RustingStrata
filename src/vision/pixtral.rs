//! The Pixtral tower of NemoChonk Nano (`pixtral` with a 2x2 patch merger), after Mistral's own code (vLLM's `pixtral.py`,
//! mistral-common 2.0 for the images): no position table (2-D RoPE only), RMS norms, SiLU-gated FFN, no biases. All in
//! f32: values in the last block go beyond the range of f16.
use super::*;
use anyhow::{Result, ensure};

/// Rows of an image of `nx` x `ny` merged patches: one `[IMG_BREAK]` after each line but the last (`[IMG_END]` follows
/// there, as a text token).
pub(super) fn tokens(nx: usize, ny: usize) -> usize { (nx * ny + ny).saturating_sub(1) }

/// The size the image is scaled to: its longest edge at most `image_size` pixels (rounded half to even), each side then
/// up to whole merged patches. A token budget below the model's own shrinks it further, as llama.cpp's
/// `calc_size_preserved_ratio` does.
pub(super) fn size(c: &ClipConfig, w: usize, h: usize) -> Result<(usize, usize)> {
    let cell = c.merge_align();
    ensure!(w > 0 && h > 0 && cell > 0, "invalid image or patch dimensions");
    let ratio = w.max(h) as f64 / c.image_size as f64;
    let fit = |v: usize| if ratio > 1.0 { ((v as f64 / ratio).round_ties_even() as usize).max(1) } else { v };
    let (w, h) = (fit(w), fit(h));
    let (mut tw, mut th) = (w.next_multiple_of(cell), h.next_multiple_of(cell));
    let max = c.image_max_pixels;
    if tw * th > max {
        let beta = (w as f64 * h as f64 / max as f64).sqrt();
        let down = |v: usize| ((v as f64 / beta / cell as f64).floor() as usize).max(1) * cell;
        (tw, th) = (down(w), down(h));
        // The short edge of a very thin image was raised to one patch: cut the long one.
        if tw * th > max {
            let (long, short) = if tw > th { (&mut tw, th) } else { (&mut th, tw) };
            *long = (max / short / cell * cell).max(cell);
        }
    } else if tw * th < c.image_min_pixels {
        let beta = (c.image_min_pixels as f64 / (w as f64 * h as f64)).sqrt();
        let up = |v: usize| (v as f64 * beta / cell as f64).ceil() as usize * cell;
        (tw, th) = (up(w), up(h));
    }
    Ok((tw, th))
}

/// The memory the GPU encoder takes for an image of `w` x `h`.
pub(super) fn room(c: &ClipConfig, w: usize, h: usize) -> Result<usize> {
    let (w, h) = size(c, w, h)?;
    Ok(pixtral_gpu::room(c, w / c.patch_size * (h / c.patch_size)))
}

/// The source pixels of each output pixel along one axis, with their weights, as `cv2.INTER_AREA` on float pixels has
/// them: the mean over the area an output pixel covers, or, where either side of the image grows (`linear`), OpenCV's
/// linear stand-in for it.
fn area(from: usize, to: usize, linear: bool) -> Vec<Vec<(usize, f32)>> {
    let scale = from as f64 / to as f64;
    (0..to).map(|i| {
        let a = i as f64 * scale;
        if linear {
            let at = a.floor();
            let f = ((i + 1) as f64 - (at + 1.0) / scale) as f32;
            let (at, f) = (at as usize, if f <= 0.0 { 0.0 } else { f.fract() });
            return if at + 1 >= from { vec![(from - 1, 1.0)] } else { vec![(at, 1.0 - f), (at + 1, f)] };
        }
        let b = (a + scale).min(from as f64);
        // OpenCV leaves out slivers below a thousandth of a pixel.
        (a as usize..(b.ceil() as usize).min(from)).map(|k| (k, (k as f64 + 1.0).min(b) - (k as f64).max(a)))
            .filter(|x| x.1 > 1e-3).map(|(k, o)| (k, (o / (b - a)) as f32)).collect()
    }).collect()
}

/// As mistral-common 2.0 (`transform_image`): the image is resized to whole merged patches without padding, in float.
pub(super) fn preprocess(c: &ClipConfig, img: &Rgb) -> Result<PreprocessedImage> {
    let (iw, ih) = (img.width() as usize, img.height() as usize);
    let (width, height) = size(c, iw, ih)?;
    if (iw, ih) == (width, height) { return PreprocessedImage::from_u8(iw, ih, img.as_raw(), c.image_mean, c.image_std); }
    let linear = width > iw || height > ih;
    let (cols, rows, src) = (area(iw, width, linear), area(ih, height, linear), img.as_raw());
    let mut rgb = vec![0f32; width * height * 3];
    rgb.par_chunks_mut(width * 3).zip(&rows).for_each(|(out, ys)| {
        for &(y, v) in ys {
            for (px, xs) in out.chunks_exact_mut(3).zip(&cols) {
                for ch in 0..3 { px[ch] += v * xs.iter().map(|&(x, u)| src[(y * iw + x) * 3 + ch] as f32 * u).sum::<f32>(); }
            }
        }
        for px in out.chunks_exact_mut(3) { for ch in 0..3 { px[ch] = (px[ch] / 255.0 - c.image_mean[ch]) / c.image_std[ch]; } }
    });
    Ok(PreprocessedImage { width, height, rgb })
}

/// Rotation (sin, cos) of each pair of a head at each patch: the first half of the head turns with the row and the even
/// frequencies, the second half with the column and the odd ones; pairs are neighbours.
pub(super) fn angles(w: usize, h: usize, hd: usize, base: f32) -> Vec<(f32, f32)> {
    (0..w * h * hd / 2).into_par_iter().map(|i| {
        let (pos, k) = (i / (hd / 2), i % (hd / 2));
        let (axis, f) = if k < hd / 4 { (pos / w, 2 * k) } else { (pos % w, 2 * (k - hd / 4) + 1) };
        let a = axis as f64 * (base as f64).powf(-2.0 * f as f64 / hd as f64);
        (a.sin() as f32, a.cos() as f32)
    }).collect()
}

/// Set once the GPU encoder failed for another reason than memory: images then encode on the CPU.
static OFF: AtomicBool = AtomicBool::new(false);

pub(super) fn encode(proj: &VisionProjector, img: &PreprocessedImage) -> Result<Vec<Vec<f32>>> {
    let c = proj.cfg();
    let cell = c.merge_align();
    ensure!(cell > 0 && c.d_head > 0 && c.d_head % 4 == 0 && c.projection_dim > 0, "invalid pixtral dimensions");
    let (nx, ny) = (img.width / cell, img.height / cell);
    ensure!(nx * ny > 0 && nx * cell == img.width && ny * cell == img.height && img.rgb.len() == img.width * img.height * 3, "invalid pixtral patch grid");
    let whole = on_gpu(&OFF, |b| {
        if !pixtral_gpu::fits(b, c) { return Ok(None); }
        let y = pixtral_gpu::encode(b, proj, img);
        b.sync_freed()?;
        y.map(Some)
    });
    let y = match whole.flatten() {
        Some(y) => y,
        None => {
            let t = std::time::Instant::now();
            let y = encode_steps(proj, img)?;
            let on = on_gpu(&OFF, |b| { b.sync_freed()?; Ok(b.name()) });
            crate::detail!("vision: {} patches in {:.1} s, step by step{}", nx * ny * c.n_merge * c.n_merge, t.elapsed().as_secs_f32(), on.map_or(String::new(), |n| format!(" on {n}")));
            y
        }
    };
    // A NaN here would stay in the text model's caches.
    ensure!(y.par_iter().all(|v| v.is_finite()), "the pixtral encoder gave a value that is not finite");
    let out = c.projection_dim;
    let line = proj.model.to_f32("v.token_embd.img_break")?;
    ensure!(line.len() == out, "v.token_embd.img_break has wrong width");
    let mut rows = Vec::with_capacity(tokens(nx, ny));
    for (i, row) in y.chunks_exact(nx * out).enumerate() {
        if i > 0 { rows.push(line.clone()); }
        rows.extend(row.chunks_exact(out).map(<[f32]>::to_vec));
    }
    Ok(rows)
}

/// `matmul` for this tower. Every GPU has a product of floats that takes both sides in f16, and 8-bit weights would have x rounded to
/// 8 bits as well. So the weights go up as floats, and both sides scaled by powers of two to where f16 has its full precision; with
/// `fine` a second product adds what rounding x left out.
fn product(w: &Tensor, x: &[f32], n: usize, out: &mut [f32], fine: bool) {
    let two = |v: &[f32]| { let top = v.par_iter().map(|v| v.abs()).reduce(|| 0., f32::max); if top > 0. { (14. - top.log2().ceil()).exp2() } else { 1. } };
    let done = on_gpu(&STEPS_OFF[0], |b| {
        let (cols, xs) = (w.cols.next_multiple_of(64), two(x));
        let mut wide = vec![0f32; w.rows * cols];
        wide.par_chunks_mut(cols).enumerate().for_each(|(r, row)| w.row(r, &mut row[..w.cols]));
        let ws = two(&wide);
        wide.par_iter_mut().for_each(|v| *v *= ws);
        let gw = GpuTensor::new(GgmlType::F32, w.rows, cols, put(b, &wide)?).with_scale(1. / (ws * xs));
        drop(wide);
        let y = b.alloc(4 * out.len())?;
        let run = |gw: &GpuTensor, f: &(dyn Fn(f32) -> f32 + Sync), out: &mut [f32]| -> Result<()> {
            let mut p = vec![0f32; n * cols];
            p.par_chunks_mut(cols).zip(x.par_chunks_exact(w.cols)).for_each(|(d, s)| for (d, s) in d.iter_mut().zip(s) { *d = f(s * xs); });
            let xb = put(b, &p)?;
            b.gemm_dense(gw, n, xb.addr(), cols, y.addr(), w.rows, 0)?;
            get(b, &y, out)
        };
        let round = |v: f32| half::f16::from_f32(v).to_f32();
        run(&gw, &round, out)?;
        if fine {
            let mut low = vec![0f32; out.len()];
            run(&gw.clone().with_scale(gw.scale / 2048.), &|v| (v - round(v)) * 2048., &mut low)?;
            out.par_iter_mut().zip(low).for_each(|(a, b)| *a += b);
        }
        Ok(())
    });
    if done.is_none() { w.matmul_tiled(x, n, out); }
}

/// The tower with each product and each attention on its own, the rest on the host: on the CPU, and on a GPU without the kernels of
/// `pixtral_gpu`.
fn encode_steps(proj: &VisionProjector, img: &PreprocessedImage) -> Result<Vec<f32>> {
    let (model, c) = (&proj.model, proj.cfg());
    let (p, d, hd, m, out) = (c.patch_size, c.n_embd, c.d_head, c.n_merge, c.projection_dim);
    let (w, h) = (img.width / p, img.height / p);
    let n = w * h;
    let linear = |name: &str, x: &[f32], count: usize, width: usize, fine: bool| -> Result<Vec<f32>> {
        let weight = model.tensor_as(&format!("{name}.weight"), Some(x.len() / count))?;
        ensure!(weight.rows == width, "{name} has wrong dimensions");
        let mut y = vec![0.; count * width];
        product(&weight, x, count, &mut y, fine);
        Ok(y)
    };
    let norm = |name: &str, x: &[f32]| -> Result<Vec<f32>> {
        let weight = model.to_f32(name)?;
        ensure!(weight.len() == d, "{name} has wrong width");
        Ok(rms_norm_all(x, d, &weight, c.eps))
    };
    let add = |x: &mut [f32], y: Vec<f32>| x.par_iter_mut().zip(y).for_each(|(a, b)| *a += b);
    let mut patches = vec![0.; img.rgb.len()];
    for (i, rgb) in img.rgb.chunks_exact(3).enumerate() {
        let (x, y) = (i % img.width, i / img.width);
        let at = (y / p * w + x / p) * 3 * p * p + y % p * p + x % p;
        for ch in 0..3 { patches[at + ch * p * p] = rgb[ch]; }
    }
    let mut x = norm("v.pre_ln.weight", &linear("v.patch_embd", &patches, n, d, true)?)?;
    drop(patches);
    let turns = angles(w, h, hd, c.rope_theta);
    let rotate = |x: &mut [f32]| x.par_chunks_mut(d).zip(turns.par_chunks(hd / 2)).for_each(|(row, turns)| {
        for head in row.chunks_exact_mut(hd) {
            for (v, &(s, c)) in head.chunks_exact_mut(2).zip(turns) { (v[0], v[1]) = (v[0] * c - v[1] * s, v[0] * s + v[1] * c); }
        }
    });
    for il in 0..c.n_layer {
        let (b, fine) = (format!("v.blk.{il}"), il < pixtral_gpu::FINE);
        let xn = norm(&format!("{b}.ln1.weight"), &x)?;
        let [mut q, mut k, v] = ["attn_q", "attn_k", "attn_v"].map(|s| linear(&format!("{b}.{s}"), &xn, n, d, fine));
        if let Ok(q) = &mut q { rotate(q); }
        if let Ok(k) = &mut k { rotate(k); }
        let att = attention(&q?, &k?, &v?, n, c.n_head, hd, 1. / (hd as f32).sqrt());
        add(&mut x, linear(&format!("{b}.attn_out"), &att, n, d, fine)?);
        let xn = norm(&format!("{b}.ln2.weight"), &x)?;
        let mut gate = linear(&format!("{b}.ffn_gate"), &xn, n, c.n_ff, fine)?;
        let up = linear(&format!("{b}.ffn_up"), &xn, n, c.n_ff, fine)?;
        gate.par_iter_mut().zip(up).for_each(|(g, u)| *g = ops::silu(*g) * u);
        add(&mut x, linear(&format!("{b}.ffn_down"), &gate, n, d, fine)?);
    }
    let (nx, ny) = (w / m, h / m);
    let merged = deepseek::unfold(&norm("mm.input_norm.weight", &x)?, w, h, d, m);
    let merged = linear("mm.patch_merger", &merged, nx * ny, d, false)?;
    let mut hidden = linear("mm.1", &merged, nx * ny, out, false)?;
    hidden.par_iter_mut().for_each(|v| *v = activate(FfnKind::Gelu, *v));
    linear("mm.2", &hidden, nx * ny, out, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn area_weights() {
        for (from, to) in [(2100, 1540), (560, 560), (100, 112), (3, 28), (1541, 1540)] {
            for w in area(from, to, to > from) {
                assert!(w.iter().all(|x| x.0 < from));
                assert!((w.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 2e-3);
            }
        }
        assert_eq!(area(4, 2, false), [[(0, 0.5), (1, 0.5)], [(2, 0.5), (3, 0.5)]]);
        assert_eq!(area(3, 2, false)[0], [(0, 2.0 / 3.0), (1, 1.0 / 3.0)]);
        // cv2.resize([0, 1], (4, 1), INTER_AREA) is [0, 0, 1, 1].
        assert_eq!(area(2, 4, true).iter().map(|w| w.iter().map(|&(i, v)| i as f32 * v).sum::<f32>()).collect::<Vec<_>>(), [0.0, 0.0, 1.0, 1.0]);
    }

    #[test]
    fn a_line_break_follows_every_line_but_the_last() {
        assert_eq!(tokens(20, 14), 293);
        assert_eq!(tokens(55, 55), 3079);
    }

    /// A projector file of the tower's shapes in small (4 layers of 256, 2 heads, a middle of 512, 192 out) with random weights
    /// of all three float types.
    fn small_projector() -> Vec<u8> {
        fn text(b: &mut Vec<u8>, x: &str) { b.extend((x.len() as u64).to_le_bytes()); b.extend(x.as_bytes()); }
        let mut state = 1u32;
        let mut rnd = || { state = state.wrapping_mul(1664525).wrapping_add(1013904223); (state >> 9) as f32 / 4194304.0 - 1.0 };
        let (d, ff, out, layers) = (256usize, 512usize, 192usize, 4usize);
        // Name, columns, rows, GGUF type (0 F32, 1 F16, 30 BF16), size of the values, their middle.
        let mut ts = vec![("v.patch_embd.weight".to_string(), 588, d, 0u32, 0.1f32, 0.0f32), ("v.pre_ln.weight".into(), d, 1, 0, 0.2, 1.0), ("mm.input_norm.weight".into(), d, 1, 0, 0.2, 1.0),
            ("mm.patch_merger.weight".into(), 4 * d, d, 0, 0.05, 0.0), ("mm.1.weight".into(), d, out, 30, 0.1, 0.0), ("mm.2.weight".into(), out, out, 1, 0.1, 0.0), ("v.token_embd.img_break".into(), out, 1, 0, 1.0, 0.0)];
        for il in 0..layers {
            for (name, cols, rows, ty) in [("attn_q", d, d, 30u32), ("attn_k", d, d, 30), ("attn_v", d, d, 1), ("attn_out", d, d, 30), ("ffn_gate", d, ff, 1), ("ffn_up", d, ff, 1), ("ffn_down", ff, d, 0)] {
                ts.push((format!("v.blk.{il}.{name}.weight"), cols, rows, ty, 0.1, 0.0));
            }
            for name in ["ln1", "ln2"] { ts.push((format!("v.blk.{il}.{name}.weight"), d, 1, 0, 0.2, 1.0)); }
        }
        let strs = [("general.architecture", "clip"), ("general.type", "mmproj"), ("clip.projector_type", "pixtral"), ("clip.vision.image_resize_algo", "bicubic_opencv")];
        let ints = [("embedding_length", d), ("attention.head_count", 2), ("block_count", layers), ("feed_forward_length", ff), ("image_size", 1540), ("preproc_image_size", 1540), ("patch_size", 14),
            ("projection_dim", out), ("spatial_merge_size", 2)];
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((ts.len() as u64).to_le_bytes());
        b.extend(((strs.len() + ints.len() + 4) as u64).to_le_bytes());
        for (k, v) in strs { text(&mut b, k); b.extend(8u32.to_le_bytes()); text(&mut b, v); }
        for (k, v) in ints { text(&mut b, &format!("clip.vision.{k}")); b.extend(4u32.to_le_bytes()); b.extend((v as u32).to_le_bytes()); }
        text(&mut b, "clip.use_silu"); b.extend(7u32.to_le_bytes()); b.push(1);
        text(&mut b, "clip.vision.attention.layer_norm_epsilon"); b.extend(6u32.to_le_bytes()); b.extend(1e-5f32.to_le_bytes());
        for k in ["clip.vision.image_mean", "clip.vision.image_std"] {
            text(&mut b, k);
            b.extend(9u32.to_le_bytes()); b.extend(6u32.to_le_bytes()); b.extend(3u64.to_le_bytes());
            for _ in 0..3 { b.extend(0.5f32.to_le_bytes()); }
        }
        let mut data = vec![];
        for (name, cols, rows, ty, size, mid) in &ts {
            text(&mut b, name);
            b.extend(2u32.to_le_bytes());
            b.extend((*cols as u64).to_le_bytes()); b.extend((*rows as u64).to_le_bytes());
            b.extend(ty.to_le_bytes()); b.extend((data.len() as u64).to_le_bytes());
            for _ in 0..cols * rows {
                let v = mid + size * rnd();
                match ty { 0 => data.extend(v.to_le_bytes()), 1 => data.extend(half::f16::from_f32(v).to_le_bytes()), _ => data.extend(half::bf16::from_f32(v).to_le_bytes()) }
            }
            data.resize(data.len().next_multiple_of(32), 0);
        }
        b.resize(b.len().next_multiple_of(32), 0);
        b.extend(data);
        b
    }

    /// Every GPU here that has the kernels gives the rows of the CPU encoder, for sizes that leave partial tiles everywhere.
    /// `STRATA_TEST_BACKENDS` restricts the set as in tests/common.
    #[test]
    fn gpu_matches_cpu() {
        let path = std::env::temp_dir().join(format!("strata-pixtral-{}.gguf", std::process::id()));
        std::fs::write(&path, small_projector()).unwrap();
        let p = VisionProjector::open(&path).unwrap();
        let images: Vec<_> = [(5, 3), (17, 19), (33, 34)].into_iter().map(|(nx, ny)| {
            let img = Rgb::from_fn(28 * nx, 28 * ny, |x, y| image::Rgb([(x * 7 % 256) as u8, (y * 3 % 256) as u8, ((x ^ y) % 256) as u8]));
            let img = p.preprocess(&img).unwrap();
            let want = encode_steps(&p, &img).unwrap();
            (img, want)
        }).collect();
        let only = std::env::var("STRATA_TEST_BACKENDS").ok();
        for kind in ["vulkan", "hip", "cuda"].into_iter().filter(|k| only.as_ref().is_none_or(|o| o.split(',').any(|x| x.trim() == *k))) {
            let b = match crate::backend::open(Some(kind), 0) { Ok(b) => b, Err(e) => { eprintln!("SKIP: {kind}: {e:#}"); continue } };
            if !b.vit_x16_ok(128) { eprintln!("SKIP: {kind}: no kernels for this encoder"); continue; }
            for (img, want) in &images {
                let got = pixtral_gpu::encode(&*b, &p, img).unwrap();
                assert_eq!(got.len(), want.len());
                let (e, s) = got.iter().zip(want).fold((0f64, 0f64), |(e, s), (&a, &b)| (e + (a as f64 - b as f64).powi(2), s + (b as f64).powi(2)));
                eprintln!("{kind}: {}x{}, NMSE {:.1e}", img.width, img.height, e / s);
                assert!(e / s < 1e-5, "{kind}: {}x{}: NMSE {}", img.width, img.height, e / s);
            }
            // Its registered pages go before the backend does.
            if let Some(mut h) = p.home.lock().unwrap().take() { h.release(&*b); }
        }
        std::fs::remove_file(path).unwrap();
    }

    /// `STRATA_TEST_MMPROJ`: pixtral projectors; `STRATA_TEST_DUMPS`: image files, each with the encoder input
    /// `<file>.in` beside it and output rows `<file>.ref` (Mistral's formulas in FP32) and `<file>.out` (llama.cpp), all
    /// `[i32 rows][i32 cols][f32 ..]`. Both lists with commas. `STRATA_TEST_GPU` names a backend.
    #[test]
    #[ignore = "needs a projector and reference rows"]
    fn matches_reference() {
        let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("{k} is not set"));
        let read = |p: String| -> Option<(usize, Vec<f32>)> {
            let b = std::fs::read(&p).ok()?;
            let v = |i: usize| <[u8; 4]>::try_from(&b[4 * i..4 * i + 4]).unwrap();
            Some((i32::from_le_bytes(v(0)) as usize, (2..b.len() / 4).map(|i| f32::from_le_bytes(v(i))).collect()))
        };
        let sums = |a: &[f32], b: &[f32]| a.iter().zip(b).fold([0f64; 4], |[e, aa, bb, ab], (&a, &b)| {
            let (a, b) = (a as f64, b as f64);
            [e + (a - b) * (a - b), aa + a * a, bb + b * b, ab + a * b]
        });
        let nmse = |a: &[f32], b: &[f32]| { let s = sums(a, b); s[0] / s[2] };
        if let Ok(b) = std::env::var("STRATA_TEST_GPU") { use_gpu(Some(b), 0, 0); }
        for mmproj in env("STRATA_TEST_MMPROJ").split(',') {
            let p = VisionProjector::open(Path::new(mmproj)).unwrap();
            for f in env("STRATA_TEST_DUMPS").split(',') {
                let img = p.preprocess(&crate::vision::load_image_on_white(f).unwrap()).unwrap();
                let (rows, want) = read(format!("{f}.in")).unwrap();
                assert_eq!((img.height, img.rgb.len()), (rows, want.len()), "{f}");
                println!("{f}: {}x{}, pixels NMSE {:.1e}", img.width, img.height, nmse(&img.rgb, &want));
                // The encoder is compared on the reference's own pixels.
                let t = std::time::Instant::now();
                let got = p.encode(&PreprocessedImage { rgb: want, ..img }).unwrap();
                if gpu_enabled() { assert!(GPU.lock().unwrap().backend.as_ref().is_some_and(|b| b.is_some()) && ![&OFF, &STEPS_OFF[0], &STEPS_OFF[1]].iter().any(|o| o.load(Relaxed)), "not on the GPU, see above"); }
                println!("  {} rows in {:.1} s", got.len(), t.elapsed().as_secs_f32());
                for kind in ["ref", "out"] {
                    let Some((rows, want)) = read(format!("{f}.{kind}")) else { continue };
                    assert_eq!(got.len(), rows, "{f}");
                    let cos: Vec<f64> = got.iter().zip(want.chunks_exact(got[0].len())).map(|(a, b)| { let s = sums(a, b); s[3] / (s[1] * s[2]).sqrt() }).collect();
                    let (e, worst) = (nmse(&got.concat(), &want), cos.iter().fold(1f64, |a, &b| a.min(b)));
                    println!("  .{kind}: NMSE {e:.2e}, cosine mean {:.6}, worst {worst:.6}", cos.iter().sum::<f64>() / rows as f64);
                }
            }
        }
        // Its kernel times (STRATA_VK_PROF) are printed when it goes.
        GPU.lock().unwrap_or_else(|e| e.into_inner()).backend = None;
    }
}
