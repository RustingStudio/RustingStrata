//! DeepSeek V4.1 Flash 1214. Patch rows stay in reading order until the aligner's channel-first unfold.
use super::*;
use anyhow::{Result, ensure};

pub(super) fn tokens(w: usize, h: usize, cell: usize) -> usize {
    2 + h.div_ceil(cell) * (w.div_ceil(cell) + 1)
}

pub(super) fn size(c: &ClipConfig, w: usize, h: usize) -> Result<(usize, usize)> {
    let (p, cell) = (c.patch_size, c.merge_align());
    ensure!(w > 0 && h > 0 && cell > 0, "invalid DeepSeek image or patch dimensions");
    let limit = c.image_max_pixels / (cell * cell);
    ensure!(limit >= 4, "DeepSeek images need at least four tokens");
    let scale = (c.image_min_pixels as f64 / (w as f64 * h as f64)).sqrt().max(1.);
    let (w, h) = ((w as f64 * scale) as usize, (h as f64 * scale) as usize);
    let aligned = (w.next_multiple_of(p), h.next_multiple_of(p));
    if tokens(aligned.0, aligned.1, cell) <= limit {
        return Ok(aligned);
    }
    // Fit h * (w + 1) + 2, including one newline per row and both delimiters.
    let r = h as f64 / w as f64;
    let x = ((limit - 2) as f64 / r + 0.25).sqrt() - 0.5;
    let y = x * r;
    if x < 1. {
        return Ok((cell, (limit - 2) / 2 * cell));
    }
    if y < 1. {
        return Ok(((limit - 3) * cell, cell));
    }
    let shrink = (x.floor() * cell as f64 / w as f64).min(y.floor() * cell as f64 / h as f64);
    let fit = |v| (v as f64 * shrink / p as f64).floor() as usize * p;
    Ok((fit(w), fit(h)))
}

pub(super) fn preprocess(c: &ClipConfig, img: &Rgb) -> Result<PreprocessedImage> {
    let (iw, ih) = (img.width() as usize, img.height() as usize);
    let (w, h) = size(c, iw, ih)?;
    let ratio = (w as f64 / iw as f64).min(h as f64 / ih as f64);
    let fit = |v| ((v as f64 * ratio).round_ties_even() as usize).max(1);
    let (sw, sh) = (fit(iw), fit(ih));
    let scaled = image::imageops::resize(img, sw as u32, sh as u32, image::imageops::FilterType::CatmullRom);
    let center = |d: usize| (d as f64 * 0.5).round_ties_even() as usize;
    let mut pixels = vec![127; w * h * 3];
    for (i, row) in scaled.as_raw().chunks_exact(sw * 3).enumerate() {
        let start = ((i + center(h - sh)) * w + center(w - sw)) * 3;
        pixels[start..start + row.len()].copy_from_slice(row);
    }
    PreprocessedImage::from_u8(w, h, &pixels, c.image_mean, c.image_std)
}

pub(super) fn unfold(x: &[f32], w: usize, h: usize, d: usize, m: usize) -> Vec<f32> {
    let nx = w.div_ceil(m);
    let mut out = vec![0.; nx * h.div_ceil(m) * d * m * m];
    for y in 0..h {
        for col in 0..w {
            let at = (y / m * nx + col / m) * d * m * m + y % m * m + col % m;
            for k in 0..d {
                out[at + k * m * m] = x[(y * w + col) * d + k];
            }
        }
    }
    out
}

pub(super) fn encode(proj: &VisionProjector, img: &PreprocessedImage) -> Result<Vec<Vec<f32>>> {
    let model = &proj.model;
    let c = proj.cfg();
    let (p, d, hd, m, out) = (c.patch_size, c.n_embd, c.d_head, c.n_merge, c.projection_dim);
    ensure!(
        p > 0 && m > 0 && hd > 0 && hd % 4 == 0 && out > 0,
        "invalid deepseek41v dimensions"
    );
    let (w, h) = (img.width / p, img.height / p);
    let n = w * h;
    ensure!(
        n > 0 && w * p == img.width && h * p == img.height && img.rgb.len() == n * p * p * 3,
        "invalid DeepSeek patch grid"
    );
    let linear = |name: &str, x: &[f32], count: usize, width: usize, bias: bool| -> Result<Vec<f32>> {
        let cols = x.len() / count;
        let weight = model.tensor_as(&format!("{name}.weight"), Some(cols))?;
        ensure!(weight.rows == width, "{name} has wrong dimensions");
        let mut y = vec![0.; count * width];
        matmul(&weight, x, count, &mut y);
        if bias {
            let b = model.tensor(&format!("{name}.bias"))?;
            ensure!(b.cols == width && b.rows == 1, "{name} bias has wrong dimensions");
            add_bias_rows(&mut y, &b, width);
        }
        Ok(y)
    };
    let norm = |name: &str, x: &[f32]| -> Result<Vec<f32>> {
        let weight = model.to_f32(name)?;
        ensure!(weight.len() == d, "{name} has wrong width");
        Ok(rms_norm_all(x, d, &weight, c.eps))
    };
    let mut patches = vec![0.; img.rgb.len()];
    for (i, rgb) in img.rgb.chunks_exact(3).enumerate() {
        let (x, y) = (i % img.width, i / img.width);
        let at = (y / p * w + x / p) * 3 * p * p + y % p * p + x % p;
        for ch in 0..3 {
            patches[at + ch * p * p] = rgb[ch];
        }
    }
    let mut x = linear("v.patch_embd", &patches, n, d, true)?;
    let angles: Vec<_> = (0..n * hd / 2)
        .map(|i| {
            let (pos, k) = (i / (hd / 2), i % (hd / 2));
            let axis = if k < hd / 4 { pos / w } else { pos % w };
            (axis as f32 * c.rope_theta.powf(-((k % (hd / 4)) as f32) / (hd / 4) as f32)).sin_cos()
        })
        .collect();
    for il in 0..c.n_layer {
        let b = format!("v.blk.{il}");
        let xn = norm(&format!("{b}.ln1.weight"), &x)?;
        let qkv = linear(&format!("{b}.attn_qkv"), &xn, n, 3 * d, true)?;
        let (mut q, mut k, mut v) = (
            Vec::with_capacity(n * d),
            Vec::with_capacity(n * d),
            Vec::with_capacity(n * d),
        );
        for (i, r) in qkv.chunks_exact(3 * d).enumerate() {
            let rotate = |dst: &mut Vec<f32>, src: &[f32]| {
                dst.extend_from_slice(src);
                for head in dst[i * d..].chunks_exact_mut(hd) {
                    for j in 0..hd / 2 {
                        let (s, c) = angles[i * hd / 2 + j];
                        let (a, b) = (head[j], head[j + hd / 2]);
                        head[j] = a * c - b * s;
                        head[j + hd / 2] = b * c + a * s;
                    }
                }
            };
            rotate(&mut q, &r[..d]);
            rotate(&mut k, &r[d..2 * d]);
            v.extend_from_slice(&r[2 * d..]);
        }
        let att = attention(&q, &k, &v, n, c.n_head, hd, 1. / (hd as f32).sqrt());
        let delta = linear(&format!("{b}.attn_out"), &att, n, d, true)?;
        for (a, b) in x.iter_mut().zip(delta) {
            *a += b;
        }
        let xn = norm(&format!("{b}.ln2.weight"), &x)?;
        let mut gate = linear(&format!("{b}.ffn_gate"), &xn, n, c.n_ff, false)?;
        let up = linear(&format!("{b}.ffn_up"), &xn, n, c.n_ff, false)?;
        gate.par_iter_mut().zip(up).for_each(|(g, u)| *g = ops::silu(*g) * u);
        let delta = linear(&format!("{b}.ffn_down"), &gate, n, d, false)?;
        for (a, b) in x.iter_mut().zip(delta) {
            *a += b;
        }
    }
    let (nx, ny) = (w.div_ceil(m), h.div_ceil(m));
    let merged = unfold(&norm("v.post_ln.weight", &x)?, w, h, d, m);
    let mut hidden = linear("mm.1", &merged, nx * ny, out, true)?;
    hidden.par_iter_mut().for_each(|v| *v = activate(FfnKind::GeluErf, *v));
    let aligned = linear("mm.2", &hidden, nx * ny, out, true)?;
    let sentinel = |name| -> Result<Vec<f32>> {
        let v = model.to_f32(name)?;
        ensure!(v.len() == out, "{name} has wrong width");
        Ok(v)
    };
    let mut block = vec![sentinel("v.token_embd.img_start")?];
    let newline = sentinel("v.image_newline")?;
    for row in aligned.chunks_exact(nx * out) {
        block.extend(row.chunks_exact(out).map(<[f32]>::to_vec));
        block.push(newline.clone());
    }
    block.push(sentinel("v.token_embd.img_end")?);
    Ok(block)
}

#[test]
fn channel_first_unfold_pads_right_and_bottom() {
    assert_eq!(
        unfold(&[1., 2., 3., 4., 5., 6.], 3, 1, 2, 2),
        [1., 3., 0., 0., 2., 4., 0., 0., 5., 0., 0., 0., 6., 0., 0., 0.]
    );
    assert_eq!(tokens(56, 70, 42), 8);
}
