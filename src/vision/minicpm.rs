//! MiniCPM-o 5.5. SigLIP with a 2x2 window block after layer 6 and another
//! 2x2 reduction in the language projector. Each input uses a single canvas.
use super::{
    ClipModel, FfnKind, PreprocessedImage, VisionProjector, activate, add_bias_rows, attention, layer_norm_all, matmul,
    ops, rows,
};
use anyhow::{Result, ensure};
use rayon::prelude::*;

pub(super) fn size(w: usize, h: usize) -> Result<(usize, usize)> {
    ensure!(w > 0 && h > 0, "empty MiniCPM image");
    let ratio = w as f64 / h as f64;
    let height = (448. / ratio.sqrt()).floor();
    let align = |n: f64| (n / 56.).round_ties_even().clamp(1., 64.) as usize * 56;
    Ok((align((height * ratio).floor()), align(height)))
}

fn windows(x: &[f32], width: usize, dim: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for pair in x.chunks_exact(2 * width * dim) {
        let (a, b) = pair.split_at(width * dim);
        for (u, v) in a.chunks_exact(2 * dim).zip(b.chunks_exact(2 * dim)) {
            out.extend_from_slice(u);
            out.extend_from_slice(v);
        }
    }
    out
}

fn norm(m: &ClipModel, name: &str, x: &[f32], d: usize) -> Result<Vec<f32>> {
    let w = m.to_f32(&format!("{name}.weight"))?;
    let b = m.to_f32(&format!("{name}.bias"))?;
    ensure!(w.len() == d && b.len() == d, "bad MiniCPM norm {name}");
    Ok(layer_norm_all(x, d, &w, &b, m.cfg.eps))
}

fn linear(m: &ClipModel, name: &str, x: &[f32], input: usize, output: usize) -> Result<Vec<f32>> {
    let w = m.tensor_as(&format!("{name}.weight"), Some(input))?;
    let b = m.tensor(&format!("{name}.bias"))?;
    ensure!(
        w.rows == output && b.cols == output && b.rows == 1,
        "bad MiniCPM layer {name}"
    );
    let n = x.len() / input;
    let mut out = vec![0.; n * output];
    matmul(&w, x, n, &mut out);
    add_bias_rows(&mut out, &b, output);
    Ok(out)
}

fn residual(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

fn attend(m: &ClipModel, prefix: &str, x: &mut [f32], window: bool) -> Result<()> {
    let c = &m.cfg;
    let d = c.n_embd;
    let a = norm(m, &format!("{prefix}.ln1"), x, d)?;
    let proj = |name| linear(m, &format!("{prefix}.attn_{name}"), &a, d, d);
    let (q, k, v) = (proj("q")?, proj("k")?, proj("v")?);
    let scale = (c.d_head as f32).sqrt().recip();
    let y = if window {
        // Four keys per query. Avoid a GPU dispatch per window.
        let mut y = vec![0.; x.len()];
        y.par_chunks_mut(d).enumerate().for_each(|(i, row)| {
            for (head, dest) in row.chunks_mut(c.d_head).enumerate() {
                let key = |j| (i / 4 * 4 + j) * d + head * c.d_head;
                let query = &q[key(i % 4)..][..c.d_head];
                let mut scores = [0.; 4];
                for (j, score) in scores.iter_mut().enumerate() {
                    *score = query.iter().zip(&k[key(j)..]).map(|(a, b)| a * b).sum::<f32>() * scale;
                }
                ops::softmax(&mut scores);
                for (j, score) in scores.iter().enumerate() {
                    for (o, val) in dest.iter_mut().zip(&v[key(j)..]) {
                        *o += score * val;
                    }
                }
            }
        });
        y
    } else {
        attention(&q, &k, &v, x.len() / d, c.n_head, c.d_head, scale)
    };
    residual(x, &linear(m, &format!("{prefix}.attn_out"), &y, d, d)?);
    Ok(())
}

pub(super) fn encode(p: &VisionProjector, img: &PreprocessedImage) -> Result<Vec<Vec<f32>>> {
    let m = &p.model;
    let c = &m.cfg;
    let (d, patch) = (c.n_embd, c.patch_size);
    let (mut width, height) = (img.width / patch, img.height / patch);
    ensure!(
        width > 0 && height > 0 && width % 4 == 0 && height % 4 == 0 && width * height <= 2048,
        "bad MiniCPM patch grid {width}x{height}"
    );
    let n = width * height;
    let mut pixels = Vec::with_capacity(img.rgb.len());
    for y in 0..height {
        for x in 0..width {
            for channel in 0..3 {
                for j in 0..patch {
                    let start = ((y * patch + j) * img.width + x * patch) * 3;
                    pixels.extend(img.rgb[start..start + 3 * patch].chunks_exact(3).map(|p| p[channel]));
                }
            }
        }
    }
    let mut x = linear(m, "v.patch_embd", &pixels, patch * patch * 3, d)?;
    let pos = m.tensor("v.position_embd.weight")?;
    ensure!((pos.cols, pos.rows) == (d, 4900), "bad MiniCPM position table");
    let mut bias = vec![0.; d];
    for (i, row) in x.chunks_mut(d).enumerate() {
        let index = (i / width * 70 / height) * 70 + i % width * 70 / width;
        pos.row(index, &mut bias);
        residual(row, &bias);
    }
    for i in 0..c.n_layer {
        crate::serve::check_prefill()?;
        let prefix = format!("v.blk.{i}");
        attend(m, &prefix, &mut x, false)?;
        let a = norm(m, &format!("{prefix}.ln2"), &x, d)?;
        // OpenBMB's F16 GGUF names the expanding matrix ffn_down.
        let mut h = linear(m, &format!("{prefix}.ffn_down"), &a, d, c.n_ff)?;
        h.par_iter_mut().for_each(|v| *v = ops::gelu(*v));
        residual(&mut x, &linear(m, &format!("{prefix}.ffn_up"), &h, c.n_ff, d)?);
        if i == 6 {
            let mut grouped = windows(&x, width, d);
            attend(m, "v.vit_merger", &mut grouped, true)?;
            let flat = norm(m, "v.vit_merger.ds_ln", &grouped, 4 * d)?;
            let mut h = linear(m, "v.vit_merger.ds_ffn_up", &flat, 4 * d, 4 * c.n_ff)?;
            h.par_iter_mut().for_each(|v| *v = ops::gelu(*v));
            x = linear(m, "v.vit_merger.ds_ffn_down", &h, 4 * c.n_ff, d)?;
            for (dst, group) in x.chunks_mut(d).zip(grouped.chunks(4 * d)) {
                for j in 0..d {
                    dst[j] += (group[j] + group[d + j] + group[2 * d + j] + group[3 * d + j]) * 0.25;
                }
            }
            width /= 2;
        }
    }
    let x = norm(m, "v.post_ln", &x, d)?;
    let x = norm(m, "mm.input_norm", &windows(&x, width, d), 4 * d)?;
    let mut h = linear(m, "mm.up", &x, 4 * d, 4 * d)?;
    h.par_iter_mut().for_each(|v| *v = activate(FfnKind::GeluErf, *v));
    rows(
        linear(m, "mm.down", &h, 4 * d, c.projection_dim)?,
        n / 16,
        c.projection_dim,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn minicpm_grid_and_windows() {
        assert_eq!(size(224, 224).unwrap(), (448, 448));
        assert_eq!(size(800, 200).unwrap(), (896, 224));
        assert!(size(0, 200).is_err());
        assert_eq!(
            windows(&[0., 1., 2., 3., 4., 5., 6., 7.], 4, 1),
            [0., 1., 4., 5., 2., 3., 6., 7.]
        );
    }
}
