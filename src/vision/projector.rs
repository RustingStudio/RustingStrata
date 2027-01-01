//! Vision encoders: Qwen3-VL (`qwen3vl_merger`), Gemma 4 (`gemma4v`, `gemma4uv`) and the GLM-4V placeholder.
//!
//! All encoders return one row of `projection_dim` features per merged image token, in row-major token
//! order. `preprocess`/`count_tokens` are shared: smart resize preserves the aspect ratio, aligns to the
//! projector's merge factor and normalizes with the mmproj's mean/std.

use crate::ops;
use crate::vision::image::{PreprocessedImage, Rgb, muse_glimmer_target_size, resize_bilinear, resize_bilinear_antialias_f32, resize_bilinear_f32, resize_lanczos, smart_resize};
use crate::vision::mmproj::{ClipConfig, ClipModel, FfnKind, ProjectorKind};
use crate::backend::{Backend, GpuTensor};
use crate::quant::GgmlType;
use crate::weights::Tensor;
use anyhow::{Context, bail};
use rayon::prelude::*;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Mutex;

#[path = "minicpm.rs"]
mod minicpm;
#[path = "minicpm_audio.rs"]
pub mod audio;
#[path = "deepseek.rs"]
mod deepseek;
#[path = "pixtral.rs"]
mod pixtral;
#[path = "pixtral_gpu.rs"]
mod pixtral_gpu;

fn dbg() -> bool { std::env::var_os("STRATA_VISION_DEBUG").is_some() }

pub struct VisionProjector {
    pub model: ClipModel,
    /// Weights kept where the GPU copies them from (`pixtral`).
    home: Mutex<Option<pixtral_gpu::Home>>,
    ends: std::sync::OnceLock<pixtral_gpu::Ends>,
}

impl VisionProjector {
    pub fn open(path: &Path) -> anyhow::Result<VisionProjector> {
        Ok(VisionProjector { model: ClipModel::open(path)?, home: Default::default(), ends: Default::default() })
    }

    pub fn cfg(&self) -> &ClipConfig { &self.model.cfg }

    /// What the GPU encoder can do ahead of the first image; call it after the text model took the memory it needs.
    pub fn prepare(&self) { if self.model.cfg.kind == ProjectorKind::Pixtral { pixtral_gpu::prepare(self); } }

    /// Smart resize and normalize an RGB image for this projector.
    pub fn preprocess(&self, img: &Rgb) -> anyhow::Result<PreprocessedImage> {
        let c = &self.model.cfg;
        if c.kind == ProjectorKind::MiniCpmO55 {
            let (w, h) = minicpm::size(img.width() as usize, img.height() as usize)?;
            let resized = image::imageops::resize(img, w as u32, h as u32, image::imageops::FilterType::CatmullRom);
            return PreprocessedImage::from_u8(w, h, resized.as_raw(), c.image_mean, c.image_std);
        }
        if c.kind == ProjectorKind::DeepSeek41V { return deepseek::preprocess(c, img); }
        if c.kind == ProjectorKind::Pixtral { return pixtral::preprocess(c, img); }
        if c.kind == ProjectorKind::MuseGlimmer {
            let patch_hw = c.patch_size * c.n_merge;
            let patch_area = patch_hw * patch_hw;
            let max_tokens = c.image_max_pixels / patch_area;
            let (tw, th) = muse_glimmer_target_size(img.width() as usize, img.height() as usize, patch_hw, max_tokens.max(1));
            let resized = resize_lanczos(img, tw, th)?;
            return PreprocessedImage::from_u8(tw, th, resized.as_raw(), c.image_mean, c.image_std);
        }
        if c.kind == ProjectorKind::Inkling2V {
            let align = c.merge_align().max(1);
            let (mut sw, mut sh) = (img.width() as usize, img.height() as usize);
            let aw = sw.max(1).div_ceil(align) * align;
            let ah = sh.max(1).div_ceil(align) * align;
            let too_large = c.image_max_pixels > 0 && aw.saturating_mul(ah) > c.image_max_pixels;
            let resized;
            let src = if too_large {
                (sw, sh) = smart_resize(sw, sh, align, 0, c.image_max_pixels);
                resized = resize_bilinear(img, sw, sh);
                &resized
            } else {
                img
            };
            let width = sw.max(1).div_ceil(align) * align;
            let height = sh.max(1).div_ceil(align) * align;
            let mut rgb = vec![-1.0f32; width * height * 3];
            let raw = src.as_raw();
            for y in 0..sh {
                let s_row = &raw[y * sw * 3..(y + 1) * sw * 3];
                let d_row = &mut rgb[y * width * 3..y * width * 3 + sw * 3];
                for (d, &b) in d_row.iter_mut().zip(s_row) { *d = b as f32; }
            }
            let mean = [c.image_mean[0] * 255.0, c.image_mean[1] * 255.0, c.image_mean[2] * 255.0];
            let std = [c.image_std[0] * 255.0, c.image_std[1] * 255.0, c.image_std[2] * 255.0];
            for (i, p) in rgb.iter_mut().enumerate() {
                let ch = i % 3;
                *p = (*p - mean[ch]) / std[ch];
            }
            return Ok(PreprocessedImage { width, height, rgb });
        }
        let (w, h) = smart_resize(img.width() as usize, img.height() as usize, c.merge_align(), c.image_min_pixels, c.image_max_pixels);
        let resized = resize_bilinear(img, w, h);
        PreprocessedImage::from_u8(w, h, resized.as_raw(), c.image_mean, c.image_std)
    }

    /// Number of merged image tokens and the token grid (`nx, ny`), without running the encoder.
    pub fn count_tokens(&self, width: usize, height: usize) -> anyhow::Result<(usize, usize)> {
        let c = &self.model.cfg;
        let align = c.merge_align().max(1);
        if c.kind == ProjectorKind::MiniCpmO55 {
            let (w, h) = minicpm::size(width, height)?;
            return Ok((w / align, h / align));
        }
        if c.kind == ProjectorKind::DeepSeek41V {
            let (w, h) = deepseek::size(c, width, height)?;
            // A flat sequence including the learned start, newline and end embeddings.
            return Ok((deepseek::tokens(w, h, align), 1));
        }
        if c.kind == ProjectorKind::Pixtral {
            let (w, h) = pixtral::size(c, width, height)?;
            return Ok((pixtral::tokens(w / align, h / align), 1));
        }
        if c.kind == ProjectorKind::MuseGlimmer {
            let patch_area = align * align;
            let max_tokens = c.image_max_pixels / patch_area;
            let (tw, th) = muse_glimmer_target_size(width, height, align, max_tokens.max(1));
            let (nx, ny) = (tw / align, th / align);
            anyhow::ensure!(nx > 0 && ny > 0, "image {width}x{height} resized to {tw}x{th}, too small for patch {align}");
            return Ok((nx, ny));
        }
        let (w, h) = if c.kind == ProjectorKind::Inkling2V {
            let aw = width.max(1).div_ceil(align) * align;
            let ah = height.max(1).div_ceil(align) * align;
            if c.image_max_pixels > 0 && aw.saturating_mul(ah) > c.image_max_pixels {
                smart_resize(width, height, align, 0, c.image_max_pixels)
            } else {
                (aw, ah)
            }
        } else {
            smart_resize(width, height, align, c.image_min_pixels, c.image_max_pixels)
        };
        let nx = w / align;
        let ny = h / align;
        anyhow::ensure!(nx > 0 && ny > 0, "image resized to {w}x{h}, too small for patch {align}");
        Ok((nx, ny))
    }

    /// GPU memory the encoder takes at once for an image of `width` x `height`, where it knows that exactly (`pixtral`).
    pub fn room(&self, width: usize, height: usize) -> Option<usize> { if self.model.cfg.kind == ProjectorKind::Pixtral && gpu_enabled() { pixtral::room(&self.model.cfg, width, height).ok() } else { None } }

    /// Peak GPU VRAM (bytes) needed to encode an image with merged token grid `(nx, ny)`, including headroom for
    /// layer weights and backend scratch.
    pub fn vram_bytes(&self, nx: usize, ny: usize) -> usize {
        let c = &self.model.cfg;
        let m = c.n_merge.max(1);
        let n_patches = nx.saturating_mul(ny).saturating_mul(m).saturating_mul(m);
        let headroom = 128 << 20;
        match c.kind {
            ProjectorKind::Qwen3Vl => {
                let e = c.n_embd;
                let ff = c.n_ff.next_multiple_of(64);
                let act = 5usize.saturating_mul(4).saturating_mul(n_patches).saturating_mul(e)
                    .saturating_add(4usize.saturating_mul(2048usize.min(n_patches)).saturating_mul(ff));
                let weights = 2usize.saturating_mul(4).saturating_mul(e).saturating_mul(ff);
                act.saturating_add(weights).saturating_add(headroom)
            }
            _ => 4usize.saturating_mul(4).saturating_mul(n_patches).saturating_mul(c.n_embd).saturating_add(headroom),
        }
    }

    /// Run the encoder. Returns `nx * ny` rows of `projection_dim` features in row-major token order.
    pub fn encode(&self, img: &PreprocessedImage) -> anyhow::Result<Vec<Vec<f32>>> {
        match self.model.cfg.kind {
            ProjectorKind::MiniCpmO55 => minicpm::encode(self, img),
            ProjectorKind::Qwen3Vl => encode_qwen3vl(self, img, None),
            ProjectorKind::Gemma4V => encode_gemma4v(self, img),
            ProjectorKind::Gemma4Uv => encode_gemma4uv(self, img),
            ProjectorKind::Inkling2V => encode_inkling2v(self, img),
            ProjectorKind::DeepSeek41V => deepseek::encode(self, img),
            ProjectorKind::Pixtral => pixtral::encode(self, img),
            ProjectorKind::MuseGlimmer => encode_muse_glimmer(self, img),
            ProjectorKind::Glm4V => bail!("GLM-4V projectors are not implemented yet"),
        }
    }

    /// Encode two frames as one Qwen3-VL video group: `f0` goes through `v.patch_embd.weight`, `f1` through
    /// `v.patch_embd.weight.1`. Both frames must be the same size.
    pub fn encode_pair(&self, f0: &PreprocessedImage, f1: &PreprocessedImage) -> anyhow::Result<Vec<Vec<f32>>> {
        anyhow::ensure!(self.model.cfg.kind == ProjectorKind::Qwen3Vl, "video pairs need a qwen3vl_merger projector");
        anyhow::ensure!(f0.width == f1.width && f0.height == f1.height,
            "video frames differ in size: {}x{} vs {}x{}", f0.width, f0.height, f1.width, f1.height);
        encode_qwen3vl(self, f0, Some(f1))
    }
}

fn merge_shape(c: &ClipConfig, img: &PreprocessedImage) -> anyhow::Result<(usize, usize, usize, usize)> {
    let align = c.patch_size * c.n_merge;
    anyhow::ensure!(img.width % align == 0 && img.height % align == 0,
        "image {}x{} is not aligned to {}", img.width, img.height, align);
    let nx = img.width / c.patch_size;
    let ny = img.height / c.patch_size;
    let (mx, my) = if c.n_merge > 1 { (nx / c.n_merge, ny / c.n_merge) } else { (nx, ny) };
    anyhow::ensure!(mx > 0 && my > 0, "image {}x{} is too small for the {}x{} merge", img.width, img.height, c.n_merge, c.n_merge);
    Ok((nx, ny, mx, my))
}

/// Qwen3-VL patch convolution: `[n_patches][n_embd]` rows in raster order, before position embeddings.
/// `w0` reads `f0` and `w1` reads `f1`; without `f1` both read `f0`, which is the still-image path
/// (`dot(w0, patch) + dot(w1, patch) + bias`). A video pair instead puts its other frame under `w1`.
pub fn qwen3vl_patch_embed(p: &VisionProjector, f0: &PreprocessedImage, f1: Option<&PreprocessedImage>) -> anyhow::Result<Vec<f32>> {
    let c = &p.model.cfg;
    let (n_patches_x, n_patches_y, _, _) = merge_shape(c, f0)?;
    let f1 = f1.unwrap_or(f0);
    anyhow::ensure!(f0.width == f1.width && f0.height == f1.height, "qwen3vl patch embed: frames differ in size");
    let n_patches = n_patches_x * n_patches_y;
    let n_embd = c.n_embd;
    let patch_area = c.patch_size * c.patch_size * 3;

    // `v.patch_embd.weight` is [kx, ky, c, out]; flatten it to [out][kx,ky,c].
    let w0 = rows_f32(&p.model.tensor_as("v.patch_embd.weight", Some(patch_area))?);
    let w1 = rows_f32(&p.model.tensor_as("v.patch_embd.weight.1", Some(patch_area))?);
    let bias = p.model.tensor("v.patch_embd.bias")?;
    let mut patch_bias = vec![0f32; n_embd];
    bias.row(0, &mut patch_bias);
    let mut x = vec![0f32; n_patches * n_embd];
    x.par_chunks_mut(n_embd).enumerate().for_each(|(q, xs)| {
        let px = q % n_patches_x;
        let py = q / n_patches_x;
        let gather = |img: &PreprocessedImage, patch: &mut [f32]| {
            for ky in 0..c.patch_size {
                for kx in 0..c.patch_size {
                    for ch in 0..3 {
                        let idx = ((py * c.patch_size + ky) * img.width + px * c.patch_size + kx) * 3 + ch;
                        patch[kx + c.patch_size * ky + c.patch_size * c.patch_size * ch] = img.rgb[idx];
                    }
                }
            }
        };
        let mut patch0 = vec![0f32; patch_area];
        let mut patch1 = vec![0f32; patch_area];
        gather(f0, &mut patch0);
        gather(f1, &mut patch1);
        for (o, (r0, r1)) in w0.chunks_exact(patch_area).zip(w1.chunks_exact(patch_area)).enumerate() {
            let v = crate::weights::dot(r0, &patch0) + crate::weights::dot(r1, &patch1);
            xs[o] = v + patch_bias[o];
        }
    });
    Ok(x)
}

/// Qwen3-VL: two summed patch convs, resized learned position embedding, 2x2 patch reorder before the ViT,
/// then the `mm.0`/`mm.2` merger.
fn encode_qwen3vl(p: &VisionProjector, img: &PreprocessedImage, img1: Option<&PreprocessedImage>) -> anyhow::Result<Vec<Vec<f32>>> {
    let c = &p.model.cfg;
    anyhow::ensure!(c.n_merge > 0, "clip: spatial_merge_size is 0");
    let m = c.n_merge;
    let (n_patches_x, n_patches_y, mx, my) = merge_shape(c, img)?;
    let n_patches = n_patches_x * n_patches_y;
    let n_merged = mx * my;
    let n_embd = c.n_embd;

    // 1. patch convolution.
    let mut x = qwen3vl_patch_embed(p, img, img1)?;

    // 2. learned 2-D position embedding, resized from 48x48 to the actual patch grid.
    let pos = p.model.to_f32("v.position_embd.weight")?;
    let n_per_side = ((pos.len() / n_embd) as f64).sqrt().round() as usize;
    anyhow::ensure!(n_per_side * n_per_side * n_embd == pos.len(), "position_embd is not square");
    let pos = resize_bilinear_antialias_f32(&pos, n_embd, n_per_side, n_per_side, n_patches_x, n_patches_y);
    x.par_chunks_mut(n_embd).enumerate().for_each(|(q, xs)| {
        for (o, v) in xs.iter_mut().enumerate() { *v += pos[o + n_embd * q]; }
    });

    // 2b. Reorder patches into 2x2 blocks before the transformer. llama.cpp's spatial merge does this
    // before attention, so the 4 patches of a block are consecutive tokens: (x0,y0), (x1,y0), (x0,y1),
    // (x1,y1). Blocks are row-major. This keeps the numerical accumulation order identical.
    let reordered: Vec<f32> = (0..n_patches).into_par_iter().flat_map_iter(|q| {
        let dx = q % m;
        let dy = (q / m) % m;
        let b = q / (m * m);
        let (w2, h2) = (b % mx, b / mx);
        let q = (h2 * m + dy) * n_patches_x + w2 * m + dx;
        x[q * n_embd..(q + 1) * n_embd].iter().copied()
    }).collect();
    let mut x = reordered;

    if std::env::var("STRATA_VISION_DEBUG").is_ok() {
        let sum: f32 = x.iter().sum();
        eprintln!("inp_pos_emb sum = {sum}");
        eprintln!("inp_pos_emb row0 first3 = {:?} last3 = {:?}", &x[..3], &x[n_embd - 3..n_embd]);
    }

    // 3. pre-layernorm (optional in qwen3vl).
    if p.model.has("v.pre_ln.weight") {
        let w = p.model.to_f32("v.pre_ln.weight")?;
        let b = p.model.to_f32("v.pre_ln.bias")?;
        x = layer_norm_all(&x, n_embd, &w, &b, c.eps);
    }

    // 4. transformer blocks.
    let base = 10000.0f32;
    let scale = 1.0 / (c.d_head as f32).sqrt();
    static BLOCKS_OFF: AtomicBool = AtomicBool::new(false);
    let on = on_gpu(&BLOCKS_OFF, |b| qwen3vl_blocks_gpu(b, p, &mut x, n_patches, mx)).is_some();
    for il in (0..c.n_layer).filter(|_| !on) {
        let ln1w = p.model.to_f32(&format!("v.blk.{il}.ln1.weight"))?;
        let ln1b = p.model.to_f32(&format!("v.blk.{il}.ln1.bias"))?;
        let ln2w = p.model.to_f32(&format!("v.blk.{il}.ln2.weight"))?;
        let ln2b = p.model.to_f32(&format!("v.blk.{il}.ln2.bias"))?;

        let h = layer_norm_all(&x, n_embd, &ln1w, &ln1b, c.eps);
        let qkv_w = p.model.tensor(&format!("v.blk.{il}.attn_qkv.weight"))?;
        let qkv_b = p.model.tensor(&format!("v.blk.{il}.attn_qkv.bias"))?;
        let mut qkv = vec![0f32; n_patches * 3 * n_embd];
        matmul(&qkv_w, &h, n_patches, &mut qkv);
        add_bias_rows(&mut qkv, &qkv_b, 3 * n_embd);

        let mut q = vec![0f32; n_patches * n_embd];
        let mut k = vec![0f32; n_patches * n_embd];
        let mut v = vec![0f32; n_patches * n_embd];
        for t in 0..n_patches {
            let row = &qkv[t * 3 * n_embd..(t + 1) * 3 * n_embd];
            q[t * n_embd..(t + 1) * n_embd].copy_from_slice(&row[..n_embd]);
            k[t * n_embd..(t + 1) * n_embd].copy_from_slice(&row[n_embd..2 * n_embd]);
            v[t * n_embd..(t + 1) * n_embd].copy_from_slice(&row[2 * n_embd..]);
        }
        q.par_chunks_mut(n_embd).enumerate().for_each(|(t, row)| {
            let dx = t % m;
            let dy = (t / m) % m;
            let b = t / (m * m);
            let (w2, h2) = (b % mx, b / mx);
            let (px, py) = ((w2 * m + dx) as i32, (h2 * m + dy) as i32);
            for h in row.chunks_exact_mut(c.d_head) { ops::rope_vision(h, py, px, base); }
        });
        k.par_chunks_mut(n_embd).enumerate().for_each(|(t, row)| {
            let dx = t % m;
            let dy = (t / m) % m;
            let b = t / (m * m);
            let (w2, h2) = (b % mx, b / mx);
            let (px, py) = ((w2 * m + dx) as i32, (h2 * m + dy) as i32);
            for h in row.chunks_exact_mut(c.d_head) { ops::rope_vision(h, py, px, base); }
        });

        let attn = attention(&q, &k, &v, n_patches, c.n_head, c.d_head, scale);
        let wo_w = p.model.tensor(&format!("v.blk.{il}.attn_out.weight"))?;
        let wo_b = p.model.tensor(&format!("v.blk.{il}.attn_out.bias"))?;
        let mut attn_out = vec![0f32; n_patches * n_embd];
        matmul(&wo_w, &attn, n_patches, &mut attn_out);
        add_bias_rows(&mut attn_out, &wo_b, n_embd);
        for (a, b) in x.iter_mut().zip(&attn_out) { *a += *b; }

        let h = layer_norm_all(&x, n_embd, &ln2w, &ln2b, c.eps);
        let up_w = p.model.tensor(&format!("v.blk.{il}.ffn_up.weight"))?;
        let up_b = p.model.tensor(&format!("v.blk.{il}.ffn_up.bias"))?;
        let mut up = vec![0f32; n_patches * c.n_ff];
        matmul(&up_w, &h, n_patches, &mut up);
        add_bias_rows(&mut up, &up_b, c.n_ff);
        up.par_iter_mut().for_each(|v| *v = activate(c.ffn, *v));
        let down_w = p.model.tensor(&format!("v.blk.{il}.ffn_down.weight"))?;
        let down_b = p.model.tensor(&format!("v.blk.{il}.ffn_down.bias"))?;
        let mut down = vec![0f32; n_patches * n_embd];
        matmul(&down_w, &up, n_patches, &mut down);
        add_bias_rows(&mut down, &down_b, n_embd);
        for (a, b) in x.iter_mut().zip(&down) { *a += *b; }
    }

    // 5. post-layernorm.
    let post_w = p.model.to_f32("v.post_ln.weight")?;
    let post_b = p.model.to_f32("v.post_ln.bias")?;
    let x = layer_norm_all(&x, n_embd, &post_w, &post_b, c.eps);

    // 6. The patch sequence is already in 2x2 block order, so the merger just reinterprets four
    // consecutive n_embd rows as one 4*n_embd token.
    let feat = n_embd * m * m;
    anyhow::ensure!(x.len() == n_merged * feat, "merge shape mismatch");

    // 7. merger: mm.0 (4*n_embd -> 4*n_embd) + GELU + mm.2 (4*n_embd -> projection_dim).
    let mm0 = p.model.tensor("mm.0.weight")?;
    let mm0_b = p.model.tensor("mm.0.bias")?;
    let mut proj = vec![0f32; n_merged * feat];
    matmul(&mm0, &x, n_merged, &mut proj);
    add_bias_rows(&mut proj, &mm0_b, feat);
    proj.par_iter_mut().for_each(|v| *v = activate(c.ffn, *v));
    let mm2 = p.model.tensor("mm.2.weight")?;
    let mm2_b = p.model.tensor("mm.2.bias")?;
    let mut out = vec![0f32; n_merged * c.projection_dim];
    matmul(&mm2, &proj, n_merged, &mut out);
    add_bias_rows(&mut out, &mm2_b, c.projection_dim);

    rows(out, n_merged, c.projection_dim)
}

/// Gemma 4 vision tower: `2*x-1` patches, x/y learned position tables, RMS ViT with split NEOX RoPE,
/// 3x3 average pooling, std bias/scale, RMS norm and `mm.input_projection`.
fn encode_gemma4v(p: &VisionProjector, img: &PreprocessedImage) -> anyhow::Result<Vec<Vec<f32>>> {
    let c = &p.model.cfg;
    let (nx, ny, mx, my) = merge_shape(c, img)?;
    let n_patches = nx * ny;
    let n_embd = c.n_embd;
    let patch_area = c.patch_size * c.patch_size * 3;
    let w = rows_f32(&p.model.tensor_as("v.patch_embd.weight", Some(patch_area))?);
    let mut x = vec![0f32; n_patches * n_embd];
    x.par_chunks_mut(n_embd).enumerate().for_each(|(q, xs)| {
        let px = q % nx;
        let py = q / nx;
        let mut patch = vec![0f32; patch_area];
        for ky in 0..c.patch_size {
            for kx in 0..c.patch_size {
                for ch in 0..3 {
                    let idx = ((py * c.patch_size + ky) * img.width + px * c.patch_size + kx) * 3 + ch;
                    patch[kx + c.patch_size * ky + c.patch_size * c.patch_size * ch] = 2.0 * img.rgb[idx] - 1.0;
                }
            }
        }
        for (o, r) in w.chunks_exact(patch_area).enumerate() {
            xs[o] = r.iter().zip(&patch).map(|(a, b)| a * b).sum();
        }
    });

    if dbg() { eprintln!("g4 inp sum = {} row0 = {:?}", x.iter().sum::<f32>(), &x[..3]); }
    let pos = p.model.to_f32("v.position_embd.weight")?;
    anyhow::ensure!(pos.len() % (2 * n_embd) == 0, "position_embd size {} is not 2*n_embd*n_pos", pos.len());
    let pos_size = pos.len() / (2 * n_embd);
    x.par_chunks_mut(n_embd).enumerate().for_each(|(q, xs)| {
        let px = q % nx;
        let py = q / nx;
        for (o, v) in xs.iter_mut().enumerate() {
            *v += pos[o + n_embd * px] + pos[o + n_embd * (pos_size + py)];
        }
    });
    if dbg() { eprintln!("g4 pos sum = {} row0 = {:?}", x.iter().sum::<f32>(), &x[..3]); }

    let half = c.d_head / 2;
    for il in 0..c.n_layer {
        let ln1 = p.model.to_f32(&format!("v.blk.{il}.ln1.weight"))?;
        let h = rms_norm_all(&x, n_embd, &ln1, c.eps);
        if dbg() && il == 0 { eprintln!("g4 ln1 sum = {} row0 = {:?}", h.iter().sum::<f32>(), &h[..3]); }
        let q_w = p.model.tensor(&format!("v.blk.{il}.attn_q.weight"))?;
        let k_w = p.model.tensor(&format!("v.blk.{il}.attn_k.weight"))?;
        let v_w = p.model.tensor(&format!("v.blk.{il}.attn_v.weight"))?;
        let (mut q, mut k, mut v) = (vec![0f32; n_patches * n_embd], vec![0f32; n_patches * n_embd], vec![0f32; n_patches * n_embd]);
        matmul(&q_w, &h, n_patches, &mut q);
        matmul(&k_w, &h, n_patches, &mut k);
        matmul(&v_w, &h, n_patches, &mut v);

        let q_norm = p.model.to_f32(&format!("v.blk.{il}.attn_q_norm.weight"))?;
        let k_norm = p.model.to_f32(&format!("v.blk.{il}.attn_k_norm.weight"))?;
        q.par_chunks_mut(n_embd).enumerate().for_each(|(t, row)| {
            let px = t % nx;
            let py = t / nx;
            for head in row.chunks_exact_mut(c.d_head) { rms_norm_nw(head, &q_norm, c.eps); }
            for head in row.chunks_exact_mut(c.d_head) {
                ops::rope_neox(&mut head[..half], half, px, c.rope_theta);
                ops::rope_neox(&mut head[half..], half, py, c.rope_theta);
            }
        });
        k.par_chunks_mut(n_embd).enumerate().for_each(|(t, row)| {
            let px = t % nx;
            let py = t / nx;
            for head in row.chunks_exact_mut(c.d_head) { rms_norm_nw(head, &k_norm, c.eps); }
            for head in row.chunks_exact_mut(c.d_head) {
                ops::rope_neox(&mut head[..half], half, px, c.rope_theta);
                ops::rope_neox(&mut head[half..], half, py, c.rope_theta);
            }
        });
        v.par_chunks_mut(n_embd).for_each(|row| {
            for head in row.chunks_exact_mut(c.d_head) { rms_norm_nw(head, &[], c.eps); }
        });

        let attn = attention(&q, &k, &v, n_patches, c.n_head, c.d_head, 1.0);
        let o_w = p.model.tensor(&format!("v.blk.{il}.attn_out.weight"))?;
        let mut attn_out = vec![0f32; n_patches * n_embd];
        matmul(&o_w, &attn, n_patches, &mut attn_out);
        let apn = p.model.to_f32(&format!("v.blk.{il}.attn_post_norm.weight"))?;
        let attn_out = rms_norm_all(&attn_out, n_embd, &apn, c.eps);
        if dbg() && il == 0 { eprintln!("g4 attn_post sum = {} row0 = {:?}", attn_out.iter().sum::<f32>(), &attn_out[..3]); }
        for (a, b) in x.iter_mut().zip(&attn_out) { *a += *b; }

        let ln2 = p.model.to_f32(&format!("v.blk.{il}.ln2.weight"))?;
        let h = rms_norm_all(&x, n_embd, &ln2, c.eps);
        let gate_w = p.model.tensor(&format!("v.blk.{il}.ffn_gate.weight"))?;
        let up_w = p.model.tensor(&format!("v.blk.{il}.ffn_up.weight"))?;
        let down_w = p.model.tensor(&format!("v.blk.{il}.ffn_down.weight"))?;
        let (mut gate, mut up, mut down) = (vec![0f32; n_patches * c.n_ff], vec![0f32; n_patches * c.n_ff], vec![0f32; n_patches * n_embd]);
        matmul(&gate_w, &h, n_patches, &mut gate);
        matmul(&up_w, &h, n_patches, &mut up);
        for (u, g) in up.iter_mut().zip(&gate) { *u *= activate(c.ffn, *g); }
        matmul(&down_w, &up, n_patches, &mut down);
        let fpn = p.model.to_f32(&format!("v.blk.{il}.ffn_post_norm.weight"))?;
        let down = rms_norm_all(&down, n_embd, &fpn, c.eps);
        for (a, b) in x.iter_mut().zip(&down) { *a += *b; }
        if dbg() && il == 0 { eprintln!("g4 layer0 sum = {} row0 = {:?}", x.iter().sum::<f32>(), &x[..3]); }
    }
    if dbg() { eprintln!("g4 vit sum = {} row0 = {:?}", x.iter().sum::<f32>(), &x[..3]); }

    // 3x3 non-overlapping average pool, scaled by sqrt(n_embd).
    let (ox, oy) = (mx, my);
    let mut pooled = vec![0f32; ox * oy * n_embd];
    let scale = (n_embd as f32).sqrt();
    pooled.par_chunks_mut(n_embd).enumerate().for_each(|(t, out)| {
        let bx = t % ox;
        let by = t / ox;
        for (j, o) in out.iter_mut().enumerate() {
            let mut s = 0f32;
            for dy in 0..c.n_merge {
                for dx in 0..c.n_merge {
                    let q = (by * c.n_merge + dy) * nx + bx * c.n_merge + dx;
                    s += x[q * n_embd + j];
                }
            }
            *o = s / (c.n_merge * c.n_merge) as f32 * scale;
        }
    });
    if dbg() { eprintln!("g4 pooled sum = {} row0 = {:?}", pooled.iter().sum::<f32>(), &pooled[..3]); }
    let mut y = pooled;
    if p.model.has("v.std_bias") && p.model.has("v.std_scale") {
        let b = p.model.to_f32("v.std_bias")?;
        let s = p.model.to_f32("v.std_scale")?;
        y.par_chunks_mut(n_embd).for_each(|row| for j in 0..n_embd { row[j] = (row[j] - b[j]) * s[j]; });
    }
    if dbg() { eprintln!("g4 std sum = {} row0 = {:?}", y.iter().sum::<f32>(), &y[..3]); }
    let y = rms_norm_nw_all(&y, n_embd, c.eps);
    if dbg() { eprintln!("g4 preproj sum = {} row0 = {:?}", y.iter().sum::<f32>(), &y[..3]); }
    let proj = p.model.tensor("mm.input_projection.weight")?;
    let mut out = vec![0f32; ox * oy * c.projection_dim];
    matmul(&proj, &y, ox * oy, &mut out);
    if dbg() {
        eprintln!("g4 proj sum = {} row0 = {:?}", out.iter().sum::<f32>(), &out[..3]);
        for t in 0..(ox * oy) {
            let r = &out[t * c.projection_dim..(t + 1) * c.projection_dim];
            eprintln!("g4 row{t} first3 = {:?} last3 = {:?}", &r[..3], &r[c.projection_dim - 3..]);
        }
    }
    rows(out, ox * oy, c.projection_dim)
}

/// Gemma 4 unified vision embedder: im2col patches, two LayerNorms, x/y position tables, a third
/// LayerNorm, RMS norm and `mm.input_projection`. No ViT blocks and no pooling.
fn encode_gemma4uv(p: &VisionProjector, img: &PreprocessedImage) -> anyhow::Result<Vec<Vec<f32>>> {
    let c = &p.model.cfg;
    let (nx, ny, _, _) = merge_shape(c, img)?;
    let n_patches = nx * ny;
    let n_embd = c.n_embd;
    let patch_area = c.patch_size * c.patch_size * 3;
    let n1w = p.model.to_f32("v.patch_norm.1.weight")?;
    let n1b = p.model.to_f32("v.patch_norm.1.bias")?;
    let n2w = p.model.to_f32("v.patch_norm.2.weight")?;
    let n2b = p.model.to_f32("v.patch_norm.2.bias")?;
    let n3w = p.model.to_f32("v.patch_norm.3.weight")?;
    let n3b = p.model.to_f32("v.patch_norm.3.bias")?;
    let w = rows_f32(&p.model.tensor_as("v.patch_embd.weight", Some(patch_area))?);
    let bias = p.model.tensor("v.patch_embd.bias")?;
    let mut patch_bias = vec![0f32; n_embd];
    bias.row(0, &mut patch_bias);
    let eps = 1e-5f32;
    let mut x = vec![0f32; n_patches * n_embd];
    x.par_chunks_mut(n_embd).enumerate().for_each(|(q, xs)| {
        let px = q % nx;
        let py = q / nx;
        let mut patch = vec![0f32; patch_area];
        for ky in 0..c.patch_size {
            for kx in 0..c.patch_size {
                for ch in 0..3 {
                    let idx = ((py * c.patch_size + ky) * img.width + px * c.patch_size + kx) * 3 + ch;
                    patch[kx + c.patch_size * ky + c.patch_size * c.patch_size * ch] = img.rgb[idx];
                }
            }
        }
        let mut normed = vec![0f32; patch_area];
        ops::layer_norm(&patch, &n1w, &n1b, eps, &mut normed);
        let mut emb = vec![0f32; n_embd];
        for (o, r) in w.chunks_exact(patch_area).enumerate() {
            emb[o] = r.iter().zip(&normed).map(|(a, b)| a * b).sum::<f32>() + patch_bias[o];
        }
        ops::layer_norm(&emb, &n2w, &n2b, eps, xs);
    });

    let pos = p.model.to_f32("v.position_embd.weight")?;
    anyhow::ensure!(pos.len() % (2 * n_embd) == 0, "position_embd size {} is not 2*n_embd*n_pos", pos.len());
    let pos_size = pos.len() / (2 * n_embd);
    x.par_chunks_mut(n_embd).enumerate().for_each(|(q, xs)| {
        let px = q % nx;
        let py = q / nx;
        for (o, v) in xs.iter_mut().enumerate() {
            *v += pos[o + n_embd * px] + pos[o + n_embd * (pos_size + py)];
        }
    });
    let x = layer_norm_all(&x, n_embd, &n3w, &n3b, eps);
    let x = rms_norm_nw_all(&x, n_embd, c.eps);
    let proj = p.model.tensor("mm.input_projection.weight")?;
    let mut out = vec![0f32; n_patches * c.projection_dim];
    matmul(&proj, &x, n_patches, &mut out);
    rows(out, n_patches, c.projection_dim)
}

/// Inkling 2 vision tower (`inkling2v`): patch conv + bilinear-resized learned position embeddings,
/// prepended CLS token (`v.class_embd + v.class_position_embd.weight`) at index 0, `v.pre_ln`,
/// 23 LayerNorm ViT blocks with 1-indexed 2D RoPE and LayerScale (`ls1`, `ls2`), CLS drop,
/// 2x2 `build_patch_merge_permute`, and `mm.1` -> `GeluErf` -> `mm.2` projector.
fn encode_inkling2v(p: &VisionProjector, img: &PreprocessedImage) -> anyhow::Result<Vec<Vec<f32>>> {
    let c = &p.model.cfg;
    anyhow::ensure!(c.n_merge > 1, "inkling2v: spatial_merge_size must be > 1");
    let m = c.n_merge;
    let (nx, ny, mx, my) = merge_shape(c, img)?;
    let n_patches = nx * ny;
    let n_pos = n_patches + 1;
    let n_merged = mx * my;
    let n_embd = c.n_embd;
    let patch_area = c.patch_size * c.patch_size * 3;

    // 1. Patch convolution (`v.patch_embd.weight`, optional `v.patch_embd.bias`).
    let w0 = rows_f32(&p.model.tensor_as("v.patch_embd.weight", Some(patch_area))?);
    let patch_bias = if p.model.has("v.patch_embd.bias") {
        p.model.to_f32("v.patch_embd.bias")?
    } else {
        vec![0f32; n_embd]
    };
    let mut patches = vec![0f32; n_patches * n_embd];
    patches.par_chunks_mut(n_embd).enumerate().for_each(|(q, xs)| {
        let px = q % nx;
        let py = q / nx;
        let mut patch = vec![0f32; patch_area];
        for ky in 0..c.patch_size {
            for kx in 0..c.patch_size {
                for ch in 0..3 {
                    let idx = ((py * c.patch_size + ky) * img.width + px * c.patch_size + kx) * 3 + ch;
                    patch[kx + c.patch_size * ky + c.patch_size * c.patch_size * ch] = img.rgb[idx];
                }
            }
        }
        for (o, r) in w0.chunks_exact(patch_area).enumerate() {
            xs[o] = r.iter().zip(&patch).map(|(a, b)| a * b).sum::<f32>() + patch_bias[o];
        }
    });

    // 2. Bilinear-resized learned position embeddings (`GGML_SCALE_MODE_BILINEAR`).
    let pos = p.model.to_f32("v.position_embd.weight")?;
    let n_per_side = ((pos.len() / n_embd) as f64).sqrt().round() as usize;
    anyhow::ensure!(n_per_side * n_per_side * n_embd == pos.len(), "position_embd is not square");
    let pos = resize_bilinear_f32(&pos, n_embd, n_per_side, n_per_side, nx, ny);
    patches.par_chunks_mut(n_embd).enumerate().for_each(|(q, xs)| {
        for (o, v) in xs.iter_mut().enumerate() { *v += pos[o + n_embd * q]; }
    });

    // 3. Prepend CLS token (`v.class_embd + v.class_position_embd.weight`) at index 0.
    let cls_emb = p.model.to_f32("v.class_embd")?;
    let cls_pos = p.model.to_f32("v.class_position_embd.weight")?;
    anyhow::ensure!(cls_emb.len() == n_embd && cls_pos.len() == n_embd, "inkling2v: invalid class_embd length");
    let mut x = Vec::with_capacity(n_pos * n_embd);
    for i in 0..n_embd { x.push(cls_emb[i] + cls_pos[i]); }
    x.extend_from_slice(&patches);

    // 4. Pre-LayerNorm (`v.pre_ln`).
    let pre_w = p.model.to_f32("v.pre_ln.weight")?;
    let pre_b = p.model.to_f32("v.pre_ln.bias")?;
    x = layer_norm_all(&x, n_embd, &pre_w, &pre_b, c.eps);

    // 5. ViT transformer blocks with 2D RoPE (CLS at (0, 0), patches 1-indexed) and LayerScale.
    let scale = 1.0 / (c.d_head as f32).sqrt();
    let half = c.d_head / 2;
    let pairs = half / 2;
    let apply_rope_2d = |buf: &mut [f32]| {
        buf.par_chunks_mut(n_embd).enumerate().for_each(|(t, row)| {
            if t == 0 { return; }
            let q = t - 1;
            let pw = ((q % nx) + 1) as f32;
            let ph = ((q / nx) + 1) as f32;
            for head in row.chunks_exact_mut(c.d_head) {
                for i in 0..pairs {
                    let freq = c.rope_theta.powf(-2.0 * i as f32 / half as f32);
                    let (sw, cw) = (pw * freq).sin_cos();
                    let (x0, x1) = (head[2 * i], head[2 * i + 1]);
                    head[2 * i] = x0 * cw - x1 * sw;
                    head[2 * i + 1] = x0 * sw + x1 * cw;
                    let (sh, ch) = (ph * freq).sin_cos();
                    let (y0, y1) = (head[half + 2 * i], head[half + 2 * i + 1]);
                    head[half + 2 * i] = y0 * ch - y1 * sh;
                    head[half + 2 * i + 1] = y0 * sh + y1 * ch;
                }
            }
        });
    };

    for il in 0..c.n_layer {
        let ln1w = p.model.to_f32(&format!("v.blk.{il}.ln1.weight"))?;
        let ln1b = p.model.to_f32(&format!("v.blk.{il}.ln1.bias"))?;
        let h = layer_norm_all(&x, n_embd, &ln1w, &ln1b, c.eps);

        let (mut q, mut k, mut v) = (vec![0f32; n_pos * n_embd], vec![0f32; n_pos * n_embd], vec![0f32; n_pos * n_embd]);
        if p.model.has(&format!("v.blk.{il}.attn_qkv.weight")) {
            let qkv_w = p.model.tensor(&format!("v.blk.{il}.attn_qkv.weight"))?;
            let mut qkv = vec![0f32; n_pos * 3 * n_embd];
            matmul(&qkv_w, &h, n_pos, &mut qkv);
            if p.model.has(&format!("v.blk.{il}.attn_qkv.bias")) {
                let qkv_b = p.model.tensor(&format!("v.blk.{il}.attn_qkv.bias"))?;
                add_bias_rows(&mut qkv, &qkv_b, 3 * n_embd);
            }
            for t in 0..n_pos {
                let row = &qkv[t * 3 * n_embd..(t + 1) * 3 * n_embd];
                q[t * n_embd..(t + 1) * n_embd].copy_from_slice(&row[..n_embd]);
                k[t * n_embd..(t + 1) * n_embd].copy_from_slice(&row[n_embd..2 * n_embd]);
                v[t * n_embd..(t + 1) * n_embd].copy_from_slice(&row[2 * n_embd..]);
            }
        } else {
            let q_w = p.model.tensor(&format!("v.blk.{il}.attn_q.weight"))?;
            let k_w = p.model.tensor(&format!("v.blk.{il}.attn_k.weight"))?;
            let v_w = p.model.tensor(&format!("v.blk.{il}.attn_v.weight"))?;
            matmul(&q_w, &h, n_pos, &mut q);
            matmul(&k_w, &h, n_pos, &mut k);
            matmul(&v_w, &h, n_pos, &mut v);
            if p.model.has(&format!("v.blk.{il}.attn_q.bias")) {
                add_bias_rows(&mut q, &p.model.tensor(&format!("v.blk.{il}.attn_q.bias"))?, n_embd);
            }
            if p.model.has(&format!("v.blk.{il}.attn_k.bias")) {
                add_bias_rows(&mut k, &p.model.tensor(&format!("v.blk.{il}.attn_k.bias"))?, n_embd);
            }
            if p.model.has(&format!("v.blk.{il}.attn_v.bias")) {
                add_bias_rows(&mut v, &p.model.tensor(&format!("v.blk.{il}.attn_v.bias"))?, n_embd);
            }
        }

        apply_rope_2d(&mut q);
        apply_rope_2d(&mut k);

        let attn = attention(&q, &k, &v, n_pos, c.n_head, c.d_head, scale);
        let wo_w = p.model.tensor(&format!("v.blk.{il}.attn_out.weight"))?;
        let mut attn_out = vec![0f32; n_pos * n_embd];
        matmul(&wo_w, &attn, n_pos, &mut attn_out);
        if p.model.has(&format!("v.blk.{il}.attn_out.bias")) {
            add_bias_rows(&mut attn_out, &p.model.tensor(&format!("v.blk.{il}.attn_out.bias"))?, n_embd);
        }
        if p.model.has(&format!("v.blk.{il}.ls1.weight")) {
            let ls1 = p.model.to_f32(&format!("v.blk.{il}.ls1.weight"))?;
            attn_out.par_chunks_mut(n_embd).for_each(|row| {
                for (a, &s) in row.iter_mut().zip(&ls1) { *a *= s; }
            });
        }
        for (a, b) in x.iter_mut().zip(&attn_out) { *a += *b; }

        let ln2w = p.model.to_f32(&format!("v.blk.{il}.ln2.weight"))?;
        let ln2b = p.model.to_f32(&format!("v.blk.{il}.ln2.bias"))?;
        let h = layer_norm_all(&x, n_embd, &ln2w, &ln2b, c.eps);
        let up_w = p.model.tensor(&format!("v.blk.{il}.ffn_up.weight"))?;
        let mut up = vec![0f32; n_pos * c.n_ff];
        matmul(&up_w, &h, n_pos, &mut up);
        if p.model.has(&format!("v.blk.{il}.ffn_up.bias")) {
            add_bias_rows(&mut up, &p.model.tensor(&format!("v.blk.{il}.ffn_up.bias"))?, c.n_ff);
        }
        up.par_iter_mut().for_each(|v| *v = activate(c.ffn, *v));
        let down_w = p.model.tensor(&format!("v.blk.{il}.ffn_down.weight"))?;
        let mut down = vec![0f32; n_pos * n_embd];
        matmul(&down_w, &up, n_pos, &mut down);
        if p.model.has(&format!("v.blk.{il}.ffn_down.bias")) {
            add_bias_rows(&mut down, &p.model.tensor(&format!("v.blk.{il}.ffn_down.bias"))?, n_embd);
        }
        if p.model.has(&format!("v.blk.{il}.ls2.weight")) {
            let ls2 = p.model.to_f32(&format!("v.blk.{il}.ls2.weight"))?;
            down.par_chunks_mut(n_embd).for_each(|row| {
                for (a, &s) in row.iter_mut().zip(&ls2) { *a *= s; }
            });
        }
        for (a, b) in x.iter_mut().zip(&down) { *a += *b; }
    }

    // 6. Drop CLS token (row 0) and apply `build_patch_merge_permute` (`m x m` spatial blocks into `m*m*n_embd`).
    let patches = &x[n_embd..];
    let feat = n_embd * m * m;
    let mut merged = vec![0f32; n_merged * feat];
    merged.par_chunks_mut(feat).enumerate().for_each(|(t, dst)| {
        let bx = t % mx;
        let by = t / mx;
        let mut at = 0;
        for dy in 0..m {
            for dx in 0..m {
                let q = (by * m + dy) * nx + bx * m + dx;
                dst[at..at + n_embd].copy_from_slice(&patches[q * n_embd..(q + 1) * n_embd]);
                at += n_embd;
            }
        }
    });

    // 7. Projector MLP: `mm.1` -> `GeluErf` -> `mm.2`.
    let mm1 = p.model.tensor("mm.1.weight")?;
    let mut proj = vec![0f32; n_merged * mm1.rows];
    matmul(&mm1, &merged, n_merged, &mut proj);
    if p.model.has("mm.1.bias") {
        add_bias_rows(&mut proj, &p.model.tensor("mm.1.bias")?, mm1.rows);
    }
    proj.par_iter_mut().for_each(|v| *v = activate(FfnKind::GeluErf, *v));
    let mm2 = p.model.tensor("mm.2.weight")?;
    let mut out = vec![0f32; n_merged * c.projection_dim];
    matmul(&mm2, &proj, n_merged, &mut out);
    if p.model.has("mm.2.bias") {
        add_bias_rows(&mut out, &p.model.tensor("mm.2.bias")?, c.projection_dim);
    }
    rows(out, n_merged, c.projection_dim)
}

fn muse_positions(pos: &[f32], n_embd: usize, n_per_side: usize, grid_w: usize, grid_h: usize, legacy: bool) -> Vec<f32> {
    if legacy {
        let mut t = vec![0f32; pos.len()];
        for y in 0..n_per_side {
            for x in 0..n_per_side {
                let src = (y + n_per_side * x) * n_embd;
                let dst = (x + n_per_side * y) * n_embd;
                t[dst..dst + n_embd].copy_from_slice(&pos[src..src + n_embd]);
            }
        }
        resize_bilinear_f32(&t, n_embd, n_per_side, n_per_side, grid_w, grid_h)
    } else {
        resize_bilinear_f32(pos, n_embd, n_per_side, n_per_side, grid_w, grid_h)
    }
}

/// Muse Glimmer 1.5 vision tower (`muse-glimmer-1.5`): two-slab patch conv, bilinear-resized learned
/// position embeddings, sparse block-diagonal window attention (every 4th and last layer global), 2D NORM RoPE,
/// pixel-shuffle 2x2 merge, then the 3-layer `mm.0`/`mm.1`/`mm.2` adapter MLP with exact GELU.
fn encode_muse_glimmer(p: &VisionProjector, img: &PreprocessedImage) -> anyhow::Result<Vec<Vec<f32>>> {
    let c = &p.model.cfg;
    anyhow::ensure!(c.n_merge > 0, "muse-glimmer: spatial_merge_size is 0");
    anyhow::ensure!(img.width % c.patch_size == 0 && img.height % c.patch_size == 0,
        "image {}x{} is not aligned to patch {}", img.width, img.height, c.patch_size);
    let (grid_w, grid_h) = (img.width / c.patch_size, img.height / c.patch_size);
    let n_tok = grid_w * grid_h;
    let n_embd = c.n_embd;
    let n_head = c.n_head;
    let d_head = if n_head > 0 { n_embd / n_head } else { 0 };
    anyhow::ensure!(n_head > 0 && n_embd % n_head == 0, "muse-glimmer: bad vision head shape {n_embd}/{n_head}");
    let head_embd = n_head * d_head;
    anyhow::ensure!(head_embd == n_embd, "muse-glimmer: vision head width mismatch");
    let patch_area = c.patch_size * c.patch_size * 3;

    // 1. patch convolution: both temporal slabs sum for a still image; legacy folded
    // `muse-glimmer` projectors carry a single slab.
    let w0 = rows_f32(&p.model.tensor_as("v.patch_embd.weight", Some(patch_area))?);
    let w1 = if c.projector_type != "muse-glimmer" || p.model.has("v.patch_embd.weight.1") {
        Some(rows_f32(&p.model.tensor_as("v.patch_embd.weight.1", Some(patch_area))?))
    } else {
        None
    };
    let mut x = vec![0f32; n_tok * n_embd];
    x.par_chunks_mut(n_embd).enumerate().for_each(|(q, xs)| {
        let (px, py) = (q % grid_w, q / grid_w);
        let mut patch = vec![0f32; patch_area];
        for ky in 0..c.patch_size {
            for kx in 0..c.patch_size {
                for ch in 0..3 {
                    let idx = ((py * c.patch_size + ky) * img.width + px * c.patch_size + kx) * 3 + ch;
                    patch[kx + c.patch_size * ky + c.patch_size * c.patch_size * ch] = img.rgb[idx];
                }
            }
        }
        for o in 0..n_embd {
            let r0 = &w0[o * patch_area..(o + 1) * patch_area];
            xs[o] = crate::weights::dot(r0, &patch)
                + w1.as_ref().map_or(0.0, |w1| crate::weights::dot(&w1[o * patch_area..(o + 1) * patch_area], &patch));
        }
    });

    // 2. learned 2D position embeddings, resized to the patch grid. The legacy
    // `muse-glimmer` projector swaps width and height here, as llama.cpp does.
    let pos = p.model.to_f32("v.position_embd.weight")?;
    let n_per_side = ((pos.len() / n_embd) as f64).sqrt().round() as usize;
    anyhow::ensure!(n_per_side * n_per_side * n_embd == pos.len(), "muse-glimmer: position_embd is not square");
    let pos = muse_positions(&pos, n_embd, n_per_side, grid_w, grid_h, c.projector_type == "muse-glimmer");
    x.par_chunks_mut(n_embd).enumerate().for_each(|(q, xs)| {
        for (o, v) in xs.iter_mut().enumerate() { *v += pos[o + n_embd * q]; }
    });

    // 3. window grouping permutation (rows of n_per_side x n_per_side patch windows) and positions.
    let pgrid = n_per_side;
    let win = pgrid;
    let nwin_h = grid_h.div_ceil(win);
    let nwin_w = grid_w.div_ceil(win);
    let mut sp_perm = Vec::with_capacity(n_tok);
    let mut sp_slens = Vec::new();
    for wy in 0..nwin_h {
        for wx in 0..nwin_w {
            let start = sp_perm.len();
            for hh in 0..win {
                for ww in 0..win {
                    let gy = wy * win + hh;
                    let gx = wx * win + ww;
                    if gy < grid_h && gx < grid_w { sp_perm.push(gy * grid_w + gx); }
                }
            }
            if sp_perm.len() > start { sp_slens.push(sp_perm.len() - start); }
        }
    }
    anyhow::ensure!(sp_perm.len() == n_tok, "muse-glimmer: bad window permutation");
    let mut inv_perm = vec![0usize; n_tok];
    let mut pos_w = vec![0i32; n_tok];
    let mut pos_h = vec![0i32; n_tok];
    for (i, &orig) in sp_perm.iter().enumerate() {
        pos_w[i] = (orig % grid_w) as i32 + 1;
        pos_h[i] = (orig / grid_w) as i32 + 1;
        inv_perm[orig] = i;
    }
    let mut permuted = vec![0f32; n_tok * n_embd];
    permuted.par_chunks_mut(n_embd).enumerate().for_each(|(i, dst)| {
        let src = &x[sp_perm[i] * n_embd..(sp_perm[i] + 1) * n_embd];
        dst.copy_from_slice(src);
    });
    let mut x = permuted;

    // 4. pre-LayerNorm.
    let pre_w = p.model.to_f32("v.pre_ln.weight")?;
    let pre_b = p.model.to_f32("v.pre_ln.bias")?;
    x = layer_norm_all(&x, n_embd, &pre_w, &pre_b, c.eps);

    let scale = 1.0 / (d_head as f32).sqrt();
    let sparse_factor = 4usize;
    let mut group_ranges = Vec::with_capacity(sp_slens.len());
    let mut off = 0usize;
    for &len in &sp_slens { group_ranges.push((off, off + len)); off += len; }
    for il in 0..c.n_layer {
        let ln1w = p.model.to_f32(&format!("v.blk.{il}.ln1.weight"))?;
        let ln1b = p.model.to_f32(&format!("v.blk.{il}.ln1.bias"))?;
        let h = layer_norm_all(&x, n_embd, &ln1w, &ln1b, c.eps);
        let mut q = vec![0f32; n_tok * n_embd];
        matmul(&p.model.tensor(&format!("v.blk.{il}.attn_q.weight"))?, &h, n_tok, &mut q);
        add_bias_rows(&mut q, &p.model.tensor(&format!("v.blk.{il}.attn_q.bias"))?, n_embd);
        let mut k = vec![0f32; n_tok * n_embd];
        matmul(&p.model.tensor(&format!("v.blk.{il}.attn_k.weight"))?, &h, n_tok, &mut k);
        add_bias_rows(&mut k, &p.model.tensor(&format!("v.blk.{il}.attn_k.bias"))?, n_embd);
        let mut v = vec![0f32; n_tok * n_embd];
        matmul(&p.model.tensor(&format!("v.blk.{il}.attn_v.weight"))?, &h, n_tok, &mut v);
        add_bias_rows(&mut v, &p.model.tensor(&format!("v.blk.{il}.attn_v.bias"))?, n_embd);
        let apply_rope = |buf: &mut [f32]| {
            buf.par_chunks_mut(n_embd).enumerate().for_each(|(t, row)| {
                for head in row.chunks_exact_mut(d_head) {
                    ops::rope_vision_norm(head, pos_w[t], pos_h[t], c.rope_theta);
                }
            });
        };
        apply_rope(&mut q);
        apply_rope(&mut k);
        let is_global = il == c.n_layer - 1 || (il + 1) % sparse_factor == 0;
        let ranges: &[(usize, usize)] = if is_global || group_ranges.len() == 1 { &[(0, n_tok)] } else { &group_ranges };
        let att = attention_groups(&q, &k, &v, n_tok, n_head, d_head, scale, ranges);
        let mut ao = vec![0f32; n_tok * n_embd];
        matmul(&p.model.tensor(&format!("v.blk.{il}.attn_out.weight"))?, &att, n_tok, &mut ao);
        add_bias_rows(&mut ao, &p.model.tensor(&format!("v.blk.{il}.attn_out.bias"))?, n_embd);
        for (a, b) in x.iter_mut().zip(&ao) { *a += *b; }

        let ln2w = p.model.to_f32(&format!("v.blk.{il}.ln2.weight"))?;
        let ln2b = p.model.to_f32(&format!("v.blk.{il}.ln2.bias"))?;
        let h = layer_norm_all(&x, n_embd, &ln2w, &ln2b, c.eps);
        let mut up = vec![0f32; n_tok * c.n_ff];
        matmul(&p.model.tensor(&format!("v.blk.{il}.ffn_up.weight"))?, &h, n_tok, &mut up);
        add_bias_rows(&mut up, &p.model.tensor(&format!("v.blk.{il}.ffn_up.bias"))?, c.n_ff);
        up.par_iter_mut().for_each(|v| *v = activate(FfnKind::GeluErf, *v));
        let mut down = vec![0f32; n_tok * n_embd];
        matmul(&p.model.tensor(&format!("v.blk.{il}.ffn_down.weight"))?, &up, n_tok, &mut down);
        add_bias_rows(&mut down, &p.model.tensor(&format!("v.blk.{il}.ffn_down.bias"))?, n_embd);
        for (a, b) in x.iter_mut().zip(&down) { *a += *b; }
    }

    // 5. post-LayerNorm, un-permute to raster order.
    let post_w = p.model.to_f32("v.post_ln.weight")?;
    let post_b = p.model.to_f32("v.post_ln.bias")?;
    let x = layer_norm_all(&x, n_embd, &post_w, &post_b, c.eps);
    let mut raster = vec![0f32; n_tok * n_embd];
    raster.par_chunks_mut(n_embd).enumerate().for_each(|(orig, dst)| {
        let src = &x[inv_perm[orig] * n_embd..(inv_perm[orig] + 1) * n_embd];
        dst.copy_from_slice(src);
    });

    // 6. pixel-shuffle: gather ds x ds spatial neighbours, channel-outer per output token.
    let ds = c.n_merge;
    anyhow::ensure!(grid_w % ds == 0 && grid_h % ds == 0, "muse-glimmer: grid {grid_w}x{grid_h} is not divisible by merge {ds}");
    let (out_w, out_h) = (grid_w / ds, grid_h / ds);
    let n_out = out_w * out_h;
    let feat = n_embd * ds * ds;
    let mut merged = vec![0f32; n_out * feat];
    merged.par_chunks_mut(feat).enumerate().for_each(|(o, row)| {
        let (ox, oy) = (o % out_w, o / out_w);
        for ry in 0..ds {
            for rx in 0..ds {
                let s = ry * ds + rx;
                let src_tok = (oy * ds + ry) * grid_w + (ox * ds + rx);
                let src = &raster[src_tok * n_embd..(src_tok + 1) * n_embd];
                for ch in 0..n_embd { row[ch * ds * ds + s] = src[ch]; }
            }
        }
    });

    // 7. adapter MLP: mm.0 -> GELU(erf) -> mm.1 -> GELU(erf) -> mm.2.
    let mm0 = p.model.tensor("mm.0.weight")?;
    let mut proj = vec![0f32; n_out * mm0.rows];
    matmul(&mm0, &merged, n_out, &mut proj);
    proj.par_iter_mut().for_each(|v| *v = activate(FfnKind::GeluErf, *v));
    let mm1 = p.model.tensor("mm.1.weight")?;
    let mut proj2 = vec![0f32; n_out * mm1.rows];
    matmul(&mm1, &proj, n_out, &mut proj2);
    proj2.par_iter_mut().for_each(|v| *v = activate(FfnKind::GeluErf, *v));
    let mm2 = p.model.tensor("mm.2.weight")?;
    let mut out = vec![0f32; n_out * c.projection_dim];
    matmul(&mm2, &proj2, n_out, &mut out);
    rows(out, n_out, c.projection_dim)
}

/// Attention over independent contiguous token groups (`(start, end)` ranges).
fn attention_groups(q: &[f32], k: &[f32], v: &[f32], n_tok: usize, n_head: usize, d_head: usize, scale: f32, ranges: &[(usize, usize)]) -> Vec<f32> {
    let e = n_head * d_head;
    if ranges.len() == 1 && ranges[0] == (0, n_tok) {
        return attention(q, k, v, n_tok, n_head, d_head, scale);
    }
    let mut out = vec![0f32; n_tok * e];
    for &(a, b) in ranges {
        if b <= a { continue; }
        let part = attention(&q[a * e..b * e], &k[a * e..b * e], &v[a * e..b * e], b - a, n_head, d_head, scale);
        out[a * e..b * e].copy_from_slice(&part);
    }
    out
}

fn rows(out: Vec<f32>, n: usize, dim: usize) -> anyhow::Result<Vec<Vec<f32>>> {
    anyhow::ensure!(out.len() == n * dim, "encoder output {} is not {n}x{dim}", out.len());
    Ok((0..n).map(|t| out[t * dim..(t + 1) * dim].to_vec()).collect())
}

fn activate(f: FfnKind, x: f32) -> f32 {
    match f {
        FfnKind::Gelu => ops::gelu(x),
        FfnKind::GeluErf => 0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2)),
        FfnKind::GeluQuick => ops::gelu_quick(x),
        FfnKind::Silu => ops::silu(x),
    }
}

/// Abramowitz-Stegun 7.1.26, enough for the vision FFN.
fn erf(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let y = 1.0 - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_741) * t - 0.284_496_736) * t + 0.254_829_592) * t * (-x * x).exp();
    if x >= 0.0 { y } else { -y }
}

fn layer_norm_all(x: &[f32], n_embd: usize, w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    x.par_chunks(n_embd).flat_map_iter(|row| {
        let mut o = vec![0f32; n_embd];
        ops::layer_norm(row, w, b, eps, &mut o);
        o.into_iter()
    }).collect()
}

fn rms_norm_all(x: &[f32], n_embd: usize, w: &[f32], eps: f32) -> Vec<f32> {
    x.par_chunks(n_embd).flat_map_iter(|row| {
        let mut o = vec![0f32; n_embd];
        ops::rms_norm(row, w, eps, &mut o);
        o.into_iter()
    }).collect()
}

fn rms_norm_nw_all(x: &[f32], n_embd: usize, eps: f32) -> Vec<f32> {
    x.par_chunks(n_embd).flat_map_iter(|row| {
        let mut o = row.to_vec();
        rms_norm_nw(&mut o, &[], eps);
        o.into_iter()
    }).collect()
}

/// RMS norm over `x`, optionally multiplied by `w` (an empty weight skips the multiply).
fn rms_norm_nw(x: &mut [f32], w: &[f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    if w.is_empty() { for v in x { *v *= s; } }
    else { for (v, wv) in x.iter_mut().zip(w) { *v *= s * wv; } }
}

/// Add a `[cols]` bias row to every row of a flat `[tokens * cols]` tensor.
fn add_bias_rows(out: &mut [f32], bias: &Tensor, cols: usize) {
    let mut b = vec![0f32; cols];
    bias.row(0, &mut b);
    out.par_chunks_mut(cols).for_each(|row| {
        for (v, bv) in row.iter_mut().zip(&b) { *v += *bv; }
    });
}

/// The GPU the encoders run their matmuls and attention on (`--gpu`): backend kind, device and the VRAM that device
/// keeps free (`--vram-margin`, in bytes for that device), plus the opened backend (`Some(None)`: it did not open).
struct VisionGpu {
    at: Option<(Option<String>, usize, usize)>,
    backend: Option<Option<Box<dyn Backend>>>,
}

static GPU_ENABLED: AtomicBool = AtomicBool::new(false);
/// Set by `close_gpu`, until the next `use_gpu`.
static GPU_CLOSED: AtomicBool = AtomicBool::new(false);
/// The target and backend, opened at the first image. Encodes take turns on it.
static GPU: Mutex<VisionGpu> = Mutex::new(VisionGpu { at: None, backend: None });

fn apply_use_gpu<B>(at: &mut Option<(Option<String>, usize, usize)>, backend: &mut Option<Option<B>>, kind: Option<String>, device: usize, margin: usize) {
    if at.as_ref().is_some_and(|(k, d, _)| *k != kind || *d != device) {
        *backend = None;
    }
    *at = Some((kind, device, margin));
}

/// Run the encoders on GPU `device` of backend `kind` (`None`: CUDA, else Vulkan), keeping `margin` bytes of its VRAM
/// free as the rest of the run does (`Backend::set_vram_margin`). `STRATA_VISION_CPU` keeps the CPU. May be called
/// again on `/api/load` when `device` or `vram_margin` changes.
pub fn use_gpu(kind: Option<String>, device: usize, margin: usize) {
    if std::env::var_os("STRATA_VISION_CPU").is_none() {
        let mut g = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let VisionGpu { at, backend } = &mut *g;
        apply_use_gpu(at, backend, kind, device, margin);
        GPU_ENABLED.store(true, Relaxed);
        GPU_CLOSED.store(false, Relaxed);
    }
}

/// Keep the encoders off the GPU from their next operation on: a card failed and its state is unknown.
pub fn close_gpu() { GPU_CLOSED.store(true, Relaxed) }

/// Whether GPU vision encoding is enabled (`use_gpu` was called and `STRATA_VISION_CPU` is not set).
pub fn gpu_enabled() -> bool { GPU_ENABLED.load(Relaxed) }

fn is_oom_error(e: &anyhow::Error) -> bool {
    if let Some(err) = e.downcast_ref::<cudarc::driver::result::DriverError>() {
        return err.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY;
    }
    if let Some(err) = e.downcast_ref::<ash::vk::Result>() {
        return matches!(*err, ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY);
    }
    if e.downcast_ref::<std::io::Error>().is_some_and(|err| err.kind() == std::io::ErrorKind::OutOfMemory) {
        return true;
    }
    // HIP and some backend wrappers expose only a diagnostic string.
    let s = format!("{e:#}").to_lowercase().replace('_', " ");
    s.rsplit(':').next().is_some_and(|msg| msg.trim() == "device memory")
        || s.split(|c: char| !c.is_ascii_alphanumeric()).any(|word| word == "oom")
        || ["out of memory", "outofmemory", "out of device memory", "out of host memory",
            "allocation failed", "alloc failed", "failed to allocate", "insufficient device memory",
            "not enough device memory", "device memory exhausted", "hiperrormemoryallocation"].iter().any(|k| s.contains(k))
}

fn gpu_failure<B>(backend: &mut Option<B>, off: &AtomicBool, error: &anyhow::Error) {
    if is_oom_error(error) {
        *backend = None;
    } else {
        off.store(true, Relaxed);
    }
}

/// `f` on the encoder's GPU; `None` without one, or when `f` fails, so the caller runs the CPU code. A non-OOM
/// failure sets `off` so an unsupported shape/kernel stays on the CPU; transient OOMs can retry once VRAM is free.
fn on_gpu<T>(off: &AtomicBool, f: impl FnOnce(&dyn Backend) -> anyhow::Result<T>) -> Option<T> {
    if !GPU_ENABLED.load(Relaxed) || off.load(Relaxed) { return None; }
    let mut g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    // Asked with the lock held: an operation that waited for it does not start any more.
    if GPU_CLOSED.load(Relaxed) { return None; }
    let VisionGpu { at, backend } = &mut *g;
    let (kind, device, margin) = at.as_ref()?;
    if backend.is_none() {
        match crate::backend::open(kind.as_deref(), *device) {
            Ok(b) => *backend = Some(Some(b)),
            Err(e) => {
                crate::say!("vision: no GPU ({e:#}), images encode on the CPU");
                if !is_oom_error(&e) { *backend = Some(None); }
                return None;
            }
        }
    }
    let b = backend.as_ref()?.as_deref()?;
    // Every buffer of the encoder keeps the run's `--vram-margin` free, as the rest of the model does. 0 (no margin)
    // leaves the backend as it was.
    b.set_vram_margin(*margin);
    f(b).inspect_err(|e| {
        gpu_failure(backend, off, e);
        crate::say!("vision: {e:#}; that part runs on the CPU");
    }).ok()
}

/// Set once `matmul` or `attention` failed on the GPU for another reason than memory.
static STEPS_OFF: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];

/// The rows of `w` as f32, one after another.
fn rows_f32(w: &Tensor) -> Vec<f32> {
    let mut f = vec![0f32; w.rows * w.cols];
    f.par_chunks_mut(w.cols).enumerate().for_each(|(r, row)| w.row(r, row));
    f
}

fn f32_bytes(x: &[f32]) -> &[u8] {
    // SAFETY: any f32 is 4 plain bytes; u8 has no alignment.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), 4 * x.len()) }
}

fn put(b: &dyn Backend, x: &[f32]) -> anyhow::Result<crate::backend::Buf> {
    let buf = b.alloc(4 * x.len())?;
    b.htod(f32_bytes(x), &buf, 0)?;
    Ok(buf)
}

fn get(b: &dyn Backend, buf: &crate::backend::Buf, out: &mut [f32]) -> anyhow::Result<()> {
    // SAFETY: as in f32_bytes; every byte pattern is a valid f32.
    b.dtoh(buf, 0, unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), 4 * out.len()) })
}

/// `w` on the GPU and the column count it has there. The GEMM takes columns in steps of 64; a weight with other widths
/// (Qwen3-VL's ffn_down: 4304) goes up with zero columns added (BF16 and F32 as they are, other types as F32), and x
/// needs them too.
/// A quantized type whose GEMM rounds x to int8 (128 columns at a time, one scale per 32 values) goes up as F32 as
/// well: a few values of a vision transformer's rows are far larger than the rest, which then lose most of their bits.
/// On a Q8_0 Qwen3-VL projector the features came out 2.5% off the CPU's, single ones 40%; with float x 0.2%.
fn upload_weight(b: &dyn Backend, w: &Tensor) -> anyhow::Result<(GpuTensor, usize)> {
    let cols = w.cols.next_multiple_of(64);
    Ok(if w.cols % 64 == 0 && !(b.int8_gemm(w.ty) && w.cols % 128 == 0) { (b.upload_with_use(w, crate::backend::WeightUse::Matrix)?, w.cols) } else if matches!(w.ty, GgmlType::BF16 | GgmlType::F32) {
        let (rb, pb) = (w.data.len() / w.rows, w.data.len() / w.rows / w.cols * cols);
        let mut raw = vec![0u8; w.rows * pb];
        for (d, s) in raw.chunks_exact_mut(pb).zip(w.data.chunks_exact(rb)) { d[..rb].copy_from_slice(s); }
        let buf = b.alloc(raw.len())?;
        b.htod(&raw, &buf, 0)?;
        (GpuTensor::new(w.ty, w.rows, cols, buf).with_scale(w.scale), cols)
    } else {
        let mut f = vec![0f32; w.rows * cols];
        f.par_chunks_mut(cols).enumerate().for_each(|(r, row)| w.row(r, &mut row[..w.cols]));
        (GpuTensor::new(GgmlType::F32, w.rows, cols, put(b, &f)?), cols)
    })
}

/// Qwen3-VL transformer blocks on the GPU, as the CPU loop in `encode_qwen3vl` does them. x goes up once and comes
/// back once: with each matmul and the attention on their own, the host copies took most of the time (#149).
fn qwen3vl_blocks_gpu(b: &dyn Backend, p: &VisionProjector, x: &mut [f32], n: usize, mx: usize) -> anyhow::Result<()> {
    let c = &p.model.cfg;
    let e = c.n_embd;
    anyhow::ensure!(n <= 65535 && x.len() == n * e && c.n_head * c.d_head == e, "vision: {n} patches or the head shape do not fit the GPU blocks");
    let act = match c.ffn { FfnKind::Gelu => 1, FfnKind::GeluErf => 2, FfnKind::GeluQuick => 3, FfnKind::Silu => 4 };
    // Five [n][e] buffers; the FFN runs `R` rows at a time, so its wide middle stays small (the text model has most of
    // the VRAM). h holds the norms and the attention output, q the projections back to e.
    const R: usize = 2048;
    let ff = c.n_ff.next_multiple_of(64);
    let xb = put(b, x)?;
    let [h, q, k, v] = [(); 4].map(|_| b.alloc(4 * n * e));
    let (h, q, k, v) = (h?, q?, k?, v?);
    let up = b.alloc(4 * R.min(n) * ff)?;
    b.memset(&up)?; // the padding columns stay 0
    let vec = |name: String| p.model.to_f32(&name).and_then(|f| put(b, &f));
    let f = |buf: &crate::backend::Buf, row: usize, width: usize| buf.addr() + (4 * row * width) as u64;
    // y = act(W src + bias) for rows r..r + m; src rows `xs` floats apart, y rows `ys`.
    let linear = |gw: &GpuTensor, bias: u64, m: usize, src: u64, xs: usize, y: u64, ys: usize, act: i32| -> anyhow::Result<()> {
        b.gemm_dense(gw, m, src, xs, y, ys, 0)?;
        b.vit_bias(y, ys, bias, m, gw.rows, act)
    };
    let scale = 1.0 / (c.d_head as f32).sqrt();
    for il in 0..c.n_layer {
        let name = |s: &str| format!("v.blk.{il}.{s}");
        let w = |s: &str| p.model.tensor(&name(s)).and_then(|t| upload_weight(b, &t)).map(|(g, _)| g);
        b.vit_norm(xb.addr(), h.addr(), vec(name("ln1.weight"))?.addr(), vec(name("ln1.bias"))?.addr(), n, e, c.eps)?;
        // The kernels do not bound-check: a mmproj with other shapes must stop here (the CPU path then runs).
        let shape = |s: &str, cols: usize, rows: usize| -> anyhow::Result<()> {
            let t = p.model.tensor(&name(s))?;
            anyhow::ensure!(t.cols == cols && t.rows == rows, "vision: {s} is {}x{}, not {cols}x{rows}", t.cols, t.rows);
            Ok(())
        };
        for (s, cols, rows) in [("attn_qkv.weight", e, 3 * e), ("attn_out.weight", e, e), ("ffn_up.weight", e, c.n_ff), ("ffn_down.weight", c.n_ff, e)] {
            shape(s, cols, rows)?;
        }
        for (s, len) in [("ln1.weight", e), ("ln1.bias", e), ("ln2.weight", e), ("ln2.bias", e), ("attn_qkv.bias", 3 * e), ("attn_out.bias", e), ("ffn_up.bias", c.n_ff), ("ffn_down.bias", e)] {
            anyhow::ensure!(p.model.to_f32(&name(s))?.len() == len, "vision: {s} is not {len} long");
        }
        let qkv = p.model.tensor(&name("attn_qkv.weight"))?;
        let qkv_b = vec(name("attn_qkv.bias"))?;
        let rb = qkv.data.len() / qkv.rows;
        let mut keep = Vec::new();
        for (j, dst) in [&q, &k, &v].into_iter().enumerate() {
            let wj = Tensor { ty: qkv.ty, cols: qkv.cols, rows: e, data: &qkv.data[j * e * rb..(j + 1) * e * rb], scale: qkv.scale };
            keep.push(upload_weight(b, &wj)?.0);
            linear(&keep[j], qkv_b.addr() + (4 * j * e) as u64, n, h.addr(), e, dst.addr(), e, 0)?;
        }
        b.vit_rope(q.addr(), n, c.n_head, c.d_head, c.n_merge, mx, 10000.0)?;
        b.vit_rope(k.addr(), n, c.n_head, c.d_head, c.n_merge, mx, 10000.0)?;
        b.vit_attn(q.addr(), k.addr(), v.addr(), h.addr(), n, c.n_head, c.d_head, scale)?;
        let (wo, ob) = (w("attn_out.weight")?, vec(name("attn_out.bias"))?);
        linear(&wo, ob.addr(), n, h.addr(), e, q.addr(), e, 0)?;
        b.add(xb.addr(), q.addr(), n * e)?;
        b.vit_norm(xb.addr(), h.addr(), vec(name("ln2.weight"))?.addr(), vec(name("ln2.bias"))?.addr(), n, e, c.eps)?;
        let (wu, ub, wd, db) = (w("ffn_up.weight")?, vec(name("ffn_up.bias"))?, w("ffn_down.weight")?, vec(name("ffn_down.bias"))?);
        for r in (0..n).step_by(R) {
            let m = R.min(n - r);
            linear(&wu, ub.addr(), m, f(&h, r, e), e, up.addr(), ff, act)?;
            linear(&wd, db.addr(), m, up.addr(), ff, f(&q, r, e), e, 0)?;
        }
        b.add(xb.addr(), q.addr(), n * e)?;
        // This layer's weights are freed at the end of the iteration: its kernels must be done by then.
        b.sync()?;
    }
    get(b, &xb, x)
}

/// `out = w x` for `n` rows of x: on the GPU when there is one (the weight is uploaded for this call: each is used
/// once an image), else `Tensor::matmul`.
fn matmul(w: &Tensor, x: &[f32], n: usize, out: &mut [f32]) {
    // The GPU path does not bound-check like the CPU slices do: a mmproj with mismatched shapes must stop here.
    assert!(x.len() == n * w.cols && out.len() == n * w.rows, "vision matmul: shape mismatch");
    let done = on_gpu(&STEPS_OFF[0], |b| {
        let (gw, cols) = upload_weight(b, w)?;
        let xb = if cols == w.cols { put(b, x)? } else {
            let mut p = vec![0f32; n * cols];
            p.par_chunks_mut(cols).zip(x.par_chunks_exact(w.cols)).for_each(|(d, s)| d[..w.cols].copy_from_slice(s));
            put(b, &p)?
        };
        let y = b.alloc(4 * out.len())?;
        b.gemm_dense(&gw, n, xb.addr(), cols, y.addr(), w.rows, 0)?;
        get(b, &y, out)
    });
    if done.is_none() { w.matmul_tiled(x, n, out); }
}

/// Unmasked attention over `n` rows of `n_head` heads (`[n][n_head][d_head]`): on the GPU when there is one.
fn attention(q: &[f32], k: &[f32], v: &[f32], n: usize, n_head: usize, d_head: usize, scale: f32) -> Vec<f32> {
    let mut out = vec![0f32; n * n_head * d_head];
    assert!(q.len() == out.len() && k.len() == out.len() && v.len() == out.len(), "vision attention: shape mismatch");
    let done = on_gpu(&STEPS_OFF[1], |b| {
        let (qb, kb, vb, ob) = (put(b, q)?, put(b, k)?, put(b, v)?, b.alloc(4 * out.len())?);
        b.vit_attn(qb.addr(), kb.addr(), vb.addr(), ob.addr(), n, n_head, d_head, scale)?;
        get(b, &ob, &mut out)
    });
    if done.is_some() { return out; }
    attention_cpu(q, k, v, n, n_head, d_head, n, scale, &mut out);
    out
}

/// Head-major tiled CPU attention: transposes Q/K to `[n_head][n][d_head]` and V to `[n_head][d_head][n]` so both
/// `Q * K^T` and `S * V` run as contiguous register-blocked GEMMs instead of striding across all heads per token.
fn attention_cpu(q: &[f32], k: &[f32], v: &[f32], n: usize, n_head: usize, d_head: usize, chunk: usize, scale: f32, out: &mut [f32]) {
    let n_embd = n_head * d_head;
    let hd = n * d_head;
    let mut qh = vec![0f32; n_head * hd];
    let mut kh = vec![0f32; n_head * hd];
    let mut vht = vec![0f32; n_head * hd];
    qh.par_chunks_mut(hd).zip(kh.par_chunks_mut(hd)).zip(vht.par_chunks_mut(hd)).enumerate().for_each(|(h, ((q_dst, k_dst), v_dst))| {
        let off = h * d_head;
        for t in 0..n {
            let base = t * n_embd + off;
            q_dst[t * d_head..(t + 1) * d_head].copy_from_slice(&q[base..base + d_head]);
            k_dst[t * d_head..(t + 1) * d_head].copy_from_slice(&k[base..base + d_head]);
            for d in 0..d_head {
                v_dst[d * n + t] = v[base + d];
            }
        }
    });
    // BQ = 16 keeps each thread's `BQ * n` score tile (~512 KB at n=8160) inside L2 cache.
    const BQ: usize = 16;
    let mut oh = vec![0f32; n_head * hd];
    oh.par_chunks_mut(hd).enumerate().for_each(|(h, o_head)| {
        let q_h = &qh[h * hd..(h + 1) * hd];
        let k_h = &kh[h * hd..(h + 1) * hd];
        let v_h = &vht[h * hd..(h + 1) * hd];
        o_head.par_chunks_mut(BQ * d_head).enumerate().for_each_init(|| vec![0f32; BQ * n], |scores, (bi, o_blk)| {
            let q0 = bi * BQ;
            let bq = o_blk.len() / d_head;
            let q_blk = &q_h[q0 * d_head..(q0 + bq) * d_head];
            let s_blk = &mut scores[..bq * n];
            crate::weights::sgemm_nt(q_blk, k_h, s_blk, bq, n, d_head, n, scale);
            for (qi, row) in s_blk.chunks_exact_mut(n).enumerate() {
                // Whisper sees all previous chunks and its entire current chunk.
                let end = (((q0 + qi) / chunk + 1) * chunk).min(n);
                row[end..].fill(0.);
                ops::softmax(&mut row[..end]);
            }
            crate::weights::sgemm_nt(s_blk, v_h, o_blk, bq, d_head, n, d_head, 1.0);
        });
    });
    out.par_chunks_mut(n_embd).enumerate().for_each(|(t, dst)| {
        for h in 0..n_head {
            dst[h * d_head..(h + 1) * d_head].copy_from_slice(&oh[h * hd + t * d_head..h * hd + (t + 1) * d_head]);
        }
    });
}

/// Run the encoder for an image and return features plus the token grid (`nx, ny`).
pub fn encode_image(projector: &VisionProjector, img: &Rgb) -> anyhow::Result<(Vec<Vec<f32>>, usize, usize)> {
    let pre = projector.preprocess(img).context("preprocess image")?;
    let (nx, ny) = if projector.cfg().kind == ProjectorKind::MiniCpmO55 {
        let cell = projector.cfg().merge_align();
        (pre.width / cell, pre.height / cell)
    } else if projector.cfg().kind == ProjectorKind::DeepSeek41V {
        (deepseek::tokens(pre.width, pre.height, projector.cfg().merge_align()), 1)
    } else if projector.cfg().kind == ProjectorKind::Pixtral {
        let cell = projector.cfg().merge_align();
        (pixtral::tokens(pre.width / cell, pre.height / cell), 1)
    } else {
        projector.count_tokens(pre.width, pre.height)?
    };
    let feats = projector.encode(&pre)?;
    anyhow::ensure!(feats.len() == nx * ny, "encoder returned {} tokens, expected {}x{}", feats.len(), nx, ny);
    Ok((feats, nx, ny))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_muse_transposes_positions_before_resizing() {
        let grid = [1., 2., 3., 4.];
        assert_eq!(muse_positions(&grid, 1, 2, 3, 2, true), resize_bilinear_f32(&[1., 3., 2., 4.], 1, 2, 2, 3, 2));
        assert_eq!(muse_positions(&grid, 1, 2, 3, 2, false), resize_bilinear_f32(&grid, 1, 2, 2, 3, 2));
    }

    #[test]
    fn detects_oom_errors() {
        assert!(is_oom_error(&anyhow::anyhow!("CUDA_ERROR_OUT_OF_MEMORY")));
        assert!(is_oom_error(&anyhow::anyhow!("alloc failed: out of memory")));
        assert!(is_oom_error(&anyhow::anyhow!("VK_ERROR_OUT_OF_DEVICE_MEMORY")));
        assert!(!is_oom_error(&anyhow::anyhow!("vit_attn: head dim 256 not supported")));
    }

    #[test]
    fn use_gpu_updates_margin_and_resets_backend_on_target_change() {
        let mut at = None;
        let mut backend: Option<Option<u32>> = None;
        apply_use_gpu(&mut at, &mut backend, None, 0, 512 << 20);
        assert_eq!(at, Some((None, 0, 512 << 20)));
        assert_eq!(backend, None);

        // Updating only the margin keeps the already-opened backend handle so `on_gpu` applies the new margin.
        backend = Some(Some(42));
        apply_use_gpu(&mut at, &mut backend, None, 0, 256 << 20);
        assert_eq!(at, Some((None, 0, 256 << 20)));
        assert_eq!(backend, Some(Some(42)));

        // Switching GPU device discards the cached backend (so the new device is opened on next encode).
        apply_use_gpu(&mut at, &mut backend, None, 1, 1024 << 20);
        assert_eq!(at, Some((None, 1, 1024 << 20)));
        assert_eq!(backend, None);

        // Switching backend kind also discards a cached backend (including a prior `Some(None)` open failure).
        backend = Some(None);
        apply_use_gpu(&mut at, &mut backend, Some("vulkan".into()), 1, 0);
        assert_eq!(at, Some((Some("vulkan".into()), 1, 0)));
        assert_eq!(backend, None);
    }

    #[test]
    fn allocation_failures_discard_backend_for_retry() {
        let off = AtomicBool::new(false);
        let vk_oom = anyhow::Error::from(ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY).context("allocate buffer");
        assert!(is_oom_error(&vk_oom));
        for msg in ["memory allocation failed", "OOM", "allocation failed", "insufficient device memory", "device memory"] {
            let mut backend = Some(());
            gpu_failure(&mut backend, &off, &anyhow::anyhow!(msg));
            assert!(backend.is_none() && !off.load(Relaxed), "{msg}");
        }
        let mut backend = Some(());
        gpu_failure(&mut backend, &off, &anyhow::anyhow!("invalid device memory address"));
        assert!(backend.is_some() && off.load(Relaxed));
    }

    #[test]
    fn attention_cpu_matches_reference() {
        let (n, n_head, d_head) = (73, 4, 72);
        let scale = 1.0 / (d_head as f32).sqrt();
        let len = n * n_head * d_head;
        let q: Vec<f32> = (0..len).map(|i| ((i * 17 + 3) % 97) as f32 * 0.01 - 0.5).collect();
        let k: Vec<f32> = (0..len).map(|i| ((i * 31 + 7) % 89) as f32 * 0.01 - 0.4).collect();
        let v: Vec<f32> = (0..len).map(|i| ((i * 13 + 5) % 83) as f32 * 0.01 - 0.3).collect();
        let mut got = vec![0f32; len];
        attention_cpu(&q, &k, &v, n, n_head, d_head, n, scale, &mut got);
        let mut expected = vec![0f32; len];
        let mut scores = vec![0f32; n];
        for t in 0..n {
            for h in 0..n_head {
                let qh = &q[t * n_head * d_head + h * d_head..][..d_head];
                for s in 0..n {
                    let kh = &k[s * n_head * d_head + h * d_head..][..d_head];
                    scores[s] = crate::weights::dot(qh, kh) * scale;
                }
                ops::softmax(&mut scores);
                let oh = &mut expected[t * n_head * d_head + h * d_head..][..d_head];
                for s in 0..n {
                    let vh = &v[s * n_head * d_head + h * d_head..][..d_head];
                    for (a, b) in oh.iter_mut().zip(vh) { *a += scores[s] * b; }
                }
            }
        }
        let max_err = got.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max_err < 1e-5, "max_err = {max_err}");
    }
}

