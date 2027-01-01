//! Vision projector tests against the local Qwen3.5-2B mmproj. Skipped when the file is absent.

mod common;
use rusting_strata::gguf::Gguf;
use rusting_strata::model::{Model, State};
use rusting_strata::ops;
use rusting_strata::tokenizer::Tokenizer;
use rusting_strata::vision::{PreprocessedImage, VisionProjector, expand_images};
use std::path::{Path, PathBuf};

const MMPROJ: &str = "/mnt/ollama/models/.studio_links/9a9ae26c56/qwen3.5-2b-mmproj.gguf";
const GEMMA4_MMPROJ: &str = "/home/vasylt/models/gemma4-26b/mmproj-F16.gguf";
const GEMMA4UV_MMPROJ: &str = "/home/vasylt/models/gemma4-uv-0.8b/gemma-4-unified-0.8B-tiny.mmproj-f16.gguf";
const GEMMA4UV_MODEL: &str = "/home/vasylt/models/gemma4-uv-0.8b/gemma-4-unified-0.8B-tiny.Q2_K.gguf";
const TEXT_MODEL: &str = "/mnt/ollama/models/.studio_links/9a9ae26c56/qwen3.5-2b.gguf";

fn text_model() -> Option<PathBuf> {
    let p = PathBuf::from(std::env::var("STRATA_VISION_TEXT_MODEL").unwrap_or_else(|_| TEXT_MODEL.into()));
    if p.exists() { Some(p) } else { eprintln!("skip: {} missing", p.display()); None }
}

fn projector() -> Option<VisionProjector> {
    if !Path::new(MMPROJ).exists() { return None; }
    Some(VisionProjector::open(Path::new(MMPROJ)).expect("open mmproj"))
}

fn gemma4_projector() -> Option<VisionProjector> {
    let p = std::env::var("STRATA_GEMMA4_MMPROJ").unwrap_or_else(|_| GEMMA4_MMPROJ.into());
    if !Path::new(&p).exists() { eprintln!("skip: {p} missing"); return None; }
    Some(VisionProjector::open(Path::new(&p)).expect("open gemma4 mmproj"))
}

fn gemma4uv_projector() -> Option<VisionProjector> {
    let p = std::env::var("STRATA_GEMMA4UV_MMPROJ").unwrap_or_else(|_| GEMMA4UV_MMPROJ.into());
    if !Path::new(&p).exists() { eprintln!("skip: {p} missing"); return None; }
    Some(VisionProjector::open(Path::new(&p)).expect("open gemma4uv mmproj"))
}

#[test]
fn qwen35_2b_white_64x64_sum() {
    let Some(p) = projector() else { eprintln!("skip: {MMPROJ} missing"); return; };
    let img = image::RgbImage::from_pixel(64, 64, image::Rgb([255, 255, 255]));
    let c = p.cfg();
    let pre = PreprocessedImage::from_u8(64, 64, img.as_raw(), c.image_mean, c.image_std).unwrap();
    let feats = p.encode(&pre).unwrap();
    assert_eq!(feats.len(), 4, "64x64 -> 4x4 patches -> 2x2 merged tokens");
    assert!(feats.iter().all(|r| r.len() == c.projection_dim));
    let sum: f32 = feats.iter().flatten().sum();
    // llama-mtmd-debug -p encode -n 64 --image white: sum = -9.838478, first row
    // [0.1083, 0.1155, 0.0651, ...]. The remaining difference is F16 weight-dot accumulation order.
    assert!((sum - -9.838_478).abs() < 0.15, "sum {sum} vs llama.cpp -9.838478");
    assert!((feats[0][0] - 0.1083).abs() < 5e-3);
    assert!((feats[0][1] - 0.1155).abs() < 5e-3);
    assert!((feats[0][2] - 0.0651).abs() < 5e-3);
}

#[test]
fn qwen35_2b_preprocess_grid() {
    let Some(p) = projector() else { eprintln!("skip: {MMPROJ} missing"); return; };
    let img = image::RgbImage::from_pixel(64, 64, image::Rgb([128, 128, 128]));
    let pre = p.preprocess(&img).unwrap();
    // 64x64 is below 8 image tokens, so smart resize grows it to 96x96 (3x3 merged tokens).
    assert_eq!((pre.width, pre.height), (96, 96));
    assert_eq!(p.count_tokens(pre.width, pre.height).unwrap(), (3, 3));
    let feats = p.encode(&pre).unwrap();
    assert_eq!(feats.len(), 9);
}

#[test]
fn qwen35_2b_red_image_predicts_red() {
    let Some(p) = projector() else { return };
    let Some(model_path) = text_model() else { return };
    let g = Gguf::open(&model_path).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let img = image::RgbImage::from_pixel(128, 128, image::Rgb([200, 0, 0]));
    let pre = p.preprocess(&img).unwrap();
    let (nx, ny) = p.count_tokens(pre.width, pre.height).unwrap();
    let feats = p.encode(&pre).unwrap();
    assert_eq!(feats.len(), nx * ny);
    let tokens = "<|vision_start|><|image_pad|><|vision_end|>";
    let prompt = "<|im_start|>user\n<image>\nWhat is the main color of this image? Answer with one word.<|im_end|>\n<|im_start|>assistant\n".replace("<image>", tokens);
    let ids = tok.encode(&prompt).unwrap();
    let (start, end, pad) = (
        tok.token_id("<|vision_start|>").unwrap(),
        tok.token_id("<|vision_end|>").unwrap(),
        tok.token_id("<|image_pad|>").unwrap(),
    );
    let p = expand_images(&ids, start, end, pad, &[(nx, ny)]).unwrap();
    let span = p.images[0].clone();
    let mut st = State::new(&m.cfg);
    let mut logits = vec![];
    for (i, &id) in p.ids.iter().enumerate() {
        let x = if i >= span.start && i < span.start + span.n_tokens() { feats[i - span.start].clone() } else { m.embed(id) };
        logits = m.step_embed(&mut st, x, p.positions[i], id);
    }
    st.rope_pos = [p.next_position; 4];
    let mut text = String::new();
    for _ in 0..12 {
        let next = ops::argmax(&logits) as u32;
        text.push_str(&tok.decode(&[next]).unwrap());
        if text.contains("red") { break; }
        logits = m.step(&mut st, next);
    }
    eprintln!("generated = {text:?}");
    assert!(text.contains("red"), "generated {text:?}");
}


/// A follow-up turn reuses the image prompt's cached prefix when it has the same image (#143), and gets the logits a
/// fresh prefill gets; another image there reuses nothing.
#[test]
fn qwen35_2b_gpu_image_prompt_reuses_its_prefix() {
    let Some(p) = projector() else { return };
    let Some(model_path) = text_model() else { return };
    let _l = common::gpu_lock();
    let g = Gguf::open(&model_path).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let img = image::RgbImage::from_fn(256, 192, |x, y| image::Rgb([x as u8, y as u8, 90]));
    let pre = p.preprocess(&img).unwrap();
    let (nx, ny) = p.count_tokens(pre.width, pre.height).unwrap();
    let embs = [p.encode(&pre).unwrap()];
    let id = |t| tok.token_id(t).unwrap();
    let prompt = |s: &str| expand_images(&tok.encode(s).unwrap(), id("<|vision_start|>"), id("<|vision_end|>"), id("<|image_pad|>"), &[(nx, ny)]).unwrap();
    let hist = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe.<|im_end|>\n";
    let turn2 = format!("{hist}<|im_start|>assistant\nA gradient.<|im_end|>\n<|im_start|>user\nWhich colors?<|im_end|>\n");
    let (a, b) = (prompt(&format!("{hist}<|im_start|>assistant\n")), prompt(&format!("{turn2}<|im_start|>assistant\n")));
    let (keep_a, keep_b) = (prompt(hist).ids.len(), prompt(&turn2).ids.len());
    for (name, gpu) in common::backends() {
        let mut gm = rusting_strata::gpu_model::GpuModel::load(&m, gpu, 512, 0, 512 << 20, 0).unwrap();
        let want = gm.prefill_image(&b, &embs).unwrap();
        assert_eq!(gm.prefill_image_with(&a, &embs, &[7], keep_a, &mut |_| Ok(())).unwrap().1, 0, "{name}");
        let (got, reused) = gm.prefill_image_with(&b, &embs, &[7], keep_b, &mut |_| Ok(())).unwrap();
        assert_eq!(reused, keep_a, "{name}: the first turn's history is reused");
        let d = want.iter().zip(&got).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let range = want.iter().fold(f32::MIN, |a, &b| a.max(b)) - want.iter().fold(f32::MAX, |a, &b| a.min(b));
        eprintln!("{name}: reused {reused} of {} rows, max logit diff {d} (range {range})", b.ids.len());
        assert_eq!(ops::argmax(&want), ops::argmax(&got), "{name}");
        assert!(d <= 0.05 * range, "{name}: max logit diff {d} vs range {range}");
        assert_eq!(gm.prefill_image_with(&b, &embs, &[8], keep_b, &mut |_| Ok(())).unwrap().1, 0, "{name}: another image");
    }
}

/// A request with the same system prompt and another image reuses the system prompt's rows, which the image path
/// stashes as `prefill_cached` does for text, and gets the logits a fresh prefill gets.
#[test]
fn qwen35_2b_gpu_image_prompt_reuses_the_system_prompt() {
    let Some(p) = projector() else { return };
    let Some(model_path) = text_model() else { return };
    let _l = common::gpu_lock();
    let g = Gguf::open(&model_path).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let id = |t| tok.token_id(t).unwrap();
    let enc = |img: &image::RgbImage| {
        let pre = p.preprocess(img).unwrap();
        (p.count_tokens(pre.width, pre.height).unwrap(), p.encode(&pre).unwrap())
    };
    let (n1, e1) = enc(&image::RgbImage::from_fn(256, 192, |x, y| image::Rgb([x as u8, y as u8, 90])));
    let (n2, e2) = enc(&image::RgbImage::from_fn(256, 192, |x, y| image::Rgb([90, y as u8, x as u8])));
    let sys = "<|im_start|>system\nYou describe images in one short sentence.<|im_end|>\n";
    let user = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>What is this?<|im_end|>\n";
    let prompt = |s: &str, n| expand_images(&tok.encode(s).unwrap(), id("<|vision_start|>"), id("<|vision_end|>"), id("<|image_pad|>"), &[n]).unwrap();
    let full = format!("{sys}{user}<|im_start|>assistant\n");
    let (a, b) = (prompt(&full, n1), prompt(&full, n2));
    let sys_ids = tok.encode(sys).unwrap();
    assert!(a.ids.starts_with(&sys_ids) && a.images[0].start >= sys_ids.len());
    let keep = prompt(&format!("{sys}{user}"), n1).ids.len();
    for (name, gpu) in common::backends() {
        let mut gm = rusting_strata::gpu_model::GpuModel::load(&m, gpu, 512, 0, 512 << 20, 0).unwrap();
        let want = gm.prefill_image(&b, std::slice::from_ref(&e2)).unwrap();
        assert_eq!(gm.prefill_image_cached_with(&a, std::slice::from_ref(&e1), &[7], sys_ids.len(), keep, &mut |_| Ok(())).unwrap().1, 0, "{name}");
        let (got, reused) = gm.prefill_image_cached_with(&b, std::slice::from_ref(&e2), &[8], sys_ids.len(), keep, &mut |_| Ok(())).unwrap();
        assert_eq!(reused, sys_ids.len(), "{name}: the system prompt is reused across images");
        // The original API can still reuse the full history. The stash is private to the owner.
        assert_eq!(gm.prefill_image_with(&b, std::slice::from_ref(&e2), &[8], keep, &mut |_| Ok(())).unwrap().1, keep);
        gm.owner += 1;
        assert_eq!(gm.prefill_image_cached_with(&b, std::slice::from_ref(&e2), &[8], sys_ids.len(), keep, &mut |_| Ok(())).unwrap().1, 0);
        let d = want.iter().zip(&got).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let range = want.iter().fold(f32::MIN, |a, &b| a.max(b)) - want.iter().fold(f32::MAX, |a, &b| a.min(b));
        eprintln!("{name}: reused {reused} of {} rows, max logit diff {d} (range {range})", b.ids.len());
        assert_eq!(ops::argmax(&want), ops::argmax(&got), "{name}");
        assert!(d <= 0.05 * range, "{name}: max logit diff {d} vs range {range}");
    }
}

/// GPU image prefill (embedding rows with M-RoPE positions) against the CPU forward, then one text token past the
/// image (RoPE offset).
#[test]
fn qwen35_2b_gpu_image_prefill_matches_cpu() {
    let Some(p) = projector() else { return };
    let Some(model_path) = text_model() else { return };
    let _l = common::gpu_lock();
    let g = Gguf::open(&model_path).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    // 8x6 tokens: x and y positions differ.
    let img = image::RgbImage::from_fn(256, 192, |x, y| image::Rgb([x as u8, y as u8, 90]));
    let pre = p.preprocess(&img).unwrap();
    let (nx, ny) = p.count_tokens(pre.width, pre.height).unwrap();
    let feats = p.encode(&pre).unwrap();
    let ids = tok.encode("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe.<|im_end|>\n<|im_start|>assistant\n").unwrap();
    let id = |t| tok.token_id(t).unwrap();
    let pr = expand_images(&ids, id("<|vision_start|>"), id("<|vision_end|>"), id("<|image_pad|>"), &[(nx, ny)]).unwrap();
    let embs = [feats];
    let mut st = State::new(&m.cfg);
    let want = rusting_strata::vision::feed_prompt(&m, &mut st, &pr, &embs).unwrap();
    let next = ops::argmax(&want) as u32;
    let want2 = m.step(&mut st, next);
    for (name, gpu) in common::backends() {
        let mut gm = rusting_strata::gpu_model::GpuModel::load(&m, gpu, 256, 0, 512 << 20, 0).unwrap();
        for (w, got) in [(&want, gm.prefill_image(&pr, &embs).unwrap()), (&want2, gm.step(next).unwrap())] {
            let d = w.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
            eprintln!("{name}: max logit diff {d} (range {range})");
            assert_eq!(ops::argmax(w), ops::argmax(&got), "{name}");
            // The bound of `gpu_forward_matches_cpu_reference` (int8 activations on the GPU).
            assert!(d <= 0.05 * range, "{name}: max logit diff {d} vs range {range}");
        }
    }
}

#[test]
fn gemma4v_preprocess_min_tokens() {
    let Some(p) = gemma4_projector() else { return };
    let img = image::RgbImage::from_pixel(64, 64, image::Rgb([128, 128, 128]));
    let pre = p.preprocess(&img).unwrap();
    // 64x64 is below the 40-token minimum, so smart resize grows it to 336x336 (7x7 merged tokens).
    assert_eq!((pre.width, pre.height), (336, 336));
    assert_eq!(p.count_tokens(pre.width, pre.height).unwrap(), (7, 7));
    let feats = p.encode(&pre).unwrap();
    assert_eq!(feats.len(), 49);
}

#[test]
fn gemma4v_white_96() {
    let Some(p) = gemma4_projector() else { return };
    let c = p.cfg();
    assert_eq!(c.projector_type, "gemma4v");
    let img = image::RgbImage::from_pixel(96, 96, image::Rgb([255, 255, 255]));
    let pre = PreprocessedImage::from_u8(96, 96, img.as_raw(), c.image_mean, c.image_std).unwrap();
    let feats = p.encode(&pre).unwrap();
    assert_eq!(feats.len(), 4, "96x96 -> 6x6 patches -> 2x2 pooled tokens");
    assert!(feats.iter().all(|r| r.len() == c.projection_dim));
    let sum: f32 = feats.iter().flatten().sum();
    // llama-mtmd-debug -p encode -n 96 --image white: sum = 24.886238. The total differs by ~1 from
    // F16-weight accumulation order; the first/last values of every token agree to ~1e-2.
    assert!((sum - 24.886_238).abs() < 2.0, "sum {sum} vs llama.cpp 24.886238");
    for (row, (first, last)) in feats.iter().zip([
        ([-0.0648, -0.6445, 2.9617], [1.4735, -0.4516, 1.8618]),
        ([-0.5023, -1.2571, 1.2229], [-0.2033, 1.7081, 1.7383]),
        ([-0.2900, -0.9796, 1.2749], [0.1459, -0.2637, 1.2786]),
        ([0.2409, -1.7028, 2.1579], [-1.9630, 0.6113, -0.7936]),
    ]) {
        let n = row.len();
        for i in 0..3 {
            assert!((row[i] - first[i]).abs() < 0.02, "{row:?} vs {first:?}");
            assert!((row[n - 3 + i] - last[i]).abs() < 0.02, "{row:?} vs {last:?}");
        }
    }
}

#[test]
fn gemma4v_red_96() {
    let Some(p) = gemma4_projector() else { return };
    let c = p.cfg();
    let img = image::RgbImage::from_pixel(96, 96, image::Rgb([255, 0, 0]));
    let pre = PreprocessedImage::from_u8(96, 96, img.as_raw(), c.image_mean, c.image_std).unwrap();
    let feats = p.encode(&pre).unwrap();
    assert_eq!(feats.len(), 4);
    let sum: f32 = feats.iter().flatten().sum();
    // llama-mtmd-debug -p encode -n 96 --image red: sum = -97.841537; first row
    // [-1.3750, 0.8956, -0.3048, ..., 0.5834, -0.4703, -0.7513].
    assert!((sum - -97.841_537).abs() < 2.0, "sum {sum} vs llama.cpp -97.841537");
    for i in 0..3 {
        assert!((feats[0][i] - [-1.3750, 0.8956, -0.3048][i]).abs() < 0.05, "{:?}", feats[0]);
        assert!((feats[0][c.projection_dim - 3 + i] - [0.5834, -0.4703, -0.7513][i]).abs() < 0.05);
    }
}


#[test]
fn gemma4uv_white_96() {
    let Some(p) = gemma4uv_projector() else { return };
    let c = p.cfg();
    assert_eq!(c.projector_type, "gemma4uv");
    assert_eq!((c.n_embd, c.projection_dim, c.patch_size, c.n_merge, c.n_layer), (3840, 2048, 48, 1, 0));
    let img = image::RgbImage::from_pixel(96, 96, image::Rgb([255, 255, 255]));
    let pre = PreprocessedImage::from_u8(96, 96, img.as_raw(), c.image_mean, c.image_std).unwrap();
    let feats = p.encode(&pre).unwrap();
    assert_eq!(feats.len(), 4, "96x96 with a 48x48 patch -> 2x2 tokens");
    assert!(feats.iter().all(|r| r.len() == c.projection_dim));
    let sum: f32 = feats.iter().flatten().sum();
    // llama-mtmd-debug -p encode -n 96 --image white: sum = 258.351807.
    assert!((sum - 258.351_807).abs() < 2.0, "sum {sum} vs llama.cpp 258.351807");
    for (row, (first, last)) in feats.iter().zip([
        ([1.8761, 1.2244, 1.7886], [-0.5965, 2.5001, 0.6498]),
        ([0.0049, 1.4813, 1.0087], [-0.5007, 1.5330, 0.3371]),
        ([3.2730, 1.1496, -0.0031], [-1.7632, 0.9163, -0.0889]),
        ([1.4552, 1.4222, -0.7808], [-1.6934, -0.0340, -0.4016]),
    ]) {
        let n = row.len();
        for i in 0..3 {
            assert!((row[i] - first[i]).abs() < 0.02, "{row:?} vs {first:?}");
            assert!((row[n - 3 + i] - last[i]).abs() < 0.02, "{row:?} vs {last:?}");
        }
    }
}

#[test]
fn gemma4uv_red_96() {
    let Some(p) = gemma4uv_projector() else { return };
    let c = p.cfg();
    let img = image::RgbImage::from_pixel(96, 96, image::Rgb([255, 0, 0]));
    let pre = PreprocessedImage::from_u8(96, 96, img.as_raw(), c.image_mean, c.image_std).unwrap();
    let feats = p.encode(&pre).unwrap();
    assert_eq!(feats.len(), 4);
    let sum: f32 = feats.iter().flatten().sum();
    // llama-mtmd-debug -p encode -n 96 --image red: sum = -382.583984.
    assert!((sum - -382.583_984).abs() < 2.0, "sum {sum} vs llama.cpp -382.583984");
    for (row, (first, last)) in feats.iter().zip([
        ([0.5507, 1.0628, 2.1264], [0.8727, -2.9371, 1.0751]),
        ([0.4980, 1.0699, 2.1040], [0.8749, -2.9633, 1.0660]),
        ([0.5918, 1.0607, 2.0749], [0.8385, -2.9798, 1.0540]),
        ([0.5390, 1.0676, 2.0522], [0.8409, -3.0064, 1.0448]),
    ]) {
        let n = row.len();
        for i in 0..3 {
            assert!((row[i] - first[i]).abs() < 0.02, "{row:?} vs {first:?}");
            assert!((row[n - 3 + i] - last[i]).abs() < 0.02, "{row:?} vs {last:?}");
        }
    }
}

#[test]
fn gemma4uv_preprocess_min_tokens() {
    let Some(p) = gemma4uv_projector() else { return };
    let img = image::RgbImage::from_pixel(64, 64, image::Rgb([128, 128, 128]));
    let pre = p.preprocess(&img).unwrap();
    assert_eq!((pre.width, pre.height), (336, 336));
    assert_eq!(p.count_tokens(pre.width, pre.height).unwrap(), (7, 7));
    let feats = p.encode(&pre).unwrap();
    assert_eq!(feats.len(), 49);
}

#[test]
fn gemma4uv_image_forward() {
    let Some(p) = gemma4uv_projector() else { return };
    let path = std::env::var("STRATA_GEMMA4UV_MODEL").unwrap_or_else(|_| GEMMA4UV_MODEL.into());
    if !Path::new(&path).exists() { eprintln!("skip: {path} missing"); return; }
    let g = Gguf::open(Path::new(&path)).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut m = rusting_strata::gemma4::forward::Gemma4Model::new(&g).unwrap();
    let img = image::RgbImage::from_pixel(64, 64, image::Rgb([200, 0, 0]));
    let pre = p.preprocess(&img).unwrap();
    let (nx, ny) = p.count_tokens(pre.width, pre.height).unwrap();
    let feats = p.encode(&pre).unwrap();
    assert_eq!(feats.len(), nx * ny);
    let (begin, soft, end) = (
        tok.token_id("<|image>").unwrap(),
        tok.token_id("<|image|>").unwrap(),
        tok.token_id("<image|>").unwrap(),
    );
    let mut ids = vec![2u32];
    ids.extend(tok.encode("<|turn>user\n").unwrap());
    ids.extend([begin, soft, end]);
    ids.extend(tok.encode("What is this?<turn|>\n<|turn>model\n").unwrap());
    let mut seq: Vec<(u32, Option<&[f32]>)> = vec![];
    let mut row = 0;
    for &id in &ids {
        if id == soft {
            for _ in 0..nx * ny {
                seq.push((id, Some(&feats[row])));
                row += 1;
            }
        } else {
            seq.push((id, None));
        }
    }
    let (head, last) = seq.split_at(seq.len() - 1);
    for &(id, emb) in head {
        match emb {
            Some(e) => { m.step_embed_opt(id, e, false); }
            None => { m.step_opt_pub(id, false); }
        }
    }
    let (id, emb) = last[0];
    let logits = match emb {
        Some(e) => m.step_embed_opt(id, e, true),
        None => m.step_opt_pub(id, true),
    };
    assert_eq!(logits.len(), m.cfg.n_vocab);
    assert!(logits.iter().all(|v| v.is_finite()), "non-finite logits");
}

/// End-to-end Gemma 4 vision: only runs when `STRATA_GEMMA4_MODEL` points at the 26B text GGUF.
#[test]
fn gemma4v_red_image_predicts_red() {
    let Some(p) = gemma4_projector() else { return };
    let Some(model_path) = std::env::var("STRATA_GEMMA4_MODEL").ok().map(PathBuf::from).filter(|p| p.exists()) else {
        eprintln!("skip: STRATA_GEMMA4_MODEL missing"); return;
    };
    let g = Gguf::open(&model_path).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut m = rusting_strata::gemma4::forward::Gemma4Model::new(&g).unwrap();
    let img = image::RgbImage::from_pixel(128, 128, image::Rgb([200, 0, 0]));
    let pre = p.preprocess(&img).unwrap();
    let (nx, ny) = p.count_tokens(pre.width, pre.height).unwrap();
    let feats = p.encode(&pre).unwrap();
    assert_eq!(feats.len(), nx * ny);
    let (begin, soft, end) = (
        tok.token_id("<|image>").unwrap(),
        tok.token_id("<|image|>").unwrap(),
        tok.token_id("<image|>").unwrap(),
    );
    let mut ids = vec![2u32];
    ids.extend(tok.encode("<|turn>user\n").unwrap());
    ids.extend([begin, soft, end]);
    ids.extend(tok.encode("What is the main color of this image? Answer with one word.<turn|>\n<|turn>model\n").unwrap());
    let mut seq: Vec<(u32, Option<&[f32]>)> = vec![];
    let mut row = 0;
    for &id in &ids {
        if id == soft {
            for _ in 0..nx * ny {
                seq.push((id, Some(&feats[row])));
                row += 1;
            }
        } else {
            seq.push((id, None));
        }
    }
    let (head, last) = seq.split_at(seq.len() - 1);
    for &(id, emb) in head {
        match emb {
            Some(e) => { m.step_embed_opt(id, e, false); }
            None => { m.step_opt_pub(id, false); }
        }
    }
    let (id, emb) = last[0];
    let mut logits = match emb {
        Some(e) => m.step_embed_opt(id, e, true),
        None => m.step_opt_pub(id, true),
    };
    let mut text = String::new();
    for _ in 0..12 {
        let next = ops::argmax(&logits) as u32;
        text.push_str(&tok.decode(&[next]).unwrap());
        if text.to_ascii_lowercase().contains("red") { break; }
        logits = m.step(next);
    }
    eprintln!("generated = {text:?}");
    assert!(text.to_ascii_lowercase().contains("red"), "generated {text:?}");
}

const INKLING2_MMPROJ: &str = "/mnt/storage/home-vault/models-local/inkling2-mini/mmproj-F16.gguf";
const INKLING2_MODEL: &str = "/mnt/storage/home-vault/models-local/inkling2-mini/Inkling-2-Mini-IQ4_NL.gguf";

fn inkling2_projector() -> Option<VisionProjector> {
    let p = std::env::var("STRATA_INKLING2_MMPROJ").unwrap_or_else(|_| INKLING2_MMPROJ.into());
    if !Path::new(&p).exists() { eprintln!("skip: {p} missing"); return None; }
    Some(VisionProjector::open(Path::new(&p)).expect("open inkling2 mmproj"))
}

#[test]
fn inkling2v_encode_and_pad() {
    let Some(p) = inkling2_projector() else { return };
    let c = p.cfg();
    assert_eq!(c.projector_type, "inkling2v");
    assert_eq!((c.n_embd, c.projection_dim, c.patch_size, c.n_merge, c.n_layer), (1024, 2304, 20, 2, 23));
    // 64x64 is not a multiple of 40, so inkling2v pads right/bottom to 80x80 (2x2 merged tokens).
    let img = image::RgbImage::from_pixel(64, 64, image::Rgb([255, 0, 0]));
    let pre = p.preprocess(&img).unwrap();
    assert_eq!((pre.width, pre.height), (80, 80));
    assert_eq!(p.count_tokens(64, 64).unwrap(), (2, 2));
    let feats = p.encode(&pre).unwrap();
    assert_eq!(feats.len(), 4);
    assert!(feats.iter().all(|r| r.len() == 2304 && r.iter().all(|v| v.is_finite())));
    // Different colors produce distinct vision embeddings.
    let img_blue = image::RgbImage::from_pixel(80, 80, image::Rgb([0, 0, 255]));
    let feats_blue = p.encode(&p.preprocess(&img_blue).unwrap()).unwrap();
    assert_ne!(feats[0][..8], feats_blue[0][..8]);
}

#[test]
fn inkling2v_red_image_predicts_red() {
    let Some(p) = inkling2_projector() else { return };
    let path = std::env::var("STRATA_INKLING2_MODEL").unwrap_or_else(|_| INKLING2_MODEL.into());
    if !Path::new(&path).exists() { eprintln!("skip: {path} missing"); return; }
    let _l = common::gpu_lock();
    rusting_strata::inkling2::chat::gpu_defaults();
    let g = Gguf::open(Path::new(&path)).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut m = rusting_strata::inkling2::forward::Inkling2Model::new_with_ctx(&g, 2048).unwrap();
    let img = image::RgbImage::from_pixel(160, 160, image::Rgb([220, 0, 0]));
    let pre = p.preprocess(&img).unwrap();
    let (nx, ny) = p.count_tokens(pre.width, pre.height).unwrap();
    let feats = p.encode(&pre).unwrap();
    assert_eq!(feats.len(), nx * ny);
    let mut msg = rusting_strata::chat::Msg::new("user", "What is the main color of this image? Answer with one word.");
    msg.images = vec!["red.png".into()];
    let rendered = rusting_strata::inkling2::chat::render_with_effort(&[msg], &[], "0");
    let grids = [(nx, ny)];
    let embs = [feats];
    let seq = rusting_strata::inkling2::chat::prompt_seq(&tok, &rendered, Some((&grids, &embs))).unwrap();
    let logits = m.prefill_embds(&seq);
    assert_eq!(logits.len(), m.cfg.n_vocab);
    let mut text = String::new();
    let mut next = ops::argmax(&logits) as u32;
    let eos = tok.eos_ids();
    for _ in 0..24 {
        if eos.contains(&next) { break; }
        text.push_str(&tok.decode(&[next]).unwrap());
        if text.to_ascii_lowercase().contains("red") { break; }
        next = m.step_argmax(next);
    }
    eprintln!("inkling2v generated = {text:?}");
    assert!(text.to_ascii_lowercase().contains("red"), "generated {text:?}");
}

/// A projector next to the model that this build cannot load (another model's) is skipped,
/// so a text-only run does not fail on it.
#[test]
fn find_sibling_skips_unknown_projector() {
    fn s(b: &mut Vec<u8>, x: &str) { b.extend((x.len() as u64).to_le_bytes()); b.extend(x.as_bytes()); }
    let dir = std::env::temp_dir().join(format!("strata-sibling-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    b.extend(3u64.to_le_bytes());
    for (k, v) in [("general.architecture", "clip"), ("general.type", "mmproj"), ("clip.projector_type", "no-such-projector")] {
        s(&mut b, k);
        b.extend(8u32.to_le_bytes());
        s(&mut b, v);
    }
    std::fs::write(dir.join("mmproj-F16.gguf"), &b).unwrap();
    let found = rusting_strata::vision::find_sibling(&dir.join("model.gguf"));
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(found, None);
}

/// A Hugging Face layout: shards in a quant subfolder, the projector one level up. The parent folder is used only
/// when exactly one file there opens as a projector.
#[test]
fn find_sibling_looks_one_folder_up() {
    fn s(b: &mut Vec<u8>, x: &str) { b.extend((x.len() as u64).to_le_bytes()); b.extend(x.as_bytes()); }
    fn projector() -> Vec<u8> {
        let strs = [("general.architecture", "clip"), ("general.type", "mmproj"), ("clip.projector_type", "qwen3vl_merger")];
        let ints = [("embedding_length", 64u32), ("attention.head_count", 4), ("block_count", 1), ("feed_forward_length", 128),
            ("image_size", 64), ("patch_size", 16), ("projection_dim", 64)];
        let floats = [("clip.vision.image_mean", [0.5f32; 3]), ("clip.vision.image_std", [0.5; 3])];
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(((strs.len() + ints.len() + floats.len() + 1) as u64).to_le_bytes());
        for (k, v) in strs { s(&mut b, k); b.extend(8u32.to_le_bytes()); s(&mut b, v); }
        for (k, v) in ints { s(&mut b, &format!("clip.vision.{k}")); b.extend(4u32.to_le_bytes()); b.extend(v.to_le_bytes()); }
        s(&mut b, "clip.vision.attention.layer_norm_epsilon");
        b.extend(6u32.to_le_bytes());
        b.extend(1e-6f32.to_le_bytes());
        for (k, v) in floats {
            s(&mut b, k);
            b.extend(9u32.to_le_bytes());
            b.extend(6u32.to_le_bytes());
            b.extend(3u64.to_le_bytes());
            for x in v { b.extend(x.to_le_bytes()); }
        }
        b
    }
    let dir = std::env::temp_dir().join(format!("strata-sibling-up-{}", std::process::id()));
    let sub = dir.join("Q8_0");
    std::fs::create_dir_all(&sub).unwrap();
    let model = sub.join("model-00001-of-00002.gguf");
    std::fs::write(dir.join("mmproj-F16.gguf"), projector()).unwrap();
    let one = rusting_strata::vision::find_sibling(&model);
    std::fs::write(dir.join("mmproj-BF16.gguf"), projector()).unwrap();
    let two = rusting_strata::vision::find_sibling(&model);
    std::fs::write(sub.join("mmproj-F32.gguf"), projector()).unwrap();
    let near = rusting_strata::vision::find_sibling(&model);
    // The model's width must match the projector's output one folder up: another model's projector is not taken.
    std::fs::remove_file(dir.join("mmproj-BF16.gguf")).unwrap();
    std::fs::remove_file(sub.join("mmproj-F32.gguf")).unwrap();
    let text_model = |n_embd: u32| {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        s(&mut b, "general.architecture"); b.extend(8u32.to_le_bytes()); s(&mut b, "qwen3");
        s(&mut b, "qwen3.embedding_length"); b.extend(4u32.to_le_bytes()); b.extend(n_embd.to_le_bytes());
        b
    };
    std::fs::write(&model, text_model(32)).unwrap();
    let other = rusting_strata::vision::find_sibling(&model);
    std::fs::write(&model, text_model(64)).unwrap();
    let same = rusting_strata::vision::find_sibling(&model);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(one, Some(dir.join("mmproj-F16.gguf")));
    assert_eq!(two, None);
    assert_eq!(near, Some(sub.join("mmproj-F32.gguf")));
    assert_eq!(other, None);
    assert_eq!(same, Some(dir.join("mmproj-F16.gguf")));
}

/// A text model GGUF with the vision tower embedded (`clip.vision.*` keys under its own architecture) is its own
/// projector; a plain text model is not.
#[test]
fn embedded_vision_tower() {
    fn s(b: &mut Vec<u8>, x: &str) { b.extend((x.len() as u64).to_le_bytes()); b.extend(x.as_bytes()); }
    let dir = std::env::temp_dir().join(format!("strata-embedded-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = |name: &str, vision: bool| {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend((1 + vision as u64).to_le_bytes());
        s(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "qwen35");
        if vision {
            s(&mut b, "clip.vision.embedding_length");
            b.extend(4u32.to_le_bytes());
            b.extend(1152u32.to_le_bytes());
        }
        let p = dir.join(name);
        std::fs::write(&p, &b).unwrap();
        p
    };
    let (with, without) = (file("vl.gguf", true), file("text.gguf", false));
    let (a, b) = (rusting_strata::vision::embedded(&with), rusting_strata::vision::embedded(&without));
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(a, Some(with));
    assert_eq!(b, None);
}

/// Flash 1214 BF16 projector. Compare all four cells of a non-square, padded grid with
/// PyTorch float32 on the same weights (patch linear, ViT, unfold and GELU aligner).
#[test]
fn deepseek41v_projector() {
    let Some(path) = std::env::var_os("STRATA_DS_MMPROJ") else { return };
    let p = VisionProjector::open(Path::new(&path)).unwrap();
    if std::env::var_os("STRATA_IMAGE_MIN_TOKENS").is_none() && std::env::var_os("STRATA_IMAGE_MAX_TOKENS").is_none() {
        let small = p.preprocess(&rusting_strata::vision::Rgb::new(192, 192)).unwrap();
        assert_eq!((small.width, small.height), (546, 546));
        assert_eq!(p.count_tokens(192, 192).unwrap(), (184, 1));
        for (w, h) in [(4000, 3000), (1, 20000), (20000, 1)] {
            let (n, _) = p.count_tokens(w, h).unwrap();
            assert!((4..=1024).contains(&n));
        }
    }
    let img = PreprocessedImage {
        width: 70, height: 56,
        rgb: (0..70*56*3).map(|i| (i%251) as f32 / 125. - 1.).collect(),
    };
    let block = p.encode(&img).unwrap();
    assert_eq!(block.len(), 8);
    assert_eq!(block[0], p.model.to_f32("v.token_embd.img_start").unwrap());
    assert_eq!(block[3], p.model.to_f32("v.image_newline").unwrap());
    assert_eq!(block[3], block[6]);
    assert_eq!(block[7], p.model.to_f32("v.token_embd.img_end").unwrap());
    for (i, expected) in [(1, 2.3806), (2, 2.7789), (4, 1.8931), (5, 1.5764)] {
        let norm = block[i].iter().map(|x| x*x).sum::<f32>().sqrt();
        assert!((norm - expected).abs() < 0.002, "row {i}: {norm}");
    }
}

#[test]
fn minicpm_o55_gradient_matches_reference() {
    use rusting_strata::vision::{Rgb, encode_image};
    let Some(path) = std::env::var_os("STRATA_MINICPM_O_MMPROJ") else { return };
    let p = VisionProjector::open(Path::new(&path)).unwrap();
    let mut im = Rgb::new(448, 448);
    for (x, y, v) in im.enumerate_pixels_mut() {
        v.0 = [x as u8, y as u8, 100];
    }
    let (out, w, h) = encode_image(&p, &im).unwrap();
    assert_eq!((w, h, out.len()), (8, 8, 64));
    assert!(out.iter().all(|row| row.len() == 2048 && row.iter().all(|v| v.is_finite())));
    // Independent PyTorch forward using the published F16 weights.
    for (v, expected) in out[0].iter().zip([-0.0774, 0.0536, -0.0352, 0.0238, -0.1066]) {
        assert!((v - expected).abs() < 0.001, "{v} vs {expected}");
    }
}

#[test]
fn minicpm_o55_audio_matches_reference_across_chunk_boundary() {
    use rusting_strata::vision::audio;
    let Some(path) = std::env::var_os("STRATA_MINICPM_O_AUDIO") else { return };
    // 1.2 seconds, so the final two rows depend on the second attention chunk.
    let mut wav = b"RIFF".to_vec();
    wav.extend(38436u32.to_le_bytes());
    wav.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0data");
    wav.extend(38400u32.to_le_bytes());
    for i in 0..19200 {
        wav.extend(((i * 37 % 20000 - 10000) as i16).to_le_bytes());
    }
    let out = audio::encode(Path::new(&path), &wav).unwrap();
    assert_eq!(audio::tokens(&wav).unwrap(), out.len());
    assert_eq!(out.len(), 12);
    assert!(out.iter().all(|row| row.len() == 2048 && row.iter().all(|v| v.is_finite())));
    // PyTorch STFT, Whisper and pooling on the same waveform and F16 weights.
    for (row, expected) in [(0, [-0.0886, -0.0778, -0.0239, 0.0317, 0.0024]),
                            (11, [-0.0154, -0.0601, 0.0014, -0.0286, 0.0051])] {
        for (v, reference) in out[row].iter().zip(expected) {
            assert!((v - reference).abs() < 0.001, "{v} vs {reference}");
        }
    }
}

/// The GPU encoder gives the CPU's features, also with a quantized projector (`STRATA_QWEN4_MMPROJ`, a Qwen3-VL one):
/// its GEMMs must not round the activations to int8. The picture is a page with lines of "text" and a dark box, which
/// makes the large activations that a plain color does not.
#[test]
fn qwen3vl_gpu_features_match_cpu() {
    let Some(mm) = std::env::var_os("STRATA_QWEN4_MMPROJ").map(PathBuf::from).filter(|p| p.exists()) else {
        eprintln!("SKIP: no STRATA_QWEN4_MMPROJ"); return
    };
    let _l = common::gpu_lock();
    let p = VisionProjector::open(&mm).unwrap();
    let img = image::RgbImage::from_fn(640, 640, |x, y| {
        let ink = (40..600).contains(&x) && y % 32 < 14 && (x * 7 + (y / 32) * 13) % 11 < 5;
        let boxed = (380..600).contains(&x) && (480..600).contains(&y);
        image::Rgb(if boxed { [20, 60, 140] } else if ink { [10; 3] } else { [250; 3] })
    });
    let pre = p.preprocess(&img).unwrap();
    rusting_strata::vision::projector::close_gpu();
    let want = p.encode(&pre).unwrap();
    for (bk, gpu) in common::backends() {
        drop(gpu);
        rusting_strata::vision::use_gpu(Some(bk.into()), 0, 256 << 20);
        let got = p.encode(&pre).unwrap();
        rusting_strata::vision::projector::close_gpu();
        let sq = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>();
        let off: Vec<f64> = got.iter().zip(&want).map(|(g, w)| sq(&g.iter().zip(w).map(|(a, b)| a - b).collect::<Vec<_>>())).collect();
        let all = (off.iter().sum::<f64>() / want.iter().map(|w| sq(w)).sum::<f64>()).sqrt();
        let worst = off.iter().zip(&want).map(|(d, w)| (d / sq(w)).sqrt()).fold(0.0, f64::max);
        eprintln!("{bk}: features {:.2}% off the CPU's, the worst {:.1}%", 100.0 * all, 100.0 * worst);
        assert!(all > 0.0, "{bk}: the CPU encoded the image");
        assert!(all <= 0.01, "{bk}: {:.2}% off", 100.0 * all);
    }
}
