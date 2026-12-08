//! Video input tests: the ffprobe/ffmpeg decoder, then the Qwen3-VL video encoder.
//!
//! Decoder tests need `/usr/bin/ffmpeg` and `/usr/bin/ffprobe`; encoder tests need the Qwen4 mmproj
//! (`STRATA_QWEN4_MMPROJ`). Clips are generated with ffmpeg into `/tmp/claude/qwen4-video` and kept between runs.

use rusting_strata::vision::video::{self, FrameReader, VideoSource};
use rusting_strata::vision::projector::qwen3vl_patch_embed;
use rusting_strata::vision::{PreprocessedImage, VisionProjector};
use std::path::{Path, PathBuf};
use std::process::Command;

const DIR: &str = "/tmp/claude/qwen4-video";
const MMPROJ: &str = "/home/hannes/models/Qwen4-35B-A3B/mmproj-F16.gguf";

fn have_ffmpeg() -> bool {
    Path::new("/usr/bin/ffmpeg").exists() && Path::new("/usr/bin/ffprobe").exists()
}

fn dir() -> PathBuf {
    let d = PathBuf::from(DIR);
    std::fs::create_dir_all(&d).expect("create scratch dir");
    d
}

/// Generate a clip unless it is already there.
fn clip(name: &str, args: &[&str]) -> PathBuf {
    let path = dir().join(name);
    if path.exists() { return path; }
    let status = Command::new("ffmpeg").args(["-nostdin", "-y", "-loglevel", "error"]).args(args)
        .arg(&path).status().expect("run ffmpeg");
    assert!(status.success(), "ffmpeg failed making {name}");
    path
}

/// Gray ramp: frame `N` is the constant byte `N*8`. No `+faststart`, so the moov atom stays at the end and the
/// Bytes mode has to seek through ffmpeg's `cache:` protocol.
fn gray_ramp() -> PathBuf {
    clip("gray_ramp_64x64_10fps_3s.mp4", &[
        "-f", "lavfi", "-i", "color=c=black:s=64x64:r=10:d=3,format=rgb24,geq=r='N*8':g='N*8':b='N*8'",
        "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv444p",
    ])
}

fn test_pattern() -> PathBuf {
    clip("testsrc_320x240_10fps_3s.mp4", &[
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=3",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
    ])
}

fn bytes_source(path: &Path) -> VideoSource {
    VideoSource::Bytes(std::sync::Arc::from(std::fs::read(path).expect("read clip").as_slice()))
}

#[test]
fn decoder_gray_ramp_sampling() {
    if !have_ffmpeg() { eprintln!("skip: no /usr/bin/ffmpeg"); return; }
    let path = gray_ramp();
    let info = video::probe(&VideoSource::Path(path.clone())).unwrap();
    assert_eq!(info.n_frames, Some(30), "{info:?}");
    let p = video::plan(&info, 32).unwrap();
    assert_eq!(p.indices, [0, 6, 12, 17, 23, 29]);
    assert_eq!((p.width, p.height), (64, 64), "64x64 needs no scaling");
    let mut reader = FrameReader::start(&VideoSource::Path(path), (info.enc_width, info.enc_height), (p.width, p.height)).unwrap();
    for &idx in &p.indices {
        let frame = reader.frame(idx).unwrap().unwrap_or_else(|| panic!("frame {idx} missing"));
        assert_eq!(frame.len(), 64 * 64 * 3);
        let mean = frame.iter().map(|&b| b as u64).sum::<u64>() / frame.len() as u64;
        let want = 8 * idx as u64;
        assert!(mean.abs_diff(want) <= 3, "frame {idx}: mean {mean}, want {want}");
    }
}

#[test]
fn decoder_path_and_bytes_agree() {
    if !have_ffmpeg() { eprintln!("skip: no /usr/bin/ffmpeg"); return; }
    let path = test_pattern();
    let path_src = VideoSource::Path(path.clone());
    let bytes_src = bytes_source(&path);
    let a = video::probe(&path_src).unwrap();
    let b = video::probe(&bytes_src).unwrap();
    assert_eq!((a.enc_width, a.enc_height, a.width, a.height, a.n_frames, a.duration), (b.enc_width, b.enc_height, b.width, b.height, b.n_frames, b.duration));
    assert_eq!(a.fps, b.fps);
    let p = video::plan(&a, 32).unwrap();
    assert_eq!((p.width, p.height), (320, 256));
    let mut ra = FrameReader::start(&path_src, (a.enc_width, a.enc_height), (p.width, p.height)).unwrap();
    let mut rb = FrameReader::start(&bytes_src, (b.enc_width, b.enc_height), (p.width, p.height)).unwrap();
    for &idx in &p.indices {
        let fa = ra.frame(idx).unwrap().unwrap_or_else(|| panic!("path frame {idx} missing")).to_vec();
        let fb = rb.frame(idx).unwrap().unwrap_or_else(|| panic!("bytes frame {idx} missing")).to_vec();
        assert_eq!(fa, fb, "frame {idx} differs between path and bytes");
    }
}

/// webm and ogv carry no frame count in the stream header: `probe` counts the packets in a second pass.
#[test]
fn decoder_counts_frames_of_webm_and_ogv() {
    if !have_ffmpeg() { eprintln!("skip: no /usr/bin/ffmpeg"); return; }
    let webm = clip("testsrc_vp8_320x240_10fps_3s.webm", &[
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=3", "-c:v", "libvpx", "-b:v", "500k", "-pix_fmt", "yuv420p"]);
    let ogv = clip("testsrc_theora_320x240_10fps_3s.ogv", &[
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=3", "-c:v", "libtheora", "-q:v", "6", "-pix_fmt", "yuv420p"]);
    for path in [webm, ogv] {
        for src in [VideoSource::Path(path.clone()), bytes_source(&path)] {
            let info = video::probe(&src).unwrap();
            assert_eq!(info.n_frames, Some(30), "{}", path.display());
            let p = video::plan(&info, 32).unwrap();
            assert_eq!(p.indices, vec![0, 6, 12, 17, 23, 29]);
            let mut r = FrameReader::start(&src, (info.enc_width, info.enc_height), (p.width, p.height)).unwrap();
            for &idx in &p.indices {
                assert!(r.frame(idx).unwrap().is_some(), "{} frame {idx}", path.display());
            }
        }
    }
}

#[test]
fn decoder_whitelist_refuses_a_file_behind_pipe() {
    if !have_ffmpeg() { eprintln!("skip: no /usr/bin/ffmpeg"); return; }
    let path = test_pattern();
    let input = format!("file:{}", path.display());
    let probe = Command::new("ffprobe")
        .args(["-v", "error", "-protocol_whitelist", "cache,pipe", "-show_entries", "stream=width"])
        .arg(&input).output().expect("run ffprobe");
    assert!(!probe.status.success(), "ffprobe accepted a file behind cache,pipe");
    let ffmpeg = Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error", "-protocol_whitelist", "cache,pipe", "-i"]).arg(&input)
        .args(["-frames:v", "1", "-f", "null", "-"]).output().expect("run ffmpeg");
    assert!(!ffmpeg.status.success(), "ffmpeg accepted a file behind cache,pipe");
}

// --- Encoder ---

fn mmproj() -> Option<VisionProjector> {
    let p = std::env::var("STRATA_QWEN4_MMPROJ").unwrap_or_else(|_| MMPROJ.into());
    if !Path::new(&p).exists() { eprintln!("skip: {p} missing"); return None; }
    Some(VisionProjector::open(Path::new(&p)).expect("open Qwen4 mmproj"))
}

/// A 64x64 test image through the image-normalisation path, bytes from `f`.
fn image(p: &VisionProjector, f: &dyn Fn(usize, usize, usize) -> u8) -> PreprocessedImage {
    let mut bytes = vec![0u8; 64 * 64 * 3];
    for y in 0..64 {
        for x in 0..64 {
            for c in 0..3 { bytes[(y * 64 + x) * 3 + c] = f(x, y, c); }
        }
    }
    let c = p.cfg();
    PreprocessedImage::from_u8(64, 64, &bytes, c.image_mean, c.image_std).unwrap()
}

fn image_a(p: &VisionProjector) -> PreprocessedImage { image(p, &|x, y, c| ((x * 7 + y * 13 + c * 29) % 256) as u8) }
fn image_b(p: &VisionProjector) -> PreprocessedImage { image(p, &|x, y, c| ((x * 11 + y * 5 + c * 17 + 100) % 256) as u8) }
fn image_z(_: &VisionProjector) -> PreprocessedImage { PreprocessedImage { width: 64, height: 64, rgb: vec![0.0; 64 * 64 * 3] } }

fn bits(v: &[Vec<f32>]) -> Vec<u32> { v.iter().flatten().map(|x| x.to_bits()).collect() }

/// Bitwise equality over `to_bits`, which also catches NaN payloads and signed zeroes.
fn assert_bitwise(a: &[Vec<f32>], b: &[Vec<f32>], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: row count");
    for (i, (ra, rb)) in a.iter().zip(b).enumerate() {
        assert_eq!(ra.len(), rb.len(), "{what}: row {i} width");
        for (j, (x, y)) in ra.iter().zip(rb).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "{what}: [{i}][{j}] {x} vs {y}");
        }
    }
}

#[test]
fn still_golden() {
    let Some(p) = mmproj() else { return };
    let got = p.encode(&image_a(&p)).unwrap();
    let path = dir().join("still_golden_64.bin");
    if !path.exists() {
        let mut bytes = Vec::with_capacity(got.len() * 4);
        for row in &got { for v in row { bytes.extend_from_slice(&v.to_bits().to_le_bytes()); } }
        std::fs::write(&path, bytes).expect("write golden file");
        eprintln!("wrote {} ({} rows)", path.display(), got.len());
        return;
    }
    let raw = std::fs::read(&path).expect("read golden file");
    let want: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(bits(&got), want, "encode(a) differs from {}", path.display());
}

#[test]
fn encoder_is_deterministic() {
    let Some(p) = mmproj() else { return };
    let a = image_a(&p);
    assert_bitwise(&p.encode(&a).unwrap(), &p.encode(&a).unwrap(), "encode(a) twice");
}

#[test]
fn encoder_pair_of_one_frame_is_a_still() {
    let Some(p) = mmproj() else { return };
    let a = image_a(&p);
    assert_bitwise(&p.encode_pair(&a, &a).unwrap(), &p.encode(&a).unwrap(), "encode_pair(a,a) vs encode(a)");
    let (e0, e1) = (qwen3vl_patch_embed(&p, &a, Some(&a)).unwrap(), qwen3vl_patch_embed(&p, &a, None).unwrap());
    assert_eq!(e0, e1, "patch embed with a second frame equal to the first");
}

/// The patch conv is linear in its two frame gathers; the ViT after it is not, so this checks the patch embed.
#[test]
fn encoder_is_linear_across_the_two_frames() {
    let Some(p) = mmproj() else { return };
    let (a, z) = (image_a(&p), image_z(&p));
    let (az, za, zz, still) = (
        qwen3vl_patch_embed(&p, &a, Some(&z)).unwrap(),
        qwen3vl_patch_embed(&p, &z, Some(&a)).unwrap(),
        qwen3vl_patch_embed(&p, &z, Some(&z)).unwrap(),
        qwen3vl_patch_embed(&p, &a, None).unwrap(),
    );
    let n_embd = p.cfg().n_embd;
    assert_eq!(az.len(), still.len());
    for i in 0..az.len() {
        let got = az[i] + za[i] - zz[i];
        let s = still[i];
        let tol = 1e-3 * s.abs().max(1.0);
        assert!((got - s).abs() <= tol, "row {}/{n_embd}: {got} vs {s} (tol {tol})", i / n_embd);
    }
}

#[test]
fn encoder_frame0_uses_the_first_kernel() {
    let Some(p) = mmproj() else { return };
    let a = image_a(&p);
    let z = image_z(&p);
    let n_embd = p.cfg().n_embd;
    let patch_area = p.cfg().patch_size * p.cfg().patch_size * 3;
    let w = p.model.tensor_as("v.patch_embd.weight", Some(patch_area)).unwrap();
    let mut row0 = vec![0f32; patch_area];
    w.row(0, &mut row0);
    // Patch 0 of frame a, laid out `kx + patch_size*ky + patch_size^2*ch`.
    let ps = p.cfg().patch_size;
    let mut patch = vec![0f32; patch_area];
    for ky in 0..ps {
        for kx in 0..ps {
            for ch in 0..3 {
                patch[kx + ps * ky + ps * ps * ch] = a.rgb[(ky * 64 + kx) * 3 + ch];
            }
        }
    }
    let mut bias = vec![0f32; n_embd];
    p.model.tensor("v.patch_embd.bias").unwrap().row(0, &mut bias);
    // Frame b is all-zero, so only the `.weight` term contributes.
    let want = rusting_strata::weights::dot(&row0, &patch) + bias[0];
    let got = qwen3vl_patch_embed(&p, &a, Some(&z)).unwrap()[0];
    assert!((got - want).abs() <= 1e-3, "frame 0 kernel: {got} vs {want}");
}

#[test]
fn encoder_pair_order_matters() {
    let Some(p) = mmproj() else { return };
    let (a, b) = (image_a(&p), image_b(&p));
    let (ab, ba) = (p.encode_pair(&a, &b).unwrap(), p.encode_pair(&b, &a).unwrap());
    let diff = ab.iter().zip(&ba).flat_map(|(x, y)| x.iter().zip(y)).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(diff > 1e-3, "the two pair orders differ by only {diff}");
}

// --- End to end ---

fn clip_25_frames() -> PathBuf {
    clip("testsrc_320x240_10fps_2.5s.mp4", &[
        "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=2.5",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
    ])
}

fn assert_groups(input: &rusting_strata::vision::VideoInput, stamps: &[&str], dim: usize) {
    assert_eq!(input.groups.len(), stamps.len(), "group count");
    for (g, (group, stamp)) in input.groups.iter().zip(stamps).enumerate() {
        assert_eq!(&group.stamp, stamp, "group {g} stamp");
        assert_eq!((group.nx, group.ny), (10, 8), "group {g} grid");
        assert_eq!(group.embeddings.len(), 80, "group {g} rows");
        assert!(group.embeddings.iter().all(|r| r.len() == dim), "group {g} row width");
    }
}

#[test]
fn e2e_video_groups_and_stamps() {
    if !have_ffmpeg() { eprintln!("skip: no /usr/bin/ffmpeg"); return; }
    let Some(p) = mmproj() else { return };
    let dim = p.cfg().projection_dim;
    let d = std::time::Instant::now();
    let input = rusting_strata::vision::encode_video(&p, &VideoSource::Path(test_pattern())).unwrap();
    let stamps = ["<0.3 seconds>", "<1.4 seconds>", "<2.6 seconds>"];
    assert_groups(&input, &stamps, dim);
    eprintln!("3 s clip: {} groups of 10x8 in {:.1} s", input.groups.len(), d.elapsed().as_secs_f64());
}

#[test]
fn e2e_lone_last_frame() {
    if !have_ffmpeg() { eprintln!("skip: no /usr/bin/ffmpeg"); return; }
    let Some(p) = mmproj() else { return };
    let dim = p.cfg().projection_dim;
    let input = rusting_strata::vision::encode_video(&p, &VideoSource::Path(clip_25_frames())).unwrap();
    // 25 frames at 10 fps: n = 5 samples, groups of 2, 2, 1; the lone last frame is encoded as a still.
    assert_groups(&input, &["<0.3 seconds>", "<1.5 seconds>", "<2.4 seconds>"], dim);
}

/// `video_prompt` expands one group per grid and keeps the text around the stamps as text.
#[test]
fn tokenizer_video_prompt_layout() {
    if !have_ffmpeg() { eprintln!("skip: no /usr/bin/ffmpeg"); return; }
    let Some(p) = mmproj() else { return };
    let input = rusting_strata::vision::encode_video(&p, &VideoSource::Path(test_pattern())).unwrap();
    let tok_path = match std::env::var("STRATA_QWEN4") { Ok(p) => p, Err(_) => { eprintln!("skip: STRATA_QWEN4 unset"); return; } };
    let g = rusting_strata::gguf::Gguf::open(Path::new(&tok_path)).expect("open tokenizer gguf");
    let tok = rusting_strata::tokenizer::Tokenizer::from_gguf(&g).expect("tokenizer");
    for t in ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>"] {
        assert!(tok.token_id(t).is_some(), "missing {t}");
    }
    let stamps: Vec<String> = input.groups.iter().map(|g| g.stamp.clone()).collect();
    let grids: Vec<(usize, usize)> = input.groups.iter().map(|g| (g.nx, g.ny)).collect();
    let before = "Describe the video.";
    let after = " What happens?";
    let prompt = rusting_strata::vision::video::video_prompt(&tok, before, &stamps, after, &grids).unwrap();
    // Every stamp is its own piece: the ids of the three stamps, plus the vision tokens and the two texts.
    let s: usize = stamps.iter().map(|s| tok.encode(s).unwrap().len()).sum();
    let n_text = tok.encode(before).unwrap().len() + tok.encode(after).unwrap().len();
    assert_eq!(prompt.ids.len(), n_text + s + 3 * (1 + 80 + 1));
    // Positions: text, then each group's M-RoPE from the running position.
    assert_eq!(prompt.images.len(), 3);
    for (i, grid) in grids.iter().enumerate() {
        assert_eq!((prompt.images[i].width, prompt.images[i].height), *grid);
    }
    let text = tok.encode(before).unwrap().len();
    let first_vs = text + tok.encode(&stamps[0]).unwrap().len();
    let p0 = first_vs + 1;
    assert_eq!(prompt.positions[first_vs], [first_vs as i32, first_vs as i32, first_vs as i32, first_vs as i32]);
    assert_eq!(prompt.positions[first_vs + 1], [p0 as i32, p0 as i32, p0 as i32, 0]);
    let ve = first_vs + 1 + 80;
    assert_eq!(prompt.positions[ve], [(p0 + 10) as i32; 4]);
    assert_eq!(prompt.next_position, prompt.positions.last().unwrap()[0] + 1);
    eprintln!("S = {s} stamp tokens, ids = {}, next_position = {}", prompt.ids.len(), prompt.next_position);
}
