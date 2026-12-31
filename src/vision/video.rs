//! Video input for Qwen3-VL type projectors: ffprobe/ffmpeg decoding, frame sampling and the prompt layout.
//!
//! A video is sampled at 2 fps (clamped to 4..768 frames), resized by the Qwen3-VL video sizing rule and encoded
//! two frames at a time: frame 0 of a pair goes through `v.patch_embd.weight`, frame 1 through
//! `v.patch_embd.weight.1`. Each pair is one image token group after a `<%.1f seconds>` stamp, the midpoint of
//! the pair's source-frame times.

use crate::tokenizer::Tokenizer;
use crate::vision::image::PreprocessedImage;
use crate::vision::mmproj::ProjectorKind;
use crate::vision::projector::VisionProjector;
use crate::vision::Prompt;
use anyhow::Context;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;

/// Where a video's bytes come from: a checked local file, or bytes from the caller (serve feeds them on stdin).
pub enum VideoSource {
    /// Canonical, absolute path.
    Path(PathBuf),
    Bytes(Arc<[u8]>),
}

/// The largest video a request may carry, in bytes. `STRATA_VIDEO_MAX_BYTES` changes it.
pub fn max_video_bytes() -> u64 {
    std::env::var("STRATA_VIDEO_MAX_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(128 << 20)
}

/// What a video costs in the prompt, known from its probe alone: each group's stamp and token grid.
#[derive(Clone, Debug)]
pub struct VideoLayout {
    pub stamps: Vec<String>,
    pub grid: (usize, usize),
}

// MiniCPM-o consumes one independent image per sampled frame, without temporal patch pairing.
fn minicpm_frames(p: &VisionProjector, info: &StreamInfo) -> anyhow::Result<(Vec<i32>, VideoLayout)> {
    let count = info.n_frames.filter(|&n| n > 0).context("video: missing frame count")?;
    anyhow::ensure!(info.fps.is_finite() && info.fps > 0., "invalid frame rate");
    let indices = sample_indices(count, sample_count(count, info.fps).min(64));
    let stamps = indices.iter().map(|&i| format!("<{:.1} seconds>", i as f32 / info.fps)).collect();
    let grid = p.count_tokens(info.width as usize, info.height as usize)?;
    Ok((indices, VideoLayout { stamps, grid }))
}

/// The stamps and token grid `encode_video` will produce for `src`, from the probe, without decoding a frame.
pub fn layout(p: &VisionProjector, src: &VideoSource) -> anyhow::Result<VideoLayout> {
    let c = p.cfg();
    if c.kind == ProjectorKind::MiniCpmO55 { return Ok(minicpm_frames(p, &probe(src)?)?.1); }
    anyhow::ensure!(c.kind == ProjectorKind::Qwen3Vl, "video input needs a qwen3vl_merger projector");
    let info = probe(src)?;
    let p_plan = plan(&info, c.merge_align() as u32)?;
    let align = c.merge_align().max(1);
    let grid = (p_plan.width as usize / align, p_plan.height as usize / align);
    anyhow::ensure!(grid.0 > 0 && grid.1 > 0, "video: {}x{} is too small for a {align}-pixel token", p_plan.width, p_plan.height);
    Ok(VideoLayout { stamps: group_stamps(&p_plan.indices, p_plan.src_fps), grid })
}

/// The first video stream of a file, as ffprobe reports it.
#[derive(Clone, Debug)]
pub struct StreamInfo {
    /// Coded size, before rotation.
    pub enc_width: u32,
    pub enc_height: u32,
    /// Displayed size: coded width scaled by the sample aspect ratio, then swapped for a 90 degree rotation.
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub n_frames: Option<i32>,
    pub duration: Option<f64>,
}

/// The frames a video is sampled to, and the size they are resized to.
#[derive(Clone, Debug)]
pub struct VideoPlan {
    pub indices: Vec<i32>,
    pub width: u32,
    pub height: u32,
    pub src_fps: f64,
}

/// One image token group: its timestamp line, token grid and embeddings (`nx * ny` rows).
#[derive(Clone, Debug)]
pub struct VideoGroup {
    /// `<0.3 seconds>`.
    pub stamp: String,
    pub nx: usize,
    pub ny: usize,
    pub embeddings: Vec<Vec<f32>>,
}

/// Every group of a video, in playback order.
#[derive(Clone, Debug, Default)]
pub struct VideoInput {
    pub groups: Vec<VideoGroup>,
}

/// `"a/b"` as a fraction; a plain float otherwise; 0.0 when neither parses or the result is non-finite.
pub fn parse_rational(s: &str) -> f32 {
    let v = match s.split_once('/') {
        Some((a, b)) => match (a.parse::<f32>(), b.parse::<f32>()) {
            (Ok(a), Ok(b)) if b.is_finite() && b > 0.0 => a / b,
            _ => s.parse::<f32>().unwrap_or(0.0),
        },
        None => s.parse::<f32>().unwrap_or(0.0),
    };
    if v.is_finite() { v } else { 0.0 }
}

/// Parse `ffprobe -of default=noprint_wrappers=1` output for one video stream.
pub fn parse_probe(text: &str) -> anyhow::Result<StreamInfo> {
    let (mut width, mut height) = (0u32, 0u32);
    let mut sar = 1.0f64;
    let mut fps = 0f32;
    let (mut n_frames, mut duration) = (None, None);
    let mut rotation = 0i64;
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else { continue };
        let v = v.trim();
        match k.trim() {
            "width" => width = v.parse().unwrap_or(0),
            "height" => height = v.parse().unwrap_or(0),
            "sample_aspect_ratio" => {
                if let Some((n, d)) = v.split_once(':')
                    && let (Ok(n), Ok(d)) = (n.parse::<f64>(), d.parse::<f64>()) && d > 0.0 {
                    sar = n / d;
                }
            }
            "r_frame_rate" => fps = parse_rational(v),
            "nb_frames" => if v != "N/A" { n_frames = v.parse::<i32>().ok().filter(|&n| n > 0); },
            "duration" => if v != "N/A" { duration = v.parse::<f64>().ok().filter(|d| d.is_finite() && *d > 0.0); },
            "rotation" => rotation = v.parse().unwrap_or(0),
            _ => {}
        }
    }
    anyhow::ensure!(width > 0 && height > 0, "ffprobe: the stream has no frame size");
    anyhow::ensure!(fps.is_finite() && fps > 0.0, "ffprobe: the stream has no frame rate");
    let (mut enc_width, mut enc_height) = (width, height);
    let (mut width, mut height) = (width, height);
    if (0.1..=10.0).contains(&sar) {
        width = ((width as f64 * sar).round_ties_even() as u32).max(1);
    }
    if matches!(rotation % 180, 90 | -90) {
        std::mem::swap(&mut enc_width, &mut enc_height);
        std::mem::swap(&mut width, &mut height);
    }
    Ok(StreamInfo { enc_width, enc_height, width, height, fps, n_frames, duration })
}

/// 2 frames per source second, clamped to 4..768 and to the source frame count.
pub fn sample_count(n_src: i32, fps: f32) -> i32 {
    ((n_src as f64 / fps as f64 * 2.0) as i32).clamp(4, 768).min(n_src)
}

/// `n` evenly spaced source indices, round-half-to-even as C's `nearbyint` does.
pub fn sample_indices(n_src: i32, n: i32) -> Vec<i32> {
    let step = if n > 1 { (n_src - 1) as f64 / (n - 1) as f64 } else { 0.0 };
    (0..n).map(|i| (i as f64 * step).round_ties_even() as i32).collect()
}

/// llama.cpp `mtmd_image_preprocessor_qwen3vl::smart_resize`, including its `n_frames / temporal_factor` rounding.
/// The temporal term is what makes a lone frame (`t_bar == 0`) grow to the minimum pixel count.
pub fn smart_resize_video(
    width: u32,
    height: u32,
    factor: u32,
    min_pixels: i64,
    max_pixels: i64,
    n_frames: i32,
    temporal_factor: i32,
) -> (u32, u32) {
    let f = factor as f64;
    let mut h = height as f64;
    let mut w = width as f64;
    // The video variant first upscales edges below the factor.
    if temporal_factor > 1 && (h < f || w < f) {
        let scale = (f / h).max(f / w);
        h = (h * scale) as i32 as f64;
        w = (w * scale) as i32 as f64;
    }
    let nf = n_frames as f64;
    let t_bar = (nf / temporal_factor as f64).round_ties_even() as i64 * temporal_factor as i64;
    let mut h_bar = (h / f).round_ties_even() as i64 * factor as i64;
    let mut w_bar = (w / f).round_ties_even() as i64 * factor as i64;
    if t_bar * h_bar * w_bar > max_pixels {
        let beta = (nf * h * w / max_pixels as f64).sqrt();
        h_bar = (h / beta / f).floor() as i64 * factor as i64;
        w_bar = (w / beta / f).floor() as i64 * factor as i64;
    } else if t_bar * h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (nf * h * w)).sqrt();
        h_bar = (h * beta / f).ceil() as i64 * factor as i64;
        w_bar = (w * beta / f).ceil() as i64 * factor as i64;
    }
    (w_bar.max(factor as i64) as u32, h_bar.max(factor as i64) as u32)
}

/// Sample a stream: frame indices and the size each frame is resized to.
pub fn plan(info: &StreamInfo, factor: u32) -> anyhow::Result<VideoPlan> {
    let n_frames = info.n_frames.filter(|&n| n > 0).context("no frame count from ffprobe (nb_frames, nb_read_packets)")?;
    anyhow::ensure!(factor > 0, "video: invalid merge alignment 0");
    anyhow::ensure!(info.width > 0 && info.height > 0, "video: invalid frame size {}x{}", info.width, info.height);
    anyhow::ensure!(info.fps.is_finite() && info.fps > 0.0, "video: invalid frame rate {}", info.fps);
    let n = sample_count(n_frames, info.fps);
    let indices = sample_indices(n_frames, n);
    let (width, height) = smart_resize_video(info.width, info.height, factor, 4096, 25165824, n, 2);
    Ok(VideoPlan { indices, width, height, src_fps: info.fps as f64 })
}

/// The `<%.1f seconds>` stamp of every group: the midpoint of the pair's source-frame times.
pub fn group_stamps(indices: &[i32], src_fps: f64) -> Vec<String> {
    let n = indices.len();
    let mut out = Vec::new();
    let mut g = 0;
    while g < n {
        let last = (g + 1).min(n - 1);
        let t = (indices[g] as f64 / src_fps + indices[last] as f64 / src_fps) / 2.0;
        out.push(format!("<{t:.1} seconds>"));
        g += 2;
    }
    out
}

/// A local file as a canonical absolute path. A URL or a protocol prefix (`concat:`, `file:`) is refused before
/// ffmpeg ever sees it; Windows drive-letter paths (`C:\...`, `C:/...`) are allowed.
pub fn check_local_path(s: &str) -> anyhow::Result<PathBuf> {
    anyhow::ensure!(!s.contains("://"), "video: {s} is a URL, not a local file");
    let b = s.as_bytes();
    if b.first().is_some_and(|c| c.is_ascii_alphabetic()) {
        let mut i = 1;
        while i < b.len() && (b[i].is_ascii_alphanumeric() || matches!(b[i], b'+' | b'.' | b'-')) { i += 1; }
        let win_drive = i == 1 && matches!(b.get(2), Some(b'\\' | b'/'));
        anyhow::ensure!(b.get(i) != Some(&b':') || win_drive, "video: {s} names a protocol, not a local file");
    }
    let p = std::fs::canonicalize(s).with_context(|| format!("video {s}"))?;
    anyhow::ensure!(p.is_file(), "video {} is not a file", p.display());
    anyhow::ensure!(p.to_str().is_some(), "video path {} is not UTF-8", p.display());
    Ok(p)
}

const FFPROBE_ENTRIES: &str = "stream=width,height,sample_aspect_ratio,r_frame_rate,nb_frames,duration,start_time:stream_side_data=rotation";

/// The ffprobe argv (without argv[0]) for `src`.
pub fn ffprobe_args(src: &VideoSource) -> Vec<String> {
    probe_argv(src, false, FFPROBE_ENTRIES)
}

/// The argv of the second ffprobe pass, for containers (webm, ogv) that carry no frame count: it demuxes
/// the whole file, without decoding, and reports the packets read, one per displayed frame.
pub fn ffprobe_count_args(src: &VideoSource) -> Vec<String> {
    probe_argv(src, true, "stream=nb_read_packets")
}

fn probe_argv(src: &VideoSource, count_packets: bool, entries: &str) -> Vec<String> {
    let bytes = matches!(src, VideoSource::Bytes(_));
    let mut a: Vec<String> = vec![
        "-v".into(), "quiet".into(),
        "-protocol_whitelist".into(), if bytes { "cache,pipe".into() } else { "file,pipe".into() },
    ];
    if bytes { a.extend(["-read_ahead_limit".into(), "-1".into()]); }
    if count_packets { a.push("-count_packets".into()); }
    a.extend([
        "-show_entries".into(), entries.into(),
        "-select_streams".into(), "v:0".into(),
        "-of".into(), "default=noprint_wrappers=1".into(),
        input_arg(src),
    ]);
    a
}

/// `nb_read_packets=N` from the count pass.
pub fn parse_packet_count(text: &str) -> Option<i32> {
    text.lines().find_map(|l| l.strip_prefix("nb_read_packets=")).and_then(|v| v.trim().parse().ok()).filter(|&n| n > 0)
}

/// The ffmpeg argv (without argv[0]) for `src`, resized from `enc` to `out` when they differ.
pub fn ffmpeg_args(src: &VideoSource, enc: (u32, u32), out: (u32, u32)) -> Vec<String> {
    let bytes = matches!(src, VideoSource::Bytes(_));
    let mut a: Vec<String> = vec![
        "-nostdin".into(), "-loglevel".into(), "error".into(),
        "-protocol_whitelist".into(), if bytes { "cache,pipe".into() } else { "file,pipe".into() },
    ];
    if bytes { a.extend(["-read_ahead_limit".into(), "-1".into()]); }
    a.extend(["-i".into(), input_arg(src)]);
    if out != enc {
        a.extend(["-vf".into(), format!(
            "format=rgb24,scale={}:{}:flags=bicubic+accurate_rnd+full_chroma_int:param0=0:param1=0.5", out.0, out.1)]);
    }
    a.extend(["-f".into(), "rawvideo".into(), "-pix_fmt".into(), "rgb24".into(), "pipe:1".into()]);
    a
}

/// Like `ffmpeg_args`, for ffmpeg to resample the stream to `fps` itself (its `fps` filter), as llama.cpp does for a
/// projector with no video template of its own.
pub fn ffmpeg_fps_args(src: &VideoSource, enc: (u32, u32), out: (u32, u32), fps: f32) -> Vec<String> {
    let mut a = ffmpeg_args(src, enc, enc);
    let end = a.len() - 5;
    let vf = if out != enc { format!("fps={fps:.6},scale={}:{}", out.0, out.1) } else { format!("fps={fps:.6}") };
    a.splice(end..end, ["-vf".to_string(), vf]);
    a
}

fn input_arg(src: &VideoSource) -> String {
    match src {
        VideoSource::Path(p) => {
            let s = p.to_string_lossy();
            // `std::fs::canonicalize` on Windows returns verbatim `\\?\C:\...` or `\\?\UNC\server\share\...`,
            // which ffmpeg's `file:` protocol rejects.
            if let Some(unc) = s.strip_prefix(r"\\?\UNC\") {
                format!(r"file:\\{unc}")
            } else if let Some(rest) = s.strip_prefix(r"\\?\") {
                format!("file:{rest}")
            } else {
                format!("file:{s}")
            }
        }
        VideoSource::Bytes(_) => "cache:pipe:0".into(),
    }
}

/// Tokenize the text around a video's stamps, then expand each group into its image tokens.
pub fn video_prompt(tok: &Tokenizer, before: &str, stamps: &[String], after: &str, grids: &[(usize, usize)]) -> anyhow::Result<Prompt> {
    let vs = tok.token_id("<|vision_start|>").context("tokenizer has no <|vision_start|>")?;
    let ve = tok.token_id("<|vision_end|>").context("tokenizer has no <|vision_end|>")?;
    let pad = tok.token_id("<|image_pad|>").context("tokenizer has no <|image_pad|>")?;
    let mut ids = tok.encode(before)?;
    for stamp in stamps {
        ids.extend(tok.encode(stamp)?);
        ids.extend([vs, pad, ve]);
    }
    ids.extend(tok.encode(after)?);
    super::expand_images(&ids, vs, ve, pad, grids)
}

/// Spawn `cmd` with its stdout piped, feeding `src`'s bytes to stdin when they are not a file.
fn spawn(cmd: &mut Command, src: &VideoSource) -> anyhow::Result<(Child, Option<std::thread::JoinHandle<()>>)> {
    cmd.stdin(if matches!(src, VideoSource::Bytes(_)) { Stdio::piped() } else { Stdio::null() });
    cmd.stdout(Stdio::piped());
    let mut child = cmd.spawn().with_context(|| format!("run {}", cmd.get_program().to_string_lossy()))?;
    let feeder = match src {
        VideoSource::Bytes(b) => {
            let mut stdin = child.stdin.take().context("ffmpeg stdin")?;
            let b = Arc::clone(b);
            // ffprobe/ffmpeg stop reading when they have what they need: a broken pipe is not an error.
            Some(std::thread::spawn(move || { let _ = stdin.write_all(&b); let _ = stdin.flush(); }))
        }
        VideoSource::Path(_) => None,
    };
    Ok((child, feeder))
}

/// Run ffprobe with `args` on `src` and return its stdout.
fn run_ffprobe(src: &VideoSource, args: Vec<String>) -> anyhow::Result<String> {
    let mut cmd = Command::new("ffprobe");
    cmd.args(args);
    cmd.stderr(Stdio::inherit());
    let (child, feeder) = spawn(&mut cmd, src)?;
    let out = child.wait_with_output().context("wait for ffprobe")?;
    if let Some(f) = feeder { let _ = f.join(); }
    anyhow::ensure!(out.status.success(), "ffprobe failed with {}", out.status);
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// ffprobe the first video stream of `src`. A container without a frame count gets a second pass that counts
/// its packets.
pub fn probe(src: &VideoSource) -> anyhow::Result<StreamInfo> {
    let mut info = parse_probe(&run_ffprobe(src, ffprobe_args(src))?)?;
    if info.n_frames.is_none() {
        info.n_frames = parse_packet_count(&run_ffprobe(src, ffprobe_count_args(src))?);
    }
    Ok(info)
}

/// Raw RGB frames from ffmpeg's `pipe:1`, read in order.
pub struct FrameReader {
    child: Child,
    out: Option<std::process::ChildStdout>,
    feeder: Option<std::thread::JoinHandle<()>>,
    /// Index of the next frame on the pipe.
    pos: i32,
    frame: Vec<u8>,
    last: Option<i32>,
}

impl FrameReader {
    /// Start ffmpeg for `src`, resizing from the encoded size `enc` to `size`.
    pub fn start(src: &VideoSource, enc: (u32, u32), size: (u32, u32)) -> anyhow::Result<FrameReader> {
        Self::spawn_with(src, ffmpeg_args(src, enc, size), size)
    }

    /// Start ffmpeg resampling to `fps`, the frames at `size`; read them in order until `frame` gives `None`.
    pub fn start_fps(src: &VideoSource, enc: (u32, u32), size: (u32, u32), fps: f32) -> anyhow::Result<FrameReader> {
        Self::spawn_with(src, ffmpeg_fps_args(src, enc, size, fps), size)
    }

    fn spawn_with(src: &VideoSource, args: Vec<String>, size: (u32, u32)) -> anyhow::Result<FrameReader> {
        let mut cmd = Command::new("ffmpeg");
        cmd.args(args);
        cmd.stderr(Stdio::inherit());
        let (mut child, feeder) = spawn(&mut cmd, src)?;
        let out = child.stdout.take();
        Ok(FrameReader {
            child,
            out,
            feeder,
            pos: 0,
            frame: vec![0u8; size.0 as usize * size.1 as usize * 3],
            last: None,
        })
    }

    /// The `want`-th source frame as RGB24, or `None` at the end of the stream. Asking again for the last frame
    /// returns the same buffer (a repeated sample index).
    pub fn frame(&mut self, want: i32) -> anyhow::Result<Option<&[u8]>> {
        if self.last == Some(want) { return Ok(Some(&self.frame)); }
        while self.pos < want {
            if !read_frame(&mut self.out, &mut self.frame)? { return self.end_of_stream(); }
            self.pos += 1;
        }
        anyhow::ensure!(self.pos == want, "video: frame {want} is behind the decoder at {}", self.pos);
        if !read_frame(&mut self.out, &mut self.frame)? { return self.end_of_stream(); }
        self.pos += 1;
        self.last = Some(want);
        Ok(Some(&self.frame))
    }

    /// The pipe ended on a frame boundary: that is the end of the video only when ffmpeg exited cleanly.
    fn end_of_stream(&mut self) -> anyhow::Result<Option<&[u8]>> {
        self.out.take();
        let status = self.child.wait().context("wait for ffmpeg")?;
        anyhow::ensure!(status.success(), "ffmpeg exited with {status} after {} frames", self.pos);
        Ok(None)
    }
}

impl Drop for FrameReader {
    fn drop(&mut self) {
        self.out.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(f) = self.feeder.take() { let _ = f.join(); }
    }
}

/// Read one RGB24 frame; `false` at an end of stream on a frame boundary. A frame cut short is an error.
fn read_frame<R: Read>(out: &mut Option<R>, buf: &mut [u8]) -> anyhow::Result<bool> {
    let Some(stdout) = out else { return Ok(false) };
    let mut got = 0;
    while got < buf.len() {
        match stdout.read(&mut buf[got..]) {
            Ok(0) if got == 0 => return Ok(false),
            Ok(0) => anyhow::bail!("ffmpeg ended in the middle of a frame ({got} of {} bytes)", buf.len()),
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e).context("read a frame from ffmpeg"),
        }
    }
    Ok(true)
}

/// Decode, sample and encode a video into one image token group per pair of frames.
pub fn encode_video(p: &VisionProjector, src: &VideoSource) -> anyhow::Result<VideoInput> {
    let c = p.cfg();
    if c.kind == ProjectorKind::MiniCpmO55 {
        let info = probe(src)?;
        let (indices, VideoLayout { stamps, grid: (nx, ny) }) = minicpm_frames(p, &info)?;
        let (w, h) = (nx * c.merge_align(), ny * c.merge_align());
        let mut reader = FrameReader::start(src, (info.enc_width, info.enc_height), (w as u32, h as u32))?;
        let mut groups = Vec::new();
        for (i, stamp) in indices.into_iter().zip(stamps) {
            let rgb = reader.frame(i)?.context("video ended before the requested frame")?;
            let frame = PreprocessedImage::from_u8(w, h, rgb, c.image_mean, c.image_std)?;
            groups.push(VideoGroup { stamp, nx, ny, embeddings: p.encode(&frame)? });
        }
        return Ok(VideoInput { groups });
    }
    anyhow::ensure!(c.kind == ProjectorKind::Qwen3Vl, "video input needs a qwen3vl_merger projector");
    let info = probe(src)?;
    let p_plan = plan(&info, c.merge_align() as u32)?;
    let mut reader = FrameReader::start(src, (info.enc_width, info.enc_height), (p_plan.width, p_plan.height))?;
    let size = (p_plan.width, p_plan.height);
    let mut frames: Vec<PreprocessedImage> = Vec::with_capacity(p_plan.indices.len());
    for &idx in &p_plan.indices {
        let Some(rgb) = reader.frame(idx)? else { break };
        frames.push(PreprocessedImage::from_u8(size.0 as usize, size.1 as usize, rgb, c.image_mean, c.image_std)?);
    }
    anyhow::ensure!(!frames.is_empty(), "video: no frames decoded from the stream");
    drop(reader);
    let indices = &p_plan.indices[..frames.len()];
    let align = c.merge_align().max(1);
    let (nx, ny) = (size.0 as usize / align, size.1 as usize / align);
    anyhow::ensure!(nx > 0 && ny > 0, "video: {size:?} is too small for a {align}-pixel token");
    let mut groups = Vec::with_capacity(frames.len().div_ceil(2));
    for (g, stamp) in group_stamps(indices, p_plan.src_fps).into_iter().enumerate() {
        let f0 = &frames[2 * g];
        let embeddings = match frames.get(2 * g + 1) {
            Some(f1) => p.encode_pair(f0, f1)?,
            None => p.encode(f0)?,
        };
        anyhow::ensure!(embeddings.len() == nx * ny, "video group {g}: {} rows, expected {nx}x{ny}", embeddings.len());
        groups.push(VideoGroup { stamp, nx, ny, embeddings });
    }
    Ok(VideoInput { groups })
}

/// llama.cpp's sampling rate for a projector with no video template: `--video-fps`.
pub const DEFAULT_FPS: f32 = 4.0;

/// The frames of a video laid out as llama.cpp does for a projector with no video template (Gemma 4): ffmpeg's `fps`
/// filter at the video's own size, every frame its own image, and after the frame that crosses each 5 s a `[XmY.YYs]` mark.
pub struct FrameSet {
    /// The rate the frames were taken at: `DEFAULT_FPS`-like, lowered when the video would not fit the token budget.
    pub fps: f32,
    /// Token grid and embeddings of every frame.
    pub frames: Vec<((usize, usize), Vec<Vec<f32>>)>,
    /// The text that follows frame `i`, mostly empty.
    pub marks: Vec<String>,
}

/// `fps`, or the rate at which a video of `duration` seconds takes `budget` tokens at `per_frame` each (5% under,
/// for the frame count ffmpeg's rounding adds), when it would take more.
pub fn budget_fps(duration: f64, fps: f32, per_frame: usize, budget: usize) -> f32 {
    let cost = (duration * fps as f64 + 0.5).max(1.0) * per_frame as f64;
    if cost <= budget as f64 { fps } else { (fps as f64 * budget as f64 / cost * 0.95) as f32 }
}

/// The `[XmY.YYs]` mark after frame `i` of a video sampled at `fps`, if one is due: `next_ms` is the time of the next.
pub fn frame_mark(i: usize, fps: f32, next_ms: &mut f32, interval_ms: f32) -> String {
    let elapsed_ms = i as f32 / fps * 1000.0;
    if elapsed_ms < *next_ms { return String::new(); }
    *next_ms += interval_ms;
    let s = elapsed_ms / 1000.0;
    let m = (s / 60.0) as i32;
    format!("[{m}m{:.2}s]", s - m as f32 * 60.0)
}

/// Decode `src` at `fps` (lowered to fit `budget` tokens) and encode every frame as an image.
pub fn encode_frames(p: &VisionProjector, src: &VideoSource, fps: f32, budget: usize) -> anyhow::Result<FrameSet> {
    anyhow::ensure!(fps.is_finite() && fps > 0.0, "video: invalid frame rate {fps}");
    let info = probe(src)?;
    anyhow::ensure!(info.width > 0 && info.height > 0, "video: invalid frame size {}x{}", info.width, info.height);
    let (nx, ny) = p.count_tokens(info.width as usize, info.height as usize)?;
    anyhow::ensure!(nx * ny <= budget, "video: one frame takes {} tokens, over the video's {budget}", nx * ny);
    let duration = info.duration.or_else(|| info.n_frames.map(|n| n as f64 / info.fps as f64));
    let fps = duration.map_or(fps, |d| budget_fps(d, fps, nx * ny, budget));
    let mut reader = FrameReader::start_fps(src, (info.enc_width, info.enc_height), (info.width, info.height), fps)?;
    let (mut frames, mut marks, mut next_ms, mut tokens) = (Vec::new(), Vec::new(), 0.0f32, 0usize);
    while let Some(rgb) = reader.frame(frames.len() as i32)? {
        let img = crate::vision::Rgb::from_raw(info.width, info.height, rgb.to_vec()).context("video: frame size")?;
        let (feats, nx, ny) = crate::vision::encode_image(p, &img)?;
        tokens += nx * ny;
        anyhow::ensure!(tokens <= budget, "video: more than {budget} tokens at {fps:.2} fps; use a shorter video");
        marks.push(frame_mark(frames.len(), fps, &mut next_ms, 5000.0));
        frames.push(((nx, ny), feats));
    }
    anyhow::ensure!(!frames.is_empty(), "video: no frames decoded from the stream");
    Ok(FrameSet { fps, frames, marks })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn indices_of(n_src: i32, fps: f32) -> Vec<i32> {
        let n = sample_count(n_src, fps);
        sample_indices(n_src, n)
    }

    #[test]
    fn a_frame_cut_short_is_an_error() {
        let mut buf = [0u8; 6];
        let mut src = Some(std::io::Cursor::new(vec![1u8; 12]));
        assert!(read_frame(&mut src, &mut buf).unwrap());
        assert!(read_frame(&mut src, &mut buf).unwrap());
        assert!(!read_frame(&mut src, &mut buf).unwrap(), "a boundary end is a clean end");
        let mut cut = Some(std::io::Cursor::new(vec![1u8; 9]));
        assert!(read_frame(&mut cut, &mut buf).unwrap());
        let err = read_frame(&mut cut, &mut buf).unwrap_err().to_string();
        assert!(err.contains("3 of 6"), "{err}");
    }

    #[test]
    fn packet_count_pass() {
        assert_eq!(parse_packet_count("nb_read_packets=30\n"), Some(30));
        assert_eq!(parse_packet_count("nb_read_packets=N/A\n"), None);
        assert_eq!(parse_packet_count("nb_read_packets=0\n"), None);
        assert_eq!(parse_packet_count(""), None);
        let a = ffprobe_count_args(&VideoSource::Bytes(Arc::from(vec![0u8].into_boxed_slice())));
        let wl = a.iter().position(|x| x == "-protocol_whitelist").unwrap();
        assert_eq!(a[wl + 1], "cache,pipe");
        assert!(a.iter().any(|x| x == "-count_packets"));
        assert!(a.iter().any(|x| x == "stream=nb_read_packets"));
        assert_eq!(a.last().unwrap(), "cache:pipe:0");
    }

    #[test]
    fn samples_two_frames_a_second() {
        assert_eq!(indices_of(300, 30.0), [0, 16, 31, 47, 63, 79, 94, 110, 126, 142, 157, 173, 189, 205, 220, 236, 252, 268, 283, 299]);
        assert_eq!(indices_of(30, 10.0), [0, 6, 12, 17, 23, 29]);
        assert_eq!(indices_of(25, 10.0), [0, 6, 12, 18, 24]);
        assert_eq!(indices_of(3, 30.0), [0, 1, 2]);
        assert_eq!(indices_of(1, 30.0), [0]);
        let ntsc = parse_rational("30000/1001");
        let n = sample_count(7200, ntsc);
        assert_eq!(n, 480);
        assert_eq!(&sample_indices(7200, n)[..12], [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165]);
        assert_eq!(indices_of(3000, 25.0).len(), 240);
    }

    #[test]
    fn stamps_are_pair_midpoints() {
        let stamps = |n_src: i32, fps: f32| group_stamps(&indices_of(n_src, fps), fps as f64);
        assert_eq!(stamps(300, 30.0), ["<0.3 seconds>", "<1.3 seconds>", "<2.4 seconds>", "<3.4 seconds>", "<4.5 seconds>",
            "<5.5 seconds>", "<6.6 seconds>", "<7.6 seconds>", "<8.7 seconds>", "<9.7 seconds>"]);
        assert_eq!(stamps(30, 10.0), ["<0.3 seconds>", "<1.4 seconds>", "<2.6 seconds>"]);
        assert_eq!(stamps(25, 10.0), ["<0.3 seconds>", "<1.5 seconds>", "<2.4 seconds>"]);
        assert_eq!(stamps(3, 30.0), ["<0.0 seconds>", "<0.1 seconds>"]);
        assert_eq!(group_stamps(&[0, 1, 2, 3, 4, 5, 6, 7], 2.0), ["<0.2 seconds>", "<1.2 seconds>", "<2.2 seconds>", "<3.2 seconds>"]);
    }

    #[test]
    fn video_sizes_match_the_reference() {
        let size = |w, h, n| smart_resize_video(w, h, 32, 4096, 25165824, n, 2);
        assert_eq!(size(1280, 720, 20), (1280, 704));
        assert_eq!(size(320, 240, 6), (320, 256));
        assert_eq!(size(320, 240, 5), (320, 256));
        assert_eq!(size(1920, 1080, 768), (224, 128));
        assert_eq!(size(3840, 2160, 20), (1472, 832));
        assert_eq!(size(16, 16, 4), (32, 32));
        assert_eq!(size(20, 10, 4), (64, 32));
        // A lone frame has t_bar 0, so it is grown to the minimum pixel count.
        assert_eq!(size(1280, 720, 1), (96, 64));
        assert_eq!(size(64, 64, 6), (64, 64));
        assert_eq!(size(1280, 720, 3), (1280, 704));
    }

    #[test]
    fn probe_parses_sar_rotation_and_missing_counts() {
        let text = "width=1440\nheight=1080\nsample_aspect_ratio=4:3\nr_frame_rate=30000/1001\nnb_frames=N/A\nduration=10.010000\nrotation=-90\n";
        let info = parse_probe(text).unwrap();
        assert_eq!((info.enc_width, info.enc_height), (1080, 1440));
        assert_eq!((info.width, info.height), (1080, 1920));
        assert_eq!(info.n_frames, None);
        assert_eq!(info.duration, Some(10.01));
        let err = plan(&info, 32).unwrap_err().to_string();
        assert!(err.contains("nb_frames"), "{err}");
    }

    #[test]
    fn probe_rejects_a_missing_rate() {
        assert!(parse_probe("width=64\nheight=64\n").is_err());
        assert!(parse_probe("height=64\nr_frame_rate=10/1\n").is_err());
    }

    #[test]
    fn local_paths_only() {
        for s in ["http://x", "concat:a|b", "file:/x", "-i"] {
            assert!(check_local_path(s).is_err(), "{s}");
        }
    }

    #[test]
    fn windows_paths_and_malformed_probe_values() {
        // Windows drive-letter paths (C:\... and C:/...) must not be misclassified as URL/ffmpeg protocols.
        for s in [r"C:\nonexistent\strata-clip.mp4", "D:/nonexistent/strata-clip.mp4"] {
            let err = check_local_path(s).unwrap_err().to_string();
            assert!(!err.contains("protocol"), "Windows path {s} rejected as protocol: {err}");
        }
        // Drive-relative syntax without separator (C:clip.mp4) and real schemes stay rejected as protocols.
        for s in ["C:clip.mp4", "concat:a|b", "file:/x", "pipe:0"] {
            let err = check_local_path(s).unwrap_err().to_string();
            assert!(err.contains("protocol"), "expected protocol rejection for {s}, got: {err}");
        }

        // Canonicalized Windows verbatim paths (\\?\C:\... and \\?\UNC\...) must strip \\?\ for ffmpeg `file:`.
        let win_arg = ffprobe_args(&VideoSource::Path(PathBuf::from(r"\\?\C:\clips\a.mp4")));
        assert_eq!(win_arg.last().unwrap(), r"file:C:\clips\a.mp4");
        let unc_arg = ffprobe_args(&VideoSource::Path(PathBuf::from(r"\\?\UNC\server\share\a.mp4")));
        assert_eq!(unc_arg.last().unwrap(), r"file:\\server\share\a.mp4");

        // nb_frames=0 and non-positive/non-finite duration are treated as missing so probe() falls back to packet count.
        let zero = parse_probe("width=64\nheight=64\nr_frame_rate=10/1\nnb_frames=0\nduration=0\n").unwrap();
        assert_eq!(zero.n_frames, None);
        assert_eq!(zero.duration, None);
        let neg = parse_probe("width=64\nheight=64\nr_frame_rate=10/1\nnb_frames=-5\nduration=inf\n").unwrap();
        assert_eq!(neg.n_frames, None);
        assert_eq!(neg.duration, None);
        // Direct plan() with non-positive n_frames must error instead of producing u32::MAX dimensions.
        let mut bad_info = zero.clone();
        bad_info.n_frames = Some(0);
        assert!(plan(&bad_info, 32).is_err());

        // Non-finite frame rates (inf or rational overflow) must be rejected.
        assert_eq!(parse_rational("inf"), 0.0);
        assert_eq!(parse_rational("1e38/1e-5"), 0.0);
        assert!(parse_probe("width=64\nheight=64\nr_frame_rate=inf\n").is_err());
        assert!(parse_probe("width=64\nheight=64\nr_frame_rate=1e38/1e-5\n").is_err());

        // Extreme SAR must never round displayed width down to 0.
        let narrow = parse_probe("width=1\nheight=64\nsample_aspect_ratio=1:10\nr_frame_rate=10/1\n").unwrap();
        assert_eq!(narrow.width, 1);
    }

    #[test]
    fn decoder_arguments_are_whitelisted() {
        let clip = VideoSource::Path(PathBuf::from("/tmp/claude/qwen4-video/a.mp4"));
        let bytes = VideoSource::Bytes(Arc::from(&b"x"[..]));
        for (src, wl) in [(&clip, "file,pipe"), (&bytes, "cache,pipe")] {
            for args in [ffprobe_args(src), ffmpeg_args(src, (320, 240), (320, 256))] {
                let w = args.iter().position(|a| a == "-protocol_whitelist").unwrap();
                let i = args.iter().position(|a| a == "-i" || a == "-show_entries").unwrap();
                assert!(w < i, "{args:?}");
                assert_eq!(args[w + 1], wl);
            }
            let probes = ffprobe_args(src);
            assert!(probes.iter().any(|a| a == "-select_streams"));
            assert_eq!(probes.last().unwrap(), if wl == "file,pipe" { "file:/tmp/claude/qwen4-video/a.mp4" } else { "cache:pipe:0" });
            if wl == "cache,pipe" {
                assert!(probes.iter().any(|a| a == "cache:pipe:0"));
                assert!(!probes.iter().any(|a| a.contains("/tmp/")));
                assert!(probes.windows(2).any(|p| p == ["-read_ahead_limit", "-1"]));
            }
        }
        let vf = |enc, out| ffmpeg_args(&clip, enc, out).iter().position(|a| a == "-vf").is_some();
        assert!(!vf((320, 240), (320, 240)));
        assert!(vf((320, 240), (320, 256)));
    }

    #[test]
    fn expanded_positions_follow_each_grid() {
        // Each 3x2 grid: vision_start, 6 image rows, vision_end.
        let ids = [100, 10, 20, 30, 101, 10, 20, 30, 102];
        let p = super::super::expand_images(&ids, 10, 30, 20, &[(3, 2), (3, 2)]).unwrap();
        assert_eq!(p.images.iter().map(|s| s.start).collect::<Vec<_>>(), [2, 11]);
        assert_eq!(p.positions[8], [5, 5, 5, 5]);
        assert_eq!(p.positions[9], [6, 6, 6, 6]);
        assert_eq!(p.positions[10], [7, 7, 7, 7]);
        assert_eq!(p.positions[11], [8, 8, 8, 0]);
        assert_eq!(p.positions[16], [8, 9, 10, 0]);
        assert_eq!(p.positions[17], [11, 11, 11, 11]);
        assert_eq!(p.positions[18], [12, 12, 12, 12]);
        assert_eq!(p.next_position, 13);
    }

    #[test]
    fn fps_filter_goes_before_the_output_options() {
        let src = VideoSource::Bytes(Arc::from(vec![0u8].into_boxed_slice()));
        let a = ffmpeg_fps_args(&src, (64, 48), (64, 48), 4.0);
        let vf = a.iter().position(|x| x == "-vf").unwrap();
        assert_eq!(a[vf + 1], "fps=4.000000");
        assert_eq!(&a[vf + 2..], ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]);
        assert_eq!(a[a.iter().position(|x| x == "-i").unwrap() + 1], "cache:pipe:0");
        let b = ffmpeg_fps_args(&src, (64, 48), (80, 48), 2.5);
        assert_eq!(b[b.iter().position(|x| x == "-vf").unwrap() + 1], "fps=2.500000,scale=80:48");
    }

    #[test]
    fn marks_follow_llama_cpp() {
        // 4 fps: a mark after frame 0, then after the first frame at or past each further 5 s.
        let (mut next, mut got) = (0.0f32, vec![]);
        for i in 0..45 { let m = frame_mark(i, 4.0, &mut next, 5000.0); if !m.is_empty() { got.push((i, m)); } }
        assert_eq!(got, [(0, "[0m0.00s]".to_string()), (20, "[0m5.00s]".into()), (40, "[0m10.00s]".into())]);
        let (mut next, mut m) = (0.0f32, String::new());
        for i in 0..=250 { let x = frame_mark(i, 4.0, &mut next, 5000.0); if !x.is_empty() { m = x; } }
        assert_eq!(m, "[1m0.00s]");
    }

    #[test]
    fn budget_lowers_the_rate_only_when_needed() {
        assert_eq!(budget_fps(10.0, 4.0, 100, 10_000), 4.0);
        let f = budget_fps(100.0, 4.0, 100, 10_000);
        assert!(f < 1.0 && f > 0.5, "{f}");
        assert!((100.0 * f as f64 + 0.5) * 100.0 <= 10_000.0);
    }
}
