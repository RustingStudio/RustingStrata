//! Image decoding, smart resize and normalization matching llama.cpp's mtmd preprocessing.

use anyhow::{Context, bail};
use base64::Engine as _;
use image::{DynamicImage, ImageDecoder, RgbImage};
use std::io::{BufReader, Read};
use std::path::Path;
use std::time::Duration;
use ureq::unversioned::resolver::{DefaultResolver, ResolvedSocketAddrs, Resolver};
use ureq::unversioned::transport::{DefaultConnector, NextTimeout};

/// A decoded RGB image with rows top-to-bottom and interleaved channels (`R G B R G B ...`).
pub type Rgb = RgbImage;

/// A projector input: RGB pixels scaled to `[0,1]` and normalized with the projector's mean/std.
pub struct PreprocessedImage {
    pub width: usize,
    pub height: usize,
    /// `width * height * 3`, interleaved RGB.
    pub rgb: Vec<f32>,
}

impl PreprocessedImage {
    pub fn from_u8(width: usize, height: usize, bytes: &[u8], mean: [f32; 3], std: [f32; 3]) -> anyhow::Result<Self> {
        anyhow::ensure!(bytes.len() == width * height * 3, "image buffer has {} bytes for {width}x{height}", bytes.len());
        let mut rgb = vec![0.0; bytes.len()];
        for (o, &v) in rgb.iter_mut().zip(bytes) {
            // The channel is implied by the position in each RGB triple.
            *o = v as f32 / 255.0;
        }
        for (i, o) in rgb.iter_mut().enumerate() {
            let c = i % 3;
            *o = (*o - mean[c]) / std[c];
        }
        Ok(PreprocessedImage { width, height, rgb })
    }
}

/// Decode a PNG/JPEG/WebP/TIFF byte stream to RGB.
pub fn decode_bytes(bytes: &[u8]) -> anyhow::Result<Rgb> {
    let img = image::load_from_memory(bytes).context("decode image")?;
    Ok(to_rgb(img))
}

/// Decode an image file to RGB. EXIF orientation is not applied, matching stb_image in llama.cpp.
pub fn decode_path(path: &Path) -> anyhow::Result<Rgb> {
    let img = image::ImageReader::open(path).with_context(|| format!("open image {}", path.display()))?.decode()
        .with_context(|| format!("decode image {}", path.display()))?;
    Ok(to_rgb(img))
}

fn to_rgb(img: DynamicImage) -> Rgb {
    // `to_rgb8` expands grayscale and drops alpha; the buffer stays row-major, top-to-bottom.
    img.to_rgb8()
}

/// Read raw encoded image bytes once from a file path, `data:` URL, or `http(s)` URL.
pub fn load_bytes(src: &str) -> anyhow::Result<Vec<u8>> {
    if let Some(rest) = src.strip_prefix("data:") {
        return decode_data_url(rest);
    }
    if src.starts_with("http://") || src.starts_with("https://") {
        return fetch_url(src);
    }
    let path = Path::new(src);
    std::fs::read(path).with_context(|| format!("read image {}", path.display()))
}

/// The bytes of a `data:` or `http(s)` source, at most `max` of them. Never a file path: the source comes from a
/// request. An `http(s)` source goes through the same public-address check as an image.
pub fn load_remote_bytes(src: &str, max: u64) -> anyhow::Result<Vec<u8>> {
    let bytes = if let Some(rest) = src.strip_prefix("data:") {
        decode_data_url(rest)?
    } else if src.starts_with("http://") || src.starts_with("https://") {
        fetch_body(src)?.with_config().limit(max).read_to_vec().with_context(|| format!("read {src} (limit {max} bytes)"))?
    } else {
        anyhow::bail!("source is not a data: or http(s) URL");
    };
    anyhow::ensure!(bytes.len() as u64 <= max, "{} bytes exceed the limit of {max}", bytes.len());
    Ok(bytes)
}

/// Read an image's `(width, height)` from encoded bytes without decoding its pixels.
pub fn dimensions_from_bytes(bytes: &[u8]) -> anyhow::Result<(usize, usize)> {
    let (w, h) = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format().context("guess image format")?
        .into_dimensions().context("read image dimensions")?;
    Ok((w as usize, h as usize))
}

/// Read just the size-bearing header for PNG, JPEG and WebP. TIFF directories may follow the pixels.
fn stream_dimensions(reader: impl Read) -> anyhow::Result<(usize, usize)> {
    fn read<const N: usize>(r: &mut impl Read) -> std::io::Result<[u8; N]> {
        let mut bytes = [0; N];
        r.read_exact(&mut bytes)?;
        Ok(bytes)
    }
    let mut r = BufReader::new(reader);
    let be16 = |b| u16::from_be_bytes(b) as usize;
    let dims = match &read::<2>(&mut r)? {
        b"\x89P" => {
            anyhow::ensure!(&read::<14>(&mut r)? == b"NG\r\n\x1a\n\0\0\0\rIHDR", "invalid PNG header");
            (u32::from_be_bytes(read(&mut r)?) as usize, u32::from_be_bytes(read(&mut r)?) as usize)
        }
        b"\xff\xd8" => loop {
            anyhow::ensure!(read::<1>(&mut r)? == [0xff], "invalid JPEG marker");
            let mut marker = read::<1>(&mut r)?[0];
            while marker == 0xff { marker = read::<1>(&mut r)?[0]; }
            match marker {
                0xda | 0xd9 => bail!("JPEG frame header missing"),
                0x01 | 0xd0..=0xd7 => continue,
                _ => {}
            }
            let len = be16(read(&mut r)?);
            anyhow::ensure!(len >= 2, "invalid JPEG segment length");
            if matches!(marker, 0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) {
                anyhow::ensure!(len >= 8, "invalid JPEG frame length");
                let _precision = read::<1>(&mut r)?;
                let height = be16(read(&mut r)?);
                break (be16(read(&mut r)?), height);
            }
            let skip = (len - 2) as u64;
            anyhow::ensure!(std::io::copy(&mut r.by_ref().take(skip), &mut std::io::sink())? == skip, "truncated JPEG segment");
        },
        b"RI" => {
            let header = read::<18>(&mut r)?;
            anyhow::ensure!(&header[..2] == b"FF" && &header[6..10] == b"WEBP", "invalid WebP header");
            match &header[10..14] {
                b"VP8 " => {
                    let frame = read::<10>(&mut r)?;
                    anyhow::ensure!(frame[3..6] == [0x9d, 1, 0x2a], "invalid VP8 frame");
                    let size = |a, b| (u16::from_le_bytes([a, b]) & 0x3fff) as usize;
                    (size(frame[6], frame[7]), size(frame[8], frame[9]))
                }
                b"VP8L" => {
                    anyhow::ensure!(read::<1>(&mut r)? == [0x2f], "invalid VP8L signature");
                    let bits = u32::from_le_bytes(read(&mut r)?);
                    ((bits as usize & 0x3fff) + 1, ((bits >> 14) as usize & 0x3fff) + 1)
                }
                b"VP8X" => {
                    let canvas = read::<10>(&mut r)?;
                    let size = |i: usize| u32::from_le_bytes([canvas[i], canvas[i + 1], canvas[i + 2], 0]) as usize + 1;
                    (size(4), size(7))
                }
                _ => bail!("unsupported WebP header"),
            }
        }
        order @ (b"II" | b"MM") => {
            // TIFF directories use absolute offsets. Bound the seekable copy like an HTTP image.
            let mut bytes = order.to_vec();
            r.take(10 * 1024 * 1024 - 2).read_to_end(&mut bytes)?;
            dimensions_from_bytes(&bytes)?
        }
        _ => bail!("unrecognized image format"),
    };
    anyhow::ensure!(dims.0 > 0 && dims.1 > 0, "empty image dimensions");
    Ok(dims)
}

/// Read an image's `(width, height)` from a file path, `data:` URL, or `http(s)` URL without decoding its pixels.
pub fn image_dimensions(src: &str) -> anyhow::Result<(usize, usize)> {
    if let Some(rest) = src.strip_prefix("data:") {
        let payload = data_payload(rest)?.as_bytes();
        return stream_dimensions(base64::read::DecoderReader::new(payload, &base64::engine::general_purpose::STANDARD));
    }
    if src.starts_with("http://") || src.starts_with("https://") {
        return stream_dimensions(fetch_body(src)?.into_reader().take(10 * 1024 * 1024));
    }
    let path = Path::new(src);
    let (w, h) = image::ImageReader::open(path).with_context(|| format!("open image {}", path.display()))?
        .with_guessed_format().with_context(|| format!("guess image format {}", path.display()))?
        .into_dimensions().with_context(|| format!("read image dimensions {}", path.display()))?;
    Ok((w as usize, h as usize))
}

/// Load an image from a file path, a `data:` URL, or an `http(s)` URL.
pub fn load_image(src: &str) -> anyhow::Result<Rgb> {
    if let Some(rest) = src.strip_prefix("data:") {
        return decode_bytes(&decode_data_url(rest)?);
    }
    if src.starts_with("http://") || src.starts_with("https://") {
        return decode_bytes(&fetch_url(src)?);
    }
    decode_path(Path::new(src))
}

/// `load_image` as mistral-common does it: turned as its EXIF orientation says (most phones store portrait photos lying on
/// their side), and with transparent areas over white instead of the colour stored below them.
pub fn load_image_on_white(src: &str) -> anyhow::Result<Rgb> { decode_on_white(&load_bytes(src)?) }

fn decode_on_white(bytes: &[u8]) -> anyhow::Result<Rgb> {
    let mut img = image::load_from_memory(bytes).context("decode image")?;
    // Metadata that cannot be read is no reason to refuse the picture.
    let turn = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().ok().and_then(|r| r.into_decoder().ok()?.orientation().ok());
    if let Some(turn) = turn { img.apply_orientation(turn); }
    if !img.color().has_alpha() { return Ok(to_rgb(img)); }
    let img = img.to_rgba8();
    let over = |p: &image::Rgba<u8>, c: usize| ((p[c] as u32 * p[3] as u32 + 255 * (255 - p[3] as u32) + 127) / 255) as u8;
    Ok(RgbImage::from_fn(img.width(), img.height(), |x, y| { let p = img.get_pixel(x, y); image::Rgb([0, 1, 2].map(|c| over(p, c))) }))
}

fn data_payload(rest: &str) -> anyhow::Result<&str> {
    let (meta, payload) = rest.split_once(',').context("data URL without a comma")?;
    anyhow::ensure!(meta.contains(";base64"), "only base64 data URLs are supported");
    Ok(payload)
}

fn decode_data_url(rest: &str) -> anyhow::Result<Vec<u8>> {
    base64::engine::general_purpose::STANDARD.decode(data_payload(rest)?).context("decode data URL base64")
}

fn fetch_url(url: &str) -> anyhow::Result<Vec<u8>> {
    fetch_body(url)?.read_to_vec().context("read image body")
}

fn fetch_body(url: &str) -> anyhow::Result<ureq::Body> {
    check_public_url(url)?;
    // Without a proxy, the agent's lookups go through the same rule, so a changed DNS answer or a redirect cannot reach a private address.
    let r = agent().get(url).call().with_context(|| format!("fetch {url}"))?;
    // A 3xx comes back only through a proxy (see `agent_with`): say so, rather than fail to decode its body.
    anyhow::ensure!(!r.status().is_redirection(), "image URL {url} redirects ({}); redirects are not followed through a proxy, give the address it redirects to", r.status());
    Ok(r.into_body())
}

/// A new agent per image download, as before: downloads are rare next to inference, and the proxy variables are read
/// each time (a cached agent would keep the first ones for the whole process).
fn agent() -> ureq::Agent { agent_with(ureq::Proxy::try_from_env()) }

fn agent_with(proxy: Option<ureq::Proxy>) -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_global(Some(Duration::from_secs(30)))
        // A proxy resolves the hosts it connects to, so the connect-time check cannot see a redirect target through it.
        .max_redirects(if proxy.is_some() { 0 } else { 10 })
        .proxy(proxy)
        .build();
    ureq::Agent::with_parts(config, DefaultConnector::new(), PublicResolver::default())
}

/// ureq's resolver, refusing a host with any address `check_public_url` would refuse; it runs for every connection.
#[derive(Debug, Default)]
struct PublicResolver(DefaultResolver);

impl Resolver for PublicResolver {
    fn resolve(&self, uri: &ureq::http::Uri, config: &ureq::config::Config, timeout: NextTimeout) -> Result<ResolvedSocketAddrs, ureq::Error> {
        let addrs = self.0.resolve(uri, config, timeout)?;
        // The configured proxy is the operator's choice, so its own address is let through.
        let is_proxy = config.proxy().is_some_and(|p| uri.host() == Some(p.host()));
        if is_proxy || std::env::var("STRATA_ALLOW_PRIVATE_IMAGE_URLS").is_ok_and(|v| v == "1") || addrs.iter().all(|a| is_public_ip(a.ip().to_canonical())) { return Ok(addrs); }
        Err(std::io::Error::other(format!("{} resolves to a private or loopback address", uri.host().unwrap_or_default())).into())
    }
}

/// Reject URLs whose host resolves to a loopback, private, link-local or otherwise non-global address.
/// `STRATA_ALLOW_PRIVATE_IMAGE_URLS=1` disables the check for tests and trusted local setups.
pub fn check_public_url(url: &str) -> anyhow::Result<()> {
    if std::env::var("STRATA_ALLOW_PRIVATE_IMAGE_URLS").is_ok_and(|v| v == "1") { return Ok(()); }
    let host = url_host(url).context("image URL has no host")?;
    use std::net::ToSocketAddrs;
    let addrs: Vec<_> = (host.as_str(), 0).to_socket_addrs().with_context(|| format!("resolve {host}"))?.collect();
    anyhow::ensure!(!addrs.is_empty(), "{host} did not resolve");
    for a in addrs {
        // `::ffff:a.b.c.d` connects to the IPv4 host, so it is judged as that host.
        if !is_public_ip(a.ip().to_canonical()) { bail!("image URL {url} resolves to a private or loopback address"); }
    }
    Ok(())
}

fn url_host(url: &str) -> Option<String> {
    let after = url.split_once("://")?.1;
    let authority = after.split(['/', '?', '#']).next()?;
    let authority = authority.rsplit_once('@').map_or(authority, |x| x.1);
    if let Some(stripped) = authority.strip_prefix('[') { return stripped.split(']').next().map(Into::into); }
    Some(authority.rsplit_once(':').filter(|(_, p)| p.parse::<u16>().is_ok()).map_or(authority, |x| x.0).to_string())
}

fn is_public_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        // 100.64.0.0/10 is shared address space (carrier-grade NAT, Tailscale); `Ipv4Addr::is_shared` is unstable.
        // 0.0.0.0/8 is "this network" (a connection to it can reach the local host), 192.0.0.0/24 holds IETF protocol
        // assignments and 240.0.0.0/4 is reserved.
        // 198.18.0.0/15 stays allowed: fake-IP DNS proxies (Clash, Surge, sing-box in TUN mode) answer every name with one.
        std::net::IpAddr::V4(v4) => !(v4.is_loopback() || v4.is_private() || v4.is_link_local() || v4.is_broadcast() || v4.is_unspecified() || v4.is_multicast() || matches!(v4.octets(), [0, ..] | [100, 64..=127, ..] | [192, 0, 0, _] | [240..=255, ..])),
        std::net::IpAddr::V6(v6) => match v6.octets() {
            // NAT64 (64:ff9b::/96) and 6to4 (2002::/16) reach the IPv4 host they carry, so they are judged as that host.
            [0, 0x64, 0xff, 0x9b, 0, 0, 0, 0, 0, 0, 0, 0, a, b, c, d] | [0x20, 0x02, a, b, c, d, ..] => is_public_ip([a, b, c, d].into()),
            _ => !(v6.is_loopback() || v6.is_unspecified() || v6.is_multicast() || v6.is_unicast_link_local() || v6.is_unique_local()),
        },
    }
}

/// llama.cpp `calc_size_preserved_ratio`: round to `align`, keep `min_pixels <= w*h <= max_pixels`.
pub fn smart_resize(width: usize, height: usize, align: usize, min_pixels: usize, max_pixels: usize) -> (usize, usize) {
    if width == 0 || height == 0 { return (align.max(1), align.max(1)); }
    let align = align.max(1);
    let round_by = |x: f64| ((x / align as f64).round() as usize).max(1) * align;
    let ceil_by = |x: f64| ((x / align as f64).ceil() as usize).max(1) * align;
    let floor_by = |x: f64| ((x / align as f64).floor() as usize).max(1) * align;
    let mut h_bar = round_by(height as f64).max(align);
    let mut w_bar = round_by(width as f64).max(align);
    if h_bar.saturating_mul(w_bar) > max_pixels {
        let beta = ((height as f64 * width as f64) / max_pixels as f64).sqrt();
        h_bar = floor_by(height as f64 / beta).max(align);
        w_bar = floor_by(width as f64 / beta).max(align);
    } else if h_bar.saturating_mul(w_bar) < min_pixels {
        let beta = (min_pixels as f64 / (height as f64 * width as f64)).sqrt();
        h_bar = ceil_by(height as f64 * beta);
        w_bar = ceil_by(width as f64 * beta);
    }
    (w_bar, h_bar)
}

/// Muse Glimmer aspect-preserving patch grid: `mtmd_image.cpp::muse_glimmer_grid_size`.
/// Returns the resized pixel size `(width, height)`, both multiples of `patch_hw`.
pub fn muse_glimmer_target_size(img_w: usize, img_h: usize, patch_hw: usize, max_tokens: usize) -> (usize, usize) {
    let patch_hw = patch_hw.max(1);
    let mut i_nph = img_h as f64 / patch_hw as f64;
    let mut i_npw = img_w as f64 / patch_hw as f64;
    let ratio = if i_nph > 0.0 { i_npw / i_nph } else { 1.0 };
    if i_nph * i_npw > max_tokens as f64 {
        i_nph = (max_tokens as f64 / ratio).sqrt();
        i_npw = i_nph * ratio;
    }
    let hs = [i_nph.floor() as i64, i_nph.ceil() as i64];
    let ws = [i_npw.floor() as i64, i_npw.ceil() as i64];
    let target_ar = img_h as f64 / img_w as f64;
    let (mut best_nph, mut best_npw, mut best_d) = (-1i64, -1i64, 0.0f64);
    for &nph in &hs {
        for &npw in &ws {
            if nph < 1 || npw < 1 || nph * npw > max_tokens as i64 { continue; }
            let d = ((nph as f64) / (npw as f64) - target_ar).abs();
            let n_tokens = nph * npw;
            let best_n_tokens = best_nph * best_npw;
            if best_nph < 0 || d < best_d || (d == best_d && n_tokens > best_n_tokens) {
                best_nph = nph; best_npw = npw; best_d = d;
            }
        }
    }
    if best_nph < 0 {
        best_nph = (i_nph.round() as i64).max(1);
        best_npw = (i_npw.round() as i64).max(1);
    }
    (best_npw as usize * patch_hw, best_nph as usize * patch_hw)
}

/// Pillow-compatible separable Lanczos (support 3, 22-bit fixed point), matching `mtmd_image.cpp::resize_pillow`.
pub fn resize_lanczos(src: &Rgb, width: usize, height: usize) -> anyhow::Result<Rgb> {
    const PRECISION_BITS: i32 = 22;
    let (sw, sh) = (src.width() as usize, src.height() as usize);
    anyhow::ensure!(width > 0 && height > 0 && width <= 65536 && height <= 65536, "resize target {width}x{height} is out of range");
    if (sw, sh) == (width, height) { return Ok(src.clone()); }
    let lanczos = |x: f64| -> f64 {
        if (-3.0..3.0).contains(&x) {
            let sinc = |v: f64| if v == 0.0 { 1.0 } else { let p = v * std::f64::consts::PI; p.sin() / p };
            sinc(x) * sinc(x / 3.0)
        } else { 0.0 }
    };
    let precompute = |in_size: usize, out_size: usize| -> (Vec<i32>, Vec<i32>, usize) {
        let scale = in_size as f64 / out_size as f64;
        let filterscale = scale.max(1.0);
        let support = 3.0 * filterscale;
        let ksize = support.ceil() as usize * 2 + 1;
        let mut pre = vec![0.0f64; out_size * ksize];
        let mut bounds = vec![0i32; out_size * 2];
        let ss = 1.0 / filterscale;
        for xx in 0..out_size {
            let center = (xx as f64 + 0.5) * scale;
            let mut xmin = (center - support + 0.5) as i64;
            if xmin < 0 { xmin = 0; }
            let mut xmax = (center + support + 0.5) as i64;
            if xmax > in_size as i64 { xmax = in_size as i64; }
            let cnt = (xmax - xmin).max(0) as usize;
            let mut ww = 0.0;
            for x in 0..cnt {
                let w = lanczos((x as f64 + xmin as f64 - center + 0.5) * ss);
                pre[xx * ksize + x] = w;
                ww += w;
            }
            if ww != 0.0 {
                for x in 0..cnt { pre[xx * ksize + x] /= ww; }
            }
            bounds[xx * 2] = xmin as i32;
            bounds[xx * 2 + 1] = cnt as i32;
        }
        let fxp = (1u64 << PRECISION_BITS) as f64;
        let weights: Vec<i32> = pre.iter().map(|&w| {
            let rounded = w * fxp + if w < 0.0 { -0.5 } else { 0.5 };
            rounded.trunc() as i32
        }).collect();
        (bounds, weights, ksize)
    };
    let clip8 = |v: i32| -> u8 { v.clamp(0, 255) as u8 };
    let resample_h = |src: &[u8], in_nx: usize, in_ny: usize, out_nx: usize, ksize: usize, bounds: &[i32], weights: &[i32]| -> Vec<u8> {
        let mut out = vec![0u8; out_nx * in_ny * 3];
        for yy in 0..in_ny {
            let srow = &src[yy * in_nx * 3..(yy + 1) * in_nx * 3];
            let drow = &mut out[yy * out_nx * 3..(yy + 1) * out_nx * 3];
            for xx in 0..out_nx {
                let xmin = bounds[xx * 2] as usize;
                let xcnt = bounds[xx * 2 + 1] as usize;
                let k = &weights[xx * ksize..(xx + 1) * ksize];
                let (mut s0, mut s1, mut s2) = (1i32 << (PRECISION_BITS - 1), 1i32 << (PRECISION_BITS - 1), 1i32 << (PRECISION_BITS - 1));
                for x in 0..xcnt {
                    let p = &srow[(xmin + x) * 3..(xmin + x + 1) * 3];
                    let kw = k[x];
                    s0 += p[0] as i32 * kw;
                    s1 += p[1] as i32 * kw;
                    s2 += p[2] as i32 * kw;
                }
                drow[xx * 3] = clip8(s0 >> PRECISION_BITS);
                drow[xx * 3 + 1] = clip8(s1 >> PRECISION_BITS);
                drow[xx * 3 + 2] = clip8(s2 >> PRECISION_BITS);
            }
        }
        out
    };
    let resample_v = |src: &[u8], in_nx: usize, out_ny: usize, ksize: usize, bounds: &[i32], weights: &[i32]| -> Vec<u8> {
        let row_elems = in_nx * 3;
        let mut out = vec![0u8; row_elems * out_ny];
        let mut acc = vec![0i32; row_elems];
        for yy in 0..out_ny {
            let ymin = bounds[yy * 2] as usize;
            let ycnt = bounds[yy * 2 + 1] as usize;
            let k = &weights[yy * ksize..(yy + 1) * ksize];
            acc.fill(1i32 << (PRECISION_BITS - 1));
            for y in 0..ycnt {
                let srow = &src[(ymin + y) * row_elems..(ymin + y + 1) * row_elems];
                let w = k[y];
                for (a, &s) in acc.iter_mut().zip(srow) { *a += s as i32 * w; }
            }
            let drow = &mut out[yy * row_elems..(yy + 1) * row_elems];
            for (d, &a) in drow.iter_mut().zip(&acc) { *d = clip8(a >> PRECISION_BITS); }
        }
        out
    };
    let src_raw = src.as_raw();
    let bytes: Vec<u8>;
    if sw != width && sh != height {
        let (bh, wh, kh) = precompute(sw, width);
        let (bv, wv, kv) = precompute(sh, height);
        let tmp = resample_h(src_raw, sw, sh, width, kh, &bh, &wh);
        bytes = resample_v(&tmp, width, height, kv, &bv, &wv);
    } else if sw != width {
        let (bh, wh, kh) = precompute(sw, width);
        bytes = resample_h(src_raw, sw, sh, width, kh, &bh, &wh);
    } else if sh != height {
        let (bv, wv, kv) = precompute(sh, height);
        bytes = resample_v(src_raw, sw, height, kv, &bv, &wv);
    } else {
        bytes = src_raw.clone();
    }
    RgbImage::from_raw(width as u32, height as u32, bytes).context("lanczos resize: buffer size")
}

/// Bilinear resize with align-corners (`(src-1)/(dst-1)`), matching `mtmd_image.cpp::resize_bilinear`.
pub fn resize_bilinear(src: &Rgb, width: usize, height: usize) -> Rgb {
    let (sw, sh) = (src.width() as usize, src.height() as usize);
    if (sw, sh) == (width, height) { return src.clone(); }
    let mut dst = RgbImage::new(width as u32, height as u32);
    if width == 0 || height == 0 { return dst; }
    let x_ratio = if width > 1 { (sw - 1) as f32 / (width - 1) as f32 } else { 0.0 };
    let y_ratio = if height > 1 { (sh - 1) as f32 / (height - 1) as f32 } else { 0.0 };
    let s = src.as_raw();
    let d = dst.as_mut();
    for y in 0..height {
        let py = y as f32 * y_ratio;
        let y0 = (py as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let yf = py - y0 as f32;
        for x in 0..width {
            let px = x as f32 * x_ratio;
            let x0 = (px as usize).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let xf = px - x0 as f32;
            for c in 0..3 {
                let i00 = (y0 * sw + x0) * 3 + c;
                let i10 = (y0 * sw + x1) * 3 + c;
                let i01 = (y1 * sw + x0) * 3 + c;
                let i11 = (y1 * sw + x1) * 3 + c;
                let top = s[i00] as f32 * (1.0 - xf) + s[i10] as f32 * xf;
                let bot = s[i01] as f32 * (1.0 - xf) + s[i11] as f32 * xf;
                let v = top * (1.0 - yf) + bot * yf;
                d[(y * width + x) * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    dst
}

/// Bilinear + antialias resize of a `[n_embd][w][h]` (feature-fastest) f32 plane, matching `ggml_interpolate`
/// with `GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ANTIALIAS`.
pub fn resize_bilinear_antialias_f32(src: &[f32], n_embd: usize, sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; n_embd * dw * dh];
    if sw == dw && sh == dh { dst.copy_from_slice(src); return dst; }
    let sf0 = dw as f32 / sw as f32;
    let sf1 = dh as f32 / sh as f32;
    let pixel_offset = 0.5f32;
    let support0 = 1.0f32.max(1.0 / sf0);
    let invscale0 = 1.0 / support0;
    let support1 = 1.0f32.max(1.0 / sf1);
    let invscale1 = 1.0 / support1;
    let tri = |x: f32| (1.0 - x.abs()).max(0.0);
    for y in 0..dh {
        let yf = (y as f32 + pixel_offset) / sf1;
        let y_min = ((yf - support1 + pixel_offset) as i64).max(0) as usize;
        let y_max = ((yf + support1 + pixel_offset) as i64).min(sh as i64) as usize;
        for x in 0..dw {
            let xf = (x as f32 + pixel_offset) / sf0;
            let x_min = ((xf - support0 + pixel_offset) as i64).max(0) as usize;
            let x_max = ((xf + support0 + pixel_offset) as i64).min(sw as i64) as usize;
            let mut wsum = 0.0f32;
            let mut pixels: Vec<(usize, f32)> = Vec::new();
            for sy in y_min..y_max {
                let wy = tri((sy as f32 - yf + pixel_offset) * invscale1);
                for sx in x_min..x_max {
                    let wx = tri((sx as f32 - xf + pixel_offset) * invscale0);
                    let w = wx * wy;
                    if w > 0.0 { pixels.push((sx + sw * sy, w)); wsum += w; }
                }
            }
            let dst_off = x + dw * y;
            if wsum <= 0.0 { continue; }
            for c in 0..n_embd {
                let mut val = 0.0f32;
                for &(idx, w) in &pixels { val += src[c + n_embd * idx] * w; }
                dst[c + n_embd * dst_off] = val / wsum;
            }
        }
    }
    dst
}

/// Bilinear resize (no antialias, no align-corners) of a `[n_embd][w][h]` (feature-fastest) f32 plane,
/// matching `ggml_interpolate` with `GGML_SCALE_MODE_BILINEAR`.
pub fn resize_bilinear_f32(src: &[f32], n_embd: usize, sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; n_embd * dw * dh];
    if sw == dw && sh == dh { dst.copy_from_slice(src); return dst; }
    let sf0 = dw as f32 / sw as f32;
    let sf1 = dh as f32 / sh as f32;
    let pixel_offset = 0.5f32;
    for y in 0..dh {
        let yf = (y as f32 + pixel_offset) / sf1 - pixel_offset;
        let y0_i = yf.floor() as i64;
        let y1_i = y0_i + 1;
        let y0 = y0_i.clamp(0, sh as i64 - 1) as usize;
        let y1 = y1_i.clamp(0, sh as i64 - 1) as usize;
        let dy = (yf - y0_i as f32).clamp(0.0, 1.0);
        for x in 0..dw {
            let xf = (x as f32 + pixel_offset) / sf0 - pixel_offset;
            let x0_i = xf.floor() as i64;
            let x1_i = x0_i + 1;
            let x0 = x0_i.clamp(0, sw as i64 - 1) as usize;
            let x1 = x1_i.clamp(0, sw as i64 - 1) as usize;
            let dx = (xf - x0_i as f32).clamp(0.0, 1.0);
            let i00 = (x0 + sw * y0) * n_embd;
            let i10 = (x1 + sw * y0) * n_embd;
            let i01 = (x0 + sw * y1) * n_embd;
            let i11 = (x1 + sw * y1) * n_embd;
            let w00 = (1.0 - dx) * (1.0 - dy);
            let w10 = dx * (1.0 - dy);
            let w01 = (1.0 - dx) * dy;
            let w11 = dx * dy;
            let dst_off = (x + dw * y) * n_embd;
            for c in 0..n_embd {
                dst[dst_off + c] = src[i00 + c] * w00 + src[i10 + c] * w10 + src[i01 + c] * w01 + src[i11 + c] * w11;
            }
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same picture stored in each of the eight EXIF orientations gives the same pixels.
    #[test]
    fn exif_orientation_is_applied() {
        use image::ImageEncoder;
        let (w, h) = (5, 3);
        let want = Rgb::from_fn(w, h, |x, y| image::Rgb([40 * x as u8, 80 * y as u8, 7]));
        for k in 1..=8u8 {
            // Where the picture's pixel (x, y) is stored.
            let at = |x, y| match k { 1 => (x, y), 2 => (w - 1 - x, y), 3 => (w - 1 - x, h - 1 - y), 4 => (x, h - 1 - y), 5 => (y, x), 6 => (y, w - 1 - x), 7 => (h - 1 - y, w - 1 - x), _ => (h - 1 - y, x) };
            let mut stored = if k < 5 { Rgb::new(w, h) } else { Rgb::new(h, w) };
            for (x, y, p) in want.enumerate_pixels() { let (sx, sy) = at(x, y); stored.put_pixel(sx, sy, *p); }
            // A TIFF header and one entry: tag 0x112, one u16.
            let exif = [b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".as_slice(), &[k, 0, 0, 0, 0, 0, 0, 0]].concat();
            let (mut png, mut jpeg) = (vec![], vec![]);
            let mut e = image::codecs::png::PngEncoder::new(&mut png);
            e.set_exif_metadata(exif.clone()).unwrap();
            e.write_image(&stored, stored.width(), stored.height(), image::ExtendedColorType::Rgb8).unwrap();
            assert_eq!(decode_on_white(&png).unwrap(), want, "PNG, orientation {k}");
            let mut e = image::codecs::jpeg::JpegEncoder::new(&mut jpeg);
            e.set_exif_metadata(exif).unwrap();
            e.write_image(&stored, stored.width(), stored.height(), image::ExtendedColorType::Rgb8).unwrap();
            assert_eq!(decode_on_white(&jpeg).unwrap().dimensions(), (w, h), "JPEG, orientation {k}");
            // The other models get the pixels as they are stored.
            assert_eq!(decode_bytes(&png).unwrap(), stored);
        }
    }

    #[test]
    fn smart_resize_matches_llama() {
        // 1000x500, align 32, 8..4096 tokens * 1024 pixels.
        let (w, h) = smart_resize(1000, 500, 32, 8 * 1024, 4096 * 1024);
        assert_eq!((w, h), (992, 512));
        let (w, h) = smart_resize(10, 10, 32, 8 * 1024, 4096 * 1024);
        assert!(w >= 32 && h >= 32);
        assert!(w * h >= 8 * 1024);
    }

    #[test]
    fn bilinear_identity() {
        let mut img = RgbImage::new(2, 2);
        img.put_pixel(0, 0, image::Rgb([1, 2, 3]));
        img.put_pixel(1, 0, image::Rgb([4, 5, 6]));
        img.put_pixel(0, 1, image::Rgb([7, 8, 9]));
        img.put_pixel(1, 1, image::Rgb([10, 11, 12]));
        let same = resize_bilinear(&img, 2, 2);
        assert_eq!(same.as_raw(), img.as_raw());
    }

    #[test]
    fn guard_refuses_non_public_hosts() {
        // IP literals resolve without DNS, so no network is used.
        let allowed: Vec<_> = ["http://127.0.0.1/a.png", "http://[::1]/a.png", "http://[::ffff:127.0.0.1]/a.png", "http://[::ffff:169.254.169.254]/latest/", "http://100.100.100.100/a.png",
            "http://240.0.0.1/a.png", "http://192.0.0.1/a.png", "http://[64:ff9b::a9fe:a9fe]/", "http://[64:ff9b::7f00:1]/a.png", "http://[2002:7f00:1::]/a.png", "http://0.1.2.3/a.png"]
            .into_iter().filter(|u| check_public_url(u).is_ok()).collect();
        assert!(allowed.is_empty(), "allowed {allowed:?}");
        // 198.18.0.1 on purpose: fake-IP DNS proxies answer every name with an address in 198.18.0.0/15.
        for u in ["http://8.8.8.8/a.png", "http://[64:ff9b::808:808]/a.png", "http://198.18.0.1/a.png"] { check_public_url(u).unwrap(); }
    }

    #[test]
    fn agent_checks_the_address_when_it_connects() {
        // No `check_public_url` here: the agent's own lookup refuses 127.0.0.1, as it does for every connection and redirect hop.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let e = agent_with(None).get(format!("http://{}/a.png", listener.local_addr().unwrap())).call().expect_err("the agent fetched from 127.0.0.1");
        assert!(e.to_string().contains("private or loopback"), "{e}");
        assert_eq!(listener.accept().expect_err("the agent connected").kind(), std::io::ErrorKind::WouldBlock);
    }

    #[test]
    fn a_proxy_is_used_and_its_redirect_is_not_followed() {
        use std::io::{BufRead, Write};
        let proxy = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let second = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        second.set_nonblocking(true).unwrap();
        let (addr, target) = (proxy.local_addr().unwrap(), second.local_addr().unwrap());
        // A fake CONNECT proxy that answers the tunneled request itself, so nothing leaves the machine.
        let proxied = std::thread::spawn(move || {
            let (s, _) = proxy.accept().unwrap();
            let (mut lines, mut w) = (std::io::BufReader::new(&s).lines(), &s);
            let connect = lines.next().unwrap().unwrap();
            // Read each whole head: closing with unread bytes sends a reset that could hide the reply.
            for l in lines.by_ref() { if l.unwrap().is_empty() { break; } }
            write!(w, "HTTP/1.1 200 Connection established\r\n\r\n").unwrap();
            for l in lines.by_ref() { if l.unwrap().is_empty() { break; } }
            write!(w, "HTTP/1.1 302 Found\r\nLocation: http://{target}/x.png\r\nContent-Length: 0\r\n\r\n").unwrap();
            connect
        });
        let r = agent_with(Some(ureq::Proxy::new(&format!("http://{addr}")).unwrap())).get("http://8.8.8.8/a.png").call().unwrap();
        // The proxy's own loopback address was let through, and it was asked for 8.8.8.8, which it never contacts.
        assert_eq!(proxied.join().unwrap(), "CONNECT 8.8.8.8:80 HTTP/1.1");
        assert_eq!(r.status(), 302);
        assert_eq!(second.accept().expect_err("the redirect was followed").kind(), std::io::ErrorKind::WouldBlock);
    }

    #[test]
    fn dimensions_stop_before_the_pixel_payload() {
        let img = DynamicImage::ImageRgb8(RgbImage::new(37, 19));
        for format in [image::ImageFormat::Png, image::ImageFormat::Jpeg, image::ImageFormat::WebP] {
            let mut encoded = std::io::Cursor::new(Vec::new());
            img.write_to(&mut encoded, format).unwrap();
            let mut bytes = encoded.into_inner();
            bytes.resize(bytes.len() + 65536, 0);
            let mut reader = std::io::Cursor::new(bytes);
            assert_eq!(stream_dimensions(&mut reader).unwrap(), (37, 19));
            assert!(reader.position() <= 8192, "consumed the trailing body for {format:?}");
        }
    }

    #[test]
    fn tiff_data_url_dimensions_match_the_decoded_image() {
        let img = DynamicImage::ImageRgb8(RgbImage::new(37, 19));
        let mut data = std::io::Cursor::new(Vec::new());
        img.write_to(&mut data, image::ImageFormat::Tiff).unwrap();
        let url = format!("data:image/tiff;base64,{}", base64::engine::general_purpose::STANDARD.encode(data.get_ref()));
        assert_eq!(image_dimensions(&url).unwrap(), (37, 19));
        assert_eq!(decode_bytes(data.get_ref()).unwrap().dimensions(), (37, 19));
    }

    #[test]
    fn image_dimensions_reads_data_url_header() {
        let img = RgbImage::new(37, 19);
        let mut png = Vec::new();
        DynamicImage::ImageRgb8(img).write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
        png.resize(64 * 1024, 0);
        // An invalid suffix catches eager decoding of the complete base64 payload.
        let url = format!("data:image/png;base64,{}!", base64::engine::general_purpose::STANDARD.encode(&png));
        assert_eq!(image_dimensions(&url).unwrap(), (37, 19));
    }
}
