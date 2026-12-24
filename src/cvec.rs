//! Runtime control vector (`cvec`) support for steering the residual stream.
//!
//! Loads `general.architecture == "controlvector"` GGUF files (`direction.<layer>`)
//! and applies either projection (`h <- h - s_l (h . v_l) v_l`) or addition (`h <- h + d_l`)
//! per layer, toggled at runtime via a device flag without reloading weights or re-capturing graphs.

use crate::backend::{Backend, Buf};
use crate::gguf::{Gguf, Value};
use anyhow::{Context, bail, ensure};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// How a control vector modifies each layer's residual stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CvecMode {
    /// `h <- h - s_l (h . v_l) v_l` where `v_l` is unit norm and `s_l = ||d_l||`.
    Project = 0,
    /// `h <- h + d_l` (llama.cpp stock additive mode).
    Add = 1,
}

/// Which layers' directions from the GGUF are used.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CvecDir {
    /// Use each layer's own `direction.<l>` tensor.
    PerLayer,
    /// Use `direction.<L>` across all steered layers (both `add` and `project` modes).
    Single(usize),
}

/// Parsed CLI specification for loading one or more control vector GGUFs.
#[derive(Clone, Debug)]
pub struct CvecSpec {
    pub files: Vec<(String, f32)>,
    pub first: Option<usize>,
    pub last: Option<usize>,
    pub mode: CvecMode,
    pub dir: CvecDir,
    pub default_on: bool,
}

impl CvecSpec {
    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }
}

/// Parse `--cvec-mode` (`project` or `add`).
pub fn parse_cvec_mode(s: &str) -> Result<CvecMode, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "project" => Ok(CvecMode::Project),
        "add" => Ok(CvecMode::Add),
        _ => Err(format!("invalid --cvec-mode '{s}' (expected 'add' or 'project')")),
    }
}

/// Parse `--cvec-dir` (`per-layer` or `single:<L>`).
pub fn parse_cvec_dir(s: &str) -> Result<CvecDir, String> {
    let t = s.trim();
    if t.eq_ignore_ascii_case("per-layer") {
        return Ok(CvecDir::PerLayer);
    }
    if let Some(prefix) = t.get(..7) && prefix.eq_ignore_ascii_case("single:") {
        let rest = &t[7..];
        let l = rest
            .parse::<usize>()
            .map_err(|_| format!("invalid --cvec-dir '{s}' (expected 'per-layer' or 'single:<layer>')"))?;
        return Ok(CvecDir::Single(l));
    }
    Err(format!("invalid --cvec-dir '{s}' (expected 'per-layer' or 'single:<layer>')"))
}

/// Parse a single `FILE:SCALE` item, splitting on the last `:` so Windows drive letters work.
pub fn parse_scaled_item(item: &str) -> anyhow::Result<(String, f32)> {
    let idx = item
        .rfind(':')
        .with_context(|| format!("--control-vector-scaled: expected FILE:SCALE, got '{item}'"))?;
    let path = &item[..idx];
    let scale_str = &item[idx + 1..];
    ensure!(!path.is_empty(), "--control-vector-scaled: empty file path in '{item}'");
    let scale: f32 = scale_str
        .parse()
        .with_context(|| format!("--control-vector-scaled: invalid scale '{scale_str}' in '{item}'"))?;
    ensure!(scale.is_finite(), "--control-vector-scaled: non-finite scale in '{item}'");
    Ok((path.to_string(), scale))
}

/// Host-side control vector tables ready to upload to each GPU part.
#[derive(Clone, Debug)]
pub struct CvecHost {
    /// `[n_layer * n_embd]`: unit `v_l` for `Project`, raw `d_l` for `Add`; zeros where unsteered.
    pub dir: Vec<f32>,
    /// `[n_layer]`: `||d_l||_2` for `Project`, `1.0` for `Add`, `0.0` where unsteered.
    pub s: Vec<f32>,
    /// `[n_layer]`: whether layer `l` is steered.
    pub steered: Vec<bool>,
    pub mode: CvecMode,
    pub first: usize,
    pub last: usize,
    pub n_embd: usize,
    pub default_on: bool,
    pub digest: u64,
    pub summary: String,
}

fn decode_direction_tensor(g: &Gguf, t: &crate::gguf::TensorInfo, n_embd: usize) -> anyhow::Result<Vec<f32>> {
    let elems: u64 = t.dims.iter().product();
    ensure!(elems == n_embd as u64, "{}: expected {n_embd} elements, got {elems}", t.name);
    let mut out = Vec::with_capacity(n_embd);
    match t.ty {
        0 => {
            let bytes = g.raw_bytes(t, n_embd * 4)?;
            for c in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        1 => {
            let bytes = g.raw_bytes(t, n_embd * 2)?;
            for c in bytes.chunks_exact(2) {
                out.push(half::f16::from_le_bytes([c[0], c[1]]).to_f32());
            }
        }
        30 => {
            let bytes = g.raw_bytes(t, n_embd * 2)?;
            for c in bytes.chunks_exact(2) {
                out.push(half::bf16::from_le_bytes([c[0], c[1]]).to_f32());
            }
        }
        other => bail!("{}: unsupported control vector tensor type {other} (expected F32, F16, or BF16)", t.name),
    }
    ensure!(out.iter().all(|v| v.is_finite()), "{}: direction tensor contains non-finite values", t.name);
    Ok(out)
}

impl CvecHost {
    /// Load and combine control vector GGUF files into per-layer device tables.
    pub fn load(spec: &CvecSpec, n_layer: usize, n_embd: usize, model_arch: &str) -> anyhow::Result<Self> {
        ensure!(!spec.files.is_empty(), "no control vector files specified");
        ensure!(n_layer > 0 && n_embd > 0, "invalid model dimensions ({n_layer}x{n_embd})");
        if spec.mode == CvecMode::Project && spec.files.len() == 1 && spec.files[0].1 < 0.0 {
            bail!(
                "--cvec-mode project: negative scale ({}) has no sign effect for a single vector (projection uses ||d|| and v*v^T); use a positive scale or --cvec-mode add",
                spec.files[0].1
            );
        }

        let mut data = vec![0.0f32; n_layer * n_embd];
        let mut have = vec![false; n_layer];

        for (path, scale) in &spec.files {
            let f = Gguf::head(Path::new(path))?;
            let arch = f.meta.get("general.architecture").and_then(Value::as_str);
            ensure!(
                arch == Some("controlvector"),
                "{path}: not a control vector GGUF (general.architecture is {:?}, expected \"controlvector\")",
                arch
            );
            if let Some(hint) = f.meta.get("controlvector.model_hint").and_then(Value::as_str)
                && hint != model_arch
            {
                crate::say!("warning: control vector {path} has model_hint '{hint}', loaded model is '{model_arch}'");
            }
            let mut found = 0usize;
            for t in f.tensors.values() {
                let Some(rest) = t.name.strip_prefix("direction.") else { continue };
                let Ok(l) = rest.parse::<usize>() else { continue };
                if l == 0 || l >= n_layer {
                    continue;
                }
                let vals = decode_direction_tensor(&f, t, n_embd)
                    .with_context(|| format!("{path}: reading {}", t.name))?;
                let dst = &mut data[l * n_embd..(l + 1) * n_embd];
                for (d, v) in dst.iter_mut().zip(vals) {
                    *d += scale * v;
                }
                have[l] = true;
                found += 1;
            }
            ensure!(found > 0, "{path}: no usable direction.<layer> tensors in layers 1..{}", n_layer - 1);
        }

        ensure!(n_layer > 1, "model has only {n_layer} layer(s); control vectors require at least 2 layers");
        let first = match spec.first {
            Some(x) => {
                ensure!(x >= 1 && x < n_layer, "--control-vector-layer-range: first ({x}) must be in 1..={}", n_layer - 1);
                x
            }
            None => 1,
        };
        let last = match spec.last {
            Some(x) => {
                ensure!(x >= 1 && x < n_layer, "--control-vector-layer-range: last ({x}) must be in 1..={}", n_layer - 1);
                x
            }
            None => n_layer - 1,
        };
        ensure!(first <= last, "--control-vector-layer-range: first ({first}) > last ({last})");

        let single = match &spec.dir {
            CvecDir::Single(l) => {
                ensure!(*l > 0 && *l < n_layer && have[*l], "--cvec-dir single:{l}: the vector has no direction for layer {l}");
                Some(*l)
            }
            CvecDir::PerLayer => None,
        };

        let mut dir = vec![0.0f32; n_layer * n_embd];
        let mut s = vec![0.0f32; n_layer];
        let mut steered = vec![false; n_layer];
        let mut steered_count = 0usize;

        for l in first..=last {
            let src = single.unwrap_or(l);
            if !have[src] {
                continue;
            }
            let src_slice = &data[src * n_embd..(src + 1) * n_embd];
            let dst_slice = &mut dir[l * n_embd..(l + 1) * n_embd];
            match spec.mode {
                CvecMode::Project => {
                    let nrm = src_slice.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
                    let s_f32 = nrm as f32;
                    ensure!(nrm.is_finite() && s_f32.is_finite(), "control vector layer {l} overflowed to non-finite norm");
                    if nrm <= 0.0 {
                        continue;
                    }
                    s[l] = s_f32;
                    let inv = 1.0 / nrm;
                    for (d, &v) in dst_slice.iter_mut().zip(src_slice) {
                        *d = ((v as f64) * inv) as f32;
                    }
                }
                CvecMode::Add => {
                    ensure!(src_slice.iter().all(|v| v.is_finite()), "control vector layer {l} has non-finite values");
                    if src_slice.iter().all(|&v| v == 0.0) {
                        continue;
                    }
                    s[l] = 1.0;
                    dst_slice.copy_from_slice(src_slice);
                }
            }
            steered[l] = true;
            steered_count += 1;
        }
        ensure!(steered_count > 0, "control vector has no non-zero direction in layers {first}..={last}");

        let mut h = DefaultHasher::new();
        (spec.mode as i32).hash(&mut h);
        first.hash(&mut h);
        last.hash(&mut h);
        for &v in &dir {
            v.to_bits().hash(&mut h);
        }
        for &v in &s {
            v.to_bits().hash(&mut h);
        }
        let digest = h.finish().max(1);

        let mode_name = match spec.mode {
            CvecMode::Project => "project",
            CvecMode::Add => "add",
        };
        let dir_note = match single {
            Some(l) => format!(":single:{l}"),
            None => String::new(),
        };
        let summary = format!("{mode_name}:{first}-{last}{dir_note} ({steered_count} steered)");

        Ok(CvecHost {
            dir,
            s,
            steered,
            mode: spec.mode,
            first,
            last,
            n_embd,
            default_on: spec.default_on,
            digest,
            summary,
        })
    }

    pub fn info_json(&self, enabled: bool) -> serde_json::Value {
        serde_json::json!({
            "loaded": true,
            "enabled": enabled,
            "mode": match self.mode { CvecMode::Project => "project", CvecMode::Add => "add" },
            "layers": [self.first, self.last],
            "steered": self.steered.iter().filter(|&&b| b).count(),
            "summary": self.summary,
        })
    }
}

struct ActiveOwn {
    spec: CvecSpec,
    host: Option<CvecHost>,
}

static ACTIVE_OWN: Mutex<Option<ActiveOwn>> = Mutex::new(None);
static ACTIVE_OWN_ON: AtomicBool = AtomicBool::new(false);

/// Guard that clears the scoped `OWN_ARCHS` control vector spec when dropped.
pub struct ActiveGuard;

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        if let Ok(mut g) = ACTIVE_OWN.lock() {
            *g = None;
        }
        ACTIVE_OWN_ON.store(false, Ordering::Relaxed);
    }
}

/// Install a control vector spec for the next `OWN_ARCHS` model loaded in this scope.
pub fn install_spec(spec: CvecSpec) -> ActiveGuard {
    ACTIVE_OWN_ON.store(spec.default_on, Ordering::Relaxed);
    *ACTIVE_OWN.lock().unwrap() = Some(ActiveOwn { spec, host: None });
    ActiveGuard
}

/// Load the scoped `OWN_ARCHS` control vector if one was installed via `install_spec`.
pub fn load_for_own(n_layer: usize, n_embd: usize, arch: &str) -> anyhow::Result<Option<CvecHost>> {
    let spec = {
        let g = ACTIVE_OWN.lock().unwrap();
        let Some(active) = g.as_ref() else { return Ok(None) };
        active.spec.clone()
    };
    let host = CvecHost::load(&spec, n_layer, n_embd, arch)?;
    crate::say!("control vector: {} ({})", host.summary, if host.default_on { "on" } else { "off" });
    ACTIVE_OWN_ON.store(host.default_on, Ordering::Relaxed);
    if let Some(active) = ACTIVE_OWN.lock().unwrap().as_mut() {
        active.host = Some(host.clone());
    }
    Ok(Some(host))
}

/// Metadata JSON for the currently loaded `OWN_ARCHS` control vector, if any.
pub fn active_info() -> Option<serde_json::Value> {
    let g = ACTIVE_OWN.lock().unwrap();
    g.as_ref()?.host.as_ref().map(|h| h.info_json(ACTIVE_OWN_ON.load(Ordering::Relaxed)))
}

/// Current default enabled flag for the active `OWN_ARCHS` control vector.
pub fn active_enabled() -> bool {
    ACTIVE_OWN_ON.load(Ordering::Relaxed)
}

/// Set the default enabled flag for the active `OWN_ARCHS` control vector.
pub fn set_active_enabled(on: bool) {
    ACTIVE_OWN_ON.store(on, Ordering::Relaxed);
}

/// Per-device GPU buffers and runtime toggle state for a loaded control vector.
pub struct GpuCvec {
    pub dir: Buf,
    pub s: Buf,
    pub on: Buf,
    /// Per-row `on[t]` flags used by `--parallel` batched forwards (`step_rows` / `batch_rows`).
    pub on_rows: Option<Buf>,
    pub on_rows_cap: usize,
    pub steered: Vec<bool>,
    pub mode: i32,
    pub first: usize,
    pub last: usize,
    pub digest: u64,
    pub summary: String,
    pub enabled: bool,
}

impl GpuCvec {
    /// Allocate and upload control vector tables onto `gpu`.
    /// `rows_cap`: capacity of the per-row `on[t]` buffer (0 to allocate lazily on first batched call).
    pub fn upload(gpu: &dyn Backend, host: &CvecHost) -> anyhow::Result<Self> {
        Self::upload_with_rows(gpu, host, 0)
    }

    pub fn upload_with_rows(gpu: &dyn Backend, host: &CvecHost, rows_cap: usize) -> anyhow::Result<Self> {
        let dir = gpu.alloc(std::mem::size_of_val(host.dir.as_slice()))?;
        let s = gpu.alloc(std::mem::size_of_val(host.s.as_slice()))?;
        let on = gpu.alloc(std::mem::size_of::<i32>())?;
        gpu.put(&host.dir, &dir, 0)?;
        gpu.put(&host.s, &s, 0)?;
        gpu.put(&[i32::from(host.default_on)], &on, 0)?;
        let on_rows = if rows_cap > 0 {
            let b = gpu.alloc(rows_cap * std::mem::size_of::<i32>())?;
            gpu.put(&vec![i32::from(host.default_on); rows_cap], &b, 0)?;
            Some(b)
        } else {
            None
        };
        Ok(GpuCvec {
            dir,
            s,
            on,
            on_rows,
            on_rows_cap: rows_cap,
            steered: host.steered.clone(),
            mode: host.mode as i32,
            first: host.first,
            last: host.last,
            digest: host.digest,
            summary: host.summary.clone(),
            enabled: host.default_on,
        })
    }

    /// Whether layer `il` has an active non-zero direction in the loaded range.
    pub fn covers(&self, il: usize) -> bool {
        il >= self.first && il <= self.last && self.steered.get(il).copied().unwrap_or(false)
    }

    /// Update the device `on` flag only when the state actually changes.
    pub fn set_enabled(&mut self, gpu: &dyn Backend, on: bool) -> anyhow::Result<()> {
        if self.enabled != on {
            gpu.put(&[i32::from(on)], &self.on, 0)?;
            self.enabled = on;
        }
        Ok(())
    }

    /// Upload per-row `on[t]` flags (`0` or `1`) for batched multi-slot forwards.
    /// Returns `Ok(true)` if `on_rows` was allocated or reallocated (callers must clear cached graphs).
    pub fn set_row_flags(&mut self, gpu: &dyn Backend, flags: &[i32]) -> anyhow::Result<bool> {
        if flags.is_empty() {
            return Ok(false);
        }
        let mut reallocated = false;
        if self.on_rows.is_none() || self.on_rows_cap < flags.len() {
            let cap = flags.len().max(self.on_rows_cap.max(16));
            self.on_rows = Some(gpu.alloc(cap * std::mem::size_of::<i32>())?);
            self.on_rows_cap = cap;
            reallocated = true;
        }
        gpu.put(flags, self.on_rows.as_ref().unwrap(), 0)?;
        Ok(reallocated)
    }

    /// Returns `(on_ptr, on_stride)` for launching `cvec_apply`.
    pub fn active_on(&self, use_rows: bool) -> (u64, i32) {
        if use_rows && let Some(b) = &self.on_rows {
            (b.addr(), 1)
        } else {
            (self.on.addr(), 0)
        }
    }
}

/// CPU reference implementation matching the `cvec_apply` CUDA kernel.
pub fn apply_cpu(x: &mut [f32], host: &CvecHost, layer: usize, hc: usize, nt: usize, on: bool) {
    if !on || layer < host.first || layer > host.last || !host.steered.get(layer).copied().unwrap_or(false) {
        return;
    }
    let s = host.s[layer];
    if s == 0.0 {
        return;
    }
    let n = host.n_embd;
    let v = &host.dir[layer * n..(layer + 1) * n];
    for t in 0..nt {
        for c in 0..hc {
            let off = (t * hc + c) * n;
            let r = &mut x[off..off + n];
            match host.mode {
                CvecMode::Project => {
                    let dot: f32 = r.iter().zip(v).map(|(&a, &b)| a * b).sum();
                    let proj = dot * s;
                    for (ri, &vi) in r.iter_mut().zip(v) {
                        *ri -= proj * vi;
                    }
                }
                CvecMode::Add => {
                    for (ri, &vi) in r.iter_mut().zip(v) {
                        *ri += vi;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    struct TempFile(std::path::PathBuf);
    impl TempFile {
        fn new(tag: &str, ext: &str) -> Self {
            static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Self(std::env::temp_dir().join(format!("rusting_strata_{tag}_{}_{n}.{ext}", std::process::id())))
        }
    }
    impl Drop for TempFile {
        fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
    }

    fn write_cvec_gguf_typed(tag: &str, hint: Option<&str>, tensors: &[(usize, u32, &[f32])]) -> TempFile {
        let f = TempFile::new(&format!("cvec_{tag}"), "gguf");
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        let nkv = if hint.is_some() { 2u64 } else { 1u64 };
        out.extend_from_slice(&nkv.to_le_bytes());

        let push_kv = |buf: &mut Vec<u8>, k: &str, v: &str| {
            buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
            buf.extend_from_slice(k.as_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes());
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            buf.extend_from_slice(v.as_bytes());
        };
        push_kv(&mut out, "general.architecture", "controlvector");
        if let Some(h) = hint {
            push_kv(&mut out, "controlvector.model_hint", h);
        }

        let mut offset = 0u64;
        for (layer, ty, vals) in tensors {
            let name = format!("direction.{layer}");
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            let elem_bytes = match *ty { 0 => 4, 1 | 30 => 2, _ => panic!("unsupported test ty {ty}") };
            offset += (vals.len() * elem_bytes) as u64;
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for (_, ty, vals) in tensors {
            match *ty {
                0 => {
                    for &v in *vals {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                1 => {
                    for &v in *vals {
                        out.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
                    }
                }
                30 => {
                    for &v in *vals {
                        out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
                    }
                }
                _ => unreachable!(),
            }
        }
        std::fs::File::create(&f.0).unwrap().write_all(&out).unwrap();
        f
    }

    fn write_cvec_gguf(tag: &str, hint: Option<&str>, tensors: &[(usize, &[f32])]) -> TempFile {
        let typed: Vec<(usize, u32, &[f32])> = tensors.iter().map(|&(l, v)| (l, 0u32, v)).collect();
        write_cvec_gguf_typed(tag, hint, &typed)
    }

    #[test]
    fn parse_scaled_windows_paths() {
        assert_eq!(parse_scaled_item(r"G:\models\vec.gguf:1.5").unwrap(), (r"G:\models\vec.gguf".to_string(), 1.5));
        assert_eq!(parse_scaled_item("/tmp/vec.gguf:-0.25").unwrap(), ("/tmp/vec.gguf".to_string(), -0.25));
        assert!(parse_scaled_item(r"G:\models\vec.gguf").is_err());
        assert!(parse_scaled_item(":1.0").is_err());
    }

    #[test]
    fn load_and_apply_project_and_add() {
        let d1 = [3.0f32, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let d2 = [0.0f32, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let gguf = write_cvec_gguf("proj", Some("qwen4exp"), &[(1, &d1), (2, &d2)]);
        let path = gguf.0.display().to_string();

        // Project mode: d1 has norm 5, normalized direction is [0.6, 0.8, 0...], scale = 1.0 -> s[1] = 5.0.
        // Note: project mode subtracts s_l * (x . v_l) * v_l; when ||d|| == 1.0 it zeroes the component along v_l.
        let unit = [0.6f32, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let unit_gguf = write_cvec_gguf("unit", Some("qwen4exp"), &[(1, &unit), (2, &d2)]);
        let host_proj = CvecHost::load(
            &CvecSpec {
                files: vec![(unit_gguf.0.display().to_string(), 1.0)],
                first: Some(1),
                last: Some(2),
                mode: CvecMode::Project,
                dir: CvecDir::PerLayer,
                default_on: true,
            },
            4,
            8,
            "qwen4exp",
        )
        .unwrap();
        assert!(!host_proj.steered[0]);
        assert!(host_proj.steered[1]);
        assert!(host_proj.steered[2]);
        assert!(!host_proj.steered[3]);
        assert!((host_proj.s[1] - 1.0).abs() < 1e-6);

        let mut x = vec![3.0f32, 4.0, 7.0, -2.0, 0.0, 0.0, 0.0, 0.0];
        let mut x_off = x.clone();
        apply_cpu(&mut x_off, &host_proj, 1, 1, 1, false);
        assert_eq!(x_off, x);

        apply_cpu(&mut x, &host_proj, 1, 1, 1, true);
        let dot_after: f32 = x[0] * 0.6 + x[1] * 0.8;
        assert!(dot_after.abs() < 1e-5, "component along v1 should be projected out, got {dot_after}");
        assert!((x[2] - 7.0).abs() < 1e-6 && (x[3] + 2.0).abs() < 1e-6);

        // Single(2) + range filtering + Add mode checks.
        let host_single = CvecHost::load(
            &CvecSpec {
                files: vec![(path.clone(), 0.5)],
                first: Some(1),
                last: Some(3),
                mode: CvecMode::Project,
                dir: CvecDir::Single(2),
                default_on: true,
            },
            4,
            8,
            "qwen4exp",
        )
        .unwrap();
        assert_eq!(host_single.s[1], 1.0); // 0.5 * ||d2|| = 0.5 * 2.0
        assert_eq!(host_single.dir[1 * 8 + 2], 1.0);

        let host_add = CvecHost::load(
            &CvecSpec {
                files: vec![(path, 2.0)],
                first: Some(1),
                last: Some(1),
                mode: CvecMode::Add,
                dir: CvecDir::PerLayer,
                default_on: true,
            },
            4,
            8,
            "qwen4exp",
        )
        .unwrap();
        assert!(host_add.steered[1] && !host_add.steered[2]);
        let mut y = vec![1.0f32; 8];
        apply_cpu(&mut y, &host_add, 1, 1, 1, true);
        assert_eq!(y[0], 7.0); // 1 + 2 * 3
        assert_eq!(y[1], 9.0); // 1 + 2 * 4
    }

    #[test]
    fn parse_mode_and_dir() {
        assert_eq!(parse_cvec_mode("project").unwrap(), CvecMode::Project);
        assert_eq!(parse_cvec_mode("ADD").unwrap(), CvecMode::Add);
        assert_eq!(parse_cvec_mode("  Project ").unwrap(), CvecMode::Project);
        assert!(parse_cvec_mode("mul").is_err());

        assert_eq!(parse_cvec_dir("per-layer").unwrap(), CvecDir::PerLayer);
        assert_eq!(parse_cvec_dir("Per-Layer").unwrap(), CvecDir::PerLayer);
        assert_eq!(parse_cvec_dir("single:3").unwrap(), CvecDir::Single(3));
        assert_eq!(parse_cvec_dir("SINGLE:2").unwrap(), CvecDir::Single(2));
        assert!(parse_cvec_dir("single:").is_err());
        assert!(parse_cvec_dir("single:abc").is_err());
        assert!(parse_cvec_dir("all").is_err());
        assert!(parse_cvec_dir("éééé").is_err());
        assert!(parse_cvec_dir("привет:1").is_err());
    }

    #[test]
    fn load_f16_bf16_and_combine_multiple_scaled_files() {
        let d1 = [1.0f32, -2.0, 0.5, 4.0];
        let d2 = [0.25f32, 3.0, -1.5, 0.0];
        let g1 = write_cvec_gguf_typed("f16_bf16", Some("qwen3"), &[(1, 1, &d1), (2, 30, &d2)]);
        let g2 = write_cvec_gguf("f32_extra", Some("qwen3"), &[(1, &[2.0, 4.0, -1.0, 0.0])]);

        let host = CvecHost::load(
            &CvecSpec {
                files: vec![
                    (g1.0.display().to_string(), 1.0),
                    (g2.0.display().to_string(), 0.5),
                ],
                first: Some(1),
                last: Some(2),
                mode: CvecMode::Add,
                dir: CvecDir::PerLayer,
                default_on: true,
            },
            3,
            4,
            "qwen3",
        )
        .unwrap();

        // Layer 1: d1 + 0.5 * [2, 4, -1, 0] = [2.0, 0.0, 0.0, 4.0]
        assert_eq!(&host.dir[4..8], &[2.0, 0.0, 0.0, 4.0]);
        // Layer 2: d2 (exact in both f16 and bf16)
        assert_eq!(&host.dir[8..12], &d2);
    }

    #[test]
    fn single_dir_works_in_add_and_project_and_rejects_missing() {
        let d1 = [1.0f32, 2.0, 0.0, 0.0];
        let d2 = [0.0f32, 0.0, 3.0, 4.0];
        let gguf = write_cvec_gguf("single_both", Some("qwen3"), &[(1, &d1), (2, &d2)]);
        let path = gguf.0.display().to_string();

        // Add mode with Single(2) applies layer 2's vector to layers 1 and 2.
        let host_add = CvecHost::load(
            &CvecSpec {
                files: vec![(path.clone(), 0.5)],
                first: Some(1),
                last: Some(2),
                mode: CvecMode::Add,
                dir: CvecDir::Single(2),
                default_on: true,
            },
            3,
            4,
            "qwen3",
        )
        .unwrap();
        assert_eq!(&host_add.dir[4..8], &[0.0, 0.0, 1.5, 2.0]);
        assert_eq!(&host_add.dir[8..12], &[0.0, 0.0, 1.5, 2.0]);

        // Project mode with Single(2) normalizes layer 2's vector across layers 1 and 2.
        let host_proj = CvecHost::load(
            &CvecSpec {
                files: vec![(path.clone(), 1.0)],
                first: Some(1),
                last: Some(2),
                mode: CvecMode::Project,
                dir: CvecDir::Single(2),
                default_on: true,
            },
            3,
            4,
            "qwen3",
        )
        .unwrap();
        assert!((host_proj.s[1] - 5.0).abs() < 1e-6);
        assert!((host_proj.s[2] - 5.0).abs() < 1e-6);
        assert!((host_proj.dir[4 + 2] - 0.6).abs() < 1e-6);
        assert!((host_proj.dir[4 + 3] - 0.8).abs() < 1e-6);

        // Missing layer 0 or out-of-range layer is rejected.
        for bad_l in [0, 3] {
            let err = CvecHost::load(
                &CvecSpec {
                    files: vec![(path.clone(), 1.0)],
                    first: None,
                    last: None,
                    mode: CvecMode::Add,
                    dir: CvecDir::Single(bad_l),
                    default_on: true,
                },
                3,
                4,
                "qwen3",
            );
            assert!(err.is_err(), "single:{bad_l} should be rejected");
        }
    }

    #[test]
    fn rejects_non_finite_and_single_negative_project_scale() {
        let nan_gguf = write_cvec_gguf("nan", Some("qwen3"), &[(1, &[1.0, f32::NAN, 0.0, 0.0])]);
        assert!(CvecHost::load(
            &CvecSpec {
                files: vec![(nan_gguf.0.display().to_string(), 1.0)],
                first: None,
                last: None,
                mode: CvecMode::Project,
                dir: CvecDir::PerLayer,
                default_on: true,
            },
            3,
            4,
            "qwen3",
        ).is_err());

        let inf_gguf = write_cvec_gguf("inf", Some("qwen3"), &[(1, &[1.0, f32::INFINITY, 0.0, 0.0])]);
        assert!(CvecHost::load(
            &CvecSpec {
                files: vec![(inf_gguf.0.display().to_string(), 1.0)],
                first: None,
                last: None,
                mode: CvecMode::Add,
                dir: CvecDir::PerLayer,
                default_on: true,
            },
            3,
            4,
            "qwen3",
        ).is_err());

        let ok1 = write_cvec_gguf("neg1", Some("qwen3"), &[(1, &[1.0, 0.0, 0.0, 0.0])]);
        let ok2 = write_cvec_gguf("neg2", Some("qwen3"), &[(1, &[0.0, 2.0, 0.0, 0.0])]);
        // Single-file negative scale in Project mode is rejected.
        assert!(CvecHost::load(
            &CvecSpec {
                files: vec![(ok1.0.display().to_string(), -1.0)],
                first: None,
                last: None,
                mode: CvecMode::Project,
                dir: CvecDir::PerLayer,
                default_on: true,
            },
            3,
            4,
            "qwen3",
        ).is_err());
        // Single-file negative scale in Add mode is allowed.
        let add_neg = CvecHost::load(
            &CvecSpec {
                files: vec![(ok1.0.display().to_string(), -1.5)],
                first: None,
                last: None,
                mode: CvecMode::Add,
                dir: CvecDir::PerLayer,
                default_on: true,
            },
            3,
            4,
            "qwen3",
        ).unwrap();
        assert_eq!(add_neg.dir[4], -1.5);
        // Multi-file linear combination with negative scale in Project mode is allowed.
        let proj_combo = CvecHost::load(
            &CvecSpec {
                files: vec![
                    (ok1.0.display().to_string(), 3.0),
                    (ok2.0.display().to_string(), -2.0),
                ],
                first: None,
                last: None,
                mode: CvecMode::Project,
                dir: CvecDir::PerLayer,
                default_on: true,
            },
            3,
            4,
            "qwen3",
        ).unwrap();
        assert!((proj_combo.s[1] - 5.0).abs() < 1e-6);
        assert!((proj_combo.dir[4] - 0.6).abs() < 1e-6);
        assert!((proj_combo.dir[5] + 0.8).abs() < 1e-6);

        // Norm fits in f64 but overflows f32 in Project mode.
        let huge = write_cvec_gguf("huge_norm", Some("qwen3"), &[(1, &[3e38, 3e38, 0.0, 0.0])]);
        assert!(CvecHost::load(
            &CvecSpec {
                files: vec![(huge.0.display().to_string(), 1.0)],
                first: None,
                last: None,
                mode: CvecMode::Project,
                dir: CvecDir::PerLayer,
                default_on: true,
            },
            3,
            4,
            "qwen3",
        ).is_err());
    }

    #[test]
    fn rejects_invalid_layer_range() {
        let gguf = write_cvec_gguf("bad_range", Some("qwen3"), &[(1, &[1.0, 0.0, 0.0, 0.0])]);
        let path = gguf.0.display().to_string();
        for (n_layer, first, last) in [
            (4usize, Some(10usize), Some(0usize)),
            (4, Some(0), Some(2)),
            (4, Some(1), Some(4)),
            (4, Some(2), Some(1)),
            (1, None, None),
        ] {
            let err = CvecHost::load(
                &CvecSpec {
                    files: vec![(path.clone(), 1.0)],
                    first,
                    last,
                    mode: CvecMode::Add,
                    dir: CvecDir::PerLayer,
                    default_on: true,
                },
                n_layer,
                4,
                "qwen3",
            );
            assert!(err.is_err(), "range ({first:?}, {last:?}) for n_layer={n_layer} should be rejected");
        }
    }

    #[test]
    fn real_cvec_loads_from_env_if_set() {
        let Ok(p) = std::env::var("STRATA_TEST_CVEC") else { return; };
        let n_layer: usize = std::env::var("STRATA_TEST_CVEC_LAYERS").ok().and_then(|s| s.parse().ok()).unwrap_or(40);
        let n_embd: usize = std::env::var("STRATA_TEST_CVEC_EMBD").ok().and_then(|s| s.parse().ok()).unwrap_or(2048);
        let arch = std::env::var("STRATA_TEST_CVEC_ARCH").unwrap_or_else(|_| "qwen4exp".to_string());
        let host = CvecHost::load(
            &CvecSpec {
                files: vec![(p, 1.0)],
                first: None,
                last: None,
                mode: CvecMode::Project,
                dir: CvecDir::PerLayer,
                default_on: true,
            },
            n_layer,
            n_embd,
            &arch,
        )
        .unwrap();
        assert!(host.steered.iter().any(|&b| b));
    }
}
