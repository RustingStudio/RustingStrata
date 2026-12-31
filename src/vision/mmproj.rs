//! CLIP/mmproj GGUF loading. A projector file is a separate GGUF with `general.architecture=clip`,
//! `general.type=mmproj`, and a `clip.projector_type` naming the graph.

use crate::gguf::{Gguf, Value};
use crate::quant::GgmlType;
use crate::weights::Tensor;
use anyhow::Context;
use std::path::Path;

/// The projector graph named by `clip.projector_type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectorKind { MiniCpmO55, Qwen3Vl, Gemma4V, Gemma4Uv, Glm4V, Inkling2V, DeepSeek41V, MuseGlimmer, Pixtral }

impl ProjectorKind {
    pub fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "minicpmo5" => Self::MiniCpmO55,
            "qwen3vl_merger" => Self::Qwen3Vl,
            "gemma4v" => Self::Gemma4V,
            "gemma4uv" => Self::Gemma4Uv,
            "glm4v" => Self::Glm4V,
            "inkling2v" => Self::Inkling2V,
            "deepseek41v" => Self::DeepSeek41V,
            "muse-glimmer-1.5" | "muse-glimmer" => Self::MuseGlimmer,
            "pixtral" => Self::Pixtral,
            _ => return None,
        })
    }
}

/// Activation of the vision FFN (`clip.use_gelu` / `clip.use_silu`, default quick GELU).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind { Gelu, GeluErf, GeluQuick, Silu }

/// How patches become image tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeKind { SpatialReorder, AvgPool, PatchConv, Unfold, None }

#[derive(Clone, Debug)]
pub struct ClipConfig {
    pub kind: ProjectorKind,
    pub ffn: FfnKind,
    pub norm_rms: bool,
    pub merge: MergeKind,
    pub rope_theta: f32,
    pub arch: String,
    pub projector_type: String,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub d_head: usize,
    pub n_layer: usize,
    pub n_ff: usize,
    pub image_size: usize,
    pub patch_size: usize,
    pub n_merge: usize,
    pub eps: f32,
    pub projection_dim: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub use_gelu: bool,
    pub image_min_pixels: usize,
    pub image_max_pixels: usize,
    pub deepstack: Vec<bool>,
}

impl ClipConfig {
    pub fn from_gguf(g: &Gguf) -> anyhow::Result<ClipConfig> {
        let arch = g.get("general.architecture")?.as_str().unwrap_or_default().to_string();
        let projector_type = g.get("clip.projector_type").ok().and_then(|v| v.as_str())
            .or_else(|| g.get("clip.vision.projector_type").ok().and_then(|v| v.as_str()))
            .unwrap_or_default().to_string();
        let kind = ProjectorKind::from_name(&projector_type)
            .with_context(|| format!("projector type '{projector_type}' is not implemented"))?;
        let u = |k: &str| -> anyhow::Result<usize> {
            g.get(k)?.as_u64().with_context(|| format!("{k} is not an integer")).map(|v| v as usize)
        };
        let opt_u = |k: &str| g.get(k).ok().and_then(|v| v.as_u64()).map(|v| v as usize);
        let opt_bool = |k: &str| match g.get(k) {
            Ok(Value::Bool(b)) => *b,
            Ok(v) => v.as_u64().is_some_and(|n| n != 0),
            Err(_) => false,
        };
        let n_embd = u("clip.vision.embedding_length")?;
        let n_head = u("clip.vision.attention.head_count")?;
        let n_head_kv = opt_u("clip.vision.attention.head_count_kv").unwrap_or(n_head);
        let n_layer = u("clip.vision.block_count")?;
        let n_ff = u("clip.vision.feed_forward_length")?;
        let mut image_size = u("clip.vision.image_size")?;
        let mut patch_size = u("clip.vision.patch_size")?;
        let mut n_merge = match kind {
            ProjectorKind::MiniCpmO55 => opt_u("clip.vision.projector.scale_factor").unwrap_or(4),
            ProjectorKind::Qwen3Vl | ProjectorKind::Glm4V | ProjectorKind::Inkling2V | ProjectorKind::MuseGlimmer => opt_u("clip.vision.spatial_merge_size").unwrap_or(2),
            ProjectorKind::Gemma4V | ProjectorKind::Gemma4Uv | ProjectorKind::DeepSeek41V => opt_u("clip.vision.projector.scale_factor").unwrap_or(3),
            ProjectorKind::Pixtral => opt_u("clip.vision.spatial_merge_size").unwrap_or(1),
        };
        if kind == ProjectorKind::Pixtral {
            anyhow::ensure!(opt_u("clip.vision.preproc_image_size").is_some(), "only the pixtral projector of NemoChonk Nano (clip.vision.preproc_image_size) is implemented");
            image_size = u("clip.vision.preproc_image_size")?;
        }
        if kind == ProjectorKind::Gemma4Uv {
            // The unified variant folds the 3x3 merge into a larger conv patch and has no separate merge.
            patch_size *= n_merge;
            n_merge = 1;
        }
        let projection_dim = if kind == ProjectorKind::MiniCpmO55 {
            // OpenBMB writes projection_dim=0. The output width is on the final linear layer.
            anyhow::ensure!((patch_size, n_merge, n_embd, n_head, n_layer, n_ff) == (14, 4, 1152, 16, 27, 4304),
                "unsupported MiniCPM-o vision configuration");
            let dims = &g.tensors.get("mm.down.weight").context("missing mm.down.weight")?.dims;
            anyhow::ensure!(dims.as_slice() == [4608, 2048], "unexpected MiniCPM-o output shape {dims:?}");
            2048
        } else { u("clip.vision.projection_dim")? };
        let eps = g.get("clip.vision.attention.layer_norm_epsilon")?.as_f32().context("clip.vision.attention.layer_norm_epsilon")?;
        let image_mean = arr3_f32(g, "clip.vision.image_mean")?;
        let image_std = arr3_f32(g, "clip.vision.image_std")?;
        let use_gelu = opt_bool("clip.use_gelu");
        let use_silu = opt_bool("clip.use_silu");
        let ffn = if matches!(kind, ProjectorKind::Inkling2V | ProjectorKind::MuseGlimmer) {
            FfnKind::GeluErf
        } else if use_gelu {
            FfnKind::Gelu
        } else if use_silu {
            FfnKind::Silu
        } else {
            FfnKind::GeluQuick
        };
        let (norm_rms, merge, rope_theta) = match kind {
            ProjectorKind::MiniCpmO55 | ProjectorKind::Qwen3Vl | ProjectorKind::Inkling2V => (false, MergeKind::SpatialReorder, 10_000.0),
            ProjectorKind::Gemma4V => (true, MergeKind::AvgPool, 100.0),
            ProjectorKind::Gemma4Uv => (true, MergeKind::None, 100.0),
            ProjectorKind::Glm4V => (true, MergeKind::PatchConv, 10_000.0),
            ProjectorKind::DeepSeek41V => (true, MergeKind::Unfold, 10_000.0),
            ProjectorKind::MuseGlimmer => (false, MergeKind::None, 10_000.0),
            ProjectorKind::Pixtral => (true, MergeKind::Unfold, g.get("clip.rope.freq_base").ok().and_then(|v| v.as_f32()).unwrap_or(10_000.0)),
        };
        let patch_area = patch_size * patch_size * n_merge * n_merge;
        let (min_tok, max_tok) = match kind {
            ProjectorKind::Gemma4V | ProjectorKind::Gemma4Uv => (40, 280),
            ProjectorKind::Inkling2V => (1, 4096),
            ProjectorKind::DeepSeek41V => (1, 1024),
            ProjectorKind::MuseGlimmer => (1, 1024),
            // The size the model was made for: a square with the longest edge the file gives.
            ProjectorKind::Pixtral => (0, image_size.div_ceil(patch_size * n_merge).pow(2)),
            _ => (8, 4096),
        };
        // STRATA_IMAGE_MIN_TOKENS / STRATA_IMAGE_MAX_TOKENS set the image token budget, over the file's own limits.
        let env_tok = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&v| v > 0);
        let image_min_pixels = match env_tok("STRATA_IMAGE_MIN_TOKENS") {
            Some(t) => t * patch_area,
            None => opt_u("clip.vision.image_min_pixels").unwrap_or(min_tok * patch_area),
        };
        let image_max_pixels = match env_tok("STRATA_IMAGE_MAX_TOKENS") {
            Some(t) => (t * patch_area).max(image_min_pixels),
            None => opt_u("clip.vision.image_max_pixels").unwrap_or(max_tok * patch_area),
        };
        let deepstack = match g.get("clip.vision.is_deepstack_layers") {
            Ok(v) => v.as_arr().context("clip.vision.is_deepstack_layers")?.iter().map(|x| matches!(x, Value::Bool(true))).collect(),
            Err(_) => vec![],
        };
        let d_head = if n_head > 0 { n_embd / n_head } else { 0 };
        anyhow::ensure!(n_head == 0 || n_embd % n_head == 0, "clip: embedding_length {n_embd} is not divisible by head_count {n_head}");
        Ok(ClipConfig {
            kind,
            ffn,
            norm_rms,
            merge,
            rope_theta,
            arch,
            projector_type,
            n_embd,
            n_head,
            n_head_kv,
            d_head,
            n_layer,
            n_ff,
            image_size,
            patch_size,
            n_merge,
            eps,
            projection_dim,
            image_mean,
            image_std,
            use_gelu,
            image_min_pixels,
            image_max_pixels,
            deepstack,
        })
    }

    /// Pixels per side of the 2x2 spatial merge, i.e. the resize alignment.
    pub fn merge_align(&self) -> usize { self.patch_size * self.n_merge }
}

fn arr3_f32(g: &Gguf, key: &str) -> anyhow::Result<[f32; 3]> {
    let a = g.get(key)?.as_arr().with_context(|| format!("{key} is not an array"))?;
    anyhow::ensure!(a.len() >= 3, "{key} has {} entries", a.len());
    let mut out = [0.0; 3];
    for (o, v) in out.iter_mut().zip(a) { *o = v.as_f32().with_context(|| format!("{key} has a non-number"))?; }
    Ok(out)
}

pub struct ClipModel {
    pub g: Gguf,
    pub cfg: ClipConfig,
}

impl ClipModel {
    pub fn open(path: &Path) -> anyhow::Result<ClipModel> { Self::of(Gguf::open(path)?, path) }

    /// `open` of an opened file; `find_sibling` gives it `Gguf::head`, which asks what the file is without reading it.
    fn of(g: Gguf, path: &Path) -> anyhow::Result<ClipModel> {
        // A model GGUF with the vision tower embedded (clip.vision.* keys and v.* tensors next to the text
        // model's) opens as its own projector; a separate file must say it is one.
        if !has_embedded_vision(&g) {
            let arch = g.meta.get("general.architecture").and_then(Value::as_str).unwrap_or_default();
            anyhow::ensure!(arch == "clip", "{}: not a CLIP projector (architecture {arch})", path.display());
            let ty = g.meta.get("general.type").and_then(Value::as_str);
            let omni = ty.is_none() && g.meta.get("clip.projector_type").and_then(Value::as_str) == Some("minicpmo5");
            anyhow::ensure!(ty == Some("mmproj") || omni,
                "{}: general.type is not mmproj", path.display());
        }
        let cfg = ClipConfig::from_gguf(&g)?;
        Ok(ClipModel { g, cfg })
    }

    pub fn has(&self, name: &str) -> bool { self.g.tensors.contains_key(name) }

    /// A tensor view whose first dim is `cols`; the remaining dims are flattened into rows.
    pub fn tensor(&self, name: &str) -> anyhow::Result<Tensor<'_>> {
        self.tensor_as(name, None)
    }

    /// Like `tensor`, but overriding the first dimension. Used for conv kernels stored as 4-D.
    pub fn tensor_as(&self, name: &str, cols: Option<usize>) -> anyhow::Result<Tensor<'_>> {
        tensor_from(&self.g, name, cols)
    }

    /// F32 view of a tensor, copied out of the mmap.
    pub fn to_f32(&self, name: &str) -> anyhow::Result<Vec<f32>> { Ok(self.tensor(name)?.to_f32()) }

    pub fn meta_u64(&self, key: &str) -> Option<u64> { self.g.meta.get(key).and_then(Value::as_u64) }
}

pub(crate) fn tensor_from<'a>(g: &'a Gguf, name: &str, cols: Option<usize>) -> anyhow::Result<Tensor<'a>> {
    let t = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
    let ty = GgmlType::from_u32(t.ty).with_context(|| format!("tensor {name}"))?;
    let cols = cols.unwrap_or(t.dims[0] as usize);
    let total: usize = t.dims.iter().map(|&d| d as usize).product();
    anyhow::ensure!(cols > 0 && total % cols == 0, "tensor {name}: {total} elements not divisible by cols {cols}");
    Ok(Tensor { ty, cols, rows: total / cols, data: g.bytes(t), scale: 1.0 })
}

/// Read a GGUF metadata array of strings (used by tests and future projector adapters).
pub fn meta_strs(g: &Gguf, key: &str) -> Vec<String> {
    g.meta.get(key).and_then(Value::as_arr).map(|a| a.iter().filter_map(|v| v.as_str().map(Into::into)).collect()).unwrap_or_default()
}

/// `true` when the file looks like an mmproj sidecar rather than a text model.
pub fn is_mmproj(path: &Path) -> bool {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    name.starts_with("mmproj") || name.contains("-mmproj") || name.contains("mmproj-")
}

fn is_minicpm_o(path: &Path) -> bool {
    path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.to_ascii_lowercase().contains("minicpm-o-5_5-"))
}

/// Find `mmproj*.gguf` next to a text model: the first one (by name) that opens as a projector this build
/// knows. A file that does not (another model's projector, such as a `pixtral` one) is skipped with a
/// warning, so a text-only run is not stopped by it; `--mmproj` still names a file explicitly.
/// With none there, the parent folder is tried (Hugging Face layouts keep the shards in a quant subfolder and the
/// projector one level up), and its projector is taken only when it is the one file there that opens and, when the
/// model says its width, gives that width (a shared models folder can hold another model's projector).
pub fn find_sibling(model: &Path) -> Option<std::path::PathBuf> {
    let dir = model.parent()?;
    let clip = |p: &std::path::PathBuf| match Gguf::head(p).and_then(|g| ClipModel::of(g, p)) {
        Ok(c) => Some(c.cfg),
        Err(e) => { crate::say!("note: skipping {}: {e:#}", p.display()); None }
    };
    if is_minicpm_o(model) {
        let name = "MiniCPM-o-5_5-vision-F16.gguf";
        for p in [dir.join("vision").join(name), dir.join(name)] {
            if p.is_file() && clip(&p).is_some_and(|c| c.kind == ProjectorKind::MiniCpmO55) { return Some(p); }
        }
    }
    if let Some(p) = mmproj_files(dir).into_iter().find(|p| clip(p).is_some()) { return Some(p); }
    let up = dir.parent().map(|p| if p.as_os_str().is_empty() { Path::new(".") } else { p })?;
    let files = mmproj_files(up);
    if files.is_empty() { return None; }
    let n_embd = Gguf::head(model).ok().and_then(|g| {
        let arch = g.meta.get("general.architecture")?.as_str()?.to_string();
        g.meta.get(&format!("{arch}.embedding_length"))?.as_u64()
    });
    let mut found: Vec<_> = files.into_iter()
        .filter(|p| clip(p).is_some_and(|c| n_embd.is_none_or(|n| c.projection_dim as u64 == n)))
        .collect();
    if found.len() == 1 { found.pop() } else { None }
}

/// The `mmproj*.gguf` files in `dir`, by name.
fn mmproj_files(dir: &Path) -> Vec<std::path::PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else { return vec![] };
    let mut found: Vec<_> = rd.filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")) && is_mmproj(p))
        .collect();
    found.sort();
    found
}

/// A text model GGUF that also carries a vision tower: `clip.vision.*` metadata under a non-clip architecture.
fn has_embedded_vision(g: &Gguf) -> bool {
    g.meta.get("general.architecture").and_then(Value::as_str).is_some_and(|a| a != "clip")
        && g.meta.contains_key("clip.vision.embedding_length")
}

/// `model` itself when it embeds a vision tower (see `has_embedded_vision`), so no `--mmproj` is needed.
pub fn embedded(model: &Path) -> Option<std::path::PathBuf> {
    let g = Gguf::head(model).ok()?;
    has_embedded_vision(&g).then(|| model.to_path_buf())
}

/// Validate that the projector's output width matches the text model's embedding width.
pub fn validate_projection(cfg: &ClipConfig, text_n_embd: usize) -> anyhow::Result<()> {
    anyhow::ensure!(
        cfg.projection_dim == text_n_embd,
        "projector {} produces {} features but the text model expects {}",
        cfg.projector_type, cfg.projection_dim, text_n_embd
    );
    Ok(())
}
