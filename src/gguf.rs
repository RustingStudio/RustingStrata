//! GGUF v2/v3 parser over a memory map.

use anyhow::{Context, bail};
use memmap2::Mmap;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::quant::GgmlType;

/// The n-gram table tensor, shared by the split-shard fallback and `add_ple`.
const PLE_TENSOR: &str = "per_layer_token_embd.weight";

#[derive(Clone, Debug)]
pub enum Value {
    U8(u8), I8(i8), U16(u16), I16(i16), U32(u32), I32(i32), U64(u64), I64(i64),
    F32(f32), F64(f64), Bool(bool), Str(String), Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64, Value::U16(v) => v as u64, Value::U32(v) => v as u64, Value::U64(v) => v,
            Value::I8(v) if v >= 0 => v as u64, Value::I16(v) if v >= 0 => v as u64,
            Value::I32(v) if v >= 0 => v as u64, Value::I64(v) if v >= 0 => v as u64,
            Value::Bool(v) => v as u64,
            _ => return None,
        })
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self { Value::F32(v) => Some(v), Value::F64(v) => Some(v as f32), _ => self.as_u64().map(|v| v as f32) }
    }
    pub fn as_str(&self) -> Option<&str> { if let Value::Str(s) = self { Some(s) } else { None } }
    pub fn as_arr(&self) -> Option<&[Value]> { if let Value::Arr(a) = self { Some(a) } else { None } }
}

/// A tensor's dimensions without trailing unit dimensions. Some converters (for example PyTorch exports written
/// with 4 dimensions) store [6656, 202048, 1, 1] for a matrix and [6656, 1, 1, 1] for a vector; ggml itself
/// drops those, so shape checks compare against this view. At least one dimension is kept.
pub fn logical_dims(dims: &[u64]) -> &[u64] {
    let mut n = dims.len();
    while n > 1 && dims[n - 1] == 1 { n -= 1; }
    &dims[..n]
}

/// Whether a tensor is a matrix, possibly stored with trailing unit dimensions ([cols, rows, 1, 1]).
/// A plain 2-D tensor counts even when its row count is 1.
pub fn is_matrix(dims: &[u64]) -> bool {
    dims.len() == 2 || logical_dims(dims).len() == 2
}

#[derive(Clone, Debug)]
pub struct TensorInfo { pub name: String, pub dims: Vec<u64>, pub ty: u32, pub offset: u64, /** Shard index. */ pub file: usize }

/// Where the rows of the n-gram table are read from (`--ple-rows`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleRows {
    /// The page cache keeps what fits; `O_DIRECT` on ZFS when the model does not fit in RAM.
    Auto,
    /// The table is read into the page cache in the background, and its rows come from there.
    Ram,
    /// Every row is read from the drive with `O_DIRECT` (Linux).
    Disk,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MoeOptions {
    pub arena: bool,
    /// The model moves its routed experts to memory of the GPU driver at load (`Backend::alloc_host_mapped`), straight
    /// from the file, or holds them in place (`Backend::copies_from_file`): `--arena` then reads nothing else into RAM, and
    /// the file stays mapped.
    pub arena_moves: bool,
    pub pin: bool,
    pub prefill_cpu: bool,
    pub cpu_frac: Option<f64>,
    pub host_share: i32,
    pub no_fused: bool,
    /// Defer background page-cache preloading until the caller invokes `Gguf::start_deferred_preload`
    /// (used by `serve` so GPU init, weight upload and warm-up do not contend for NVMe I/O).
    pub defer_preload: bool,
    /// `--ple-rows`, kept with the open model. `None`: `STRATA_DIRECT_ROWS` and `STRATA_PRELOAD_PLE` decide.
    pub ple_rows: Option<PleRows>,
}

pub struct Gguf {
    pub moe: MoeOptions,
    pub meta: BTreeMap<String, Value>,
    pub tensors: BTreeMap<String, TensorInfo>,
    /// Each shard's map and data offset (one entry unless the model is split).
    files: Vec<(Map, usize)>,
    /// Optional background sequential reader for `STRATA_PRELOAD_PLE=1`, cancelled non-blockingly on drop.
    ple_preload: Option<PlePreload>,
    /// `mlock_experts` locked every expert range.
    experts_locked: std::sync::atomic::AtomicBool,
    /// Active / deferred background page-cache preload handles, cancelled non-blockingly on drop.
    preloads: std::sync::Mutex<PreloadState>,
}

#[derive(Default)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
struct PreloadState {
    handles: Vec<crate::weights::PreloadHandle>,
    deferred_files: Vec<(PathBuf, usize, crate::weights::PreloadPermit)>,
    deferred_ple: bool,
    #[allow(dead_code)]
    deferred_ple_handle: Option<PlePreload>,
    deferred_log: Option<(PathBuf, usize)>,
}

/// Whether `serve` defers background page-cache preloading until GPU load and warm-up finish.
/// Enabled by default on Linux and for the Windows PLE shard (`STRATA_PRELOAD_DEFER=0` disables it).
pub fn preload_defer_in_serve() -> bool {
    if !cfg!(any(target_os = "linux", windows)) {
        return false;
    }
    std::env::var("STRATA_PRELOAD_DEFER").as_deref() != Ok("0")
}

/// Cancellable background sequential page-cache reader for a separate PLE shard (`STRATA_PRELOAD_PLE=1`).
/// Dropping signals cancellation without blocking on an in-flight `read()` (matching `weights::preload`).
struct PlePreload {
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    #[cfg(test)]
    th: Option<std::thread::JoinHandle<()>>,
}

impl PlePreload {
    #[cfg(test)]
    fn join(&mut self) {
        self.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(th) = self.th.take() {
            let _ = th.join();
        }
    }
}

impl Drop for PlePreload {
    fn drop(&mut self) {
        self.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// A mapped model file. `weights::preload` counted its bytes; unmapping takes them off the count, so a file that was
/// opened only to read its metadata, or the model before a switch, does not make the next one look too large for RAM.
/// A mapped file; the first bool says whether it counts toward the bytes `weights::fits_ram` compares with RAM, the second whether
/// weights may be loaded from it (not where only the header is read).
struct Map(Bytes, PathBuf, bool, bool);

/// A model file's bytes: the file mapped, or a copy in anonymous memory (`arena`). Shared, so a `Mapping` can keep
/// them mapped past the `Gguf` (a thread that reads them in the background).
#[derive(Clone)]
enum Bytes { File(std::sync::Arc<Mmap>), Anon(std::sync::Arc<memmap2::MmapMut>) }

impl std::ops::Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] { match self { Bytes::File(m) => m, Bytes::Anon(m) => m } }
}

/// Every shard of a model's bytes kept mapped while it lives, even when the `Gguf` is gone (`Gguf::mapping`).
#[derive(Clone)]
pub struct Mapping(#[allow(dead_code)] Vec<Bytes>);

impl Drop for Map {
    fn drop(&mut self) {
        if self.2 { crate::weights::unmapped(self.0.len()); }
        // Not for a header alone: this waits for the GPU path, and the model list opens every file of a folder while another model runs.
        if self.3 { crate::deepseek::mat::forget_weights(&[(self.0.as_ptr() as usize, self.0.len())]); }
    }
}

struct Cur<'a> { b: &'a [u8], p: usize }

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> anyhow::Result<&'a [u8]> {
        let end = self.p.checked_add(n).context("GGUF truncated")?;
        let s = self.b.get(self.p..end).context("GGUF truncated")?;
        self.p = end;
        Ok(s)
    }
    fn u32(&mut self) -> anyhow::Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into()?)) }
    fn u64(&mut self) -> anyhow::Result<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into()?)) }
    fn str(&mut self) -> anyhow::Result<String> {
        let n = usize::try_from(self.u64()?).context("GGUF string length out of range")?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn val(&mut self, t: u32) -> anyhow::Result<Value> {
        Ok(match t {
            0 => Value::U8(self.take(1)?[0]),
            1 => Value::I8(self.take(1)?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.take(2)?.try_into()?)),
            3 => Value::I16(i16::from_le_bytes(self.take(2)?.try_into()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_bits(self.u32()?)),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.str()?),
            9 => {
                let (et, n) = (self.u32()?, usize::try_from(self.u64()?).context("GGUF array length out of range")?);
                if n > self.b.len().saturating_sub(self.p) { bail!("GGUF array length exceeds remaining data"); }
                let mut a = Vec::with_capacity(n.min(1024));
                for _ in 0..n { a.push(self.val(et)?); }
                Value::Arr(a)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_bits(self.u64()?)),
            _ => bail!("unknown GGUF value type {t}"),
        })
    }
}

impl Gguf {
    /// Total byte length of memory-mapped/backed GGUF files (diagnostic estimate).
    pub(crate) fn mapped_len(&self) -> usize {
        self.files.iter().map(|(map, _)| map.0.len()).sum()
    }

    /// Open a GGUF; for a split model (`split.count` > 1), pass the `-00001-of-0000N` shard and the others are
    /// opened from the same directory.
    pub fn open(path: &Path) -> anyhow::Result<Gguf> {
        Self::open_with_moe_options(path, MoeOptions::default())
    }

    pub fn open_with_moe_options(path: &Path, moe: MoeOptions) -> anyhow::Result<Gguf> {
        Self::open_with_ple(path, moe, std::env::var_os("STRATA_PLE").map(PathBuf::from))
    }

    /// `open_with_moe_options` with the `--ple` file given by the caller, not read from `STRATA_PLE`.
    pub fn open_with_ple(path: &Path, moe: MoeOptions, ple: Option<PathBuf>) -> anyhow::Result<Gguf> {
        let mut g = Self::open_one(path, 0, true, moe)?;
        let mut ple = ple;
        let n = g.meta.get("split.count").and_then(Value::as_u64).unwrap_or(1) as usize;
        if n > 1 {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
            let tag = format!("-00001-of-{n:05}.gguf");
            let stem = name.strip_suffix(&tag).with_context(|| format!("{}: split model; open its first shard (*{tag})", path.display()))?;
            for i in 1..n {
                let mut p = path.with_file_name(format!("{stem}-{:05}-of-{n:05}.gguf", i + 1));
                let missing = !p.exists();
                // If `--ple` is given and this sibling shard holds only the n-gram table (and no later shard is
                // missing), load the table straight from `--ple` without mapping or preloading the sibling copy.
                let replace_ple_shard = !missing && ple.is_some()
                    && (i + 1..n).all(|j| path.with_file_name(format!("{stem}-{:05}-of-{n:05}.gguf", j + 1)).exists())
                    && Self::head(&p).is_ok_and(|h| Self::is_ple_only(&h.tensors));
                // A missing shard and `--ple`: the file is that shard kept in another folder (unsloth's Qwen4 has the
                // n-gram table alone in the last one), or another file with the table, and then the shard is skipped.
                // One `--ple` file stands in for one shard; a second missing shard fails in `open_one` below.
                let from_ple = (missing || replace_ple_shard) && ple.is_some();
                if from_ple { p = ple.take().unwrap(); }
                let mut s = if replace_ple_shard {
                    Self::open_one(&p, g.files.len(), false, MoeOptions::default())
                } else {
                    Self::open_one(&p, g.files.len(), true, moe)
                }.with_context(|| format!("shard {} of {n} (pass a shard that is in another folder with --ple)", i + 1))?;
                if replace_ple_shard {
                    g.take_ple(s, &p)?;
                    continue;
                }
                let no = s.meta.get("split.no").and_then(Value::as_u64);
                if from_ple && no != Some(i as u64) && s.tensors.contains_key(PLE_TENSOR) {
                    crate::say!("shard {} of {n} is missing, skipped", i + 1);
                    g.take_ple(s, &p)?;
                    continue;
                }
                anyhow::ensure!(no.is_none_or(|k| k as usize == i), "{}: not shard {} of {n}", p.display(), i + 1);
                if from_ple && Self::is_ple_only(&s.tensors) {
                    crate::say!("n-gram table: {PLE_TENSOR} from {}", p.display());
                }
                g.files.append(&mut s.files);
                {
                    let mut dst = g.preloads.lock().unwrap_or_else(|e| e.into_inner());
                    let mut src = s.preloads.lock().unwrap_or_else(|e| e.into_inner());
                    dst.handles.append(&mut src.handles);
                    dst.deferred_files.append(&mut src.deferred_files);
                }
                for (k, t) in std::mem::take(&mut s.tensors) { anyhow::ensure!(g.tensors.insert(k.clone(), t).is_none(), "tensor {k} in two shards"); }
            }
        }
        g.add_ple(path, ple)?;
        let defer = cfg!(any(target_os = "linux", windows)) && moe.defer_preload;
        if let Some(m) = g.ple_file() {
            if defer {
                g.preloads.lock().unwrap_or_else(|e| e.into_inner()).deferred_ple = true;
            } else {
                g.ple_preload = preload_ple_page_cache(m, moe.ple_rows);
            }
        }
        // What a prompt streams, pinned so memory pressure cannot reclaim it. After `add_ple`, but the n-gram table,
        // dense weights and any aux file's tensors are filtered out by name, so only the main file's experts lock.
        // Only here: `arch` and `add_ple`'s probes open with read=false and never reach this.
        // Not when the model exceeds RAM: locked pages could not be reclaimed, and `weights::cold` relies on that.
        if crate::weights::mlock_experts_asked() && !crate::weights::mlock_experts_on() {
            crate::say!("expert pages: not locked, STRATA_MLOCK_EXPERTS works on Linux only");
        } else if crate::weights::mlock_experts_on() {
            if crate::weights::fits_ram() { g.mlock_experts(); }
            else { crate::say!("expert pages: not locked, the model does not fit in RAM (STRATA_MLOCK_EXPERTS)"); }
        }
        // The reads are queued by `weights::preload_file`, one call per file. Said here because nothing else shows it:
        // the pages are not mapped into the process, so its resident size does not grow. Files already copied into
        // anonymous memory (`--arena`) are skipped because `preload_file` did not queue page-cache reads for them.
        #[cfg(target_os = "linux")]
        {
            let file_preload_bytes: usize = g.files.iter()
                .filter(|(m, _)| m.2 && matches!(m.0, Bytes::File(_)))
                .map(|(m, _)| m.0.len())
                .sum();
            if file_preload_bytes > 0 && crate::weights::fits_ram() && !crate::weights::net_fs(path) {
                if defer {
                    g.preloads.lock().unwrap_or_else(|e| e.into_inner()).deferred_log =
                        Some((path.to_path_buf(), file_preload_bytes));
                } else if {
                    // A command can open the file twice (once to look at the architecture): say it once per file.
                    static SAID: std::sync::Mutex<Option<std::path::PathBuf>> = std::sync::Mutex::new(None);
                    SAID.lock().unwrap_or_else(|e| e.into_inner()).replace(path.to_path_buf()).as_deref() != Some(path)
                } {
                    crate::say!("reading {} MB of {} into the page cache in the background",
                        file_preload_bytes >> 20, path.file_name().and_then(|s| s.to_str()).unwrap_or("the model"));
                }
            }
        }
        Ok(g)
    }

    /// The n-gram table's own mapped file, which `--ple-rows ram` reads into the page cache.
    fn ple_file(&self) -> Option<&Map> {
        let m = &self.files[self.tensors.get(PLE_TENSOR)?.file].0;
        (!m.2 && matches!(m.0, Bytes::File(_))).then_some(m)
    }

    /// Whether `preload_ple_page_cache` reads the table in, also when `serve` starts that read only after the load.
    pub fn preloads_ple(&self) -> bool {
        self.ple_file().is_some_and(|m| preload_ple_should_start(preload_ple_enabled(self.moe.ple_rows), crate::weights::is_net_fs(&m.1),
            crate::weights::mapped_bytes(), m.0.len() as u64, crate::weights::ram_budget().unwrap_or(0)))
    }

    /// Starts any background page-cache preloads that were deferred by `STRATA_PRELOAD_DEFER=1|2`.
    pub fn start_deferred_preload(&self) {
        let mut st = self.preloads.lock().unwrap_or_else(|e| e.into_inner());
        let files = std::mem::take(&mut st.deferred_files);
        let ple = std::mem::take(&mut st.deferred_ple);
        let log = st.deferred_log.take();
        #[cfg(target_os = "linux")]
        for (p, len, permit) in files {
            if let Some(h) = crate::weights::spawn_file_preload(p, len, Some(permit)) {
                st.handles.push(h);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = files;
        if ple && let Some(m) = self.ple_file() {
            st.deferred_ple_handle = preload_ple_page_cache(m, self.moe.ple_rows);
        }
        #[cfg(target_os = "linux")]
        if let Some((p, total_bytes)) = log {
            crate::say!("reading {} MB of {} into the page cache in the background (deferred)",
                total_bytes >> 20, p.file_name().and_then(|s| s.to_str()).unwrap_or("the model"));
        }
        #[cfg(not(target_os = "linux"))]
        let _ = log;
    }

    /// A Qwen3.8 Flash-Next file without its n-gram table (`-noPLE`) takes the table from another GGUF: `--ple`
    /// (`STRATA_PLE`), else the one file next to the model whose name has "PLE" in it and that holds the table, as
    /// llama.cpp's `--ple` and Strata load it (issue #127).
    fn add_ple(&mut self, path: &Path, ple: Option<PathBuf>) -> anyhow::Result<()> {
        let Some(arch) = self.meta.get("general.architecture").and_then(Value::as_str) else { return Ok(()) };
        // Not a file that was already taken as a shard.
        let given = ple.filter(|p| !self.files.iter().any(|(m, _)| &m.1 == p));
        if !self.meta.contains_key(&format!("{arch}.ple.heads_per_ngram")) || (self.tensors.contains_key(PLE_TENSOR) && given.is_none()) { return Ok(()) }
        let file = match given {
            Some(p) => p,
            None => {
                let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
                let mut found: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path())
                    .filter(|p| p.file_name() != path.file_name() && p.extension().is_some_and(|e| e == "gguf")
                        && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.to_ascii_lowercase().contains("ple"))
                        && Self::open_one(p, 0, false, MoeOptions::default()).is_ok_and(|g| g.tensors.contains_key(PLE_TENSOR)))
                    .collect();
                found.sort();
                match found.len() {
                    0 => bail!("{}: this file has no n-gram table ({PLE_TENSOR}); put its GGUF (a name with PLE in it) next to the model or pass it with --ple", path.display()),
                    1 => found.pop().unwrap(),
                    _ => bail!("{}: several n-gram table files next to the model ({}); choose one with --ple", path.display(),
                        found.iter().filter_map(|p| p.file_name()?.to_str()).collect::<Vec<_>>().join(", ")),
                }
            }
        };
        let s = Self::open_one(&file, self.files.len(), false, MoeOptions::default())?;
        self.take_ple(s, &file)
    }

    /// Whether a file holds only the n-gram table (`per_layer_token_embd.weight`).
    pub(crate) fn is_ple_only(tensors: &BTreeMap<String, TensorInfo>) -> bool {
        !tensors.is_empty() && tensors.keys().all(|n| n == PLE_TENSOR)
    }

    /// Takes the n-gram table, and only it, from the opened `file`.
    fn take_ple(&mut self, mut s: Gguf, file: &Path) -> anyhow::Result<()> {
        let t = s.tensors.remove(PLE_TENSOR).with_context(|| format!("{}: no tensor {PLE_TENSOR}", file.display()))?;
        crate::say!("n-gram table: {PLE_TENSOR} from {}", file.display());
        // The file supplies only sparsely read n-gram rows, so it must not count toward mapped RAM even when it was
        // cut from a multi-tensor GGUF.
        for (m, _) in &mut s.files {
            if m.2 {
                crate::weights::unmapped(m.0.len());
                m.2 = false;
            }
        }
        self.files.append(&mut s.files);
        self.tensors.insert(PLE_TENSOR.into(), t);
        Ok(())
    }

    /// The file a tensor's data is in and the offset of the data in it.
    pub fn file_of(&self, t: &TensorInfo) -> (&Path, u64) {
        let (m, o) = &self.files[t.file];
        (&m.1, (*o as u64) + t.offset)
    }

    /// Whether `move_out` can move `t`: outside Linux not from the anonymous memory of `--arena`, which it cannot give back.
    pub fn can_move_out(&self, t: &TensorInfo) -> bool { cfg!(target_os = "linux") || !matches!(self.files[t.file].0.0, Bytes::Anon(_)) }

    /// The RAM that must stay free while `move_out` moves `t`: 6 GB, or 2 GB where `--arena` holds the file in anonymous
    /// memory, whose pages each move gives back. That file was read with 6 GB to spare, so no tensor of a file that just
    /// fits would pass the larger one. With `--watchdog` at least 1 GB more than the free RAM at which that ends the process.
    pub fn move_spare(&self, t: &TensorInfo) -> usize {
        let spare = if cfg!(target_os = "linux") && matches!(self.files[t.file].0.0, Bytes::Anon(_)) { 2 << 30 } else { 6 << 30 };
        if crate::memory::ram_guards_enabled() { spare.max((crate::memory::watchdog_floor_mb() as usize + 1024) << 20) } else { spare }
    }

    /// Copy the bytes of `t` to `dst`, where its reader keeps them from now on, and give back the RAM the file held
    /// for them: the page cache of a mapped file, or the anonymous pages of `--arena`, which become a mapping of the
    /// file again (Linux; elsewhere an anonymous tensor is an error). `bytes` still returns the same bytes after it.
    pub fn move_out(&self, t: &TensorInfo, dst: &mut [u8]) -> anyhow::Result<()> {
        use rayon::prelude::*;
        const PIECE: usize = 16 << 20;
        let (src, (path, off)) = (self.bytes(t), self.file_of(t));
        anyhow::ensure!(src.len() == dst.len(), "{}: {} bytes into {}", t.name, src.len(), dst.len());
        let f = std::fs::File::open(path)?;
        if matches!(self.files[t.file].0.0, Bytes::Anon(_)) {
            anyhow::ensure!(cfg!(target_os = "linux"), "no file mapping over anonymous memory here");
            dst.par_chunks_mut(PIECE).zip(src.par_chunks(PIECE)).for_each(|(d, s)| d.copy_from_slice(s));
            // `dst` holds the bytes already: a failure here only keeps RAM.
            #[cfg(target_os = "linux")]
            if let Err(e) = map_over(&f, src, off) { crate::say!("arena: {} keeps its RAM: {e}", t.name); }
            return Ok(());
        }
        // Reading the whole file ahead, now or after the load (`serve`), would bring these pages back.
        let mut st = self.preloads.lock().unwrap_or_else(|e| e.into_inner());
        st.handles.clear();
        st.deferred_files.clear();
        st.deferred_log = None;
        drop(st);
        dst.par_chunks_mut(PIECE).enumerate().try_for_each(|(i, d)| read_exact_at(&f, d, off + (i * PIECE) as u64))?;
        #[cfg(target_os = "linux")]
        {
            // `STRATA_MLOCK_EXPERTS` locked them, and the page cache keeps a page as long as a mapping holds it.
            let (a, e) = ((src.as_ptr() as usize).next_multiple_of(4096), (src.as_ptr() as usize + src.len()) & !4095);
            if e > a { crate::weights::munlock(a, e - a); crate::weights::drop_mapped(a, e - a); }
            drop_cache(&f, off, dst.len());
        }
        Ok(())
    }

    /// The mapped byte ranges of the routed-expert tensors: (file index, byte offset, length), page-aligned outward.
    /// `STRATA_MLOCK_EXPERTS` locks these (they are what a prompt streams; the rest of the file — dense weights, the
    /// n-gram table — reads through the page cache). Ranges are merged before they are returned, so overlapping or
    /// adjacent expert tensors share one range and every byte is locked once.
    pub fn expert_ranges(&self) -> Vec<(usize, usize, usize)> {
        let mut rs = Vec::new();
        for t in self.tensors.values() {
            if !is_expert(&t.name) { continue; }
            let Ok(ty) = GgmlType::from_u32(t.ty) else { continue };
            let n = ty.row_bytes(t.dims.first().copied().unwrap_or(0)) * t.dims.iter().skip(1).product::<u64>() as usize;
            if n == 0 { continue; }
            let (m, data_offset) = &self.files[t.file];
            let (start, end) = page_range(m.0.as_ptr() as usize + data_offset + t.offset as usize, n);
            rs.push((t.file, start, end - start));
        }
        merge_ranges(rs)
    }

    /// The bytes of each routed-expert tensor in the mapped files, for `HostPins::register`.
    pub fn expert_tensors(&self) -> Vec<&[u8]> {
        self.tensors.values().filter(|t| is_expert(&t.name)).filter_map(|t| {
            let ty = GgmlType::from_u32(t.ty).ok()?;
            let n = ty.row_bytes(t.dims.first().copied().unwrap_or(0)) * t.dims.iter().skip(1).product::<u64>() as usize;
            self.raw_bytes(t, n).ok().filter(|b| !b.is_empty())
        }).collect()
    }

    /// Locks the expert tensors' mapped pages (`mlock`), so memory pressure cannot reclaim them while a prompt streams
    /// them. Returns the bytes locked, or 0 when nothing was locked or a range failed, and then the ranges locked
    /// before it are released again; the locks last until the process exits. Best effort: a failure says a warning
    /// and returns, it does not abort the model load.
    pub fn mlock_experts(&self) -> usize {
        let ranges = self.expert_ranges();
        let mut locked = 0usize;
        for (i, &(file, start, len)) in ranges.iter().enumerate() {
            if crate::weights::mlock(start, len) != 0 {
                crate::say!("warning: expert pages: mlock of {} MB in file {file} (range {}/{}) failed: {}; the {} MB locked before it are released (STRATA_MLOCK_EXPERTS)",
                    len >> 20, i + 1, ranges.len(), std::io::Error::last_os_error(), locked >> 20);
                for &(_, s, n) in &ranges[..i] { crate::weights::munlock(s, n); }
                return 0;
            }
            locked += len;
        }
        if locked > 0 {
            self.experts_locked.store(true, std::sync::atomic::Ordering::Relaxed);
            crate::say!("expert pages: locked {} MB of {} ranges (STRATA_MLOCK_EXPERTS; mlocked pages are not evictable)",
                locked >> 20, ranges.len());
        }
        locked
    }

    /// Whether `mlock_experts` locked the expert pages. `STRATA_MLOCK_EXPERTS` alone does not say so: a model larger than
    /// RAM is not locked, and `mlock` can fail (`ulimit -l`).
    pub fn experts_locked(&self) -> bool { self.experts_locked.load(std::sync::atomic::Ordering::Relaxed) }

    /// A handle that keeps every shard's bytes mapped while it lives: a thread that reads the model's pages after the
    /// caller returns holds one, so dropping the model (or forgetting its owner) cannot unmap them under it.
    pub fn mapping(&self) -> Mapping { Mapping(self.files.iter().map(|(m, _)| m.0.clone()).collect()) }

    /// (address, length) of the files held in anonymous memory (`arena`): memory a backend may pin for its kernels.
    pub fn anon_spans(&self) -> Vec<(usize, usize)> {
        self.files.iter().filter_map(|(m, _)| match &m.0 { Bytes::Anon(a) => Some((a.as_ptr() as usize, a.len())), _ => None }).collect()
    }

    /// `general.architecture` of a model, from its first shard and without starting to read the file into the page
    /// cache: for a caller that only chooses which server gets the model.
    pub fn arch(path: &Path) -> Option<String> {
        Self::head(path).ok()?.meta.get("general.architecture")?.as_str().map(str::to_owned)
    }

    /// The first shard of a model, opened for its metadata and tensor list only: the file is not read into the page
    /// cache and the other shards are not opened. For a caller that asks what a file is (the model list, issue #211).
    pub fn head(path: &Path) -> anyhow::Result<Gguf> { Self::open_one(path, 0, false, MoeOptions::default()) }

    /// A standalone MTP draft head (`--mtp-model`): the nextn block of a model and none of its layers.
    pub fn is_mtp_head(&self) -> bool {
        self.tensors.keys().any(|k| k.contains(".nextn.eh_proj.")) && !self.tensors.keys().any(|k| k.starts_with("blk.0."))
    }

    fn open_one(path: &Path, file: usize, read: bool, moe: MoeOptions) -> anyhow::Result<Gguf> {
        let f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&f)? };
        // Expert rows are 2 MB apart in a file the page cache reads at random: huge pages save TLB misses.
        #[cfg(target_os = "linux")]
        if std::env::var_os("STRATA_HUGEPAGE").is_some() {
            let _ = mmap.advise(memmap2::Advice::HugePage);
        }
        let mut mmap = Map(Bytes::File(std::sync::Arc::new(mmap)), path.to_path_buf(), false, read);
        let mut c = Cur { b: &mmap.0, p: 0 };
        if c.take(4)? != b"GGUF" { bail!("{}: not a GGUF file", path.display()); }
        let ver = c.u32()?;
        if !(2..=3).contains(&ver) { bail!("unsupported GGUF version {ver}"); }
        let (nt, nkv) = (c.u64()?, c.u64()?);
        let mut meta = BTreeMap::new();
        for _ in 0..nkv {
            let k = c.str()?;
            let t = c.u32()?;
            meta.insert(k, c.val(t)?);
        }
        let mut tensors = BTreeMap::new();
        for _ in 0..nt {
            let name = c.str()?;
            let nd = c.u32()?;
            let dims = (0..nd).map(|_| c.u64()).collect::<anyhow::Result<Vec<_>>>()?;
            let (ty, offset) = (c.u32()?, c.u64()?);
            tensors.insert(name.clone(), TensorInfo { name, dims, ty, offset, file });
        }
        let align = usize::try_from(meta.get("general.alignment").and_then(Value::as_u64).unwrap_or(32))
            .context("GGUF alignment out of range")?;
        let data_offset = c.p.checked_next_multiple_of(align).context("invalid GGUF alignment")?;
        // A cut-off download keeps a valid header; catch it here, not as a slice panic in `bytes`.
        for t in tensors.values() {
            let Ok(ty) = GgmlType::from_u32(t.ty) else { continue };  // Weights::validate reports it
            let n = t.dims.iter().skip(1).try_fold(ty.row_bytes(t.dims.first().copied().unwrap_or(0)) as u64, |a, &d| a.checked_mul(d));
            if n.and_then(|n| n.checked_add(t.offset)).is_none_or(|e| e > (mmap.0.len() as u64).saturating_sub(data_offset as u64)) {
                bail!("{}: GGUF truncated (tensor {} lies past the end of the file; re-download it)", path.display(), t.name);
            }
        }
        // A file that holds only the Qwen3.8 Flash-Next n-gram table (27 GB, a few rows read a token, by `pread`) does
        // not count toward the model's size in RAM and is not preloaded into the page cache: with it, a model whose
        // weights fit was taken for one that does not (or had its experts pushed out of the page cache by the table),
        // so a later miss on an expert read it from the drive again (IQ3_XXS: CPU worker time a token down ~8%).
        // The budget is read once; read it before the preload or `--arena` fill RAM with this file, or a later check
        // (`STRATA_PRELOAD_PLE` with `STRATA_PRELOAD=1`, which skips `fits_ram`) counts the model twice.
        if read { crate::weights::ram_budget(); }
        let ple_only = Self::is_ple_only(&tensors);
        let use_arena = read && !ple_only && moe.arena && !moe.arena_moves && arena_wanted(mmap.0.len());
        let mut preload_state = PreloadState::default();
        if !ple_only {
            // When `--arena` copies the file into anonymous memory right below, count its bytes in `MAPPED` without
            // spawning background file-preload threads that would race `read_anon`'s `pread` + `POSIX_FADV_DONTNEED`.
            let want_read = read && !use_arena && !crate::weights::net_fs(path);
            if cfg!(target_os = "linux") && want_read && moe.defer_preload {
                // Count mapped bytes now so `fits_ram()` stays accurate; defer NVMe I/O until GPU upload finishes.
                crate::weights::preload_file(&mmap.0, path, false);
                if crate::weights::fits_ram() {
                    preload_state.deferred_files.push((path.to_path_buf(), mmap.0.len(), crate::weights::PreloadPermit::acquire()));
                }
            } else if let Some(h) = crate::weights::preload_file(&mmap.0, path, want_read) {
                preload_state.handles.push(h);
            }
            mmap.2 = true;
        }
        #[cfg(target_os = "linux")]
        if read { crate::weights::warn_compressed_fs(path); }
        if use_arena {
            mmap.0 = Bytes::Anon(std::sync::Arc::new(read_anon(&f, mmap.0.len(), path)?));
        }
        Ok(Gguf { moe, meta, tensors, files: vec![(mmap, data_offset)], ple_preload: None, experts_locked: false.into(), preloads: std::sync::Mutex::new(preload_state) })
    }

    pub fn get(&self, key: &str) -> anyhow::Result<&Value> {
        self.meta.get(key).with_context(|| format!("missing GGUF key {key}"))
    }

    /// Total size of the model's files and a hash of their headers and sizes: two machines that compare these run
    /// the same file without hashing gigabytes of weights.
    pub fn header_hash(&self) -> (u64, u64) {
        let (mut size, mut bytes) = (0u64, Vec::new());
        for (m, off) in &self.files {
            size += m.0.len() as u64;
            bytes.extend_from_slice(&m.0[..*off]);
            bytes.extend_from_slice(&(m.0.len() as u64).to_le_bytes());
        }
        (size, fnv1a64(&bytes))
    }

    /// Raw bytes of a tensor. Panics on an unsupported type; `Weights::validate` checks types first.
    pub fn bytes(&self, t: &TensorInfo) -> &[u8] {
        let ty = GgmlType::from_u32(t.ty).unwrap();
        let n = ty.row_bytes(t.dims[0]) * t.dims[1..].iter().product::<u64>() as usize;
        let (mmap, data_offset) = &self.files[t.file];
        let o = data_offset + t.offset as usize;
        &mmap.0[o..o + n]
    }

    /// Raw bytes for auxiliary metadata tensors whose GGML type is not in `GgmlType` (e.g. EAGLE3 `d2t` I32/I64).
    pub fn raw_bytes(&self, t: &TensorInfo, byte_len: usize) -> anyhow::Result<&[u8]> {
        let (mmap, data_offset) = &self.files[t.file];
        let o = data_offset.checked_add(usize::try_from(t.offset)?).context("GGUF tensor offset overflow")?;
        mmap.0.get(o..).and_then(|b| b.get(..byte_len)).context("GGUF tensor bytes out of range")
    }
}

/// Whether a tensor name is one of the routed experts' matrices (`expert_cache::MATS`, which names the same three).
fn is_expert(name: &str) -> bool {
    ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].iter().any(|s| name.ends_with(s))
}

/// System virtual-memory page size in bytes (`sysconf(_SC_PAGESIZE)` on Unix, `4096` fallback).
pub fn sys_page_size() -> usize {
    static PAGE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAGE.get_or_init(|| {
        #[cfg(unix)]
        {
            const SC_PAGESIZE: std::ffi::c_int = if cfg!(target_os = "macos") { 29 } else { 30 };
            unsafe extern "C" {
                fn sysconf(name: std::ffi::c_int) -> std::ffi::c_long;
            }
            let p = unsafe { sysconf(SC_PAGESIZE) };
            if p > 0 && (p as usize).is_power_of_two() {
                return p as usize;
            }
        }
        4096
    })
}

/// The page range `start..end` that covers `at..at + n`, rounded outward to `page`-byte boundaries (power of two).
fn page_range_with(at: usize, n: usize, page: usize) -> (usize, usize) {
    debug_assert!(page.is_power_of_two());
    let mask = page - 1;
    let start = at & !mask;
    let end = at.checked_add(n).and_then(|e| e.checked_add(mask)).map_or(usize::MAX & !mask, |e| e & !mask);
    (start, end)
}

/// The page range `start..end` that covers `at..at + n`, rounded outward to the OS page size.
pub(crate) fn page_range(at: usize, n: usize) -> (usize, usize) {
    page_range_with(at, n, sys_page_size())
}

/// Merges the (file, start, len) ranges that touch or overlap, sorted by file and start. Two expert tensors can share
/// a page (and so a range) and adjacent tensors leave no gap; locking overlapping ranges twice would count the shared
/// pages twice.
fn merge_ranges(mut rs: Vec<(usize, usize, usize)>) -> Vec<(usize, usize, usize)> {
    rs.sort_unstable();
    let mut out: Vec<(usize, usize, usize)> = Vec::with_capacity(rs.len());
    for (f, s, l) in rs {
        match out.last_mut() {
            Some((of, os, ol)) if *of == f && s <= *os + *ol => *ol = (*os + *ol).max(s + l) - *os,
            _ => out.push((f, s, l)),
        }
    }
    out
}


const GGUF_ALIGNMENT: usize = 32;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGML_TYPE_F32: u32 = 0;
const GGML_TYPE_Q4_0: u32 = 2;
const GGML_TYPE_Q8_0: u32 = 8;
const GGML_TYPE_I32: u32 = 26;
const GGML_TYPE_BF16: u32 = 30;

struct StTensor<'a> {
    shape: Vec<u64>,
    dtype: String,
    raw: &'a [u8],
}

fn parse_safetensors<'a>(mmap: &'a [u8], st_path: &Path) -> anyhow::Result<BTreeMap<String, StTensor<'a>>> {
    anyhow::ensure!(mmap.len() >= 8, "{}: safetensors file truncated", st_path.display());
    let hdr_len = usize::try_from(u64::from_le_bytes(mmap[0..8].try_into()?)).context("safetensors header length out of range")?;
    let data_off = 8usize.checked_add(hdr_len).context("safetensors header overflow")?;
    anyhow::ensure!(data_off <= mmap.len(), "{}: safetensors header past EOF", st_path.display());
    let hdr: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&mmap[8..data_off]).with_context(|| format!("parse safetensors header {}", st_path.display()))?;
    let mut tensors = BTreeMap::new();
    for (name, val) in hdr {
        if name == "__metadata__" { continue; }
        let obj = val.as_object().with_context(|| format!("tensor {name} entry is not an object"))?;
        let dtype = obj.get("dtype").and_then(|v| v.as_str()).with_context(|| format!("tensor {name} missing dtype"))?.to_string();
        let shape = obj.get("shape").and_then(|v| v.as_array()).with_context(|| format!("tensor {name} missing shape"))?
            .iter().map(|d| d.as_u64().context("bad tensor dim")).collect::<anyhow::Result<Vec<_>>>()?;
        let offs = obj.get("data_offsets").and_then(|v| v.as_array()).with_context(|| format!("tensor {name} missing data_offsets"))?;
        anyhow::ensure!(offs.len() == 2, "tensor {name}: expected 2 data_offsets");
        let start = usize::try_from(offs[0].as_u64().context("bad start offset")?)?;
        let end = usize::try_from(offs[1].as_u64().context("bad end offset")?)?;
        let raw = mmap.get(data_off + start..data_off + end).with_context(|| format!("tensor {name} offsets out of range"))?;
        tensors.insert(name, StTensor { shape, dtype, raw });
    }
    Ok(tensors)
}

/// A selector codebook stored vocabulary-major (`[vocab, rank]`) as a tensor of shape `[rank, vocab]`, which the row
/// quantizer then stores rank-major: one GGUF row a vocabulary entry. The conversion writes the file once, so the
/// bytes live for the process rather than borrowing the checkpoint's map.
fn swapped_rows<'a>(st: &StTensor<'a>, name: &str) -> anyhow::Result<StTensor<'static>> {
    let (r, c) = (st.shape[0] as usize, st.shape[1] as usize);
    let elem = match st.dtype.as_str() { "BF16" | "F16" => 2, "F32" => 4, dt => bail!("{name}: unsupported dtype {dt}") };
    anyhow::ensure!(st.raw.len() == r * c * elem, "{name}: {} bytes for {r}x{c} {elem}-byte elements", st.raw.len());
    let mut out = vec![0u8; st.raw.len()];
    for i in 0..r {
        for j in 0..c {
            let (src, dst) = (i * c * elem + j * elem, (j * r + i) * elem);
            out[dst..dst + elem].copy_from_slice(&st.raw[src..src + elem]);
        }
    }
    Ok(StTensor { shape: vec![st.shape[1], st.shape[0]], dtype: st.dtype.clone(), raw: Box::leak(out.into_boxed_slice()) })
}

/// Whether a selector codebook of safetensors shape `shape` has to be transposed so that one GGUF row is one
/// vocabulary entry over `rank`: `[vocab, rank]` is already that way, `[rank, vocab]` is not. The rank decides, not
/// which side is longer, so a square or small-vocabulary codebook is not guessed.
fn codebook_needs_transpose(shape: &[u64], rank: u64, name: &str) -> anyhow::Result<bool> {
    match shape {
        [_, r] if *r == rank => Ok(false),
        [r, _] if *r == rank => Ok(true),
        _ => bail!("{name}: shape {shape:?} has no side of the selector rank {rank}"),
    }
}

fn convert_st_tensor<'a>(st: &StTensor<'a>, name: &str, dst_ty: u32) -> anyhow::Result<std::borrow::Cow<'a, [u8]>> {
    use half::{bf16, f16};
    use rayon::prelude::*;
    use std::borrow::Cow;
    if dst_ty == GGML_TYPE_Q8_0 || dst_ty == GGML_TYPE_Q4_0 {
        let cols = *st.shape.last().context("tensor missing cols")? as usize;
        anyhow::ensure!(cols % 32 == 0, "{name}: Q8_0/Q4_0 requires cols % 32 == 0, got {cols}");
        let elem_bytes = match st.dtype.as_str() { "BF16" | "F16" => 2, "F32" => 4, dt => bail!("{name}: unsupported dtype {dt} for Q8_0/Q4_0") };
        let blk_in = 32 * elem_bytes;
        anyhow::ensure!(st.raw.len() % blk_in == 0, "{name}: raw byte length not a multiple of {blk_in}");
        let n_blocks = st.raw.len() / blk_in;
        let out_blk = if dst_ty == GGML_TYPE_Q4_0 { 18 } else { 34 };
        let mut out = vec![0u8; n_blocks * out_blk];
        out.par_chunks_exact_mut(out_blk).enumerate().for_each(|(bi, dst)| {
            let src = &st.raw[bi * blk_in..(bi + 1) * blk_in];
            let mut vals = [0f32; 32];
            let mut amax = 0f32;
            let mut max_v = 0f32;
            for j in 0..32 {
                let v = match st.dtype.as_str() {
                    "BF16" => bf16::from_le_bytes([src[2 * j], src[2 * j + 1]]).to_f32(),
                    "F16" => f16::from_le_bytes([src[2 * j], src[2 * j + 1]]).to_f32(),
                    _ => f32::from_le_bytes(src[4 * j..4 * j + 4].try_into().unwrap()),
                };
                vals[j] = v;
                let av = v.abs();
                if av > amax {
                    amax = av;
                    max_v = v;
                }
            }
            if dst_ty == GGML_TYPE_Q4_0 {
                let d = max_v / -8.0;
                let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
                dst[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
                for j in 0..16 {
                    let q0 = ((vals[j] * inv).round() as i32 + 8).clamp(0, 15) as u8;
                    let q1 = ((vals[j + 16] * inv).round() as i32 + 8).clamp(0, 15) as u8;
                    dst[2 + j] = q0 | (q1 << 4);
                }
            } else {
                let d = amax / 127.0;
                let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                dst[..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
                for j in 0..32 {
                    dst[2 + j] = (vals[j] * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                }
            }
        });
        return Ok(Cow::Owned(out));
    }
    Ok(match (dst_ty, st.dtype.as_str()) {
        (GGML_TYPE_BF16, "BF16") | (GGML_TYPE_F32, "F32") => Cow::Borrowed(st.raw),
        (GGML_TYPE_BF16, "F32") => Cow::Owned(
            st.raw.chunks_exact(4).flat_map(|b| bf16::from_f32(f32::from_le_bytes(b.try_into().unwrap())).to_le_bytes()).collect(),
        ),
        (GGML_TYPE_BF16, "F16") => Cow::Owned(
            st.raw.chunks_exact(2).flat_map(|b| bf16::from_f32(f16::from_le_bytes(b.try_into().unwrap()).to_f32()).to_le_bytes()).collect(),
        ),
        (GGML_TYPE_F32, "BF16") => Cow::Owned(
            st.raw.chunks_exact(2).flat_map(|b| bf16::from_le_bytes(b.try_into().unwrap()).to_f32().to_le_bytes()).collect(),
        ),
        (GGML_TYPE_F32, "F16") => Cow::Owned(
            st.raw.chunks_exact(2).flat_map(|b| f16::from_le_bytes(b.try_into().unwrap()).to_f32().to_le_bytes()).collect(),
        ),
        (_, dt) => bail!("{name}: unsupported dtype {dt} for GGUF target type {dst_ty}"),
    })
}

pub(crate) fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

pub(crate) fn push_gguf_kv(buf: &mut Vec<u8>, n: &mut u64, k: &str, ty: u32, payload: &[u8]) {
    push_gguf_str(buf, k);
    buf.extend_from_slice(&ty.to_le_bytes());
    buf.extend_from_slice(payload);
    *n += 1;
}

pub(crate) fn write_gguf_file(out_gguf: &Path, kvs: &[u8], nkv: u64, prepared: &[(String, Vec<u64>, u32, std::borrow::Cow<'_, [u8]>)]) -> anyhow::Result<()> {
    use std::io::{BufWriter, Write};
    let mut tensor_infos = Vec::new();
    let mut cur_off = 0usize;
    for (name, dims, ty, data) in prepared {
        cur_off = cur_off.next_multiple_of(GGUF_ALIGNMENT);
        push_gguf_str(&mut tensor_infos, name);
        tensor_infos.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims { tensor_infos.extend_from_slice(&d.to_le_bytes()); }
        tensor_infos.extend_from_slice(&ty.to_le_bytes());
        tensor_infos.extend_from_slice(&(cur_off as u64).to_le_bytes());
        cur_off += data.len();
    }
    let mut meta_block = Vec::with_capacity(24 + kvs.len() + tensor_infos.len());
    meta_block.extend_from_slice(b"GGUF");
    meta_block.extend_from_slice(&3u32.to_le_bytes());
    meta_block.extend_from_slice(&(prepared.len() as u64).to_le_bytes());
    meta_block.extend_from_slice(&nkv.to_le_bytes());
    meta_block.extend_from_slice(kvs);
    meta_block.extend_from_slice(&tensor_infos);
    let hdr_pad = (GGUF_ALIGNMENT - (meta_block.len() % GGUF_ALIGNMENT)) % GGUF_ALIGNMENT;

    if let Some(parent) = out_gguf.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_out = out_gguf.with_extension("gguf.tmp");
    {
        let f = std::fs::File::create(&tmp_out).with_context(|| format!("create {}", tmp_out.display()))?;
        let mut w = BufWriter::new(f);
        w.write_all(&meta_block)?;
        let zeros = [0u8; GGUF_ALIGNMENT];
        if hdr_pad > 0 { w.write_all(&zeros[..hdr_pad])?; }
        let mut written = 0usize;
        for (_, _, _, data) in prepared {
            let tpad = (GGUF_ALIGNMENT - (written % GGUF_ALIGNMENT)) % GGUF_ALIGNMENT;
            if tpad > 0 {
                w.write_all(&zeros[..tpad])?;
                written += tpad;
            }
            w.write_all(data)?;
            written += data.len();
        }
        w.flush()?;
    }
    std::fs::rename(&tmp_out, out_gguf).with_context(|| format!("rename {} -> {}", tmp_out.display(), out_gguf.display()))?;
    Ok(())
}

/// Returns true if `cfg_path` describes a `DFlashDraftModel` checkpoint.
pub fn is_dflash_config(cfg_path: &Path) -> bool {
    let Ok(s) = std::fs::read_to_string(cfg_path) else { return false };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) else { return false };
    v.get("dflash_config").is_some()
        || v.get("architectures").and_then(|a| a.as_array()).is_some_and(|a| a.iter().any(|x| x.as_str() == Some("DFlashDraftModel")))
}

/// Convert a HuggingFace EAGLE3 `.safetensors` checkpoint + `config.json` into a GGUF v3 draft model.
///
/// Mirrors `tools/convert_eagle3_to_gguf.py` natively in Rust: 2D linear weights stay in BF16 (or convert from
/// F32/F16), 1D RMS norms convert to F32, NeoX RoPE is preserved (`eagle3.rope.neox = true`), and `d2t` relative
/// offsets are stored as absolute target vocabulary IDs (`I32`).
pub fn convert_safetensors_eagle3_to_gguf(
    st_path: &Path,
    cfg_path: &Path,
    out_gguf: &Path,
    target_layers_default: usize,
) -> anyhow::Result<()> {
    use std::borrow::Cow;

    const TENSOR_MAP: [(&str, &str, u32); 13] = [
        ("fc.weight", "fc.weight", GGML_TYPE_BF16),
        ("midlayer.input_layernorm.weight", "blk.0.attn_norm.weight", GGML_TYPE_F32),
        ("midlayer.hidden_norm.weight", "blk.0.attn_norm_2.weight", GGML_TYPE_F32),
        ("midlayer.self_attn.q_proj.weight", "blk.0.attn_q.weight", GGML_TYPE_BF16),
        ("midlayer.self_attn.k_proj.weight", "blk.0.attn_k.weight", GGML_TYPE_BF16),
        ("midlayer.self_attn.v_proj.weight", "blk.0.attn_v.weight", GGML_TYPE_BF16),
        ("midlayer.self_attn.o_proj.weight", "blk.0.attn_output.weight", GGML_TYPE_BF16),
        ("midlayer.post_attention_layernorm.weight", "blk.0.ffn_norm.weight", GGML_TYPE_F32),
        ("midlayer.mlp.gate_proj.weight", "blk.0.ffn_gate.weight", GGML_TYPE_BF16),
        ("midlayer.mlp.up_proj.weight", "blk.0.ffn_up.weight", GGML_TYPE_BF16),
        ("midlayer.mlp.down_proj.weight", "blk.0.ffn_down.weight", GGML_TYPE_BF16),
        ("norm.weight", "output_norm.weight", GGML_TYPE_F32),
        ("lm_head.weight", "output.weight", GGML_TYPE_BF16),
    ];

    let cfg_str = std::fs::read_to_string(cfg_path).with_context(|| format!("read {}", cfg_path.display()))?;
    let cfg: serde_json::Value = serde_json::from_str(&cfg_str).with_context(|| format!("parse {}", cfg_path.display()))?;
    let layer_cfg = cfg.get("transformer_layer_config").unwrap_or(&cfg);

    let req_u64 = |k: &str| -> anyhow::Result<u64> {
        layer_cfg.get(k).or_else(|| cfg.get(k)).and_then(|v| v.as_u64())
            .with_context(|| format!("{}: missing integer key {k}", cfg_path.display()))
    };
    let n_embd = req_u64("hidden_size")? as u32;
    let n_ff = req_u64("intermediate_size")? as u32;
    let n_head = req_u64("num_attention_heads")? as u32;
    let n_head_kv = req_u64("num_key_value_heads")? as u32;
    let head_dim = layer_cfg.get("head_dim").or_else(|| cfg.get("head_dim")).and_then(|v| v.as_u64()).map(|v| v as u32).unwrap_or_else(|| n_embd / n_head.max(1));
    let eps = layer_cfg.get("rms_norm_eps").or_else(|| cfg.get("rms_norm_eps")).and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32;
    let rope_theta = layer_cfg.get("rope_theta").or_else(|| cfg.get("rope_theta")).and_then(|v| v.as_f64()).unwrap_or(1_000_000.0) as f32;
    let norm_before_residual = cfg.get("norm_before_residual").and_then(|v| v.as_bool()).unwrap_or(false);

    let st_file = std::fs::File::open(st_path).with_context(|| format!("open {}", st_path.display()))?;
    let mmap = unsafe { Mmap::map(&st_file)? };
    let tensors = parse_safetensors(&mmap, st_path)?;

    let draft_vocab = cfg.get("draft_vocab_size").and_then(|v| v.as_u64()).map(|v| v as usize)
        .or_else(|| tensors.get("d2t").and_then(|t| t.shape.first().copied()).map(|v| v as usize))
        .unwrap_or(32000);
    let extract_layers: Vec<i32> = match cfg.get("eagle_aux_hidden_state_layer_ids").and_then(|v| v.as_array()) {
        Some(arr) if !arr.is_empty() => arr.iter().map(|v| v.as_i64().map(|x| x as i32).context("bad extract layer")).collect::<anyhow::Result<_>>()?,
        _ => {
            let n = target_layers_default as i32;
            vec![2, n / 2, (n - 3).max(0)]
        }
    };
    anyhow::ensure!(extract_layers.len() == 3, "expected 3 EAGLE3 extract_layers, got {extract_layers:?}");

    let mut prepared: Vec<(String, Vec<u64>, u32, Cow<'_, [u8]>)> = Vec::with_capacity(TENSOR_MAP.len() + 1);
    for &(hf_name, gguf_name, dst_ty) in &TENSOR_MAP {
        let st = tensors.get(hf_name)
            .or_else(|| hf_name.strip_prefix("midlayer.").and_then(|rest| tensors.get(&format!("layers.0.{rest}"))))
            .with_context(|| format!("{}: missing EAGLE3 tensor {hf_name}", st_path.display()))?;
        let gguf_dims: Vec<u64> = st.shape.iter().copied().rev().collect();
        prepared.push((gguf_name.to_string(), gguf_dims, dst_ty, convert_st_tensor(st, hf_name, dst_ty)?));
    }

    let d2t = tensors.get("d2t").with_context(|| format!("{}: missing EAGLE3 d2t tensor", st_path.display()))?;
    anyhow::ensure!(d2t.shape.len() == 1 && d2t.shape[0] as usize == draft_vocab, "unexpected d2t shape {:?} (draft_vocab={draft_vocab})", d2t.shape);
    let abs_d2t: Vec<u8> = match d2t.dtype.as_str() {
        "I64" => d2t.raw.chunks_exact(8).enumerate().flat_map(|(i, b)| ((i as i64 + i64::from_le_bytes(b.try_into().unwrap())) as i32).to_le_bytes()).collect(),
        "I32" => d2t.raw.chunks_exact(4).enumerate().flat_map(|(i, b)| (i as i32 + i32::from_le_bytes(b.try_into().unwrap())).to_le_bytes()).collect(),
        dt => bail!("unexpected d2t dtype {dt}"),
    };
    prepared.push(("d2t".to_string(), vec![draft_vocab as u64], GGML_TYPE_I32, Cow::Owned(abs_d2t)));

    let mut kvs = Vec::new();
    let mut nkv = 0u64;
    let push_s = |buf: &mut Vec<u8>, n: &mut u64, k: &str, v: &str| { let mut p = Vec::new(); push_gguf_str(&mut p, v); push_gguf_kv(buf, n, k, GGUF_TYPE_STRING, &p); };
    let push_u = |buf: &mut Vec<u8>, n: &mut u64, k: &str, v: u32| push_gguf_kv(buf, n, k, GGUF_TYPE_UINT32, &v.to_le_bytes());
    let push_f = |buf: &mut Vec<u8>, n: &mut u64, k: &str, v: f32| push_gguf_kv(buf, n, k, GGUF_TYPE_FLOAT32, &v.to_le_bytes());
    let push_b = |buf: &mut Vec<u8>, n: &mut u64, k: &str, v: bool| push_gguf_kv(buf, n, k, GGUF_TYPE_BOOL, &[u8::from(v)]);

    push_s(&mut kvs, &mut nkv, "general.architecture", "eagle3");
    push_u(&mut kvs, &mut nkv, "general.alignment", GGUF_ALIGNMENT as u32);
    push_u(&mut kvs, &mut nkv, "eagle3.block_count", 1);
    push_u(&mut kvs, &mut nkv, "eagle3.embedding_length", n_embd);
    push_u(&mut kvs, &mut nkv, "eagle3.feed_forward_length", n_ff);
    push_u(&mut kvs, &mut nkv, "eagle3.attention.head_count", n_head);
    push_u(&mut kvs, &mut nkv, "eagle3.attention.head_count_kv", n_head_kv);
    push_u(&mut kvs, &mut nkv, "eagle3.attention.key_length", head_dim);
    push_f(&mut kvs, &mut nkv, "eagle3.attention.layer_norm_rms_epsilon", eps);
    push_u(&mut kvs, &mut nkv, "eagle3.rope.dimension_count", head_dim);
    push_f(&mut kvs, &mut nkv, "eagle3.rope.freq_base", rope_theta);
    push_b(&mut kvs, &mut nkv, "eagle3.rope.neox", true);
    push_b(&mut kvs, &mut nkv, "eagle3.norm_before_residual", norm_before_residual);
    let mut tl_payload = Vec::with_capacity(12 + extract_layers.len() * 4);
    tl_payload.extend_from_slice(&GGUF_TYPE_INT32.to_le_bytes());
    tl_payload.extend_from_slice(&(extract_layers.len() as u64).to_le_bytes());
    for &v in &extract_layers { tl_payload.extend_from_slice(&v.to_le_bytes()); }
    push_gguf_kv(&mut kvs, &mut nkv, "eagle3.target_layers", GGUF_TYPE_ARRAY, &tl_payload);

    write_gguf_file(out_gguf, &kvs, nkv, &prepared)?;
    crate::say!(
        "converted EAGLE3 safetensors -> {} ({:.1} MiB, extract_layers={extract_layers:?}, heads={n_head}x{head_dim}, kv={n_head_kv}, ff={n_ff}, draft_vocab={draft_vocab})",
        out_gguf.display(),
        std::fs::metadata(out_gguf).map(|m| m.len() as f64 / 1048576.0).unwrap_or(0.0),
    );
    Ok(())
}

/// Convert a HuggingFace `DFlashDraftModel` `.safetensors` checkpoint + `config.json` into a Q8_0 GGUF v3 file.
///
/// 2D projections (`fc.weight`, per-layer `q/k/v/o_proj` and `gate/up/down_proj`) are quantized to `Q8_0` (`cols % 32 == 0`)
/// so the 6-layer block-diffusion model runs directly on `16x16x16` INT8 tensor cores (`gemmi_16` / `gemmi_s_16`),
/// while 1D RMS norms and `q/k_norm` weights are converted to `F32`.
pub fn convert_safetensors_dflash_to_gguf(
    st_path: &Path,
    cfg_path: &Path,
    out_gguf: &Path,
    target_layers_default: usize,
) -> anyhow::Result<()> {
    use std::borrow::Cow;

    let cfg_str = std::fs::read_to_string(cfg_path).with_context(|| format!("read {}", cfg_path.display()))?;
    let cfg: serde_json::Value = serde_json::from_str(&cfg_str).with_context(|| format!("parse {}", cfg_path.display()))?;
    let df_cfg = cfg.get("dflash_config").unwrap_or(&cfg);
    let req_u64 = |k: &str| -> anyhow::Result<u64> {
        cfg.get(k).and_then(|v| v.as_u64()).with_context(|| format!("{}: missing integer key {k}", cfg_path.display()))
    };
    let n_layer = req_u64("num_hidden_layers")? as u32;
    let n_embd = req_u64("hidden_size")? as u32;
    let n_ff = req_u64("intermediate_size")? as u32;
    let n_head = req_u64("num_attention_heads")? as u32;
    let n_head_kv = req_u64("num_key_value_heads")? as u32;
    let head_dim = cfg.get("head_dim").and_then(|v| v.as_u64()).map(|v| v as u32).unwrap_or_else(|| n_embd / n_head.max(1));
    let n_rot = cfg.get("rope_dimension_count").and_then(|v| v.as_u64()).map(|v| v as u32).unwrap_or(head_dim);
    let eps = cfg.get("rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32;
    let rope_theta = cfg.get("rope_parameters").and_then(|r| r.get("rope_theta")).or_else(|| cfg.get("rope_theta")).and_then(|v| v.as_f64()).unwrap_or(10_000_000.0) as f32;
    let sliding_window = cfg.get("sliding_window").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let block_size = df_cfg.get("block_size").or_else(|| cfg.get("block_size")).and_then(|v| v.as_u64()).unwrap_or(16) as u32;
    let mask_token_id = df_cfg.get("mask_token_id").or_else(|| cfg.get("mask_token_id")).and_then(|v| v.as_u64()).context("missing dflash_config.mask_token_id")? as u32;
    let input_embedding_scale = df_cfg.get("input_embedding_scale").or_else(|| cfg.get("input_embedding_scale")).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let output_multiplier = df_cfg.get("output_multiplier").or_else(|| cfg.get("output_multiplier")).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let conv_kernel_size = df_cfg.get("conv_kernel_size").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let conv_group_size = df_cfg.get("conv_group_size").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let selector_rank = df_cfg.get("selector_rank").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let selector_top_k = df_cfg.get("selector_top_k").and_then(|v| v.as_u64()).unwrap_or(0) as u32;

    let n_tgt = cfg.get("num_target_layers").and_then(|v| v.as_u64()).unwrap_or(target_layers_default as u64) as usize;
    let target_layers: Vec<i32> = match df_cfg.get("target_layer_ids").and_then(|v| v.as_array()) {
        Some(arr) if !arr.is_empty() => arr.iter().map(|v| v.as_i64().map(|x| x as i32).context("bad target_layer_ids")).collect::<anyhow::Result<_>>()?,
        _ => if n_layer == 1 { vec![(n_tgt / 2) as i32] } else {
            let (s, e) = (1usize, n_tgt.saturating_sub(3));
            (0..n_layer as usize).map(|i| (((s + (i * (e - s)) / (n_layer as usize - 1).max(1)) as f64).round()) as i32).collect()
        }
    };
    let layer_swa: Vec<u32> = match cfg.get("layer_types").and_then(|v| v.as_array()) {
        Some(arr) if arr.len() >= n_layer as usize => arr[..n_layer as usize].iter().map(|v| u32::from(v.as_str() == Some("sliding_attention"))).collect(),
        _ => vec![0; n_layer as usize],
    };

    let st_file = std::fs::File::open(st_path).with_context(|| format!("open {}", st_path.display()))?;
    let mmap = unsafe { Mmap::map(&st_file)? };
    let tensors = parse_safetensors(&mmap, st_path)?;

    let use_q4 = out_gguf.file_name().and_then(|s| s.to_str()).is_some_and(|s| s.contains("q4_0"))
        || std::env::var_os("STRATA_DFLASH_Q4").is_some_and(|v| v != "0");
    let blk_ty = if use_q4 { GGML_TYPE_Q4_0 } else { GGML_TYPE_Q8_0 };
    let mut prepared: Vec<(String, Vec<u64>, u32, Cow<'_, [u8]>)> = Vec::with_capacity(3 + 10 * n_layer as usize);
    let mut push_t = |hf_name: &str, gguf_name: String, dst_ty: u32| -> anyhow::Result<()> {
        let st = tensors.get(hf_name).with_context(|| format!("{}: missing DFlash tensor {hf_name}", st_path.display()))?;
        let gguf_dims: Vec<u64> = st.shape.iter().copied().rev().collect();
        // The loader reads one vocabulary entry as one GGUF row over the rank. The incoai DFlash2 checkpoints store
        // the codebooks that way (`[vocab, rank]`); one stored `[rank, vocab]` is transposed.
        let codebook_swapped = hf_name.ends_with("_codebook") && codebook_needs_transpose(&st.shape, selector_rank as u64, hf_name)?;
        let gguf_dims: Vec<u64> = if codebook_swapped { st.shape.clone() } else { gguf_dims };
        let cols = *gguf_dims.first().unwrap_or(&0) as usize;
        let ty = if matches!(dst_ty, GGML_TYPE_Q8_0 | GGML_TYPE_Q4_0) && cols % 32 != 0 { GGML_TYPE_BF16 } else { dst_ty };
        let data = if codebook_swapped {
            // Transpose first, then quantize: the quantizer's row is then the rank, as `gguf_dims` says.
            let t = swapped_rows(st, hf_name)?;
            convert_st_tensor(&t, hf_name, ty)?
        } else { convert_st_tensor(st, hf_name, ty)? };
        prepared.push((gguf_name, gguf_dims, ty, data));
        Ok(())
    };
    push_t("fc.weight", "dflash.fc.weight".into(), GGML_TYPE_Q8_0)?;
    push_t("hidden_norm.weight", "dflash.hidden_norm.weight".into(), GGML_TYPE_F32)?;
    push_t("norm.weight", "dflash.norm.weight".into(), GGML_TYPE_F32)?;
    for il in 0..n_layer {
        push_t(&format!("layers.{il}.input_layernorm.weight"), format!("dflash.blk.{il}.attn_norm.weight"), GGML_TYPE_F32)?;
        push_t(&format!("layers.{il}.post_attention_layernorm.weight"), format!("dflash.blk.{il}.ffn_norm.weight"), GGML_TYPE_F32)?;
        push_t(&format!("layers.{il}.self_attn.q_norm.weight"), format!("dflash.blk.{il}.attn_q_norm.weight"), GGML_TYPE_F32)?;
        push_t(&format!("layers.{il}.self_attn.k_norm.weight"), format!("dflash.blk.{il}.attn_k_norm.weight"), GGML_TYPE_F32)?;
        push_t(&format!("layers.{il}.self_attn.q_proj.weight"), format!("dflash.blk.{il}.attn_q.weight"), blk_ty)?;
        push_t(&format!("layers.{il}.self_attn.k_proj.weight"), format!("dflash.blk.{il}.attn_k.weight"), blk_ty)?;
        push_t(&format!("layers.{il}.self_attn.v_proj.weight"), format!("dflash.blk.{il}.attn_v.weight"), blk_ty)?;
        push_t(&format!("layers.{il}.self_attn.o_proj.weight"), format!("dflash.blk.{il}.attn_output.weight"), blk_ty)?;
        push_t(&format!("layers.{il}.mlp.gate_proj.weight"), format!("dflash.blk.{il}.ffn_gate.weight"), blk_ty)?;
        push_t(&format!("layers.{il}.mlp.up_proj.weight"), format!("dflash.blk.{il}.ffn_up.weight"), blk_ty)?;
        push_t(&format!("layers.{il}.mlp.down_proj.weight"), format!("dflash.blk.{il}.ffn_down.weight"), blk_ty)?;
        if conv_kernel_size > 0 {
            push_t(&format!("layers.{il}.attention_conv.base_kernel"), format!("dflash.blk.{il}.attn_conv_base.weight"), GGML_TYPE_F32)?;
            push_t(&format!("layers.{il}.attention_conv.kernel_projection.weight"), format!("dflash.blk.{il}.attn_conv_proj.weight"), blk_ty)?;
            push_t(&format!("layers.{il}.mlp_conv.base_kernel"), format!("dflash.blk.{il}.mlp_conv_base.weight"), GGML_TYPE_F32)?;
            push_t(&format!("layers.{il}.mlp_conv.kernel_projection.weight"), format!("dflash.blk.{il}.mlp_conv_proj.weight"), blk_ty)?;
        }
    }
    if selector_rank > 0 {
        push_t("candidate_selector.hidden_projection.weight", "dflash.selector.hidden_proj.weight".into(), GGML_TYPE_Q8_0)?;
        push_t("candidate_selector.predecessor_codebook", "dflash.selector.pred_codebook.weight".into(), GGML_TYPE_Q8_0)?;
        push_t("candidate_selector.successor_codebook", "dflash.selector.succ_codebook.weight".into(), GGML_TYPE_Q8_0)?;
    }

    let mut kvs = Vec::new();
    let mut nkv = 0u64;
    let push_s = |buf: &mut Vec<u8>, n: &mut u64, k: &str, v: &str| { let mut p = Vec::new(); push_gguf_str(&mut p, v); push_gguf_kv(buf, n, k, GGUF_TYPE_STRING, &p); };
    let push_u = |buf: &mut Vec<u8>, n: &mut u64, k: &str, v: u32| push_gguf_kv(buf, n, k, GGUF_TYPE_UINT32, &v.to_le_bytes());
    let push_f = |buf: &mut Vec<u8>, n: &mut u64, k: &str, v: f32| push_gguf_kv(buf, n, k, GGUF_TYPE_FLOAT32, &v.to_le_bytes());

    push_s(&mut kvs, &mut nkv, "general.architecture", "dflash");
    push_u(&mut kvs, &mut nkv, "general.alignment", GGUF_ALIGNMENT as u32);
    push_u(&mut kvs, &mut nkv, "dflash.block_count", n_layer);
    push_u(&mut kvs, &mut nkv, "dflash.block_size", block_size);
    push_u(&mut kvs, &mut nkv, "dflash.mask_token_id", mask_token_id);
    push_u(&mut kvs, &mut nkv, "dflash.embedding_length", n_embd);
    push_u(&mut kvs, &mut nkv, "dflash.feed_forward_length", n_ff);
    push_u(&mut kvs, &mut nkv, "dflash.attention.head_count", n_head);
    push_u(&mut kvs, &mut nkv, "dflash.attention.head_count_kv", n_head_kv);
    push_u(&mut kvs, &mut nkv, "dflash.attention.key_length", head_dim);
    push_f(&mut kvs, &mut nkv, "dflash.attention.layer_norm_rms_epsilon", eps);
    push_u(&mut kvs, &mut nkv, "dflash.attention.sliding_window", sliding_window);
    push_u(&mut kvs, &mut nkv, "dflash.rope.dimension_count", n_rot);
    push_f(&mut kvs, &mut nkv, "dflash.rope.freq_base", rope_theta);
    push_f(&mut kvs, &mut nkv, "dflash.input_embedding_scale", input_embedding_scale);
    push_f(&mut kvs, &mut nkv, "dflash.output_multiplier", output_multiplier);
    if conv_kernel_size > 0 {
        push_u(&mut kvs, &mut nkv, "dflash.conv_kernel_size", conv_kernel_size);
        push_u(&mut kvs, &mut nkv, "dflash.conv_group_size", conv_group_size);
    }
    if selector_rank > 0 {
        push_u(&mut kvs, &mut nkv, "dflash.selector_rank", selector_rank);
        push_u(&mut kvs, &mut nkv, "dflash.selector_top_k", selector_top_k);
    }
    let mut tl_payload = Vec::with_capacity(12 + target_layers.len() * 4);
    tl_payload.extend_from_slice(&GGUF_TYPE_INT32.to_le_bytes());
    tl_payload.extend_from_slice(&(target_layers.len() as u64).to_le_bytes());
    for &v in &target_layers { tl_payload.extend_from_slice(&v.to_le_bytes()); }
    push_gguf_kv(&mut kvs, &mut nkv, "dflash.target_layers", GGUF_TYPE_ARRAY, &tl_payload);
    let mut sw_payload = Vec::with_capacity(12 + layer_swa.len() * 4);
    sw_payload.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
    sw_payload.extend_from_slice(&(layer_swa.len() as u64).to_le_bytes());
    for &v in &layer_swa { sw_payload.extend_from_slice(&v.to_le_bytes()); }
    push_gguf_kv(&mut kvs, &mut nkv, "dflash.attention.sliding_window_pattern", GGUF_TYPE_ARRAY, &sw_payload);

    write_gguf_file(out_gguf, &kvs, nkv, &prepared)?;
    crate::say!(
        "converted DFlash safetensors -> {} ({:.1} MiB, layers={n_layer}, block={block_size}, mask={mask_token_id}, target_layers={target_layers:?}, heads={n_head}x{head_dim}, kv={n_head_kv}, ff={n_ff}, Q8_0)",
        out_gguf.display(),
        std::fs::metadata(out_gguf).map(|m| m.len() as f64 / 1048576.0).unwrap_or(0.0),
    );
    Ok(())
}

/// Whether the file fits in anonymous memory with 6 GiB to spare. Anonymous memory can be pinned for the GPU, which then reads some missed
/// experts over PCIe beside the CPU (`GpuModel` host share); a mapped file cannot (CUDA refuses file pages).
fn arena_wanted(len: usize) -> bool {
    let free = crate::memory::available_ram().unwrap_or(0) as usize;
    if free < len + (6 << 30) {
        crate::say!("arena: {} MB do not fit in the {} MB of free RAM with 6 GB to spare: the file stays mapped", len >> 20, free >> 20);
        return false;
    }
    true
}

/// Free RAM headroom kept when `STRATA_PRELOAD_PLE=1` warms a separate PLE shard into the evictable page cache.
const PLE_PRELOAD_MARGIN: u64 = 4 << 30;

/// Whether the mapped model (`mapped` bytes) plus a separate PLE shard (`len` bytes) fit in `budget` bytes of RAM
/// with `PLE_PRELOAD_MARGIN` to spare.
fn preload_ple_fits(mapped: u64, len: u64, budget: u64) -> bool {
    mapped
        .checked_add(len)
        .and_then(|n| n.checked_add(PLE_PRELOAD_MARGIN))
        .is_some_and(|need| budget >= need)
}

/// Pure gating predicate for `STRATA_PRELOAD_PLE`: enabled, local FS, and whole model + PLE shard fit in RAM budget.
fn preload_ple_should_start(enabled: bool, on_net_fs: bool, mapped: u64, len: u64, budget: u64) -> bool {
    enabled && !on_net_fs && preload_ple_fits(mapped, len, budget)
}

/// FNV-1a, 64-bit: a stable hash (the std hasher is not stable across versions).
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    fnv1a64_iter(bytes.iter().copied())
}

pub(crate) fn fnv1a64_iter(bytes: impl Iterator<Item = u8>) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[cfg(test)]
thread_local! {
    static THREAD_PLE_PRELOADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn preload_ple_enabled(rows: Option<PleRows>) -> bool {
    match rows {
        Some(r) => r == PleRows::Ram,
        None => std::env::var_os("STRATA_PRELOAD_PLE").is_some_and(|v| !v.is_empty() && v != "0"),
    }
}

// Warm the existing Windows view without a second file reader. Limit each
// request so unload and memory pressure can stop a large preload early.
#[cfg(any(windows, test))]
fn warm_ple_view(view: &[u8], cancel: &std::sync::atomic::AtomicBool, mut available: impl FnMut() -> Option<u64>,
                 mut warm: impl FnMut(&[u8])) {
    // The startup budget predates GPU upload. Recheck live headroom for
    // the remaining bytes without counting the resident arena twice.
    let mut remaining = view.len() as u64;
    for chunk in view.chunks(16 << 20) {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) { return; }
        if !preload_ple_fits(0, remaining, available().unwrap_or(0)) {
            crate::say!("PLE preload stopped to preserve 4 GiB of RAM, remaining rows load on demand");
            return;
        }
        warm(chunk);
        remaining -= chunk.len() as u64;
    }
}

/// `--ple-rows ram` or `STRATA_PRELOAD_PLE=1`: opt-in sequential background read of a separate PLE shard into the evictable OS page cache
/// (zero anonymous lock) only when the whole mapped model plus the PLE shard fit in the host RAM budget with 4 GiB
/// to spare (otherwise PLE pages evict host-side experts from the page cache). Signalled to stop non-blockingly on drop.
fn preload_ple_page_cache(m: &Map, rows: Option<PleRows>) -> Option<PlePreload> {
    let (path, len) = (m.1.as_path(), m.0.len());
    let enabled = preload_ple_enabled(rows);
    if !enabled {
        return None;
    }
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("the PLE shard");
    let on_net_fs = crate::weights::is_net_fs(path);
    if on_net_fs {
        crate::say!("`--ple-rows ram`: {name} is on a network file system, not read in");
        return None;
    }
    let mapped = crate::weights::mapped_bytes();
    let budget = crate::weights::ram_budget().unwrap_or(0);
    if !preload_ple_should_start(enabled, on_net_fs, mapped, len as u64, budget) {
        crate::say!(
            "`--ple-rows ram`: {} MB model + {} MB of {name} do not fit in the {} MB RAM budget with 4 GB to spare, not read in",
            mapped >> 20, len >> 20, budget >> 20,
        );
        return None;
    }
    #[cfg(windows)]
    let view = m.0.clone();
    #[cfg(not(windows))]
    let owned = path.to_path_buf();
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cancel_bg = std::sync::Arc::clone(&cancel);
    let th = match std::thread::Builder::new().name("strata-ple-preload".into()).spawn(move || {
        #[cfg(windows)]
        warm_ple_view(&view, &cancel_bg, crate::memory::available_ram, |chunk| {
            crate::weights::will_need(chunk.as_ptr() as usize, chunk.len());
        });
        #[cfg(not(windows))]
        {
            use std::io::Read;
            let Ok(mut f) = std::fs::File::open(&owned) else { return };
            let mut buf = vec![0u8; (1 << 20).min(len.max(4096))];
            while !cancel_bg.load(std::sync::atomic::Ordering::Relaxed) {
                match f.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {}
                }
            }
        }
    }) {
        Ok(th) => th,
        Err(e) => {
            crate::say!("`--ple-rows ram`: failed to spawn background reader for {name}: {e}");
            return None;
        }
    };
    crate::say!("reading {} MB of {name} into the page cache in the background (`--ple-rows ram`)", len >> 20);
    #[cfg(test)]
    THREAD_PLE_PRELOADS.with(|c| c.set(c.get() + 1));
    #[cfg(not(test))]
    let _ = th;
    Some(PlePreload {
        cancel,
        #[cfg(test)]
        th: Some(th),
    })
}

fn read_exact_at(f: &std::fs::File, dst: &mut [u8], off: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        f.read_exact_at(dst, off)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let (mut dst, mut off) = (dst, off);
        while !dst.is_empty() {
            match f.seek_read(dst, off) {
                Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => {
                    dst = &mut dst[n..];
                    off += n as u64;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (f, dst, off);
        Err(std::io::ErrorKind::Unsupported.into())
    }
}

/// `n` bytes of `f` from `off` leave the page cache (POSIX_FADV_DONTNEED).
#[cfg(target_os = "linux")]
fn drop_cache(f: &std::fs::File, off: u64, n: usize) {
    unsafe extern "C" { fn posix_fadvise(fd: i32, off: i64, len: i64, advice: i32) -> i32; }
    use std::os::fd::AsRawFd;
    unsafe { posix_fadvise(f.as_raw_fd(), off as i64, n as i64, 4) };
}

/// The whole pages inside `b`, anonymous memory that holds the bytes of `f` from `off` on, become a read-only mapping
/// of the file: the same bytes at the same addresses, and their RAM is free.
#[cfg(target_os = "linux")]
fn map_over(f: &std::fs::File, b: &[u8], off: u64) -> std::io::Result<()> {
    unsafe extern "C" {
        fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut std::ffi::c_void;
    }
    use std::os::fd::AsRawFd;
    const PAGE: usize = 4096;
    let a = b.as_ptr() as usize;
    let (pa, pb) = (a.next_multiple_of(PAGE), (a + b.len()) & !(PAGE - 1));
    if pb <= pa { return Ok(()); }
    const READ: i32 = 1;
    const PRIVATE_FIXED: i32 = 0x02 | 0x10;
    let r = unsafe { mmap(pa as *mut _, pb - pa, READ, PRIVATE_FIXED, f.as_raw_fd(), (off + (pa - a) as u64) as i64) };
    if r as usize == pa { Ok(()) } else { Err(std::io::Error::last_os_error()) }
}

/// The file in anonymous memory, read by one thread a CPU in 64 MB pieces; each piece then leaves the page cache, so
/// the file is not held twice.
fn read_anon(f: &std::fs::File, len: usize, path: &Path) -> anyhow::Result<memmap2::MmapMut> {
    let t = std::time::Instant::now();
    let mut m = memmap2::MmapMut::map_anon(len)?;
    #[cfg(target_os = "linux")]
    let _ = m.advise(memmap2::Advice::HugePage);
    const PIECE: usize = 64 << 20;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let base = m.as_mut_ptr() as usize;
    let k = std::thread::available_parallelism().map_or(4, |k| k.get()).min(16);
    std::thread::scope(|s| -> anyhow::Result<()> {
        let hs: Vec<_> = (0..k).map(|_| s.spawn(|| -> anyhow::Result<()> {
            loop {
                let a = next.fetch_add(PIECE, std::sync::atomic::Ordering::Relaxed);
                if a >= len { return Ok(()); }
                let n = PIECE.min(len - a);
                let dst = unsafe { std::slice::from_raw_parts_mut((base + a) as *mut u8, n) };
                read_exact_at(f, dst, a as u64)?;
                #[cfg(target_os = "linux")]
                drop_cache(f, a as u64, n);
            }
        })).collect();
        for h in hs { h.join().map_err(|_| anyhow::anyhow!("arena reader panicked"))??; }
        Ok(())
    })?;
    crate::say!("arena: {} MB of {} in anonymous memory in {:.1} s", len >> 20, path.file_name().and_then(|s| s.to_str()).unwrap_or("the model"), t.elapsed().as_secs_f64());
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minicpm5_rejects_incompatible_gate_router_and_bias_at_load() {
        use crate::config::ModelConfig;

        const GATE: &str = "blk.0.attn_gate.weight";
        const ROUTER: &str = "blk.0.ffn_gate_inp.weight";
        const BIAS: &str = "blk.0.exp_probs_b.bias";
        let meta = [
            ("general.architecture", Value::Str("minicpm5_moe".into())),
            ("minicpm5_moe.block_count", Value::U32(1)),
            ("minicpm5_moe.embedding_length", Value::U32(64)),
            ("minicpm5_moe.attention.head_count", Value::U32(1)),
            ("minicpm5_moe.attention.head_count_kv", Value::U32(1)),
            ("minicpm5_moe.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("minicpm5_moe.expert_count", Value::U32(4)),
            ("minicpm5_moe.expert_used_count", Value::U32(2)),
            ("minicpm5_moe.expert_gating_func", Value::U32(2)),
            ("minicpm5_moe.expert_weights_norm", Value::Bool(true)),
        ].into_iter().map(|(k, v)| (k.into(), v)).collect();
        let tensors = [
            ("token_embd.weight", vec![64, 8]),
            ("blk.0.attn_norm.weight", vec![64]),
            (GATE, vec![64, 64]),
            (ROUTER, vec![64, 4]),
            (BIAS, vec![4]),
        ].into_iter().map(|(name, dims)| {
            (name.into(), TensorInfo { name: name.into(), dims, ty: 0, offset: 0, file: 0 })
        }).collect();
        let mut gguf = Gguf { moe: MoeOptions::default(), meta, tensors, files: Vec::new(), ple_preload: None, experts_locked: false.into(), preloads: std::sync::Mutex::new(PreloadState::default()) };
        assert!(ModelConfig::from_gguf(&gguf).is_ok());

        let bias = gguf.tensors.get_mut(BIAS).unwrap();
        bias.dims[0] = 3;
        let error = ModelConfig::from_gguf(&gguf).unwrap_err().to_string();
        assert!(error.contains("expert selection bias has shape [3], expected [4]"), "{error}");

        let bias = gguf.tensors.get_mut(BIAS).unwrap();
        bias.dims[0] = 4;
        bias.ty = 30; // BF16 is not uploaded as F32 for the CUDA router.
        let error = ModelConfig::from_gguf(&gguf).unwrap_err().to_string();
        assert!(error.contains("expert selection bias must be F32 or F16"), "{error}");

        gguf.tensors.get_mut(BIAS).unwrap().ty = 0;
        gguf.tensors.get_mut(ROUTER).unwrap().dims[1] = 3;
        let error = ModelConfig::from_gguf(&gguf).unwrap_err().to_string();
        assert!(error.contains("expert router has shape [64, 3], expected [64, 4]"), "{error}");

        gguf.tensors.get_mut(ROUTER).unwrap().dims[1] = 4;
        gguf.tensors.get_mut(GATE).unwrap().dims[1] = 32;
        let error = ModelConfig::from_gguf(&gguf).unwrap_err().to_string();
        assert!(error.contains("attention gate has shape [64, 32], expected [64, 64]"), "{error}");
    }

    /// A GGUF v3 file of F32 tensors of `bytes` bytes each, laid out in `order`, as `(name, bytes)`.
    fn write_gguf(path: &Path, tensors: &[(&str, usize)]) {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend(0u64.to_le_bytes());
        let mut off = 0usize;
        for &(name, bytes) in tensors {
            push_gguf_str(&mut b, name);
            b.extend(2u32.to_le_bytes());
            b.extend((bytes as u64 / 4).to_le_bytes());
            b.extend(1u64.to_le_bytes());
            b.extend(GGML_TYPE_F32.to_le_bytes());
            b.extend((off as u64).to_le_bytes());
            off += bytes.next_multiple_of(GGUF_ALIGNMENT);
        }
        b.resize(b.len().next_multiple_of(GGUF_ALIGNMENT), 0);
        b.resize(b.len() + off, 0);
        std::fs::write(path, &b).unwrap();
    }

    /// A codebook is transposed only when stored rank-first; the rank, not the longer side, decides, so a square or
    /// small-vocabulary codebook keeps its rows. A shape without the rank is an error.
    #[test]
    fn codebook_orientation_follows_the_rank() {
        assert!(!codebook_needs_transpose(&[248320, 256], 256, "c").unwrap());
        assert!(codebook_needs_transpose(&[256, 248320], 256, "c").unwrap());
        assert!(!codebook_needs_transpose(&[64, 128], 128, "c").unwrap());
        assert!(!codebook_needs_transpose(&[128, 128], 128, "c").unwrap());
        assert!(codebook_needs_transpose(&[128, 64], 128, "c").unwrap());
        assert!(codebook_needs_transpose(&[256, 100, 3], 256, "c").is_err());
        assert!(codebook_needs_transpose(&[100, 300], 256, "c").is_err());
        // The transpose itself: [2, 3] BF16 becomes [3, 2] with element (i, j) at (j, i).
        let raw: Vec<u8> = (0u16..6).flat_map(|v| v.to_le_bytes()).collect();
        let st = StTensor { shape: vec![2, 3], dtype: "BF16".into(), raw: &raw };
        let t = swapped_rows(&st, "c").unwrap();
        assert_eq!(t.shape, vec![3, 2]);
        let got: Vec<u16> = t.raw.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!(got, vec![0, 3, 1, 4, 2, 5]);
    }

    /// Only the three `*_exps` kinds are expert tensors; dense weights, norms and the n-gram table are not.
    #[test]
    fn expert_filter_names_three_tensors() {
        for n in ["blk.0.ffn_gate_exps.weight", "blk.47.ffn_up_exps.weight", "blk.3.ffn_down_exps.weight"] { assert!(is_expert(n), "{n}"); }
        for n in ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.0.attn_q.weight",
            "token_embd.weight", "output.weight", "per_layer_token_embd.weight", "ffn_gate_exps.bias"] { assert!(!is_expert(n), "{n}"); }
    }

    /// A file with the nextn block and no layer 0 is an MTP head; a model that carries its own head is not.
    #[test]
    fn mtp_head_is_the_nextn_block_alone() {
        let p = std::env::temp_dir().join(format!("strata-{}-mtp.gguf", std::process::id()));
        write_gguf(&p, &[("blk.40.nextn.eh_proj.weight", 64), ("blk.40.attn_norm.weight", 64)]);
        let head = Gguf::head(&p).unwrap().is_mtp_head();
        write_gguf(&p, &[("blk.0.attn_norm.weight", 64), ("blk.40.nextn.eh_proj.weight", 64)]);
        let full = Gguf::head(&p).unwrap().is_mtp_head();
        std::fs::remove_file(&p).unwrap();
        assert!(head && !full);
    }

    #[test]
    fn tokenizer_points_to_ple_only_for_a_standalone_table() {
        let p = std::env::temp_dir().join(format!("strata-{}-table.gguf", std::process::id()));
        let error = || crate::tokenizer::Tokenizer::from_gguf(&Gguf::head(&p).unwrap()).err().unwrap().to_string();
        write_gguf(&p, &[(PLE_TENSOR, 64)]);
        let table = error();
        write_gguf(&p, &[(PLE_TENSOR, 64), ("blk.0.attn_norm.weight", 64)]);
        let mixed = error();
        std::fs::remove_file(&p).unwrap();
        assert!(table.contains("n-gram table") && table.contains("--ple"), "{table}");
        assert_eq!(mixed, "missing GGUF key tokenizer.ggml.model");
    }

    /// Page ranges round outward and overlapping ones merge into one that covers each byte once.
    #[test]
    fn page_ranges_merge_once() {
        assert_eq!(page_range_with(0, 1, 4096), (0, 4096));
        assert_eq!(page_range_with(4096, 4096, 4096), (4096, 8192));
        assert_eq!(page_range_with(1, 8192, 4096), (0, 12288));
        assert_eq!(page_range_with(0, 1, 16384), (0, 16384));
        assert_eq!(page_range_with(16384, 16384, 16384), (16384, 32768));
        assert_eq!(page_range_with(1, 32768, 16384), (0, 49152));
        let p = sys_page_size();
        assert!(p >= 4096 && p.is_power_of_two());
        assert_eq!(page_range(1, p), (0, 2 * p));
        let m = merge_ranges(vec![(0, 8192, 4096), (0, 0, 8192), (1, 0, 4096), (1, 0, 4096), (0, 12288, 4096), (0, 20000, 32)]);
        assert_eq!(m, vec![(0, 0, 16384), (0, 20000, 32), (1, 0, 4096)]);
        let sum: usize = m.iter().map(|r| r.2).sum();
        assert_eq!(sum, 16384 + 32 + 4096, "a shared page is in one range only");
    }

    /// `expert_ranges` covers exactly the expert tensors of a mapped file, page-aligned, and leaves a dense tensor
    /// outside them alone; `mlock_experts` locks that many bytes.
    #[cfg(target_os = "linux")]
    #[test]
    fn expert_ranges_cover_the_expert_tensors() {
        let ps = sys_page_size();
        let p = std::env::temp_dir().join(format!("strata-{}-experts.gguf", std::process::id()));
        write_gguf(&p, &[
            ("blk.0.ffn_gate.weight", ps),
            ("blk.0.ffn_gate_exps.weight", ps),
            ("blk.0.ffn_up_exps.weight", ps),
            ("per_layer_token_embd.weight", 2 * ps),
            ("blk.1.ffn_down_exps.weight", ps),
        ]);
        let g = Gguf::open(&p).unwrap();
        let r = g.expert_ranges();
        assert_eq!(r.len(), 2, "{r:?}");
        let (mmap, _) = &g.files[r[0].0];
        let base = mmap.0.as_ptr() as usize;
        // The first two experts are adjacent: one page-aligned range starting at the first expert's data.
        let first = base + g.files[0].1 + g.tensors["blk.0.ffn_gate_exps.weight"].offset as usize;
        let mask = ps - 1;
        let start = first & !mask;
        let end = (first + 2 * ps + mask) & !mask;
        assert_eq!(r[0], (0, start, end - start));
        assert!(r[1].1 > base, "second range is in the mapped file");
        assert!(r.iter().all(|&(_, s, _)| s % ps == 0));
        let want: usize = r.iter().map(|x| x.2).sum();
        assert!(!g.experts_locked(), "nothing is locked before the call");
        assert_eq!(g.mlock_experts(), want, "every range locks, and returns its bytes");
        assert!(g.experts_locked());
        drop(g);
        std::fs::remove_file(&p).ok();
    }

    /// A PLE-only n-gram table GGUF (and truncated files) must never trigger page-cache preloading or count toward mapped RAM.
    #[test]
    fn ple_only_file_is_not_preloaded() {
        let _env = PleEnvGuard::set(None);
        let d = std::env::temp_dir().join(format!("strata-{}-ple-preload", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let ple = d.join("engram.gguf");
        let weights = d.join("weights.gguf");
        let truncated = d.join("truncated.gguf");
        write_gguf(&ple, &[(PLE_TENSOR, 64)]);
        write_gguf(&weights, &[("blk.0.attn_norm.weight", 64)]);
        let raw = std::fs::read(&weights).unwrap();
        std::fs::write(&truncated, &raw[..raw.len() - 4]).unwrap();

        let (t0, r0, s0) = crate::weights::thread_preload_counts();
        let g_ple = Gguf::open(&ple).unwrap();
        let (t1, r1, s1) = crate::weights::thread_preload_counts();
        assert!(!g_ple.files[0].0.2, "PLE-only file must not count toward mapped RAM");
        assert_eq!((t1, r1, s1), (t0, r0, s0), "PLE-only file must not call weights::preload");

        assert!(Gguf::open(&truncated).is_err());
        let (t2, r2, s2) = crate::weights::thread_preload_counts();
        assert_eq!((t2, r2, s2), (t1, r1, s1), "truncated GGUF must not call weights::preload");

        let g_w = Gguf::open(&weights).unwrap();
        let (t3, r3, s3) = crate::weights::thread_preload_counts();
        assert!(g_w.files[0].0.2, "normal weight file must count toward mapped RAM");
        assert_eq!((t3, r3), (t2 + 1, r2 + 1), "normal weight file should call weights::preload with read=true");
        if crate::weights::fits_ram() {
            assert_eq!(s3, s2 + 1, "normal weight file should start background preload when fitting RAM");
        }

        drop((g_ple, g_w));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// When `--ple` replaces an existing PLE-only sibling shard, the sibling is never retained in `files` and only the
    /// weight shard is preloaded/counted toward mapped RAM.
    #[test]
    fn ple_sibling_override_does_not_map_or_preload_sibling() {
        let _env = PleEnvGuard::set(None);
        fn write_split(path: &Path, tensor: &str, split_no: u16) {
            let mut b = Vec::new();
            b.extend(b"GGUF");
            b.extend(3u32.to_le_bytes());
            b.extend(1u64.to_le_bytes());
            b.extend(2u64.to_le_bytes());
            push_gguf_str(&mut b, "split.count");
            b.extend(2u32.to_le_bytes());
            b.extend(2u16.to_le_bytes());
            push_gguf_str(&mut b, "split.no");
            b.extend(2u32.to_le_bytes());
            b.extend(split_no.to_le_bytes());
            push_gguf_str(&mut b, tensor);
            b.extend(1u32.to_le_bytes());
            b.extend(4u64.to_le_bytes());
            b.extend(GGML_TYPE_F32.to_le_bytes());
            b.extend(0u64.to_le_bytes());
            b.resize(b.len().next_multiple_of(GGUF_ALIGNMENT), 0);
            b.resize(b.len() + 16, 0);
            std::fs::write(path, &b).unwrap();
        }
        let d = std::env::temp_dir().join(format!("strata-{}-ple-sibling-files", std::process::id()));
        let ssd = d.join("ssd");
        std::fs::create_dir_all(&ssd).unwrap();
        let p1 = d.join("m-00001-of-00002.gguf");
        let hdd_p2 = d.join("m-00002-of-00002.gguf");
        let ssd_p2 = ssd.join("m-00002-of-00002.gguf");
        write_split(&p1, "blk.0.attn_norm.weight", 0);
        write_split(&hdd_p2, PLE_TENSOR, 1);
        write_split(&ssd_p2, PLE_TENSOR, 1);

        let (t0, r0, s0) = crate::weights::thread_preload_counts();
        let g = Gguf::open_with_ple(&p1, MoeOptions::default(), Some(ssd_p2.clone())).unwrap();
        let (t1, r1, s1) = crate::weights::thread_preload_counts();
        assert_eq!(g.files.len(), 2, "sibling HDD shard must not stay mapped in files");
        assert_eq!(g.files[0].0.1, p1);
        assert_eq!(g.files[1].0.1, ssd_p2);
        assert!(g.files[0].0.2, "main weight shard counts toward mapped RAM");
        assert!(!g.files[1].0.2, "PLE shard does not count toward mapped RAM");
        assert_eq!((t1, r1), (t0 + 1, r0 + 1), "only the main weight shard should call weights::preload");
        if crate::weights::fits_ram() {
            assert_eq!(s1, s0 + 1);
        }
        drop(g);
        let _ = std::fs::remove_dir_all(&d);
    }

    static PLE_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Panic-safe RAII guard serialising `STRATA_PRELOAD_PLE` mutation and restoring its prior value on drop.
    struct PleEnvGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        prev: Option<std::ffi::OsString>,
    }

    impl PleEnvGuard {
        fn set(val: Option<&str>) -> Self {
            let lock = PLE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let prev = std::env::var_os("STRATA_PRELOAD_PLE");
            match val {
                Some(v) => unsafe { std::env::set_var("STRATA_PRELOAD_PLE", v) },
                None => unsafe { std::env::remove_var("STRATA_PRELOAD_PLE") },
            }
            Self { _lock: lock, prev }
        }

        fn update(&self, val: Option<&str>) {
            match val {
                Some(v) => unsafe { std::env::set_var("STRATA_PRELOAD_PLE", v) },
                None => unsafe { std::env::remove_var("STRATA_PRELOAD_PLE") },
            }
        }
    }

    impl Drop for PleEnvGuard {
        fn drop(&mut self) {
            match self.prev.as_deref() {
                Some(v) => unsafe { std::env::set_var("STRATA_PRELOAD_PLE", v) },
                None => unsafe { std::env::remove_var("STRATA_PRELOAD_PLE") },
            }
        }
    }

    #[test]
    fn ple_view_limits_requests_and_stops_under_pressure_or_on_unload() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let cancel = AtomicBool::new(false);
        let view = vec![0; (16 << 20) + 1];
        let mut lengths = vec![];
        warm_ple_view(&view, &cancel, || Some(8 << 30), |c| lengths.push(c.len()));
        assert_eq!(lengths, [16 << 20, 1]);
        let mut free = [Some(8 << 30), Some(4 << 30)].into_iter();
        lengths.clear();
        warm_ple_view(&view, &cancel, || free.next().unwrap(), |c| lengths.push(c.len()));
        assert_eq!(lengths, [16 << 20]);
        warm_ple_view(&view, &cancel, || Some((4 << 30) + (16 << 20)), |_| panic!("whole shard no longer fits"));
        warm_ple_view(&view, &cancel, || None, |_| panic!("no available memory reading"));
        warm_ple_view(&view, &cancel, || Some(8 << 30), |c| {
            assert_eq!(c.len(), 16 << 20);
            cancel.store(true, Ordering::Relaxed);
        });
    }

    /// `STRATA_PRELOAD_PLE=1` warms a separate PLE shard once into the evictable OS page cache in the background
    /// without counting it toward mapped RAM or anonymous CUDA spans, ignores `"0"` / `""`, never double-starts on
    /// `--ple` split overrides, and cancels non-blockingly on drop.
    #[test]
    fn ple_only_file_preloads_when_opted_in() {
        // Standalone PLE fits with 4 GiB margin; combined model + PLE must ALSO fit so PLE never evicts host experts.
        assert!(preload_ple_fits(0, 15 << 30, 19 << 30));
        assert!(!preload_ple_fits(0, 15 << 30, 18 << 30));
        assert!(preload_ple_fits(27 << 30, 15 << 30, 46 << 30));
        assert!(!preload_ple_fits(27 << 30, 15 << 30, 45 << 30));
        assert!(!preload_ple_fits(27 << 30, 15 << 30, 32 << 30));
        assert!(!preload_ple_fits(u64::MAX, 1, u64::MAX));
        assert!(preload_ple_should_start(true, false, 27 << 30, 15 << 30, 46 << 30));
        assert!(!preload_ple_should_start(false, false, 27 << 30, 15 << 30, 46 << 30));
        assert!(!preload_ple_should_start(true, true, 27 << 30, 15 << 30, 46 << 30));
        assert!(!preload_ple_should_start(true, false, 27 << 30, 15 << 30, 32 << 30));

        let env = PleEnvGuard::set(None);
        let d = std::env::temp_dir().join(format!("strata-{}-ple-optin", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let ple = d.join("engram.gguf");
        write_gguf(&ple, &[(PLE_TENSOR, 64)]);

        // "0" and empty string must remain disabled.
        for off in ["0", ""] {
            env.update(Some(off));
            let p0 = THREAD_PLE_PRELOADS.with(std::cell::Cell::get);
            let g = Gguf::open(&ple).unwrap();
            let p1 = THREAD_PLE_PRELOADS.with(std::cell::Cell::get);
            assert_eq!(p1, p0, "STRATA_PRELOAD_PLE={off:?} must not start PLE preload");
            assert!(g.ple_preload.is_none() && !g.preloads_ple());
            drop(g);
        }

        // Enabled on standalone PLE-only file.
        env.update(Some("1"));
        let (t0, r0, s0) = crate::weights::thread_preload_counts();
        let p0 = THREAD_PLE_PRELOADS.with(std::cell::Cell::get);
        let mut g = Gguf::open(&ple).unwrap();
        let (t1, r1, s1) = crate::weights::thread_preload_counts();
        let p1 = THREAD_PLE_PRELOADS.with(std::cell::Cell::get);

        assert!(!g.files[0].0.2, "opt-in PLE preload must still not count toward mapped RAM");
        assert_eq!((t1, r1, s1), (t0, r0, s0), "opt-in PLE preload must not call weights::preload");
        assert!(g.anon_spans().is_empty(), "opt-in PLE preload must stay file-backed (evictable page cache)");
        assert_eq!(p1 - p0, usize::from(g.ple_preload.is_some()), "spawn counter must match handle presence");
        assert_eq!(g.preloads_ple(), g.ple_preload.is_some(), "preloads_ple must answer what the preload did");
        if let Some(p) = g.ple_preload.as_mut() {
            p.join();
            assert!(p.cancel.load(std::sync::atomic::Ordering::Relaxed));
        }
        drop(g);

        // Enabled with missing shard + `--ple` override (non-matching split.no): must start at most ONCE.
        let p1_path = d.join("m-00001-of-00002.gguf");
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        push_gguf_str(&mut b, "split.count");
        b.extend(2u32.to_le_bytes());
        b.extend(2u16.to_le_bytes());
        push_gguf_str(&mut b, "split.no");
        b.extend(2u32.to_le_bytes());
        b.extend(0u16.to_le_bytes());
        push_gguf_str(&mut b, "blk.0.attn_norm.weight");
        b.extend(1u32.to_le_bytes());
        b.extend(4u64.to_le_bytes());
        b.extend(GGML_TYPE_F32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.resize(b.len().next_multiple_of(GGUF_ALIGNMENT), 0);
        b.resize(b.len() + 16, 0);
        std::fs::write(&p1_path, &b).unwrap();

        let p2_before = THREAD_PLE_PRELOADS.with(std::cell::Cell::get);
        let mut g_split = Gguf::open_with_ple(&p1_path, MoeOptions::default(), Some(ple.clone())).unwrap();
        let p2_after = THREAD_PLE_PRELOADS.with(std::cell::Cell::get);
        assert_eq!(
            p2_after - p2_before,
            usize::from(g_split.ple_preload.is_some()),
            "missing-shard --ple override must start at most one PLE preload",
        );
        if let Some(p) = g_split.ple_preload.as_mut() {
            p.join();
        }
        drop(g_split);

        // `--ple-rows` wins over the variable, and each open model keeps its own: here two, one after the other as
        // the router loads them, whose reads start only once both are open.
        let open = |rows, defer_preload| Gguf::open_with_moe_options(&ple,
            MoeOptions { ple_rows: Some(rows), defer_preload, ..MoeOptions::default() }).unwrap();
        for var in [None, Some("1")] {
            env.update(var);
            assert!(!open(PleRows::Disk, false).preloads_ple() && !open(PleRows::Auto, false).preloads_ple(), "{var:?}");
            let (ram, disk) = (open(PleRows::Ram, true), open(PleRows::Disk, true));
            let fits = preload_ple_fits(crate::weights::mapped_bytes(), ram.ple_file().unwrap().0.len() as u64, crate::weights::ram_budget().unwrap_or(0));
            assert_eq!(ram.preloads_ple(), fits, "{var:?}");
            #[cfg(any(target_os = "linux", windows))]
            assert!(ram.ple_preload.is_none() && ram.preloads.lock().unwrap().deferred_ple);
            ram.start_deferred_preload();
            ram.start_deferred_preload();
            disk.start_deferred_preload();
            let read = |g: &Gguf| g.ple_preload.is_some() || g.preloads.lock().unwrap().deferred_ple_handle.is_some();
            assert_eq!((read(&ram), read(&disk)), (fits, false), "{var:?}");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    /// When `--arena` copies a weight file into anonymous memory, `weights::preload_file` must still count its bytes
    /// toward mapped RAM (`mmap.2 = true`) without spawning background page-cache preload threads.
    #[test]
    fn arena_skips_background_file_preload() {
        let _env = PleEnvGuard::set(None);
        let d = std::env::temp_dir().join(format!("strata-{}-arena-no-preload", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let weights = d.join("weights.gguf");
        write_gguf(&weights, &[("blk.0.attn_norm.weight", 64)]);

        let (t0, r0, s0) = crate::weights::thread_preload_counts();
        let g = Gguf::open_with_moe_options(&weights, MoeOptions { arena: true, ..MoeOptions::default() }).unwrap();
        let (t1, r1, s1) = crate::weights::thread_preload_counts();
        assert!(g.files[0].0.2, "arena weight file must still count toward mapped RAM");
        assert_eq!(t1, t0 + 1, "arena weight file must still register mapped bytes via weights::preload_file");
        if !g.anon_spans().is_empty() {
            assert_eq!(r1, r0, "arena weight file must call weights::preload_file with read=false");
            assert_eq!(s1, s0, "arena weight file must not spawn background file preload threads");
        }
        drop(g);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn deferred_preload_waits_for_start_and_releases_preloading() {
        let d = std::env::temp_dir().join(format!("strata-{}-defer-preload", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let weights = d.join("m.gguf");
        write_gguf(&weights, &[("blk.0.attn_norm.weight", 4096)]);

        let (t0, r0, s0) = crate::weights::thread_preload_counts();
        let g = Gguf::open_with_moe_options(
            &weights,
            MoeOptions { defer_preload: true, ..MoeOptions::default() },
        ).unwrap();
        let (t1, r1, s1) = crate::weights::thread_preload_counts();
        assert!(g.files[0].0.2, "deferred file must still count toward mapped RAM");
        assert_eq!((t1, r1, s1), (t0 + 1, r0, s0), "deferred open must not start background reads yet");
        if crate::weights::fits_ram() {
            assert!(!crate::weights::preloaded(), "preloaded() must stay false while deferred preload is pending");
            assert_eq!(g.preloads.lock().unwrap().deferred_files.len(), 1);
            g.start_deferred_preload();
            let (_, _, s2) = crate::weights::thread_preload_counts();
            assert_eq!(s2, s1 + 1, "start_deferred_preload must record the spawned preload in THREAD_PRELOAD");
            assert!(g.preloads.lock().unwrap().deferred_files.is_empty());
            // Calling start_deferred_preload a second time must be a no-op.
            let handles_n = g.preloads.lock().unwrap().handles.len();
            g.start_deferred_preload();
            let (_, _, s3) = crate::weights::thread_preload_counts();
            assert_eq!(s3, s2, "second start_deferred_preload must not record another spawn");
            assert_eq!(g.preloads.lock().unwrap().handles.len(), handles_n);
        }
        drop(g);

        // Dropping a deferred Gguf without ever starting it must still release its PreloadPermit cleanly.
        let g2 = Gguf::open_with_moe_options(
            &weights,
            MoeOptions { defer_preload: true, ..MoeOptions::default() },
        ).unwrap();
        drop(g2);
        let _ = std::fs::remove_dir_all(&d);
    }
}
