// Shared by integration tests via `mod common;`.
#![allow(dead_code)]

pub const DEFAULT_MODEL: &str = "/mnt/ollama/hub/models--unsloth--Qwen3.6-35B-A3B-MTP-GGUF/snapshots/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf";

pub fn model_path() -> Option<std::path::PathBuf> {
    let p = std::path::PathBuf::from(std::env::var("STRATA_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.into()));
    if p.exists() { Some(p) } else { eprintln!("SKIP: model file missing"); None }
}

/// The released Qwen4-35B-A3B (arch `qwen4exp`, MTP block in the file), or `STRATA_QWEN4`; `None` when missing.
pub fn qwen4_path() -> Option<std::path::PathBuf> {
    let p: std::path::PathBuf = std::env::var_os("STRATA_QWEN4").map(Into::into).unwrap_or_else(||
        "/home/vasylt/Code/rusting/models-qwen4/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf".into());
    if p.exists() { Some(p) } else { eprintln!("SKIP: Qwen4 file missing"); None }
}

/// True for the default model, wherever it is stored (`STRATA_MODEL` pointing at a copy with the same file name
/// counts); tests of its exact shapes and type mix skip those checks on any other.
pub fn is_default_model(p: &std::path::Path) -> bool {
    let d = p.file_name().is_some() && p.file_name() == std::path::Path::new(DEFAULT_MODEL).file_name();
    if !d { eprintln!("SKIP: default-model checks on {}", p.display()); }
    d
}

/// A sibling `mmproj` next to the model (`find_sibling`), or `None` when the directory has none.
pub fn mmproj_path() -> Option<std::path::PathBuf> {
    let p = model_path()?;
    let s = rusting_strata::vision::find_sibling(&p);
    if s.is_none() { eprintln!("SKIP: no sibling mmproj next to {}", p.display()); }
    s
}

/// Held by tests that load the whole model on the GPU: two at once do not fit in 12 GB.
pub fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// An environment variable set until the guard drops, then put back as it was (also when the test panics). It borrows
/// the `gpu_lock()` guard until then: model loads read these variables, and every test that loads one holds the lock.
#[must_use = "the variable is put back as soon as the guard drops"]
pub struct EnvVar<'a>(&'a std::sync::MutexGuard<'static, ()>, &'static str, Option<std::ffi::OsString>);

impl<'a> EnvVar<'a> {
    pub fn set(gpu: &'a std::sync::MutexGuard<'static, ()>, key: &'static str, value: &str) -> EnvVar<'a> {
        let old = std::env::var_os(key);
        // SAFETY: the caller holds the GPU lock, as do the tests that read these variables.
        unsafe { std::env::set_var(key, value) }
        EnvVar(gpu, key, old)
    }
}

impl Drop for EnvVar<'_> {
    fn drop(&mut self) {
        // SAFETY: as in `set`; the borrow keeps the lock held until here.
        match &self.2 { Some(v) => unsafe { std::env::set_var(self.1, v) }, None => unsafe { std::env::remove_var(self.1) } }
    }
}

use rusting_strata::backend::{Backend, Buf, Plain};

/// The backend names in `STRATA_TEST_BACKENDS` (comma-separated, case-insensitive), or `None` when it is absent or
/// empty. A selection lets GPU tests run on one backend while another cannot open (the CUDA sm_70 NVRTC panic).
pub fn selected_backends() -> Option<Vec<String>> {
    let v = std::env::var("STRATA_TEST_BACKENDS").ok()?;
    let names: Vec<String> = v.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_ascii_lowercase).collect();
    (!names.is_empty()).then_some(names)
}

/// Every GPU backend that opens on this machine, by name. One that fails to open for lack of a device is skipped
/// with a note; any other error (such as a kernel compile error) fails the test. `STRATA_TEST_BACKENDS` restricts
/// the set: a backend it does not name is reported as `SKIP: <name> (filtered)` and never opened, so it cannot panic.
pub fn backends() -> Vec<(&'static str, Box<dyn Backend>)> {
    let sel = selected_backends();
    let wanted = |name: &str| sel.as_ref().is_none_or(|s| s.iter().any(|n| n == name));
    let mut v: Vec<(&'static str, Box<dyn Backend>)> = vec![];
    if wanted("cuda") {
        match rusting_strata::cuda::Gpu::new(0) {
            Ok(g) => v.push(("cuda", Box::new(g))),
            Err(e) if format!("{e}") == "CUDA init" => eprintln!("SKIP: cuda: {e:#}"),
            Err(e) => panic!("{e:#}"),
        }
    } else {
        eprintln!("SKIP: cuda (filtered)");
    }
    if wanted("vulkan") {
        match vk_new() {
            Ok(g) => v.push(("vulkan", Box::new(g))),
            Err(e) if format!("{e}") == "Vulkan init" => eprintln!("SKIP: vulkan: {e:#}"),
            Err(e) => panic!("{e:#}"),
        }
    } else {
        eprintln!("SKIP: vulkan (filtered)");
    }
    if wanted("hip") {
        match rusting_strata::hip::Gpu::new(0) {
            Ok(g) => v.push(("hip", Box::new(g))),
            // A missing runtime and a missing hiprtc both carry "HIP init" in the chain, the second under more context.
            Err(e) if e.chain().any(|c| c.to_string() == "HIP init") => eprintln!("SKIP: hip: {e:#}"),
            Err(e) => panic!("{e:#}"),
        }
    } else {
        eprintln!("SKIP: hip (filtered)");
    }
    #[cfg(target_os = "macos")]
    if wanted("metal") {
        match rusting_strata::metal::Metal::new(0) {
            Ok(g) => v.push(("metal", Box::new(g))),
            Err(e) if is_metal_init_skip(&e) => eprintln!("SKIP: metal: {e:#}"),
            Err(e) => panic!("{e:#}"),
        }
    } else {
        eprintln!("SKIP: metal (filtered)");
    }
    if let Some(sel) = sel {
        for name in sel.iter().filter(|n| !matches!(n.as_str(), "cuda" | "vulkan" | "hip" | "metal")) {
            eprintln!("SKIP: {name} (filtered)");
        }
    }
    v
}

#[cfg(target_os = "macos")]
fn is_metal_init_skip(e: &anyhow::Error) -> bool {
    e.chain().any(|c| {
        let s = c.to_string().to_ascii_lowercase();
        s.contains("no metal device")
            || s.contains("mtlcreatesystemdefaultdevice")
            || s.contains("does not report unified memory")
    })
}

/// Open Metal with an explicit `force_xq` override (no process-wide env mutation), honoring `STRATA_TEST_BACKENDS`
/// and skipping genuine missing/non-unified Metal device errors while panicking on real init/compile errors.
#[cfg(target_os = "macos")]
pub fn metal_with_xq(force_xq: bool) -> Option<rusting_strata::metal::Metal> {
    let sel = selected_backends();
    if !sel.as_ref().is_none_or(|s| s.iter().any(|n| n == "metal")) {
        eprintln!("SKIP: metal (filtered)");
        return None;
    }
    match rusting_strata::metal::Metal::new_with_xq(0, force_xq) {
        Ok(g) => Some(g),
        Err(e) if is_metal_init_skip(&e) => {
            eprintln!("SKIP: metal: {e:#}");
            None
        }
        Err(e) => panic!("{e:#}"),
    }
}

/// `Vk::new(0)`, one at a time: with every test thread creating a Vulkan device at once, the NVIDIA driver failed some
/// of them with "Initialization of an object has failed".
pub fn vk_new() -> anyhow::Result<rusting_strata::vulkan::Vk> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    rusting_strata::vulkan::Vk::new(0)
}

/// The backend the paged KV tests run on: `STRATA_TEST_BACKEND=hip` selects HIP when it opens, else Vulkan. The
/// paged suites verify the page-table addressing + streaming coordination, which both backends implement.
pub fn paged_backend_new() -> anyhow::Result<Box<dyn Backend>> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match std::env::var("STRATA_TEST_BACKEND").as_deref() {
        Ok("cuda") => return rusting_strata::cuda::Gpu::new(0).map(|g| Box::new(g) as Box<dyn Backend>),
        Ok("hip") => return rusting_strata::hip::Gpu::new(0).map(|g| Box::new(g) as Box<dyn Backend>),
        Ok("vulkan") | Err(_) => {}
        Ok(other) => anyhow::bail!("unknown STRATA_TEST_BACKEND={other}"),
    }
    vk_new().map(|v| Box::new(v) as Box<dyn Backend>)
}

/// `backends()` less the named ones, for tests of ops a backend does not have yet.
pub fn backends_except(skip: &[&str]) -> Vec<(&'static str, Box<dyn Backend>)> {
    backends().into_iter().filter(|b| !skip.contains(&b.0)).collect()
}

/// A device copy of `v`.
pub fn up<T: Plain>(g: &dyn Backend, v: &[T]) -> Buf {
    let b = g.zeros::<T>(v.len()).unwrap();
    g.put(v, &b, 0).unwrap();
    b
}

/// All of `b` as values of `T`.
pub fn down<T: Plain>(g: &dyn Backend, b: &Buf) -> Vec<T> { g.get(b, 0, b.len() / size_of::<T>()).unwrap() }
