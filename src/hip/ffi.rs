//! HIP runtime and hiprtc, loaded by name like `cuda/nvrtc.rs` loads NVRTC: no ROCm headers, link flags or `hipcc`
//! at build time, and no C++ build step. Every entry point the backend uses is resolved once per process.

use anyhow::{Context, bail};
use libloading::Library;
use std::ffi::{CStr, c_char, c_int, c_longlong, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

pub type Stream = *mut c_void;
pub type Module = *mut c_void;
pub type Func = *mut c_void;
pub type Event = *mut c_void;
pub type Graph = *mut c_void;
pub type GraphExec = *mut c_void;
pub type RtcProgram = *mut c_void;

// hipError_t / hiprtcResult
pub const HIP_SUCCESS: c_int = 0;

// Values the ROCm 7 headers give these enums (probe-printed; see the module docs of `hip`).
pub const MEMCPY_H2D: c_int = 1;
pub const MEMCPY_D2H: c_int = 2;
pub const MEMCPY_D2D: c_int = 3;
pub const HOST_MALLOC_PORTABLE: u32 = 1;
pub const HOST_MALLOC_MAPPED: u32 = 2;
/// AMD-only: the GPU may cache these pages (no snooping); the CPU must not read them without a sync/refresh.
pub const HOST_MALLOC_NONCOHERENT: u32 = 0x8000_0000;
pub const HOST_REGISTER_PORTABLE: u32 = 1;
pub const HOST_REGISTER_READ_ONLY: u32 = 8;
pub const EVENT_DISABLE_TIMING: u32 = 2;
/// `hipEventReleaseToSystem`.
pub const EVENT_RELEASE_TO_SYSTEM: u32 = 0x8000_0000;
pub const STREAM_NON_BLOCKING: u32 = 1;
pub const CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const ATTR_MAX_DYNAMIC_SHARED: c_int = 8;
pub const ATTR_SHARED_PER_BLOCK_OPTIN: c_int = 75;
pub const ATTR_SHARED_PER_BLOCK: c_int = 74;
pub const ATTR_WARP_SIZE: c_int = 87;
/// `hipDeviceAttributeMultiprocessorCount`: compute units, or half of them in WGP mode.
pub const ATTR_MULTIPROCESSOR_COUNT: c_int = 63;
/// `hipDeviceAttributeVirtualMemoryManagementSupported`.
pub const ATTR_VMM: c_int = 89;
/// `hipDeviceAttributeIntegrated`.
pub const ATTR_INTEGRATED: c_int = 16;

pub type MemHandle = *mut c_void;

/// `hipMemAllocationProp`: VRAM (`hipMemAllocationTypePinned`) of one device, not shared with other processes.
#[repr(C)]
pub struct MemProp { ty: c_int, shared: c_int, at: [c_int; 2], win32: *mut c_void, flags: [u8; 8] }
impl MemProp {
    pub fn on(device: c_int) -> MemProp { MemProp { ty: 1, shared: 0, at: [1, device], win32: std::ptr::null_mut(), flags: [0; 8] } }
}
/// `hipMemAccessDesc`: one device reads and writes.
#[repr(C)]
pub struct MemAccess { at: [c_int; 2], flags: c_int }
impl MemAccess {
    pub fn rw(device: c_int) -> MemAccess { MemAccess { at: [1, device], flags: 3 } }
}

/// Virtual memory management (`portions.rs`); a runtime without it still loads.
pub struct Vmm {
    pub reserve: unsafe extern "C" fn(*mut *mut c_void, usize, usize, *mut c_void, u64) -> c_int,
    pub free: unsafe extern "C" fn(*mut c_void, usize) -> c_int,
    pub create: unsafe extern "C" fn(*mut MemHandle, usize, *const MemProp, u64) -> c_int,
    pub release: unsafe extern "C" fn(MemHandle) -> c_int,
    pub map: unsafe extern "C" fn(*mut c_void, usize, usize, MemHandle, u64) -> c_int,
    pub unmap: unsafe extern "C" fn(*mut c_void, usize) -> c_int,
    pub set_access: unsafe extern "C" fn(*mut c_void, usize, *const MemAccess, usize) -> c_int,
    /// `hipDeviceSynchronize`: every queue of the thread's device.
    pub sync: unsafe extern "C" fn() -> c_int,
}

/// Room for `hipDeviceProp_t`, which `hipGetDeviceProperties` writes whole. ROCm 7's `hipDeviceProp_tR0600` is 1472
/// bytes; the size is not exported and changes between versions, so the buffer leaves ample room for a larger one.
/// The architecture name is found by shape (`find_gfx`), and `STRATA_HIP_ARCH` overrides it.
const PROP_BUF: usize = 16 << 10;

/// The hiprtc options that shape the generated code; `cache_key` hashes them, so a change compiles again.
/// `-ffp-contract=on`: clang's default for HIP fuses a multiply with an add from another statement, and which ones
/// it fuses depends on the code around them. A kernel for one token and its multi-token twin then rounded the same
/// sums differently (1 ULP after the first layer, a different argmax 40 layers later), so a verify forward did not
/// reproduce the steps and a drafted decode left the greedy text. `on` fuses within an expression only, the same
/// way wherever the expression is compiled. Decode speed does not change (gfx1100); `off` is slower.
pub const CODEGEN_OPTS: [&str; 3] = ["-O3", "--std=c++17", "-ffp-contract=on"];

/// The first `gfxNNNN`-looking string at a 4-byte offset in `bytes` (at least 6 characters, at most 16), read only
/// within `bytes`.
fn find_gfx(bytes: &[u8]) -> Option<String> {
    for i in (0..bytes.len()).step_by(4) {
        let w = &bytes[i..(i + 16).min(bytes.len())];
        if !w.starts_with(b"gfx") { continue }
        let end = w.iter().position(|&b| b == 0 || !b.is_ascii_alphanumeric()).unwrap_or(w.len());
        if end < 6 { continue }
        return String::from_utf8(w[..end].to_vec()).ok();
    }
    None
}

/// Library paths to try, in order. `STRATA_HIP`, `STRATA_HIPRTC` and `STRATA_HIPBLAS_LIB` (a path or a name) replace
/// the search. `scan`: the file-name prefix of a versioned library the fixed list cannot know (`hiprtc0717.dll` in a
/// TheRock tree, say); matching files in the searched folders follow the fixed names.
fn candidates(vars: Option<PathBuf>, default_suffix: &[&str], scan: &str) -> Vec<PathBuf> {
    if let Some(p) = vars { return vec![p]; }
    let mut v: Vec<PathBuf> = Vec::new();
    // Linux: the loader path first. Windows: the HIP SDK folder first, so a DLL of the same name in the current
    // folder or on PATH is not picked over it.
    if !cfg!(windows) { for s in default_suffix { v.push(PathBuf::from(s)); } }
    // A ROCm install that is not on the loader path (`/opt/rocm` may be a symlink chain). On Windows a HIP SDK or a
    // TheRock tree names itself through one of these variables and keeps the DLLs in `bin` (sometimes `lib`), which
    // is usually not on PATH.
    let roots: Vec<PathBuf> = if cfg!(windows) {
        ["ROCM_PATH", "HIP_PATH", "ROCM_HOME", "HIP_ROOT"].iter()
            .filter_map(|k| std::env::var_os(k).map(PathBuf::from))
            .flat_map(|p| [p.join("bin"), p.join("lib")]).collect()
    } else {
        ["/opt/rocm/lib", "/opt/rocm/core-10.1/lib", "/usr/lib/x86_64-linux-gnu", "/usr/local/lib"].map(PathBuf::from).into()
    };
    for root in &roots {
        for s in default_suffix { v.push(root.join(s)); }
        // The versioned name the fixed list misses. An unreadable folder leaves the list as it is.
        if let Ok(rd) = std::fs::read_dir(root) {
            let mut found: Vec<PathBuf> = rd.flatten().filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                (name.starts_with(scan) && (name.ends_with(".dll") || name.ends_with(".so") || name.ends_with(".dylib")))
                    .then(|| e.path())
            }).collect();
            found.sort();
            v.extend(found);
        }
    }
    if cfg!(windows) { for s in default_suffix { v.push(PathBuf::from(s)); } }
    v
}

/// Loads a library. On Windows a full path also resolves the DLLs it needs (comgr, the builtins) from its own folder.
unsafe fn load(path: &Path) -> Result<Library, libloading::Error> {
    #[cfg(windows)]
    if path.is_absolute() {
        use libloading::os::windows as w;
        return unsafe { w::Library::load_with_flags(path, w::LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | w::LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) }.map(Into::into);
    }
    unsafe { Library::new(path) }
}

/// The runtime's file names: the Windows HIP SDK names its DLLs by version (amdhip64_7.dll, hiprtc0702.dll).
const HIP_NAMES: &[&str] = if cfg!(windows) { &["amdhip64_7.dll", "amdhip64_6.dll"] }
    else { &["libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"] };
const HIPRTC_NAMES: &[&str] = if cfg!(windows) {
    &["hiprtc0702.dll", "hiprtc0701.dll", "hiprtc0700.dll", "hiprtc0605.dll", "hiprtc0604.dll", "hiprtc0603.dll", "hiprtc0602.dll", "hiprtc0601.dll"]
} else { &["libhiprtc.so", "libhiprtc.so.7", "libhiprtc.so.6"] };

pub const BLAS_OP_N: c_int = 111;
pub const BLAS_OP_T: c_int = 112;
pub const BLAS_R_16F: c_int = 150;
pub const BLAS_R_32F: c_int = 151;
pub const BLAS_COMPUTE_32F: c_int = BLAS_R_32F;
pub const BLAS_GEMM_DEFAULT: c_int = 160;
pub const BLAS_V2_R_16F: c_int = 2;
pub const BLAS_V2_R_32F: c_int = 0;
pub const BLAS_V2_COMPUTE_32F: c_int = 2;

type GemmBatchedEx = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, c_int, c_int, *const c_void, *const c_void,
                                         c_int, c_int, c_longlong, *const c_void, c_int, c_int, c_longlong, *const c_void,
                                         *mut c_void, c_int, c_int, c_longlong, c_int, c_int, c_int) -> c_int;

type GemmEx = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int, c_int, c_int, *const c_void, *const c_void,
                                   c_int, c_int, *const c_void, c_int, c_int, *const c_void, *mut c_void, c_int,
                                   c_int, c_int, c_int) -> c_int;

pub struct Blas {
    handle: *mut c_void,
    destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    set_stream: unsafe extern "C" fn(*mut c_void, Stream) -> c_int,
    gemm_ex: GemmEx,
    /// hipBLAS 3 (ROCm 7+) has no `_v2` names: its plain `hipblasGemmEx` takes the v2 types (`hipDataType`).
    v2_types: bool,
    gemm_ex_v2: Option<GemmEx>,
    pub gemm_batched: Option<GemmBatchedEx>,
    _lib: &'static Library,
}

impl Drop for Blas {
    fn drop(&mut self) { if !self.handle.is_null() { unsafe { (self.destroy)(self.handle) }; } }
}

impl Blas {
    pub fn open() -> anyhow::Result<Blas> {
        let want = candidates(std::env::var_os("STRATA_HIPBLAS_LIB").map(Into::into),
                              &["hipblas.dll", "libhipblas.so", "libhipblas.so.7", "libhipblas.so.6"], "hipblas");
        let mut tried = Vec::new();
        for path in &want {
            let lib = match unsafe { load(path) } {
                Ok(l) => l,
                Err(e) => { tried.push(format!("{}: not loadable ({e})", path.display())); continue }
            };
            unsafe {
                let create: unsafe extern "C" fn(*mut *mut c_void) -> c_int = match Self::sym(&lib, "hipblasCreate") {
                    Some(f) => f,
                    None => { tried.push(format!("{}: no hipblasCreate", path.display())); continue }
                };
                let Some(set_stream) = Self::sym::<unsafe extern "C" fn(*mut c_void, Stream) -> c_int>(&lib, "hipblasSetStream") else {
                    tried.push(format!("{}: no hipblasSetStream", path.display())); continue
                };
                let Some(gemm_ex) = Self::sym::<GemmEx>(&lib, "hipblasGemmEx") else {
                    tried.push(format!("{}: no hipblasGemmEx", path.display())); continue
                };
                let Some(destroy) = Self::sym::<unsafe extern "C" fn(*mut c_void) -> c_int>(&lib, "hipblasDestroy") else {
                    tried.push(format!("{}: no hipblasDestroy", path.display())); continue
                };
                let mut handle: *mut c_void = std::ptr::null_mut();
                if create(&mut handle) != 0 || handle.is_null() {
                    tried.push(format!("{}: hipblasCreate failed", path.display())); continue
                }
                // hipBLAS 2 (ROCm 6) exports the v2 API under `_v2` names; hipBLAS 3 only under the plain ones.
                let v2_types = Self::sym::<GemmEx>(&lib, "hipblasGemmEx_v2").is_none();
                let (gemm_ex_v2, gemm_batched) = if v2_types {
                    (Some(gemm_ex), Self::sym::<GemmBatchedEx>(&lib, "hipblasGemmStridedBatchedEx"))
                } else {
                    (Self::sym::<GemmEx>(&lib, "hipblasGemmEx_v2"), Self::sym::<GemmBatchedEx>(&lib, "hipblasGemmStridedBatchedEx_v2"))
                };
                return Ok(Blas { handle, destroy, set_stream, gemm_ex, v2_types, gemm_ex_v2, gemm_batched, _lib: Box::leak(Box::new(lib)) });
            }
        }
        Err(anyhow::anyhow!("no hipblas: {}", tried.join(", "))).context("hipblas init")
    }

    pub fn set_stream(&self, stream: Stream) -> anyhow::Result<()> {
        let r = unsafe { (self.set_stream)(self.handle, stream) };
        if r != 0 { anyhow::bail!("hipblasSetStream: {r}") }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_ex_f16_f32(&self, transa: c_int, transb: c_int, m: usize, n: usize, k: usize, alpha: f32,
                           a: u64, lda: usize, b: u64, ldb: usize, beta: f32, c: u64, ldc: usize) -> anyhow::Result<()> {
        let (h, f, cp) = if self.v2_types { (BLAS_V2_R_16F, BLAS_V2_R_32F, BLAS_V2_COMPUTE_32F) } else { (BLAS_R_16F, BLAS_R_32F, BLAS_COMPUTE_32F) };
        let r = unsafe { (self.gemm_ex)(self.handle, transa, transb, m as c_int, n as c_int, k as c_int,
                                        &alpha as *const f32 as *const c_void, a as *const c_void, h, lda as c_int,
                                        b as *const c_void, h, ldb as c_int,
                                        &beta as *const f32 as *const c_void, c as *mut c_void, f, ldc as c_int,
                                        cp, BLAS_GEMM_DEFAULT) };
        if r != 0 { anyhow::bail!("hipblasGemmEx({m}x{n}x{k}): status {r}") }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_ex_f16_f16(&self, transa: c_int, transb: c_int, m: usize, n: usize, k: usize, alpha: f32,
                           a: u64, lda: usize, b: u64, ldb: usize, beta: f32, c: u64, ldc: usize) -> anyhow::Result<()> {
        let Some(f) = self.gemm_ex_v2 else { anyhow::bail!("this hipBLAS has no v2 GemmEx") };
        let r = unsafe { f(self.handle, transa, transb, m as c_int, n as c_int, k as c_int,
                                           &alpha as *const f32 as *const c_void, a as *const c_void, BLAS_V2_R_16F, lda as c_int,
                                           b as *const c_void, BLAS_V2_R_16F, ldb as c_int,
                                           &beta as *const f32 as *const c_void, c as *mut c_void, BLAS_V2_R_16F, ldc as c_int,
                                           BLAS_V2_COMPUTE_32F, BLAS_GEMM_DEFAULT) };
        if r != 0 { anyhow::bail!("hipblasGemmEx_v2({m}x{n}x{k}): status {r}") }
        Ok(())
    }

    pub fn gemm_batched_f16_f16(&self, transa: c_int, transb: c_int, m: usize, n: usize, k: usize, a: u64, lda: usize, sa: i64,
                                b: u64, ldb: usize, sb: i64, c: u64, ldc: usize, sc: i64, batch: usize) -> anyhow::Result<()> {
        let Some(f) = self.gemm_batched else { anyhow::bail!("this hipBLAS has no v2 GemmStridedBatchedEx") };
        let (alpha, beta) = (1.0f32, 0.0f32);
        let r = unsafe { f(self.handle, transa, transb, m as c_int, n as c_int, k as c_int,
                           &alpha as *const f32 as *const c_void, a as *const c_void, BLAS_V2_R_16F, lda as c_int, sa as c_longlong,
                           b as *const c_void, BLAS_V2_R_16F, ldb as c_int, sb as c_longlong,
                           &beta as *const f32 as *const c_void, c as *mut c_void, BLAS_V2_R_16F, ldc as c_int, sc as c_longlong,
                           batch as c_int, BLAS_V2_COMPUTE_32F, BLAS_GEMM_DEFAULT) };
        if r != 0 { anyhow::bail!("hipblasGemmStridedBatchedEx_v2({m}x{n}x{k} x {batch}): status {r}") }
        Ok(())
    }

    unsafe fn sym<T: Copy>(lib: &Library, name: &str) -> Option<T> {
        let s = unsafe { lib.get::<T>(format!("{name}\0").as_bytes()).ok() }?;
        Some(*s)
    }
}

pub struct Hip {
    pub init: unsafe extern "C" fn(c_int) -> c_int,
    pub device_count: unsafe extern "C" fn(*mut c_int) -> c_int,
    pub set_device: unsafe extern "C" fn(c_int) -> c_int,
    pub set_device_flags: unsafe extern "C" fn(std::ffi::c_uint) -> c_int,
    pub device_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int,
    pub device_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int,
    pub mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> c_int,
    pub malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int,
    pub free: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub memset_async: unsafe extern "C" fn(*mut c_void, c_int, usize, Stream) -> c_int,
    pub memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int,
    pub memcpy_async: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, Stream) -> c_int,
    pub stream_create: unsafe extern "C" fn(*mut Stream, u32) -> c_int,
    pub stream_destroy: unsafe extern "C" fn(Stream) -> c_int,
    pub stream_sync: unsafe extern "C" fn(Stream) -> c_int,
    pub stream_begin_capture: unsafe extern "C" fn(Stream, c_int) -> c_int,
    pub stream_end_capture: unsafe extern "C" fn(Stream, *mut Graph) -> c_int,
    pub stream_is_capturing: unsafe extern "C" fn(Stream, *mut c_int) -> c_int,
    pub graph_instantiate: unsafe extern "C" fn(*mut GraphExec, Graph, u64) -> c_int,
    pub graph_launch: unsafe extern "C" fn(GraphExec, Stream) -> c_int,
    pub graph_exec_destroy: unsafe extern "C" fn(GraphExec) -> c_int,
    pub graph_destroy: unsafe extern "C" fn(Graph) -> c_int,
    pub event_create: unsafe extern "C" fn(*mut Event, u32) -> c_int,
    pub event_record: unsafe extern "C" fn(Event, Stream) -> c_int,
    pub event_sync: unsafe extern "C" fn(Event) -> c_int,
    pub event_query: unsafe extern "C" fn(Event) -> c_int,
    pub event_destroy: unsafe extern "C" fn(Event) -> c_int,
    pub stream_wait_event: unsafe extern "C" fn(Stream, Event, u32) -> c_int,
    pub host_malloc: unsafe extern "C" fn(*mut *mut c_void, usize, u32) -> c_int,
    pub host_free: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub host_device_ptr: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u32) -> c_int,
    pub host_register: unsafe extern "C" fn(*mut c_void, usize, u32) -> c_int,
    pub host_unregister: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub module_load: unsafe extern "C" fn(*mut Module, *const c_void) -> c_int,
    pub module_unload: unsafe extern "C" fn(Module) -> c_int,
    pub function: unsafe extern "C" fn(*mut Func, Module, *const c_char) -> c_int,
    pub launch: unsafe extern "C" fn(Func, u32, u32, u32, u32, u32, u32, u32, Stream, *mut *mut c_void, *mut *mut c_void) -> c_int,
    pub func_set_attribute: unsafe extern "C" fn(*const c_void, c_int, c_int) -> c_int,
    pub error_string: unsafe extern "C" fn(c_int) -> *const c_char,
    pub vmm: Option<Vmm>,
    _lib: Library,
}

/// The runtime, once it has loaded. Kept for the process: after the library has been unloaded, `hipInit` in a fresh
/// copy finds no device. Dropping the last handle left the library mapped, and the next `dlclose` of any other
/// library took it out, such as a Vulkan device closing.
static HIP: OnceLock<Arc<Hip>> = OnceLock::new();

impl Hip {
    /// The runtime, or an error naming what was missing. "HIP init" lets `backend::open` fall back to Vulkan.
    pub fn open() -> anyhow::Result<Arc<Hip>> {
        if let Some(h) = HIP.get() { return Ok(h.clone()) }
        let want = candidates(std::env::var_os("STRATA_HIP").map(Into::into), HIP_NAMES, "amdhip64");
        let mut tried = Vec::new();
        for path in &want {
            if let Ok(lib) = unsafe { load(path) } {
                if let Some(h) = unsafe { Self::bind(lib) } { return Ok(HIP.get_or_init(|| Arc::new(h)).clone()); }
                tried.push(format!("{}: missing symbols", path.display()));
            } else {
                tried.push(format!("{}: not loadable", path.display()));
            }
        }
        Err(anyhow::anyhow!("no HIP runtime: {}", tried.join(", "))).context("HIP init")
    }

    unsafe fn sym<T: Copy>(lib: &Library, name: &str) -> Option<T> {
        let s = unsafe { lib.get::<T>(format!("{name}\0").as_bytes()).ok() }?;
        Some(*s)
    }

    unsafe fn bind_vmm(lib: &Library) -> Option<Vmm> {
        macro_rules! g { ($n:literal) => { unsafe { Self::sym(lib, $n)? } } }
        Some(Vmm {
            reserve: g!("hipMemAddressReserve"), free: g!("hipMemAddressFree"), create: g!("hipMemCreate"), release: g!("hipMemRelease"),
            map: g!("hipMemMap"), unmap: g!("hipMemUnmap"), set_access: g!("hipMemSetAccess"), sync: g!("hipDeviceSynchronize"),
        })
    }

    unsafe fn bind(lib: Library) -> Option<Hip> {
        macro_rules! g { ($n:literal) => { unsafe { Self::sym(&lib, $n)? } } }
        Some(Hip {
            vmm: unsafe { Self::bind_vmm(&lib) },
            init: g!("hipInit"),
            device_count: g!("hipGetDeviceCount"),
            set_device: g!("hipSetDevice"),
            set_device_flags: g!("hipSetDeviceFlags"),
            device_name: g!("hipDeviceGetName"),
            device_attribute: g!("hipDeviceGetAttribute"),
            mem_get_info: g!("hipMemGetInfo"),
            malloc: g!("hipMalloc"),
            free: g!("hipFree"),
            memset_async: g!("hipMemsetAsync"),
            memcpy: g!("hipMemcpy"),
            memcpy_async: g!("hipMemcpyAsync"),
            stream_create: g!("hipStreamCreateWithFlags"),
            stream_destroy: g!("hipStreamDestroy"),
            stream_sync: g!("hipStreamSynchronize"),
            stream_begin_capture: g!("hipStreamBeginCapture"),
            stream_end_capture: g!("hipStreamEndCapture"),
            stream_is_capturing: g!("hipStreamIsCapturing"),
            graph_instantiate: g!("hipGraphInstantiateWithFlags"),
            graph_launch: g!("hipGraphLaunch"),
            graph_exec_destroy: g!("hipGraphExecDestroy"),
            graph_destroy: g!("hipGraphDestroy"),
            event_create: g!("hipEventCreateWithFlags"),
            event_record: g!("hipEventRecord"),
            event_sync: g!("hipEventSynchronize"),
            event_query: g!("hipEventQuery"),
            event_destroy: g!("hipEventDestroy"),
            stream_wait_event: g!("hipStreamWaitEvent"),
            host_malloc: g!("hipHostMalloc"),
            host_free: g!("hipHostFree"),
            host_device_ptr: g!("hipHostGetDevicePointer"),
            host_register: g!("hipHostRegister"),
            host_unregister: g!("hipHostUnregister"),
            module_load: g!("hipModuleLoadData"),
            module_unload: g!("hipModuleUnload"),
            function: g!("hipModuleGetFunction"),
            launch: g!("hipModuleLaunchKernel"),
            func_set_attribute: g!("hipFuncSetAttribute"),
            error_string: g!("hipGetErrorString"),
            _lib: lib,
        })
    }

    pub fn err(&self, code: c_int) -> String {
        let s = unsafe { (self.error_string)(code) };
        if s.is_null() { return format!("hip error {code}") }
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    }

    pub fn check(&self, code: c_int, what: &str) -> anyhow::Result<()> {
        if code == HIP_SUCCESS { return Ok(()) }
        bail!("{what}: {}", self.err(code))
    }

    /// The device's `gfxNNNN` target, from `hipDeviceProp_t`'s `gcnArchName`. `STRATA_HIP_ARCH` overrides it.
    /// ROCm 7 dropped the `hipDeviceAttributeArch`/`GcnArchName` attributes, so the property struct is the only
    /// source; it is version-specific, hence the field-length and shape check before the value is trusted.
    pub fn arch(&self, device: c_int) -> anyhow::Result<String> {
        if let Ok(a) = std::env::var("STRATA_HIP_ARCH") { return Ok(a) }
        if let Some(a) = self.prop_arch(device) { return Ok(a) }
        bail!("cannot read the device's gfx architecture; set STRATA_HIP_ARCH (e.g. gfx1201)")
    }

    /// The device property struct is version-specific (`hipDeviceProp_t` and `hipDeviceProp_tR0600` differ, and ROCm 7
    /// resolves `hipGetDeviceProperties` to the latter), so the target name is found by shape inside the struct
    /// instead of at a fixed offset: the first `gfxNNNN`-looking string, validated.
    fn prop_arch(&self, device: c_int) -> Option<String> {
        // Resolved here and not in `bind`: this is the only use, and a missing symbol must not fail the backend.
        let f: unsafe extern "C" fn(*mut c_void, c_int) -> c_int = unsafe { Self::sym(&self._lib, "hipGetDeviceProperties") }?;
        let mut buf = vec![0u64; PROP_BUF / 8];
        let r = unsafe { f(buf.as_mut_ptr().cast(), device) };
        if r != HIP_SUCCESS { return None }
        find_gfx(unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), PROP_BUF) })
    }

    /// The device's PCI address as sysfs names it ("0000:0c:00.0"), or None when the runtime does not give it.
    pub fn pci_bus_id(&self, device: c_int) -> Option<String> {
        let f: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int = unsafe { Self::sym(&self._lib, "hipDeviceGetPCIBusId") }?;
        let mut buf = [0 as c_char; 64];
        if unsafe { f(buf.as_mut_ptr(), 64, device) } != HIP_SUCCESS { return None }
        Some(unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().to_lowercase())
    }

    pub fn device_name(&self, device: c_int) -> String {
        let mut buf = [0 as c_char; 256];
        let r = unsafe { (self.device_name)(buf.as_mut_ptr(), 256, device) };
        if r != HIP_SUCCESS { return "AMD GPU".into() }
        unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
    }

    pub fn attribute(&self, attr: c_int, device: c_int) -> anyhow::Result<c_int> {
        let mut v = 0;
        self.check(unsafe { (self.device_attribute)(&mut v, attr, device) }, "hipDeviceGetAttribute")?;
        Ok(v)
    }
}

pub struct Rtc {
    version: unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int,
    create: unsafe extern "C" fn(*mut RtcProgram, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int,
    compile: unsafe extern "C" fn(RtcProgram, c_int, *const *const c_char) -> c_int,
    log_size: unsafe extern "C" fn(RtcProgram, *mut usize) -> c_int,
    log: unsafe extern "C" fn(RtcProgram, *mut c_char) -> c_int,
    code_size: unsafe extern "C" fn(RtcProgram, *mut usize) -> c_int,
    code: unsafe extern "C" fn(RtcProgram, *mut c_char) -> c_int,
    destroy: unsafe extern "C" fn(*mut RtcProgram) -> c_int,
    error_string: unsafe extern "C" fn(c_int) -> *const c_char,
    lib_path: PathBuf,
    _lib: Library,
}

static RTC: OnceLock<Result<Rtc, String>> = OnceLock::new();

impl Rtc {
    /// The library, or which paths were tried and why each failed.
    pub fn get() -> Result<&'static Rtc, &'static str> { RTC.get_or_init(Self::open).as_ref().map_err(|e| e.as_str()) }

    fn open() -> Result<Rtc, String> {
        let want = candidates(std::env::var_os("STRATA_HIPRTC").map(Into::into), HIPRTC_NAMES, "hiprtc");
        let mut tried = Vec::new();
        for path in &want {
            let lib = match unsafe { load(path) } {
                Ok(l) => l,
                Err(e) => { tried.push(format!("{}: not loadable ({e})", path.display())); continue }
            };
            unsafe {
                macro_rules! g { ($n:literal) => { match Self::sym(&lib, $n) { Some(f) => f, None => { tried.push(format!("{}: no {}", path.display(), $n)); continue } } } }
                return Ok(Rtc {
                    version: g!("hiprtcVersion"),
                    create: g!("hiprtcCreateProgram"),
                    compile: g!("hiprtcCompileProgram"),
                    log_size: g!("hiprtcGetProgramLogSize"),
                    log: g!("hiprtcGetProgramLog"),
                    code_size: g!("hiprtcGetCodeSize"),
                    code: g!("hiprtcGetCode"),
                    destroy: g!("hiprtcDestroyProgram"),
                    error_string: g!("hiprtcGetErrorString"),
                    lib_path: path.clone(),
                    _lib: lib,
                });
            }
        }
        Err(format!("no hiprtc: {}", tried.join(", ")))
    }

    unsafe fn sym<T: Copy>(lib: &Library, name: &str) -> Option<T> {
        let s = unsafe { lib.get::<T>(format!("{name}\0").as_bytes()).ok() }?;
        Some(*s)
    }

    pub fn version(&self) -> (i32, i32) {
        let (mut maj, mut min) = (0, 0);
        unsafe { (self.version)(&mut maj, &mut min) };
        (maj, min)
    }

    fn err(&self, code: c_int) -> String {
        let s = unsafe { (self.error_string)(code) };
        if s.is_null() { return format!("hiprtc error {code}") }
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    }

    /// Directories holding `hip/hip_runtime.h`: hiprtc compiles a string in a scratch directory, so the ROCm headers
    /// have to be named. Found next to the loaded `libhiprtc` and through the environment.
    fn include_dirs(&self) -> Vec<PathBuf> {
        let mut v = Vec::new();
        for k in ["ROCM_PATH", "HIP_PATH"] {
            if let Some(p) = std::env::var_os(k) { v.push(PathBuf::from(p).join("include")); }
        }
        if let Some(dir) = self.lib_path.parent() {
            // libhiprtc.so -> <root>/lib, headers in <root>/include (also <root>/include/hip).
            v.push(dir.join("../include"));
        }
        for p in ["/opt/rocm/include", "/usr/include", "/usr/local/include"] { v.push(PathBuf::from(p)); }
        v.retain(|p| p.join("hip/hip_runtime.h").exists());
        v
    }

    /// Compile `src` to an AMDGPU code object for `arch` (`gfx1201`). `name` only labels diagnostics.
    pub fn compile(&self, src: &str, name: &str, arch: &str, extra: &[&str]) -> anyhow::Result<Vec<u8>> {
        let csrc = std::ffi::CString::new(src).context("kernel source contains a NUL byte")?;
        let cname = std::ffi::CString::new(name)?;
        let mut prog: RtcProgram = std::ptr::null_mut();
        let code = unsafe { (self.create)(&mut prog, csrc.as_ptr(), cname.as_ptr(), 0, std::ptr::null(), std::ptr::null()) };
        if code != HIP_SUCCESS { bail!("hiprtcCreateProgram: {}", self.err(code)) }
        let guard = ProgGuard { prog, destroy: self.destroy };
        let mut opts: Vec<std::ffi::CString> = vec![
            std::ffi::CString::new(format!("--offload-arch={arch}"))?,
        ];
        for o in CODEGEN_OPTS { opts.push(std::ffi::CString::new(o)?); }
        if arch.starts_with("gfx10") {
            opts.push(std::ffi::CString::new("-mno-wavefrontsize64")?);
        }
        for dir in self.include_dirs() { opts.push(std::ffi::CString::new(format!("-I{}", dir.display()))?); }
        for e in extra { opts.push(std::ffi::CString::new(*e)?); }
        let ptrs: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();
        let code = unsafe { (self.compile)(guard.prog, ptrs.len() as c_int, ptrs.as_ptr()) };
        let mut logsize = 0usize;
        unsafe { (self.log_size)(guard.prog, &mut logsize) };
        if logsize > 1 {
            let mut log = vec![0 as c_char; logsize];
            unsafe { (self.log)(guard.prog, log.as_mut_ptr()) };
            let text = unsafe { CStr::from_ptr(log.as_ptr()) }.to_string_lossy();
            if code != HIP_SUCCESS { bail!("hiprtc ({arch}): {}\n{}", self.err(code), text.trim_end()) }
            let text = text.trim_end();
            if !text.is_empty() { eprintln!("hiprtc {name} ({arch}): {text}") }
        } else if code != HIP_SUCCESS {
            bail!("hiprtc ({arch}): {}", self.err(code))
        }
        let mut n = 0usize;
        unsafe { (self.code_size)(guard.prog, &mut n) };
        anyhow::ensure!(n > 0, "hiprtc produced no code for {arch}");
        let mut code_obj = vec![0u8; n];
        let r = unsafe { (self.code)(guard.prog, code_obj.as_mut_ptr().cast()) };
        if r != HIP_SUCCESS { bail!("hiprtcGetCode: {}", self.err(r)) }
        Ok(code_obj)
    }
}

struct ProgGuard {
    prog: RtcProgram,
    destroy: unsafe extern "C" fn(*mut RtcProgram) -> c_int,
}

impl Drop for ProgGuard {
    fn drop(&mut self) { unsafe { (self.destroy)(&mut self.prog) }; }
}

#[cfg(test)]
mod tests {
    use super::find_gfx;

    /// The name is found at the end of the buffer without reading past it, a short `gfx` is passed over, and a
    /// buffer without one gives None.
    #[test]
    fn find_gfx_reads_only_inside_the_buffer() {
        let mut b = vec![0u8; 64];
        b[8..11].copy_from_slice(b"gfx");
        b[56..63].copy_from_slice(b"gfx1201");
        assert_eq!(find_gfx(&b).as_deref(), Some("gfx1201"));
        assert_eq!(find_gfx(&b[..60]), None);
        let mut tail = vec![0u8; 61];
        tail[52..61].copy_from_slice(b"gfx1100ab");
        assert_eq!(find_gfx(&tail).as_deref(), Some("gfx1100ab"));
        assert_eq!(find_gfx(&[0u8; 32]), None);
    }
}
