//! Runtime MSL compilation (`MTLDevice::newLibraryWithSource`), Function Constants specialization,
//! PSO validation, and `MTLBinaryArchive` disk persistence.

use crate::metal::residency::{
    MetalBinaryArchive, MetalComputePipelineState, MetalDevice, MetalLibrary,
};
use anyhow::{Context, ensure};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString, NSURL};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLCompileOptions, MTLComputePipelineDescriptor,
    MTLComputePipelineState, MTLDataType, MTLDevice, MTLFunctionConstantValues, MTLLanguageVersion,
    MTLLibrary, MTLPipelineOption,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const CACHE_SCHEMA_VERSION: u32 = 1;
const SHADER_ABI_VERSION: u32 = 1;

static ARCHIVE_IO_LOCK: Mutex<()> = Mutex::new(());
static ARCHIVE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Supported Function Constant values passed when specializing an MSL kernel.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MetalConst {
    U32(u32, u32),
    I32(u32, i32),
    Bool(u32, bool),
    F32Bits(u32, u32),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PipelineKey {
    lib_name: &'static str,
    func_name: String,
    constants: Vec<MetalConst>,
    max_tg_threads: usize,
}

#[derive(Clone)]
pub struct CompiledPipeline {
    pub(crate) pso: MetalComputePipelineState,
    pub(crate) max_threads: usize,
    pub(crate) max_threads_per_tg_dim: [usize; 3],
    pub(crate) simd_multiple: bool,
    pub(crate) static_smem: usize,
    pub(crate) max_tg_mem: usize,
    pub(crate) label: Arc<str>,
}

impl CompiledPipeline {
    pub fn max_threads(&self) -> usize {
        self.max_threads
    }

    pub fn static_smem(&self) -> usize {
        self.static_smem
    }

    /// Centralized launch validation shared by `dispatch_builtin`, `dispatch_bytes`, and `dispatch_compiled`.
    pub(crate) fn validate_launch(&self, threads: [usize; 3], dynamic_smem: usize) -> anyhow::Result<()> {
        let tg_threads = threads[0]
            .checked_mul(threads[1])
            .and_then(|v| v.checked_mul(threads[2]))
            .ok_or_else(|| anyhow::anyhow!("metal: '{}' threadgroup size overflow: {threads:?}", self.label))?;
        for (dim, (&t, &limit)) in threads.iter().zip(self.max_threads_per_tg_dim.iter()).enumerate() {
            ensure!(
                t <= limit,
                "metal: '{}' threadgroup dim {dim} size {t} exceeds device limit {limit}",
                self.label
            );
        }
        ensure!(
            tg_threads <= self.max_threads,
            "metal: '{}' threadgroup threads {tg_threads} exceeds maxTotalThreadsPerThreadgroup {}",
            self.label,
            self.max_threads
        );
        if self.simd_multiple && tg_threads > 0 {
            ensure!(
                tg_threads % 32 == 0,
                "metal: '{}' requires threadgroup size multiple of 32 (got {tg_threads})",
                self.label
            );
        }
        let aligned_dyn = if dynamic_smem == 0 {
            0
        } else {
            dynamic_smem
                .checked_next_multiple_of(16)
                .ok_or_else(|| anyhow::anyhow!("metal: '{}' dynamic threadgroup memory overflow ({dynamic_smem} B)", self.label))?
        };
        let total_smem = self
            .static_smem
            .checked_add(aligned_dyn)
            .ok_or_else(|| anyhow::anyhow!("metal: '{}' total threadgroup memory overflow", self.label))?;
        ensure!(
            total_smem <= self.max_tg_mem,
            "metal: '{}' threadgroup memory {total_smem} B (static {} + aligned dyn {aligned_dyn}) exceeds limit {} B",
            self.label,
            self.static_smem,
            self.max_tg_mem
        );
        Ok(())
    }
}

/// Manages compiled Metal shader libraries, specialized PSOs, and persistent `MTLBinaryArchive` caching.
pub(crate) struct PipelineManager {
    device: MetalDevice,
    archive_path: PathBuf,
    state: Mutex<PipelineState>,
}

struct PipelineState {
    libraries: HashMap<&'static str, (u64, MetalLibrary)>,
    pipelines: HashMap<PipelineKey, CompiledPipeline>,
    archive: Option<MetalBinaryArchive>,
    archive_dirty: bool,
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn os_build_tag() -> String {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> std::ffi::c_int;
    }
    let mut buf = [0u8; 64];
    let mut len = buf.len();
    let ok = unsafe { sysctlbyname(c"kern.osversion".as_ptr(), buf.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0) };
    if ok == 0 && len > 1 {
        let s = &buf[..len - 1];
        return String::from_utf8_lossy(s).into_owned();
    }
    "unknown".into()
}

fn cache_dir() -> PathBuf {
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg).join("rusting_strata").join("metal");
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home).join("Library").join("Caches").join("rusting_strata").join("metal");
    }
    std::env::temp_dir().join("rusting_strata_metal")
}

fn open_or_create_archive(
    device: &ProtocolObject<dyn MTLDevice>,
    path: &PathBuf,
) -> Option<Retained<ProtocolObject<dyn MTLBinaryArchive>>> {
    let _io_guard = ARCHIVE_IO_LOCK.lock().unwrap();
    autoreleasepool(|_| {
        let desc = MTLBinaryArchiveDescriptor::new();
        if path.exists() {
            let p_str = NSString::from_str(&path.to_string_lossy());
            let url = NSURL::fileURLWithPath(&p_str);
            desc.setUrl(Some(&url));
            if let Ok(arch) = device.newBinaryArchiveWithDescriptor_error(&desc) {
                return Some(arch);
            }
            // Corrupt or incompatible binary archive: remove and recreate cleanly.
            let _ = std::fs::remove_file(path);
            desc.setUrl(None);
        }
        device.newBinaryArchiveWithDescriptor_error(&desc).ok()
    })
}

impl PipelineManager {
    pub(crate) fn new(device: Retained<ProtocolObject<dyn MTLDevice>>) -> Self {
        let key_str = format!(
            "v{}_abi{}_reg{:x}_{}_{}_msl32",
            CACHE_SCHEMA_VERSION,
            SHADER_ABI_VERSION,
            device.registryID(),
            device.name(),
            os_build_tag(),
        );
        let key_hash = fnv1a_64(key_str.as_bytes());
        let dir = cache_dir();
        let _ = std::fs::create_dir_all(&dir);
        let archive_path = dir.join(format!("archive_{key_hash:016x}.metallib"));
        let archive = open_or_create_archive(&device, &archive_path).map(MetalBinaryArchive);
        Self {
            device: MetalDevice(device),
            archive_path,
            state: Mutex::new(PipelineState {
                libraries: HashMap::new(),
                pipelines: HashMap::new(),
                archive,
                archive_dirty: false,
            }),
        }
    }

    /// Compile (or reuse cached) an MSL library from source string.
    pub(crate) fn ensure_library(&self, lib_name: &'static str, source: &str) -> anyhow::Result<std::time::Duration> {
        self.ensure_library_opts(lib_name, source, true)
    }

    pub(crate) fn ensure_library_opts(
        &self,
        lib_name: &'static str,
        source: &str,
        fast_math: bool,
    ) -> anyhow::Result<std::time::Duration> {
        let src_hash = fnv1a_64(source.as_bytes()) ^ u64::from(fast_math);
        {
            let st = self.state.lock().unwrap();
            if let Some((h, _)) = st.libraries.get(lib_name) {
                if *h == src_hash {
                    return Ok(std::time::Duration::ZERO);
                }
            }
        }
        let t0 = std::time::Instant::now();
        let lib = autoreleasepool(|_| {
            let opts = MTLCompileOptions::new();
            opts.setLanguageVersion(MTLLanguageVersion::Version3_2);
            #[allow(deprecated)]
            opts.setFastMathEnabled(fast_math);
            let ns_src = NSString::from_str(source);
            self.device
                .0
                .newLibraryWithSource_options_error(&ns_src, Some(&opts))
                .map_err(|e| anyhow::anyhow!("metal: MSL compilation failed for library '{lib_name}': {e:?}"))
        })?;
        let elapsed = t0.elapsed();
        let mut st = self.state.lock().unwrap();
        st.libraries.insert(lib_name, (src_hash, MetalLibrary(lib)));
        // Invalidate any stale pipelines belonging to a recompiled library with a different source hash.
        st.pipelines.retain(|k, _| k.lib_name != lib_name);
        Ok(elapsed)
    }

    /// Specialize, validate, and cache a compute pipeline from an already-loaded library.
    /// Returns `(pipeline, cache_hit)`.
    pub(crate) fn get_or_create_pipeline(
        &self,
        lib_name: &'static str,
        func_name: &str,
        constants: &[MetalConst],
        max_tg_threads: usize,
        dynamic_smem: usize,
    ) -> anyhow::Result<(CompiledPipeline, bool)> {
        let key = PipelineKey {
            lib_name,
            func_name: func_name.to_owned(),
            constants: constants.to_vec(),
            max_tg_threads,
        };
        let aligned_dyn = if dynamic_smem == 0 {
            0
        } else {
            dynamic_smem
                .checked_next_multiple_of(16)
                .ok_or_else(|| anyhow::anyhow!("metal: pipeline {lib_name}::{func_name} dynamic smem overflow ({dynamic_smem} B)"))?
        };
        let mut st = self.state.lock().unwrap();
        if let Some(p) = st.pipelines.get(&key) {
            let total_smem = p
                .static_smem
                .checked_add(aligned_dyn)
                .ok_or_else(|| anyhow::anyhow!("metal: pipeline {lib_name}::{func_name} total smem overflow"))?;
            ensure!(
                total_smem <= p.max_tg_mem,
                "metal: pipeline {lib_name}::{func_name} needs {total_smem} B threadgroup memory (limit {} B)",
                p.max_tg_mem
            );
            return Ok((p.clone(), true));
        }

        let lib = st
            .libraries
            .get(lib_name)
            .with_context(|| format!("metal: library '{lib_name}' not loaded"))?
            .1
             .0
            .clone();

        let simd_multiple = max_tg_threads > 0 && max_tg_threads % 32 == 0;
        let (pso, archive_added) = autoreleasepool(|_| {
            let ns_fn = NSString::from_str(func_name);
            let func = if constants.is_empty() {
                lib.newFunctionWithName(&ns_fn)
                    .with_context(|| format!("metal: function '{func_name}' not found in '{lib_name}'"))?
            } else {
                let fcv = MTLFunctionConstantValues::new();
                for c in constants {
                    unsafe {
                        match *c {
                            MetalConst::U32(idx, v) => fcv.setConstantValue_type_atIndex(
                                std::ptr::NonNull::from(&v).cast(),
                                MTLDataType::UInt,
                                idx as usize,
                            ),
                            MetalConst::I32(idx, v) => fcv.setConstantValue_type_atIndex(
                                std::ptr::NonNull::from(&v).cast(),
                                MTLDataType::Int,
                                idx as usize,
                            ),
                            MetalConst::Bool(idx, v) => fcv.setConstantValue_type_atIndex(
                                std::ptr::NonNull::from(&v).cast(),
                                MTLDataType::Bool,
                                idx as usize,
                            ),
                            MetalConst::F32Bits(idx, bits) => {
                                let f = f32::from_bits(bits);
                                fcv.setConstantValue_type_atIndex(
                                    std::ptr::NonNull::from(&f).cast(),
                                    MTLDataType::Float,
                                    idx as usize,
                                );
                            }
                        }
                    }
                }
                lib.newFunctionWithName_constantValues_error(&ns_fn, &fcv)
                    .map_err(|e| anyhow::anyhow!("metal: function specialization '{lib_name}::{func_name}' failed: {e:?}"))?
            };

            let desc = MTLComputePipelineDescriptor::new();
            desc.setComputeFunction(Some(&func));
            if max_tg_threads > 0 {
                desc.setMaxTotalThreadsPerThreadgroup(max_tg_threads);
                unsafe { desc.setThreadGroupSizeIsMultipleOfThreadExecutionWidth(simd_multiple) };
            }
            if let Some(arch) = &st.archive {
                let arr = NSArray::from_slice(&[&*arch.0]);
                desc.setBinaryArchives(Some(&arr));
            }

            let pso = self
                .device
                .0
                .newComputePipelineStateWithDescriptor_options_reflection_error(&desc, MTLPipelineOption::None, None)
                .map_err(|e| anyhow::anyhow!("metal: PSO creation failed for '{lib_name}::{func_name}': {e:?}"))?;

            let archive_added = st
                .archive
                .as_ref()
                .is_some_and(|arch| arch.0.addComputePipelineFunctionsWithDescriptor_error(&desc).is_ok());

            Ok::<_, anyhow::Error>((pso, archive_added))
        })?;

        let simd_w = pso.threadExecutionWidth();
        ensure!(
            simd_w == 32,
            "metal: expected SIMD width 32 on '{lib_name}::{func_name}', got {simd_w}"
        );
        let pso_max_threads = pso.maxTotalThreadsPerThreadgroup();
        if max_tg_threads > 0 {
            ensure!(
                max_tg_threads <= pso_max_threads,
                "metal: '{lib_name}::{func_name}' requested {max_tg_threads} threads/tg > max {pso_max_threads}"
            );
        }
        let static_smem = pso.staticThreadgroupMemoryLength();
        let dev_smem_limit = self.device.0.maxThreadgroupMemoryLength() as usize;
        let total_smem = static_smem
            .checked_add(aligned_dyn)
            .ok_or_else(|| anyhow::anyhow!("metal: '{lib_name}::{func_name}' total threadgroup memory overflow"))?;
        ensure!(
            total_smem <= dev_smem_limit,
            "metal: '{lib_name}::{func_name}' threadgroup memory {total_smem} B (static {static_smem} + aligned dyn {aligned_dyn}) exceeds {dev_smem_limit} B"
        );
        let max_dim = self.device.0.maxThreadsPerThreadgroup();
        let max_threads_per_tg_dim = [max_dim.width, max_dim.height, max_dim.depth];

        if archive_added {
            st.archive_dirty = true;
        }

        let label: Arc<str> = if constants.is_empty() {
            Arc::from(func_name)
        } else {
            let mut s = String::from(func_name);
            s.push('(');
            for (i, c) in constants.iter().enumerate() {
                if i > 0 { s.push(','); }
                match c {
                    MetalConst::U32(_, v) => s.push_str(&v.to_string()),
                    MetalConst::I32(_, v) => s.push_str(&v.to_string()),
                    MetalConst::Bool(_, v) => s.push_str(if *v { "1" } else { "0" }),
                    MetalConst::F32Bits(_, v) => s.push_str(&format!("{:#x}", v)),
                }
            }
            s.push(')');
            Arc::from(s)
        };
        let compiled = CompiledPipeline {
            pso: MetalComputePipelineState(pso),
            max_threads: pso_max_threads,
            max_threads_per_tg_dim,
            simd_multiple,
            static_smem,
            max_tg_mem: dev_smem_limit,
            label,
        };
        st.pipelines.insert(key, compiled.clone());
        Ok((compiled, false))
    }

    pub(crate) fn clear_memory_cache(&self) {
        let mut st = self.state.lock().unwrap();
        st.pipelines.clear();
        st.libraries.clear();
    }

    pub(crate) fn archive_path(&self) -> &PathBuf {
        &self.archive_path
    }

    /// Persist dirty `MTLBinaryArchive` atomically via temp file + rename.
    pub(crate) fn flush_archive(&self) -> anyhow::Result<()> {
        let mut st = self.state.lock().unwrap();
        if !st.archive_dirty {
            return Ok(());
        }
        let Some(arch) = &st.archive else {
            return Ok(());
        };
        let _io_guard = ARCHIVE_IO_LOCK.lock().unwrap();
        let seq = ARCHIVE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = self
            .archive_path
            .with_extension(format!("metallib.{}.{}.tmp", std::process::id(), seq));
        let ser_res = autoreleasepool(|_| {
            let tmp_str = NSString::from_str(&tmp.to_string_lossy());
            let tmp_url = NSURL::fileURLWithPath(&tmp_str);
            arch.0
                .serializeToURL_error(&tmp_url)
                .map_err(|e| anyhow::anyhow!("metal: failed to serialize binary archive: {e:?}"))
        });
        if let Err(e) = ser_res {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        if let Err(e) = std::fs::rename(&tmp, &self.archive_path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e)
                .with_context(|| format!("metal: failed to replace archive {}", self.archive_path.display()));
        }
        st.archive_dirty = false;
        Ok(())
    }
}

impl Drop for PipelineManager {
    fn drop(&mut self) {
        let _ = self.flush_archive();
    }
}
