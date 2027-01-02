//! HIP (ROCm) backend: the same `kernels.cu` as `cuda`, with `STRATA_HIP` selecting its portable code paths, compiled
//! at run time by hiprtc for the device's `gfx` target and launched through the HIP runtime loaded by name (see
//! `ffi` and `compat.h`). No ROCm headers, no `hipcc`, no C++ build step: `cargo build --release` and `--backend hip`.
//!
//! The device side is one source: `kernels.cu` keeps its CUDA paths behind `#if !STRATA_HIP`, and `compat.h` supplies
//! what CUDA's headers give it for free. On RDNA the kernel is compiled as wave32 (lane = threadIdx.x & 31), which is
//! the assumption the source already makes about a warp.
//!
//! Status: the host layer and the wave32 device build are in place; ops are being wired up one family at a time
//! against the CPU reference (`cargo test --release hip`). Everything not yet ported returns an error naming the op,
//! so a run says exactly which kernel is missing instead of computing silently wrong numbers.

use crate::backend::{ATT_SPLITS, ATT_SPLITS_1, Backend, Buf, GpuTensor, GEMM_BM, HostSignal, MOE_GATE_X, SAME_W, SAME_X, SignalWaiter};
use crate::cuda::{AMAX_PARTS, TOPK_MAX_K, TOPK_MAX_ROWS, TOPK_PARTS, FA_BK, attn_prefill_smem_bk, dyn_shmem_need, kname, rpw_from, gemv_block_from, tuned};
use crate::quant::GgmlType;
use anyhow::{Context, bail};
use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::{Arc, LazyLock, Mutex};

/// `STRATA_STAGE_EARLY=N` (N > 0): prefill copies the next layer's predicted missed experts on a copy queue of their
/// own beside the layer's mixer (`copy_beside`). `gpu_model::prefill` reads the same variable for the window size.
static STAGE_EARLY: LazyLock<bool> = LazyLock::new(|| std::env::var("STRATA_STAGE_EARLY").ok().and_then(|v| v.trim().parse::<usize>().ok()).is_some_and(|n| n > 0));

fn copy_queue_enabled(stage_early: bool, stream_copy: bool) -> bool {
    stage_early || stream_copy
}
/// `copy_mark` events: more than the staging sections of one layer (`STRATA_STAGE_EARLY` up to 1024 experts).
const COPY_MARKS: usize = 64;
/// `STRATA_HIP_SYNC`: one sync per launch (see `Gpu::launch`).
static SYNC_EACH: LazyLock<bool> = LazyLock::new(|| std::env::var_os("STRATA_HIP_SYNC").is_some());
/// `STRATA_NO_GRAPH` / `STRATA_HIP_GRAPH=0`: run the forward every time instead of capturing it.
static NO_GRAPH: LazyLock<bool> = LazyLock::new(|| {
    std::env::var_os("STRATA_NO_GRAPH").is_some() || std::env::var("STRATA_HIP_GRAPH").map(|v| v == "0").unwrap_or(false)
});
/// `STRATA_HIP_TRACE`: name every launch before it goes out, so a fault that kills the process names the kernel.
static TRACE: LazyLock<bool> = LazyLock::new(|| std::env::var_os("STRATA_HIP_TRACE").is_some());
/// `STRATA_KPROF`: wall time of every kernel launch (the stream is drained before and after it), summed by kernel
/// name and launch shape and printed once, when the first `Gpu` drops (the table is all devices'). Debugging only: no
/// graphs, and every launch waits.
static KPROF: LazyLock<bool> = LazyLock::new(|| std::env::var_os("STRATA_KPROF").is_some());
static KPROF_T: Mutex<std::collections::BTreeMap<String, (f64, u64)>> = Mutex::new(std::collections::BTreeMap::new());

fn kprof_dump() {
    // Taken out, so the next device to drop finds it empty and does not print the same table again.
    let t = std::mem::take(&mut *KPROF_T.lock().unwrap());
    if t.is_empty() { return; }
    let mut v: Vec<_> = t.iter().collect();
    v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    let tot: f64 = v.iter().map(|e| e.1.0).sum();
    eprintln!("kprof: {:<44} {:>10} {:>8} {:>9} {:>6}", "kernel", "total ms", "calls", "avg us", "%");
    // Every row, not the top 30 as on CUDA: after a long prefill the decode kernels would all fall below the cut.
    for (n, (ms, c)) in v.iter() {
        eprintln!("kprof: {:<44} {:>10.2} {:>8} {:>9.2} {:>5.1}%", n, ms, c, ms * 1000.0 / *c as f64, 100.0 * ms / tot);
    }
    eprintln!("kprof: all kernels {:.2} ms over {} launches", tot, v.iter().map(|e| e.1.1).sum::<u64>());
}

/// The CU counts of the devices opened so far, by index: the dense GEMV sizes its launch by its own device's.
static N_CU: std::sync::RwLock<Vec<usize>> = std::sync::RwLock::new(Vec::new());
// The device the calling thread has selected: `hipSetDevice` is per-thread, so a worker thread that never selected
// the card runs its calls against device 0, where this card's streams, buffers and graphs are unknown.
thread_local! {
    static CURRENT_DEV: std::cell::Cell<i32> = const { std::cell::Cell::new(-1) };
}

mod ffi;
mod portions;

pub struct Gpu {
    /// The runtime, shared with every allocation and graph so none of them outlives the library that frees it.
    hip: Arc<ffi::Hip>,
    device: usize,
    adapters: crate::backend::AdapterSteps,
    stream: ffi::Stream,
    /// The copy queue of `htod_side`, and the events its marks are recorded in (reused round robin: a wait already
    /// queued keeps the record it saw).
    side: ffi::Stream,
    /// The queue of `dtoh`. The plain `hipMemcpy` would use the process's default stream, which the runtime refuses
    /// (`hipErrorStreamCaptureImplicit`) while any thread captures a graph, and the capture fails too.
    reads: ffi::Stream,
    marks: Vec<Event>,
    next_mark: std::sync::atomic::AtomicUsize,
    /// Host ranges `pin_host` registered (start, end, the device address of start or 0): `htod` copies from them
    /// directly, and `host_ptr` hands kernels the device address.
    pinned: std::sync::RwLock<Vec<(usize, usize, u64, bool)>>,
    /// The host ranges `alloc_host_mapped` gave out (start, end), which the DMA reads in place as well.
    homes: Homes,
    /// Inside `beside`: `htod` copies go to `side` instead of `stream`.
    beside: std::sync::atomic::AtomicBool,
    /// The mark of the last `beside`'s copies on `side`; the next `beside` makes the main queue wait on it.
    beside_lag: Mutex<Option<usize>>,
    /// The queue of `copy_beside` (`STRATA_STAGE_EARLY`), the flag that routes `htod` to it inside one, and the event
    /// `copy_join` waits on: its own, not a ring mark, because the mixer's marks between the two could wrap the ring
    /// and re-record the slot at an earlier point than the copies.
    copyq: ffi::Stream,
    copying: std::sync::atomic::AtomicBool,
    stream_copy: std::sync::atomic::AtomicBool,
    /// `stage_many`'s copies may be running on `copyq`: the kernels' stream then moves its data by `copy_words`.
    staging_out: std::sync::atomic::AtomicBool,
    /// The events of `kick_signal`, reused round robin, how many were made, and the mark that a signal is this card's.
    signals: Arc<Signals>,
    /// The memory bound in portions, for the copies that cross it.
    pieces: Arc<portions::Pieces>,
    /// The marks of `stage_many` (`STAGED` + slot), a ring of their own: the prompt waits for one two layers after it was
    /// recorded, with the compute marks of those layers between.
    stage_marks: Vec<Event>,
    next_stage: std::sync::atomic::AtomicUsize,
    copy_ev: Event,
    copy_pending: std::sync::atomic::AtomicBool,
    /// `copy_mark`'s events, a ring of their own: only `copyq` records them, one per staged group of a layer, and
    /// each wait is queued before the next layer's copies record again.
    copy_marks: Vec<Event>,
    next_copy_mark: std::sync::atomic::AtomicUsize,
    /// The loaded kernels: `fns` point into it.
    module: ffi::Module,
    fns: HashMap<String, ffi::Func>,
    /// "gfx1201": the target hiprtc compiled for.
    arch: String,
    /// `--kv q8` (the kernels were compiled with `KV_MODE` 0 or 1; HIP has no q4/q2 cache rows).
    /// (0 = f16, 1 = q8, 2 = q4, 3 = q2, 4 = turbo4, 5 = turbo3, 6 = turbo2).
    pub kv_mode: u32,
    pub kv_k_mode: u32,
    pub kv_v_mode: u32,
    /// The Inkling 2 kernel-choice flags (`STRATA_DS_FAST_KERNELS` and friends), read once at creation.
    flags: crate::cuda::InkFlags,
    /// The card's PCI address ("0000:0c:00.0"), read once: `mem_info` finds the card's sysfs entry by it.
    pci: Option<String>,
    /// Opt-in shared memory per block on this device (64 KiB on RDNA).
    max_smem: usize,
    /// VRAM `alloc` keeps free (`Backend::set_vram_margin`), in bytes.
    margin: std::sync::atomic::AtomicUsize,
    /// What `alloc`'s buffers gave back lately, which the driver's counter still shows as used (`mem_info`).
    freed: Arc<RecentFrees>,
    /// Compute units (or workgroup processors), for key splits in kernels that loop over a query's keys.
    sms: usize,
    /// Kernels that only exist on the matrix cores, fixed at creation with the source they were compiled from:
    /// `mla_attn_wmma` (WMMA compiled in, `STRATA_MLA_SIMT` unset) and `idx_score_wmma` (also `STRATA_IDX_WMMA=1`).
    mla_wmma: bool,
    /// WMMA compiled in, for the kernels without a switch of their own (`attn_sel_split_wmma`).
    wmma: bool,
    idx_wmma: bool,
    /// `attn_prefill_gather_wmma` (gfx12 WMMA compiled in, only with `STRATA_QSA_GATHER_WMMA=1`: its output is not bit-identical to the fp32 gather): the QSA gather on the matrix cores
    /// for f16 or q8 caches, hd 256, groups of up to 16; any other shape keeps `attn_prefill_gather`.
    gather_wmma: bool,
    /// `gemmi_r_*` is compiled in and runs the large int8 prompt GEMMs instead of `gemmi_*` (`gemmi_r_arch`, `STRATA_HIP_WMMA` on).
    gemmi_r: bool,
    gemmi_r_runs: std::sync::atomic::AtomicUsize,
    dp4a: bool,
    /// Dense prompt GEMMs of MXFP8 matrices on the E4M3 matrix cores (gfx12, only with `STRATA_HIP_FP8_GEMM=1`): x is
    /// rounded to E4M3, so the results differ from the f16 products', which are the BF16 matrix's to the bit.
    fp8_gemm: bool,
    /// Scratch of `argmax_rows` (its partials) and `topk_rows` (its output, then its partials).
    am: Buf,
    /// Scratch of the multi-block QSA selection (`qsa_sel_*` in kernels.cu): `QSEL_ROW` ints for each of `QSEL_ROWS`
    /// rows. Made zeroed with the backend, because a step cannot allocate while its graph records, and the kernels
    /// rely on the histograms in it being zero between calls (`qsa_sel_write` clears them again).
    qsel: Buf,
    /// The device route's step on the kernels' stream (`RouteWait`).
    route: RouteWait,
    /// Recorded graphs by `Backend::graph` key.
    graphs: Mutex<HashMap<u64, Graph>>,
    /// Set when a capture or instantiate on this device failed for want of memory: captures are then skipped here and
    /// every forward runs its ops directly. Per device, so one card's out-of-memory does not cost the others their
    /// graphs.
    graph_failed: std::sync::atomic::AtomicBool,
    /// Rope frequency tables, `base` and `n_rot` to the device buffer that holds them.
    fr: Mutex<(HashMap<(u32, usize), Buf>, Vec<(f32, usize)>)>,
    /// Pinned staging for large `htod`, used as a ring: the copy returns before its DMA, so the host fills the next
    /// region while the card reads the previous one (expert streaming in prefill).
    staging: Mutex<Staging>,
    blas: Option<ffi::Blas>,
    att_kv: std::cell::RefCell<Option<Buf>>,
    att_q: std::cell::RefCell<Option<Buf>>,
    att_s: std::cell::RefCell<Option<Buf>>,
    att_inv: std::cell::RefCell<Option<Buf>>,
    blas_w: std::cell::RefCell<Option<Buf>>,
    blas_x: std::cell::RefCell<Option<Buf>>,
    blas_y: std::cell::RefCell<Option<Buf>>,
    blas_idx: std::cell::RefCell<Option<(Buf, *mut u64, usize)>>,
    moe_plan: std::cell::RefCell<Option<(usize, usize, Vec<u32>, Vec<f32>)>>,
    /// q8 rows of the last integer GEMM's X (see quant_q8 in kernels.cu), grown on demand, and which x they hold
    /// (x, x_stride, n_x, cols) for a `SAME_X` call; None when they hold nothing.
    q8: Mutex<(Buf, Option<[u64; 4]>)>,
    /// The same for the routed experts' gate and up (`MOE_GATE_X`): their down GEMMs quantize other rows into `q8` in
    /// between, which would otherwise make every step quantize the layer's input again. As on CUDA (`moe_gate_q8`).
    q8_gate: Mutex<(Buf, Option<[u64; 4]>)>,
    /// Q6_K repack scratch (`STRATA_Q6K_REPACK=1`): (buf, weight ptr, rows, cols, byte stride) of the last repacked
    /// dense weight, or a None key.
    q6r: Mutex<(Buf, Option<[u64; 4]>)>,
}

// The HIP handles are raw pointers but the runtime is thread-safe for the calls the backend makes, and `Backend`
// requires `Send`: transfers, launches and synchronization may come from any thread.
unsafe impl Send for Gpu {}

struct Graph {
    exec: ffi::GraphExec,
    graph: ffi::Graph,
    hip: Arc<ffi::Hip>,
}

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            (self.hip.graph_exec_destroy)(self.exec);
            (self.hip.graph_destroy)(self.graph);
        }
    }
}

/// One launch: grid and block dimensions and the dynamic shared memory the kernel asks for.
#[derive(Clone, Copy)]
pub struct LaunchConfig {
    pub grid_dim: (u32, u32, u32),
    pub block_dim: (u32, u32, u32),
    pub shared_mem_bytes: u32,
}

pub fn cfg(grid: (u32, u32), block: u32, smem: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (block, 1, 1), shared_mem_bytes: smem }
}

/// Launch kernel `$name` with `cfg`. Every argument is evaluated into a local, so `hipModuleLaunchKernel` reads it
/// from a live address; the type of the expression gives the parameter width, as the kernel's signature expects.
macro_rules! launch {
    ($g:expr, $name:expr, $cfg:expr, $($a:expr),* $(,)?) => {{
        let c = $cfg;
        $g.launch(&$name, c, &mut [ $(&mut { $a } as &mut dyn Any),* ])
            .with_context(|| format!("launch {}", $name))?;
    }};
}

/// `kernels.cu` assembled for hiprtc: the compatibility layer, the quant tables, the compile-time switches, the file.
fn source(k_mode: u32, v_mode: u32, hip_wmma: bool) -> String {
    use crate::quant::tables::*;
    let join = |v: Vec<String>| v.join(",");
    // `STRATA_HIP_DPP=0` keeps `__shfl_xor` (ds_bpermute) for the xor shuffles; the define is in the source, so the cache key sees it.
    let dpp = if std::env::var("STRATA_HIP_DPP").is_ok_and(|v| v == "0") { "#define STRATA_HIP_DPP 0\n" } else { "" };
    format!(
        "{}{}\n\
         __device__ const unsigned long long iq2xs_grid[512] = {{{}}};\n\
         __device__ const unsigned long long iq2xxs_grid[256] = {{{}}};\n\
         __device__ const unsigned long long iq2s_grid[1024] = {{{}}};\n\
         __device__ const unsigned long long iq1s_grid[2048] = {{{}}};\n\
         __device__ const unsigned int iq3xxs_grid[256] = {{{}}};\n\
         __device__ const unsigned int iq3s_grid[512] = {{{}}};\n\
         __device__ const unsigned char ksigns_iq2xs[128] = {{{}}};\n\
         __device__ const signed char kvalues_iq4nl[16] = {{{}}};\n\
         __device__ const float tq_lut[4096] = {{{}}};\n\
         #define LLAMA_Q8 {}\n#define KV_MODE {}\n#define K_MODE {}\n#define V_MODE {}\n#define TQ_KBITS {}\n#define TQ_VBITS {}\n#define GEMM_TC 0\n#define GEMM_WMMA (STRATA_WMMA && {})\n\
         #define GEMM_BM {}\n#define GEMM_BK {}\n#define GEMM_MIN_BLOCKS 1\n#define GEMV_LOADW {}\n#define MMA_AMD {}\n\
         #define FA_BQ {}\n#define FA_BK {}\n{}",
        dpp,
        include_str!("compat.h"),
        join(IQ2XS_GRID.iter().map(|v| format!("{v:#x}ULL")).collect()),
        join(IQ2XXS_GRID.iter().map(|v| format!("{v:#x}ULL")).collect()),
        join(IQ2S_GRID.iter().map(|v| format!("{v:#x}ULL")).collect()),
        join(IQ1S_GRID.iter().map(|v| format!("{v:#x}ULL")).collect()),
        join(IQ3XXS_GRID.iter().map(|v| format!("{v:#x}ULL")).collect()),
        join(IQ3S_GRID.iter().map(|v| format!("{v:#x}ULL")).collect()),
        join(KSIGNS_IQ2XS.iter().map(|v| v.to_string()).collect()),
        join(KVALUES_IQ4NL.iter().map(|v| v.to_string()).collect()),
        join(crate::quant::TQ_LUT.iter().flatten().map(|v| format!("{v:e}f")).collect()),
        crate::cuda::llama_numerics() as u8,
        k_mode as u8,
        k_mode as u8,
        v_mode as u8,
        crate::cuda::tq_bits(k_mode),
        crate::cuda::tq_bits(v_mode),
        hip_wmma as u8,
        GEMM_BM,
        crate::cuda::GEMM_BK,
        tuned(std::env::var("STRATA_GEMV_LOADW").ok().as_deref(), 0, |v| v <= 1),
        tuned(std::env::var("STRATA_MMA_AMD").ok().as_deref(), 1, |v| v <= 1),
        crate::cuda::FA_BQ,
        crate::cuda::FA_BK,
        include_str!("../cuda/kernels.cu"),
    )
}

/// Cache key for a compiled code object: the source, the target, the hiprtc version and the code generation options.
fn cache_key(src: &str, arch: &str, rtc: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (src, arch, rtc, ffi::CODEGEN_OPTS).hash(&mut h);
    h.finish()
}

fn turbo(mode: u32) -> bool {
    mode >= 4 && mode < 7
}

impl Gpu {
    /// Refuses, past the `--vram-margin` floor, before `hipMalloc` would take the VRAM the desktop needs: the driver
    /// hands out the last megabytes, and the compositor then fails to pin its framebuffer. `mem_info` counts what
    /// other processes hold. Allocations under 1 MiB are not checked: they are short-lived scratch, and a check costs
    /// a `hipMemGetInfo` and a sysfs read. Shared by `Backend::alloc` and the lazily grown scratch buffers.
    fn check_floor(&self, bytes: usize) -> anyhow::Result<()> {
        let margin = self.margin.load(std::sync::atomic::Ordering::Relaxed);
        if margin > 0 && bytes >= 1 << 20 {
            let (free, _) = self.mem_info()?;
            crate::backend::check_margin(bytes, free, margin)?;
        }
        Ok(())
    }


    fn blas_buf(&self, cell: &std::cell::RefCell<Option<Buf>>, bytes: usize) -> anyhow::Result<u64> {
        let mut b = cell.borrow_mut();
        if b.as_ref().map(|buf| buf.len() < bytes).unwrap_or(true) {
            *b = None;
            *b = Some(self.alloc(bytes)?);
        }
        Ok(b.as_ref().unwrap().addr())
    }

    fn gemm_grouped_blas(&self, ty: GgmlType, rows: usize, cols: usize, tiles_host: &[u64],
                         x: u64, x_stride: usize, xrow: u64, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        let blas = self.blas.as_ref().unwrap();
        let mut ex: Vec<(u64, usize, usize)> = Vec::new();
        let mut i = 0;
        while i * 2 < tiles_host.len() {
            let (w, m0) = (tiles_host[2 * i], (tiles_host[2 * i + 1] as u32) as usize);
            let mut cnt = (tiles_host[2 * i + 1] >> 32) as u32 as usize;
            i += 1;
            while i * 2 < tiles_host.len() && tiles_host[2 * i] == w && (tiles_host[2 * i + 1] as u32) as usize == m0 + cnt {
                cnt += (tiles_host[2 * i + 1] >> 32) as u32 as usize;
                i += 1;
            }
            if cnt > 0 { ex.push((w, m0, cnt)); }
        }
        let worst = ex.iter().map(|e| (e.2 + 15) / 16).sum::<usize>();
        if ex.len() >= 2 && worst <= MOE_ITEMS_MAX && *MOE_BATCH_ON && blas.gemm_batched.is_some() {
            return self.moe_rounds(blas, ty, rows, cols, &ex, x, x_stride, xrow, y, y_stride, act);
        }
        let slot = rows * cols;
        let most = ex.iter().map(|e| e.2).max().unwrap_or(1);
        let w_buf = self.blas_buf(&self.blas_w, slot * 2)?;
        let xp = self.blas_buf(&self.blas_x, most * cols * 2)?;
        let yp = self.blas_buf(&self.blas_y, most * rows * 4)?;
        for (i, &(w, m0, cnt)) in ex.iter().enumerate() {
            let one = |g: &Gpu| -> anyhow::Result<()> {
                launch!(g, &kname("dequant_h", ty), cfg((rows as u32, 1), 256, 0), w, w_buf, cols as i32, 1.0f32);
                launch!(g, "x_gather_h", cfg((((cnt * cols + 255) / 256) as u32, 1), 256, 0),
                        x, x_stride as i32, xrow, m0 as i32, cnt as i32, cols as i32, xp);
                if act == 0 {
                    blas.gemm_ex_f16_f32(ffi::BLAS_OP_T, ffi::BLAS_OP_N, rows, cnt, cols, 1.0, w_buf, cols, xp, cols,
                                         0.0, y + (m0 as u64) * (y_stride as u64) * 4, y_stride)?;
                } else {
                    blas.gemm_ex_f16_f32(ffi::BLAS_OP_T, ffi::BLAS_OP_N, rows, cnt, cols, 1.0, w_buf, cols, xp, cols, 0.0, yp, rows)?;
                    launch!(g, "gemm_splitk_sum", cfg((((cnt * rows + 255) / 256) as u32, 1), 256, 0),
                            yp, 1i32, cnt as i32, rows as i32, y + (m0 as u64) * (y_stride as u64) * 4, y_stride as i32, act);
                }
                Ok(())
            };
            if let Err(e) = one(self) {
                if i > 0 { MOE_PARTIAL.store(true, std::sync::atomic::Ordering::Relaxed); }
                return Err(e);
            }
        }
        Ok(())
    }

    fn moe_idx(&self, items: &[(u64, usize, usize, usize)]) -> anyhow::Result<u64> {
        const WORDS: usize = 3 * MOE_ITEMS_MAX;
        const SLOTS: usize = 128;
        if self.blas_idx.borrow().is_none() {
            let (buf, host) = self.host_mailbox(WORDS * SLOTS * 2)?;
            *self.blas_idx.borrow_mut() = Some((buf, host as *mut u64, 0));
        }
        let mut b = self.blas_idx.borrow_mut();
        let (buf, host, next) = b.as_mut().unwrap();
        if *next == SLOTS { self.sync()?; *next = 0; }
        let n = items.len();
        let p = unsafe { host.add(*next * WORDS) };
        for (i, &(w, m0, cnt, _)) in items.iter().enumerate() {
            unsafe { *p.add(i) = w; *p.add(n + i) = m0 as u64; *p.add(2 * n + i) = cnt as u64; }
        }
        *next += 1;
        Ok(buf.addr() + ((*next - 1) * WORDS * 8) as u64)
    }

    fn moe_sizes(rows: usize, cols: usize) -> &'static [(usize, f32)] {
        if rows < cols {
            &[(16, 9.8), (32, 15.9), (48, 27.1), (64, 29.1), (96, 40.6), (384, 47.7), (448, 48.0), (512, 47.0), (768, 70.2), (1536, 123.4)]
        } else {
            &[(16, 14.3), (32, 16.1), (48, 18.8), (64, 21.8), (192, 20.5), (256, 22.1), (384, 31.5), (640, 47.4), (1024, 71.4)]
        }
    }

    fn moe_plan(&self, rows: usize, cols: usize, cnt: usize) -> Vec<u32> {
        let sizes = Self::moe_sizes(rows, cols);
        let mut cell = self.moe_plan.borrow_mut();
        let entry = match cell.as_mut() {
            Some(e) if e.0 == rows && e.1 == cols => e,
            _ => { *cell = Some((rows, cols, vec![0], vec![0.0])); cell.as_mut().unwrap() }
        };
        let (_, _, plan, cost) = entry;
        for c in cost.len()..=cnt {
            let (mut best, mut take) = (f32::INFINITY, sizes[0].0 as u32);
            for &(s, k) in sizes {
                let total = k + MOE_ITEM_US + if s < c { cost[c - s] } else { 0.0 };
                if total < best { (best, take) = (total, s as u32); }
            }
            cost.push(best);
            plan.push(take);
        }
        plan.clone()
    }

    fn moe_rounds(&self, blas: &ffi::Blas, ty: GgmlType, rows: usize, cols: usize, ex: &[(u64, usize, usize)],
                  x: u64, x_stride: usize, xrow: u64, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        let plan = self.moe_plan(rows, cols, ex.iter().map(|e| e.2).max().unwrap_or(1));
        let mut items: Vec<(u64, usize, usize, usize)> = Vec::with_capacity(ex.len() * 2);
        for &(w, m0, cnt) in ex {
            let (mut m0, mut c) = (m0, cnt);
            while c > 0 {
                let s = (plan[c] as usize).min(c);
                items.push((w, m0, s, plan[c] as usize));
                m0 += s;
                c -= s;
            }
        }
        items.sort_by_key(|it| it.3);
        let n = items.len();
        anyhow::ensure!(n <= MOE_ITEMS_MAX, "moe_rounds: {n} items");
        if *MOE_STATS && MOE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 200 < 6 {
            let mut counts: Vec<usize> = ex.iter().map(|e| e.2).collect();
            counts.sort_unstable_by(|a, b| b.cmp(a));
            let slots: usize = ex.iter().map(|e| e.2).sum();
            let us: f32 = items.iter().map(|it| Self::moe_sizes(rows, cols).iter().find(|s| s.0 == it.3).unwrap().1 + MOE_ITEM_US).sum();
            crate::say!("moe stats: {rows}x{cols} experts={} slots={} items={} padded={} about {us:.0} us; top {:?}",
                        ex.len(), slots, n, items.iter().map(|it| it.3).sum::<usize>(), &counts[..counts.len().min(16)]);
        }
        let idx = self.moe_idx(&items)?;
        let (wp, m0p, cntp) = (idx, idx + (8 * n) as u64, idx + (16 * n) as u64);
        let w_items = (BLAS_W_BYTES / (rows * cols * 2)).max(1);
        let b_max = MOE_BATCH.min(n).min(w_items);
        let row_cap = (MOE_C_BYTES / (rows * 2)).max(64);
        let round = |i: usize| {
            let p = items[i].3;
            let mut b = 1;
            while i + b < n && b < b_max && items[i + b].3 == p && b < row_cap / p { b += 1; }
            (b, p)
        };
        let (mut x_cap, mut c_cap) = (0usize, 0usize);
        let mut i = 0;
        while i < n {
            let (b, p) = round(i);
            x_cap = x_cap.max(b * p * cols * 2);
            c_cap = c_cap.max(b * p * rows * 2);
            i += b;
        }
        let w_buf = self.blas_buf(&self.blas_w, b_max * rows * cols * 2)?;
        let xp = self.blas_buf(&self.blas_x, x_cap)?;
        let c = self.blas_buf(&self.blas_y, c_cap)?;
        let mut i = 0;
        while i < n {
            let (b, p) = round(i);
            let (m0, cnt) = (m0p + (8 * i) as u64, cntp + (8 * i) as u64);
            let one = |g: &Gpu| -> anyhow::Result<()> {
                launch!(g, &kname("dequant_hg", ty), cfg(((b * rows) as u32, 1), 256, 0),
                        wp + (8 * i) as u64, w_buf, rows as i32, cols as i32, 1.0f32);
                launch!(g, "x_gather_hg", cfg(((b * p * cols / 4).div_ceil(256) as u32, 1), 256, 0),
                        x, x_stride as i32, xrow, m0, cnt, p as i32, cols as i32, (b * p * cols) as i32, xp);
                blas.gemm_batched_f16_f16(ffi::BLAS_OP_T, ffi::BLAS_OP_N, rows, p, cols, w_buf, cols, (rows * cols) as i64,
                                          xp, cols, (p * cols) as i64, c, rows, (p * rows) as i64, b)?;
                launch!(g, "blas_scatter", cfg(((b * p * rows / 4).div_ceil(256) as u32, 1), 256, 0),
                        c, m0, cnt, p as i32, rows as i32, y, y_stride as i32, act, (b * p * rows) as i32);
                Ok(())
            };
            if let Err(e) = one(self) {
                if i > 0 { MOE_PARTIAL.store(true, std::sync::atomic::Ordering::Relaxed); }
                return Err(e);
            }
            i += b;
        }
        Ok(())
    }
    fn gemm_dense_blas(&self, w: &GpuTensor, n: usize, x: u64, x_stride: usize, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        let blas = self.blas.as_ref().unwrap();
        let (rows, cols) = (w.rows, w.cols);
        let w16 = self.blas_buf(&self.blas_w, rows * cols * 2)?;
        launch!(self, &kname("dequant_h", w.ty), cfg((rows as u32, 1), 256, 0), w.ptr, w16, cols as i32, w.scale);
        let step_cap = (BLAS_W_BYTES / (2 * rows.max(cols).max(1))).max(1);
        let step = (if rows >= 4096 && n > 4096 { 4096 } else { n }).min(step_cap);
        let x16 = self.blas_buf(&self.blas_x, step * cols * 2)?;
        let c16 = self.blas_buf(&self.blas_y, step * rows * 2)?;
        for n0 in (0..n).step_by(step) {
            let b = step.min(n - n0);
            let done = (|| -> anyhow::Result<()> {
                launch!(self, "x_to_h", cfg(((b * cols / 4).div_ceil(256) as u32, 1), 256, 0),
                        x + (4 * n0 * x_stride) as u64, x_stride as i32, cols as i32, (b * cols) as i32, x16);
                blas.gemm_ex_f16_f16(ffi::BLAS_OP_T, ffi::BLAS_OP_N, rows, b, cols, 1.0, w16, cols, x16, cols, 0.0, c16, rows)?;
                launch!(self, "blas_scatter_d", cfg(((b * rows / 4).div_ceil(256) as u32, 1), 256, 0),
                        c16, y + (4 * n0 * y_stride) as u64, y_stride as i32, rows as i32, act, (b * rows) as i32);
                Ok(())
            })();
            if let Err(e) = done {
                if n0 > 0 { DENSE_PARTIAL.store(true, std::sync::atomic::Ordering::Relaxed); }
                return Err(e);
            }
        }
        Ok(())
    }

    fn attn_prefill_blas(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, t: usize, pos: usize, nh: usize, nkv: usize, hd: usize,
                         scale: f32, qm: u64, mw: usize) -> anyhow::Result<()> {
        let blas = self.blas.as_ref().unwrap();
        let (rows, n) = (pos + t, nkv * hd);
        let kv_bytes = rows * n * 2;
        let k16 = self.blas_buf(&self.att_kv, 2 * kv_bytes)?;
        let v16 = k16 + kv_bytes as u64;
        launch!(self, "kv_to_h", cfg(((rows * n / 8).div_ceil(256) as u32, 1), 256, 0),
                kc, vc, k16, v16, rows as i32, n as i32, hd as i32);
        let q16 = self.blas_buf(&self.att_q, t * nh * hd * 2)?;
        launch!(self, "q_to_h", cfg(((t * nh * hd / 4).div_ceil(256) as u32, 1), 256, 0), q, q16, (t * nh * hd) as i32, scale);
        let qb = (ATT_S_BYTES / (nh * ((pos + t + 7) & !7) * 2)).clamp(1, ATT_QB).min(t).max(1);
        let s = self.blas_buf(&self.att_s, nh * qb * ((pos + t + 7) & !7) * 2)?;
        let inv = self.blas_buf(&self.att_inv, t * nh * 4)?;
        for q0 in (0..t).step_by(qb) {
            let (b, l) = (qb.min(t - q0), pos + q0 + qb.min(t - q0));
            let lp = (l + 7) & !7;
            for h in 0..nh {
                let sh = s + (h * qb * lp * 2) as u64;
                blas.gemm_ex_f16_f16(ffi::BLAS_OP_T, ffi::BLAS_OP_N, l, b, hd, 1.0,
                                     k16 + ((h / (nh / nkv)) * hd * 2) as u64, n, q16 + ((q0 * nh + h) * hd * 2) as u64, nh * hd,
                                     0.0, sh, lp)?;
            }
            launch!(self, "att_softmax", cfg(((b * nh).div_ceil(8) as u32, 1), 256, 0),
                    s, inv + (q0 * nh * 4) as u64, qb as i32, lp as i32, pos as i32, q0 as i32, nh as i32, (b * nh) as i32,
                    qm, mw as i32);
            for h in 0..nh {
                let sh = s + (h * qb * lp * 2) as u64;
                blas.gemm_ex_f16_f32(ffi::BLAS_OP_N, ffi::BLAS_OP_N, hd, b, l, 1.0,
                                     v16 + ((h / (nh / nkv)) * hd * 2) as u64, n, sh, lp, 0.0,
                                     out + ((q0 * nh + h) * hd * 4) as u64, nh * hd)?;
            }
            launch!(self, "att_scale", cfg(((b * nh * hd / 4).div_ceil(256) as u32, 1), 256, 0),
                    out + (q0 * nh * hd * 4) as u64, inv + (q0 * nh * 4) as u64,
                    if qg == 0 { 0 } else { qg + (q0 * nh * 2 * hd * 4) as u64 },
                    nh as i32, hd as i32, (b * nh * hd) as i32);
        }
        Ok(())
    }
    pub fn new(device: usize) -> anyhow::Result<Gpu> {
        let (kv_k_mode, kv_v_mode) = (crate::cuda::kv_k_mode(), crate::cuda::kv_v_mode());
        anyhow::ensure!(!((kv_k_mode > 0 || kv_v_mode > 0) && crate::cuda::llama_numerics()), "--llama-numerics requires --kv f16 for both keys and values");
        let hip = ffi::Hip::open()?;
        hip.check(unsafe { (hip.init)(0) }, "hipInit")
            .map_err(|e| anyhow::anyhow!("{e} (check that `rocminfo` lists the card and that this user can open /dev/kfd)"))?;
        let n = {
            let mut n = 0;
            hip.check(unsafe { (hip.device_count)(&mut n) }, "hipGetDeviceCount")?;
            n as usize
        };
        anyhow::ensure!(device < n, "HIP device {device}: {n} device(s) present");
        hip.check(unsafe { (hip.set_device)(device as i32) }, "hipSetDevice")?;
        CURRENT_DEV.with(|c| c.set(device as i32));
        // `STRATA_HIP_BLOCKING`: the host sleeps in a wait instead of spinning a core (hipDeviceScheduleBlockingSync).
        // On an APU the spinning core shares the package's power and thermal budget with the GPU.
        if std::env::var_os("STRATA_HIP_BLOCKING").is_some_and(|v| v != "0") {
            hip.check(unsafe { (hip.set_device_flags)(0x4) }, "hipSetDeviceFlags(BlockingSync)")?;
        }
        let arch = hip.arch(device as i32)?;
        let warp = hip.attribute(ffi::ATTR_WARP_SIZE, device as i32)?;
        let wave = if warp != 32 && arch.starts_with("gfx10") { 32 } else { warp };
        anyhow::ensure!(wave == 32, "H100 HIP backend needs wave32; {arch} reports warp size {warp}");
        // The dense GEMV sizes its launch by the CU count; fall back to 64 (the RX 9070 XT's) if it cannot be read.
        // RDNA (gfx10-12) runs in WGP mode and reports WGPs, two CUs each: the RX 9070 XT reports 32 for its 64 CUs.
        let per_mp = if ["gfx10", "gfx11", "gfx12"].iter().any(|p| arch.starts_with(p)) { 2 } else { 1 };
        let n_cu = match hip.attribute(ffi::ATTR_MULTIPROCESSOR_COUNT, device as i32) {
            Ok(n) if n > 0 => per_mp * n as usize,
            _ => { crate::say!("hip: warning: cannot read the device's CU count, using 64"); 64 }
        };
        // By device index, not one for the process: a second card with another CU count sizes its own launches.
        {
            let mut cus = N_CU.write().unwrap();
            if cus.len() <= device { cus.resize(device + 1, 64) }
            cus[device] = n_cu;
        }
        // Opt-in (75) is what a kernel may ask for; fall back to the plain per-block limit (74) if a runtime does not
        // know the attribute, and never trust a figure below the smallest tile the prefill attention needs.
        let mut max_smem = hip.attribute(ffi::ATTR_SHARED_PER_BLOCK_OPTIN, device as i32).unwrap_or(0) as usize;
        if max_smem < (16 << 10) {
            max_smem = hip.attribute(ffi::ATTR_SHARED_PER_BLOCK, device as i32).unwrap_or(16 << 10) as usize;
        }
        anyhow::ensure!(max_smem >= (16 << 10), "HIP device reports {max_smem} B of shared memory a block");
        let rtc = ffi::Rtc::get().map_err(|e| anyhow::anyhow!("{e}")).context("HIP init").context("hiprtc is required to compile the kernels")?;
        let (maj, min) = rtc.version();
        let tag = format!("{maj}.{min}");
        crate::say!("hip: {} ({arch}, wave{wave}, {} B shared memory a block)",
                  hip.device_name(device as i32), max_smem);
        // `STRATA_HIP_WMMA=0` falls back to the CUDA-core multiplications (A/B comparison, and a workaround if a card's
        // matrix cores misbehave). Read once: the same value compiles the kernels and picks the WMMA-only launches.
        let hip_wmma = std::env::var("STRATA_HIP_WMMA").map(|v| v != "0").unwrap_or(true);
        let src = source(kv_k_mode, kv_v_mode, hip_wmma);
        let obj = compile_cached(rtc, &src, &arch, &tag)?;
        let mut stream: ffi::Stream = std::ptr::null_mut();
        hip.check(unsafe { (hip.stream_create)(&mut stream, ffi::STREAM_NON_BLOCKING) }, "hipStreamCreate")?;
        let mut side: ffi::Stream = std::ptr::null_mut();
        hip.check(unsafe { (hip.stream_create)(&mut side, ffi::STREAM_NON_BLOCKING) }, "hipStreamCreate(side)")?;
        let mut reads: ffi::Stream = std::ptr::null_mut();
        hip.check(unsafe { (hip.stream_create)(&mut reads, ffi::STREAM_NON_BLOCKING) }, "hipStreamCreate(reads)")?;
        let mut copyq: ffi::Stream = std::ptr::null_mut();
        hip.check(unsafe { (hip.stream_create)(&mut copyq, ffi::STREAM_NON_BLOCKING) }, "hipStreamCreate(copy)")?;
        let copy_ev = Event::new(&hip)?;
        let copy_marks = (0..COPY_MARKS).map(|_| Event::new(&hip)).collect::<anyhow::Result<Vec<_>>>()?;
        let marks = (0..MARKS).map(|_| Event::new(&hip)).collect::<anyhow::Result<Vec<_>>>()?;
        let signals = Arc::new(Signals::new(&hip, device)?);
        let stage_marks = (0..STAGE_MARKS).map(|_| Event::new(&hip)).collect::<anyhow::Result<Vec<_>>>()?;
        let mut module: ffi::Module = std::ptr::null_mut();
        crate::say!("hip: loading kernels for {arch} with hipModuleLoadData (hiprtc {tag})");
        hip.check(unsafe { (hip.module_load)(&mut module, obj.as_ptr().cast()) }, "hipModuleLoadData")?;
        let mut fns = HashMap::new();
        let gemmi_r = hip_wmma && gemmi_r_arch(&arch);
        let f8 = hip_wmma && f8_arch(&arch);
        for name in kernel_names(hip_wmma && wmma_arch(&arch), gemmi_r).into_iter().chain(f8.then_some(["moe_f8", "moe_f8_256", "moe_f8_col", "moe_f8_256_col"]).into_iter().flatten().map(String::from)) {
            let c = std::ffi::CString::new(name.clone())?;
            let mut f: ffi::Func = std::ptr::null_mut();
            let found = hip.check(unsafe { (hip.function)(&mut f, module, c.as_ptr()) }, &format!("hipModuleGetFunction({name})"));
            // A compiler without the 8-bit float builtins leaves these out (`moe_f8_ok`, `fp8_gemm`).
            if found.is_err() && (name.starts_with("gemmf8") || name.starts_with("moe_f8")) { continue; }
            found?;
            // The kernels ask for up to 49 KiB of dynamic shared memory, more than HIP allows by default. The ceiling
            // is the device's opt-in minus what the kernel already uses statically, which the runtime only checks
            // here, so an over-ask is halved instead of failing the backend.
            if let Some((_, need)) = dyn_shmem_need(&name) {
                // An `attn_prefill_paged_{hd}` launch is the same kernel (its name carries the `paged_` infix),
                // so strip it before picking the HIP size (`attn_prefill_smem_hip`).
                let need = name.strip_prefix("attn_prefill_")
                    .map(|s| s.strip_prefix("paged_").unwrap_or(s))
                    .and_then(|hd| hd.parse().ok())
                    .map_or(need, attn_prefill_smem_hip);
                let mut want = need.min(max_smem);
                loop {
                    let r = unsafe { (hip.func_set_attribute)(f, ffi::ATTR_MAX_DYNAMIC_SHARED, want as i32) };
                    if r == ffi::HIP_SUCCESS { break }
                    if want < 8192 {
                        bail!("hipFuncSetAttribute({name}, {want}): {}", hip.err(r));
                    }
                    want /= 2;
                }
            }
            fns.insert(name, f);
        }
        // argmax_part writes an int2 (8 bytes) per partial: AMAX_PARTS per row, up to 64 rows.
        // `topk_rows` puts rows * k pairs of 8 bytes there, then TOPK_PARTS times as many partials.
        let am_buf = alloc_raw(&hip, None, (64 * AMAX_PARTS * 8).max(TOPK_MAX_ROWS * TOPK_MAX_K * (1 + TOPK_PARTS) * 8))?;
        let qsel = alloc_raw(&hip, None, QSEL_ROWS * QSEL_ROW * 4)?;
        hip.check(unsafe { (hip.memset_async)(qsel.addr() as *mut c_void, 0, qsel.len(), stream) }, "hipMemsetAsync(qsel)")?;
        let route = RouteWait::new(&hip)?;
        // Pinned ring for large host-to-device copies.
        let mut host: *mut c_void = std::ptr::null_mut();
        hip.check(unsafe { (hip.host_malloc)(&mut host, RING, ffi::HOST_MALLOC_PORTABLE | ffi::HOST_MALLOC_MAPPED) }, "hipHostMalloc(ring)")?;
        let mut dev: *mut c_void = std::ptr::null_mut();
        hip.check(unsafe { (hip.host_device_ptr)(&mut dev, host, 0) }, "hipHostGetDevicePointer(ring)")?;
        let staging = Staging { _pin: Buf::new(dev as u64, RING, PinnedHost { hip: hip.clone(), p: host }), host: host.cast(), head: 0, busy: VecDeque::new() };
        let pci = hip.pci_bus_id(device as i32);
        let sms = hip.attribute(ffi::ATTR_MULTIPROCESSOR_COUNT, device as i32).unwrap_or(16).max(1) as usize;
        let wm = hip_wmma && wmma_arch(&arch);
        let (mla_wmma, idx_wmma) = (wm && std::env::var_os("STRATA_MLA_SIMT").is_none(), wm && std::env::var("STRATA_IDX_WMMA").is_ok_and(|v| v == "1"));
        let gather_wmma = wm && arch.starts_with("gfx12") && std::env::var("STRATA_QSA_GATHER_WMMA").is_ok_and(|v| v == "1");
        let dp4a = dp4a_arch(&arch) && std::env::var("STRATA_HIP_RDNA2").as_deref() == Ok("1")
            && std::env::var_os("STRATA_NO_DP4A").is_none();
        let fp8_gemm = wm && fns.contains_key("gemmf8_mxfp8") && std::env::var("STRATA_HIP_FP8_GEMM").is_ok_and(|v| v == "1");
        let q8 = alloc_raw(&hip, None, 1)?;
        let q6r = alloc_raw(&hip, None, 1)?;
        let q8_gate = alloc_raw(&hip, None, 1)?;
        let rdna2 = arch.starts_with("gfx103");
        let blas = (std::env::var("STRATA_HIPBLAS").map(|v| v != "0").unwrap_or(rdna2))
            .then(|| ffi::Blas::open().ok()).flatten()
            .filter(|b| b.set_stream(stream).is_ok());
        if blas.is_some() { crate::say!("hipblas: prefill GEMMs run on GemmEx (fp16 in, f32 compute)"); }
        Ok(Gpu { hip, device, adapters: Default::default(), stream, side, reads, marks, next_mark: Default::default(), pinned: Default::default(), beside: Default::default(), beside_lag: Default::default(), copyq, copying: Default::default(), stream_copy: Default::default(), staging_out: Default::default(), pieces: Default::default(), homes: Default::default(), signals, stage_marks, next_stage: Default::default(), copy_ev, copy_pending: Default::default(), copy_marks, next_copy_mark: Default::default(), module, fns, arch, kv_mode: if kv_k_mode == kv_v_mode { kv_k_mode } else { 10 }, kv_k_mode, kv_v_mode, flags: ink_flags(), pci, max_smem, margin: Default::default(), freed: Default::default(), sms, mla_wmma, wmma: wm, idx_wmma, gather_wmma, fp8_gemm, gemmi_r, gemmi_r_runs: Default::default(), dp4a, am: am_buf, qsel, route,
                 graphs: Mutex::new(HashMap::new()), graph_failed: Default::default(), fr: Mutex::new((HashMap::new(), Vec::new())), staging: Mutex::new(staging), blas, att_kv: Default::default(), att_q: Default::default(), att_s: Default::default(), att_inv: Default::default(), blas_w: Default::default(), blas_x: Default::default(), blas_y: Default::default(), blas_idx: Default::default(), moe_plan: Default::default(),
                 q8: Mutex::new((q8, None)), q8_gate: Mutex::new((q8_gate, None)),
                 q6r: Mutex::new((q6r, None)) })
    }

    /// Repack a dense Q6_K weight (rows x cols) into the `gemmi_q6_k_r` layout in a reused device scratch of at most
    /// 34 MB; 0 when the matrix does not fit or the kernel cannot be used (capturing, not WMMA, cols % 128 != 0) or is slower (`gemmi_r_q6_k`).
    fn q6k_repack(&self, w: u64, rows: usize, cols: usize) -> anyhow::Result<u64> {
        let stride = ((cols + cols / 16 + cols / 128) + 15) & !15;
        let need = match rows.checked_mul(stride) { Some(n) if n <= 34 << 20 && cols % 128 == 0 && self.wmma_gemm() && !self.gemmi_r => n, _ => return Ok(0) };
        let mut r = self.q6r.lock().unwrap();
        let key = [w, rows as u64, cols as u64, need as u64];
        if r.1 == Some(key) { return Ok(self.ptr(&r.0)) }
        if r.0.len() < need {
            self.check_floor(need)?;
            r.0 = alloc_raw(&self.hip, Some(&self.freed), need)?;
        }
        let dst = self.ptr(&r.0);
        launch!(self, "repack_q6k", cfg((rows as u32, 1), 256, 0), w, rows as i32, cols as i32, dst);
        r.1 = Some(key);
        Ok(dst)
    }

    pub fn arch(&self) -> &str { &self.arch }

    /// Select this card on the calling thread: `Gpu::new` selected it only on its own, and every other thread
    /// (the rayon workers among them) starts on device 0. A thread-local read on the hot path, one runtime call
    /// per thread.
    fn use_dev(&self) {
        CURRENT_DEV.with(|c| {
            let d = self.device as i32;
            if c.get() != d && unsafe { (self.hip.set_device)(d) } == ffi::HIP_SUCCESS { c.set(d); }
        });
    }

    /// Launch kernel `name` with `cfg`; `args` are the kernel parameters, in order, read from the given addresses.
    pub fn launch(&self, name: &str, c: LaunchConfig, args: &mut [&mut dyn Any]) -> anyhow::Result<()> {
        self.use_dev();
        let f = *self.fns.get(name).ok_or_else(|| anyhow::anyhow!("HIP kernel {name} is not loaded"))?;
        // `copy_words` belongs to the transfer that launches it.
        if name != "copy_words" && self.route.queued_already() { return Ok(()); }
        if *TRACE { eprintln!("hip launch {name} grid {:?} block {:?} smem {}", c.grid_dim, c.block_dim, c.shared_mem_bytes); }
        let mut params: Vec<*mut c_void> = args.iter_mut().map(|a| (*a as *mut dyn Any).cast::<c_void>()).collect();
        let kt = if *KPROF { self.wait()?; Some(std::time::Instant::now()) } else { None };
        let r = unsafe {
            (self.hip.launch)(f, c.grid_dim.0, c.grid_dim.1, c.grid_dim.2, c.block_dim.0, c.block_dim.1, c.block_dim.2,
                              c.shared_mem_bytes, self.stream, params.as_mut_ptr(), std::ptr::null_mut())
        };
        if r != ffi::HIP_SUCCESS { bail!("{}: {}", name, self.hip.err(r)) }
        if let Some(t) = kt {
            self.hip.check(unsafe { (self.hip.stream_sync)(self.stream) }, &format!("kernel {name} failed"))?;
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            let mut m = KPROF_T.lock().unwrap();
            let e = m.entry(format!("{} g{}x{}z{} b{}", name, c.grid_dim.0, c.grid_dim.1, c.grid_dim.2, c.block_dim.0)).or_insert((0.0, 0));
            e.0 += ms;
            e.1 += 1;
        }
        // `STRATA_HIP_SYNC`: wait after every launch, so a hardware exception or bad argument names the kernel that
        // raised it instead of the sync at the end of the pass. Debugging only: no overlap and no graphs.
        if *SYNC_EACH {
            self.hip.check(unsafe { (self.hip.stream_sync)(self.stream) }, &format!("kernel {name} failed"))?;
        }
        Ok(())
    }

    fn wait(&self) -> anyhow::Result<()> {
        self.use_dev();
        // A step of the device route first: its copies start as it runs.
        if self.route.on() && !self.wait_route()? { return Ok(()); }
        self.hip.check(unsafe { (self.hip.stream_sync)(self.copyq) }, "hipStreamSynchronize(copy)")?;
        self.staging_out.store(false, std::sync::atomic::Ordering::Relaxed);
        self.wait_compute()
    }

    /// Wait for a step of the device route, and start its expert copies (`stage_many`) as the layers before them end. False: a combine
    /// waits for a CPU that is late, and what was queued behind it has not run (`Backend::stalled`).
    fn wait_route(&self) -> anyhow::Result<bool> {
        use std::sync::atomic::Ordering::Relaxed;
        let r = &self.route;
        r.end.record(self.stream)?;
        let mut idle = 0u32;
        loop {
            let done = r.end.done()?;
            self.stage_due(done)?;
            if done { break; }
            // SAFETY: the word lives as long as `self`.
            let nr = unsafe { r.err.1.read_volatile() };
            anyhow::ensure!(nr != u32::MAX, "the CPU did not answer the card within {} s", ROUTE_LIMIT_TICKS / 100_000_000);
            if nr != 0 && !(r.told.load(Relaxed) == nr && r.again.load(Relaxed)) {
                if r.told.swap(nr, Relaxed) != nr {
                    r.again.store(false, Relaxed);
                    r.late.store(r.combines.lock().unwrap()[nr as usize - 1], Relaxed);
                    r.stalled.store(true, Relaxed);
                }
                return Ok(false);
            }
            idle += 1;
            if idle < 64 { std::hint::spin_loop(); } else { std::thread::yield_now(); }
        }
        r.on.store(false, Relaxed);
        r.told.store(0, Relaxed);
        r.combines.lock().unwrap().clear();
        let puts = std::mem::take(&mut *r.puts.lock().unwrap());
        if !puts.is_empty() {
            // Table entries of slots that copies may still fill.
            self.hip.check(unsafe { (self.hip.stream_sync)(self.copyq) }, "hipStreamSynchronize(copy)")?;
            for (to, b) in puts { self.htod_on(self.stream, &b, &Buf::new(to, b.len(), ()), 0)?; }
        }
        Ok(true)
    }

    /// The expert copies of a running step whose compute mark the card has passed (`all`: every one).
    fn stage_due(&self, all: bool) -> anyhow::Result<()> {
        let mut due = self.route.copies.lock().unwrap();
        while let Some((after, _)) = due.front() {
            if !all && !self.marks[after % MARKS].done()? { break; }
            let (_, list) = due.pop_front().unwrap();
            // SAFETY: `stage_many`'s caller keeps the bytes until the copies ran.
            let list: Vec<(&[u8], u64)> = list.into_iter().map(|(p, n, to)| (unsafe { std::slice::from_raw_parts(p as *const u8, n) }, to)).collect();
            let m = self.stage_pinned(&list)?;
            self.route.staged.store(m, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    }

    /// `wait` without the `copy_beside` queue: its copies only fill the prefill staging, which the host never reads,
    /// so a read-back (the router's expert ids) need not wait for the next layer's early copies.
    fn wait_compute(&self) -> anyhow::Result<()> {
        self.use_dev();
        if self.route.on() && !self.wait_route()? { return Ok(()); }
        self.hip.check(unsafe { (self.hip.stream_sync)(self.side) }, "hipStreamSynchronize(side)")?;
        self.hip.check(unsafe { (self.hip.stream_sync)(self.stream) }, "hipStreamSynchronize")
    }

    /// Record the point `stream` has reached in the next mark event, and return the slot it went to.
    ///
    /// The 64 events are a ring, so a mark held across 64 later marks refers to a later point by the time it is
    /// waited on. That over-synchronises, which is safe: the marks exist to save a wait between the two streams,
    /// never to stand in for one, and no caller may depend on a mark being exactly the point it recorded.
    fn mark(&self, stream: ffi::Stream) -> anyhow::Result<usize> {
        self.use_dev();
        let i = self.next_mark.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % MARKS;
        self.marks[i].record(stream)?;
        Ok(i)
    }

    /// Whether a transfer of `n` bytes at device address `at` on the kernels' stream goes by `copy_words`: over 16 KB
    /// the runtime puts it on the copy engine, behind everything `stage_many` queued there.
    fn past_engine(&self, at: u64, n: usize) -> bool {
        n > 16 << 10 && n % 4 == 0 && at % 16 == 0 && (self.staging_out.load(std::sync::atomic::Ordering::Relaxed) || self.route.on())
    }

    /// `memset`.
    fn fill(&self, dst: &Buf) -> anyhow::Result<()> {
        self.use_dev();
        self.pieces.split(dst.addr(), dst.addr(), dst.len(), |o, n| {
            self.hip.check(unsafe { (self.hip.memset_async)((dst.addr() + o as u64) as *mut c_void, 0, n, self.stream) }, "hipMemsetAsync")
        })
    }

    fn copy_words(&self, from: u64, to: u64, bytes: usize) -> anyhow::Result<()> {
        launch!(self, "copy_words", cfg((bytes.div_ceil(16 * 256) as u32, 1), 256, 0), from, to, (bytes / 4) as u32);
        Ok(())
    }

    /// The end of the registered or driver-made host range that holds s..e.
    fn pinned_end(&self, s: usize, e: usize) -> Option<usize> {
        self.pinned.read().unwrap().iter().find(|p| p.0 <= s && e <= p.1).map(|p| p.1)
            .or_else(|| self.homes.read().unwrap().iter().find(|p| p.0 <= s && e <= p.1).map(|p| p.1))
    }

    /// The copies of `stage_many` from registered pages, queued on `copyq` with a mark after them.
    fn stage_pinned(&self, copies: &[(&[u8], u64)]) -> anyhow::Result<usize> {
        use std::sync::atomic::Ordering::Relaxed;
        self.staging_out.store(true, Relaxed);
        let mut copies = copies.to_vec();
        copies.sort_unstable_by_key(|c| c.1);
        let mut i = 0;
        while i < copies.len() {
            let (s, d, mut n) = (copies[i].0.as_ptr() as usize, copies[i].1, copies[i].0.len());
            // One copy stays inside one registration, and on the card inside memory bound in portions: two allocations can lie
            // next to each other, and the runtime refuses a copy into both.
            let end = self.pinned_end(s, s + n).filter(|_| self.pieces.holds(d)).unwrap_or(s + n);
            i += 1;
            while let Some(&(s1, d1)) = copies.get(i) && s1.as_ptr() as usize == s + n && d1 == d + n as u64 && s + n + s1.len() <= end && self.pieces.holds(d1) { n += s1.len(); i += 1; }
            self.copy_on(self.copyq, d, s as u64, n, ffi::MEMCPY_H2D, "hipMemcpyAsync(stage)")?;
            crate::backend::SIDE_BYTES.fetch_add(n as u64, Relaxed);
        }
        let m = self.next_stage.fetch_add(1, Relaxed) % STAGE_MARKS;
        self.stage_marks[m].record(self.copyq)?;
        Ok(STAGED + m)
    }

    /// `n` bytes (at most `RING`) of the pinned ring, 16-byte aligned, after the copies that still use them; the caller
    /// notes its own in `busy`.
    fn ring_region(&self, g: &mut Staging, n: usize) -> anyhow::Result<usize> {
        g.head = g.head.next_multiple_of(16);
        if g.head + n > RING { g.head = 0; }
        let (a, b) = (g.head, g.head + n);
        while g.busy.iter().any(|&(s, e, _)| s < b && a < e) {
            let (_, _, ev) = g.busy.pop_front().unwrap();
            self.hip.check(unsafe { (self.hip.event_sync)(ev.ev) }, "hipEventSynchronize")?;
        }
        g.head = b;
        Ok(a)
    }

    /// `hipMemcpyAsync` on `stream`, in parts where either side crosses from one piece of a range into the next
    /// (`portions::Pieces`; host and card share one address space, so a host address is in none).
    fn copy_on(&self, stream: ffi::Stream, to: u64, from: u64, n: usize, kind: std::ffi::c_int, what: &str) -> anyhow::Result<()> {
        self.pieces.split(to, from, n, |o, n| {
            let r = unsafe { (self.hip.memcpy_async)((to + o as u64) as *mut c_void, (from + o as u64) as *const c_void, n, kind, stream) };
            self.hip.check(r, what)
        })
    }

    /// `htod` on `stream`: queue the copy and return once `src` may be reused. From pageable memory the runtime
    /// stages the buffer inside the call, and large copies go through the pinned ring so the DMA does not stop the
    /// host (expert streaming during prefill).
    fn htod_on(&self, stream: ffi::Stream, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
        self.use_dev();
        anyhow::ensure!(off + src.len() <= dst.len(), "htod: {} bytes at {off} into {}", src.len(), dst.len());
        if self.route.late_now() {
            self.route.puts.lock().unwrap().push((dst.addr() + off as u64, src.to_vec()));
            return Ok(());
        }
        // From a range `pin_host` registered the DMA reads `src` itself: no host copy through the ring, which runs
        // at ~9 GB/s on one thread where the link takes 14 GB/s (prefill's expert staging). A copy may only go
        // direct when its range lies wholly inside a registered range (the DMA reads it) or wholly outside every
        // one (the runtime stages a pageable pointer): a copy that straddles a registered range's edge — its start
        // inside, its end past — makes the runtime's pointer validation reject it with invalid value (the heap
        // packs neighbours onto a registered page, so any small copy landing there can straddle). Those ride the
        // ring instead.
        let (s0, s1) = (src.as_ptr() as usize, src.as_ptr() as usize + src.len());
        if stream == self.stream && self.past_engine(dst.addr() + off as u64, src.len()) {
            let mut g = self.staging.lock().unwrap();
            for (i, c) in src.chunks(RING).enumerate() {
                let a = self.ring_region(&mut g, c.len())?;
                unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), g.host.add(a), c.len()) };
                self.copy_words(g._pin.addr() + a as u64, dst.addr() + (off + i * RING) as u64, c.len())?;
                let ev = Event::new(&self.hip)?;
                ev.record(stream)?;
                g.busy.push_back((a, a + c.len(), ev));
            }
            return Ok(());
        }
        let (fully_in, touches) = (self.pinned_end(s0, s1).is_some(), self.pinned.read().unwrap().iter().any(|&(a, b, _, _)| s0 < b && a < s1));
        if fully_in || (src.len() < RING_MIN && !touches) {
            return self.copy_on(stream, dst.addr() + off as u64, src.as_ptr() as u64, src.len(), ffi::MEMCPY_H2D, "hipMemcpyAsync(htod)");
        }
        let mut g = self.staging.lock().unwrap();
        for (i, c) in src.chunks(RING).enumerate() {
            if g.head + c.len() > RING { g.head = 0; }
            let (a, b) = (g.head, g.head + c.len());
            // Regions still being read by an earlier copy have to complete before the host overwrites them. Each
            // event is recorded on the stream its copy went to, so this waits on the right queue.
            while g.busy.iter().any(|&(s, e, _)| s < b && a < e) {
                let (_, _, ev) = g.busy.pop_front().unwrap();
                self.hip.check(unsafe { (self.hip.event_sync)(ev.ev) }, "hipEventSynchronize")?;
            }
            unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), g.host.add(a), c.len()) };
            let from = unsafe { g.host.add(a) } as u64;
            self.copy_on(stream, dst.addr() + (off + i * RING) as u64, from, c.len(), ffi::MEMCPY_H2D, "hipMemcpyAsync(htod ring)")?;
            let ev = Event::new(&self.hip)?;
            ev.record(stream)?;
            g.busy.push_back((a, b, ev));
            g.head = b;
        }
        Ok(())
    }

    /// Wait on `stream` until the point mark `n` recorded has run.
    ///
    /// Once the ring has wrapped, slot `n % MARKS` holds a later mark: waiting on it orders `stream` after that later
    /// point, which is past the one asked for. Over-synchronising is safe and costs only a longer wait, where a host
    /// `hipStreamSynchronize` here would stall the CPU on every layer run of a long prompt.
    fn wait_mark(&self, stream: ffi::Stream, n: usize) -> anyhow::Result<()> {
        self.use_dev();
        let ev = if n >= STAGED { &self.stage_marks[n - STAGED] } else { &self.marks[n % MARKS] };
        self.hip.check(unsafe { (self.hip.stream_wait_event)(stream, ev.ev, 0) }, "hipStreamWaitEvent")
    }

    fn ptr(&self, b: &Buf) -> u64 { b.addr() }

    /// Float-input types: `gemv_*`/`moe_gemv_*` for these are the `DEF_FGEMV` kernels, which read x as f32, ignore
    /// `rpw`, and cover exactly one row per warp, so they must take the float launch config (`gemv_cfg`) and no
    /// quantized-x shared memory. The trellis types (TQ2_T, TQK6, TQK7) are float types too, as on CUDA
    /// (`cuda::Gpu::float_ty`): giving them the int8 grid (rpw > 1) leaves most rows of the GEMV unwritten.
    fn float_ty(ty: GgmlType) -> bool { ty.float_x() }

    fn gemv_cols(prefix: &str, ty: GgmlType, cols: usize) -> anyhow::Result<(i32, String)> {
        let b = ty.block_elems().max(32);
        if cols % b != 0 { bail!("{} tensor with {cols} columns: GEMV needs a multiple of {b}", ty.name()); }
        Ok((cols as i32, kname(prefix, ty) + if cols % 256 != 0 { "_p" } else { "" }))
    }

    /// Rows per warp for a dense launch: about 2 blocks per CU. hc_attn_up 8192x256 Q8_0 measures 12.9/25.5/22.5/6.7/9.2
    /// us at rpw 1/2/4/8/16 (Vulkan 8.3), and the best rpw of each measured shape is the one that gives ~2 blocks
    /// per CU; the old row thresholds (`rows >= 65536` 8, `>= 8192` or 2048 2, else 1) missed that on small shapes.
    fn rpw_dense(rows: usize, warps_per_block: usize, n_cu: usize) -> usize {
        let per_block = (warps_per_block * 2 * n_cu.max(1)).max(1);
        let q = rows / per_block;
        if q == 0 { return 1 }
        (1usize << (usize::BITS - 1 - q.leading_zeros())).min(16)
    }

    fn n_cu(&self) -> usize { N_CU.read().unwrap().get(self.device).copied().unwrap_or(64) }

    /// MoE (k > 1): the k experts' rows count together for the blocks-per-CU rule. Qwen4 moe8 on gfx1201, µs at rpw
    /// 2/4/16 (256 threads): gate/up 512x2048 Q4_K 22.5/10.8/28.4 (Vulkan 14), down 2048x512 Q6_K 14.9/30.1/15.7 and
    /// Q5_K 15.9/15.7/17.2 (Vulkan 15, 17). The down shape (cols <= 512) is fastest at 2, not where the rule lands.
    fn rpw(&self, rows: usize, cols: usize, k: usize) -> usize { Self::rpw_on(rows, cols, k, self.n_cu()) }

    /// `rpw` for a card of `n_cu` CUs, so the rule can be tested without a device.
    fn rpw_on(rows: usize, cols: usize, k: usize, n_cu: usize) -> usize {
        let wpb = Self::gemv_block(k) as usize / 32;
        let d = if k > 1 && cols <= 512 { 2 } else { Self::rpw_dense(rows * k, wpb, n_cu) };
        let fam = if k > 1 { "STRATA_RPW_MOE" } else { "STRATA_RPW_DENSE" };
        let family = std::env::var(fam).ok();
        rpw_from(std::env::var("STRATA_RPW").ok().as_deref(), family.as_deref(), d)
    }

    fn gemv_block(k: usize) -> u32 {
        let fam = if k > 1 { "STRATA_GEMV_BLOCK_MOE" } else { "STRATA_GEMV_BLOCK_DENSE" };
        let family = std::env::var(fam).ok();
        gemv_block_from(std::env::var("STRATA_GEMV_BLOCK").ok().as_deref(), family.as_deref())
    }

    fn xq_smem(ty: GgmlType, cols: usize) -> u32 {
        if Self::float_ty(ty) { 0 } else { (cols + cols / 8) as u32 }
    }

    fn gemv_cfg(&self, ty: GgmlType, rows: usize, cols: usize, k: usize) -> (LaunchConfig, i32) {
        if Self::float_ty(ty) {
            // MXFP8 of 3072 x 4096, read from VRAM: 31 us at one warp a block, 24 at eight.
            let wpb = if rows >= if ty == GgmlType::MXFP8 { 2048 } else { 4096 } { 8 } else { 1 };
            return (cfg((rows.div_ceil(wpb) as u32, k as u32), 32 * wpb as u32, 0), 1);
        }
        let (rpw, wpb) = (self.rpw(rows, cols, k), Self::gemv_block(k) as usize / 32);
        (cfg((rows.div_ceil(wpb * rpw) as u32, k as u32), (32 * wpb) as u32, Self::xq_smem(ty, cols)), rpw as i32)
    }

    /// Whether the stream is capturing a graph: no allocation and no synchronous copy may be issued inside one.
    /// Whether `kernels.cu` compiles its int8 WMMA branch for this build: `GEMMI_WMMA` is `STRATA_HIP && STRATA_WMMA &&
    /// GEMM_WMMA`, i.e. a gfx11/gfx12 card with `STRATA_HIP_WMMA` (the same switch as the f16 WMMA GEMM).
    fn wmma_gemm(&self) -> bool {
        wmma_arch(&self.arch) && std::env::var("STRATA_HIP_WMMA").map(|v| v != "0").unwrap_or(true)
    }

    /// How often `gemmi_r_*` was launched; `None` on a card whose large int8 prompt GEMMs run as `gemmi_*`.
    pub fn gemmi_r(&self) -> Option<usize> { self.gemmi_r.then(|| self.gemmi_r_runs.load(std::sync::atomic::Ordering::Relaxed)) }

    fn mmq_on(&self, ty: GgmlType) -> bool {
        crate::cuda::Gpu::mmq(ty) || (self.dp4a && matches!(ty, GgmlType::IQ2XS | GgmlType::IQ2S) && std::env::var_os("STRATA_MMQ").is_none())
    }

    fn capturing(&self) -> bool {
        self.use_dev();
        let mut status = 0;
        unsafe { (self.hip.stream_is_capturing)(self.stream, &mut status) };
        status != 0
    }

    /// The rope frequencies base^(-2i / n_rot) as `rms_norm_rope` computes them in f64, made once by `rope_freq`.
    /// While a graph is captured a missing table gives 0 (the kernel computes the frequencies itself) and is made
    /// after the capture, which `graph` then repeats.
    fn rope_fr(&self, base: f32, n_rot: usize) -> anyhow::Result<u64> {
        self.use_dev();
        let mut fr = self.fr.lock().unwrap();
        if let Some(b) = fr.0.get(&(base.to_bits(), n_rot)) { return Ok(b.addr()) }
        if self.capturing() {
            fr.1.push((base, n_rot));
            return Ok(0);
        }
        let buf = alloc_raw(&self.hip, None, 8 * (n_rot / 2).max(1))?;
        let p = buf.addr();
        let (bs, nr) = (base, n_rot as i32);
        launch!(self, "rope_freq", cfg((1, 1), 256, 0), p, bs, nr);
        self.wait()?;
        fr.0.insert((base.to_bits(), n_rot), buf);
        Ok(p)
    }

    /// `gemvq`; with z = 2 also the matrix of `pair.2` rows at byte offset `pair.0` into the output at byte offset
    /// `pair.1` (token stride `pair.2`). `hsc` != 0: hc_silu fused into the store of `w` (the kernels' hsc).
    fn gemvq_pair(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, y: u64, y_stride: usize, nt: usize,
                  pair: (i64, i64, i32, f32), z: u32, hsc: f32) -> anyhow::Result<()> {
        // gemvn takes 4 inputs at most. A larger batch (step_rows, Inkling 2's draft verify: up to 16 rows) runs 4 at
        // a time; a part of a quantized x reads its rows and scales where the whole batch's layout put them.
        if nt > 4 {
            for t0 in (0..nt).step_by(4) {
                let (xt, yt) = (x + 4 * (t0 * x_stride) as u64, y + 4 * (t0 * y_stride) as u64);
                // The second matrix writes at y + pair.1 with a token stride of its own row count.
                let y2 = if z == 2 { pair.1 + 4 * t0 as i64 * (pair.2 as i64 - y_stride as i64) } else { 0 };
                let (xqt, xdo) = if xq == 0 { (0, 0) } else { (xq + (t0 * w.cols) as u64, ((nt - t0) * w.cols + t0 * w.cols / 8) as i64) };
                self.gemvq_part(w, xt, x_stride, xqt, xdo, yt, y_stride, (nt - t0).min(4), (pair.0, y2, pair.2, pair.3), z, hsc)?;
            }
            return Ok(());
        }
        self.gemvq_part(w, x, x_stride, xq, (nt * w.cols) as i64, y, y_stride, nt, pair, z, hsc)
    }

    /// `gemvq_pair` of at most 4 rows; a given xq has its scales `xdo` bytes after it.
    fn gemvq_part(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, xdo: i64, y: u64, y_stride: usize, nt: usize, pair: (i64, i64, i32, f32), z: u32, hsc: f32) -> anyhow::Result<()> {
        if nt == 0 { bail!("gemvn: no inputs"); }
        let (ncols, k1) = Self::gemv_cols("gemv", w.ty, w.cols)?;
        let (mut c, mut rpw) = self.gemv_cfg(w.ty, w.rows, w.cols, 1);
        let per = c.shared_mem_bytes;
        c.shared_mem_bytes = if xq == 0 { per * nt as u32 } else { 0 };
        c.grid_dim.2 = z;
        // The hyper-connection read's pair (`hsc`) on a quantized x runs one row a warp whatever the family is set
        // to: its few wide rows (256 x 8192) are 16 blocks of work at 2 rows a warp, and a block no longer repeats
        // the quantization, so twice the blocks is all gain. gfx1100, 3 tokens: 29.9 us a launch at 2 rows, 23.3 at 1.
        if hsc != 0.0 && xq != 0 {
            rpw = 1;
            c.grid_dim.0 = w.rows.div_ceil(c.block_dim.0 as usize / 32) as u32;
        }
        // gemvn caches one x row per token in shared memory; when that exceeds the block's limit, run a token at a time.
        if xq == 0 && c.shared_mem_bytes as usize > self.max_smem {
            c.shared_mem_bytes = per;
            for t in 0..nt {
                let (xt, yt) = (x + 4 * t as u64 * x_stride as u64, y + 4 * t as u64 * y_stride as u64);
                launch!(self, &k1, c, w.ptr, xt, yt, w.rows as i32, ncols, rpw, xq, pair.0, pair.1, pair.2, w.scale, pair.3, hsc);
            }
            return Ok(());
        }
        if nt == 1 && (xq == 0 || xdo == w.cols as i64) {
            launch!(self, &k1, c, w.ptr, x, y, w.rows as i32, ncols, rpw, xq, pair.0, pair.1, pair.2, w.scale, pair.3, hsc);
            return Ok(());
        }
        let kn = k1.replacen("gemv", "gemvn", 1);
        launch!(self, &kn, c, w.ptr, x, x_stride as i32, y, y_stride as i32, w.rows as i32, ncols, rpw, nt as i32, xq, pair.0, pair.1, pair.2, w.scale, pair.3, xdo, hsc);
        Ok(())
    }

    /// Prefill GEMM over a tile list (or one dense matrix when `tiles` is 0). A dense GEMM of an integer type with
    /// `cols % 128 == 0` on an int8-WMMA target takes the int8 path (`quant_q8` + `gemmi_*`/`gemmis_*`); everything
    /// else runs the f16 `gemm_*`/`gemms_*` kernels (`gemm_tc` is compiled out of this build, `GEMM_TC 0`).
    fn gemm_raw(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, wd: u64, nd: usize,
                x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32, w_scale: f32) -> anyhow::Result<()> {
        self.gemm_raw_rp(ty, rows, cols, tiles, n_tiles, wd, nd, x, x_stride, n_x, xrow, y, y_stride, act, w_scale, 0)
    }
    fn gemm_raw_rp(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, wd: u64, nd: usize,
                x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32, w_scale: f32, rp_wd: u64) -> anyhow::Result<()> {
        if cols % 64 != 0 { bail!("{} matrix with {cols} columns: GEMM needs a multiple of 64", ty.name()); }
        if n_tiles == 0 { return Ok(()) }
        // Only the activation reaches the kernel: SAME_X and BATCHED (the same kernels here) are flags for the host.
        let (same, moe_gate, act) = (act & SAME_X != 0, act & MOE_GATE_X != 0, act & 3);
        let grid = (rows.div_ceil(64) as u32, n_tiles as u32);
        let sm = tiles == 0 && (grid.0 * grid.1 < 112 || nd <= 32);
        let grid = if sm { (grid.0, nd.div_ceil(32) as u32) } else { grid };
        // q8 rows are loaded 16 bytes at a time, aligned only for a multiple of 128 columns (Q8_ROW's stride). The
        // scratch grows with hipMalloc, which a capture forbids: a graph that needs a bigger one keeps the f16 kernel.
        let mut q8 = if moe_gate { self.q8_gate.lock().unwrap() } else { self.q8.lock().unwrap() };
        let key = Some([x, x_stride as u64, n_x as u64, cols as u64]);
        let reuse = same && q8.1 == key;
        let grow = !reuse && q8.0.len() < n_x * (cols + cols / 8 + cols / 4);
        let int8 = self.int8_gemm(ty) && cols.is_multiple_of(128) && !(grow && self.capturing());
        if self.fp8_gemm && ty == GgmlType::MXFP8 && tiles == 0 {
            // The rows share the int8 path's scratch under a key of their own (the top bit), so either path's call drops
            // the other's rows.
            let key = Some([x, x_stride as u64, n_x as u64, cols as u64 | 1 << 63]);
            let (reuse, need) = (same && q8.1 == key, n_x * (cols + 4));
            if reuse || q8.0.len() >= need || !self.capturing() {
                if !reuse {
                    q8.1 = None;
                    if q8.0.len() < need {
                        self.check_floor(need)?;
                        q8.0 = alloc_raw(&self.hip, Some(&self.freed), need)?;
                    }
                    launch!(self, "quant_f8x", cfg((n_x as u32, 1), 256, 0), x, x_stride as i32, self.ptr(&q8.0), n_x as i32, cols as i32);
                    q8.1 = key;
                }
                let xq = self.ptr(&q8.0);
                launch!(self, if sm { "gemmf8s_mxfp8" } else { "gemmf8_mxfp8" }, cfg(grid, 256, 0),
                        wd, nd as i32, xq, xq + (n_x * cols) as u64, y, y_stride as i32, rows as i32, (cols / 64) as i32, act, w_scale);
                return Ok(());
            }
        }
        if !int8 {
            if !same { q8.1 = None; }
            launch!(self, &kname(if sm { "gemms" } else { "gemm" }, ty), cfg(grid, 2 * GEMM_BM as u32, 0),
                    tiles, wd, nd as i32, x, x_stride as i32, xrow, y, y_stride as i32, rows as i32, (cols / 64) as i32, act, w_scale);
            // Tile lists: gemm_* skips the tiles of at most 32 positions, which gemms_* takes.
            if tiles != 0 {
                launch!(self, &kname("gemms", ty), cfg(grid, 2 * GEMM_BM as u32, 0),
                        tiles, wd, nd as i32, x, x_stride as i32, xrow, y, y_stride as i32, rows as i32, (cols / 64) as i32, act, w_scale);
            }
            return Ok(());
        }
        // Only SAME_X promises that x still holds what was quantized: the same address can hold new rows.
        if !same { q8.1 = None; }
        let xq = self.q8_x(&mut q8, ty, cols, n_x, x, x_stride)?.expect("int8 GEMM without a quantized x");
        let rp = rp_wd != 0 && ty == GgmlType::Q6K;
        let kn = |p: &str| if rp { format!("{p}_q6_k_r") } else { kname(p, ty) };
        // gemmi_r_* takes the place of gemmi_* where the card has it: the same bits, tiles of 128 rows instead of 64.
        let (big, big_grid) = if self.gemmi_r { ("gemmi_r", (rows.div_ceil(128) as u32, grid.1)) } else { ("gemmi", grid) };
        if self.gemmi_r && !sm { self.gemmi_r_runs.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
        launch!(self, &kn(if sm { "gemmis" } else { big }), cfg(if sm { grid } else { big_grid }, 2 * GEMM_BM as u32, 0),
                tiles, if rp { rp_wd } else { wd }, nd as i32, xq, xrow, y, y_stride as i32, rows as i32, (cols / 64) as i32, act, w_scale);
        // Tile lists: gemmi_* skips the tiles of at most 32 positions, which gemmis_* takes.
        if tiles != 0 {
            launch!(self, &kn("gemmis"), cfg(grid, 2 * GEMM_BM as u32, 0),
                    tiles, if rp { rp_wd } else { wd }, nd as i32, xq, xrow, y, y_stride as i32, rows as i32, (cols / 64) as i32, act, w_scale);
        }
        Ok(())
    }

    /// Quantize `x` for the int8 GEMM, unless the cache already holds the same rows; `None` when `ty` or `cols`
    /// selects the f16 path. Mirrors CUDA's `Gpu::q8_x`.
    fn q8_x(&self, q8: &mut (Buf, Option<[u64; 4]>), ty: GgmlType, cols: usize, n_x: usize, x: u64, x_stride: usize) -> anyhow::Result<Option<u64>> {
        if !self.int8_gemm(ty) || !cols.is_multiple_of(128) { return Ok(None); }
        let key = Some([x, x_stride as u64, n_x as u64, cols as u64]);
        if q8.1 == key { return Ok(Some(self.ptr(&q8.0))); }
        let need = n_x * (cols + cols / 8 + cols / 4);
        if q8.0.len() < need {
            self.check_floor(need)?;  // grows with the prompt: rows x (cols + scales)
            q8.0 = alloc_raw(&self.hip, Some(&self.freed), need)?;
        }
        let xq = self.ptr(&q8.0);
        launch!(self, "quant_q8", cfg((n_x as u32, 1), 256, 0), x, x_stride as i32, xq, cols as i32);
        q8.1 = key;
        Ok(Some(xq))
    }

    /// Decode attention: `attn_decode_gq` plus `attn_merge`, which also writes `out` quantized into xq.
    fn attn(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize,
            scale: f32, gq_min: i32, nt: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize, kvt: u64, ns1: usize) -> anyhow::Result<()> {
        if ![64, 128, 256, 512].contains(&hd) { bail!("attention head_dim {hd} unsupported (64, 128, 256 or 512)"); }
        let group = nh / nkv;
        let g = [8, 4, 2, 1].into_iter().find(|&g| group % g == 0 && g * hd <= 2048).unwrap();
        let ns = if kvt != 0 { ns1 } else { ATT_SPLITS };
        // Fewer blocks than CUs: half the heads a block, once. The kernel is bound by a CU's ALUs, not by the reads
        // (two blocks then read each K/V row), and each head's sums do not depend on its block, so the output keeps
        // its bits. gfx1100 (96 CUs), 16 heads on 2 KV heads of 256, one token, 8 against 4 heads a block: 58 and
        // 58 us at 4K positions, 177 and 144 at 32K, 1048 and 861 at 229K. Halving again loses (1500 us at 229K).
        let g = if g >= 2 && nh / g * nt * ns < self.n_cu() { g / 2 } else { g };
        let pz = (nh * ns * (hd + 2)) as i32;
        if gq_min != 0 {
            launch!(self, &format!("attn_decode_{hd}"), cfg(((nh * nt) as u32, ns1 as u32), 256, (8 * hd * 4) as u32),
                    q, kc, vc, part, step, nh as i32, nkv as i32, hd as i32, scale, gq_min, pz, nt as i32, sel, sst as i32, sink, win as i32, kvt);
        }
        // No cp.async double buffering here: that path is the sm_80+ one (`ATT_RUN_CP`), so the K/V tile comes
        // through registers and the kernel needs no extra shared memory.
        let g4 = false;
        let (name, cp) = if g4 { ("attn_decode_gqa4_128".to_string(), 0) } else { (format!("attn_decode_gqa_{hd}"), 0) };
        if gq_min != i32::MAX {
            launch!(self, &name, cfg(((nh / g * nt) as u32, ns as u32), 256, (8 * hd * 4 + cp) as u32),
                    q, kc, vc, part, step, nh as i32, nkv as i32, hd as i32, scale, gq_min, pz, nt as i32, sel, sst as i32, sink, win as i32, kvt);
        }
        launch!(self, "attn_merge", LaunchConfig { grid_dim: (nh as u32, 1, nt as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                part, qg, out, hd as i32, ns as i32, step, ns1 as i32, gq_min, xq, sink);
        Ok(())
    }

    fn grid(n: usize) -> LaunchConfig { cfg((n.div_ceil(256) as u32, 1), 256, 0) }

    /// The decode attention kernel and its key positions per block, chosen as on CUDA (`cuda::Gpu::ink_attn_kernel`).
    /// The f16/q8 cache combos CUDA's pick has no kernel for go to `ink_attn_128_g3` too: the kernel handles K and V
    /// modes 0/1 natively, but only when the GQA shape and the g3 flag fit (else the scalar kernel, which also reads
    /// quantized caches, stays).
    fn ink_attn_kernel(&self, hd: usize, nr: usize, nh: usize, nkv: usize) -> (&'static str, usize) {
        let (kn, ck) = crate::cuda::ink_attn_pick(self.kv_mode, self.flags.fast && !self.flags.attn_old, hd, nr);
        if kn == "ink_attn" && self.kv_mode != 0 && self.kv_k_mode <= 1 && self.kv_v_mode <= 1
            && self.flags.fast && !self.flags.attn_old && self.flags.attn_g3 && hd == 128 && nr <= 32 && nh == 3 * nkv
        {
            return ("ink_attn_128_g3", 128);
        }
        (kn, ck)
    }

    /// The merge kernel for the chunk partials: warp-strided only with `STRATA_DS_ATTN_G3=1` on the fast decode
    /// path; the per-thread chunk order (CUDA's, and HIP's default) keeps the pre-RDNA3 greedy text.
    fn ink_attn_merge_kernel(&self) -> &'static str {
        if self.flags.fast && !self.flags.attn_old && self.flags.attn_g3 { "ink_attn_merge_ws" } else { "ink_attn_merge" }
    }
}

/// `flags` for a HIP `Gpu`, from the same variables as CUDA's: `STRATA_DS_FAST_KERNELS` `0`/`1` mean what they do
/// there, but unset or `auto` is the fast set. `--fixed-experts` (`STRATA_FIXED_EXPERTS`) keeps the old kernels, as
/// its output must stay bit-identical to Vulkan (`docs/HIP.md`).
fn ink_flags_from(fast: Option<&str>, fixed: bool, ctrl: Option<&str>, attn_old: Option<&str>, attn_kp4: Option<&str>) -> crate::cuda::InkFlags {
    let default = !fixed;
    let fast = match fast {
        None | Some("auto") => default,
        Some("0") => false,
        Some(_) => true,
    };
    // The tiled pair follows `fast` when `STRATA_CTRL_TILE` is unset, as on CUDA.
    crate::cuda::InkFlags::from_parts(Some(if fast { "1" } else { "0" }), false, ctrl, attn_old, attn_kp4,
        std::env::var("STRATA_DS_ATTN_G3").ok().as_deref(), std::env::var("STRATA_DS_ATTN_WM").ok().as_deref())
}

fn ink_flags() -> crate::cuda::InkFlags {
    ink_flags_from(
        std::env::var("STRATA_DS_FAST_KERNELS").ok().as_deref(),
        std::env::var_os("STRATA_FIXED_EXPERTS").is_some(),
        std::env::var("STRATA_CTRL_TILE").ok().as_deref(),
        std::env::var("STRATA_DS_ATTN_OLD").ok().as_deref(),
        std::env::var("STRATA_DS_ATTN_KP4").ok().as_deref(),
    )
}

/// Whether the compiled source has the WMMA matrix-core path (see `compat.h`'s `STRATA_WMMA` and the `GEMM_WMMA`
/// line in `source`): only gfx11/gfx12, and off with `STRATA_HIP_WMMA=0`.
fn wmma_on(arch: &str) -> bool {
    (arch.starts_with("gfx11") || arch.starts_with("gfx12"))
        && std::env::var("STRATA_HIP_WMMA").map_or(true, |v| v != "0")
}

type Homes = Arc<std::sync::RwLock<Vec<(usize, usize)>>>;
/// `alloc_host_mapped`'s memory: out of `Gpu::homes` before it is freed.
struct PinnedHome { homes: Homes, at: usize, _mem: PinnedHost }
impl Drop for PinnedHome {
    fn drop(&mut self) { self.homes.write().unwrap_or_else(|e| e.into_inner()).retain(|h| h.0 != self.at); }
}

/// Pinned host allocation freed with the runtime that made it.
struct PinnedHost { hip: Arc<ffi::Hip>, p: *mut c_void }

// SAFETY: the word is read and written by volatile accesses, by the thread that waits for the card.
unsafe impl Send for RouteWait {}
unsafe impl Sync for RouteWait {}

unsafe impl Send for PinnedHost {}
unsafe impl Sync for PinnedHost {}

impl Drop for PinnedHost {
    fn drop(&mut self) { unsafe { (self.hip.host_free)(self.p) }; }
}

/// Pinned host memory used as a ring for `htod`: a region is free again once the copy that read it has completed.
struct Staging {
    /// Owns the pinned allocation; dropping it frees the ring.
    _pin: Buf,
    host: *mut u8,
    head: usize,
    busy: VecDeque<(usize, usize, Event)>,
}

impl Drop for Gpu {
    /// Unlock what `pin_host` locked, before the mapping it belongs to goes.
    fn drop(&mut self) {
        let _ = self.wait();
        if *KPROF { kprof_dump(); }
        for &(s, _, _, _) in self.pinned.read().unwrap().iter() { unsafe { (self.hip.host_unregister)(s as *mut c_void) }; }
        // The runtime outlives this device (`ffi::HIP`), so what the device loaded goes here: 39 MB of host memory an
        // open, 22 MB of it the module. The graphs first, their nodes are this module's kernels.
        self.graphs.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        unsafe {
            (self.hip.module_unload)(self.module);
            (self.hip.stream_destroy)(self.copyq);
            (self.hip.stream_destroy)(self.reads);
            (self.hip.stream_destroy)(self.side);
            (self.hip.stream_destroy)(self.stream);
        }
    }
}

/// A `hipEvent_t` that destroys itself.
struct Event { hip: Arc<ffi::Hip>, ev: ffi::Event }

impl Event {
    fn new(hip: &Arc<ffi::Hip>) -> anyhow::Result<Event> {
        let mut ev: ffi::Event = std::ptr::null_mut();
        hip.check(unsafe { (hip.event_create)(&mut ev, ffi::EVENT_DISABLE_TIMING) }, "hipEventCreate")?;
        Ok(Event { hip: hip.clone(), ev })
    }
    fn record(&self, stream: ffi::Stream) -> anyhow::Result<()> {
        self.hip.check(unsafe { (self.hip.event_record)(self.ev, stream) }, "hipEventRecord")
    }
    /// Whether the card has passed it.
    fn done(&self) -> anyhow::Result<bool> {
        const NOT_READY: i32 = 600; // hipErrorNotReady
        let r = unsafe { (self.hip.event_query)(self.ev) };
        if r == NOT_READY { return Ok(false); }
        self.hip.check(r, "hipEventQuery").map(|_| true)
    }
}

/// How long `nemo_moe_combine` waits for the CPU worker before it says so, and at most, in ticks of the 100 MHz clock: 0.45 s, 5 min.
const ROUTE_TICKS: i64 = 45_000_000;
const ROUTE_LIMIT_TICKS: i64 = 30_000_000_000;
/// `RouteWait::staged`: no copy to wait for.
const NO_MARK: usize = usize::MAX;

/// A NemoChonk step whose experts the card chooses, from its first `nemo_moe_route` to the wait for its end. `Backend::stalled` promises that
/// nothing behind a combine that gave up has run, and the caller then queues all of it again. HIP cannot skip a queued kernel, so here the
/// combine goes on waiting and only says that the CPU is late: the wait returns early, and what the caller queues again is left out,
/// since it is still queued (`queued_already`).
struct RouteWait {
    /// The number of a combine that waits for a late CPU, counted from 1 (0: none, ~0: it gave up for good), in host-mapped memory.
    err: (Buf, *mut u32),
    /// The end of the step's work.
    end: Event,
    /// A step is queued.
    on: std::sync::atomic::AtomicBool,
    /// The late combine's number once a wait saw it, the operation it is, whether the caller has not asked yet, and whether it queues again.
    told: std::sync::atomic::AtomicU32,
    late: std::sync::atomic::AtomicU64,
    stalled: std::sync::atomic::AtomicBool,
    again: std::sync::atomic::AtomicBool,
    /// The operations queued so far (kernels, copies within the card, fills), those of the step's combines, and how many of the next
    /// ones are queued already.
    ops: std::sync::atomic::AtomicU64,
    combines: Mutex<Vec<u64>>,
    skip: std::sync::atomic::AtomicU64,
    /// Expert copies of the step (address and bytes, destination) by the compute mark they follow. They start from `wait_route`: a wait
    /// of the copy queue for the kernels' held the host inside the call until those were through.
    copies: Mutex<VecDeque<(usize, Vec<(usize, usize, u64)>)>>,
    /// The mark of the last copies, which the next step waits for on the card.
    staged: std::sync::atomic::AtomicUsize,
    /// The number of the last step.
    seq: std::sync::atomic::AtomicU32,
    /// Uploads made while a combine waits, for after the step.
    puts: Mutex<Vec<(u64, Vec<u8>)>>,
}

impl RouteWait {
    fn new(hip: &Arc<ffi::Hip>) -> anyhow::Result<RouteWait> {
        let (mut p, mut d): (*mut c_void, *mut c_void) = (std::ptr::null_mut(), std::ptr::null_mut());
        hip.check(unsafe { (hip.host_malloc)(&mut p, 64, ffi::HOST_MALLOC_PORTABLE | ffi::HOST_MALLOC_MAPPED) }, "hipHostMalloc(route)")?;
        let owner = PinnedHost { hip: hip.clone(), p };
        hip.check(unsafe { (hip.host_device_ptr)(&mut d, p, 0) }, "hipHostGetDevicePointer(route)")?;
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, 64) };
        Ok(RouteWait { err: (Buf::new(d as u64, 64, owner), p.cast()), end: Event::new(hip)?, on: Default::default(), told: Default::default(), late: Default::default(),
            stalled: Default::default(), again: Default::default(), ops: Default::default(), combines: Default::default(), skip: Default::default(),
            copies: Default::default(), staged: NO_MARK.into(), seq: Default::default(), puts: Default::default() })
    }
    fn on(&self) -> bool { self.on.load(std::sync::atomic::Ordering::Relaxed) }
    /// A combine of the running step was late: what the host uploads now must not reach the kernels still queued.
    fn late_now(&self) -> bool { self.on() && self.told.load(std::sync::atomic::Ordering::Relaxed) != 0 }
    /// Counts an operation about to be queued; true: the one like it from before the stall still is, leave it out.
    fn queued_already(&self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let n = self.skip.load(Relaxed);
        if n == 0 { self.ops.fetch_add(1, Relaxed); return false; }
        self.skip.store(n - 1, Relaxed);
        self.again.store(true, Relaxed);
        true
    }
    /// `Backend::stalled`: from here on the caller queues the operations from the late combine on again.
    fn stalled(&self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.stalled.swap(false, Relaxed) { return false; }
        self.skip.store(self.ops.load(Relaxed) - self.late.load(Relaxed), Relaxed);
        true
    }
}

/// `Backend::kick_signal` on the kernels' stream.
struct Signals { hip: Arc<ffi::Hip>, device: i32, evs: Vec<Event>, next: std::sync::atomic::AtomicU64, timeline: Arc<()> }
// SAFETY: the runtime's event calls take any thread; an event is recorded by the thread that drives the card.
unsafe impl Send for Signals {}
unsafe impl Sync for Signals {}

impl Signals {
    const N: usize = 16;
    /// Events with a system-scope release: the host reads what the kernels before them wrote to host memory.
    fn new(hip: &Arc<ffi::Hip>, device: usize) -> anyhow::Result<Signals> {
        let evs = (0..Self::N).map(|_| {
            let mut ev: ffi::Event = std::ptr::null_mut();
            hip.check(unsafe { (hip.event_create)(&mut ev, ffi::EVENT_DISABLE_TIMING | ffi::EVENT_RELEASE_TO_SYSTEM) }, "hipEventCreate(signal)")?;
            Ok(Event { hip: hip.clone(), ev })
        }).collect::<anyhow::Result<Vec<_>>>()?;
        Ok(Signals { hip: hip.clone(), device: device as i32, evs, next: 1.into(), timeline: Arc::new(()) })
    }
    fn kick(&self, stream: ffi::Stream) -> anyhow::Result<HostSignal> {
        let n = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.evs[n as usize % Self::N].record(stream)?;
        Ok(HostSignal { timeline: self.timeline.clone(), value: std::num::NonZeroU64::new(n).expect("counts from 1") })
    }
    /// Once `N` later signals went out the slot holds one of those: the wait is then longer, never shorter.
    fn wait(&self, s: HostSignal) -> anyhow::Result<()> {
        anyhow::ensure!(Arc::ptr_eq(&s.timeline, &self.timeline), "a signal of another backend");
        CURRENT_DEV.with(|c| if c.get() != self.device && unsafe { (self.hip.set_device)(self.device) } == ffi::HIP_SUCCESS { c.set(self.device) });
        self.hip.check(unsafe { (self.hip.event_sync)(self.evs[s.value.get() as usize % Self::N].ev) }, "hipEventSynchronize(signal)")
    }
}

impl Drop for Event {
    fn drop(&mut self) { unsafe { (self.hip.event_destroy)(self.ev) }; }
}

/// `Backend::qsa_par_min`. The default is every step whose rows select at all: gfx1100, score and select in a graph
/// replay, 1 row, `qsa_select` against the chain: 24.0 and 22.2 us at 640 pooled keys, 24.8 and 22.9 at 2K, 81.9 and
/// 41.3 at 32K, 119.0 and 53.2 at 57K (3 rows: 169.6 and 99.7). The chain's own time is flat, 5 launches and about
/// 6 us of work. `STRATA_QSA_PAR=N` asks for the chain from N positions on, `STRATA_QSA_PAR=0` never.
static QSA_PAR: LazyLock<usize> = LazyLock::new(|| match std::env::var("STRATA_QSA_PAR").ok().and_then(|v| v.trim().parse().ok()) {
    Some(0) => usize::MAX,
    Some(n) => n,
    None => 1,
});
/// kernels.cu's `QSEL_G` and `QSEL_ROW`, and the rows a call of the chain may have.
const QSEL_G: usize = 256;
const QSEL_ROW: usize = 3 * 2048 + 8 + 2 * QSEL_G;
const QSEL_ROWS: usize = 8;

/// Recorded graphs kept before a forward runs uncaptured (CUDA's cap, same reason).
const GRAPHS_MAX: usize = 32;

const RING: usize = 64 << 20;
/// Mark events of the copy queue (`Gpu::mark`).
const MARKS: usize = 64;
/// `stage_many`'s events, and what tells their marks from the others'.
const STAGE_MARKS: usize = 16;
const STAGED: usize = 1 << (usize::BITS - 1);

const ATT_QB: usize = 1024;
const ATT_S_BYTES: usize = 768 << 20;
static ATT_FALLBACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MOE_FALLBACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MOE_PARTIAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
const ATT_DENSE_MAX: usize = 1 << 40;
const BLAS_W_BYTES: usize = 384 << 20;
const MOE_BATCH: usize = 32;
const MOE_C_BYTES: usize = 64 << 20;
const MOE_ITEMS_MAX: usize = 2048;
const MOE_ITEM_US: f32 = 10.0;
const DENSE_MIN: usize = 512;
static DENSE_ON: LazyLock<bool> = LazyLock::new(|| std::env::var("STRATA_HIP_DENSE").map(|v| v != "0").unwrap_or(true));
static DENSE_FALLBACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static DENSE_PARTIAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

static MOE_BATCH_ON: LazyLock<bool> = LazyLock::new(|| std::env::var("STRATA_MOE_BATCH").map(|v| v != "0").unwrap_or(true));
static MOE_STATS: LazyLock<bool> = LazyLock::new(|| std::env::var("STRATA_MOE_STATS").is_ok());
static MOE_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const RING_MIN: usize = 256 << 10;

/// VRAM this device's allocations gave back in the last `RecentFrees::WINDOW`. The driver's `mem_info_vram_used`
/// counts a freed buffer for up to half a second more (measured on gfx1201: 6 GiB freed, sysfs caught up between 0
/// and 0.5 s, while the process's own `fdinfo` count dropped at once). `mem_info` adds these back, so a caller that
/// frees and allocates again (a pool that retries a smaller size) does not see its own memory as taken.
#[derive(Default)]
pub(crate) struct RecentFrees(Mutex<VecDeque<(std::time::Instant, usize)>>);

impl RecentFrees {
    const WINDOW: std::time::Duration = std::time::Duration::from_secs(1);
    /// Only frees of this size or more are kept: small scratch cannot move the margin.
    const MIN: usize = 1 << 20;
    pub(crate) fn note(&self, bytes: usize) {
        if bytes >= Self::MIN { self.0.lock().unwrap().push_back((std::time::Instant::now(), bytes)); }
    }
    /// Bytes freed within the window before `now`; older entries are dropped.
    pub(crate) fn sum_at(&self, now: std::time::Instant) -> usize {
        let mut q = self.0.lock().unwrap();
        while q.front().is_some_and(|&(t, _)| now.saturating_duration_since(t) > Self::WINDOW) { q.pop_front(); }
        q.iter().map(|&(_, b)| b).sum()
    }
}

fn alloc_raw(hip: &Arc<ffi::Hip>, freed: Option<&Arc<RecentFrees>>, bytes: usize) -> anyhow::Result<Buf> {
    let mut p: *mut c_void = std::ptr::null_mut();
    hip.check(unsafe { (hip.malloc)(&mut p, bytes.max(1)) }, "hipMalloc")?;
    // The Buf owns the allocation through its address; the free happens when the owner (the backend or the tensor)
    // drops, so the owner is a small RAII handle.
    struct DevAlloc { hip: Arc<ffi::Hip>, p: *mut c_void, bytes: usize, freed: Option<Arc<RecentFrees>> }
    unsafe impl Send for DevAlloc {}
    unsafe impl Sync for DevAlloc {}
    impl Drop for DevAlloc {
        fn drop(&mut self) {
            unsafe { (self.hip.free)(self.p) };
            if let Some(f) = &self.freed { f.note(self.bytes) }
        }
    }
    Ok(Buf::new(p as u64, bytes.max(1), DevAlloc { hip: hip.clone(), p, bytes: bytes.max(1), freed: freed.cloned() }))
}

/// The dynamic shared memory an `attn_prefill_{hd}` launch requests on HIP; the load opts the kernel in to the same.
fn attn_prefill_smem_hip(hd: usize) -> usize {
    // The tile depth has to be the one the kernel picks for itself (`FA_BK_FOR(HD)`, which takes 16 keys rather than
    // 32 at head_dim 256): 32 keys plus the score staging tile need 78 KiB, more than a 64 KiB workgroup may use,
    // while 16 keys need 58 KiB. A smaller depth here would under-allocate what the kernel addresses.
    let bk = if hd == 256 { 16 } else { FA_BK };
    // The HIP kernel stages its matrix-core scores through an extra FA_BQ x (bk + 8) f32 tile (see attn_prefill_t);
    // the qs/ks/vs/ps sizes the shared helper computes are the same as CUDA's.
    attn_prefill_smem_bk(hd, bk) + 4 * crate::cuda::FA_BQ * (bk + 8)
}

fn compile_cached(rtc: &ffi::Rtc, src: &str, arch: &str, tag: &str) -> anyhow::Result<Vec<u8>> {
    let dir = crate::expert_cache::cache_dir();
    let path = dir.join(format!("{:016x}.amdgcn", cache_key(src, arch, tag)));
    // A read that fails the ELF check is a partial write from a process that died, or two runs racing the same file:
    // compile again instead of handing the loader a truncated object (which fails as "no kernel image is available"
    // and silently leaves the model on the CPU).
    if let Ok(b) = std::fs::read(&path) {
        if b.starts_with(b"\x7fELF") {
            crate::detail!("hip: cached kernels from {}", path.display());
            return Ok(b);
        }
        crate::say!("HIP kernel cache {:016x} is not an ELF object; compiling again", cache_key(src, arch, tag));
        let _ = std::fs::remove_file(&path);
    }
    crate::say!("compiling HIP kernels for {arch} with hiprtc {tag} (first run only)");
    let b = rtc.compile(src, "kernels.cu", arch, &[])?;
    // Written beside the target and renamed: a concurrent reader (or a kill) then sees either no file or the whole
    // object, never a truncated one. The counter keeps two devices of one process off the same temporary file.
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = dir.join(format!("{:016x}.{}.{seq}.tmp", cache_key(src, arch, tag), std::process::id()));
    let _ = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&tmp, &b)).and_then(|_| std::fs::rename(&tmp, &path));
    let _ = std::fs::remove_file(&tmp);
    Ok(b)
}

/// Free VRAM as the kernel driver counts it, for the amdgpu card at PCI address `bus`. When the runtime gives no
/// address or no card has it, the card whose VRAM size is `total` (to 256 MiB; with two cards of one size that may be
/// the other card). `hipMemGetInfo` counts only compute allocations, so the desktop and other graphics clients look
/// free to it and a budget taken from it squeezes them out (the compositor then fails to pin its framebuffer).
/// Vulkan's memory budget already counts them.
fn drm_free(total: usize, bus: Option<&str>) -> Option<usize> {
    static SHOWN_IGPU: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let read = |p: std::path::PathBuf| std::fs::read_to_string(p).ok()?.trim().parse::<usize>().ok();
    let free_where = |ours: &dyn Fn(&std::path::Path, usize) -> bool| std::fs::read_dir("/sys/class/drm").ok()?.flatten().find_map(|e| {
        let dev = e.path().join("device");
        let t = read(dev.join("mem_info_vram_total"))?;
        if !ours(&dev, t) { return None }
        // Integrated GPU (unified memory): the VRAM figure is only the BIOS carve-out, and compute allocations come
        // from the GTT pool, which is system RAM. Free is then what GTT has left, capped by what the host can give.
        // MemAvailable counts the pages of the model this process maps, so a pool sized from it over-allocates by
        // that much; HIP.md says so where it explains the pool's placement.
        if total > t + (1 << 30) && let (Some(gt), Some(gu)) = (read(dev.join("mem_info_gtt_total")), read(dev.join("mem_info_gtt_used"))) {
            let avail = std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| s.lines()
                .find_map(|l| l.strip_prefix("MemAvailable:")?.trim().strip_suffix("kB")?.trim().parse::<usize>().ok())).map_or(usize::MAX, |k| k << 10);
            // Once per process: this runs on every mem_info, and the numbers are the load's, not each query's.
            if std::env::var_os("STRATA_VERBOSE").is_some() && !SHOWN_IGPU.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::say!("hip: integrated GPU, runtime total {} MiB, carve-out {} MiB, GTT {} of {} MiB used, host available {} MiB",
                            total >> 20, t >> 20, gu >> 20, gt >> 20, avail >> 20);
            }
            return Some(gt.saturating_sub(gu).min(avail));
        }
        Some(t.saturating_sub(read(dev.join("mem_info_vram_used"))?))
    });
    let at_bus = |dev: &std::path::Path, _| bus.is_some_and(|b| std::fs::canonicalize(dev).ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_lowercase())).is_some_and(|n| n == b));
    free_where(&at_bus).or_else(|| free_where(&|_, t: usize| t.abs_diff(total) <= 256 << 20))
}

/// The kernel names to load: `cuda::kernel_names_with(false, true)` has the int8 GEMM (`gemmi_*`/`gemmis_*`), which
/// this backend runs on the RDNA int8 dot (compat.h's `dp4a`) and load as the TU11x dp4a path does (no `gemmd_*`),
/// plus the kernels `kernels.cu` compiles only under `STRATA_HIP`.
fn kernel_names(wmma: bool, gemmi_r: bool) -> Vec<String> {
    let mut v = crate::cuda::kernel_names_with(false, true);
    v.extend(["rms_norm_rope_pairs", "minicpm5_sigmoid_mul"].map(String::from));
    if gemmi_r { for n in &mut v { if let Some(ty) = n.strip_prefix("gemmi_") { *n = format!("gemmi_r_{ty}"); } } }
    v.extend(["copy_words"].map(String::from));
    // MXFP8 is not among CUDA's types.
    v.extend(["dequant", "dequant_h", "dequant_hg", "gemv", "gemvn", "moe_gemv", "gemm", "gemms", "gemmm", "gemmf8", "gemmf8s"].map(|p| kname(p, GgmlType::MXFP8)));
    v.extend(["gemv_mxfp8_p", "gemvn_mxfp8_p", "moe_gemv_mxfp8_p", "quant_f8x"].map(String::from));
    // The repack and its GEMMs exist only in the WMMA build (`GEMMI_WMMA`).
    if wmma { v.extend(["gemm_x16", "vit_attn_x16"].map(String::from)); }
    if wmma && !gemmi_r { v.extend(["repack_q6k", "gemmi_q6_k_r", "gemmis_q6_k_r"].map(String::from)); }
    v.extend(["mla_attn_wmma", "idx_score_wmma", "attn_prefill_gather_wmma", "attn_prefill_gather_w32", "mla_qpack", "swiglu_q2", "hc_up_mix_q8_0", "qsa_sel_hist", "qsa_sel_count", "qsa_sel_write", "rms_norm_streams_q8", "dense_prefetch", "idx_select", "attn_sel_hip",
              "relu_sqr", "nemo_read", "nemo_write", "nemo_kv", "nemo_kv_rows", "nemo_score_dec", "attn_sel_split_wmma", "attn_sel_wmma", "nemo_attn", "nemo_attn_chunk", "nemo_gdp", "nemo_conv_chunk", "nemo_gdp_scan", "nemo_gdp_norm",
              "quant_f8", "nemo_moe_route", "nemo_moe_f8_dev", "nemo_down_col", "nemo_moe_combine"].map(String::from));
    // `ink_attn_paged` / `ink_clip_paged` are in the shared `kernels.cu` but only the HIP backend wires them for now
    // (the paged KV stream targets this card), so they ride the HIP-only list rather than the shared `KERNELS` (whose
    // count the CUDA `kernel_names` tests pin).
    v.extend(["ink_attn_paged", "ink_clip_paged"].map(String::from));
    // Paged llama-path kernels, launched by the HIP paged methods; CUDA compiles them but doesn't launch yet.
    for hd in [64, 128, 256, 512] {
        v.push(format!("attn_decode_paged_{hd}"));
        v.push(format!("attn_decode_gqa_paged_{hd}"));
    }
    for hd in [64, 128, 256] {
        v.push(format!("attn_prefill_paged_{hd}"));
    }
    v.push("kv_store_paged".to_string());
    v
}

/// Warps that share the column blocks of four rows in `nemo_moe_f8_dev` and `nemo_down_col`, the rule of the Vulkan backend (`down_split`): the split sets the
/// order of the sums, so another one gives other bits.
fn down_split(rows: usize, cols: usize, k: usize) -> usize {
    let mut split = 1;
    while split < 8 && (rows / 4) * split * k < 4096 && cols / 32 >= 8 * split { split *= 2; }
    split
}

/// The cards whose matrix cores take 8-bit floats (`STRATA_WMMA_F8` in `compat.h`).
fn f8_arch(arch: &str) -> bool { matches!(arch, "gfx1200" | "gfx1201") }

fn dp4a_arch(arch: &str) -> bool {
    matches!(arch.split(':').next().unwrap_or(arch), "gfx1030" | "gfx1031" | "gfx1032")
}

/// Whether `compat.h` defines `STRATA_WMMA` for `arch`, so `kernels.cu` compiles its WMMA paths when
/// `STRATA_HIP_WMMA` is not 0 (`GEMM_WMMA`).
fn wmma_arch(arch: &str) -> bool {
    const ARCHS: [&str; 9] = ["gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1200", "gfx1201"];
    ARCHS.contains(&arch.split(':').next().unwrap_or(arch))
}

/// Whether `kernels.cu` compiles `gemmi_r_*` in place of `gemmi_*` for `arch` (its `GEMMI_R`): the WMMA cards whose lanes hold 8 values
/// of K, gfx1200 and gfx1201. Loading and launching both go by this.
fn gemmi_r_arch(arch: &str) -> bool { wmma_arch(arch) && arch.starts_with("gfx12") }

impl Gpu {
    /// `attn_prefill_gather`, on the matrix cores when `wmma` and the shape is in `attn_prefill_gather_wmma`'s scope
    /// (f16 or q8 K and V cache, hd 256, group of at most 16), else the scalar kernel.
    #[allow(clippy::too_many_arguments)]
    fn attn_prefill_gather_with(&self, wmma: bool, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize,
                                hd: usize, scale: f32, sel: u64, sst: usize) -> anyhow::Result<()> {
        anyhow::ensure!(crate::cuda::attn_prefill_gather_reads_kv(self.kv_k_mode, self.kv_v_mode), "attn_prefill_gather: a turbo K/V cache needs the rotated Q");
        anyhow::ensure!(crate::cuda::attn_prefill_gather_fits(nh, nkv, hd),
                        "attn_prefill_gather: head_dim {hd} with {nh} heads on {nkv} KV heads unsupported (256, group 1/2/4/8/12/16)");
        let smem = crate::cuda::attn_prefill_gather_smem(nh / nkv, hd);
        anyhow::ensure!(smem <= self.max_smem, "attn_prefill_gather: {smem} B of shared memory, {} allowed", self.max_smem);
        if wmma && self.kv_k_mode <= 1 && self.kv_v_mode <= 1 {
            launch!(self, "attn_prefill_gather_wmma", cfg((t as u32, nkv as u32), 128, 0),
                    q, kc, vc, qg, out, step, t as i32, nh as i32, nkv as i32, scale, sel, sst as i32);
            return Ok(());
        }
        if self.dp4a && self.kv_k_mode <= 1 && self.kv_v_mode <= 1 && hd == 256 && nh == 8 * nkv {
            launch!(self, "attn_prefill_gather_w32", cfg((t as u32, nkv as u32), 32, 0),
                    q, kc, vc, qg, out, step, t as i32, nh as i32, nkv as i32, scale, sel, sst as i32);
            return Ok(());
        }
        launch!(self, "attn_prefill_gather", cfg((t as u32, nkv as u32), 128, smem as u32),
                q, kc, vc, qg, out, step, t as i32, nh as i32, nkv as i32, scale, sel, sst as i32);
        Ok(())
    }

    fn pin_range(&self, addr: usize, len: usize, read_only: bool) -> anyhow::Result<bool> {
        self.use_dev();
        const PAGE: usize = 4096;
        let (a, b) = (addr, addr + len);
        let held = self.pinned.read().unwrap().iter().find(|&&(s, e, _, _)| s <= a && b <= e).map(|&(_, _, _, ro)| ro);
        if let Some(ro) = held { return Ok(!ro || read_only); }
        let (pa, pb) = (a & !(PAGE - 1), b.div_ceil(PAGE) * PAGE);
        let mut flags = vec![ffi::HOST_REGISTER_PORTABLE];
        if read_only { flags.insert(0, ffi::HOST_REGISTER_READ_ONLY | ffi::HOST_REGISTER_PORTABLE) }
        let mut last = 0;
        for f in flags {
            last = unsafe { (self.hip.host_register)(pa as *mut c_void, pb - pa, f) };
            if last == ffi::HIP_SUCCESS {
                let mut dev: *mut c_void = std::ptr::null_mut();
                if unsafe { (self.hip.host_device_ptr)(&mut dev, pa as *mut c_void, 0) } != ffi::HIP_SUCCESS {
                    unsafe { (self.hip.host_unregister)(pa as *mut c_void) };
                    return Ok(false);
                }
                let ro = f & ffi::HOST_REGISTER_READ_ONLY != 0;
                self.pinned.write().unwrap().push((pa, pb, dev as u64, ro));
                return Ok(true);
            }
        }
        self.hip.check(last, "hipHostRegister").map(|_| false)
    }
}

/// `hipHostMalloc` host memory the GPU maps, zeroed. `cpu_reads`: the CPU attention reads and writes it, so it must
/// stay coherent; otherwise the GPU is the only reader and the non-coherent allocation is used (with the portable,
/// mapped one as the fallback for runtimes that reject the flag).
fn alloc_host_buf(hip: &Arc<ffi::Hip>, bytes: usize, cpu_reads: bool) -> anyhow::Result<Buf> {
    let flags = if cpu_reads { ffi::HOST_MALLOC_PORTABLE | ffi::HOST_MALLOC_MAPPED } else { ffi::HOST_MALLOC_NONCOHERENT };
    match host_malloc_buf(hip, bytes, flags) {
        Ok(b) => Ok(b),
        Err(e) if !cpu_reads => {
            crate::say!("hipHostMalloc(non-coherent) failed ({e}); using portable|mapped host memory");
            host_malloc_buf(hip, bytes, ffi::HOST_MALLOC_PORTABLE | ffi::HOST_MALLOC_MAPPED)
        }
        Err(e) => Err(e),
    }
}

fn host_malloc_buf(hip: &Arc<ffi::Hip>, bytes: usize, flags: u32) -> anyhow::Result<Buf> {
    let n = bytes.max(1);
    let mut host: *mut c_void = std::ptr::null_mut();
    hip.check(unsafe { (hip.host_malloc)(&mut host, n, flags) }, "hipHostMalloc")?;
    // The device address is what the kernels use; it is not required to equal the host address.
    let mut dev: *mut c_void = std::ptr::null_mut();
    if let Err(e) = hip.check(unsafe { (hip.host_device_ptr)(&mut dev, host, 0) }, "hipHostGetDevicePointer") {
        unsafe { (hip.host_free)(host) };
        return Err(e);
    }
    unsafe { std::ptr::write_bytes(host as *mut u8, 0, n) };
    Ok(Buf::new(dev as u64, n, PinnedHost { hip: hip.clone(), p: host }))
}

impl Backend for Gpu {
    fn gemm_grouped(&self, ty: GgmlType, rows: usize, cols: usize, tiles_dev: u64, tiles_host: &[u64],
                    x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        let full_act = act;
        let (same, act) = (act & SAME_X != 0, act & 3);
        let _ = (same, n_x);
        let dot2 = |g: &Gpu| g.gemm(ty, rows, cols, tiles_dev, tiles_host.len() / 2, x, x_stride, n_x, xrow, y, y_stride, full_act);
        let Some(slot_bytes) = rows.checked_mul(cols).and_then(|n| n.checked_mul(2)) else { return dot2(self) };
        if tiles_host.len() < 2 || cols % 8 != 0 || act > 2 || ty.float_x() || self.blas.is_none() || self.int8_gemm(ty)
            || slot_bytes > BLAS_W_BYTES || rows % 4 != 0 || MOE_FALLBACK.load(std::sync::atomic::Ordering::Relaxed)
            || x_stride % 4 != 0 || y_stride % 4 != 0 || x_stride < cols || y_stride < rows {
            return dot2(self);
        }
        MOE_PARTIAL.store(false, std::sync::atomic::Ordering::Relaxed);
        match self.gemm_grouped_blas(ty, rows, cols, tiles_host, x, x_stride, xrow, y, y_stride, act) {
            Ok(()) => Ok(()),
            Err(e) if MOE_PARTIAL.load(std::sync::atomic::Ordering::Relaxed) => Err(e),
            Err(e) => {
                if !MOE_FALLBACK.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    crate::say!("hipblas experts: {e:#}; the dot2 kernel takes over");
                }
                dot2(self)
            }
        }
    }

    fn name(&self) -> &'static str { "hip" }

    fn device(&self) -> String { self.hip.device_name(self.device as i32) }

    fn copies_from_file(&self) -> bool {
        self.hip.attribute(ffi::ATTR_INTEGRATED, self.device as i32).is_ok_and(|v| v == 0)
    }

    fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
        self.use_dev();
        self.check_floor(bytes)?;
        let b = alloc_raw(&self.hip, Some(&self.freed), bytes)?;
        self.fill(&b)?;
        Ok(b)
    }

    fn set_vram_margin(&self, bytes: usize) { self.margin.store(bytes, std::sync::atomic::Ordering::Relaxed) }

    fn bind_granule(&self) -> usize { portions::GRANULE }

    /// Device memory only. Not on an integrated GPU, whose memory is the RAM the experts are in already.
    fn portions(&self, bytes: usize, portion: usize, host: bool) -> anyhow::Result<Option<Arc<dyn crate::backend::Portions>>> {
        if host || !self.copies_from_file() || crate::vulkan::NO_PORTIONS.load(std::sync::atomic::Ordering::Relaxed) { return Ok(None); }
        self.use_dev();
        let total = self.mem_info()?.1;
        // Without an address range the caller allocates.
        let r = portions::Range::new(&self.hip, self.device, (total, self.pci.clone()), &self.pieces, bytes, portion).unwrap_or_else(|e| { crate::detail!("hip: no memory in portions: {e:#}"); None });
        Ok(r.map(|r| Arc::new(r) as _))
    }

    /// `STRATA_KV_HOST` on HIP: the K/V cache in pinned host memory mapped into the device address space, so the
    /// GPU kernels read it over PCIe and the VRAM it would take is free for experts. The CPU attention reads and
    /// writes this cache when the layer decodes on the CPU, so the pages stay CPU-coherent.
    fn alloc_host(&self, bytes: usize) -> anyhow::Result<Buf> { alloc_host_buf(&self.hip, bytes, true) }

    /// A host cache only the GPU reads (a sparse layer's K/V): allocated non-coherent, which lets the GPU cache the
    /// pages and makes the scattered per-cell reads noticeably cheaper (gfx11: 433-461 -> 151-194 us a launch).
    fn alloc_host_gpu_reads(&self, bytes: usize) -> anyhow::Result<Buf> { alloc_host_buf(&self.hip, bytes, false) }

    /// `htod_on` the kernels' stream, or the copy queue inside `beside`: a copy inside it runs beside the kernels.
    fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        let st = if self.copying.load(Relaxed) { self.copyq } else if self.beside.load(Relaxed) { self.side } else { self.stream };
        self.htod_on(st, src, dst, off)
    }

    fn htod_side(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> { self.htod_on(self.side, src, dst, off) }

    /// `hipHostRegister` of the pages under the range, read-only when the runtime takes that flag (the model file is
    /// mapped read-only).
    unsafe fn pin_host_at(&self, addr: usize, len: usize) -> anyhow::Result<bool> { self.pin_range(addr, len, true) }
    fn pin_host_rw(&self, data: &[u8]) -> anyhow::Result<bool> { self.pin_range(data.as_ptr() as usize, data.len(), false) }
    /// Release the registration that holds the range (the one `pin_host` answered `Ok(true)` from, which may be a
    /// larger range the caller then keeps nothing of). A registration that only partly covers it is left alone.
    fn unpin_host_at(&self, addr: usize, len: usize) {
        let (a, b) = (addr, addr + len);
        self.pinned.write().unwrap().retain(|&(s, e, _, _)| {
            if s <= a && b <= e { unsafe { (self.hip.host_unregister)(s as *mut c_void) }; return false; }
            true
        });
    }
    /// `htod` from a range this registered reads `src` directly, without the ring.
    fn host_is_pinned(&self, data: &[u8]) -> bool {
        let (a, b) = (data.as_ptr() as usize, data.as_ptr() as usize + data.len());
        self.pinned.read().unwrap().iter().any(|&(s, e, _, _)| s <= a && b <= e)
    }
    /// Cached host memory of the driver, on a card with memory of its own. Kernels reach it at the same address.
    fn alloc_host_mapped(&self, bytes: usize) -> anyhow::Result<Option<(Buf, *mut u8)>> {
        if !self.copies_from_file() { return Ok(None); }
        self.use_dev();
        let mut p: *mut c_void = std::ptr::null_mut();
        let r = unsafe { (self.hip.host_malloc)(&mut p, bytes.max(1), ffi::HOST_MALLOC_PORTABLE | ffi::HOST_MALLOC_MAPPED) };
        if r != ffi::HIP_SUCCESS { return Ok(None); }
        let at = p as usize;
        self.homes.write().unwrap().push((at, at + bytes));
        Ok(Some((Buf::new(at as u64, bytes, PinnedHome { homes: self.homes.clone(), at, _mem: PinnedHost { hip: self.hip.clone(), p } }), p.cast())))
    }
    fn in_host_mapped(&self, data: &[u8]) -> bool {
        let (a, b) = (data.as_ptr() as usize, data.as_ptr() as usize + data.len());
        self.homes.read().unwrap().iter().any(|&(s, e)| s <= a && b <= e)
    }
    /// Registered pages (`pin_host`) as well as `alloc_host_mapped` memory.
    fn copies_in_place(&self, data: &[u8]) -> bool { self.pinned_end(data.as_ptr() as usize, data.as_ptr() as usize + data.len()).is_some() }
    fn host_ptr(&self, data: &[u8]) -> Option<u64> {
        let (a, b) = (data.as_ptr() as usize, data.as_ptr() as usize + data.len());
        self.pinned.read().unwrap().iter().find(|&&(s, e, d, _)| s <= a && b <= e && d != 0).map(|&(s, _, d, _)| d + (a - s) as u64)
    }
    fn side_mark(&self) -> anyhow::Result<usize> { self.mark(self.side) }
    fn main_waits(&self, m: usize) -> anyhow::Result<()> { self.wait_mark(self.stream, m) }
    fn main_mark(&self) -> anyhow::Result<usize> { self.mark(self.stream) }
    fn side_waits(&self, m: usize) -> anyhow::Result<()> { self.wait_mark(self.side, m) }
    /// On `copyq`, which `dtoh` does not wait for: a prompt's experts are copied two layers ahead, and every layer reads its
    /// router back. The DMA reads the registered pages; copies that go on where the one before ended, on both sides, are
    /// queued as one (a copy of 1 MiB runs at 13.1 GB/s, one of 16 MiB at 14.1).
    fn stage_many(&self, copies: &[(&[u8], u64)], after: usize) -> anyhow::Result<usize> {
        if copies.iter().any(|c| !self.copies_in_place(c.0)) {
            self.side_waits(after)?;
            self.htod_side_many(copies)?;
            return self.side_mark();
        }
        if self.route.on() {
            // Nothing waits for these but the next step (`nemo_moe_route`) and `sync`.
            self.route.copies.lock().unwrap().push_back((after, copies.iter().map(|&(s, d)| (s.as_ptr() as usize, s.len(), d)).collect()));
            return Ok(after);
        }
        self.wait_mark(self.copyq, after)?;
        self.stage_pinned(copies)
    }

    fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
        anyhow::ensure!(off + dst.len() <= src.len(), "dtoh: {} bytes at {off} from {}", dst.len(), src.len());
        if self.past_engine(src.addr() + off as u64, dst.len()) {
            self.use_dev();
            let mut g = self.staging.lock().unwrap();
            for (i, c) in dst.chunks_mut(RING).enumerate() {
                let a = self.ring_region(&mut g, c.len())?;
                self.copy_words(src.addr() + (off + i * RING) as u64, g._pin.addr() + a as u64, c.len())?;
                self.wait_compute()?;
                if self.route.on() {
                    // A late step (`RouteWait`): the copy is still to come, and the caller reads again.
                    let ev = Event::new(&self.hip)?;
                    ev.record(self.stream)?;
                    g.busy.push_back((a, a + c.len(), ev));
                    return Ok(());
                }
                unsafe { std::ptr::copy_nonoverlapping(g.host.add(a), c.as_mut_ptr(), c.len()) };
            }
            return Ok(());
        }
        self.wait_compute()?;
        if self.route.on() { return Ok(()); }
        let (to, from) = (dst.as_mut_ptr() as u64, src.addr() + off as u64);
        self.pieces.split(from, from, dst.len(), |o, n| {
            let r = unsafe { (self.hip.memcpy_async)((to + o as u64) as *mut c_void, (from + o as u64) as *const c_void, n, ffi::MEMCPY_D2H, self.reads) };
            self.hip.check(r, "hipMemcpyAsync(dtoh)")
        })?;
        self.hip.check(unsafe { (self.hip.stream_sync)(self.reads) }, "hipStreamSynchronize(dtoh)")
    }

    fn dtoh_async(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
        anyhow::ensure!(off.checked_add(dst.len()).is_some_and(|end| end <= src.len()),
            "dtoh: {} bytes at {off} from {}", dst.len(), src.len());
        let st = if self.beside.load(std::sync::atomic::Ordering::Relaxed) { self.side } else { self.stream };
        self.copy_on(st, dst.as_mut_ptr() as u64, src.addr() + off as u64, dst.len(), ffi::MEMCPY_D2H, "hipMemcpyAsync(dtoh)")
    }

    fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()> {
        self.use_dev();
        anyhow::ensure!(src_off + bytes <= src.len() && dst_off + bytes <= dst.len(), "dtod: {bytes} bytes out of range");
        if self.route.queued_already() { return Ok(()); }
        if (dst.addr() + dst_off as u64) % 16 == 0 && self.past_engine(src.addr() + src_off as u64, bytes) {
            return self.copy_words(src.addr() + src_off as u64, dst.addr() + dst_off as u64, bytes);
        }
        self.copy_on(self.stream, dst.addr() + dst_off as u64, src.addr() + src_off as u64, bytes, ffi::MEMCPY_D2D, "hipMemcpyAsync(dtod)")
    }

    /// On the stream, so it is ordered against the copies and launches around it (the plain `hipMemset` goes to the
    /// null stream and can land after a copy that was queued for the same buffer).
    fn memset(&self, dst: &Buf) -> anyhow::Result<()> { if self.route.queued_already() { Ok(()) } else { self.fill(dst) } }

    fn mem_info(&self) -> anyhow::Result<(usize, usize)> {
        self.use_dev();
        let (mut free, mut total) = (0usize, 0usize);
        self.hip.check(unsafe { (self.hip.mem_get_info)(&mut free, &mut total) }, "hipMemGetInfo")?;
        // The driver's figure counts the desktop and other processes, which HIP's does not; it lags our own frees.
        // Our own recent frees are added back only with `--vram-margin`, whose floor needs the figure to be current.
        let back = if crate::backend::margin_floor() { self.freed.sum_at(std::time::Instant::now()) } else { 0 };
        let drm = drm_free(total, self.pci.as_deref()).map(|d| d + back);
        Ok((free.min(drm.unwrap_or(usize::MAX)), total))
    }

    /// HIP counts this process's allocations itself (`hipMemGetInfo` leaves out other processes'), a free at once.
    fn mem_used(&self) -> Option<usize> {
        self.use_dev();
        let (mut free, mut total) = (0usize, 0usize);
        (unsafe { (self.hip.mem_get_info)(&mut free, &mut total) } == ffi::HIP_SUCCESS).then(|| total.saturating_sub(free))
    }

    fn free_now(&self) -> Option<usize> { drm_free(self.mem_info().ok()?.1, self.pci.as_deref()) }

    fn sync(&self) -> anyhow::Result<()> { self.wait() }

    fn kick_signal(&self) -> anyhow::Result<Option<HostSignal>> {
        self.use_dev();
        anyhow::ensure!(!self.capturing(), "kick_signal inside a graph");
        self.signals.kick(self.stream).map(Some)
    }
    fn signal_waiter(&self) -> Option<SignalWaiter> {
        let s = self.signals.clone();
        Some(Arc::new(move |signal| s.wait(signal)))
    }

    fn stalled(&self) -> bool { self.route.stalled() }

    fn beside_overlaps(&self) -> bool { true }

    fn beside_active(&self) -> bool { self.beside.load(std::sync::atomic::Ordering::Relaxed) }

    /// CUDA's shape on the copy queue `htod_side` already has: the side queue waits for the main one as it stands
    /// now, `f`'s copies queue there beside its launches, and the main queue waits on the PREVIOUS `beside`'s mark
    /// only, so this step's copies hide behind the next step's kernels. Main's 64-slot mark ring is enough: the lag is
    /// waited on at the next `beside`, one mark later, and a wait on a wrapped slot over-synchronises, which is safe.
    fn beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        let start = self.mark(self.stream)?;
        self.wait_mark(self.side, start)?;
        struct Off<'a>(&'a std::sync::atomic::AtomicBool, bool);
        impl Drop for Off<'_> {
            fn drop(&mut self) { self.0.store(self.1, std::sync::atomic::Ordering::Relaxed) }
        }
        let prev = self.beside.swap(true, std::sync::atomic::Ordering::Relaxed);
        let _off = Off(&self.beside, prev);
        let r = f();
        let m = self.mark(self.side)?;
        // Only the previous beside's copies: waiting on this one would put the kernels behind them.
        if let Some(p) = self.beside_lag.lock().unwrap().replace(m) { self.wait_mark(self.stream, p)?; }
        r
    }

    fn copy_beside_overlaps(&self) -> bool {
        copy_queue_enabled(*STAGE_EARLY, self.stream_copy.load(std::sync::atomic::Ordering::Relaxed))
    }

    fn async_copy_capability(&self) -> crate::backend::AsyncCopyCapability {
        crate::backend::AsyncCopyCapability::DedicatedCopyQueue
    }

    fn enable_stream_copy(&self) {
        self.stream_copy.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    fn copy_waits(&self, main_mark: usize) -> anyhow::Result<()> {
        if !self.copy_beside_overlaps() { return Ok(()); }
        self.wait_mark(self.copyq, main_mark)
    }

    /// With early expert staging or async weight streaming, the copies of `f` run on `copyq` after the kernels
    /// queued so far and beside those queued after, until `copy_join`.
    fn copy_beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        // Neither early staging nor async weight streaming: the dedicated copy queue is idle, so the copies go on
        // the side stream (`beside`), which `copy_join` waits on. Paged KV stream-ins land here.
        if !self.copy_beside_overlaps() { return self.beside(f) }
        let start = self.mark(self.stream)?;
        self.wait_mark(self.copyq, start)?;
        self.copy_independent(f)
    }

    fn copy_independent(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.copy_beside_overlaps() { return self.beside(f) }
        self.use_dev();
        struct Off<'a>(&'a std::sync::atomic::AtomicBool, bool);
        impl Drop for Off<'_> {
            fn drop(&mut self) { self.0.store(self.1, Relaxed); }
        }
        let prev = self.copying.swap(true, Relaxed);
        let _off = Off(&self.copying, prev);
        let r = f();
        let rec = self.copy_ev.record(self.copyq);
        if rec.is_ok() {
            self.copy_pending.store(true, Relaxed);
        }
        if r.is_err() || rec.is_err() {
            // Drain copyq on partial submission error so callers never reclaim buffers with in-flight DMAs.
            let _ = unsafe { (self.hip.stream_sync)(self.copyq) };
            self.copy_pending.store(false, Relaxed);
        }
        r?;
        rec
    }

    fn copy_join(&self) -> anyhow::Result<()> {
        if !*STAGE_EARLY { return self.beside_join(); }
        if !self.copy_pending.swap(false, std::sync::atomic::Ordering::Relaxed) { return Ok(()) }
        self.use_dev();
        self.hip.check(unsafe { (self.hip.stream_wait_event)(self.stream, self.copy_ev.ev, 0) }, "hipStreamWaitEvent(copy)")
    }

    fn copy_mark(&self) -> anyhow::Result<usize> {
        if !self.copy_beside_overlaps() { return Ok(0) }
        self.use_dev();
        let i = self.next_copy_mark.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % COPY_MARKS;
        self.copy_marks[i].record(self.copyq)?;
        Ok(i)
    }

    fn copy_wait(&self, m: usize) -> anyhow::Result<()> {
        if !self.copy_beside_overlaps() { return self.copy_join() }
        self.use_dev();
        self.hip.check(unsafe { (self.hip.stream_wait_event)(self.stream, self.copy_marks[m % COPY_MARKS].ev, 0) }, "hipStreamWaitEvent(copy mark)")
    }

    /// Ops after this see every `beside`'s copies: the main queue waits on the side queue as it stands now.
    fn beside_join(&self) -> anyhow::Result<()> {
        self.beside_lag.lock().unwrap().take();
        let m = self.mark(self.side)?;
        self.wait_mark(self.stream, m)
    }

    /// Recorded with `hipStreamBeginCapture`: the same launches, replayed by the driver with no host work.
    /// HIP refuses an allocation on a capturing stream ("operation not permitted when stream is capturing"), where
    /// CUDA's stream-ordered allocator allows it, so anything a step allocates has to be made before the capture (the
    /// rope table defers itself, see `rope_fr`). `STRATA_HIP_GRAPH=0` turns capture off.
    fn capturing(&self) -> bool { self.capturing() }
    fn graph(&self, key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        use std::sync::atomic::Ordering;
        self.use_dev();
        if *NO_GRAPH || *KPROF || *SYNC_EACH || self.graph_failed.load(Ordering::Relaxed) { return f() }
        if let Some(g) = self.graphs.lock().unwrap().get(&key) {
            let r = unsafe { (self.hip.graph_launch)(g.exec, self.stream) };
            return self.hip.check(r, "hipGraphLaunch");
        }
        // Each graph holds device memory and `step_rows` keys one per combination of sequence slots: past the cap a
        // forward runs uncaptured (the CUDA backend caps for the same reason).
        if self.graphs.lock().unwrap().len() >= GRAPHS_MAX { return f() }
        if self.capturing() { return f() }  // never nest captures
        // A capture or instantiate failure is not fatal, and the ops of a failed capture never ran: latch the flag
        // (later forwards here run uncaptured) and run `f`. An out-of-memory instantiate — seen on a 16 GB card when the
        // core graph holds the whole repeating core — is exactly the case to survive. An empty graph is not: nothing
        // was recorded, so a forward would compute nothing, and that is a bug that must fail loudly.
        let failed = |e: anyhow::Error, f: &mut dyn FnMut() -> anyhow::Result<()>| {
            self.graph_failed.store(true, Ordering::Relaxed);
            crate::say!("hip: graph capture failed ({e:#}); forwards run uncaptured from here");
            f()
        };
        if let Err(e) = self.hip.check(unsafe { (self.hip.stream_begin_capture)(self.stream, ffi::CAPTURE_MODE_THREAD_LOCAL) }, "hipStreamBeginCapture") {
            return failed(e, f);
        }
        let r = f();
        let mut graph: ffi::Graph = std::ptr::null_mut();
        let end = unsafe { (self.hip.stream_end_capture)(self.stream, &mut graph) };
        r?;
        self.hip.check(end, "hipStreamEndCapture")?;
        anyhow::ensure!(!graph.is_null(), "empty HIP graph");
        let mut exec: ffi::GraphExec = std::ptr::null_mut();
        if let Err(e) = self.hip.check(unsafe { (self.hip.graph_instantiate)(&mut exec, graph, 0) }, "hipGraphInstantiate") {
            unsafe { (self.hip.graph_destroy)(graph) };
            return failed(e, f);
        }
        self.hip.check(unsafe { (self.hip.graph_launch)(exec, self.stream) }, "hipGraphLaunch")?;
        // A rope table the capture lacked: make it, and capture again next time (this graph computes it per call).
        let want = std::mem::take(&mut self.fr.lock().unwrap().1);
        if !want.is_empty() {
            for (base, n_rot) in want { self.rope_fr(base, n_rot)?; }
            return Ok(());
        }
        self.graphs.lock().unwrap().insert(key, Graph { exec, graph, hip: self.hip.clone() });
        Ok(())
    }

    fn graph_clear(&self) -> anyhow::Result<()> {
        self.sync()?;
        self.graphs.lock().unwrap().clear();
        Ok(())
    }

    /// Pinned host memory mapped into the device address space (the CPU expert worker's mailbox).
    fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
        self.use_dev();
        let n = words.max(1);
        let mut host: *mut c_void = std::ptr::null_mut();
        self.hip.check(unsafe { (self.hip.host_malloc)(&mut host, 4 * n, ffi::HOST_MALLOC_PORTABLE | ffi::HOST_MALLOC_MAPPED) }, "hipHostMalloc")?;
        let mut dev: *mut c_void = std::ptr::null_mut();
        self.hip.check(unsafe { (self.hip.host_device_ptr)(&mut dev, host, 0) }, "hipHostGetDevicePointer")?;
        unsafe { std::ptr::write_bytes(host as *mut u8, 0, 4 * n) };
        let owner = PinnedHost { hip: self.hip.clone(), p: host };
        Ok((Buf::new(dev as u64, 4 * n, owner), host.cast()))
    }

    fn kv_words(&self, n: usize, hd: usize) -> usize { crate::cuda::kv_mode_words(self.kv_k_mode, n, hd) }
    fn kv_words_v(&self, n: usize, hd: usize) -> usize { crate::cuda::kv_mode_words(self.kv_v_mode, n, hd) }

    // ---- kernels -------------------------------------------------------------------------------------------------

    fn gemm(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, x: u64, x_stride: usize, n_x: usize,
            xrow: u64, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        self.gemm_raw(ty, rows, cols, tiles, n_tiles, 0, 0, x, x_stride, n_x, xrow, y, y_stride, act, 1.0f32)
    }

    fn gemm_dense(&self, w: &GpuTensor, n: usize, x: u64, x_stride: usize, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        if act & 3 == 1 && w.adapter.is_some() { return self.adapters.swiglu(self, w, n, x, x_stride, y, y_stride, act); }
        let (rows, cols) = (w.rows, w.cols);
        let weight_ok = rows.checked_mul(cols).and_then(|v| v.checked_mul(2)).is_some_and(|b| b <= BLAS_W_BYTES);
        let act_ok = (act & 3) <= 2 && act & !(3 | SAME_X | SAME_W) == 0;
        let take = *DENSE_ON && !DENSE_FALLBACK.load(std::sync::atomic::Ordering::Relaxed) && !DENSE_PARTIAL.load(std::sync::atomic::Ordering::Relaxed)
            && self.blas.is_some() && n >= DENSE_MIN && act_ok && weight_ok && !(self.int8_gemm(w.ty) && cols % 128 == 0)
            && w.ty.block_elems() >= 32 && cols % 8 == 0 && rows % 4 == 0 && x_stride % 4 == 0 && y_stride % 4 == 0
            && x_stride >= cols && y_stride >= rows;
        if take {
            match self.gemm_dense_blas(w, n, x, x_stride, y, y_stride, act & 3) {
                Ok(()) => return self.adapters.after(self, w, x, x_stride, y, y_stride, n),
                Err(e) if DENSE_PARTIAL.load(std::sync::atomic::Ordering::Relaxed) => return Err(e),
                Err(e) => {
                    if !DENSE_FALLBACK.load(std::sync::atomic::Ordering::Relaxed) { crate::say!("hipblas dense GEMM ({} {rows} x {cols}, {n} tokens): {e:#}; the dot2 kernel takes over", w.ty.name()); }
                    DENSE_FALLBACK.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        // Q6_K repack (`STRATA_Q6K_REPACK=1`): dense weights only, up to 34 MB (one at a time, scratch reused).
        let rp_wd = if std::env::var("STRATA_Q6K_REPACK").is_ok_and(|v| v == "1") && w.ty == GgmlType::Q6K && !self.capturing() {
            self.q6k_repack(w.ptr, rows, cols)?
        } else { 0 };
        self.gemm_raw_rp(w.ty, rows, cols, 0, n.div_ceil(GEMM_BM), w.ptr, n, x, x_stride, n, 0, y, y_stride, act, w.scale, rp_wd)?;
        self.adapters.after(self, w, x, x_stride, y, y_stride, n)
    }

    /// Whether the dense int8 prefill GEMM (quant_q8 + gemmi_*/gemmis_*) runs for `ty`: the type policy, and only on a
    /// target that compiles an int8 branch (`GEMMI_WMMA`: gfx11/gfx12 with `STRATA_HIP_WMMA` on; `GEMMI_DP4A`:
    /// gfx1030..gfx1032 on the native `__dp4a`). The column gate (cols % 128) is per call, in `gemm_raw`.
    fn int8_gemm(&self, ty: GgmlType) -> bool { (self.wmma_gemm() || self.dp4a) && self.mmq_on(ty) }

    /// The same question as `int8_gemm`, and they must not disagree: the tests build their reference from this, and
    /// a `true` here with `int8_gemm` false made them read a Q2_0 GEMM 0.0043 off the f16 result (#228). The trait
    /// default is CUDA's type policy alone, with no device in it.
    fn mmq(&self, ty: GgmlType) -> bool { self.int8_gemm(ty) }

    fn gemv(&self, w: &GpuTensor, x: u64, y: u64) -> anyhow::Result<()> {
        let (ncols, kn) = Self::gemv_cols("gemv", w.ty, w.cols)?;
        let (c, rpw) = self.gemv_cfg(w.ty, w.rows, w.cols, 1);
        launch!(self, &kn, c, w.ptr, x, y, w.rows as i32, ncols, rpw, 0u64, 0i64, 0i64, 0i32, w.scale, 1.0f32, 0.0f32);
        self.adapters.after(self, w, x, w.cols, y, w.rows, 1)
    }

    fn gemvq2_silu(&self, a: &GpuTensor, b: &GpuTensor, x: u64, xq: u64, ya: u64, yb: u64, sc: f32, nt: usize) -> anyhow::Result<bool> {
        // `gemvq2` with hc_silu fused into the store of `a` (the kernels' hsc, blockIdx.z 0 only): the quantized
        // store applies silu(y * sc) to the y it would store, so the bits are those of the two kernels.
        // The launch is sized for `a`, so it must be the larger matrix; the float GEMV has no hsc.
        if a.adapter.is_some() || b.adapter.is_some() || Self::float_ty(a.ty) || a.ty != b.ty || a.cols != b.cols || a.rows < b.rows || sc == 0.0 { return Ok(false); }
        self.gemvq_pair(a, x, a.cols, xq, ya, a.rows, nt, (b.ptr as i64 - a.ptr as i64, yb as i64 - ya as i64, b.rows as i32, b.scale), 2, sc)?;
        Ok(true)
    }

    fn gemvn(&self, w: &GpuTensor, x: u64, x_stride: usize, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        self.gemvq(w, x, x_stride, 0, y, y_stride, nt)
    }

    fn gemvq(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        self.gemvq_pair(w, x, x_stride, xq, y, y_stride, nt, (0, 0, 0, 1.0f32), 1, 0.0)?;
        self.adapters.after(self, w, x, x_stride, y, y_stride, nt)
    }

    fn gemvq2(&self, a: &GpuTensor, b: &GpuTensor, x: u64, x_stride: usize, xq: u64, ya: u64, yb: u64, nt: usize) -> anyhow::Result<()> {
        if a.ty != b.ty || a.cols != b.cols {
            self.gemvq(a, x, x_stride, xq, ya, a.rows, nt)?;
            return self.gemvq(b, x, x_stride, xq, yb, b.rows, nt);
        }
        let ((a, ya), (b, yb)) = if a.rows >= b.rows { ((a, ya), (b, yb)) } else { ((b, yb), (a, ya)) };
        self.gemvq_pair(a, x, x_stride, xq, ya, a.rows, nt, (b.ptr as i64 - a.ptr as i64, yb as i64 - ya as i64, b.rows as i32, b.scale), 2, 0.0)?;
        self.adapters.after(self, a, x, x_stride, ya, a.rows, nt)?;
        self.adapters.after(self, b, x, x_stride, yb, b.rows, nt)
    }

    fn adapter_steps(&self) -> Option<&crate::backend::AdapterSteps> { Some(&self.adapters) }
    fn adapter_add(&self, b: &GpuTensor, _rank: usize, z: u64, live: u64, y: u64, ys: usize, nt: usize) -> anyhow::Result<()> {
        // `lora_b` writes its rows of y without a gap: one launch, or one a row.
        let (launches, rows) = if nt == 1 || ys == b.rows { (1, nt) } else { (nt, 1) };
        for t in 0..launches {
            launch!(self, "lora_b", cfg((rows as u32, b.rows.div_ceil(256) as u32), 256, 0), b.ptr, b.cols as i32, b.rows as i32, 1i32, 0u64, live, 0u64, b.scale,
                z + 4 * (t * b.cols) as u64, 1i32, y + 4 * (t * ys) as u64);
        }
        Ok(())
    }

    fn supports_gemv_rows(&self) -> bool { true }

    fn gemv_rows(&self, w: &GpuTensor, x: u64, ids: u64, n_rows: usize, y: u64) -> anyhow::Result<()> {
        self.gemv_rows_n(w, x, w.cols, 0, ids, n_rows, y, 1)
    }

    /// `y[t * n_rows + i] = W[ids[i]] x[t]`: gemvn's launch over the rows named by `ids` (i32), four inputs a launch
    /// (as `cuda::Gpu::gemv_rows_n`; the `gemvr_*` kernels are the same source). Without `xq` the kernel keeps its own
    /// quantized copy of each input in shared memory: a launch then takes as many inputs as fit there.
    fn gemv_rows_n(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, ids: u64, n_rows: usize, y: u64, nt: usize) -> anyhow::Result<()> {
        if Self::float_ty(w.ty) || w.adapter.is_some() { bail!("gemv_rows: float weights or an adapter unsupported"); }
        if nt == 0 { bail!("gemv_rows_n: no inputs"); }
        if n_rows == 0 { return Ok(()); }
        let (ncols, kn) = Self::gemv_cols("gemvr", w.ty, w.cols)?;
        let (mut c, rpw) = self.gemv_cfg(w.ty, n_rows, w.cols, 1);
        let per = c.shared_mem_bytes;
        let cap = if xq == 0 { (self.max_smem / (per as usize).max(1)).clamp(1, 4) } else { 4 };
        for t0 in (0..nt).step_by(cap) {
            let n = (nt - t0).min(cap);
            let (xt, yt) = (x + 4 * (t0 * x_stride) as u64, y + 4 * (t0 * n_rows) as u64);
            let (xqt, xdo) = if xq == 0 { (0, 0) } else { (xq + (t0 * w.cols) as u64, ((nt - t0) * w.cols + t0 * w.cols / 8) as i64) };
            c.shared_mem_bytes = if xq == 0 { per * n as u32 } else { 0 };
            if c.shared_mem_bytes as usize > self.max_smem { bail!("gemv_rows: {} columns need {} B of shared memory", w.cols, c.shared_mem_bytes); }
            launch!(self, &kn, c, w.ptr, ids, xt, x_stride as i32, yt, n_rows as i32, ncols, rpw, n as i32, xqt, xdo, w.scale);
        }
        Ok(())
    }

    fn moe_gemv(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize,
                xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64) -> anyhow::Result<()> {
        let (ncols, kn) = Self::gemv_cols("moe_gemv", ty, cols)?;
        let (mut c, mut rpw) = self.gemv_cfg(ty, rows, cols, k);
        if rpw == 1 && !Self::float_ty(ty) {
            rpw = 2;
            c.grid_dim.0 = rows.div_ceil(2 * (Self::gemv_block(k) as usize / 32)) as u32;
        }
        let (w2, y2) = pair.unwrap_or((0, 0));
        c.grid_dim.2 = if pair.is_some() { 2 } else { 1 };
        if xq != 0 { c.shared_mem_bytes = 0; }
        launch!(self, &kn, c, w, ids, stride as i64, x, x_stride as i32, xg as i32, y, rows as i32, ncols, rpw, w2, y2, xq);
        Ok(())
    }

    fn dequant(&self, w: &GpuTensor, rows: usize, out: u64) -> anyhow::Result<()> {
        launch!(self, &kname("dequant", w.ty), cfg((rows as u32, 1), 256, 0), w.ptr, out, Self::gemv_cols("dequant", w.ty, w.cols)?.0, w.scale);
        Ok(())
    }

    fn quant_xq(&self, x: u64, x_stride: usize, n: usize, nt: usize, out: u64) -> anyhow::Result<()> {
        launch!(self, "quant_xq", cfg((nt as u32, 1), 256, 0), x, x_stride as i32, n as i32, out);
        Ok(())
    }

    fn rms_norm(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
        self.rms_norm_q(x, x_stride, w, out, out_stride, n, rows, eps, 0, 0)
    }

    fn rms_norm_q(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32, xq: u64, res: u64) -> anyhow::Result<()> {
        launch!(self, "rms_norm", cfg((rows as u32, 1), 512, 0), x, x_stride as i32, w, out, out_stride as i32, n as i32, eps, xq, res, 1i32);
        Ok(())
    }

    fn rms_norm_streams_q8(&self, x: u64, w: u64, out: u64, n: usize, hc: usize, nt: usize, eps: f32) -> anyhow::Result<bool> {
        let (cols, need) = (hc * n, nt * (hc * n + hc * n / 8 + hc * n / 4));
        let mut q8 = self.q8.lock().unwrap();
        q8.1 = None;
        if !(self.wmma_gemm() || self.dp4a) || !cols.is_multiple_of(128) || !n.is_multiple_of(512) || nt == 0 { return Ok(false); }
        if q8.0.len() < need {
            if self.capturing() { return Ok(false); }
            self.check_floor(need)?;
            q8.0 = alloc_raw(&self.hip, Some(&self.freed), need)?;
        }
        let xq = self.ptr(&q8.0);
        launch!(self, "rms_norm_streams_q8", cfg(((nt * hc) as u32, 1), 512, 0), x, w, out, n as i32, eps, hc as i32, xq);
        // The key a gemm_dense of `out` (rows hc * n apart) has: the rows are those it would quantize.
        q8.1 = Some([out, cols as u64, nt as u64, cols as u64]);
        Ok(true)
    }

    fn rms_norm_streams(&self, x: u64, w: u64, out: u64, n: usize, hc: usize, nt: usize, eps: f32, xq: u64) -> anyhow::Result<()> {
        launch!(self, "rms_norm", cfg(((nt * hc) as u32, 1), 512, 0), x, n as i32, w, out, n as i32, n as i32, eps, xq, 0u64, hc as i32);
        Ok(())
    }

    fn argmax_rows(&self, x: u64, n: usize, rows: usize, out: u64) -> anyhow::Result<()> {
        let part = self.ptr(&self.am);
        anyhow::ensure!(rows * AMAX_PARTS * 8 <= self.am.len(), "argmax_rows: {rows} rows");  // len is in bytes
        launch!(self, "argmax_part", cfg((AMAX_PARTS as u32, rows as u32), 256, 0), x, n as i32, part);
        launch!(self, "argmax_rows", cfg((rows as u32, 1), AMAX_PARTS as u32, 0), part, n as i32, out);
        Ok(())
    }

    fn topk_rows(&self, x: u64, n: usize, rows: usize, k: usize) -> anyhow::Result<Option<Vec<(u32, f32)>>> {
        if k == 0 || k > n || k > TOPK_MAX_K || rows == 0 || rows > TOPK_MAX_ROWS || n > i32::MAX as usize {
            return Ok(None);
        }
        let n_out = rows * k;
        let out = self.ptr(&self.am);
        let part = out + (n_out * 8) as u64;
        launch!(self, "topk_part", cfg((TOPK_PARTS as u32, rows as u32), 256, 0), x, n as i32, k as i32, part);
        launch!(self, "topk_rows", cfg((rows as u32, 1), 256, 0), part, n as i32, k as i32, TOPK_PARTS as i32, out);
        let mut raw = [[0i32; 2]; TOPK_MAX_ROWS * TOPK_MAX_K];
        let dst = unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<u8>(), n_out * 8) };
        self.dtoh(&self.am, 0, dst)?;
        let mut res = Vec::with_capacity(n_out);
        for &[vb, idx] in &raw[..n_out] {
            if idx < 0 || idx as usize >= n { return Ok(None); }
            res.push((idx as u32, f32::from_bits(vb as u32)));
        }
        Ok(Some(res))
    }

    fn l2_norm(&self, x: u64, n: usize, per: usize, stride: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
        launch!(self, "l2_norm", cfg((rows as u32, 1), 128, 0), x, n as i32, per as i32, stride as i32, eps);
        Ok(())
    }

    fn rope_neox(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, step: u64, base: f32) -> anyhow::Result<()> {
        self.rope_pairs(x, stride, heads, per, n_rot, step, base, 0, n_rot / 2)
    }

    fn rope_pairs(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, step: u64, base: f32, lo: usize, hi: usize) -> anyhow::Result<()> {
        launch!(self, "rope_neox", cfg(((heads / per) as u32, 1), (n_rot / 2) as u32, 0), x, stride as i32, per as i32, n_rot as i32, step, base, lo as i32, hi as i32, 0u32, 0u32, 0u32, 0u32, 0u32);
        Ok(())
    }
    fn rope_interleaved(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, pos: u64, base: f32, sections: [usize; 4], inc: [bool; 4]) -> anyhow::Result<()> {
        let [t, y, z, _] = sections.map(|n| n as u32);
        let period = sections.iter().sum::<usize>() as u32;
        let mask = inc.iter().enumerate().fold(0u32, |m, (i, &v)| m | ((v as u32) << i));
        launch!(self, "rope_neox", cfg(((heads / per) as u32, 1), (n_rot / 2) as u32, 0), x, stride as i32, per as i32, n_rot as i32, pos, base, 0i32, (n_rot / 2) as i32, t, y, z, period, mask);
        Ok(())
    }

    fn rms_norm_rope(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32) -> anyhow::Result<()> {
        self.rms_norm_rope_kv(x, x_stride, w, out, n, rows, eps, per, n_rot, step, base, 0, 0, 0)
    }

    fn rms_norm_rope_kv(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize,
                        step: u64, base: f32, v: u64, kc: u64, vc: u64) -> anyhow::Result<()> {
        anyhow::ensure!(n_rot <= n.min(512) && n % 32 == 0, "rms_norm_rope: head of {n}, n_rot {n_rot}");
        let fr = self.rope_fr(base, n_rot)?;
        launch!(self, "rms_norm_rope", cfg((rows as u32, 1), 256, 0), x, x_stride as i32, w, out, n as i32, eps, per as i32, n_rot as i32,
                step, base, v, kc, vc, 0i32, 0u64, 0i32, 0u64, 0u64, 0i32, fr, 0u64, 0u64);
        Ok(())
    }

    fn rms_norm_rope_qk(&self, q: u64, q_stride: usize, qw: u64, qo: u64, qrows: usize, qper: usize, k: u64, kw: u64, ko: u64,
                        krows: usize, kper: usize, n: usize, eps: f32, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64) -> anyhow::Result<()> {
        anyhow::ensure!(n_rot <= n.min(512) && n % 32 == 0, "rms_norm_rope: head of {n}, n_rot {n_rot}");
        let fr = self.rope_fr(base, n_rot)?;
        launch!(self, "rms_norm_rope", cfg(((qrows + krows) as u32, 1), 256, 0), k, n as i32, kw, ko, n as i32, eps, kper as i32, n_rot as i32,
                step, base, v, kc, vc, qrows as i32, q, q_stride as i32, qw, qo, qper as i32, fr, 0u64, 0u64);
        Ok(())
    }

    fn kv_rows(&self) -> bool { true }

    fn rms_norm_rope_qk_rows(&self, q: u64, q_stride: usize, qw: u64, qo: u64, nh: usize, k: u64, kw: u64, ko: u64, nkv: usize,
                             hd: usize, eps: f32, n_rot: usize, step: u64, base: f32, v: u64, kvt: u64, nt: usize) -> anyhow::Result<()> {
        anyhow::ensure!(n_rot <= hd.min(512) && hd % 32 == 0, "rms_norm_rope: head of {hd}, n_rot {n_rot}");
        let fr = self.rope_fr(base, n_rot)?;
        launch!(self, "rms_norm_rope", cfg(((nt * (nh + nkv)) as u32, 1), 256, 0), k, hd as i32, kw, ko, hd as i32, eps, nkv as i32, n_rot as i32,
                step, base, v, 0u64, 0u64, (nt * nh) as i32, q, q_stride as i32, qw, qo, nh as i32, fr, kvt, 0u64);
        Ok(())
    }

    fn attn_rows(&self, q: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, nt: usize,
                 sink: u64, win: usize, kvt: u64, splits: usize) -> anyhow::Result<()> {
        self.attn(q, 0, 0, qg, out, part, step, nh, nkv, hd, scale, 0, nt, 0, 0, 0, sink, win, kvt, splits)
    }

    fn has_rope_pairs(&self) -> bool { true }

    fn rms_norm_rope_pairs(&self, x: u64, w: u64, n: usize, rows: usize, per: usize, eps: f32, pos: usize, base: f32) -> anyhow::Result<()> {
        anyhow::ensure!(n <= 512 && n % 2 == 0, "rms_norm_rope_pairs: head of {n}");
        let fr = if base > 0.0 { self.rope_fr(base, n)? } else { 0 };
        launch!(self, "rms_norm_rope_pairs", cfg((rows as u32, 1), 256, 0), x, w, n as i32, eps, per as i32, pos as i32, fr);
        Ok(())
    }

    fn sigmoid_mul(&self, x: u64, gate: u64, n: usize) -> anyhow::Result<()> {
        launch!(self, "minicpm5_sigmoid_mul", Self::grid(n), x, gate, n as i32);
        Ok(())
    }

    fn add(&self, x: u64, y: u64, n: usize) -> anyhow::Result<()> {
        launch!(self, "add", Self::grid(n), x, y, n as i32);
        Ok(())
    }

    fn swiglu(&self, g: u64, u: u64, n: usize) -> anyhow::Result<()> {
        launch!(self, "swiglu", Self::grid(n), g, u, n as i32);
        Ok(())
    }

    fn gather_mul(&self, w: u64, ids: u64, table: u64, k: usize) -> anyhow::Result<()> {
        launch!(self, "gather_mul", Self::grid(k), w, ids, table, k as i32);
        Ok(())
    }
    fn wsum(&self, y: u64, ye: u64, w: u64, k: usize, n: usize) -> anyhow::Result<()> {
        launch!(self, "wsum", Self::grid(n), y, ye, w, k as i32, n as i32);
        Ok(())
    }
    fn add_scale(&self, x: u64, y: u64, n: usize, s: f32) -> anyhow::Result<()> {
        launch!(self, "add_scale", Self::grid(n), x, y, n as i32, s);
        Ok(())
    }
    fn geglu(&self, g: u64, gs: usize, u: u64, us: usize, n: usize, rows: usize) -> anyhow::Result<()> {
        launch!(self, "geglu", cfg((n.div_ceil(256) as u32, rows as u32), 256, 0), g, u, gs as i32, us as i32, n as i32, rows as i32);
        Ok(())
    }

    fn swiglu_clamp(&self, g: u64, u: u64, n: usize, lim: f32) -> anyhow::Result<()> {
        launch!(self, "swiglu_clamp", Self::grid(n), g, u, n as i32, lim);
        Ok(())
    }

    fn swiglu_q(&self, g: u64, u: u64, n: usize, rows: usize, xq: u64) -> anyhow::Result<u64> {
        launch!(self, "swiglu_q", cfg((n.div_ceil(256) as u32, rows as u32), 32, 0), g, u, n as i32, xq);
        Ok(xq)
    }

    fn swiglu_q2(&self, a: (u64, u64, usize, usize, u64), b: (u64, u64, usize, usize, u64)) -> anyhow::Result<bool> {
        let mut c = cfg((a.2.max(b.2).div_ceil(256) as u32, a.3.max(b.3) as u32), 32, 0);
        c.grid_dim.2 = 2;
        launch!(self, "swiglu_q2", c, a.0, a.1, a.2 as i32, a.3 as i32, a.4, b.0, b.1, b.2 as i32, b.3 as i32, b.4);
        Ok(true)
    }

    fn ssm_gates(&self, beta: u64, g: u64, dt_bias: u64, a: u64, n: usize, nv: usize) -> anyhow::Result<()> {
        launch!(self, "ssm_gates", Self::grid(n), beta, g, dt_bias, a, n as i32, nv as i32);
        Ok(())
    }

    fn conv_silu(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, nn: usize, eps: f32) -> anyhow::Result<()> {
        launch!(self, "conv_silu", cfg((ch.div_ceil(128) as u32, 1), 128, 0), qkv, state, w, y, ch as i32, kw as i32, nn as i32, eps, 0u64);
        Ok(())
    }

    fn deltanet(&self, y: u64, s: u64, beta: u64, g: u64, dt_bias: u64, a: u64, o: u64, nk: usize, nv: usize, interleave: bool,
                dk: usize, dv: usize, scale: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        let rows = 512 / dk.max(1);
        anyhow::ensure!(matches!(dk, 32 | 64 | 128 | 256) && dv % rows == 0, "deltanet: head dims {dk}/{dv} unsupported");
        launch!(self, "deltanet_seq", cfg((nv as u32, dv.div_ceil(8 * rows) as u32), 256, 0),
                y, s, beta, g, o, nk as i32, nv as i32, interleave as i32, dk as i32, dv as i32, scale, t as i32, ych as i32,
                snap, nsnap as i32, dt_bias, a, 0u64);
        Ok(())
    }

    fn conv_seq(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, t: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        launch!(self, "conv_seq", Self::grid(t * ch), qkv, state, w, y, ch as i32, kw as i32, t as i32);
        launch!(self, "conv_state", Self::grid(ch), qkv, state, ch as i32, kw as i32, t as i32, snap, nsnap as i32);
        Ok(())
    }
    fn graph_drop(&self, key: u64) -> anyhow::Result<()> {
        self.graphs.lock().unwrap().remove(&key);
        Ok(())
    }

    fn situ(&self, y: u64, n: usize, rows: usize, scale: u64, beta: f32, lb: f32) -> anyhow::Result<()> {
        launch!(self, "situ", Self::grid(n * rows), y, n as i32, rows as i32, scale, beta, lb);
        Ok(())
    }

    fn situ_q(&self, y: u64, n: usize, rows: usize, s: u64, beta: f32, lb: f32, xq: u64) -> anyhow::Result<()> {
        anyhow::ensure!(n % 32 == 0, "situ_q: n ({n}) must be a multiple of 32");
        launch!(self, "situ_q", cfg((n.div_ceil(256) as u32, rows as u32), 32, 0), y, n as i32, s, beta, lb, xq);
        Ok(())
    }

    fn softcap(&self, x: u64, n: usize, cap: f32) -> anyhow::Result<()> {
        launch!(self, "softcap", Self::grid(n), x, n as i32, cap);
        Ok(())
    }

    // ---- NemoChonk (the HIP kernels in kernels.cu, the same shapes as the Vulkan shaders) ----

    fn moe_f8_ok(&self) -> bool { self.fns.contains_key("moe_f8") }
    fn quant_f8(&self, x: u64, xs: usize, f16: bool, idx: u64, cols: usize, n: usize, q: u64, qs: usize, s: u64) -> anyhow::Result<()> {
        anyhow::ensure!(cols % 4 == 0 && xs % 4 == 0 && qs % 4 == 0 && qs >= 2 * cols && n <= 65535, "quant_f8: {n} rows of {cols}");
        if n == 0 { return Ok(()); }
        launch!(self, "quant_f8", cfg((n as u32, 1), 256, 0), x, q, s, idx, cols as i32, xs as i32, (qs / 4) as i32, f16 as i32);
        Ok(())
    }
    fn moe_f8(&self, tiles: u64, n_tiles: usize, big: bool, rows: usize, cols: usize, x: u64, xs: usize, s: u64, xrow: u64, y: u64, ys: usize, lim: Option<f32>) -> anyhow::Result<()> {
        anyhow::ensure!(cols % 64 == 0 && xs % 16 == 0 && xs >= 2 * cols && rows % 8 == 0 && ys % 8 == 0 && n_tiles <= 65535, "moe_f8: {rows} x {cols}, {n_tiles} tiles");
        if n_tiles == 0 { return Ok(()); }
        let (name, block) = if big { ("moe_f8_256", 512) } else { ("moe_f8", 256) };
        launch!(self, name, cfg((rows.div_ceil(128) as u32, n_tiles as u32), block, 0), tiles, x, s, xrow, y, xs as i32, ys as i32, rows as i32,
                (cols / 64) as i32, lim.is_some() as i32, lim.unwrap_or(0.0));
        Ok(())
    }
    fn moe_f8_cols_ok(&self) -> bool { self.moe_f8_ok() && self.fns.contains_key("moe_f8_col") }
    fn moe_f8_cols(&self, tiles: u64, n_tiles: usize, big: bool, rows: usize, cols: usize, x: u64, xs: usize, s: u64, xrow: u64, y: u64, ys: usize) -> anyhow::Result<()> {
        anyhow::ensure!(cols % 64 == 0 && xs % 16 == 0 && xs >= 2 * cols && rows % 128 == 0 && ys % 8 == 0 && n_tiles <= 65535, "moe_f8_cols: {rows} x {cols}, {n_tiles} tiles");
        if n_tiles == 0 { return Ok(()); }
        let (name, block) = if big { ("moe_f8_256_col", 512) } else { ("moe_f8_col", 256) };
        launch!(self, name, cfg(((rows / 128) as u32, n_tiles as u32), block, 0), tiles, x, s, xrow, y, xs as i32, ys as i32, rows as i32,
                (cols / 64) as i32, 0i32, 0.0f32);
        Ok(())
    }
    fn nemo_down_cols(&self, rows: usize, cols: usize, tab: u64, ids: u64, slots: u64, k: usize, _nt: usize, x: u64, s: u64, y: u64) -> anyhow::Result<()> {
        anyhow::ensure!(rows % 128 == 0 && cols % 256 == 0 && k > 0 && k <= 65535, "nemo_down_cols: {rows} x {cols}, {k} picks");
        let split = down_split(rows, cols, k);
        launch!(self, "nemo_down_col", cfg((rows.div_ceil(8 / split * 4) as u32, k as u32), 256, 0), tab, ids, slots, x, s, y,
                rows as i32, cols as i32, split as i32);
        Ok(())
    }

    fn relu_sqr(&self, x: u64, n: usize, lim: f32) -> anyhow::Result<()> {
        launch!(self, "relu_sqr", Self::grid(n), x, n as i32, lim);
        Ok(())
    }

    fn nemo_read(&self, x: u64, w: u64, norm: u64, o: u64, n: usize, eps: f32) -> anyhow::Result<()> {
        launch!(self, "nemo_read", cfg((1, 1), 256, 0), x, w, norm, o, n as i32, eps);
        Ok(())
    }

    fn nemo_write(&self, x: u64, mix: u64, wr: u64, u: u64, n: usize) -> anyhow::Result<()> {
        launch!(self, "nemo_write", Self::grid(n), x, mix, wr, u, n as i32);
        Ok(())
    }

    fn nemo_read_rows(&self, x: u64, w: u64, norm: u64, o: u64, n: usize, eps: f32, rows: usize) -> anyhow::Result<()> {
        anyhow::ensure!(rows <= 65535, "nemo_read_rows: {rows} tokens in one launch");
        launch!(self, "nemo_read", cfg((1, rows as u32), 256, 0), x, w, norm, o, n as i32, eps);
        Ok(())
    }

    fn nemo_write_rows(&self, x: u64, mix: u64, wr: u64, u: u64, n: usize, rows: usize) -> anyhow::Result<()> {
        anyhow::ensure!(rows <= 65535, "nemo_write_rows: {rows} tokens in one launch");
        launch!(self, "nemo_write", cfg((n.div_ceil(256) as u32, rows as u32), 256, 0), x, mix, wr, u, n as i32);
        Ok(())
    }

    /// The kernels are plain arithmetic and gfx11 compiles them, but only gfx1201 has run them.
    fn nemo_dev_route_ok(&self) -> bool { self.arch.starts_with("gfx12") && self.copies_from_file() }

    fn nemo_moe_route(&self, logits: u64, bias: u64, res: u64, ids: u64, wts: u64, slots: u64, wh: u64, lat: u64, mb: u64, miss: u64,
                      k: usize, n_expert: usize, nl: usize, h_off: usize, seq: u32, rows: usize, scale: f32) -> anyhow::Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        anyhow::ensure!((1..=2).contains(&rows) && n_expert <= 512 && k > 0 && k * rows <= 32, "nemo_moe_route: top {k} of {n_expert} experts, {rows} rows");
        if self.route.seq.swap(seq, Relaxed) != seq {
            // The tables name the slots the last step's copies fill.
            let m = self.route.staged.swap(NO_MARK, Relaxed);
            if m != NO_MARK { self.wait_mark(self.stream, m)?; }
        }
        self.route.on.store(true, Relaxed);
        launch!(self, "nemo_moe_route", cfg((1, 1), 64, 0), logits, bias, res, ids, wts, slots, wh, lat, mb, miss,
                k as i32, n_expert as i32, nl as i32, h_off as i32, seq, rows as i32, scale);
        Ok(())
    }

    /// `_nt`, the tokens the picks belong to: the kernel takes each pick alone, so it does not matter here (nor in `nemo_down_cols`).
    fn nemo_experts_1_f8_dev(&self, rows: usize, cols: usize, tab: u64, ids: u64, slots: u64, k: usize, _nt: usize, x: u64, s: u64, y: u64,
                             side: u32, act: bool, per_slot: bool, lim: f32) -> anyhow::Result<()> {
        anyhow::ensure!(cols % 64 == 0 && rows % 8 == 0 && k > 0 && k <= 65535 && side <= 1, "nemo_experts_1_f8_dev: {rows} x {cols}, {k} picks");
        let split = down_split(rows, cols, k);
        launch!(self, "nemo_moe_f8_dev", cfg((rows.div_ceil(8 / split * 4) as u32, k as u32), 256, 0), tab, ids, slots, x, s, y,
                rows as i32, cols as i32, side as i32, per_slot as i32, act as i32, lim, split as i32);
        Ok(())
    }

    fn nemo_moe_combine(&self, x: u64, ye: u64, wh: u64, slots: u64, mb: u64, abort: u64, k: usize, nl: usize, y_off: usize, seq: u32, rows: usize,
                        rnorm: u64, eps: f32) -> anyhow::Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        anyhow::ensure!(k > 0 && k <= 32 && (1..=2).contains(&rows) && nl <= 1024 && rnorm != 0, "nemo_moe_combine: top {k}, {rows} rows of {nl}");
        let nr = if self.route.skip.load(Relaxed) > 0 { 0 } else {
            let mut c = self.route.combines.lock().unwrap();
            c.push(self.route.ops.load(Relaxed));
            self.route.on.store(true, Relaxed);
            c.len() as u32
        };
        launch!(self, "nemo_moe_combine", cfg((rows as u32, 1), 256, 0), x, ye, wh, slots, mb, abort, self.route.err.0.addr(),
                k as i32, nl as i32, y_off as i32, seq, nr, rnorm, eps, ROUTE_TICKS, ROUTE_LIMIT_TICKS);
        Ok(())
    }

    fn nemo_kv(&self, k: u64, v: u64, ik: u64, nw: u64, nb: u64, kc: u64, vc: u64, ic: u64, pos: usize, hd: usize, id: usize, eps: f32) -> anyhow::Result<()> {
        anyhow::ensure!(id <= 256, "nemo_kv: indexer width {id} is over 256");
        launch!(self, "nemo_kv", cfg((1, 1), 256, 0), k, v, ik, nw, nb, kc, vc, ic, pos as i32, hd as i32, id as i32, eps);
        Ok(())
    }

    fn nemo_kv_rows(&self, k: u64, v: u64, ik: u64, nw: u64, nb: u64, kc: u64, vc: u64, ic: u64, wi: u64, wo: u64, hk: [u64; 3],
                    nt: usize, hd: usize, id: usize, ih: usize, eps: f32, ws: f32) -> anyhow::Result<()> {
        anyhow::ensure!(id <= 256 && ih <= 256, "nemo_kv_rows: indexer width {id} with {ih} heads is over 256");
        if nt == 0 { return Ok(()); }
        launch!(self, "nemo_kv_rows", cfg((nt as u32, 1), 256, 0), k, v, ik, nw, nb, kc, vc, ic, wi, wo, hk[0], hk[1], hk[2],
                hd as i32, id as i32, ih as i32, eps, ws);
        Ok(())
    }

    fn nemo_attn(&self, q: u64, kc: u64, vc: u64, o: u64, n: usize, hd: usize, nh: usize, scale: f32) -> anyhow::Result<()> {
        anyhow::ensure!(n <= 2048 && hd <= 256, "nemo_attn: {n} keys of {hd} are over the kernel's limits");
        launch!(self, "nemo_attn", cfg((nh as u32, 1), 256, 0), q, kc, vc, o, n as i32, hd as i32, scale);
        Ok(())
    }

    fn nemo_attn_chunk(&self, q: u64, kc: u64, vc: u64, o: u64, p0: usize, nt: usize, nh: usize, hd: usize, scale: f32) -> anyhow::Result<()> {
        anyhow::ensure!(p0 + nt <= 2048 && hd <= 256, "nemo_attn_chunk: {} keys of {hd} are over the kernel's limits", p0 + nt);
        launch!(self, "nemo_attn_chunk", cfg((nh as u32, nt as u32), 256, 0), q, kc, vc, o, p0 as i32, nh as i32, hd as i32, scale);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn nemo_gdp(&self, mixed: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64,
                h: usize, dk: usize, dv: usize, r: usize, scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<()> {
        anyhow::ensure!(dk <= 128 && dv <= 64 && r <= 3, "nemo_gdp: shape {dk} x {dv} x {r} is over the kernel's limits");
        launch!(self, "nemo_gdp", cfg((h as u32, 1), 64, 0), mixed, al, be, gt, dtb, a, norm, s, o,
                h as i32, dk as i32, dv as i32, r as i32, scale, eps, dmin.unwrap_or(0.0), dmin.is_some() as i32);
        Ok(())
    }

    fn nemo_conv_chunk(&self, qkv: u64, st: u64, w: u64, y: u64, ch: usize, nt: usize, nn: usize) -> anyhow::Result<()> {
        launch!(self, "nemo_conv_chunk", cfg((ch.div_ceil(128) as u32, nt as u32), 128, 0), qkv, st, w, y, ch as i32, nt as i32, nn as i32, 0i32);
        Ok(())
    }

    fn nemo_conv_state(&self, qkv: u64, st: u64, ch: usize, nt: usize) -> anyhow::Result<()> {
        launch!(self, "nemo_conv_chunk", cfg((ch.div_ceil(128) as u32, 1), 128, 0), qkv, st, 0u64, 0u64, ch as i32, nt as i32, 0i32, 1i32);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn nemo_gdp_scan(&self, mixed: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64,
                     h: usize, dk: usize, dv: usize, r: usize, nt: usize, ch: usize, scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<()> {
        anyhow::ensure!(dk == 128 && dv <= 64 && dv % 4 == 0 && r == 3, "nemo_gdp_scan: shape {dk} x {dv} x {r} is not the kernel's (128 x 4k x 3)");
        launch!(self, "nemo_gdp_scan", cfg(((h * dv / 4) as u32, 1), 32, 0), mixed, al, be, gt, dtb, a, s, o,
                h as i32, dv as i32, nt as i32, ch as i32, scale, dmin.unwrap_or(0.0), dmin.is_some() as i32);
        launch!(self, "nemo_gdp_norm", cfg((h as u32, nt as u32), 64, 0), o, norm, h as i32, dv as i32, eps);
        Ok(())
    }

    /// `nemo_gdp_scan`: HIP has no kernel that computes the records ahead, so `rec` stays unused, and none that keeps the
    /// state after the first token (`mid`).
    #[allow(clippy::too_many_arguments)]
    fn nemo_gdp_ring(&self, mixed: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64, _rec: u64, mid: u64,
                     h: usize, dk: usize, dv: usize, r: usize, nt: usize, ch: usize, scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<()> {
        if mid == 0 || nt < 2 { return self.nemo_gdp_scan(mixed, al, be, gt, dtb, a, norm, s, o, h, dk, dv, r, nt, ch, scale, eps, dmin); }
        // The first token by itself, its state copied to `mid`, then the others.
        let (len, at) = (4 * h * dv * dk, |a: u64, n: usize| a + 4 * n as u64);
        self.nemo_gdp_scan(mixed, al, be, gt, dtb, a, norm, s, o, h, dk, dv, r, 1, ch, scale, eps, dmin)?;
        self.dtod(&Buf::new(s, len, ()), 0, &Buf::new(mid, len, ()), 0, len)?;
        self.nemo_gdp_scan(at(mixed, ch), at(al, h), at(be, r * h), at(gt, h * dv), dtb, a, norm, s, at(o, h * dv), h, dk, dv, r, nt - 1, ch, scale, eps, dmin)
    }

    fn hadamard(&self, x: u64, u: u64, s: u64, perm: u64, out: u64, n: usize, block: usize, rows: usize) -> anyhow::Result<()> {
        anyhow::ensure!((2..=4096).contains(&block), "prism.hadamard.block_size {block}: 2 to 4096 on the GPU");
        launch!(self, "hadamard", cfg(((rows * n / block) as u32, 1), block.min(1024) as u32, 0), x, u, s, perm, out, n as i32, block as i32, 1.0 / (block as f32).sqrt());
        Ok(())
    }

    // ---- Inkling 2 (the same kernels and launch shapes as src/cuda) ----

    fn ink_mix_n(&self, blocks: u64, nb: usize, cur: u64, q: u64, nq: usize, out: u64, n: usize, nt: usize) -> anyhow::Result<()> {
        launch!(self, "ink_mix", cfg((nq as u32, nt as u32), 256, 0), blocks, nb as i32, cur, q, out, n as i32, nt as i32);
        Ok(())
    }

    fn ink_ctrl_n(&self, down: u64, gain: u64, forget: u64, cur: u64, nins: usize, msg: u64, gate: u64, out: u64, n: usize, rank: usize, count: usize, nt: usize) -> anyhow::Result<()> {
        // As CUDA: a prompt chunk uses the tiled pair (a weight row is read once per 64 tokens), a decoded token
        // the per-token pair. Both pairs read and write the same gate layout.
        if nt >= 64 && rank <= 64 && n % 64 == 0 && self.flags.ctrl_tile {
            let g1 = cfg((count as u32, nt.div_ceil(64) as u32), 256, 0);
            let g2 = LaunchConfig { grid_dim: (count as u32, n.div_ceil(64) as u32, nt.div_ceil(64) as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            launch!(self, "ink_ctrl_gate_b", g1, down, cur, nins as i32, msg, gate, n as i32, rank as i32, nt as i32);
            launch!(self, "ink_ctrl_out_b", g2, gain, forget, gate, cur, nins as i32, msg, out, n as i32, rank as i32, nt as i32);
            return Ok(());
        }
        let g1 = LaunchConfig { grid_dim: (rank as u32, count as u32, nt as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let g2 = LaunchConfig { grid_dim: (n.div_ceil(256) as u32, count as u32, nt as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        launch!(self, "ink_ctrl_gate", g1, down, cur, nins as i32, msg, gate, n as i32, rank as i32, nt as i32);
        launch!(self, "ink_ctrl_out", g2, gain, forget, gate, cur, nins as i32, msg, out, n as i32, rank as i32, nt as i32);
        Ok(())
    }

    fn ink_conv(&self, cur: u64, w: u64, taps: u64, hist: u64, out: u64, n: usize, n_conv: usize, per: usize) -> anyhow::Result<()> {
        launch!(self, "ink_conv", Self::grid(n), cur, w, taps, hist, out, n as i32, n_conv as i32, per as i32);
        Ok(())
    }

    fn ink_conv_batch(&self, cur: u64, w: u64, taps: u64, hist: u64, out: u64, n: usize, n_conv: usize, per: usize, nt: usize) -> anyhow::Result<()> {
        anyhow::ensure!(cur != out, "ink_conv_batch: out must not alias cur");
        anyhow::ensure!(n_conv <= 8, "ink_conv_batch: n_conv={n_conv} > 8");
        launch!(self, "ink_conv_batch", cfg((n.div_ceil(256) as u32, nt as u32), 256, 0), cur, w, taps, hist, out, n as i32, n_conv as i32, per as i32, nt as i32, 0i32);
        launch!(self, "ink_conv_batch", Self::grid(n), cur, w, taps, hist, out, n as i32, n_conv as i32, per as i32, nt as i32, 1i32);
        Ok(())
    }

    fn ink_clip_n(&self, x: u64, scale: u64, w: usize, rows: usize, nt: usize, thr: f32, eps: f32, mul: f32,
                  dst: u64, dst_at0: usize, dst_ring: usize, pos0: usize, log_alpha: f32, log_floor: f32) -> anyhow::Result<()> {
        anyhow::ensure!(w <= 128, "ink_clip_n: w={w} > 128");
        anyhow::ensure!(crate::cuda::kv_mode() == 0 || dst == 0 || w % 32 == 0, "ink_clip_n: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        launch!(self, "ink_clip", cfg((rows as u32, nt as u32), 128, 0),
            x, scale, w as i32, thr, eps, mul, dst, dst_at0 as i32, ring as i32, pos0 as i32, log_alpha, fl, 0u64);
        Ok(())
    }

    fn ink_clip_pos(&self, x: u64, scale: u64, w: usize, rows: usize, nt: usize, thr: f32, eps: f32, mul: f32,
                    dst: u64, dst_ring: usize, pos_ptr: u64, log_alpha: f32, log_floor: f32) -> anyhow::Result<()> {
        anyhow::ensure!(w <= 128, "ink_clip_pos: w={w} > 128");
        anyhow::ensure!(crate::cuda::kv_mode() == 0 || dst == 0 || w % 32 == 0, "ink_clip_pos: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        launch!(self, "ink_clip", cfg((rows as u32, nt as u32), 128, 0),
            x, scale, w as i32, thr, eps, mul, dst, 0i32, ring as i32, 0i32, log_alpha, fl, pos_ptr);
        Ok(())
    }

    fn ink_clip_paged(&self, x: u64, scale: u64, w: usize, rows: usize, nt: usize, thr: f32, eps: f32, mul: f32,
                      dst: u64, page_table: u64, pos0: usize, log_alpha: f32, log_floor: f32, which: u32, page_size: usize) -> anyhow::Result<()> {
        anyhow::ensure!(w <= 128, "ink_clip_paged: w={w} > 128");
        // The paged store supports the non-turbo KV modes (f16/q8/q4/q2); the shader has no turbo rotation yet. Check
        // both K + V modes: `crate::cuda::kv_mode()` is the symmetric view (10 for a mixed K/V pair), so it would miss
        // a turbo V (or a mixed pair) where the per-side modes catch it, as the Vulkan wrapper does.
        anyhow::ensure!(self.kv_k_mode < 4 && self.kv_v_mode < 4, "ink_clip_paged: turbo KV (mode >= 4) is not supported yet");
        anyhow::ensure!(!(self.kv_k_mode > 0 || self.kv_v_mode > 0) || dst == 0 || w % 32 == 0, "ink_clip_paged: quantized KV requires w % 32 == 0 (got {w})");
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        // The paged store supports the non-turbo KV modes (f16/q8/q4/q2); the shader has no turbo rotation yet.
        launch!(self, "ink_clip_paged", cfg((rows as u32, nt as u32), 128, 0),
            x, scale, w as i32, thr, eps, mul, dst, page_table, pos0 as i32, log_alpha, fl, which as i32, 0u64, page_size as i32);
        Ok(())
    }

    fn ink_attn(&self, q: u64, r: u64, sink: u64, gate: u64, k: u64, v: u64, bias: u64, sc: u64, out: u64, rows: usize, at: usize, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize) -> anyhow::Result<()> {
        let (kn, ck) = self.ink_attn_kernel(hd, nr, nh, nkv);
        let chunks = rows.div_ceil(ck) as u32;
        let g3 = (kn == "ink_attn_128" || kn == "ink_attn_128_g3") && nh == 3 * nkv && self.flags.attn_g3;
        if g3 {
            launch!(self, "ink_attn_128_g3", cfg((nkv as u32, chunks), 128, 0), q, r, sink, k, v, bias, sc, rows as i32, at as i32, 1i32, nkv as i32, hd as i32, nr as i32, ext as i32, 0u64);
        } else {
            launch!(self, kn, cfg((nh as u32, chunks), 128, 0), q, r, sink, k, v, bias, sc, rows as i32, at as i32, 1i32, nkv as i32, hd as i32, nr as i32, ext as i32, 0u64);
        }
        let mn = self.ink_attn_merge_kernel();
        launch!(self, mn, cfg((nh as u32, 1), 128, 0), sc, gate, out, chunks as i32, hd as i32);
        Ok(())
    }

    fn ink_attn_pos(&self, q: u64, r: u64, sink: u64, gate: u64, k: u64, v: u64, bias: u64, sc: u64, out: u64, max_rows: usize, ring: usize, pos_ptr: u64, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize) -> anyhow::Result<()> {
        let (kn, ck) = self.ink_attn_kernel(hd, nr, nh, nkv);
        let chunks = max_rows.div_ceil(ck) as u32;
        let g3 = (kn == "ink_attn_128" || kn == "ink_attn_128_g3") && nh == 3 * nkv && self.flags.attn_g3;
        if g3 {
            launch!(self, "ink_attn_128_g3", cfg((nkv as u32, chunks), 128, 0), q, r, sink, k, v, bias, sc, 0i32, 0i32, ring.max(1) as i32, nkv as i32, hd as i32, nr as i32, ext as i32, pos_ptr);
        } else {
            launch!(self, kn, cfg((nh as u32, chunks), 128, 0), q, r, sink, k, v, bias, sc, 0i32, 0i32, ring.max(1) as i32, nkv as i32, hd as i32, nr as i32, ext as i32, pos_ptr);
        }
        let mn = self.ink_attn_merge_kernel();
        launch!(self, mn, cfg((nh as u32, 1), 128, 0), sc, gate, out, chunks as i32, hd as i32);
        Ok(())
    }

    fn ink_attn_paged(&self, q: u64, r: u64, sink: u64, gate: u64, pool_k: u64, pool_v: u64, ring_k: u64, ring_v: u64,
                      page_table: u64, bias: u64, sc: u64, out: u64, rows: usize, pos: usize, nh: usize, nkv: usize,
                      hd: usize, nr: usize, ext: usize, page_size: usize, k_row: usize, v_row: usize) -> anyhow::Result<()> {
        let chunks = rows.div_ceil(64) as u32;
        launch!(self, "ink_attn_paged", cfg((nh as u32, chunks), 128, 0),
            q, r, sink, pool_k, pool_v, ring_k, ring_v, page_table, bias, sc,
            rows as i32, pos as i32, nkv as i32, hd as i32, nr as i32, ext as i32,
            page_size as i32, k_row as i32, v_row as i32);
        launch!(self, "ink_attn_merge", cfg((nh as u32, 1), 128, 0), sc, gate, out, chunks as i32, hd as i32);
        Ok(())
    }

    fn ink_attn_prefill(&self, q: u64, r: u64, sink: u64, gate: u64, kc: u64, vc: u64, kc_new: u64, vc_new: u64, bias: u64, out: u64,
                        pos: usize, nt: usize, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize, ring: usize, win: usize) -> anyhow::Result<()> {
        // The key-parallel kernels are the same choice as CUDA's; they need the f16 cache (kp16/kp are compiled
        // for KV_MODE 0 only). `win` rides in the kernel's `ring` argument as on CUDA's old path.
        // The WMMA flash kernel takes the same shapes on cards with matrix cores; `attn_kp4` is an explicit kp A/B
        // and keeps kp16/kp. The kernel reads the bias row tile of at most 32, and handles f16 and q8 cache rows
        // on either side (K_MODE/V_MODE 0/1).
        if hd == 128 && self.kv_k_mode <= 1 && self.kv_v_mode <= 1 && self.flags.fast && !self.flags.attn_kp4 && !self.flags.attn_old
            && self.flags.attn_wm && nr <= 32 && nkv > 0 && nh % nkv == 0 && wmma_on(&self.arch) {
            launch!(self, "ink_attn_prefill_128_wm", cfg((nt.div_ceil(64) as u32, nh as u32), 128, crate::cuda::INK_WM_SMEM as u32),
                q, r, sink, gate, kc, vc, kc_new, vc_new, bias, out,
                pos as i32, nt as i32, nh as i32, nkv as i32, nr as i32, ext as i32, ring.max(1) as i32, win as i32);
            return Ok(());
        }
        if hd == 128 && self.kv_mode == 0 && (self.flags.fast || self.flags.attn_kp4) && !self.flags.attn_old {
            let (kn, qb) = if self.flags.attn_kp4 { ("ink_attn_prefill_128_kp", 4) } else { ("ink_attn_prefill_128_kp16", 16) };
            launch!(self, kn, cfg((nt.div_ceil(qb) as u32, nh as u32), 128, 0),
                q, r, sink, gate, kc, vc, kc_new, vc_new, bias, out,
                pos as i32, nt as i32, nh as i32, nkv as i32, nr as i32, ext as i32, ring.max(1) as i32, win as i32);
            return Ok(());
        }
        if hd == 128 && self.flags.attn_old {
            launch!(self, "ink_attn_prefill_128_old", cfg((nt.div_ceil(4) as u32, nh as u32), 128, 0),
                q, r, sink, gate, kc, vc, kc_new, vc_new, bias, out,
                pos as i32, nt as i32, nh as i32, nkv as i32, nr as i32, ext as i32, ring.max(1) as i32, win as i32);
            return Ok(());
        }
        let kn = match hd {
            32 => "ink_attn_prefill_32",
            64 => "ink_attn_prefill_64",
            128 => "ink_attn_prefill_128",
            _ => bail!("ink_attn_prefill: unsupported hd={hd}"),
        };
        launch!(self, kn, cfg((nt.div_ceil(4) as u32, nh as u32), 128, 0),
            q, r, sink, gate, kc, vc, kc_new, vc_new, bias, out,
            pos as i32, nt as i32, nh as i32, nkv as i32, nr as i32, ext as i32, ring.max(1) as i32, win as i32);
        Ok(())
    }

    /// Paged causal prefill attention over the paged KV pool: `ink_attn_prefill`'s online softmax, rel-pos bias and
    /// gate-sigmoid output, with each key's K/V row resolved through `page_table` instead of a contiguous cache. The
    /// host keeps the SWA layers on the contiguous caches, so there is no `kc_new`/`vc_new` staging and no window;
    /// the turbo modes are not in the paged kernel (as in `ink_attn_paged`).
    fn ink_attn_prefill_paged(&self, q: u64, r: u64, sink: u64, gate: u64, pool_k: u64, pool_v: u64, ring_k: u64,
                              ring_v: u64, page_table: u64, bias: u64, out: u64, pos: usize, nt: usize, nh: usize,
                              nkv: usize, hd: usize, nr: usize, ext: usize, page_size: usize) -> anyhow::Result<()> {
        anyhow::ensure!(hd > 0 && hd <= 128 && hd % 32 == 0, "ink_attn_prefill_paged: unsupported hd={hd}");
        anyhow::ensure!(self.kv_k_mode < 4 && self.kv_v_mode < 4, "ink_attn_prefill_paged: the turbo KV modes are not implemented");
        let kn = match hd {
            32 => "ink_attn_prefill_paged_32",
            64 => "ink_attn_prefill_paged_64",
            _ => "ink_attn_prefill_paged_128",
        };
        launch!(self, kn, cfg((nt.div_ceil(4) as u32, nh as u32), 128, 0),
            q, r, sink, gate, pool_k, pool_v, ring_k, ring_v, page_table, bias, out,
            pos as i32, nt as i32, nh as i32, nkv as i32, nr as i32, ext as i32, page_size as i32);
        Ok(())
    }

    fn ink_ffn_sum_n(&self, acc: u64, d: u64, wts: u64, ne: usize, n: usize, nt: usize, cpu: u64) -> anyhow::Result<()> {
        launch!(self, "ink_ffn_sum", cfg((n.div_ceil(256) as u32, nt as u32), 256, 0), acc, d, wts, ne as i32, n as i32, cpu);
        Ok(())
    }

    fn ink_pool(&self) -> bool { true }
    fn ink_slots(&self, ids: u64, wts: u64, table: u64, slots: u64, wh: u64, h: u64, mb: u64, nh: usize, h_off: usize, step: u64, k: usize) -> anyhow::Result<()> {
        anyhow::ensure!(k <= 32, "ink_slots: k={k}");
        launch!(self, "ink_slots", cfg((1, 1), 256, 0), ids, wts, table, slots, wh, h, mb, nh as i32, h_off as i32, step, k as i32);
        Ok(())
    }
    fn ink_ffn_sum_mb(&self, acc: u64, d: u64, wh: u64, k: usize, n: usize, mb: u64, y_off: usize, step: u64, slots: u64) -> anyhow::Result<()> {
        launch!(self, "ink_ffn_sum_mb", cfg((n.div_ceil(256) as u32, 1), 256, 0), acc, d, wh, k as i32, n as i32, mb, y_off as i32, step, slots);
        Ok(())
    }
    fn ink_route(&self, logits: u64, bias: u64, ids: u64, wts: u64, gu_sc: u64, dn_sc: u64, gsc_out: u64, n_expert: usize, k: usize, exp_scale: f32, rows: usize) -> anyhow::Result<()> {
        anyhow::ensure!(n_expert <= 512 && k <= 32, "ink_route: n_expert={n_expert} k={k}");
        launch!(self, "ink_route", cfg((rows as u32, 1), 32, 0), logits, bias, ids, wts, gu_sc, dn_sc, gsc_out, n_expert as i32, k as i32, exp_scale);
        Ok(())
    }

    fn dflash2_conv(&self, x: u64, dyn_w: u64, base: u64, out: u64, h: usize, gs: usize, k: usize, t: usize, part: usize) -> anyhow::Result<()> {
        launch!(self, "dflash2_conv", cfg((h.div_ceil(256) as u32, t as u32), 256, 0), x, dyn_w, base, out, h as i32, gs as i32, k as i32, t as i32, part as i32);
        Ok(())
    }

    fn attn_prefill_m(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize,
                      scale: f32, qm: u64, mw: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        if !matches!(hd, 64 | 128 | 256) { bail!("attention prefill: head_dim {hd} unsupported (64, 128 or 256)"); }
        let smem = attn_prefill_smem_hip(hd) as u32;
        // The V-turbo inverse-rotation tile is static shared memory in the compiled kernel (`__shared__ float
        // tro[2][4][128]` in attn_prefill_t): the runtime adds it on top of the dynamic request, so it counts
        // against the workgroup limit but must not be part of the launch size (a 64 KiB card then rejects the
        // dispatch as HSA_STATUS_ERROR_INVALID_ALLOCATION).
        let stat = if turbo(self.kv_v_mode) { 2 * 4 * 128 * 4 } else { 0 };
        anyhow::ensure!(smem as usize + stat <= self.max_smem, "attn_prefill_{hd}: {smem} B dynamic + {stat} B static shared memory, {} allowed", self.max_smem);
        launch!(self, &format!("attn_prefill_{hd}"), cfg((t.div_ceil(64) as u32, nh as u32), 128, smem),
                q, kc, vc, qg, out, step, t as i32, nh as i32, nkv as i32, scale, qm, mw as i32, sink, win as i32, 0i32);  // no tile skip on HIP
        Ok(())
    }

    /// `attn_prefill_m` over the paged KV pool: `pool_k`/`pool_v` the layer's pool bases, each key position
    /// resolving through `page_table` (the kernels' PAGED instantiation of `attn_prefill_t`). The shared-memory
    /// math, the QSA mask, sink and window are `attn_prefill_m`'s; llama numerics are not paged (the host gate
    /// rejects them), and the tiled non-coop kernel is Vulkan's (not offered here).
    fn attn_prefill_m_paged(&self, q: u64, pool_k: u64, pool_v: u64, ring_k: u64, ring_v: u64, page_table: u64,
                            qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize,
                            scale: f32, page_size: usize, qm: u64, mw: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        if !matches!(hd, 64 | 128 | 256) { anyhow::bail!("attention prefill: head_dim {hd} unsupported (64, 128 or 256)"); }
        anyhow::ensure!(self.kv_k_mode < 4 && self.kv_v_mode < 4, "paged prefill attention: turbo KV (mode >= 4) is not supported yet");
        anyhow::ensure!(!crate::cuda::llama_numerics(), "paged prefill attention: --llama-numerics is not supported");
        let bk = if hd == 256 { 16 } else { FA_BK };
        let smem = (attn_prefill_smem_bk(hd, bk) + 4 * crate::cuda::FA_BQ * (bk + 8)) as u32;
        let stat = if self.kv_v_mode >= 4 { 2 * 4 * 128 * 4 } else { 0 };
        anyhow::ensure!(smem as usize + stat <= self.max_smem, "attn_prefill_paged_{hd}: {smem} B dynamic + {stat} B static shared memory, {} allowed", self.max_smem);
        launch!(self, &format!("attn_prefill_paged_{hd}"), cfg((t.div_ceil(64) as u32, nh as u32), 128, smem),
                q, pool_k, pool_v, qg, out, step, t as i32, nh as i32, nkv as i32, scale, qm, mw as i32, sink, win as i32,
                0i32, ring_k, ring_v, page_table, page_size as i32);  // no tile skip on HIP
        Ok(())
    }


    #[allow(clippy::too_many_arguments)]
    fn attn_prefill_m_at(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize,
                         scale: f32, qm: u64, mw: usize, sink: u64, win: usize, pos: usize) -> anyhow::Result<()> {
        if self.blas.is_some() && !ATT_FALLBACK.load(std::sync::atomic::Ordering::Relaxed)
            && !turbo(self.kv_k_mode) && !turbo(self.kv_v_mode)
            && sink == 0 && win == 0 && hd % 8 == 0 && nh % nkv == 0 && t >= 8 && pos + t <= ATT_DENSE_MAX {
            match self.attn_prefill_blas(q, kc, vc, qg, out, t, pos, nh, nkv, hd, scale, qm, mw) {
                Ok(()) => return Ok(()),
                Err(e) if !ATT_FALLBACK.swap(true, std::sync::atomic::Ordering::Relaxed) => {
                    crate::say!("hipblas attention: {e:#}; the flash kernel takes over");
                }
                Err(_) => {}
            }
        }
        self.attn_prefill_m(q, kc, vc, qg, out, step, t, nh, nkv, hd, scale, qm, mw, sink, win)
    }
    fn attn_prefill_gather(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize,
                           hd: usize, scale: f32, sel: u64, sst: usize) -> anyhow::Result<()> {
        self.attn_prefill_gather_with(self.gather_wmma, q, kc, vc, qg, out, step, t, nh, nkv, hd, scale, sel, sst)
    }
    /// Not on a turbo K/V cache: the gather does not rotate Q (`attn_prefill_gather_reads_kv`).
    fn has_qsa_gather(&self) -> bool { crate::cuda::attn_prefill_gather_reads_kv(self.kv_k_mode, self.kv_v_mode) }

    fn qsa_pool(&self, ik: u64, ring: u64, pool: u64, w: u64, step: u64, t: usize, n_rot: usize, base: f32, eps: f32, off: usize) -> anyhow::Result<()> {
        launch!(self, "qsa_pool", cfg(((t / 4 + 1) as u32, 1), 128, 0), ik, ring, pool, w, step, t as i32, n_rot as i32, base, eps, off as i32);
        Ok(())
    }

    fn qsa_par_min(&self) -> usize { *QSA_PAR }

    fn qsa_select(&self, q: u64, pool: u64, score: u64, sel: u64, mask: u64, step: u64, r0: usize, rows: usize, nbs: usize, top: usize, sst: usize, mw: usize, win: usize, par: bool) -> anyhow::Result<()> {
        // A decode or verify step (one CTA row): about 2 blocks per CU, as `rpw_dense` sizes a GEMV. The kernel's warps
        // stride by the grid width, so the scores are the same; 64 blocks leave a third of a 96-CU card idle
        // (gfx1100, 57K pooled keys: 90 us at 64 blocks, 51 at 192). More rows keep 64.
        let gx = if rows <= 8 { 2 * self.n_cu() as u32 } else { 64 };
        // A prefill chunk scores with `qsa_score_s`, as on CUDA: one scatter sum for 8 rows' heads instead of a warp sum
        // each. The scores are `qsa_score`'s to the bit (both call `qsa_dot4`, and `-ffp-contract=on` compiles it the
        // same way in both). 8 rows a block, where CUDA takes 16: gfx1100, prefill at 229K positions, 2032 tok/s with
        // `qsa_score`, 2410 at 8 rows, 2349 at 16, 2328 at 24, 2236 at 32. At 32K 2955, 3036 at 8 and 3025 at 16.
        const R: usize = 8;
        if rows >= 16 {
            launch!(self, "qsa_score_s", cfg((64, rows.div_ceil(R) as u32), 256, (R * 4 * 128 * 4) as u32), q, pool, score, step, r0 as i32, rows as i32, nbs as i32, top as i32, R as i32);
        } else {
            launch!(self, "qsa_score", cfg((gx, rows.div_ceil(8) as u32), 256, 0), q, pool, score, step, r0 as i32, rows as i32, nbs as i32, top as i32);
        }
        if par && mw == 0 && rows <= QSEL_ROWS {
            // One 1024-thread block fills a workgroup processor (2 CUs), and a launch with more blocks than the card
            // has of those gets much slower: gfx1100 (48), 57K pooled keys, score and select in a graph replay, 1 row
            // 50 us at 48 slices and 93 at 96, 3 rows 99 us at 16 slices and 145 at 32. Fewer slices cost little
            // (1 row at 8: 53 us), because the chain is 5 launches of 2.7 us before any work.
            let gx = (self.n_cu() / 2 / rows).clamp(1, QSEL_G);
            let (c, scr) = (cfg((gx as u32, rows as u32), 1024, 0), self.qsel.addr());
            for d in 0..3 {
                launch!(self, "qsa_sel_hist", c, score, scr, step, r0 as i32, nbs as i32, top as i32, win as i32, d as i32);
            }
            launch!(self, "qsa_sel_count", c, score, scr, step, r0 as i32, nbs as i32, top as i32, win as i32);
            launch!(self, "qsa_sel_write", c, score, sel, scr, step, r0 as i32, nbs as i32, top as i32, sst as i32, win as i32);
            return Ok(());
        }
        launch!(self, "qsa_select", cfg((rows as u32, 1), 1024, 0), score, sel, mask, step, r0 as i32, nbs as i32, top as i32, sst as i32, mw as i32, win as i32);
        Ok(())
    }

    fn moe_combine_seq(&self, x: u64, ye: u64, wts: u64, inv: u64, k: usize, sh: u64, sg: u64, n: usize, t: usize) -> anyhow::Result<()> {
        launch!(self, "moe_combine_seq", Self::grid(n * t), x, ye, wts, inv, k as i32, sh, sg, n as i32, t as i32);
        Ok(())
    }

    /// Attention over per-query key lists (`attn_sel_hip` of kernels.cu: `attn_sel` for a 64 KB shared memory): NemoChonk's one K/V head over f16 rows.
    fn attn_sel(&self, q: u64, kc: u64, vc: u64, idx: u64, cnt: u64, out: u64, nt: usize, nh: usize, nkv: usize, hd: usize, ns: usize, scale: f32) -> anyhow::Result<()> {
        let per = nh / nkv.max(1);
        anyhow::ensure!(hd % 32 == 0 && hd <= 256 && nkv > 0 && nh % nkv == 0 && per <= 32, "attn_sel: unsupported shape nh={nh} nkv={nkv} hd={hd}");
        if nt == 0 { return Ok(()); }
        // NemoChonk's shape on the matrix cores: Q and P rounded to f16, the sums f32.
        if self.wmma && nkv == 1 && nh == 16 && hd == 256 && self.kv_v_mode < 4 {
            launch!(self, "attn_sel_wmma", cfg((nt as u32, 1), 256, 0), q, kc, vc, idx, cnt, out, ns as i32, scale);
            return Ok(());
        }
        launch!(self, "attn_sel_hip", cfg((nt as u32, nkv as u32), (per * 32) as u32, ((32 * (hd + 1) + per * 32 + 32) * 4) as u32),
            q, kc, vc, idx, cnt, out, nh as i32, nkv as i32, hd as i32, ns as i32, scale);
        Ok(())
    }

    fn nemo_indexed_decode(&self, _nh: usize, _hd: usize) -> bool { true }

    /// NemoChonk's shape on the matrix cores (`attn_sel_split_wmma`, its chunks as blocks), then `attn_merge` over the
    /// chunks: its `step` (read, then moot with `ns1` = `ns`) points at the key lists.
    fn attn_sel_split(&self, q: u64, kc: u64, vc: u64, idx: u64, cnt: u64, out: u64, part: u64, nt: usize, nh: usize, nkv: usize, hd: usize, ns: usize, scale: f32, chunk: usize) -> anyhow::Result<()> {
        let nc = ns.div_ceil(chunk.max(1));
        anyhow::ensure!(self.wmma && nkv == 1 && nh == 16 && hd == 256 && chunk > 0 && chunk % 32 == 0 && (1..=256).contains(&nc) && self.kv_v_mode < 4,
            "attn_sel_split: unsupported shape nh={nh} nkv={nkv} hd={hd} chunk={chunk}");
        if nt == 0 { return Ok(()); }
        launch!(self, "attn_sel_split_wmma", cfg((nt as u32, nc as u32), 256, 0), q, kc, vc, idx, cnt, part, ns as i32, scale, chunk as i32);
        launch!(self, "attn_merge", LaunchConfig { grid_dim: (nh as u32, 1, nt as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                part, 0u64, out, hd as i32, nc as i32, idx, nc as i32, i32::MIN, 0u64, 0u64);
        Ok(())
    }

    /// NemoChonk's key selection: `nemo_score_dec` for a few queries (decode), else `idx_score` (without `scale`, a
    /// positive factor that keeps the order), then `idx_select` of kernels.cu, one block of 1024 threads a query, which
    /// turns the scores in `scratch` into sortable keys as CUDA's `nemo_scores` writes them.
    fn nemo_select(&self, q: u64, w: u64, k: u64, scratch: u64, ids: u64, nt: usize, nk: usize, scale: f32) -> anyhow::Result<()> {
        anyhow::ensure!((1..=65535).contains(&nt) && nt <= nk && nk <= i32::MAX as usize && nt * nk < 1 << 32 && scale > 0.0, "nemo_select: {nt} queries over {nk} keys, scale {scale}");
        // A few queries: `idx_score`'s tile of 64 would compute 60 or more rows for nothing.
        if nt <= 4 {
            launch!(self, "nemo_score_dec", cfg((nk.div_ceil(128) as u32, nt as u32), 256, 0), q, w, k, scratch, nk as i32);
        } else {
            self.idx_score(q, w, k, scratch, nt, nk, 4, 128)?;
        }
        launch!(self, "idx_select", cfg((nt as u32, 1), 1024, 0), scratch, ids, (nk - nt) as u32, nk as u32, 2048u32);
        Ok(())
    }

    /// Lightning-indexer scores: a few queries take `idx_score_dec`, a prompt `idx_score`, as on CUDA.
    /// `STRATA_IDX_WMMA=1` runs a prompt's scores on the matrix cores (`idx_score_wmma`, f16 products), which changes
    /// which keys a query selects where scores are close (docs/HIP.md).
    fn idx_score(&self, q: u64, w: u64, k: u64, out: u64, nt: usize, nk: usize, nh: usize, hd: usize) -> anyhow::Result<()> {
        anyhow::ensure!(hd == 128, "idx_score: head dim {hd} not supported");
        // A few queries (decode): the 64-query tile would compute 60 or more rows for nothing.
        if nt <= 4 && nh % 8 == 0 && nh <= 64 {
            launch!(self, "idx_score_dec", cfg((nk.div_ceil(32) as u32, nt as u32), 256, 0), q, w, k, out, nk as i32, nh as i32);
        } else {
            // A block takes 64 keys and 64 queries (`t0 = blockIdx.y * 64` in both kernels).
            let name = if self.idx_wmma && nh <= 64 { "idx_score_wmma" } else { "idx_score" };
            launch!(self, name, cfg((nk.div_ceil(64) as u32, nt.div_ceil(64) as u32), 256, 0), q, w, k, out, nt as i32, nk as i32, nh as i32);
        }
        Ok(())
    }

    /// Vision encoder attention: the scalar `vit_attn` of `kernels.cu` (32 query rows a block, 4 wave32 waves). CUDA's
    /// tensor-core variant needs m16n8k16, which gfx11/12 do not have, so this is the only one. The head dim is capped at 117 (48 KiB of LDS), as on CUDA.
    fn vit_attn(&self, q: u64, k: u64, v: u64, out: u64, n: usize, nh: usize, hd: usize, scale: f32) -> anyhow::Result<()> {
        let smem = (32 * hd + 32 * (hd + 1) + 1024) * 4;
        anyhow::ensure!(hd > 0 && smem <= 48 << 10, "vit_attn: head dim {hd} not supported");
        launch!(self, "vit_attn", cfg((n.div_ceil(32) as u32, nh as u32), 128, smem as u32),
            q, k, v, out, n as i32, nh as i32, hd as i32, scale);
        Ok(())
    }

    fn vit_norm(&self, x: u64, out: u64, w: u64, b: u64, rows: usize, n: usize, eps: f32) -> anyhow::Result<()> {
        launch!(self, "vit_norm", cfg((rows as u32, 1), 256, 0), x, out, w, b, n as i32, eps);
        Ok(())
    }

    fn vit_bias(&self, y: u64, stride: usize, bias: u64, rows: usize, cols: usize, act: i32) -> anyhow::Result<()> {
        launch!(self, "vit_bias", cfg((cols.div_ceil(256) as u32, rows as u32), 256, 0), y, stride as i32, bias, cols as i32, act);
        Ok(())
    }

    fn vit_rope(&self, x: u64, n: usize, nh: usize, hd: usize, m: usize, mx: usize, base: f32) -> anyhow::Result<()> {
        launch!(self, "vit_rope", cfg((n as u32, 1), 256, 0), x, nh as i32, hd as i32, m as i32, mx as i32, base);
        Ok(())
    }

    fn gemm_x16_ok(&self, w: &GpuTensor) -> bool { self.wmma_gemm() && w.ty == GgmlType::F16 && w.ptr % 16 == 0 && w.cols % 64 == 0 }

    fn gemm_x16(&self, w: &GpuTensor, n: usize, x: u64, xs: usize, y: u64, ys: usize) -> anyhow::Result<()> {
        anyhow::ensure!(self.gemm_x16_ok(w) && x % 16 == 0 && xs % 8 == 0, "gemm_x16: {} {} x {}, stride {xs}", w.ty.name(), w.rows, w.cols);
        launch!(self, "gemm_x16", cfg((w.rows.div_ceil(256) as u32, n.div_ceil(256) as u32), 512, 0), w.ptr, x, y, n as i32, xs as i32, ys as i32, w.rows as i32, w.cols as i32, w.scale);
        Ok(())
    }

    fn add_norm_f16(&self, x: u64, y: u64, w: u64, out: u64, n: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
        anyhow::ensure!(n <= 4096, "add_norm_f16: rows of {n}");
        launch!(self, "add_norm_f16", cfg((rows as u32, 1), 256, 0), x, y, w, out, n as i32, eps);
        Ok(())
    }

    fn vit_v_tiles(&self, v: u64, vs: usize, out: u64, n: usize, nh: usize, hd: usize) -> anyhow::Result<()> {
        anyhow::ensure!(hd == 128, "vit_v_tiles: head dim {hd}");
        launch!(self, "vit_v_tiles", cfg((16 * n.div_ceil(64) as u32, nh as u32), 256, 0), v, vs as i32, out, n as i32, nh as i32);
        Ok(())
    }

    fn vit_x16_ok(&self, hd: usize) -> bool { hd == 128 && self.wmma_gemm() }

    fn vit_attn_x16(&self, q: u64, k: u64, v: u64, out: u64, half: bool, n: usize, nh: usize, hd: usize, scale: f32) -> anyhow::Result<()> {
        anyhow::ensure!(self.vit_x16_ok(hd), "vit_attn_x16: head dim {hd} or this device");
        launch!(self, "vit_attn_x16", cfg((n.div_ceil(256) as u32, nh as u32), 512, 0), q, k, v, out, n as i32, nh as i32, scale * std::f32::consts::LOG2_E, half as i32);
        Ok(())
    }

    fn to_f16(&self, x: u64, out: u64, rest: u64, n: usize) -> anyhow::Result<()> {
        launch!(self, "to_f16", Self::grid(n / 2), x, out, rest, (n / 2) as i32);
        Ok(())
    }

    fn swiglu_f16(&self, x: u64, out: u64, rest: u64, n: usize, rows: usize, s: f32) -> anyhow::Result<()> {
        anyhow::ensure!(n % 512 == 0 && rows <= 65535, "swiglu_f16: {rows} rows of {n}");
        launch!(self, "swiglu_f16", cfg(((n / 512) as u32, rows as u32), 256, 0), x, out, rest, n as i32, s);
        Ok(())
    }

    fn vit_rope_tab(&self, x: u64, xs: usize, tab: u64, out: u64, n: usize, nh: usize, hd: usize) -> anyhow::Result<()> {
        launch!(self, "vit_rope_tab", cfg((n as u32, 1), 256, 0), x, xs as i32, tab, out, nh as i32, hd as i32);
        Ok(())
    }

    /// Absorbed MLA attention. CUDA's prompt kernel (`mla_attn_tc`) needs m16n8k16, which Wave32 cards (gfx11/12) do
    /// not have; a prompt or split queries take `mla_attn_wmma` instead, the same kernel on the WMMA matrix cores.
    /// Without WMMA (`STRATA_HIP_WMMA=0`, `STRATA_MLA_SIMT`, an unsupported shape) the one-wave-a-head kernel runs
    /// every query count, its split or scaled queries packed into whole scaled rows by `mla_qpack` first. Key
    /// splitting is like CUDA's.
    fn mla_attn(&self, q: u64, kc: u64, idx: u64, cnt: u64, out: u64, nt: usize, nh: usize, hd: usize, vd: usize, ns: usize, nmax: usize, qp: u64, qps: usize, qsc: f32) -> anyhow::Result<()> {
        // A prompt or split queries: 32 heads a block on the matrix cores (`mla_attn_wmma`), else 4 (one wave a head).
        let wm = (nt > 1 || qp != 0) && self.mla_wmma && nh % 32 == 0 && hd % 32 == 0 && hd <= 576 && vd % 64 == 0 && vd <= 512
            && vd <= hd;
        let packed = if !wm && (qp != 0 || qsc != 1.0) {
            let b = self.alloc(4 * nt * nh * hd)?;
            launch!(self, "mla_qpack", Self::grid(nt * nh * hd), q, qp, qps as i32, qsc, b.addr(), (nt * nh) as i32, hd as i32, vd as i32);
            Some(b)
        } else { None };
        let (q, qp, qsc) = match &packed { Some(b) => (b.addr(), 0u64, 1.0f32), None => (q, qp, qsc) };
        let hb = if wm { 32 } else { 4 };
        let smem = if wm { 2 * 32 * (hd + 8) + 4 * 2 * 32 * 33 + 2 * 32 * 40 + 4 * 64 } else { 4 * hb * hd + 128 * (hd / 2 + 1) };
        anyhow::ensure!(hd % 2 == 0 && vd % 64 == 0 && vd <= 512 && vd <= hd && nh % hb == 0 && smem <= self.max_smem, "mla_attn: unsupported shape nh={nh} hd={hd} vd={vd}");
        let blocks = nt * nh / hb;
        let nsp = (8 * self.sms).div_ceil(blocks).min(nmax.div_ceil(128)).max(1);
        let part = if nsp > 1 { Some(self.alloc(nt * nh * nsp * (vd + 2) * 4)?) } else { None };
        let pa = part.as_ref().map_or(0, |b| b.addr());
        let lc = LaunchConfig { grid_dim: (nt as u32, (nh / hb) as u32, nsp as u32), block_dim: (if wm { 256 } else { 128 }, 1, 1), shared_mem_bytes: smem as u32 };
        if wm {
            launch!(self, "mla_attn_wmma", lc, q, kc, idx, cnt, out, pa, nh as i32, hd as i32, vd as i32, ns as i32, nsp as i32, qp, qps as i32, qsc);
        } else {
            launch!(self, "mla_attn", lc, q, kc, idx, cnt, out, pa, nh as i32, hd as i32, vd as i32, ns as i32, nsp as i32);
        }
        if nsp > 1 { launch!(self, "mla_combine", cfg(((nt * nh) as u32, 1), 128, 0), pa, out, vd as i32, nsp as i32); }
        Ok(())
    }

    fn norm_gate(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32) -> anyhow::Result<()> {
        self.norm_gate_q(o, w, z, n, heads, eps, 0).map(|_| ())
    }

    fn norm_gate_q(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, xq: u64) -> anyhow::Result<u64> {
        let xq = if crate::cuda::llama_numerics() || n % 32 != 0 { 0 } else { xq };
        launch!(self, "norm_gate", cfg((heads as u32, 1), 128, 0), o, w, z, n as i32, eps, xq, 0i32);
        Ok(xq)
    }

    fn norm_gate_sig(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, xq: u64) -> anyhow::Result<u64> {
        let xq = if crate::cuda::llama_numerics() || n % 32 != 0 { 0 } else { xq };
        launch!(self, "norm_gate", cfg((heads as u32, 1), 128, 0), o, w, z, n as i32, eps, xq, 1i32);
        Ok(xq)
    }

    fn hc_silu(&self, x: u64, sc: f32, n: usize) -> anyhow::Result<()> {
        launch!(self, "hc_silu", Self::grid(n), x, sc, n as i32);
        Ok(())
    }

    fn hc_mix(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, nt: usize) -> anyhow::Result<()> {
        launch!(self, "hc_mix", cfg((n.div_ceil(256) as u32, nt as u32), 256, 0), xn, g, out, n as i32, hc as i32);
        Ok(())
    }

    // The two fused hyper-connection kernels of `kernels.cu` that CUDA uses, with the bits of the unfused pair: one
    // launch fewer each (~3.5 us of dispatch gap on gfx1151).
    fn hc_write_norm(&self, r: u64, out: u64, inj: u64, w: u64, xn: u64, n: usize, hc: usize, nt: usize, clear: bool, eps: f32, cnt: u64, xq: u64) -> anyhow::Result<()> {
        if cnt == 0 {
            self.hc_write(r, out, inj, n, hc, nt, clear)?;
            return self.rms_norm_streams(r, w, xn, n, hc, nt, eps, xq);
        }
        launch!(self, "hc_write_norm", cfg((hc as u32, nt as u32), 512, 0), r, out, inj, w, xn, n as i32, hc as i32, clear as i32, eps, cnt, xq);
        Ok(())
    }

    // The norm quantizes each stream row of n on its own, so its rows are quant_xq's only when n is whole 32-blocks.
    fn hc_norm_xq(&self, n: usize) -> bool { n % 32 == 0 }

    fn hc_mix_q(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, nt: usize, xq: u64) -> anyhow::Result<()> {
        if xq == 0 || n % 32 != 0 { return self.hc_mix(xn, g, out, n, hc, nt).and_then(|_| if xq != 0 { self.quant_xq(out, n, n, nt, xq) } else { Ok(()) }); }
        launch!(self, "hc_mix_q", cfg((n.div_ceil(256) as u32, nt as u32), 32, 0), xn, g, out, n as i32, hc as i32, xq, nt as i32);
        Ok(())
    }

    // The `up` GEMV of a hyper-connection read and `hc_mix_q` in one launch (`hc_up_mix_q8_0`), with the bits of the
    // two: a block owns 32 mixed values of one token and computes the hc * 32 rows of `up` they need.
    fn hc_up_mix_q(&self, up: &GpuTensor, lo: u64, xn: u64, out: u64, n: usize, hc: usize, nt: usize, xq: u64) -> anyhow::Result<bool> {
        let smem = Self::xq_smem(up.ty, up.cols) + (4 * 32 * hc) as u32;
        if up.adapter.is_some() || up.ty != GgmlType::Q8_0 || up.cols % 256 != 0 || up.rows != hc * n || n % 32 != 0 || xq == 0 || smem as usize > self.max_smem { return Ok(false); }
        launch!(self, "hc_up_mix_q8_0", cfg(((n / 32) as u32, nt as u32), 256, smem), up.ptr, lo, up.cols as i32, up.scale, xn, out, n as i32, hc as i32, xq, nt as i32);
        Ok(true)
    }

    fn hc_write(&self, r: u64, out: u64, inj: u64, n: usize, hc: usize, nt: usize, clear: bool) -> anyhow::Result<()> {
        launch!(self, "hc_write", cfg((n.div_ceil(256) as u32, nt as u32), 256, 0), r, out, inj, n as i32, hc as i32, clear as i32);
        Ok(())
    }

    #[cfg(feature = "cvec")]
    fn cvec_apply(&self, r: u64, dir: u64, s: u64, on: u64, mode: i32, layer: i32, n: usize, hc: usize, nt: usize, on_stride: i32) -> anyhow::Result<()> {
        launch!(self, "cvec_apply", cfg((hc as u32, nt as u32), 256, 0), r, dir, s, on, mode, layer, n as i32, hc as i32, on_stride);
        Ok(())
    }

    fn ple_gate(&self, key: u64, query: u64, value: u64, gated: u64, n: usize, hc: usize, nt: usize) -> anyhow::Result<()> {
        launch!(self, "ple_gate", cfg((hc as u32, nt as u32), 256, 0), key, query, value, gated, n as i32);
        Ok(())
    }

    fn ple_conv(&self, r: u64, gated: u64, norm: u64, kw: u64, ring: u64, step: u64, d: usize, nt: usize) -> anyhow::Result<()> {
        launch!(self, "ple_conv", Self::grid(d), r, gated, norm, kw, ring, step, d as i32, nt as i32);
        Ok(())
    }

    fn kv_store(&self, k: u64, v: u64, kc: u64, vc: u64, n: usize, t: usize, step: u64, hd: usize) -> anyhow::Result<()> {
        anyhow::ensure!((self.kv_k_mode == 0 && self.kv_v_mode == 0) || (hd % 32 == 0 && n % hd == 0), "quantized KV cache: head_dim {hd} is not a multiple of 32");
        if turbo(self.kv_k_mode) || turbo(self.kv_v_mode) {
            anyhow::ensure!(hd % 128 == 0, "TurboQuant KV needs head_dim divisible by 128, got {hd}");
            launch!(self, "kv_store_turbo", cfg(((n * t / 128) as u32, 1), 128, 0), k, v, kc, vc, n as i32, (n * t) as i32, step, hd as i32);
        } else {
            launch!(self, "kv_store", Self::grid(n * t), k, v, kc, vc, n as i32, (n * t) as i32, step, hd as i32);
        }
        Ok(())
    }

    /// `kv_store` into the layer's paged pool: each written cell's position resolves through the page table (the
    /// written pages are resident, so their entries are pool slots) and the K/V rows land at the pool's physical
    /// rows. The turbo modes are not in the paged store (the host gate rejects them).
    fn kv_store_paged(&self, k: u64, v: u64, pool_k: u64, pool_v: u64, page_table: u64, n: usize, t: usize,
                      step: u64, hd: usize, page_size: usize) -> anyhow::Result<()> {
        anyhow::ensure!((self.kv_k_mode == 0 && self.kv_v_mode == 0) || (hd % 32 == 0 && n % hd == 0), "quantized KV cache: head_dim {hd} is not a multiple of 32");
        anyhow::ensure!(self.kv_k_mode < 4 && self.kv_v_mode < 4, "paged KV store: the turbo modes are not implemented");
        launch!(self, "kv_store_paged", Self::grid(n * t), k, v, pool_k, pool_v, n as i32, (n * t) as i32, step, hd as i32, page_table, page_size as i32);
        Ok(())
    }

    fn attn_decode_gq(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize,
                      scale: f32, gq_min: i32, nt: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        self.attn(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, 0, 0, 0, sink, win, 0, ATT_SPLITS_1)
    }

    fn attn_decode_q(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize,
                     scale: f32, gq_min: i32, nt: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize) -> anyhow::Result<u64> {
        let xq = if crate::cuda::llama_numerics() { 0 } else { xq };
        self.attn(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, xq, sel, sst, sink, win, 0, ATT_SPLITS_1)?;
        Ok(xq)
    }

    /// `attn_decode_q` over the paged KV pool: `pool_k`/`pool_v` the layer's K/V pool bases, a streamed page's rows
    /// read from the ring slot bases `ring_k`/`ring_v`, and each key position resolves through `page_table` (the
    /// kernels' PAGED instantiation of `attn_decode_t`). The two-launch shape, the QSA cell lists, the splits, the
    /// sink, the window and `attn_merge` are `attn_decode_q`'s; `kvt` stays null (one sequence).
    fn attn_decode_q_paged(&self, q: u64, pool_k: u64, pool_v: u64, ring_k: u64, ring_v: u64, page_table: u64,
                           qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize,
                           scale: f32, gq_min: i32, nt: usize, page_size: usize, xq: u64, sel: u64,
                           sst: usize, sink: u64, win: usize) -> anyhow::Result<u64> {
        if ![64, 128, 256, 512].contains(&hd) { anyhow::bail!("attention head_dim {hd} unsupported (64, 128, 256 or 512)"); }
        anyhow::ensure!(self.kv_k_mode < 4 && self.kv_v_mode < 4, "paged decode attention: turbo KV (mode >= 4) is not supported yet");
        anyhow::ensure!(!crate::cuda::llama_numerics(), "paged KV: --llama-numerics is not supported");
        let xq = if crate::cuda::llama_numerics() { 0 } else { xq };
        let group = nh / nkv;
        let g = [8, 4, 2, 1].into_iter().find(|&g| group % g == 0 && g * hd <= 2048).unwrap();
        let (ns, ns1) = (ATT_SPLITS, ATT_SPLITS_1);
        let pz = (nh * ns * (hd + 2)) as i32;
        if gq_min != 0 {
            launch!(self, &format!("attn_decode_paged_{hd}"), cfg(((nh * nt) as u32, ns1 as u32), 256, (8 * hd * 4) as u32),
                    q, pool_k, pool_v, part, step, nh as i32, nkv as i32, hd as i32, scale, gq_min, pz, nt as i32,
                    sel, sst as i32, sink, win as i32, 0u64, ring_k, ring_v, page_table, page_size as i32);
        }
        if gq_min != i32::MAX {
            launch!(self, &format!("attn_decode_gqa_paged_{hd}"), cfg(((nh / g * nt) as u32, ns as u32), 256, (8 * hd * 4) as u32),
                    q, pool_k, pool_v, part, step, nh as i32, nkv as i32, hd as i32, scale, gq_min, pz, nt as i32,
                    sel, sst as i32, sink, win as i32, 0u64, ring_k, ring_v, page_table, page_size as i32);
        }
        launch!(self, "attn_merge", LaunchConfig { grid_dim: (nh as u32, 1, nt as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                part, qg, out, hd as i32, ns as i32, step, ns1 as i32, gq_min, xq, sink);
        Ok(xq)
    }

    fn router_topk(&self, p: u64, n: usize, k: usize, extra_scale: f32, ids: u64, wts: u64, t: usize, sigmoid: bool) -> anyhow::Result<()> {
        anyhow::ensure!(n <= 512 && k <= 32, "router_topk: {n} experts, top {k}");
        launch!(self, "router_topk", cfg((t as u32, 1), 32, 0), p, n as i32, k as i32, extra_scale, ids, wts, sigmoid as i32);
        Ok(())
    }

    fn moe_route(&self, p: u64, n: usize, k: usize, extra_scale: f32, table: u64, ids: u64, wts: u64, slots: u64, wh: u64, h: u64,
                 mb: u64, nh: usize, h_off: usize, step: u64, t: usize, pid: u64, sigmoid: bool, hid: u64, hmin: i32) -> anyhow::Result<()> {
        let _ = (hid, hmin);
        anyhow::ensure!(n <= 512 && k <= 32, "moe_route: {n} experts, top {k}");
        launch!(self, "moe_route", cfg((1, 1), 256, 0), p, n as i32, k as i32, extra_scale, table, ids, wts, slots, wh, h, mb,
                nh as i32, h_off as i32, step, t as i32, pid, sigmoid as i32, 0u64, 0i32);
        Ok(())
    }

    fn moe_indirect_supported(&self) -> bool { true }
    fn moe_mailbox_optional(&self) -> bool { true }
    fn moe_stream_partial_cache_supported(&self) -> bool { true }
    fn moe_prefetch_supported(&self) -> bool { false }

    fn dense_prefetch_supported(&self) -> bool { self.arch.starts_with("gfx12") }

    /// One block per CU of 256 threads, one 128-byte line a thread a round (2 MiB a round).
    fn dense_prefetch(&self, mb: u64, slots: u64, kt: usize, step: u64, ranges: u64, nr: usize) -> anyhow::Result<()> {
        launch!(self, "dense_prefetch", cfg((2 * self.sms as u32, 1), 256, 0), mb, slots, kt as i32, step, ranges, nr as i32);
        Ok(())
    }

    fn moe_combine(&self, x: u64, ye: u64, w: u64, k: usize, sh: u64, sg: u64, mb: u64, y_off: usize, step: u64, slots: u64, n: usize, t: usize) -> anyhow::Result<()> {
        let mut c = Self::grid(n);
        c.grid_dim.1 = t as u32;
        launch!(self, "moe_combine", c, x, ye, w, k as i32, sh, sg, mb, y_off as i32, step, slots, n as i32);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    /// A read-back of one `Gpu` while another one captures a graph on its own thread: both must succeed.
    #[test]
    fn dtoh_beside_a_capture() {
        let (Ok(a), Ok(b)) = (Gpu::new(0), Gpu::new(0)) else { eprintln!("skipping: no HIP device"); return };
        let v: Vec<f32> = (0..4096).map(|i| i as f32).collect();
        let a: &dyn Backend = &a;
        let (sum, x) = (a.alloc(16384).unwrap(), a.alloc(16384).unwrap());
        a.put(&v, &x, 0).unwrap();
        let ((ready, is_ready), (go, wait), (done, read)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel(), std::sync::mpsc::channel());
        std::thread::scope(|s| {
            let v = &v;
            s.spawn(move || {
                let b: &dyn Backend = &{ b };
                let z = b.alloc(16384).unwrap();
                b.put(v, &z, 0).unwrap();
                b.sync().unwrap();
                ready.send(()).unwrap();
                if wait.recv().is_ok() { done.send(b.get::<f32>(&z, 0, 4096).map_err(|e| format!("{e:#}"))).unwrap(); }
            });
            is_ready.recv().unwrap();
            let mut got = None;
            let captured = a.graph(1, &mut || {
                a.add(sum.addr(), x.addr(), 4096)?;
                if a.capturing() && got.is_none() { go.send(()).unwrap(); got = Some(read.recv().unwrap()); }
                Ok(())
            });
            drop(go);
            let Some(got) = got else { eprintln!("skipping: no graph capture"); return };
            assert_eq!(got.as_ref(), Ok(v), "the read-back");
            captured.unwrap();
            assert_eq!(&a.get::<f32>(&sum, 0, 4096).unwrap(), v, "the captured forward");
        });
    }

    /// `gemmi_r_*` replaces `gemmi_*` on the two gfx12 cards `compat.h` has the matrix cores of; every other card keeps `gemmi_*`.
    #[test]
    fn gemmi_r_only_on_gfx12_with_wmma() {
        for (arch, wmma, want) in [("gfx1200", true, true), ("gfx1201", true, true), ("gfx1201:sramecc-", true, true), ("gfx1100", true, false),
            ("gfx1151", true, false), ("gfx1152", true, false), ("gfx1030", false, false), ("gfx1033", false, false), ("gfx1010", false, false), ("gfx906", false, false),
            ("gfx1250", false, false), ("gfx1210", false, false), ("", false, false)] {
            assert_eq!((wmma_arch(arch), gemmi_r_arch(arch)), (wmma, want), "{arch}");
            let v = kernel_names(wmma_arch(arch), gemmi_r_arch(arch));
            for ty in ["q4_k", "iq2_xxs", "q8_0"] {
                assert_eq!((v.contains(&format!("gemmi_r_{ty}")), v.contains(&format!("gemmi_{ty}"))), (want, !want), "{arch} {ty}");
                assert!(v.contains(&format!("gemmis_{ty}")), "{arch} {ty}");
            }
        }
    }

    #[test]
    fn copy_queue_enabled_for_early_staging_or_streaming() {
        for (stage_early, stream_copy, expected) in [
            (false, false, false),
            (true, false, true),
            (false, true, true),
            (true, true, true),
        ] {
            assert_eq!(copy_queue_enabled(stage_early, stream_copy), expected,
                "stage_early={stage_early}, stream_copy={stream_copy}");
        }
    }

    /// The dense GEMV's launch is sized to ~2 blocks per CU: check the shapes the measurement covered on gfx1201
    /// (64 CUs, 8 warps per 256-thread block).
    #[test]
    fn rpw_dense_targets_two_blocks_per_cu() {
        let f = |rows| Gpu::rpw_dense(rows, 8, 64);
        assert_eq!((f(8192), f(12288), f(2048), f(512), f(260), f(248320)), (8, 8, 2, 1, 1, 16));
        // The cap and the floor hold on a wider card too.
        assert_eq!((Gpu::rpw_dense(1 << 20, 8, 256), Gpu::rpw_dense(0, 8, 64)), (16, 1));
        // MoE on the same 64-CU card: gate/up 512 rows x 2048 cols with 8 experts takes 4 (the k * rows rule), and the
        // down projection's cols <= 512 keeps 2 whatever the card.
        assert_eq!(Gpu::rpw_on(512, 2048, 8, 64), 4);
        assert_eq!(Gpu::rpw_on(2048, 512, 8, 64), 2);
    }

    /// The whole plumbing on the device: allocate, upload, launch a real kernel, read it back. `add` is the
    /// simplest kernel in the file, so a failure here is the backend, not the math.
    #[test]
    fn add_kernel_round_trips() {
        let g = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("skipping: HIP unavailable: {e:#}");
                return;
            }
        };
        let n = 1024;
        let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let y: Vec<f32> = (0..n).map(|i| 0.5 * i as f32).collect();
        let want: Vec<f32> = (0..n).map(|i| 1.5 * i as f32).collect();
        let g: &dyn Backend = &g;
        let bx = g.alloc(4 * n).unwrap();
        let by = g.alloc(4 * n).unwrap();
        g.put(&x, &bx, 0).unwrap();
        g.put(&y, &by, 0).unwrap();
        // `Backend::add` is x += y, so the result lands in x.
        g.add(bx.addr(), by.addr(), n).unwrap();
        g.sync().unwrap();
        let got: Vec<f32> = g.get(&bx, 0, n).unwrap();
        assert!(got.iter().zip(&want).all(|(a, b)| a == b), "first mismatch at {:?}", got.iter().zip(&want).position(|(a, b)| a != b));
    }

    /// Muse Glimmer's Q/K norm and rotation against `ops`, at a position where an f32 angle would be off.
    #[test]
    fn rms_norm_rope_pairs_matches_cpu() {
        let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        let g: &dyn Backend = &gpu;
        let (n, per, nt, pos) = (128usize, 32usize, 5usize, 1_000_003usize);
        let x: Vec<f32> = (0..n * per * nt).map(|i| ((i * 7919 % 2003) as f32 - 1001.0) / 300.0).collect();
        let w: Vec<f32> = (0..n).map(|i| 0.5 + i as f32 / 100.0).collect();
        for base in [500000.0f32, 0.0] {
            let mut want = vec![0f32; x.len()];
            for (r, (o, v)) in want.chunks_exact_mut(n).zip(x.chunks_exact(n)).enumerate() {
                crate::ops::rms_norm(v, &w, 1e-5, o);
                if base > 0.0 { crate::ops::rope_norm(o, n, pos + r / per, base); }
            }
            let (gx, gw) = (g.alloc(4 * x.len()).unwrap(), g.alloc(4 * n).unwrap());
            g.put(&x, &gx, 0).unwrap();
            g.put(&w, &gw, 0).unwrap();
            g.rms_norm_rope_pairs(gx.addr(), gw.addr(), n, per * nt, per, 1e-5, pos, base).unwrap();
            let got: Vec<f32> = g.get(&gx, 0, x.len()).unwrap();
            let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(worst < 1e-5, "base {base}: max |diff| {worst}");
        }
    }

    /// `argmax_rows` on 64 rows, the most a batch step has. The partials are 8 bytes each, AMAX_PARTS per row; the
    /// buffer used to be sized as if they were one byte, so rows past 8 wrote past its end.
    #[test]
    fn argmax_rows_takes_64_rows() {
        let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        let g: &dyn Backend = &gpu;
        let (rows, n) = (64usize, 1000usize);
        // Each row is a permutation of 0..n, so its maximum is unique and the reference needs no tie rule.
        let x: Vec<f32> = (0..rows * n).map(|k| { let (r, i) = (k / n, k % n); ((i * 7919 + r * 31) % n) as f32 }).collect();
        let want: Vec<i32> = (0..rows).map(|r| {
            let row = &x[r * n..(r + 1) * n];
            let mut best = 0;
            for i in 1..n { if row[i] > row[best] { best = i; } }
            best as i32
        }).collect();
        let bx = g.alloc(4 * rows * n).unwrap();
        let bo = g.alloc(4 * rows).unwrap();
        g.put(&x, &bx, 0).unwrap();
        g.argmax_rows(bx.addr(), n, rows, bo.addr()).unwrap();
        g.sync().unwrap();
        let got: Vec<i32> = g.get(&bo, 0, rows).unwrap();
        assert_eq!(got, want);
    }

    /// `argmax_rows` on values 0..16, so most rows tie for the maximum: the first index wins, as in the CPU reference.
    #[test]
    fn argmax_rows_breaks_ties_at_the_first_index() {
        let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        let g: &dyn Backend = &gpu;
        let (rows, n) = (64usize, 1000usize);
        let mut st = 77u32;
        let x: Vec<f32> = (0..rows * n).map(|_| { st = st.wrapping_mul(1664525).wrapping_add(1013904223); ((st >> 16) % 16) as f32 }).collect();
        let want: Vec<i32> = (0..rows).map(|r| {
            let row = &x[r * n..(r + 1) * n];
            let mut best = 0;
            for i in 1..n { if row[i] > row[best] { best = i; } }
            best as i32
        }).collect();
        assert!(want.iter().enumerate().any(|(r, &b)| x[r * n..(r + 1) * n].iter().filter(|&&v| v == x[r * n + b as usize]).count() > 1), "no row has a tie");
        let bx = g.alloc(4 * rows * n).unwrap();
        let bo = g.alloc(4 * rows).unwrap();
        g.put(&x, &bx, 0).unwrap();
        g.argmax_rows(bx.addr(), n, rows, bo.addr()).unwrap();
        g.sync().unwrap();
        let got: Vec<i32> = g.get(&bo, 0, rows).unwrap();
        assert_eq!(got, want);
    }

    /// `topk_rows` against a `total_cmp` sort, bit for bit (NaN included): every row count, the k around the kernel's
    /// two register sizes (16 and 32), lengths below one block and the real vocabulary, ties, and rows whose largest
    /// values all land on one thread.
    #[test]
    fn topk_rows_matches_cpu() {
        let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        let g: &dyn Backend = &gpu;
        let check = |what: &str, x: &[f32], n: usize, rows: usize, ks: &[usize]| {
            let bx = g.alloc(4 * x.len()).unwrap();
            g.put(x, &bx, 0).unwrap();
            let sorted: Vec<Vec<u32>> = x.chunks_exact(n).map(|row| {
                let mut i: Vec<u32> = (0..n as u32).collect();
                i.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
                i.truncate(TOPK_MAX_K);
                i
            }).collect();
            for &k in ks {
                let got: Vec<(u32, u32)> = g.topk_rows(bx.addr(), n, rows, k).unwrap().expect("within the bounds")
                    .into_iter().map(|(i, v)| (i, v.to_bits())).collect();
                let want: Vec<(u32, u32)> = (0..rows).flat_map(|r| sorted[r][..k].iter().map(move |&i| (r, i)))
                    .map(|(r, i)| (i, x[r * n + i as usize].to_bits())).collect();
                assert_eq!(got, want, "{what}: {rows} rows of {n}, k {k}");
            }
        };
        let mut st = 77u32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); st >> 8 };
        let ks = [1usize, 10, 16, 17, 20, 32];
        for rows in 1..=TOPK_MAX_ROWS {
            let n = 1000 + rows;
            let x: Vec<f32> = (0..rows * n).map(|_| rnd() as f32 / 1e6 - 8.0).collect();
            check("random", &x, n, rows, &ks);
            // Values 0..16: nearly every row ties at each rank.
            let x: Vec<f32> = (0..rows * n).map(|_| (rnd() % 16) as f32).collect();
            check("ties", &x, n, rows, &ks);
        }
        for n in [32usize, 33, 255, 257, 8192] {
            let x: Vec<f32> = (0..3 * n).map(|_| rnd() as f32 / 1e6 - 8.0).collect();
            check("short", &x, n, 3, &ks);
        }
        check("k = n", &[3.0, 1.0, 2.0], 3, 1, &[3]);
        let (n, rows) = (248_320usize, TOPK_MAX_ROWS);
        let mut x: Vec<f32> = (0..rows * n).map(|_| rnd() as f32 / 1e6 - 8.0).collect();
        // Row 0: 31 values on thread 0 of block 0 (it reads every 32 * 256th), and the last index.
        for m in 0..31 { x[m * 8192] = 100.0 + (m * 7 % 31) as f32; }
        x[n - 1] = 99.0;
        x[n + 500] = 50.0; x[n + 100] = 50.0; x[n + 90_000] = 50.0;
        check("vocabulary", &x, n, rows, &ks);
        // NaN of both signs, infinities and signed zeros come back as total_cmp orders them; the sampler refuses them.
        let mut x: Vec<f32> = (0..2 * n).map(|_| rnd() as f32 / 1e6 - 8.0).collect();
        for (i, v) in [(5, f32::NAN), (700, f32::NAN), (9, f32::INFINITY), (11, f32::NEG_INFINITY), (12, f32::from_bits(0xffff_ffff))] { x[i] = v; }
        for (i, v) in x[n..].iter_mut().enumerate() { *v = [f32::NEG_INFINITY, -0.0, 0.0, f32::from_bits(0xffff_ffff)][i % 4]; }
        check("non-finite", &x, n, 2, &ks);
        check("lowest NaN", &[f32::from_bits(0xffff_ffff); 40], 40, 1, &ks);
    }

    #[test]
    fn topk_rows_outside_its_bounds_is_none() {
        let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        let g: &dyn Backend = &gpu;
        let b = g.alloc(4 * 64 * (TOPK_MAX_ROWS + 1)).unwrap();
        for (n, rows, k) in [(64, 1, 0), (64, 0, 1), (0, 1, 1), (8, 1, 9), (64, 1, TOPK_MAX_K + 1), (64, TOPK_MAX_ROWS + 1, 1), (i32::MAX as usize + 1, 1, 1)] {
            assert!(g.topk_rows(b.addr(), n, rows, k).unwrap().is_none(), "{rows} rows of {n}, k {k}");
        }
        assert_eq!(g.topk_rows(b.addr(), 64, TOPK_MAX_ROWS, TOPK_MAX_K).unwrap().unwrap().len(), TOPK_MAX_ROWS * TOPK_MAX_K);
    }

    /// `--backend hip` reaches this backend through `backend::open`, the path the CLI takes.
    #[test]
    fn opens_through_backend_open() {
        let Ok(b) = crate::backend::open(Some("hip"), 0) else { eprintln!("skipping: no HIP device"); return };
        assert_eq!(b.name(), "hip");
    }

    /// The backend opens again after a Vulkan device has come and gone. Each open is on its own thread, as the test
    /// harness runs each test: closing Vulkan used to unload the HIP runtime no handle held, and the next `hipInit`
    /// found no device.
    #[test]
    fn opens_again_after_vulkan_closes() {
        let open = || std::thread::spawn(|| Gpu::new(0).map(drop)).join().unwrap();
        if let Err(e) = open() { eprintln!("skipping: HIP unavailable: {e:#}"); return }
        let Ok(vk) = crate::vulkan::Vk::new(0) else { eprintln!("skipping: no Vulkan device"); return };
        drop(vk);
        open().unwrap();
    }

    /// The paged decode kernel's pointer math on its own, with no threads, no DMA and no ring bus: the pool slot and
    /// the ring slot are filled by hand with known q8 patterns (every value of page 0 decodes to 1.0, of page 1 to
    /// 2.0), the page table is hand-built (page 0 resident at pool slot 0, page 1 streamed at ring page 0), a trivial
    /// all-ones query runs, and the partials are checked to weigh each page's K/V at the right address. q8 is forced so
    /// the row stride and decode are the q8 ones the paged cache targets. The data is already in the right place; this
    /// asks only does the shader read it correctly. A page read from the wrong address would shift the softmax weights
    /// by O(1), far past the tolerance, so this pins the page-table addressing.
    #[test]
    fn ink_attn_paged_reads_pool_and_ring_by_page_table() {
        // Force the q8 compile the paged cache targets; the Gpu reads the mode once at creation, so clean the env up
        // after it is made (a filtered run is the only one here, so this is just hygiene).
        unsafe { std::env::set_var("STRATA_KV_K", "q8"); std::env::set_var("STRATA_KV_V", "q8"); }
        let made = Gpu::new(0);
        unsafe { std::env::remove_var("STRATA_KV_K"); std::env::remove_var("STRATA_KV_V"); }
        let gpu = match made {
            Ok(g) => g,
            Err(e) => { eprintln!("skipping: HIP unavailable: {e:#}"); return; }
        };
        let g: &dyn Backend = &gpu;

        // A tiny paged cache: 2 pages of page_size 4, nkv 1, hd 64, one query head at position 7 (so rows = pos + 1 = 8
        // keys). Page 0 is resident at pool slot 0, page 1 streams at ring page 0.
        let (page_size, nkv, hd, rows, nh, pos) = (4usize, 1usize, 64usize, 8usize, 1usize, 7usize);
        let (nr, ext) = (0usize, 0usize);
        let k_row = hd + hd / 16;   // q8 row: hd i8 bytes + hd/32 f16 block scales = 68 bytes at hd 64
        let v_row = k_row;
        let (n_pool, n_ring) = (1usize, 1usize);
        let chunks = rows.div_ceil(64);

        // The q8 row of a constant decoded value: hd i8 bytes of `iv`, then hd/32 block scales of f16 1.0 (bits 0x3C00,
        // little-endian bytes 0x00 0x3C), so every value decodes to rh(iv * 1.0) = iv exactly.
        let mut row_1: Vec<u8> = vec![1u8; hd];
        let mut row_2: Vec<u8> = vec![2u8; hd];
        for _ in 0..hd / 32 {
            row_1.push(0x00); row_1.push(0x3C);
            row_2.push(0x00); row_2.push(0x3C);
        }
        assert_eq!(row_1.len(), k_row);

        // Pool slot 0 holds the physical rows of logical positions 0..page_size; ring page 0 those of page_size..2*page_size.
        let (n_rows_pool, n_rows_ring) = (n_pool * page_size * nkv, n_ring * page_size * nkv);
        let pool_k_host: Vec<u8> = (0..n_rows_pool).flat_map(|_| row_1.iter().map(|x| *x)).collect();
        let ring_k_host: Vec<u8> = (0..n_rows_ring).flat_map(|_| row_2.iter().map(|x| *x)).collect();
        let pool_v_host: Vec<u8> = pool_k_host.iter().map(|x| *x).collect();
        let ring_v_host: Vec<u8> = ring_k_host.iter().map(|x| *x).collect();
        // page 0 -> pool slot 0 (>= 0 resident); page 1 -> ring page 0, encoded -1 - 0 = -1 (streamed).
        let table_host: Vec<i32> = [0i32, -1i32].iter().map(|x| *x).collect();
        let q_host: Vec<f32> = (0..nh * hd).map(|_| 1.0f32).collect();
        let sink_host: Vec<f32> = vec![0.0f32; nh];
        let gate_host: Vec<f32> = vec![0.0f32; nh * hd];   // the merge's output gate; this test checks the partials, not out
        let r_host: Vec<f32> = vec![0.0f32; 4];   // dummies: nr = 0 and ext = 0, so neither is read
        let bias_host: Vec<f32> = vec![0.0f32; 4];

        let (pool_k, pool_v, ring_k, ring_v) = (
            g.alloc(pool_k_host.len()).unwrap(), g.alloc(pool_v_host.len()).unwrap(),
            g.alloc(ring_k_host.len()).unwrap(), g.alloc(ring_v_host.len()).unwrap());
        let (table, qb, sinkb, rb, biasb, sc) = (
            g.alloc(table_host.len() * 4).unwrap(), g.alloc(q_host.len() * 4).unwrap(),
            g.alloc(sink_host.len() * 4).unwrap(), g.alloc(r_host.len() * 4).unwrap(),
            g.alloc(bias_host.len() * 4).unwrap(), g.alloc(nh * chunks * (hd + 2) * 4).unwrap());
        let (gateb, out) = (g.alloc(gate_host.len() * 4).unwrap(), g.alloc(nh * hd * 4).unwrap());
        g.put(&pool_k_host, &pool_k, 0).unwrap();
        g.put(&pool_v_host, &pool_v, 0).unwrap();
        g.put(&ring_k_host, &ring_k, 0).unwrap();
        g.put(&ring_v_host, &ring_v, 0).unwrap();
        g.put(&table_host, &table, 0).unwrap();
        g.put(&q_host, &qb, 0).unwrap();
        g.put(&sink_host, &sinkb, 0).unwrap();
        g.put(&gate_host, &gateb, 0).unwrap();
        g.put(&r_host, &rb, 0).unwrap();
        g.put(&bias_host, &biasb, 0).unwrap();

        g.ink_attn_paged(qb.addr(), rb.addr(), sinkb.addr(), gateb.addr(), pool_k.addr(), pool_v.addr(), ring_k.addr(),
                         ring_v.addr(), table.addr(), biasb.addr(), sc.addr(), out.addr(), rows, pos, nh, nkv, hd, nr, ext,
                         page_size, k_row, v_row).unwrap();
        g.sync().unwrap();
        let got: Vec<f32> = g.get(&sc, 0, nh * chunks * (hd + 2)).unwrap();

        // The reference, from the hand-built layout (not the kernel's formula): key i's K is 1.0 for i < page_size and
        // 2.0 after, its V the same, q is all ones, so the logit is hd * kval / sqrt(hd) = 8 * kval and the partial is
        // the softmax-weighted V sum. page 0 and page 1 each hold page_size keys.
        let scale = 1.0f32 / (hd as f32).sqrt();
        let scores: Vec<f32> = (0..rows).map(|i| {
            let kval = if i < page_size { 1.0f32 } else { 2.0f32 };
            (hd as f32) * kval * scale
        }).collect();
        let mx = scores.iter().fold(-3.0e38f32, |a, b| f32::max(a, *b));
        let ps: Vec<f32> = scores.iter().map(|x| (*x - mx).exp()).collect();
        let z: f32 = ps.iter().sum();
        let w0: f32 = (0..page_size).map(|i| ps[i]).sum();
        let w1: f32 = (page_size..rows).map(|i| ps[i]).sum();
        let wsum = w0 * 1.0f32 + w1 * 2.0f32;
        let want: Vec<f32> = (0..hd + 2).map(|i| if i == 0 { mx } else if i == 1 { z } else { wsum }).collect();

        let worst = got.iter().zip(want.iter()).map(|(a, b)| (*a - *b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-3,
            "paged partials off by {worst} (mx {mx}, z {z}, wsum {wsum}): got {:?}, want {:?}", &got, &want);
    }

    /// `ink_attn_prefill_paged` reads the pool and the ring through the page table, and its online softmax matches
    /// `ink_attn_prefill_t`'s. Same hand-built cache as the decode test above (2 pages of page_size 4, nkv 1, hd 64:
    /// logical positions 0..3 hold K = V = 1.0 in pool slot 0, 4..7 hold 2.0 in ring page 0), but here `nt` query
    /// tokens sit at positions 0..nt - 1 and each attends the keys 0..its own position, writing the final gated output
    /// rather than partials. The reference replays the kernel's recurrence (the virtual sink at logit 0 / value 0,
    /// the rescale `c`, the running max) in f32, so a page read from the wrong address shifts a logit by 8 and moves
    /// the weights by O(1) — far past the tolerance. q8 is forced, as the decode test does.
    #[test]
    fn ink_attn_prefill_paged_reads_pool_and_ring_by_page_table() {
        unsafe { std::env::set_var("STRATA_KV_K", "q8"); std::env::set_var("STRATA_KV_V", "q8"); }
        let made = Gpu::new(0);
        unsafe { std::env::remove_var("STRATA_KV_K"); std::env::remove_var("STRATA_KV_V"); }
        let gpu = match made {
            Ok(g) => g,
            Err(e) => { eprintln!("skipping: HIP unavailable: {e:#}"); return; }
        };
        let g: &dyn Backend = &gpu;

        let (page_size, nkv, hd, nh, nt, pos) = (4usize, 1usize, 64usize, 1usize, 8usize, 0usize);
        let (nr, ext) = (0usize, 0usize);
        // The q8 row of a constant decoded value: hd i8 bytes, then hd/32 block scales of f16 1.0 (0x00 0x3C).
        let mut row_1: Vec<u8> = vec![1u8; hd];
        let mut row_2: Vec<u8> = vec![2u8; hd];
        for _ in 0..hd / 32 { row_1.push(0x00); row_1.push(0x3C); row_2.push(0x00); row_2.push(0x3C); }
        assert_eq!(row_1.len(), hd + hd / 16);

        let (n_rows, n_pool, n_ring) = (page_size * nkv, 1usize, 1usize);
        let pool_k_host: Vec<u8> = (0..n_pool * n_rows).flat_map(|_| row_1.iter().map(|x| *x)).collect();
        let ring_k_host: Vec<u8> = (0..n_ring * n_rows).flat_map(|_| row_2.iter().map(|x| *x)).collect();
        let pool_v_host = pool_k_host.clone();
        let ring_v_host = ring_k_host.clone();
        // page 0 -> pool slot 0 (resident); page 1 -> ring page 0, encoded -1 - 0 = -1 (streamed).
        let table_host: Vec<i32> = [0i32, -1i32].iter().map(|x| *x).collect();
        let n_out = nt * nh * hd;
        let q_host: Vec<f32> = vec![1.0f32; n_out];
        let sink_host: Vec<f32> = vec![0.0f32; nt * nh];
        let gate_host: Vec<f32> = vec![0.0f32; n_out];   // sigmoid(0) = 0.5, a known constant factor
        let r_host: Vec<f32> = vec![0.0f32; 4];          // dummies: nr = 0 and ext = 0, so neither is read
        let bias_host: Vec<f32> = vec![0.0f32; 4];

        let (pool_k, pool_v, ring_k, ring_v) = (
            g.alloc(pool_k_host.len()).unwrap(), g.alloc(pool_v_host.len()).unwrap(),
            g.alloc(ring_k_host.len()).unwrap(), g.alloc(ring_v_host.len()).unwrap());
        let (table, qb, sinkb, rb, biasb, gateb, out) = (
            g.alloc(table_host.len() * 4).unwrap(), g.alloc(q_host.len() * 4).unwrap(),
            g.alloc(sink_host.len() * 4).unwrap(), g.alloc(r_host.len() * 4).unwrap(),
            g.alloc(bias_host.len() * 4).unwrap(), g.alloc(gate_host.len() * 4).unwrap(),
            g.alloc(n_out * 4).unwrap());
        g.put(&pool_k_host, &pool_k, 0).unwrap();
        g.put(&pool_v_host, &pool_v, 0).unwrap();
        g.put(&ring_k_host, &ring_k, 0).unwrap();
        g.put(&ring_v_host, &ring_v, 0).unwrap();
        g.put(&table_host, &table, 0).unwrap();
        g.put(&q_host, &qb, 0).unwrap();
        g.put(&sink_host, &sinkb, 0).unwrap();
        g.put(&gate_host, &gateb, 0).unwrap();
        g.put(&r_host, &rb, 0).unwrap();
        g.put(&bias_host, &biasb, 0).unwrap();

        g.ink_attn_prefill_paged(qb.addr(), rb.addr(), sinkb.addr(), gateb.addr(), pool_k.addr(), pool_v.addr(),
                                 ring_k.addr(), ring_v.addr(), table.addr(), biasb.addr(), out.addr(),
                                 pos, nt, nh, nkv, hd, nr, ext, page_size).unwrap();
        g.sync().unwrap();
        let got: Vec<f32> = g.get(&out, 0, n_out).unwrap();

        // The reference: query token t at position t attends keys 0..t; key i's K and V are 1.0 for i < page_size and
        // 2.0 after (which page it came from is what the addressing must get right). q is all ones, so the logit is
        // hd * kval / sqrt(hd). The softmax starts from the virtual sink (m = 0, l = 1, acc = 0) as the kernel does.
        let kval = |i: usize| if i < page_size { 1.0f32 } else { 2.0f32 };
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut want: Vec<f32> = vec![0.0f32; n_out];
        for t in 0..nt {
            let (mut m, mut l, mut acc) = (0.0f32, 1.0f32, 0.0f32);
            for i in 0..=(pos + t) {
                let logit = (hd as f32) * kval(i) * scale;
                let mn = m.max(logit);
                let c = (m - mn).exp();
                let e = (logit - mn).exp();
                l = l * c + e;
                acc = e * kval(i) + acc * c;
                m = mn;
            }
            want[t * nh * hd..(t + 1) * nh * hd].fill(acc / l * 0.5);
        }

        let worst = got.iter().zip(want.iter()).map(|(a, b)| (*a - *b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-4,
            "paged prefill output off by {worst}: got {:?}, want {:?} (nt {nt}, page_size {page_size})", &got, &want);
    }

    /// `norm_gate` with the quantize-to-int8 epilogue: the first kernel of the qwen35 attention layer, and the one
    /// that faulted first on the card, so it gets its own comparison against the reference math.
    #[test]
    fn norm_gate_matches_the_reference() {
        let g = match Gpu::new(0) { Ok(g) => g, Err(e) => { eprintln!("skipping: HIP unavailable: {e:#}"); return } };
        let (heads, n) = (4usize, 128usize);
        let mut st = 12345u32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 8) as f32 / 16777216.0 - 0.5 };
        let o: Vec<f32> = (0..heads * n).map(|_| rnd()).collect();
        let w: Vec<f32> = (0..n).map(|_| rnd() + 1.0).collect();
        let z: Vec<f32> = (0..heads * n).map(|_| rnd()).collect();
        let want: Vec<f32> = (0..heads).flat_map(|h| {
            let row = &o[h * n..(h + 1) * n];
            let ss: f32 = row.iter().map(|v| v * v).sum();
            let sc = 1.0 / (ss / n as f32 + 1e-6).sqrt();
            let silu = |v: f32| v / (1.0 + (-v).exp());
            (0..n).map(|i| row[i] * sc * w[i] * silu(z[h * n + i])).collect::<Vec<_>>()
        }).collect();
        let gx = g.alloc(4 * heads * n).unwrap();
        let gw = g.alloc(4 * n).unwrap();
        let gz = g.alloc(4 * heads * n).unwrap();
        let xq_bytes = heads * n + heads * n / 32 * 4;
        let gxq = g.alloc(xq_bytes).unwrap();
        let g: &dyn Backend = &g;
        g.put(&o, &gx, 0).unwrap();
        g.put(&w, &gw, 0).unwrap();
        g.put(&z, &gz, 0).unwrap();
        g.norm_gate(gx.addr(), gw.addr(), gz.addr(), n, heads, 1e-6).unwrap();
        g.sync().unwrap();
        eprintln!("plain norm_gate ok: {:?}", &g.get::<f32>(&gx, 0, 2).unwrap());
        g.put(&o, &gx, 0).unwrap();
        g.norm_gate_q(gx.addr(), gw.addr(), gz.addr(), n, heads, 1e-6, gxq.addr()).unwrap();
        g.sync().unwrap();
        let got: Vec<f32> = g.get(&gx, 0, heads * n).unwrap();
        let worst = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 2e-5, "max |diff| = {worst}");
    }

    /// `gemm_dense` against a CPU product, both tile regimes: the 16-position warp tile (`SM`) the small shapes take
    /// and the 32-position one, which is what the matrix-core path in `gemm_q` computes.
    #[test]
    fn gemm_dense_matches_cpu_in_both_tile_regimes() {
        let Ok(g) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        for (rows, n, cols) in [(128usize, 64usize, 64usize), (8192, 128, 64)] {
            let mut st = 7u32;
            let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
            let w: Vec<f32> = (0..rows * cols).map(|_| rnd()).collect();
            let x: Vec<f32> = (0..n * cols).map(|_| rnd()).collect();
            let mut want = vec![0f32; n * rows];
            for m in 0..n {
                for r in 0..rows {
                    let mut a = 0f32;
                    for k in 0..cols { a += x[m * cols + k] * w[r * cols + k]; }
                    want[m * rows + r] = a;
                }
            }
            let gw = g.alloc(4 * rows * cols).unwrap();
            let gx = g.alloc(4 * n * cols).unwrap();
            let gy = g.alloc(4 * n * rows).unwrap();
            let g: &dyn Backend = &g;
            g.put(&w, &gw, 0).unwrap();
            g.put(&x, &gx, 0).unwrap();
            let t = GpuTensor::new(GgmlType::F32, rows, cols, gw);
            g.gemm_dense(&t, n, gx.addr(), cols, gy.addr(), rows, 0).unwrap();
            g.sync().unwrap();
            let got: Vec<f32> = g.get(&gy, 0, n * rows).unwrap();
            // A batch step's flag picks no other kernel here, so it gives the same bits. The host masks the flag off
            // (`act & 3`), so this call stores over y. If the flag ever reached the kernel as `act` 8, the kernel would add
            // to the ones and the bit comparison below would fail.
            g.put(&vec![1f32; n * rows], &gy, 0).unwrap();
            g.gemm_dense(&t, n, gx.addr(), cols, gy.addr(), rows, crate::backend::BATCHED).unwrap();
            g.sync().unwrap();
            let batched: Vec<f32> = g.get(&gy, 0, n * rows).unwrap();
            assert!(got.iter().zip(&batched).all(|(a, b)| a.to_bits() == b.to_bits()), "rows {rows}: BATCHED changed the result");
            let mut worst = 0f32;
            let mut at = 0;
            for i in 0..n * rows {
                let d = (got[i] - want[i]).abs();
                if d > worst { worst = d; at = i; }
            }
            // f32 products summed over 64 terms: a few ulps either way, and f16 inputs quantize harder, so compare by
            // relative error against the magnitude of the row's terms.
            assert!(worst < 1e-2 * cols as f32, "rows {rows}: max |diff| = {worst} at {at} (got {}, want {})", got[at], want[at]);
        }
    }

    /// MXFP8 bytes with E8M0 scales 2^-15 to 2^-11 and every E4M3 code but the NaNs.
    fn random_mxfp8(rows: usize, cols: usize, seed: u32) -> Vec<u8> {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut rnd = move || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s >> 8 };
        (0..rows * cols / 32 * 33).map(|i| if i % 33 == 0 { 112 + (rnd() % 5) as u8 } else { (rnd() % 127) as u8 | ((rnd() & 1) as u8) << 7 }).collect()
    }

    /// `gemmf8_mxfp8` and `gemmf8s_mxfp8` (`STRATA_HIP_FP8_GEMM=1`, forced here) against a host product with x rounded to
    /// the nearest E4M3 (ties to the even code) under a power of two a row: both tile regimes, partial tiles, strides, the
    /// three activations and a `SAME_X` call. The distance to the f16 route is what the rounding of x costs.
    #[test]
    fn mxfp8_gemm_on_e4m3_x_matches_host() {
        let Ok(mut g) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        if !g.wmma_gemm() || !g.fns.contains_key("gemmf8_mxfp8") { eprintln!("skipping: no E4M3 matrix cores"); return }
        let codes: Vec<f64> = (0..127u8).map(|q| { let (e, m) = (q >> 3, (q & 7) as f64); if e == 0 { m / 512.0 } else { (1.0 + m / 8.0) * 2f64.powi(e as i32 - 7) } }).collect();
        let round = |v: f64| {
            let i = codes.partition_point(|&c| c < v.abs()).clamp(1, 126);
            let (lo, hi) = (v.abs() - codes[i - 1], codes[i] - v.abs());
            let q = if lo < hi || lo == hi && (i - 1) % 2 == 0 { codes[i - 1] } else { codes[i] };
            q.copysign(v)
        };
        for (i, (rows, cols, n)) in [(136usize, 384usize, 300usize), (72, 3072, 33), (24, 3072, 20), (3072, 768, 130), (9216, 320, 129), (512, 3072, 257)].into_iter().enumerate() {
            let w = random_mxfp8(rows, cols, 5 + i as u32);
            let mut wf = vec![0f32; rows * cols];
            crate::quant::dequant_row(GgmlType::MXFP8, &w, &mut wf);
            let (xs, ys) = (cols + 4, rows + 8);
            let mut st = 99 + i as u32;
            let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
            // Rows of different sizes, values over about 20 octaves (into E4M3's subnormals and below), one row of zeros.
            let x: Vec<f32> = (0..n * xs).map(|k| if k / xs == 1 { 0.0 } else { let a = rnd(); let b = rnd(); a * (b * 28.0 - 6.0 + (k / xs % 7) as f32).exp2().min(300.0) }).collect();
            let xr: Vec<f64> = x.chunks(xs).flat_map(|r| {
                let m = r[..cols].iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
                let k = if m > 0.0 { 7 - m.log2().floor() as i32 } else { 0 };
                r[..cols].iter().map(|&v| round(v as f64 * 2f64.powi(k)) * 2f64.powi(-k)).collect::<Vec<_>>()
            }).collect();
            let want: Vec<f64> = xr.par_chunks(cols).flat_map_iter(|r| wf.chunks(cols).map(|w| w.iter().zip(r).map(|(a, b)| *a as f64 * b).sum::<f64>()).collect::<Vec<_>>()).collect();
            let up = |b: &[u8]| { let d = g.alloc(b.len()).unwrap(); g.htod(b, &d, 0).unwrap(); d };
            let t = GpuTensor::new(GgmlType::MXFP8, rows, cols, up(&w)).with_scale(0.5);
            let gx = g.alloc(4 * x.len()).unwrap();
            let gy = g.alloc(4 * n * ys).unwrap();
            g.fp8_gemm = true;
            let b: &dyn Backend = &g;
            b.put(&x, &gx, 0).unwrap();
            let y0: Vec<f32> = (0..n * ys).map(|k| (k % 17) as f32 * 0.25 - 2.0).collect();
            let run = |act: i32| -> Vec<f32> {
                b.put(&y0, &gy, 0).unwrap();
                b.gemm_dense(&t, n, gx.addr(), xs, gy.addr(), ys, act).unwrap();
                b.sync().unwrap();
                b.get(&gy, 0, n * ys).unwrap()
            };
            let dist = |got: &[f32], f: &dyn Fn(f64, f64) -> f64| {
                let (mut num, mut den) = (0f64, 0f64);
                for r in 0..n { for c in 0..ys {
                    let (v, o) = (got[r * ys + c] as f64, y0[r * ys + c] as f64);
                    if c >= rows { assert_eq!(v, o, "a value past the rows was written"); continue; }
                    let t = f(want[r * rows + c] * 0.5, o);
                    (num, den) = (num + (v - t).powi(2), den + t.powi(2));
                } }
                (num / den).sqrt()
            };
            let stored = run(0);
            let e = [dist(&stored, &|p, _| p), dist(&run(1), &|p, o| p * o / (1.0 + (-o).exp())), dist(&run(2), &|p, o| p + o)];
            assert_eq!(stored, run(SAME_X), "{rows} x {cols}, {n}: SAME_X");
            g.fp8_gemm = false;
            let b: &dyn Backend = &g;
            b.gemm_dense(&t, n, gx.addr(), xs, gy.addr(), ys, 0).unwrap();
            b.sync().unwrap();
            let exact: Vec<f32> = b.get(&gy, 0, n * ys).unwrap();
            eprintln!("E4M3 x, {rows} x {cols}, {n} positions: rel err {:.1e} / {:.1e} / {:.1e} (store, SwiGLU, add); f16 x is {:.1e} off", e[0], e[1], e[2], dist(&exact, &|p, _| p));
            assert!(e.iter().all(|&e| e < 1e-6), "{rows} x {cols}, {n}: {e:?}");
        }
    }

    /// Time of one-token GEMVs (and `gemvn` of 2 to 4) and of prompt GEMMs of NemoChonk's dense shapes: BF16, Q8_0 and MXFP8.
    #[test]
    #[ignore]
    fn bench_mxfp8_dense() {
        let Ok(mut g) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        g.margin.store(3 << 30, std::sync::atomic::Ordering::Relaxed);
        let time = |g: &Gpu, f: &dyn Fn()| {
            let t = std::time::Instant::now();
            while t.elapsed().as_millis() < 100 { for _ in 0..4 { f(); } g.sync().unwrap(); }
            let (t, mut n) = (std::time::Instant::now(), 0);
            while t.elapsed().as_millis() < 200 { for _ in 0..20 { f(); } n += 20; g.sync().unwrap(); }
            t.elapsed().as_secs_f64() / n as f64
        };
        // One piece of random blocks repeated: the kernels' time does not depend on the values.
        let load = |g: &Gpu, ty: GgmlType, rows: usize, cols: usize| {
            let part = 8.min(rows);
            let bytes: Vec<u8> = match ty {
                GgmlType::MXFP8 => random_mxfp8(part, cols, 3),
                GgmlType::BF16 => (0..part * cols).flat_map(|i| half::bf16::from_f32((i * 37 % 101) as f32 / 50.0 - 1.0).to_le_bytes()).collect(),
                _ => (0..part * ty.row_bytes(cols as u64)).map(|i| if i % 34 == 1 { 0x20 } else { (i * 37 % 101) as u8 }).collect(),
            };
            let b = g.alloc(bytes.len() / part * rows).unwrap();
            for r in (0..rows).step_by(1024 * part) { g.htod(&bytes.repeat(1024.min((rows - r) / part)), &b, bytes.len() / part * r).unwrap(); }
            GpuTensor::new(ty, rows, cols, b)
        };
        eprintln!("{:<8} {:>6} x {:<5} {:>9} {:>8}   gemvn of 2 / 3 / 4 inputs", "GEMV", "rows", "cols", "us", "GB/s");
        for (rows, cols) in [(9216, 3072), (4096, 3072), (3072, 4096), (12288, 3072), (262144, 3072), (3072, 6144), (3072, 768), (768, 3072), (512, 3072), (72, 3072), (24, 3072)] {
            for ty in [GgmlType::BF16, GgmlType::Q8_0, GgmlType::MXFP8] {
                // Copies of 400 MB in all, one after the other: each launch then reads VRAM, as a decode step does. The same
                // matrix again would come from the card's 64 MB cache.
                let all = load(&g, ty, rows * (400_000_000 / (ty.row_bytes(cols as u64) * rows)).max(1), cols);
                let next = std::cell::Cell::new(0);
                let w = || {
                    let i = next.replace((next.get() + 1) % (all.rows / rows));
                    let mut w = all.clone();
                    w.rows = rows;
                    w.ptr += (i * w.bytes()) as u64;
                    w
                };
                let (x, y) = (g.alloc(16 * cols).unwrap(), g.alloc(16 * rows).unwrap());
                (&g as &dyn Backend).put(&vec![0.5f32; 4 * cols], &x, 0).unwrap();
                let t = time(&g, &|| g.gemv(&w(), x.addr(), y.addr()).unwrap());
                let n: Vec<String> = (2..=4).map(|nt| format!("{:.2}", 1e6 * time(&g, &|| g.gemvn(&w(), x.addr(), cols, y.addr(), rows, nt).unwrap()))).collect();
                eprintln!("{:<8} {rows:>6} x {cols:<5} {:>9.2} {:>8.1}   {}", ty.name(), 1e6 * t, w().bytes() as f64 / t / 1e9, n.join(" / "));
            }
        }
        eprintln!("GEMM of 2048 positions, ms: BF16 / Q8_0 (int8 x) / MXFP8 / MXFP8 on E4M3 x");
        for (rows, cols) in [(9216, 3072), (4096, 3072), (3072, 4096), (3072, 768), (768, 3072), (72, 3072)] {
            let n = 2048;
            let (x, y) = (g.alloc(4 * n * cols).unwrap(), g.alloc(4 * n * rows).unwrap());
            (&g as &dyn Backend).put(&vec![0.5f32; n * cols], &x, 0).unwrap();
            let mut t = vec![];
            for (ty, f8) in [(GgmlType::BF16, false), (GgmlType::Q8_0, false), (GgmlType::MXFP8, false), (GgmlType::MXFP8, true)] {
                let w = load(&g, ty, rows, cols);
                g.fp8_gemm = f8 && g.fns.contains_key("gemmf8_mxfp8");
                t.push(format!("{:.3}", 1e3 * time(&g, &|| g.gemm_dense(&w, n, x.addr(), cols, y.addr(), rows, 0).unwrap())));
            }
            eprintln!("{rows:>6} x {cols:<5} {}", t.join(" / "));
        }
    }

    /// The q8_0 cache row layout shared by the quantized-KV tests: `hd` int8 values plus one f16 scale per 32
    /// values, quantized like `kv_put`: d = max|x|/127 per block, value round(x/d).
    fn q8_rows(vals: &[f32], hd: usize) -> Vec<u16> {
        let words = hd / 2 + hd / 32;
        let mut c = vec![0u16; vals.len() / hd * words];
        for (r, row) in vals.chunks(hd).enumerate() {
            for b in 0..hd / 32 {
                let blk = &row[b * 32..b * 32 + 32];
                let d = blk.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
                c[r * words + hd / 2 + b] = half::f16::from_f32(d).to_bits();
                for (i, &x) in blk.iter().enumerate() {
                    let q = if d == 0.0 { 0i8 } else { (x / d).round().clamp(-127.0, 127.0) as i8 };
                    let v = b * 32 + i;
                    c[r * words + v / 2] |= (q as u8 as u16) << ((v & 1) * 8);
                }
            }
        }
        c
    }

    /// The value `ldkv1_at` puts back on a q8_0 row: f16 of the int8 times the block scale.
    fn q8_at(c: &[u16], row: usize, w: usize, hd: usize) -> f32 {
        let words = hd / 2 + hd / 32;
        let byte = ((c[row * words + w / 2] >> ((w & 1) * 8)) as u8) as i8;
        half::f16::from_f32(byte as f32 * half::f16::from_bits(c[row * words + hd / 2 + w / 32]).to_f32()).to_f32()
    }

    /// `attn_prefill_t` end to end (score product, causal softmax, P·V, the epilogue) against a CPU reference, at
    /// head_dim 128 with three query tiles and five key tiles and at head_dim 256 (the HIP build's 16-key tiles).
    /// A wrong lane/lane-staging mapping, a lost half of a fragment or a missing key shows up as a large per-element
    /// difference on a specific query or head — which is how the transposed-V bug below was found — rather than as
    /// the near-tie token flip a parity run sees.
    #[test]
    fn attn_prefill_matches_cpu() {
        use half::f16;
        let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        let g: &dyn Backend = &gpu;
        let (nh, nkv) = (4usize, 2usize);
        let (km, vm) = (gpu.kv_k_mode, gpu.kv_v_mode);
        if km > 1 || vm > 1 { eprintln!("skipping: attn_prefill parity covers f16 and q8 caches"); return; }
        for (hd, t) in [(128usize, 130usize), (256, 70)] {
            let scale = 1.0 / (hd as f32).sqrt();
            let mut st = 99u32;
            let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
            let q: Vec<f32> = (0..t * nh * hd).map(|_| rnd()).collect();
            let kvals: Vec<f32> = (0..t * nkv * hd).map(|_| rnd()).collect();
            let vvals: Vec<f32> = (0..t * nkv * hd).map(|_| rnd()).collect();
            let kh: Vec<u16> = if km == 1 { q8_rows(&kvals, hd) } else { kvals.iter().map(|x| f16::from_f32(*x).to_bits()).collect() };
            let vh: Vec<u16> = if vm == 1 { q8_rows(&vvals, hd) } else { vvals.iter().map(|x| f16::from_f32(*x).to_bits()).collect() };
            let half = |h: u16| f16::from_bits(h).to_f32();
            let kref = |j: usize, kvh: usize, d: usize| if km == 1 { q8_at(&kh, j * nkv + kvh, d, hd) } else { half(kh[(j * nkv + kvh) * hd + d]) };
            let vref = |j: usize, kvh: usize, d: usize| if vm == 1 { q8_at(&vh, j * nkv + kvh, d, hd) } else { half(vh[(j * nkv + kvh) * hd + d]) };
            // Reference: the kernel scales Q before rounding it to f16, sums in f32, rounds the weights to f16 to
            // feed P·V, and divides by the row sum at the end (`out = o * inv` with `inv = sc / den`).
            let mut want = vec![0f32; t * nh * hd];
            for h in 0..nh {
                let kvh = h / (nh / nkv);
                for ti in 0..t {
                    let mut sc = vec![0f32; ti + 1];
                    for (j, s) in sc.iter_mut().enumerate() {
                        let mut a = 0f32;
                        for d in 0..hd {
                            a += half(f16::from_f32(q[ti * nh * hd + h * hd + d] * scale).to_bits())
                                * kref(j, kvh, d);
                        }
                        *s = a;
                    }
                    let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let e: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let den: f32 = e.iter().sum();
                    for d in 0..hd {
                        let mut a = 0f32;
                        for (j, w) in e.iter().enumerate() {
                            a += half(f16::from_f32(w / den).to_bits()) * vref(j, kvh, d);
                        }
                        want[ti * nh * hd + h * hd + d] = a;
                    }
                }
            }
            let gq = g.alloc(4 * q.len()).unwrap();
            let gk = g.alloc(2 * kh.len()).unwrap();
            let gv = g.alloc(2 * vh.len()).unwrap();
            let go = g.alloc(4 * q.len()).unwrap();
            let gs = g.alloc(4).unwrap();
            g.put(&q, &gq, 0).unwrap();
            g.put(&kh, &gk, 0).unwrap();
            g.put(&vh, &gv, 0).unwrap();
            g.put(&[0i32], &gs, 0).unwrap();
            g.attn_prefill_m(gq.addr(), gk.addr(), gv.addr(), 0, go.addr(), gs.addr(), t, nh, nkv, hd, scale, 0, 0, 0, 0).unwrap();
            g.sync().unwrap();
            let got: Vec<f32> = g.get(&go, 0, q.len()).unwrap();
            let mut worst = 0f32;
            let (mut at, mut gv_) = (0, 0f32);
            for i in 0..q.len() {
                let d = (got[i] - want[i]).abs();
                if d > worst { worst = d; at = i; gv_ = got[i]; }
            }
            eprintln!("hd {hd} T {t}: max |diff| = {worst:e} at {at} (row {}, head {}, d {}): got {gv_} want {}",
                      at / (nh * hd), (at / hd) % nh, at % hd, want[at]);
            assert!(worst < if km == 0 && vm == 0 { 5e-3 } else { 5e-2 }, "hd {hd}: max |diff| = {worst} at {at}");
        }
    }

    /// MLA prompt attention (`mla_attn` with several queries: `mla_attn_wmma` on WMMA cards) against an f64 reference
    /// at GigaChat 4's shape (32 heads, rows of 576 = 512 latent + 64 rope, V the first 512): all positions up to the
    /// query, a selected key list, split queries with a scale (`mla_prompt`'s form), and few queries, which split the
    /// keys and go through `mla_combine`.
    #[test]
    fn mla_attn_prompt_matches_cpu() {
        use half::f16;
        let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        let g: &dyn Backend = &gpu;
        let (nh, hd, vd) = (32usize, 576usize, 512usize);
        let mut st = 7u32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
        let nk = 700;
        let kc: Vec<u16> = (0..nk * hd).map(|_| f16::from_f32(rnd()).to_bits()).collect();
        let half = |h: u16| f16::from_bits(h).to_f32() as f64;
        // (queries, selected keys a query or 0 for all up to it, split queries)
        for (nt, sel, split) in [(40usize, 0usize, false), (40, 300, false), (37, 0, true), (3, 0, true), (2, 500, false)] {
            let base = nk - nt;
            let qsc = if split { 0.07f32 } else { 1.0 };
            let qf: Vec<f32> = (0..nt * nh * hd).map(|_| rnd() * if split { 1.0 } else { 0.07 }).collect();
            let (idx, cnt): (Vec<u32>, Vec<i32>) = if sel > 0 {
                let mut idx = vec![0u32; nt * sel];
                for t in 0..nt { for j in 0..sel { idx[t * sel + j] = ((j * 7 + t * 13) % (base + t + 1)) as u32; } }
                (idx, vec![sel as i32; nt])
            } else { (vec![], (0..nt).map(|t| (base + t + 1) as i32).collect()) };
            let mut want = vec![0f64; nt * nh * vd];
            for t in 0..nt {
                let keys: Vec<usize> = (0..cnt[t] as usize).map(|j| if sel > 0 { idx[t * sel + j] as usize } else { j }).collect();
                for h in 0..nh {
                    let qr = &qf[(t * nh + h) * hd..][..hd];
                    let qh: Vec<f64> = qr.iter().map(|&v| f16::from_f32(v * qsc).to_f32() as f64).collect();
                    let s: Vec<f64> = keys.iter().map(|&k| (0..hd).map(|d| qh[d] * half(kc[k * hd + d])).sum()).collect();
                    let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
                    let den: f64 = e.iter().sum();
                    for d in 0..vd {
                        want[(t * nh + h) * vd + d] = keys.iter().zip(&e).map(|(&k, w)| w * half(kc[k * hd + d])).sum::<f64>() / den;
                    }
                }
            }
            // Split form: the first vd dims a (query, head) in q, rows vd apart; the rest from the start of a qp row, rows
            // qps = hd apart (`mla_prompt` points qp at the rope part of its query rows).
            let (qbuf, qpbuf): (Vec<f32>, Vec<f32>) = if split {
                (qf.chunks_exact(hd).flat_map(|r| r[..vd].to_vec()).collect(), qf.chunks_exact(hd).flat_map(|r| { let mut v = r[vd..].to_vec(); v.resize(hd, 0.0); v }).collect())
            } else { (qf.clone(), vec![]) };
            let gq = g.alloc(4 * qbuf.len()).unwrap();
            let gqp = g.alloc(4 * qpbuf.len().max(1)).unwrap();
            let gk = g.alloc(2 * kc.len()).unwrap();
            let gi = g.alloc(4 * idx.len().max(1)).unwrap();
            let gc = g.alloc(4 * nt).unwrap();
            let go = g.alloc(4 * want.len()).unwrap();
            g.put(&qbuf, &gq, 0).unwrap();
            if split { g.put(&qpbuf, &gqp, 0).unwrap(); }
            g.put(&kc, &gk, 0).unwrap();
            if sel > 0 { g.put(&idx, &gi, 0).unwrap(); }
            g.put(&cnt, &gc, 0).unwrap();
            let (qp, qps) = if split { (gqp.addr(), hd) } else { (0, 0) };
            g.mla_attn(gq.addr(), gk.addr(), if sel > 0 { gi.addr() } else { 0 }, gc.addr(), go.addr(), nt, nh, hd, vd, sel,
                       *cnt.iter().max().unwrap() as usize, qp, qps, qsc).unwrap();
            g.sync().unwrap();
            let got: Vec<f32> = g.get(&go, 0, want.len()).unwrap();
            let scale = want.iter().fold(0f64, |a, &v| a.max(v.abs()));
            let worst = got.iter().zip(&want).map(|(&a, &b)| (a as f64 - b).abs()).fold(0f64, f64::max);
            eprintln!("nt {nt} sel {sel} split {split}: max |diff| {worst:e} of max |want| {scale:e}");
            assert!(worst < 1e-3, "nt {nt} sel {sel} split {split}: max |diff| {worst} (max |want| {scale})");
        }
    }

    /// The vision-encoder kernels against the CPU encoder's maths: layer norm, bias with SiLU, the Qwen3-VL RoPE and the
    /// unmasked attention, on a 10x8-patch grid (2x2 merge blocks, 80 tokens: three key tiles, the last partial) with 5 heads of 72.
    #[test]
    fn vit_ops_match_cpu() {
        let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        let g: &dyn Backend = &gpu;
        let (mx, my, m, nh, hd) = (5usize, 4usize, 2usize, 5usize, 72usize);
        let n = mx * my * m * m;
        let mut st = 5u32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
        let put = |v: &[f32]| { let b = g.alloc(4 * v.len()).unwrap(); g.put(v, &b, 0).unwrap(); b };
        let close = |name: &str, got: &[f32], want: &[f64], tol: f64| {
            let scale = want.iter().fold(0f64, |a, w| a.max(w.abs()));
            let worst = got.iter().zip(want).fold(0f64, |a, (g, w)| a.max((*g as f64 - w).abs()));
            eprintln!("{name}: max |diff| {worst:e} of {scale:e}");
            assert!(worst <= tol * scale.max(1.0), "{name}: max |diff| {worst} of {scale}");
        };
        // layer norm
        let (rows, d) = (7usize, 1152usize);
        let x: Vec<f32> = (0..rows * d).map(|_| 3.0 * rnd() + 0.5).collect();
        let (w, b): (Vec<f32>, Vec<f32>) = ((0..d).map(|_| 1.0 + rnd()).collect(), (0..d).map(|_| rnd()).collect());
        let (gx, gw, gb, go) = (put(&x), put(&w), put(&b), g.alloc(4 * rows * d).unwrap());
        g.vit_norm(gx.addr(), go.addr(), gw.addr(), gb.addr(), rows, d, 1e-6).unwrap();
        g.sync().unwrap();
        let want: Vec<f64> = (0..rows * d).map(|i| {
            let r = &x[i / d * d..i / d * d + d];
            let mean = r.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
            let var = r.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / d as f64;
            (x[i] as f64 - mean) / (var + 1e-6).sqrt() * w[i % d] as f64 + b[i % d] as f64
        }).collect();
        close("vit_norm", &g.get::<f32>(&go, 0, rows * d).unwrap(), &want, 1e-5);
        // bias + SiLU, rows 300 floats apart over 260 columns
        let (rows, stride, cols) = (5usize, 300usize, 260usize);
        let y: Vec<f32> = (0..rows * stride).map(|_| 4.0 * rnd()).collect();
        let bias: Vec<f32> = (0..cols).map(|_| rnd()).collect();
        let (gy, gbias) = (put(&y), put(&bias));
        g.vit_bias(gy.addr(), stride, gbias.addr(), rows, cols, 4).unwrap();
        g.sync().unwrap();
        let got: Vec<f32> = g.get(&gy, 0, rows * stride).unwrap();
        let want: Vec<f64> = (0..rows * stride).map(|i| {
            let (r, c) = (i / stride, i % stride);
            if c >= cols { return y[i] as f64 }
            let v = (y[r * stride + c] + bias[c]) as f64;
            v / (1.0 + (-v).exp())
        }).collect();
        close("vit_bias silu", &got, &want, 1e-5);
        // RoPE
        let x: Vec<f32> = (0..n * nh * hd).map(|_| 2.0 * rnd()).collect();
        let gx = put(&x);
        g.vit_rope(gx.addr(), n, nh, hd, m, mx, 10000.0).unwrap();
        g.sync().unwrap();
        let mut want = x.clone();
        for t in 0..n {
            let (dx, dy, blk) = (t % m, (t / m) % m, t / (m * m));
            let (px, py) = ((blk % mx) * m + dx, (blk / mx) * m + dy);
            for h in 0..nh { let o = (t * nh + h) * hd; crate::ops::rope_vision(&mut want[o..o + hd], py as i32, px as i32, 10000.0); }
        }
        close("vit_rope", &g.get::<f32>(&gx, 0, n * nh * hd).unwrap(), &want.iter().map(|&v| v as f64).collect::<Vec<_>>(), 1e-4);
        // attention
        let sz = n * nh * hd;
        let (q, k, v): (Vec<f32>, Vec<f32>, Vec<f32>) = ((0..sz).map(|_| rnd()).collect(), (0..sz).map(|_| rnd()).collect(), (0..sz).map(|_| rnd()).collect());
        let (gq, gk, gv, go) = (put(&q), put(&k), put(&v), g.alloc(4 * sz).unwrap());
        let scale = 1.0 / (hd as f32).sqrt();
        g.vit_attn(gq.addr(), gk.addr(), gv.addr(), go.addr(), n, nh, hd, scale).unwrap();
        g.sync().unwrap();
        let mut want = vec![0f64; sz];
        for h in 0..nh {
            for i in 0..n {
                let s: Vec<f64> = (0..n).map(|j| (0..hd).map(|d| q[(i * nh + h) * hd + d] as f64 * k[(j * nh + h) * hd + d] as f64).sum::<f64>() * scale as f64).collect();
                let mx_ = s.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = s.iter().map(|x| (x - mx_).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..hd { want[(i * nh + h) * hd + d] = (0..n).map(|j| e[j] / z * v[(j * nh + h) * hd + d] as f64).sum(); }
            }
        }
        close("vit_attn", &g.get::<f32>(&go, 0, sz).unwrap(), &want, 1e-4);
    }

    /// Lightning-indexer scores (64 heads of 128) against an f64 reference: a prompt (`idx_score`, or `idx_score_wmma`
    /// with f16 products under `STRATA_IDX_WMMA=1`) with partial query and key tiles, and two decode queries
    /// (`idx_score_dec`). Only the scores
    /// a query reads are compared: keys up to its own position.
    #[test]
    fn idx_score_matches_cpu() {
        let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        let g: &dyn Backend = &gpu;
        let (nh, hd) = (64usize, 128usize);
        let mut st = 11u32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
        for (nt, nk, tol) in [(70usize, 300usize, if gpu.idx_wmma { 3e-3f64 } else { 1e-5 }), (2, 333, 1e-5)] {
            let q: Vec<f32> = (0..nt * nh * hd).map(|_| 2.0 * rnd()).collect();
            let w: Vec<f32> = (0..nt * nh).map(|_| rnd() / 8.0).collect();
            let k: Vec<f32> = (0..nk * hd).map(|_| 2.0 * rnd()).collect();
            let (gq, gw, gk, go) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * w.len()).unwrap(), g.alloc(4 * k.len()).unwrap(), g.alloc(4 * nt * nk).unwrap());
            g.put(&q, &gq, 0).unwrap();
            g.put(&w, &gw, 0).unwrap();
            g.put(&k, &gk, 0).unwrap();
            g.idx_score(gq.addr(), gw.addr(), gk.addr(), go.addr(), nt, nk, nh, hd).unwrap();
            g.sync().unwrap();
            let got: Vec<f32> = g.get(&go, 0, nt * nk).unwrap();
            let (mut worst, mut scale) = (0f64, 0f64);
            for t in 0..nt {
                for j in 0..=(nk - nt + t) {
                    let want: f64 = (0..nh).map(|h| {
                        let d: f64 = (0..hd).map(|i| q[(t * nh + h) * hd + i] as f64 * k[j * hd + i] as f64).sum();
                        d.max(0.0) * w[t * nh + h] as f64
                    }).sum();
                    scale = scale.max(want.abs());
                    worst = worst.max((got[t * nk + j] as f64 - want).abs());
                }
            }
            eprintln!("nt {nt} nk {nk}: max |diff| {worst:e} of max |score| {scale:e}");
            assert!(worst <= tol * scale, "nt {nt} nk {nk}: max |diff| {worst} of {scale}");
        }
    }

    /// `attn_prefill_t` with a QSA block mask, against the dense kernel run on the keys the mask keeps. The mask drops
    /// the same 4-key blocks for every row, so taking those keys (and the query rows at their positions) out of Q, K
    /// and V gives a dense problem whose causal rows see exactly what the masked rows see. Rows below the first
    /// dropped block see an unchanged set; rows past it see the kept keys only. The dropped blocks sit in odd 16-key
    /// tiles at head_dim 256 (the HIP build's tile depth), where the mask byte must be read relative to the tile.
    #[test]
    fn attn_prefill_mask_matches_dense_on_kept_keys() {
        use half::f16;
        let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        if gpu.kv_k_mode != 0 || gpu.kv_v_mode != 0 { eprintln!("skipping: the mask test stages f16-shaped KV rows"); return; }
        let g: &dyn Backend = &gpu;
        let (nh, nkv, t) = (4usize, 2usize, 200usize);
        // Blocks 8 (keys 32..35, an even 16-key tile), 13 (keys 52..55, odd tile k0 48) and 37 (keys 148..151, odd
        // tile k0 144, mask word 1).
        let drop = [8usize, 13, 37];
        let kept: Vec<usize> = (0..t).filter(|p| !drop.contains(&(p >> 2))).collect();
        let tc = kept.len();
        let mw = t.div_ceil(128) + 1;  // one spare word, so a wrong row stride shows
        let rows = t.div_ceil(64) * 64;  // the kernel reads mask rows for the query tile padding too
        let mut mask = vec![!0u32; rows * mw];
        for r in 0..rows {
            for &b in &drop { mask[r * mw + (b >> 5)] &= !(1u32 << (b & 31)); }
        }
        let mut fails = Vec::new();
        for hd in [128usize, 256] {
            let scale = 1.0 / (hd as f32).sqrt();
            let mut st = 7u32;
            let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
            let q: Vec<f32> = (0..t * nh * hd).map(|_| rnd()).collect();
            let kh: Vec<u16> = (0..t * nkv * hd).map(|_| f16::from_f32(rnd()).to_bits()).collect();
            let vh: Vec<u16> = (0..t * nkv * hd).map(|_| f16::from_f32(rnd()).to_bits()).collect();
            let pick = |src: &[u16], w: usize| -> Vec<u16> { kept.iter().flat_map(|&p| src[p * w..(p + 1) * w].iter().copied()).collect() };
            let qc: Vec<f32> = kept.iter().flat_map(|&p| q[p * nh * hd..(p + 1) * nh * hd].iter().copied()).collect();
            let (kc, vc) = (pick(&kh, nkv * hd), pick(&vh, nkv * hd));
            let run = |q: &[f32], k: &[u16], v: &[u16], n: usize, qm: &[u32]| -> Vec<f32> {
                let gq = g.alloc(4 * q.len()).unwrap();
                let gk = g.alloc(2 * k.len()).unwrap();
                let gv = g.alloc(2 * v.len()).unwrap();
                let go = g.alloc(4 * q.len()).unwrap();
                let gs = g.alloc(4).unwrap();
                let gm = g.alloc(4 * qm.len().max(1)).unwrap();
                g.put(q, &gq, 0).unwrap();
                g.put(k, &gk, 0).unwrap();
                g.put(v, &gv, 0).unwrap();
                g.put(&[0i32], &gs, 0).unwrap();
                let (qma, mwa) = if qm.is_empty() { (0, 0) } else { g.put(qm, &gm, 0).unwrap(); (gm.addr(), mw) };
                g.attn_prefill_m(gq.addr(), gk.addr(), gv.addr(), 0, go.addr(), gs.addr(), n, nh, nkv, hd, scale, qma, mwa, 0, 0).unwrap();
                g.sync().unwrap();
                g.get(&go, 0, q.len()).unwrap()
            };
            let dense = run(&q, &kh, &vh, t, &[]);
            let all = run(&q, &kh, &vh, t, &vec![!0u32; rows * mw]);
            let masked = run(&q, &kh, &vh, t, &mask);
            let want = run(&qc, &kc, &vc, tc, &[]);
            // An all-kept mask takes the same path as no mask: bitwise.
            let same = dense.iter().zip(&all).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            if same > 0 { fails.push(format!("hd {hd}: all-kept mask differs from qm = 0 in {same} values")); }
            let mut worst = 0f32;
            for (ci, &p) in kept.iter().enumerate() {
                let w = nh * hd;
                let d = masked[p * w..(p + 1) * w].iter().zip(&want[ci * w..(ci + 1) * w]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                worst = worst.max(d);
                if d > 5e-3 {
                    eprintln!("hd {hd} row {p} (16-key tile {}, sees {} dropped blocks): max |diff| = {d:e}", p / 16,
                              drop.iter().filter(|&&b| 4 * b <= p).count());
                }
            }
            eprintln!("hd {hd}: masked vs dense-on-kept-keys max |diff| = {worst:e}");
            if worst >= 5e-3 { fails.push(format!("hd {hd}: masked rows differ from the dense reference by {worst}")); }
        }
        assert!(fails.is_empty(), "{fails:?}");
    }

    /// The decode attention's two regimes on one set of inputs. `attn_decode_gqa` (from `ATT_GQA_MIN` on) reads each
    /// K/V row once for G query heads; `attn_decode` serves one head a block. Both are the same fp32 dots over the same
    /// rows, so the GQA output must match the one-head output to f32 noise at any depth; this test exists because the
    /// DFlash2 drafter (nh 32, nkv 8, G 4, hd 128) produced garbage above 2048 positions through the GQA path.
    #[test]
    fn attn_decode_gqa_matches_one_head_above_the_switch() {
        let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        let g: &dyn Backend = &gpu;
        let q8 = crate::cuda::kv_q8();
        let (nh, nkv, hd) = (32usize, 8usize, 128usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut st = 11u32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
        for &depth in &[1500usize, 2100, 5000] {
            let rows = depth + 8;
            let row_w = if q8 { hd * 17 / 32 } else { hd };
            let mk = |rnd: &mut dyn FnMut() -> f32| -> Vec<u16> {
                let mut v = vec![0u16; rows * nkv * row_w];
                for r in 0..rows * nkv {
                    if q8 {
                        for b in 0..hd / 32 {
                            v[r * row_w + hd / 2 + b] = half::f16::from_f32((rnd().abs() + 0.05) * 0.01).to_bits();
                            for i in 0..16 {
                                // Two signed bytes a word, the even element low: both halves of the layout.
                                let (lo, hi) = ((rnd() * 25.0) as i8 as u8, (rnd() * 25.0) as i8 as u8);
                                v[r * row_w + b * 16 + i] = lo as u16 | (hi as u16) << 8;
                            }
                        }
                    } else {
                        for d in 0..hd { v[r * row_w + d] = half::f16::from_f32(rnd() * 0.1).to_bits(); }
                    }
                }
                v
            };
            let kc = mk(&mut rnd);
            let vc = mk(&mut rnd);
            let pos = depth - 1;
            let mut outs = Vec::new();
            // One query for both regimes, so they differ only in the kernel.
            let q: Vec<f32> = (0..nh * hd).map(|_| rnd()).collect();
            for gq_min in [i32::MAX, 0] {
                let gq = g.alloc(4 * q.len()).unwrap();
                let gk = g.alloc(2 * kc.len()).unwrap();
                let gv = g.alloc(2 * vc.len()).unwrap();
                // One split covers every case: ATT_SPLITS_1 (16) below the switch and ATT_SPLITS (32) above it, so the
                // merge reads whatever the kernel wrote (a 16-split buffer under a 32-split merge reads as zeros).
                let ns = 32;
                let gp = g.alloc(4 * nh * ns * (hd + 2)).unwrap();
                let go = g.alloc(4 * q.len()).unwrap();
                let gs = g.alloc(8).unwrap();
                g.put(&q, &gq, 0).unwrap();
                g.put(&kc, &gk, 0).unwrap();
                g.put(&vc, &gv, 0).unwrap();
                g.put(&[pos as i32, 0], &gs, 0).unwrap();
                let zero = vec![0f32; nh * ns * (hd + 2)];
                g.put(&zero, &gp, 0).unwrap();
                g.attn_decode_gq(gq.addr(), gk.addr(), gv.addr(), 0, go.addr(), gp.addr(), gs.addr(), nh, nkv, hd, scale, gq_min, 1, 0, 0).unwrap();
                g.sync().unwrap();
                outs.push(g.get::<f32>(&go, 0, q.len()).unwrap());
            }
            let d = outs[0].iter().zip(&outs[1]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let mag = outs[0].iter().map(|v| v.abs()).fold(0f32, f32::max);
            eprintln!("depth {depth}: one-head vs gqa max |diff| = {d:e}, max |out| = {mag:e}");
            assert!(d < 1e-4 * mag.max(1.0), "depth {depth}: the two decode-attention regimes disagree: {d:e} against |out| {mag:e}");
        }
    }

    /// `attn_prefill_gather` on the device against an fp32 CPU reference computed from the same q8 cache words: the
    /// q8 dequant (`ldkv`'s M == 1: q * d rounded once to f16), fp32 dots over ascending dims and ascending cells, and
    /// the softmax's rescale. The gather's claim is exactly that order, so the gate is tight (1e-4, f32 noise). The
    /// masked tile path is run on the same inputs only to print the gap: it rounds q and the softmax weights to f16
    /// (its own masked and unmasked branches differ by the same amount), so bit-exact parity with it is not a
    /// property a plain-fp32 gather can have; see the line below.
    #[test]
    fn attn_prefill_gather_matches() {
        let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        // (heads, KV heads, positions before the chunk, output gate): the first chunk at G 12, the kernel's smallest
        // and largest query groups, and a later chunk (step 40, so dense rows count step + qi + 1) with the q gate.
        for (nh, nkv, step0, gated) in [(24, 2, 0, false), (16, 16, 0, false), (8, 4, 40, true), (32, 2, 40, true), (16, 2, 40, true)] {
            gather_case(&gpu, nh, nkv, step0, gated, false, 1.0, &[]);
        }
    }

    /// `attn_prefill_gather_wmma` (f16 or q8 K/V cache, f16 K, V and Q operands, f32 accumulation) against the same
    /// fp32 reference, every group the gather takes (1, 2, 4, 8, 12, 16; under 16 the WMMA tile has padding rows),
    /// with and without the gate, a first chunk and later ones (lists of 1 to 2052 cells, most no multiple of its
    /// 64-cell tile, and rows cut to 1, 63, 64, 65 and 2048 cells), and a q scaled by 40 so the softmax is peaked and
    /// not near uniform. The f16 rounding of q (2^-11 relative), of the softmax weights (same) and of the dequantized
    /// q8 K/V values bounds the error: outputs are weighted means of |v| <= 0.05, and 6e-6 is the largest error seen
    /// (7e-6 for the tile path, which rounds the same way). The gate of 5e-5 is 8 times that and still far below what
    /// a wrong index or a missed tail cell gives (1e-3 and up). Run under `STRATA_KV_Q8=1` for the q8 cache.
    #[test]
    fn attn_prefill_gather_wmma_matches() {
        let Ok(gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        if !gpu.arch.starts_with("gfx12") { eprintln!("skipping: needs gfx12"); return }
        if !(gpu.kv_k_mode == 0 && gpu.kv_v_mode == 0 || gpu.kv_k_mode == 1 && gpu.kv_v_mode == 1) {
            eprintln!("skipping: the test lays out f16 and q8 caches only"); return;
        }
        const CUT: &[usize] = &[1, 63, 64, 65, 2048];
        for (nh, nkv, step0, gated, qs, lens) in [(4, 4, 0, false, 1.0, &[][..]), (8, 4, 40, true, 1.0, &[]), (16, 4, 40, false, 1.0, &[]),
                                                  (32, 4, 0, true, 1.0, &[]), (24, 2, 0, false, 40.0, &[]), (48, 4, 40, true, 1.0, &[]),
                                                  (64, 4, 40, false, 1.0, &[]), (32, 4, 40, false, 40.0, &[]), (8, 4, 0, true, 40.0, &[]),
                                                  (16, 16, 2000, false, 40.0, &[]), (16, 4, 2600, true, 40.0, CUT), (48, 4, 2600, false, 1.0, CUT)] {
            gather_case(&gpu, nh, nkv, step0, gated, true, qs, lens);
        }
    }

    /// `lens`: when not empty, row r's cell list is cut to `lens[r % lens.len()]` cells (rows too short keep theirs). A
    /// cut can end inside a 4-cell block, which the tile path's mask cannot express, so its printed difference is large
    /// there; the assertion is against the fp32 reference on the same cells.
    #[allow(clippy::too_many_arguments)]
    fn gather_case(gpu: &Gpu, nh: usize, nkv: usize, step0: usize, gated: bool, wmma: bool, qscale: f32, lens: &[usize]) {
        let g: &dyn Backend = gpu;
        // The cache layout is the build's (f16 unless STRATA_KV_Q8 is set): the gather and the reference both read
        // it back through ldkv's matching branch.
        let q8 = crate::cuda::kv_q8();
        let (hd, t) = (256usize, 64usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut st = 7u32 + (nh * 131 + step0) as u32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
        let q: Vec<f32> = (0..t * nh * hd).map(|_| qscale * rnd()).collect();
        // The gate rows as prefill lays them out: per head hd query values, then hd gate values.
        let qg: Vec<f32> = if gated { (0..t * nh * 2 * hd).map(|_| 4.0 * rnd()).collect() } else { vec![] };
        let rows = (step0 + t) * nkv;
        let row_w = if q8 { hd * 17 / 32 } else { hd };
        let mut kc = vec![0u16; rows * row_w];
        let mut vc = vec![0u16; rows * row_w];
        for dst in [&mut kc, &mut vc] {
            for r in 0..rows {
                if q8 {
                    for b in 0..hd / 32 {
                        dst[r * row_w + hd / 2 + b] = half_q8((rnd().abs() + 0.05) * 0.01);
                        for i in 0..16 {
                            // Two signed bytes a word, the even element low: both halves of the layout.
                            let (lo, hi) = ((rnd() * 25.0) as i8 as u8, (rnd() * 25.0) as i8 as u8);
                            dst[r * row_w + b * 16 + i] = lo as u16 | (hi as u16) << 8;
                        }
                    }
                } else {
                    for d in 0..hd { dst[r * row_w + d] = half_q8(rnd() * 0.1); }
                }
            }
        }
        let h2 = |buf: &[u16], r: usize, kh: usize, d: usize| -> f32 {
            let row = (r * nkv + kh) * row_w;
            if q8 {
                let sc = half::f16::from_bits(buf[row + hd / 2 + d / 32]).to_f32();
                let w = buf[row + (d / 32) * 16 + ((d % 32) / 2)];
                let qv = if d & 1 == 0 { (w & 0xff) as i8 } else { (w >> 8) as i8 };
                half::f16::from_f32(qv as f32 * sc).to_f32()
            } else { half::f16::from_bits(buf[row + d]).to_f32() }
        };
        // Cell lists of row r (position step0 + r): whole 4-cell blocks (the mask's granularity), ascending, up to
        // sst's 2052 cells; block 0 stays so no row has an empty list (qsa_select never writes one).
        let sst = 1 + 2052 + 4;
        let mw = (step0 + t).div_ceil(128);  // one mask word a 32 blocks of 4 cells
        let mut sel = vec![0i32; t * sst];
        for r in 0..t {
            let p = (step0 + r) as i32;
            if r % 16 == 15 { sel[r * sst] = -1; continue; }  // a dense row (qsa_select's count -1)
            let cells: Vec<i32> = (0..=p / 4).filter(|&b| b == 0 || b % 5 != 0)
                .flat_map(|b| [4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3]).filter(|&c| c <= p).take(lens.get(r % lens.len().max(1)).copied().unwrap_or(2052)).collect();
            sel[r * sst] = cells.len() as i32;
            sel[r * sst + 1..r * sst + 1 + cells.len()].copy_from_slice(&cells);
        }
        // CPU reference: fp32 dots in the gather's order, then the online softmax's final normalization and the gate.
        let mut cpu = vec![0f32; q.len()];
        for r in 0..t {
            let dense = sel[r * sst] < 0;
            let n = if dense { step0 + r + 1 } else { sel[r * sst] as usize };
            let own: Vec<i32> = (0..=(step0 + r) as i32).collect();
            let cells: &[i32] = if dense { &own } else { &sel[r * sst + 1..r * sst + 1 + n] };
            for h in 0..nh {
                let kh = h / (nh / nkv);
                let qrow = &q[r * nh * hd + h * hd..r * nh * hd + (h + 1) * hd];
                let mut sc = vec![0f32; n];
                for (j, &c) in cells.iter().enumerate() {
                    let mut a = 0f32;
                    for d in 0..hd { a += qrow[d] * h2(&kc, c as usize, kh, d); }
                    sc[j] = a * scale;
                }
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = sc.iter().map(|&s| (s - mx).exp()).collect();
                let den: f32 = e.iter().sum();
                for d in 0..hd {
                    let mut a = 0f32;
                    for (j, &c) in cells.iter().enumerate() { a += e[j] * h2(&vc, c as usize, kh, d); }
                    let gate = if gated { 1.0 / (1.0 + (-qg[r * nh * 2 * hd + h * 2 * hd + hd + d]).exp()) } else { 1.0 };
                    cpu[r * nh * hd + h * hd + d] = a / den * gate;
                }
            }
        }
        let (gq, gk, gv) = (g.alloc(4 * q.len()).unwrap(), g.alloc(2 * kc.len()).unwrap(), g.alloc(2 * vc.len()).unwrap());
        let (go, gsel) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * sel.len()).unwrap());
        let gs = g.alloc(4).unwrap();
        let gg = g.alloc(4 * qg.len().max(1)).unwrap();
        g.put(&q, &gq, 0).unwrap();
        g.put(&kc, &gk, 0).unwrap();
        g.put(&vc, &gv, 0).unwrap();
        g.put(&sel, &gsel, 0).unwrap();
        g.put(&[step0 as i32], &gs, 0).unwrap();
        if gated { g.put(&qg, &gg, 0).unwrap(); }
        let qga = if gated { gg.addr() } else { 0 };
        gpu.attn_prefill_gather_with(wmma, gq.addr(), gk.addr(), gv.addr(), qga, go.addr(), gs.addr(), t, nh, nkv, hd, scale, gsel.addr(), sst).unwrap();
        g.sync().unwrap();
        let gather: Vec<f32> = g.get(&go, 0, q.len()).unwrap();
        // The same launch again must give the same bits (no race on the shared tiles).
        for _ in 0..3 {
            gpu.attn_prefill_gather_with(wmma, gq.addr(), gk.addr(), gv.addr(), qga, go.addr(), gs.addr(), t, nh, nkv, hd, scale, gsel.addr(), sst).unwrap();
            g.sync().unwrap();
            let again: Vec<f32> = g.get(&go, 0, q.len()).unwrap();
            let diff = gather.iter().zip(&again).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(diff, 0, "wmma {wmma} G {} step {step0}: a second launch changed {diff} of {} outputs", nh / nkv, q.len());
        }
        let rel = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        // The masked tile path on the same cells (mask bits for their 4-cell blocks), for the printed comparison.
        let mut mask = vec![0u32; t.next_multiple_of(64) * mw];
        for r in 0..t {
            if sel[r * sst] < 0 { for c in 0..=step0 + r { mask[r * mw + (c >> 7)] |= 1u32 << ((c >> 2) & 31); } continue; }
            for j in 0..sel[r * sst] as usize { let c = sel[r * sst + 1 + j] as usize; mask[r * mw + (c >> 7)] |= 1u32 << ((c >> 2) & 31); }
        }
        let (gm, gt) = (g.alloc(4 * mask.len()).unwrap(), g.alloc(4 * q.len()).unwrap());
        g.put(&mask, &gm, 0).unwrap();
        g.attn_prefill_m(gq.addr(), gk.addr(), gv.addr(), qga, gt.addr(), gs.addr(), t, nh, nkv, hd, scale, gm.addr(), mw, 0, 0).unwrap();
        g.sync().unwrap();
        let tile: Vec<f32> = g.get(&gt, 0, q.len()).unwrap();
        let (wg, wt) = (rel(&gather, &cpu), rel(&tile, &cpu));
        // The WMMA kernel runs on f16 and q8 caches; the other modes took the scalar kernel and its bound.
        let took_wmma = wmma && gpu.kv_k_mode <= 1 && gpu.kv_v_mode <= 1;
        eprintln!("wmma {took_wmma} qscale {qscale} lens {lens:?} G {} step {step0} gate {gated}: gather vs the fp32 reference: {:e}; the f16-rounded tile path vs it: {:e}; gather vs tile: {:e}",
                  nh / nkv, wg, wt, rel(&gather, &tile));
        assert!(wg < if took_wmma { 5e-5 } else { 1e-4 }, "wmma {wmma} G {} step {step0} gate {gated}: gather vs the fp32 reference: max |diff| = {wg} (the tile path is {wt})", nh / nkv);
    }

    fn half_q8(f: f32) -> u16 { half::f16::from_f32(f).to_bits() }

    /// The desktop's VRAM is found on the card the device runs on, through its PCI address, and through the VRAM
    /// size when no card has the address.
    #[test]
    fn recent_frees_count_a_second_back() {
        let f = RecentFrees::default();
        f.note(100);  // under the minimum: not kept
        f.note(2 << 20);
        f.note(3 << 20);
        let now = std::time::Instant::now();
        assert_eq!(f.sum_at(now), 5 << 20);
        assert_eq!(f.sum_at(now + std::time::Duration::from_millis(1500)), 0, "older than the window: dropped");
        assert_eq!(f.sum_at(now), 0, "dropped for good");
    }

    /// No look at the free VRAM: other tests and programs move it too.
    #[test]
    fn portions_hold_copies_across_their_edges_and_stage_many_leaves_readbacks_alone() {
        let g = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => { eprintln!("skipping: HIP unavailable: {e:#}"); return; }
        };
        let step = 4 << 20;
        let Some(r) = g.portions(24 << 20, step, false).unwrap() else { eprintln!("skipping: no memory in portions"); return };
        assert!(g.portions(step, step, true).unwrap().is_none(), "host memory");
        r.bind_to(9 << 20).unwrap();
        r.unbind_from(0).unwrap();
        assert_eq!(r.bound(), 0);
        r.bind_to(9 << 20).unwrap();
        assert_eq!(r.bound(), 12 << 20);
        r.bind_while(&mut |n| { assert_eq!(n, step); true }).unwrap();
        assert_eq!(r.bound(), 24 << 20);
        let buf = Buf::new(r.addr(), r.len(), r.clone());
        // Page-aligned host memory, registered as the experts' file pages are.
        let n = 23usize << 20;
        let mut host = vec![0u8; n + 4096];
        let at = host.as_ptr().align_offset(4096);
        for (i, w) in host[at..at + n].chunks_exact_mut(4).enumerate() { w.copy_from_slice(&(i as u32).wrapping_mul(2654435761).to_le_bytes()); }
        let src = &host[at..at + n];
        assert!(g.pin_host(src).unwrap());
        // Pieces of 1 MiB and a few bytes, in order: they merge into copies that cross the portions; the last out of order.
        let mut copies: Vec<(&[u8], u64)> = src.chunks((1 << 20) + 256).scan(0u64, |o, c| { let a = r.addr() + *o; *o += c.len() as u64; Some((c, a)) }).collect();
        copies.rotate_right(1);
        let small = g.alloc(20000).unwrap();
        for round in 0..3 {
            g.memset(&buf).unwrap();
            let before = g.main_mark().unwrap();
            let m = g.stage_many(&copies, before).unwrap();
            // Transfers past 16 KB on the kernels' stream while the copies run (`copy_words`).
            let mut back = vec![0u8; 20000];
            g.htod(&[round as u8 + 1; 20000], &small, 0).unwrap();
            g.dtoh(&small, 0, &mut back).unwrap();
            assert!(back.iter().all(|&b| b == round as u8 + 1));
            g.main_waits(m).unwrap();
            let mut got = vec![0u8; n];
            g.dtoh(&buf, 0, &mut got).unwrap();
            assert!(got == src, "round {round}");
        }
        // Within the range, across an edge.
        g.dtod(&buf, 3 << 20, &buf, 15 << 20, 2 << 20).unwrap();
        let mut got = vec![0u8; 2 << 20];
        g.dtoh(&buf, 15 << 20, &mut got).unwrap();
        assert!(got == src[3 << 20..5 << 20]);
        r.unbind_from(10 << 20).unwrap();
        assert_eq!(r.bound(), 12 << 20, "the first piece goes whole or not at all");
        r.bind_to(24 << 20).unwrap();
        let mut got = vec![0u8; 12 << 20];
        g.dtoh(&buf, 0, &mut got).unwrap();
        assert!(got == src[..12 << 20], "what stayed bound kept its bytes");
        g.unpin_host(src);
    }

    #[test]
    fn drm_free_finds_the_device_by_its_pci_address() {
        let g = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => { eprintln!("skipping: HIP unavailable: {e:#}"); return; }
        };
        let Some(bus) = g.pci.clone() else { eprintln!("skipping: no PCI address from the runtime"); return };
        let (mut free, mut total) = (0usize, 0usize);
        g.hip.check(unsafe { (g.hip.mem_get_info)(&mut free, &mut total) }, "hipMemGetInfo").unwrap();
        let drm = drm_free(total, Some(&bus)).unwrap_or_else(|| panic!("no amdgpu card at {bus} in /sys/class/drm"));
        eprintln!("{bus}: {:.2} GB free by the driver, {:.2} GB by HIP", drm as f64 / 1e9, free as f64 / 1e9);
        assert!(drm <= total);
        // The same card in another PCI function, which no card has: the size match finds the card.
        let other = format!("{}{}", &bus[..bus.len() - 1], if bus.ends_with('7') { '6' } else { '7' });
        let by_size = drm_free(total, Some(&other)).expect("the VRAM size finds the card when no card has the address");
        assert!(by_size.abs_diff(drm) < 256 << 20, "{other}: {by_size} free, {bus}: {drm}");
    }

    /// The generated source compiles for this device through hiprtc (the CUDA source with `STRATA_HIP` taken).
    #[test]
    fn hiprtc_compiles_the_kernels() {
        let Ok(rtc) = ffi::Rtc::get() else {
            eprintln!("skipping: no hiprtc");
            return;
        };
        let Ok(hip) = ffi::Hip::open() else {
            eprintln!("skipping: no HIP runtime");
            return;
        };
        let arch = hip.arch(0).unwrap();
        rtc.compile(&source(0, 0, true), "kernels.cu", &arch, &[]).expect("hiprtc compiles kernels.cu for the device");
    }

    /// The gfx11 (RDNA3) WMMA branch compiles, whatever card is present: its intrinsics, operand width and
    /// `STRATA_WMMA_ROW` layout differ from gfx12's. Numerics on gfx11 need an RDNA3 card to check.
    #[test]
    fn hiprtc_compiles_the_kernels_for_gfx11() {
        let Ok(rtc) = ffi::Rtc::get() else {
            eprintln!("skipping: no hiprtc");
            return;
        };
        rtc.compile(&source(0, 0, true), "kernels.cu", "gfx1100", &[]).expect("hiprtc compiles kernels.cu for gfx1100");
    }

    /// Inkling 2 mini expert GEMV shapes (gate/up IQ2_XS 2304x2304, down IQ4_NL 2304x1152, 8 experts a token),
    /// queued back to back, plus a dtod reference. `STRATA_BENCH_DEVICE` picks the card (default 0);
    /// `STRATA_RPW_MOE` / `STRATA_GEMV_BLOCK_MOE` apply as in serve.
    #[test]
    #[ignore]
    fn bench_moe_gemv_shapes() {
        let dev: usize = std::env::var("STRATA_BENCH_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let Ok(g) = Gpu::new(dev) else { eprintln!("skipping: no HIP device {dev}"); return };
        let b: &dyn Backend = &g;
        let mut st = 12345u32;
        let mut rnd = move || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 13) as u8 };
        let a = g.alloc(256 << 20).unwrap();
        let bb = g.alloc(256 << 20).unwrap();
        for _ in 0..3 { b.dtod(&a, 0, &bb, 0, 256 << 20).unwrap(); }
        g.sync().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..8 { b.dtod(&a, 0, &bb, 0, 256 << 20).unwrap(); }
        g.sync().unwrap();
        eprintln!("dtod reference: {:.1} GB/s", 2.0 * (256 << 20) as f64 * 8.0 / t.elapsed().as_secs_f64() / 1e9);
        let k = 8usize;
        for (ty, cols, experts) in [(GgmlType::IQ2XS, 2304usize, 16usize), (GgmlType::IQ2XS, 2304, 64),
                                    (GgmlType::IQ4NL, 1152, 16), (GgmlType::IQ4NL, 1152, 64)] {
            let (rows, launches) = (2304usize, 300usize);
            let stride = ty.row_bytes(cols as u64) * rows;
            let gw = g.alloc(stride * experts).unwrap();
            let bytes: Vec<u8> = (0..stride * experts).map(|_| rnd()).collect();
            b.htod(&bytes, &gw, 0).unwrap();
            let ids: Vec<i32> = (0..k).map(|i| ((i * 5 + 1) % experts) as i32).collect();
            let x: Vec<f32> = (0..k * cols).map(|_| (rnd() as f32) / 255.0 - 0.5).collect();
            let gi = g.alloc(4 * k).unwrap();
            let gx = g.alloc(4 * k * cols).unwrap();
            let gy = g.alloc(4 * k * rows).unwrap();
            b.put(&ids, &gi, 0).unwrap();
            b.put(&x, &gx, 0).unwrap();
            let go = || b.moe_gemv(ty, rows, cols, gw.addr(), stride, gi.addr(), k, gx.addr(), cols, k, gy.addr(), None, 0).unwrap();
            for _ in 0..10 { go(); }
            g.sync().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..launches { go(); }
            g.sync().unwrap();
            let secs = t.elapsed().as_secs_f64();
            eprintln!("moe_gemv {} {}x{} k={} experts={}: {:.0} us a launch, {:.1} GB/s effective",
                ty.name(), rows, cols, k, experts, 1e6 * secs / launches as f64,
                k as f64 * stride as f64 * launches as f64 / secs / 1e9);
        }
        let (rows, cols, launches) = (3072usize, 2304usize, 1000usize);
        let rb = GgmlType::IQ3S.row_bytes(cols as u64);
        let gw = g.alloc(rb * rows).unwrap();
        let bytes: Vec<u8> = (0..rb * rows).map(|_| rnd()).collect();
        b.htod(&bytes, &gw, 0).unwrap();
        let x: Vec<f32> = (0..cols).map(|_| (rnd() as f32) / 255.0 - 0.5).collect();
        let gx = g.alloc(4 * cols).unwrap();
        let gy = g.alloc(4 * rows).unwrap();
        b.put(&x, &gx, 0).unwrap();
        let w = GpuTensor::new(GgmlType::IQ3S, rows, cols, gw);
        for _ in 0..20 { b.gemv(&w, gx.addr(), gy.addr()).unwrap(); }
        g.sync().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..launches { b.gemv(&w, gx.addr(), gy.addr()).unwrap(); }
        g.sync().unwrap();
        let secs = t.elapsed().as_secs_f64();
        eprintln!("gemv IQ3_S {}x{}: {:.0} us a launch, {:.1} GB/s effective",
            rows, cols, 1e6 * secs / launches as f64, rows as f64 * rb as f64 * launches as f64 / secs / 1e9);
        for _ in 0..20 { b.rms_norm(gx.addr(), cols, gy.addr(), gy.addr(), cols, cols, 1, 1e-5).unwrap(); }
        g.sync().unwrap();
        let t = std::time::Instant::now();
        for _ in 0..launches { b.rms_norm(gx.addr(), cols, gy.addr(), gy.addr(), cols, cols, 1, 1e-5).unwrap(); }
        g.sync().unwrap();
        eprintln!("rms_norm n=2304 rows=1: {:.0} us a launch", 1e6 * t.elapsed().as_secs_f64() / launches as f64);
    }

    /// `ink_attn_128_g3` (selected by `ink_attn` for nh = 3 nkv with `STRATA_DS_ATTN_G3=1`, forced here) against a
    /// CPU copy of the chunked softmax and the merge combination (virtual sink logit 0; `gate` zero makes the
    /// sigmoid 0.5).
    #[test]
    fn ink_attn_decode_g3_matches_cpu() {
        use half::f16;
        let Ok(mut gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        gpu.flags.attn_g3 = true;
        let (km, vm) = (gpu.kv_k_mode, gpu.kv_v_mode);
        if km > 1 || vm > 1 { eprintln!("skipping: g3 does not run for KV modes K={km} V={vm}"); return; }
        let g: &dyn Backend = &gpu;
        let (nh, nkv, hd, nr, ext, rows) = (24usize, 8usize, 128usize, 8usize, 64usize, 300usize);
        let at = rows - 1;
        let chunks = rows.div_ceil(128);
        let mut st = 7u32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
        let q: Vec<f32> = (0..nh * hd).map(|_| rnd()).collect();
        let r: Vec<f32> = (0..nh * nr).map(|_| rnd() * 0.1).collect();
        let sink: Vec<f32> = (0..nh).map(|_| rnd()).collect();
        let gate = vec![0f32; nh * hd];
        let bias: Vec<f32> = (0..ext * nr).map(|_| rnd() * 0.2).collect();
        let kvals: Vec<f32> = (0..rows * nkv * hd).map(|_| rnd()).collect();
        let vvals: Vec<f32> = (0..rows * nkv * hd).map(|_| rnd()).collect();
        let half = |x: u16| f16::from_bits(x).to_f32();
        // The cache as the kernels see it: f16 rows, or q8 rows (see `q8_rows`).
        let kc = if km == 1 { q8_rows(&kvals, hd) } else { kvals.iter().map(|x| f16::from_f32(*x).to_bits()).collect() };
        let vc = if vm == 1 { q8_rows(&vvals, hd) } else { vvals.iter().map(|x| f16::from_f32(*x).to_bits()).collect() };
        let kref = |i: usize, kv: usize, d: usize| if km == 1 { q8_at(&kc, i * nkv + kv, d, hd) } else { half(kc[(i * nkv + kv) * hd + d]) };
        let vref = |i: usize, kv: usize, d: usize| if vm == 1 { q8_at(&vc, i * nkv + kv, d, hd) } else { half(vc[(i * nkv + kv) * hd + d]) };
        let scale = 1.0 / (hd as f32).sqrt();
        let mut want = vec![0f32; nh * hd];
        for h in 0..nh {
            let kv = h / (nh / nkv);
            let qs: Vec<f32> = (0..hd).map(|d| q[h * hd + d] * scale).collect();
            let mut parts: Vec<(f32, f32, Vec<f32>)> = vec![];
            for c in 0..chunks {
                let i0 = c * 128;
                let n = 128.min(rows - i0);
                let mut l = vec![-3.0e38f32; 128];
                for ii in 0..n {
                    let i = i0 + ii;
                    let mut d = 0f32;
                    for dd in 0..hd { d += qs[dd] * kref(i, kv, dd); }
                    let dist = at - i;
                    if dist < ext { for cc in 0..nr { d += r[h * nr + cc] * bias[dist * nr + cc]; } }
                    l[ii] = d - sink[h];
                }
                let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let p: Vec<f32> = l.iter().map(|x| (x - mx).exp()).collect();
                let z: f32 = p.iter().sum();
                let mut o = vec![0f32; hd];
                for ii in 0..n {
                    let i = i0 + ii;
                    for dd in 0..hd { o[dd] += p[ii] * vref(i, kv, dd); }
                }
                parts.push((mx, z, o));
            }
            let mxc = parts.iter().map(|x| x.0).fold(0f32, f32::max);
            let mut z = (-mxc).exp();
            let mut o = vec![0f32; hd];
            for (mx, zc, oc) in &parts {
                let e = (mx - mxc).exp();
                z += zc * e;
                for dd in 0..hd { o[dd] += oc[dd] * e; }
            }
            for dd in 0..hd { want[h * hd + dd] = o[dd] / z * 0.5; }
        }
        let gq = g.alloc(4 * q.len()).unwrap();
        let gr = g.alloc(4 * r.len()).unwrap();
        let gs = g.alloc(4 * sink.len()).unwrap();
        let gg = g.alloc(4 * gate.len()).unwrap();
        let gb = g.alloc(4 * bias.len()).unwrap();
        let gk = g.alloc(2 * kc.len()).unwrap();
        let gv = g.alloc(2 * vc.len()).unwrap();
        let gsc = g.alloc(4 * nh * chunks * (hd + 2)).unwrap();
        let go = g.alloc(4 * want.len()).unwrap();
        g.put(&q, &gq, 0).unwrap();
        g.put(&r, &gr, 0).unwrap();
        g.put(&sink, &gs, 0).unwrap();
        g.put(&gate, &gg, 0).unwrap();
        g.put(&bias, &gb, 0).unwrap();
        g.put(&kc, &gk, 0).unwrap();
        g.put(&vc, &gv, 0).unwrap();
        let (kn0, _) = crate::cuda::ink_attn_pick(gpu.kv_mode, gpu.flags.fast && !gpu.flags.attn_old, hd, nr);
        let chosen = if kn0 == "ink_attn" && gpu.kv_mode != 0 && gpu.kv_k_mode <= 1 && gpu.kv_v_mode <= 1
            && gpu.flags.fast && !gpu.flags.attn_old && gpu.flags.attn_g3 && hd == 128 && nr <= 32 && nh == 3 * nkv
        { "ink_attn_128_g3" } else { kn0 };
        eprintln!("g3 test launches {chosen}");
        g.ink_attn(gq.addr(), gr.addr(), gs.addr(), gg.addr(), gk.addr(), gv.addr(), gb.addr(), gsc.addr(),
                   go.addr(), rows, at, nh, nkv, hd, nr, ext).unwrap();
        g.sync().unwrap();
        let got: Vec<f32> = g.get(&go, 0, want.len()).unwrap();
        let mut worst = 0f32;
        for i in 0..want.len() { worst = worst.max((got[i] - want[i]).abs()); }
        let tol = if km == 0 && vm == 0 { 1e-3 } else { 5e-2 };
        eprintln!("ink_attn_128_g3 (K mode {km}, V mode {vm}): max |diff| = {worst:e}");
        assert!(worst < tol, "g3 decode attention diverges from the CPU reference: {worst}");
    }

    /// Prefill attention at serve chunk shapes (2048-token chunk at pos 20k, nh 24 @ nkv 8): full-attention
    /// layers (24576-row ring, no window) and windowed layers (1024-row ring). One launch per layer a chunk.
    #[test]
    #[ignore]
    fn bench_attn_prefill_kp16() {
        let dev: usize = std::env::var("STRATA_BENCH_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let Ok(g) = Gpu::new(dev) else { eprintln!("skipping: no HIP device {dev}"); return };
        let b: &dyn Backend = &g;
        let (nh, nkv, hd, nr, ext, nt, pos) = (24usize, 8usize, 128usize, 8usize, 1024usize, 2048usize, 20480usize);
        let q: Vec<f32> = (0..nt * nh * hd).map(|_| 0.05).collect();
        let r: Vec<f32> = (0..nt * nh * nr).map(|_| 0.01).collect();
        let sink: Vec<f32> = vec![0f32; nt * nh];
        let gate: Vec<f32> = vec![1f32; nt * nh * hd];
        let bias: Vec<f32> = vec![0.02f32; ext * nr];
        for (win, ring) in [(0usize, 24576usize), (1024usize, 1024usize)] {
            let gq = g.alloc(4 * q.len()).unwrap();
            let gr = g.alloc(4 * r.len()).unwrap();
            let gs = g.alloc(4 * sink.len()).unwrap();
            let gg = g.alloc(4 * gate.len()).unwrap();
            let gb = g.alloc(4 * bias.len()).unwrap();
            let gk = g.alloc(2 * ring * nkv * hd).unwrap();
            let gv = g.alloc(2 * ring * nkv * hd).unwrap();
            let go = g.alloc(4 * q.len()).unwrap();
            b.put(&q, &gq, 0).unwrap();
            b.put(&r, &gr, 0).unwrap();
            b.put(&sink, &gs, 0).unwrap();
            b.put(&gate, &gg, 0).unwrap();
            b.put(&bias, &gb, 0).unwrap();
            let go_ = || b.ink_attn_prefill(gq.addr(), gr.addr(), gs.addr(), gg.addr(), gk.addr(), gv.addr(), 0, 0,
                                           gb.addr(), go.addr(), pos, nt, nh, nkv, hd, nr, ext, ring, win).unwrap();
            for _ in 0..4 { go_(); }
            g.sync().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..10 { go_(); }
            g.sync().unwrap();
            let us = 1e6 * t.elapsed().as_secs_f64() / 10.0;
            eprintln!("attn prefill win {win} ring {ring}: {:.0} us a launch, {:.0} ms for 24 layers a chunk", us, us * 24.0 / 1e3);
        }
    }

    /// `ink_attn_prefill_128_wm` (selected by `ink_attn_prefill` on WMMA cards with `STRATA_DS_ATTN_WM=1`, forced
    /// here) against a two-pass CPU copy: the new-row split (`kc_new` from `pos` on), the ring wrap and the
    /// causal/window edge all ride in it. 96 queries start at pos 64, so the first tile is partial and the fresh
    /// span crosses a tile boundary.
    #[test]
    fn ink_attn_prefill_wm_matches_cpu() {
        use half::f16;
        let Ok(mut gpu) = Gpu::new(0) else { eprintln!("skipping: no HIP device"); return };
        gpu.flags.attn_wm = true;
        if !wmma_on(&gpu.arch) { eprintln!("skipping: no WMMA path on {}", gpu.arch); return; }
        let (km, vm) = (gpu.kv_k_mode, gpu.kv_v_mode);
        if km > 1 || vm > 1 { eprintln!("skipping: the WMMA prefill kernel covers f16 and q8 caches"); return; }
        let g: &dyn Backend = &gpu;
        let (nh, nkv, hd, nr, ext, nt, pos) = (6usize, 2usize, 128usize, 8usize, 48usize, 96usize, 64usize);
        let mut st = 11u32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
        let q: Vec<f32> = (0..nt * nh * hd).map(|_| rnd()).collect();
        let r: Vec<f32> = (0..nt * nh * nr).map(|_| rnd() * 0.1).collect();
        let sink: Vec<f32> = (0..nt * nh).map(|_| rnd()).collect();
        let gate: Vec<f32> = (0..nt * nh * hd).map(|_| rnd()).collect();
        let bias: Vec<f32> = (0..ext * nr).map(|_| rnd() * 0.2).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let hb = |x: u16| f16::from_bits(x).to_f32();
        for (win, ring) in [(0usize, 192usize), (64usize, 64usize)] {
            let kvals: Vec<f32> = (0..ring * nkv * hd).map(|_| rnd()).collect();
            let vvals: Vec<f32> = (0..ring * nkv * hd).map(|_| rnd()).collect();
            let knvals: Vec<f32> = (0..nt * nkv * hd).map(|_| rnd()).collect();
            let vnvals: Vec<f32> = (0..nt * nkv * hd).map(|_| rnd()).collect();
            let kh: Vec<u16> = if km == 1 { q8_rows(&kvals, hd) } else { kvals.iter().map(|x| f16::from_f32(*x).to_bits()).collect() };
            let vh: Vec<u16> = if vm == 1 { q8_rows(&vvals, hd) } else { vvals.iter().map(|x| f16::from_f32(*x).to_bits()).collect() };
            let kn: Vec<u16> = if km == 1 { q8_rows(&knvals, hd) } else { knvals.iter().map(|x| f16::from_f32(*x).to_bits()).collect() };
            let vn: Vec<u16> = if vm == 1 { q8_rows(&vnvals, hd) } else { vnvals.iter().map(|x| f16::from_f32(*x).to_bits()).collect() };
            let kval = |src: &Vec<u16>, ridx: usize, dd: usize| if km == 1 { q8_at(src, ridx, dd, hd) } else { hb(src[ridx * hd + dd]) };
            let vval = |src: &Vec<u16>, ridx: usize, dd: usize| if vm == 1 { q8_at(src, ridx, dd, hd) } else { hb(src[ridx * hd + dd]) };
            let (gq, gr, gs, gg, gb) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * r.len()).unwrap(),
                g.alloc(4 * sink.len()).unwrap(), g.alloc(4 * gate.len()).unwrap(), g.alloc(4 * bias.len()).unwrap());
            let (gk, gv, gkn, gvn, go) = (g.alloc(2 * kh.len()).unwrap(), g.alloc(2 * vh.len()).unwrap(),
                g.alloc(2 * kn.len()).unwrap(), g.alloc(2 * vn.len()).unwrap(), g.alloc(4 * q.len()).unwrap());
            g.put(&q, &gq, 0).unwrap();
            g.put(&r, &gr, 0).unwrap();
            g.put(&sink, &gs, 0).unwrap();
            g.put(&gate, &gg, 0).unwrap();
            g.put(&bias, &gb, 0).unwrap();
            g.put(&kh, &gk, 0).unwrap();
            g.put(&vh, &gv, 0).unwrap();
            g.put(&kn, &gkn, 0).unwrap();
            g.put(&vn, &gvn, 0).unwrap();
            g.ink_attn_prefill(gq.addr(), gr.addr(), gs.addr(), gg.addr(), gk.addr(), gv.addr(),
                               gkn.addr(), gvn.addr(), gb.addr(), go.addr(),
                               pos, nt, nh, nkv, hd, nr, ext, ring, win).unwrap();
            g.sync().unwrap();
            let got: Vec<f32> = g.get(&go, 0, q.len()).unwrap();
            let mut worst = 0f32;
            for t in 0..nt {
                for h in 0..nh {
                    let (kv, idx) = (h / (nh / nkv), t * nh + h);
                    let qp = pos + t;
                    let start = if win > 0 && qp + 1 > win { qp + 1 - win } else { 0 };
                    let row = |kp: usize| -> usize { if kp >= pos { kp - pos } else if win > 0 { kp % ring } else { kp } };
                    let mut m = sink[idx];
                    let mut keys = vec![];
                    for kp in start..=qp {
                        let src = if kp >= pos { &kn } else { &kh };
                        let ridx = row(kp) * nkv + kv;
                        let mut d = 0f32;
                        for dd in 0..hd { d += q[idx * hd + dd] * scale * kval(src, ridx, dd); }
                        if qp - kp < ext { for c in 0..nr { d += r[idx * nr + c] * bias[(qp - kp) * nr + c]; } }
                        keys.push((kp, d));
                        if d > m { m = d; }
                    }
                    let mut l = (sink[idx] - m).exp();
                    let mut o = vec![0f32; hd];
                    for (kp, d) in &keys {
                        let p = (d - m).exp();
                        l += p;
                        let src = if *kp >= pos { &vn } else { &vh };
                        let ridx = row(*kp) * nkv + kv;
                        for dd in 0..hd { o[dd] += p * vval(src, ridx, dd); }
                    }
                    for dd in 0..hd {
                        let want = o[dd] / l / (1.0 + (-gate[idx * hd + dd]).exp());
                        worst = worst.max((got[idx * hd + dd] - want).abs());
                    }
                }
            }
            eprintln!("ink_attn_prefill_128_wm win {win} (K mode {km}, V mode {vm}): max |diff| = {worst:e}");
            assert!(worst < 2e-2, "WMMA prefill attention diverges from the CPU reference (win {win}): {worst}");
        }
    }

    /// Decode attention at serve shapes (24 heads on 8 kv, 128-key chunks): the chunk-kernel + merge pair per
    /// layer exec at 22.5k rows (full-attention layers) and at 1024 rows (windowed layers). `STRATA_DS_ATTN_G3=1`
    /// runs the g3 chunk kernel and the warp-strided merge through the same trait call for the A/B.
    #[test]
    #[ignore]
    fn bench_attn_decode_shapes() {
        let dev: usize = std::env::var("STRATA_BENCH_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let Ok(g) = Gpu::new(dev) else { eprintln!("skipping: no HIP device {dev}"); return };
        let b: &dyn Backend = &g;
        let (nh, nkv, hd, nr, ext) = (24usize, 8usize, 128usize, 8usize, 2048usize);
        let q: Vec<f32> = (0..nh * hd).map(|_| 0.05).collect();
        let r: Vec<f32> = (0..nh * nr).map(|_| 0.01).collect();
        let sink = vec![0f32; nh];
        let gate = vec![1f32; nh * hd];
        let bias: Vec<f32> = (0..ext * nr).map(|_| 0.02).collect();
        let ring = 24576usize;
        let gq = g.alloc(4 * q.len()).unwrap();
        let gr = g.alloc(4 * r.len()).unwrap();
        let gs = g.alloc(4 * sink.len()).unwrap();
        let gg = g.alloc(4 * gate.len()).unwrap();
        let gb = g.alloc(4 * bias.len()).unwrap();
        let gk = g.alloc(2 * ring * nkv * hd).unwrap();
        let gv = g.alloc(2 * ring * nkv * hd).unwrap();
        let go = g.alloc(4 * nh * hd).unwrap();
        b.put(&q, &gq, 0).unwrap();
        b.put(&r, &gr, 0).unwrap();
        b.put(&sink, &gs, 0).unwrap();
        b.put(&gate, &gg, 0).unwrap();
        b.put(&bias, &gb, 0).unwrap();
        for (rows, at) in [(1usize, 0usize), (128usize, 127usize), (1024usize, 1023usize), (11264usize, 11263usize), (22592usize, 22591usize)] {
            let chunks = rows.div_ceil(128);
            let gsc = g.alloc(4 * nh * chunks * (hd + 2)).unwrap();
            let go_ = || b.ink_attn(gq.addr(), gr.addr(), gs.addr(), gg.addr(), gk.addr(), gv.addr(),
                                    gb.addr(), gsc.addr(), go.addr(), rows, at, nh, nkv, hd, nr, ext).unwrap();
            for _ in 0..4 { go_(); }
            g.sync().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..20 { go_(); }
            g.sync().unwrap();
            let us = 1e6 * t.elapsed().as_secs_f64() / 20.0;
            let g3 = std::env::var("STRATA_DS_ATTN_G3").map_or(false, |v| v != "0");
            // A kv row is 2 x hd halves or 136 B on q8; g3 reads K once and V once, the per-head kernels a K and
            // a V walk per query head.
            let rowb = |m: u32| if m == 1 { hd + hd / 16 } else { 2 * hd };
            let kb = rows * nkv * (rowb(g.kv_k_mode) + rowb(g.kv_v_mode)) * (if g3 { 1 } else { 3 });
            eprintln!("attn decode rows {rows}: {:.0} us a launch (chunk+merge), {:.0} MB read, {:.1} GB/s effective",
                      us, kb as f64 / 1e6, kb as f64 / (us * 1e3));
        }
    }

    /// The chunk kernel and the merge split apart at large row counts: which half owns the 580 us at 22.5k rows?
    #[test]
    #[ignore]
    fn bench_attn_decode_parts() {
        let dev: usize = std::env::var("STRATA_BENCH_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let Ok(g) = Gpu::new(dev) else { eprintln!("skipping: no HIP device {dev}"); return };
        let b: &dyn Backend = &g;
        let (nh, nkv, hd, nr, ext) = (24usize, 8usize, 128usize, 8usize, 2048usize);
        let q: Vec<f32> = (0..nh * hd).map(|_| 0.05).collect();
        let r: Vec<f32> = (0..nh * nr).map(|_| 0.01).collect();
        let sink = vec![0f32; nh];
        let gate = vec![1f32; nh * hd];
        let bias: Vec<f32> = (0..ext * nr).map(|_| 0.02).collect();
        let ring = 24576usize;
        let gq = g.alloc(4 * q.len()).unwrap();
        let gr = g.alloc(4 * r.len()).unwrap();
        let gs = g.alloc(4 * sink.len()).unwrap();
        let gg = g.alloc(4 * gate.len()).unwrap();
        let gb = g.alloc(4 * bias.len()).unwrap();
        let gk = g.alloc(2 * ring * nkv * hd).unwrap();
        let gv = g.alloc(2 * ring * nkv * hd).unwrap();
        let go = g.alloc(4 * nh * hd).unwrap();
        b.put(&q, &gq, 0).unwrap();
        b.put(&r, &gr, 0).unwrap();
        b.put(&sink, &gs, 0).unwrap();
        b.put(&gate, &gg, 0).unwrap();
        b.put(&bias, &gb, 0).unwrap();
        for (rows, at) in [(1024usize, 1023usize), (11264usize, 11263usize), (22592usize, 22591usize)] {
            let chunks = rows.div_ceil(128) as u32;
            let gsc = g.alloc(4 * nh * chunks as usize * (hd + 2)).unwrap();
            let chunk = || -> anyhow::Result<()> {
                launch!(&g, "ink_attn_128_g3", cfg((nkv as u32, chunks), 128, 0),
                    gq.addr(), gr.addr(), gs.addr(), gk.addr(), gv.addr(), gb.addr(), gsc.addr(),
                    rows as i32, at as i32, 1i32, nkv as i32, hd as i32, nr as i32, ext as i32, 0u64);
                Ok(())
            };
            let merge = || -> anyhow::Result<()> {
                launch!(&g, "ink_attn_merge_ws", cfg((nh as u32, 1), 128, 0),
                    gsc.addr(), gg.addr(), go.addr(), chunks as i32, hd as i32);
                Ok(())
            };
            let pair = || -> anyhow::Result<()> { chunk()?; merge() };
            let runs: [(&str, &dyn Fn() -> anyhow::Result<()>); 3] =
                [("chunk", &chunk), ("merge", &merge), ("pair", &pair)];
            for (label, run) in runs {
                for _ in 0..4 { run().unwrap(); }
                g.sync().unwrap();
                let t = std::time::Instant::now();
                for _ in 0..20 { run().unwrap(); }
                g.sync().unwrap();
                eprintln!("attn decode parts rows {rows} {label}: {:.0} us", 1e6 * t.elapsed().as_secs_f64() / 20.0);
            }
            if rows == 22592 {
                // The same launch with the relative-bias read skipped (`ext` 0), and with 200 back-to-back launches.
                let chunk0 = || -> anyhow::Result<()> {
                    launch!(&g, "ink_attn_128_g3", cfg((nkv as u32, chunks), 128, 0),
                        gq.addr(), gr.addr(), gs.addr(), gk.addr(), gv.addr(), gb.addr(), gsc.addr(),
                        rows as i32, at as i32, 1i32, nkv as i32, hd as i32, nr as i32, 0i32, 0u64);
                    Ok(())
                };
                let run = |label: &str, f: &dyn Fn() -> anyhow::Result<()>, n: u32| {
                    for _ in 0..4 { f().unwrap(); }
                    g.sync().unwrap();
                    let t = std::time::Instant::now();
                    for _ in 0..n { f().unwrap(); }
                    g.sync().unwrap();
                    eprintln!("attn decode parts rows {rows} {label}: {:.0} us", 1e6 * t.elapsed().as_secs_f64() / n as f64);
                };
                run("chunk ext0", &chunk0, 20);
                run("chunk x200", &chunk, 200);
            }
        }
    }

    /// Inkling 2 decode attention projection GEMVs (IQ3_S): gemvq2 Q+gate (3072+3072x2304), gemvq2 K+V (1024+1024),
    /// gemv out-proj (2304x3072), gemvq conv-proj (4096+4096x2304). xq is pre-quantized by rms_norm_q as in serve.
    /// `STRATA_BENCH_DEVICE` picks the card.
    #[test]
    #[ignore]
    fn bench_attn_gemv_shapes() {
        let dev: usize = std::env::var("STRATA_BENCH_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let Ok(g) = Gpu::new(dev) else { eprintln!("skipping: no HIP device {dev}"); return };
        let b: &dyn Backend = &g;
        let mut st = 777u32;
        let mut rnd = move || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
        let (n, launches) = (2304usize, 300usize);
        let x: Vec<f32> = (0..n).map(|_| rnd()).collect();
        let w1: Vec<f32> = vec![1.0f32; n];
        let gx = g.alloc(4 * n).unwrap();
        let gw1 = g.alloc(4 * n).unwrap();
        let gxq = g.alloc(16 << 10).unwrap();
        let gy = g.alloc(4 * 8192).unwrap();
        b.put(&x, &gx, 0).unwrap();
        b.put(&w1, &gw1, 0).unwrap();
        b.rms_norm_q(gx.addr(), n, gw1.addr(), gy.addr(), n, n, 1, 1e-5, gxq.addr(), 0).unwrap();
        g.sync().unwrap();
        let mut mk = |rows: usize, cols: usize| -> GpuTensor {
            let rb = GgmlType::IQ3S.row_bytes(cols as u64);
            let gw = g.alloc(rb * rows).unwrap();
            let bytes: Vec<u8> = (0..rb * rows).map(|_| (rnd() * 254.0) as u8).collect();
            b.htod(&bytes, &gw, 0).unwrap();
            GpuTensor::new(GgmlType::IQ3S, rows, cols, gw)
        };
        let mut token = 0f64;
        for (label, rows_a, rows_b, cols) in [("q+gate", 3072usize, 3072usize, 2304usize),
                                              ("k+v", 1024, 1024, 2304),
                                              ("conv-proj", 4096, 4096, 2304)] {
            let (a, bb) = (mk(rows_a, cols), mk(rows_b, cols));
            let bytes = (a.rows + bb.rows) as f64 * GgmlType::IQ3S.row_bytes(cols as u64) as f64;
            let go = || b.gemvq2(&a, &bb, gx.addr(), n, gxq.addr(), gy.addr(), gy.addr() + 4 * a.rows as u64, 1).unwrap();
            for _ in 0..10 { go(); }
            g.sync().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..launches { go(); }
            g.sync().unwrap();
            let secs = t.elapsed().as_secs_f64();
            token += 1e6 * secs / launches as f64;
            eprintln!("attn gemv {label} {}+{}x{}: {:.0} us a launch, {:.1} GB/s",
                      a.rows, bb.rows, cols, 1e6 * secs / launches as f64, bytes * launches as f64 / secs / 1e9);
        }
        for (label, rows, cols) in [("out-proj", 2304usize, 3072usize), ("rel", 192, 2304), ("sink", 24, 2304)] {
            let w = mk(rows, cols);
            let bytes = rows as f64 * GgmlType::IQ3S.row_bytes(cols as u64) as f64;
            let go = || if label == "out-proj" { b.gemv(&w, gx.addr(), gy.addr()).unwrap() }
                        else { b.gemvq(&w, gx.addr(), n, gxq.addr(), gy.addr(), rows, 1).unwrap() };
            for _ in 0..10 { go(); }
            g.sync().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..launches { go(); }
            g.sync().unwrap();
            let secs = t.elapsed().as_secs_f64();
            token += 1e6 * secs / launches as f64;
            eprintln!("attn gemv {label} {rows}x{cols}: {:.0} us a launch, {:.1} GB/s",
                      1e6 * secs / launches as f64, bytes * launches as f64 / secs / 1e9);
        }
        eprintln!("attn gemv per instance: {:.0} us, x48 instances a token: {:.1} ms", token, token * 48.0 / 1e3);
    }
}
