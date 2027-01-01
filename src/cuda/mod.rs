//! CUDA context, NVRTC compile with a cubin disk cache, and launch wrappers for `kernels.cu`.
//! One stream (plus a side stream for `batch`), event tracking off: buffers are passed to kernels as raw device pointers.

use crate::quant::{GgmlType, tables::*};
use anyhow::{Context, bail};
use crate::backend::{BATCHED, Backend, Buf, DeviceTimer, MOE_GATE_X, PrefillRead, SAME_X};
use cudarc::driver::{CudaContext, CudaEvent, CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, PinnedHostSlice, LaunchConfig, PushKernelArg, result, sys};
use cudarc::nvrtc::Ptx;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

mod host_share;
mod nvrtc;

pub(crate) const QTYPES: [GgmlType; 31] = {
    use GgmlType::*;
    [F32, BF16, F8E4M3, Q8_0, Q2K, Q3K, Q4K, Q5K, Q6K, IQ1S, IQ1M, IQ2XXS, IQ2XS, IQ2S, IQ3XXS, IQ3S, IQ4XS, IQ4NL, Q2_0, TQ1_0, PTQ1_0, TQ2_0, TQ2T, TQK6, TQK7, Q4_1, Q5_1, Q4_0, Q5_0, NVFP4, MXFP4]
};
pub(crate) const KERNELS: [&str; 127] = [
    "lora_a", "lora_b", "ds_rope", "rope_freq", "rope_cs", "qsa_pool", "qsa_score", "qsa_score_s", "qsa_select", "rms_norm", "quant_xq", "argmax_part", "argmax_rows", "topk_part", "topk_rows", "l2_norm", "rope_neox", "rms_norm_rope", "add", "swiglu", "geglu", "gather_mul", "wsum", "add_scale", "hy4_attn", "swiglu_clamp", "situ", "situ_q", "softcap", "swiglu_q", "ssm_gates", "conv_silu", "deltanet_seq", "norm_gate",
    "hc_mix_q", "hc_write_norm", "kv_store", "kv_store_turbo", "attn_merge", "ha_post", "ha_wait", "router_topk", "moe_combine", "moe_route", "conv_seq", "conv_state",
    "moe_combine_seq", "moe_prefetch", "attn_prefill_64", "attn_prefill_128", "attn_prefill_256", "attn_prefill_gather", "quant_q8", "gemm_splitk_sum", "x_to_f16",
    "hc_silu", "hc_mix", "hc_write", "ple_gate", "ple_conv", "dflash_capture", "dflash2_conv", "hadamard",
    "ink_mix", "ink_ctrl_gate", "ink_ctrl_out", "ink_ctrl_gate_b", "ink_ctrl_out_b", "ink_conv", "ink_conv_batch", "ink_clip", "ink_attn", "ink_attn_128", "ink_attn_128_g3", "ink_attn_128_q4", "ink_attn_128_q5", "ink_attn_merge", "ink_attn_merge_ws",
    "ink_attn_prefill_32", "ink_attn_prefill_64", "ink_attn_prefill_128", "ink_attn_prefill_128_old", "ink_attn_prefill_128_kp", "ink_attn_prefill_128_kp16", "ink_attn_prefill_128_tc", "ink_attn_prefill_128_wm", "ink_attn_prefill_sh_32", "ink_attn_prefill_sh_64", "ink_attn_prefill_sh_128", "ink_ffn_sum", "ink_ffn_sum_mb", "ink_slots", "ink_route", "attn_sel", "mla_attn", "mla_attn_tc", "mla_combine", "idx_score", "idx_score_dec", "vit_attn", "vit_norm", "vit_bias", "vit_rope", "vit_rope_tab", "to_f16", "swiglu_f16", "add_norm_f16", "vit_v_tiles", "vit_attn_tc_80", "vit_attn_tc_128",
    // The paged KV streaming entries (kernels.cu's PAGED instantiations): the pool store, the two attention kernels
    // of the stream, and the Inkling 2 half. Every one is compiled unconditionally, so all of them load.
    "kv_store_paged", "ink_clip_paged", "ink_attn_paged",
    "ink_attn_prefill_paged_32", "ink_attn_prefill_paged_64", "ink_attn_prefill_paged_128",
    "attn_decode_paged_64", "attn_decode_paged_128", "attn_decode_paged_256", "attn_decode_paged_512",
    "attn_decode_gqa_paged_64", "attn_decode_gqa_paged_128", "attn_decode_gqa_paged_256", "attn_decode_gqa_paged_512",
    "attn_prefill_paged_64", "attn_prefill_paged_128", "attn_prefill_paged_256",
];

pub use crate::backend::{ATT_GQA_MIN, ATT_SPLITS, GEMM_BM, GpuTensor};
use crate::backend::ATT_SPLITS_1;

/// Kernel-choice flags read from the environment once, when the `Gpu` is made: they sit on the token path, so a
/// lookup per launch is not worth it.
#[derive(Clone, Copy)]
pub(crate) struct InkFlags {
    /// `STRATA_DS_FAST_KERNELS=auto` (default) uses the tiled controllers, the 128-key decode attention
    /// (`ink_attn_128`, on a q4 cache `ink_attn_128_q4`) and `kp16` only when the run has more than one device;
    /// `1` forces them on, `0` forces the old kernels. One card keeps the `main` kernels (the greedy output must not
    /// change). The HIP backend passes its own default here (see `hip::ink_flags_from`).
    pub(crate) fast: bool,
    /// `STRATA_CTRL_TILE=0` forces the per-token `ink_ctrl_*` pair; unset follows `fast`.
    pub(crate) ctrl_tile: bool,
    /// `STRATA_DS_ATTN_OLD=1` keeps the scalar/one-query-a-warp attention kernels for a measurement window.
    pub(crate) attn_old: bool,
    /// `STRATA_DS_ATTN_KP4=1` selects the four-query 128-key tile prefill kernel.
    pub(crate) attn_kp4: bool,
    /// `STRATA_DS_ATTN_TC=1` runs the prompt attention of an f16 cache on the tensor cores (`ink_attn_prefill_128_tc`).
    pub(crate) attn_tc: bool,
    /// `STRATA_DS_ATTN_Q8_SHARED=0` disables shared Q8 prefill.
    attn_q8_shared: bool,
    /// `STRATA_DS_ATTN_Q8_HD128=0` disables specialized Q8 decode.
    attn_q8_hd128: bool,
    /// GQA-combined decode attention (`ink_attn_128_g3`) when `nh == 3 nkv`, and the warp-strided chunk merge
    /// (`ink_attn_merge_ws`); opt-in with `STRATA_DS_ATTN_G3=1`, unset keeps the per-head kernel and the old merge
    /// order. HIP only today (see `hip::ink_attn`), so this default is false everywhere.
    pub(crate) attn_g3: bool,
    /// Flash-style WMMA prefill attention (`ink_attn_prefill_128_wm`) on the f16 cache; opt-in with
    /// `STRATA_DS_ATTN_WM=1`, unset keeps `ink_attn_prefill_128_kp16`. HIP only today (see
    /// `hip::ink_attn_prefill`), default false.
    pub(crate) attn_wm: bool,
}

impl InkFlags {
    pub(crate) fn from_parts(fast: Option<&str>, multi: bool, ctrl: Option<&str>, attn_old: Option<&str>,
                             attn_kp4: Option<&str>, attn_g3: Option<&str>, attn_wm: Option<&str>) -> Self {
        let on = |v: Option<&str>, default: bool| v.map_or(default, |v| v != "0");
        let fast = match fast {
            None | Some("auto") => multi,
            Some("0") => false,
            Some(_) => true,
        };
        Self { fast, ctrl_tile: on(ctrl, fast), attn_old: on(attn_old, false), attn_kp4: on(attn_kp4, false), attn_tc: std::env::var_os("STRATA_DS_ATTN_TC").is_some_and(|v| v != "0"), attn_q8_shared: false, attn_q8_hd128: false,
               attn_g3: on(attn_g3, false), attn_wm: on(attn_wm, false) }
    }
    fn with_cuda_q8(mut self, shared: Option<&str>, decode: Option<&str>) -> Self {
        self.attn_q8_shared = shared != Some("0");
        self.attn_q8_hd128 = decode != Some("0");
        self
    }

    fn from_env() -> Self {
        let multi = std::env::var("STRATA_DS_DEVICES")
            .map_or(false, |v| v.split(',').filter(|d| !d.trim().is_empty()).count() > 1);
        let flags = Self::from_parts(
            std::env::var("STRATA_DS_FAST_KERNELS").ok().as_deref(),
            multi,
            std::env::var("STRATA_CTRL_TILE").ok().as_deref(),
            std::env::var("STRATA_DS_ATTN_OLD").ok().as_deref(),
            std::env::var("STRATA_DS_ATTN_KP4").ok().as_deref(),
            std::env::var("STRATA_DS_ATTN_G3").ok().as_deref(),
            std::env::var("STRATA_DS_ATTN_WM").ok().as_deref(),
        );
        flags.with_cuda_q8(
            std::env::var("STRATA_DS_ATTN_Q8_SHARED").ok().as_deref(),
            std::env::var("STRATA_DS_ATTN_Q8_HD128").ok().as_deref(),
        )
    }
}

#[derive(Debug, PartialEq, Eq)]
enum InkPrefillKernel {
    KeyParallel4,
    KeyParallel16,
    Old,
    Shared,
    Grouped,
}

impl InkFlags {
    fn decode_kernel(self, kv_mode: u32, hd: usize, nr: usize) -> (&'static str, usize) {
        if hd == 128 && kv_mode == 1 && self.attn_q8_hd128 && !self.attn_old {
            ("ink_attn_q8_hd128", 64)
        } else {
            ink_attn_pick(kv_mode, self.fast && !self.attn_old, hd, nr)
        }
    }

    fn prefill_kernel(self, kv_mode: u32, hd: usize, nh: usize, nkv: usize, win: usize) -> InkPrefillKernel {
        if hd == 128 && kv_mode == 0 && (self.fast || self.attn_kp4) && !self.attn_old {
            if self.attn_kp4 { InkPrefillKernel::KeyParallel4 } else { InkPrefillKernel::KeyParallel16 }
        } else if hd == 128 && self.attn_old {
            InkPrefillKernel::Old
        } else if (kv_mode == 0 || (kv_mode == 1 && hd == 128 && self.attn_q8_shared))
            && win == 0 && nkv > 0 && nh % nkv == 0 && (1..=4).contains(&(nh / nkv)) {
            InkPrefillKernel::Shared
        } else {
            InkPrefillKernel::Grouped
        }
    }
}

pub struct Gpu {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    /// Takes every second launch inside `batch`, so a captured graph runs them as parallel branches.
    side: Arc<CudaStream>,
    /// `copy_beside`'s stream: host copies apart from `side`, which `batch` also launches kernels on.
    copy: Arc<CudaStream>,
    /// Set while `copy_beside` runs (its copies go to `copy`); the event its copies end with.
    in_copy: std::sync::atomic::AtomicBool,
    copy_ev: std::sync::Mutex<Option<CudaEvent>>,
    /// Launches so far in the current `batch` (usize::MAX outside one).
    nb: AtomicUsize,
    adapters: crate::backend::AdapterSteps,
    fns: HashMap<String, CudaFunction>,
    /// The int8 prefill GEMM (`gemmi_*`/`gemmis_*`) is compiled in and loaded: sm_80+ only (see `int8_gemm_arch`).
    i8_gemm: bool,
    /// Pascal (sm_61) and TU116/TU117 (sm_75 without tensor cores) native `__dp4a` path for `gemmi_*`/`gemmis_*`.
    dp4a_gemm: bool,
    /// q8 rows of the last integer GEMM's X (see quant_q8 in kernels.cu), grown on demand, and which x they hold
    /// (x, x_stride, n_x, cols) for a `SAME_X` call; None after a call without it that did not quantize.
    q8: std::sync::Mutex<(CudaSlice<u8>, Option<[u64; 4]>)>,
    prefill_input: std::sync::Mutex<Option<PrefillInput>>,
    moe_gate_q8: std::sync::Mutex<Option<(CudaSlice<u8>, Option<[u64; 4]>)>>,
    /// `gemmd_*` scratch for a GEMM that two blocks share the columns of: a slot per stream (see `GEMMD_SLOT`),
    /// allocated by the first such GEMM.
    gd: Lazy,
    /// Split-K partial sums of the batched f16 GEMM, a slot per stream as `gd`.
    sk: Lazy,
    /// gemmm_*'s x as halves: two slots of `XH_SLOT` (by stream, as `sk`).
    xh: Lazy,
    /// What `xh` holds ([x, x_stride, nd, cols, slot]), for a gemm with SAME_X.
    xk: std::sync::Mutex<Option<[u64; 5]>>,
    /// Tile counters of gemmm_*'s split K: two slots of `SPLITK_TILES` (by stream, as `sk`).
    skc: Lazy,
    /// Streaming multiprocessors.
    sms: usize,
    /// The kernels were compiled for these independent K and V cache modes; `kv_mode` is the symmetric view
    /// (`kv_mode()`: the shared mode, 10 for mixed K/V).
    pub kv_mode: u32,
    pub kv_k_mode: u32,
    pub kv_v_mode: u32,
    /// `STRATA_CUDA_QSA_GATHER`, parsed once at creation; `Auto` resolves against the model's QSA top-k at first use.
    qsa_policy: QsaGatherPolicy,
    /// The resolved auto threshold (or its reason), logged once at first resolution.
    qsa_auto_log: std::sync::OnceLock<Option<String>>,
    /// The environment's kernel-choice flags, read once at creation.
    flags: InkFlags,
    /// The GPU has int8 tensor-core mma (sm_80+). Turing runs the prefill GEMM on the f16 path instead.
    pub int8_mma: bool,
    /// sm_75: m16n8k8 mma, 64 KB of shared memory a block (no int8 mma, unlike sm_80+; unlike sm_70 it has no m8n8k4).
    turing: bool,
    /// sm_61 (Pascal): the CUDA-core path of the GTX 16 cards, and 48 KB of shared memory a block.
    pascal: bool,
    /// The device's opt-in shared memory per block (96 KB on Ampere, 64 KB on Turing).
    max_smem: u32,
    /// `argmax_rows` partials, AMAX_PARTS per row.
    am: CudaSlice<[i32; 2]>,
    /// `topk_rows` partials and output, allocated lazily on first call (`TOPK_MAX_ROWS * TOPK_PARTS * TOPK_MAX_K`).
    tk_part: std::sync::OnceLock<CudaSlice<[i32; 2]>>,
    tk_out: std::sync::OnceLock<CudaSlice<[i32; 2]>>,
    /// Recorded graphs by `Backend::graph` key.
    graphs: std::sync::Mutex<HashMap<u64, Graph>>,
    /// A graph found no device memory: new shapes run uncaptured until a graph is dropped.
    graphs_full: AtomicBool,
    /// `Backend::graph_counts`.
    #[cfg(test)]
    graph_n: [std::sync::atomic::AtomicU64; 2],
    /// Set while `graph` is recording `f` on the stream.
    capturing: AtomicBool,
    blas: std::sync::OnceLock<Option<blas::DenseBlas>>,
    /// Pinned staging for large `htod`, used as a ring: the copy returns before its DMA, so the host fills the next
    /// one while the GPU works (expert streaming in prefill). Head offset and the regions queued copies still read.
    ring: std::sync::Mutex<UploadRing<PinnedHostSlice<u8>, CudaEvent>>,
    /// Events behind `side_mark`/`main_mark` (the last 64) and how many were made.
    marks: std::sync::Mutex<(Vec<CudaEvent>, usize)>,
    host_events: Arc<std::sync::Mutex<(Vec<CudaEvent>, usize)>>,
    timeline: Arc<()>,
    /// Recorded by `wait`.
    done: CudaEvent,
    /// Host wait policy for `Gpu::wait` (`STRATA_CUDA_WAIT=spin|blocking|adaptive`, default `spin`).
    wait_policy: WaitPolicy,
    /// The side stream after the last `beside`'s copies; the next `beside` makes the stream wait for it.
    lag: std::sync::Mutex<Option<CudaEvent>>,
    /// rope_freq tables by (base bits, n_rot), and the ones a graph capture asked for (see `rope_fr`).
    fr: std::sync::Mutex<(HashMap<(u32, usize), CudaSlice<f64>>, Vec<(f32, usize)>)>,
    /// rope_cs scratch (ROPE_CS (sin, cos) pairs), allocated with the first rope_freq table.
    cs: std::sync::OnceLock<CudaSlice<f32>>,
    /// `mla_attn`'s split partials, grow-only (not for a graph capture: a grown buffer frees the old one).
    mla_part: std::sync::Mutex<Option<Buf>>,
    /// Host allocations and arena mappings held by this handle (address, length, kind).
    pinned: std::sync::Mutex<Vec<(usize, usize, host_share::Pin)>>,
    /// VRAM `alloc` keeps free (`Backend::set_vram_margin`), in bytes.
    margin: AtomicUsize,
}

const RING: usize = 64 << 20;

/// Ring-buffer occupancy for asynchronous `htod` staging.
/// Ensures no host range is overwritten before its transfer is confirmed complete, even if
/// event synchronization or post-submission event recording fails.
pub(crate) struct RingState<E> {
    head: usize,
    busy: VecDeque<(usize, usize, E)>,
    poisoned: bool,
}

impl<E> RingState<E> {
    pub(crate) fn new() -> Self { Self { head: 0, busy: VecDeque::new(), poisoned: false } }

    #[cfg(test)]
    pub(crate) fn is_poisoned(&self) -> bool { self.poisoned }

    pub(crate) fn step<Err>(
        &mut self,
        cap: usize,
        len: usize,
        mut wait_event: impl FnMut(&E) -> Result<(), Err>,
        mut submit: impl FnMut(usize) -> Result<(), Err>,
        mut record_event: impl FnMut() -> Result<E, Err>,
        mut sync_stream: impl FnMut() -> Result<(), Err>,
    ) -> Result<(), Option<Err>> {
        if self.poisoned { return Err(None); }
        if self.head + len > cap { self.head = 0; }
        let (a, b) = (self.head, self.head + len);
        while self.busy.iter().any(|&(s, e, _)| s < b && a < e) {
            // Confirm completion before popping so a failed wait never drops an active range.
            wait_event(&self.busy.front().unwrap().2).map_err(Some)?;
            self.busy.pop_front();
        }
        submit(a).map_err(Some)?;
        match record_event() {
            Ok(ev) => {
                self.busy.push_back((a, b, ev));
                self.head = b;
                Ok(())
            }
            Err(e) => {
                // `submit` already queued DMA from `[a..b]`. Establish completion before returning
                // so that range cannot be reused in flight; fail closed if completion is unconfirmed.
                if sync_stream().is_err() {
                    self.poisoned = true;
                }
                Err(Some(e))
            }
        }
    }

    /// Combine the results of synchronizing all CUDA streams (`side`, `copy`, `stream`) and
    /// fail closed if the upload ring was permanently poisoned by an earlier unconfirmed transfer.
    pub(crate) fn check_sync<Err>(
        &self,
        side: Result<(), Err>,
        copy: Result<(), Err>,
        main: Result<(), Err>,
    ) -> Result<(), Option<Err>> {
        side.map_err(Some)?;
        copy.map_err(Some)?;
        main.map_err(Some)?;
        if self.poisoned { return Err(None); }
        Ok(())
    }
}

/// Pinned upload ring paired with its occupancy tracker.
/// Holds the pinned backing in `ManuallyDrop` so teardown must confirm completion of all
/// queued raw DMA transfers before freeing it, or retain the backing if completion cannot
/// be established.
struct UploadRing<P, E> {
    pin: Option<std::mem::ManuallyDrop<P>>,
    state: RingState<E>,
}

impl<P, E> UploadRing<P, E> {
    fn new(pin: P) -> Self {
        Self { pin: Some(std::mem::ManuallyDrop::new(pin)), state: RingState::new() }
    }

    fn backing_mut(&mut self) -> Option<(&mut P, &mut RingState<E>)> {
        self.pin.as_deref_mut().map(|p| (p, &mut self.state))
    }

    fn state(&self) -> &RingState<E> { &self.state }

    /// Drain any queued raw transfers before releasing the pinned backing.
    /// Returns `true` if the backing was safely released (or already absent), or `false` if
    /// completion could not be established and the pinned backing was retained to prevent
    /// freeing host memory while a GPU DMA may still read it.
    fn teardown<Err>(
        &mut self,
        mut wait_event: impl FnMut(&E) -> Result<(), Err>,
        mut sync_all: impl FnMut() -> Result<(), Err>,
    ) -> bool {
        let Some(mut pin) = self.pin.take() else { return true };
        let drained = if !self.state.poisoned && self.state.busy.is_empty() {
            true
        } else if !self.state.poisoned {
            let mut events_ok = true;
            while let Some(front) = self.state.busy.front() {
                if wait_event(&front.2).is_ok() {
                    self.state.busy.pop_front();
                } else {
                    events_ok = false;
                    break;
                }
            }
            if events_ok {
                true
            } else if sync_all().is_ok() {
                self.state.busy.clear();
                true
            } else {
                self.state.poisoned = true;
                false
            }
        } else if sync_all().is_ok() {
            self.state.busy.clear();
            true
        } else {
            false
        };
        if drained {
            // SAFETY: every raw DMA transfer reading from `pin` has been confirmed complete.
            unsafe { std::mem::ManuallyDrop::drop(&mut pin); }
        }
        drained
    }
}

impl<P, E> Drop for UploadRing<P, E> {
    fn drop(&mut self) {
        if let Some(mut pin) = self.pin.take() {
            // Only release automatically when no raw DMA can be in flight; otherwise retain
            // the backing (callers with live streams must drain through `teardown()` first).
            if !self.state.poisoned && self.state.busy.is_empty() {
                unsafe { std::mem::ManuallyDrop::drop(&mut pin); }
            }
        }
    }
}

/// Smaller copies take the driver's pageable path (staged before the call returns).
const RING_MIN: usize = 256 << 10;

/// Spin rounds in `WaitPolicy::Adaptive` before falling back to `CU_EVENT_BLOCKING_SYNC` wait.
const ADAPTIVE_SPIN_ROUNDS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitPolicy {
    Spin,
    Blocking,
    Adaptive,
}

impl WaitPolicy {
    fn parse(v: Option<&str>) -> Self {
        match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("blocking") => Self::Blocking,
            Some("adaptive") => Self::Adaptive,
            _ => Self::Spin,
        }
    }

    fn from_env() -> Self {
        Self::parse(std::env::var("STRATA_CUDA_WAIT").ok().as_deref())
    }

    fn event_flags(self) -> Option<sys::CUevent_flags> {
        match self {
            Self::Spin => None,
            Self::Blocking | Self::Adaptive => Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC),
        }
    }
}
/// `nb` inside `beside`: launches stay on the main stream, copies go to the side stream.
const BESIDE: usize = usize::MAX - 1;
/// `gemmd_*` splits the columns of a matrix of at most this many rows between blocks. Measured on an RTX 3060
/// with Qwen3-4B: the 9728-row FFN matrices gain at 8 and 16 positions and lose 9% at 64 (split only up to half as
/// many rows there); the output head (151936 rows) fills the card without the split.
const GEMMD_SPLIT_ROWS: usize = 16384;
/// A scratch slot of `gemmd_*`: a count per 128 rows, then the partial sums of the segments (ks x positions x rows
/// floats, at most 2 x 64 x `GEMMD_SPLIT_ROWS`).
const ROPE_CS: usize = 1 << 17;
/// Blocks a split-K batched f16 GEMM aims for a SM (`STRATA_SPLITK` overrides the total), and the floats of its
/// partial sums a stream. Qwen3-4B BF16 on the RTX 3060 (28 SMs), batch_speed step at 64 rows: 42.4 ms at 1 a SM,
/// 39.0 at 2, 41.3 at 6; at 16 rows 29.9, 29.0, 29.6.
const SPLITK_PER_SM: usize = 2;
const SPLITK_SLOT: usize = 1 << 21;
/// Halves in one slot of `xh`: 64 positions of 32768.
const XH_SLOT: usize = 1 << 21;
/// Tiles a split gemmm_* launch may have (a split one has fewer than its target blocks).
const SPLITK_TILES: usize = 256;
const GEMMD_SLOT: usize = GEMMD_SPLIT_ROWS / 128 * 4 + 2 * 64 * GEMMD_SPLIT_ROWS * 4;

/// A scratch buffer allocated by the first call that needs it (`Gpu::lazy`).
type Lazy = std::sync::Mutex<Option<CudaSlice<u8>>>;

/// A recorded graph. Its handles are plain CUDA driver handles, which any thread may launch once the context is
/// bound (cudarc leaves `CudaGraph` without `Send` only because it holds raw pointers).
struct Graph(CudaGraph);

pub(crate) const AMAX_PARTS: usize = 64;
pub(crate) const TOPK_PARTS: usize = 32;
pub(crate) const TOPK_MAX_ROWS: usize = 16;
pub(crate) const TOPK_MAX_K: usize = 32;
unsafe impl Send for Graph {}

/// `--llama-numerics`: quantize activations like llama.cpp's CPU q8_K (one scale per 256) for every integer matmul,
/// and run attention as its CPU flash attention does (LLAMA_Q8 in kernels.cu).
pub fn llama_numerics() -> bool { std::env::var_os("STRATA_LLAMA_NUMERICS").is_some() }

/// Independent per-side cache modes: `0 = f16`, `1 = q8`, `2 = q4`, `3 = q2`,
/// `4 = turbo4`, `5 = turbo3`, `6 = turbo2`. The K and V halves may differ.
fn parse_kv_mode(s: &str) -> u32 {
    match s {
        "q2" => 3, "q4" => 2, "q5" => 7, "q8" => 1,
        "turbo4" | "turboquant" | "4" => 4,
        "turbo3" | "3" => 5,
        "turbo2" | "2" => 6,
        _ => 0,
    }
}

pub fn kv_k_mode() -> u32 {
    if let Ok(s) = std::env::var("STRATA_KV_K") { return parse_kv_mode(&s); }
    if let Ok(s) = std::env::var("STRATA_KV") {
        return match s.as_str() {
            "turbo4v3" | "turbo4v2" => 4, "turbo3v2" => 5,
            // "a-b" is a K/V pair ("f16-q8", the legacy "turbo4-3"): each side through the name table.
            other => match other.split_once('-') { Some((k, _)) => parse_kv_mode(k), None => parse_kv_mode(other) },
        };
    }
    u32::from(std::env::var_os("STRATA_KV_Q8").is_some())
}

pub fn kv_v_mode() -> u32 {
    if let Ok(s) = std::env::var("STRATA_KV_V") { return parse_kv_mode(&s); }
    if let Ok(s) = std::env::var("STRATA_KV") {
        return match s.as_str() {
            "turbo4v3" | "turbo3v2" => 5, "turbo4v2" => 6,
            other => match other.split_once('-') { Some((_, v)) => parse_kv_mode(v), None => parse_kv_mode(other) },
        };
    }
    u32::from(std::env::var_os("STRATA_KV_Q8").is_some())
}

/// Legacy symmetric view: the shared mode when K and V match, 10 for a mixed layout.
/// Callers that only care about "is the cache quantized at all" keep working.
pub fn kv_mode() -> u32 {
    let (k, v) = (kv_k_mode(), kv_v_mode());
    if k == v { k } else { 10 }
}

/// TurboQuant bits of a cache side in mode `m` (turbo3 = 5, turbo2 = 6, else 4).
pub(crate) fn tq_bits(m: u32) -> u32 { match m { 5 => 3, 6 => 2, _ => 4 } }

/// u16 words a cache buffer of `n` values at head width `hd` occupies in mode `m`.
/// Mode 5 (turbo3) stores 3*hd/8 code+sign bytes plus one 2-byte fp16 norm per started 128-value group per head.
pub(crate) fn kv_mode_words(m: u32, n: usize, hd: usize) -> usize {
    match m {
        1 => n * 17 / 32,
        2 | 4 | 6 => n * 9 / 32,
        7 => n * 11 / 32,
        5 => {
            let hd = hd.max(1);
            3 * n / 16 + (n / hd) * hd.div_ceil(128)
        }
        3 => n * 3 / 16,
        _ => n,
    }
}

/// `--kv q8`: KV cache rows in ggml q8_0 form (`kv_mode() == 1`).
pub fn kv_q8() -> bool { kv_mode() == 1 }

pub fn kv_turbo(mode: u32) -> bool { mode >= 4 && mode < 7 }

/// Backends without per-side K/V formats only handle a symmetric legacy layout. `kv_mode()` reports 10 for a
/// mixed layout, which would otherwise pass a `<= 3` guard and reach an `unreachable!` in the size helpers.
pub fn kv_legacy_symmetric(k: u32, v: u32) -> bool { k == v && k <= 3 }

/// `STRATA_GEMM_FMA`: force the CUDA-core FMA fallback in the f16 prefill kernels instead of the sm_70 tensor-core
/// path (`GEMM_TC` in kernels.cu), and on sm_75 instead of `m16n8k8` (`MMA_FMA`, see `turing_fma`; Turing cards without
/// tensor cores take it by default). It covers both the f16 prefill GEMM and the prefill attention (`attn_prefill_t`):
/// the attention's P staging tile is part of every request, so the shared-memory size does not depend on it.
/// Ignored on sm_80+, which always uses `mma.m16n8k16`.
pub fn gemm_fma() -> bool { std::env::var_os("STRATA_GEMM_FMA").is_some() }

/// Prefill attention query / key tile sizes in positions. `FA_BQ` is one warp's 16 query rows times the four warps
/// of the 128-thread block; `FA_BK` is the K/V tile depth and must stay a multiple of 32 for the sm_70 `m8n8k4`
/// and sm_80+ `m16n8k16` fragment loops. Injected into kernels.cu by `source()`, never edited there.
pub(crate) const FA_BQ: usize = 64;
pub(crate) const FA_BK: usize = 32;
/// Prefill GEMM K tile in halves (default, candidate C3 overrides it with `STRATA_GEMM_BK=32`). `GEMM_BM` lives in
/// `backend.rs` because the prefill tile-list builder shares it with Vulkan.
pub(crate) const GEMM_BK: usize = 64;
/// Row padding of the attention shared-memory tiles (`PQ = HD + 8`, `FA_BK + 8` in `attn_prefill_t`).
const ATTN_SMEM_PAD: usize = 8;

/// The kernel tunables `source()` injects as `#define`s. Kept together so a Rust-only edit cannot desync the
/// kernel, and so the C2/C3 candidates can be selected for a measurement window without a code change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tune {
    gemm_bk: usize,
    gemm_min_blocks: usize,
    /// M2-T5 candidate: widen the Q4_K header/scale read of the GEMV path to one 16-byte load (`GEMV_LOADW`).
    gemv_loadw: usize,
}

/// Graphs kept by `Gpu::graph`.
pub(crate) const GRAPHS_MAX: usize = 32;

impl Tune {
    /// The shipped values: `GEMM_BK = 64`, no minimum-block hint, the byte-for-byte `QI` load widths.
    #[cfg(test)]
    const fn def() -> Tune { Tune { gemm_bk: GEMM_BK, gemm_min_blocks: 1, gemv_loadw: 0 } }

    /// The window-selected candidates: `STRATA_GEMM_BK` (M2-T3 C3, a multiple of 8), `STRATA_GEMM_MIN_BLOCKS`
    /// (M2-T3 C2, `__launch_bounds__(·, n)` on `gemm_*`/`gemms_*`) and `STRATA_GEMV_LOADW` (M2-T5, 0 or 1).
    /// Invalid values fall back to the defaults.
    fn from_env() -> Tune {
        let gemm_bk = tuned(std::env::var("STRATA_GEMM_BK").ok().as_deref(), GEMM_BK, |v| v > 0 && v % 8 == 0);
        let gemm_min_blocks = tuned(std::env::var("STRATA_GEMM_MIN_BLOCKS").ok().as_deref(), 1, |v| (1..=8).contains(&v));
        let gemv_loadw = tuned(std::env::var("STRATA_GEMV_LOADW").ok().as_deref(), 0, |v| v <= 1);
        Tune { gemm_bk, gemm_min_blocks, gemv_loadw }
    }
}

/// `default` unless `v` parses to a value accepted by `valid`.
pub(crate) fn tuned(v: Option<&str>, default: usize, valid: impl Fn(usize) -> bool) -> usize {
    v.and_then(|s| s.trim().parse::<usize>().ok()).filter(|&x| valid(x)).unwrap_or(default)
}

/// Rows per warp: the family override (`STRATA_RPW_MOE`/`_DENSE`) first, then `STRATA_RPW`, then the shape default.
/// 1..=64 keeps a block's row loop bounded; anything else falls back one level, as `tuned` does.
pub(crate) fn rpw_from(global: Option<&str>, family: Option<&str>, default: usize) -> usize {
    let ok = |v: usize| (1..=64).contains(&v);
    family.and_then(|s| s.trim().parse().ok()).filter(|&v| ok(v))
        .or_else(|| global.and_then(|s| s.trim().parse().ok()).filter(|&v| ok(v)))
        .unwrap_or(default)
}

/// Threads per block of the integer GEMV: the family override first, then the global value, then 256. Only the
/// three warp counts the kernel's row mapping can tile are accepted (4/8/16 warps per block).
pub(crate) fn gemv_block_from(global: Option<&str>, family: Option<&str>) -> u32 {
    let ok = |v: u32| matches!(v, 128 | 256 | 512);
    family.and_then(|s| s.trim().parse::<u32>().ok()).filter(|&v| ok(v))
        .or_else(|| global.and_then(|s| s.trim().parse::<u32>().ok()).filter(|&v| ok(v)))
        .unwrap_or(256)
}

fn source(k_mode: u32, v_mode: u32, gemm_tc: bool) -> String { source_with(k_mode, v_mode, gemm_tc, Tune::from_env()) }

fn source_with(k_mode: u32, v_mode: u32, gemm_tc: bool, tune: Tune) -> String {
    let join = |v: Vec<String>| v.join(",");
    format!(
        "__device__ const unsigned long long iq2xs_grid[512] = {{{}}};\n\
         __device__ const unsigned long long iq2xxs_grid[256] = {{{}}};\n\
         __device__ const unsigned long long iq2s_grid[1024] = {{{}}};\n\
         __device__ const unsigned long long iq1s_grid[2048] = {{{}}};\n\
         __device__ const unsigned int iq3xxs_grid[256] = {{{}}};\n\
         __device__ const unsigned int iq3s_grid[512] = {{{}}};\n\
         __device__ const unsigned char ksigns_iq2xs[128] = {{{}}};\n\
         __device__ const signed char kvalues_iq4nl[16] = {{{}}};\n\
         __device__ const float tq_lut[4096] = {{{}}};\n\
          #define LLAMA_Q8 {}\n#define KV_MODE {}\n#define K_MODE {}\n#define V_MODE {}\n#define TQ_KBITS {}\n#define TQ_VBITS {}\n#define GEMM_TC {}\n\
         #define GEMM_BM {}\n#define GEMM_BK {}\n#define GEMM_MIN_BLOCKS {}\n#define GEMV_LOADW {}\n\
         #define FA_BQ {}\n#define FA_BK {}\n#define STRATA_HIP 0\n{}",
        join(IQ2XS_GRID.iter().map(|v| format!("{v:#x}ULL")).collect()),
        join(IQ2XXS_GRID.iter().map(|v| format!("{v:#x}ULL")).collect()),
        join(IQ2S_GRID.iter().map(|v| format!("{v:#x}ULL")).collect()),
        join(IQ1S_GRID.iter().map(|v| format!("{v:#x}ULL")).collect()),
        join(IQ3XXS_GRID.iter().map(|v| format!("{v:#x}u")).collect()),
        join(IQ3S_GRID.iter().map(|v| format!("{v:#x}u")).collect()),
        join(KSIGNS_IQ2XS.iter().map(|v| v.to_string()).collect()),
        join(KVALUES_IQ4NL.iter().map(|v| v.to_string()).collect()),
        join(crate::quant::TQ_LUT.iter().flatten().map(|v| format!("{v:e}f")).collect()),
        llama_numerics() as u8,
        k_mode as u8,  // legacy KV_MODE alias: the K half, for code not yet split
        k_mode as u8,
        v_mode as u8,
        tq_bits(k_mode),
        tq_bits(v_mode),
        gemm_tc as u8,
        GEMM_BM,
        tune.gemm_bk,
        tune.gemm_min_blocks,
        tune.gemv_loadw,
        FA_BQ,
        FA_BK,
        include_str!("kernels.cu"),
    )
}

/// Shared memory one `attn_prefill_*` launch requests: `FA_BQ` query rows, `FA_BK` K and `FA_BK` V rows at
/// `hd + 8` padded halves, plus the sm_70 P staging tile of `FA_BQ` x (`FA_BK` + 8) halves. The single place that
/// knows the `qs/ks/vs/ps` layout; both `dyn_shmem_need` and `attn_prefill_m` call it.
fn attn_prefill_smem(hd: usize) -> usize { attn_prefill_smem_bk(hd, FA_BK) }

/// `attn_prefill_smem` for a query tile of `bq` rows and K/V tile depth of `bk` keys.
pub(crate) const fn attn_prefill_smem_bq_bk(hd: usize, bq: usize, bk: usize) -> usize {
    let pq = hd + ATTN_SMEM_PAD;
    2 * (bq + 2 * bk) * pq + 2 * bq * (bk + ATTN_SMEM_PAD)
}

/// `attn_prefill_smem` for a K/V tile depth of `bk` keys (16 on Turing at head_dim 256, else `FA_BK`).
pub(crate) const fn attn_prefill_smem_bk(hd: usize, bk: usize) -> usize {
    attn_prefill_smem_bq_bk(hd, FA_BQ, bk)
}

// 128 queries and two 32-row K/V tiles. sm_80+ needs no Volta P staging tile.
const WIDE_FA_SMEM: usize = 2 * (128 + 2 * FA_BK) * (256 + ATTN_SMEM_PAD);

/// Host launch geometry `(bq, bk, threads, dynamic_smem)` for `attn_prefill_{hd}`, matching `FA_BQ_FOR`, `FA_BK_FOR`,
/// and `FA_THREADS_FOR` in `kernels.cu`.
pub(crate) const fn attn_prefill_geom(hd: usize, pascal: bool, turing: bool, llama: bool) -> (usize, usize, u32, usize) {
    if pascal && hd == 256 && !llama {
        (32, 16, 64, attn_prefill_smem_bq_bk(256, 32, 16))
    } else if turing && hd == 256 {
        (FA_BQ, 16, 128, attn_prefill_smem_bk(256, 16))
    } else {
        (FA_BQ, FA_BK, 128, attn_prefill_smem_bk(hd, FA_BK))
    }
}

/// Whether `attn_prefill_gather` has a variant for these heads: head_dim 256 and a query group (nh / nkv) the
/// kernel's switch names. Prefill keeps the tile sweep for any other layer rather than reach the kernel's trap.
pub(crate) fn attn_prefill_gather_fits(nh: usize, nkv: usize, hd: usize) -> bool {
    hd == 256 && nkv > 0 && nh % nkv == 0 && matches!(nh / nkv, 1 | 2 | 4 | 8 | 12 | 16)
}

/// Whether `attn_prefill_gather` reads a cache of these K/V modes: every stored format (0 to 7). The turbo modes
/// (4 to 6) hold rotated rows; the kernel rotates Q for the K dot product and inverse-transforms the V output.
pub(crate) fn attn_prefill_gather_reads_kv(k_mode: u32, v_mode: u32) -> bool { k_mode <= 7 && v_mode <= 7 }

/// `STRATA_CUDA_QSA_GATHER`: unset and `0` keep gather disabled, a positive integer is the exact prompt-position
/// threshold, `auto` opts into the `idx_top_k * factor` formula, and anything invalid fails closed with one diagnostic.
#[derive(Debug, Clone, Copy, PartialEq)]
enum QsaGatherPolicy {
    Disabled,
    Threshold(usize),
    Auto { factor: usize },
}

/// Default starting factor for `auto`; a heuristic suggested by Ampere/Qwen4 measurements, not a cross-GPU law.
const QSA_GATHER_AUTO_FACTOR_DEFAULT: usize = 50;

/// Pure parse of `STRATA_CUDA_QSA_GATHER` and `STRATA_CUDA_QSA_GATHER_FACTOR`. The second is read only in `auto`
/// mode; a numeric threshold keeps precedence over any factor setting. Invalid input fails closed to disabled.
fn parse_qsa_gather_policy(value: Option<&str>, factor: Option<&str>) -> (QsaGatherPolicy, Option<String>) {
    let value = value.map(str::trim);
    match value {
        None => (QsaGatherPolicy::Disabled, None),
        Some(v) if v.is_empty() => (QsaGatherPolicy::Disabled, Some(
            "STRATA_CUDA_QSA_GATHER is empty; CUDA QSA gather stays disabled".to_string())),
        Some("0") => (QsaGatherPolicy::Disabled, None),
        Some("auto") => {
            match factor.map(str::trim).filter(|v| !v.is_empty()) {
                None => (QsaGatherPolicy::Auto { factor: QSA_GATHER_AUTO_FACTOR_DEFAULT }, None),
                Some(f) => match f.parse::<usize>() {
                    Ok(n) if n > 0 => (QsaGatherPolicy::Auto { factor: n }, None),
                    Ok(_) => (QsaGatherPolicy::Disabled, Some(format!(
                        "STRATA_CUDA_QSA_GATHER_FACTOR={f}: factor must be a positive integer; CUDA QSA gather stays disabled"))),
                    Err(_) => (QsaGatherPolicy::Disabled, Some(format!(
                        "STRATA_CUDA_QSA_GATHER_FACTOR={f}: not a positive integer; CUDA QSA gather stays disabled"))),
                },
            }
        }
        Some(v) => match v.parse::<usize>() {
            Ok(n) if n > 0 => (QsaGatherPolicy::Threshold(n), None),
            Ok(_) => (QsaGatherPolicy::Disabled, Some(format!(
                "STRATA_CUDA_QSA_GATHER={v}: threshold must be positive; CUDA QSA gather stays disabled"))),
            Err(_) => (QsaGatherPolicy::Disabled, Some(format!(
                "STRATA_CUDA_QSA_GATHER={v}: not a positive integer or `auto`; CUDA QSA gather stays disabled"))),
        },
    }
}

/// Resolve the policy to a threshold: `Threshold` is exact, `Auto` multiplies the model's real QSA `idx_top_k` with
/// checked arithmetic, and an unsupported cache shape or a missing top-k keeps gather off. `idx_top_k == 0` means
/// the model has no QSA metadata to resolve against.
fn resolve_qsa_gather(policy: QsaGatherPolicy, idx_top_k: usize, supported: bool) -> Option<usize> {
    if !supported { return None; }
    match policy {
        QsaGatherPolicy::Disabled => None,
        QsaGatherPolicy::Threshold(n) => Some(n),
        QsaGatherPolicy::Auto { factor } => idx_top_k.checked_mul(factor).filter(|&t| t > 0),
    }
}

/// Shared memory one `attn_prefill_gather` launch requests: `G * hd` query values, four warp partials of `hd`, the
/// chunk's `G * C` scores (overwritten by their weights), and the `G` rescale / max / sum words. The single place that knows the layout;
/// the kernel's `ga_sm` carves the same buffer in the same order.
pub(crate) fn attn_prefill_gather_smem(g: usize, hd: usize) -> usize {
    const C: usize = 32;
    (g * hd + 4 * hd + g * C + 3 * g) * 4
}

/// Shared memory one `ink_attn_prefill_128_wm` launch requests: the FA tile at its fixed shapes (64 queries,
/// 32 keys, head_dim 128) plus the f32 score staging and the 64 x 32 relative-bias rows.
pub(crate) const INK_WM_SMEM: usize = attn_prefill_smem_bk(128, FA_BK) + 4 * FA_BQ * (FA_BK + ATTN_SMEM_PAD) + 4 * 64 * 32;

/// The user-facing error for a device `cc` with an NVRTC that cannot target it, `None` when the pair is fine.
/// CUDA 13 dropped Volta (and older), not Turing, so an sm_70 device must be compiled by NVRTC 12.x; saying it here keeps NVRTC's own
/// `invalid value for --gpu-architecture` from being the first thing the user sees.
fn arch_support_error(cc: (i32, i32), nvrtc: (i32, i32)) -> Option<String> {
    (cc < (7, 5) && nvrtc.0 >= 13).then(|| format!(
        "NVRTC {}.{} cannot compile for sm_{}{}: 13.x removed Volta (sm_70) support; install toolkit/NVRTC 12.x",
        nvrtc.0, nvrtc.1, cc.0, cc.1))
}

/// The user-facing error for a device older than Pascal sm_61, `None` for sm_61 and newer. The int8 prefill GEMM of
/// the CUDA-core path needs `__dp4a` (sm_61+). Pascal has no tensor cores and no `__nanosleep`: it compiles the
/// `MMA_FMA` source of the GTX 16 cards with `strata_nanosleep` for the mailbox waits, on 48 KB of shared memory a
/// block. Checked before anything is compiled.
fn min_arch_error(name: &str, cc: (i32, i32)) -> Option<String> {
    (cc < (6, 1)).then(|| format!(
        "{name} is sm_{}{}: the CUDA backend requires sm_61 or newer (Pascal, Volta, Turing, Ampere and later); \
         older cards have no __dp4a and are not supported",
        cc.0, cc.1))
}

/// The startup line for the device: arch always, plus the sm_70 prefill GEMM path (tensor cores vs FMA fallback).
/// `gemm_fma` is passed explicitly so the log reflects the cubin actually compiled, not the env at print time.
fn device_log(device: usize, name: &str, arch: &str, cc: (i32, i32), gemm_fma: bool) -> String {
    let path = match (cc, gemm_fma) {
        (c, _) if c < (7, 0) => " (Pascal, CUDA-core FMA)",  // no tensor cores: MMA_FMA and the __dp4a int8 GEMM
        (c, false) if c < (7, 5) => " (Volta, m8n8k4)",
        (c, true) if c < (7, 5) => " (Volta fallback)",
        (c, true) if c < (8, 0) => " (Turing, CUDA-core FMA)",
        (c, _) if c < (8, 0) => " (Turing, m16n8k8)",
        _ => "",  // sm_80+ always uses mma.m16n8k16
    };
    format!("cuda device {device}: {name}, {arch}{path}")
}

/// The Turing chips without tensor cores, TU116 and TU117: the GTX 16 series, MX450/MX550, the T400-T2000 workstation
/// and laptop cards and the CMP 30HX. CUDA does not report tensor cores, so the product name decides.
fn no_tensor_cores(name: &str) -> bool {
    const TU11X: [&str; 10] = ["MX450", "MX550", "T400", "T500", "T550", "T600", "T1000", "T1200", "T2000", "30HX"];
    name.contains("GTX 16") || name.split_whitespace().any(|w| TU11X.contains(&w))
}

/// Turing cards without tensor cores still execute `mma.sync` m16n8k8, but far slower than CUDA-core FMA: on a GTX
/// 1660 SUPER the f16 prefill ran ~3.5x slower than llama.cpp's. On sm_75 such a card, or `gemm_fma`
/// (`STRATA_GEMM_FMA`) on any sm_75 card, compiles the CUDA-core branch of `mma16816` instead (`MMA_FMA` in
/// kernels.cu, covering the f16 prefill GEMM and the prefill attention); `keep_tc` (`STRATA_GEMM_TC=1`) keeps the
/// tensor cores. Pascal (sm_61) always takes the CUDA-core branch: it has no tensor cores.
fn turing_fma(name: &str, cc: (i32, i32), gemm_fma: bool, keep_tc: bool) -> bool {
    (cc >= (6, 1) && cc < (7, 0)) || (cc == (7, 5) && !keep_tc && (gemm_fma || no_tensor_cores(name)))
}

// Keep the extra kernel out of the common CUDA/HIP name list. The actual
// backend parts are checked again at dispatch, before building any key lists.
fn chain_requested(flag: Option<&str>) -> bool { flag == Some("1") }

#[test]
fn prefill_chain_requires_explicit_opt_in() {
    for flag in [None, Some("0"), Some("true")] {
        assert!(!chain_requested(flag));
    }
    assert!(chain_requested(Some("1")));
    assert!(!kernel_names_with(false, true).iter().any(|n| n == "ds_transpose"));
}

/// The kernel source a device compiles: `source()`, with `#define MMA_FMA 1` in front when `turing_fma` picked the
/// CUDA-core branch. The define is part of the text the cubin cache key hashes, so the two variants never share a file.
fn device_source(k_mode: u32, v_mode: u32, gemm_tc: bool, mma_fma: bool) -> String {
    let src = source(k_mode, v_mode, gemm_tc);
    if mma_fma { format!("#define MMA_FMA 1\n{src}") } else { src }
}

/// Whether the device has int8 tensor cores, i.e. whether the `gemmi_*`/`gemmis_*` prefill GEMM exists in its cubin
/// and may be launched. Volta (sm_70) does not: the s8 `mma` shapes need sm_80, so the kernels are compiled out of
/// the sm_70 build (see the `#if __CUDA_ARCH__ >= 800` guards in kernels.cu) and dropped from the loaded name list.
/// This is the CUDA launch gate only: `Gpu::mmq` stays the pure type policy shared with Vulkan and the tests.
fn int8_gemm_arch(cc: (i32, i32)) -> bool { cc.0 >= 8 }

/// Make the quantized rows' buffer `need` bytes long, the old one beside the new, which holds no rows yet. With --vram-margin,
/// the smaller buffer goes back to the stream's pool before the floor check and the new allocation (which may reuse it in
/// stream order): holding both while growing (a short prompt, then a full chunk) needs old + new above the margin, more than
/// the lazy scratch reserve leaves. No sync, so this also holds inside a graph capture.
fn grow_q8<B>(q8: &mut (B, Option<[u64; 4]>), need: usize, margin: bool, len: impl Fn(&B) -> usize, alloc: impl Fn(usize) -> anyhow::Result<B>) -> anyhow::Result<()> {
    if len(&q8.0) >= need { return Ok(()); }
    if margin && len(&q8.0) >= 1 << 20 { *q8 = (alloc(1)?, None); }
    *q8 = (alloc(need)?, None);
    Ok(())
}

/// The dynamic shared memory a launch of kernel `name` can request, with its family for the startup log: the fixed
/// maximum of the attention prefill (`attn_prefill_smem`, the only place that knows the tile layout) and of the
/// decode GQA kernels (8 query slices per head group plus the cp.async K/V chunks at head_dim 128/256, `attn`),
/// `usize::MAX` for `gemvn_*` whose request depends on the tensor shape (`xq_smem * nt`, `gemv_cfg`), and `None`
/// for every kernel that never asks for more than the 48 KiB default (`attn_decode_*`, `attn_merge`, the rest).
pub(crate) fn dyn_shmem_need(name: &str) -> Option<(&'static str, usize)> {
    // attn_prefill_gather_wmma (HIP) keeps its tiles in static shared memory and launches with none dynamic.
    if name == "attn_prefill_gather_wmma" { return None }
    let family = if name.starts_with("attn_prefill_gather") { "attn_prefill_gather" }
        else if name.starts_with("attn_prefill") { "attn_prefill_*" }
        else if name.starts_with("attn_decode_gqa") { "attn_decode_gqa*" }
        else if name.starts_with("gemvn") || name.starts_with("gemvr") { "gemvn_*" }
        else if name.starts_with("mla_attn") { "mla_attn*" }
        else if name.starts_with("ink_attn_prefill_128_wm") { "ink_attn_prefill_128_wm" }
        else { return None };
    let need = match family {
        // One entry point, hd 256, G up to 16 (32 KiB at 16).
        "attn_prefill_gather" => attn_prefill_gather_smem(16, 256),
        // The paged instantiation shares the tile layout, so its name carries a `paged_` infix before the head_dim.
        "attn_prefill_*" => attn_prefill_smem(name["attn_prefill_".len()..].trim_start_matches("paged_").parse::<usize>().ok()?),
        "ink_attn_prefill_128_wm" => INK_WM_SMEM,
        "attn_decode_gqa*" => {
            let hd = name["attn_decode_gqa".len()..].trim_start_matches('4');
            let hd = hd.strip_prefix('_')?.parse::<usize>().ok()?;
            // attn_decode_gqa4_128 copies one K/V chunk, the generic kernel two: the larger value covers both, and
            // both are below the 48 KiB default at head_dim 64 and 128.
            let cp = if hd == 128 || hd == 256 { 2 * 2 * 32 * hd * 2 } else { 0 };
            8 * hd * 4 + cp
        }
        // The only shape-dependent request: picking the device ceiling keeps every legal launch possible.
        _ => usize::MAX,
    };
    Some((family, need))
}

/// The dynamic shared memory to opt in to for a function with `stat` bytes of static shared memory, or `None` to
/// leave the attribute alone because the 48 KiB default already covers the launch. `need` is clamped to the device
/// opt-in minus the static part: `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` cannot exceed what the
/// device allows for the block, and on Volta the opt-in ceiling is shared with the static usage (up to 2112 B in
/// `attn_decode_gqa_*`). A clamp below `need` makes the load succeed and a genuinely infeasible launch fail where
/// it is attempted, instead of the whole module failing to load.
fn dyn_shmem_optin(need: usize, stat: usize, optin: usize) -> Option<usize> {
    const DEFAULT: usize = 48 << 10;
    (need > DEFAULT).then(|| need.min(optin.saturating_sub(stat)))
}

/// `STRATA_SMEM_CARVEOUT`: the default `off` leaves the driver default, which the M2-T3 window measured as the
/// fastest (C1 was rejected); `policy` enables the R3 decision, `min` additionally picks the minimal fitting
/// carveout for the static-only GEMM families (C1's gemm half).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CarveoutMode { Off, Policy, Min }

fn carveout_mode_from(v: Option<&str>) -> CarveoutMode {
    match v.map(str::trim) {
        Some("policy") => CarveoutMode::Policy,
        Some("min") => CarveoutMode::Min,
        _ => CarveoutMode::Off,
    }
}

fn carveout_mode() -> CarveoutMode { carveout_mode_from(std::env::var("STRATA_SMEM_CARVEOUT").ok().as_deref()) }

/// The preferred shared-memory carveout percentage for a function, or `None` to leave the driver's default.
/// `dyn`/`stat` are one block's dynamic/static usage, `blocks_wanted` the number of blocks per SM the carveout is
/// meant to hold, `optin` the device's per-SM shared-memory maximum (96 KiB on the V100). Returns `None` when the
/// 48 KiB default already holds every wanted block (nothing to gain, e.g. the register-bound `gemm_*`) or when the
/// wanted blocks cannot fit at all (hd 256 attention: two blocks need 142 KiB). Otherwise the percentage is rounded
/// up so it never requests less than the launch needs, and clamped to `1..=100`.
fn carveout(dynamic: usize, stat: usize, blocks_wanted: usize, optin: usize) -> Option<i32> {
    const DEFAULT: usize = 48 << 10;
    if blocks_wanted == 0 || optin == 0 { return None; }
    let need = dynamic.checked_add(stat)?;
    if need == 0 { return None; }
    let total = need.checked_mul(blocks_wanted)?;
    if total <= DEFAULT { return None; }  // the default allocation already fits: request it nowhere
    (total <= optin).then(|| (total * 100).div_ceil(optin).clamp(1, 100) as i32)
}

/// The smallest carveout that still fits `need` bytes, used only by C1's `min` mode for the static-only GEMM
/// families: the driver's default allocation may reserve more shared memory than 27 KiB, and every KiB not carved
/// out is L1 for the weight stream.
fn carveout_min(need: usize, optin: usize) -> Option<i32> {
    (need > 0 && need <= optin).then(|| (need * 100).div_ceil(optin).clamp(1, 100) as i32)
}

/// The carveout to set on kernel `name`: `need` is its `dyn_shmem_need` (the launch's dynamic request, `None` for
/// kernels that use only static shared memory).
fn carveout_for(name: &str, need: Option<usize>, stat: usize, optin: usize, mode: CarveoutMode) -> Option<i32> {
    if mode == CarveoutMode::Off { return None; }
    let (dynamic, blocks) = match need {
        // hd 128 gains a second resident block at 96 KiB; hd 64 already fits two in the default; hd 256 cannot fit
        // two at all (`carveout` returns None), so the request leaves it unchanged.
        Some(v) if name.starts_with("attn_prefill") => (v, 2),
        Some(v) => (v, 1),
        None => (0, 1),
    };
    if let Some(p) = carveout(dynamic, stat, blocks, optin) { return Some(p); }
    let gemm = name.starts_with("gemm_") || name.starts_with("gemms_");
    (mode == CarveoutMode::Min && gemm).then(|| carveout_min(dynamic + stat, optin)).flatten()
}

/// One startup line per kernel family: the device's shared-memory opt-in (not a table), what the load set for the
/// family's largest static usage, and the preferred carveout. Quotable in an issue or PR as the numbers actually
/// observed on the card.
fn smem_log(family: &str, optin: usize, stat: usize, set: Option<usize>, carveout: Option<i32>) -> String {
    let dynamic = set.map_or_else(|| "default (48 KiB)".to_string(), |v| format!("{v} B"));
    let carveout = carveout.map_or_else(|| "default".to_string(), |p| format!("{p}%"));
    format!("cuda shared memory: opt-in {optin} B per block, {family}: {stat} B static, dynamic max {dynamic}, carveout {carveout}")
}

/// The kernel names to load from the cubin: the full list on sm_80+, without the int8 GEMM (`gemmi_*`, `gemmis_*` and
/// `gemmd_*`, 23 non-float types x 3 fewer names) on a device where that code is not compiled in. Pure so a CPU test can pin
/// both lists (394 / 325 names). `dp4a` adds the `gemmi_*`/`gemmis_*` names without `gemmd_*` (the TU11x and HIP
/// backends, which run the int8 GEMM on the integer dot rather than tensor cores).
pub(crate) fn kernel_names_with(sm80: bool, dp4a: bool) -> Vec<String> {
    let int8_i = move |&&t: &&GgmlType| (sm80 || dp4a) && !t.float_x();
    let int8_d = move |&&t: &&GgmlType| sm80 && !t.float_x();
    KERNELS.iter().map(|s| s.to_string())
        .chain(cfg!(feature = "cvec").then(|| "cvec_apply".to_string()))
        .chain(QTYPES.iter().flat_map(|&t| ["dequant", "dequant_h", "dequant_hg", "gemv", "gemvn", "moe_gemv", "gemm", "gemms", "gemmm"].map(|p| kname(p, t))))
        .chain(QTYPES.iter().flat_map(|&t| ["gemv", "gemvn", "moe_gemv"].map(|p| kname(p, t) + "_p")))
        .chain(QTYPES.iter().filter(|t| !t.float_x()).flat_map(|&t| [kname("gemvr", t), kname("gemvr", t) + "_p"]))
        .chain(QTYPES.iter().filter(int8_i).flat_map(|&t| [kname("gemmi", t), kname("gemmis", t)]))
        .chain(QTYPES.iter().filter(int8_d).map(|&t| kname("gemmd", t)))
        .chain(["gemm_x16", "vit_attn_x16"].into_iter().filter(move |_| sm80).map(String::from))
        .chain([64, 128, 256, 512].iter().flat_map(|h| [format!("attn_decode_{h}"), format!("attn_decode_gqa_{h}")]))
        .chain(["attn_decode_gqa4_128".to_string()])
        .chain(["kv_to_h", "q_to_h", "att_softmax", "att_scale", "blas_scatter", "x_gather_h", "x_gather_hg", "x_to_h", "blas_scatter_d"].map(String::from))
        .collect()
}

/// Cubin cache key: the compiled source, the target arch and the NVRTC version that produced it. The version is part
/// of it so a cubin written by another toolkit is never loaded (a 13.x sm_70 cubin must not hide the unsupported
/// toolkit, and machine code from an older compiler must not survive an upgrade). Detected NVRTC absent -> tag
/// `"unverified"`: any cached entry is then only reused without a version check, never in place of the missing-
/// library error below.
fn cache_key(src: &str, arch: &str, nvrtc: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (src, arch, nvrtc).hash(&mut h);
    h.finish()
}

/// The NVRTC part of the cubin key: toolkit version plus `STRATA_NVRTC_OPTS`. Kept separate from `ptx` so the tests
/// can derive the same key without compiling (and without a device).
fn nvrtc_tag(version: Option<(i32, i32)>, extra: &str) -> String {
    let v = version.map(|(maj, min)| format!("{maj}.{min}")).unwrap_or_else(|| "unverified".to_string());
    format!("{v} {extra}").trim_end().to_string()
}

/// Cubin directory: `STRATA_CUBIN_CACHE_DIR` when non-empty, else exactly the `expert_cache::cache_dir()` that
/// routing profiles and calibration use. This override is cubins-only: it never redirects `XDG_CACHE_HOME`,
/// `LOCALAPPDATA`, the profile files or the HIP paths.
fn cubin_cache_dir_from(override_dir: Option<&std::ffi::OsStr>) -> PathBuf {
    override_dir.filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(crate::expert_cache::cache_dir)
}

fn cubin_cache_dir() -> PathBuf {
    cubin_cache_dir_from(std::env::var_os("STRATA_CUBIN_CACHE_DIR").as_deref())
}

fn cubin_path(dir: &Path, src: &str, arch: &str, tag: &str) -> PathBuf {
    dir.join(format!("{:016x}.cubin", cache_key(src, arch, tag)))
}

/// A cache hit also refreshes mtime, so `prune_ptx` keeps a cubin that is still in use.
fn read_cached_cubin(path: &Path) -> Option<Vec<u8>> {
    let b = std::fs::read(path).ok()?;
    let _ = std::fs::File::options().append(true).open(path).and_then(|f| f.set_modified(SystemTime::now()));
    Some(b)
}

/// Publish through a temp file in the same directory and rename, so a reader can never see partial bytes.
/// Write failures stay non-fatal, exactly as with the old direct `fs::write`.
fn publish_cubin(dir: &Path, path: &Path, bytes: &[u8]) {
    let write = || -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        // The pid alone is not unique: two threads of one process (two devices of the same arch, or the tests)
        // can publish the same key at once and would rename each other's half-written file.
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let tmp = path.with_extension(format!("cubin.tmp-{}-{}", std::process::id(), SEQ.fetch_add(1, Relaxed)));
        let r = std::fs::write(&tmp, bytes).and_then(|_| std::fs::rename(&tmp, path));
        if r.is_err() { let _ = std::fs::remove_file(&tmp); }
        r
    };
    if let Err(e) = write() {
        crate::detail!("cubin cache: could not publish {}: {e}", path.display());
    }
}

/// Recheck after compiling: a cubin another process published while we compiled wins; otherwise publish ours.
fn cached_or_publish(dir: &Path, path: &Path, bytes: Vec<u8>) -> Vec<u8> {
    if let Some(existing) = read_cached_cubin(path) { return existing; }
    publish_cubin(dir, path, &bytes);
    bytes
}

/// Compile `src` to a cubin for `arch`, reusing `<cache_dir>/<hash>.cubin` when present. A cubin,
/// unlike PTX, needs no driver JIT at load (~6 s per start whenever the driver's own JIT cache missed). The hash
/// covers `(src, arch, NVRTC version + options)`; when NVRTC cannot be loaded the tag is `"unverified"`, so a cache
/// entry is no longer reusable and the run reports the missing library instead of silently reusing a cubin.
pub(crate) fn ptx(src: &str, arch: &str, cc: (i32, i32)) -> anyhow::Result<Ptx> {
    let nvrtc = nvrtc::version();
    // A device/NVRTC mismatch is fatal: no "CUDA init" context, or `backend::open` and the tests swallow it as a skip.
    if let Some(nv) = nvrtc {
        if let Some(msg) = arch_support_error(cc, nv) {
            return Err(anyhow::anyhow!("{msg}"));
        }
    }
    let tag = nvrtc_tag(nvrtc, &nvrtc::extra_opts());
    // Windows has no HOME: the cubins went to `.cache` in the working folder, unwritable from system32, and were
    // compiled again on every start. The override below keeps that directory separate from routing/calibration.
    let dir = cubin_cache_dir();
    let path = cubin_path(&dir, src, arch, &tag);
    if let Some(b) = read_cached_cubin(&path) { return Ok(Ptx::from_binary(b)); }
    // "CUDA init" lets `backend::open` fall back to Vulkan.
    if !nvrtc::present() { return Err(nvrtc::missing()).context("CUDA init"); }
    prune_ptx(&dir, Duration::from_secs(7 * 86400));
    crate::say!("compiling CUDA kernels for {arch} with NVRTC {tag} (first run only)");
    let b = nvrtc::cubin(src, arch)?;
    // Publication is atomic and rechecks first, so two processes that miss the same key only waste a compile.
    let b = cached_or_publish(&dir, &path, b);
    Ok(Ptx::from_binary(b))
}

/// Delete cached `.ptx`/`.cubin` files in `dir` not used for `age`; every kernel edit leaves a stale file behind.
/// Abandoned temp files from an interrupted publication are pruned on the same schedule.
fn prune_ptx(dir: &Path, age: Duration) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        let old = e.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|d| d > age);
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let cache = p.extension().is_some_and(|x| x == "ptx" || x == "cubin") || name.contains(".cubin.tmp-");
        if old && cache { let _ = std::fs::remove_file(p); }
    }
}

pub fn cfg(grid: (u32, u32), block: u32, smem: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (grid.0, grid.1, 1), block_dim: (block, 1, 1), shared_mem_bytes: smem }
}

/// Launch kernel `$name` with `cfg`; every argument is evaluated into a local so the builder can borrow it.
/// `STRATA_CUDA_SYNC`: wait for every kernel right after its launch, so a device error (reported at the next sync
/// otherwise) names the kernel that raised it. Debugging only: no graphs, and every launch pays a stream sync.
/// `STRATA_QSA_SCORE=old`: prefill chunks score with the per-8-rows `qsa_score` instead of `qsa_score_s` (A/B; the
/// scores are the same bits either way).
static QSA_SCORE_OLD: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("STRATA_QSA_SCORE").is_ok_and(|v| v == "old"));
/// `STRATA_QSA_SCORE_ROWS`: query rows a `qsa_score_s` CTA scores per key read, a multiple of 8 from 8 to 24 (the rows'
/// queries sit in the 48 KiB of shared memory every CUDA device gives a block without opt-in, 2 KiB a row). Default 16.
static QSA_SCORE_ROWS: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
    std::env::var("STRATA_QSA_SCORE_ROWS").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(16, |r| (r / 8 * 8).clamp(8, 24))
});
/// `STRATA_QSA_SCORE_CHECK=1` (prefill chunks): on the first 64 rows of each chunk, run `qsa_score` and `qsa_score_s`
/// and print how many scores differ in any bit (expected 0) and how many rows pick a different top-k block set.
static QSA_SCORE_CHECK: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("STRATA_QSA_SCORE_CHECK").is_ok_and(|v| v == "1"));
static SYNC_EACH: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_CUDA_SYNC").is_some());

/// `attn_host`: tokens and floats a token (nh * (hd + 2)) its mapped staging holds; queries, partials and positions,
/// shared by all layers (the stream runs them in turn), never freed since captured graphs keep their addresses.
const HA_T: usize = 64;
const HA_W: usize = 64 * 514;
// Registered pages can have a separate device address on Windows. The CPU callback
// needs the original mapping for both the KV cache and its staging buffers.
mod host_steps;
use host_steps::HostKv;
struct HostStage { buf: Buf, host: usize }

/// Queries, partials, positions, the mailbox (mapped) and the sequence counter (device).
static HA_STAGE: std::sync::Mutex<Option<(HostStage, HostStage, HostStage, Buf, Buf)>> = std::sync::Mutex::new(None);
static CTX: std::sync::Mutex<Vec<(u64, u64, usize, usize)>> = std::sync::Mutex::new(Vec::new());

/// `STRATA_KPROF`: device time of every kernel launch (CUDA events around it), summed by kernel name and launch shape
/// and printed when the `Gpu` drops. Debugging only: no graphs, and every launch waits for the stream. On a V100 the
/// total stayed within ~5% of the graphed decode time (Qwen4-35B-A3B: 10.8 vs 11.35 ms a token).
static KPROF: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_KPROF").is_some());
static KPROF_T: std::sync::Mutex<BTreeMap<String, (f64, u64)>> = std::sync::Mutex::new(BTreeMap::new());

fn kprof_dump() {
    let t = KPROF_T.lock().unwrap();
    let mut v: Vec<_> = t.iter().collect();
    v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    let tot: f64 = v.iter().map(|e| e.1.0).sum();
    eprintln!("kprof: {:<44} {:>10} {:>8} {:>9} {:>6}", "kernel", "total ms", "calls", "avg us", "%");
    for (n, (ms, c)) in v.iter().take(30) {
        eprintln!("kprof: {:<44} {:>10.2} {:>8} {:>9.2} {:>5.1}%", n, ms, c, ms * 1000.0 / *c as f64, 100.0 * ms / tot);
    }
    eprintln!("kprof: all kernels {:.2} ms over {} launches", tot, v.iter().map(|e| e.1.1).sum::<u64>());
}

macro_rules! launch {
    ($g:expr, $name:expr, $cfg:expr, $($a:expr),* $(,)?) => {{
        let f = $g.f($name);
        let mut b = $g.st().launch_builder(f);
        $( let v = $a; b.arg(&v); )*
        let kt = if *KPROF {
            let fl = Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC);
            Some(CudaTimer { stream: $g.st().clone(), start: $g.st().record_event(fl)?, end: $g.ctx.new_event(fl)? })
        } else { None };
        unsafe { b.launch($cfg) }.with_context(|| format!("launch {}", $name))?;
        if let Some(mut kt) = kt {
            kt.stop()?;
            $g.stream.synchronize().and_then(|_| $g.side.synchronize())?;
            let d = kt.elapsed()?;
            let mut m = KPROF_T.lock().unwrap();
            let cf = $cfg;
            let e = m.entry(format!("{} g{}x{}z{} b{}", $name, cf.grid_dim.0, cf.grid_dim.1, cf.grid_dim.2, cf.block_dim.0)).or_insert((0.0, 0));
            e.0 += d.as_secs_f64() * 1000.0;
            e.1 += 1;
        }
        if *SYNC_EACH {
            $g.stream.synchronize().and_then(|_| $g.side.synchronize()).with_context(|| format!("kernel {} failed", $name))?;
        }
    }};
}

mod blas;

/// rms_norm_rope's block: 128 threads for a head of 128 or less (the threads past n held 0 for block_sum, so the bits
/// are the same), else 256.
fn nr_block(n: usize) -> u32 { if n <= 128 { 128 } else { 256 } }

pub(crate) fn kname(prefix: &str, ty: GgmlType) -> String { format!("{prefix}_{}", ty.name().to_lowercase()) }

/// The UUID of every CUDA device in CUDA's order, the order `Gpu::new` counts in: `None` for a device the driver
/// gives none for, empty when CUDA does not load. No context is created. NVIDIA's Vulkan driver reports the same 16
/// bytes as `deviceUUID` (NVIDIA's simpleVulkan sample picks its CUDA device by comparing the two), so `Vk::new`
/// finds the card of a CUDA index with them.
pub fn device_uuids() -> Vec<Option<[u8; 16]>> {
    if !unsafe { sys::is_culib_present() } || result::init().is_err() { return vec![]; }
    // Looked up by hand: cudarc panics on a symbol the driver lacks, and this one came with CUDA 11.4.
    type GetUuid = unsafe extern "C" fn(*mut sys::CUuuid, sys::CUdevice) -> sys::CUresult;
    let get = unsafe { sys::culib().get::<GetUuid>(b"cuDeviceGetUuid_v2\0") }.ok().map(|f| *f);
    (0..result::device::get_count().unwrap_or(0)).map(|i| {
        let mut u = sys::CUuuid { bytes: [0; 16] };
        let ok = get.is_some_and(|f| result::device::get(i).is_ok_and(|d| unsafe { f(&mut u, d) } == sys::CUresult::CUDA_SUCCESS));
        ok.then(|| u.bytes.map(|b| b as u8))
    }).collect()
}

impl Gpu {
    pub fn new(device: usize) -> anyhow::Result<Gpu> {
        Self::with_kv_modes(device, kv_k_mode(), kv_v_mode())
    }

    fn with_kv_modes(device: usize, kv_k_mode: u32, kv_v_mode: u32) -> anyhow::Result<Gpu> {
        // `STRATA_CUDA_QSA_GATHER` and the auto factor, parsed once here; `Auto` resolves against the model's QSA top-k.
        let (qsa_policy, qsa_diag) = parse_qsa_gather_policy(
            std::env::var("STRATA_CUDA_QSA_GATHER").ok().as_deref(),
            std::env::var("STRATA_CUDA_QSA_GATHER_FACTOR").ok().as_deref());
        if let Some(diag) = qsa_diag { crate::say!("{diag}"); }
        anyhow::ensure!(!((kv_k_mode > 0 || kv_v_mode > 0) && llama_numerics()), "--llama-numerics requires --kv f16 for both keys and values");
        if !unsafe { sys::is_culib_present() } {
            return Err(anyhow::anyhow!(if cfg!(windows) { "no NVIDIA driver (nvcuda.dll)" } else { "no NVIDIA driver (libcuda.so)" })).context("CUDA init");
        }
        let ctx = CudaContext::new(device).context("CUDA init")?;
        unsafe { ctx.disable_event_tracking() };
        let (maj, min) = ctx.compute_capability()?;
        // "CUDA init" so that `backend::open` falls back to Vulkan (naming this error) and the tests skip the backend.
        if let Some(msg) = min_arch_error(&ctx.name().unwrap_or_default(), (maj, min)) {
            return Err(anyhow::anyhow!("{msg}")).context("CUDA init");
        }
        let int8_mma = maj >= 8;
        let pascal = maj < 7;
        let max_optin = ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
            .unwrap_or(48 << 10).max(48 << 10) as u32;
        let arch: &'static str = Box::leak(format!("sm_{maj}{min}").into_boxed_str());
        let gemm_fma = gemm_fma();
        let name = ctx.name().unwrap_or_default();
        let mma_fma = turing_fma(&name, (maj, min), gemm_fma, std::env::var_os("STRATA_GEMM_TC").is_some());
        let fma_path = if pascal || (maj, min) >= (7, 5) { mma_fma } else { gemm_fma };  // the branch actually compiled
        crate::say!("{}", device_log(device, &name, arch, (maj, min), fma_path));
        let stream = ctx.new_stream()?;
        // Volta without STRATA_GEMM_FMA compiles the m8n8k4 path; Pascal and Turing the CUDA-core one (GEMM_TC 0).
        let src = device_source(kv_k_mode, kv_v_mode, !gemm_fma && ((maj, min) >= (7, 0) && (maj, min) < (7, 5)), mma_fma);
        let chain = chain_requested(std::env::var("STRATA_DS_PREFILL_CHAIN").ok().as_deref());
        let hc = chain && std::env::var("STRATA_DS_PREFILL_RESIDENT").as_deref() == Ok("1");
        let src = if hc { format!("{src}\n{}", include_str!("ds_hc.cu")) } else { src };
        let src = if chain { format!("#define STRATA_DS_PREFILL_CHAIN 1\n{src}") } else { src };
        let module = ctx.load_module(ptx(&src, arch, (maj, min))?).context("load cubin")?;
        let i8_gemm = int8_gemm_arch((maj, min));
        let dp4a_gemm = mma_fma && std::env::var_os("STRATA_NO_DP4A").is_none();
        if dp4a_gemm {
            let attn = if pascal { "FP32 CUDA-core" } else { "f16x2" };
            crate::detail!("cuda device {device}: {} native __dp4a prefill GEMM + {attn} prefill attention enabled", if pascal { "Pascal" } else { "TU11x" });
        }
        let turing = !int8_mma && (maj, min) >= (7, 5);
        // The per-block dynamic shared memory ceiling the driver reports: 96 KiB on Volta per the roadmap, but
        // possibly less (reserve), and shared with the function's static part. Never a constant.
        let optin = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)? as usize;
        let mut fns = HashMap::new();
        // Per family: the largest static usage, dynamic opt-in and carveout seen, logged once after the load.
        let mut smem: BTreeMap<&'static str, (usize, Option<usize>, Option<i32>)> = BTreeMap::new();
        let carveout_mode = carveout_mode();
        for n in kernel_names_with(i8_gemm, dp4a_gemm).into_iter().chain(["nemo_kv_rows".to_string(), "nemo_attn_tc".to_string(), "nemo_read".to_string(), "nemo_write".to_string(), "nemo_kv".to_string(), "nemo_attn".to_string(), "nemo_attn_chunk".to_string(),
            "nemo_scores".to_string(), "nemo_select".to_string(), "nemo_attend".to_string(),
            "nemo_l2".to_string(), "nemo_scan".to_string(), "nemo_norm".to_string(), "nemo_q8k".to_string(), "nemo_iq".to_string(), "nemo_relu_sqr".to_string(), "cascade_conv".to_string(), "cascade_scan".to_string(), "minicpm5_moe_route".to_string(), "minicpm5_router_topk".to_string(), "minicpm5_sigmoid_mul".to_string(),
            "rope_neox_qk".to_string(), "cpm_gu".to_string(), "cpm_d4".to_string(), "cpm_d6".to_string(), "cpm_qkvg".to_string(), "cpm_out".to_string(), "rms_norm_rope_pairs".to_string()]) {
            let f = module.load_function(&n).with_context(|| format!("kernel {n}"))?;
            let stat = f.shared_size_bytes().with_context(|| format!("static shared memory of {n}"))?.max(0) as usize;
            let need = dyn_shmem_need(&n);
            // Turing (64 KB) runs head_dim 256 prefill attention at 16 keys; Pascal (48 KB, default numerics) runs it
            // at 32 queries / 16 keys (FA_BQ_FOR / FA_BK_FOR in kernels.cu).
            let need = match need {
                Some((fam, _)) if (n == "attn_prefill_256" || n == "attn_prefill_paged_256") && (turing || (pascal && !llama_numerics())) => {
                    Some((fam, attn_prefill_geom(256, pascal, turing, llama_numerics()).3))
                }
                x => x,
            };
            let set = need.and_then(|(_, need)| dyn_shmem_optin(need, stat, optin));
            if let Some(v) = set {
                f.set_attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, v as i32)
                    .with_context(|| format!("set dynamic shared memory on {n}: {stat} B static, {optin} B device opt-in"))?;
            }
            // The preferred carveout is a Volta knob (128 KiB unified L1/shared, 96 KiB max shared): sm_80+ keeps the
            // driver default so its codegen and cache split stay exactly as before (AGENTS.md).
            let co = if maj == 7 { carveout_for(&n, need.map(|(_, v)| v), stat, optin, carveout_mode) } else { None };
            if let Some(p) = co {
                f.set_attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, p)
                    .with_context(|| format!("set preferred carveout on {n}: {p}% of {optin} B"))?;
            }
            if let Some((family, _)) = need {
                let e = smem.entry(family).or_insert((stat, None, None));
                e.0 = e.0.max(stat);
                e.1 = e.1.max(set);
                e.2 = e.2.max(co);
            }
            fns.insert(n, f);
        }
        if maj >= 8 && kv_k_mode == 0 && kv_v_mode == 0 && optin >= WIDE_FA_SMEM
            && !llama_numerics() && std::env::var("STRATA_CUDA_WIDE_FA").as_deref() != Ok("0") {
            let f = module.load_function("attn_wide_256")?;
            if f.shared_size_bytes()?.max(0) as usize + WIDE_FA_SMEM <= optin {
                f.set_attribute(sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, WIDE_FA_SMEM as i32)?;
                fns.insert("attn_wide_256".into(), f);
            }
        }
        for (family, (stat, set, co)) in &smem { crate::detail!("{}", smem_log(family, optin, *stat, *set, *co)); }
        if chain {
            fns.insert("ds_transpose".to_string(), module.load_function("ds_transpose").context("kernel ds_transpose")?);
        }
        if hc {
            for k in DS_HC { fns.insert(k.to_string(), module.load_function(k).with_context(|| format!("kernel {k}"))?); }
        }
        if maj >= 8 && !llama_numerics() && std::env::var("STRATA_NEMO_WY").as_deref() == Ok("1") {
            let wy = ctx.load_module(ptx(include_str!("nemo_wy.cu"), arch, (maj, min))?)?;
            for k in ["k_gdp_wy_prep_c16", "k_gdp_wy_scan_c16", "nemo_relu_q8", "nemo_scores_tiled"] {
                fns.insert(k.to_string(), wy.load_function(k).with_context(|| format!("kernel {k}"))?);
            }
        }
        let flags = InkFlags::from_env();
        if kv_k_mode == 1 && kv_v_mode == 1 && flags.attn_q8_hd128 {
            let name = "ink_attn_q8_hd128";
            fns.insert(name.to_string(), module.load_function(name).with_context(|| format!("kernel {name}"))?);
        }
        let q8 = std::sync::Mutex::new((stream.alloc_zeros::<u8>(1)?, None));
        let am = stream.alloc_zeros(128 * AMAX_PARTS)?;
        let ring = std::sync::Mutex::new(UploadRing::new(unsafe { ctx.alloc_pinned::<u8>(RING)? }));
        let wait_policy = WaitPolicy::from_env();
        let done = ctx.new_event(wait_policy.event_flags())?;
        let sms = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as usize;
        let g = Gpu { #[cfg(test)] graph_n: Default::default(), ctx, side: stream.fork()?, copy: stream.fork()?, in_copy: Default::default(), copy_ev: Default::default(), stream, nb: AtomicUsize::new(usize::MAX), adapters: Default::default(), fns, i8_gemm, dp4a_gemm, q8, prefill_input: Default::default(), moe_gate_q8: Default::default(), gd: Default::default(), sk: Default::default(), xh: Default::default(), xk: Default::default(), skc: Default::default(), sms, kv_mode: if kv_k_mode == kv_v_mode { kv_k_mode } else { 10 }, kv_k_mode, kv_v_mode, qsa_policy, qsa_auto_log: Default::default(), flags, int8_mma, turing, pascal, max_smem: max_optin, am, tk_part: Default::default(), tk_out: Default::default(), graphs: Default::default(), graphs_full: Default::default(), capturing: Default::default(), blas: Default::default(), ring, marks: Default::default(), host_events: Default::default(), timeline: Default::default(), done, wait_policy, lag: Default::default(), fr: Default::default(), cs: Default::default(), mla_part: Default::default(), pinned: Default::default(), margin: AtomicUsize::new(0) };
        LIVE_GPUS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(g)
    }

    fn f(&self, name: &str) -> &CudaFunction { &self.fns[name] }

    /// The rope frequencies base^(-2i / n_rot) as rms_norm_rope computes them in f64 (slow on consumer cards), made
    /// once by the rope_freq kernel. While a graph is captured, a missing table gives 0 (the kernel computes them
    /// itself) and is made after the capture, which `graph` then repeats.
    fn rope_fr(&self, base: f32, n_rot: usize) -> anyhow::Result<u64> {
        let mut fr = self.fr.lock().unwrap();
        if let Some(t) = fr.0.get(&(base.to_bits(), n_rot)) { return Ok(self.ptr(t)); }
        if self.stream.capture_status()? != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
            fr.1.push((base, n_rot));
            return Ok(0);
        }
        self.check_floor(8 * (n_rot / 2).max(1))?;
        let t = self.stream.alloc_zeros::<f64>((n_rot / 2).max(1))?;
        let p = self.ptr(&t);
        let mut b = self.stream.launch_builder(self.f("rope_freq"));
        let (bs, nr) = (base, n_rot as i32);
        b.arg(&p); b.arg(&bs); b.arg(&nr);
        unsafe { b.launch(cfg((1, 1), 256, 0)) }.context("launch rope_freq")?;
        if self.cs.get().is_none() {
            self.check_floor(4 * 2 * ROPE_CS)?;  // exactly 1 MiB: at the floor's threshold
            let _ = self.cs.set(self.stream.alloc_zeros::<f32>(2 * ROPE_CS)?);
        }
        self.stream.synchronize()?;
        fr.0.insert((base.to_bits(), n_rot), t);
        Ok(p)
    }

    /// The rope_cs table of nt tokens (positions as rms_norm_rope reads them), or 0 (the kernel computes them itself):
    /// no fr table yet, too many tokens, or inside `batch` (two streams would share the scratch).
    fn rope_cs(&self, step: u64, kvt: u64, nt: usize, n_rot: usize, fr: u64) -> anyhow::Result<u64> {
        let n = nt * (n_rot / 2);
        let Some(cs) = self.cs.get() else { return Ok(0) };
        if fr == 0 || n == 0 || n > ROPE_CS || self.nb.load(Relaxed) != usize::MAX { return Ok(0); }
        let cs = self.ptr(cs);
        launch!(self, "rope_cs", cfg((n.div_ceil(256) as u32, 1), 256, 0), cs, step, kvt, nt as i32, n_rot as i32, fr);
        Ok(cs)
    }

    /// The stream for the next launch: inside `batch`, odd launches go to `side`.
    fn st(&self) -> &Arc<CudaStream> {
        let n = self.nb.load(Relaxed);
        if n >= BESIDE { return &self.stream; }
        self.nb.store(n + 1, Relaxed);
        if n % 2 == 1 { &self.side } else { &self.stream }
    }

    pub fn ptr<T>(&self, s: &CudaSlice<T>) -> u64 { s.device_ptr(&self.stream).0 }

    /// The address of the scratch buffer `b` of `bytes`, allocated by the first call.
    fn lazy(&self, b: &Lazy, bytes: usize) -> anyhow::Result<u64> {
        let mut b = b.lock().unwrap();
        if b.is_none() {
            self.check_floor(bytes)?;
            *b = Some(self.stream.alloc_zeros(bytes)?);
        }
        Ok(self.ptr(b.as_ref().unwrap()))
    }

    /// Device addresses of the scratch buffers a graph capture can make or grow, 0 for one not made yet. They are
    /// allocated in stream order, so inside a capture the graph holds the allocation (see `graph`).
    fn lazy_bufs(&self) -> [u64; 6] {
        let p = |b: &Lazy| b.lock().unwrap().as_ref().map_or(0, |b| self.ptr(b));
        [
            p(&self.gd), p(&self.sk), p(&self.xh), p(&self.skc),
            self.moe_gate_q8.lock().unwrap().as_ref().map_or(0, |g| self.ptr(&g.0)),
            self.ptr(&self.q8.lock().unwrap().0),
        ]
    }

    /// After a capture whose graph never ran: forget the scratch buffers made or grown since `before` (`lazy_bufs`), so
    /// that the next call makes its own, and which rows the capture noted as converted. Leaked, not dropped: nothing was
    /// allocated at those addresses, and cudarc would return the failed free from a later, unrelated call. `spare` takes
    /// the place of the int8 rows: made before the capture, as there may be no memory for it now.
    fn reset_lazy(&self, before: [u64; 6], spare: CudaSlice<u8>) {
        let now = self.lazy_bufs();
        for (i, b) in [&self.gd, &self.sk, &self.xh, &self.skc].into_iter().enumerate() {
            if now[i] != before[i] { b.lock().unwrap().take().map(CudaSlice::leak); }
        }
        *self.xk.lock().unwrap() = None;
        let mut gate = self.moe_gate_q8.lock().unwrap();
        if now[4] != before[4] { gate.take().map(|g| g.0.leak()); }
        if let Some(g) = gate.as_mut() { g.1 = None; }
        let mut q8 = self.q8.lock().unwrap();
        q8.1 = None;
        if now[5] != before[5] { std::mem::replace(&mut q8.0, spare).leak(); }
    }

    pub fn zeros_slice<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(&self, n: usize) -> anyhow::Result<CudaSlice<T>> {
        Ok(self.stream.alloc_zeros::<T>(n.max(1))?)
    }

    /// GEMV column count (a multiple of 32 and of the type's block) and kernel name: a partial last super-block
    /// (cols % 256 != 0) takes the `_p` kernel, keeping its tail out of the full-row one.
    fn gemv_cols(prefix: &str, ty: GgmlType, cols: usize) -> anyhow::Result<(i32, String)> {
        let b = ty.block_elems().max(32);
        if cols % b != 0 { bail!("{} tensor with {cols} columns: GEMV needs a multiple of {b}", ty.name()); }
        Ok((cols as i32, kname(prefix, ty) + if cols % 256 != 0 { "_p" } else { "" }))
    }

    /// Whether the prefill GEMM for `ty` runs on int8 tensor cores (X quantized to int8 per 32) rather than f16.
    /// `STRATA_MMQ=q5_k,q6_k,..` overrides the default list.
    /// Type policy only: the CUDA launcher additionally requires the arch to have int8 tensor cores (`gemm_raw`), so
    /// a consumer of the decision must use `Backend::mmq`, which the CUDA backend overrides with `int8_gemm_arch`.
    pub fn mmq(ty: GgmlType) -> bool {
        // IQ2_XS (and IQ2_S) has a scale per 16: its int8 path spends as long scaling mma results as in the mma, and loses to f16 (#31).
        !Self::float_ty(ty) && std::env::var("STRATA_MMQ").map(|v| v.split(',').any(|t| t == ty.name())).unwrap_or(!matches!(ty, GgmlType::IQ2XS | GgmlType::IQ2S) || llama_numerics())
    }

    /// `mmq` on this device. The dp4a path (TU11x, no int8 tensor cores) takes IQ2_XS and IQ2_S too: #31's cost, scaling
    /// the per-16 tensor-core results, does not apply to `__dp4a`, and the alternative there is the FMA-emulated f16 GEMM
    /// (GTX 1660 SUPER, IQ2_XS `ffn_gate_exps`: 1.47 -> 4.30 TFLOP/s). `STRATA_MMQ` still decides when it is set.
    fn mmq_on(&self, ty: GgmlType) -> bool {
        Self::mmq(ty) || (self.dp4a_gemm && matches!(ty, GgmlType::IQ2XS | GgmlType::IQ2S) && std::env::var_os("STRATA_MMQ").is_none())
    }

    /// Whether a GEMM of `ty` with `cols` columns reads its input quantized to int8.
    fn int8_x(&self, ty: GgmlType, cols: usize) -> bool {
        ((self.i8_gemm && self.int8_mma) || self.dp4a_gemm) && self.mmq_on(ty) && cols.is_multiple_of(128)
    }

    fn gemm_raw(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, wd: u64, nd: usize, x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32, w_scale: f32, relu: Option<f32>) -> anyhow::Result<()> {
        // Partial super-blocks (Q2_0's 640 columns, BF16's 320) are fine: K steps are 64 deep.
        if cols % 64 != 0 { bail!("{} matrix with {cols} columns: GEMM needs a multiple of 64", ty.name()); }
        if n_tiles == 0 { return Ok(()); }
        let grid = (rows.div_ceil(64) as u32, n_tiles as u32);
        // A dense GEMM of few blocks (hc_*_inject: 4 rows, 8 blocks) runs as gemms_*/gemmis_*, 32 positions a block
        // instead of 128: four times the blocks, the same sums.
        // So does one of at most 32 positions (batched decode): the same blocks, a quarter of the positions in each.
        let sm = tiles == 0 && (grid.0 * grid.1 < 112 || nd <= 32);
        let grid = if sm { (grid.0, nd.div_ceil(32) as u32) } else { grid };
        let moe_gate = act & MOE_GATE_X != 0;
        let (same, batched, act) = (act & SAME_X != 0, act & BATCHED != 0, act & 3);
        // Inside `batch` each launch takes the next stream (`st`). An op of several launches (split K and its sum,
        // x_to_f16 and gemmm) must keep them all on its first launch's stream, with that stream's scratch slot: else
        // the second launch runs on the other stream, beside the first (the batched DeltaNet GEMMs gave other bits
        // from run to run).
        let n0 = self.nb.load(Relaxed);
        let odd = n0 < BESIDE && n0 % 2 == 1;
        let pin = || if n0 < BESIDE { self.nb.store(n0, Relaxed) };
        let int8 = self.int8_x(ty, cols);
        let mut q8 = self.q8.lock().unwrap();
        let mut gate = moe_gate.then(|| self.moe_gate_q8.lock().unwrap());
        let q8 = if let Some(gate) = gate.as_deref_mut() {
            if !same {
                if let Some(cache) = gate.as_mut() { cache.1 = None; }
            }
            if int8 {
                if gate.is_none() { *gate = Some((self.stream.alloc_zeros::<u8>(1)?, None)); }
                gate.as_mut().unwrap()
            } else { &mut *q8 }
        } else { &mut *q8 };
        let key = Some([x, x_stride as u64, n_x as u64, cols as u64]);
        let reuse = same && q8.1 == key;
        // Without SAME_X x may hold new rows: the f16 copy of an earlier gemmm_* must not serve a later SAME_X GEMM
        // (an int8 or tile-list GEMM converts nothing, so its x would match the old key).
        if !same { *self.xk.lock().unwrap() = None; }
        // The q8 lock also serializes submission to the shared cuBLAS scratch on the main stream.
        if nd >= 1024 && tiles == 0 && !batched && !moe_gate && n0 == usize::MAX
            && self.try_blas(ty, rows, cols, wd, nd, x, x_stride, y, y_stride, act, w_scale)?
        {
            if !same { q8.1 = None; }
            return Ok(());
        }
        // The int8 path loads q8 rows 16 bytes at a time: their stride (cols * 11 / 8) is aligned only for cols % 128 == 0.
        // A gemm inside a batch cannot quantize x (the quantize and the gemm would land on different streams): when
        // the cached q8 rows are not x's (or, without SAME_X, may not be), use the f16 kernel. Volta and Turing have no int8 tensor-core mma: there the
        // kernels are not loaded (`i8_gemm`), so this gate must dominate `STRATA_MMQ`; they take the f16 gemm_*/gemms_*.
        if !int8 || (!reuse && self.nb.load(Relaxed) < BESIDE) {
            if !same { q8.1 = None; }
            // A batched decode step of few blocks (an f16-path type such as BF16: k_proj is 16 blocks of 64 rows,
            // ffn_down 40, on 28 SMs) splits its K steps into segments so the weights stream from more blocks at once;
            // gemm_splitk_sum adds the segments in a fixed order. The order differs from one segment's.
            // A batched step of 33 to 64 positions: one block of 64 (gemmm_*), not two of 32 (each weight read twice)
            // or the big tile of 128 (half its warps idle, 128 registers: two blocks a SM).
            let md = batched && tiles == 0 && xrow == 0 && nd > 32 && nd <= 64 && nd * cols <= XH_SLOT;
            let (kn, grid) = if md { ("gemmm", (grid.0, 1)) } else { (if sm { "gemms" } else { "gemm" }, grid) };
            // gemmm_* reads x as halves (X is a quarter of the L2 traffic of a 64-position step in f32, half in f16).
            let (x, x_stride) = if md {
                let xh = self.lazy(&self.xh, 2 * 2 * XH_SLOT)? + if odd { 2 * XH_SLOT as u64 } else { 0 };  // 8 MiB
                // k and v after q, up after gate: SAME_X promises x still holds what was converted.
                let key = Some([x, x_stride as u64, nd as u64, cols as u64, xh]);
                let mut xk = self.xk.lock().unwrap();
                if !(same && *xk == key) {
                    pin();
                    launch!(self, "x_to_f16", Self::grid(nd * cols / 4), x, x_stride as i32, nd as i32, cols as i32, xh);
                    *xk = key;
                }
                (xh, cols)
            } else { (x, x_stride) };
            let ks = if batched && (sm || md) && tiles == 0 && xrow == 0 {
                let target = std::env::var("STRATA_SPLITK").ok().and_then(|v| v.parse().ok()).unwrap_or(SPLITK_PER_SM * self.sms);
                target.div_ceil(grid.0 as usize * grid.1 as usize).min(8).min(cols / 64 / 4).min(SPLITK_SLOT / (nd * rows)).max(1)
            } else { 1 };
            if ks > 1 {
                let part = self.lazy(&self.sk, 4 * 2 * SPLITK_SLOT)? + if odd { 4 * SPLITK_SLOT as u64 } else { 0 };  // 16 MiB
                let mut c = cfg(grid, 2 * GEMM_BM as u32, 0);
                c.grid_dim.2 = ks as u32;
                // gemmm_* adds the segments itself (its last segment of a tile to finish); gemms_* takes gemm_splitk_sum.
                if md && rows % 4 == 0 && (grid.0 * grid.1) as usize <= SPLITK_TILES {
                    let cnt = self.lazy(&self.skc, 4 * 2 * SPLITK_TILES)? + if odd { 4 * SPLITK_TILES as u64 } else { 0 };  // 2 KiB
                    pin();
                    launch!(self, &kname(kn, ty), c,
                        0u64, wd, nd as i32, x, x_stride as i32, 0u64, part, rows as i32, rows as i32, (cols / 64) as i32, 0i32, w_scale, y, y_stride as i32, act, cnt);
                    return Ok(());
                }
                pin();
                launch!(self, &kname(kn, ty), c,
                    0u64, wd, nd as i32, x, x_stride as i32, 0u64, part, rows as i32, rows as i32, (cols / 64) as i32, 0i32, w_scale);
                pin();
                launch!(self, "gemm_splitk_sum", Self::grid(nd * rows), part, ks as i32, nd as i32, rows as i32, y, y_stride as i32, act);
                return Ok(());
            }
            if md {
                pin();
                launch!(self, &kname(kn, ty), cfg(grid, 2 * GEMM_BM as u32, 0),
                    tiles, wd, nd as i32, x, x_stride as i32, xrow, y, y_stride as i32, rows as i32, (cols / 64) as i32, act, w_scale, 0u64, 0i32, 0i32, 0u64);
                return Ok(());
            }
            pin();
            launch!(self, &kname(kn, ty), cfg(grid, 2 * GEMM_BM as u32, 0),
                tiles, wd, nd as i32, x, x_stride as i32, xrow, y, y_stride as i32, rows as i32, (cols / 64) as i32, act, w_scale);
            // Tile lists: gemm_* skips the tiles of at most 32 positions, which gemms_* takes.
            if tiles != 0 {
                pin();
                launch!(self, &kname("gemms", ty), cfg(grid, 2 * GEMM_BM as u32, 0),
                    tiles, wd, nd as i32, x, x_stride as i32, xrow, y, y_stride as i32, rows as i32, (cols / 64) as i32, act, w_scale);
            }
            return Ok(());
        }
        // Only SAME_X promises that x still holds what was quantized: the same address can hold new rows.
        if !same { q8.1 = None; }
        let xq = if let Some(lim) = relu {
            // q8.1 stays invalid: x still holds the pre-activation rows.
            self.q8_room(q8, self.q8_need(ty, cols, n_x).unwrap())?;
            let ptr = self.ptr(&q8.0);
            launch!(self, "nemo_relu_q8", cfg((n_x as u32, 1), 256, 0), x, ptr, cols as i32, lim);
            ptr
        } else {
            self.q8_x(q8, ty, cols, n_x, x, x_stride)?.expect("int8 GEMM without a quantized x")
        };
        // A step of a batch of requests: at most 64 rows of x, no tile list.
        if self.i8_gemm && batched && tiles == 0 && xrow == 0 && nd <= 64 {
            let pb = nd.next_power_of_two().max(8);
            let xw = if pb >= 32 { 128 } else { 4096 / pb };  // GEMMD_XW
            let ks = if rows <= if nd > 32 { GEMMD_SPLIT_ROWS / 2 } else { GEMMD_SPLIT_ROWS } && cols >= 2 * xw { 2 } else { 1 };
            // Up to 16 positions, split the columns further so the launch has about 256 blocks, at most 8 segments,
            // each at least one window. Measured on an RTX 3060, Q8_0, 16 positions: 2048 x 6144 128 -> 104 us (8
            // segments), 4096 x 4096 175 -> 126 us (8), 12288 x 2048 185 -> 169 us (4); Qwen3.5-2B batch_speed 16
            // rows 20.0 -> 19.3 ms a step. At 32 positions the step lost 0.5 ms (24.1 -> 24.6) and at 64 the GEMM.
            let ks = if ks > 1 && nd <= 16 {
                256usize.div_ceil(rows.div_ceil(128)).next_power_of_two().clamp(2, 8).min(cols / xw)
                    .min(2 * 64 * GEMMD_SPLIT_ROWS / (nd * rows))  // scr holds the sums of every segment
            } else { ks };
            // The launches of a stream run in order, so each stream has a slot (`st`: the odd launches of a batch go to `side`).
            let slot = self.lazy(&self.gd, 2 * GEMMD_SLOT)? + if odd { GEMMD_SLOT as u64 } else { 0 };  // about 16 MiB: 2 x GEMMD_SPLIT_ROWS x 64 float segments
            pin();
            launch!(self, &kname("gemmd", ty),
                cfg(((ks * rows.div_ceil(128)) as u32, 1), 256, (2 * pb * (xw + 32 + xw / 8 + xw / 4) + pb / 2 * (xw / 32) * 32) as u32),
                wd, xq, nd as i32, pb as i32, ks as i32, slot + (GEMMD_SPLIT_ROWS / 128 * 4) as u64, slot, y, y_stride as i32, rows as i32, cols as i32, act, w_scale);
            return Ok(());
        }
        pin();
        launch!(self, &kname(if sm { "gemmis" } else { "gemmi" }, ty), cfg(grid, 2 * GEMM_BM as u32, 0),
            tiles, wd, nd as i32, xq, xrow, y, y_stride as i32, rows as i32, (cols / 64) as i32, act, w_scale);
        if tiles != 0 {
            pin();
            launch!(self, &kname("gemmis", ty), cfg(grid, 2 * GEMM_BM as u32, 0),
                tiles, wd, nd as i32, xq, xrow, y, y_stride as i32, rows as i32, (cols / 64) as i32, act, w_scale);
        }
        Ok(())
    }

    /// Bytes of `n_x` quantized input rows of the int8 GEMM (rows x (cols + scales)); `None` when `ty` or `cols` selects the f16 path.
    fn q8_need(&self, ty: GgmlType, cols: usize, n_x: usize) -> Option<usize> {
        ((self.int8_mma || self.dp4a_gemm) && self.mmq_on(ty) && cols.is_multiple_of(128)).then(|| n_x * (cols + cols / 8 + cols / 4))
    }

    fn q8_room(&self, q8: &mut (CudaSlice<u8>, Option<[u64; 4]>), need: usize) -> anyhow::Result<()> {
        grow_q8(q8, need, self.margin.load(Relaxed) > 0, |b| b.len(), |n| { self.check_floor(n)?; Ok(self.stream.alloc_zeros::<u8>(n)?) })
    }

    /// Quantize `x` for the int8 GEMM, unless the cache already holds the same rows; `None` when `ty` or `cols`
    /// selects the f16 path. Shared by `gemm_raw` and `prequant_gemm_x`.
    fn q8_x(&self, q8: &mut (CudaSlice<u8>, Option<[u64; 4]>), ty: GgmlType, cols: usize, n_x: usize, x: u64, x_stride: usize) -> anyhow::Result<Option<u64>> {
        let Some(need) = self.q8_need(ty, cols, n_x) else { return Ok(None) };
        let key = Some([x, x_stride as u64, n_x as u64, cols as u64]);
        if q8.1 == key { return Ok(Some(self.ptr(&q8.0))); }
        self.q8_room(q8, need)?;
        let xq = self.ptr(&q8.0);
        launch!(self, "quant_q8", cfg((n_x as u32, 1), 256, 0), x, x_stride as i32, xq, cols as i32);
        q8.1 = key;
        Ok(Some(xq))
    }

    /// Shared memory for x quantized to int8 plus per-32 scales (quantized weight types only).
    fn xq_smem(ty: GgmlType, cols: usize) -> u32 {
        if Self::float_ty(ty) { 0 } else { (cols + cols / 8) as u32 }
    }

    fn float_ty(ty: GgmlType) -> bool { ty.float_x() }

    /// Rows per warp for the integer GEMV. Experts: about 8 super-blocks of work per warp. Dense: 2 for 2048 and
    /// from 8192 rows, else 1 (measured per shape: the 4B's 2560 and 4096 rows are ~10% faster with 1, the default
    /// model's 2048 rows ~5% slower). `STRATA_RPW` overrides every shape, `STRATA_RPW_MOE` (k > 1) and
    /// `STRATA_RPW_DENSE` (k == 1) override one family, which is the granularity the M2-T5 sweep needs.
    fn rpw(ty: GgmlType, rows: usize, cols: usize, k: usize) -> usize {
        // The vocab head: more rows per block amortize gemvn's per-block x quantization (nt = 2: 1158 -> 1027 us).
        // Experts of 512 columns (35B down, 2 superblocks a row): 4 rows per warp, M2-T5 measured 208.7 -> 262.4
        // and 265.2 -> 328.8 GB/s (+25.7 %/+24.0 %, 15.4 -> 12.2 us and 16.8 -> 13.6 us) while 16 rows per warp was
        // chosen for a 4B model. Gate/up (2048 columns) keep 1: 4 rows per warp there lost 7.4 % on the 2.4 MB
        // launch, i.e. the gain is per shape and belongs in the table, not in a single family value.
        // PTQ1_0 is bound by its decode, not by DRAM: 2 rows a warp below the vocab head, read together by
        // gemv_rows_q (Ternary Bonsai 2.5 27B decode 23.9 -> 25.0 tok/s on an RTX 3060).
        let d = if k > 1 { if cols <= 512 { 4 } else { (2048 / cols).max(1) } } else if rows >= 65536 { 8 } else if rows >= 8192 || rows == 2048 || ty == GgmlType::PTQ1_0 { 2 } else { 1 };
        let fam = if k > 1 { "STRATA_RPW_MOE" } else { "STRATA_RPW_DENSE" };
        let family = std::env::var(fam).ok();
        rpw_from(std::env::var("STRATA_RPW").ok().as_deref(), family.as_deref(), d)
    }

    /// Threads per block of the integer GEMV family (`32 * warps`). `STRATA_GEMV_BLOCK` sets it for every shape,
    /// `STRATA_GEMV_BLOCK_MOE` (k > 1) / `_DENSE` (k == 1) for one family. Only 128/256/512 are accepted; the
    /// shipped 256 is the 8-warp shape the kernel's row mapping was written for. Read per launch, so the window
    /// can sweep every candidate without a rebuild (one process per candidate once a graph is captured).
    fn gemv_block(k: usize) -> u32 {
        let fam = if k > 1 { "STRATA_GEMV_BLOCK_MOE" } else { "STRATA_GEMV_BLOCK_DENSE" };
        let family = std::env::var(fam).ok();
        gemv_block_from(std::env::var("STRATA_GEMV_BLOCK").ok().as_deref(), family.as_deref())
    }

    /// Launch config and rows-per-warp argument for a GEMV with `rows` x `cols` per matrix and `k` matrices.
    fn gemv_cfg(ty: GgmlType, rows: usize, cols: usize, k: usize) -> (LaunchConfig, i32) {
        // Float types: one warp per row. Small matrices (32 rows) take one row per block to spread over many SMs;
        // from 4096 rows 8 per block, as an SM holds only 16 blocks (hc_attn_up 10240 x 320: 28.7 -> 24.8 us).
        // Trellis types: 8 warps share the codebook a block loads to shared memory, 4 rows a warp. A single short
        // matrix (k = 1, under 2048 columns) reads the codebook from global memory, a row a warp (rpw 0): its blocks
        // have too little work to pay for the load. 8 warps a block either way, as the 16 KB table is in every
        // block's static shared memory (one-warp blocks: 6 a SM). RTX 3060, tests/tq_probe.rs, us before -> after:
        // experts 640x2560 TQK6 pair 230 -> 121, 2560x640 TQK7 147 -> 105; one matrix 640x2560 14.0 -> 10.8, 3 tokens
        // 17.3 -> 11.7; 2560x640 15.0 -> 16.2, 3 tokens 18.0 -> 25.1 (4 rows a warp: 43, 36; the Flash-Next models
        // have trellis experts only). `STRATA_RPW_TQ` (0, 1, 2 or 4) overrides.
        if matches!(ty, GgmlType::TQ2T | GgmlType::TQK6 | GgmlType::TQK7) {
            let rpw = std::env::var("STRATA_RPW_TQ").ok().and_then(|v| v.parse().ok()).filter(|r| [0, 1, 2, 4].contains(r))
                .unwrap_or(if k == 1 && cols < 2048 { 0 } else { 4usize });
            return (cfg((rows.div_ceil(8 * rpw.max(1)) as u32, k as u32), 256, 0), rpw as i32);
        }
        if Self::float_ty(ty) {
            let wpb = if rows >= 4096 { 8 } else { 1 };
            return (cfg((rows.div_ceil(wpb) as u32, k as u32), 32 * wpb as u32, 0), 1);
        }
        let (rpw, wpb) = (Self::rpw(ty, rows, cols, k), Self::gemv_block(k) as usize / 32);
        (cfg((rows.div_ceil(wpb * rpw) as u32, k as u32), (32 * wpb) as u32, Self::xq_smem(ty, cols)), rpw as i32)
    }

    /// Split-K for a BF16 matrix of few long rows (qwen4exp's hyper-connection down/inject, 256 + 4 rows of 8192): one
    /// warp a row left 256 warps on a V100's 80 SMs, too few loads in flight. 4 warps share a row (`gemv_bf16` with
    /// rpw > 1, partial sums through shared memory): 16.2 -> 13.4 us a call. Opt-in, because the sum order differs
    /// from one warp a row (rounding only) and the default output stays bit for bit: `STRATA_SK=1` or `4` takes
    /// 4 warps a row, `STRATA_SK=2|8` sets them; unset or anything else keeps the one-warp-a-row kernel.
    fn gemv_cfg_sk(ty: GgmlType, rows: usize, cols: usize) -> Option<(LaunchConfig, i32)> {
        if ty != GgmlType::BF16 || rows >= 4096 || cols < 4096 || cols % 256 != 0 { return None; }
        let s: usize = match std::env::var("STRATA_SK").ok()?.parse().ok()? { 1 => 4, s => s };
        if ![2, 4, 8].contains(&s) { return None; }
        Some((cfg((rows as u32, 1), 32 * s as u32, 0), s as i32))
    }

    fn grid(n: usize) -> LaunchConfig { cfg((n.div_ceil(256) as u32, 1), 256, 0) }

    /// `gemvq`; with z = 2 also the matrix of `pair.2` rows at byte offset `pair.0` into the output at byte offset
    /// `pair.1` (token stride `pair.2`).
    fn gemvq_pair(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, y: u64, y_stride: usize, nt: usize, pair: (i64, i64, i32, f32), z: u32) -> anyhow::Result<()> {
        // gemvn takes 4 inputs at most. A larger batch (step_rows, Inkling 2's draft verify: up to 16 rows) runs 4 at
        // a time; a part of a quantized x reads its rows and scales where the whole batch's layout put them.
        if nt > 4 {
            for t0 in (0..nt).step_by(4) {
                let (xt, yt) = (x + 4 * (t0 * x_stride) as u64, y + 4 * (t0 * y_stride) as u64);
                // The second matrix writes at y + pair.1 with a token stride of its own row count.
                let y2 = if z == 2 { pair.1 + 4 * t0 as i64 * (pair.2 as i64 - y_stride as i64) } else { 0 };
                let (xqt, xdo) = if xq == 0 { (0, 0) } else { (xq + (t0 * w.cols) as u64, ((nt - t0) * w.cols + t0 * w.cols / 8) as i64) };
                self.gemvq_part(w, xt, x_stride, xqt, xdo, yt, y_stride, (nt - t0).min(4), (pair.0, y2, pair.2, pair.3), z)?;
            }
            return Ok(());
        }
        self.gemvq_part(w, x, x_stride, xq, (nt * w.cols) as i64, y, y_stride, nt, pair, z)
    }

    /// `gemvq_pair` of at most 4 rows; a given xq has its scales `xdo` bytes after it.
    fn gemvq_part(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, xdo: i64, y: u64, y_stride: usize, nt: usize, pair: (i64, i64, i32, f32), z: u32) -> anyhow::Result<()> {
        if nt == 0 { bail!("gemvn: no inputs"); }
        let (ncols, k1) = Self::gemv_cols("gemv", w.ty, w.cols)?;
        let (mut c, rpw) = Self::gemv_cfg(w.ty, w.rows, w.cols, 1);
        let per = c.shared_mem_bytes;
        c.shared_mem_bytes = if xq == 0 { per * nt as u32 } else { 0 };
        c.grid_dim.2 = z;
        // Turing has 64 KB of opt-in shared memory, less than gemvn's nt cached x rows need for wide matrices
        // (4 x 17408 columns is 77 KB). Run one token at a time there instead of failing the launch.
        if xq == 0 && c.shared_mem_bytes > self.max_smem {
            c.shared_mem_bytes = per;
            for t in 0..nt {
                let (xt, yt) = (x + 4 * t as u64 * x_stride as u64, y + 4 * t as u64 * y_stride as u64);
                launch!(self, &k1, c, w.ptr, xt, yt, w.rows as i32, ncols, rpw, xq, pair.0, pair.1, pair.2, w.scale, pair.3);
            }
            return Ok(());
        }
        // One token: gemv, whose kernel has no nt branches (gemvn's nt = 4 path costs it registers).
        if nt == 1 && (xq == 0 || xdo == w.cols as i64) {
            if w.ty == GgmlType::Q4K && w.cols == 4096 && w.rows == 2048 && z == 1 && xq != 0 {
                launch!(self, "cpm_out", cfg(((w.rows / 4) as u32, 1), 128, 0), w.ptr, xq, y, w.scale);
                return Ok(());
            }
            launch!(self, &k1, c, w.ptr, x, y, w.rows as i32, ncols, rpw, xq, pair.0, pair.1, pair.2, w.scale, pair.3);
            return Ok(());
        }
        let kn = k1.replacen("gemv", "gemvn", 1);
        launch!(self, &kn, c, w.ptr, x, x_stride as i32, y, y_stride as i32, w.rows as i32, ncols, rpw, nt as i32, xq, pair.0, pair.1, pair.2, w.scale, pair.3, xdo);
        Ok(())
    }

    /// attn_decode_gq; attn_merge also writes `out` quantized into xq when not null.
    fn attn(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize, kvt: u64, ns1: usize) -> anyhow::Result<()> {
        if ![64, 128, 256, 512].contains(&hd) { bail!("attention head_dim {hd} unsupported (64, 128, 256 or 512)"); }
        let group = nh / nkv;  // query heads per KV head, served by one block (up to 8, G * hd <= 2048)
        let g = [8, 4, 2, 1].into_iter().find(|&g| group % g == 0 && g * hd <= 2048).unwrap();
        // Rows of several sequences (kvt, `attn_rows`) run the GQA kernel with the caller's split count.
        let ns = if kvt != 0 { ns1 } else { ATT_SPLITS };
        let pz = (nh * ns * (hd + 2)) as i32;  // a token's partials, as attn_merge strides them
        // gq_min i32::MAX or 0 fixes the regime, so the kernel that would exit at once is not launched.
        if gq_min != 0 { launch!(self, &format!("attn_decode_{hd}"), cfg(((nh * nt) as u32, ns1 as u32), 256, (8 * hd * 4) as u32), q, kc, vc, part, step, nh as i32, nkv as i32, hd as i32, scale, gq_min, pz, nt as i32, sel, sst as i32, sink, win as i32, kvt); }
        // attn_decode_gqa with the f16 cache at head_dim 128 or 256 also holds 2 chunks of K and V for its cp.async,
        // attn_decode_gqa4_128 one. Turing (sm_75) has 64 KB of shared memory a block: the head_dim 256 chunks do
        // not fit, so it loads them through registers instead (kernels.cu ATT_RUN_CP).
        let cp = self.kv_k_mode == 0 && self.kv_v_mode == 0 && (hd == 128 || (hd == 256 && self.int8_mma));
        let g4 = cp && g == 4 && hd == 128;
        let (name, cp) = if g4 { ("attn_decode_gqa4_128".to_string(), 2 * 32 * hd * 2) } else { (format!("attn_decode_gqa_{hd}"), if cp { 2 * 2 * 32 * hd * 2 } else { 0 }) };
        if gq_min != i32::MAX { launch!(self, &name, cfg(((nh / g * nt) as u32, ns as u32), 256, (8 * hd * 4 + cp) as u32), q, kc, vc, part, step, nh as i32, nkv as i32, hd as i32, scale, gq_min, pz, nt as i32, sel, sst as i32, sink, win as i32, kvt); }
        launch!(self, "attn_merge", LaunchConfig { grid_dim: (nh as u32, 1, nt as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 }, part, qg, out, hd as i32, ns as i32, step, ns1 as i32, gq_min, xq, sink);
        Ok(())
    }

    /// Stream sync using `WaitPolicy` (`STRATA_CUDA_WAIT=spin|blocking|adaptive`, default `spin`).
    /// `spin` polls `self.done` with pauses between queries (`7f3bb303`); `blocking` calls `synchronize()` on a
    /// `CU_EVENT_BLOCKING_SYNC` event; `adaptive` polls briefly before falling back to `synchronize()`.
    fn wait(&self) -> anyhow::Result<()> {
        self.ctx.bind_to_thread()?;
        self.done.record(&self.stream)?;
        match self.wait_policy {
            WaitPolicy::Spin => {
                while !self.done.try_is_complete()? {
                    for _ in 0..256 { std::hint::spin_loop(); }
                }
            }
            WaitPolicy::Blocking => {
                self.done.synchronize()?;
            }
            WaitPolicy::Adaptive => {
                for _ in 0..ADAPTIVE_SPIN_ROUNDS {
                    if self.done.try_is_complete()? {
                        return Ok(());
                    }
                    for _ in 0..256 { std::hint::spin_loop(); }
                }
                self.done.synchronize()?;
            }
        }
        Ok(())
    }
}

/// The decode attention entry point and its key positions per block, for the cache mode `kv_mode` (0 = f16, 2 = q4,
/// 7 = q5, 10 = K and V in different formats): at head_dim 128 an f16, a q4 and a q5 cache each have a kernel that
/// scores a 128-key tile a block (`tile`: the fast kernels are on and `STRATA_DS_ATTN_OLD` is not set), the scalar one
/// takes 64 keys and every format. A 128-key kernel keeps the relative-bias row in 32 shared floats, so a wider `nr`
/// uses the scalar kernel. Pure so a CPU test can pin the choice.
pub(crate) fn ink_attn_pick(kv_mode: u32, tile: bool, hd: usize, nr: usize) -> (&'static str, usize) {
    match kv_mode {
        0 if tile && hd == 128 && nr <= 32 => ("ink_attn_128", 128),
        2 if tile && hd == 128 && nr <= 32 => ("ink_attn_128_q4", 128),
        7 if tile && hd == 128 && nr <= 32 => ("ink_attn_128_q5", 128),
        _ => ("ink_attn", 64),
    }
}

impl Gpu {
    /// `mla_attn` of a prompt or split queries: 32 heads a block on the tensor cores (`mla_attn_tc`), else 4 (one warp a head).
    fn mla_tc(nt: usize, nh: usize, hd: usize, vd: usize, qp: u64) -> bool {
        (nt > 1 || qp != 0) && nh % 32 == 0 && hd % 16 == 0 && vd % 32 == 0 && std::env::var_os("STRATA_MLA_SIMT").is_none()
    }

    /// The splits of an `mla_attn` with `hb` heads a block, and the buffer of their partial rows. The caller
    /// holds its lock until the launches are queued.
    fn mla_split(&self, nt: usize, nh: usize, hb: usize, vd: usize, nmax: usize) -> anyhow::Result<(usize, u64, std::sync::MutexGuard<'_, Option<Buf>>)> {
        // Few queries (decode): split the keys so about 8 blocks run on each SM, at least 128 keys a split.
        let blocks = nt * nh / hb;
        let nsp = (8 * self.sms as usize).div_ceil(blocks).min(nmax.div_ceil(128)).max(1);
        // Every split writes its whole partial row, so the reused buffer needs no clearing.
        let mut part = self.mla_part.lock().unwrap();
        let need = nt * nh * nsp * (vd + 2) * 4;
        if nsp > 1 && part.as_ref().is_none_or(|b| b.len() < need) { *part = Some(self.alloc(need)?); }
        let pa = if nsp > 1 { part.as_ref().unwrap().addr() } else { 0 };
        Ok((nsp, pa, part))
    }

    /// `ink_attn_pick` for this device (`STRATA_DS_ATTN_OLD=1` keeps the scalar kernel for a measurement window; the
    /// flags are cached in `flags` at `Gpu` creation).
    pub(crate) fn ink_attn_kernel(&self, hd: usize, nr: usize) -> (&'static str, usize) {
        self.flags.decode_kernel(self.kv_mode, hd, nr)
    }

    /// The `--vram-margin` floor, shared by `Backend::alloc` and the lazily grown scratch buffers that call
    /// `stream.alloc_zeros` themselves: an allocation of 1 MiB or more that would leave less than the margin free
    /// fails as out of memory, so the caller's fallback runs instead of the driver handing out the desktop's VRAM.
    /// Under 1 MiB is not checked: it is short-lived scratch, and a check costs a `cuMemGetInfo`.
    fn check_floor(&self, bytes: usize) -> anyhow::Result<()> {
        let margin = self.margin.load(Relaxed);
        if margin > 0 && bytes >= 1 << 20 {
            let (free, _) = self.mem_info()?;
            crate::backend::check_margin(bytes, free, margin)?;
        }
        Ok(())
    }
}

impl Gpu {
    /// Bytes the stream-ordered allocator holds from the driver but no live allocation uses.
    fn pool_cached(&self) -> usize {
        if !self.ctx.has_async_alloc() || self.ctx.bind_to_thread().is_err() { return 0; }
        use cudarc::driver::{result::{device, mem_pool}, sys::CUmemPool_attribute as A};
        let get = |pool, a: A| -> usize {
            let mut v = 0u64;
            // SAFETY: `pool` came from the driver, and every attribute read here is a u64.
            unsafe { mem_pool::get_attribute(pool, a, &mut v as *mut u64 as *mut std::ffi::c_void) }.map_or(0, |_| v as usize)
        };
        // SAFETY: the ordinal is the one of this context.
        let pool = unsafe { device::get(self.ctx.ordinal() as i32).and_then(|d| device::get_mem_pool(d)) };
        let Ok(pool) = pool else { return 0 };
        let (res, used) = (get(pool, A::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT), get(pool, A::CU_MEMPOOL_ATTR_USED_MEM_CURRENT));
        res.saturating_sub(used)
    }
}

impl Gpu {
    /// The copies (source offset, destination offset, bytes) that move `bytes` from `src` to `dst`: one, unless a cache in
    /// host memory came in steps (`host_steps`); a copy may not cross from one registration into the next.
    fn pieces(src: &Buf, so: usize, dst: &Buf, d_o: usize, bytes: usize) -> anyhow::Result<Vec<(usize, usize, usize)>> {
        let run = |b: &Buf, at: usize| b.owner::<HostKv>().map_or(usize::MAX, |h| h.run(at));
        let (mut v, mut i) = (Vec::with_capacity(1), 0);
        while i < bytes {
            let n = (bytes - i).min(run(src, so + i)).min(run(dst, d_o + i));
            anyhow::ensure!(n > 0, "a copy past the K/V rows in host memory that are ready ({} of {bytes} bytes)", i);
            v.push((so + i, d_o + i, n));
            i += n;
        }
        Ok(v)
    }

    /// `htod` on stream `st`.
    fn htod_to(&self, src: &[u8], dst: &Buf, off: usize, st: &CudaStream) -> anyhow::Result<()> {
        anyhow::ensure!(off + src.len() <= dst.len(), "htod: {} bytes at {off} into {}", src.len(), dst.len());
        self.ctx.bind_to_thread()?;
        // Into a cache in host memory that came in steps (a parked chat): each copy stays inside one of them.
        if dst.owner::<HostKv>().is_some_and(|h| h.run(off) < src.len()) {
            for (at, _, n) in Self::pieces(dst, off, dst, off, src.len())? { self.htod_to(&src[at - off..at - off + n], dst, at, st)?; }
            return Ok(());
        }
        // No stream sync: from pageable memory the driver has staged `src` when the call returns. Copies on the copy
        // stream use the pinned ring even when small, to avoid pageable staging on that stream.
        if src.len() < RING_MIN && !std::ptr::eq(st, &*self.copy) { return Ok(unsafe { result::memcpy_htod_async(dst.addr() + off as u64, src, st.cu_stream()) }?); }
        // Pinned host memory (the model arena, `host_register`): one DMA straight from it, no staging through the ring.
        // Only model weights are pinned, and they do not change, so the copy may still read them after the return.
        if self.host_is_pinned(src) {
            return Ok(unsafe { result::memcpy_htod_async(dst.addr() + off as u64, src, st.cu_stream()) }?);
        }
        let mut g = self.ring.lock().unwrap();
        let Some((pin, state)) = g.backing_mut() else {
            anyhow::bail!("htod: upload ring backing unavailable");
        };
        let base = pin.as_mut_ptr()?;
        for (i, c) in src.chunks(RING).enumerate() {
            state.step(
                RING,
                c.len(),
                |ev| ev.synchronize(),
                |a| unsafe {
                    let p = base.add(a);
                    // One thread writes this memory at a fraction of the bus's speed.
                    crate::crew::copy(c, p);
                    result::memcpy_htod_async(dst.addr() + (off + i * RING) as u64, std::slice::from_raw_parts(p, c.len()), st.cu_stream())
                },
                || st.record_event(None),
                || st.synchronize(),
            ).map_err(|e| match e {
                Some(err) => anyhow::Error::from(err),
                None => anyhow::anyhow!("htod: upload ring has an unconfirmed async transfer"),
            })?;
        }
        Ok(())
    }

    /// Record an event on `st` and return its handle: one of the last 64 (a mark is used within a layer or two).
    fn mark(&self, st: &CudaStream) -> anyhow::Result<usize> {
        self.ctx.bind_to_thread()?;
        let ev = st.record_event(None)?;
        let mut g = self.marks.lock().unwrap();
        let id = g.1;
        if g.0.len() < 64 { g.0.push(ev); } else { let n = g.0.len(); g.0[id % n] = ev; }
        g.1 += 1;
        Ok(id)
    }

    fn wait_mark(&self, st: &CudaStream, id: usize) -> anyhow::Result<()> {
        self.ctx.bind_to_thread()?;
        let g = self.marks.lock().unwrap();
        let n = g.0.len();
        anyhow::ensure!(n > 0 && id < g.1 && g.1 - id <= n, "stream mark {id} is not one of the last {n}");
        Ok(st.wait(&g.0[id % n])?)
    }
}

struct PrefillInput {
    stream: Arc<CudaStream>,
    data: PinnedHostSlice<f32>,
    done: CudaEvent,
}

struct CudaPrefillRead<'a> {
    input: std::sync::MutexGuard<'a, Option<PrefillInput>>,
    len: usize,
    _source: Buf,
    completed: std::cell::Cell<bool>,
}

impl PrefillRead for CudaPrefillRead<'_> {
    fn rows(&self) -> anyhow::Result<&[f32]> {
        let input = self.input.as_ref().unwrap();
        input.done.synchronize()?;
        self.completed.set(true);
        Ok(&input.data.as_slice()?[..self.len])
    }
}

impl Drop for CudaPrefillRead<'_> {
    fn drop(&mut self) {
        // Also complete an unused or failed layer's read before the slab or host buffer can be reused.
        if !self.completed.get() {
            let _ = self.input.as_ref().unwrap().done.synchronize();
        }
    }
}

struct CudaTimer {
    stream: Arc<CudaStream>,
    start: CudaEvent,
    end: CudaEvent,
}

impl Gpu {
    fn raw_get<T: Copy + Default>(&self, addr: u64, n: usize) -> anyhow::Result<Vec<T>> {
        let mut v = vec![T::default(); n];
        self.wait()?;
        let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * std::mem::size_of::<T>()) };
        unsafe { result::memcpy_dtoh_async(bytes, addr, self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        Ok(v)
    }

    fn qsa_score_launch(&self, s: bool, q: u64, pool: u64, score: u64, step: u64, r0: usize, rows: usize, nbs: usize, top: usize) -> anyhow::Result<()> {
        if s {
            let r = *QSA_SCORE_ROWS;
            launch!(self, "qsa_score_s", cfg((64, rows.div_ceil(r) as u32), 256, (r * 4 * 128 * 4) as u32), q, pool, score, step, r0 as i32, rows as i32, nbs as i32, top as i32, r as i32);
        } else {
            launch!(self, "qsa_score", cfg((64, rows.div_ceil(8) as u32), 256, 0), q, pool, score, step, r0 as i32, rows as i32, nbs as i32, top as i32);
        }
        Ok(())
    }

    /// See `QSA_SCORE_CHECK`. Leaves `score` as `qsa_score` wrote it (the caller then writes the chosen kernel's).
    fn qsa_score_check(&self, q: u64, pool: u64, score: u64, step: u64, rows: usize, nbs: usize, top: usize) -> anyhow::Result<()> {
        let p0 = self.raw_get::<i32>(step, 1)?[0] as usize;
        if (p0 + rows) / 4 <= top { return Ok(()); }
        self.qsa_score_launch(true, q, pool, score, step, 0, rows, nbs, top)?;
        let new = self.raw_get::<u32>(score, rows * nbs)?;
        self.qsa_score_launch(false, q, pool, score, step, 0, rows, nbs, top)?;
        let old = self.raw_get::<u32>(score, rows * nbs)?;
        let topk = |v: &[u32]| -> Vec<usize> {
            // Scores are >= +0, so their bits order as the values; larger first, ties to the lower block (as qsa_select).
            let mut idx: Vec<usize> = (0..v.len()).collect();
            idx.sort_unstable_by(|&a, &b| v[b].cmp(&v[a]).then(a.cmp(&b)));
            idx.truncate(top);
            idx.sort_unstable();
            idx
        };
        let (mut checked, mut scores, mut diff, mut diff_rows) = (0usize, 0usize, 0usize, 0usize);
        for r in 0..rows {
            let nb = (p0 + r + 1) / 4;
            if nb <= top { continue; }
            checked += 1;
            scores += nb;
            let (a, b) = (&new[r * nbs..r * nbs + nb], &old[r * nbs..r * nbs + nb]);
            diff += a.iter().zip(b).filter(|(x, y)| x != y).count();
            if topk(a) != topk(b) { diff_rows += 1; }
        }
        crate::say!("qsa_score_check pos {p0} rows {checked}: {diff} of {scores} scores differ from qsa_score, {diff_rows} rows pick a different top-k set");
        Ok(())
    }
}

impl DeviceTimer for CudaTimer {
    fn stop(&mut self) -> anyhow::Result<()> { Ok(self.end.record(&self.stream)?) }

    fn elapsed(&self) -> anyhow::Result<std::time::Duration> {
        // Looked up by hand: cudarc built for CUDA 13 reads it with cuEventElapsedTime_v2, which came with CUDA 12.8
        // (driver 570), and panics on a driver without it. The original entry point takes the same arguments.
        type Elapsed = unsafe extern "C" fn(*mut f32, sys::CUevent, sys::CUevent) -> sys::CUresult;
        static ELAPSED: std::sync::OnceLock<Option<Elapsed>> = std::sync::OnceLock::new();
        let f = (*ELAPSED.get_or_init(|| unsafe {
            let lib = sys::culib();
            lib.get::<Elapsed>(b"cuEventElapsedTime_v2\0").or_else(|_| lib.get::<Elapsed>(b"cuEventElapsedTime\0")).ok().map(|f| *f)
        }))
        .context("the CUDA driver has no cuEventElapsedTime")?;
        // As cudarc's `elapsed_ms`: both events complete (each makes the context current first).
        self.start.synchronize()?;
        self.end.synchronize()?;
        let mut ms = 0f32;
        unsafe { f(&mut ms, self.start.cu_event(), self.end.cu_event()) }.result()?;
        Ok(std::time::Duration::from_secs_f64(f64::from(ms).max(0.0) / 1000.0))
    }
}

/// The kernels of `ds_hc.cu`, compiled with `STRATA_DS_PREFILL_CHAIN=1` and `STRATA_DS_PREFILL_RESIDENT=1`.
const DS_HC: [&str; 3] = ["ds_hc_collapse", "ds_hc_rms", "ds_hc_post"];
fn ds_hc_shape(rows: usize, n: usize) -> anyhow::Result<()> {
    anyhow::ensure!(rows > 0 && n > 0 && rows <= (i32::MAX as usize / 4) / n, "ds_hc: {rows} rows of {n}");
    Ok(())
}

impl Backend for Gpu {
    fn card_id(&self) -> Option<[u8; 16]> { device_uuids().get(self.ctx.ordinal()).copied().flatten() }
    fn name(&self) -> &'static str { "cuda" }
    fn device(&self) -> String { self.ctx.name().unwrap_or_default() }
    fn share(&self) -> anyhow::Result<Box<dyn Backend>> {
        let q8 = std::sync::Mutex::new((self.stream.alloc_zeros::<u8>(1)?, None));
        let am = self.stream.alloc_zeros(128 * AMAX_PARTS)?;
        let ring = std::sync::Mutex::new(UploadRing::new(unsafe { self.ctx.alloc_pinned::<u8>(RING)? }));
        let wait_policy = self.wait_policy;
        let done = self.ctx.new_event(wait_policy.event_flags())?;
        let g = Gpu {
            ctx: self.ctx.clone(),
            side: self.stream.fork()?,
            copy: self.stream.fork()?,
            in_copy: Default::default(),
            copy_ev: Default::default(),
            stream: self.stream.clone(),
            nb: AtomicUsize::new(usize::MAX),
            adapters: Default::default(),
            fns: self.fns.clone(),
            i8_gemm: self.i8_gemm,
            dp4a_gemm: self.dp4a_gemm,
            q8,
            prefill_input: Default::default(),
            moe_gate_q8: Default::default(),
            gd: Default::default(),
            sk: Default::default(),
            xh: Default::default(),
            xk: Default::default(),
            skc: Default::default(),
            sms: self.sms,
            kv_mode: self.kv_mode,
            flags: self.flags,
            kv_k_mode: self.kv_k_mode,
            kv_v_mode: self.kv_v_mode,
            qsa_policy: self.qsa_policy,
            qsa_auto_log: std::sync::OnceLock::new(),
            int8_mma: self.int8_mma,
            turing: self.turing,
            pascal: self.pascal,
            max_smem: self.max_smem,
            am,
            tk_part: Default::default(),
            tk_out: Default::default(),
            graphs: Default::default(),
            graphs_full: Default::default(),
            #[cfg(test)]
            graph_n: Default::default(),
            capturing: Default::default(),
            blas: Default::default(),
            ring,
            marks: Default::default(), host_events: Default::default(), timeline: Default::default(),
            done,
            wait_policy,
            lag: Default::default(),
            fr: Default::default(),
            cs: Default::default(),
            mla_part: Default::default(),
            pinned: Default::default(),
            // A handle on the same device: no floor until one is set, as on a backend from `new`. `load_part`, which
            // loads the draft through this handle, calls `set_vram_margin` on it.
            margin: AtomicUsize::new(0),
        };
        LIVE_GPUS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(Box::new(g))
    }
    /// The type policy gated on this device: `gemm_raw` takes the f16 `gemm_*` path where the arch has no int8
    /// tensor cores (Volta), so a test comparing kernels must not expect `gemmi_*` there.
    fn mmq(&self, ty: GgmlType) -> bool { (self.i8_gemm || self.dp4a_gemm) && self.mmq_on(ty) }
    /// sm_70 runs `mma16816` on CUDA cores (the `__CUDA_ARCH__ < 800` branch in kernels.cu): the same f16 products
    /// summed in another order than `mma.sync`, so a cross-backend comparison is by tolerance, not bit for bit.
    fn volta(&self) -> bool { !self.i8_gemm }
    fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
        self.check_floor(bytes)?;
        let s = self.stream.alloc_zeros::<u8>(bytes.max(1))?;
        Ok(Buf::new(self.ptr(&s), s.len(), s))
    }

    fn set_vram_margin(&self, bytes: usize) { self.margin.store(bytes, Relaxed) }

    // Returns once `src` is copied (a copy still reading `src` after return broke greedy output).
    fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
        // Inside `batch` or `beside` a copy goes to the side stream, beside the next launch on the main stream.
        // A copy inside `copy_beside` goes to the copy stream.
        let st = if self.in_copy.load(Relaxed) { &self.copy } else if self.nb.load(Relaxed) == usize::MAX { &self.stream } else { &self.side };
        self.htod_to(src, dst, off, st)
    }

    // The copy queue of a prompt chunk's expert staging: the DMA runs on the side stream beside the kernels. The
    // marks are events: `side_mark`/`main_mark` record the point a stream has reached, `main_waits`/`side_waits`
    // hold the other stream there (the callers in `prefill_ffn_pool` order the staging slots with them).
    fn htod_side(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> { self.htod_to(src, dst, off, &self.side) }

    /// `cuMemHostRegister` of the whole pages inside `data` (the mapped model file: read-only where the driver takes
    /// that flag, else plain), portable, so every device's `htod` DMAs from them without the ring. The edge pages
    /// stay unpinned: tensors that share a page with a neighbour another device pinned never overlap a registration
    /// (a copy touching them goes through the ring as before). The ranges are kept in `PINNED_FILE`, which every
    /// device reads, and unregistered when the last `Gpu` drops (before the mapping goes).
    fn pin_cold_only(&self) -> bool { true }
    unsafe fn pin_host_at(&self, addr: usize, len: usize) -> anyhow::Result<bool> { pin_file(&self.ctx, addr, len) }
    /// `pin_host` on the context alone: the driver takes registrations from any thread, and `PINNED_FILE` is shared.
    fn pin_host_bg(&self) -> Option<Box<dyn Fn(&[u8]) -> anyhow::Result<bool> + Send>> {
        let ctx = self.ctx.clone();
        Some(Box::new(move |data| pin_file(&ctx, data.as_ptr() as usize, data.len())))
    }
    /// Portable only: these pages take a device copy into them, so the read-only registration `pin_host` tries first
    /// would refuse the write. Pages that cannot be registered go through pageable memory, as in `pin_host`.
    fn pin_host_rw(&self, data: &[u8]) -> anyhow::Result<bool> {
        const PAGE: usize = 4096;
        let (a, b) = (data.as_ptr() as usize, data.as_ptr() as usize + data.len());
        let (pa, pb) = (a & !(PAGE - 1), b.div_ceil(PAGE) * PAGE);
        if pb <= pa { return Ok(false); }
        let len = pb - pa;
        self.ctx.bind_to_thread()?;
        let mut reg = self.pinned.lock().unwrap();
        if let Some((_, _, kind)) = reg.iter().find(|&&(s, n, _)| s <= pa && pb <= s.saturating_add(n)) { return Ok(matches!(kind, host_share::Pin::Writable)); }
        let r = unsafe { sys::cuMemHostRegister_v2(pa as *mut _, len, sys::CU_MEMHOSTREGISTER_PORTABLE) };
        if r == sys::CUresult::CUDA_SUCCESS {
            reg.push((pa, len, host_share::Pin::Writable));
            return Ok(true);
        }
        crate::say!("warning: registering {} MB of host memory for the prefill host cache failed ({r:?}); its copies go through pageable memory", len >> 20);
        Ok(false)
    }
    fn unpin_host_at(&self, addr: usize, len: usize) {
        const PAGE: usize = 4096;
        let (a, b) = (addr, addr + len);
        let (pa, pb) = (a & !(PAGE - 1), b.div_ceil(PAGE) * PAGE);
        if pb <= pa { return; }
        let len = pb - pa;
        let mut reg = self.pinned.lock().unwrap();
        if let Some(i) = reg.iter().position(|(s, n, kind)| *s == pa && *n == len && matches!(kind, host_share::Pin::Writable)) {
            if self.ctx.bind_to_thread().is_ok() {
                unsafe { sys::cuMemHostUnregister(pa as *mut _) };
            }
            reg.swap_remove(i);
        }
    }
    fn kick_signal(&self) -> anyhow::Result<Option<crate::backend::HostSignal>> {
        self.ctx.bind_to_thread()?;
        let mut events = self.host_events.lock().unwrap();
        let slot = events.1 % 8;
        if slot == events.0.len() { events.0.push(self.ctx.new_event(None)?); }
        events.0[slot].record(&self.stream)?;
        events.1 += 1;
        Ok(Some(crate::backend::HostSignal { timeline: self.timeline.clone(), value: (events.1 as u64).try_into()? }))
    }

    fn signal_waiter(&self) -> Option<crate::backend::SignalWaiter> {
        let (timeline, events) = (self.timeline.clone(), self.host_events.clone());
        Some(Arc::new(move |signal| {
            anyhow::ensure!(Arc::ptr_eq(&timeline, &signal.timeline), "CUDA signal belongs to another stream");
            // A reused slot is a later point on the same stream and covers this copy too.
            events.lock().unwrap().0[(signal.value() as usize - 1) % 8].synchronize()?;
            Ok(())
        }))
    }

    fn side_mark(&self) -> anyhow::Result<usize> { self.mark(&self.side) }
    fn main_mark(&self) -> anyhow::Result<usize> { self.mark(&self.stream) }
    fn main_waits(&self, side_mark: usize) -> anyhow::Result<()> { self.wait_mark(&self.stream, side_mark) }
    fn side_waits(&self, main_mark: usize) -> anyhow::Result<()> { self.wait_mark(&self.side, main_mark) }

    // As cudarc's clone_dtoh: copy, then a stream sync.

    fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
        anyhow::ensure!(off + dst.len() <= src.len(), "dtoh: {} bytes at {off} from {}", dst.len(), src.len());
        self.ctx.bind_to_thread()?;
        // A copy into pageable memory waits for the stream inside the call, spinning; wait for the work first.
        self.wait()?;
        for (at, _, n) in Self::pieces(src, off, src, off, dst.len())? {
            unsafe { result::memcpy_dtoh_async(&mut dst[at - off..at - off + n], src.addr() + at as u64, self.stream.cu_stream()) }?;
        }
        Ok(self.stream.synchronize()?)
    }

    fn begin_prefill_read(&self, src: &Buf, offset: usize, count: usize) -> anyhow::Result<Option<Box<dyn PrefillRead + '_>>> {
        let bytes = 4 * count;
        anyhow::ensure!(offset + bytes <= src.len(), "prefill activation read exceeds scratch");
        let mut input = self.prefill_input.lock().unwrap();
        if input.as_ref().is_none_or(|input| input.data.len() < count) {
            let flags = Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC);
            // Allocation is optional. The ordinary activation read still works under host memory pressure.
            let Ok(data) = (unsafe { self.ctx.alloc_pinned_with_flags::<f32>(count, 0) }) else { return Ok(None); };
            *input = Some(PrefillInput { stream: self.stream.fork()?, data, done: self.ctx.new_event(flags)? });
        }
        let state = input.as_mut().unwrap();
        state.stream.join(&self.stream)?;
        let ptr = state.data.as_mut_ptr()?;
        unsafe { result::memcpy_dtoh_async(std::slice::from_raw_parts_mut(ptr, count), src.addr() + offset as u64, state.stream.cu_stream())?; }
        if let Err(e) = state.done.record(&state.stream) {
            state.stream.synchronize()?;
            return Err(e.into());
        }
        Ok(Some(Box::new(CudaPrefillRead { input, len: count, _source: src.clone(), completed: Default::default() })))
    }

    /// Queued, not waited for: the prefill host cache moves many slots a pass and syncs once at its end. Pageable
    /// destinations still block inside the call, as CUDA documents.
    fn dtoh_async(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
        anyhow::ensure!(off.checked_add(dst.len()).is_some_and(|end| end <= src.len()),
            "dtoh: {} bytes at {off} from {}", dst.len(), src.len());
        self.ctx.bind_to_thread()?;
        unsafe { result::memcpy_dtoh_async(dst, src.addr() + off as u64, self.stream.cu_stream()) }?;
        Ok(())
    }

    fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()> {
        anyhow::ensure!(src_off + bytes <= src.len() && dst_off + bytes <= dst.len(), "dtod: {bytes} bytes out of range");
        self.ctx.bind_to_thread()?;
        for (s, d, n) in Self::pieces(src, src_off, dst, dst_off, bytes)? {
            unsafe { result::memcpy_dtod_async(dst.addr() + d as u64, src.addr() + s as u64, n, self.stream.cu_stream()) }?;
        }
        Ok(())
    }

    fn memset(&self, dst: &Buf) -> anyhow::Result<()> {
        self.ctx.bind_to_thread()?;
        // Of a cache in host memory, the part that is backed.
        let len = self.host_ready(dst).map_or(dst.len(), |n| n.min(dst.len()));
        for (at, _, n) in Self::pieces(dst, 0, dst, 0, len)? {
            unsafe { result::memset_d8_async(dst.addr() + at as u64, 0, n, self.stream.cu_stream()) }?;
        }
        Ok(())
    }

    /// `cuMemGetInfo` counts memory that `cuMemFreeAsync` returned to the stream-ordered allocator as used, although
    /// the next allocation reuses it (a dropped 12 GB expert pool showed as 1.6 GB free while 13 GB could be
    /// allocated), so the caller refused room that was there. The free figure adds what the allocator holds unused.
    fn mem_info(&self) -> anyhow::Result<(usize, usize)> {
        let (free, total) = self.ctx.mem_get_info()?;
        Ok(((free + self.pool_cached()).min(total), total))
    }

    fn sync(&self) -> anyhow::Result<()> { self.wait() }
    // Dropped buffers are freed into CUDA's memory pool, which gives them back at a stream sync, not at `wait`'s event.
    // The copy queues too: a copy still queued there must not write into a buffer that is dropped next.
    fn sync_freed(&self) -> anyhow::Result<()> {
        let side = self.side.synchronize();
        let copy = self.copy.synchronize();
        let main = self.stream.synchronize();
        self.ring.lock().unwrap().state().check_sync(side, copy, main).map_err(|e| match e {
            Some(err) => anyhow::Error::from(err),
            None => anyhow::anyhow!("CUDA upload ring poisoned after unconfirmed async transfer"),
        })
    }

    fn device_timer(&self) -> anyhow::Result<Option<Box<dyn DeviceTimer>>> {
        let flags = Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC);
        Ok(Some(Box::new(CudaTimer {
            stream: self.stream.clone(),
            start: self.stream.record_event(flags)?,
            end: self.ctx.new_event(flags)?,
        })))
    }

    // Every op batched on CUDA is one launch, so alternating launches never splits an op over the two streams. Copies
    // do not count: they all go to the side stream.
    fn batch(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        self.adapters.held(self, &mut || {
            self.side.join(&self.stream)?;
            self.nb.store(0, Relaxed);
            let r = f();
            self.nb.store(usize::MAX, Relaxed);
            self.stream.join(&self.side)?;
            r
        })
    }

    fn beside_overlaps(&self) -> bool { true }

    fn batch_overlaps(&self) -> bool { true }

    fn beside_active(&self) -> bool { self.nb.load(Relaxed) != usize::MAX || self.in_copy.load(Relaxed) }

    fn beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        self.side.join(&self.stream)?;
        struct Off<'a>(&'a AtomicUsize, usize);
        impl Drop for Off<'_> {
            fn drop(&mut self) { self.0.store(self.1, Relaxed); }
        }
        let prev = self.nb.swap(BESIDE, Relaxed);
        let _off = Off(&self.nb, prev);
        let r = f();
        let e = self.side.record_event(None)?;
        if let Some(p) = self.lag.lock().unwrap().replace(e) { self.stream.wait(&p)?; }
        r
    }

    fn copy_beside_overlaps(&self) -> bool { true }

    fn async_copy_capability(&self) -> crate::backend::AsyncCopyCapability {
        crate::backend::AsyncCopyCapability::DedicatedCopyQueue
    }

    fn copy_beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        self.copy.join(&self.stream)?;
        self.copy_independent(f)
    }

    fn copy_independent(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        struct Off<'a>(&'a AtomicBool, bool);
        impl Drop for Off<'_> {
            fn drop(&mut self) { self.0.store(self.1, Relaxed); }
        }
        let prev = self.in_copy.swap(true, Relaxed);
        let _off = Off(&self.in_copy, prev);
        let r = f();
        *self.copy_ev.lock().unwrap() = Some(self.copy.record_event(None)?);
        r
    }

    fn copy_waits(&self, main_mark: usize) -> anyhow::Result<()> {
        self.wait_mark(&self.copy, main_mark)
    }

    fn copy_join(&self) -> anyhow::Result<()> {
        if let Some(e) = self.copy_ev.lock().unwrap().take() { self.stream.wait(&e)?; }
        Ok(())
    }

    fn beside_join(&self) -> anyhow::Result<()> {
        self.lag.lock().unwrap().take();
        Ok(self.stream.join(&self.side)?)
    }

    #[cfg(test)]
    fn graph_counts(&self) -> [u64; 3] {
        [self.graphs.lock().unwrap().len() as u64, self.graph_n[0].load(Relaxed), self.graph_n[1].load(Relaxed)]
    }
    /// CUDA graph captured from the stream. `STRATA_NO_GRAPH` runs `f` every time instead.
    fn graph(&self, key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        if let Some(g) = self.graphs.lock().unwrap().get(&key) {
            #[cfg(test)]
            self.graph_n[0].fetch_add(1, Relaxed);
            return Ok(g.0.launch()?);
        }
        // Each graph holds device memory, and `step_rows` keys one per combination of slots: past the cap a forward
        // runs uncaptured (16 slots otherwise ran the device out of memory).
        // ponytail: a fixed cap; key the graphs without slot numbers if many slots need the graphs' speed.
        if *SYNC_EACH || *KPROF || std::env::var_os("STRATA_NO_GRAPH").is_some() || self.graphs.lock().unwrap().len() >= GRAPHS_MAX
            || self.graphs_full.load(Relaxed) {
            #[cfg(test)]
            if self.graphs.lock().unwrap().len() >= GRAPHS_MAX { self.graph_n[1].fetch_add(1, Relaxed); }
            return f();
        }
        let before = self.lazy_bufs();
        let Ok(spare) = self.stream.alloc_zeros(1) else { return f() };  // no memory for a graph either
        self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        self.capturing.store(true, Relaxed);
        let r = f();
        self.capturing.store(false, Relaxed);
        let mut ended = self.stream.end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
        // STRATA_TEST_GRAPH_OOM: every instantiation finds no device memory (tests/graph_oom.rs).
        if ended.is_ok() && std::env::var_os("STRATA_TEST_GRAPH_OOM").is_some() {
            ended = Err(cudarc::driver::DriverError(sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY));
        }
        let oom = matches!(&ended, Err(e) if r.is_ok() && e.0 == sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY);
        let ran = ended.map_err(anyhow::Error::from).and_then(|g| {
            r?;
            let g = g.ok_or_else(|| anyhow::anyhow!("empty CUDA graph"))?;
            g.launch()?;
            Ok(g)
        });
        let g = match ran {
            Ok(g) => g,
            Err(e) => {
                // What a capture allocates exists once its graph has run, and this one never did.
                self.reset_lazy(before, spare);
                if !oom { return Err(e); }
                // No device memory for one more graph: this forward runs uncaptured, as do new shapes until a graph is
                // dropped. The capture ran nothing, and each caller's `f` starts from the same host state.
                if !self.graphs_full.swap(true, Relaxed) {
                    crate::say!("CUDA graphs: no device memory for another ({} kept), new forward shapes run without one", self.graphs.lock().unwrap().len());
                }
                return f();
            }
        };
        // A rope table the capture lacked: make it, and capture again next time (this graph computes it per call).
        let want = std::mem::take(&mut self.fr.lock().unwrap().1);
        if !want.is_empty() {
            for (base, n_rot) in want { self.rope_fr(base, n_rot)?; }
            return Ok(());
        }
        self.graphs.lock().unwrap().insert(key, Graph(g));
        Ok(())
    }
    fn capturing(&self) -> bool { self.capturing.load(Relaxed) }
    fn graph_drop(&self, key: u64) -> anyhow::Result<()> {
        self.graphs.lock().unwrap().remove(&key);
        self.graphs_full.store(false, Relaxed);
        Ok(())
    }
    fn graph_clear(&self) -> anyhow::Result<()> {
        self.sync()?;
        self.graphs.lock().unwrap().clear();
        self.graphs_full.store(false, Relaxed);
        Ok(())
    }

    fn alloc_host(&self, bytes: usize) -> anyhow::Result<Buf> { self.alloc_host_steps(bytes, bytes) }
    fn host_need(&self, b: &Buf, bytes: usize) -> anyhow::Result<()> {
        let Some(h) = b.owner::<HostKv>() else { return Ok(()) };
        self.ctx.bind_to_thread()?;
        h.need(bytes)
    }
    fn host_trim(&self, b: &Buf, bytes: usize) {
        if let Some(h) = b.owner::<HostKv>() && self.ctx.bind_to_thread().is_ok() { h.trim(bytes); }
    }
    fn host_ready(&self, b: &Buf) -> Option<usize> { b.owner::<HostKv>().map(HostKv::ready) }

    fn alloc_host_steps(&self, bytes: usize, start: usize) -> anyhow::Result<Buf> {
        // Anonymous memory on 2 MB huge pages (the CPU attention walks it all each token: 4 KB pages cost ~30% in
        // TLB misses), then pinned and mapped into the device with cuMemHostRegister.
        self.ctx.bind_to_thread()?;
        let (kv, dev) = HostKv::new(bytes, start)?;
        let b = Buf::new(dev, bytes, kv);
        // The staging of `attn_host`, made here at load time: allocating inside a graph capture breaks it.
        let mut st = HA_STAGE.lock().unwrap();
        if st.is_none() {
            let raw = |n: usize| -> anyhow::Result<HostStage> {
                let (buf, host) = self.host_mailbox(n.div_ceil(4))?;
                Ok(HostStage { buf, host: host as usize })
            };
            let (mb, host) = self.host_mailbox(64)?;
            *st = Some((raw(4 * HA_T * HA_W)?, raw(4 * HA_T * HA_W)?, raw(8 * HA_T)?, mb, self.alloc(64)?));
            if std::env::var_os("STRATA_HA_MAILBOX").is_some() { crate::host_attn::start_worker(host as usize); }
        }
        Ok(b)
    }

    fn attn_host(&self, q: u64, kc: &Buf, vc: &Buf, qg: u64, out: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, nt: usize) -> anyhow::Result<bool> {
        // The CPU callback uses a different reduction order. Keep CUDA attention on the mapped cache for parity runs.
        if llama_numerics() { return Ok(false); }
        if self.kv_mode > 2 || nt > HA_T || hd % 32 != 0 || nh % nkv != 0 || nh * (hd + 2) > HA_W { return Ok(false); }
        let (Some(k), Some(v)) = (kc.owner::<HostKv>(), vc.owner::<HostKv>()) else { return Ok(false) };
        let (kc, vc) = (k.host, v.host);
        let st = HA_STAGE.lock().unwrap();
        let Some((bq, bp, bs, mb, seq)) = st.as_ref() else { return Ok(false) };
        let (hq, hp, hs) = (bq.host, bp.host, bs.host);
        let (bq, bp, bs, mb, seq) = (bq.buf.addr(), bp.buf.addr(), bs.buf.addr(), mb.addr(), seq.addr());
        drop(st);
        let ctx = {
            let mut c = CTX.lock().unwrap();
            // Keyed by every field: a model loaded later can reuse a freed cache's addresses with other shapes.
            let same = |a: &crate::host_attn::HostAttn| a.kc == kc && a.vc == vc && a.nt == nt && a.nh == nh
                && a.nkv == nkv && a.hd == hd && a.mode == self.kv_mode as u32 && a.scale.to_bits() == scale.to_bits();
            match c.iter().find(|e| same(unsafe { &*(e.3 as *const crate::host_attn::HostAttn) })) {
                Some(e) => e.3,
                None => {
                    let a = Box::leak(Box::new(crate::host_attn::HostAttn { q: hq, step: hs, part: hp,
                        kc, vc, nh, nkv, hd, nt, scale, mode: self.kv_mode as u32 })) as *mut _ as usize;
                    c.push((kc as u64, vc as u64, nt, a));
                    a
                }
            }
        };
        // A stream host function by default; `STRATA_HA_MAILBOX` spins on a mapped flag instead (measured the same,
        // 14.6 vs 14.7 tok/s at 52K, and a dead worker would trap the GPU).
        if std::env::var_os("STRATA_HA_MAILBOX").is_none() {
            self.ctx.bind_to_thread()?;
            let cs = self.st().cu_stream();
            unsafe {
                result::memcpy_dtod_async(bq, q, 4 * nt * nh * hd, cs)?;
                result::memcpy_dtod_async(bs, step, 8 * nt, cs)?;
                let r = sys::cuLaunchHostFunc(cs, Some(crate::host_attn::callback), ctx as *mut _);
                anyhow::ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuLaunchHostFunc: {r:?}");
            }
        } else {
            launch!(self, "ha_post", cfg((1, 1), 256, 0), q, step, bq, bs, (nt * nh * hd) as i32, (2 * nt) as i32, mb, seq, ctx as u64);
            launch!(self, "ha_wait", cfg((1, 1), 32, 0), mb, seq);
        }
        launch!(self, "attn_merge", LaunchConfig { grid_dim: (nh as u32, 1, nt as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                bp, qg, out, hd as i32, 1i32, step, 1i32, 0i32, 0u64, 0u64);
        Ok(true)
    }

    /// Pinned host memory mapped into the device address space.
    fn host_buf(&self, bytes: usize) -> anyhow::Result<Option<Buf>> { Ok(Some(self.host_mailbox(bytes.div_ceil(4))?.0)) }

    fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
        let n = words.max(1);
        let flags = sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTALLOC_PORTABLE;
        let mut mem = unsafe { self.ctx.alloc_pinned_with_flags::<u32>(n, flags)? };
        let host = mem.as_mut_ptr()?;
        unsafe { std::ptr::write_bytes(host, 0, n) };
        let mut dev = 0;
        let r = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev, host as *mut _, 0) };
        anyhow::ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemHostGetDevicePointer: {r:?}");
        Ok((Buf::new(dev, 4 * n, mem), host))
    }

    /// Tensor-core GEMM (see `GemmTile` in kernels.cu); integer weight types quantize x to int8 first.
    fn gemm(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        self.gemm_raw(ty, rows, cols, tiles, n_tiles, 0, 0, x, x_stride, n_x, xrow, y, y_stride, act, 1.0f32, None)
    }

    fn gemm_dense(&self, w: &GpuTensor, n: usize, x: u64, x_stride: usize, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        if act & 3 == 1 && w.adapter.is_some() { return self.adapters.swiglu(self, w, n, x, x_stride, y, y_stride, act); }
        self.gemm_raw(w.ty, w.rows, w.cols, 0, n.div_ceil(GEMM_BM), w.ptr, n, x, x_stride, n, 0, y, y_stride, act, w.scale, None)?;
        self.adapters.after(self, w, x, x_stride, y, y_stride, n)
    }

    fn int8_gemm(&self, ty: GgmlType) -> bool { (self.int8_mma || self.dp4a_gemm) && self.mmq_on(ty) }

    // `gemvn` quantizes in shared memory. A GEMM's quantized input is the one buffer that grows (`q8_x`).
    fn rows_ready(&self, ty: GgmlType, cols: usize, n: usize) -> bool {
        if n <= 4 { return n > 0 && Self::gemv_cols("gemv", ty, cols).is_ok(); }
        cols.is_multiple_of(64) && (!self.int8_x(ty, cols) || self.q8.lock().unwrap().0.len() >= n * (cols + cols / 8 + cols / 4))
    }

    fn prequant_gemm_x(&self, w: &GpuTensor, n: usize, x: u64, x_stride: usize) -> anyhow::Result<()> {
        let mut q8 = self.q8.lock().unwrap();
        self.q8_x(&mut q8, w.ty, w.cols, n, x, x_stride)?;
        Ok(())
    }

    fn reserve_gemm_x(&self, w: &GpuTensor, n: usize) -> anyhow::Result<()> {
        self.q8_need(w.ty, w.cols, n).map_or(Ok(()), |need| self.q8_room(&mut self.q8.lock().unwrap(), need))
    }

    fn gemv(&self, w: &GpuTensor, x: u64, y: u64) -> anyhow::Result<()> {
        let (ncols, kn) = Self::gemv_cols("gemv", w.ty, w.cols)?;
        let (c, rpw) = Self::gemv_cfg_sk(w.ty, w.rows, w.cols).unwrap_or_else(|| Self::gemv_cfg(w.ty, w.rows, w.cols, 1));
        launch!(self, &kn, c, w.ptr, x, y, w.rows as i32, ncols, rpw, 0u64, 0i64, 0i64, 0i32, w.scale, 1.0f32);
        self.adapters.after(self, w, x, w.cols, y, w.rows, 1)
    }

    fn gemvn(&self, w: &GpuTensor, x: u64, x_stride: usize, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        self.gemvq(w, x, x_stride, 0, y, y_stride, nt)
    }

    fn gemvq(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        self.gemvq_pair(w, x, x_stride, xq, y, y_stride, nt, (0, 0, 0, 1.0f32), 1)?;
        self.adapters.after(self, w, x, x_stride, y, y_stride, nt)
    }

    fn gemvq2_silu(&self, a: &GpuTensor, b: &GpuTensor, x: u64, _xq: u64, ya: u64, yb: u64, sc: f32, nt: usize) -> anyhow::Result<bool> {
        // The fused silu keeps hc_silu's bits only for a matrix of scale 1 (y * 1 * sc == y * sc). One token only.
        if a.adapter.is_some() || b.adapter.is_some() || nt != 1 || !Self::float_ty(a.ty) || a.ty != b.ty || a.cols != b.cols || a.rows < b.rows || a.scale != 1.0 { return Ok(false); }
        let (ncols, k1) = Self::gemv_cols("gemv", a.ty, a.cols)?;
        let (mut c, rpw) = Self::gemv_cfg_sk(a.ty, a.rows, a.cols).unwrap_or_else(|| Self::gemv_cfg(a.ty, a.rows, a.cols, 1));
        c.grid_dim.2 = 2;
        launch!(self, &k1, c, a.ptr, x, ya, a.rows as i32, ncols, rpw, 1u64, b.ptr as i64 - a.ptr as i64, yb as i64 - ya as i64, b.rows as i32, sc, b.scale);
        Ok(true)
    }

    // One launch for both matrices.
    fn gemvq2(&self, a: &GpuTensor, b: &GpuTensor, x: u64, x_stride: usize, xq: u64, ya: u64, yb: u64, nt: usize) -> anyhow::Result<()> {
        if a.ty != b.ty || a.cols != b.cols {
            self.gemvq(a, x, x_stride, xq, ya, a.rows, nt)?;
            return self.gemvq(b, x, x_stride, xq, yb, b.rows, nt);
        }
        // The launch is sized for the larger matrix.
        let ((a, ya), (b, yb)) = if a.rows >= b.rows { ((a, ya), (b, yb)) } else { ((b, yb), (a, ya)) };
        self.gemvq_pair(a, x, x_stride, xq, ya, a.rows, nt, (b.ptr as i64 - a.ptr as i64, yb as i64 - ya as i64, b.rows as i32, b.scale), 2)?;
        self.adapters.after(self, a, x, x_stride, ya, a.rows, nt)?;
        self.adapters.after(self, b, x, x_stride, yb, b.rows, nt)
    }

    fn moe_gemv(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64) -> anyhow::Result<()> {
        let (ncols, kn) = Self::gemv_cols("moe_gemv", ty, cols)?;
        // MiniCPM5's single-token top-16: fully populated warps and prequantized activations.
        if k == 16 && (stride as i64) >= 0 && xq != 0 {
            let shape = match (ty, rows, cols, xg, pair.is_some()) {
                (GgmlType::Q4K, 512, 2048, 16, true) => Some(("cpm_gu", 2)),
                (GgmlType::Q4K, 2048, 512, 1, false) => Some(("cpm_d4", 4)),
                (GgmlType::Q6K, 2048, 512, 1, false) => Some(("cpm_d6", 4)),
                _ => None,
            };
            if let Some((name, nr)) = shape {
                let (w2, y2) = pair.unwrap_or((0, 0));
                let mut c = cfg(((rows / (4 * nr)) as u32, 16), 128, 0);
                if pair.is_some() { c.grid_dim.2 = 2; }
                launch!(self, name, c, w, ids, stride as i64, y, w2, y2, xq);
                return Ok(());
            }
        }
        let (mut c, mut rpw) = Self::gemv_cfg(ty, rows, cols, k);
        // At least 2 rows per warp: an expert's x quantization (once per block) then covers 2 * warps rows.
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

    fn moe_gemv_blocks(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64, blocks: usize) -> anyhow::Result<()> {
        let (ncols, kn) = Self::gemv_cols("moe_gemv", ty, cols)?;
        let (mut c, _) = Self::gemv_cfg(ty, rows, cols, k);
        let wpb = c.block_dim.0 as usize / 32;
        let rpw = rows.div_ceil(wpb * blocks.max(1)).max(1);
        c.grid_dim.0 = rows.div_ceil(wpb * rpw) as u32;
        let (w2, y2) = pair.unwrap_or((0, 0));
        c.grid_dim.2 = if pair.is_some() { 2 } else { 1 };
        if xq != 0 { c.shared_mem_bytes = 0; }
        launch!(self, &kn, c, w, ids, stride as i64, x, x_stride as i32, xg as i32, y, rows as i32, ncols, rpw as i32, w2, y2, xq);
        Ok(())
    }

    fn supports_gemv_rows(&self) -> bool { true }

    fn gemv_rows(&self, w: &GpuTensor, x: u64, ids: u64, n_rows: usize, y: u64) -> anyhow::Result<()> {
        self.gemv_rows_n(w, x, w.cols, 0, ids, n_rows, y, 1)
    }

    /// `y[t * n_rows + i] = W[ids[i]] x[t]`: gemvn's launch over the rows named by `ids` (i32), four inputs a launch.
    fn gemv_rows_n(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, ids: u64, n_rows: usize, y: u64, nt: usize) -> anyhow::Result<()> {
        if Self::float_ty(w.ty) || w.adapter.is_some() { bail!("gemv_rows: float weights or an adapter unsupported"); }
        if nt == 0 { bail!("gemv_rows_n: no inputs"); }
        if n_rows == 0 { return Ok(()); }
        let (ncols, kn) = Self::gemv_cols("gemvr", w.ty, w.cols)?;
        let (mut c, rpw) = Self::gemv_cfg(w.ty, n_rows, w.cols, 1);
        let per = c.shared_mem_bytes;
        for t0 in (0..nt).step_by(4) {
            let n = (nt - t0).min(4);
            let (xt, yt) = (x + 4 * (t0 * x_stride) as u64, y + 4 * (t0 * n_rows) as u64);
            let (xqt, xdo) = if xq == 0 { (0, 0) } else { (xq + (t0 * w.cols) as u64, ((nt - t0) * w.cols + t0 * w.cols / 8) as i64) };
            c.shared_mem_bytes = if xq == 0 { per * n as u32 } else { 0 };
            if c.shared_mem_bytes > self.max_smem { bail!("gemv_rows: {} columns need {} B of shared memory", w.cols, c.shared_mem_bytes); }
            launch!(self, &kn, c, w.ptr, ids, xt, x_stride as i32, yt, n_rows as i32, ncols, rpw, n as i32, xqt, xdo, w.scale);
        }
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
        // Short attention heads leave most of a 512-thread block idle. Past n the
        // reduction only sees zeros, so trimming whole warps preserves its order.
        let block = if n <= 256 && rows >= 256 { nr_block(n) } else { 512 };
        launch!(self, "rms_norm", cfg((rows as u32, 1), block, 0), x, x_stride as i32, w, out, out_stride as i32, n as i32, eps, xq, res, 1i32);
        Ok(())
    }

    fn rms_norm_streams(&self, x: u64, w: u64, out: u64, n: usize, hc: usize, nt: usize, eps: f32, xq: u64) -> anyhow::Result<()> {
        launch!(self, "rms_norm", cfg(((nt * hc) as u32, 1), 512, 0), x, n as i32, w, out, n as i32, n as i32, eps, xq, 0u64, hc as i32);
        Ok(())
    }

    fn argmax_rows(&self, x: u64, n: usize, rows: usize, out: u64) -> anyhow::Result<()> {
        // One block per row reads 1 MB (a 248320-token vocabulary) in ~75 us; AMAX_PARTS blocks per row share it.
        let part = self.ptr(&self.am);
        anyhow::ensure!(rows * AMAX_PARTS <= self.am.len(), "argmax_rows: {rows} rows");
        launch!(self, "argmax_part", cfg((AMAX_PARTS as u32, rows as u32), 256, 0), x, n as i32, part);
        launch!(self, "argmax_rows", cfg((rows as u32, 1), AMAX_PARTS as u32, 0), part, n as i32, out);
        Ok(())
    }

    fn topk_rows(&self, x: u64, n: usize, rows: usize, k: usize) -> anyhow::Result<Option<Vec<(u32, f32)>>> {
        if k == 0 || k > n || k > TOPK_MAX_K || rows == 0 || rows > TOPK_MAX_ROWS || n == 0 || n > i32::MAX as usize {
            return Ok(None);
        }
        let n_out = rows * k;
        let tk_part = match self.tk_part.get() {
            Some(b) => b,
            None => {
                let b = self.stream.alloc_zeros(TOPK_MAX_ROWS * TOPK_PARTS * TOPK_MAX_K)?;
                let _ = self.tk_part.set(b);
                self.tk_part.get().unwrap()
            }
        };
        let tk_out = match self.tk_out.get() {
            Some(b) => b,
            None => {
                let b = self.stream.alloc_zeros(TOPK_MAX_ROWS * TOPK_MAX_K)?;
                let _ = self.tk_out.set(b);
                self.tk_out.get().unwrap()
            }
        };
        let part = self.ptr(tk_part);
        let out = self.ptr(tk_out);
        launch!(self, "topk_part", cfg((TOPK_PARTS as u32, rows as u32), 256, 0), x, n as i32, k as i32, part);
        launch!(self, "topk_rows", cfg((rows as u32, 1), 256, 0), part, n as i32, k as i32, TOPK_PARTS as i32, out);
        self.ctx.bind_to_thread()?;
        let mut raw = [[0i32; 2]; TOPK_MAX_ROWS * TOPK_MAX_K];
        let dst = unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<u8>(), n_out * 8) };
        unsafe { result::memcpy_dtoh_async(dst, out, self.stream.cu_stream()) }?;
        self.stream.synchronize()?;
        let mut res = Vec::with_capacity(n_out);
        for &[vb, idx] in &raw[..n_out] {
            if idx < 0 || (idx as usize) >= n {
                return Ok(None);
            }
            res.push((idx as u32, f32::from_bits(vb as u32)));
        }
        Ok(Some(res))
    }

    fn l2_norm(&self, x: u64, n: usize, per: usize, stride: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
        launch!(self, "l2_norm", cfg((rows as u32, 1), 128, 0), x, n as i32, per as i32, stride as i32, eps);
        Ok(())
    }

    fn minicpm5_qkvg(&self, w: [&GpuTensor; 4], xq: u64, out: [u64; 4]) -> anyhow::Result<bool> {
        let [q, k, v, gate] = w;
        if xq == 0 || w.iter().any(|a| a.cols != 2048 || a.scale != 1.0 || a.adapter.is_some())
            || [q.rows, k.rows, v.rows, gate.rows] != [4096, 256, 256, 4096]
            || [q, k, gate].iter().any(|a| a.ty != GgmlType::Q4K)
            || !matches!(v.ty, GgmlType::Q4K | GgmlType::Q6K) { return Ok(false); }
        launch!(self, "cpm_qkvg", cfg((8704 / 4, 1), 128, 0), q.ptr, k.ptr, v.ptr, gate.ptr,
            out[0], out[1], out[2], out[3], xq, (v.ty == GgmlType::Q6K) as i32);
        Ok(true)
    }

    fn minicpm5_rope(&self, q: u64, k: u64, gate: u64, packed: u64, hd: usize, nh: usize, nkv: usize, nt: usize, n_rot: usize, step: u64, base: f32) -> anyhow::Result<bool> {
        if n_rot < 2 || nt == 0 { return Ok(false); }
        let fr = self.rope_fr(base, n_rot)?;
        launch!(self, "rope_neox_qk", cfg((nt as u32, (nh + nkv) as u32), (n_rot / 2) as u32, 0), q, k, hd as i32, nh as i32, nkv as i32, n_rot as i32, gate, packed, step, base, fr);
        Ok(true)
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

    fn rms_norm_rope_kv(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64) -> anyhow::Result<()> {
        anyhow::ensure!(n_rot <= n.min(512) && n % 32 == 0, "rms_norm_rope: head of {n}, n_rot {n_rot}");
        let fr = self.rope_fr(base, n_rot)?;
        let cs = self.rope_cs(step, 0, rows / per, n_rot, fr)?;
        launch!(self, "rms_norm_rope", cfg((rows as u32, 1), nr_block(n), 0), x, x_stride as i32, w, out, n as i32, eps, per as i32, n_rot as i32, step, base, v, kc, vc,
                0i32, 0u64, 0i32, 0u64, 0u64, 0i32, fr, 0u64, cs);
        Ok(())
    }

    // Both in one launch: the q rows come first.
    fn rms_norm_rope_qk(&self, q: u64, q_stride: usize, qw: u64, qo: u64, qrows: usize, qper: usize, k: u64, kw: u64, ko: u64, krows: usize, kper: usize,
                        n: usize, eps: f32, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64) -> anyhow::Result<()> {
        anyhow::ensure!(n_rot <= n.min(512) && n % 32 == 0, "rms_norm_rope: head of {n}, n_rot {n_rot}");
        let fr = self.rope_fr(base, n_rot)?;
        let cs = self.rope_cs(step, 0, krows / kper, n_rot, fr)?;
        launch!(self, "rms_norm_rope", cfg(((qrows + krows) as u32, 1), nr_block(n), 0), k, n as i32, kw, ko, n as i32, eps, kper as i32, n_rot as i32, step, base, v, kc, vc,
                qrows as i32, q, q_stride as i32, qw, qo, qper as i32, fr, 0u64, cs);
        Ok(())
    }

    fn kv_rows(&self) -> bool { true }

    fn rms_norm_rope_qk_rows(&self, q: u64, q_stride: usize, qw: u64, qo: u64, nh: usize, k: u64, kw: u64, ko: u64, nkv: usize, hd: usize, eps: f32, n_rot: usize,
                             step: u64, base: f32, v: u64, kvt: u64, nt: usize) -> anyhow::Result<()> {
        anyhow::ensure!(n_rot <= hd.min(512) && hd % 32 == 0, "rms_norm_rope: head of {hd}, n_rot {n_rot}");
        let fr = self.rope_fr(base, n_rot)?;
        let cs = self.rope_cs(step, kvt, nt, n_rot, fr)?;
        launch!(self, "rms_norm_rope", cfg(((nt * (nh + nkv)) as u32, 1), nr_block(hd), 0), k, hd as i32, kw, ko, hd as i32, eps, nkv as i32, n_rot as i32, step, base, v, 0u64, 0u64,
                (nt * nh) as i32, q, q_stride as i32, qw, qo, nh as i32, fr, kvt, cs);
        Ok(())
    }

    fn attn_rows(&self, q: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, nt: usize, sink: u64, win: usize, kvt: u64, splits: usize) -> anyhow::Result<()> {
        self.attn(q, 0, 0, qg, out, part, step, nh, nkv, hd, scale, 0, nt, 0, 0, 0, sink, win, kvt, splits)
    }

    fn nemo_indexed_decode(&self, nh: usize, hd: usize) -> bool { self.int8_mma && (nh, hd) == (16, 256) }

    fn nemo_kv_rows(&self, k: u64, v: u64, ik: u64, nw: u64, nb: u64, kc: u64, vc: u64, ic: u64, wi: u64, wo: u64, hk: [u64; 3],
                    nt: usize, hd: usize, id: usize, ih: usize, eps: f32, ws: f32) -> anyhow::Result<()> {
        anyhow::ensure!(hd <= 256 && id <= 256 && ih <= 256 && nt <= 65535, "unsupported NemoChonk cache shape");
        launch!(self, "nemo_kv_rows", cfg((nt as u32, 1), 256, 0), k, v, ik, nw, nb, kc, vc, ic, wi, wo, hk[0], hk[1], hk[2],
            hd as i32, id as i32, ih as i32, eps, ws);
        Ok(())
    }

    fn attn_sel_split(&self, q: u64, kc: u64, vc: u64, idx: u64, cnt: u64, out: u64, part: u64, nt: usize, nh: usize, nkv: usize,
                      hd: usize, ns: usize, scale: f32, chunk: usize) -> anyhow::Result<()> {
        anyhow::ensure!(nkv == 1 && self.nemo_indexed_decode(nh, hd) && chunk > 0 && ns > chunk, "unsupported split attention shape");
        let splits = ns.div_ceil(chunk);
        launch!(self, "nemo_attn_tc", cfg((nt as u32, splits as u32), 128, 0), q, kc, vc, idx, cnt, part, ns as i32, scale, chunk as i32);
        launch!(self, "mla_combine", cfg(((nt*nh) as u32, 1), 128, 0), part, out, hd as i32, splits as i32);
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

    fn nemo_kv(&self, k: u64, v: u64, ik: u64, nw: u64, nb: u64, kc: u64, vc: u64, ic: u64, pos: usize, hd: usize, id: usize, eps: f32) -> anyhow::Result<()> {
        anyhow::ensure!(id <= 256, "nemo_kv: indexer width {id} is over 256");
        launch!(self, "nemo_kv", cfg((1, 1), 256, 0), k, v, ik, nw, nb, kc, vc, ic, pos as i32, hd as i32, id as i32, eps);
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
    fn nemo_gdp_wy(&self, mixed: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64,
                   scratch: u64, h: usize, nt: usize, eps: f32, dmin: Option<f32>) -> anyhow::Result<bool> {
        if !(128..=65535).contains(&nt) || h != 24 || !self.fns.contains_key("k_gdp_wy_prep_c16")
            || self.nb.load(Relaxed) != usize::MAX { return Ok(false); }
        let blocks = nt.div_ceil(16);
        // Each (block, head) needs 36,880 bytes, including the last partial block.
        if blocks * 36880 > nt * 704 * 4 { return Ok(false); }
        launch!(self, "k_gdp_wy_prep_c16", cfg((blocks as u32, h as u32), 192, 0),
            mixed, al, be, a, dtb, scratch, 0i32, nt as i32, h as i32, dmin.unwrap_or(f32::NEG_INFINITY), 1.0 / 128f32.sqrt());
        launch!(self, "k_gdp_wy_scan_c16", cfg((h as u32, 8), 128, 0),
            scratch, s, o, gt, 0i32, nt as i32, blocks as i32, h as i32);
        launch!(self, "nemo_norm", cfg((h as u32, nt as u32), 64, 0), o, norm, h as i32, 64i32, eps);
        Ok(true)
    }

    fn nemo_gdp_ring(&self, mixed: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64, _rec: u64, mid: u64,
                     h: usize, dk: usize, dv: usize, r: usize, nt: usize, ch: usize, scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<()> {
        anyhow::ensure!(mid == 0, "nemo_gdp_ring: CUDA does not keep the state after the first token");
        self.nemo_gdp_scan(mixed, al, be, gt, dtb, a, norm, s, o, h, dk, dv, r, nt, ch, scale, eps, dmin)
    }

    fn nemo_select(&self, q: u64, w: u64, k: u64, scratch: u64, ids: u64, nt: usize, nk: usize, scale: f32) -> anyhow::Result<()> {
        // With at most 2048 keys the selection kernel never reads scores.
        if nk > 2048 && nt >= 32 && self.fns.contains_key("nemo_scores_tiled") {
            launch!(self, "nemo_scores_tiled", cfg((nk.div_ceil(64) as u32, nt.div_ceil(32) as u32), 128, 0), q, w, k, scratch, nt as i32, nk as i32, scale);
        } else if nk > 2048 {
            launch!(self, "nemo_scores", cfg((nk.div_ceil(8) as u32, nt.div_ceil(4) as u32), 256, 0), q, w, k, scratch, nt as i32, nk as i32, scale);
        }
        launch!(self, "nemo_select", cfg((nt as u32, 1), 256, 0), scratch, ids, nt as i32, nk as i32);
        Ok(())
    }

    fn nemo_attend(&self, q: u64, k: u64, v: u64, ids: u64, out: u64, p0: usize, nt: usize, nh: usize, scale: f32) -> anyhow::Result<()> {
        launch!(self, "nemo_attend", cfg((nh as u32, nt as u32), 256, 0), q, k, v, ids, out, p0 as i32, nh as i32, scale);
        Ok(())
    }

    fn nemo_conv_chunk(&self, qkv: u64, st: u64, w: u64, y: u64, ch: usize, nt: usize, nn: usize) -> anyhow::Result<()> {
        anyhow::ensure!(nn * 128 <= ch && nt <= 65535, "invalid Nano convolution shape");
        launch!(self, "conv_seq", Self::grid(nt * ch), qkv, st, w, y, ch as i32, 4i32, nt as i32);
        launch!(self, "nemo_l2", cfg((nn as u32, nt as u32), 128, 0), y, ch as i32);
        Ok(())
    }

    fn nemo_conv_state(&self, qkv: u64, st: u64, ch: usize, nt: usize) -> anyhow::Result<()> {
        launch!(self, "conv_state", Self::grid(ch), qkv, st, ch as i32, 4i32, nt as i32, 0u64, 0i32);
        Ok(())
    }

    fn nemo_gdp(&self, mixed: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64,
                h: usize, dk: usize, dv: usize, r: usize, scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<()> {
        anyhow::ensure!(dk == 128 && r == 3, "unsupported Nano key width or update count");
        let ch = h * (4 * dk + 3 * dv);
        launch!(self, "nemo_l2", cfg(((4 * h) as u32, 1), 128, 0), mixed, ch as i32);
        self.nemo_gdp_scan(mixed, al, be, gt, dtb, a, norm, s, o, h, dk, dv, r, 1, ch, scale, eps, dmin)
    }

    fn nemo_gdp_scan(&self, mixed: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64,
                     h: usize, dk: usize, dv: usize, r: usize, nt: usize, ch: usize, scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<()> {
        anyhow::ensure!(dk == 128 && r == 3 && (4..=64).contains(&dv) && dv % 4 == 0 && ch == h * (4 * dk + 3 * dv)
            && (1..=65535).contains(&nt), "unsupported Nano scan shape");
        launch!(self, "nemo_scan", cfg(((h * dv / 4) as u32, 1), if nt >= 16 { 128 } else { 32 }, 0), mixed, al, be, gt, dtb, a, s, o,
            h as i32, dv as i32, nt as i32, ch as i32, scale, dmin.unwrap_or_default(), dmin.is_some() as i32);
        launch!(self, "nemo_norm", cfg((h as u32, nt as u32), 64, 0), o, norm, h as i32, dv as i32, eps);
        Ok(())
    }

    fn nemo_iq(&self, ty: GgmlType, tiles: u64, ntiles: usize, ids: u64, x: u64, q: u64,
               out: u64, rows: usize, cols: usize, nx: usize) -> anyhow::Result<()> {
        let kind = match ty {
            GgmlType::IQ2XXS => 16i32, GgmlType::IQ2XS => 17, GgmlType::IQ1S => 19, GgmlType::IQ2S => 22,
            _ => bail!("unsupported Nemo expert type"),
        };
        anyhow::ensure!(cols % 256 == 0 && rows % 16 == 0 && ntiles <= 65535, "invalid Nemo expert shape");
        let blocks = i32::try_from(nx * (cols / 256))?;
        launch!(self, "nemo_q8k", cfg(((blocks as u32).div_ceil(8), 1), 256, 0), x, q, blocks);
        launch!(self, "nemo_iq", cfg(((rows / 16) as u32, ntiles as u32), 128, 0),
            kind, tiles, ids, q, out, rows as i32, (cols / 256) as i32, blocks);
        Ok(())
    }

    fn nemo_down(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, x: u64, n: usize, y: u64, lim: f32) -> anyhow::Result<()> {
        if self.fns.contains_key("nemo_relu_q8") && self.int8_x(ty, cols) && self.nb.load(Relaxed) >= BESIDE {
            return self.gemm_raw(ty, rows, cols, tiles, n_tiles, 0, 0, x, cols, n, 0, y, rows, 0, 1.0, Some(lim));
        }
        self.relu_sqr(x, n * cols, lim)?;
        self.gemm(ty, rows, cols, tiles, n_tiles, x, cols, n, 0, y, rows, 0)
    }

    fn cascade_scan(&self, proj: u64, params: u64, hist: u64, new_hist: u64, xbc: u64, state: u64, out: u64, nt: usize) -> anyhow::Result<()> {
        launch!(self, "cascade_conv", cfg((24, nt as u32), 256, 0), proj, params, hist, new_hist, xbc, nt as i32);
        launch!(self, "cascade_scan", cfg((1024, 1), 128, 0), proj, params, xbc, state, out, nt as i32);
        Ok(())
    }

    fn relu_sqr(&self, x: u64, n: usize, lim: f32) -> anyhow::Result<()> {
        if n == 0 { return Ok(()); }
        let count = i32::try_from(n)?;
        launch!(self, "nemo_relu_sqr", Self::grid(n), x, count, lim);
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
    fn hy4_attn(&self, qn: u64, q: u64, kv: u64, sink: u64, idx: u64, out: u64, nh: usize, nt: usize) -> anyhow::Result<()> {
        launch!(self, "hy4_attn", cfg((nh as u32, nt as u32), 256, 0), qn, q, kv, sink, idx, out);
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
    fn ds_hc(&self) -> bool { DS_HC.iter().all(|k| self.fns.contains_key(*k)) }
    fn ds_hc_collapse(&self, xs: u64, c: u64, y: u64, rows: usize, n: usize) -> anyhow::Result<()> {
        ds_hc_shape(rows, n)?;
        launch!(self, "ds_hc_collapse", Self::grid(rows * n), xs, c, y, rows as i32, n as i32);
        Ok(())
    }
    fn ds_hc_rms(&self, x: u64, w: u64, y: u64, rows: usize, n: usize, eps: f32) -> anyhow::Result<()> {
        ds_hc_shape(rows, n)?;
        // A warp a row, four warps a block.
        launch!(self, "ds_hc_rms", cfg((rows.div_ceil(4) as u32, 1), 128, 0), x, w, y, rows as i32, n as i32, eps);
        Ok(())
    }
    fn ds_hc_post(&self, xs: u64, f: u64, c: u64, rows: usize, n: usize) -> anyhow::Result<()> {
        ds_hc_shape(rows, n)?;
        launch!(self, "ds_hc_post", Self::grid(rows * n), xs, f, c, rows as i32, n as i32);
        Ok(())
    }
    fn mla_reserve(&self, nt: usize, nh: usize, hd: usize, vd: usize, nmax: usize) -> anyhow::Result<()> {
        self.mla_split(nt, nh, if Self::mla_tc(nt, nh, hd, vd, 0) { 32 } else { 4 }, vd, nmax).map(|_| ())
    }
    fn ds_prefill_chain(&self) -> bool { self.fns.contains_key("ds_transpose") }
    fn ds_transpose(&self, x: u64, y: u64, outer: usize, inner: usize, width: usize) -> anyhow::Result<()> {
        let n = outer.checked_mul(inner).and_then(|x| x.checked_mul(width)).unwrap_or(0);
        anyhow::ensure!(n > 0 && n <= i32::MAX as usize, "ds_transpose: bad shape");
        launch!(self, "ds_transpose", Self::grid(n), x, y, outer as i32, inner as i32, width as i32);
        Ok(())
    }
    fn ds_rope(&self, x: u64, xs: usize, y: u64, ys: usize, rows: usize, nh: usize, hd: usize, ow: usize, n_rot: usize, cs: u64, inverse: bool, scale: f32, sink: usize) -> anyhow::Result<()> {
        anyhow::ensure!(n_rot <= hd && n_rot % 2 == 0 && hd <= xs && ow <= ys && (sink == 0 || sink + nh <= ow), "ds_rope: bad shape");
        launch!(self, "ds_rope", Self::grid(rows * ow), x, xs as i32, y, ys as i32, rows as i32, nh as i32, hd as i32, ow as i32, n_rot as i32, cs, inverse as i32, scale, sink as i32);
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
    fn ink_mix_n(&self, blocks: u64, nb: usize, cur: u64, q: u64, nq: usize, out: u64, n: usize, nt: usize) -> anyhow::Result<()> {
        launch!(self, "ink_mix", cfg((nq as u32, nt as u32), 256, 0), blocks, nb as i32, cur, q, out, n as i32, nt as i32);
        Ok(())
    }
    fn ink_ctrl_n(&self, down: u64, gain: u64, forget: u64, cur: u64, nins: usize, msg: u64, gate: u64, out: u64, n: usize, rank: usize, count: usize, nt: usize) -> anyhow::Result<()> {
        // A prompt chunk uses the tiled pair (a weight row is read once per 64 tokens); a decoded token the
        // per-token pair, which has no tile to reuse. Both pairs read and write the same gate layout.
        // STRATA_CTRL_TILE=0 forces the per-token pair, to compare the two on the same text (the flag is cached
        // in `flags` at `Gpu` creation).
        let tiled = nt >= 64 && rank <= 64 && n % 64 == 0 && self.flags.ctrl_tile;
        if tiled {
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
    fn ink_clip_n(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_at0: usize, dst_ring: usize,
        pos0: usize, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(w <= 128, "ink_clip_n: w={w} > 128");
        anyhow::ensure!(self.kv_mode == 0 || dst == 0 || w % 32 == 0, "ink_clip_n: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        launch!(self, "ink_clip", cfg((rows as u32, nt as u32), 128, 0),
            x, scale, w as i32, thr, eps, mul, dst, dst_at0 as i32, ring as i32, pos0 as i32, log_alpha, fl, 0u64);
        Ok(())
    }
    fn ink_clip_pos(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_ring: usize,
        pos_ptr: u64, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(w <= 128, "ink_clip_pos: w={w} > 128");
        anyhow::ensure!(self.kv_mode == 0 || dst == 0 || w % 32 == 0, "ink_clip_pos: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        launch!(self, "ink_clip", cfg((rows as u32, nt as u32), 128, 0),
            x, scale, w as i32, thr, eps, mul, dst, 0i32, ring as i32, 0i32, log_alpha, fl, pos_ptr);
        Ok(())
    }
    fn ink_attn(&self, q: u64, r: u64, sink: u64, gate: u64, k: u64, v: u64, bias: u64, sc: u64, out: u64, rows: usize, at: usize, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize) -> anyhow::Result<()> {
        let (kn, ck) = self.ink_attn_kernel(hd, nr);
        let chunks = rows.div_ceil(ck) as u32;
        launch!(self, kn, cfg((nh as u32, chunks), 128, 0), q, r, sink, k, v, bias, sc, rows as i32, at as i32, 1i32, nkv as i32, hd as i32, nr as i32, ext as i32, 0u64);
        launch!(self, "ink_attn_merge", cfg((nh as u32, 1), 128, 0), sc, gate, out, chunks as i32, hd as i32);
        Ok(())
    }
    fn ink_attn_pos(&self, q: u64, r: u64, sink: u64, gate: u64, k: u64, v: u64, bias: u64, sc: u64, out: u64, max_rows: usize, ring: usize, pos_ptr: u64, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize) -> anyhow::Result<()> {
        let (kn, ck) = self.ink_attn_kernel(hd, nr);
        let chunks = max_rows.div_ceil(ck) as u32;
        launch!(self, kn, cfg((nh as u32, chunks), 128, 0), q, r, sink, k, v, bias, sc, 0i32, 0i32, ring.max(1) as i32, nkv as i32, hd as i32, nr as i32, ext as i32, pos_ptr);
        launch!(self, "ink_attn_merge", cfg((nh as u32, 1), 128, 0), sc, gate, out, chunks as i32, hd as i32);
        Ok(())
    }
    fn ink_attn_prefill(
        &self, q: u64, r: u64, sink: u64, gate: u64, kc: u64, vc: u64, kc_new: u64, vc_new: u64, bias: u64, out: u64,
        pos: usize, nt: usize, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize, ring: usize, win: usize,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(matches!(hd, 32 | 64 | 128), "ink_attn_prefill: unsupported hd={hd}");
        let g = nh / nkv.max(1);
        if hd == 128 && self.kv_mode == 0 && self.flags.attn_tc && self.int8_mma && nr == 16 && nkv > 0 && nh % nkv == 0 && g <= 3 && !self.flags.attn_old {
            launch!(self, "ink_attn_prefill_128_tc", cfg((nt.div_ceil(32) as u32, nkv as u32), (64 * g) as u32, 0),
                q, r, sink, gate, kc, vc, kc_new, vc_new, bias, out,
                pos as i32, nt as i32, nh as i32, nkv as i32, nr as i32, ext as i32, ring.max(1) as i32, win as i32);
            return Ok(());
        }
        let selected = self.flags.prefill_kernel(self.kv_mode, hd, nh, nkv, win);
        if matches!(selected, InkPrefillKernel::KeyParallel4 | InkPrefillKernel::KeyParallel16) {
            // The key-parallel kernels: kp16 (16 queries a block) by default, kp (4) for the A/B. The wrapper
            // falls back to the four-query template for a relative-bias width it cannot read as float4.
            let (kn, qb) = if selected == InkPrefillKernel::KeyParallel4 { ("ink_attn_prefill_128_kp", 4) } else { ("ink_attn_prefill_128_kp16", 16) };
            launch!(self, kn, cfg((nt.div_ceil(qb) as u32, nh as u32), 128, 0),
                q, r, sink, gate, kc, vc, kc_new, vc_new, bias, out,
                pos as i32, nt as i32, nh as i32, nkv as i32, nr as i32, ext as i32, ring.max(1) as i32, win as i32);
        } else if selected == InkPrefillKernel::Old {
            launch!(self, "ink_attn_prefill_128_old", cfg((nt.div_ceil(4) as u32, nh as u32), 128, 0),
                q, r, sink, gate, kc, vc, kc_new, vc_new, bias, out,
                pos as i32, nt as i32, nh as i32, nkv as i32, nr as i32, ext as i32, ring.max(1) as i32, win as i32);
        // Shared-memory prefill supports full-context F16 and Q8.
        } else if selected == InkPrefillKernel::Shared {
            // Every key: a block is one K/V head and `tb` tokens, with 32 keys of K and V in shared memory.
            let tb = (32 / g).min(8);
            launch!(self, &format!("ink_attn_prefill_sh_{hd}"), cfg((nt.div_ceil(tb) as u32, nkv as u32), (32 * tb * g) as u32, (2 * 32 * hd * 4) as u32),
                q, r, sink, gate, kc, vc, kc_new, vc_new, bias, out,
                pos as i32, nt as i32, nh as i32, nkv as i32, nr as i32, ext as i32, i32::MAX, win as i32);
        } else {
            // `ring` is the count of old rows that the kernel wraps at: only a sliding layer wraps.
            launch!(self, &format!("ink_attn_prefill_{hd}"), cfg((nt.div_ceil(4) as u32, nh as u32), 128, 0),
                q, r, sink, gate, kc, vc, kc_new, vc_new, bias, out,
                pos as i32, nt as i32, nh as i32, nkv as i32, nr as i32, ext as i32, if win > 0 { ring.max(1) } else { i32::MAX as usize } as i32, win as i32);
        }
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
    fn hadamard(&self, x: u64, u: u64, s: u64, perm: u64, out: u64, n: usize, block: usize, rows: usize) -> anyhow::Result<()> {
        anyhow::ensure!((2..=4096).contains(&block), "prism.hadamard.block_size {block}: 2 to 4096 on the GPU");
        launch!(self, "hadamard", cfg(((rows * n / block) as u32, 1), block.min(1024) as u32, 0), x, u, s, perm, out, n as i32, block as i32, 1.0 / (block as f32).sqrt());
        Ok(())
    }
    fn swiglu_q(&self, g: u64, u: u64, n: usize, rows: usize, xq: u64) -> anyhow::Result<u64> {
        launch!(self, "swiglu_q", cfg((n.div_ceil(256) as u32, rows as u32), 32, 0), g, u, n as i32, xq);
        Ok(xq)
    }

    fn ssm_gates(&self, beta: u64, g: u64, dt_bias: u64, a: u64, n: usize, nv: usize) -> anyhow::Result<()> {
        launch!(self, "ssm_gates", Self::grid(n), beta, g, dt_bias, a, n as i32, nv as i32);
        Ok(())
    }

    fn conv_silu(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, nn: usize, eps: f32) -> anyhow::Result<()> {
        launch!(self, "conv_silu", cfg((ch.div_ceil(128) as u32, 1), 128, 0), qkv, state, w, y, ch as i32, kw as i32, nn as i32, eps, 0u64);
        Ok(())
    }

    fn deltanet(&self, y: u64, s: u64, beta: u64, g: u64, dt_bias: u64, a: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        let rows = 512 / dk.max(1);  // state rows per warp
        anyhow::ensure!(matches!(dk, 32 | 64 | 128 | 256) && dv % rows == 0, "deltanet: head dims {dk}/{dv} unsupported");
        launch!(self, "deltanet_seq", cfg((nv as u32, dv.div_ceil(8 * rows) as u32), 256, 0),
            y, s, beta, g, o, nk as i32, nv as i32, interleave as i32, dk as i32, dv as i32, scale, t as i32, ych as i32, snap, nsnap as i32,
            dt_bias, a, 0u64);
        Ok(())
    }

    fn conv_silu_rows(&self, qkv: u64, tab: u64, states: &[u64], w: u64, y: u64, ch: usize, kw: usize, eps: f32) -> anyhow::Result<()> {
        launch!(self, "conv_silu", cfg((ch.div_ceil(128) as u32, states.len() as u32), 128, 0), qkv, 0u64, w, y, ch as i32, kw as i32, 0i32, eps, tab);
        Ok(())
    }

    fn deltanet_rows(&self, y: u64, tab: u64, states: &[u64], beta: u64, g: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, ych: usize) -> anyhow::Result<()> {
        let rows = 512 / dk.max(1);
        anyhow::ensure!(matches!(dk, 32 | 64 | 128 | 256) && dv % rows == 0, "deltanet: head dims {dk}/{dv} unsupported");
        let lc = LaunchConfig { grid_dim: (nv as u32, dv.div_ceil(8 * rows) as u32, states.len() as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        launch!(self, "deltanet_seq", lc, y, 0u64, beta, g, o, nk as i32, nv as i32, interleave as i32, dk as i32, dv as i32, scale, 1i32, ych as i32, 0u64, 0i32,
            0u64, 0u64, tab);
        Ok(())
    }

    fn conv_seq(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, t: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        launch!(self, "conv_seq", Self::grid(t * ch), qkv, state, w, y, ch as i32, kw as i32, t as i32);
        launch!(self, "conv_state", Self::grid(ch), qkv, state, ch as i32, kw as i32, t as i32, snap, nsnap as i32);
        Ok(())
    }

    fn dflash_capture(&self, x: &Buf, out: &Buf, gate: &Buf, _scratch: &Buf, n: usize, hc: usize, nt: usize, layer: usize, layers: usize) -> anyhow::Result<()> {
        let dst = out.addr() + (4 * layer * n) as u64;
        launch!(self, "dflash_capture", Self::grid(nt * n), x.addr(), dst, gate.addr(), n as i32, hc as i32, nt as i32, layers as i32);
        Ok(())
    }

    fn dflash2_conv(&self, x: u64, dyn_w: u64, base: u64, out: u64, h: usize, gs: usize, k: usize, t: usize, part: usize) -> anyhow::Result<()> {
        let grid = (h.div_ceil(256) as u32, t as u32);
        launch!(self, "dflash2_conv", cfg(grid, 256, 0), x, dyn_w, base, out, h as i32, gs as i32, k as i32, t as i32, part as i32);
        Ok(())
    }

    fn attn_prefill_m(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32, qm: u64, mw: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        if !matches!(hd, 64 | 128 | 256) { bail!("attention prefill: head_dim {hd} unsupported (64, 128 or 256)"); }
        if hd == 256 && nh == 16 && nkv == 2 && t >= 1024 && qm == 0 && sink == 0 && win == 0
            && self.fns.contains_key("attn_wide_256") {
            launch!(self, "attn_wide_256", cfg((t.div_ceil(128) as u32, nh as u32), 256, WIDE_FA_SMEM as u32),
                q, kc, vc, qg, out, step, t as i32, nh as i32, nkv as i32, scale);
            return Ok(());
        }
        let llama = llama_numerics();
        let (bq, _bk, threads, smem) = attn_prefill_geom(hd, self.pascal, self.turing, llama);
        let name = format!("attn_prefill_{hd}");
        let stat = self.f(&name).shared_size_bytes().unwrap_or(0).max(0) as usize;
        anyhow::ensure!(stat + smem <= self.max_smem as usize,
            "attention prefill: head_dim {hd}{} needs {} B of shared memory ({stat} B static + {smem} B dynamic), {} B allowed on this device (use --chunk 0)",
            if llama { " (--llama-numerics)" } else { "" }, stat + smem, self.max_smem);
        // With a QSA mask, the block loads and walks only the key tiles some row of it can see (bit-exact: the warps
        // skip the others anyway). STRATA_QSA_TILE_SKIP=0 walks every tile, as before: the A/B instrument, read at each
        // launch so one process (and the kernel test) can compare both.
        let ts = (qm != 0 && std::env::var("STRATA_QSA_TILE_SKIP").map_or(true, |v| v != "0")) as i32;
        launch!(self, &name, cfg((t.div_ceil(bq) as u32, nh as u32), threads, smem as u32),
            q, kc, vc, qg, out, step, t as i32, nh as i32, nkv as i32, scale, qm, mw as i32, sink, win as i32, ts);
        Ok(())
    }

    fn attn_prefill_gather(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize,
                           hd: usize, scale: f32, sel: u64, sst: usize) -> anyhow::Result<()> {
        anyhow::ensure!(attn_prefill_gather_fits(nh, nkv, hd),
                        "attn_prefill_gather: head_dim {hd} with {nh} heads on {nkv} KV heads unsupported (256, group 1/2/4/8/12/16)");
        let smem = attn_prefill_gather_smem(nh / nkv, hd);
        anyhow::ensure!(smem <= self.max_smem as usize,
                        "attn_prefill_gather: {smem} B of shared memory, {} allowed", self.max_smem);
        launch!(self, "attn_prefill_gather", cfg((t as u32, nkv as u32), 128, smem as u32),
                q, kc, vc, qg, out, step, t as i32, nh as i32, nkv as i32, scale, sel, sst as i32);
        Ok(())
    }

    /// Gather consumes every stored KV format; turbo rows are rotated and inverse-transformed inside the kernel.
    fn has_qsa_gather(&self) -> bool {
        attn_prefill_gather_reads_kv(self.kv_k_mode, self.kv_v_mode)
    }

    /// CUDA gather is experimental and opt-in: the numeric `STRATA_CUDA_QSA_GATHER` is the exact prompt-position
    /// threshold, `auto` resolves `idx_top_k * factor` with checked arithmetic and logs the result once (or its
    /// reason). Unset or `0` keeps gather disabled; the factor is a heuristic, not a cross-GPU law.
    fn qsa_gather_min(&self, idx_top_k: usize) -> Option<usize> {
        let resolved = resolve_qsa_gather(self.qsa_policy, idx_top_k, self.has_qsa_gather());
        if let QsaGatherPolicy::Auto { .. } = self.qsa_policy {
            let line = match resolved {
                Some(t) => format!(
                    "CUDA QSA gather auto: threshold {t} = idx_top_k {idx_top_k} x factor (heuristic, not a cross-GPU law)"),
                None if idx_top_k == 0 => "CUDA QSA gather auto: the model has no QSA idx_top_k; gather stays disabled".to_string(),
                None => format!("CUDA QSA gather auto: idx_top_k {idx_top_k} x factor overflows; gather stays disabled"),
            };
            // Log only on the first successful `set`: `qsa_gather_min` runs per chunk, so a later re-resolve must
            // not repeat the stored line. OnceLock::set returns Err after the first call.
            if self.qsa_auto_log.set(Some(line.clone())).is_ok() {
                crate::say!("{line}");
            }
        }
        resolved
    }

    fn attn_sel(&self, q: u64, kc: u64, vc: u64, idx: u64, cnt: u64, out: u64, nt: usize, nh: usize, nkv: usize, hd: usize, ns: usize, scale: f32) -> anyhow::Result<()> {
        let per = nh / nkv.max(1);
        anyhow::ensure!(hd % 32 == 0 && hd <= 256 && nkv > 0 && nh % nkv == 0 && per <= 32, "attn_sel: unsupported shape nh={nh} nkv={nkv} hd={hd}");
        if nkv == 1 && self.nemo_indexed_decode(nh, hd) {
            launch!(self, "nemo_attn_tc", cfg((nt as u32, 1), 128, 0), q, kc, vc, idx, cnt, out, ns as i32, scale, ns as i32);
            return Ok(());
        }
        launch!(self, "attn_sel", cfg((nt as u32, nkv as u32), (per * 32) as u32, (((per + 64) * hd + per * 32 + 32) * 4) as u32),
            q, kc, vc, idx, cnt, out, nh as i32, nkv as i32, hd as i32, ns as i32, scale);
        Ok(())
    }

    fn mla_attn(&self, q: u64, kc: u64, idx: u64, cnt: u64, out: u64, nt: usize, nh: usize, hd: usize, vd: usize, ns: usize, nmax: usize, qp: u64, qps: usize, qsc: f32) -> anyhow::Result<()> {
        let tc = Self::mla_tc(nt, nh, hd, vd, qp);
        anyhow::ensure!(tc || (qp == 0 && qsc == 1.0), "mla_attn: split or scaled queries need the tensor-core kernel");
        let hb = if tc { 32 } else { 4 };
        let smem = if tc { 4 * 32 * (hd + 8) + 4 * (32 * 33 + 32 * 20 + 64) } else { 4 * hb * hd + 128 * (hd / 2 + 1) };
        anyhow::ensure!(hd % 2 == 0 && vd % 64 == 0 && vd <= 512 && vd <= hd && nh % hb == 0 && smem <= self.max_smem as usize, "mla_attn: unsupported shape nh={nh} hd={hd} vd={vd}");
        let (nsp, pa, _part) = self.mla_split(nt, nh, hb, vd, nmax)?;
        let lc = LaunchConfig { grid_dim: (nt as u32, (nh / hb) as u32, nsp as u32), block_dim: (if tc { 256 } else { 128 }, 1, 1), shared_mem_bytes: smem as u32 };
        if tc {
            launch!(self, "mla_attn_tc", lc, q, kc, idx, cnt, out, pa, nh as i32, hd as i32, vd as i32, ns as i32, nsp as i32, qp, qps as i32, qsc);
        } else {
            launch!(self, "mla_attn", lc, q, kc, idx, cnt, out, pa, nh as i32, hd as i32, vd as i32, ns as i32, nsp as i32);
        }
        if nsp > 1 { launch!(self, "mla_combine", cfg(((nt * nh) as u32, 1), 128, 0), pa, out, vd as i32, nsp as i32); }
        if nt > 1 && std::env::var_os("STRATA_DS_PROF").is_some() {
            let kernel = if tc { "mla_attn_tc" } else { "mla_attn" };
            eprintln!("DS_MLA kernel={kernel} nt={nt} nh={nh} hd={hd} vd={vd} splits={nsp}");
        }
        Ok(())
    }

    fn idx_score(&self, q: u64, w: u64, k: u64, out: u64, nt: usize, nk: usize, nh: usize, hd: usize) -> anyhow::Result<()> {
        anyhow::ensure!(hd == 128, "idx_score: head dim {hd} not supported");
        // A few queries: the old tile wastes the threads of the missing queries and has too few blocks.
        if nt <= 4 && nh % 8 == 0 && nh <= 64 {
            launch!(self, "idx_score_dec", cfg((nk.div_ceil(32) as u32, nt as u32), 256, 0), q, w, k, out, nk as i32, nh as i32);
        } else {
            launch!(self, "idx_score", cfg((nk.div_ceil(64) as u32, nt.div_ceil(64) as u32), 256, 0), q, w, k, out, nt as i32, nk as i32, nh as i32);
        }
        Ok(())
    }

    fn vit_attn(&self, q: u64, k: u64, v: u64, out: u64, n: usize, nh: usize, hd: usize, scale: f32) -> anyhow::Result<()> {
        // sm_80+: the tensor-core kernel, the head padded to 80 or 128 (STRATA_VIT_SCALAR=1 keeps the scalar one).
        let tc = [80, 128].into_iter().find(|&p| hd <= p);
        if let Some(p) = tc.filter(|_| self.int8_mma && hd % 4 == 0 && std::env::var_os("STRATA_VIT_SCALAR").is_none()) {
            launch!(self, &format!("vit_attn_tc_{p}"), cfg((n.div_ceil(64) as u32, nh as u32), 128, 0),
                q, k, v, out, n as i32, nh as i32, hd as i32, scale);
            return Ok(());
        }
        // Within the 48 KiB a block gets without an opt-in: hd up to 175.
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

    fn gemm_x16_ok(&self, w: &GpuTensor) -> bool { self.int8_mma && w.ty == GgmlType::F16 && w.ptr % 16 == 0 && w.cols % 64 == 0 }

    fn gemm_x16(&self, w: &GpuTensor, n: usize, x: u64, xs: usize, y: u64, ys: usize) -> anyhow::Result<()> {
        anyhow::ensure!(self.gemm_x16_ok(w) && x % 16 == 0 && xs % 8 == 0, "gemm_x16: {} {} x {}, stride {xs}", w.ty.name(), w.rows, w.cols);
        launch!(self, "gemm_x16", cfg((w.rows.div_ceil(128) as u32, n.div_ceil(128) as u32), 256, 0), w.ptr, x, y, n as i32, xs as i32, ys as i32, w.rows as i32, w.cols as i32, w.scale);
        Ok(())
    }

    fn vit_x16_ok(&self, hd: usize) -> bool { hd == 128 && self.int8_mma }

    fn vit_attn_x16(&self, q: u64, k: u64, v: u64, out: u64, half: bool, n: usize, nh: usize, hd: usize, scale: f32) -> anyhow::Result<()> {
        anyhow::ensure!(self.vit_x16_ok(hd), "vit_attn_x16: head dim {hd} or this device");
        launch!(self, "vit_attn_x16", cfg((n.div_ceil(128) as u32, nh as u32), 256, 0), q, k, v, out, n as i32, nh as i32, scale * std::f32::consts::LOG2_E, half as i32);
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

    fn qsa_pool(&self, ik: u64, ring: u64, pool: u64, w: u64, step: u64, t: usize, n_rot: usize, base: f32, eps: f32, off: usize) -> anyhow::Result<()> {
        launch!(self, "qsa_pool", cfg(((t / 4 + 1) as u32, 1), 128, 0), ik, ring, pool, w, step, t as i32, n_rot as i32, base, eps, off as i32);
        Ok(())
    }

    fn qsa_select(&self, q: u64, pool: u64, score: u64, sel: u64, mask: u64, step: u64, r0: usize, rows: usize, nbs: usize, top: usize, sst: usize, mw: usize, win: usize, _par: bool) -> anyhow::Result<()> {
        let prof = crate::gpu_model::pf_prof::active();
        if prof { self.wait()?; }
        let t0 = std::time::Instant::now();
        if *QSA_SCORE_CHECK && r0 == 0 && rows >= 64 { self.qsa_score_check(q, pool, score, step, rows, nbs, top)?; }
        // Decode and verify steps (a few rows) keep qsa_score; both kernels give the same bits.
        self.qsa_score_launch(!*QSA_SCORE_OLD && rows >= 16, q, pool, score, step, r0, rows, nbs, top)?;
        if prof { self.wait()?; crate::gpu_model::pf_prof::add_score(t0.elapsed().as_secs_f64()); }
        launch!(self, "qsa_select", cfg((rows as u32, 1), 1024, 0), score, sel, mask, step, r0 as i32, nbs as i32, top as i32, sst as i32, mw as i32, win as i32);
        Ok(())
    }

    fn moe_combine_seq(&self, x: u64, ye: u64, wts: u64, inv: u64, k: usize, sh: u64, sg: u64, n: usize, t: usize) -> anyhow::Result<()> {
        launch!(self, "moe_combine_seq", Self::grid(n * t), x, ye, wts, inv, k as i32, sh, sg, n as i32, t as i32);
        Ok(())
    }

    fn norm_gate(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32) -> anyhow::Result<()> {
        self.norm_gate_q(o, w, z, n, heads, eps, 0).map(|_| ())
    }

    fn norm_gate_q(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, xq: u64) -> anyhow::Result<u64> {
        // llama numerics take one scale per 256 values, more than a head.
        let xq = if llama_numerics() || n % 32 != 0 { 0 } else { xq };
        launch!(self, "norm_gate", cfg((heads as u32, 1), 128, 0), o, w, z, n as i32, eps, xq, 0i32);
        Ok(xq)
    }

    fn norm_gate_sig(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, xq: u64) -> anyhow::Result<u64> {
        let xq = if llama_numerics() || n % 32 != 0 { 0 } else { xq };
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

    fn hc_write_norm(&self, r: u64, out: u64, inj: u64, w: u64, xn: u64, n: usize, hc: usize, nt: usize, clear: bool, eps: f32, cnt: u64, xq: u64) -> anyhow::Result<()> {
        if cnt == 0 {
            self.hc_write(r, out, inj, n, hc, nt, clear)?;
            return self.rms_norm_streams(r, w, xn, n, hc, nt, eps, xq);
        }
                launch!(self, "hc_write_norm", cfg((hc as u32, nt as u32), 512, 0), r, out, inj, w, xn, n as i32, hc as i32, clear as i32, eps, cnt, xq);
        Ok(())
    }

    // Both rms_norm and hc_write_norm can emit the GEMV input directly.
    // Quantizing streams independently requires whole 32-value blocks.
    fn hc_norm_xq(&self, n: usize) -> bool { n % 32 == 0 }

    fn hc_mix_q(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, nt: usize, xq: u64) -> anyhow::Result<()> {
        if xq == 0 || n % 32 != 0 { return self.hc_mix(xn, g, out, n, hc, nt).and_then(|_| if xq != 0 { self.quant_xq(out, n, n, nt, xq) } else { Ok(()) }); }
        launch!(self, "hc_mix_q", cfg((n.div_ceil(256) as u32, nt as u32), 32, 0), xn, g, out, n as i32, hc as i32, xq, nt as i32);
        Ok(())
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

    fn kv_words(&self, n: usize, hd: usize) -> usize { kv_mode_words(self.kv_k_mode, n, hd) }
    fn kv_words_v(&self, n: usize, hd: usize) -> usize { kv_mode_words(self.kv_v_mode, n, hd) }

    fn kv_store(&self, k: u64, v: u64, kc: u64, vc: u64, n: usize, t: usize, step: u64, hd: usize) -> anyhow::Result<()> {
        // q8/q4: each warp quantizes one 32-value block of one row.
        anyhow::ensure!((self.kv_k_mode == 0 && self.kv_v_mode == 0) || (hd % 32 == 0 && n % hd == 0), "quantized KV cache: head_dim {hd} is not a multiple of 32");
        if kv_turbo(self.kv_k_mode) || kv_turbo(self.kv_v_mode) {
            anyhow::ensure!(hd % 128 == 0, "TurboQuant KV needs head_dim divisible by 128, got {hd}");
            launch!(self, "kv_store_turbo", cfg(((n * t / 128) as u32, 1), 128, 0),
                k, v, kc, vc, n as i32, (n * t) as i32, step, hd as i32);
        } else {
            launch!(self, "kv_store", Self::grid(n * t), k, v, kc, vc, n as i32, (n * t) as i32, step, hd as i32);
        }
        Ok(())
    }

    /// `kv_store` into the layer's paged pool: each written token's cell resolves through the page table (written
    /// pages are resident by `prepare`). TurboQuant needs `kv_store_turbo`'s 128-thread block with the group's row
    /// resolved, which is not in the paged store yet, so the modes are refused here as everywhere else.
    fn kv_store_paged(&self, k: u64, v: u64, pool_k: u64, pool_v: u64, page_table: u64, n: usize, t: usize, step: u64, hd: usize, page_size: usize) -> anyhow::Result<()> {
        anyhow::ensure!((self.kv_k_mode == 0 && self.kv_v_mode == 0) || (hd % 32 == 0 && n % hd == 0), "quantized KV cache: head_dim {hd} is not a multiple of 32");
        anyhow::ensure!(self.kv_k_mode < 4 && self.kv_v_mode < 4, "paged KV store: the turbo modes are not implemented");
        launch!(self, "kv_store_paged", Self::grid(n * t), k, v, pool_k, pool_v, n as i32, (n * t) as i32, step, hd as i32, page_table, page_size as i32);
        Ok(())
    }

    /// `attn_decode_q` over the paged KV pool: the layer's pool K/V bases, the ring slot bases and the page table,
    /// each key position resolved by the PAGED instantiation of `attn_decode_t` (as `ink_attn_paged` does for
    /// Inkling 2). The two-launch shape, the splits and `attn_merge` are `attn`'s; `kvt` stays null (one sequence),
    /// and the f16 GQA kernels' cp.async staging is not in the paged instantiation, so no extra shared memory is
    /// requested for it.
    fn attn_decode_q_paged(&self, q: u64, pool_k: u64, pool_v: u64, ring_k: u64, ring_v: u64, page_table: u64,
                           qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32,
                           gq_min: i32, nt: usize, page_size: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize) -> anyhow::Result<u64> {
        anyhow::ensure!([64, 128, 256, 512].contains(&hd), "attention head_dim {hd} unsupported (64, 128, 256 or 512)");
        anyhow::ensure!(self.kv_k_mode < 4 && self.kv_v_mode < 4, "paged decode attention: turbo KV (mode >= 4) is not supported yet");
        anyhow::ensure!(!llama_numerics(), "paged KV: --llama-numerics is not supported");
        let xq = if llama_numerics() { 0 } else { xq };
        let group = nh / nkv;  // query heads per KV head, served by one block
        let g = [8, 4, 2, 1].into_iter().find(|&g| group % g == 0 && g * hd <= 2048).unwrap();
        let pz = (nh * ATT_SPLITS * (hd + 2)) as i32;  // a token's partials, as attn_merge strides them
        // gq_min i32::MAX or 0 fixes the regime, so the kernel that would exit at once is not launched.
        if gq_min != 0 {
            launch!(self, &format!("attn_decode_paged_{hd}"), cfg(((nh * nt) as u32, ATT_SPLITS_1 as u32), 256, (8 * hd * 4) as u32),
                q, pool_k, pool_v, part, step, nh as i32, nkv as i32, hd as i32, scale, gq_min, pz, nt as i32, sel, sst as i32, sink, win as i32, 0u64,
                ring_k, ring_v, page_table, page_size as i32);
        }
        if gq_min != i32::MAX {
            launch!(self, &format!("attn_decode_gqa_paged_{hd}"), cfg(((nh / g * nt) as u32, ATT_SPLITS as u32), 256, (8 * hd * 4) as u32),
                q, pool_k, pool_v, part, step, nh as i32, nkv as i32, hd as i32, scale, gq_min, pz, nt as i32, sel, sst as i32, sink, win as i32, 0u64,
                ring_k, ring_v, page_table, page_size as i32);
        }
        launch!(self, "attn_merge", LaunchConfig { grid_dim: (nh as u32, 1, nt as u32), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
            part, qg, out, hd as i32, ATT_SPLITS as i32, step, ATT_SPLITS_1 as i32, gq_min, xq, sink);
        Ok(xq)
    }

    /// `attn_prefill_m` over the paged KV pool: each key's row resolved through the page table by the PAGED
    /// instantiation of `attn_prefill_t`. The shared-memory math and the QSA mask, sink and window are
    /// `attn_prefill_m`'s; llama numerics are not paged (the host gate rejects them).
    fn attn_prefill_m_paged(&self, q: u64, pool_k: u64, pool_v: u64, ring_k: u64, ring_v: u64, page_table: u64,
                            qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32,
                            page_size: usize, qm: u64, mw: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        if !matches!(hd, 64 | 128 | 256) { bail!("attention prefill: head_dim {hd} unsupported (64, 128 or 256)"); }
        anyhow::ensure!(self.kv_k_mode < 4 && self.kv_v_mode < 4, "paged prefill attention: turbo KV (mode >= 4) is not supported yet");
        anyhow::ensure!(!llama_numerics(), "paged prefill attention: --llama-numerics is not supported");
        let (bq, _bk, threads, smem) = attn_prefill_geom(hd, self.pascal, self.turing, false);
        let stat = self.f(&format!("attn_prefill_paged_{hd}")).shared_size_bytes().unwrap_or(0).max(0) as usize;
        anyhow::ensure!(stat + smem <= self.max_smem as usize,
                        "attn_prefill_paged_{hd}: {stat} B static + {smem} B dynamic shared memory, {} B allowed on this device", self.max_smem);
        let ts = (qm != 0 && std::env::var("STRATA_QSA_TILE_SKIP").map_or(true, |v| v != "0")) as i32;
        launch!(self, &format!("attn_prefill_paged_{hd}"), cfg((t.div_ceil(bq) as u32, nh as u32), threads, smem as u32),
            q, pool_k, pool_v, qg, out, step, t as i32, nh as i32, nkv as i32, scale, qm, mw as i32, sink, win as i32,
            ts, ring_k, ring_v, page_table, page_size as i32);
        Ok(())
    }

    /// Paged clip + store for Inkling 2: `ink_clip`'s clip with the K/V cell resolved through the page table. The
    /// turbo modes are not in the paged store (both K and V modes are checked: `kv_mode()` is the symmetric view).
    fn ink_clip_paged(&self, x: u64, scale: u64, w: usize, rows: usize, nt: usize, thr: f32, eps: f32, mul: f32,
                      dst: u64, page_table: u64, pos0: usize, log_alpha: f32, log_floor: f32, which: u32, page_size: usize) -> anyhow::Result<()> {
        anyhow::ensure!(w <= 128, "ink_clip_paged: w={w} > 128");
        anyhow::ensure!(self.kv_k_mode < 4 && self.kv_v_mode < 4, "ink_clip_paged: turbo KV (mode >= 4) is not supported yet");
        anyhow::ensure!(!(self.kv_k_mode > 0 || self.kv_v_mode > 0) || dst == 0 || w % 32 == 0, "ink_clip_paged: quantized KV requires w % 32 == 0 (got {w})");
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        launch!(self, "ink_clip_paged", cfg((rows as u32, nt as u32), 128, 0),
            x, scale, w as i32, thr, eps, mul, dst, page_table, pos0 as i32, log_alpha, fl, which as i32, 0u64, page_size as i32);
        Ok(())
    }

    /// Paged decode attention for Inkling 2: `ink_attn`'s two-launch shape with the K/V rows resolved through the
    /// page table. `k_row`/`v_row` are the mode's bytes per row (the kernel steps between physical rows by them).
    fn ink_attn_paged(&self, q: u64, r: u64, sink: u64, gate: u64, pool_k: u64, pool_v: u64, ring_k: u64, ring_v: u64,
                      page_table: u64, bias: u64, sc: u64, out: u64, rows: usize, pos: usize, nh: usize, nkv: usize,
                      hd: usize, nr: usize, ext: usize, page_size: usize, k_row: usize, v_row: usize) -> anyhow::Result<()> {
        anyhow::ensure!(self.kv_k_mode < 4 && self.kv_v_mode < 4, "ink_attn_paged: the turbo KV modes are not implemented");
        let chunks = rows.div_ceil(64) as u32;
        launch!(self, "ink_attn_paged", cfg((nh as u32, chunks), 128, 0),
            q, r, sink, pool_k, pool_v, ring_k, ring_v, page_table, bias, sc,
            rows as i32, pos as i32, nkv as i32, hd as i32, nr as i32, ext as i32,
            page_size as i32, k_row as i32, v_row as i32);
        launch!(self, "ink_attn_merge", cfg((nh as u32, 1), 128, 0), sc, gate, out, chunks as i32, hd as i32);
        Ok(())
    }

    /// Paged causal prefill attention for Inkling 2: `ink_attn_prefill`'s online softmax, rel-pos bias and
    /// gate-sigmoid output over the paged pool. No sliding window (the host keeps the SWA layers contiguous), so
    /// there is no `kc_new`/`vc_new` staging; the turbo modes are not in the paged kernel.
    fn ink_attn_prefill_paged(&self, q: u64, r: u64, sink: u64, gate: u64, pool_k: u64, pool_v: u64, ring_k: u64,
                              ring_v: u64, page_table: u64, bias: u64, out: u64, pos: usize, nt: usize, nh: usize,
                              nkv: usize, hd: usize, nr: usize, ext: usize, page_size: usize) -> anyhow::Result<()> {
        anyhow::ensure!(matches!(hd, 32 | 64 | 128), "ink_attn_prefill_paged: unsupported hd={hd}");
        anyhow::ensure!(self.kv_k_mode < 4 && self.kv_v_mode < 4, "ink_attn_prefill_paged: the turbo KV modes are not implemented");
        let kn = match hd { 32 => "ink_attn_prefill_paged_32", 64 => "ink_attn_prefill_paged_64", _ => "ink_attn_prefill_paged_128" };
        launch!(self, kn, cfg((nt.div_ceil(4) as u32, nh as u32), 128, 0),
            q, r, sink, gate, pool_k, pool_v, ring_k, ring_v, page_table, bias, out,
            pos as i32, nt as i32, nh as i32, nkv as i32, nr as i32, ext as i32, page_size as i32);
        Ok(())
    }

    /// One launch serves all tokens, their blocks side by side, so they read the same K/V rows from L2. Below ATT_GQA_MIN positions one block serves one head
    /// (ATT_SPLITS_1 splits), from it on one block serves all query heads of a KV head (ATT_SPLITS splits). Both
    /// kernels are launched (only one when gq_min is 0 or i32::MAX); the step decides which one works.
    fn attn_decode_gq(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        self.attn(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, 0, 0, 0, sink, win, 0, ATT_SPLITS_1)
    }

    fn attn_decode_q(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize) -> anyhow::Result<u64> {
        let xq = if llama_numerics() { 0 } else { xq };
        self.attn(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, xq, sel, sst, sink, win, 0, ATT_SPLITS_1)?;
        Ok(xq)
    }

    fn router_topk(&self, p: u64, n: usize, k: usize, extra_scale: f32, ids: u64, wts: u64, t: usize, sigmoid: bool) -> anyhow::Result<()> {
        anyhow::ensure!(n <= 512 && k <= 32, "router_topk: {n} experts, top {k}");
        launch!(self, "router_topk", cfg((t as u32, 1), 32, 0), p, n as i32, k as i32, extra_scale, ids, wts, sigmoid as i32);
        Ok(())
    }

    fn minicpm5_router_topk(&self, p: u64, bias: u64, n: usize, k: usize, extra_scale: f32, ids: u64, wts: u64, t: usize) -> anyhow::Result<()> {
        anyhow::ensure!(n <= 512 && k <= 32 && bias != 0, "MiniCPM5 router: {n} experts, top {k}, bias {bias}");
        launch!(self, "minicpm5_router_topk", cfg((t as u32, 1), 32, 0), p, bias, n as i32, k as i32, extra_scale, ids, wts);
        Ok(())
    }

    fn minicpm5_moe_route(&self, p: u64, bias: u64, n: usize, k: usize, extra_scale: f32, table: u64, ids: u64, wts: u64, slots: u64, wh: u64, h: u64, mb: u64, nh: usize, h_off: usize, step: u64, t: usize, pid: u64, hid: u64, hmin: i32) -> anyhow::Result<()> {
        anyhow::ensure!(n <= 512 && k <= 32 && bias != 0, "MiniCPM5 route: {n} experts, top {k}, bias {bias}");
        launch!(self, "minicpm5_moe_route", cfg((1, 1), 256, 0), p, n as i32, k as i32, extra_scale, table, ids, wts, slots, wh, h, mb, nh as i32, h_off as i32, step, t as i32, pid, 1i32, hid, hmin, bias);
        Ok(())
    }

    fn has_rope_pairs(&self) -> bool { true }

    fn rms_norm_rope_pairs(&self, x: u64, w: u64, n: usize, rows: usize, per: usize, eps: f32, pos: usize, base: f32) -> anyhow::Result<()> {
        anyhow::ensure!(n <= 512 && n % 2 == 0, "rms_norm_rope_pairs: head of {n}");
        let fr = if base > 0.0 { self.rope_fr(base, n)? } else { 0 };
        launch!(self, "rms_norm_rope_pairs", cfg((rows as u32, 1), 256, 0), x, w, n as i32, eps, per as i32, pos as i32, fr);
        Ok(())
    }

    fn sigmoid_mul(&self, x: u64, gate: u64, n: usize) -> anyhow::Result<()> {
        launch!(self, "minicpm5_sigmoid_mul", cfg((n.div_ceil(256) as u32, 1), 256, 0), x, gate, n as i32);
        Ok(())
    }

    fn moe_route(&self, p: u64, n: usize, k: usize, extra_scale: f32, table: u64, ids: u64, wts: u64, slots: u64, wh: u64, h: u64, mb: u64, nh: usize, h_off: usize, step: u64, t: usize, pid: u64, sigmoid: bool, hid: u64, hmin: i32) -> anyhow::Result<()> {
        anyhow::ensure!(n <= 512 && k <= 32, "moe_route: {n} experts, top {k}");
        launch!(self, "moe_route", cfg((1, 1), 256, 0), p, n as i32, k as i32, extra_scale, table, ids, wts, slots, wh, h, mb, nh as i32, h_off as i32, step, t as i32, pid, sigmoid as i32, hid, hmin);
        Ok(())
    }

    fn moe_indirect_supported(&self) -> bool { true }
    fn moe_mailbox_optional(&self) -> bool { true }
    fn moe_stream_partial_cache_supported(&self) -> bool { true }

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

    fn has_lora_rows(&self) -> bool { true }
    fn lora_rows(&self, a: u64, b: u64, rank: usize, n: usize, ne: usize, nexp: usize, x: u64, xq: u64, rows: usize,
                 ids: u64, gate: u64, wts: u64, mult: f32, tmp: u64, group: usize, y: u64) -> anyhow::Result<()> {
        if rows == 0 { return Ok(()); }
        launch!(self, "lora_a", cfg((rows as u32, rank as u32), 128, 0), a, rank as i32, n as i32, nexp as i32, x, xq, rows as i32, ids, gate, tmp);
        launch!(self, "lora_b", cfg(((rows / group) as u32, ne.div_ceil(256) as u32), 256, 0), b, rank as i32, ne as i32, nexp as i32, ids, gate, wts, mult, tmp, group as i32, y);
        Ok(())
    }

    // gemvq runs more than 4 rows 4 at a time; each row's sums are the same either way.
    fn verify_rows(&self) -> usize { crate::cpu_worker::TMAX }
    fn host_share(&self) -> bool { true }

    fn host_is_pinned(&self, data: &[u8]) -> bool {
        let start = data.as_ptr() as usize;
        let own = |&(p, n, _): &(usize, usize, host_share::Pin)| start >= p && start + data.len() <= p + n;
        let shared = |&(p, n): &(usize, usize)| start >= p && start + data.len() <= p + n;
        self.pinned.lock().unwrap().iter().any(own) || SHARED_HOST.lock().unwrap().iter().any(shared)
            || PINNED_FILE.lock().unwrap().iter().any(|&(s, e)| start >= s && start + data.len() <= e)
    }

    fn pin_weights(&self, rows: &[&[u8]]) -> anyhow::Result<Option<Box<dyn crate::backend::PinnedWeights>>> {
        let n = rows.iter().map(|r| r.len()).sum();
        let mut buf = unsafe { self.ctx.alloc_pinned_with_flags::<u8>(n, sys::CU_MEMHOSTALLOC_PORTABLE)? };
        let dst = buf.as_mut_slice()?;
        let mut off = 0;
        for r in rows {
            dst[off..off + r.len()].copy_from_slice(r);
            off += r.len();
        }
        let p = dst.as_ptr() as usize;
        SHARED_HOST.lock().unwrap().push((p, n));
        Ok(Some(Box::new(CudaWeights(buf, p))))
    }

    fn alloc_shared_host(&self, n: usize) -> anyhow::Result<Option<Box<dyn crate::backend::SharedHost>>> {
        let Ok(mut s) = (unsafe { self.ctx.alloc_pinned_with_flags::<f32>(n, sys::CU_MEMHOSTALLOC_PORTABLE) }) else { return Ok(None) };
        let p = s.as_mut_ptr()? as usize;
        SHARED_HOST.lock().unwrap().push((p, 4 * n));
        Ok(Some(Box::new(CudaSharedHost(s, p))))
    }

    fn host_register(&self, p: usize, len: usize) -> anyhow::Result<Option<u64>> {
        host_share::register_host_memory(self, p, len)
    }

    fn moe_prefetch_supported(&self) -> bool { true }

    fn moe_prefetch(&self, ids: u64, k: usize, table: u64, base: u64, stride: usize, bytes: usize) -> anyhow::Result<()> {
        let lines = (bytes >> 7) as u32;
        launch!(self, "moe_prefetch", cfg((lines.div_ceil(256).max(1), k as u32), 256, 0), ids, k as i32, table, base, stride as i32, bytes as i32);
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

    /// Muse Glimmer's Q/K norm and rotation against `ops`, on every visible CUDA device (e.g. sm_75 and sm_86).
    #[test]
    fn rms_norm_rope_pairs_matches_cpu() {
        let count = super::device_uuids().len();
        if count == 0 { eprintln!("skipping: no CUDA device"); return; }
        let (n, per, nt, pos) = (128usize, 32usize, 5usize, 1_000_003usize);
        let x: Vec<f32> = (0..n * per * nt).map(|i| ((i * 7919 % 2003) as f32 - 1001.0) / 300.0).collect();
        let w: Vec<f32> = (0..n).map(|i| 0.5 + i as f32 / 100.0).collect();
        for dev in 0..count {
            let gpu = Gpu::new(dev).unwrap_or_else(|e| panic!("open CUDA GPU {dev}: {e:#}"));
            let g: &dyn Backend = &gpu;
            assert!(g.has_rope_pairs());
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
                assert!(worst < 1e-5, "GPU {dev} base {base}: max |diff| {worst}");
            }
        }
    }

    /// `pin_host`'s GeForce fallback: the pages of a read-only file mapping become private anonymous pages at the
    /// same addresses with the same bytes, and writable (no device needed).
    #[cfg(target_os = "linux")]
    #[test]
    fn remap_anon_keeps_bytes_and_addresses() {
        const PAGE: usize = 4096;
        let path = std::env::temp_dir().join(format!("strata_remap_{}", std::process::id()));
        let data: Vec<u8> = (0..4 * PAGE).map(|i| (i * 7 % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let f = std::fs::File::open(&path).unwrap();
        let map = unsafe { memmap2::Mmap::map(&f) }.unwrap();
        let base = map.as_ptr() as usize;
        // The two middle pages, as `pin_host` would take them from a tensor spanning the file.
        assert!(super::remap_anon(base + PAGE, 2 * PAGE));
        assert_eq!(map.as_ptr() as usize, base);
        assert_eq!(&map[..], &data[..]);
        unsafe { *((base + PAGE) as *mut u8) ^= 0xff };
        assert_eq!(map[PAGE], data[PAGE] ^ 0xff);
        assert_eq!(std::fs::read(&path).unwrap(), data, "the file itself is untouched");
        drop(map);
        std::fs::remove_file(&path).unwrap();
    }

    /// The registration may run after load, while other threads read the experts: a reader of the remapped pages
    /// sees the file's bytes before, during and after the swap, never the fresh pages before they are filled.
    #[cfg(target_os = "linux")]
    #[test]
    fn remap_anon_shows_the_same_bytes_while_it_runs() {
        const PAGE: usize = 4096;
        let len = 64 << 20;
        let path = std::env::temp_dir().join(format!("strata_remap_live_{}", std::process::id()));
        std::fs::write(&path, vec![0xa5u8; len + 2 * PAGE]).unwrap();
        let f = std::fs::File::open(&path).unwrap();
        let map = unsafe { memmap2::Mmap::map(&f) }.unwrap();
        let base = map.as_ptr() as usize;
        let done = AtomicBool::new(false);
        let (remapped, bad) = std::thread::scope(|s| {
            let reader = s.spawn(|| {
                let mut bad = 0usize;
                while !done.load(std::sync::atomic::Ordering::Acquire) {
                    for off in (PAGE..PAGE + len).step_by(PAGE) {
                        if unsafe { std::ptr::read_volatile((base + off) as *const u8) } != 0xa5 { bad += 1; }
                    }
                }
                bad
            });
            std::thread::sleep(std::time::Duration::from_millis(20));
            let remapped = super::remap_anon(base + PAGE, len);
            std::thread::sleep(std::time::Duration::from_millis(20));
            // Stop the reader before any assert: a failed remap must fail the test, not leave the reader spinning.
            done.store(true, std::sync::atomic::Ordering::Release);
            (remapped, reader.join().unwrap())
        });
        assert!(remapped, "remap_anon failed");
        assert_eq!(bad, 0, "a reader saw other bytes while the pages were swapped");
        assert!(map.iter().all(|&b| b == 0xa5));
        drop(map);
        std::fs::remove_file(&path).unwrap();
    }

    /// The gather gate names exactly the kernel's query groups at head_dim 256; anything else keeps the tile sweep.
    #[test]
    fn gather_gate_follows_the_kernel_switch() {
        for g in [1, 2, 4, 8, 12, 16] { assert!(super::attn_prefill_gather_fits(4 * g, 4, 256), "G {g}"); }
        for g in [3, 6, 32] { assert!(!super::attn_prefill_gather_fits(4 * g, 4, 256), "G {g}"); }
        assert!(!super::attn_prefill_gather_fits(16, 2, 128));
        assert!(!super::attn_prefill_gather_fits(10, 4, 256));
        assert!(!super::attn_prefill_gather_fits(16, 0, 256));
    }

    /// Gather takes every stored cache format, turbo modes included; the kernel rotates and inverse-transforms them.
    #[test]
    fn gather_gate_accepts_every_stored_kv_mode() {
        for k in 0..=7u32 {
            for v in 0..=7u32 {
                assert!(super::attn_prefill_gather_reads_kv(k, v), "{k}/{v}");
            }
        }
        assert!(!super::attn_prefill_gather_reads_kv(8, 0));
        assert!(!super::attn_prefill_gather_reads_kv(0, 8));
    }

    /// `STRATA_CUDA_QSA_GATHER` parsing: unset and `0` stay silently disabled, a positive number is the exact
    /// threshold, `auto` takes the factor, and anything invalid fails closed with one diagnostic.
    #[test]
    fn wait_policy_parses_env_and_preserves_spin_default() {
        assert_eq!(WaitPolicy::parse(None), WaitPolicy::Spin);
        assert_eq!(WaitPolicy::parse(Some("")), WaitPolicy::Spin);
        assert_eq!(WaitPolicy::parse(Some("spin")), WaitPolicy::Spin);
        assert_eq!(WaitPolicy::parse(Some("SPIN")), WaitPolicy::Spin);
        assert_eq!(WaitPolicy::parse(Some("unknown")), WaitPolicy::Spin);
        assert_eq!(WaitPolicy::parse(Some("blocking")), WaitPolicy::Blocking);
        assert_eq!(WaitPolicy::parse(Some(" Blocking ")), WaitPolicy::Blocking);
        assert_eq!(WaitPolicy::parse(Some("adaptive")), WaitPolicy::Adaptive);
        assert_eq!(WaitPolicy::parse(Some("ADAPTIVE")), WaitPolicy::Adaptive);

        assert_eq!(WaitPolicy::Spin.event_flags(), None);
        assert_eq!(WaitPolicy::Blocking.event_flags(), Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC));
        assert_eq!(WaitPolicy::Adaptive.event_flags(), Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC));
    }

    #[test]
    fn upload_ring_guards_in_flight_range_on_wait_and_post_submit_errors() {
        // 1. Wait error keeps the busy range registered until synchronization actually succeeds.
        let mut ring = RingState::new();
        assert_eq!(ring.step(64, 40, |_| Ok::<(), &str>(()), |_| Ok(()), || Ok(1usize), || Ok(())), Ok(()));
        let mut submitted = 0usize;
        assert_eq!(
            ring.step(64, 40, |_| Err("wait err"), |_| { submitted += 1; Ok(()) }, || Ok(2), || Ok(())),
            Err(Some("wait err"))
        );
        assert_eq!(submitted, 0, "failed event wait must not submit over an active range");
        assert_eq!(ring.busy.len(), 1, "active range must remain tracked after failed wait");
        let mut waited = vec![];
        assert_eq!(
            ring.step(64, 40, |&id| { waited.push(id); Ok::<(), &str>(()) }, |_| { submitted += 1; Ok(()) }, || Ok(2), || Ok(())),
            Ok(())
        );
        assert_eq!(waited, vec![1]);
        assert_eq!(submitted, 1);

        // 2. Post-submission `record_event` failure synchronizes the stream before returning,
        // allowing safe reuse on retry once completion is established.
        let mut ring = RingState::new();
        let in_flight = std::cell::Cell::new(false);
        let mut synced = 0usize;
        let r = ring.step(
            64, 32,
            |_| Ok::<(), &str>(()),
            |_| { assert!(!in_flight.get(), "reused ring while DMA in flight"); in_flight.set(true); Ok(()) },
            || Err("event err"),
            || { synced += 1; in_flight.set(false); Ok(()) },
        );
        assert_eq!(r, Err(Some("event err")));
        assert_eq!(synced, 1);
        assert!(!in_flight.get() && !ring.poisoned);
        assert_eq!(ring.check_sync::<&str>(Ok(()), Ok(()), Ok(())), Ok(()));
        assert_eq!(
            ring.step(64, 32, |_| Ok::<(), &str>(()), |_| { assert!(!in_flight.get()); Ok(()) }, || Ok(1usize), || Ok(())),
            Ok(())
        );

        // 3. Post-submission `record_event` failure whose completion sync also fails poisons
        // the ring fail-closed so no later call can overwrite the uncertain range and
        // `sync_freed` (`check_sync`) propagates the poisoning even if later stream syncs succeed.
        let mut ring = RingState::new();
        let mut submits = 0usize;
        let r = ring.step(
            64, 32,
            |_| Ok::<(), &str>(()),
            |_| { submits += 1; Ok(()) },
            || Err("event err"),
            || Err("sync err"),
        );
        assert_eq!(r, Err(Some("event err")));
        assert!(ring.poisoned && submits == 1);
        assert_eq!(ring.check_sync::<&str>(Ok(()), Ok(()), Ok(())), Err(None));
        assert_eq!(ring.check_sync::<&str>(Err("side"), Ok(()), Ok(())), Err(Some("side")));
        assert_eq!(ring.check_sync::<&str>(Ok(()), Err("copy"), Ok(())), Err(Some("copy")));
        assert_eq!(ring.check_sync::<&str>(Ok(()), Ok(()), Err("main")), Err(Some("main")));
        let r2 = ring.step(
            64, 32,
            |_| Ok::<(), &str>(()),
            |_| { submits += 1; Ok(()) },
            || Ok(1usize),
            || Ok(()),
        );
        assert_eq!(r2, Err(None));
        assert_eq!(submits, 1, "poisoned ring must reject all subsequent uploads");
    }

    #[test]
    fn upload_ring_teardown_drains_or_retains_backing_safely() {
        use std::sync::{Arc, atomic::{AtomicBool, Ordering::SeqCst}};

        struct TrackedPin(Arc<AtomicBool>);
        impl Drop for TrackedPin {
            fn drop(&mut self) { self.0.store(true, SeqCst); }
        }

        // 1. Idle ring releases its backing cleanly without invoking waits or stream syncs.
        let dropped = Arc::new(AtomicBool::new(false));
        {
            let mut ring = UploadRing::<TrackedPin, usize>::new(TrackedPin(dropped.clone()));
            let mut syncs = 0usize;
            assert!(ring.teardown(|_| -> Result<(), &str> { panic!("no busy events") }, || -> Result<(), &str> { syncs += 1; Ok(()) }));
            assert!(dropped.load(SeqCst));
            assert_eq!(syncs, 0);
        }

        // 2. Idle ring dropped directly (e.g., partial Gpu::new failure) also frees its backing.
        let dropped = Arc::new(AtomicBool::new(false));
        drop(UploadRing::<TrackedPin, usize>::new(TrackedPin(dropped.clone())));
        assert!(dropped.load(SeqCst));

        // 3. Active unpoisoned transfers: teardown waits for every tracked event before freeing.
        let dropped = Arc::new(AtomicBool::new(false));
        let mut ring = UploadRing::new(TrackedPin(dropped.clone()));
        {
            let (_, st) = ring.backing_mut().unwrap();
            assert_eq!(st.step(64, 16, |_| Ok::<(), &str>(()), |_| Ok(()), || Ok(11usize), || Ok(())), Ok(()));
            assert_eq!(st.step(64, 16, |_| Ok::<(), &str>(()), |_| Ok(()), || Ok(22usize), || Ok(())), Ok(()));
        }
        let mut waited = vec![];
        let mut syncs = 0usize;
        assert!(ring.teardown(
            |&ev| {
                assert!(!dropped.load(SeqCst), "backing freed before event {ev} completed");
                waited.push(ev);
                Ok::<(), &str>(())
            },
            || -> Result<(), &str> { syncs += 1; Ok(()) },
        ));
        assert_eq!(waited, vec![11, 22]);
        assert_eq!(syncs, 0);
        assert!(dropped.load(SeqCst));

        // 4. Active transfer whose event wait fails falls back to full-device sync_all:
        //    (a) if sync_all succeeds, backing is released after confirmation.
        let dropped = Arc::new(AtomicBool::new(false));
        let mut ring = UploadRing::new(TrackedPin(dropped.clone()));
        ring.backing_mut().unwrap().1.step(64, 16, |_| Ok::<(), &str>(()), |_| Ok(()), || Ok(1usize), || Ok(())).unwrap();
        let mut syncs = 0usize;
        assert!(ring.teardown(
            |_| Err("event wait err"),
            || -> Result<(), &str> {
                assert!(!dropped.load(SeqCst), "backing freed before sync_all completed");
                syncs += 1;
                Ok(())
            },
        ));
        assert_eq!(syncs, 1);
        assert!(dropped.load(SeqCst));

        //    (b) if sync_all also fails, backing is retained even after UploadRing drops.
        let dropped = Arc::new(AtomicBool::new(false));
        {
            let mut ring = UploadRing::new(TrackedPin(dropped.clone()));
            ring.backing_mut().unwrap().1.step(64, 16, |_| Ok::<(), &str>(()), |_| Ok(()), || Ok(1usize), || Ok(())).unwrap();
            assert!(!ring.teardown(|_| Err("event wait err"), || Err("sync_all err")));
            assert!(ring.state().is_poisoned());
            assert!(!dropped.load(SeqCst), "backing must be retained when completion is unconfirmed");
        }
        assert!(!dropped.load(SeqCst), "Drop must not free retained backing after failed teardown");

        // 5. Poisoned ring (failed record_event + failed sync_stream) followed by backend unload:
        //    (a) teardown sync_all fails -> backing is retained across unload.
        let dropped = Arc::new(AtomicBool::new(false));
        {
            let mut ring = UploadRing::<TrackedPin, usize>::new(TrackedPin(dropped.clone()));
            let r = ring.backing_mut().unwrap().1.step(
                64, 32, |_| Ok::<(), &str>(()), |_| Ok(()), || Err("record_event err"), || Err("sync_stream err"),
            );
            assert_eq!(r, Err(Some("record_event err")));
            assert!(ring.state().is_poisoned());
            let mut syncs = 0usize;
            assert!(!ring.teardown(
                |_| -> Result<(), &str> { panic!("poisoned ring must drain via sync_all") },
                || { syncs += 1; Err("teardown sync_all err") },
            ));
            assert_eq!(syncs, 1);
            assert!(!dropped.load(SeqCst));
        }
        assert!(!dropped.load(SeqCst), "poisoned ring with failed unload sync must retain backing");

        //    (b) healthy driver later confirms drain via sync_all on teardown -> backing is released.
        let dropped = Arc::new(AtomicBool::new(false));
        {
            let mut ring = UploadRing::<TrackedPin, usize>::new(TrackedPin(dropped.clone()));
            let r = ring.backing_mut().unwrap().1.step(
                64, 32, |_| Ok::<(), &str>(()), |_| Ok(()), || Err("record_event err"), || Err("sync_stream err"),
            );
            assert_eq!(r, Err(Some("record_event err")));
            assert!(ring.state().is_poisoned());
            // During runtime, sync_freed still reports the ring poisoned to trigger caller quarantine.
            assert_eq!(ring.state().check_sync::<&str>(Ok(()), Ok(()), Ok(())), Err(None));
            // On unload, a confirmed full-device sync_all establishes completion and releases the backing.
            let mut syncs = 0usize;
            assert!(ring.teardown(
                |_| -> Result<(), &str> { panic!("poisoned ring must drain via sync_all") },
                || -> Result<(), &str> {
                    assert!(!dropped.load(SeqCst), "backing freed before confirmed drain");
                    syncs += 1;
                    Ok(())
                },
            ));
            assert_eq!(syncs, 1);
            assert!(dropped.load(SeqCst));
        }

        // 6. Fail-safe Drop without teardown() retains backing whenever busy or poisoned.
        for poison in [false, true] {
            let dropped = Arc::new(AtomicBool::new(false));
            {
                let mut ring = UploadRing::<TrackedPin, usize>::new(TrackedPin(dropped.clone()));
                if poison {
                    let _ = ring.backing_mut().unwrap().1.step(
                        64, 32, |_| Ok::<(), &str>(()), |_| Ok(()), || Err("event"), || Err("sync"),
                    );
                } else {
                    ring.backing_mut().unwrap().1.step(
                        64, 32, |_| Ok::<(), &str>(()), |_| Ok(()), || Ok(1usize), || Ok(()),
                    ).unwrap();
                }
            }
            assert!(!dropped.load(SeqCst), "poison={poison}: direct Drop without confirmed drain must retain backing");
        }
    }

    #[test]
    #[ignore = "requires CUDA GPU 0"]
    fn cuda_upload_ring_teardown_and_sync_freed_smoke() {
        let len = 1usize << 20; // 1 MiB > RING_MIN (256 KiB), exercises the pinned upload ring
        let payload: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(31) ^ (i >> 8)) as u8).collect();
        // Cycle 1: submit ring uploads on main and side streams, verify exact bytes, leave an
        // async ring transfer queued in `busy`, and drop `Gpu` to exercise `UploadRing::teardown`.
        {
            let gpu = Gpu::new(0).expect("open CUDA GPU 0");
            let g: &dyn Backend = &gpu;
            let dst = g.alloc(len).expect("alloc 1 MiB");
            g.htod(&payload, &dst, 0).expect("ring htod");
            g.sync().expect("sync main");
            let mut got = vec![0u8; len];
            g.dtoh(&dst, 0, &mut got).expect("dtoh main");
            assert_eq!(got, payload);
            g.htod_side(&payload, &dst, 0).expect("ring htod_side");
            g.sync_freed().expect("sync_freed after side upload");
            // Queue one more large upload without waiting so `Gpu::drop` drains a non-empty `busy`.
            g.htod(&payload, &dst, 0).expect("queued ring htod before drop");
            drop(dst);
            drop(gpu);
        }
        // Cycle 2: reopen GPU 0 in the same process and confirm clean ring allocation and transfer.
        {
            let gpu = Gpu::new(0).expect("reopen CUDA GPU 0");
            let g: &dyn Backend = &gpu;
            let dst = g.alloc(len).expect("alloc 1 MiB cycle 2");
            g.htod(&payload, &dst, 0).expect("ring htod cycle 2");
            g.sync_freed().expect("sync_freed cycle 2");
            let mut got = vec![0u8; len];
            g.dtoh(&dst, 0, &mut got).expect("dtoh cycle 2");
            assert_eq!(got, payload);
        }
    }

    #[test]
    fn wait_policy_gpu_sync_and_dtoh_smoke() {
        let gpu = match Gpu::new(0) {
            Ok(gpu) => gpu,
            Err(e) => { eprintln!("skipping CUDA wait policy test: {e:#}"); return; }
        };
        let g: &dyn Backend = &gpu;
        let src = g.alloc(16).unwrap();
        g.put(&[1.0f32, 2.0, 3.0, 4.0], &src, 0).unwrap();
        g.sync().unwrap();
        let got = g.get::<f32>(&src, 0, 4).unwrap();
        assert_eq!(got, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn qsa_gather_policy_parsing() {
        assert_eq!(super::parse_qsa_gather_policy(None, None).0, QsaGatherPolicy::Disabled);
        let (_, d) = super::parse_qsa_gather_policy(None, None); assert!(d.is_none());
        let (p, d) = super::parse_qsa_gather_policy(Some("0"), None);
        assert_eq!(p, QsaGatherPolicy::Disabled); assert!(d.is_none());
        let (p, d) = super::parse_qsa_gather_policy(Some("65536"), None);
        assert_eq!(p, QsaGatherPolicy::Threshold(65536)); assert!(d.is_none());
        let (p, _) = super::parse_qsa_gather_policy(Some(" 4096 "), None);
        assert_eq!(p, QsaGatherPolicy::Threshold(4096));
        let (p, d) = super::parse_qsa_gather_policy(Some("auto"), None);
        assert_eq!(p, QsaGatherPolicy::Auto { factor: 50 }); assert!(d.is_none());
        let (p, _) = super::parse_qsa_gather_policy(Some("auto"), Some("64"));
        assert_eq!(p, QsaGatherPolicy::Auto { factor: 64 });
        // A numeric threshold keeps precedence over the factor setting.
        let (p, d) = super::parse_qsa_gather_policy(Some("65536"), Some("garbage"));
        assert_eq!(p, QsaGatherPolicy::Threshold(65536)); assert!(d.is_none());
        for bad in ["", "-1", "no", "1.5", "99999999999999999999999999"] {
            let (p, d) = super::parse_qsa_gather_policy(Some(bad), None);
            assert_eq!(p, QsaGatherPolicy::Disabled, "{bad:?}");
            assert!(d.is_some(), "{bad:?} gets a diagnostic");
        }
        for bad in ["0", "-3", "abc", "99999999999999999999999999"] {
            let (p, d) = super::parse_qsa_gather_policy(Some("auto"), Some(bad));
            assert_eq!(p, QsaGatherPolicy::Disabled, "factor {bad:?}");
            assert!(d.is_some(), "factor {bad:?} gets a diagnostic");
        }
    }

    /// Resolution: the numeric threshold is exact, `auto` multiplies the model's real top-k with checked arithmetic,
    /// and an unsupported cache shape or a missing top-k keeps gather off.
    #[test]
    fn qsa_gather_resolution() {
        assert_eq!(super::resolve_qsa_gather(QsaGatherPolicy::Threshold(65536), 2048, true), Some(65536));
        assert_eq!(super::resolve_qsa_gather(QsaGatherPolicy::Threshold(65536), 2048, false), None);
        assert_eq!(super::resolve_qsa_gather(QsaGatherPolicy::Disabled, 2048, true), None);
        assert_eq!(super::resolve_qsa_gather(QsaGatherPolicy::Auto { factor: 50 }, 2048, true), Some(102_400));
        assert_eq!(super::resolve_qsa_gather(QsaGatherPolicy::Auto { factor: 1 }, 1, true), Some(1));
        assert_eq!(super::resolve_qsa_gather(QsaGatherPolicy::Auto { factor: 50 }, 0, true), None);
        assert_eq!(super::resolve_qsa_gather(QsaGatherPolicy::Auto { factor: 50 }, usize::MAX, true), None);
        assert_eq!(super::resolve_qsa_gather(QsaGatherPolicy::Auto { factor: usize::MAX }, 2, true), None);
    }


    #[test]
    fn cuda_qsa_gather_matches_masked_attention_at_sparse_and_causal_boundaries() {
        let gpu = match Gpu::new(0) {
            Ok(gpu) => gpu,
            Err(e) => { eprintln!("skipping CUDA gather test: {e:#}"); return; }
        };
        let g: &dyn Backend = &gpu;
        let (hd, nh, nkv, t) = (256usize, 32usize, 4usize, 64usize);
        let scale = 1.0 / (hd as f32).sqrt();
        // Include the CUDA 64K opt-in boundary: the 65536-position threshold makes this chunk eligible while the
        // rows still exercise causal gathering from the preceding context.
        for step0 in [127usize, 4095, 65_535] {
            let mut seed = 0x5eed_u32;
            let mut random = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) as f32 / 16777216.0 - 0.5 };
            let q: Vec<f32> = (0..t * nh * hd).map(|_| random()).collect();
            let qg: Vec<f32> = (0..t * nh * 2 * hd).map(|_| 2.0 * random()).collect();
            let rows = (step0 + t) * nkv;
            let q8 = kv_q8();
            let row_w = if q8 { hd * 17 / 32 } else { hd };
            let mut kc = vec![0u16; rows * row_w];
            let mut vc = vec![0u16; rows * row_w];
            for dst in [&mut kc, &mut vc] {
                for r in 0..rows {
                    if q8 {
                        for b in 0..hd / 32 {
                            dst[r * row_w + hd / 2 + b] = half::f16::from_f32(0.004 + random().abs() * 0.006).to_bits();
                            for i in 0..16 {
                                let lo = (random() * 24.0) as i8 as u8;
                                let hi = (random() * 24.0) as i8 as u8;
                                dst[r * row_w + b * 16 + i] = lo as u16 | ((hi as u16) << 8);
                            }
                        }
                    } else {
                        for d in 0..hd { dst[r * row_w + d] = half::f16::from_f32(random() * 0.08).to_bits(); }
                    }
                }
            }

            // Sparse four-token cells, including the first context boundary, a 4096-token chunk edge, and the 64K
            // long-context dispatch boundary.
            let top = 12usize;
            let sst = 1 + top * 4 + 4;
            let nblocks = (step0 + t).div_ceil(4);
            let mw = (nblocks + 1).div_ceil(32);
            let mut sel = vec![0i32; t * sst];
            let mut mask = vec![0u32; t * mw];
            for r in 0..t {
                let pos = step0 + r;
                let complete = pos / 4;
                let chosen: Vec<usize> = (0..=complete).filter(|b| *b == 0 || b % 3 == r % 3).rev().take(top).collect();
                let mut cells = Vec::new();
                for block in chosen.into_iter().rev() {
                    for key in block * 4..(block * 4 + 4).min(pos + 1) { cells.push(key); }
                }
                for key in complete * 4..=pos { cells.push(key); }
                cells.sort_unstable(); cells.dedup();
                sel[r * sst] = cells.len() as i32;
                for (i, key) in cells.iter().copied().enumerate() {
                    sel[r * sst + 1 + i] = key as i32;
                    mask[r * mw + (key >> 7)] |= 1u32 << ((key >> 2) & 31);
                }
            }
            let (gq, gk, gv) = (g.alloc(4 * q.len()).unwrap(), g.alloc(2 * kc.len()).unwrap(), g.alloc(2 * vc.len()).unwrap());
            let (gqg, gsel, gm, gs) = (g.alloc(4 * qg.len()).unwrap(), g.alloc(4 * sel.len()).unwrap(), g.alloc(4 * mask.len()).unwrap(), g.alloc(4).unwrap());
            let (gather_out, masked_out) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * q.len()).unwrap());
            g.put(&q, &gq, 0).unwrap(); g.put(&qg, &gqg, 0).unwrap();
            g.put(&kc, &gk, 0).unwrap(); g.put(&vc, &gv, 0).unwrap(); g.put(&sel, &gsel, 0).unwrap();
            g.put(&mask, &gm, 0).unwrap(); g.put(&[step0 as i32], &gs, 0).unwrap();
            g.attn_prefill_gather(gq.addr(), gk.addr(), gv.addr(), gqg.addr(), gather_out.addr(), gs.addr(), t, nh, nkv, hd, scale, gsel.addr(), sst).unwrap();
            g.attn_prefill_m(gq.addr(), gk.addr(), gv.addr(), gqg.addr(), masked_out.addr(), gs.addr(), t, nh, nkv, hd, scale, gm.addr(), mw, 0, 0).unwrap();
            g.sync().unwrap();
            let gather: Vec<f32> = g.get(&gather_out, 0, q.len()).unwrap();
            let masked: Vec<f32> = g.get(&masked_out, 0, q.len()).unwrap();
            let (mut max_abs, mut diff_sq, mut ref_sq) = (0.0f64, 0.0f64, 0.0f64);
            for (a, b) in gather.iter().zip(&masked) {
                assert!(a.is_finite() && b.is_finite(), "non-finite QSA attention result");
                let d = (*a as f64) - (*b as f64);
                max_abs = max_abs.max(d.abs()); diff_sq += d * d; ref_sq += (*b as f64) * (*b as f64);
            }
            let rel_rms = (diff_sq / ref_sq.max(1e-30)).sqrt();
            eprintln!("CUDA QSA gather vs masked: Q8={q8}, ctx={}..{}, max_abs={max_abs:.6e}, rel_rms={rel_rms:.6e}", step0, step0 + t);
            assert!(rel_rms < 0.02 && max_abs < 0.01, "CUDA gather diverges from masked attention: max_abs={max_abs}, rel_rms={rel_rms}");
        }
    }

    /// Compare gathered and masked attention without changing the KV modes of concurrent tests.
    #[test]
    fn cuda_qsa_gather_turbo_pairs_match_masked_attention() {
        const HD: usize = 256; const NH: usize = 32; const NKV: usize = 4; const T: usize = 64;
        let scale = 1.0 / (HD as f32).sqrt();
        if !unsafe { sys::is_culib_present() } {
            eprintln!("skipping turbo gather test: no CUDA driver");
            return;
        }
        for (k_name, v_name) in [("turbo4", "turbo4"), ("turbo4", "q8"), ("q8", "turbo4"), ("turbo3", "turbo3"), ("turbo2", "turbo2")] {
            let (k, v) = (super::parse_kv_mode(k_name), super::parse_kv_mode(v_name));
            let gpu = Gpu::with_kv_modes(0, k, v).expect("CUDA QSA gather turbo test: kernel compile/init");
            let g: &dyn Backend = &gpu;
            // Sparse four-token cells plus the causal tail, as in the q8 test; 127 and 4095 are context boundaries.
            for step0 in [127usize, 4095usize] {
                let rows = step0 + T;
                let n = NKV * HD;  // values per token row
                let total = rows * n;
                let mut seed = 0x5eed_u32;
                let mut random = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) as f32 / 16777216.0 - 0.5 };
                let q: Vec<f32> = (0..T * NH * HD).map(|_| random()).collect();
                let qg: Vec<f32> = (0..T * NH * 2 * HD).map(|_| 2.0 * random()).collect();
                let (kv_k, kv_v): (Vec<f32>, Vec<f32>) = ((0..total).map(|_| random()).collect(), (0..total).map(|_| random()).collect());
                let kc = vec![0u16; super::kv_mode_words(k, total, HD)];
                let vc = vec![0u16; super::kv_mode_words(v, total, HD)];
                let top = 12usize;
                let sst = 1 + top * 4 + 4;
                let mw = (rows.div_ceil(4) + 1).div_ceil(32);
                let mut sel = vec![0i32; T * sst];
                let mut mask = vec![0u32; T * mw];
                for r in 0..T {
                    let pos = step0 + r;
                    let complete = pos / 4;
                    let chosen: Vec<usize> = (0..=complete).filter(|b| *b == 0 || b % 3 == r % 3).rev().take(top).collect();
                    let mut cells = Vec::new();
                    for block in chosen.into_iter().rev() {
                        for key in block * 4..(block * 4 + 4).min(pos + 1) { cells.push(key); }
                    }
                    for key in complete * 4..=pos { cells.push(key); }
                    cells.sort_unstable(); cells.dedup();
                    sel[r * sst] = cells.len() as i32;
                    for (i, key) in cells.iter().copied().enumerate() {
                        sel[r * sst + 1 + i] = key as i32;
                        mask[r * mw + (key >> 7)] |= 1u32 << ((key >> 2) & 31);
                    }
                }
                let (gq, gqg, gk, gv) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * qg.len()).unwrap(), g.alloc(4 * kv_k.len()).unwrap(), g.alloc(4 * kv_v.len()).unwrap());
                let (ck, cv) = (g.alloc(2 * kc.len()).unwrap(), g.alloc(2 * vc.len()).unwrap());
                let (gsel, gm, gs, gather_out, masked_out) = (g.alloc(4 * sel.len()).unwrap(), g.alloc(4 * mask.len()).unwrap(), g.alloc(4).unwrap(), g.alloc(4 * q.len()).unwrap(), g.alloc(4 * q.len()).unwrap());
                g.put(&q, &gq, 0).unwrap(); g.put(&qg, &gqg, 0).unwrap();
                g.put(&kv_k, &gk, 0).unwrap(); g.put(&kv_v, &gv, 0).unwrap();
                g.put(&sel, &gsel, 0).unwrap(); g.put(&mask, &gm, 0).unwrap(); g.put(&[step0 as i32], &gs, 0).unwrap();
                // kv_store's step is the first row to store; kv_k/kv_v already hold every row 0..rows-1 so start at 0.
                // gather/masked use step0 as the context start (pos0) for the causal boundary — a different step.
                let gz = g.alloc(4).unwrap(); g.put(&[0i32], &gz, 0).unwrap();
                g.kv_store(gk.addr(), gv.addr(), ck.addr(), cv.addr(), n, rows, gz.addr(), HD).unwrap();
                g.attn_prefill_gather(gq.addr(), ck.addr(), cv.addr(), gqg.addr(), gather_out.addr(), gs.addr(), T, NH, NKV, HD, scale, gsel.addr(), sst).unwrap();
                g.attn_prefill_m(gq.addr(), ck.addr(), cv.addr(), gqg.addr(), masked_out.addr(), gs.addr(), T, NH, NKV, HD, scale, gm.addr(), mw, 0, 0).unwrap();
                g.sync().unwrap();
                let gather: Vec<f32> = g.get(&gather_out, 0, q.len()).unwrap();
                let masked: Vec<f32> = g.get(&masked_out, 0, q.len()).unwrap();
                let (mut max_abs, mut diff_sq, mut ref_sq) = (0.0f64, 0.0f64, 0.0f64);
                for (a, b) in gather.iter().zip(&masked) {
                    assert!(a.is_finite() && b.is_finite(), "non-finite QSA attention result");
                    let d = (*a as f64) - (*b as f64);
                    max_abs = max_abs.max(d.abs()); diff_sq += d * d; ref_sq += (*b as f64) * (*b as f64);
                }
                let rel_rms = (diff_sq / ref_sq.max(1e-30)).sqrt();
                eprintln!("CUDA turbo gather vs masked: K={k_name}, V={v_name}, ctx={step0}..{rows}, max_abs={max_abs:.6e}, rel_rms={rel_rms:.6e}");
                assert!(rel_rms < 0.02 && max_abs < 0.01, "CUDA gather diverges from masked attention for K={k_name}, V={v_name}: max_abs={max_abs}, rel_rms={rel_rms}");
            }
        }
    }

    #[test]
    fn prune_ptx_drops_only_stale_ptx() {
        let d = std::env::temp_dir().join(format!("strata_prune_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let day = std::time::Duration::from_secs(86400);
        for (n, ago) in [("old.ptx", 8), ("new.ptx", 1), ("old.txt", 8)] {
            let f = std::fs::File::create(d.join(n)).unwrap();
            f.set_modified(std::time::SystemTime::now() - day * ago).unwrap();
        }
        super::prune_ptx(&d, day * 7);
        let mut left: Vec<_> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        left.sort();
        std::fs::remove_dir_all(&d).unwrap();
        assert_eq!(left, ["new.ptx", "old.txt"]);
    }

    const SRC: &str = "extern \"C\" __global__ void k(float* x){x[0]=1.0f;}";

    /// The resolved NVRTC is the host's 12.9; a machine without NVRTC skips (documented, not ignored).
    #[test]
    fn nvrtc_version_is_detected() {
        if !super::nvrtc::present() {
            crate::say!("skipping: NVRTC library not present");
            return;
        }
        assert!(super::nvrtc::version().is_some_and(|v| v.0 >= 12), "{:?}", super::nvrtc::version());
    }

    /// R2/R4 with no device and no model: 12.9 accepts a trivial kernel for sm_70.
    #[test]
    fn nvrtc_compiles_trivial_kernel_for_sm70() {
        if !super::nvrtc::present() || super::nvrtc::version().is_none_or(|v| v.0 != 12) { return; }
        super::nvrtc::cubin(SRC, "sm_70").expect("NVRTC 12.x must compile for sm_70 without a GPU");
    }

    /// The hyper-connection kernels of the resident DeepSeek prefill, on their own and without a device.
    #[test]
    fn nvrtc_compiles_ds_hc() {
        if !super::nvrtc::present() { return; }
        // NVRTC 13 dropped sm_70.
        let volta = super::nvrtc::version().is_some_and(|v| v.0 == 12);
        for arch in ["sm_70", "sm_75", "sm_86"].into_iter().skip(usize::from(!volta)) {
            let code = super::nvrtc::cubin(include_str!("ds_hc.cu"), arch).unwrap_or_else(|e| panic!("{arch} must compile: {e:#}"));
            for k in super::DS_HC { assert!(code.windows(k.len()).any(|w| w == k.as_bytes()), "{arch}: {k}"); }
        }
    }

    /// M1-T2..M1-T6, CPU-only (no device, no model, no `STRATA_MODEL`): the full generated source must produce a
    /// cubin for sm_70 **and** for sm_80. The last sm_70 blocker, `mma.m16n8k16`, is a CUDA-core fallback since
    /// M1-T4 (`src/cuda/kernels.cu:mma16816`), so no blocker list remains: any sm_70 diagnostic is a regression.
    /// The sm_80 cubin is the compile-level proof that the `#else` tensor-core path is unaffected.
    #[test]
    fn nvrtc_compiles_full_source_for_sm70() {
        if !super::nvrtc::present() {
            crate::say!("skipping: NVRTC library not present");
            return;
        }
        match super::nvrtc::version() {
            Some((12, _)) => {}
            v => {
                crate::say!("skipping: NVRTC {v:?} is not 12.x; CUDA 13.x cannot target sm_70 and its diagnostics differ");
                return;
            }
        }
        let src = super::source(0, 0, true);
        super::ptx(&src, "sm_70", (7, 0)).unwrap_or_else(|e| panic!("sm_70 must compile: M1-T4 removed the last blocker: {e:#}"));
        super::ptx(&src, "sm_80", (8, 0)).expect("the sm_80 path must keep compiling (cubin for sm_80)");
        // Same sm_70 source with the FMA fallback selected: both variants must produce a cubin (M2-T1).
        super::ptx(&super::source(0, 0, false), "sm_70", (7, 0)).expect("the STRATA_GEMM_FMA sm_70 source must compile");
        // M2-T3 candidates C2 (`__launch_bounds__(·, 2)`) and C3 (`GEMM_BK = 32`) must compile before the window.
        let c23 = super::source_with(0, 0, true, super::Tune { gemm_bk: 32, gemm_min_blocks: 2, ..super::Tune::def() });
        super::ptx(&c23, "sm_70", (7, 0)).expect("the C2/C3 candidate tiles must compile for sm_70");
        // M2-T5 load-width candidate: one 16-byte Q4_K header load in the GEMV path must compile for both arches.
        let lw = super::source_with(0, 0, true, super::Tune { gemv_loadw: 1, ..super::Tune::def() });
        super::ptx(&lw, "sm_70", (7, 0)).expect("the GEMV_LOADW candidate must compile for sm_70");
        super::ptx(&lw, "sm_80", (8, 0)).expect("the GEMV_LOADW candidate must compile for sm_80");
    }

    /// Compile-only check of the Turing (sm_75) source: m16n8k8 `mma16816`, 16-key head_dim 256 prefill tile, no m8n8k4.
    #[test]
    fn nvrtc_compiles_full_source_for_sm75() {
        if !super::nvrtc::present() { return; }
        super::ptx(&super::source(0, 0, false), "sm_75", (7, 5)).unwrap_or_else(|e| panic!("sm_75 must compile: {e:#}"));
        super::ptx(&super::source(1, 1, false), "sm_75", (7, 5)).unwrap_or_else(|e| panic!("sm_75 kv_q8 must compile: {e:#}"));
        super::ptx(&super::source(2, 2, false), "sm_75", (7, 5)).unwrap_or_else(|e| panic!("sm_75 kv_q4 must compile: {e:#}"));
        super::ptx(&super::source(3, 3, false), "sm_75", (7, 5)).unwrap_or_else(|e| panic!("sm_75 kv_q2 must compile: {e:#}"));
        super::ptx(&super::source(7, 7, false), "sm_75", (7, 5)).unwrap_or_else(|e| panic!("sm_75 kv_q5 must compile: {e:#}"));
        super::ptx(&super::source(4, 4, false), "sm_75", (7, 5)).unwrap_or_else(|e| panic!("sm_75 kv_turbo4 must compile: {e:#}"));
        // The GTX 16 build: the CUDA-core branch of mma16816 on sm_75 (see `turing_fma`).
        let fma = super::device_source(0, 0, false, true);
        super::ptx(&fma, "sm_75", (7, 5)).unwrap_or_else(|e| panic!("sm_75 MMA_FMA (GTX 16) must compile: {e:#}"));
    }

    /// Compile-only check of the Pascal (sm_61) source: the GTX 16 CUDA-core branch with no `mma` at all, the
    /// 32-query / 16-key head_dim 256 prefill tile with row padding, `strata_nanosleep` for the mailbox waits.
    #[test]
    fn nvrtc_compiles_full_source_for_sm61() {
        if !super::nvrtc::present() {
            crate::say!("skipping: NVRTC library not present");
            return;
        }
        match super::nvrtc::version() {
            Some((12, _)) => {}
            v => {
                crate::say!("skipping: NVRTC {v:?} is not 12.x; CUDA 13.x cannot target sm_61 and its diagnostics differ");
                return;
            }
        }
        let src = super::device_source(0, 0, false, true);
        super::ptx(&src, "sm_61", (6, 1)).unwrap_or_else(|e| panic!("sm_61 must compile: {e:#}"));
        super::ptx(&super::device_source(1, 1, false, true), "sm_61", (6, 1)).unwrap_or_else(|e| panic!("sm_61 kv_q8 must compile: {e:#}"));
    }

    #[test]
    fn pascal_takes_the_cuda_core_path() {
        for keep_tc in [false, true] {
            assert!(super::turing_fma("Tesla P40", (6, 1), false, keep_tc), "STRATA_GEMM_TC={keep_tc}");
        }
        assert_eq!(super::attn_prefill_geom(64, true, false, false), (64, 32, 128, 23552));
        assert_eq!(super::attn_prefill_geom(128, true, false, false), (64, 32, 128, 39936));
        let (bq, bk, threads, smem) = super::attn_prefill_geom(256, true, false, false);
        assert_eq!((bq, bk, threads, smem), (32, 16, 64, 35328));
        assert!(smem + 128 + 2048 <= 48 << 10);
        assert!(super::attn_prefill_geom(256, true, false, true).3 > 48 << 10);
        assert_eq!(super::attn_prefill_geom(256, false, true, false), (64, 16, 128, 53760));
        assert_eq!(super::attn_prefill_geom(256, false, false, false), (64, 32, 128, 72704));
    }

    /// CPU-only: the 12 (source, arch) pairs compiled by the two full-source tests must map to distinct cubin
    /// cache keys, since they share one cache directory and a collision would make one test reuse another
    /// variant's cubin. Explicit `Tune::def()` and a fixed tag keep this independent of the caller's environment;
    /// no NVRTC compile or device is involved.
    #[test]
    fn full_source_variants_have_distinct_cubin_cache_keys() {
        let def = super::Tune::def();
        let c23 = super::Tune { gemm_bk: 32, gemm_min_blocks: 2, ..def };
        let lw = super::Tune { gemv_loadw: 1, ..def };
        let pairs = [
            (super::source_with(0, 0, true, def), "sm_70"),
            (super::source_with(0, 0, true, def), "sm_80"),
            (super::source_with(0, 0, false, def), "sm_70"),
            (super::source_with(0, 0, true, c23), "sm_70"),
            (super::source_with(0, 0, true, lw), "sm_70"),
            (super::source_with(0, 0, true, lw), "sm_80"),
            (super::source_with(0, 0, false, def), "sm_75"),
            (super::source_with(1, 1, false, def), "sm_75"),
            (super::source_with(2, 2, false, def), "sm_75"),
            (super::source_with(3, 3, false, def), "sm_75"),
            (super::source_with(4, 4, false, def), "sm_75"),
            (format!("#define MMA_FMA 1\n{}", super::source_with(0, 0, false, def)), "sm_75"),
        ];
        let mut keys = std::collections::HashSet::new();
        for (src, arch) in &pairs {
            assert!(keys.insert(super::cache_key(src, arch, "12.9")), "duplicate cubin key for {arch}");
        }
        assert_eq!(keys.len(), 12);
    }

    /// The cubin-only override must not touch `XDG_CACHE_HOME`, profiles or calibration: with no override (or an
    /// empty one) the cubin directory is exactly `expert_cache::cache_dir()`.
    #[test]
    fn cubin_cache_dir_override_only_affects_cubins() {
        let base = crate::expert_cache::cache_dir();
        assert_eq!(super::cubin_cache_dir_from(None), base);
        assert_eq!(super::cubin_cache_dir_from(Some(std::ffi::OsStr::new(""))), base);
        let want = std::path::PathBuf::from("/srv/strata/cubins");
        assert_eq!(super::cubin_cache_dir_from(Some(want.as_os_str())), want);
        assert_eq!(crate::expert_cache::cache_dir(), base, "the override must not move profiles or XDG paths");
    }

    /// The key still includes the toolkit tag, and different `STRATA_NVRTC_OPTS` tags must stay distinct: a warm
    /// run with diagnostics enabled cannot silently reuse a cubin compiled without them.
    #[test]
    fn nvrtc_tag_includes_extra_opts() {
        let empty = super::nvrtc_tag(Some((12, 9)), "");
        assert_eq!(empty, "12.9");
        let line = super::nvrtc_tag(Some((12, 9)), "--generate-line-info");
        let debug = super::nvrtc_tag(Some((12, 9)), "-G");
        assert_ne!(line, empty);
        assert_ne!(debug, empty);
        assert_ne!(line, debug);
        assert_eq!(line, super::nvrtc_tag(Some((12, 9)), "--generate-line-info"));
        assert_ne!(super::nvrtc_tag(None, ""), empty);
        assert_eq!(super::cache_key(SRC, "sm_70", &line), super::cache_key(SRC, "sm_70", &line));
        assert_ne!(super::cache_key(SRC, "sm_70", &line), super::cache_key(SRC, "sm_70", &debug));
        assert_ne!(super::cache_key(SRC, "sm_70", &line), super::cache_key(SRC, "sm_70", &empty));
    }

    /// Atomic publication replaces the final file, leaves no temp file behind, and the post-compile recheck never
    /// overwrites a cubin another process published first.
    #[test]
    fn cubin_publication_recheck_keeps_existing_and_leaves_no_temp() {
        let d = std::env::temp_dir().join(format!("strata_cubin_pub_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let path = super::cubin_path(&d, SRC, "sm_70", "12.9");
        assert_eq!(super::cached_or_publish(&d, &path, b"first".to_vec()), b"first");
        assert_eq!(std::fs::read(&path).unwrap(), b"first");
        // Another compiler published between our cache check and our write: its bytes win.
        assert_eq!(super::cached_or_publish(&d, &path, b"second".to_vec()), b"first");
        assert_eq!(std::fs::read(&path).unwrap(), b"first");
        // With no final file, ours is published by temp-file + rename.
        std::fs::remove_file(&path).unwrap();
        assert_eq!(super::cached_or_publish(&d, &path, b"second".to_vec()), b"second");
        assert_eq!(std::fs::read(&path).unwrap(), b"second");
        let left: Vec<_> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        assert_eq!(left.len(), 1, "no temp file may survive a successful rename: {left:?}");
        assert_eq!(left[0], path.file_name().unwrap().to_str().unwrap());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn arch_support_error_rejects_cuda13_on_sm70() {
        let msg = super::arch_support_error((7, 0), (13, 0)).expect("13.x cannot target sm_70");
        assert!(msg.contains("12.x"), "message must name the required toolkit: {msg}");
        assert!(msg.contains("sm_70"), "message must name the arch: {msg}");
    }

    #[test]
    fn arch_support_error_allows_cuda13_on_turing_and_newer() {
        for cc in [(7, 5), (8, 0), (8, 6), (9, 0)] {
            assert_eq!(super::arch_support_error(cc, (13, 1)), None, "sm_{}{}", cc.0, cc.1);
        }
    }

    #[test]
    fn turing_fma_only_for_turing_without_tensor_cores() {
        // TU116/TU117 cards, at sm_75 only; `gemm_fma` (STRATA_GEMM_FMA) turns it on for any sm_75 card and `keep_tc`
        // (STRATA_GEMM_TC) off. Flags are passed in, so the caller's environment does not matter.
        for name in ["NVIDIA GeForce GTX 1660 SUPER", "NVIDIA GeForce GTX 1650", "NVIDIA GeForce GTX 1650 Ti with Max-Q Design",
            "NVIDIA GeForce MX450", "NVIDIA T600 Laptop GPU", "Quadro T1000", "NVIDIA T1000 8GB", "NVIDIA CMP 30HX"] {
            assert!(super::turing_fma(name, (7, 5), false, false), "{name}");
            assert!(!super::turing_fma(name, (7, 5), false, true), "{name} with STRATA_GEMM_TC");
        }
        for name in ["NVIDIA GeForce RTX 2070", "Tesla T4", "Quadro RTX 4000", "NVIDIA TITAN RTX", "NVIDIA RTX A2000"] {
            assert!(!super::turing_fma(name, (7, 5), false, false), "{name}");
        }
        assert!(super::turing_fma("NVIDIA GeForce RTX 2070", (7, 5), true, false));  // STRATA_GEMM_FMA
        assert!(!super::turing_fma("NVIDIA GeForce GTX 1660 SUPER", (8, 6), false, false));
        assert!(!super::turing_fma("Tesla V100-SXM2-32GB", (7, 0), true, false));
        assert!(super::device_log(0, "x", "sm_75", (7, 5), true).contains("CUDA-core FMA"));
        assert!(super::device_log(0, "x", "sm_75", (7, 5), false).contains("m16n8k8"));
    }

    #[test]
    fn cubin_cache_key_changes_with_mma_fma() {
        // The chain `Gpu::new` follows: a GTX 16 name picks the CUDA-core branch, the source it compiles carries the
        // define (and differs only by it from an RTX 20 card's), and its cubin gets its own cache key, so a GTX 16 card
        // can't load the tensor-core cubin.
        let (fma, tc) = (super::turing_fma("NVIDIA GeForce GTX 1660 SUPER", (7, 5), false, false),
            super::turing_fma("NVIDIA GeForce RTX 2070", (7, 5), false, false));
        let (a, b) = (super::device_source(0, 0, false, fma), super::device_source(0, 0, false, tc));
        assert!(a.starts_with("#define MMA_FMA 1\n"), "the GTX 16 source must carry the define");
        assert!(!b.contains("#define MMA_FMA"), "an RTX 20 card's source must not");
        assert_eq!(&a["#define MMA_FMA 1\n".len()..], b, "the define is the only difference");
        assert_ne!(super::cache_key(&a, "sm_75", "12.4"), super::cache_key(&b, "sm_75", "12.4"));
    }

    #[test]
    fn device_log_names_turing_not_volta() {
        assert!(super::device_log(0, "x", "sm_75", (7, 5), false).contains("Turing"));
        assert!(super::device_log(0, "x", "sm_70", (7, 0), false).contains("Volta"));
    }

    #[test]
    fn min_arch_error_rejects_pre_pascal() {
        let msg = super::min_arch_error("NVIDIA Tesla P100", (6, 0)).expect("sm_60 is not supported");
        assert!(msg.contains("Tesla P100") && msg.contains("sm_60") && msg.contains("sm_61"), "{msg}");
        for cc in [(3, 5), (5, 2), (6, 0)] {
            assert!(super::min_arch_error("x", cc).is_some(), "sm_{}{}", cc.0, cc.1);
        }
    }

    #[test]
    fn min_arch_error_allows_pascal_and_newer() {
        for cc in [(6, 1), (6, 2), (7, 0), (7, 2), (7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (12, 0)] {
            assert_eq!(super::min_arch_error("x", cc), None, "sm_{}{}", cc.0, cc.1);
        }
    }

    #[test]
    fn device_log_names_pascal() {
        for fma in [false, true] {
            let line = super::device_log(0, "Tesla P40", "sm_61", (6, 1), fma);
            assert_eq!(line, "cuda device 0: Tesla P40, sm_61 (Pascal, CUDA-core FMA)");
        }
    }

    #[test]
    fn arch_support_error_allows_cuda12_on_sm70() {
        assert_eq!(super::arch_support_error((7, 0), (12, 9)), None);
    }

    #[test]
    fn arch_support_error_allows_sm80_on_cuda13() {
        assert_eq!(super::arch_support_error((8, 0), (13, 0)), None);
    }

    #[test]
    fn cache_key_depends_on_nvrtc_tag() {
        let (a, b, c) = (
            super::cache_key(SRC, "sm_70", "12.9"),
            super::cache_key(SRC, "sm_70", "13.0"),
            super::cache_key(SRC, "sm_70", "unverified"),
        );
        assert_ne!(a, b);
        assert_ne!(b, c);
        assert_ne!(a, c);
        assert_eq!(a, super::cache_key(SRC, "sm_70", "12.9"));
        assert_ne!(a, super::cache_key(SRC, "sm_80", "12.9"));
    }

    #[test]
    fn arch_log_marks_volta() {
        assert_eq!(
            super::device_log(0, "Tesla V100-SXM2-32GB", "sm_70", (7, 0), false),
            "cuda device 0: Tesla V100-SXM2-32GB, sm_70 (Volta, m8n8k4)");
        assert_eq!(
            super::device_log(0, "Tesla V100-SXM2-32GB", "sm_70", (7, 0), true),
            "cuda device 0: Tesla V100-SXM2-32GB, sm_70 (Volta fallback)");
        assert_eq!(super::device_log(0, "NVIDIA GeForce RTX 3060", "sm_86", (8, 6), false),
            "cuda device 0: NVIDIA GeForce RTX 3060, sm_86");
        assert_eq!(super::device_log(0, "NVIDIA GeForce RTX 3060", "sm_86", (8, 6), true),
            "cuda device 0: NVIDIA GeForce RTX 3060, sm_86");
    }

    /// CPU-only: a backend that has one format for both halves must reject a mixed layout before its size helpers.
    #[test]
    fn legacy_symmetric_kv() {
        for m in 0..=3 { assert!(super::kv_legacy_symmetric(m, m), "mode {m}"); }
        assert!(!super::kv_legacy_symmetric(0, 1));
        assert!(!super::kv_legacy_symmetric(2, 0));
        assert!(!super::kv_legacy_symmetric(4, 4));
        assert!(!super::kv_legacy_symmetric(10, 10));
    }

    /// The quantized rows' buffer: large enough already, it keeps its rows. Grown, it holds none, whoever asked. The old buffer
    /// lives until the new one is there, with a margin only a byte of it. Refused, the old one and its rows stay.
    #[test]
    fn a_grown_input_buffer_holds_no_rows() {
        use std::cell::RefCell;
        let (key, asked) = (Some([1, 2, 3, 4]), RefCell::new(vec![]));
        let alloc = |n: usize| { asked.borrow_mut().push(n); anyhow::ensure!(n < 9 << 20, "refused"); Ok(vec![0u8; n]) };
        let mut q8 = (vec![0u8; 2 << 20], key);
        super::grow_q8(&mut q8, 2 << 20, true, Vec::len, alloc).unwrap();
        assert!(q8.1 == key && asked.borrow().is_empty());
        super::grow_q8(&mut q8, 3 << 20, false, Vec::len, alloc).unwrap();
        assert_eq!((q8.0.len(), q8.1, asked.take()), (3 << 20, None, vec![3 << 20]));
        q8.1 = key;
        assert!(super::grow_q8(&mut q8, 9 << 20, false, Vec::len, alloc).is_err());
        assert_eq!((q8.0.len(), q8.1, asked.take()), (3 << 20, key, vec![9 << 20]));
        super::grow_q8(&mut q8, 4 << 20, true, Vec::len, alloc).unwrap();
        assert_eq!((q8.0.len(), q8.1, asked.take()), (4 << 20, None, vec![1, 4 << 20]));
        q8.1 = key;
        assert!(super::grow_q8(&mut q8, 9 << 20, true, Vec::len, alloc).is_err());
        assert_eq!((q8.0.len(), q8.1), (1, None));
    }

    /// M1-T5, CPU-only: the int8 prefill GEMM needs int8 tensor cores, which Volta (7.x) lacks; every sm_80+ part
    /// keeps it.
    #[test]
    fn int8_gemm_arch() {
        assert!(!super::int8_gemm_arch((7, 0)));
        assert!(!super::int8_gemm_arch((7, 5)));
        assert!(super::int8_gemm_arch((8, 0)));
        assert!(super::int8_gemm_arch((8, 6)));
        assert!(super::int8_gemm_arch((9, 0)));
    }

    /// M1-T5, CPU-only: the loaded name list drops `gemmi_*`/`gemmis_*` only on a device where kernels.cu compiles
    /// them out.
    #[test]
    fn kernel_names() {
        let extra = usize::from(cfg!(feature = "cvec"));
        let (sm70, sm80) = (super::kernel_names_with(false, false), super::kernel_names_with(true, false));
        assert_eq!(sm80.len(), 644 + extra);
        assert_eq!(sm70.len(), 567 + extra);
        assert!(sm70.contains(&"moe_gemv_mxfp4".to_string()));
        assert!(sm80.contains(&"gemmd_mxfp4".to_string()));
        assert!(sm70.iter().any(|n| n == "ink_attn_128_q5"));
        assert!(sm70.iter().all(|n| !n.starts_with("gemmi") && !n.starts_with("gemmd")),
            "sm_70 must not load the int8 prefill GEMM: {:?}",
            sm70.iter().filter(|n| n.starts_with("gemmi")).collect::<Vec<_>>());
        assert!(sm80.contains(&"gemmi_q4_k".to_string()));
        assert!(sm80.contains(&"gemmis_q2_k".to_string()));
        assert!(sm80.contains(&"topk_part".to_string()));
        assert!(sm80.contains(&"topk_rows".to_string()));
        assert!(sm70.contains(&"dflash_capture".to_string()));
    }

    #[test]
    fn kernel_names_tu11x_dp4a() {
        let extra = usize::from(cfg!(feature = "cvec"));
        let tu11x = super::kernel_names_with(false, true);
        assert_eq!(tu11x.len(), 617 + extra);
        assert!(tu11x.contains(&"gemmi_q4_k".to_string()));
        assert!(tu11x.contains(&"gemmis_q8_0".to_string()));
        assert!(tu11x.iter().all(|n| !n.starts_with("gemmd")),
            "TU11x dp4a path must not require sm_80 gemmd_* kernels");
    }

    /// M1-T7/M2-T3, CPU-only: the per-family dynamic shared memory a launch can ask for, from the launcher's tile
    /// shapes. The attention prefill figure comes from `attn_prefill_smem`, the same helper `attn_prefill_m` uses.
    #[test]
    fn dyn_shmem_need_per_family() {
        // attn_prefill: 2 * (FA_BQ + 2 * FA_BK) rows of hd + 8 halves, plus the FA_BQ x (FA_BK + 8) half P tile.
        assert_eq!(super::dyn_shmem_need("attn_prefill_64"), Some(("attn_prefill_*", super::attn_prefill_smem(64))));
        assert_eq!(super::dyn_shmem_need("attn_prefill_128"), Some(("attn_prefill_*", super::attn_prefill_smem(128))));
        assert_eq!(super::dyn_shmem_need("attn_prefill_256"), Some(("attn_prefill_*", super::attn_prefill_smem(256))));
        // The paged instantiation carries a `paged_` infix before the head_dim and shares the tile layout, so it
        // parses to the same figure and opts in to the same ceiling.
        assert_eq!(super::dyn_shmem_need("attn_prefill_paged_64"), Some(("attn_prefill_*", super::attn_prefill_smem(64))));
        assert_eq!(super::dyn_shmem_need("attn_prefill_paged_128"), Some(("attn_prefill_*", super::attn_prefill_smem(128))));
        assert_eq!(super::dyn_shmem_need("attn_prefill_paged_256"), Some(("attn_prefill_*", super::attn_prefill_smem(256))));
        // attn_prefill_gather: G * hd queries, four warp partials, G * 32 scores and weights, three G words.
        assert_eq!(super::dyn_shmem_need("attn_prefill_gather"), Some(("attn_prefill_gather", super::attn_prefill_gather_smem(16, 256))));
        assert_eq!(super::dyn_shmem_need("ink_attn_prefill_128_wm"), Some(("ink_attn_prefill_128_wm", super::INK_WM_SMEM)));
        // attn_decode_gqa: 8 query slices per head group, plus 2 chunks of 32 K and V positions at head_dim 128/256.
        assert_eq!(super::dyn_shmem_need("attn_decode_gqa_64"), Some(("attn_decode_gqa*", 2048)));
        assert_eq!(super::dyn_shmem_need("attn_decode_gqa_128"), Some(("attn_decode_gqa*", 36864)));
        assert_eq!(super::dyn_shmem_need("attn_decode_gqa_256"), Some(("attn_decode_gqa*", 73728)));
        assert_eq!(super::dyn_shmem_need("attn_decode_gqa_512"), Some(("attn_decode_gqa*", 16384)));
        // gqa4_128 copies one K/V chunk; the generic figure covers it.
        assert_eq!(super::dyn_shmem_need("attn_decode_gqa4_128"), Some(("attn_decode_gqa*", 36864)));
        // gemvn caches nt quantized inputs of a runtime column count: the whole legal budget, not a guess.
        assert_eq!(super::dyn_shmem_need("gemvn_q2_k"), Some(("gemvn_*", usize::MAX)));
        assert_eq!(super::dyn_shmem_need("gemvn_f32"), Some(("gemvn_*", usize::MAX)));
        // Every other kernel stays within the 48 KiB default (attn_decode_* maxes out at 16 KiB).
        for n in ["attn_decode_256", "attn_merge", "gemv_q4_k", "gemm_q2_k", "gemms_q2_k", "quant_q8", "rope_freq"] {
            assert_eq!(super::dyn_shmem_need(n), None, "{n}");
        }
    }

    /// M1-T7, CPU-only: the opt-in value is clamped to the device ceiling minus the static shared memory, and the
    /// attribute is only touched where the launch needs more than the 48 KiB default.
    #[test]
    fn dyn_shmem_optin_clamps_to_optin_and_static() {
        const DEFAULT: usize = 48 << 10;
        // At or below the 48 KiB default: no attribute, the default covers the launch.
        assert_eq!(super::dyn_shmem_optin(16384, 0, 96 << 10), None);
        assert_eq!(super::dyn_shmem_optin(DEFAULT, 0, 96 << 10), None);
        assert_eq!(super::dyn_shmem_optin(DEFAULT + 1, 0, 96 << 10), Some(DEFAULT + 1));
        // static == 0: the device ceiling is entirely available.
        assert_eq!(super::dyn_shmem_optin(67584, 0, 96 << 10), Some(67584));
        // Static comes out of the same ceiling (attn_decode_gqa_256: 2112 B static, 73728 B needed).
        assert_eq!(super::dyn_shmem_optin(73728, 2112, 96 << 10), Some(73728));
        // A shape-dependent request takes ceiling - static.
        assert_eq!(super::dyn_shmem_optin(usize::MAX, 2112, 96 << 10), Some((96 << 10) - 2112));
        // A need past the ceiling (attn_decode_gqa_256 plus a static part on a 96 KiB opt-in) is clamped, so the
        // load succeeds and the launch fails where it is attempted.
        assert_eq!(super::dyn_shmem_optin(100000, 4096, 96 << 10), Some((96 << 10) - 4096));
        // Static alone above the opt-in: clamp at 0, never underflow.
        assert_eq!(super::dyn_shmem_optin(usize::MAX, 100 << 10, 96 << 10), Some(0));
    }

    /// M2-T3, CPU-only: the single shared-memory layout helper, pinned to the historical numbers and to what the
    /// launcher asks the driver for.
    #[test]
    fn attn_prefill_smem_matches_launch() {
        assert_eq!(super::attn_prefill_smem(64), 23552);
        assert_eq!(super::attn_prefill_smem(128), 39936);
        assert_eq!(super::attn_prefill_smem(256), 72704);
        for hd in [64, 128, 256] {
            let name = format!("attn_prefill_{hd}");
            assert_eq!(super::dyn_shmem_need(&name).map(|(_, n)| n), Some(super::attn_prefill_smem(hd)),
                "dyn_shmem_need({name}) must equal the launch size attn_prefill_m requests");
        }
    }

    /// M2-T3, CPU-only: the Rust-owned tiles reach kernels.cu through `source()`, so a Rust edit cannot desync the
    /// kernel; the C2/C3 window candidates only change the injected values.
    #[test]
    fn source_injects_tiles() {
        let src = super::source_with(0, 0, true, super::Tune::def());
        for define in [
            "#define GEMM_BM 128", "#define GEMM_BK 64", "#define GEMM_MIN_BLOCKS 1", "#define GEMV_LOADW 0",
            "#define FA_BQ 64", "#define FA_BK 32",
            // kernels.cu reads STRATA_HIP in C++ expressions (`ATT_RUN_CP`), not only in `#if`, so NVRTC needs it
            // defined; hip/compat.h sets it to 1 for the HIP build.
            "#define STRATA_HIP 0",
        ] {
            assert!(src.contains(define), "source is missing `{define}`");
        }
        let c23 = super::source_with(0, 0, true, super::Tune { gemm_bk: 32, gemm_min_blocks: 2, ..super::Tune::def() });
        assert!(c23.contains("#define GEMM_BK 32"));
        assert!(c23.contains("#define GEMM_MIN_BLOCKS 2"));
        let lw = super::source_with(0, 0, true, super::Tune { gemv_loadw: 1, ..super::Tune::def() });
        assert!(lw.contains("#define GEMV_LOADW 1"));
    }

    /// M2-T5, CPU-only: the GEMV family knobs are parsed defensively and the family override wins over the global
    /// one. The shipped defaults are the pre-M2-T5 launch: 256 threads, the per-shape rpw table.
    #[test]
    fn gemv_knobs_fall_back_and_override_per_family() {
        assert_eq!(super::gemv_block_from(None, None), 256);
        assert_eq!(super::gemv_block_from(Some("512"), None), 512);
        assert_eq!(super::gemv_block_from(Some("512"), Some("128")), 128);
        assert_eq!(super::gemv_block_from(Some("512"), Some("96")), 512);  // invalid family value falls back
        assert_eq!(super::gemv_block_from(Some("1000"), None), 256);  // not a warp count the kernel can tile
        assert_eq!(super::gemv_block_from(Some(" x "), Some("")), 256);
        // rpw: family, then global, then the shape default; the range guard is 1..=64.
        assert_eq!(super::rpw_from(None, None, 16), 16);
        assert_eq!(super::rpw_from(Some("4"), None, 16), 4);
        assert_eq!(super::rpw_from(Some("4"), Some("2"), 16), 2);
        assert_eq!(super::rpw_from(Some("4"), Some("0"), 16), 4);
        assert_eq!(super::rpw_from(Some("0"), Some("65"), 16), 16);
        assert_eq!(super::rpw_from(Some(" 8 "), None, 2), 8);
    }

    /// M2-T3, CPU-only: candidate selection is parsed defensively, so a typo measures the shipped build instead of
    /// an illegal tile.
    #[test]
    fn tuned_falls_back_on_invalid_values() {
        assert_eq!(super::tuned(Some("32"), 64, |v| v % 8 == 0), 32);
        assert_eq!(super::tuned(Some(" 32 "), 64, |v| v % 8 == 0), 32);
        assert_eq!(super::tuned(Some("33"), 64, |v| v % 8 == 0), 64);
        assert_eq!(super::tuned(Some("x"), 64, |v| v % 8 == 0), 64);
        assert_eq!(super::tuned(None, 64, |v| v % 8 == 0), 64);
    }

    #[test]
    fn carveout_mode_parsing() {
        assert_eq!(super::carveout_mode_from(Some("off")), super::CarveoutMode::Off);
        assert_eq!(super::carveout_mode_from(None), super::CarveoutMode::Off);
        assert_eq!(super::carveout_mode_from(Some("min")), super::CarveoutMode::Min);
        assert_eq!(super::carveout_mode_from(Some("policy")), super::CarveoutMode::Policy);
        assert_eq!(super::carveout_mode_from(Some("0")), super::CarveoutMode::Off);
    }

    /// M2-T3, CPU-only: the carveout decision. Never request less than the launch needs, never request where the
    /// 48 KiB default already holds every wanted block, and leave hd 256 unchanged (two blocks cannot fit).
    #[test]
    fn carveout_policy() {
        const OPTIN: usize = 96 << 10;  // V100 max shared memory per SM
        // Nothing to place, or a launch the default already holds with no extra block gained.
        assert_eq!(super::carveout(0, 0, 2, OPTIN), None);
        assert_eq!(super::carveout(0, 27648, 1, OPTIN), None);  // gemm_* fits the default, registers bind at 1 block
        assert_eq!(super::carveout(super::attn_prefill_smem(64), 0, 2, OPTIN), None);  // 2 x 23552 < 48 KiB
        // hd 128: two blocks no longer fit the default, one 96 KiB carveout holds both.
        assert_eq!(super::carveout(super::attn_prefill_smem(128), 0, 2, OPTIN), Some(82));
        // hd 256: two blocks need 142 KiB > the 96 KiB maximum, so the request is left alone.
        assert_eq!(super::carveout(super::attn_prefill_smem(256), 0, 2, OPTIN), None);
        // A single hd 256 block still needs more than the default: request at least the launch need.
        assert_eq!(super::carveout(super::attn_prefill_smem(256), 0, 1, OPTIN), Some(74));
        // Never below the launch need for any accepted percentage.
        for blocks in 1..=2 {
            for hd in [64, 128, 256] {
                let need = super::attn_prefill_smem(hd);
                if let Some(p) = super::carveout(need, 0, blocks, OPTIN) {
                    assert!(p > 0 && p <= 100);
                    assert!(p as usize * OPTIN / 100 >= need, "hd {hd}, {blocks} blocks: {p}% < {need} B");
                }
            }
        }
        // A request past the per-SM maximum is infeasible rather than silently clamped.
        assert_eq!(super::carveout(100000, 0, 1, OPTIN), None);
    }

    /// M2-T3, CPU-only: C1's `min` mode picks the smallest fitting carveout for the register-bound GEMM families,
    /// and its off mode leaves every function at the driver default.
    #[test]
    fn carveout_for_modes() {
        const OPTIN: usize = 96 << 10;
        let gemm = ("gemm_q2_k", None, 27648usize);
        assert_eq!(super::carveout_for(gemm.0, gemm.1, gemm.2, OPTIN, super::CarveoutMode::Off), None);
        assert_eq!(super::carveout_for(gemm.0, gemm.1, gemm.2, OPTIN, super::CarveoutMode::Policy), None);
        assert_eq!(super::carveout_for(gemm.0, gemm.1, gemm.2, OPTIN, super::CarveoutMode::Min), Some(29));
        // attn_prefill_128 gets the 96 KiB carveout in the default policy, hd 256 does not.
        let hd128 = super::attn_prefill_smem(128);
        assert_eq!(super::carveout_for("attn_prefill_128", Some(hd128), 0, OPTIN, super::CarveoutMode::Policy), Some(82));
        let hd256 = super::attn_prefill_smem(256);
        assert_eq!(super::carveout_for("attn_prefill_256", Some(hd256), 0, OPTIN, super::CarveoutMode::Policy), None);
    }

    #[test]
    fn smem_log_reports_device_numbers() {
        assert_eq!(super::smem_log("attn_prefill_*", 98304, 0, Some(72704), Some(82)),
            "cuda shared memory: opt-in 98304 B per block, attn_prefill_*: 0 B static, dynamic max 72704 B, carveout 82%");
        assert_eq!(super::smem_log("attn_decode_*", 98304, 2112, None, None),
            "cuda shared memory: opt-in 98304 B per block, attn_decode_*: 2112 B static, dynamic max default (48 KiB), carveout default");
    }

    /// `STRATA_CTRL_TILE` is read as text: unset or any value but "0" keeps the tiled `ink_ctrl_*` pair. The
    /// attention flags are plain presence checks and must pass through unchanged.
    #[test]
    fn ink_flags_parse_ctrl_tile() {
        // One card: the default is the old kernels (greedy output must match main).
        let one = super::InkFlags::from_parts(None, false, None, None, None, None, None);
        assert!(!one.fast && !one.ctrl_tile && !one.attn_old && !one.attn_kp4 && !one.attn_g3 && !one.attn_wm);
        // Two cards: `auto` turns the fast kernels on.
        let two = super::InkFlags::from_parts(None, true, None, None, None, None, None);
        assert!(two.fast && two.ctrl_tile && !two.attn_old && !two.attn_kp4);
        // Explicit opt-in/opt-out and per-kernel overrides.
        assert!(super::InkFlags::from_parts(Some("1"), false, None, None, None, None, None).fast);
        assert!(!super::InkFlags::from_parts(Some("0"), true, None, None, None, None, None).fast);
        assert!(!super::InkFlags::from_parts(None, true, Some("0"), None, None, None, None).ctrl_tile);
        let old = super::InkFlags::from_parts(None, true, None, Some("1"), None, None, None);
        assert!(old.attn_old && !old.attn_kp4);
        let kp4 = super::InkFlags::from_parts(None, true, None, None, Some("1"), None, None);
        assert!(kp4.attn_kp4 && !kp4.attn_old);
        assert!(super::InkFlags::from_parts(None, true, None, None, None, Some("1"), None).attn_g3);
        assert!(super::InkFlags::from_parts(None, true, None, None, None, None, Some("1")).attn_wm);
        assert!(!super::InkFlags::from_parts(None, true, None, None, None, Some("0"), None).attn_g3);
        assert!(!super::InkFlags::from_parts(None, true, None, None, None, None, Some("0")).attn_wm);
        let off = super::InkFlags::from_parts(None, true, Some("0"), Some("0"), Some("0"), None, None);
        assert!(!off.ctrl_tile && !off.attn_old && !off.attn_kp4);
    }
    #[test]
    fn ink_q8_dispatch_respects_formats_shapes_and_precedence() {
        use super::{InkFlags, InkPrefillKernel as P};
        let mut flags = InkFlags::from_parts(None, false, None, None, None, None, None);
        assert!(!flags.attn_q8_shared && !flags.attn_q8_hd128);
        for (shared, decode, want_shared, want_decode) in [
            (None, None, true, true), (Some("1"), Some("1"), true, true),
            (Some("0"), None, false, true), (None, Some("0"), true, false),
            (Some("0"), Some("0"), false, false), (Some("other"), Some(""), true, true),
        ] {
            let actual = flags.with_cuda_q8(shared, decode);
            assert_eq!(actual.prefill_kernel(1, 128, 4, 2, 0) == P::Shared, want_shared);
            assert_eq!(actual.decode_kernel(1, 128, 28).0 == "ink_attn_q8_hd128", want_decode);
        }
        assert_eq!(flags.decode_kernel(1, 128, 40), ("ink_attn", 64));
        assert_eq!(flags.prefill_kernel(1, 128, 4, 1, 0), P::Grouped);
        flags.attn_q8_shared = true;
        flags.attn_q8_hd128 = true;
        for nr in [28, 32, 40] {
            assert_eq!(flags.decode_kernel(1, 128, nr), ("ink_attn_q8_hd128", 64));
        }
        for mode in [0, 2, 3, 4, 10] {
            assert_eq!(flags.decode_kernel(mode, 128, 28), ("ink_attn", 64));
        }
        for hd in [32, 64] {
            assert_eq!(flags.decode_kernel(1, hd, 28), ("ink_attn", 64));
            assert_eq!(flags.prefill_kernel(1, hd, 4, 1, 0), P::Grouped);
        }
        for nh in [1, 2, 4] {
            assert_eq!(flags.prefill_kernel(1, 128, nh, 1, 0), P::Shared);
        }
        for mode in [2, 3, 4, 10] {
            assert_eq!(flags.prefill_kernel(mode, 128, 4, 1, 0), P::Grouped);
        }
        for (nh, nkv, win) in [(5, 1, 0), (3, 2, 0), (4, 0, 0), (4, 1, 1)] {
            assert_eq!(flags.prefill_kernel(1, 128, nh, nkv, win), P::Grouped);
        }
        assert_eq!(flags.prefill_kernel(0, 64, 4, 1, 0), P::Shared);
        flags.fast = true;
        assert_eq!(flags.decode_kernel(2, 128, 32), ("ink_attn_128_q4", 128));
        assert_eq!(flags.decode_kernel(7, 128, 32), ("ink_attn_128_q5", 128));
        assert_eq!(flags.decode_kernel(0, 128, 32), ("ink_attn_128", 128));
        assert_eq!(flags.decode_kernel(0, 128, 40), ("ink_attn", 64));
        assert_eq!(flags.prefill_kernel(0, 128, 4, 1, 0), P::KeyParallel16);
        assert_eq!(flags.prefill_kernel(1, 128, 4, 1, 0), P::Shared);
        flags.attn_kp4 = true;
        assert_eq!(flags.prefill_kernel(0, 128, 4, 1, 0), P::KeyParallel4);
        flags.attn_old = true;
        assert_eq!(flags.decode_kernel(1, 128, 28), ("ink_attn", 64));
        assert_eq!(flags.prefill_kernel(1, 128, 4, 1, 0), P::Old);
        assert_eq!(flags.prefill_kernel(0, 64, 4, 1, 0), P::Shared);
    }


    /// The 128-key decode attention is for head_dim 128, a relative-bias row of at most 32 and an f16, a q4 or a q5
    /// cache (K and V both); every other cache format, a mixed one included, and the old-kernel settings keep
    /// `ink_attn`.
    #[test]
    fn ink_attn_pick_by_cache_format() {
        let scalar = ("ink_attn", 64);
        assert_eq!(super::ink_attn_pick(0, true, 128, 16), ("ink_attn_128", 128));
        assert_eq!(super::ink_attn_pick(2, true, 128, 16), ("ink_attn_128_q4", 128));
        assert_eq!(super::ink_attn_pick(2, true, 128, 32), ("ink_attn_128_q4", 128));
        assert_eq!(super::ink_attn_pick(7, true, 128, 16), ("ink_attn_128_q5", 128));
        assert_eq!(super::ink_attn_pick(7, true, 128, 32), ("ink_attn_128_q5", 128));
        for kv in [1, 3, 4, 5, 6, 10] { assert_eq!(super::ink_attn_pick(kv, true, 128, 16), scalar, "kv mode {kv}"); }
        for kv in [0, 2, 7] {
            assert_eq!(super::ink_attn_pick(kv, false, 128, 16), scalar, "kv mode {kv}: one card, or STRATA_DS_ATTN_OLD");
            assert_eq!(super::ink_attn_pick(kv, true, 64, 16), scalar, "kv mode {kv}: head_dim 64");
            assert_eq!(super::ink_attn_pick(kv, true, 128, 40), scalar, "kv mode {kv}: nr 40");
        }
    }

    /// GPU parity test (run with `cargo test --lib cuda::tests::attn_prefill_parity_and_outliers -- --ignored --nocapture`):
    /// verifies `attn_prefill_{64,128,256}` against an exact f64 causal reference on both normal and high-magnitude
    /// outlier Q/K/V inputs across multiple KV tiles.
    #[test]
    #[ignore]
    fn attn_prefill_parity_and_outliers() -> anyhow::Result<()> {
        use crate::backend::Backend;
        let gpu = super::Gpu::new(0)?;

        fn lcg(state: &mut u64) -> f32 {
            *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let bits = ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32;
            bits * 2.0 - 1.0
        }

        fn as_bytes<T>(s: &[T]) -> &[u8] {
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
        }

        for &(hd, outlier) in &[(64usize, false), (128, false), (256, false), (64, true), (128, true), (256, true)] {
            let (t, nh, nkv) = (128usize, 4usize, 2usize);
            let scale = 1.0f32 / (hd as f32).sqrt();
            let mut rng = 0x5eed_cafe_0000u64 ^ ((hd as u64) << 16) ^ (outlier as u64);

            let mut q = vec![0.0f32; t * nh * hd];
            let mut k_f16 = vec![0u16; t * nkv * hd];
            let mut v_f16 = vec![0u16; t * nkv * hd];
            let mut k_f32 = vec![0.0f32; t * nkv * hd];
            let mut v_f32 = vec![0.0f32; t * nkv * hd];

            for i in 0..q.len() {
                let mut x = lcg(&mut rng) * 1.5;
                if outlier && (i % hd) < 8 { x *= 25.0; }  // outlier Q channels (~±37.5)
                q[i] = x;
            }
            for i in 0..k_f16.len() {
                let mut x = lcg(&mut rng) * 1.5;
                if outlier && (i % hd) < 8 { x *= 25.0; }  // outlier K channels (~±37.5, |q*k| ~1400)
                let h = half::f16::from_f32(x);
                k_f16[i] = h.to_bits();
                k_f32[i] = h.to_f32();
            }
            for i in 0..v_f16.len() {
                let mut x = lcg(&mut rng) * if outlier { 8.0 } else { 1.5 };
                if outlier && (i / (nkv * hd)) == 0 { x *= 2.0; }  // strong attention-sink V
                let h = half::f16::from_f32(x);
                v_f16[i] = h.to_bits();
                v_f32[i] = h.to_f32();
            }

            let d_q = gpu.alloc(q.len() * 4)?;
            let d_k = gpu.alloc(k_f16.len() * 2)?;
            let d_v = gpu.alloc(v_f16.len() * 2)?;
            let d_out = gpu.alloc(q.len() * 4)?;
            let d_step = gpu.alloc(4)?;
            gpu.htod(as_bytes(&q), &d_q, 0)?;
            gpu.htod(as_bytes(&k_f16), &d_k, 0)?;
            gpu.htod(as_bytes(&v_f16), &d_v, 0)?;
            gpu.htod(&0i32.to_le_bytes(), &d_step, 0)?;

            gpu.attn_prefill_m(
                d_q.addr(), d_k.addr(), d_v.addr(), 0, d_out.addr(), d_step.addr(),
                t, nh, nkv, hd, scale, 0, 0, 0, 0,
            )?;
            gpu.sync()?;

            let mut got = vec![0.0f32; q.len()];
            let mut got_bytes = vec![0u8; q.len() * 4];
            gpu.dtoh(&d_out, 0, &mut got_bytes)?;
            for (dst, ch) in got.iter_mut().zip(got_bytes.chunks_exact(4)) {
                *dst = f32::from_le_bytes(ch.try_into().unwrap());
            }

            // Exact f64 causal attention reference (using the same f16-quantized Q*scale and K/V).
            let mut max_abs = 0.0f64;
            let mut max_ref = 0.0f64;
            for qi in 0..t {
                for h in 0..nh {
                    let kvh = h / (nh / nkv);
                    let q_row = &q[(qi * nh + h) * hd..(qi * nh + h + 1) * hd];
                    let mut scores = vec![0.0f64; qi + 1];
                    let mut mx = f64::NEG_INFINITY;
                    for ki in 0..=qi {
                        let k_row = &k_f32[(ki * nkv + kvh) * hd..(ki * nkv + kvh + 1) * hd];
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            let qs = half::f16::from_f32(q_row[d] * scale).to_f32() as f64;
                            dot += qs * (k_row[d] as f64);
                        }
                        scores[ki] = dot;
                        if dot > mx { mx = dot; }
                    }
                    let mut denom = 0.0f64;
                    for s in &mut scores {
                        *s = (*s - mx).exp();
                        denom += *s;
                    }
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for ki in 0..=qi {
                            acc += (scores[ki] / denom) * (v_f32[(ki * nkv + kvh) * hd + d] as f64);
                        }
                        let g = got[(qi * nh + h) * hd + d];
                        assert!(g.is_finite(), "non-finite output at hd={hd} outlier={outlier} qi={qi} h={h} d={d}: {g}");
                        max_ref = max_ref.max(acc.abs());
                        max_abs = max_abs.max((g as f64 - acc).abs());
                    }
                }
            }
            let rel = max_abs / max_ref.max(1.0);
            eprintln!("attn_prefill_{hd} outlier={outlier}: max_abs={max_abs:.6e}, rel={rel:.6e} (max_ref={max_ref:.3})");
            assert!(rel < 2e-3, "precision drift too high for hd={hd} outlier={outlier}: max_abs={max_abs}, rel={rel}");
        }
        Ok(())
    }
}

/// Ranges of every live `CudaSharedHost`: portable pinned memory, so every device's `htod` may DMA from it directly.
static SHARED_HOST: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

struct CudaWeights(PinnedHostSlice<u8>, usize);
impl crate::backend::PinnedWeights for CudaWeights {
    fn bytes(&self) -> &[u8] { self.0.as_slice().expect("pinned weights") }
}
impl Drop for CudaWeights {
    fn drop(&mut self) { SHARED_HOST.lock().unwrap().retain(|&(p, _)| p != self.1); }
}

struct CudaSharedHost(PinnedHostSlice<f32>, usize);

impl crate::backend::SharedHost for CudaSharedHost {
    fn f32s(&mut self) -> &mut [f32] { self.0.as_mut_slice().expect("pinned host slice") }
}

impl Drop for CudaSharedHost {
    fn drop(&mut self) { SHARED_HOST.lock().unwrap().retain(|&(p, _)| p != self.1); }
}

/// Replaces the pages `[pa, pa+len)` of a read-only file mapping with private anonymous pages holding the same bytes.
/// The copy is made in a mapping of its own and moved over the range in one `mremap`, so a thread reading the range
/// meanwhile (the CPU experts, a ring copy: the registration may run after load) sees these bytes throughout.
/// Linux only (`STRATA_MLOCK_EXPERTS` locks nothing elsewhere); false on other systems.
#[cfg(target_os = "linux")]
fn remap_anon(pa: usize, len: usize) -> bool {
    unsafe extern "C" {
        fn mmap(addr: *mut std::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut std::ffi::c_void;
        fn mremap(old: *mut std::ffi::c_void, old_len: usize, new_len: usize, flags: i32, new: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
        fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
    }
    const PROT_RW: i32 = 0x1 | 0x2;
    const MAP_PRIVATE_ANON: i32 = 0x02 | 0x20;
    const MREMAP_MAYMOVE_FIXED: i32 = 1 | 2;
    unsafe {
        let tmp = mmap(std::ptr::null_mut(), len, PROT_RW, MAP_PRIVATE_ANON, -1, 0);
        if tmp as isize == -1 { return false; }
        std::ptr::copy_nonoverlapping(pa as *const u8, tmp as *mut u8, len);
        if mremap(tmp, len, len, MREMAP_MAYMOVE_FIXED, pa as *mut _) as usize != pa {
            munmap(tmp, len);
            return false;
        }
    }
    true
}
#[cfg(not(target_os = "linux"))]
fn remap_anon(_: usize, _: usize) -> bool { false }

/// `Gpu::pin_host`, on `ctx` from whichever thread calls it (the background registration after load, `pin_host_bg`).
fn pin_file(ctx: &CudaContext, addr: usize, len: usize) -> anyhow::Result<bool> {
    const PAGE: usize = 4096;
    let (a, b) = (addr, addr + len);
    let (pa, pb) = (a.div_ceil(PAGE) * PAGE, b & !(PAGE - 1));
    if pb <= pa { return Ok(false); }
    // Claimed in `PINNING` through the registration, so two devices handed the same range cannot both register (or
    // remap) it; `PINNED_FILE`, which every `htod` reads, is locked only to look and to record.
    let mut claims = PINNING.lock().unwrap();
    while claims.iter().any(|&(s, e)| s < pb && pa < e) { claims = PINNING_DONE.wait(claims).unwrap(); }
    {
        let reg = PINNED_FILE.lock().unwrap();
        if reg.iter().any(|&(s, e)| s <= pa && pb <= e) { return Ok(true); }
        // Ranges are the whole pages inside distinct tensors, so they never partly overlap; if one ever did, leave
        // it to the ring rather than register (or remap) pages another range holds.
        if reg.iter().any(|&(s, e)| s < pb && pa < e) { return Ok(false); }
    }
    claims.push((pa, pb));
    drop(claims);
    let ok = register_file(ctx, pa, pb);
    let mut claims = PINNING.lock().unwrap();
    if matches!(ok, Ok(true)) { PINNED_FILE.lock().unwrap().push((pa, pb)); }
    claims.retain(|&r| r != (pa, pb));
    PINNING_DONE.notify_all();
    ok
}

/// The registration of `pin_file`'s pages `[pa, pb)`, which no other caller holds.
fn register_file(ctx: &CudaContext, pa: usize, pb: usize) -> anyhow::Result<bool> {
    ctx.bind_to_thread()?;
    let mut last = sys::CUresult::CUDA_SUCCESS;
    for flags in [sys::CU_MEMHOSTREGISTER_READ_ONLY | sys::CU_MEMHOSTREGISTER_PORTABLE, sys::CU_MEMHOSTREGISTER_PORTABLE] {
        last = unsafe { sys::cuMemHostRegister_v2(pa as *mut _, pb - pa, flags) };
        if last == sys::CUresult::CUDA_SUCCESS { return Ok(true); }
    }
    // The model file is a shared read-only mapping, and cards without CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_
    // SUPPORTED (GeForce) refuse to register it (CUDA_ERROR_INVALID_VALUE): swap these pages in place for private
    // anonymous ones holding the same bytes (same addresses, so every tensor slice stays valid) and pin those.
    // This costs their size in RAM; the caller hands only the experts that can stage (`pin_cold_only`). Only when
    // the model fits in RAM: else `weights::cold` would drop the anonymous pages and leave zeros behind.
    let len = pb - pa;
    if last == sys::CUresult::CUDA_ERROR_INVALID_VALUE && crate::weights::fits_ram() && remap_anon(pa, len) {
        last = unsafe { sys::cuMemHostRegister_v2(pa as *mut _, len, sys::CU_MEMHOSTREGISTER_PORTABLE) };
        if last == sys::CUresult::CUDA_SUCCESS { return Ok(true); }
    }
    crate::say!("warning: registering {} MB of expert pages failed ({last:?}); their staging goes through the ring", len >> 20);
    Ok(false)
}

/// Ranges `pin_file` is registering (start, end), and the signal that one finished.
static PINNING: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
static PINNING_DONE: std::sync::Condvar = std::sync::Condvar::new();
/// Pages of the mapped model file `pin_host` registered (start, end): portable, so every device's `htod` DMAs from
/// them, whichever `Gpu` registered them. They stay registered until the last `Gpu` drops.
static PINNED_FILE: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
/// `Gpu`s alive (`new` and `share`), so `PINNED_FILE` outlives every device that may DMA from it.
static LIVE_GPUS: AtomicUsize = AtomicUsize::new(0);

impl Drop for Gpu {
    fn drop(&mut self) {
        if *KPROF { kprof_dump(); }
        let released = self.ring.get_mut().unwrap_or_else(|e| e.into_inner()).teardown(
            |ev| {
                self.ctx.bind_to_thread()?;
                ev.synchronize()
            },
            || {
                self.ctx.bind_to_thread()?;
                let side = self.side.synchronize();
                let copy = self.copy.synchronize();
                let main = self.stream.synchronize();
                side?;
                copy?;
                main
            },
        );
        if !released {
            crate::say!("warning: retaining {} MiB CUDA upload ring on drop after unconfirmed DMA drain", RING >> 20);
        }
        let pinned = std::mem::take(&mut *self.pinned.lock().unwrap());
        if !pinned.is_empty() && self.ctx.bind_to_thread().is_ok() {
            for (p, len, kind) in pinned {
                match kind {
                    host_share::Pin::Arena(_) => host_share::release_arena(p, len),
                    host_share::Pin::Writable => { unsafe { sys::cuMemHostUnregister(p as *mut _) }; }
                }
            }
        }
        // The last `Gpu` unregisters the file pages (portable, so any context can). If its context cannot be bound
        // the ranges stay listed: they are still registered.
        // Counted under the registry's lock, which `pin_host` holds too: a `Gpu` created meanwhile either keeps the
        // count above zero or finds the ranges already gone and registers them again.
        let mut g = PINNED_FILE.lock().unwrap();
        if LIVE_GPUS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst) == 1 {
            if !g.is_empty() && self.ctx.bind_to_thread().is_ok() {
                for (p, _) in g.drain(..) { unsafe { sys::cuMemHostUnregister(p as *mut _) }; }
            }
        }
    }
}
