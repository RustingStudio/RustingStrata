//! Native Apple Silicon Metal backend (`macOS 15.0+`, `MTLResidencySet`, runtime MSL compilation).

use crate::backend::{att_gqa_min, Backend, Buf, GemvInput, GpuTensor, MoeSync, WeightUse, ATT_SPLITS, ATT_SPLITS_1};
use crate::quant::GgmlType;
use anyhow::ensure;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLSharedEvent};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub mod encode;
pub mod pipeline;
pub mod residency;
pub mod shaders;

use encode::{CommandScheduler, HandleGraphState, MetalMoeSync};
use pipeline::{CompiledPipeline, MetalConst, PipelineManager};
use residency::{MetalDevice, ResidencyManager};

#[inline]
fn to_u32(val: usize, name: &str) -> anyhow::Result<u32> {
    u32::try_from(val).map_err(|_| anyhow::anyhow!("metal: {name}={val} exceeds u32::MAX"))
}

#[inline]
fn to_i32(val: usize, name: &str) -> anyhow::Result<i32> {
    i32::try_from(val).map_err(|_| anyhow::anyhow!("metal: {name}={val} exceeds i32::MAX"))
}

mod arg_seal {
    pub trait Sealed {}
}

/// Sealed trait for audited `#[repr(C)]` Metal kernel argument structs with zero uninitialized padding.
unsafe trait ArgBytes: Copy + arg_seal::Sealed {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts((self as *const Self).cast::<u8>(), std::mem::size_of::<Self>()) }
    }
}

macro_rules! arg_struct {
    (struct $name:ident { $($field:ident : $ty:ty),* $(,)? }) => {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct $name { $($field: $ty,)* }
        impl arg_seal::Sealed for $name {}
        unsafe impl ArgBytes for $name {}
        const _: () = assert!(
            std::mem::size_of::<$name>() == 0usize $(+ std::mem::size_of::<$ty>())*,
            concat!("uninitialized padding detected in Metal argument struct ", stringify!($name))
        );
    };
}

#[derive(Default)]
struct Scratch {
    xq: Option<Buf>,
    argmax_part: Option<Buf>,
    pf_part: Option<Buf>,
    pf_step: Option<Buf>,
}

/// Native Metal GPU backend.
pub struct Metal {
    device: MetalDevice,
    name: String,
    residency: Arc<ResidencyManager>,
    pipelines: Arc<PipelineManager>,
    scheduler: Arc<CommandScheduler>,
    live_handles: Arc<AtomicUsize>,
    graph_state: HandleGraphState,
    scratch: Mutex<Scratch>,
    err_buf: Buf,
    err_ptr: usize,
    err_lock: Mutex<()>,
    iq_tab: Buf,
    moe_syncs: Mutex<Vec<Arc<MetalMoeSync>>>,
    stalled: AtomicBool,
    kv_k_mode: u32,
    kv_v_mode: u32,
    force_xq: bool,
}

fn parse_kv_mode_str(s: &str) -> u32 {
    match s {
        "q2" => 3,
        "q4" => 2,
        "q8" => 1,
        "turbo4" | "turboquant" | "4" => 4,
        "turbo3" | "3" => 5,
        "turbo2" | "2" => 6,
        _ => 0,
    }
}

impl Metal {
    pub fn new(device_index: usize) -> anyhow::Result<Self> {
        Self::new_with_kv(device_index, None, None, None)
    }

    pub fn new_with_xq(device_index: usize, force_xq: bool) -> anyhow::Result<Self> {
        Self::new_with_kv(device_index, Some(force_xq), None, None)
    }

    pub fn new_with_kv(
        device_index: usize,
        force_xq: Option<bool>,
        kv_k: Option<&str>,
        kv_v: Option<&str>,
    ) -> anyhow::Result<Self> {
        ensure!(device_index == 0, "metal: device index {device_index} invalid on Apple Silicon (only device 0)");
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| anyhow::anyhow!("Metal init: no Metal device available"))?;
        ensure!(
            device.hasUnifiedMemory(),
            "Metal init: device '{}' does not report unified memory",
            device.name()
        );
        let name = device.name().to_string();
        let residency = ResidencyManager::new(device.clone())?;
        let pipelines = Arc::new(PipelineManager::new(device.clone()));
        let scheduler = Arc::new(CommandScheduler::new(&device, residency.clone())?);
        let force_xq = force_xq.unwrap_or_else(|| std::env::var("STRATA_METAL_XQ").ok().as_deref() == Some("1"));
        let kv_k_mode = kv_k.map(parse_kv_mode_str).unwrap_or_else(crate::cuda::kv_k_mode);
        let kv_v_mode = kv_v.map(parse_kv_mode_str).unwrap_or_else(crate::cuda::kv_v_mode);
        let (err_buf, err_raw) = residency.alloc_raw_retained(16)?;
        unsafe { std::ptr::write_bytes(err_raw, 0, 16); }
        let (tab_bytes, _) = crate::vulkan::iq_tables();
        let (iq_tab, tab_raw) = residency.alloc_raw_retained(tab_bytes.len())?;
        unsafe { std::ptr::copy_nonoverlapping(tab_bytes.as_ptr(), tab_raw, tab_bytes.len()); }
        crate::say!(
            "metal device 0: {} (unified memory, recommendedWorkingSet {} MiB, maxBuffer {} MiB, maxThreadgroupMem {} B)",
            name,
            device.recommendedMaxWorkingSetSize() >> 20,
            device.maxBufferLength() >> 20,
            device.maxThreadgroupMemoryLength()
        );
        let graph_state = HandleGraphState::new(residency.graph_epoch());
        scheduler.register_handle(graph_state.handle_id());
        Ok(Self {
            device: MetalDevice(device),
            name,
            residency,
            pipelines,
            scheduler,
            live_handles: Arc::new(AtomicUsize::new(1)),
            graph_state,
            scratch: Mutex::new(Scratch::default()),
            err_buf,
            err_ptr: err_raw as usize,
            err_lock: Mutex::new(()),
            iq_tab,
            moe_syncs: Mutex::new(Vec::new()),
            stalled: AtomicBool::new(false),
            kv_k_mode,
            kv_v_mode,
            force_xq,
        })
    }

    fn find_moe_sync(&self, mb: u64) -> Option<Arc<MetalMoeSync>> {
        let mut syncs = self.moe_syncs.lock().unwrap();
        syncs.retain(|s| !s.is_detached());
        syncs.iter().find(|s| s.contains(mb)).cloned()
    }

    /// Expose device metadata for diagnostics and benchmarks.
    pub fn device_info(&self) -> (String, u64, bool, u64, usize, usize) {
        (
            self.name.clone(),
            self.device.0.registryID(),
            self.device.0.hasUnifiedMemory(),
            self.device.0.recommendedMaxWorkingSetSize(),
            self.device.0.maxBufferLength() as usize,
            self.device.0.maxThreadgroupMemoryLength() as usize,
        )
    }

    pub fn current_allocated_size(&self) -> usize {
        self.device.0.currentAllocatedSize()
    }

    pub fn active_buffer_count(&self) -> usize {
        self.residency.active_count()
    }

    pub fn retired_buffer_count(&self) -> usize {
        self.residency.retired_count()
    }

    pub fn compile_library(&self, lib_name: &'static str, source: &str) -> anyhow::Result<std::time::Duration> {
        self.pipelines.ensure_library(lib_name, source)
    }

    pub fn compile_library_opts(&self, lib_name: &'static str, source: &str, fast_math: bool) -> anyhow::Result<std::time::Duration> {
        self.pipelines.ensure_library_opts(lib_name, source, fast_math)
    }

    fn check_and_reset_err(&self) {
        let _guard = self.err_lock.lock().unwrap();
        unsafe {
            let p = self.err_ptr as *mut u32;
            if std::ptr::read_volatile(p) != 0 {
                self.stalled.store(true, Ordering::Release);
            }
            std::ptr::write_volatile(p, 0);
            std::ptr::write_volatile(p.add(1), 0);
            std::ptr::write_volatile(p.add(2), 0);
        }
    }

    fn ensure_builtin(&self, lib_name: &'static str) -> anyhow::Result<()> {
        match lib_name {
            "deq" => { self.pipelines.ensure_library_opts("deq", shaders::DEQ_MSL, true)?; }
            "gemv" => { self.pipelines.ensure_library_opts("gemv", shaders::GEMV_MSL, true)?; }
            "gemm" => { self.pipelines.ensure_library_opts("gemm", shaders::GEMM_MSL, true)?; }
            "ops" => { self.pipelines.ensure_library_opts("ops", shaders::OPS_MSL, false)?; }
            "attn" => { self.pipelines.ensure_library_opts("attn", shaders::ATTN_MSL, false)?; }
            "attn_dec" => { self.pipelines.ensure_library_opts("attn_dec", shaders::ATTN_MSL, true)?; }
            "hc_ple" => { self.pipelines.ensure_library_opts("hc_ple", shaders::HC_PLE_MSL, false)?; }
            "deltanet" => { self.pipelines.ensure_library_opts("deltanet", shaders::DELTANET_MSL, false)?; }
            "moe" => { self.pipelines.ensure_library_opts("moe", shaders::MOE_MSL, false)?; }
            "qsa" => { self.pipelines.ensure_library_opts("qsa", shaders::QSA_MSL, false)?; }
            "nemo" => { self.pipelines.ensure_library_opts("nemo", shaders::NEMO_MSL, false)?; }
            _ => anyhow::bail!("metal: unknown builtin shader library '{lib_name}'"),
        }
        Ok(())
    }

    fn dispatch_builtin(
        &self,
        lib_name: &'static str,
        func_name: &str,
        constants: &[MetalConst],
        args: &[u8],
        grid: [usize; 3],
        threads: [usize; 3],
        dynamic_smem: usize,
    ) -> anyhow::Result<()> {
        self.ensure_builtin(lib_name)?;
        self.dispatch_bytes(lib_name, func_name, constants, args, grid, threads, dynamic_smem)
    }

    /// Allocate or reuse a per-handle scratch buffer and return `(gpu_addr, live_buf_lease)`.
    /// Callers MUST keep the returned `Buf` lease alive until after all dispatches referencing
    /// `gpu_addr` have been encoded so concurrent scratch replacement cannot retire it prematurely.
    fn scratch_alloc(&self, pick: impl FnOnce(&mut Scratch) -> &mut Option<Buf>, bytes: usize) -> anyhow::Result<(u64, Buf)> {
        let _exec = self.graph_state.lock_exec();
        let need = bytes.max(16);
        let (addr, lease, old_buf) = {
            let mut sc = self.scratch.lock().unwrap();
            let slot = pick(&mut sc);
            let mut old_buf = None;
            if slot.as_ref().is_none_or(|b| b.len() < need) {
                let new_buf = self.residency.alloc_shared(need)?;
                old_buf = slot.replace(new_buf);
            }
            let buf = slot.as_ref().unwrap().clone();
            (buf.addr(), buf, old_buf)
        };
        if old_buf.is_some() {
            // Invalidate cached graphs BEFORE dropping the old scratch allocation so no graph can
            // ever replay a dangling GPU address.
            self.graph_state.graph_clear(self.residency.graph_epoch());
            drop(old_buf);
        }
        self.graph_state.retain_if_recording(lease.clone());
        Ok((addr, lease))
    }

    fn dispatch_copy_bytes(&self, mut src_ptr: u64, mut dst_ptr: u64, bytes: usize) -> anyhow::Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let b = bytes as u64;
        let (mode, elem_bytes, mut remaining) = if ((src_ptr | dst_ptr | b) & 15) == 0 {
            (0u32, 16u64, bytes / 16)
        } else if ((src_ptr | dst_ptr | b) & 3) == 0 {
            (1u32, 4u64, bytes / 4)
        } else {
            (2u32, 1u64, bytes)
        };
        arg_struct!(struct CopyBytesArgs {
            src_ptr: u64,
            dst_ptr: u64,
            count: u64,
            mode: u32,
            _pad: u32,
        });
        const MAX_CHUNK: usize = (u32::MAX as usize) & !255;
        while remaining > 0 {
            let chunk = remaining.min(MAX_CHUNK);
            let args = CopyBytesArgs { src_ptr, dst_ptr, count: chunk as u64, mode, _pad: 0 };
            self.dispatch_builtin("ops", "copy_bytes_op", &[], args.as_bytes(), [chunk.div_ceil(256), 1, 1], [256, 1, 1], 0)?;
            remaining -= chunk;
            if remaining > 0 {
                let advance = (chunk as u64)
                    .checked_mul(elem_bytes)
                    .ok_or_else(|| anyhow::anyhow!("metal: copy_bytes_op chunk byte offset overflow"))?;
                src_ptr = src_ptr
                    .checked_add(advance)
                    .ok_or_else(|| anyhow::anyhow!("metal: copy_bytes_op src_ptr overflow"))?;
                dst_ptr = dst_ptr
                    .checked_add(advance)
                    .ok_or_else(|| anyhow::anyhow!("metal: copy_bytes_op dst_ptr overflow"))?;
            }
        }
        Ok(())
    }

    fn quant_ty_id(ty: GgmlType) -> anyhow::Result<u32> {
        match ty {
            GgmlType::F32 => Ok(0),
            GgmlType::F16 => Ok(1),
            GgmlType::Q4_0 => Ok(2),
            GgmlType::Q4_1 => Ok(3),
            GgmlType::Q5_0 => Ok(6),
            GgmlType::Q5_1 => Ok(7),
            GgmlType::Q8_0 => Ok(8),
            GgmlType::Q2K => Ok(10),
            GgmlType::Q3K => Ok(11),
            GgmlType::Q4K => Ok(12),
            GgmlType::Q5K => Ok(13),
            GgmlType::Q6K => Ok(14),
            GgmlType::IQ2XXS => Ok(16),
            GgmlType::IQ2XS => Ok(17),
            GgmlType::IQ3XXS => Ok(18),
            GgmlType::IQ1S => Ok(19),
            GgmlType::IQ4NL => Ok(20),
            GgmlType::IQ3S => Ok(21),
            GgmlType::IQ2S => Ok(22),
            GgmlType::IQ4XS => Ok(23),
            GgmlType::IQ1M => Ok(29),
            GgmlType::BF16 => Ok(30),
            GgmlType::TQ1_0 => Ok(34),
            GgmlType::TQ2_0 => Ok(35),
            GgmlType::NVFP4 => Ok(40),
            GgmlType::Q2_0 => Ok(42),
            GgmlType::F8E4M3 => Ok(43),
            GgmlType::PTQ1_0 => Ok(143),
            GgmlType::TQ2T => Ok(144),
            GgmlType::TQK6 => Ok(145),
            GgmlType::TQK7 => Ok(146),
            _ => anyhow::bail!("metal: {} kernel is not yet implemented", ty.name()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gemvq_pair(
        &self,
        a: &GpuTensor,
        b: Option<&GpuTensor>,
        x: u64,
        x_stride: usize,
        xq: u64,
        ya: u64,
        ya_stride: usize,
        yb: u64,
        yb_stride: usize,
        nt: usize,
        silu_sc: f32,
        ids: u64,
        n_rows: Option<usize>,
    ) -> anyhow::Result<()> {
        let rows_a = n_rows.unwrap_or(a.rows);
        if nt == 0 || (rows_a == 0 && b.is_none()) {
            return Ok(());
        }
        if let Some(bm) = b {
            if a.ty != bm.ty || a.cols != bm.cols {
                self.dispatch_gemvq_pair(a, None, x, x_stride, xq, ya, ya_stride, 0, 0, nt, silu_sc, ids, n_rows)?;
                return self.dispatch_gemvq_pair(bm, None, x, x_stride, xq, yb, yb_stride, 0, 0, nt, 0.0, 0, None);
            }
        }
        let ty_id = Self::quant_ty_id(a.ty)?;
        let cols = a.cols;
        let align_req = if a.ty.float_x() { 8 } else { a.ty.block_elems().max(32) };
        ensure!(cols % align_req == 0, "metal: gemv {} cols {cols} must be a multiple of {align_req}", a.ty.name());

        arg_struct!(struct GemvArgs {
            w_ptr: u64,
            x_ptr: u64,
            xd_ptr: u64,
            y_ptr: u64,
            w2_ptr: u64,
            y2_ptr: u64,
            tab_ptr: u64,
            ids_ptr: u64,
            x_stride: u32,
            y_stride: u32,
            y2_stride: u32,
            rows: u32,
            rows2: u32,
            cols: u32,
            sc1: f32,
            sc2: f32,
            silu_sc: f32,
            phys_rows: u32,
        });

        let rows2 = b.map_or(0usize, |m| m.rows);
        let tot_rows = rows_a
            .checked_add(rows2)
            .ok_or_else(|| anyhow::anyhow!("metal: gemv tot_rows overflow"))?;
        let _ = to_u32(tot_rows, "gemv tot_rows")?;
        let w2_ptr = b.map_or(0u64, |m| m.ptr);
        let sc2 = b.map_or(1.0f32, |m| m.scale);

        let cols_u32 = to_u32(cols, "gemv cols")?;
        let x_stride_u32 = to_u32(x_stride, "gemv x_stride")?;
        let ya_stride_u32 = to_u32(ya_stride, "gemv ya_stride")?;
        let yb_stride_u32 = to_u32(yb_stride, "gemv yb_stride")?;
        let rows_a_u32 = to_u32(rows_a, "gemv rows")?;
        let rows2_u32 = to_u32(rows2, "gemv rows2")?;
        let phys_rows_u32 = to_u32(a.rows, "gemv phys_rows")?;

        let is_float = a.ty.float_x();
        let use_xq = !is_float && (xq != 0 || self.force_xq);
        let (xq_buf, _xq_lease) = if !is_float && xq == 0 && self.force_xq {
            let need = nt
                .checked_mul(cols)
                .and_then(|v| v.checked_mul(9))
                .map(|v| v / 8)
                .ok_or_else(|| anyhow::anyhow!("metal: gemv xq scratch size overflow"))?;
            let (buf_ptr, lease) = self.scratch_alloc(|s| &mut s.xq, need)?;
            self.quant_xq(x, x_stride, cols, nt, buf_ptr)?;
            self.scheduler.barrier_next(&self.graph_state);
            (buf_ptr, Some(lease))
        } else {
            (xq, None)
        };

        for t0 in (0..nt).step_by(4) {
            let cur_nt = 4.min(nt - t0);
            let ya_bytes = t0
                .checked_mul(ya_stride)
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| anyhow::anyhow!("metal: gemv ya byte offset overflow"))?;
            let ya_off = ya
                .checked_add(ya_bytes as u64)
                .ok_or_else(|| anyhow::anyhow!("metal: gemv ya pointer overflow"))?;
            let yb_off = if rows2 > 0 {
                let yb_bytes = t0
                    .checked_mul(yb_stride)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| anyhow::anyhow!("metal: gemv yb byte offset overflow"))?;
                yb.checked_add(yb_bytes as u64)
                    .ok_or_else(|| anyhow::anyhow!("metal: gemv yb pointer overflow"))?
            } else {
                0
            };
            if use_xq {
                let x_data_bytes = t0
                    .checked_mul(cols)
                    .ok_or_else(|| anyhow::anyhow!("metal: gemv xq data byte offset overflow"))?;
                let x_data = xq_buf
                    .checked_add(x_data_bytes as u64)
                    .ok_or_else(|| anyhow::anyhow!("metal: gemv xq data pointer overflow"))?;
                let x_scales_bytes = nt
                    .checked_mul(cols)
                    .and_then(|base| {
                        t0.checked_mul(cols / 32)
                            .and_then(|v| v.checked_mul(4))
                            .and_then(|off| base.checked_add(off))
                    })
                    .ok_or_else(|| anyhow::anyhow!("metal: gemv xq scale byte offset overflow"))?;
                let x_scales = xq_buf
                    .checked_add(x_scales_bytes as u64)
                    .ok_or_else(|| anyhow::anyhow!("metal: gemv xq scale pointer overflow"))?;
                let args = GemvArgs {
                    w_ptr: a.ptr,
                    x_ptr: x_data,
                    xd_ptr: x_scales,
                    y_ptr: ya_off,
                    w2_ptr,
                    y2_ptr: yb_off,
                    tab_ptr: self.iq_tab.addr(),
                    ids_ptr: ids,
                    x_stride: cols_u32,
                    y_stride: ya_stride_u32,
                    y2_stride: yb_stride_u32,
                    rows: rows_a_u32,
                    rows2: rows2_u32,
                    cols: cols_u32,
                    sc1: a.scale,
                    sc2,
                    silu_sc,
                    phys_rows: phys_rows_u32,
                };
                self.dispatch_builtin(
                    "gemv",
                    "gemv_q_xq",
                    &[MetalConst::U32(0, ty_id), MetalConst::U32(1, cur_nt as u32)],
                    args.as_bytes(),
                    [tot_rows.div_ceil(4), 1, 1],
                    [128, 1, 1],
                    0,
                )?;
            } else {
                let use_split_k = ids == 0
                    && cur_nt == 1
                    && tot_rows <= 512
                    && cols >= 2048
                    && matches!(
                        a.ty,
                        GgmlType::Q8_0
                            | GgmlType::Q4K
                            | GgmlType::Q5K
                            | GgmlType::Q6K
                            | GgmlType::F32
                            | GgmlType::F16
                            | GgmlType::BF16
                    );
                let x_bytes = t0
                    .checked_mul(x_stride)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or_else(|| anyhow::anyhow!("metal: gemv x byte offset overflow"))?;
                let x_off = x
                    .checked_add(x_bytes as u64)
                    .ok_or_else(|| anyhow::anyhow!("metal: gemv x pointer overflow"))?;
                let args = GemvArgs {
                    w_ptr: a.ptr,
                    x_ptr: x_off,
                    xd_ptr: 0,
                    y_ptr: ya_off,
                    w2_ptr,
                    y2_ptr: yb_off,
                    tab_ptr: self.iq_tab.addr(),
                    ids_ptr: ids,
                    x_stride: x_stride_u32,
                    y_stride: ya_stride_u32,
                    y2_stride: yb_stride_u32,
                    rows: rows_a_u32,
                    rows2: rows2_u32,
                    cols: cols_u32,
                    sc1: a.scale,
                    sc2,
                    silu_sc,
                    phys_rows: phys_rows_u32,
                };
                if use_split_k {
                    self.dispatch_builtin(
                        "gemv",
                        "gemv_q_f32_sk",
                        &[MetalConst::U32(0, ty_id)],
                        args.as_bytes(),
                        [tot_rows, 1, 1],
                        [128, 1, 1],
                        0,
                    )?;
                } else {
                    let rows_per_sg: usize = if cur_nt > 1 {
                        if a.ty == GgmlType::Q8_0 && tot_rows >= 256 { 2 } else { 1 }
                    } else if tot_rows >= 4096 {
                        4
                    } else if tot_rows >= 128 {
                        2
                    } else {
                        1
                    };
                    let func = if is_float { "gemv_f" } else { "gemv_q_f32" };
                    self.dispatch_builtin(
                        "gemv",
                        func,
                        &[
                            MetalConst::U32(0, ty_id),
                            MetalConst::U32(1, cur_nt as u32),
                            MetalConst::U32(2, rows_per_sg as u32),
                        ],
                        args.as_bytes(),
                        [tot_rows.div_ceil(4 * rows_per_sg), 1, 1],
                        [128, 1, 1],
                        0,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn dispatch_rms_norm_full(
        &self,
        x: u64,
        x_stride: usize,
        w: u64,
        out: u64,
        out_stride: usize,
        n: usize,
        rows: usize,
        eps: f32,
        xq: u64,
        res: u64,
    ) -> anyhow::Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (fused_xq, fallback_flat_xq) = if xq != 0 && n % 32 != 0 {
            let total = rows.checked_mul(n).ok_or_else(|| anyhow::anyhow!("metal: rms_norm_q total overflow"))?;
            if total % 32 == 0 && out_stride == n {
                let _ = to_u32(total, "rms_norm_q flattened quant_xq total")?;
                (0u64, Some(total))
            } else {
                ensure!(n % 32 == 0, "metal: rms_norm_q with xq requires n % 32 == 0 (got n={n}, rows={rows})");
                (xq, None)
            }
        } else {
            (xq, None)
        };
        let x_stride_u32 = to_u32(x_stride, "rms_norm x_stride")?;
        let out_stride_u32 = to_u32(out_stride, "rms_norm out_stride")?;
        let n_u32 = to_u32(n, "rms_norm n")?;
        arg_struct!(struct RmsNormArgs {
            x_ptr: u64,
            w_ptr: u64,
            o_ptr: u64,
            q_ptr: u64,
            res_ptr: u64,
            step_ptr: u64,
            v_ptr: u64,
            kc_ptr: u64,
            vc_ptr: u64,
            kvt_ptr: u64,
            x_stride: u32,
            out_stride: u32,
            n: u32,
            per: u32,
            n_rot: u32,
            eps: f32,
            ts_hi: f32,
            ts_lo: f32,
        });
        let args = RmsNormArgs {
            x_ptr: x,
            w_ptr: w,
            o_ptr: out,
            q_ptr: fused_xq,
            res_ptr: res,
            step_ptr: 0,
            v_ptr: 0,
            kc_ptr: 0,
            vc_ptr: 0,
            kvt_ptr: 0,
            x_stride: x_stride_u32,
            out_stride: out_stride_u32,
            n: n_u32,
            per: 1,
            n_rot: 0,
            eps,
            ts_hi: 0.0,
            ts_lo: 0.0,
        };
        self.dispatch_builtin("ops", "rms_norm_q", &[], args.as_bytes(), [rows, 1, 1], [256, 1, 1], 0)?;
        if let Some(total) = fallback_flat_xq {
            self.scheduler.barrier_next(&self.graph_state);
            self.quant_xq(out, total, total, 1, xq)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_rms_norm_rope_kv(
        &self,
        x: u64,
        x_stride: usize,
        w: u64,
        out: u64,
        n: usize,
        rows: usize,
        eps: f32,
        per: usize,
        n_rot: usize,
        step: u64,
        base: f32,
        v: u64,
        kc: u64,
        vc: u64,
        kvt: u64,
    ) -> anyhow::Result<()> {
        ensure!(per > 0, "metal: rms_norm_rope requires per > 0");
        ensure!(n_rot % 2 == 0, "metal: rms_norm_rope requires even n_rot (got {n_rot})");
        ensure!(n_rot <= n, "metal: rms_norm_rope requires n_rot <= n (got n_rot={n_rot}, n={n})");
        if rows == 0 {
            return Ok(());
        }
        let has_kv = kc != 0 || (kvt != 0 && v != 0);
        if has_kv {
            let qkv = self.kv_k_mode > 0 || self.kv_v_mode > 0;
            let turbo = self.kv_k_mode >= 4 || self.kv_v_mode >= 4;
            ensure!(!qkv || n % 32 == 0, "metal: quantized KV cache requires head_dim % 32 == 0 (got {n})");
            ensure!(!turbo || (n % 128 == 0 && n <= 512), "metal: turbo KV cache requires head_dim % 128 == 0 and <= 512 (got {n})");
        }
        let ts = if n_rot > 0 { (f64::from(base)).powf(-2.0 / n_rot as f64) } else { 1.0 };
        let (ts_hi, ts_lo) = split_f64(ts);
        arg_struct!(struct RmsNormRopeArgs {
            x_ptr: u64, w_ptr: u64, o_ptr: u64, q_ptr: u64, res_ptr: u64, step_ptr: u64,
            v_ptr: u64, kc_ptr: u64, vc_ptr: u64, kvt_ptr: u64, x_stride: u32, out_stride: u32, n: u32,
            per: u32, n_rot: u32, eps: f32, ts_hi: f32, ts_lo: f32,
        });
        let n_u32 = to_u32(n, "rms_norm_rope n")?;
        let args = RmsNormRopeArgs {
            x_ptr: x,
            w_ptr: w,
            o_ptr: out,
            q_ptr: 0,
            res_ptr: 0,
            step_ptr: step,
            v_ptr: v,
            kc_ptr: kc,
            vc_ptr: vc,
            kvt_ptr: kvt,
            x_stride: to_u32(x_stride, "rms_norm_rope x_stride")?,
            out_stride: n_u32,
            n: n_u32,
            per: to_u32(per, "rms_norm_rope per")?,
            n_rot: to_u32(n_rot, "rms_norm_rope n_rot")?,
            eps,
            ts_hi,
            ts_lo,
        };
        self.dispatch_builtin(
            "ops",
            "rms_norm_rope_kv",
            &[MetalConst::U32(1, self.kv_k_mode), MetalConst::U32(2, self.kv_v_mode)],
            args.as_bytes(),
            [rows, 1, 1],
            [256, 1, 1],
            0,
        )
    }

    fn dispatch_quant_xq_ex(
        &self,
        x: u64,
        u: u64,
        x_stride: usize,
        n: usize,
        nt: usize,
        out: u64,
    ) -> anyhow::Result<()> {
        if nt == 0 || n == 0 {
            return Ok(());
        }
        ensure!(n % 32 == 0, "metal: quant_xq n={n} must be a multiple of 32");
        let x_stride_u32 = to_u32(x_stride, "quant_xq x_stride")?;
        let n_u32 = to_u32(n, "quant_xq n")?;
        let _ = to_u32(nt, "quant_xq nt")?;
        arg_struct!(struct QuantXqArgs {
            x_ptr: u64,
            u_ptr: u64,
            out_ptr: u64,
            x_stride: u32,
            n: u32,
        });
        let args = QuantXqArgs {
            x_ptr: x,
            u_ptr: u,
            out_ptr: out,
            x_stride: x_stride_u32,
            n: n_u32,
        };
        self.dispatch_builtin("ops", "quant_xq", &[], args.as_bytes(), [n.div_ceil(256), nt, 1], [32, 1, 1], 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_attn_decode_full(
        &self,
        q: u64,
        kc: u64,
        vc: u64,
        qg: u64,
        out: u64,
        part: u64,
        step: u64,
        nh: usize,
        nkv: usize,
        hd: usize,
        scale: f32,
        gq_min: i32,
        nt: usize,
        xq: u64,
        sel: u64,
        sst: usize,
        sink: u64,
        win: usize,
        kvt: u64,
        splits: usize,
    ) -> anyhow::Result<()> {
        if nt == 0 {
            return Ok(());
        }
        ensure!(
            splits > 0 && splits <= ATT_SPLITS,
            "metal: attn_decode splits={splits} must be in 1..={ATT_SPLITS}"
        );
        ensure!(
            nkv > 0 && nh > 0 && nh % nkv == 0,
            "metal: attn_decode requires nh > 0, nkv > 0, and nh % nkv == 0 (got nh={nh}, nkv={nkv})"
        );
        ensure!(matches!(hd, 64 | 128 | 256 | 512), "metal: attn_decode hd={hd} unsupported");
        let turbo = self.kv_k_mode >= 4 || self.kv_v_mode >= 4;
        ensure!(!turbo || (hd % 128 == 0 && hd <= 512), "metal: turbo KV cache requires head_dim % 128 == 0 and <= 512 (got {hd})");
        let per = hd / 32;
        let g = [4usize, 2, 1]
            .into_iter()
            .find(|&g| (nh / nkv) % g == 0 && g * per <= 16)
            .unwrap_or(1);
        let pz = nh
            .checked_mul(splits)
            .and_then(|v| v.checked_mul(hd + 2))
            .ok_or_else(|| anyhow::anyhow!("metal: attn_decode partial stride overflow (nh={nh}, splits={splits}, hd={hd})"))?;
        let pz_u32 = to_u32(pz, "attn_decode pz")?;
        let nh_nt = nh
            .checked_mul(nt)
            .ok_or_else(|| anyhow::anyhow!("metal: attn_decode grid overflow (nh={nh}, nt={nt})"))?;
        let _ = to_u32(nh_nt, "attn_decode nh*nt")?;
        let gqa_grid = (nh / g)
            .checked_mul(nt)
            .ok_or_else(|| anyhow::anyhow!("metal: attn_decode gqa grid overflow (nh={nh}, g={g}, nt={nt})"))?;
        let _ = to_u32(gqa_grid, "attn_decode gqa_grid")?;
        let sst_u32 = to_u32(sst, "attn_decode sst")?;
        let nh_u32 = to_u32(nh, "attn_decode nh")?;
        let nkv_u32 = to_u32(nkv, "attn_decode nkv")?;
        let nt_u32 = to_u32(nt, "attn_decode nt")?;
        let win_i32 = to_i32(win, "attn_decode win")?;
        let splits_u32 = to_u32(splits, "attn_decode splits")?;

        arg_struct!(struct AttnDecodeArgs {
            q_ptr: u64,
            kc_ptr: u64,
            vc_ptr: u64,
            part_ptr: u64,
            step_ptr: u64,
            sel_ptr: u64,
            kvt_ptr: u64,
            sst: u32,
            nh: u32,
            nkv: u32,
            scale: f32,
            gq_min: i32,
            pz: u32,
            nt: u32,
            win: i32,
        });
        let dargs = AttnDecodeArgs {
            q_ptr: q,
            kc_ptr: kc,
            vc_ptr: vc,
            part_ptr: part,
            step_ptr: step,
            sel_ptr: sel,
            kvt_ptr: kvt,
            sst: sst_u32,
            nh: nh_u32,
            nkv: nkv_u32,
            scale,
            gq_min,
            pz: pz_u32,
            nt: nt_u32,
            win: win_i32,
        };
        let dec_lib = if self.kv_k_mode >= 4 { "attn" } else { "attn_dec" };

        self.batch(&mut || {
            if gq_min != 0 {
                let smem = 8 * hd * 4;
                self.dispatch_builtin(
                    dec_lib,
                    "attn_decode_op",
                    &[
                        MetalConst::U32(0, per as u32),
                        MetalConst::U32(1, 1),
                        MetalConst::Bool(2, false),
                        MetalConst::U32(3, self.kv_k_mode),
                        MetalConst::U32(4, self.kv_v_mode),
                    ],
                    dargs.as_bytes(),
                    [nh_nt, ATT_SPLITS_1, 1],
                    [256, 1, 1],
                    smem,
                )?;
            }
            if gq_min != i32::MAX {
                let smem = 8 * hd * 4;
                self.dispatch_builtin(
                    dec_lib,
                    "attn_decode_op",
                    &[
                        MetalConst::U32(0, per as u32),
                        MetalConst::U32(1, g as u32),
                        MetalConst::Bool(2, true),
                        MetalConst::U32(3, self.kv_k_mode),
                        MetalConst::U32(4, self.kv_v_mode),
                    ],
                    dargs.as_bytes(),
                    [gqa_grid, splits, 1],
                    [256, 1, 1],
                    smem,
                )?;
            }
            Ok(())
        })?;
        self.scheduler.barrier_next(&self.graph_state);

        arg_struct!(struct AttnMergeArgs {
            part_ptr: u64,
            qg_ptr: u64,
            out_ptr: u64,
            step_ptr: u64,
            xq_ptr: u64,
            sink_ptr: u64,
            hd: u32,
            ns: u32,
            ns1: u32,
            gq_min: i32,
        });
        let margs = AttnMergeArgs {
            part_ptr: part,
            qg_ptr: qg,
            out_ptr: out,
            step_ptr: step,
            xq_ptr: xq,
            sink_ptr: sink,
            hd: hd as u32,
            ns: splits_u32,
            ns1: ATT_SPLITS_1 as u32,
            gq_min,
        };
        self.dispatch_builtin(
            "attn",
            "attn_merge_op",
            &[MetalConst::U32(4, self.kv_v_mode)],
            margs.as_bytes(),
            [nh, 1, nt],
            [256, 1, 1],
            0,
        )
    }

    pub fn clear_pipeline_cache(&self) {
        self.pipelines.clear_memory_cache();
    }

    pub fn flush_binary_archive(&self) -> anyhow::Result<()> {
        self.pipelines.flush_archive()
    }

    pub fn archive_path(&self) -> &std::path::PathBuf {
        self.pipelines.archive_path()
    }

    pub fn get_pipeline(
        &self,
        lib_name: &'static str,
        func_name: &str,
        constants: &[MetalConst],
        max_tg_threads: usize,
        dynamic_smem: usize,
    ) -> anyhow::Result<(CompiledPipeline, bool)> {
        self.pipelines
            .get_or_create_pipeline(lib_name, func_name, constants, max_tg_threads, dynamic_smem)
    }

    pub fn dispatch_bytes(
        &self,
        lib_name: &'static str,
        func_name: &str,
        constants: &[MetalConst],
        args: &[u8],
        grid: [usize; 3],
        threads: [usize; 3],
        dynamic_smem: usize,
    ) -> anyhow::Result<()> {
        let tg_threads = threads[0]
            .checked_mul(threads[1])
            .and_then(|v| v.checked_mul(threads[2]))
            .ok_or_else(|| anyhow::anyhow!("metal: threadgroup size overflow: {threads:?}"))?;
        let (pipe, _) = self
            .pipelines
            .get_or_create_pipeline(lib_name, func_name, constants, tg_threads, dynamic_smem)?;
        self.scheduler.dispatch(&self.graph_state, &pipe, args, grid, threads, dynamic_smem)
    }

    pub fn dispatch_compiled(
        &self,
        pipe: &CompiledPipeline,
        args: &[u8],
        grid: [usize; 3],
        threads: [usize; 3],
        dynamic_smem: usize,
    ) -> anyhow::Result<()> {
        self.scheduler.dispatch(&self.graph_state, pipe, args, grid, threads, dynamic_smem)
    }

    pub fn sync_timed(&self) -> anyhow::Result<Option<std::time::Duration>> {
        self.scheduler.sync_timed_for_handle(self.graph_state.handle_id())
    }

    pub fn shared_event(&self) -> Retained<ProtocolObject<dyn MTLSharedEvent>> {
        self.scheduler.shared_event()
    }

    pub fn next_event_value(&self) -> u64 {
        self.scheduler.next_event_value()
    }

    pub fn commit_and_signal_event(&self, value: u64) -> anyhow::Result<()> {
        self.scheduler.commit_and_signal_event(&self.graph_state, value)
    }

    pub fn encode_wait_event(&self, value: u64) -> anyhow::Result<()> {
        self.scheduler.encode_wait_event(&self.graph_state, value)
    }

    pub fn wait_shared_event_cpu(&self, value: u64, timeout_ms: u64) -> bool {
        self.scheduler.shared_event().waitUntilSignaledValue_timeoutMS(value, timeout_ms)
    }

    pub fn signal_shared_event_cpu(&self, value: u64) {
        self.scheduler.shared_event().setSignaledValue(value);
    }
}

impl Drop for Metal {
    fn drop(&mut self) {
        // Wait for in-flight GPU work WITHOUT erasing unobserved async errors needed by sibling handles.
        self.scheduler.sync_for_drop();
        self.scheduler.unregister_handle(self.graph_state.handle_id());
        if self.live_handles.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.residency.drain_all();
            let _ = self.pipelines.flush_archive();
            if *encode::KPROF {
                encode::kprof_dump();
            }
        } else {
            self.residency.reclaim_completed();
        }
    }
}

impl Backend for Metal {
    fn name(&self) -> &'static str {
        "metal"
    }

    fn is_uma(&self) -> bool {
        true
    }

    fn device(&self) -> String {
        self.name.clone()
    }

    fn share(&self) -> anyhow::Result<Box<dyn Backend>> {
        let (err_buf, err_raw) = self.residency.alloc_raw_retained(16)?;
        unsafe { std::ptr::write_bytes(err_raw, 0, 16); }
        let (tab_bytes, _) = crate::vulkan::iq_tables();
        let (iq_tab, tab_raw) = self.residency.alloc_raw_retained(tab_bytes.len())?;
        unsafe { std::ptr::copy_nonoverlapping(tab_bytes.as_ptr(), tab_raw, tab_bytes.len()); }
        let graph_state = HandleGraphState::new(self.residency.graph_epoch());
        self.scheduler.register_handle(graph_state.handle_id());
        self.live_handles.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(Self {
            device: self.device.clone(),
            name: self.name.clone(),
            residency: self.residency.clone(),
            pipelines: self.pipelines.clone(),
            scheduler: self.scheduler.clone(),
            live_handles: self.live_handles.clone(),
            graph_state,
            scratch: Mutex::new(Scratch::default()),
            err_buf,
            err_ptr: err_raw as usize,
            err_lock: Mutex::new(()),
            iq_tab,
            moe_syncs: Mutex::new(Vec::new()),
            stalled: AtomicBool::new(false),
            kv_k_mode: self.kv_k_mode,
            kv_v_mode: self.kv_v_mode,
            force_xq: self.force_xq,
        }))
    }

    fn gemv_input(&self, ty: GgmlType) -> GemvInput {
        if self.force_xq && !ty.float_x() {
            GemvInput::Q8_32
        } else {
            GemvInput::F32
        }
    }

    fn weight_storage_type(&self, ty: GgmlType, usage: WeightUse) -> GgmlType {
        match (ty, usage) {
            (GgmlType::F16, WeightUse::Matrix | WeightUse::Embedding) => GgmlType::F16,
            (GgmlType::F16, _) => GgmlType::F32,
            _ => ty,
        }
    }

    fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
        self.residency.alloc_shared(bytes)
    }

    fn set_vram_margin(&self, bytes: usize) {
        self.residency.set_vram_margin(bytes);
    }

    fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let end = off
            .checked_add(src.len())
            .ok_or_else(|| anyhow::anyhow!("metal: htod offset overflow ({off} + {})", src.len()))?;
        ensure!(end <= dst.len(), "metal: htod range {off}..{end} exceeds dst len {}", dst.len());
        self.scheduler.with_exclusive_host_access(self.graph_state.handle_id(), || {
            let _io_guard = self.residency.host_io_lock();
            let (_keepalive, buf_off, host_base) = self.residency.active_find_ref(dst.addr(), end)?;
            let dst_ptr = host_base
                .checked_add(buf_off)
                .and_then(|v| v.checked_add(off))
                .ok_or_else(|| anyhow::anyhow!("metal: htod host pointer overflow"))? as *mut u8;
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, src.len()) };
            Ok(())
        })
    }

    fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = off
            .checked_add(dst.len())
            .ok_or_else(|| anyhow::anyhow!("metal: dtoh offset overflow ({off} + {})", dst.len()))?;
        ensure!(end <= src.len(), "metal: dtoh range {off}..{end} exceeds src len {}", src.len());
        self.scheduler.with_exclusive_host_access(self.graph_state.handle_id(), || {
            self.check_and_reset_err();
            let _io_guard = self.residency.host_io_lock();
            let (_keepalive, buf_off, host_base) = self.residency.active_find_ref(src.addr(), end)?;
            let src_ptr = host_base
                .checked_add(buf_off)
                .and_then(|v| v.checked_add(off))
                .ok_or_else(|| anyhow::anyhow!("metal: dtoh host pointer overflow"))? as *const u8;
            unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst.as_mut_ptr(), dst.len()) };
            Ok(())
        })
    }

    fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let _exec = self.graph_state.lock_exec();
        let src_end = src_off
            .checked_add(bytes)
            .ok_or_else(|| anyhow::anyhow!("metal: dtod src offset overflow ({src_off} + {bytes})"))?;
        let dst_end = dst_off
            .checked_add(bytes)
            .ok_or_else(|| anyhow::anyhow!("metal: dtod dst offset overflow ({dst_off} + {bytes})"))?;
        ensure!(src_end <= src.len(), "metal: dtod src range {src_off}..{src_end} exceeds src len {}", src.len());
        ensure!(dst_end <= dst.len(), "metal: dtod dst range {dst_off}..{dst_end} exceeds dst len {}", dst.len());
        // Validate against the underlying residency allocations before computing/dispatching raw addresses.
        let _ = self.residency.active_find_ref(src.addr(), src_end)?;
        let _ = self.residency.active_find_ref(dst.addr(), dst_end)?;

        let src_ptr = src
            .addr()
            .checked_add(src_off as u64)
            .ok_or_else(|| anyhow::anyhow!("metal: dtod src address overflow"))?;
        let dst_ptr = dst
            .addr()
            .checked_add(dst_off as u64)
            .ok_or_else(|| anyhow::anyhow!("metal: dtod dst address overflow"))?;
        if src_ptr == dst_ptr {
            return Ok(());
        }
        let b = bytes as u64;
        let src_ptr_end = src_ptr
            .checked_add(b)
            .ok_or_else(|| anyhow::anyhow!("metal: dtod src end address overflow"))?;
        let dst_ptr_end = dst_ptr
            .checked_add(b)
            .ok_or_else(|| anyhow::anyhow!("metal: dtod dst end address overflow"))?;
        // Retain both source and destination Buf owners for the full lifetime of any active recording.
        self.graph_state.retain_if_recording(src.clone());
        self.graph_state.retain_if_recording(dst.clone());
        let overlaps = src_ptr < dst_ptr_end && dst_ptr < src_ptr_end;
        if overlaps {
            // Never pass overlapping ranges to MTLBlitCommandEncoder: stage through a temporary buffer
            // using two ordered copies, preserving both steps and retaining `tmp` during graph() recording.
            let tmp = self.residency.alloc_shared(bytes)?;
            let tmp_ptr = tmp.addr();
            self.graph_state.retain_if_recording(tmp.clone());
            self.dispatch_copy_bytes(src_ptr, tmp_ptr, bytes)?;
            self.scheduler.barrier_next(&self.graph_state);
            let res = self.dispatch_copy_bytes(tmp_ptr, dst_ptr, bytes);
            drop(tmp);
            return res;
        }
        self.dispatch_copy_bytes(src_ptr, dst_ptr, bytes)
    }

    fn memset(&self, dst: &Buf) -> anyhow::Result<()> {
        let bytes = dst.len();
        if bytes == 0 {
            return Ok(());
        }
        let _exec = self.graph_state.lock_exec();
        self.graph_state.retain_if_recording(dst.clone());
        let mut dst_ptr = dst.addr();
        let b = bytes as u64;
        let (mode, elem_bytes, mut remaining) = if ((dst_ptr | b) & 15) == 0 {
            (0u32, 16u64, bytes / 16)
        } else if ((dst_ptr | b) & 3) == 0 {
            (1u32, 4u64, bytes / 4)
        } else {
            (2u32, 1u64, bytes)
        };
        arg_struct!(struct ZeroBytesArgs { dst_ptr: u64, count: u64, mode: u32, _pad: u32 });
        const MAX_CHUNK: usize = (u32::MAX as usize) & !255;
        while remaining > 0 {
            let chunk = remaining.min(MAX_CHUNK);
            let args = ZeroBytesArgs { dst_ptr, count: chunk as u64, mode, _pad: 0 };
            self.dispatch_builtin("ops", "zero_bytes_op", &[], args.as_bytes(), [chunk.div_ceil(256), 1, 1], [256, 1, 1], 0)?;
            remaining -= chunk;
            if remaining > 0 {
                let advance = (chunk as u64)
                    .checked_mul(elem_bytes)
                    .ok_or_else(|| anyhow::anyhow!("metal: zero_bytes_op chunk byte offset overflow"))?;
                dst_ptr = dst_ptr
                    .checked_add(advance)
                    .ok_or_else(|| anyhow::anyhow!("metal: zero_bytes_op dst_ptr overflow"))?;
            }
        }
        Ok(())
    }

    fn mem_info(&self) -> anyhow::Result<(usize, usize)> {
        self.residency.mem_info()
    }

    fn sync(&self) -> anyhow::Result<()> {
        self.scheduler.with_exclusive_host_access(self.graph_state.handle_id(), || {
            self.check_and_reset_err();
            Ok(())
        })
    }

    fn sync_freed(&self) -> anyhow::Result<()> {
        self.scheduler.with_exclusive_host_access(self.graph_state.handle_id(), || {
            self.check_and_reset_err();
            self.residency.reclaim_completed();
            Ok(())
        })
    }

    fn kick(&self) -> anyhow::Result<()> {
        self.scheduler.kick(&self.graph_state)
    }

    fn pin_host(&self, data: &[u8]) -> anyhow::Result<bool> {
        self.residency.pin_host(data)
    }

    fn unpin_host(&self, data: &[u8]) {
        let released = {
            // Exclude concurrent GPU encoding/replay across all handles while releasing and retiring
            // the NoCopy mapping, bumping the shared graph_epoch, and draining in-flight GPU work.
            let _gate = self.scheduler.host_access_gate_write();
            let released = self.residency.unpin_host(data);
            if released {
                self.scheduler.sync_for_drop();
                self.residency.reclaim_completed();
            }
            released
        };
        if released {
            self.graph_state.graph_clear(self.residency.graph_epoch());
        }
    }

    fn host_ptr(&self, data: &[u8]) -> Option<u64> {
        self.residency.host_ptr(data)
    }

    fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
        let bytes = words
            .max(1)
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("metal: host_mailbox byte size overflow"))?;
        let (buf, ptr) = self.residency.alloc_raw_retained(bytes)?;
        Ok((buf, ptr.cast()))
    }

    fn moe_sync_for(&self, mb_addr: u64, bytes: usize) -> Option<Arc<dyn MoeSync>> {
        let sync = Arc::new(
            MetalMoeSync::new(&self.device.0, mb_addr, bytes, self.residency.graph_epoch_arc()).ok()?,
        );
        let mut syncs = self.moe_syncs.lock().unwrap();
        syncs.retain(|s| !s.is_detached());
        syncs.push(sync.clone());
        Some(sync)
    }

    fn batch(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        self.scheduler.batch(&self.graph_state, f)
    }

    fn batch_overlaps(&self) -> bool {
        true
    }

    fn graph(&self, key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        self.scheduler.graph(&self.graph_state, key, f)
    }

    fn graph_drop(&self, key: u64) -> anyhow::Result<()> {
        self.graph_state.graph_drop(key, self.residency.graph_epoch());
        Ok(())
    }

    fn graph_clear(&self) -> anyhow::Result<()> {
        self.graph_state.graph_clear(self.residency.graph_epoch());
        Ok(())
    }

    fn mmq(&self, _ty: GgmlType) -> bool {
        false
    }

    fn int8_gemm(&self, _ty: GgmlType) -> bool {
        false
    }

    fn moe_mailbox_optional(&self) -> bool {
        true
    }

    fn has_lora_rows(&self) -> bool {
        true
    }

    fn supports_lora_rows_subset(&self) -> bool {
        true
    }

    fn lora_rows(
        &self,
        a: u64,
        b: u64,
        rank: usize,
        n: usize,
        ne: usize,
        nexp: usize,
        x: u64,
        xq: u64,
        rows: usize,
        ids: u64,
        gate: u64,
        wts: u64,
        mult: f32,
        tmp: u64,
        group: usize,
        y: u64,
    ) -> anyhow::Result<()> {
        self.lora_rows_subset(a, b, rank, n, ne, nexp, x, xq, rows, ids, gate, wts, mult, tmp, group, 0, ne, y)
    }

    fn lora_rows_subset(
        &self,
        a: u64,
        b: u64,
        rank: usize,
        n: usize,
        b_rows: usize,
        nexp: usize,
        x: u64,
        xq: u64,
        rows: usize,
        ids: u64,
        gate: u64,
        wts: u64,
        mult: f32,
        tmp: u64,
        group: usize,
        row_ids: u64,
        n_out: usize,
        y: u64,
    ) -> anyhow::Result<()> {
        ensure!(
            group > 0 && rows % group == 0,
            "metal: lora_rows requires group > 0 and rows % group == 0 (got rows={rows}, group={group})"
        );
        if rows == 0 || rank == 0 || n_out == 0 {
            return Ok(());
        }
        arg_struct!(struct LoraAArgs {
            a_ptr: u64,
            x_ptr: u64,
            xq_ptr: u64,
            ids_ptr: u64,
            gate_ptr: u64,
            tmp_ptr: u64,
            rank: u32,
            n: u32,
            nexp: u32,
            rows: u32,
        });
        let rank_u32 = to_u32(rank, "lora rank")?;
        let n_u32 = to_u32(n, "lora n")?;
        let nexp_u32 = to_u32(nexp, "lora nexp")?;
        let rows_u32 = to_u32(rows, "lora rows")?;
        let n_out_u32 = to_u32(n_out, "lora n_out")?;
        let b_rows_u32 = to_u32(b_rows, "lora b_rows")?;
        let group_u32 = to_u32(group, "lora group")?;
        let a_args = LoraAArgs {
            a_ptr: a,
            x_ptr: x,
            xq_ptr: xq,
            ids_ptr: ids,
            gate_ptr: gate,
            tmp_ptr: tmp,
            rank: rank_u32,
            n: n_u32,
            nexp: nexp_u32,
            rows: rows_u32,
        };
        self.dispatch_builtin("ops", "lora_a_op", &[], a_args.as_bytes(), [rows, rank, 1], [128, 1, 1], 0)?;
        self.scheduler.barrier_next(&self.graph_state);

        arg_struct!(struct LoraBArgs {
            b_ptr: u64,
            ids_ptr: u64,
            gate_ptr: u64,
            wts_ptr: u64,
            tmp_ptr: u64,
            y_ptr: u64,
            row_ids_ptr: u64,
            rank: u32,
            ne: u32,
            b_rows: u32,
            nexp: u32,
            group: u32,
            mult: f32,
        });
        let b_args = LoraBArgs {
            b_ptr: b,
            ids_ptr: ids,
            gate_ptr: gate,
            wts_ptr: wts,
            tmp_ptr: tmp,
            y_ptr: y,
            row_ids_ptr: row_ids,
            rank: rank_u32,
            ne: n_out_u32,
            b_rows: b_rows_u32,
            nexp: nexp_u32,
            group: group_u32,
            mult,
        };
        self.dispatch_builtin("ops", "lora_b_op", &[], b_args.as_bytes(), [rows / group, n_out.div_ceil(256), 1], [256, 1, 1], 0)
    }

    fn stalled(&self) -> bool {
        self.stalled.swap(false, Ordering::AcqRel)
    }

    fn kv_words(&self, n: usize, hd: usize) -> usize {
        crate::cuda::kv_mode_words(self.kv_k_mode, n, hd)
    }

    fn kv_words_v(&self, n: usize, hd: usize) -> usize {
        crate::cuda::kv_mode_words(self.kv_v_mode, n, hd)
    }

    fn gemm_grouped(
        &self,
        ty: GgmlType,
        rows: usize,
        cols: usize,
        tiles_dev: u64,
        tiles_host: &[u64],
        x: u64,
        x_stride: usize,
        _n_x: usize,
        xrow: u64,
        y: u64,
        y_stride: usize,
        act: i32,
    ) -> anyhow::Result<()> {
        let n_tiles = tiles_host.len() / 2;
        if rows == 0 || n_tiles == 0 {
            return Ok(());
        }
        let max_cnt = tiles_host.chunks_exact(2).map(|c| (c[1] >> 32) as usize).max().unwrap_or(0);
        if max_cnt == 0 {
            return Ok(());
        }
        let ty_id = Self::quant_ty_id(ty)?;
        let align_req = ty.block_elems().max(32);
        ensure!(cols % align_req == 0, "metal: gemm {} cols {cols} must be a multiple of {align_req}", ty.name());
        arg_struct!(struct GemmGroupedArgs {
            w_ptr: u64,
            tiles_ptr: u64,
            x_ptr: u64,
            xrow_ptr: u64,
            y_ptr: u64,
            tab_ptr: u64,
            rows: u32,
            cols: u32,
            n_m: u32,
            x_stride: u32,
            y_stride: u32,
            act: u32,
            scale: f32,
            _pad: u32,
        });
        let args = GemmGroupedArgs {
            w_ptr: 0,
            tiles_ptr: tiles_dev,
            x_ptr: x,
            xrow_ptr: xrow,
            y_ptr: y,
            tab_ptr: self.iq_tab.addr(),
            rows: to_u32(rows, "gemm_grouped rows")?,
            cols: to_u32(cols, "gemm_grouped cols")?,
            n_m: 0,
            x_stride: to_u32(x_stride, "gemm_grouped x_stride")?,
            y_stride: to_u32(y_stride, "gemm_grouped y_stride")?,
            act: (act & 3) as u32,
            scale: 1.0,
            _pad: 0,
        };
        if max_cnt <= 16 {
            self.dispatch_builtin(
                "gemm",
                "gemm_op_m16",
                &[MetalConst::U32(0, ty_id)],
                args.as_bytes(),
                [rows.div_ceil(64), n_tiles, 1],
                [128, 1, 1],
                0,
            )
        } else {
            self.dispatch_builtin(
                "gemm",
                "gemm_op_m32",
                &[MetalConst::U32(0, ty_id)],
                args.as_bytes(),
                [rows.div_ceil(64), n_tiles, max_cnt.div_ceil(32)],
                [128, 1, 1],
                0,
            )
        }
    }

    fn gemm(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, x: u64, x_stride: usize, _n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        if rows == 0 || n_tiles == 0 {
            return Ok(());
        }
        let ty_id = Self::quant_ty_id(ty)?;
        let align_req = ty.block_elems().max(32);
        ensure!(cols % align_req == 0, "metal: gemm {} cols {cols} must be a multiple of {align_req}", ty.name());
        arg_struct!(struct GemmArgs {
            w_ptr: u64,
            tiles_ptr: u64,
            x_ptr: u64,
            xrow_ptr: u64,
            y_ptr: u64,
            tab_ptr: u64,
            rows: u32,
            cols: u32,
            n_m: u32,
            x_stride: u32,
            y_stride: u32,
            act: u32,
            scale: f32,
            _pad: u32,
        });
        let args = GemmArgs {
            w_ptr: 0,
            tiles_ptr: tiles,
            x_ptr: x,
            xrow_ptr: xrow,
            y_ptr: y,
            tab_ptr: self.iq_tab.addr(),
            rows: to_u32(rows, "gemm rows")?,
            cols: to_u32(cols, "gemm cols")?,
            n_m: 0,
            x_stride: to_u32(x_stride, "gemm x_stride")?,
            y_stride: to_u32(y_stride, "gemm y_stride")?,
            act: (act & 3) as u32,
            scale: 1.0,
            _pad: 0,
        };
        self.dispatch_builtin(
            "gemm",
            "gemm_op",
            &[MetalConst::U32(0, ty_id)],
            args.as_bytes(),
            [rows.div_ceil(64), n_tiles, 2],
            [128, 1, 1],
            0,
        )
    }

    fn gemm_dense(&self, w: &GpuTensor, n: usize, x: u64, x_stride: usize, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        if n == 0 || w.rows == 0 {
            return Ok(());
        }
        let align_req = w.ty.block_elems().max(32);
        ensure!(
            w.cols % align_req == 0,
            "metal: gemm_dense {} cols {} must be a multiple of {align_req}",
            w.ty.name(),
            w.cols
        );
        let ty_id = Self::quant_ty_id(w.ty)?;
        arg_struct!(struct GemmDenseArgs {
            w_ptr: u64,
            tiles_ptr: u64,
            x_ptr: u64,
            xrow_ptr: u64,
            y_ptr: u64,
            tab_ptr: u64,
            rows: u32,
            cols: u32,
            n_m: u32,
            x_stride: u32,
            y_stride: u32,
            act: u32,
            scale: f32,
            _pad: u32,
        });
        let args = GemmDenseArgs {
            w_ptr: w.ptr,
            tiles_ptr: 0,
            x_ptr: x,
            xrow_ptr: 0,
            y_ptr: y,
            tab_ptr: self.iq_tab.addr(),
            rows: to_u32(w.rows, "gemm_dense rows")?,
            cols: to_u32(w.cols, "gemm_dense cols")?,
            n_m: to_u32(n, "gemm_dense n")?,
            x_stride: to_u32(x_stride, "gemm_dense x_stride")?,
            y_stride: to_u32(y_stride, "gemm_dense y_stride")?,
            act: (act & 3) as u32,
            scale: w.scale,
            _pad: 0,
        };
        if w.rows.div_ceil(64) * n.div_ceil(64) < 64 {
            return self.dispatch_builtin(
                "gemm",
                "gemm_op_32",
                &[MetalConst::U32(0, ty_id)],
                args.as_bytes(),
                [n.div_ceil(32), w.rows.div_ceil(32), 1],
                [128, 1, 1],
                0,
            );
        }
        self.dispatch_builtin(
            "gemm",
            "gemm_op",
            &[MetalConst::U32(0, ty_id)],
            args.as_bytes(),
            [n.div_ceil(64), w.rows.div_ceil(64), 1],
            [128, 1, 1],
            0,
        )
    }

    fn gemv(&self, w: &GpuTensor, x: u64, y: u64) -> anyhow::Result<()> {
        self.dispatch_gemvq_pair(w, None, x, w.cols, 0, y, w.rows, 0, 0, 1, 0.0, 0, None)
    }

    fn gemvn(&self, w: &GpuTensor, x: u64, x_stride: usize, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        self.dispatch_gemvq_pair(w, None, x, x_stride, 0, y, y_stride, 0, 0, nt, 0.0, 0, None)
    }

    fn gemvq(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        self.dispatch_gemvq_pair(w, None, x, x_stride, xq, y, y_stride, 0, 0, nt, 0.0, 0, None)
    }

    fn gemvq2(&self, a: &GpuTensor, b: &GpuTensor, x: u64, x_stride: usize, xq: u64, ya: u64, yb: u64, nt: usize) -> anyhow::Result<()> {
        self.dispatch_gemvq_pair(a, Some(b), x, x_stride, xq, ya, a.rows, yb, b.rows, nt, 0.0, 0, None)
    }

    fn gemvq2_silu(&self, a: &GpuTensor, b: &GpuTensor, x: u64, xq: u64, ya: u64, yb: u64, sc: f32, nt: usize) -> anyhow::Result<bool> {
        if sc == 0.0 || a.ty != b.ty || a.cols != b.cols {
            return Ok(false);
        }
        self.dispatch_gemvq_pair(a, Some(b), x, a.cols, xq, ya, a.rows, yb, b.rows, nt, sc, 0, None)?;
        Ok(true)
    }

    fn supports_gemv_rows(&self) -> bool {
        true
    }

    fn gemv_rows(&self, w: &GpuTensor, x: u64, ids: u64, n_rows: usize, y: u64) -> anyhow::Result<()> {
        self.gemv_rows_n(w, x, w.cols, 0, ids, n_rows, y, 1)
    }

    fn gemv_rows_n(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, ids: u64, n_rows: usize, y: u64, nt: usize) -> anyhow::Result<()> {
        self.dispatch_gemvq_pair(w, None, x, x_stride, xq, y, n_rows, 0, 0, nt, 0.0, ids, Some(n_rows))
    }

    fn moe_gemv(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64) -> anyhow::Result<()> {
        if rows == 0 || k == 0 {
            return Ok(());
        }
        ensure!(xg > 0 && k % xg == 0, "metal: moe_gemv k={k} must be divisible by xg={xg}");
        let ty_id = Self::quant_ty_id(ty)?;
        let align_req = ty.block_elems().max(32);
        ensure!(cols % align_req == 0, "metal: moe_gemv {} cols {cols} must be a multiple of {align_req}", ty.name());

        arg_struct!(struct MoeGemvArgs {
            w_ptr: u64,
            w_stride: u64,
            w2_off: i64,
            ids_ptr: u64,
            x_ptr: u64,
            xd_ptr: u64,
            y_ptr: u64,
            y2_off: i64,
            tab_ptr: u64,
            x_stride: u32,
            rows: u32,
            cols: u32,
            xg: u32,
        });

        let (w2_off, y2_off, z_dim) = match pair {
            Some((wo, yo)) => (wo, yo, 2usize),
            None => (0i64, 0i64, 1usize),
        };
        let x_stride_u32 = to_u32(x_stride, "moe_gemv x_stride")?;
        let rows_u32 = to_u32(rows, "moe_gemv rows")?;
        let cols_u32 = to_u32(cols, "moe_gemv cols")?;
        let xg_u32 = to_u32(xg, "moe_gemv xg")?;
        let nt_x = k / xg;
        let is_float = ty.float_x();
        let use_xq = !is_float && (xq != 0 || self.force_xq);
        let (xq_buf, _xq_lease) = if !is_float && xq == 0 && self.force_xq {
            let need = nt_x
                .checked_mul(cols)
                .and_then(|v| v.checked_mul(9))
                .map(|v| v / 8)
                .ok_or_else(|| anyhow::anyhow!("metal: moe_gemv xq scratch size overflow"))?;
            let (buf_ptr, lease) = self.scratch_alloc(|s| &mut s.xq, need)?;
            self.quant_xq(x, x_stride, cols, nt_x, buf_ptr)?;
            self.scheduler.barrier_next(&self.graph_state);
            (buf_ptr, Some(lease))
        } else {
            (xq, None)
        };

        if is_float {
            let rows_per_sg: u32 = if rows >= 256 && rows % 4 == 0 { 4 } else if rows >= 64 && rows % 2 == 0 { 2 } else { 1 };
            let args = MoeGemvArgs {
                w_ptr: w,
                w_stride: stride as u64,
                w2_off,
                ids_ptr: ids,
                x_ptr: x,
                xd_ptr: 0,
                y_ptr: y,
                y2_off,
                tab_ptr: self.iq_tab.addr(),
                x_stride: x_stride_u32,
                rows: rows_u32,
                cols: cols_u32,
                xg: xg_u32,
            };
            let tg_rows = 4 * rows_per_sg as usize;
            self.dispatch_builtin(
                "gemv",
                "moe_gemv_f",
                &[MetalConst::U32(0, ty_id), MetalConst::U32(1, 1), MetalConst::U32(2, rows_per_sg)],
                args.as_bytes(),
                [rows.div_ceil(tg_rows), k, z_dim],
                [128, 1, 1],
                0,
            )
        } else if use_xq {
            let xd_off = nt_x
                .checked_mul(cols)
                .ok_or_else(|| anyhow::anyhow!("metal: moe_gemv xq scale offset overflow"))?;
            let xd_ptr = xq_buf
                .checked_add(xd_off as u64)
                .ok_or_else(|| anyhow::anyhow!("metal: moe_gemv xq scale pointer overflow"))?;
            let args = MoeGemvArgs {
                w_ptr: w,
                w_stride: stride as u64,
                w2_off,
                ids_ptr: ids,
                x_ptr: xq_buf,
                xd_ptr,
                y_ptr: y,
                y2_off,
                tab_ptr: self.iq_tab.addr(),
                x_stride: cols_u32,
                rows: rows_u32,
                cols: cols_u32,
                xg: xg_u32,
            };
            self.dispatch_builtin(
                "gemv",
                "moe_gemv_q_xq",
                &[MetalConst::U32(0, ty_id), MetalConst::U32(1, 1), MetalConst::U32(2, 1)],
                args.as_bytes(),
                [rows.div_ceil(4), k, z_dim],
                [128, 1, 1],
                0,
            )
        } else {
            let rows_per_sg: u32 = if rows >= 256 && rows % 4 == 0 { 4 } else if rows >= 64 && rows % 2 == 0 { 2 } else { 1 };
            let args = MoeGemvArgs {
                w_ptr: w,
                w_stride: stride as u64,
                w2_off,
                ids_ptr: ids,
                x_ptr: x,
                xd_ptr: 0,
                y_ptr: y,
                y2_off,
                tab_ptr: self.iq_tab.addr(),
                x_stride: x_stride_u32,
                rows: rows_u32,
                cols: cols_u32,
                xg: xg_u32,
            };
            let tg_rows = 4 * rows_per_sg as usize;
            self.dispatch_builtin(
                "gemv",
                "moe_gemv_q_f32",
                &[MetalConst::U32(0, ty_id), MetalConst::U32(1, 1), MetalConst::U32(2, rows_per_sg)],
                args.as_bytes(),
                [rows.div_ceil(tg_rows), k, z_dim],
                [128, 1, 1],
                0,
            )
        }
    }

    fn dequant(&self, w: &GpuTensor, rows: usize, out: u64) -> anyhow::Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let ty_id = Self::quant_ty_id(w.ty)?;
        let align_req = w.ty.block_elems().max(32);
        ensure!(w.cols % align_req == 0, "metal: dequant {} cols {} must be a multiple of {align_req}", w.ty.name(), w.cols);
        arg_struct!(struct DequantArgs { w_ptr: u64, o_ptr: u64, tab_ptr: u64, cols: u32, sc: f32 });
        let args = DequantArgs { w_ptr: w.ptr, o_ptr: out, tab_ptr: self.iq_tab.addr(), cols: to_u32(w.cols, "dequant cols")?, sc: w.scale };
        self.dispatch_builtin("deq", "dequant_rows", &[MetalConst::U32(0, ty_id)], args.as_bytes(), [rows, 1, 1], [256, 1, 1], 0)
    }

    fn quant_xq(&self, x: u64, x_stride: usize, n: usize, nt: usize, out: u64) -> anyhow::Result<()> {
        self.dispatch_quant_xq_ex(x, 0, x_stride, n, nt, out)
    }

    fn rms_norm(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
        self.dispatch_rms_norm_full(x, x_stride, w, out, out_stride, n, rows, eps, 0, 0)
    }

    fn rms_norm_q(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32, xq: u64, res: u64) -> anyhow::Result<()> {
        self.dispatch_rms_norm_full(x, x_stride, w, out, out_stride, n, rows, eps, xq, res)
    }

    fn rms_norm_streams(&self, x: u64, w: u64, out: u64, n: usize, hc: usize, nt: usize, eps: f32, xq: u64) -> anyhow::Result<()> {
        if n == 0 || hc == 0 || nt == 0 {
            return Ok(());
        }
        let (fused_xq, fallback_xq) = if xq != 0 && n % 32 != 0 {
            let row_w = hc.checked_mul(n).ok_or_else(|| anyhow::anyhow!("metal: rms_norm_streams width overflow"))?;
            let total = row_w.checked_mul(nt).ok_or_else(|| anyhow::anyhow!("metal: rms_norm_streams total overflow"))?;
            if row_w % 32 == 0 {
                let _ = to_u32(row_w, "rms_norm_streams quant_xq width")?;
                (0u64, Some((row_w, nt)))
            } else if total % 32 == 0 {
                let _ = to_u32(total, "rms_norm_streams quant_xq total")?;
                (0u64, Some((total, 1)))
            } else {
                ensure!(n % 32 == 0, "metal: rms_norm_streams with xq requires n % 32 == 0 (got n={n}, hc={hc}, nt={nt})");
                (xq, None)
            }
        } else {
            (xq, None)
        };
        arg_struct!(struct RmsNormStreamsArgs {
            x_ptr: u64,
            w_ptr: u64,
            o_ptr: u64,
            q_ptr: u64,
            n: u32,
            hc: u32,
            nt: u32,
            eps: f32,
        });
        let args = RmsNormStreamsArgs {
            x_ptr: x,
            w_ptr: w,
            o_ptr: out,
            q_ptr: fused_xq,
            n: to_u32(n, "rms_norm_streams n")?,
            hc: to_u32(hc, "rms_norm_streams hc")?,
            nt: to_u32(nt, "rms_norm_streams nt")?,
            eps,
        };
        self.dispatch_builtin("hc_ple", "rms_norm_streams_op", &[], args.as_bytes(), [hc, nt, 1], [256, 1, 1], 0)?;
        if let Some((q_n, q_nt)) = fallback_xq {
            self.scheduler.barrier_next(&self.graph_state);
            self.quant_xq(out, q_n, q_n, q_nt, xq)?;
        }
        Ok(())
    }

    fn argmax_rows(&self, x: u64, n: usize, rows: usize, out: u64) -> anyhow::Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let n_u32 = to_u32(n, "argmax_rows n")?;
        ensure!(n <= i32::MAX as usize, "metal: argmax_rows n={n} exceeds i32::MAX");
        const PARTS: usize = 64;
        let part_bytes = rows
            .checked_mul(PARTS)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| anyhow::anyhow!("metal: argmax_rows scratch size overflow (rows={rows})"))?;
        let (part_ptr, _part_lease) = self.scratch_alloc(|s| &mut s.argmax_part, part_bytes)?;
        arg_struct!(struct ArgmaxArgs { x_ptr: u64, part_ptr: u64, o_ptr: u64, n: u32, _pad: u32 });
        let args = ArgmaxArgs { x_ptr: x, part_ptr, o_ptr: out, n: n_u32, _pad: 0 };
        self.dispatch_builtin("ops", "argmax_rows_op", &[MetalConst::Bool(0, false)], args.as_bytes(), [PARTS, rows, 1], [256, 1, 1], 0)?;
        self.scheduler.barrier_next(&self.graph_state);
        self.dispatch_builtin("ops", "argmax_rows_op", &[MetalConst::Bool(0, true)], args.as_bytes(), [rows, 1, 1], [256, 1, 1], 0)
    }

    fn l2_norm(&self, x: u64, n: usize, per: usize, stride: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
        if rows == 0 {
            return Ok(());
        }
        arg_struct!(struct L2NormArgs { x_ptr: u64, n: u32, per: u32, stride: u32, eps: f32 });
        let args = L2NormArgs {
            x_ptr: x,
            n: to_u32(n, "l2_norm n")?,
            per: to_u32(per, "l2_norm per")?,
            stride: to_u32(stride, "l2_norm stride")?,
            eps,
        };
        self.dispatch_builtin("ops", "l2_norm", &[], args.as_bytes(), [rows, 1, 1], [128, 1, 1], 0)
    }

    fn rope_pairs(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, step: u64, base: f32, lo: usize, hi: usize) -> anyhow::Result<()> {
        ensure!(n_rot % 2 == 0, "metal: rope_pairs requires even n_rot (got {n_rot})");
        let half = n_rot / 2;
        ensure!(hi <= half, "metal: rope_pairs hi={hi} exceeds n_rot/2={half}");
        ensure!(
            n_rot <= stride && half.checked_add(hi).is_some_and(|end| end <= stride),
            "metal: rope_pairs n_rot={n_rot} (n_rot/2+hi={}) exceeds stride={stride}",
            half.saturating_add(hi)
        );
        ensure!(per > 0 && heads % per == 0, "metal: rope_pairs requires per > 0 and heads % per == 0 (got heads={heads}, per={per})");
        if heads == 0 || lo >= hi {
            return Ok(());
        }
        let ts = (f64::from(base)).powf(-2.0 / n_rot as f64);
        let (ts_hi, ts_lo) = split_f64(ts);
        arg_struct!(struct RopeArgs {
            x_ptr: u64,
            step_ptr: u64,
            stride: u32,
            per: u32,
            n_rot: u32,
            lo: u32,
            hi: u32,
            ts_hi: f32,
            ts_lo: f32,
            _pad: u32,
        });
        let args = RopeArgs {
            x_ptr: x,
            step_ptr: step,
            stride: to_u32(stride, "rope_pairs stride")?,
            per: to_u32(per, "rope_pairs per")?,
            n_rot: to_u32(n_rot, "rope_pairs n_rot")?,
            lo: to_u32(lo, "rope_pairs lo")?,
            hi: to_u32(hi, "rope_pairs hi")?,
            ts_hi,
            ts_lo,
            _pad: 0,
        };
        self.dispatch_builtin("ops", "rope_pairs", &[], args.as_bytes(), [heads / per, 1, 1], [64, 1, 1], 0)
    }

    fn rms_norm_rope(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32) -> anyhow::Result<()> {
        self.dispatch_rms_norm_rope_kv(x, x_stride, w, out, n, rows, eps, per, n_rot, step, base, 0, 0, 0, 0)
    }

    fn rms_norm_rope_kv(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64) -> anyhow::Result<()> {
        self.dispatch_rms_norm_rope_kv(x, x_stride, w, out, n, rows, eps, per, n_rot, step, base, v, kc, vc, 0)
    }

    fn kv_rows(&self) -> bool {
        true
    }

    fn rms_norm_rope_qk_rows(&self, q: u64, q_stride: usize, qw: u64, qo: u64, nh: usize, k: u64, kw: u64, ko: u64, nkv: usize, hd: usize, eps: f32, n_rot: usize, step: u64, base: f32, v: u64, kvt: u64, nt: usize) -> anyhow::Result<()> {
        let q_rows = nt.checked_mul(nh).ok_or_else(|| anyhow::anyhow!("metal: rms_norm_rope_qk_rows q rows overflow"))?;
        let k_rows = nt.checked_mul(nkv).ok_or_else(|| anyhow::anyhow!("metal: rms_norm_rope_qk_rows k rows overflow"))?;
        self.dispatch_rms_norm_rope_kv(q, q_stride, qw, qo, hd, q_rows, eps, nh, n_rot, step, base, 0, 0, 0, kvt)?;
        self.dispatch_rms_norm_rope_kv(k, hd, kw, ko, hd, k_rows, eps, nkv, n_rot, step, base, v, 0, 0, kvt)
    }

    fn attn_rows(&self, q: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, nt: usize, sink: u64, win: usize, kvt: u64, splits: usize) -> anyhow::Result<()> {
        self.dispatch_attn_decode_full(q, 0, 0, qg, out, part, step, nh, nkv, hd, scale, 0, nt, 0, 0, 0, sink, win, kvt, splits)
    }

    fn add(&self, x: u64, y: u64, n: usize) -> anyhow::Result<()> {
        if n == 0 { return Ok(()); }
        arg_struct!(struct VecAddArgs { a_ptr: u64, b_ptr: u64, n: u32, _pad: u32 });
        let args = VecAddArgs { a_ptr: x, b_ptr: y, n: to_u32(n, "add n")?, _pad: 0 };
        self.dispatch_builtin("ops", "vec_add", &[], args.as_bytes(), [n.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn swiglu(&self, g: u64, u: u64, n: usize) -> anyhow::Result<()> {
        if n == 0 { return Ok(()); }
        arg_struct!(struct VecSwigluArgs { a_ptr: u64, b_ptr: u64, n: u32, _pad: u32 });
        let args = VecSwigluArgs { a_ptr: g, b_ptr: u, n: to_u32(n, "swiglu n")?, _pad: 0 };
        self.dispatch_builtin("ops", "vec_swiglu", &[], args.as_bytes(), [n.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn geglu(&self, g: u64, gs: usize, u: u64, us: usize, n: usize, rows: usize) -> anyhow::Result<()> {
        if n == 0 || rows == 0 { return Ok(()); }
        arg_struct!(struct GegluArgs { g_ptr: u64, u_ptr: u64, gs: u32, us: u32, n: u32, rows: u32 });
        let args = GegluArgs {
            g_ptr: g,
            u_ptr: u,
            gs: to_u32(gs, "geglu gs")?,
            us: to_u32(us, "geglu us")?,
            n: to_u32(n, "geglu n")?,
            rows: to_u32(rows, "geglu rows")?,
        };
        self.dispatch_builtin("ops", "geglu_op", &[], args.as_bytes(), [n.div_ceil(256), rows, 1], [256, 1, 1], 0)
    }

    fn relu_sqr(&self, x: u64, n: usize, lim: f32) -> anyhow::Result<()> {
        if n == 0 { return Ok(()); }
        arg_struct!(struct ReluSqrArgs { x_ptr: u64, n: u32, lim: f32 });
        let args = ReluSqrArgs { x_ptr: x, n: to_u32(n, "relu_sqr n")?, lim };
        self.dispatch_builtin("ops", "relu_sqr_op", &[], args.as_bytes(), [n.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn nemo_read(&self, x: u64, w: u64, norm: u64, o: u64, n: usize, eps: f32) -> anyhow::Result<()> {
        self.nemo_read_rows(x, w, norm, o, n, eps, 1)
    }

    fn nemo_read_rows(&self, x: u64, w: u64, norm: u64, o: u64, n: usize, eps: f32, rows: usize) -> anyhow::Result<()> {
        if n == 0 || rows == 0 { return Ok(()); }
        arg_struct!(struct NemoReadArgs { x_ptr: u64, w_ptr: u64, norm_ptr: u64, o_ptr: u64, n: u32, eps: f32 });
        let args = NemoReadArgs { x_ptr: x, w_ptr: w, norm_ptr: norm, o_ptr: o, n: to_u32(n, "nemo_read n")?, eps };
        self.dispatch_builtin("nemo", "nemo_read_op", &[], args.as_bytes(), [rows, 1, 1], [256, 1, 1], 0)
    }

    fn nemo_write(&self, x: u64, mix: u64, wr: u64, u: u64, n: usize) -> anyhow::Result<()> {
        self.nemo_write_rows(x, mix, wr, u, n, 1)
    }

    fn nemo_write_rows(&self, x: u64, mix: u64, wr: u64, u: u64, n: usize, rows: usize) -> anyhow::Result<()> {
        if n == 0 || rows == 0 { return Ok(()); }
        arg_struct!(struct NemoWriteArgs { x_ptr: u64, mix_ptr: u64, wr_ptr: u64, u_ptr: u64, n: u32, _pad: u32 });
        let args = NemoWriteArgs { x_ptr: x, mix_ptr: mix, wr_ptr: wr, u_ptr: u, n: to_u32(n, "nemo_write n")?, _pad: 0 };
        self.dispatch_builtin("nemo", "nemo_write_op", &[], args.as_bytes(), [n.div_ceil(256), rows, 1], [256, 1, 1], 0)
    }

    fn nemo_kv(&self, k: u64, v: u64, ik: u64, nw: u64, nb: u64, kc: u64, vc: u64, ic: u64, pos: usize, hd: usize, id: usize, eps: f32) -> anyhow::Result<()> {
        anyhow::ensure!(id <= 256 && id > 0, "metal: nemo_kv id={id} must be in 1..=256");
        arg_struct!(struct NemoKvArgs {
            k_ptr: u64, v_ptr: u64, ik_ptr: u64, nw_ptr: u64, nb_ptr: u64,
            kc_ptr: u64, vc_ptr: u64, ic_ptr: u64,
            pos: u32, hd: u32, id: u32, eps: f32,
        });
        let args = NemoKvArgs {
            k_ptr: k, v_ptr: v, ik_ptr: ik, nw_ptr: nw, nb_ptr: nb,
            kc_ptr: kc, vc_ptr: vc, ic_ptr: ic,
            pos: to_u32(pos, "nemo_kv pos")?, hd: to_u32(hd, "nemo_kv hd")?, id: to_u32(id, "nemo_kv id")?, eps,
        };
        self.dispatch_builtin("nemo", "nemo_kv_op", &[], args.as_bytes(), [1, 1, 1], [256, 1, 1], 0)
    }

    fn nemo_attn(&self, q: u64, kc: u64, vc: u64, o: u64, n: usize, hd: usize, nh: usize, scale: f32) -> anyhow::Result<()> {
        if n == 0 || nh == 0 { return Ok(()); }
        self.nemo_attn_chunk(q, kc, vc, o, n - 1, 1, nh, hd, scale)
    }

    fn nemo_attn_chunk(&self, q: u64, kc: u64, vc: u64, o: u64, p0: usize, nt: usize, nh: usize, hd: usize, scale: f32) -> anyhow::Result<()> {
        if nt == 0 || nh == 0 { return Ok(()); }
        anyhow::ensure!(hd <= 256, "metal: nemo_attn_chunk hd={hd} > 256");
        arg_struct!(struct NemoAttnArgs {
            q_ptr: u64, kc_ptr: u64, vc_ptr: u64, o_ptr: u64,
            p0: u32, nh: u32, hd: u32, scale: f32,
        });
        let args = NemoAttnArgs {
            q_ptr: q, kc_ptr: kc, vc_ptr: vc, o_ptr: o,
            p0: to_u32(p0, "nemo_attn p0")?, nh: to_u32(nh, "nemo_attn nh")?, hd: to_u32(hd, "nemo_attn hd")?, scale,
        };
        self.dispatch_builtin("nemo", "nemo_attn_op", &[], args.as_bytes(), [nh, nt, 1], [256, 1, 1], 0)
    }

    fn nemo_gdp(&self, mixed: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64,
                h: usize, dk: usize, dv: usize, r: usize, scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<()> {
        if h == 0 { return Ok(()); }
        anyhow::ensure!(dk <= 128 && dv <= 64 && r <= 3, "metal: nemo_gdp unsupported shape h={h} dk={dk} dv={dv} r={r}");
        arg_struct!(struct NemoGdpArgs {
            mixed_ptr: u64, al_ptr: u64, be_ptr: u64, gt_ptr: u64, dtb_ptr: u64, a_ptr: u64, norm_ptr: u64, state_ptr: u64, o_ptr: u64,
            h: u32, dk: u32, dv: u32, r: u32, scale: f32, eps: f32, dmin: f32, has_min: i32,
        });
        let args = NemoGdpArgs {
            mixed_ptr: mixed, al_ptr: al, be_ptr: be, gt_ptr: gt, dtb_ptr: dtb, a_ptr: a, norm_ptr: norm, state_ptr: s, o_ptr: o,
            h: to_u32(h, "nemo_gdp h")?, dk: to_u32(dk, "nemo_gdp dk")?, dv: to_u32(dv, "nemo_gdp dv")?, r: to_u32(r, "nemo_gdp r")?,
            scale, eps, dmin: dmin.unwrap_or(0.0), has_min: i32::from(dmin.is_some()),
        };
        self.dispatch_builtin("nemo", "nemo_gdp_op", &[], args.as_bytes(), [h, 1, 1], [64, 1, 1], 0)
    }

    fn nemo_conv_chunk(&self, qkv: u64, st: u64, w: u64, y: u64, ch: usize, nt: usize, nn: usize) -> anyhow::Result<()> {
        if ch == 0 || nt == 0 { return Ok(()); }
        arg_struct!(struct NemoConvChunkArgs { qkv_ptr: u64, st_ptr: u64, w_ptr: u64, y_ptr: u64, ch: u32, nt: u32, nn: u32, mode: u32 });
        let args = NemoConvChunkArgs {
            qkv_ptr: qkv, st_ptr: st, w_ptr: w, y_ptr: y,
            ch: to_u32(ch, "nemo_conv_chunk ch")?, nt: to_u32(nt, "nemo_conv_chunk nt")?, nn: to_u32(nn, "nemo_conv_chunk nn")?, mode: 0,
        };
        self.dispatch_builtin("nemo", "nemo_conv_chunk_op", &[], args.as_bytes(), [ch.div_ceil(128), nt, 1], [128, 1, 1], 0)
    }

    fn nemo_conv_state(&self, qkv: u64, st: u64, ch: usize, nt: usize) -> anyhow::Result<()> {
        if ch == 0 || nt == 0 { return Ok(()); }
        arg_struct!(struct NemoConvChunkArgs { qkv_ptr: u64, st_ptr: u64, w_ptr: u64, y_ptr: u64, ch: u32, nt: u32, nn: u32, mode: u32 });
        let args = NemoConvChunkArgs {
            qkv_ptr: qkv, st_ptr: st, w_ptr: 0, y_ptr: 0,
            ch: to_u32(ch, "nemo_conv_state ch")?, nt: to_u32(nt, "nemo_conv_state nt")?, nn: 0, mode: 1,
        };
        self.dispatch_builtin("nemo", "nemo_conv_chunk_op", &[], args.as_bytes(), [ch.div_ceil(128), 1, 1], [128, 1, 1], 0)
    }

    fn nemo_gdp_scan(&self, mixed: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64,
                     h: usize, dk: usize, dv: usize, r: usize, nt: usize, ch: usize, scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<()> {
        if h == 0 || nt == 0 { return Ok(()); }
        anyhow::ensure!(dk == 128 && r == 3 && dv <= 64 && (h * dv) % 4 == 0, "metal: nemo_gdp_scan unsupported shape h={h} dk={dk} dv={dv} r={r}");
        arg_struct!(struct NemoGdpScanArgs {
            mixed_ptr: u64, al_ptr: u64, be_ptr: u64, gt_ptr: u64, dtb_ptr: u64, a_ptr: u64, state_ptr: u64, o_ptr: u64,
            h: u32, dv: u32, nt: u32, ch: u32, scale: f32, dmin: f32, has_min: i32, _pad: u32,
        });
        let args = NemoGdpScanArgs {
            mixed_ptr: mixed, al_ptr: al, be_ptr: be, gt_ptr: gt, dtb_ptr: dtb, a_ptr: a, state_ptr: s, o_ptr: o,
            h: to_u32(h, "nemo_gdp_scan h")?, dv: to_u32(dv, "nemo_gdp_scan dv")?, nt: to_u32(nt, "nemo_gdp_scan nt")?, ch: to_u32(ch, "nemo_gdp_scan ch")?,
            scale, dmin: dmin.unwrap_or(0.0), has_min: i32::from(dmin.is_some()), _pad: 0,
        };
        self.dispatch_builtin("nemo", "nemo_gdp_scan_op", &[], args.as_bytes(), [(h * dv).div_ceil(4), 1, 1], [32, 1, 1], 0)?;
        self.scheduler.barrier_next(&self.graph_state);
        arg_struct!(struct NemoGdpNormArgs { o_ptr: u64, norm_ptr: u64, h: u32, dv: u32, eps: f32, _pad: u32 });
        let nargs = NemoGdpNormArgs { o_ptr: o, norm_ptr: norm, h: to_u32(h, "nemo_gdp_norm h")?, dv: to_u32(dv, "nemo_gdp_norm dv")?, eps, _pad: 0 };
        self.dispatch_builtin("nemo", "nemo_gdp_norm_op", &[], nargs.as_bytes(), [h, nt, 1], [64, 1, 1], 0)
    }

    fn nemo_gdp_ring(&self, mixed: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64, _rec: u64, _mid: u64,
                     h: usize, dk: usize, dv: usize, r: usize, nt: usize, ch: usize, scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<()> {
        self.nemo_gdp_scan(mixed, al, be, gt, dtb, a, norm, s, o, h, dk, dv, r, nt, ch, scale, eps, dmin)
    }

    fn idx_score(&self, q: u64, w: u64, k: u64, out: u64, nt: usize, nk: usize, nh: usize, hd: usize) -> anyhow::Result<()> {
        if nt == 0 || nk == 0 { return Ok(()); }
        arg_struct!(struct IdxScoreArgs { q_ptr: u64, w_ptr: u64, k_ptr: u64, out_ptr: u64, nt: u32, nk: u32, nh: u32, hd: u32 });
        let args = IdxScoreArgs {
            q_ptr: q, w_ptr: w, k_ptr: k, out_ptr: out,
            nt: to_u32(nt, "idx_score nt")?, nk: to_u32(nk, "idx_score nk")?, nh: to_u32(nh, "idx_score nh")?, hd: to_u32(hd, "idx_score hd")?,
        };
        self.dispatch_builtin("nemo", "idx_score_op", &[], args.as_bytes(), [nk.div_ceil(16), nt.div_ceil(16), 1], [16, 16, 1], 0)
    }

    fn attn_sel(&self, q: u64, kc: u64, vc: u64, idx: u64, cnt: u64, out: u64, nt: usize, nh: usize, nkv: usize, hd: usize, ns: usize, scale: f32) -> anyhow::Result<()> {
        if nt == 0 || nh == 0 { return Ok(()); }
        let per = nh / nkv.max(1);
        anyhow::ensure!(hd % 32 == 0 && hd <= 256 && nkv > 0 && nh % nkv == 0 && per <= 32, "metal: attn_sel unsupported shape nh={nh} nkv={nkv} hd={hd}");
        arg_struct!(struct AttnSelArgs {
            q_ptr: u64, kc_ptr: u64, vc_ptr: u64, idx_ptr: u64, cnt_ptr: u64, out_ptr: u64,
            nh: u32, nkv: u32, hd: u32, ns: u32, scale: f32, _pad: u32,
        });
        let args = AttnSelArgs {
            q_ptr: q, kc_ptr: kc, vc_ptr: vc, idx_ptr: idx, cnt_ptr: cnt, out_ptr: out,
            nh: to_u32(nh, "attn_sel nh")?, nkv: to_u32(nkv, "attn_sel nkv")?, hd: to_u32(hd, "attn_sel hd")?, ns: to_u32(ns, "attn_sel ns")?,
            scale, _pad: 0,
        };
        self.dispatch_builtin("nemo", "attn_sel_op", &[], args.as_bytes(), [nt, nkv, 1], [per * 32, 1, 1], 0)
    }

    fn nemo_select(&self, q: u64, w: u64, k: u64, scratch: u64, ids: u64, nt: usize, nk: usize, scale: f32) -> anyhow::Result<()> {
        if nt == 0 || nk == 0 { return Ok(()); }
        arg_struct!(struct NemoScoresArgs { q_ptr: u64, w_ptr: u64, k_ptr: u64, scores_ptr: u64, nt: u32, nk: u32, scale: f32, _pad: u32 });
        let sargs = NemoScoresArgs {
            q_ptr: q, w_ptr: w, k_ptr: k, scores_ptr: scratch,
            nt: to_u32(nt, "nemo_select nt")?, nk: to_u32(nk, "nemo_select nk")?, scale, _pad: 0,
        };
        self.dispatch_builtin("nemo", "nemo_scores_op", &[], sargs.as_bytes(), [nk.div_ceil(8), nt, 1], [256, 1, 1], 0)?;
        self.scheduler.barrier_next(&self.graph_state);
        arg_struct!(struct NemoSelectArgs { scores_ptr: u64, ids_ptr: u64, nt: u32, nk: u32 });
        let sel_args = NemoSelectArgs { scores_ptr: scratch, ids_ptr: ids, nt: to_u32(nt, "nemo_select nt")?, nk: to_u32(nk, "nemo_select nk")? };
        self.dispatch_builtin("nemo", "nemo_select_op", &[], sel_args.as_bytes(), [nt, 1, 1], [256, 1, 1], 0)
    }

    fn nemo_attend(&self, q: u64, k: u64, v: u64, ids: u64, out: u64, p0: usize, nt: usize, nh: usize, scale: f32) -> anyhow::Result<()> {
        if nt == 0 || nh == 0 { return Ok(()); }
        arg_struct!(struct NemoAttendArgs { q_ptr: u64, k_ptr: u64, v_ptr: u64, ids_ptr: u64, out_ptr: u64, p0: u32, nh: u32, scale: f32, _pad: u32 });
        let args = NemoAttendArgs {
            q_ptr: q, k_ptr: k, v_ptr: v, ids_ptr: ids, out_ptr: out,
            p0: to_u32(p0, "nemo_attend p0")?, nh: to_u32(nh, "nemo_attend nh")?, scale, _pad: 0,
        };
        self.dispatch_builtin("nemo", "nemo_attend_op", &[], args.as_bytes(), [nh, nt, 1], [256, 1, 1], 0)
    }

    #[cfg(feature = "cvec")]
    fn cvec_apply(&self, r: u64, dir: u64, s: u64, on: u64, mode: i32, layer: i32, n: usize, hc: usize, nt: usize, on_stride: i32) -> anyhow::Result<()> {
        if n == 0 || hc == 0 || nt == 0 { return Ok(()); }
        arg_struct!(struct CvecArgs {
            r_ptr: u64,
            dir_ptr: u64,
            s_ptr: u64,
            on_ptr: u64,
            mode: i32,
            layer: i32,
            n: u32,
            hc: u32,
            on_stride: i32,
            _pad: u32,
        });
        let args = CvecArgs {
            r_ptr: r,
            dir_ptr: dir,
            s_ptr: s,
            on_ptr: on,
            mode,
            layer,
            n: to_u32(n, "cvec_apply n")?,
            hc: to_u32(hc, "cvec_apply hc")?,
            on_stride,
            _pad: 0,
        };
        self.dispatch_builtin("ops", "cvec_apply_op", &[], args.as_bytes(), [hc, nt, 1], [128, 1, 1], 0)
    }

    fn gather_mul(&self, w: u64, ids: u64, table: u64, k: usize) -> anyhow::Result<()> {
        if k == 0 { return Ok(()); }
        arg_struct!(struct GatherMulArgs { w_ptr: u64, ids_ptr: u64, tab_ptr: u64, k: u32, _pad: u32 });
        let args = GatherMulArgs { w_ptr: w, ids_ptr: ids, tab_ptr: table, k: to_u32(k, "gather_mul k")?, _pad: 0 };
        self.dispatch_builtin("ops", "gather_mul_op", &[], args.as_bytes(), [k.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn wsum(&self, y: u64, ye: u64, w: u64, k: usize, n: usize) -> anyhow::Result<()> {
        if n == 0 { return Ok(()); }
        arg_struct!(struct WsumArgs { y_ptr: u64, ye_ptr: u64, w_ptr: u64, k: u32, n: u32 });
        let args = WsumArgs { y_ptr: y, ye_ptr: ye, w_ptr: w, k: to_u32(k, "wsum k")?, n: to_u32(n, "wsum n")? };
        self.dispatch_builtin("ops", "wsum_op", &[], args.as_bytes(), [n.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn add_scale(&self, x: u64, y: u64, n: usize, s: f32) -> anyhow::Result<()> {
        if n == 0 { return Ok(()); }
        arg_struct!(struct AddScaleArgs { x_ptr: u64, y_ptr: u64, n: u32, s: f32 });
        let args = AddScaleArgs { x_ptr: x, y_ptr: y, n: to_u32(n, "add_scale n")?, s };
        self.dispatch_builtin("ops", "add_scale_op", &[], args.as_bytes(), [n.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn swiglu_q(&self, g: u64, u: u64, n: usize, rows: usize, xq: u64) -> anyhow::Result<u64> {
        if !self.force_xq || xq == 0 {
            let total = rows.checked_mul(n).ok_or_else(|| anyhow::anyhow!("metal: swiglu_q total overflow"))?;
            self.swiglu(g, u, total)?;
            return Ok(0);
        }
        self.dispatch_quant_xq_ex(g, u, n, n, rows, xq)?;
        Ok(xq)
    }

    fn situ(&self, y: u64, n: usize, rows: usize, scale: u64, beta: f32, lb: f32) -> anyhow::Result<()> {
        let total = n.checked_mul(rows).ok_or_else(|| anyhow::anyhow!("metal: situ total overflow"))?;
        if total == 0 { return Ok(()); }
        let _ = to_u32(total, "situ total")?;
        arg_struct!(struct SituArgs { y_ptr: u64, s_ptr: u64, n: u32, rows: u32, beta: f32, lb: f32 });
        let args = SituArgs { y_ptr: y, s_ptr: scale, n: to_u32(n, "situ n")?, rows: to_u32(rows, "situ rows")?, beta, lb };
        self.dispatch_builtin("ops", "situ_op", &[], args.as_bytes(), [total.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn ssm_gates(&self, beta: u64, g: u64, dt_bias: u64, a: u64, n: usize, nv: usize) -> anyhow::Result<()> {
        if n == 0 { return Ok(()); }
        arg_struct!(struct SsmGatesArgs { beta_ptr: u64, g_ptr: u64, dt_ptr: u64, a_ptr: u64, n: u32, nv: u32 });
        let args = SsmGatesArgs { beta_ptr: beta, g_ptr: g, dt_ptr: dt_bias, a_ptr: a, n: to_u32(n, "ssm_gates n")?, nv: to_u32(nv, "ssm_gates nv")? };
        self.dispatch_builtin("ops", "ssm_gates_op", &[], args.as_bytes(), [n.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn conv_silu(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, nn: usize, eps: f32) -> anyhow::Result<()> {
        if ch == 0 { return Ok(()); }
        arg_struct!(struct ConvSiluArgs { qkv_ptr: u64, state_ptr: u64, w_ptr: u64, y_ptr: u64, ch: u32, kw: u32, nn: u32, eps: f32 });
        let args = ConvSiluArgs {
            qkv_ptr: qkv,
            state_ptr: state,
            w_ptr: w,
            y_ptr: y,
            ch: to_u32(ch, "conv_silu ch")?,
            kw: to_u32(kw, "conv_silu kw")?,
            nn: to_u32(nn, "conv_silu nn")?,
            eps,
        };
        self.dispatch_builtin("ops", "conv_silu_op", &[], args.as_bytes(), [ch.div_ceil(128), 1, 1], [128, 1, 1], 0)
    }

    fn deltanet(&self, y: u64, s: u64, beta: u64, g: u64, dt_bias: u64, a: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        if t == 0 || nv == 0 || dv == 0 {
            return Ok(());
        }
        let (func_name, rows_per_tg, threads) = match dk {
            32 => ("deltanet_dk32", 32usize, 256usize),
            64 => ("deltanet_dk64", 32usize, 256usize),
            128 if t == 1 => ("deltanet_dk128_w4", 16usize, 128usize),
            128 => ("deltanet_dk128", 32usize, 256usize),
            256 => ("deltanet_dk256", 16usize, 256usize),
            _ => anyhow::bail!("metal: deltanet unsupported dk={dk}"),
        };
        arg_struct!(struct DeltaNetArgs {
            y_ptr: u64,
            s_ptr: u64,
            beta_ptr: u64,
            g_ptr: u64,
            o_ptr: u64,
            snap_ptr: u64,
            dtb_ptr: u64,
            ga_ptr: u64,
            tab_ptr: u64,
            nk: u32,
            nv: u32,
            ilv: u32,
            dk: u32,
            dv: u32,
            scale: f32,
            t: u32,
            ych: u32,
            nsnap: u32,
            snap_stride: u32,
        });
        let args = DeltaNetArgs {
            y_ptr: y,
            s_ptr: s,
            beta_ptr: beta,
            g_ptr: g,
            o_ptr: o,
            snap_ptr: snap,
            dtb_ptr: dt_bias,
            ga_ptr: a,
            tab_ptr: 0,
            nk: to_u32(nk, "deltanet nk")?,
            nv: to_u32(nv, "deltanet nv")?,
            ilv: u32::from(interleave),
            dk: to_u32(dk, "deltanet dk")?,
            dv: to_u32(dv, "deltanet dv")?,
            scale,
            t: to_u32(t, "deltanet t")?,
            ych: to_u32(ych, "deltanet ych")?,
            nsnap: to_u32(nsnap, "deltanet nsnap")?,
            snap_stride: 1,
        };
        self.dispatch_builtin(
            "deltanet",
            func_name,
            &[],
            args.as_bytes(),
            [nv, dv.div_ceil(rows_per_tg), 1],
            [threads, 1, 1],
            0,
        )
    }

    fn conv_seq(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, t: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        if ch == 0 || t == 0 {
            return Ok(());
        }
        arg_struct!(struct ConvSeqArgs {
            qkv_ptr: u64,
            state_ptr: u64,
            w_ptr: u64,
            y_ptr: u64,
            ch: u32,
            kw: u32,
            t: u32,
            _pad: u32,
        });
        let ch_u32 = to_u32(ch, "conv_seq ch")?;
        let kw_u32 = to_u32(kw, "conv_seq kw")?;
        let t_u32 = to_u32(t, "conv_seq t")?;
        let sargs = ConvSeqArgs {
            qkv_ptr: qkv,
            state_ptr: state,
            w_ptr: w,
            y_ptr: y,
            ch: ch_u32,
            kw: kw_u32,
            t: t_u32,
            _pad: 0,
        };
        self.dispatch_builtin(
            "deltanet",
            "conv_seq_op",
            &[],
            sargs.as_bytes(),
            [ch.div_ceil(256), t, 1],
            [256, 1, 1],
            0,
        )?;
        self.scheduler.barrier_next(&self.graph_state);
        arg_struct!(struct ConvStateArgs {
            qkv_ptr: u64,
            state_ptr: u64,
            snap_ptr: u64,
            ch: u32,
            kw: u32,
            t: u32,
            nsnap: u32,
        });
        let rargs = ConvStateArgs {
            qkv_ptr: qkv,
            state_ptr: state,
            snap_ptr: snap,
            ch: ch_u32,
            kw: kw_u32,
            t: t_u32,
            nsnap: to_u32(nsnap, "conv_seq nsnap")?,
        };
        self.dispatch_builtin(
            "deltanet",
            "conv_state_op",
            &[],
            rargs.as_bytes(),
            [ch.div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
        )
    }

    fn hc_silu(&self, x: u64, sc: f32, n: usize) -> anyhow::Result<()> {
        if n == 0 {
            return Ok(());
        }
        arg_struct!(struct HcSiluArgs { x_ptr: u64, sc: f32, n: u32 });
        let args = HcSiluArgs { x_ptr: x, sc, n: to_u32(n, "hc_silu n")? };
        self.dispatch_builtin("hc_ple", "hc_silu_op", &[], args.as_bytes(), [n.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn hc_mix(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, nt: usize) -> anyhow::Result<()> {
        if n == 0 || nt == 0 {
            return Ok(());
        }
        arg_struct!(struct HcMixArgs { xn_ptr: u64, g_ptr: u64, out_ptr: u64, n: u32, hc: u32 });
        let args = HcMixArgs { xn_ptr: xn, g_ptr: g, out_ptr: out, n: to_u32(n, "hc_mix n")?, hc: to_u32(hc, "hc_mix hc")? };
        self.dispatch_builtin("hc_ple", "hc_mix_op", &[], args.as_bytes(), [n.div_ceil(256), nt, 1], [256, 1, 1], 0)
    }

    fn hc_write(&self, r: u64, out: u64, inj: u64, n: usize, hc: usize, nt: usize, clear: bool) -> anyhow::Result<()> {
        if n == 0 || nt == 0 {
            return Ok(());
        }
        arg_struct!(struct HcWriteArgs { r_ptr: u64, out_ptr: u64, inj_ptr: u64, n: u32, hc: u32, clear: u32, _pad: u32 });
        let args = HcWriteArgs {
            r_ptr: r,
            out_ptr: out,
            inj_ptr: inj,
            n: to_u32(n, "hc_write n")?,
            hc: to_u32(hc, "hc_write hc")?,
            clear: u32::from(clear),
            _pad: 0,
        };
        self.dispatch_builtin("hc_ple", "hc_write_op", &[], args.as_bytes(), [n.div_ceil(256), nt, 1], [256, 1, 1], 0)
    }

    fn hc_up_mix_q(&self, up: &GpuTensor, lo: u64, xn: u64, out: u64, n: usize, hc: usize, nt: usize, xq: u64) -> anyhow::Result<bool> {
        if self.force_xq || nt != 1 || hc != 4 || up.ty != GgmlType::Q8_0 || up.cols != 256 || up.rows != hc * n || n == 0 {
            return Ok(false);
        }
        arg_struct!(struct HcUpMixQ8Args {
            w_ptr: u64,
            lo_ptr: u64,
            xn_ptr: u64,
            out_ptr: u64,
            n: u32,
            hc: u32,
            rank: u32,
            scale: f32,
        });
        let args = HcUpMixQ8Args {
            w_ptr: up.ptr,
            lo_ptr: lo,
            xn_ptr: xn,
            out_ptr: out,
            n: to_u32(n, "hc_up_mix_q n")?,
            hc: to_u32(hc, "hc_up_mix_q hc")?,
            rank: to_u32(up.cols, "hc_up_mix_q rank")?,
            scale: up.scale,
        };
        self.dispatch_builtin("hc_ple", "hc_up_mix_q8_r256_op", &[], args.as_bytes(), [n.div_ceil(8), 1, 1], [128, 1, 1], 0)?;
        if xq != 0 {
            self.scheduler.barrier_next(&self.graph_state);
            self.quant_xq(out, n, n, nt, xq)?;
        }
        Ok(true)
    }

    fn hc_write_norm(&self, r: u64, out: u64, inj: u64, w: u64, xn: u64, n: usize, hc: usize, nt: usize, clear: bool, eps: f32, cnt: u64, xq: u64) -> anyhow::Result<()> {
        if n == 0 || nt == 0 {
            return Ok(());
        }
        if (hc & 0x100) != 0 || hc == 0 || (clear && hc > 1 && cnt == 0) {
            self.hc_write(r, out, inj, n, hc, nt, clear)?;
            self.scheduler.barrier_next(&self.graph_state);
            return self.rms_norm_streams(r, w, xn, n, hc, nt, eps, xq);
        }
        let (fused_xq, fallback_xq) = if xq != 0 && n % 32 != 0 {
            let row_w = hc.checked_mul(n).ok_or_else(|| anyhow::anyhow!("metal: hc_write_norm width overflow"))?;
            let total = row_w.checked_mul(nt).ok_or_else(|| anyhow::anyhow!("metal: hc_write_norm total overflow"))?;
            if row_w % 32 == 0 {
                let _ = to_u32(row_w, "hc_write_norm quant_xq width")?;
                (0u64, Some((row_w, nt)))
            } else if total % 32 == 0 {
                let _ = to_u32(total, "hc_write_norm quant_xq total")?;
                (0u64, Some((total, 1)))
            } else {
                ensure!(n % 32 == 0, "metal: hc_write_norm with xq requires n % 32 == 0 (got n={n}, hc={hc}, nt={nt})");
                (xq, None)
            }
        } else {
            (xq, None)
        };
        arg_struct!(struct HcWriteNormArgs {
            r_ptr: u64,
            out_ptr: u64,
            inj_ptr: u64,
            w_ptr: u64,
            xn_ptr: u64,
            q_ptr: u64,
            cnt_ptr: u64,
            n: u32,
            hc: u32,
            nt: u32,
            clear: u32,
            eps: f32,
            _pad: f32,
        });
        let args = HcWriteNormArgs {
            r_ptr: r,
            out_ptr: out,
            inj_ptr: inj,
            w_ptr: w,
            xn_ptr: xn,
            q_ptr: fused_xq,
            cnt_ptr: cnt,
            n: to_u32(n, "hc_write_norm n")?,
            hc: to_u32(hc, "hc_write_norm hc")?,
            nt: to_u32(nt, "hc_write_norm nt")?,
            clear: u32::from(clear),
            eps,
            _pad: 0.0,
        };
        self.dispatch_builtin("hc_ple", "hc_write_norm_op", &[], args.as_bytes(), [hc, nt, 1], [256, 1, 1], 0)?;
        if let Some((q_n, q_nt)) = fallback_xq {
            self.scheduler.barrier_next(&self.graph_state);
            self.quant_xq(xn, q_n, q_n, q_nt, xq)?;
        }
        Ok(())
    }

    fn ple_gate(&self, key: u64, query: u64, value: u64, gated: u64, n: usize, hc: usize, nt: usize) -> anyhow::Result<()> {
        if n == 0 || hc == 0 || nt == 0 {
            return Ok(());
        }
        arg_struct!(struct PleGateArgs { key_ptr: u64, query_ptr: u64, value_ptr: u64, gated_ptr: u64, n: u32, hc: u32 });
        let args = PleGateArgs { key_ptr: key, query_ptr: query, value_ptr: value, gated_ptr: gated, n: to_u32(n, "ple_gate n")?, hc: to_u32(hc, "ple_gate hc")? };
        self.dispatch_builtin("hc_ple", "ple_gate_op", &[], args.as_bytes(), [hc, nt, 1], [256, 1, 1], 0)
    }

    fn ple_conv(&self, r: u64, gated: u64, norm: u64, kw: u64, ring: u64, step: u64, d: usize, nt: usize) -> anyhow::Result<()> {
        if d == 0 || nt == 0 {
            return Ok(());
        }
        arg_struct!(struct PleConvArgs { r_ptr: u64, gated_ptr: u64, norm_ptr: u64, kw_ptr: u64, ring_ptr: u64, step_ptr: u64, d: u32, nt: u32 });
        let args = PleConvArgs { r_ptr: r, gated_ptr: gated, norm_ptr: norm, kw_ptr: kw, ring_ptr: ring, step_ptr: step, d: to_u32(d, "ple_conv d")?, nt: to_u32(nt, "ple_conv nt")? };
        self.dispatch_builtin("hc_ple", "ple_conv_op", &[], args.as_bytes(), [d.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn qsa_pool(&self, ik: u64, ring: u64, pool: u64, w: u64, step: u64, t: usize, n_rot: usize, base: f32, eps: f32, off: usize) -> anyhow::Result<()> {
        ensure!(n_rot % 2 == 0 && n_rot <= 128, "metal: qsa_pool requires even n_rot <= 128 (got {n_rot})");
        if t == 0 {
            return Ok(());
        }
        let (ts_hi, ts_lo) = if n_rot > 0 { split_f64((base as f64).powf(-2.0 / n_rot as f64)) } else { (1.0, 0.0) };
        arg_struct!(struct QsaPoolArgs {
            ik_ptr: u64,
            ring_ptr: u64,
            pool_ptr: u64,
            w_ptr: u64,
            step_ptr: u64,
            ts_hi: f32,
            ts_lo: f32,
            t: u32,
            n_rot: u32,
            eps: f32,
            off: u32,
        });
        let args = QsaPoolArgs {
            ik_ptr: ik,
            ring_ptr: ring,
            pool_ptr: pool,
            w_ptr: w,
            step_ptr: step,
            ts_hi,
            ts_lo,
            t: to_u32(t, "qsa_pool t")?,
            n_rot: to_u32(n_rot, "qsa_pool n_rot")?,
            eps,
            off: to_u32(off, "qsa_pool off")?,
        };
        self.dispatch_builtin("qsa", "qsa_pool_op", &[], args.as_bytes(), [t / 4 + 1, 1, 1], [128, 1, 1], 0)
    }

    fn qsa_select(&self, q: u64, pool: u64, score: u64, sel: u64, mask: u64, step: u64, r0: usize, rows: usize, nbs: usize, top: usize, sst: usize, mw: usize, win: usize, _par: bool) -> anyhow::Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let r0_i32 = to_i32(r0, "qsa_select r0")?;
        let rows_u32 = to_u32(rows, "qsa_select rows")?;
        let nbs_u32 = to_u32(nbs, "qsa_select nbs")?;
        let top_u32 = to_u32(top, "qsa_select top")?;
        arg_struct!(struct QsaScoreArgs {
            q_ptr: u64,
            pool_ptr: u64,
            score_ptr: u64,
            step_ptr: u64,
            r0: i32,
            rows: u32,
            nbs: u32,
            top: u32,
        });
        let sargs = QsaScoreArgs {
            q_ptr: q,
            pool_ptr: pool,
            score_ptr: score,
            step_ptr: step,
            r0: r0_i32,
            rows: rows_u32,
            nbs: nbs_u32,
            top: top_u32,
        };
        self.dispatch_builtin("qsa", "qsa_score_op", &[], sargs.as_bytes(), [64, rows.div_ceil(8), 1], [256, 1, 1], 0)?;
        self.scheduler.barrier_next(&self.graph_state);
        arg_struct!(struct QsaSelectArgs {
            score_ptr: u64,
            sel_ptr: u64,
            mask_ptr: u64,
            step_ptr: u64,
            r0: i32,
            nbs: u32,
            top: u32,
            sst: u32,
            mw: u32,
            win: u32,
        });
        let sel_args = QsaSelectArgs {
            score_ptr: score,
            sel_ptr: sel,
            mask_ptr: mask,
            step_ptr: step,
            r0: r0_i32,
            nbs: nbs_u32,
            top: top_u32,
            sst: to_u32(sst, "qsa_select sst")?,
            mw: to_u32(mw, "qsa_select mw")?,
            win: to_u32(win, "qsa_select win")?,
        };
        self.dispatch_builtin("qsa", "qsa_select_op", &[], sel_args.as_bytes(), [rows, 1, 1], [256, 1, 1], 0)
    }

    fn dflash2_conv(&self, _x: u64, _dyn_w: u64, _base: u64, _out: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _part: usize) -> anyhow::Result<()> {
        anyhow::bail!("metal: dflash2_conv is not yet implemented")
    }

    fn attn_prefill_m(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32, qm: u64, mw: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        if t == 0 {
            return Ok(());
        }
        ensure!(
            nkv > 0 && nh > 0 && nh % nkv == 0,
            "metal: attn_prefill requires nh > 0, nkv > 0, and nh % nkv == 0 (got nh={nh}, nkv={nkv})"
        );
        let turbo = self.kv_k_mode >= 4 || self.kv_v_mode >= 4;
        ensure!(!turbo || (hd % 128 == 0 && hd <= 512), "metal: turbo KV cache requires head_dim % 128 == 0 and <= 512 (got {hd})");
        let gqa = nh / nkv;
        let spec_opt = match hd {
            64 => Some(("attn_prefill_hd64", 1usize)),
            128 if gqa.is_multiple_of(8) => Some(("attn_prefill_hd128_g8", 8usize)),
            128 if gqa.is_multiple_of(4) => Some(("attn_prefill_hd128_g4", 4usize)),
            128 => Some(("attn_prefill_hd128", 1usize)),
            256 if gqa.is_multiple_of(8) => Some(("attn_prefill_hd256_g8", 8usize)),
            256 if gqa.is_multiple_of(4) => Some(("attn_prefill_hd256_g4", 4usize)),
            256 => Some(("attn_prefill_hd256", 1usize)),
            _ => None,
        };
        if let Some((func, qh)) = spec_opt {
            let qt = 32 / qh;
            arg_struct!(struct AttnPrefillArgs {
                q_ptr: u64,
                kc_ptr: u64,
                vc_ptr: u64,
                qg_ptr: u64,
                out_ptr: u64,
                step_ptr: u64,
                qm_ptr: u64,
                sink_ptr: u64,
                t: u32,
                nh: u32,
                nkv: u32,
                mw: u32,
                scale: f32,
                win: u32,
            });
            let args = AttnPrefillArgs {
                q_ptr: q,
                kc_ptr: kc,
                vc_ptr: vc,
                qg_ptr: qg,
                out_ptr: out,
                step_ptr: step,
                qm_ptr: qm,
                sink_ptr: sink,
                t: to_u32(t, "attn_prefill t")?,
                nh: to_u32(nh, "attn_prefill nh")?,
                nkv: to_u32(nkv, "attn_prefill nkv")?,
                mw: to_u32(mw, "attn_prefill mw")?,
                scale,
                win: to_u32(win, "attn_prefill win")?,
            };
            return self.dispatch_builtin(
                "attn",
                func,
                &[MetalConst::U32(3, self.kv_k_mode), MetalConst::U32(4, self.kv_v_mode)],
                args.as_bytes(),
                [t.div_ceil(qt), nh / qh, 1],
                [256, 1, 1],
                0,
            );
        }
        ensure!(qm == 0, "metal: QSA sparse attention prefill unsupported for hd={hd}");
        let step_bytes = t
            .checked_mul(8)
            .ok_or_else(|| anyhow::anyhow!("metal: attn_prefill step scratch overflow"))?;
        let part_bytes = nh
            .checked_mul(ATT_SPLITS)
            .and_then(|v| v.checked_mul(hd + 2))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| anyhow::anyhow!("metal: attn_prefill part scratch overflow"))?;
        let (step_buf, _step_lease) = self.scratch_alloc(|s| &mut s.pf_step, step_bytes)?;
        let (part_buf, _part_lease) = self.scratch_alloc(|s| &mut s.pf_part, part_bytes)?;
        arg_struct!(struct FillStepsArgs { step0_ptr: u64, out_ptr: u64, t: u32, _pad: u32 });
        let fargs = FillStepsArgs { step0_ptr: step, out_ptr: step_buf, t: to_u32(t, "attn_prefill t")?, _pad: 0 };
        self.dispatch_builtin("attn", "fill_prefill_steps", &[], fargs.as_bytes(), [t.div_ceil(64), 1, 1], [64, 1, 1], 0)?;
        self.scheduler.barrier_next(&self.graph_state);

        let q_stride = nh
            .checked_mul(hd)
            .ok_or_else(|| anyhow::anyhow!("metal: attn_prefill q_stride overflow"))?;
        let qg_stride = q_stride
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("metal: attn_prefill qg_stride overflow"))?;
        let q_row_bytes = q_stride
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("metal: attn_prefill q_row_bytes overflow"))?;
        let qg_row_bytes = qg_stride
            .checked_mul(4)
            .ok_or_else(|| anyhow::anyhow!("metal: attn_prefill qg_row_bytes overflow"))?;
        for i in 0..t {
            let q_off = i
                .checked_mul(q_row_bytes)
                .ok_or_else(|| anyhow::anyhow!("metal: attn_prefill q byte offset overflow"))?;
            let qi = q
                .checked_add(q_off as u64)
                .ok_or_else(|| anyhow::anyhow!("metal: attn_prefill q pointer overflow"))?;
            let qgi = if qg != 0 {
                let qg_off = i
                    .checked_mul(qg_row_bytes)
                    .ok_or_else(|| anyhow::anyhow!("metal: attn_prefill qg byte offset overflow"))?;
                qg.checked_add(qg_off as u64)
                    .ok_or_else(|| anyhow::anyhow!("metal: attn_prefill qg pointer overflow"))?
            } else {
                0
            };
            let oi = out
                .checked_add(q_off as u64)
                .ok_or_else(|| anyhow::anyhow!("metal: attn_prefill out pointer overflow"))?;
            let step_off = i
                .checked_mul(8)
                .ok_or_else(|| anyhow::anyhow!("metal: attn_prefill step byte offset overflow"))?;
            let step_i = step_buf
                .checked_add(step_off as u64)
                .ok_or_else(|| anyhow::anyhow!("metal: attn_prefill step pointer overflow"))?;
            self.dispatch_attn_decode_full(
                qi, kc, vc, qgi, oi, part_buf, step_i,
                nh, nkv, hd, scale, att_gqa_min(), 1, 0, 0, 0, sink, win, 0, ATT_SPLITS,
            )?;
            if i + 1 < t {
                self.scheduler.barrier_next(&self.graph_state);
            }
        }
        Ok(())
    }

    fn moe_combine_seq(&self, x: u64, ye: u64, wts: u64, inv: u64, k: usize, sh: u64, sg: u64, n: usize, t: usize) -> anyhow::Result<()> {
        let total = t
            .checked_mul(n)
            .ok_or_else(|| anyhow::anyhow!("metal: moe_combine_seq total overflow (t={t}, n={n})"))?;
        if total == 0 {
            return Ok(());
        }
        let _ = to_u32(total, "moe_combine_seq total")?;
        arg_struct!(struct MoeCombineSeqArgs {
            x_ptr: u64,
            ye_ptr: u64,
            wts_ptr: u64,
            inv_ptr: u64,
            sh_ptr: u64,
            sg_ptr: u64,
            k: u32,
            n: u32,
            t: u32,
            _pad: u32,
        });
        let args = MoeCombineSeqArgs {
            x_ptr: x,
            ye_ptr: ye,
            wts_ptr: wts,
            inv_ptr: inv,
            sh_ptr: sh,
            sg_ptr: sg,
            k: to_u32(k, "moe_combine_seq k")?,
            n: to_u32(n, "moe_combine_seq n")?,
            t: to_u32(t, "moe_combine_seq t")?,
            _pad: 0,
        };
        self.dispatch_builtin("moe", "moe_combine_seq_op", &[], args.as_bytes(), [total.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn norm_gate(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32) -> anyhow::Result<()> {
        self.norm_gate_q(o, w, z, n, heads, eps, 0)?;
        Ok(())
    }

    fn norm_gate_q(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, xq: u64) -> anyhow::Result<u64> {
        if heads == 0 {
            return Ok(0);
        }
        let q = if self.force_xq { xq } else { 0 };
        let (fused_q, fallback_total) = if q != 0 && n % 32 != 0 {
            let total = heads.checked_mul(n).ok_or_else(|| anyhow::anyhow!("metal: norm_gate_q total overflow"))?;
            if total % 32 == 0 {
                let _ = to_u32(total, "norm_gate_q quant_xq total")?;
                (0u64, Some(total))
            } else {
                ensure!(n % 32 == 0, "metal: norm_gate_q with xq requires n % 32 == 0 (got n={n}, heads={heads})");
                (q, None)
            }
        } else {
            (q, None)
        };
        arg_struct!(struct NormGateArgs { o_ptr: u64, w_ptr: u64, z_ptr: u64, q_ptr: u64, n: u32, sig: u32, eps: f32, _pad: f32 });
        let args = NormGateArgs { o_ptr: o, w_ptr: w, z_ptr: z, q_ptr: fused_q, n: to_u32(n, "norm_gate_q n")?, sig: 0, eps, _pad: 0.0 };
        self.dispatch_builtin("ops", "norm_gate_op", &[], args.as_bytes(), [heads, 1, 1], [128, 1, 1], 0)?;
        if let Some(total) = fallback_total {
            self.scheduler.barrier_next(&self.graph_state);
            self.quant_xq(o, total, total, 1, q)?;
        }
        Ok(q)
    }

    fn norm_gate_sig(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, xq: u64) -> anyhow::Result<u64> {
        if heads == 0 {
            return Ok(0);
        }
        let q = if self.force_xq { xq } else { 0 };
        let (fused_q, fallback_total) = if q != 0 && n % 32 != 0 {
            let total = heads.checked_mul(n).ok_or_else(|| anyhow::anyhow!("metal: norm_gate_sig total overflow"))?;
            if total % 32 == 0 {
                let _ = to_u32(total, "norm_gate_sig quant_xq total")?;
                (0u64, Some(total))
            } else {
                ensure!(n % 32 == 0, "metal: norm_gate_sig with xq requires n % 32 == 0 (got n={n}, heads={heads})");
                (q, None)
            }
        } else {
            (q, None)
        };
        arg_struct!(struct NormGateSigArgs { o_ptr: u64, w_ptr: u64, z_ptr: u64, q_ptr: u64, n: u32, sig: u32, eps: f32, _pad: f32 });
        let args = NormGateSigArgs { o_ptr: o, w_ptr: w, z_ptr: z, q_ptr: fused_q, n: to_u32(n, "norm_gate_sig n")?, sig: 1, eps, _pad: 0.0 };
        self.dispatch_builtin("ops", "norm_gate_op", &[], args.as_bytes(), [heads, 1, 1], [128, 1, 1], 0)?;
        if let Some(total) = fallback_total {
            self.scheduler.barrier_next(&self.graph_state);
            self.quant_xq(o, total, total, 1, q)?;
        }
        Ok(q)
    }

    fn kv_store(&self, k: u64, v: u64, kc: u64, vc: u64, n: usize, t: usize, step: u64, hd: usize) -> anyhow::Result<()> {
        let total = n
            .checked_mul(t)
            .ok_or_else(|| anyhow::anyhow!("metal: kv_store total overflow (n={n}, t={t})"))?;
        if total == 0 { return Ok(()); }
        let total_u32 = to_u32(total, "kv_store total")?;
        let n_u32 = to_u32(n, "kv_store n")?;
        let hd_u32 = to_u32(hd, "kv_store hd")?;
        let qkv = self.kv_k_mode > 0 || self.kv_v_mode > 0;
        let turbo = self.kv_k_mode >= 4 || self.kv_v_mode >= 4;
        ensure!(!qkv || (hd > 0 && hd % 32 == 0 && n % hd == 0), "metal: quantized KV requires hd > 0, hd % 32 == 0 and n % hd == 0 (got n={n}, hd={hd})");
        ensure!(!turbo || (hd % 128 == 0 && hd <= 512), "metal: turbo KV cache requires head_dim % 128 == 0 and <= 512 (got {hd})");
        arg_struct!(struct KvStoreArgs { k_ptr: u64, v_ptr: u64, kc_ptr: u64, vc_ptr: u64, step_ptr: u64, n: u32, total: u32, hd: u32, _pad: u32 });
        let args = KvStoreArgs { k_ptr: k, v_ptr: v, kc_ptr: kc, vc_ptr: vc, step_ptr: step, n: n_u32, total: total_u32, hd: hd_u32, _pad: 0 };
        self.dispatch_builtin(
            "ops",
            "kv_store",
            &[MetalConst::U32(1, self.kv_k_mode), MetalConst::U32(2, self.kv_v_mode)],
            args.as_bytes(),
            [total.div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
        )
    }

    fn attn_decode_gq(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        self.dispatch_attn_decode_full(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, 0, 0, 0, sink, win, 0, ATT_SPLITS)
    }

    fn attn_decode_q(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize) -> anyhow::Result<u64> {
        let q_out = if self.force_xq { xq } else { 0 };
        self.dispatch_attn_decode_full(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, q_out, sel, sst, sink, win, 0, ATT_SPLITS)?;
        Ok(q_out)
    }

    fn router_topk(&self, p: u64, n: usize, k: usize, extra_scale: f32, ids: u64, wts: u64, t: usize, sigmoid: bool) -> anyhow::Result<()> {
        if t == 0 {
            return Ok(());
        }
        ensure!(k > 0 && k <= n, "metal: router_topk requires 0 < k <= n (got k={k}, n={n})");
        ensure!(n <= 512 && k <= 32, "metal: router_topk n={n}, k={k} exceeds (512, 32)");
        let func = if n <= 256 { "router_topk_r8" } else { "router_topk_r16" };
        arg_struct!(struct RouterTopkArgs {
            p_ptr: u64,
            ids_ptr: u64,
            wts_ptr: u64,
            n: u32,
            k: u32,
            extra_scale: f32,
            use_sigmoid: u32,
        });
        let args = RouterTopkArgs {
            p_ptr: p,
            ids_ptr: ids,
            wts_ptr: wts,
            n: n as u32,
            k: k as u32,
            extra_scale,
            use_sigmoid: u32::from(sigmoid),
        };
        self.dispatch_builtin("moe", func, &[], args.as_bytes(), [t, 1, 1], [32, 1, 1], 0)
    }

    fn moe_route(&self, p: u64, n: usize, k: usize, extra_scale: f32, table: u64, ids: u64, wts: u64, slots: u64, wh: u64, h: u64, mb: u64, nh: usize, h_off: usize, step: u64, t: usize, _pid: u64, sigmoid: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> {
        if t == 0 {
            return Ok(());
        }
        ensure!(k > 0 && k <= n, "metal: moe_route requires 0 < k <= n (got k={k}, n={n})");
        ensure!(n <= 512 && k <= 32, "metal: moe_route n={n}, k={k} exceeds (512, 32)");
        let func = if n <= 256 { "moe_route_r8" } else { "moe_route_r16" };
        let sync_opt = if mb != 0 { self.find_moe_sync(mb) } else { None };
        let use_ev = sync_opt.is_some();
        arg_struct!(struct MoeRouteArgs {
            p_ptr: u64,
            table_ptr: u64,
            ids_ptr: u64,
            wts_ptr: u64,
            slots_ptr: u64,
            wh_ptr: u64,
            h_ptr: u64,
            mb_ptr: u64,
            step_ptr: u64,
            n: u32,
            k: u32,
            extra_scale: f32,
            nh: u32,
            h_off: u32,
            t_cnt: u32,
            use_sigmoid: u32,
            write_flag: u32,
        });
        let kt = k
            .checked_mul(t)
            .ok_or_else(|| anyhow::anyhow!("metal: moe_route k*t overflow (k={k}, t={t})"))?;
        let kt_u32 = to_u32(kt, "moe_route k*t")?;
        let args = MoeRouteArgs {
            p_ptr: p,
            table_ptr: table,
            ids_ptr: ids,
            wts_ptr: wts,
            slots_ptr: slots,
            wh_ptr: wh,
            h_ptr: h,
            mb_ptr: mb,
            step_ptr: step,
            n: to_u32(n, "moe_route n")?,
            k: to_u32(k, "moe_route k")?,
            extra_scale,
            nh: to_u32(nh, "moe_route nh")?,
            h_off: to_u32(h_off, "moe_route h_off")?,
            t_cnt: to_u32(t, "moe_route t")?,
            use_sigmoid: u32::from(sigmoid),
            write_flag: u32::from(use_ev),
        };
        let sync_step = if let Some(sync) = sync_opt {
            let step_view = self.residency.retain_u32_view(step, 2)?;
            Some((sync, step_view))
        } else {
            None
        };
        self.dispatch_builtin("moe", func, &[], args.as_bytes(), [1, 1, 1], [256, 1, 1], 0)?;
        if let Some((sync, step_view)) = sync_step {
            self.scheduler.moe_signal(&self.graph_state, sync, step_view)?;
        } else if mb != 0 {
            self.scheduler.kick(&self.graph_state)?;
            arg_struct!(struct MoeRouteSignalArgs {
                slots_ptr: u64,
                mb_ptr: u64,
                step_ptr: u64,
                kt: u32,
                _pad: u32,
            });
            let sargs = MoeRouteSignalArgs {
                slots_ptr: slots,
                mb_ptr: mb,
                step_ptr: step,
                kt: kt_u32,
                _pad: 0,
            };
            self.dispatch_builtin("moe", "moe_route_signal_op", &[], sargs.as_bytes(), [1, 1, 1], [1, 1, 1], 0)?;
            self.scheduler.kick(&self.graph_state)?;
        }
        Ok(())
    }

    fn moe_combine(&self, x: u64, ye: u64, w: u64, k: usize, sh: u64, sg: u64, mb: u64, y_off: usize, step: u64, slots: u64, n: usize, t: usize) -> anyhow::Result<()> {
        if n == 0 || t == 0 {
            return Ok(());
        }
        if mb != 0 {
            let step_view = self.residency.retain_u32_view(step, 2)?;
            if let Some(sync) = self.find_moe_sync(mb) {
                self.scheduler.moe_wait(&self.graph_state, sync, step_view)?;
            } else {
                let mb_view = self.residency.retain_u32_view(mb, 17)?;
                self.scheduler.wait_mailbox(&self.graph_state, mb_view, step_view)?;
            }
        }
        arg_struct!(struct MoeCombineArgs {
            x_ptr: u64,
            ye_ptr: u64,
            w_ptr: u64,
            sh_ptr: u64,
            sg_ptr: u64,
            mb_ptr: u64,
            step_ptr: u64,
            slots_ptr: u64,
            err_ptr: u64,
            k: u32,
            y_off: u32,
            n: u32,
            nt: u32,
        });
        let args = MoeCombineArgs {
            x_ptr: x,
            ye_ptr: ye,
            w_ptr: w,
            sh_ptr: sh,
            sg_ptr: sg,
            mb_ptr: mb,
            step_ptr: step,
            slots_ptr: slots,
            err_ptr: self.err_buf.addr(),
            k: to_u32(k, "moe_combine k")?,
            y_off: to_u32(y_off, "moe_combine y_off")?,
            n: to_u32(n, "moe_combine n")?,
            nt: to_u32(t, "moe_combine t")?,
        };
        self.dispatch_builtin("moe", "moe_combine_op", &[], args.as_bytes(), [n.div_ceil(256), t, 1], [256, 1, 1], 0)
    }

    fn moe_gate_up_swiglu(
        &self,
        ty: GgmlType,
        rows: usize,
        cols: usize,
        wg: u64,
        wu: u64,
        stride: usize,
        ids: u64,
        n_slots: usize,
        x: u64,
        x_stride: usize,
        xg: usize,
        ge: u64,
    ) -> anyhow::Result<bool> {
        ensure!(
            xg > 0 && n_slots % xg == 0,
            "metal: moe_gate_up_swiglu requires xg > 0 and n_slots % xg == 0 (got n_slots={n_slots}, xg={xg})"
        );
        if self.force_xq
            || rows == 0
            || n_slots == 0
            || !matches!(ty, GgmlType::Q6K)
            || cols % ty.block_elems().max(32) != 0
        {
            return Ok(false);
        }
        let ty_id = Self::quant_ty_id(ty)?;
        let rows_per_sg: u32 = if rows >= 64 && rows % 2 == 0 { 2 } else { 1 };
        arg_struct!(struct MoeGateUpSwigluArgs {
            wg_ptr: u64,
            wu_ptr: u64,
            w_stride: u64,
            ids_ptr: u64,
            x_ptr: u64,
            ge_ptr: u64,
            x_stride: u32,
            rows: u32,
            cols: u32,
            xg: u32,
        });
        let args = MoeGateUpSwigluArgs {
            wg_ptr: wg,
            wu_ptr: wu,
            w_stride: stride as u64,
            ids_ptr: ids,
            x_ptr: x,
            ge_ptr: ge,
            x_stride: to_u32(x_stride, "moe_gate_up_swiglu x_stride")?,
            rows: to_u32(rows, "moe_gate_up_swiglu rows")?,
            cols: to_u32(cols, "moe_gate_up_swiglu cols")?,
            xg: to_u32(xg, "moe_gate_up_swiglu xg")?,
        };
        let simds_per_tg = 2usize;
        let tg_rows = simds_per_tg * rows_per_sg as usize;
        self.dispatch_builtin(
            "gemv",
            "moe_gate_up_swiglu_f32",
            &[MetalConst::U32(0, ty_id), MetalConst::U32(1, 1), MetalConst::U32(2, rows_per_sg)],
            args.as_bytes(),
            [rows.div_ceil(tg_rows), n_slots, 1],
            [simds_per_tg * 32, 1, 1],
            0,
        )?;
        Ok(true)
    }

    fn moe_down_combine(
        &self,
        ty: GgmlType,
        rows: usize,
        cols: usize,
        w: u64,
        stride: usize,
        slots: u64,
        k: usize,
        h: u64,
        ye: u64,
        xq: u64,
        x: u64,
        wh: u64,
        sh: u64,
        sg: u64,
        mb: u64,
        y_off: usize,
        step: u64,
        t: usize,
    ) -> anyhow::Result<()> {
        if rows == 0 || t == 0 {
            return Ok(());
        }
        if mb == 0 && t == 1 && !self.force_xq && xq == 0
            && matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::Q4_0)
            && cols % ty.block_elems().max(32) == 0
        {
            let ty_id = Self::quant_ty_id(ty)?;
            let rows_per_sg: u32 = if rows >= 64 && rows % 2 == 0 { 2 } else { 1 };
            arg_struct!(struct MoeDownCombineArgs {
                w_ptr: u64,
                w_stride: u64,
                slots_ptr: u64,
                h_ptr: u64,
                wh_ptr: u64,
                x_ptr: u64,
                sh_ptr: u64,
                sg_ptr: u64,
                rows: u32,
                cols: u32,
                k: u32,
                _pad: u32,
            });
            let args = MoeDownCombineArgs {
                w_ptr: w,
                w_stride: stride as u64,
                slots_ptr: slots,
                h_ptr: h,
                wh_ptr: wh,
                x_ptr: x,
                sh_ptr: sh,
                sg_ptr: sg,
                rows: to_u32(rows, "moe_down_combine rows")?,
                cols: to_u32(cols, "moe_down_combine cols")?,
                k: to_u32(k, "moe_down_combine k")?,
                _pad: 0,
            };
            let tg_rows = 4 * rows_per_sg as usize;
            return self.dispatch_builtin(
                "gemv",
                "moe_down_combine_f32",
                &[MetalConst::U32(0, ty_id), MetalConst::U32(1, 1), MetalConst::U32(2, rows_per_sg)],
                args.as_bytes(),
                [rows.div_ceil(tg_rows), 1, 1],
                [128, 1, 1],
                0,
            );
        }
        let tk = t.checked_mul(k).ok_or_else(|| anyhow::anyhow!("metal: moe_down_combine t*k overflow"))?;
        self.moe_gemv(ty, rows, cols, w, stride, slots, tk, h, cols, 1, ye, None, xq)?;
        self.scheduler.barrier_next(&self.graph_state);
        self.moe_combine(x, ye, wh, k, sh, sg, mb, y_off, step, slots, rows, t)
    }
}

#[inline]
fn split_f64(v: f64) -> (f32, f32) {
    let hi = v as f32;
    let lo = (v - f64::from(hi)) as f32;
    (hi, lo)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open_metal() -> Option<Metal> {
        match Metal::new_with_kv(0, Some(false), Some("f16"), Some("f16")) {
            Ok(m) => Some(m),
            Err(e) if format!("{e:#}").contains("no Metal device") => None,
            Err(e) => panic!("{e:#}"),
        }
    }

    fn open_metal_xq() -> Option<Metal> {
        match Metal::new_with_kv(0, Some(true), Some("f16"), Some("f16")) {
            Ok(m) => Some(m),
            Err(e) if format!("{e:#}").contains("no Metal device") => None,
            Err(e) => panic!("{e:#}"),
        }
    }

    #[test]
    fn consecutive_watermark_prevents_premature_reclamation() {
        let Some(m) = open_metal() else { return };
        let base_wm = m.residency.completed_watermark();
        let s1 = m.residency.next_submission_id();
        let b1 = m.residency.alloc_shared(64).unwrap();
        drop(b1); // Retired at submission s1
        let s2 = m.residency.next_submission_id();
        assert_eq!(s2, s1 + 1);
        assert!(m.residency.retired_count() >= 1);

        // Out-of-order completion of s2 must NOT advance watermark past s1 or reclaim b1!
        m.residency.mark_completed(s2);
        assert_eq!(m.residency.completed_watermark(), base_wm);
        assert!(m.residency.retired_count() >= 1);

        // Completing s1 advances watermark consecutively through BOTH s1 and s2 and reclaims b1!
        m.residency.mark_completed(s1);
        assert_eq!(m.residency.completed_watermark(), s2);
        assert_eq!(m.residency.retired_count(), 0);
    }

    #[test]
    fn overlapping_dtod_direct_and_graphed() {
        let Some(m) = open_metal() else { return };
        let b: &dyn Backend = &m;

        // Forward overlap (dst > src) and backward overlap (dst < src), both unaligned and 16B aligned.
        for &(src_off, dst_off, len) in &[(0usize, 12, 48), (12, 0, 48), (0, 16, 128), (16, 0, 128)] {
            let init: Vec<u8> = (0..192u8).map(|i| i.wrapping_mul(37).wrapping_add(11)).collect();
            let mut want = init.clone();
            want.copy_within(src_off..src_off + len, dst_off);

            // Direct overlapping dtod
            let buf = b.alloc(init.len()).unwrap();
            b.htod(&init, &buf, 0).unwrap();
            b.dtod(&buf, src_off, &buf, dst_off, len).unwrap();
            let mut got = vec![0u8; init.len()];
            b.dtoh(&buf, 0, &mut got).unwrap();
            assert_eq!(got, want, "direct overlapping dtod ({src_off} -> {dst_off}, len={len})");

            // Graphed overlapping dtod (cold capture + warm replay!)
            let gbuf = b.alloc(init.len()).unwrap();
            let key = ((src_off as u64) << 32) ^ ((dst_off as u64) << 16) ^ (len as u64) ^ 0xbeef;
            for pass in 0..2 {
                b.htod(&init, &gbuf, 0).unwrap();
                b.graph(key, &mut || b.dtod(&gbuf, src_off, &gbuf, dst_off, len)).unwrap();
                let mut ggot = vec![0u8; init.len()];
                b.dtoh(&gbuf, 0, &mut ggot).unwrap();
                assert_eq!(ggot, want, "graphed overlapping dtod pass={pass} ({src_off} -> {dst_off}, len={len})");
            }
            b.graph_drop(key).unwrap();
        }
    }

    #[test]
    fn checked_copy_bounds_and_overflow_rejection() {
        let Some(m) = open_metal() else { return };
        let b: &dyn Backend = &m;
        let buf = b.alloc(64).unwrap();
        let data = vec![1u8; 32];
        let mut out = vec![0u8; 32];

        // Overflowing offsets
        assert!(b.htod(&data, &buf, usize::MAX - 8).is_err());
        assert!(b.dtoh(&buf, usize::MAX - 8, &mut out).is_err());
        assert!(b.dtod(&buf, usize::MAX - 8, &buf, 0, 16).is_err());
        assert!(b.dtod(&buf, 0, &buf, usize::MAX - 8, 16).is_err());

        // Out-of-bounds ranges
        assert!(b.htod(&data, &buf, 40).is_err());
        assert!(b.dtoh(&buf, 40, &mut out).is_err());
        assert!(b.dtod(&buf, 40, &buf, 0, 32).is_err());
        assert!(b.dtod(&buf, 0, &buf, 40, 32).is_err());
    }

    #[test]
    fn share_has_independent_graph_and_batch_state() {
        let Some(m1) = open_metal() else { return };
        let m2_box = m1.share().unwrap();
        let b1: &dyn Backend = &m1;
        let b2: &dyn Backend = m2_box.as_ref();

        let x1 = b1.alloc(16).unwrap();
        let y1 = b1.alloc(16).unwrap();
        let x2 = b2.alloc(16).unwrap();
        let y2 = b2.alloc(16).unwrap();
        let v1 = [1.0f32, 2.0, 3.0, 4.0];
        let v2 = [10.0f32, 20.0, 30.0, 40.0];
        b1.htod(bytemuck_f32(&v1), &x1, 0).unwrap();
        b1.htod(bytemuck_f32(&v1), &y1, 0).unwrap();
        b2.htod(bytemuck_f32(&v2), &x2, 0).unwrap();
        b2.htod(bytemuck_f32(&v2), &y2, 0).unwrap();

        // Record same graph key 42 on both handles with different buffers; clearing m1's graph must not affect m2.
        b1.graph(42, &mut || b1.add(x1.addr(), y1.addr(), 4)).unwrap();
        b2.graph(42, &mut || b2.add(x2.addr(), y2.addr(), 4)).unwrap();
        b1.graph_clear().unwrap();
        assert_eq!(m1.graph_state.graph_count(m1.residency.graph_epoch()), 0);

        // Replaying key 42 on b2 still runs b2's cached graph (adds y2 into x2 again -> 30, 60, 90, 120).
        b2.graph(42, &mut || anyhow::bail!("should replay cached graph on b2, not re-record")).unwrap();
        let mut out2 = [0u8; 16];
        b2.dtoh(&x2, 0, &mut out2).unwrap();
        let got2: Vec<f32> = out2.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got2, vec![30.0, 60.0, 90.0, 120.0]);
    }

    fn bytemuck_f32(s: &[f32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
    }

    #[test]
    fn kernel_dimension_guards_reject_invalid_shapes() {
        let Some(m) = open_metal() else { return };
        let b: &dyn Backend = &m;
        let dummy = b.alloc(256).unwrap();
        let a = dummy.addr();

        // MoE router_topk / moe_route: k == 0 or k > n
        assert!(b.router_topk(a, 8, 0, 1.0, a, a, 1, false).is_err());
        assert!(b.router_topk(a, 8, 9, 1.0, a, a, 1, false).is_err());
        assert!(b.moe_route(a, 8, 0, 1.0, a, a, a, a, a, a, 0, 0, 0, a, 1, 0, false, 0, 0).is_err());
        assert!(b.moe_route(a, 8, 9, 1.0, a, a, a, a, a, a, 0, 0, 0, a, 1, 0, false, 0, 0).is_err());

        // LoRA: group == 0 or rows % group != 0
        assert!(b.lora_rows(a, a, 4, 32, 32, 1, a, 0, 4, a, a, a, 1.0, a, 0, a).is_err());
        assert!(b.lora_rows(a, a, 4, 32, 32, 1, a, 0, 5, a, a, a, 1.0, a, 2, a).is_err());

        // RoPE: odd n_rot, hi > n_rot/2, n_rot > n, qsa_pool n_rot > 128
        assert!(b.rope_pairs(a, 64, 4, 4, 31, a, 10000.0, 0, 15).is_err());
        assert!(b.rope_pairs(a, 64, 4, 4, 32, a, 10000.0, 0, 17).is_err());
        assert!(b.rms_norm_rope(a, 64, a, a, 64, 4, 1e-6, 4, 66, a, 10000.0).is_err());
        assert!(b.qsa_pool(a, a, a, a, a, 4, 130, 10000.0, 1e-6, 0).is_err());

        // Attention: nkv == 0, nh == 0, nh % nkv != 0
        assert!(b.attn_decode_gq(a, a, a, 0, a, a, a, 4, 0, 64, 0.125, 0, 1, 0, 0).is_err());
        assert!(b.attn_decode_gq(a, a, a, 0, a, a, a, 5, 2, 64, 0.125, 0, 1, 0, 0).is_err());
        assert!(b.attn_prefill(a, a, a, 0, a, a, 1, 5, 2, 64, 0.125).is_err());

        // Fused MoE gate/up: xg == 0 or n_slots % xg != 0
        assert!(b.moe_gate_up_swiglu(GgmlType::Q6K, 64, 256, a, a, 256, a, 4, a, 256, 0, a).is_err());
        assert!(b.moe_gate_up_swiglu(GgmlType::Q6K, 64, 256, a, a, 256, a, 5, a, 256, 2, a).is_err());
    }

    #[test]
    fn moe_sync_64bit_timeline_wraps_monotonically() {
        let Some(m) = open_metal() else { return };
        let sync = MetalMoeSync::new(&m.device.0, 0x1000, 64, m.residency.graph_epoch_arc()).unwrap();

        // Near u32::MAX -> wrap to 1 -> skipped sequence 4
        let e1 = sync.next_signal_ev(u32::MAX - 1).unwrap();
        let e2 = sync.next_signal_ev(u32::MAX - 1).unwrap();
        let e3 = sync.next_signal_ev(u32::MAX).unwrap();
        let e4 = sync.next_signal_ev(1).unwrap();
        let w4 = sync.cur_wait_ev(1).unwrap();
        let e5 = sync.next_signal_ev(4).unwrap();

        assert!(e1 < e2);
        assert!(e2 < e3);
        assert!(e3 < e4, "event timeline must stay strictly monotonic across u32::MAX -> 1 rollover");
        assert_eq!(e4, w4);
        assert!(e4 < e5);
        assert_eq!(e4 >> 16, u64::from(u32::MAX) + 1);
        assert_eq!(e5 >> 16, u64::from(u32::MAX) + 4);
    }

    #[test]
    fn moe_sync_ordinal_overflow_and_producer_consumer_rollover() {
        let Some(m) = open_metal() else { return };

        // 1. Ordinal overflow guard: 0..=65534 succeed (65535 calls), 65536th (ord == 65535) errors.
        let sync_ovf = MetalMoeSync::new(&m.device.0, 0x1000, 64, m.residency.graph_epoch_arc()).unwrap();
        let mut last = 0u64;
        for ord in 0..65535u32 {
            let ev = sync_ovf.next_signal_ev(1).expect("ord < 65535 must succeed");
            assert_eq!(ev, sync_ovf.make_ev_64(1, ord));
            assert!(ev > last);
            last = ev;
        }
        assert!(
            sync_ovf.next_signal_ev(1).is_err(),
            "ord == 65535 must error before overflowing 16-bit lane into ev_gen + 1"
        );
        // Advancing to next seq after overflow rejection still works cleanly.
        assert_eq!(sync_ovf.next_signal_ev(2).unwrap(), sync_ovf.make_ev_64(2, 0));

        // 2. End-to-end producer (MetalMoeSync + real MTLSharedEvent) <-> consumer (MoeSync::make_ev_64)
        // across u32::MAX -> 1 rollover including an abandoned forward and skipped sequence numbers.
        let (step_buf, step_raw) = m.residency.alloc_raw_retained(8).unwrap();
        let sync = Arc::new(MetalMoeSync::new(&m.device.0, 0x3000, 64, m.residency.graph_epoch_arc()).unwrap());
        let step_view = m.residency.retain_u32_view(step_buf.addr(), 2).unwrap();

        let consumer_sync = sync.clone();
        let consumer = std::thread::spawn(move || {
            let stop = AtomicBool::new(false);
            let gen_max = u64::from(u32::MAX);
            // Forward seq = u32::MAX, ord = 0 completes normally
            let ev0 = consumer_sync.make_ev_64(gen_max, 0);
            let abort0 = consumer_sync.make_ev_64(gen_max + 1, 0);
            assert!(consumer_sync.wait_gpu(ev0, abort0, &stop), "ord 0 at u32::MAX must complete");
            consumer_sync.signal_gpu(ev0);

            // Forward seq = u32::MAX, ord = 1 is abandoned when GPU rolls over to seq = 1 (gen = u32::MAX + 1)!
            let ev1 = consumer_sync.make_ev_64(gen_max, 1);
            assert!(!consumer_sync.wait_gpu(ev1, abort0, &stop), "abandoned ord 1 must abort cleanly on rollover");

            // Rollover forward seq = 1 -> ev_gen = u32::MAX + 1, ord = 0
            let ev_roll = consumer_sync.make_ev_64(gen_max + 1, 0);
            let abort_roll = consumer_sync.make_ev_64(gen_max + 2, 0);
            assert!(consumer_sync.wait_gpu(ev_roll, abort_roll, &stop), "rollover seq=1 must succeed");
            consumer_sync.signal_gpu(ev_roll);

            // Skipped forward: GPU jumps seq = 1 -> seq = 4 (ev_gen = u32::MAX + 4)
            let ev_skip = consumer_sync.make_ev_64(gen_max + 4, 0);
            let abort_skip = consumer_sync.make_ev_64(gen_max + 5, 0);
            assert!(consumer_sync.wait_gpu(ev_skip, abort_skip, &stop), "post-rollover skipped seq=4 must succeed");
            consumer_sync.signal_gpu(ev_skip);
        });

        let set_seq = |seq: u32| unsafe {
            let p = step_raw.cast::<u32>();
            p.write_volatile(0);
            p.add(1).write_volatile(seq);
        };

        // Step 1: seq = u32::MAX, ord = 0 -> signal GPU event, wait for CPU event
        set_seq(u32::MAX);
        m.scheduler.moe_signal(&m.graph_state, sync.clone(), step_view.clone()).unwrap();
        m.scheduler.moe_wait(&m.graph_state, sync.clone(), step_view.clone()).unwrap();
        m.sync().unwrap();

        // Step 2: abandon ord = 1 of seq = u32::MAX and jump straight to rollover seq = 1
        set_seq(1);
        m.scheduler.moe_signal(&m.graph_state, sync.clone(), step_view.clone()).unwrap();
        m.scheduler.moe_wait(&m.graph_state, sync.clone(), step_view.clone()).unwrap();
        m.sync().unwrap();

        // Step 3: skip seq 2 & 3, signal seq = 4
        set_seq(4);
        m.scheduler.moe_signal(&m.graph_state, sync.clone(), step_view.clone()).unwrap();
        m.scheduler.moe_wait(&m.graph_state, sync.clone(), step_view).unwrap();
        m.sync().unwrap();

        consumer.join().unwrap();
        drop(step_buf);
    }

    #[test]
    fn moe_signal_with_empty_cb_does_not_deadlock() {
        let Some(m) = open_metal() else { return };
        let (step_buf, step_raw) = m.residency.alloc_raw_retained(8).unwrap();
        unsafe {
            let p = step_raw.cast::<u32>();
            p.write_volatile(0);
            p.add(1).write_volatile(1); // seq = 1
        }
        let sync = Arc::new(MetalMoeSync::new(&m.device.0, 0x2000, 64, m.residency.graph_epoch_arc()).unwrap());
        let step_view = m.residency.retain_u32_view(step_buf.addr(), 2).unwrap();
        // Force st.cb == None (exact state reached under STRATA_METAL_SYNC / STRATA_KPROF).
        m.sync().unwrap();
        m.scheduler.moe_signal(&m.graph_state, sync.clone(), step_view).unwrap();

        let stop = AtomicBool::new(false);
        let want = (1u64 << 16) | 1;
        let abort = (2u64 << 16) | 1;
        assert!(sync.wait_gpu(want, abort, &stop), "moe_signal must signal GPU event even when st.cb is None");
        drop(step_buf);
    }

    #[test]
    fn pin_host_refcounts_duplicate_registrations() {
        let Some(m) = open_metal() else { return };
        let page = crate::gguf::sys_page_size();
        // Allocate page-aligned memory via mmap-like aligned Vec padding.
        let mut backing = vec![0u8; page * 3];
        let base = backing.as_ptr() as usize;
        let aligned_off = (page - (base % page)) % page;
        let slice = &mut backing[aligned_off..aligned_off + page];
        slice[0] = 0xAB;

        assert!(m.pin_host(slice).unwrap());
        let addr1 = m.host_ptr(slice).expect("pinned host_ptr must resolve");
        assert!(m.pin_host(slice).unwrap());
        let addr2 = m.host_ptr(slice).expect("re-pinned host_ptr must resolve");
        assert_eq!(addr1, addr2);

        // First unpin decrements refcount 2 -> 1; mapping must remain live.
        m.unpin_host(slice);
        assert_eq!(m.host_ptr(slice), Some(addr1));

        // Second unpin decrements refcount 1 -> 0; mapping is removed and retired cleanly.
        m.unpin_host(slice);
        assert_eq!(m.host_ptr(slice), None);
        m.sync_freed().unwrap();
    }

    #[test]
    fn dispatch_compiled_validates_launch_limits() {
        let Some(m) = open_metal() else { return };
        m.ensure_builtin("ops").unwrap();
        let (pipe, _) = m.get_pipeline("ops", "vec_add", &[], 256, 0).unwrap();
        // Non-multiple of 32 when pipeline promised simd_multiple (256 % 32 == 0)
        assert!(m.dispatch_compiled(&pipe, &[], [1, 1, 1], [33, 1, 1], 0).is_err());
        // Exceeding max threadgroup memory (32768 B on Apple Silicon)
        assert!(m.dispatch_compiled(&pipe, &[], [1, 1, 1], [32, 1, 1], 65536).is_err());
        // Checked threadgroup size overflow
        assert!(m.dispatch_compiled(&pipe, &[], [1, 1, 1], [usize::MAX, 2, 1], 0).is_err());
    }

    #[test]
    fn cross_handle_concurrent_encoder_inserts_barrier() {
        let Some(m1) = open_metal() else { return };
        m1.scheduler.set_concurrent_for_test(true);
        let m2_box = m1.share().unwrap();
        let b1: &dyn Backend = &m1;
        let b2: &dyn Backend = m2_box.as_ref();

        let x = b1.alloc(16).unwrap();
        let y = b1.alloc(16).unwrap();
        let z = b1.alloc(16).unwrap();
        let vx = [1.0f32, 2.0, 3.0, 4.0];
        let vy = [10.0f32, 20.0, 30.0, 40.0];
        b1.htod(bytemuck_f32(&vx), &x, 0).unwrap();
        b1.htod(bytemuck_f32(&vy), &y, 0).unwrap();
        b1.htod(bytemuck_f32(&vx), &z, 0).unwrap();

        let before_all = m1.scheduler.concurrent_barrier_count();
        let before_cross = m1.scheduler.cross_handle_barrier_count();
        // Same-handle batch on b1 should NOT trigger intra-batch or cross-handle barriers; then b2
        // dispatching into the same open concurrent encoder MUST insert a cross-handle buffer barrier!
        b1.batch(&mut || {
            b1.add(x.addr(), y.addr(), 4)?; // x = [11, 22, 33, 44]
            b1.add(z.addr(), y.addr(), 4)   // z = [11, 22, 33, 44]
        }).unwrap();
        assert_eq!(m1.scheduler.concurrent_barrier_count(), before_all, "no barrier inside same-handle batch");
        assert_eq!(m1.scheduler.cross_handle_barrier_count(), before_cross);

        // Handle 2 reads x (written by Handle 1) inside the same active concurrent encoder!
        b2.add(z.addr(), x.addr(), 4).unwrap(); // z = [22, 44, 66, 88]
        assert!(
            m1.scheduler.cross_handle_barrier_count() > before_cross,
            "switching handles within an active concurrent compute encoder must insert a memoryBarrier"
        );
        assert!(m1.scheduler.concurrent_barrier_count() > before_all);

        let mut out = [0u8; 16];
        b2.dtoh(&z, 0, &mut out).unwrap();
        let got: Vec<f32> = out.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, vec![22.0, 44.0, 66.0, 88.0]);
    }

    #[test]
    fn empty_and_failed_graph_replay_preserves_pending_barrier() {
        let Some(m) = open_metal() else { return };
        let b: &dyn Backend = &m;
        let x = b.alloc(16).unwrap();
        let y = b.alloc(16).unwrap();

        // Dispatch an op so a barrier is pending before the next op.
        b.add(x.addr(), y.addr(), 4).unwrap();
        assert!(m.graph_state.needs_barrier(), "dispatch must leave needs_barrier=true");

        // Record & replay an empty graph: incoming pending barrier MUST remain intact!
        b.graph(7001, &mut || Ok(())).unwrap();
        assert!(m.graph_state.needs_barrier(), "empty graph cold capture must preserve pending barrier");
        b.graph(7001, &mut || anyhow::bail!("should replay cached empty graph")).unwrap();
        assert!(m.graph_state.needs_barrier(), "empty graph warm replay must preserve pending barrier");

        // Failed graph capture must also preserve incoming pending barrier.
        assert!(b.graph(7002, &mut || anyhow::bail!("boom")).is_err());
        assert!(m.graph_state.needs_barrier(), "failed graph capture must preserve pending barrier");

        // Actual failed graph replay (cached graph hits Replay, fails inside exec_moe_signal on detached sync)
        // MUST also preserve the incoming pending barrier!
        let (step_buf, step_raw) = m.residency.alloc_raw_retained(8).unwrap();
        unsafe {
            let p = step_raw.cast::<u32>();
            p.write_volatile(0);
            p.add(1).write_volatile(1);
        }
        let step_view = m.residency.retain_u32_view(step_buf.addr(), 2).unwrap();
        // Use an isolated epoch Arc here so detaching exercises failed replay_graph() directly
        // rather than epoch-driven cache invalidation (tested separately).
        let isolated_epoch = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let sync = Arc::new(MetalMoeSync::new(&m.device.0, 0x4000, 64, isolated_epoch).unwrap());
        b.graph(7003, &mut || m.scheduler.moe_signal(&m.graph_state, sync.clone(), step_view.clone())).unwrap();
        sync.detach();
        b.add(x.addr(), y.addr(), 4).unwrap();
        assert!(m.graph_state.needs_barrier(), "dispatch before failed replay must set needs_barrier=true");
        let replay_err = b
            .graph(7003, &mut || anyhow::bail!("must replay cached graph, not re-record"))
            .unwrap_err();
        assert!(
            format!("{replay_err:#}").contains("detached"),
            "expected detached-sync replay error, got: {replay_err:#}"
        );
        assert!(m.graph_state.needs_barrier(), "failed graph replay must preserve pending barrier");
        drop(step_buf);
        b.sync().unwrap();
    }

    #[test]
    fn pin_host_final_unpin_invalidates_graphs_across_shared_handles() {
        let Some(m1) = open_metal() else { return };
        let m2_box = m1.share().unwrap();
        let b1: &dyn Backend = &m1;
        let b2: &dyn Backend = m2_box.as_ref();

        let page = crate::gguf::sys_page_size();
        let mut backing = vec![0u8; page * 3];
        let base = backing.as_ptr() as usize;
        let aligned_off = (page - (base % page)) % page;
        let slice = &mut backing[aligned_off..aligned_off + page];

        assert!(b1.pin_host(slice).unwrap());
        assert!(b1.pin_host(slice).unwrap());

        let x = b1.alloc(16).unwrap();
        let y = b1.alloc(16).unwrap();
        let mut b2_runs = 0usize;
        b1.graph(99, &mut || b1.add(x.addr(), y.addr(), 4)).unwrap();
        b2.graph(99, &mut || {
            b2_runs += 1;
            b2.add(x.addr(), y.addr(), 4)
        }).unwrap();
        assert_eq!(b2_runs, 1);

        // First unpin decrements refcount 2 -> 1: does NOT bump graph_epoch or invalidate b2's graph.
        let epoch_before = m1.residency.graph_epoch();
        b1.unpin_host(slice);
        assert_eq!(m1.residency.graph_epoch(), epoch_before);
        b2.graph(99, &mut || {
            b2_runs += 1;
            b2.add(x.addr(), y.addr(), 4)
        }).unwrap();
        assert_eq!(b2_runs, 1, "non-final unpin must keep cached graph valid");

        // Final unpin on Handle 1 bumps shared graph_epoch and MUST invalidate Handle 2's cached graph!
        b1.unpin_host(slice);
        assert!(m1.residency.graph_epoch() > epoch_before);
        assert_eq!(m1.graph_state.graph_count(m1.residency.graph_epoch()), 0);
        b2.graph(99, &mut || {
            b2_runs += 1;
            b2.add(x.addr(), y.addr(), 4)
        }).unwrap();
        assert_eq!(b2_runs, 2, "final unpin on Handle 1 must invalidate Handle 2's cached graph");
        b1.sync().unwrap();
    }

    #[test]
    fn attn_splits_zero_and_oversized_rope_and_abi_narrowing_rejected() {
        let Some(m) = open_metal() else { return };
        let b: &dyn Backend = &m;
        let dummy = b.alloc(256).unwrap();
        let a = dummy.addr();

        // attn_rows: splits == 0 and splits > ATT_SPLITS rejected
        assert!(b.attn_rows(a, 0, a, a, a, 4, 2, 64, 0.125, 1, 0, 0, a, 0).is_err());
        assert!(b.attn_rows(a, 0, a, a, a, 4, 2, 64, 0.125, 1, 0, 0, a, ATT_SPLITS + 1).is_err());

        // Standalone RoPE: n_rot > stride rejected (both rope_pairs and rope_neox)
        assert!(b.rope_pairs(a, 32, 4, 4, 64, a, 10000.0, 0, 32).is_err());
        assert!(b.rope_pairs(a, 48, 4, 4, 64, a, 10000.0, 0, 16).is_err());
        assert!(b.rope_neox(a, 32, 4, 4, 64, a, 10000.0).is_err());

        // Checked arithmetic + u32/i32 ABI narrowing guards
        assert!(b.kv_store(a, a, a, a, 1 << 20, 1 << 13, a, 64).is_err());
        assert!(b.kv_store(a, a, a, a, usize::MAX, 2, a, 64).is_err());
        assert!(b.moe_combine_seq(a, a, a, a, 2, 0, 0, 1 << 20, 1 << 13).is_err());
        assert!(b.moe_combine_seq(a, a, a, a, 2, 0, 0, usize::MAX, 2).is_err());
        assert!(b.argmax_rows(a, (i32::MAX as usize) + 1, 1, a).is_err());
        assert!(b.quant_xq(a, 32, (u32::MAX as usize) + 1, 1, a).is_err());
    }

    #[test]
    fn error_path_does_not_stall_completion_watermark() {
        let Some(m) = open_metal() else { return };
        m.ensure_builtin("ops").unwrap();
        let (pipe, _) = m.get_pipeline("ops", "vec_add", &[], 256, 0).unwrap();
        let wm0 = m.residency.completed_watermark();

        // Trigger pre-commit error paths (oversized setBytes > 4096 B, bad launch dims)
        let big_args = vec![0u8; 4097];
        assert!(m.dispatch_compiled(&pipe, &big_args, [1, 1, 1], [32, 1, 1], 0).is_err());
        assert!(m.dispatch_compiled(&pipe, &[], [1, 1, 1], [33, 1, 1], 0).is_err());

        // Drop a buffer and run a valid sync; watermark MUST advance cleanly and reclaim retired bufs!
        let tmp = m.alloc(64).unwrap();
        let x = m.alloc(16).unwrap();
        let y = m.alloc(16).unwrap();
        m.add(x.addr(), y.addr(), 4).unwrap();
        drop(tmp);
        m.sync_freed().unwrap();
        assert!(m.residency.completed_watermark() > wm0);
        assert_eq!(m.retired_buffer_count(), 0);
    }

    #[test]
    fn shared_async_error_not_dropped_across_handles_or_on_drop() {
        let Some(m1) = open_metal() else { return };
        let m2_box = m1.share().unwrap();
        let m3_box = m1.share().unwrap();

        let err_sub = m1.residency.current_submission_id() + 100;
        m1.scheduler.inject_async_error_for_test(err_sub, "simulated GPU fault");

        // Dropping Handle 2 calls Metal::drop() -> sync_for_drop(); MUST NOT erase the error for Handle 1 or 3!
        drop(m2_box);

        // Handle 3 syncs and observes the error.
        let r3 = m3_box.sync();
        assert!(r3.is_err(), "Handle 3 must observe injected async error");
        assert!(m3_box.sync().is_ok(), "Handle 3 must not see the same error twice");

        // Handle 1 STILL observes the error despite Handle 2 dropping and Handle 3 syncing!
        let r1 = m1.sync();
        assert!(r1.is_err(), "Handle 1 must still observe injected async error");
        assert!(m1.sync().is_ok(), "Handle 1 must not see the same error twice");
    }

    #[test]
    fn nested_cached_graph_inlines_and_shared_event_rejected_during_capture() {
        let Some(m) = open_metal() else { return };
        let b: &dyn Backend = &m;

        let x = b.alloc(16).unwrap();
        let y = b.alloc(16).unwrap();
        let one = [1.0f32, 1.0, 1.0, 1.0];
        b.htod(bytemuck_f32(&one), &x, 0).unwrap();
        b.htod(bytemuck_f32(&one), &y, 0).unwrap();

        // Pre-cache inner graph (key 10): x += y
        b.graph(10, &mut || b.add(x.addr(), y.addr(), 4)).unwrap();

        // Record outer graph (key 20) that calls cached inner graph (key 10) + another op:
        // must inline key 10 into key 20 in-order (NOT execute key 10 out-of-order during capture!).
        let init = [10.0f32, 20.0, 30.0, 40.0];
        b.htod(bytemuck_f32(&init), &x, 0).unwrap();
        b.graph(20, &mut || {
            b.add(x.addr(), y.addr(), 4)?; // +1
            b.graph(10, &mut || anyhow::bail!("should inline cached inner graph 10"))?; // +1
            b.add(x.addr(), y.addr(), 4) // +1
        }).unwrap();
        let mut out = [0u8; 16];
        b.dtoh(&x, 0, &mut out).unwrap();
        let got: Vec<f32> = out.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, vec![13.0, 23.0, 33.0, 43.0]);

        // Warm replay of outer graph 20 should apply all 3 adds again (+3 -> 16, 26, 36, 46).
        b.graph(20, &mut || anyhow::bail!("should replay cached outer graph 20")).unwrap();
        b.dtoh(&x, 0, &mut out).unwrap();
        let got2: Vec<f32> = out.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got2, vec![16.0, 26.0, 36.0, 46.0]);

        // Explicit one-shot shared-event ops MUST be rejected cleanly during graph capture.
        let ev = m.next_event_value();
        assert!(b.graph(30, &mut || m.commit_and_signal_event(ev)).is_err());
        assert!(b.graph(31, &mut || m.encode_wait_event(ev)).is_err());
    }

    #[test]
    fn recorded_dtod_retains_dropped_source_and_u32_view_checks_alignment() {
        let Some(m) = open_metal() else { return };
        let b: &dyn Backend = &m;

        let dst = b.alloc(16).unwrap();
        let payload = [42.0f32, 43.0, 44.0, 45.0];
        let payload_bytes = bytemuck_f32(&payload);

        // Allocate `src` INSIDE the graph closure and drop it immediately after `dtod`!
        // The recorded graph MUST retain `src`'s Buf owner so warm replay reads live memory.
        b.graph(8801, &mut || {
            let src = b.alloc(16)?;
            // Initialize src via raw host ptr without triggering sync inside graph capture
            let (_, off, base) = m.residency.active_find_ref(src.addr(), 16)?;
            unsafe {
                std::ptr::copy_nonoverlapping(payload_bytes.as_ptr(), (base + off) as *mut u8, 16);
            }
            b.dtod(&src, 0, &dst, 0, 16)
        }).unwrap();

        // Zero dst and replay recorded graph 8801 after `src` was dropped!
        let zeros = [0u8; 16];
        b.htod(&zeros, &dst, 0).unwrap();
        b.graph(8801, &mut || anyhow::bail!("should replay cached dtod graph")).unwrap();
        let mut out = [0u8; 16];
        b.dtoh(&dst, 0, &mut out).unwrap();
        assert_eq!(&out, payload_bytes);

        // Verify retain_u32_view rejects unaligned and out-of-bounds addresses
        let buf = b.alloc(16).unwrap();
        assert!(m.residency.retain_u32_view(buf.addr(), 4).is_ok());
        assert!(m.residency.retain_u32_view(buf.addr() + 1, 1).is_err(), "unaligned address must be rejected");
        assert!(m.residency.retain_u32_view(buf.addr() + 12, 2).is_err(), "out-of-bounds word count must be rejected");
    }

    #[test]
    fn composite_ops_insert_internal_barriers_in_concurrent_batch_and_graph() {
        let Some(m) = open_metal_xq() else { return };
        m.scheduler.set_concurrent_for_test(true);
        let b: &dyn Backend = &m;

        let x = b.alloc(256).unwrap();
        let w = b.alloc(256).unwrap();
        let z = b.alloc(256).unwrap();
        let o = b.alloc(256).unwrap();
        let xq = b.alloc(256).unwrap();
        let out_i32 = b.alloc(64).unwrap();
        let mw = b.alloc(256).unwrap();
        let ids = b.alloc(16).unwrap();
        let y = b.alloc(128).unwrap();
        let ov = b.alloc(128).unwrap();

        let ones = vec![1.0f32; 32];
        b.htod(bytemuck_f32(&ones), &x, 0).unwrap();
        b.htod(bytemuck_f32(&ones), &w, 0).unwrap();
        b.htod(bytemuck_f32(&ones), &z, 0).unwrap();
        b.htod(bytemuck_f32(&ones), &o, 0).unwrap();

        // 7 composite ops, each requiring 1 internal barrier between producer and consumer dispatches:
        // 1. norm_gate_q (non-32 fallback), 2. norm_gate_sig (non-32 fallback),
        // 3. rms_norm_q (non-32 fallback), 4. rms_norm_streams (non-32 fallback),
        // 5. argmax_rows, 6. moe_gemv (force_xq=true), 7. overlapping dtod.
        const EXPECTED_INTERNAL_BARRIERS: u64 = 7;
        let run_all = || -> anyhow::Result<()> {
            let _ = b.norm_gate_q(o.addr(), w.addr(), z.addr(), 16, 2, 1e-6, xq.addr())?;
            let _ = b.norm_gate_sig(o.addr(), w.addr(), z.addr(), 16, 2, 1e-6, xq.addr())?;
            b.rms_norm_q(x.addr(), 16, w.addr(), o.addr(), 16, 16, 2, 1e-6, xq.addr(), 0)?;
            b.rms_norm_streams(x.addr(), w.addr(), o.addr(), 16, 2, 1, 1e-6, xq.addr())?;
            b.argmax_rows(x.addr(), 32, 1, out_i32.addr())?;
            b.moe_gemv(GgmlType::Q8_0, 4, 32, mw.addr(), 4 * 34, ids.addr(), 1, x.addr(), 32, 1, y.addr(), None, 0)?;
            b.dtod(&ov, 0, &ov, 16, 64)?;
            Ok(())
        };

        // Direct batch (fresh handle, no entry barrier): exactly 7 internal barriers.
        let c0 = m.scheduler.concurrent_barrier_count();
        b.batch(&mut || run_all()).unwrap();
        let c1 = m.scheduler.concurrent_barrier_count();
        assert_eq!(
            c1 - c0,
            EXPECTED_INTERNAL_BARRIERS,
            "direct batch must emit 1 internal concurrent barrier per composite op"
        );
        b.sync().unwrap();

        // Cold graph capture + replay (1 entry barrier from prior batch + 7 internal barriers).
        let c2 = m.scheduler.concurrent_barrier_count();
        b.graph(9100, &mut || b.batch(&mut || run_all())).unwrap();
        let c3 = m.scheduler.concurrent_barrier_count();
        assert_eq!(
            c3 - c2,
            EXPECTED_INTERNAL_BARRIERS + 1,
            "cold graph replay must emit entry barrier + all internal barriers"
        );

        // Warm graph replays inside batch: 1st consumes entry barrier (1 + 7), 2nd has no entry barrier (7).
        let c4 = m.scheduler.concurrent_barrier_count();
        b.batch(&mut || {
            b.graph(9100, &mut || anyhow::bail!("must replay cached graph (1st)"))?;
            b.graph(9100, &mut || anyhow::bail!("must replay cached graph (2nd)"))
        }).unwrap();
        let c5 = m.scheduler.concurrent_barrier_count();
        assert_eq!(
            c5 - c4,
            2 * EXPECTED_INTERNAL_BARRIERS + 1,
            "warm graph replays inside batch must preserve all internal concurrent barriers"
        );
        b.sync().unwrap();
    }

    #[test]
    fn moe_sync_detach_bumps_graph_epoch_and_invalidates_graphs() {
        let Some(m1) = open_metal() else { return };
        let m2_box = m1.share().unwrap();
        let b1: &dyn Backend = &m1;
        let b2: &dyn Backend = m2_box.as_ref();

        let sync = b1.moe_sync_for(0x5000, 64).expect("moe_sync_for must succeed");
        let x = b1.alloc(16).unwrap();
        let y = b1.alloc(16).unwrap();
        let mut b2_runs = 0usize;
        b1.graph(7100, &mut || b1.add(x.addr(), y.addr(), 4)).unwrap();
        b2.graph(7100, &mut || {
            b2_runs += 1;
            b2.add(x.addr(), y.addr(), 4)
        }).unwrap();
        assert_eq!(b2_runs, 1);

        let epoch_before = m1.residency.graph_epoch();
        sync.detach();
        assert!(
            m1.residency.graph_epoch() > epoch_before,
            "MetalMoeSync::detach() must increment shared graph_epoch"
        );
        assert_eq!(m1.graph_state.graph_count(m1.residency.graph_epoch()), 0);
        b2.graph(7100, &mut || {
            b2_runs += 1;
            b2.add(x.addr(), y.addr(), 4)
        }).unwrap();
        assert_eq!(b2_runs, 2, "sibling handle graph must be invalidated after MetalMoeSync::detach()");
        b1.sync().unwrap();
    }

    #[test]
    fn unpin_host_does_not_swallow_async_error_for_self() {
        let Some(m) = open_metal() else { return };
        let page = crate::gguf::sys_page_size();
        let mut backing = vec![0u8; page * 3];
        let base = backing.as_ptr() as usize;
        let aligned_off = (page - (base % page)) % page;
        let slice = &mut backing[aligned_off..aligned_off + page];

        assert!(m.pin_host(slice).unwrap());
        let err_sub = m.residency.current_submission_id() + 50;
        m.scheduler.inject_async_error_for_test(err_sub, "injected fault before unpin");

        // Final unpin drains GPU work via sync_for_drop() and MUST NOT consume the error for `self`.
        m.unpin_host(slice);
        let r = m.sync();
        assert!(r.is_err(), "unpin_host() must not swallow recorded async error for self");
        assert!(format!("{:#}", r.unwrap_err()).contains("injected fault before unpin"));
        assert!(m.sync().is_ok(), "subsequent sync after observing error must succeed");
    }

    #[test]
    fn async_error_state_handles_out_of_order_sub_ids_without_dropping_lower_ids() {
        let Some(m) = open_metal() else { return };
        let hid = m.graph_state.handle_id();
        let base = m.residency.completed_watermark();

        // Higher sub_id completes with error while lower sub_id (base + 1) is still in flight (watermark == base).
        m.scheduler.inject_async_error_for_test(base + 2, "higher sub_id error");
        let err_hi = m.scheduler.take_async_error_for_test(hid, base).unwrap_err();
        assert!(format!("{err_hi:#}").contains("higher sub_id error"));
        assert!(
            m.scheduler.take_async_error_for_test(hid, base).is_ok(),
            "same above-watermark error must not repeat"
        );

        // Lower sub_id (base + 1) now fails out of order and watermark catches up to base + 2.
        m.scheduler.inject_async_error_for_test(base + 1, "lower sub_id error");
        let err_lo = m.scheduler.take_async_error_for_test(hid, base + 2).unwrap_err();
        assert!(
            format!("{err_lo:#}").contains("lower sub_id error"),
            "out-of-order lower sub_id error must not be skipped or prematurely pruned"
        );
        assert!(m.scheduler.take_async_error_for_test(hid, base + 2).is_ok());
        assert_eq!(m.scheduler.async_error_count_for_test(), 0, "observed errors <= watermark must prune");

        // Verify bounded cap on retained errors (<= 64 entries).
        for i in 0..70u64 {
            m.scheduler.inject_async_error_for_test(base + 100 + i, "overflow fault");
        }
        assert!(m.scheduler.async_error_count_for_test() <= 64);
        let _ = m.scheduler.take_async_error_for_test(hid, base + 200);
        assert_eq!(m.scheduler.async_error_count_for_test(), 0);
    }

    #[test]
    fn situ_tot_rows_and_grid_u32_limits_rejected() {
        let Some(m) = open_metal() else { return };
        let b: &dyn Backend = &m;
        let dummy = b.alloc(256).unwrap();
        let a = dummy.addr();

        // situ: total = n * rows > u32::MAX (while n and rows individually fit in u32)
        assert!(b.situ(a, 1 << 20, 1 << 13, a, 1.0, 0.0).is_err());

        // dispatch_gemvq_pair: tot_rows = rows_a + rows2 > u32::MAX and usize overflow
        let t1 = GpuTensor::new(GgmlType::F32, (u32::MAX as usize) - 10, 32, dummy.clone());
        let t2 = GpuTensor::new(GgmlType::F32, 20, 32, dummy.clone());
        assert!(b.gemvq2(&t1, &t2, a, 32, 0, a, a, 1).is_err());
        let t_max = GpuTensor::new(GgmlType::F32, usize::MAX, 32, dummy.clone());
        assert!(b.gemvq2(&t_max, &t2, a, 32, 0, a, a, 1).is_err());

        // CommandScheduler::dispatch: any grid dim > u32::MAX rejected
        m.ensure_builtin("ops").unwrap();
        let (pipe, _) = m.get_pipeline("ops", "vec_add", &[], 256, 0).unwrap();
        assert!(m.dispatch_compiled(&pipe, &[], [(u32::MAX as usize) + 1, 1, 1], [32, 1, 1], 0).is_err());
        assert!(m.dispatch_compiled(&pipe, &[], [1, (u32::MAX as usize) + 1, 1], [32, 1, 1], 0).is_err());
        assert!(m.dispatch_compiled(&pipe, &[], [1, 1, (u32::MAX as usize) + 1], [32, 1, 1], 0).is_err());

        // dispatch_attn_decode_full: nh * nt > u32::MAX rejected
        assert!(b.attn_decode_gq(a, a, a, 0, a, a, a, 1 << 16, 1 << 16, 64, 0.125, 0, 1 << 17, 0, 0).is_err());

        // host_mailbox: words * 4 overflow rejected
        assert!(b.host_mailbox(usize::MAX).is_err());
    }
}
