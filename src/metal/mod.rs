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

use encode::{CommandScheduler, MetalMoeSync};
use pipeline::{CompiledPipeline, MetalConst, PipelineManager};
use residency::{ResidencyManager, SendSync};

#[derive(Default)]
struct Scratch {
    xq: Option<Buf>,
    argmax_part: Option<Buf>,
    pf_tmp: Option<Buf>,
    pf_part: Option<Buf>,
    pf_step: Option<Buf>,
}

/// Native Metal GPU backend.
pub struct Metal {
    device: SendSync<Retained<ProtocolObject<dyn MTLDevice>>>,
    name: String,
    residency: Arc<ResidencyManager>,
    pipelines: Arc<PipelineManager>,
    scheduler: Arc<CommandScheduler>,
    scratch: Mutex<Scratch>,
    margin: AtomicUsize,
    err_buf: Buf,
    err_ptr: usize,
    iq_tab: Buf,
    moe_syncs: Mutex<Vec<Arc<MetalMoeSync>>>,
    stalled: AtomicBool,
    kv_k_mode: u32,
    kv_v_mode: u32,
    force_xq: bool,
}

impl Metal {
    pub fn new(device_index: usize) -> anyhow::Result<Self> {
        let force_xq = std::env::var("STRATA_METAL_XQ").ok().as_deref() == Some("1");
        Self::new_with_xq(device_index, force_xq)
    }

    pub fn new_with_xq(device_index: usize, force_xq: bool) -> anyhow::Result<Self> {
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
        let (kv_k_mode, kv_v_mode) = (crate::cuda::kv_k_mode(), crate::cuda::kv_v_mode());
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
        Ok(Self {
            device: SendSync(device),
            name,
            residency,
            pipelines,
            scheduler,
            scratch: Mutex::new(Scratch::default()),
            margin: AtomicUsize::new(0),
            err_buf,
            err_ptr: err_raw as usize,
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

    fn scratch_alloc(&self, pick: impl FnOnce(&mut Scratch) -> &mut Option<Buf>, bytes: usize) -> anyhow::Result<u64> {
        let need = bytes.max(16);
        let mut sc = self.scratch.lock().unwrap();
        let slot = pick(&mut sc);
        if slot.as_ref().is_none_or(|b| b.len() < need) {
            *slot = Some(self.residency.alloc_shared(need)?);
        }
        Ok(slot.as_ref().unwrap().addr())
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
        let align_req = a.ty.block_elems().max(32);
        ensure!(cols % align_req == 0, "metal: gemv {} cols {cols} must be a multiple of {align_req}", a.ty.name());

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct GemvArgs {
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
            _pad: u32,
        }

        let rows2 = b.map_or(0usize, |m| m.rows);
        let tot_rows = rows_a + rows2;
        let w2_ptr = b.map_or(0u64, |m| m.ptr);
        let sc2 = b.map_or(1.0f32, |m| m.scale);

        let is_float = a.ty.float_x();
        let use_xq = !is_float && (xq != 0 || self.force_xq);
        let xq_buf = if !is_float && xq == 0 && self.force_xq {
            let need = nt * cols * 9 / 8;
            let buf_ptr = self.scratch_alloc(|s| &mut s.xq, need)?;
            self.quant_xq(x, x_stride, cols, nt, buf_ptr)?;
            self.scheduler.barrier_next();
            buf_ptr
        } else {
            xq
        };

        for t0 in (0..nt).step_by(4) {
            let cur_nt = 4.min(nt - t0);
            let ya_off = ya + (t0 * ya_stride * 4) as u64;
            let yb_off = if rows2 > 0 { yb + (t0 * yb_stride * 4) as u64 } else { 0 };
            if use_xq {
                let x_data = xq_buf + (t0 * cols) as u64;
                let x_scales = xq_buf + (nt * cols + t0 * (cols / 32) * 4) as u64;
                let args = GemvArgs {
                    w_ptr: a.ptr,
                    x_ptr: x_data,
                    xd_ptr: x_scales,
                    y_ptr: ya_off,
                    w2_ptr,
                    y2_ptr: yb_off,
                    tab_ptr: self.iq_tab.addr(),
                    ids_ptr: ids,
                    x_stride: cols as u32,
                    y_stride: ya_stride as u32,
                    y2_stride: yb_stride as u32,
                    rows: rows_a as u32,
                    rows2: rows2 as u32,
                    cols: cols as u32,
                    sc1: a.scale,
                    sc2,
                    silu_sc,
                    _pad: 0,
                };
                self.dispatch_builtin(
                    "gemv",
                    "gemv_q_xq",
                    &[MetalConst::U32(0, ty_id), MetalConst::U32(1, cur_nt as u32)],
                    struct_bytes(&args),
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
                let x_off = x + (t0 * x_stride * 4) as u64;
                let args = GemvArgs {
                    w_ptr: a.ptr,
                    x_ptr: x_off,
                    xd_ptr: 0,
                    y_ptr: ya_off,
                    w2_ptr,
                    y2_ptr: yb_off,
                    tab_ptr: self.iq_tab.addr(),
                    ids_ptr: ids,
                    x_stride: x_stride as u32,
                    y_stride: ya_stride as u32,
                    y2_stride: yb_stride as u32,
                    rows: rows_a as u32,
                    rows2: rows2 as u32,
                    cols: cols as u32,
                    sc1: a.scale,
                    sc2,
                    silu_sc,
                    _pad: 0,
                };
                if use_split_k {
                    self.dispatch_builtin(
                        "gemv",
                        "gemv_q_f32_sk",
                        &[MetalConst::U32(0, ty_id)],
                        struct_bytes(&args),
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
                        struct_bytes(&args),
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
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RmsNormArgs {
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
        }
        let args = RmsNormArgs {
            x_ptr: x,
            w_ptr: w,
            o_ptr: out,
            q_ptr: xq,
            res_ptr: res,
            step_ptr: 0,
            v_ptr: 0,
            kc_ptr: 0,
            vc_ptr: 0,
            kvt_ptr: 0,
            x_stride: x_stride as u32,
            out_stride: out_stride as u32,
            n: n as u32,
            per: 1,
            n_rot: 0,
            eps,
            ts_hi: 0.0,
            ts_lo: 0.0,
        };
        self.dispatch_builtin("ops", "rms_norm_q", &[], struct_bytes(&args), [rows, 1, 1], [256, 1, 1], 0)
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
        if rows == 0 {
            return Ok(());
        }
        let has_kv = kc != 0 || (kvt != 0 && v != 0);
        if has_kv {
            let qkv = self.kv_k_mode > 0 || self.kv_v_mode > 0;
            let turbo = self.kv_k_mode >= 4 || self.kv_v_mode >= 4;
            ensure!(!qkv || n % 32 == 0, "metal: quantized KV cache requires head_dim % 32 == 0 (got {n})");
            ensure!(!turbo || n % 128 == 0, "metal: turbo KV cache requires head_dim % 128 == 0 (got {n})");
        }
        let ts = (f64::from(base)).powf(-2.0 / n_rot as f64);
        let (ts_hi, ts_lo) = split_f64(ts);
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RmsNormArgs {
            x_ptr: u64, w_ptr: u64, o_ptr: u64, q_ptr: u64, res_ptr: u64, step_ptr: u64,
            v_ptr: u64, kc_ptr: u64, vc_ptr: u64, kvt_ptr: u64, x_stride: u32, out_stride: u32, n: u32,
            per: u32, n_rot: u32, eps: f32, ts_hi: f32, ts_lo: f32,
        }
        let args = RmsNormArgs {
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
            x_stride: x_stride as u32,
            out_stride: n as u32,
            n: n as u32,
            per: per as u32,
            n_rot: n_rot as u32,
            eps,
            ts_hi,
            ts_lo,
        };
        self.dispatch_builtin(
            "ops",
            "rms_norm_rope_kv",
            &[MetalConst::U32(1, self.kv_k_mode), MetalConst::U32(2, self.kv_v_mode)],
            struct_bytes(&args),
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
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QuantXqArgs {
            x_ptr: u64,
            u_ptr: u64,
            out_ptr: u64,
            x_stride: u32,
            n: u32,
        }
        let args = QuantXqArgs {
            x_ptr: x,
            u_ptr: u,
            out_ptr: out,
            x_stride: x_stride as u32,
            n: n as u32,
        };
        self.dispatch_builtin("ops", "quant_xq", &[], struct_bytes(&args), [n.div_ceil(256), nt, 1], [32, 1, 1], 0)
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
        ensure!(matches!(hd, 64 | 128 | 256 | 512), "metal: attn_decode hd={hd} unsupported");
        let turbo = self.kv_k_mode >= 4 || self.kv_v_mode >= 4;
        ensure!(!turbo || hd % 128 == 0, "metal: turbo KV cache requires head_dim % 128 == 0 (got {hd})");
        let per = hd / 32;
        let g = [4usize, 2, 1]
            .into_iter()
            .find(|&g| (nh / nkv) % g == 0 && g * per <= 16)
            .unwrap_or(1);
        let pz = nh * splits * (hd + 2);

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct AttnDecodeArgs {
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
        }
        let dargs = AttnDecodeArgs {
            q_ptr: q,
            kc_ptr: kc,
            vc_ptr: vc,
            part_ptr: part,
            step_ptr: step,
            sel_ptr: sel,
            kvt_ptr: kvt,
            sst: sst as u32,
            nh: nh as u32,
            nkv: nkv as u32,
            scale,
            gq_min,
            pz: pz as u32,
            nt: nt as u32,
            win: win as i32,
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
                    struct_bytes(&dargs),
                    [nh * nt, ATT_SPLITS_1, 1],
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
                    struct_bytes(&dargs),
                    [(nh / g) * nt, splits, 1],
                    [256, 1, 1],
                    smem,
                )?;
            }
            Ok(())
        })?;

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct AttnMergeArgs {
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
        }
        let margs = AttnMergeArgs {
            part_ptr: part,
            qg_ptr: qg,
            out_ptr: out,
            step_ptr: step,
            xq_ptr: xq,
            sink_ptr: sink,
            hd: hd as u32,
            ns: splits as u32,
            ns1: ATT_SPLITS_1 as u32,
            gq_min,
        };
        self.dispatch_builtin(
            "attn",
            "attn_merge_op",
            &[MetalConst::U32(4, self.kv_v_mode)],
            struct_bytes(&margs),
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
        let tg_threads = threads[0] * threads[1] * threads[2];
        let (pipe, _) = self
            .pipelines
            .get_or_create_pipeline(lib_name, func_name, constants, tg_threads, dynamic_smem)?;
        self.scheduler.dispatch(&pipe, args, grid, threads, dynamic_smem)
    }

    pub fn dispatch_compiled(
        &self,
        pipe: &CompiledPipeline,
        args: &[u8],
        grid: [usize; 3],
        threads: [usize; 3],
        dynamic_smem: usize,
    ) -> anyhow::Result<()> {
        self.scheduler.dispatch(pipe, args, grid, threads, dynamic_smem)
    }

    pub fn sync_timed(&self) -> anyhow::Result<Option<std::time::Duration>> {
        self.scheduler.sync_timed()
    }

    pub fn shared_event(&self) -> Retained<ProtocolObject<dyn MTLSharedEvent>> {
        self.scheduler.shared_event()
    }

    pub fn next_event_value(&self) -> u64 {
        self.scheduler.next_event_value()
    }

    pub fn commit_and_signal_event(&self, value: u64) -> anyhow::Result<()> {
        self.scheduler.commit_and_signal_event(value)
    }

    pub fn encode_wait_event(&self, value: u64) -> anyhow::Result<()> {
        self.scheduler.encode_wait_event(value)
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
        let _ = self.scheduler.sync();
        if Arc::strong_count(&self.scheduler) == 1 {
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

    fn device(&self) -> String {
        self.name.clone()
    }

    fn share(&self) -> anyhow::Result<Box<dyn Backend>> {
        let (err_buf, err_raw) = self.residency.alloc_raw_retained(16)?;
        unsafe { std::ptr::write_bytes(err_raw, 0, 16); }
        let (tab_bytes, _) = crate::vulkan::iq_tables();
        let (iq_tab, tab_raw) = self.residency.alloc_raw_retained(tab_bytes.len())?;
        unsafe { std::ptr::copy_nonoverlapping(tab_bytes.as_ptr(), tab_raw, tab_bytes.len()); }
        Ok(Box::new(Self {
            device: self.device.clone(),
            name: self.name.clone(),
            residency: self.residency.clone(),
            pipelines: self.pipelines.clone(),
            scheduler: self.scheduler.clone(),
            scratch: Mutex::new(Scratch::default()),
            margin: AtomicUsize::new(self.margin.load(Ordering::Relaxed)),
            err_buf,
            err_ptr: err_raw as usize,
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
        let margin = self.margin.load(Ordering::Relaxed);
        if bytes >= (1 << 20) && margin > 0 {
            let (free, _) = self.mem_info()?;
            crate::backend::check_margin(bytes, free, margin)?;
        }
        self.residency.alloc_shared(bytes)
    }

    fn set_vram_margin(&self, bytes: usize) {
        self.margin.store(bytes, Ordering::Relaxed);
    }

    fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.scheduler.sync()?;
        let (_, buf_off, host_base) = self.residency.active_find_ref(dst.addr(), off + src.len())?;
        let dst_ptr = (host_base + buf_off + off) as *mut u8;
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst_ptr, src.len()) };
        Ok(())
    }

    fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.scheduler.sync()?;
        self.check_and_reset_err();
        let (_, buf_off, host_base) = self.residency.active_find_ref(src.addr(), off + dst.len())?;
        let src_ptr = (host_base + buf_off + off) as *const u8;
        unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst.as_mut_ptr(), dst.len()) };
        Ok(())
    }

    fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let src_ptr = src.addr() + src_off as u64;
        let dst_ptr = dst.addr() + dst_off as u64;
        if src_ptr == dst_ptr {
            return Ok(());
        }
        let b = bytes as u64;
        let overlaps = src_ptr < dst_ptr + b && dst_ptr < src_ptr + b;
        if overlaps {
            let (sbuf, soff, _) = self.residency.active_find_ref(src.addr(), src_off + bytes)?;
            let (dbuf, doff, _) = self.residency.active_find_ref(dst.addr(), dst_off + bytes)?;
            // Flush prior compute writes to SLC before Blit DMA reads/writes overlapping regions.
            self.scheduler.kick()?;
            return self.scheduler.dtod(&sbuf, soff + src_off, &dbuf, doff + dst_off, bytes);
        }
        let (mode, count) = if ((src_ptr | dst_ptr | b) & 15) == 0 {
            (0u32, bytes / 16)
        } else if ((src_ptr | dst_ptr | b) & 3) == 0 {
            (1u32, bytes / 4)
        } else {
            (2u32, bytes)
        };
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct CopyBytesArgs { src_ptr: u64, dst_ptr: u64, count: u64, mode: u32, _pad: u32 }
        let args = CopyBytesArgs { src_ptr, dst_ptr, count: count as u64, mode, _pad: 0 };
        self.dispatch_builtin("ops", "copy_bytes_op", &[], struct_bytes(&args), [count.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn memset(&self, dst: &Buf) -> anyhow::Result<()> {
        let bytes = dst.len();
        if bytes == 0 {
            return Ok(());
        }
        let dst_ptr = dst.addr();
        let b = bytes as u64;
        let (mode, count) = if ((dst_ptr | b) & 15) == 0 {
            (0u32, bytes / 16)
        } else if ((dst_ptr | b) & 3) == 0 {
            (1u32, bytes / 4)
        } else {
            (2u32, bytes)
        };
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ZeroBytesArgs { dst_ptr: u64, count: u64, mode: u32, _pad: u32 }
        let args = ZeroBytesArgs { dst_ptr, count: count as u64, mode, _pad: 0 };
        self.dispatch_builtin("ops", "zero_bytes_op", &[], struct_bytes(&args), [count.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn mem_info(&self) -> anyhow::Result<(usize, usize)> {
        let total_gpu = self.device.0.recommendedMaxWorkingSetSize() as usize;
        let used_gpu = self.device.0.currentAllocatedSize().max(self.residency.pool_bytes());
        let h_gpu = total_gpu.saturating_sub(used_gpu);
        let h_sys = crate::memory::available_ram().map_or(h_gpu, |r| r as usize);
        let reserve = std::env::var("STRATA_METAL_RESERVE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(0, |mb| mb << 20);
        // `recommendedMaxWorkingSetSize` already excludes macOS's OS reserve and `available_ram`
        // excludes active/wired/compressed memory; `GpuModel` applies `--vram-margin` and scratch
        // headroom on top, matching Vulkan UMA iGPU budgeting without subtracting an extra fixed reserve.
        let free = h_gpu.min(h_sys).saturating_sub(reserve);
        let total = crate::memory::total_ram().map_or(total_gpu, |r| (r as usize).min(total_gpu));
        Ok((free.min(total), total))
    }

    fn sync(&self) -> anyhow::Result<()> {
        self.scheduler.sync()?;
        self.check_and_reset_err();
        Ok(())
    }

    fn sync_freed(&self) -> anyhow::Result<()> {
        self.scheduler.sync()?;
        self.check_and_reset_err();
        self.residency.reclaim_completed();
        Ok(())
    }

    fn kick(&self) -> anyhow::Result<()> {
        self.scheduler.kick()
    }

    fn pin_host(&self, data: &[u8]) -> anyhow::Result<bool> {
        self.residency.pin_host(data)
    }

    fn unpin_host(&self, data: &[u8]) {
        self.residency.unpin_host(data)
    }

    fn host_ptr(&self, data: &[u8]) -> Option<u64> {
        self.residency.host_ptr(data)
    }

    fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
        let (buf, ptr) = self.residency.alloc_raw_retained(4 * words.max(1))?;
        Ok((buf, ptr.cast()))
    }

    fn moe_sync_for(&self, mb_addr: u64, bytes: usize) -> Option<Arc<dyn MoeSync>> {
        let sync = Arc::new(MetalMoeSync::new(&self.device.0, mb_addr, bytes).ok()?);
        let mut syncs = self.moe_syncs.lock().unwrap();
        syncs.retain(|s| !s.is_detached());
        syncs.push(sync.clone());
        Some(sync)
    }

    fn batch(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        self.scheduler.batch(f)
    }

    fn batch_overlaps(&self) -> bool {
        true
    }

    fn graph(&self, key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        self.scheduler.graph(key, f)
    }

    fn graph_drop(&self, key: u64) -> anyhow::Result<()> {
        self.scheduler.graph_drop(key);
        Ok(())
    }

    fn graph_clear(&self) -> anyhow::Result<()> {
        self.scheduler.graph_clear();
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
        if rows == 0 || rank == 0 || n_out == 0 {
            return Ok(());
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct LoraAArgs {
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
        }
        let a_args = LoraAArgs {
            a_ptr: a,
            x_ptr: x,
            xq_ptr: xq,
            ids_ptr: ids,
            gate_ptr: gate,
            tmp_ptr: tmp,
            rank: rank as u32,
            n: n as u32,
            nexp: nexp as u32,
            rows: rows as u32,
        };
        self.dispatch_builtin("ops", "lora_a_op", &[], struct_bytes(&a_args), [rows, rank, 1], [128, 1, 1], 0)?;

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct LoraBArgs {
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
        }
        let b_args = LoraBArgs {
            b_ptr: b,
            ids_ptr: ids,
            gate_ptr: gate,
            wts_ptr: wts,
            tmp_ptr: tmp,
            y_ptr: y,
            row_ids_ptr: row_ids,
            rank: rank as u32,
            ne: n_out as u32,
            b_rows: b_rows as u32,
            nexp: nexp as u32,
            group: group as u32,
            mult,
        };
        self.dispatch_builtin("ops", "lora_b_op", &[], struct_bytes(&b_args), [rows / group, n_out.div_ceil(256), 1], [256, 1, 1], 0)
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
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct GemmArgs {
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
        }
        let args = GemmArgs {
            w_ptr: 0,
            tiles_ptr: tiles_dev,
            x_ptr: x,
            xrow_ptr: xrow,
            y_ptr: y,
            tab_ptr: self.iq_tab.addr(),
            rows: rows as u32,
            cols: cols as u32,
            n_m: 0,
            x_stride: x_stride as u32,
            y_stride: y_stride as u32,
            act: (act & 3) as u32,
            scale: 1.0,
        };
        if max_cnt <= 16 {
            self.dispatch_builtin(
                "gemm",
                "gemm_op_m16",
                &[MetalConst::U32(0, ty_id)],
                struct_bytes(&args),
                [rows.div_ceil(64), n_tiles, 1],
                [128, 1, 1],
                0,
            )
        } else {
            self.dispatch_builtin(
                "gemm",
                "gemm_op_m32",
                &[MetalConst::U32(0, ty_id)],
                struct_bytes(&args),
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
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct GemmArgs {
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
        }
        let args = GemmArgs {
            w_ptr: 0,
            tiles_ptr: tiles,
            x_ptr: x,
            xrow_ptr: xrow,
            y_ptr: y,
            tab_ptr: self.iq_tab.addr(),
            rows: rows as u32,
            cols: cols as u32,
            n_m: 0,
            x_stride: x_stride as u32,
            y_stride: y_stride as u32,
            act: (act & 3) as u32,
            scale: 1.0,
        };
        self.dispatch_builtin(
            "gemm",
            "gemm_op",
            &[MetalConst::U32(0, ty_id)],
            struct_bytes(&args),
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
        if w.cols % align_req == 0 {
            let ty_id = Self::quant_ty_id(w.ty)?;
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct GemmArgs {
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
            }
            let args = GemmArgs {
                w_ptr: w.ptr,
                tiles_ptr: 0,
                x_ptr: x,
                xrow_ptr: 0,
                y_ptr: y,
                tab_ptr: self.iq_tab.addr(),
                rows: w.rows as u32,
                cols: w.cols as u32,
                n_m: n as u32,
                x_stride: x_stride as u32,
                y_stride: y_stride as u32,
                act: (act & 3) as u32,
                scale: w.scale,
            };
            if w.rows.div_ceil(64) * n.div_ceil(64) < 64 {
                return self.dispatch_builtin(
                    "gemm",
                    "gemm_op_32",
                    &[MetalConst::U32(0, ty_id)],
                    struct_bytes(&args),
                    [n.div_ceil(32), w.rows.div_ceil(32), 1],
                    [128, 1, 1],
                    0,
                );
            }
            return self.dispatch_builtin(
                "gemm",
                "gemm_op",
                &[MetalConst::U32(0, ty_id)],
                struct_bytes(&args),
                [n.div_ceil(64), w.rows.div_ceil(64), 1],
                [128, 1, 1],
                0,
            );
        }
        let act_kind = act & 3;
        let tmp = if act_kind != 0 {
            self.scratch_alloc(|s| &mut s.pf_tmp, 4 * 4 * w.rows)?
        } else {
            0
        };
        for r0 in (0..n).step_by(4) {
            let cur = 4.min(n - r0);
            let x_r = x + (r0 * x_stride * 4) as u64;
            let y_r = y + (r0 * y_stride * 4) as u64;
            if act_kind == 0 {
                self.gemvn(w, x_r, x_stride, y_r, y_stride, cur)?;
            } else {
                self.gemvn(w, x_r, x_stride, tmp, w.rows, cur)?;
                for i in 0..cur {
                    let yi = y_r + (i * y_stride * 4) as u64;
                    let ti = tmp + (i * w.rows * 4) as u64;
                    if act_kind == 1 {
                        self.swiglu(yi, ti, w.rows)?;
                    } else {
                        self.add(yi, ti, w.rows)?;
                    }
                }
            }
        }
        Ok(())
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

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeGemvArgs {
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
        }

        let (w2_off, y2_off, z_dim) = match pair {
            Some((wo, yo)) => (wo, yo, 2usize),
            None => (0i64, 0i64, 1usize),
        };
        let nt_x = k / xg;
        let is_float = ty.float_x();
        let use_xq = !is_float && (xq != 0 || self.force_xq);
        let xq_buf = if !is_float && xq == 0 && self.force_xq {
            let need = nt_x * cols * 9 / 8;
            let buf_ptr = self.scratch_alloc(|s| &mut s.xq, need)?;
            self.quant_xq(x, x_stride, cols, nt_x, buf_ptr)?;
            self.scheduler.barrier_next();
            buf_ptr
        } else {
            xq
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
                x_stride: x_stride as u32,
                rows: rows as u32,
                cols: cols as u32,
                xg: xg as u32,
            };
            let tg_rows = 4 * rows_per_sg as usize;
            self.dispatch_builtin(
                "gemv",
                "moe_gemv_f",
                &[MetalConst::U32(0, ty_id), MetalConst::U32(1, 1), MetalConst::U32(2, rows_per_sg)],
                struct_bytes(&args),
                [rows.div_ceil(tg_rows), k, z_dim],
                [128, 1, 1],
                0,
            )
        } else if use_xq {
            let args = MoeGemvArgs {
                w_ptr: w,
                w_stride: stride as u64,
                w2_off,
                ids_ptr: ids,
                x_ptr: xq_buf,
                xd_ptr: xq_buf + (nt_x * cols) as u64,
                y_ptr: y,
                y2_off,
                tab_ptr: self.iq_tab.addr(),
                x_stride: cols as u32,
                rows: rows as u32,
                cols: cols as u32,
                xg: xg as u32,
            };
            self.dispatch_builtin(
                "gemv",
                "moe_gemv_q_xq",
                &[MetalConst::U32(0, ty_id), MetalConst::U32(1, 1), MetalConst::U32(2, 1)],
                struct_bytes(&args),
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
                x_stride: x_stride as u32,
                rows: rows as u32,
                cols: cols as u32,
                xg: xg as u32,
            };
            let tg_rows = 4 * rows_per_sg as usize;
            self.dispatch_builtin(
                "gemv",
                "moe_gemv_q_f32",
                &[MetalConst::U32(0, ty_id), MetalConst::U32(1, 1), MetalConst::U32(2, rows_per_sg)],
                struct_bytes(&args),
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
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct DequantArgs { w_ptr: u64, o_ptr: u64, tab_ptr: u64, cols: u32, sc: f32 }
        let args = DequantArgs { w_ptr: w.ptr, o_ptr: out, tab_ptr: self.iq_tab.addr(), cols: w.cols as u32, sc: w.scale };
        self.dispatch_builtin("deq", "dequant_rows", &[MetalConst::U32(0, ty_id)], struct_bytes(&args), [rows, 1, 1], [256, 1, 1], 0)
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
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RmsNormStreamsArgs {
            x_ptr: u64,
            w_ptr: u64,
            o_ptr: u64,
            q_ptr: u64,
            n: u32,
            hc: u32,
            nt: u32,
            eps: f32,
        }
        let args = RmsNormStreamsArgs {
            x_ptr: x,
            w_ptr: w,
            o_ptr: out,
            q_ptr: xq,
            n: n as u32,
            hc: hc as u32,
            nt: nt as u32,
            eps,
        };
        self.dispatch_builtin("hc_ple", "rms_norm_streams_op", &[], struct_bytes(&args), [hc, nt, 1], [256, 1, 1], 0)
    }

    fn argmax_rows(&self, x: u64, n: usize, rows: usize, out: u64) -> anyhow::Result<()> {
        if rows == 0 {
            return Ok(());
        }
        const PARTS: usize = 64;
        let part_ptr = self.scratch_alloc(|s| &mut s.argmax_part, rows * PARTS * 8)?;
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ArgmaxArgs { x_ptr: u64, part_ptr: u64, o_ptr: u64, n: u32, _pad: u32 }
        let args = ArgmaxArgs { x_ptr: x, part_ptr, o_ptr: out, n: n as u32, _pad: 0 };
        self.dispatch_builtin("ops", "argmax_rows_op", &[MetalConst::Bool(0, false)], struct_bytes(&args), [PARTS, rows, 1], [256, 1, 1], 0)?;
        self.dispatch_builtin("ops", "argmax_rows_op", &[MetalConst::Bool(0, true)], struct_bytes(&args), [rows, 1, 1], [256, 1, 1], 0)
    }

    fn l2_norm(&self, x: u64, n: usize, per: usize, stride: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
        if rows == 0 {
            return Ok(());
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct L2NormArgs { x_ptr: u64, n: u32, per: u32, stride: u32, eps: f32 }
        let args = L2NormArgs { x_ptr: x, n: n as u32, per: per as u32, stride: stride as u32, eps };
        self.dispatch_builtin("ops", "l2_norm", &[], struct_bytes(&args), [rows, 1, 1], [128, 1, 1], 0)
    }

    fn rope_pairs(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, step: u64, base: f32, lo: usize, hi: usize) -> anyhow::Result<()> {
        if heads == 0 || lo >= hi {
            return Ok(());
        }
        let ts = (f64::from(base)).powf(-2.0 / n_rot as f64);
        let (ts_hi, ts_lo) = split_f64(ts);
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RopeArgs { x_ptr: u64, step_ptr: u64, stride: u32, per: u32, n_rot: u32, lo: u32, hi: u32, ts_hi: f32, ts_lo: f32 }
        let args = RopeArgs {
            x_ptr: x,
            step_ptr: step,
            stride: stride as u32,
            per: per as u32,
            n_rot: n_rot as u32,
            lo: lo as u32,
            hi: hi as u32,
            ts_hi,
            ts_lo,
        };
        self.dispatch_builtin("ops", "rope_pairs", &[], struct_bytes(&args), [heads / per, 1, 1], [64, 1, 1], 0)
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
        self.dispatch_rms_norm_rope_kv(q, q_stride, qw, qo, hd, nt * nh, eps, nh, n_rot, step, base, 0, 0, 0, kvt)?;
        self.dispatch_rms_norm_rope_kv(k, hd, kw, ko, hd, nt * nkv, eps, nkv, n_rot, step, base, v, 0, 0, kvt)
    }

    fn attn_rows(&self, q: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, nt: usize, sink: u64, win: usize, kvt: u64, splits: usize) -> anyhow::Result<()> {
        self.dispatch_attn_decode_full(q, 0, 0, qg, out, part, step, nh, nkv, hd, scale, 0, nt, 0, 0, 0, sink, win, kvt, splits)
    }

    fn add(&self, x: u64, y: u64, n: usize) -> anyhow::Result<()> {
        if n == 0 { return Ok(()); }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct VecPairArgs { a_ptr: u64, b_ptr: u64, n: u32, _pad: u32 }
        let args = VecPairArgs { a_ptr: x, b_ptr: y, n: n as u32, _pad: 0 };
        self.dispatch_builtin("ops", "vec_add", &[], struct_bytes(&args), [n.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn swiglu(&self, g: u64, u: u64, n: usize) -> anyhow::Result<()> {
        if n == 0 { return Ok(()); }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct VecPairArgs { a_ptr: u64, b_ptr: u64, n: u32, _pad: u32 }
        let args = VecPairArgs { a_ptr: g, b_ptr: u, n: n as u32, _pad: 0 };
        self.dispatch_builtin("ops", "vec_swiglu", &[], struct_bytes(&args), [n.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn swiglu_q(&self, g: u64, u: u64, n: usize, rows: usize, xq: u64) -> anyhow::Result<u64> {
        if !self.force_xq || xq == 0 {
            self.swiglu(g, u, rows * n)?;
            return Ok(0);
        }
        self.dispatch_quant_xq_ex(g, u, n, n, rows, xq)?;
        Ok(xq)
    }

    fn situ(&self, y: u64, n: usize, rows: usize, scale: u64, beta: f32, lb: f32) -> anyhow::Result<()> {
        let total = n * rows;
        if total == 0 { return Ok(()); }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SituArgs { y_ptr: u64, s_ptr: u64, n: u32, rows: u32, beta: f32, lb: f32 }
        let args = SituArgs { y_ptr: y, s_ptr: scale, n: n as u32, rows: rows as u32, beta, lb };
        self.dispatch_builtin("ops", "situ_op", &[], struct_bytes(&args), [total.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn ssm_gates(&self, beta: u64, g: u64, dt_bias: u64, a: u64, n: usize, nv: usize) -> anyhow::Result<()> {
        if n == 0 { return Ok(()); }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SsmGatesArgs { beta_ptr: u64, g_ptr: u64, dt_ptr: u64, a_ptr: u64, n: u32, nv: u32 }
        let args = SsmGatesArgs { beta_ptr: beta, g_ptr: g, dt_ptr: dt_bias, a_ptr: a, n: n as u32, nv: nv as u32 };
        self.dispatch_builtin("ops", "ssm_gates_op", &[], struct_bytes(&args), [n.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn conv_silu(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, nn: usize, eps: f32) -> anyhow::Result<()> {
        if ch == 0 { return Ok(()); }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ConvSiluArgs { qkv_ptr: u64, state_ptr: u64, w_ptr: u64, y_ptr: u64, ch: u32, kw: u32, nn: u32, eps: f32 }
        let args = ConvSiluArgs { qkv_ptr: qkv, state_ptr: state, w_ptr: w, y_ptr: y, ch: ch as u32, kw: kw as u32, nn: nn as u32, eps };
        self.dispatch_builtin("ops", "conv_silu_op", &[], struct_bytes(&args), [ch.div_ceil(128), 1, 1], [128, 1, 1], 0)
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
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct DeltaNetArgs {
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
        }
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
            nk: nk as u32,
            nv: nv as u32,
            ilv: u32::from(interleave),
            dk: dk as u32,
            dv: dv as u32,
            scale,
            t: t as u32,
            ych: ych as u32,
            nsnap: nsnap as u32,
            snap_stride: 1,
        };
        self.dispatch_builtin(
            "deltanet",
            func_name,
            &[],
            struct_bytes(&args),
            [nv, dv.div_ceil(rows_per_tg), 1],
            [threads, 1, 1],
            0,
        )
    }

    fn conv_seq(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, t: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        if ch == 0 || t == 0 {
            return Ok(());
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ConvSeqArgs {
            qkv_ptr: u64,
            state_ptr: u64,
            w_ptr: u64,
            y_ptr: u64,
            ch: u32,
            kw: u32,
            t: u32,
            _pad: u32,
        }
        let sargs = ConvSeqArgs {
            qkv_ptr: qkv,
            state_ptr: state,
            w_ptr: w,
            y_ptr: y,
            ch: ch as u32,
            kw: kw as u32,
            t: t as u32,
            _pad: 0,
        };
        self.dispatch_builtin(
            "deltanet",
            "conv_seq_op",
            &[],
            struct_bytes(&sargs),
            [ch.div_ceil(256), t, 1],
            [256, 1, 1],
            0,
        )?;
        self.scheduler.barrier_next();
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ConvStateArgs {
            qkv_ptr: u64,
            state_ptr: u64,
            snap_ptr: u64,
            ch: u32,
            kw: u32,
            t: u32,
            nsnap: u32,
        }
        let rargs = ConvStateArgs {
            qkv_ptr: qkv,
            state_ptr: state,
            snap_ptr: snap,
            ch: ch as u32,
            kw: kw as u32,
            t: t as u32,
            nsnap: nsnap as u32,
        };
        self.dispatch_builtin(
            "deltanet",
            "conv_state_op",
            &[],
            struct_bytes(&rargs),
            [ch.div_ceil(256), 1, 1],
            [256, 1, 1],
            0,
        )
    }

    fn hc_silu(&self, x: u64, sc: f32, n: usize) -> anyhow::Result<()> {
        if n == 0 {
            return Ok(());
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcSiluArgs { x_ptr: u64, sc: f32, n: u32 }
        let args = HcSiluArgs { x_ptr: x, sc, n: n as u32 };
        self.dispatch_builtin("hc_ple", "hc_silu_op", &[], struct_bytes(&args), [n.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn hc_mix(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, nt: usize) -> anyhow::Result<()> {
        if n == 0 || nt == 0 {
            return Ok(());
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcMixArgs { xn_ptr: u64, g_ptr: u64, out_ptr: u64, n: u32, hc: u32 }
        let args = HcMixArgs { xn_ptr: xn, g_ptr: g, out_ptr: out, n: n as u32, hc: hc as u32 };
        self.dispatch_builtin("hc_ple", "hc_mix_op", &[], struct_bytes(&args), [n.div_ceil(256), nt, 1], [256, 1, 1], 0)
    }

    fn hc_write(&self, r: u64, out: u64, inj: u64, n: usize, hc: usize, nt: usize, clear: bool) -> anyhow::Result<()> {
        if n == 0 || nt == 0 {
            return Ok(());
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcWriteArgs { r_ptr: u64, out_ptr: u64, inj_ptr: u64, n: u32, hc: u32, clear: u32, _pad: u32 }
        let args = HcWriteArgs { r_ptr: r, out_ptr: out, inj_ptr: inj, n: n as u32, hc: hc as u32, clear: u32::from(clear), _pad: 0 };
        self.dispatch_builtin("hc_ple", "hc_write_op", &[], struct_bytes(&args), [n.div_ceil(256), nt, 1], [256, 1, 1], 0)
    }

    fn hc_up_mix_q(&self, up: &GpuTensor, lo: u64, xn: u64, out: u64, n: usize, hc: usize, nt: usize, xq: u64) -> anyhow::Result<bool> {
        if self.force_xq || nt != 1 || hc != 4 || up.ty != GgmlType::Q8_0 || up.cols != 256 || up.rows != hc * n || n == 0 {
            return Ok(false);
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcUpMixQ8Args {
            w_ptr: u64,
            lo_ptr: u64,
            xn_ptr: u64,
            out_ptr: u64,
            n: u32,
            hc: u32,
            rank: u32,
            scale: f32,
        }
        let args = HcUpMixQ8Args {
            w_ptr: up.ptr,
            lo_ptr: lo,
            xn_ptr: xn,
            out_ptr: out,
            n: n as u32,
            hc: hc as u32,
            rank: up.cols as u32,
            scale: up.scale,
        };
        self.dispatch_builtin("hc_ple", "hc_up_mix_q8_r256_op", &[], struct_bytes(&args), [n.div_ceil(8), 1, 1], [128, 1, 1], 0)?;
        if xq != 0 {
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
            return self.rms_norm_streams(r, w, xn, n, hc, nt, eps, xq);
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct HcWriteNormArgs {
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
        }
        let args = HcWriteNormArgs {
            r_ptr: r,
            out_ptr: out,
            inj_ptr: inj,
            w_ptr: w,
            xn_ptr: xn,
            q_ptr: xq,
            cnt_ptr: cnt,
            n: n as u32,
            hc: hc as u32,
            nt: nt as u32,
            clear: u32::from(clear),
            eps,
            _pad: 0.0,
        };
        self.dispatch_builtin("hc_ple", "hc_write_norm_op", &[], struct_bytes(&args), [hc, nt, 1], [256, 1, 1], 0)
    }

    fn ple_gate(&self, key: u64, query: u64, value: u64, gated: u64, n: usize, hc: usize, nt: usize) -> anyhow::Result<()> {
        if n == 0 || hc == 0 || nt == 0 {
            return Ok(());
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PleGateArgs { key_ptr: u64, query_ptr: u64, value_ptr: u64, gated_ptr: u64, n: u32, hc: u32 }
        let args = PleGateArgs { key_ptr: key, query_ptr: query, value_ptr: value, gated_ptr: gated, n: n as u32, hc: hc as u32 };
        self.dispatch_builtin("hc_ple", "ple_gate_op", &[], struct_bytes(&args), [hc, nt, 1], [256, 1, 1], 0)
    }

    fn ple_conv(&self, r: u64, gated: u64, norm: u64, kw: u64, ring: u64, step: u64, d: usize, nt: usize) -> anyhow::Result<()> {
        if d == 0 || nt == 0 {
            return Ok(());
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct PleConvArgs { r_ptr: u64, gated_ptr: u64, norm_ptr: u64, kw_ptr: u64, ring_ptr: u64, step_ptr: u64, d: u32, nt: u32 }
        let args = PleConvArgs { r_ptr: r, gated_ptr: gated, norm_ptr: norm, kw_ptr: kw, ring_ptr: ring, step_ptr: step, d: d as u32, nt: nt as u32 };
        self.dispatch_builtin("hc_ple", "ple_conv_op", &[], struct_bytes(&args), [d.div_ceil(256), 1, 1], [256, 1, 1], 0)
    }

    fn qsa_pool(&self, ik: u64, ring: u64, pool: u64, w: u64, step: u64, t: usize, n_rot: usize, base: f32, eps: f32, off: usize) -> anyhow::Result<()> {
        if t == 0 {
            return Ok(());
        }
        let (ts_hi, ts_lo) = split_f64((base as f64).powf(-2.0 / n_rot as f64));
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaPoolArgs {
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
        }
        let args = QsaPoolArgs {
            ik_ptr: ik,
            ring_ptr: ring,
            pool_ptr: pool,
            w_ptr: w,
            step_ptr: step,
            ts_hi,
            ts_lo,
            t: t as u32,
            n_rot: n_rot as u32,
            eps,
            off: off as u32,
        };
        self.dispatch_builtin("qsa", "qsa_pool_op", &[], struct_bytes(&args), [t / 4 + 1, 1, 1], [128, 1, 1], 0)
    }

    fn qsa_select(&self, q: u64, pool: u64, score: u64, sel: u64, mask: u64, step: u64, r0: usize, rows: usize, nbs: usize, top: usize, sst: usize, mw: usize, win: usize, _par: bool) -> anyhow::Result<()> {
        if rows == 0 {
            return Ok(());
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaScoreArgs {
            q_ptr: u64,
            pool_ptr: u64,
            score_ptr: u64,
            step_ptr: u64,
            r0: i32,
            rows: u32,
            nbs: u32,
            top: u32,
        }
        let sargs = QsaScoreArgs {
            q_ptr: q,
            pool_ptr: pool,
            score_ptr: score,
            step_ptr: step,
            r0: r0 as i32,
            rows: rows as u32,
            nbs: nbs as u32,
            top: top as u32,
        };
        self.dispatch_builtin("qsa", "qsa_score_op", &[], struct_bytes(&sargs), [64, rows.div_ceil(8), 1], [256, 1, 1], 0)?;
        self.scheduler.barrier_next();
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QsaSelectArgs {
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
        }
        let sel_args = QsaSelectArgs {
            score_ptr: score,
            sel_ptr: sel,
            mask_ptr: mask,
            step_ptr: step,
            r0: r0 as i32,
            nbs: nbs as u32,
            top: top as u32,
            sst: sst as u32,
            mw: mw as u32,
            win: win as u32,
        };
        self.dispatch_builtin("qsa", "qsa_select_op", &[], struct_bytes(&sel_args), [rows, 1, 1], [256, 1, 1], 0)
    }

    fn dflash2_conv(&self, _x: u64, _dyn_w: u64, _base: u64, _out: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _part: usize) -> anyhow::Result<()> {
        anyhow::bail!("metal: dflash2_conv is not yet implemented")
    }

    fn attn_prefill_m(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32, qm: u64, mw: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        if t == 0 || nh == 0 {
            return Ok(());
        }
        let turbo = self.kv_k_mode >= 4 || self.kv_v_mode >= 4;
        ensure!(!turbo || hd % 128 == 0, "metal: turbo KV cache requires head_dim % 128 == 0 (got {hd})");
        let gqa = nh / nkv.max(1);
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
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct AttnPrefillArgs {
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
            }
            let args = AttnPrefillArgs {
                q_ptr: q,
                kc_ptr: kc,
                vc_ptr: vc,
                qg_ptr: qg,
                out_ptr: out,
                step_ptr: step,
                qm_ptr: qm,
                sink_ptr: sink,
                t: t as u32,
                nh: nh as u32,
                nkv: nkv as u32,
                mw: mw as u32,
                scale,
                win: win as u32,
            };
            return self.dispatch_builtin(
                "attn",
                func,
                &[MetalConst::U32(3, self.kv_k_mode), MetalConst::U32(4, self.kv_v_mode)],
                struct_bytes(&args),
                [t.div_ceil(qt), nh / qh, 1],
                [256, 1, 1],
                0,
            );
        }
        ensure!(qm == 0, "metal: QSA sparse attention prefill unsupported for hd={hd}");
        let step_buf = self.scratch_alloc(|s| &mut s.pf_step, t * 8)?;
        let part_buf = self.scratch_alloc(|s| &mut s.pf_part, nh * ATT_SPLITS * (hd + 2) * 4)?;
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct FillStepsArgs { step0_ptr: u64, out_ptr: u64, t: u32, _pad: u32 }
        let fargs = FillStepsArgs { step0_ptr: step, out_ptr: step_buf, t: t as u32, _pad: 0 };
        self.dispatch_builtin("attn", "fill_prefill_steps", &[], struct_bytes(&fargs), [t.div_ceil(64), 1, 1], [64, 1, 1], 0)?;

        let qg_stride = 2 * nh * hd;
        let q_stride = nh * hd;
        for i in 0..t {
            let qi = q + (i * q_stride * 4) as u64;
            let qgi = if qg != 0 { qg + (i * qg_stride * 4) as u64 } else { 0 };
            let oi = out + (i * q_stride * 4) as u64;
            self.dispatch_attn_decode_full(
                qi, kc, vc, qgi, oi, part_buf, step_buf + (i * 8) as u64,
                nh, nkv, hd, scale, att_gqa_min(), 1, 0, 0, 0, sink, win, 0, ATT_SPLITS,
            )?;
        }
        Ok(())
    }

    fn moe_combine_seq(&self, x: u64, ye: u64, wts: u64, inv: u64, k: usize, sh: u64, sg: u64, n: usize, t: usize) -> anyhow::Result<()> {
        let total = t * n;
        if total == 0 {
            return Ok(());
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeCombineSeqArgs {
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
        }
        let args = MoeCombineSeqArgs {
            x_ptr: x,
            ye_ptr: ye,
            wts_ptr: wts,
            inv_ptr: inv,
            sh_ptr: sh,
            sg_ptr: sg,
            k: k as u32,
            n: n as u32,
            t: t as u32,
            _pad: 0,
        };
        self.dispatch_builtin("moe", "moe_combine_seq_op", &[], struct_bytes(&args), [total.div_ceil(256), 1, 1], [256, 1, 1], 0)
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
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct NormGateArgs { o_ptr: u64, w_ptr: u64, z_ptr: u64, q_ptr: u64, n: u32, sig: u32, eps: f32, _pad: f32 }
        let args = NormGateArgs { o_ptr: o, w_ptr: w, z_ptr: z, q_ptr: q, n: n as u32, sig: 0, eps, _pad: 0.0 };
        self.dispatch_builtin("ops", "norm_gate_op", &[], struct_bytes(&args), [heads, 1, 1], [128, 1, 1], 0)?;
        Ok(q)
    }

    fn norm_gate_sig(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, xq: u64) -> anyhow::Result<u64> {
        if heads == 0 {
            return Ok(0);
        }
        let q = if self.force_xq { xq } else { 0 };
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct NormGateArgs { o_ptr: u64, w_ptr: u64, z_ptr: u64, q_ptr: u64, n: u32, sig: u32, eps: f32, _pad: f32 }
        let args = NormGateArgs { o_ptr: o, w_ptr: w, z_ptr: z, q_ptr: q, n: n as u32, sig: 1, eps, _pad: 0.0 };
        self.dispatch_builtin("ops", "norm_gate_op", &[], struct_bytes(&args), [heads, 1, 1], [128, 1, 1], 0)?;
        Ok(q)
    }

    fn kv_store(&self, k: u64, v: u64, kc: u64, vc: u64, n: usize, t: usize, step: u64, hd: usize) -> anyhow::Result<()> {
        let total = n * t;
        if total == 0 { return Ok(()); }
        let qkv = self.kv_k_mode > 0 || self.kv_v_mode > 0;
        let turbo = self.kv_k_mode >= 4 || self.kv_v_mode >= 4;
        ensure!(!qkv || (hd % 32 == 0 && n % hd == 0), "metal: quantized KV requires hd % 32 == 0 and n % hd == 0 (got n={n}, hd={hd})");
        ensure!(!turbo || hd % 128 == 0, "metal: turbo KV cache requires head_dim % 128 == 0 (got {hd})");
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct KvStoreArgs { k_ptr: u64, v_ptr: u64, kc_ptr: u64, vc_ptr: u64, step_ptr: u64, n: u32, total: u32, hd: u32 }
        let args = KvStoreArgs { k_ptr: k, v_ptr: v, kc_ptr: kc, vc_ptr: vc, step_ptr: step, n: n as u32, total: total as u32, hd: hd as u32 };
        self.dispatch_builtin(
            "ops",
            "kv_store",
            &[MetalConst::U32(1, self.kv_k_mode), MetalConst::U32(2, self.kv_v_mode)],
            struct_bytes(&args),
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
        if t == 0 || k == 0 {
            return Ok(());
        }
        ensure!(n <= 512 && k <= 32, "metal: router_topk n={n}, k={k} exceeds (512, 32)");
        let func = if n <= 256 { "router_topk_r8" } else { "router_topk_r16" };
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RouterTopkArgs {
            p_ptr: u64,
            ids_ptr: u64,
            wts_ptr: u64,
            n: u32,
            k: u32,
            extra_scale: f32,
            use_sigmoid: u32,
        }
        let args = RouterTopkArgs {
            p_ptr: p,
            ids_ptr: ids,
            wts_ptr: wts,
            n: n as u32,
            k: k as u32,
            extra_scale,
            use_sigmoid: u32::from(sigmoid),
        };
        self.dispatch_builtin("moe", func, &[], struct_bytes(&args), [t, 1, 1], [32, 1, 1], 0)
    }

    fn moe_route(&self, p: u64, n: usize, k: usize, extra_scale: f32, table: u64, ids: u64, wts: u64, slots: u64, wh: u64, h: u64, mb: u64, nh: usize, h_off: usize, step: u64, t: usize, _pid: u64, sigmoid: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> {
        if t == 0 || k == 0 {
            return Ok(());
        }
        ensure!(n <= 512 && k <= 32, "metal: moe_route n={n}, k={k} exceeds (512, 32)");
        let func = if n <= 256 { "moe_route_r8" } else { "moe_route_r16" };
        let sync_opt = if mb != 0 { self.find_moe_sync(mb) } else { None };
        let use_ev = sync_opt.is_some();
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeRouteArgs {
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
        }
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
            n: n as u32,
            k: k as u32,
            extra_scale,
            nh: nh as u32,
            h_off: h_off as u32,
            t_cnt: t as u32,
            use_sigmoid: u32::from(sigmoid),
            write_flag: u32::from(use_ev),
        };
        self.dispatch_builtin("moe", func, &[], struct_bytes(&args), [1, 1, 1], [256, 1, 1], 0)?;
        if let Some(sync) = sync_opt {
            let (_, step_off, step_base) = self.residency.active_find_ref(step, 8)?;
            self.scheduler.moe_signal(sync, step_base + step_off)?;
        } else if mb != 0 {
            self.scheduler.kick()?;
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct MoeRouteSignalArgs {
                slots_ptr: u64,
                mb_ptr: u64,
                step_ptr: u64,
                kt: u32,
                _pad: u32,
            }
            let sargs = MoeRouteSignalArgs {
                slots_ptr: slots,
                mb_ptr: mb,
                step_ptr: step,
                kt: (k * t) as u32,
                _pad: 0,
            };
            self.dispatch_builtin("moe", "moe_route_signal_op", &[], struct_bytes(&sargs), [1, 1, 1], [1, 1, 1], 0)?;
            self.scheduler.kick()?;
        }
        Ok(())
    }

    fn moe_combine(&self, x: u64, ye: u64, w: u64, k: usize, sh: u64, sg: u64, mb: u64, y_off: usize, step: u64, slots: u64, n: usize, t: usize) -> anyhow::Result<()> {
        if n == 0 || t == 0 {
            return Ok(());
        }
        if mb != 0 {
            let (_, step_off, step_base) = self.residency.active_find_ref(step, 8)?;
            if let Some(sync) = self.find_moe_sync(mb) {
                self.scheduler.moe_wait(sync, step_base + step_off)?;
            } else {
                let (_, mb_off, mb_base) = self.residency.active_find_ref(mb, 68)?;
                self.scheduler.wait_mailbox(mb_base + mb_off, step_base + step_off)?;
            }
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeCombineArgs {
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
        }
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
            k: k as u32,
            y_off: y_off as u32,
            n: n as u32,
            nt: t as u32,
        };
        self.dispatch_builtin("moe", "moe_combine_op", &[], struct_bytes(&args), [n.div_ceil(256), t, 1], [256, 1, 1], 0)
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
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MoeGateUpSwigluArgs {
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
        }
        let args = MoeGateUpSwigluArgs {
            wg_ptr: wg,
            wu_ptr: wu,
            w_stride: stride as u64,
            ids_ptr: ids,
            x_ptr: x,
            ge_ptr: ge,
            x_stride: x_stride as u32,
            rows: rows as u32,
            cols: cols as u32,
            xg: xg as u32,
        };
        let simds_per_tg = 2usize;
        let tg_rows = simds_per_tg * rows_per_sg as usize;
        self.dispatch_builtin(
            "gemv",
            "moe_gate_up_swiglu_f32",
            &[MetalConst::U32(0, ty_id), MetalConst::U32(1, 1), MetalConst::U32(2, rows_per_sg)],
            struct_bytes(&args),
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
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct MoeDownCombineArgs {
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
            }
            let args = MoeDownCombineArgs {
                w_ptr: w,
                w_stride: stride as u64,
                slots_ptr: slots,
                h_ptr: h,
                wh_ptr: wh,
                x_ptr: x,
                sh_ptr: sh,
                sg_ptr: sg,
                rows: rows as u32,
                cols: cols as u32,
                k: k as u32,
                _pad: 0,
            };
            let tg_rows = 4 * rows_per_sg as usize;
            return self.dispatch_builtin(
                "gemv",
                "moe_down_combine_f32",
                &[MetalConst::U32(0, ty_id), MetalConst::U32(1, 1), MetalConst::U32(2, rows_per_sg)],
                struct_bytes(&args),
                [rows.div_ceil(tg_rows), 1, 1],
                [128, 1, 1],
                0,
            );
        }
        self.moe_gemv(ty, rows, cols, w, stride, slots, t * k, h, cols, 1, ye, None, xq)?;
        self.moe_combine(x, ye, wh, k, sh, sg, mb, y_off, step, slots, rows, t)
    }
}

#[inline]
fn struct_bytes<T: Copy>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((v as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
}

#[inline]
fn split_f64(v: f64) -> (f32, f32) {
    let hi = v as f32;
    let lo = (v - f64::from(hi)) as f32;
    (hi, lo)
}
