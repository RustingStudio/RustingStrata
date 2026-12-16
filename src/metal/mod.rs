//! Native Apple Silicon Metal backend (`macOS 15.0+`, `MTLResidencySet`, runtime MSL compilation).

use crate::backend::{att_gqa_min, Backend, Buf, GemvInput, GpuTensor, WeightUse, ATT_SPLITS, ATT_SPLITS_1};
use crate::quant::GgmlType;
use anyhow::ensure;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLSharedEvent};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub mod encode;
pub mod pipeline;
pub mod residency;
pub mod shaders;

use encode::CommandScheduler;
use pipeline::{CompiledPipeline, MetalConst, PipelineManager};
use residency::{ResidencyManager, SendSync};

/// Conservative unified-memory reserve so macOS and Metal driver/caches are not squeezed into swap/jetsam.
const DEFAULT_UMA_RESERVE: usize = 6usize << 30;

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
    pipelines: PipelineManager,
    scheduler: CommandScheduler,
    scratch: Mutex<Scratch>,
    margin: AtomicUsize,
    kv_k_mode: u32,
    kv_v_mode: u32,
    force_xq: bool,
}

impl Metal {
    pub fn new(device_index: usize) -> anyhow::Result<Self> {
        let force_xq = std::env::var("STRATA_METAL_XQ").ok().as_deref() != Some("0");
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
        let pipelines = PipelineManager::new(device.clone());
        let scheduler = CommandScheduler::new(&device, residency.clone())?;
        let (kv_k_mode, kv_v_mode) = (crate::cuda::kv_k_mode(), crate::cuda::kv_v_mode());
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
            kv_k_mode,
            kv_v_mode,
            force_xq,
        })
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

    fn ensure_builtin(&self, lib_name: &'static str) -> anyhow::Result<()> {
        match lib_name {
            "deq" => { self.pipelines.ensure_library_opts("deq", shaders::DEQ_MSL, true)?; }
            "gemv" => { self.pipelines.ensure_library_opts("gemv", shaders::GEMV_MSL, true)?; }
            "ops" => { self.pipelines.ensure_library_opts("ops", shaders::OPS_MSL, false)?; }
            "attn" => { self.pipelines.ensure_library_opts("attn", shaders::ATTN_MSL, false)?; }
            "attn_dec" => { self.pipelines.ensure_library_opts("attn_dec", shaders::ATTN_MSL, true)?; }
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
            GgmlType::Q8_0 => Ok(8),
            GgmlType::Q4K => Ok(12),
            GgmlType::Q5K => Ok(13),
            GgmlType::Q6K => Ok(14),
            GgmlType::BF16 => Ok(30),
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
    ) -> anyhow::Result<()> {
        if nt == 0 {
            return Ok(());
        }
        if let Some(bm) = b {
            if a.ty != bm.ty || a.cols != bm.cols {
                self.dispatch_gemvq_pair(a, None, x, x_stride, xq, ya, ya_stride, 0, 0, nt)?;
                return self.dispatch_gemvq_pair(bm, None, x, x_stride, xq, yb, yb_stride, 0, 0, nt);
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
            x_stride: u32,
            y_stride: u32,
            y2_stride: u32,
            rows: u32,
            rows2: u32,
            cols: u32,
            sc1: f32,
            sc2: f32,
        }

        let rows2 = b.map_or(0usize, |m| m.rows);
        let tot_rows = a.rows + rows2;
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
                    x_stride: cols as u32,
                    y_stride: ya_stride as u32,
                    y2_stride: yb_stride as u32,
                    rows: a.rows as u32,
                    rows2: rows2 as u32,
                    cols: cols as u32,
                    sc1: a.scale,
                    sc2,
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
                let rows_per_sg: usize = if cur_nt > 1 {
                    1
                } else if tot_rows >= 4096 {
                    4
                } else if tot_rows >= 128 {
                    2
                } else {
                    1
                };
                let func = if is_float { "gemv_f" } else { "gemv_q_f32" };
                let x_off = x + (t0 * x_stride * 4) as u64;
                let args = GemvArgs {
                    w_ptr: a.ptr,
                    x_ptr: x_off,
                    xd_ptr: 0,
                    y_ptr: ya_off,
                    w2_ptr,
                    y2_ptr: yb_off,
                    x_stride: x_stride as u32,
                    y_stride: ya_stride as u32,
                    y2_stride: yb_stride as u32,
                    rows: a.rows as u32,
                    rows2: rows2 as u32,
                    cols: cols as u32,
                    sc1: a.scale,
                    sc2,
                };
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
    ) -> anyhow::Result<()> {
        if nt == 0 {
            return Ok(());
        }
        ensure!(matches!(hd, 64 | 128 | 256 | 512), "metal: attn_decode hd={hd} unsupported");
        let per = hd / 32;
        let g = [4usize, 2, 1]
            .into_iter()
            .find(|&g| (nh / nkv) % g == 0 && g * per <= 16)
            .unwrap_or(1);
        let pz = nh * ATT_SPLITS * (hd + 2);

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
            kvt_ptr: 0,
            sst: sst as u32,
            nh: nh as u32,
            nkv: nkv as u32,
            scale,
            gq_min,
            pz: pz as u32,
            nt: nt as u32,
            win: win as i32,
        };

        self.batch(&mut || {
            if gq_min != 0 {
                let smem = 8 * hd * 4;
                self.dispatch_builtin(
                    "attn_dec",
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
                    "attn_dec",
                    "attn_decode_op",
                    &[
                        MetalConst::U32(0, per as u32),
                        MetalConst::U32(1, g as u32),
                        MetalConst::Bool(2, true),
                        MetalConst::U32(3, self.kv_k_mode),
                        MetalConst::U32(4, self.kv_v_mode),
                    ],
                    struct_bytes(&dargs),
                    [(nh / g) * nt, ATT_SPLITS, 1],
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
            ns: ATT_SPLITS as u32,
            ns1: ATT_SPLITS_1 as u32,
            gq_min,
        };
        self.dispatch_builtin("attn", "attn_merge_op", &[], struct_bytes(&margs), [nh, 1, nt], [256, 1, 1], 0)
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
        self.residency.drain_all();
        let _ = self.pipelines.flush_archive();
    }
}

impl Backend for Metal {
    fn name(&self) -> &'static str {
        "metal"
    }

    fn device(&self) -> String {
        self.name.clone()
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
            .map_or(DEFAULT_UMA_RESERVE, |mb| mb << 20);
        // Conservative UMA budget avoiding double-counting GPU working set and system free pages.
        let free = h_gpu.min(h_sys).saturating_sub(reserve);
        let total = crate::memory::total_ram().map_or(total_gpu, |r| (r as usize).min(total_gpu));
        Ok((free.min(total), total))
    }

    fn sync(&self) -> anyhow::Result<()> {
        self.scheduler.sync()
    }

    fn sync_freed(&self) -> anyhow::Result<()> {
        self.scheduler.sync()?;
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

    fn stalled(&self) -> bool {
        false
    }

    fn kv_words(&self, n: usize, hd: usize) -> usize {
        crate::cuda::kv_mode_words(self.kv_k_mode, n, hd)
    }

    fn kv_words_v(&self, n: usize, hd: usize) -> usize {
        crate::cuda::kv_mode_words(self.kv_v_mode, n, hd)
    }

    fn gemm(&self, _ty: GgmlType, _rows: usize, _cols: usize, _tiles: u64, _n_tiles: usize, _x: u64, _x_stride: usize, _n_x: usize, _xrow: u64, _y: u64, _y_stride: usize, _act: i32) -> anyhow::Result<()> {
        anyhow::bail!("metal: gemm is not yet implemented")
    }

    fn gemm_dense(&self, w: &GpuTensor, n: usize, x: u64, x_stride: usize, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        if n == 0 {
            return Ok(());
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
        self.dispatch_gemvq_pair(w, None, x, w.cols, 0, y, w.rows, 0, 0, 1)
    }

    fn gemvn(&self, w: &GpuTensor, x: u64, x_stride: usize, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        self.dispatch_gemvq_pair(w, None, x, x_stride, 0, y, y_stride, 0, 0, nt)
    }

    fn gemvq(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        self.dispatch_gemvq_pair(w, None, x, x_stride, xq, y, y_stride, 0, 0, nt)
    }

    fn gemvq2(&self, a: &GpuTensor, b: &GpuTensor, x: u64, x_stride: usize, xq: u64, ya: u64, yb: u64, nt: usize) -> anyhow::Result<()> {
        self.dispatch_gemvq_pair(a, Some(b), x, x_stride, xq, ya, a.rows, yb, b.rows, nt)
    }

    fn moe_gemv(&self, _ty: GgmlType, _rows: usize, _cols: usize, _w: u64, _stride: usize, _ids: u64, _k: usize, _x: u64, _x_stride: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> {
        anyhow::bail!("metal: moe_gemv is not yet implemented")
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
        struct DequantArgs { w_ptr: u64, o_ptr: u64, cols: u32, sc: f32 }
        let args = DequantArgs { w_ptr: w.ptr, o_ptr: out, cols: w.cols as u32, sc: w.scale };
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
        self.rms_norm_rope_kv(x, x_stride, w, out, n, rows, eps, per, n_rot, step, base, 0, 0, 0)
    }

    fn rms_norm_rope_kv(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64) -> anyhow::Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let ts = (f64::from(base)).powf(-2.0 / n_rot as f64);
        let (ts_hi, ts_lo) = split_f64(ts);
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct RmsNormArgs {
            x_ptr: u64, w_ptr: u64, o_ptr: u64, q_ptr: u64, res_ptr: u64, step_ptr: u64,
            v_ptr: u64, kc_ptr: u64, vc_ptr: u64, x_stride: u32, out_stride: u32, n: u32,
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

    fn deltanet(&self, _y: u64, _s: u64, _beta: u64, _g: u64, _dt_bias: u64, _a: u64, _o: u64, _nk: usize, _nv: usize, _interleave: bool, _dk: usize, _dv: usize, _scale: f32, _t: usize, _ych: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> {
        anyhow::bail!("metal: deltanet is not yet implemented")
    }

    fn conv_seq(&self, _qkv: u64, _state: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _t: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> {
        anyhow::bail!("metal: conv_seq is not yet implemented")
    }

    fn dflash2_conv(&self, _x: u64, _dyn_w: u64, _base: u64, _out: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _part: usize) -> anyhow::Result<()> {
        anyhow::bail!("metal: dflash2_conv is not yet implemented")
    }

    fn attn_prefill_m(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32, qm: u64, _mw: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        ensure!(qm == 0, "metal: QSA sparse attention prefill is not yet implemented");
        if t == 0 {
            return Ok(());
        }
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
                nh, nkv, hd, scale, att_gqa_min(), 1, 0, 0, 0, sink, win,
            )?;
        }
        Ok(())
    }

    fn moe_combine_seq(&self, _x: u64, _ye: u64, _wts: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> {
        anyhow::bail!("metal: moe_combine_seq is not yet implemented")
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
        self.dispatch_attn_decode_full(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, 0, 0, 0, sink, win)
    }

    fn attn_decode_q(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize) -> anyhow::Result<u64> {
        ensure!(sel == 0, "metal: QSA sparse attention decode is not yet implemented");
        let q_out = if self.force_xq { xq } else { 0 };
        self.dispatch_attn_decode_full(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, q_out, sel, sst, sink, win)?;
        Ok(q_out)
    }

    fn router_topk(&self, _p: u64, _n: usize, _k: usize, _extra_scale: f32, _ids: u64, _wts: u64, _t: usize, _sigmoid: bool) -> anyhow::Result<()> {
        anyhow::bail!("metal: router_topk is not yet implemented")
    }

    fn moe_route(&self, _p: u64, _n: usize, _k: usize, _extra_scale: f32, _table: u64, _ids: u64, _wts: u64, _slots: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _h_off: usize, _step: u64, _t: usize, _pid: u64, _sigmoid: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> {
        anyhow::bail!("metal: moe_route is not yet implemented")
    }

    fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _y_off: usize, _step: u64, _slots: u64, _n: usize, _t: usize) -> anyhow::Result<()> {
        anyhow::bail!("metal: moe_combine is not yet implemented")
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
