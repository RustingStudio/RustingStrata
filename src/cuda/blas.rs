//! Optional dense prefill on the main CUDA stream.
use super::*;
use cudarc::cublas::{CudaBlas, sys as cb};
use cb::{cublasOperation_t::*, cudaDataType::*};

const CAP: usize = 128 << 20;

pub(super) struct DenseBlas {
    handle: CudaBlas,
    scratch: CudaSlice<u8>,
}

impl Gpu {
    fn open_blas(&self) -> Option<DenseBlas> {
        if std::env::var("STRATA_CUDA_BLAS").as_deref() != Ok("1")
            || llama_numerics() || std::env::var_os("STRATA_MMQ").is_some()
            || !unsafe { cb::is_culib_present() } {
            return None;
        }
        self.check_floor(CAP + (32 << 20)).ok()?;
        let handle = CudaBlas::new(self.stream.clone()).ok()?;
        self.check_floor(CAP).ok()?;
        let scratch = self.stream.alloc_zeros(CAP).ok()?;
        eprintln!("CUDA dense prefill using cuBLAS (128 MiB scratch)");
        Some(DenseBlas { handle, scratch })
    }

    pub(super) fn try_blas(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, n: usize,
        x: u64, xs: usize, y: u64, ys: usize, act: i32, scale: f32) -> anyhow::Result<bool> {
        use GgmlType::*;
        if !self.int8_mma || self.capturing.load(Relaxed) || *KPROF || *SYNC_EACH
            || !(matches!(ty, BF16 | Q4K | Q5K | Q6K | Q8_0 | Q4_0)
                || (matches!(ty, IQ3S | IQ3XXS) && self.fns.contains_key("k_gdp_wy_prep_c16")))
            || (ty != BF16 && n < 2048)
            || cols == 0 || cols % 256 != 0 || rows < 256 || rows % 8 != 0
            || n > 16384 || cols > 65536 || xs < cols || xs % 4 != 0 || x % 16 != 0
            || ys < rows || xs.max(ys) > i32::MAX as usize / n {
            return Ok(false);
        }
        // A Nano expert batch can outgrow the dense workspace. Split the
        // token dimension before packing X so both halves still use cuBLAS.
        // The larger half runs first. If it fits, so does the second one.
        if n > 8192 {
            if act != 0 || !self.fns.contains_key("k_gdp_wy_prep_c16") { return Ok(false); }
            let first = n.div_ceil(2).next_multiple_of(16);
            if !self.try_blas(ty, rows, cols, w, first, x, xs, y, ys, act, scale)? { return Ok(false); }
            let done = self.try_blas(ty, rows, cols, w, n - first,
                x + (4 * first * xs) as u64, xs, y + (4 * first * ys) as u64, ys, act, scale)?;
            anyhow::ensure!(done, "cuBLAS declined the second half of a dense projection");
            return Ok(true);
        }
        // Pack X once. Tile output rows to fit dequantized W and, for SwiGLU, the temporary product.
        let x_bytes = 2 * cols * n;
        let per_row = 2 * cols + if act == 1 { 4 * n } else { 0 };
        let tile = CAP.saturating_sub(x_bytes) / per_row / 128 * 128;
        if tile < 256 { return Ok(false); }
        let Some(b) = self.blas.get_or_init(|| self.open_blas()) else { return Ok(false) };
        self.ctx.bind_to_thread()?;
        let xh = self.ptr(&b.scratch);
        let wh = xh + x_bytes as u64;
        let k = cols as i32;
        // gemm_raw already cleared xk unless SAME_X was promised. Including the
        // destination distinguishes this copy from batched decode's scratch.
        let key = Some([x, xs as u64, n as u64, cols as u64, xh]);
        let mut xk = self.xk.lock().unwrap();
        if *xk != key {
            launch!(self, "x_to_f16", Self::grid(n * cols / 4), x, xs as i32, n as i32, k, xh);
            *xk = key;
        }
        drop(xk);
        let alpha = 1.0f32;
        let beta = if act >= 2 { 1.0f32 } else { 0.0 };
        for first in (0..rows).step_by(tile) {
            let m = tile.min(rows - first);
            let src = w + (first * ty.row_bytes(cols as u64)) as u64;
            launch!(self, &kname("dequant_h", ty), cfg((m as u32, 1), 256, 0), src, wh, k, scale);
            let dst = y + 4 * first as u64;
            let (out, ld) = if act == 1 { (wh + (2 * cols * m) as u64, m) } else { (dst, ys) };
            // Row-major W and X are column-major W^T and X^T. Compute W X^T into Y^T.
            let status = unsafe { cb::cublasGemmEx(
                *b.handle.handle(), CUBLAS_OP_T, CUBLAS_OP_N, m as i32, n as i32, k,
                (&alpha as *const f32).cast(), wh as *const _, CUDA_R_16F, k,
                xh as *const _, CUDA_R_16F, k, (&beta as *const f32).cast(),
                out as *mut _, CUDA_R_32F, ld as i32, cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DFALT) };
            anyhow::ensure!(status == cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS, "cuBLAS GEMM failed: {status:?}");
            if act == 1 {
                launch!(self, "gemm_splitk_sum", Self::grid(n * m), out, 1i32, n as i32, m as i32, dst, ys as i32, act);
            }
        }
        Ok(true)
    }
}
