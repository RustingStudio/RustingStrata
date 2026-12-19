mod common;
use common::up;
use rusting_strata::backend::{BATCHED, GpuTensor};
use rusting_strata::quant::GgmlType;

/// A graph whose instantiation finds no device memory (`STRATA_TEST_GRAPH_OOM`) runs its forward uncaptured, unless the
/// capture made one of the backend's scratch buffers: that buffer is memory the failed graph never got, so the error
/// stands and the forward does not run on it. CUDA only: the fallback is in its `graph`.
#[test]
fn a_graph_without_memory_runs_uncaptured_unless_its_capture_made_a_buffer() {
    unsafe { std::env::set_var("STRATA_TEST_GRAPH_OOM", "1") };
    for (bk, gpu) in common::backends() {
        if bk != "cuda" { continue; }
        let gpu = &*gpu;
        // Nothing made: f runs again uncaptured, once.
        let (x, y) = (gpu.zeros::<f32>(4).unwrap(), gpu.zeros::<f32>(4).unwrap());
        gpu.put(&[1.0f32, 2.0, 3.0, 4.0], &y, 0).unwrap();
        let mut calls = 0;
        gpu.graph(5, &mut || { calls += 1; gpu.add(x.addr(), y.addr(), 4) }).unwrap();
        assert_eq!(calls, 2, "captured, then run uncaptured");
        assert_eq!(gpu.get::<f32>(&x, 0, 4).unwrap(), [1.0, 2.0, 3.0, 4.0], "the add ran once");
        // The first batched GEMM of 33 to 64 positions of a float type (BF16: the f16 GEMM path) makes the f16 copy of
        // X (`xh`) inside the capture: the error stands, and f does not run again on that copy.
        gpu.graph_clear().unwrap();
        let (rows, cols, n) = (64, 256, 48);
        let w: Vec<u16> = (0..rows * cols).map(|i| [0x3F00, 0xBF00, 0x0000, 0x3F80][i % 4]).collect();
        let w = GpuTensor::new(GgmlType::BF16, rows, cols, up(gpu, &w));
        let xs: Vec<f32> = (0..n * cols).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
        let (dx, dy) = (up(gpu, &xs), gpu.zeros::<f32>(n * rows).unwrap());
        let (mut calls, mut inner) = (0, None);
        let r = gpu.graph(6, &mut || {
            calls += 1;
            let r = gpu.gemm_dense(&w, n, dx.addr(), cols, dy.addr(), rows, BATCHED);
            if let Err(e) = &r { inner = Some(format!("{e:#}")); }
            r
        });
        let synced = gpu.sync();
        eprintln!("BF16 GEMM {rows} x {cols}, {n} positions: graph {r:?}, f ran {calls} times (its own error: {inner:?}), sync {synced:?}");
        assert_eq!(inner, None, "the GEMM records under a capture");
        assert_eq!(calls, 1, "f must not run on the f16 copy the failed graph never got");
        assert!(r.as_ref().is_err_and(|e| format!("{e:#}").contains("OUT_OF_MEMORY")), "{r:?}");
        synced.unwrap();
    }
    unsafe { std::env::remove_var("STRATA_TEST_GRAPH_OOM") };
}
