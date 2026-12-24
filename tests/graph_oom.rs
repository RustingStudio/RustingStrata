mod common;
use common::{EnvVar, down, up};
use rusting_strata::backend::{BATCHED, GpuTensor};
use rusting_strata::quant::GgmlType;

/// A graph whose instantiation finds no device memory (`STRATA_TEST_GRAPH_OOM`) runs its forward uncaptured. What its
/// capture allocated never existed, so the scratch buffers it made are made again, by that run or by the next GEMM.
/// CUDA only: the fallback is in its `graph`.
#[test]
fn a_graph_without_memory_runs_uncaptured_on_new_scratch_buffers() {
    let lock = common::gpu_lock();
    for (bk, gpu) in common::backends() {
        if bk != "cuda" { continue; }
        let oom = EnvVar::set(&lock, "STRATA_TEST_GRAPH_OOM", "1");
        // Nothing made: f runs again uncaptured, once.
        let (x, y) = (gpu.zeros::<f32>(4).unwrap(), gpu.zeros::<f32>(4).unwrap());
        gpu.put(&[1.0f32, 2.0, 3.0, 4.0], &y, 0).unwrap();
        let mut calls = 0;
        gpu.graph(5, &mut || { calls += 1; gpu.add(x.addr(), y.addr(), 4) }).unwrap();
        assert_eq!(calls, 2, "captured, then run uncaptured");
        assert_eq!(gpu.get::<f32>(&x, 0, 4).unwrap(), [1.0, 2.0, 3.0, 4.0], "the add ran once");

        // The same weights as BF16 and as Q8_0 (scale 0.5), and their product with 48 positions.
        let (rows, cols, n) = (64, 1024, 48);
        let w: Vec<f32> = (0..rows * cols).map(|i| [0.5, -0.5, 0.0, 1.0][(i + i / cols) % 4]).collect();
        let bf16: Vec<u16> = w.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let q8_0: Vec<u8> = w.chunks(32).flat_map(|b| [0, 0x38].into_iter().chain(b.iter().map(|v| (v * 2.0) as i8 as u8))).collect();
        let bf16 = GpuTensor::new(GgmlType::BF16, rows, cols, up(&*gpu, &bf16));
        let q8_0 = GpuTensor::new(GgmlType::Q8_0, rows, cols, up(&*gpu, &q8_0));
        let xs: Vec<f32> = (0..n * cols).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
        let want: Vec<f32> = (0..n * rows).map(|i| {
            xs[i / rows * cols..][..cols].iter().zip(&w[i % rows * cols..][..cols]).map(|(x, w)| x * w).sum()
        }).collect();
        let dx = up(&*gpu, &xs);
        let gemm = |gpu: &dyn rusting_strata::backend::Backend, w: &GpuTensor, y: u64, act| gpu.gemm_dense(w, n, dx.addr(), cols, y, rows, act);
        let check = |gpu: &dyn rusting_strata::backend::Backend, y: &rusting_strata::backend::Buf, what: &str| {
            let got = down::<f32>(gpu, y);
            assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 0.5), "{what}: {:?}, want {:?}", &got[..4], &want[..4]);
            gpu.put(&vec![0f32; n * rows], y, 0).unwrap();
        };

        // The captures make: for BF16 the f16 copy of X and the split-K sums and counters (`xh`, `sk`, `skc`); for Q8_0,
        // after a GEMM that grew the int8 rows, the `gemmd_*` slot (sm_80+). A Q8_0 capture that has to grow the rows
        // fails in `f` itself and is not run again; the next GEMM must not use the rows it made.
        for (w, grown, what) in [(&bf16, false, "BF16"), (&q8_0, true, "Q8_0"), (&q8_0, false, "Q8_0, rows not grown")] {
            let gpu = gpu.share().unwrap();  // with none of the scratch buffers yet
            let y = gpu.zeros::<f32>(n * rows).unwrap();
            if grown {
                gemm(&*gpu, w, y.addr(), 0).unwrap();
                check(&*gpu, &y, &format!("{what}: the GEMM before"));
            }
            let mut calls = 0;
            let r = gpu.graph(6, &mut || { calls += 1; gemm(&*gpu, w, y.addr(), BATCHED) });
            eprintln!("{what}: graph {r:?}, f ran {calls} times");
            if grown || w.ty == GgmlType::BF16 {
                r.unwrap();
                assert_eq!(calls, 2, "{what}: captured, then run uncaptured");
                check(&*gpu, &y, &format!("{what}: the uncaptured run"));
            }
            gemm(&*gpu, w, y.addr(), BATCHED).unwrap();
            check(&*gpu, &y, &format!("{what}: the next GEMM"));
        }

        // With memory for the graph, the buffers its capture made are there for the replay and for an uncaptured GEMM.
        drop(oom);
        let gpu = gpu.share().unwrap();
        let y = gpu.zeros::<f32>(n * rows).unwrap();
        let mut calls = 0;
        for what in ["the graph's first run", "its replay"] {
            gpu.graph(6, &mut || { calls += 1; gemm(&*gpu, &bf16, y.addr(), BATCHED) }).unwrap();
            check(&*gpu, &y, what);
        }
        assert_eq!(calls, 1, "recorded once, then replayed");
        gemm(&*gpu, &bf16, y.addr(), BATCHED).unwrap();
        check(&*gpu, &y, "a GEMM on the graph's buffers");
    }
}
