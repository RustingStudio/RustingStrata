//! Exercise the process-wide expert scratch on one backend per process.
//! Run with STRATA_DS_GPU=1 and STRATA_DS_BACKEND=cuda or vulkan.
use rusting_strata::{deepseek::mat::{self, Mat}, quant::GgmlType};

#[test]
fn nemo_staged_experts_overwrite_reused_scratch() {
    if !matches!(std::env::var("STRATA_DS_BACKEND").as_deref(), Ok("cuda" | "vulkan")) {
        return eprintln!("SKIP: select CUDA or Vulkan with STRATA_DS_BACKEND");
    }
    let Some((name, ..)) = mat::dev_info() else { return eprintln!("SKIP: no device") };
    assert_eq!(name, std::env::var("STRATA_DS_BACKEND").unwrap());
    const N: usize = 256;
    let diagonal = |gain: f32| -> Vec<u8> {
        (0..N * N).flat_map(|i| if i % (N + 1) == 0 { gain } else { 0.0 }.to_le_bytes()).collect()
    };
    let weights = [diagonal(1.0), diagonal(2.0), diagonal(-1.0)];
    let ms = weights.each_ref().map(|data| Mat {
        data, ty: GgmlType::F32, rows: N, cols: N, cpu: true, gpu: None, scale: 1.0,
    }.staged());
    for nt in [33, 3, 65, 1] {
        let x: Vec<_> = (0..nt * N).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let pairs = [0, 1].map(|j| (0..nt).map(|t| (t, j, 0.5)).collect());
        let y = mat::relu2_chunk(&ms[..2], &ms[1..], &pairs, &x, 2, 16.0).expect("GPU expert call");
        assert_eq!(y.len(), x.len());
        // The second GEMM reads the squared activations as f16 operands.
        let act = |v: f32| half::f16::from_f32((16.0 * (v / 16.0).tanh()).max(0.0).powi(2)).to_f32();
        for (v, got) in x.into_iter().zip(y) {
            let want = act(v) - 0.5 * act(2.0 * v);
            assert!((got - want).abs() < 1e-5, "{name} nt={nt} got {got} expected {want}");
        }
    }
    mat::dev_free();
}
