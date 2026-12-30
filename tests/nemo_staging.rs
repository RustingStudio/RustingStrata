//! Exercise the process-wide expert scratch on one backend per process.
//! Run with STRATA_DS_GPU=1 and STRATA_DS_BACKEND=cuda, vulkan or hip.
use rusting_strata::{deepseek::mat::{self, Mat}, quant::GgmlType};

#[test]
fn nemo_staged_experts_overwrite_reused_scratch() {
    if !matches!(std::env::var("STRATA_DS_BACKEND").as_deref(), Ok("cuda" | "vulkan" | "hip")) {
        return eprintln!("SKIP: select CUDA, Vulkan or HIP with STRATA_DS_BACKEND");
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
        let gemv = nt == 1 && std::env::var("STRATA_NEMO_FAST").as_deref() == Ok("1");
        let act = |v: f32| {
            let y = (16.0 * (v / 16.0).tanh()).max(0.0).powi(2);
            if gemv { y } else { half::f16::from_f32(y).to_f32() }
        };
        for (v, got) in x.into_iter().zip(y) {
            let want = act(v) - 0.5 * act(2.0 * v);
            assert!((got - want).abs() < 1e-5, "{name} nt={nt} got {got} expected {want}");
        }
    }
    mat::dev_free();
}

#[test]
fn short_expert_batches_match_individual_rows() {
    let (cols, rows) = (768usize, 37usize);
    for ty in [GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S] {
        let mut data = (0..rows * ty.row_bytes(cols as u64)).map(|i| (i * 197 + i / 5) as u8).collect::<Vec<_>>();
        for b in data.chunks_exact_mut(ty.block_bytes()) {
            b[..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
        }
        let m = Mat { data: &data, ty, rows, cols, cpu: true, gpu: None, scale: 0.75 };
        let xs: Vec<Vec<_>> = (0..15).map(|t| (0..cols).map(|i| ((i * 13 + t * 7) % 29) as f32 - 14.0).collect()).collect();
        let inputs: Vec<_> = xs.iter().map(Vec::as_slice).collect();
        let mut expected = vec![0.0; rows * xs.len()];
        for (x, y) in xs.iter().zip(expected.chunks_mut(rows)) { m.matvec(x, y); }
        for n in [2, 3, 5, 6, 7, 8, 10, 11, 15] {
            assert_eq!(mat::matvec_rows(&m, &inputs[..n]), expected[..n * rows], "{} batch {n}", ty.name());
        }
    }
}
