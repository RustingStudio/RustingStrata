//! The hyper-connection kernels of DeepSeek-V4.1's resident prefill against `deepseek::ops`, bit for bit. Run with
//! STRATA_DS_PREFILL_CHAIN=1 STRATA_DS_PREFILL_RESIDENT=1 cargo test --release --test deepseek_hc -- --ignored
use rusting_strata::{backend::Backend, cuda::Gpu, deepseek::ops::{hc_coeffs, hc_collapse, hc_post, rms_norm, rms_norm_w}};

#[test]
#[ignore = "requires CUDA with STRATA_DS_PREFILL_CHAIN=1 and STRATA_DS_PREFILL_RESIDENT=1"]
fn hc_cuda_bits() {
    let gpu = Gpu::new(0).unwrap();
    let be: &dyn Backend = &gpu;
    assert!(be.ds_hc(), "set STRATA_DS_PREFILL_CHAIN=1 and STRATA_DS_PREFILL_RESIDENT=1");
    let eps = 1e-6;
    // Partial and spare warps, one whole warp, and the model's width.
    for (rows, n) in [(5, 1), (4, 31), (5, 32), (6, 65), (8, 5120)] {
        // Signed zeros, a subnormal, the smallest normal, and values whose sums round.
        let sample = |i: usize| match i % 19 {
            0 => -0.0, 1 => 0.0, 2 => f32::from_bits(1), 3 => -f32::MIN_POSITIVE,
            _ => (((i * 31337 + 27) % 2003) as f32 - 1000.0) * 0.00217,
        };
        let mut x: Vec<f32> = (0..rows * 4 * n).map(sample).collect();
        x[..4 * n].fill(-0.0);
        let f: Vec<f32> = (0..rows * n).map(|i| sample(i + 3)).collect();
        let w: Vec<f32> = (0..n).map(|i| sample(i + 1)).collect();
        let mut c = vec![];
        let mut want = [vec![0f32; rows * n], vec![0f32; rows * n], vec![0f32; rows * 4 * n], vec![0f32; rows * 4 * n]];
        for (t, row) in x.chunks_exact(4 * n).enumerate() {
            let h = hc_coeffs(&std::array::from_fn::<_, 24, _>(|i| sample(i + 9 * t)), &[0.5, 1.25, -0.125], &[0.1; 24], eps, 20);
            c.extend(h.pre.iter().chain(&h.post).chain(&h.comb));
            let [flat, norm, streams, post] = &mut want;
            hc_collapse(row, &h.pre, &mut flat[t * n..][..n]);
            rms_norm_w(&flat[t * n..][..n], &w, eps, &mut norm[t * n..][..n]);
            rms_norm(row, eps, &mut streams[4 * t * n..][..4 * n]);
            hc_post(&f[t * n..][..n], row, &h, &mut post[4 * t * n..][..4 * n]);
        }
        let put = |v: &[f32]| { let b = be.zeros::<f32>(v.len()).unwrap(); be.put(v, &b, 0).unwrap(); b };
        let (xs, ff, wt, coeff) = (put(&x), put(&f), put(&w), put(&c));
        let (y, r) = (be.zeros::<f32>(rows * n).unwrap(), be.zeros::<f32>(x.len()).unwrap());
        be.ds_hc_collapse(xs.addr(), coeff.addr(), y.addr(), rows, n).unwrap();
        let flat: Vec<f32> = be.get(&y, 0, rows * n).unwrap();
        be.ds_hc_rms(y.addr(), wt.addr(), y.addr(), rows, n, eps).unwrap();
        be.ds_hc_rms(xs.addr(), 0, r.addr(), rows, 4 * n, eps).unwrap();
        be.ds_hc_post(xs.addr(), ff.addr(), coeff.addr(), rows, n).unwrap();
        let got = [flat, be.get(&y, 0, rows * n).unwrap(), be.get(&r, 0, x.len()).unwrap(), be.get(&xs, 0, x.len()).unwrap()];
        for ((name, got), want) in ["collapse", "rms_norm_w", "rms_norm", "post"].iter().zip(&got).zip(&want) {
            assert_eq!(got.len(), want.len());
            if let Some(i) = (0..got.len()).find(|&i| got[i].to_bits() != want[i].to_bits()) { panic!("{name} width {n} word {i}: {} vs {}", got[i], want[i]); }
        }
    }
}
