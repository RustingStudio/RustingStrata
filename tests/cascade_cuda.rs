//! Check Cascade's four-tap history and recurrent state across a split prompt.
mod common;
use common::{down, up};
use rusting_strata::ops::silu;

#[test]
fn cascade_scan_matches_cpu_after_split() {
    let values = |n: usize| (0..n).map(|i| ((i * 73 % 193) as f32 - 96.) / 256.).collect::<Vec<_>>();
    for (name, gpu) in common::backends() {
        if name != "cuda" {
            continue;
        }
        let gpu = &*gpu;
        let mut params = values(30912);
        params[30784..30848].fill(-0.2);
        let mut hist = values(3 * 6144);
        let mut state = values(4096 * 128);
        let weights = up(gpu, &params);
        let mut history = up(gpu, &hist);
        let mut next = gpu.zeros::<f32>(hist.len()).unwrap();
        let recurrent = up(gpu, &state);
        for n in [2, 9] {
            let proj = values(n * 10304);
            let input = up(gpu, &proj);
            let scratch = gpu.zeros::<f32>(n * (6144 + 128)).unwrap();
            let output = gpu.zeros::<f32>(n * 4096).unwrap();
            gpu.cascade_scan(
                input.addr(),
                weights.addr(),
                history.addr(),
                next.addr(),
                scratch.addr(),
                recurrent.addr(),
                output.addr(),
                n,
            )
            .unwrap();
            let actual = down::<f32>(gpu, &output);
            for (p, out) in proj.chunks_exact(10304).zip(actual.chunks_exact(4096)) {
                let mut xbc = vec![0.; 6144];
                for (i, dst) in xbc.iter_mut().enumerate() {
                    let h = &mut hist[i * 3..][..3];
                    let w = &params[i * 4..][..4];
                    let v = p[4096 + i];
                    *dst = silu(h[0] * w[0] + h[1] * w[1] + h[2] * w[2] + v * w[3] + params[24576 + i]);
                    h.copy_within(1.., 0);
                    h[2] = v;
                }
                for ch in 0..4096 {
                    let head = ch / 64;
                    let group = head / 8;
                    let dt = (p[10240 + head] + params[30720 + head]).exp().ln_1p();
                    let decay = (dt * params[30784 + head]).exp();
                    let mut y = 0.;
                    for j in 0..128 {
                        let s = &mut state[ch * 128 + j];
                        let i = group * 128 + j;
                        *s = *s * decay + xbc[4096 + i] * (dt * xbc[ch]);
                        y += *s * xbc[5120 + i];
                    }
                    let expected = silu(p[ch]) * (y + params[30848 + head] * xbc[ch]);
                    assert!(
                        (out[ch] - expected).abs() < 1e-5,
                        "channel {ch}: {} vs {expected}",
                        out[ch]
                    );
                }
            }
            assert_eq!(down::<f32>(gpu, &next), hist);
            assert!(
                down::<f32>(gpu, &recurrent)
                    .iter()
                    .zip(&state)
                    .all(|(a, b)| (a - b).abs() < 1e-5)
            );
            std::mem::swap(&mut history, &mut next);
        }
    }
}
