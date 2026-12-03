//! The tensor-core prompt attention (`STRATA_DS_ATTN_TC=1`, `ink_attn_prefill_128_tc`) against the per-token decode
//! attention, which is the reference of `inkling2_prefill.rs`. Separate test binary so the env is isolated.
mod common;
use common::{down, up};

fn xs(n: usize) -> Vec<f32> { (0..n).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect() }

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

/// 70 queries (two partial tiles of 32) of 3 query heads over 2 K/V heads, `nr` = 16, with and without earlier rows
/// (`pos`), and a bias reach (`ext`) shorter than the context so that some tiles skip the bias.
#[test]
fn ink_attn_prefill_tc_matches_the_decode_attention() {
    unsafe { std::env::set_var("STRATA_DS_ATTN_TC", "1") };
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        if bk != "cuda" || std::env::var_os("STRATA_KV").is_some() || std::env::var_os("STRATA_DS_ATTN_OLD").is_some() { continue; }
        for (pos, ext) in [(0usize, 12usize), (45, 12), (45, 200), (100, 40)] {
            let (nh, nkv, hd, nr, nt) = (6usize, 2usize, 128usize, 16usize, 70usize);
            let rows = pos + nt;
            let q = xs(nt * nh * hd + 3)[3..].to_vec();
            let r = xs(nt * nh * nr + 5)[5..].to_vec();
            let sink = xs(nt * nh + 7)[7..].to_vec();
            let gate = xs(nt * nh * hd + 11)[11..].to_vec();
            let k = xs(rows * nkv * hd + 13)[13..].to_vec();
            let v = xs(rows * nkv * hd + 17)[17..].to_vec();
            let bias = xs(ext * nr + 19)[19..].to_vec();
            let kc: Vec<u16> = k.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
            let vc: Vec<u16> = v.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
            let (dq, dr, dsink, dgate) = (up(gpu, &q), up(gpu, &r), up(gpu, &sink), up(gpu, &gate));
            let (dkc, dvc, dbias) = (up(gpu, &kc), up(gpu, &vc), up(gpu, &bias));
            let dout = gpu.zeros::<f32>(nt * nh * hd).unwrap();
            gpu.ink_attn_prefill(
                dq.addr(), dr.addr(), dsink.addr(), dgate.addr(), dkc.addr(), dvc.addr(), 0, 0, dbias.addr(), dout.addr(),
                pos, nt, nh, nkv, hd, nr, ext, rows, 0,
            ).unwrap();
            let got = down::<f32>(gpu, &dout);
            let dsc = gpu.zeros::<f32>(nh * rows.div_ceil(64) * (hd + 2)).unwrap();
            let mut want = Vec::with_capacity(nt * nh * hd);
            for tok in 0..nt {
                let dout1 = gpu.zeros::<f32>(nh * hd).unwrap();
                gpu.ink_attn(
                    dq.addr() + (tok * nh * hd * 4) as u64,
                    dr.addr() + (tok * nh * nr * 4) as u64,
                    dsink.addr() + (tok * nh * 4) as u64,
                    dgate.addr() + (tok * nh * hd * 4) as u64,
                    dkc.addr(), dvc.addr(), dbias.addr(), dsc.addr(), dout1.addr(),
                    pos + tok + 1, pos + tok, nh, nkv, hd, nr, ext,
                ).unwrap();
                want.extend_from_slice(&down::<f32>(gpu, &dout1));
            }
            assert!(got.iter().all(|x| x.is_finite()), "pos {pos} ext {ext}: non-finite output");
            let e = rel_l2(&got, &want);
            eprintln!("pos {pos} ext {ext}: rel L2 {e:.2e}");
            assert!(e < 2e-3, "pos {pos} ext {ext}: relative L2 error {e}");
        }
    }
}
