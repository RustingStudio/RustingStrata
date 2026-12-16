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
fn tc_matches_the_decode_attention() {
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

/// A sliding layer as the engine calls it: the chunk's own K/V rows in `kc_new`/`vc_new`, the older ones in a ring of
/// `win` rows (position p in row p % win), and the same with `win` 0 for a full layer. The tensor-core kernel against
/// kp16 (the two backends differ only in `STRATA_DS_ATTN_TC`), for one, two and three query heads a K/V head and chunks
/// that are not a multiple of 32.
fn tc_matches_kp16_with_rings() {
    let run = |tc: bool| -> Vec<(String, Vec<f32>)> {
        unsafe {
            std::env::set_var("STRATA_DS_FAST_KERNELS", "1");
            if tc { std::env::set_var("STRATA_DS_ATTN_TC", "1") } else { std::env::remove_var("STRATA_DS_ATTN_TC") }
        }
        let mut out = vec![];
        for (bk, gpu) in common::backends() {
            let gpu = &*gpu;
            if bk != "cuda" { continue; }
            for (g, nkv, pos, nt, win, ext) in [(3usize, 2usize, 100usize, 70usize, 40usize, 16usize), (3, 2, 5, 33, 40, 64), (2, 3, 300, 100, 0, 24), (1, 4, 0, 1, 0, 8), (3, 1, 70, 31, 40, 1000)] {
                let (nh, hd, nr) = (g * nkv, 128usize, 16usize);
                let q = xs(nt * nh * hd + 3)[3..].to_vec();
                let r = xs(nt * nh * nr + 5)[5..].to_vec();
                let sink = xs(nt * nh + 7)[7..].to_vec();
                let gate = xs(nt * nh * hd + 11)[11..].to_vec();
                let bias = xs(ext * nr + 19)[19..].to_vec();
                // Sliding: the old rows are a ring of `win`; the chunk's rows come separately. Full: one cache of pos + nt rows.
                let (cache_rows, ring) = if win > 0 { (win, win) } else { (pos + nt, pos + nt) };
                let k = xs(cache_rows * nkv * hd + 13)[13..].to_vec();
                let v = xs(cache_rows * nkv * hd + 17)[17..].to_vec();
                let kn = xs(nt * nkv * hd + 23)[23..].to_vec();
                let vn = xs(nt * nkv * hd + 29)[29..].to_vec();
                let h16 = |x: &[f32]| -> Vec<u16> { x.iter().map(|&y| half::f16::from_f32(y).to_bits()).collect() };
                let (dq, dr, dsink, dgate, dbias) = (up(gpu, &q), up(gpu, &r), up(gpu, &sink), up(gpu, &gate), up(gpu, &bias));
                let (dkc, dvc) = (up(gpu, &h16(&k)), up(gpu, &h16(&v)));
                let (dkn, dvn) = (up(gpu, &h16(&kn)), up(gpu, &h16(&vn)));
                let dout = gpu.zeros::<f32>(nt * nh * hd).unwrap();
                let (a, b) = if win > 0 { (dkn.addr(), dvn.addr()) } else { (0, 0) };
                gpu.ink_attn_prefill(
                    dq.addr(), dr.addr(), dsink.addr(), dgate.addr(), dkc.addr(), dvc.addr(), a, b, dbias.addr(), dout.addr(),
                    pos, nt, nh, nkv, hd, nr, ext, ring, win,
                ).unwrap();
                out.push((format!("g {g} nkv {nkv} pos {pos} nt {nt} win {win} ext {ext}"), down::<f32>(gpu, &dout)));
            }
        }
        out
    };
    // Each closure call builds its own backend, which reads the flags then; the two kernels round differently, so a run that
    // took the same path twice would give identical bits.
    let (want, got) = (run(false), run(true));
    if want.is_empty() { return; }  // no GPU backend opened
    assert!(want.iter().zip(&got).any(|((_, w), (_, g))| w != g), "both runs gave identical output: the tensor-core kernel was not used");
    for ((name, w), (_, g)) in want.iter().zip(&got) {
        assert!(g.iter().all(|x| x.is_finite()), "{name}: non-finite output");
        let e = rel_l2(g, w);
        eprintln!("{name}: rel L2 {e:.2e}");
        assert!(e < 2e-3, "{name}: relative L2 error {e}");
    }
}

#[test]
fn ink_attn_prefill_tensor_core_kernel() {
    tc_matches_the_decode_attention();
    // The tensor-core kernel needs sm_80 (`int8_mma` at its launcher): on an older card both runs below take kp16, so
    // "the tensor-core kernel was used" cannot hold.
    if let Ok(g) = rusting_strata::cuda::Gpu::new(0) {
        if g.ctx.compute_capability().map_or(false, |cc| cc < (8, 0)) { eprintln!("SKIP: ink_attn_prefill_128_tc needs sm_80"); return; }
    }
    tc_matches_kp16_with_rings();
}
