//! The Vulkan kernels of NemoChonk's all-device decode (`nemo_read`, `nemo_write`, `nemo_kv`, `nemo_attn`) against plain
//! f32 host code that follows `src/nemochonk/forward.rs`.
mod common;
use half::f16;
use rusting_strata::backend::Backend;

fn rand(n: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
    (0..n).map(|_| { *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (((*seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 2.0 * scale }).collect()
}
fn r16(x: f32) -> f32 { f16::from_f32(x).to_f32() }
fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2)));
    (n / d.max(1e-30)).sqrt()
}

#[test]
fn nemo_read_write_match_host() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let (n, eps) = (3072usize, 1e-5f32);
    let mut s = 7;
    let x = rand(3 * n, &mut s, 2.0);
    let (w, norm, mix, wr, u) = (rand(3, &mut s, 1.0), rand(n, &mut s, 1.5), rand(9, &mut s, 1.0), rand(3, &mut s, 1.0), rand(n, &mut s, 1.0));
    let (xb, wb, nb, ob) = (common::up(g, &x), common::up(g, &w), common::up(g, &norm), g.zeros::<f32>(n).unwrap());
    g.nemo_read(xb.addr(), wb.addr(), nb.addr(), ob.addr(), n, eps).unwrap();
    let got: Vec<f32> = common::down(g, &ob);
    let sum: Vec<f32> = (0..n).map(|e| (0..3).map(|s| w[s] * x[s * n + e]).sum()).collect();
    let inv = 1.0 / (sum.iter().map(|v| v * v).sum::<f32>() / n as f32 + eps).sqrt();
    let want: Vec<f32> = sum.iter().zip(&norm).map(|(v, w)| v * inv * w).collect();
    assert!(rel(&got, &want) < 1e-5, "nemo_read rel err {:e}", rel(&got, &want));
    let (mb, wrb, ub) = (common::up(g, &mix), common::up(g, &wr), common::up(g, &u));
    g.nemo_write(xb.addr(), mb.addr(), wrb.addr(), ub.addr(), n).unwrap();
    let got: Vec<f32> = common::down(g, &xb);
    let mut want = vec![0f32; 3 * n];
    for o in 0..3 { for e in 0..n { want[o * n + e] = (0..3).map(|i| mix[o * 3 + i] * x[i * n + e]).sum::<f32>() + wr[o] * u[e]; } }
    assert!(rel(&got, &want) < 1e-6, "nemo_write rel err {:e}", rel(&got, &want));
}

#[test]
fn nemo_kv_and_attention_match_host() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let (nh, hd, id, steps, eps) = (16usize, 256usize, 128usize, 40usize, 1e-5f32);
    let mut s = 11;
    let (nw, nb) = (rand(id, &mut s, 1.0), rand(id, &mut s, 0.3));
    let (nwb, nbb) = (common::up(g, &nw), common::up(g, &nb));
    let (kc, vc, ic) = (g.zeros::<f32>(steps * hd).unwrap(), g.zeros::<f32>(steps * hd).unwrap(), g.zeros::<f32>(steps * id).unwrap());
    let (mut hk, mut hv, mut hi) = (vec![], vec![], vec![]);
    for pos in 0..steps {
        let (k, v, ik) = (rand(hd, &mut s, 3.0), rand(hd, &mut s, 3.0), rand(id, &mut s, 3.0));
        let (kb, vb, ib) = (common::up(g, &k), common::up(g, &v), common::up(g, &ik));
        g.nemo_kv(kb.addr(), vb.addr(), ib.addr(), nwb.addr(), nbb.addr(), kc.addr(), vc.addr(), ic.addr(), pos, hd, id, eps).unwrap();
        hk.extend(k.iter().map(|&x| r16(x)));
        hv.extend(v.iter().map(|&x| r16(x)));
        let mean = ik.iter().sum::<f32>() / id as f32;
        let var = ik.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / id as f32;
        let inv = 1.0 / (var + eps).sqrt();
        hi.extend(ik.iter().zip(&nw).zip(&nb).map(|((x, w), b)| r16((x - mean) * inv * w + b)));
    }
    let (gk, gv, gi): (Vec<f32>, Vec<f32>, Vec<f32>) = (common::down(g, &kc), common::down(g, &vc), common::down(g, &ic));
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    eprintln!("cache entries that differ from the host's f16 rounding: k {} of {}, v {} of {}, idx {} of {}", diff(&gk, &hk), hk.len(), diff(&gv, &hv), hv.len(), diff(&gi, &hi), hi.len());
    assert_eq!(diff(&gk, &hk), 0, "K rows are not the host's f16 values");
    assert_eq!(diff(&gv, &hv), 0, "V rows are not the host's f16 values");
    assert!(rel(&gi, &hi) < 1e-3, "indexer key rel err {:e}", rel(&gi, &hi));
    // Attention over the cache the host built.
    let q = rand(nh * hd, &mut s, 1.0);
    let (qb, ob) = (common::up(g, &q), g.zeros::<f32>(nh * hd).unwrap());
    let (hkb, hvb) = (common::up(g, &hk), common::up(g, &hv));
    g.nemo_attn(qb.addr(), hkb.addr(), hvb.addr(), ob.addr(), steps, hd, nh, 1.0 / (hd as f32).sqrt()).unwrap();
    let got: Vec<f32> = common::down(g, &ob);
    let mut want = vec![0f32; nh * hd];
    for h in 0..nh {
        let mut p: Vec<f32> = (0..steps).map(|j| q[h * hd..(h + 1) * hd].iter().zip(&hk[j * hd..(j + 1) * hd]).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()).collect();
        let mx = p.iter().cloned().fold(f32::MIN, f32::max);
        let mut z = 0f32;
        for x in p.iter_mut() { *x = (*x - mx).exp(); z += *x; }
        for (j, x) in p.iter().enumerate() { let w = x / z; for d in 0..hd { want[h * hd + d] += w * hv[j * hd + d]; } }
    }
    assert!(rel(&got, &want) < 1e-5, "nemo_attn rel err {:e}", rel(&got, &want));
}
