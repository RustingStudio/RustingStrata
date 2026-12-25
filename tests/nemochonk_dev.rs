//! The GPU kernels of NemoChonk: the all-device decode (`nemo_read`, `nemo_write`, `nemo_kv`, `nemo_attn`) and the
//! prompt-chunk path (`nemo_attn_chunk`, `nemo_conv_chunk`, `nemo_gdp_scan`) against plain f32 host code that follows
//! `src/nemochonk/forward.rs`. The CUDA IQ expert projections are checked against the CPU integer dots.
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
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
    eprintln!("backend {bk}");
    let g: &dyn Backend = &*gpu;
    let (n, eps) = (3072usize, 1e-5f32);
    let mut s = 7;
    let x = rand(3 * n, &mut s, 2.0);
    let (w, norm, mix, wr, u) = (rand(3, &mut s, 1.0), rand(n, &mut s, 1.5), rand(9, &mut s, 1.0), rand(3, &mut s, 1.0), rand(n, &mut s, 1.0));
    let (xb, wb, nb, ob) = (common::up(g, &x), common::up(g, &w), common::up(g, &norm), g.zeros::<f32>(n).unwrap());
    g.nemo_read(xb.addr(), wb.addr(), nb.addr(), ob.addr(), n, 1, eps).unwrap();
    let got: Vec<f32> = common::down(g, &ob);
    let sum: Vec<f32> = (0..n).map(|e| (0..3).map(|s| w[s] * x[s * n + e]).sum()).collect();
    let inv = 1.0 / (sum.iter().map(|v| v * v).sum::<f32>() / n as f32 + eps).sqrt();
    let want: Vec<f32> = sum.iter().zip(&norm).map(|(v, w)| v * inv * w).collect();
    assert!(rel(&got, &want) < 1e-5, "nemo_read rel err {:e}", rel(&got, &want));
    let (mb, wrb, ub) = (common::up(g, &mix), common::up(g, &wr), common::up(g, &u));
    g.nemo_write(xb.addr(), mb.addr(), wrb.addr(), ub.addr(), n, 1).unwrap();
    let got: Vec<f32> = common::down(g, &xb);
    let mut want = vec![0f32; 3 * n];
    for o in 0..3 { for e in 0..n { want[o * n + e] = (0..3).map(|i| mix[o * 3 + i] * x[i * n + e]).sum::<f32>() + wr[o] * u[e]; } }
    assert!(rel(&got, &want) < 1e-6, "nemo_write rel err {:e}", rel(&got, &want));
    }
}

/// The block input and output of a chunk of tokens (`nemo_read`, `nemo_write` with nt > 1) against the host's per-token code.
#[test]
fn nemo_read_write_batched_match_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
    eprintln!("backend {bk}");
    let g: &dyn Backend = &*gpu;
    let (n, eps) = (3072usize, 1e-5f32);
    let mut s = 17;
    for nt in [1usize, 5, 64] {
        let (mut x, mut u) = (vec![], vec![]);
        for _ in 0..nt { x.extend(rand(3 * n, &mut s, 2.0)); u.extend(rand(n, &mut s, 1.0)); }
        let (w, norm, mix, wr) = (rand(3, &mut s, 1.0), rand(n, &mut s, 1.5), rand(9, &mut s, 1.0), rand(3, &mut s, 1.0));
        let (xb, wb, nb, mb, wrb, ub) = (common::up(g, &x), common::up(g, &w), common::up(g, &norm), common::up(g, &mix), common::up(g, &wr), common::up(g, &u));
        let ob = g.zeros::<f32>(nt * n).unwrap();
        g.nemo_read(xb.addr(), wb.addr(), nb.addr(), ob.addr(), n, nt, eps).unwrap();
        let got: Vec<f32> = common::down(g, &ob);
        let mut want = vec![0f32; nt * n];
        for t in 0..nt {
            let sum: Vec<f32> = (0..n).map(|e| (0..3).map(|s| w[s] * x[t * 3 * n + s * n + e]).sum()).collect();
            let inv = 1.0 / (sum.iter().map(|v| v * v).sum::<f32>() / n as f32 + eps).sqrt();
            for e in 0..n { want[t * n + e] = sum[e] * inv * norm[e]; }
        }
        assert!(rel(&got, &want) < 1e-5, "{bk} nt={nt}: nemo_read rel err {:e}", rel(&got, &want));
        g.nemo_write(xb.addr(), mb.addr(), wrb.addr(), ub.addr(), n, nt).unwrap();
        let got: Vec<f32> = common::down(g, &xb);
        let mut want = vec![0f32; nt * 3 * n];
        for t in 0..nt {
            for o in 0..3 { for e in 0..n {
                want[t * 3 * n + o * n + e] = (0..3).map(|i| mix[o * 3 + i] * x[t * 3 * n + i * n + e]).sum::<f32>() + wr[o] * u[t * n + e];
            } }
        }
        assert!(rel(&got, &want) < 1e-6, "{bk} nt={nt}: nemo_write rel err {:e}", rel(&got, &want));
    }
    }
}

#[test]
fn nemo_kv_and_attention_match_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
    eprintln!("backend {bk}");
    let g: &dyn Backend = &*gpu;
    let (nh, hd, id, steps, eps) = (16usize, 256usize, 128usize, 40usize, 1e-5f32);
    let mut s = 11;
    let (nw, nb) = (rand(id, &mut s, 1.0), rand(id, &mut s, 0.3));
    let (nwb, nbb) = (common::up(g, &nw), common::up(g, &nb));
    let (kc, vc, ic) = (g.zeros::<f32>(steps * hd).unwrap(), g.zeros::<f32>(steps * hd).unwrap(), g.zeros::<f32>(steps * id).unwrap());
    let (mut hk, mut hv, mut hi) = (vec![], vec![], vec![]);
    for pos in 0..steps {
        let (k, v, ik) = (rand(hd, &mut s, 3.0), rand(hd, &mut s, 3.0), rand(id, &mut s, 3.0));
        let (kb, vb, ib) = (common::up(g, &k), common::up(g, &v), common::up(g, &ik));
        g.nemo_kv(kb.addr(), vb.addr(), ib.addr(), nwb.addr(), nbb.addr(), kc.addr(), vc.addr(), ic.addr(), pos, hd, id, 1, eps).unwrap();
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
}

/// The K/V and indexer-key rows of a chunk of tokens (`nemo_kv` with nt > 1) in one call, against the host's per-token code.
#[test]
fn nemo_kv_batched_match_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
    eprintln!("backend {bk}");
    let g: &dyn Backend = &*gpu;
    let (hd, id, eps, pos0) = (256usize, 128usize, 1e-5f32, 37usize);
    let mut s = 19;
    for nt in [1usize, 8] {
        let (mut k, mut v, mut ik) = (vec![], vec![], vec![]);
        for _ in 0..nt { k.extend(rand(hd, &mut s, 3.0)); v.extend(rand(hd, &mut s, 3.0)); ik.extend(rand(id, &mut s, 3.0)); }
        let (nw, nb) = (rand(id, &mut s, 1.0), rand(id, &mut s, 0.3));
        let (nwb, nbb) = (common::up(g, &nw), common::up(g, &nb));
        let rows = pos0 + nt;
        let (kc, vc, ic) = (g.zeros::<f32>(rows * hd).unwrap(), g.zeros::<f32>(rows * hd).unwrap(), g.zeros::<f32>(rows * id).unwrap());
        let (kb, vb, ib) = (common::up(g, &k), common::up(g, &v), common::up(g, &ik));
        g.nemo_kv(kb.addr(), vb.addr(), ib.addr(), nwb.addr(), nbb.addr(), kc.addr(), vc.addr(), ic.addr(), pos0, hd, id, nt, eps).unwrap();
        let (mut hk, mut hv, mut hi) = (vec![], vec![], vec![]);
        for t in 0..nt {
            let (kt, vt, it) = (&k[t * hd..(t + 1) * hd], &v[t * hd..(t + 1) * hd], &ik[t * id..(t + 1) * id]);
            hk.extend(kt.iter().map(|&x| r16(x)));
            hv.extend(vt.iter().map(|&x| r16(x)));
            let mean = it.iter().sum::<f32>() / id as f32;
            let var = it.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / id as f32;
            let inv = 1.0 / (var + eps).sqrt();
            hi.extend(it.iter().zip(&nw).zip(&nb).map(|((x, w), b)| r16((x - mean) * inv * w + b)));
        }
        let (gk, gv, gi): (Vec<f32>, Vec<f32>, Vec<f32>) = (common::down(g, &kc), common::down(g, &vc), common::down(g, &ic));
        assert!(gk[..pos0 * hd].iter().all(|&x| x == 0.0) && gv[..pos0 * hd].iter().all(|&x| x == 0.0) && gi[..pos0 * id].iter().all(|&x| x == 0.0), "{bk} nt={nt}: wrote rows before pos");
        let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        assert_eq!(diff(&gk[pos0 * hd..], &hk), 0, "{bk} nt={nt}: K rows are not the host's f16 values");
        assert_eq!(diff(&gv[pos0 * hd..], &hv), 0, "{bk} nt={nt}: V rows are not the host's f16 values");
        assert!(rel(&gi[pos0 * id..], &hi) < 1e-3, "{bk} nt={nt}: indexer key rel err {:e}", rel(&gi[pos0 * id..], &hi));
    }
    }
}

/// Attention of a chunk of queries (`nemo_attn_chunk`): plain causal attention over all preceding keys, f16-rounded K/V.
#[test]
fn nemo_attn_chunk_matches_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
    eprintln!("backend {bk}");
    let g: &dyn Backend = &*gpu;
    let (nh, hd) = (16usize, 256usize);
    let mut s = 31;
    for (p0, nt) in [(19usize, 37usize), (0, 5)] {
        let n = p0 + nt;
        let q = rand(nt * nh * hd, &mut s, 1.0);
        let kc: Vec<f32> = rand(n * hd, &mut s, 3.0).into_iter().map(r16).collect();
        let vc: Vec<f32> = rand(n * hd, &mut s, 3.0).into_iter().map(r16).collect();
        let (qb, kb, vb) = (common::up(g, &q), common::up(g, &kc), common::up(g, &vc));
        let ob = g.zeros::<f32>(nt * nh * hd).unwrap();
        g.nemo_attn_chunk(qb.addr(), kb.addr(), vb.addr(), ob.addr(), p0, nt, nh, hd, 1.0 / (hd as f32).sqrt()).unwrap();
        let got: Vec<f32> = common::down(g, &ob);
        let mut want = vec![0f32; nt * nh * hd];
        for t in 0..nt {
            let nk = p0 + t + 1;
            for h in 0..nh {
                let qh = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                let mut p: Vec<f32> = (0..nk).map(|j| qh.iter().zip(&kc[j * hd..(j + 1) * hd]).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()).collect();
                let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                let mut z = 0f32;
                for x in p.iter_mut() { *x = (*x - mx).exp(); z += *x; }
                for (j, x) in p.iter().enumerate() {
                    let w = x / z;
                    for d in 0..hd { want[(t * nh + h) * hd + d] += w * vc[j * hd + d]; }
                }
            }
        }
        let e = rel(&got, &want);
        eprintln!("nemo_attn_chunk p0={p0} nt={nt}: rel err {e:e}");
        assert!(e < 1e-4, "nemo_attn_chunk p0={p0} nt={nt} rel err {e:e}");
    }
    }
}

/// A chunk of the recurrent layer (`nemo_conv_chunk`, `nemo_conv_state`, `nemo_gdp_scan`) against the host's per-token code of
/// `NemoModel::gdp`, over two chunks so that the conv state and the delta-net state carry over.
#[test]
fn nemo_gdp_chunk_matches_host() {
    for (name, gpu) in common::backends() {
        eprintln!("testing {name} recurrent scan");
        check_gdp(&*gpu);
    }
}

fn check_gdp(g: &dyn Backend) {
    let (h, dk, dv, r, eps) = (4usize, 128usize, 64usize, 3usize, 1e-5f32);
    let ch = h * (dk + r * (dk + dv));
    let mut s = 21;
    let (w, a, dtb, norm) = (rand(ch * 4, &mut s, 0.7), rand(h, &mut s, 1.0).iter().map(|x| -x.abs() - 0.1).collect::<Vec<_>>(), rand(h, &mut s, 0.5), rand(h * dv, &mut s, 1.0));
    let (wb, ab, dtbb, nb) = (common::up(g, &w), common::up(g, &a), common::up(g, &dtb), common::up(g, &norm));
    let (cb, sb) = (g.zeros::<f32>(3 * ch).unwrap(), g.zeros::<f32>(h * dv * dk).unwrap());
    let (mut hc, mut hs) = (vec![0f32; 3 * ch], vec![0f32; h * dv * dk]);
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let sigm = |x: f32| 1.0 / (1.0 + (-x).exp());
    for nt in [37usize, 5, 1, 2] {
        let (qkv, al, be, gt) = (rand(nt * ch, &mut s, 2.0), rand(nt * h, &mut s, 1.0), rand(nt * r * h, &mut s, 2.0), rand(nt * h * dv, &mut s, 2.0));
        let (qb, alb, beb, gtb) = (common::up(g, &qkv), common::up(g, &al), common::up(g, &be), common::up(g, &gt));
        let (mb, ob) = (g.zeros::<f32>(nt * ch).unwrap(), g.zeros::<f32>(nt * h * dv).unwrap());
        if nt == 1 {
            g.conv_silu(qb.addr(), cb.addr(), wb.addr(), mb.addr(), ch, 4, 0, 1e-6).unwrap();
            g.nemo_gdp(mb.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), nb.addr(), sb.addr(), ob.addr(), h, dk, dv, r, 1.0 / (dk as f32).sqrt(), eps, None).unwrap();
        } else {
            g.nemo_conv_chunk(qb.addr(), cb.addr(), wb.addr(), mb.addr(), ch, nt, h * (1 + r)).unwrap();
            g.nemo_conv_state(qb.addr(), cb.addr(), ch, nt).unwrap();
            g.nemo_gdp_scan(mb.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), nb.addr(), sb.addr(), ob.addr(), h, dk, dv, r, nt, ch, 1.0 / (dk as f32).sqrt(), eps, None).unwrap();
        }
        // Host: conv, l2 norm of q and the k updates, then the core per token.
        let inp: Vec<f32> = hc.iter().chain(&qkv).copied().collect();
        let mut mixed = vec![0f32; nt * ch];
        for t in 0..nt { for c in 0..ch {
            mixed[t * ch + c] = silu((0..4).map(|j| w[c * 4 + j] * inp[(t + j) * ch + c]).sum());
        } }
        hc = inp[nt * ch..].to_vec();
        for t in 0..nt { for v in 0..=r { for hd in 0..h {
            let at = t * ch + v * h * dk + hd * dk;
            let inv = 1.0 / (mixed[at..at + dk].iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            for x in &mut mixed[at..at + dk] { *x *= inv; }
        } } }
        let mut want = vec![0f32; nt * h * dv];
        for t in 0..nt { for hd in 0..h {
            let e = { let x = al[t * h + hd] + dtb[hd]; (if x > 20.0 { x } else { x.exp().ln_1p() } * a[hd]).exp() };
            let q = &mixed[t * ch + hd * dk..][..dk];
            let mut res = vec![0f32; dv];
            for j in 0..dv {
                let row = &mut hs[(hd * dv + j) * dk..][..dk];
                for x in row.iter_mut() { *x *= e; }
                for step in 0..r {
                    let k = &mixed[t * ch + h * dk + step * h * dk + hd * dk..][..dk];
                    let vv = mixed[t * ch + h * dk * (1 + r) + step * h * dv + hd * dv + j];
                    let delta = (vv - row.iter().zip(k).map(|(x, y)| x * y).sum::<f32>()) * sigm(be[(t * r + step) * h + hd]);
                    for (x, kk) in row.iter_mut().zip(k) { *x += delta * kk; }
                }
                res[j] = row.iter().zip(q).map(|(x, y)| x * y).sum::<f32>() / (dk as f32).sqrt() * silu(gt[(t * h + hd) * dv + j]);
            }
            let ms = res.iter().map(|x| x * x).sum::<f32>() / dv as f32;
            for j in 0..dv { want[(t * h + hd) * dv + j] = res[j] / (ms + eps).sqrt() * norm[hd * dv + j]; }
        } }
        let (got, gs, gc): (Vec<f32>, Vec<f32>, Vec<f32>) = (common::down(g, &ob), common::down(g, &sb), common::down(g, &cb));
        assert!(rel(&got, &want) < 1e-4, "chunk of {nt}: output rel err {:e}", rel(&got, &want));
        assert!(rel(&gs, &hs) < 1e-4, "chunk of {nt}: state rel err {:e}", rel(&gs, &hs));
        assert!(rel(&gc, &hc) < 1e-6, "chunk of {nt}: conv state rel err {:e}", rel(&gc, &hc));
    }
}

#[test]
fn nemo_relu_sqr_matches_host_with_partial_block() {
    let mut seed = 63;
    let input = rand(1031, &mut seed, 80.0);
    for (name, gpu) in common::backends() {
        for lim in [0.0f32, 16.0] {
            let buf = common::up(&*gpu, &input);
            gpu.relu_sqr(buf.addr(), input.len(), lim).unwrap();
            let got = gpu.get::<f32>(&buf, 0, input.len()).unwrap();
            for (&x, y) in input.iter().zip(got) {
                let v = if lim > 0.0 { lim * (x / lim).tanh() } else { x };
                let expected = v.max(0.0).powi(2);
                assert!((y - expected).abs() <= 2e-6 * expected.max(1.0), "{name} {x} {y} {expected}");
            }
        }
    }
}

/// Check a chunk straddling the cutoff, a non-aligned prefix and single-token
/// decode. Integer-valued projections give exact rankings including ties.
#[test]
fn nemo_sparse_keys_and_attention_match_host() {
    for (name, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
        eprintln!("checking sparse attention on {name}");
        let g = &*gpu;
        for (n, nt) in [(2051usize, 6usize), (4099, 3), (8193, 1)] {
            let (nh, hd, top) = (2, 256, 2048);
            let mut keys = vec![0f32; n * 128];
            let mut queries = vec![0f32; nt * 4 * 128];
            let mut weights = vec![0f32; nt * 4];
            for j in 0..n {
                for h in 0..4 { keys[j * 128 + h * 33] = ((j * (17 + h) % 79) as f32) - 25.0; }
            }
            for t in 0..nt {
                for h in 0..4 {
                    queries[(t * 4 + h) * 128 + h * 33] = (1 + t + h) as f32;
                    weights[t * 4 + h] = if nt > 1 && t + 1 == nt { 0.0 } else { [1., -2., 3., -4.][h] };
                }
            }
            let (qb, wb, kb) = (common::up(g, &queries), common::up(g, &weights), common::up(g, &keys));
            let (scratch, ids) = (g.zeros::<u32>(nt*n).unwrap(), g.zeros::<u32>(nt*top).unwrap());
            g.nemo_select(qb.addr(), wb.addr(), kb.addr(), scratch.addr(), ids.addr(), nt, n, 0.5).unwrap();
            let selected: Vec<u32> = common::down(g, &ids);
            let mut seed = 43;
            let (q, k, v) = (rand(nt*nh*hd, &mut seed, 1.5), rand(n*hd, &mut seed, 1.5), rand(n*hd, &mut seed, 1.0));
            let (qdev, kdev, vdev) = (common::up(g, &q), common::up(g, &k), common::up(g, &v));
            let out = g.zeros::<f32>(q.len()).unwrap();
            let mut want = vec![0.0; q.len()];
            for t in 0..nt {
                let valid = n - nt + t + 1;
                let mut ranked: Vec<_> = (0..valid).map(|j| {
                    let s: f32 = (0..4).map(|h| {
                        let i = t * 4 + h;
                        (queries[i * 128 + h * 33] * keys[j * 128 + h * 33]).max(0.0) * weights[i] * 0.5
                    }).sum();
                    (s, j as u32)
                }).collect();
                ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let mut positions: Vec<_> = ranked.iter().take(top).map(|p| p.1).collect();
                positions.sort_unstable();
                let got = &selected[t*top..t*top+positions.len()];
                assert!(got == positions, "{name} n={n} t={t} first mismatch {:?}", got.iter().zip(&positions).position(|(a,b)| a != b));
                for h in 0..nh {
                    let at = (t*nh+h)*hd;
                    let scores: Vec<_> = positions.iter().map(|&j| {
                        q[at..at+hd].iter().zip(&k[j as usize*hd..]).map(|(x,y)| x*y).sum::<f32>() / 16.0
                    }).collect();
                    let max = scores.iter().copied().fold(f32::MIN, f32::max);
                    let z: f32 = scores.iter().map(|s| (s-max).exp()).sum();
                    for (&j, score) in positions.iter().zip(scores) {
                        let prob = (score-max).exp()/z;
                        for d in 0..hd { want[at+d] += prob*v[j as usize*hd+d]; }
                    }
                }
            }
            g.nemo_attend(qdev.addr(), kdev.addr(), vdev.addr(), ids.addr(), out.addr(), n-nt, nt, nh, 1.0/16.0).unwrap();
            let got: Vec<f32> = common::down(g, &out);
            let err = rel(&got, &want);
            eprintln!("{name} n={n} nt={nt} relative error {err:e}");
            assert!(err < 1e-4);
        }
    }
}

/// `nemo_gdp` (one token) with a value width under the 64 invocations of a head: the extra invocations must not touch
/// the next head's rows, the RMS norm or the memory after `o` and the state.
#[test]
fn nemo_gdp_narrow_value_width_matches_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
    eprintln!("backend {bk}");
    let g: &dyn Backend = &*gpu;
    let (h, dk, dv, r, eps) = (3usize, 128usize, 32usize, 3usize, 1e-5f32);
    let mut s = 33;
    let mixed = rand(h * (dk + r * (dk + dv)), &mut s, 2.0);
    let (al, be, gt) = (rand(h, &mut s, 1.0), rand(r * h, &mut s, 2.0), rand(h * dv, &mut s, 2.0));
    let (a, dtb, norm) = (rand(h, &mut s, 1.0).iter().map(|x| -x.abs() - 0.1).collect::<Vec<_>>(), rand(h, &mut s, 0.5), rand(h * dv, &mut s, 1.0));
    let st0 = rand(h * dv * dk, &mut s, 0.5);
    let pad = 64usize; // sentinel floats after the state and the output
    let mut st_in = st0.clone(); st_in.extend(vec![7.0f32; pad]);
    let o_in = vec![7.0f32; h * dv + pad];
    let (mb, alb, beb, gtb, ab, dtbb, nb) = (common::up(g, &mixed), common::up(g, &al), common::up(g, &be), common::up(g, &gt), common::up(g, &a), common::up(g, &dtb), common::up(g, &norm));
    let (sb, ob) = (common::up(g, &st_in), common::up(g, &o_in));
    g.nemo_gdp(mb.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), nb.addr(), sb.addr(), ob.addr(), h, dk, dv, r, 1.0 / (dk as f32).sqrt(), eps, None).unwrap();
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let sigm = |x: f32| 1.0 / (1.0 + (-x).exp());
    let (mut hs, mut want) = (st0.clone(), vec![0f32; h * dv]);
    for hd in 0..h {
        let l2 = |at: usize| { let v = &mixed[at..at + dk]; let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt(); v.iter().map(|x| x * inv).collect::<Vec<f32>>() };
        let q = l2(hd * dk);
        let ks: Vec<Vec<f32>> = (0..r).map(|step| l2(h * dk + step * h * dk + hd * dk)).collect();
        let e = { let x = al[hd] + dtb[hd]; (if x > 20.0 { x } else { x.exp().ln_1p() } * a[hd]).exp() };
        let mut res = vec![0f32; dv];
        for j in 0..dv {
            let row = &mut hs[(hd * dv + j) * dk..][..dk];
            for x in row.iter_mut() { *x *= e; }
            for step in 0..r {
                let vv = mixed[h * dk * (1 + r) + step * h * dv + hd * dv + j];
                let delta = (vv - row.iter().zip(&ks[step]).map(|(x, y)| x * y).sum::<f32>()) * sigm(be[step * h + hd]);
                for (x, kk) in row.iter_mut().zip(&ks[step]) { *x += delta * kk; }
            }
            res[j] = row.iter().zip(&q).map(|(x, y)| x * y).sum::<f32>() / (dk as f32).sqrt() * silu(gt[hd * dv + j]);
        }
        let ms = res.iter().map(|x| x * x).sum::<f32>() / dv as f32;
        for j in 0..dv { want[hd * dv + j] = res[j] / (ms + eps).sqrt() * norm[hd * dv + j]; }
    }
    let (got_o, got_s): (Vec<f32>, Vec<f32>) = (common::down(g, &ob), common::down(g, &sb));
    assert!(rel(&got_o[..h * dv], &want) < 1e-4, "{bk}: output rel err {:e}", rel(&got_o[..h * dv], &want));
    assert!(rel(&got_s[..h * dv * dk], &hs) < 1e-4, "{bk}: state rel err {:e}", rel(&got_s[..h * dv * dk], &hs));
    assert!(got_o[h * dv..].iter().all(|&x| x == 7.0), "{bk}: wrote past the output");
    assert!(got_s[h * dv * dk..].iter().all(|&x| x == 7.0), "{bk}: wrote past the state");
    }
}

#[test]
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
fn cuda_nemo_iq_matches_host_expert_rows() {
    use rusting_strata::{deepseek::mat::{Mat, matvec_rows}, quant::GgmlType};
    let _guard = common::gpu_lock();
    if ["STRATA_CPU_REF", "STRATA_AVX512", "STRATA_SCALAR"].iter().any(|k| std::env::var_os(k).is_some()) {
        return eprintln!("SKIP: non-default CPU dot products");
    }
    for (_, gpu) in common::backends_except(&["vulkan", "hip"]) {
        let g = &*gpu;
        let mut seed = 8941u64;
        let rows = 32;
        for (ty, cols) in [(GgmlType::IQ2XXS, 768usize), (GgmlType::IQ2XS, 768),
                           (GgmlType::IQ2S, 4096), (GgmlType::IQ1S, 4096)] {
            let mut weights = vec![0u8; rows * ty.row_bytes(cols as u64)];
            for byte in &mut weights {
                seed = seed.wrapping_mul(6364136223846793005u64).wrapping_add(1);
                *byte = (seed >> 32) as u8;
            }
            for b in weights.chunks_exact_mut(ty.block_bytes()) {
                let d = f16::from_f32(0.001 + b[2] as f32 * 0.00001);
                b[..2].copy_from_slice(&d.to_le_bytes());
            }
            let m = Mat { data: &weights, ty, rows, cols, cpu: true, gpu: None, scale: 1.0 };
            let mut x = rand(7 * cols, &mut seed, 0.9);
            x[..256].fill(0.0);
            x[cols + 11] = -1.0;
            x[cols + 32] = 1.0;
            let w = common::up(g, &weights);
            let xb = common::up(g, &x);
            let q = g.zeros::<u32>(x.len() / 256 * 65).unwrap();
            let tiles = common::up(g, &[w.addr(), 4u64 << 32, w.addr(), (3u64 << 32) | 4]);
            for indexed in [false, true] {
                let ids = if indexed { [3, 5, 1, 0, 3, 2, 6] } else { [0, 1, 2, 3, 4, 5, 6] };
                let idx = common::up(g, &ids);
                let out = g.zeros::<f32>(rows * ids.len()).unwrap();
                g.nemo_iq(ty, tiles.addr(), 2, if indexed { idx.addr() } else { 0 }, xb.addr(),
                    q.addr(), out.addr(), rows, cols, ids.len()).unwrap();
                let xs = ids.map(|i| &x[i as usize * cols..(i as usize + 1) * cols]);
                let want = matvec_rows(&m, &xs);
                let got: Vec<f32> = common::down(g, &out);
                for (i, (a, b)) in got.iter().zip(want).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{ty:?} indexed={indexed} at {i}: {a} vs {b}");
                }
            }
        }
    }
}
