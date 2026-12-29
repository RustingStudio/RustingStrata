//! The GPU kernels of NemoChonk: the all-device decode (`nemo_read`, `nemo_write`, `nemo_kv`, `nemo_attn`) and the
//! prompt chunks (`nemo_attn_chunk`, `nemo_conv_chunk`, `nemo_gdp_scan`, `nemo_gdp_ring`, `attn_sel` with one
//! K/V head, `relu_sqr`, and `conv_seq` and `moe_combine_seq` past one launch's grid) against plain f32 host code that
//! follows `src/nemochonk/forward.rs`. The CUDA IQ expert projections are checked against the CPU integer dots.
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
}

/// `nemo_read_rows` and `nemo_write_rows` on 5 tokens against the host's per-token code: token r's streams at `x + r * 3n`.
#[test]
fn nemo_read_write_rows_match_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
        eprintln!("backend {bk}");
        let g: &dyn Backend = &*gpu;
        let (n, eps, rows) = (3072usize, 1e-5f32, 5usize);
        let mut s = 17;
        let x = rand(rows * 3 * n, &mut s, 2.0);
        let (w, norm, mix, wr, u) = (rand(3, &mut s, 1.0), rand(n, &mut s, 1.5), rand(9, &mut s, 1.0), rand(3, &mut s, 1.0), rand(rows * n, &mut s, 1.0));
        let (xb, wb, nb, ob) = (common::up(g, &x), common::up(g, &w), common::up(g, &norm), g.zeros::<f32>(rows * n).unwrap());
        g.nemo_read_rows(xb.addr(), wb.addr(), nb.addr(), ob.addr(), n, eps, rows).unwrap();
        let got: Vec<f32> = common::down(g, &ob);
        let mut want = vec![0f32; rows * n];
        for r in 0..rows {
            let xr = &x[r * 3 * n..][..3 * n];
            let sum: Vec<f32> = (0..n).map(|e| (0..3).map(|s| w[s] * xr[s * n + e]).sum()).collect();
            let inv = 1.0 / (sum.iter().map(|v| v * v).sum::<f32>() / n as f32 + eps).sqrt();
            for e in 0..n { want[r * n + e] = sum[e] * inv * norm[e]; }
        }
        assert!(rel(&got, &want) < 1e-5, "{bk}: nemo_read_rows rel err {:e}", rel(&got, &want));
        let (mb, wrb, ub) = (common::up(g, &mix), common::up(g, &wr), common::up(g, &u));
        g.nemo_write_rows(xb.addr(), mb.addr(), wrb.addr(), ub.addr(), n, rows).unwrap();
        let got: Vec<f32> = common::down(g, &xb);
        let mut want = vec![0f32; rows * 3 * n];
        for r in 0..rows { for o in 0..3 { for e in 0..n {
            want[r * 3 * n + o * n + e] = (0..3).map(|i| mix[o * 3 + i] * x[r * 3 * n + i * n + e]).sum::<f32>() + wr[o] * u[r * n + e];
        } } }
        assert!(rel(&got, &want) < 1e-6, "{bk}: nemo_write_rows rel err {:e}", rel(&got, &want));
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
/// `NemoModel::gdp`, over two chunks so that the conv state and the delta-net state carry over. Head 1's q and k inputs
/// are zero and head 2's about 1e-4: the norm x / sqrt(sum x^2 + 1e-6) keeps the first at exactly zero and must not
/// inflate the second to unit length.
#[test]
fn nemo_gdp_chunk_matches_host() {
    for (name, gpu) in common::backends() {
        eprintln!("testing {name} recurrent scan");
        check_gdp(&*gpu, false);
        // The card's prompt path has its own entry for the scan (`nemo_gdp_ring`), on Vulkan and HIP.
        if name != "cuda" { check_gdp(&*gpu, true); }
    }
}

fn check_gdp(g: &dyn Backend, ring: bool) {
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
        let (mut qkv, al, be, gt) = (rand(nt * ch, &mut s, 2.0), rand(nt * h, &mut s, 1.0), rand(nt * r * h, &mut s, 2.0), rand(nt * h * dv, &mut s, 2.0));
        for t in 0..nt { for v in 0..=r { for (hd, f) in [(1usize, 0.0f32), (2, 1e-4)] {
            for x in &mut qkv[t * ch + v * h * dk + hd * dk..][..dk] { *x *= f; }
        } } }
        let (qb, alb, beb, gtb) = (common::up(g, &qkv), common::up(g, &al), common::up(g, &be), common::up(g, &gt));
        let (mb, ob, rb) = (g.zeros::<f32>(nt * ch).unwrap(), g.zeros::<f32>(nt * h * dv).unwrap(), g.zeros::<f32>(nt * h * 16).unwrap());
        if nt == 1 && !ring {
            g.conv_silu(qb.addr(), cb.addr(), wb.addr(), mb.addr(), ch, 4, 0, 1e-6).unwrap();
            g.nemo_gdp(mb.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), nb.addr(), sb.addr(), ob.addr(), h, dk, dv, r, 1.0 / (dk as f32).sqrt(), eps, None).unwrap();
        } else {
            g.nemo_conv_chunk(qb.addr(), cb.addr(), wb.addr(), mb.addr(), ch, nt, h * (1 + r)).unwrap();
            g.nemo_conv_state(qb.addr(), cb.addr(), ch, nt).unwrap();
            let scale = 1.0 / (dk as f32).sqrt();
            if ring {
                g.nemo_gdp_ring(mb.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), nb.addr(), sb.addr(), ob.addr(), rb.addr(), h, dk, dv, r, nt, ch, scale, eps, None).unwrap();
            } else {
                g.nemo_gdp_scan(mb.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), nb.addr(), sb.addr(), ob.addr(), h, dk, dv, r, nt, ch, scale, eps, None).unwrap();
            }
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
        for t in 0..nt {
            assert!(got[(t * h + 1) * dv..][..dv].iter().all(|&x| x == 0.0), "chunk of {nt}: token {t}'s zero head gave output");
            let (a, b) = (&got[(t * h + 2) * dv..][..dv], &want[(t * h + 2) * dv..][..dv]);
            assert!(rel(a, b) < 1e-3, "chunk of {nt}: token {t}'s small head is off by {:e}", rel(a, b));
        }
    }
}

fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
fn silu(x: f32) -> f32 { x * sigmoid(x) }
fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(a, b)| a * b).sum() }








/// `idx_score` at NemoChonk's shape (4 heads of 128, keys on the f16 grid), which `nemo_select` runs on HIP, against f64
/// sums of the same f32 inputs, for chunks of 64, 1 and 40 queries over 2100 and 9100 keys: each score within 1e-4 of the
/// magnitude of its products. Only the scores up to each query's own position are defined.
#[test]
fn idx_score_matches_f64() {
    for (bk, gpu) in common::backends_except(&["vulkan"]) { // Vulkan scores inside `nemo_select`
        let g: &dyn Backend = &*gpu;
        let (ih, d) = (4usize, 128usize);
        let mut s = 113;
        for (nt, nk) in [(64usize, 2100usize), (1, 2100), (40, 9100)] {
            let p0 = nk - nt;
            let (q, w) = (rand(nt * ih * d, &mut s, 1.0), rand(nt * ih, &mut s, 1.0));
            let k: Vec<f32> = rand(nk * d, &mut s, 1.0).into_iter().map(r16).collect();
            let (qb, wb, kb, sb) = (common::up(g, &q), common::up(g, &w), common::up(g, &k), common::up(g, &vec![f32::NAN; nt * nk]));
            g.idx_score(qb.addr(), wb.addr(), kb.addr(), sb.addr(), nt, nk, ih, d).unwrap();
            let got: Vec<f32> = common::down(g, &sb);
            let mut worst = 0f64;
            for t in 0..nt {
                for j in 0..=p0 + t {
                    let (mut sum, mut mag) = (0f64, 0f64);
                    for h in 0..ih {
                        let pr = q[(t * ih + h) * d..][..d].iter().zip(&k[j * d..][..d]).map(|(a, b)| *a as f64 * *b as f64);
                        let (dd, ab) = pr.fold((0f64, 0f64), |(s, m), x| (s + x, m + x.abs()));
                        sum += dd.max(0.0) * w[t * ih + h] as f64;
                        mag += ab * (w[t * ih + h] as f64).abs();
                    }
                    assert!(got[t * nk + j].is_finite(), "{bk}: idx_score {nt} x {nk}: query {t} key {j} is {}", got[t * nk + j]);
                    worst = worst.max((got[t * nk + j] as f64 - sum).abs() / mag.max(1e-9));
                }
            }
            eprintln!("{bk}: {nt} x {nk}: worst score error {worst:e} of the products' magnitude");
            assert!(worst < 1e-4, "{bk}: idx_score {nt} x {nk}: worst error {worst:e}");
        }
    }
}

/// `attn_sel` with one K/V head for 16 query heads of 256 (NemoChonk's shape) over f16 rows and per-query key lists
/// of 40, 17, 1, 33, 16, 0 and 100 keys: the cooperative-matrix kernel (f16 Q and softmax weights; the wide f32
/// kernel where the device refuses it); also 24 and 32 heads (3 and 4 a warp) on the wide f32 kernel.
#[test]
fn attn_sel_one_kv_head_matches_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
    eprintln!("backend {bk}");
    let g: &dyn Backend = &*gpu;
    let (hd, nkv, ns) = (256usize, 90usize, 100usize);
    let cnt: Vec<i32> = vec![40, 17, 1, 33, 16, 0, 100];
    let nt = cnt.len();
    for nh in [16usize, 24, 32] {
        let mut s = 41 + nh as u64;
        let (q, kc, vc) = (rand(nt * nh * hd, &mut s, 1.0), rand(nkv * hd, &mut s, 3.0), rand(nkv * hd, &mut s, 1.0));
        let (kc, vc): (Vec<f32>, Vec<f32>) = (kc.iter().map(|&x| r16(x)).collect(), vc.iter().map(|&x| r16(x)).collect());
        let bits = |v: &[f32]| v.iter().map(|&x| f16::from_f32(x).to_bits()).collect::<Vec<u16>>();
        let idx: Vec<u32> = (0..nt * ns).map(|i| ((i * 37 + i / ns * 11) % nkv) as u32).collect();
        let (qb, kb, vb, ib, cb, ob) = (common::up(g, &q), common::up(g, &bits(&kc)), common::up(g, &bits(&vc)), common::up(g, &idx), common::up(g, &cnt), g.zeros::<f32>(nt * nh * hd).unwrap());
        let scale = 1.0 / (hd as f32).sqrt();
        g.attn_sel(qb.addr(), kb.addr(), vb.addr(), ib.addr(), cb.addr(), ob.addr(), nt, nh, 1, hd, ns, scale).unwrap();
        let got: Vec<f32> = common::down(g, &ob);
        let tol = if nh == 16 { 2e-3 } else { 1e-5 };
        for t in 0..nt {
            let keys = &idx[t * ns..t * ns + cnt[t] as usize];
            let mut want = vec![0f32; nh * hd];
            for h in 0..nh {
                if keys.is_empty() { break; }
                let qh = &q[(t * nh + h) * hd..][..hd];
                let p: Vec<f32> = keys.iter().map(|&j| dot(qh, &kc[j as usize * hd..][..hd]) * scale).collect();
                let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                let z: f32 = p.iter().map(|x| (x - mx).exp()).sum();
                for (x, &j) in p.iter().zip(keys) { for e in 0..hd { want[h * hd + e] += (x - mx).exp() / z * vc[j as usize * hd + e]; } }
            }
            let o = &got[t * nh * hd..(t + 1) * nh * hd];
            assert!(if keys.is_empty() { o.iter().all(|&x| x == 0.0) } else { rel(o, &want) < tol }, "attn_sel {nh} heads query {t}: rel err {:e}", rel(o, &want));
        }
    }
    }
}

/// `nemo_kv_rows` on 5 tokens against the host's rounding and layer norm (`kv_extend`): the f16 K and V rows bit for bit,
/// the indexer keys too on HIP, whose kernel does the host's f32 operations in the host's order (Vulkan: a few in
/// 100000 differ at a tie), the weights scaled; with and without the f32 copy for the host. Row 5 of every cache stays as it was.
#[test]
fn nemo_kv_rows_match_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
        let g: &dyn Backend = &*gpu;
        let (hd, id, ih, nt, eps, ws) = (256usize, 128usize, 4usize, 5usize, 1e-5f32, 1.0 / 512f32.sqrt());
        let mut s = 71;
        let (mut idx_off, mut idx_all) = (0, 0);
        for round in 0..40 {
            let copy = round % 2 == 0;
            // Values from subnormal halves to past the f16 range.
            let range = [1.0f32, 3.0, 1e-5, 9e4][round / 2 % 4];
            let (k, v, ik) = (rand(nt * hd, &mut s, range), rand(nt * hd, &mut s, 3.0), rand(nt * id, &mut s, 3.0));
            let (nw, nb, wi) = (rand(id, &mut s, 1.0), rand(id, &mut s, 0.3), rand(nt * ih, &mut s, 2.0));
            let (kb, vb, ib, nwb, nbb, wb) = (common::up(g, &k), common::up(g, &v), common::up(g, &ik), common::up(g, &nw), common::up(g, &nb), common::up(g, &wi));
            let (kc, vc, ic, wo) = (common::up(g, &vec![7u16; (nt + 1) * hd]), common::up(g, &vec![7u16; (nt + 1) * hd]), common::up(g, &vec![7f32; (nt + 1) * id]), common::up(g, &vec![7f32; (nt + 1) * ih]));
            let h: Vec<_> = [hd, hd, id].iter().map(|w| common::up(g, &vec![7f32; (nt + 1) * w])).collect();
            let hk = if copy { [h[0].addr(), h[1].addr(), h[2].addr()] } else { [0; 3] };
            g.nemo_kv_rows(kb.addr(), vb.addr(), ib.addr(), nwb.addr(), nbb.addr(), kc.addr(), vc.addr(), ic.addr(), wb.addr(), wo.addr(), hk, nt, hd, id, ih, eps, ws).unwrap();
            let want_idx: Vec<f32> = ik.chunks_exact(id).flat_map(|x| {
                let mean = x.iter().sum::<f32>() / id as f32;
                let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / id as f32;
                let inv = 1.0 / (var + eps).sqrt();
                x.iter().zip(&nw).zip(&nb).map(|((x, w), b)| r16((x - mean) * inv * w + b)).collect::<Vec<_>>()
            }).collect();
            for (src, dst, back) in [(&k, &kc, &h[0]), (&v, &vc, &h[1])] {
                let (got, want): (Vec<u16>, Vec<u16>) = (common::down(g, dst), src.iter().map(|&x| f16::from_f32(x).to_bits()).collect());
                assert!(got[..nt * hd] == want[..], "{bk}: rows are not the host's halves");
                assert!(got[nt * hd..].iter().all(|&x| x == 7), "{bk}: wrote past the rows");
                let back: Vec<f32> = common::down(g, back);
                let same = if copy { src.iter().zip(&back).all(|(&x, y)| r16(x).to_bits() == y.to_bits()) } else { back.iter().all(|&x| x == 7.0) };
                assert!(same && back[nt * hd..].iter().all(|&x| x == 7.0), "{bk}: the host's copy, asked for: {copy}");
            }
            let (got, back, w): (Vec<f32>, Vec<f32>, Vec<f32>) = (common::down(g, &ic), common::down(g, &h[2]), common::down(g, &wo));
            idx_off += got.iter().zip(&want_idx).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            idx_all += want_idx.len();
            assert!(rel(&got[..nt * id], &want_idx) < 1e-4 && got[nt * id..].iter().all(|&x| x == 7.0), "{bk}: indexer keys");
            assert!(if copy { back == got } else { back.iter().all(|&x| x == 7.0) }, "{bk}: the host's indexer keys, asked for: {copy}");
            assert!(w[..nt * ih].iter().zip(&wi).all(|(a, b)| *a == b * ws) && w[nt * ih..].iter().all(|&x| x == 7.0), "{bk}: indexer weights");
        }
        eprintln!("{bk}: {idx_off} of {idx_all} indexer key values differ from the host's");
        assert!(if bk == "hip" { idx_off == 0 } else { idx_off * 1000 < idx_all }, "{bk}: {idx_off} of {idx_all} indexer key values differ");
    }
}

/// `nemo_select` for a decode token, and one with its draft (HIP scores them with `nemo_score_dec`), picks the keys the
/// host picks, with scores of both signs and past one block's keys.
#[test]
fn few_queries_pick_as_host() {
    for (bk, gpu) in common::backends() {
        let g: &dyn Backend = &*gpu;
        let mut s = 61;
        for (nk, nt) in [(2049usize, 1usize), (2101, 1), (5000, 2), (8192, 1), (70001, 1), (70001, 2)] {
            let (q, w) = (rand(nt * 4 * 128, &mut s, 1.0), rand(nt * 4, &mut s, 0.1));
            let k: Vec<f32> = rand(nk * 128, &mut s, 1.0).into_iter().map(r16).collect();
            let (qb, wb, kb) = (common::up(g, &q), common::up(g, &w), common::up(g, &k));
            let (sb, ib) = (g.zeros::<u32>(nt * nk).unwrap(), g.zeros::<u32>(nt * 2048).unwrap());
            g.nemo_select(qb.addr(), wb.addr(), kb.addr(), sb.addr(), ib.addr(), nt, nk, 1.0).unwrap();
            let all: Vec<u32> = common::down(g, &ib);
            for t in 0..nt {
                let n = nk - nt + t + 1;
                let score = |j: usize| (0..4).map(|h| (0..128).map(|i| q[(t * 4 + h) * 128 + i] as f64 * k[j * 128 + i] as f64).sum::<f64>().max(0.0) * w[t * 4 + h] as f64).sum::<f64>();
                let mut want: Vec<(f64, u32)> = (0..n).map(|j| (score(j), j as u32)).collect();
                want.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let (edge, count) = (want[n.min(2048) - 1].0, n.min(2048));
                let got = &all[t * 2048..][..count];
                assert!(got.windows(2).all(|p| p[0] < p[1]), "{bk}: {nk} keys, query {t}: positions not ascending");
                // Only keys at the border may differ from the f64 pick.
                let set: std::collections::HashSet<u32> = want[..count].iter().map(|x| x.1).collect();
                let off: Vec<_> = got.iter().filter(|j| !set.contains(j)).collect();
                for &&j in &off { assert!((j as usize) < n && (score(j as usize) - edge).abs() < 1e-5, "{bk}: {nk} keys, query {t}: key {j} is not among the best"); }
                eprintln!("{bk}: {nk} keys, query {t}: {} of {count} picks differ at the border", off.len());
            }
        }
    }
}

/// The decode split (`attn_sel_split`): chunks of 32, 64 and 128 keys, a chunk border inside a list, chunks past a list's
/// end (one key: all chunks but the first empty, weight 0), and full lists of 2048 keys for one and two queries, against
/// the host and the unsplit kernel.
#[test]
fn attn_sel_split_matches_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
        let g: &dyn Backend = &*gpu;
        let (nh, hd) = (16usize, 256usize);
        for (nkv, ns, cnt) in [(90usize, 100usize, vec![40i32, 17, 1, 100]), (5000, 2048, vec![2048]), (5000, 2048, vec![2047, 2048]), (5000, 2048, vec![1025, 31])] {
            let nt = cnt.len();
            let mut s = 97;
            let (q, kc, vc) = (rand(nt * nh * hd, &mut s, 1.0), rand(nkv * hd, &mut s, 3.0), rand(nkv * hd, &mut s, 1.0));
            let (kc, vc): (Vec<f32>, Vec<f32>) = (kc.iter().map(|&x| r16(x)).collect(), vc.iter().map(|&x| r16(x)).collect());
            let bits = |v: &[f32]| v.iter().map(|&x| f16::from_f32(x).to_bits()).collect::<Vec<u16>>();
            let idx: Vec<u32> = (0..nt * ns).map(|i| ((i * 37 + i / ns * 11) % nkv) as u32).collect();
            let (qb, kb, vb, ib, cb) = (common::up(g, &q), common::up(g, &bits(&kc)), common::up(g, &bits(&vc)), common::up(g, &idx), common::up(g, &cnt));
            let scale = 1.0 / (hd as f32).sqrt();
            let whole = g.zeros::<f32>(nt * nh * hd).unwrap();
            g.attn_sel(qb.addr(), kb.addr(), vb.addr(), ib.addr(), cb.addr(), whole.addr(), nt, nh, 1, hd, ns, scale).unwrap();
            let whole: Vec<f32> = common::down(g, &whole);
            for chunk in [32usize, 64, 128] {
                // Both start poisoned: every partial the merge reads has to be written.
                let (ob, part) = (common::up(g, &vec![f32::NAN; nt * nh * hd]), common::up(g, &vec![f32::NAN; nt * nh * ns.div_ceil(chunk) * (hd + 2)]));
                if let Err(e) = g.attn_sel_split(qb.addr(), kb.addr(), vb.addr(), ib.addr(), cb.addr(), ob.addr(), part.addr(), nt, nh, 1, hd, ns, scale, chunk) {
                    eprintln!("SKIP: {e}");
                    continue;
                }
                let got: Vec<f32> = common::down(g, &ob);
                for t in 0..nt {
                    let keys = &idx[t * ns..t * ns + cnt[t] as usize];
                    let mut want = vec![0f32; nh * hd];
                    for h in 0..nh {
                        let qh = &q[(t * nh + h) * hd..][..hd];
                        let p: Vec<f32> = keys.iter().map(|&j| dot(qh, &kc[j as usize * hd..][..hd]) * scale).collect();
                        let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                        let z: f32 = p.iter().map(|x| (x - mx).exp()).sum();
                        for (x, &j) in p.iter().zip(keys) { for e in 0..hd { want[h * hd + e] += (x - mx).exp() / z * vc[j as usize * hd + e]; } }
                    }
                    let (o, w) = (&got[t * nh * hd..(t + 1) * nh * hd], &whole[t * nh * hd..(t + 1) * nh * hd]);
                    eprintln!("{bk}: chunk {chunk}, {} keys: {:.2e} to the host, {:.2e} to the unsplit kernel", keys.len(), rel(o, &want), rel(o, w));
                    assert!(rel(o, &want) < 2e-3 && rel(o, w) < 2e-3, "{bk}: attn_sel_split chunk {chunk} query {t}: rel err {:e} to the host, {:e} unsplit", rel(o, &want), rel(o, w));
                }
            }
        }
    }
}

/// `conv_seq` over more channels than one launch can cover in a token (65535 workgroups of 256): with 5592325
/// channels a launch takes 2 tokens, so 7 tokens go in runs of 2, 2, 2 and 1, each run reading the state the run
/// before left. Against the host conv and SiLU, and the state (the last 3 inputs) after it.
#[test]
fn conv_seq_runs_match_host() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let (ch, kw, t) = (65535 * 256 / 3 + 5, 4usize, 7usize);
    let mut s = 51;
    let (x, w, st0) = (rand(t * ch, &mut s, 1.0), rand(ch * kw, &mut s, 0.5), rand((kw - 1) * ch, &mut s, 1.0));
    let (xb, wb, sb, yb) = (common::up(g, &x), common::up(g, &w), common::up(g, &st0), g.zeros::<f32>(t * ch).unwrap());
    g.conv_seq(xb.addr(), sb.addr(), wb.addr(), yb.addr(), ch, kw, t, 0, 0).unwrap();
    let (y, st): (Vec<f32>, Vec<f32>) = (common::down(g, &yb), common::down(g, &sb));
    // Input s of channel c: the state for s < 0, else token s.
    let input = |s: isize, c: usize| if s < 0 { st0[(kw as isize - 1 + s) as usize * ch + c] } else { x[s as usize * ch + c] };
    for tok in 0..t {
        for c in (0..ch).step_by(997).chain([ch - 1]) {
            let a: f32 = (0..kw).map(|k| w[c * kw + k] * input(tok as isize - (kw as isize - 1) + k as isize, c)).sum();
            let want = silu(a);
            assert!((y[tok * ch + c] - want).abs() <= 1e-5 * want.abs().max(1.0), "token {tok} channel {c}: {} vs {want}", y[tok * ch + c]);
        }
    }
    for k in 0..kw - 1 { for c in (0..ch).step_by(991) { assert_eq!(st[k * ch + c], x[(t - (kw - 1) + k) * ch + c], "state slot {k} channel {c}"); } }
}

/// `moe_combine_seq` over more channels than one launch can cover in a token: runs of 2, 2, 2 and 1 tokens, each
/// with its own weights, rows, shared expert and gate. Against the host sum.
#[test]
fn moe_combine_seq_runs_match_host() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let (n, k, t, rows) = (65535 * 256 / 3 + 5, 2usize, 7usize, 3usize);
    let mut s = 61;
    let (x, ye, sh) = (rand(t * n, &mut s, 1.0), rand(rows * n, &mut s, 1.0), rand(t * n, &mut s, 1.0));
    let (wts, sg) = (rand(t * k, &mut s, 1.0), rand(t, &mut s, 2.0));
    let inv: Vec<i32> = (0..t * k).map(|i| ((i * 5 + 1) % rows) as i32).collect();
    let (xb, yb, wb, ib, hb, gb) = (common::up(g, &x), common::up(g, &ye), common::up(g, &wts), common::up(g, &inv), common::up(g, &sh), common::up(g, &sg));
    g.moe_combine_seq(xb.addr(), yb.addr(), wb.addr(), ib.addr(), k, hb.addr(), gb.addr(), n, t).unwrap();
    let got: Vec<f32> = common::down(g, &xb);
    for tok in 0..t {
        for d in (0..n).step_by(1009).chain([n - 1]) {
            let mut want = (0..k).map(|j| wts[tok * k + j] * ye[inv[tok * k + j] as usize * n + d]).sum::<f32>();
            want += sigmoid(sg[tok]) * sh[tok * n + d] + x[tok * n + d];
            assert!((got[tok * n + d] - want).abs() <= 1e-5 * want.abs().max(1.0), "token {tok} channel {d}: {} vs {want}", got[tok * n + d]);
        }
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

/// `nemo_draft_pick`: the first of the largest logits and its softmax probability, on widths around the block's 1024.
#[test]
fn nemo_draft_pick_matches_host() {
    for (bk, gpu) in common::backends_except(&["cuda", "vulkan"]) { // the others pick on the host
        let g: &dyn Backend = &*gpu;
        let mut s = 91;
        for (n, scale) in [(131072usize, 12.0f32), (131072, 0.5), (1000, 5.0), (1025, 5.0), (96, 3.0)] {
            let mut x = rand(n, &mut s, scale);
            // The largest twice: the first counts.
            let (i, j) = (n / 3, n / 2);
            (x[i], x[j]) = (scale + 3.0, scale + 3.0);
            let (xb, ob) = (common::up(g, &x), common::up(g, &[7u32; 4]));
            g.nemo_draft_pick(xb.addr(), n, ob.addr()).unwrap();
            let got: Vec<u32> = common::down(g, &ob);
            let p = 1.0 / x.iter().map(|&v| (v - x[i]).exp() as f64).sum::<f64>();
            eprintln!("{bk}: {n} logits: {} at {:.6}, host {i} at {p:.6}", got[0], f32::from_bits(got[1]));
            assert!(got[0] == i as u32 && (f32::from_bits(got[1]) as f64 - p).abs() <= 1e-5 * p && got[2..] == [7, 7]);
        }
    }
}

/// Check a chunk straddling the cutoff, a non-aligned prefix and single-token
/// decode, and a chunk of 20 queries, which Vulkan scores on cooperative matrices where it has them. Integer-valued
/// projections give exact rankings including ties.
#[test]
fn nemo_sparse_keys_and_attention_match_host() {
    for (name, gpu) in common::backends() {
        eprintln!("checking sparse attention on {name}");
        let g = &*gpu;
        for (n, nt) in [(2051usize, 6usize), (4099, 3), (4099, 20), (8193, 1)] {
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
            if name == "hip" { continue; }  // no nemo_attend there: `attn_sel` runs the attention
            g.nemo_attend(qdev.addr(), kdev.addr(), vdev.addr(), ids.addr(), out.addr(), n-nt, nt, nh, 1.0/16.0).unwrap();
            let got: Vec<f32> = common::down(g, &out);
            let err = rel(&got, &want);
            eprintln!("{name} n={n} nt={nt} relative error {err:e}");
            assert!(err < 1e-4);
        }
    }
}

/// `nemo_select`'s positions against a CPU selection from the score keys the GPU wrote: for query t, the 2048 greatest
/// of its n = nk - nt + t + 1 keys (ties to the earlier position) in position order, or all n when n <= 2048. Rows
/// past 64K keys (many 1024-key tiles and a partial last one), rows at 1025 keys, across 2048 (2049 keys: the smallest
/// row that selects) and across 3072, random scores of both signs, scores tied in groups, scores a few ulp apart (keys
/// that share all but the last digit), and a threshold of exactly 0 with its ties spread over the row. The output starts
/// poisoned: a row writes exactly its first min(n, 2048) entries.
#[test]
fn nemo_select_matches_reference() {
    let top = 2048usize;
    for (name, gpu) in common::backends() {
        let g = &*gpu;
        // (case, keys nk, queries nt)
        for (case, nk, nt) in [("random", 65536 + 37, 3), ("random", 2050, 4), ("random", 1027, 3), ("random", 3075, 4),
                               ("tied", 8193, 4), ("ulps", 65536 + 5, 2), ("zero threshold", 20000, 2),
                               ("random", 65536, 1), ("random", 2049, 1), ("random", 2048, 1), ("tied", 8192, 1), ("ulps", 65536 + 5, 1), ("zero threshold", 20000, 1)] {
            let mut seed = 7 + nk as u64;
            let (mut q, mut w, mut k) = (rand(nt * 512, &mut seed, 1.0), rand(nt * 4, &mut seed, 1.0), rand(nk * 128, &mut seed, 1.0));
            match case {
                "tied" => {
                    q.iter_mut().enumerate().for_each(|(i, x)| *x = if i % 128 == 0 { 1.0 } else { 0.0 });
                    k.iter_mut().enumerate().for_each(|(i, x)| *x = if i % 128 == 0 { ((i / 128) % 50) as f32 } else { 0.0 });
                }
                "ulps" => {
                    q.iter_mut().enumerate().for_each(|(i, x)| *x = if i % 512 == 0 { 1.0 } else { 0.0 });
                    w.iter_mut().for_each(|x| *x = 1.0);
                    k.iter_mut().enumerate().for_each(|(i, x)| *x = if i % 128 == 0 { 1.0 + ((i / 128 * 7919) % 3000) as f32 * f32::EPSILON } else { 0.0 });
                }
                "zero threshold" => {
                    // One key in 30 scores above 0, the rest exactly 0 (a negative dot product, through the relu).
                    q.iter_mut().for_each(|x| *x = 1.0);
                    w.iter_mut().for_each(|x| *x = x.abs());
                    k.iter_mut().enumerate().for_each(|(i, x)| *x = if (i / 128) % 30 == 4 { 1.0 } else { -1.0 });
                }
                _ => {}
            }
            let (qb, wb, kb) = (common::up(g, &q), common::up(g, &w), common::up(g, &k));
            let (scratch, ids) = (g.zeros::<u32>(nt * nk).unwrap(), common::up(g, &vec![u32::MAX; nt * top]));
            g.nemo_select(qb.addr(), wb.addr(), kb.addr(), scratch.addr(), ids.addr(), nt, nk, 0.5).unwrap();
            let (keys, got): (Vec<u32>, Vec<u32>) = (common::down(g, &scratch), common::down(g, &ids));
            for t in 0..nt {
                let n = nk - nt + t + 1;
                let u = &keys[t * nk..t * nk + n];
                let mut want: Vec<u32> = (0..n as u32).collect();
                want.sort_by_key(|&j| (std::cmp::Reverse(u[j as usize]), j));
                want.truncate(top);
                want.sort_unstable();
                let (got, rest) = got[t * top..(t + 1) * top].split_at(want.len());
                assert!(got == want, "{name}: {case} nk={nk} t={t}: first mismatch at {:?}", got.iter().zip(&want).position(|(a, b)| a != b));
                assert!(rest.iter().all(|&x| x == u32::MAX), "{name}: {case} nk={nk} t={t}: wrote past its {} positions", want.len());
            }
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

/// `relu_sqr` keeps large inputs finite (tanh of a large argument) and matches the host's clamp, also past the
/// 65535 workgroups one launch can have (the call splits).
#[test]
fn relu_sqr_matches_host() {
    let vals = [-1e30f32, -5e3, -16.0, -0.5, 0.0, 0.25, 3.0, 16.0, 200.0, 5e3, 1e30, f32::MAX];
    let n = 65535 * 256 + 4099;
    let x: Vec<f32> = (0..n).map(|i| vals[i % vals.len()]).collect();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let g: &dyn Backend = &*gpu;
        let b = common::up(g, &x);
        g.relu_sqr(b.addr(), n, 16.0).unwrap();
        let got: Vec<f32> = common::down(g, &b);
        for (i, (x, y)) in x.iter().zip(&got).enumerate() {
            let want = (16.0 * (x / 16.0).tanh()).max(0.0).powi(2);
            assert!(y.is_finite() && (y - want).abs() <= 1e-4 * want.max(1.0),
                "{bk}: relu_sqr({x}) at {i} = {y}, want {want}");
        }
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

/// What the decode reads ahead of a layer's mixer: a copy into `alloc_host_mapped` memory is there once its `kick_signal`
/// is up, with more work queued behind it. Backends that cannot signal have no such memory to test.
#[test]
fn host_mapped_copy_is_there_once_its_signal_is_up() {
    for (bk, gpu) in common::backends() {
        let g: &dyn Backend = &*gpu;
        let (Some(wait), Some((host, p))) = (g.signal_waiter(), g.alloc_host_mapped(4 * 4096).unwrap()) else { eprintln!("SKIP {bk}: no host signal"); continue };
        let mut s = 5;
        for round in 0..8 {
            let v = rand(4096, &mut s, 2.0);
            let b = common::up(g, &v);
            // The second half of the memory gets the next copy while the first is read.
            g.dtod(&b, 0, &host, 0, 4 * 2048).unwrap();
            let first = g.kick_signal().unwrap().unwrap();
            g.dtod(&b, 4 * 2048, &host, 4 * 2048, 4 * 2048).unwrap();
            let second = g.kick_signal().unwrap().unwrap();
            for (signal, at) in [(first, 0), (second, 2048)] {
                wait(signal).unwrap();
                // SAFETY: inside the mapping `host` owns, and nothing queued writes this half any more.
                let got = unsafe { std::slice::from_raw_parts(p.cast::<f32>().add(at), 2048) };
                assert_eq!(got, &v[at..at + 2048], "{bk}, round {round}, half at {at}");
            }
        }
    }
}

/// Times on the card, not a check: 2048 queries of a prompt chunk over their 2048 keys each, of 8192, and one layer's key
/// choice for them. `STRATA_NEMO_ATTN_F32=1` takes HIP's f32 kernel.
#[test]
#[ignore = "timing only"]
fn prompt_attention_times() {
    let (nt, nk, nh, hd, ih, id, top) = (2048usize, 8192usize, 16usize, 256usize, 4usize, 128usize, 2048usize);
    for (bk, gpu) in common::backends_except(&["cuda"]) {
        let g: &dyn Backend = &*gpu;
        let time = |f: &dyn Fn()| { let mut best = f64::MAX; for _ in 0..6 { g.sync().unwrap(); let t = std::time::Instant::now(); f(); g.sync().unwrap(); best = best.min(t.elapsed().as_secs_f64() * 1e3); } best };
        let mut s = 5;
        let bits = |v: Vec<f32>| v.into_iter().map(|x| f16::from_f32(x).to_bits()).collect::<Vec<u16>>();
        let (iq, w, ik) = (common::up(g, &rand(nt * ih * id, &mut s, 1.0)), common::up(g, &rand(nt * ih, &mut s, 1.0)), common::up(g, &rand(nk * id, &mut s, 1.0)));
        let (q, k, v) = (common::up(g, &rand(nt * nh * hd, &mut s, 1.0)), common::up(g, &bits(rand(nk * hd, &mut s, 1.0))), common::up(g, &bits(rand(nk * hd, &mut s, 1.0))));
        let (sc, ids, cnt) = (g.zeros::<f32>(nt * nk).unwrap(), g.zeros::<u32>(nt * top).unwrap(), common::up(g, &vec![top as i32; nt]));
        let out = g.zeros::<f32>(nt * nh * hd).unwrap();
        let sel = time(&|| g.nemo_select(iq.addr(), w.addr(), ik.addr(), sc.addr(), ids.addr(), nt, nk, 1.0).unwrap());
        let att = time(&|| g.attn_sel(q.addr(), k.addr(), v.addr(), ids.addr(), cnt.addr(), out.addr(), nt, nh, 1, hd, top, 1.0 / (hd as f32).sqrt()).unwrap());
        eprintln!("{bk}: {nt} queries over {top} of {nk} keys: select {sel:.2} ms, attention {att:.2} ms");
    }
}

/// Times on the card, not a check: NemoChonk's decode attention past 2048 keys, one query and two (a token and its
/// draft), over 4096 to 65536 keys. Each line is the mean of 200 launches queued back to back, so it has no submit or
/// readback in it. `cargo test --release --test nemochonk_dev -- --ignored --nocapture decode_attention_times`.
#[test]
#[ignore = "timing only"]
fn decode_attention_times() {
    let (nh, hd, ih, id, top) = (16usize, 256usize, 4usize, 128usize, 2048usize);
    for (bk, gpu) in common::backends_except(&["cuda"]) {
        let g: &dyn Backend = &*gpu;
        // None when the backend lacks the kernel for the shape.
        let time = |f: &dyn Fn() -> anyhow::Result<()>| -> Option<f64> {
            for _ in 0..50 { f().ok()?; }
            g.sync().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..200 { f().unwrap(); }
            g.sync().unwrap();
            Some(t.elapsed().as_secs_f64() * 1e6 / 200.0)
        };
        for nt in [1usize, 2] {
            for nk in [4096usize, 8192, 32768, 65536] {
                let mut s = 5;
                let bits = |v: Vec<f32>| v.into_iter().map(|x| f16::from_f32(x).to_bits()).collect::<Vec<u16>>();
                let (iq, w, ik) = (rand(nt * ih * id, &mut s, 1.0), rand(nt * ih, &mut s, 1.0), rand(nk * id, &mut s, 1.0));
                let (iq, w, ik) = (common::up(g, &iq), common::up(g, &w), common::up(g, &ik));
                let (q, k, v) = (rand(nt * nh * hd, &mut s, 1.0), bits(rand(nk * hd, &mut s, 1.0)), bits(rand(nk * hd, &mut s, 1.0)));
                let (q, k, v) = (common::up(g, &q), common::up(g, &k), common::up(g, &v));
                let (sc, ids, cnt) = (g.zeros::<f32>(nt * nk).unwrap(), g.zeros::<u32>(nt * top).unwrap(), common::up(g, &vec![top as i32; nt]));
                let (out, part) = (g.zeros::<f32>(nt * nh * hd).unwrap(), g.zeros::<f32>(nt * nh * top.div_ceil(32) * (hd + 2)).unwrap());
                let scale = 1.0 / (hd as f32).sqrt();
                let select = || g.nemo_select(iq.addr(), w.addr(), ik.addr(), sc.addr(), ids.addr(), nt, nk, 1.0);
                let split = |chunk: usize| g.attn_sel_split(q.addr(), k.addr(), v.addr(), ids.addr(), cnt.addr(), out.addr(), part.addr(), nt, nh, 1, hd, top, scale, chunk);
                let show = |name: &str, t: Option<f64>| eprintln!("{bk} nt {nt} nk {nk:>5} {name:<18} {}", t.map_or("-".into(), |t| format!("{t:7.1} us")));
                show("idx_score", time(&|| g.idx_score(iq.addr(), w.addr(), ik.addr(), sc.addr(), nt, nk, ih, id)));
                show("nemo_select", time(&select));
                show("attn_sel", time(&|| g.attn_sel(q.addr(), k.addr(), v.addr(), ids.addr(), cnt.addr(), out.addr(), nt, nh, 1, hd, top, scale)));
                for chunk in [64usize, 128, 256] { show(&format!("attn_sel_split {chunk}"), time(&|| split(chunk))); }
                let (nw, wo) = (common::up(g, &vec![1f32; id]), g.zeros::<f32>(nt * ih).unwrap());
                // The tokens' own rows are the last of the caches; what they come from are rows there too.
                let (at, own) = (nk - nt, g.zeros::<f32>(nt * hd).unwrap());
                let rows = || g.nemo_kv_rows(own.addr(), own.addr(), own.addr(), nw.addr(), nw.addr(), k.addr() + (2 * at * hd) as u64, v.addr() + (2 * at * hd) as u64,
                    ik.addr() + (4 * at * id) as u64, w.addr(), wo.addr(), [0; 3], nt, hd, id, ih, 1e-5, 1.0);
                show("nemo_kv_rows", time(&rows));
                show("rows, score, attn", time(&|| { rows()?; g.idx_score(iq.addr(), w.addr(), ik.addr(), sc.addr(), nt, nk, ih, id)?; g.attn_sel(q.addr(), k.addr(), v.addr(), ids.addr(), cnt.addr(), out.addr(), nt, nh, 1, hd, top, scale) }));
                show("rows, select, split", time(&|| { rows()?; select()?; split(128) }));
            }
        }
    }
}
