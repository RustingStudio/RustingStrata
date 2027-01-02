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
    for (bk, gpu) in common::backends() {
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
    for (bk, gpu) in common::backends() {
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
    for (bk, gpu) in common::backends() {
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
    for (bk, gpu) in common::backends() {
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
        // The card's prompt path has its own entry for the scan (`nemo_gdp_ring`), on all three backends.
        check_gdp(&*gpu, true);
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
        let (keeps, mid, mut first) = (ring && nt > 1 && g.name() == "vulkan", g.zeros::<f32>(h * dv * dk).unwrap(), vec![]);
        if nt == 1 && !ring {
            g.conv_silu(qb.addr(), cb.addr(), wb.addr(), mb.addr(), ch, 4, 0, 1e-6).unwrap();
            g.nemo_gdp(mb.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), nb.addr(), sb.addr(), ob.addr(), h, dk, dv, r, 1.0 / (dk as f32).sqrt(), eps, None).unwrap();
        } else {
            g.nemo_conv_chunk(qb.addr(), cb.addr(), wb.addr(), mb.addr(), ch, nt, h * (1 + r)).unwrap();
            g.nemo_conv_state(qb.addr(), cb.addr(), ch, nt).unwrap();
            let scale = 1.0 / (dk as f32).sqrt();
            if ring {
                // `mid`: the state after the first token, which only Vulkan keeps.
                g.nemo_gdp_ring(mb.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), nb.addr(), sb.addr(), ob.addr(), rb.addr(), if keeps { mid.addr() } else { 0 }, h, dk, dv, r, nt, ch, scale, eps, None).unwrap();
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
        } if t == 0 { first = hs.clone(); } }
        let (got, gs, gc): (Vec<f32>, Vec<f32>, Vec<f32>) = (common::down(g, &ob), common::down(g, &sb), common::down(g, &cb));
        assert!(rel(&got, &want) < 1e-4, "chunk of {nt}: output rel err {:e}", rel(&got, &want));
        assert!(rel(&gs, &hs) < 1e-4, "chunk of {nt}: state rel err {:e}", rel(&gs, &hs));
        if keeps { let got: Vec<f32> = common::down(g, &mid); assert!(rel(&got, &first) < 1e-4, "chunk of {nt}: state after the first token rel err {:e}", rel(&got, &first)); }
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

/// Indexer keys as `nemo_select` reads them (`Backend::idx_key_bytes`).
fn up_keys(g: &dyn Backend, k: &[f32]) -> rusting_strata::backend::Buf {
    if g.idx_key_bytes() == 2 { common::up(g, &k.iter().map(|&x| f16::from_f32(x).to_bits()).collect::<Vec<u16>>()) } else { common::up(g, k) }
}

/// `nemo_select` for one query with weights scaled already (a decode token: Vulkan scores it with `idx_score_dec`, HIP with `nemo_score_dec`) picks
/// the keys the host picks, with scores of both signs and past one workgroup's keys.
#[test]
fn one_query_picks_match_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) {
        let g: &dyn Backend = &*gpu;
        let mut s = 61;
        for nk in [2049usize, 2101, 5000, 70001] {
            let (q, w) = (rand(4 * 128, &mut s, 1.0), rand(4, &mut s, 0.1));
            assert!(w.iter().any(|&x| x < 0.0) && w.iter().any(|&x| x > 0.0), "weights of one sign");
            let k: Vec<f32> = rand(nk * 128, &mut s, 1.0).into_iter().map(r16).collect();
            let (qb, wb, kb) = (common::up(g, &q), common::up(g, &w), up_keys(g, &k));
            let (sb, ib) = (g.zeros::<u32>(nk).unwrap(), g.zeros::<u32>(2048).unwrap());
            g.nemo_select(qb.addr(), wb.addr(), kb.addr(), sb.addr(), ib.addr(), 1, nk, 1.0).unwrap();
            let got: Vec<u32> = common::down(g, &ib);
            let score = |j: usize| (0..4).map(|h| (0..128).map(|i| q[h * 128 + i] as f64 * k[j * 128 + i] as f64).sum::<f64>().max(0.0) * w[h] as f64).sum::<f64>();
            let mut want: Vec<(f64, u32)> = (0..nk).map(|j| (score(j), j as u32)).collect();
            want.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let edge = want[2047].0;
            assert!(got.windows(2).all(|p| p[0] < p[1]), "{bk}, {nk} keys: positions not ascending");
            // Only keys at the border may differ from the f64 pick.
            let set: std::collections::HashSet<u32> = want[..2048].iter().map(|x| x.1).collect();
            for &j in got.iter().filter(|j| !set.contains(j)) { assert!((score(j as usize) - edge).abs() < 1e-5, "{bk}, {nk} keys: key {j} is not among the best"); }
        }
    }
}

/// The pick of one query is the 2048 greatest of its score keys in order, ties to the earlier position, to the bit: on the host from the
/// keys `nemo_select` leaves in its scratch. Random scores, few distinct ones, all equal, and lengths around those where the kernel changes.
#[test]
fn one_query_picks_are_exact() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let mut s = 67;
    for nk in [2048usize, 2049, 8192, 8293, 16384, 16385, 18432, 18433, 32768, 40000, 65536, 65537, 131072, 131073] {
        for kind in ["random", "few rows", "equal", "ascending", "one far ahead"] {
            let (q, mut w) = (rand(4 * 128, &mut s, 1.0), rand(4, &mut s, 0.1).iter().map(|x| x.abs()).collect::<Vec<f32>>());
            let mut k: Vec<f32> = rand(nk * 128, &mut s, 1.0).into_iter().map(r16).collect();
            match kind {
                "few rows" => for j in 7..nk { let (a, b) = k.split_at_mut(j * 128); b[..128].copy_from_slice(&a[j % 7 * 128..][..128]); },
                "equal" => w.fill(0.0),
                "ascending" => for j in 0..nk { for i in 0..128 { k[j * 128 + i] = q[i] * (j as f32 / nk as f32); } },
                "one far ahead" => for i in 0..128 { k[(nk / 3) * 128 + i] = q[i] * 1e4; },
                _ => {}
            }
            let (qb, wb, kb) = (common::up(g, &q), common::up(g, &w), up_keys(g, &k));
            let (sb, ib) = (g.zeros::<u32>(nk).unwrap(), g.zeros::<u32>(2048).unwrap());
            g.nemo_select(qb.addr(), wb.addr(), kb.addr(), sb.addr(), ib.addr(), 1, nk, 1.0).unwrap();
            let (got, keys): (Vec<u32>, Vec<u32>) = (common::down(g, &ib), common::down(g, &sb));
            let mut want: Vec<u32> = (0..nk as u32).collect();
            if nk > 2048 { want.sort_by_key(|&j| (std::cmp::Reverse(keys[j as usize]), j)); want.truncate(2048); want.sort_unstable(); }
            assert!(got == want, "{nk} keys, {kind}: first difference at {:?}", got.iter().zip(&want).position(|(a, b)| a != b));
        }
    }
}

/// `nemo_kv_rows`: K and V rows as the host's f16 values, the indexer keys as the host's layer norm rounded to f16 but for a few at a tie.
#[test]
fn nemo_kv_rows_match_host_over_many_rows() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let (hd, id, ih, nt, eps) = (256usize, 128usize, 4usize, 300usize, 1e-6f32);
    let mut s = 71;
    let (k, v, ik, nw, nb, wi) = (rand(nt * hd, &mut s, 3.0), rand(nt * hd, &mut s, 3.0), rand(nt * id, &mut s, 3.0), rand(id, &mut s, 1.0), rand(id, &mut s, 0.3), rand(nt * ih, &mut s, 1.0));
    let b: Vec<_> = [&k, &v, &ik, &nw, &nb, &wi].iter().map(|x| common::up(g, x)).collect();
    let (kc, vc) = (g.zeros::<u16>(nt * hd).unwrap(), g.zeros::<u16>(nt * hd).unwrap());
    let ic = g.zeros::<u16>(nt * id).unwrap();
    let f: Vec<_> = [nt * id, nt * ih, nt * hd, nt * hd].iter().map(|&n| g.zeros::<f32>(n).unwrap()).collect();
    g.nemo_kv_rows(b[0].addr(), b[1].addr(), b[2].addr(), b[3].addr(), b[4].addr(), kc.addr(), vc.addr(), ic.addr(), b[5].addr(), f[1].addr(), [f[2].addr(), f[3].addr(), f[0].addr()], nt, hd, id, ih, eps, 0.5).unwrap();
    let bits = |x: &[f32]| x.iter().map(|&x| f16::from_f32(x).to_bits()).collect::<Vec<u16>>();
    assert!(common::down::<u16>(g, &kc) == bits(&k) && common::down::<u16>(g, &vc) == bits(&v), "K or V rows are not the host's f16 values");
    let want: Vec<f32> = ik.chunks(id).flat_map(|x| {
        let mean = x.iter().sum::<f32>() / id as f32;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / id as f32;
        let inv = 1.0 / (var + eps).sqrt();
        x.iter().zip(&nw).zip(&nb).map(|((x, w), b)| r16((x - mean) * inv * w + b)).collect::<Vec<_>>()
    }).collect();
    let got: Vec<f32> = common::down(g, &f[0]);
    let off = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert!(off <= want.len() / 1000 && rel(&got, &want) < 1e-4, "{off} of {} indexer key values differ from the host's", want.len());
    assert!(common::down::<f32>(g, &f[1]) == wi.iter().map(|x| x * 0.5).collect::<Vec<_>>(), "indexer weights");
    assert!(common::down::<f32>(g, &f[2]) == k.iter().map(|&x| r16(x)).collect::<Vec<_>>() && common::down::<u16>(g, &ic) == bits(&got), "the host's copy");
}

/// `attn_sel` with one K/V head for 16 query heads of 256 (NemoChonk's shape) over f16 rows and per-query key lists
/// of 40, 17, 1, 33, 16, 0 and 100 keys: the cooperative-matrix kernel (f16 Q and softmax weights; the wide f32
/// kernel where the device refuses it); also 24 and 32 heads (3 and 4 a warp) on the wide f32 kernel.
#[test]
fn attn_sel_one_kv_head_matches_host() {
    for (bk, gpu) in common::backends() {
    eprintln!("backend {bk}");
    let g: &dyn Backend = &*gpu;
    let (hd, nkv, ns) = (256usize, 90usize, 100usize);
    let cnt: Vec<i32> = vec![40, 17, 1, 33, 16, 0, 100];
    let nt = cnt.len();
    for nh in [16usize, 24, 32] {
        if bk == "cuda" && !g.nemo_indexed_decode(nh, hd) { continue; }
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
    // The decode split (`attn_sel_split`): chunks of 32 and 64 keys, a chunk border inside a list, chunks past a
    // list's end (one key: all chunks but the first empty, weight 0), against the host and the unsplit kernel.
    if bk == "cuda" && !g.nemo_indexed_decode(16, hd) { continue; }
    let (nh, cnt) = (16usize, vec![40i32, 17, 1, 100]);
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
    for chunk in [32usize, 64] {
        let (ob, part) = (g.zeros::<f32>(nt * nh * hd).unwrap(), g.zeros::<f32>(nt * nh * ns.div_ceil(chunk) * (hd + 2)).unwrap());
        if g.attn_sel_split(qb.addr(), kb.addr(), vb.addr(), ib.addr(), cb.addr(), ob.addr(), part.addr(), nt, nh, 1, hd, ns, scale, chunk).is_err() {
            eprintln!("SKIP {bk}: attn_sel_split does not run here");
            break;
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
            assert!(rel(o, &want) < 2e-3 && rel(o, w) < 2e-3, "attn_sel_split chunk {chunk} query {t}: rel err {:e} to the host, {:e} unsplit", rel(o, &want), rel(o, w));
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
            let (kc, vc, ic, wo) = (common::up(g, &vec![7u16; (nt + 1) * hd]), common::up(g, &vec![7u16; (nt + 1) * hd]), up_keys(g, &vec![7f32; (nt + 1) * id]), common::up(g, &vec![7f32; (nt + 1) * ih]));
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
            // The cache's indexer keys are halves where the backend keeps them so; the host's copy is always f32.
            let got: Vec<f32> = if g.idx_key_bytes() == 2 { common::down::<u16>(g, &ic).into_iter().map(|x| f16::from_bits(x).to_f32()).collect() } else { common::down(g, &ic) };
            let (back, w): (Vec<f32>, Vec<f32>) = (common::down(g, &h[2]), common::down(g, &wo));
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

/// The expert choice of one row (`nemo_moe_route_wide`, 8 waves) against `nemo_moe_route`, which two equal rows take: ids, weights, slots, the
/// card's weights, miss counts and mailbox bit for bit, over random scores, forced ties, sorted and saturated ones, NaN (in the score, the bias or
/// both), infinities, no bias, few experts and other k.
#[test]
fn the_wide_expert_choice_matches_the_narrow_one() {
    {
        let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
        let (bk, g): (&str, &dyn Backend) = ("vulkan", &vk);
        let (nl, h_off, words) = (768usize, 160usize, 2048usize);
        let (mbox, mp) = g.host_mailbox(words).unwrap();
        let lat = common::up(g, &rand(2 * nl, &mut 5, 0.5));
        // The second row's logits: those of the case before.
        let mut before = vec![0.5f32; 512];
        let mut s = 99u64;
        let mut u = move || rand(1, &mut s, 0.5)[0] + 0.5;
        const NAN: [u32; 5] = [0x7fc00000, 0xffc00000, 0x7f800001, 0x7fffffff, 0xff812345];
        let kinds = ["random", "few ties", "many ties", "all equal", "ascending", "descending", "nan", "both nan", "infinite", "saturated", "no bias", "few experts", "other k"];
        let mut requests = 0;
        for i in 0..50 * kinds.len() {
            let (kind, c) = (kinds[i % kinds.len()], i / kinds.len());
            let mut lo: Vec<f32> = (0..512).map(|_| 12.0 * u() - 8.0).collect();
            let mut bi: Vec<f32> = (0..512).map(|_| 0.2 * u() - 0.1).collect();
            match kind {
                "few ties" => for j in 0..512 { bi[j] = 0.0; if j % (4 + c) == 0 { lo[j] = 3.5; } },
                "many ties" => for j in 0..512 { bi[j] = 0.0; lo[j] = (lo[j] / (1.0 + (c % 4) as f32)).round() * 2.0; },
                "all equal" => { lo = vec![lo[0]; 512]; bi = vec![bi[0]; 512]; }
                "ascending" => { lo.sort_by(f32::total_cmp); bi.fill(0.0); }
                "descending" => { lo.sort_by(|a, b| b.total_cmp(a)); bi.fill(0.0); }
                "nan" => for _ in 0..1 + c % 14 { let (j, w) = ((u() * 511.0) as usize, f32::from_bits(NAN[(u() * 4.99) as usize])); if u() < 0.5 { lo[j] = w } else { bi[j] = w } },
                "both nan" => for _ in 0..1 + c % 20 { let j = (u() * 511.0) as usize; lo[j] = f32::from_bits(NAN[(u() * 4.99) as usize]); bi[j] = f32::from_bits(NAN[(u() * 4.99) as usize]); },
                "infinite" => for _ in 0..1 + c % 20 { let (j, w) = ((u() * 511.0) as usize, if u() < 0.5 { f32::INFINITY } else { f32::NEG_INFINITY }); if u() < 0.7 { lo[j] = w } else { bi[j] = w } },
                "saturated" => for j in 0..512 { lo[j] *= 40.0; if c % 2 == 0 { bi[j] = 0.0; } },
                _ => {}
            }
            let n = if kind == "few experts" { 16 + 9 * c } else { 512 };
            let k = if kind == "other k" { 1 + c % 16 } else { 10 };
            let on_card = [0.76f32, 1.1, -0.1, 0.5][c % 4];
            let res: Vec<i32> = (0..512).map(|_| if u() < on_card { 1 + (u() * 9.0) as i32 } else { -((u() * 1.99) as i32) }).collect();
            let (lb, bb, rb) = (common::up(g, &[&lo[..n], &before[..n]].concat()), common::up(g, &bi), common::up(g, &res));
            before = lo.clone();
            let run = |rows: usize, wide: bool| {
                vk.hold_wide_route(!wide);
                let out: Vec<_> = (0..4).map(|_| common::up(g, &vec![0x5a5a5a5au32; 40])).collect();
                let miss = common::up(g, &vec![0u32; 512]);
                g.sync().unwrap();
                for j in 0..words { unsafe { mp.add(j).write_volatile(0xc3c30000 + j as u32) }; }
                g.nemo_moe_route(lb.addr(), if kind == "no bias" { 0 } else { bb.addr() }, rb.addr(), out[0].addr(), out[1].addr(), out[2].addr(), out[3].addr(), lat.addr(),
                    mbox.addr(), miss.addr(), k, n, nl, h_off, 7 + i as u32, rows, 3.1639).unwrap();
                g.sync().unwrap();
                vk.hold_wide_route(false);
                let mb: Vec<u32> = (0..words).map(|j| unsafe { mp.add(j).read_volatile() }).collect();
                (out.iter().map(|o| common::down::<u32>(g, o)).collect::<Vec<_>>(), common::down::<u32>(g, &miss), mb)
            };
            // Bit for bit, what lies past the picks and in the rest of the mailbox included. A row without a miss of its own leaves its
            // latent in the mailbox or not; nothing reads it.
            let compare = |rows: usize| {
                let (mut old, new) = (run(rows, false), run(rows, true));
                for t in 0..rows { if (0..k).all(|j| old.0[2][t * k + j] as i32 > 0) { let r = h_off + t * nl..h_off + (t + 1) * nl; old.2[r.clone()].copy_from_slice(&new.2[r]); } }
                assert!(old.0 == new.0, "{bk}, {kind}, case {c}, {n} experts, k {k}, {rows} rows:\n{:?}\n{:?}", old.0, new.0);
                assert!(old.1 == new.1 && old.2 == new.2, "{bk}, {kind}, case {c}, {rows} rows: miss counters or mailbox");
                new
            };
            let one = compare(1);
            // Two rows of 16 picks at most.
            if 2 * k <= 32 { let two = compare(2); assert!(one.0.iter().zip(&two.0).all(|(a, b)| a[..k] == b[..k]), "{kind} {c}: the first of two rows"); }
            requests += (one.2[0] == 7 + i as u32) as usize;
        }
        // Three of four residency tables leave picks to the CPU.
        assert!(requests > 25 * kinds.len(), "{bk}: {requests} requests");
        eprintln!("{bk}: {} choices equal, {requests} with a request to the CPU", 50 * kinds.len());
    }
}

/// Values of `a` and `b` whose bits differ.
fn differ(a: &[f32], b: &[f32]) -> usize { a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count() }

/// A recurrent layer's weights, three copies of its states and room for the kernels' values.
struct Gdp { h: usize, w: rusting_strata::backend::Buf, a: rusting_strata::backend::Buf, dtb: rusting_strata::backend::Buf, norm: rusting_strata::backend::Buf, conv: [rusting_strata::backend::Buf; 3], state: [rusting_strata::backend::Buf; 3], out: rusting_strata::backend::Buf, mixed: rusting_strata::backend::Buf, rec: rusting_strata::backend::Buf }
impl Gdp {
    const CH: usize = 704;
    fn new(g: &dyn Backend, h: usize, s: &mut u64) -> Gdp {
        let ch = h * Self::CH;
        let (conv, state) = (rand(3 * ch, s, 1.5), rand(h * 64 * 128, s, 0.6));
        Gdp { h, w: common::up(g, &rand(4 * ch, s, 0.7)), a: common::up(g, &rand(h, s, 1.0).iter().map(|x| -x.abs() - 0.1).collect::<Vec<_>>()), dtb: common::up(g, &rand(h, s, 0.5)), norm: common::up(g, &rand(64 * h, s, 1.0)),
            conv: [0; 3].map(|_| common::up(g, &conv)), state: [0; 3].map(|_| common::up(g, &state)), out: g.zeros::<f32>(h * 64).unwrap(), mixed: g.zeros::<f32>(ch).unwrap(), rec: g.zeros::<f32>(16 * h).unwrap() }
    }
    /// One token through the kernels `nemo_gdp_token` stands for: the projections `x` (q k v, alpha, beta, gate).
    fn run(&self, g: &dyn Backend, x: &[rusting_strata::backend::Buf; 4], dmin: Option<f32>) {
        let (h, ch, scale, eps) = (self.h, self.h * Self::CH, 1.0 / 128f32.sqrt(), 1e-5);
        let [q, al, be, gt] = x.each_ref().map(|b| b.addr());
        let (c, s, o) = (self.conv[0].addr(), self.state[0].addr(), self.out.addr());
        g.nemo_conv_chunk(q, c, self.w.addr(), self.mixed.addr(), ch, 1, 4 * h).unwrap();
        g.nemo_conv_state(q, c, ch, 1).unwrap();
        g.nemo_gdp_ring(self.mixed.addr(), al, be, gt, self.dtb.addr(), self.a.addr(), self.norm.addr(), s, o, self.rec.addr(), 0, h, 128, 64, 3, 1, ch, scale, eps, dmin).unwrap();
    }
}
fn inputs(g: &dyn Backend, h: usize, s: &mut u64, m: f32) -> [rusting_strata::backend::Buf; 4] { [(Gdp::CH, 2.0), (1, 1.0), (3, 2.0), (64, 2.0)].map(|(n, a)| common::up(g, &rand(n * h, s, a * m))) }

/// The recurrent layer of a decode token and its drafts in one launch (`nemo_gdp_token`): one to four tokens at once against one after another,
/// every bit of the reads, of both states and of those after each token but the last; and against the kernels it stands for, bit for bit where
/// the backend says so, else closely.
#[test]
fn gdp_token_matches_its_steps() {
    for (name, gpu) in common::backends() {
        let g = &*gpu;
        if !g.nemo_gdp_token_ok(128, 64, 3) { eprintln!("SKIP: {name}: no nemo_gdp_token"); continue; }
        let (exact, mut s, mut off, mut other, mut all) = (g.nemo_gdp_token_exact(), 77u64, 0f64, 0, 0);
        for (h, dmin) in [(1usize, None), (24, None), (24, Some(-0.3f32))] {
            let l = Gdp::new(g, h, &mut s);
            let (ch, down) = (h * Gdp::CH, |b: &rusting_strata::backend::Buf| common::down::<f32>(g, b));
            let (rd, sc, ss) = (g.zeros::<f32>(4 * h * 64).unwrap(), g.zeros::<f32>(3 * 3 * ch).unwrap(), g.zeros::<f32>(3 * h * 64 * 128).unwrap());
            let run = |x: [u64; 4], i: usize, nt: usize, from: (u64, u64)| g.nemo_gdp_token(x[0], l.conv[i].addr(), l.w.addr(), x[1], x[2], x[3], l.dtb.addr(), l.a.addr(), l.norm.addr(), l.state[i].addr(), rd.addr(), (sc.addr(), ss.addr()), from, h, nt, 1.0 / 128f32.sqrt(), 1e-5, dmin).unwrap();
            let own = |i: usize| (l.conv[i].addr(), l.state[i].addr());
            let mut tok = 0;
            for step in 0..32 {
                let nt = 1 + step % 4;
                let (mut rows, mut want): ([Vec<f32>; 4], [Vec<f32>; 3]) = Default::default();
                for t in 0..nt {
                    // Now and then inputs near zero, exactly zero and large.
                    let m = match tok % 12 { 5 => 1e-4, 8 => 0.0, 11 => 30.0, _ => 1.0 };
                    let x = inputs(g, h, &mut s, m);
                    for (r, x) in rows.iter_mut().zip(&x) { r.extend(down(x)); }
                    l.run(g, &x, dmin);
                    run(x.each_ref().map(|b| b.addr()), 1, 1, own(1));
                    let (one, old) = (down(&rd)[..h * 64].to_vec(), down(&l.out));
                    assert!(old.iter().all(|v| v.is_finite()));
                    let n = differ(&one, &old) + differ(&down(&l.state[0]), &down(&l.state[1])) + differ(&down(&l.conv[0]), &down(&l.conv[1]));
                    assert!(!exact || n == 0, "{name}: {h} heads, token {tok}: {n} values are not those of the single kernels");
                    if m != 0.0 { off = off.max(rel(&one, &old)); }
                    off = off.max(rel(&down(&l.state[1]), &down(&l.state[0])));
                    (other, all) = (other + differ(&one, &old), all + one.len());
                    want[0].extend(&one);
                    if t + 1 < nt { want[1].extend(down(&l.conv[1])); want[2].extend(down(&l.state[1])); }
                    tok += 1;
                }
                let x = rows.each_ref().map(|r| common::up(g, r));
                // Every other time from a copy of the states among those it writes, as after a draft that failed.
                let at = step / 4 % 3;
                let from = if step / 2 % 2 == 0 { own(2) } else {
                    g.dtod(&l.conv[2], 0, &sc, 4 * at * 3 * ch, 4 * 3 * ch).unwrap();
                    g.dtod(&l.state[2], 0, &ss, 4 * at * h * 64 * 128, 4 * h * 64 * 128).unwrap();
                    for (b, n) in [(&l.conv[2], 3 * ch), (&l.state[2], h * 64 * 128)] { g.put(&vec![f32::NAN; n], b, 0).unwrap(); }
                    (sc.addr() + 4 * (at * 3 * ch) as u64, ss.addr() + 4 * (at * h * 64 * 128) as u64)
                };
                run(x.each_ref().map(|b| b.addr()), 2, nt, from);
                let mut n: Vec<(&str, usize)> = [("reads", &rd), ("conv states between", &sc), ("states between", &ss)].iter().zip(&want).map(|((what, b), w)| (*what, differ(&down(b)[..w.len()], w))).collect();
                n.extend([("state", &l.state), ("conv state", &l.conv)].map(|(what, b)| { let a = down(&b[1]); assert!(a.iter().any(|v| *v != 0.0)); (what, differ(&a, &down(&b[2]))) }));
                assert!(n.iter().all(|n| n.1 == 0), "{name}: {h} heads, step {step}: values of {nt} tokens at once that differ from one after another: {n:?}");
            }
        }
        eprintln!("{name}: {other} of {all} read values differ from the single kernels', at most {off:.1e} relative error of a read or a state");
        assert!(off < 1e-5, "{name}: {off:e}");
    }
}

/// A token and its drafts pick their keys as each would alone: the rows of one `nemo_select` against one call a row.
#[test]
fn few_queries_pick_as_one() {
    for (name, gpu) in common::backends().into_iter().filter(|b| b.0 == "vulkan") {
        let g = &*gpu;
        let mut s = 5u64;
        // One step, both kinds side by side (16385, 16386), two steps, and past what they reach.
        for nk in [2047usize, 2050, 5000, 8300, 16385, 16386, 20000, 65538, 131073] {
            let k = up_keys(g, &rand(nk * 128, &mut s, 1.0));
            for nt in 2..=4 {
                let (q, w) = (common::up(g, &rand(nt * 512, &mut s, 1.0)), common::up(g, &rand(nt * 4, &mut s, 0.1)));
                let (sc, ids, one) = (g.zeros::<f32>(nt * nk).unwrap(), g.zeros::<u32>(nt * 2048).unwrap(), g.zeros::<u32>(2048).unwrap());
                g.nemo_select(q.addr(), w.addr(), k.addr(), sc.addr(), ids.addr(), nt, nk, 1.0).unwrap();
                let ids: Vec<u32> = common::down(g, &ids);
                for t in 0..nt {
                    let n = nk - nt + 1 + t;
                    g.nemo_select(q.addr() + 2048 * t as u64, w.addr() + 16 * t as u64, k.addr(), sc.addr(), one.addr(), 1, n, 1.0).unwrap();
                    let (one, m) = (common::down::<u32>(g, &one), n.min(2048));
                    assert!(one[..m] == ids[t * 2048..][..m], "{name}: {nk} keys, row {t} of {nt}");
                }
            }
        }
    }
}

/// The stream write with one and two reads after it, with and without the sum before it, over blocks in a row.
#[test]
fn streams_match_their_steps() {
    for (name, gpu) in common::backends() {
        let g = &*gpu;
        if !g.nemo_streams_ok() { eprintln!("SKIP: {name}: no nemo_streams"); continue; }
        let mut s = 91u64;
        for (n, nt) in [(3072usize, 1usize), (3072, 2), (3072, 4), (256, 1), (1000, 3)] {
            let x0 = rand(3 * n * nt, &mut s, 2.0);
            let x = [0, 1].map(|_| common::up(g, &x0));
            for step in 0..60 {
                let (reads, add) = (1 + step % 2, step % 3 != 0);
                let m = |s: &mut u64, k: usize, a: f32| common::up(g, &rand(k, s, a));
                let scale = [1.0f32, 1e-3, 30.0][step / 7 % 3];
                let (mix, wr, u, sh) = (m(&mut s, 9, 0.8), m(&mut s, 3, 1.0), rand(n * nt, &mut s, scale), m(&mut s, n * nt, scale));
                let r: Vec<[rusting_strata::backend::Buf; 2]> = (0..reads).map(|_| [m(&mut s, 3, 1.0), m(&mut s, n, 1.5)]).collect();
                let o: Vec<[rusting_strata::backend::Buf; 2]> = (0..reads).map(|_| [0, 1].map(|_| g.zeros::<f32>(2 * n * nt).unwrap())).collect();
                let us = [0, 1].map(|_| common::up(g, &u));
                if add { g.add(us[0].addr(), sh.addr(), n * nt).unwrap(); }
                // The first read's rows lie two apart, as the router's do.
                let at = |b: &rusting_strata::backend::Buf, t: usize, n: usize| b.addr() + 4 * (t * n) as u64;
                for t in 0..nt {
                    g.nemo_write(at(&x[0], t, 3 * n), mix.addr(), wr.addr(), at(&us[0], t, n), n).unwrap();
                    for (k, (r, o)) in r.iter().zip(&o).enumerate() { g.nemo_read(at(&x[0], t, 3 * n), r[0].addr(), r[1].addr(), at(&o[0], t, (2 - k) * n), n, 1e-5).unwrap(); }
                }
                let l: Vec<(u64, u64, u64, usize)> = r.iter().zip(&o).enumerate().map(|(k, (r, o))| (r[0].addr(), r[1].addr(), o[1].addr(), (2 - k) * n)).collect();
                g.nemo_streams(x[1].addr(), mix.addr(), wr.addr(), us[1].addr(), if add { sh.addr() } else { 0 }, &l, n, 1e-5, nt).unwrap();
                let d: Vec<usize> = [&x].into_iter().chain(&o).map(|b| { let [a, b]: [Vec<f32>; 2] = b.each_ref().map(|b| common::down(g, b)); assert!(a.iter().all(|v| v.is_finite()) && a.iter().any(|v| *v != 0.0)); differ(&a, &b) }).collect();
                assert!(d.iter().all(|d| *d == 0), "{name}: {nt} tokens, streams of {n}, step {step}, add {add}: values that differ in the streams and the reads: {d:?}");
            }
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

/// Check a chunk straddling the cutoff, a non-aligned prefix and single-token
/// decode, and a chunk of 20 queries, which Vulkan scores on cooperative matrices where it has them. Integer-valued
/// projections give exact rankings including ties.
#[test]
fn nemo_sparse_keys_and_attention_match_host() {
    for (name, gpu) in common::backends() {
        eprintln!("checking sparse attention on {name}");
        let g = &*gpu;
        for (n, nt) in [(512usize, 7usize), (2048, 8), (2051, 6), (2079, 65), (4099, 3), (4099, 20), (4103, 33), (8193, 1)] {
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
            let (qb, wb, kb) = (common::up(g, &queries), common::up(g, &weights), up_keys(g, &keys));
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
        for (case, nk, nt) in [("random", 4113, 65), ("random", 65536 + 37, 3), ("random", 2050, 4), ("random", 2051, 7), ("random", 1027, 3), ("random", 3075, 4),
                               ("tied", 8193, 4), ("ulps", 65536 + 5, 2), ("zero threshold", 20000, 2)] {
            let mut seed = 7 + nk as u64;
            let (mut q, mut w, mut k) = (rand(nt * 512, &mut seed, 1.0), rand(nt * 4, &mut seed, 1.0), rand(nk * 128, &mut seed, 1.0));
            match case {
                "tied" => {
                    q.iter_mut().enumerate().for_each(|(i, x)| *x = if i % 128 == 0 { 1.0 } else { 0.0 });
                    k.iter_mut().enumerate().for_each(|(i, x)| *x = if i % 128 == 0 { ((i / 128) % 50) as f32 } else { 0.0 });
                }
                "ulps" => {
                    q.iter_mut().enumerate().for_each(|(i, x)| *x = match i % 512 { 0 => 1.0, 1 => f32::EPSILON, 2 => 64.0 * f32::EPSILON, _ => 0.0 });
                    w.iter_mut().for_each(|x| *x = 1.0);
                    k.iter_mut().enumerate().for_each(|(i, x)| { let m = (i / 128 * 7919) % 3000; *x = match i % 128 { 0 => 1.0, 1 => (m % 64) as f32, 2 => (m / 64) as f32, _ => 0.0 } });
                }
                "zero threshold" => {
                    // One key in 30 scores above 0, the rest exactly 0 (a negative dot product, through the relu).
                    q.iter_mut().for_each(|x| *x = 1.0);
                    w.iter_mut().for_each(|x| *x = x.abs());
                    k.iter_mut().enumerate().for_each(|(i, x)| *x = if (i / 128) % 30 == 4 { 1.0 } else { -1.0 });
                }
                _ => {}
            }
            let (qb, wb, kb) = (common::up(g, &q), common::up(g, &w), up_keys(g, &k));
            let (scratch, ids) = (g.zeros::<u32>(nt * nk).unwrap(), common::up(g, &vec![u32::MAX; nt * top]));
            g.nemo_select(qb.addr(), wb.addr(), kb.addr(), scratch.addr(), ids.addr(), nt, nk, 0.5).unwrap();
            let (keys, got): (Vec<u32>, Vec<u32>) = (common::down(g, &scratch), common::down(g, &ids));
            for t in 0..nt {
                let n = nk - nt + t + 1;
                let u = &keys[t * nk..t * nk + n];
                // Check the tiled CUDA scores themselves, including both
                // partial tiles. The reduction order differs from the warp path.
                if name == "cuda" && nt == 65 {
                    for j in (0..n).step_by(17).chain([n - 1]) {
                        let expected: f32 = (0..4).map(|h| {
                            let a = (4 * t + h) * 128;
                            let dot: f32 = q[a..a + 128].iter().zip(&k[j * 128..]).map(|(x, y)| x * y).sum();
                            dot.max(0.0) * w[t * 4 + h] * 0.5
                        }).sum();
                        let score = f32::from_bits(if u[j] >> 31 == 0 { !u[j] } else { u[j] ^ 0x80000000 });
                        assert!((score - expected).abs() < 2e-5, "query {t}, key {j}: {score} vs {expected}");
                    }
                }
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

/// An MXFP4 matrix in the layout of `cpu_moe::mxfp4_cols`: for every 32 columns an exponent a row, then the columns, 64 bytes for 128 rows each.
fn by_column(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let (rb, mut out) = (cols / 32 * 17, vec![0u8; src.len()]);
    for r in 0..rows { for c in 0..cols / 32 {
        let (b, o, q) = (&src[r * rb + c * 17..][..17], c * 17 * rows, r % 128);
        out[o + r] = b[0];
        for i in 0..32 { out[o + rows + i * rows / 2 + r / 128 * 64 + q % 64] |= (if i < 16 { b[1 + i] & 15 } else { b[i - 15] >> 4 }) << (4 * (q / 64)); }
    } }
    out
}

/// Down experts stored by column give the bits of the same weights by row, for a decode token's picks and a prompt chunk's tiles.
#[test]
fn down_experts_by_column_match_rows() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { down_columns_match_rows(bk, &*gpu); }
}

fn down_columns_match_rows(bk: &str, g: &dyn Backend) {
    if !g.moe_f8_cols_ok() { return eprintln!("SKIP {bk}: no 8-bit float matrix cores"); }
    let (rows, cols, bank) = (768usize, 4096usize, 5usize);
    let rb = cols / 32 * 17;
    let mut s = 5u64;
    let mut next = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 40) as usize };
    let by_row: Vec<u8> = (0..bank * rows * rb).map(|i| if i % 17 == 0 { 105 + (next() % 20) as u8 } else { next() as u8 }).collect();
    let by_col: Vec<u8> = by_row.chunks(rows * rb).flat_map(|m| by_column(m, rows, cols)).collect();
    let (br, bc) = (common::up(g, &by_row), common::up(g, &by_col));
    let at = |b: &rusting_strata::backend::Buf, e: usize| b.addr() + (e * rows * rb) as u64;
    // Activations after the squared ReLU, most of them zero; 256 rows, as the largest tile takes.
    let n = 256;
    let x: Vec<f32> = (0..n * cols).map(|_| if next() % 100 < 12 { (next() % 1000 + 60) as f32 / 1000.0 } else { 0.0 }).collect();
    let (x, q, sc) = (common::up(g, &x), g.alloc(2 * n * cols).unwrap(), g.alloc(4 * n).unwrap());
    g.quant_f8(x.addr(), cols, false, 0, cols, n, q.addr(), 2 * cols, sc.addr()).unwrap();
    let (yr, yc) = (g.zeros::<f32>(2 * n * rows).unwrap(), g.zeros::<f32>(2 * n * rows).unwrap());
    let same = |len: usize, what: &str| {
        let (a, b): (Vec<f32>, Vec<f32>) = (g.get(&yr, 0, len).unwrap(), g.get(&yc, 0, len).unwrap());
        assert!(a.iter().any(|v| *v != 0.0) && a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()), "{bk}, {what}: the values differ");
    };
    for k in [1usize, 4, 10, 20] {
        let ids = common::up(g, &(0..k).map(|j| (j * 3 % bank) as i32).collect::<Vec<_>>());
        let slots = common::up(g, &vec![1i32; k]);
        let tab = |b| common::up(g, &(0..bank).flat_map(|e| [0u64, at(b, e)]).collect::<Vec<_>>());
        let (tr, tc) = (tab(&br), tab(&bc));
        g.nemo_experts_1_f8_dev(rows, cols, tr.addr(), ids.addr(), slots.addr(), k, 1, q.addr(), sc.addr(), yr.addr(), 1, false, true, 0.0).unwrap();
        g.nemo_down_cols(rows, cols, tc.addr(), ids.addr(), slots.addr(), k, 1, q.addr(), sc.addr(), yc.addr()).unwrap();
        same(k * rows, &format!("{k} picks"));
    }
    for big in [false, true] {
        let t = if big { 256 } else { 128 };
        let tiles = |b| common::up(g, &(0..n / t).flat_map(|i| [at(b, i + 1), (i * t) as u64 | (t as u64) << 32]).collect::<Vec<_>>());
        let (tr, tc) = (tiles(&br), tiles(&bc));
        g.moe_f8(tr.addr(), n / t, big, rows, cols, q.addr(), 2 * cols, sc.addr(), 0, yr.addr(), rows, None).unwrap();
        g.moe_f8_cols(tc.addr(), n / t, big, rows, cols, q.addr(), 2 * cols, sc.addr(), 0, yc.addr(), rows).unwrap();
        same(n * rows, &format!("tiles of {t} rows"));
    }
}

/// The int8 weights of an MXFP4 matrix as `moe_i8` unpacks them, and each row's largest block exponent.
fn int8_weights(w: &[u8], rows: usize, cols: usize) -> (Vec<i8>, Vec<i32>) {
    let (rb, mut out, mut top) = (cols / 32 * 17, vec![0i8; rows * cols], vec![0i32; rows]);
    for r in 0..rows {
        let row = &w[r * rb..][..rb];
        top[r] = row.iter().step_by(17).map(|&e| e as i32).max().unwrap();
        for (b, blk) in row.chunks_exact(17).enumerate() { for i in 0..32 {
            let c = if i < 16 { blk[1 + i] & 15 } else { blk[i - 15] >> 4 };
            let v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize] * 16.0 * 2f64.powi(blk[0] as i32 - top[r]);
            out[r * cols + 32 * b + i] = v.round_ties_even() as i8 * if c & 8 != 0 { -1 } else { 1 };
        } }
    }
    (out, top)
}

/// A prompt chunk's routed experts in int8 against the same integers on the host: the up matrix with its squares to a step of a byte (the
/// scales are floats), the down matrix on the bytes of the card to the bit.
#[test]
fn int8_experts_match_host() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    if !g.moe_i8_ok() { return eprintln!("SKIP: no uint8 cooperative matrices"); }
    let (nl, nf, n) = (768usize, 4096usize, 600usize);
    let mut s = 11u64;
    let mut next = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 40) as usize };
    // Block exponents of a row within six binades, as the model's nearly always are, and a few far below.
    let mut weights = |rows: usize, cols: usize| -> Vec<u8> {
        (0..rows * cols / 32 * 17).map(|i| if i % 17 > 0 { next() as u8 } else if next() % 50 == 0 { 60 } else { (118 + next() % 6) as u8 }).collect()
    };
    let (wu, wd) = (weights(nf, nl), weights(nl, nf));
    let (up, down) = (common::up(g, &wu), common::up(g, &by_column(&wd, nl, nf)));
    // Rows of any size, one of zeros. Its values within a row differ in size too, so that the 64s of the squares do.
    let x: Vec<f32> = rand(n * nl, &mut 5u64, 1.0).iter().enumerate().map(|(i, v)| v * 2f32.powi((i / nl % 9) as i32 - 4) * if i / nl == 7 { 0.0 } else { 1.0 }).collect();
    let xb = common::up(g, &x);
    // Rows 0 .. 512 as one large tile, the others as a small one that is not full, filled up to a multiple of 16; the rows in reverse.
    let room = n.next_multiple_of(16);
    let idx = common::up(g, &(0..room as i32).map(|r| (n as i32 - 1 - r).max(0)).collect::<Vec<_>>());
    let tiles = |w: u64| [(0u64, 512u64), (512, n as u64 - 512)].map(|(r, m)| common::up(g, &[w, r | m << 16 | r << 32]));
    let (tu, td) = (tiles(up.addr()), tiles(down.addr()));
    let a = |bytes: usize| g.alloc(bytes).unwrap();
    let (xq, q, sc, h, e) = (a(n * nl + 4 * n), a(room * nl), a(4 * room), a(room * nf), a(room * nf / 64));
    g.quant_i8(xb.addr(), nl, 0, nl, n, xq.addr(), nl, xq.addr() + (n * nl) as u64).unwrap();
    g.moe_i8_rows(xq.addr(), idx.addr(), q.addr(), sc.addr(), nl, n, room).unwrap();
    for (t, big) in tu.iter().zip([true, false]) { g.moe_i8_up(t.addr(), 1, big, nf, nl, q.addr(), nl, sc.addr(), h.addr(), nf, e.addr(), 0.0).unwrap(); }
    let (y, y16) = (a(4 * n * nl), a(2 * n * nl));
    for (t, big) in td.iter().zip([true, false]) {
        for (y, y32) in [(&y, true), (&y16, false)] { g.moe_i8_down(t.addr(), 1, big, nl, nf, h.addr(), nf, e.addr(), y.addr(), nl, y32).unwrap(); }
    }
    // Out of tile order: 16 rows x 16 bytes.
    let by_row = |v: Vec<u8>, w: usize| -> Vec<u8> { (0..n * w).map(|i| { let (r, c) = (i / w, i % w); v[r / 16 * 16 * w + c / 16 * 256 + r % 16 * 16 + c % 16] }).collect() };
    let (q, h) = (by_row(g.get(&q, 0, room * nl).unwrap(), nl), by_row(g.get(&h, 0, room * nf).unwrap(), nf));
    let (e, y, y16): (Vec<u8>, Vec<f32>, Vec<u16>) = (g.get(&e, 0, n * nf / 64).unwrap(), g.get(&y, 0, n * nl).unwrap(), g.get(&y16, 0, n * nl).unwrap());
    for (i, (&v, &h)) in y.iter().zip(&y16).enumerate() { assert_eq!(h, half::f16::from_f32(v).to_bits(), "output {i}: {v} as a half"); }
    let ((iu, eu), (id, ed)) = (int8_weights(&wu, nf, nl), int8_weights(&wd, nl, nf));
    for r in 0..n {
        let (row, qr) = (&x[(n - 1 - r) * nl..][..nl], &q[r * nl..][..nl]);
        let m = row.iter().fold(0f64, |m, v| m.max(v.abs() as f64));
        // A value next to the middle of two steps may go either way: the factor is a float.
        for (c, (&v, &q)) in row.iter().zip(qr).enumerate() {
            let q = q as i8;
            assert!((if m > 0.0 { v as f64 * 127.0 / m } else { 0.0 } - q as f64).abs() <= 0.5001, "row {r}, column {c}: {v} of {m} gave {q}");
        }
        let sq: Vec<f64> = (0..nf).map(|k| {
            let sum: i32 = iu[k * nl..][..nl].iter().zip(qr).map(|(&w, &q)| w as i32 * q as i8 as i32).sum();
            (sum as f64 * m / 127.0 * 2f64.powi(eu[k] - 131)).max(0.0).powi(2)
        }).collect();
        for b in 0..nf / 64 {
            let (want, ex) = (&sq[64 * b..][..64], e[r * nf / 64 + b] as i32);
            let top = want.iter().fold(0f64, |m, &v| m.max(v));
            assert_eq!(ex == 0, top == 0.0, "row {r}, block {b}: exponent {ex}, largest square {top}");
            if ex == 0 { continue; }
            let step = 2f64.powi(ex - 128);
            assert!((127.99..256.01).contains(&(top / step)), "row {r}, block {b}: {top} in steps of {step}");
            for (k, &v) in want.iter().enumerate() {
                let got = h[r * nf + 64 * b + k] as f64;
                assert!((v / step - got).abs() <= 0.51 || got == 255.0 && v / step > 255.0, "row {r}, square {}: {} steps, {got} stored", 64 * b + k, v / step);
            }
        }
        // The down matrix: every 64 at the exponent of the row's largest.
        let ex = &e[r * nf / 64..][..nf / 64];
        let top = *ex.iter().max().unwrap() as i32;
        let xs: Vec<i32> = (0..nf).map(|k| match (top - ex[k / 64] as i32, h[r * nf + k] as i32) { (0, v) => v, (d, v) if d <= 8 && ex[k / 64] > 0 => (v + (1 << (d - 1))) >> d, _ => 0 }).collect();
        for k in 0..nl {
            let sum: i32 = id[k * nf..][..nf].iter().zip(&xs).map(|(&w, &v)| w as i32 * v).sum();
            let want = if top == 0 { 0.0 } else { sum as f32 * 2f32.powi(top - 128) * 2f32.powi(ed[k] - 131) };
            assert_eq!(y[r * nl + k], want, "row {r}, output {k}");
        }
    }
}

/// The activations of the routed experts in E4M3 (`quant_f8`) against the same rounding on the host, with the card's 8-bit floats or in integers:
/// the scale, the rounded row and what the rounding left, to the bit.
#[test]
fn quant_f8_rounds_to_nearest_even() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    // To nearest, ties to even, among the values of E4M3 up to 448: steps of an eighth of the power of two, of 2^-9 below 2^-6.
    let code = |v: f32| -> (u8, f32) {
        let a = v.abs() as f64;
        let step = if a < 2f64.powi(-6) { 2f64.powi(-9) } else { 2f64.powi(a.log2().floor() as i32 - 3) };
        let r = (a / step).round_ties_even() * step;
        let q = if r < 2f64.powi(-6) { (r * 512.0) as u8 } else { let e = r.log2().floor() as i32; (((e + 7) << 3) as u8) | ((r / 2f64.powi(e) - 1.0) * 8.0) as u8 };
        (q | if v.is_sign_negative() { 0x80 } else { 0 }, if v.is_sign_negative() { -r as f32 } else { r as f32 })
    };
    let (rows, cols) = (40usize, 768usize);
    let mut s = 3u64;
    let mut x = rand(rows * cols, &mut s, 1.0);
    for (r, row) in x.chunks_exact_mut(cols).enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            // Rows of any size, small values among large ones, exact ties, zeros of both signs.
            *v *= 2f32.powi(r as i32 - 20) * 2f32.powi(-((c % 23) as i32));
            if c % 7 == 3 { *v = 2f32.powi(r as i32 - 22) * (1.0 + (2 * (c % 8) + 1) as f32 / 16.0); }
            if c % 31 == 5 { *v = if c % 2 == 0 { 0.0 } else { -0.0 }; }
        }
        if r == 9 { row.fill(0.0); }
    }
    let (xb, q, sc) = (common::up(g, &x), g.alloc(2 * rows * cols).unwrap(), g.alloc(4 * rows).unwrap());
    g.quant_f8(xb.addr(), cols, false, 0, cols, rows, q.addr(), 2 * cols, sc.addr()).unwrap();
    let (q, sc): (Vec<u8>, Vec<f32>) = (g.get(&q, 0, 2 * rows * cols).unwrap(), g.get(&sc, 0, rows).unwrap());
    for (r, row) in x.chunks_exact(cols).enumerate() {
        let m = row.iter().fold(0f32, |m, v| m.max(v.abs()));
        let k = if m > 0.0 { 7 - m.log2().floor() as i32 } else { 0 };
        assert_eq!(sc[r], 2f32.powi(-k), "row {r}: scale");
        for (c, &v) in row.iter().enumerate() {
            let v = v * 2f32.powi(k);
            let (hi, back) = code(v);
            assert_eq!((q[2 * r * cols + c], q[(2 * r + 1) * cols + c] & 0x7f), (hi, code(v - back).0 & 0x7f), "row {r}, column {c}: {v}");
        }
    }
}

/// The routed experts of a decode token on the card, up and down, for real and other shapes: the bits of all outputs. Most activations
/// are zero, some picks are the CPU's.
fn expert_steps(g: &dyn Backend) -> Vec<u32> {
    let mut s = 17u64;
    let mut next = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 40) as usize };
    let bank = 4;
    let mut out = vec![];
    // (latent, width): the up side is width x latent, the down side latent x width by column.
    for (nl, ur) in [(768usize, 4096usize), (768, 1024), (256, 2048), (1024, 512), (512, 3072)] {
        // E4M3 rows as `quant_f8` leaves them, high and low part, `keep` percent of the columns not zero.
        let mut rows = |n: usize, cols: usize, keep: usize| -> Vec<u8> {
            (0..n).flat_map(|_| {
                let hi: Vec<u8> = (0..cols).map(|_| if next() % 100 < keep { (next() % 0x7f) as u8 | (next() as u8 & 0x80) } else { 0 }).collect();
                let lo: Vec<u8> = hi.iter().map(|&h| if h & 0x7f > 40 { (next() % 40) as u8 | (next() as u8 & 0x80) } else { 0 }).collect();
                [hi, lo].concat()
            }).collect()
        };
        for k in [1usize, 3, 10, 20] {
            let (xu, xd) = (rows(k, nl, 97), rows(k, ur, [12, 0, 50, 100][k % 4]));
            let mx = |n: usize, next: &mut dyn FnMut() -> usize| -> Vec<u8> { (0..n * nl * ur / 32 * 17).map(|i| if i % 17 == 0 { 105 + (next() % 20) as u8 } else { next() as u8 }).collect() };
            let mut t = 91 + k as u64;
            let mut other = || { t = t.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (t >> 40) as usize };
            // By column the bytes mean other weights; the exponents are a byte a row in front of each 32 columns.
            let (wu, mut wd) = (mx(bank, &mut other), mx(bank, &mut other));
            for b in wd.chunks_exact_mut(17 * nl) { for e in &mut b[..nl] { *e = 105 + *e % 20; } }
            let (bu, bd) = (common::up(g, &wu), common::up(g, &wd));
            let one = (nl * ur / 32 * 17) as u64;
            let tab = common::up(g, &(0..bank as u64).flat_map(|e| [bu.addr() + e * one, bd.addr() + e * one]).collect::<Vec<u64>>());
            let ids = common::up(g, &(0..k).map(|j| (j * 3 % bank) as i32).collect::<Vec<_>>());
            let slots = common::up(g, &(0..k).map(|j| if j % 5 == 2 { -1i32 } else { 1 }).collect::<Vec<_>>());
            let sc = common::up(g, &(0..k).map(|j| 0.001 * (j + 1) as f32).collect::<Vec<f32>>());
            let (xu, xd) = (common::up(g, &xu), common::up(g, &xd));
            let (yu, yd) = (common::up(g, &vec![0x5a5a5a5au32; k * ur / 2]), common::up(g, &vec![0x5a5a5a5au32; k * nl]));
            // Every pick with a row of its own, as those of two tokens, or one row for all.
            for (lim, own) in [(0.0f32, true), (30.0, true), (30.0, false)] {
                g.nemo_experts_1_f8_dev(ur, nl, tab.addr(), ids.addr(), slots.addr(), k, 1, xu.addr(), sc.addr(), yu.addr(), 0, true, own, lim).unwrap();
                out.extend(common::down::<u32>(g, &yu));
            }
            g.nemo_down_cols(nl, ur, tab.addr(), ids.addr(), slots.addr(), k, 1, xd.addr(), sc.addr(), yd.addr()).unwrap();
            out.extend(common::down::<u32>(g, &yd));
        }
    }
    out
}

/// The second step of a token's experts has the same bits alone and with those of up to three drafts beside it.
#[test]
fn experts_of_a_token_do_not_depend_on_its_drafts() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let (nl, ur, k, mut s) = (768usize, 4096usize, 10usize, 23u64);
    let mut next = move || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 40) as usize };
    let one = nl * ur / 32 * 17;
    let mut w: Vec<u8> = (0..3 * one).map(|_| next() as u8).collect();
    for b in w.chunks_exact_mut(2176) { for e in &mut b[..128] { *e = 105 + *e % 20; } }
    let w = common::up(g, &w);
    let tab = common::up(g, &(0..3).flat_map(|e| [w.addr() + (e * one) as u64; 2]).collect::<Vec<u64>>());
    let x: Vec<u8> = (0..4 * k).flat_map(|_| { let hi: Vec<u8> = (0..ur).map(|_| if next() % 8 == 0 { next() as u8 & 0xbf } else { 0 }).collect(); [hi, vec![0u8; ur]].concat() }).collect();
    let (x, ids, slots) = (common::up(g, &x), common::up(g, &(0..4 * k).map(|j| (j * 7 % 3) as i32).collect::<Vec<_>>()), common::up(g, &vec![1i32; 4 * k]));
    let (sc, y) = (common::up(g, &vec![0.01f32; 4 * k]), g.zeros::<f32>(4 * k * nl).unwrap());
    let run = |t: usize, nt: usize| {
        let at = |b: &rusting_strata::backend::Buf, n: usize| b.addr() + (t * k * n) as u64;
        g.nemo_down_cols(nl, ur, tab.addr(), at(&ids, 4), at(&slots, 4), k * nt, nt, at(&x, 2 * ur), at(&sc, 4), y.addr()).unwrap();
        common::down::<f32>(g, &y)[..nt * k * nl].to_vec()
    };
    let alone: Vec<f32> = (0..4).flat_map(|t| run(t, 1)).collect();
    assert!(alone.iter().any(|v| *v != 0.0));
    for nt in 2..=4 { assert_eq!(differ(&run(0, nt), &alone[..nt * k * nl]), 0, "{nt} tokens"); }
}

/// The kernels of a decode token's experts for subgroups of 32 (`nemo_up_tile`, `nemo_down_tile`) against those that run where they do not fit
/// (`nemo_moe_f8_dev`, `nemo_down_col`), which a child process takes with less shared memory: the same bits.
#[test]
fn expert_kernels_match_the_ones_they_stand_in_for() {
    const NAME: &str = "expert_kernels_match_the_ones_they_stand_in_for";
    let child = std::env::var_os("NEMO_TEST_EXPERTS_OUT");
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let got = expert_steps(&vk);
    if let Some(p) = child { return std::fs::write(p, got.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap(); }
    let path = std::env::temp_dir().join(format!("strata_experts_{}", std::process::id()));
    let out = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", NAME, "--nocapture"])
        .env("NEMO_TEST_EXPERTS_OUT", &path).env("STRATA_VK_SMEM_LIMIT", "4096").output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let want: Vec<u32> = std::fs::read(&path).unwrap().chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let _ = std::fs::remove_file(&path);
    assert_eq!(got.len(), want.len());
    let nan = got.iter().filter(|&&x| f32::from_bits(x).is_nan()).count();
    assert!(nan == 0 && got.iter().any(|&x| x != 0 && x != 0x5a5a5a5a), "{nan} values are not numbers");
    let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert!(differ == 0, "{differ} of {} values differ", got.len());
}

/// The MXFP8 GEMV of fast mode (`gemv_f8`) against f64, one and two rows, a tall and a flat matrix, blocks at every offset in a
/// word, among them zeros, both signs and the largest scale steps of a file.
#[test]
fn mxfp8_gemv_of_fast_mode_matches_f64() {
    use rusting_strata::quant::{GgmlType, dequant_row};
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    // SAFETY: only `gemv` of this type reads it, which no other test of this file calls.
    unsafe { std::env::set_var("STRATA_NEMO_FAST", "1") };
    let mut s = 11u64;
    for (rows, cols) in [(2056usize, 384usize), (72, 1024), (3, 4096)] {
        let mut b = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 40) as u8 };
        let w: Vec<u8> = (0..rows * cols / 32 * 33).map(|i| { let v = b(); if i % 33 == 0 { 100 + v % 24 } else if v & 0x7F == 0x7F { 0 } else { v } }).collect();
        let t = g.upload(&rusting_strata::weights::Tensor { ty: GgmlType::MXFP8, cols, rows, data: &w, scale: 1.0 }).unwrap();
        let mut seed = 3;
        for nt in [1usize, 2] {
            let x = rand(nt * cols, &mut seed, 2.0);
            let (xb, yb) = (common::up(g, &x), g.zeros::<f32>(nt * rows).unwrap());
            g.gemvn(&t, xb.addr(), cols, yb.addr(), rows, nt).unwrap();
            let got: Vec<f32> = common::down(g, &yb);
            let mut row = vec![0f32; cols];
            for r in 0..rows {
                dequant_row(GgmlType::MXFP8, &w[r * cols / 32 * 33..(r + 1) * cols / 32 * 33], &mut row);
                for t in 0..nt {
                    let (y, sum) = row.iter().zip(&x[t * cols..]).fold((0f64, 0f64), |(y, a), (w, x)| { let p = *w as f64 * *x as f64; (y + p, a + p.abs()) });
                    assert!((got[t * rows + r] as f64 - y).abs() <= 1e-6 * sum, "{rows} x {cols}, input {t} of {nt}, row {r}: {} and {y}", got[t * rows + r]);
                }
            }
        }
    }
}

#[test]
fn cuda_pinned_experts_upload_in_order() {
    for (bk, gpu) in common::backends() {
        if bk != "cuda" { continue; }
        let g: &dyn Backend = &*gpu;
        let (up, down) = (vec![17u8; 320 << 10], vec![91u8; 384 << 10]);
        let block = g.pin_weights(&[&up, &down]).unwrap().unwrap();
        let data = block.bytes();
        assert_eq!(data.len(), up.len() + down.len());
        assert!(g.host_is_pinned(data));
        assert!(g.host_is_pinned(&data[up.len()..]));
        let dst = g.alloc(data.len()).unwrap();
        g.htod(data, &dst, 0).unwrap();
        let mut got = vec![0u8; data.len()];
        g.dtoh(&dst, 0, &mut got).unwrap();
        assert_eq!(got[..up.len()], up);
        assert_eq!(got[up.len()..], down);
    }
}

/// Blocked BF16 scan versus the direct FP32 recurrence. Carry nonzero state
/// through a full tile, a one-token tail and a partial final tile.
#[test]
fn nemo_wy_prompt_and_state() {
    for (name, gpu) in common::backends() {
        if name != "vulkan" && (name != "cuda" || std::env::var("STRATA_NEMO_WY").as_deref() != Ok("1")) { continue; }
        let g = &*gpu;
        let (h, dk, dv) = (24, 128, 64);
        let ch = h * 704;
        let mut seed = 59;
        let state = rand(h * dk * dv, &mut seed, 0.1);
        let (s, reference) = (common::up(g, &state), common::up(g, &state));
        let dtb = common::up(g, &rand(h, &mut seed, 1.0));
        let a = common::up(g, &vec![-0.25f32; h]);
        let norm = common::up(g, &rand(h * dv, &mut seed, 1.0));
        for (nt, floor) in [(128, None), (129, Some(-0.1)), (255, Some(-0.02)), (4096, None)] {
            let mut mixed = rand(nt * ch, &mut seed, 1.0);
            for row in mixed.chunks_mut(ch) {
                for v in row[..4 * dk * h].chunks_mut(dk) {
                    let inv = v.iter().map(|x| x * x).sum::<f32>().sqrt().recip();
                    for x in v { *x *= inv; }
                }
            }
            let m = common::up(g, &mixed);
            let al = common::up(g, &rand(nt * h, &mut seed, 1.0));
            let be = common::up(g, &rand(nt * h * 3, &mut seed, 2.0));
            let gt = common::up(g, &rand(nt * h * dv, &mut seed, 1.0));
            let tmp = g.zeros::<f32>(nt * ch).unwrap();
            let out = g.zeros::<f32>(nt * h * dv).unwrap();
            let want = g.zeros::<f32>(nt * h * dv).unwrap();
            if !g.nemo_gdp_wy(m.addr(), al.addr(), be.addr(), gt.addr(), dtb.addr(), a.addr(), norm.addr(), s.addr(), out.addr(),
                              tmp.addr(), h, nt, 1e-5, floor).unwrap() {
                eprintln!("skipping WY scan on unsupported device");
                continue;
            }
            g.nemo_gdp_scan(m.addr(), al.addr(), be.addr(), gt.addr(), dtb.addr(), a.addr(), norm.addr(), reference.addr(), want.addr(),
                            h, dk, dv, 3, nt, ch, 1.0 / 128f32.sqrt(), 1e-5, floor).unwrap();
            for (what, b, r) in [("output", &out, &want), ("state", &s, &reference)] {
                let (x, y) = (common::down::<f32>(g, b), common::down::<f32>(g, r));
                let err = (x.iter().zip(&y).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / y.iter().map(|v| v * v).sum::<f32>()).sqrt();
                eprintln!("{nt} WY {what} relative error {err}");
                assert!(err < 0.015);
                // The total hides a single wrong token or row. A token's output is h * dv values, a row of the state dk. Both states go on
                // from chunk to chunk, so this covers a scan that starts from the state of the one before. On Vulkan the rounding to f16
                // leaves up to 7.3e-4 of a token and 9.8e-4 of a row (RX 9070 XT).
                let (len, most) = if what == "output" { (h * dv, 0.002) } else { (dk, 0.0025) };
                let worst = x.chunks(len).zip(y.chunks(len)).map(|(x, y)|
                    (x.iter().zip(y).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / y.iter().map(|v| v * v).sum::<f32>()).sqrt()).fold(0f32, f32::max);
                eprintln!("{nt} WY {what} worst relative error of a {} {worst}", if what == "output" { "token" } else { "row" });
                assert!(name != "vulkan" || worst < most, "{nt}: {what} {worst}");
            }
        }
    }
}

#[test]
fn nemo_down_matches_separate_activation_and_gemm() {
    use rusting_strata::quant::GgmlType;
    for (name, gpu) in common::backends() {
        if name != "cuda" { continue; }
        let g = &*gpu;
        let (rows, cols, n) = (128usize, 4096usize, 147usize);
        let mut seed = 63;
        let mut data = vec![0u8; rows * cols / 32 * 34];
        for (i, block) in data.chunks_mut(34).enumerate() {
            block[..2].copy_from_slice(&f16::from_f32(0.01).to_bits().to_le_bytes());
            for (j, q) in block[2..].iter_mut().enumerate() { *q = (i * 11 + j * 7) as u8; }
        }
        let w = common::up(g, &data);
        let tiles = common::up(g, &[w.addr(), 128u64 << 32, w.addr(), (19u64 << 32) | 128]);
        for lim in [0.0, 3.0] {
            let input = rand(n * cols, &mut seed, 5.0);
            let x = common::up(g, &input);
            let y = g.zeros::<f32>(n * rows).unwrap();
            let z = g.zeros::<f32>(n * rows).unwrap();
            g.nemo_down(GgmlType::Q8_0, rows, cols, tiles.addr(), 2, x.addr(), n, y.addr(), lim).unwrap();
            let x2 = common::up(g, &input);
            g.relu_sqr(x2.addr(), n * cols, lim).unwrap();
            g.gemm(GgmlType::Q8_0, rows, cols, tiles.addr(), 2, x2.addr(), cols, n, 0, z.addr(), rows, 0).unwrap();
            let (got, want) = (common::down::<f32>(g, &y), common::down::<f32>(g, &z));
            assert!(got == want, "activation packing changed the projection with limit {lim}");
        }
    }
}

/// A token batch larger than the cuBLAS pack buffer's 8192-row limit.
/// An identity projection makes both the tail and any stride errors visible.
#[test]
fn nemo_long_dense_strides() {
    use rusting_strata::{backend::GpuTensor, quant::GgmlType};
    for (name, gpu) in common::backends() {
        if name != "cuda" { continue; }
        let g = &*gpu;
        let (width, xs, ys) = (256usize, 268usize, 272usize);
        let mut identity = vec![0u16; width * width];
        for i in 0..width { identity[i * (width + 1)] = 0x3f80; }
        let w = GpuTensor::new(GgmlType::BF16, width, width, common::up(g, &identity));
        for n in [8193, 16384] {
            let input: Vec<f32> = (0..n * xs).map(|i| (i % 251) as f32 - 125.0).collect();
            let x = common::up(g, &input);
            let y = g.zeros::<f32>(n * ys).unwrap();
            g.gemm_dense(&w, n, x.addr(), xs, y.addr(), ys, 0).unwrap();
            let out = common::down::<f32>(g, &y);
            for (i, row) in out.chunks_exact(ys).enumerate() {
                assert_eq!(&row[..width], &input[i * xs..i * xs + width], "row {i} of {n}");
                assert!(row[width..].iter().all(|&x| x == 0.0));
            }
        }
    }
}
