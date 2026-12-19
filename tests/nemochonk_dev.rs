//! The Vulkan kernels of NemoChonk's all-device decode (`nemo_read`, `nemo_write`, `nemo_kv`, `nemo_attn`) and of its
//! prompt chunks (`nemo_attn_chunk`, the recurrent layer's `nemo_conv_chunk` and `nemo_gdp_scan`, `idx_score`, `idx_select`,
//! `attn_sel` with one K/V head, `relu_sqr`, and `conv_seq` and `moe_combine_seq` past one launch's grid) against plain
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

/// Attention of a chunk of queries (`nemo_attn_chunk`): plain causal attention over all preceding keys, f16-rounded K/V.
#[test]
fn nemo_attn_chunk_matches_host() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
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

/// A chunk of the recurrent layer (`nemo_conv_chunk`, `nemo_conv_state`, `nemo_gdp_scan`) against the host's per-token code of
/// `NemoModel::gdp`, over two chunks so that the conv state and the delta-net state carry over. Head 1's q and k inputs
/// are zero and head 2's about 1e-4: the norm x / sqrt(sum x^2 + 1e-6) keeps the first at exactly zero and must not
/// inflate the second to unit length.
#[test]
fn nemo_gdp_chunk_matches_host() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let (h, dk, dv, r, eps) = (4usize, 128usize, 64usize, 3usize, 1e-5f32);
    let ch = h * (dk + r * (dk + dv));
    let mut s = 21;
    let (w, a, dtb, norm) = (rand(ch * 4, &mut s, 0.7), rand(h, &mut s, 1.0).iter().map(|x| -x.abs() - 0.1).collect::<Vec<_>>(), rand(h, &mut s, 0.5), rand(h * dv, &mut s, 1.0));
    let (wb, ab, dtbb, nb) = (common::up(g, &w), common::up(g, &a), common::up(g, &dtb), common::up(g, &norm));
    let (cb, sb) = (g.zeros::<f32>(3 * ch).unwrap(), g.zeros::<f32>(h * dv * dk).unwrap());
    let (mut hc, mut hs) = (vec![0f32; 3 * ch], vec![0f32; h * dv * dk]);
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let sigm = |x: f32| 1.0 / (1.0 + (-x).exp());
    for nt in [37usize, 5] {
        let (mut qkv, al, be, gt) = (rand(nt * ch, &mut s, 2.0), rand(nt * h, &mut s, 1.0), rand(nt * r * h, &mut s, 2.0), rand(nt * h * dv, &mut s, 2.0));
        for t in 0..nt { for v in 0..=r { for (hd, f) in [(1usize, 0.0f32), (2, 1e-4)] {
            for x in &mut qkv[t * ch + v * h * dk + hd * dk..][..dk] { *x *= f; }
        } } }
        let (qb, alb, beb, gtb) = (common::up(g, &qkv), common::up(g, &al), common::up(g, &be), common::up(g, &gt));
        let (mb, ob) = (g.zeros::<f32>(nt * ch).unwrap(), g.zeros::<f32>(nt * h * dv).unwrap());
        g.nemo_conv_chunk(qb.addr(), cb.addr(), wb.addr(), mb.addr(), ch, nt, h * (1 + r)).unwrap();
        g.nemo_conv_state(qb.addr(), cb.addr(), ch, nt).unwrap();
        g.nemo_gdp_scan(mb.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), nb.addr(), sb.addr(), ob.addr(), h, dk, dv, r, nt, ch, 1.0 / (dk as f32).sqrt(), eps, None).unwrap();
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

/// The host path's pick from a row of scores (`attention_core`): the `top` highest in `total_cmp` order, ties to the
/// lower position, ascending; all of them when there are at most `top`.
fn host_pick(row: &[f32], top: usize) -> Vec<u32> {
    if row.len() <= top { return (0..row.len() as u32).collect(); }
    let mut v: Vec<(f32, u32)> = row.iter().enumerate().map(|(p, &x)| (x, p as u32)).collect();
    v.select_nth_unstable_by(top - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut p: Vec<u32> = v[..top].iter().map(|x| x.1).collect();
    p.sort_unstable();
    p
}

/// Calls of the cooperative-matrix scorer so far (`idx_score_cm`).
fn cm_runs() -> u64 { rusting_strata::vulkan::idx_score_cm_runs() }

/// Indexer scores (`idx_score`) of 21 queries, the last of 321 keys (a partial block of 8 queries, two blocks of 256
/// keys), and of one query: 4 heads of 128 (NemoChonk) and of 256 (the widest the kernel takes), 2 heads of 64; at
/// 4 x 128 also 70 queries over 2100 keys (two calls of the cooperative-matrix kernel) and 40 over 9100 (each of its
/// 128 workgroups takes a second tile of 64 keys). The keys are on the f16 grid, as in the indexer cache, and go in
/// through `idx_score_f16_keys`: the cooperative-matrix kernel must have run for the 4 x 128 chunks where the device
/// has it. Plain `idx_score` at 4 x 128 must not run it (its callers' keys need not be on the f16 grid).
#[test]
fn idx_score_matches_host() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let mut s = 31;
    for (ih, d) in [(4usize, 128usize), (4, 256), (2, 64)] {
        for (nk, nt) in [(321usize, 21usize), (41, 1), (2100, 70), (9100, 40)] {
            if nt >= 40 && d != 128 { continue; }
            let p0 = nk - nt;
            let (q, w) = (rand(nt * ih * d, &mut s, 1.0), rand(nt * ih, &mut s, 1.0));
            let k: Vec<f32> = rand(nk * d, &mut s, 1.0).into_iter().map(r16).collect();
            let (qb, wb, kb, sb) = (common::up(g, &q), common::up(g, &w), common::up(g, &k), common::up(g, &vec![f32::NAN; nt * nk]));
            let runs = cm_runs();
            if nt >= 16 && (ih, d) == (4, 128) {
                g.idx_score(qb.addr(), wb.addr(), kb.addr(), sb.addr(), nt, nk, ih, d).unwrap();
                assert_eq!(cm_runs(), runs, "plain idx_score ran idx_score_cm for {nt} x {nk}");
            }
            g.idx_score_f16_keys(qb.addr(), wb.addr(), kb.addr(), sb.addr(), nt, nk, ih, d).unwrap();
            if nt >= 16 && (ih, d) == (4, 128) {
                if vk.coop_scores() { assert!(cm_runs() >= runs + nt.div_ceil(64) as u64, "idx_score_cm did not run for {nt} x {nk}"); }
                else { eprintln!("SKIP (cooperative-matrix part): the device has no cooperative matrices or subgroup vote; f32 scores checked"); }
            }
            let got: Vec<f32> = common::down(g, &sb);
            for t in 0..nt {
                for j in 0..=p0 + t {
                    let want: f32 = (0..ih).map(|h| dot(&q[(t * ih + h) * d..][..d], &k[j * d..][..d]).max(0.0) * w[t * ih + h]).sum();
                    assert!((got[t * nk + j] - want).abs() <= 1e-4 * want.abs().max(1.0), "idx_score {ih}x{d} query {t} key {j}: {} vs {want}", got[t * nk + j]);
                }
            }
        }
    }
}

/// Scores, pick and their composition at NemoChonk's shape, 64 queries over 6000 keys, top 2048:
/// - `idx_select` on the scores read back from the card gives exactly the host pick on those same scores (count,
///   positions strictly ascending, the same list);
/// - against the host pick from the host's own f32 scores (`attention_core`) only near ties at the border may swap
///   (the sums run in another order).
#[test]
fn idx_score_picks_match_host() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let (ih, d, nk, nt, top) = (4usize, 128usize, 6000usize, 64usize, 2048usize);
    let p0 = nk - nt;
    let mut s = 53;
    let (q, w) = (rand(nt * ih * d, &mut s, 1.0), rand(nt * ih, &mut s, 0.1));
    let k: Vec<f32> = rand(nk * d, &mut s, 1.0).into_iter().map(r16).collect();
    let (qb, wb, kb, sb) = (common::up(g, &q), common::up(g, &w), common::up(g, &k), g.zeros::<f32>(nt * nk).unwrap());
    let (ib, cb) = (g.zeros::<u32>(nt * top).unwrap(), g.zeros::<i32>(nt).unwrap());
    g.idx_score_f16_keys(qb.addr(), wb.addr(), kb.addr(), sb.addr(), nt, nk, ih, d).unwrap();
    g.idx_select(sb.addr(), ib.addr(), cb.addr(), nt, p0, nk, top, top).unwrap();
    let (sc, idx, cnt): (Vec<f32>, Vec<u32>, Vec<i32>) = (common::down(g, &sb), common::down(g, &ib), common::down(g, &cb));
    let mut diff = 0;
    for t in 0..nt {
        let got = &idx[t * top..(t + 1) * top];
        assert_eq!(cnt[t] as usize, top, "query {t}: count");
        assert!(got.windows(2).all(|p| p[0] < p[1]), "query {t}: positions not strictly ascending");
        assert!(got == &host_pick(&sc[t * nk..t * nk + p0 + t + 1], top)[..], "query {t}: not the host pick on the card's scores");
        let own: Vec<f32> = (0..=p0 + t).map(|j| (0..ih).map(|h| dot(&q[(t * ih + h) * d..][..d], &k[j * d..][..d]).max(0.0) * w[t * ih + h]).sum()).collect();
        let want: std::collections::BTreeSet<u32> = host_pick(&own, top).into_iter().collect();
        diff += got.iter().filter(|j| !want.contains(j)).count();
    }
    eprintln!("idx_score + idx_select: {diff} of {} picked keys differ from the host pick on its own scores", nt * top);
    assert!(diff * 10000 <= nt * top, "{diff} of {} picked keys differ from the host pick", nt * top);
}

/// The cooperative-matrix scores under stress against f64 sums of the same f32 inputs: query values of about 1e-6,
/// 1e-3, 1, 300 and 3e5 (past f16's range: the per-vector scaling brings them in), signed weights of alternating sign and like size (the heads cancel), keys on the f16 grid. The error of a
/// score is measured against the magnitude of its products (sum over heads of |w| times the sum of |q k|), the scale
/// any rounding of them works on; the pick (top 1024 of 3000) against the f64 pick.
#[test]
fn idx_score_cm_stress() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    if !vk.coop_scores() { return eprintln!("SKIP: the device has no cooperative matrices or subgroup vote (idx_score_cm)"); }
    let g: &dyn Backend = &vk;
    let (ih, d, nk, nt, top) = (4usize, 128usize, 3000usize, 64usize, 1024usize);
    let p0 = nk - nt;
    let mut s = 71;
    for scale in [1e-6f32, 1e-3, 1.0, 300.0, 3e5] {
        let q = rand(nt * ih * d, &mut s, scale);
        let w: Vec<f32> = rand(nt * ih, &mut s, 0.1).iter().enumerate().map(|(i, x)| (1.0 + x) * if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let k: Vec<f32> = rand(nk * d, &mut s, 1.0).into_iter().map(r16).collect();
        let (qb, wb, kb, sb) = (common::up(g, &q), common::up(g, &w), common::up(g, &k), g.zeros::<f32>(nt * nk).unwrap());
        let (ib, cb) = (g.zeros::<u32>(nt * top).unwrap(), g.zeros::<i32>(nt).unwrap());
        let runs = cm_runs();
        g.idx_score_f16_keys(qb.addr(), wb.addr(), kb.addr(), sb.addr(), nt, nk, ih, d).unwrap();
        assert!(cm_runs() > runs, "idx_score_cm did not run");
        g.idx_select(sb.addr(), ib.addr(), cb.addr(), nt, p0, nk, top, top).unwrap();
        let (sc, idx): (Vec<f32>, Vec<u32>) = (common::down(g, &sb), common::down(g, &ib));
        let (mut err, mut herr, mut miss) = (0f64, 0f64, 0usize);
        for t in 0..nt {
            let mut exact = vec![0f32; p0 + t + 1];
            for (j, e) in exact.iter_mut().enumerate() {
                let (mut sum, mut mag) = (0f64, 0f64);
                for h in 0..ih {
                    let pr = q[(t * ih + h) * d..][..d].iter().zip(&k[j * d..][..d]).map(|(a, b)| *a as f64 * *b as f64);
                    let (dd, ab) = pr.fold((0f64, 0f64), |(s, m), x| (s + x, m + x.abs()));
                    sum += dd.max(0.0) * w[t * ih + h] as f64;
                    mag += ab * (w[t * ih + h] as f64).abs();
                }
                let host: f32 = (0..ih).map(|h| dot(&q[(t * ih + h) * d..][..d], &k[j * d..][..d]).max(0.0) * w[t * ih + h]).sum();
                if mag > 0.0 { err = err.max((sc[t * nk + j] as f64 - sum).abs() / mag); herr = herr.max((host as f64 - sum).abs() / mag); }
                *e = sum as f32;
            }
            let want: std::collections::BTreeSet<u32> = host_pick(&exact, top).into_iter().collect();
            miss += idx[t * top..(t + 1) * top].iter().filter(|j| !want.contains(j)).count();
        }
        eprintln!("idx_score_cm, query values of {scale:e}: max error {err:.2e} of the products' magnitude (host f32 path {herr:.2e}), {miss} of {} picked keys differ from the f64 pick", nt * top);
        assert!(err < 1e-6, "query values of {scale:e}: error {err:e}");
        assert!(miss * 1000 <= nt * top, "query values of {scale:e}: {miss} picked keys differ");
    }
}

/// `idx_select` at its cutoff, one row each against the host pick: all scores equal; three values only, so the cutoff
/// value fills parts of all nine 1024-key tiles; +0 and -0 exactly at the cutoff (`total_cmp` puts +0 above -0) and
/// with the cutoff inside the +0s; infinities and NaNs of both signs (`total_cmp` order: -NaN below -inf, +NaN above
/// +inf; the scores of the model are NaN only from NaN or infinite inputs).
#[test]
fn idx_select_cutoff_cases() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let top = 2048usize;
    let mut s = 89;
    let mut rows: Vec<(&str, Vec<f32>)> = vec![("all equal", vec![1.0; 5000])];
    rows.push(("three values", rand(9000, &mut s, 1.0).iter().map(|x| (x * 1.49).round()).collect()));
    for (name, pz) in [("+0 / -0 at the cutoff", 1048usize), ("cutoff inside +0", 3000)] {
        let mut r: Vec<f32> = rand(6000, &mut s, 1.0).iter().map(|x| -0.0 * x.signum()).collect();
        let pos: Vec<usize> = (0..6000).filter(|i| i % 5 == 1).take(1000).collect();
        for &i in &pos { r[i] = 1.0 + i as f32; }
        let mut n = 0;
        for (i, x) in r.iter_mut().enumerate() { if !pos.contains(&i) { *x = if n < pz && i % 3 != 0 { n += 1; 0.0 } else { -0.0 }; } }
        rows.push((name, r));
    }
    let mut r = rand(3000, &mut s, 1.0);
    for i in 0..3000 {
        match i % 10 {
            0 | 3 | 6 => r[i] = f32::NEG_INFINITY,
            1 => r[i] = f32::from_bits(0xffc0_0000),
            2 if i % 100 == 2 => r[i] = f32::from_bits(0x7fc0_0000),
            4 if i % 100 == 4 => r[i] = f32::INFINITY,
            5 if i % 100 == 5 => r[i] = f32::from_bits(0x7f80_0001),
            _ => {}
        }
    }
    rows.push(("infinities and NaNs", r));
    for (name, row) in rows {
        let nk = row.len();
        let (sb, ib, cb) = (common::up(g, &row), g.zeros::<u32>(top).unwrap(), g.zeros::<i32>(1).unwrap());
        g.idx_select(sb.addr(), ib.addr(), cb.addr(), 1, nk - 1, nk, top, top).unwrap();
        let (idx, cnt): (Vec<u32>, Vec<i32>) = (common::down(g, &ib), common::down(g, &cb));
        assert_eq!(cnt[0] as usize, top, "{name}: count");
        assert!(idx == host_pick(&row, top), "{name}: not the host pick");
    }
    // Shapes past what the kernel's 32-bit counts hold are refused, not run.
    assert!(g.idx_select(0, 0, 0, 1, 0xffff_fc00, 0xffff_fc01, top, top).is_err(), "a row of 2^32 - 1023 keys was accepted");
    assert!(g.idx_select(0, 0, 0, 1, (1 << 31) - 1, 1 << 31, 1 << 31, 1 << 31).is_err(), "a key count past i32 was accepted");
}

/// `idx_select` against the host path's pick (`attention_core`: the `top` highest scores in `total_cmp` order, ties to
/// the lower position, ascending): rows that see fewer keys than `top` and rows past it, with signed scores, scores
/// on a coarse grid (many ties at the border), signed zeros, and rows of 2.5K and 70K keys.
#[test]
fn idx_select_matches_host() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let mut s = 47;
    for (base, rows, top, grid) in [(2040usize, 20usize, 2048usize, 0f32), (2500, 6, 2048, 64.0), (70000, 3, 2048, 0.0), (70000, 2, 2048, 4.0), (5, 9, 8, 0.0)] {
        let sst = base + rows;
        let mut sc = rand(rows * sst, &mut s, 3.0);
        if grid > 0.0 { sc.iter_mut().for_each(|x| *x = (*x * grid).round() / grid); }
        for (i, x) in sc.iter_mut().enumerate().filter(|(i, _)| i % 97 == 0) { *x = if i % 2 == 0 { 0.0 } else { -0.0 }; }
        let (sb, ib, cb) = (common::up(g, &sc), g.zeros::<u32>(rows * top).unwrap(), g.zeros::<i32>(rows).unwrap());
        g.idx_select(sb.addr(), ib.addr(), cb.addr(), rows, base, sst, top, top).unwrap();
        let (idx, cnt): (Vec<u32>, Vec<i32>) = (common::down(g, &ib), common::down(g, &cb));
        for r in 0..rows {
            let nk = base + r + 1;
            let want: Vec<u32> = if nk <= top { (0..nk as u32).collect() } else {
                let mut v: Vec<(f32, u32)> = sc[r * sst..r * sst + nk].iter().enumerate().map(|(p, &x)| (x, p as u32)).collect();
                v.select_nth_unstable_by(top - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let mut p: Vec<u32> = v[..top].iter().map(|x| x.1).collect();
                p.sort_unstable();
                p
            };
            assert_eq!(cnt[r] as usize, want.len(), "idx_select base {base} row {r}: count");
            assert!(idx[r * top..r * top + want.len()] == want[..], "idx_select base {base} grid {grid} row {r}: other keys");
        }
    }
}

/// `attn_sel` with one K/V head for 16 query heads of 256 (NemoChonk's shape, the wide kernel) over f16 rows and
/// per-query key lists of 40, 17, 1, 33, 16 and 0 keys; also 24 and 32 heads (3 and 4 a warp), the others it takes.
#[test]
fn attn_sel_one_kv_head_matches_host() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let mut s = 41;
    let (hd, nkv, ns) = (256usize, 90usize, 40usize);
    let cnt: Vec<i32> = vec![40, 17, 1, 33, 16, 0];
    let nt = cnt.len();
    for nh in [16usize, 24, 32] {
        let (q, kc, vc) = (rand(nt * nh * hd, &mut s, 1.0), rand(nkv * hd, &mut s, 3.0), rand(nkv * hd, &mut s, 1.0));
        let (kc, vc): (Vec<f32>, Vec<f32>) = (kc.iter().map(|&x| r16(x)).collect(), vc.iter().map(|&x| r16(x)).collect());
        let bits = |v: &[f32]| v.iter().map(|&x| f16::from_f32(x).to_bits()).collect::<Vec<u16>>();
        let idx: Vec<u32> = (0..nt * ns).map(|i| ((i * 37 + i / ns * 11) % nkv) as u32).collect();
        let (qb, kb, vb, ib, cb, ob) = (common::up(g, &q), common::up(g, &bits(&kc)), common::up(g, &bits(&vc)), common::up(g, &idx), common::up(g, &cnt), g.zeros::<f32>(nt * nh * hd).unwrap());
        let scale = 1.0 / (hd as f32).sqrt();
        g.attn_sel(qb.addr(), kb.addr(), vb.addr(), ib.addr(), cb.addr(), ob.addr(), nt, nh, 1, hd, ns, scale).unwrap();
        let got: Vec<f32> = common::down(g, &ob);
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
            assert!(if keys.is_empty() { o.iter().all(|&x| x == 0.0) } else { rel(o, &want) < 1e-5 }, "attn_sel {nh} heads query {t}: rel err {:e}", rel(o, &want));
        }
    }
}

/// `relu_sqr` keeps large inputs finite (tanh of a large argument) and matches the host's clamp, also past the
/// 65535 workgroups one launch can have (the call splits).
#[test]
fn relu_sqr_matches_host() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let vals = [-1e30f32, -5e3, -16.0, -0.5, 0.0, 0.25, 3.0, 16.0, 200.0, 5e3, 1e30, f32::MAX];
    let n = 65535 * 256 + 4099;
    let x: Vec<f32> = (0..n).map(|i| vals[i % vals.len()]).collect();
    let b = common::up(g, &x);
    g.relu_sqr(b.addr(), n, 16.0).unwrap();
    let got: Vec<f32> = common::down(g, &b);
    for (i, (x, y)) in x.iter().zip(&got).enumerate() {
        let want = (16.0 * (x / 16.0).tanh()).max(0.0).powi(2);
        assert!(y.is_finite() && (y - want).abs() <= 1e-4 * want.max(1.0), "relu_sqr({x}) at {i} = {y}, want {want}");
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
