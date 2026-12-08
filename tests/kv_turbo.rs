//! TurboQuant KV on CUDA. Its own process: the kernel module is compiled per KV format.
//!
//! The first test pins the legacy symmetric modes to the exact cache bytes, prefill and decode
//! produced by main at bbd57c2 (FNV-1a over little-endian u16/f32). Every legacy path touched by
//! this PR must stay bit-identical; the TurboQuant and mixed K/V paths are separate opt-in modes.
mod common;
use common::{down, up};
use rusting_strata::backend::Backend;
use rusting_strata::cuda::{ATT_GQA_MIN, ATT_SPLITS, Gpu};

fn xs(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect()
}
fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den.max(1e-30)).sqrt()
}
fn hash32(v: &[f32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for x in v { for b in x.to_bits().to_le_bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } }
    h
}
fn hash16(v: &[u16]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for x in v { for b in x.to_le_bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } }
    h
}
fn set_kv(k: &str, v: &str) {
    unsafe {
        std::env::set_var("STRATA_KV_K", k);
        std::env::set_var("STRATA_KV_V", v);
        std::env::set_var("STRATA_KV", if k == v { k } else { "q4" });
        if k == "q8" || v == "q8" { std::env::set_var("STRATA_KV_Q8", "1"); }
        else { std::env::remove_var("STRATA_KV_Q8"); }
    }
}

/// Cache bytes, prefill output and decode output of f16/q8/q4/q2 for four (nh, nkv, hd) shapes.
/// Each line is `mode nh nkv hd k_hash v_hash prefill_hash decode_hash` from main @ bbd57c2.
const MAIN_REFERENCE: &str = "
f16 4 2 64 78caa2a80cfa10a7 3bcfc21757d78a23 a57ee46c4c639bd3 d4f04a7b0c6df80e
f16 4 2 128 dfe2171c148e789d 72fae506d01ba632 033f81eeb95d8145 86d7f667d304a145
f16 16 2 256 68d7d4e7121fbe38 b3e45897fef7ff50 7911ff6714a6dab2 a6f0fb3a2221aeb1
f16 8 8 128 67e29b12aaed3c94 b9f0dc213da4b775 93f3d16615408ac7 10be884b38eb6e74
q8 4 2 64 07c54db5ed94d112 c0a2ed71a66247cc bae90aa5312fc525 49849c15dfae5f13
q8 4 2 128 80fdcbf78047e4ec df3442477362b960 2e97b83efe2ffa6f f43403b2a477cb12
q8 16 2 256 ff33d70bf833ee97 edb6be75ad286544 03bf49248f78af9c d2eb1f691c815c94
q8 8 8 128 15a5ccf186cb82d9 5c11745ba63b4da5 55d3c2630b1a09ed 7e04804514989de6
q4 4 2 64 447ab262ea711901 febb164977c324d8 25e651f5f048a76d 2d4375e1dc829176
q4 4 2 128 a6b6fcf0e15d57a8 ba27be594dc54f3e 5978942beda784e1 6d2c4003a55f8a07
q4 16 2 256 3dbc191cad296f5f 600b6004f27b4e30 c3f89deea836e994 bf88f3f3afdd6624
q4 8 8 128 9571d3e72332fff4 ee12b4710fa007d3 81309dc3d750f1f6 df16ce6d0771100a
q2 4 2 64 bd0f840e53ce64de c8e5ccef19e480df 417fe5dd5658e90d c2c8598377d823c2
q2 4 2 128 03eb270888f1d205 bcd33f0e028c0824 867f0f6b1e0e8ab6 3ce515d6cf41f37a
q2 16 2 256 36a62ff1eb5ea0bb 2035cf12e1db2f42 e6f84b45cd7effa1 7520251b958cdb93
q2 8 8 128 f1030ecd713b642f 6e9a5fca2f6bd630 88fed7b50798c9ee 8be7f5e03672026e
";

/// The prefill hashes of `MAIN_REFERENCE` on sm_75, whose prefill attention takes other paths than sm_80+'s. Each
/// line is `mode nh nkv hd`, the hash with tensor cores (`=`: main's; only head_dim 256 differs, with its 16-key
/// tiles, `FA_BK_FOR`) and the hash on a GTX 16 card (CUDA-core FMA). Recorded on a T4 and a GTX 1660 SUPER, from
/// main @ e145a23.
const SM75_PREFILL: &str = "
f16 4 2 64 = ab7e9e1abe93a454
f16 4 2 128 = b7d136c5a8aaf0b7
f16 16 2 256 fc1ba1cbf4aa9032 50537c5a0aa498a4
f16 8 8 128 = e67acb4281e31fa1
q8 4 2 64 = b1187f0564da5537
q8 4 2 128 = a5f2afcdf9307e15
q8 16 2 256 2922dae22731dc20 9db3f964a37d2f3b
q8 8 8 128 = 13d02629ba5f8b26
q4 4 2 64 = d7332f3923d3a583
q4 4 2 128 = 6ef54f070793b744
q4 16 2 256 e28c67ba36c4744f 4e0187ce2e7a4968
q4 8 8 128 = 776172e6666a0737
q2 4 2 64 = bbe761eccf0613e9
q2 4 2 128 = a6c8d15411e7744f
q2 16 2 256 8a052ca0a074ea4a 7a68ca51c425a133
q2 8 8 128 = 78591526ce7bba42
";

fn open(k: &str, v: &str) -> Option<Gpu> {
    set_kv(k, v);
    match Gpu::new(0) {
        Ok(g) => Some(g),
        Err(e) if format!("{e}") == "CUDA init" => { eprintln!("SKIP: no CUDA device: {e:#}"); None }
        Err(e) => panic!("{e:#}"),
    }
}

/// One deterministic workload shared by the bit-identity and the TurboQuant checks.
fn run(g: &Gpu, nh: usize, nkv: usize, hd: usize, t: usize, pos0: usize) -> (Vec<u16>, Vec<u16>, Vec<f32>, Vec<f32>) {
    let n = (pos0 + t) * nkv * hd;
    let k = xs(n);
    let v = xs(n + 5)[5..].iter().map(|x| 3.0 * x).collect::<Vec<_>>();
    let q: Vec<f32> = xs(t * nh * hd + 3)[3..].iter().map(|x| 4.0 * x).collect();
    let qg = xs(t * nh * 2 * hd);
    let scale = 1.0 / (hd as f32).sqrt();
    let g: &dyn Backend = g;
    let (kc_n, vc_n) = (g.kv_words(n, hd), g.kv_words_v(n, hd));
    let (dk, dv) = (up(g, &k), up(g, &v));
    let (kc, vc) = (g.zeros::<u16>(kc_n).unwrap(), g.zeros::<u16>(vc_n).unwrap());
    let zero = up(g, &[0i32]);
    g.kv_store(dk.addr(), dv.addr(), kc.addr(), vc.addr(), nkv * hd, pos0 + t, zero.addr(), hd).unwrap();
    let (dq, dg) = (up(g, &q), up(g, &qg));
    let step = up(g, &[pos0 as i32]);
    let dout = g.zeros::<f32>(t * nh * hd).unwrap();
    g.attn_prefill(dq.addr(), kc.addr(), vc.addr(), dg.addr(), dout.addr(), step.addr(), t, nh, nkv, hd, scale).unwrap();
    let steps: Vec<i32> = (0..t).flat_map(|i| [(pos0 + i) as i32, 0]).collect();
    let ds = up(g, &steps);
    let (dd, part) = (g.zeros::<f32>(t * nh * hd).unwrap(), g.zeros::<f32>(t * nh * ATT_SPLITS * (hd + 2)).unwrap());
    g.attn_decode_gq(dq.addr(), kc.addr(), vc.addr(), dg.addr(), dd.addr(), part.addr(), ds.addr(),
                     nh, nkv, hd, scale, ATT_GQA_MIN, t, 0, 0).unwrap();
    (down::<u16>(g, &kc), down::<u16>(g, &vc), down::<f32>(g, &dout), down::<f32>(g, &dd))
}

#[test]
fn turboquant_kv_modes() {
    let _gpu = common::gpu_lock();
    let shapes = [(4, 2, 64), (4, 2, 128), (16, 2, 256), (8, 8, 128)];
    let (t, pos0) = (32, 5);
    let mut card = vec![0, 1];  // the columns of `SM75_PREFILL` this card can be; one has to explain every row
    // 1. Legacy modes: byte-for-byte the same as main. A change to any shared prefill/decode/store path fails here.
    for kv in ["f16", "q8", "q4", "q2"] {
        let Some(g) = open(kv, kv) else { continue };
        let cc = g.ctx.compute_capability().unwrap();
        let sm75: Vec<_> = SM75_PREFILL.lines().filter(|l| l.starts_with(kv)).collect();
        let rows: Vec<_> = MAIN_REFERENCE.lines().filter(|l| l.starts_with(kv)).collect();
        assert_eq!((rows.len(), sm75.len()), (shapes.len(), shapes.len()), "{kv}: a reference row is missing");
        for ((line, alt), (nh, nkv, hd)) in rows.iter().zip(&sm75).zip(shapes) {
            let f: Vec<_> = line.split_whitespace().collect();
            assert_eq!((f[1].parse::<usize>().unwrap(), f[2].parse::<usize>().unwrap(), f[3].parse::<usize>().unwrap()), (nh, nkv, hd));
            let (kc, vc, pf, dec) = run(&g, nh, nkv, hd, t, pos0);
            let got = [hash16(&kc), hash16(&vc), hash32(&pf), hash32(&dec)].map(|h| format!("{h:016x}"));
            for (j, want) in f[4..].iter().enumerate() {
                if j == 2 && cc < (8, 0) {
                    if cc < (7, 5) {
                        // Volta's prefill (m8n8k4) is not recorded: it has to be close to decode, which reads the same rows.
                        assert!(rel_l2(&pf, &dec) < 5e-4, "{kv} nh {nh} nkv {nkv} hd {hd}: prefill vs decode");
                    } else {
                        let cols: Vec<_> = alt.split_whitespace().skip(4).map(|h| if h == "=" { *want } else { h }).collect();
                        card.retain(|&c: &usize| cols[c] == got[j]);
                        assert!(!card.is_empty(), "{kv} nh {nh} nkv {nkv} hd {hd}: prefill {} is not this card's ({cols:?})", got[j]);
                    }
                    continue;
                }
                assert_eq!(got[j], *want, "{kv} nh {nh} nkv {nkv} hd {hd} field {j} differs from main");
            }
        }
    }
    // 2. Turbo4 occupies the same cache as q4 and stays within its own rounding error of f16.
    let Some(g16) = open("f16", "f16") else { return };
    let Some(gq4) = open("q4", "q4") else { return };
    let Some(gt4) = open("turbo4", "turbo4") else { return };
    for &(nh, nkv, hd) in shapes.iter().filter(|&&(_, _, hd)| hd % 128 == 0) {
        let n = (pos0 + t) * nkv * hd;
        assert_eq!(gt4.kv_words(n, hd), gq4.kv_words(n, hd), "turbo4 and q4 must use the same cache size");
        let (_, _, pf16, dec16) = run(&g16, nh, nkv, hd, t, pos0);
        let (_, _, _, dec4) = run(&gq4, nh, nkv, hd, t, pos0);
        let (_, _, pft, dect) = run(&gt4, nh, nkv, hd, t, pos0);
        eprintln!("nh {nh} nkv {nkv} hd {hd}: turbo4 vs f16 decode {:.2e}, prefill {:.2e}, prefill-vs-decode {:.2e}; f16 pf-vs-dec {:.2e}; q4 vs f16 decode {:.2e}",
                  rel_l2(&dect, &dec16), rel_l2(&pft, &pf16), rel_l2(&pft, &dect), rel_l2(&pf16, &dec16), rel_l2(&dec4, &dec16));
        assert!(rel_l2(&pft, &dect) < 5e-4, "turbo4 prefill vs decode nh {nh} nkv {nkv} hd {hd}");
        assert!(rel_l2(&dect, &dec16) < 0.9, "turbo4 decode nh {nh} nkv {nkv} hd {hd}");
        assert!(rel_l2(&pft, &dec16) < 0.9, "turbo4 prefill vs decode nh {nh} nkv {nkv} hd {hd}");
    }
    // 3. Mixed halves are sized independently: only the K half changes when --k changes.
    let Some(gmix) = open("turbo4", "f16") else { return };
    let (n, hd) = (4096, 128);
    assert_eq!((gmix.kv_words(n, hd), gmix.kv_words_v(n, hd)), (gt4.kv_words(n, hd), g16.kv_words(n, hd)));
}

/// Inkling 2 attention at a head width that is not 128: the clip/store path must rotate and normalize K/V
/// just like the Q rotation in attention, or prefill and decode disagree.
fn ink_run(g: &Gpu, hd: usize, nh: usize, nkv: usize, nt: usize, pos0: usize, ring: usize) -> (Vec<f32>, Vec<f32>) {
    let (nr, ext) = (16usize, 8usize);
    let g: &dyn Backend = g;
    let q = xs(nt * nh * hd);
    let r = xs(nt * nh * nr);
    let sink = xs(nt * nh);
    let gate = xs(nt * nh * hd);
    let bias = xs(ext * nr);
    let k_in = xs(nt * nkv * hd);
    let v_in = xs(nt * nkv * hd + 7)[7..].iter().map(|x| 0.5 * x).collect::<Vec<_>>();
    let kc = g.zeros::<u16>(g.kv_words(nkv * hd * ring, hd)).unwrap();
    let vc = g.zeros::<u16>(g.kv_words_v(nkv * hd * ring, hd)).unwrap();
    g.ink_clip_n(up(g, &k_in).addr(), 0, hd, nkv, nt, 8.0, 0.0, 1.0, kc.addr(), pos0, ring, 0, 0.0, 1.0).unwrap();
    g.ink_clip_n(up(g, &v_in).addr(), 0, hd, nkv, nt, 0.0, 1e-6, 1.0, vc.addr(), pos0, ring, 0, 0.0, 1.0).unwrap();
    let (dq, dr, ds, dg, db) = (up(g, &q), up(g, &r), up(g, &sink), up(g, &gate), up(g, &bias));
    let dout_pre = g.zeros::<f32>(nt * nh * hd).unwrap();
    g.ink_attn_prefill(dq.addr(), dr.addr(), ds.addr(), dg.addr(), kc.addr(), vc.addr(), 0, 0, db.addr(),
                       dout_pre.addr(), pos0, nt, nh, nkv, hd, nr, ext, ring, 0).unwrap();
    let dsc = g.zeros::<f32>(nh * ring.div_ceil(64) * (hd + 2)).unwrap();
    let mut want = Vec::with_capacity(nt * nh * hd);
    for tok in 0..nt {
        let at = pos0 + tok;
        let dout1 = g.zeros::<f32>(nh * hd).unwrap();
        g.ink_attn(dq.addr() + (tok * nh * hd * 4) as u64, dr.addr() + (tok * nh * nr * 4) as u64,
                   ds.addr() + (tok * nh * 4) as u64, dg.addr() + (tok * nh * hd * 4) as u64,
                   kc.addr(), vc.addr(), db.addr(), dsc.addr(), dout1.addr(), at + 1, at, nh, nkv, hd, nr, ext).unwrap();
        want.extend_from_slice(&down::<f32>(g, &dout1));
    }
    (down::<f32>(g, &dout_pre), want)
}

#[test]
fn turboquant_ink_clip_hd64() {
    let _gpu = common::gpu_lock();
    let Some(g16) = open("f16", "f16") else { return };
    let Some(gt) = open("turbo4", "turbo4") else { return };
    let (nh, nkv, hd, nt, pos0, ring) = (4usize, 2usize, 64usize, 6usize, 3usize, 16usize);
    let (pf16, dec16) = ink_run(&g16, hd, nh, nkv, nt, pos0, ring);
    assert!(rel_l2(&pf16, &dec16) < 1e-6, "f16 hd 64 prefill vs decode");
    let (pft, dect) = ink_run(&gt, hd, nh, nkv, nt, pos0, ring);
    eprintln!("turbo hd 64: prefill vs decode {:.2e}, vs f16 {:.2e}", rel_l2(&pft, &dect), rel_l2(&pft, &pf16));
    assert!(rel_l2(&pft, &dect) < 5e-4, "turbo hd 64 prefill vs decode");
    assert!(rel_l2(&pft, &pf16) < 0.2, "turbo hd 64 vs f16");
}

/// TurboQuant 3-bit uses a 2-bit code plane plus a sign plane: 25 u16 words per 128 values, against 36 for the
/// 4-bit modes. Prefill and decode still have to agree, and the result stays close to f16.
#[test]
fn turbo3_uses_3_bit_packing() {
    let _gpu = common::gpu_lock();
    let Some(g3) = open("turbo3", "turbo3") else { return };
    let Some(g4) = open("turbo4", "turbo4") else { return };
    let Some(g16) = open("f16", "f16") else { return };
    let (nh, nkv, hd, t, pos0) = (4usize, 2usize, 128usize, 32usize, 5usize);
    let n = (pos0 + t) * nkv * hd;
    assert_eq!(g3.kv_words(n, hd), n * 25 / 128);
    assert_eq!(g4.kv_words(n, hd), n * 9 / 32);
    assert_eq!(g3.kv_words(n, hd) * 36, g4.kv_words(n, hd) * 25, "3-bit must use 25/36 of the 4-bit words");
    let (_, _, pf3, dec3) = run(&g3, nh, nkv, hd, t, pos0);
    let (_, _, _, dec16) = run(&g16, nh, nkv, hd, t, pos0);
    let e = rel_l2(&pf3, &dec3);
    eprintln!("turbo3 prefill vs decode {e:.2e}, vs f16 {:.2e}", rel_l2(&dec3, &dec16));
    assert!(e < 5e-4, "turbo3 prefill vs decode {e}");
    assert!(rel_l2(&dec3, &dec16) < 0.2, "turbo3 decode drifted from f16");
}

fn wht64(x: &mut [f32; 64], inv: bool) {
    use rusting_strata::kv_turbo::{WHT_S1, WHT_S2};
    let (sa, sb) = if inv { (&WHT_S2, &WHT_S1) } else { (&WHT_S1, &WHT_S2) };
    for i in 0..64 { x[i] *= sa[i]; }
    let mut h = 1;
    while h < 64 {
        let mut i = 0;
        while i < 64 {
            for j in i..i + h {
                let (a, b) = (x[j], x[j + h]);
                x[j] = a + b;
                x[j + h] = a - b;
            }
            i += 2 * h;
        }
        h *= 2;
    }
    for i in 0..64 { x[i] *= 0.125 * sb[i]; }
}

/// CUDA turbo3 at head width 64: buffer size is 13 u16 words (26 B) per 64-value row, packed codes/signs match
/// `kv_turbo::quantize3`, `kv_turbo::dequantize3` reconstructs the input, and Inkling 2 attention matches f16.
#[test]
fn turbo3_hd64_matches_cpu_quantize3() {
    use rusting_strata::kv_turbo::{CENTROIDS3, dequantize3, quantize3};
    let _gpu = common::gpu_lock();
    let Some(g3) = open("turbo3", "turbo3") else { return };
    let Some(g16) = open("f16", "f16") else { return };
    let (nh, nkv, hd, nt, pos0, ring) = (4usize, 2usize, 64usize, 8usize, 3usize, 8usize);
    assert_eq!(g3.kv_words(nkv * hd * ring, hd), nkv * ring * 13);

    // Fill every row of the ring buffer (pos0=3, nt=8, ring=8) and verify each 26-byte row against quantize3/dequantize3.
    let g: &dyn Backend = &g3;
    let k_in = xs(nt * nkv * hd);
    let kc = g.zeros::<u16>(g.kv_words(nkv * hd * ring, hd)).unwrap();
    g.ink_clip_n(up(g, &k_in).addr(), 0, hd, nkv, nt, 1e6, 0.0, 1.0, kc.addr(), pos0, ring, 0, 0.0, 1.0).unwrap();
    let raw_words = down::<u16>(g, &kc);
    let raw_bytes: Vec<u8> = raw_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(raw_bytes.len(), nkv * ring * 26);

    for tok in 0..nt {
        let dst_pos = (pos0 + tok) % ring;
        for h in 0..nkv {
            let src = &k_in[(tok * nkv + h) * hd..][..hd];
            let mut rot = [0f32; 64];
            rot.copy_from_slice(src);
            wht64(&mut rot, false);
            let l2 = src.iter().map(|v| v * v).sum::<f32>().sqrt();
            let mut rot128 = [0f32; 128];
            rot128[..64].copy_from_slice(&rot);
            let (want_qs, want_signs, _) = quantize3(&rot128, l2 * 2f32.sqrt());

            let row_off = (dst_pos * nkv + h) * 26;
            let row = &raw_bytes[row_off..row_off + 26];
            assert_eq!(&row[..16], &want_qs[..16], "tok {tok} head {h} 2-bit codes mismatch quantize3");
            assert_eq!(&row[16..24], &want_signs[..8], "tok {tok} head {h} sign bits mismatch quantize3");

            let gpu_norm = half::f16::from_le_bytes([row[24], row[25]]).to_f32();
            let mut recon2 = 0f32;
            for i in 0..64 {
                let q = ((row[i / 4] >> (2 * (i % 4))) & 3) | (((row[16 + i / 8] >> (i % 8)) & 1) << 2);
                recon2 += CENTROIDS3[q as usize] * CENTROIDS3[q as usize];
            }
            let want_norm = l2 / recon2.sqrt().max(1e-6);
            assert!((gpu_norm - want_norm).abs() <= want_norm * 2e-3 + 1e-4,
                    "tok {tok} head {h} norm {gpu_norm} vs {want_norm}");

            let mut qs128 = [0u8; 32];
            let mut signs128 = [0u8; 16];
            qs128[..16].copy_from_slice(&row[..16]);
            signs128[..8].copy_from_slice(&row[16..24]);
            let deq = dequantize3(&qs128, &signs128, gpu_norm);
            let mut back = [0f32; 64];
            back.copy_from_slice(&deq[..64]);
            wht64(&mut back, true);
            let err = rel_l2(&back, src);
            assert!(err < 0.25, "tok {tok} head {h} dequantize3 round-trip rel_l2 {err}");
        }
    }

    let (pf16, _) = ink_run(&g16, hd, nh, nkv, 6, 3, 16);
    let (pf3, dec3) = ink_run(&g3, hd, nh, nkv, 6, 3, 16);
    eprintln!("turbo3 hd64: prefill vs decode {:.2e}, vs f16 {:.2e}", rel_l2(&pf3, &dec3), rel_l2(&pf3, &pf16));
    assert!(rel_l2(&pf3, &dec3) < 5e-4, "turbo3 hd64 prefill vs decode");
    assert!(rel_l2(&pf3, &pf16) < 0.25, "turbo3 hd64 vs f16");
}
