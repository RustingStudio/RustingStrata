//! Metal KV cache formats (f16, q8, q4, q2, turbo4, turbo3, turbo2), independent split K/V pairs,
//! and multi-slot `kv_rows()` (`rms_norm_rope_qk_rows` + `attn_rows`).
#![cfg(target_os = "macos")]

mod common;
#[path = "../src/testutil.rs"]
#[allow(dead_code)]
mod testutil;
use common::{down, up};
use rusting_strata::backend::{att_gqa_min, Backend, ATT_SPLITS};
use rusting_strata::metal::Metal;

fn xs(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect()
}

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

fn hash16(v: &[u16]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for x in v {
        for b in x.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn open_metal(k: &str, v: &str) -> Option<Metal> {
    match Metal::new_with_kv(0, None, Some(k), Some(v)) {
        Ok(m) => Some(m),
        Err(e) if format!("{e:#}").contains("no Metal device") => {
            eprintln!("SKIP: no Metal device: {e:#}");
            None
        }
        Err(e) => panic!("{e:#}"),
    }
}

/// Reference K/V cache FNV-1a hashes for symmetric f16/q8/q4/q2 matching `tests/kv_turbo.rs`.
const LEGACY_CACHE_HASHES: &[(&str, usize, usize, usize, u64, u64)] = &[
    ("f16", 4, 2, 64,  0x78caa2a80cfa10a7, 0x3bcfc21757d78a23),
    ("f16", 4, 2, 128, 0xdfe2171c148e789d, 0x72fae506d01ba632),
    ("f16", 16, 2, 256, 0x68d7d4e7121fbe38, 0xb3e45897fef7ff50),
    ("f16", 8, 8, 128, 0x67e29b12aaed3c94, 0xb9f0dc213da4b775),
    ("q8",  4, 2, 64,  0x07c54db5ed94d112, 0xc0a2ed71a66247cc),
    ("q8",  4, 2, 128, 0x80fdcbf78047e4ec, 0xdf3442477362b960),
    ("q8",  16, 2, 256, 0xff33d70bf833ee97, 0xedb6be75ad286544),
    ("q8",  8, 8, 128, 0x15a5ccf186cb82d9, 0x5c11745ba63b4da5),
    ("q4",  4, 2, 64,  0x447ab262ea711901, 0xfebb164977c324d8),
    ("q4",  4, 2, 128, 0xa6b6fcf0e15d57a8, 0xba27be594dc54f3e),
    ("q4",  16, 2, 256, 0x3dbc191cad296f5f, 0x600b6004f27b4e30),
    ("q4",  8, 8, 128, 0x9571d3e72332fff4, 0xee12b4710fa007d3),
    ("q2",  4, 2, 64,  0xbd0f840e53ce64de, 0xc8e5ccef19e480df),
    ("q2",  4, 2, 128, 0x03eb270888f1d205, 0xbcd33f0e028c0824),
    ("q2",  16, 2, 256, 0x36a62ff1eb5ea0bb, 0x2035cf12e1db2f42),
    ("q2",  8, 8, 128, 0xf1030ecd713b642f, 0x6e9a5fca2f6bd630),
];

fn run_kv_workload(g: &dyn Backend, nh: usize, nkv: usize, hd: usize, t: usize, pos0: usize) -> (Vec<u16>, Vec<u16>, Vec<f32>, Vec<f32>) {
    let n = (pos0 + t) * nkv * hd;
    let k = xs(n);
    let v: Vec<f32> = xs(n + 5)[5..].iter().map(|x| 3.0 * x).collect();
    let q: Vec<f32> = xs(t * nh * hd + 3)[3..].iter().map(|x| 4.0 * x).collect();
    let qg = xs(t * nh * 2 * hd);
    let scale = 1.0 / (hd as f32).sqrt();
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
                     nh, nkv, hd, scale, att_gqa_min(), t, 0, 0).unwrap();
    (down::<u16>(g, &kc), down::<u16>(g, &vc), down::<f32>(g, &dout), down::<f32>(g, &dd))
}

#[test]
fn metal_all_7_kv_formats_and_split_kv() {
    let _lock = common::gpu_lock();
    let (pos0, t) = (5usize, 32usize);

    // 1. Symmetric legacy formats (f16, q8, q4, q2): exact cache byte identity + prefill vs decode consistency.
    let mut f16_ref = std::collections::HashMap::new();
    for mode in ["f16", "q8", "q4", "q2"] {
        let Some(m) = open_metal(mode, mode) else { return };
        for &(ref_mode, nh, nkv, hd, want_kh, want_vh) in LEGACY_CACHE_HASHES.iter().filter(|e| e.0 == mode) {
            let (kc, vc, pf, dec) = run_kv_workload(&m, nh, nkv, hd, t, pos0);
            assert_eq!(hash16(&kc), want_kh, "metal {ref_mode} K cache hash mismatch ({nh},{nkv},{hd})");
            assert_eq!(hash16(&vc), want_vh, "metal {ref_mode} V cache hash mismatch ({nh},{nkv},{hd})");
            let e_pd = rel_l2(&pf, &dec);
            assert!(e_pd < 5e-4, "metal {ref_mode} prefill vs decode ({nh},{nkv},{hd}): {e_pd:.2e}");
            if mode == "f16" {
                f16_ref.insert((nh, nkv, hd), dec);
            } else {
                let ref_dec = &f16_ref[&(nh, nkv, hd)];
                let max_err = match mode { "q8" => 1e-2, "q4" => 0.2, _ => 1.0 };
                let e_ref = rel_l2(&dec, ref_dec);
                assert!(e_ref < max_err, "metal {ref_mode} vs f16 decode ({nh},{nkv},{hd}): {e_ref:.2e}");
            }
        }
    }

    // 2. Symmetric TurboQuant formats (turbo4, turbo3, turbo2) for hd % 128 == 0.
    let turbo_shapes = [(4usize, 2usize, 128usize), (16, 2, 256), (8, 8, 128)];
    for mode in ["turbo4", "turbo3", "turbo2"] {
        let Some(m) = open_metal(mode, mode) else { return };
        for &(nh, nkv, hd) in &turbo_shapes {
            let (_, _, pf, dec) = run_kv_workload(&m, nh, nkv, hd, t, pos0);
            let e_pd = rel_l2(&pf, &dec);
            let e_ref = rel_l2(&dec, &f16_ref[&(nh, nkv, hd)]);
            eprintln!("metal {mode:6} ({nh},{nkv},{hd}): prefill vs decode {e_pd:.2e}, vs f16 {e_ref:.2e}");
            assert!(e_pd < 5e-4, "metal {mode} prefill vs decode ({nh},{nkv},{hd}): {e_pd:.2e}");
            let max_turbo_err = match mode { "turbo4" => 0.10, "turbo3" => 0.20, _ => 0.35 };
            assert!(e_ref < max_turbo_err, "metal {mode} vs f16 decode ({nh},{nkv},{hd}): {e_ref:.2e}");
        }
        // Reject hd == 64 for TurboQuant.
        let g: &dyn Backend = &m;
        let n64 = 64 * 2;
        let dk = up(g, &xs(n64));
        let dv = up(g, &xs(n64));
        let kc = g.zeros::<u16>(g.kv_words(n64, 64).max(16)).unwrap();
        let vc = g.zeros::<u16>(g.kv_words_v(n64, 64).max(16)).unwrap();
        let zero = up(g, &[0i32]);
        assert!(g.kv_store(dk.addr(), dv.addr(), kc.addr(), vc.addr(), n64, 1, zero.addr(), 64).is_err());
    }

    // 3. Independent split K/V pairs.
    let split_pairs = [
        ("q4", "q2"),
        ("q8", "q4"),
        ("turbo4", "f16"),
        ("f16", "turbo4"),
        ("turbo4", "turbo3"),
        ("turbo3", "turbo2"),
        ("q8", "turbo4"),
    ];
    for &(km, vm) in &split_pairs {
        let Some(m) = open_metal(km, vm) else { return };
        let (nh, nkv, hd) = (4, 2, 128);
        let (_, _, pf, dec) = run_kv_workload(&m, nh, nkv, hd, 24, 5);
        let e_pd = rel_l2(&pf, &dec);
        eprintln!("metal split K={km} V={vm}: prefill vs decode {e_pd:.2e}");
        assert!(e_pd < 5e-4, "metal split K={km} V={vm} prefill vs decode: {e_pd:.2e}");
    }

}

#[test]
fn metal_kv_rows_matches_single_slot() {
    let _lock = common::gpu_lock();
    let (nh, nkv, hd) = (8usize, 2usize, 128usize);
    let nt = 4usize;
    let eps = 1e-6f32;
    let n_rot = hd;
    let base = 10000.0f32;
    let scale = 1.0 / (hd as f32).sqrt();
    let ctx = 20usize;
    let slot_pos = [3usize, 7, 1, 12];

    for &(km, vm) in &[("f16", "f16"), ("q8", "q4"), ("turbo4", "turbo3")] {
        let Some(metal) = open_metal(km, vm) else { return };
        let m: &dyn Backend = &metal;
        assert!(m.kv_rows(), "Metal must advertise kv_rows() == true");

        // Allocate 4 independent KV cache slots and pre-fill [0..pos) of each slot.
        let slot_words_k = m.kv_words(ctx * nkv * hd, hd);
        let slot_words_v = m.kv_words_v(ctx * nkv * hd, hd);
        let mut kc_slots = Vec::new();
        let mut vc_slots = Vec::new();
        let mut kc_ref = Vec::new();
        let mut vc_ref = Vec::new();
        for s in 0..nt {
            let p = slot_pos[s];
            let k_hist = xs(p * nkv * hd + s * 17)[s * 17..].to_vec();
            let v_hist = xs(p * nkv * hd + s * 29 + 3)[s * 29 + 3..].to_vec();
            let (dk, dv) = (up(m, &k_hist), up(m, &v_hist));
            let zero = up(m, &[0i32]);
            let kc_b = m.zeros::<u16>(slot_words_k).unwrap();
            let vc_b = m.zeros::<u16>(slot_words_v).unwrap();
            let kc_r = m.zeros::<u16>(slot_words_k).unwrap();
            let vc_r = m.zeros::<u16>(slot_words_v).unwrap();
            m.kv_store(dk.addr(), dv.addr(), kc_b.addr(), vc_b.addr(), nkv * hd, p, zero.addr(), hd).unwrap();
            m.kv_store(dk.addr(), dv.addr(), kc_r.addr(), vc_r.addr(), nkv * hd, p, zero.addr(), hd).unwrap();
            kc_slots.push(kc_b);
            vc_slots.push(vc_b);
            kc_ref.push(kc_r);
            vc_ref.push(vc_r);
        }

        let q_in = xs(nt * nh * hd + 11)[11..].to_vec();
        let k_in = xs(nt * nkv * hd + 23)[23..].to_vec();
        let v_in = xs(nt * nkv * hd + 37)[37..].to_vec();
        let qw = xs(hd + 5)[5..].to_vec();
        let kw = xs(hd + 9)[9..].to_vec();
        let qg = xs(nt * nh * 2 * hd + 13)[13..].to_vec();

        let (dq, dk, dv, dqw, dkw, dqg) = (up(m, &q_in), up(m, &k_in), up(m, &v_in), up(m, &qw), up(m, &kw), up(m, &qg));
        let kvt_host: Vec<u64> = (0..nt).flat_map(|s| [kc_slots[s].addr(), vc_slots[s].addr()]).collect();
        let step_host: Vec<i32> = slot_pos.iter().flat_map(|&p| [p as i32, 0]).collect();
        let dkvt = up(m, &kvt_host);
        let dstep = up(m, &step_host);

        // Batched kv_rows path: rms_norm_rope_qk_rows + attn_rows.
        let dqo_b = m.zeros::<f32>(nt * nh * hd).unwrap();
        let dko_b = m.zeros::<f32>(nt * nkv * hd).unwrap();
        m.rms_norm_rope_qk_rows(
            dq.addr(), hd, dqw.addr(), dqo_b.addr(), nh,
            dk.addr(), dkw.addr(), dko_b.addr(), nkv, hd,
            eps, n_rot, dstep.addr(), base, dv.addr(), dkvt.addr(), nt,
        ).unwrap();
        let splits = 4usize;
        let dout_b = m.zeros::<f32>(nt * nh * hd).unwrap();
        let dpart_b = m.zeros::<f32>(nt * nh * splits * (hd + 2)).unwrap();
        m.attn_rows(
            dqo_b.addr(), dqg.addr(), dout_b.addr(), dpart_b.addr(), dstep.addr(),
            nh, nkv, hd, scale, nt, 0, 0, dkvt.addr(), splits,
        ).unwrap();
        let got_out = down::<f32>(m, &dout_b);

        // Reference single-slot path: rms_norm_rope + rms_norm_rope_kv + attn_decode_gq per slot.
        let mut want_out = vec![0f32; nt * nh * hd];
        let dpart_r = m.zeros::<f32>(nh * ATT_SPLITS * (hd + 2)).unwrap();
        for s in 0..nt {
            let st = up(m, &[slot_pos[s] as i32, 0]);
            let dqo_r = m.zeros::<f32>(nh * hd).unwrap();
            let dko_r = m.zeros::<f32>(nkv * hd).unwrap();
            let dout_r = m.zeros::<f32>(nh * hd).unwrap();
            let qs = dq.addr() + (s * nh * hd * 4) as u64;
            let ks = dk.addr() + (s * nkv * hd * 4) as u64;
            let vs = dv.addr() + (s * nkv * hd * 4) as u64;
            let qgs = dqg.addr() + (s * nh * 2 * hd * 4) as u64;
            m.rms_norm_rope(qs, hd, dqw.addr(), dqo_r.addr(), hd, nh, eps, nh, n_rot, st.addr(), base).unwrap();
            m.rms_norm_rope_kv(ks, hd, dkw.addr(), dko_r.addr(), hd, nkv, eps, nkv, n_rot, st.addr(), base, vs, kc_ref[s].addr(), vc_ref[s].addr()).unwrap();
            m.attn_decode_gq(dqo_r.addr(), kc_ref[s].addr(), vc_ref[s].addr(), qgs, dout_r.addr(), dpart_r.addr(), st.addr(), nh, nkv, hd, scale, 0, 1, 0, 0).unwrap();
            want_out[s * nh * hd..(s + 1) * nh * hd].copy_from_slice(&down::<f32>(m, &dout_r));

            // KV cache bytes written by rms_norm_rope_qk_rows must be bit-identical to rms_norm_rope_kv!
            assert_eq!(down::<u16>(m, &kc_slots[s]), down::<u16>(m, &kc_ref[s]), "K cache mismatch slot {s} ({km}/{vm})");
            assert_eq!(down::<u16>(m, &vc_slots[s]), down::<u16>(m, &vc_ref[s]), "V cache mismatch slot {s} ({km}/{vm})");
        }
        let err = rel_l2(&got_out, &want_out);
        eprintln!("metal kv_rows ({km}/{vm}): rel_l2 vs single-slot = {err:.2e}");
        assert!(err < 1e-5, "metal kv_rows ({km}/{vm}) output mismatch: {err:.2e}");
    }

}

#[test]
fn metal_kv_host_all_parallel_2_matches_single_slot() {
    let _gpu = common::gpu_lock();
    let Some(m_dev) = open_metal("f16", "f16") else { return };
    assert!(m_dev.is_uma(), "Metal must report is_uma() == true");
    let _h = common::EnvVar::set(&_gpu, "STRATA_KV_HOST", "all");

    let dir = std::env::temp_dir().join(format!("strata_metal_kv_host_p2_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_dense.gguf");
    testutil::make_qwen3(&path, 0);
    let g = rusting_strata::gguf::Gguf::open(&path).unwrap();
    let model = rusting_strata::model::Model::load(&g).unwrap();

    let mut gm = rusting_strata::gpu_model::GpuModel::load_slots(&model, Box::new(m_dev), 64, 0, 0, 2).unwrap();

    let p0 = [1u32, 3, 5, 2];
    let p1 = [4u32, 2, 6, 7];

    // Single-slot references in slot 0.
    let mut ref0 = Vec::new();
    gm.use_slot(0);
    gm.reset().unwrap();
    for &t in &p0 { ref0.push(gm.step(t).unwrap()); }

    let mut ref1 = Vec::new();
    gm.use_slot(0);
    gm.reset().unwrap();
    for &t in &p1 { ref1.push(gm.step(t).unwrap()); }

    // Parallel 2 slots via step_rows.
    gm.use_slot(0);
    gm.reset().unwrap();
    gm.use_slot(1);
    gm.reset().unwrap();
    for step in 0..p0.len() {
        let out = gm.step_rows(&[(0, p0[step], true), (1, p1[step], true)]).unwrap();
        let e0 = rel_l2(&out[0].1, &ref0[step]);
        let e1 = rel_l2(&out[1].1, &ref1[step]);
        eprintln!("metal kv-host=all p=2 step {step}: slot0 rel_l2={e0:.2e}, slot1 rel_l2={e1:.2e}");
        assert!(e0 < 1e-5, "slot 0 step {step} mismatch: {e0:.2e}");
        assert!(e1 < 1e-5, "slot 1 step {step} mismatch: {e1:.2e}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
