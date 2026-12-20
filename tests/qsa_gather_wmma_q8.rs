//! QSA gather prefill on a `--kv q8` cache: `attn_prefill_gather_wmma` (STRATA_QSA_GATHER_WMMA=1) against the scalar
//! fp32 gather and an fp32 CPU reference computed from the same q8 cache words. Its own process, since the kernel
//! module is compiled per KV format and the switch is read at device creation.
mod common;
use rusting_strata::backend::Backend;
use rusting_strata::hip::Gpu;

#[test]
fn qsa_gather_wmma_q8_matches_the_reference() {
    let _gpu = common::gpu_lock();
    unsafe {
        std::env::set_var("STRATA_KV", "q8");
        std::env::set_var("STRATA_KV_Q8", "1");
    }
    let open = |wmma: bool| -> Option<Gpu> {
        unsafe {
            if wmma { std::env::set_var("STRATA_QSA_GATHER_WMMA", "1") } else { std::env::remove_var("STRATA_QSA_GATHER_WMMA") }
        }
        match Gpu::new(0) {
            Ok(g) => Some(g),
            Err(e) if e.chain().any(|c| c.to_string() == "HIP init") => { eprintln!("SKIP: no HIP device: {e:#}"); None }
            Err(e) => panic!("{e:#}"),
        }
    };
    let Some(gw) = open(true) else { unsafe { std::env::remove_var("STRATA_KV"); std::env::remove_var("STRATA_KV_Q8"); } return };
    let gs = open(false).unwrap();
    unsafe {
        std::env::remove_var("STRATA_QSA_GATHER_WMMA");
    }
    assert_eq!((gw.kv_k_mode, gw.kv_v_mode), (1, 1), "the test lays out a q8 cache");
    let (hd, t) = (256usize, 64usize);
    let row_w = hd * 17 / 32;
    for (nh, nkv, step0, gated, qscale) in [(24, 2, 0, false, 1.0f32), (8, 4, 40, true, 1.0), (32, 2, 40, true, 40.0), (16, 4, 0, false, 1.0), (4, 4, 0, false, 1.0)] {
        let scale = 1.0 / (hd as f32).sqrt();
        let mut st = 7u32 + (nh * 131 + step0) as u32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
        let q: Vec<f32> = (0..t * nh * hd).map(|_| qscale * rnd()).collect();
        let qg: Vec<f32> = if gated { (0..t * nh * 2 * hd).map(|_| 4.0 * rnd()).collect() } else { vec![] };
        let rows = (step0 + t) * nkv;
        let mut kc = vec![0u16; rows * row_w];
        let mut vc = vec![0u16; rows * row_w];
        for dst in [&mut kc, &mut vc] {
            for r in 0..rows {
                for b in 0..hd / 32 {
                    dst[r * row_w + hd / 2 + b] = half_q8((rnd().abs() + 0.05) * 0.01);
                    for i in 0..16 {
                        let (lo, hi) = ((rnd() * 25.0) as i8 as u8, (rnd() * 25.0) as i8 as u8);
                        dst[r * row_w + b * 16 + i] = lo as u16 | (hi as u16) << 8;
                    }
                }
            }
        }
        let h2 = |buf: &[u16], r: usize, kh: usize, d: usize| -> f32 {
            let row = (r * nkv + kh) * row_w;
            let sc = half::f16::from_bits(buf[row + hd / 2 + d / 32]).to_f32();
            let w = buf[row + (d / 32) * 16 + ((d % 32) / 2)];
            let qv = if d & 1 == 0 { (w & 0xff) as i8 } else { (w >> 8) as i8 };
            half::f16::from_f32(qv as f32 * sc).to_f32()
        };
        let sst = 1 + step0 + t;
        let mut sel = vec![0i32; t * sst];
        for r in 0..t {
            let p = (step0 + r) as i32;
            if r % 16 == 15 { sel[r * sst] = -1; continue; }
            let cells: Vec<i32> = (0..=p).filter(|c| c % 5 != 2 || *c == p).take(sst - 1).collect();
            sel[r * sst] = cells.len() as i32;
            sel[r * sst + 1..r * sst + 1 + cells.len()].copy_from_slice(&cells);
        }
        let mut cpu = vec![0f32; q.len()];
        for r in 0..t {
            let dense = sel[r * sst] < 0;
            let n = if dense { step0 + r + 1 } else { sel[r * sst] as usize };
            let own: Vec<i32> = (0..=(step0 + r) as i32).collect();
            let cells: &[i32] = if dense { &own } else { &sel[r * sst + 1..r * sst + 1 + n] };
            for h in 0..nh {
                let kh = h / (nh / nkv);
                let qrow = &q[r * nh * hd + h * hd..r * nh * hd + (h + 1) * hd];
                let mut sc = vec![0f32; n];
                for (j, &c) in cells.iter().enumerate() {
                    let mut a = 0f32;
                    for d in 0..hd { a += qrow[d] * h2(&kc, c as usize, kh, d); }
                    sc[j] = a * scale;
                }
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = sc.iter().map(|&s| (s - mx).exp()).collect();
                let den: f32 = e.iter().sum();
                for d in 0..hd {
                    let mut a = 0f32;
                    for (j, &c) in cells.iter().enumerate() { a += e[j] * h2(&vc, c as usize, kh, d); }
                    let gate = if gated { 1.0 / (1.0 + (-qg[r * nh * 2 * hd + h * 2 * hd + hd + d]).exp()) } else { 1.0 };
                    cpu[r * nh * hd + h * hd + d] = a / den * gate;
                }
            }
        }
        let run = |gpu: &Gpu| -> Vec<f32> {
            let g: &dyn Backend = gpu;
            let (gq, gk, gv) = (g.alloc(4 * q.len()).unwrap(), g.alloc(2 * kc.len()).unwrap(), g.alloc(2 * vc.len()).unwrap());
            let (go, gsel) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * sel.len()).unwrap());
            let gs = g.alloc(4).unwrap();
            let gg = g.alloc(4 * qg.len().max(1)).unwrap();
            g.put(&q, &gq, 0).unwrap();
            g.put(&kc, &gk, 0).unwrap();
            g.put(&vc, &gv, 0).unwrap();
            g.put(&sel, &gsel, 0).unwrap();
            g.put(&[step0 as i32], &gs, 0).unwrap();
            if gated { g.put(&qg, &gg, 0).unwrap(); }
            let qga = if gated { gg.addr() } else { 0 };
            g.attn_prefill_gather(gq.addr(), gk.addr(), gv.addr(), qga, go.addr(), gs.addr(), t, nh, nkv, hd, scale, gsel.addr(), sst).unwrap();
            g.sync().unwrap();
            g.get(&go, 0, q.len()).unwrap()
        };
        let scalar = run(&gs);
        let wmma = run(&gw);
        let rel = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let (ss, ws) = (rel(&scalar, &cpu), rel(&wmma, &cpu));
        eprintln!("q8 G {} step {step0} gate {gated} qscale {qscale}: scalar vs reference {ss:e}; wmma q8 vs reference {ws:e}; wmma vs scalar {:e}",
                  nh / nkv, rel(&wmma, &scalar));
        assert!(ss < 1e-4, "q8 scalar gather G {}: {ss}", nh / nkv);
        assert!(ws < 5e-5, "q8 wmma gather G {}: {ws}", nh / nkv);
    }
    unsafe {
        std::env::remove_var("STRATA_KV");
        std::env::remove_var("STRATA_KV_Q8");
    }
}

fn half_q8(f: f32) -> u16 { half::f16::from_f32(f).to_bits() }
