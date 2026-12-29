//! NemoChonk's down experts with the weights by column against by row on the card: the values, and the time of a decode
//! token's picks. Random experts from far more VRAM than the card caches. Needs 1.8 GB of VRAM.
mod common;
use rusting_strata::backend::{Backend, Buf};
use rusting_strata::quant::GgmlType::MXFP4;

const ROWS: usize = 768;
const COLS: usize = 4096;
const SIZE: usize = ROWS * COLS / 32 * 17;

struct Rng(u64);
impl Rng { fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 } }

fn to_cols(src: &[u8]) -> Vec<u8> {
    let (rb, ng) = (COLS / 32 * 17, COLS / 32);
    let mut out = vec![0u8; src.len()];
    for r in 0..ROWS { for g in 0..ng {
        let (b, o) = (&src[r * rb + g * 17..][..17], (r / 128 * ng + g) * 2176);
        let q = r % 128;
        out[o + q] = b[0];
        for c in 0..32 { let v = if c < 16 { b[1 + c] & 15 } else { b[1 + c - 16] >> 4 }; out[o + 128 + 64 * c + q % 64] |= v << (4 * (q / 64)); }
    } }
    out
}
fn up<T: Copy>(g: &dyn Backend, v: &[T]) -> Buf {
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) };
    let d = g.alloc(b.len().next_multiple_of(256)).unwrap(); g.htod(b, &d, 0).unwrap(); d
}

/// `k` E4M3 rows as `quant_f8` leaves them, `keep` of 1000 columns not zero.
fn sparse(r: &mut Rng, k: usize, keep: u64) -> Vec<u8> {
    (0..k).flat_map(|_| { let mut v = vec![0u8; 2 * COLS]; for c in 0..COLS { if r.next() % 1000 < keep { v[c] = 0x30 + (r.next() % 0x4A) as u8; v[COLS + c] = (r.next() % 0x28) as u8 | ((r.next() as u8) & 0x80); } } v }).collect()
}

#[test]
#[ignore]
fn down_by_column_on_the_card() {
    for (bk, g) in common::backends() { if g.nemo_dev_route_ok() && g.moe_f8_cols_ok() { on(bk, &*g); } }
}

fn on(bk: &str, g: &dyn Backend) {
    println!("{bk}: {}", g.device());
    let mut r = Rng(5);
    let bank = 512usize;
    let kinds: Vec<Vec<u8>> = (0..4).map(|_| { let mut v: Vec<u8> = (0..SIZE).map(|_| r.next() as u8).collect(); for b in v.chunks_mut(17) { b[0] = 105 + b[0] % 20; } v }).collect();
    let cols: Vec<Vec<u8>> = kinds.iter().map(|k| to_cols(k)).collect();
    let fill = |src: &[Vec<u8>]| { let d = g.alloc(bank * SIZE).unwrap(); for i in 0..bank { g.htod(&src[i % 4], &d, i * SIZE).unwrap(); } g.sync().unwrap(); d };
    let (br, bc) = (fill(&kinds), fill(&cols));
    // Up experts are 4096 x 768, the same bytes: the bank by row serves both sides.
    let tab = |b: &Buf| up(g, &(0..bank).flat_map(|i| [br.addr() + (i * SIZE) as u64, b.addr() + (i * SIZE) as u64]).collect::<Vec<_>>());
    let (tr, tc) = (tab(&br), tab(&bc));
    const N: usize = 64;
    let picks = |r: &mut Rng, k: usize| -> Vec<Vec<i32>> { (0..N).map(|_| { let mut v: Vec<i32> = vec![]; while v.len() < k { let e = (r.next() as usize % bank) as i32; if !v.contains(&e) { v.push(e); } } v }).collect() };
    // Median microseconds of one call of each way, the ways in turns, `N` calls a sample on other experts each.
    let time = |ways: &[&dyn Fn(usize)]| -> Vec<f64> {
        let mut t = vec![vec![]; ways.len()];
        for rep in 0..24 { for w in 0..ways.len() {
            let w = (w + rep) % ways.len();
            let t0 = std::time::Instant::now();
            for i in 0..N { ways[w](i); }
            g.sync().unwrap();
            if rep >= 4 { t[w].push(t0.elapsed().as_secs_f64() * 1e6 / N as f64); }
        } }
        t.iter_mut().map(|v| { v.sort_by(f64::total_cmp); v[v.len() / 2] }).collect()
    };
    // A decode token: `k` picks, each with its own activation.
    for (k, keep) in [(4usize, 90u64), (4, 140), (10, 90), (10, 120), (10, 140), (20, 90), (20, 140)] {
        let (q, s) = (up(g, &sparse(&mut r, k, keep)), up(g, &(0..k.max(64)).map(|i| 1.0 / (64 + i) as f32).collect::<Vec<_>>()));
        let (yr, yc) = (g.alloc(4 * k * ROWS).unwrap(), g.alloc(4 * k * ROWS).unwrap());
        let slots = up(g, &vec![0i32; k]);
        let sets: Vec<Buf> = picks(&mut r, k).iter().map(|v| up(g, v)).collect();
        g.sync().unwrap();
        let t = time(&[
            &|i| g.nemo_experts_1_f8_dev(ROWS, COLS, tr.addr(), sets[i].addr(), slots.addr(), k, q.addr(), s.addr(), yr.addr(), 1, false, true, 0.0).unwrap(),
            &|i| g.nemo_down_cols(ROWS, COLS, tc.addr(), sets[i].addr(), slots.addr(), k, q.addr(), s.addr(), yc.addr()).unwrap()]);
        let (a, b): (Vec<f32>, Vec<f32>) = (g.get(&yc, 0, k * ROWS).unwrap(), g.get(&yr, 0, k * ROWS).unwrap());
        let n = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        println!("{bk}: decode, {k} experts, {} % not zero: by row {:.1} us, by column {:.1} us; {n} of {} values differ", keep / 10, t[0], t[1], a.len());
        assert!(n == 0 && b.iter().any(|v| *v != 0.0));
    }
    // The routed experts of one token, 10 picks in VRAM, 88 % of the down inputs zero, against the kernels without E4M3 rows:
    // `gemm` over tiles of one row, which `Dev::relu2_chunk` and `relu2_stream` launch on HIP, and `moe_gemv`.
    const K: usize = 10;
    let (nl, nf) = (ROWS, COLS);
    let f = |g: &dyn Backend, n: usize| g.zeros::<f32>(n).unwrap();
    let x = up(g, &(0..nl).map(|_| (r.next() % 2001) as f32 / 1000.0 - 1.0).collect::<Vec<f32>>());
    let act: Vec<f32> = (0..K * nf).map(|_| if r.next() % 1000 < 120 { (r.next() % 1000 + 60) as f32 / 1000.0 } else { 0.0 }).collect();
    let af = up(g, &act);
    let half = up(g, &act.chunks(2).map(|p| half::f16::from_f32(p[0]).to_bits() as u32 | (half::f16::from_f32(p[1]).to_bits() as u32) << 16).collect::<Vec<u32>>());
    let (qx, qs, qa, qas, yh, yf, ye, sum, scratch) = (g.zeros::<u8>(K * 2 * nl).unwrap(), f(g, K), g.zeros::<u8>(K * 2 * nf).unwrap(), f(g, K), g.zeros::<u32>(K * nf / 2).unwrap(), f(g, K * nf), f(g, K * nl), f(g, nl), f(g, K * nf));
    let (zeros, slots, wh) = (up(g, &[0i32; K]), up(g, &[1i32; K]), up(g, &[0.1f32; K]));
    let (mb, _host) = g.host_mailbox(64).unwrap();
    let ids = picks(&mut r, K);
    let sets: Vec<Buf> = ids.iter().map(|v| up(g, v)).collect();
    let tiles: Vec<Buf> = ids.iter().map(|v| up(g, &v.iter().enumerate().flat_map(|(m, &e)| [br.addr() + (e as usize * SIZE) as u64, m as u64 | 1 << 32]).collect::<Vec<u64>>())).collect();
    let inv = up(g, &(0..K as i32).collect::<Vec<_>>());
    let q_up = || g.quant_f8(x.addr(), nl, false, zeros.addr(), nl, K, qx.addr(), 2 * nl, qs.addr()).unwrap();
    let q_dn = || g.quant_f8(half.addr(), nf, true, 0, nf, K, qa.addr(), 2 * nf, qas.addr()).unwrap();
    let e_up = |i: usize| g.nemo_experts_1_f8_dev(nf, nl, tr.addr(), sets[i].addr(), slots.addr(), K, qx.addr(), qs.addr(), yh.addr(), 0, true, true, 16.0).unwrap();
    let e_row = |i: usize| g.nemo_experts_1_f8_dev(nl, nf, tr.addr(), sets[i].addr(), slots.addr(), K, qa.addr(), qas.addr(), ye.addr(), 1, false, true, 0.0).unwrap();
    let e_col = |i: usize| g.nemo_down_cols(nl, nf, tc.addr(), sets[i].addr(), slots.addr(), K, qa.addr(), qas.addr(), ye.addr()).unwrap();
    let comb = || g.nemo_moe_combine(sum.addr(), ye.addr(), wh.addr(), slots.addr(), mb.addr(), mb.addr() + 128, K, nl, 32, 1, 1, 0, 0, 0.0).unwrap();
    let g_up = |i: usize| g.gemm(MXFP4, nf, nl, tiles[i].addr(), K, x.addr(), nl, 1, zeros.addr(), yf.addr(), nf, 0).unwrap();
    let g_dn = |i: usize| g.gemm(MXFP4, nl, nf, tiles[i].addr(), K, af.addr(), nf, K, 0, ye.addr(), nl, 0).unwrap();
    let v_up = |i: usize| g.moe_gemv(MXFP4, nf, nl, br.addr(), SIZE, sets[i].addr(), K, x.addr(), nl, K, yf.addr(), None, 0).unwrap();
    let v_dn = |i: usize| g.moe_gemv(MXFP4, nl, nf, br.addr(), SIZE, sets[i].addr(), K, af.addr(), nf, 1, ye.addr(), None, 0).unwrap();
    let relu = || g.relu_sqr(scratch.addr(), K * nf, 16.0).unwrap();
    let seq = || g.moe_combine_seq(sum.addr(), ye.addr(), wh.addr(), inv.addr(), K, 0, 0, nl, 1).unwrap();
    // The int8 rows of the device route: the activation fused into the up side, or `relu_sqr` and the quantizer apart.
    let (aq, uq, uf) = (g.zeros::<u8>(K * nf / 32 * 36).unwrap(), g.zeros::<u8>(K * nf / 32 * 36).unwrap(), f(g, K * nf));
    g.quant_xq(af.addr(), nf, nf, K, aq.addr()).unwrap();
    let q8 = |rows: usize, cols: usize, tab: &Buf, i: usize, xg: usize, x: &Buf, xq: bool, y: &Buf, side: u32, act: Option<f32>, col: bool| {
        g.nemo_experts_1_q8_dev(rows, cols, tab.addr(), sets[i].addr(), slots.addr(), K, xg, x.addr(), cols, xq, y.addr(), side, act, col).unwrap()
    };
    let i_up = |i: usize| q8(nf, nl, &tr, i, K, &x, false, &uf, 0, None, false);
    let i_act = |i: usize| q8(nf, nl, &tr, i, K, &x, false, &uq, 0, Some(16.0), false);
    let i_dnf = |i: usize| q8(nl, nf, &tr, i, 1, &af, false, &ye, 1, None, false);
    let i_dn = |i: usize| q8(nl, nf, &tr, i, 1, &aq, true, &ye, 1, None, false);
    let i_col = |i: usize| q8(nl, nf, &tc, i, 1, &aq, true, &ye, 1, None, true);
    if i_up(0) {
        let t = time(&[&|i| { i_up(i); }, &|i| { i_act(i); }, &|_| g.quant_xq(af.addr(), nf, nf, K, uq.addr()).unwrap(), &|i| { i_dnf(i); }, &|i| { i_dn(i); }, &|i| { i_col(i); },
            &|i| { i_up(i); relu(); i_dnf(i); comb(); }, &|i| { i_up(i); relu(); g.quant_xq(af.addr(), nf, nf, K, uq.addr()).unwrap(); i_dn(i); comb(); },
            &|i| { i_act(i); i_dn(i); comb(); }, &|i| { i_act(i); i_col(i); comb(); }]);
        for (w, t) in ["10 up", "10 up, activation and int8 rows fused", "quant_xq, 10 rows of 4096", "10 down, quantized in the blocks", "10 down on int8 rows", "10 down by column on int8 rows",
            "layer: up, relu_sqr, down (floats), combine", "layer: up, relu_sqr, quant_xq, down, combine", "layer: up fused, down, combine", "layer: up fused, down by column, combine"].iter().zip(t) {
            println!("{bk}: int8, {w:<46} {t:8.1} us");
        }
    }
    q_up(); q_dn();
    let ways: [(&str, &dyn Fn(usize)); 14] = [
        ("quant_f8, 10 rows of 768", &|_| q_up()), ("10 up experts", &e_up), ("quant_f8, 10 rows of 4096 halves", &|_| q_dn()),
        ("10 down experts by row", &e_row), ("10 down experts by column", &e_col), ("combine, nothing missed", &|_| comb()),
        ("token, down by row", &|i| { q_up(); e_up(i); q_dn(); e_row(i); comb(); }),
        ("token, down by column", &|i| { q_up(); e_up(i); q_dn(); e_col(i); comb(); }),
        ("gemm up", &g_up), ("gemm down", &g_dn), ("moe_gemv up", &v_up), ("moe_gemv down", &v_dn),
        ("token, gemm (HIP today)", &|i| { g_up(i); relu(); g_dn(i); seq(); }),
        ("token, moe_gemv", &|i| { v_up(i); relu(); v_dn(i); seq(); })];
    let t = time(&ways.map(|w| w.1));
    // The three ways do the same work: their down rows agree to what the int8 rows of `gemm` and `moe_gemv` lose.
    let downs = [&e_row as &dyn Fn(usize), &g_dn, &v_dn].map(|f| { f(3); g.get::<f32>(&ye, 0, K * nl).unwrap() });
    for d in &downs[1..] {
        let e = (d.iter().zip(&downs[0]).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / downs[0].iter().map(|v| (*v as f64).powi(2)).sum::<f64>()).sqrt();
        println!("{bk}: down rows against the E4M3 kernel's: relative error {e:.1e}");
        assert!(e < 2e-2);
    }
    for (w, t) in ways.iter().zip(t) { println!("{bk}: {:<34} {t:8.1} us", w.0); }
}
