//! The kernels of a NemoChonk decode token whose routed experts are chosen on the card (`Backend::nemo_dev_route_ok`): the
//! E4M3 rows, the route, the experts by row and by column, the combine and its mailbox. The experts and the rows are
//! compared bit for bit with references written from the kernels' definition, lane by lane.
mod common;
use common::{down, up};
use half::f16;
use rusting_strata::backend::{Backend, Buf};
use rusting_strata::quant::{GgmlType::MXFP4, f8_e4m3_to_f32};
use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 }
    fn f(&mut self) -> f32 { (self.next() % 2_000_001) as f32 / 1e6 - 1.0 }
}

/// The backends with the kernels under test.
fn cards() -> Vec<(&'static str, Box<dyn Backend>)> { common::backends().into_iter().filter(|(_, g)| g.nemo_dev_route_ok()).collect() }

// ---- quant_f8 ----

/// The nearest E4M3 code of |v| < 464 by search over all codes, a tie to the even one.
fn e4m3_ref(v: f32) -> u8 {
    let a = v.abs() as f64;
    let mut best = (f64::INFINITY, 0u8);
    for c in 0..0x7Fu8 {
        let d = (f8_e4m3_to_f32(c) as f64 - a).abs();
        if d < best.0 || d == best.0 && c % 2 == 0 { best = (d, c); }
    }
    best.1 | if v.is_sign_negative() { 0x80 } else { 0 }
}
/// hi row, lo row and the scale of one row of finite values whose largest is a normal float.
fn quant_ref(x: &[f32]) -> (Vec<u8>, f32) {
    let m = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let k = if m > 0.0 { (8 - ((m.to_bits() >> 23) as i32 - 126)).clamp(-120, 120) } else { 0 };
    let f = 2f32.powi(k);
    let hi: Vec<u8> = x.iter().map(|v| e4m3_ref(v * f)).collect();
    let lo: Vec<u8> = x.iter().zip(&hi).map(|(v, &h)| e4m3_ref(v * f - f8_e4m3_to_f32(h & 0x7F).copysign(*v))).collect();  // code 0x80 is -0
    ([hi, lo].concat(), 2f32.powi(-k))
}

#[test]
fn quant_f8_rounds_to_nearest_even() {
    const COLS: usize = 768;
    let mut r = Rng(11);
    let mut rows: Vec<Vec<f32>> = vec![];
    for e in [-100, -30, -8, 0, 3, 12, 60, 120] { rows.push((0..COLS).map(|_| r.f() * 2f32.powi(e)).collect()); }
    // Magnitudes over many binades, so that the low codes and the subnormal ones are used.
    for _ in 0..4 { rows.push((0..COLS).map(|_| r.f() * 2f32.powi(-((r.next() % 24) as i32))).collect()); }
    // Every midpoint of two codes and the floats beside it, both signs; 255 keeps the scale at one.
    let mut t = vec![255f32];
    for c in 0..0x78u8 {
        let mid = (f8_e4m3_to_f32(c) + f8_e4m3_to_f32(c + 1)) / 2.0;
        for v in [mid, f32::from_bits(mid.to_bits() - 1), f32::from_bits(mid.to_bits() + 1)] { t.extend([v, -v]); }
    }
    t.resize(COLS, 0.0);
    rows.push(t);
    rows.push((0..COLS).map(|i| if i % 2 == 0 { 0.0 } else { -0.0 }).collect());
    rows.push((0..COLS).map(|i| if i == 700 { -3.0 } else { 0.0 }).collect());
    let finite = rows.len();
    // Rows outside the reference: only the backends against each other (after a reversed `idx` the first three).
    rows.push((0..COLS).map(|i| f32::from_bits(1 + i as u32 * 9973)).collect());
    rows.push((0..COLS).map(|i| if i == 5 { f32::INFINITY } else { i as f32 - 300.0 }).collect());
    rows.push((0..COLS).map(|i| if i == 5 { f32::NAN } else { i as f32 - 300.0 }).collect());
    let n = rows.len();
    let flat = rows.concat();
    let half: Vec<f16> = rows[..finite].iter().flatten().map(|&v| f16::from_f32(v.clamp(-60000.0, 60000.0))).collect();
    // Output row i from input row idx[i].
    let idx: Vec<i32> = (0..n as i32).rev().collect();
    let mut seen: Vec<(&str, Vec<u8>, Vec<f32>)> = vec![];
    for (bk, g) in common::backends() {
        if bk != "hip" && !g.moe_f8_ok() { eprintln!("SKIP: {bk}: no quant_f8"); continue; }
        let g = &*g;
        let (x, ix, q, s) = (up(g, &flat), up(g, &idx), g.zeros::<u8>(n * 2 * COLS).unwrap(), g.zeros::<f32>(n).unwrap());
        g.quant_f8(x.addr(), COLS, false, ix.addr(), COLS, n, q.addr(), 2 * COLS, s.addr()).unwrap();
        let (qv, sv): (Vec<u8>, Vec<f32>) = (down(g, &q), down(g, &s));
        for i in 0..n {
            let from = idx[i] as usize;
            if from >= finite { continue; }
            let (wq, ws) = quant_ref(&rows[from]);
            assert_eq!(sv[i].to_bits(), ws.to_bits(), "{bk}: scale of row {from}");
            let got = &qv[i * 2 * COLS..][..2 * COLS];
            let bad: Vec<_> = (0..2 * COLS).filter(|&c| got[c] != wq[c]).map(|c| (c, rows[from][c % COLS], got[c], wq[c])).take(5).collect();
            assert!(bad.is_empty(), "{bk}: row {from}: (byte, x, got, want) {bad:x?}");
        }
        // Halves, without an index.
        let (xh, qh, sh) = (g.alloc(2 * half.len()).unwrap(), g.zeros::<u8>(finite * 2 * COLS).unwrap(), g.zeros::<f32>(finite).unwrap());
        g.htod(unsafe { std::slice::from_raw_parts(half.as_ptr().cast(), 2 * half.len()) }, &xh, 0).unwrap();
        g.quant_f8(xh.addr(), COLS, true, 0, COLS, finite, qh.addr(), 2 * COLS, sh.addr()).unwrap();
        let (qv2, sv2): (Vec<u8>, Vec<f32>) = (down(g, &qh), down(g, &sh));
        for i in 0..finite {
            let row: Vec<f32> = half[i * COLS..][..COLS].iter().map(|h| h.to_f32()).collect();
            let (wq, ws) = quant_ref(&row);
            assert!(sv2[i] == ws && qv2[i * 2 * COLS..][..2 * COLS] == wq[..], "{bk}: halves, row {i}");
        }
        seen.push((bk, qv, sv));
    }
    for w in seen.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        for (i, what) in [(0, "NaN"), (1, "infinity"), (2, "subnormals")] {
            let (ra, rb) = (&a.1[i * 2 * COLS..][..2 * COLS], &b.1[i * 2 * COLS..][..2 * COLS]);
            // Which of the two NaN codes comes out is the device's own (the experts read both as zero).
            let nan = (0..2 * COLS).filter(|&c| ra[c] != rb[c] && ra[c] & 0x7F == 0x7F && rb[c] & 0x7F == 0x7F).count();
            let off = (0..2 * COLS).filter(|&c| ra[c] != rb[c]).count() - nan;
            println!("{} against {}, row with {what}: {nan} NaN codes of the other sign, {off} other differences", a.0, b.0);
            assert!(off == 0 && a.2[i].to_bits() == b.2[i].to_bits(), "{} and {} differ on a row with {what}", a.0, b.0);
        }
        let from = 3 * 2 * COLS;
        assert!(a.1[from..] == b.1[from..] && a.2[3..] == b.2[3..], "{} and {} differ on finite rows", a.0, b.0);
    }
}

// ---- the experts ----

/// Random MXFP4 rows, the scale bytes of each block around one.
fn weights(r: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    let mut v: Vec<u8> = (0..rows * cols / 32 * 17).map(|_| r.next() as u8).collect();
    for b in v.chunks_mut(17) { b[0] = 100 + b[0] % 40; }
    v
}
/// The rows of `w` stored by column (`cpu_moe::mxfp4_cols`), from the definition of the layout.
fn to_cols(w: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let (rb, ng) = (cols / 32 * 17, cols / 32);
    let mut out = vec![0u8; w.len()];
    for r in 0..rows { for g in 0..ng {
        let (b, o, q) = (&w[r * rb + g * 17..][..17], (r / 128 * ng + g) * 2176, r % 128);
        out[o + q] = b[0];
        for c in 0..32 { let v = if c < 16 { b[1 + c] & 15 } else { b[1 + c - 16] >> 4 }; out[o + 128 + 64 * c + q % 64] |= v << (4 * (q / 64)); }
    } }
    out
}
/// An E4M3 row as `quant_f8` leaves it: hi and lo codes, `keep` of 1000 columns not zero; every code turns up, NaNs too.
fn e4m3_row(r: &mut Rng, cols: usize, keep: u64) -> Vec<u8> {
    let mut v = vec![0u8; 2 * cols];
    for c in 0..cols { if r.next() % 1000 < keep { v[c] = r.next() as u8; v[cols + c] = r.next() as u8; } }
    v
}
fn code(b: &[u8], c: usize) -> f32 {
    const V: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let n = if c < 16 { b[1 + c] & 15 } else { b[1 + c - 16] >> 4 };
    if n & 8 != 0 { -V[(n & 7) as usize] } else { V[n as usize] }
}
/// The lanes' sum in the order of `warp_sum`.
fn butterfly(mut v: [f32; 32]) -> f32 {
    for o in [16, 8, 4, 2, 1] { let w = v; for i in 0..32 { v[i] = w[i] + w[i ^ o]; } }
    v[0]
}
fn down_split(rows: usize, cols: usize, k: usize) -> usize {
    let mut split = 1;
    while split < 8 && (rows / 4) * split * k < 4096 && cols / 32 >= 8 * split { split *= 2; }
    split
}
/// `nemo_experts_1_f8_dev` before the activation: one matrix by row, an E4M3 row and its scale.
fn dev_ref(w: &[u8], rows: usize, cols: usize, x: &[u8], s: f32, split: usize) -> Vec<f32> {
    let xv: Vec<f32> = (0..cols).map(|c| f8_e4m3_to_f32(x[c]) / 256.0 + f8_e4m3_to_f32(x[cols + c]) / 256.0).collect();
    let nb = cols / 32;
    (0..rows).map(|r| {
        let mut v = 0f32;
        for part in 0..split {
            let mut acc = [0f32; 32];
            for (lane, a) in acc.iter_mut().enumerate() {
                for cb in (part * 8 + lane / 4..nb).step_by(8 * split) {
                    let b = &w[(r * nb + cb) * 17..][..17];
                    let mut t = 0f32;
                    for c in [0, 2, 1, 3, 16, 18, 17, 19] { let c = c + 4 * (lane % 4); t = (code(b, c) / 16384.0).mul_add(xv[32 * cb + c], t); }
                    *a = t.mul_add(2f32.powi(b[0] as i32 - 128), *a);
                }
            }
            v += butterfly(acc);
        }
        v * (s * 8388608.0)
    }).collect()
}
/// `nemo_experts_1_f8` before the activation.
fn tab_ref(w: &[u8], rows: usize, cols: usize, x: &[u8], s: f32) -> Vec<f32> {
    let nb = cols / 32;
    (0..rows).map(|r| butterfly(std::array::from_fn(|lane| (0..nb).fold(0f32, |a, cb| {
        let (b, c) = (&w[(r * nb + cb) * 17..][..17], 32 * cb + lane);
        (2.0 * code(b, lane) * 2f32.powi(b[0] as i32 - 128)).mul_add(f8_e4m3_to_f32(x[c]) + f8_e4m3_to_f32(x[cols + c]), a)
    }))) * s).collect()
}
/// The clamped squared ReLU as a half, rounded toward zero (RADV's packHalf2x16, which the HIP kernels follow).
fn act_ref(v: f32, lim: f32) -> f16 {
    let v = if lim > 0.0 { lim * (v / lim).tanh() } else { v }.max(0.0);
    let h = f16::from_f32(v * v);
    if h.to_f32() > v * v { f16::from_bits(h.to_bits() - 1) } else { h }
}
fn fnv(v: &[u32]) -> u64 { v.iter().fold(0xcbf29ce484222325, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3)) }
fn same(what: &str, got: &[f32], want: &[f32]) {
    let bad = got.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert!(bad == 0 && got.len() == want.len() && want.iter().any(|v| *v != 0.0), "{what}: {bad} of {} values differ", want.len());
}

/// Both address tables, a shape a side, against the references: without the activation and with an unclamped one bit for
/// bit; the clamp's tanh is the device's own, one step of the half allowed.
#[test]
fn experts_match_the_reference() {
    for (bk, g) in cards() {
        let g = &*g;
        for (rows, cols, k, side) in [(4096usize, 768usize, 10usize, 0usize), (768, 4096, 10, 1), (768, 4096, 1, 1), (128, 256, 3, 1), (264, 64, 4, 0), (768, 4096, 20, 1)] {
            let mut r = Rng(rows as u64 * 31 + k as u64);
            let ne = k + 3;
            let ws: Vec<Vec<u8>> = (0..ne).map(|_| weights(&mut r, rows, cols)).collect();
            let bufs: Vec<Buf> = ws.iter().map(|w| up(g, w)).collect();
            let tab: Vec<u64> = bufs.iter().flat_map(|b| if side == 0 { [b.addr(), 0] } else { [0, b.addr()] }).collect();
            let ids: Vec<i32> = (0..k).map(|j| ((j * 5 + 2) % ne) as i32).collect();
            // One pick runs on the CPU: its row stays as it was.
            let slots: Vec<i32> = (0..k).map(|j| if k > 1 && j == 1 { -1 } else { 1 }).collect();
            let xs: Vec<Vec<u8>> = (0..k).map(|j| e4m3_row(&mut r, cols, if j % 2 == 0 { 1000 } else { 120 })).collect();
            let sc: Vec<f32> = (0..k).map(|j| 2f32.powi(j as i32 % 7 - 9)).collect();
            let (tb, ib, sb, xb, scb) = (up(g, &tab), up(g, &ids), up(g, &slots), up(g, &xs.concat()), up(g, &sc));
            let split = down_split(rows, cols, k);
            for per_slot in [true, false] {
                let want: Vec<Vec<f32>> = (0..k).map(|j| { let x = if per_slot { j } else { 0 }; dev_ref(&ws[ids[j] as usize], rows, cols, &xs[x], sc[x], split) }).collect();
                let y = up(g, &vec![7f32; k * rows]);
                g.nemo_experts_1_f8_dev(rows, cols, tb.addr(), ib.addr(), sb.addr(), k, xb.addr(), scb.addr(), y.addr(), side as u32, false, per_slot, 0.0).unwrap();
                let got: Vec<f32> = down(g, &y);
                for j in 0..k {
                    let o = &got[j * rows..][..rows];
                    if slots[j] < 0 { assert!(o.iter().all(|v| *v == 7.0), "{bk}: a CPU pick was written"); continue; }
                    same(&format!("{bk}: {rows} x {cols}, pick {j} of {k}, split {split}, per slot {per_slot}"), o, &want[j]);
                }
                for lim in [0f32, 16.0] {
                    let h = up(g, &vec![0u32; k * rows / 2]);
                    g.nemo_experts_1_f8_dev(rows, cols, tb.addr(), ib.addr(), sb.addr(), k, xb.addr(), scb.addr(), h.addr(), side as u32, true, per_slot, lim).unwrap();
                    let got: Vec<u32> = down(g, &h);
                    let (mut off, mut bent) = (0, 0);
                    for j in (0..k).filter(|&j| slots[j] >= 0) { for i in 0..rows {
                        let at = j * rows + i;
                        let d = ((got[at / 2] >> (16 * (at % 2))) as u16 as i32 - act_ref(want[j][i], lim).to_bits() as i32).abs();
                        off += (d != 0) as usize;
                        bent += (want[j][i] > 1.0 && want[j][i] < 48.0) as usize;
                        assert!(d <= (lim > 0.0) as i32, "{bk}: activation, lim {lim}, pick {j}, row {i}: {d} steps");
                    } }
                    if lim > 0.0 { println!("{bk}: {rows} x {cols}: {off} of {} clamped halves one step off, {bent} on the bend of the clamp, hash {:016x}", k * rows, fnv(&got)); }
                }
                // The address list without the picks.
                let list: Vec<u64> = ids.iter().map(|&e| bufs[e as usize].addr()).collect();
                let lb = up(g, &list);
                g.nemo_experts_1_f8(rows, cols, lb.addr(), k, xb.addr(), scb.addr(), y.addr(), false, per_slot, 0.0).unwrap();
                let want: Vec<f32> = (0..k).flat_map(|j| { let x = if per_slot { j } else { 0 }; tab_ref(&ws[ids[j] as usize], rows, cols, &xs[x], sc[x]) }).collect();
                same(&format!("{bk}: address list, {rows} x {cols}, per slot {per_slot}"), &down::<f32>(g, &y), &want);
            }
        }
    }
}

/// Weights by column give the bits of the same weights by row, whatever part of x is zero.
#[test]
fn down_by_column_gives_the_bits_of_the_rows() {
    for (bk, g) in cards() {
        if !g.moe_f8_cols_ok() { continue; }
        let g = &*g;
        for (rows, cols, k) in [(768usize, 4096usize, 10usize), (768, 4096, 2), (768, 4096, 20), (128, 256, 5), (256, 1024, 7)] {
            let mut r = Rng(cols as u64 + k as u64);
            let ws: Vec<Vec<u8>> = (0..k).map(|_| weights(&mut r, rows, cols)).collect();
            let bufs: Vec<Buf> = ws.iter().map(|w| up(g, &to_cols(w, rows, cols))).collect();
            let tb = up(g, &bufs.iter().flat_map(|b| [0, b.addr()]).collect::<Vec<u64>>());
            let ids: Vec<i32> = (0..k as i32).rev().collect();
            let slots: Vec<i32> = (0..k).map(|j| if j == 1 { -1 } else { 1 }).collect();
            for keep in [0u64, 2, 120, 500, 1000] {
                let xs: Vec<Vec<u8>> = (0..k).map(|_| e4m3_row(&mut r, cols, keep)).collect();
                let sc: Vec<f32> = (0..k).map(|j| 1.0 / (64 + j) as f32).collect();
                let y = up(g, &vec![7f32; k * rows]);
                let (ib, sb, xb, scb) = (up(g, &ids), up(g, &slots), up(g, &xs.concat()), up(g, &sc));
                g.nemo_down_cols(rows, cols, tb.addr(), ib.addr(), sb.addr(), k, xb.addr(), scb.addr(), y.addr()).unwrap();
                let got: Vec<f32> = down(g, &y);
                for j in 0..k {
                    let want = if slots[j] < 0 { vec![7f32; rows] } else { dev_ref(&ws[ids[j] as usize], rows, cols, &xs[j], sc[j], down_split(rows, cols, k)) };
                    let bad = got[j * rows..][..rows].iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    assert!(bad == 0, "{bk}: {rows} x {cols}, {k} picks, {keep} of 1000 not zero, pick {j}: {bad} rows differ");
                }
            }
        }
    }
}

// ---- the experts on int8 rows ----

/// `nemo_experts_1_q8_dev`: the bits of `moe_gemv` on the same experts at base + stride, with the activation those of
/// `relu_sqr` and `quant_xq` after it; the weights by column within float order of the rows; the host's exact product
/// within what int8 rows lose.
#[test]
fn int8_experts_match_moe_gemv() {
    for (bk, g) in cards() {
        let g = &*g;
        for (nf, nl, picks, toks) in [(4096usize, 768usize, 10usize, 1usize), (4096, 768, 10, 2), (4096, 768, 3, 1), (1024, 256, 4, 2), (256, 128, 4, 1)] {
            let mut r = Rng(nf as u64 + picks as u64 * 7 + toks as u64);
            let (k, ne) = (picks * toks, picks + 3);
            // Up nf x nl and down nl x nf of an expert, a bank a side, the downs by column in a third.
            let (uw, dw): (Vec<_>, Vec<_>) = (0..ne).map(|_| (weights(&mut r, nf, nl), weights(&mut r, nl, nf))).unzip();
            let size = nf * nl / 32 * 17;
            let (ub, db, cb) = (up(g, &uw.concat()), up(g, &dw.concat()), up(g, &dw.iter().flat_map(|w| to_cols(w, nl, nf)).collect::<Vec<u8>>()));
            let tab = |d: &Buf| up(g, &(0..ne).flat_map(|e| [ub.addr() + (e * size) as u64, d.addr() + (e * size) as u64]).collect::<Vec<u64>>());
            let (tr, tc) = (tab(&db), tab(&cb));
            let ids: Vec<i32> = (0..k).map(|j| ((j * 5 + 2) % ne) as i32).collect();
            let slots: Vec<i32> = (0..k).map(|j| if j == 1 { -1 } else { 1 }).collect();
            // moe_gemv skips on the id.
            let gids: Vec<i32> = ids.iter().zip(&slots).map(|(&e, &s)| if s < 0 { -1 } else { e }).collect();
            let (ib, sb, gb) = (up(g, &ids), up(g, &slots), up(g, &gids));
            let xv: Vec<f32> = (0..toks * nl).map(|_| r.f() * 0.01).collect();
            let x = up(g, &xv);
            let sevens = |n: usize| up(g, &vec![7f32; n]);
            let bits = |b: &Buf| -> Vec<u32> { down(g, b) };
            let on = |rows: usize, y: &[f32], j: usize| y[j * rows..][..rows].to_vec();
            // Relative error of the picks on the card against W x in f64.
            let err = |w: &[Vec<u8>], rows: usize, cols: usize, xs: &dyn Fn(usize) -> Vec<f32>, y: &[f32]| {
                let (mut d, mut n) = (0f64, 0f64);
                for j in (0..k).filter(|&j| slots[j] >= 0) {
                    let (w, x) = (&w[ids[j] as usize], xs(j));
                    for (i, &got) in on(rows, y, j).iter().enumerate() {
                        let mut v = 0f64;
                        for b in 0..cols / 32 { let q = &w[(i * (cols / 32) + b) * 17..][..17]; for c in 0..32 { v += code(q, c) as f64 * 2f64.powi(q[0] as i32 - 127) * x[32 * b + c] as f64; } }
                        d += (v - got as f64).powi(2); n += v * v;
                    }
                }
                (d / n).sqrt()
            };
            // Up, floats out.
            let (a, b) = (sevens(k * nf), sevens(k * nf));
            assert!(g.nemo_experts_1_q8_dev(nf, nl, tr.addr(), ib.addr(), sb.addr(), k, picks, x.addr(), nl, false, a.addr(), 0, None, false).unwrap());
            g.moe_gemv(MXFP4, nf, nl, ub.addr(), size, gb.addr(), k, x.addr(), nl, picks, b.addr(), None, 0).unwrap();
            assert!(bits(&a) == bits(&b), "{bk}: up, {nf} x {nl}, {k} picks");
            let ua: Vec<f32> = down(g, &a);
            assert!(on(nf, &ua, 1).iter().all(|v| *v == 7.0), "{bk}: a CPU pick was written");
            let e_up = err(&uw, nf, nl, &|j| xv[j / picks * nl..][..nl].to_vec(), &ua);
            // Up with the activation: int8 rows and their scales.
            let lim = 16.0;
            let (q, w) = (g.zeros::<u8>(k * nf / 32 * 36).unwrap(), g.zeros::<u8>(k * nf / 32 * 36).unwrap());
            assert!(g.nemo_experts_1_q8_dev(nf, nl, tr.addr(), ib.addr(), sb.addr(), k, picks, x.addr(), nl, false, q.addr(), 0, Some(lim), false).unwrap());
            g.relu_sqr(b.addr(), k * nf, lim).unwrap();
            g.quant_xq(b.addr(), nf, nf, k, w.addr()).unwrap();
            let (qv, wv): (Vec<u8>, Vec<u8>) = (down(g, &q), down(g, &w));
            for j in (0..k).filter(|&j| slots[j] >= 0) {
                let s = k * nf + j * nf / 8;
                assert!(qv[j * nf..][..nf] == wv[j * nf..][..nf] && qv[s..][..nf / 8] == wv[s..][..nf / 8], "{bk}: activation rows of pick {j}");
            }
            // Down on those rows, on floats, and by column.
            let act: Vec<f32> = down(g, &b);
            let zero = act.iter().filter(|v| **v == 0.0).count() as f64 / act.len() as f64;
            let (yq, yf, ym, yc) = (sevens(k * nl), sevens(k * nl), sevens(k * nl), sevens(k * nl));
            assert!(g.nemo_experts_1_q8_dev(nl, nf, tr.addr(), ib.addr(), sb.addr(), k, 1, q.addr(), nf, true, yq.addr(), 1, None, false).unwrap());
            assert!(g.nemo_experts_1_q8_dev(nl, nf, tr.addr(), ib.addr(), sb.addr(), k, 1, b.addr(), nf, false, yf.addr(), 1, None, false).unwrap());
            g.moe_gemv(MXFP4, nl, nf, db.addr(), size, gb.addr(), k, b.addr(), nf, 1, ym.addr(), None, 0).unwrap();
            assert!(bits(&yf) == bits(&ym), "{bk}: down on floats, {k} picks");
            assert!(bits(&yq) == bits(&ym), "{bk}: down on int8 rows, {k} picks");
            let yv: Vec<f32> = down(g, &yq);
            let e_dn = err(&dw, nl, nf, &|j| act[j * nf..][..nf].to_vec(), &yv);
            assert!(g.nemo_experts_1_q8_dev(nl, nf, tc.addr(), ib.addr(), sb.addr(), k, 1, q.addr(), nf, true, yc.addr(), 1, None, true).unwrap());
            let cv: Vec<f32> = down(g, &yc);
            let top = yv.iter().fold(0f32, |m, v| m.max(v.abs()));
            let e_col = yv.iter().zip(&cv).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / top;
            println!("{bk}: {nf} x {nl}, {k} picks, {:.0} % zeros: relative error up {e_up:.1e}, down {e_dn:.1e}; by column at most {e_col:.1e} of the largest off", 100.0 * zero);
            assert!(e_up < 1e-2 && e_dn < 1e-2 && e_col < 2e-6);
            // Sparse and empty rows by column.
            for keep in [0u64, 1, 120, 1000] {
                let v: Vec<f32> = (0..k * nf).map(|_| if r.next() % 1000 < keep { r.f() } else { 0.0 }).collect();
                let vb = up(g, &v);
                g.quant_xq(vb.addr(), nf, nf, k, q.addr()).unwrap();
                g.nemo_experts_1_q8_dev(nl, nf, tr.addr(), ib.addr(), sb.addr(), k, 1, q.addr(), nf, true, yq.addr(), 1, None, false).unwrap();
                g.nemo_experts_1_q8_dev(nl, nf, tc.addr(), ib.addr(), sb.addr(), k, 1, q.addr(), nf, true, yc.addr(), 1, None, true).unwrap();
                let (a, b): (Vec<f32>, Vec<f32>) = (down(g, &yq), down(g, &yc));
                for j in 0..k {
                    let (a, b) = (on(nl, &a, j), on(nl, &b, j));
                    let top = a.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
                    assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= 2e-6 * top), "{bk}: by column, {keep} of 1000 not zero, pick {j}");
                }
            }
        }
    }
}

// ---- the route, the mailbox and the combine ----

const K: usize = 10;
const NL: usize = 768;
/// The mailbox of one layer for two rows, as `nemochonk::route::Layout` lays it out.
const H: usize = 32 + 3 * K * 2;
const Y: usize = H + 2 * NL;
const WORDS: usize = Y + 2 * NL + 4;
const ABORT: usize = WORDS - 4;

#[derive(Clone, Copy)]
struct Mail(*mut u32);
unsafe impl Send for Mail {}
impl Mail {
    fn get(&self, i: usize) -> u32 { unsafe { self.0.add(i).read_volatile() } }
    fn set(&self, i: usize, v: u32) { unsafe { self.0.add(i).write_volatile(v) } }
    /// The CPU's sums, then the done word.
    fn answer(&self, seq: u32, y: &[f32]) {
        for (i, v) in y.iter().enumerate() { self.set(Y + i, v.to_bits()); }
        fence(Ordering::SeqCst);
        self.set(16, seq);
    }
}

#[test]
fn route_picks_and_tells_the_worker() {
    for (bk, g) in cards() {
        let g = &*g;
        let mut r = Rng(3);
        for (ne, rows, biased, all) in [(512usize, 1usize, true, false), (512, 2, true, false), (512, 2, false, true), (100, 2, true, false), (12, 1, true, false)] {
            let mut lg: Vec<f32> = (0..rows * ne).map(|_| r.f() * 6.0 - 2.0).collect();
            let mut bias: Vec<f32> = (0..ne).map(|_| if biased { r.f() * 0.2 } else { 0.0 }).collect();
            // Ties among the picks: the lower id first.
            for (e, v) in [(ne - 1, 0.5), (3, 0.5), (7, 0.5)] { bias[e] = if biased { v } else { 0.0 }; for t in 0..rows { lg[t * ne + e] = 5.0; } }
            let res: Vec<i32> = (0..ne).map(|e| (all || e != 7 && e % 3 != 0) as i32).collect();
            let lat: Vec<f32> = (0..rows * NL).map(|_| r.f()).collect();
            let (lb, bb, rb, latb) = (up(g, &lg), up(g, &bias), up(g, &res), up(g, &lat));
            let z = |n: usize| g.zeros::<u32>(n).unwrap();
            let kt = K * rows;
            let (ids, wts, slots, wh, miss, ids2, wts2) = (z(kt), z(kt), z(kt), z(kt), z(ne), z(kt), z(kt));
            let (mb, host) = g.host_mailbox(WORDS).unwrap();
            let m = Mail(host);
            m.set(0, 41);
            let bias_at = if biased { bb.addr() } else { 0 };
            g.nemo_moe_route(lb.addr(), bias_at, 0, rb.addr(), ids.addr(), wts.addr(), slots.addr(), wh.addr(), latb.addr(), mb.addr(), miss.addr(),
                K, ne, NL, H, Y, 42, rows, 2.5).unwrap();
            g.ink_route(lb.addr(), bias_at, ids2.addr(), wts2.addr(), 0, 0, 0, ne, K, 2.5, rows).unwrap();
            g.sync().unwrap();
            let (gi, gw, gs, gh, gm): (Vec<i32>, Vec<f32>, Vec<i32>, Vec<f32>, Vec<u32>) = (down(g, &ids), down(g, &wts), down(g, &slots), down(g, &wh), down(g, &miss));
            assert_eq!(gi, down::<i32>(g, &ids2), "{bk}: picks of ink_route");
            assert!(gw.iter().zip(down::<f32>(g, &wts2)).all(|(a, b)| a.to_bits() == b.to_bits()), "{bk}: weights of ink_route");
            let mut misses = vec![0u32; ne];
            for t in 0..rows {
                let p: Vec<f32> = lg[t * ne..][..ne].iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
                let mut o: Vec<usize> = (0..ne).collect();
                o.sort_by(|&a, &b| (p[b] + bias[b]).total_cmp(&(p[a] + bias[a])).then(a.cmp(&b)));
                let sum: f32 = o[..K].iter().map(|&e| p[e]).sum();
                for (j, &e) in o[..K].iter().enumerate() {
                    let at = t * K + j;
                    let (w, s) = (p[e] * 2.5 / sum, if res[e] > 0 { 1 } else { -1 });
                    assert_eq!((gi[at], gs[at]), (e as i32, s), "{bk}: {ne} experts, row {t}, pick {j}");
                    assert!((gw[at] - w).abs() <= 2e-6 * w, "{bk}: weight {} for {w}", gw[at]);
                    assert_eq!(gh[at], if s > 0 { gw[at] } else { 0.0 });
                    assert_eq!((m.get(32 + at), m.get(32 + kt + at), m.get(32 + 2 * kt + at) as i32), (e as u32, gw[at].to_bits(), s), "{bk}: mailbox, pick {at}");
                    misses[e] += (s < 0) as u32;
                }
                // A row without a miss of its own does not send its latent.
                if gs[t * K..][..K].iter().any(|&s| s < 0) { for i in 0..NL { assert_eq!(m.get(H + t * NL + i), lat[t * NL + i].to_bits(), "{bk}: latent {i} of row {t}"); } }
            }
            assert_eq!(gm, misses, "{bk}: miss counters");
            assert_eq!((m.get(0), m.get(1)), (if misses.iter().any(|&c| c > 0) { 42 } else { 41 }, rows as u32), "{bk}: request and rows");
        }
    }
}

struct Combine { x: Buf, ye: Buf, wh: Buf, slots: Buf, lat: Buf, norm: Buf, yv: Vec<f32>, wv: Vec<f32>, nv: Vec<f32>, mb: Buf, m: Mail }
impl Combine {
    /// Two rows of picks, in row 0 none on the CPU and in row 1 two.
    fn new(g: &dyn Backend) -> Combine {
        let mut r = Rng(17);
        let yv: Vec<f32> = (0..2 * K * NL).map(|_| r.f()).collect();
        let nv: Vec<f32> = (0..NL).map(|_| 1.0 + r.f()).collect();
        let cpu = |j: usize| j == K + 2 || j == 2 * K - 1;
        let wv: Vec<f32> = (0..2 * K).map(|j| if cpu(j) { 0.0 } else { 0.1 + r.f().abs() }).collect();
        let sv: Vec<i32> = (0..2 * K).map(|j| if cpu(j) { -1 } else { 1 }).collect();
        let (mb, host) = g.host_mailbox(WORDS).unwrap();
        Combine { x: up(g, &vec![9f32; 2 * NL]), ye: up(g, &yv), wh: up(g, &wv), slots: up(g, &sv), lat: up(g, &vec![9f32; 2 * NL]), norm: up(g, &nv), yv, wv, nv, mb, m: Mail(host) }
    }
    fn run(&self, g: &dyn Backend, seq: u32, rows: usize, norm: bool) {
        let (n, l) = if norm { (self.norm.addr(), self.lat.addr()) } else { (0, 0) };
        g.nemo_moe_combine(self.x.addr(), self.ye.addr(), self.wh.addr(), self.slots.addr(), self.mb.addr(), self.mb.addr() + 4 * ABORT as u64,
            K, NL, Y, seq, rows, n, l, 1e-6).unwrap();
    }
    fn want(&self, cpu: &[f32]) -> Vec<f32> {
        (0..2 * NL).map(|i| {
            let (t, c) = (i / NL, i % NL);
            let y = (0..K).fold(0f32, |y, j| if self.wv[t * K + j] != 0.0 { self.wv[t * K + j].mul_add(self.yv[(t * K + j) * NL + c], y) } else { y });
            if t == 1 { y + cpu[i] } else { y }
        }).collect()
    }
}
/// A wait that gave up: `stalled` after the sync, or the sync's own error where the backend cannot skip the rest.
fn gave_up(g: &dyn Backend) -> bool { let e = g.sync().is_err(); g.stalled() || e }

#[test]
fn combine_waits_for_a_late_worker() {
    for (bk, g) in cards() {
        let g = &*g;
        let c = Combine::new(g);
        let mut r = Rng(5);
        for (seq, late) in [(1u32, 0u64), (2, 50), (3, 200), (4, 0)] {
            let cpu: Vec<f32> = (0..2 * NL).map(|_| r.f()).collect();
            let want = c.want(&cpu);
            for norm in [false, true] {
                c.m.set(16, seq - 1);
                for i in 0..2 * NL { c.m.set(Y + i, f32::NAN.to_bits()); }
                let (m, sums, t0) = (c.m, cpu.clone(), Instant::now());
                let worker = std::thread::spawn(move || { let m = m; std::thread::sleep(Duration::from_millis(late)); m.answer(seq, &sums); });
                c.run(g, seq, 2, norm);
                assert!(!gave_up(g), "{bk}: gave up on an answer after {late} ms");
                let took = t0.elapsed();
                worker.join().unwrap();
                assert!(took >= Duration::from_millis(late), "{bk}: did not wait: {took:?}");
                if !norm { same(&format!("{bk}: the sum, answer after {late} ms"), &down::<f32>(g, &c.x), &want); continue; }
                let got: Vec<f32> = down(g, &c.lat);
                for t in 0..2 {
                    let y = &want[t * NL..][..NL];
                    let inv = 1.0 / (y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / NL as f64 + 1e-6).sqrt();
                    for i in 0..NL { let w = y[i] as f64 * inv * c.nv[i] as f64; assert!((got[t * NL + i] as f64 - w).abs() <= 1e-6 * w.abs().max(1e-3), "{bk}: normed row {t}, {i}: {} for {w}", got[t * NL + i]); }
                }
            }
        }
    }
}

#[test]
fn combine_gives_up_without_an_answer() {
    for (bk, g) in cards() {
        let g = &*g;
        let c = Combine::new(g);
        let cpu = vec![0.25f32; 2 * NL];
        // (answered, abort word set, combines queued)
        for (seq, answered, abort, n) in [(1u32, true, false, 1usize), (2, false, false, 8), (3, true, false, 1), (4, false, true, 8), (5, true, false, 1)] {
            g.put(&vec![9f32; 2 * NL], &c.x, 0).unwrap();
            c.m.set(ABORT, abort as u32);
            if answered { c.m.answer(seq, &cpu); }
            g.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..n { c.run(g, seq, 2, false); }
            let up = gave_up(g);
            let took = t0.elapsed();
            println!("{bk}: step {seq}, answered {answered}, abort {abort}, {n} combines: {took:?}");
            assert_eq!(up, !answered, "{bk}: step {seq}");
            assert!(took < Duration::from_millis(if abort { 300 } else { 1500 }), "{bk}: step {seq} took {took:?}");
            assert!(!g.stalled(), "{bk}: told once");
            let got: Vec<f32> = down(g, &c.x);
            let want = c.want(&cpu);
            assert_eq!(got[..NL], want[..NL], "{bk}: the row without a miss never waits");
            if answered { same("the sum", &got, &want); } else { assert!(got[NL..].iter().all(|v| *v == 9.0), "{bk}: a row without its answer was written"); }
            c.m.set(ABORT, 0);
        }
    }
}

/// Route and combine queued together against a CPU thread that answers from the latent it finds: 400 steps with new
/// values each, so a request seen before its latent, or a done word before its sums, shows.
#[test]
fn route_worker_and_combine_agree() {
    for (bk, g) in cards() {
        let g = &*g;
        let mut r = Rng(23);
        let ne = 512;
        let (lb, res) = (up(g, &(0..2 * ne).map(|_| r.f() * 4.0).collect::<Vec<f32>>()), up(g, &vec![0i32; ne]));
        let z = |n: usize| g.zeros::<u32>(n).unwrap();
        let (ids, wts, slots, wh, miss, lat, x, ye) = (z(2 * K), z(2 * K), z(2 * K), z(2 * K), z(ne), z(2 * NL), z(2 * NL), z(2 * K * NL));
        let (mb, host) = g.host_mailbox(WORDS).unwrap();
        const STEPS: u32 = 400;
        let m = Mail(host);
        let worker = std::thread::spawn(move || { let m = m; for seq in 1..=STEPS {
            let t0 = Instant::now();
            while m.get(0) != seq { std::hint::spin_loop(); if t0.elapsed() > Duration::from_secs(20) { return; } }
            fence(Ordering::SeqCst);
            let y: Vec<f32> = (0..2 * NL).map(|i| 2.0 * f32::from_bits(m.get(H + i))).collect();
            m.answer(seq, &y);
        } });
        let t0 = Instant::now();
        for seq in 1..=STEPS {
            let v: Vec<f32> = (0..2 * NL).map(|i| (seq * 4096 + i as u32) as f32).collect();
            g.put(&v, &lat, 0).unwrap();
            g.nemo_moe_route(lb.addr(), 0, 0, res.addr(), ids.addr(), wts.addr(), slots.addr(), wh.addr(), lat.addr(), mb.addr(), miss.addr(), K, ne, NL, H, Y, seq, 2, 1.0).unwrap();
            g.nemo_moe_combine(x.addr(), ye.addr(), wh.addr(), slots.addr(), mb.addr(), mb.addr() + 4 * ABORT as u64, K, NL, Y, seq, 2, 0, 0, 0.0).unwrap();
            let got: Vec<f32> = down(g, &x);
            assert!(!g.stalled(), "{bk}: step {seq} gave up");
            assert!(got.iter().zip(&v).all(|(a, b)| *a == 2.0 * b), "{bk}: step {seq} read stale words");
        }
        println!("{bk}: {:.1} us a step with upload and readback", t0.elapsed().as_secs_f64() * 1e6 / STEPS as f64);
        worker.join().unwrap();
        assert!(down::<u32>(g, &miss).iter().sum::<u32>() == STEPS * 2 * K as u32);
    }
}
