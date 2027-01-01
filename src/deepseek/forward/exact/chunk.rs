//! `Dev::chunk_exact` on simulated cards against one card's `swiglu_chunk`.
use super::*;
use crate::backend::GEMM_BM;
use crate::deepseek::mat::dev::exact::chunk::{CHUNKS, Row, sum_fused};

/// A chunk of `nt` tokens; expert i runs `rows[i]` of them, each at a place of its token's order that says nothing about the expert's number.
struct Chunk { t: Token, x: Vec<f32>, pairs: Vec<Vec<Row>>, k: usize }
/// Rows an expert runs: what the kernels tell apart, tiles of one row up, and a whole chunk of 512.
const ROWS: [usize; 9] = [1, 2, 3, 4, 5, 127, 128, 129, 512];
pub(super) fn random(mut seed: u64) -> impl FnMut(usize) -> usize { move |n| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 33) as usize % n } }
impl Chunk {
    fn new(nt: usize, rows: &[usize], seed: u64) -> Chunk {
        let mut below = random(seed);
        // One place more than a token can fill, as the shared expert's that runs apart.
        let k = rows.len() + 1;
        let mut places: Vec<Vec<usize>> = (0..nt).map(|_| { let mut p: Vec<usize> = (0..rows.len()).collect(); for i in (1..p.len()).rev() { p.swap(i, below(i + 1)); } p }).collect();
        let pairs = rows.iter().map(|&r| {
            let mut ts: Vec<usize> = (0..nt).collect();
            for i in 0..r { let j = i + below(nt - i); ts.swap(i, j); }
            let mut ts = ts[..r].to_vec();
            ts.sort();
            ts.into_iter().map(|t| (t, places[t].pop().unwrap(), below(1 << 20) as f32 / 1048576.0 + 0.01)).collect()
        }).collect();
        Chunk { t: Token::new(rows.len(), seed), x: (0..nt * N).map(|_| below(1 << 22) as f32 / 1048576.0 - 2.0).collect(), pairs, k }
    }
    /// What one card's batch gives, in memory enough.
    fn one(&self, by_tile: bool) -> Vec<u32> {
        let log = Log::default();
        let c = stub_cards(&[(1 << 30, 1 << 30)], 1 << 17, false, &log);
        c[0].by_tile.store(by_tile, SeqCst);
        let e = self.t.place(&vec![[0; 3]; self.pairs.len()]);
        let col = |k: usize| e.iter().map(|m| m[k]).collect::<Vec<_>>();
        bits(&crate::deepseek::mat::swiglu_chunk(&col(0), &col(1), &col(2), &self.pairs, &self.x, self.k, 10.0).unwrap())
    }
    fn run(&self, e: &[[Mat; 3]]) -> Result<Vec<f32>> { let y = dev::get().unwrap().lock().unwrap().chunk_exact(e, &self.pairs, &self.x, self.k, 10.0); y }
}
/// Cards with so much scratch and staging.
fn some(n: usize, scratch: usize, staging: usize) -> (Vec<Arc<RowsGpu>>, Log) {
    let log = Log::default();
    let c = stub_cards(&vec![(1 << 30, 1 << 30); n], scratch, false, &log);
    for c in &c { c.by_tile.store(true, SeqCst); }
    dev::get().unwrap().lock().unwrap().reserve_staging(staging).unwrap();
    log.lock().unwrap().clear();
    (c, log)
}
fn counted() -> [u64; 15] { CHUNKS.each_ref().map(|c| c.swap(0, SeqCst)) }
/// A matrix as it is staged.
const BYTES: usize = (4 * N * NF).next_multiple_of(64);
/// Words a row takes where all of an expert runs, without its lists.
const WORDS: usize = 2 * NF + N;
fn phases(log: &Log) -> String {
    let mut s: String = log.lock().unwrap().iter().map(|l| if l.1 == 'r' { 'R' } else { 'W' }).collect();
    while s.contains("WW") || s.contains("RR") { s = s.replace("WW", "W").replace("RR", "R"); }
    s
}

#[test]
fn a_chunks_experts_do_not_depend_on_where_they_lie() {
    if !alone("chunk::a_chunks_experts_do_not_depend_on_where_they_lie") { return; }
    let c = Chunk::new(512, &ROWS, 5);
    let want = c.one(true);
    assert_ne!(want, c.one(false), "a tile cut elsewhere would show");
    let on = |v: [usize; 3]| vec![v; 9];
    let mut mixed = on([0, 1, 2]);
    (mixed[1], mixed[2], mixed[3], mixed[4], mixed[6]) = ([1, 1, NONE], [2, NONE, NONE], [NONE; 3], [3; 3], [2; 3]);
    let mut cases = vec![on([0; 3]), on([0, 1, 2]), on([1, 1, NONE]), on([1, 1, 0]), on([1, 0, 1]), on([0, 1, 1]), on([3, NONE, NONE]), on([NONE; 3]), on([2; 3]), mixed];
    let mut below = random(11);
    for _ in 0..200 { cases.push((0..9).map(|_| [(); 3].map(|_| [0, 1, 2, 3, NONE][below(5)])).collect()); }
    let (mut all, mut two) = ([0u64; 15], 0);
    counted();
    for (i, home) in cases.iter().enumerate() {
        // Room for everything at once, for little more than the input, and something between.
        for (scratch, staging) in [(1 << 17, 27 * BYTES), (512 * N, 3 * BYTES), (512 * N + 1 + below(20000), (3 + below(9)) * BYTES)] {
            let (g, log) = some(4, scratch, staging);
            let e = c.t.place(home);
            log.lock().unwrap().clear();
            assert_eq!(bits(&c.run(&e).unwrap()), want, "case {i}, {scratch} words: {home:?}");
            assert!(idle(&g));
            let (ran, places) = (counted(), dev::exact::places_of(&e));
            for (h, at) in home.iter().zip(&places) { assert!(h.iter().zip(at).all(|(&h, &at)| h == NONE || h == at), "case {i}"); }
            let moves = |p: &[usize; 3]| { let &[g, u, d] = p; if g == u { (d != g) as usize } else { (g != d) as usize + (u != d) as usize } };
            let rows: usize = places.iter().zip(&ROWS).map(|(p, r)| moves(p) * r).sum();
            assert_eq!((ran[0], ran[1], ran[3]), (9, 911, (4 * NF * rows) as u64), "case {i}");
            assert_eq!(ran[6..11].iter().sum::<u64>(), 9);
            assert_eq!(ran[11..], [4, 1, 2, 2]);
            // A wave has one phase or two; every card has its work of a phase before the first is waited for.
            let l = phases(&log);
            assert!(l.len() as u64 >= 2 * ran[2] && l.len() as u64 <= 4 * ran[2], "case {i}: {l}");
            if scratch == 1 << 17 { assert_eq!((ran[2], &l[..]), (1, if rows > 0 { "WRWR" } else { "WR" }), "case {i}"); }
            // The input once a card, and a matrix no card holds once, or once a wave where its expert was cut.
            let staged = home.iter().flatten().filter(|&&h| h == NONE).count();
            assert!(ran[4] as usize >= staged * 4 * N * NF && (ran[2] > 1 || ran[4] as usize == staged * 4 * N * NF), "case {i}");
            two += (rows > 0) as usize;
            for (a, r) in all.iter_mut().zip(ran) { *a += r; }
        }
    }
    println!("{} placements in three sizes of memory, {two} with rows between cards: {all:?}", cases.len());
    assert!(all.iter().all(|&n| n > 0) && all[2] > 3 * cases.len() as u64);

    // A few rows a chunk, as at the end of a prompt, and one row.
    for nt in [1, 2, 3, 4, 5, 31] {
        let c = Chunk::new(nt, &[1, nt, nt.div_ceil(2)], nt as u64);
        let want = c.one(true);
        for home in [[[0; 3]; 3], [[0, 1, 2], [1, 1, 0], [NONE; 3]], [[2, 0, 2], [0, 2, 2], [1, NONE, 0]]] {
            let _g = some(3, nt * N + 1200, 3 * BYTES);
            assert_eq!(bits(&c.run(&c.t.place(&home)).unwrap()), want, "{nt} tokens, {home:?}");
        }
    }

    // Everything on one card, one wave: the input, then lists and launch of gates, of ups (here of one form with the gates: one launch), the
    // activation, the downs, and one readback.
    let (_g, log) = some(1, 1 << 17, 0);
    let e = c.t.place(&on([0; 3]));
    log.lock().unwrap().clear();
    c.run(&e).unwrap();
    assert_eq!(log.lock().unwrap().iter().map(|l| l.1).collect::<String>(), "uullulr");
    println!("STUB CARDS done");
}

/// The scratch and the staging area exactly large enough, and one word or byte short of it.
#[test]
fn a_chunk_is_cut_where_the_memory_ends() {
    if !alone("chunk::a_chunk_is_cut_where_the_memory_ends") { return; }
    counted();
    // Two experts of 300 rows, together 600 rows on a card: three tiles each, and the input rows of the gates and of the ups.
    let c = Chunk::new(300, &[300, 300], 7);
    let want = c.one(true);
    let whole = 600 * WORDS + 3 * 4 * 6 + 2 * 600;
    let half = 300 * WORDS + 3 * 4 * 3 + 2 * 300;
    let go = |c: &Chunk, home: &[[usize; 3]], scratch: usize, staging: usize| {
        let (g, log) = some(3, scratch, staging);
        let e = c.t.place(home);
        log.lock().unwrap().clear();
        let y = c.run(&e);
        assert!(idle(&g));
        let quiet = log.lock().unwrap().is_empty();
        (y.map(|y| bits(&y)).map_err(|e| (format!("{e:#}"), quiet)), counted()[2])
    };
    // One word is kept to begin the lists on 8 bytes. An expert is cut only where it has to be.
    for (scratch, waves) in [(whole + 1, 1), (whole, 2), (half + 1, 2), (half, 4), (256 * WORDS + 2 * 4 * 3 + 512 + 1, 4), (256 * WORDS + 2 * 4 * 3 + 512, 4), (172 * WORDS + 2 * 4 * 3 + 344, 6)] {
        assert_eq!(go(&c, &[[0; 3]; 2], scratch, 0), (Ok(want.clone()), waves), "{scratch} words");
    }
    // The input: 300 tokens exactly, and one word less.
    let short = Chunk::new(300, &[4, 4], 8);
    assert_eq!(go(&short, &[[0; 3]; 2], 300 * N, 0), (Ok(short.one(true)), 1));
    let (y, waves) = go(&short, &[[0; 3]; 2], 300 * N - 1, 0);
    assert_eq!((y.unwrap_err(), waves), (("300 tokens in a chunk, and the cards take 299".into(), true), 0));
    // Not even one tile.
    let tile = Chunk::new(128, &[128], 9);
    let words = 128 * WORDS + 4 * 3 + 256;
    assert_eq!(go(&tile, &[[0; 3]], words + 1, 0), (Ok(tile.one(true)), 1));
    let (y, _) = go(&tile, &[[0; 3]], words, 0);
    let (why, quiet) = y.unwrap_err();
    assert!(why.contains("128 rows of one expert do not fit") && quiet, "{why}");
    // Everything staged, an expert at a time; and a byte less than an expert.
    let many = Chunk::new(200, &[200, 3, 130, 1, 64], 10);
    for home in [[[NONE; 3]; 5], [[NONE, 1, NONE], [NONE; 3], [2, NONE, 0], [NONE; 3], [NONE; 3]]] {
        let (y, waves) = go(&many, &home, 1 << 15, 3 * BYTES);
        assert_eq!(y, Ok(many.one(true)));
        assert!(waves > 1, "{waves}");
    }
    // Three cards share the load: three experts a wave.
    assert_eq!(go(&many, &[[NONE; 3]; 5], 1 << 15, 3 * BYTES).1, 2);
    let (why, quiet) = go(&many, &[[NONE; 3]; 5], 1 << 15, 3 * BYTES - 1).0.unwrap_err();
    assert!(why.contains("do not fit what the cards keep") && quiet, "{why}");
    // An expert on three cards, cut: rows go between the cards in every wave.
    let far = Chunk::new(512, &[512, 200, 512], 12);
    for home in [[[0, 1, 2]; 3], [[2, 1, 0], [1, 0, 2], [0, 2, 1]]] {
        let (y, waves) = go(&far, &home, 512 * N, 0);
        assert_eq!(y, Ok(far.one(true)));
        assert!(waves > 2, "{waves}");
    }
    println!("STUB CARDS done");
}

#[test]
fn what_one_cards_batch_would_not_take_is_refused() {
    if !alone("chunk::what_one_cards_batch_would_not_take_is_refused") { return; }
    let c = Chunk::new(8, &[8, 3, 5], 3);
    let want = c.one(true);
    let (_g, log) = some(3, 1 << 14, 9 * BYTES);
    let home = [[0; 3], [0, 1, 2], [NONE; 3]];
    let e = c.t.place(&home);
    let no = |e: &[[Mat; 3]], c: &Chunk, why: &str| {
        log.lock().unwrap().clear();
        let y = format!("{:#}", c.run(e).unwrap_err());
        assert!(y.contains(why) && log.lock().unwrap().is_empty(), "{y}");
    };
    // A scale, on a card and staged, of any matrix: the tile kernels do not know it.
    for i in 0..3 { for k in 0..3 {
        let mut bad = e.clone();
        let m = Mat { scale: 0.5, ..bad[i][k] };
        bad[i][k] = if home[i][k] == NONE { m } else { dev::exact::upload(home[i][k], &m) };
        no(&bad, &c, "a scaled expert matrix");
    } }
    let mut bad = e.clone();
    bad[1][2].ty = crate::quant::GgmlType::F16;
    no(&bad, &c, "several forms");
    bad[1][2] = Mat { gpu: None, ..e[1][2] };
    no(&bad, &c, "on the host");
    dev::exact::set_pending(e[0][1].gpu);
    no(&e, &c, "never ended");
    dev::exact::set_pending(None);
    for (pairs, why) in [(vec![c.pairs[0].clone(), vec![], c.pairs[2].clone()], "without rows"), (vec![c.pairs[0].clone(), c.pairs[0][..1].to_vec(), c.pairs[2].clone()], "place"),
        (vec![c.pairs[0].clone(), vec![(8, 0, 1.0)], c.pairs[2].clone()], "token 8"), (vec![c.pairs[0].clone(), vec![(0, 4, 1.0)], c.pairs[2].clone()], "place 4"), (c.pairs[..2].to_vec(), "without rows")] {
        no(&e, &Chunk { t: Token::new(3, 3), x: c.x.clone(), pairs, k: c.k }, why);
    }
    no(&e, &Chunk { t: Token::new(3, 3), x: c.x[1..].to_vec(), pairs: c.pairs.clone(), k: c.k }, "shapes");
    assert_eq!(bits(&c.run(&e).unwrap()), want);
    println!("STUB CARDS done");
}

/// Every launch, copy and readback of a chunk in three waves and two phases fails in turn. It is an error, every card has ended its work before
/// anything of it is used again, and the next chunk is right.
#[test]
fn a_refused_card_ends_the_chunk() {
    if !alone("chunk::a_refused_card_ends_the_chunk") { return; }
    let c = Chunk::new(140, &[140, 3, 129, 20, 5, 1, 130], 5);
    let want = c.one(true);
    let home = [[0; 3], [1, 1, 2], [2, 0, 2], [0, 1, 1], [0, 1, 2], [1, NONE, 0], [NONE; 3]];
    let (scratch, staging) = (150 * WORDS + 400, 3 * BYTES);
    counted();
    let (mut seen, mut later, mut others) = (0, 0, 0);
    for card in 0..3 { for what in ['l', 'u', 'U', 'r'] { for nth in 0.. {
        let (g, log) = some(3, scratch, staging);
        let e = c.t.place(&home);
        log.lock().unwrap().clear();
        g[card].faults.lock().unwrap().push((what, nth));
        let y = c.run(&e);
        if !g[card].faults.lock().unwrap().is_empty() { assert_eq!(bits(&y.unwrap()), want); assert!(counted()[2] > 2); break; }
        assert!(y.is_err(), "card {card} {what} {nth}");
        assert_eq!(after_the_failure(&log), Some(0), "card {card} {what} {nth}");
        // Nothing is left to run on any card, although others had begun what comes after their last readback.
        assert!(idle(&g) && dev::exact::broken().is_none());
        {
            let l = log.lock().unwrap();
            let read = |c: usize| l.iter().rposition(|l| *l == (c, 'r'));
            later += (l.iter().filter(|l| l.1 == 'r').count() > 2) as usize;
            others += (0..3).any(|o| o != card && read(o).is_some_and(|r| l[r..].iter().any(|l| *l == (o, 'l')))) as usize;
        }
        // The same buffers and staging area at once again, with other bytes, then this chunk.
        let c2 = Chunk::new(140, &[140, 3, 129, 20, 5, 1, 130], 77);
        let y2 = bits(&c2.run(&c2.t.place(&home)).unwrap());
        assert_eq!(bits(&c.run(&e).unwrap()), want, "the next chunk after card {card} {what} {nth}");
        assert_ne!(y2, want);
        seen += 1;
    } } }
    println!("{seen} refusals, {later} after a wave had ended, {others} with another card at its next operation");
    assert!(seen > 80 && later > 50 && others > 20);

    // A card that cannot say its work has ended: nobody gets work again.
    for nth in [0, 4] {
        let (g, log) = some(3, scratch, staging);
        let e = c.t.place(&home);
        g[1].faults.lock().unwrap().push(('l', nth));
        g[0].stuck.store(true, SeqCst);
        assert!(c.run(&e).is_err());
        assert!(dev::exact::broken().unwrap().contains("GPU 0 did not finish"));
        given_up(&g, &log, || c.run(&e).map(|_| ()));
    }
    println!("STUB CARDS done");
}

/// a * b + c rounded once, in integers.
fn fma(a: f32, b: f32, c: f32) -> f32 {
    let parts = |v: f32| { let (e, m) = ((v.to_bits() >> 23 & 255) as i32, (v.to_bits() & 0x7f_ffff) as i128); let m = if e == 0 { m } else { m | 1 << 23 }; (if v.is_sign_negative() { -m } else { m }, e.max(1) - 150) };
    let ((a1, ea), (b1, eb), (c1, ec)) = (parts(a), parts(b), parts(c));
    let (p, ep) = (a1 * b1, ea + eb);
    // The signs of zeros: a sum of nothing but zeros keeps a common sign.
    if p == 0 && c1 == 0 { return if (a.is_sign_negative() != b.is_sign_negative()) && c.is_sign_negative() { -0.0 } else { 0.0 }; }
    // Both on the smaller exponent; what lies more than 70 bits under the other counts as a last bit alone.
    let ((hi, eh), (lo, el)) = if (ep >= ec && p != 0) || c1 == 0 { ((p, ep), (c1, ec)) } else { ((c1, ec), (p, ep)) };
    let (v, e) = if lo == 0 { (hi, eh) } else if eh < el { (hi + (lo << (el - eh).min(70)), eh) } else if eh - el <= 70 { ((hi << (eh - el)) + lo, el) } else { ((hi << 70) + lo.signum(), eh - 70) };
    if v == 0 { return 0.0; }
    let (neg, m) = (v < 0, v.unsigned_abs());
    // Bits to drop for 24 of them, or more where the result is subnormal.
    let drop = (128 - m.leading_zeros() as i32 - 24).max(-149 - e);
    let (mut q, mut e) = if drop <= 0 { (m << -drop, e + drop) } else if drop > 127 { (0, e + drop) } else {
        let (q, rest, half) = (m >> drop, m & ((1 << drop) - 1), 1u128 << (drop - 1));
        (q + (rest > half || rest == half && q & 1 == 1) as u128, e + drop)
    };
    if q == 1 << 24 { q >>= 1; e += 1; }
    let r = if q == 0 { 0 } else if q < 1 << 23 { assert_eq!(e, -149); q as u32 } else if e + 150 >= 255 { 0x7f80_0000 } else { ((e + 150) as u32) << 23 | (q as u32 & 0x7f_ffff) };
    f32::from_bits(r | (neg as u32) << 31)
}

#[test]
fn the_hosts_sum_rounds_once_a_product() {
    // 1 + 2^-23 times 1.5 less 2^-54: through f64 it rounds twice.
    let (a, b, c) = (1.0 + f32::EPSILON, 1.5, -(2f32.powi(-54)));
    assert_eq!((fma(a, b, c).to_bits(), ((a as f64 * b as f64 + c as f64) as f32).to_bits()), (0x3fc0_0001, 0x3fc0_0002));
    let mut below = random(3);
    let mut bit = |n: u32| below(1 << n) as u32;
    let special = [0.0, -0.0, 1.0, -1.0, f32::MIN_POSITIVE, -f32::MIN_POSITIVE, f32::from_bits(1), -f32::from_bits(1), f32::from_bits(0x7f_ffff), 1.0 + f32::EPSILON, 1.0 - f32::EPSILON / 2.0, 1.5, 3.0, 1e30, -1e-30];
    let (mut n, mut differ, mut tiny) = (0, 0, 0);
    let mut check = |a: f32, b: f32, c: f32| {
        let want = fma(a, b, c);
        assert_eq!(a.mul_add(b, c).to_bits(), want.to_bits(), "{a:e} * {b:e} + {c:e}");
        (n, differ, tiny) = (n + 1, differ + (a * b + c != want) as usize, tiny + (want != 0.0 && want.abs() < f32::MIN_POSITIVE) as usize);
    };
    for a in special { for b in special { for c in special { check(a, b, c); } } }
    for i in 0..3_000_000 {
        let any = |bit: &mut dyn FnMut(u32) -> u32, from: u32, span: u32| f32::from_bits(bit(1) << 31 | (from + bit(6) * bit(6) % span.max(1)).min(254) << 23 | bit(23));
        let (a, b) = match i % 3 { 0 => (any(&mut bit, 110, 30), any(&mut bit, 110, 30)), 1 => (any(&mut bit, 40, 40), any(&mut bit, 20, 50)), _ => (any(&mut bit, 127, 1), f32::from_bits(any(&mut bit, 127, 1).to_bits() & !0xfff)) };
        // Beside the product, so that bits cancel or the sum falls between two values; or far from it.
        let c = match i % 4 { 0 => any(&mut bit, 100, 40), 1 => -(a * b), 2 => a * b * f32::EPSILON * 0.5, _ => f32::from_bits((a * b).to_bits() ^ bit(3)) * if bit(1) == 0 { -1.0 } else { 1.0 } };
        if (a * b).is_finite() && c.is_finite() { check(a, b, c); }
    }
    println!("{n} sums, {differ} other than with a rounded product, {tiny} subnormal");
    assert!(differ > 100_000 && tiny > 10_000);

    // The sum of a token: in its order, from +0, a place without an expert left out, and never -0.
    let rows: Vec<Vec<f32>> = (0..5).map(|_| (0..64).map(|_| (bit(24) as f32 / 8388608.0 - 1.0) * 3.0).collect()).collect();
    let w = [0.3f32, 0.7, 0.11, 1.0, 0.29];
    let places: Vec<Option<(f32, &[f32])>> = vec![Some((w[3], &rows[3][..])), None, Some((w[0], &rows[0][..])), Some((w[4], &rows[4][..])), Some((w[1], &rows[1][..])), None, Some((w[2], &rows[2][..]))];
    let mut y = vec![7f32; 64];
    sum_fused(&mut y, &places);
    let want: Vec<f32> = (0..64).map(|d| places.iter().flatten().fold(0.0, |s, (w, r)| fma(*w, r[d], s))).collect();
    assert_eq!(bits(&y), bits(&want));
    let other: Vec<f32> = (0..64).map(|d| places.iter().rev().flatten().fold(0.0, |s, (w, r)| fma(*w, r[d], s))).collect();
    assert_ne!(bits(&y), bits(&other), "the order shows");
    let least = [-f32::from_bits(1)];
    sum_fused(&mut y[..1], &[Some((0.25, &least[..]))]);
    assert_eq!(y[0].to_bits(), 0);
    sum_fused(&mut y, &[None, None]);
    assert_eq!(bits(&y), [0; 64]);
}
const _: () = assert!(GEMM_BM == 128);
