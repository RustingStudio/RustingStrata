//! The experts of a prompt chunk with the arithmetic of `Dev::swiglu_chunk` on one card, wherever their matrices lie: its tile GEMMs, its
//! activation on a card, and the sum of its `moe_combine_seq`, made once, on the host. The batch that gives way to other kernels there, for
//! want of memory or because a matrix lies elsewhere, is cut into waves here.

use super::*;

/// What the chunks since the last reading ran: experts, their rows, waves, bytes of rows that went to another card, bytes of matrices copied
/// up because no card held them; matrices apart from the rest of their expert whose own bytes were fewer than those of the rows that moved
/// for them; experts whose matrices ran together, or with the down, up or gate apart, or on three cards; experts of up to 4, 32, 128 and more rows.
pub(in crate::deepseek) static CHUNKS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];

/// A row an expert runs: its token in the chunk, its place among that token's experts, the router's weight.
pub(in crate::deepseek) type Row = (usize, usize, f32);

/// The sum `moe_combine_seq` leaves for a token: `w * row` of each expert in the token's order, every product added unrounded (the kernel's
/// multiply-adds are fused), from +0 and added to +0 at the end. A place without an expert adds nothing there either.
pub(in crate::deepseek) fn sum_fused(out: &mut [f32], rows: &[Option<(f32, &[f32])>]) {
    out.fill(0.0);
    for &(w, row) in rows.iter().flatten() { for (o, v) in out.iter_mut().zip(row) { *o = w.mul_add(*v, *o); } }
    for o in out { *o += 0.0; }
}

/// Rows `.1..` of expert `.0`. They begin with a tile of the expert's own, so its tiles are those of an uncut batch.
type Piece = (usize, std::ops::Range<usize>);

/// Cut the experts, in their order, into waves that fit `scratch` words of output and `staging` bytes on every card. An expert is cut only
/// where it does not fit alone. `held[i][k]`: a card holds the matrix.
fn waves(at: &[[usize; 3]], rows: &[usize], held: &[[bool; 3]], bytes: &[[usize; 3]], [nf, nl]: [usize; 2], cards: usize, scratch: usize, staging: usize) -> Result<Vec<Vec<Piece>>> {
    // The words and the copied bytes `r` rows of expert i take on each card, as `Card::layout` has them, and lists for every launch.
    let takes = |i: usize, r: usize| {
        let (mut words, mut copies) = (vec![0usize; cards], vec![0usize; cards]);
        let [g, u, d] = at[i];
        if g == u { words[g] += 2 * r * nf; } else { for c in [g, u] { if c != d { words[c] += r * nf; } } }
        words[d] += r * nl + if g != u { 2 * r * nf } else if d != g { r * nf } else { 0 };
        for k in 0..3 {
            words[at[i][k]] += 4 * r.div_ceil(GEMM_BM) + if k < 2 { r } else { 0 };
            if !held[i][k] { copies[at[i][k]] += bytes[i][k].next_multiple_of(64); }
        }
        (words, copies)
    };
    let (mut done, mut wave, mut used) = (vec![], vec![], (vec![0; cards], vec![0; cards]));
    for i in 0..at.len() {
        let mut from = 0;
        while from < rows[i] {
            let fits = |used: &(Vec<usize>, Vec<usize>), r: usize| {
                let (w, c) = takes(i, r);
                // A word more, so that the lists can begin on 8 bytes.
                (0..cards).all(|k| used.0[k] + w[k] < scratch && used.1[k] + c[k] <= staging)
            };
            let mut r = rows[i] - from;
            if !fits(&used, r) {
                if !wave.is_empty() { done.push(std::mem::take(&mut wave)); used = (vec![0; cards], vec![0; cards]); continue; }
                r = (1..r.div_ceil(GEMM_BM)).rev().map(|n| n * GEMM_BM).find(|&r| fits(&used, r)).with_context(|| format!("the matrices or {} rows of one expert do not fit what the cards keep for them", r.min(GEMM_BM)))?;
            }
            let (w, c) = takes(i, r);
            for k in 0..cards { used.0[k] += w[k]; used.1[k] += c[k]; }
            wave.push((i, from..from + r));
            from += r;
        }
    }
    if !wave.is_empty() { done.push(wave); }
    Ok(done)
}

impl Dev {
    /// `swiglu_chunk` bit for bit, its matrices on whatever cards: per token of `x` the weighted sum of its experts' down rows. Expert i runs
    /// `pairs[i]`; a token has up to `k` experts. An error where the arithmetic would have to change; then nothing is left running on a card
    /// that can still say so (`drain`), and no result may be used.
    pub(in crate::deepseek) fn chunk_exact(&mut self, experts: &[[Mat; 3]], pairs: &[Vec<Row>], x: &[f32], k: usize, lim: f32) -> Result<Vec<f32>> {
        self.whole()?;
        let y = self.chunk_on_cards(experts, pairs, x, k, lim);
        if y.is_err() { self.drain(); }
        y
    }
    fn chunk_on_cards(&self, experts: &[[Mat; 3]], pairs: &[Vec<Row>], x: &[f32], k: usize, lim: f32) -> Result<Vec<f32>> {
        let [g, u, d] = experts.first().context("no experts")?;
        let (nf, nl, nt) = (g.rows, d.rows, x.len() / g.cols);
        ensure!(lim > 0.0 && x.len() == nt * g.cols && (u.rows, u.cols, d.cols) == (nf, g.cols, nf), "experts of shapes that do not fit");
        // One card's batch takes one form a side, and its kernels know no scale.
        ensure!(experts.iter().all(|e| e.iter().zip([g, u, d]).all(|(m, f)| (m.ty, m.rows, m.cols) == (f.ty, f.rows, f.cols))), "experts of several forms in a chunk");
        ensure!(experts.iter().flatten().all(|m| m.scale == 1.0), "a scaled expert matrix in a chunk");
        let (most, scratch) = self.parts.iter().fold((usize::MAX, usize::MAX), |(x, y), p| (x.min(p.x.len() / 4), y.min(p.y.len() / 4)));
        ensure!(x.len() <= most, "{nt} tokens in a chunk, and the cards take {}", most / g.cols);
        ensure!(pairs.len() == experts.len() && pairs.iter().all(|p| !p.is_empty()), "an expert without rows");
        let mut of = vec![None; nt * k];
        for (i, p) in pairs.iter().enumerate() { for (j, &(t, s, w)) in p.iter().enumerate() {
            ensure!(t < nt && s < k && of[t * k + s].is_none(), "expert {i} at place {s} of token {t}");
            of[t * k + s] = Some((i, j, w));
        } }
        let at = self.places(experts)?;
        let (rows, held): (Vec<usize>, Vec<[bool; 3]>) = (pairs.iter().map(Vec::len).collect(), experts.iter().map(|e| [0, 1, 2].map(|k| e[k].gpu != Some(STAGED))).collect());
        let bytes: Vec<[usize; 3]> = experts.iter().map(|e| [0, 1, 2].map(|k| e[k].data.len())).collect();
        let staging = self.parts.iter().map(|p| p.slots.lock().unwrap().len()).min().unwrap_or(0);
        let waves = waves(&at, &rows, &held, &bytes, [nf, nl], self.parts.len(), scratch, staging)?;
        // What a GEMM keeps of its input grows before the first launch and not between two.
        for (c, p) in self.parts.iter().enumerate() {
            let needs = |m: &Mat, n: usize| p.be.reserve_gemm_x(&GpuTensor::new(m.ty, m.rows, m.cols, Buf::new(0, 0, ())), n);
            let down = waves.iter().map(|w| w.iter().filter(|(i, _)| at[*i][2] == c).map(|(_, r)| r.len()).sum()).max().unwrap_or(0);
            let first = at.iter().any(|a| a[0] == c || a[1] == c);
            for (m, n) in [(g, if first { nt } else { 0 }), (u, if first { nt } else { 0 }), (d, down)] {
                if n > 0 { needs(m, n).with_context(|| format!("GPU {}: a chunk's input", p.device))?; }
            }
        }
        // The waves' down rows, and per expert its first row in each, which of them that is, and where it starts there.
        let (mut downs, mut pieces): (Vec<Vec<f32>>, Vec<Vec<(usize, usize, usize)>>) = (vec![], vec![vec![]; experts.len()]);
        let (mut given, mut moved, mut copied) = (vec![false; self.parts.len()], 0, 0);
        for wave in &waves {
            let mats: Vec<[Mat; 3]> = wave.iter().map(|(i, _)| experts[*i]).collect();
            let on: Vec<[usize; 3]> = wave.iter().map(|(i, _)| at[*i]).collect();
            let tokens: Vec<Vec<i32>> = wave.iter().map(|(i, r)| pairs[*i][r.clone()].iter().map(|p| p.0 as i32).collect()).collect();
            let has = given.clone();
            for a in &on { given[a[0]] = true; given[a[1]] = true; }
            moved += self.run_batch(&mats, &on, wave.iter().map(|w| w.1.len()).collect(), |c| (!has[c]).then_some(x), lim, Kernels::Chunk(&tokens, nt), &mut |ids, r| {
                let mut from = 0;
                for e in ids { let (i, rows) = &wave[e]; pieces[*i].push((rows.start, downs.len(), from)); from += rows.len() * nl; }
                downs.push(r);
            })?;
            copied += wave.iter().flat_map(|(i, _)| (0..3).filter(|&k| !held[*i][k]).map(|k| bytes[*i][k])).sum::<usize>();
        }
        let row = |i: usize, j: usize| -> &[f32] {
            let &(start, at, from) = pieces[i].iter().rfind(|p| p.0 <= j).unwrap();
            &downs[at][from + (j - start) * nl..][..nl]
        };
        let mut y = vec![0f32; nt * nl];
        y.par_chunks_exact_mut(nl).zip(of.par_chunks_exact(k)).for_each(|(y, of)| sum_fused(y, &of.iter().map(|o| o.map(|(i, j, w)| (w, row(i, j)))).collect::<Vec<_>>()));
        let mut ran = [0u64; 15];
        (ran[0], ran[1], ran[2], ran[3], ran[4]) = (experts.len() as u64, rows.iter().sum::<usize>() as u64, waves.len() as u64, moved as u64, copied as u64);
        for ((&[g, u, d], &r), b) in at.iter().zip(&rows).zip(&bytes) {
            let class = if g == u { (d != g) as usize } else if d == g { 2 } else if d == u { 3 } else { 4 };
            let apart: &[usize] = [&[][..], &[2], &[1], &[0], &[0, 1]][class];
            ran[5] += apart.iter().filter(|&&k| b[k] < 2 * 4 * nf * r).count() as u64;
            ran[6 + class] += 1;
            ran[11 + [4, 32, GEMM_BM].iter().filter(|&&n| r > n).count()] += 1;
        }
        for (a, n) in CHUNKS.iter().zip(ran) { a.fetch_add(n, Relaxed); }
        Ok(y)
    }
}
