//! The projections of several rows that a prompt makes, with the kernels main takes where nothing is refused, or an error.

use super::*;

/// What prompts' projections did since the last reading: those cut for the scratch, and their pieces; then launches that a card took, each
/// counted there: GEMMs of up to four rows, and `gemvn`.
pub(in crate::deepseek) static LAUNCHED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `n` rows of `w` from float `x` of the input scratch to float `y` of the output's, through `gemvn` if `few`, else the GEMM.
fn launch(p: &Part, w: &GpuTensor, few: bool, n: usize, x: usize, y: usize) -> Result<()> {
    let (x, y) = (p.x.addr() + 4 * x as u64, p.y.addr() + 4 * y as u64);
    if few {
        p.be.gemvn(w, x, w.cols, y, w.rows, n)?;
        LAUNCHED[3].fetch_add(1, Relaxed);
    } else {
        p.be.gemm_dense(w, n, x, w.cols, y, w.rows, 0)?;
        if n <= 4 { LAUNCHED[2].fetch_add(1, Relaxed); }
    }
    Ok(())
}

impl Dev {
    /// `rows` of a matrix on its card. The number of rows decides the kernel before anything is cut: up to four go through `gemvn`, more through
    /// the GEMM, and so does a short rest of them. Where they do not fit the scratch, pieces of whole 128-row tiles go one after another.
    pub(in crate::deepseek) fn rows_exact(&self, m: &Mat, xs: &[&[f32]]) -> Result<Vec<f32>> {
        self.whole()?;
        let id = m.gpu.filter(|&i| i != STAGED).context("a projection is not on a card")?;
        let (p, w, n) = (&self.parts[gpu_of(id)], self.tensor(id), xs.len());
        ensure!(n > 0 && xs.iter().all(|x| x.len() == m.cols), "{n} rows of another width than {}", m.cols);
        let step = Self::piece(p, m, n)?;
        let few = n <= 4 && step == n;
        let mut y = Vec::with_capacity(n * m.rows);
        for xs in xs.chunks(step) {
            p.be.put(&xs.concat(), &p.x, 0)?;
            launch(p, w, few, xs.len(), 0, 0)?;
            trip();
            let r: Vec<f32> = p.be.get(&p.y, 0, xs.len() * m.rows)?;
            if step == n { return Ok(r); }
            y.extend(r);
        }
        LAUNCHED[0].fetch_add(1, Relaxed);
        LAUNCHED[1].fetch_add(n.div_ceil(step) as u64, Relaxed);
        Ok(y)
    }
    /// `rows_many`: job i runs its matrix on its own rows of `x`. Jobs that fit the scratch together are one round trip; one that does not fit
    /// alone goes through `rows_exact`. Each job's own number of rows decides its kernel.
    pub(in crate::deepseek) fn rows_many_exact(&self, jobs: &[(Mat, usize)], x: &[f32]) -> Result<Vec<f32>> {
        self.whole()?;
        ensure!(jobs.iter().all(|(m, _)| m.gpu.is_some_and(|i| i != STAGED)), "a projection is not on a card");
        let (mut y, mut i, mut at) = (Vec::with_capacity(jobs.iter().map(|(m, n)| n * m.rows).sum()), 0, 0);
        while i < jobs.len() {
            let card = self.part_of(&jobs[i].0);
            let p = &self.parts[card.unwrap()];
            let (mut j, mut nx, mut ny) = (i, 0, 0);
            while let Some((m, n)) = jobs.get(j) && self.part_of(m) == card && nx + n * m.cols <= p.x.len() / 4 && ny + n * m.rows <= p.y.len() / 4 { (nx, ny, j) = (nx + n * m.cols, ny + n * m.rows, j + 1); }
            if j == i {
                let (m, n) = &jobs[i];
                (nx, j) = (n * m.cols, i + 1);
                y.extend(self.rows_exact(m, &x[at..at + nx].chunks_exact(m.cols).collect::<Vec<_>>())?);
            } else {
                p.be.put(&x[at..at + nx], &p.x, 0)?;
                let (mut xo, mut yo) = (0, 0);
                for (m, n) in &jobs[i..j] {
                    launch(p, self.tensor(m.gpu.unwrap()), *n <= 4, *n, xo, yo)?;
                    (xo, yo) = (xo + n * m.cols, yo + n * m.rows);
                }
                trip();
                y.extend(p.be.get::<f32>(&p.y, 0, yo)?);
            }
            (i, at) = (j, at + nx);
        }
        Ok(y)
    }
}
