//! What a prompt needs of the cards, asked for once, at load.

use super::*;

impl Dev {
    /// The rows of `n` that a launch of `m` takes: all, or as many whole tiles as fit the scratch.
    pub(super) fn piece(p: &Part, m: &Mat, n: usize) -> Result<usize> {
        let most = (p.x.len() / 4 / m.cols).min(p.y.len() / 4 / m.rows);
        if n <= most { return Ok(n); }
        ensure!(most >= GEMM_BM, "{GEMM_BM} rows of a {} x {} matrix do not fit the scratch", m.rows, m.cols);
        Ok(most / GEMM_BM * GEMM_BM)
    }
    /// The most tokens of `width` floats a chunk can have: its rows go up in one piece, and from 1,024 on a GEMM may take cuBLAS.
    pub(in crate::deepseek) fn most_tokens(&self, width: usize) -> usize { self.parts.iter().map(|p| p.x.len() / 4 / width).min().unwrap_or(0).min(1023) }
    /// What a chunk of `nt` tokens needs on the cards, taken at load so that no prompt finds it missing: the scratch of its attention
    /// (`attention[c]`, in bytes, where card c has layers) and what GEMMs keep of their input, for the projections `ms` and for experts of the
    /// form of `experts` on any card. An error names what can never run.
    pub(in crate::deepseek) fn reserve_chunk(&mut self, nt: usize, ms: &[Mat], experts: &[[Mat; 3]], attention: &[Option<[usize; 4]>]) -> Result<()> {
        self.whole()?;
        for m in ms {
            let p = &self.parts[self.part_of(m).context("a projection is not on a card")?];
            Self::piece(p, m, nt)?;
            if nt > 4 { p.be.reserve_gemm_x(self.tensor(m.gpu.unwrap()), nt).with_context(|| format!("GPU {}: the input of {nt} rows", p.device))?; }
        }
        for p in &self.parts {
            for [g, u, d] in experts {
                // Words of a tile with its lists, as `chunk::waves` counts them where all of an expert runs on one card.
                let (words, tile) = (2 * g.rows + d.rows, nt.min(GEMM_BM));
                ensure!(tile * words + 3 * 4 + 2 * tile < p.y.len() / 4, "{tile} rows of an expert do not fit the scratch");
                let needs = |m: &Mat, n: usize| p.be.reserve_gemm_x(&GpuTensor::new(m.ty, m.rows, m.cols, Buf::new(0, 0, ())), n);
                needs(g, nt).and_then(|_| needs(u, nt)).and_then(|_| needs(d, p.y.len() / 4 / (g.rows + d.rows))).with_context(|| format!("GPU {}: a chunk's input", p.device))?;
            }
        }
        for (p, sizes) in self.parts.iter().zip(attention) {
            if let Some(s) = sizes { sections(p, s).with_context(|| format!("GPU {}: {} MiB for the attention of {nt} tokens", p.device, s.iter().sum::<usize>() >> 20))?; }
        }
        Ok(())
    }
}
