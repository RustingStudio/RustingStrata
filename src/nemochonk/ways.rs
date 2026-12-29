//! How a prompt chunk's experts that are not in VRAM divide between the card, which has to copy them first, and the CPU,
//! where the chunk runs without the expert cache's loan (`Lend`): after papillon's `Ways::on_cpu`.

/// What the chunks before measured of the CPU.
#[derive(Clone, Copy, Debug)]
pub(super) struct Split {
    /// CPU seconds for one token through a byte of expert weights.
    host: f64,
}

/// Bytes a second of the copies from registered pages (PCIe 3.0 x16, RX 9070 XT, beside the kernels).
const RATE: f64 = 13e9;
/// The weight of a new measurement.
const NEW: f64 = 0.2;

impl Default for Split {
    fn default() -> Self { Split { host: 1.0 / 150e9 } }
}

impl Split {
    /// How many of a layer's missed experts (their tokens, ascending) the CPU runs while the card copies the others: as many
    /// as it is through with before the copies end, and none with more than `most` tokens. `bytes`: an expert's.
    pub fn on_cpu(&self, uses: &[usize], bytes: usize, most: usize) -> usize {
        let copy = bytes as f64 / RATE;
        let mut cpu = 0.0;
        for (i, &u) in uses.iter().enumerate() {
            cpu += self.host * (u * bytes) as f64;
            if u > most || cpu > copy * (uses.len() - i - 1) as f64 { return i; }
        }
        uses.len()
    }

    /// The CPU took `secs` for `work` bytes of weights times tokens.
    pub fn ran(&mut self, secs: f64, work: f64) {
        if work > 0.0 { self.host += NEW * ((secs / work).clamp(1e-13, 1e-9) - self.host); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXPERT: usize = 3_340_000;

    #[test]
    fn the_cpu_takes_what_it_ends_with_the_copies() {
        // One token of an expert on the CPU takes half as long as its copy.
        let s = Split { host: 0.5 / RATE };
        let ones = [1; 30];
        assert_eq!(s.on_cpu(&ones, EXPERT, 24), 19);
        assert_eq!(s.on_cpu(&ones, EXPERT, 0), 0, "none asked for");
        assert_eq!(s.on_cpu(&[1, 1, 2, 30, 30, 30, 30, 30], EXPERT, 24), 3);
        assert_eq!(s.on_cpu(&[], EXPERT, 24), 0);
    }

    #[test]
    fn a_slower_cpu_gets_less() {
        let mut s = Split::default();
        let uses: Vec<usize> = (0..200).map(|i| 1 + i / 8).collect();
        let before = s.on_cpu(&uses, EXPERT, 64);
        for _ in 0..20 { s.ran(1.0, 20e9); }
        assert!(s.on_cpu(&uses, EXPERT, 64) < before);
        s.ran(1.0, 0.0);
        assert!((s.host * 20e9 - 1.0).abs() < 0.05, "{s:?}");
    }
}
