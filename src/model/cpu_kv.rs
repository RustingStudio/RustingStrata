/// Precision of CPU attention KV-cache storage (`State` / `LayerState::Attn`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuKvPrecision {
    F32,
    F16,
}

impl CpuKvPrecision {
    pub fn name(self) -> &'static str {
        match self { Self::F32 => "f32", Self::F16 => "f16" }
    }
    pub fn elem_bytes(self) -> usize {
        match self { Self::F32 => 4, Self::F16 => 2 }
    }
}

/// Backing storage for one CPU attention K or V cache tensor (`F32` reference or `F16` compact storage).
#[derive(Clone, Debug)]
pub enum KvBuf {
    F32(Vec<f32>),
    F16(Vec<half::f16>),
}

impl KvBuf {
    pub fn new(precision: CpuKvPrecision) -> Self {
        match precision {
            CpuKvPrecision::F32 => Self::F32(Vec::new()),
            CpuKvPrecision::F16 => Self::F16(Vec::new()),
        }
    }

    pub fn precision(&self) -> CpuKvPrecision {
        match self { Self::F32(_) => CpuKvPrecision::F32, Self::F16(_) => CpuKvPrecision::F16 }
    }

    pub fn len(&self) -> usize {
        match self { Self::F32(v) => v.len(), Self::F16(v) => v.len() }
    }

    pub fn is_empty(&self) -> bool { self.len() == 0 }

    pub fn capacity(&self) -> usize {
        match self { Self::F32(v) => v.capacity(), Self::F16(v) => v.capacity() }
    }

    pub fn logical_bytes(&self) -> usize {
        self.len() * self.precision().elem_bytes()
    }

    pub fn allocated_bytes(&self) -> usize {
        self.capacity() * self.precision().elem_bytes()
    }

    pub fn push_f32(&mut self, row: &[f32]) {
        match self {
            Self::F32(v) => v.extend_from_slice(row),
            Self::F16(v) => v.extend(row.iter().map(|&x| half::f16::from_f32(x))),
        }
    }

    pub fn reserve_exact(&mut self, additional: usize) {
        match self {
            Self::F32(v) => v.reserve_exact(additional),
            Self::F16(v) => v.reserve_exact(additional),
        }
    }

    pub fn write_slice_f32(&mut self, offset: usize, row: &[f32]) {
        match self {
            Self::F32(v) => v[offset..offset + row.len()].copy_from_slice(row),
            Self::F16(v) => {
                for (dst, &x) in v[offset..offset + row.len()].iter_mut().zip(row) {
                    *dst = half::f16::from_f32(x);
                }
            }
        }
    }

    pub fn write_row(&mut self, pos: usize, row: &[f32], window: usize) {
        super::swa::write_row(self, pos, row, window);
    }

    pub fn resize_zero(&mut self, new_len: usize) {
        match self {
            Self::F32(v) => v.resize(new_len, 0.0),
            Self::F16(v) => v.resize(new_len, half::f16::ZERO),
        }
    }

    pub fn set_f32(&mut self, index: usize, value: f32) {
        match self {
            Self::F32(v) => v[index] = value,
            Self::F16(v) => v[index] = half::f16::from_f32(value),
        }
    }

    pub fn row_to_f32(&self, offset: usize, len: usize) -> Vec<f32> {
        match self {
            Self::F32(v) => v[offset..offset + len].to_vec(),
            Self::F16(v) => v[offset..offset + len].iter().map(|x| x.to_f32()).collect(),
        }
    }

    /// Dot product of cached slice `self[offset..offset+q.len()]` with `q`, accumulated in F32.
    pub fn dot_slice(&self, offset: usize, q: &[f32]) -> f32 {
        match self {
            Self::F32(v) => q.iter().zip(&v[offset..offset + q.len()]).map(|(a, b)| a * b).sum(),
            Self::F16(v) => q.iter().zip(&v[offset..offset + q.len()]).map(|(a, b)| a * b.to_f32()).sum(),
        }
    }

    /// Accumulate `weight * self[offset..offset+out.len()]` into `out` in F32.
    pub fn axpy_slice(&self, offset: usize, weight: f32, out: &mut [f32]) {
        let n = out.len();
        match self {
            Self::F32(v) => {
                for (o, &vv) in out.iter_mut().zip(&v[offset..offset + n]) { *o += weight * vv; }
            }
            Self::F16(v) => {
                for (o, &vv) in out.iter_mut().zip(&v[offset..offset + n]) { *o += weight * vv.to_f32(); }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::model::{Model, State};
    use crate::testutil::make_qwen3;

    #[test]
    fn cpu_kv_f16_and_f32_storage_and_roundtrip() {
        let mut b32 = KvBuf::new(CpuKvPrecision::F32);
        let mut b16 = KvBuf::new(CpuKvPrecision::F16);
        let sample = [0.0f32, -0.0, 1.0, -1.5, 0.00012207031, 65504.0, 0.33333334, -42.25];
        b32.push_f32(&sample);
        b16.push_f32(&sample);
        assert_eq!(b32.precision().elem_bytes(), 4);
        assert_eq!(b16.precision().elem_bytes(), 2);
        assert_eq!(b32.logical_bytes(), sample.len() * 4);
        assert_eq!(b16.logical_bytes(), sample.len() * 2);
        assert!(b16.allocated_bytes() >= b16.logical_bytes());
        assert_eq!(b16.allocated_bytes() * 2, b32.allocated_bytes());

        let rt = b16.row_to_f32(0, sample.len());
        for (&orig, &got) in sample.iter().zip(&rt) {
            let want = half::f16::from_f32(orig).to_f32();
            assert_eq!(got.to_bits(), want.to_bits());
        }
        let q = [0.5f32, -0.25, 1.0, 0.125, -2.0, 0.001, 3.0, -0.5];
        let dot16 = b16.dot_slice(0, &q);
        let dot_ref: f32 = q.iter().zip(&rt).map(|(a, b)| a * b).sum();
        assert_eq!(dot16.to_bits(), dot_ref.to_bits());
        let mut out = vec![0.0f32; sample.len()];
        b16.axpy_slice(0, 0.75, &mut out);
        for (o, r) in out.iter().zip(&rt) {
            assert_eq!(*o, 0.0 + 0.75 * r);
        }
    }

    #[test]
    fn cpu_kv_f16_matches_f32_within_tolerance_on_qwen3() {
        let p = std::env::temp_dir().join(format!("strata-cpu-kv-qwen3-{}.gguf", std::process::id()));
        make_qwen3(&p, 7);
        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();
        let prompt = [1u32, 2, 3, 4, 5, 6];
        let mut st32 = State::new_with_kv(&m.cfg, CpuKvPrecision::F32);
        let mut st16 = State::new_with_kv(&m.cfg, CpuKvPrecision::F16);

        let l32_pf = m.prefill(&mut st32, &prompt, &mut |_| {});
        let l16_pf = m.prefill(&mut st16, &prompt, &mut |_| {});
        let row_elems = m.cfg.n_head_kv * m.cfg.head_dim;
        let expected_f32 = 2 * m.cfg.n_layer * prompt.len() * row_elems * 4;
        let expected_f16 = 2 * m.cfg.n_layer * prompt.len() * row_elems * 2;
        assert_eq!(st32.kv_logical_bytes(), expected_f32);
        assert_eq!(st16.kv_logical_bytes(), expected_f16);
        assert!(st16.kv_allocated_bytes() < st32.kv_allocated_bytes());

        let max_pf = l32_pf.iter().zip(&l16_pf).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_pf < 2e-3, "prefill F16 vs F32 max diff {max_pf}");

        // The tiny fixture has eight tokens. Repeat the last token explicitly.
        let mut max_dec = 0.0f32;
        for tok in [7u32; 3] {
            let a = m.step(&mut st32, tok);
            let b = m.step(&mut st16, tok);
            max_dec = max_dec.max(a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max));
        }
        assert!(max_dec < 2e-3, "decode F16 vs F32 max diff {max_dec}");
        assert_eq!(st16.kv_logical_bytes(), 2 * m.cfg.n_layer * (prompt.len() + 3) * row_elems * 2);

        // A changing sequence also exercises the wider logit range of the first token.
        // Compare relative L2 here so a single absolute threshold does not depend on logit scale.
        for tok in [0u32, 1, 7] {
            let a = m.step(&mut st32, tok);
            let b = m.step(&mut st16, tok);
            let diff = a.iter().zip(&b).map(|(x, y)| (x - y).powi(2)).sum::<f32>();
            let norm = a.iter().map(|x| x * x).sum::<f32>();
            assert!((diff / norm).sqrt() < 2e-3, "relative error at token {tok}: {}", (diff / norm).sqrt());
            assert_eq!(crate::ops::argmax(&a), crate::ops::argmax(&b));
        }

        // Reset preserves F16 precision and releases prior rows.
        st16.reset(&m.cfg);
        assert_eq!(st16.kv_precision, CpuKvPrecision::F16);
        assert_eq!(st16.pos, 0);
        assert_eq!(st16.kv_logical_bytes(), 0);
        let l16_again = m.prefill(&mut st16, &prompt, &mut |_| {});
        assert_eq!(l16_again, l16_pf);
        let _ = std::fs::remove_file(&p);
    }
}
