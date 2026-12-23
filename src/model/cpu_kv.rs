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
