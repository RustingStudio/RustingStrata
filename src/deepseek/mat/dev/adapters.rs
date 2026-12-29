//! The device half of `mat::lora`: the factors on the GPUs that have the matrices.
use super::*;
use crate::backend::{Adapter, Factors};
use std::{collections::HashMap, sync::Arc};

impl Dev {
    /// Put factors on the GPU of each matrix that has one, counted against its weight budget. Returns them with the GPU's number, and
    /// the bytes they take on each. See `mat::lora::Attached::new`.
    #[allow(clippy::type_complexity)]
    pub(in crate::deepseek::mat) fn set_adapters(&mut self, list: &[(Mat, Arc<Factors>)], meet: &HashMap<usize, usize>) -> anyhow::Result<(Vec<Option<(usize, Arc<Adapter>)>>, Vec<(usize, usize)>)> {
        let (mut out, mut bytes) = (vec![None; list.len()], vec![]);
        for d in 0..self.parts.len() {
            let here: Vec<usize> = (0..list.len()).filter(|&i| self.part_of(&list[i].0) == Some(d)).collect();
            if here.is_empty() { continue; }
            let p = &mut self.parts[d];
            let of: Vec<_> = here.iter().map(|&i| (list[i].0.rows, list[i].0.cols, &*list[i].1)).collect();
            let (on, n) = Adapter::upload(&*p.be, &of)?;
            let n = n + p.be.adapter_steps().unwrap().reserve(&*p.be, meet)?;
            p.bytes += n;
            bytes.push((d, n));
            for (i, a) in here.into_iter().zip(on) {
                if let Some(id) = list[i].0.gpu.filter(|&id| id != STAGED) { p.ts[(id & (1 << SHIFT) - 1) as usize].adapter = Some(a.clone()); }
                out[i] = Some((d, a));
            }
        }
        Ok((out, bytes))
    }

    /// Take these factors off the resident matrices (their numbers) and `bytes` out of the budgets.
    pub(in crate::deepseek::mat) fn drop_adapters(&mut self, gone: &[(Option<u32>, Arc<Adapter>)], bytes: &[(usize, usize)]) {
        let mut ours = false;
        for (id, a) in gone {
            let Some(id) = id.filter(|&id| id != STAGED) else { continue };
            // The GPU path may have closed and opened again: the number is another matrix's then.
            if let Some(t) = self.parts.get_mut(gpu_of(id)).and_then(|p| p.ts.get_mut((id & (1 << SHIFT) - 1) as usize))
                && t.adapter.as_ref().is_some_and(|on| Arc::ptr_eq(on, a)) { t.adapter = None; ours = true; }
        }
        if ours { for &(d, n) in bytes { self.parts[d].bytes -= n; } }
    }
}
