//! A read-only second home for the experts outside VRAM after the first prompt.
//! Keep the original file addresses as the cache keys, even after promotions.
use super::{Ffn, Mat, NemoModel};
use crate::backend::PinnedWeights;

#[derive(Default)]
pub(super) struct Cold {
    blocks: Vec<Box<dyn PinnedWeights>>,
    // File address -> block and byte offset. Projections are packed in upload order.
    at: std::collections::HashMap<usize, (usize, usize)>,
    layers: Vec<Option<usize>>,
    tried: bool,
}

impl Cold {
    // The pinned rows complement the GPU slots. Swapping the slots would put
    // evicted experts back on the disk path while the same bytes occupy RAM and VRAM.
    pub(super) fn active(&self) -> bool { !self.blocks.is_empty() }

    pub(super) fn layer(&self, il: usize) -> Option<&[u8]> {
        self.layers.get(il)?.map(|i| self.blocks[i].bytes())
    }

    pub(super) fn contains(&self, data: &[u8]) -> bool {
        self.at.contains_key(&(data.as_ptr() as usize))
    }

    pub(super) fn get<'b>(&'b self, m: Mat<'b>) -> Mat<'b> {
        Mat { data: self.source(m.data), ..m }
    }

    pub(super) fn source<'b>(&'b self, data: &'b [u8]) -> &'b [u8] {
        let Some(&(i, off)) = self.at.get(&(data.as_ptr() as usize)) else { return data };
        &self.blocks[i].bytes()[off..off + data.len()]
    }
}

impl Drop for Cold {
    fn drop(&mut self) {
        if self.blocks.is_empty() { return; }
        // A failed prompt can still have outstanding DMA on the side stream.
        if let Some(d) = crate::deepseek::mat::dev::opened() {
            let d = d.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = d.parts.first() && p.be.sync_freed().is_err() {
                std::mem::forget(std::mem::take(&mut self.blocks));
            }
        }
    }
}

impl NemoModel<'_> {
    pub(super) fn pin_cold(&mut self) {
        if self.cold.tried { return; }
        self.cold.tried = true;
        let Some(mib) = std::env::var("STRATA_NEMO_PIN_MIB").ok().and_then(|v| v.parse::<usize>().ok()) else { return };
        if mib == 0 || !super::fast() || self.homed || !self._homes.is_empty() { return; }
        let Some(dev) = crate::deepseek::mat::dev::opened() else { return };
        let d = dev.lock().unwrap();
        if d.parts.len() != 1 || d.parts[0].be.name() != "cuda" { return; }
        let be = &d.parts[0].be;
        let start = std::time::Instant::now();
        let ne = self.cfg.n_expert;
        let mut bytes = 0usize;
        let cap = mib.saturating_mul(1 << 20);
        self.cold.layers.resize(self.layers.len(), None);
        let reads = (!crate::weights::preloaded() && std::env::var_os("STRATA_DS_NOPREFETCH").is_none())
            .then(crate::weights::Prefetch::start);
        for (il, layer) in self.layers.iter().enumerate() {
            let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &layer.ffn else { continue };
            let mut rows = vec![];
            for e in 0..ne {
                let u = up_exps.expert_host(e, ne).data;
                let v = down_exps.expert_host(e, ne).data;
                if !d.resident(u) || !d.resident(v) { rows.extend([u, v]); }
            }
            if rows.is_empty() { continue; }
            let n: usize = rows.iter().map(|r| r.len()).sum();
            if n > cap - bytes || crate::memory::available_ram().is_none_or(|a| a < n as u64 + (3 << 30)) { break; }
            // The GGUF keeps ups and downs in separate stacks. Request the
            // pages in file order while the driver allocates the destination.
            if let Some(reader) = &reads {
                let mut ranges: Vec<_> = rows.iter().map(|r| (r.as_ptr() as usize, r.len())).collect();
                ranges.sort_unstable();
                reader.send(ranges);
            }
            let Ok(Some(block)) = be.pin_weights(&rows) else { break };
            let mut off = 0;
            for r in rows {
                self.cold.at.insert(r.as_ptr() as usize, (self.cold.blocks.len(), off));
                off += r.len();
            }
            self.cold.layers[il] = Some(self.cold.blocks.len());
            self.cold.blocks.push(block);
            bytes += n;
        }
        if bytes > 0 {
            crate::say!("NemoChonk: pinned {} MiB of off-card experts in {:.2}s, keeping the GPU placement", bytes >> 20, start.elapsed().as_secs_f64());
        } else {
            crate::say!("NemoChonk: no layer fit in pinned memory, keeping adaptive placement");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Block(Vec<u8>);
    impl PinnedWeights for Block {
        fn bytes(&self) -> &[u8] { &self.0 }
    }

    #[test]
    fn original_addresses_resolve_to_their_own_packed_rows() {
        let file = [8, 5, 2, 1, 3, 9];
        let mut cold = Cold::default();
        cold.blocks.push(Box::new(Block(vec![3, 9, 8, 5])));
        cold.layers = vec![None, Some(0)];
        cold.at.insert(file.as_ptr() as usize, (0, 2));
        cold.at.insert(file[4..].as_ptr() as usize, (0, 0));
        assert!(cold.layer(0).is_none());
        let block = cold.layer(1).unwrap();
        assert!(std::ptr::eq(cold.source(&file[..2]), &block[2..]));
        assert!(std::ptr::eq(cold.source(&file[4..]), &block[..2]));
        assert!(std::ptr::eq(cold.source(&file[2..4]), &file[2..4]));
        cold.blocks.clear();
    }
}
