//! What `STRATA_DS_REPRODUCIBLE` needs of the cards: memory taken at load, and an end to a prompt or step that leaves nothing running.

use super::*;
use anyhow::{Context, Result, ensure};
use crate::backend::GEMM_BM;
mod load;

impl Dev {
    /// Whether every GPU is a CUDA card of one kind.
    pub(in crate::deepseek) fn equal_cuda_cards(&self) -> bool {
        self.parts.iter().all(|p| p.be.name() == "cuda" && p.be.device() == self.parts[0].be.device())
    }
    /// Room on each card to copy up `bytes` of expert matrices, taken once at load.
    pub(in crate::deepseek) fn reserve_staging(&mut self, bytes: usize) -> Result<()> {
        self.whole()?;
        for p in &self.parts {
            let mut s = p.slots.lock().unwrap();
            if s.len() < bytes { *s = p.be.alloc(bytes).with_context(|| format!("GPU {}: {} MiB for expert matrices", p.device, bytes >> 20))?; }
        }
        self.confirmed = true;
        Ok(())
    }
    /// Wait for everything queued, on every card. One that cannot say its work has ended gets none again: later requests are refused.
    pub(in crate::deepseek) fn drain(&mut self) {
        if self.broken.is_some() { return; }
        for d in 0..self.parts.len() { if let Err(e) = self.parts[d].be.sync_freed() { self.give_up(d, e); } }
    }
    fn give_up(&mut self, d: usize, e: anyhow::Error) {
        let device = self.parts[d].device;
        self.broken.get_or_insert_with(|| format!("GPU {device} did not finish its work ({e:#}); reload the model"));
    }
    /// An error, and nothing asked of any card, once one was given up on: what it runs may still use the buffers.
    fn whole(&self) -> Result<()> { self.broken.as_ref().map_or(Ok(()), |why| Err(anyhow::anyhow!("{why}"))) }
    /// Bytes that the attention on card `d` still has to allocate: for `rows` key rows of `per` bytes under `key`, as `rows_room` asks for them,
    /// and for `scratch` bytes side by side.
    pub(in crate::deepseek) fn attention_lacks(&self, d: usize, key: usize, rows: usize, per: usize, scratch: usize) -> usize {
        let keys = if self.kv.get(&key).is_some_and(|k| k.0.len() >= rows * per) { 0 } else { Self::rows_bytes(rows, per) };
        keys + if self.parts[d].scr.lock().unwrap().len() >= scratch { 0 } else { scratch }
    }
    /// Whether a card was given up on.
    pub(in crate::deepseek) fn given_up(&self) -> bool { self.broken.is_some() }
    /// Wait for everything, then give up expert slots of GPU `d` for `bytes`. False, and nothing given up, when a card cannot say its
    /// work has ended.
    pub(in crate::deepseek) fn give_up_slots(&mut self, d: usize, bytes: usize) -> bool {
        if self.broken.is_none() { self.drain(); }
        if self.broken.is_none() {
            self.release(d, bytes);
            // Freed memory is there again once the card has been waited for.
            if let Err(e) = self.parts[d].be.sync_freed() { self.give_up(d, e); }
        }
        self.broken.is_none()
    }
}

/// End this prompt or step without a result, with nothing left running: `why` goes to the client, once.
pub(in crate::deepseek) fn fail(why: String) {
    if let Some(d) = get() {
        let mut d = d.lock().unwrap();
        d.drain();
        d.lost.get_or_insert(why);
    }
}
/// An error if these GPUs were given up on. A model that is loaded while they are still open would get them again (`dev::get`): only
/// `dev::free` ends that.
pub(in crate::deepseek) fn usable() -> Result<()> { broken().map_or(Ok(()), |why| Err(anyhow::anyhow!("{why}"))) }
/// Why the GPUs take no more work, if so.
pub(in crate::deepseek) fn broken() -> Option<String> { opened().and_then(|d| d.lock().unwrap_or_else(|e| e.into_inner()).broken.clone()) }
