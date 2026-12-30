//! For tests on a GPU short of memory. Also a module of the tests in `src/deepseek/resident.rs`.
use cudarc::driver::{DriverError, sys::CUresult};

/// How much larger than asked the free block may be.
pub const SLACK: usize = 16 << 20;

/// An allocation, or None where the GPU is out of memory. Any other error is not a refusal: it panics with its own text.
pub fn fit<B>(alloc: anyhow::Result<B>) -> Option<B> {
    match alloc {
        Ok(b) => Some(b),
        Err(e) if e.downcast_ref::<DriverError>().is_some_and(|e| e.0 == CUresult::CUDA_ERROR_OUT_OF_MEMORY) => None,
        Err(e) => panic!("an allocation failed, not for want of memory: {e:?}"),
    }
}

/// Buffers that take a GPU's memory except for one block of `need` bytes. What a driver reports as free can lie in pieces or
/// belong to its pool, so nothing here relies on that figure: the block is set aside first, the others get smaller as they
/// are refused, and at the end the block must fit and `SLACK` more must not.
pub fn ballast<B>(need: usize, alloc: impl Fn(usize) -> anyhow::Result<B>, sync: impl Fn()) -> Result<Vec<B>, String> {
    sync();
    let block = fit(alloc(need)).ok_or_else(|| format!("no block of {need} bytes to set aside"))?;
    let (mut others, mut piece) = (vec![], 1 << 30);
    while piece >= 2 << 20 {
        if let Some(b) = fit(alloc(piece)) { others.push(b); } else { piece /= 2; }
    }
    drop(block);
    let fits = |bytes| { sync(); fit(alloc(bytes)).is_some() };
    let (block, more) = (fits(need), fits(need + SLACK));
    sync();
    if block && !more { return Ok(others); }
    Err(format!("{} other buffers; a block of {need} bytes fits: {block}, one of {SLACK} more: {more}", others.len()))
}
