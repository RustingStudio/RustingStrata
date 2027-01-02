//! Host pages registered with the GPU of the models that have their own forward (`mat::dev`), so an expert is copied to
//! the card straight from the mapped file, without the staging ring.
//!
//! A model keeps the `HostPins` it got from `register`; dropping it releases the pages while the file is still mapped.
use super::mat::dev;
use crate::backend::Backend;
use std::sync::Arc;

/// Address and length of one registration.
type Range = (usize, usize);

/// The registrations of the open device, kept in `Dev`: closing the device forgets them, since its backend unregisters
/// what it holds. Each is shared by the `HostPins` that use it, and released with the last of them.
#[derive(Default)]
pub(crate) struct PinTable(Vec<Arc<Range>>);

impl PinTable {
    /// Registers the pages of `tensors`, up to the first range the backend refuses; the error says why it stopped. A
    /// backend that takes not even the first range registers no host memory (Vulkan), which is no error.
    fn pin(&mut self, be: &dyn Backend, tensors: &[&[u8]]) -> (Vec<Arc<Range>>, anyhow::Result<()>) {
        let mut held = vec![];
        for (start, len) in ranges(tensors, be.pin_cold_only()) {
            if let Some(r) = self.0.iter().find(|r| r.0 <= start && start + len <= r.0 + r.1) {
                if !held.iter().any(|h| Arc::ptr_eq(h, r)) { held.push(r.clone()); }
                continue;
            }
            // SAFETY: each page holds bytes of a tensor that `HostPins` borrows, so it stays mapped until `release`. CUDA
            // gets the tensors' own bytes (`ranges`).
            match unsafe { be.pin_host_at(start, len) } {
                Ok(true) => {
                    let r = Arc::new((start, len));
                    self.0.push(r.clone());
                    held.push(r);
                }
                Ok(false) if held.is_empty() => return (held, Ok(())),
                Ok(false) => return (held, Err(anyhow::anyhow!("the backend did not register the pages"))),
                Err(e) => return (held, Err(e)),
            }
        }
        (held, Ok(()))
    }

    /// Gives `held` back and unregisters what no other holder uses. Ranges of a device closed since are not in the
    /// table, and nothing is done for them.
    fn release(&mut self, be: &dyn Backend, held: Vec<Arc<Range>>) {
        let mut synced = false;
        for r in held {
            let Some(i) = self.0.iter().position(|t| Arc::ptr_eq(t, &r)) else { continue };
            // The table's reference and this one.
            if Arc::strong_count(&r) > 2 { continue; }
            // A queued copy may still read the pages.
            if !synced { let _ = be.sync(); synced = true; }
            be.unpin_host_at(r.0, r.1);
            self.0.swap_remove(i);
        }
    }
}

/// What to register for `tensors`. Neighbouring tensors share a page, and HIP rounds a range outward and may refuse one
/// that overlaps another, so ranges with a common page become one. With `per_tensor` (CUDA, `Backend::pin_cold_only`)
/// each tensor stays a range of its own: the backend rounds inward, and its fallback copies a whole range at once.
pub(crate) fn ranges(tensors: &[&[u8]], per_tensor: bool) -> Vec<Range> {
    let raw = tensors.iter().filter(|t| !t.is_empty()).map(|t| (t.as_ptr() as usize, t.len()));
    if per_tensor { return raw.collect(); }
    let mut pages: Vec<(usize, usize)> = raw.map(|(a, n)| crate::gguf::page_range(a, n)).collect();
    pages.sort_unstable();
    let mut out: Vec<(usize, usize)> = vec![];
    for (s, e) in pages {
        match out.last_mut() {
            // Ranges that only touch stay apart: they may be two files mapped side by side.
            Some(last) if s < last.1 => last.1 = last.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out.into_iter().map(|(s, e)| (s, e - s)).collect()
}

/// Tensors of a mapped file registered with the first GPU, until this is dropped. It borrows the mapping, so the pages
/// cannot be unmapped first.
///
/// On CUDA the drop does not unregister: `Backend::unpin_host` there leaves file pages alone, and they stay registered
/// until the last `Gpu` goes. If that changes, `PinTable::release` has to wait for every GPU, not only the first: a CUDA
/// registration is valid on all cards, and each may still be copying from the pages.
///
/// Neither `register` nor the drop may run while the caller holds the device lock (`dev::get`).
#[derive(Default)]
pub struct HostPins<'a> {
    held: Vec<Arc<Range>>,
    _map: std::marker::PhantomData<&'a [u8]>,
}

impl<'a> HostPins<'a> {
    /// Registers `tensors` up to the first refusal, which comes back as the error beside what was registered; copies
    /// from the rest go through the staging ring. Opens the device if it is not open. Empty, without an error, when there
    /// is no GPU or its backend registers no host memory.
    pub fn register(tensors: &[&'a [u8]]) -> (HostPins<'a>, anyhow::Result<()>) {
        let Some(d) = dev::get() else { return (HostPins::default(), Ok(())) };
        let mut d = d.lock().unwrap();
        let dev::Dev { parts, pins, .. } = &mut *d;
        let Some(p) = parts.first() else { return (HostPins::default(), Ok(())) };
        let (held, r) = pins.pin(&*p.be, tensors);
        (HostPins { held, _map: std::marker::PhantomData }, r)
    }

    /// Whether a model should register its experts' pages: `STRATA_MLOCK_EXPERTS` with a model that fits in RAM, on a
    /// backend whose registration cannot copy the pages into RAM (`pin_cold_only`: CUDA, whose GeForce fallback remaps
    /// them). `own` is the model's older variable, which asks for it whatever the backend and the model's size.
    pub fn wanted(own: bool) -> bool {
        own || crate::weights::mlock_experts_on() && crate::weights::fits_ram()
            && dev::get().is_some_and(|d| d.lock().unwrap().parts.first().is_some_and(|p| !p.be.pin_cold_only()))
    }

    /// `register` for a model's experts, which says how much was registered and why it stopped.
    pub fn register_experts(tensors: &[&'a [u8]]) -> HostPins<'a> {
        let t0 = std::time::Instant::now();
        let (pins, r) = Self::register(tensors);
        if let Err(e) = r { crate::say!("warning: registering the expert pages stopped ({e:#}); the rest stage through the ring"); }
        if pins.bytes() > 0 { crate::say!("expert pages: registered {} MB with the device in {:.1} s (staging copies DMA from them)", pins.bytes() >> 20, t0.elapsed().as_secs_f64()); }
        pins
    }

    /// Bytes registered, in whole pages where the backend takes whole pages.
    pub fn bytes(&self) -> usize { self.held.iter().map(|r| r.1).sum() }
}

impl Drop for HostPins<'_> {
    fn drop(&mut self) {
        if self.held.is_empty() { return; }
        let mut d = dev::lock_as_is();
        let dev::Dev { parts, pins, .. } = &mut *d;
        if let Some(p) = parts.first() { pins.release(&*p.be, std::mem::take(&mut self.held)); }
    }
}

/// Whether the first GPU copies `data` straight from its pages. False while the device is closed; never opens it.
pub fn is_registered(data: &[u8]) -> bool {
    dev::lock_as_is().parts.first().is_some_and(|p| p.be.host_is_pinned(data))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert_cache::tests::StubPin;

    fn page_size() -> usize { crate::gguf::sys_page_size() }
    /// Zeroed memory and the offset of its first whole page.
    fn mem(pages: usize) -> (Vec<u8>, usize) {
        let page = page_size();
        let v = vec![0u8; (pages + 2) * page];
        let at = v.as_ptr().align_offset(page);
        (v, at)
    }

    #[test]
    fn tensors_that_share_a_page_become_one_range() {
        let page = page_size();
        let (v, at) = mem(8);
        let t = |off: usize, n: usize| &v[at + off..at + off + n];
        let base = t(0, 1).as_ptr() as usize;
        // The first two share page 1; the third starts where their pages end; the fourth is empty.
        let ts = [t(page + 100, page), t(10, page + 50), t(3 * page, page), t(6 * page, 0)];
        assert_eq!(ranges(&ts, false), [(base, 3 * page), (base + 3 * page, page)]);
        assert_eq!(ranges(&ts, true), [(base + page + 100, page), (base + 10, page + 50), (base + 3 * page, page)]);
    }

    #[test]
    fn pages_stay_registered_until_the_last_holder_goes() {
        let page = page_size();
        let (v, at) = mem(4);
        let (whole, part) = (&v[at..at + 3 * page], &v[at + page..at + 2 * page]);
        let be = StubPin::new(|_| Ok(true), vec![]);
        let mut t = PinTable::default();
        let (a, _) = t.pin(&be, &[whole]);
        let (b, _) = t.pin(&be, &[part]);
        assert_eq!(be.pinned.lock().unwrap().len(), 1, "the second model uses the first one's registration");
        t.release(&be, a);
        assert_eq!(be.left_pinned(), 1, "the second model still copies from these pages");
        t.release(&be, b);
        assert_eq!(be.left_pinned(), 0);
        assert!(t.0.is_empty());
    }

    /// The range handed to the backend covers the whole last page, past the end of the tensor's allocation.
    #[test]
    fn a_tensor_that_ends_within_a_page_registers_the_whole_page() {
        let page = page_size();
        let layout = std::alloc::Layout::from_size_align(page + 100, page).unwrap();
        // SAFETY: a non-zero size; freed below with the same layout, after the last use of `tensor`.
        let p = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!p.is_null());
        let tensor = unsafe { std::slice::from_raw_parts(p, page + 100) };
        let be = StubPin::new(|_| Ok(true), vec![]);
        let mut t = PinTable::default();
        let (held, r) = t.pin(&be, &[tensor]);
        assert!(r.is_ok());
        assert_eq!(*be.pinned.lock().unwrap(), [(p as usize, 2 * page)]);
        t.release(&be, held);
        assert_eq!(be.left_pinned(), 0, "released as the same range");
        unsafe { std::alloc::dealloc(p, layout) };
    }

    #[test]
    fn a_refusal_partway_keeps_and_releases_what_was_registered() {
        let page = page_size();
        let (v, at) = mem(6);
        let ts = [&v[at..at + page], &v[at + 2 * page..at + 3 * page], &v[at + 4 * page..at + 5 * page]];
        let second = ts[1].as_ptr() as usize;
        for err in [false, true] {
            let be = StubPin::new(move |p| if p != second { Ok(true) } else if err { Err(anyhow::anyhow!("out of resources")) } else { Ok(false) }, vec![]);
            let mut t = PinTable::default();
            let (held, r) = t.pin(&be, &ts);
            assert!(r.is_err());
            assert_eq!((held.len(), be.left_pinned()), (1, 1), "it stops at the refusal");
            t.release(&be, held);
            assert_eq!(be.left_pinned(), 0);
        }
    }

    #[test]
    fn a_backend_without_registration_is_no_error() {
        let (v, at) = mem(1);
        let be = StubPin::new(|_| Ok(false), vec![]);
        let (held, r) = PinTable::default().pin(&be, &[&v[at..at + page_size()]]);
        assert!(r.is_ok() && held.is_empty());
    }

    /// The device was closed and opened again, and a new model registered the same pages: the old holder must not
    /// release them.
    #[test]
    fn a_holder_from_a_closed_device_releases_nothing() {
        let (v, at) = mem(2);
        let ts = [&v[at..at + page_size()]];
        let (old, new) = (StubPin::new(|_| Ok(true), vec![]), StubPin::new(|_| Ok(true), vec![]));
        let (a, _) = PinTable::default().pin(&old, &ts);
        let mut t = PinTable::default();
        let (b, _) = t.pin(&new, &ts);
        t.release(&new, a);
        assert_eq!(new.left_pinned(), 1);
        t.release(&new, b);
        assert_eq!(new.left_pinned(), 0);
    }
}
