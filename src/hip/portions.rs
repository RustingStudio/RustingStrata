//! `Backend::portions` on HIP's virtual memory management: an address range with VRAM mapped under its start.
//!
//! Each portion lies in an address reservation of its own, next to the one before, all of them made with the range. ROCm
//! 7.2.3 gives the memory of an unmapped portion back only with its reservation: with one reservation for the whole range,
//! nothing came back until the range went. Kernels run across two portions as across any other two pages, but the runtime
//! refuses a copy or a fill that crosses from one reservation into the next, so the backend splits those (`Pieces::split`).
use super::{CURRENT_DEV, drm_free, ffi};
use crate::backend::{FREE_SETTLE, Portions};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, RwLock};

/// What `Backend::bind_granule` says: the rows' ranges are as long as the context, and each granule is a reservation. A
/// multiple of the 2 MB a later runtime recommends (`hipMemGetAllocationGranularity`, RX 9070 XT).
pub(super) const GRANULE: usize = 4 << 20;

/// The portions that have memory, of every range of a device: start to end.
#[derive(Default)]
pub(super) struct Pieces(RwLock<std::collections::BTreeMap<u64, u64>>);

impl Pieces {
    /// Whether address `a` lies in one.
    pub(super) fn holds(&self, a: u64) -> bool {
        self.0.read().unwrap_or_else(|e| e.into_inner()).range(..=a).next_back().is_some_and(|x| a < *x.1)
    }
    /// Calls `f` with (offset, bytes) for the parts of a transfer of `n` bytes that touch one portion each at `a` and at `b`
    /// (the same address twice where only one side is on the card).
    pub(super) fn split(&self, a: u64, b: u64, n: usize, mut f: impl FnMut(usize, usize) -> anyhow::Result<()>) -> anyhow::Result<()> {
        let p = self.0.read().unwrap_or_else(|e| e.into_inner());
        if p.is_empty() { return f(0, n); }
        let left = |at: u64, n: usize| p.range(..=at).next_back().filter(|x| at < *x.1).map_or(n, |x| n.min((*x.1 - at) as usize));
        let mut o = 0;
        while o < n {
            let l = left(a + o as u64, n - o).min(left(b + o as u64, n - o));
            f(o, l)?;
            o += l;
        }
        Ok(())
    }
}

/// The memory of the first portions, and the end of the range's addresses: its length, or where some were lost
/// (`Range::cut`).
struct Held { mem: Vec<ffi::MemHandle>, end: usize }

pub(super) struct Range {
    hip: Arc<ffi::Hip>,
    device: i32,
    /// The card in sysfs (`drm_free`), whose count of free memory `unbind_from` waits for.
    card: (usize, Option<String>),
    addr: u64,
    /// The bytes asked for, and those reserved: whole granules.
    len: usize,
    full: usize,
    portion: usize,
    held: Mutex<Held>,
    all: Arc<Pieces>,
}
// SAFETY: the handles are the process's, and every use of them holds the lock.
unsafe impl Send for Range {}
unsafe impl Sync for Range {}

impl Range {
    /// None on a runtime without the entry points or a device without the support.
    pub(super) fn new(hip: &Arc<ffi::Hip>, device: usize, card: (usize, Option<String>), all: &Arc<Pieces>, bytes: usize, portion: usize) -> anyhow::Result<Option<Range>> {
        let device = device as i32;
        let Some(vm) = hip.vmm.as_ref().filter(|_| hip.attribute(ffi::ATTR_VMM, device).ok() == Some(1)) else { return Ok(None) };
        let (len, full, portion) = (bytes.max(1), bytes.max(1).next_multiple_of(GRANULE), portion.max(1).next_multiple_of(GRANULE));
        // The addresses are found with one reservation, given up for those of the portions. Another thread's mapping can
        // land there in between: then another place.
        for _ in 0..8 {
            let mut at: *mut c_void = std::ptr::null_mut();
            hip.check(unsafe { (vm.reserve)(&mut at, full, 0, std::ptr::null_mut(), 0) }, "hipMemAddressReserve")?;
            unsafe { (vm.free)(at, full) };
            let mut r = Range { hip: hip.clone(), device, card: card.clone(), addr: at as u64, len, full, portion, held: Mutex::new(Held { mem: vec![], end: 0 }), all: all.clone() };
            let end = (0..full).step_by(portion).find(|&off| !r.take(off)).unwrap_or(full);
            r.held.get_mut().unwrap().end = end;
            if end == full { return Ok(Some(r)); }
        }
        anyhow::bail!("no {} MiB of addresses in a row", len >> 20)
    }
    fn vm(&self) -> &ffi::Vmm { self.hip.vmm.as_ref().expect("a range has the entry points") }
    /// The calling thread's device (`Gpu::use_dev`): the memory is made on it.
    fn use_dev(&self) {
        CURRENT_DEV.with(|c| if c.get() != self.device && unsafe { (self.hip.set_device)(self.device) } == ffi::HIP_SUCCESS { c.set(self.device) });
    }
    fn lock(&self) -> std::sync::MutexGuard<'_, Held> { self.held.lock().unwrap_or_else(|e| e.into_inner()) }
    fn at(&self, off: usize) -> *mut c_void { (self.addr + off as u64) as *mut c_void }
    /// The bytes of the portion at offset `off`.
    fn size(&self, off: usize) -> usize { self.portion.min(self.full - off) }
    /// Reserves the addresses of the portion at `off`; false when something else in the process has them.
    fn take(&self, off: usize) -> bool {
        let (mut p, n): (*mut c_void, _) = (std::ptr::null_mut(), self.size(off));
        if unsafe { (self.vm().reserve)(&mut p, n, 0, self.at(off), 0) } != ffi::HIP_SUCCESS { return false; }
        if p == self.at(off) { return true; }
        unsafe { (self.vm().free)(p, n) };
        false
    }
    fn bound_of(&self, h: &Held) -> usize { (h.mem.len() * self.portion).min(self.len) }
    /// Where the next portion starts.
    fn next(&self, h: &Held) -> usize { h.mem.len() * self.portion }
    /// Memory for the next portion.
    fn extend(&self, h: &mut Held) -> anyhow::Result<()> {
        let (vm, off) = (self.vm(), self.next(h));
        anyhow::ensure!(off < h.end, "the range has no addresses behind {} MiB", off >> 20);
        let (to, n) = (self.at(off), self.size(off));
        let mut m: ffi::MemHandle = std::ptr::null_mut();
        self.hip.check(unsafe { (vm.create)(&mut m, n, &ffi::MemProp::on(self.device), 0) }, "hipMemCreate")?;
        if let Err(e) = self.hip.check(unsafe { (vm.map)(to, n, 0, m, 0) }, "hipMemMap") {
            unsafe { (vm.release)(m) };
            return Err(e);
        }
        if let Err(e) = self.hip.check(unsafe { (vm.set_access)(to, n, &ffi::MemAccess::rw(self.device), 1) }, "hipMemSetAccess") {
            unsafe { (vm.unmap)(to, n); (vm.release)(m) };
            return Err(e);
        }
        h.mem.push(m);
        self.all.0.write().unwrap_or_else(|e| e.into_inner()).insert(self.addr + off as u64, self.addr + (off + n) as u64);
        Ok(())
    }
    /// Gives the portions that start at `keep` or behind back, once no queue uses them, and with `again` reserves their
    /// addresses anew. Where another thread took those meanwhile, the range ends there from now on. Returns the bytes given
    /// back.
    fn cut(&self, h: &mut Held, keep: usize, again: bool) -> anyhow::Result<usize> {
        let had = self.bound_of(h);
        if h.mem.is_empty() || (h.mem.len() - 1) * self.portion < keep { return Ok(0); }
        self.use_dev();
        self.hip.check(unsafe { (self.vm().sync)() }, "hipDeviceSynchronize")?;
        while let Some(&m) = h.mem.last() && (h.mem.len() - 1) * self.portion >= keep {
            let off = (h.mem.len() - 1) * self.portion;
            let n = self.size(off);
            self.hip.check(unsafe { (self.vm().unmap)(self.at(off), n) }, "hipMemUnmap")?;
            self.all.0.write().unwrap_or_else(|e| e.into_inner()).remove(&(self.addr + off as u64));
            h.mem.pop();
            unsafe { (self.vm().release)(m); (self.vm().free)(self.at(off), n) };
            if again && !self.take(off) {
                crate::say!("warning: hip: something else took the addresses {} MiB into a range of {} MiB, which ends there now", off >> 20, self.len >> 20);
                self.lose(h, off);
            }
        }
        Ok(had - self.bound_of(h))
    }
    /// The addresses at `off` are gone: those behind it are given up too, so that `Drop` frees what is left as one row.
    fn lose(&self, h: &mut Held, off: usize) {
        for o in (off + self.portion..h.end).step_by(self.portion) { unsafe { (self.vm().free)(self.at(o), self.size(o)) }; }
        h.end = off;
    }
    fn free_now(&self) -> Option<usize> { drm_free(self.card.0, self.card.1.as_deref()) }
}

impl Portions for Range {
    fn addr(&self) -> u64 { self.addr }
    fn len(&self) -> usize { self.len }
    fn portion(&self) -> usize { self.portion }
    fn bound(&self) -> usize { self.bound_of(&self.lock()) }
    fn bind_while(&self, room: &mut dyn FnMut(usize) -> bool) -> anyhow::Result<()> {
        self.use_dev();
        let mut h = self.lock();
        while self.next(&h) < h.end && room(self.size(self.next(&h))) { self.extend(&mut h)?; }
        Ok(())
    }
    /// Portion by portion, each in its reservation; an error leaves what was bound before it (`Dev::rows_ensure` takes it
    /// back).
    fn bind_to(&self, end: usize) -> anyhow::Result<()> {
        anyhow::ensure!(end <= self.len, "{end} bytes of a range of {}", self.len);
        self.use_dev();
        let mut h = self.lock();
        while self.bound_of(&h) < end { self.extend(&mut h)?; }
        Ok(())
    }
    fn unbind_from(&self, keep: usize) -> anyhow::Result<()> {
        let mut h = self.lock();
        let before = self.free_now();
        let gone = self.cut(&mut h, keep, true)?;
        // Other processes may take some of it meanwhile, so most of it is enough.
        if gone > 0 && let Some(before) = before {
            let (want, t) = (before + gone - (gone / 8).min(64 << 20), std::time::Instant::now());
            while self.free_now().is_some_and(|f| f < want) && t.elapsed() < FREE_SETTLE { std::thread::sleep(std::time::Duration::from_millis(1)); }
        }
        Ok(())
    }
}

impl Drop for Range {
    fn drop(&mut self) {
        let mut h = self.lock();
        let had = self.next(&h);
        let _ = self.cut(&mut h, 0, false);
        for off in (had..h.end).step_by(self.portion) { unsafe { (self.vm().free)(self.at(off), self.size(off)) }; }
    }
}
