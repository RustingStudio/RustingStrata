//! A K/V cache in host memory (`STRATA_KV_HOST`), all at once or, with `STRATA_KV_STEPS=1`, in steps:
//! address space for the whole window is reserved at the load, but RAM is taken and page-locked only as far as the chat
//! has come, and given back when a new one starts (on Linux; elsewhere the pages are only unpinned). Otherwise a long
//! window takes all of its RAM for a chat of any length, and again for every slot of `--parallel`. The idea follows
//! Strata (`kv_lazy.hpp`, `host_ranges.hpp`, MIT, github.com/Niko1221/Strata).
//!
//! The kernels see one array: every step is registered with the driver on its own, and the device address of a registered
//! page is its host address (checked for each step). A copy may not cross from one registration into the next, so
//! `Gpu::pieces` cuts copies there.

use super::sys;
use std::sync::Mutex;

/// Registrations start and end on 2 MB pages (the CPU attention walks this memory: 4 KB pages cost it ~30 %).
const HP: usize = 2 << 20;

pub(super) struct HostKv {
    _map: memmap2::MmapMut,
    pub(super) host: usize,
    len: usize,
    /// What steps are rounded to: `HP`, or 4 KB when the first one is smaller than that (tests).
    unit: usize,
    /// (offset, bytes) of each registration, in order and without gaps from 0.
    pins: Mutex<Vec<(usize, usize)>>,
}

#[cfg(target_os = "linux")]
mod pages {
    unsafe extern "C" {
        fn mprotect(addr: *mut std::ffi::c_void, len: usize, prot: i32) -> i32;
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    }
    /// Pages past the last step cannot be touched: a stray read stops here instead of quietly taking RAM.
    pub fn open(at: usize, len: usize, on: bool) -> bool { unsafe { mprotect(at as *mut _, len, if on { 3 } else { 0 }) == 0 } }
    /// Give the pages back (MADV_DONTNEED); the next touch finds zeros.
    pub fn drop(at: usize, len: usize) { unsafe { madvise(at as *mut _, len, 4); } }
}
#[cfg(not(target_os = "linux"))]
mod pages {
    pub fn open(_: usize, _: usize, _: bool) -> bool { true }
    pub fn drop(_: usize, _: usize) {}
}

fn register(at: usize, len: usize) -> anyhow::Result<u64> {
    let flags = sys::CU_MEMHOSTREGISTER_DEVICEMAP | sys::CU_MEMHOSTREGISTER_PORTABLE;
    let r = unsafe { sys::cuMemHostRegister_v2(at as *mut _, len, flags) };
    anyhow::ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuMemHostRegister of {} MB: {r:?}", len >> 20);
    let mut dev = 0;
    let r = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev, at as *mut _, 0) };
    if r != sys::CUresult::CUDA_SUCCESS {
        unsafe { let _ = sys::cuMemHostUnregister(at as *mut _); }
        anyhow::bail!("cuMemHostGetDevicePointer: {r:?}");
    }
    Ok(dev)
}

impl HostKv {
    /// `bytes` of host memory with its first `start` bytes ready, and its device address. All of it (`start` = `bytes`) is
    /// also what a driver gets whose device addresses are not the host's: steps would not line up there.
    pub(super) fn new(bytes: usize, start: usize) -> anyhow::Result<(HostKv, u64)> {
        let len = bytes.max(1).next_multiple_of(HP);
        let mut map = memmap2::MmapMut::map_anon(len + HP)?;
        #[cfg(target_os = "linux")]
        let _ = map.advise(memmap2::Advice::HugePage);
        let host = (map.as_mut_ptr() as usize).next_multiple_of(HP);
        let unit = if start < HP { 4096 } else { HP };
        // All of it asked for: the whole registration, up to the end of the last huge page.
        let first = if start >= bytes { len } else { start.max(1).next_multiple_of(unit).min(len) };
        unsafe { std::ptr::write_bytes(host as *mut u8, 0, first) };
        let mut dev = register(host, first)?;
        // From here a failure drops `kv`, which unregisters the ranges before the mapping goes.
        let kv = HostKv { _map: map, host, len, unit, pins: Mutex::new(vec![(0, first)]) };
        if first < len && dev != host as u64 {
            crate::say!("K/V in host memory: this driver maps it at another address, so the whole window is taken at once (STRATA_KV_STEPS)");
            let mut pins = kv.pins.lock().unwrap();
            unsafe { let _ = sys::cuMemHostUnregister(host as *mut _); }
            pins.clear();
            unsafe { std::ptr::write_bytes((host + first) as *mut u8, 0, len - first) };
            dev = register(host, len)?;
            pins.push((0, len));
            drop(pins);
        } else if first < len {
            pages::open(host + first, len - first, false);
        }
        Ok((kv, dev))
    }

    pub(super) fn ready(&self) -> usize { self.pins.lock().unwrap().last().map_or(0, |p| p.0 + p.1) }

    /// More RAM, so that the first `bytes` are ready.
    pub(super) fn need(&self, bytes: usize) -> anyhow::Result<()> {
        let mut pins = self.pins.lock().unwrap();
        let have = pins.last().map_or(0, |p| p.0 + p.1);
        if bytes <= have { return Ok(()); }
        // At least an eighth more than now: a long chat ends with a few dozen registrations, not hundreds.
        let to = bytes.max(have + have / 8).next_multiple_of(self.unit).min(self.len);
        let (at, n) = (self.host + have, to - have);
        anyhow::ensure!(bytes <= self.len && pages::open(at, n, true), "K/V in host memory: no room for {} MB", bytes >> 20);
        unsafe { std::ptr::write_bytes(at as *mut u8, 0, n) };
        match register(at, n) {
            Ok(dev) if dev == at as u64 => { pins.push((have, n)); Ok(()) }
            Ok(_) => {
                unsafe { let _ = sys::cuMemHostUnregister(at as *mut _); }
                pages::drop(at, n);
                anyhow::bail!("K/V in host memory: the driver put a step at another address; set STRATA_KV_STEPS=0")
            }
            Err(e) => { pages::drop(at, n); pages::open(at, n, false); Err(e.context("K/V in host memory: no RAM for a longer chat (lower --ctx)")) }
        }
    }

    /// Give back the steps past the first `bytes`; the first step stays. Nothing queued may still use them.
    pub(super) fn trim(&self, bytes: usize) {
        let mut pins = self.pins.lock().unwrap();
        while pins.len() > 1 && pins.last().is_some_and(|p| p.0 >= bytes) {
            let (at, n) = pins.pop().unwrap();
            unsafe { let _ = sys::cuMemHostUnregister((self.host + at) as *mut _); }
            pages::drop(self.host + at, n);
            pages::open(self.host + at, n, false);
        }
    }

    /// Bytes from offset `at` to the end of the registration that holds it (0: not ready).
    pub(super) fn run(&self, at: usize) -> usize {
        self.pins.lock().unwrap().iter().find(|p| p.0 <= at && at < p.0 + p.1).map_or(0, |p| p.0 + p.1 - at)
    }
}

impl Drop for HostKv {
    fn drop(&mut self) {
        for (at, _) in self.pins.lock().unwrap().drain(..) { unsafe { let _ = sys::cuMemHostUnregister((self.host + at) as *mut _); } }
        // The guard goes before the mapping is unmapped as a whole.
        pages::open(self.host, self.len, true);
    }
}
