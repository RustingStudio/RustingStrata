use super::{Gpu, sys};
use std::sync::Mutex;

pub(super) enum Pin {
    Writable,
    Arena(u64),
}

// Portable registrations belong to the process. Each GPU needs its own device pointer and
// holds one reference until drop. Serialize the driver calls too, including the last unregister.
static ARENAS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

pub fn register_host_memory(gpu: &Gpu, p: usize, len: usize) -> anyhow::Result<Option<u64>> {
    gpu.ctx.bind_to_thread()?;
    let mut local = gpu.pinned.lock().unwrap();
    if let Some((_, _, Pin::Arena(dev))) = local.iter().find(|(s, n, _)| (*s, *n) == (p, len)) {
        return Ok(Some(*dev));
    }
    let mut arenas = ARENAS.lock().unwrap();
    let existing = arenas.iter_mut().find(|(s, n, _)| (*s, *n) == (p, len));
    if existing.is_none() {
        let flags = sys::CU_MEMHOSTREGISTER_DEVICEMAP | sys::CU_MEMHOSTREGISTER_PORTABLE;
        let r = unsafe { sys::cuMemHostRegister_v2(p as *mut _, len, flags) };
        if r != sys::CUresult::CUDA_SUCCESS {
            crate::say!("host share: pinning {} MB failed ({r:?}); using pageable staging", len >> 20);
            return Ok(None);
        }
    }
    let mut dev = 0;
    let r = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev, p as *mut _, 0) };
    if r != sys::CUresult::CUDA_SUCCESS || dev == 0 {
        if existing.is_none() { unsafe { sys::cuMemHostUnregister(p as *mut _) }; }
        crate::say!("host share: mapping {} MB for CUDA kernels failed ({r:?})", len >> 20);
        return Ok(None);
    }
    if let Some((_, _, users)) = existing { *users += 1; }
    else { arenas.push((p, len, 1)); }
    local.push((p, len, Pin::Arena(dev)));
    Ok(Some(dev))
}

pub(super) fn release_arena(p: usize, len: usize) {
    let mut arenas = ARENAS.lock().unwrap();
    let i = arenas.iter().position(|&(s, n, _)| (s, n) == (p, len)).unwrap();
    arenas[i].2 -= 1;
    if arenas[i].2 == 0 {
        unsafe { sys::cuMemHostUnregister(p as *mut _) };
        arenas.swap_remove(i);
    }
}
