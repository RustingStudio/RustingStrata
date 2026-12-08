use super::{Gpu, sys};

pub fn register_host_memory(gpu: &Gpu, p: usize, len: usize) -> anyhow::Result<Option<u64>> {
    gpu.ctx.bind_to_thread()?;
    let flags = sys::CU_MEMHOSTREGISTER_DEVICEMAP | sys::CU_MEMHOSTREGISTER_PORTABLE;
    let r = unsafe { sys::cuMemHostRegister_v2(p as *mut _, len, flags) };
    if r != sys::CUresult::CUDA_SUCCESS {
        crate::say!(
            "host share: pinning {} MB failed ({r:?}); every missed expert stays on the CPU",
            len >> 20
        );
        return Ok(None);
    }
    let mut dev = 0;
    let r = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev, p as *mut _, 0) };
    if r != sys::CUresult::CUDA_SUCCESS || dev == 0 {
        unsafe { sys::cuMemHostUnregister(p as *mut _) };
        crate::say!(
            "host share: mapping {} MB for CUDA kernels failed ({r:?})",
            len >> 20
        );
        return Ok(None);
    }
    gpu.pinned.lock().unwrap().push((p, len, false));
    Ok(Some(dev))
}
