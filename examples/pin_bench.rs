//! Bounds a pinned host-RAM expert tier: 1 GB of a model file's bytes sent to the card in 4 MB pieces, (a) through
//! a 64 MB pinned ring (memcpy from the mapped file, then DMA, as `Gpu::htod`) or (b) by DMA straight from a pinned
//! copy, each alone and while 11 threads read 5 GB of the same file (a stand-in for the CPU experts of a prefill).
//!     cargo run --release --example pin_bench -- <model.gguf> [staged GB, default 5]
use cudarc::driver::{CudaContext, result};
use std::collections::VecDeque;
use std::time::Instant;

const GB: usize = 1 << 30;
const PIECE: usize = 4 << 20;
const RING: usize = 64 << 20;

fn cpu_read(d: &[u8], threads: usize) -> u64 {
    let n = d.len() / threads;
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|t| s.spawn(move || {
            let c = &d[t * n..(t + 1) * n];
            let (_, w, _) = unsafe { c.align_to::<u64>() };
            w.iter().fold(0u64, |a, &x| a ^ x)
        })).collect();
        hs.into_iter().map(|h| h.join().unwrap()).fold(0, |a, x| a ^ x)
    })
}

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let f = std::fs::File::open(&a[1])?;
    let staged: usize = a.get(2).and_then(|v| v.parse().ok()).unwrap_or(5);
    let m = unsafe { memmap2::Mmap::map(&f)? };
    let src = &m[4 * GB..5 * GB];
    let cpu = &m[8 * GB..13 * GB];
    // Warm both regions.
    std::hint::black_box(cpu_read(src, 11) ^ cpu_read(cpu, 11));

    let ctx = CudaContext::new(0)?;
    let st = ctx.default_stream();
    let dev = st.alloc_zeros::<u8>(GB)?;
    let dptr = { use cudarc::driver::DevicePtr; let (p, _g) = dev.device_ptr(&st); p };
    let mut ring = unsafe { ctx.alloc_pinned::<u8>(RING)? };
    let rbase = ring.as_mut_ptr()? as usize;
    let mut pin = unsafe { ctx.alloc_pinned::<u8>(GB)? };
    let pbase = pin.as_mut_ptr()? as usize;
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), pbase as *mut u8, GB) };

    let ring_pass = || -> anyhow::Result<()> {
        let mut head = 0usize;
        let mut busy: VecDeque<(usize, usize, cudarc::driver::CudaEvent)> = VecDeque::new();
        for (i, c) in src.chunks(PIECE).enumerate() {
            if head + c.len() > RING { head = 0; }
            let (x, y) = (head, head + c.len());
            while busy.iter().any(|&(s, e, _)| s < y && x < e) { busy.pop_front().unwrap().2.synchronize()?; }
            unsafe {
                let p = (rbase + x) as *mut u8;
                std::ptr::copy_nonoverlapping(c.as_ptr(), p, c.len());
                result::memcpy_htod_async(dptr + (i * PIECE) as u64, std::slice::from_raw_parts(p, c.len()), st.cu_stream())?;
            }
            busy.push_back((x, y, st.record_event(None)?));
            head = y;
        }
        Ok(st.synchronize()?)
    };
    let pin_pass = || -> anyhow::Result<()> {
        for i in 0..GB / PIECE {
            unsafe { result::memcpy_htod_async(dptr + (i * PIECE) as u64, std::slice::from_raw_parts((pbase + i * PIECE) as *const u8, PIECE), st.cu_stream())?; }
        }
        Ok(st.synchronize()?)
    };
    let stage = |pinned: bool| -> anyhow::Result<f64> {
        ctx.bind_to_thread()?;
        let t = Instant::now();
        for _ in 0..staged { if pinned { pin_pass()? } else { ring_pass()? } }
        Ok(t.elapsed().as_secs_f64() * 1e3)
    };
    let cpu_alone = || { let t = Instant::now(); std::hint::black_box(cpu_read(cpu, 11)); t.elapsed().as_secs_f64() * 1e3 };
    stage(false)?; stage(true)?;
    println!("staged {staged} GB in 4 MB pieces; CPU load reads 5 GB on 11 threads (times in ms)");
    for r in 0..3 {
        let c0 = cpu_alone();
        let (ra, pa) = (stage(false)?, stage(true)?);
        let both = |pinned: bool| -> anyhow::Result<(f64, f64)> {
            std::thread::scope(|s| {
                let h = s.spawn(|| stage(pinned));
                let c = cpu_alone();
                Ok((h.join().unwrap()?, c))
            })
        };
        let (rb, rc) = both(false)?;
        let (pb, pc) = both(true)?;
        println!("round {r}: alone cpu {c0:.0} ring {ra:.0} pinned {pa:.0} | together: ring {rb:.0} + cpu {rc:.0} ; pinned {pb:.0} + cpu {pc:.0}");
    }
    Ok(())
}
