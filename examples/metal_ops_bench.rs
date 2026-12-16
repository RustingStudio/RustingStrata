//! Metal backend operator and memory-bandwidth benchmarks.
//!
//! Run on macOS with:
//!   cargo run --release --offline --example metal_ops_bench

fn main() -> anyhow::Result<()> {
    #[cfg(not(target_os = "macos"))]
    {
        anyhow::bail!("metal_ops_bench requires macOS");
    }

    #[cfg(target_os = "macos")]
    {
        macos::run()
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use rusting_strata::backend::{att_gqa_min, Backend, Buf, GpuTensor, WeightUse, ATT_SPLITS};
    use rusting_strata::metal::Metal;
    use rusting_strata::quant::GgmlType;
    use rusting_strata::weights::Tensor;
    use std::time::{Duration, Instant};

    const STREAM_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct StreamArgs { uint64_t src_ptr; uint64_t out_ptr; uint32_t n_vec4; uint32_t _pad; };
kernel void stream_read_u4(
    constant StreamArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]])
{
    const device uint4* p = (const device uint4*)a.src_ptr;
    uint4 acc = uint4(0);
    for (uint i = gid; i < a.n_vec4; i += gsz) acc ^= p[i];
    if ((gid & 63u) == 0u) {
        ((device uint*)a.out_ptr)[gid >> 6] = acc.x ^ acc.y ^ acc.z ^ acc.w;
    }
}
"#;

    fn struct_bytes<T: Copy>(v: &T) -> &[u8] {
        unsafe { std::slice::from_raw_parts((v as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
    }

    fn median_ns(mut v: Vec<u128>) -> u128 {
        v.sort_unstable();
        v[v.len() / 2]
    }

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        let num: f64 = a.iter().zip(b).map(|(&x, &y)| { let d = f64::from(x - y); d * d }).sum();
        let den: f64 = b.iter().map(|&y| { let d = f64::from(y); d * d }).sum();
        (num / den.max(1e-30)).sqrt() as f32
    }

    fn make_x(n: usize) -> Vec<f32> {
        (0..n).map(|i| ((i as f32 * 0.6180339887).fract() - 0.5) * 1.6).collect()
    }

    fn make_synth_weights(ty: GgmlType, rows: usize, cols: usize) -> Vec<u8> {
        let be = ty.block_elems();
        let bb = ty.block_bytes();
        assert_eq!(cols % be, 0);
        let nblk = cols / be;
        let mut out = vec![0u8; rows * nblk * bb];
        let f16b = |v: f32| half::f16::from_f32(v).to_le_bytes();
        for b in 0..nblk {
            let v = ((b % 17) as f32 - 8.0) * 0.04;
            match ty {
                GgmlType::F32 => out[b * 4..b * 4 + 4].copy_from_slice(&v.to_le_bytes()),
                GgmlType::F16 => out[b * 2..b * 2 + 2].copy_from_slice(&f16b(v)),
                GgmlType::BF16 => out[b * 2..b * 2 + 2].copy_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes()),
                GgmlType::Q4_0 => {
                    let d = &mut out[b * 18..b * 18 + 18];
                    d[0..2].copy_from_slice(&f16b(0.05));
                    for i in 0..16 { d[2 + i] = ((b + i) & 0x77) as u8; }
                }
                GgmlType::Q8_0 => {
                    let d = &mut out[b * 34..b * 34 + 34];
                    d[0..2].copy_from_slice(&f16b(0.025));
                    for i in 0..32 { d[2 + i] = (((b * 7 + i * 3) % 60) as i32 - 30) as i8 as u8; }
                }
                GgmlType::Q4K => {
                    let d = &mut out[b * 144..b * 144 + 144];
                    d[0..2].copy_from_slice(&f16b(0.05));
                    d[2..4].copy_from_slice(&f16b(0.03));
                    for i in 0..12 { d[4 + i] = ((b + i * 5) % 45 + 5) as u8; }
                    for i in 0..128 { d[16 + i] = ((b * 13 + i * 7) & 0xFF) as u8; }
                }
                GgmlType::Q5K => {
                    let d = &mut out[b * 176..b * 176 + 176];
                    d[0..2].copy_from_slice(&f16b(0.05));
                    d[2..4].copy_from_slice(&f16b(0.02));
                    for i in 0..12 { d[4 + i] = ((b + i * 5) % 45 + 5) as u8; }
                    for i in 0..32 { d[16 + i] = ((b * 7 + i) & 0xFF) as u8; }
                    for i in 0..128 { d[48 + i] = ((b * 11 + i * 3) & 0xFF) as u8; }
                }
                GgmlType::Q6K => {
                    let d = &mut out[b * 210..b * 210 + 210];
                    for i in 0..128 { d[i] = ((b * 5 + i * 9) & 0xFF) as u8; }
                    for i in 0..64 { d[128 + i] = ((b * 11 + i * 3) & 0xFF) as u8; }
                    for i in 0..16 { d[192 + i] = (((b + i) % 31) as i32 - 15) as i8 as u8; }
                    d[208..210].copy_from_slice(&f16b(0.03));
                }
                _ => unreachable!(),
            }
        }
        // Replicate row 0 pattern across all rows quickly with slight per-row variation on first byte/element.
        let row_bytes = nblk * bb;
        for r in 1..rows {
            let dst = r * row_bytes;
            out.copy_within(0..row_bytes, dst);
            if ty == GgmlType::F32 {
                let v = (((r * 13) % 19) as f32 - 9.0) * 0.04;
                out[dst..dst + 4].copy_from_slice(&v.to_le_bytes());
            } else if ty == GgmlType::Q6K {
                out[dst + 192] = ((r % 31) as i32 - 15) as i8 as u8;
            }
        }
        out
    }

    fn as_seen_q8_32(x: &[f32]) -> Vec<f32> {
        x.chunks(32)
            .flat_map(|b| {
                let mx = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                let id = if mx > 0.0 { 127.0 / mx } else { 0.0 };
                b.iter().map(move |v| (v * id).round_ties_even() * (mx / 127.0))
            })
            .collect()
    }

    fn measure_stream(m: &Metal) -> anyhow::Result<f64> {
        let bytes = 512usize << 20;
        let buf = m.alloc(bytes)?;
        let out = m.alloc(4 * 65536)?;
        m.compile_library("p1_stream", STREAM_MSL)?;
        let (p, _) = m.get_pipeline("p1_stream", "stream_read_u4", &[], 256, 0)?;
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct StreamArgs { src_ptr: u64, out_ptr: u64, n_vec4: u32, _pad: u32 }
        let args = StreamArgs { src_ptr: buf.addr(), out_ptr: out.addr(), n_vec4: (bytes / 16) as u32, _pad: 0 };
        let grid = [16384usize, 1, 1];
        let threads = [256usize, 1, 1];
        for _ in 0..3 {
            m.dispatch_compiled(&p, struct_bytes(&args), grid, threads, 0)?;
            m.sync()?;
        }
        let mut gpu_ns = Vec::new();
        let mut wall_ns = Vec::new();
        for _ in 0..10 {
            let t0 = Instant::now();
            m.dispatch_compiled(&p, struct_bytes(&args), grid, threads, 0)?;
            let dt = m.sync_timed()?.unwrap();
            wall_ns.push(t0.elapsed().as_nanos());
            gpu_ns.push(dt.as_nanos());
        }
        let med_g = median_ns(gpu_ns);
        let med_w = median_ns(wall_ns);
        let gbs_g = bytes as f64 / med_g as f64;
        let gbs_w = bytes as f64 / med_w as f64;
        println!("  512 MiB uint4 stream: GPU={gbs_g:.2} GB/s ({:.3} ms), Wall={gbs_w:.2} GB/s ({:.3} ms)",
            med_g as f64 / 1e6, med_w as f64 / 1e6);
        Ok(gbs_g)
    }

    fn bench_gemv_matrix(stream_gbs: f64) -> anyhow::Result<()> {
        let types = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q8_0,
            GgmlType::Q6K,
            GgmlType::Q5K,
            GgmlType::Q4K,
            GgmlType::Q4_0,
        ];
        println!("\n[2] Cold-DRAM Ring GEMV Across Core Formats (Q8_32 XQ=1 vs F32 XQ=0)");
        for &force_xq in &[true, false] {
            let m = Metal::new_with_xq(0, force_xq)?;
            let mode_name = if force_xq { "Q8_32 (XQ=1)" } else { "F32 (XQ=0)" };
            println!("\n  --- {mode_name} ---");
            for &(rows, cols) in &[(4096usize, 4096usize), (14336usize, 4096usize)] {
                let x = make_x(cols);
                let bx = m.alloc(cols * 4)?;
                (&m as &dyn Backend).put(&x, &bx, 0)?;
                for &ty in &types {
                    if !force_xq && ty.float_x() {
                        continue; // float types read F32 directly regardless of force_xq
                    }
                    let w_bytes = make_synth_weights(ty, rows, cols);
                    let w_mib = w_bytes.len() as f64 / 1048576.0;
                    let ring_slots = (80usize << 20).div_ceil(w_bytes.len()).max(2);
                    let mut ring_w: Vec<GpuTensor> = Vec::with_capacity(ring_slots);
                    let mut ring_y: Vec<Buf> = Vec::with_capacity(ring_slots);
                    for _ in 0..ring_slots {
                        let t = Tensor { ty, rows, cols, data: &w_bytes, scale: 1.0 };
                        ring_w.push((&m as &dyn Backend).upload_with_use(&t, WeightUse::Matrix)?);
                        ring_y.push(m.alloc(rows * 4)?);
                    }
                    m.sync()?;

                    // Verify accuracy against CPU reference on slot 0
                    let t_ref = Tensor { ty, rows, cols, data: &w_bytes, scale: 1.0 };
                    let mut want = vec![0f32; rows];
                    let x_ref = if !ty.float_x() && force_xq { as_seen_q8_32(&x) } else { x.clone() };
                    t_ref.matvec(&x_ref, &mut want);
                    (&m as &dyn Backend).gemv(&ring_w[0], bx.addr(), ring_y[0].addr())?;
                    let got = (&m as &dyn Backend).get::<f32>(&ring_y[0], 0, rows)?;
                    let err = rel_l2(&got, &want);
                    assert!(err <= 1e-4, "{mode_name} {} {rows}x{cols}: rel_l2 {err} > 1e-4", ty.name());

                    let ring_ops = ring_slots.max(4);
                    let mut idx = 0usize;
                    let mut bar_ns = Vec::new();
                    for rep in 0..14 {
                        for _ in 0..ring_ops {
                            let s = idx % ring_slots;
                            idx += 1;
                            (&m as &dyn Backend).gemv(&ring_w[s], bx.addr(), ring_y[s].addr())?;
                        }
                        let dt = m.sync_timed()?.unwrap();
                        if rep >= 4 { bar_ns.push(dt.as_nanos() / ring_ops as u128); }
                    }
                    // Cap each unordered batch to `ring_slots` so every concurrent dispatch reads a distinct
                    // Cold-DRAM weight slot and writes a distinct output slot (no write-write hazard).
                    let bat_ops = ring_slots;
                    let mut bat_ns = Vec::new();
                    for rep in 0..14 {
                        (&m as &dyn Backend).batch(&mut || {
                            for _ in 0..bat_ops {
                                let s = idx % ring_slots;
                                idx += 1;
                                (&m as &dyn Backend).gemv(&ring_w[s], bx.addr(), ring_y[s].addr())?;
                            }
                            Ok(())
                        })?;
                        let dt = m.sync_timed()?.unwrap();
                        if rep >= 4 { bat_ns.push(dt.as_nanos() / bat_ops as u128); }
                    }
                    let med_bar = median_ns(bar_ns);
                    let med_bat = median_ns(bat_ns);
                    let gbs_bar = w_bytes.len() as f64 / med_bar as f64;
                    let gbs_bat = w_bytes.len() as f64 / med_bat as f64;
                    println!(
                        "  {:6} {rows:>5}x{cols} (W={w_mib:6.2} MiB x{ring_slots}): rel_l2={err:.2e}, bar={:6.2} us ({:6.2} GB/s, {:5.1}%), bat={:6.2} us ({:6.2} GB/s, {:5.1}%)",
                        ty.name(),
                        med_bar as f64 / 1e3, gbs_bar, 100.0 * gbs_bar / stream_gbs,
                        med_bat as f64 / 1e3, gbs_bat, 100.0 * gbs_bat / stream_gbs,
                    );
                    drop(ring_w);
                    drop(ring_y);
                    m.sync_freed()?;
                }
            }
        }
        Ok(())
    }

    fn bench_op<F: FnMut(usize) -> anyhow::Result<()>>(
        m: &Metal,
        stream_gbs: f64,
        name: &str,
        bytes_moved: usize,
        reps: usize,
        inner: usize,
        mut f: F,
    ) -> anyhow::Result<()> {
        for r in 0..reps {
            for k in 0..inner { f(r * inner + k)?; }
            m.sync()?;
        }
        let mut times = Vec::new();
        for r in 0..reps {
            for k in 0..inner { f(r * inner + k)?; }
            let dt = m.sync_timed()?.unwrap();
            times.push(dt.as_nanos() / inner as u128);
        }
        let med = median_ns(times);
        let gbs = bytes_moved as f64 / med as f64;
        println!("  {name:<36}: {:7.2} us/op, {:6.2} GB/s ({:5.1}% of stream)",
            med as f64 / 1e3, gbs, 100.0 * gbs / stream_gbs);
        Ok(())
    }

    fn bench_ops(stream_gbs: f64) -> anyhow::Result<()> {
        println!("\n[3] Core Operators Bandwidth & Latency");
        let m = Metal::new(0)?;
        let bk = &m as &dyn Backend;

        // 1. rms_norm / rms_norm_q
        for &(rows, n) in &[(1usize, 4096usize), (16, 4096), (1, 14336)] {
            let x = bk.alloc(rows * n * 4)?;
            let res = bk.alloc(rows * n * 4)?;
            let w = bk.alloc(n * 4)?;
            let out = bk.alloc(rows * n * 4)?;
            let xq = bk.alloc(rows * n * 9 / 8)?;
            let b_norm = (2 * rows * n + n) * 4;
            let b_norm_q = (3 * rows * n + n) * 4 + rows * n * 9 / 8;
            bench_op(&m, stream_gbs, &format!("rms_norm ({rows}x{n})"), b_norm, 10, 16, |_| {
                bk.rms_norm(x.addr(), n, w.addr(), out.addr(), n, n, rows, 1e-6)
            })?;
            bench_op(&m, stream_gbs, &format!("rms_norm_q+res ({rows}x{n})"), b_norm_q, 10, 16, |_| {
                bk.rms_norm_q(x.addr(), n, w.addr(), out.addr(), n, n, rows, 1e-6, xq.addr(), res.addr())
            })?;
        }

        // 2. rope_pairs & rms_norm_rope_kv & kv_store (32 heads x 128 hd, 8 kv heads x 128 hd)
        {
            let (nh, nkv, hd) = (32usize, 8usize, 128usize);
            let q = bk.alloc(nh * hd * 4)?;
            let k = bk.alloc(nkv * hd * 4)?;
            let v = bk.alloc(nkv * hd * 4)?;
            let kw = bk.alloc(hd * 4)?;
            let ko = bk.alloc(nkv * hd * 4)?;
            let kc = bk.alloc(1024 * nkv * hd * 2)?;
            let vc = bk.alloc(1024 * nkv * hd * 2)?;
            let step = bk.alloc(8)?;
            bk.put(&[128i32, 0], &step, 0)?;
            bench_op(&m, stream_gbs, "rope_pairs (32x128)", 2 * nh * hd * 4, 10, 16, |_| {
                bk.rope_pairs(q.addr(), hd, nh, nh, hd, step.addr(), 1e6, 0, hd / 2)
            })?;
            bench_op(&m, stream_gbs, "rms_norm_rope_kv (8x128)", (nkv * hd * 3 + hd) * 4 + nkv * hd * 4, 10, 16, |_| {
                bk.rms_norm_rope_kv(k.addr(), hd, kw.addr(), ko.addr(), hd, nkv, 1e-6, nkv, hd, step.addr(), 1e6, v.addr(), kc.addr(), vc.addr())
            })?;
            bench_op(&m, stream_gbs, "kv_store (1 tok x 8x128 F16)", nkv * hd * 12, 10, 16, |_| {
                bk.kv_store(k.addr(), v.addr(), kc.addr(), vc.addr(), nkv * hd, 1, step.addr(), hd)
            })?;
        }

        // 3. swiglu & add on cold buffers (16 MiB)
        {
            let n = 4 * 1024 * 1024usize;
            let a = bk.alloc(n * 4)?;
            let b = bk.alloc(n * 4)?;
            bench_op(&m, stream_gbs, "add (16 MiB, 4M f32)", n * 12, 10, 8, |_| bk.add(a.addr(), b.addr(), n))?;
            bench_op(&m, stream_gbs, "swiglu (16 MiB, 4M f32)", n * 12, 10, 8, |_| bk.swiglu(a.addr(), b.addr(), n))?;
        }

        // 4. argmax_rows (vocab 248,320 x 1..4)
        {
            let n = 248_320usize;
            for &rows in &[1usize, 4usize] {
                let x = bk.alloc(rows * n * 4)?;
                let o = bk.alloc(rows * 4)?;
                bench_op(&m, stream_gbs, &format!("argmax_rows ({rows}x{n})"), rows * n * 4, 10, 8, |_| {
                    bk.argmax_rows(x.addr(), n, rows, o.addr())
                })?;
            }
        }
        Ok(())
    }

    fn bench_attn_decode(stream_gbs: f64) -> anyhow::Result<()> {
        println!("\n[4] attn_decode_gq Long-Context Latency & KV Bandwidth");
        let m = Metal::new(0)?;
        let bk = &m as &dyn Backend;
        for &(nh, nkv, hd) in &[(32usize, 8usize, 128usize), (16usize, 2usize, 256usize)] {
            let max_pos = 32768usize;
            let q = bk.alloc(nh * hd * 4)?;
            let kc = bk.alloc((max_pos + 1) * nkv * hd * 2)?;
            let vc = bk.alloc((max_pos + 1) * nkv * hd * 2)?;
            let out = bk.alloc(nh * hd * 4)?;
            let part = bk.alloc(nh * ATT_SPLITS * (hd + 2) * 4)?;
            let step = bk.alloc(8)?;
            let scale = 1.0 / (hd as f32).sqrt();
            for &pos in &[512usize, 2048, 8192, 32768] {
                bk.put(&[(pos - 1) as i32, 0], &step, 0)?;
                let kv_bytes = pos * nkv * hd * 2 * 2; // F16 K + F16 V
                for &(gq_label, gq_min) in &[("G=1", i32::MAX), ("GQA", 0i32), ("auto", att_gqa_min())] {
                    for _ in 0..3 {
                        bk.attn_decode_gq(q.addr(), kc.addr(), vc.addr(), 0, out.addr(), part.addr(), step.addr(), nh, nkv, hd, scale, gq_min, 1, 0, 0)?;
                        m.sync()?;
                    }
                    let mut times = Vec::new();
                    let inner = if pos >= 16384 { 4 } else { 8 };
                    for _ in 0..10 {
                        for _ in 0..inner {
                            bk.attn_decode_gq(q.addr(), kc.addr(), vc.addr(), 0, out.addr(), part.addr(), step.addr(), nh, nkv, hd, scale, gq_min, 1, 0, 0)?;
                        }
                        let dt = m.sync_timed()?.unwrap_or(Duration::ZERO);
                        times.push(dt.as_nanos() / inner as u128);
                    }
                    let med = median_ns(times);
                    let gbs = kv_bytes as f64 / med as f64;
                    println!(
                        "  nh={nh:2} nkv={nkv} hd={hd:3} pos={pos:5} [{gq_label:4}] (KV={:6.2} MiB): {:7.2} us/op, KV={:6.2} GB/s ({:5.1}% of stream)",
                        kv_bytes as f64 / 1048576.0, med as f64 / 1e3, gbs, 100.0 * gbs / stream_gbs,
                    );
                }
            }
        }
        Ok(())
    }

    pub fn run() -> anyhow::Result<()> {
        println!("=== RustingStrata Metal Operator Benchmarks ===");
        println!("\n[1] Streaming Read Bandwidth Baseline");
        let stream_gbs = {
            let m = Metal::new(0)?;
            measure_stream(&m)?
        };
        bench_gemv_matrix(stream_gbs)?;
        bench_ops(stream_gbs)?;
        bench_attn_decode(stream_gbs)?;
        println!("\n=== Metal Benchmarks Complete ===");
        Ok(())
    }
}
