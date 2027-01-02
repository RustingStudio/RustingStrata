mod common;

#[test]
fn memory_ops_round_trip() {
    for (bk, g) in common::backends() {
        eprintln!("backend {bk}");
        let a = g.zeros::<f32>(8).unwrap();
        assert_eq!(a.len(), 32);
        assert_eq!(g.get::<f32>(&a, 0, 8).unwrap(), [0.0; 8]);
        g.put(&[1.0f32, 2.0, 3.0], &a, 2).unwrap();
        assert_eq!(g.get::<f32>(&a, 0, 6).unwrap(), [0.0, 0.0, 1.0, 2.0, 3.0, 0.0]);
        let b = g.zeros::<f32>(4).unwrap();
        g.dtod(&a, 8, &b, 4, 12).unwrap();
        assert_eq!(g.get::<f32>(&b, 0, 4).unwrap(), [0.0, 1.0, 2.0, 3.0]);
        g.memset(&a).unwrap();
        assert_eq!(g.get::<f32>(&a, 0, 8).unwrap(), [0.0; 8]);
        // A slice clears only its own bytes (issue 348: Vulkan cleared the whole buffer and wiped the experts).
        g.put(&[1u8; 32], &a, 0).unwrap();
        g.memset(&rusting_strata::backend::Buf::new(a.addr() + 8, 14, a.clone())).unwrap();
        let mut want = [1u8; 32];
        want[8..22].fill(0);
        assert_eq!(g.get::<u8>(&a, 0, 32).unwrap(), want, "{bk}");
        assert!(g.put(&[0f32; 9], &a, 0).is_err(), "a copy past the end must fail");
        let (free, total) = g.mem_info().unwrap();
        assert!(free > 0 && free <= total);
    }
}

/// `alloc_host_gpu_reads`: host memory the GPU reads over PCIe (HIP: non-coherent) has a device address and
/// round-trips through `htod`/`dtoh`.
#[test]
fn host_cache_gpu_reads_round_trip() {
    for (bk, g) in common::backends() {
        let len = 1 << 20;
        let Ok(b) = g.alloc_host_gpu_reads(len) else { eprintln!("{bk}: no host allocation"); continue };
        let src: Vec<u8> = (0..len).map(|i: usize| (i.wrapping_mul(31) ^ (i >> 8)) as u8).collect();
        g.htod(&src, &b, 0).unwrap();
        let mut dst = vec![0u8; len];
        g.dtoh(&b, 0, &mut dst).unwrap();
        assert_eq!(dst, src, "{bk}");
    }
}

/// A memset of more than 4 GiB clears its last bytes too. On RADV one vkCmdFillBuffer of that size stopped at 4 GiB,
/// so under --chunk dynamic the 16384-token prefill slab (4240 MB in the expert arena) kept old expert bytes past it,
/// and the combine added them into the zero-expected `mo` rows from 14304 on (NaN logits). The buffer is above
/// maxBufferSize, as the arena is; skips when under ~4.6 GB is free or the allocation is refused.
#[test]
fn memset_clears_past_4_gib() {
    let _g = common::gpu_lock();
    for (bk, g) in common::backends() {
        let bytes = (4usize << 30) + (2 << 20);
        if g.mem_info().is_ok_and(|(free, _)| free < bytes + (512 << 20)) { eprintln!("SKIP {bk}: too little free memory"); continue; }
        let a = match g.zeros::<u8>(bytes) { Ok(a) => a, Err(e) => { eprintln!("SKIP {bk}: {e:#}"); continue } };
        // A slice from byte 256, as the slab sits inside the arena: its end lies past 4 GiB from its start.
        g.put(&[0x7fu8; 1 << 20], &a, bytes - (1 << 20)).unwrap();
        g.memset(&rusting_strata::backend::Buf::new(a.addr() + 256, bytes - 256, a.clone())).unwrap();
        let tail = g.get::<u8>(&a, bytes - (1 << 20), 1 << 20).unwrap();
        assert!(tail.iter().all(|&b| b == 0), "{bk}: {} of the last 1 MiB not cleared", tail.iter().filter(|&&b| b != 0).count());
    }
}

/// The device timer that balances `--prefill-cpu`'s CPU share reads back. Built for CUDA 13, cudarc reads it with
/// cuEventElapsedTime_v2 (driver 570 and newer), which panicked on driver 550.
#[test]
fn device_timer_reads_back() {
    for (bk, g) in common::backends() {
        let Some(mut t) = g.device_timer().unwrap() else { continue };
        let a = g.zeros::<f32>(1 << 20).unwrap();
        g.memset(&a).unwrap();
        t.stop().unwrap();
        let d = t.elapsed().unwrap();
        assert!(d < std::time::Duration::from_secs(10), "{bk}: {d:?}");
    }
}

#[test]
fn large_copies_round_trip() {
    for (bk, g) in common::backends() {
        eprintln!("backend {bk}");
        let v: Vec<u32> = (0..20u32 << 20).map(|i| i.wrapping_mul(2654435761)).collect(); // 80 MB, past one staging chunk
        let a = g.zeros::<u32>(v.len() + 1).unwrap();
        g.put(&v, &a, 1).unwrap();
        let b = g.zeros::<u32>(v.len() + 1).unwrap();
        g.dtod(&a, 0, &b, 0, a.len()).unwrap();
        assert!(g.get::<u32>(&b, 1, v.len()).unwrap() == v);
    }
}

#[test]
fn graph_records_once_and_replays() {
    for (bk, g) in common::backends() {
        eprintln!("backend {bk}");
        if std::env::var_os("STRATA_NO_GRAPH").is_some() { return; }
        let (x, y) = (g.zeros::<f32>(4).unwrap(), g.zeros::<f32>(4).unwrap());
        g.put(&[1.0f32, 2.0, 3.0, 4.0], &y, 0).unwrap();
        let mut calls = 0;
        for _ in 0..3 { g.graph(5, &mut || { calls += 1; g.add(x.addr(), y.addr(), 4) }).unwrap(); }
        assert_eq!(calls, 1, "f runs only when recording");
        assert_eq!(g.get::<f32>(&x, 0, 4).unwrap(), [3.0, 6.0, 9.0, 12.0]);
        // A dropped graph is recorded again, and a drop of an unknown key does nothing.
        g.graph_drop(5).unwrap();
        g.graph_drop(6).unwrap();
        for _ in 0..2 { g.graph(5, &mut || { calls += 1; g.add(x.addr(), y.addr(), 4) }).unwrap(); }
        assert_eq!(calls, 2, "f runs again after the drop");
        assert_eq!(g.get::<f32>(&x, 0, 4).unwrap(), [5.0, 10.0, 15.0, 20.0]);
    }
}

#[test]
fn host_mailbox_is_shared_with_kernels() {
    for (bk, g) in common::backends() {
        eprintln!("backend {bk}");
        let ones = g.zeros::<f32>(4).unwrap();
        g.put(&[1.0f32; 4], &ones, 0).unwrap();
        for (mb, host) in [g.host_mailbox(4).unwrap(), g.host_mailbox_read(4).unwrap()] {
            unsafe { host.cast::<f32>().write_volatile(2.0) };
            g.add(mb.addr(), ones.addr(), 4).unwrap(); // the kernel reads and writes host memory
            g.sync().unwrap();
            let got: Vec<f32> = (0..4).map(|i| unsafe { host.cast::<f32>().add(i).read_volatile() }).collect();
            assert_eq!(got, [3.0, 1.0, 1.0, 1.0]);
        }
    }
}

/// The Workgroup shared-memory accounting of the committed SPIR-V: no model, no GPU, no pipeline.
/// `gemmi_dp`'s table arrays are sized by the weight type `T` and the super-block bytes `SBB`; its KS (16 or 32) is
/// the difference between the two values, the measured sizes of the committed SPIR-V.
#[test]
fn shared_memory_matches_the_committed_spirv() {
    let q2k = [0, 10, 84, 0, 0];  // T = Q2_K (10), SBB = 84: KS = 16
    let iq3s = [0, 21, 110, 0, 0];  // T = IQ3_S (21), SBB = 110: KS = 32
    assert_eq!(rusting_strata::vulkan::spv_smem::shared_bytes("gemmi_dp", &q2k, 0).unwrap(), 49152, "gemmi_dp with Q2_K");
    assert_eq!(rusting_strata::vulkan::spv_smem::shared_bytes("gemmi_dp", &iq3s, 0).unwrap(), 40960, "gemmi_dp with IQ3_S");
    // The COOP variant reads the IQ tables from the buffer too: a shared copy asked for 49168 bytes (Xid 13 on a V100).
    assert_eq!(rusting_strata::vulkan::spv_smem::shared_bytes("gemmi", &q2k, 0).unwrap(), 49152, "gemmi with Q2_K");
    assert_eq!(rusting_strata::vulkan::spv_smem::shared_bytes("gemmi_16", &q2k, 0).unwrap(), 40960, "gemmi_16 with Q2_K");
    assert_eq!(rusting_strata::vulkan::spv_smem::shared_bytes("gemmi_s_16", &q2k, 0).unwrap(), 20992, "gemmi_s_16 with Q2_K");
    // NemoChonk's 8-bit float expert GEMM: the larger, with 256-row tiles, is what `moe_f8_ok` asks of the device; of the int8 ones the down with 512-row tiles.
    for (name, bytes) in [("moe_f8", 31876), ("moe_f8_256", 52868), ("moe_i8_up", 29184), ("moe_i8_up_512", 48640), ("moe_i8_down", 29696), ("moe_i8_down_512", 49152)] {
        assert_eq!(rusting_strata::vulkan::spv_smem::shared_bytes(name, &[], 0).unwrap(), bytes, "{name}");
    }
}

/// The refusal `Vk::pipeline` raises before it creates anything: kernel, specialization, bytes needed and limit.
/// A smaller limit stands in for an oversized specialization, so no doctored shader is needed; no backend, model
/// buffer or pipeline exists while this runs.
#[test]
fn shared_memory_refusal_names_kernel_spec_bytes_and_limit() {
    use rusting_strata::vulkan::spv_smem::check_shared_memory;
    let spec = [0u32, 10, 84, 0, 0];
    let e = format!("{:#}", check_shared_memory("gemmi_dp", &spec, 0, 0, 40960).unwrap_err());
    for want in ["gemmi_dp", "[0, 10, 84, 0, 0]", "49152", "40960", "maxComputeSharedMemorySize"] {
        assert!(e.contains(want), "{e:?} does not contain {want:?}");
    }
    // Exactly at the limit is accepted: the V100 reports 49152 and `gemmi_dp` with Q2_K needs 49152.
    assert_eq!(check_shared_memory("gemmi_dp", &spec, 0, 0, 49152).unwrap(), 49152);
}

/// The preflight over the reference model's weight types only (no weights uploaded): every pair must fit. Skips
/// cleanly without the model or a Vulkan device; the V100 window runs it for real.
#[test]
fn preflight_of_the_reference_model() {
    let Some(model) = common::model_path() else { return };
    let Ok(g) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device"); };
    let gg = rusting_strata::gguf::Gguf::open(&model).unwrap();
    let types = rusting_strata::gpu_model::gpu_weight_types(&gg);
    assert!(!types.is_empty(), "no GPU weight type in {}", model.display());
    g.preflight(&types, true).unwrap();
}

/// NemoChonk's combine takes the CPU worker's sum once its flag has the step's number. Without an answer it gives up long before the
/// driver resets the card, the combines queued behind it at once, and the host is told; the next step runs as ever.
#[test]
fn nemo_combine_gives_up_on_a_worker_that_does_not_answer() {
    let Ok(g) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn rusting_strata::backend::Backend = &g;
    let (ye, wh, slots, abort) = (common::up(g, &[1f32, 2.0, 3.0, 4.0]), common::up(g, &[2f32]), common::up(g, &[-1i32]), common::up(g, &[0u32]));
    let (x, rnorm) = (common::up(g, &[0f32; 4]), common::up(g, &[1f32, 1.0, 1.0, 2.0]));
    let (mb, host) = g.host_mailbox(64).unwrap();
    let word = |i: usize, v: u32| unsafe { host.add(i).write_volatile(v) };
    for i in 0..4 { word(32 + i, (10.0 * (i + 1) as f32).to_bits()); }
    let combine = |seq: u32| g.nemo_moe_combine(x.addr(), ye.addr(), wh.addr(), slots.addr(), mb.addr(), abort.addr(), 1, 4, 32, seq, 1, rnorm.addr(), 0.0).unwrap();
    for (seq, answer) in [(7, true), (8, false), (9, true)] {
        word(16, if answer { seq } else { seq - 1 });
        g.put(&[0f32; 4], &x, 0).unwrap();
        let t = std::time::Instant::now();
        for _ in 0..if answer { 1 } else { 8 } { combine(seq); }
        let (done, took) = (g.sync(), t.elapsed());
        eprintln!("step {seq}, answered {answer}: {took:?}");
        // Without conditional rendering the wait itself is the error.
        assert_eq!(done.is_err() || g.stalled(), !answer, "step {seq}");
        assert!(took.as_millis() < 1500, "step {seq} took {took:?}");
        // 12, 24, 36, 48 over their root mean square, times the norm's weights.
        let want = if answer { [12f32, 24.0, 36.0, 96.0].map(|v| v / 1080f32.sqrt()) } else { [0.0; 4] };
        let got = common::down::<f32>(g, &x);
        assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5), "step {seq}: {got:?}, not {want:?}");
    }
}

/// The committed SPIR-V is what `tools/gen_spirv.sh` makes from the shaders now.
#[test]
fn spirv_is_fresh() {
    let custom = std::env::var_os("GLSLC").is_some_and(|path| !path.is_empty());
    if !custom && std::process::Command::new("glslc").arg("--version").output().is_err() {
        return eprintln!("SKIP: no glslc");
    }
    let tmp = std::env::temp_dir().join(format!("strata-spv-{}", std::process::id()));
    // Windows cannot launch a shell script directly. Use sh from Git for Windows or MSYS2.
    let st = match std::process::Command::new("sh").arg("tools/gen_spirv.sh").arg(&tmp).status() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return eprintln!("SKIP: no sh for tools/gen_spirv.sh"),
        result => result.expect("run sh tools/gen_spirv.sh"),
    };
    assert!(st.success());
    let names = |d: &std::path::Path| { let mut v: Vec<_> = std::fs::read_dir(d).unwrap().map(|e| e.unwrap().file_name()).collect(); v.sort(); v };
    let committed = std::path::Path::new(env!("STRATA_SPV_DIR"));
    assert_eq!(names(&tmp), names(committed), "run tools/gen_spirv.sh");
    for n in names(&tmp) {
        assert!(std::fs::read(tmp.join(&n)).unwrap() == std::fs::read(committed.join(&n)).unwrap(), "{n:?} is stale: run tools/gen_spirv.sh");
    }
    std::fs::remove_dir_all(&tmp).unwrap();
}

/// `src/vulkan/shaders/tables.glsl` is generated by `vulkan::iq_tables`; `STRATA_WRITE_TABLES=1` rewrites it.
#[test]
fn glsl_tables_are_fresh() {
    let want = rusting_strata::vulkan::iq_tables().1;
    let path = "src/vulkan/shaders/tables.glsl";
    if std::env::var_os("STRATA_WRITE_TABLES").is_some() { std::fs::write(path, &want).unwrap(); }
    assert!(std::fs::read_to_string(path).unwrap_or_default() == want, "{path} is stale: rerun with STRATA_WRITE_TABLES=1");
}

#[test]
fn batched_quantized_gemm_uses_prepared_x() {
    use rusting_strata::backend::SAME_X;
    use rusting_strata::quant::GgmlType;
    use rusting_strata::weights::Tensor;

    let data = include_bytes!("fixtures/Q4_K.raw").repeat(8);
    let weight = Tensor { ty: GgmlType::Q4K, cols: 256, rows: 64, data: &data, scale: 1.0 };
    assert_eq!(data.len(), weight.ty.row_bytes(256) * 64);
    let n = 128;
    let input: Vec<f32> = (0..n * 256).map(|i| (i % 127) as f32 / 63.0 - 1.0).collect();
    for (backend, gpu) in common::backends() {
        let weight = gpu.upload(&weight).unwrap();
        let x = common::up(&*gpu, &input);
        let y = gpu.zeros::<f32>(n * 64).unwrap();
        gpu.prequant_gemm_x(&weight, n, x.addr(), 256).unwrap();
        gpu.prequant_gemm_x(&weight, n, x.addr(), 256).unwrap();
        gpu.batch(&mut || gpu.gemm_dense(&weight, n, x.addr(), 256, y.addr(), 64, SAME_X)).unwrap();
        let got = common::down::<f32>(&*gpu, &y);

        let expected = gpu.zeros::<f32>(n * 64).unwrap();
        gpu.gemm_dense(&weight, n, x.addr(), 256, expected.addr(), 64, 0).unwrap();
        let expected = common::down::<f32>(&*gpu, &expected);
        assert!(got.iter().any(|v| v.abs() > 1e-5), "{backend}: empty GEMM result");
        assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{backend}: batched result differs from non-batched GEMM");

        // New rows at the same address: a GEMM without SAME_X quantizes them again.
        let input2: Vec<f32> = input.iter().map(|v| 0.5 - v * v).collect();
        let gemm = |x: u64| {
            let y = gpu.zeros::<f32>(n * 64).unwrap();
            gpu.gemm_dense(&weight, n, x, 256, y.addr(), 64, 0).unwrap();
            common::down::<f32>(&*gpu, &y).iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        let want = gemm(common::up(&*gpu, &input2).addr());
        gemm(x.addr());
        gpu.put(&input2, &x, 0).unwrap();
        assert!(gemm(x.addr()) == want, "{backend}: GEMM used the quantization of the rows x held before");
    }
}

/// Q8_0 dense GEMM speed for batched-decode widths (`--ignored`): GB/s of weight read per call.
#[test]
#[ignore]
fn gemm_speed() {
    use rusting_strata::backend::BATCHED;
    use rusting_strata::quant::GgmlType;
    use rusting_strata::weights::Tensor;
    for (rows, cols) in [(12288usize, 2048usize), (2048, 6144), (4096, 4096)] {
        let mut data = vec![0u8; GgmlType::Q8_0.row_bytes(cols as u64) * rows];
        for (i, b) in data.chunks_mut(34).enumerate() {
            b[0] = 0; b[1] = 0x20;
            for (j, v) in b[2..].iter_mut().enumerate() { *v = ((i * 7 + j * 13) % 255) as u8; }
        }
        let t = Tensor { ty: GgmlType::Q8_0, cols, rows, data: &data, scale: 1.0 };
        for (bk, g) in common::backends() {
            let w = g.upload(&t).unwrap();
            let x = common::up(&*g, &(0..64 * cols).map(|i| (i % 97) as f32 / 50.0 - 1.0).collect::<Vec<_>>());
            let y = g.zeros::<f32>(64 * rows).unwrap();
            for nt in [1usize, 2, 4, 8] {
                let run = || if nt == 1 { g.gemv(&w, x.addr(), y.addr()).unwrap() } else { g.gemvn(&w, x.addr(), cols, y.addr(), rows, nt).unwrap() };
                for _ in 0..50 { run(); }
                g.sync().unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..300 { run(); }
                g.sync().unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / 300.0;
                println!("gemm_speed {bk} {rows}x{cols} gemv nt {nt}: {us:7.1} us, {:5.0} GB/s", data.len() as f64 / us / 1e3);
            }
            for n in [1usize, 8, 16, 32, 64] {
                for flag in [0, BATCHED] {
                    let run = || g.gemm_dense(&w, n, x.addr(), cols, y.addr(), rows, flag).unwrap();
                    for _ in 0..50 { run(); }
                    g.sync().unwrap();
                    let it = 300;
                    let t0 = std::time::Instant::now();
                    for _ in 0..it { run(); }
                    g.sync().unwrap();
                    let us = t0.elapsed().as_secs_f64() * 1e6 / it as f64;
                    println!("gemm_speed {bk} {rows}x{cols} n {n:2} {}: {us:7.1} us, {:5.0} GB/s", if flag == 0 { "plain  " } else { "batched" }, data.len() as f64 / us / 1e3);
                }
            }
        }
    }
}

#[test]
fn pin_host_rw_dtoh_async_and_beside_active_roundtrip() {
    for (bk, g) in common::backends() {
        let len = 1 << 20; // 1 MiB (> RING_MIN so htod exercises host_is_pinned)
        let src: Vec<u8> = (0..len).map(|i: usize| (i.wrapping_mul(31) ^ (i >> 8)) as u8).collect();
        let mut dst = vec![0u8; len];
        let pinned = g.pin_host_rw(&dst).unwrap();
        if bk == "cuda" {
            assert!(pinned, "cuda pin_host_rw must succeed on host Vec");
            // Re-pinning the same range must hit the existing (addr, len) record without overflow or error.
            assert!(g.pin_host_rw(&dst).unwrap());
        }
        let dev = g.alloc(len).unwrap();
        // Exercise htod from the pinned rw buffer too (checks host_is_pinned on self.pinned).
        g.htod(&dst, &dev, 0).unwrap();
        g.htod(&src, &dev, 0).unwrap();
        g.dtoh_async(&dev, 0, &mut dst).unwrap();
        g.sync().unwrap();
        assert_eq!(dst, src, "{bk} dtoh_async roundtrip mismatch");
        g.unpin_host(&dst);

        assert!(!g.beside_active(), "{bk} beside_active outside beside");
        if g.beside_overlaps() {
            g.beside(&mut || {
                assert!(g.beside_active(), "{bk} beside_active in outer beside");
                g.beside(&mut || {
                    assert!(g.beside_active(), "{bk} beside_active in nested beside");
                    Ok(())
                })?;
                assert!(g.beside_active(), "{bk} beside_active restored after nested beside");
                Ok(())
            }).unwrap();
            g.beside_join().unwrap();
            assert!(!g.beside_active(), "{bk} beside_active cleared after outer beside");
        }
    }
}

#[test]
fn dflash_capture_interleaves_layers_across_tiles() {
    for (bk, g) in common::backends() {
        let (n, nt, tile, layers) = (259, 11, 3, 5);
        for hc in [0usize, 4] {
            let count = nt * n * hc.max(1);
            let input: Vec<f32> = (0..count).map(|i| (i % 79) as f32 - 40.).collect();
            let x = g.zeros::<f32>(count).unwrap();
            g.put(&input, &x, 0).unwrap();
            let gate = g.zeros::<f32>(tile * n * hc.max(1)).unwrap();
            g.put(&vec![12f32; tile * n * hc.max(1)], &gate, 0).unwrap();
            let scratch = g.zeros::<f32>(tile * n).unwrap();
            let dst = g.zeros::<f32>(nt * layers * n).unwrap();
            g.dflash_capture(&x, &dst, &gate, &scratch, n, hc, nt, 3, layers).unwrap();
            let got = g.get::<f32>(&dst, 0, nt * layers * n).unwrap();
            let mut want = vec![0f32; got.len()];
            for t in 0..nt {
                for i in 0..n {
                    want[(t * layers + 3) * n + i] = if hc == 0 { input[t * n + i] } else {
                        (0..hc).map(|c| input[(t * hc + c) * n + i] / (1. + (-12f32).exp()) / hc as f32).sum()
                    };
                }
            }
            for (j, (&a, b)) in got.iter().zip(want).enumerate() {
                assert!((a - b).abs() < 1e-5, "{bk} hc={hc} at {j}: {a} vs {b}");
            }
        }
    }
}

// #468: two GPU handles see the same arena. Dropping its first user must leave the other
// mapping valid, and dropping the last must allow the driver to register the range again.
#[test]
fn cuda_arena_registration_is_shared() {
    let data = vec![37u8; 1 << 20];
    let p = data.as_ptr() as usize;
    for (bk, first) in common::backends() {
        if bk != "cuda" { continue; }
        let second = first.share().unwrap();
        let next = first.share().unwrap();
        let register = |g: &dyn rusting_strata::backend::Backend| g.host_register(p, data.len()).unwrap().unwrap();
        assert_ne!(register(&*first), 0);
        let dev = register(&*second);
        assert_eq!(register(&*second), dev);
        drop(first);
        assert!(second.host_is_pinned(&data));
        let out = second.alloc(data.len()).unwrap();
        second.dtod(&rusting_strata::backend::Buf::new(dev, data.len(), ()), 0, &out, 0, data.len()).unwrap();
        assert_eq!(second.get::<u8>(&out, 0, data.len()).unwrap(), data);
        drop(out);
        drop(second);
        assert!(next.pin_host_rw(&data).unwrap(), "the last arena user must unregister it");
        next.unpin_host(&data);
        assert_ne!(register(&*next), 0);
    }
}

#[test]
fn hy4_compressed_attention_with_sinks() {
    let _guard = common::gpu_lock();
    let lengths = [1, 7, 512, 2047, 2048];
    let (nt, nh) = (lengths.len(), 3);
    let make = |n, m| (0..n).map(|i: usize| ((i * m % 997) as f32 - 498.) * 0.002).collect::<Vec<_>>();
    let qn = make(nt * nh * 512, 71);
    let q = make(nt * nh * 256, 23);
    let kv = make(2051 * 576, 17);
    let sink = [-4f32, 1., 9.];
    let mut idx = vec![0u32; nt + 1];
    let mut want = vec![0f32; qn.len()];
    for (t, n) in lengths.into_iter().enumerate() {
        idx[t] = idx.len() as u32;
        idx.extend((0..n).map(|j| (37 * j + 13) % 2051));
        idx[t + 1] = idx.len() as u32;
        for h in 0..nh {
            let i = t * nh + h;
            let mut z = sink[h].exp();
            let y = &mut want[i * 512..][..512];
            for &row in &idx[idx[t] as usize..] {
                let k = &kv[row as usize * 576..][..576];
                let score = qn[i * 512..][..512].iter().chain(&q[i * 256 + 192..][..64])
                    .zip(k).map(|(x, k)| x * k).sum::<f32>();
                let w = (score / 16.).exp();
                z += w;
                for (o, v) in y.iter_mut().zip(k) { *o += w * v; }
            }
            for o in y { *o /= z; }
        }
    }
    for (bk, g) in common::backends() {
        if !matches!(bk, "cuda" | "vulkan") { continue; }
        let (qn, q, kv) = (common::up(&*g, &qn), common::up(&*g, &q), common::up(&*g, &kv));
        let (sink, idx) = (common::up(&*g, &sink), common::up(&*g, &idx));
        let out = g.zeros::<f32>(want.len()).unwrap();
        g.hy4_attn(qn.addr(), q.addr(), kv.addr(), sink.addr(), idx.addr(), out.addr(), nh, nt).unwrap();
        let got = g.get::<f32>(&out, 0, want.len()).unwrap();
        for (i, (&a, &b)) in got.iter().zip(&want).enumerate() {
            assert!((a - b).abs() < 2e-5, "{bk} at {i}: {a} vs {b}");
        }
    }
}
