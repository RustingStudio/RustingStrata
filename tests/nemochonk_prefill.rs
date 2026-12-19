//! The routed experts of a NemoChonk prompt chunk (`relu2_chunk`) against the host: resident experts in units of at
//! most 8192 pairs, an expert with more split, staged ones streamed through the three staging slots (once more with
//! the copies on RADV's transfer queue and a part of the experts copied from the host-visible arena), F32, the model's MXFP4 and three common quantizations, and the refusal under
//! a small shared-memory limit. Its own test binary: it opens the process-wide GPU path through the environment. Vulkan only: CUDA and HIP have
//! no `relu_sqr`, so `relu2_chunk` returns None there at its first unit and the experts run on the CPU.
use rusting_strata::backend::Backend;
use rusting_strata::deepseek::mat::{Mat, relu2_chunk};
use rusting_strata::quant::{GgmlType, dequant_row};

fn rand(n: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
    (0..n).map(|_| { *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (((*seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 2.0 * scale }).collect()
}

/// Opens the GPU path on Vulkan with 5% of the free VRAM for expert slots; false without a Vulkan device.
fn open() -> bool {
    if rusting_strata::vulkan::Vk::new(0).is_err() { eprintln!("SKIP: no Vulkan device"); return false; }
    static ENV: std::sync::Once = std::sync::Once::new();
    // SAFETY: set once, before the GPU path opens; no other thread reads the environment meanwhile.
    ENV.call_once(|| unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", "vulkan");
        std::env::set_var("STRATA_DS_GPU_EXPERTS", "0.05");
        rusting_strata::deepseek::mat::set_expert_arena(arena_mode());
    });
    true
}

/// The host-visible expert arena of this process (what `--arena` turns on for NemoChonk), from this test file's own
/// variable `NEMO_TEST_ARENA`, which the tests set for their child processes: unset off, `full` as many experts as
/// fit, a number its cap in MiB.
fn arena_mode() -> Option<usize> {
    match std::env::var("NEMO_TEST_ARENA").ok()?.as_str() {
        "full" => Some(usize::MAX),
        n => n.parse::<usize>().ok().map(|m| m << 20),
    }
}

/// `rows` rows of `cols` weights of type `ty` (F32 values of `scale`; for the block types random codes under scales
/// that keep the values near `scale`: MXFP4 2^-6 .. 2^-3, Q8_0, Q4_0 and Q4_K f16 ones) and the same values as f32.
fn weights(ty: GgmlType, rows: usize, cols: usize, seed: &mut u64, scale: f32) -> (Vec<u8>, Vec<f32>) {
    let n = rows * cols / ty.block_elems();
    // A block's codes: `len` random bytes.
    let mut codes = |len: usize| -> Vec<u8> { rand(len, seed, 1.0).into_iter().map(|x| ((x + 1.0) * 127.9) as u8).collect() };
    let f16 = |x: f32| half::f16::from_f32(x).to_le_bytes();
    let bytes: Vec<u8> = match ty {
        GgmlType::F32 => rand(rows * cols, seed, scale).into_iter().flat_map(|x| x.to_le_bytes()).collect(),
        GgmlType::MXFP4 => (0..n).flat_map(|_| { let c = codes(17); [vec![121 + c[0] % 4], c[1..].to_vec()].concat() }).collect(),
        GgmlType::Q8_0 => (0..n).flat_map(|_| [f16(scale / 127.0).to_vec(), codes(32)].concat()).collect(),
        GgmlType::Q4_0 => (0..n).flat_map(|_| [f16(scale / 8.0).to_vec(), codes(16)].concat()).collect(),
        // d, dmin, 12 bytes of 6-bit scales and mins, 128 bytes of codes.
        GgmlType::Q4K => (0..n).flat_map(|_| [f16(scale / 240.0).to_vec(), f16(scale / 64.0).to_vec(), codes(140)].concat()).collect(),
        _ => unreachable!(),
    };
    let rb = bytes.len() / rows;
    let mut f = vec![0f32; rows * cols];
    for r in 0..rows { dequant_row(ty, &bytes[r * rb..(r + 1) * rb], &mut f[r * cols..(r + 1) * cols]); }
    (bytes, f)
}

/// `relu2_chunk` on `ne` experts of type `ty` (the first `resident` with VRAM slots, the others staged) for `nt`
/// tokens, token t's slot j going to expert `pick(t, j)`; returns the relative error against the host, None when
/// `relu2_chunk` refuses the chunk.
fn relu2_try(ty: GgmlType, (nf, nl): (usize, usize), ne: usize, resident: usize, nt: usize, k: usize, pick: impl Fn(usize, usize) -> usize + Sync) -> Option<f64> {
    let lim = 16.0f32;
    let mut s = 5;
    let (up_b, up_f) = weights(ty, ne * nf, nl, &mut s, 0.1);
    let (down_b, down_f) = weights(ty, ne * nl, nf, &mut s, 0.05);
    let mat = |data: &'static [u8], rows: usize, cols: usize| Mat { data, ty, rows, cols, cpu: true, gpu: None, scale: 1.0 };
    // 'static: the expert cache keys slots by the host address, which must stay valid for the GPU path's lifetime.
    let (ups_t, downs_t) = (mat(up_b.leak(), ne * nf, nl), mat(down_b.leak(), ne * nl, nf));
    let place = |m: &Mat<'static>, e: usize| -> Mat<'static> { if e < resident { m.expert_opt(e, ne, false) } else { m.expert_host(e, ne).staged() } };
    let (ups, downs): (Vec<Mat>, Vec<Mat>) = (0..ne).map(|e| (place(&ups_t, e), place(&downs_t, e))).unzip();
    assert!(ups[..resident].iter().chain(&downs[..resident]).all(|m| !m.host_only()), "the resident experts did not get slots");
    let x = rand(nt * nl, &mut s, 1.0);
    let wts = rand(nt * k, &mut s, 1.0);
    let mut pairs: Vec<Vec<(usize, usize, f32)>> = vec![vec![]; ne];
    for t in 0..nt { for j in 0..k { pairs[pick(t, j)].push((t, j, wts[t * k + j])); } }
    let used: Vec<usize> = (0..ne).filter(|&e| !pairs[e].is_empty()).collect();
    let got = relu2_chunk(&used.iter().map(|&e| ups[e]).collect::<Vec<_>>(), &used.iter().map(|&e| downs[e]).collect::<Vec<_>>(),
                          &used.iter().map(|&e| pairs[e].clone()).collect::<Vec<_>>(), &x, k, lim)?;
    use rayon::prelude::*;
    let want: Vec<f32> = (0..nt).into_par_iter().flat_map_iter(|t| {
        let mut o = vec![0f32; nl];
        for j in 0..k {
            let e = pick(t, j);
            let h: Vec<f32> = (0..nf).map(|r| {
                let v: f32 = (0..nl).map(|c| up_f[(e * nf + r) * nl + c] * x[t * nl + c]).sum();
                (lim * (v / lim).tanh()).max(0.0).powi(2)
            }).collect();
            for (r, ov) in o.iter_mut().enumerate() { *ov += wts[t * k + j] * (0..nf).map(|c| down_f[(e * nl + r) * nf + c] * h[c]).sum::<f32>(); }
        }
        o.into_iter()
    }).collect();
    let (n, d) = got.iter().zip(&want).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
    let rel = (n / d).sqrt();
    eprintln!("relu2_chunk {}: {} experts ({resident} resident), {} pairs, rel err {rel:e}", ty.name(), used.len(), nt * k);
    Some(rel)
}

/// `relu2_try` that must not be refused.
fn relu2_rel(ty: GgmlType, shape: (usize, usize), ne: usize, resident: usize, nt: usize, k: usize, pick: impl Fn(usize, usize) -> usize + Sync) -> f64 {
    relu2_try(ty, shape, ne, resident, nt, k, pick).expect("relu2_chunk refused the chunk")
}

/// 320 F32 experts, 20 resident, 4000 tokens of 8: four resident and four staged experts a token, so the staged ones
/// fill five slot groups and a slot is reused. Without the arena (this process) every staged expert streams from the
/// host; with the arena on (`arena_mode`, the children of the next tests) the staged experts get homes there and are
/// copied from there, and under a small cap as many as fit, the others streamed from the host.
#[test]
fn relu2_chunk_streams_staged_experts() {
    if !open() { return; }
    let resident = 20;
    let tq = rusting_strata::vulkan::Vk::new(0).is_ok_and(|v| v.beside_overlaps());
    eprintln!("copies beside the GEMMs (transfer queue): {tq}");
    let mode = arena_mode();
    use rusting_strata::deepseek::mat::STAGE_BYTES;
    use std::sync::atomic::Ordering::Relaxed;
    {
        let (a0, h0) = (STAGE_BYTES[0].load(Relaxed), STAGE_BYTES[1].load(Relaxed));
        let rel = relu2_rel(GgmlType::F32, (512, 256), 320, resident, 4000, 8,
            |t, j| if j < 4 { (t * 7 + j * 5) % resident } else { resident + (t * 13 + j * 71) % (320 - resident) });
        assert!(rel < 5e-3, "relu2_chunk rel err {rel:e}");
        let (a, h) = (STAGE_BYTES[0].load(Relaxed) - a0, STAGE_BYTES[1].load(Relaxed) - h0);
        let (n, bytes, _) = rusting_strata::deepseek::mat::arena_stats();
        eprintln!("staged {a} bytes from the arena, {h} from the host; arena {n} matrices in {bytes} bytes");
        match mode {
            None => assert!(a == 0 && h > 0 && n == 0, "no arena: {a} bytes from it, {h} from the host, {n} matrices in it"),
            Some(usize::MAX) => assert!(a > 0 && h == 0, "a full arena: {a} bytes from it, {h} from the host"),
            Some(_) => assert!(a > 0 && h > 0, "a mixed chunk: {a} bytes from the arena, {h} from the host"),
        }
    }
}

/// The same with the copies on RADV's transfer queue (`RADV_EXPERIMENTAL=transfer_queue`), in a child process: the
/// queue is chosen when the device opens. Where the driver offers no such queue the child runs the plain path. The
/// child's arena is 100 MiB, a third of the staged experts' 300 MiB: the chunk mixes copies from the arena and
/// from the host.
#[test]
fn relu2_chunk_streams_staged_experts_on_the_transfer_queue() {
    if rusting_strata::vulkan::Vk::new(0).is_err() { return eprintln!("SKIP: no Vulkan device"); }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "relu2_chunk_streams_staged_experts", "--nocapture", "--test-threads=1"])
        .env("RADV_EXPERIMENTAL", "transfer_queue").env("NEMO_TEST_ARENA", "100").output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    eprintln!("{err}");
    assert!(out.status.success() && err.contains("rel err"), "the transfer-queue run failed");
}

/// The same with the arena taking every staged expert (`--arena` with room to spare), in a child process: the
/// arena's cap is decided once a process.
#[test]
fn relu2_chunk_streams_staged_experts_from_a_full_arena() {
    if rusting_strata::vulkan::Vk::new(0).is_err() { return eprintln!("SKIP: no Vulkan device"); }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "relu2_chunk_streams_staged_experts", "--nocapture", "--test-threads=1"])
        .env("NEMO_TEST_ARENA", "full").output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    eprintln!("{err}");
    assert!(out.status.success() && err.contains("rel err"), "the full-arena run failed");
}

/// The model's expert type and three common quantizations: 64 experts (768 x 512 here), 8 resident, 1000 tokens of 4.
/// Their grouped int8 GEMM (`gemmi_16`) needs 40 KB of shared memory: under a smaller `STRATA_VK_SMEM_LIMIT` the
/// chunk must be refused (the experts then run on the CPU), not computed wrong.
#[test]
fn relu2_chunk_runs_quantized_experts() {
    if !open() { return; }
    let small = std::env::var("STRATA_VK_SMEM_LIMIT").ok().and_then(|v| v.parse::<u32>().ok()).is_some_and(|l| l < 40960);
    for ty in [GgmlType::MXFP4, GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4K] {
        let got = relu2_try(ty, (512, 768), 64, 8, 1000, 4, |t, j| (t * 5 + j * 17) % 64);
        if small { assert!(got.is_none(), "relu2_chunk {} ran with a shared-memory limit gemmi_16 does not fit", ty.name()); continue; }
        let rel = got.expect("relu2_chunk refused the chunk");
        assert!(rel < 2e-2, "relu2_chunk {} rel err {rel:e}", ty.name());
    }
}

/// Two experts used by all 9000 tokens, more than the 8192 pairs of a unit: each is split into runs, the resident one
/// and the staged one.
#[test]
fn relu2_chunk_splits_an_expert_past_8192_uses() {
    if !open() { return; }
    let rel = relu2_rel(GgmlType::F32, (64, 64), 2, 1, 9000, 2, |_, j| j);
    assert!(rel < 5e-3, "relu2_chunk rel err {rel:e}");
}
