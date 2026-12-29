//! The routed experts of a NemoChonk prompt chunk (`relu2_stream`) against the host: resident experts in units of at
//! most 8192 pairs, an expert with more split, staged ones streamed through the three staging slots (once more with
//! the copies on RADV's transfer queue), F32, the model's MXFP4 and four common quantizations (Q8_0, Q4_0, Q4K,
//! IQ2_XXS), and the refusal under a small shared-memory limit. Its own test binary: it opens the process-wide GPU path through the environment. The default backend is Vulkan;
//! `NEMO_TEST_BACKEND=hip` runs the same tests on HIP.
use rusting_strata::backend::Backend;
use rusting_strata::deepseek::mat::{Mat, relu2_chunk, relu2_stream};
use rusting_strata::quant::{GgmlType, dequant_row};

fn rand(n: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
    (0..n).map(|_| { *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (((*seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 2.0 * scale }).collect()
}

fn backend_name() -> &'static str {
    match std::env::var("NEMO_TEST_BACKEND").as_deref() {
        Ok("hip") => "hip",
        Ok("cuda") => "cuda",
        _ => "vulkan",
    }
}

/// Opens the GPU path with 0.1 GB for expert slots, which the tests of this binary share (side by side they take about 80 MB); false without the selected backend's device.
fn open() -> bool {
    let bk = backend_name();
    if let Err(e) = rusting_strata::backend::open(Some(bk), 0) { eprintln!("SKIP: {bk}: {e:#}"); return false; }
    static ENV: std::sync::Once = std::sync::Once::new();
    // SAFETY: set once, before the GPU path opens; no other thread reads the environment meanwhile.
    ENV.call_once(|| unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", bk);
        std::env::set_var("STRATA_DS_GPU_EXPERTS", "0.1");
    });
    true
}

/// `rows` rows of `cols` weights of type `ty` (F32 values of `scale`; for the block types random codes under scales
/// that keep the values near `scale`: MXFP4 2^-6 .. 2^-3, or with `wide` 2^-27 .. 2^0 so that a row's blocks lie up
/// to 27 binades apart; Q8_0, Q4_0, Q4_K and IQ2_XXS f16 ones) and the same values as f32.
fn weights(ty: GgmlType, rows: usize, cols: usize, seed: &mut u64, scale: f32, wide: bool) -> (Vec<u8>, Vec<f32>) {
    let n = rows * cols / ty.block_elems();
    // A block's codes: `len` random bytes.
    let mut codes = |len: usize| -> Vec<u8> { rand(len, seed, 1.0).into_iter().map(|x| ((x + 1.0) * 127.9) as u8).collect() };
    let f16 = |x: f32| half::f16::from_f32(x).to_le_bytes();
    let bytes: Vec<u8> = match ty {
        GgmlType::F32 => rand(rows * cols, seed, scale).into_iter().flat_map(|x| x.to_le_bytes()).collect(),
        GgmlType::MXFP4 => (0..n).flat_map(|_| { let c = codes(17); [vec![if wide { 100 + c[0] % 28 } else { 121 + c[0] % 4 }], c[1..].to_vec()].concat() }).collect(),
        GgmlType::Q8_0 => (0..n).flat_map(|_| [f16(scale / 127.0).to_vec(), codes(32)].concat()).collect(),
        GgmlType::Q4_0 => (0..n).flat_map(|_| [f16(scale / 8.0).to_vec(), codes(16)].concat()).collect(),
        // d, dmin, 12 bytes of 6-bit scales and mins, 128 bytes of codes.
        GgmlType::Q4K => (0..n).flat_map(|_| [f16(scale / 240.0).to_vec(), f16(scale / 64.0).to_vec(), codes(140)].concat()).collect(),
        // d, then 64 bytes of grid codes, sign bits and per-sub-block scales.
        GgmlType::IQ2XXS => (0..n).flat_map(|_| [f16(scale / 40.0).to_vec(), codes(64)].concat()).collect(),
        _ => unreachable!(),
    };
    let rb = bytes.len() / rows;
    let mut f = vec![0f32; rows * cols];
    for r in 0..rows { dequant_row(ty, &bytes[r * rb..(r + 1) * rb], &mut f[r * cols..(r + 1) * cols]); }
    (bytes, f)
}

/// `relu2_stream` on `ne` experts of type `ty` (the first `resident` with VRAM slots, the others staged) for `nt`
/// tokens, token t's slot j going to expert `pick(t, j)`; returns the relative error against the host, None when
/// `relu2_stream` refuses the chunk.
fn relu2_try(ty: GgmlType, shape: (usize, usize), ne: usize, resident: usize, nt: usize, k: usize, pick: impl Fn(usize, usize) -> usize + Sync) -> Option<f64> {
    relu2_try_w(ty, false, shape, ne, resident, nt, k, pick)
}

/// `relu2_try`, the weights' scales spread wide or not (`weights`).
#[allow(clippy::too_many_arguments)]
fn relu2_try_w(ty: GgmlType, wide: bool, (nf, nl): (usize, usize), ne: usize, resident: usize, nt: usize, k: usize, pick: impl Fn(usize, usize) -> usize + Sync) -> Option<f64> {
    let lim = 16.0f32;
    let mut s = 5;
    let (up_b, up_f) = weights(ty, ne * nf, nl, &mut s, 0.1, wide);
    let (down_b, down_f) = weights(ty, ne * nl, nf, &mut s, 0.05, wide);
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
    let got = relu2_stream(&used.iter().map(|&e| ups[e]).collect::<Vec<_>>(), &used.iter().map(|&e| downs[e]).collect::<Vec<_>>(),
                          &used.iter().map(|&e| pairs[e].clone()).collect::<Vec<_>>(), &vec![0; used.len()], &x, k, lim)?;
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
    eprintln!("relu2_stream {}: {} experts ({resident} resident), {} pairs, rel err {rel:e}", ty.name(), used.len(), nt * k);
    Some(rel)
}

/// `relu2_try` that must not be refused.
fn relu2_rel(ty: GgmlType, shape: (usize, usize), ne: usize, resident: usize, nt: usize, k: usize, pick: impl Fn(usize, usize) -> usize + Sync) -> f64 {
    relu2_try(ty, shape, ne, resident, nt, k, pick).expect("relu2_stream refused the chunk")
}

/// 320 F32 experts, 20 resident, 4000 tokens of 8: four resident and four staged experts a token, so the staged ones
/// fill five slot groups and a slot is reused.
#[test]
fn relu2_stream_streams_staged_experts() {
    if !open() { return; }
    let resident = 20;
    let tq = if backend_name() == "vulkan" { rusting_strata::vulkan::Vk::new(0).is_ok_and(|v| v.beside_overlaps()) } else { true };
    eprintln!("backend {} copies beside the GEMMs: {tq}", backend_name());
    let rel = relu2_rel(GgmlType::F32, (512, 256), 320, resident, 4000, 8,
        |t, j| if j < 4 { (t * 7 + j * 5) % resident } else { resident + (t * 13 + j * 71) % (320 - resident) });
    assert!(rel < 5e-3, "relu2_stream rel err {rel:e}");
}

/// The same with the copies on RADV's transfer queue (`RADV_EXPERIMENTAL=transfer_queue`), in a child process: the
/// queue is chosen when the device opens. Where the driver offers no such queue the child runs the plain path.
#[test]
fn relu2_stream_streams_staged_experts_on_the_transfer_queue() {
    if backend_name() != "vulkan" { return eprintln!("SKIP: RADV transfer-queue child test is Vulkan only"); }
    if rusting_strata::vulkan::Vk::new(0).is_err() { return eprintln!("SKIP: no Vulkan device"); }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "relu2_stream_streams_staged_experts", "--nocapture", "--test-threads=1"])
        .env("RADV_EXPERIMENTAL", "transfer_queue").output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    eprintln!("{err}");
    assert!(out.status.success() && err.contains("rel err"), "the transfer-queue run failed");
}

/// The model's expert type and the common quantizations, including IQ2_XXS: 64 experts (768 x 512 here), 8 resident,
/// 1000 tokens of 4.
/// Their grouped int8 GEMM (`gemmi_16`) needs 40 KB of shared memory, less where `gemmi_rt` runs: under a smaller
/// `STRATA_VK_SMEM_LIMIT` the chunk must be refused (the experts then run on the CPU), not computed wrong. Between the
/// two it may be refused as well.
#[test]
fn relu2_stream_runs_quantized_experts() {
    if !open() { return; }
    let vulkan = backend_name() == "vulkan";
    let limit = std::env::var("STRATA_VK_SMEM_LIMIT").ok().and_then(|v| v.parse::<u32>().ok()).filter(|_| vulkan).unwrap_or(u32::MAX);
    let gemmi_r = vulkan && rusting_strata::vulkan::Vk::new(0).unwrap().gemmi_r();
    for ty in [GgmlType::MXFP4, GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::Q4K, GgmlType::IQ2XXS] {
        let got = relu2_try(ty, (512, 768), 64, 8, 1000, 4, |t, j| (t * 5 + j * 17) % 64);
        let id = (0..256).find(|&i| GgmlType::from_u32(i).is_ok_and(|t| t == ty)).unwrap();
        let spec = [0, id, (ty.block_bytes() * 256 / ty.block_elems()) as u32, 0, 0];
        let need = if gemmi_r { rusting_strata::vulkan::spv_smem::shared_bytes("gemmi_rt", &spec, 0).unwrap() } else { 40960 };
        if limit < need { assert!(got.is_none(), "relu2_stream {} ran with {limit} bytes of shared memory, its GEMM needs {need}", ty.name()); continue; }
        if limit < 40960 && got.is_none() { continue; }
        let rel = got.expect("relu2_stream refused the chunk");
        assert!(rel < 2e-2, "relu2_stream {} rel err {rel:e}", ty.name());
    }
}

/// IQ2_XXS experts with more than 8192 pairs in the call (120 experts, 8 resident, 1200 tokens of 8), so the pairs
/// span two units whose down rows are summed in slot order.
#[test]
fn relu2_stream_iq2xxs_multi_unit() {
    if !open() { return; }
    let rel = relu2_rel(GgmlType::IQ2XXS, (512, 768), 120, 8, 1200, 8, |t, j| (t * 5 + j * 17) % 120);
    assert!(rel < 2e-2, "relu2_stream IQ2_XXS multi-unit rel err {rel:e}");
}

/// Two experts used by all 9000 tokens, more than the 8192 pairs of a unit: each is split into runs, the resident one
/// and the staged one.
#[test]
fn relu2_stream_splits_an_expert_past_8192_uses() {
    if !open() { return; }
    let rel = relu2_rel(GgmlType::F32, (64, 64), 2, 1, 9000, 2, |_, j| j);
    assert!(rel < 5e-3, "relu2_stream rel err {rel:e}");
}

/// MXFP4 experts whose blocks lie up to 27 binades apart in a row: the 8-bit float GEMM folds the block scales into
/// E5M2 (`moe_f8`: exact down to 16 binades under the row's largest block, rounded below). Expert 0 gets every
/// token's first slot, 1000 rows: three tiles of 256 rows and two of 128 or fewer. Where `moe_f8` does not fit (the
/// next test's child) the int8 GEMM runs them.
#[test]
fn relu2_stream_mxfp4_wide_scales() {
    if !open() { return; }
    let rel = relu2_try_w(GgmlType::MXFP4, true, (512, 768), 64, 8, 1000, 4, |t, j| if j == 0 { 0 } else { 1 + (t * 5 + j * 17) % 63 })
        .expect("relu2_stream refused the chunk");
    assert!(rel < 2e-2, "relu2_stream MXFP4 (wide scales) rel err {rel:e}");
}

/// `relu2_stream_mxfp4_wide_scales` on the int8 GEMM, in a child process whose `STRATA_VK_SMEM_LIMIT` (48 KB) leaves
/// out `moe_f8` (52 KB) but not the int8 GEMM.
#[test]
fn relu2_stream_mxfp4_wide_scales_int8() {
    if backend_name() != "vulkan" || rusting_strata::vulkan::Vk::new(0).is_err() { return eprintln!("SKIP: no Vulkan device"); }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "relu2_stream_mxfp4_wide_scales", "--nocapture", "--test-threads=1"])
        .env("STRATA_VK_SMEM_LIMIT", "49152").output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    eprintln!("{err}");
    assert!(out.status.success() && err.contains("rel err"), "the int8 run failed");
}

/// The sums of a chunk keep the bits they had when each 192 MB group was a `relu2_chunk` call of its own and the results
/// were added in turn: 60 experts, 8 resident, 1000 tokens of 10, in four groups of unequal size, for the model's expert
/// type, IQ2_XXS and F32. One sum over all of them gives other bits, so the order matters here.
#[test]
fn relu2_stream_sums_by_group_as_relu2_chunk() {
    if !open() { return; }
    let (nf, nl, ne, nt, k, lim) = (512, 768, 60usize, 1000usize, 10usize, 16.0f32);
    for ty in [GgmlType::MXFP4, GgmlType::IQ2XXS, GgmlType::F32] {
        let mut s = 11;
        let mat = |data: Vec<u8>, rows: usize, cols: usize| Mat { data: data.leak(), ty, rows, cols, cpu: true, gpu: None, scale: 1.0 };
        let (ups_t, downs_t) = (mat(weights(ty, ne * nf, nl, &mut s, 0.1, false).0, ne * nf, nl), mat(weights(ty, ne * nl, nf, &mut s, 0.05, false).0, ne * nl, nf));
        let place = |m: &Mat<'static>, e: usize| if e % 8 == 3 { m.expert_opt(e, ne, false) } else { m.expert_host(e, ne).staged() };
        let (ups, downs): (Vec<Mat>, Vec<Mat>) = (0..ne).map(|e| (place(&ups_t, e), place(&downs_t, e))).unzip();
        assert!((3..ne).step_by(8).all(|e| !ups[e].host_only() && !downs[e].host_only()), "the resident experts did not get slots");
        let (x, wts) = (rand(nt * nl, &mut s, 1.0), rand(nt * k, &mut s, 1.0));
        let mut pairs: Vec<Vec<(usize, usize, f32)>> = vec![vec![]; ne];
        for t in 0..nt { for j in 0..k { pairs[(t * 7 + j * 17) % ne].push((t, j, wts[t * k + j])); } }
        let ends = [7usize, 30, 31, ne];
        let sums: Vec<usize> = (0..ne).map(|e| ends.iter().position(|&b| e < b).unwrap()).collect();
        let got = relu2_stream(&ups, &downs, &pairs, &sums, &x, k, lim).expect("relu2_stream refused the chunk");
        let (mut want, mut a) = (vec![0f32; nt * nl], 0);
        for b in ends {
            // MXFP4 takes 8-bit float products in `relu2_stream` where the card has them, so its groups go through that too.
            let y = if ty == GgmlType::MXFP4 { relu2_stream(&ups[a..b], &downs[a..b], &pairs[a..b], &vec![0; b - a], &x, k, lim) }
                else { relu2_chunk(&ups[a..b], &downs[a..b], &pairs[a..b], &x, k, lim) }.expect("a group was refused");
            for (w, y) in want.iter_mut().zip(y) { *w += y; }
            a = b;
        }
        assert!(want.iter().all(|v| v.is_finite()) && want.iter().any(|v| *v != 0.0), "{}", ty.name());
        let differ = |y: &[f32]| y.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(differ(&got), 0, "{}: values that differ from the groups' sums", ty.name());
        let one = relu2_stream(&ups, &downs, &pairs, &vec![0; ne], &x, k, lim).unwrap();
        assert!(differ(&one) > 0, "{}: the test does not see the order of the sums", ty.name());
        eprintln!("{}: {} of {} values differ in one sum, none by group", ty.name(), differ(&one), want.len());
    }
}

/// E4M3 of every byte, None for its NaN codes.
fn e4m3(b: u8) -> Option<f32> {
    let (e, m) = ((b >> 3) & 15, (b & 7) as f32);
    if b & 127 == 127 { return None; }
    let v = if e == 0 { m / 512.0 } else { (1.0 + m / 8.0) * 2f32.powi(e as i32 - 7) };
    Some(if b & 128 != 0 { -v } else { v })
}

/// `quant_f8` against its definition: the factor, the nearest E4M3 value (ties to an even code) and the nearest one of what
/// it left. Then `moe_f8` against the sums of those values in f64, rows and columns unlike each other: tiles of up to 128
/// and up to 256 rows, with and without `xrow`, floats and the squared ReLU as halves, block scales near and far apart.
#[test]
fn f8_gemm_matches_the_host() {
    let be = match rusting_strata::backend::open(Some(backend_name()), 0) { Ok(b) => b, Err(e) => return eprintln!("SKIP: {}: {e:#}", backend_name()) };
    if !be.moe_f8_ok() { return eprintln!("SKIP: {} has no 8-bit float GEMM", backend_name()); }
    let codes: Vec<(f32, u8)> = { let mut v: Vec<_> = (0..=255u8).filter(|&b| b != 128).filter_map(|b| Some((e4m3(b)?, b))).collect(); v.sort_by(|a, b| a.0.total_cmp(&b.0)); v };
    let near = |x: f32| -> f32 {
        let i = codes.partition_point(|c| c.0 < x).clamp(1, codes.len() - 1);
        let (a, b) = (codes[i - 1], codes[i]);
        let (da, db) = (x as f64 - a.0 as f64, b.0 as f64 - x as f64);
        if da < db || da == db && a.1 & 1 == 0 { a.0 } else { b.0 }
    };
    let put = |b: &[u8]| { let d = be.alloc(b.len()).unwrap(); be.htod(b, &d, 0).unwrap(); d };
    let raw = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let mut s = 77;
    // 300 of 340 rows of 768 values, some large, some tiny, one zero.
    let (n_in, n, cols, rows) = (340usize, 300usize, 768usize, 520usize);
    let mut x = rand(n_in * cols, &mut s, 1.0);
    for (r, row) in x.chunks_mut(cols).enumerate() { let f = if r == 5 { 0.0 } else { 2f32.powi((r % 40) as i32 - 20) * (1.0 + r as f32 / 97.0) }; row.iter_mut().for_each(|v| *v *= f); }
    let idx: Vec<u32> = (0..n).map(|r| ((r * 7 + 3) % n_in) as u32).collect();
    for f16 in [false, true] {
        // Halves cannot hold the smallest rows exactly: the reference reads what they hold.
        let x: Vec<f32> = if f16 { x.iter().map(|&v| half::f16::from_f32(v / 128.0).to_f32()).collect() } else { x.clone() };
        let xd = put(&if f16 { x.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect::<Vec<u8>>() } else { x.iter().flat_map(|v| v.to_le_bytes()).collect() });
        let (id, qd, sd) = (put(&raw(&idx)), be.alloc(2 * cols * n).unwrap(), be.alloc(4 * n).unwrap());
        be.quant_f8(xd.addr(), cols, f16, id.addr(), cols, n, qd.addr(), 2 * cols, sd.addr()).unwrap();
        let q: Vec<u8> = be.get(&qd, 0, 2 * cols * n).unwrap();
        let sc: Vec<f32> = be.get(&sd, 0, n).unwrap();
        let mut xq = vec![0f64; n * cols];
        for r in 0..n {
            let row = &x[idx[r] as usize * cols..][..cols];
            let m = row.iter().fold(0f32, |m, v| m.max(v.abs()));
            let f = if m > 0.0 { 2f32.powi(7 - m.log2().floor() as i32) } else { 1.0 };
            assert_eq!(sc[r], 1.0 / f, "f16 {f16} row {r}: factor of a row with largest value {m}");
            for c in 0..cols {
                let (h, l) = (near(row[c] * f), e4m3(q[2 * cols * r + c]).expect("a NaN code"));
                assert_eq!(l, h, "f16 {f16} row {r} value {c}: {} scaled", row[c] * f);
                let l2 = e4m3(q[2 * cols * r + cols + c]).expect("a NaN code");
                assert_eq!(l2, near(row[c] * f - h), "f16 {f16} row {r} value {c}: the rest");
                xq[r * cols + c] = (h as f64 + l2 as f64) * sc[r] as f64;
            }
        }
        if f16 { continue; }
        for wide in [false, true] {
            let (wb, wf) = weights(GgmlType::MXFP4, rows, cols, &mut s, 0.1, wide);
            let wd = put(&wb);
            for (big, xrow, lim) in [(false, false, None), (true, false, None), (false, true, Some(16.0f32)), (true, true, Some(16.0)), (true, false, Some(0.0))] {
                // Tiles: full ones and a short last one; every y row belongs to one tile.
                let bm = if big { 256 } else { 128 };
                let tiles: Vec<u64> = (0..n).step_by(bm).flat_map(|a| [wd.addr(), a as u64 | (bm.min(n - a) as u64) << 32]).collect();
                let td = put(&tiles.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>());
                let at: Vec<u32> = (0..n).map(|r| if xrow { ((r * 11 + 2) % n) as u32 } else { r as u32 }).collect();
                let ad = put(&raw(&at));
                let yd = be.alloc(4 * n * rows).unwrap();
                be.moe_f8(td.addr(), tiles.len() / 2, big, rows, cols, qd.addr(), 2 * cols, sd.addr(), if xrow { ad.addr() } else { 0 }, yd.addr(), rows, lim).unwrap();
                be.moe_f8(td.addr(), 0, big, rows, cols, qd.addr(), 2 * cols, sd.addr(), 0, yd.addr(), rows, lim).unwrap();
                let y: Vec<f32> = match lim {
                    None => be.get(&yd, 0, n * rows).unwrap(),
                    Some(_) => be.get::<u16>(&yd, 0, n * rows).unwrap().into_iter().map(|h| half::f16::from_bits(h).to_f32()).collect(),
                };
                // Floats: per output row the error against the row's size (a weight block far below its row's largest is
                // rounded). Halves: each value within what that error of its sum makes of the square, and a half's rounding.
                let step = |v: f64| 2f64.powi((v.abs().max(6.2e-5).log2().floor() as i32 - 10).max(-24));
                let mut worst = 0f64;
                for r in 0..n {
                    let xr = &xq[at[r] as usize * cols..][..cols];
                    let v: Vec<f64> = (0..rows).map(|i| wf[i * cols..][..cols].iter().zip(xr).map(|(a, b)| *a as f64 * b).sum()).collect();
                    let y = &y[r * rows..][..rows];
                    let size = v.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let Some(l) = lim.map(|l| l as f64) else {
                        let e = v.iter().zip(y).map(|(v, y)| (v - *y as f64).powi(2)).sum::<f64>().sqrt();
                        assert!(size > 0.0 || e == 0.0, "row {r}: a zero row");
                        if size > 0.0 { worst = worst.max(e / size / 1e-5); }
                        continue;
                    };
                    let off = 2e-5 * size / (rows as f64).sqrt();
                    for (v, y) in v.iter().zip(y) {
                        let t = if l > 0.0 { l * (v / l).tanh() } else { *v }.max(0.0);
                        if t * t >= 65504.0 { assert!(*y >= 65472.0, "row {r}: {y} for {}", t * t); continue; }
                        worst = worst.max((t * t - *y as f64).abs() / (2.0 * t * off + off * off + 0.501 * step(t * t)));
                    }
                }
                eprintln!("moe_f8 on {}: big {big}, xrow {xrow}, lim {lim:?}, wide {wide}: {worst:.2} of the tolerance", backend_name());
                // RADV leaves open how `packHalf2x16` rounds and how exact `tanh` is.
                assert!(worst <= if lim.is_some() && backend_name() == "vulkan" { 4.0 } else { 1.0 }, "big {big} xrow {xrow} lim {lim:?} wide {wide}: {worst}");
            }
        }
    }
}

/// `moe_f8_cols` on weights stored by column (tiles of 128 rows x 32 columns, `GgmlType::MXFP4Cols`) gives the bits of `moe_f8`:
/// NemoChonk's down shape and others, block scales near and up to 27 binades apart, rows mostly zero as the squared ReLU
/// leaves them, tiles of both sizes with a short last one, with and without `xrow`.
#[test]
fn f8_gemm_by_column_gives_the_bits_of_the_rows() {
    let be = match rusting_strata::backend::open(Some(backend_name()), 0) { Ok(b) => b, Err(e) => return eprintln!("SKIP: {}: {e:#}", backend_name()) };
    if !be.moe_f8_ok() || !be.moe_f8_cols_ok() { return eprintln!("SKIP: {} has no 8-bit float GEMM by column", backend_name()); }
    let put = |b: &[u8]| { let d = be.alloc(b.len()).unwrap(); be.htod(b, &d, 0).unwrap(); d };
    let mut s = 91;
    let n = 300usize;
    for (rows, cols) in [(768usize, 4096usize), (128, 64), (256, 512), (384, 1088)] {
        let x: Vec<f32> = rand(n * cols, &mut s, 1.0).into_iter().map(|v| if v < 0.7 { 0.0 } else { v * v * 9.0 }).collect();
        let xd = put(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let (qd, sd) = (be.alloc(2 * cols * n).unwrap(), be.alloc(4 * n).unwrap());
        be.quant_f8(xd.addr(), cols, false, 0, cols, n, qd.addr(), 2 * cols, sd.addr()).unwrap();
        for wide in [false, true] {
            let (w, _) = weights(GgmlType::MXFP4, rows, cols, &mut s, 0.1, wide);
            let (rb, ng, mut c) = (cols / 32 * 17, cols / 32, vec![0u8; w.len()]);
            for r in 0..rows { for g in 0..ng {
                let (b, o, q) = (&w[r * rb + g * 17..][..17], (r / 128 * ng + g) * 2176, r % 128);
                c[o + q] = b[0];
                for i in 0..32 { let v = if i < 16 { b[1 + i] & 15 } else { b[1 + i - 16] >> 4 }; c[o + 128 + 64 * i + q % 64] |= v << (4 * (q / 64)); }
            } }
            let (wd, cd) = (put(&w), put(&c));
            for (big, xrow) in [(false, false), (true, false), (false, true), (true, true)] {
                let bm = if big { 256 } else { 128 };
                let run = |w: u64, by_col: bool| -> Vec<u32> {
                    let tiles: Vec<u8> = (0..n).step_by(bm).flat_map(|a| [w, a as u64 | (bm.min(n - a) as u64) << 32]).flat_map(|t| t.to_le_bytes()).collect();
                    let (td, ad) = (put(&tiles), put(&(0..n).flat_map(|r| (((r * 11 + 2) % n) as u32).to_le_bytes()).collect::<Vec<u8>>()));
                    let yd = be.alloc(4 * n * rows).unwrap();
                    be.memset(&yd).unwrap();
                    let at = if xrow { ad.addr() } else { 0 };
                    if by_col { be.moe_f8_cols(td.addr(), tiles.len() / 16, big, rows, cols, qd.addr(), 2 * cols, sd.addr(), at, yd.addr(), rows).unwrap(); }
                    else { be.moe_f8(td.addr(), tiles.len() / 16, big, rows, cols, qd.addr(), 2 * cols, sd.addr(), at, yd.addr(), rows, None).unwrap(); }
                    be.get(&yd, 0, n * rows).unwrap()
                };
                let (a, b) = (run(wd.addr(), false), run(cd.addr(), true));
                let d = a.iter().zip(&b).filter(|(a, b)| a != b).count();
                eprintln!("moe_f8_cols on {}: {rows} x {cols}, big {big}, xrow {xrow}, wide {wide}: {d} of {} values differ", backend_name(), a.len());
                assert!(d == 0 && a.iter().filter(|&&v| v != 0).count() > a.len() / 2);
            }
        }
    }
}

/// Timing, by hand: the routed experts of a layer for a chunk of 8192 tokens (512 experts, latent 768, 4096 hidden, 10 a
/// token, NemoChonk Nano's, unless `NEMO_BENCH` = "hidden,picks" says else) on the 8-bit float GEMM and on the int8 one, ups, squared ReLU
/// and downs, all weights in VRAM.
#[test]
#[ignore = "a measurement"]
fn bench_f8_against_int8() {
    let be = match rusting_strata::backend::open(Some(backend_name()), 0) { Ok(b) => b, Err(e) => return eprintln!("SKIP: {e:#}") };
    let v: Vec<usize> = std::env::var("NEMO_BENCH").unwrap_or("4096,10".into()).split(',').map(|x| x.parse().unwrap()).collect();
    let (ne, nl, nf, k, nt) = (512usize, 768usize, v[0], v[1], 8192usize);
    let mut s = 3;
    let (up, down) = (weights(GgmlType::MXFP4, nf, nl, &mut s, 0.1, false).0, weights(GgmlType::MXFP4, nl, nf, &mut s, 0.05, false).0);
    // 32 different places for the weights, so that they do not all come from the cache. `NEMO_BENCH_SPAN` spreads them over
    // that many GiB, and `NEMO_BENCH_PORTIONS` binds those in portions, as the expert cache's arena is.
    let copies = 32;
    let least = up.len().max(down.len()).next_multiple_of(256);
    let span = std::env::var("NEMO_BENCH_SPAN").map_or(0, |v| v.parse::<usize>().unwrap() << 30).max(2 * copies * least);
    let slot = span / (2 * copies) / 256 * 256;
    let w = if std::env::var_os("NEMO_BENCH_PORTIONS").is_some() {
        let r = be.portions(span, 64 << 20, false).unwrap().expect("no memory in portions");
        r.bind_to(span).unwrap();
        rusting_strata::backend::Buf::new(r.addr(), span, r)
    } else { be.alloc(span).unwrap() };
    for c in 0..copies { be.htod(&up, &w, 2 * c * slot).unwrap(); be.htod(&down, &w, (2 * c + 1) * slot).unwrap(); }
    // Pairs an expert: uneven, as the router's choice is (an expert's share falls as 1 / sqrt of its rank).
    let share: Vec<f64> = (0..ne).map(|e| 1.0 / (1.0 + e as f64).sqrt()).collect();
    let sum: f64 = share.iter().sum();
    let pairs: Vec<usize> = share.iter().map(|x| ((x / sum * (nt * k) as f64) as usize).clamp(1, 8192)).collect();
    let xd = be.alloc(4 * nt * nl).unwrap();
    be.put(&rand(nt * nl, &mut s, 1.0), &xd, 0).unwrap();
    let mut units: Vec<Vec<usize>> = vec![vec![]];
    let mut fill = 0;
    for e in 0..ne { if fill + pairs[e] > 8192 { units.push(vec![]); fill = 0; } units.last_mut().unwrap().push(e); fill += pairs[e]; }
    let maxp = 8192usize;
    let bufs: Vec<_> = [2 * nl * maxp, 4 * maxp, 4 * nf * maxp, 2 * nf * maxp, 4 * maxp, 4 * nl * maxp].iter().map(|&n| be.alloc(n).unwrap()).collect();
    let at = |i: usize| bufs[i].addr();
    let tab = |f8: bool| -> Vec<(rusting_strata::backend::Buf, usize, usize, rusting_strata::backend::Buf, usize)> { units.iter().map(|u| {
        let big = |n: usize| if f8 && n >= 512 { n / 256 * 256 } else { 0 };
        let (mut t, mut row, mut nb) = (vec![0u64; 0], vec![0u32; 0], 0);
        for side in 0..2 { for wide in [true, false] {
            let mut m0 = 0;
            for &e in u {
                let (n, b) = (pairs[e], big(pairs[e]));
                let (r, bm) = if wide { (0..b, 256) } else { (b..n, rusting_strata::backend::GEMM_BM) };
                for a in r.step_by(bm) { t.extend([w.addr() + ((2 * (e % copies) + side) * slot) as u64, (m0 + a) as u64 | (bm.min(n - a) as u64) << 32]); if wide && side == 0 { nb += 1; } }
                m0 += n;
            }
        } }
        for &e in u { row.extend((0..pairs[e]).map(|i| ((i * 31 + e * 7) % nt) as u32)); }
        let (td, rd) = (be.alloc(8 * t.len()).unwrap(), be.alloc(4 * row.len()).unwrap());
        be.put(&t, &td, 0).unwrap();
        be.put(&row, &rd, 0).unwrap();
        (td, t.len() / 4, nb, rd, row.len())
    }).collect() };
    let (tf, ti) = (tab(true), tab(false));
    let time = |f: &dyn Fn()| { let mut best = f64::MAX; for _ in 0..7 { be.sync().unwrap(); let t = std::time::Instant::now(); f(); be.sync().unwrap(); best = best.min(t.elapsed().as_secs_f64() * 1e3); } best };
    let int8 = time(&|| for (t, nn, _, r, pn) in &ti {
        be.gemm(GgmlType::MXFP4, nf, nl, t.addr(), *nn, xd.addr(), nl, nt, r.addr(), at(2), nf, 0).unwrap();
        be.relu_sqr(at(2), pn * nf, 16.0).unwrap();
        be.gemm(GgmlType::MXFP4, nl, nf, t.addr() + 16 * *nn as u64, *nn, at(2), nf, *pn, 0, at(5), nl, 0).unwrap();
    });
    eprintln!("{} pairs of {ne} experts {nf} x {nl} in {} units: int8 {int8:.2} ms a layer", pairs.iter().sum::<usize>(), units.len());
    if !be.moe_f8_ok() { return; }
    let part = |quant: bool, gemm: bool| time(&|| for (t, nn, nb, r, pn) in &tf {
        let ta = |i: usize| t.addr() + 16 * i as u64;
        if quant { be.quant_f8(xd.addr(), nl, false, r.addr(), nl, *pn, at(0), 2 * nl, at(1)).unwrap(); }
        if gemm {
            be.moe_f8(ta(0), *nb, true, nf, nl, at(0), 2 * nl, at(1), 0, at(2), nf, Some(16.0)).unwrap();
            be.moe_f8(ta(*nb), nn - nb, false, nf, nl, at(0), 2 * nl, at(1), 0, at(2), nf, Some(16.0)).unwrap();
        }
        if quant { be.quant_f8(at(2), nf, true, 0, nf, *pn, at(3), 2 * nf, at(4)).unwrap(); }
        if gemm {
            be.moe_f8(ta(*nn), *nb, true, nl, nf, at(3), 2 * nf, at(4), 0, at(5), nl, None).unwrap();
            be.moe_f8(ta(nn + nb), nn - nb, false, nl, nf, at(3), 2 * nf, at(4), 0, at(5), nl, None).unwrap();
        }
    });
    let (all, q, g) = (part(true, true), part(true, false), part(false, true));
    eprintln!("8-bit floats {all:.2} ms a layer (rows {q:.2}, GEMMs {g:.2})");
}
