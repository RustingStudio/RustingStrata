mod common;
use rusting_strata::quant::{GgmlType, dequant_row, f8_e4m3_to_f32, ue4m3};

fn check(name: &str, ty: GgmlType) {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    let raw = std::fs::read(format!("{dir}{name}.raw")).unwrap();
    let want: Vec<f32> = std::fs::read(format!("{dir}{name}.f32")).unwrap()
        .chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(raw.len(), ty.row_bytes(want.len() as u64), "{name} size");
    let mut got = vec![0f32; want.len()];
    dequant_row(ty, &raw, &mut got);
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() <= 1e-6 * w.abs().max(1.0), "{name}[{i}]: got {g} want {w}");
    }
}

#[test] fn f32_() { check("F32", GgmlType::F32) }
#[test] fn bf16() { check("BF16", GgmlType::BF16) }
#[test] fn q8_0() { check("Q8_0", GgmlType::Q8_0) }
#[test] fn q2_k() { check("Q2_K", GgmlType::Q2K) }
#[test] fn q3_k() { check("Q3_K", GgmlType::Q3K) }
#[test] fn q4_k() { check("Q4_K", GgmlType::Q4K) }
#[test] fn q5_k() { check("Q5_K", GgmlType::Q5K) }
#[test] fn q6_k() { check("Q6_K", GgmlType::Q6K) }
#[test] fn tq1_0() { check("TQ1_0", GgmlType::TQ1_0) }
#[test] fn tq2_0() { check("TQ2_0", GgmlType::TQ2_0) }
/// The rounding repack of `STRATA_NEMO_FP8` against the bytes of papillon's converter (tools/gen_mxfp8_rounded.py), on edge
/// cases and random blocks. `STRATA_MXFP8_ROUNDED`: a directory with a larger set of the same files.
#[test]
fn mxfp8_rounding_matches_the_converter() {
    use rusting_strata::quant::bf16_blocks_to_mxfp8_rounded as rounded;
    let dirs = [Some(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures").to_string()), std::env::var("STRATA_MXFP8_ROUNDED").ok()];
    for dir in dirs.into_iter().flatten() {
        let (raw, want) = (std::fs::read(format!("{dir}/mxfp8_rounded.raw")).unwrap(), std::fs::read(format!("{dir}/mxfp8_rounded.mxfp8")).unwrap());
        assert_eq!(raw.len() / 64 * 33, want.len());
        let mut got = vec![0u8; want.len()];
        let t = std::time::Instant::now();
        assert!(rounded(&raw, &mut got));
        eprintln!("{} blocks, {:.2} GB/s of BF16 on one thread", raw.len() / 64, raw.len() as f64 / t.elapsed().as_secs_f64() / 1e9);
        for (i, (g, w)) in got.chunks(33).zip(want.chunks(33)).enumerate() { assert_eq!(g, w, "block {i}: {:02x?}", &raw[64 * i..64 * i + 64]); }
    }
    for bad in [0x7F80u16, 0xFF80, 0x7FC0, 0xFFFF] {
        let mut b = [0u8; 64];
        b[10..12].copy_from_slice(&bad.to_le_bytes());
        assert!(!rounded(&b, &mut [0u8; 33]), "{bad:#x}");
    }
}
#[test] fn rejects_unknown() { assert!(GgmlType::from_u32(24).is_err()); } // I8 is not supported
#[test]
fn names_the_gyro_l_types() {
    // The pair trellis of Gyro-L is not ported: the error must name the type, not read as "unknown" (issue #30).
    let e = GgmlType::from_u32(148).unwrap_err().to_string();
    assert!(e.contains("TQP6") && e.contains("Gyro-L"), "{e}");
    assert!(GgmlType::from_u32(150).unwrap_err().to_string().contains("unknown"));
}
// Random blocks decoded by the reference C++ decoder (tools/gen_tq_fixtures.cpp).
#[test] fn tq2_t() { check("TQ2_T", GgmlType::TQ2T) }
#[test] fn tqk6() { check("TQK6", GgmlType::TQK6) }
#[test] fn tqk7() { check("TQK7", GgmlType::TQK7) }

/// One Q4_0 block (value = (q - 8) d) and one Q5_0 block (32 high bits after d; value = (q - 16) d): element j is
/// the low nibble of byte j, j + 16 the high nibble.
#[test]
fn q4_0_and_q5_0_blocks() {
    let d = half::f16::from_f32(0.25).to_le_bytes();
    let nib: Vec<u8> = (0..16u8).map(|j| j | (15 - j) << 4).collect();
    let qh: u32 = 0xA5A5_0F0F;
    let q4 = [&d[..], &nib].concat();
    let q5 = [&d[..], &qh.to_le_bytes(), &nib].concat();
    for (id, b, want) in [
        (2, q4, (0..32).map(|j| (if j < 16 { j } else { 31 - j }) as f32 - 8.0).collect::<Vec<_>>()),
        (6, q5, (0..32).map(|j| ((if j < 16 { j } else { 31 - j }) | ((qh >> j) & 1) << 4) as f32 - 16.0).collect()),
    ] {
        let ty = GgmlType::from_u32(id).unwrap();
        assert_eq!(ty.row_bytes(32), b.len());
        let mut y = [0f32; 32];
        dequant_row(ty, &b, &mut y);
        for j in 0..32 { assert_eq!(y[j], 0.25 * want[j], "{} element {j}", ty.name()); }
    }
}

/// One Q4_1 block (f16 d, f16 m; value = q d + m) and one Q5_1 block (32 high bits after d and m).
#[test]
fn q4_1_and_q5_1_blocks() {
    let dm = [half::f16::from_f32(0.25).to_le_bytes(), half::f16::from_f32(-1.5).to_le_bytes()].concat();
    let nib: Vec<u8> = (0..16u8).map(|j| j | (15 - j) << 4).collect();
    let qh: u32 = 0xA5A5_0F0F;
    for (id, b, n) in [(3, [&dm[..], &nib].concat(), 20), (7, [&dm[..], &qh.to_le_bytes(), &nib].concat(), 24)] {
        let ty = GgmlType::from_u32(id).unwrap();
        assert_eq!(ty.row_bytes(32), n);
        let mut y = [0f32; 32];
        dequant_row(ty, &b, &mut y);
        for j in 0..32u32 {
            let q = (if j < 16 { j } else { 31 - j }) | if id == 7 { ((qh >> j) & 1) << 4 } else { 0 };
            assert_eq!(y[j as usize], 0.25 * q as f32 - 1.5, "{} element {j}", ty.name());
        }
    }
}

/// One IQ4_NL block: f16 scale, then 16 bytes holding elements j (low nibble) and j + 16 (high nibble).
#[test]
fn iq4_nl_block() {
    const K: [f32; 16] = [-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.];
    let ty = GgmlType::from_u32(20).unwrap();
    assert_eq!((ty.name(), ty.row_bytes(32)), ("IQ4_NL", 18));
    let mut b = half::f16::from_f32(0.5).to_le_bytes().to_vec();
    b.extend((0..16u8).map(|j| j | (15 - j) << 4));
    let mut y = [0f32; 32];
    dequant_row(ty, &b, &mut y);
    for j in 0..16 { assert_eq!((y[j], y[j + 16]), (0.5 * K[j], 0.5 * K[15 - j]), "element {j}"); }
}
#[test] fn iq2_xs() { check("IQ2_XS", GgmlType::IQ2XS) }
#[test] fn tq_int_dot_matches_dequant() {
    use rusting_strata::cpu_moe::{int_dot, quantize_q8k};
    let mut s = 0x9E37_79B9u32;
    let mut rnd = move || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s };
    // The Q8_K activations the integer dot sees, dequantized back to f32 (256 values a block; max / -127 a block).
    let seen = |x: &[f32]| -> Vec<f32> {
        x.chunks(256).flat_map(|b| {
            let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            let max = b.iter().copied().find(|v| v.abs() == amax).unwrap_or(0.0);
            if amax == 0.0 { return vec![0.0; b.len()]; }
            let is = -127.0 / max;
            b.iter().map(move |v| ((is * v).round_ties_even() as i32).min(127) as f32 / is).collect::<Vec<_>>()
        }).collect()
    };
    let x: Vec<f32> = (0..256).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
    let seen = seen(&x);
    let xq = quantize_q8k(&x);
    for ty in [GgmlType::TQ1_0, GgmlType::TQ2_0] {
        let (bb, off) = (ty.block_bytes(), if ty == GgmlType::TQ1_0 { 52 } else { 64 });
        let mut raw: Vec<u8> = (0..bb).map(|_| rnd() as u8).collect();
        raw[off..off + 2].copy_from_slice(&half::f16::from_f32(0.25).to_le_bytes());
        let mut w = vec![0f32; 256];
        dequant_row(ty, &raw, &mut w);
        let got = int_dot(ty).unwrap()(&raw, &xq);
        let want: f32 = w.iter().zip(&seen).map(|(a, b)| a * b).sum();
        assert!((got - want).abs() <= 1e-5 * want.abs().max(1.0), "{}: {got} vs {want}", ty.name());
    }
}

#[test] fn iq3_xxs() { check("IQ3_XXS", GgmlType::IQ3XXS) }
#[test] fn iq4_xs() { check("IQ4_XS", GgmlType::IQ4XS) }

#[test]
fn matvec_matches_rowwise_dequant() {
    let Some(p) = common::model_path() else { return };
    let g = rusting_strata::gguf::Gguf::open(&p).unwrap();
    let w = rusting_strata::weights::Weights::new(&g).unwrap();
    assert!(w.validate(usize::MAX).unwrap());
    let Ok(full) = w.layer(0, "ffn_down_exps.weight") else { return eprintln!("SKIP: dense model") };
    let n_expert = rusting_strata::config::ModelConfig::from_gguf(&g).unwrap().n_expert;
    let t = full.expert(7, n_expert); // IQ3_XXS, 2048 rows x 512 on the default model
    if common::is_default_model(&p) { assert_eq!((t.rows, t.cols), (2048, 512)); }
    let x: Vec<f32> = (0..t.cols).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
    let mut y = vec![0f32; t.rows];
    t.matvec(&x, &mut y);
    let mut row = vec![0f32; t.cols];
    for r in [0, 1, 1000, t.rows - 1] {
        t.row(r, &mut row);
        let want: f32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
        assert!((y[r] - want).abs() < 1e-4, "row {r}");
    }
    // Expert slice must point at the right bytes: expert 7 row 0 == full tensor row 7*rows.
    let mut a = vec![0f32; t.cols];
    full.row(7 * t.rows, &mut a);
    t.row(0, &mut row);
    assert_eq!(a, row);
}

#[test]
fn f16_and_q2_0_blocks() {
    assert_eq!(GgmlType::from_u32(1).unwrap(), GgmlType::F16);
    assert_eq!(GgmlType::from_u32(42).unwrap(), GgmlType::Q2_0);
    let mut y = [0f32; 2];
    dequant_row(GgmlType::F16, &[0x00, 0x3c, 0x00, 0xc0], &mut y); // 1.0, -2.0
    assert_eq!(y, [1.0, -2.0]);
    // Q2_0: f16 d = 0.5, codes cycle 0,1,2,3 in each byte (0b11_10_01_00 = 0xE4) -> -1,0,1,2 times d.
    let mut blk = vec![0x00, 0x38];
    blk.extend([0xE4u8; 16]);
    assert_eq!(GgmlType::Q2_0.row_bytes(64), 18);
    assert!(!GgmlType::F16.gpu("cuda") && GgmlType::Q2_0.gpu("cuda") && GgmlType::Q2_0.gpu("vulkan") && GgmlType::IQ2XS.gpu("vulkan"));
    let mut y = [0f32; 64];
    dequant_row(GgmlType::Q2_0, &blk, &mut y);
    for (j, v) in y.iter().enumerate() { assert_eq!(*v, [-0.5, 0.0, 0.5, 1.0][j % 4], "j={j}"); }
}

#[test]
fn nvfp4_and_f8_e4m3_blocks() {
    assert_eq!(GgmlType::from_u32(40).unwrap(), GgmlType::NVFP4);
    assert_eq!(GgmlType::from_u32(43).unwrap(), GgmlType::F8E4M3);
    assert_eq!(GgmlType::NVFP4.row_bytes(64), 36);
    assert_eq!(GgmlType::F8E4M3.row_bytes(8), 8);
    assert!(!GgmlType::NVFP4.float_x() && GgmlType::F8E4M3.float_x());
    assert!(GgmlType::NVFP4.gpu("vulkan") && GgmlType::NVFP4.gpu("cuda"));
    assert!(GgmlType::F8E4M3.gpu("vulkan") && GgmlType::F8E4M3.gpu("cuda"));
    assert!(GgmlType::MXFP4.gpu("vulkan") && GgmlType::MXFP4.gpu("hip") && GgmlType::MXFP4.gpu("cuda"));
    assert!(GgmlType::MXFP8.gpu("vulkan") && GgmlType::MXFP8.gpu("hip") && !GgmlType::MXFP8.gpu("cuda"));
    assert!(GgmlType::MXFP8.float_x() && GgmlType::MXFP8.block_elems() == 32 && GgmlType::MXFP8.block_bytes() == 33);

    assert_eq!(ue4m3(0), 0.0);
    assert_eq!(ue4m3(0x7F), 0.0);
    assert_eq!(ue4m3(0x01), 1.0 / 1024.0);
    assert_eq!(ue4m3(0x38), 0.5);
    assert_eq!(ue4m3(0x40), 1.0);

    assert_eq!(f8_e4m3_to_f32(0), 0.0);
    assert_eq!(f8_e4m3_to_f32(0x7F), 0.0);
    assert_eq!(f8_e4m3_to_f32(0xFF), 0.0);
    assert_eq!(f8_e4m3_to_f32(0x01), 1.0 / 512.0);
    assert_eq!(f8_e4m3_to_f32(0x38), 1.0);
    assert_eq!(f8_e4m3_to_f32(0xBC), -1.5);

    let mut y8 = [0f32; 4];
    dequant_row(GgmlType::F8E4M3, &[0x00, 0x38, 0xBC, 0x7F], &mut y8);
    assert_eq!(y8, [0.0, 1.0, -1.5, 0.0]);

    // NVFP4 block: 4 sub-blocks of 16 elems. Sub-block 0 scale=0x40 (d=1.0), sub-block 1 scale=0x38 (d=0.5),
    // sub-block 2 scale=0x7F (d=0.0), sub-block 3 scale=0x40 (d=1.0).
    let mut blk = vec![0u8; 36];
    blk[0..4].copy_from_slice(&[0x40, 0x38, 0x7F, 0x40]);
    for j in 0..8 {
        blk[4 + j] = 0x92;        // lo=2 (+2), hi=9 (-1) -> *1.0 = [2, -1]
        blk[12 + j] = 0x73;       // lo=3 (+3), hi=7 (+12) -> *0.5 = [1.5, 6.0]
        blk[20 + j] = 0xFE;       // scaled by 0 -> [0.0, 0.0]
        blk[28 + j] = 0xFA;       // lo=10 (-2), hi=15 (-12) -> *1.0 = [-2.0, -12.0]
    }
    let mut y4 = [0f32; 64];
    dequant_row(GgmlType::NVFP4, &blk, &mut y4);
    for j in 0..8 {
        assert_eq!(y4[j], 2.0);
        assert_eq!(y4[8 + j], -1.0);
        assert_eq!(y4[16 + j], 1.5);
        assert_eq!(y4[24 + j], 6.0);
        assert_eq!(y4[32 + j], 0.0);
        assert_eq!(y4[40 + j], 0.0);
        assert_eq!(y4[48 + j], -2.0);
        assert_eq!(y4[56 + j], -12.0);
    }

    // A matrix's scalar `.scale` multiplies every row, and an expert cut out of it keeps it.
    let raw_exps = [&blk[..], &blk[..]].concat();
    let mat3d = rusting_strata::deepseek::mat::Mat { data: &raw_exps, ty: GgmlType::NVFP4, rows: 2, cols: 64, cpu: true, gpu: None, scale: -2.0 };
    let mut r1 = [0f32; 64];
    mat3d.expert_host(1, 2).row_into(0, &mut r1);
    assert_eq!(r1[0], -4.0);
}

/// `matvec_many_cpu` gives the bits of one `Mat::matvec` per matrix. The row counts are not multiples of the 32-row
/// work chunk, so a chunk covers the end of one matrix and the start of the next.
#[test]
fn matvec_many_cpu_matches_matvec() {
    use rusting_strata::deepseek::mat::{Mat, matvec_many_cpu};
    let cols = 64;
    let mut seed = 7u32;
    let mut rnd = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 16) as u8 };
    // Q8_0 rows: per 32 values an f16 scale (0.5) and 32 int8.
    let raw: Vec<Vec<u8>> = [5usize, 40, 33].iter().map(|&rows| {
        (0..rows * cols / 32).flat_map(|_| [0x00, 0x38].into_iter().chain((0..32).map(|_| rnd())).collect::<Vec<u8>>()).collect()
    }).collect();
    let ms: Vec<Mat> = raw.iter().zip([1.0f32, -2.0, 0.25])
        .map(|(d, scale)| Mat { data: d, ty: GgmlType::Q8_0, rows: d.len() / (cols / 32 * 34), cols, cpu: true, gpu: None, scale }).collect();
    let xs: Vec<Vec<f32>> = (0..3).map(|i| (0..cols).map(|j| ((i * 31 + j * 7) % 23) as f32 / 11.0 - 1.0).collect()).collect();
    let got = matvec_many_cpu(&ms, &xs.iter().map(|x| &x[..]).collect::<Vec<_>>()).expect("the integer dot takes Q8_0");
    let want: Vec<f32> = ms.iter().zip(&xs).flat_map(|(m, x)| { let mut y = vec![0f32; m.rows]; m.matvec(x, &mut y); y }).collect();
    assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    assert!(want.iter().any(|&v| v != 0.0));
}

/// Ternary Bonsai is published as PTQ1_0 and as Q2_0 with the same ternary weights and one scale per 128: every row of
/// the two files decodes to the same floats. Set STRATA_BONSAI_DIR to the folder with both 2B files.
#[test]
fn ptq1_0_decodes_as_the_q2_0_file() {
    let dir = std::env::var("STRATA_BONSAI_DIR").unwrap_or_else(|_| "/mnt/ollama/models/bonsai".into());
    let (a, b) = (format!("{dir}/Ternary-Bonsai-2-2B-PTQ1_0.gguf"), format!("{dir}/Ternary-Bonsai-2-2B-Q2_0.gguf"));
    if !std::path::Path::new(&a).exists() || !std::path::Path::new(&b).exists() { return eprintln!("SKIP: no Bonsai 2B files in {dir}") }
    let (ga, gb) = (rusting_strata::gguf::Gguf::open(a.as_ref()).unwrap(), rusting_strata::gguf::Gguf::open(b.as_ref()).unwrap());
    let (wa, wb) = (rusting_strata::weights::Weights::new(&ga).unwrap(), rusting_strata::weights::Weights::new(&gb).unwrap());
    for name in ["blk.0.attn_qkv.weight", "blk.3.attn_q.weight", "blk.5.ffn_down.weight", "token_embd.weight"] {
        let (ta, tb) = (wa.get(name).unwrap(), wb.get(name).unwrap());
        assert_eq!((ta.ty, tb.ty, ta.rows, ta.cols), (GgmlType::PTQ1_0, GgmlType::Q2_0, tb.rows, tb.cols), "{name}");
        let (mut ra, mut rb) = (vec![0f32; ta.cols], vec![0f32; tb.cols]);
        for r in [0, 1, ta.rows / 2, ta.rows - 1] {
            ta.row(r, &mut ra);
            tb.row(r, &mut rb);
            assert_eq!(ra, rb, "{name} row {r}");
        }
    }
}
