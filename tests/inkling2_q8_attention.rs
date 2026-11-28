//! Deterministic raw Q8 Inkling attention cases for the U/P00/P10/P01/P11 comparison.
//! Select Q8 flags before process startup and set Q8_ATTENTION_DUMP to an output file.
mod common;
use common::{down, up};
use rusting_strata::{backend::Backend, cuda::Gpu};
use std::io::Write;

const GUARD: usize = 16;
const SENTINEL: u32 = 0x7fc0_1234;

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n).map(|i| ((((i * 17 + seed * 23) % 251) as f32) - 125.0) / 128.0).collect()
}

fn packed_q8(rows: usize, nkv: usize, hd: usize, seed: usize) -> Vec<u16> {
    let mut bytes = Vec::new();
    for head in 0..rows * nkv {
        for column in 0..hd {
            bytes.push((((head * 13 + column * 7 + seed * 11) % 241) as i16 - 120) as i8 as u8);
        }
        for block in 0..hd / 32 {
            let scale = half::f16::from_f32((1 + (head + block + seed) % 5) as f32 / 512.0);
            bytes.extend_from_slice(&scale.to_bits().to_le_bytes());
        }
    }
    bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
}

fn guarded(gpu: &dyn Backend, n: usize) -> rusting_strata::backend::Buf {
    up(gpu, &vec![f32::from_bits(SENTINEL); n + 2 * GUARD])
}

fn read_guarded(gpu: &dyn Backend, buf: &rusting_strata::backend::Buf, case: &str) -> Vec<f32> {
    let all = down::<f32>(gpu, buf);
    assert!(all[..GUARD].iter().chain(&all[all.len()-GUARD..]).all(|x| x.to_bits() == SENTINEL), "{case}: guard overwritten");
    let data = &all[GUARD..all.len()-GUARD];
    assert!(data.iter().all(|x| x.is_finite()), "{case}: non-finite or unwritten output");
    data.to_vec()
}

fn record(file: &mut std::fs::File, name: &str, values: &[f32]) {
    writeln!(file, "{name} {}", values.len()).unwrap();
    for value in values { writeln!(file, "{:08x}", value.to_bits()).unwrap(); }
}

fn compare_dump(reference: &str, actual: &str, arm: &str) {
    let mut expected = reference.lines();
    let mut got = actual.lines();
    loop {
        let header = expected.next();
        let actual_header = got.next();
        assert_eq!(header, actual_header, "{arm}: case header mismatch");
        let Some(header) = header else { break };
        let (name, count) = header.rsplit_once(' ').expect("case header includes value count");
        let count: usize = count.parse().expect("case count is an integer");
        assert!(count > 0, "{name}: no values compared");
        for index in 0..count {
            let a = expected.next().expect("reference dump is complete");
            let b = got.next().expect("candidate dump is complete");
            assert_eq!(a, b, "{arm}: case {name}, value {index}");
        }
    }
}

#[test]
fn dump_comparator_rejects_bit_changes_and_missing_values() {
    let baseline = "case 2\n3f800000\n40000000\n";
    compare_dump(baseline, baseline, "self-check");
    assert!(std::panic::catch_unwind(|| compare_dump(baseline, "case 2\n3f800001\n40000000\n", "self-check")).is_err());
    assert!(std::panic::catch_unwind(|| compare_dump(baseline, "case 2\n3f800000\n", "self-check")).is_err());
    assert!(std::panic::catch_unwind(|| compare_dump(baseline, "other 2\n3f800000\n40000000\n", "self-check")).is_err());
}

fn run_parity_subprocesses() {
    let dir = std::env::temp_dir().join(format!("inkling-q8-parity-{}-{}", std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    std::fs::create_dir(&dir).unwrap();
    eprintln!("Q8 parity artifacts: {}", dir.display());
    let exe = std::env::current_exe().unwrap();
    let mut reference = String::new();
    for (arm, shared, decode) in [("P00", "0", "0"), ("P10", "1", "0"), ("P01", "0", "1"), ("P11", "1", "1")] {
        let path = dir.join(format!("{arm}.txt"));
        let output = std::process::Command::new(&exe)
            .args(["--exact", "q8_attention_cases", "--nocapture", "--test-threads=1"])
            .env("Q8_ATTENTION_DUMP", &path)
            .env("STRATA_DS_FAST_KERNELS", "0")
            .env("STRATA_DS_ATTN_OLD", "0")
            .env("STRATA_DS_ATTN_KP4", "0")
            .env("STRATA_DS_ATTN_Q8_SHARED", shared)
            .env("STRATA_DS_ATTN_Q8_HD128", decode)
            .output().expect("run isolated Q8 CUDA case process");
        assert!(output.status.success(), "{arm} failed; artifacts at {}\n{}\n{}", dir.display(),
            String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("executed 72 attention cases"), "{arm}: required cases were not executed; artifacts at {}", dir.display());
        eprintln!("{arm}: executed 72 attention cases");
        let dump = std::fs::read_to_string(&path).expect("child writes dump");
        assert!(!dump.is_empty(), "{arm}: empty dump");
        if arm == "P00" { reference = dump; } else { compare_dump(&reference, &dump, arm); }
    }
    std::fs::remove_dir_all(&dir).expect("remove successful parity artifacts");
}

#[test]
fn q8_attention_cases() {
    if std::env::var_os("Q8_ATTENTION_DUMP").is_none() {
        run_parity_subprocesses();
        return;
    }
    unsafe {
        std::env::set_var("STRATA_KV_K", "q8");
        std::env::set_var("STRATA_KV_V", "q8");
    }
    let gpu = Gpu::new(0).expect("required CUDA device and NVRTC must be available");
    assert_eq!(gpu.kv_mode, 1);
    let gpu = &gpu as &dyn Backend;
    let path = std::env::var_os("Q8_ATTENTION_DUMP").map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join(format!("inkling-q8-attention-{}.txt", std::process::id())));
    let mut file = std::fs::File::create(path).unwrap();
    let mut count = 0;
    for seed in [1, 2, 3] {
        for (rows, nh, nr, pointer, pos, hd) in [
            (1, 1, 28, false, 0, 128), (63, 2, 32, false, 62, 128), (64, 4, 40, false, 63, 128),
            (65, 1, 28, false, 64, 128), (127, 2, 32, false, 126, 128), (128, 4, 40, false, 127, 128),
            (129, 4, 28, false, 128, 128), (65, 2, 32, true, 63, 128), (65, 2, 32, true, 64, 128),
            (65, 2, 32, true, 65, 128), (129, 1, 40, true, 130943, 128),
            (65, 2, 28, false, 64, 32), (65, 2, 28, false, 64, 64),
        ] {
            let (nkv, ext) = (1, 8);
            let q = up(gpu, &values(nh * hd, seed));
            let r = up(gpu, &values(nh * nr, seed + 1));
            let sink = up(gpu, &values(nh, seed + 2));
            let gate = up(gpu, &values(nh * hd, seed + 3));
            let k = up(gpu, &packed_q8(rows, nkv, hd, seed + 4));
            let v = up(gpu, &packed_q8(rows, nkv, hd, seed + 5));
            let bias = up(gpu, &values(ext * nr, seed + 6));
            let score = guarded(gpu, nh * rows.div_ceil(64) * (hd + 2));
            let out = guarded(gpu, nh * hd);
            let scratch_addr = score.addr() + (GUARD * 4) as u64;
            let out_addr = out.addr() + (GUARD * 4) as u64;
            if pointer {
                let position = up(gpu, &[pos as i32]);
                gpu.ink_attn_pos(q.addr(), r.addr(), sink.addr(), gate.addr(), k.addr(), v.addr(), bias.addr(), scratch_addr, out_addr,
                    rows, rows, position.addr(), nh, nkv, hd, nr, ext).unwrap();
            } else {
                gpu.ink_attn(q.addr(), r.addr(), sink.addr(), gate.addr(), k.addr(), v.addr(), bias.addr(), scratch_addr, out_addr,
                    rows, pos, nh, nkv, hd, nr, ext).unwrap();
            }
            let name = format!("decode_seed{seed}_rows{rows}_gqa{nh}_hd{hd}_nr{nr}_ptr{pointer}_pos{pos}");
            record(&mut file, &format!("{name}_split"), &read_guarded(gpu, &score, &name));
            record(&mut file, &format!("{name}_out"), &read_guarded(gpu, &out, &name));
            count += 1;
        }
        for (pos, nt, nh, separate, hd, win) in [
            (0, 64, 1, true, 128, 0), (67, 21, 2, true, 128, 0),
            (33, 64, 4, false, 128, 0), (17, 256, 4, true, 128, 0),
            (17, 21, 2, true, 32, 0), (17, 21, 2, true, 64, 0),
            (17, 21, 5, true, 128, 0), (17, 21, 2, true, 128, 8),
        ] {
            let (nkv, nr, ext) = (1, 28, 8);
            let q = up(gpu, &values(nt * nh * hd, seed));
            let r = up(gpu, &values(nt * nh * nr, seed + 1));
            let sink = up(gpu, &values(nt * nh, seed + 2));
            let gate = up(gpu, &values(nt * nh * hd, seed + 3));
            let k = up(gpu, &packed_q8(if separate { pos.max(1) } else { pos + nt }, nkv, hd, seed + 4));
            let v = up(gpu, &packed_q8(if separate { pos.max(1) } else { pos + nt }, nkv, hd, seed + 5));
            let new_k = up(gpu, &packed_q8(nt, nkv, hd, seed + 6));
            let new_v = up(gpu, &packed_q8(nt, nkv, hd, seed + 7));
            let bias = up(gpu, &values(ext * nr, seed + 8));
            let out = guarded(gpu, nt * nh * hd);
            gpu.ink_attn_prefill(q.addr(), r.addr(), sink.addr(), gate.addr(), k.addr(), v.addr(),
                if separate { new_k.addr() } else { 0 }, if separate { new_v.addr() } else { 0 }, bias.addr(),
                out.addr() + (GUARD * 4) as u64, pos, nt, nh, nkv, hd, nr, ext, if separate { pos.max(1) } else { pos + nt }, win).unwrap();
            let name = format!("prefill_seed{seed}_pos{pos}_nt{nt}_gqa{nh}_hd{hd}_win{win}_new{separate}");
            record(&mut file, &name, &read_guarded(gpu, &out, &name));
            count += 1;
        }
    }
    assert_eq!(count, 63, "all required planned Q8 cases must execute");
    for (k_mode, v_mode) in [
        ("f16", "f16"), ("q4", "q4"), ("q2", "q2"),
        ("turbo4", "turbo4"), ("turbo3", "turbo3"), ("turbo2", "turbo2"),
        ("q8", "f16"), ("f16", "q8"), ("q4", "q8"),
    ] {
        unsafe {
            std::env::set_var("STRATA_KV_K", k_mode);
            std::env::set_var("STRATA_KV_V", v_mode);
        }
        let fallback = Gpu::new(0).expect("required fallback CUDA backend must initialize");
        let gpu = &fallback as &dyn Backend;
        let (rows, nt, nh, nkv, hd, nr, ext) = (65, 17, 2, 1, 128, 28, 8);
        let q = up(gpu, &values(nt * nh * hd, 11));
        let r = up(gpu, &values(nt * nh * nr, 12));
        let sink = up(gpu, &values(nt * nh, 13));
        let gate = up(gpu, &values(nt * nh * hd, 14));
        let k = up(gpu, &values(rows * nkv * hd, 15));
        let v = up(gpu, &values(rows * nkv * hd, 16));
        let kc = gpu.zeros::<u16>(gpu.kv_words(rows * nkv * hd)).unwrap();
        let vc = gpu.zeros::<u16>(gpu.kv_words_v(rows * nkv * hd)).unwrap();
        let step = up(gpu, &[0i32]);
        gpu.kv_store(k.addr(), v.addr(), kc.addr(), vc.addr(), nkv * hd, rows, step.addr(), hd).unwrap();
        let bias = up(gpu, &values(ext * nr, 17));
        let out = guarded(gpu, nt * nh * hd);
        gpu.ink_attn_prefill(q.addr(), r.addr(), sink.addr(), gate.addr(), kc.addr(), vc.addr(), 0, 0,
            bias.addr(), out.addr() + (GUARD * 4) as u64, rows - nt, nt, nh, nkv, hd, nr, ext, rows, 0).unwrap();
        let name = format!("fallback_k{k_mode}_v{v_mode}");
        record(&mut file, &format!("{name}_prefill"), &read_guarded(gpu, &out, &name));
        let score = guarded(gpu, nh * rows.div_ceil(64) * (hd + 2));
        let decode = guarded(gpu, nh * hd);
        gpu.ink_attn(q.addr(), r.addr(), sink.addr(), gate.addr(), kc.addr(), vc.addr(), bias.addr(),
            score.addr() + (GUARD * 4) as u64, decode.addr() + (GUARD * 4) as u64,
            rows, rows - 1, nh, nkv, hd, nr, ext).unwrap();
        record(&mut file, &format!("{name}_split"), &read_guarded(gpu, &score, &name));
        record(&mut file, &format!("{name}_decode"), &read_guarded(gpu, &decode, &name));
        count += 1;
    }
    assert_eq!(count, 72, "all required planned cases must execute");
    eprintln!("executed {count} attention cases, with split, output and guard checks");
}
