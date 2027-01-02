//! Kernel tests, run on every backend that opens (`common::backends`).
mod common;
#[path = "common/llama_attn.rs"]
mod reference;
use common::{down, up};
use rusting_strata::backend::{Backend, GemvInput, WeightUse, ATT_GQA_MIN, ATT_SPLITS, BATCHED, GEMM_BM, GpuTensor, SAME_X};
use rusting_strata::{gguf::Gguf, quant::GgmlType, weights::{Tensor, Weights}};

fn xs(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect()
}

/// Integer kernels use 32-element blocks by default and signed 256-element q8_K scales in llama mode.
fn as_seen(ty: GgmlType, x: &[f32]) -> Vec<f32> {
    if ty.float_x() { return x.to_vec(); }
    if rusting_strata::cuda::llama_numerics() {
        return x.chunks(256).flat_map(|b| {
            let peak = b.iter().copied().fold(0f32, |p, v| if v.abs() > p.abs() { v } else { p });
            let id = if peak == 0.0 { 0.0 } else { -127.0 / peak };
            let d = if peak == 0.0 { 0.0 } else { 1.0 / id };
            b.iter().map(move |v| (v * id).round_ties_even() * d)
        }).collect();
    }
    x.chunks(32).flat_map(|b| {
        let mx = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let id = if mx > 0.0 { 127.0 / mx } else { 0.0 };
        b.iter().map(move |v| (v * id).round_ties_even() * (mx / 127.0))
    }).collect()
}

/// Activation vector as `gpu`'s default (`xq == 0`) GEMV path sees it for weight type `ty`.
fn as_seen_for(gpu: &dyn Backend, ty: GgmlType, x: &[f32]) -> Vec<f32> {
    if gpu.gemv_input(ty) == GemvInput::Q8_32 { as_seen(ty, x) } else { x.to_vec() }
}

/// Explicit backend capability gating for optional kernels not yet implemented on specific backends.
/// Backends that implement these ops (CUDA, Vulkan, HIP) must never silently skip on error.
fn backend_lacks_optional_op(bk: &str, op: &str) -> bool {
    match bk {
        "metal" => matches!(
            op,
            "hadamard"
                | "ink_kernels"
                | "ink_pos"
                | "situ_q"
                | "softcap"
                | "ink_route"
                | "ink_ffn_sum"
                | "ink_prefill"
        ),
        _ => false,
    }
}

fn nan_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() { f32::NAN } else { a.max(b) }
}

fn write_f32_dump(path: &std::path::Path, entries: &[(String, Vec<f32>)]) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for (k, v) in entries {
        bytes.extend_from_slice(&(k.len() as u64).to_le_bytes());
        bytes.extend_from_slice(k.as_bytes());
        bytes.extend_from_slice(&(v.len() as u64).to_le_bytes());
        for &x in v {
            bytes.extend_from_slice(&x.to_bits().to_le_bytes());
        }
    }
    std::fs::write(path, bytes).expect("write subprocess dump");
}

fn read_f32_dump(path: &std::path::Path) -> Vec<(String, Vec<f32>)> {
    let bytes = std::fs::read(path).expect("read subprocess dump");
    let mut p = 0usize;
    let take_u64 = |p: &mut usize| -> u64 {
        let v = u64::from_le_bytes(bytes[*p..*p + 8].try_into().unwrap());
        *p += 8;
        v
    };
    let n = take_u64(&mut p) as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let klen = take_u64(&mut p) as usize;
        let k = String::from_utf8(bytes[p..p + klen].to_vec()).unwrap();
        p += klen;
        let vlen = take_u64(&mut p) as usize;
        let mut v = Vec::with_capacity(vlen);
        for _ in 0..vlen {
            let bits = u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap());
            p += 4;
            v.push(f32::from_bits(bits));
        }
        out.push((k, v));
    }
    out
}

fn run_isolated_kernel_test(test_name: &str, envs: &[(&str, &str)]) {
    let exe = std::env::current_exe().expect("current_exe");
    let mut cmd = std::process::Command::new(exe);
    cmd.args(["--exact", test_name, "--nocapture", "--test-threads=1"]);
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("spawn isolated kernel test subprocess");
    assert!(
        out.status.success(),
        "isolated subprocess for {test_name} failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

#[test]
fn dequant_and_gemv_match_reference_for_every_type() {
    let Some(p) = common::model_path() else { return };
    let mut first = std::collections::HashMap::new();  // gemv outputs of the first backend, to count bit differences
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let g = Gguf::open(&p).unwrap();
        let w = Weights::new(&g).unwrap();
        let mut seen = std::collections::BTreeSet::new();
        for (name, info) in &g.tensors {
            let Ok(ty) = GgmlType::from_u32(info.ty) else { continue };
            if info.dims.len() < 2 || info.dims[0] % 256 != 0 || !seen.insert(ty.name()) { continue; }
            let t = w.get(name).unwrap();
            let dt = gpu.upload(&t).unwrap();
            let rows = 4.min(t.rows);
            let dq = gpu.zeros::<f32>(rows * t.cols).unwrap();
            gpu.dequant(&dt, rows, dq.addr()).unwrap();
            let got = down::<f32>(gpu, &dq);
            let mut want = vec![0f32; rows * t.cols];
            for (r, out) in want.chunks_exact_mut(t.cols).enumerate() { t.row(r, out); }
            let scale = want.iter().map(|v| v.abs()).fold(0f32, nan_max);
            let diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, nan_max);
            assert!(diff.is_finite() && diff <= 1e-5 * scale, "{} dequant ({name}): max diff {diff} vs scale {scale}", ty.name());

            let x = xs(t.cols);
            let dx = up(gpu, &x);
            let dy = gpu.zeros::<f32>(t.rows).unwrap();
            match gpu.gemv(&dt, dx.addr(), dy.addr()) {
                Err(e) if e.to_string().contains("not implemented") => { eprintln!("{:8} {name}: dequant max diff {diff:.2e}, {e}", ty.name()); continue }
                r => r.unwrap(),
            }
            let got = down::<f32>(gpu, &dy);
            let mut want = vec![0f32; t.rows];
            t.matvec(&as_seen_for(gpu, dt.ty, &x), &mut want);
            let e = rel_l2(&got, &want);
            let bits = first.get(name).map_or(String::new(), |f: &Vec<f32>| {
                format!(", {} of {} differ from the first backend", got.iter().zip(f).filter(|(a, b)| a.to_bits() != b.to_bits()).count(), f.len())
            });
            eprintln!("{:8} {name}: dequant max diff {diff:.2e}, gemv rel err {e:.2e}{bits}", ty.name());
            assert!(e <= 1e-4, "{} gemv ({name}): rel err {e}", ty.name());
            first.entry(name.clone()).or_insert(got);
        }
        assert!(seen.len() >= 10 || !common::is_default_model(&p), "types covered: {seen:?}");
    }
}

#[test]
fn rms_norm_q_matches_quant_xq() {
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let (n, rows) = (2048, 3);
        let (x, w) = (up(gpu, &xs(rows * n)), up(gpu, &xs(n + 7)[7..]));
        let (out, q1, q2) = (gpu.zeros::<f32>(rows * n).unwrap(), gpu.zeros::<u8>(rows * n * 9 / 8).unwrap(), gpu.zeros::<u8>(rows * n * 9 / 8).unwrap());
        gpu.rms_norm_q(x.addr(), n, w.addr(), out.addr(), n, n, rows, 1e-6, q1.addr(), 0).unwrap();
        gpu.quant_xq(out.addr(), n, n, rows, q2.addr()).unwrap();
        assert_eq!(down::<u8>(gpu, &q1), down::<u8>(gpu, &q2));
        // With res: the same bits as add, then rms_norm_q.
        let (x2, r, out2) = (up(gpu, &xs(rows * n)), up(gpu, &xs(rows * n + 3)[3..]), gpu.zeros::<f32>(rows * n).unwrap());
        gpu.add(x.addr(), r.addr(), rows * n).unwrap();
        gpu.rms_norm_q(x.addr(), n, w.addr(), out.addr(), n, n, rows, 1e-6, q1.addr(), 0).unwrap();
        gpu.rms_norm_q(x2.addr(), n, w.addr(), out2.addr(), n, n, rows, 1e-6, q2.addr(), r.addr()).unwrap();
        let bits = |b| down::<f32>(gpu, b).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&x), bits(&x2));
        assert_eq!(bits(&out), bits(&out2));
        assert_eq!(down::<u8>(gpu, &q1), down::<u8>(gpu, &q2));
    }
}

#[test]
fn moe_gemv_selects_experts() {
    let Some(p) = common::model_path() else { return };
    let mut first: Option<(&'static str, GemvInput, Vec<f32>)> = None;
    let mut first_by_mode: Vec<(GemvInput, &'static str, Vec<u32>)> = Vec::new();
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let g = Gguf::open(&p).unwrap();
        let w = Weights::new(&g).unwrap();
        let Some(info) = g.tensors.get("blk.0.ffn_gate_exps.weight") else { return };  // dense model
        let t = w.get("blk.0.ffn_gate_exps.weight").unwrap();
        let n_expert = info.dims[2] as usize;
        let dt = gpu.upload(&t).unwrap();
        let ids = [3i32, -1, n_expert as i32 - 1];  // the last expert: 255 on the default model, 127 on Qwen3-30B
        let x = xs(t.cols);
        let (di, dx) = (up(gpu, &ids), up(gpu, &x));
        let rows = t.rows / n_expert;
        let dy = gpu.zeros::<f32>(3 * rows).unwrap();
        gpu.moe_gemv(dt.ty, rows, dt.cols, dt.ptr, dt.bytes() / n_expert, di.addr(), 3, dx.addr(), 0, 1, dy.addr(), None, 0).unwrap();
        let got = down::<f32>(gpu, &dy);
        let mut want_all = vec![0f32; 3 * rows];
        for (k, &e) in ids.iter().enumerate() {
            let mut want = vec![0f32; rows];
            if e >= 0 { t.expert(e as usize, n_expert).matvec(&as_seen_for(gpu, dt.ty, &x), &mut want); }
            else { assert!(got[k * rows..(k + 1) * rows].iter().all(|&v| v == 0.0), "skipped slot written"); continue; }
            let err = rel_l2(&got[k * rows..(k + 1) * rows], &want);
            assert!(err <= 1e-4, "expert {e}: rel err {err}");
            want_all[k * rows..(k + 1) * rows].copy_from_slice(&want);
        }
        // Measurement only (M2-T7): the CPU figure and the differing bits from the first backend.
        let nd = first.as_ref().map_or(0, |(_, _, f)| got.iter().zip(f).filter(|(a, b)| a.to_bits() != b.to_bits()).count());
        eprintln!("op moe_gemv {bk} [3 experts {}x{} {}]: rel err vs CPU {:.2e}, {} of {} differ from the first backend",
                  rows, dt.cols, dt.ty.name(), rel_l2(&got, &want_all), nd, got.len());
        // The paired launch (gate and up in one) matches a separate launch of the up matrices bit for bit.
        let u = gpu.upload(&w.get("blk.0.ffn_up_exps.weight").unwrap()).unwrap();
        let (dg, du) = (gpu.zeros::<f32>(3 * rows).unwrap(), gpu.zeros::<f32>(3 * rows).unwrap());
        let pair = (u.ptr as i64 - dt.ptr as i64, du.addr() as i64 - dg.addr() as i64);
        gpu.moe_gemv(dt.ty, rows, dt.cols, dt.ptr, dt.bytes() / n_expert, di.addr(), 3, dx.addr(), 0, 1, dg.addr(), Some(pair), 0).unwrap();
        gpu.moe_gemv(u.ty, rows, u.cols, u.ptr, u.bytes() / n_expert, di.addr(), 3, dx.addr(), 0, 1, dy.addr(), None, 0).unwrap();
        assert_eq!(down::<f32>(gpu, &dg), got, "paired gate");
        assert_eq!(down::<f32>(gpu, &du), down::<f32>(gpu, &dy), "paired up");
        // x quantized once by quant_xq (one token for the 3 experts) gives the same result as per-block quantization.
        let xq = gpu.zeros::<u8>(t.cols * 9 / 8).unwrap();
        gpu.quant_xq(dx.addr(), 0, t.cols, 1, xq.addr()).unwrap();
        gpu.moe_gemv(dt.ty, rows, dt.cols, dt.ptr, dt.bytes() / n_expert, di.addr(), 3, 0, 0, 3, dg.addr(), Some(pair), xq.addr()).unwrap();
        let mode = gpu.gemv_input(dt.ty);
        if mode == GemvInput::Q8_32 || dt.ty.float_x() {
            assert_eq!(down::<f32>(gpu, &dg), got, "quant_xq gate");
            assert_eq!(down::<f32>(gpu, &du), down::<f32>(gpu, &dy), "quant_xq up");
        } else {
            let (got_gq, got_uq) = (down::<f32>(gpu, &dg), down::<f32>(gpu, &du));
            let u_t = w.get("blk.0.ffn_up_exps.weight").unwrap();
            let xq_ref = as_seen(dt.ty, &x);
            for (k, &e) in ids.iter().enumerate() {
                if e < 0 { continue; }
                let (mut wg, mut wu) = (vec![0f32; rows], vec![0f32; rows]);
                t.expert(e as usize, n_expert).matvec(&xq_ref, &mut wg);
                u_t.expert(e as usize, n_expert).matvec(&xq_ref, &mut wu);
                assert!(rel_l2(&got_gq[k * rows..(k + 1) * rows], &wg) <= 1e-4, "quant_xq gate expert {e}");
                assert!(rel_l2(&got_uq[k * rows..(k + 1) * rows], &wu) <= 1e-4, "quant_xq up expert {e}");
            }
        }
        let bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
        if let Some((_, bk0, f_bits)) = first_by_mode.iter().find(|(m, _, _)| *m == mode) {
            assert!(*f_bits == bits, "{bk} differs bit-for-bit from {bk0} (both {mode:?})");
        } else {
            first_by_mode.push((mode, bk, bits));
        }
        match &first {
            None => first = Some((bk, mode, got)),
            Some((bk0, mode0, f)) if *mode0 != mode => {
                let e = rel_l2(&got, f);
                assert!(e.is_finite() && e <= 1e-2, "{bk} ({mode:?}) vs {bk0} ({mode0:?}): rel err {e}");
            }
            Some(_) => {}
        }
    }
}

/// Achieved GEMV bandwidth per type (one dense matrix per type, plus 8-expert MoE GEMVs). Run with --ignored.
/// gemvn over 1 to 6 inputs (more than 4 run 4 at a time) equals gemv per input, bit for bit, for every type.
/// gemvq reads only xq for an integer type, so it gets a zero x there.
#[test]
fn gemvn_matches_gemv() {
    let Some(p) = common::model_path() else { return };
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let g = Gguf::open(&p).unwrap();
        let w = Weights::new(&g).unwrap();
        let mut seen = std::collections::BTreeSet::new();
        for (name, info) in &g.tensors {
            let Ok(ty) = GgmlType::from_u32(info.ty) else { continue };
            if info.dims.len() != 2 || info.dims[0] % 256 != 0 || !seen.insert(ty.name()) { continue; }
            let t = w.get(name).unwrap();
            let dt = gpu.upload(&t).unwrap();
            let x: Vec<f32> = (0..6).flat_map(|i| xs(t.cols + i).into_iter().skip(i)).collect();
            let dx = up(gpu, &x);
            let zx = up(gpu, &vec![0f32; x.len()]);
            let xin = if dt.ty.float_x() { dx.addr() } else { zx.addr() };
            let mut want = vec![];
            for i in 0..6u64 {
                let dy = gpu.zeros::<f32>(t.rows).unwrap();
                gpu.gemv(&dt, dx.addr() + 4 * i * t.cols as u64, dy.addr()).unwrap();
                want.extend(down::<f32>(gpu, &dy));
            }
            let want_xq = if gpu.gemv_input(dt.ty) == GemvInput::Q8_32 || dt.ty.float_x() {
                want.clone()
            } else {
                let mut wq = vec![];
                for i in 0..6u64 {
                    let xq1 = gpu.zeros::<u8>(t.cols * 9 / 8).unwrap();
                    gpu.quant_xq(dx.addr() + 4 * i * t.cols as u64, t.cols, t.cols, 1, xq1.addr()).unwrap();
                    let dy = gpu.zeros::<f32>(t.rows).unwrap();
                    gpu.gemvq(&dt, xin, t.cols, xq1.addr(), dy.addr(), t.rows, 1).unwrap();
                    let g1 = down::<f32>(gpu, &dy);
                    let mut ref1 = vec![0f32; t.rows];
                    t.matvec(&as_seen(dt.ty, &x[i as usize * t.cols..][..t.cols]), &mut ref1);
                    assert!(rel_l2(&g1, &ref1) <= 1e-4, "{} {name} quant_xq token {i}", dt.ty.name());
                    wq.extend(g1);
                }
                wq
            };
            for nt in 1..=6 {
                let dy = gpu.zeros::<f32>(nt * t.rows).unwrap();
                gpu.gemvn(&dt, dx.addr(), t.cols, dy.addr(), t.rows, nt).unwrap();
                let got_n = down::<f32>(gpu, &dy);
                if nt == 1 || gpu.gemv_input(dt.ty) == GemvInput::Q8_32 || dt.ty.float_x() {
                    assert_eq!(got_n, want[..nt * t.rows], "{} {name} nt {nt}", dt.ty.name());
                } else {
                    let e = rel_l2(&got_n, &want[..nt * t.rows]);
                    assert!(e <= 1e-6, "{} {name} nt {nt} rel err {e}", dt.ty.name());
                }
                let xq = gpu.zeros::<u8>(nt * t.cols * 9 / 8).unwrap();
                gpu.quant_xq(dx.addr(), t.cols, t.cols, nt, xq.addr()).unwrap();
                let dy = gpu.zeros::<f32>(nt * t.rows).unwrap();
                gpu.gemvq(&dt, xin, t.cols, xq.addr(), dy.addr(), t.rows, nt).unwrap();
                assert_eq!(down::<f32>(gpu, &dy), want_xq[..nt * t.rows], "{} {name} quant_xq nt {nt}", dt.ty.name());
                let dz = gpu.zeros::<f32>(nt * t.rows).unwrap();
                gpu.gemvq2(&dt, &dt, xin, t.cols, xq.addr(), dy.addr(), dz.addr(), nt).unwrap();
                assert_eq!(down::<f32>(gpu, &dy), want_xq[..nt * t.rows], "{} {name} gemvq2 a nt {nt}", dt.ty.name());
                assert_eq!(down::<f32>(gpu, &dz), want_xq[..nt * t.rows], "{} {name} gemvq2 b nt {nt}", dt.ty.name());
                // A shorter first matrix (its first r2 rows): the pair still covers both.
                let r2 = t.rows.div_ceil(2);
                let dh = gpu.upload(&Tensor { rows: r2, data: &t.data[..t.data.len() / t.rows * r2], ..t }).unwrap();
                let (dy, dz) = (gpu.zeros::<f32>(nt * r2).unwrap(), gpu.zeros::<f32>(nt * t.rows).unwrap());
                gpu.gemvq2(&dh, &dt, xin, t.cols, xq.addr(), dy.addr(), dz.addr(), nt).unwrap();
                let short: Vec<f32> = want_xq.chunks(t.rows).take(nt).flat_map(|r| r[..r2].to_vec()).collect();
                assert_eq!(down::<f32>(gpu, &dy), short, "{} {name} gemvq2 short nt {nt}", dt.ty.name());
                assert_eq!(down::<f32>(gpu, &dz), want_xq[..nt * t.rows], "{} {name} gemvq2 long nt {nt}", dt.ty.name());
            }
            // As a paired moe_gemv of one slot (expert 0 at stride 0): float types apply the pair offsets too.
            let (zid, dy) = (gpu.zeros::<i32>(1).unwrap(), gpu.zeros::<f32>(2 * t.rows).unwrap());
            let xq = gpu.zeros::<u8>(t.cols * 9 / 8).unwrap();
            gpu.quant_xq(dx.addr(), t.cols, t.cols, 1, xq.addr()).unwrap();
            gpu.moe_gemv(dt.ty, dt.rows, dt.cols, dt.ptr, 0, zid.addr(), 1, dx.addr(), dt.cols, 1, dy.addr(), Some((0, 4 * dt.rows as i64)), xq.addr()).unwrap();
            let got = down::<f32>(gpu, &dy);
            assert!(got[..t.rows] == want_xq[..t.rows] && got[t.rows..] == want_xq[..t.rows], "{} {name} paired moe_gemv", dt.ty.name());
            if gpu.supports_gemv_rows() && !matches!(dt.ty, rusting_strata::quant::GgmlType::F32 | rusting_strata::quant::GgmlType::BF16) && t.rows >= 6 {
                let subset: Vec<i32> = (0..t.rows as i32).step_by(3).collect();
                let (dsub, dys) = (up(gpu, &subset), gpu.zeros::<f32>(subset.len()).unwrap());
                gpu.gemv_rows(&dt, dx.addr(), dsub.addr(), subset.len(), dys.addr()).unwrap();
                let sub_want: Vec<f32> = subset.iter().map(|&r| want[r as usize]).collect();
                assert_eq!(down::<f32>(gpu, &dys), sub_want, "{} {name} gemv_rows", dt.ty.name());
                // Several inputs (more than 4 run 4 at a time), x quantized in the kernel or pre-quantized by quant_xq.
                for nt in 1..=6usize {
                    let n = subset.len();
                    let nt_want: Vec<f32> = (0..nt).flat_map(|i| subset.iter().map(move |&r| (i, r))).map(|(i, r)| want[i * t.rows + r as usize]).collect();
                    let nt_want_xq: Vec<f32> = (0..nt).flat_map(|i| subset.iter().map(move |&r| (i, r))).map(|(i, r)| want_xq[i * t.rows + r as usize]).collect();
                    let dy = gpu.zeros::<f32>(nt * n).unwrap();
                    gpu.gemv_rows_n(&dt, dx.addr(), t.cols, 0, dsub.addr(), n, dy.addr(), nt).unwrap();
                    let got_rn = down::<f32>(gpu, &dy);
                    if nt == 1 || gpu.gemv_input(dt.ty) == GemvInput::Q8_32 || dt.ty.float_x() {
                        assert_eq!(got_rn, nt_want, "{} {name} gemv_rows_n nt {nt}", dt.ty.name());
                    } else {
                        let e = rel_l2(&got_rn, &nt_want);
                        assert!(e <= 1e-6, "{} {name} gemv_rows_n nt {nt} rel err {e}", dt.ty.name());
                    }
                    let xq = gpu.zeros::<u8>(nt * t.cols * 9 / 8).unwrap();
                    gpu.quant_xq(dx.addr(), t.cols, t.cols, nt, xq.addr()).unwrap();
                    let dy = gpu.zeros::<f32>(nt * n).unwrap();
                    gpu.gemv_rows_n(&dt, dx.addr(), t.cols, xq.addr(), dsub.addr(), n, dy.addr(), nt).unwrap();
                    assert_eq!(down::<f32>(gpu, &dy), nt_want_xq, "{} {name} gemv_rows_n quant_xq nt {nt}", ty.name());
                }
            }
        }
        assert!(seen.len() >= 5 || !common::is_default_model(&p), "types covered: {seen:?}");
    }
}

/// Peak HBM2 read bandwidth of the V100-SXM2-32GB: 2 x 877 MHz x 4096 bit / 8 = 898.0 GB/s. M2-T5 targets 85 % of
/// it (763 GB/s) on the shapes large enough to stream (issue #30).
const HBM_PEAK_GBS: f64 = 898.0;

/// One row of the per-token decode byte budget of the reference model (issue #30, GGUF tensor table; 100 % expert
/// hit rate, no cross-token L2 reuse, `token_embd.weight` excluded because only one row (~1.2 KB) is read).
struct Budget {
    category: &'static str,
    mb: f64,
    /// Routed experts: the only row the MoE GEMV family streams (19 % of the bytes; the rest is dense GEMV).
    routed: bool,
}

const DECODE_BUDGET: [Budget; 6] = [
    Budget { category: "attention / SSM 2-D", mb: 713.3, routed: false },
    Budget { category: "routed experts, top-8", mb: 329.0, routed: true },
    Budget { category: "output.weight (lm head)", mb: 286.1, routed: false },
    Budget { category: "SSM / delta 2-D", mb: 226.1, routed: false },
    Budget { category: "shared expert (*_shexp)", mb: 92.9, routed: false },
    Budget { category: "router (gate_inp)", mb: 83.9, routed: false },
];

/// GB read per decode token over the budget (MB as 1e6 bytes): `routed` selects the expert row, otherwise dense.
fn budget_gb(routed: bool) -> f64 {
    DECODE_BUDGET.iter().filter(|b| b.routed == routed).map(|b| b.mb).sum::<f64>() / 1000.0
}

/// What a `(rows, cols)` shape of `name` contributes to decode, so the harness's numbers can be read against the
/// byte budget: the lm head and the routed experts drive most of the stream, `token_embd` is not streamed at all.
fn decode_shape(name: &str, rows: usize, cols: usize, moe: bool) -> &'static str {
    if name.starts_with("token_embd") { "embedding (1 row)" }
    else if name.starts_with("output.") || (rows >= 65536 && cols == 2048) { "lm head" }
    else if moe { if cols <= 512 { "moe down" } else { "moe gate/up" } }
    else { "dense attn/ssm" }
}

/// Device-free: the analytic byte budget and roofline of issue #30, so the denominator the GPU harness prints
/// cannot drift from the table the adoption decision uses.
#[test]
fn gemv_byte_budget_matches_issue() {
    let (dense, moe) = (budget_gb(false), budget_gb(true));
    assert!((dense - 1.4023).abs() < 1e-3, "dense {dense}");
    assert!((moe - 0.3290).abs() < 1e-3, "routed {moe}");
    let total = dense + moe;
    assert!((total - 1.7313).abs() < 1e-3, "total {total}");
    assert!((100.0 * dense / total - 81.0).abs() < 0.1);
    assert!((100.0 * moe / total - 19.0).abs() < 0.1);
    // 898.0 GB/s over 1.7313 GB/token, and the 85 % per-kernel target.
    assert!((HBM_PEAK_GBS / total - 518.7).abs() < 0.5, "roofline {} tok/s", HBM_PEAK_GBS / total);
    assert!((0.85 * HBM_PEAK_GBS / total - 440.9).abs() < 0.5);
    // The 119.1 tok/s baseline of docs/results/archive/V100-results.md implies 206.2 GB/s = 23.0 % of the roofline.
    let eff = total * 119.1;
    assert!((eff - 206.2).abs() < 0.5, "effective {eff} GB/s");
    assert!((100.0 * eff / HBM_PEAK_GBS - 23.0).abs() < 0.1);
}

#[test]
#[ignore]
fn gemv_bandwidth() {
    let Some(p) = common::model_path() else { return };
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let (dense, moe) = (budget_gb(false), budget_gb(true));
        let total = dense + moe;
        eprintln!("  decode budget/token (issue #30):");
        for b in &DECODE_BUDGET {
            eprintln!("    {:<28} {:7.1} MB  {:5.1} %  {}", b.category, b.mb, 100.0 * b.mb / 1000.0 / total,
                if b.routed { "MoE" } else { "dense" });
        }
        eprintln!("    {:<28} {:7.1} MB  100.0 %  (dense {:.3} GB = {:.1} %, routed experts {:.3} GB = {:.1} %)",
            "total", 1000.0 * total, dense, 100.0 * dense / total, moe, 100.0 * moe / total);
        eprintln!("  roofline {HBM_PEAK_GBS:.1} GB/s: {:.1} tok/s at 100 %, {:.1} tok/s at 85 % (763 GB/s); 119.1 tok/s = {:.1} GB/s = {:.1} %",
            HBM_PEAK_GBS / total, 0.85 * HBM_PEAK_GBS / total, total * 119.1, 100.0 * total * 119.1 / HBM_PEAK_GBS);
        let g = Gguf::open(&p).unwrap();
        let w = Weights::new(&g).unwrap();
        let time = |f: &dyn Fn()| {
            // Warm up long enough for the clocks to ramp.
            let t0 = std::time::Instant::now();
            while t0.elapsed().as_millis() < 300 { f(); gpu.sync().unwrap(); }
            let t0 = std::time::Instant::now();
            for _ in 0..200 { f(); }
            gpu.sync().unwrap();
            t0.elapsed().as_secs_f64() / 200.0
        };
        eprintln!("  {:<8} {:<5} {:<16} {:<32} {:>6} x {:>5}  {:>8}  {:>8}  {:>7}  {:>9}  {:>8}", "type", "kind", "decode shape", "tensor", "rows", "cols", "time", "GB/s", "% roof", "at 100%", "bytes");
        let mut seen = std::collections::BTreeSet::new();
        for (name, info) in &g.tensors {
            let Ok(ty) = GgmlType::from_u32(info.ty) else { continue };
            let moe = info.dims.len() == 3;
            if info.dims.len() < 2 || info.dims[0] % 256 != 0 || !seen.insert((ty.name(), info.dims.clone())) { continue; }
            let t = w.get(name).unwrap();
            let dt = gpu.upload(&t).unwrap();
            let x = up(gpu, &xs(t.cols));
            let y = gpu.zeros::<f32>(t.rows).unwrap();
            let run = || if moe {
                let n = info.dims[2] as usize;
                let ids = up(gpu, &[3i32, 17, 40, 77, 101, 150, 200, 255]);
                let rows = t.rows / n;
                (time(&|| gpu.moe_gemv(dt.ty, rows, dt.cols, dt.ptr, dt.bytes() / n, ids.addr(), 8, x.addr(), 0, 1, y.addr(), None, 0).unwrap()),
                 8 * dt.bytes() / info.dims[2] as usize)
            } else {
                (time(&|| gpu.gemv(&dt, x.addr(), y.addr()).unwrap()), dt.bytes())
            };
            if !moe {
                let (x4, y4) = (up(gpu, &xs(4 * t.cols)), gpu.zeros::<f32>(4 * t.rows).unwrap());
                let tn: Vec<String> = (2..=4).map(|nt| format!("{:.1}", 1e6 * time(&|| gpu.gemvn(&dt, x4.addr(), t.cols, y4.addr(), t.rows, nt).unwrap()))).collect();
                eprintln!("  gemvn 2/3/4 inputs: {} us", tn.join(" / "));
            }
            let (s, bytes) = run();
            let gbs = bytes as f64 / s / 1e9;
            let rows = if moe { t.rows / info.dims[2] as usize } else { t.rows };
            eprintln!("  {:<8} {:<5} {:<16} {:<32} {:>6} x {:>5}  {:>7.2} us  {:>7.1}  {:>6.1} %  {:>7.2} us  {:>6.2} MB",
                ty.name(), if moe { "moe8" } else { "" }, decode_shape(name, rows, t.cols, moe), name, rows, t.cols,
                s * 1e6, gbs, 100.0 * gbs / HBM_PEAK_GBS, bytes as f64 / HBM_PEAK_GBS / 1e9 * 1e6, bytes as f64 / 1e6);
        }
    }
}

fn f16r(v: f32) -> f32 { half::f16::from_f32(v).to_f32() }

/// The f16 value the Vulkan f16 GEMM path (`packFloat2x16(f16vec2(..))`, SPIR-V `OpFConvert`) sees on this driver:
/// the conversion truncates toward zero instead of rounding to nearest even. A reference built with it compares the
/// kernel, not the driver's conversion; a 1-ulp input difference would otherwise read as a kernel error.
fn f16tz(v: f32) -> f32 {
    let h = half::f16::from_f32(v);
    let b = h.to_bits();
    let mag = b & 0x7fff;
    if h.to_f32().abs() > v.abs() && mag > 1 { half::f16::from_bits((b & 0x8000) | (mag - 1)).to_f32() } else { h.to_f32() }
}

/// The f16 conversion the backend's f16 GEMM uses: CUDA `__float2half` rounds to nearest even; the Vulkan shader's
/// `OpFConvert` truncates toward zero on the NVIDIA Volta driver (set `STRATA_VK_F16_TRUNC=1` there); the RTX 3060
/// and Radeon VII round to nearest even, like CUDA.
fn f16_in(bk: &str, v: f32) -> f32 {
    if bk == "vulkan" && std::env::var_os("STRATA_VK_F16_TRUNC").is_some() { f16tz(v) } else { f16r(v) }
}

/// Tensor-core GEMM over a tile list matches per-row dot products, for every type, with a gathered X and partial
/// tiles. Types on the int8 path (`Backend::mmq`, i.e. `Gpu::mmq` gated on the device) see X as int8 per 32 (as the
/// GEMV path does), the others fp16 inputs.
#[test]
fn gemm_matches_reference_for_every_type() {
    let Some(p) = common::model_path() else { return };
    // Results of the first backend per (tensor, GEMM path), the others of that path match it; and the last result of
    // each backend for the per-tensor cross-path figure that this test only records.
    let mut first = std::collections::HashMap::new();
    let mut last: std::collections::HashMap<String, (&'static str, Vec<f32>, bool)> = std::collections::HashMap::new();
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let g = Gguf::open(&p).unwrap();
        let w = Weights::new(&g).unwrap();
        let mut seen = std::collections::BTreeSet::new();
        for (name, info) in &g.tensors {
            let Ok(ty) = GgmlType::from_u32(info.ty) else { continue };
            if info.dims.len() < 2 || info.dims[0] % 256 != 0 || !seen.insert(ty.name()) { continue; }
            let t = w.get(name).unwrap();
            let dt = gpu.upload(&t).unwrap();
            let (rows, n_x, m) = (t.rows.min(100), 50, 170);
            let x = xs(n_x * t.cols);
            let xrow: Vec<i32> = (0..m).map(|i| ((i * 7) % n_x) as i32).collect();
            // Tiles: positions 0..128, 128..144 and 144..170 (all with the same matrix).
            let tiles: Vec<u64> = [(0u64, 128u64), (128, 16), (144, 26)].iter().flat_map(|&(m0, c)| [dt.ptr, m0 | c << 32]).collect();
            let (dtl, dx, dr) = (up(gpu, &tiles), up(gpu, &x), up(gpu, &xrow));
            let dy = gpu.zeros::<f32>(m * rows).unwrap();
            gpu.gemm(dt.ty, rows, dt.cols, dtl.addr(), 3, dx.addr(), t.cols, n_x, dr.addr(), dy.addr(), rows, 0).unwrap();
            let got = down::<f32>(gpu, &dy);
            let mut wr = vec![0f32; t.cols];
            let mut want = vec![0f32; m * rows];
            // The path this backend's launcher takes: int8 needs the type policy *and* the arch (sm_70 CUDA has no
            // int8 tensor cores) *and* 16-byte aligned q8 rows (src/cuda/mod.rs:342).
            let int8 = gpu.mmq(dt.ty) && t.cols % 128 == 0;
            // CUDA's `__float2half` rounds f16 operands, this Vulkan driver's `OpFConvert` truncates (f16tz/f16_in).
            // Where the two disagree on this tensor's operands the two f16 GEMMs multiply different numbers.
            let same_f16 = int8 || {
                let mut all = x.iter().all(|&v| f16tz(v) == f16r(v));
                for r in 0..rows {
                    t.row(r, &mut wr);
                    all &= wr.iter().all(|&v| f16tz(v) == f16r(v));
                }
                all
            };
            for r in 0..rows {
                t.row(r, &mut wr);
                for (i, &xr) in xrow.iter().enumerate() {
                    let xv = &x[xr as usize * t.cols..][..t.cols];
                    want[i * rows + r] = if int8 {
                        wr.iter().zip(as_seen(t.ty, xv)).map(|(a, b)| a * b).sum()
                    } else {
                        wr.iter().zip(xv).map(|(a, b)| f16_in(bk, *a) * f16_in(bk, *b)).sum()
                    };
                }
            }
            let e = rel_l2(&got, &want);
            eprintln!("{:8} {name}: gemm rel err {e:.2e}", ty.name());
            assert!(e <= 1e-4, "{} gemm ({name}): rel err {e}", ty.name());
            // Vulkan without cooperative matrices sums the f16 products in another order than mma.sync.
            if bk == "vulkan" && !int8 && std::env::var_os("STRATA_VK_NO_COOP").is_some() { continue; }
            // Cross-backend: bit for bit between backends on the same GEMM math and f16 operands, except by tolerance
            // where an sm_70 CUDA backend is involved (its `mma16816` sums the same f16 products in another order).
            // Backends whose math differs (sm_70 CUDA f16 vs Vulkan int8 for an int8 type, a truncating f16
            // conversion, and Vulkan order without cooperative matrices) are recorded, not asserted: the per-backend
            // reference above at 1e-4 is what catches a wrong kernel, and the measured figure goes in the PR.
            let key = (name.clone(), int8);
            match first.entry(key) {
                std::collections::hash_map::Entry::Vacant(v) => { v.insert((bk, gpu.volta(), got.clone())); }
                std::collections::hash_map::Entry::Occupied(o) => {
                    let &(bk0, volta, ref f) = o.get();
                    let bits = got.iter().zip(f.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    if !same_f16 {
                        eprintln!("{:8} {name}: {bk} vs {bk0} (different f16 input conversion, recorded): rel err {:.2e}",
                            ty.name(), rel_l2(&got, f));
                    } else if volta || gpu.volta() {
                        let e = rel_l2(&got, f);
                        eprintln!("{:8} {name}: gemm on {bk} vs {bk0} (same math): rel err {e:.2e}", ty.name());
                        assert!(e <= 1e-4, "{} gemm ({name}) on {bk}: rel err {e} vs {bk0}", ty.name());
                    } else {
                        assert_eq!(bits, 0, "{} gemm ({name}) on {bk}: {bits} values differ from {bk0}", ty.name());
                    }
                }
            }
            // Only a real int8-vs-f16 pair is a "different GEMM math" row: for the types both backends run
            // as f16 (F32, IQ2_XS, ...) the cross-backend line above already carries the figure, and printing
            // this one too duplicated it under a wrong label.
            if let Some((bk0, f0, int8_0)) = last.insert(name.clone(), (bk, got.clone(), int8)) {
                if bk0 != bk && int8 != int8_0 {
                    eprintln!("{:8} {name}: {bk} vs {bk0} (different GEMM math, recorded): rel err {:.2e}",
                        ty.name(), rel_l2(&got, &f0));
                }
            }
        }
    }
}

/// The small-batch GEMM (a `BATCHED` `gemm_dense` of at most 64 rows of x, the decode of a batch) against per-row dot products of the
/// first 300 rows, and against the tile-list GEMM, for every type, with partial warps and position groups.
#[test]
fn small_batch_gemm_matches_tile_gemm() {
    let Some(p) = common::model_path() else { return };
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        let g = Gguf::open(&p).unwrap();
        let w = Weights::new(&g).unwrap();
        let mut seen = std::collections::BTreeSet::new();
        for (name, info) in &g.tensors {
            let Ok(ty) = GgmlType::from_u32(info.ty) else { continue };
            if info.dims.len() < 2 || info.dims[0] % 256 != 0 || !seen.insert(ty.name()) { continue; }
            let t = w.get(name).unwrap();
            // 300 rows: two blocks of 128 and a part of a third, whose last warp has 12 rows.
            let t = Tensor { rows: t.rows.min(300), data: &t.data[..t.data.len() / t.rows * t.rows.min(300)], ..t };
            let dt = gpu.upload(&t).unwrap();
            let int8 = gpu.mmq(dt.ty) && t.cols % 128 == 0;
            for n in [1usize, 7, 16, 40, 64] {
                let x = xs(n * t.cols);
                let xrow: Vec<i32> = (0..n as i32).collect();
                let (dx, dr, dtl) = (up(gpu, &x), up(gpu, &xrow), up(gpu, &[dt.ptr, (n as u64) << 32]));
                let (dy, dz) = (gpu.zeros::<f32>(n * t.rows).unwrap(), gpu.zeros::<f32>(n * t.rows).unwrap());
                gpu.gemm_dense(&dt, n, dx.addr(), t.cols, dy.addr(), t.rows, BATCHED).unwrap();
                gpu.gemm(dt.ty, dt.rows, dt.cols, dtl.addr(), 1, dx.addr(), t.cols, n, dr.addr(), dz.addr(), t.rows, 0).unwrap();
                let (got, tile) = (down::<f32>(gpu, &dy), down::<f32>(gpu, &dz));
                if int8 {
                    let mut wr = vec![0f32; t.cols];
                    let mut want = vec![0f32; n * t.rows];
                    for r in 0..t.rows {
                        t.row(r, &mut wr);
                        for i in 0..n { want[i * t.rows + r] = wr.iter().zip(as_seen(t.ty, &x[i * t.cols..][..t.cols])).map(|(a, b)| a * b).sum(); }
                    }
                    let e = rel_l2(&got, &want);
                    assert!(e <= 1e-4, "{bk} {} ({name}), {n} rows of x: rel err {e}", ty.name());
                }
                // The same products as the tile GEMM, summed as two halves of the columns.
                let e = rel_l2(&got, &tile);
                assert!(e <= 1e-5, "{bk} {} ({name}), {n} rows of x: rel err {e} against the tile GEMM", ty.name());
                // Either block of a pair of the column split may end last: the bits do not depend on which.
                for _ in 0..4 {
                    gpu.gemm_dense(&dt, n, dx.addr(), t.cols, dy.addr(), t.rows, BATCHED).unwrap();
                    let again = down::<f32>(gpu, &dy);
                    assert!(again.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "{bk} {} ({name}), {n} rows of x: two runs differ", ty.name());
                }
            }
            eprintln!("{bk} {:8} {name}: ok", ty.name());
        }
    }
}

/// A `SAME_X` GEMM inside `batch` whose x was not quantized by the previous GEMM (that one's type is off the int8
/// path, e.g. IQ2_XS) falls back to the f16 kernel instead of failing. Mixed-quant models hit this in prefill.
#[test]
fn same_x_inside_batch_falls_back_when_x_is_not_quantized() {
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let w = Weights::new(&g).unwrap();
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        // A tensor off the int8 path (IQ2_XS or a float type) and an int8 one with the same row length.
        let (mut slow, mut fast) = (std::collections::HashMap::new(), std::collections::HashMap::new());
        for (name, info) in &g.tensors {
            if info.dims.len() != 2 { continue }
            let cols = info.dims[0] as usize;
            if !cols.is_multiple_of(128) { continue }
            let Ok(ty) = GgmlType::from_u32(info.ty) else { continue };
            if gpu.mmq(ty) { fast.entry(cols).or_insert((name, ty)); } else { slow.entry(cols).or_insert((name, ty)); }
        }
        let Some((&cols, &(slow_name, _))) = slow.iter().find(|(c, _)| fast.contains_key(c)) else {
            eprintln!("{bk}: SKIP, no mixed-type pair with equal columns");
            continue;
        };
        let (fast_name, _) = fast[&cols];
        let (ts, tf) = (w.get(slow_name).unwrap(), w.get(fast_name).unwrap());
        let (ds, df) = (gpu.upload(&ts).unwrap(), gpu.upload(&tf).unwrap());
        let n_x = 8;
        let x = xs(n_x * cols);
        let dx = up(gpu, &x);
        let (dy1, dy2) = (gpu.zeros::<f32>(n_x * ts.rows).unwrap(), gpu.zeros::<f32>(n_x * tf.rows).unwrap());
        // The first GEMM takes the f16 path and leaves no int8 copy of x.
        gpu.gemm_dense(&ds, n_x, dx.addr(), cols, dy1.addr(), ts.rows, 0).unwrap();
        // Inside a batch this GEMM cannot quantize x: it must use its f16 kernel rather than fail.
        gpu.batch(&mut || gpu.gemm_dense(&df, n_x, dx.addr(), cols, dy2.addr(), tf.rows, SAME_X)).unwrap();
        assert!(down::<f32>(gpu, &dy2).iter().all(|v| v.is_finite()), "{bk}: {fast_name} after SAME_X fallback");
    }
}

/// Prefill GEMM throughput on 4096 positions for a few layer matrices. Run with --ignored.
#[test]
#[ignore]
fn gemm_throughput() {
    let Some(p) = common::model_path() else { return };
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let g = Gguf::open(&p).unwrap();
        let w = Weights::new(&g).unwrap();
        let m = 4096usize;
        for name in ["blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight", "blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight", "blk.0.attn_q.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.0.attn_v.weight"] {
            if !g.tensors.contains_key(name) { continue; }
            let t = w.get(name).unwrap();
            let rows = if g.tensors[name].dims.len() == 3 { t.rows / g.tensors[name].dims[2] as usize } else { t.rows };
            let dt = gpu.upload(&t).unwrap();
            let bm = GEMM_BM;
            let tiles: Vec<u64> = (0..m / bm).flat_map(|i| [dt.ptr, (bm * i) as u64 | (bm as u64) << 32]).collect();
            let (dtl, dx) = (up(gpu, &tiles), up(gpu, &xs(m * t.cols)));
            let dy = gpu.zeros::<f32>(m * rows).unwrap();
            let run = || gpu.gemm(dt.ty, rows, dt.cols, dtl.addr(), m / bm, dx.addr(), t.cols, m, 0, dy.addr(), rows, 0).unwrap();
            for _ in 0..3 { run(); }
            gpu.sync().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..10 { run(); }
            gpu.sync().unwrap();
            let s = t0.elapsed().as_secs_f64() / 10.0;
            eprintln!("{:8} {name:28} {rows:6}x{:5} x {m}: {:8.2} ms  {:6.2} TFLOP/s", t.ty.name(), t.cols, s * 1e3, 2.0 * (m * rows * t.cols) as f64 / s / 1e12);
        }
    }
}

/// Expert GEMM throughput as in prefill: every expert of layer 0 with `c` positions in one tile each. Run with --ignored.
#[test]
#[ignore]
fn gemm_expert_throughput() {
    let Some(p) = common::model_path() else { return };
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let g = Gguf::open(&p).unwrap();
        // Straight from the file: Weights::new refuses own-forward architectures such as gigachat4.
        let get = |n: &str| { let t = &g.tensors[n]; Tensor { ty: GgmlType::from_u32(t.ty).unwrap(), cols: t.dims[0] as usize, rows: t.dims[1..].iter().product::<u64>() as usize, data: g.bytes(t), scale: 1.0 } };
        // STRATA_BENCH_LAYER picks a MoE layer (GigaChat 4's layer 0 is dense).
        let l = std::env::var("STRATA_BENCH_LAYER").unwrap_or_else(|_| "0".into());
        for name in ["ffn_gate_exps", "ffn_down_exps"].map(|n| format!("blk.{l}.{n}.weight")) {
            let name = name.as_str();
            if !g.tensors.contains_key(name) { continue; }
            let t = get(name);
            let ne = g.tensors[name].dims[2] as usize;
            let dt = gpu.upload(&t).unwrap();
            let (rows, eb) = (dt.rows / ne, dt.bytes() / ne);
            for c in [8usize, 21, 32, 64] {
                let m = ne * c;
                let tiles: Vec<u64> = (0..ne).flat_map(|e| [dt.ptr + (e * eb) as u64, (c * e) as u64 | (c as u64) << 32]).collect();
                // Gate/up read the rows of a 512-token chunk through `xrow`, as `swiglu_chunk` does; down its own rows.
                let gate = name.contains("gate");
                let n_x = if gate { 512 } else { m };
                let xrow: Vec<i32> = (0..m).map(|i| (i * 7919 % n_x) as i32).collect();
                let (dtl, dx, dr) = (up(gpu, &tiles), up(gpu, &xs(n_x * t.cols)), up(gpu, &xrow));
                let dy = gpu.zeros::<f32>(m * rows).unwrap();
                let run = || gpu.gemm(dt.ty, rows, dt.cols, dtl.addr(), ne, dx.addr(), t.cols, n_x, if gate { dr.addr() } else { 0 }, dy.addr(), rows, SAME_X * gate as i32).unwrap();
                for _ in 0..30 { run(); }
                gpu.sync().unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..20 { run(); }
                gpu.sync().unwrap();
                let s = t0.elapsed().as_secs_f64() / 20.0;
                eprintln!("{:8} {name:28} {ne:3} x {rows:5}x{:5}, {c:2} per expert: {:8.3} ms {:6.1} GB/s {:5.2} TFLOP/s", t.ty.name(), t.cols, s * 1e3,
                    t.data.len() as f64 / s / 1e9, 2.0 * (m * rows * t.cols) as f64 / s / 1e12);
            }
        }
    }
}

#[test]
fn wide_attention_matches_short_tiles() {
    // A non-multiple of 128 at a nonzero offset covers the masked tail.
    let (pos, t, nh, nkv, hd) = (137usize, 1031usize, 16, 2, 256);
    for (name, gpu) in common::backends() {
        if name != "cuda" && name != "vulkan" { continue; }
        let g = &*gpu;
        let n = (pos + t) * nkv * hd;
        let kv: Vec<_> = xs(n + 11).iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
        let (k, v) = (up(g, &kv[..n]), up(g, &kv[11..]));
        let q = up(g, &xs(t * nh * hd));
        let gate = up(g, &xs(t * nh * hd * 2));
        for gated in [false, true] {
            let run = |batch: usize| {
                let out = g.zeros::<f32>(t * nh * hd).unwrap();
                for first in (0..t).step_by(batch) {
                    let step = up(g, &[(pos + first) as i32]);
                    let off = (first * nh * hd * 4) as u64;
                    g.attn_prefill_m_at(q.addr() + off, k.addr(), v.addr(),
                        if gated { gate.addr() + 2 * off } else { 0 }, out.addr() + off, step.addr(),
                        batch.min(t - first), nh, nkv, hd, 1.0 / 16.0, 0, 0, 0, 0, pos + first).unwrap();
                }
                down::<f32>(g, &out)
            };
            let (wide, reference) = (run(t), run(512));
            assert!(wide.iter().zip(&reference).all(|(a, b)| a.to_bits() == b.to_bits()), "gate={gated}");
        }
    }
}

/// Decode attention (both kernels) matches a CPU softmax over the f16 cache that kv_store writes; prefill attention
/// (tensor cores, f16 Q and P, 64-query tiles), where the backend has it, matches decode attention at every position,
/// with keys cached before the chunk, a chunk that does not fill its last tile, and early positions that leave decode
/// splits empty.
#[test]
fn attn_prefill_matches_decode() {
    // A low budget makes the 64K-position case below take a sliced path; the other cases stay under it.
    // Run in an isolated child process so this test never mutates process-wide environment variables.
    if std::env::var_os("STRATA_TEST_VK_ATTN_BUDGET_CHILD").is_none() {
        run_isolated_kernel_test(
            "attn_prefill_matches_decode",
            &[("STRATA_VK_ATTN_BUDGET", "1048576"), ("STRATA_TEST_VK_ATTN_BUDGET_CHILD", "1")],
        );
        return;
    }
    let (mut first, mut first_pf) = (std::collections::HashMap::new(), std::collections::HashMap::new());
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        // Long contexts give each split several 32-position chunks.
        for (pos0, t, nh, nkv, hd) in [(5, 100, 4, 2, 64), (5, 100, 4, 2, 128), (5, 100, 4, 2, 256), (5, 100, 16, 2, 256),
                                       (5, 100, 8, 8, 128), (5, 100, 32, 8, 128), (2100, 3, 32, 8, 128), (2100, 3, 16, 2, 256), (1000, 3, 16, 2, 256), (0, 40, 24, 2, 256),
                                       (65536, 20, 2, 2, 64)] {
            let n = (pos0 + t) * nkv * hd;
            let (kf, vf) = (xs(n), xs(n + 5)[5..].to_vec());
            let (dk, dv) = (gpu.zeros::<u16>(n).unwrap(), gpu.zeros::<u16>(n).unwrap());
            gpu.kv_store(up(gpu, &kf).addr(), up(gpu, &vf).addr(), dk.addr(), dv.addr(), nkv * hd, pos0 + t,
                         up(gpu, &[0i32]).addr(), hd).unwrap();
            let h16 = |v: &[f32]| -> Vec<u16> { v.iter().map(|x| half::f16::from_f32(*x).to_bits()).collect() };
            assert_eq!(down::<u16>(gpu, &dk), h16(&kf), "kv_store keys");
            assert_eq!(down::<u16>(gpu, &dv), h16(&vf), "kv_store values");
            let q: Vec<f32> = xs(t * nh * hd + 3)[3..].iter().map(|v| 4.0 * v).collect();
            let qg = xs(t * nh * 2 * hd);
            let (dq, dg) = (up(gpu, &q), up(gpu, &qg));
            let scale = 1.0 / (hd as f32).sqrt();
            let step = up(gpu, &[pos0 as i32]);
            let dout = gpu.zeros::<f32>(t * nh * hd).unwrap();
            // qg = 0: no output gate. The gated output is the ungated output times sigmoid(gate).
            let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
            let gated = |plain: &[f32]| -> Vec<f32> {
                plain.iter().enumerate().map(|(i, o)| o * sig(qg[(i / hd) * 2 * hd + hd + i % hd])).collect()
            };
            let got = match gpu.attn_prefill(dq.addr(), dk.addr(), dv.addr(), dg.addr(), dout.addr(), step.addr(), t, nh, nkv, hd, scale) {
                Err(e) if format!("{e}").contains("not implemented") => { eprintln!("attn_prefill: {e}"); None }
                r => {
                    r.unwrap();
                    let got = down::<f32>(gpu, &dout);
                    // Cross-backend: bit for bit where every backend sums the same f16 products in the same order
                    // (Vulkan's cooperative matrices and CUDA's mma.sync), by tolerance from or against an sm_70 CUDA
                    // backend, whose `mma16816` runs the same products on CUDA cores in another order, and where
                    // Vulkan has no cooperative matrices.
                    match first_pf.entry((pos0, nh, nkv, hd)) {
                        std::collections::hash_map::Entry::Vacant(v) => { v.insert((bk, gpu.volta(), got.clone())); }
                        std::collections::hash_map::Entry::Occupied(o) => {
                            let &(bk0, volta, ref f) = o.get();
                            if bk == "vulkan" && std::env::var_os("STRATA_VK_NO_COOP").is_some() {
                                // Without cooperative matrices Vulkan sums in another order.
                            } else if volta || gpu.volta() || bk == "hip" || bk0 == "hip" {
                                let e = rel_l2(&got, f);
                                eprintln!("attn_prefill {bk} vs {bk0} pos {pos0} nh {nh} nkv {nkv} hd {hd}: rel err {e:.2e}");
                                assert!(e <= 5e-4, "{bk} attn_prefill pos {pos0} nh {nh} nkv {nkv} hd {hd}: rel err {e}");
                            } else {
                                let nd = got.iter().zip(f.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                                assert!(nd == 0, "{bk} attn_prefill pos {pos0} nh {nh} nkv {nkv} hd {hd}: {nd} of {} differ from {bk0}", got.len());
                            }
                        }
                    }
                    gpu.attn_prefill(dq.addr(), dk.addr(), dv.addr(), 0, dout.addr(), step.addr(), t, nh, nkv, hd, scale).unwrap();
                    let e = rel_l2(&gated(&down::<f32>(gpu, &dout)), &got);
                    assert!(e <= 1e-6, "attn_prefill without gate nh {nh} hd {hd}: {e}");
                    Some(got)
                }
            };
            // Token i attends positions 0 ..= pos0 + i, in f64 over the f16-rounded cache.
            let cpu: Vec<f32> = (0..t * nh).flat_map(|r| {
                let (i, h) = (r / nh, r % nh);
                let (g, qh) = (h / (nh / nkv), &q[r * hd..][..hd]);
                let s: Vec<f64> = (0..=pos0 + i).map(|p| {
                    (0..hd).map(|d| qh[d] as f64 * f16r(kf[(p * nkv + g) * hd + d]) as f64).sum::<f64>() * scale as f64
                }).collect();
                let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
                let l: f64 = e.iter().sum();
                (0..hd).map(|d| (e.iter().enumerate().map(|(p, w)| w * f16r(vf[(p * nkv + g) * hd + d]) as f64).sum::<f64>() / l) as f32)
                    .collect::<Vec<f32>>()
            }).collect();
            let ddec = gpu.zeros::<f32>(t * nh * hd).unwrap();
            let part = gpu.zeros::<f32>(nh * ATT_SPLITS * (hd + 2)).unwrap();
            for gq_min in [ATT_GQA_MIN, 0] {
                for i in 0..t {
                    let s = up(gpu, &[(pos0 + i) as i32]);
                    let off = |p: u64, per: usize| p + (i * per * 4) as u64;
                    gpu.attn_decode_gq(off(dq.addr(), nh * hd), dk.addr(), dv.addr(), off(dg.addr(), nh * 2 * hd),
                                       off(ddec.addr(), nh * hd), part.addr(), s.addr(), nh, nkv, hd, scale, gq_min, 1, 0, 0).unwrap();
                }
                let want = down::<f32>(gpu, &ddec);
                let e = rel_l2(&want, &gated(&cpu));
                assert!(e <= 1e-5, "attn_decode nh {nh} nkv {nkv} hd {hd} gq_min {gq_min}: rel err vs CPU {e}");
                let f = first.entry((pos0, nh, nkv, hd, gq_min)).or_insert_with(|| want.clone());
                eprintln!("attn_decode pos {pos0} nh {nh} nkv {nkv} hd {hd} gq_min {gq_min}: rel err vs CPU {e:.2e}, {} of {} differ from the first backend",
                          want.iter().zip(f.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count(), want.len());
                for i in 0..t {
                    let s = up(gpu, &[(pos0 + i) as i32]);
                    let off = |p: u64, per: usize| p + (i * per * 4) as u64;
                    gpu.attn_decode_gq(off(dq.addr(), nh * hd), dk.addr(), dv.addr(), 0,
                                       off(ddec.addr(), nh * hd), part.addr(), s.addr(), nh, nkv, hd, scale, gq_min, 1, 0, 0).unwrap();
                }
                let e = rel_l2(&gated(&down::<f32>(gpu, &ddec)), &want);
                assert!(e <= 1e-6, "attn_decode without gate nh {nh} hd {hd} gq_min {gq_min}: {e}");
                // One launch for all t tokens (the MTP verify path) gives the same bits as t launches.
                let steps: Vec<i32> = (0..t).flat_map(|i| [(pos0 + i) as i32, 0]).collect();
                let ds = up(gpu, &steps);
                let (dbat, pbat) = (gpu.zeros::<f32>(t * nh * hd).unwrap(), gpu.zeros::<f32>(t * nh * ATT_SPLITS * (hd + 2)).unwrap());
                gpu.attn_decode_gq(dq.addr(), dk.addr(), dv.addr(), dg.addr(), dbat.addr(), pbat.addr(), ds.addr(),
                                   nh, nkv, hd, scale, gq_min, t, 0, 0).unwrap();
                assert_eq!(down::<f32>(gpu, &dbat), want, "attn_decode batched nh {nh} nkv {nkv} hd {hd} gq_min {gq_min}");
                if gq_min == ATT_GQA_MIN {  // attn_decode_q's xq (where written) is quant_xq of its output
                    let (dxq, wxq) = (gpu.zeros::<u8>(t * nh * hd * 9 / 8).unwrap(), gpu.zeros::<u8>(t * nh * hd * 9 / 8).unwrap());
                    let aq = gpu.attn_decode_q(dq.addr(), dk.addr(), dv.addr(), dg.addr(), dbat.addr(), pbat.addr(), ds.addr(),
                                               nh, nkv, hd, scale, gq_min, t, dxq.addr(), 0, 0, 0, 0).unwrap();
                    assert_eq!(down::<f32>(gpu, &dbat), want, "attn_decode_q nh {nh} nkv {nkv} hd {hd}");
                    if aq != 0 {
                        gpu.quant_xq(dbat.addr(), nh * hd, nh * hd, t, wxq.addr()).unwrap();
                        assert_eq!(down::<u8>(gpu, &dxq), down::<u8>(gpu, &wxq), "attn_decode_q xq nh {nh} nkv {nkv} hd {hd}");
                    }
                }
                let Some(got) = &got else { continue };
                let e = rel_l2(got, &want);
                eprintln!("attn_prefill_{hd} nh {nh} nkv {nkv} gq_min {gq_min}: rel err vs decode {e:.2e}");
                assert!(e <= 5e-4, "attn_prefill_{hd} nh {nh} nkv {nkv} gq_min {gq_min}: rel err {e}");
            }
        }
    }
}

/// A first key whose score is far below the others: the no-coop online softmax must not start its accumulator at
/// zero and multiply it by `exp(0 - score)` = inf (issue #25, the `STRATA_VK_NO_COOP=1` non-finite hidden state).
#[test]
fn attn_prefill_extreme_first_key() {
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let (t, nh, nkv, hd) = (8, 1, 1, 64);
        let n = t * nkv * hd;
        // Key 0 is -1 in every dim, the others are 0: query 0 scores 16 * 64 / 8 = 128 below the rest.
        let mut kf = vec![0.0f32; n];
        for k in kf.iter_mut().take(hd) { *k = -1.0; }
        let vf: Vec<f32> = xs(n + 7)[7..].to_vec();
        let (dk, dv) = (gpu.zeros::<u16>(n).unwrap(), gpu.zeros::<u16>(n).unwrap());
        let step = up(gpu, &[0i32]);
        gpu.kv_store(up(gpu, &kf).addr(), up(gpu, &vf).addr(), dk.addr(), dv.addr(), nkv * hd, t, step.addr(), hd).unwrap();
        let mut q = vec![0.0f32; t * nh * hd];
        for v in q.iter_mut().take(hd) { *v = 16.0; }
        let dq = up(gpu, &q);
        let scale = 1.0 / (hd as f32).sqrt();
        let dout = gpu.zeros::<f32>(t * nh * hd).unwrap();
        match gpu.attn_prefill(dq.addr(), dk.addr(), dv.addr(), 0, dout.addr(), step.addr(), t, nh, nkv, hd, scale) {
            Err(e) if format!("{e}").contains("not implemented") => { eprintln!("attn_prefill: {e}"); continue; }
            r => r.unwrap(),
        }
        let out = down::<f32>(gpu, &dout);
        assert!(out.iter().all(|x| x.is_finite()), "{bk} attn_prefill extreme first key: non-finite output");
        // Query 0 sees only key 0, so its output is V[0] as rounded by the f16 cache.
        for (a, b) in out[..hd].iter().zip(&vf[..hd]) {
            let e = f16r(*b);
            assert!((a - e).abs() <= 1e-6 + 1e-6 * e.abs(), "{bk} attn_prefill extreme first key: {a} vs {e}");
        }
    }
}

/// A QSA mask with every block selected leaves `attn_prefill_m` equal to `attn_prefill`, and a nontrivial mask gives
/// the same rows when attention is sliced (`q_off`; the tiled no-coop fallback uses the same mask rows as the other
/// prefill kernels).
#[test]
fn attn_prefill_qsa_mask_all_ones_matches_unmasked() {
    let (pos0, t, nh, nkv, hd) = (37usize, 40usize, 8usize, 2usize, 128usize);
    let n = (pos0 + t) * nkv * hd;
    let mw = (pos0 + t).div_ceil(128);
    let (kf, vf) = (xs(n), xs(n + 5)[5..].to_vec());
    let q: Vec<f32> = xs(t * nh * hd + 3)[3..].iter().map(|v| 4.0 * v).collect();
    let scale = 1.0 / (hd as f32).sqrt();
    let mut pat = vec![0u32; t.next_multiple_of(64) * mw];
    for r in 0..t {
        for k in [0, pos0 + r / 2, pos0 + r] {
            pat[r * mw + k / 128] |= 1 << ((k / 4) & 31);
        }
    }

    if let Some(dump_path) = std::env::var_os("STRATA_TEST_SLICED_MASK_OUT") {
        let mut entries = Vec::new();
        for (bk, gpu) in common::backends() {
            let gpu = &*gpu;
            let (dk, dv) = (gpu.zeros::<u16>(n).unwrap(), gpu.zeros::<u16>(n).unwrap());
            let step = up(gpu, &[pos0 as i32]);
            let zero = up(gpu, &[0i32]);
            gpu.kv_store(up(gpu, &kf).addr(), up(gpu, &vf).addr(), dk.addr(), dv.addr(), nkv * hd, pos0 + t, zero.addr(), hd).unwrap();
            let dq = up(gpu, &q);
            let dpat = up(gpu, &pat);
            let out_buf = gpu.zeros::<f32>(t * nh * hd).unwrap();
            gpu.attn_prefill_m(dq.addr(), dk.addr(), dv.addr(), 0, out_buf.addr(), step.addr(), t, nh, nkv, hd, scale,
                dpat.addr(), mw, 0, 0).unwrap();
            entries.push((bk.to_string(), down::<f32>(gpu, &out_buf)));
        }
        write_f32_dump(std::path::Path::new(&dump_path), &entries);
        return;
    }

    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let (dk, dv) = (gpu.zeros::<u16>(n).unwrap(), gpu.zeros::<u16>(n).unwrap());
        let step = up(gpu, &[pos0 as i32]);
        let zero = up(gpu, &[0i32]);
        gpu.kv_store(up(gpu, &kf).addr(), up(gpu, &vf).addr(), dk.addr(), dv.addr(), nkv * hd, pos0 + t, zero.addr(), hd).unwrap();
        let dq = up(gpu, &q);
        let want_buf = gpu.zeros::<f32>(t * nh * hd).unwrap();
        gpu.attn_prefill(dq.addr(), dk.addr(), dv.addr(), 0, want_buf.addr(), step.addr(), t, nh, nkv, hd, scale).unwrap();
        let want = down::<f32>(gpu, &want_buf);
        // The cooperative tile reads mask rows in 64-query blocks, including rows past `t`.
        let dmask = up(gpu, &vec![u32::MAX; t.next_multiple_of(64) * mw]);
        let got_buf = gpu.zeros::<f32>(t * nh * hd).unwrap();
        gpu.attn_prefill_m(dq.addr(), dk.addr(), dv.addr(), 0, got_buf.addr(), step.addr(), t, nh, nkv, hd, scale,
            dmask.addr(), mw, 0, 0).unwrap();
        let e = rel_l2(&down::<f32>(gpu, &got_buf), &want);
        assert!(e <= 1e-6, "{bk} attn_prefill all-ones mask: rel err {e}");
    }

    // A nontrivial mask gives the same rows when attention is sliced: each slice's mask row is q_off + q.
    // Run the two STRATA_VK_ATTN_BUDGET configurations in isolated child processes.
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let p0 = std::env::temp_dir().join(format!("strata-qsa-mask-0-{}-{stamp}.bin", std::process::id()));
    let p1 = std::env::temp_dir().join(format!("strata-qsa-mask-1000-{}-{stamp}.bin", std::process::id()));
    let p0s = p0.to_string_lossy().into_owned();
    let p1s = p1.to_string_lossy().into_owned();
    run_isolated_kernel_test(
        "attn_prefill_qsa_mask_all_ones_matches_unmasked",
        &[("STRATA_VK_ATTN_BUDGET", "0"), ("STRATA_TEST_SLICED_MASK_OUT", &p0s)],
    );
    run_isolated_kernel_test(
        "attn_prefill_qsa_mask_all_ones_matches_unmasked",
        &[("STRATA_VK_ATTN_BUDGET", "1000"), ("STRATA_TEST_SLICED_MASK_OUT", &p1s)],
    );
    let want_all = read_f32_dump(&p0);
    let got_all = read_f32_dump(&p1);
    let _ = std::fs::remove_file(&p0);
    let _ = std::fs::remove_file(&p1);
    assert_eq!(want_all.len(), got_all.len(), "sliced mask backend count mismatch");
    for ((bk0, want), (bk1, got)) in want_all.iter().zip(&got_all) {
        assert_eq!(bk0, bk1);
        let e = rel_l2(got, want);
        assert!(e.is_finite() && e <= 1e-6, "{bk0} attn_prefill sliced mask: rel err {e}");
    }
}

/// DeltaNet scan over a chunk of T tokens equals T single-token scans and a CPU scan (output and final state), and
/// its snapshots equal the states after the first single-token scans.
#[test]
fn deltanet_chunk_matches_steps() {
    let mut first = std::collections::HashMap::new();
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let (nk, nv, dk, dv, t) = (2, 4, 128, 128, 37);
        let ych = 2 * nk * dk + nv * dv;
        let y: Vec<f32> = xs(t * ych).iter().map(|v| 0.1 * v).collect();
        let beta: Vec<f32> = xs(t * nv).iter().map(|v| 0.5 + 0.4 * v).collect();
        let g: Vec<f32> = xs(t * nv + 1)[1..].iter().map(|v| -0.2 * v.abs()).collect();
        let s0: Vec<f32> = xs(nv * dv * dk + 2)[2..].iter().map(|v| 0.1 * v).collect();
        let (dy, db, dg) = (up(gpu, &y), up(gpu, &beta), up(gpu, &g));
        for ilv in [false, true] {
            let (ns, len) = (3, nv * dv * dk);
            let run = |chunk: bool| {
                let ds = up(gpu, &s0);
                let o = gpu.zeros::<f32>(t * nv * dv).unwrap();
                let snap = gpu.zeros::<f32>(ns * len).unwrap();
                let p = |d: u64, per: usize, i: usize| d + (i * per * 4) as u64;
                let steps: Vec<(usize, usize)> = if chunk { vec![(0, t)] } else { (0..t).map(|i| (i, 1)).collect() };
                let mut snaps = vec![];
                for (i, n) in steps {
                    gpu.deltanet(p(dy.addr(), ych, i), ds.addr(), p(db.addr(), nv, i), p(dg.addr(), nv, i), 0, 0,
                                 p(o.addr(), nv * dv, i), nk, nv, ilv, dk, dv, 0.5, n, ych, snap.addr(), ns).unwrap();
                    if !chunk && i < ns { snaps.extend(down::<f32>(gpu, &ds)); }
                }
                if chunk { snaps = down::<f32>(gpu, &snap); }
                (down::<f32>(gpu, &o), down::<f32>(gpu, &ds), snaps)
            };
            let ((o1, s1, n1), (o2, s2, n2)) = (run(true), run(false));
            let (eo, es, en) = (rel_l2(&o1, &o2), rel_l2(&s1, &s2), rel_l2(&n1, &n2));
            eprintln!("deltanet ilv {ilv} chunk vs steps: out {eo:.2e}, state {es:.2e}, snapshots {en:.2e}");
            assert!(eo <= 1e-5 && es <= 1e-5 && en <= 1e-5, "ilv {ilv}: out {eo}, state {es}, snapshots {en}");
            // CPU: S_j = decay * S_j; d = beta (v_j - S_j . k); S_j += d k; o_j = scale * S_j . q
            let (mut sc, mut oc) = (s0.clone(), vec![0.0f32; t * nv * dv]);
            for tok in 0..t {
                let yt = &y[tok * ych..];
                for vh in 0..nv {
                    let kh = if ilv { vh / (nv / nk) } else { vh % nk };
                    let (q, k) = (&yt[kh * dk..][..dk], &yt[nk * dk + kh * dk..][..dk]);
                    let (decay, b) = (g[tok * nv + vh].exp(), beta[tok * nv + vh]);
                    for j in 0..dv {
                        let row = &mut sc[(vh * dv + j) * dk..][..dk];
                        row.iter_mut().for_each(|x| *x *= decay);
                        let d = b * (yt[2 * nk * dk + vh * dv + j] - row.iter().zip(k).map(|(a, b)| a * b).sum::<f32>());
                        row.iter_mut().zip(k).for_each(|(x, k)| *x += d * k);
                        oc[tok * nv * dv + vh * dv + j] = 0.5 * row.iter().zip(q).map(|(a, b)| a * b).sum::<f32>();
                    }
                }
            }
            let (eo, es) = (rel_l2(&o1, &oc), rel_l2(&s1, &sc));
            let f = first.entry(ilv).or_insert_with(|| (o1.clone(), s1.clone(), o2.clone(), s2.clone()));
            let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            eprintln!("deltanet ilv {ilv} vs CPU: out {eo:.2e}, state {es:.2e}; differ from the first backend: out {} of {}, state {} of {}; steps: out {}, state {}",
                      diff(&o1, &f.0), o1.len(), diff(&s1, &f.1), s1.len(), diff(&o2, &f.2), diff(&s2, &f.3));
            assert!(eo <= 1e-5 && es <= 1e-5, "ilv {ilv} vs CPU: out {eo}, state {es}");
        }
    }
}

/// deltanet with dt_bias set gives the same bits as ssm_gates then deltanet.
#[test]
fn deltanet_gates_match_ssm_gates() {
    let (nk, nv, dk, dv, t) = (2, 4, 128, 128, 3);
    let ych = 2 * nk * dk + nv * dv;
    let y: Vec<f32> = xs(t * ych).iter().map(|v| 0.1 * v).collect();
    let beta: Vec<f32> = xs(t * nv).iter().map(|v| 4.0 * v).collect();
    let g: Vec<f32> = xs(t * nv + 1)[1..].iter().map(|v| 30.0 * v).collect();
    let (dt, a): (Vec<f32>, Vec<f32>) = (xs(nv + 2)[2..].to_vec(), xs(nv + 3)[3..].iter().map(|v| -0.1 * v.abs()).collect());
    let s0: Vec<f32> = xs(nv * dv * dk + 2)[2..].iter().map(|v| 0.1 * v).collect();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        let (dy, ddt, da) = (up(gpu, &y), up(gpu, &dt), up(gpu, &a));
        let run = |fused: bool| {
            let (db, dg, ds, o) = (up(gpu, &beta), up(gpu, &g), up(gpu, &s0), gpu.zeros::<f32>(t * nv * dv).unwrap());
            let (pb, pa) = if fused { (ddt.addr(), da.addr()) } else {
                gpu.ssm_gates(db.addr(), dg.addr(), ddt.addr(), da.addr(), t * nv, nv).unwrap();
                (0, 0)
            };
            gpu.deltanet(dy.addr(), ds.addr(), db.addr(), dg.addr(), pb, pa, o.addr(), nk, nv, true, dk, dv, 0.5, t, ych, 0, 0).unwrap();
            (bits(&down::<f32>(gpu, &o)), bits(&down::<f32>(gpu, &ds)))
        };
        assert!(run(true) == run(false), "{bk}: deltanet gates differ from ssm_gates");
    }
}

/// Chunked causal conv (conv_seq + conv_state) equals T single-token conv_silu steps, also for T < kernel width - 1.
#[test]
fn conv_seq_matches_steps() {
    let mut first: Option<Vec<u32>> = None;
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let (ch, kw) = (96, 4);
        let w = xs(ch * kw);
        let st0 = xs((kw - 1) * ch + 9)[9..].to_vec();
        for t in [2, 10] {
            let x = xs(t * ch + 4)[4..].to_vec();
            let (dw, dx) = (up(gpu, &w), up(gpu, &x));
            let (s1, s2) = (up(gpu, &st0), up(gpu, &st0));
            let (y1, y2) = (gpu.zeros::<f32>(t * ch).unwrap(), gpu.zeros::<f32>(t * ch).unwrap());
            let ns = 3;
            let snap = gpu.zeros::<f32>(ns * (kw - 1) * ch).unwrap();
            gpu.conv_seq(dx.addr(), s1.addr(), dw.addr(), y1.addr(), ch, kw, t, snap.addr(), ns).unwrap();
            let d = |a: &rusting_strata::backend::Buf| down::<f32>(gpu, a);
            let mut snaps = vec![];
            for i in 0..t {
                let off = (i * ch * 4) as u64;
                gpu.conv_silu(dx.addr() + off, s2.addr(), dw.addr(), y2.addr() + off, ch, kw, 0, 0.0).unwrap();
                if i + 1 < t && i < ns { snaps.extend(d(&s2)); }
            }
            let (ey, es) = (rel_l2(&d(&y1), &d(&y2)), rel_l2(&d(&s1), &d(&s2)));
            assert!(ey <= 1e-6 && es == 0.0, "T {t}: y {ey}, state {es}");
            assert_eq!(d(&snap)[..snaps.len()], snaps[..], "T {t}: snapshots");
            if t == 10 {
                let bits: Vec<u32> = d(&y1).iter().map(|x| x.to_bits()).collect();
                let nd = first.as_ref().map_or(0, |f: &Vec<u32>| bits.iter().zip(f).filter(|(a, b)| a != b).count());
                eprintln!("op conv_seq {bk} [T {t} ch {ch} kw {kw}]: {nd} of {} differ from the first backend", bits.len());
                // HIP's expf comes from ROCm's device library, not the same bits as CUDA's and Vulkan's: compared above only.
                match &first { None => first = Some(bits), Some(f) => assert!(bk == "hip" || *f == bits, "{bk}: conv_seq differs from the first backend") }
            }
        }
    }
}

/// conv_silu with its l2 norms of the first heads gives the same bits as conv_silu, then l2_norm.
#[test]
fn conv_silu_l2_matches_l2_norm() {
    let mut first: Option<Vec<u32>> = None;
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let (ch, kw, nn, eps) = (3 * 128 + 40, 4, 2, 1e-6);
        let (dw, dx) = (up(gpu, &xs(ch * kw)), up(gpu, &xs(ch + 5)[5..]));
        let st0 = xs((kw - 1) * ch + 9)[9..].to_vec();
        let (s1, s2) = (up(gpu, &st0), up(gpu, &st0));
        let (y1, y2) = (gpu.zeros::<f32>(ch).unwrap(), gpu.zeros::<f32>(ch).unwrap());
        gpu.conv_silu(dx.addr(), s1.addr(), dw.addr(), y1.addr(), ch, kw, 0, eps).unwrap();
        gpu.l2_norm(y1.addr(), 128, nn, ch, nn, eps).unwrap();
        gpu.conv_silu(dx.addr(), s2.addr(), dw.addr(), y2.addr(), ch, kw, nn, eps).unwrap();
        let bits = |b| down::<f32>(gpu, b).iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&y1), bits(&y2));
        assert_eq!(bits(&s1), bits(&s2));
        // Measurement only (M2-T7): cross-backend differing bits for the fused conv+l2_norm output.
        let b1 = bits(&y1);
        let nd = first.as_ref().map_or(0, |f: &Vec<u32>| b1.iter().zip(f).filter(|(a, b)| a != b).count());
        eprintln!("op conv_l2_norm {bk} [ch {ch} kw {kw}]: {nd} of {} differ from the first backend", b1.len());
        first.get_or_insert(b1);
    }
}

/// moe_combine_seq against the CPU, with and without the gated shared expert, bit-identical across backends.
#[test]
fn moe_combine_seq_matches_cpu() {
    let (n, k, t, ne) = (300, 3, 5, 20);
    let x0 = xs(t * n);
    let ye = xs(ne * n + 1)[1..].to_vec();
    let wts = xs(t * k + 2)[2..].to_vec();
    let inv: Vec<i32> = (0..t * k).map(|i| ((i * 7) % ne) as i32).collect();
    let (sh, sg) = (xs(t * n + 3)[3..].to_vec(), xs(t + 4)[4..].to_vec());
    let mut first: Option<Vec<u32>> = None;
    let mut first_shared: [Option<Vec<u32>>; 2] = [None, None];
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        let mut bits = vec![];
        for shared in [false, true] {
            let dx = up(gpu, &x0);
            let (dsh, dsg) = (up(gpu, &sh), up(gpu, &sg));
            gpu.moe_combine_seq(dx.addr(), up(gpu, &ye).addr(), up(gpu, &wts).addr(), up(gpu, &inv).addr(), k,
                                if shared { dsh.addr() } else { 0 }, dsg.addr(), n, t).unwrap();
            let got = down::<f32>(gpu, &dx);
            let want: Vec<f32> = (0..t * n).map(|i| {
                let (tk, d) = (i / n, i % n);
                let mut y: f32 = (0..k).map(|j| wts[tk * k + j] * ye[inv[tk * k + j] as usize * n + d]).sum();
                if shared { y += sh[i] / (1.0 + (-sg[tk]).exp()) }
                x0[i] + y
            }).collect();
            assert!(rel_l2(&got, &want) < 1e-6, "{bk} shared {shared}: rel err {}", rel_l2(&got, &want));
            // Measurement only (M2-T7).
            let nd = first_shared[shared as usize].as_ref().map_or(0, |f: &Vec<u32>| got.iter().zip(f).filter(|(a, b)| a.to_bits() != **b).count());
            eprintln!("op moe_combine {bk} [shared {shared}]: rel err vs CPU {:.2e}, {} of {} differ from the first backend",
                      rel_l2(&got, &want), nd, got.len());
            first_shared[shared as usize].get_or_insert_with(|| got.iter().map(|x| x.to_bits()).collect());
            bits.extend(got.iter().map(|x| x.to_bits()));
        }
        // HIP's expf rounds the shared gate differently in the last bit (#333): its shared half is held to the CPU
        // tolerance above only. HIP opens last, so it is never the first backend.
        let m = if bk == "hip" { t * n } else { bits.len() };
        match &first { None => first = Some(bits), Some(f) => assert!(f[..m] == bits[..m], "{bk}: moe_combine_seq differs from the first backend") }
    }
}

/// `hadamard` against the matrix product: out = H (s x) / sqrt(block) per block, H[j][k] = +1 or -1 by the parity of
/// the bits of j & k. Two rows, for a Gyro block (128) and a Bonsai block (4096); out of place from x, in place from
/// silu(x) * u, and out of place from x through a permutation of each row.
#[test]
fn hadamard_matches_matrix_product() {
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        for (n, block) in [(640, 128), (8192, 4096)] {
            let rows = 2;
            let (x, u) = (xs(rows * n).iter().map(|v| v * 4.0).collect::<Vec<f32>>(), xs(rows * n + 1)[1..].to_vec());
            let s: Vec<f32> = (0..n).map(|i| if i * 7 % 5 < 2 { -1.0 } else { 1.0 }).collect();
            let perm: Vec<u32> = (0..n as u32).map(|c| (c * 3 + 1) % n as u32).collect();
            let want = |v: &[f32]| -> Vec<f32> { (0..rows * n).map(|i| {
                let (b, j) = (i - i % block, i % block);
                (0..block).map(|k| if (j & k).count_ones() % 2 == 1 { -1.0 } else { 1.0 } * s[(b + k) % n] * v[b + k]).sum::<f32>() / (block as f32).sqrt()
            }).collect() };
            let (dx, du, ds, dout) = (up(gpu, &x), up(gpu, &u), up(gpu, &s), gpu.zeros::<f32>(rows * n).unwrap());
            let dp = gpu.zeros::<u32>(n).unwrap();
            gpu.put(&perm, &dp, 0).unwrap();
            if backend_lacks_optional_op(bk, "hadamard") {
                eprintln!("SKIP: {bk} hadamard (not implemented on {bk})");
                break;
            }
            gpu.hadamard(dx.addr(), 0, ds.addr(), dp.addr(), dout.addr(), n, block, rows).unwrap();
            let xp: Vec<f32> = (0..rows * n).map(|i| x[i - i % n + perm[i % n] as usize]).collect();
            let e = rel_l2(&down::<f32>(gpu, &dout), &want(&xp));
            eprintln!("hadamard {bk} block {block} permuted: rel err {e:.2e}");
            assert!(e < 1e-5, "{bk}: {e}");
            gpu.hadamard(dx.addr(), 0, ds.addr(), 0, dout.addr(), n, block, rows).unwrap();
            let e = rel_l2(&down::<f32>(gpu, &dout), &want(&x));
            eprintln!("hadamard {bk} block {block}: rel err {e:.2e}");
            assert!(e < 1e-5, "{bk}: {e}");
            gpu.hadamard(dx.addr(), du.addr(), ds.addr(), 0, dx.addr(), n, block, rows).unwrap();
            let act: Vec<f32> = x.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            let e = rel_l2(&down::<f32>(gpu, &dx), &want(&act));
            eprintln!("hadamard in place with swiglu {bk} block {block}: rel err {e:.2e}");
            assert!(e < 1e-5, "{bk}: {e}");
        }
    }
}

#[test]
fn elementwise_ops_match_cpu() {
    // Measurement only (M2-T7): relative error against the CPU reference and differing bits from the
    // first backend. The assertions below are unchanged.
    let mut seen: std::collections::HashMap<&'static str, Vec<u32>> = std::collections::HashMap::new();
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let mut report = |op: &'static str, got: &[f32], want: &[f32]| {
            let e = rel_l2(got, want);
            let nd = seen.get(op).map_or(0, |f: &Vec<u32>| got.iter().zip(f).filter(|(a, b)| a.to_bits() != **b).count());
            eprintln!("op {op} {bk} [n 1000, not a block multiple]: rel err vs CPU {e:.2e}, {nd} of {} differ from the first backend", got.len());
            seen.entry(op).or_insert_with(|| got.iter().map(|x| x.to_bits()).collect());
        };
        let n = 1000; // not a multiple of the block size
        let (g, u) = (xs(n).iter().map(|v| v * 8.0).collect::<Vec<f32>>(), xs(n + 1)[1..].to_vec());
        let (dg, du) = (up(gpu, &g), up(gpu, &u));
        gpu.swiglu(dg.addr(), du.addr(), n).unwrap();
        let want: Vec<f32> = g.iter().zip(&u).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
        let got = down::<f32>(gpu, &dg);
        assert!(rel_l2(&got, &want) < 1e-6);
        report("swiglu", &got, &want);
        // geglu: 3 rows of n = 300 with row strides 2n (a fused gate/up row) and a separate up buffer
        {
            let (n, rows) = (300usize, 3usize);
            let y: Vec<f32> = xs(rows * 2 * n).iter().map(|v| v * 6.0).collect();
            let dy = up(gpu, &y);
            gpu.geglu(dy.addr(), 2 * n, dy.addr() + 4 * n as u64, 2 * n, n, rows).unwrap();
            let got = down::<f32>(gpu, &dy);
            let gelu = |x: f32| 0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044715 * x * x)).tanh());
            let mut want = y.clone();
            for r in 0..rows { for i in 0..n { want[r * 2 * n + i] = gelu(y[r * 2 * n + i]) * y[r * 2 * n + n + i]; } }
            assert!(rel_l2(&got, &want) < 1e-5, "geglu {bk}: {}", rel_l2(&got, &want));
            report("geglu", &got, &want);
        }
        // gather_mul, wsum, add_scale
        {
            // k past one 32-lane group: a prefill chunk scales t * k weights at once.
            let (k, n) = (100usize, 300usize);
            let ids: Vec<i32> = (0..k as i32).map(|j| (j * 7 + j / 5) % 128).collect();
            let table: Vec<f32> = xs(128).iter().map(|v| v + 1.5).collect();
            let w: Vec<f32> = xs(k).iter().map(|v| v.abs() + 0.1).collect();
            let (di, dt, dw) = (up(gpu, &ids), up(gpu, &table), up(gpu, &w));
            gpu.gather_mul(dw.addr(), di.addr(), dt.addr(), k).unwrap();
            let got = down::<f32>(gpu, &dw);
            let want: Vec<f32> = (0..k).map(|j| w[j] * table[ids[j] as usize]).collect();
            assert!(rel_l2(&got, &want) < 1e-6, "gather_mul {bk}");
            let ye: Vec<f32> = xs(k * n);
            let (dye, dy) = (up(gpu, &ye), up(gpu, &vec![0f32; n]));
            gpu.wsum(dy.addr(), dye.addr(), dw.addr(), k, n).unwrap();
            let got = down::<f32>(gpu, &dy);
            let wm: Vec<f32> = (0..k).map(|j| w[j] * table[ids[j] as usize]).collect();
            let want: Vec<f32> = (0..n).map(|i| (0..k).map(|j| wm[j] * ye[j * n + i]).sum()).collect();
            assert!(rel_l2(&got, &want) < 1e-5, "wsum {bk}: {}", rel_l2(&got, &want));
            let (x, y) = (xs(n), xs(n + 3)[3..].to_vec());
            let dx = up(gpu, &x);
            let dy2 = up(gpu, &y);
            gpu.add_scale(dx.addr(), dy2.addr(), n, 0.37).unwrap();
            let got = down::<f32>(gpu, &dx);
            let want: Vec<f32> = x.iter().zip(&y).map(|(a, b)| (a + b) * 0.37).collect();
            assert!(rel_l2(&got, &want) < 1e-6, "add_scale {bk}");
        }
        // situ: 3 rows of 2 * 200 floats, the gates of each row replaced; a zero linear beta leaves the up as it is.
        // Row scales: none (1), or one per row.
        for (lb, sc) in [(25.0f32, None), (0.0, None), (25.0, Some([0.5f32, 2.0, 1.5]))] {
            let (nf, y) = (200, xs(1200).iter().map(|v| v * 12.0).collect::<Vec<f32>>());
            let dy = up(gpu, &y);
            let ds = sc.map(|s| up(gpu, &s));
            gpu.situ(dy.addr(), nf, 3, ds.as_ref().map_or(0, |b| b.addr()), 4.0, lb).unwrap();
            let mut want = y.clone();
            for (j, r) in want.chunks_exact_mut(2 * nf).enumerate() {
                let s = sc.map_or(1.0, |s| s[j]);
                for i in 0..nf {
                    let (g, u) = (r[i] * s, r[nf + i] * s);
                    let up = if lb > 0.0 { lb * (u / lb).tanh() } else { u };
                    r[i] = 4.0 * (g / 4.0).tanh() / (1.0 + (-g).exp()) * up;
                }
            }
            let got = down::<f32>(gpu, &dy);
            assert!(rel_l2(&got, &want) < 1e-6, "situ, linear beta {lb}");
        }
        gpu.add(dg.addr(), du.addr(), n).unwrap();
        let want: Vec<f32> = want.iter().zip(&u).map(|(a, b)| a + b).collect();
        let got = down::<f32>(gpu, &dg);
        assert!(rel_l2(&got, &want) < 1e-6);
        report("add", &got, &want);
        // kv_store rounds to f16 to nearest even, through subnormals, ties, overflow and infinities.
        let k = [0.0, -0.0, 1e-8, -3e-8, 5.96e-8, 6.1e-5, 6.0e-5, 1.0 + 1.0 / 2048.0, 1.0 + 3.0 / 2048.0, 65504.0, 65519.0,
                 65520.0, 1e9, f32::INFINITY, f32::NEG_INFINITY, -2.5e-3, 3.14159, -1234.5678, 0.1, 7e-6, 1e-40, -1.0, 2.0, 0.5,
                 1.0 / 3.0, 100.0, 1000.0, 4096.5, 8191.0, 1e-4, -6.5e-5, 12.375];
        let (dk, dv) = (gpu.zeros::<u16>(64).unwrap(), gpu.zeros::<u16>(64).unwrap());
        gpu.kv_store(up(gpu, &k).addr(), up(gpu, &k).addr(), dk.addr(), dv.addr(), 32, 1, up(gpu, &[1i32]).addr(), 32).unwrap();
        let want: Vec<u16> = [0.0f32; 32].iter().chain(&k).map(|x| half::f16::from_f32(*x).to_bits()).collect();
        assert_eq!(down::<u16>(gpu, &dk), want);
        assert_eq!(down::<u16>(gpu, &dv), want);
    }
}

/// ssm_gates: sigmoid(beta) and softplus(g + dt_bias) * a, bit-identical across backends (Vulkan ports CUDA's expf
/// and log1pf); a log1p differing in the last bit flips greedy tokens a few steps into a DeltaNet decode.
#[test]
fn ssm_gates_match_across_backends() {
    let (n, nv) = (4000, 32);
    let beta: Vec<f32> = xs(n).iter().map(|v| 12.0 * v).collect();
    let g: Vec<f32> = xs(n + 1)[1..].iter().map(|v| 30.0 * v).collect();
    let (dt, a): (Vec<f32>, Vec<f32>) = (xs(nv + 2)[2..].to_vec(), xs(nv + 3)[3..].iter().map(|v| -v.abs()).collect());
    let mut first: Option<(Vec<u32>, Vec<u32>)> = None;
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        let (db, dg) = (up(gpu, &beta), up(gpu, &g));
        gpu.ssm_gates(db.addr(), dg.addr(), up(gpu, &dt).addr(), up(gpu, &a).addr(), n, nv).unwrap();
        let (gb, gg) = (down::<f32>(gpu, &db), down::<f32>(gpu, &dg));
        let wb: Vec<f32> = beta.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
        let wg: Vec<f32> = g.iter().enumerate().map(|(i, x)| { let x = x + dt[i % nv]; (if x > 20.0 { x } else { x.exp().ln_1p() }) * a[i % nv] }).collect();
        assert!(rel_l2(&gb, &wb) < 1e-6 && rel_l2(&gg, &wg) < 1e-6, "{bk}: rel err beta {}, g {}", rel_l2(&gb, &wb), rel_l2(&gg, &wg));
        let bits = (gb.iter().map(|x| x.to_bits()).collect(), gg.iter().map(|x| x.to_bits()).collect());
        // HIP's expf and log1pf are ROCm's, not the same bits: the CPU check above only.
        match &first { None => first = Some(bits), Some(f) => assert!(bk == "hip" || *f == bits, "{bk} differs from the first backend") }
    }
}

#[test]
fn norm_rope_and_gate_ops_match_cpu() {
    use rusting_strata::ops;
    // Measurement only (M2-T7): relative error against the CPU reference and the differing bits from
    // the first backend, per operation. The assertions below are unchanged.
    let mut seen: std::collections::HashMap<&'static str, Vec<u32>> = std::collections::HashMap::new();
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let close = |got: &[f32], want: &[f32], what: &str| assert!(rel_l2(got, want) < 1e-6, "{what}: rel err {}", rel_l2(got, want));
        let mut report = |op: &'static str, case: &str, got: &[f32], want: &[f32]| {
            let e = rel_l2(got, want);
            let nd = seen.get(op).map_or(0, |f: &Vec<u32>| got.iter().zip(f).filter(|(a, b)| a.to_bits() != **b).count());
            eprintln!("op {op} {bk} [{case}]: rel err vs CPU {e:.2e}, {nd} of {} differ from the first backend", got.len());
            seen.entry(op).or_insert_with(|| got.iter().map(|x| x.to_bits()).collect());
        };
        let (n, rows) = (2048, 3);
        let (x, w) = (xs(rows * n).iter().map(|v| v * 3.0).collect::<Vec<f32>>(), xs(n + 7)[7..].to_vec());
        let (dx, dw, dout) = (up(gpu, &x), up(gpu, &w), gpu.zeros::<f32>(rows * n).unwrap());
        gpu.rms_norm(dx.addr(), n, dw.addr(), dout.addr(), n, n, rows, 1e-6).unwrap();
        let mut want = vec![0f32; rows * n];
        for (o, r) in want.chunks_mut(n).zip(x.chunks(n)) { ops::rms_norm(r, &w, 1e-6, o) }
        let got = down::<f32>(gpu, &dout);
        close(&got, &want, "rms_norm");
        report("rms_norm", &format!("{n} x {rows} rows"), &got, &want);

        // quant_xq: int8 rows, then scales, as the CPU rounds them.
        let dq = gpu.zeros::<u8>(rows * n * 9 / 8).unwrap();
        gpu.quant_xq(dx.addr(), n, n, rows, dq.addr()).unwrap();
        let q = down::<u8>(gpu, &dq);
        let (mut wq, mut wd) = (vec![], vec![]);
        for b in x.chunks(32) {
            let mx = b.iter().fold(0f32, |m, v| m.max(v.abs()));
            let id = if mx > 0.0 { 127.0 / mx } else { 0.0 };
            wq.extend(b.iter().map(|v| (v * id).round_ties_even() as i8 as u8));
            wd.extend((mx / 127.0).to_le_bytes());
        }
        assert_eq!(q[..rows * n], wq[..], "quant_xq values");
        assert_eq!(q[rows * n..], wd[..], "quant_xq scales");
        // swiglu_q: either g = silu(g) * u, or the bytes of that through quant_xq.
        let du = up(gpu, &xs(rows * n + 3)[3..]);
        let dq2 = gpu.zeros::<u8>(rows * n * 9 / 8).unwrap();
        let (dg, dr) = (up(gpu, &x), up(gpu, &x));
        let r = gpu.swiglu_q(dg.addr(), du.addr(), n, rows, dq2.addr()).unwrap();
        gpu.swiglu(dr.addr(), du.addr(), rows * n).unwrap();
        gpu.quant_xq(dr.addr(), n, n, rows, dq.addr()).unwrap();
        if r == 0 { assert_eq!(down::<f32>(gpu, &dg), down::<f32>(gpu, &dr), "swiglu_q g") }
        else { assert_eq!(down::<u8>(gpu, &dq2), down::<u8>(gpu, &dq), "swiglu_q xq") }

        // l2_norm on vectors of 128, 2 per token, tokens 300 floats apart.
        let (hn, per, stride) = (128, 2, 300);
        let dx = up(gpu, &x[..3 * stride]);
        gpu.l2_norm(dx.addr(), hn, per, stride, 3 * per, 1e-6).unwrap();
        let mut want = x[..3 * stride].to_vec();
        for t in 0..3 { for h in 0..per { ops::l2_norm(&mut want[t * stride + h * hn..][..hn], 1e-6) } }
        let got = down::<f32>(gpu, &dx);
        close(&got, &want, "l2_norm");
        report("l2_norm", "128 x 2 per token, 3 tokens", &got, &want);

        // rope_neox: 3 tokens from position 30000, 2 heads each, 64 of 128 dims rotated.
        let (hd, n_rot, pos) = (128, 64, 30_000);
        let dx = up(gpu, &x[..6 * hd]);
        let step = up(gpu, &[pos as i32, 0]);
        gpu.rope_neox(dx.addr(), hd, 6, 2, n_rot, step.addr(), 1e7).unwrap();
        let mut want = x[..6 * hd].to_vec();
        for (h, v) in want.chunks_mut(hd).enumerate() { ops::rope_neox(v, n_rot, pos + h / 2, 1e7) }
        let got = down::<f32>(gpu, &dx);
        close(&got, &want, "rope_neox");
        report("rope_neox", "hd 128, 64 rotated, pos 30000", &got, &want);
        // rope_mrope: one token, 2 heads, sections [11, 11, 10, 0] of the 32 pairs at positions [t, y, x, z].
        let (mpos, sec) = ([40, 7, 13, 5], [11, 11, 10, 0]);
        let dx = up(gpu, &x[..2 * hd]);
        let step = up(gpu, &mpos.map(|p| [p, 0]).concat());
        gpu.rope_mrope(dx.addr(), hd, 2, 2, n_rot, step.addr(), 1e7, sec).unwrap();
        let mut want = x[..2 * hd].to_vec();
        for v in want.chunks_mut(hd) { ops::rope_mrope(v, n_rot, mpos, sec, 1e7) }
        let got = down::<f32>(gpu, &dx);
        close(&got, &want, "rope_mrope");
        // rope_mrope_segments: an image grid 5 wide, 3 high, after a text token, matches rope_mrope token by token.
        let mut tp: Vec<[i32; 4]> = vec![[39; 4]];
        tp.extend((0..15).map(|k| [40, 40 + k / 5, 40 + k % 5, 0]));
        let segs = rusting_strata::backend::mrope_segments(&tp);
        assert_eq!(segs.len(), 4, "{segs:?}");
        let n = tp.len();
        let dx = up(gpu, &x[..2 * n * hd]);
        let first: Vec<i32> = segs.iter().flat_map(|&(a, ..)| tp[a].map(|p| [p, 0]).concat()).collect();
        let step = up(gpu, &first);
        rusting_strata::backend::rope_mrope_segments(gpu, dx.addr(), hd, 2, &segs, step.addr(), n_rot, 1e7, sec).unwrap();
        let mut want = x[..2 * n * hd].to_vec();
        for (h, v) in want.chunks_mut(hd).enumerate() { ops::rope_mrope(v, n_rot, tp[h / 2], sec, 1e7) }
        let got = down::<f32>(gpu, &dx);
        close(&got, &want, "rope_mrope_segments");
        // rms_norm_rope == rms_norm then rope_neox, from rows 160 floats apart.
        let dx = up(gpu, &x[..6 * 160]);
        let (d1, d2) = (gpu.zeros::<f32>(6 * hd).unwrap(), gpu.zeros::<f32>(6 * hd).unwrap());
        gpu.rms_norm(dx.addr(), 160, dw.addr(), d1.addr(), hd, hd, 6, 1e-6).unwrap();
        gpu.rope_neox(d1.addr(), hd, 6, 2, n_rot, step.addr(), 1e7).unwrap();
        gpu.rms_norm_rope(dx.addr(), 160, dw.addr(), d2.addr(), hd, 6, 1e-6, 2, n_rot, step.addr(), 1e7).unwrap();
        assert_eq!(down::<f32>(gpu, &d2), down::<f32>(gpu, &d1), "rms_norm_rope");
        // rms_norm_rope_kv == rms_norm_rope then kv_store of 3 tokens of 2 heads.
        let dv = up(gpu, &x[6 * hd..12 * hd]);
        let c: Vec<_> = (0..4).map(|_| gpu.zeros::<u16>(gpu.kv_words((pos + 3) * 2 * hd, hd)).unwrap()).collect();
        let d3 = gpu.zeros::<f32>(6 * hd).unwrap();
        gpu.kv_store(d2.addr(), dv.addr(), c[0].addr(), c[1].addr(), 2 * hd, 3, step.addr(), hd).unwrap();
        gpu.rms_norm_rope_kv(dx.addr(), 160, dw.addr(), d3.addr(), hd, 6, 1e-6, 2, n_rot, step.addr(), 1e7, dv.addr(), c[2].addr(), c[3].addr()).unwrap();
        assert_eq!(down::<f32>(gpu, &d3), down::<f32>(gpu, &d1), "rms_norm_rope_kv");
        for i in 0..2 { assert_eq!(down::<u16>(gpu, &c[i + 2]), down::<u16>(gpu, &c[i]), "rms_norm_rope_kv cache {i}"); }
        // rms_norm_rope_qk == rms_norm_rope of 3 tokens of 2 q heads (rows 160 apart), then rms_norm_rope_kv of 1 k head each.
        let dk = up(gpu, &x[12 * hd..15 * hd]);
        let (d4, d5, d6, d7) = (gpu.zeros::<f32>(6 * hd).unwrap(), gpu.zeros::<f32>(3 * hd).unwrap(), gpu.zeros::<f32>(6 * hd).unwrap(), gpu.zeros::<f32>(3 * hd).unwrap());
        let c2: Vec<_> = (0..4).map(|_| gpu.zeros::<u16>(gpu.kv_words((pos + 3) * hd, hd)).unwrap()).collect();
        gpu.rms_norm_rope(dx.addr(), 160, dw.addr(), d4.addr(), hd, 6, 1e-6, 2, n_rot, step.addr(), 1e7).unwrap();
        gpu.rms_norm_rope_kv(dk.addr(), hd, dw.addr(), d5.addr(), hd, 3, 1e-6, 1, n_rot, step.addr(), 1e7, dv.addr(), c2[0].addr(), c2[1].addr()).unwrap();
        gpu.rms_norm_rope_qk(dx.addr(), 160, dw.addr(), d6.addr(), 6, 2, dk.addr(), dw.addr(), d7.addr(), 3, 1, hd, 1e-6, n_rot, step.addr(), 1e7,
                             dv.addr(), c2[2].addr(), c2[3].addr()).unwrap();
        assert_eq!(down::<f32>(gpu, &d6), down::<f32>(gpu, &d4), "rms_norm_rope_qk q");
        assert_eq!(down::<f32>(gpu, &d7), down::<f32>(gpu, &d5), "rms_norm_rope_qk k");
        for i in 0..2 { assert_eq!(down::<u16>(gpu, &c2[i + 2]), down::<u16>(gpu, &c2[i]), "rms_norm_rope_qk cache {i}"); }

        // norm_gate over 4 heads of 128.
        let z = xs(4 * hn + 3)[3..].to_vec();
        let (dx, dz) = (up(gpu, &x[..4 * hn]), up(gpu, &z));
        gpu.norm_gate(dx.addr(), dw.addr(), dz.addr(), hn, 4, 1e-6).unwrap();
        let mut want = vec![0f32; 4 * hn];
        for h in 0..4 {
            ops::rms_norm(&x[h * hn..][..hn], &w[..hn], 1e-6, &mut want[h * hn..][..hn]);
            for i in h * hn..(h + 1) * hn { want[i] *= ops::silu(z[i]) }
        }
        let got = down::<f32>(gpu, &dx);
        close(&got, &want, "norm_gate");
        report("norm_gate", "4 heads of 128", &got, &want);

        // ssm_gates on 3 tokens of 5 heads, with g reaching the softplus cutoff.
        let (nv, nt) = (5, 3);
        let (beta, g): (Vec<f32>, Vec<f32>) = (x[..nv * nt].to_vec(), x[100..100 + nv * nt].iter().map(|v| v * 30.0).collect());
        let (dt, a) = (xs(nv + 1)[1..].to_vec(), xs(nv + 2)[2..].to_vec());
        let (db, dg, ddt, da) = (up(gpu, &beta), up(gpu, &g), up(gpu, &dt), up(gpu, &a));
        gpu.ssm_gates(db.addr(), dg.addr(), ddt.addr(), da.addr(), nv * nt, nv).unwrap();
        let wb: Vec<f32> = beta.iter().map(|&b| ops::sigmoid(b)).collect();
        let gb = down::<f32>(gpu, &db);
        close(&gb, &wb, "ssm_gates beta");
        report("ssm_gates", "beta, 3 tokens of 5 heads", &gb, &wb);
        let want: Vec<f32> = g.iter().enumerate().map(|(i, &g)| ops::softplus(g + dt[i % nv]) * a[i % nv]).collect();
        let gg = down::<f32>(gpu, &dg);
        close(&gg, &want, "ssm_gates g");
        report("ssm_gates_g", "g, 3 tokens of 5 heads", &gg, &want);

        // conv_silu: 300 channels, kernel 4, two steps so the state shifts.
        let (ch, kw) = (300, 4);
        let (cw, st0) = (xs(ch * kw + 5)[5..].to_vec(), xs((kw - 1) * ch + 9)[9..].to_vec());
        let (dcw, dst, dy) = (up(gpu, &cw), up(gpu, &st0), gpu.zeros::<f32>(ch).unwrap());
        let mut st = st0.clone();
        for s in 0..2 {
            let qkv = x[s * ch..][..ch].to_vec();
            let dq = up(gpu, &qkv);
            gpu.conv_silu(dq.addr(), dst.addr(), dcw.addr(), dy.addr(), ch, kw, 0, 0.0).unwrap();
            let want: Vec<f32> = (0..ch).map(|c| {
                let acc = (0..kw - 1).map(|k| st[k * ch + c] * cw[c * kw + k]).sum::<f32>() + qkv[c] * cw[c * kw + kw - 1];
                ops::silu(acc)
            }).collect();
            st.drain(..ch);
            st.extend(&qkv);
            let gy = down::<f32>(gpu, &dy);
            let gs = down::<f32>(gpu, &dst);
            close(&gy, &want, "conv_silu y");
            close(&gs, &st, "conv_silu state");
            if s == 0 {
                report("conv", "ch 300 kw 4, 2 steps", &gy, &want);
                report("conv_state", "ch 300 kw 4, 2 steps", &gs, &st);
            }
        }
    }
}

#[test]
fn argmax_rows_matches_ops_argmax() {
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let n = 248_320;
        // Row 0 generic, row 1 a tie (first index wins), row 2 the maximum in the last element, row 3 all -inf but one.
        let mut x: Vec<f32> = (0..4).flat_map(|r| xs(n + r).into_iter().skip(r)).collect();
        x[n + 1000] = 9.0; x[n + 200_000] = 9.0;
        x[3 * n - 1] = 5.0;
        x[3 * n..].fill(f32::NEG_INFINITY); x[3 * n + 77] = -1.0;
        let dx = up(gpu, &x);
        let dout = gpu.zeros::<i32>(4).unwrap();
        gpu.argmax_rows(dx.addr(), n, 4, dout.addr()).unwrap();
        let got = down::<i32>(gpu, &dout);
        let want: Vec<i32> = x.chunks(n).map(|r| rusting_strata::ops::argmax(r) as i32).collect();
        assert_eq!(got, want);
        assert_eq!(want[1..], [1000, n as i32 - 1, 77]);
    }
}

#[test]
fn router_topk_matches_ops_top_k() {
    let mut first: Option<(Vec<i32>, Vec<u32>)> = None;
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let (n, k, t) = (256, 8, 3);
        // Token 1 has a tie between experts 7 and 200 (lower index first), token 2 a tie at the k-th place.
        let mut x: Vec<f32> = xs(n * t).iter().map(|v| v * 4.0).collect();
        x[n + 7] = 9.0; x[n + 200] = 9.0;
        x[2 * n + 30] = 5.0; x[2 * n + 31] = 5.0; x[2 * n + 255] = 5.0;
        let dx = up(gpu, &x);
        let (dids, dw) = (gpu.zeros::<i32>(k * t).unwrap(), gpu.zeros::<f32>(k * t).unwrap());
        gpu.router_topk(dx.addr(), n, k, 2.5, dids.addr(), dw.addr(), t, false).unwrap();
        let (ids, w) = (down::<i32>(gpu, &dids), down::<f32>(gpu, &dw));
        for r in 0..t {
            let mut p = x[r * n..(r + 1) * n].to_vec();
            rusting_strata::ops::softmax(&mut p);
            let want = rusting_strata::ops::top_k(&p, k);
            assert_eq!(ids[r * k..(r + 1) * k].iter().map(|&i| i as usize).collect::<Vec<_>>(), want, "token {r}");
            let s: f32 = want.iter().map(|&i| p[i]).sum();
            for (j, &i) in want.iter().enumerate() { assert!((w[r * k + j] - p[i] / s * 2.5).abs() < 1e-5, "token {r} {j}"); }
        }
        assert_eq!(ids[k..k + 2], [7, 200]);
        let bits = (ids, w.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        // Measurement only (M2-T7): max |weight - CPU| and differing bits from the first backend.
        let mut wmax = 0f32;
        for r in 0..t {
            let mut p = x[r * n..(r + 1) * n].to_vec();
            rusting_strata::ops::softmax(&mut p);
            let want = rusting_strata::ops::top_k(&p, k);
            let s: f32 = want.iter().map(|&i| p[i]).sum();
            for (j, &i) in want.iter().enumerate() { wmax = wmax.max((w[r * k + j] - p[i] / s * 2.5).abs()); }
        }
        let nd = first.as_ref().map_or(0, |f: &(Vec<i32>, Vec<u32>)| f.1.iter().zip(&bits.1).filter(|(a, b)| a != b).count());
        eprintln!("op router_topk {bk} [n {n} k {k} t {t}]: max abs {wmax:.2e}, {nd} of {} differ from the first backend", bits.1.len());
        // HIP's expf is ROCm's, not the same bits: the ids and the CPU check above only.
        match &first { None => first = Some(bits), Some(f) => assert!(bk == "hip" || *f == bits, "{bk} differs from the first backend") }
    }
}

/// Decode combine with an always-on shared expert (`sg` null) and more than one token: advancing the null gate pointer
/// by a token index made CUDA read address 4 for token 1.
#[test]
fn moe_combine_ungated_shared_multitoken() {
    let (k, n, t) = (3usize, 128usize, 3usize);
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let x0 = xs(t * n);
        let (ye, sh, wh) = (xs(t * k * n), xs(t * n), xs(t * k));
        let dx = up(gpu, &x0);
        let (dye, dsh, dwh) = (up(gpu, &ye), up(gpu, &sh), up(gpu, &wh));
        let slots = up(gpu, &[0i32, 1, 2, 0, 1, 2, 0, 1, 2]);
        let step = up(gpu, &[0i32, 1]);
        gpu.moe_combine(dx.addr(), dye.addr(), dwh.addr(), k, dsh.addr(), 0, 0, 0, step.addr(), slots.addr(), n, t).unwrap();
        let got = down::<f32>(gpu, &dx);
        for tk in 0..t {
            for i in 0..n {
                let mut want = x0[tk * n + i] + sh[tk * n + i];
                for j in 0..k { want += wh[tk * k + j] * ye[(tk * k + j) * n + i]; }
                assert!((got[tk * n + i] - want).abs() < 1e-5, "{bk} token {tk} {i}: {} vs {want}", got[tk * n + i]);
            }
        }
    }
}

/// The CPU expert round trip: moe_route, a host thread answering through the mailbox, moe_combine. On
/// Vulkan an unanswered request then ends in an error, not a hang (CUDA traps, which kills the context).
#[test]
fn moe_mailbox_round_trip() {
    use rusting_strata::cpu_worker::{DONE, IDS, Mailbox, NTOK, REQ, SKIP};
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let (k, n, t) = (4, 300, 2);
        let lay = Mailbox::new(k, n);
        // Router logits of 4 experts that route token 0 to experts 0, 1, 2, 3 and token 1 to 3, 2, 1, 0.
        let logits = [4f32, 3.0, 2.0, 1.0, 1.0, 2.0, 3.0, 4.0];
        let ids = [0, 1, 2, 3, 3, 2, 1, 0];
        let table = [5, -1, 2, -1];
        let wts: Vec<f32> = logits.chunks(k).zip(ids.chunks(k)).flat_map(|(l, id)| {
            let mut p = l.to_vec();
            rusting_strata::ops::softmax(&mut p);
            id.iter().map(move |&i| p[i as usize]).collect::<Vec<_>>()
        }).collect();
        let (h, ye, sh, sg, x0) = (xs(n * t), xs(k * t * n), xs(n * t), [0.3f32, -0.7], xs(n * t));
        let (dlog, dtable, dh, dye, dsh, dsg, dx) = (up(gpu, &logits), up(gpu, &table), up(gpu, &h), up(gpu, &ye), up(gpu, &sh), up(gpu, &sg), up(gpu, &x0));
        let (dids, slots) = (gpu.zeros::<i32>(k * t).unwrap(), gpu.zeros::<i32>(k * t).unwrap());
        let (dwts, wh) = (gpu.zeros::<f32>(k * t).unwrap(), gpu.zeros::<f32>(k * t).unwrap());
        let (mb, host) = gpu.host_mailbox(lay.stride()).unwrap();
        let step = gpu.zeros::<i32>(2).unwrap();
        let hp = host as usize;
        let at = move |o: usize| (hp + 4 * o) as *mut u32;
        // The CPU side: each missed expert's output is its weight times h.
        let answer = |seq: u32| {
            let t0 = std::time::Instant::now();
            while unsafe { at(REQ).read_volatile() } != seq { assert!(t0.elapsed().as_secs() < 10, "no request"); std::hint::spin_loop(); }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            let rd = |o: usize| unsafe { at(o).read_volatile() };
            assert_eq!(rd(NTOK) as usize, t);
            for tk in 0..t {
                let mut y = vec![0f32; n];
                for j in tk * k..(tk + 1) * k {
                    assert_eq!(rd(IDS + j) as i32, ids[j]);
                    assert_eq!(rd(IDS + 2 * k * t + j) as i32, table[ids[j] as usize]);
                    if (rd(IDS + 2 * k * t + j) as i32) < 0 {
                        let wj = f32::from_bits(rd(IDS + k * t + j));
                        for i in 0..n { y[i] += wj * f32::from_bits(rd(lay.h() + tk * n + i)); }
                    }
                }
                for i in 0..n { unsafe { at(lay.y() + tk * n + i).write_volatile(y[i].to_bits()) } }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            unsafe { at(DONE).write_volatile(seq) };
        };
        // Match the model's handoff policy. A polling combine cannot reliably see
        // the worker's writes on non-coherent integrated Vulkan devices.
        let explicit = gpu.moe_explicit_handoff();
        let waiter = if explicit { gpu.signal_waiter() } else { None };
        let sig_seq = std::sync::atomic::AtomicU32::new(0);
        let sig_val = std::sync::Mutex::new(None);
        let ops = |step: &rusting_strata::backend::Buf, s: u32| {
            gpu.moe_route(dlog.addr(), 4, k, 0.0, dtable.addr(), dids.addr(), dwts.addr(), slots.addr(), wh.addr(), dh.addr(), mb.addr(), n, lay.h(), step.addr(), t, 0, false, 0, 0)?;
            if explicit {
                let sig = gpu.kick_signal()?;
                *sig_val.lock().unwrap() = sig;
                sig_seq.store(s, std::sync::atomic::Ordering::Release);
            }
            let combine_mb = if explicit { 0 } else { mb.addr() };
            gpu.moe_combine(dx.addr(), dye.addr(), wh.addr(), k, dsh.addr(), dsg.addr(), combine_mb, lay.y(), step.addr(), slots.addr(), n, t)?;
            gpu.sync()
        };
        // Rounds with new activations: stale mailbox reads would show.
        let mut want = x0.clone();
        for seq in 1..4 {
            let hs: Vec<f32> = h.iter().map(|v| v * seq as f32).collect();
            gpu.put(&hs, &dh, 0).unwrap();
            gpu.put(&[0i32, seq], &step, 0).unwrap();
            std::thread::scope(|s| {
                s.spawn(|| {
                    if let Some(w) = &waiter {
                        while sig_seq.load(std::sync::atomic::Ordering::Acquire) != seq as u32 {
                            std::hint::spin_loop();
                        }
                        w(sig_val.lock().unwrap().take().unwrap()).unwrap();
                    }
                    answer(seq as u32);
                });
                ops(&step, seq as u32).unwrap();
            });
            if explicit {
                assert_eq!(unsafe { at(DONE).read_volatile() }, seq as u32);
                let cpu: Vec<f32> = (0..n * t).map(|i| f32::from_bits(unsafe { at(lay.y() + i).read_volatile() })).collect();
                let y = up(gpu, &cpu);
                gpu.add(dx.addr(), y.addr(), n * t).unwrap();
                gpu.sync().unwrap();
                assert!(!gpu.stalled());
            }
            let got = down::<f32>(gpu, &dx);
            let (gi, gs, gw) = (down::<i32>(gpu, &dids), down::<i32>(gpu, &slots), down::<f32>(gpu, &wh));
            for j in 0..k * t {
                assert_eq!((gi[j], gs[j]), (ids[j], table[ids[j] as usize]), "routing {j}");
                assert!((gw[j] - if gs[j] >= 0 { wts[j] } else { 0.0 }).abs() < 1e-6, "hit weight {j}");
            }
            for tk in 0..t {
                for i in 0..n {
                    want[tk * n + i] += sh[tk * n + i] / (1.0 + (-sg[tk]).exp());
                    for j in tk * k..(tk + 1) * k {
                        want[tk * n + i] += wts[j] * if table[ids[j] as usize] >= 0 { ye[j * n + i] } else { hs[tk * n + i] };
                    }
                    assert!((got[tk * n + i] - want[tk * n + i]).abs() < 1e-4, "round {seq} token {tk} {i}: {} vs {}", got[tk * n + i], want[tk * n + i]);
                }
            }
        }
        // A round with no miss raises only the skip flag on CUDA, HIP and Vulkan.
        gpu.put(&[5i32, 1, 2, 3], &dtable, 0).unwrap();
        gpu.put(&[0i32, 4], &step, 0).unwrap();
        ops(&step, 4).unwrap();
        let want = (4, 3);
        assert_eq!(unsafe { (at(SKIP).read_volatile(), at(REQ).read_volatile()) }, want);
        gpu.put(&table, &dtable, 0).unwrap();
        // #34 R2: `mb = 0` (a fully resident cache) still routes, and writes no mailbox word, even with missed
        // experts in the table: the combine must not wait for a CPU part that does not exist.
        {
            let before = unsafe { (at(SKIP).read_volatile(), at(REQ).read_volatile()) };
            gpu.put(&[0i32, 6], &step, 0).unwrap();
            gpu.moe_route(dlog.addr(), 4, k, 0.0, dtable.addr(), dids.addr(), dwts.addr(), slots.addr(), wh.addr(), dh.addr(), 0, n, lay.h(), step.addr(), t, 0, false, 0, 0).unwrap();
            gpu.moe_combine(dx.addr(), dye.addr(), wh.addr(), k, dsh.addr(), dsg.addr(), 0, lay.y(), step.addr(), slots.addr(), n, t).unwrap();
            gpu.sync().unwrap();
            let (gi, gs) = (down::<i32>(gpu, &dids), down::<i32>(gpu, &slots));
            for j in 0..k * t { assert_eq!((gi[j], gs[j]), (ids[j], table[ids[j] as usize]), "null-mailbox routing {j}"); }
            assert_eq!(unsafe { (at(SKIP).read_volatile(), at(REQ).read_volatile()) }, before, "mb = 0 must not write the mailbox");
        }
        if bk == "vulkan" {
            // Unanswered: with conditional rendering the combine adds nothing, the rest of the submission (the add) is
            // skipped and stalled() tells the caller; without it the wait is an error.
            let before = down::<f32>(gpu, &dx);
            gpu.put(&[0i32, 5], &step, 0).unwrap();
            let t0 = std::time::Instant::now();
            let r = (|| {
                gpu.moe_route(dlog.addr(), 4, k, 0.0, dtable.addr(), dids.addr(), dwts.addr(), slots.addr(), wh.addr(), dh.addr(), mb.addr(), n, lay.h(), step.addr(), t, 0, false, 0, 0)?;
                gpu.moe_combine(dx.addr(), dye.addr(), wh.addr(), k, dsh.addr(), dsg.addr(), mb.addr(), lay.y(), step.addr(), slots.addr(), n, t)?;
                gpu.add(dx.addr(), dx.addr(), n)?;
                gpu.sync()
            })();
            eprintln!("unanswered: {r:?} after {:.2} s", t0.elapsed().as_secs_f64());
            match r {
                Ok(()) => {
                    assert!(gpu.stalled(), "an unanswered combine must report a stall");
                    assert!(!gpu.stalled(), "stalled() clears the flag");
                    assert_eq!(down::<f32>(gpu, &dx), before, "a combine that gave up and the ops after it must not run");
                }
                Err(e) => assert!(format!("{e}").contains("did not answer"), "{e}"),
            }
            // The next submission runs normally.
            gpu.add(dx.addr(), dx.addr(), n).unwrap();
            gpu.sync().unwrap();
            assert!(!gpu.stalled());
            assert_eq!(down::<f32>(gpu, &dx), before.iter().enumerate().map(|(i, v)| if i < n { v + v } else { *v }).collect::<Vec<_>>());
        }
    }
}

/// Stress test for explicit Vulkan MoE mailbox handoff: 10,000 consecutive sequence-dependent
/// round trips across 64-byte (`nonCoherentAtomSize`) cache-line boundaries.
#[test]
#[ignore]
fn moe_mailbox_stress_10k() {
    use rusting_strata::cpu_worker::{DONE, IDS, Mailbox, NTOK};
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        if !gpu.moe_explicit_handoff() { continue; }
        let waiter = gpu.signal_waiter().expect("explicit handoff requires signal_waiter");
        let (k, n, t) = (4, 300, 2);
        let lay = Mailbox::new(k, n);
        let logits = [4f32, 3.0, 2.0, 1.0, 1.0, 2.0, 3.0, 4.0];
        let ids = [0, 1, 2, 3, 3, 2, 1, 0];
        let table = [5, -1, 2, -1];
        let wts: Vec<f32> = logits.chunks(k).zip(ids.chunks(k)).flat_map(|(l, id)| {
            let mut p = l.to_vec();
            rusting_strata::ops::softmax(&mut p);
            id.iter().map(move |&i| p[i as usize]).collect::<Vec<_>>()
        }).collect();
        let h: Vec<f32> = (0..n * t).map(|i| ((i % 31) as f32 - 15.0) * 0.05).collect();
        let (dlog, dtable, dh, dye, dsh, dsg, dx) = (
            up(gpu, &logits), up(gpu, &table), up(gpu, &h),
            gpu.zeros::<f32>(k * t * n).unwrap(), gpu.zeros::<f32>(n * t).unwrap(),
            gpu.zeros::<f32>(2).unwrap(), gpu.zeros::<f32>(n * t).unwrap(),
        );
        let (dids, slots) = (gpu.zeros::<i32>(k * t).unwrap(), gpu.zeros::<i32>(k * t).unwrap());
        let (dwts, wh) = (gpu.zeros::<f32>(k * t).unwrap(), gpu.zeros::<f32>(k * t).unwrap());
        let (mb, host) = gpu.host_mailbox(lay.stride()).unwrap();
        let step = gpu.zeros::<i32>(2).unwrap();
        let y_dev = gpu.zeros::<f32>(n * t).unwrap();
        let hp = host as usize;
        let at = move |o: usize| (hp + 4 * o) as *mut u32;
        let mut cpu_y = vec![0f32; n * t];
        let mut want = vec![0f32; n * t];
        let sig_seq = std::sync::atomic::AtomicU32::new(0);
        let sig_val = std::sync::Mutex::new(None);
        for seq in 1u32..=10_000 {
            let scale = ((seq % 97) + 1) as f32 * 0.01;
            let hs: Vec<f32> = h.iter().map(|&v| v * scale).collect();
            gpu.put(&hs, &dh, 0).unwrap();
            gpu.put(&[0i32, seq as i32], &step, 0).unwrap();
            std::thread::scope(|s| {
                s.spawn(|| {
                    while sig_seq.load(std::sync::atomic::Ordering::Acquire) != seq {
                        std::hint::spin_loop();
                    }
                    waiter(sig_val.lock().unwrap().take().unwrap()).unwrap();
                    let rd = |o: usize| unsafe { at(o).read_volatile() };
                    assert_eq!(rd(NTOK) as usize, t);
                    for tk in 0..t {
                        let dst = &mut cpu_y[tk * n..(tk + 1) * n];
                        dst.fill(0.0);
                        for j in tk * k..(tk + 1) * k {
                            if (rd(IDS + 2 * k * t + j) as i32) < 0 {
                                let wj = f32::from_bits(rd(IDS + k * t + j));
                                for i in 0..n { dst[i] += wj * f32::from_bits(rd(lay.h() + tk * n + i)); }
                            }
                        }
                    }
                });
                gpu.moe_route(dlog.addr(), 4, k, 0.0, dtable.addr(), dids.addr(), dwts.addr(), slots.addr(), wh.addr(), dh.addr(), mb.addr(), n, lay.h(), step.addr(), t, 0, false, 0, 0).unwrap();
                let sig = gpu.kick_signal().unwrap();
                *sig_val.lock().unwrap() = sig;
                sig_seq.store(seq, std::sync::atomic::Ordering::Release);
                gpu.moe_combine(dx.addr(), dye.addr(), wh.addr(), k, dsh.addr(), dsg.addr(), 0, lay.y(), step.addr(), slots.addr(), n, t).unwrap();
                gpu.sync().unwrap();
            });
            gpu.put(&cpu_y, &y_dev, 0).unwrap();
            gpu.add(dx.addr(), y_dev.addr(), n * t).unwrap();
            gpu.sync().unwrap();
            for tk in 0..t {
                for i in 0..n {
                    for j in tk * k..(tk + 1) * k {
                        if table[ids[j] as usize] < 0 { want[tk * n + i] += wts[j] * hs[tk * n + i]; }
                    }
                }
            }
            if seq % 250 == 0 || seq == 10_000 {
                let got = down::<f32>(gpu, &dx);
                for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
                    assert!((g - w).abs() < 1e-3, "{bk} seq {seq} idx {idx}: {g} vs {w}");
                }
                let _ = unsafe { at(DONE).read_volatile() };
                gpu.put(&vec![0f32; n * t], &dx, 0).unwrap();
                want.fill(0.0);
            }
        }
        eprintln!("{bk}: 10,000 mailbox round trips passed");
    }
}

/// Decode attention time per call for the model's shape (16 query heads, 2 KV heads, head_dim 256), both kernels.
#[test]
#[ignore]
fn attn_decode_bandwidth() {
    for (bk, gpu) in common::backends_except(&["vulkan"]) {
        let gpu = &*gpu;
        eprintln!("backend {bk}");
        let (nh, nkv, hd) = (16, 2, 256);
        for n_pos in [1024, 2048, 4096, 16384, 32768] {
            let n = n_pos * nkv * hd;
            let h16: Vec<u16> = xs(n).iter().map(|x| half::f16::from_f32(*x).to_bits()).collect();
            let (dk, dv) = (up(gpu, &h16), up(gpu, &h16));
            for nt in [1, 2] {
                let (dq, dg) = (up(gpu, &xs(nt * nh * hd)), up(gpu, &xs(nt * nh * 2 * hd)));
                let steps: Vec<i32> = (0..nt).flat_map(|i| [(n_pos - nt + i) as i32, 0]).collect();
                let ds = up(gpu, &steps);
                let (dout, part) = (gpu.zeros::<f32>(nt * nh * hd).unwrap(), gpu.zeros::<f32>(nt * nh * ATT_SPLITS * (hd + 2)).unwrap());
                for gq_min in [i32::MAX, 0] {
                    let run = || gpu.attn_decode_gq(dq.addr(), dk.addr(), dv.addr(), dg.addr(), dout.addr(), part.addr(), ds.addr(),
                                                    nh, nkv, hd, 0.0625, gq_min, nt, 0, 0).unwrap();
                    let t0 = std::time::Instant::now();  // warm up long enough for the clocks to rise
                    while t0.elapsed().as_millis() < 300 { run(); gpu.sync().unwrap(); }
                    let t0 = std::time::Instant::now();
                    for _ in 0..200 { run(); }
                    gpu.sync().unwrap();
                    let s = t0.elapsed().as_secs_f64() / 200.0;
                    eprintln!("pos {n_pos:6} nt {nt} {}: {:7.1} us  {:5.0} GB/s", if gq_min == 0 { "gqa" } else { "g1 " }, s * 1e6, (2 * n * 2) as f64 / s / 1e9);
                }
            }
        }
    }
}


/// Random rows of `ty` with finite, non-degenerate block fields. Payload/code bytes stay random; every scale field
/// the CPU dequantizer reads is overwritten at its offset with a value in `[0.01, 0.02)` (`m` / `dmin` as noted):
///
/// | type | block | scale fields (byte offsets) |
/// | --- | --- | --- |
/// | F32 | 4 | one f32 value per element |
/// | F16 | 2 | one f16 value per element |
/// | BF16 | 2 | one bf16 value per element |
/// | Q2_0 | 18 | `d` f16 @0 |
/// | TQ1_0 | 54 | `d` f16 @52 |
/// | TQ2_0 | 66 | `d` f16 @64 |
/// | PTQ1_0 | 28 | `d` f16 @26 |
/// | TQ2_T | 34 | `d` f16 @0 |
/// | TQK6 | 26 | `d` f16 @0 |
/// | TQK7 | 30 | `d` f16 @0 |
/// | Q4_0 | 18 | `d` f16 @0 |
/// | Q5_0 | 22 | `d` f16 @0 |
/// | Q8_0 | 34 | `d` f16 @0 |
/// | Q4_1 | 20 | `d` f16 @0, `m` f16 @2 (`[-0.15, 0.05)`) |
/// | Q5_1 | 24 | `d` f16 @0, `m` f16 @2 (`[-0.15, 0.05)`) |
/// | Q2_K | 84 | `d` f16 @80, `dmin` f16 @82 (16 4-bit scale pairs @0 random) |
/// | Q3_K | 110 | `d` f16 @108 (6-bit scales @96 random) |
/// | Q4_K | 144 | `d` f16 @0, `dmin` f16 @2 (6 4-bit scale pairs @4 random) |
/// | Q5_K | 176 | `d` f16 @0, `dmin` f16 @2 (6 4-bit scale pairs @4 random) |
/// | Q6_K | 210 | `d` f16 @208 (8-bit scales @192 random) |
/// | IQ1_S | 50 | `d` f16 @0 |
/// | IQ1_M | 56 | `d` bits split over the top nibbles of the four u16 scale words @48..56 |
/// | IQ2_XXS | 66 | `d` f16 @0 |
/// | IQ2_XS | 74 | `d` f16 @0 |
/// | IQ2_S | 82 | `d` f16 @0 |
/// | IQ3_XXS | 98 | `d` f16 @0 |
/// | IQ3_S | 110 | `d` f16 @0 |
/// | IQ4_XS | 136 | `d` f16 @0 |
/// | IQ4_NL | 18 | `d` f16 @0 |
/// | MXFP4 | 17 | E8M0 scale @0, exponents -6 to 2 |
/// | MXFP8 | 33 | E8M0 scale @0, exponents -10 to -6 (E4M3 values up to 448) |
///
/// Every produced f32 is asserted finite, so a NaN/inf scale cannot mask a kernel bug later.
fn random_tensor(ty: GgmlType, rows: usize, cols: usize, seed: u32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(2654435761) | 1;
    let mut rnd = move || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s };
    let scale = |rnd: &mut dyn FnMut() -> u32| half::f16::from_f32(0.01 + (rnd() % 100) as f32 * 1e-4).to_le_bytes();
    let data: Vec<u8> = match ty {
        GgmlType::F32 => (0..rows * cols).flat_map(|_| ((rnd() % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()).collect(),
        GgmlType::F16 => (0..rows * cols).flat_map(|_| half::f16::from_f32((rnd() % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()).collect(),
        GgmlType::BF16 => (0..rows * cols).flat_map(|_| half::bf16::from_f32((rnd() % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()).collect(),
        GgmlType::F8E4M3 => (0..rows * cols).map(|_| ((0x28 + (rnd() % 24)) as u8) | (((rnd() & 1) as u8) << 7)).collect(),
        _ => {
            let (bb, n) = (ty.block_bytes(), rows * (cols / ty.block_elems()));
            (0..n).flat_map(|_| {
                let mut b: Vec<u8> = (0..bb).map(|_| rnd() as u8).collect();
                match ty {
                    GgmlType::Q2K => { b[80..82].copy_from_slice(&scale(&mut rnd)); b[82..84].copy_from_slice(&scale(&mut rnd)); }
                    GgmlType::Q3K => b[108..110].copy_from_slice(&scale(&mut rnd)),
                    GgmlType::Q4K | GgmlType::Q5K => { b[0..2].copy_from_slice(&scale(&mut rnd)); b[2..4].copy_from_slice(&scale(&mut rnd)); }
                    GgmlType::Q6K => b[208..210].copy_from_slice(&scale(&mut rnd)),
                    GgmlType::TQ1_0 => b[52..54].copy_from_slice(&scale(&mut rnd)),
                    GgmlType::TQ2_0 => b[64..66].copy_from_slice(&scale(&mut rnd)),
                    GgmlType::PTQ1_0 => b[26..28].copy_from_slice(&scale(&mut rnd)),
                    GgmlType::Q4_1 | GgmlType::Q5_1 => {
                        b[0..2].copy_from_slice(&scale(&mut rnd));
                        b[2..4].copy_from_slice(&half::f16::from_f32(-0.15 + (rnd() % 100) as f32 * 2e-3).to_le_bytes());
                    }
                    GgmlType::IQ1M => {
                        // d is composed from the top nibbles of the four u16 scale words at 48..56 (src/quant/mod.rs:201).
                        let d = half::f16::from_f32(0.01 + (rnd() % 100) as f32 * 1e-4).to_bits();
                        for i in 0..4 {
                            let o = 48 + 2 * i;
                            let w = (u16::from_le_bytes([b[o], b[o + 1]]) & 0x0FFF) | (((d >> (4 * i)) & 0xF) << 12);
                            b[o..o + 2].copy_from_slice(&w.to_le_bytes());
                        }
                    }
                    // Four UE4M3 scales, exponents 3 to 4 (about 0.004 to 0.015).
                    GgmlType::NVFP4 => for v in &mut b[..4] { *v = 0x18 + (rnd() % 16) as u8; },
                    // One E8M0 scale, 2^-6 to 2^2 (bias 127).
                    GgmlType::MXFP4 => b[0] = 121 + (rnd() % 9) as u8,
                    // One E8M0 scale, 2^-10 to 2^-6, for E4M3 values up to 448.
                    GgmlType::MXFP8 => b[0] = 117 + (rnd() % 5) as u8,
                    _ => b[0..2].copy_from_slice(&scale(&mut rnd)),
                }
                b
            }).collect()
        }
    };
    let mut values = vec![0f32; rows * cols];
    rusting_strata::quant::dequant_row(ty, &data, &mut values);
    assert!(values.iter().all(|v| v.is_finite()), "{}: random block produced a non-finite value", ty.name());
    data
}

/// The int8 prompt GEMM of a dense matrix and of an expert tile list (where `gemmi_r` runs, tiles of 128 positions x 128 rows) gives the
/// same bits as the same positions in calls of at most 32, which take the kernel for few workgroups (`gemmi_s_16`, `gemmis_*`): every int8
/// type, partial tiles of positions and rows, a K step count that is not a multiple of a super-block's, strides past the row, x rows picked
/// by a list, the products with silu and the sums into y.
#[test]
fn int8_gemm_tiles_match_short_calls_bit_for_bit() {
    for (bk, _) in common::backends() {
        let vk = (bk == "vulkan").then(|| common::vk_new().unwrap());
        let hip = (bk == "hip").then(|| rusting_strata::hip::Gpu::new(0).unwrap());
        let gpu: &dyn Backend = match (&vk, &hip) { (Some(g), _) => g, (_, Some(g)) => g, _ => continue };
        for (i, ty) in all_types().into_iter().enumerate() {
            if !ty.gpu(bk) || !gpu.mmq(ty) { continue; }
            for (rows, cols, m) in [(1000, 512, 1001), (4160, 1280, 300)] {
                let data = random_tensor(ty, rows, cols, 11 + i as u32);
                let t = Tensor { ty, cols, rows, data: &data, scale: 0.5 };
                let (xs_, ys) = (cols + 4, rows + 4);
                let w = gpu.upload(&t).unwrap();
                let xv = xs(m * xs_);
                let (x, y0) = (up(gpu, &xv), xs(m * ys));
                let bad = |got: &[f32], want: &[f32]| got.iter().zip(want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                let short = |x: &rusting_strata::backend::Buf, y: &rusting_strata::backend::Buf, act: i32| for c in (0..m).step_by(32) {
                    gpu.gemm_dense(&w, 32.min(m - c), x.addr() + (4 * c * xs_) as u64, xs_, y.addr() + (4 * c * ys) as u64, ys, act).unwrap();
                };
                let (y, yr) = (up(gpu, &y0), up(gpu, &y0));
                gpu.gemm_dense(&w, m, x.addr(), xs_, y.addr(), ys, 0).unwrap();
                short(&x, &yr, 0);
                let want = down::<f32>(gpu, &yr);
                assert!(want.iter().all(|v| v.is_finite()) && want[..rows].iter().any(|v| *v != 0.0), "{}: reference", ty.name());
                assert_eq!(bad(&down::<f32>(gpu, &y), &want), 0, "{bk} {} {rows} x {cols}, {m} positions, dense", ty.name());
                // Tiles of 128, 33, 32, 1 and 100 positions, and the rest in full ones; position i reads x row (7 i) % m.
                let xrow: Vec<i32> = (0..m).map(|i| (i * 7 % m) as i32).collect();
                let (mut tiles, mut at) = (vec![], 0u64);
                for c in [128u64, 33, 32, 1, 100].into_iter().chain(std::iter::repeat(128)) {
                    let c = c.min(m as u64 - at);
                    if c == 0 { break; }
                    tiles.extend([w.ptr, at | c << 32]);
                    at += c;
                }
                let picked: Vec<f32> = xrow.iter().flat_map(|&r| xv[r as usize * xs_..][..xs_].to_vec()).collect();
                let (dtl, dr, xp) = (up(gpu, &tiles), up(gpu, &xrow), up(gpu, &picked));
                let u = gpu.upload(&Tensor { ty, cols, rows, data: &data, scale: 1.0 }).unwrap();  // `gemm` applies no weight scale
                for act in 0..3 {
                    let (y, yr) = (up(gpu, &y0), up(gpu, &y0));
                    gpu.gemm(ty, rows, cols, dtl.addr(), tiles.len() / 2, x.addr(), xs_, m, dr.addr(), y.addr(), ys, act).unwrap();
                    for c in (0..m).step_by(32) {
                        gpu.gemm_dense(&u, 32.min(m - c), xp.addr() + (4 * c * xs_) as u64, xs_, yr.addr() + (4 * c * ys) as u64, ys, act).unwrap();
                    }
                    assert_eq!(bad(&down::<f32>(gpu, &y), &down::<f32>(gpu, &yr)), 0, "{bk} {} {rows} x {cols}, {m} positions, tile list, act {act}", ty.name());
                }
            }
            eprintln!("{bk} {}: same bits", ty.name());
        }
        if let Some(hip) = &hip {
            eprintln!("{bk}: gemmi_r ran {:?} times", hip.gemmi_r());
            if hip.arch().starts_with("gfx120") && std::env::var("STRATA_HIP_WMMA").as_deref() != Ok("0") {
                assert!(hip.gemmi_r().is_some_and(|n| n > 0), "gemmi_r did not run");
            }
        }
        let Some(vk) = vk else { continue };
        let ran: Vec<_> = vk.kernels().into_iter().filter(|k| k.starts_with("gemmi")).collect();
        eprintln!("{bk}: the int8 GEMMs ran as {}", ran.join(", "));
        if vk.gemmi_r() { assert!(ran.contains(&"gemmi_r") && ran.contains(&"gemmi_rt"), "gemmi_r did not run"); }
    }
}

/// A dense prompt GEMM of a BF16 or MXFP8 matrix over at least 256 positions (on Vulkan with cooperative matrices
/// `gemm_h`, tiles of 256 positions x 128 rows) gives the same bits as the same positions in calls of at most 128
/// (gemm_f and gemm_fs): partial tiles of positions and rows, 255 to 257 positions, K steps of 64 that are not a
/// multiple of 128, strides past the row, MXFP8 blocks at every offset in a word with E8M0 scale 0, E4M3 -0 and the
/// NaN codes; NemoChonk's ssm_alpha, ssm_beta and ffn_latent_up shapes; shapes gemm_h leaves to gemm_f.
#[test]
fn prompt_gemm_large_tiles_match_short_calls_bit_for_bit() {
    // (type, rows, cols, positions, x stride pad, y stride pad)
    let cases = [
        (GgmlType::BF16, 136, 320, 255, 0, 0), (GgmlType::BF16, 136, 320, 256, 0, 0), (GgmlType::BF16, 136, 320, 257, 4, 4),
        (GgmlType::BF16, 136, 320, 513, 0, 0), (GgmlType::MXFP8, 136, 384, 256, 0, 0), (GgmlType::MXFP8, 136, 384, 300, 4, 4),
        (GgmlType::MXFP8, 72, 3072, 300, 0, 0), (GgmlType::BF16, 24, 3072, 300, 0, 0), (GgmlType::BF16, 3072, 768, 520, 0, 0),
        (GgmlType::BF16, 132, 320, 300, 0, 0), (GgmlType::MXFP8, 136, 320, 300, 0, 0),
    ];
    for (bk, gpu) in common::backends() {
        if !matches!(bk, "vulkan" | "hip") { continue; }
        let gpu = &*gpu;
        for (i, &(ty, rows, cols, m, xp, yp)) in cases.iter().enumerate() {
            let mut data = random_tensor(ty, rows, cols, 7 + i as u32);
            if ty == GgmlType::MXFP8 {
                for (j, b) in data.iter_mut().enumerate() {
                    match (j / 33 % 7, j % 33) { (3, 0) => *b = 0, (_, 5) => *b = 0x7F, (_, 9) => *b = 0xFF, (_, 13) => *b = 0x80, _ => {} }
                }
            }
            let t = Tensor { ty, cols, rows, data: &data, scale: 0.5 };
            let (xs_, ys) = (cols + xp, rows + yp);
            let w = gpu.upload(&t).unwrap();
            let x = up(gpu, &xs(m * xs_));
            let (y, yr) = (gpu.zeros::<f32>(m * ys).unwrap(), gpu.zeros::<f32>(m * ys).unwrap());
            gpu.gemm_dense(&w, m, x.addr(), xs_, y.addr(), ys, 0).unwrap();
            for c in (0..m).step_by(128) {
                gpu.gemm_dense(&w, 128.min(m - c), x.addr() + (4 * c * xs_) as u64, xs_, yr.addr() + (4 * c * ys) as u64, ys, 0).unwrap();
            }
            let (got, want) = (down::<f32>(gpu, &y), down::<f32>(gpu, &yr));
            let bad: Vec<usize> = (0..got.len()).filter(|&k| got[k].to_bits() != want[k].to_bits()).collect();
            assert!(bad.is_empty(), "{bk} {} {rows} x {cols}, {m} positions: {} of {} outputs differ, first at {} ({} vs {})",
                ty.name(), bad.len(), got.len(), bad[0], got[bad[0]], want[bad[0]]);
        }
    }
}

/// MXFP8 against the BF16 matrix of the same values, on NemoChonk's dense shapes and rows of 320 and 96 columns: `gemv`,
/// `gemvn`, `gemvq2` and `gemm_dense` give the BF16 kernels' bits, and a token of a `gemvn` those of its `gemv`.
#[test]
fn mxfp8_matches_bf16_of_the_same_values() {
    let shapes = [(9216, 3072), (4098, 3072), (24, 3072), (72, 3072), (128, 3072), (512, 3072), (768, 3072), (3072, 768), (3072, 6144),
                  (2049, 512), (42, 320), (4097, 96)];
    for (bk, gpu) in common::backends() {
        if !GgmlType::MXFP8.gpu(bk) { continue; }
        let gpu = &*gpu;
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (i, (rows, cols)) in shapes.into_iter().enumerate() {
            let mut fp8 = random_tensor(GgmlType::MXFP8, rows, cols, 31 + i as u32);
            for (j, q) in fp8.iter_mut().enumerate() { if j % 33 != 0 && *q & 0x7F == 0x7F { *q ^= 1; } }  // no NaN codes
            let mut v = vec![0f32; rows * cols];
            rusting_strata::quant::dequant_row(GgmlType::MXFP8, &fp8, &mut v);
            let bf: Vec<u8> = v.iter().flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()).collect();
            let t = |ty, data| Tensor { ty, cols, rows, data, scale: 0.5 };
            let (a, b) = (gpu.upload(&t(GgmlType::MXFP8, &fp8)).unwrap(), gpu.upload(&t(GgmlType::BF16, &bf)).unwrap());
            let same = |got: &[f32], want: &[f32], what: &str| {
                let d = got.iter().zip(want).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
                assert!(d == 0 && got.iter().any(|&x| x != 0.0), "{bk} {rows} x {cols} {what}: {d} of {} outputs differ, rel err {}", got.len(), rel_l2(got, want));
            };
            // 6 inputs, their rows and the outputs' farther apart than they are wide.
            let (xst, yst) = (cols + 4, rows + 4);
            let x = up(gpu, &xs(6 * xst));
            let mut one: Vec<Vec<f32>> = vec![];
            for k in 0..6 {
                let (ya, yb) = (gpu.zeros::<f32>(rows).unwrap(), gpu.zeros::<f32>(rows).unwrap());
                gpu.gemv(&a, x.addr() + (4 * k * xst) as u64, ya.addr()).unwrap();
                gpu.gemv(&b, x.addr() + (4 * k * xst) as u64, yb.addr()).unwrap();
                one.push(down(gpu, &ya));
                same(&one[k], &down::<f32>(gpu, &yb), "gemv");
            }
            for nt in 1..=if bk == "hip" { 6 } else { 4 } {
                let y = gpu.zeros::<f32>(nt * yst).unwrap();
                gpu.gemvn(&a, x.addr(), xst, y.addr(), yst, nt).unwrap();
                let y = down::<f32>(gpu, &y);
                for k in 0..nt { assert_eq!(bits(&y[k * yst..][..rows]), bits(&one[k]), "{bk} {rows} x {cols}: gemvn of {nt}, token {k}, against gemv"); }
            }
            // The matrix and its first third of rows on the same x, in both orders.
            let r2 = rows / 3;
            let a2 = gpu.upload(&Tensor { rows: r2, data: &fp8[..fp8.len() / rows * r2], ..t(GgmlType::MXFP8, &fp8) }).unwrap();
            for (nt, swap) in [(1, false), (3, true)] {
                let (ya, yb) = (gpu.zeros::<f32>(nt * rows).unwrap(), gpu.zeros::<f32>(nt * r2).unwrap());
                if swap { gpu.gemvq2(&a2, &a, x.addr(), xst, 0, yb.addr(), ya.addr(), nt).unwrap(); }
                else { gpu.gemvq2(&a, &a2, x.addr(), xst, 0, ya.addr(), yb.addr(), nt).unwrap(); }
                let (ya, yb) = (down::<f32>(gpu, &ya), down::<f32>(gpu, &yb));
                for k in 0..nt {
                    assert_eq!(bits(&ya[k * rows..][..rows]), bits(&one[k]), "{bk} {rows} x {cols}: gemvq2 of {nt}, token {k}");
                    assert_eq!(bits(&yb[k * r2..][..r2]), bits(&one[k][..r2]), "{bk} {rows} x {cols}: gemvq2 of {nt}, second matrix, token {k}");
                }
            }
            // Prompts: 20 positions (small tiles) and 130 (a full and a partial one).
            for n in [20, 130] {
                let x = up(gpu, &xs(n * xst));
                let (ya, yb) = (gpu.zeros::<f32>(n * yst).unwrap(), gpu.zeros::<f32>(n * yst).unwrap());
                let r = gpu.gemm_dense(&a, n, x.addr(), xst, ya.addr(), yst, 0);
                if cols % 64 != 0 { assert!(r.is_err(), "{bk}: a GEMM of {cols} columns"); continue; }
                r.unwrap();
                gpu.gemm_dense(&b, n, x.addr(), xst, yb.addr(), yst, 0).unwrap();
                same(&down::<f32>(gpu, &ya), &down::<f32>(gpu, &yb), &format!("gemm of {n}"));
            }
        }
    }
}

/// `random_tensor` gives every type a finite reference: no GPU needed, so the generator is checked on its own.
#[test]
fn random_tensor_scales_are_finite() {
    for ty in all_types() {
        for (rows, cols) in [(1, 256), (3, 512), (2, 2560)] {
            let d = random_tensor(ty, rows, cols, cols as u32 + ty as u32);
            assert_eq!(d.len(), ty.row_bytes(cols as u64) * rows, "{} bytes", ty.name());
            let mut v = vec![0f32; rows * cols];
            rusting_strata::quant::dequant_row(ty, &d, &mut v);
            assert!(v.iter().all(|f| f.is_finite()), "{} {rows}x{cols}", ty.name());
            assert!(v.iter().any(|&f| f != 0.0), "{} {rows}x{cols}: all-zero block", ty.name());
        }
    }
}

/// Every supported `GgmlType`, in the order `from_u32` accepts them.
/// Every type with Vulkan kernels, and F16 (which the loader converts, but the kernels also read natively). The CPU-only
/// types of #171 (Q1_0, PQ2_0, Q8_1, Q8_K) are left out.
fn all_types() -> Vec<GgmlType> {
    (0..150).filter_map(|i| GgmlType::from_u32(i).ok()).filter(|&t| t.gpu("vulkan") || t == GgmlType::F16).collect()
}

#[test]
fn gemv_partial_superblocks_and_q2_0() {
    let run = |bk: &str, gpu: &dyn Backend| {
        for ty in [GgmlType::Q2_0, GgmlType::TQ1_0, GgmlType::TQ2_0, GgmlType::PTQ1_0, GgmlType::TQ2T, GgmlType::TQK6, GgmlType::TQK7, GgmlType::Q8_0, GgmlType::IQ4NL, GgmlType::NVFP4, GgmlType::MXFP4, GgmlType::MXFP8, GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q4_1, GgmlType::Q5_1, GgmlType::BF16, GgmlType::F8E4M3, GgmlType::F32] {
            if !ty.gpu(bk) { continue; }  // MXFP8: not on CUDA
            for cols in [640, 320, 2560] {
                if cols % ty.block_elems() != 0 { continue; }
                let (rows, nt, ne) = (42, 3, 4);  // ne experts of `rows` rows for moe_gemv (42: a partial 4-row warp)
                let data = random_tensor(ty, ne * rows, cols, cols as u32 + ty as u32);
                let all = Tensor { ty, cols, rows: ne * rows, data: &data, scale: 1.0 };
                let t = Tensor { rows, data: &data[..ty.row_bytes(cols as u64) * rows], ..all };
                // Raw bytes, as experts are uploaded.
                let raw = |t: &Tensor| { let b = gpu.alloc(t.data.len()).unwrap(); gpu.htod(t.data, &b, 0).unwrap(); GpuTensor::new(t.ty, t.rows, t.cols, b) };
                let (dt, dall) = (raw(&t), raw(&all));
                let what = format!("{bk} {} cols {cols}", ty.name());
                let use_q8 = gpu.gemv_input(ty) == GemvInput::Q8_32;
                // dequant
                let dq = gpu.zeros::<f32>(rows * cols).unwrap();
                gpu.dequant(&dt, rows, dq.addr()).unwrap();
                let mut want = vec![0f32; rows * cols];
                for (r, out) in want.chunks_exact_mut(cols).enumerate() { t.row(r, out); }
                assert_eq!(down::<f32>(gpu, &dq), want, "{what}: dequant");
                // gemv, gemvn (nt inputs) and gemvq on quant_xq's x
                let x = xs(nt * cols + 5)[5..].to_vec();
                let dx = up(gpu, &x);
                let want: Vec<Vec<f32>> = x.chunks(cols).map(|xt| { let mut y = vec![0f32; rows]; t.matvec(&as_seen_for(gpu, ty, xt), &mut y); y }).collect();
                let want_xq: Vec<Vec<f32>> = x.chunks(cols).map(|xt| { let mut y = vec![0f32; rows]; t.matvec(&as_seen(ty, xt), &mut y); y }).collect();
                let check = |got: &[f32], ref_v: &[Vec<f32>], t: usize, op: &str| {
                    let e = rel_l2(got, &ref_v[t]);
                    assert!(e <= 1e-4, "{what}: {op} token {t} rel err {e}");
                };
                let dy = gpu.zeros::<f32>(nt * rows).unwrap();
                gpu.gemv(&dt, dx.addr(), dy.addr()).unwrap();
                check(&down::<f32>(gpu, &dy)[..rows], &want, 0, "gemv");
                gpu.gemvn(&dt, dx.addr(), cols, dy.addr(), rows, nt).unwrap();
                let got = down::<f32>(gpu, &dy);
                for k in 0..nt { check(&got[k * rows..(k + 1) * rows], &want, k, "gemvn"); }
                let xq = gpu.zeros::<u8>(nt * cols * 9 / 8).unwrap();
                gpu.quant_xq(dx.addr(), cols, cols, nt, xq.addr()).unwrap();
                let dz = gpu.zeros::<f32>(nt * rows).unwrap();
                gpu.gemvq(&dt, dx.addr(), cols, if ty.block_elems() > 1 { xq.addr() } else { 0 }, dz.addr(), rows, nt).unwrap();
                let got_q = down::<f32>(gpu, &dz);
                if use_q8 || ty.float_x() {
                    assert_eq!(got_q, got, "{what}: gemvq on quant_xq vs gemvn");
                } else {
                    for k in 0..nt { check(&got_q[k * rows..(k + 1) * rows], &want_xq, k, "gemvq explicit xq"); }
                    gpu.gemvq(&dt, dx.addr(), cols, 0, dz.addr(), rows, nt).unwrap();
                    assert_eq!(down::<f32>(gpu, &dz), got, "{what}: gemvq xq=0 vs gemvn");
                }
                // moe_gemv: expert ids [3, -1, 1], token k / 1
                let ids = [3i32, -1, 1];
                let di = up(gpu, &ids);
                let dm = gpu.zeros::<f32>(3 * rows).unwrap();
                gpu.moe_gemv(ty, rows, cols, dall.ptr, dall.bytes() / ne, di.addr(), 3, dx.addr(), cols, 1, dm.addr(), None, 0).unwrap();
                let got = down::<f32>(gpu, &dm);
                for (k, &e) in ids.iter().enumerate() {
                    let g = &got[k * rows..(k + 1) * rows];
                    if e < 0 { assert!(g.iter().all(|&v| v == 0.0), "{what}: skipped slot written"); continue; }
                    let mut w = vec![0f32; rows];
                    all.expert(e as usize, ne).matvec(&as_seen_for(gpu, ty, &x[k * cols..(k + 1) * cols]), &mut w);
                    let err = rel_l2(g, &w);
                    assert!(err <= 1e-4, "{what}: moe_gemv expert {e} rel err {err}");
                }
                // Prefill GEMM over 130 positions (a full and a partial tile), K in 64-deep steps.
                let m = 130;
                let xm = xs(m * cols);
                let (dxm, dym) = (up(gpu, &xm), gpu.zeros::<f32>(m * rows).unwrap());
                gpu.gemm_dense(&dt, m, dxm.addr(), cols, dym.addr(), rows, 0).unwrap();
                let mut wr = vec![0f32; cols];
                let mut want = vec![0f32; m * rows];
                for r in 0..rows {
                    t.row(r, &mut wr);
                    for (i, xv) in xm.chunks(cols).enumerate() {
                        want[i * rows + r] = if gpu.mmq(ty) && cols % 128 == 0 { wr.iter().zip(as_seen(ty, xv)).map(|(a, b)| a * b).sum() }
                                             else { wr.iter().zip(xv).map(|(a, b)| f16_in(bk, *a) * f16_in(bk, *b)).sum() };
                    }
                }
                let e = rel_l2(&down::<f32>(gpu, &dym), &want);
                assert!(e <= 1e-4, "{what}: gemm rel err {e}");
            }
        }
        // swiglu_q on rows of 640: the bytes quant_xq gives for swiglu's output (or F32 swiglu when gemv_input is F32).
        let (n, rows) = (640, 3);
        let (g, u) = (xs(rows * n), xs(rows * n + 9)[9..].to_vec());
        let (dg, du, dg2) = (up(gpu, &g), up(gpu, &u), up(gpu, &g));
        let (q1, q2) = (gpu.zeros::<u8>(rows * n * 9 / 8).unwrap(), gpu.zeros::<u8>(rows * n * 9 / 8).unwrap());
        let qret = gpu.swiglu_q(dg.addr(), du.addr(), n, rows, q1.addr()).unwrap();
        gpu.swiglu(dg2.addr(), du.addr(), rows * n).unwrap();
        if gpu.gemv_input(GgmlType::Q4K) == GemvInput::Q8_32 {
            assert_eq!(qret, q1.addr(), "{bk}: swiglu_q of 640");
            gpu.quant_xq(dg2.addr(), n, n, rows, q2.addr()).unwrap();
            assert_eq!(down::<u8>(gpu, &q1), down::<u8>(gpu, &q2), "{bk}: swiglu_q of 640");
        } else {
            assert_eq!(qret, 0, "{bk}: swiglu_q of 640 (F32 mode)");
            assert_eq!(down::<f32>(gpu, &dg), down::<f32>(gpu, &dg2), "{bk}: swiglu_q of 640 (F32 mode)");
        }
    };
    for (bk, gpu) in common::backends_except(&[]) {
        run(bk, &*gpu);
    }
    #[cfg(target_os = "macos")]
    {
        let _lock = common::gpu_lock();
        let default_xq = std::env::var("STRATA_METAL_XQ").ok().as_deref() == Some("1");
        if let Some(m) = common::metal_with_xq(!default_xq) {
            run(if !default_xq { "metal-xq" } else { "metal-f32x" }, &m);
        }
    }
}

/// The prompt GEMM of a BF16 or MXFP8 matrix over 300 positions (on Vulkan with cooperative matrices `gemm_h`, tiles
/// of 256 x 128): a full and a partial tile of positions, 136 rows (a partial tile), MXFP8 blocks of 33 bytes at every
/// offset in a word, BF16 rows of 320 values (K steps of 64 that are not a multiple of 128). f16 inputs as gemm_f.
#[test]
fn prompt_gemm_large_tiles_match_reference() {
    let (rows, m) = (136, 300);
    for (ty, cols) in [(GgmlType::MXFP8, 384), (GgmlType::BF16, 384), (GgmlType::BF16, 320)] {
        let mut data = random_tensor(ty, rows, cols, 5);
        // No E4M3 NaN codes (0x7F, 0xFF): the dequantizers read them as 0, and repacked BF16 holds none.
        if ty == GgmlType::MXFP8 { for (i, b) in data.iter_mut().enumerate() { if i % 33 != 0 && *b & 0x7F == 0x7F { *b = 0; } } }
        let t = Tensor { ty, cols, rows, data: &data, scale: 0.5 };
        let x = xs(m * cols);
        let mut wr = vec![0f32; cols];
        for (bk, gpu) in common::backends() {
            if !ty.gpu(bk) { continue; }
            let gpu = &*gpu;
            let mut want = vec![0f32; m * rows];
            for r in 0..rows {
                t.row(r, &mut wr);
                for (i, xv) in x.chunks(cols).enumerate() {
                    want[i * rows + r] = wr.iter().zip(xv).map(|(a, b)| f16_in(bk, *a / 0.5) * f16_in(bk, *b)).sum::<f32>() * 0.5;
                }
            }
            let w = gpu.upload(&t).unwrap();
            let (dx, dy) = (up(gpu, &x), gpu.zeros::<f32>(m * rows).unwrap());
            gpu.gemm_dense(&w, m, dx.addr(), cols, dy.addr(), rows, 0).unwrap();
            let e = rel_l2(&down::<f32>(gpu, &dy), &want);
            assert!(e <= 1e-4, "{bk} {} cols {cols}: prompt GEMM rel err {e}", ty.name());
        }
    }
}

/// Q6_K rows of an odd number of super-blocks (768 columns: 630 bytes a row): every other row starts 2 bytes off a
/// word, where the kernels shift the quants out of three aligned words. The model tensors of the other tests are all
/// word-aligned. 6146 rows: enough for a dense launch to read several rows a warp, with a partial last block.
#[test]
fn q6_k_rows_off_a_word_match_reference() {
    let run = |bk: &str, gpu: &dyn Backend| {
        let (ty, rows, cols, nt) = (GgmlType::Q6K, 6146, 768, 3);
        let data = random_tensor(ty, rows, cols, 7);
        let t = Tensor { ty, cols, rows, data: &data, scale: 1.0 };
        let dt = gpu.upload(&t).unwrap();
        let x = xs(nt * cols + 5)[5..].to_vec();
        let dx = up(gpu, &x);
        let use_q8 = gpu.gemv_input(ty) == GemvInput::Q8_32;
        let want: Vec<f32> = x.chunks(cols).flat_map(|xt| { let mut y = vec![0f32; rows]; t.matvec(&as_seen_for(gpu, ty, xt), &mut y); y }).collect();
        let want_xq: Vec<f32> = x.chunks(cols).flat_map(|xt| { let mut y = vec![0f32; rows]; t.matvec(&as_seen(ty, xt), &mut y); y }).collect();
        let dy = gpu.zeros::<f32>(rows).unwrap();
        gpu.gemv(&dt, dx.addr(), dy.addr()).unwrap();
        let one = down::<f32>(gpu, &dy);
        let e = rel_l2(&one, &want[..rows]);
        assert!(e <= 1e-4, "{bk}: gemv rel err {e}");
        let dn = gpu.zeros::<f32>(nt * rows).unwrap();
        gpu.gemvn(&dt, dx.addr(), cols, dn.addr(), rows, nt).unwrap();
        let got = down::<f32>(gpu, &dn);
        let e = rel_l2(&got, &want);
        assert!(e <= 1e-4, "{bk}: gemvn rel err {e}");
        if use_q8 {
            assert_eq!(got[..rows], one, "{bk}: gemvn input 0 vs gemv");
        } else {
            // F32-activation nt=1 uses the factored coal decode path while nt>1 caches dequantized weights across tokens (<=1 ULP).
            let e0 = rel_l2(&got[..rows], &one);
            assert!(e0 <= 1e-6, "{bk}: gemvn input 0 vs gemv rel err {e0}");
        }
        let xq = gpu.zeros::<u8>(nt * cols * 9 / 8).unwrap();
        gpu.quant_xq(dx.addr(), cols, cols, nt, xq.addr()).unwrap();
        let dq = gpu.zeros::<f32>(nt * rows).unwrap();
        gpu.gemvq(&dt, dx.addr(), cols, xq.addr(), dq.addr(), rows, nt).unwrap();
        let got_q = down::<f32>(gpu, &dq);
        if use_q8 {
            assert_eq!(got_q, got, "{bk}: gemvq on quant_xq vs gemvn");
        } else {
            let eq = rel_l2(&got_q, &want_xq);
            assert!(eq <= 1e-4, "{bk}: gemvq on quant_xq rel err {eq}");
            gpu.gemvq(&dt, dx.addr(), cols, 0, dq.addr(), rows, nt).unwrap();
            assert_eq!(down::<f32>(gpu, &dq), got, "{bk}: gemvq xq=0 vs gemvn");
        }
        if gpu.supports_gemv_rows() {
            let odd: Vec<i32> = (1..rows as i32).step_by(2).collect();
            let (di, dr) = (up(gpu, &odd), gpu.zeros::<f32>(odd.len()).unwrap());
            gpu.gemv_rows(&dt, dx.addr(), di.addr(), odd.len(), dr.addr()).unwrap();
            let sub: Vec<f32> = odd.iter().map(|&r| one[r as usize]).collect();
            assert_eq!(down::<f32>(gpu, &dr), sub, "{bk}: gemv_rows of the odd rows vs gemv");
        }
    };
    for (bk, gpu) in common::backends() {
        run(bk, &*gpu);
    }
    #[cfg(target_os = "macos")]
    {
        let _lock = common::gpu_lock();
        let default_xq = std::env::var("STRATA_METAL_XQ").ok().as_deref() == Some("1");
        if let Some(m) = common::metal_with_xq(!default_xq) {
            run(if !default_xq { "metal-xq" } else { "metal-f32x" }, &m);
        }
    }
}

/// The dense int8 prefill GEMM (quant_q8 + gemmi_*/gemmis_*, `Backend::int8_gemm` with 128-column tiles) against
/// per-row dot products of `as_seen` x and the dequantized weights. CUDA sums on the int8 tensor-core mma and RDNA
/// on the 8-bit WMMA; both scale the same per-16 sums and a scale32 type chains its two 16-column steps exactly, so
/// the reference is the same value on both.
#[test]
fn int8_gemm_dense_matches_reference() {
    for (bk, gpu) in common::backends_except(&[]) {
        let gpu = &*gpu;
        for ty in [GgmlType::Q4K, GgmlType::Q6K, GgmlType::Q8_0, GgmlType::Q2_0, GgmlType::MXFP4] {
            if !ty.gpu(bk) { continue; }
            if !gpu.int8_gemm(ty) { eprintln!("{bk} {}: f16 path, int8_gemm false", ty.name()); continue; }
            for cols in [640, 2560] {
                if cols % ty.block_elems() != 0 || cols % 128 != 0 { continue; }
                // 42 rows take the sm-sized tile (gemmis_*), 3600 the dense one (gemmi_*: 57 x 2 blocks >= 112);
                // 130 positions are a full 128-position tile and a partial one.
                for (rows, m) in [(42, 130), (3600, 130)] {
                    let data = random_tensor(ty, rows, cols, cols as u32 + ty as u32 + 7);
                    let t = Tensor { ty, cols, rows, data: &data, scale: 1.0 };
                    let b = gpu.alloc(t.data.len()).unwrap();
                    gpu.htod(t.data, &b, 0).unwrap();
                    let dt = GpuTensor::new(t.ty, t.rows, t.cols, b);
                    let xm = xs(m * cols);
                    let (dxm, dym) = (up(gpu, &xm), gpu.zeros::<f32>(m * rows).unwrap());
                    gpu.gemm_dense(&dt, m, dxm.addr(), cols, dym.addr(), rows, 0).unwrap();
                    let mut wr = vec![0f32; cols];
                    let mut want = vec![0f32; m * rows];
                    for r in 0..rows {
                        t.row(r, &mut wr);
                        for (i, xv) in xm.chunks(cols).enumerate() {
                            want[i * rows + r] = wr.iter().zip(as_seen(ty, xv)).map(|(a, b)| a * b).sum();
                        }
                    }
                    let e = rel_l2(&down::<f32>(gpu, &dym), &want);
                    assert!(e <= 1e-4, "{bk} {} cols {cols} rows {rows}: int8 gemm rel err {e}", ty.name());
                }
            }
        }
    }
}

/// STRATA_Q6K_REPACK=1 (HIP): the dense Q6_K int8 GEMM reads the repacked weights (`gemmi_q6_k_r`/`gemmis_q6_k_r`)
/// and must give the same bits as `gemmi_q6_k`/`gemmis_q6_k` on the same weights and activations. 130 positions
/// take the tiled kernel, 20 the small-batch one. Other backends have no repack and are skipped.
#[test]
fn q6k_repack_is_bit_identical() {
    let _lock = common::gpu_lock();
    let old = std::env::var_os("STRATA_Q6K_REPACK");
    let mut ran = false;
    for (bk, gpu) in common::backends_except(&["cuda", "vulkan"]) {
        let ty = GgmlType::Q6K;
        if !gpu.int8_gemm(ty) { eprintln!("{bk}: int8_gemm false, skipped"); continue; }
        let (cols, rows) = (2560usize, 130usize);
        let data = random_tensor(ty, rows, cols, 2560 + ty as u32 + 11);
        let b = gpu.alloc(data.len()).unwrap();
        gpu.htod(&data, &b, 0).unwrap();
        let dt = GpuTensor::new(ty, rows, cols, b);
        for m in [130usize, 20] {
            let dxm = up(&*gpu, &xs(m * cols));
            let mut y = vec![];
            for repack in [false, true] {
                if repack { unsafe { std::env::set_var("STRATA_Q6K_REPACK", "1") } } else { unsafe { std::env::remove_var("STRATA_Q6K_REPACK") } }
                let dym = gpu.zeros::<f32>(m * rows).unwrap();
                gpu.gemm_dense(&dt, m, dxm.addr(), cols, dym.addr(), rows, 0).unwrap();
                y.push(down::<f32>(&*gpu, &dym));
            }
            assert!(y[0].iter().any(|v| *v != 0.0), "{bk} m {m}: GEMM produced zeros");
            let bad = y[0].iter().zip(&y[1]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(bad, 0, "{bk} m {m}: {bad} of {} outputs differ with the repack", y[0].len());
            ran = true;
        }
    }
    unsafe { match old { Some(v) => std::env::set_var("STRATA_Q6K_REPACK", v), None => std::env::remove_var("STRATA_Q6K_REPACK") } }
    if !ran { eprintln!("SKIP: no HIP backend with the int8 GEMM"); }
}

/// The GEMM on the weight types and shapes a Gemma 4-style MoE file actually uses (read from the file: Q4_K fused
/// gate_up, Q5_1 / Q8_0 down, Q8_0 dense attention and FFN), through both the dense path (`gemm_dense`, a single
/// matrix) and the tile-list path the MoE prefill runs (`gemm_grouped` -> `gemm`/`gemmis_*` with 32- and 128-row
/// tiles), with activation rows that carry a few large-magnitude columns as Gemma's hidden state does (scaled to
/// ~100) and row counts spanning the 32/128 tile boundaries. The CPU reference is the math the backend's launcher
/// picks for that type and shape (int8-seen activations when `int8_gemm` and cols % 128 == 0, else f16-rounded
/// operands). Per type, path, tile size and backend the relative error prints; each int8 result also prints the
/// per-backend cosine against the other backend's int8 result, so a kernel defect shows up as a difference between
/// backends even where both are far from f32.
#[test]
fn int8_gemm_model_types_and_tile_lists_match_reference() {
    let p = match std::env::var("STRATA_MODEL") {
        Ok(s) => std::path::PathBuf::from(s),
        Err(_) => match common::model_path() { Some(p) => p, None => return },
    };
    if !p.exists() { eprintln!("SKIP: model file missing"); return; }
    let g = Gguf::open(&p).unwrap();
    // Weight types and shapes the Gemma 4 file holds: 2-D dense matrices with 128-aligned columns, plus the 3-D
    // expert tensors (fused gate_up and down), read from the file rather than hard-coded.
    let mut types: Vec<(GgmlType, usize, usize, usize)> = Vec::new();  // (ty, cols, rows, n_expert)
    for (name, info) in &g.tensors {
        let Ok(ty) = GgmlType::from_u32(info.ty) else { continue };
        if info.dims.len() == 2 && !name.contains("token_embd") && info.dims[0] as usize <= 8192
            && !types.iter().any(|t| t.0 == ty && t.2 == info.dims[1] as usize && t.1 == info.dims[0] as usize) {
            types.push((ty, info.dims[0] as usize, info.dims[1] as usize, 0));
        }
    }
    for suffix in ["ffn_gate_up_exps.weight", "ffn_down_exps.weight"] {
        if let Some((_, info)) = g.tensors.iter().find(|(n, _)| n.ends_with(suffix)) {
            if let Ok(ty) = GgmlType::from_u32(info.ty) {
                let (cols, out_rows, ne) = (info.dims[0] as usize, info.dims[1] as usize, info.dims.get(2).copied().unwrap_or(1) as usize);
                types.push((ty, cols, out_rows, ne));
            }
        }
    }
    types.sort_by_key(|t| (t.0.name(), t.1, t.2, t.3));
    types.dedup();
    eprintln!("model types (ty, cols, rows, n_expert): {:?}", types.iter().map(|t| format!("{} {}/{} x{}", t.0.name(), t.1, t.2, t.3)).collect::<Vec<_>>());

    // Gemma-like activation rows: a few columns at large magnitude (the outlier channels), the rest unit-ish.
    let xs_gemma = |n: usize, cols: usize| -> Vec<f32> {
        let base = xs(cols);
        let mut out = Vec::with_capacity(n * cols);
        for t in 0..n {
            for c in 0..cols {
                let big = if c % 613 == 0 || c % 997 == 0 { 40.0 + 30.0 * ((t * 7 + c) % 11) as f32 } else { 1.0 };
                out.push(base[c] * big * (if t == 0 { 1.0 } else { 0.6 + 0.05 * t as f32 }));
            }
        }
        out
    };
    // Per-backend int8 outputs, keyed by (ty, cols, path, tile, m), to compare kernels across backends.
    let mut cross: std::collections::HashMap<(String, usize, &'static str, usize, usize, usize), (String, Vec<f32>)> = std::collections::HashMap::new();
    let mut failures: Vec<String> = Vec::new();
    for (bk, gpu) in common::backends_except(&[]) {
        let gpu = &*gpu;
        for &(ty, cols, rows, ne) in &types {
            // The backend's own path for this type and shape (gemm_raw / gemm_dense gate int8 on cols % 128).
            let int8 = gpu.int8_gemm(ty) && cols % 128 == 0;
            let _ = ne;
            let rows_t = if rows <= 4096 { rows } else { 256 };
            let data = random_tensor(ty, rows_t, cols, cols as u32 + ty as u32 + 17);
            let t = Tensor { ty, cols, rows: rows_t, data: &data, scale: 1.0 };
            let mut wf = vec![0f32; rows_t * cols];
            for (r, out) in wf.chunks_exact_mut(cols).enumerate() { t.row(r, out); }
            let mut worst_e = 0f32;
            let mut worst_where = String::new();
            let b = gpu.alloc(t.data.len()).unwrap();
            gpu.htod(t.data, &b, 0).unwrap();
            let dt = GpuTensor::new(t.ty, t.rows, t.cols, b);
            for &m in &[1usize, 7, 33, 64, 130, 257] {
                let xm = xs_gemma(m, cols);
                // Reference activations as the chosen path sees them: int8 per 32 for int8, f16 otherwise.
                let xref: Vec<f32> = if int8 { as_seen(ty, &xm) } else {
                    xm.iter().map(|&v| if bk == "vulkan" { f16tz(v) } else { f16r(v) }).collect()
                };
                let wref: Vec<f32> = if int8 { wf.clone() } else {
                    wf.iter().map(|&v| if bk == "vulkan" { f16tz(v) } else { f16r(v) }).collect()
                };
                let mut want = vec![0f32; m * rows_t];
                for (i, xv) in xref.chunks(cols).enumerate() {
                    for r in 0..rows_t {
                        let wr = &wref[r * cols..(r + 1) * cols];
                        want[i * rows_t + r] = wr.iter().zip(xv).map(|(a, b)| a * b).sum();
                    }
                }
                // Dense path.
                {
                    let dxm = up(gpu, &xm);
                    let dym = gpu.zeros::<f32>(m * rows_t).unwrap();
                    gpu.gemm_dense(&dt, m, dxm.addr(), cols, dym.addr(), rows_t, 0).unwrap();
                    let got = down::<f32>(gpu, &dym);
                    let e = rel_l2(&got, &want);
                    eprintln!("{bk:8} {:6} cols {cols:5} rows {rows_t:5} n {m:3} {} dense      : rel {e:.2e}",
                              ty.name(), if int8 { "int8" } else { "f16 " });
                    if e > worst_e { worst_e = e; worst_where = format!("dense n {m}"); }
                    if int8 {
                        let key = (ty.name().to_string(), cols, "dense", 0, m, rows_t);
                        match cross.entry(key) {
                            std::collections::hash_map::Entry::Vacant(v) => { v.insert((bk.to_string(), got)); }
                            std::collections::hash_map::Entry::Occupied(o) => {
                                let (bk0, g0) = o.get();
                                let cos = g0.iter().zip(&got).map(|(a, b)| a * b).sum::<f32>() / (g0.iter().map(|a| a * a).sum::<f32>().sqrt() * got.iter().map(|b| b * b).sum::<f32>().sqrt()).max(1e-30);
                                let diff = rel_l2(&got, g0);
                                eprintln!("{bk:8} vs {bk0:8} {:6} cols {cols:5} n {m:3} dense      : cross rel {diff:.2e} cos {cos:.7}",
                                          ty.name());
                            }
                        }
                    }
                }
                // Tile-list path, for tile widths 32 (the MoE prefill's small tiles) and 128 (full tiles), with xrow
                // selecting positions as the prefill's expert staging does.
                for &tile_rows in &[32usize, 128usize] {
                    let mut tiles: Vec<u64> = Vec::new();
                    for m0 in (0..m).step_by(tile_rows) {
                        let cnt = tile_rows.min(m - m0);
                        tiles.extend([dt.ptr, m0 as u64 | (cnt as u64) << 32]);
                    }
                    let xrow: Vec<i32> = (0..m as i32).collect();
                    let dtl = up(gpu, &tiles);
                    let dx = up(gpu, &xm);
                    let dr = up(gpu, &xrow);
                    let dy = gpu.zeros::<f32>(m * rows_t).unwrap();
                    gpu.gemm_grouped(ty, rows_t, cols, dtl.addr(), &tiles, dx.addr(), cols, m, dr.addr(), dy.addr(), rows_t, 0).unwrap();
                    let got = down::<f32>(gpu, &dy);
                    let e = rel_l2(&got, &want);
                    eprintln!("{bk:8} {:6} cols {cols:5} rows {rows_t:5} n {m:3} {} tiles {tile_rows:3}: rel {e:.2e}",
                              ty.name(), if int8 { "int8" } else { "f16 " });
                    if e > worst_e { worst_e = e; worst_where = format!("tiles {tile_rows} n {m}"); }
                    if int8 {
                        let path = if tile_rows == 32 { "tiles32" } else { "tiles128" };
                        let key = (ty.name().to_string(), cols, path, tile_rows, m, rows_t);
                        match cross.entry(key) {
                            std::collections::hash_map::Entry::Vacant(v) => { v.insert((bk.to_string(), got)); }
                            std::collections::hash_map::Entry::Occupied(o) => {
                                let (bk0, g0) = o.get();
                                let cos = g0.iter().zip(&got).map(|(a, b)| a * b).sum::<f32>() / (g0.iter().map(|a| a * a).sum::<f32>().sqrt() * got.iter().map(|b| b * b).sum::<f32>().sqrt()).max(1e-30);
                                let diff = rel_l2(&got, g0);
                                eprintln!("{bk:8} vs {bk0:8} {:6} cols {cols:5} n {m:3} {path:8}  : cross rel {diff:.2e} cos {cos:.7}",
                                          ty.name());
                            }
                        }
                    }
                }
            }
            let tol = if int8 { 2e-3 } else { 2e-2 };
            if worst_e > tol { failures.push(format!("{bk} {} cols {cols} rows {rows_t}: rel {worst_e:.3e} at {worst_where} (tol {tol})", ty.name())); }
        }
    }
    assert!(failures.is_empty(), "GEMM rel err over tolerance: {failures:#?}");
}

/// Per-type Vulkan pass/fail matrix over all `GgmlType` variants: dequant, GEMV/GEMV-N/GEMV-Q, MoE GEMV, dense
/// and tiled GEMM, plus each type's largest shared-memory request. Synthetic raw blocks bypass `Backend::upload`, so
/// native kernels run even for F16, which the loader converts. Vulkan only: run it with
/// `STRATA_TEST_BACKENDS=vulkan`. Prints one `MATRIX ty=...` line per type for `docs/results/archive/V100-results.md`.
#[test]
fn vulkan_type_matrix() {
    let Ok(g) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device"); };
    let gpu: &dyn Backend = &g;
    let not_impl = |e: &anyhow::Error| format!("{e:#}").contains("not implemented");
    let types = all_types();
    assert_eq!(types.len(), 33, "GgmlType variants");
    let (rows, ne, cols, nt) = (40, 4, 256, 3);
    let mut failures = 0;
    for ty in types {
        let smem = match g.max_shared_bytes(&[ty]) {
            Ok(b) => b,
            Err(e) => { eprintln!("MATRIX ty={} dequant=fail gemv=fail gemvn=fail gemvq=fail moe_gemv=fail gemm_dense=fail gemm=fail smem=? note=preflight: {e:#}", ty.name()); failures += 1; continue; }
        };
        if let Err(e) = g.preflight(&[ty], true) {
            eprintln!("MATRIX ty={} dequant=fail gemv=fail gemvn=fail gemvq=fail moe_gemv=fail gemm_dense=fail gemm=fail smem={smem} note=preflight: {e:#}", ty.name());
            failures += 1;
            continue;
        }
        if ty == GgmlType::F16 {
            eprintln!("MATRIX ty={} dequant=unsupported gemv=unsupported gemvn=unsupported gemvq=unsupported moe_gemv=unsupported gemm_dense=unsupported gemm=unsupported smem={smem} note=no F16 shader path; loader uploads it as F32", ty.name());
            continue;
        }
        let (mut dequant, mut gemv, mut gemvn, mut gemvq, mut moe_gemv, mut gemm_dense, mut gemm) =
            ("pass", "pass", "pass", "pass", "pass", "pass", "pass");
        let mut note = String::new();
        // The f16 GEMM path converts its operands with packFloat2x16; on this Volta driver OpFConvert truncates.
        if ty.float_x() || matches!(ty, GgmlType::IQ2XS | GgmlType::IQ2S) {
            note = format!("{note}{}f16 GEMM inputs truncate (Volta OpFConvert); reference matches", if note.is_empty() { "" } else { "; " });
        }
        let data = random_tensor(ty, ne * rows, cols, cols as u32 + ty as u32);
        let all = Tensor { ty, cols, rows: ne * rows, data: &data, scale: 1.0 };
        let t = Tensor { rows, data: &data[..ty.row_bytes(cols as u64) * rows], ..all };
        // Raw bytes, as experts are uploaded.
        let raw = |t: &Tensor| {
            let b = gpu.alloc(t.data.len()).unwrap();
            gpu.htod(t.data, &b, 0).unwrap();
            GpuTensor::new(t.ty, t.rows, t.cols, b)
        };
        let (dt, dall) = (raw(&t), raw(&all));
        // dequant
        let dq = gpu.zeros::<f32>(rows * cols).unwrap();
        match gpu.dequant(&dt, rows, dq.addr()) {
            Ok(()) => {
                let got = down::<f32>(gpu, &dq);
                let mut want = vec![0f32; rows * cols];
                for (r, out) in want.chunks_exact_mut(cols).enumerate() { t.row(r, out); }
                let scale = nan_max(want.iter().map(|v| v.abs()).fold(0f32, nan_max), 1e-30);
                let diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, nan_max);
                if !scale.is_finite() || !diff.is_finite() || diff > 1e-5 * scale { dequant = "fail"; note = format!("dequant max diff {diff} vs scale {scale}"); }
            }
            Err(e) if not_impl(&e) => { dequant = "unsupported"; note = format!("dequant: {e:#}"); }
            Err(e) => panic!("{}: dequant: {e:#}", ty.name()),
        }
        // gemv, gemvn and gemvq on the same quant_xq input
        let x = xs(nt * cols + 5)[5..].to_vec();
        let dx = up(gpu, &x);
        let want: Vec<Vec<f32>> = x.chunks(cols).map(|xt| { let mut y = vec![0f32; rows]; t.matvec(&as_seen(ty, xt), &mut y); y }).collect();
        let dy = gpu.zeros::<f32>(nt * rows).unwrap();
        match gpu.gemv(&dt, dx.addr(), dy.addr()) {
            Ok(()) => {
                let e = rel_l2(&down::<f32>(gpu, &dy)[..rows], &want[0]);
                if !e.is_finite() || e > 1e-4 { gemv = "fail"; note = format!("gemv rel err {e}"); }
            }
            Err(e) if not_impl(&e) => { gemv = "unsupported"; note = format!("gemv: {e:#}"); }
            Err(e) => panic!("{}: gemv: {e:#}", ty.name()),
        }
        let mut gemvn_got: Option<Vec<f32>> = None;
        match gpu.gemvn(&dt, dx.addr(), cols, dy.addr(), rows, nt) {
            Ok(()) => {
                let got = down::<f32>(gpu, &dy);
                for k in 0..nt {
                    let e = rel_l2(&got[k * rows..(k + 1) * rows], &want[k]);
                    if !e.is_finite() || e > 1e-4 { gemvn = "fail"; note = format!("gemvn token {k} rel err {e}"); }
                }
                gemvn_got = Some(got);
            }
            Err(e) if not_impl(&e) => { gemvn = "unsupported"; note = format!("gemvn: {e:#}"); }
            Err(e) => panic!("{}: gemvn: {e:#}", ty.name()),
        }
        let xq = gpu.zeros::<u8>(nt * cols * 9 / 8).unwrap();
        let dz = gpu.zeros::<f32>(nt * rows).unwrap();
        match gpu.quant_xq(dx.addr(), cols, cols, nt, xq.addr()).and_then(|()| gpu.gemvq(&dt, dx.addr(), cols, xq.addr(), dz.addr(), rows, nt)) {
            Ok(()) => {
                let got = down::<f32>(gpu, &dz);
                match &gemvn_got {
                    Some(w) if got.iter().zip(w).any(|(a, b)| a.to_bits() != b.to_bits()) => { gemvq = "fail"; note = format!("gemvq differs from gemvn on quant_xq: {note}"); }
                    _ => {}
                }
            }
            Err(e) if not_impl(&e) => { gemvq = "unsupported"; note = format!("gemvq: {e:#}"); }
            Err(e) => panic!("{}: gemvq: {e:#}", ty.name()),
        }
        // moe_gemv: the first expert, a skipped (-1) slot and the last expert.
        let ids = [0i32, -1, ne as i32 - 1];
        let di = up(gpu, &ids);
        let dm = gpu.zeros::<f32>(3 * rows).unwrap();
        match gpu.moe_gemv(ty, rows, cols, dall.ptr, dall.bytes() / ne, di.addr(), 3, dx.addr(), cols, 1, dm.addr(), None, 0) {
            Ok(()) => {
                let got = down::<f32>(gpu, &dm);
                for (k, &e) in ids.iter().enumerate() {
                    let g = &got[k * rows..(k + 1) * rows];
                    if e < 0 {
                        if g.iter().any(|&v| v != 0.0) { moe_gemv = "fail"; note = format!("moe_gemv wrote skipped slot {k}: {note}"); }
                        continue;
                    }
                    let mut w = vec![0f32; rows];
                    all.expert(e as usize, ne).matvec(&as_seen(ty, &x[k * cols..(k + 1) * cols]), &mut w);
                    let err = rel_l2(g, &w);
                    if !err.is_finite() || err > 1e-4 { moe_gemv = "fail"; note = format!("moe_gemv expert {e} rel err {err}: {note}"); }
                }
            }
            Err(e) if not_impl(&e) => { moe_gemv = "unsupported"; note = format!("moe_gemv: {e:#}"); }
            Err(e) => panic!("{}: moe_gemv: {e:#}", ty.name()),
        }
        // Dense GEMM over 130 positions (a full and a partial tile) and the tiled `gemm` entry point with 3 tiles.
        let m = 130;
        let xm = xs(m * cols);
        let (dxm, dym) = (up(gpu, &xm), gpu.zeros::<f32>(m * rows).unwrap());
        match gpu.gemm_dense(&dt, m, dxm.addr(), cols, dym.addr(), rows, 0) {
            Ok(()) => {
                let mut wr = vec![0f32; cols];
                let mut want = vec![0f32; m * rows];
                for r in 0..rows {
                    t.row(r, &mut wr);
                    for (i, xv) in xm.chunks(cols).enumerate() {
                        want[i * rows + r] = if gpu.mmq(ty) && cols % 128 == 0 { wr.iter().zip(as_seen(ty, xv)).map(|(a, b)| a * b).sum() }
                                             else { wr.iter().zip(xv).map(|(a, b)| f16_in("vulkan", *a) * f16_in("vulkan", *b)).sum() };
                    }
                }
                let e = rel_l2(&down::<f32>(gpu, &dym), &want);
                if !e.is_finite() || e > 1e-4 { gemm_dense = "fail"; note = format!("gemm_dense rel err {e}: {note}"); }
            }
            Err(e) if not_impl(&e) => { gemm_dense = "unsupported"; note = format!("gemm_dense: {e:#}"); }
            Err(e) => panic!("{}: gemm_dense: {e:#}", ty.name()),
        }
        let (n_x, mt) = (50, 170);
        let xr: Vec<f32> = xs(n_x * cols);
        let xrow: Vec<i32> = (0..mt).map(|i| ((i * 7) % n_x) as i32).collect();
        let tiles: Vec<u64> = [(0u64, 128u64), (128, 16), (144, 26)].iter().flat_map(|&(m0, c)| [dt.ptr, m0 | c << 32]).collect();
        let (dtl, dxr, drow) = (up(gpu, &tiles), up(gpu, &xr), up(gpu, &xrow));
        let dyt = gpu.zeros::<f32>(mt * rows).unwrap();
        match gpu.gemm(ty, rows, cols, dtl.addr(), 3, dxr.addr(), cols, n_x, drow.addr(), dyt.addr(), rows, 0) {
            Ok(()) => {
                let got = down::<f32>(gpu, &dyt);
                let mut wr = vec![0f32; cols];
                let mut want = vec![0f32; mt * rows];
                for r in 0..rows {
                    t.row(r, &mut wr);
                    for (i, &xri) in xrow.iter().enumerate() {
                        let xv = &xr[xri as usize * cols..][..cols];
                        want[i * rows + r] = if gpu.mmq(ty) && cols % 128 == 0 { wr.iter().zip(as_seen(ty, xv)).map(|(a, b)| a * b).sum() }
                                             else { wr.iter().zip(xv).map(|(a, b)| f16_in("vulkan", *a) * f16_in("vulkan", *b)).sum() };
                    }
                }
                let e = rel_l2(&got, &want);
                if !e.is_finite() || e > 1e-4 { gemm = "fail"; note = format!("gemm rel err {e}: {note}"); }
            }
            Err(e) if not_impl(&e) => { gemm = "unsupported"; note = format!("gemm: {e:#}"); }
            Err(e) => panic!("{}: gemm: {e:#}", ty.name()),
        }
        if [dequant, gemv, gemvn, gemvq, moe_gemv, gemm_dense, gemm].contains(&"fail") { failures += 1; }
        eprintln!("MATRIX ty={} dequant={dequant} gemv={gemv} gemvn={gemvn} gemvq={gemvq} moe_gemv={moe_gemv} \
            gemm_dense={gemm_dense} gemm={gemm} smem={smem} note={note}", ty.name());
    }
    assert_eq!(failures, 0, "type matrix failures");
}

/// qwen4exp hyper-connection and PLE kernels against loops over the same f32 inputs.
#[test]
fn hc_and_ple_kernels_match_reference() {
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let (n, hc, nt) = (300, 4, 3);
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        let near = |what: &str, got: &[f32], want: &[f32]| {
            let e = rel_l2(got, want);
            assert!(e <= 1e-5, "{bk} {what}: rel err {e}");
        };
        // hc_silu (and hc_mix below) on values past expf's overflow: silu(-100) is -0, not 0 / inf = NaN.
        let x: Vec<f32> = xs(nt * n).iter().map(|v| 400.0 * v).collect();
        let b = up(gpu, &x);
        gpu.hc_silu(b.addr(), 0.25, nt * n).unwrap();
        near("hc_silu", &down::<f32>(gpu, &b), &x.iter().map(|v| v * 0.25 * sig(v * 0.25)).collect::<Vec<_>>());
        // hc_mix
        let (xn, g) = (xs(nt * hc * n + 7)[7..].to_vec(), xs(nt * hc * n + 3)[3..].iter().map(|v| 120.0 * v).collect::<Vec<f32>>());
        let out = gpu.zeros::<f32>(nt * n).unwrap();
        gpu.hc_mix(up(gpu, &xn).addr(), up(gpu, &g).addr(), out.addr(), n, hc, nt).unwrap();
        let want: Vec<f32> = (0..nt * n).map(|j| {
            let (t, i) = (j / n, j % n);
            (0..hc).map(|c| xn[(t * hc + c) * n + i] * sig(g[(t * hc + c) * n + i]) / hc as f32).sum()
        }).collect();
        near("hc_mix", &down::<f32>(gpu, &out), &want);
        // hc_write, then clear
        let (r0, o, inj) = (xs(nt * hc * n + 1)[1..].to_vec(), xs(nt * n + 5)[5..].to_vec(), xs(nt * hc + 2)[2..].iter().map(|v| 4.0 * v).collect::<Vec<f32>>());
        let (r, ob) = (up(gpu, &r0), up(gpu, &o));
        gpu.hc_write(r.addr(), ob.addr(), up(gpu, &inj).addr(), n, hc, nt, true).unwrap();
        let want: Vec<f32> = (0..nt * hc * n).map(|j| {
            let (t, c, i) = (j / (hc * n), j / n % hc, j % n);
            r0[j] + o[t * n + i] * 2.0 * sig(inj[t * hc + c] / hc as f32)
        }).collect();
        near("hc_write", &down::<f32>(gpu, &r), &want);
        assert!(down::<f32>(gpu, &ob).iter().all(|&v| v == 0.0), "{bk} hc_write clear");
        // ple_gate
        let (key, query, value) = (xs(nt * hc * n + 11)[11..].to_vec(), xs(nt * hc * n + 13)[13..].to_vec(), xs(nt * n + 17)[17..].to_vec());
        let gated = gpu.zeros::<f32>(nt * hc * n).unwrap();
        gpu.ple_gate(up(gpu, &key).addr(), up(gpu, &query).addr(), up(gpu, &value).addr(), gated.addr(), n, hc, nt).unwrap();
        let want: Vec<f32> = (0..nt * hc).flat_map(|row| {
            let s: f32 = (0..n).map(|i| key[row * n + i] * query[row * n + i]).sum::<f32>() / (n as f32).sqrt();
            let gate = sig(s.signum() * s.abs().max(1e-6).sqrt());
            let t = row / hc;
            (0..n).map(|i| value[t * n + i] * gate).collect::<Vec<f32>>()
        }).collect();
        near("ple_gate", &down::<f32>(gpu, &gated), &want);
        // ple_conv over 40 positions: one token at a time, then the same in chunks of 5
        let (d, npos) = (hc * n, 40);
        let kw = xs(4 * d + 19)[19..].to_vec();
        let (gall, nall, rall) = (xs(npos * d + 23)[23..].to_vec(), xs(npos * d + 29)[29..].to_vec(), xs(npos * d + 31)[31..].to_vec());
        let want: Vec<f32> = (0..npos * d).map(|j| {
            let (q, i) = (j / d, j % d);
            let mut acc = kw[i * 4 + 3] * nall[j];
            for k in 0..3 { if q + 3 * k >= 9 { acc += kw[i * 4 + k] * nall[(q + 3 * k - 9) * d + i]; } }
            rall[j] + gall[j] + acc * sig(acc)
        }).collect();
        for chunk in [1, 5] {
            let ring = gpu.zeros::<f32>(16 * d).unwrap();
            let kb = up(gpu, &kw);
            let mut got = vec![];
            for p0 in (0..npos).step_by(chunk) {
                let s = |v: &[f32]| v[p0 * d..(p0 + chunk) * d].to_vec();
                let rb = up(gpu, &s(&rall));
                gpu.ple_conv(rb.addr(), up(gpu, &s(&gall)).addr(), up(gpu, &s(&nall)).addr(), kb.addr(), ring.addr(),
                             up(gpu, &[p0 as i32]).addr(), d, chunk).unwrap();
                got.extend(down::<f32>(gpu, &rb));
            }
            near(&format!("ple_conv chunk {chunk}"), &got, &want);
        }
    }
}

/// PLE conv tiled in slices across the slice boundary gives the bits of one whole chunk (ring state carries over).
#[test]
fn ple_conv_tiled_matches_whole_bits() {
    let (d, npos) = (64, 2500);
    let kw = xs(4 * d + 19)[19..].to_vec();
    let (gall, nall, rall) = (xs(npos * d + 23)[23..].to_vec(), xs(npos * d + 29)[29..].to_vec(), xs(npos * d + 31)[31..].to_vec());
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        let kb = up(gpu, &kw);
        let run = |tile: usize| -> Vec<f32> {
            let ring = gpu.zeros::<f32>(16 * d).unwrap();
            let rb = up(gpu, &rall);
            let gb = up(gpu, &gall);
            let nb = up(gpu, &nall);
            if tile == 0 {
                gpu.ple_conv(rb.addr(), gb.addr(), nb.addr(), kb.addr(), ring.addr(), up(gpu, &[0i32]).addr(), d, npos).unwrap();
            } else {
                for r0 in (0..npos).step_by(tile) {
                    let cnt = tile.min(npos - r0);
                    gpu.ple_conv(rb.addr() + 4 * (r0 * d) as u64, gb.addr() + 4 * (r0 * d) as u64, nb.addr() + 4 * (r0 * d) as u64,
                                 kb.addr(), ring.addr(), up(gpu, &[r0 as i32]).addr(), d, cnt).unwrap();
                }
            }
            down::<f32>(gpu, &rb)
        };
        let whole = run(0);
        for tile in [1024, 333, 1] {
            let tiled = run(tile);
            assert!(bits(&whole) == bits(&tiled), "{bk}: ple_conv tiled in {tile} rows differs from one chunk");
        }
    }
}

/// The fused hyper-connection launches (`hc_write_norm`, `hc_mix_q`) give the bits of the unfused pairs they replace,
/// and the norms' quantized output those of `quant_xq` on the norm.
#[test]
fn hc_fused_kernels_match_unfused_bits() {
    let (n, hc, nt) = (2048, 4, 3);
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let (r0, o, inj) = (xs(nt * hc * n + 1)[1..].to_vec(), xs(nt * n + 5)[5..].to_vec(), xs(nt * hc + 2)[2..].iter().map(|v| 4.0 * v).collect::<Vec<f32>>());
        let w: Vec<f32> = xs(hc * n + 9)[9..].iter().map(|v| 1.0 + v).collect();
        let (injb, wb) = (up(gpu, &inj), up(gpu, &w));
        for clear in [false, true] {
            let (ra, oa, xa) = (up(gpu, &r0), up(gpu, &o), gpu.zeros::<f32>(nt * hc * n).unwrap());
            gpu.hc_write(ra.addr(), oa.addr(), injb.addr(), n, hc, nt, clear).unwrap();
            let nq = nt * hc * (n + n / 8);
            let (q0, qa, qb) = (gpu.zeros::<u8>(nq).unwrap(), gpu.zeros::<u8>(nq).unwrap(), gpu.zeros::<u8>(nq).unwrap());
            gpu.rms_norm_streams(ra.addr(), wb.addr(), xa.addr(), n, hc, nt, 1e-6, qa.addr()).unwrap();
            gpu.quant_xq(xa.addr(), hc * n, hc * n, nt, q0.addr()).unwrap();
            let (rb, ob, xb, cnt) = (up(gpu, &r0), up(gpu, &o), gpu.zeros::<f32>(nt * hc * n).unwrap(), gpu.zeros::<u32>(nt).unwrap());
            gpu.hc_write_norm(rb.addr(), ob.addr(), injb.addr(), wb.addr(), xb.addr(), n, hc, nt, clear, 1e-6, cnt.addr(), qb.addr()).unwrap();
            assert_eq!(down::<u8>(gpu, &q0), down::<u8>(gpu, &qa), "{bk} rms_norm_streams xq (clear {clear})");
            assert_eq!(down::<u8>(gpu, &q0), down::<u8>(gpu, &qb), "{bk} hc_write_norm xq (clear {clear})");
            assert_eq!(bits(down(gpu, &ra)), bits(down(gpu, &rb)), "{bk} hc_write_norm streams (clear {clear})");
            assert_eq!(bits(down(gpu, &xa)), bits(down(gpu, &xb)), "{bk} hc_write_norm norm (clear {clear})");
            assert_eq!(bits(down(gpu, &oa)), bits(down(gpu, &ob)), "{bk} hc_write_norm out (clear {clear})");
            assert!(down::<u32>(gpu, &cnt).iter().all(|&c| c == 0), "{bk} hc_write_norm leaves cnt at 0");
        }
        let (xn, g) = (xs(nt * hc * n + 7)[7..].to_vec(), xs(nt * hc * n + 3)[3..].iter().map(|v| 120.0 * v).collect::<Vec<f32>>());
        let (xnb, gb) = (up(gpu, &xn), up(gpu, &g));
        let q = n + n / 8;
        let (oa, qa) = (gpu.zeros::<f32>(nt * n).unwrap(), gpu.zeros::<u8>(nt * q).unwrap());
        gpu.hc_mix(xnb.addr(), gb.addr(), oa.addr(), n, hc, nt).unwrap();
        gpu.quant_xq(oa.addr(), n, n, nt, qa.addr()).unwrap();
        let (ob, qb) = (gpu.zeros::<f32>(nt * n).unwrap(), gpu.zeros::<u8>(nt * q).unwrap());
        gpu.hc_mix_q(xnb.addr(), gb.addr(), ob.addr(), n, hc, nt, qb.addr()).unwrap();
        assert_eq!(bits(down(gpu, &oa)), bits(down(gpu, &ob)), "{bk} hc_mix_q out");
        assert_eq!(down::<u8>(gpu, &qa), down::<u8>(gpu, &qb), "{bk} hc_mix_q xq");
    }
}

#[test]
fn hc_injection_same_x_matches_fresh_quantization() {
    let (nt, cols, rank, hc) = (65, 8192, 256, 4);
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        let upload = |rows, seed| {
            let data = random_tensor(GgmlType::Q8_0, rows, cols, seed);
            gpu.upload(&Tensor { ty: GgmlType::Q8_0, rows, cols, data: &data, scale: 1.0 }).unwrap()
        };
        let (proj, inj) = (upload(rank, 31), upload(hc, 47));
        let x = up(gpu, &xs(nt * cols));
        let lo = gpu.zeros::<f32>(nt * rank).unwrap();
        let a = gpu.zeros::<f32>(nt * hc).unwrap();
        let b = gpu.zeros::<f32>(nt * hc).unwrap();
        gpu.gemm_dense(&proj, nt, x.addr(), cols, lo.addr(), rank, 0).unwrap();
        gpu.gemm_dense(&inj, nt, x.addr(), cols, a.addr(), hc, SAME_X).unwrap();
        gpu.gemm_dense(&inj, nt, x.addr(), cols, b.addr(), hc, 0).unwrap();
        assert_eq!(down::<f32>(gpu, &a), down::<f32>(gpu, &b), "{bk} injection");
    }
}

/// `hc_up_mix_q` (the `up` GEMV of a hyper-connection read and `hc_mix_q` in one launch) gives the bits of the GEMV
/// then `hc_mix_q`, the mixed rows and their quantized copy, for 1 and 3 tokens and a tensor scale other than 1.
#[test]
fn hc_up_mix_q_matches_gemv_then_hc_mix_q() {
    let (n, hc, rank, q) = (2048, 4, 256, 2048 + 2048 / 8);
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let data = random_tensor(GgmlType::Q8_0, hc * n, rank, 31);
        let w = gpu.upload(&Tensor { ty: GgmlType::Q8_0, rows: hc * n, cols: rank, data: &data, scale: 0.375 }).unwrap();
        for nt in [1, 3] {
            let lo = up(gpu, &xs(nt * rank + 3)[3..]);
            let xn = up(gpu, &xs(nt * hc * n + 7)[7..]);
            let (ob, qb) = (gpu.zeros::<f32>(nt * n).unwrap(), gpu.zeros::<u8>(nt * q).unwrap());
            if !gpu.hc_up_mix_q(&w, lo.addr(), xn.addr(), ob.addr(), n, hc, nt, qb.addr()).unwrap() { eprintln!("SKIP: {bk} has no hc_up_mix_q"); break; }
            let (g, oa, qa) = (gpu.zeros::<f32>(nt * hc * n).unwrap(), gpu.zeros::<f32>(nt * n).unwrap(), gpu.zeros::<u8>(nt * q).unwrap());
            if nt == 1 { gpu.gemv(&w, lo.addr(), g.addr()).unwrap(); } else { gpu.gemvn(&w, lo.addr(), rank, g.addr(), hc * n, nt).unwrap(); }
            gpu.hc_mix_q(xn.addr(), g.addr(), oa.addr(), n, hc, nt, qa.addr()).unwrap();
            let gv = down::<f32>(gpu, &g);
            eprintln!("{bk} {nt} tokens: g in [{:.2}, {:.2}]", gv.iter().cloned().fold(f32::MAX, f32::min), gv.iter().cloned().fold(f32::MIN, f32::max));
            assert_eq!(bits(down(gpu, &oa)), bits(down(gpu, &ob)), "{bk} hc_up_mix_q out ({nt} tokens)");
            assert_eq!(down::<u8>(gpu, &qa), down::<u8>(gpu, &qb), "{bk} hc_up_mix_q xq ({nt} tokens)");
        }
    }
}

/// An F16 weight (InstinctRazor-Qwen3.5-122B has two, `blk.0.attn_gate` and `blk.0.ssm_out`) uploads as F32 and gives
/// the products of the F16 values through the decode and prefill paths.
#[test]
fn f16_weight_uploads_as_f32() {
    let (rows, cols) = (96, 512);
    let w: Vec<f32> = xs(rows * cols).iter().map(|v| v * 3.0).collect();
    let data: Vec<u8> = w.iter().flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes()).collect();
    let t = Tensor { ty: GgmlType::F16, rows, cols, data: &data, scale: 1.0 };
    let wf: Vec<f32> = w.iter().map(|v| half::f16::from_f32(*v).to_f32()).collect();
    let nt = 40;
    let x = xs(nt * cols);
    let want: Vec<f32> = (0..nt * rows).map(|i| {
        let (m, r) = (i / rows, i % rows);
        (0..cols).map(|c| wf[r * cols + c] as f64 * x[m * cols + c] as f64).sum::<f64>() as f32
    }).collect();
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        // Default `upload()` treats weights conservatively as `WeightUse::Other` (F32 for F16)
        // so raw-pointer non-matrix consumers (e.g. multi-row conv weights) never receive F16.
        let dt_other = gpu.upload(&t).unwrap();
        assert_eq!(dt_other.ty, gpu.weight_storage_type(GgmlType::F16, WeightUse::Other), "{bk}");
        let dt = gpu.upload_with_use(&t, WeightUse::Matrix).unwrap();
        assert_eq!(dt.ty, gpu.weight_storage_type(GgmlType::F16, WeightUse::Matrix), "{bk}");
        let dx = up(gpu, &x);
        let dy = gpu.zeros::<f32>(rows).unwrap();
        gpu.gemv(&dt, dx.addr(), dy.addr()).unwrap();
        let e = rel_l2(&down::<f32>(gpu, &dy), &want[..rows]);
        assert!(e <= 1e-5, "{bk} gemv rel err {e}");
        let dy = gpu.zeros::<f32>(4 * rows).unwrap();
        gpu.gemvn(&dt, dx.addr(), cols, dy.addr(), rows, 4).unwrap();
        let e = rel_l2(&down::<f32>(gpu, &dy), &want[..4 * rows]);
        assert!(e <= 1e-5, "{bk} gemvn rel err {e}");
        let dy = gpu.zeros::<f32>(nt * rows).unwrap();
        gpu.gemm_dense(&dt, nt, dx.addr(), cols, dy.addr(), rows, 0).unwrap();
        // The prefill path converts x and w to f16; the decode paths above read them as f32.
        let wantg: Vec<f32> = (0..nt * rows).map(|i| {
            let (m, r) = (i / rows, i % rows);
            (0..cols).map(|c| f16_in(bk, wf[r * cols + c]) as f64 * f16_in(bk, x[m * cols + c]) as f64).sum::<f64>() as f32
        }).collect();
        let e = rel_l2(&down::<f32>(gpu, &dy), &wantg);
        eprintln!("{bk}: gemm_dense rel err {e:.2e}");
        assert!(e <= 1e-5, "{bk} gemm_dense rel err {e}");
    }
}

/// Exercise logical warp scans across both halves of wave64, with tied QSA scores.
#[test]
fn qsa_selection_orders_tied_blocks() {
    let (nbs, top) = (2048usize, 73usize);
    let sst = 1 + 4 * top;
    for (bk, gpu) in common::backends() {
        let g = &*gpu;
        let q = up(g, &vec![1.0f32; 512]);
        let pool = up(g, &(0..nbs).flat_map(|b| std::iter::repeat_n((b % 50) as f32, 128)).collect::<Vec<_>>());
        let scores = g.zeros::<f32>(nbs).unwrap();
        let selected = g.zeros::<i32>(sst).unwrap();
        let step = up(g, &[(4 * nbs - 1) as i32, 0]);
        g.qsa_select(q.addr(), pool.addr(), scores.addr(), selected.addr(), 0, step.addr(), 0, 1, nbs, top, sst, 0, 0, false).unwrap();
        let mut blocks: Vec<usize> = (0..nbs).collect();
        blocks.sort_by_key(|b| (std::cmp::Reverse(b % 50), *b));
        blocks.truncate(top);
        blocks.sort_unstable();
        let want: Vec<i32> = blocks.iter().flat_map(|b| (0..4).map(move |k| (4 * b + k) as i32)).collect();
        let got = down::<i32>(g, &selected);
        assert_eq!(got[0], (4 * top) as i32, "{bk}: count");
        assert_eq!(&got[1..], want.as_slice(), "{bk}: selection");
    }
}

/// The QSA tile skip (CUDA): with a sparse mask the masked prefill loads and walks only the key tiles some row of the
/// 64-query block can see. The warps skip every other tile anyway, so the output must be the full sweep's to the bit
/// (`STRATA_QSA_TILE_SKIP=0`). Deep and shallow starts, a chunk that is not a multiple of 64 (padding rows), rows that
/// see a few scattered blocks, rows that see whole words, rows that see nothing but their own block, and a block of
/// rows that sees nothing. Only CUDA has the skip; on another backend both runs take the full sweep.
#[test]
fn attn_prefill_qsa_tile_skip_matches_full_sweep() {
    if let Some(dump_path) = std::env::var_os("STRATA_TEST_QSA_SKIP_OUT") {
        let mut entries = Vec::new();
        for (bk, gpu) in common::backends() {
            let gpu = &*gpu;
            for &(pos0, t, nh, nkv, hd) in &[(9000usize, 100usize, 16usize, 2usize, 256usize), (300, 64, 8, 2, 128), (5000, 130, 8, 1, 64)] {
                let n = (pos0 + t) * nkv * hd;
                let (kf, vf) = (xs(n), xs(n + 5)[5..].to_vec());
                let (dk, dv) = (gpu.zeros::<u16>(n).unwrap(), gpu.zeros::<u16>(n).unwrap());
                let step = up(gpu, &[pos0 as i32]);
                let zero = up(gpu, &[0i32]);
                gpu.kv_store(up(gpu, &kf).addr(), up(gpu, &vf).addr(), dk.addr(), dv.addr(), nkv * hd, pos0 + t, zero.addr(), hd).unwrap();
                let q: Vec<f32> = xs(t * nh * hd + 3)[3..].iter().map(|v| 4.0 * v).collect();
                let dq = up(gpu, &q);
                let scale = 1.0 / (hd as f32).sqrt();
                let mw = (pos0 + t).div_ceil(128);
                let rows = t.next_multiple_of(64);
                // Rows past `t` (padding) get bits too: the kernel reads them, so the tile list must include them.
                let mut pat = vec![0u32; rows * mw];
                let mut h = 0x9e37_79b9u32;
                // The first 64-row block of the t = 130 case sees no tile at all (an all-zero mask): the block loads
                // nothing and must still write what the full sweep writes.
                let blank = if t > 128 { 64 } else { 0 };
                for r in blank..rows {
                    let p = pos0 + r.min(t - 1);
                    let blocks = p / 4 + 1;
                    pat[r * mw + p / 128] |= 1 << ((p / 4) & 31);  // its own block
                    if r % 7 == 3 { continue; }  // a few rows see only their own block
                    for _ in 0..12 {
                        h ^= h << 13; h ^= h >> 17; h ^= h << 5;
                        let b = (h as usize) % blocks;
                        pat[r * mw + b / 32] |= 1 << (b % 32);
                    }
                    if r % 5 == 0 { pat[r * mw + (h as usize) % (p / 128 + 1)] = u32::MAX; }  // a whole word
                }
                let dpat = up(gpu, &pat);
                let buf = gpu.zeros::<f32>(t * nh * hd).unwrap();
                gpu.attn_prefill_m(dq.addr(), dk.addr(), dv.addr(), 0, buf.addr(), step.addr(), t, nh, nkv, hd, scale,
                    dpat.addr(), mw, 0, 0).unwrap();
                entries.push((format!("{bk}: pos0 {pos0} t {t} hd {hd}"), down::<f32>(gpu, &buf)));
            }
        }
        write_f32_dump(std::path::Path::new(&dump_path), &entries);
        return;
    }

    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let p0 = std::env::temp_dir().join(format!("strata-qsa-skip-0-{}-{stamp}.bin", std::process::id()));
    let p1 = std::env::temp_dir().join(format!("strata-qsa-skip-1-{}-{stamp}.bin", std::process::id()));
    let p0s = p0.to_string_lossy().into_owned();
    let p1s = p1.to_string_lossy().into_owned();
    run_isolated_kernel_test(
        "attn_prefill_qsa_tile_skip_matches_full_sweep",
        &[("STRATA_QSA_TILE_SKIP", "0"), ("STRATA_TEST_QSA_SKIP_OUT", &p0s)],
    );
    run_isolated_kernel_test(
        "attn_prefill_qsa_tile_skip_matches_full_sweep",
        &[("STRATA_QSA_TILE_SKIP", "1"), ("STRATA_TEST_QSA_SKIP_OUT", &p1s)],
    );
    let out0 = read_f32_dump(&p0);
    let out1 = read_f32_dump(&p1);
    let _ = std::fs::remove_file(&p0);
    let _ = std::fs::remove_file(&p1);
    assert_eq!(out0.len(), out1.len(), "QSA tile skip case count mismatch");
    for ((k0, v0), (k1, v1)) in out0.iter().zip(&out1) {
        assert_eq!(k0, k1);
        let diff = v0.iter().zip(v1).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(diff, 0, "{k0}: {diff} outputs differ from the full sweep in their bits");
        assert!(v1.iter().any(|v| *v != 0.0), "{k0}: nothing was written");
    }
}

/// Prefill attention on a quantized K/V cache gives the same bits every launch. The HIP WMMA kernel staged the P * V
/// results over the score tile of the next warp and, with q8 K/V, had no block barrier before them, so identical
/// inputs gave different outputs from run to run. Masked (QSA) and unmasked, an f16 cache as the control.
#[test]
fn attn_prefill_q8_kv_is_repeatable() {
    let lock = common::gpu_lock();
    for kv in ["f16", "q8"] {
        let _kv = common::EnvVar::set(&lock, "STRATA_KV", kv);
        for (bk, gpu) in common::backends() {
            let gpu = &*gpu;
            for &(pos0, t, nh, nkv, hd) in &[(0usize, 3000usize, 16usize, 2usize, 256usize), (1000, 2048, 16, 2, 256), (300, 130, 8, 2, 128)] {
                let n = (pos0 + t) * nkv * hd;
                let (kf, vf) = (xs(n), xs(n + 5)[5..].to_vec());
                let (dk, dv) = (gpu.zeros::<u16>(n).unwrap(), gpu.zeros::<u16>(n).unwrap());
                // The gate half of a gated Q (rows of 2 * hd per head), as the model passes it.
                let dgate = up(gpu, &xs(t * nh * 2 * hd + 7)[7..]);
                let step = up(gpu, &[pos0 as i32]);
                let zero = up(gpu, &[0i32]);
                gpu.kv_store(up(gpu, &kf).addr(), up(gpu, &vf).addr(), dk.addr(), dv.addr(), nkv * hd, pos0 + t, zero.addr(), hd).unwrap();
                let q: Vec<f32> = xs(t * nh * hd + 3)[3..].iter().map(|v| 4.0 * v).collect();
                let dq = up(gpu, &q);
                let scale = 1.0 / (hd as f32).sqrt();
                let mw = (pos0 + t).div_ceil(128);
                let rows = t.next_multiple_of(64);
                let mut pat = vec![0u32; rows * mw];
                let mut h = 0x9e37_79b9u32;
                for r in 0..rows {
                    let p = pos0 + r.min(t - 1);
                    let blocks = p / 4 + 1;
                    pat[r * mw + p / 128] |= 1 << ((p / 4) & 31);
                    for _ in 0..12 {
                        h ^= h << 13; h ^= h >> 17; h ^= h << 5;
                        let b = (h as usize) % blocks;
                        pat[r * mw + b / 32] |= 1 << (b % 32);
                    }
                }
                let dpat = up(gpu, &pat);
                for (masked, gated, qm, mwv) in [(false, false, 0u64, 0usize), (true, false, dpat.addr(), mw), (true, true, dpat.addr(), mw)] {
                    let mut first: Option<Vec<f32>> = None;
                    for rep in 0..8 {
                        let buf = gpu.zeros::<f32>(t * nh * hd).unwrap();
                        gpu.attn_prefill_m(dq.addr(), dk.addr(), dv.addr(), if gated { dgate.addr() } else { 0 }, buf.addr(), step.addr(), t, nh, nkv, hd, scale, qm, mwv, 0, 0).unwrap();
                        let out = down::<f32>(gpu, &buf);
                        match &first {
                            None => {
                                assert!(out.iter().any(|v| *v != 0.0), "{bk} kv {kv}: nothing was written");
                                first = Some(out);
                            }
                            Some(f) => {
                                let diff = f.iter().zip(&out).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                                assert_eq!(diff, 0, "{bk} kv {kv} pos0 {pos0} t {t} hd {hd} masked {masked} gated {gated}: launch {rep} differs from launch 0 in {diff} of {} outputs", out.len());
                            }
                        }
                    }
                }
            }
        }
    }
}

/// A prefill chunk (16 rows or more) scores with `qsa_score_s`; one row a call (decode) takes `qsa_score`. Both must
/// give the same bits: every score, and so every cell list the select makes from them. Rows below and past `top`
/// blocks, and chunks that leave a partial last `qsa_score_s` CTA.
#[test]
fn qsa_chunk_kernels_match_per_row_kernels() {
    let (nbs, top) = (4096usize, 512usize);
    let sst = 1 + 4 * top + 4;  // as the model sizes it: room for the partial last block of each row
    let q_all = xs(40 * 512 + 11)[11..].to_vec();
    let keys = xs(nbs * 128 + 29)[29..].to_vec();
    for (bk, gpu) in common::backends() {
        let g = &*gpu;
        let pool = up(g, &keys);
        // The first rows of the low start have `top` blocks or fewer (no selection), the later ones cross it.
        for (rows, p0) in [(20usize, 4 * top - 8), (24, 4 * nbs - 31), (40, 3 * nbs + 5)] {
            let q = up(g, &q_all[..rows * 512]);
            let step = up(g, &[p0 as i32, 0]);
            let (s_chunk, l_chunk) = (g.zeros::<f32>(rows * nbs).unwrap(), g.zeros::<i32>(rows * sst).unwrap());
            g.qsa_select(q.addr(), pool.addr(), s_chunk.addr(), l_chunk.addr(), 0, step.addr(), 0, rows, nbs, top, sst, 0, 0, false).unwrap();
            let (s_row, l_row) = (g.zeros::<f32>(rows * nbs).unwrap(), g.zeros::<i32>(rows * sst).unwrap());
            for i in 0..rows {
                g.qsa_select(q.addr() + (4 * 512 * i) as u64, pool.addr(), s_row.addr() + (4 * nbs * i) as u64,
                    l_row.addr() + (4 * sst * i) as u64, 0, step.addr(), i, 1, nbs, top, sst, 0, 0, false).unwrap();
            }
            let (a, b) = (down::<f32>(g, &s_chunk), down::<f32>(g, &s_row));
            let diff = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            assert_eq!(diff, 0, "{bk}: {rows} rows from {p0}: {diff} scores differ in their bits");
            assert!(a.iter().any(|&x| x > 0.0), "{bk}: {rows} rows from {p0}: no score was written");
            let (la, lb) = (down::<i32>(g, &l_chunk), down::<i32>(g, &l_row));
            for r in 0..rows {
                let (x, y) = (&la[r * sst..(r + 1) * sst], &lb[r * sst..(r + 1) * sst]);
                let n = if y[0] < 0 { 1 } else { 1 + y[0] as usize };
                assert_eq!(&x[..n], &y[..n], "{bk}: {rows} rows from {p0}: row {r} selects other cells");
            }
        }
    }
}

/// `idx_scores_cm` (Vulkan with f16 cooperative matrices, a prefill chunk's sparse-attention scores). QSA's against
/// `qsa_score` (8 rows a call; rounding both inputs to f16 moves a score of these by about 3e-4): rows below and past `top` blocks, a partial last block, more than one dispatch of 64
/// rows. NemoChonk's against f64 sums: keys on the f16 grid, queries from 1e-6 to 3e5 (past f16's range), weights of both
/// signs; the error is relative to the magnitude of the products, with and without what the rounding of the queries left. No
/// score past a row's last visible key is written.
#[test]
fn idx_scores_cm_match_f32() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let mut seed = 77u64;
    let mut rand = |n: usize, scale: f32| -> Vec<f32> { (0..n).map(|_| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 2.0 * scale }).collect() };
    let unwritten = |x: f32| x.to_bits() == f32::NAN.to_bits();

    let (nbs, top) = (12000usize, 512usize);
    let sst = 1 + 4 * top + 4;
    let pool = up(g, &rand(nbs * 128, 1.7));
    for (rows, p0) in [(20usize, 4 * top - 8), (64, 4 * nbs - 66), (70, 3 * nbs + 5)] {
        let (q, step) = (up(g, &rand(rows * 512, 1.7)), up(g, &[p0 as i32 - 3, 0]));
        let (cm, f32s, sel) = (up(g, &vec![f32::NAN; rows * nbs]), up(g, &vec![f32::NAN; rows * nbs]), g.zeros::<i32>(rows * sst).unwrap());
        if !vk.idx_scores_cm(q.addr(), None, pool.addr(), cm.addr(), step.addr(), 3, rows, nbs, top).unwrap() {
            return eprintln!("SKIP: the device has no f16 cooperative matrices");
        }
        for r in (0..rows).step_by(8) {
            g.qsa_select(q.addr() + (4 * 512 * r) as u64, pool.addr(), f32s.addr() + (4 * nbs * r) as u64, sel.addr(), 0, step.addr(),
                3 + r, 8.min(rows - r), nbs, top, sst, 0, 0, false).unwrap();
        }
        let (a, b) = (down::<f32>(g, &cm), down::<f32>(g, &f32s));
        let (mut worst, mut n) = (0f32, 0usize);
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(unwritten(*x), unwritten(*y), "{rows} rows from {p0}: row {} block {}: {x} against {y}", i / nbs, i % nbs);
            if !unwritten(*y) { worst = worst.max((x - y).abs() / y.abs().max(1.0)); n += 1; }
        }
        eprintln!("QSA, {rows} rows from {p0}: {n} scores, largest error {worst:.1e}");
        assert!(n > 0 && worst < 5e-3, "{rows} rows from {p0}: error {worst}");
    }

    let (nk, nt, scale) = (3001usize, 70usize, 0.25f32);
    let k: Vec<f32> = rand(nk * 128, 1.0).iter().map(|&x| half::f16::from_f32(x).to_f32()).collect();
    let kb = up(g, &k.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect::<Vec<u16>>());
    for size in [1e-6f32, 1.0, 300.0, 3e5] {
        let q = rand(nt * 512, size);
        let w: Vec<f32> = rand(nt * 4, 0.1).iter().enumerate().map(|(i, x)| (1.0 + x) * [1.0, -1.0][i % 2]).collect();
        // With what the rounding of the queries left, and without it (fast mode). Without it a query is off by at most 2^-11 of
        // itself, and over the 128 products of a head and the 4 heads such errors mostly cancel: an RMS of about 1e-5 of the products.
        for (int8, limit) in [(false, 1e-6), (true, 1e-4)] {
            rusting_strata::nemochonk::forward::force_int8(Some(int8));
            let (qb, wb, out) = (up(g, &q), up(g, &w), up(g, &vec![0u32; nt * nk]));
            assert!(vk.idx_scores_cm(qb.addr(), Some((wb.addr(), scale)), kb.addr(), out.addr(), 0, nk - nt, nt, nk, 0).unwrap());
            let got = down::<u32>(g, &out);
            let mut worst = 0f64;
            for t in 0..nt {
                for j in 0..nk {
                    let v = got[t * nk + j];
                    // Key 0 is a NaN's: no score has it.
                    if j > nk - nt + t { assert_eq!(v, 0, "row {t}: key {j} was written"); continue; }
                    let (mut sum, mut mag) = (0f64, 0f64);
                    for h in 0..4 {
                        let (d, m) = q[(t * 4 + h) * 128..][..128].iter().zip(&k[j * 128..][..128])
                            .map(|(a, b)| *a as f64 * *b as f64).fold((0f64, 0f64), |(s, m), x| (s + x, m + x.abs()));
                        let wh = w[t * 4 + h] as f64 * scale as f64;
                        sum += d.max(0.0) * wh;
                        mag += m * wh.abs();
                    }
                    let s = f32::from_bits(if v >> 31 != 0 { v ^ 0x80000000 } else { !v });
                    worst = worst.max((s as f64 - sum).abs() / mag);
                }
            }
            eprintln!("NemoChonk, queries of {size:e}, int8 {int8}: largest error {worst:.1e} of the products");
            assert!(worst < limit, "queries of {size:e}, int8 {int8}: error {worst:e}");
            // The two must differ: else one of them did not run.
            assert!(!int8 || worst > 1e-6, "queries of {size:e}: as close without the rest as with it");
        }
    }
    rusting_strata::nemochonk::forward::force_int8(None);
}

/// A deep decode or verify step may select with the backend's multi-block kernels (`par`, HIP's `qsa_sel_*`): the cell
/// lists must be the one-block `qsa_select`'s, cell for cell. Random scores at two depths, 1 and 3 rows, a depth that
/// is not a multiple of the slice size; scores tied in groups; a threshold of exactly 0, with its ties in every slice;
/// a K/V window that moves the first competing block; rows at `top` blocks or fewer next to one past it.
#[test]
fn qsa_parallel_select_matches_single_block() {
    let top = 512usize;
    let sst = 1 + 4 * top + 4;
    let q_rand = xs(3 * 512 + 7)[7..].to_vec();
    let keys = xs(16384 * 128 + 13)[13..].to_vec();
    let ones = vec![1.0f32; 3 * 512];
    let tied: Vec<f32> = (0..4096).flat_map(|b| std::iter::repeat_n((b % 50) as f32, 128)).collect();
    let zeros: Vec<f32> = (0..4096).flat_map(|b| std::iter::repeat_n(if b % 16 == 0 { 1.0f32 } else { -1.0 }, 128)).collect();
    // (name, queries, pooled keys, blocks, first position, rows, window, rows that select)
    let cases: [(&str, &[f32], &[f32], usize, usize, usize, usize, usize); 9] = [
        ("random 4096", &q_rand, &keys, 4096, 4 * 4096 - 1, 1, 0, 1),
        ("random 4096, 3 rows", &q_rand, &keys, 4096, 4 * 4096 - 3, 3, 0, 3),
        ("random 16384", &q_rand, &keys, 16384, 4 * 16384 - 1, 1, 0, 1),
        ("random 16384, 3 rows", &q_rand, &keys, 16384, 4 * 16384 - 3, 3, 0, 3),
        ("random 4001", &q_rand, &keys, 4096, 4 * 4001 + 1, 3, 0, 3),
        ("tied", &ones, &tied, 4096, 4 * 4096 - 3, 3, 0, 3),
        ("zero threshold", &ones, &zeros, 4096, 4 * 4096 - 3, 3, 0, 3),
        ("window", &q_rand, &keys, 4096, 4 * 4096 - 3, 3, 4 * 3000 + 2, 3),
        ("dense rows", &q_rand, &keys, 4096, 4 * top + 1, 3, 0, 1),
    ];
    for (bk, gpu) in common::backends() {
        let g = &*gpu;
        for &(name, qv, kv, nbs, p0, rows, win, sparse) in &cases {
            let (q, pool, step) = (up(g, &qv[..rows * 512]), up(g, &kv[..nbs * 128]), up(g, &[p0 as i32, 0]));
            let lists = |par: bool| {
                let (score, sel) = (g.zeros::<f32>(rows * nbs).unwrap(), g.zeros::<i32>(rows * sst).unwrap());
                g.qsa_select(q.addr(), pool.addr(), score.addr(), sel.addr(), 0, step.addr(), 0, rows, nbs, top, sst, 0, win, par).unwrap();
                down::<i32>(g, &sel)
            };
            let (one, par) = (lists(false), lists(true));
            assert_eq!((0..rows).filter(|r| one[r * sst] >= 0).count(), sparse, "{bk}: {name}: rows that select");
            for r in 0..rows {
                assert_eq!(&par[r * sst..(r + 1) * sst], &one[r * sst..(r + 1) * sst], "{bk}: {name}: row {r} selects other cells");
            }
        }
    }
}

/// Decode attention with attention sinks and a sliding window: the sink adds one softmax logit with a zero value,
/// and the window drops keys before `pos - win + 1`.
#[test]
fn attn_decode_sink_and_window_match_cpu() {
    let (pos0, nh, nkv, hd, win) = (5usize, 4usize, 1usize, 64usize, 2usize);
    let n = (pos0 + 1) * nkv * hd;
    let (kf, vf, q, sink) = (xs(n), xs(n + 13)[13..].to_vec(), xs(nh * hd), [0.2f32, -0.4, 0.7, 0.0]);
    for (bk, gpu) in common::backends() {
        let g = &*gpu;
        eprintln!("backend {bk}");
        let (dk, dv) = (g.zeros::<u16>(n).unwrap(), g.zeros::<u16>(n).unwrap());
        let store_step = up(g, &[0i32]);
        g.kv_store(up(g, &kf).addr(), up(g, &vf).addr(), dk.addr(), dv.addr(), nkv * hd, pos0 + 1, store_step.addr(), hd).unwrap();
        let step = up(g, &[pos0 as i32]);
        let (dq, dsink) = (up(g, &q), up(g, &sink));
        let out = g.zeros::<f32>(nh * hd).unwrap();
        let part = g.zeros::<f32>(nh * ATT_SPLITS * (hd + 2)).unwrap();
        // F16 cache values, as the kernels read them.
        let k16: Vec<f32> = kf.iter().map(|&v| f16r(v)).collect();
        let v16: Vec<f32> = vf.iter().map(|&v| f16r(v)).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let want: Vec<f32> = (0..nh).flat_map(|h| {
            let g = h / (nh / nkv);
            let s: Vec<f32> = (pos0 + 1 - win..=pos0).map(|p| {
                (0..hd).map(|d| q[h * hd + d] * k16[(p * nkv + g) * hd + d]).sum::<f32>() * scale
            }).chain([sink[h]]).collect();
            let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = s.iter().map(|v| (v - mx).exp()).collect();
            let l: f32 = e.iter().sum();
            (0..hd).map(|d| {
                let keys = pos0 + 1 - win;
                let acc: f32 = (0..win).map(|j| e[j] * v16[((keys + j) * nkv + g) * hd + d]).sum();
                acc / l
            }).collect::<Vec<f32>>()
        }).collect();
        for gq_min in [ATT_GQA_MIN, 0] {
            g.attn_decode_gq(dq.addr(), dk.addr(), dv.addr(), 0, out.addr(), part.addr(), step.addr(),
                             nh, nkv, hd, scale, gq_min, 1, dsink.addr(), win).unwrap();
            let got = down::<f32>(g, &out);
            let e = rel_l2(&got, &want);
            eprintln!("attn_decode sink+win nh {nh} nkv {nkv} hd {hd} gq_min {gq_min}: rel err {e:.2e}");
            // --llama-numerics rounds q and the V accumulator to f16 (about 2e-4 here).
            assert!(e <= 1e-3, "attn_decode sink+win gq_min {gq_min}: rel err {e}");
        }
    }
}

/// Prefill attention with sinks and a sliding window, compared to the same softmax computed on the CPU.
#[test]
fn attn_prefill_sink_and_window_match_cpu() {
    let (pos0, t, nh, nkv, hd, win) = (4usize, 4usize, 4usize, 1usize, 64usize, 3usize);
    let n = (pos0 + t) * nkv * hd;
    let (kf, vf, q, sink) = (xs(n), xs(n + 17)[17..].to_vec(), xs(t * nh * hd), [0.3f32, -0.2, 0.5, -0.9]);
    for (bk, gpu) in common::backends() {
        let g = &*gpu;
        eprintln!("backend {bk}");
        let (dk, dv) = (g.zeros::<u16>(n).unwrap(), g.zeros::<u16>(n).unwrap());
        let store_step = up(g, &[0i32]);
        g.kv_store(up(g, &kf).addr(), up(g, &vf).addr(), dk.addr(), dv.addr(), nkv * hd, pos0 + t, store_step.addr(), hd).unwrap();
        let step = up(g, &[pos0 as i32]);
        let (dq, dsink) = (up(g, &q), up(g, &sink));
        let out = gpu.zeros::<f32>(t * nh * hd).unwrap();
        g.attn_prefill_m(dq.addr(), dk.addr(), dv.addr(), 0, out.addr(), step.addr(), t, nh, nkv, hd,
                         1.0 / (hd as f32).sqrt(), 0, 0, dsink.addr(), win).unwrap();
        let k16: Vec<f32> = kf.iter().map(|&v| f16r(v)).collect();
        let v16: Vec<f32> = vf.iter().map(|&v| f16r(v)).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let want: Vec<f32> = (0..t * nh).flat_map(|r| {
            let (i, h) = (r / nh, r % nh);
            let g = h / (nh / nkv);
            let last = pos0 + i;
            let first = (last + 1).saturating_sub(win);
            let s: Vec<f32> = (first..=last).map(|p| {
                (0..hd).map(|d| q[r * hd + d] * k16[(p * nkv + g) * hd + d]).sum::<f32>() * scale
            }).chain([sink[h]]).collect();
            let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = s.iter().map(|v| (v - mx).exp()).collect();
            let l: f32 = e.iter().sum();
            (0..hd).map(|d| {
                let acc: f32 = (first..=last).enumerate().map(|(j, p)| e[j] * v16[(p * nkv + g) * hd + d]).sum();
                acc / l
            }).collect::<Vec<f32>>()
        }).collect();
        let got = down::<f32>(g, &out);
        let e = rel_l2(&got, &want);
        eprintln!("attn_prefill sink+win nh {nh} nkv {nkv} hd {hd}: rel err {e:.2e}");
        assert!(e <= 2e-3, "attn_prefill sink+win: rel err {e}");
    }
}

/// Sigmoid routing: scores are sigmoid(logit), then the top-k weights are renormalized and scaled.
#[test]
fn router_topk_sigmoid_matches_cpu() {
    let (n, k, t) = (17usize, 4usize, 3usize);
    let logits = xs(t * n);
    for (bk, gpu) in common::backends() {
        let g = &*gpu;
        eprintln!("backend {bk}");
        let (dl, ids, w) = (up(g, &logits), g.zeros::<i32>(t * k).unwrap(), g.zeros::<f32>(t * k).unwrap());
        g.router_topk(dl.addr(), n, k, 1.5, ids.addr(), w.addr(), t, true).unwrap();
        let (gids, gw) = (down::<i32>(g, &ids), down::<f32>(g, &w));
        for row in 0..t {
            let p: Vec<f32> = logits[row * n..(row + 1) * n].iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
            let mut top: Vec<(usize, f32)> = (0..n).map(|i| (i, p[i])).collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            top.truncate(k);
            let sum: f32 = top.iter().map(|x| x.1).sum::<f32>().max(6.103515625e-5);
            let mut want: Vec<(i32, f32)> = top.iter().map(|&(i, v)| (i as i32, v / sum * 1.5)).collect();
            want.sort_by_key(|x| x.0);
            let mut got: Vec<(i32, f32)> = (0..k).map(|j| (gids[row * k + j], gw[row * k + j])).collect();
            got.sort_by_key(|x| x.0);
            assert_eq!(got.len(), want.len());
            for ((gi, gv), (wi, wv)) in got.iter().zip(&want) {
                assert_eq!(gi, wi, "expert ids row {row}");
                assert!((gv - wv).abs() <= 1e-5, "weight {gv} vs {wv} row {row}");
            }
        }
    }
}

#[test]
fn minicpm5_cuda_projections_match_individual_gemv() {
    for (name, gpu) in common::backends() {
        if name != "cuda" { continue; }
        let g = &*gpu;
        let matrix = |ty, rows, cols, seed| {
            GpuTensor::new(ty, rows, cols, up(g, &random_tensor(ty, rows, cols, seed)))
        };
        let x = up(g, &xs(4096));
        let xq = g.zeros::<u8>(4096 * 9 / 8).unwrap();
        let check = |w: &GpuTensor, dst: &rusting_strata::backend::Buf| {
            let reference = g.zeros::<f32>(w.rows).unwrap();
            g.gemv(w, x.addr(), reference.addr()).unwrap();
            let a = down::<f32>(g, &reference);
            let b = down::<f32>(g, dst);
            assert!(a.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()), "{:?} {}x{}", w.ty, w.rows, w.cols);
        };
        g.quant_xq(x.addr(), 2048, 2048, 1, xq.addr()).unwrap();
        let q = matrix(GgmlType::Q4K, 4096, 2048, 42);
        let k = matrix(GgmlType::Q4K, 256, 2048, 43);
        let gate = matrix(GgmlType::Q4K, 4096, 2048, 44);
        for ty in [GgmlType::Q4K, GgmlType::Q6K] {
            let v = matrix(ty, 256, 2048, 45);
            let w = [&q, &k, &v, &gate];
            let out = w.map(|m| g.zeros::<f32>(m.rows).unwrap());
            assert!(g.minicpm5_qkvg(w, xq.addr(), out.each_ref().map(|b| b.addr())).unwrap());
            for (m, dst) in w.into_iter().zip(&out) { check(m, dst); }
        }
        let o = matrix(GgmlType::Q4K, 2048, 4096, 46);
        let dst = g.zeros::<f32>(o.rows).unwrap();
        g.quant_xq(x.addr(), o.cols, o.cols, 1, xq.addr()).unwrap();
        g.gemvq(&o, x.addr(), o.cols, xq.addr(), dst.addr(), o.rows, 1).unwrap();
        check(&o, &dst);
    }
}

#[test]
fn minicpm5_cuda_rotates_heads_and_packs_gate() {
    for (name, gpu) in common::backends() {
        if name != "cuda" { continue; }
        let g = &*gpu;
        let (nh, nkv, hd, nt) = (32, 2, 128, 3);
        let step = up(g, &[32765i32, 1]);
        let gate = xs(nh * hd * nt);
        let dg = up(g, &gate);
        for nr in [64, 128] {
            let heads = |n| up(g, &xs(n * hd * nt));
            let (q, k, qr, kr) = (heads(nh), heads(nkv), heads(nh), heads(nkv));
            let packed = g.zeros::<f32>(2 * gate.len()).unwrap();
            assert!(g.minicpm5_rope(q.addr(), k.addr(), dg.addr(), packed.addr(), hd, nh, nkv, nt, nr, step.addr(), 10000.).unwrap());
            for (dst, reference, n) in [(&q, &qr, nh), (&k, &kr, nkv)] {
                g.rope_neox(reference.addr(), hd, nt * n, n, nr, step.addr(), 10000.).unwrap();
                let (a, b) = (down::<f32>(g, dst), down::<f32>(g, reference));
                assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "nr={nr}, heads={n}");
            }
            for (pair, src) in down::<f32>(g, &packed).chunks_exact(2 * hd).zip(gate.chunks_exact(hd)) {
                assert_eq!(&pair[hd..], src);
            }
        }
    }
}

#[test]
fn minicpm5_cuda_experts_match_generic() {
    for (name, gpu) in common::backends() {
        if name != "cuda" { continue; }
        let g = &*gpu;
        let ids = up(g, &[2i32, 0, 1, -1, 0, 2, 1, 1, 0, 2, 2, 0, 1, 1, 0, 2]);
        for (ty, rows, cols, pair) in [(GgmlType::Q4K, 512, 2048, true),
                                       (GgmlType::Q4K, 2048, 512, false),
                                       (GgmlType::Q6K, 2048, 512, false)] {
            let planes = if pair { 2 } else { 1 };
            let nt = if pair { 1 } else { 16 };
            let stride = rows * ty.row_bytes(cols as u64);
            let weights = up(g, &random_tensor(ty, 3 * planes * rows, cols, 751));
            let x = up(g, &xs(nt * cols));
            let xq = g.zeros::<u8>(nt * cols * 9 / 8).unwrap();
            g.quant_xq(x.addr(), cols, cols, nt, xq.addr()).unwrap();
            let run = |q| {
                let out = g.zeros::<f32>(16 * planes * rows).unwrap();
                let second = pair.then_some(((3 * stride) as i64, (16 * rows * 4) as i64));
                g.moe_gemv(ty, rows, cols, weights.addr(), stride, ids.addr(), 16, x.addr(), cols,
                           16 / nt, out.addr(), second, q).unwrap();
                down::<f32>(g, &out)
            };
            let (a, b) = (run(0), run(xq.addr()));
            assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "{ty:?} {cols}");
        }
    }
}

/// MiniCPM5 ranks with a bias but weights with the unbiased sigmoid probabilities, and gates attention separately.
#[test]
fn minicpm5_cuda_router_and_gate_match_cpu() {
    minicpm5_router_and_gate(17, 4, 3);
    minicpm5_router_and_gate(160, 16, 3);
}

fn minicpm5_router_and_gate(n: usize, k: usize, t: usize) {
    let logits = xs(t * n);
    let bias: Vec<f32> = (0..n).map(|i| ((i * 7 % n) as f32 - 8.0) * 0.12).collect();
    for (bk, gpu) in common::backends() {
        if bk != "cuda" { continue; }
        let g = &*gpu;
        let (dl, db) = (up(g, &logits), up(g, &bias));
        let table = up(g, &(0..n as i32).collect::<Vec<_>>());
        let step = up(g, &[0i32, 1]);
        let (ids, slots) = (g.zeros::<i32>(t*k).unwrap(), g.zeros::<i32>(t*k).unwrap());
        let (weights, wh) = (g.zeros::<f32>(t*k).unwrap(), g.zeros::<f32>(t*k).unwrap());
        g.minicpm5_moe_route(dl.addr(), db.addr(), n, k, 1.5, table.addr(), ids.addr(), weights.addr(), slots.addr(), wh.addr(),
                             0, 0, 0, 0, step.addr(), t, 0, 0, 0).unwrap();
        let (got_ids, got_slots) = (down::<i32>(g, &ids), down::<i32>(g, &slots));
        let (got_w, got_wh) = (down::<f32>(g, &weights), down::<f32>(g, &wh));
        let (prefill_ids, prefill_w) = (g.zeros::<i32>(t*k).unwrap(), g.zeros::<f32>(t*k).unwrap());
        g.minicpm5_router_topk(dl.addr(), db.addr(), n, k, 1.5, prefill_ids.addr(), prefill_w.addr(), t).unwrap();
        assert_eq!(down::<i32>(g, &prefill_ids), got_ids);
        for (a, b) in down::<f32>(g, &prefill_w).iter().zip(&got_w) { assert!((a-b).abs() < 1e-6); }
        for row in 0..t {
            let p: Vec<f32> = logits[row*n..(row+1)*n].iter().map(|&v| 1.0/(1.0+(-v).exp())).collect();
            let mut top: Vec<usize> = (0..n).collect();
            top.sort_by(|&a, &b| (p[b]+bias[b]).total_cmp(&(p[a]+bias[a])).then(a.cmp(&b)));
            top.truncate(k);
            let sum: f32 = top.iter().map(|&i| p[i]).sum();
            let mut want: Vec<_> = top.into_iter().map(|i| (i as i32, 1.5*p[i]/sum)).collect();
            let mut got: Vec<_> = (0..k).map(|j| (got_ids[row*k+j], got_w[row*k+j])).collect();
            want.sort_by_key(|x| x.0);
            got.sort_by_key(|x| x.0);
            for ((gi, gw), (wi, ww)) in got.iter().zip(&want) {
                assert_eq!(gi, wi, "expert id row {row}");
                assert!((gw-ww).abs() < 1e-5, "weight row {row}");
            }
        }
        assert_eq!(got_ids, got_slots);
        assert_eq!(got_w, got_wh);
        // A missing scale means 1.0, and tiny probabilities use the same denominator clamp as decode.
        let tiny = up(g, &vec![-30.0f32; t*n]);
        g.minicpm5_router_topk(tiny.addr(), db.addr(), n, k, 0.0, prefill_ids.addr(), prefill_w.addr(), t).unwrap();
        let expected = (1.0f32 / (1.0 + 30.0f32.exp())) / 6.103515625e-5;
        for w in down::<f32>(g, &prefill_w) { assert!((w-expected).abs() < expected*1e-4, "tiny probability: {w} vs {expected}"); }
        let x = xs(33);
        let gate = xs(37)[4..].to_vec();
        let (dx, dg) = (up(g, &x), up(g, &gate));
        g.sigmoid_mul(dx.addr(), dg.addr(), x.len()).unwrap();
        for ((a, &v), &z) in down::<f32>(g, &dx).iter().zip(&x).zip(&gate) {
            assert!((a - v / (1.0 + (-z).exp())).abs() < 1e-6);
        }
    }
}

/// Muse Glimmer's fused Q/K RMSNorm + adjacent-pair (NORM) RoPE and attention sigmoid gate against CPU reference.
/// Tests both rotated (`base > 0`) and unrotated (`base == 0`) paths at a large position where f32 angles diverge.
#[test]
fn rms_norm_rope_pairs_and_sigmoid_mul_match_cpu() {
    for (bk, gpu) in common::backends() {
        if !gpu.has_rope_pairs() {
            eprintln!("SKIP: {bk}: has_rope_pairs()=false");
            continue;
        }
        let g = &*gpu;
        let (n, per, nt, pos, eps) = (128usize, 16usize, 5usize, 1_000_003usize, 1e-5f32);
        let x: Vec<f32> = (0..n * per * nt).map(|i| ((i * 7919 % 2003) as f32 - 1001.0) / 300.0).collect();
        let w: Vec<f32> = (0..n).map(|i| 0.5 + i as f32 / 100.0).collect();
        let gw = up(g, &w);
        for base in [10_000.0f32, 500_000.0f32, 0.0f32] {
            let mut want = vec![0.0f32; x.len()];
            for (r, (o, v)) in want.chunks_exact_mut(n).zip(x.chunks_exact(n)).enumerate() {
                rusting_strata::ops::rms_norm(v, &w, eps, o);
                if base > 0.0 {
                    rusting_strata::ops::rope_norm(o, n, pos + r / per, base);
                }
            }
            let gx = up(g, &x);
            g.rms_norm_rope_pairs(gx.addr(), gw.addr(), n, per * nt, per, eps, pos, base).unwrap();
            let got = down::<f32>(g, &gx);
            let max_abs = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            eprintln!("{bk} rms_norm_rope_pairs base={base} pos={pos} max_abs={max_abs:.3e}");
            assert!(got.iter().all(|v| v.is_finite()), "{bk}: non-finite rms_norm_rope_pairs output");
            assert!(max_abs < 1e-5, "{bk} base={base}: max |diff| {max_abs:.3e}");
        }
        let sx = xs(513);
        let sg = xs(517)[4..].to_vec();
        let (dx, dg) = (up(g, &sx), up(g, &sg));
        g.sigmoid_mul(dx.addr(), dg.addr(), sx.len()).unwrap();
        let got_s = down::<f32>(g, &dx);
        let max_abs_s = got_s.iter().zip(&sx).zip(&sg)
            .map(|((a, &v), &z)| (a - v / (1.0 + (-z).exp())).abs())
            .fold(0.0f32, f32::max);
        eprintln!("{bk} sigmoid_mul n={} max_abs={max_abs_s:.3e}", sx.len());
        assert!(got_s.iter().all(|v| v.is_finite()), "{bk}: non-finite sigmoid_mul output");
        assert!(max_abs_s < 1e-6, "{bk} sigmoid_mul: max |diff| {max_abs_s:.3e}");
    }
}

/// `idx_score` (GigaChat 4 indexer) bit for bit against the host sum in the same order, on a shape with partial tiles.
#[test]
fn idx_score_matches_cpu() {
    let (nt, nk, nh, hd) = (19usize, 70usize, 3usize, 128usize);
    let (q, k, w) = (xs(nt * nh * hd), xs(nk * hd), xs(nt * nh));
    for (bk, gpu) in common::backends() {
        let g = &*gpu;
        let (dq, dk, dw, out) = (up(g, &q), up(g, &k), up(g, &w), g.zeros::<f32>(nt * nk).unwrap());
        if g.idx_score(dq.addr(), dw.addr(), dk.addr(), out.addr(), nt, nk, nh, hd).is_err() { continue; }
        eprintln!("backend {bk}");
        let got = down::<f32>(g, &out);
        for t in 0..nt {
            for j in 0..nk {
                let mut s = 0f32;
                for h in 0..nh {
                    let qr = &q[(t * nh + h) * hd..][..hd];
                    let d = qr.iter().zip(&k[j * hd..][..hd]).fold(0f32, |d, (a, b)| a.mul_add(*b, d));
                    s = d.max(0.0).mul_add(w[t * nh + h], s);
                }
                assert_eq!(got[t * nk + j].to_bits(), s.to_bits(), "t {t} key {j}");
            }
        }
    }
}

/// The Inkling 2 decode kernels against the host formulas of `inkling2::forward` (`mix`, `control`, `convolve`,
/// `clip`, `attention`), written out here on small shapes.
#[test]
fn ink_kernels_match_reference() {
    let h16 = |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect() };
    let r16 = |v: &[f32]| -> Vec<f32> { v.iter().map(|&x| f16r(x)).collect() };
    let rms = |x: &[f32], eps: f32| -> Vec<f32> {
        let s = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
        x.iter().map(|v| v * s).collect()
    };
    let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        // Depth mix: 3 blocks and the stream, 2 queries.
        let (n, nb, nq) = (520, 3, 2);
        let (blocks, cur, q) = (xs(nb * n), xs(n + 7)[7..].to_vec(), xs(nq * n + 3)[3..].to_vec());
        let states: Vec<Vec<f32>> = blocks.chunks(n).chain([&cur[..]]).map(|s| rms(s, 1e-6)).collect();
        let mut want = vec![0f32; nq * n];
        for (q, o) in q.chunks(n).zip(want.chunks_mut(n)) {
            let sc: Vec<f32> = states.iter().map(|s| dot(s, q) / (n as f32).sqrt()).collect();
            let mx = sc.iter().cloned().fold(f32::MIN, f32::max);
            let z: f32 = sc.iter().map(|s| (s - mx).exp()).sum();
            for (s, l) in states.iter().zip(&sc) { for (o, s) in o.iter_mut().zip(s) { *o += (l - mx).exp() / z * s; } }
        }
        let (db, dc, dq, out) = (up(gpu, &blocks), up(gpu, &cur), up(gpu, &q), gpu.zeros::<f32>(nq * n).unwrap());
        if backend_lacks_optional_op(bk, "ink_kernels") {
            eprintln!("SKIP: {bk} ink_kernels (not implemented on {bk})");
            continue;
        }
        gpu.ink_mix(db.addr(), nb, dc.addr(), dq.addr(), nq, out.addr(), n).unwrap();
        let e = rel_l2(&down::<f32>(gpu, &out), &want);
        assert!(e < 1e-5, "{bk} ink_mix {e}");

        // Loop controllers: 3 controllers of rank 5 on one shared input and on three.
        let (rank, count) = (5, 3);
        let (down_w, gain, forget) = (xs(count * rank * 2 * n), xs(count * rank * n + 1)[1..].to_vec(), xs(count * rank * n + 2)[2..].to_vec());
        let (ins, msg) = (xs(count * n + 5)[5..].to_vec(), xs(count * n + 9)[9..].to_vec());
        let (dd, dg, df) = (up(gpu, &h16(&down_w)), up(gpu, &h16(&gain)), up(gpu, &h16(&forget)));
        let (di, dm, gate, out) = (up(gpu, &ins), up(gpu, &msg), gpu.zeros::<f32>(count * rank).unwrap(), gpu.zeros::<f32>(count * n).unwrap());
        let (down_w, gain, forget) = (r16(&down_w), r16(&gain), r16(&forget));
        for nins in [1, 3] {
            let mut want = vec![];
            for j in 0..count {
                let (c, m) = (&ins[j.min(nins - 1) * n..][..n], &msg[j * n..][..n]);
                let cat = [rms(c, 1e-6), rms(m, 1e-6)].concat();
                let g: Vec<f32> = (0..rank).map(|r| dot(&down_w[(j * rank + r) * 2 * n..][..2 * n], &cat)).collect();
                for i in 0..n {
                    let (a, f) = (0..rank).fold((0f32, 0f32), |s, r| (s.0 + g[r] * gain[(j * rank + r) * n + i], s.1 + g[r] * forget[(j * rank + r) * n + i]));
                    want.push(c[i] - f.tanh() * c[i] + a.tanh() * m[i]);
                }
            }
            gpu.ink_ctrl(dd.addr(), dg.addr(), df.addr(), di.addr(), nins, dm.addr(), gate.addr(), out.addr(), n, rank, count).unwrap();
            let e = rel_l2(&down::<f32>(gpu, &out), &want);
            assert!(e < 1e-4, "{bk} ink_ctrl {nins} {e}");
        }

        // Convolution over three tokens, with and without the taps of a head; the history advances.
        let (n, nc, per) = (300, 4, 100);
        let (w, taps) = (xs(n * nc), xs(n / per * nc + 11)[11..].to_vec());
        let (dw, dt, hist, dx) = (up(gpu, &w), up(gpu, &taps), gpu.zeros::<f32>((nc - 1) * n).unwrap(), gpu.zeros::<f32>(n).unwrap());
        for with in [false, true] {
            gpu.memset(&hist).unwrap();
            let mut past = vec![vec![0f32; n]; nc - 1];
            for t in 0..3 {
                let x = xs(n + t * 13 + 1)[t * 13 + 1..].to_vec();
                past.push(x.clone());
                let want: Vec<f32> = (0..n).map(|c| {
                    let mut o: f32 = (0..nc).map(|k| past[t + k][c] * w[c * nc + k]).sum();
                    if with { o += (0..nc).map(|lag| past[t + nc - 1 - lag][c] * taps[c / per * nc + lag]).sum::<f32>(); }
                    (x[c] + o) / ((if with { 2 * nc } else { nc } + 1) as f32).sqrt()
                }).collect();
                gpu.put(&x, &dx, 0).unwrap();
                gpu.ink_conv(dx.addr(), dw.addr(), if with { dt.addr() } else { 0 }, hist.addr(), dx.addr(), n, nc, per).unwrap();
                let e = rel_l2(&down::<f32>(gpu, &dx), &want);
                assert!(e < 1e-5, "{bk} ink_conv taps {with} token {t} {e}");
            }
        }

        // Clip: scaled rows capped at an L2 norm, and rows scaled to an RMS of 1, also stored as f16.
        for (w, rows, thr, mul, scaled) in [(16, 5, 0.9f32, 1.3f32, true), (128, 3, 3.0, 1.0, false), (64, 4, 0.0, 1.0, false)] {
            let (x, sc) = (xs(w * rows + 4)[4..].to_vec(), xs(w * rows + 30)[30..].to_vec());
            let mut want: Vec<f32> = if scaled { x.iter().zip(&sc).map(|(x, s)| x * s).collect() } else { x.clone() };
            for row in want.chunks_mut(w) {
                let ss = dot(row, row);
                let f = if thr > 0.0 { (thr / (ss.sqrt() + 1e-6)).min(1.0) } else { 1.0 / (ss / w as f32 + 1e-5).sqrt() } * mul;
                for v in row { *v *= f; }
            }
            let (dx, ds, dst) = (up(gpu, &x), up(gpu, &sc), gpu.zeros::<u16>(w * rows).unwrap());
            gpu.ink_clip(dx.addr(), if scaled { ds.addr() } else { 0 }, w, rows, thr, 1e-5, mul, dst.addr()).unwrap();
            let got = down::<f32>(gpu, &dx);
            let e = rel_l2(&got, &want);
            assert!(e < 1e-5, "{bk} ink_clip {w} {thr} {e}");
            let halves: Vec<f32> = down::<u16>(gpu, &dst).iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();
            assert!(rel_l2(&halves, &want) < 1e-3, "{bk} ink_clip f16 {w}");
        }

        // Attention over a ring of 300 rows whose newest is row 37: 6 heads on 2 key heads, 4 bias channels over
        // the nearest 100 rows.
        let (rows, at, nh, nkv, hd, nr, ext) = (300, 37, 6, 2, 64, 4, 100);
        let (q, r, sink, g) = (xs(nh * hd), xs(nh * nr + 1)[1..].to_vec(), xs(nh + 2)[2..].to_vec(), xs(nh * hd + 3)[3..].to_vec());
        let (k, v, bias) = (xs(rows * nkv * hd + 5)[5..].to_vec(), xs(rows * nkv * hd + 6)[6..].to_vec(), xs(ext * nr + 7)[7..].to_vec());
        let (dk, dv) = (up(gpu, &h16(&k)), up(gpu, &h16(&v)));
        let (k, v) = (r16(&k), r16(&v));
        let mut want = vec![0f32; nh * hd];
        for h in 0..nh {
            let kh = h / (nh / nkv);
            let lg: Vec<f32> = (0..rows).map(|i| {
                let dist = (at + rows - i) % rows;
                let b = if dist < ext { dot(&r[h * nr..][..nr], &bias[dist * nr..][..nr]) } else { 0.0 };
                dot(&q[h * hd..][..hd], &k[(i * nkv + kh) * hd..][..hd]) / (hd as f32).sqrt() + b - sink[h]
            }).collect();
            let mx = lg.iter().cloned().fold(0f32, f32::max);
            let z: f32 = (-mx).exp() + lg.iter().map(|s| (s - mx).exp()).sum::<f32>();
            for (i, s) in lg.iter().enumerate() {
                for c in 0..hd { want[h * hd + c] += (s - mx).exp() / z * v[(i * nkv + kh) * hd + c]; }
            }
            for c in 0..hd { want[h * hd + c] /= 1.0 + (-g[h * hd + c]).exp(); }
        }
        let (dq, dr, ds, dg, db) = (up(gpu, &q), up(gpu, &r), up(gpu, &sink), up(gpu, &g), up(gpu, &bias));
        let (sc, out) = (gpu.zeros::<f32>(nh * rows.div_ceil(64) * (hd + 2)).unwrap(), gpu.zeros::<f32>(nh * hd).unwrap());
        gpu.ink_attn(dq.addr(), dr.addr(), ds.addr(), dg.addr(), dk.addr(), dv.addr(), db.addr(), sc.addr(), out.addr(), rows, at, nh, nkv, hd, nr, ext).unwrap();
        let e = rel_l2(&down::<f32>(gpu, &out), &want);
        assert!(e < 1e-5, "{bk} ink_attn {e}");

        // The weighted sum of the expert outputs on top of the CPU's part.
        let (ne, n) = (5, 300);
        let (d, wts, cpu) = (xs(ne * n), xs(ne + 3)[3..].to_vec(), xs(n + 8)[8..].to_vec());
        let want: Vec<f32> = (0..n).map(|c| cpu[c] + (0..ne).map(|e| wts[e] * d[e * n + c]).sum::<f32>()).collect();
        let (dd, dw, dc, acc) = (up(gpu, &d), up(gpu, &wts), up(gpu, &cpu), gpu.zeros::<f32>(n).unwrap());
        gpu.ink_ffn_sum(acc.addr(), dd.addr(), dw.addr(), ne, n, dc.addr()).unwrap();
        let e = rel_l2(&down::<f32>(gpu, &acc), &want);
        assert!(e < 1e-6, "{bk} ink_ffn_sum {e}");
    }
}

#[test]
fn ink_pos_kernels_match_fixed_pos() {
    let xs = |n: usize| (0..n).map(|i| ((i as f32 * 0.37).sin() + (i as f32 * 0.13).cos()) * 0.4).collect::<Vec<_>>();
    let h16 = |v: &[f32]| v.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect::<Vec<_>>();
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        let (ring, nh, nkv, hd, nr, ext) = (100usize, 6usize, 2usize, 64usize, 4usize, 32usize);
        let q = xs(nh * hd);
        let k_init = xs(nkv * hd);
        let (r, sink, g) = (xs(nh * nr + 1)[1..].to_vec(), xs(nh + 2)[2..].to_vec(), xs(nh * hd + 3)[3..].to_vec());
        let (k, v, bias) = (xs(ring * nkv * hd + 5)[5..].to_vec(), xs(ring * nkv * hd + 6)[6..].to_vec(), xs(ext * nr + 7)[7..].to_vec());
        let k_scale = xs(nkv * hd + 9)[9..].to_vec();

        let (dq, dk_in_ref, dk_in_pos, dks) = (up(gpu, &q), up(gpu, &k_init), up(gpu, &k_init), up(gpu, &k_scale));
        let (dr, ds, dg, db) = (up(gpu, &r), up(gpu, &sink), up(gpu, &g), up(gpu, &bias));
        let (dk_ref, dv_ref) = (up(gpu, &h16(&k)), up(gpu, &h16(&v)));
        let (dk_pos, dv_pos) = (up(gpu, &h16(&k)), up(gpu, &h16(&v)));
        let dpos = gpu.zeros::<i32>(1).unwrap();
        let sc = gpu.zeros::<f32>(nh * 2 * (hd + 2)).unwrap();
        let (out_ref, out_pos) = (gpu.zeros::<f32>(nh * hd).unwrap(), gpu.zeros::<f32>(nh * hd).unwrap());

        for pos in [0usize, 65usize, 137usize] {
            let rows = (pos + 1).min(ring);
            let at = pos % ring;
            let max_rows = ((pos / 64 + 1) * 64).min(ring);

            gpu.put(&k_init, &dk_in_ref, 0).unwrap();
            gpu.put(&k_init, &dk_in_pos, 0).unwrap();
            gpu.put(&[pos as i32], &dpos, 0).unwrap();

            if backend_lacks_optional_op(bk, "ink_pos") {
                eprintln!("SKIP: {bk} ink_pos (not implemented on {bk})");
                break;
            }
            gpu.ink_clip_n(dk_in_ref.addr(), dks.addr(), hd, nkv, 1, 0.0, 1e-5, 1.0, dk_ref.addr(), at, ring, pos, 0.25, 4.0).unwrap();
            gpu.ink_clip_pos(dk_in_pos.addr(), dks.addr(), hd, nkv, 1, 0.0, 1e-5, 1.0, dk_pos.addr(), ring, dpos.addr(), 0.25, 4.0).unwrap();
            assert!(rel_l2(&down::<f32>(gpu, &dk_in_pos), &down::<f32>(gpu, &dk_in_ref)) < 1e-6, "{bk} ink_clip_pos k pos={pos}");
            assert_eq!(down::<u16>(gpu, &dk_pos), down::<u16>(gpu, &dk_ref), "{bk} ink_clip_pos dst pos={pos}");

            gpu.ink_attn(dq.addr(), dr.addr(), ds.addr(), dg.addr(), dk_ref.addr(), dv_ref.addr(), db.addr(), sc.addr(), out_ref.addr(), rows, at, nh, nkv, hd, nr, ext).unwrap();
            gpu.ink_attn_pos(dq.addr(), dr.addr(), ds.addr(), dg.addr(), dk_pos.addr(), dv_pos.addr(), db.addr(), sc.addr(), out_pos.addr(), max_rows, ring, dpos.addr(), nh, nkv, hd, nr, ext).unwrap();
            let e = rel_l2(&down::<f32>(gpu, &out_pos), &down::<f32>(gpu, &out_ref));
            assert!(e < 1e-6, "{bk} ink_attn_pos pos={pos} err={e}");
        }
    }
}

/// Non-unit per-tensor `scale` (NVFP4 `<stem>.scale` / ModelOpt `weight_scale_2`) multiplies dequant, gemv, gemvn,
/// gemvq2, gemv_rows, and prefill gemm_dense across act = 0, 1 (SwiGLU), and 2 (accumulate).
#[test]
fn tensor_scale_applies_to_all_gpu_ops() {
    let (rows, cols, nt, m) = (64usize, 256usize, 3usize, 130usize);
    let run = |bk: &str, g: &dyn Backend| {
        for (ty, scale_a, scale_b) in [(GgmlType::NVFP4, 0.375f32, -1.25f32), (GgmlType::F8E4M3, -0.625f32, 1.75f32)] {
            let da = random_tensor(ty, rows, cols, 100 + ty as u32);
            let db = random_tensor(ty, rows, cols, 200 + ty as u32);
            let ta = Tensor { ty, rows, cols, data: &da, scale: scale_a };
            let tb = Tensor { ty, rows, cols, data: &db, scale: scale_b };
            let ga = g.upload(&ta).unwrap();
            let gb = g.upload(&tb).unwrap();
            assert_eq!(ga.scale, scale_a, "{bk} {} upload scale", ty.name());

            // 1. dequant
            let dq = g.zeros::<f32>(rows * cols).unwrap();
            g.dequant(&ga, rows, dq.addr()).unwrap();
            let got = down::<f32>(g, &dq);
            let mut want = vec![0f32; rows * cols];
            for (r, out) in want.chunks_exact_mut(cols).enumerate() { ta.row(r, out); }
            let diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, nan_max);
            assert!(diff.is_finite() && diff <= 1e-5, "{bk} {} dequant scaled max diff {diff}", ty.name());

            // 2. gemv & gemvn
            let x = xs(nt * cols + 7)[7..].to_vec();
            let dx = up(g, &x);
            let dy = g.zeros::<f32>(rows).unwrap();
            g.gemv(&ga, dx.addr(), dy.addr()).unwrap();
            let mut wy0 = vec![0f32; rows];
            ta.matvec(&as_seen_for(g, ty, &x[..cols]), &mut wy0);
            assert!(rel_l2(&down::<f32>(g, &dy), &wy0) <= 1e-4, "{bk} {} gemv scaled", ty.name());

            let dyn_ = g.zeros::<f32>(nt * rows).unwrap();
            g.gemvn(&ga, dx.addr(), cols, dyn_.addr(), rows, nt).unwrap();
            let got_n = down::<f32>(g, &dyn_);
            for t_idx in 0..nt {
                let mut wt = vec![0f32; rows];
                ta.matvec(&as_seen_for(g, ty, &x[t_idx * cols..(t_idx + 1) * cols]), &mut wt);
                assert!(rel_l2(&got_n[t_idx * rows..(t_idx + 1) * rows], &wt) <= 1e-4, "{bk} {} gemvn scaled t={t_idx}", ty.name());
            }

            // 3. gemvq2 (paired matrices with distinct scales, xq == 0 and explicit xq != 0)
            let dya = g.zeros::<f32>(nt * rows).unwrap();
            let dyb = g.zeros::<f32>(nt * rows).unwrap();
            g.gemvq2(&ga, &gb, dx.addr(), cols, 0, dya.addr(), dyb.addr(), nt).unwrap();
            let (gota, gotb) = (down::<f32>(g, &dya), down::<f32>(g, &dyb));
            for t_idx in 0..nt {
                let (mut wa, mut wb) = (vec![0f32; rows], vec![0f32; rows]);
                ta.matvec(&as_seen_for(g, ty, &x[t_idx * cols..(t_idx + 1) * cols]), &mut wa);
                tb.matvec(&as_seen_for(g, ty, &x[t_idx * cols..(t_idx + 1) * cols]), &mut wb);
                assert!(rel_l2(&gota[t_idx * rows..(t_idx + 1) * rows], &wa) <= 1e-4, "{bk} {} gemvq2 a scaled", ty.name());
                assert!(rel_l2(&gotb[t_idx * rows..(t_idx + 1) * rows], &wb) <= 1e-4, "{bk} {} gemvq2 b scaled", ty.name());
            }
            if !ty.float_x() {
                let xq = g.zeros::<u8>(nt * cols * 9 / 8).unwrap();
                g.quant_xq(dx.addr(), cols, cols, nt, xq.addr()).unwrap();
                g.gemvq2(&ga, &gb, dx.addr(), cols, xq.addr(), dya.addr(), dyb.addr(), nt).unwrap();
                let (gota_q, gotb_q) = (down::<f32>(g, &dya), down::<f32>(g, &dyb));
                for t_idx in 0..nt {
                    let (mut wa, mut wb) = (vec![0f32; rows], vec![0f32; rows]);
                    ta.matvec(&as_seen(ty, &x[t_idx * cols..(t_idx + 1) * cols]), &mut wa);
                    tb.matvec(&as_seen(ty, &x[t_idx * cols..(t_idx + 1) * cols]), &mut wb);
                    assert!(rel_l2(&gota_q[t_idx * rows..(t_idx + 1) * rows], &wa) <= 1e-4, "{bk} {} gemvq2 xq a scaled", ty.name());
                    assert!(rel_l2(&gotb_q[t_idx * rows..(t_idx + 1) * rows], &wb) <= 1e-4, "{bk} {} gemvq2 xq b scaled", ty.name());
                }
            }

            // 4. gemv_rows (non-float quantized path)
            if g.supports_gemv_rows() && !ty.float_x() {
                let ids = [3i32, 0, 17, 63];
                let (di, dr) = (up(g, &ids), g.zeros::<f32>(ids.len()).unwrap());
                g.gemv_rows(&ga, dx.addr(), di.addr(), ids.len(), dr.addr()).unwrap();
                let want_r: Vec<f32> = ids.iter().map(|&r| wy0[r as usize]).collect();
                assert!(rel_l2(&down::<f32>(g, &dr), &want_r) <= 1e-4, "{bk} {} gemv_rows scaled", ty.name());
            }

            // 5. gemm_dense for act = 0, act = 1 (SwiGLU: silu(y) * (W x * scale)), act = 2 (y += W x * scale)
            let xm = xs(m * cols + 11)[11..].to_vec();
            let dxm = up(g, &xm);
            let mut base_y = vec![0f32; m * rows];
            let mut wr = vec![0f32; cols];
            for r in 0..rows {
                ta.row(r, &mut wr);
                for (i, xv) in xm.chunks(cols).enumerate() {
                    base_y[i * rows + r] = if g.mmq(ty) && cols % 128 == 0 {
                        wr.iter().zip(as_seen(ty, xv)).map(|(a, b)| a * b).sum()
                    } else {
                        wr.iter().zip(xv).map(|(a, b)| f16_in(bk, *a) * f16_in(bk, *b)).sum()
                    };
                }
            }
            for act in [0i32, 1, 2] {
                let init: Vec<f32> = xs(m * rows + 3)[3..].to_vec();
                let dym = up(g, &init);
                g.gemm_dense(&ga, m, dxm.addr(), cols, dym.addr(), rows, act).unwrap();
                let got_m = down::<f32>(g, &dym);
                let want_m: Vec<f32> = base_y.iter().zip(&init).map(|(&v, &y0)| match act {
                    0 => v,
                    1 => (y0 / (1.0 + (-y0).exp())) * v,
                    _ => y0 + v,
                }).collect();
                let e = rel_l2(&got_m, &want_m);
                assert!(e <= 5e-4, "{bk} {} gemm_dense act={act} scaled: rel err {e}", ty.name());
            }
        }
    };
    for (bk, gpu) in common::backends() {
        run(bk, &*gpu);
    }
    #[cfg(target_os = "macos")]
    {
        let _lock = common::gpu_lock();
        let default_xq = std::env::var("STRATA_METAL_XQ").ok().as_deref() == Some("1");
        if let Some(m) = common::metal_with_xq(!default_xq) {
            run(if !default_xq { "metal-xq" } else { "metal-f32x" }, &m);
        }
    }
}

#[test]
fn situ_q_and_softcap_match_reference() {
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        // Include n = 1152 (n % 256 != 0) as well as 256-aligned widths, both lb == 0 and lb > 0, and both null & per-row scale.
        for (n, rows, beta, lb, scaled) in [
            (1152usize, 8usize, 6.0f32, 0.0f32, false),
            (1024, 5, 4.0, 12.0, false),
            (1152, 4, 4.0, 12.0, true),
        ] {
            let y = xs(rows * 2 * n);
            let qbytes = rows * n + rows * (n / 32) * 4;
            let (dy1, dy2) = (up(gpu, &y), up(gpu, &y));
            let sc_buf = scaled.then(|| up(gpu, &(0..rows).map(|r| 0.35 + 0.4 * r as f32).collect::<Vec<_>>()));
            let sc_addr = sc_buf.as_ref().map_or(0, |b| b.addr());
            let (dq1, dq2) = (gpu.zeros::<u8>(qbytes).unwrap(), gpu.zeros::<u8>(qbytes).unwrap());
            gpu.situ(dy1.addr(), n, rows, sc_addr, beta, lb).unwrap();
            gpu.quant_xq(dy1.addr(), 2 * n, n, rows, dq1.addr()).unwrap();
            if backend_lacks_optional_op(bk, "situ_q") {
                eprintln!("SKIP: {bk} situ_q (not implemented on {bk})");
                break;
            }
            gpu.situ_q(dy2.addr(), n, rows, sc_addr, beta, lb, dq2.addr()).unwrap();
            assert_eq!(down::<u8>(gpu, &dq1), down::<u8>(gpu, &dq2), "{bk} situ_q mismatch n={n} rows={rows} lb={lb} scaled={scaled}");
        }
        let logits: Vec<f32> = xs(4097).into_iter().map(|v| v * 500.0).collect();
        let cap = 30.0f32;
        let want: Vec<f32> = logits.iter().map(|&v| cap * (v / cap).tanh()).collect();
        let dl = up(gpu, &logits);
        if backend_lacks_optional_op(bk, "softcap") {
            eprintln!("SKIP: {bk} softcap (not implemented on {bk})");
        } else {
            gpu.softcap(dl.addr(), logits.len(), cap).unwrap();
            let e = rel_l2(&down::<f32>(gpu, &dl), &want);
            assert!(e < 1e-6, "{bk} softcap rel_l2 {e}");
        }

        // Inkling 2 router (positive + negative biases, exact ties, multi-row) & ink_ffn_sum with cpu = 0.
        let (ne_r, k_r, rows_r, exp_scale) = (128usize, 8usize, 3usize, 2.5f32);
        let mut rlogits = xs(rows_r * ne_r);
        let mut bias: Vec<f32> = xs(ne_r + 17)[17..].iter().map(|&v| v * 3.0).collect();
        // Force an exact score tie between expert 5 and expert 42 on row 1 (lowest index 5 must win).
        rlogits[ne_r + 5] = 0.25;
        rlogits[ne_r + 42] = 0.25;
        bias[5] = -0.35;
        bias[42] = -0.35;
        let (dl_r, db_r) = (up(gpu, &rlogits), up(gpu, &bias));
        let gu_sc: Vec<f32> = (0..ne_r).map(|i| 0.5 + (i % 7) as f32 * 0.25).collect();
        let dn_sc: Vec<f32> = (0..ne_r).map(|i| 0.75 + (i % 5) as f32 * 0.3).collect();
        let (d_gu_sc, d_dn_sc) = (up(gpu, &gu_sc), up(gpu, &dn_sc));
        let (d_ids, d_wts, d_gsc) = (
            gpu.zeros::<i32>(rows_r * k_r).unwrap(),
            gpu.zeros::<f32>(rows_r * k_r).unwrap(),
            gpu.zeros::<f32>(rows_r * k_r).unwrap(),
        );
        for with_scales in [false, true] {
            if backend_lacks_optional_op(bk, "ink_route") {
                eprintln!("SKIP: {bk} ink_route (not implemented on {bk})");
                break;
            }
            gpu.ink_route(
                dl_r.addr(), db_r.addr(), d_ids.addr(), d_wts.addr(),
                if with_scales { d_gu_sc.addr() } else { 0 },
                if with_scales { d_dn_sc.addr() } else { 0 },
                if with_scales { d_gsc.addr() } else { 0 },
                ne_r, k_r, exp_scale, rows_r,
            ).unwrap();
            let got_ids = down::<i32>(gpu, &d_ids);
            let got_wts = down::<f32>(gpu, &d_wts);
            let got_gsc = down::<f32>(gpu, &d_gsc);
            for r in 0..rows_r {
                let probs: Vec<f32> = rlogits[r * ne_r..][..ne_r].iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
                let mut sel: Vec<usize> = (0..ne_r).collect();
                sel.sort_by(|&a, &b| (probs[b] + bias[b]).partial_cmp(&(probs[a] + bias[a])).unwrap().then(a.cmp(&b)));
                sel.truncate(k_r);
                let sum = sel.iter().map(|&e| probs[e]).sum::<f32>() + 1e-20;
                let want_ids: Vec<i32> = sel.iter().map(|&e| e as i32).collect();
                let want_wts: Vec<f32> = sel.iter().map(|&e| probs[e] / sum * exp_scale * if with_scales { dn_sc[e] } else { 1.0 }).collect();
                assert_eq!(&got_ids[r * k_r..][..k_r], &want_ids[..], "{bk} ink_route ids row {r} scaled={with_scales}");
                assert!(rel_l2(&got_wts[r * k_r..][..k_r], &want_wts) < 1e-5, "{bk} ink_route wts row {r} scaled={with_scales}");
                if with_scales {
                    let want_gsc: Vec<f32> = sel.iter().map(|&e| gu_sc[e]).collect();
                    assert_eq!(&got_gsc[r * k_r..][..k_r], &want_gsc[..], "{bk} ink_route gsc row {r}");
                }
            }
        }

        // ink_ffn_sum with cpu = 0 (100%-GPU MoE path).
        let (ne_s, n_s) = (8usize, 256usize);
        let (d_s, w_s) = (xs(ne_s * n_s), xs(ne_s + 5)[5..].to_vec());
        let want_s: Vec<f32> = (0..n_s).map(|c| (0..ne_s).map(|e| w_s[e] * d_s[e * n_s + c]).sum::<f32>()).collect();
        let (dd_s, dw_s, acc_s) = (up(gpu, &d_s), up(gpu, &w_s), gpu.zeros::<f32>(n_s).unwrap());
        if backend_lacks_optional_op(bk, "ink_ffn_sum") {
            eprintln!("SKIP: {bk} ink_ffn_sum (not implemented on {bk})");
        } else {
            gpu.ink_ffn_sum(acc_s.addr(), dd_s.addr(), dw_s.addr(), ne_s, n_s, 0).unwrap();
            assert!(rel_l2(&down::<f32>(gpu, &acc_s), &want_s) < 1e-6, "{bk} ink_ffn_sum null cpu");
        }
    }
}

/// Every batched prefill Inkling 2 kernel (`ink_mix_n`, `ink_ctrl_n`, `ink_conv_batch` for nt = 1..10,
/// `ink_clip_n` with log-scale + ring KV write, `ink_ffn_sum_n`, `ink_attn_prefill` full + SWA) matches
/// token-by-token decode kernels.
#[test]
fn ink_prefill_and_batch_match_decode() {
    'bk: for (bk, gpu) in common::backends() {
        let gpu = &*gpu;

        // 1. ink_mix_n ([nb][nt][n]) vs per-token ink_mix ([nb][n])
        let (nb, nq, n, nt) = (3usize, 4usize, 128usize, 5usize);
        let blocks = xs(nb * nt * n);
        let cur = xs(nt * n + 11)[11..].to_vec();
        let q = xs(nq * n + 3)[3..].to_vec();
        let mut want_mix = vec![0.0f32; nq * nt * n];
        for tok in 0..nt {
            let mut b1 = Vec::with_capacity(nb * n);
            for s in 0..nb { b1.extend_from_slice(&blocks[(s * nt + tok) * n..(s * nt + tok + 1) * n]); }
            let (db1, dc1, dq, do1) = (up(gpu, &b1), up(gpu, &cur[tok * n..(tok + 1) * n]), up(gpu, &q), gpu.zeros::<f32>(nq * n).unwrap());
            if backend_lacks_optional_op(bk, "ink_prefill") {
                eprintln!("SKIP: {bk} ink_prefill (not implemented on {bk})");
                continue 'bk;
            }
            gpu.ink_mix(db1.addr(), nb, dc1.addr(), dq.addr(), nq, do1.addr(), n).unwrap();
            let o1 = down::<f32>(gpu, &do1);
            for qid in 0..nq {
                want_mix[(qid * nt + tok) * n..(qid * nt + tok + 1) * n].copy_from_slice(&o1[qid * n..(qid + 1) * n]);
            }
        }
        let (db, dc, dq, dout) = (up(gpu, &blocks), up(gpu, &cur), up(gpu, &q), gpu.zeros::<f32>(nq * nt * n).unwrap());
        gpu.ink_mix_n(db.addr(), nb, dc.addr(), dq.addr(), nq, dout.addr(), n, nt).unwrap();
        assert!(rel_l2(&down::<f32>(gpu, &dout), &want_mix) < 1e-6, "{bk} ink_mix_n");

        // 2. ink_ctrl_n for both nins=1 and nins=count
        let (rank, count) = (4usize, 3usize);
        let down_w: Vec<u16> = xs(count * rank * 2 * n + 7)[7..].iter().map(|&v| half::f16::from_f32(v * 0.25).to_bits()).collect();
        let gain_w: Vec<u16> = xs(count * rank * n + 13)[13..].iter().map(|&v| half::f16::from_f32(v * 0.25).to_bits()).collect();
        let forget_w: Vec<u16> = xs(count * rank * n + 19)[19..].iter().map(|&v| half::f16::from_f32(v * 0.25).to_bits()).collect();
        let msg = xs(count * nt * n + 23)[23..].to_vec();
        for nins in [1usize, count] {
            let cur_c = xs(nins * nt * n + 31)[31..].to_vec();
            let mut want_ctrl = vec![0.0f32; count * nt * n];
            let (dd, dg, df) = (up(gpu, &down_w), up(gpu, &gain_w), up(gpu, &forget_w));
            let dgate1 = gpu.zeros::<f32>(count * rank).unwrap();
            for tok in 0..nt {
                let mut c1 = Vec::with_capacity(nins * n);
                for j in 0..nins { c1.extend_from_slice(&cur_c[(j * nt + tok) * n..(j * nt + tok + 1) * n]); }
                let mut m1 = Vec::with_capacity(count * n);
                for j in 0..count { m1.extend_from_slice(&msg[(j * nt + tok) * n..(j * nt + tok + 1) * n]); }
                let (dc1, dm1, do1) = (up(gpu, &c1), up(gpu, &m1), gpu.zeros::<f32>(count * n).unwrap());
                gpu.ink_ctrl(dd.addr(), dg.addr(), df.addr(), dc1.addr(), nins, dm1.addr(), dgate1.addr(), do1.addr(), n, rank, count).unwrap();
                let o1 = down::<f32>(gpu, &do1);
                for j in 0..count {
                    want_ctrl[(j * nt + tok) * n..(j * nt + tok + 1) * n].copy_from_slice(&o1[j * n..(j + 1) * n]);
                }
            }
            let (dcc, dmm, dgg, doo) = (up(gpu, &cur_c), up(gpu, &msg), gpu.zeros::<f32>(nt * count * rank).unwrap(), gpu.zeros::<f32>(count * nt * n).unwrap());
            gpu.ink_ctrl_n(dd.addr(), dg.addr(), df.addr(), dcc.addr(), nins, dmm.addr(), dgg.addr(), doo.addr(), n, rank, count, nt).unwrap();
            assert!(rel_l2(&down::<f32>(gpu, &doo), &want_ctrl) < 1e-6, "{bk} ink_ctrl_n nins={nins}");
        }

        // 3. ink_conv_batch across nt = 1..=10 (checks short nt < nc - 1 and long nt >= nc - 1 + hist advance)
        let (cn, nc, per) = (256usize, 4usize, 32usize);
        let nheads = cn / per;
        let cw = xs(cn * nc + 5)[5..].to_vec();
        let init_hist = xs((nc - 1) * cn + 9)[9..].to_vec();
        let (dcw, dhist_ref, dhist_bat) = (up(gpu, &cw), up(gpu, &init_hist), up(gpu, &init_hist));
        for bat_nt in [1usize, 2, 3, 5, 10] {
            let x_b = xs(bat_nt * cn + bat_nt * 7)[bat_nt * 7..].to_vec();
            let taps_b = xs(bat_nt * nheads * nc + bat_nt * 13)[bat_nt * 13..].to_vec();
            let mut want_conv = Vec::with_capacity(bat_nt * cn);
            for tok in 0..bat_nt {
                let dcur = up(gpu, &x_b[tok * cn..(tok + 1) * cn]);
                let dtap = up(gpu, &taps_b[tok * nheads * nc..(tok + 1) * nheads * nc]);
                let dout = gpu.zeros::<f32>(cn).unwrap();
                gpu.ink_conv(dcur.addr(), dcw.addr(), dtap.addr(), dhist_ref.addr(), dout.addr(), cn, nc, per).unwrap();
                want_conv.extend_from_slice(&down::<f32>(gpu, &dout));
            }
            let (dx_b, dtaps_b, dout_b) = (up(gpu, &x_b), up(gpu, &taps_b), gpu.zeros::<f32>(bat_nt * cn).unwrap());
            gpu.ink_conv_batch(dx_b.addr(), dcw.addr(), dtaps_b.addr(), dhist_bat.addr(), dout_b.addr(), cn, nc, per, bat_nt).unwrap();
            assert!(rel_l2(&down::<f32>(gpu, &dout_b), &want_conv) < 1e-6, "{bk} ink_conv_batch nt={bat_nt}");
            assert!(rel_l2(&down::<f32>(gpu, &dhist_bat), &down::<f32>(gpu, &dhist_ref)) < 1e-6, "{bk} ink_conv_batch hist nt={bat_nt}");
        }

        // 4. ink_clip_n with log_alpha + ring KV write + ink_attn_prefill (full & SWA) vs CPU & decode ink_attn
        let (nh, nkv, hd, nr, ext, kv_nt, pos0, win) = (4usize, 2usize, 64usize, 16usize, 8usize, 6usize, 3usize, 4usize);
        let q_clip_in = xs(kv_nt * nh * hd + 17)[17..].to_vec();
        let k_clip_in = xs(kv_nt * nkv * hd + 29)[29..].to_vec();
        let q_scale = xs(nh * hd + 41)[41..].to_vec();
        let (log_alpha, log_floor) = (0.35f32, 2.0f32);
        let (thr, eps, mul) = (0.0f32, 1e-6f32, 0.7f32);

        // Full ring >= pos0 + kv_nt
        let full_ring = 16usize;
        let dq_bat = up(gpu, &q_clip_in);
        let dk_bat = up(gpu, &k_clip_in);
        let dqs = up(gpu, &q_scale);
        let dk_kv_bat = gpu.zeros::<u16>(full_ring * nkv * hd).unwrap();
        let dq_ref = up(gpu, &q_clip_in);
        let dk_ref = up(gpu, &k_clip_in);
        let dk_kv_ref = gpu.zeros::<u16>(full_ring * nkv * hd).unwrap();
        gpu.ink_clip_n(dq_bat.addr(), dqs.addr(), hd, nh, kv_nt, thr, eps, mul, 0, 0, 1, pos0, log_alpha, log_floor).unwrap();
        gpu.ink_clip_n(dk_bat.addr(), 0, hd, nkv, kv_nt, 8.0, 0.0, 1.0, dk_kv_bat.addr(), pos0, full_ring, 0, 0.0, 1.0).unwrap();
        for tok in 0..kv_nt {
            let tm = 1.0 + log_alpha * (((pos0 + tok + 1) as f32) / log_floor).max(1.0).ln();
            gpu.ink_clip(dq_ref.addr() + (tok * nh * hd * 4) as u64, dqs.addr(), hd, nh, thr, eps, mul * tm, 0).unwrap();
            gpu.ink_clip(dk_ref.addr() + (tok * nkv * hd * 4) as u64, 0, hd, nkv, 8.0, 0.0, 1.0, dk_kv_ref.addr() + ((pos0 + tok) * nkv * hd * 2) as u64).unwrap();
        }
        assert!(rel_l2(&down::<f32>(gpu, &dq_bat), &down::<f32>(gpu, &dq_ref)) < 1e-6, "{bk} ink_clip_n q log");
        assert!(rel_l2(&down::<f32>(gpu, &dk_bat), &down::<f32>(gpu, &dk_ref)) < 1e-6, "{bk} ink_clip_n k");
        assert_eq!(down::<u16>(gpu, &dk_kv_bat), down::<u16>(gpu, &dk_kv_ref), "{bk} ink_clip_n kv");

        // Compare ink_attn_prefill against token-by-token ink_attn (seed prefill positions 0..pos0 too).
        let seed_q = xs(pos0 * nh * hd + 53)[53..].to_vec();
        let seed_r = xs(pos0 * nh * nr + 59)[59..].to_vec();
        let seed_k = xs(pos0 * nkv * hd + 61)[61..].to_vec();
        let seed_v = xs(pos0 * nkv * hd + 67)[67..].to_vec();
        let r_in = xs(kv_nt * nh * nr + 71)[71..].to_vec();
        let sink_in = xs(kv_nt * nh + 73)[73..].to_vec();
        let gate_in = xs(kv_nt * nh * hd + 79)[79..].to_vec();
        let bias_in = xs(ext * nr + 83)[83..].to_vec();
        let v_clip_in = xs(kv_nt * nkv * hd + 89)[89..].to_vec();

        // Full attention test: seed [0..pos0] then prefill [pos0..pos0+kv_nt]
        let kc_full = gpu.zeros::<u16>(full_ring * nkv * hd).unwrap();
        let vc_full = gpu.zeros::<u16>(full_ring * nkv * hd).unwrap();
        let dk_seed = up(gpu, &seed_k);
        let dv_seed = up(gpu, &seed_v);
        gpu.ink_clip_n(dk_seed.addr(), 0, hd, nkv, pos0, 8.0, 0.0, 1.0, kc_full.addr(), 0, full_ring, 0, 0.0, 1.0).unwrap();
        gpu.ink_clip_n(dv_seed.addr(), 0, hd, nkv, pos0, 0.0, 1e-6, 1.0, vc_full.addr(), 0, full_ring, 0, 0.0, 1.0).unwrap();
        gpu.ink_clip_n(up(gpu, &k_clip_in).addr(), 0, hd, nkv, kv_nt, 8.0, 0.0, 1.0, kc_full.addr(), pos0, full_ring, 0, 0.0, 1.0).unwrap();
        gpu.ink_clip_n(up(gpu, &v_clip_in).addr(), 0, hd, nkv, kv_nt, 0.0, 1e-6, 1.0, vc_full.addr(), pos0, full_ring, 0, 0.0, 1.0).unwrap();

        let (dr, dsink, dgate, dbias) = (up(gpu, &r_in), up(gpu, &sink_in), up(gpu, &gate_in), up(gpu, &bias_in));
        let dout_pre = gpu.zeros::<f32>(kv_nt * nh * hd).unwrap();
        gpu.ink_attn_prefill(
            dq_bat.addr(), dr.addr(), dsink.addr(), dgate.addr(), kc_full.addr(), vc_full.addr(), 0, 0, dbias.addr(), dout_pre.addr(),
            pos0, kv_nt, nh, nkv, hd, nr, ext, full_ring, 0,
        ).unwrap();
        let dsc = gpu.zeros::<f32>(nh * full_ring.div_ceil(64) * (hd + 2)).unwrap();
        let mut want_pre = Vec::with_capacity(kv_nt * nh * hd);
        for tok in 0..kv_nt {
            let at = pos0 + tok;
            let dout1 = gpu.zeros::<f32>(nh * hd).unwrap();
            gpu.ink_attn(
                dq_bat.addr() + (tok * nh * hd * 4) as u64,
                dr.addr() + (tok * nh * nr * 4) as u64,
                dsink.addr() + (tok * nh * 4) as u64,
                dgate.addr() + (tok * nh * hd * 4) as u64,
                kc_full.addr(), vc_full.addr(), dbias.addr(), dsc.addr(), dout1.addr(),
                at + 1, at, nh, nkv, hd, nr, ext,
            ).unwrap();
            want_pre.extend_from_slice(&down::<f32>(gpu, &dout1));
        }
        assert!(rel_l2(&down::<f32>(gpu, &dout_pre), &want_pre) < 1e-6, "{bk} ink_attn_prefill full");

        // SWA wrap test: ring = win, seed [0..pos0] in kc_swab/vc_swab, prefill [pos0..pos0+kv_nt] in kc_new/vc_new, then ring copy!
        let _ = (seed_q, seed_r);
        let kc_swa = gpu.zeros::<u16>(win * nkv * hd).unwrap();
        let vc_swa = gpu.zeros::<u16>(win * nkv * hd).unwrap();
        let kc_swab = gpu.zeros::<u16>(win * nkv * hd).unwrap();
        let vc_swab = gpu.zeros::<u16>(win * nkv * hd).unwrap();
        gpu.ink_clip_n(up(gpu, &seed_k).addr(), 0, hd, nkv, pos0, 8.0, 0.0, 1.0, kc_swab.addr(), 0, win, 0, 0.0, 1.0).unwrap();
        gpu.ink_clip_n(up(gpu, &seed_v).addr(), 0, hd, nkv, pos0, 0.0, 1e-6, 1.0, vc_swab.addr(), 0, win, 0, 0.0, 1.0).unwrap();
        let kc_new = gpu.zeros::<u16>(kv_nt * nkv * hd).unwrap();
        let vc_new = gpu.zeros::<u16>(kv_nt * nkv * hd).unwrap();
        gpu.ink_clip_n(up(gpu, &k_clip_in).addr(), 0, hd, nkv, kv_nt, 8.0, 0.0, 1.0, kc_new.addr(), 0, kv_nt, 0, 0.0, 1.0).unwrap();
        gpu.ink_clip_n(up(gpu, &v_clip_in).addr(), 0, hd, nkv, kv_nt, 0.0, 1e-6, 1.0, vc_new.addr(), 0, kv_nt, 0, 0.0, 1.0).unwrap();
        let dout_swa = gpu.zeros::<f32>(kv_nt * nh * hd).unwrap();
        gpu.ink_attn_prefill(
            dq_bat.addr(), dr.addr(), dsink.addr(), dgate.addr(), kc_swab.addr(), vc_swab.addr(), kc_new.addr(), vc_new.addr(), dbias.addr(), dout_swa.addr(),
            pos0, kv_nt, nh, nkv, hd, nr, ext, win, win,
        ).unwrap();
        // Copy last keep = min(kv_nt, win) rows from kc_new/vc_new into kc_swab/vc_swab at (pos0 + kv_nt - keep) % win.
        let keep = kv_nt.min(win);
        let src0 = kv_nt - keep;
        let dst0 = (pos0 + src0) % win;
        let first = keep.min(win - dst0);
        let rb = 2 * gpu.kv_words(nkv * hd, hd);
        gpu.dtod(&kc_new, src0 * rb, &kc_swab, dst0 * rb, first * rb).unwrap();
        gpu.dtod(&vc_new, src0 * rb, &vc_swab, dst0 * rb, first * rb).unwrap();
        if first < keep {
            gpu.dtod(&kc_new, (src0 + first) * rb, &kc_swab, 0, (keep - first) * rb).unwrap();
            gpu.dtod(&vc_new, (src0 + first) * rb, &vc_swab, 0, (keep - first) * rb).unwrap();
        }
        let mut want_swa = Vec::with_capacity(kv_nt * nh * hd);
        let all_k = [seed_k, k_clip_in].concat();
        let all_v = [seed_v, v_clip_in].concat();
        for abs_p in 0..pos0 + kv_nt {
            let dk1 = up(gpu, &all_k[abs_p * nkv * hd..(abs_p + 1) * nkv * hd]);
            let dv1 = up(gpu, &all_v[abs_p * nkv * hd..(abs_p + 1) * nkv * hd]);
            let at = abs_p % win;
            gpu.ink_clip(dk1.addr(), 0, hd, nkv, 8.0, 0.0, 1.0, kc_swa.addr() + (at * nkv * hd * 2) as u64).unwrap();
            gpu.ink_clip(dv1.addr(), 0, hd, nkv, 0.0, 1e-6, 1.0, vc_swa.addr() + (at * nkv * hd * 2) as u64).unwrap();
            if abs_p >= pos0 {
                let tok = abs_p - pos0;
                let rows = (abs_p + 1).min(win);
                let dout1 = gpu.zeros::<f32>(nh * hd).unwrap();
                gpu.ink_attn(
                    dq_bat.addr() + (tok * nh * hd * 4) as u64,
                    dr.addr() + (tok * nh * nr * 4) as u64,
                    dsink.addr() + (tok * nh * 4) as u64,
                    dgate.addr() + (tok * nh * hd * 4) as u64,
                    kc_swa.addr(), vc_swa.addr(), dbias.addr(), dsc.addr(), dout1.addr(),
                    rows, at, nh, nkv, hd, nr, ext,
                ).unwrap();
                want_swa.extend_from_slice(&down::<f32>(gpu, &dout1));
            }
        }
        assert!(rel_l2(&down::<f32>(gpu, &dout_swa), &want_swa) < 1e-6, "{bk} ink_attn_prefill swa");
        assert_eq!(down::<u16>(gpu, &kc_swab), down::<u16>(gpu, &kc_swa), "{bk} swa ring copy k");
        assert_eq!(down::<u16>(gpu, &vc_swab), down::<u16>(gpu, &vc_swa), "{bk} swa ring copy v");

        // 5. ink_ffn_sum_n (with non-zero cpu and null cpu)
        let (fne, fn_dim, fnt) = (8usize, 256usize, 4usize);
        let fd = xs(fnt * fne * fn_dim + 97)[97..].to_vec();
        let fw = xs(fnt * fne + 101)[101..].to_vec();
        let fcpu = xs(fnt * fn_dim + 103)[103..].to_vec();
        let mut want_sum = vec![0.0f32; fnt * fn_dim];
        let mut want_sum_null = vec![0.0f32; fnt * fn_dim];
        for tok in 0..fnt {
            for c in 0..fn_dim {
                let s: f32 = (0..fne).map(|e| fw[tok * fne + e] * fd[(tok * fne + e) * fn_dim + c]).sum();
                want_sum[tok * fn_dim + c] = fcpu[tok * fn_dim + c] + s;
                want_sum_null[tok * fn_dim + c] = s;
            }
        }
        let (dfd, dfw, dfc) = (up(gpu, &fd), up(gpu, &fw), up(gpu, &fcpu));
        let dacc1 = gpu.zeros::<f32>(fnt * fn_dim).unwrap();
        let dacc0 = gpu.zeros::<f32>(fnt * fn_dim).unwrap();
        gpu.ink_ffn_sum_n(dacc1.addr(), dfd.addr(), dfw.addr(), fne, fn_dim, fnt, dfc.addr()).unwrap();
        gpu.ink_ffn_sum_n(dacc0.addr(), dfd.addr(), dfw.addr(), fne, fn_dim, fnt, 0).unwrap();
        assert!(rel_l2(&down::<f32>(gpu, &dacc1), &want_sum) < 1e-6, "{bk} ink_ffn_sum_n cpu");
        assert!(rel_l2(&down::<f32>(gpu, &dacc0), &want_sum_null) < 1e-6, "{bk} ink_ffn_sum_n null");
    }
}

/// `lora_rows` against the host sum: per row y[d] += mult * wts[r] * B_e (A_e x[r]), rows with gate < 0 skipped, from
/// float x and from the `quant_xq` rows (the decode path).
#[test]
fn lora_rows_matches_host() {
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        if !gpu.has_lora_rows() { eprintln!("SKIP: {bk} has no lora_rows"); continue; }
        let (rank, n, ne, nexp, group, outs) = (4, 512, 300, 5, 3, 2);
        let rows = group * outs;
        let (a, b, x) = (xs(nexp * rank * n), xs(nexp * ne * rank + 11)[11..].to_vec(), xs(rows * n + 5)[5..].to_vec());
        let ids: Vec<i32> = vec![3, 0, 4, 1, 1, 2];
        let gate: Vec<i32> = vec![0, -1, 2, 5, 0, 1];
        let wts: Vec<f32> = vec![0.5, 0.2, 0.3, 0.7, 0.1, 0.2];
        let y0 = xs(outs * ne + 9)[9..].to_vec();
        let mult = 1.5;
        for quant in [false, true] {
            let xr: Vec<f32> = if quant { as_seen(GgmlType::Q4K, &x) } else { x.clone() };
            let mut want = y0.clone();
            for r in (0..rows).filter(|&r| gate[r] >= 0) {
                let e = ids[r] as usize;
                let t: Vec<f32> = (0..rank).map(|k| (0..n).map(|i| a[(e * rank + k) * n + i] * xr[r * n + i]).sum()).collect();
                for o in 0..ne { want[(r / group) * ne + o] += mult * wts[r] * (0..rank).map(|k| b[(e * ne + o) * rank + k] * t[k]).sum::<f32>(); }
            }
            let (ab, bb, xb, ib, gb, wb, y) = (up(gpu, &a), up(gpu, &b), up(gpu, &x), up(gpu, &ids), up(gpu, &gate), up(gpu, &wts), up(gpu, &y0));
            let (xq, tmp) = (gpu.zeros::<u8>(rows * n * 9 / 8).unwrap(), gpu.zeros::<f32>(rows * rank).unwrap());
            if quant { gpu.quant_xq(xb.addr(), n, n, rows, xq.addr()).unwrap(); }
            gpu.lora_rows(ab.addr(), bb.addr(), rank, n, ne, nexp, xb.addr(), if quant { xq.addr() } else { 0 }, rows, ib.addr(), gb.addr(),
                          wb.addr(), mult, tmp.addr(), group, y.addr()).unwrap();
            let got = down::<f32>(gpu, &y);
            let e = rel_l2(&got.iter().zip(&y0).map(|(g, z)| g - z).collect::<Vec<_>>(), &want.iter().zip(&y0).map(|(w, z)| w - z).collect::<Vec<_>>());
            eprintln!("{bk} quant {quant}: delta rel err {e:.2e}");
            assert!(e < 1e-4, "{bk} quant {quant}: {e}");
            if gpu.supports_lora_rows_subset() {
                let row_ids: Vec<i32> = (0..ne as i32).step_by(3).collect();
                let n_out = row_ids.len();
                let (y0_s, got_s) = (y0.as_slice(), got.as_slice());
                let y0_sub: Vec<f32> = (0..outs).flat_map(|d| row_ids.iter().map(move |&o| y0_s[d * ne + o as usize])).collect();
                let want_sub: Vec<f32> = (0..outs).flat_map(|d| row_ids.iter().map(move |&o| got_s[d * ne + o as usize])).collect();
                let (rib, ys) = (up(gpu, &row_ids), up(gpu, &y0_sub));
                gpu.lora_rows_subset(ab.addr(), bb.addr(), rank, n, ne, nexp, xb.addr(), if quant { xq.addr() } else { 0 }, rows, ib.addr(), gb.addr(),
                                     wb.addr(), mult, tmp.addr(), group, rib.addr(), n_out, ys.addr()).unwrap();
                assert_eq!(down::<f32>(gpu, &ys), want_sub, "{bk} quant {quant}: lora_rows_subset");
            }
        }
    }
}

/// `gemvq2_silu` (the pair GEMV with hc_silu fused into the first matrix's store) gives the bits of `gemvq2` then
/// `hc_silu`, for every quantized type of the test model and 1 to 6 tokens (more than 4 split in fours), with x as
/// floats and pre-quantized. Row counts leave the multi-row paths a remainder; the second matrix is a smaller slice
/// of the same tensor. A matrix of 4096 columns or more runs for each type too (the hyper-connection down matrix,
/// which HIP launches with a row a warp on a quantized x).
#[test]
fn gemvq2_silu_matches_gemvq2_then_hc_silu() {
    let Some(p) = common::model_path() else { return };
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        let g = Gguf::open(&p).unwrap();
        let w = Weights::new(&g).unwrap();
        let mut seen = std::collections::BTreeSet::new();
        for (name, info) in &g.tensors {
            let Ok(ty) = GgmlType::from_u32(info.ty) else { continue };
            if info.dims.len() < 2 || info.dims[0] % 256 != 0 || !seen.insert((ty.name(), info.dims[0] >= 4096)) { continue; }
            let mut da = gpu.upload(&w.get(name).unwrap()).unwrap();
            da.rows = da.rows.min(261);
            let mut db = da.clone();
            db.rows = 7.min(da.rows);
            db.ptr += (db.bytes() / db.rows.max(1) * (da.rows - db.rows)) as u64;
            let mut fused = 0;
            for (nt, quant) in (1..=6).flat_map(|nt| [(nt, false), (nt, true)]) {
                let dx = up(gpu, &xs(nt * da.cols).iter().map(|v| 8.0 * v).collect::<Vec<f32>>());
                let dq = gpu.zeros::<u8>(nt * (da.cols + da.cols / 8)).unwrap();
                if quant { gpu.quant_xq(dx.addr(), da.cols, da.cols, nt, dq.addr()).unwrap(); }
                let xq = if quant { dq.addr() } else { 0 };
                let (ya, yb, za, zb) = (gpu.zeros::<f32>(nt * da.rows).unwrap(), gpu.zeros::<f32>(nt * db.rows).unwrap(), gpu.zeros::<f32>(nt * da.rows).unwrap(), gpu.zeros::<f32>(nt * db.rows).unwrap());
                if !gpu.gemvq2_silu(&da, &db, dx.addr(), xq, za.addr(), zb.addr(), 0.25, nt).unwrap() { continue; }
                gpu.gemvq2(&da, &db, dx.addr(), da.cols, 0, ya.addr(), yb.addr(), nt).unwrap();
                gpu.hc_silu(ya.addr(), 0.25, nt * da.rows).unwrap();
                let bits = |b: &rusting_strata::backend::Buf| down::<f32>(gpu, b).into_iter().map(f32::to_bits).collect::<Vec<_>>();
                fused += 1;
                assert_eq!(bits(&ya), bits(&za), "{bk} {} gemvq2_silu first matrix ({name}, {nt} tokens, quantized x {quant})", ty.name());
                assert_eq!(bits(&yb), bits(&zb), "{bk} {} gemvq2_silu second matrix ({name}, {nt} tokens, quantized x {quant})", ty.name());
            }
            if fused > 0 { eprintln!("{bk} {:8} {name}: gemvq2_silu bit-identical over {} + {} rows of {} columns, {fused} of 12 cases", ty.name(), da.rows, db.rows, da.cols); }
        }
    }
}

/// `swiglu_q2` gives the bits of two `swiglu_q` launches, for sets of different widths and row counts (one with a
/// partial last block).
#[test]
fn swiglu_q2_matches_two_swiglu_q() {
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        let sets = [(512usize, 8usize), (352, 1)];
        let bufs: Vec<_> = sets.iter().enumerate().map(|(j, &(n, rows))| {
            let g: Vec<f32> = xs(n * rows + 3 + j)[3 + j..].iter().map(|v| 6.0 * v).collect();
            let u: Vec<f32> = xs(n * rows + 11 + j)[11 + j..].iter().map(|v| 3.0 * v).collect();
            (up(gpu, &g), up(gpu, &u), gpu.zeros::<u8>(rows * (n + n / 8)).unwrap(), gpu.zeros::<u8>(rows * (n + n / 8)).unwrap())
        }).collect();
        let arg = |j: usize, q: u64| (bufs[j].0.addr(), bufs[j].1.addr(), sets[j].0, sets[j].1, q);
        if !gpu.swiglu_q2(arg(0, bufs[0].3.addr()), arg(1, bufs[1].3.addr())).unwrap() { continue; }
        for j in 0..2 {
            let r = gpu.swiglu_q(bufs[j].0.addr(), bufs[j].1.addr(), sets[j].0, sets[j].1, bufs[j].2.addr()).unwrap();
            assert_ne!(r, 0, "{bk} swiglu_q2 on a backend whose swiglu_q does not quantize");
            assert_eq!(down::<u8>(gpu, &bufs[j].2), down::<u8>(gpu, &bufs[j].3), "{bk} swiglu_q2 set {j}");
        }
        eprintln!("{bk} swiglu_q2 bit-identical");
    }
}

#[test]
fn topk_rows_matches_host() {
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        let check = |rows: usize, n: usize, k: usize, data: &[f32]| {
            let buf = up(gpu, data);
            let got = match gpu.topk_rows(buf.addr(), n, rows, k).unwrap() {
                Some(v) => v,
                None => {
                    assert_eq!(bk, "vulkan", "{bk} topk_rows returned None for valid ({rows}x{n}, k={k})");
                    return;
                }
            };
            assert_eq!(got.len(), rows * k, "{bk} topk_rows len");
            for r in 0..rows {
                let mut ref_row: Vec<(u32, u32)> = data[r * n..(r + 1) * n]
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (i as u32, v.to_bits()))
                    .collect();
                ref_row.sort_by(|a, b| f32::from_bits(b.1).total_cmp(&f32::from_bits(a.1)).then_with(|| a.0.cmp(&b.0)));
                ref_row.truncate(k);
                let got_row: Vec<(u32, u32)> = got[r * k..(r + 1) * k]
                    .iter()
                    .map(|&(i, v)| (i, v.to_bits()))
                    .collect();
                assert_eq!(got_row, ref_row, "{bk} topk_rows mismatch on ({rows}x{n}, k={k}) row {r}");
            }
            eprintln!("{bk} topk_rows ({rows}x{n}, k={k}): BIT-EXACT");
        };

        for &(rows, n, k) in &[(4usize, 143_038usize, 16usize), (3, 12, 12), (2, 1024, 16), (2, 4096, 24)] {
            let mut data = vec![0f32; rows * n];
            let mut st: u64 = 0x9e37_79b9_7f4a_7c15 ^ ((rows as u64) << 16) ^ (n as u64) ^ (k as u64);
            for v in &mut data {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                *v = ((st as i32) as f32) * 1e-8;
            }
            // Inject exact ties to verify first-index tie-breaking.
            if n >= 32 {
                for r in 0..rows {
                    let base = r * n;
                    data[base + 7] = 42.5;
                    data[base + n - 5] = 42.5;
                    data[base + 13] = 42.5;
                }
            }
            check(rows, n, k, &data);
        }

        // Edge IEEE-754 bit patterns: +NaN, -NaN, +/-inf, -0.0 vs +0.0 (must match f32::total_cmp).
        let (rows, n, k) = (2usize, 64usize, 16usize);
        let mut edge = vec![-1.0f32; rows * n];
        for r in 0..rows {
            let b = r * n;
            edge[b + 1] = f32::NEG_INFINITY;
            edge[b + 2] = -0.0;
            edge[b + 3] = 0.0;
            edge[b + 4] = f32::INFINITY;
            edge[b + 5] = f32::from_bits(0x7fc0_0001); // +qNaN
            edge[b + 6] = f32::from_bits(0xffff_ffff); // -qNaN (lowest total_cmp)
            edge[b + 7] = 0.0;
            edge[b + 8] = -0.0;
            edge[b + 9] = f32::from_bits(0x7fc0_0001); // +qNaN tie
        }
        check(rows, n, k, &edge);
        // All -qNaN (lowest total_cmp key 0u) must still beat the sentinel (idx == n).
        check(1, 16, 16, &[f32::from_bits(0xffff_ffff); 16]);

        // Out-of-bounds shapes must cleanly fall back to None.
        let small = up(gpu, &[1.0f32; 64]);
        assert!(gpu.topk_rows(small.addr(), 8, 1, 9).unwrap().is_none(), "{bk} k > n must return None");
        assert!(gpu.topk_rows(small.addr(), 64, 1, 33).unwrap().is_none(), "{bk} k > 32 must return None");
        assert!(gpu.topk_rows(small.addr(), 1, 33, 1).unwrap().is_none(), "{bk} rows past the cap (16 CUDA and HIP, 32 Vulkan) must return None");
        assert!(gpu.topk_rows(small.addr(), 8, 1, 0).unwrap().is_none(), "{bk} k == 0 must return None");
    }
}

/// MXFP4 block scales at the edges of E8M0 against the CPU decode, every E2M1 code in both nibbles. Exponents 2 to 255
/// are bit-identical (254 and 255 overflow to inf for the large codes, as on the CPU). For 0 and 1 the halved scale
/// (2^-128, 2^-127) is an f32 subnormal: a device that flushes subnormals in shader arithmetic gives 0 for those
/// blocks, one that keeps them gives the CPU value. Nothing else is accepted.
#[test]
fn mxfp4_scale_exponents_match_cpu() {
    for (bk, gpu) in common::backends() {
        if !GgmlType::MXFP4.gpu(bk) { continue; }
        let gpu = &*gpu;
        for e in [0u8, 1, 2, 127, 254, 255] {
            // Two blocks: codes 0..15 low / 15..0 high, then the reverse, so each code sits in both nibbles.
            let mut data = vec![0u8; 17 * 8];
            for (i, b) in data.chunks_mut(17).enumerate() {
                b[0] = e;
                for j in 0..16 { let (lo, hi) = if i % 2 == 0 { (j, 15 - j) } else { (15 - j, j) }; b[1 + j] = lo as u8 | (hi as u8) << 4; }
            }
            let wb = gpu.alloc(data.len()).unwrap();
            gpu.htod(&data, &wb, 0).unwrap();
            let wt = GpuTensor::new(GgmlType::MXFP4, 1, 256, wb);
            let out = gpu.zeros::<f32>(256).unwrap();
            gpu.dequant(&wt, 1, out.addr()).unwrap();
            let got: Vec<f32> = down(gpu, &out);
            let mut want = vec![0f32; 256];
            rusting_strata::quant::dequant_row(GgmlType::MXFP4, &data, &mut want);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                let ok = g.to_bits() == w.to_bits() || e < 2 && *g == 0.0 && g.is_sign_negative() == w.is_sign_negative();
                assert!(ok, "{bk} MXFP4 e={e} value {i}: GPU {g:e} ({:#x}), CPU {w:e} ({:#x})", g.to_bits(), w.to_bits());
            }
        }
    }
}

#[cfg(feature = "cvec")]
#[test]
fn cvec_apply_matches_cpu_reference() {
    use rusting_strata::cvec::{CvecHost, CvecMode, apply_cpu};
    let n_layer = 3usize;
    let make_host = |mode: CvecMode, n: usize| -> CvecHost {
        let mut dir = vec![0.0f32; n_layer * n];
        let mut s = vec![0.0f32; n_layer];
        let mut steered = vec![false; n_layer];
        for l in 1..n_layer {
            let raw: Vec<f32> = xs(n).into_iter().enumerate().map(|(i, v)| v + (l as f32) * 0.1 * ((i % 3) as f32 - 1.0)).collect();
            match mode {
                CvecMode::Project => {
                    let nrm = raw.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
                    for (dst, &v) in dir[l * n..(l + 1) * n].iter_mut().zip(&raw) {
                        *dst = ((v as f64) / nrm) as f32;
                    }
                    s[l] = 0.75 * l as f32;
                }
                CvecMode::Add => {
                    dir[l * n..(l + 1) * n].copy_from_slice(&raw);
                    s[l] = 1.0;
                }
            }
            steered[l] = true;
        }
        CvecHost {
            dir,
            s,
            steered,
            mode,
            first: 1,
            last: n_layer - 1,
            n_embd: n,
            default_on: true,
            digest: 1,
            summary: String::new(),
        }
    };

    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        for (n, hc, nt) in [(2048usize, 1usize, 4usize), (300, 4, 3)] {
            for mode in [CvecMode::Project, CvecMode::Add] {
                let host = make_host(mode, n);
                let d_dir = up(gpu, &host.dir);
                let d_s = up(gpu, &host.s);
                let layer = if mode == CvecMode::Project { 1 } else { 2 };
                let init = xs(nt * hc * n);

                // on_stride == 0: broadcast on[0] = 0 (exact no-op) and on[0] = 1.
                for on_val in [0i32, 1] {
                    let d_r = up(gpu, &init);
                    let d_on = up(gpu, &[on_val]);
                    gpu.cvec_apply(d_r.addr(), d_dir.addr(), d_s.addr(), d_on.addr(), mode as i32, layer as i32, n, hc, nt, 0).unwrap();
                    let got = down::<f32>(gpu, &d_r);
                    let mut want = init.clone();
                    apply_cpu(&mut want, &host, layer, hc, nt, on_val != 0);
                    if on_val == 0 {
                        assert_eq!(got, want, "{bk} n={n} hc={hc} nt={nt} {mode:?} on=0 must be exact no-op");
                    } else {
                        let max_diff = got.iter().zip(&want).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                        assert!(max_diff < 1e-5, "{bk} n={n} hc={hc} nt={nt} {mode:?} on=1: max diff {max_diff}");
                    }
                }

                // on_stride == 1: per-row mask.
                let mask: Vec<i32> = (0..nt).map(|t| i32::from(t % 2 == 0)).collect();
                let d_r = up(gpu, &init);
                let d_on = up(gpu, &mask);
                gpu.cvec_apply(d_r.addr(), d_dir.addr(), d_s.addr(), d_on.addr(), mode as i32, layer as i32, n, hc, nt, 1).unwrap();
                let got = down::<f32>(gpu, &d_r);
                let row = hc * n;
                let mut want = init.clone();
                for t in 0..nt {
                    apply_cpu(&mut want[t * row..(t + 1) * row], &host, layer, hc, 1, mask[t] != 0);
                }
                for t in 0..nt {
                    let gs = &got[t * row..(t + 1) * row];
                    let ws = &want[t * row..(t + 1) * row];
                    if mask[t] == 0 {
                        assert_eq!(gs, ws, "{bk} n={n} hc={hc} {mode:?} row {t} (off) must be unchanged");
                    } else {
                        let max_diff = gs.iter().zip(ws).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
                        assert!(max_diff < 1e-5, "{bk} n={n} hc={hc} {mode:?} row {t} (on): max diff {max_diff}");
                    }
                }
            }
        }
    }
}

/// Gemma 4's attention shapes against a CPU reference: hd 256 sliding-window prefill (nh 16, nkv 8, window 1024,
/// 256-row chunk over a 1024-position context, the same window and chunk the resident prefill runs) and hd 512 decode
/// (nh 16, nkv 2, 32 rows in one batched decode call, the full-attention layers' prefill shape) with large-magnitude
/// queries as Gemma's hidden state has. Both WMMA (HIP) and cooperative-matrix/f16 (Vulkan) paths are compared with
/// the CPU softmax over the f16-rounded cache, and printed per backend.
#[test]
fn gemma_attention_shapes_match_cpu() {
    for (bk, gpu_box) in common::backends() {
        let gpu: &dyn Backend = &*gpu_box;
        eprintln!("backend {bk}");
        // hd 256 sliding-window prefill: positions 768..1024, chunk 256, window 1024 sees all of them.
        for &(pos0, t, nh, nkv, hd, win) in &[(768usize, 256usize, 16usize, 8usize, 256usize, 1024usize),
                                             (1200usize, 32usize, 16usize, 8usize, 256usize, 1024usize),
                                             (0usize, 32usize, 16usize, 2usize, 512usize, 0usize),
                                             (960usize, 64usize, 16usize, 2usize, 512usize, 0usize),
                                             (2060usize, 32usize, 16usize, 2usize, 512usize, 0usize),
                                             (2060usize, 8usize, 16usize, 2usize, 512usize, 0usize)] {
            let n = (pos0 + t) * nkv * hd;
            // Gemma-like: a few channels large in K and V as well as Q.
            let kbase = xs(n + 3);
            let vbase = xs(n + 7);
            let qbase = xs(t * nh * hd + 5);
            let kf: Vec<f32> = (0..n).map(|i| { let c = i % hd; let s = if c % 97 == 0 { 12.0 } else { 0.25 }; kbase[i] * s }).collect();
            let vf: Vec<f32> = (0..n).map(|i| { let c = i % hd; let s = if c % 71 == 0 { 8.0 } else { 0.2 }; vbase[i] * s }).collect();
            let q: Vec<f32> = (0..t * nh * hd).map(|i| { let c = i % hd; let s = if c % 53 == 0 { 10.0 } else { 0.3 }; qbase[i] * s }).collect();
            let (dk, dv) = (gpu.zeros::<u16>(gpu.kv_words(n, hd)).unwrap(), gpu.zeros::<u16>(gpu.kv_words_v(n, hd)).unwrap());
            let store_step = up(gpu, &[0i32]);
            gpu.kv_store(up(gpu, &kf).addr(), up(gpu, &vf).addr(), dk.addr(), dv.addr(), nkv * hd, pos0 + t, store_step.addr(), hd).unwrap();
            let step = up(gpu, &[pos0 as i32]);
            let dq = up(gpu, &q);
            let scale = 1.0 / (hd as f32).sqrt();
            // CPU reference over the f16-rounded cache.
            let k16: Vec<f32> = if gpu.kv_words(n, hd) == n { kf.iter().map(|&v| f16r(v)).collect() } else { kf.clone() };
            let v16: Vec<f32> = if gpu.kv_words_v(n, hd) == n { vf.iter().map(|&v| f16r(v)).collect() } else { vf.clone() };
            let want: Vec<f32> = (0..t * nh).flat_map(|r| {
                let (i, h) = (r / nh, r % nh);
                let g = h / (nh / nkv);
                let last = pos0 + i;
                let first = if win > 0 { (last + 1).saturating_sub(win) } else { 0 };
                let s: Vec<f32> = (first..=last).map(|p| (0..hd).map(|d| q[r * hd + d] * k16[(p * nkv + g) * hd + d]).sum::<f32>() * scale).collect();
                let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = s.iter().map(|v| (v - mx).exp()).collect();
                let l: f32 = e.iter().sum();
                (0..hd).map(|d| {
                    let acc: f32 = (first..=last).enumerate().map(|(j, p)| e[j] * v16[(p * nkv + g) * hd + d]).sum();
                    acc / l
                }).collect::<Vec<f32>>()
            }).collect();
            // Prefill path for hd 256 (window), decode-shaped per-row call for hd 512 (Gemma's full layers do that).
            let out = gpu.zeros::<f32>(t * nh * hd).unwrap();
            if hd <= 256 {
                gpu.attn_prefill_m(dq.addr(), dk.addr(), dv.addr(), 0, out.addr(), step.addr(), t, nh, nkv, hd, scale, 0, 0, 0, win).unwrap();
            } else {
                let nt_batch = t.min(32);
                let part = gpu.zeros::<f32>(nt_batch * ATT_SPLITS * nh * (hd + 2)).unwrap();
                for b0 in (0..t).step_by(nt_batch) {
                    let nb = (t - b0).min(nt_batch);
                    let steps: Vec<i32> = (0..nb).flat_map(|i| [(pos0 + b0 + i) as i32, 0]).collect();
                    let dsteps = up(gpu, &steps);
                    gpu.attn_decode_gq(dq.addr() + (4 * b0 * nh * hd) as u64, dk.addr(), dv.addr(), 0,
                                       out.addr() + (4 * b0 * nh * hd) as u64, part.addr(), dsteps.addr(),
                                       nh, nkv, hd, scale, ATT_GQA_MIN, nb, 0, 0).unwrap();
                }
            }
            let got = down::<f32>(gpu, &out);
            let e = rel_l2(&got, &want);
            // Per-token error too, so a single bad row/tile shows.
            let row_e: Vec<f32> = (0..t).map(|i| {
                let a = &got[i * nh * hd..(i + 1) * nh * hd];
                let b = &want[i * nh * hd..(i + 1) * nh * hd];
                rel_l2(a, b)
            }).collect();
            let worst = row_e.iter().cloned().fold(0f32, f32::max);
            let worst_at = row_e.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|x| x.0).unwrap_or(0);
            eprintln!("{bk:8} attn pos {pos0} t {t:3} nh {nh} nkv {nkv} hd {hd} win {win}: rel {e:.2e} worst row {worst:.2e} @{worst_at}");
            assert!(e <= 1e-2, "{bk} attention pos {pos0} t {t} nh {nh} nkv {nkv} hd {hd} win {win}: rel {e}");
        }
    }
}

/// A sliding-window prefill may start its K/V pointers at `k_lo = (p0 + 1) - win` and pass the relative step
/// `p0 - k_lo`; the window mask then runs in cache-row coordinates and the skipped rows can never win. Compare the
/// shifted call and a compacted ring buffer against the full-cache absolute call and the CPU reference on one
/// Gemma-like shape at chunk starts before the window, after it, at a non-multiple of the key tile, and over two
/// key tiles.
#[test]
fn gemma_swa_prefill_shifted_matches_full_cache() {
    let _lock = common::gpu_lock();
    for (bk, gpu_box) in common::backends() {
        let gpu: &dyn Backend = &*gpu_box;
        eprintln!("backend {bk}");
        let (nh, nkv, hd, win) = (16usize, 8usize, 256usize, 1024usize);
        let scale = 1.0 / (hd as f32).sqrt();
        for &(p0, t) in &[(768usize, 96usize), (1200usize, 256usize), (2000usize, 64usize), (2300usize, 128usize)] {
            let nk = p0 + t;
            let kb = xs(nk * nkv * hd + 3);
            let vb = xs(nk * nkv * hd + 7);
            let kf: Vec<f32> = (0..nk * nkv * hd).map(|i| { let c = i % hd; kb[i] * if c % 97 == 0 { 12.0 } else { 0.25 } }).collect();
            let vf: Vec<f32> = (0..nk * nkv * hd).map(|i| { let c = i % hd; vb[i] * if c % 71 == 0 { 8.0 } else { 0.2 } }).collect();
            let qb = xs(t * nh * hd + 5);
            let q: Vec<f32> = (0..t * nh * hd).map(|i| { let c = i % hd; qb[i] * if c % 53 == 0 { 10.0 } else { 0.3 } }).collect();
            let (dk, dv) = (gpu.zeros::<u16>(gpu.kv_words(nk * nkv * hd, hd)).unwrap(), gpu.zeros::<u16>(gpu.kv_words_v(nk * nkv * hd, hd)).unwrap());
            let store_step = up(gpu, &[0i32]);
            gpu.kv_store(up(gpu, &kf).addr(), up(gpu, &vf).addr(), dk.addr(), dv.addr(), nkv * hd, nk, store_step.addr(), hd).unwrap();
            let dq = up(gpu, &q);
            let out_full = gpu.zeros::<f32>(t * nh * hd).unwrap();
            let out_shift = gpu.zeros::<f32>(t * nh * hd).unwrap();
            gpu.attn_prefill_m(dq.addr(), dk.addr(), dv.addr(), 0, out_full.addr(), up(gpu, &[p0 as i32]).addr(), t, nh, nkv, hd, scale, 0, 0, 0, win).unwrap();
            let k_lo = (p0 + 1).saturating_sub(win);
            let krow = gpu.kv_words(nkv * hd, hd) * 2;
            let vrow = gpu.kv_words_v(nkv * hd, hd) * 2;
            gpu.attn_prefill_m(dq.addr(), dk.addr() + (k_lo * krow) as u64, dv.addr() + (k_lo * vrow) as u64, 0,
                               out_shift.addr(), up(gpu, &[(p0 - k_lo) as i32]).addr(), t, nh, nkv, hd, scale, 0, 0, 0, win).unwrap();
            let (full, shift) = (down::<f32>(gpu, &out_full), down::<f32>(gpu, &out_shift));
            // Cache-row attention: a buffer that keeps only rows from `k_lo` on, with the relative step.
            let rows_kept = (p0 + t) - k_lo;
            let (rkc, rvc) = (gpu.zeros::<u16>(gpu.kv_words(rows_kept * nkv * hd, hd)).unwrap(), gpu.zeros::<u16>(gpu.kv_words_v(rows_kept * nkv * hd, hd)).unwrap());
            gpu.kv_store(up(gpu, &kf[k_lo * nkv * hd..]).addr(), up(gpu, &vf[k_lo * nkv * hd..]).addr(), rkc.addr(), rvc.addr(), nkv * hd, rows_kept, store_step.addr(), hd).unwrap();
            let out_rel = gpu.zeros::<f32>(t * nh * hd).unwrap();
            let rel_step = up(gpu, &[(p0 - k_lo) as i32]);
            gpu.attn_prefill_m(dq.addr(), rkc.addr(), rvc.addr(), 0, out_rel.addr(), rel_step.addr(), t, nh, nkv, hd, scale, 0, 0, 0, win).unwrap();
            let rel = down::<f32>(gpu, &out_rel);
            let e_rel = rel_l2(&rel, &full);
            eprintln!("{bk:8} ring-buffer SWA p0 {p0} t {t}: vs full rel {e_rel:.2e}");
            assert!(e_rel <= 1e-4, "{bk} ring-buffer SWA p0 {p0} t {t}: vs full rel {e_rel}");
            let e_shift = rel_l2(&shift, &full);
            // CPU reference over the last `win` absolute positions of each query.
            let k16: Vec<f32> = if gpu.kv_words(nk * nkv * hd, hd) == nk * nkv * hd { kf.iter().map(|&v| f16r(v)).collect() } else { kf.clone() };
            let v16: Vec<f32> = if gpu.kv_words_v(nk * nkv * hd, hd) == nk * nkv * hd { vf.iter().map(|&v| f16r(v)).collect() } else { vf.clone() };
            let want: Vec<f32> = (0..t * nh).flat_map(|r| {
                let (i, h) = (r / nh, r % nh);
                let g = h / (nh / nkv);
                let last = p0 + i;
                let first = (last + 1).saturating_sub(win);
                let s: Vec<f32> = (first..=last).map(|p| (0..hd).map(|d| q[r * hd + d] * k16[(p * nkv + g) * hd + d]).sum::<f32>() * scale).collect();
                let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = s.iter().map(|v| (v - mx).exp()).collect();
                let l: f32 = e.iter().sum();
                (0..hd).map(|d| {
                    let acc: f32 = (first..=last).enumerate().map(|(j, p)| e[j] * v16[(p * nkv + g) * hd + d]).sum();
                    acc / l
                }).collect::<Vec<f32>>()
            }).collect();
            let e_cpu = rel_l2(&shift, &want);
            eprintln!("{bk:8} shifted SWA p0 {p0} t {t} k_lo {k_lo}: vs full rel {e_shift:.2e}, vs cpu rel {e_cpu:.2e}");
            assert!(e_shift <= 1e-4, "{bk} shifted SWA p0 {p0} t {t}: vs full rel {e_shift}");
            assert!(e_cpu <= 1e-2, "{bk} shifted SWA p0 {p0} t {t}: vs cpu rel {e_cpu}");
        }
    }
}

/// A compacted sliding-window decode: the cache keeps only rows from `drop` on at row 0.., and attention gets the
/// relative step `pos - drop` with the window. The output must match the full cache with the absolute step and the
/// CPU window softmax, on both decode kernel entry points (`gq_min` 0 and `ATT_GQA_MIN`).
#[test]
fn gemma_swa_decode_compact_matches_full_cache() {
    let _lock = common::gpu_lock();
    for (bk, gpu_box) in common::backends() {
        let gpu: &dyn Backend = &*gpu_box;
        eprintln!("backend {bk}");
        let (nh, nkv, hd, win) = (16usize, 8usize, 256usize, 1024usize);
        let scale = 1.0 / (hd as f32).sqrt();
        for &(pos, drop) in &[(1200usize, 128usize), (2300usize, 1152usize)] {
            let nk = pos + 1;
            let kb = xs(nk * nkv * hd + 3);
            let vb = xs(nk * nkv * hd + 7);
            let kf: Vec<f32> = (0..nk * nkv * hd).map(|i| { let c = i % hd; kb[i] * if c % 97 == 0 { 12.0 } else { 0.25 } }).collect();
            let vf: Vec<f32> = (0..nk * nkv * hd).map(|i| { let c = i % hd; vb[i] * if c % 71 == 0 { 8.0 } else { 0.2 } }).collect();
            let qb = xs(nh * hd + 5);
            let q: Vec<f32> = (0..nh * hd).map(|i| { let c = i % hd; qb[i] * if c % 53 == 0 { 10.0 } else { 0.3 } }).collect();
            let dq = up(gpu, &q);
            let part = gpu.zeros::<f32>(nh * ATT_SPLITS * (hd + 2)).unwrap();
            let k16: Vec<f32> = if gpu.kv_words(nk * nkv * hd, hd) == nk * nkv * hd { kf.iter().map(|&v| f16r(v)).collect() } else { kf.clone() };
            let v16: Vec<f32> = if gpu.kv_words_v(nk * nkv * hd, hd) == nk * nkv * hd { vf.iter().map(|&v| f16r(v)).collect() } else { vf.clone() };
            let first = (pos + 1).saturating_sub(win);
            let want: Vec<f32> = if rusting_strata::cuda::llama_numerics() {
                // Decode rounds the query and partial sums to f16 in this mode.
                let window = |x: &[f32]| x[first * nkv * hd..].iter().map(|&v| half::f16::from_f32(v).to_bits()).collect::<Vec<_>>();
                reference::llama_attn(&q, &window(&kf), &window(&vf), None, nk - first, nh, nkv, hd, scale)
            } else {
                (0..nh).flat_map(|h| {
                    let g = h / (nh / nkv);
                    let s: Vec<f32> = (first..=pos).map(|p| (0..hd).map(|d| q[h * hd + d] * k16[(p * nkv + g) * hd + d]).sum::<f32>() * scale).collect();
                    let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let e: Vec<f32> = s.iter().map(|v| (v - mx).exp()).collect();
                    let l: f32 = e.iter().sum();
                    (0..hd).map(|d| (first..=pos).enumerate().map(|(j, p)| e[j] * v16[(p * nkv + g) * hd + d]).sum::<f32>() / l).collect::<Vec<f32>>()
                }).collect()
            };
            // Full cache, absolute step.
            let (dk, dv) = (gpu.zeros::<u16>(gpu.kv_words(nk * nkv * hd, hd)).unwrap(), gpu.zeros::<u16>(gpu.kv_words_v(nk * nkv * hd, hd)).unwrap());
            let store_step = up(gpu, &[0i32]);
            gpu.kv_store(up(gpu, &kf).addr(), up(gpu, &vf).addr(), dk.addr(), dv.addr(), nkv * hd, nk, store_step.addr(), hd).unwrap();
            // Compacted cache: rows drop ..= pos stored at row 0 ..
            let rows = nk - drop;
            let (ckc, cvc) = (gpu.zeros::<u16>(gpu.kv_words(rows * nkv * hd, hd)).unwrap(), gpu.zeros::<u16>(gpu.kv_words_v(rows * nkv * hd, hd)).unwrap());
            gpu.kv_store(up(gpu, &kf[drop * nkv * hd..]).addr(), up(gpu, &vf[drop * nkv * hd..]).addr(), ckc.addr(), cvc.addr(), nkv * hd, rows, store_step.addr(), hd).unwrap();
            for gq_min in [0i32, ATT_GQA_MIN] {
                let full_step = up(gpu, &[pos as i32]);
                let comp_step = up(gpu, &[(pos - drop) as i32]);
                let (out_full, out_comp) = (gpu.zeros::<f32>(nh * hd).unwrap(), gpu.zeros::<f32>(nh * hd).unwrap());
                gpu.attn_decode_gq(dq.addr(), dk.addr(), dv.addr(), 0, out_full.addr(), part.addr(), full_step.addr(), nh, nkv, hd, scale, gq_min, 1, 0, win).unwrap();
                gpu.attn_decode_gq(dq.addr(), ckc.addr(), cvc.addr(), 0, out_comp.addr(), part.addr(), comp_step.addr(), nh, nkv, hd, scale, gq_min, 1, 0, win).unwrap();
                let (full, comp) = (down::<f32>(gpu, &out_full), down::<f32>(gpu, &out_comp));
                let (e_full, e_comp, e_diff) = (rel_l2(&full, &want), rel_l2(&comp, &want), rel_l2(&comp, &full));
                eprintln!("{bk:8} compact decode pos {pos} drop {drop} gq_min {gq_min}: vs cpu {e_comp:.2e}, vs full {e_diff:.2e} (full vs cpu {e_full:.2e})");
                assert!(e_full <= 1e-5, "{bk} full cache decode pos {pos} gq_min {gq_min}: vs cpu rel {e_full}");
                assert!(e_comp <= 1e-5, "{bk} compact decode pos {pos} drop {drop} gq_min {gq_min}: vs cpu rel {e_comp}");
                assert!(e_diff <= 1e-5, "{bk} compact decode pos {pos} drop {drop} gq_min {gq_min}: vs full rel {e_diff}");
            }
        }
    }
}

fn make_synth_tensor(ty: GgmlType, rows: usize, cols: usize) -> Vec<u8> {
    let blk_elems = ty.block_elems();
    let blk_bytes = ty.block_bytes();
    assert_eq!(cols % blk_elems, 0);
    let nblk = cols / blk_elems;
    let mut out = vec![0u8; rows * nblk * blk_bytes];
    let f16_bytes = |v: f32| -> [u8; 2] { half::f16::from_f32(v).to_le_bytes() };
    for r in 0..rows {
        for b in 0..nblk {
            let off = (r * nblk + b) * blk_bytes;
            let dst = &mut out[off..off + blk_bytes];
            match ty {
                GgmlType::F32 => {
                    let v = (((r * 13 + b * 7) % 19) as f32 - 9.0) * 0.05;
                    dst.copy_from_slice(&v.to_le_bytes());
                }
                GgmlType::F16 => {
                    let v = (((r * 13 + b * 7) % 19) as f32 - 9.0) * 0.05;
                    dst.copy_from_slice(&f16_bytes(v));
                }
                GgmlType::BF16 => {
                    let v = (((r * 13 + b * 7) % 19) as f32 - 9.0) * 0.05;
                    let bits = (v.to_bits() >> 16) as u16;
                    dst.copy_from_slice(&bits.to_le_bytes());
                }
                GgmlType::Q4_0 => {
                    dst[0..2].copy_from_slice(&f16_bytes(0.05 + ((r + b) % 5) as f32 * 0.01));
                    for i in 0..16 {
                        dst[2 + i] = (((r * 3 + b * 5 + i) % 15) as u8) | ((((r * 7 + b + i) % 15) as u8) << 4);
                    }
                }
                GgmlType::Q8_0 => {
                    dst[0..2].copy_from_slice(&f16_bytes(0.02 + ((r + b) % 5) as f32 * 0.005));
                    for i in 0..32 {
                        let v = ((r * 11 + b * 17 + i * 5) % 80) as i32 - 40;
                        dst[2 + i] = v as i8 as u8;
                    }
                }
                GgmlType::Q4K => {
                    dst[0..2].copy_from_slice(&f16_bytes(0.04 + ((r + b) % 4) as f32 * 0.01));
                    dst[2..4].copy_from_slice(&f16_bytes(0.03 + ((r + b) % 3) as f32 * 0.01));
                    for i in 0..12 { dst[4 + i] = (((r * 5 + b * 3 + i * 11) % 57) + 3) as u8; }
                    for i in 0..128 { dst[16 + i] = ((r * 13 + b * 7 + i * 3) & 0xFF) as u8; }
                }
                GgmlType::Q5K => {
                    dst[0..2].copy_from_slice(&f16_bytes(0.04 + ((r + b) % 4) as f32 * 0.01));
                    dst[2..4].copy_from_slice(&f16_bytes(0.02 + ((r + b) % 3) as f32 * 0.01));
                    for i in 0..12 { dst[4 + i] = (((r * 7 + b * 5 + i * 9) % 55) + 4) as u8; }
                    for i in 0..32 { dst[16 + i] = ((r * 17 + b * 11 + i) & 0xFF) as u8; }
                    for i in 0..128 { dst[48 + i] = ((r * 19 + b * 3 + i * 5) & 0xFF) as u8; }
                }
                GgmlType::Q6K => {
                    for i in 0..128 { dst[i] = ((r * 11 + b * 7 + i * 5) & 0xFF) as u8; }
                    for i in 0..64 { dst[128 + i] = ((r * 3 + b * 13 + i * 9) & 0xFF) as u8; }
                    for i in 0..16 {
                        let s = ((r + b + i * 3) % 41) as i32 - 20;
                        dst[192 + i] = s as i8 as u8;
                    }
                    dst[208..210].copy_from_slice(&f16_bytes(0.03 + ((r + b) % 4) as f32 * 0.005));
                }
                _ => unreachable!(),
            }
        }
    }
    out
}

#[test]
fn synthetic_dequant_and_gemv_core_types() {
    let types_and_cols = [
        (GgmlType::F32, 320usize),
        (GgmlType::F32, 512usize),
        (GgmlType::F16, 320usize),
        (GgmlType::F16, 512usize),
        (GgmlType::BF16, 320usize),
        (GgmlType::BF16, 512usize),
        (GgmlType::Q4_0, 320usize),
        (GgmlType::Q4_0, 512usize),
        (GgmlType::Q8_0, 320usize),
        (GgmlType::Q8_0, 512usize),
        (GgmlType::Q4K, 512usize),
        (GgmlType::Q5K, 512usize),
        (GgmlType::Q6K, 512usize),
    ];
    let run_suite = |bk: &str, gpu: &dyn Backend| {
        let rows = 36usize;
        for &(ty, cols) in &types_and_cols {
            let data = make_synth_tensor(ty, rows, cols);
            let t = Tensor { ty, rows, cols, data: &data, scale: 0.75 };
            let dt = gpu.upload(&t).unwrap();

            // 1. dequant
            let dq_rows = 4;
            let dq = gpu.zeros::<f32>(dq_rows * cols).unwrap();
            gpu.dequant(&dt, dq_rows, dq.addr()).unwrap();
            let got_dq = down::<f32>(gpu, &dq);
            let mut want_dq = vec![0f32; dq_rows * cols];
            for (r, out) in want_dq.chunks_exact_mut(cols).enumerate() { t.row(r, out); }
            let scale = want_dq.iter().map(|v| v.abs()).fold(0f32, nan_max);
            let diff = got_dq.iter().zip(&want_dq).map(|(a, b)| (a - b).abs()).fold(0f32, nan_max);
            assert!(scale.is_finite() && diff.is_finite() && diff <= 1e-4 * nan_max(scale, 1e-6), "{bk} {} dequant diff {diff} vs scale {scale}", ty.name());

            // 2. gemv / gemvn (nt=1..=6) / gemvq (xq=0 & explicit xq!=0) / gemvq2 (equal & unequal)
            let x_all: Vec<f32> = (0..6).flat_map(|i| xs(cols + i).into_iter().skip(i)).collect();
            let dx = up(gpu, &x_all);
            let zx = up(gpu, &vec![0f32; x_all.len()]);
            let use_q8 = gpu.gemv_input(ty) == GemvInput::Q8_32;

            let mut want_all = vec![0f32; 6 * rows];
            let mut want_q8_all = vec![0f32; 6 * rows];
            for i in 0..6 {
                let xi = &x_all[i * cols..(i + 1) * cols];
                let x_q8 = as_seen(GgmlType::Q4K, xi);
                t.matvec(if use_q8 { &x_q8 } else { xi }, &mut want_all[i * rows..(i + 1) * rows]);
                t.matvec(if ty.float_x() { xi } else { &x_q8 }, &mut want_q8_all[i * rows..(i + 1) * rows]);
            }

            let dy = gpu.zeros::<f32>(rows).unwrap();
            gpu.gemv(&dt, dx.addr(), dy.addr()).unwrap();
            let got1 = down::<f32>(gpu, &dy);
            let e1 = rel_l2(&got1, &want_all[..rows]);
            assert!(e1 <= 1e-4, "{bk} {} cols={cols} gemv rel_l2 {e1}", ty.name());

            for nt in 1..=6 {
                let dyn_out = gpu.zeros::<f32>(nt * rows).unwrap();
                gpu.gemvn(&dt, dx.addr(), cols, dyn_out.addr(), rows, nt).unwrap();
                let gotn = down::<f32>(gpu, &dyn_out);
                let en = rel_l2(&gotn, &want_all[..nt * rows]);
                assert!(en <= 1e-4, "{bk} {} cols={cols} gemvn nt={nt} rel_l2 {en}", ty.name());

                // Explicit xq != 0 with zeroed F32 input: quantized types must still read xq!
                let xq = gpu.zeros::<u8>(nt * cols * 9 / 8).unwrap();
                gpu.quant_xq(dx.addr(), cols, cols, nt, xq.addr()).unwrap();
                let xin = if ty.float_x() { dx.addr() } else { zx.addr() };
                let dyq = gpu.zeros::<f32>(nt * rows).unwrap();
                gpu.gemvq(&dt, xin, cols, xq.addr(), dyq.addr(), rows, nt).unwrap();
                let eq = rel_l2(&down::<f32>(gpu, &dyq), &want_q8_all[..nt * rows]);
                assert!(eq <= 1e-4, "{bk} {} cols={cols} explicit xq nt={nt} rel_l2 {eq}", ty.name());

                // gemvq2: equal and unequal rows
                let r2 = rows.div_ceil(2);
                let dh = gpu.upload(&Tensor { rows: r2, data: &data[..data.len() / rows * r2], ..t }).unwrap();
                let (da, db) = (gpu.zeros::<f32>(nt * r2).unwrap(), gpu.zeros::<f32>(nt * rows).unwrap());
                gpu.gemvq2(&dh, &dt, xin, cols, xq.addr(), da.addr(), db.addr(), nt).unwrap();
                let short_want: Vec<f32> = want_q8_all[..nt * rows].chunks(rows).flat_map(|r| r[..r2].to_vec()).collect();
                let ea = rel_l2(&down::<f32>(gpu, &da), &short_want);
                let eb = rel_l2(&down::<f32>(gpu, &db), &want_q8_all[..nt * rows]);
                assert!(ea <= 1e-4 && eb <= 1e-4, "{bk} {} gemvq2 nt={nt}: ea={ea}, eb={eb}", ty.name());
            }
        }
    };

    for (bk, gpu) in common::backends() {
        run_suite(bk, &*gpu);
    }

    #[cfg(target_os = "macos")]
    {
        let _lock = common::gpu_lock();
        if let Some(metal_xq) = common::metal_with_xq(true) {
            assert_eq!(metal_xq.gemv_input(GgmlType::Q4K), GemvInput::Q8_32);
            run_suite("metal-xq", &metal_xq);
        }
        if let Some(metal_f32) = common::metal_with_xq(false) {
            assert_eq!(metal_f32.gemv_input(GgmlType::Q4K), GemvInput::F32);
            run_suite("metal-f32x", &metal_f32);
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn metal_type_matrix() {
    let _lock = common::gpu_lock();
    let types: Vec<GgmlType> = all_types().into_iter().filter(|t| t.gpu("metal")).collect();
    assert_eq!(types.len(), 31, "expected 31 Metal GPU-supported GgmlType variants");

    let run_matrix = |label: &str, gpu: &dyn Backend| {
        let (rows, ne, cols, nt) = (40usize, 4usize, 256usize, 3usize);
        let mut failures = 0usize;
        for &ty in &types {
            let data = random_tensor(ty, ne * rows, cols, cols as u32 + ty as u32);
            let all = Tensor { ty, cols, rows: ne * rows, data: &data, scale: 1.0 };
            let t = Tensor { rows, data: &data[..ty.row_bytes(cols as u64) * rows], ..all };
            let raw = |t: &Tensor| {
                let b = gpu.alloc(t.data.len()).unwrap();
                gpu.htod(t.data, &b, 0).unwrap();
                GpuTensor::new(t.ty, t.rows, t.cols, b)
            };
            let (dt, dall) = (raw(&t), raw(&all));
            let use_q8 = gpu.gemv_input(ty) == GemvInput::Q8_32;

            // 1. dequant
            let dq = gpu.zeros::<f32>(rows * cols).unwrap();
            gpu.dequant(&dt, rows, dq.addr()).unwrap();
            let got_dq = down::<f32>(gpu, &dq);
            let mut want_dq = vec![0f32; rows * cols];
            for (r, out) in want_dq.chunks_exact_mut(cols).enumerate() { t.row(r, out); }
            let scale = nan_max(want_dq.iter().map(|v| v.abs()).fold(0f32, nan_max), 1e-30);
            let dq_diff = got_dq.iter().zip(&want_dq).map(|(a, b)| (a - b).abs()).fold(0f32, nan_max);
            if !got_dq.iter().all(|v| v.is_finite()) || !scale.is_finite() || !dq_diff.is_finite() || dq_diff > 1e-5 * scale {
                eprintln!("FAIL {label} {} dequant max diff {dq_diff} vs scale {scale}", ty.name());
                failures += 1;
            }

            // 2. gemv / gemvn / gemvq
            let x = xs(nt * cols + 5)[5..].to_vec();
            let dx = up(gpu, &x);
            let want_def: Vec<Vec<f32>> = x.chunks(cols).map(|xt| {
                let mut y = vec![0f32; rows];
                let x_ref = if use_q8 { as_seen(ty, xt) } else { xt.to_vec() };
                t.matvec(&x_ref, &mut y);
                y
            }).collect();
            let want_xq: Vec<Vec<f32>> = x.chunks(cols).map(|xt| {
                let mut y = vec![0f32; rows];
                t.matvec(&as_seen(ty, xt), &mut y);
                y
            }).collect();

            let dy = gpu.zeros::<f32>(nt * rows).unwrap();
            gpu.gemv(&dt, dx.addr(), dy.addr()).unwrap();
            let got_v = down::<f32>(gpu, &dy);
            let e_gemv = rel_l2(&got_v[..rows], &want_def[0]);
            if !got_v[..rows].iter().all(|v| v.is_finite()) || !e_gemv.is_finite() || e_gemv > 1e-4 {
                eprintln!("FAIL {label} {} gemv rel err {e_gemv:.2e}", ty.name());
                failures += 1;
            }

            gpu.gemvn(&dt, dx.addr(), cols, dy.addr(), rows, nt).unwrap();
            let got_n = down::<f32>(gpu, &dy);
            for k in 0..nt {
                let sl = &got_n[k * rows..(k + 1) * rows];
                let e = rel_l2(sl, &want_def[k]);
                if !sl.iter().all(|v| v.is_finite()) || !e.is_finite() || e > 1e-4 {
                    eprintln!("FAIL {label} {} gemvn tok {k} rel err {e:.2e}", ty.name());
                    failures += 1;
                }
            }

            let xq = gpu.zeros::<u8>(nt * cols * 9 / 8).unwrap();
            let dz = gpu.zeros::<f32>(nt * rows).unwrap();
            gpu.quant_xq(dx.addr(), cols, cols, nt, xq.addr()).unwrap();
            gpu.gemvq(&dt, dx.addr(), cols, xq.addr(), dz.addr(), rows, nt).unwrap();
            let got_q = down::<f32>(gpu, &dz);
            for k in 0..nt {
                let sl = &got_q[k * rows..(k + 1) * rows];
                let e = rel_l2(sl, &want_xq[k]);
                if !sl.iter().all(|v| v.is_finite()) || !e.is_finite() || e > 1e-4 {
                    eprintln!("FAIL {label} {} gemvq tok {k} rel err {e:.2e}", ty.name());
                    failures += 1;
                }
            }

            // 3. moe_gemv (including skipped -1 slot)
            let ids = [0i32, -1, ne as i32 - 1];
            let di = up(gpu, &ids);
            let dm = gpu.zeros::<f32>(3 * rows).unwrap();
            gpu.moe_gemv(ty, rows, cols, dall.ptr, dall.bytes() / ne, di.addr(), 3, dx.addr(), cols, 1, dm.addr(), None, 0).unwrap();
            let got_m = down::<f32>(gpu, &dm);
            for (k, &eid) in ids.iter().enumerate() {
                let g = &got_m[k * rows..(k + 1) * rows];
                if eid < 0 {
                    if g.iter().any(|&v| !v.is_finite() || v != 0.0) {
                        eprintln!("FAIL {label} {} moe_gemv wrote skipped slot {k}", ty.name());
                        failures += 1;
                    }
                    continue;
                }
                let mut w = vec![0f32; rows];
                let x_ref = if use_q8 { as_seen(ty, &x[k * cols..(k + 1) * cols]) } else { x[k * cols..(k + 1) * cols].to_vec() };
                all.expert(eid as usize, ne).matvec(&x_ref, &mut w);
                let e = rel_l2(g, &w);
                if !g.iter().all(|v| v.is_finite()) || !e.is_finite() || e > 1e-4 {
                    eprintln!("FAIL {label} {} moe_gemv expert {eid} rel err {e:.2e}", ty.name());
                    failures += 1;
                }
            }

            // 4. gemm_dense (m = 130) & tiled gemm (3 tiles, mt = 170)
            let m = 130usize;
            let xm = xs(m * cols);
            let (dxm, dym) = (up(gpu, &xm), gpu.zeros::<f32>(m * rows).unwrap());
            gpu.gemm_dense(&dt, m, dxm.addr(), cols, dym.addr(), rows, 0).unwrap();
            let mut wr = vec![0f32; cols];
            let mut want_gm = vec![0f32; m * rows];
            for r in 0..rows {
                t.row(r, &mut wr);
                for (i, xv) in xm.chunks(cols).enumerate() {
                    want_gm[i * rows + r] = wr.iter().zip(xv).map(|(a, b)| f16r(*a) * f16r(*b)).sum();
                }
            }
            let got_gd = down::<f32>(gpu, &dym);
            let e_gd = rel_l2(&got_gd, &want_gm);
            if !got_gd.iter().all(|v| v.is_finite()) || !e_gd.is_finite() || e_gd > 1e-3 {
                eprintln!("FAIL {label} {} gemm_dense rel err {e_gd:.2e}", ty.name());
                failures += 1;
            }

            let (n_x, mt) = (50usize, 170usize);
            let xr = xs(n_x * cols);
            let xrow: Vec<i32> = (0..mt).map(|i| ((i * 7) % n_x) as i32).collect();
            let tiles: Vec<u64> = [(0u64, 128u64), (128, 16), (144, 26)].iter().flat_map(|&(m0, c)| [dt.ptr, m0 | (c << 32)]).collect();
            let (dtl, dxr, drow) = (up(gpu, &tiles), up(gpu, &xr), up(gpu, &xrow));
            let dyt = gpu.zeros::<f32>(mt * rows).unwrap();
            gpu.gemm(ty, rows, cols, dtl.addr(), 3, dxr.addr(), cols, n_x, drow.addr(), dyt.addr(), rows, 0).unwrap();
            let mut want_gt = vec![0f32; mt * rows];
            for r in 0..rows {
                t.row(r, &mut wr);
                for (i, &xri) in xrow.iter().enumerate() {
                    let xv = &xr[xri as usize * cols..][..cols];
                    want_gt[i * rows + r] = wr.iter().zip(xv).map(|(a, b)| f16r(*a) * f16r(*b)).sum();
                }
            }
            let got_gt = down::<f32>(gpu, &dyt);
            let e_gt = rel_l2(&got_gt, &want_gt);
            if !got_gt.iter().all(|v| v.is_finite()) || !e_gt.is_finite() || e_gt > 1e-3 {
                eprintln!("FAIL {label} {} gemm rel err {e_gt:.2e}", ty.name());
                failures += 1;
            }
        }
        assert_eq!(failures, 0, "{label}: {failures} type matrix failures across 31 formats");
    };

    if let Some(metal_xq) = common::metal_with_xq(true) {
        assert_eq!(metal_xq.gemv_input(GgmlType::Q4K), GemvInput::Q8_32);
        run_matrix("metal-xq", &metal_xq);
    }
    if let Some(metal_f32) = common::metal_with_xq(false) {
        assert_eq!(metal_f32.gemv_input(GgmlType::Q4K), GemvInput::F32);
        run_matrix("metal-f32x", &metal_f32);
    }
}

#[cfg(target_os = "macos")]
#[test]
fn metal_codex_review_regressions() {
    let _lock = common::gpu_lock();
    let Some(metal) = common::metal_with_xq(false) else { return };
    let g: &dyn Backend = &metal;

    // 1. In-place RMSNorm at n = 896 (n % 1024 > 768) must not double-normalize tail elements.
    {
        let n = 896usize;
        let dx = up(g, &vec![2.0f32; n]);
        let dw = up(g, &vec![1.0f32; n]);
        g.rms_norm(dx.addr(), n, dw.addr(), dx.addr(), n, n, 1, 0.0).unwrap();
        let got = down::<f32>(g, &dx);
        for (i, &v) in got.iter().enumerate() {
            assert!((v - 1.0).abs() < 1e-5, "in-place rms_norm n=896 elem {i}: got {v}, expected 1.0");
        }
    }

    // 2. Argmax must match CPU f32::total_cmp for NaN values.
    {
        let row = [1.0f32, f32::NAN, 2.0f32];
        let dx = up(g, &row);
        let dout = g.zeros::<i32>(1).unwrap();
        g.argmax_rows(dx.addr(), 3, 1, dout.addr()).unwrap();
        let got = down::<i32>(g, &dout);
        assert_eq!(got[0], 1, "argmax_rows NaN ordering must match f32::total_cmp (expected index 1)");
    }

    // 3. Sparse decode with sliding window must intersect selected positions with [pos+1-win, pos],
    //    and empty selections must emit clean 0.0 without NaN.
    {
        let (nh, nkv, hd, pos, win) = (4usize, 1usize, 64usize, 8usize, 4usize);
        let t = pos + 1;
        let kc = g.zeros::<u16>(g.kv_words(t * nkv * hd, hd)).unwrap();
        let vc = g.zeros::<u16>(g.kv_words_v(t * nkv * hd, hd)).unwrap();
        let mut k_host = vec![0.0f32; t * nkv * hd];
        let mut v_host = vec![0.0f32; t * nkv * hd];
        for p in 0..t {
            for d in 0..hd {
                k_host[p * nkv * hd + d] = if d == 0 { 1.0 } else { 0.0 };
                // Values outside window (p <= 4) are 1.0; inside window (p >= 5) are 0.0.
                v_host[p * nkv * hd + d] = if p < 5 { 1.0 } else { 0.0 };
            }
        }
        let (dk, dv, zero) = (up(g, &k_host), up(g, &v_host), up(g, &[0i32]));
        g.kv_store(dk.addr(), dv.addr(), kc.addr(), vc.addr(), nkv * hd, t, zero.addr(), hd).unwrap();
        let q_host = vec![1.0f32; nh * hd];
        let dq = up(g, &q_host);
        let dstep = up(g, &[pos as i32]);
        // Selected positions: [0, 1, 2, 3, 8] -> with win=4 (window [5..=8]), only position 8 survives (V=0.0).
        let sel = [5i32, 0, 1, 2, 3, 8];
        let dsel = up(g, &sel);
        let dpart = g.zeros::<f32>(nh * ATT_SPLITS * (hd + 2)).unwrap();
        let do_dec = g.zeros::<f32>(nh * hd).unwrap();
        g.attn_decode_q(
            dq.addr(), kc.addr(), vc.addr(), 0, do_dec.addr(), dpart.addr(), dstep.addr(),
            nh, nkv, hd, 1.0 / (hd as f32).sqrt(), 0, 1, 0, dsel.addr(), sel.len(), 0, win,
        ).unwrap();
        let got = down::<f32>(g, &do_dec);
        for (i, &v) in got.iter().enumerate() {
            assert!(v.abs() < 1e-4, "sparse decode SWA elem {i}: got {v}, expected 0.0");
        }

        // Empty selection: sel = [0] must produce clean zeros (no NaN) and zero xq.
        let empty_sel = [0i32, 0, 0, 0];
        let dempty = up(g, &empty_sel);
        let dxq = up(g, &vec![0x7fu8; nh * hd + (nh * hd / 32) * 4]);
        let xq_ret = g.attn_decode_q(
            dq.addr(), kc.addr(), vc.addr(), 0, do_dec.addr(), dpart.addr(), dstep.addr(),
            nh, nkv, hd, 1.0 / (hd as f32).sqrt(), 0, 1, dxq.addr(), dempty.addr(), empty_sel.len(), 0, 0,
        ).unwrap();
        let got_empty = down::<f32>(g, &do_dec);
        assert!(got_empty.iter().all(|&v| v == 0.0), "empty selection produced non-zero or NaN: {:?}", &got_empty[..4]);
        if xq_ret != 0 {
            let qbytes = down::<u8>(g, &dxq);
            assert!(qbytes.iter().all(|&b| b == 0), "empty selection xq output must be zeroed");
        }
    }

    // 4. Q8 vectorized decode vs prefill cancellation test (HD128 GQA8).
    {
        let m_q8 = rusting_strata::metal::Metal::new_with_kv(0, Some(false), Some("q8"), Some("q8")).unwrap();
        let gq8: &dyn Backend = &m_q8;
        let (nh, nkv, hd) = (8usize, 1usize, 128usize);
        let t = 2usize;
        let mut k_host = vec![0.0f32; t * nkv * hd];
        let mut v_host = vec![0.0f32; t * nkv * hd];
        // Construct two keys with near-cancelling dot products against Q.
        for d in 0..hd {
            let s = if d % 2 == 0 { 1.0f32 } else { -1.0f32 };
            k_host[d] = 0.73 * s + 0.013 * ((d as f32) * 0.1).sin();
            k_host[hd + d] = -0.73 * s + 0.013 * ((d as f32) * 0.1).sin();
            v_host[d] = 0.0;
            v_host[hd + d] = 1.0;
        }
        let q_host = vec![1.0f32; nh * hd];
        let kc = gq8.zeros::<u16>(gq8.kv_words(t * nkv * hd, hd)).unwrap();
        let vc = gq8.zeros::<u16>(gq8.kv_words_v(t * nkv * hd, hd)).unwrap();
        let (dk, dv, zero) = (up(gq8, &k_host), up(gq8, &v_host), up(gq8, &[0i32]));
        gq8.kv_store(dk.addr(), dv.addr(), kc.addr(), vc.addr(), nkv * hd, t, zero.addr(), hd).unwrap();
        let dq = up(gq8, &q_host);
        let dstep = up(gq8, &[1i32]);
        let dpart = gq8.zeros::<f32>(nh * ATT_SPLITS * (hd + 2)).unwrap();
        let do_dec = gq8.zeros::<f32>(nh * hd).unwrap();
        let do_pf = gq8.zeros::<f32>(nh * hd).unwrap();
        let sc = 1.0 / (hd as f32).sqrt();
        gq8.attn_decode_gq(
            dq.addr(), kc.addr(), vc.addr(), 0, do_dec.addr(), dpart.addr(), dstep.addr(),
            nh, nkv, hd, sc, 0, 1, 0, 0,
        ).unwrap();
        gq8.attn_prefill(
            dq.addr(), kc.addr(), vc.addr(), 0, do_pf.addr(), dstep.addr(), 1,
            nh, nkv, hd, sc,
        ).unwrap();
        let dec = down::<f32>(gq8, &do_dec);
        let pf = down::<f32>(gq8, &do_pf);
        let err = rel_l2(&dec, &pf);
        assert!(err < 1e-4, "Q8 decode vs prefill cancellation mismatch: rel_l2={err:.2e}, dec[0]={}, pf[0]={}", dec[0], pf[0]);
    }

    // 5. Indirect gemv_rows with negative & out-of-bounds row IDs must emit clean 0.0.
    {
        let (rows, cols) = (8usize, 32usize);
        let w_f32: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.13).sin()).collect();
        let w_bytes: Vec<u8> = w_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let t = Tensor { ty: GgmlType::F32, cols, rows, data: &w_bytes, scale: 1.0 };
        let wt = g.upload_with_use(&t, WeightUse::Matrix).unwrap();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.27).cos()).collect();
        let dx = up(g, &x);
        let ids = [-1i32, 3, rows as i32, 0];
        let dids = up(g, &ids);
        let dy = g.zeros::<f32>(ids.len()).unwrap();
        g.gemv_rows(&wt, dx.addr(), dids.addr(), ids.len(), dy.addr()).unwrap();
        let got = down::<f32>(g, &dy);
        assert_eq!(got[0], 0.0, "negative indirect row ID must yield 0.0");
        assert_eq!(got[2], 0.0, "OOB indirect row ID must yield 0.0");
        let want3: f32 = (0..cols).map(|c| w_f32[3 * cols + c] * x[c]).sum();
        let want0: f32 = (0..cols).map(|c| w_f32[c] * x[c]).sum();
        assert!((got[1] - want3).abs() < 1e-4);
        assert!((got[3] - want0).abs() < 1e-4);
    }

    // 6. Unaligned x_stride = 33 with cols = 32, nt = 2 must match CPU without misaligned float4 UB.
    {
        let (rows, cols, x_stride, nt) = (16usize, 32usize, 33usize, 2usize);
        let w_f32: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.17).sin()).collect();
        let w_bytes: Vec<u8> = w_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let t = Tensor { ty: GgmlType::F32, cols, rows, data: &w_bytes, scale: 1.0 };
        let wt = g.upload_with_use(&t, WeightUse::Matrix).unwrap();
        let x: Vec<f32> = (0..nt * x_stride).map(|i| ((i as f32) * 0.31).cos()).collect();
        let dx = up(g, &x);
        let dy = g.zeros::<f32>(nt * rows).unwrap();
        g.gemvq(&wt, dx.addr(), x_stride, 0, dy.addr(), rows, nt).unwrap();
        let got = down::<f32>(g, &dy);
        for tok in 0..nt {
            for r in 0..rows {
                let want: f32 = (0..cols).map(|c| w_f32[r * cols + c] * x[tok * x_stride + c]).sum();
                assert!((got[tok * rows + r] - want).abs() < 1e-4, "unaligned x_stride tok={tok} r={r}");
            }
        }
    }

    // 7. DeltaNet with non-4-aligned ych = 65 (dk=32, dv=1, nk=nv=1, 2 tokens).
    {
        let (dk, dv, nk, nv, ych, nt) = (32usize, 1usize, 1usize, 1usize, 65usize, 2usize);
        let mut y = vec![0.0f32; nt * ych];
        // Token 0: Q = [0..], K = [1, 0..], V = [0]; Token 1: Q = [1, 0..], K = [1, 0..], V = [1].
        y[dk] = 1.0; // tok 0 K[0]
        y[ych] = 1.0; // tok 1 Q[0]
        y[ych + dk] = 1.0; // tok 1 K[0]
        y[ych + 2 * dk] = 1.0; // tok 1 V[0]
        let dy = up(g, &y);
        let dbeta = up(g, &vec![1.0f32; nt * nv]);
        let dg = up(g, &vec![0.0f32; nt * nv]); // exp(0) = 1
        let ds = g.zeros::<f32>(nv * dk * dv).unwrap();
        let dout = g.zeros::<f32>(nt * nv * dv).unwrap();
        g.deltanet(dy.addr(), ds.addr(), dbeta.addr(), dg.addr(), 0, 0, dout.addr(), nk, nv, false, dk, dv, 1.0, nt, ych, 0, 0).unwrap();
        let got = down::<f32>(g, &dout);
        assert!(got[0].abs() < 1e-4, "DeltaNet ych=65 tok 0: got {}, expected 0.0", got[0]);
        assert!((got[1] - 1.0).abs() < 1e-4, "DeltaNet ych=65 tok 1: got {}, expected 1.0", got[1]);
    }

    // 8. norm_gate_q with two 48-element heads (total 96 = 32-aligned) must match standalone quant_xq.
    if let Some(metal_xq) = common::metal_with_xq(true) {
        let gq: &dyn Backend = &metal_xq;
        let (heads, n) = (2usize, 48usize);
        let total = heads * n;
        let x: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.23).sin()).collect();
        let w: Vec<f32> = (0..n).map(|i| 0.5 + 0.1 * ((i as f32) * 0.19).cos()).collect();
        let z: Vec<f32> = (0..total).map(|i| ((i as f32) * 0.11).cos()).collect();
        let (dw, dz) = (up(gq, &w), up(gq, &z));
        let do_fused = up(gq, &x);
        let do_sep = up(gq, &x);
        let xq_bytes = total + (total / 32) * 4;
        let dq_fused = gq.zeros::<u8>(xq_bytes).unwrap();
        let dq_sep = gq.zeros::<u8>(xq_bytes).unwrap();
        let ret = gq.norm_gate_q(do_fused.addr(), dw.addr(), dz.addr(), n, heads, 1e-6, dq_fused.addr()).unwrap();
        assert_eq!(ret, dq_fused.addr(), "norm_gate_q should return xq addr when total width is 32-aligned");
        gq.norm_gate(do_sep.addr(), dw.addr(), dz.addr(), n, heads, 1e-6).unwrap();
        gq.quant_xq(do_sep.addr(), total, total, 1, dq_sep.addr()).unwrap();
        let bf = down::<u8>(gq, &dq_fused);
        let bs = down::<u8>(gq, &dq_sep);
        assert_eq!(bf, bs, "norm_gate_q with non-32-aligned head width (48x2=96) must match standalone quant_xq");

        // 9. Batched norm_gate_q fallback and batched argmax_rows must preserve internal producer->consumer barriers.
        let do_bat = up(gq, &x);
        let dq_bat = gq.zeros::<u8>(xq_bytes).unwrap();
        let arg_in = up(gq, &[1.0f32, 9.0, 2.0, 3.0]);
        let arg_out = gq.zeros::<i32>(1).unwrap();
        gq.batch(&mut || {
            let ret = gq.norm_gate_q(do_bat.addr(), dw.addr(), dz.addr(), n, heads, 1e-6, dq_bat.addr())?;
            assert_eq!(ret, dq_bat.addr());
            gq.argmax_rows(arg_in.addr(), 4, 1, arg_out.addr())?;
            Ok(())
        }).unwrap();
        assert_eq!(down::<u8>(gq, &dq_bat), bs, "batched norm_gate_q fallback must match reference");
        assert_eq!(down::<i32>(gq, &arg_out), vec![1], "batched argmax_rows must preserve stage barrier");
    }

    // 10. Empty physical matrix (rows = 0) indirect gemv_rows must NOT bypass phys_rows bound.
    {
        let cols = 32usize;
        let empty_buf = up(g, &vec![1.0f32; 2 * cols]);
        let wt_empty = rusting_strata::backend::GpuTensor::new(GgmlType::F32, 0, cols, empty_buf);
        let dx = up(g, &vec![1.0f32; cols]);
        let dids = up(g, &[0i32, 1i32]);
        let dy = up(g, &[42.0f32, 42.0f32]);
        g.gemv_rows(&wt_empty, dx.addr(), dids.addr(), 2, dy.addr()).unwrap();
        assert_eq!(down::<f32>(g, &dy), vec![0.0, 0.0], "empty physical matrix indirect gemv_rows must emit 0.0");
    }
}
/// The operations of the image encoders that work in f16 (`to_f16` to `vit_attn_x16`) and `vit_attn`, each against plain f64 code. Sizes
/// leave partial tiles: 256 rows a tile in the products, 64 keys in the attention.
#[test]
fn f16_encoder_ops_match_cpu() {
    use half::f16;
    let f = |x: &[f16]| x.iter().map(|v| v.to_f32() as f64).collect::<Vec<_>>();
    let halves = |g: &dyn Backend, b: &rusting_strata::backend::Buf| down::<u16>(g, b).into_iter().map(f16::from_bits).collect::<Vec<_>>();
    let up16 = |g: &dyn Backend, v: &[f32]| up(g, &v.iter().map(|&x| f16::from_f32(x).to_bits()).collect::<Vec<u16>>());
    let near = |what: &str, got: &[f64], want: &[f64], tol: f64| {
        assert_eq!(got.len(), want.len(), "{what}");
        let (e, s) = got.iter().zip(want).fold((0.0, 0.0), |(e, s), (a, b)| (e + (a - b) * (a - b), s + b * b));
        eprintln!("  {what}: relative error {:.1e}", (e / s).sqrt());
        assert!((e / s).sqrt() < tol, "{what}: relative error {:.1e}, not under {tol:.0e}", (e / s).sqrt());
    };
    let rnd = |n: usize, seed: u32, size: f32| {
        let mut s = seed;
        (0..n).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); ((s >> 9) as f32 / 4194304.0 - 1.0) * size }).collect::<Vec<f32>>()
    };
    let _gpu = common::gpu_lock();
    for (bk, gpu) in common::backends() {
        let g = &*gpu;
        eprintln!("backend {bk}");
        // Rounding, and what it leaves: together they are x to about 22 bits.
        let x = rnd(3000, 1, 90.0);
        let (gx, gh, gr) = (up(g, &x), g.zeros::<u16>(3000).unwrap(), g.zeros::<u16>(3000).unwrap());
        g.to_f16(gx.addr(), gh.addr(), gr.addr(), 3000).unwrap();
        let (h, r) = (halves(g, &gh), halves(g, &gr));
        assert!(h.iter().zip(&x).all(|(h, &x)| *h == f16::from_f32(x)), "to_f16 rounds to the nearest");
        near("to_f16 with its rest", &h.iter().zip(&r).map(|(h, r)| h.to_f32() as f64 + r.to_f32() as f64 / 2048.0).collect::<Vec<_>>(), &x.iter().map(|&v| v as f64).collect::<Vec<_>>(), 1e-6);
        // x += y and its norm.
        let (n, rows) = (640usize, 5usize);
        let (x, y, w) = (rnd(n * rows, 2, 3.0), rnd(n * rows, 3, 3.0), rnd(n, 4, 1.0));
        let (gx, gy, gw, go) = (up(g, &x), up(g, &y), up(g, &w), g.zeros::<u16>(n * rows).unwrap());
        g.add_norm_f16(gx.addr(), gy.addr(), gw.addr(), go.addr(), n, rows, 1e-5).unwrap();
        let sum: Vec<f64> = x.iter().zip(&y).map(|(a, b)| *a as f64 + *b as f64).collect();
        near("add_norm_f16: the sum", &down::<f32>(g, &gx).iter().map(|&v| v as f64).collect::<Vec<_>>(), &sum, 1e-6);
        let want: Vec<f64> = sum.chunks_exact(n).flat_map(|r| {
            let k = 1.0 / (r.iter().map(|v| v * v).sum::<f64>() / n as f64 + 1e-5).sqrt();
            r.iter().zip(&w).map(|(v, w)| v * k * *w as f64).collect::<Vec<_>>()
        }).collect();
        near("add_norm_f16", &f(&halves(g, &go)), &want, 5e-4);
        // The gated middle, made smaller.
        let (n, rows) = (1024usize, 3usize);
        let x = rnd(2 * n * rows, 5, 9.0);
        let (gx, go, gr) = (up(g, &x), g.zeros::<u16>(n * rows).unwrap(), g.zeros::<u16>(n * rows).unwrap());
        g.swiglu_f16(gx.addr(), go.addr(), gr.addr(), n, rows, 0.25).unwrap();
        let want: Vec<f64> = x.chunks_exact(2 * n).flat_map(|r| (0..n).map(|i| { let v = r[i] as f64; v / (1.0 + (-v).exp()) * r[n + i] as f64 * 0.25 }).collect::<Vec<_>>()).collect();
        let (h, r) = (f(&halves(g, &go)), f(&halves(g, &gr)));
        near("swiglu_f16", &h, &want, 5e-4);
        near("swiglu_f16 with its rest", &h.iter().zip(&r).map(|(h, r)| h + r / 2048.0).collect::<Vec<_>>(), &want, 1e-5);
        // Q, K and V side by side: the first two turned, V in tiles.
        let (n, nh, hd) = (200usize, 3usize, 128usize);
        let ld = nh * hd;
        let qkv = rnd(3 * n * ld, 6, 1.5);
        let tab: Vec<f32> = rnd(n * hd / 2, 7, 3.0).iter().flat_map(|a| [a.cos(), a.sin()]).collect();
        let (gx, gt) = (up(g, &qkv), up(g, &tab));
        let [gq, gk] = [(); 2].map(|_| g.zeros::<u16>(n * ld).unwrap());
        let gv = g.zeros::<u16>(n.next_multiple_of(64) * ld).unwrap();
        g.vit_rope_tab(gx.addr(), 3 * ld, gt.addr(), gq.addr(), n, nh, hd).unwrap();
        g.vit_rope_tab(gx.addr() + 4 * ld as u64, 3 * ld, gt.addr(), gk.addr(), n, nh, hd).unwrap();
        g.vit_v_tiles(gx.addr() + 8 * ld as u64, 3 * ld, gv.addr(), n, nh, hd).unwrap();
        let turned = |part: usize| -> Vec<f64> {
            (0..n * ld).map(|i| {
                let (t, c) = (i / ld, i % ld);
                let (at, a) = ((3 * t + part) * ld + c, t * hd + c % hd);
                let v = |i: usize| qkv[i] as f64;
                if c % 2 == 0 { v(at) * tab[a] as f64 - v(at + 1) * tab[a + 1] as f64 } else { v(at - 1) * tab[a] as f64 + v(at) * tab[a - 1] as f64 }
            }).collect()
        };
        let (q, k) = (turned(0), turned(1));
        near("vit_rope_tab", &f(&halves(g, &gq)), &q, 5e-4);
        near("vit_rope_tab, second part", &f(&halves(g, &gk)), &k, 5e-4);
        let v = |t: usize, h: usize, d: usize| if t < n { qkv[(3 * t + 2) * ld + h * hd + d] as f64 } else { 0.0 };
        let want: Vec<f64> = (0..n.next_multiple_of(64) * ld).map(|i| v(i / (64 * ld) * 64 + i % 64, i / (64 * hd) % nh, i / 64 % hd)).collect();
        near("vit_v_tiles", &f(&halves(g, &gv)), &want, 5e-4);
        let scale = 1.0 / (hd as f64).sqrt();
        {
            let mut want = vec![0f64; n * ld];
            for h in 0..nh {
                for i in 0..n {
                    let s: Vec<f64> = (0..n).map(|j| (0..hd).map(|d| q[i * ld + h * hd + d] * k[j * ld + h * hd + d]).sum::<f64>() * scale).collect();
                    let top = s.iter().cloned().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = s.iter().map(|x| (x - top).exp()).collect();
                    let z: f64 = e.iter().sum();
                    for d in 0..hd { want[i * ld + h * hd + d] = (0..n).map(|j| e[j] / z * v(j, h, d)).sum(); }
                }
            }
            let (whole, half) = (g.zeros::<f32>(n * ld).unwrap(), g.zeros::<u16>(n * ld).unwrap());
            // `vit_attn` takes heads of 128 on every card: the encoder's way without `vit_attn_x16`.
            let f32s = |x: &[f64]| up(g, &x.iter().map(|&v| v as f32).collect::<Vec<_>>());
            let vs: Vec<f64> = (0..n * ld).map(|i| v(i / ld, i % ld / hd, i % hd)).collect();
            let (fq, fk, fv) = (f32s(&q), f32s(&k), f32s(&vs));
            g.vit_attn(fq.addr(), fk.addr(), fv.addr(), whole.addr(), n, nh, hd, scale as f32).unwrap();
            near("vit_attn", &down::<f32>(g, &whole).iter().map(|&v| v as f64).collect::<Vec<_>>(), &want, 2e-3);
            if !g.vit_x16_ok(hd) { eprintln!("  SKIP: {bk}: no vit_attn_x16"); continue; }
            g.vit_attn_x16(gq.addr(), gk.addr(), gv.addr(), whole.addr(), false, n, nh, hd, scale as f32).unwrap();
            g.vit_attn_x16(gq.addr(), gk.addr(), gv.addr(), half.addr(), true, n, nh, hd, scale as f32).unwrap();
            near("vit_attn_x16", &down::<f32>(g, &whole).iter().map(|&v| v as f64).collect::<Vec<_>>(), &want, 2e-3);
            near("vit_attn_x16 to f16", &f(&halves(g, &half)), &want, 2e-3);
        }
        // The product: rows and positions that leave partial tiles, x rows and y rows apart.
        for (rows, cols, n) in [(328usize, 192usize, 300usize), (8, 64, 1)] {
            let (w, x) = (rnd(rows * cols, 8, 0.3), rnd(n * (cols + 8), 9, 2.0));
            let t = GpuTensor::new(GgmlType::F16, rows, cols, up16(g, &w)).with_scale(0.5);
            if !g.gemm_x16_ok(&t) { eprintln!("  SKIP: {bk}: no gemm_x16"); break; }
            let (gx, ys) = (up16(g, &x), rows + 4);
            let gy = up(g, &vec![7f32; n * ys]);
            g.gemm_x16(&t, n, gx.addr(), cols + 8, gy.addr(), ys).unwrap();
            let y = down::<f32>(g, &gy);
            assert!(y.chunks_exact(ys).all(|r| r[rows..].iter().all(|&v| v == 7.0)), "gemm_x16 writes past its rows");
            let r16 = |v: f32| f16::from_f32(v).to_f64();
            let want: Vec<f64> = (0..n * rows).map(|i| 0.5 * (0..cols).map(|j| r16(w[i % rows * cols + j]) * r16(x[i / rows * (cols + 8) + j])).sum::<f64>()).collect();
            near("gemm_x16", &y.chunks_exact(ys).flat_map(|r| r[..rows].iter().map(|&v| v as f64)).collect::<Vec<_>>(), &want, 1e-5);
        }
    }
}

/// Experimental `STRATA_VK_F16_ACC=1` (`gemm_f_mm_f16.spv`): explicitly selects the tiled f16vec2-accumulator path,
/// confirms it differs from the exact FP32 `gemm_f_mm.spv` default, and reports its relative L2 error per type.
#[test]
fn gemm_f16_acc_reports_error() {
    let Some(p) = common::model_path() else { return };
    if let Ok(sel) = std::env::var("STRATA_TEST_BACKENDS") {
        if !sel.split(',').any(|s| s.trim().eq_ignore_ascii_case("vulkan")) {
            eprintln!("SKIP: vulkan (filtered)");
            return;
        }
    }
    let _gpu = common::gpu_lock();
    let _no_coop = common::EnvVar::set(&_gpu, "STRATA_VK_NO_COOP", "1");
    let _mm = common::EnvVar::set(&_gpu, "STRATA_VK_MM", "1");
    let _dp4 = common::EnvVar::set(&_gpu, "STRATA_VK_DP4", "0");
    let _f16 = common::EnvVar::set(&_gpu, "STRATA_VK_F16_ACC", "1");
    let gpu_vk = match common::vk_new() {
        Ok(g) => g,
        Err(e) if format!("{e}") == "Vulkan init" => { eprintln!("SKIP: vulkan: {e:#}"); return; }
        Err(e) => panic!("{e:#}"),
    };
    let _f16_off = common::EnvVar::set(&_gpu, "STRATA_VK_F16_ACC", "0");
    let gpu_fp32_vk = common::vk_new().unwrap();
    let gpu: &dyn Backend = &gpu_vk;
    let gpu_fp32: &dyn Backend = &gpu_fp32_vk;
    let g = Gguf::open(&p).unwrap();
    let w = Weights::new(&g).unwrap();
    let mut seen = std::collections::BTreeSet::new();
    let mut tested = 0usize;
    let mut differed = 0usize;
    for (name, info) in &g.tensors {
        let Ok(ty) = GgmlType::from_u32(info.ty) else { continue };
        if info.dims.len() < 2 || info.dims[0] % 256 != 0 || !seen.insert(ty.name()) { continue; }
        let t = w.get(name).unwrap();
        let (dt, dt32) = (gpu.upload(&t).unwrap(), gpu_fp32.upload(&t).unwrap());
        let (rows, n_x, m) = (t.rows.min(100), 50, 170);
        let x = xs(n_x * t.cols);
        let xrow: Vec<i32> = (0..m).map(|i| ((i * 7) % n_x) as i32).collect();
        let tiles: Vec<u64> = [(0u64, 128u64), (128, 16), (144, 26)].iter().flat_map(|&(m0, c)| [dt.ptr, m0 | c << 32]).collect();
        let tiles32: Vec<u64> = [(0u64, 128u64), (128, 16), (144, 26)].iter().flat_map(|&(m0, c)| [dt32.ptr, m0 | c << 32]).collect();
        let (dtl, dx, dr) = (up(gpu, &tiles), up(gpu, &x), up(gpu, &xrow));
        let (dtl32, dx32, dr32) = (up(gpu_fp32, &tiles32), up(gpu_fp32, &x), up(gpu_fp32, &xrow));
        let (dy, dy32) = (gpu.zeros::<f32>(m * rows).unwrap(), gpu_fp32.zeros::<f32>(m * rows).unwrap());
        gpu.gemm(t.ty, rows, t.cols, dtl.addr(), 3, dx.addr(), t.cols, n_x, dr.addr(), dy.addr(), rows, 0).unwrap();
        gpu_fp32.gemm(t.ty, rows, t.cols, dtl32.addr(), 3, dx32.addr(), t.cols, n_x, dr32.addr(), dy32.addr(), rows, 0).unwrap();
        let (got, got32) = (down::<f32>(gpu, &dy), down::<f32>(gpu_fp32, &dy32));
        let mut wr = vec![0f32; t.cols];
        let mut want = vec![0f32; m * rows];
        for r in 0..rows {
            t.row(r, &mut wr);
            for (i, &xr) in xrow.iter().enumerate() {
                let xv = &x[xr as usize * t.cols..][..t.cols];
                want[i * rows + r] = wr.iter().zip(xv).map(|(a, b)| f16_in("vulkan", *a) * f16_in("vulkan", *b)).sum();
            }
        }
        let e16 = rel_l2(&got, &want);
        let e32 = rel_l2(&got32, &want);
        let diff = got.iter().zip(got32.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        if diff > 0 { differed += 1; }
        tested += 1;
        eprintln!("{:8} {name}: f16_acc rel err {e16:.2e} (fp32 default {e32:.2e}, {diff} elems differ)", ty.name());
        assert!(e32 <= 1e-4, "{} fp32 default ({name}): rel err {e32}", ty.name());
        assert!(got.iter().all(|v| v.is_finite()), "{} f16_acc ({name}): non-finite output", ty.name());
        assert!(e16 <= 5e-3, "{} f16_acc ({name}): rel err {e16}", ty.name());
    }
    assert!(tested > 0 && differed > 0, "expected f16_acc path to run and differ from FP32 ({tested} tested, {differed} differed)");
}

/// Exact FP16 inputs make the CUDA prefill result independent of reduction order.
/// Run with STRATA_CUDA_BLAS=1 to cover the optional path as well as the short fallback.
#[test]
fn cuda_dense_prefill_strides_and_activations() {
    let (rows, cols) = (264, 512);
    let (xs, ys) = (cols + 4, rows + 8);
    for (bk, gpu) in common::backends() {
        if bk != "cuda" { continue; }
        let gpu = &*gpu;
        let mut data = vec![0u8; rows * cols * 2];
        for r in 0..rows {
            let at = 2 * (r * cols + (r * 7) % cols);
            data[at..at + 2].copy_from_slice(&0x3f80u16.to_le_bytes()); // BF16 1
        }
        let w = gpu.upload(&Tensor { ty: GgmlType::BF16, cols, rows, data: &data, scale: 0.5 }).unwrap();
        for n in [1023, 1024, 1025] {
            let input: Vec<f32> = (0..n * xs).map(|i| (i % 31) as f32 - 15.0).collect();
            let x = up(gpu, &input);
            for act in [0, 1, 2] {
                let y = up(gpu, &vec![1.0f32; n * ys]);
                gpu.gemm_dense(&w, n, x.addr(), xs, y.addr(), ys, act).unwrap();
                let got = down::<f32>(gpu, &y);
                for i in 0..n {
                    for r in 0..rows {
                        let v = 0.5 * input[i * xs + (r * 7) % cols];
                        let want = match act { 0 => v, 1 => v / (1.0 + (-1.0f32).exp()), _ => v + 1.0 };
                        assert!((got[i * ys + r] - want).abs() < 1e-5, "n={n} act={act} token={i} row={r}");
                    }
                    assert!(got[i * ys + rows..(i + 1) * ys].iter().all(|&v| v == 1.0));
                }
            }
        }
    }
}

#[test]
fn cuda_prompt_rms_norm_matches_short_calls() {
    for (bk, gpu) in common::backends() {
        if bk != "cuda" { continue; }
        let gpu = &*gpu;
        for n in [64, 96, 128, 160, 256, 320] {
            let input = xs(n * 256);
            let w = up(gpu, &xs(n));
            let full = up(gpu, &input);
            let split = up(gpu, &input);
            gpu.rms_norm(full.addr(), n, w.addr(), full.addr(), n, n, 256, 1e-6).unwrap();
            for offset in [0, 128] {
                let p = split.addr() + (4 * n * offset) as u64;
                gpu.rms_norm(p, n, w.addr(), p, n, n, 128, 1e-6).unwrap();
            }
            let a = down::<f32>(gpu, &full);
            let b = down::<f32>(gpu, &split);
            assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "width {n}");
        }
    }
}

/// With 128 MiB scratch the SwiGLU product spans two tiles. Check both ends of
/// every sampled token and the boundary, including the short last tile.
#[test]
fn cuda_dense_prefill_q8_tiled_swiglu() {
    if std::env::var("STRATA_CUDA_BLAS").as_deref() != Ok("1") { return; }
    for (bk, gpu) in common::backends() {
        if bk != "cuda" { continue; }
        let gpu = &*gpu;
        let (n, rows, cols) = (2048, 14344, 512);
        let mut data = vec![0u8; rows * cols / 32 * 34];
        for r in 0..rows {
            let at = r * (cols / 32) * 34;
            data[at..at + 2].copy_from_slice(&0x3c00u16.to_le_bytes()); // FP16 1
            data[at + 2] = (1 + r % 5) as u8;
        }
        let w = gpu.upload(&Tensor { ty: GgmlType::Q8_0, cols, rows, data: &data, scale: 1.0 }).unwrap();
        let x = up(gpu, &vec![1.0f32; n * cols]);
        let y = gpu.zeros::<f32>(n * rows).unwrap();
        gpu.gemm_dense(&w, n, x.addr(), cols, y.addr(), rows, 0).unwrap();
        gpu.gemm_dense(&w, n, x.addr(), cols, y.addr(), rows, SAME_X | 1).unwrap();
        for token in [0, 1, n - 1] {
            for (r, got) in gpu.get::<f32>(&y, token * rows, rows).unwrap().into_iter().enumerate() {
                let v = (1 + r % 5) as f32;
                assert!((got - v * v / (1.0 + (-v).exp())).abs() < 1e-4, "{token} {r} {got}");
            }
        }
    }
}
