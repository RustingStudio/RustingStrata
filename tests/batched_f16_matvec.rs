//! The batched matvec (`matvec_many`) must agree with a single `matvec` on the same matrices, and both with a
//! manual dot over the stored bytes. On the GPU the batch path dispatches on the tensor's stamp while
//! `Backend::upload` converts F16 weights to F32 in VRAM, so a stamp of the file type made the quantized kernel
//! read F32 bytes as int8 and return garbage; the stamps now follow the upload type. The matrices here are
//! built in memory, so the test runs anywhere with no model file.
use rusting_strata::deepseek::mat::{Mat, matvec_many};
use rusting_strata::quant::GgmlType;

fn f16_mat(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect()
}

fn f16(b: &[u8], i: usize) -> f32 {
    half::f16::from_le_bytes([b[i * 2], b[i * 2 + 1]]).to_f32()
}

/// Deterministic values in [-0.5, 0.5): xorshift, so the test has no seed file or RNG dependency.
fn values(n: usize) -> Vec<f32> {
    let mut st: u64 = 0x243F6A8885A308D3;
    (0..n).map(|_| {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        (st >> 32) as f32 / (1u64 << 32) as f32 - 0.5
    }).collect()
}

#[test]
fn batched_f16_matvec_matches_single_and_manual_dot() {
    let (rows_a, rows_b, cols) = (64usize, 96, 128);
    let va = values(rows_a * cols);
    let vb = values(rows_b * cols);
    let da = f16_mat(&va);
    let db = f16_mat(&vb);
    let a = Mat { data: &da, ty: GgmlType::F16, rows: rows_a, cols, cpu: false, gpu: None, scale: 1.0 };
    let b = Mat { data: &db, ty: GgmlType::F16, rows: rows_b, cols, cpu: false, gpu: None, scale: 1.0 };

    // A unit vector: y[r] must be W[r, 0], read straight from the stored F16 bytes.
    let mut x = vec![0f32; cols];
    x[0] = 1.0;
    let mut ya = vec![0f32; rows_a];
    a.matvec(&x, &mut ya);
    for r in 0..rows_a {
        let want = f16(&da, r * cols);
        assert!((ya[r] - want).abs() < 1e-4, "matvec(e0) row {r}: got {} want {want}", ya[r]);
    }

    // A realistic x: the batched result must match the single matvecs row for row.
    let x = values(cols);
    let mut ya2 = vec![0f32; rows_a];
    let mut yb = vec![0f32; rows_b];
    a.matvec(&x, &mut ya2);
    b.matvec(&x, &mut yb);
    let many = matvec_many(&[a, b], &x, 0);
    assert_eq!(many.len(), rows_a + rows_b);
    for (r, (got, want)) in many.iter().zip(ya2.iter().chain(yb.iter())).enumerate() {
        assert!((got - want).abs() < 1e-3, "matvec_many row {r}: got {got} want {want}");
    }

    // A manual dot over the stored bytes backs both, for two rows of each matrix.
    for &(d, off, r) in &[(da.as_slice(), 0usize, 0usize), (da.as_slice(), 0, rows_a - 1), (db.as_slice(), rows_a, 0), (db.as_slice(), rows_a, rows_b - 1)] {
        let row = &d[r * cols * 2..(r + 1) * cols * 2];
        let s: f32 = (0..cols).map(|i| f16(row, i) * x[i]).sum();
        assert!((s - many[off + r]).abs() < 1e-2, "manual row {r}: {s} vs batched {}", many[off + r]);
    }
}