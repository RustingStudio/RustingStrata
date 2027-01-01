//! A LoRA adapter for the small NemoChonk models of the tests.
use rusting_strata::gguf::Gguf;
use std::collections::HashMap;

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

/// A LoRA in GGUF for the matrices `names` of `g`: random factors of rank `rank`, every change about `size` of the matrix's values.
/// Matrices of a block share A. Returns what each matrix becomes more, `alpha / rank * B A`.
pub fn write_lora(path: &std::path::Path, g: &Gguf, names: &[String], rank: usize, size: f32, seed0: u64) -> HashMap<String, Vec<f32>> {
    const ALPHA: f32 = 3.0;
    let mut hdr = b"GGUF".to_vec();
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(2 * names.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&1u64.to_le_bytes());
    write_str(&mut hdr, "adapter.lora.alpha");
    hdr.extend_from_slice(&6u32.to_le_bytes());
    hdr.extend_from_slice(&ALPHA.to_le_bytes());
    let (mut data, mut deltas) = (Vec::<u8>::new(), HashMap::new());
    let rnd = |n: usize, s: f32, mut seed: u64| -> Vec<f32> {
        (0..n).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); s * ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) }).collect()
    };
    for (i, name) in names.iter().enumerate() {
        let t = &g.tensors[name];
        let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        let w = rusting_strata::weights::Tensor { ty: rusting_strata::quant::GgmlType::from_u32(t.ty).unwrap(), cols, rows, data: g.bytes(t), scale: 1.0 }.to_f32();
        let rms = (w.iter().map(|v| v * v).sum::<f32>() / w.len() as f32).sqrt();
        let block = name.split('.').nth(1).and_then(|b| b.parse::<u64>().ok()).unwrap_or(99);
        // The entries of B A have variance rank / 9.
        let (a, b) = (rnd(rank * cols, 1.0, seed0 + block), rnd(rows * rank, size * rms * 3.0 / (rank as f32).sqrt() / (ALPHA / rank as f32), 1000 * seed0 + i as u64));
        let d = (0..rows * cols).map(|i| ALPHA / rank as f32 * (0..rank).map(|k| b[i / cols * rank + k] * a[k * cols + i % cols]).sum::<f32>()).collect();
        deltas.insert(name.clone(), d);
        for (n, dims, v) in [("lora_a", [cols, rank], &a), ("lora_b", [rank, rows], &b)] {
            data.resize(data.len().next_multiple_of(32), 0);
            write_str(&mut hdr, &format!("{name}.{n}"));
            hdr.extend_from_slice(&2u32.to_le_bytes());
            for d in dims { hdr.extend_from_slice(&(d as u64).to_le_bytes()); }
            hdr.extend_from_slice(&0u32.to_le_bytes());
            hdr.extend_from_slice(&(data.len() as u64).to_le_bytes());
            for x in v { data.extend_from_slice(&x.to_le_bytes()); }
        }
    }
    hdr.resize(hdr.len().next_multiple_of(32), 0);
    hdr.extend_from_slice(&data);
    std::fs::write(path, hdr).unwrap();
    deltas
}
