//! Single-thread ns per row of int_dot / int_dot4 / int_dot8 on a real expert row (gate of a layer of each type).
use rusting_strata::gguf::Gguf;
use rusting_strata::model::Model;
use rusting_strata::cpu_moe::{int_dot, int_dot4, int_dot8, quantize_q8k};
use std::time::Instant;
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let g = Gguf::open(std::path::Path::new(&a[1]))?;
    let m = Model::load(&g)?;
    let mut seen = std::collections::BTreeSet::new();
    for il in 0..m.cfg.n_layer {
        for name in ["ffn_gate_exps.weight", "ffn_down_exps.weight"] {
            let Ok(t) = m.w.layer(il, name) else { continue };
            if !seen.insert(t.ty.name()) { continue; }
            let e = t.expert(7, m.cfg.n_expert);
            let rb = e.row_bytes();
            let xs: Vec<Vec<_>> = (0..8).map(|k| quantize_q8k(&(0..t.cols).map(|i| ((i * 31 + k * 7) % 97) as f32 * 0.01 - 0.5).collect::<Vec<f32>>())).collect();
            let rows = 64.min(e.rows);
            let it = 2000;
            let d1 = int_dot(t.ty).unwrap();
            let t0 = Instant::now();
            let mut s = 0f32;
            for _ in 0..it { for r in 0..rows { for k in 0..8 { s += d1(&e.data[r * rb..(r + 1) * rb], &xs[k]); } } }
            let n1 = t0.elapsed().as_nanos() as f64 / (it * rows) as f64;
            let n4 = int_dot4(t.ty).map(|d4| { let t0 = Instant::now(); for _ in 0..it { for r in 0..rows { for k in [0, 4] { s += d4(&e.data[r * rb..(r + 1) * rb], [&xs[k], &xs[k + 1], &xs[k + 2], &xs[k + 3]])[0]; } } } t0.elapsed().as_nanos() as f64 / (it * rows) as f64 });
            let n8 = int_dot8(t.ty).map(|d8| { let t0 = Instant::now(); for _ in 0..it { for r in 0..rows { s += d8(&e.data[r * rb..(r + 1) * rb], std::array::from_fn(|k| &xs[k][..]))[0]; } } t0.elapsed().as_nanos() as f64 / (it * rows) as f64 });
            let mut buf = vec![0f32; t.cols];
            let t0 = Instant::now();
            for _ in 0..it { for r in 0..rows { e.row(r, &mut buf); s += buf[r % t.cols]; } }
            let nd = t0.elapsed().as_nanos() as f64 / (it * rows) as f64;
            println!("  dequant row to f32: {nd:.0} ns");
            println!("{:8} {} cols {:5}: 8 tokens per row: 8x dot {:6.0} ns, 2x dot4 {:>6} ns, dot8 {:>6} ns ({s:.0})", t.ty.name(), name, t.cols, n1,
                     n4.map_or("-".into(), |v| format!("{v:.0}")), n8.map_or("-".into(), |v| format!("{v:.0}")));
        }
    }
    Ok(())
}
