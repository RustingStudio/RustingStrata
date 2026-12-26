//! Run NemoChonk on token ids and write the final logits: `nemochonk_run GGUF OUT_DIR ID,ID,... [N_GEN]`.
//! `STRATA_DS_DUMP=dir` also dumps the per-layer tensors; STRATA_DS_GPU=0 keeps everything on the host.
use rusting_strata::{gguf::Gguf, nemochonk::forward::NemoModel, tokenizer::Tokenizer};

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() >= 4, "usage: nemochonk_run GGUF OUT_DIR ID,ID,... [N_GEN]");
    let g = Gguf::open(std::path::Path::new(&a[1]))?;
    let ids: Vec<u32> = a[3].split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?;
    let n_gen: usize = a.get(4).map_or(Ok(0), |s| s.parse())?;
    let mut m = NemoModel::new(&g)?;
    let t = std::time::Instant::now();
    let mut logits = m.prefill(&ids)?;
    eprintln!("prefill {} tokens: {:.1}s", ids.len(), t.elapsed().as_secs_f64());
    std::fs::create_dir_all(&a[2])?;
    std::fs::write(format!("{}/logits.f32", a[2]), logits.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
    let top = |l: &[f32]| { let mut i: Vec<usize> = (0..l.len()).collect(); i.sort_by(|&x, &y| l[y].total_cmp(&l[x])); i.truncate(20); i };
    for i in top(&logits) { println!("{i} {:.4}", logits[i]); }
    let mut out = vec![];
    for _ in 0..n_gen {
        let next = top(&logits)[0] as u32;
        out.push(next);
        logits = m.step(next)?;
    }
    if n_gen > 0 { println!("generated: {out:?}\n{}", Tokenizer::from_gguf(&g)?.decode(&out)?); }
    Ok(())
}
