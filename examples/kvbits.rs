//! Greedy text completion with the experimental Qwen3-4B CPU KVBits cache.
use clap::Parser;
use rusting_strata::{
    gguf::Gguf,
    model::{
        CpuKvPrecision, Model, State,
        kvbits::{Codec, Session},
    },
    ops,
    tokenizer::Tokenizer,
};
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    model: PathBuf,
    codec: PathBuf,
    prompt: String,
    #[arg(short, default_value_t = 24)]
    n: usize,
    /// Compare decode predictions on identical token IDs against an F16 CPU cache.
    #[arg(long)]
    compare_f16: bool,
}

fn main() -> anyhow::Result<()> {
    let a = Args::parse();
    let gg = Gguf::open(&a.model)?;
    let model = Model::load(&gg)?;
    let tok = Tokenizer::from_gguf(&gg)?;
    let ids = tok.encode(&a.prompt)?;
    let codec = Codec::load(&a.codec)?;
    let (mut session, mut logits) = Session::prefill(&model, codec, &ids)?;
    let mut reference = a.compare_f16.then(|| {
        let mut state = State::new_with_kv(&model.cfg, CpuKvPrecision::F16);
        model.prefill(&mut state, &ids, &mut |_| {});
        state
    });
    let mut matched = 0;
    let mut compared = 0;
    let mut generated = Vec::new();
    let eos = tok.eos_ids();
    for i in 0..a.n {
        anyhow::ensure!(logits.iter().all(|v| v.is_finite()), "nonfinite logits");
        let next = ops::argmax(&logits) as u32;
        if eos.contains(&next) {
            break;
        }
        generated.push(next);
        if i + 1 < a.n {
            logits = session.step(next)?;
            if let Some(state) = &mut reference {
                let exact = model.step(state, next);
                matched += usize::from(ops::argmax(&exact) == ops::argmax(&logits));
                compared += 1;
            }
        }
    }
    if compared > 0 {
        eprintln!("F16 top-1 agreement on decode steps {matched}/{compared}");
    }
    println!("{}", tok.decode(&generated)?);
    eprintln!(
        "{} prompt tokens, {} coded rows, {} logical cache bytes excluding codec",
        ids.len(),
        session.coded_tokens(),
        session.cache_bytes()
    );
    Ok(())
}
