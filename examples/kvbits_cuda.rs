//! One CUDA KV cache trial. See tools/bench_kvbits.py for paired runs.
use anyhow::ensure;
use clap::Parser;
use rusting_strata::{
    gguf::Gguf, gpu_model::kvbits::Trial, model::Model, ops, tokenizer::Tokenizer,
};
use std::{path::PathBuf, time::Instant};

#[derive(Parser)]
struct Args {
    model: PathBuf,
    #[arg(long)]
    codec: Option<PathBuf>,
    /// Retain this percentage of historical prompt rows (lossy below 100).
    #[arg(long, default_value_t = 100)]
    keep_percent: usize,
    /// Prompt tokens. Without a file, use the built-in benchmark prompt.
    #[arg(long, required_unless_present = "prompt_file")]
    length: Option<usize>,
    /// Use a UTF-8 prompt as-is, or its first --length tokens.
    #[arg(long)]
    prompt_file: Option<PathBuf>,
    /// Prefill one layer at a time. Beyond 32K this tests throughput only.
    #[arg(long, requires = "codec")]
    layerwise: bool,
    #[arg(long, default_value_t = 32)]
    decode: usize,
    /// Reference continuation (JSON array). Without it, record greedy IDs.
    #[arg(long)]
    ids: Option<PathBuf>,
}

fn main() -> anyhow::Result<()> {
    let a = Args::parse();
    let limit = if a.layerwise { 262144 } else { 32768 };
    ensure!(
        (1..=limit - 34).contains(&a.decode),
        "invalid decode length"
    );
    let steps = a.decode + 2;
    let max_prompt = limit - steps;
    if let Some(length) = a.length {
        ensure!(
            (32..=max_prompt).contains(&length),
            "expected 32..={max_prompt} prompt tokens including room for decode and two warmup steps"
        );
    }
    let gg = Gguf::open(&a.model)?;
    let tok = Tokenizer::from_gguf(&gg)?;
    let prompt = if let Some(file) = a.prompt_file {
        let mut ids = tok.encode(&std::fs::read_to_string(file)?)?;
        if let Some(length) = a.length {
            ensure!(
                ids.len() >= length,
                "file contains only {} tokens",
                ids.len()
            );
            ids.truncate(length);
        }
        ids
    } else {
        let ids = tok.encode(include_str!("../docs/USAGE.md"))?;
        let suffix =
            tok.encode("\n\nTo start the server with a model, run the following command:\n")?;
        let length = a.length.unwrap();
        ensure!(
            suffix.len() <= length,
            "prompt too short for benchmark suffix"
        );
        ids.into_iter()
            .cycle()
            .take(length - suffix.len())
            .chain(suffix)
            .collect()
    };
    let length = prompt.len();
    ensure!(
        (32..=max_prompt).contains(&length),
        "got {length} tokens, expected 32..={max_prompt} prompt tokens"
    );
    if length + steps > 32768 {
        eprintln!("Beyond native 32K context. Unscaled RoPE, for throughput testing only.");
    }
    let m = Model::load(&gg)?;
    let forced: Option<Vec<u32>> = a
        .ids
        .map(|path| -> anyhow::Result<_> { Ok(serde_json::from_slice(&std::fs::read(path)?)?) })
        .transpose()?;
    if let Some(ids) = &forced {
        ensure!(
            ids.len() == steps && ids.iter().all(|&x| (x as usize) < m.cfg.n_vocab),
            "bad continuation"
        );
    }
    let mut trial = if a.layerwise {
        Trial::new_layerwise(&m, length + steps, a.codec.as_deref().unwrap())?
    } else {
        Trial::new(&m, length + steps, a.codec.as_deref())?
    };
    let before = trial.cache_bytes();
    let start = Instant::now();
    let mut logits = trial.prefill_with_keep(&prompt, a.keep_percent)?;
    let prefill = start.elapsed().as_secs_f64();
    let after = trial.cache_bytes();
    let mut top = Vec::new();
    let mut start = Instant::now();
    for i in 0..steps {
        ensure!(logits.iter().all(|x| x.is_finite()), "nonfinite logits");
        let predicted = ops::argmax(&logits) as u32;
        top.push(predicted);
        let token = forced.as_ref().map_or(predicted, |ids| ids[i]);
        if i == 2 {
            start = Instant::now();
        }
        logits = trial.step(token)?;
    }
    let decode = start.elapsed().as_secs_f64();
    ensure!(logits.iter().all(|x| x.is_finite()), "nonfinite logits");
    top.push(ops::argmax(&logits) as u32);
    let text = tok.decode(&top)?;
    let result = serde_json::json!({"length":length,"layerwise":a.layerwise,"keep_percent":a.keep_percent,"before":before,"after":after,"prefill_s":prefill,"decode_s":decode,
        "pp":length as f64/prefill,"tg":a.decode as f64/decode,"top":top,"text":text});
    println!("{result}");
    Ok(())
}
