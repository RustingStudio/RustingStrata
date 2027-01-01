mod common;
use rusting_strata::{
    gguf::Gguf, gpu_model::kvbits::Trial, model::Model, ops, tokenizer::Tokenizer,
};
use std::path::PathBuf;

#[test]
#[ignore = "requires CUDA, STRATA_MODEL (Qwen3-4B) and STRATA_KVB_CODEC"]
fn layerwise_matches_regular_prefill() -> anyhow::Result<()> {
    let _gpu = common::gpu_lock();
    let gg = Gguf::open(&PathBuf::from(std::env::var("STRATA_MODEL")?))?;
    let m = Model::load(&gg)?;
    let codec = PathBuf::from(std::env::var("STRATA_KVB_CODEC")?);
    let ids = Tokenizer::from_gguf(&gg)?.encode(include_str!("../docs/USAGE.md"))?;
    // The final eight queries straddle a 512-token chunk boundary. Decode
    // far enough for two encoder flushes with a partially filled last tile.
    let (prompt, rest) = ids.split_at(516);
    for percent in [100, 25] {
        let run = |layerwise| -> anyhow::Result<Vec<usize>> {
            let ctx = prompt.len() + 18;
            let mut t = if layerwise {
                Trial::new_layerwise(&m, ctx, &codec)?
            } else {
                Trial::new(&m, ctx, Some(&codec))?
            };
            let logits = t.prefill_with_keep(prompt, percent)?;
            let mut predictions = vec![ops::argmax(&logits)];
            for &id in &rest[..18] {
                let logits = t.step(id)?;
                assert!(logits.iter().all(|x| x.is_finite()));
                predictions.push(ops::argmax(&logits));
            }
            Ok(predictions)
        };
        let regular = run(false)?;
        let layerwise = run(true)?;
        assert_eq!(regular[0], layerwise[0]);
        // Different cuBLAS tile sizes can round a few packed levels differently.
        let matches = regular
            .iter()
            .zip(&layerwise)
            .filter(|(x, y)| x == y)
            .count();
        assert!(matches >= 18, "{percent}% retention, {matches}/19 matched");
    }
    Ok(())
}
