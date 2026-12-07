use rusting_strata::{
    backend, gguf::Gguf, gpu_model::GpuModel, loop_adapter::Adapter, model::Model,
};
use std::path::PathBuf;

fn same_logits(actual: &[f32], expected: &[f32], depth: usize, stage: &str) {
    assert_eq!(actual.len(), expected.len(), "T={depth} {stage} vocabulary");
    let mut different = 0;
    let mut max_abs = 0.0f32;
    let mut first = None;
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && b.is_finite(),
            "T={depth} {stage} non-finite token {i}: {a}, {b}"
        );
        if a != b {
            first.get_or_insert((i, a, b));
            different += 1;
            max_abs = max_abs.max((a - b).abs());
        }
    }
    assert!(
        different == 0,
        "T={depth} {stage}: {different} logits differ, first (token, actual, expected) {first:?}, maximum absolute error {max_abs}"
    );
}

#[test]
#[ignore = "requires exclusive CUDA device, STRATA_LOOP_GGUF and STRATA_LOOP_BUNDLES"]
fn checkpoint_and_reset_reproduce_logits_t1() -> anyhow::Result<()> {
    check_replay(1)
}

#[test]
#[ignore = "requires exclusive CUDA device, STRATA_LOOP_GGUF and STRATA_LOOP_BUNDLES"]
fn checkpoint_and_reset_reproduce_logits_t2() -> anyhow::Result<()> {
    check_replay(2)
}

#[test]
#[ignore = "requires exclusive CUDA device, STRATA_LOOP_GGUF and STRATA_LOOP_BUNDLES"]
fn checkpoint_and_reset_reproduce_logits_t3() -> anyhow::Result<()> {
    check_replay(3)
}

fn check_replay(depth: usize) -> anyhow::Result<()> {
    let path = PathBuf::from(std::env::var("STRATA_LOOP_GGUF")?);
    let bundles = PathBuf::from(std::env::var("STRATA_LOOP_BUNDLES")?);
    let gguf = Gguf::open(&path)?;
    let model = Model::load(&gguf)?;
    let ids: Vec<u32> = (0..39).map(|i| 100 + (i * 73) % 1024).collect();
    let replay_ids: Vec<u32> = (0..1024).map(|i| 100 + (i * 73) % 1024).collect();
    let gpu = backend::open(Some("cuda"), 0)?;
    let mut engine = if depth == 1 {
        GpuModel::load(&model, gpu, 1040, 16, 512 << 20, 0)?
    } else {
        let dir = bundles.join("sushi").join(format!("default_t{depth}"));
        let adapter = Adapter::load(&dir, Some(depth))?;
        GpuModel::load_looped(&model, gpu, 1040, 16, 512 << 20, &adapter)?
    };
    engine.short = 0;
    engine.adapt_every = 0;
    let first = engine.prefill(&ids)?;
    assert!(first.iter().all(|x| x.is_finite()));
    engine.save_state()?;
    let continuation = engine.step(1234)?;
    engine.step(2345)?;
    engine.restore_state()?;
    same_logits(&engine.step(1234)?, &continuation, depth, "checkpoint");
    engine.reset()?;
    same_logits(&engine.prefill(&ids)?, &first, depth, "reset");
    same_logits(&engine.step(1234)?, &continuation, depth, "decode");
    engine.reset()?;
    engine.prefill(&ids[..16])?;
    same_logits(&engine.prefill(&ids[16..])?, &first, depth, "split prefill");
    same_logits(&engine.step(1234)?, &continuation, depth, "split decode");

    engine.reset()?;
    let (cold, reused) = engine.prefill_cached(&ids, 16, 32)?;
    assert_eq!(reused, 0, "T={depth} cold cache");
    same_logits(&cold, &first, depth, "cold logits");
    let mut branch = ids.clone();
    branch[38] += 1;
    let (warm, reused) = engine.prefill_cached(&branch, 16, 32)?;
    assert_eq!(reused, 32, "T={depth} shared prefix");
    engine.reset()?;
    same_logits(&engine.prefill(&branch)?, &warm, depth, "branch logits");

    // This budget holds one 32-token host checkpoint, including its
    // convolution, GDN, QSA, PLE, and KV history, but cannot hold two GDN copies.
    let recurrent_visits = 30 + 12 * (depth - 1);
    engine.cache_ram = recurrent_visits * 2_195_456 * 3 / 2;
    engine.erase_slot(0)?;
    for (owner, expected_hit) in [(11, 0), (12, 0), (13, 0), (12, 32), (11, 0)] {
        engine.owner = owner;
        let (logits, hit) = engine.prefill_cached(&ids, 0, 32)?;
        assert_eq!(hit, expected_hit, "T={depth} owner {owner} parked prefix");
        same_logits(&logits, &first, depth, "owner and eviction replay");
    }
    engine.erase_slot(0)?;
    let (_, hit) = engine.prefill_cached(&ids, 0, 32)?;
    assert_eq!(hit, 0, "T={depth} erased sequence");
    engine.erase_slot(0)?;
    let (cold, hit) = engine.prefill_cached(&replay_ids, 0, 1019)?;
    assert_eq!(hit, 0, "T={depth} cold 1K replay");
    let continuation_ids = [1234, 2345, 3456, 4567];
    let mut cold_steps = Vec::new();
    for token in continuation_ids {
        cold_steps.push(engine.step(token)?);
    }
    let (warm, hit) = engine.prefill_cached(&replay_ids, 0, 1019)?;
    assert_eq!(hit, 1019, "T={depth} 1K replay suffix");
    same_logits(&warm, &cold, depth, "1K five-token suffix replay");
    for (i, (token, expected)) in continuation_ids.into_iter().zip(cold_steps).enumerate() {
        let stage = format!("1K replay decode step {}", i + 1);
        same_logits(&engine.step(token)?, &expected, depth, &stage);
    }
    check_reply_cache(&mut engine, &ids, depth)?;
    check_reference_token(&mut engine, &ids, depth)
}

fn check_reply_cache(
    engine: &mut GpuModel<'_>,
    prompt: &[u32],
    depth: usize,
) -> anyhow::Result<()> {
    let history = 32;
    let reply = [314, 279, 1025, 1200];
    let next_turn = [173, 319, 611, 840, 1234];
    let tail = [980, 1024];
    let keep = prompt.len() + reply.len() + next_turn.len();
    let next: Vec<_> = [prompt, &reply, &next_turn, &tail].concat();
    engine.cache_ram = 0;
    engine.reset()?;
    engine.prefill_cached(prompt, 0, history)?;
    for token in reply {
        engine.step(token)?;
    }
    engine.keep_reply(&reply, 0)?;
    let (warm, reused) = engine.prefill_cached(&next, 0, keep)?;
    assert_eq!(reused, prompt.len() + reply.len(), "T={depth} reply reuse");

    engine.reset()?;
    engine.prefill_cached(prompt, 0, history)?;
    for token in reply {
        engine.step(token)?;
    }
    engine.prefill(&next_turn)?;
    let expected = engine.prefill(&tail)?;
    same_logits(&warm, &expected, depth, "next turn after kept reply");

    // A chat template may remove the previous reasoning. Restore the shorter history.
    engine.reset()?;
    engine.prefill_cached(prompt, 0, history)?;
    for token in reply {
        engine.step(token)?;
    }
    engine.keep_reply(&reply, 0)?;
    let rewritten: Vec<_> = [&prompt[..history], &next_turn[..], &tail].concat();
    let (warm, reused) = engine.prefill_cached(&rewritten, 0, history + next_turn.len())?;
    assert_eq!(reused, history, "T={depth} rewritten history");
    engine.reset()?;
    engine.prefill(&prompt[..history])?;
    engine.prefill(&next_turn)?;
    let expected = engine.prefill(&tail)?;
    same_logits(&warm, &expected, depth, "next turn after rewritten reply");
    Ok(())
}

fn check_reference_token(
    engine: &mut GpuModel<'_>,
    ids: &[u32],
    depth: usize,
) -> anyhow::Result<()> {
    engine.reset()?;
    let prompt = engine.prefill(ids)?;
    assert_eq!(
        rusting_strata::ops::argmax(&prompt),
        314,
        "T={depth} first reference position"
    );
    engine.save_state()?;
    let decode = engine.step(314)?;
    engine.restore_state()?;
    let batched_row = engine.prefill(&[314])?;
    engine.restore_state()?;
    engine.short = 1 + ids.len();
    same_logits(
        &engine.prefill(&[314])?,
        &decode,
        depth,
        "scalar prefill dispatch",
    );
    engine.short = 0;

    engine.reset()?;
    let full = engine.prefill(&[ids, &[314]].concat())?;
    for (label, logits) in [
        ("decode", &decode),
        ("single batched row", &batched_row),
        ("full prefill", &full),
    ] {
        assert!(
            logits.iter().all(|x| x.is_finite()),
            "T={depth} {label} non-finite"
        );
        let expected = rusting_strata::ops::argmax(logits);
        let (max_abs, square_sum) =
            logits
                .iter()
                .zip(&decode)
                .fold((0.0f32, 0.0f64), |(max, sum), (&a, &b)| {
                    let delta = (a - b).abs();
                    (max.max(delta), sum + f64::from(delta).powi(2))
                });
        let rmse = (square_sum / logits.len() as f64).sqrt();
        eprintln!(
            "T={depth} {label} argmax {expected}, max_abs {max_abs:.6}, RMSE {rmse:.6} vs decode"
        );
        assert_eq!(expected, 279, "T={depth} {label} second reference position");
    }
    Ok(())
}

#[test]
#[ignore = "requires exclusive CUDA and 128K F16 cache capacity"]
fn long_prefix_replay_t3() -> anyhow::Result<()> {
    let gguf = Gguf::open(&PathBuf::from(std::env::var("STRATA_LOOP_GGUF")?))?;
    let model = Model::load(&gguf)?;
    let bundles = PathBuf::from(std::env::var("STRATA_LOOP_BUNDLES")?);
    let adapter = Adapter::load(&bundles.join("sushi/default_t3"), Some(3))?;
    let gpu = backend::open(Some("cuda"), 0)?;
    let mut engine = GpuModel::load_looped(&model, gpu, 131072, 4096, 512 << 20, &adapter)?;
    engine.short = 0;
    engine.adapt_every = 0;
    let ids: Vec<u32> = (0..130753).map(|i| 100 + (i * 73) % 1024).collect();
    let boundary = 130654;
    let (cold, hit) = engine.prefill_cached(&ids, 0, boundary)?;
    assert_eq!(hit, 0);
    let next = engine.step(1234)?;
    let (warm, hit) = engine.prefill_cached(&ids, 0, boundary)?;
    assert_eq!(hit, boundary);
    same_logits(&warm, &cold, 3, "128K prefix replay");
    same_logits(&engine.step(1234)?, &next, 3, "128K decode after replay");
    Ok(())
}
