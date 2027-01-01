//! gpu_model's paged KV end to end (`--kv-stream`): the same model, prompt and greedy decode under the contiguous and
//! the paged pool must land on the same tokens ‒ the paged kernels are bit-identical to the contiguous ones over the
//! same values (tests/kv_paged_attn.rs), so the whole path (paged store, paged attention, and the streaming
//! coordination: prepare → write-back → reload → stream-ins → page table) must not move the logits.
//! The model is a small synthetic dense `qwen3` built on disk (the model.rs `sensenova_loop` test's pattern), so the
//! test needs no external model file: 16 all-attention layers, n_embd 64, 8 query heads of 256 over 2 KV heads (the
//! qwen4exp cache geometry: hd 256, GQA 8:2), ff 128, vocab 32, deterministic pseudo-random f32 weights. q8 K/V (the
//! paged cache's target mode): a K/V row is 512*17/16 = 544 bytes, so one layer's K+V page is 2*544*256 = 278528
//! bytes ‒ past the 64 KiB inline-copy limit, so the stream-ins take the backend's staging path, as the real model's
//! do. The 16 layers' 4456448-byte slot fits STRATA_KV_RESIDENT_MIB=5 exactly once (one resident pool slot), and
//! STRATA_KV_RING_PAGES=8 keeps the ring slots small (2.2 MB a layer). The context spans 8 pages (ctx 2048): the
//! prefill chunks evict the early pages, whose KV writes back to the host store and streams back through the ring in
//! later ubatches (several pages at a time, as a long context's attended set does); every decode step streams the
//! evicted pages again. Vulkan and HIP (STRATA_TEST_BACKEND=hip); the CUDA backend compiles the paged kernels but
//! has no launchers yet. Serialized around device creation like the kv tests.
mod common;
use rusting_strata::{backend::Backend, gguf::Gguf, gpu_model::GpuModel, kv_stream::PAGE_SIZE, model::Model, ops};

const N_LAYER: usize = 16;
const N_EMBD: usize = 64;
const N_HEAD: usize = 8;
const N_KV: usize = 2;
const HD: usize = 256;
const N_FF: usize = 128;
const VOCAB: usize = 32;
const CTX: usize = 2048;
const CHUNK: usize = 256;
const N_IDS: usize = 1024;
const NSTEP: usize = 6;

/// Build the synthetic dense qwen3 GGUF in `dir` (tensor dims in the ggml order the codebase uses: `[in, out]`,
/// `token_embd` `[n_embd, vocab]`), deterministic values, F32. `qsa`: add the QSA indexer (its four weight sets per
/// layer + the `attention.indexer.*` metadata), so `qsa_on` fires and the selection-driven streaming path runs.
/// `mtp`: add the in-file MTP draft head (the `nextn` block at layer N_LAYER: `nextn_predict_layers` metadata, the
/// head's layer tensors and its `nextn.*` weights), so `spec_step` drafts. Returns the file path.
fn build_model(dir: &std::path::Path, qsa: bool, mtp: bool) -> std::path::PathBuf {
    let mut kvs = Vec::new();
    let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
    let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
    let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
    let u = |b: &mut Vec<u8>, k: &str, v: u32| w_kv(b, k, 4, &v.to_le_bytes());
    s(&mut kvs, "general.architecture", "qwen3");
    // The head's block counts as a block (config: n_layer = block_count - nextn_predict_layers).
    u(&mut kvs, "qwen3.block_count", (N_LAYER + mtp as usize) as u32);
    if mtp { u(&mut kvs, "qwen3.nextn_predict_layers", 1); }
    u(&mut kvs, "qwen3.embedding_length", N_EMBD as u32);
    u(&mut kvs, "qwen3.feed_forward_length", N_FF as u32);
    u(&mut kvs, "qwen3.attention.head_count", N_HEAD as u32);
    u(&mut kvs, "qwen3.attention.head_count_kv", N_KV as u32);
    u(&mut kvs, "qwen3.attention.key_length", HD as u32);
    w_kv(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", 6, &(1e-6f32).to_le_bytes());
    // The rope's rotated dims, as real models carry it (Qwen4-35B-A3B: 64 of its 256-dim heads). Without it the
    // config defaults n_rot to head_dim (256) — wider than the indexer's 128-dim heads: qsa_pool would read shared
    // memory past its 128 floats and rope_neox would rotate across head rows, so the selection would race.
    u(&mut kvs, "qwen3.rope.dimension_count", 64);
    let mut n_kv = 9;  // the entries above
    if mtp { n_kv += 1; }
    if qsa {
        // The indexer: 4 heads of 128 (the GPU kernels' QSA_H/QSA_D), top_k 8 (2 blocks + the tail): the selection
        // path fires from position 12 on, as the mask/sel read-backs and their streaming exercise.
        u(&mut kvs, "qwen3.attention.indexer.head_count", 4);
        u(&mut kvs, "qwen3.attention.indexer.key_length", 128);
        u(&mut kvs, "qwen3.attention.indexer.top_k", 8);
        n_kv += 3;
    }

    let mut hdr = Vec::new();
    let mut body = Vec::new();
    let mut seed = 1usize;
    let mut add_t = |name: &str, dims: &[u64], scale: f32| {
        w_s(&mut hdr, name);
        hdr.extend((dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend(d.to_le_bytes()); }
        hdr.extend(0u32.to_le_bytes()); // F32
        hdr.extend((body.len() as u64).to_le_bytes());
        let n: usize = dims.iter().product::<u64>() as usize;
        for i in 0..n {
            let v = if scale == 0.0 { 1.0f32 } else { (((seed * 31 + i * 17 + 7) % 97) as f32 - 48.0) * scale };
            body.extend_from_slice(&v.to_le_bytes());
        }
        seed += 1;
        while body.len() % 32 != 0 { body.push(0); }
    };
    add_t("token_embd.weight", &[N_EMBD as u64, VOCAB as u64], 0.02);
    add_t("output_norm.weight", &[N_EMBD as u64], 0.0);
    add_t("output.weight", &[N_EMBD as u64, VOCAB as u64], 0.02);
    for il in 0..N_LAYER {
        add_t(&format!("blk.{il}.attn_norm.weight"), &[N_EMBD as u64], 0.0);
        add_t(&format!("blk.{il}.post_attention_norm.weight"), &[N_EMBD as u64], 0.0);
        add_t(&format!("blk.{il}.attn_q_norm.weight"), &[HD as u64], 0.0);
        add_t(&format!("blk.{il}.attn_k_norm.weight"), &[HD as u64], 0.0);
        add_t(&format!("blk.{il}.attn_q.weight"), &[N_EMBD as u64, (N_HEAD * HD) as u64], 0.01);
        add_t(&format!("blk.{il}.attn_k.weight"), &[N_EMBD as u64, (N_KV * HD) as u64], 0.01);
        add_t(&format!("blk.{il}.attn_v.weight"), &[N_EMBD as u64, (N_KV * HD) as u64], 0.01);
        add_t(&format!("blk.{il}.attn_output.weight"), &[(N_HEAD * HD) as u64, N_EMBD as u64], 0.01);
        add_t(&format!("blk.{il}.ffn_gate.weight"), &[N_EMBD as u64, N_FF as u64], 0.01);
        add_t(&format!("blk.{il}.ffn_up.weight"), &[N_EMBD as u64, N_FF as u64], 0.01);
        add_t(&format!("blk.{il}.ffn_down.weight"), &[N_FF as u64, N_EMBD as u64], 0.01);
        if qsa {
            // The indexer's weights: k_proj out of QSA_D (the pooled key dim), q_proj out of QSA_H * QSA_D (the
            // query heads), and the two 128-value norms.
            add_t(&format!("blk.{il}.indexer.k_proj.weight"), &[N_EMBD as u64, 128], 0.01);
            add_t(&format!("blk.{il}.indexer.q_proj.weight"), &[N_EMBD as u64, 512], 0.01);
            add_t(&format!("blk.{il}.indexer.q_norm.weight"), &[128], 0.0);
            add_t(&format!("blk.{il}.indexer.k_norm.weight"), &[128], 0.0);
        }
    }
    if mtp {
        // The head: the model geometry's layer tensors at block N_LAYER, plus its nextn weights (enorm/hnorm, the
        // eh projection 2*n_embd -> n_embd, the shared head norm).
        let il = N_LAYER;
        add_t(&format!("blk.{il}.attn_norm.weight"), &[N_EMBD as u64], 0.0);
        add_t(&format!("blk.{il}.post_attention_norm.weight"), &[N_EMBD as u64], 0.0);
        add_t(&format!("blk.{il}.attn_q_norm.weight"), &[HD as u64], 0.0);
        add_t(&format!("blk.{il}.attn_k_norm.weight"), &[HD as u64], 0.0);
        add_t(&format!("blk.{il}.attn_q.weight"), &[N_EMBD as u64, (N_HEAD * HD) as u64], 0.01);
        add_t(&format!("blk.{il}.attn_k.weight"), &[N_EMBD as u64, (N_KV * HD) as u64], 0.01);
        add_t(&format!("blk.{il}.attn_v.weight"), &[N_EMBD as u64, (N_KV * HD) as u64], 0.01);
        add_t(&format!("blk.{il}.attn_output.weight"), &[(N_HEAD * HD) as u64, N_EMBD as u64], 0.01);
        add_t(&format!("blk.{il}.ffn_gate.weight"), &[N_EMBD as u64, N_FF as u64], 0.01);
        add_t(&format!("blk.{il}.ffn_up.weight"), &[N_EMBD as u64, N_FF as u64], 0.01);
        add_t(&format!("blk.{il}.ffn_down.weight"), &[N_FF as u64, N_EMBD as u64], 0.01);
        add_t(&format!("blk.{il}.nextn.enorm.weight"), &[N_EMBD as u64], 0.0);
        add_t(&format!("blk.{il}.nextn.hnorm.weight"), &[N_EMBD as u64], 0.0);
        add_t(&format!("blk.{il}.nextn.eh_proj.weight"), &[(2 * N_EMBD) as u64, N_EMBD as u64], 0.01);
        add_t(&format!("blk.{il}.nextn.shared_head_norm.weight"), &[N_EMBD as u64], 0.0);
    }
    let n_tensors = 3 + N_LAYER * (if qsa { 15 } else { 11 }) + mtp as usize * 15;
    let mut gg = Vec::new();
    gg.extend(b"GGUF");
    gg.extend(3u32.to_le_bytes());
    gg.extend((n_tensors as u64).to_le_bytes());
    gg.extend((n_kv as u64).to_le_bytes());
    gg.extend(&kvs);
    gg.extend(&hdr);
    while gg.len() % 32 != 0 { gg.push(0); }
    gg.extend(&body);
    let p = dir.join("paged_qwen3.gguf");
    std::fs::write(&p, &gg).unwrap();
    p
}

/// One run: load the synthetic model with (or without) the paged pool, chunk-prefill the ids, then greedy-decode
/// `NSTEP` tokens. The paged run sets the single-slot resident budget; `ring` caps each layer's ring slot's pages
/// (a scattered QSA selection can span many pages, so the QSA run raises it). Returns the greedy tokens (the prompt's
/// next + `NSTEP` decoded) and the last prompt token's logits.
fn run(p: &std::path::Path, kv_stream: bool, ring: usize) -> anyhow::Result<(Vec<u32>, Vec<f32>)> {
    run_with_stream(p, kv_stream, ring, None)
}

fn run_with_stream(p: &std::path::Path, kv_stream: bool, ring: usize, dense_resident: Option<usize>) -> anyhow::Result<(Vec<u32>, Vec<f32>)> {
    unsafe {
        std::env::set_var("STRATA_KV_K", "q8");
        std::env::set_var("STRATA_KV_V", "q8");
        std::env::set_var("STRATA_KV", "q8");
        std::env::set_var("STRATA_KV_Q8", "1");
        if kv_stream {
            std::env::set_var("STRATA_KV_STREAM", "1");
            // One slot: the 16 layers' K+V slot (4456448 bytes) fits 5 MB exactly once, so the context's early pages
            // evict and the eviction write-back + the ring stream-ins run for real, several pages at a time. The ring
            // slots stay small (8 pages a layer) so the test fits beside other GPU work.
            std::env::set_var("STRATA_KV_RESIDENT_MIB", "5");
            std::env::set_var("STRATA_KV_RING_PAGES", &ring.to_string());
        } else {
            std::env::remove_var("STRATA_KV_STREAM");
            std::env::remove_var("STRATA_KV_RESIDENT_MIB");
            std::env::remove_var("STRATA_KV_RING_PAGES");
        }
    }
    let g = Gguf::open(p)?;
    let m = Model::load(&g)?;
    // The ids cycle through the small vocab (they need not be unique); the prompt must span both pages so page 1 is
    // written (and page 0 evicted + streamed back), and fit the context with the decode steps.
    let ids: Vec<u32> = (0..N_IDS).map(|i| (i % (VOCAB - 1) + 1) as u32).collect();
    assert!(ids.len() > PAGE_SIZE, "prompt {} tokens must exceed one page ({PAGE_SIZE})", ids.len());
    assert!(ids.len() + NSTEP + 2 <= CTX, "prompt {} tokens + {NSTEP} steps exceed ctx {CTX}", ids.len());
    let gpu: Box<dyn Backend> = common::paged_backend_new()?;
    let mut gm = match dense_resident {
        Some(n) => GpuModel::load_with_stream_config(&m, gpu, CTX, CHUNK, 64 << 20, 0, n,
            rusting_strata::gpu_model::WeightStreamConfig::sync(), None)?,
        None => GpuModel::load(&m, gpu, CTX, CHUNK, 64 << 20, 0)?,
    };
    assert_eq!(gm.paged_kv(), kv_stream, "the paged pool should be {} with --kv-stream (gate or sizing)", kv_stream);
    let pre = gm.prefill(&ids)?;
    let mut toks = vec![ops::argmax(&pre) as u32];
    for _ in 0..NSTEP {
        let lg = gm.step(toks[toks.len() - 1])?;
        toks.push(ops::argmax(&lg) as u32);
    }
    unsafe {
        std::env::remove_var("STRATA_KV_K");
        std::env::remove_var("STRATA_KV_V");
        std::env::remove_var("STRATA_KV");
        std::env::remove_var("STRATA_KV_Q8");
        std::env::remove_var("STRATA_KV_STREAM");
        std::env::remove_var("STRATA_KV_RESIDENT_MIB");
        std::env::remove_var("STRATA_KV_RING_PAGES");
    }
    Ok((toks, pre))
}

/// Skip a test when no paged backend device opens (a machine without a GPU must not fail the suite).
fn skip_without_paged_backend() -> bool {
    match common::paged_backend_new() {
        Ok(_) => false,
        Err(e) => { eprintln!("SKIP: no paged backend device: {e:#}"); true }
    }
}

#[test]
fn gpu_model_paged_kv_matches_contiguous() {
    let _gpu = common::gpu_lock();
    if skip_without_paged_backend() { return; }
    let dir = std::env::temp_dir().join(format!("strata_paged_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p = build_model(&dir, false, false);
    let (toks_c, pre_c) = run(&p, false, 8).unwrap();
    let (_, pre_c2) = run(&p, false, 8).unwrap();
    let (toks_p, pre_p) = run(&p, true, 8).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let diff2 = pre_c.iter().zip(&pre_c2).fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
    eprintln!("dense contiguous-vs-contiguous max |dlogit| {diff2:.6}");
    // The prompt's logits: the same ops over the same cache bytes (the paged store writes them identically), so they
    // must match to rounding; the greedy tokens must match exactly.
    let range = pre_c.iter().fold(f32::MIN, |a, &b| a.max(b)) - pre_c.iter().fold(f32::MAX, |a, &b| a.min(b));
    let diff = pre_c.iter().zip(&pre_p).fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
    eprintln!("last prompt token: argmax {} vs {}, max |dlogit| {diff:.6} (range {range:.2}); tokens {:?}",
        ops::argmax(&pre_c), ops::argmax(&pre_p), &toks_p);
    assert!(diff < 1e-4, "last prompt logits differ by {diff} (range {range})");
    assert_eq!(toks_c, toks_p, "greedy tokens differ between the contiguous and the paged KV");
}

/// The same parity end to end with the QSA indexer on: every layer selects its top blocks + the tail, and the
/// selection-driven streaming runs (the prefill mask and the decode sel read-backs, the per-layer tables, the
/// resident/streamed mix under eviction). The paged run must still land the contiguous one's tokens ‒ the selection
/// sets and the pages they resolve to are the same on both sides.
#[test]
fn gpu_model_paged_qsa_matches_contiguous() {
    let _gpu = common::gpu_lock();
    if skip_without_paged_backend() { return; }
    let dir = std::env::temp_dir().join(format!("strata_paged_qsa_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p = build_model(&dir, true, false);
    let (toks_c, pre_c) = run(&p, false, 8).unwrap();
    let (toks_c2, pre_c2) = run(&p, false, 8).unwrap();
    let (toks_p, pre_p) = run(&p, true, 16).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let range = pre_c.iter().fold(f32::MIN, |a, &b| a.max(b)) - pre_c.iter().fold(f32::MAX, |a, &b| a.min(b));
    let diff = pre_c.iter().zip(&pre_p).fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
    let diff2 = pre_c.iter().zip(&pre_c2).fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
    eprintln!("contiguous-vs-contiguous max |dlogit| {diff2:.6}; tokens equal {}", toks_c == toks_c2);
    eprintln!("QSA last prompt token: argmax {} vs {}, max |dlogit| {diff:.6} (range {range:.2}); tokens {:?}",
        ops::argmax(&pre_c), ops::argmax(&pre_p), &toks_p);
    assert!(diff < 1e-4, "QSA paged logits differ by {diff} (range {range})");
    assert_eq!(toks_c, toks_p, "QSA greedy tokens differ between the contiguous and the paged KV");
}

/// The QSA selection's run-to-run determinism at model scale: two contiguous runs of the same model and prompt must
/// land the same masks and the same logits, bit for bit. (A model whose rope.dimension_count exceeds the indexer's
/// head dim makes qsa_pool read shared memory past its rows and rope_neox rotate across head rows — the selection
/// then races — so the model must carry a sane rope.dimension_count, as build_model now does.)
#[test]
fn qsa_selection_is_deterministic_e2e() {
    let _gpu = common::gpu_lock();
    if skip_without_paged_backend() { return; }
    let dir = std::env::temp_dir().join(format!("strata_qsa_det_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p = build_model(&dir, true, false);
    unsafe {
        std::env::set_var("STRATA_KV_K", "q8");
        std::env::set_var("STRATA_KV_V", "q8");
        std::env::set_var("STRATA_KV_Q8", "1");
        std::env::remove_var("STRATA_KV_STREAM");
    }
    let probe = |p: &std::path::Path| -> anyhow::Result<(Vec<u32>, Vec<f32>)> {
        let g = Gguf::open(p)?;
        let m = Model::load(&g)?;
        let ids: Vec<u32> = (0..N_IDS).map(|i| (i % (VOCAB - 1) + 1) as u32).collect();
        let gpu: Box<dyn Backend> = common::paged_backend_new()?;
        let mut gm = GpuModel::load(&m, gpu, CTX, CHUNK, 64 << 20, 0)?;
        // One chunk only: the parity must not depend on later chunks' state.
        let pre = gm.prefill(&ids[..CHUNK.min(ids.len())])?;
        Ok((gm.qsa_mask_dbg(CHUNK * 16), pre))
    };
    let (mask1, pre1) = probe(&p).unwrap();
    let (mask2, pre2) = probe(&p).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let mask_diff = mask1.iter().zip(&mask2).filter(|(a, b)| a != b).count();
    let dlogit = pre1.iter().zip(&pre2).fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
    eprintln!("masks: {mask_diff} of {} words differ; max |dlogit| {dlogit:.6}", mask1.len());
    assert_eq!(mask_diff, 0, "QSA masks differ between two identical runs");
    assert_eq!(dlogit, 0.0, "QSA logits differ between two identical runs");
}
/// One speculative-decode pass on a loaded model: `reset`, prefill `ids`, then draft-verify (`spec_step`, greedy)
/// until `NSTEP` tokens are out. Returns the tokens and the draft counters (made, accepted) — cumulative over the
/// instance, so a caller that runs two prompts diffs them.
fn spec_decode(gm: &mut GpuModel, ids: &[u32]) -> anyhow::Result<(Vec<u32>, (usize, usize))> {
    gm.reset().unwrap();
    let mut t = ops::argmax(&gm.prefill(ids)?) as u32;
    let (mut out, mut row) = (vec![], 0);
    while out.len() < NSTEP {
        let (toks, nx, r) = gm.spec_step(t, row, &mut ops::Sampler::greedy())?;
        (t, row) = (nx, r);
        out.extend(toks);
    }
    out.truncate(NSTEP);
    Ok((out, gm.drafts))
}

/// One MTP run: load with `k = 2` drafts, the q8 KV under the single-slot budget (or contiguous; `mtp_flag` sets
/// STRATA_KV_STREAM_MTP, which pages the head), then two prompts — the second shares the first's first half (prefix
/// reuse across a `reset`: the pool's pages and the head's position restart clean). Returns both token lists, the
/// draft counters and whether the head rode the pool.
fn run_mtp(p: &std::path::Path, kv_stream: bool, mtp_flag: bool, ring: usize, ids: &[u32], ids2: &[u32]) -> anyhow::Result<(Vec<u32>, Vec<u32>, (usize, usize), bool)> {
    unsafe {
        std::env::set_var("STRATA_KV_K", "q8");
        std::env::set_var("STRATA_KV_V", "q8");
        std::env::set_var("STRATA_KV", "q8");
        std::env::set_var("STRATA_KV_Q8", "1");
        if kv_stream {
            std::env::set_var("STRATA_KV_STREAM", "1");
            std::env::set_var("STRATA_KV_RESIDENT_MIB", "32");
            std::env::set_var("STRATA_KV_RING_PAGES", &ring.to_string());
            if mtp_flag { std::env::set_var("STRATA_KV_STREAM_MTP", "1"); } else { std::env::remove_var("STRATA_KV_STREAM_MTP"); }
        } else {
            std::env::remove_var("STRATA_KV_STREAM");
            std::env::remove_var("STRATA_KV_RESIDENT_MIB");
            std::env::remove_var("STRATA_KV_RING_PAGES");
            std::env::remove_var("STRATA_KV_STREAM_MTP");
        }
    }
    let g = Gguf::open(p)?;
    let m = Model::load(&g)?;
    let gpu: Box<dyn Backend> = common::paged_backend_new()?;
    let mut gm = GpuModel::load(&m, gpu, CTX, CHUNK, 64 << 20, 2)?;
    assert_eq!(gm.paged_kv(), kv_stream, "the paged pool should be {} with --kv-stream (gate or sizing)", kv_stream);
    assert_eq!(gm.mtp_paged(), kv_stream && mtp_flag, "the MTP head should ride the pool only under --kv-stream-mtp");
    gm.adapt_every = 0; // fixed draft depth: no adaptive probing between the runs
    let (toks1, drafts) = spec_decode(&mut gm, ids)?;
    let (toks2, _) = spec_decode(&mut gm, ids2)?;
    unsafe {
        std::env::remove_var("STRATA_KV_K");
        std::env::remove_var("STRATA_KV_V");
        std::env::remove_var("STRATA_KV");
        std::env::remove_var("STRATA_KV_Q8");
        std::env::remove_var("STRATA_KV_STREAM");
        std::env::remove_var("STRATA_KV_RESIDENT_MIB");
        std::env::remove_var("STRATA_KV_RING_PAGES");
        std::env::remove_var("STRATA_KV_STREAM_MTP");
    }
    Ok((toks1, toks2, drafts, gm.mtp_paged()))
}

/// The MTP draft head's KV under the pool, opt-in (--kv-stream-mtp): drafted decode gives the same greedy tokens as
/// the contiguous head — verification makes speculation lossless, so every run equals plain greedy — the draft
/// counters land, and after a `reset` the second prompt sharing the first's prefix prefills and drafts again. The
/// default (`--kv-stream` without the flag) keeps the head contiguous beside the pool, which is what long-context
/// runs use: its tokens match too.
#[test]
fn gpu_model_paged_mtp_matches_contiguous() {
    let _gpu = common::gpu_lock();
    if skip_without_paged_backend() { return; }
    let dir = std::env::temp_dir().join(format!("strata_paged_mtp_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p = build_model(&dir, false, true);
    let ids: Vec<u32> = (0..N_IDS).map(|i| (i % (VOCAB - 1) + 1) as u32).collect();
    // The second prompt shares the first's first half (two pages of prefix), then diverges.
    let ids2: Vec<u32> = ids[..N_IDS / 2].iter().copied()
        .chain((0..N_IDS / 2).map(|i| ((i + 1 + N_IDS / 2) % (VOCAB - 1) + 1) as u32)).collect();
    assert!(ids.len() + NSTEP + 2 <= CTX && ids2.len() + NSTEP + 2 <= CTX);

    let (toks_c, toks2_c, drafts_c, paged_c) = run_mtp(&p, false, false, 8, &ids, &ids2).unwrap();
    let (toks_p, toks2_p, drafts_p, paged_p) = run_mtp(&p, true, true, 8, &ids, &ids2).unwrap();
    let (toks_d, toks2_d, _, paged_d) = run_mtp(&p, true, false, 8, &ids, &ids2).unwrap();
    eprintln!("contiguous: drafts {}/{} (head pool {}); paged head: drafts {}/{} (head pool {}); pool + contiguous head: head pool {}",
        drafts_c.1, drafts_c.0, paged_c, drafts_p.1, drafts_p.0, paged_p, paged_d);
    assert!(!paged_c && !paged_d, "the contiguous run keeps the head's cache whole; the default pool run keeps it too");
    assert!(paged_p, "--kv-stream-mtp puts the head in the pool");
    assert!(drafts_p.0 > 0, "speculation should have drafted");
    assert_eq!(drafts_c, drafts_p, "draft acceptance counts differ between contiguous and paged MTP head");
    assert_eq!(toks2_c, toks2_p, "second prompt differs with the paged MTP head");
    assert_eq!(toks2_c, toks2_d, "second prompt differs with the default pool + contiguous head");
    assert_eq!(toks_c, toks_p, "greedy tokens differ between the contiguous and the paged MTP head");
    assert_eq!(toks_c, toks_d, "greedy tokens differ between the contiguous and the default (pool + contiguous head) runs");
    assert_eq!(toks2_c, toks2_p, "greedy tokens differ on the shared-prefix prompt after the reset");
    assert_eq!(toks2_c, toks2_d, "greedy tokens differ on the shared-prefix prompt, default run");
    std::fs::remove_dir_all(&dir).ok();
}

/// `STRATA_KV_STREAM=0` is an explicit opt-out, not merely "present": even beside a resident budget the main GPU
/// model keeps its contiguous caches (the shared `kv_stream::enabled` check).
#[test]
fn stream_zero_disables_paging() {
    let gpu = common::gpu_lock();
    let dev: Box<dyn Backend> = match common::paged_backend_new() {
        Ok(d) => d,
        Err(e) => { eprintln!("SKIP: no paged backend device: {e:#}"); return; }
    };
    let _stream = common::EnvVar::set(&gpu, "STRATA_KV_STREAM", "0");
    let _mib = common::EnvVar::set(&gpu, "STRATA_KV_RESIDENT_MIB", "5");
    let dir = std::env::temp_dir().join(format!("strata_stream_zero_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p = build_model(&dir, false, false);
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let gm = GpuModel::load(&m, dev, CTX, CHUNK, 64 << 20, 0).unwrap();
    assert!(!gm.paged_kv(), "STRATA_KV_STREAM=0 must keep the contiguous caches");
    std::fs::remove_dir_all(&dir).ok();
}


/// Eviction/reload parity with dense weight streaming enabled (`--resident-layers`, `--weight-stream sync`): the
/// paged pool evicts early pages (one resident slot, ring stream-ins) while streamed dense layers are uploaded per
/// layer through the same backend copy path; the tokens and last prompt logits must match the contiguous run.
#[test]
fn gpu_model_paged_kv_matches_contiguous_with_dense_weight_streaming() {
    let _gpu = common::gpu_lock();
    if skip_without_paged_backend() { return; }
    let dir = std::env::temp_dir().join(format!("strata_paged_stream_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p = build_model(&dir, false, false);
    let (toks_c, pre_c) = run_with_stream(&p, false, 8, Some(8)).unwrap();
    let (toks_p, pre_p) = run_with_stream(&p, true, 8, Some(8)).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    let diff = pre_c.iter().zip(&pre_p).fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
    eprintln!("weight-streaming paged-vs-contiguous max |dlogit| {diff:.6}; tokens {toks_c:?} vs {toks_p:?}");
    assert!(diff < 1e-4, "paged logits differ with dense weight streaming: {diff}");
    assert_eq!(toks_c, toks_p, "greedy tokens differ with dense weight streaming");
}

/// End-to-end QSA parity under two distinct resident regimes:
/// 1. Fully resident across all prefill chunks and decode steps (`STRATA_KV_RESIDENT_MIB=32`), verifying that
///    every prefill chunk takes the resident bypass (`prev_attended_len == 0`) and produces bitwise-identical
///    prefill and decode logits to the same paged configuration with `STRATA_KV_DEBUG=1` (bypass disabled).
/// 2. Split prefill/decode budgets (`STRATA_KV_RESIDENT_MIB=10`, `STRATA_KV_RESIDENT_MIB_DECODE=20`: 2 prefill
///    slots, 4 decode slots), verifying chunk-by-chunk transition from resident bypass (chunks 0..1) into
///    eviction + bounded mask scanning (chunks 2..3) and cold-page decode promotion on step 0, with bitwise
///    logit equality against both the `STRATA_KV_DEBUG=1` non-bypass run and contiguous baseline when
///    contiguous runs are bitwise deterministic.
#[test]
fn gpu_model_paged_qsa_resident_bypass_and_decode_promotion_matches_contiguous() {
    let gpu = common::gpu_lock();
    if skip_without_paged_backend() { return; }
    let dir = std::env::temp_dir().join(format!("strata_paged_qsa_bypass_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p = build_model(&dir, true, false);
    let ids: Vec<u32> = (0..N_IDS).map(|i| (i % (VOCAB - 1) + 1) as u32).collect();

    let to_bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };

    let run_contig = || -> (Vec<u32>, Vec<Vec<f32>>) {
        let _k = common::EnvVar::set(&gpu, "STRATA_KV_K", "q8");
        let _v = common::EnvVar::set(&gpu, "STRATA_KV_V", "q8");
        let _kv = common::EnvVar::set(&gpu, "STRATA_KV", "q8");
        let _q8 = common::EnvVar::set(&gpu, "STRATA_KV_Q8", "1");
        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();
        let dev: Box<dyn Backend> = common::paged_backend_new().unwrap();
        let mut gm = GpuModel::load(&m, dev, CTX, CHUNK, 64 << 20, 0).unwrap();
        assert!(!gm.paged_kv());
        let pre = gm.prefill(&ids).unwrap();
        let mut toks = vec![ops::argmax(&pre) as u32];
        let mut all_logits = vec![pre];
        for _ in 0..NSTEP {
            let lg = gm.step(toks[toks.len() - 1]).unwrap();
            toks.push(ops::argmax(&lg) as u32);
            all_logits.push(lg);
        }
        (toks, all_logits)
    };

    type StateTrace = (Vec<(usize, usize, usize, usize, usize, usize)>, Vec<(usize, usize, usize, usize, usize, usize)>);
    let run_budget = |res_mib: &str, dec_mib: Option<&str>, kv_debug: bool| -> (Vec<u32>, Vec<Vec<f32>>, StateTrace) {
        let _k = common::EnvVar::set(&gpu, "STRATA_KV_K", "q8");
        let _v = common::EnvVar::set(&gpu, "STRATA_KV_V", "q8");
        let _kv = common::EnvVar::set(&gpu, "STRATA_KV", "q8");
        let _q8 = common::EnvVar::set(&gpu, "STRATA_KV_Q8", "1");
        let _st = common::EnvVar::set(&gpu, "STRATA_KV_STREAM", "1");
        let _rm = common::EnvVar::set(&gpu, "STRATA_KV_RESIDENT_MIB", res_mib);
        let _dm = dec_mib.map(|v| common::EnvVar::set(&gpu, "STRATA_KV_RESIDENT_MIB_DECODE", v));
        let _rg = common::EnvVar::set(&gpu, "STRATA_KV_RING_PAGES", "16");
        let _dbg = kv_debug.then(|| common::EnvVar::set(&gpu, "STRATA_KV_DEBUG", "1"));
        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();
        let dev: Box<dyn Backend> = common::paged_backend_new().unwrap();
        let mut gm = GpuModel::load(&m, dev, CTX, CHUNK, 64 << 20, 0).unwrap();
        assert!(gm.paged_kv(), "paged KV must be active for budget {res_mib}/{dec_mib:?}");
        let mut chunk_states = Vec::new();
        let pre = gm.prefill_with(&ids, &mut |model| {
            chunk_states.push(model.paged_kv_dbg().unwrap());
            Ok(())
        }).unwrap();
        chunk_states.push(gm.paged_kv_dbg().unwrap());
        let mut toks = vec![ops::argmax(&pre) as u32];
        let mut all_logits = vec![pre];
        let mut step_states = Vec::new();
        for _ in 0..NSTEP {
            let lg = gm.step(toks[toks.len() - 1]).unwrap();
            step_states.push(gm.paged_kv_dbg().unwrap());
            toks.push(ops::argmax(&lg) as u32);
            all_logits.push(lg);
        }
        (toks, all_logits, (chunk_states, step_states))
    };

    let (toks_c, logits_c) = run_contig();
    let (_, logits_c2) = run_contig();
    let contig_bitwise = logits_c.iter().zip(&logits_c2).all(|(a, b)| to_bits(a) == to_bits(b));

    let (toks_res, logits_res, (res_chunks, _)) = run_budget("32", None, false);
    let (toks_res_dbg, logits_res_dbg, (res_dbg_chunks, _)) = run_budget("32", None, true);
    let (toks_pro, logits_pro, (pro_chunks, pro_steps)) = run_budget("10", Some("20"), false);
    let (toks_pro_dbg, logits_pro_dbg, _) = run_budget("10", Some("20"), true);
    std::fs::remove_dir_all(&dir).ok();

    // 1. Explicit evidence that resident bypass executed on all 4 chunks for 32 MiB and was disabled by STRATA_KV_DEBUG.
    assert_eq!(res_chunks.len(), 4, "expected 4 prefill chunks for N_IDS={N_IDS} CHUNK={CHUNK}");
    for (ci, &(cap_pf, _cap_dec, resident, last_jobs, _prom, prev_len)) in res_chunks.iter().enumerate() {
        assert!(cap_pf >= 4, "resident test needs >= 4 prefill slots, got {cap_pf}");
        assert_eq!(resident, ci + 1, "chunk {ci}: all pages written so far must stay resident");
        assert_eq!(last_jobs, 0, "chunk {ci}: resident bypass must queue 0 ring copies");
        assert_eq!(prev_len, 0, "chunk {ci}: resident bypass must skip layer_table() / prev_attended append");
    }
    assert!(res_dbg_chunks.last().unwrap().5 > 0, "STRATA_KV_DEBUG=1 must disable bypass and populate prev_attended");

    // 2. Explicit evidence of bypass (chunks 0..1) -> eviction + bounded dedup (chunks 2..3) -> decode promotion (step 0).
    assert_eq!(pro_chunks.len(), 4);
    for ci in 0..2 {
        let (cap_pf, cap_dec, resident, last_jobs, _prom, prev_len) = pro_chunks[ci];
        assert_eq!((cap_pf, cap_dec), (2, 4), "split-budget test expects 2 prefill / 4 decode slots");
        assert_eq!(resident, ci + 1, "split chunk {ci}: must remain resident");
        assert_eq!(last_jobs, 0, "split chunk {ci}: bypass must queue 0 ring copies");
        assert_eq!(prev_len, 0, "split chunk {ci}: must take resident bypass before first eviction");
    }
    for ci in 2..4 {
        let (_cap_pf, _cap_dec, resident, _last_jobs, _prom, prev_len) = pro_chunks[ci];
        assert_eq!(resident, 2, "split chunk {ci}: eviction must hold residency at cap_prefill=2");
        assert!(prev_len > 0 && prev_len <= ci + 1,
            "split chunk {ci}: non-resident path must record deduplicated pages in 1..={}, got {prev_len}", ci + 1);
    }
    let (_cap_pf, _cap_dec, dec0_res, _dec0_jobs, dec0_promotes, _dec0_prev) = pro_steps[0];
    assert!(dec0_promotes >= 1 && dec0_res >= 3,
        "decode step 0 must promote evicted page(s) into decode slots (promotes={dec0_promotes}, resident={dec0_res})");

    // 3. Bitwise logit equality between bypass and debug-non-bypass across prefill + all decode steps.
    assert_eq!(toks_res, toks_res_dbg);
    assert_eq!(toks_pro, toks_pro_dbg);
    for step in 0..logits_res.len() {
        assert_eq!(to_bits(&logits_res[step]), to_bits(&logits_res_dbg[step]),
            "step {step}: resident bypass logits differ bitwise from STRATA_KV_DEBUG non-bypass");
        assert_eq!(to_bits(&logits_pro[step]), to_bits(&logits_pro_dbg[step]),
            "step {step}: split-budget logits differ bitwise from STRATA_KV_DEBUG non-bypass");
    }

    // 4. Parity against contiguous baseline (exact bitwise when contiguous is bitwise deterministic, else < 1e-4).
    let diff_res = logits_c[0].iter().zip(&logits_res[0]).fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
    let diff_pro = logits_c[0].iter().zip(&logits_pro[0]).fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
    eprintln!("QSA resident-bypass max |dlogit| {diff_res:.6}; split-budget max |dlogit| {diff_pro:.6}; contig_bitwise={contig_bitwise}; step0 promotes={dec0_promotes} resident={dec0_res}");
    assert!(diff_res < 1e-4, "QSA resident-bypass logits differ by {diff_res}");
    assert_eq!(toks_c, toks_res, "QSA resident-bypass greedy tokens differ");
    assert!(diff_pro < 1e-4, "QSA split-budget logits differ by {diff_pro}");
    assert_eq!(toks_c, toks_pro, "QSA split-budget greedy tokens differ");
    if contig_bitwise {
        for step in 0..logits_c.len() {
            assert_eq!(to_bits(&logits_c[step]), to_bits(&logits_res[step]),
                "step {step}: resident bypass logits differ bitwise from deterministic contiguous");
            assert_eq!(to_bits(&logits_c[step]), to_bits(&logits_pro[step]),
                "step {step}: split-budget logits differ bitwise from deterministic contiguous");
        }
    }
}
