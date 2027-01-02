//! Deterministic synthetic Muse Glimmer tiny-model fixture and regression tests.
//!
//! Run with: `cargo test --locked --lib muse_glimmer:: -- --nocapture --test-threads=1`
//! Set `MUSE_TINY_OUT=/path/to/muse-tiny.gguf` to retain the generated GGUF file.
//! On GPU hardware supporting Muse (`Backend::has_rope_pairs()`), set `STRATA_TEST_BACKENDS=hip`
//! (or leave unset to probe all available backends). Backends lacking `has_rope_pairs()` are
//! explicitly skipped and never counted as GPU attention coverage via host fallback.

use super::forward::{MuseConfig, MuseModel};
use crate::gguf::{Gguf, push_gguf_kv, push_gguf_str, write_gguf_file};
use crate::ops::{argmax, top_k};
use std::borrow::Cow;
use std::ffi::OsString;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

const N_LAYER: usize = 4;
const N_EMBD: usize = 64;
const N_FF: usize = 128;
const N_HEAD: usize = 16;
const N_HEAD_KV: usize = 1;
const HEAD_DIM: usize = 128;
const N_VOCAB: usize = 64;
const N_CTX: usize = 4096;
const WINDOW: usize = 8;
const EPS: f32 = 1e-5;
const ROPE_BASE: f32 = 10_000.0;
const SOFTCAP: f32 = 5.0;
const LOGIT_SCALE: f32 = 1.25;
const Q_WIDTH: usize = N_HEAD * HEAD_DIM;
const KV_WIDTH: usize = N_HEAD_KV * HEAD_DIM;
/// Matches `trim_cache` slack in `src/muse_glimmer/forward.rs`.
const CPU_TRIM_SLACK: usize = 256;
/// Fixed CPU tolerance for F32 sequential vs batched/prefill/verify full-logit checks.
const CPU_LOGIT_TOL: f32 = 1e-5;
/// Fixed CPU tolerance for captured layer-feature rows.
const CPU_FEAT_TOL: f32 = 1e-5;
/// Fixed GPU tolerance vs CPU reference (accounts for F16 KV cache and GPU reduction order).
const GPU_LOGIT_TOL: f32 = 2e-2;
/// Fixed GPU tolerance for captured layer-feature rows vs CPU reference.
const GPU_FEAT_TOL: f32 = 2e-2;

/// Deterministic LCG (same multiplier/increment family as `mellum::gguf` and `testutil::make_qwen3moe`).
struct Lcg(u32);

impl Lcg {
    fn new(seed: u32) -> Self {
        Self(seed)
    }

    /// Bounded nonzero value in `[-1.0, 1.0]` excluding a tiny deadband around 0.
    fn unit_nonzero(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let u = (self.0 >> 8) as f32 / 8_388_608.0 - 1.0; // [-1, 1)
        if u.abs() < 0.01 {
            if u < 0.0 { -0.01 } else { 0.01 }
        } else {
            u
        }
    }
}

/// Generate a self-contained F32 Muse Glimmer tiny GGUF at `path`.
///
/// Geometry: 4 layers `[L, L, L, G]`, 16:1 GQA (`n_head=16`, `n_head_kv=1`), `head_dim=128`,
/// `n_embd=64`, `n_ff=128`, `n_vocab=64`, `window=8`, `n_ctx=4096`, `logit_scale=1.25`, `softcap=5.0`.
fn make_muse_tiny(path: &Path) {
    let (mut kv, mut nkv) = (Vec::new(), 0u64);
    let mut put = |key: &str, ty: u32, payload: &[u8]| push_gguf_kv(&mut kv, &mut nkv, key, ty, payload);

    let mut arch = Vec::new();
    push_gguf_str(&mut arch, super::ARCH);
    put("general.architecture", 8, &arch);

    for (key, value) in [
        ("block_count", N_LAYER as u32),
        ("context_length", N_CTX as u32),
        ("embedding_length", N_EMBD as u32),
        ("feed_forward_length", N_FF as u32),
        ("attention.head_count", N_HEAD as u32),
        ("attention.head_count_kv", N_HEAD_KV as u32),
        ("attention.key_length", HEAD_DIM as u32),
        ("attention.value_length", HEAD_DIM as u32),
        ("attention.sliding_window", WINDOW as u32),
    ] {
        put(&format!("{}.{key}", super::ARCH), 4, &value.to_le_bytes());
    }

    for (key, value) in [
        ("attention.layer_norm_rms_epsilon", EPS),
        ("rope.freq_base", ROPE_BASE),
        ("final_logit_softcapping", SOFTCAP),
        ("logit_scale", LOGIT_SCALE),
    ] {
        put(&format!("{}.{key}", super::ARCH), 6, &value.to_le_bytes());
    }

    // GGUF BOOL array: [L, L, L, G] matching Muse Glimmer's 3:1 local-to-global pattern.
    let mut pattern = 7u32.to_le_bytes().to_vec();
    pattern.extend((N_LAYER as u64).to_le_bytes());
    pattern.extend([1u8, 1, 1, 0]);
    put(&format!("{}.attention.sliding_window_pattern", super::ARCH), 9, &pattern);

    let mut rng = Lcg::new(0x5EED_0401);
    let mut tensors = Vec::new();
    let mut add = |name: String, dims: &[u64], scale: f32, bias: f32| {
        let count: usize = dims.iter().product::<u64>() as usize;
        let mut data = Vec::with_capacity(count * 4);
        for _ in 0..count {
            let v = bias + scale * rng.unit_nonzero();
            data.extend_from_slice(&v.to_le_bytes());
        }
        tensors.push((name, dims.to_vec(), 0u32, Cow::Owned(data))); // F32
    };
    let fan = |cols: usize| 1.2 / (cols as f32).sqrt();

    add("token_embd.weight".into(), &[N_EMBD as u64, N_VOCAB as u64], 0.8, 0.0);
    add("output_norm.weight".into(), &[N_EMBD as u64], 0.15, 1.0);
    // Slightly larger head scale so softcap bends peak logits without saturating everything.
    add("output.weight".into(), &[N_EMBD as u64, N_VOCAB as u64], 2.5 * fan(N_EMBD), 0.0);

    for il in 0..N_LAYER {
        let mut blk = |suffix: &str, dims: &[u64], scale: f32, bias: f32| {
            add(format!("blk.{il}.{suffix}.weight"), dims, scale, bias);
        };
        for s in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
            blk(s, &[N_EMBD as u64], 0.15, 1.0);
        }
        for s in ["attn_q_norm", "attn_k_norm"] {
            blk(s, &[HEAD_DIM as u64], 0.15, 1.0);
        }
        blk("attn_q", &[N_EMBD as u64, Q_WIDTH as u64], fan(N_EMBD), 0.0);
        blk("attn_k", &[N_EMBD as u64, KV_WIDTH as u64], fan(N_EMBD), 0.0);
        blk("attn_v", &[N_EMBD as u64, KV_WIDTH as u64], fan(N_EMBD), 0.0);
        blk("attn_gate", &[N_EMBD as u64, Q_WIDTH as u64], fan(N_EMBD), 0.0);
        blk("attn_output", &[Q_WIDTH as u64, N_EMBD as u64], fan(Q_WIDTH), 0.0);
        blk("ffn_gate", &[N_EMBD as u64, N_FF as u64], fan(N_EMBD), 0.0);
        blk("ffn_up", &[N_EMBD as u64, N_FF as u64], fan(N_EMBD), 0.0);
        blk("ffn_down", &[N_FF as u64, N_EMBD as u64], fan(N_FF), 0.0);
    }

    write_gguf_file(path, &kv, nkv, &tensors).expect("write muse-tiny GGUF");
}

fn open_tiny_gguf(label: &str) -> Gguf {
    let path = std::env::temp_dir().join(format!("strata-muse-tiny-{}-{label}.gguf", std::process::id()));
    make_muse_tiny(&path);
    let g = Gguf::open(&path);
    let _ = std::fs::remove_file(&path);
    g.expect("open muse-tiny GGUF")
}

/// Process-wide lock for tests that mutate `STRATA_DS_*` / `STRATA_MUSE_*` or `deepseek::mat::dev`.
fn env_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

struct EnvGuard {
    saved: Vec<(&'static str, Option<OsString>)>,
}

impl EnvGuard {
    fn new(vars: &[(&'static str, Option<&str>)]) -> Self {
        let mut saved = Vec::with_capacity(vars.len());
        for &(k, v) in vars {
            saved.push((k, std::env::var_os(k)));
            // SAFETY: callers hold `env_lock()` and tests run with `--test-threads=1`.
            match v {
                Some(val) => unsafe { std::env::set_var(k, val) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
        Self { saved }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        crate::deepseek::mat::dev::free();
        for (k, old) in self.saved.drain(..) {
            // SAFETY: callers hold `env_lock()` and tests run with `--test-threads=1`.
            match old {
                Some(val) => unsafe { std::env::set_var(k, val) },
                None => unsafe { std::env::remove_var(k) },
            }
        }
    }
}

fn load_cpu_model(g: &Gguf) -> MuseModel<'_> {
    let _lock = env_lock();
    crate::deepseek::mat::dev::free();
    let _env = EnvGuard::new(&[("STRATA_DS_GPU", Some("0"))]);
    let m = MuseModel::new(g).expect("load CPU MuseModel");
    assert!(!m.has_dev(), "CPU fixture must not attach MuseDev");
    m
}

fn token_seq(len: usize, seed: u32) -> Vec<u32> {
    (0..len).map(|i| ((i as u32).wrapping_mul(17).wrapping_add(seed)) % (N_VOCAB as u32)).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch: {} vs {}", a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

fn assert_logits_close(label: &str, want: &[f32], got: &[f32], tol: f32, require_top1: bool) {
    assert_eq!(want.len(), N_VOCAB, "{label}: expected vocab {N_VOCAB}");
    assert_eq!(got.len(), N_VOCAB, "{label}: expected vocab {N_VOCAB}");
    assert!(want.iter().all(|v| v.is_finite()), "{label}: non-finite reference logit");
    assert!(got.iter().all(|v| v.is_finite()), "{label}: non-finite candidate logit");
    let max_abs = max_abs_diff(want, got);
    let mse = want.iter().zip(got).map(|(x, y)| {
        let d = (*x as f64) - (*y as f64);
        d * d
    }).sum::<f64>() / (want.len() as f64);
    let rmse = mse.sqrt();
    if require_top1 {
        assert_eq!(
            argmax(want), argmax(got),
            "{label}: argmax mismatch want={} got={} (max_abs={max_abs:.6e}, top5={:?}/{:?})",
            argmax(want), argmax(got), top_k(want, 5), top_k(got, 5)
        );
    }
    assert!(
        max_abs <= tol,
        "{label}: max_abs={max_abs:.6e} > tol={tol:.6e} (rmse={rmse:.6e}, top5={:?}/{:?})",
        top_k(want, 5), top_k(got, 5)
    );
}

fn assert_feats_close(label: &str, want: &[Vec<f32>], got: &[Vec<f32>], tol: f32) {
    assert_eq!(want.len(), got.len(), "{label}: feature row count mismatch");
    for (t, (wr, gr)) in want.iter().zip(got).enumerate() {
        assert_eq!(wr.len(), gr.len(), "{label}: row {t} feature width mismatch");
        assert!(wr.iter().all(|v| v.is_finite()), "{label}: row {t} non-finite reference feature");
        assert!(gr.iter().all(|v| v.is_finite()), "{label}: row {t} non-finite candidate feature");
        let diff = max_abs_diff(wr, gr);
        assert!(diff <= tol, "{label}: row {t} max_abs={diff:.6e} > tol={tol:.6e}");
    }
}

fn selected_backends() -> Option<Vec<String>> {
    let v = std::env::var("STRATA_TEST_BACKENDS").ok()?;
    let names: Vec<String> = v
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .collect();
    (!names.is_empty()).then_some(names)
}

fn is_unavailable_backend_error(name: &str, err: &anyhow::Error) -> bool {
    match name {
        "cuda" => err.to_string() == "CUDA init",
        "vulkan" => err.to_string() == "Vulkan init",
        "hip" => err.chain().any(|c| c.to_string() == "HIP init"),
        "metal" => {
            let msg = format!("{err:#}").to_ascii_lowercase();
            msg.contains("no metal") || msg.contains("metal init")
        }
        _ => false,
    }
}

#[test]
fn tiny_fixture_loads_and_is_reproducible() {
    let path = std::env::temp_dir().join(format!("strata-muse-tiny-{}-repro.gguf", std::process::id()));
    make_muse_tiny(&path);
    let first = std::fs::read(&path).unwrap();
    make_muse_tiny(&path);
    let second = std::fs::read(&path).unwrap();
    assert!(first == second, "Muse-Tiny GGUF generation must be byte-for-byte deterministic");
    if let Some(out) = std::env::var_os("MUSE_TINY_OUT") {
        std::fs::copy(&path, out).expect("copy MUSE_TINY_OUT");
    }

    let g = Gguf::open(&path).unwrap();
    let _ = std::fs::remove_file(&path);

    let cfg = MuseConfig::from_gguf(&g).unwrap();
    assert_eq!(cfg.n_layer, N_LAYER);
    assert_eq!(cfg.swa, [true, true, true, false]);
    assert_eq!(cfg.rope, [true, true, true, false]);
    assert_eq!((cfg.n_head, cfg.n_head_kv, cfg.head_dim), (N_HEAD, N_HEAD_KV, HEAD_DIM));
    assert_eq!(cfg.n_head / cfg.n_head_kv, 16, "preserve Muse's 16:1 GQA ratio");
    assert_eq!((cfg.n_embd, cfg.n_ff, cfg.n_vocab), (N_EMBD, N_FF, N_VOCAB));
    assert_eq!((cfg.window, cfg.n_ctx, cfg.n_ctx_train), (WINDOW, N_CTX, N_CTX));
    assert_eq!((cfg.eps, cfg.post_eps, cfg.rope_base), (EPS, 1e-8, ROPE_BASE));
    assert_eq!((cfg.logit_scale, cfg.softcap), (LOGIT_SCALE, SOFTCAP));

    // 3 global tensors + 14 tensors per block (6 norms + 8 projections).
    assert_eq!(g.tensors.len(), 3 + N_LAYER * 14);
    for t in g.tensors.values() {
        assert_eq!(t.ty, 0, "{}: expected F32", t.name);
        assert_eq!(t.offset % 32, 0, "{}: expected 32-byte alignment", t.name);
        let bytes = g.bytes(t);
        let expected_elems: u64 = t.dims.iter().product();
        assert_eq!(bytes.len() as u64, expected_elems * 4, "{}: byte length mismatch", t.name);
        let mut nonzero = 0usize;
        let mut max_val = 0.0f32;
        for chunk in bytes.chunks_exact(4) {
            let v = f32::from_le_bytes(chunk.try_into().unwrap());
            assert!(v.is_finite(), "{}: non-finite weight", t.name);
            if v != 0.0 { nonzero += 1; }
            max_val = max_val.max(v.abs());
        }
        assert_eq!(nonzero, expected_elems as usize, "{}: expected nonzero seeded weights", t.name);
        assert!(max_val <= 2.0, "{}: weight magnitude {max_val} exceeded bound", t.name);
    }

    // Distinct embeddings across tokens and distinct projection layers.
    let emb = g.bytes(&g.tensors["token_embd.weight"]);
    let row0 = &emb[..N_EMBD * 4];
    let row1 = &emb[N_EMBD * 4..2 * N_EMBD * 4];
    assert_ne!(row0, row1, "token embeddings must differ across token IDs");
    assert_ne!(
        g.bytes(&g.tensors["blk.0.attn_q.weight"]),
        g.bytes(&g.tensors["blk.3.attn_q.weight"]),
        "layer weights must differ across blocks"
    );

    let m = load_cpu_model(&g);
    assert_eq!(m.toks.len(), 0);
    eprintln!("muse-tiny GGUF size={} bytes, tensors={}", first.len(), g.tensors.len());
}

#[test]
fn sequential_decode_matches_batched_prefill_full_logits() {
    let g = open_tiny_gguf("seq-vs-prefill");
    let ids = token_seq(40, 3);

    // Run sequential decode and collect per-position full logits.
    let mut seq = load_cpu_model(&g);
    let mut seq_logits = Vec::with_capacity(ids.len());
    for &id in &ids {
        seq_logits.push(seq.step(id));
    }
    let last_seq = seq_logits.last().unwrap();
    let (lo, hi) = last_seq.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
    assert!(hi - lo > 0.05, "logits are degenerate: min={lo}, max={hi}");
    assert!(last_seq.iter().all(|v| v.abs() < SOFTCAP), "softcap must bound logits strictly inside (-{SOFTCAP}, {SOFTCAP})");

    // Batched prefill with default chunk (256) matches sequential decode.
    let mut batch = load_cpu_model(&g);
    let batch_last = batch.prefill(&ids);
    assert_eq!(batch.toks, ids);
    assert_logits_close("prefill-vs-seq", last_seq, &batch_last, CPU_LOGIT_TOL, true);

    // Continuation step after prefill matches sequential continuation.
    let cont_seq = seq.step(19);
    let cont_batch = batch.step(19);
    assert_logits_close("post-prefill-step", &cont_seq, &cont_batch, CPU_LOGIT_TOL, true);

    // Multi-chunk prefill (STRATA_MUSE_CHUNK=12) with flush callback and layer capture.
    let mut chunked = load_cpu_model(&g);
    let mut chunk_flushes = 0usize;
    let mut captured_rows = 0usize;
    chunked.set_capture_layers(vec![0, 2, 3]);
    let chunked_last = {
        let _lock = env_lock();
        let _env = EnvGuard::new(&[("STRATA_DS_GPU", Some("0")), ("STRATA_MUSE_CHUNK", Some("12"))]);
        let seq_in: Vec<(u32, Option<&[f32]>)> = ids.iter().map(|&t| (t, None)).collect();
        chunked.prefill_seq_with(&seq_in, |m| {
            chunk_flushes += 1;
            captured_rows += m.take_pending_feats().len();
        })
    };
    assert!(chunk_flushes >= 4, "expected multi-chunk flushes for 40 tokens with chunk=12, got {chunk_flushes}");
    assert_eq!(captured_rows, ids.len(), "flush callback must receive one feature row per token");
    assert_logits_close("chunked-prefill-vs-seq", last_seq, &chunked_last, CPU_LOGIT_TOL, true);

    // step_embed with the token's own raw embedding matches step(tok).
    let mut raw = vec![0.0f32; N_EMBD];
    seq.embed_tok(27, &mut raw);
    let by_id = seq.step(27);
    let by_emb = batch.step_embed(27, &raw);
    assert_logits_close("step-embed-vs-step", &by_id, &by_emb, CPU_LOGIT_TOL, true);

    // Batched prefill with explicit capture matches sequential captured features row-for-row.
    let mut seq_cap = load_cpu_model(&g);
    seq_cap.set_capture_layers(vec![0, 2, 3]);
    for &id in &ids[..16] {
        seq_cap.step_opt(id, false);
    }
    let seq_feats = seq_cap.take_pending_feats();
    assert_eq!(seq_feats.len(), 16);
    assert!(seq_feats.iter().all(|r| r.len() == 3 * N_EMBD && r.iter().all(|v| v.is_finite())));
    // Features from layer 0, 2, 3 inside a row must not be identical.
    let r0 = &seq_feats[0];
    assert_ne!(&r0[0..N_EMBD], &r0[N_EMBD..2 * N_EMBD]);
    assert_ne!(&r0[N_EMBD..2 * N_EMBD], &r0[2 * N_EMBD..3 * N_EMBD]);

    let mut batch_cap = load_cpu_model(&g);
    batch_cap.set_capture_layers(vec![0, 2, 3]);
    batch_cap.prefill(&ids[..16]);
    let batch_feats = batch_cap.take_pending_feats();
    assert_feats_close("prefill-vs-seq-feats", &seq_feats, &batch_feats, CPU_FEAT_TOL);
}

#[test]
fn swa_boundary_trim_and_global_kv_preservation() {
    let g = open_tiny_gguf("swa-boundary");

    // 1. Exact SWA window boundary check (window = 8):
    // After 7 tokens (positions 0..=6), the 8th token (pos 7) attends to 0..=7 (row 0 visible).
    // After 8 tokens (positions 0..=7), the 9th token (pos 8) attends to 1..=8 (row 0 evicted on SWA, kept on global).
    for prefix_len in [WINDOW - 1, WINDOW] {
        let ids = token_seq(prefix_len + 1, 5);
        let run = |perturb: Option<(usize, usize)>| {
            let mut m = load_cpu_model(&g);
            for &id in &ids[..prefix_len] {
                m.step_opt(id, false);
            }
            if let Some((il, row)) = perturb {
                m.debug_perturb_v(il, row, 25.0);
            }
            m.step(ids[prefix_len])
        };
        let baseline = run(None);
        let evicts_row0 = prefix_len >= WINDOW;
        for il in 0..3 {
            let p0 = run(Some((il, 0)));
            let p1 = run(Some((il, 1)));
            if evicts_row0 {
                assert_eq!(baseline, p0, "local layer {il} must ignore evicted row 0 at pos {prefix_len}");
            } else {
                assert_ne!(baseline, p0, "local layer {il} must read row 0 within window at pos {prefix_len}");
            }
            assert_ne!(baseline, p1, "local layer {il} must read row 1 inside window at pos {prefix_len}");
        }
        // Global layer 3 must ALWAYS retain and attend to row 0.
        assert_ne!(baseline, run(Some((3, 0))), "global layer 3 must retain row 0 at pos {prefix_len}");
    }

    // 2. SWA trim / wraparound past `window + 256` (264 -> 265 tokens) while preserving global history.
    let total = WINDOW + CPU_TRIM_SLACK + 11; // 275 tokens
    let ids = token_seq(total, 11);
    let mut seq = load_cpu_model(&g);
    let mut pre_trim_at_264 = Vec::new();
    let mut post_trim_at_265 = Vec::new();
    for (pos, &id) in ids.iter().enumerate() {
        let logits = seq.step(id);
        let len = pos + 1;
        if len == WINDOW + CPU_TRIM_SLACK {
            // Exactly at slack limit: no trim yet.
            let (base, k_lens, v_lens) = seq.debug_cpu_kv_state();
            assert_eq!(base, [0, 0, 0, 0]);
            for il in 0..N_LAYER {
                assert_eq!(k_lens[il], len * KV_WIDTH);
                assert_eq!(v_lens[il], len * KV_WIDTH);
            }
            pre_trim_at_264 = logits;
        } else if len == WINDOW + CPU_TRIM_SLACK + 1 {
            // One past slack: local layers trimmed to `window`, global retains every row.
            let (base, k_lens, v_lens) = seq.debug_cpu_kv_state();
            for il in 0..3 {
                assert_eq!(base[il], len - WINDOW, "local layer {il} cache_base after trim");
                assert_eq!(k_lens[il], WINDOW * KV_WIDTH, "local layer {il} K len after trim");
                assert_eq!(v_lens[il], WINDOW * KV_WIDTH, "local layer {il} V len after trim");
            }
            assert_eq!(base[3], 0, "global layer must never trim");
            assert_eq!(k_lens[3], len * KV_WIDTH, "global layer K must retain full history");
            assert_eq!(v_lens[3], len * KV_WIDTH, "global layer V must retain full history");
            post_trim_at_265 = logits;
        }
    }
    {
        let (base, k_lens, v_lens) = seq.debug_cpu_kv_state();
        assert!(base[0..3].iter().all(|&b| b == WINDOW + CPU_TRIM_SLACK + 1 - WINDOW));
        assert_eq!(base[3], 0);
        assert_eq!(k_lens[3], total * KV_WIDTH);
        assert_eq!(v_lens[3], total * KV_WIDTH);
    }

    // Perturbing global row 0 after local trim MUST still change the output.
    let mut seq_clean = load_cpu_model(&g);
    let mut seq_dirty = load_cpu_model(&g);
    for &id in &ids {
        seq_clean.step_opt(id, false);
        seq_dirty.step_opt(id, false);
    }
    seq_dirty.debug_perturb_v(3, 0, 25.0);
    let out_clean = seq_clean.step(13);
    let out_dirty = seq_dirty.step(13);
    assert_ne!(out_clean, out_dirty, "global layer row 0 must still influence output after SWA trim");

    // Batched prefill across the trim boundary agrees with sequential decode at 264, 265 and 275 tokens.
    let mut batch_264 = load_cpu_model(&g);
    let b264 = batch_264.prefill(&ids[..WINDOW + CPU_TRIM_SLACK]);
    assert_logits_close("prefill-at-264", &pre_trim_at_264, &b264, CPU_LOGIT_TOL, true);
    let b265 = batch_264.step(ids[WINDOW + CPU_TRIM_SLACK]);
    assert_logits_close("step-across-trim-265", &post_trim_at_265, &b265, CPU_LOGIT_TOL, true);
    assert_eq!(batch_264.debug_cpu_kv_state().0, [257, 257, 257, 0]);

    let mut batch_full = load_cpu_model(&g);
    let b_full = batch_full.prefill(&ids);
    let s_full = {
        let mut s = load_cpu_model(&g);
        let mut last = Vec::new();
        for &id in &ids { last = s.step(id); }
        last
    };
    assert_logits_close("prefill-after-trim-275", &s_full, &b_full, CPU_LOGIT_TOL, true);
    let (base, k_lens, _) = batch_full.debug_cpu_kv_state();
    // Default chunk=256 splits 275 tokens into head chunks 256 + 18 (trims at 274 -> 274 - 8 = 266), then last 1.
    let expected_batch_base = (total - 1) - WINDOW;
    assert_eq!(base, [expected_batch_base, expected_batch_base, expected_batch_base, 0]);
    assert_eq!(k_lens[3], total * KV_WIDTH);
}

#[test]
fn cache_growth_and_prefix_reuse() {
    let g = open_tiny_gguf("cache-growth-prefix");
    let prefix = token_seq(24, 7);
    let branch_a = token_seq(12, 13);
    let branch_b = token_seq(12, 29);

    // Track cache growth invariants over a sequence crossing both `window` and `window + 256`.
    let total = WINDOW + CPU_TRIM_SLACK + 16;
    let long_ids = token_seq(total, 23);
    let mut growing = load_cpu_model(&g);
    let mut prev_global_rows = 0usize;
    for (i, &id) in long_ids.iter().enumerate() {
        growing.step_opt(id, false);
        let len = i + 1;
        assert_eq!(growing.toks.len(), len);
        let (base, k_lens, _) = growing.debug_cpu_kv_state();
        let global_rows = k_lens[3] / KV_WIDTH;
        assert_eq!(global_rows, len);
        assert!(global_rows > prev_global_rows);
        prev_global_rows = global_rows;
        assert_eq!(base[3], 0);
        for il in 0..3 {
            let local_rows = k_lens[il] / KV_WIDTH;
            assert_eq!(local_rows, len - base[il]);
            assert!(local_rows <= WINDOW + CPU_TRIM_SLACK, "local cache exceeded bound at step {len}");
        }
    }

    // Prefix reuse: prefill shared prefix once, reset, replay, and compare branched continuations.
    let mut m = load_cpu_model(&g);
    let p_first = m.prefill(&prefix);
    let mut pa = p_first.clone();
    for &id in &branch_a {
        pa = m.step(id);
    }

    m.reset();
    assert_eq!(m.toks.len(), 0);
    let (base, k_lens, v_lens) = m.debug_cpu_kv_state();
    assert_eq!(base, [0, 0, 0, 0]);
    for il in 0..N_LAYER {
        assert_eq!(k_lens[il], 0);
        assert_eq!(v_lens[il], 0);
    }
    let p_second = m.prefill(&prefix);
    assert_eq!(p_first, p_second, "prefill after reset must be bit-identical");
    let mut pb = p_second;
    for &id in &branch_b {
        pb = m.step(id);
    }

    // Compare against fresh sequential decode of `prefix || branch_a` and `prefix || branch_b`.
    let seq_run = |tail: &[u32]| {
        let mut s = load_cpu_model(&g);
        let mut last = Vec::new();
        for &id in prefix.iter().chain(tail) {
            last = s.step(id);
        }
        last
    };
    assert_logits_close("prefix-reuse-branch-a", &seq_run(&branch_a), &pa, CPU_LOGIT_TOL, true);
    assert_logits_close("prefix-reuse-branch-b", &seq_run(&branch_b), &pb, CPU_LOGIT_TOL, true);
    assert_ne!(pa, pb, "distinct continuations must produce distinct logits");
}

#[test]
fn speculative_verify_accept_reject_rollback_and_feats() {
    let g = open_tiny_gguf("spec-verify");
    let prefix = token_seq(12, 9);
    let anchor = 5u32;
    let capture = vec![0, 2, 3];

    // Build ground-truth greedy continuation starting from `prefix + [anchor]`.
    let mut oracle = load_cpu_model(&g);
    oracle.set_capture_layers(capture.clone());
    oracle.prefill(&prefix);
    let mut truth_tokens = Vec::new();
    let mut truth_logits = Vec::new();
    let mut l = oracle.step(anchor);
    truth_logits.push(l.clone());
    for _ in 0..5 {
        let next = crate::grammar::greedy(&mut None, &mut l);
        truth_tokens.push(next);
        l = oracle.step(next);
        truth_logits.push(l.clone());
    }
    let oracle_feats = oracle.take_pending_feats();
    assert_eq!(oracle_feats.len(), prefix.len() + 1 + 5);

    let wrong = |t: u32| (t + 1) % (N_VOCAB as u32);
    let base_pf = prefix.len();

    // Case 1: empty draft delegates cleanly to single step.
    {
        let mut m = load_cpu_model(&g);
        m.set_capture_layers(capture.clone());
        m.prefill(&prefix);
        let (acc, next_l) = m.verify_greedy(anchor, &[], &[]);
        assert!(acc.is_empty());
        assert_eq!(m.toks.len(), base_pf + 1);
        assert_logits_close("verify-empty", &truth_logits[0], &next_l, CPU_LOGIT_TOL, true);
        assert_feats_close("verify-empty-feats", &oracle_feats[..base_pf + 1], &m.take_pending_feats(), CPU_FEAT_TOL);
    }

    // Case 2: all-rejected draft (5 tokens, > 4-row microbatch) rolls back KV and features to anchor.
    {
        let mut m = load_cpu_model(&g);
        m.set_capture_layers(capture.clone());
        m.prefill(&prefix);
        let draft = [wrong(truth_tokens[0]), 1, 2, 3, 4];
        let (acc, next_l) = m.verify_greedy(anchor, &draft, &[]);
        assert!(acc.is_empty(), "expected 0 accepted, got {acc:?}");
        assert_eq!(m.toks.len(), base_pf + 1);
        assert_logits_close("verify-all-reject", &truth_logits[0], &next_l, CPU_LOGIT_TOL, true);
        assert_feats_close("verify-all-reject-feats", &oracle_feats[..base_pf + 1], &m.take_pending_feats(), CPU_FEAT_TOL);
        // Continuing with true token 0 must match oracle (confirms KV rollback removed rejected draft rows).
        let after = m.step(truth_tokens[0]);
        assert_logits_close("verify-all-reject-cont", &truth_logits[1], &after, CPU_LOGIT_TOL, true);
    }

    // Case 3: partial accept (2 accepted, mismatch at index 2, 5 total draft tokens).
    {
        let mut m = load_cpu_model(&g);
        m.set_capture_layers(capture.clone());
        m.prefill(&prefix);
        let draft = [truth_tokens[0], truth_tokens[1], wrong(truth_tokens[2]), truth_tokens[3], truth_tokens[4]];
        let (acc, next_l) = m.verify_greedy(anchor, &draft, &[]);
        assert_eq!(acc, &truth_tokens[..2]);
        assert_eq!(m.toks.len(), base_pf + 3);
        assert_logits_close("verify-partial", &truth_logits[2], &next_l, CPU_LOGIT_TOL, true);
        assert_feats_close("verify-partial-feats", &oracle_feats[..base_pf + 3], &m.take_pending_feats(), CPU_FEAT_TOL);
        let after = m.step(truth_tokens[2]);
        assert_logits_close("verify-partial-cont", &truth_logits[3], &after, CPU_LOGIT_TOL, true);
    }

    // Case 4: all-accepted draft (5 tokens, > 4-row microbatch).
    {
        let mut m = load_cpu_model(&g);
        m.set_capture_layers(capture.clone());
        m.prefill(&prefix);
        let (acc, next_l) = m.verify_greedy(anchor, &truth_tokens, &[]);
        assert_eq!(acc, truth_tokens);
        assert_eq!(m.toks.len(), base_pf + 1 + truth_tokens.len());
        assert_logits_close("verify-all-accept", &truth_logits[5], &next_l, CPU_LOGIT_TOL, true);
        assert_feats_close("verify-all-accept-feats", &oracle_feats, &m.take_pending_feats(), CPU_FEAT_TOL);
    }

    // Case 5: EOS stops acceptance before the EOS token and rolls back cleanly.
    {
        let mut m = load_cpu_model(&g);
        m.set_capture_layers(capture.clone());
        m.prefill(&prefix);
        let (acc, next_l) = m.verify_greedy(anchor, &truth_tokens, &[truth_tokens[1]]);
        assert_eq!(acc, &truth_tokens[..1]);
        assert_eq!(m.toks.len(), base_pf + 2);
        assert_logits_close("verify-eos-stop", &truth_logits[1], &next_l, CPU_LOGIT_TOL, true);
        assert_feats_close("verify-eos-stop-feats", &oracle_feats[..base_pf + 2], &m.take_pending_feats(), CPU_FEAT_TOL);
    }

    // Case 6: speculative verify crossing the CPU SWA trim boundary (`window + 256`).
    {
        let trim_prefix = token_seq(WINDOW + CPU_TRIM_SLACK - 1, 17); // 263 tokens
        let mut ref_m = load_cpu_model(&g);
        ref_m.set_capture_layers(capture.clone());
        ref_m.prefill(&trim_prefix);
        let mut rl = ref_m.step(anchor);
        let r0 = crate::grammar::greedy(&mut None, &mut rl);
        let rl1 = ref_m.step(r0);
        let ref_feats = ref_m.take_pending_feats();

        let mut spec = load_cpu_model(&g);
        spec.set_capture_layers(capture.clone());
        spec.prefill(&trim_prefix);
        // Rejected draft right at slack boundary: must NOT trim.
        let (acc0, nl0) = spec.verify_greedy(anchor, &[wrong(r0); 6], &[]);
        assert!(acc0.is_empty());
        assert_eq!(spec.toks.len(), WINDOW + CPU_TRIM_SLACK);
        assert_eq!(spec.debug_cpu_kv_state().0, [0, 0, 0, 0]);
        assert_logits_close("verify-at-trim-reject", &rl, &nl0, CPU_LOGIT_TOL, true);
        assert_feats_close(
            "verify-at-trim-reject-feats",
            &ref_feats[..WINDOW + CPU_TRIM_SLACK],
            &spec.take_pending_feats(),
            CPU_FEAT_TOL,
        );

        // Next step crosses the trim boundary: local trims to `window`, global keeps full history.
        let next_step = spec.step(r0);
        let (base, k_lens, _) = spec.debug_cpu_kv_state();
        assert_eq!(base, [257, 257, 257, 0]);
        assert_eq!(k_lens[3], (WINDOW + CPU_TRIM_SLACK + 1) * KV_WIDTH);
        assert_logits_close("verify-after-trim-step", &rl1, &next_step, CPU_LOGIT_TOL, true);
    }
}

/// Capability-gated full GPU forward parity test.
///
/// Only backends returning `Backend::has_rope_pairs() == true` (currently HIP on AMD hardware)
/// are executed. Vulkan/CUDA without `rms_norm_rope_pairs` / `has_rope_pairs()` are explicitly
/// skipped rather than silently running host-fallback attention.
#[test]
fn gpu_forward_parity_when_supported() {
    let g = open_tiny_gguf("gpu-parity");
    let cfg = MuseConfig::from_gguf(&g).unwrap();
    let sel = selected_backends();
    let wanted = |name: &str| sel.as_ref().is_none_or(|s| s.iter().any(|n| n == name));

    let candidates: &[&str] = if cfg!(target_os = "macos") {
        &["cuda", "vulkan", "hip", "metal"]
    } else {
        &["cuda", "vulkan", "hip"]
    };

    // Build CPU references once before opening any GPU device.
    let ids_short = token_seq(40, 3);
    // Chunk=16, window=8 -> `window_rows(8, 16) = 80`. Run 96 tokens to trigger a real GPU SWA window shift.
    const GPU_CHUNK: usize = 16;
    const GPU_SHIFT_TOKENS: usize = 96;
    let ids_shift = token_seq(GPU_SHIFT_TOKENS, 19);
    let capture = vec![0, 2, 3];

    let mut cpu_short = load_cpu_model(&g);
    let mut cpu_short_seq = Vec::with_capacity(ids_short.len());
    for &id in &ids_short {
        cpu_short_seq.push(cpu_short.step(id));
    }

    let mut cpu_shift = load_cpu_model(&g);
    let cpu_shift_last = cpu_shift.prefill(&ids_shift);

    let prefix = token_seq(12, 9);
    let anchor = 5u32;
    let mut cpu_spec = load_cpu_model(&g);
    cpu_spec.set_capture_layers(capture.clone());
    cpu_spec.prefill(&prefix);
    let mut truth_tokens = Vec::new();
    let mut truth_logits = Vec::new();
    let mut l = cpu_spec.step(anchor);
    truth_logits.push(l.clone());
    for _ in 0..5 {
        let next = crate::grammar::greedy(&mut None, &mut l);
        truth_tokens.push(next);
        l = cpu_spec.step(next);
        truth_logits.push(l.clone());
    }
    let cpu_spec_feats = cpu_spec.take_pending_feats();

    let mut executed = Vec::new();
    let mut skipped = Vec::new();

    for &bk in candidates {
        if !wanted(bk) {
            eprintln!("SKIP: {bk} (filtered by STRATA_TEST_BACKENDS)");
            skipped.push(format!("{bk}: filtered"));
            continue;
        }
        let has_full_muse_gpu = {
            let _lock = env_lock();
            match crate::backend::open(Some(bk), 0) {
                Ok(be) => {
                    let ok = be.has_rope_pairs() && cfg.head_dim == 128;
                    if !ok {
                        eprintln!(
                            "SKIP: {bk}: has_rope_pairs()={} head_dim={} (host-fallback attention is not counted as GPU coverage)",
                            be.has_rope_pairs(),
                            cfg.head_dim
                        );
                        skipped.push(format!("{bk}: unsupported (has_rope_pairs={})", be.has_rope_pairs()));
                    }
                    ok
                }
                Err(e) if is_unavailable_backend_error(bk, &e) => {
                    eprintln!("SKIP: {bk}: unavailable ({e:#})");
                    skipped.push(format!("{bk}: unavailable"));
                    continue;
                }
                Err(e) => panic!("{bk}: unexpected backend open error: {e:#}"),
            }
        };
        if !has_full_muse_gpu {
            continue;
        }

        let _lock = env_lock();
        crate::deepseek::mat::dev::free();
        let chunk_str = GPU_CHUNK.to_string();
        let _env = EnvGuard::new(&[
            ("STRATA_DS_GPU", Some("1")),
            ("STRATA_DS_BACKEND", Some(bk)),
            ("STRATA_MUSE_DEV", Some("1")),
            ("STRATA_MUSE_CHUNK", Some(&chunk_str)),
        ]);

        let mut gm = MuseModel::new(&g).expect("load GPU MuseModel");
        assert!(
            gm.has_dev(),
            "{bk}: backend reported has_rope_pairs()=true but MuseDev did not initialize (refusing host fallback)"
        );

        // 1. Sequential decode vs CPU reference across window boundary.
        let mut gpu_seq_last = Vec::new();
        for (pos, &id) in ids_short.iter().enumerate() {
            let logits = gm.step(id);
            if pos == WINDOW - 1 || pos == WINDOW || pos == ids_short.len() - 1 {
                assert_logits_close(
                    &format!("{bk}-decode-pos{pos}"),
                    &cpu_short_seq[pos],
                    &logits,
                    GPU_LOGIT_TOL,
                    true,
                );
            }
            gpu_seq_last = logits;
        }

        // 2. Reset + multi-chunk batched prefill (chunk=16) vs sequential GPU and CPU reference.
        gm.reset();
        let (base_after_reset, _) = gm.debug_dev_cache_state().unwrap();
        assert_eq!(base_after_reset, 0, "{bk}: reset must clear window base");
        let gpu_prefill_last = gm.prefill(&ids_short);
        assert_logits_close(&format!("{bk}-prefill-vs-cpu"), cpu_short_seq.last().unwrap(), &gpu_prefill_last, GPU_LOGIT_TOL, true);
        assert_logits_close(&format!("{bk}-prefill-vs-seq"), &gpu_seq_last, &gpu_prefill_last, GPU_LOGIT_TOL, true);

        // 3. GPU window shift (96 tokens > window_rows(8, 16) = 80) + global KV history preservation.
        gm.reset();
        let gpu_shift_last = gm.prefill(&ids_shift);
        let (shift_base, shift_rows) = gm.debug_dev_cache_state().unwrap();
        assert!(shift_base > 0, "{bk}: expected GPU SWA window shift after {GPU_SHIFT_TOKENS} tokens");
        assert!(shift_rows[3] >= GPU_SHIFT_TOKENS, "{bk}: global layer cache too small: {}", shift_rows[3]);
        assert_logits_close(&format!("{bk}-swa-shift"), &cpu_shift_last, &gpu_shift_last, GPU_LOGIT_TOL, true);

        // 4. Speculative verify (all-reject, partial-accept, all-accept) + captured-feature alignment.
        let wrong = |t: u32| (t + 1) % (N_VOCAB as u32);
        gm.reset();
        gm.set_capture_layers(capture.clone());
        gm.prefill(&prefix);
        let (acc_rej, nl_rej) = gm.verify_greedy(anchor, &[wrong(truth_tokens[0]), 1, 2, 3, 4], &[]);
        assert!(acc_rej.is_empty(), "{bk}: expected 0 accepted on rejected draft");
        assert_logits_close(&format!("{bk}-verify-reject"), &truth_logits[0], &nl_rej, GPU_LOGIT_TOL, true);
        assert_feats_close(&format!("{bk}-verify-reject-feats"), &cpu_spec_feats[..prefix.len() + 1], &gm.take_pending_feats(), GPU_FEAT_TOL);

        gm.reset();
        gm.set_capture_layers(capture.clone());
        gm.prefill(&prefix);
        let partial = [truth_tokens[0], truth_tokens[1], wrong(truth_tokens[2]), truth_tokens[3], truth_tokens[4]];
        let (acc_part, nl_part) = gm.verify_greedy(anchor, &partial, &[]);
        assert_eq!(acc_part, &truth_tokens[..2], "{bk}: partial accept mismatch");
        assert_logits_close(&format!("{bk}-verify-partial"), &truth_logits[2], &nl_part, GPU_LOGIT_TOL, true);
        assert_feats_close(&format!("{bk}-verify-partial-feats"), &cpu_spec_feats[..prefix.len() + 3], &gm.take_pending_feats(), GPU_FEAT_TOL);

        gm.reset();
        gm.set_capture_layers(capture.clone());
        gm.prefill(&prefix);
        let (acc_all, nl_all) = gm.verify_greedy(anchor, &truth_tokens, &[]);
        assert_eq!(acc_all, truth_tokens, "{bk}: all accept mismatch");
        assert_logits_close(&format!("{bk}-verify-all"), &truth_logits[5], &nl_all, GPU_LOGIT_TOL, true);
        assert_feats_close(&format!("{bk}-verify-all-feats"), &cpu_spec_feats, &gm.take_pending_feats(), GPU_FEAT_TOL);

        drop(gm);
        eprintln!("EXECUTED: {bk} full Muse GPU forward parity (dev.is_some() == true)");
        executed.push(bk.to_string());
    }

    eprintln!(
        "muse-tiny GPU summary: executed={executed:?}, skipped={skipped:?}"
    );
}

#[test]
fn muse_tiny_mixed_boundaries_migration_rewind_and_rollback() {
    let g = open_tiny_gguf("mixed");
    let cfg = MuseConfig::from_gguf(&g).unwrap();

    let sel = selected_backends();
    let wanted = |name: &str| sel.as_ref().is_none_or(|s| s.iter().any(|n| n == name));
    if !wanted("vulkan") {
        eprintln!("SKIP: vulkan (filtered by STRATA_TEST_BACKENDS)");
        return;
    }

    // Require a physical Vulkan device (never count llvmpipe as physical GPU validation).
    let dev_name = {
        let _lock = env_lock();
        match crate::backend::open(Some("vulkan"), 0) {
            Ok(be) if be.has_rope_pairs() && cfg.head_dim == 128 => {
                let name = be.device();
                if name.to_ascii_lowercase().contains("llvmpipe")
                    || name.to_ascii_lowercase().contains("swiftshader")
                {
                    eprintln!("SKIP: vulkan software adapter '{name}'");
                    return;
                }
                name
            }
            Ok(be) => {
                eprintln!("SKIP: vulkan unsupported (has_rope_pairs={})", be.has_rope_pairs());
                return;
            }
            Err(e) => {
                eprintln!("SKIP: vulkan unavailable ({e:#})");
                return;
            }
        }
    };
    eprintln!("EXECUTING muse_tiny_mixed_boundaries_migration_rewind_and_rollback on Vulkan: {dev_name}");

    // CPU reference sequences (short + SWA shift).
    let ids_short = token_seq(24, 7);
    const GPU_CHUNK: usize = 16;
    const SHIFT_TOKS: usize = 96;
    let ids_shift = token_seq(SHIFT_TOKS, 23);

    let mut cpu_ref = load_cpu_model(&g);
    let mut cpu_short = Vec::with_capacity(ids_short.len());
    for &id in &ids_short {
        cpu_short.push(cpu_ref.step(id));
    }
    let mut cpu_shift_m = load_cpu_model(&g);
    let cpu_shift_last = cpu_shift_m.prefill(&ids_shift);

    let _lock = env_lock();
    let chunk_str = GPU_CHUNK.to_string();
    let _env = EnvGuard::new(&[
        ("STRATA_DS_GPU", Some("1")),
        ("STRATA_DS_BACKEND", Some("vulkan")),
        ("STRATA_MUSE_DEV", Some("1")),
        ("STRATA_MUSE_CHUNK", Some(&chunk_str)),
    ]);

    // 1. Validate all 5 complete-layer boundaries: (0,4), (1,3), (2,2), (3,1), (4,0).
    for k in 0..=cfg.n_layer {
        crate::deepseek::mat::dev::free();
        let controls = crate::gpu_arena::PlacementControls {
            strategy: Some(if k == 0 {
                crate::gpu_arena::PlacementStrategy::Cpu
            } else if k == cfg.n_layer {
                crate::gpu_arena::PlacementStrategy::Gpu
            } else {
                crate::gpu_arena::PlacementStrategy::Mixed
            }),
            gpu_layers: Some(k),
            gpu_budget_bytes: None,
            output_head: None,
            diagnostics: true,
        };
        let mut m = MuseModel::new_with_controls(&g, &controls)
            .unwrap_or_else(|e| panic!("load MuseModel boundary gpu={k}: {e:#}"));
        assert_eq!(m.gpu_layers(), k);
        assert_eq!(m.cpu_layers(), cfg.n_layer - k);
        let (layer_gpu, head_gpu) = m.debug_layer_residency();
        assert_eq!(layer_gpu.iter().filter(|&&g| g).count(), k);
        assert_eq!(head_gpu, k == cfg.n_layer);

        // Prefill + decode + activation handoff parity.
        let pre = m.prefill(&ids_short[..12]);
        assert_logits_close(&format!("boundary-k{k}-prefill"), &cpu_short[11], &pre, GPU_LOGIT_TOL, true);
        for (idx, &tok) in ids_short[12..].iter().enumerate() {
            let l = m.step(tok);
            if idx == ids_short[12..].len() - 1 {
                assert_logits_close(&format!("boundary-k{k}-decode"), cpu_short.last().unwrap(), &l, GPU_LOGIT_TOL, true);
            }
        }
        if k > 0 && k < cfg.n_layer {
            let diag = m.placement_diagnostics().unwrap();
            assert!(diag.activation_transfers > 0 && diag.activation_transfer_bytes > 0);
        }

        // Rewind & reset consistency across GPU prefix + CPU tail.
        assert!(m.can_rewind(12));
        assert!(m.rewind(12));
        let l12 = m.step(ids_short[12]);
        assert_logits_close(&format!("boundary-k{k}-rewind"), &cpu_short[12], &l12, GPU_LOGIT_TOL, true);

        // SWA window-shift boundary parity.
        m.reset();
        let shift_out = m.prefill(&ids_shift);
        assert_logits_close(&format!("boundary-k{k}-swa-shift"), &cpu_shift_last, &shift_out, GPU_LOGIT_TOL, true);
    }

    // 2. Dynamic mid-generation migration: 0 -> 2 -> 4 -> 2 -> 0 and 1 -> 3 -> 1, plus Dev release balance.
    crate::deepseek::mat::dev::free();
    let mut m = MuseModel::new_with_controls(
        &g,
        &crate::gpu_arena::PlacementControls {
            strategy: Some(crate::gpu_arena::PlacementStrategy::Cpu),
            gpu_layers: Some(0),
            gpu_budget_bytes: None,
            output_head: None,
            diagnostics: true,
        },
    )
    .unwrap();
    let schedule = [(0..4, 2usize), (4..8, 4), (8..12, 2), (12..16, 0), (16..20, 3), (20..24, 1)];
    for (range, next_k) in schedule {
        for pos in range {
            let l = m.step(ids_short[pos]);
            assert_logits_close(&format!("mig-pos{pos}-k{}", m.gpu_layers()), &cpu_short[pos], &l, GPU_LOGIT_TOL, true);
        }
        let rec = m.migrate_to_gpu_layers(next_k).unwrap();
        assert_eq!(rec.to_gpu_layers, next_k);
        assert_eq!(m.gpu_layers(), next_k);
        if next_k == 0 {
            if let Some(dm) = crate::deepseek::mat::dev::opened() {
                let d = dm.lock().unwrap();
                assert_eq!(d.bytes(), 0, "demotion to 0 GPU layers must release all Dev dense bytes");
            }
        }
    }

    // 3. Fault-injection rollback tests: WeightUpload, KvAlloc (clean rollback -> usable), SyncFail (RetainedPoisoned -> fail closed).
    m.reset();
    let _ = m.migrate_to_gpu_layers(1).unwrap();
    let _ = m.prefill(&ids_short[..6]);

    // 3a. WeightUpload failure -> clean rollback, still at k=1 and matches CPU on next step.
    m.set_migration_fault(Some(super::forward::MuseMigrationFault::WeightUpload(1)));
    let err_w = m.migrate_to_gpu_layers(3).unwrap_err();
    assert!(matches!(err_w, crate::gpu_arena::MigrationError::RolledBackCleanly { .. }));
    assert_eq!(m.gpu_layers(), 1);
    assert!(!m.is_poisoned());
    let l6 = m.try_step(ids_short[6]).unwrap();
    assert_logits_close("after-weight-upload-rollback", &cpu_short[6], &l6, GPU_LOGIT_TOL, true);

    // 3b. KvAlloc failure -> clean rollback, still at k=1 and matches CPU on next step.
    m.set_migration_fault(Some(super::forward::MuseMigrationFault::KvAlloc(1)));
    let err_kv = m.migrate_to_gpu_layers(3).unwrap_err();
    assert!(matches!(err_kv, crate::gpu_arena::MigrationError::RolledBackCleanly { .. }));
    assert_eq!(m.gpu_layers(), 1);
    assert!(!m.is_poisoned());
    let l7 = m.try_step(ids_short[7]).unwrap();
    assert_logits_close("after-kv-alloc-rollback", &cpu_short[7], &l7, GPU_LOGIT_TOL, true);

    // 3c. SyncFail -> RetainedPoisoned, model refuses further execution and migration.
    m.set_migration_fault(Some(super::forward::MuseMigrationFault::SyncFail));
    let err_sync = m.migrate_to_gpu_layers(0).unwrap_err();
    assert!(matches!(err_sync, crate::gpu_arena::MigrationError::RetainedPoisoned { .. }));
    assert!(m.is_poisoned());
    assert!(m.try_step(ids_short[8]).is_err());
    assert!(m.migrate_to_gpu_layers(0).is_err());
}

#[test]
fn muse_tiny_independent_gpu_head_matrix_migration_and_argmax() {
    let g = open_tiny_gguf("indep-head");
    let cfg = MuseConfig::from_gguf(&g).unwrap();

    let sel = selected_backends();
    let wanted = |name: &str| sel.as_ref().is_none_or(|s| s.iter().any(|n| n == name));
    if !wanted("vulkan") {
        return;
    }
    {
        let _lock = env_lock();
        match crate::backend::open(Some("vulkan"), 0) {
            Ok(be) if be.has_rope_pairs() && !crate::gpu_arena::is_software_device_name(&be.device()) => {}
            _ => return,
        }
    }

    let ids = token_seq(12, 13);
    let mut cpu_ref = load_cpu_model(&g);
    let mut cpu_logits = Vec::with_capacity(ids.len());
    for &id in &ids {
        cpu_logits.push(cpu_ref.step(id));
    }

    let _lock = env_lock();
    let _env = EnvGuard::new(&[
        ("STRATA_DS_GPU", Some("1")),
        ("STRATA_DS_BACKEND", Some("vulkan")),
        ("STRATA_MUSE_DEV", Some("1")),
        ("STRATA_MUSE_CHUNK", Some("16")),
    ]);

    // 1. Validate all 10 (gpu_layers in 0..=4) x (CPU head, GPU head) combinations.
    for k in 0..=cfg.n_layer {
        for head_policy in [
            crate::gpu_arena::OutputHeadPolicy::Cpu,
            crate::gpu_arena::OutputHeadPolicy::Gpu,
        ] {
            crate::deepseek::mat::dev::free();
            let controls = crate::gpu_arena::PlacementControls {
                strategy: Some(if k == 0 && head_policy == crate::gpu_arena::OutputHeadPolicy::Cpu {
                    crate::gpu_arena::PlacementStrategy::Cpu
                } else {
                    crate::gpu_arena::PlacementStrategy::Mixed
                }),
                gpu_layers: Some(k),
                gpu_budget_bytes: None,
                output_head: Some(head_policy),
                diagnostics: true,
            };
            let mut m = MuseModel::new_with_controls(&g, &controls)
                .unwrap_or_else(|e| panic!("MuseModel k={k} head={head_policy:?} failed: {e:#}"));
            assert_eq!(m.gpu_layers(), k);
            assert_eq!(m.head_on_gpu(), head_policy == crate::gpu_arena::OutputHeadPolicy::Gpu);
            if k == 0 && head_policy == crate::gpu_arena::OutputHeadPolicy::Gpu {
                let diag = m.placement_diagnostics().unwrap();
                assert_eq!(diag.planned_kv_device_bytes, 0);
            }
            let pf = m.prefill(&ids[..6]);
            assert_logits_close(&format!("muse-k{k}-{head_policy:?}-pf"), &cpu_logits[5], &pf, GPU_LOGIT_TOL, true);
            let s6 = m.try_step(ids[6]).unwrap();
            assert_logits_close(&format!("muse-k{k}-{head_policy:?}-step"), &cpu_logits[6], &s6, GPU_LOGIT_TOL, true);
            let g7 = m.try_step_greedy(ids[7]).unwrap();
            assert_eq!(g7 as usize, crate::ops::argmax(&cpu_logits[7]));
            if head_policy == crate::gpu_arena::OutputHeadPolicy::Gpu {
                assert!(m.placement_diagnostics().unwrap().argmax_readback_bytes >= 4);
            }
        }
    }

    // 2. Insufficient budget rejection for mandatory GPU head (no silent CPU fallback).
    crate::deepseek::mat::dev::free();
    let bad = MuseModel::new_with_controls(
        &g,
        &crate::gpu_arena::PlacementControls {
            strategy: Some(crate::gpu_arena::PlacementStrategy::Mixed),
            gpu_layers: Some(0),
            gpu_budget_bytes: Some(1024), // too small for output.weight
            output_head: Some(crate::gpu_arena::OutputHeadPolicy::Gpu),
            diagnostics: false,
        },
    );
    assert!(bad.is_err(), "mandatory GPU head must fail closed under insufficient budget");

    // 3. Independent head migration + pinned GPU head across layer promotion/demotion + release balance.
    crate::deepseek::mat::dev::free();
    let mut m = MuseModel::new_with_controls(
        &g,
        &crate::gpu_arena::PlacementControls {
            strategy: Some(crate::gpu_arena::PlacementStrategy::Mixed),
            gpu_layers: Some(0),
            gpu_budget_bytes: None,
            output_head: Some(crate::gpu_arena::OutputHeadPolicy::Cpu),
            diagnostics: true,
        },
    )
    .unwrap();
    let _ = m.prefill(&ids[..4]);

    let r1 = m.migrate_output_head(true).unwrap();
    assert!(r1.head_changed && m.gpu_layers() == 0 && m.head_on_gpu());
    let l4 = m.try_step(ids[4]).unwrap();
    assert_logits_close("muse-head-mig-0g", &cpu_logits[4], &l4, GPU_LOGIT_TOL, true);

    let _ = m.migrate_placement(Some(2), Some(true)).unwrap();
    assert!(m.gpu_layers() == 2 && m.head_on_gpu());
    let l5 = m.try_step(ids[5]).unwrap();
    assert_logits_close("muse-head-mig-2g", &cpu_logits[5], &l5, GPU_LOGIT_TOL, true);

    let _ = m.migrate_placement(Some(0), Some(true)).unwrap();
    assert!(m.gpu_layers() == 0 && m.head_on_gpu());
    let l6 = m.try_step(ids[6]).unwrap();
    assert_logits_close("muse-head-mig-0g-back", &cpu_logits[6], &l6, GPU_LOGIT_TOL, true);

    let r4 = m.migrate_output_head(false).unwrap();
    assert!(r4.head_changed && m.gpu_layers() == 0 && !m.head_on_gpu());
    if let Some(dm) = crate::deepseek::mat::dev::opened() {
        assert_eq!(dm.lock().unwrap().bytes(), 0, "demoting all layers and head must release all Dev bytes");
    }
    let l7 = m.try_step(ids[7]).unwrap();
    assert_logits_close("muse-head-mig-0c", &cpu_logits[7], &l7, GPU_LOGIT_TOL, true);
}
