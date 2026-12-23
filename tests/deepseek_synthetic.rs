//! A tiny synthetic DeepSeek-V4.1 (`deepseek41`) GGUF built on disk: 2 layers (a window layer with Engram, a CSA
//! layer that is its own compressor and indexer source), 8 routed experts, 2 used. The CPU reference forward gives
//! the logits of every position; the GPU-offloaded forward must match them with every expert in VRAM, with a cache
//! too small for the experts (eviction and staging), and with no expert budget at all.
//! The tests serialize environment changes and device state with the same process-local mutex.
mod common;
use rusting_strata::deepseek::{DsConfig, forward::DsModel, mat};
use rusting_strata::gguf::Gguf;
use std::io::Write;

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}
fn kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    write_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}
fn kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
    write_str(buf, k);
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}
fn kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    write_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_str(buf, v);
}
fn kv_u32_arr(buf: &mut Vec<u8>, k: &str, vs: &[u32]) {
    write_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&(vs.len() as u64).to_le_bytes());
    for &v in vs { buf.extend_from_slice(&v.to_le_bytes()); }
}
fn kv_f32_arr(buf: &mut Vec<u8>, k: &str, vs: &[f32]) {
    write_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&(vs.len() as u64).to_le_bytes());
    for &v in vs { buf.extend_from_slice(&v.to_le_bytes()); }
}

const N_EMBD: usize = 256;
/// `cuda_full_chunks`'s wide model: 512 lets its chunk fit the resident scratch (`wide_model_fits_the_resident_scratch`).
const N_EMBD_WIDE: usize = 512;
const N_FF: usize = 256;
const N_VOCAB: usize = 64;
pub const N_EXPERT: usize = 8;
/// `cuda_grouped_chunks`'s model: with 8 experts every chunk uses all of them, so no slot ever goes 96 lookups unused
/// and nothing is evicted.
const N_EXPERT_GROUP: usize = 64;

fn metadata(wide: bool, experts: usize) -> (Vec<u8>, u64) {
    let mut kv = Vec::new();
    let mut n = 0u64;
    macro_rules! add { ($f:ident, $k:expr, $v:expr) => { $f(&mut kv, &format!("deepseek41.{}", $k), $v); n += 1; }; }
    kv_str(&mut kv, "general.architecture", "deepseek41");
    n += 1;
    add!(kv_u32, "block_count", 2);
    add!(kv_u32, "context_length", 8192);
    add!(kv_u32_arr, "attention.compress_ratios", &[0, 2]);
    add!(kv_u32_arr, "attention.kv_source_layers", &[1]);
    add!(kv_u32_arr, "attention.indexer.source_layers", &[1]);
    add!(kv_u32, "embedding_length", (if wide { N_EMBD_WIDE } else { N_EMBD }) as u32);
    add!(kv_u32, "attention.head_count", if wide { 64 } else { 4 });
    add!(kv_u32, "attention.key_length", if wide { 512 } else { 32 });
    add!(kv_u32, "rope.dimension_count", if wide { 64 } else { 16 });
    add!(kv_u32, "attention.q_lora_rank", if wide { 128 } else { 32 });
    add!(kv_u32, "attention.output_group_count", if wide { 8 } else { 2 });
    add!(kv_u32, "attention.output_lora_rank", if wide { 64 } else { 16 });
    add!(kv_f32, "attention.layer_norm_rms_epsilon", 1e-6);
    add!(kv_u32, "attention.sliding_window", if wide { 128 } else { 4 });
    add!(kv_u32, "hyper_connection.count", 4);
    add!(kv_f32, "hyper_connection.epsilon", 1e-6);
    add!(kv_u32, "hyper_connection.sinkhorn_iterations", 20);
    add!(kv_u32, "expert_count", experts as u32);
    add!(kv_u32, "expert_used_count", 2);
    add!(kv_u32, "expert_feed_forward_length", N_FF as u32);
    add!(kv_u32, "expert_shared_count", 1);
    add!(kv_u32, "expert_gating_func", 3);
    add!(kv_u32, "expert_weights_norm", 1);
    add!(kv_f32, "expert_weights_scale", 1.5);
    add!(kv_f32_arr, "swiglu_clamp_exp", &[10.0, 0.0]);
    add!(kv_f32_arr, "swiglu_clamp_shexp", &[10.0, 0.0]);
    add!(kv_f32, "rope.freq_base", 10000.0);
    add!(kv_f32, "attention.compress_rope_freq_base", 160000.0);
    add!(kv_f32, "rope.scaling.factor", 4.0);
    add!(kv_u32, "rope.scaling.original_context_length", 64);
    add!(kv_f32, "rope.scaling.yarn_beta_fast", 32.0);
    add!(kv_f32, "rope.scaling.yarn_beta_slow", 1.0);
    add!(kv_u32, "attention.indexer.head_count", 2);
    add!(kv_u32, "attention.indexer.key_length", 16);
    add!(kv_u32, "attention.indexer.top_k", 8);
    // Engram on layer 0: 3-grams, 2 heads per n-gram, 4 hashed columns of 8 floats.
    add!(kv_u32_arr, "ple.layers", &[0]);
    add!(kv_u32, "ple.ngram_size", 3);
    add!(kv_u32, "ple.heads_per_ngram", 2);
    add!(kv_u32_arr, "ple.layer_multipliers", &[3, 5, 7]);
    add!(kv_u32_arr, "ple.head_offsets", &[0, 7, 18, 31]);
    add!(kv_u32_arr, "ple.head_vocab_sizes", &[7, 11, 13, 17]);
    add!(kv_u32_arr, "engram.token_map", &(0..N_VOCAB as u32).map(|t| t % 40).collect::<Vec<_>>());
    add!(kv_u32, "engram.pad_token_id", 0);
    add!(kv_u32, "embedding_length_per_layer_input", 8);
    (kv, n)
}

/// Write the GGUF: every tensor F32 except the routed experts, which are Q8_0 when `q8`.
fn write(path: &std::path::Path, tensors: &[(String, Vec<u64>)], q8: bool, wide: bool, experts: usize) {
    let (kv, n_kv) = metadata(wide, experts);
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&n_kv.to_le_bytes());
    hdr.extend_from_slice(&kv);
    let mut data = Vec::new();
    let mut seed = 7u32;
    for (name, dims) in tensors {
        let len: usize = dims.iter().map(|&d| d as usize).product();
        // Norm weights near 1, everything else small: the hyper-connection mix stays well conditioned.
        let (scale, bias) = if name.ends_with("norm.weight") { (0.05, 1.0) } else if name.contains("hc_") { (0.1, 0.0) } else { (0.08, 0.0) };
        let vals: Vec<f32> = (0..len).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            bias + scale * (((seed >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0)
        }).collect();
        let pad = (32 - data.len() % 32) % 32;
        data.resize(data.len() + pad, 0);
        let off = data.len() as u64;
        write_str(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend_from_slice(&d.to_le_bytes()); }
        let quant = q8 && name.contains("_exps");
        hdr.extend_from_slice(&(if quant { 8u32 } else { 0 }).to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
        if quant {
            for b in vals.chunks_exact(32) {
                let d = b.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                data.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                data.extend(b.iter().map(|v| (if d == 0.0 { 0.0 } else { (v / d).round() }) as i8 as u8));
            }
        } else {
            for v in vals { data.extend_from_slice(&v.to_le_bytes()); }
        }
    }
    let pad = (32 - hdr.len() % 32) % 32;
    hdr.resize(hdr.len() + pad, 0);
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&data).unwrap();
}

/// The model's file: the metadata alone fixes the tensor table (`DsConfig::expected_tensors`), so a first file with
/// only `token_embd` (and the Engram table) gives the config that lists the rest.
pub fn build(path: &std::path::Path, q8: bool) { build_model(path, q8, false, N_EXPERT); }

fn build_model(path: &std::path::Path, q8: bool, wide: bool, experts: usize) {
    // The Engram table too: a file with Engram metadata and no table does not open.
    let n = if wide { N_EMBD_WIDE } else { N_EMBD } as u64;
    write(path, &[("token_embd.weight".into(), vec![n, N_VOCAB as u64]), ("per_layer_token_embd.weight".into(), vec![8, 48])], false, wide, experts);
    let cfg = DsConfig::from_gguf(&Gguf::open(path).unwrap()).unwrap();
    let mut tensors = cfg.expected_tensors();
    for i in 0..cfg.n_layer { tensors.push((format!("blk.{i}.exp_probs_b_vl.bias"), vec![experts as u64])); }
    write(path, &tensors, q8, wide, experts);
    let g = Gguf::open(path).unwrap();
    DsConfig::from_gguf(&g).unwrap().validate(&g).unwrap();
}

const PROMPT: [u32; 16] = [3, 17, 42, 5, 9, 60, 1, 33, 12, 12, 48, 7, 25, 63, 2, 19];

/// The logits of every position, one token at a time.
fn run(g: &Gguf) -> Vec<Vec<f32>> {
    let mut m = DsModel::new(g).unwrap();
    PROMPT.iter().map(|&t| m.step(t)).collect()
}

/// The logits after PROMPT[..8] and after PROMPT[8..], each fed by `prefill` (layer-major chunks of 3 tokens).
fn chunked(g: &Gguf) -> Vec<Vec<f32>> {
    set("STRATA_DS_CHUNK", Some("3"));
    let mut m = DsModel::new(g).unwrap();
    let r = vec![m.prefill(&PROMPT[..8]), m.prefill(&PROMPT[8..])];
    set("STRATA_DS_CHUNK", None);
    r
}

fn worst(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs())).fold(0.0, f32::max)
}

/// ||a - b|| / ||b|| over every position.
fn rel_l2(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    let d: f32 = a.iter().flatten().zip(b.iter().flatten()).map(|(p, q)| (p - q) * (p - q)).sum();
    (d / b.iter().flatten().map(|q| q * q).sum::<f32>()).sqrt()
}

fn set(k: &str, v: Option<&str>) {
    // SAFETY: both tests hold the same mutex while reading or setting these variables.
    unsafe { match v { Some(v) => std::env::set_var(k, v), None => std::env::remove_var(k) } }
}

/// The bytes of the plain weights and of one routed expert matrix: a budget for a few resident experts.
fn sizes(g: &Gguf) -> (usize, usize) {
    let plain = g.tensors.iter().filter(|(n, _)| !n.contains("_exps")).map(|(_, t)| g.bytes(t).len()).sum();
    let ex = g.tensors.iter().find(|(n, _)| n.contains("_exps")).map(|(_, t)| g.bytes(t).len() / N_EXPERT).unwrap();
    (plain, ex)
}

#[test]
fn grouped_prefill_matches_single_chunks_bitwise_on_cpu() {
    use common::EnvVar;
    use rusting_strata::deepseek::forward::IMAGE;
    let lock = common::gpu_lock();
    let _cpu = EnvVar::set(&lock, "STRATA_DS_GPU", "0");
    let _chunk = EnvVar::set(&lock, "STRATA_DS_CHUNK", "3");
    mat::dev_free();
    let path = std::env::temp_dir().join(format!("strata_ds_group_{}.gguf", std::process::id()));
    for q8 in [false, true] {
        build(&path, q8);
        let g = Gguf::open(&path).unwrap();
        let run = |group: &str, host: &str| {
            let _host = EnvVar::set(&lock, "STRATA_DS_PREFILL_HOST", host);
            let _group = EnvVar::set(&lock, "STRATA_DS_PREFILL_GROUP", group);
            let mut m = DsModel::new(&g).unwrap();
            assert!(mat::dev_info().is_none());
            // Four full chunks, a short tail and the final logit step. Continue at a nonzero
            // position with an image-only chunk, then check the cache on the next decode.
            let mut result = m.prefill(&PROMPT[..15]);
            let ids = [IMAGE, IMAGE, IMAGE, 9, IMAGE, 5, 2, IMAGE];
            let rows: Vec<_> = (1..=5).map(|i| vec![0.03 * i as f32; N_EMBD]).collect();
            result.extend(m.prefill_images(&ids, &rows).unwrap());
            result.extend(m.step(PROMPT[15]));
            assert_eq!(result.len(), 3 * N_VOCAB);
            assert!(result.iter().all(|v| v.is_finite()));
            result.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        let single = run("1", "0");
        for group in ["1", "2", "4", "8"] {
            assert_eq!(run(group, "1"), single, "host q8={q8}, group={group}");
        }
        for group in ["2", "4", "8"] {
            assert_eq!(run(group, "0"), single, "q8={q8}, group={group}");
        }
    }
    mat::dev_free();
    std::fs::remove_file(path).unwrap();
}

/// A control vector changes the residuals after each layer's FFN half, for prompt chunks, groups and decode alike.
#[cfg(feature = "cvec")]
#[test]
fn a_control_vector_steers_every_path_on_cpu() {
    use common::EnvVar;
    use rusting_strata::cvec::{CvecHost, CvecMode};
    let lock = common::gpu_lock();
    let _cpu = EnvVar::set(&lock, "STRATA_DS_GPU", "0");
    mat::dev_free();
    let path = std::env::temp_dir().join(format!("strata_ds_cvec_{}.gguf", std::process::id()));
    build(&path, false);
    let g = Gguf::open(&path).unwrap();
    let run = |chunk: &str, group: &str, on: bool| {
        let _chunk = EnvVar::set(&lock, "STRATA_DS_CHUNK", chunk);
        let _group = EnvVar::set(&lock, "STRATA_DS_PREFILL_GROUP", group);
        let mut m = DsModel::new(&g).unwrap();
        let n = m.cfg.n_layer;
        m.set_cvec(CvecHost { dir: (0..n * N_EMBD).map(|i| 0.02 * (i % 7) as f32 - 0.05).collect(), s: vec![1.0; n], steered: vec![true; n], mode: CvecMode::Add,
            first: 0, last: n - 1, n_embd: N_EMBD, default_on: on, digest: 0, summary: String::new() });
        let mut logits = m.prefill(&PROMPT[..15]);
        logits.extend(m.step(PROMPT[15]));
        logits.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    let steered = run("3", "1", true);
    assert_ne!(steered, run("3", "1", false));
    assert_eq!(steered, run("3", "4", true));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn synthetic_gpu_offload_matches_cpu_reference() {
    let _gpu = common::gpu_lock();
    let dir = std::env::temp_dir().join(format!("strata_ds_synth_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for q8 in [false, true] {
        let path = dir.join(format!("tiny_ds_{}.gguf", if q8 { "q8" } else { "f32" }));
        build(&path, q8);
        let g = Gguf::open(&path).unwrap();
        mat::dev_free();
        set("STRATA_DS_GPU", None);
        // Reference: exact f32 dequantisation (no Q8_K activation rounding on the CPU int path).
        set("STRATA_CPU_REF", Some("1"));
        let t = std::time::Instant::now();
        let cpu = run(&g);
        eprintln!("q8={q8} CPU reference: {:.1} ms for {} tokens", t.elapsed().as_secs_f64() * 1e3, PROMPT.len());
        assert!(cpu.iter().flatten().all(|v| v.is_finite()), "CPU logits not finite");
        let top = cpu.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        assert!(top > 1e-3, "degenerate logits");
        // Determinism of the reference.
        assert_eq!(worst(&cpu, &run(&g)), 0.0, "CPU reference is not deterministic");
        // Chunked layer-major prefill gives the token-by-token logits.
        let ends = [cpu[7].clone(), cpu[15].clone()];
        let w = worst(&ends, &chunked(&g));
        eprintln!("q8={q8} CPU chunked prefill: max |chunked - stepped| = {w:.2e}");
        assert!(w < 1e-4, "q8={q8}: CPU chunked prefill differs from token-by-token by {w}");
        // The block crosses two chunk boundaries, with a final image row handled as a single step.
        use rusting_strata::deepseek::forward::IMAGE;
        let ids = [3, IMAGE, IMAGE, IMAGE, IMAGE, 5, IMAGE];
        let features: Vec<_> = (1..=5).map(|i| vec![i as f32 * 0.03; N_EMBD]).collect();
        let mut m = DsModel::new(&g).unwrap();
        assert!(m.prefill_images(&ids, &features[..4]).is_err());
        assert!(m.toks.is_empty());
        set("STRATA_DS_CHUNK", Some("1"));
        let one = m.prefill_images(&ids, &features).unwrap();
        m.reset();
        set("STRATA_DS_CHUNK", Some("3"));
        let three = m.prefill_images(&ids, &features).unwrap();
        assert!(three.iter().all(|v| v.is_finite()));
        assert!(worst(&[one], std::slice::from_ref(&three)) < 1e-4);
        set("STRATA_DS_CHUNK", None);
        let image_ref = [three, m.step(7)];
        drop(m);
        set("STRATA_CPU_REF", None);

        if std::env::var("STRATA_TEST_BACKENDS").as_deref() == Ok("cpu") { continue; }
        let (plain, ex) = sizes(&g);
        // F32 everywhere: only the summation order differs, so the logits match to 1e-3. Q8_0 experts: the reference
        // is exact f32; the GPU quantises the activation to its own blocks and CPU-computed misses to Q8_K, so the
        // bound is the relative L2 error (measured 5e-3 all resident, 1.9e-2 when the CPU computes misses with Q8_K).
        let tol = if q8 { 3e-2 } else { 1e-3 };
        // GPU attention keeps the keys in f16: its bound.
        let tol_f16 = if q8 { 3e-2 } else { 1e-2 };
        // (expert budget in bytes beyond the plain weights, label): every expert resident, a few (LRU + staging), none.
        for (extra, label) in [(Some(64 * ex), "all resident"), (Some(5 * ex), "five resident"), (None, "no budget")] {
            mat::dev_free();
            set("STRATA_DS_GPU", Some("1"));
            let gb = extra.map_or(0.0, |e| (plain + e) as f64 / 1e9);
            set("STRATA_DS_GPU_EXPERTS", Some(&format!("{gb}")));
            let m = DsModel::new(&g).unwrap();
            let Some((_, _, uploaded)) = mat::dev_info() else { eprintln!("SKIP: no GPU"); drop(m); break };
            let matrices: usize = g.tensors.iter().filter(|(name, t)| t.dims.len() == 2 && !name.ends_with("token_embd.weight") && !name.contains(".indexer."))
                .map(|(_, t)| g.bytes(t).len()).sum();
            assert_eq!(uploaded, matrices, "lookup tables should stay on the host");
            drop(m);
            // Attention on the CPU (f32 keys, the bound above) and on the GPU (`mla_attn`, f16 keys).
            for cpu_attn in [true, false] {
                set("STRATA_DS_CPU_ATTN", cpu_attn.then_some("1"));
                let (label, tol) = (format!("{label}, {} attention", if cpu_attn { "CPU" } else { "GPU" }), if cpu_attn { tol } else { tol_f16 });
                let t = std::time::Instant::now();
                let gpu = run(&g);
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let (w, r) = (worst(&cpu, &gpu), rel_l2(&gpu, &cpu));
                eprintln!("q8={q8} {label}: {ms:.1} ms, max |gpu - cpu| = {w:.2e} (max |logit| {top:.3}), rel L2 {r:.2e}");
                let w = if q8 { r } else { w };
                assert!(w < tol, "q8={q8} {label}: GPU logits differ from CPU by {w} (tolerance {tol})");
                // Image routing, a chunk boundary inside the image, then decode from its KV state.
                set("STRATA_DS_CHUNK", Some("3"));
                let mut model = DsModel::new(&g).unwrap();
                let backend = mat::dev_info().expect("GPU disappeared").0;
                let image = [model.prefill_images(&ids, &features).unwrap(), model.step(7)];
                set("STRATA_DS_CHUNK", None);
                assert!(image.iter().flatten().all(|v| v.is_finite()));
                let error = if q8 { rel_l2(&image, &image_ref) } else { worst(&image, &image_ref) };
                eprintln!("{backend} q8={q8} {label} image and decode error {error:.2e}");
                assert!(error < tol, "{backend} {label} image error {error} (tolerance {tol})");
                drop(model);
                let ch = chunked(&g);
                let (w, r) = (worst(&ends, &ch), rel_l2(&ch, &ends));
                eprintln!("q8={q8} {label} chunked prefill: max |gpu - cpu| = {w:.2e}, rel L2 {r:.2e}");
                let w = if q8 { r } else { w };
                assert!(w < tol, "q8={q8} {label}: GPU chunked prefill differs from CPU by {w} (tolerance {tol})");
            }
            set("STRATA_DS_CPU_ATTN", None);
        }
        // Two GPUs (device 0 listed twice), the room of the first one only layer 0's plain weights: layer 1 and its
        // key rows go to the second, and each layer's attention runs on its own GPU.
        mat::dev_free();
        let l0: usize = g.tensors.iter().filter(|(n, t)| n.starts_with("blk.0.") && !n.contains("_exps") && t.dims.len() == 2).map(|(_, t)| g.bytes(t).len()).sum();
        set("STRATA_DS_DEVICES", Some("0,0"));
        set("STRATA_DS_ROOM_GB", Some(&format!("{}", (l0 + 4096) as f64 / 1e9)));
        set("STRATA_DS_GPU_EXPERTS", Some(&format!("{}", (plain + 64 * ex) as f64 / 1e9)));
        let m = DsModel::new(&g).unwrap();
        if mat::dev_info().is_some() {
            assert_eq!(m.attn_cards(), [0, 1], "q8={q8}: the layers' attention is not split over the two GPUs");
            drop(m);
            let t = std::time::Instant::now();
            let gpu = run(&g);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let (w, r) = (worst(&cpu, &gpu), rel_l2(&gpu, &cpu));
            eprintln!("q8={q8} two GPUs, GPU attention: {ms:.1} ms, max |gpu - cpu| = {w:.2e}, rel L2 {r:.2e}");
            assert!(if q8 { r } else { w } < tol_f16, "q8={q8} two GPUs: GPU logits differ from CPU by {w} / {r}");
            let ch = chunked(&g);
            let (w, r) = (worst(&ends, &ch), rel_l2(&ch, &ends));
            eprintln!("q8={q8} two GPUs chunked prefill: max |gpu - cpu| = {w:.2e}, rel L2 {r:.2e}");
            assert!(if q8 { r } else { w } < tol_f16, "q8={q8} two GPUs: chunked prefill differs from CPU by {w} / {r}");
        }
        // Layer 0 is slightly bigger than half the plain weights. The default split rounds to a layer.
        mat::dev_free();
        set("STRATA_DS_ROOM_GB", None);
        set("STRATA_DS_GPU_EXPERTS", None);
        let m = DsModel::new(&g).unwrap();
        if mat::dev_info().is_some() { assert_eq!(m.attn_cards(), [0, 1]); }
        drop(m);
        set("STRATA_DS_DEVICES", None);
        mat::dev_free();
        set("STRATA_DS_GPU", None);
        set("STRATA_DS_GPU_EXPERTS", None);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn grouped_prefill_chain_cpu_fallback_is_bitwise_at_both_key_strides() {
    use common::EnvVar;
    let lock = common::gpu_lock();
    let _cpu = EnvVar::set(&lock, "STRATA_DS_GPU", "0");
    let _chunk = EnvVar::set(&lock, "STRATA_DS_CHUNK", "512");
    let _group = EnvVar::set(&lock, "STRATA_DS_PREFILL_GROUP", "4");
    mat::dev_free();
    let path = std::env::temp_dir().join(format!("strata_stride_{}.gguf", std::process::id()));
    build(&path, false);
    let g = Gguf::open(&path).unwrap();
    // Sink + 128 raw + one compressed row per pair gives 385 then 641.
    let ids: Vec<_> = PROMPT.iter().copied().cycle().take(1025).collect();
    let run = |flag: &str| {
        let _chain = EnvVar::set(&lock, "STRATA_DS_PREFILL_CHAIN", flag);
        let _resident = EnvVar::set(&lock, "STRATA_DS_PREFILL_RESIDENT", flag);
        let mut m = DsModel::new(&g).unwrap();
        assert!(mat::dev_info().is_none());
        m.cfg.window = 128;
        let mut logits = m.prefill(&ids);
        logits.extend(m.step(PROMPT[0]));
        assert_eq!(logits.len(), 2 * N_VOCAB);
        assert!(logits.iter().all(|v| v.is_finite()));
        logits.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    assert_eq!(run("0"), run("1"));
    drop(g);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn grouped_prefill_step_shapes() {
    // Use the real forward on a small CPU model. Isolate the process-wide device
    // and environment, and compare by token position, not by execution order.
    if std::env::var_os("DS_SHAPE_CHILD").is_some() {
        let path = std::env::temp_dir().join(format!("strata_steps_{}.gguf", std::process::id()));
        build(&path, false);
        let g = Gguf::open(&path).unwrap();
        let mut m = DsModel::new(&g).unwrap();
        assert!(mat::dev_info().is_none());
        let ids: Vec<_> = PROMPT.iter().copied().cycle().take(4097).collect();
        let logits = m.prefill(&ids);
        assert_eq!(logits.len(), N_VOCAB);
        assert!(logits.iter().all(|v| v.is_finite()));
        std::fs::remove_file(path).unwrap();
        return;
    }
    let run = |group: &str| {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "grouped_prefill_step_shapes", "--nocapture"])
            .env("DS_SHAPE_CHILD", "1").env("STRATA_DS_GPU", "0")
            .env("STRATA_DS_CHUNK", "512").env("STRATA_DS_PREFILL_GROUP", group)
            .env("STRATA_DS_SHAPES", "1").env("STRATA_DS_PROF", "1")
            .env_remove("STRATA_DS_DUMP").env_remove("STRATA_DS_FORCE_TOPK").env_remove("STRATA_DS_TRACE")
            .output().unwrap();
        let log = String::from_utf8(out.stderr).unwrap();
        eprintln!("GROUP {group}\n{log}");
        assert!(out.status.success());
        let mut shapes: Vec<_> = log.lines().filter(|s| s.starts_with("DS_SHAPE ")).map(str::to_owned).collect();
        shapes.sort();
        assert!(shapes.iter().any(|s| s.contains(" head 1 ")));
        assert!(shapes.iter().any(|s| s.contains(" compressor 512 ")));
        assert_eq!(shapes.iter().filter(|s| s.contains(" attention 512 ")).count(), 16);
        assert_eq!(log.matches(&format!("\n{} tok at ", 512 * group.parse::<usize>().unwrap())).count(), 8 / group.parse::<usize>().unwrap());
        shapes
    };
    let baseline = run("1");
    let four = run("4");
    let eight = run("8");
    assert_eq!(baseline, four);
    assert_eq!(baseline, eight);
}

/// Two handles on one CUDA card. Require real 512-row launches so a fallback cannot pass by comparing
/// the baseline with itself. Run with cargo test --release --test deepseek_synthetic cuda_full_chunks -- --ignored
/// `cuda_full_chunks` counts resident records, so its model must pass `Body::fits` on every layer
/// (src/deepseek/resident.rs): a chunk of 512 rows of the layer's first projections, after 24 x 512 coefficient floats,
/// within min(SCRATCH = 5,000,000, 4 x 512 x n_embd) floats; and the router rows plus a norm row of n_embd. The widths
/// below are pinned against `Body::fits` itself by `resident::tests::synthetic_wide_model_fits`.
#[test]
fn wide_model_fits_the_resident_scratch() {
    let path = std::env::temp_dir().join(format!("strata_wide_{}.gguf", std::process::id()));
    build_model(&path, false, true, N_EXPERT);
    let g = Gguf::open(&path).unwrap();
    let cfg = DsConfig::from_gguf(&g).unwrap();
    let rows = |il: usize, t: &str| g.tensors.get(&format!("blk.{il}.{t}.weight")).map(|t| t.dims[1] as usize);
    let first: Vec<Vec<usize>> = (0..cfg.n_layer).map(|il| ["attn_q_a", "attn_kv", "attn_compressor_kv", "attn_compressor_gate"]
        .iter().filter_map(|t| rows(il, t)).collect()).collect();
    let router: Vec<usize> = (0..cfg.n_layer).map(|il| rows(il, "ffn_gate_inp").unwrap()).collect();
    assert_eq!((cfg.n_embd, &first, &router), (512, &vec![vec![128, 512], vec![128, 512, 512, 512]], &vec![8, 8]));
    let (nt, coeff, capacity) = (512, 24 * 512, 5_000_000usize.min(4 * 512 * cfg.n_embd));
    for il in 0..cfg.n_layer {
        let (need, need_router) = (coeff + nt * first[il].iter().sum::<usize>(), coeff + nt * router[il] + nt * cfg.n_embd);
        eprintln!("layer {il}: projections {need} and router {need_router} of {capacity} floats");
        assert!(need <= capacity && need_router <= capacity, "layer {il}: {need} or {need_router} > {capacity}");
    }
    drop(g);
    std::fs::remove_file(path).unwrap();
}

#[test]
#[ignore = "requires CUDA and compiles three variants of the kernels"]
fn cuda_full_chunks() {
    let lock = common::gpu_lock();
    if std::env::var_os("DS_CUDA_CHUNK_CHILD").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "cuda_full_chunks", "--ignored", "--nocapture"])
            .env("DS_CUDA_CHUNK_CHILD", "1").env("STRATA_DS_GPU", "1").env("STRATA_DS_BACKEND", "cuda")
            .env("STRATA_DS_DEVICES", "0,0").env("STRATA_DS_CHUNK", "512").env("STRATA_DS_PROF", "1")
            .env("STRATA_DS_CPU_SHARE", "0").env_remove("STRATA_DS_CPU_ATTN").env_remove("STRATA_MLA_SIMT").env_remove("STRATA_DS_PREFILL_HOST")
            .env_remove("STRATA_DS_DUMP").env_remove("STRATA_DUMP").env_remove("STRATA_DS_TRACE").output().unwrap();
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{log}");
        // Two layers and two full chunks a run; the short turn has 199 tokens before its last.
        for (prefix, end, count) in [("DS_HOST_PREFILL ", " 512 1", 4), ("DS_PREFILL_CHAIN ", " 512 1", 16), ("DS_HOST_PREFILL ", " 199 1", 6)] {
            let hits = log.lines().filter(|l| l.starts_with(prefix) && l.ends_with(end)).count();
            assert_eq!(hits, count, "{prefix}{end}\n{log}");
        }
        assert_eq!(log.matches("DS_MLA kernel=mla_attn_tc nt=512 nh=64 ").count(), 24, "{log}");
        // One line for each of the two GPU parts, for each chunk that kept its residuals on the GPUs.
        assert_eq!(log.matches("DS_PREFILL_RESIDENT ").count(), 8, "{log}");
        return;
    }
    use common::EnvVar;
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("ds_cuda_{}.gguf", std::process::id()));
    build_model(&path, false, true, N_EXPERT);
    let g = Gguf::open(&path).unwrap();
    let l0: usize = g.tensors.iter().filter(|(n, t)| n.starts_with("blk.0.") && !n.contains("_exps") && t.dims.len() == 2)
        .map(|(_, t)| g.bytes(t).len()).sum();
    let _room = EnvVar::set(&lock, "STRATA_DS_ROOM_GB", &format!("{}", (l0 + 4096) as f64 / 1e9));
    let _group = EnvVar::set(&lock, "STRATA_DS_PREFILL_GROUP", "1");
    let ids: Vec<_> = PROMPT.iter().copied().cycle().take(1025).collect();
    let run = |host: Option<&str>, chain, resident| {
        let _resident = EnvVar::set(&lock, "STRATA_DS_PREFILL_RESIDENT", resident);
        let _host = host.map(|host| EnvVar::set(&lock, "STRATA_DS_PREFILL_HOST", host));
        let _chain = EnvVar::set(&lock, "STRATA_DS_PREFILL_CHAIN", chain);
        let mut m = DsModel::new(&g).unwrap();
        assert_eq!(m.attn_cards(), [0, 1]);
        let mut logits = m.prefill(&ids);
        logits.extend(m.step(17));
        logits.extend(m.prefill(&ids[..200]));
        logits.extend(m.step(5));
        drop(m);
        mat::dev_free();
        assert!(logits.iter().all(|v| v.is_finite()));
        logits.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    let baseline = run(Some("0"), "0", "0");
    assert_eq!(run(Some("1"), "0", "0"), baseline);
    assert_eq!(run(Some("0"), "1", "0"), baseline);
    assert_eq!(run(None, "1", "0"), baseline);
    assert_eq!(run(Some("0"), "1", "1"), baseline);
    // A short chunk beside resident full ones takes the reused host buffers by itself, as with the chain alone.
    assert_eq!(run(None, "1", "1"), baseline);
    drop(g);
    std::fs::remove_file(path).unwrap();
}

/// The expert matrices cached on the part with more plain weights in `cuda_grouped_chunks`.
const GROUP_SLOTS: usize = 48;

/// The expert budget of `cuda_grouped_chunks`. Both parts of GPU 0 get half of `STRATA_DS_GPU_EXPERTS` (their free
/// memory is measured before either allocates); part 0 holds layer 0's matrices (`STRATA_DS_ROOM_GB`), part 1 every other
/// uploaded matrix. Half the budget is the larger plain share plus `GROUP_SLOTS` and a half expert matrices: the half
/// keeps the slot counts clear of the rounding of a budget given in GB.
struct GroupBudget { total: usize, p0: usize, p1: usize, ex: usize }
impl GroupBudget {
    fn new(g: &Gguf) -> GroupBudget {
        let uploaded = |n: &str| !n.contains("_exps") && !n.ends_with("token_embd.weight") && !n.contains(".indexer.");
        let p0: usize = g.tensors.iter().filter(|(n, t)| t.dims.len() == 2 && n.starts_with("blk.0.") && uploaded(n)).map(|(_, t)| g.bytes(t).len()).sum();
        let all: usize = g.tensors.iter().filter(|(n, t)| t.dims.len() == 2 && uploaded(n)).map(|(_, t)| g.bytes(t).len()).sum();
        let ex = g.tensors.iter().filter(|(n, _)| n.contains("_exps")).map(|(_, t)| g.bytes(t).len() / N_EXPERT_GROUP).min().unwrap();
        let p1 = all - p0;
        GroupBudget { total: 2 * (p0.max(p1) + GROUP_SLOTS * ex + ex / 2), p0, p1, ex }
    }
    /// The expert slots of each part.
    fn slots(&self) -> [usize; 2] { [self.p0, self.p1].map(|plain| (self.total / 2 - plain) / self.ex) }
}

/// The slot counts of `cuda_grouped_chunks`, on the CPU: those of the stub test that shows its cases evict and restore
/// (`grouped_gpu_cases_evict_and_need_the_visit_record`), and clear of rounding.
#[test]
fn grouped_budget_fixes_the_slot_counts() {
    let path = std::env::temp_dir().join(format!("strata_group_budget_{}.gguf", std::process::id()));
    build_model(&path, false, true, N_EXPERT_GROUP);
    let g = Gguf::open(&path).unwrap();
    let b = GroupBudget::new(&g);
    assert_eq!(b.slots(), [52, 48]);
    for plain in [b.p0, b.p1] {
        let left = (b.total / 2 - plain) % b.ex;
        assert!((4096..b.ex - 4096).contains(&left), "{left} of {} bytes over a whole slot", b.ex);
    }
    drop(g);
    std::fs::remove_file(path).unwrap();
}

/// Prompt tokens whose range moves with each 512: the chunks visit different experts.
fn varied(len: usize) -> Vec<u32> {
    let mut seed = 11u32;
    (0..len).map(|i| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 16) % 24 + 9 * (i / 512) as u32) % N_VOCAB as u32
    }).collect()
}

/// What a child of `cuda_grouped_chunks` printed after its priming prompt: the replay's batches, pending slots, restored
/// slots and bytes, and what the two runs must share.
struct GroupRun { log: String, replay: Vec<usize>, evidence: Vec<String> }

/// The conditions without which comparing two runs would say nothing: full coverage by the path under test, no fallback,
/// one complete replay that restored slots, and every record of the comparison there once.
fn group_run(log: String, group: usize, len: usize, resident: bool) -> GroupRun {
    let what = format!("prerequisite, group {group}, {len} tokens, resident {resident}");
    let log = log.split_once("MEASURED\n").unwrap_or_else(|| panic!("{what}: the priming prompt did not finish\n{log}")).1.to_string();
    let count = |prefix: &str| log.lines().filter(|l| l.starts_with(prefix)).count();
    let head = len - 1;
    let full = |at: usize| (head - at).min(512 * group) / 512;
    // One record for each GPU part of every forward that kept full chunks resident, at its position.
    let mut records = 0;
    for at in (0..head).step_by(512 * group).filter(|&at| resident && full(at) > 0) {
        for card in 0..2 {
            let want = format!("DS_PREFILL_RESIDENT {at} layers 2 chunks {} card {card}: ", full(at));
            assert_eq!(count(&want), 1, "{what}: {want}\n{log}");
            records += 1;
        }
    }
    assert_eq!(count("DS_PREFILL_RESIDENT "), records, "{what}: records\n{log}");
    let chained = log.lines().filter(|l| l.starts_with("DS_PREFILL_CHAIN ") && l.ends_with(" 512 1")).count();
    assert_eq!((chained, count("DS_PREFILL_CHAIN ")), (head / 512 * 2, head / 512 * 2), "{what}: chain\n{log}");
    assert!(!log.contains("warning: ") && !log.contains("has no effect"), "{what}: a fallback\n{log}");
    // One replay of every chunk and layer, which moved slots and left none waiting.
    assert!(!log.contains("DS_LRU pool changed"), "{what}: pool changed\n{log}");
    assert_eq!(count("DS_LRU replayed "), 1, "{what}: replay\n{log}");
    let replay: Vec<usize> = log.lines().find(|l| l.starts_with("DS_LRU replayed ")).unwrap().split(' ').filter_map(|w| w.parse().ok()).take(4).collect();
    assert_eq!(replay[..2], [head.div_ceil(512) * 2, 0], "{what}: batches and pending\n{log}");
    assert!(replay[2] > 0, "{what}: nothing restored\n{log}");
    let hex = |s: &str| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit());
    let logits: Vec<&str> = log.lines().filter_map(|l| l.strip_prefix("LOGITS ")).collect();
    assert!(logits.len() == 1 && hex(logits[0]), "{what}: logits {logits:?}\n{log}");
    // Each forward prints one line a part: the groups of chunks, the last prompt token and the two decode steps.
    let steps: Vec<(usize, usize)> = log.lines().filter(|l| l.starts_with("cuda device ")).map(|l| {
        let (_, v) = l.split_once(" expert matrix hits ").unwrap_or_else(|| panic!("{what}: device record {l}"));
        let (hits, uploads) = v.split_once(" uploads ").unwrap_or_else(|| panic!("{what}: device record {l}"));
        (hits.parse().unwrap_or_else(|_| panic!("{what}: device record {l}")), uploads.parse().unwrap_or_else(|_| panic!("{what}: device record {l}")))
    }).collect();
    assert_eq!(steps.len(), 2 * (head.div_ceil(512 * group) + 3), "{what}: device records\n{log}");
    let mut evidence = vec![format!("logits {}", logits[0])];
    evidence.extend(steps.iter().enumerate().map(|(i, (hits, uploads))| format!("forward {} part {} hits {hits} uploads {uploads}", i / 2, i % 2)));
    GroupRun { log, replay, evidence }
}

#[test]
fn group_run_refuses_a_comparison_that_would_say_nothing() {
    let good = "DS_PREFILL_RESIDENT 9 of the priming\nMEASURED\nDS_PREFILL_CHAIN 0 0 512 1\nDS_PREFILL_CHAIN 0 1 512 1\nDS_PREFILL_CHAIN 512 0 512 1\nDS_PREFILL_CHAIN 512 1 512 1\n\
        DS_PREFILL_RESIDENT 0 layers 2 chunks 2 card 0: slots 99 99\nDS_PREFILL_RESIDENT 0 layers 2 chunks 2 card 1: slots 99 99\n\
        cuda device 0: weights 38 MiB, attention layers 1, expert matrix hits 6 uploads 5\ncuda device 0: weights 37 MiB, attention layers 1, expert matrix hits 4 uploads 3\n\
        DS_LRU replayed 4 batches pending 0 restored 93 bytes 7 ms 1.0\n".to_string()
        + &"cuda device 0: weights 38 MiB, attention layers 1, expert matrix hits 2 uploads 1\n".repeat(6) + "LOGITS 0123456789abcdef\n";
    let run = |log: String, resident| std::panic::catch_unwind(|| group_run(log, 2, 1025, resident));
    let ok = run(good.clone(), true).ok().unwrap();
    assert_eq!((ok.replay, ok.evidence.len()), (vec![4, 0, 93, 7], 1 + 8));
    assert_eq!(ok.evidence[1..3], ["forward 0 part 0 hits 6 uploads 5", "forward 0 part 1 hits 4 uploads 3"]);
    let host = good.lines().filter(|l| !l.starts_with("DS_PREFILL_RESIDENT 0")).map(|l| format!("{l}\n")).collect::<String>();
    assert!(run(host, false).is_ok());
    for (was, is) in [("MEASURED\n", ""), ("DS_LRU replayed 4 batches pending 0 restored 93 bytes 7 ms 1.0\n", ""),
            ("LOGITS 0123456789abcdef\n", ""), ("LOGITS 0123456789abcdef", "LOGITS 0123456789abcdeg"), ("LOGITS ", "LOGITS 0123456789abcdef\nLOGITS "),
            ("cuda device 0: weights 37 MiB, attention layers 1, expert matrix hits 4 uploads 3\n", ""), ("hits 4 uploads 3", "hits 4 uploads"),
            ("DS_LRU replayed", "DS_LRU pool changed\nDS_LRU replayed"), ("replayed 4", "replayed 2"), ("pending 0", "pending 3"), ("restored 93", "restored 0"),
            ("card 1", "card 0"), ("DS_PREFILL_RESIDENT 0 layers 2 chunks 2 card 1: slots 99 99\n", ""), ("chunks 2", "chunks 1"), ("DS_PREFILL_CHAIN 512 1 512 1", "DS_PREFILL_CHAIN 512 1 512 0"),
            ("LOGITS", "warning: DeepSeek prefill left the GPUs\nLOGITS"), ("LOGITS", "note: STRATA_DS_PREFILL_RESIDENT=1 has no effect here\nLOGITS")] {
        let bad = good.replace(was, is);
        assert!(bad != good && run(bad, true).is_err(), "accepted: {was:?} as {is:?}");
    }
    assert!(run(good, false).is_err(), "resident records in the host run");
}

/// The process of one run (`group_log`): a priming prompt, then the measured one with two decode steps.
fn group_child(case: &str) {
    let (len, path) = case.split_once(',').unwrap();
    let g = Gguf::open(std::path::Path::new(path)).unwrap();
    let b = GroupBudget::new(&g);
    set("STRATA_DS_ROOM_GB", Some(&format!("{}", (b.p0 + 4096) as f64 / 1e9)));
    set("STRATA_DS_GPU_EXPERTS", Some(&format!("{}", b.total as f64 / 1e9)));
    let mut m = DsModel::new(&g).unwrap();
    assert_eq!(m.attn_cards(), [0, 1]);
    m.prefill(&varied(300));
    m.reset();
    assert_eq!(mat::dev_info().unwrap().1, b.slots().iter().sum::<usize>(), "the priming prompt must fill both parts");
    eprintln!("MEASURED");
    let mut logits = m.prefill(&varied(len.parse().unwrap()));
    logits.extend(m.step(17));
    logits.extend(m.step(5));
    drop(m);
    mat::dev_free();
    assert!(logits.iter().all(|v| v.is_finite()));
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>().hash(&mut h);
    eprintln!("LOGITS {:016x}", h.finish());
}

/// What one run in a process of its own printed: `test` calls `group_child` when DS_GROUP_CHILD is set.
fn group_log(test: &str, path: &std::path::Path, group: usize, len: usize, resident: bool) -> String {
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--ignored", "--nocapture"])
        .env("DS_GROUP_CHILD", format!("{len},{}", path.display())).env("STRATA_DS_GPU", "1").env("STRATA_DS_BACKEND", "cuda")
        .env("STRATA_DS_DEVICES", "0,0").env("STRATA_DS_CHUNK", "512").env("STRATA_DS_PROF", "1")
        .env("STRATA_DS_CPU_SHARE", "0").env("STRATA_DS_PREFILL_GROUP", group.to_string())
        .env("STRATA_DS_PREFILL_CHAIN", "1").env("STRATA_DS_PREFILL_RESIDENT", if resident { "1" } else { "0" })
        .env_remove("STRATA_DS_CPU_ATTN").env_remove("STRATA_MLA_SIMT").env_remove("STRATA_DS_DUMP").env_remove("STRATA_DUMP").env_remove("STRATA_DS_TRACE")
        .output().unwrap();
    let log = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "prerequisite, group {group}, {len} tokens, resident {resident}: the run failed\n{log}");
    log
}

/// Grouped prefill with the residuals resident (`STRATA_DS_PREFILL_GROUP` 2, 4 and 8) on GPU 0 opened as two parts,
/// against the same schedule on the host path. A priming prompt fills both parts' expert slots first: a pool with room
/// makes the prompt fall back to one chunk at a time. Each case runs in its own process.
#[test]
#[ignore = "requires CUDA and compiles two variants of the kernels"]
fn cuda_grouped_chunks() {
    let _lock = common::gpu_lock();
    if let Ok(case) = std::env::var("DS_GROUP_CHILD") { return group_child(&case); }
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("ds_group_{}.gguf", std::process::id()));
    build_model(&path, false, true, N_EXPERT_GROUP);
    let child = |group: usize, len: usize, resident: bool| group_run(group_log("cuda_grouped_chunks", &path, group, len, resident), group, len, resident);
    // (group, prompt tokens). Full chunks only, so every visit record comes from the resident path; then with a short last
    // chunk: in a group of its own, beside one full chunk, beside three, and after a group of eight.
    for (group, len) in [(2, 1025), (4, 2049), (8, 4097), (2, 1300), (2, 1700), (4, 1700), (8, 4300)] {
        let (host, resident) = (child(group, len, false), child(group, len, true));
        eprintln!("group {group}, {len} tokens: prerequisites hold on both sides, replay {:?} and {:?}", host.replay, resident.replay);
        assert_eq!(resident.evidence, host.evidence, "group {group}, {len} tokens\n{}", resident.log);
        assert_eq!(resident.replay, host.replay, "group {group}, {len} tokens\nthe replays differ");
        eprintln!("group {group}, {len} tokens: resident matches the host path");
    }
    std::fs::remove_file(path).unwrap();
}
