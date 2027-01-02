//! NemoChonk's prompt path on the card (`STRATA_NEMO_FAST=1` on Vulkan: streams, attention and expert choice of a chunk
//! stay there) against the host, on synthetic GGUFs built in memory: 4 blocks (recurrent + dense FFN, attention + MoE,
//! recurrent + MoE with q and k of norm about 1e-3, attention + MoE), 16 query heads on one K/V head, the indexer's real
//! shape (4 heads of 128, top-k 2048), F32 or IQ2_XXS routed experts.
//! Its own test binary: it opens the process-wide GPU path and switches variables between runs. The first test runs
//! itself again in child processes with a VRAM budget that leaves most routed experts out (`NEMO_TEST_STAGED`): from the
//! mapped file, with `--arena`, where the prompt borrows the expert cache, and with `--arena` on a device that binds no
//! memory in portions, where nothing is lent.
//! The tests set process-wide environment variables and share the GPU path: they take turns (`ENV_LOCK`).
#[path = "common/nemo_lora.rs"]
mod nemo_lora;
mod common;
use rusting_strata::gguf::Gguf;
use rusting_strata::nemochonk::forward::NemoModel;
use rusting_strata::quant::GgmlType;
use nemo_lora::write_lora;
use std::collections::HashMap;
use std::io::Write;

const N: usize = 256;
const VOCAB: usize = 96;
/// Recurrent layers: heads, state width, value width (the shapes the loader insists on).
const NH_GDP: usize = 2;
const DK: usize = 128;
const DV: usize = 64;
/// Attention: query heads of `HD` on one K/V head; indexer heads of `ID`, top-k.
const NH: usize = 16;
const HD: usize = 64;
const IH: usize = 4;
const ID: usize = 128;
const TOP: usize = 2048;
/// Experts, used a token, expert width, latent width; the dense FFN width.
const NE: usize = 8;
const NUSED: usize = 2;
const NFE: usize = 128;
const LAT: usize = 64;
const NF: usize = 512;

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

/// The routed experts' weight type of the synthetic models.
#[derive(Clone, Copy, PartialEq)]
enum Exps {
    F32,
    Iq2Xxs,
    Mxfp4,
    /// The first MoE layer IQ2_XXS, the later ones F32: files mix types from layer to layer.
    Mixed,
    /// F32 experts, and the dense matrices BF16 on an FP8 grid, as the original weights have them.
    DenseFp8,
    /// F32 experts, and the dense matrices BF16 off any FP8 grid, as the published weights have them.
    DenseBf16,
    /// `DenseBf16` with the matrices `STRATA_NEMO_FP8` = this rounds rounded already.
    DenseRounded(u8),
    /// F32 experts, the dense matrices BF16, and those that write the block outputs (`output_type`) of the first type in blocks 0 and 1, of the second in the rest.
    Outputs([GgmlType; 2]),
}

/// The type `Exps::Outputs` gives the matrix `name`, if it writes a block output.
fn output_type(name: &str, types: [GgmlType; 2]) -> Option<GgmlType> {
    let (il, part) = name.strip_prefix("blk.")?.split_once('.')?;
    matches!(part, "attn_output.weight" | "ffn_down.weight" | "ffn_down_shexp.weight" | "ffn_latent_up.weight").then(|| types[(il.parse::<usize>().unwrap() > 1) as usize])
}

/// Bytes of a block output's matrix: `vals` in BF16 or Q8_0, or in Q6_K random codes with scales that give values of their size.
fn outputs(ty: GgmlType, vals: &[f32]) -> Vec<u8> {
    let size = vals.iter().fold(0f32, |m, v| m.max(v.abs()));
    match ty {
        GgmlType::BF16 => vals.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect(),
        GgmlType::Q8_0 => vals.chunks_exact(32).flat_map(|b| half::f16::from_f32(size / 127.0).to_le_bytes().into_iter().chain(b.iter().map(|v| (v / size * 127.0) as i8 as u8)).collect::<Vec<_>>()).collect(),
        // 256 values in 128 low nibbles and 64 pairs of bits, 16 scales, an f16 scale.
        GgmlType::Q6K => vals.chunks_exact(256).flat_map(|b| b.iter().take(192).map(|v| (v.to_bits() >> 9) as u8).chain([32u8; 16]).chain(half::f16::from_f32(size / 1024.0).to_le_bytes()).collect::<Vec<_>>()).collect(),
        _ => unreachable!(),
    }
}

/// The matrices `STRATA_NEMO_FP8` = `level` rounds, of these models (blocks 0 and 2 are recurrent).
fn rounds_fp8(name: &str, level: u8) -> bool {
    let recurrent = ["blk.0.attn_", "blk.2.attn_"].iter().any(|p| name.starts_with(p)) || name == "output.weight";
    let is = |of: &[&str]| of.iter().any(|n| name.ends_with(&format!(".{n}.weight")));
    if recurrent { level >= 2 } else { level >= 1 && is(&["attn_q", "attn_k", "attn_v", "attn_output", "attn_q_b", "ffn_up_shexp", "ffn_down_shexp", "ffn_up", "ffn_down"]) && !name.contains("indexer.attn_k") }
}

/// The GGUF, all tensors F32.
fn build(path: &std::path::Path) { build_impl(path, 7, Exps::F32, NE, NUSED, LAT, NFE, false) }

/// BF16 bytes of `vals`, each block of 32 rounded to E4M3 values times one power of two (what `repack_fp8` takes).
fn bf16_on_fp8_grid(vals: &[f32]) -> Vec<u8> {
    vals.chunks(32).flat_map(|b| {
        let d = (b.iter().fold(1e-20f32, |m, v| m.max(v.abs())) / 448.0).log2().ceil().exp2();
        b.iter().flat_map(move |v| {
            let step = ((v / d).abs().max(1.0 / 64.0).log2().floor() - 3.0).exp2();
            half::bf16::from_f32((v / d / step).round() * step * d).to_le_bytes()
        }).collect::<Vec<_>>()
    }).collect()
}

/// `build` with an MTP head behind the last block.
fn build_mtp(path: &std::path::Path) { build_impl(path, 7, Exps::F32, NE, NUSED, LAT, NFE, true) }


/// IQ2_XXS routed experts with the real NemoChonk shapes: latent 768, expert width 1024, 12 experts, 10 picks.
fn build_iq2xxs_wide(path: &std::path::Path, exps: Exps) { build_impl(path, 7, exps, 12, 10, 768, 1024, false) }

/// IQ2_XXS bytes of `vals`: per 256-value block the f16 scale from the values' RMS, then 64 random bytes (grid
/// indexes, sign bits and per-sub-block scales; every grid point is finite).
fn iq2xxs(vals: &[f32]) -> Vec<u8> {
    let rms = (vals.iter().map(|v| v * v).sum::<f32>() / vals.len() as f32).sqrt().max(1e-2);
    let d = half::f16::from_f32(rms / 32.0).to_le_bytes();
    let mut s = 0x9e3779b97f4a7c15u64;
    (0..vals.len() / 256).flat_map(|_| {
        let mut b = [0u8; 66];
        b[0..2].copy_from_slice(&d);
        for x in &mut b[2..] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; *x = s as u8; }
        b
    }).collect()
}

/// MXFP4 bytes of `vals`: per 32-value block the E8M0 exponent `e`, then 16 bytes with the codes of values j (low half)
/// and j + 16 (high half), signs in bit 3, of the E2M1 grid times 2^(e - 127).
fn mxfp4(vals: &[f32]) -> Vec<u8> {
    let grid = [0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    vals.chunks_exact(32).flat_map(|blk| {
        let max = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let e = (max / 6.0).log2().ceil().max(-126.0) as i32 + 127;
        let code = |v: f32| {
            let a = v.abs() / 2f32.powi(e - 127);
            (0..8).min_by(|&i, &j| (grid[i] - a).abs().total_cmp(&(grid[j] - a).abs())).unwrap() as u8 | (v < 0.0) as u8 * 8
        };
        std::iter::once(e as u8).chain((0..16).map(move |j| code(blk[j]) | code(blk[j + 16]) << 4)).collect::<Vec<u8>>()
    }).collect()
}

#[allow(clippy::too_many_arguments)]
fn build_impl(path: &std::path::Path, seed0: u64, exps: Exps, ne: usize, nused: usize, lat: usize, nfe: usize, mtp: bool) {
    build_with(path, seed0, exps, ne, nused, lat, nfe, mtp, false, &HashMap::new())
}

/// `v` on the FP8 grid: a sign, three bits after the leading one, and a power of two for the whole matrix (`size` is its largest value).
fn on_grid(v: f32, size: f32) -> f32 { ((v / size).abs() * 8.0).floor().min(7.0).mul_add(0.125, 1.0).copysign(v) * 2f32.powi(size.log2().floor() as i32 - 1) }

/// `build_impl` with the dense matrices of `grid` in BF16 on the FP8 grid, as the real file has them (`repack_fp8`), and with `add` added to
/// the matrices it names, which are F32 then.
#[allow(clippy::too_many_arguments)]
fn build_with(path: &std::path::Path, seed0: u64, exps: Exps, ne: usize, nused: usize, lat: usize, nfe: usize, mtp: bool, grid: bool, add: &HashMap<String, Vec<f32>>) {
    build_wide(path, N, seed0, exps, ne, nused, lat, nfe, mtp, grid, add)
}

/// `build_with`, the embedding `width` wide.
#[allow(clippy::too_many_arguments)]
fn build_wide(path: &std::path::Path, width: usize, seed0: u64, exps: Exps, ne: usize, nused: usize, lat: usize, nfe: usize, mtp: bool, grid: bool, add: &HashMap<String, Vec<f32>>) {
    // Wider: FFN inputs that the kernels by column take, and whole blocks of a K format a row for the recurrent layers' output.
    let (nf, heads) = if width == N { (NF, NH_GDP) } else { (4096, 4) };
    let (mut kv, mut n_kv) = (Vec::new(), 0u64);
    let mut key = |buf: &mut Vec<u8>, k: &str, ty: u32| { write_str(buf, &format!("nemochonk.{k}")); buf.extend_from_slice(&ty.to_le_bytes()); n_kv += 1; };
    write_str(&mut kv, "general.architecture");
    kv.extend_from_slice(&8u32.to_le_bytes());
    write_str(&mut kv, "nemochonk");
    let mut n_kv0 = 1u64;
    for (k, v) in [("block_count", 4u32), ("context_length", 32768), ("embedding_length", width as u32), ("attention.head_count", NH as u32),
                   ("attention.key_length", HD as u32), ("expert_count", ne as u32), ("expert_used_count", nused as u32),
                   ("expert_shared_count", 1), ("expert_gating_func", 2), ("expert_weights_norm", 1), ("moe_latent_size", lat as u32),
                   ("attention.indexer.head_count", IH as u32), ("attention.indexer.key_length", ID as u32), ("attention.indexer.top_k", TOP as u32),
                   ("ssm.group_count", heads as u32), ("ssm.state_size", DK as u32), ("ssm.inner_size", (heads * DV) as u32),
                   ("ssm.conv_kernel", 4), ("ssm.time_step_rank", heads as u32), ("hyper_connection.count", 3)] {
        key(&mut kv, k, 4);
        kv.extend_from_slice(&v.to_le_bytes());
    }
    for (k, v) in [("attention.layer_norm_rms_epsilon", 1e-5f32), ("attention.layer_norm_epsilon", 1e-6), ("expert_weights_scale", 2.5)] {
        key(&mut kv, k, 6);
        kv.extend_from_slice(&v.to_le_bytes());
    }
    for (k, v) in [("attention.head_count_kv", [0u32, 1, 0, 1]), ("feed_forward_length", [nf as u32, 0, 0, 0]), ("expert_feed_forward_length", [0, nfe as u32, nfe as u32, nfe as u32])] {
        key(&mut kv, k, 9);
        kv.extend_from_slice(&4u32.to_le_bytes());
        kv.extend_from_slice(&4u64.to_le_bytes());
        for x in v { kv.extend_from_slice(&x.to_le_bytes()); }
    }
    key(&mut kv, "router_bias_space", 8);
    write_str(&mut kv, "score");
    n_kv0 += n_kv;

    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let mut seed = seed0;
    // Uniform values of `scale` around `bias`.
    let mut t = |name: String, dims: &[usize], scale: f32, bias: f32| {
        let len: usize = dims.iter().product();
        let vals = (0..len).map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            bias + scale * ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0)
        }).collect();
        tensors.push((name, dims.iter().map(|&d| d as u64).collect(), vals));
    };
    let w = |fan_in: usize| 1.7 / (fan_in as f32).sqrt();
    t("token_embd.weight".into(), &[width, VOCAB], 1.0, 0.0);
    t("output_norm.weight".into(), &[width], 0.1, 1.0);
    t("output.weight".into(), &[width, VOCAB], w(width), 0.0);
    t("hc_head_read.weight".into(), &[3], 1.0, 0.0);
    // Block 4 is the MTP head: an attention layer and a MoE FFN without stream weights.
    for il in 0..if mtp { 5 } else { 4 } {
        let b = |n: &str| format!("blk.{il}.{n}");
        let (head, il) = (il == 4, if il == 4 { 3 } else { il });
        if head {
            t(b("nextn.eh_proj.weight"), &[2 * width, width], w(2 * width), 0.0);
            for n in ["enorm", "hnorm", "shared_head_norm"] { t(b(&format!("nextn.{n}.weight")), &[width], 0.1, 1.0); }
        }
        t(b("attn_norm.weight"), &[width], 0.1, 1.0);
        t(b("ffn_norm.weight"), &[width], 0.1, 1.0);
        for site in if head { &[][..] } else { &["attn", "ffn"][..] } {
            t(b(&format!("hc_{site}_read.weight")), &[3], 1.0, 0.0);
            t(b(&format!("hc_{site}_write.weight")), &[3], 1.0, 0.0);
            t(b(&format!("hc_{site}_mix.weight")), &[3, 3], 0.5, 0.3);
        }
        if il % 2 == 0 {
            // Block 2's q and k projections are so small that the conv's q and k have a norm of about 1e-3.
            let qk = if il == 2 { 1e-5 } else { w(width) };
            let ch = heads * (DK + 3 * (DK + DV));
            t(b("attn_q.weight"), &[width, heads * DK], qk, 0.0);
            t(b("attn_k.weight"), &[width, 3 * heads * DK], qk, 0.0);
            t(b("attn_v.weight"), &[width, 3 * heads * DV], w(width), 0.0);
            t(b("attn_gate.weight"), &[width, heads * DV], w(width), 0.0);
            t(b("attn_output.weight"), &[heads * DV, width], w(heads * DV), 0.0);
            t(b("ssm_alpha.weight"), &[width, heads], w(width), 0.0);
            t(b("ssm_beta.weight"), &[width, 3 * heads], w(width), 0.0);
            t(b("ssm_conv1d.weight"), &[4, ch], 0.5, 0.0);
            t(b("ssm_a.weight"), &[heads], 0.3, -1.0);
            t(b("ssm_dt.bias"), &[heads], 0.5, -2.0);
            t(b("ssm_norm.weight"), &[heads * DV], 0.1, 1.0);
        } else {
            t(b("attn_q.weight"), &[width, NH * HD], w(width), 0.0);
            t(b("attn_k.weight"), &[width, HD], w(width), 0.0);
            t(b("attn_v.weight"), &[width, HD], w(width), 0.0);
            t(b("attn_output.weight"), &[NH * HD, width], w(NH * HD), 0.0);
            t(b("indexer.attn_k.weight"), &[width, ID], w(width), 0.0);
            t(b("indexer.attn_q_b.weight"), &[width, IH * ID], w(width), 0.0);
            t(b("indexer.proj.weight"), &[width, IH], w(width), 0.0);
            t(b("indexer.q_norm.weight"), &[width], 0.1, 1.0);
            t(b("indexer.q_norm.bias"), &[width], 0.1, 0.0);
            t(b("indexer.k_norm.weight"), &[ID], 0.1, 1.0);
            t(b("indexer.k_norm.bias"), &[ID], 0.1, 0.0);
        }
        if il == 0 {
            t(b("ffn_up.weight"), &[width, nf], w(width), 0.0);
            t(b("ffn_down.weight"), &[nf, width], w(nf), 0.0);
        } else {
            if !head { t(b("hc_moe_read.weight"), &[3], 1.0, 0.0); }
            t(b("ffn_pre_exp_norm.weight"), &[width], 0.1, 1.0);
            t(b("ffn_gate_inp.weight"), &[width, ne], 3.0 * w(width), 0.0);
            t(b("exp_probs_b.bias"), &[ne], 0.05, 0.0);
            t(b("ffn_latent_down.weight"), &[width, lat], w(width), 0.0);
            t(b("ffn_latent_up.weight"), &[lat, width], w(lat), 0.0);
            t(b("ffn_routed_norm.weight"), &[lat], 0.1, 1.0);
            t(b("ffn_up_exps.weight"), &[lat, nfe, ne], w(lat), 0.0);
            t(b("ffn_down_exps.weight"), &[nfe, lat, ne], w(nfe), 0.0);
            t(b("ffn_up_shexp.weight"), &[width, nfe], w(width), 0.0);
            t(b("ffn_down_shexp.weight"), &[nfe, width], w(nfe), 0.0);
        }
    }
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&n_kv0.to_le_bytes());
    hdr.extend_from_slice(&kv);
    let mut data = Vec::new();
    for (name, dims, vals) in &tensors {
        data.resize(data.len().next_multiple_of(32), 0);
        write_str(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend_from_slice(&d.to_le_bytes()); }
        let (ty, raw): (u32, Vec<u8>) = if (exps == Exps::Iq2Xxs || exps == Exps::Mixed && name.starts_with("blk.1.")) && name.contains("_exps") {
            (16, iq2xxs(vals))
        } else if exps == Exps::Mxfp4 && name.contains("_exps") {
            (39, mxfp4(vals))
        } else if let Exps::Outputs(types) = exps && let Some(ty) = output_type(name, types) {
            (match ty { GgmlType::BF16 => 30, GgmlType::Q8_0 => 8, _ => 14 }, outputs(ty, vals))
        } else if matches!(exps, Exps::Outputs(_)) && dims.len() == 2 && dims[0] % 32 == 0 {
            (30, vals.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect())
        } else if matches!(exps, Exps::DenseFp8 | Exps::DenseBf16 | Exps::DenseRounded(_)) && dims.len() == 2 && dims[0] % 32 == 0 && name != "token_embd.weight" {
            let raw: Vec<u8> = vals.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect();
            (30, match exps {
                Exps::DenseFp8 => bf16_on_fp8_grid(vals),
                Exps::DenseRounded(level) if rounds_fp8(name, level) => {
                    let (mut q, mut v) = (vec![0u8; raw.len() / 64 * 33], vec![0f32; vals.len()]);
                    assert!(rusting_strata::quant::bf16_blocks_to_mxfp8_rounded(&raw, &mut q));
                    rusting_strata::quant::dequant_row(rusting_strata::quant::GgmlType::MXFP8, &q, &mut v);
                    v.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect()
                }
                _ => raw,
            })
        } else if grid && is_target(name, dims) {
            let size = vals.iter().fold(0f32, |m, v| m.max(v.abs()));
            let vals = vals.iter().map(|&v| on_grid(v, size));
            match add.get(name) {
                Some(d) => (0, vals.zip(d).flat_map(|(v, d)| (v + d).to_le_bytes()).collect()),
                None => (30, vals.flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect()),
            }
        } else if let Some(d) = add.get(name) {
            (0, vals.iter().zip(d).flat_map(|(v, d)| (v + d).to_le_bytes()).collect())
        } else {
            (0, vals.iter().flat_map(|v| v.to_le_bytes()).collect())
        };
        hdr.extend_from_slice(&ty.to_le_bytes());
        hdr.extend_from_slice(&(data.len() as u64).to_le_bytes());
        data.extend_from_slice(&raw);
    }
    hdr.resize(hdr.len().next_multiple_of(32), 0);
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&data).unwrap();
}

/// The tests set process-wide environment variables: run them one at a time.
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn toks(n: usize, seed: usize) -> Vec<u32> { (0..n).map(|i| ((i * 37 + seed * 11 + i / 7) % VOCAB) as u32).collect() }

/// The logits after each step of one session: a prompt of 18000 tokens in chunks of 2100 (from the eighth chunk on, at
/// p0 14700, the indexer scores of a chunk no longer fit one 128 MB block, so they go in two), a continuation of 60, two
/// decode tokens, a continuation of 100 without a reset (the chat case: the decode tokens' rows go up with the chunk's)
/// and one more token; then a reset, a prompt of 2000 (within the top-k: the plain causal attention, which keeps no rows
/// on the card, so the card's rows of the session before must not count) and a continuation of 100 across the top-k (the
/// indexer path, which puts all the rows up). Then two models side by side: the first's continuation must read its own
/// rows on the card, not the second's; then two decode tokens over the rows there.
fn session(g: &Gguf, m: &mut NemoModel) -> Vec<Vec<f32>> {
    // SAFETY: this binary's only test; nothing else reads the environment meanwhile.
    unsafe { std::env::set_var("STRATA_NEMO_CHUNK", "2100") };
    m.reset();
    let mut out = vec![m.prefill(&toks(18000, 1)).unwrap(), m.prefill(&toks(60, 2)).unwrap()];
    out.push(m.step(5).unwrap());
    out.push(m.step(9).unwrap());
    out.push(m.prefill(&toks(100, 8)).unwrap());
    out.push(m.step(3).unwrap());
    m.reset();
    out.push(m.prefill(&toks(2000, 3)).unwrap());
    out.push(m.prefill(&toks(100, 4)).unwrap());
    m.reset();
    out.push(m.prefill(&toks(2300, 5)).unwrap());
    let mut other = NemoModel::new(g).unwrap();
    out.push(other.prefill(&toks(2300, 6)).unwrap());
    out.push(m.prefill(&toks(100, 7)).unwrap());
    out.push(m.step(11).unwrap());
    out.push(m.step(12).unwrap());
    out
}

#[test]
fn gpu_prompt_path_matches_host() {
    let _env = fresh();
    // `NEMO_TEST_BACKEND=hip` or `cuda` runs the same comparison there; CUDA without the arena modes: it does not lend the expert cache.
    let bk = backend_name();
    if !backend_open() { return; }
    // SAFETY: this binary's tests take ENV_LOCK; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", bk);
        std::env::set_var("STRATA_NEMO_FAST", "1");
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_nemochonk.gguf");
    build(&path);
    let mode = std::env::var("NEMO_TEST_STAGED").ok();
    // First, in processes of their own: this one's expert cache takes the card's free memory once it is open.
    if mode.is_none() {
        for mode in ["1", "arena", "unbound", "pinned"] {
            if bk == "cuda" && mode != "1" || bk != "hip" && mode == "pinned" { continue; }
            let mut c = std::process::Command::new(std::env::current_exe().unwrap());
            c.args(["--exact", "gpu_prompt_path_matches_host", "--nocapture"]).env("NEMO_TEST_STAGED", mode).env("STRATA_NEMO_CPUMIN", "24");
            if mode == "pinned" { c.env("STRATA_MLOCK_EXPERTS", "1").env("STRATA_NEMO_CHECK", "1"); }
            let out = c.output().unwrap();
            let err = String::from_utf8_lossy(&out.stderr);
            eprintln!("{err}");
            assert!(out.status.success() && err.contains("staged experts of on-card chunks"), "the run with staged experts ({mode}) failed");
            // `STRATA_NEMO_CHECK`: no weight the prompt read from the staging differs from the file.
            let checks: Vec<&str> = err.lines().filter(|l| l.starts_with("CHECK lent")).collect();
            assert!(checks.is_empty() != (mode == "pinned") && checks.iter().all(|l| l.contains(", 0 of ")), "{mode}: {checks:?}");
        }
    }
    // `arena`: the arena, the prompt borrowing the expert cache; `unbound`: the arena on a device that binds no memory in
    // portions, which lends nothing; `pinned` (HIP): no arena, the prompt borrowing the cache for copies from the registered pages of the
    // file; `1`: no arena. Without a loan the staged experts go through the slots.
    let (staged, unbound) = (mode.is_some(), mode.as_deref() == Some("unbound"));
    let (with_arena, lends) = (unbound || mode.as_deref() == Some("arena"), matches!(mode.as_deref(), Some("arena" | "pinned")));
    rusting_strata::vulkan::NO_PORTIONS.store(unbound, std::sync::atomic::Ordering::Relaxed);
    let open = |p: &std::path::Path, arena: bool| Gguf::open_with_moe_options(p,
        rusting_strata::gguf::MoeOptions { arena, ..Default::default() }).unwrap();
    let g = open(&path, with_arena);
    if staged {
        // The plain weights and about a quarter of the routed experts fit the budget; the rest are staged.
        let (mut plain, mut exps) = (0usize, 0usize);
        for t in g.tensors.values() { if t.name.contains("_exps") { exps += g.bytes(t).len() } else { plain += g.bytes(t).len() } }
        // SAFETY: before the GPU path opens; this binary has no other test.
        unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 4) as f64 / 1e9)) };
    }
    let mut m = NemoModel::new(&g).unwrap();
    let gpu = session(&g, &mut m);
    let (slots, cpu) = rusting_strata::nemochonk::forward::dev_chunk_staged();
    eprintln!("staged experts of on-card chunks: {slots} through the slots, {cpu} on the CPU");
    let lent = rusting_strata::nemochonk::forward::dev_chunk_lent();
    eprintln!("MoE layers of on-card chunks from the borrowed expert cache: {lent}");
    if lends { assert!(lent > 0 && slots == 0 && cpu == 0, "borrowed: {lent} layers, {slots} experts through the slots, {cpu} on the CPU"); }
    else if staged { assert!(slots > 0 && cpu > 0 && lent == 0, "staged experts: {slots} through the slots, {cpu} on the CPU, {lent} layers borrowed"); }
    // A stage that fell back to the CPU would make the comparison host against host.
    let fell = rusting_strata::nemochonk::forward::cpu_fallbacks();
    assert!(fell.is_empty(), "the GPU session ran {fell:?} on the CPU");
    unsafe { std::env::remove_var("STRATA_NEMO_FAST") };
    // The prompt chunks ran with their rows on the card, and past the top-k their attention layers kept the queries and the
    // output there.
    let (chunks, kept) = (rusting_strata::nemochonk::forward::dev_chunks(), rusting_strata::nemochonk::forward::dev_attn_kept());
    assert!(chunks >= 14 && kept >= 2 * 9, "{chunks} prompt chunks ran on the card, {kept} of their attention layers stayed there");
    let fell = rusting_strata::nemochonk::forward::dev_chunk_fallbacks();
    assert!(fell.is_empty(), "the on-card chunks ran {fell:?} through the host");
    const HOST: [&str; 3] = ["STRATA_NEMO_NOGDPCHUNK", "STRATA_NEMO_NOGPUATT", "STRATA_NEMO_NOFUSE"];
    for v in HOST { unsafe { std::env::set_var(v, "1") } }
    let host = session(&g, &mut m);
    for v in HOST { unsafe { std::env::remove_var(v) } }
    for (i, (a, b)) in gpu.iter().zip(&host).enumerate() {
        assert!(a.len() == VOCAB && a.iter().all(|x| x.is_finite()), "step {i}: logits {a:?}");
        let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
        let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("step {i}: max diff {max:.4} of a logit range {range:.3}");
        assert!(max <= 0.002 * range, "step {i}: GPU prompt path and host differ by {max} (range {range})");
    }
    drop(m);
    drop(g);
    let _ = std::fs::remove_dir_all(&dir);
}


fn backend_name() -> &'static str {
    match std::env::var("NEMO_TEST_BACKEND").as_deref() {
        Ok("hip") => "hip",
        Ok("cuda") => "cuda",
        _ => "vulkan",
    }
}

/// The backend of the tests that need the card's prompt path: `backend_name`, Vulkan for CUDA, which has none. None where it does not open.
fn card() -> Option<&'static str> {
    let bk = if backend_name() == "hip" { "hip" } else { "vulkan" };
    if let Err(e) = rusting_strata::backend::open(Some(bk), 0) { eprintln!("SKIP: {bk}: {e:#}"); return None; }
    Some(bk)
}

fn backend_open() -> bool {
    let bk = backend_name();
    if let Err(e) = rusting_strata::backend::open(Some(bk), 0) { eprintln!("SKIP: {bk}: {e:#}"); return false; }
    true
}

/// The tests of this file one at a time, each on a device opened anew: scratch an earlier one grew, or the margin one left as it
/// panicked, would decide what fits.
fn fresh() -> std::sync::MutexGuard<'static, ()> {
    let env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    rusting_strata::deepseek::mat::dev_free();
    rusting_strata::deepseek::mat::dev_set_margin(&[0]);
    env
}

/// The prompt path on the card with IQ2_XXS routed experts against the host: the wide shapes (latent 768, expert
/// width 1024, 12 experts, 10 picks) and a 2176-token prompt in chunks of 1024 (10240 pairs a chunk, so more than one
/// unit), once with every expert resident and once with a budget that keeps a quarter of them in VRAM and streams the
/// rest through the staging slots; also with the arena, whose prompt borrows the expert cache, and with experts
/// that are larger from the second MoE layer on (`Exps::Mixed`). Each mode runs in a child process: the expert budget is fixed when the GPU path
/// opens.
#[test]
fn iq2xxs_prompt_path_matches_host() {
    if std::env::var_os("NEMO_TEST_IQ2XXS").is_none() {
        if !backend_open() { return; }
        // The expert cache of the tests before holds the card's free memory; the runs below need some of it, and the tests after
        // must not take it meanwhile.
        let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        rusting_strata::deepseek::mat::dev_free();
        for mode in ["all", "staged", "arena", "mixed"] {
            if backend_name() == "cuda" && matches!(mode, "arena" | "mixed") { continue; }  // CUDA lends no expert cache
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "iq2xxs_prompt_path_matches_host", "--nocapture"])
                .env("NEMO_TEST_IQ2XXS", mode).env("NEMO_TEST_BACKEND", backend_name()).output().unwrap();
            let err = String::from_utf8_lossy(&out.stderr);
            eprintln!("{err}");
            assert!(out.status.success() && err.contains("IQ2XXS"), "the IQ2XXS run ({mode}) failed");
        }
        return;
    }
    let _env = fresh();
    if !backend_open() { return; }
    let mode = std::env::var("NEMO_TEST_IQ2XXS").unwrap();
    let staged = mode != "all";
    let lends = matches!(mode.as_str(), "arena" | "mixed");
    let bk = backend_name();
    // SAFETY: this child runs only this test; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", bk);
        std::env::set_var("STRATA_NEMO_CHUNK", "1024");
        std::env::set_var("STRATA_NEMO_CPUMIN", "0");
        std::env::set_var("STRATA_NEMO_FAST", "1");
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_iq2xxs_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_iq2xxs.gguf");
    build_iq2xxs_wide(&path, if mode == "mixed" { Exps::Mixed } else { Exps::Iq2Xxs });
    let g = Gguf::open_with_moe_options(&path, rusting_strata::gguf::MoeOptions { arena: lends, ..Default::default() }).unwrap();
    assert_eq!(g.tensors["blk.1.ffn_up_exps.weight"].ty, 16, "the experts are stored IQ2_XXS");
    if staged {
        let (mut plain, mut exps) = (0usize, 0usize);
        for t in g.tensors.values() { if t.name.contains("_exps") { exps += g.bytes(t).len() } else { plain += g.bytes(t).len() } }
        eprintln!("IQ2XXS wide: plain {plain} bytes, experts {exps} bytes; budget {}", plain + exps / 4);
        // SAFETY: before the GPU path opens.
        unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 4) as f64 / 1e9)) };
        // HIP's chunks for several matrices would leave the experts none of so small a budget.
        if lends { unsafe { std::env::set_var("STRATA_DS_ARENA", "0") }; }
    }
    let mut m = NemoModel::new(&g).unwrap();
    let prompt: Vec<u32> = (0..2176).map(|i| ((400 + i % 31) % VOCAB) as u32).collect();
    m.reset();
    let gpu = m.prefill(&prompt).unwrap();
    let fell = rusting_strata::nemochonk::forward::cpu_fallbacks();
    assert!(fell.is_empty(), "the IQ2XXS GPU session ran {fell:?} on the CPU");
    assert_eq!(rusting_strata::nemochonk::forward::dev_chunk_lent() > 0, lends, "{mode}: layers from the borrowed expert cache");
    const HOST: [&str; 3] = ["STRATA_NEMO_NOGDPCHUNK", "STRATA_NEMO_NOGPUATT", "STRATA_NEMO_NOFUSE"];
    for v in HOST { unsafe { std::env::set_var(v, "1") } }
    m.reset();
    let host = m.prefill(&prompt).unwrap();
    for v in HOST { unsafe { std::env::remove_var(v) } }
    assert!(gpu.len() == VOCAB && gpu.iter().all(|x| x.is_finite()), "logits {gpu:?}");
    let range = host.iter().cloned().fold(f32::MIN, f32::max) - host.iter().cloned().fold(f32::MAX, f32::min);
    let max = gpu.iter().zip(&host).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let (ta, tb) = (rusting_strata::ops::argmax(&gpu), rusting_strata::ops::argmax(&host));
    eprintln!("IQ2XXS ({mode}) prefill: max diff {max:.4} of range {range:.3}, top {ta} vs {tb}");
    assert!(max <= 0.01 * range, "IQ2XXS prefill: GPU and host differ by {max} (range {range})");
    drop(m); drop(g);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The two ways the experts off the card reach a prompt chunk with `--arena`, ahead of the routing and after it (without a
/// loan of the expert cache, and into the one the chunk before took): the same logits after every token of a chunk of 200
/// behind 2300, bit for bit while every expert runs on the card, and up to rounding where the CPU takes some. Then
/// eight given tokens one by one, which read the caches and the recurrent state the chunk left. 128 experts, 2 a token, a
/// quarter of them in VRAM, so a chunk finds experts there, misses some and leaves others out. In a child process: the
/// budget is fixed when the GPU path opens.
#[test]
fn both_ways_to_the_experts_give_the_same_logits() {
    if std::env::var_os("NEMO_TEST_WAYS").is_none() {
        if card().is_none() { return; }
        let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        rusting_strata::deepseek::mat::dev_free();
        // Fast mode as it is, then without its rounding. The first leaves out the runs that share a chunk with the CPU, whose products are not
        // rounded: in this small model that chooses another key for a query, which shows in all that follows.
        for (way, last) in [("fast", "into the loan: max diff"), ("fast, mxfp4", "into the loan: max diff"), ("exact", "some experts on the CPU: max diff")] {
            let mut c = std::process::Command::new(std::env::current_exe().unwrap());
            c.args(["--exact", "both_ways_to_the_experts_give_the_same_logits", "--nocapture"]).env("NEMO_TEST_WAYS", way);
            let out = c.output().unwrap();
            let err = String::from_utf8_lossy(&out.stderr);
            eprintln!("{way}: {err}");
            assert!(out.status.success() && (err.contains(last) || err.contains("SKIP")), "the {way} run in the child process failed");
        }
        return;
    }
    let Some(bk) = card() else { return };
    // SAFETY: this child runs only this test; set before the GPU path opens.
    unsafe {
        for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", bk), ("STRATA_NEMO_FAST", "1"), ("STRATA_NEMO_CHUNK", "2300")] { std::env::set_var(k, v); }
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_ways_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_ways.gguf");
    // MXFP4 experts in shapes that the int8 kernels take.
    let ways = std::env::var("NEMO_TEST_WAYS").unwrap();
    let (mxfp4, exact) = (ways.contains("mxfp4"), ways == "exact");
    if exact { rusting_strata::nemochonk::forward::force_int8(Some(false)); }
    if mxfp4 { build_impl(&path, 7, Exps::Mxfp4, 128, 2, 128, 256, false) } else { build_impl(&path, 7, Exps::F32, 128, 2, LAT, NFE, false) }
    let g = Gguf::open_with_moe_options(&path, rusting_strata::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap();
    let (mut plain, mut exps) = (0usize, 0usize);
    for t in g.tensors.values() { if t.name.contains("_exps") { exps += g.bytes(t).len() } else { plain += g.bytes(t).len() } }
    // SAFETY: as above.
    unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 4) as f64 / 1e9)) };
    let mut m = NemoModel::new(&g).unwrap();
    // `routed`: the way of the second chunk; `lent`: it finds the loan of the first; `cpu`: `STRATA_NEMO_CPUMIN`.
    let mut run = |routed: bool, lent: bool, cpu: Option<&str>| {
        // SAFETY: as above.
        unsafe { match cpu { Some(n) => std::env::set_var("STRATA_NEMO_CPUMIN", n), None => std::env::remove_var("STRATA_NEMO_CPUMIN") } };
        m.reset();
        m.force_way(Some(false));
        m.prefill(&toks(2300, 5)).unwrap();
        if !m.chunk_ran().lent { return None; }
        // A decode token ends the loan.
        if !lent { m.step(5).unwrap(); } else { m.force_way(Some(true)); m.prefill(&[5; 60]).unwrap(); }
        if lent { assert!(m.chunk_ran().lent && m.chunk_ran().routed); }
        m.force_way(Some(routed));
        let logits = m.prefill_all(&toks(200, 9)).unwrap();
        let ran = m.chunk_ran();
        assert_eq!((ran.routed, ran.lent), (routed, lent || !routed), "{ran:?}");
        assert_eq!(logits.len(), 200);
        Some((ran, logits, (0..8u32).map(|t| m.step((7 + 11 * t) % VOCAB as u32).unwrap()).collect::<Vec<_>>()))
    };
    let far = |a: &[Vec<f32>], b: &[Vec<f32>]| a.iter().zip(b).map(|(a, b)| {
        let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / range
    }).fold(0f32, f32::max);
    let Some((old, want, steps)) = run(false, false, Some("0")) else { return eprintln!("SKIP: the device lends no expert cache") };
    assert!(old.missed > 0 && old.missed < old.off && old.on_cpu == 0, "{old:?}");
    let mut given = vec![];
    for (cpu, what) in [(Some("0"), "every expert on the card"), (Some("1"), "those of one token on the CPU"), (Some("1"), "the same again"), (None, "some experts on the CPU")] {
        if !exact && cpu != Some("0") { continue; }
        let (ran, got, then) = run(true, false, cpu).unwrap();
        let used = got.iter().flatten().all(|x| x.is_finite());
        eprintln!("after the routing, {what}: max diff {:.2e} of the logits' range over 200 tokens, {:.2e} over 8 more one by one; {ran:?}", far(&got, &want), far(&then, &steps));
        assert!(used && ran.missed > 0 && ran.missed < ran.off, "{ran:?}");
        if cpu == Some("1") { given.push((ran.on_cpu, got.clone())); }
        if cpu == Some("0") { assert!(ran.on_cpu == 0 && got == want, "the card alone gives other logits: {ran:?}"); }
        else { assert!((cpu.is_none() || ran.on_cpu > 0) && ran.on_cpu < ran.missed && far(&got, &want) <= 0.002, "{ran:?}"); }
        assert!(far(&then, &steps) <= 0.002, "the tokens after the chunk");
    }
    assert!(!exact || given[0] == given[1], "a given `STRATA_NEMO_CPUMIN` does not follow the times");
    // Into the loan of the chunk before: against the way ahead behind the same tokens.
    let (_, got, then) = run(true, true, Some("0")).unwrap();
    let (ran, want, steps) = run(false, true, Some("0")).unwrap();
    eprintln!("after the routing, into the loan: max diff {:.2e}, then {:.2e}; {ran:?}", far(&got, &want), far(&then, &steps));
    assert!(got == want && far(&then, &steps) <= 0.002);
    let fell = rusting_strata::nemochonk::forward::dev_chunk_fallbacks();
    assert!(fell.is_empty(), "the on-card chunks ran {fell:?} through the host");
    let groups = rusting_strata::deepseek::mat::BY_COL[0].load(std::sync::atomic::Ordering::Relaxed);
    eprintln!("{groups} groups of experts by column");
    // Only a backend with the 8-bit float kernels for weights by column runs groups on them.
    let by_col = rusting_strata::backend::open(Some(bk), 0).unwrap().moe_f8_cols_ok();
    assert!(!(mxfp4 && by_col) || groups > 0, "no group ran on the kernels for weights by column");
    drop(m);
    drop(g);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A prompt chunk in fast mode keeps its streams as halves only where each matrix that writes a block output has a kernel for that: with Q6_K, which has none,
/// in some blocks they stay floats. The model is as wide as the real one, since only that width has the kernels. Against the same tokens in chunks too
/// short for halves.
#[test]
fn streams_are_halves_only_with_a_kernel_for_every_output() {
    let _env = fresh();
    if backend_name() != "vulkan" { return eprintln!("SKIP: the kernels are Vulkan's"); }
    if card().is_none() { return; }
    // SAFETY: this binary's tests take ENV_LOCK; set before the GPU path opens.
    unsafe { for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan"), ("STRATA_NEMO_FAST", "1")] { std::env::set_var(k, v); } }
    let be = rusting_strata::backend::open(Some("vulkan"), 0).unwrap();
    be.set_chunk_kernels(true);
    if !be.nemo_halves_ok(3072) { return eprintln!("SKIP: the card does not take the kernels"); }
    drop(be);
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_halves_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for types in [[GgmlType::BF16; 2], [GgmlType::Q8_0; 2], [GgmlType::BF16, GgmlType::Q6K]] {
        let path = dir.join("wide.gguf");
        build_wide(&path, 3072, 7, Exps::Outputs(types), 4, NUSED, 256, 4096, false, false, &HashMap::new());
        let g = Gguf::open(&path).unwrap();
        let mut m = NemoModel::new(&g).unwrap();
        let t = toks(1000, 3);
        let whole = m.prefill_all(&t).unwrap();
        assert_eq!((whole.len(), m.chunk_halves()), (1000, !types.contains(&GgmlType::Q6K)), "{types:?}");
        m.reset();
        let parts: Vec<Vec<f32>> = t.chunks(400).flat_map(|t| { let l = m.prefill_all(t).unwrap(); assert!(!m.chunk_halves()); l }).collect();
        let mut far: Vec<f32> = whole.iter().zip(&parts).map(|(a, b)| {
            let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / range
        }).collect();
        far.sort_by(f32::total_cmp);
        eprintln!("outputs: {types:?}: diff of the logits' range, median {:.2e}, 90 % {:.2e}, most {:.2e} over {} tokens", far[500], far[900], far[999], parts.len());
        // Not the most: in this small model another expert for a token shows in all its logits, also between chunks of floats.
        assert!(whole.iter().flatten().all(|v| v.is_finite()) && parts.len() == 1000 && far[900] < 0.1, "{types:?}");
        let fell = rusting_strata::nemochonk::forward::dev_chunk_fallbacks();
        assert!(fell.is_empty(), "{types:?}: the on-card chunks ran {fell:?} through the host");
    }
    // SAFETY: ENV_LOCK held.
    unsafe { std::env::remove_var("STRATA_NEMO_FAST"); }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A checkpoint, decode tokens whose rows the card's caches take, a restore, and a continuation short enough to run
/// on the host (it puts no rows up): the next token on the card must read the continuation's rows there, not the
/// rows the dropped decode tokens left at the same positions. Against the same pieces read afresh.
#[test]
fn restore_drops_the_rows_the_card_holds_past_the_checkpoint() {
    let _env = fresh();
    let Some(bk) = card() else { return };
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_restore_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_restore.gguf");
    build(&path);
    // SAFETY: this binary's tests take ENV_LOCK; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", bk);
        std::env::set_var("STRATA_NEMO_NOADMIT", "1");
        std::env::set_var("STRATA_NEMO_FAST", "1");
    }
    let g = Gguf::open(&path).unwrap();
    let mut m = NemoModel::new(&g).unwrap();
    let (prompt, cont) = (toks(2300, 5), toks(40, 9));
    m.reset();
    m.prefill(&prompt).unwrap();
    let ck = m.checkpoint();
    for t in 0..44u32 { m.step((40 + 5 * t) % VOCAB as u32).unwrap(); }
    m.restore(&ck);
    m.prefill(&cont).unwrap();
    let got = [m.step(11).unwrap(), m.step(12).unwrap()];
    m.reset();
    m.prefill(&prompt).unwrap();
    m.prefill(&cont).unwrap();
    let fresh = [m.step(11).unwrap(), m.step(12).unwrap()];
    for (i, (a, b)) in got.iter().zip(&fresh).enumerate() {
        let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
        let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("token {i} after the restored continuation: max diff {max:.5} of a logit range {range:.3}");
        assert!(max <= 0.002 * range, "token {i}: after a restore the card reads rows of the dropped tokens ({max} of a range {range})");
    }
    // SAFETY: ENV_LOCK held.
    unsafe { std::env::remove_var("STRATA_NEMO_NOADMIT"); std::env::remove_var("STRATA_NEMO_FAST"); }
    drop(m);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The logits and the drafts of one session with an MTP head: a prompt in two pieces with a checkpoint after each, pairs
/// of a token and a draft that are taken, taken back, and left pending at the reply's end; both checkpoints restored; pairs
/// before and across the top-k; a chunk of 48 tokens, the shortest on the card. The tokens are given, so that a difference
/// in rounding cannot change what is fed.
fn mtp_session(m: &mut NemoModel) -> (Vec<Vec<f32>>, Vec<u32>) {
    let (mut out, mut drafts) = (vec![], vec![]);
    // The head of a chunk of 2080 runs in pieces of 1024, 1024 and 31 rows.
    unsafe { std::env::set_var("STRATA_NEMO_CHUNK", "2080") };
    let pair = |m: &mut NemoModel, first: u32, d: u32, out: &mut Vec<Vec<f32>>, drafts: &mut Vec<u32>| {
        drafts.push(m.draft(first).unwrap());
        let (a, b) = m.verify(first, d).unwrap();
        out.extend([a, b]);
    };
    let all = toks(6300, 1);
    m.reset();
    m.expect_prompt(all.len());
    m.prefill(&all[..4200]).unwrap();
    let middle = m.checkpoint();
    out.push(m.prefill(&all[4200..]).unwrap());
    let end = m.checkpoint();
    pair(m, 5, 9, &mut out, &mut drafts);
    out.push(m.rollback(Some(11)).unwrap());
    pair(m, 12, 13, &mut out, &mut drafts);
    m.accept();
    pair(m, 14, 15, &mut out, &mut drafts);
    m.rollback(None).unwrap();
    out.push(m.step(3).unwrap());
    m.restore(&end);
    out.push(m.prefill(&toks(48, 9)).unwrap());
    pair(m, 5, 9, &mut out, &mut drafts);
    m.accept();
    m.restore(&end);
    pair(m, 16, 17, &mut out, &mut drafts);
    m.rollback(None).unwrap();
    m.restore(&middle);
    out.push(m.prefill(&toks(2500, 4)).unwrap());
    pair(m, 18, 19, &mut out, &mut drafts);
    out.push(m.rollback(Some(20)).unwrap());
    m.reset();
    out.push(m.prefill(&toks(2046, 3)).unwrap());
    pair(m, 1, 2, &mut out, &mut drafts);
    m.accept();
    pair(m, 3, 4, &mut out, &mut drafts);
    out.push(m.rollback(Some(6)).unwrap());
    m.reset();
    out.push(m.prefill(&toks(48, 2)).unwrap());
    out.push(m.prefill(&toks(2100, 6)).unwrap());
    pair(m, 7, 8, &mut out, &mut drafts);
    m.rollback(None).unwrap();
    unsafe { std::env::remove_var("STRATA_NEMO_CHUNK") };
    (out, drafts)
}

/// The MTP head behind the prompt path on the card, which borrows the expert cache, with most experts off the card: the
/// head's rows, its cache on the card, checkpoints and drafts against a session on the host. In a process of its own: the
/// expert budget is fixed when the GPU path opens.
#[test]
fn mtp_head_follows_the_prompt_path_on_the_card() {
    const NAME: &str = "mtp_head_follows_the_prompt_path_on_the_card";
    let _env = fresh();
    let Some(bk) = card() else { return };
    if std::env::var_os("NEMO_TEST_MTP").is_none() {
        // The expert cache of the tests before holds the card's free memory.
        rusting_strata::deepseek::mat::dev_free();
        for fixed in [false, true] {
            let mut c = std::process::Command::new(std::env::current_exe().unwrap());
            c.args(["--exact", NAME, "--nocapture"]).env("NEMO_TEST_MTP", "1");
            if fixed { c.env("STRATA_FIXED_EXPERTS", "1"); }
            let out = c.output().unwrap();
            let err = String::from_utf8_lossy(&out.stderr);
            eprintln!("{err}");
            assert!(out.status.success() && err.contains("drafts of the head"), "the run with fixed experts {fixed} failed");
        }
        return;
    }
    // SAFETY: this child runs only this test; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", bk);
        std::env::set_var("STRATA_NEMO_FAST", "1");
        // Every guess of the head is a draft.
        std::env::set_var("STRATA_NEMO_MTP_MIN_P", "0");
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_mtp_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_mtp.gguf");
    build_mtp(&path);
    let g = Gguf::open_with_moe_options(&path, rusting_strata::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap();
    let (mut plain, mut exps) = (0usize, 0usize);
    for t in g.tensors.values() { if t.name.contains("_exps") { exps += g.bytes(t).len() } else { plain += g.bytes(t).len() } }
    unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 4) as f64 / 1e9)) };
    let mut m = NemoModel::new(&g).unwrap();
    m.attach_mtp(&g).unwrap();
    let (gpu, drafts) = mtp_session(&mut m);
    let (chunks, lent) = (rusting_strata::nemochonk::forward::dev_chunks(), rusting_strata::nemochonk::forward::dev_chunk_lent());
    assert!(chunks >= 9 && lent > 0, "{chunks} chunks on the card, {lent} layers from the borrowed expert cache");
    let fell = [rusting_strata::nemochonk::forward::cpu_fallbacks(), rusting_strata::nemochonk::forward::dev_chunk_fallbacks()].concat();
    assert!(fell.is_empty(), "the GPU session ran {fell:?} through the host");
    let rows = rusting_strata::nemochonk::forward::routed().head_rows;
    assert!(rows > 2000, "{rows} prompt rows of the head on the card");
    // The host's: no recurrent layer and no stream on the card, so the pair's state is the host's too.
    unsafe {
        std::env::remove_var("STRATA_NEMO_FAST");
        for v in ["STRATA_NEMO_NOGDP", "STRATA_NEMO_NOGDPCHUNK", "STRATA_NEMO_NOGPUATT", "STRATA_NEMO_NOFUSE"] { std::env::set_var(v, "1"); }
    }
    let mut h = NemoModel::new(&g).unwrap();
    h.attach_mtp(&g).unwrap();
    let (host, want) = mtp_session(&mut h);
    let far: Vec<f32> = gpu.iter().zip(&host).map(|(a, b)| apart(a, b)).collect();
    eprintln!("drafts of the head: {drafts:?}, on the host {want:?}; the logits differ by {far:.5?} of the range");
    assert!(far.iter().all(|&d| d <= 0.01) && drafts == want, "the card and the host differ");
    drop((m, h));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Decode with the CPU experts running beside a layer's mixer against the same steps with the mixer first: every logit is the
/// same bit for bit, with about a quarter of the experts in VRAM and slots changing hands, for single tokens with and without an
/// MTP head and for a token and its draft, before and across the top-k. A MoE layer of a step reads the card twice less
/// that way, which shows that the steps took it. Each order runs in a process of its own: the experts in VRAM, which decide
/// the rounding, follow what ran before.
#[test]
fn cpu_experts_beside_the_mixer_keep_every_bit() {
    const NAME: &str = "cpu_experts_beside_the_mixer_keep_every_bit";
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !backend_open() { return; }
    let Ok(order) = std::env::var("NEMO_TEST_ORDER") else {
        // The expert cache of the tests before holds the card's free memory.
        rusting_strata::deepseek::mat::dev_free();
        let dir = std::env::temp_dir().join(format!("strata_nemochonk_order_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        build_impl(&dir.join("tiny.gguf"), 7, Exps::Mxfp4, 32, 6, LAT, 256, true);
        let run = |order: &str| {
            let out = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", NAME, "--nocapture"])
                .env("NEMO_TEST_ORDER", order).env("NEMO_TEST_BACKEND", backend_name()).env("NEMO_TEST_DIR", &dir).env_remove("STRATA_DS_PROF").env_remove("STRATA_NEMO_FAST").output().unwrap();
            let err = String::from_utf8_lossy(&out.stderr);
            eprintln!("{err}");
            assert!(out.status.success(), "the run with the {order} first failed");
            let bytes = std::fs::read(dir.join(order)).ok()?;
            let words: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
            Some((words[0], words[1], words[2..].to_vec()))
        };
        if let Some((steps, trips, mixer)) = run("mixer") {
            let (n, fewer, router) = run("router").unwrap();
            eprintln!("{steps} steps: {trips} round trips with the mixer first, {fewer} with the router first");
            assert_eq!(mixer.len(), router.len());
            if let Some(i) = (0..mixer.len()).find(|&i| mixer[i] != router[i]) {
                panic!("logit {} of row {}: {} with the mixer first, {} with the router first", i % VOCAB, i / VOCAB, f32::from_bits(mixer[i]), f32::from_bits(router[i]));
            }
            assert!(n == steps && trips - fewer == 2 * 3 * steps, "the CPU experts did not start before the mixer in every MoE layer");
        }
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    let dir = std::path::PathBuf::from(std::env::var_os("NEMO_TEST_DIR").unwrap());
    let g = Gguf::open(&dir.join("tiny.gguf")).unwrap();
    let (mut plain, mut exps) = (0usize, 0usize);
    for t in g.tensors.values() { if t.name.contains("_exps") { exps += g.bytes(t).len() } else if t.dims.len() == 2 && t.name != "token_embd.weight" { plain += g.bytes(t).len() } }
    // SAFETY: this child runs only this test; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", backend_name());
        std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 4) as f64 / 1e9));
        // HIP's chunks for several matrices would leave the experts none of so small a budget.
        std::env::set_var("STRATA_DS_ARENA", "0");
        std::env::set_var("STRATA_NEMO_MTP_MIN_P", "0");
    }
    let trips = || rusting_strata::deepseek::mat::TRIPS.load(std::sync::atomic::Ordering::Relaxed) as u32;
    let (mut rows, mut steps, mut read) = (vec![], 0u32, 0u32);
    // The head first: its matrices fill the room that would hold every expert without them.
    for head in [true, false] {
        let mut m = NemoModel::new(&g).unwrap();
        if head { m.attach_mtp(&g).unwrap(); }
        if order == "mixer" && !m.mixer_first() { return eprintln!("SKIP {}: the mixer is always first", backend_name()); }
        for (len, seed) in [(300, 5), (2030, 3)] {
            m.reset();
            rows.push(m.prefill(&toks(len, seed)).unwrap());
            let before = trips();
            for (i, &t) in toks(30, seed + 1).iter().enumerate() {
                if head && i % 4 != 3 {
                    m.draft(t).unwrap();
                    let (a, b) = m.verify(t, (t + 7) % VOCAB as u32).unwrap();
                    rows.extend([a, b]);
                    match i % 4 {
                        0 => m.accept(),
                        1 => { rows.push(m.rollback(Some((t + 11) % VOCAB as u32)).unwrap()); steps += 1; }
                        _ => { m.rollback(None).unwrap(); }
                    }
                } else { rows.push(m.step(t).unwrap()); }
                steps += 1;
            }
            read += trips() - before;
        }
    }
    let (_, slots, _) = rusting_strata::deepseek::mat::dev_info().unwrap();
    // The up and the down matrix of each expert, of three layers and the head.
    let all = 2 * 4 * 32;
    eprintln!("{slots} of {all} expert matrices in VRAM");
    assert!(slots > 0 && slots < all * 2 / 3, "{slots} of {all} expert matrices in VRAM");
    assert!(rusting_strata::deepseek::mat::RELU2_T[2].load(std::sync::atomic::Ordering::Relaxed) > 0, "no expert ran on the card");
    assert!(rows.iter().flatten().all(|x| x.is_finite()));
    let words = [steps, read].into_iter().chain(rows.iter().flatten().map(|x| x.to_bits()));
    std::fs::write(dir.join(&order), words.flat_map(u32::to_le_bytes).collect::<Vec<u8>>()).unwrap();
}

/// A card with room for a token and not for its draft beside it: `verify` fails and leaves the model and its head as before
/// the draft, the token goes in alone, and the next one, without room, leaves both too.
#[test]
fn no_room_for_a_draft_leaves_the_model_and_its_head() {
    let _env = fresh();
    let Some(bk) = card() else { return };
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_mtp_full_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_mtp_full.gguf");
    build_mtp(&path);
    const VARS: [(&str, &str); 4] = [("STRATA_NEMO_NOADMIT", "1"), ("STRATA_NEMO_FAST", "1"), ("STRATA_NEMO_CHUNK", "2100"), ("STRATA_NEMO_MTP_MIN_P", "0")];
    // SAFETY: this binary's tests take ENV_LOCK; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", bk);
        for (k, v) in VARS { std::env::set_var(k, v); }
    }
    let g = Gguf::open(&path).unwrap();
    let full = |on: bool| rusting_strata::deepseek::mat::dev_set_margin(&[(on as usize) << 40]);
    // The memory under the rows carries 16384 tokens; the pair brings the scratch of two tokens.
    let fed = || {
        let mut m = NemoModel::new(&g).unwrap();
        m.attach_mtp(&g).unwrap();
        m.prefill(&toks(16380, 1)).unwrap();
        m.draft(5).unwrap();
        m.verify(5, 16).unwrap();
        m.accept();
        m.step(27).unwrap();
        m
    };
    let mut r = fed();
    let drafts = [r.draft(38), { r.step(38).unwrap(); r.draft(49) }];
    let want = r.step(49).unwrap();
    let after = r.draft(60);
    drop(r);
    let mut m = fed();
    full(true);
    assert_eq!(m.draft(38), drafts[0]);
    assert!(m.verify(38, 49).unwrap_err().to_string().contains("no room"));
    assert_eq!(m.toks.len(), 16383);
    assert_eq!(m.draft(38), drafts[0], "the head after a pair without room");
    m.step(38).unwrap();
    assert_eq!(m.draft(49), drafts[1]);
    assert!(m.step(49).is_err());
    assert_eq!(m.toks.len(), 16384);
    full(false);
    assert_eq!(m.draft(49), drafts[1], "the head after a token without room");
    let d = apart(&m.step(49).unwrap(), &want);
    assert!(d <= 0.01, "the token fed again: {d} of the range apart");
    assert_eq!(m.draft(60), after);
    drop(m);
    // SAFETY: ENV_LOCK held.
    unsafe { for (k, _) in VARS { std::env::remove_var(k); } }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A model whose dense BF16 matrices are on an FP8 grid, repacked as MXFP8 and kept as BF16 (`STRATA_NEMO_NOFP8=1`): the
/// logits of a prompt chunk and of decode tokens. Then a model off the grid with `STRATA_NEMO_FP8` 1 and 2 against one
/// whose matrices were rounded in the file and run as BF16. In a child process, whose `STRATA_VERBOSE` lines show the repacks.
#[test]
fn dense_fp8_repack_matches_bf16() {
    const NAME: &str = "dense_fp8_repack_matches_bf16";
    let _env = fresh();
    if backend_name() == "cuda" { return eprintln!("SKIP: CUDA has no MXFP8 kernels"); }
    if !backend_open() { return; }
    if std::env::var_os("NEMO_TEST_FP8").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", NAME, "--nocapture"])
            .env("NEMO_TEST_FP8", "1").env("STRATA_VERBOSE", "1").env("STRATA_DS_GPU", "1").env("STRATA_DS_BACKEND", backend_name())
            .env("STRATA_NEMO_NOADMIT", "1").env("STRATA_NEMO_FAST", "1").env("STRATA_NEMO_CPUMIN", "24").output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        for l in err.lines().filter(|l| l.contains("FP8") || l.contains("off the grid") || l.contains("logits") || l.contains("panicked")) { eprintln!("{l}"); }
        assert!(out.status.success() && err.contains("repacked as MXFP8"), "{err}");
        return;
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_fp8_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // A file a run: the card's copies are found again by the address of the mapped tensor.
    use Exps::*;
    let gs: Vec<Gguf> = [DenseFp8, DenseFp8, DenseBf16, DenseRounded(1), DenseBf16, DenseRounded(2), DenseBf16].into_iter().enumerate().map(|(i, e)| {
        let p = dir.join(format!("{i}.gguf"));
        build_impl(&p, 7, e, NE, NUSED, LAT, NFE, false);
        Gguf::open(&p).unwrap()
    }).collect();
    let run = |g: &Gguf| {
        let mut m = NemoModel::new(g).unwrap();
        let mut out = vec![m.prefill(&toks(2300, 5)).unwrap()];
        for t in 0..4 { out.push(m.step(40 + 5 * t).unwrap()); }
        out.push(m.prefill(&toks(60, 9)).unwrap());
        out
    };
    let same = |what: &str, a: &[Vec<f32>], b: &[Vec<f32>]| for (i, (a, b)) in a.iter().zip(b).enumerate() {
        let (d, n) = (apart(a, b), a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count());
        eprintln!("{what}, step {i}: {n} of {VOCAB} logits differ, {d:.2e} of the range");
        assert!(a.iter().all(|x| x.is_finite()) && d <= 1e-4, "{what}, step {i}: {d}");
    };
    // SAFETY: ENV_LOCK held.
    let bf16 = |g: &Gguf| {
        unsafe { std::env::set_var("STRATA_NEMO_NOFP8", "1") };
        let out = run(g);
        unsafe { std::env::remove_var("STRATA_NEMO_NOFP8") };
        out
    };
    same("on the FP8 grid", &run(&gs[1]), &bf16(&gs[0]));
    let plain = run(&gs[6]);
    for level in [1, 2] {
        unsafe { std::env::set_var("STRATA_NEMO_FP8", level.to_string()) };
        let got = run(&gs[2 * level]);
        unsafe { std::env::remove_var("STRATA_NEMO_FP8") };
        same(&format!("STRATA_NEMO_FP8={level}"), &got, &bf16(&gs[2 * level + 1]));
        eprintln!("off the grid: STRATA_NEMO_FP8={level} moves the logits by {:.2e} of the range", apart(&got[0], &plain[0]));
        assert!(got[0] != plain[0], "STRATA_NEMO_FP8={level} rounded nothing");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The largest difference of two logit rows over the range of the second.
fn apart(a: &[f32], b: &[f32]) -> f32 {
    let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / range.max(1e-6)
}

/// The rows of the attention on the card grow where they are: past a step of the memory bound under them (2 MiB, 16384
/// rows here) in a prompt and in decode, at the same addresses, with the logits of the host path. On a device without
/// memory in portions a decode step's new buffers take the rows up from the host.
#[test]
fn rows_grow_in_place_and_read_as_on_the_host() {
    let _env = fresh();
    let Some(bk) = card() else { return };
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_rows_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_rows.gguf");
    build(&path);
    // SAFETY: this binary's tests take ENV_LOCK; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", bk);
        std::env::set_var("STRATA_NEMO_NOADMIT", "1");
        std::env::set_var("STRATA_NEMO_CHUNK", "2100");
        // This test is about rows that grow. The blocked recurrent scan on Vulkan rounds differently from the host's, which turns a
        // close choice in this model of random weights and shows as a jump in a decode step (`nemo_wy_prompt_and_state` checks the scan).
        std::env::set_var("STRATA_NEMO_WY", "0");
    }
    let g = Gguf::open(&path).unwrap();
    let run = |n: usize, card: bool| {
        // SAFETY: ENV_LOCK held.
        unsafe {
            if card { std::env::set_var("STRATA_NEMO_FAST", "1"); } else { std::env::remove_var("STRATA_NEMO_FAST"); }
        }
        let mut m = NemoModel::new(&g).unwrap();
        let mut out = vec![m.prefill(&toks(n, 1)).unwrap()];
        let before = m.card_rows_at();
        for i in 0..12u32 { out.push(m.step((3 + 7 * i) % VOCAB as u32).unwrap()); }
        (out, before, m.card_rows_at())
    };
    let compare = |n: usize, what: &str| {
        let ((got, before, after), (want, ..)) = (run(n, true), run(n, false));
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            let d = apart(a, b);
            assert!(d <= 0.01, "{what}, {n} tokens and {i}: the card and the host differ by {d} of the range");
        }
        (before, after)
    };
    let (before, after) = compare(16380, "decode past the step");
    // HIP's steps of 4 MiB hold 32768 of the K and V rows: there the indexer's grow.
    assert!(before.iter().any(|r| r.1 == 16384) && before.iter().all(|r| (r.1 == 16384 || bk == "hip" && r.1 == 32768) && r.2 == 16380), "{before:?}");
    assert!(after.iter().zip(&before).all(|(a, b)| a.0 == b.0 && a.1 > 16392 && a.2 == 16392), "{after:?} after {before:?}");
    let (before, _) = compare(17000, "a prompt past the step");
    assert!(before.iter().all(|r| r.1 >= 17000), "{before:?}");
    rusting_strata::vulkan::NO_PORTIONS.store(true, std::sync::atomic::Ordering::Relaxed);
    let (before, after) = compare(4090, "without portions");
    rusting_strata::vulkan::NO_PORTIONS.store(false, std::sync::atomic::Ordering::Relaxed);
    assert!(before.iter().all(|r| r.1 == 4096) && after.iter().all(|r| r.1 > 4102 && r.2 == 4102), "{after:?} after {before:?}");
    // SAFETY: ENV_LOCK held.
    unsafe { for v in ["STRATA_NEMO_NOADMIT", "STRATA_NEMO_CHUNK", "STRATA_NEMO_FAST", "STRATA_NEMO_WY"] { std::env::remove_var(v); } }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A card without room for the rows (a `--vram-margin` of all it has): the prompt and a decode step end with an
/// error that says so, the model holds what it had read, and the same model goes on and starts afresh with the right
/// logits once there is room.
#[test]
fn no_room_for_the_rows_is_an_error_the_model_survives() {
    let _env = fresh();
    let Some(bk) = card() else { return };
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_full_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_full.gguf");
    build(&path);
    // SAFETY: this binary's tests take ENV_LOCK; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", bk);
        std::env::set_var("STRATA_NEMO_NOADMIT", "1");
        std::env::set_var("STRATA_NEMO_FAST", "1");
        std::env::set_var("STRATA_NEMO_CHUNK", "2100");
    }
    let g = Gguf::open(&path).unwrap();
    let full = |on: bool| rusting_strata::deepseek::mat::dev_set_margin(&[(on as usize) << 40]);
    let says = |e: anyhow::Error| { let e = e.to_string(); assert!(e.contains("no room") && e.contains("MiB are free") && e.contains("--ctx"), "{e}"); };
    let long = toks(17000, 1);
    let next = [5u32, 16, 27, 38, 49, 60, 71, 82];
    let same = |a: &[f32], b: &[f32], what: &str| { let d = apart(a, b); assert!(d <= 0.01, "{what}: {d} of the range apart"); };
    let mut r = NemoModel::new(&g).unwrap();
    let short = r.prefill(&long[..2300]).unwrap();
    r.reset();
    r.prefill(&long[..16380]).unwrap();
    let want: Vec<Vec<f32>> = next.iter().map(|&t| r.step(t).unwrap()).collect();
    r.reset();
    let whole = r.prefill(&long).unwrap();
    drop(r);
    let mut m = NemoModel::new(&g).unwrap();
    // Nothing fits: the prompt fails before its first chunk, the next one runs.
    full(true);
    says(m.prefill(&long[..2300]).unwrap_err());
    assert!(m.toks.is_empty());
    full(false);
    same(&m.prefill(&long[..2300]).unwrap(), &short, "after a prompt without room");
    // Decode: the first step takes its scratch, the rows bound carry the steps up to 16384 tokens, the next one
    // fails and leaves the model there.
    m.reset();
    m.prefill(&long[..16380]).unwrap();
    m.step(next[0]).unwrap();
    full(true);
    let held = next[1..].iter().take_while(|&&t| match m.step(t) { Ok(_) => true, Err(e) => { says(e); false } }).count();
    assert_eq!((held, m.toks.len()), (3, 16384));
    full(false);
    for i in 4..8 { same(&m.step(next[i]).unwrap(), &want[i], &format!("step {i} after one without room")); }
    // A prompt that fails in its middle holds the chunks before it and is read on from there.
    m.reset();
    m.prefill(&long[..4200]).unwrap();
    full(true);
    says(m.prefill(&long[4200..]).unwrap_err());
    let at = m.toks.len();
    // The memory under the indexer's rows comes in steps of 4096 tokens: 8192 are bound.
    assert_eq!(at, 3 * 2100);
    full(false);
    same(&m.prefill(&long[at..]).unwrap(), &whole, "a prompt read on after its middle had no room");
    m.reset();
    // The card is full but for what the prompt's own chunk buffers hold: they go, and the rows past the memory bound
    // take their room.
    m.prefill(&long[..at]).unwrap();
    rusting_strata::deepseek::mat::dev_set_margin(&[rusting_strata::deepseek::mat::dev_full_margin()]);
    let got = m.prefill(&long[at..]);
    full(false);
    same(&got.unwrap(), &whole, "a prompt whose chunk buffers made room for its rows");
    m.reset();
    same(&m.prefill(&long[..2300]).unwrap(), &short, "a new conversation");
    drop(m);
    // SAFETY: ENV_LOCK held.
    unsafe { for v in ["STRATA_NEMO_NOADMIT", "STRATA_NEMO_CHUNK", "STRATA_NEMO_FAST"] { std::env::remove_var(v); } }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A prompt read in two `prefill` calls, as a server reads it up to each checkpoint, the second piece far longer:
/// announced with `expect_prompt`, the loan of the expert cache is planned for its end, and the logits are those of the
/// prompt read in one call.
#[test]
fn prompt_in_pieces_plans_the_card_for_its_end() {
    let _env = fresh();
    let Some(bk) = card() else { return };
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_pieces_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_pieces.gguf");
    build(&path);
    // SAFETY: this binary's tests take ENV_LOCK; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", bk);
        std::env::set_var("STRATA_NEMO_FAST", "1");
        std::env::set_var("STRATA_NEMO_CHUNK", "2100");
    }
    let g = Gguf::open(&path).unwrap();
    let mut m = NemoModel::new(&g).unwrap();
    let all = toks(9000, 1);
    let (first, total) = (400, all.len());
    m.reset();
    m.expect_prompt(total);
    m.prefill(&all[..first]).unwrap();
    assert_eq!(m.prompt_expected(), total);
    let pieces = m.prefill(&all[first..]).unwrap();
    // The announcement ends with the prompt: a later piece plans for itself again.
    assert_eq!(m.prompt_expected(), 0);
    m.reset();
    let whole = m.prefill(&all).unwrap();
    let range = whole.iter().cloned().fold(f32::MIN, f32::max) - whole.iter().cloned().fold(f32::MAX, f32::min);
    let diff = pieces.iter().zip(&whole).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(diff <= 0.002 * range, "the prompt in pieces and whole differ by {diff} (range {range})");
    // SAFETY: ENV_LOCK held.
    unsafe { std::env::remove_var("STRATA_NEMO_FAST"); std::env::remove_var("STRATA_NEMO_CHUNK"); }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `--chunk` on the card's path: 8192 tokens without it, halved below that as the card gets fuller, down to 1024; N
/// tokens with `--chunk N`, however full the card is; and up to the given most with `dynamic`, from the borrowed expert
/// cache with `--arena`. Every size gives the logits of the host path, whose chunk is 1024 unless one was given.
#[test]
fn the_chunk_follows_the_option_and_the_room_on_the_card() {
    use rusting_strata::nemochonk::forward::{dev_chunk_lent, dev_chunks, set_chunk, Chunk};
    let _env = fresh();
    let Some(bk) = card() else { return };
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_chunk_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_chunk.gguf");
    build(&path);
    // SAFETY: this binary's tests take ENV_LOCK; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", bk);
        std::env::remove_var("STRATA_NEMO_CHUNK");
        std::env::remove_var("STRATA_NEMO_FAST");
    }
    let prompt = toks(17000, 1);
    let margin = |m: usize| rusting_strata::deepseek::mat::dev_set_margin(&[m]);
    // Leaves `mib` MiB of the card's room as it is now.
    // The driver counts freed memory as free only after a while: the room is measured once it stands still.
    let leave = |mib: usize| {
        margin(0);
        let full = rusting_strata::deepseek::mat::dev_full_margin;
        let (first, t0) = (full(), std::time::Instant::now());
        let (mut room, mut since) = (first, t0);
        while since.elapsed().as_millis() < 200 && t0.elapsed().as_secs() < 5 {
            std::thread::sleep(std::time::Duration::from_millis(10));
            let now = full();
            if now != room { (room, since) = (now, std::time::Instant::now()); }
        }
        if room != first { eprintln!("the free VRAM moved by {} KiB in {} ms", (room as i64 - first as i64) >> 10, (since - t0).as_millis()); }
        margin(room - (mib << 20));
    };
    rusting_strata::deepseek::mat::dev_free();
    let g = Gguf::open(&path).unwrap();
    // One session a prompt, ended by a decode token: the card's buffers go with it.
    let read = |m: &mut NemoModel| { m.reset(); let l = m.prefill(&prompt).unwrap(); let c = m.chunk_size(); m.step(3).unwrap(); (c, l) };
    let mut m = NemoModel::new(&g).unwrap();
    let before = dev_chunks();
    let (size, want) = read(&mut m);
    assert_eq!((size, dev_chunks()), (1024, before), "the default path");
    for (c, want) in [(Chunk::Fixed(2048), 2048), (Chunk::Dynamic(16384), 1024)] {
        set_chunk(c);
        m.reset();
        m.prefill(&prompt[..100]).unwrap();
        assert_eq!(m.chunk_size(), want, "{c:?} on the default path");
    }
    drop(m);
    let same = |l: &[f32], what: &str| { let d = apart(l, &want); assert!(d <= 0.01, "{what}: {d} of the range apart"); };
    // SAFETY: ENV_LOCK held.
    unsafe { std::env::set_var("STRATA_NEMO_FAST", "1") };
    set_chunk(Chunk::Unset);
    let mut m = NemoModel::new(&g).unwrap();
    let (size, l) = read(&mut m);
    assert_eq!(size, 8192);
    same(&l, "8192 tokens");
    // NVIDIA's driver moves its count of free VRAM by up to 170 MiB while this process holds the same: less than that
    // cannot be left there on purpose.
    let steady = rusting_strata::deepseek::mat::dev_stats().is_some_and(|s| s.1.contains("RADV"));
    let tightest = |mib: usize| if steady { mib } else { mib.max(250) };
    let mut sizes = vec![];
    for mib in [500usize, 350, 250, 180, 130, 90, 60, 40].into_iter().filter(|&m| tightest(m) == m) {
        leave(mib);
        let before = dev_chunks();
        let (size, l) = read(&mut m);
        eprintln!("{mib} MiB left: chunks of {size}, {} on the card", dev_chunks() - before);
        same(&l, &format!("{mib} MiB left"));
        if size > 1024 { assert_eq!(dev_chunks() - before, prompt.len().div_ceil(size), "{mib} MiB left: every chunk on the card, all of one size"); }
        sizes.push(size);
    }
    if steady {
        assert!(sizes.is_sorted_by(|a, b| a >= b) && sizes.contains(&4096) && sizes.contains(&2048) && sizes.ends_with(&[1024]), "{sizes:?}");
    } else { assert!(sizes[0] == 8192 && sizes[2] < 8192, "{sizes:?}"); }
    set_chunk(Chunk::Fixed(4096));
    let (size, l) = read(&mut m);
    assert_eq!(size, 4096, "--chunk N is not halved");
    same(&l, "--chunk 4096 without room");
    set_chunk(Chunk::Dynamic(16384));
    leave(tightest(140));
    let tight = read(&mut m).0;
    margin(0);
    let (size, l) = read(&mut m);
    assert!(tight < 8192 && size == 16384, "dynamic: {tight} on a full card, {size} on a free one");
    same(&l, "dynamic");
    set_chunk(Chunk::Dynamic(4096));
    assert_eq!(read(&mut m).0, 4096, "STRATA_CHUNK_MAX bounds a dynamic chunk");
    // SAFETY: ENV_LOCK held.
    unsafe { std::env::set_var("STRATA_NEMO_CHUNK", "3000") };
    assert_eq!(read(&mut m).0, 3000, "the variable goes before the option");
    unsafe { std::env::remove_var("STRATA_NEMO_CHUNK") };
    // The pieces of a server's prompt keep one size.
    set_chunk(Chunk::Unset);
    leave(tightest(140));
    m.reset();
    m.expect_prompt(prompt.len());
    m.prefill(&prompt[..8500]).unwrap();
    let first = m.chunk_size();
    let l = m.prefill(&prompt[8500..]).unwrap();
    assert!(first < 8192 && m.chunk_size() == first, "{first}, then {}", m.chunk_size());
    same(&l, "in pieces");
    margin(0);
    drop(m);
    rusting_strata::deepseek::mat::dev_free();
    let ga = Gguf::open_with_moe_options(&path, rusting_strata::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap();
    set_chunk(Chunk::Dynamic(16384));
    let mut m = NemoModel::new(&ga).unwrap();
    let before = dev_chunk_lent();
    let (size, l) = read(&mut m);
    assert!(size == 16384 && dev_chunk_lent() > before, "with --arena: {size}, {} layers borrowed", dev_chunk_lent() - before);
    same(&l, "dynamic with --arena");
    // The prompt's first chunk found the cache empty. Experts it copied stay for the second, where the card has room.
    eprintln!("with --arena: {} experts copied for the second chunk", m.chunk_ran().off);
    assert!(m.chunk_ran().lent && m.chunk_ran().off < m.cfg.n_expert * m.cfg.n_layer / 2, "{:?}", m.chunk_ran());
    leave(tightest(100));
    let (size, l) = read(&mut m);
    margin(0);
    eprintln!("with --arena, 100 MiB left: chunks of {size}");
    same(&l, "dynamic with --arena on a full card");
    drop(m);
    rusting_strata::deepseek::mat::dev_free();
    set_chunk(Chunk::Unset);
    // SAFETY: ENV_LOCK held.
    unsafe { std::env::remove_var("STRATA_NEMO_FAST") };
    let _ = std::fs::remove_dir_all(&dir);
}

/// Whether `--lora` takes the tensor: the matrices the model multiplies with, outside the routed experts.
fn is_target(name: &str, dims: &[u64]) -> bool {
    dims.len() == 2 && !["hc_", "conv1d", "token_embd"].iter().any(|s| name.contains(s))
}

/// What a session ran on the card: prompt chunks, those of them that copied their experts after the routing, MoE layers of decode steps that
/// chose their experts there, and the MTP head's drafts and prompt rows.
type OnCard = [u64; 5];

const LORA_LONG: usize = 5;

/// The logits after every kind of step: a prompt of several chunks past the indexer's top-k, a piece below the on-card minimum, a few
/// tokens, single tokens; then a short prompt and tokens within the top-k, which decode on the card where it can, and a chunk that copies
/// its experts after the routing where there is an arena. With an MTP head also a token and its draft in one step, the token that takes
/// the draft's place, and more such pairs. Then the head's guesses, and what of all this ran on the card. Without `long` it leaves out
/// the first `LORA_LONG` steps, the ones past the top-k.
fn lora_session(m: &mut NemoModel, long: bool) -> (Vec<(&'static str, Vec<f32>)>, Vec<u32>, OnCard) {
    use rusting_strata::nemochonk::forward::{dev_chunks, routed};
    let at = || { let r = routed(); [dev_chunks() as u64, 0, r.layers, r.head_drafts, r.head_rows] };
    let (from, mut drafts) = (at(), vec![]);
    let mut out = vec![];
    if long {
        out.extend([("prompt of 2300 tokens", m.prefill(&toks(2300, 5)).unwrap()), ("piece of 30 tokens", m.prefill(&toks(30, 8)).unwrap()),
            ("piece of 3 tokens", m.prefill(&toks(3, 7)).unwrap()), ("token", m.step(5).unwrap()), ("token", m.step(9).unwrap())]);
        assert_eq!(out.len(), LORA_LONG);
        m.reset();
    }
    out.push(("prompt of 50 tokens", m.prefill(&toks(50, 5)).unwrap()));
    out.push(("token after it", m.step(11).unwrap()));
    out.push(("second token after it", m.step(12).unwrap()));
    m.force_way(Some(true));
    out.push(("chunk of 50 tokens", m.prefill(&toks(50, 6)).unwrap()));
    let late = m.chunk_ran().routed as u64;
    m.force_way(None);
    out.push(("token after the chunk", m.step(15).unwrap()));
    if m.has_mtp() {
        drafts.push(m.draft(13).unwrap());
        let (a, b) = m.verify(13, 20).unwrap();
        out.extend([("token with a draft", a), ("its draft", b), ("token in the draft's place", m.rollback(Some(24)).unwrap())]);
        for (t, d) in [(31, 7), (50, 66), (2, 41), (77, 18)] {
            drafts.push(m.draft(t).unwrap());
            let (a, b) = m.verify(t, d).unwrap();
            m.accept();
            out.extend([("another token with a draft", a), ("its draft", b)]);
        }
    }
    let mut ran = at();
    for (n, from) in ran.iter_mut().zip(from) { *n -= from; }
    ran[1] = late;
    (out, drafts, ran)
}

/// `--lora` (`nemochonk::lora`) against the same change made in the weights, W + m B A in F32, on the same backend, with random factors on every
/// dense matrix: on the CPU, and on every GPU backend here in fast mode, without it, and in fast mode with half of the matrices on the host and a
/// part of the experts on the CPU. The kernels have their own test in `lora.rs`, over all types and shapes. The dense matrices are F32, and BF16 on the FP8 grid as in the real file, this one with MXFP4 experts in an arena and the MTP head, so that a
/// card that can chooses the experts of a decode step itself. Two adapters add up, strength 0 gives the bits of no adapter, and so does the
/// model loaded after one with an adapter. With an adapter every step runs where it runs without. Each way of running is a process: it opens
/// the GPU path once. The CPU's are one a file and run beside those on a card, which follow one another.
/// `STRATA_TEST_BACKENDS` or `NEMO_TEST_BACKEND` leaves the other backends out; the CPU always runs.
#[test]
fn lora_at_run_time_matches_changed_weights() {
    const NAME: &str = "lora_at_run_time_matches_changed_weights";
    use rusting_strata::nemochonk::lora::set_loras;
    let Some(dir) = std::env::var_os("NEMO_TEST_LORA").map(std::path::PathBuf::from) else {
        let dir = std::env::temp_dir().join(format!("strata_nemochonk_lora_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = |n: String| dir.join(n);
        let (mut dense, mut all) = (0, 0);
        // Seeds and prompts under which no expert choice is near a tie: another rounding of the weights alone can turn one.
        for (f, grid, seed) in [("f32", false, [11, 12]), ("fp8", true, [22, 122])] {
            let make = |p: &std::path::Path, add: &HashMap<String, Vec<f32>>| build_with(p, 7, if grid { Exps::Mxfp4 } else { Exps::F32 }, NE, NUSED, LAT, NFE, true, grid, add);
            let base = file(format!("{f}.gguf"));
            make(&base, &HashMap::new());
            let g = Gguf::open(&base).unwrap();
            let mut names: Vec<String> = g.tensors.values().filter(|t| is_target(&t.name, &t.dims) && !t.name.starts_with("blk.4.")).map(|t| t.name.clone()).collect();
            names.sort();
            assert_eq!(names.len(), 46, "{names:?}");
            if !grid { dense = names.iter().map(|n| g.bytes(&g.tensors[n]).len()).sum(); }
            all = all.max(g.tensors.values().map(|t| g.bytes(t).len()).sum::<usize>());
            // One adapter on every matrix and one on a few, of ranks that are no multiple of anything.
            let mut d = write_lora(&file(format!("{f}-all.lora")), &g, &names, 5, 0.3, seed[0]);
            let few: Vec<String> = names.iter().step_by(3).cloned().collect();
            for (n, e) in write_lora(&file(format!("{f}-few.lora")), &g, &few, 70, 0.4, seed[1]) { for (d, e) in d.get_mut(&n).unwrap().iter_mut().zip(e) { *d += 0.5 * e; } }
            make(&file(format!("{f}-changed.gguf")), &d);
        }
        let mut ways: Vec<(String, Vec<(&str, String)>)> = ["f32", "fp8"].map(|f| (format!("cpu, {f}"), vec![("STRATA_DS_GPU", "0".into()), ("NEMO_TEST_FILE", f.into())])).into();
        // The runs on a card take their turn with the other tests of this file, as those do among themselves.
        let env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        rusting_strata::deepseek::mat::dev_free();
        let only = common::selected_backends().or_else(|| std::env::var("NEMO_TEST_BACKEND").ok().map(|b| vec![b]));
        for bk in ["vulkan", "hip", "cuda"] {
            if only.as_ref().is_some_and(|o| !o.iter().any(|b| b == bk)) { eprintln!("SKIP: {bk} (filtered)"); continue; }
            let route = match rusting_strata::backend::open(Some(bk), 0) { Ok(g) => g.nemo_dev_route_ok(), Err(e) => { eprintln!("SKIP: {bk}: {e:#}"); continue; } };
            let on = |more: &[(&'static str, String)]| [&[("STRATA_DS_GPU", "1".to_string()), ("STRATA_DS_BACKEND", bk.to_string())], more].concat();
            // Room for the whole model. Without a budget the expert cache takes most of the card's free memory.
            let room = ("STRATA_DS_GPU_EXPERTS", format!("{}", (all + (64 << 20)) as f64 / 1e9));
            ways.push((format!("{bk}, fast"), on(&[room.clone(), ("STRATA_NEMO_FAST", "1".into()), ("NEMO_TEST_ROUTE", (route as u8).to_string())])));
            ways.push((bk.into(), on(&[room])));
            // The budget bounds the routed experts alone.
            ways.push((format!("{bk}, fast, half of the matrices and a part of the experts on the CPU"), on(&[("STRATA_NEMO_FAST", "1".into()), ("NEMO_TEST_HOST", "2".into()), ("STRATA_DS_GPU_EXPERTS", format!("{}", dense as f64 / 2e9))])));
        }
        let command = |vars: Vec<(&str, String)>| {
            let mut c = std::process::Command::new(std::env::current_exe().unwrap());
            c.args(["--exact", NAME, "--nocapture"]).env("NEMO_TEST_LORA", &dir).env("STRATA_NEMO_CHUNK", "512").env("STRATA_FIXED_EXPERTS", "1").env("STRATA_NEMO_MTP_MIN_P", "0");
            // Two threads, as the servers in tests/serve.rs: these matrices are too small for more, and other tests run beside this one.
            c.env("RAYON_NUM_THREADS", "2");
            for v in ["STRATA_DS_BACKEND", "STRATA_NEMO_FAST", "STRATA_DS_GPU_EXPERTS", "NEMO_TEST_FILE"] { c.env_remove(v); }
            c.envs(vars);
            c
        };
        let mut bad = vec![];
        let mut done = |way: String, out: std::process::Output| {
            let err = String::from_utf8_lossy(&out.stderr);
            eprintln!("== {way}\n{err}");
            if !(out.status.success() && err.contains("lora: compared")) { bad.push(way); }
        };
        let (host, card): (Vec<_>, Vec<_>) = ways.into_iter().partition(|w| w.0.starts_with("cpu"));
        let beside: Vec<_> = host.into_iter().map(|(way, vars)| {
            let mut c = command(vars);
            (way, std::thread::spawn(move || c.output().unwrap()))
        }).collect();
        for (way, vars) in card { done(way, command(vars).output().unwrap()); }
        drop(env);
        for (way, run) in beside { done(way, run.join().unwrap()); }
        let _ = std::fs::remove_dir_all(&dir);
        return assert!(bad.is_empty(), "failed: {bad:?}");
    };
    let gpu = std::env::var("STRATA_DS_GPU").as_deref() == Ok("1");
    let file = |n: &str| dir.join(n);
    let spec = |n: &str, s: f32| (file(n).to_str().unwrap().to_string(), s);
    let run = |f: &str, loras: Vec<(String, f32)>, long: bool| {
        set_loras(loras);
        let g = Gguf::open_with_moe_options(&file(&format!("{f}.gguf")), rusting_strata::gguf::MoeOptions { arena: gpu && f.starts_with("fp8"), ..Default::default() }).unwrap();
        let mut m = NemoModel::new(&g).unwrap();
        if f.starts_with("fp8") { m.attach_mtp(&g).unwrap(); }
        let out = lora_session(&mut m, long);
        drop(m);
        rusting_strata::deepseek::mat::dev_free();
        out
    };
    let far = |a: &[f32], b: &[f32]| {
        let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / range
    };
    let same = |what: &str, a: &[(&str, Vec<f32>)], b: &[(&str, Vec<f32>)]| for ((step, a), (_, b)) in a.iter().zip(b) {
        assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "{step}: {what} changes the logits");
    };
    let mut bad: Vec<String> = vec![];
    // The first five steps are past the indexer's top-k. There a single step can be 0.005 off, a key at the border of the selection; the same
    // step is within 0.001 with a top-k that takes every key. Where the CPU runs MXFP4 experts, on 8-bit inputs, another rounding of these
    // moves a step as much, and with less room the model with F32 weights has other experts there.
    let most = |step: usize, on_cpu: bool| if step < 5 || on_cpu { 0.01 } else { 0.002 };
    let on_host = std::env::var("NEMO_TEST_HOST").map_or(0, |n| n.parse().unwrap());
    rusting_strata::nemochonk::forward::leave_on_host(on_host);
    let roomy = on_host == 0;
    // The steps past the top-k take seconds on the host and run only in fast mode, which has them on the card.
    let long = gpu && on_host == 0 && std::env::var_os("STRATA_NEMO_FAST").is_some();
    let first = if long { 0 } else { LORA_LONG };
    let only = std::env::var("NEMO_TEST_FILE").ok();
    for f in ["f32", "fp8"].into_iter().filter(|f| only.as_deref().is_none_or(|o| o == *f)) {
        let (plain, _, plain_ran) = run(f, vec![], long);
        if on_host == 0 { same("strength 0", &run(f, vec![spec(&format!("{f}-all.lora"), 0.0)], long).0, &plain); }
        let (got, drafts, ran) = run(f, vec![spec(&format!("{f}-all.lora"), 1.0), spec(&format!("{f}-few.lora"), 0.5)], long);
        if on_host == 0 { same("an adapter that is gone", &run(f, vec![], long).0, &plain); }
        let (here, here_drafts, _) = run(&format!("{f}-changed"), vec![], long);
        eprintln!("lora {f}: on the card {ran:?}, without an adapter {plain_ran:?}; the head guesses {drafts:?}, with the changed weights {here_drafts:?}");
        assert_eq!(ran, plain_ran, "{f}: an adapter moves steps to or from the card");
        // The three MoE layers of all eleven decode steps, and the head's five drafts.
        assert!(f != "fp8" || std::env::var("NEMO_TEST_ROUTE").as_deref() != Ok("1") || ran[1..4] == [1, 33, 5] && ran[0] > 0 && ran[4] > 0, "a way on the card did not run");
        assert!(on_host == 0 || ran == [0; 5], "{f}: steps all on the card, with matrices that are not");
        if drafts != here_drafts { bad.push(format!("{f}, the head's guesses")); }
        for (i, ((what, l), (_, here))) in got.iter().zip(&here).enumerate() {
            let (err, moved) = (far(l, here), far(&plain[i].1, here));
            eprintln!("lora {f}, {what}: {err:.5} of the logits' range from the changed weights, which moved them by {moved:.3}");
            if !(l.iter().all(|x| x.is_finite()) && err <= most(i + first, f == "fp8" && !(roomy && ran[2] > 0)) && moved > 10.0 * err) { bad.push(format!("{f}, {what}")); }
        }
    }
    assert!(bad.is_empty(), "too far from the changed weights: {bad:?}");
    // What cannot be applied is refused, with its name.
    let g = Gguf::open(&file("f32.gguf")).unwrap();
    let refused = |loras: Vec<(String, f32)>| { set_loras(loras); let e = format!("{:#}", NemoModel::new(&g).err().expect("an adapter that cannot be applied loads")); eprintln!("lora: refused: {e}"); e };
    write_lora(&file("one.lora"), &g, &["blk.1.ffn_up_shexp.weight".into()], 2, 0.1, 3);
    let bytes = std::fs::read(file("one.lora")).unwrap();
    let edited = |from: &str, to: &str| {
        assert_eq!(from.len(), to.len());
        let mut b = bytes.clone();
        for i in 0..b.len() - from.len() { if b[i..].starts_with(from.as_bytes()) { b[i..i + from.len()].copy_from_slice(to.as_bytes()); } }
        std::fs::write(file("bad.lora"), b).unwrap();
        vec![spec("bad.lora", 1.0)]
    };
    let target = "blk.1.ffn_up_shexp.weight";
    assert!(refused(edited(target, "blk.1.ffn_up_wrong.weight")).contains("blk.1.ffn_up_wrong.weight"));
    assert!(refused(edited(target, "blk.01.ffn_up_exps.weight")).contains("routed experts"));
    assert!(refused(edited(target, "blk.00.ssm_conv1d.weight_")).contains("no matrix named"));
    // The MTP head has no adapters.
    assert!(refused(edited(target, "blk.4.ffn_up_shexp.weight")).contains("blk.4.ffn_up_shexp.weight"));
    // Another matrix's shape, and at strength 0 too: a wrong file is a wrong file.
    assert!(refused(edited(target, "blk.1.ffn_dn_shexp.weight")).contains("blk.1.ffn_dn_shexp.weight"));
    let wrong = edited("blk.1.ffn_up_shexp.weight", "blk.1.indexer.proj.weight");
    assert!(refused(vec![(wrong[0].0.clone(), 0.0)]).contains("the adapter's"));
    // Something beside A and B: a magnitude, as DoRA has it.
    assert!(!refused(edited("lora_b", "lora_m")).is_empty());
    set_loras(vec![]);
    drop(g);
    eprintln!("lora: compared");
}

/// `tools/convert_nemochonk_lora.py` on a PEFT adapter with names of both kinds: every target of the model gets the change the adapter makes
/// in the checkpoint, whose k, v and beta of a recurrent block have their rows by [head][update] where the GGUF has them by [update][head].
/// rsLoRA, and a target with an alpha and one with a rank of its own.
#[test]
fn a_peft_adapter_converts() {
    let tool = concat!(env!("CARGO_MANIFEST_DIR"), "/tools/convert_nemochonk_lora.py");
    if !std::process::Command::new("python3").args(["-c", "import numpy"]).output().is_ok_and(|o| o.status.success()) { return eprintln!("skip: no python3 with numpy"); }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_peft_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (model, out) = (dir.join("m.gguf"), dir.join("out.gguf"));
    build(&model);
    // (module, rank, alpha, its matrices with their rows and, by [head][update], the rows a head has in an update).
    type Parts = &'static [(&'static str, usize, Option<usize>)];
    let modules: [(&str, usize, f32, Parts); 4] = [
        ("model.layers.0.mixer.in_proj_qkv", 2, 6.0, &[("blk.0.attn_q", NH_GDP * DK, None), ("blk.0.attn_k", 3 * NH_GDP * DK, Some(DK)), ("blk.0.attn_v", 3 * NH_GDP * DV, Some(DV))]),
        // The checkpoint counts the mixer and the FFN of a block as a layer each.
        ("layers.2.attention.wq", 2, 3.0, &[("blk.1.attn_q", NH * HD, None)]),
        ("layers.3.shared_experts.w1", 2, 6.0, &[("blk.1.ffn_up_shexp", NFE, None)]),
        ("layers.4.attention.w_beta", 3, 6.0, &[("blk.2.ssm_beta", 3 * NH_GDP, Some(1))]),
    ];
    std::fs::write(dir.join("adapter_config.json"), r#"{"peft_type": "LORA", "r": 2, "lora_alpha": 6, "use_rslora": true, "alpha_pattern": {"attention.wq": 3}, "rank_pattern": {"attention.w_beta": 3}}"#).unwrap();
    let value = |k: usize, i: usize| ((i * 37 + k * 11 + i / 7) % 101) as f32 / 50.0 - 1.0;
    let (mut head, mut data, mut want) = (serde_json::Map::new(), Vec::<u8>::new(), HashMap::new());
    for (k, (module, rank, alpha, parts)) in modules.iter().enumerate() {
        let rows: usize = parts.iter().map(|p| p.1).sum();
        let (a, b): (Vec<f32>, Vec<f32>) = ((0..rank * N).map(|i| value(k, i)).collect(), (0..rows * rank).map(|i| value(k + 9, i)).collect());
        for (n, shape, v) in [("A", [*rank, N], &a), ("B", [rows, *rank], &b)] {
            let at = data.len();
            data.extend(v.iter().flat_map(|v| v.to_le_bytes()));
            head.insert(format!("base_model.model.{module}.lora_{n}.weight"), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [at, data.len()]}));
        }
        let m = alpha / (*rank as f32).sqrt();
        let change = |row: usize| -> Vec<f32> { (0..N).map(|c| m * (0..*rank).map(|r| b[row * rank + r] * a[r * N + c]).sum::<f32>()).collect() };
        let mut first = 0;
        for &(name, rows, each) in *parts {
            let from = |row: usize| match each { None => row, Some(d) => { let (u, h) = (row / d / NH_GDP, row / d % NH_GDP); (h * 3 + u) * d + row % d } };
            want.insert(format!("{name}.weight"), (0..rows).flat_map(|r| change(first + from(r))).collect::<Vec<f32>>());
            first += rows;
        }
    }
    let write = |head: &serde_json::Map<String, serde_json::Value>| {
        let h = serde_json::Value::from(head.clone()).to_string();
        std::fs::write(dir.join("adapter_model.safetensors"), [&(h.len() as u64).to_le_bytes(), h.as_bytes(), &data].concat()).unwrap();
        std::process::Command::new("python3").arg(tool).args([&dir, &model, &out]).output().unwrap()
    };
    let o = write(&head);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let l = rusting_strata::model::load_lora(out.to_str().unwrap(), 1.0).unwrap();
    assert_eq!(l.entries.len(), want.len());
    for (name, want) in &want {
        let e = &l.entries[name];
        for (i, w) in want.iter().enumerate() {
            let got = l.alpha / e.rank as f32 * (0..e.rank).map(|r| e.b[0][i / N * e.rank + r] * e.a[0][r * N + i % N]).sum::<f32>();
            assert!((got - w).abs() < 1e-4, "{name}, row {}, column {}: {got}, not {w}", i / N, i % N);
        }
    }
    // A module the model has no place for is an error, not left out.
    for n in ["A", "B"] { let t = head.remove(&format!("base_model.model.layers.3.shared_experts.w1.lora_{n}.weight")).unwrap(); head.insert(format!("base_model.model.layers.3.shared_experts.w9.lora_{n}.weight"), t); }
    let o = write(&head);
    assert!(!o.status.success() && String::from_utf8_lossy(&o.stderr).contains("shared_experts.w9"));
    let _ = std::fs::remove_dir_all(&dir);
}
