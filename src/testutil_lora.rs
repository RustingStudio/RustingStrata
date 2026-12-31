//! Fixtures of the LoRA tests: a tiny model with every kind of dense matrix, and adapters for it.

use crate::gguf::Gguf;
use std::collections::HashMap;
use std::path::Path;

/// Write a tiny hybrid model to `path`: a DeltaNet block with its projections stored as one (`attn_qkv_gate`, `ssm_beta_alpha`), one with the
/// interleaved `ssm_ba`, and an attention block, each with a shared expert and 4 routed ones, all in use: no near tie in the
/// routing turns a rounding into another expert. With `hc` it is a qwen4exp with
/// hyper-connections, whose `hc_*_down_inject` are one matrix too, else a qwen3next. The matrices are F32, or Q8_0 with `q8`; `add` changes
/// those it names by that much. The widths are the ones the int8 GEMM takes.
pub(crate) fn make_hybrid(path: &Path, hc: bool, q8: bool, add: &HashMap<String, Vec<f32>>) {
    const N: u64 = 128;
    const VOCAB: u64 = 64;
    // Keys, values and their widths; a gate, q and k of every group: 512 + 256 rows in `attn_qkv_gate`.
    let (nk, nv, dk, inner) = (2u64, 4u64, 64u64, 256u64);
    let channels = inner + 2 * nk * dk;
    let (heads, hd, ff, streams, rank) = (2u64, 64u64, 128u64, 4u64, 64u64);
    let arch = if hc { "qwen4exp" } else { "qwen3next" };
    let s = |b: &mut Vec<u8>, v: &str| { b.extend((v.len() as u64).to_le_bytes()); b.extend(v.as_bytes()); };
    let (mut kv, mut n_kv) = (Vec::new(), 1u64);
    s(&mut kv, "general.architecture");
    kv.extend(8u32.to_le_bytes());
    s(&mut kv, arch);
    let mut ints = vec![("block_count", 3), ("embedding_length", N), ("feed_forward_length", ff), ("attention.head_count", heads), ("attention.head_count_kv", 1),
        ("attention.key_length", hd), ("expert_count", 4), ("expert_used_count", 4), ("expert_feed_forward_length", ff), ("expert_shared_feed_forward_length", ff),
        ("full_attention_interval", 3), ("ssm.conv_kernel", 4), ("ssm.state_size", dk), ("ssm.group_count", nk), ("ssm.time_step_rank", nv), ("ssm.inner_size", inner)];
    if hc { ints.extend([("hyper_connection.count", streams), ("hyper_connection.low_rank", rank)]); }
    for (k, v) in ints { s(&mut kv, &format!("{arch}.{k}")); kv.extend(4u32.to_le_bytes()); kv.extend((v as u32).to_le_bytes()); n_kv += 1; }
    s(&mut kv, &format!("{arch}.attention.layer_norm_rms_epsilon"));
    kv.extend(6u32.to_le_bytes());
    kv.extend(1e-6f32.to_le_bytes());
    n_kv += 1;

    let (mut hdr, mut body, mut n, mut seed) = (Vec::new(), Vec::<u8>::new(), 0u64, 11u32);
    // `size` 0: a vector of values about 1.
    let mut t = |name: String, dims: &[u64], size: f32| {
        let mut v: Vec<f32> = (0..dims.iter().product()).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let r = (seed >> 8) as f32 / 8388608.0 - 1.0;
            if size == 0.0 { 1.0 + 0.1 * r } else { size * r }
        }).collect();
        let quantized = q8 && dims.len() > 1 && dims[0] % 32 == 0;
        // Q8_0 blocks: an f16 scale and 32 int8. The change goes on top of the values the file holds.
        let d = half::f16::from_f32(size / 127.0);
        if quantized { for v in &mut v { *v = (*v / d.to_f32()).round() * d.to_f32(); } }
        let changed = add.get(&name);
        if let Some(a) = changed { for (v, a) in v.iter_mut().zip(a) { *v += a; } }
        s(&mut hdr, &name);
        hdr.extend((dims.len() as u32).to_le_bytes());
        for d in dims { hdr.extend(d.to_le_bytes()); }
        let quantized = quantized && changed.is_none();
        hdr.extend((if quantized { 8u32 } else { 0 }).to_le_bytes());
        hdr.extend((body.len() as u64).to_le_bytes());
        if quantized {
            for b in v.chunks_exact(32) { body.extend(d.to_le_bytes()); body.extend(b.iter().map(|v| (v / d.to_f32()).round() as i8 as u8)); }
        } else { body.extend(v.iter().flat_map(|v| v.to_le_bytes())); }
        body.resize(body.len().next_multiple_of(32), 0);
        n += 1;
    };
    t("token_embd.weight".into(), &[N, VOCAB], 0.3);
    t("output.weight".into(), &[N, VOCAB], 0.2);
    if hc {
        t("output_hc_norm.weight".into(), &[streams * N], 0.0);
        t("output_hc_down.weight".into(), &[streams * N, rank], 0.08);
        t("output_hc_up.weight".into(), &[rank, streams * N], 0.08);
    } else { t("output_norm.weight".into(), &[N], 0.0); }
    for il in 0..3 {
        let b = |s: &str| format!("blk.{il}.{s}");
        if hc {
            for site in ["attn", "ffn"] {
                t(b(&format!("hc_{site}_norm.weight")), &[streams * N], 0.0);
                t(b(&format!("hc_{site}_down_inject.weight")), &[streams * N, rank + streams], 0.08);
                t(b(&format!("hc_{site}_up.weight")), &[rank, streams * N], 0.08);
            }
        } else {
            t(b("attn_norm.weight"), &[N], 0.0);
            t(b("post_attention_norm.weight"), &[N], 0.0);
        }
        if il < 2 {
            if il == 0 {
                t(b("attn_qkv_gate.weight"), &[N, channels + inner], 0.15);
                t(b("ssm_beta_alpha.weight"), &[N, 2 * nv], 0.15);
            } else {
                t(b("attn_qkv.weight"), &[N, channels], 0.15);
                t(b("attn_gate.weight"), &[N, inner], 0.15);
                t(b("ssm_ba.weight"), &[N, 2 * nv], 0.15);
            }
            t(b("ssm_conv1d.weight"), &[4, channels], 0.4);
            t(b("ssm_dt.bias"), &[nv], 0.2);
            t(b("ssm_a"), &[nv], 0.2);
            t(b("ssm_norm.weight"), &[inner / nv], 0.0);
            t(b("ssm_out.weight"), &[inner, N], 0.15);
        } else {
            t(b("attn_q.weight"), &[N, 2 * heads * hd], 0.15);
            t(b("attn_k.weight"), &[N, hd], 0.15);
            t(b("attn_v.weight"), &[N, hd], 0.15);
            t(b("attn_q_norm.weight"), &[hd], 0.0);
            t(b("attn_k_norm.weight"), &[hd], 0.0);
            t(b("attn_output.weight"), &[heads * hd, N], 0.15);
        }
        t(b("ffn_gate_inp.weight"), &[N, 4], 0.3);
        for (kind, from, to) in [("gate", N, ff), ("up", N, ff), ("down", ff, N)] {
            t(b(&format!("ffn_{kind}_exps.weight")), &[from, to, 4], 0.15);
            t(b(&format!("ffn_{kind}_shexp.weight")), &[from, to], 0.15);
        }
        t(b("ffn_gate_inp_shexp.weight"), &[N, 1], 0.15);
    }
    let mut f = b"GGUF".to_vec();
    f.extend(3u32.to_le_bytes());
    f.extend(n.to_le_bytes());
    f.extend(n_kv.to_le_bytes());
    f.extend(kv);
    f.extend(hdr);
    f.resize(f.len().next_multiple_of(32), 0);
    f.extend(body);
    std::fs::write(path, f).unwrap();
}

/// The matrices of `g` a LoRA can name, outside the routed experts and the token embedding.
pub(crate) fn dense_targets(g: &Gguf) -> Vec<String> {
    let mut v: Vec<String> = g.tensors.values().filter(|t| t.dims.len() == 2 && !["_exps", "token_embd", "conv1d"].iter().any(|s| t.name.contains(s))).map(|t| t.name.clone()).collect();
    v.sort();
    v
}

/// Write a LoRA in GGUF for the matrices `names` of `g`: random F32 factors of rank `rank`, whose change is about `size` of the matrix's own
/// values. Returns that change, `alpha / rank * B A`, by name.
pub(crate) fn write_lora(path: &Path, g: &Gguf, names: &[String], rank: usize, size: f32) -> HashMap<String, Vec<f32>> {
    const ALPHA: f32 = 3.0;
    let s = |b: &mut Vec<u8>, v: &str| { b.extend((v.len() as u64).to_le_bytes()); b.extend(v.as_bytes()); };
    let (mut head, mut data, mut out, mut seed) = (b"GGUF".to_vec(), Vec::<u8>::new(), HashMap::new(), 7 + rank as u32);
    head.extend(3u32.to_le_bytes());
    head.extend((2 * names.len() as u64).to_le_bytes());
    head.extend(1u64.to_le_bytes());
    s(&mut head, "adapter.lora.alpha");
    head.extend(6u32.to_le_bytes());
    head.extend(ALPHA.to_le_bytes());
    let mut rnd = |n: usize, size: f32| -> Vec<f32> { (0..n).map(|_| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); size * ((seed >> 8) as f32 / 8388608.0 - 1.0) }).collect() };
    for name in names {
        let t = &g.tensors[name];
        let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        let w = crate::weights::Tensor { ty: crate::quant::GgmlType::from_u32(t.ty).unwrap(), cols, rows, data: g.bytes(t), scale: 1.0 }.to_f32();
        let rms = (w.iter().map(|v| v * v).sum::<f32>() / w.len() as f32).sqrt();
        // The entries of B A have variance rank / 9.
        let (a, b) = (rnd(rank * cols, 1.0), rnd(rows * rank, 3.0 * size * rms / (rank as f32).sqrt() / (ALPHA / rank as f32)));
        out.insert(name.clone(), (0..rows * cols).map(|i| ALPHA / rank as f32 * (0..rank).map(|k| b[i / cols * rank + k] * a[k * cols + i % cols]).sum::<f32>()).collect());
        for (suffix, dims, v) in [("lora_a", [cols, rank], a), ("lora_b", [rank, rows], b)] {
            s(&mut head, &format!("{name}.{suffix}"));
            head.extend(2u32.to_le_bytes());
            for d in dims { head.extend((d as u64).to_le_bytes()); }
            head.extend(0u32.to_le_bytes());
            head.extend((data.len() as u64).to_le_bytes());
            data.extend(v.iter().flat_map(|v| v.to_le_bytes()));
            data.resize(data.len().next_multiple_of(32), 0);
        }
    }
    head.resize(head.len().next_multiple_of(32), 0);
    head.extend(data);
    std::fs::write(path, head).unwrap();
    out
}
