mod common;
use rusting_strata::{config::{LayerKind, ModelConfig}, gguf::Gguf, weights::{Tensor, Weights}};

fn w_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

#[test]
fn parses_synthetic_file() {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(1u64.to_le_bytes()); // tensors
    b.extend(2u64.to_le_bytes()); // kv
    w_str(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    w_str(&mut b, "qwen35moe");
    w_str(&mut b, "qwen35moe.block_count");
    b.extend(4u32.to_le_bytes());
    b.extend(41u32.to_le_bytes());
    w_str(&mut b, "t");
    b.extend(2u32.to_le_bytes());
    b.extend(4u64.to_le_bytes());
    b.extend(2u64.to_le_bytes());
    b.extend(0u32.to_le_bytes()); // F32
    b.extend(0u64.to_le_bytes()); // offset
    while b.len() % 32 != 0 { b.push(0); }
    for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] { b.extend(v.to_le_bytes()); }
    let p = std::env::temp_dir().join(format!("strata-{}-syn.gguf", std::process::id()));
    std::fs::write(&p, &b).unwrap();
    let g = Gguf::open(&p).unwrap();
    std::fs::remove_file(&p).ok();
    // Cut 4 bytes off the tensor data: a clean error, not a panic in `bytes`. A new path, since `g` maps the file.
    let cut = p.with_extension("cut.gguf");
    std::fs::write(&cut, &b[..b.len() - 4]).unwrap();
    let e = Gguf::open(&cut).err().unwrap();
    std::fs::remove_file(&cut).ok();
    assert!(format!("{e}").contains("GGUF truncated (tensor t "), "{e}");
    assert_eq!(g.get("general.architecture").unwrap().as_str(), Some("qwen35moe"));
    assert_eq!(g.get("qwen35moe.block_count").unwrap().as_u64(), Some(41));
    let t = &g.tensors["t"];
    assert_eq!(t.dims, vec![4, 2]);
    let bytes = g.bytes(t);
    assert_eq!(bytes.len(), 32);
    assert_eq!(f32::from_le_bytes(bytes[28..32].try_into().unwrap()), 8.0);
}

#[test]
fn real_file_config() {
    let Some(p) = common::model_path().filter(|p| common::is_default_model(p)) else { return };
    let g = Gguf::open(&p).unwrap();
    let c = ModelConfig::from_gguf(&g).unwrap();
    assert_eq!(c.arch, "qwen35moe");
    assert_eq!((c.n_layer, c.n_nextn, c.n_embd, c.n_head, c.n_head_kv, c.head_dim), (40, 1, 2048, 16, 2, 256));
    assert_eq!((c.n_expert, c.n_expert_used, c.n_ff_exp, c.n_ff_shexp), (256, 8, 512, 512));
    assert_eq!((c.ssm_d_inner, c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank, c.ssm_conv), (4096, 128, 16, 32, 4));
    assert_eq!((c.n_rot, c.n_vocab), (64, 248320));
    assert_eq!(&c.layers[..4], &[LayerKind::Delta, LayerKind::Delta, LayerKind::Delta, LayerKind::Attn]);
    assert!(c.q_gate && !c.k_interleave);
    // IQ3_XXS: 98 bytes per 256 elements; [512, 2048, 256].
    assert_eq!(g.bytes(&g.tensors["blk.0.ffn_down_exps.weight"]).len(), 2048 * 256 * 2 * 98);
}

/// Arch-table fields of whichever model STRATA_MODEL names; canonical tensor names resolve through the aliases.
#[test]
fn arch_table_fields() {
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let c = ModelConfig::from_gguf(&g).unwrap();
    let attn = c.layers.iter().filter(|&&k| k == LayerKind::Attn).count();
    assert_eq!(c.layers.len(), c.n_layer);
    match c.arch.as_str() {
        "qwen3" | "qwen3moe" => assert!(attn == c.n_layer && !c.q_gate && !c.k_interleave && c.ssm_dv() == 0),
        "qwen3next" => assert!(attn == c.n_layer / 4 && c.q_gate && c.k_interleave),
        _ => assert!(attn == c.n_layer / 4 && c.q_gate && !c.k_interleave),
    }
    let w = Weights::new(&g).unwrap();
    w.layer(0, "post_attention_norm.weight").unwrap();
    w.layer(c.n_layer - 1, "post_attention_norm.weight").unwrap();
}

/// qwen3next fuses beta and alpha in `ssm_ba`: per key head group, r = nv / nk beta rows, then r alpha rows.
#[test]
fn qwen3next_ssm_ba_split() {
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let c = ModelConfig::from_gguf(&g).unwrap();
    if c.arch != "qwen3next" { return; }
    let w = Weights::new(&g).unwrap();
    let (ba, b, a) = (w.layer(0, "ssm_ba.weight").unwrap(), w.layer(0, "ssm_beta.weight").unwrap(), w.layer(0, "ssm_alpha.weight").unwrap());
    assert_eq!((b.rows, a.rows, b.cols, a.cols), (c.ssm_dt_rank, c.ssm_dt_rank, ba.cols, ba.cols));
    let row = |t: &Tensor, i: usize| { let mut v = vec![0f32; t.cols]; t.row(i, &mut v); v };
    let r = c.ssm_dt_rank / c.ssm_n_group;
    for grp in 0..c.ssm_n_group {
        for j in 0..r {
            assert_eq!(row(&b, grp * r + j), row(&ba, grp * 2 * r + j), "beta group {grp} row {j}");
            assert_eq!(row(&a, grp * r + j), row(&ba, grp * 2 * r + r + j), "alpha group {grp} row {j}");
        }
    }
}

/// Minimal qwen3next file: u32 metadata (plus the rms epsilon) and F32 tensors.
fn qwen3next_syn(tag: &str, kv: &[(&str, u32)], tensors: &[(&str, [u64; 2])]) -> Gguf {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((kv.len() as u64 + 2).to_le_bytes());
    w_str(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    w_str(&mut b, "qwen3next");
    w_str(&mut b, "qwen3next.attention.layer_norm_rms_epsilon");
    b.extend(6u32.to_le_bytes());
    b.extend(1e-6f32.to_le_bytes());
    for (k, v) in kv {
        w_str(&mut b, &format!("qwen3next.{k}"));
        b.extend(4u32.to_le_bytes());
        b.extend(v.to_le_bytes());
    }
    let mut off = 0u64;
    for (name, dims) in tensors {
        w_str(&mut b, name);
        b.extend(2u32.to_le_bytes());
        for d in dims { b.extend(d.to_le_bytes()); }
        b.extend(0u32.to_le_bytes()); // F32
        b.extend(off.to_le_bytes());
        off += (dims[0] * dims[1] * 4).next_multiple_of(32);
    }
    while b.len() % 32 != 0 { b.push(0); }
    b.resize(b.len() + off as usize, 0);
    let p = std::env::temp_dir().join(format!("strata-{}-{tag}.gguf", std::process::id()));
    std::fs::write(&p, &b).unwrap();
    let g = Gguf::open(&p).unwrap();
    std::fs::remove_file(&p).ok();
    g
}

/// Malformed DeltaNet metadata or a mis-sized `ssm_ba` is an error, not a divide by zero or an out of bounds kernel read.
#[test]
fn rejects_bad_ssm_dims() {
    let kv = |groups: u32| [("block_count", 4), ("embedding_length", 8), ("attention.head_count", 2), ("attention.head_count_kv", 1),
        ("ssm.inner_size", 8), ("ssm.state_size", 4), ("ssm.group_count", groups), ("ssm.time_step_rank", 4), ("ssm.conv_kernel", 4)];
    let emb = ("token_embd.weight", [8, 16]);
    for groups in [0, 3, 8] {
        let g = qwen3next_syn("ssm", &kv(groups), &[emb]);
        assert!(ModelConfig::from_gguf(&g).is_err(), "group_count {groups}");
    }
    let ok = qwen3next_syn("ssm-ok", &kv(2), &[emb, ("blk.0.ssm_ba.weight", [8, 8])]);
    Weights::new(&ok).unwrap();
    let bad = qwen3next_syn("ssm-ba", &kv(2), &[emb, ("blk.0.ssm_ba.weight", [8, 6])]);
    assert!(Weights::new(&bad).is_err());
}

/// One shard: `split.count` (u16) = 2 and one 4-float F32 tensor `name` holding `v`.
fn shard(name: &str, v: f32) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    b.extend(1u64.to_le_bytes());
    w_str(&mut b, "split.count");
    b.extend(2u32.to_le_bytes());
    b.extend(2u16.to_le_bytes());
    w_str(&mut b, name);
    b.extend(1u32.to_le_bytes());
    b.extend(4u64.to_le_bytes());
    b.extend(0u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    while b.len() % 32 != 0 { b.push(0); }
    for _ in 0..4 { b.extend(v.to_le_bytes()); }
    b
}

/// One 4-float F32 tensor `name` holding `v`, with optional `split.count` / `split.no` (u16) metadata.
fn shard_meta(name: &str, v: f32, count: Option<u16>, no: Option<u16>) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(1u64.to_le_bytes()); // tensors
    b.extend(((count.is_some() as u64) + (no.is_some() as u64)).to_le_bytes()); // kv
    if let Some(count) = count { w_str(&mut b, "split.count"); b.extend(2u32.to_le_bytes()); b.extend(count.to_le_bytes()); }
    if let Some(no) = no { w_str(&mut b, "split.no"); b.extend(2u32.to_le_bytes()); b.extend(no.to_le_bytes()); }
    w_str(&mut b, name);
    b.extend(1u32.to_le_bytes());
    b.extend(4u64.to_le_bytes());
    b.extend(0u32.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    while b.len() % 32 != 0 { b.push(0); }
    for _ in 0..4 { b.extend(v.to_le_bytes()); }
    b
}

/// A two-shard file carrying `split.no`; `shard()` itself emits no `split.no`.
fn shard_no(name: &str, v: f32, no: u16) -> Vec<u8> { shard_meta(name, v, Some(2), Some(no)) }

#[test]
fn opens_split_model() {
    let d = std::env::temp_dir().join(format!("strata-{}-split", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let (p1, p2) = (d.join("m-00001-of-00002.gguf"), d.join("m-00002-of-00002.gguf"));
    std::fs::write(&p1, shard("a", 1.5)).unwrap();
    std::fs::write(&p2, shard("b", 2.5)).unwrap();
    let g = Gguf::open(&p1).unwrap();
    let e = Gguf::open(&p2).err().unwrap();
    std::fs::remove_file(&p1).ok();
    std::fs::remove_file(&p2).ok();
    std::fs::remove_dir(&d).ok();
    assert!(format!("{e}").contains("open its first shard"), "{e}");
    for (n, v) in [("a", 1.5f32), ("b", 2.5)] {
        assert_eq!(f32::from_le_bytes(g.bytes(&g.tensors[n])[12..16].try_into().unwrap()), v, "{n}");
    }
}

/// The second shard is in another folder and `--ple` names it; both shards carry their real `split.no`.
#[test]
fn split_shard_from_ple() {
    let d = std::env::temp_dir().join(format!("strata-{}-split-ple", std::process::id()));
    std::fs::create_dir_all(d.join("x")).unwrap();
    let (p1, p2) = (d.join("m-00001-of-00002.gguf"), d.join("x/m-00002-of-00002.gguf"));
    std::fs::write(&p1, shard_no("a", 1.5, 0)).unwrap();
    std::fs::write(&p2, shard_no("b", 2.5, 1)).unwrap();
    let e = Gguf::open_with_ple(&p1, Default::default(), None).err().unwrap();
    let g = Gguf::open_with_ple(&p1, Default::default(), Some(p2));
    assert!(format!("{e:#}").contains("--ple"), "{e:#}");
    assert_eq!(g.unwrap().tensors.len(), 2);
    std::fs::remove_dir_all(&d).ok();

    // A real last shard in another folder still loads; `--ple` is used once for the one missing shard.
    let d = std::env::temp_dir().join(format!("strata-{}-split-ple-last", std::process::id()));
    std::fs::create_dir_all(d.join("x")).unwrap();
    let p1 = d.join("m-00001-of-00003.gguf");
    let p3 = d.join("x/m-00003-of-00003.gguf");
    std::fs::write(&p1, shard_meta("a", 1.5, Some(3), Some(0))).unwrap();
    std::fs::write(&d.join("m-00002-of-00003.gguf"), shard_meta("b", 2.5, Some(3), Some(1))).unwrap();
    std::fs::write(&p3, shard_meta("c", 3.5, Some(3), Some(2))).unwrap();
    let g = Gguf::open_with_ple(&p1, Default::default(), Some(p3)).unwrap();
    std::fs::remove_dir_all(&d).ok();
    assert_eq!(g.tensors.len(), 3);
}

/// A missing shard is skipped when `--ple` names a file with the n-gram table that is not that shard.
#[test]
fn split_shard_from_ple_standalone_ngram() {
    let d = std::env::temp_dir().join(format!("strata-{}-split-ple-ngram", std::process::id()));
    std::fs::create_dir_all(d.join("x")).unwrap();
    let p1 = d.join("m-00001-of-00002.gguf");
    let ple = d.join("x/standalone-q8-ngram.gguf");
    std::fs::write(&p1, shard_no("a", 1.5, 0)).unwrap();
    std::fs::write(&ple, shard_meta("per_layer_token_embd.weight", 2.5, None, Some(0))).unwrap();
    let g = Gguf::open_with_ple(&p1, Default::default(), Some(ple.clone())).unwrap();
    std::fs::remove_dir_all(&d).ok();
    assert_eq!(g.tensors.len(), 2);
    assert_eq!(f32::from_le_bytes(g.bytes(&g.tensors["a"])[12..16].try_into().unwrap()), 1.5);
    assert_eq!(f32::from_le_bytes(g.bytes(&g.tensors["per_layer_token_embd.weight"])[12..16].try_into().unwrap()), 2.5);
    assert_eq!(g.file_of(&g.tensors["per_layer_token_embd.weight"]).0, ple.as_path());
}

/// The skipped shard can be any one of them, and the later shards still load.
#[test]
fn skips_a_missing_middle_shard_with_ple() {
    let d = std::env::temp_dir().join(format!("strata-{}-split-ple-middle", std::process::id()));
    std::fs::create_dir_all(d.join("x")).unwrap();
    let (p1, p3) = (d.join("m-00001-of-00003.gguf"), d.join("m-00003-of-00003.gguf"));
    let ple = d.join("x/standalone-q8-ngram.gguf");
    std::fs::write(&p1, shard_meta("a", 1.5, Some(3), Some(0))).unwrap();
    std::fs::write(&p3, shard_meta("c", 3.5, Some(3), Some(2))).unwrap();
    std::fs::write(&ple, shard_meta("per_layer_token_embd.weight", 2.5, None, Some(0))).unwrap();
    let g = Gguf::open_with_ple(&p1, Default::default(), Some(ple.clone())).unwrap();
    std::fs::remove_dir_all(&d).ok();
    assert_eq!(g.tensors.len(), 3);
    assert_eq!(f32::from_le_bytes(g.bytes(&g.tensors["c"])[12..16].try_into().unwrap()), 3.5);
    assert_eq!(g.file_of(&g.tensors["c"]).0, p3.as_path());
    assert_eq!(g.file_of(&g.tensors["per_layer_token_embd.weight"]).0, ple.as_path());
}

/// `split.no = 0` alone is not enough: the `--ple` file must actually hold the n-gram table.
#[test]
fn rejects_ple_without_ngram_tensor() {
    let d = std::env::temp_dir().join(format!("strata-{}-split-ple-no-tensor", std::process::id()));
    std::fs::create_dir_all(d.join("x")).unwrap();
    let p1 = d.join("m-00001-of-00002.gguf");
    let ple = d.join("x/not-a-ple.gguf");
    std::fs::write(&p1, shard_no("a", 1.5, 0)).unwrap();
    std::fs::write(&ple, shard_meta("b", 2.5, None, Some(0))).unwrap();
    let e = Gguf::open_with_ple(&p1, Default::default(), Some(ple)).err().unwrap();
    std::fs::remove_dir_all(&d).ok();
    assert!(format!("{e:#}").contains("not shard 2 of 2"), "{e:#}");
}

/// A table file cut from another split set (any `split.no`, other tensors in it) gives only its table.
#[test]
fn ple_from_another_split_set_gives_only_its_table() {
    let d = std::env::temp_dir().join(format!("strata-{}-split-ple-bad-no", std::process::id()));
    std::fs::create_dir_all(d.join("x")).unwrap();
    let p1 = d.join("m-00001-of-00002.gguf");
    let ple = d.join("x/other-00003-of-00003.gguf");
    std::fs::write(&p1, shard_no("a", 1.5, 0)).unwrap();
    std::fs::write(&ple, shard_meta("per_layer_token_embd.weight", 2.5, Some(3), Some(2))).unwrap();
    let g = Gguf::open_with_ple(&p1, Default::default(), Some(ple.clone())).unwrap();
    std::fs::remove_dir_all(&d).ok();
    assert_eq!(g.tensors.len(), 2);
    assert_eq!(g.file_of(&g.tensors["per_layer_token_embd.weight"]).0, ple.as_path());
}

/// When a split model's PLE-only sibling shard still exists next to shard 1 (e.g. copied to SSD while the original
/// stays on HDD), `--ple` replaces it directly without loading the sibling copy (#220).
#[test]
fn ple_replaces_existing_ple_only_sibling_shard() {
    let d = std::env::temp_dir().join(format!("strata-{}-split-ple-sibling", std::process::id()));
    std::fs::create_dir_all(d.join("ssd")).unwrap();
    let p1 = d.join("m-00001-of-00002.gguf");
    let hdd_p2 = d.join("m-00002-of-00002.gguf");
    let ssd_p2 = d.join("ssd/m-00002-of-00002.gguf");
    let ssd_standalone = d.join("ssd/standalone-engram.gguf");
    let bad_ple = d.join("ssd/not-engram.gguf");
    std::fs::write(&p1, shard_no("a", 1.5, 0)).unwrap();
    std::fs::write(&hdd_p2, shard_no("per_layer_token_embd.weight", 2.5, 1)).unwrap();
    std::fs::write(&ssd_p2, shard_no("per_layer_token_embd.weight", 9.5, 1)).unwrap();
    std::fs::write(&ssd_standalone, shard_meta("per_layer_token_embd.weight", 7.5, None, Some(0))).unwrap();
    std::fs::write(&bad_ple, shard_no("b", 4.5, 1)).unwrap();

    // Matching split.no copy on SSD replaces sibling copy on HDD.
    let g = Gguf::open_with_ple(&p1, Default::default(), Some(ssd_p2.clone())).unwrap();
    assert_eq!(g.tensors.len(), 2);
    assert_eq!(g.file_of(&g.tensors["per_layer_token_embd.weight"]).0, ssd_p2.as_path());
    assert_eq!(f32::from_le_bytes(g.bytes(&g.tensors["per_layer_token_embd.weight"])[12..16].try_into().unwrap()), 9.5);
    drop(g);

    // Standalone n-gram file on SSD also replaces the sibling PLE-only shard.
    let g = Gguf::open_with_ple(&p1, Default::default(), Some(ssd_standalone.clone())).unwrap();
    assert_eq!(g.tensors.len(), 2);
    assert_eq!(g.file_of(&g.tensors["per_layer_token_embd.weight"]).0, ssd_standalone.as_path());
    assert_eq!(f32::from_le_bytes(g.bytes(&g.tensors["per_layer_token_embd.weight"])[12..16].try_into().unwrap()), 7.5);
    drop(g);

    // A `--ple` file without the n-gram tensor errors instead of silently falling back to the sibling shard.
    let e = Gguf::open_with_ple(&p1, Default::default(), Some(bad_ple)).err().unwrap();
    assert!(format!("{e:#}").contains("no tensor per_layer_token_embd.weight"), "{e:#}");
    std::fs::remove_dir_all(&d).ok();
}

/// When a sibling shard contains non-PLE layer weights alongside the n-gram table, `--ple` keeps the sibling's
/// layer weights and overrides only `per_layer_token_embd.weight` via `add_ple`.
#[test]
fn ple_keeps_non_ple_sibling_shard_and_overrides_only_table() {
    let d = std::env::temp_dir().join(format!("strata-{}-split-ple-mixed", std::process::id()));
    std::fs::create_dir_all(d.join("ssd")).unwrap();
    let p1 = d.join("m-00001-of-00002.gguf");
    let p2 = d.join("m-00002-of-00002.gguf");
    let ssd_ple = d.join("ssd/q8-ple.gguf");

    // Shard 1 carries qwen4 PLE metadata so `add_ple` overrides the table from `--ple`.
    let mut b1 = Vec::new();
    b1.extend(b"GGUF");
    b1.extend(3u32.to_le_bytes());
    b1.extend(1u64.to_le_bytes());
    b1.extend(4u64.to_le_bytes());
    w_str(&mut b1, "general.architecture"); b1.extend(8u32.to_le_bytes()); w_str(&mut b1, "qwen4");
    w_str(&mut b1, "qwen4.ple.heads_per_ngram"); b1.extend(4u32.to_le_bytes()); b1.extend(2u32.to_le_bytes());
    w_str(&mut b1, "split.count"); b1.extend(2u32.to_le_bytes()); b1.extend(2u16.to_le_bytes());
    w_str(&mut b1, "split.no"); b1.extend(2u32.to_le_bytes()); b1.extend(0u16.to_le_bytes());
    w_str(&mut b1, "a"); b1.extend(1u32.to_le_bytes()); b1.extend(4u64.to_le_bytes()); b1.extend(0u32.to_le_bytes()); b1.extend(0u64.to_le_bytes());
    while b1.len() % 32 != 0 { b1.push(0); }
    for _ in 0..4 { b1.extend(1.5f32.to_le_bytes()); }
    std::fs::write(&p1, &b1).unwrap();

    // Shard 2 carries both a regular tensor "b" and an older copy of the n-gram table.
    let mut b2 = Vec::new();
    b2.extend(b"GGUF");
    b2.extend(3u32.to_le_bytes());
    b2.extend(2u64.to_le_bytes());
    b2.extend(2u64.to_le_bytes());
    w_str(&mut b2, "split.count"); b2.extend(2u32.to_le_bytes()); b2.extend(2u16.to_le_bytes());
    w_str(&mut b2, "split.no"); b2.extend(2u32.to_le_bytes()); b2.extend(1u16.to_le_bytes());
    w_str(&mut b2, "b"); b2.extend(1u32.to_le_bytes()); b2.extend(4u64.to_le_bytes()); b2.extend(0u32.to_le_bytes()); b2.extend(0u64.to_le_bytes());
    w_str(&mut b2, "per_layer_token_embd.weight"); b2.extend(1u32.to_le_bytes()); b2.extend(4u64.to_le_bytes()); b2.extend(0u32.to_le_bytes()); b2.extend(32u64.to_le_bytes());
    while b2.len() % 32 != 0 { b2.push(0); }
    for _ in 0..4 { b2.extend(3.5f32.to_le_bytes()); }
    while b2.len() % 32 != 0 { b2.push(0); }
    for _ in 0..4 { b2.extend(2.5f32.to_le_bytes()); }
    std::fs::write(&p2, &b2).unwrap();

    std::fs::write(&ssd_ple, shard_meta("per_layer_token_embd.weight", 9.5, None, Some(0))).unwrap();

    let g = Gguf::open_with_ple(&p1, Default::default(), Some(ssd_ple.clone())).unwrap();
    std::fs::remove_dir_all(&d).ok();
    assert_eq!(g.tensors.len(), 3);
    assert_eq!(g.file_of(&g.tensors["b"]).0, p2.as_path());
    assert_eq!(f32::from_le_bytes(g.bytes(&g.tensors["b"])[12..16].try_into().unwrap()), 3.5);
    assert_eq!(g.file_of(&g.tensors["per_layer_token_embd.weight"]).0, ssd_ple.as_path());
    assert_eq!(f32::from_le_bytes(g.bytes(&g.tensors["per_layer_token_embd.weight"])[12..16].try_into().unwrap()), 9.5);
}

/// Without `--ple`, a missing last shard is not opened: the n-gram table comes from the "PLE" file next to the model,
/// and without one the error is about the table, not about the shard file.
#[test]
fn missing_last_shard_is_not_opened_without_ple() {
    let d = std::env::temp_dir().join(format!("strata-{}-split-missing-last", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let p1 = d.join("m-00001-of-00002.gguf");
    let mut b1 = Vec::new();
    b1.extend(b"GGUF");
    b1.extend(3u32.to_le_bytes());
    b1.extend(1u64.to_le_bytes());
    b1.extend(5u64.to_le_bytes());
    w_str(&mut b1, "general.architecture"); b1.extend(8u32.to_le_bytes()); w_str(&mut b1, "qwen4");
    w_str(&mut b1, "qwen4.ple.heads_per_ngram"); b1.extend(4u32.to_le_bytes()); b1.extend(2u32.to_le_bytes());
    w_str(&mut b1, "split.count"); b1.extend(2u32.to_le_bytes()); b1.extend(2u16.to_le_bytes());
    w_str(&mut b1, "split.no"); b1.extend(2u32.to_le_bytes()); b1.extend(0u16.to_le_bytes());
    w_str(&mut b1, "split.tensors.count"); b1.extend(5u32.to_le_bytes()); b1.extend(2i32.to_le_bytes());
    w_str(&mut b1, "a"); b1.extend(1u32.to_le_bytes()); b1.extend(4u64.to_le_bytes()); b1.extend(0u32.to_le_bytes()); b1.extend(0u64.to_le_bytes());
    while b1.len() % 32 != 0 { b1.push(0); }
    for _ in 0..4 { b1.extend(1.5f32.to_le_bytes()); }
    std::fs::write(&p1, &b1).unwrap();

    let e = Gguf::open_with_ple(&p1, Default::default(), None).err().unwrap();
    let ple = d.join("m-ple-q8.gguf");
    std::fs::write(&ple, shard_meta("per_layer_token_embd.weight", 9.5, None, Some(0))).unwrap();
    let g = Gguf::open_with_ple(&p1, Default::default(), None).unwrap();
    std::fs::remove_dir_all(&d).ok();
    assert!(format!("{e:#}").contains("no n-gram table"), "{e:#}");
    assert_eq!(g.tensors.len(), 2);
    assert_eq!(g.file_of(&g.tensors["per_layer_token_embd.weight"]).0, ple.as_path());
}

/// A missing last shard that held more than the n-gram table (or whose count the header lacks) is reported, not skipped.
#[test]
fn missing_last_shard_with_weights_is_reported() {
    let d = std::env::temp_dir().join(format!("strata-{}-split-missing-weights", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let p1 = d.join("m-00001-of-00002.gguf");
    fn shard1(count: Option<i32>) -> Vec<u8> {
        let mut b1 = Vec::new();
        b1.extend(b"GGUF");
        b1.extend(3u32.to_le_bytes());
        b1.extend(1u64.to_le_bytes());
        b1.extend((4u64 + count.is_some() as u64).to_le_bytes());
        w_str(&mut b1, "general.architecture"); b1.extend(8u32.to_le_bytes()); w_str(&mut b1, "qwen4");
        w_str(&mut b1, "qwen4.ple.heads_per_ngram"); b1.extend(4u32.to_le_bytes()); b1.extend(2u32.to_le_bytes());
        w_str(&mut b1, "split.count"); b1.extend(2u32.to_le_bytes()); b1.extend(2u16.to_le_bytes());
        w_str(&mut b1, "split.no"); b1.extend(2u32.to_le_bytes()); b1.extend(0u16.to_le_bytes());
        if let Some(c) = count { w_str(&mut b1, "split.tensors.count"); b1.extend(5u32.to_le_bytes()); b1.extend(c.to_le_bytes()); }
        w_str(&mut b1, "a"); b1.extend(1u32.to_le_bytes()); b1.extend(4u64.to_le_bytes()); b1.extend(0u32.to_le_bytes()); b1.extend(0u64.to_le_bytes());
        while b1.len() % 32 != 0 { b1.push(0); }
        for _ in 0..4 { b1.extend(1.5f32.to_le_bytes()); }
        b1
    }
    std::fs::write(d.join("m-ple-q8.gguf"), shard_meta("per_layer_token_embd.weight", 9.5, None, Some(0))).unwrap();
    let mut errs = Vec::new();
    for count in [Some(3), None] {
        std::fs::write(&p1, shard1(count)).unwrap();
        errs.push(Gguf::open_with_ple(&p1, Default::default(), None).err().map(|e| format!("{e:#}")));
    }
    std::fs::remove_dir_all(&d).ok();
    for e in errs {
        let e = e.expect("a missing shard with weights must not be skipped");
        assert!(e.contains("shard 2 of 2"), "{e}");
    }
}

/// If a later shard is missing, `--ple` is reserved for that missing shard instead of replacing an earlier sibling.
#[test]
fn ple_is_reserved_for_later_missing_shard() {
    let d = std::env::temp_dir().join(format!("strata-{}-split-ple-later-missing", std::process::id()));
    std::fs::create_dir_all(d.join("x")).unwrap();
    let p1 = d.join("m-00001-of-00003.gguf");
    let p2 = d.join("m-00002-of-00003.gguf");
    let p3 = d.join("x/m-00003-of-00003.gguf");
    std::fs::write(&p1, shard_meta("a", 1.5, Some(3), Some(0))).unwrap();
    std::fs::write(&p2, shard_meta("per_layer_token_embd.weight", 2.5, Some(3), Some(1))).unwrap();
    std::fs::write(&p3, shard_meta("c", 3.5, Some(3), Some(2))).unwrap();

    let g = Gguf::open_with_ple(&p1, Default::default(), Some(p3.clone())).unwrap();
    std::fs::remove_dir_all(&d).ok();
    assert_eq!(g.tensors.len(), 3);
    assert_eq!(g.file_of(&g.tensors["per_layer_token_embd.weight"]).0, p2.as_path());
    assert_eq!(g.file_of(&g.tensors["c"]).0, p3.as_path());
}

/// One `--ple` file is consumed once: a second missing shard fails with an actionable message.
#[test]
fn rejects_second_shard_sharing_one_ple() {
    let d = std::env::temp_dir().join(format!("strata-{}-split-ple-twice", std::process::id()));
    std::fs::create_dir_all(d.join("x")).unwrap();
    let p1 = d.join("m-00001-of-00003.gguf");
    let ple = d.join("x/remote-shard-2.gguf");
    std::fs::write(&p1, shard_meta("a", 1.5, Some(3), Some(0))).unwrap();
    std::fs::write(&ple, shard_meta("b", 2.5, Some(3), Some(1))).unwrap();
    let e = Gguf::open_with_ple(&p1, Default::default(), Some(ple)).err().unwrap();
    std::fs::remove_dir_all(&d).ok();
    assert!(format!("{e:#}").contains("shard 3 of 3"), "{e:#}");
    assert!(format!("{e:#}").contains("--ple"), "{e:#}");
}

/// Folder-resolved shards keep strict `split.no` validation: a wrong shard 2 is still rejected.
#[test]
fn rejects_wrong_folder_shard_split_no() {
    let d = std::env::temp_dir().join(format!("strata-{}-split-bad-no", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let (p1, p2) = (d.join("m-00001-of-00002.gguf"), d.join("m-00002-of-00002.gguf"));
    std::fs::write(&p1, shard_no("a", 1.5, 0)).unwrap();
    std::fs::write(&p2, shard_no("b", 2.5, 0)).unwrap();
    let e = Gguf::open(&p1).err().unwrap();
    std::fs::remove_dir_all(&d).ok();
    assert!(format!("{e:#}").contains("not shard 2 of 2"), "{e:#}");
}

#[test]
fn qwen4exp_config() {
    let p = std::path::Path::new("/mnt/ollama/qwen4exp/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf");
    if !p.exists() { return }
    let g = Gguf::open(p).unwrap();
    assert_eq!(g.tensors.len(), 1224); // both shards; shard 2 is the PLE table
    assert!(g.tensors.contains_key("per_layer_token_embd.weight"));
    let c = ModelConfig::from_gguf(&g).unwrap();
    assert_eq!((c.n_layer, c.n_embd, c.n_head, c.n_head_kv, c.head_dim, c.n_rot), (48, 2560, 24, 2, 256, 64));
    assert_eq!((c.n_expert, c.n_expert_used, c.n_ff_exp, c.n_ff_shexp), (512, 10, 640, 640));
    assert_eq!((c.ssm_d_inner, c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank), (6144, 128, 16, 48));
    assert_eq!((c.hc_n, c.hc_rank, c.n_embd_ple), (4, 320, 160));
    assert!(c.layers.iter().enumerate().all(|(i, &k)| (k == LayerKind::Attn) == (i % 4 == 3)));
    assert!(!c.k_interleave);
}

#[test]
fn malformed_metadata_must_not_panic() {
    let mut fixtures = Vec::new();
    let mut zero_alignment = Vec::new();
    zero_alignment.extend(b"GGUF");
    zero_alignment.extend(3u32.to_le_bytes());
    zero_alignment.extend(0u64.to_le_bytes());
    zero_alignment.extend(1u64.to_le_bytes());
    w_str(&mut zero_alignment, "general.alignment");
    zero_alignment.extend(4u32.to_le_bytes());
    zero_alignment.extend(0u32.to_le_bytes());
    fixtures.push(("zero-alignment", zero_alignment));

    let mut giant_key = Vec::new();
    giant_key.extend(b"GGUF");
    giant_key.extend(3u32.to_le_bytes());
    giant_key.extend(0u64.to_le_bytes());
    giant_key.extend(1u64.to_le_bytes());
    giant_key.extend(u64::MAX.to_le_bytes());
    fixtures.push(("oversized-key", giant_key));

    let mut giant_array = Vec::new();
    giant_array.extend(b"GGUF");
    giant_array.extend(3u32.to_le_bytes());
    giant_array.extend(0u64.to_le_bytes());
    giant_array.extend(1u64.to_le_bytes());
    w_str(&mut giant_array, "array");
    giant_array.extend(9u32.to_le_bytes());
    giant_array.extend(0u32.to_le_bytes());
    giant_array.extend(u64::MAX.to_le_bytes());
    fixtures.push(("oversized-array", giant_array));

    let mut failures = Vec::new();
    for (label, bytes) in fixtures {
        let path = std::env::temp_dir().join(format!("rustingstrata-{}-{label}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let outcome = std::panic::catch_unwind(|| Gguf::open(&path));
        std::fs::remove_file(&path).ok();
        match outcome {
            Err(_) => failures.push(format!("parser panicked on {label}")),
            Ok(Ok(_)) => failures.push(format!("parser accepted malformed {label}")),
            Ok(Err(_)) => {}
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

/// Minimal Flint file: the config arrays (sliding-window and RoPE patterns) and the sink tensor that marks it.
fn kv_u32(b: &mut Vec<u8>, k: &str, v: u32) { w_str(b, k); b.extend(4u32.to_le_bytes()); b.extend(v.to_le_bytes()); }
fn kv_f32(b: &mut Vec<u8>, k: &str, v: f32) { w_str(b, k); b.extend(6u32.to_le_bytes()); b.extend(v.to_le_bytes()); }
fn kv_bools(b: &mut Vec<u8>, k: &str, v: &[bool]) {
    w_str(b, k); b.extend(9u32.to_le_bytes()); b.extend(7u32.to_le_bytes());
    b.extend((v.len() as u64).to_le_bytes()); for x in v { b.push(*x as u8); }
}
fn flint_syn() -> Gguf {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend(2u64.to_le_bytes()); // tensors
    b.extend(18u64.to_le_bytes()); // kv
    w_str(&mut b, "general.architecture"); b.extend(8u32.to_le_bytes()); w_str(&mut b, "flint");
    kv_u32(&mut b, "flint.block_count", 4);
    kv_u32(&mut b, "flint.embedding_length", 8);
    kv_u32(&mut b, "flint.attention.head_count", 2);
    kv_u32(&mut b, "flint.attention.head_count_kv", 1);
    kv_u32(&mut b, "flint.attention.key_length", 4);
    kv_u32(&mut b, "flint.feed_forward_length", 16);
    kv_u32(&mut b, "flint.expert_count", 4);
    kv_u32(&mut b, "flint.expert_used_count", 2);
    kv_u32(&mut b, "flint.expert_feed_forward_length", 4);
    kv_u32(&mut b, "flint.expert_shared_feed_forward_length", 8);
    kv_u32(&mut b, "flint.leading_dense_block_count", 1);
    kv_u32(&mut b, "flint.expert_gating_func", 2);
    kv_u32(&mut b, "flint.attention.sliding_window", 4);
    kv_f32(&mut b, "flint.attention.layer_norm_rms_epsilon", 1e-6);
    kv_f32(&mut b, "flint.expert_weights_scale", 1.0);
    kv_bools(&mut b, "flint.attention.sliding_window_pattern", &[false, true, true, false]);
    kv_bools(&mut b, "flint.attention.rope_pattern", &[false, true, true, false]);
    let mut off = 0u64;
    for (name, dims) in [("token_embd.weight", [8u64, 16]), ("blk.0.attn_sinks.weight", [2, 1])] {
        w_str(&mut b, name);
        b.extend(2u32.to_le_bytes());
        for d in dims { b.extend(d.to_le_bytes()); }
        b.extend(0u32.to_le_bytes()); // F32
        b.extend(off.to_le_bytes());
        off += (dims[0] * dims[1] * 4).next_multiple_of(32);
    }
    while b.len() % 32 != 0 { b.push(0); }
    b.resize(b.len() + off as usize, 0);
    let p = std::env::temp_dir().join(format!("strata-{}-flint.gguf", std::process::id()));
    std::fs::write(&p, &b).unwrap();
    let g = Gguf::open(&p).unwrap();
    std::fs::remove_file(&p).ok();
    g
}

/// Minimal qwen4exp file (one attention layer, metadata and F32 tensors); `ty` overrides the ggml type of a tensor.
fn qwen4_syn(tag: &str, tensors: &[(&str, [u64; 2], u32)]) -> Gguf {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend(10u64.to_le_bytes()); // kv
    w_str(&mut b, "general.architecture"); b.extend(8u32.to_le_bytes()); w_str(&mut b, "qwen4exp");
    kv_u32(&mut b, "qwen4exp.hyper_connection.low_rank", 3);
    kv_u32(&mut b, "qwen4exp.block_count", 1);
    kv_u32(&mut b, "qwen4exp.embedding_length", 8);
    kv_u32(&mut b, "qwen4exp.attention.head_count", 2);
    kv_u32(&mut b, "qwen4exp.attention.head_count_kv", 1);
    kv_u32(&mut b, "qwen4exp.attention.key_length", 4);
    kv_u32(&mut b, "qwen4exp.full_attention_interval", 1);
    kv_u32(&mut b, "qwen4exp.hyper_connection.count", 2);
    kv_f32(&mut b, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    let mut off = 0u64;
    for (name, dims, ty) in tensors {
        w_str(&mut b, name);
        b.extend(2u32.to_le_bytes());
        for d in dims { b.extend(d.to_le_bytes()); }
        b.extend(ty.to_le_bytes());
        b.extend(off.to_le_bytes());
        off += (dims[0] * dims[1] * 4).next_multiple_of(32);
    }
    while b.len() % 32 != 0 { b.push(0); }
    // Ascending F32 values across tensors, so a row's contents say where it came from.
    let mut v = 0.0f32;
    for (_, dims, _) in tensors {
        for _ in 0..dims[0] * dims[1] { b.extend(v.to_le_bytes()); v += 1.0; }
        while b.len() % 32 != 0 { b.push(0); }
    }
    let p = std::env::temp_dir().join(format!("strata-{}-{tag}.gguf", std::process::id()));
    std::fs::write(&p, &b).unwrap();
    let g = Gguf::open(&p).unwrap();
    std::fs::remove_file(&p).ok();
    g
}

/// `hc_attn_down_inject` splits into `hc_attn_down` (the first low_rank rows) and `hc_attn_inject` (the last hc_n rows).
#[test]
fn qwen4_down_inject_splits() {
    let g = qwen4_syn("qwen4-di", &[("blk.0.hc_attn_down_inject.weight", [4, 5], 0), ("blk.0.hc_ffn_down_inject.weight", [4, 5], 0),
        ("token_embd.weight", [8, 16], 0)]);
    let w = Weights::new(&g).unwrap();
    // The attn tensor holds values 0..20, the ffn tensor 20..40; inject is the last hc_n = 2 rows of each.
    for (p, base) in [("attn", 0), ("ffn", 20)] {
        let (down, inject) = (w.get(&format!("blk.0.hc_{p}_down.weight")).unwrap(), w.get(&format!("blk.0.hc_{p}_inject.weight")).unwrap());
        assert_eq!((down.rows, down.cols, inject.rows, inject.cols), (3, 4, 2, 4), "{p}");
        assert_eq!(down.to_f32(), (base..base + 12).map(|i| i as f32).collect::<Vec<_>>(), "{p}");
        assert_eq!(inject.to_f32(), (base + 12..base + 20).map(|i| i as f32).collect::<Vec<_>>(), "{p}");
    }
}

/// A file with no fused tensor at all still loads (the split loop skips only an absent tensor).
#[test]
fn qwen4_without_down_inject_loads() {
    let g = qwen4_syn("qwen4-nodi", &[("token_embd.weight", [8, 16], 0)]);
    let w = Weights::new(&g).unwrap();
    assert!(w.get("blk.0.hc_attn_down.weight").is_err());
}

/// A standalone MTP companion file: the target has no nextn metadata, and the companion's blk.{n_layer} is split too.
#[test]
fn qwen4_companion_down_inject_splits() {
    let g = qwen4_syn("qwen4-tgt", &[("token_embd.weight", [8, 16], 0)]);
    let aux = qwen4_syn("qwen4-mtp", &[("blk.1.hc_attn_down_inject.weight", [4, 5], 0), ("blk.1.hc_ffn_down_inject.weight", [4, 5], 0)]);
    let w = Weights::new_with_aux(&g, Some(&aux)).unwrap();
    for m in ["attn", "ffn"] {
        assert_eq!(w.get(&format!("blk.1.hc_{m}_down.weight")).unwrap().rows, 3, "{m}");
        assert_eq!(w.get(&format!("blk.1.hc_{m}_inject.weight")).unwrap().rows, 2, "{m}");
    }
}

/// A fused tensor with an unknown ggml type is an error from the load, not a silently skipped layer.
#[test]
fn qwen4_down_inject_bad_type_fails_load() {
    let g = qwen4_syn("qwen4-badty", &[("blk.0.hc_attn_down_inject.weight", [4, 5], 9999), ("token_embd.weight", [8, 16], 0)]);
    let e = Weights::new(&g).err().expect("unknown ggml type on hc_attn_down_inject must fail the load");
    assert!(format!("{e}").contains("blk.0.hc_attn_down_inject.weight"), "{e}");
}

#[test]
fn flint_config() {
    let c = ModelConfig::from_gguf(&flint_syn()).unwrap();
    assert_eq!(c.arch, "flint");
    assert_eq!((c.n_layer, c.n_embd, c.n_head, c.n_head_kv, c.head_dim, c.n_vocab), (4, 8, 2, 1, 4, 16));
    assert_eq!((c.n_dense, c.n_expert, c.n_expert_used, c.n_ff, c.n_ff_exp, c.n_ff_shexp), (1, 4, 2, 16, 4, 8));
    assert_eq!((c.n_swa, c.swa.clone()), (4, vec![false, true, true, false]));
    assert_eq!(c.rope_layer, vec![false, true, true, false]);
    assert!(c.attn_sinks && c.router_sigmoid && !c.q_gate && !c.k_interleave);
    assert!(!c.is_moe_layer(0) && c.is_moe_layer(1) && c.is_moe());
}
