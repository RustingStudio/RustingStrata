//! Tencent Hy4-flash (`hy_v4_flash`): hyper-connection streams, gated MLA attention with sinks, latent MoE, Engram.
//! CPU forward that mirrors llama.cpp `src/models/hy-v4-flash.cpp`; matvecs and routed experts reuse `deepseek::mat`.
pub mod chat;
pub mod forward;

use crate::deepseek::EngramConfig;
use crate::gguf::{Gguf, Value};
use anyhow::{Context, ensure};

pub const ARCH: &str = "hy_v4_flash";

/// Number of trunk layers: `block_count` also counts the trailing MTP draft block(s).
/// A missing or inconsistent draft count must be an error, not a silent default of 0.
fn trunk_layer_count(block_count: usize, nextn: usize) -> anyhow::Result<usize> {
    anyhow::ensure!(nextn < block_count,
        "nextn_predict_layers ({nextn}) must be smaller than block_count ({block_count})");
    Ok(block_count - nextn)
}

/// How many trailing blocks are MTP draft blocks when `nextn_predict_layers` is absent.
///
/// Draft blocks have no hyper-connections, so trunk layers always carry `hc_attn_fn.weight` while
/// trailing MTP draft blocks carry `nextn.eh_proj.weight`. Walk backwards from the last block
/// until a trunk layer is reached; anything ambiguous is an error rather than a silent guess.
fn draft_block_count(has_tensor: impl Fn(&str) -> bool, block_count: usize) -> anyhow::Result<usize> {
    anyhow::ensure!(block_count > 0, "block_count must be positive");
    let mut drafts = 0;
    for idx in (0..block_count).rev() {
        if has_tensor(&format!("blk.{idx}.hc_attn_fn.weight")) {
            return Ok(drafts);
        }
        anyhow::ensure!(
            has_tensor(&format!("blk.{idx}.nextn.eh_proj.weight")),
            "blk.{idx} has no hc_attn_fn.weight and no nextn.eh_proj.weight: cannot tell whether it is a draft block (set {ARCH}.nextn_predict_layers)",
        );
        drafts += 1;
    }
    anyhow::bail!(
        "all {block_count} blocks carry nextn.eh_proj.weight with no trunk hc_attn_fn.weight"
    );
}

/// Resolve the number of executed trunk layers from `block_count`, optional `nextn_predict_layers`
/// metadata, and a tensor presence probe. When the metadata key is present, cross-check it against
/// the block tensors so a stale count cannot silently drop a trunk block or keep a draft block.
fn resolve_trunk_layers(
    block_count: usize,
    nextn_meta: Option<&Value>,
    has_tensor: impl Fn(&str) -> bool,
) -> anyhow::Result<usize> {
    match nextn_meta {
        Some(v) => {
            let n = usize::try_from(
                v.as_u64().with_context(|| format!("{ARCH}.nextn_predict_layers"))?,
            )
            .with_context(|| format!("{ARCH}.nextn_predict_layers"))?;
            let n_layer = trunk_layer_count(block_count, n)?;
            for idx in n_layer..block_count {
                anyhow::ensure!(
                    !has_tensor(&format!("blk.{idx}.hc_attn_fn.weight")),
                    "nextn_predict_layers ({n}) would drop trunk block blk.{idx} (hc_attn_fn.weight is present)",
                );
            }
            if has_tensor(&format!("blk.{}.nextn.eh_proj.weight", n_layer - 1)) {
                anyhow::bail!(
                    "nextn_predict_layers ({n}) leaves draft block blk.{} in the trunk (nextn.eh_proj.weight is present)",
                    n_layer - 1,
                );
            }
            Ok(n_layer)
        }
        None => {
            let drafts = draft_block_count(has_tensor, block_count)?;
            Ok(block_count - drafts)
        }
    }
}

/// Per-layer metadata is indexed by physical block and therefore has `block_count` entries even
/// though only `n_layer` trunk layers are executed. Reject a mismatched conversion instead of
/// silently slicing away extra entries.
fn trunk_metadata<T>(all: Vec<T>, block_count: usize, n_layer: usize) -> anyhow::Result<Vec<T>> {
    anyhow::ensure!(all.len() == block_count,
        "per-layer metadata has {} entries for {block_count} blocks", all.len());
    anyhow::ensure!(n_layer <= block_count, "n_layer ({n_layer}) exceeds block_count ({block_count})");
    Ok(all.into_iter().take(n_layer).collect())
}

#[derive(Debug, Clone)]
pub struct Hy4Config {
    pub n_layer: usize,
    /// Prompt plus reply limit: `--ctx`, else the trained context (32768 when the file does not say). Every layer
    /// keeps the key rows of all positions, so RAM is the real bound.
    pub n_ctx: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    /// Heads per layer (32 on the sparse layers, 64 on the sliding-window ones).
    pub n_head: Vec<usize>,
    /// Sliding-window layers.
    pub swa: Vec<bool>,
    pub n_swa: usize,
    /// Per-head query/key width (192 no-position + `n_rot` rotary) and value width.
    pub key_len: usize,
    pub val_len: usize,
    pub kv_rank: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub rope_base_swa: f32,
    pub eps: f32,
    pub hc_eps: f32,
    pub hc_mag: f32,
    pub n_expert: usize,
    pub n_used: usize,
    pub exp_scale: f32,
    pub exp_norm: bool,
    pub clamp_exp: Vec<f32>,
    /// Leading layers with a dense FFN instead of the latent MoE.
    pub n_dense: usize,
    pub engram: Option<EngramConfig>,
    /// Sparse-layer indexer: positions per pooled group and the number of groups a position keeps (0: no indexer).
    pub kpool: usize,
    pub idx_top: usize,
}

impl Hy4Config {
    pub fn from_gguf(g: &Gguf) -> anyhow::Result<Self> {
        let k = |s: &str| format!("{ARCH}.{s}");
        let u = |s: &str| -> anyhow::Result<usize> { Ok(g.get(&k(s))?.as_u64().with_context(|| k(s))? as usize) };
        let f = |s: &str| -> anyhow::Result<f32> { g.get(&k(s))?.as_f32().with_context(|| k(s)) };
        let arr_u = |s: &str| -> anyhow::Result<Vec<u64>> {
            g.get(&k(s))?.as_arr().with_context(|| k(s))?.iter().map(|v| v.as_u64().with_context(|| k(s))).collect()
        };

        // block_count includes the trailing MTP draft block(s), which have no hyper-connections.
        // nextn_predict_layers is optional (trunk-only conversions omit it), but it must never be
        // assumed to be 0: if the key is absent we look at the tensors to find out whether the
        // last block really is a trunk layer, and refuse to guess when that is ambiguous.
        let n_blocks = u("block_count")?;
        let n_layer = resolve_trunk_layers(
            n_blocks,
            g.meta.get(&k("nextn_predict_layers")),
            |n| g.tensors.contains_key(n),
        )?;
        // Per-layer metadata is indexed by physical block and stays n_blocks long. Slice to
        // the trunk, but reject a file whose arrays do not match n_blocks exactly.
        let n_head = trunk_metadata(
            arr_u("attention.head_count")?.into_iter().map(|v| v as usize).collect(),
            n_blocks,
            n_layer,
        )?;
        let swa = trunk_metadata(
            arr_u("attention.sliding_window_pattern")?.into_iter().map(|v| v != 0).collect(),
            n_blocks,
            n_layer,
        )?;
        let clamp_exp = trunk_metadata(
            g.get(&k("swiglu_clamp_exp"))?.as_arr().with_context(|| k("swiglu_clamp_exp"))?
                .iter().map(|v| v.as_f32().context("swiglu_clamp_exp")).collect::<anyhow::Result<_>>()?,
            n_blocks,
            n_layer,
        )?;
        ensure!(u("hyper_connection.count")? == 4, "only 4 hyper-connection streams are supported");
        ensure!(u("expert_gating_func")? == 2 && u("expert_shared_count")? == 1 && u("attention.head_count_kv")? == 1, "unsupported Hy4 variant");
        let engram = if g.meta.contains_key(&k("ple.layers")) {
            let layers: Vec<usize> = arr_u("ple.layers")?.into_iter().map(|v| v as usize).collect();
            let (ngram, hpn) = (u("ple.ngram_size")?, u("ple.heads_per_ngram")?);
            let n_cols = (ngram - 1) * hpn;
            let (mult, offsets, primes) = (arr_u("ple.layer_multipliers")?, arr_u("ple.head_offsets")?, arr_u("ple.head_vocab_sizes")?);
            ensure!(mult.len() == layers.len() * ngram && offsets.len() == layers.len() * n_cols && primes.len() == offsets.len(), "engram metadata is inconsistent");
            let token_map: Vec<i32> = g.get(&k("engram.token_map"))?.as_arr().context("engram.token_map")?.iter()
                .map(|v| v.as_u64().map(|x| x as i32).or(if let crate::gguf::Value::I32(x) = v { Some(*x) } else { None }).context("token_map"))
                .collect::<anyhow::Result<_>>()?;
            let pad_id = u("engram.pad_token_id")?;
            ensure!(pad_id < token_map.len() && token_map[pad_id] >= 0, "engram pad token is not mapped");
            Some(EngramConfig { layers, ngram, heads_per_ngram: hpn, head_dim: u("embedding_length_per_layer_input")?, multipliers: mult, offsets, primes, pad_id, token_map })
        } else {
            None
        };
        let (mut kpool, mut idx_top) = (0, 0);
        if g.meta.contains_key(&k("attention.indexer.top_k")) {
            kpool = u("attention.indexer.kpool")?;
            ensure!(kpool >= 2 && u("attention.indexer.top_k")? / kpool >= 2, "unsupported indexer pool size");
            ensure!(matches!(g.get(&k("attention.indexer.kpool_select_tail")), Ok(crate::gguf::Value::Bool(true))), "only the tail-selecting indexer is supported");
            // One group of the budget is the open tail group, which is always kept.
            idx_top = u("attention.indexer.top_k")? / kpool - 1;
        }
        Ok(Hy4Config {
            n_ctx: crate::ctx_limit(g.meta.get(&k("context_length")).and_then(|v| v.as_u64()).map_or(32768, |v| v as usize)),
            n_layer,
            n_embd: u("embedding_length")?,
            n_vocab: g.tensors.get("token_embd.weight").context("missing token_embd.weight")?.dims[1] as usize,
            n_head,
            swa,
            n_swa: u("attention.sliding_window")?,
            key_len: u("attention.key_length_mla")?,
            val_len: u("attention.value_length_mla")?,
            kv_rank: u("attention.kv_lora_rank")?,
            n_rot: u("rope.dimension_count")?,
            rope_base: f("rope.freq_base")?,
            rope_base_swa: f("rope.freq_base_swa")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            hc_eps: f("hyper_connection.epsilon")?,
            hc_mag: f("hyper_connection.magnitude")?,
            n_expert: u("expert_count")?,
            n_used: u("expert_used_count")?,
            exp_scale: f("expert_weights_scale")?,
            exp_norm: u("expert_weights_norm")? != 0,
            clamp_exp,
            n_dense: u("leading_dense_block_count")?,
            engram,
            kpool,
            idx_top,
        })
    }

    pub fn engram_index(&self, il: usize) -> Option<usize> {
        self.engram.as_ref()?.layers.iter().position(|&l| l == il)
    }
}

#[cfg(test)]
mod config_tests {
    use super::{draft_block_count, resolve_trunk_layers, trunk_layer_count, trunk_metadata};
    use crate::gguf::Value;

    fn has<'a>(names: &'a [&str]) -> impl Fn(&str) -> bool + 'a {
        move |n| names.iter().any(|&x| x == n)
    }

    #[test]
    fn trunk_excludes_mtp_draft_block() {
        assert_eq!(trunk_layer_count(43, 1).unwrap(), 42);
        assert_eq!(trunk_layer_count(42, 0).unwrap(), 42);
    }

    #[test]
    fn bad_nextn_is_an_error() {
        assert!(trunk_layer_count(43, 43).is_err());
        assert!(trunk_layer_count(2, 5).is_err());
    }

    #[test]
    fn metadata_is_sliced_to_the_trunk() {
        let v: Vec<usize> = (0..43).collect();
        let trunk = trunk_metadata(v, 43, 42).unwrap();
        assert_eq!(trunk.len(), 42);
        assert_eq!(trunk[41], 41);
    }

    #[test]
    fn metadata_length_must_match_block_count() {
        assert!(trunk_metadata(vec![0usize; 42], 43, 42).is_err());
        assert!(trunk_metadata(vec![0usize; 44], 43, 42).is_err());
        assert!(trunk_metadata(vec![0usize; 43], 43, 42).is_ok());
    }

    #[test]
    fn absent_key_detects_a_trunk_only_file() {
        // Last block carries hc_attn_fn -> it is a trunk layer, no draft block.
        assert_eq!(draft_block_count(has(&["blk.41.hc_attn_fn.weight"]), 42).unwrap(), 0);
    }

    #[test]
    fn absent_key_detects_a_draft_block() {
        // Last block exposes the draft projection, preceded by a trunk block -> one draft block.
        assert_eq!(
            draft_block_count(
                has(&["blk.41.hc_attn_fn.weight", "blk.42.nextn.eh_proj.weight"]),
                43,
            )
            .unwrap(),
            1
        );
    }

    #[test]
    fn absent_key_detects_multiple_draft_blocks() {
        // Two trailing draft blocks preceded by a trunk block -> two draft blocks.
        assert_eq!(
            draft_block_count(
                has(&[
                    "blk.41.hc_attn_fn.weight",
                    "blk.42.nextn.eh_proj.weight",
                    "blk.43.nextn.eh_proj.weight",
                ]),
                44,
            )
            .unwrap(),
            2
        );
        assert_eq!(
            resolve_trunk_layers(
                44,
                None,
                has(&[
                    "blk.41.hc_attn_fn.weight",
                    "blk.42.nextn.eh_proj.weight",
                    "blk.43.nextn.eh_proj.weight",
                ]),
            )
            .unwrap(),
            42
        );
    }

    #[test]
    fn absent_key_refuses_to_guess_when_ambiguous() {
        let err = draft_block_count(has(&[]), 43).unwrap_err().to_string();
        assert!(err.contains("cannot tell whether it is a draft block"), "unexpected: {err}");
        // Even if the last block looks like a draft block, an ambiguous predecessor must error.
        let err = draft_block_count(has(&["blk.42.nextn.eh_proj.weight"]), 43).unwrap_err().to_string();
        assert!(err.contains("blk.41"), "unexpected: {err}");
    }

    #[test]
    fn resolve_trunk_layers_handles_integer_widths_and_errors() {
        assert_eq!(resolve_trunk_layers(43, Some(&Value::U32(1)), has(&[])).unwrap(), 42);
        assert_eq!(resolve_trunk_layers(43, Some(&Value::I32(1)), has(&[])).unwrap(), 42);
        assert_eq!(resolve_trunk_layers(43, Some(&Value::U64(1)), has(&[])).unwrap(), 42);
        assert!(resolve_trunk_layers(43, Some(&Value::I32(-1)), has(&[])).is_err());
        assert!(resolve_trunk_layers(43, Some(&Value::Str("1".into())), has(&[])).is_err());
        assert_eq!(
            resolve_trunk_layers(
                43,
                None,
                has(&["blk.41.hc_attn_fn.weight", "blk.42.nextn.eh_proj.weight"]),
            )
            .unwrap(),
            42
        );
        assert_eq!(resolve_trunk_layers(42, None, has(&["blk.41.hc_attn_fn.weight"])).unwrap(), 42);
        let err = resolve_trunk_layers(1, None, has(&["blk.0.nextn.eh_proj.weight"]))
            .unwrap_err()
            .to_string();
        assert!(err.contains("no trunk hc_attn_fn.weight"), "unexpected: {err}");
        assert!(!err.contains("nextn_predict_layers"), "should not blame absent key: {err}");
        assert!(resolve_trunk_layers(0, None, has(&[])).is_err());

        // Metadata that contradicts the block tensors must be rejected.
        let err = resolve_trunk_layers(43, Some(&Value::U32(1)), has(&["blk.42.hc_attn_fn.weight"]))
            .unwrap_err()
            .to_string();
        assert!(err.contains("would drop trunk block blk.42"), "unexpected: {err}");
        let err = resolve_trunk_layers(43, Some(&Value::U32(0)), has(&["blk.42.nextn.eh_proj.weight"]))
            .unwrap_err()
            .to_string();
        assert!(err.contains("leaves draft block blk.42"), "unexpected: {err}");
    }
}
