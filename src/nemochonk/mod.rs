//! Mistral NemoChonk (`nemochonk`): three residual streams per token that every block reads with a weighted sum and
//! writes back through a mixing matrix; recurrent layers (a gated delta net that applies three Householder updates a
//! token) and attention layers (16 query heads, one K/V head, no positions) that attend the keys of a lightning
//! indexer; a dense squared-ReLU FFN or a latent MoE (512 experts in a 768-wide latent space, sigmoid routing, one
//! shared expert).
//! The forward mirrors llama.cpp PR #35028 `src/models/nemochonk.cpp`: on the CPU for a prompt chunk (`forward.rs`), and for
//! one decode token on the GPU with the streams, the recurrent and attention layers resident (`dev.rs`).
pub mod chat;
mod dev;
pub mod forward;

use crate::gguf::Gguf;
use anyhow::{Context, ensure};

pub const ARCH: &str = "nemochonk";

/// Updates a recurrent layer applies to its state for each token (fixed by the llama.cpp loader).
pub const HOUSEHOLDER: usize = 3;
/// The FFN activation is `relu(CLAMP * tanh(x / CLAMP))` squared.
pub const RELU_CLAMP: f32 = 16.0;

#[derive(Debug, Clone)]
pub struct NemoConfig {
    pub n_layer: usize,
    /// Prompt plus reply limit: `--ctx`, else the trained context.
    pub n_ctx: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    /// Attention layers: query heads, head width (K and V), and the one K/V head.
    pub n_head: usize,
    pub head_dim: usize,
    pub n_head_kv: Vec<usize>,
    /// Dense FFN width per layer (0: none), routed expert width per layer (0: no MoE).
    pub n_ff: Vec<usize>,
    pub n_ff_exp: Vec<usize>,
    pub eps: f32,
    pub norm_eps: f32,
    pub n_expert: usize,
    pub n_used: usize,
    pub latent: usize,
    pub weights_scale: f32,
    pub weights_norm: bool,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    /// Recurrent layers: heads, state width, value width per head, conv taps.
    pub n_group: usize,
    pub d_state: usize,
    pub d_value: usize,
    pub d_conv: usize,
    pub n_stream: usize,
    pub decay_min: Option<f32>,
}

impl NemoConfig {
    pub fn from_gguf(g: &Gguf) -> anyhow::Result<Self> {
        let k = |s: &str| format!("{ARCH}.{s}");
        let u = |s: &str| -> anyhow::Result<usize> { Ok(g.get(&k(s))?.as_u64().with_context(|| k(s))? as usize) };
        let f = |s: &str| -> anyhow::Result<f32> { g.get(&k(s))?.as_f32().with_context(|| k(s)) };
        let arr = |s: &str, n: usize| -> anyhow::Result<Vec<usize>> {
            match g.get(&k(s))? {
                v if v.as_arr().is_some() => v.as_arr().unwrap().iter().map(|v| Ok(v.as_u64().with_context(|| k(s))? as usize)).collect(),
                v => Ok(vec![v.as_u64().with_context(|| k(s))? as usize; n]),
            }
        };
        let n_layer = u("block_count")?;
        let n_head_kv = arr("attention.head_count_kv", n_layer)?;
        let n_ff = arr("feed_forward_length", n_layer)?;
        let n_ff_exp = arr("expert_feed_forward_length", n_layer)?;
        ensure!(n_head_kv.len() == n_layer && n_ff.len() == n_layer && n_ff_exp.len() == n_layer, "per-layer metadata does not cover {n_layer} layers");
        let cfg = NemoConfig {
            n_ctx: crate::ctx_limit(u("context_length")?),
            n_layer,
            n_embd: u("embedding_length")?,
            n_vocab: g.tensors.get("token_embd.weight").context("missing token_embd.weight")?.dims[1] as usize,
            n_head: u("attention.head_count")?,
            head_dim: u("attention.key_length")?,
            n_head_kv,
            n_ff,
            n_ff_exp,
            eps: f("attention.layer_norm_rms_epsilon")?,
            norm_eps: f("attention.layer_norm_epsilon")?,
            n_expert: u("expert_count")?,
            n_used: u("expert_used_count")?,
            latent: u("moe_latent_size")?,
            weights_scale: f("expert_weights_scale")?,
            weights_norm: u("expert_weights_norm")? != 0,
            idx_heads: u("attention.indexer.head_count")?,
            idx_dim: u("attention.indexer.key_length")?,
            idx_top_k: u("attention.indexer.top_k")?,
            n_group: u("ssm.group_count")?,
            d_state: u("ssm.state_size")?,
            d_value: u("ssm.inner_size")? / u("ssm.group_count")?,
            d_conv: u("ssm.conv_kernel")?,
            n_stream: u("hyper_connection.count")?,
            decay_min: g.get(&k("ssm.decay_min")).ok().and_then(|v| v.as_f32()),
        };
        // What the llama.cpp loader insists on; the forward is written for exactly this shape.
        ensure!(cfg.d_state == 128 && u("ssm.time_step_rank")? == cfg.n_group && u("ssm.inner_size")? == 64 * cfg.n_group, "unsupported NemoChonk recurrent layer");
        ensure!(cfg.d_value <= cfg.d_state && cfg.d_conv == 4 && cfg.n_stream == 3, "unsupported NemoChonk conv or stream count");
        ensure!(g.get(&k("expert_gating_func"))?.as_u64() == Some(2) && u("expert_shared_count")? == 1, "unsupported NemoChonk routing");
        ensure!(g.get(&k("router_bias_space"))?.as_str() == Some("score"), "unsupported NemoChonk router bias space");
        ensure!(cfg.n_head_kv.iter().all(|&h| h <= 1) && cfg.idx_top_k > 0, "unsupported NemoChonk attention");
        Ok(cfg)
    }

    /// Whether a layer is a recurrent one (no K/V head).
    pub fn recurrent(&self, il: usize) -> bool { self.n_head_kv[il] == 0 }
}
