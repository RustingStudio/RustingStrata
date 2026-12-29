//! Mistral NemoChonk (`nemochonk`): three residual streams per token that every block reads with a weighted sum and
//! writes back through a mixing matrix; recurrent layers (a gated delta net that applies three Householder updates a
//! token) and attention layers (16 query heads, one K/V head, no positions) that attend the keys of a lightning
//! indexer; a dense squared-ReLU FFN or a latent MoE (512 experts in a 768-wide latent space, sigmoid routing, one
//! shared expert).
//! The forward mirrors llama.cpp PR #35028 `src/models/nemochonk.cpp`: on the CPU for a prompt chunk (`forward.rs`), and for
//! one decode token on the GPU with the streams, the recurrent and attention layers resident (`dev.rs`).
pub mod chat;
mod dev;
mod drafting;
pub mod forward;
pub mod lora;
mod route;
mod ways;

/// The most drafts a step takes from the MTP head (`--mtp`), up to 3.
pub static MTP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(3);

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
        anyhow::ensure!(!g.meta.contains_key("prism.hadamard.version"),
            "NemoChonk does not support rotated weights (prism.hadamard) yet. Use a non-Gyro GGUF.");
        let k = |s: &str| format!("{ARCH}.{s}");
        let u = |s: &str| -> anyhow::Result<usize> { Ok(g.get(&k(s))?.as_u64().with_context(|| k(s))? as usize) };
        let f = |s: &str| -> anyhow::Result<f32> { g.get(&k(s))?.as_f32().with_context(|| k(s)) };
        let arr = |s: &str, n: usize| -> anyhow::Result<Vec<usize>> {
            match g.get(&k(s))? {
                v if v.as_arr().is_some() => v.as_arr().unwrap().iter().map(|v| Ok(v.as_u64().with_context(|| k(s))? as usize)).collect(),
                v => Ok(vec![v.as_u64().with_context(|| k(s))? as usize; n]),
            }
        };
        // A file converted with the MTP head counts its block as the last one; the forward does not run it.
        let n_block = u("block_count")?;
        let n_mtp = g.get(&k("nextn_predict_layers")).ok().and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        ensure!(n_mtp < n_block, "{n_mtp} MTP blocks of {n_block}");
        let n_layer = n_block - n_mtp;
        let (mut n_head_kv, mut n_ff, mut n_ff_exp) = (arr("attention.head_count_kv", n_block)?, arr("feed_forward_length", n_block)?, arr("expert_feed_forward_length", n_block)?);
        ensure!(n_head_kv.len() == n_block && n_ff.len() == n_block && n_ff_exp.len() == n_block, "per-layer metadata does not cover {n_block} blocks");
        for v in [&mut n_head_kv, &mut n_ff, &mut n_ff_exp] { v.truncate(n_layer); }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A GGUF with the metadata `from_gguf` reads and a 4 x 8 `token_embd`, for `n_block` blocks: block 0 recurrent
    /// with a dense FFN, the others attention with experts. `n_mtp` adds `nextn_predict_layers`.
    fn config_gguf(n_block: u32, n_mtp: Option<u32>) -> Gguf {
        let (mut kvs, mut n_kv) = (Vec::new(), 0u64);
        let mut kv = |k: &str, t: u32, p: &[u8]| {
            kvs.extend((k.len() as u64 + 10).to_le_bytes());
            kvs.extend(format!("{ARCH}.{k}").as_bytes());
            kvs.extend(t.to_le_bytes());
            kvs.extend(p);
            n_kv += 1;
        };
        let u = |v: u32| v.to_le_bytes().to_vec();
        let arr = |v: &[u32]| [4u32.to_le_bytes().to_vec(), (v.len() as u64).to_le_bytes().to_vec(), v.iter().flat_map(|x| x.to_le_bytes()).collect()].concat();
        let per = |first: u32, rest: u32| arr(&(0..n_block).map(|i| if i == 0 { first } else { rest }).collect::<Vec<_>>());
        kv("block_count", 4, &u(n_block));
        if let Some(n) = n_mtp { kv("nextn_predict_layers", 4, &u(n)); }
        kv("attention.head_count_kv", 9, &per(0, 1));
        kv("feed_forward_length", 9, &per(64, 0));
        kv("expert_feed_forward_length", 9, &per(0, 32));
        for (k, v) in [("context_length", 2048), ("embedding_length", 4), ("attention.head_count", 2), ("attention.key_length", 8),
                       ("expert_count", 8), ("expert_used_count", 2), ("moe_latent_size", 4), ("expert_weights_norm", 1),
                       ("attention.indexer.head_count", 2), ("attention.indexer.key_length", 8), ("attention.indexer.top_k", 16),
                       ("ssm.group_count", 2), ("ssm.state_size", 128), ("ssm.inner_size", 128), ("ssm.conv_kernel", 4),
                       ("ssm.time_step_rank", 2), ("hyper_connection.count", 3), ("expert_gating_func", 2), ("expert_shared_count", 1)] {
            kv(k, 4, &u(v));
        }
        for k in ["attention.layer_norm_rms_epsilon", "attention.layer_norm_epsilon", "expert_weights_scale"] { kv(k, 6, &1e-5f32.to_le_bytes()); }
        kv("router_bias_space", 8, &[5u64.to_le_bytes().as_slice(), b"score"].concat());
        let mut f = [b"GGUF".as_slice(), &3u32.to_le_bytes(), &1u64.to_le_bytes(), &n_kv.to_le_bytes()].concat();
        f.extend(kvs);
        f.extend(17u64.to_le_bytes());
        f.extend(b"token_embd.weight");
        f.extend(2u32.to_le_bytes());
        f.extend([4u64, 8].iter().flat_map(|d| d.to_le_bytes()));
        f.extend([0u32.to_le_bytes().as_slice(), &0u64.to_le_bytes()].concat());
        while f.len() % 32 != 0 { f.push(0); }
        f.extend([0u8; 4 * 32]);
        let path = std::env::temp_dir().join(format!("nemo-cfg-{}-{n_block}-{n_mtp:?}.gguf", std::process::id()));
        std::fs::write(&path, &f).unwrap();
        let g = Gguf::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        g
    }

    fn config_file(n_block: u32, n_mtp: Option<u32>) -> NemoConfig {
        NemoConfig::from_gguf(&config_gguf(n_block, n_mtp)).unwrap()
    }

    #[test]
    fn rejects_rotated_experts() {
        let mut g = config_gguf(3, None);
        NemoConfig::from_gguf(&g).unwrap();
        g.meta.insert("prism.hadamard.version".into(), crate::gguf::Value::U32(1));
        let err = NemoConfig::from_gguf(&g).err().unwrap();
        assert!(err.to_string().contains("prism.hadamard"), "{err}");
    }

    #[test]
    fn mtp_block_is_not_a_layer() {
        let plain = config_file(4, None);
        assert_eq!((plain.n_layer, plain.n_head_kv.as_slice(), plain.n_ff_exp.as_slice()), (4, [0, 1, 1, 1].as_slice(), [0, 32, 32, 32].as_slice()));
        let mtp = config_file(5, Some(1));
        assert_eq!((mtp.n_layer, &mtp.n_head_kv, &mtp.n_ff, &mtp.n_ff_exp), (4, &plain.n_head_kv, &plain.n_ff, &plain.n_ff_exp));
        assert_eq!(config_file(4, Some(0)).n_layer, 4);
    }
}
