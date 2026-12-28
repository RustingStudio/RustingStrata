//! Mellum 2 / 2.1 GGUF metadata, tensor layout, and YaRN configuration validation.

use crate::config::ModelConfig;
use crate::gguf::Gguf;
use anyhow::{Context, ensure};

pub const ARCH: &str = "mellum";

/// Mellum uses plain NeoX RoPE on local sliding-window layers and YaRN on full-attention layers.
#[derive(Clone, Debug)]
pub struct MellumRope {
    pub local_base: f32,
    pub factor: f32,
    pub original_context: usize,
    pub context: usize,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub attention_factor: f32,
}

fn mellum_dimension(g: &Gguf, key: &str) -> anyhow::Result<u64> {
    let k = format!("{ARCH}.{key}");
    let value = g.get(&k)?;
    ensure!(!matches!(value, crate::gguf::Value::Bool(_)), "{k}: expected an integer");
    value.as_u64().filter(|&v| v > 0).with_context(|| format!("{k}: expected a positive dimension"))
}

impl MellumRope {
    fn parse(g: &Gguf) -> anyhow::Result<Self> {
        let real = |k: &str| -> anyhow::Result<f32> {
            let value = g.get(k)?;
            ensure!(!matches!(value, crate::gguf::Value::Bool(_)), "{k}: expected a number");
            value.as_f32().filter(|v| v.is_finite() && *v > 0.0)
                .with_context(|| format!("{k}: expected a finite positive value"))
        };
        ensure!(g.get("mellum.rope.scaling.type")?.as_str() == Some("yarn"), "expected Mellum YaRN scaling");
        ensure!(real("mellum.rope.freq_base")? > 1.0, "Mellum YaRN requires a frequency base above one");
        real("mellum.attention.layer_norm_rms_epsilon")?;
        let rope = Self {
            local_base: real("mellum.rope.freq_base_swa")?,
            factor: real("mellum.rope.scaling.factor")?,
            original_context: mellum_dimension(g, "rope.scaling.original_context_length")?.try_into()?,
            context: mellum_dimension(g, "context_length")?.try_into()?,
            beta_fast: real("mellum.rope.scaling.yarn_beta_fast")?,
            beta_slow: real("mellum.rope.scaling.yarn_beta_slow")?,
            attention_factor: real("mellum.rope.scaling.yarn_attn_factor")?,
        };
        ensure!(
            rope.factor >= 1.0 && rope.beta_fast > rope.beta_slow && rope.context >= rope.original_context,
            "invalid Mellum YaRN parameters"
        );
        if let Some(mul) = g.meta.get("mellum.rope.scaling.yarn_log_multiplier") {
            ensure!(
                !matches!(mul, crate::gguf::Value::Bool(_)),
                "mellum.rope.scaling.yarn_log_multiplier: expected a number"
            );
            let v = mul.as_f32().filter(|v| v.is_finite())
                .context("mellum.rope.scaling.yarn_log_multiplier: expected a finite number")?;
            ensure!(
                v == 0.0,
                "unsupported non-zero mellum.rope.scaling.yarn_log_multiplier ({v}): Mellum YaRN attention gain is already folded into mellum.rope.scaling.yarn_attn_factor"
            );
        }
        Ok(rope)
    }
}

/// Validate metadata and tensor shapes before the shared parser infers defaults or allocates layer vectors.
fn mellum_layout(g: &Gguf) -> anyhow::Result<()> {
    let size = |key: &str| mellum_dimension(g, key);
    let layers = size("block_count")?;
    let pattern = g.get("mellum.attention.sliding_window_pattern")?.as_arr().context("missing Mellum window array")?;
    ensure!(
        layers % 4 == 0 && pattern.len() as u64 == layers && pattern.iter().enumerate()
            .all(|(i, v)| v.as_u64() == Some(u64::from(i % 4 != 3))),
        "invalid Mellum sliding_window_pattern"
    );
    size("attention.sliding_window")?;
    let (d, h, kv) = (size("embedding_length")?, size("attention.head_count")?, size("attention.head_count_kv")?);
    let hd = size("attention.key_length")?;
    ensure!(h % kv == 0 && hd % 2 == 0 && size("attention.value_length")? == hd, "invalid Mellum GQA dimensions");
    let q = h.checked_mul(hd).context("Mellum query width overflow")?;
    let k = kv * hd;
    let (e, used, ff) = (size("expert_count")?, size("expert_used_count")?, size("expert_feed_forward_length")?);
    ensure!(used <= e && e <= 512, "invalid Mellum expert count or top-k");
    // Mellum 2 omits this key. Both generations normalize the selected softmax probabilities.
    if let Some(norm) = g.meta.get("mellum.expert_weights_norm") {
        ensure!(norm.as_u64() == Some(1), "Mellum requires normalized expert weights");
    }
    for (key, expected) in [
        ("nextn_predict_layers", 0), ("leading_dense_block_count", 0), ("expert_shared_count", 0),
        ("expert_shared_feed_forward_length", 0), ("expert_gating_func", 1), ("rope.dimension_count", hd),
    ] {
        if let Some(v) = g.meta.get(&format!("{ARCH}.{key}")) {
            ensure!(v.as_u64() == Some(expected), "unsupported {ARCH}.{key}");
        }
    }
    let check = |name: &str, dims: &[u64]| -> anyhow::Result<()> {
        let t = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
        ensure!(t.dims == dims, "{name}: expected {dims:?}, got {:?}", t.dims);
        Ok(())
    };
    let vocab = g.tensors.get("token_embd.weight").and_then(|t| t.dims.get(1)).copied()
        .filter(|&v| v > 0).context("invalid token_embd.weight")?;
    check("token_embd.weight", &[d, vocab])?;
    check("output.weight", &[d, vocab])?;
    check("output_norm.weight", &[d])?;
    for i in 0..layers {
        let tensor = |suffix: &str, dims: &[u64]| check(&format!("blk.{i}.{suffix}.weight"), dims);
        tensor("attn_norm", &[d])?;
        tensor("ffn_norm", &[d])?;
        tensor("attn_q_norm", &[hd])?;
        tensor("attn_k_norm", &[hd])?;
        tensor("attn_q", &[d, q])?;
        tensor("attn_k", &[d, k])?;
        tensor("attn_v", &[d, k])?;
        tensor("attn_output", &[q, d])?;
        tensor("ffn_gate_inp", &[d, e])?;
        tensor("ffn_gate_exps", &[d, ff, e])?;
        tensor("ffn_up_exps", &[d, ff, e])?;
        tensor("ffn_down_exps", &[ff, d, e])?;
    }
    Ok(())
}

/// Validate Mellum GGUF metadata and tensor layout, returning the parsed RoPE/YaRN parameters.
pub(crate) fn validate_and_parse(g: &Gguf) -> anyhow::Result<MellumRope> {
    mellum_layout(g)?;
    MellumRope::parse(g)
}

/// Post-parse sanity check on the assembled `ModelConfig` for Mellum.
pub(crate) fn validate_config(c: &ModelConfig, has_delta: bool) -> anyhow::Result<()> {
    ensure!(
        !has_delta && !c.attn_sinks && c.rope_layer.iter().all(|&v| v) && c.mrope_sections.is_none(),
        "unsupported Mellum attention configuration"
    );
    Ok(())
}
