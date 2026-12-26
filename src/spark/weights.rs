use super::*;
use crate::quant::{GgmlType, dequant_row};
use serde_json::{Value, json};

pub(super) struct Loader<'a> {
    g: &'a Gguf,
    pub v11: bool,
    pub dim: usize,
    encoding: GgmlType,
    pub thresholds: [f32; 2],
    pub primes: [usize; 8],
    pub multipliers: [u64; 3],
}

impl<'a> Loader<'a> {
    pub fn new(g: &'a Gguf, ctx: usize) -> Result<Self> {
        ensure!(is(g), "expected a Spark GGUF");
        let ns = arch(g);
        let v11 = ns == ARCH11;
        let string = |k: &str| {
            g.meta
                .get(&format!("{ns}.{k}"))
                .and_then(|v| v.as_str())
                .with_context(|| format!("missing {k}"))
        };
        let encoding = match g.get(&format!("{ns}.layout_version"))?.as_u64() {
            Some(1) => GgmlType::F32,
            Some(2) => match string("encoding")? {
                "F8_E4M3FN" => GgmlType::F8E4M3,
                "Q4_K" => GgmlType::Q4K,
                "Q6_K" => GgmlType::Q6K,
                x => anyhow::bail!("unsupported Spark encoding {x}"),
            },
            _ => anyhow::bail!("unsupported Spark layout"),
        };
        ensure!(
            matches!(string("variant")?, "chat" | "base"),
            "unsupported Spark variant"
        );
        let model: Value = serde_json::from_str(string("model_json")?)?;
        let ng: Value = serde_json::from_str(string("ngram_json")?)?;
        // These are the dimensions and operations of the Spark V1 forward below.
        // Optimizer fields and the optional Base MTP head don't affect next-token logits.
        let cfg = &model["config"];
        let limit = g
            .get(&format!("{ns}.context_length"))?
            .as_u64()
            .context("invalid Spark context length")?;
        check_context(limit, ctx)?;
        let mut expected = json!({
            "vocab_size":VOCAB,"d_model":256,"n_layers":6,"n_heads":4,"n_kv_heads":4,"head_dim":64,
            "d_ff":640,"moe_d_ff":256,"num_experts":8,"experts_per_token":2,"moe_layers":[2,3],
            "mixers":["GatedDelta","Mla","GatedDelta","Attention","GatedDelta","Mla"],
            "mla":{"n_heads":4,"content_dim":32,"rope_dim":32,"value_dim":64,"kv_rank":64},
            "gated_delta":{"n_heads":4,"key_dim":32,"value_dim":96,"conv_size":4,"gate_rank":16,"chunk":64},
            "shared_expert":true,"max_seq_len":limit,"rope_base":500000.0,"rope_scaling":null,
            "rmsnorm_eps":1e-6,"tie_embeddings":true,"causal":true,"lora":null,
            "looping":{"start":2,"len":2,"count":3},"moe_passes":3,
            "features":{"qk_norm":false,"attention_gate":null,"value_residual":false,"logit_softcap":null,"ngram":null},
            "attention_window":WINDOW,
            "ngram_memory":{"orders":[2,3],"heads":4,"rows":131072,"width":16,"pad_id":8191,"seed":0,"fuse_before":[1,2]}
        });
        if v11 {
            ensure!(
                string("loop_policy")? == "direct_first",
                "unsupported Spark loop policy"
            );
            let overrides = json!({
                "vocab_size":16384,"d_model":512,"n_layers":10,"n_heads":8,"n_kv_heads":2,
                "d_ff":2208,"moe_d_ff":384,"moe_layers":[],
                "mixers":["GatedDelta","Attention","Mla","GatedDelta","Attention","GatedDelta","Attention","Mla","GatedDelta","Mla"],
                "mla":{"n_heads":4,"content_dim":64,"rope_dim":64,"value_dim":128,"kv_rank":128},
                "gated_delta":{"n_heads":4,"key_dim":64,"value_dim":128,"conv_size":4,"gate_rank":32,"chunk":64},
                "looping":{"start":3,"len":4,"count":2},"attention_window":1024,
                "ngram_memory":{"orders":[2,3],"heads":4,"rows":234375,"width":16,"pad_id":16379,"seed":0,"fuse_before":[1,3]}
            });
            expected
                .as_object_mut()
                .unwrap()
                .extend(overrides.as_object().unwrap().clone());
        }
        for (k, v) in expected.as_object().unwrap() {
            ensure!(cfg.get(k) == Some(v), "unsupported Spark config field {k}");
        }
        let mor = &cfg["mor"];
        ensure!(
            mor["gate"] == "Plain"
                && mor["exited"] == "Visible"
                && mor["alpha"] == if v11 { 0.1 } else { 1.0 },
            "unsupported Spark depth routing"
        );
        ensure!(
            ng["config"] == cfg["ngram_memory"] && ng["vocab_size"] == vocab(g),
            "inconsistent Spark memory config"
        );
        let thresholds: [f32; 2] = serde_json::from_value(model["depth_thresholds"].clone())?;
        ensure!(
            thresholds.iter().all(|t| (0.0..=1.0).contains(t)),
            "invalid depth thresholds"
        );
        let primes: [usize; 8] = serde_json::from_value(ng["primes"].clone())?;
        ensure!(
            primes.iter().all(|n| (131072..262144).contains(n)),
            "invalid memory table size"
        );
        Ok(Self {
            g,
            v11,
            dim: if v11 { 512 } else { 256 },
            encoding,
            thresholds,
            primes,
            multipliers: serde_json::from_value(ng["multipliers"].clone())?,
        })
    }
    fn tensor(&self, name: &str, cols: usize, rows: usize) -> Result<Tensor<'a>> {
        let t = self
            .g
            .tensors
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        ensure!(
            t.dims == [cols as u64, rows as u64],
            "{name} expected [{cols}, {rows}], got {:?}",
            t.dims
        );
        let ty = if cols * rows < 4096 {
            GgmlType::F32
        } else if self.packed() && cols % 256 != 0 {
            GgmlType::F16
        } else {
            self.encoding
        };
        // Only layout 2 uses GGML I8 as raw FP8 storage.
        let scale = if ty == GgmlType::F8E4M3 {
            ensure!(t.ty == 24, "expected I8 storage for {name}");
            let key = format!("{}.fp8_scale.{name}", arch(self.g));
            self.g
                .get(&key)?
                .as_f32()
                .filter(|s| *s > 0. && s.is_finite())
                .with_context(|| format!("invalid {key}"))?
        } else {
            ensure!(
                GgmlType::from_u32(t.ty)? == ty,
                "expected {ty:?} for {name}"
            );
            1.
        };
        let stride = ty.row_bytes(cols as u64);
        let data = self.g.raw_bytes(t, stride * rows)?;
        if ty == GgmlType::F8E4M3 {
            ensure!(data.iter().all(|x| x & 127 != 127), "invalid FP8 in {name}");
        }
        Ok(Tensor {
            ty,
            data,
            scale,
            stride,
        })
    }
    fn packed(&self) -> bool {
        matches!(self.encoding, GgmlType::Q4K | GgmlType::Q6K)
    }
    pub fn table(&self, i: usize) -> Result<Tensor<'a>> {
        let n = self.primes[i];
        let (cols, rows) = if self.packed() {
            (256, n.div_ceil(16))
        } else {
            (16, n)
        };
        self.tensor(&format!("ngram.table.{i}.weight"), cols, rows)
    }
    pub fn matrix(&self, name: &str, cols: usize, rows: usize) -> Result<Matrix> {
        let t = self.tensor(name, cols, rows)?;
        let mut data = vec![0.; cols * rows];
        t.read(0, &mut data);
        ensure!(
            data.iter().all(|x| x.is_finite()),
            "nonfinite weight in {name}"
        );
        Ok(Matrix { cols, data })
    }
    pub fn vector(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        Ok(self.matrix(name, n, 1)?.data)
    }
}

pub(super) struct Tensor<'a> {
    ty: GgmlType,
    data: &'a [u8],
    scale: f32,
    stride: usize,
}
impl Tensor<'_> {
    fn read(&self, row: usize, out: &mut [f32]) {
        let start = row * self.stride;
        dequant_row(
            self.ty,
            &self.data[start..start + self.ty.row_bytes(out.len() as u64)],
            out,
        );
        if self.scale != 1. {
            for x in out {
                *x *= self.scale;
            }
        }
    }
    pub fn lookup(&self, row: usize, out: &mut [f32]) {
        if self.ty.block_elems() == 256 {
            let mut block = [0.; 256];
            self.read(row / 16, &mut block);
            let start = (row % 16) * 16;
            out.copy_from_slice(&block[start..start + 16]);
        } else {
            self.read(row, out);
        }
    }
}

fn check_context(limit: u64, ctx: usize) -> Result<()> {
    ensure!(
        limit == 2048 || limit == MAX_CTX as u64,
        "unsupported Spark context length {limit}"
    );
    ensure!(
        (1..=limit as usize).contains(&ctx),
        "Spark context must be 1..={limit}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_context_limits() {
        for limit in [2048, 32768] {
            assert!(check_context(limit, 0).is_err());
            assert!(check_context(limit, limit as usize).is_ok());
            assert!(check_context(limit, limit as usize + 1).is_err());
        }
        assert!(check_context(32768, 32000).is_ok());
        assert!(check_context(2048, 32000).is_err());
    }

    #[test]
    fn packed_memory_crosses_block_boundary() {
        let mut data = [0u8; 288];
        for block in data.chunks_exact_mut(144) {
            block[1] = 0x3c; // F16 unit scale
            block[4..8].fill(1);
            block[12..16].fill(1);
        }
        data[128..144].fill(0xa3);
        data[160..176].fill(0x04);
        let table = Tensor {
            ty: GgmlType::Q4K,
            data: &data,
            scale: 1.,
            stride: 144,
        };
        let mut out = [0.; 16];
        table.lookup(15, &mut out);
        assert_eq!(out, [10.; 16]);
        table.lookup(16, &mut out);
        assert_eq!(out, [4.; 16]);
    }

    #[test]
    fn fp8_memory_scales_raw_bits() {
        let table = Tensor {
            ty: GgmlType::F8E4M3,
            data: &[0xb8; 16],
            scale: 0.25,
            stride: 16,
        };
        let mut out = [0.; 16];
        table.lookup(0, &mut out);
        assert_eq!(out, [-0.25; 16]);
    }
}
