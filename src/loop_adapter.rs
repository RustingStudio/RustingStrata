use anyhow::{Context, Result, ensure};
use ring::digest::{SHA256, digest};
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File, io::Read, path::Path};

pub(crate) struct Tensor {
    pub(crate) shape: Vec<usize>,
    pub(crate) values: Vec<f32>,
}

pub struct Adapter {
    pub(crate) depth: usize,
    pub(crate) compact: bool,
    pub(crate) hash: String,
    pub(crate) tensors: BTreeMap<String, Tensor>,
}

pub(crate) fn validate_trunk(
    c: &crate::config::ModelConfig,
    weights: &crate::weights::Weights<'_>,
) -> Result<()> {
    use crate::config::LayerKind;
    ensure!(
        c.arch == "qwen4exp" && (c.n_layer, c.n_embd, c.hc_n, c.hc_rank) == (40, 2048, 4, 256),
        "loop adapter requires the 40-layer Qwen4-35B-A3B trunk with four 2048-wide HC streams"
    );
    ensure!(
        (c.n_head, c.n_head_kv, c.head_dim, c.n_rot) == (16, 2, 256, 64)
            && (c.idx_n_head, c.idx_head_dim, c.idx_top_k) == (4, 128, 2048),
        "incompatible Qwen4 attention, RoPE or QSA dimensions"
    );
    ensure!(
        (
            c.ssm_d_inner,
            c.ssm_d_state,
            c.ssm_n_group,
            c.ssm_dt_rank,
            c.ssm_conv
        ) == (4096, 128, 16, 32, 4),
        "incompatible Qwen4 DeltaNet or convolution state dimensions"
    );
    ensure!(
        (
            c.n_expert,
            c.n_expert_used,
            c.n_ff_exp,
            c.n_ff_shexp,
            c.n_dense
        ) == (256, 8, 512, 512, 0)
            && c.n_embd_ple == 128,
        "incompatible Qwen4 expert configuration or PLE width"
    );
    ensure!(
        c.layers.len() == 40
            && c.layers.iter().enumerate().all(|(i, kind)| {
                *kind
                    == if i % 4 == 3 {
                        LayerKind::Attn
                    } else {
                        LayerKind::Delta
                    }
            })
            && c.phys_layer.iter().copied().eq(0..40),
        "loop adapter expects ten physical groups of three DeltaNet layers and one QSA layer"
    );
    for (il, kind) in c.layers.iter().enumerate() {
        ensure!(
            weights.layer(il, "ple_key.weight").is_ok() == (il == 1),
            "loop adapter expects PLE only in the second physical layer"
        );
        if *kind == LayerKind::Attn {
            weights
                .layer(il, "indexer.k_proj.weight")
                .with_context(|| {
                    format!("loop adapter requires the QSA indexer at physical layer {il}")
                })?;
        }
    }
    Ok(())
}

// Each pair pins both execution metadata and weights. A manifest copied from a different
// export is unsafe even when its tensor shapes agree (the bounded gates are pre-folded).
const BUNDLES: [(&str, &str); 4] = [
    (
        "4b8e443d23268f836adb4732fc3fc8efeacfd89af4b93a391b6029c69b830f45",
        "9d3f5f4bebcf73b7429e193bd918d6ac2b240b38d4f402e7a1d9c17273e82dd6",
    ),
    (
        "76efb3e8fddd698ce5904e2682551610a589fb63301971b7319c8059ac835f40",
        "c589e2b94a15703f52f79410dc7d0029502c104d46b4e9c2e6e691ca350ac8fc",
    ),
    (
        "1a1b2dd98be781d75f17925f34158923ceb97c9800d9db93b2c017391a99465d",
        "28aa4d1c8d8d84ed565f085655266cd8eec67f3443075084d631f21185e227ee",
    ),
    (
        "d36b1297fc699a221ba3269c023b03183d043be8967cba5bbca935e00ff31efe",
        "524a79685d138a227196895d7d5aa833886bf2ea7042409305940ad2115f220a",
    ),
];

fn bounded(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)
        .with_context(|| format!("opening {}", path.display()))?
        .take(limit + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= limit,
        "{} exceeds {limit} bytes",
        path.display()
    );
    Ok(bytes)
}

fn hash(data: &[u8]) -> String {
    digest(&SHA256, data)
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[derive(Deserialize)]
struct Manifest {
    num_passes: usize,
    sushi_compat: bool,
    sha256: String,
    tensor_count: usize,
}

#[derive(Deserialize)]
struct Header {
    shape: Vec<usize>,
    dtype: String,
    data_offsets: [usize; 2],
}

impl Adapter {
    pub fn load(dir: &Path, requested: Option<usize>) -> Result<Self> {
        let manifest = bounded(&dir.join("loop_adapter_mlx.json"), 65536)?;
        let manifest_id = hash(&manifest);
        let &(_, expected) = BUNDLES.iter().find(|b| b.0 == manifest_id)
            .context("unknown loop adapter manifest; use an unmodified default_t2 or default_t3 bundle at revision 7b08957d")?;
        let config: Manifest = serde_json::from_slice(&manifest)?;
        let depth = config.num_passes;
        let compact = config.sushi_compat;
        ensure!(
            matches!(depth, 2 | 3) && config.sha256 == expected,
            "incompatible trained depth or tensor revision in loop manifest"
        );
        ensure!(
            requested.is_none_or(|d| d == depth),
            "loop depth {requested:?} disagrees with adapter depth {depth}"
        );
        let bytes = bounded(&dir.join("loop_adapter_mlx.safetensors"), 25 << 20)?;
        let hash = hash(&bytes);
        ensure!(
            hash == expected,
            "loop adapter SHA-256 mismatch; expected {expected}, got {hash}"
        );
        let tensors = decode_tensors(&bytes, config.tensor_count)?;
        Ok(Self {
            depth,
            compact,
            hash,
            tensors,
        })
    }
}

fn decode_tensors(bytes: &[u8], expected_count: usize) -> Result<BTreeMap<String, Tensor>> {
    let header_len = u64::from_le_bytes(
        bytes
            .get(..8)
            .context("truncated safetensors length")?
            .try_into()?,
    );
    ensure!(header_len <= 65536, "oversized adapter tensor header");
    let end = 8 + header_len as usize;
    let header: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(bytes.get(8..end).context("truncated tensor header")?)?;
    let mut tensors = BTreeMap::new();
    for (name, h) in header {
        if name == "__metadata__" {
            continue;
        }
        let Header {
            shape,
            dtype,
            data_offsets: [start, stop],
        } = serde_json::from_value(h)?;
        let data = bytes[end..]
            .get(start..stop)
            .context("invalid adapter tensor extent")?;
        let width = match dtype.as_str() {
            "BF16" => 2,
            "F32" => 4,
            _ => anyhow::bail!("{name}: unexpected dtype {dtype}"),
        };
        ensure!(
            shape
                .iter()
                .try_fold(width, |n: usize, d| n.checked_mul(*d))
                == Some(data.len()),
            "{name}: shape and byte extent disagree"
        );
        let values: Vec<f32> = match dtype.as_str() {
            "BF16" => data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&v| half::bf16::from_le_bytes(v).to_f32())
                .collect(),
            "F32" => data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&v| f32::from_le_bytes(v))
                .collect(),
            _ => anyhow::bail!("{name}: unexpected dtype {dtype}"),
        };

        ensure!(
            values.iter().all(|x| x.is_finite()),
            "{name}: non-finite value"
        );
        tensors.insert(name, Tensor { shape, values });
    }
    ensure!(
        tensors.len() == expected_count,
        "adapter tensor count disagrees with manifest"
    );
    Ok(tensors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    #[ignore = "requires the pinned GGUF in STRATA_LOOP_GGUF"]
    fn qwen4_trunk_compatibility() -> Result<()> {
        let path = std::env::var("STRATA_LOOP_GGUF")?;
        let mut gguf = crate::gguf::Gguf::open(Path::new(&path))?;
        let config = crate::config::ModelConfig::from_gguf(&gguf)?;
        let weights = crate::weights::Weights::new(&gguf)?;
        validate_trunk(&config, &weights)?;
        let mut wrong = config.clone();
        wrong.layers.swap(2, 3);
        assert!(validate_trunk(&wrong, &weights).is_err());
        let mut wrong = config.clone();
        wrong.phys_layer[27] = 11;
        assert!(validate_trunk(&wrong, &weights).is_err());
        let mut wrong = config.clone();
        wrong.ssm_conv = 3;
        assert!(validate_trunk(&wrong, &weights).is_err());
        let mut wrong = config.clone();
        wrong.idx_top_k = 128;
        assert!(validate_trunk(&wrong, &weights).is_err());
        drop(weights);
        gguf.tensors.remove("blk.15.indexer.k_proj.weight").unwrap();
        let weights = crate::weights::Weights::new(&gguf)?;
        assert!(
            validate_trunk(&config, &weights)
                .unwrap_err()
                .to_string()
                .contains("QSA indexer at physical layer 15")
        );
        Ok(())
    }

    fn tensor(dtype: &str, shape: &[usize], extent: [usize; 2], values: &[u8]) -> Vec<u8> {
        let header = json!({"w": {"dtype": dtype, "shape": shape, "data_offsets": extent}});
        let header = serde_json::to_vec(&header).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(values);
        bytes
    }

    #[test]
    fn zero_and_nonfinite_values() {
        for (dtype, zero, nonfinite) in [
            ("F32", vec![0; 4], f32::INFINITY.to_le_bytes().to_vec()),
            ("BF16", vec![0; 2], half::bf16::NAN.to_le_bytes().to_vec()),
        ] {
            let extent = [0, zero.len()];
            let valid = decode_tensors(&tensor(dtype, &[1], extent, &zero), 1).unwrap();
            assert_eq!(valid["w"].values, [0.0]);
            let invalid = tensor(dtype, &[1], extent, &nonfinite);
            assert!(
                decode_tensors(&invalid, 1)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("non-finite")
            );
        }
    }

    #[test]
    fn malformed_headers_and_dimensions() {
        for bytes in [
            vec![0; 7],
            u64::MAX.to_le_bytes().to_vec(),
            32u64.to_le_bytes().to_vec(),
            tensor("I32", &[1], [0, 4], &[0; 4]),
            tensor("F32", &[2], [0, 4], &[0; 4]),
            tensor("F32", &[usize::MAX], [0, 4], &[0; 4]),
            tensor("F32", &[1], [4, 0], &[0; 4]),
            tensor("F32", &[1], [0, 8], &[0; 4]),
        ] {
            assert!(decode_tensors(&bytes, 1).is_err());
        }
        assert!(decode_tensors(&tensor("F32", &[1], [0, 4], &[0; 4]), 2).is_err());
    }
}
