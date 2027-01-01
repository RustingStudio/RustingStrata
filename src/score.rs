use anyhow::Context;
use rayon::prelude::*;
use rusting_strata::{nemochonk::forward::NemoModel, ops};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

/// Parsed token IDs for `rustingstrata score`.
#[derive(Debug, PartialEq, Eq)]
pub struct ScoreInput {
    pub prompt: Vec<u32>,
    pub continuation: Vec<u32>,
}

/// Read `score --input` (file path or `"-"` for stdin) and parse `{"prompt": [...], "continuation": [...]}`.
pub fn read_score_input(input: &str) -> anyhow::Result<ScoreInput> {
    let text = if input == "-" {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).context("reading stdin for score --input")?;
        s
    } else {
        std::fs::read_to_string(input).with_context(|| format!("reading score --input {input}"))?
    };
    parse_score_input(&text)
}

/// Parse and validate `score` JSON input.
pub fn parse_score_input(text: &str) -> anyhow::Result<ScoreInput> {
    let v: serde_json::Value = serde_json::from_str(text).context("parsing score --input JSON")?;
    let ids = |k: &str| -> anyhow::Result<Vec<u32>> {
        v[k].as_array()
            .with_context(|| format!("missing {k}"))?
            .iter()
            .map(|x| x.as_u64().and_then(|x| u32::try_from(x).ok()).context("bad id"))
            .collect()
    };
    let prompt = ids("prompt")?;
    let continuation = ids("continuation")?;
    anyhow::ensure!(!prompt.is_empty() && !continuation.is_empty(), "empty prompt or continuation");
    Ok(ScoreInput { prompt, continuation })
}

/// A conversation of `score --request`: its tokens, and the positions to score with the token ids asked for at each. Position `i` is the
/// distribution after tokens `0..=i`.
#[derive(Debug, PartialEq, Eq)]
pub struct Conversation {
    pub tokens: Vec<u32>,
    pub rows: Vec<(usize, Vec<u32>)>,
}

/// Parse a request file of Basalt's quality suite (`make_req.py`), all little-endian `i32`: the number of conversations, then for each
/// one its token count and tokens, its row count and for each row the position, the number of ids and the ids.
pub fn parse_request(raw: &[u8]) -> anyhow::Result<Vec<Conversation>> {
    /// The next `n` values, which must not be negative.
    fn take(raw: &mut &[u8], n: usize) -> anyhow::Result<Vec<u32>> {
        let (head, rest) = n.checked_mul(4).and_then(|n| raw.split_at_checked(n)).context("the file ends early")?;
        *raw = rest;
        head.chunks_exact(4).map(|b| {
            let v = i32::from_le_bytes(b.try_into().unwrap());
            u32::try_from(v).ok().with_context(|| format!("negative value {v}"))
        }).collect()
    }
    fn one(raw: &mut &[u8]) -> anyhow::Result<usize> { Ok(take(raw, 1)?[0] as usize) }
    let mut left = raw;
    let n = one(&mut left)?;
    anyhow::ensure!(n > 0, "no conversations");
    let convs = (0..n).map(|c| (|| {
        let len = one(&mut left)?;
        anyhow::ensure!(len > 0, "no tokens");
        let tokens = take(&mut left, len)?;
        let rows = (0..one(&mut left)?).map(|_| {
            let (at, k) = (one(&mut left)?, one(&mut left)?);
            anyhow::ensure!(at < len, "position {at} of {len} tokens");
            Ok((at, take(&mut left, k)?))
        }).collect::<anyhow::Result<_>>()?;
        Ok(Conversation { tokens, rows })
    })().with_context(|| format!("conversation {c}"))).collect::<anyhow::Result<_>>()?;
    anyhow::ensure!(left.is_empty(), "{} bytes after the last conversation", left.len());
    Ok(convs)
}

/// Whether the model can run `convs`: every token in its vocabulary of `n_vocab`, every conversation within its context of `n_ctx`.
pub fn check_request(convs: &[Conversation], n_vocab: usize, n_ctx: usize) -> anyhow::Result<()> {
    for (c, conv) in convs.iter().enumerate() {
        anyhow::ensure!(conv.tokens.len() <= n_ctx, "conversation {c} has {} tokens, the context {n_ctx} (--ctx)", conv.tokens.len());
        if let Some(t) = conv.tokens.iter().chain(conv.rows.iter().flat_map(|r| &r.1)).find(|&&t| t as usize >= n_vocab) {
            anyhow::bail!("conversation {c}: token id {t} out of range (vocabulary has {n_vocab} tokens)");
        }
    }
    Ok(())
}

/// What `--logprobs` holds for one position: the log-probabilities at `ids`, the probability left for all other tokens, both `f32`, and
/// the likeliest token as `i32`.
fn logprob_row(logits: &[f32], ids: &[u32]) -> Vec<u8> {
    let top = ops::argmax(logits);
    let max = logits[top] as f64;
    let lse = max + logits.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln();
    let lp: Vec<f64> = ids.iter().map(|&i| logits[i as usize] as f64 - lse).collect();
    let rest = (1.0 - lp.iter().map(|p| p.exp()).sum::<f64>()).max(0.0);
    lp.iter().chain([&rest]).flat_map(|&v| (v as f32).to_le_bytes()).chain((top as i32).to_le_bytes()).collect()
}

/// Run each conversation as one prompt and write a `logprob_row` for every position asked for, in the order of the request.
pub fn write_logprobs(m: &mut NemoModel, convs: &[Conversation], w: &mut impl Write) -> anyhow::Result<()> {
    let (mut tokens, mut scored) = (0, 0);
    for (c, conv) in convs.iter().enumerate() {
        m.reset();
        let hidden = m.prefill_hidden(&conv.tokens).with_context(|| format!("conversation {c}"))?;
        for rows in conv.rows.chunks(64) {
            let logits = m.logits_of(&rows.iter().map(|r| &hidden[r.0][..]).collect::<Vec<_>>());
            let lines: Vec<Vec<u8>> = logits.par_chunks_exact(logits.len() / rows.len()).zip(rows).map(|(l, r)| logprob_row(l, &r.1)).collect();
            for l in lines { w.write_all(&l).context("writing --logprobs")?; }
        }
        (tokens, scored) = (tokens + conv.tokens.len(), scored + conv.rows.len());
        if c % 20 == 19 || c + 1 == convs.len() { rusting_strata::say!("score: {} of {} conversations, {tokens} tokens, {scored} positions", c + 1, convs.len()); }
    }
    w.flush().context("writing --logprobs")
}

/// Write one row of raw IEEE-754 `f32` little-endian logits.
pub fn write_logits_f32_le(w: &mut impl Write, logits: &[f32]) -> std::io::Result<()> {
    for &v in logits { w.write_all(&v.to_le_bytes())?; }
    Ok(())
}

/// Record argmax and normalized top-5 logprobs for one continuation position, optionally streaming raw logits.
pub fn record_score_position(
    logits: &[f32],
    expected_vocab: &mut Option<usize>,
    argmax: &mut Vec<usize>,
    top5: &mut Vec<Vec<(usize, f32)>>,
    logit_out: Option<&mut impl Write>,
    full_logits_path: Option<&Path>,
) -> anyhow::Result<()> {
    anyhow::ensure!(!logits.is_empty(), "score received an empty logit vector");
    if let Some(w) = logit_out {
        match *expected_vocab {
            Some(v) => anyhow::ensure!(logits.len() == v, "inconsistent logit width: expected {v}, got {}", logits.len()),
            None => *expected_vocab = Some(logits.len()),
        }
        write_logits_f32_le(w, logits).with_context(|| match full_logits_path {
            Some(p) => format!("writing --full-logits {}", p.display()),
            None => "writing --full-logits".to_string(),
        })?;
    }
    let lse = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let lse = lse + logits.iter().map(|x| (x - lse).exp()).sum::<f32>().ln();
    argmax.push(ops::argmax(logits));
    top5.push(ops::top_k(logits, 5).into_iter().map(|j| (j, logits[j] - lse)).collect());
    Ok(())
}

/// An error if the output file of `option` already exists.
pub fn ensure_new(option: &str, p: &Path) -> anyhow::Result<()> {
    anyhow::ensure!(
        !p.try_exists().with_context(|| format!("checking {option} {}", p.display()))?,
        "creating {option} {}: file already exists (refusing to overwrite)",
        p.display()
    );
    Ok(())
}

/// Create the output file of `option`, never an existing one.
pub fn create_new(option: &str, p: &Path) -> anyhow::Result<BufWriter<File>> {
    Ok(BufWriter::new(OpenOptions::new().write(true).create_new(true).open(p).with_context(|| format!("creating {option} {}", p.display()))?))
}

/// Incremental writer for `score --full-logits`. Never overwrites or truncates an existing file.
pub struct ScoreWriter {
    path: Option<PathBuf>,
    out: Option<BufWriter<File>>,
    expected_vocab: Option<usize>,
}

impl ScoreWriter {
    /// Fail fast before model loading if `--full-logits` already exists.
    pub fn preflight(path: Option<&Path>) -> anyhow::Result<()> { path.map_or(Ok(()), |p| ensure_new("--full-logits", p)) }

    /// Create the `--full-logits` output file exclusively (`create_new`), after model and input validation.
    pub fn create(path: Option<&Path>) -> anyhow::Result<Self> {
        let out = match path {
            Some(p) => Some(create_new("--full-logits", p)?),
            None => None,
        };
        Ok(Self { path: path.map(Path::to_path_buf), out, expected_vocab: None })
    }

    /// Record one continuation position's `argmax`, normalized `top5`, and incremental `--full-logits` row.
    pub fn record_position(
        &mut self,
        logits: &[f32],
        argmax: &mut Vec<usize>,
        top5: &mut Vec<Vec<(usize, f32)>>,
    ) -> anyhow::Result<()> {
        record_score_position(
            logits,
            &mut self.expected_vocab,
            argmax,
            top5,
            self.out.as_mut(),
            self.path.as_deref(),
        )
    }

    /// Flush buffered full-logit writes.
    pub fn finish(mut self) -> anyhow::Result<()> {
        if let Some(w) = &mut self.out {
            w.flush().with_context(|| match &self.path {
                Some(p) => format!("flushing --full-logits {}", p.display()),
                None => "flushing --full-logits".to_string(),
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{check_request, logprob_row, parse_request, parse_score_input, read_score_input, record_score_position, write_logits_f32_le, ScoreInput, ScoreWriter};
    use rusting_strata::ops;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            let dir = std::env::temp_dir().join(format!("rs_score_test_{tag}_{}_{}", std::process::id(), nanos));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }

    #[test]
    fn parse_score_input_validates_fields_and_non_empty() {
        assert_eq!(
            parse_score_input(r#"{"prompt":[1,2],"continuation":[3,4]}"#).unwrap(),
            ScoreInput { prompt: vec![1, 2], continuation: vec![3, 4] }
        );
        assert!(parse_score_input("{bad json").is_err());
        assert!(parse_score_input(r#"{"continuation":[1]}"#).is_err());
        assert!(parse_score_input(r#"{"prompt":[],"continuation":[1]}"#).is_err());
        assert!(parse_score_input(r#"{"prompt":[1],"continuation":[]}"#).is_err());
    }

    #[test]
    fn parse_request_reads_what_it_should_and_nothing_else() {
        let parse = |v: &[i32]| parse_request(&v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        // Two conversations: tokens 5 6 7 with positions 0 (ids 1 2) and 2 (no ids), and token 8 with nothing to score.
        let good = [2, 3, 5, 6, 7, 2, 0, 2, 1, 2, 2, 0, 1, 8, 0];
        let convs = parse(&good).unwrap();
        assert_eq!(convs.len(), 2);
        assert_eq!((&convs[0].tokens[..], &convs[0].rows[..]), (&[5, 6, 7][..], &[(0, vec![1, 2]), (2, vec![])][..]));
        assert_eq!((&convs[1].tokens[..], convs[1].rows.len()), (&[8][..], 0));
        for n in 0..good.len() { assert!(parse(&good[..n]).is_err(), "{n} values"); }
        assert!(parse_request(&[1, 0, 0]).is_err());
        let says = |v: &[i32], what: &str| { let e = format!("{:#}", parse(v).unwrap_err()); assert!(e.contains(what), "{e}"); };
        says(&[&good[..], &[0]].concat(), "4 bytes after the last conversation");
        says(&[0], "no conversations");
        says(&[-1], "negative value -1");
        says(&[i32::MAX], "conversation 0: the file ends early");
        says(&[1, 0], "no tokens");
        says(&[1, -1], "negative value -1");
        says(&[1, i32::MAX, 5], "the file ends early");
        says(&[1, 1, -5, 0], "negative value -5");
        says(&[1, 1, 5, -1], "negative value -1");
        says(&[1, 1, 5, i32::MAX], "the file ends early");
        says(&[1, 1, 5, 1, -1, 0], "negative value -1");
        says(&[1, 1, 5, 1, 1, 0], "position 1 of 1 tokens");
        says(&[1, 1, 5, 1, 0, -1], "negative value -1");
        says(&[1, 1, 5, 1, 0, 1, -7], "negative value -7");

        assert!(check_request(&convs, 9, 3).is_ok());
        assert!(check_request(&convs, 8, 3).unwrap_err().to_string().contains("conversation 1: token id 8 out of range"));
        assert!(check_request(&convs, 9, 2).unwrap_err().to_string().contains("conversation 0 has 3 tokens, the context 2"));
    }

    #[test]
    fn logprob_row_gives_the_rest_and_the_likeliest_token() {
        // Probabilities 1/8, 1/2, 1/4, 1/8, with logits shifted by a constant.
        let logits = [0.125f32, 0.5, 0.25, 0.125].map(|p| p.ln() + 20.0);
        let row = |ids: &[u32]| {
            let b = logprob_row(&logits, ids);
            let (f, top) = b.split_at(b.len() - 4);
            (f.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>(), i32::from_le_bytes(top.try_into().unwrap()))
        };
        // The logits near 20 are `f32`, in steps of 1.9e-6.
        let near = |got: &[f32], want: &[f32]| assert!(got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() < 4e-6), "{got:?} for {want:?}");
        let (got, top) = row(&[2, 0]);
        near(&got, &[0.25f32.ln(), 0.125f32.ln(), 0.625]);
        assert_eq!(top, 1);
        near(&row(&[]).0, &[1.0]);
        near(&row(&[0, 1, 2, 3]).0, &[0.125f32.ln(), 0.5f32.ln(), 0.25f32.ln(), 0.125f32.ln(), 0.0]);
    }

    #[test]
    fn write_logits_f32_le_encodes_little_endian_rows() {
        let row0 = [0.0f32, -1.5, 3.25];
        let row1 = [f32::from_bits(0x3f800000), -0.0f32, 42.0];
        let mut buf = Vec::new();
        write_logits_f32_le(&mut buf, &row0).unwrap();
        write_logits_f32_le(&mut buf, &row1).unwrap();
        assert_eq!(buf.len(), 6 * 4);
        let decoded: Vec<f32> = buf.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        for (got, want) in decoded.iter().zip(row0.iter().chain(&row1)) {
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }

    #[test]
    fn record_score_position_matches_json_stats_and_checks_width() {
        let rows = [
            vec![0.5f32, -2.0, 3.0, 1.25, -0.5, 2.5, 0.0],
            vec![-1.0f32, 4.5, 0.25, 2.0, 1.0, -3.0, 3.5],
        ];
        let mut expected_vocab = None;
        let (mut argmax, mut top5) = (Vec::new(), Vec::new());
        let mut buf = Vec::new();
        for row in &rows {
            record_score_position(row, &mut expected_vocab, &mut argmax, &mut top5, Some(&mut buf), None).unwrap();
        }
        assert_eq!(expected_vocab, Some(7));
        assert_eq!(buf.len(), rows.len() * 7 * 4);
        for (pos, row_bytes) in buf.chunks_exact(7 * 4).enumerate() {
            let decoded: Vec<f32> = row_bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let lse = decoded.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let lse = lse + decoded.iter().map(|x| (x - lse).exp()).sum::<f32>().ln();
            assert_eq!(ops::argmax(&decoded), argmax[pos]);
            let expected_top5: Vec<(usize, f32)> = ops::top_k(&decoded, 5).into_iter().map(|j| (j, decoded[j] - lse)).collect();
            assert_eq!(expected_top5, top5[pos]);
        }
        let err = record_score_position(&[1.0, 2.0], &mut expected_vocab, &mut argmax, &mut top5, Some(&mut buf), None).unwrap_err();
        assert!(err.to_string().contains("inconsistent logit width"));
    }

    #[test]
    fn score_writer_rejects_existing_and_alias_files_without_truncating() {
        let dir = TempDir::new("no_overwrite");
        let existing = dir.0.join("existing.bin");
        let sentinel = b"keep-existing-bytes";
        std::fs::write(&existing, sentinel).unwrap();

        assert!(ScoreWriter::preflight(Some(&existing)).is_err());
        assert!(ScoreWriter::create(Some(&existing)).is_err());
        assert_eq!(std::fs::read(&existing).unwrap(), sentinel);

        // Input/model alias: passing the input JSON or model path as --full-logits must fail without modifying it.
        let input_path = dir.0.join("input.json");
        let input_json = r#"{"prompt":[1,2],"continuation":[3]}"#;
        std::fs::write(&input_path, input_json).unwrap();
        assert_eq!(read_score_input(input_path.to_str().unwrap()).unwrap().prompt, vec![1, 2]);
        assert!(ScoreWriter::preflight(Some(&input_path)).is_err());
        assert!(ScoreWriter::create(Some(&input_path)).is_err());
        assert_eq!(std::fs::read_to_string(&input_path).unwrap(), input_json);

        let model_alias = dir.0.join("model.gguf");
        std::fs::write(&model_alias, b"GGUF").unwrap();
        assert!(ScoreWriter::preflight(Some(&model_alias)).is_err());
        assert!(ScoreWriter::create(Some(&model_alias)).is_err());
        assert_eq!(std::fs::read(&model_alias).unwrap(), b"GGUF");
    }

    #[test]
    fn score_writer_writes_new_output_and_skips_creation_on_invalid_input() {
        let dir = TempDir::new("create_new");
        let invalid_out = dir.0.join("not_created.bin");
        assert!(parse_score_input("{not json").is_err());
        assert!(!invalid_out.exists());

        let out_path = dir.0.join("logits.bin");
        ScoreWriter::preflight(Some(&out_path)).unwrap();
        let mut writer = ScoreWriter::create(Some(&out_path)).unwrap();
        let (mut argmax, mut top5) = (Vec::new(), Vec::new());
        writer.record_position(&[1.0, 3.0, -2.0], &mut argmax, &mut top5).unwrap();
        writer.finish().unwrap();
        assert_eq!(argmax, vec![1]);
        assert_eq!(std::fs::read(&out_path).unwrap().len(), 3 * 4);
    }
}
