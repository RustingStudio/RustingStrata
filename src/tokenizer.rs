//! GPT-2 style byte-level BPE built from GGUF tokenizer metadata.

use crate::gguf::Gguf;
use anyhow::{Context, anyhow, bail};
use std::collections::HashMap;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, PreTokenizerWrapper, SplitDelimiterBehavior};

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN35` pre-tokenizer regex.
const QWEN35_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN2` pre-tokenizer regex (qwen3, qwen3moe, qwen3next).
const QWEN2_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_CHATGLM4` (GLM-4/5): digits in groups of up to 3.
const GLM4_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// MiniCPM5 first isolates groups of up to three digits, then applies the model's word split.
const MINICPM5_RE: [&str; 2] = [r"\p{N}{1,3}", r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"];

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM` (DeepSeek-V4): three splits applied one after another.
const JOYAI_RE: [&str; 3] = [
    r"\p{N}{1,3}",
    "[一-龥\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+",
    "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+",
];

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_FLINT`: digits in groups of three, CJK runs, then Llama-3-style words.
/// GPT-4o (o200k), used by Inkling 2: case-aware words with an optional contraction, digits in groups of three.
const GPT4O_RE: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const FLINT_RE: [&str; 3] = [
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_RAON` (KRAFTON Raon-1 mini): CJK runs, space-joined words, 3-digit groups, NFC normalized.
const RAON_RE: &str = " ?[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+| ?(?:(?:(?![\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}])\\p{L})\\p{M}*)+(?: (?:(?:(?![\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}])\\p{L})\\p{M}*)+)*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// llama.cpp `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3` (Mistral Tekken, NemoChonk): case-aware words, digits in right-aligned groups of three.
const TEKKEN_NUM3_RE: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Tekken splits each digit separately.
const TEKKEN_RE: &str = r"[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))*((?=[\p{L}])([^A-Z]))+|[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))+((?=[\p{L}])([^A-Z]))*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    eos: Vec<u32>,
    /// The BOS id when the GGUF asks for one at the start (`tokenizer.ggml.add_bos_token`).
    bos: Option<u32>,
    /// Control and user-defined tokens (types 3 and 4).
    special: Vec<bool>,
    /// Gemma 4 vocabulary: U+2581 for a space, `<0xXX>` for a byte.
    spm: bool,
    bytes: std::sync::OnceLock<Vec<Vec<u8>>>,
    gbytes: std::sync::OnceLock<std::sync::Arc<Vec<Vec<u8>>>>,
}

/// The BOS id when the GGUF asks for one at the start of a prompt.
fn add_bos(g: &Gguf) -> Option<u32> {
    let on = g.meta.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_u64()) == Some(1);
    on.then(|| g.meta.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32)).flatten()
}

/// GPT-2 byte-level BPE writes byte `b` as one printable char: itself for the printable ones, 256 + n for the n-th
/// other byte. This is its inverse.
fn gpt2_byte(c: char) -> Option<u8> {
    let printable = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let c = c as u32;
    if printable(c) { return Some(c as u8); }
    (0..256u32).filter(|&b| !printable(b)).nth(c.checked_sub(256)? as usize).map(|b| b as u8)
}

/// Drops merges whose parts or result are not in the vocab: `BPE::build` refuses them, llama.cpp loads them and never applies them.
/// The result is `a + b`, as the crate builds it with no `continuing_subword_prefix`.
fn known_merges(vocab: &HashMap<String, u32>, merges: Vec<(String, String)>) -> Vec<(String, String)> {
    let n = merges.len();
    let kept: Vec<_> = merges.into_iter()
        .filter(|(a, b)| vocab.contains_key(a) && vocab.contains_key(b) && vocab.contains_key(&format!("{a}{b}")))
        .collect();
    if kept.len() < n { crate::detail!("tokenizer: skipped {} merges with tokens not in the vocab", n - kept.len()); }
    kept
}

/// Pre-tokenizer split regexes supported for `tokenizer.ggml.model = "gpt2"`.
fn pre_regexes(pre: &str) -> Option<&'static [&'static str]> {
    Some(match pre {
        "qwen35" | "qwen4" => &[QWEN35_RE],
        "qwen2" => &[QWEN2_RE],
        "joyai-llm" | "hy_v4" => &JOYAI_RE,
        "mellum2" => &[], // Digits followed by the GPT-2 ByteLevel splitter below.
        "flint" => &FLINT_RE,
        "minicpm5" => &MINICPM5_RE, // tokenizer.ggml.pre, independent of general.architecture = minicpm5_moe
        "glm4" | "glm5" | "chatglm-bpe" => &[GLM4_RE],
        "inkling2" | "gigachat4" | "llama4" => &[GPT4O_RE],
        "raon" => &[RAON_RE],
        "tekken" => &[TEKKEN_RE],
        "tekken-num3" => &[TEKKEN_NUM3_RE],
        _ => return None,
    })
}

impl Tokenizer {
    /// Whether `g`'s tokenizer metadata (`tokenizer.ggml.model` and `tokenizer.ggml.pre`), when present,
    /// is supported by `from_gguf`. Omitted keys remain allowed for minimal header-only test fixtures.
    pub fn supports_gguf(g: &Gguf) -> bool {
        if crate::spark::is(g) { return g.meta.get(&format!("{}.tokenizer_json", crate::spark::arch(g))).and_then(|v| v.as_str()).is_some(); }
        let Some(val) = g.meta.get("tokenizer.ggml.model") else { return true };
        let Some(model) = val.as_str() else { return false };
        if model == "gemma4" { return true; }
        if model != "gpt2" { return false; }
        match g.meta.get("tokenizer.ggml.pre") {
            None => true,
            Some(pre) => pre.as_str().is_some_and(|p| pre_regexes(p).is_some()),
        }
    }

    pub fn from_gguf(g: &Gguf) -> anyhow::Result<Tokenizer> {
        if crate::spark::is(g) {
            let ns = crate::spark::arch(g);
            let json = g.get(&format!("{ns}.tokenizer_json"))?.as_str().context("Spark tokenizer_json")?;
            let inner: tokenizers::Tokenizer = serde_json::from_str(json).context("invalid Spark tokenizer")?;
            let vocab = crate::spark::vocab(g);
            let user = (vocab - 9) as u32;
            anyhow::ensure!(inner.get_vocab_size(true) == vocab, "invalid Spark vocabulary");
            for (i, marker) in ["<|user|>", "<|assistant|>", "<|system|>", "<|end|>", "<|endoftext|>"].iter().enumerate() {
                anyhow::ensure!(inner.token_to_id(marker) == Some(user + i as u32), "invalid Spark marker {marker}");
            }
            let mut eos = vec![user + 3, user + 4];
            if g.get(&format!("{ns}.variant"))?.as_str() == Some("chat") { eos.extend([user, user + 1, user + 2]); }
            return Ok(Self { inner, eos, bos: None,
                special: (0..vocab).map(|id| id >= user as usize).collect(), spm: false,
                bytes: Default::default(), gbytes: Default::default() });
        }
        if Gguf::is_ple_only(&g.tensors) && !g.meta.contains_key("tokenizer.ggml.model") {
            bail!("this GGUF holds only the PLE n-gram table. Load the matching model GGUF and pass this file with --ple or set its path in the n-gram table field in Settings");
        }
        let model = g.get("tokenizer.ggml.model")?.as_str().unwrap_or("");
        if model == "gemma4" { return Self::gemma4(g); }
        if model != "gpt2" { bail!("unsupported tokenizer model '{model}'"); }
        let pre = g.get("tokenizer.ggml.pre")?.as_str().unwrap_or("");
        let res = pre_regexes(pre).with_context(|| format!("unsupported pre-tokenizer '{pre}'"))?;
        let strs = |k: &str| -> anyhow::Result<Vec<String>> {
            g.get(k)?.as_arr().with_context(|| format!("{k}: not an array"))?
                .iter().map(|v| v.as_str().map(str::to_string).with_context(|| format!("{k}: not a string"))).collect()
        };
        let tokens = strs("tokenizer.ggml.tokens")?;
        let merges = strs("tokenizer.ggml.merges")?
            .into_iter()
            .map(|m| m.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())).context("bad merge"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let merges = known_merges(&vocab, merges);
        // llama.cpp `qwen4`: the QWEN35 split, and a piece already in the vocabulary is one token (`ignore_merges`).
        let bpe = BPE::builder().vocab_and_merges(vocab, merges).ignore_merges(matches!(pre, "qwen4" | "tekken" | "tekken-num3")).build().map_err(|e| anyhow!("{e}"))?;

        let mut inner = tokenizers::Tokenizer::new(bpe);
        if pre == "raon" {
            inner.with_normalizer(Some(tokenizers::normalizers::unicode::NFC));
        }
        let mut pre_tok = Vec::new();
        for re in res {
            let split = Split::new(SplitPattern::Regex((*re).into()), SplitDelimiterBehavior::Isolated, false)
                .map_err(|e| anyhow!("{e}"))?;
            pre_tok.push(PreTokenizerWrapper::Split(split));
        }
        if pre == "mellum2" {
            pre_tok.push(tokenizers::pre_tokenizers::digits::Digits::new(true).into());
        }
        pre_tok.push(PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, false, pre == "mellum2")));
        inner.with_pre_tokenizer(Some(Sequence::new(pre_tok)));
        inner.with_decoder(Some(ByteLevelDecoder::default()));

        let types = g.get("tokenizer.ggml.token_type")?.as_arr().context("token_type")?;
        let special: Vec<AddedToken> = types.iter().enumerate()
            .filter(|(_, t)| matches!(t.as_u64(), Some(3 | 4)))
            .map(|(i, _)| AddedToken::from(tokens[i].clone(), true))
            .collect();
        inner.add_special_tokens(&special);
        let special = types.iter().map(|t| matches!(t.as_u64(), Some(3 | 4))).collect();

        let mut eos: Vec<u32> = g.meta.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32).into_iter().collect();
        if let Some(a) = g.meta.get("tokenizer.ggml.eog_token_ids").and_then(|v| v.as_arr()) {
            for v in a { if let Some(id) = v.as_u64().map(|x| x as u32) && !eos.contains(&id) { eos.push(id); } }
        }
        for t in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = inner.token_to_id(t) && !eos.contains(&id) { eos.push(id); }
        }
        if pre == "inkling2" {
            if let Some(id) = inner.token_to_id("<|content_model_end_sampling|>") && !eos.contains(&id) { eos.push(id); }
        }
        // Muse shares the Inkling pre-tokenizer but ends a turn with its own marker.
        if g.meta.get("general.architecture").and_then(|v| v.as_str()) == Some(crate::muse_glimmer::ARCH)
            && let Some(id) = inner.token_to_id("<|eot|>") && !eos.contains(&id) { eos.push(id); }
        // A GigaChat 4 reply ends with the turn separator.
        if pre == "gigachat4" && let Some(id) = inner.token_to_id("<|message_sep|>") && !eos.contains(&id) { eos.push(id); }
        if pre == "flint" {
            // llama.cpp treats these turn markers as end of generation for Flint.
            for t in ["<|user|>", "<|observation|>"] {
                if let Some(id) = inner.token_to_id(t) && !eos.contains(&id) { eos.push(id); }
            }
        }
        let mut tok = Tokenizer { inner, eos, bos: add_bos(g), special, spm: false, bytes: Default::default(), gbytes: Default::default() };
        // MiniCPM-o can close a transcription before the usual ChatML stop.
        if tok.is_minicpm_o55() && let Some(id) = tok.token_id("<|tts_eos|>") && !tok.eos.contains(&id) {
            tok.eos.push(id);
        }
        Ok(tok)
    }

    /// Gemma 4: SPM-style BPE. Spaces become U+2581, merges run over each newline-free run of raw UTF-8, unknown bytes fall back to <0xXX>.
    fn gemma4(g: &Gguf) -> anyhow::Result<Tokenizer> {
        use tokenizers::decoders::{byte_fallback::ByteFallback, fuse::Fuse, sequence::Sequence as DSeq, DecoderWrapper};
        use tokenizers::normalizers::Replace;
        let tokens: Vec<String> = g.get("tokenizer.ggml.tokens")?.as_arr().context("tokens")?
            .iter().map(|v| v.as_str().map(str::to_string).context("token")).collect::<anyhow::Result<_>>()?;
        let merges = g.get("tokenizer.ggml.merges")?.as_arr().context("merges")?.iter()
            .map(|v| v.as_str().and_then(|m| m.split_once(' ')).map(|(a, b)| (a.to_string(), b.to_string())).context("bad merge"))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let vocab: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let merges = known_merges(&vocab, merges);
        let bpe = BPE::builder().vocab_and_merges(vocab, merges).byte_fallback(true).unk_token("<unk>".into()).build().map_err(|e| anyhow!("{e}"))?;
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_normalizer(Some(Replace::new(" ", "\u{2581}").map_err(|e| anyhow!("{e}"))?));
        let split = Split::new(SplitPattern::Regex("[^\\n]+|[\\n]+".into()), SplitDelimiterBehavior::Isolated, false).map_err(|e| anyhow!("{e}"))?;
        inner.with_pre_tokenizer(Some(split));
        inner.with_decoder(Some(DSeq::new(vec![
            DecoderWrapper::Replace(tokenizers::normalizers::replace::Replace::new("\u{2581}", " ").map_err(|e| anyhow!("{e}"))?),
            DecoderWrapper::ByteFallback(ByteFallback::new()),
            DecoderWrapper::Fuse(Fuse::new()),
        ])));
        let types = g.get("tokenizer.ggml.token_type")?.as_arr().context("token_type")?;
        let special: Vec<AddedToken> = types.iter().enumerate()
            .filter(|(_, t)| matches!(t.as_u64(), Some(3 | 4)))
            .map(|(i, _)| AddedToken::from(tokens[i].clone(), true))
            .collect();
        inner.add_special_tokens(&special);
        let special = types.iter().map(|t| matches!(t.as_u64(), Some(3 | 4))).collect();
        let mut eos: Vec<u32> = g.meta.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()).map(|v| v as u32).into_iter().collect();
        for t in ["<turn|>", "<eos>"] {
            if let Some(id) = inner.token_to_id(t) && !eos.contains(&id) { eos.push(id); }
        }
        Ok(Tokenizer { inner, eos, bos: add_bos(g), special, spm: true, bytes: Default::default(), gbytes: Default::default() })
    }

    pub fn is_minicpm_o55(&self) -> bool {
        self.token_id("<image_id>").is_some() && self.token_id("<|listen|>").is_some()
    }

    pub fn token_id(&self, t: &str) -> Option<u32> { self.inner.token_to_id(t) }

    pub fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        Ok(self.inner.encode(text, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec())
    }

    /// The BOS id when the model asks for one in front of a prompt.
    pub fn bos(&self) -> Option<u32> { self.bos }

    /// `encode` with the BOS token in front when `add_special` and the model asks for one (llama.cpp `/tokenize`).
    pub fn encode_special(&self, text: &str, add_special: bool) -> anyhow::Result<Vec<u32>> {
        let mut ids = self.encode(text)?;
        if add_special && let Some(b) = self.bos { ids.insert(0, b); }
        Ok(ids)
    }

    /// Whether `id` is a control or user-defined token (`<|im_end|>`, `<think>`).
    pub fn is_special(&self, id: u32) -> bool { self.special.get(id as usize).copied().unwrap_or(false) }

    /// The bytes token `id` stands for: its text for a special token, nothing for an id outside the vocabulary.
    /// A token may hold part of a UTF-8 character.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        let all = self.bytes.get_or_init(|| (0..self.vocab_size() as u32).map(|i| self.bytes_of(i)).collect());
        all.get(id as usize).map_or(&[], |b| b.as_slice())
    }

    /// The bytes of each token for a grammar: none for a special token, which a grammar never takes.
    pub fn grammar_bytes(&self) -> std::sync::Arc<Vec<Vec<u8>>> {
        self.gbytes.get_or_init(|| std::sync::Arc::new((0..self.vocab_size() as u32)
            .map(|i| if self.is_special(i) { vec![] } else { self.token_bytes(i).to_vec() }).collect())).clone()
    }

    fn bytes_of(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.inner.id_to_token(id) else { return vec![] };
        if self.is_special(id) { return t.into_bytes(); }
        if self.spm {
            if let Some(h) = t.strip_prefix("<0x").and_then(|h| h.strip_suffix('>')) && let Ok(b) = u8::from_str_radix(h, 16) { return vec![b]; }
            return t.replace('\u{2581}', " ").into_bytes();
        }
        // A char outside the byte map (an added non-special token) stands for itself.
        let mut out = vec![];
        for c in t.chars() {
            match gpt2_byte(c) { Some(b) => out.push(b), None => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()) }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> anyhow::Result<String> {
        self.inner.decode(ids, false).map_err(|e| anyhow!("{e}"))
    }

    /// The text of the reply tokens `ids[*shown..]`, those not out yet, once it ends on a whole character; `shown` then moves behind them.
    /// Only these are decoded: the whole reply at each token would cost more the longer it gets.
    pub fn next_piece(&self, ids: &[u32], shown: &mut usize) -> anyhow::Result<Option<String>> {
        let s = self.decode(&ids[*shown..])?;
        if s.ends_with('\u{FFFD}') { return Ok(None); }
        *shown = ids.len();
        Ok((!s.is_empty()).then_some(s))
    }

    pub fn eos_ids(&self) -> Vec<u32> { self.eos.clone() }

    pub fn vocab_size(&self) -> usize { self.inner.get_vocab_size(true) }
}

#[cfg(test)]
mod tests {
    #[test]
    fn gpt2_byte_map_is_the_inverse() {
        assert_eq!(super::gpt2_byte('a'), Some(b'a'));
        assert_eq!(super::gpt2_byte('\u{120}'), Some(b' '));  // Ġ
        assert_eq!(super::gpt2_byte('\u{10a}'), Some(b'\n'));  // Ċ
        assert_eq!(super::gpt2_byte('\u{100}'), Some(0));
        assert_eq!(super::gpt2_byte('\u{143}'), Some(173));  // the last of the 68 remapped bytes
        assert_eq!(super::gpt2_byte('\u{144}'), None);
    }

    /// `next_piece` gives the pieces that decoding the whole reply at each token gave: for text whose characters take several tokens, for a
    /// reply cut inside one, and (tokens as bytes) for bytes that are no text at all. A stop string is found at the same token.
    #[test]
    fn a_reply_comes_in_the_pieces_of_the_whole_text() {
        use crate::gguf::{Gguf, Value};
        let whole = |tok: &super::Tokenizer, ids: &[u32]| {
            let (mut shown, mut all) = (0, vec![]);
            for n in 1..=ids.len() {
                let s = tok.decode(&ids[..n]).unwrap();
                let new = !s.ends_with('\u{FFFD}') && s.len() > shown && s.is_char_boundary(shown);
                all.push(new.then(|| s[shown..].to_string()));
                if new { shown = s.len(); }
            }
            all
        };
        let check = |tok: &super::Tokenizer, ids: &[u32]| {
            let mut shown = 0;
            let got: Vec<_> = (1..=ids.len()).map(|n| tok.next_piece(&ids[..n], &mut shown).unwrap()).collect();
            let want = whole(tok, ids);
            assert_eq!(got, want, "{ids:?}");
            let stop = |pieces: &[Option<String>]| {
                let mut h = crate::chat::Hold::new(false, vec!["ß 中".into()]);
                let at = pieces.iter().position(|p| { if let Some(p) = p { h.push(p); } h.stopped });
                (at, h.text)
            };
            assert_eq!(stop(&got), stop(&want));
            got.iter().flatten().count()
        };
        let text = "Grüße: 2 + 2 = 4,\n\tß 中文字 und 😀👩\u{200D}🚀 e\u{301} \u{FFFD}! Ende";
        let mut g = Gguf::open(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tekken-tokenizer.gguf")).unwrap();
        let bytes = super::Tokenizer::from_gguf(&g).unwrap();
        // Gemma's kind: spaces as U+2581, a character that is not in the vocabulary as tokens <0xXX>.
        let mut vocab: Vec<String> = ["<unk>", "<eos>"].map(String::from).to_vec();
        vocab.extend((0..256).map(|b| format!("<0x{b:02X}>")));
        vocab.extend(('!'..='~').map(String::from));
        vocab.extend(["\u{2581}", "ü", "ß", "e\u{301}", "\n"].map(String::from));
        let n = vocab.len();
        g.meta = [("model", Value::Str("gemma4".into())), ("tokens", Value::Arr(vocab.into_iter().map(Value::Str).collect())), ("merges", Value::Arr(vec![])),
            ("token_type", Value::Arr((0..n).map(|i| Value::U32(if i < 2 { 3 } else { 1 })).collect())), ("eos_token_id", Value::U32(1))]
            .into_iter().map(|(k, v)| (format!("tokenizer.ggml.{k}"), v)).collect();
        let fallback = super::Tokenizer::from_gguf(&g).unwrap();
        for tok in [&bytes, &fallback] {
            let ids = tok.encode(text).unwrap();
            assert_eq!(tok.decode(&ids).unwrap(), text);
            assert!(ids.len() > check(tok, &ids), "a character of several tokens waits for its last");
            for n in 0..ids.len() { check(tok, &ids[..n]); }
        }
        // The one difference: a byte already out, then a byte that makes no text of the run. The whole reply then decodes that first byte anew
        // and the old method sent nothing more.
        let ids = ["<0x41>", "<0xE4>", "x"].map(|t| fallback.token_id(t).unwrap());
        assert_eq!(whole(&fallback, &ids), [Some("A".into()), None, None]);
        let mut shown = 0;
        assert_eq!([1, 2, 3].map(|n| fallback.next_piece(&ids[..n], &mut shown).unwrap()), [Some("A".into()), None, Some("\u{FFFD}x".into())]);
        let mut r = 1u64;
        for _ in 0..200 {
            let ids: Vec<u32> = (0..60).map(|_| { r ^= r << 13; r ^= r >> 7; r ^= r << 17; (r % bytes.vocab_size() as u64) as u32 }).collect();
            check(&bytes, &ids);
        }
    }

    #[test]
    fn merges_outside_the_vocab_are_dropped() {
        use tokenizers::Model;
        use tokenizers::models::bpe::BPE;
        let vocab: std::collections::HashMap<String, u32> =
            ["a", "b", "c", "ab", "abc"].iter().enumerate().map(|(i, t)| (t.to_string(), i as u32)).collect();
        let m = |a: &str, b: &str| (a.to_string(), b.to_string());
        let good = vec![m("a", "b"), m("ab", "c")];
        let mut all = good.clone();
        all.insert(1, m("b", "c"));  // "bc" is not in the vocab
        all.push(m("x", "a"));  // "x" is not in the vocab
        assert!(BPE::builder().vocab_and_merges(vocab.clone(), all.clone()).build().is_err());
        let kept = super::known_merges(&vocab, all);
        assert_eq!(kept, good);
        let ids = |merges| BPE::builder().vocab_and_merges(vocab.clone(), merges).build().unwrap()
            .tokenize("abcab").unwrap().into_iter().map(|t| t.id).collect::<Vec<_>>();
        assert_eq!(ids(kept), ids(good));
    }

    /// llama.cpp maps `tokenizer.ggml.pre = llama4` (Muse Glimmer 1.5) to the GPT-4o split, the same one as `inkling2`.
    #[test]
    fn llama4_uses_the_gpt4o_split() {
        assert_eq!(super::pre_regexes("llama4"), Some(&[super::GPT4O_RE][..]));
        assert_eq!(super::pre_regexes("llama4"), super::pre_regexes("inkling2"));
        assert!(super::pre_regexes("llama5").is_none());
    }

    /// Ids from llama.cpp `llama-tokenize --ids` (BOS first) for the NemoChonk-Nano GGUF, `tokenizer.ggml.pre = tekken-num3`.
    /// `STRATA_TEST_TEKKEN_GGUF` names another GGUF with the same vocabulary. Skipped when the GGUF is not on this machine.
    #[test]
    fn tekken_num3_matches_llama_cpp() {
        let path = std::env::var_os("STRATA_TEST_TEKKEN_GGUF").map(std::path::PathBuf::from).unwrap_or_else(|| std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default())
            .join("models/NemoChonk-Nano-IQ2_M/NemoChonk-Nano-IQ2_M.gguf"));
        if !path.exists() {
            // Past the test harness's capture, so a plain `cargo test` shows it.
            let _ = std::io::Write::write_fmt(&mut std::io::stderr(), format_args!("SKIPPED tekken_num3_matches_llama_cpp: needs the full tekken vocabulary, {} not found (set STRATA_TEST_TEKKEN_GGUF to a NemoChonk Nano GGUF)\n", path.display()));
            return;
        }
        let tok = super::Tokenizer::from_gguf(&crate::gguf::Gguf::open(&path).unwrap()).unwrap();
        let cases: &[(&str, &[u32])] = &[
        ("Hello, world!", &[1, 21424, 1044, 7451, 1033]),
        ("The capital of France is Paris, and the capital of Germany is", &[1, 2599, 9056, 1398, 10188, 1460, 13125, 1044, 1413, 1327, 9056, 1398, 26048, 1460]),
        ("\u{dc}n\u{ef}c\u{f6}d\u{e9} 123456 tokens", &[1, 154964, 143135, 1792, 53480, 1032, 9768, 17635, 38761]),
        ("[INST] What is the capital of France, and what is it known for? Answer briefly.[/INST]", &[1, 3, 8217, 1460, 1327, 9056, 1398, 10188, 1044, 1413, 4387, 1460, 1732, 10540, 1476, 1063, 7639, 77022, 1046, 4]),
        ("", &[1]),
        ("a", &[1, 1097]),
        (" ", &[1, 1032]),
        ("  ", &[1, 1256]),
        ("\n", &[1, 1010]),
        ("\n\n", &[1, 1266]),
        ("\t", &[1, 1009]),
        ("  leading spaces", &[1, 1032, 15784, 32052]),
        ("trailing spaces   ", &[1, 12611, 13896, 32052, 1284]),
        ("line one\nline two\r\nline three\n\n\nend\n", &[1, 2585, 2906, 1010, 2585, 4195, 1013, 1010, 2585, 6755, 2733, 1459, 1010]),
        ("\ttabbed\t\tcode\n", &[1, 1009, 18742, 6135, 1009, 1009, 4643, 1010]),
        ("fn main() {\n    println!(\"Hello, {}\", 42);\n}\n", &[1, 22748, 4271, 1622, 1503, 1284, 45772, 50484, 21424, 1044, 75301, 1032, 4100, 1462, 1869]),
        ("def f(x):\n    return x**2 + 3.14159\n", &[1, 2884, 1302, 3978, 3620, 1284, 1919, 1875, 1468, 1050, 1677, 1032, 1051, 1046, 1963, 19286, 1010]),
        ("#include <stdio.h>\nint main(){return 0;}", &[1, 4728, 1453, 23938, 3776, 1505, 1615, 4271, 55425, 2928, 1032, 1048, 109079]),
        ("SELECT * FROM t WHERE id=1234567;", &[1, 15791, 1549, 14720, 1265, 17976, 2407, 1061, 1049, 16557, 28299, 1059]),
        ("\u{3053}\u{3093}\u{306b}\u{3061}\u{306f}\u{4e16}\u{754c}\u{3001}\u{5143}\u{6c17}\u{3067}\u{3059}\u{304b}\u{ff1f}", &[1, 158785, 41869, 261647, 49443, 239207, 2410]),
        ("\u{41f}\u{440}\u{438}\u{432}\u{435}\u{442}, \u{43c}\u{438}\u{440}! \u{41a}\u{430}\u{43a} \u{434}\u{435}\u{43b}\u{430}?", &[1, 18705, 3118, 1891, 1044, 41964, 1033, 32465, 87173, 1063]),
        ("\u{4f60}\u{597d}\u{ff0c}\u{4e16}\u{754c}\u{3002}\u{4eca}\u{5929}\u{5929}\u{6c14}\u{5f88}\u{597d}\u{3002}", &[1, 93159, 1756, 41869, 1362, 45530, 233466, 77635, 1362]),
        ("\u{645}\u{631}\u{62d}\u{628}\u{627} \u{628}\u{627}\u{644}\u{639}\u{627}\u{644}\u{645}", &[1, 5761, 1799, 19734, 83585, 9059]),
        ("\u{5e9}\u{5dc}\u{5d5}\u{5dd} \u{5e2}\u{5d5}\u{5dc}\u{5dd}", &[1, 89016, 144134]),
        ("\u{c548}\u{b155}\u{d558}\u{c138}\u{c694} \u{c138}\u{acc4}", &[1, 238129, 66976]),
        ("Gr\u{fc}\u{df}e aus M\u{fc}nchen, se\u{f1}or, caf\u{e9}, na\u{ef}ve, \u{153}uvre", &[1, 6356, 1554, 10700, 3870, 43904, 1044, 64288, 1044, 37862, 1044, 191875, 1651, 1044, 30036]),
        ("\u{1f600} emoji \u{1f680}\u{1f525} test \u{1f468}\u{200d}\u{1f469}\u{200d}\u{1f467}\u{200d}\u{1f466}", &[1, 86012, 1128, 119172, 14809, 1154, 1128, 105736, 1165, 3273, 71301, 1168, 2898, 84930, 1169, 2898, 84930, 1167, 2898, 84930, 1166]),
        ("CamelCaseWord HTTPServer getXMLHttpRequest ALLCAPS lowercase", &[1, 34248, 1314, 11723, 23209, 25318, 11559, 2210, 31743, 9070, 5089, 8644, 20674, 145048, 113811]),
        ("don't I'm we've they'll it's YOU'RE", &[1, 24576, 3218, 1408, 6466, 1793, 11117, 3374, 9420, 1732, 2083, 71725, 1039, 3075]),
        ("1 12 123 1234 12345 123456 1234567 12345678", &[1, 1049, 1032, 1690, 1032, 9768, 1032, 1049, 16557, 1032, 1690, 20500, 1032, 9768, 17635, 1032, 1049, 16557, 28299, 1032, 1690, 20500, 26331]),
        ("x1y22z333w4444", &[1, 1120, 1049, 1121, 2251, 1122, 4129, 1119, 1052, 18010]),
        ("3.14159265358979, 1,234,567.89", &[1, 1051, 1046, 1963, 19286, 23535, 33377, 14628, 1044, 1032, 1049, 1044, 16557, 1044, 28299, 1046, 5784]),
        ("0000000 00 0", &[1, 1048, 1860, 1860, 1032, 1372, 1032, 1048]),
        ("[INST]Hi[/INST]", &[1, 3, 25415, 4]),
        ("[SYSTEM_PROMPT]You are helpful.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]", &[1, 17, 8683, 1907, 30469, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 25415, 4]),
        ("text before [THINK]reasoning here[/THINK] answer after", &[1, 1910, 5906, 1032, 34, 69242, 1322, 5816, 35, 5873, 4750]),
        ("[INST] [INST][/INST] [/INST]x", &[1, 3, 1032, 3, 4, 1032, 4, 1120]),
        ("<s>hello</s> <unk> <pad>", &[1, 1, 35909, 2, 1032, 0, 1032, 11]),
        ("[TOOL_CALLS][{\"name\": \"f\"}]", &[1, 9, 1091, 3745, 2061, 1557, 1418, 1102, 171811]),
        ("URL: https://example.com/path?a=1&b=2#frag", &[1, 9470, 1058, 6836, 2487, 14296, 2368, 150070, 139595, 1061, 1049, 172931, 1061, 1050, 200054, 3587]),
        ("a--b__c==d /* comment */ // x", &[1, 1097, 1423, 1098, 2075, 1099, 1998, 1100, 6928, 9295, 8405, 1923, 1875]),
        ("  \n  \n x", &[1, 154087, 1875]),
        ("word   \n\nnext", &[1, 3362, 152062, 6661]),
        ("\u{65e5}\u{672c}\u{8a9e} mixed with English 123 and \u{663}\u{664}\u{665} digits \u{bd} \u{b2}\u{b3}", &[1, 238579, 30734, 1724, 12938, 1032, 9768, 1413, 1032, 11081, 141839, 40222, 1032, 3445, 1032, 115474]),
        ("x\u{b2}y\u{b3} \u{4e00}\u{4e8c}\u{4e09} \u{2460}\u{2461}\u{2462}", &[1, 1120, 2983, 1121, 3385, 9350, 4215, 5520, 1032, 50058, 56623, 76056]),
        ("\u{a0}nbsp\u{2003}emspace\u{200b}zwsp", &[1, 11551, 13313, 1313, 1131, 1375, 18453, 2186, 12574, 2354]),
        ("e\u{301} combining a\u{308}", &[1, 1101, 6872, 68765, 1263, 138784]),
        ("\u{0}\u{1}\u{1f} ctrl", &[1, 1000, 1001, 1031, 80002]),
        ("....!!!???;;;:::", &[1, 3485, 24415, 65059, 214556, 91700]),
        ("'quoted' \"double\" `tick`", &[1, 1039, 27884, 1321, 1039, 1418, 11505, 1034, 2250, 127278, 1096]),
        ("The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. ", &[1, 2599, 15327, 47938, 142486, 148678, 2584, 1327, 58479, 17234, 1046, 1879, 15327, 47938, 142486, 148678, 2584, 1327, 58479, 17234, 1046, 1879, 15327, 47938, 142486, 148678, 2584, 1327, 58479, 17234, 1046, 1879, 15327, 47938, 142486, 148678, 2584, 1327, 58479, 17234, 1046, 1879, 15327, 47938, 142486, 148678, 2584, 1327, 58479, 17234, 1046, 1032]),
        ];
        for (text, want) in cases {
            assert_eq!(&tok.encode_special(text, true).unwrap(), want, "text {text:?}");
            // The ids without BOS decode back to the text (no special tokens in the plain cases).
            if !text.contains(['[', '<']) && !text.contains('\u{0}') {
                assert_eq!(&tok.decode(&want[1..]).unwrap(), text, "round trip {text:?}");
            }
        }
        let dir = std::path::Path::new("/tmp/claude/nemochonk");
        if let (Ok(prompt), Ok(ids)) = (std::fs::read_to_string(dir.join("long-prompt.txt")), std::fs::read_to_string(dir.join("out-long/tokens.txt"))) {
            let want: Vec<u32> = ids.lines().filter_map(|l| l.trim().parse().ok()).collect();
            assert_eq!(tok.encode_special(&prompt, true).unwrap(), want, "long prompt");
        }
        assert_eq!(tok.eos_ids().first(), Some(&2));
    }
}
