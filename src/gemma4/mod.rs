//! Gemma 4: sliding-window + full attention, dense FFN beside routed experts (or dense-only when the model has
//! no router), final logit softcapping. CPU reference forward mirroring llama.cpp `gemma4.cpp`; matvecs go to the
//! GPU when STRATA_DS_GPU is set (see `gpu_defaults`).
use crate::gguf::Gguf;
use anyhow::{Context, ensure};

pub mod forward;

pub struct Gemma4Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_vocab: usize,
    /// per layer (the E models double it in their later layers)
    pub n_ff: Vec<usize>,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    pub eps: f32,
    pub softcap: f32,
    pub window: usize,
    pub n_ctx_train: usize,
    /// per layer: sliding-window layer?
    pub swa: Vec<bool>,
    pub n_kv: Vec<usize>,
    pub hd_swa: usize,
    pub hd_full: usize,
    pub base_swa: f32,
    pub base_full: f32,
    /// layers from this one on reuse the K/V of an earlier layer (`kv_src`); `n_layer` when none do
    pub kv_from: usize,
    /// width of each layer's slice of the per-layer embeddings (E2B/E4B), 0 when the model has none
    pub n_embd_pl: usize,
}

impl Gemma4Config {
    pub fn from_gguf(g: &Gguf) -> anyhow::Result<Gemma4Config> {
        let arch = g.get("general.architecture")?.as_str().unwrap_or("");
        ensure!(arch == "gemma4", "architecture '{arch}' is not gemma4");
        let k = |s: &str| format!("gemma4.{s}");
        let u = |s: &str| -> anyhow::Result<usize> { Ok(g.get(&k(s))?.as_u64().with_context(|| k(s))? as usize) };
        let f = |s: &str| -> anyhow::Result<f32> { g.get(&k(s))?.as_f32().with_context(|| k(s)) };
        let n_layer = u("block_count")?;
        // a per-layer array, or one value for every layer (the E models store head_count_kv and the 26B
        // feed_forward_length that way)
        let arr = |s: &str| -> anyhow::Result<Vec<usize>> {
            let v = g.get(&k(s))?;
            match v.as_arr() {
                Some(a) => a.iter().map(|v| v.as_u64().map(|x| x as usize).with_context(|| k(s))).collect(),
                None => Ok(vec![v.as_u64().with_context(|| k(s))? as usize; n_layer]),
            }
        };
        let swa: Vec<bool> = arr("attention.sliding_window_pattern")?.into_iter().map(|b| b != 0).collect();
        let n_kv = arr("attention.head_count_kv")?;
        let n_ff = arr("feed_forward_length")?;
        ensure!(swa.len() == n_layer && n_kv.len() == n_layer && n_ff.len() == n_layer, "per-layer arrays do not match block_count");
        let shared = u("attention.shared_kv_layers").unwrap_or(0);
        ensure!(shared == 0 || shared + 2 <= n_layer, "{shared} shared-KV layers of {n_layer}");
        let kv_from = n_layer - shared;
        let emb = g.tensors.get("token_embd.weight").context("missing token_embd.weight")?;
        Ok(Gemma4Config {
            n_layer,
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            n_vocab: emb.dims[1] as usize,
            n_ff,
            n_expert: u("expert_count").unwrap_or(0),
            n_used: u("expert_used_count").unwrap_or(0),
            n_ff_exp: u("expert_feed_forward_length").unwrap_or(0),
            eps: f("attention.layer_norm_rms_epsilon")?,
            softcap: f("final_logit_softcapping").unwrap_or(0.0),
            window: u("attention.sliding_window")?,
            n_ctx_train: u("context_length")?,
            swa,
            n_kv,
            hd_swa: u("attention.key_length_swa")?,
            hd_full: u("attention.key_length")?,
            base_swa: f("rope.freq_base_swa")?,
            base_full: f("rope.freq_base")?,
            kv_from,
            n_embd_pl: u("embedding_length_per_layer_input").unwrap_or(0),
        })
    }
    pub fn hd(&self, il: usize) -> usize { if self.swa[il] { self.hd_swa } else { self.hd_full } }
    /// The layer whose K/V cache layer `il` attends to: its own, or for a shared-KV layer the last layer of the
    /// same kind (sliding or full) before them, as llama.cpp maps them.
    pub fn kv_src(&self, il: usize) -> usize {
        if il < self.kv_from { il } else { self.kv_from - if self.swa[il] { 2 } else { 1 } }
    }
}

/// Gemma 4 chat template for plain text messages: `<bos>` is added by the caller. Roles: system, user,
/// assistant (rendered as `model`). Matches the model's `tokenizer.chat_template` for no tools.
pub fn chat_prompt(msgs: &[(&str, &str)], think: bool) -> String {
    let mut s = String::new();
    let first_system = msgs.first().is_some_and(|(r, _)| *r == "system" || *r == "developer");
    if think || first_system {
        s.push_str("<|turn>system\n");
        if think { s.push_str("<|think|>\n"); }
        if first_system { s.push_str(msgs[0].1.trim()); }
        s.push_str("<turn|>\n");
    }
    for (role, text) in if first_system { &msgs[1..] } else { msgs } {
        let r = if *role == "assistant" { "model" } else { role };
        let text = if r == "model" { strip_thinking(text) } else { text.trim().to_string() };
        s.push_str(&format!("<|turn>{r}\n{text}<turn|>\n"));
    }
    s.push_str("<|turn>model\n");
    if !think { s.push_str("<|channel>thought\n<channel|>"); }
    s
}

/// Remove thinking blocks from an assistant message before it is fed back, like the template's `strip_thinking`.
fn strip_thinking(text: &str) -> String {
    let mut out = String::new();
    for part in text.split("<channel|>") {
        if let Some((before, _)) = part.split_once("<|channel>") { out.push_str(before); } else { out.push_str(part); }
    }
    out.trim().to_string()
}

/// GPU on, the weights in 90% of the free VRAM (a fixed 11 GB overcommitted a 12 GB card that other programs
/// use, and left a larger card half empty).
pub fn gpu_defaults() {
    if std::env::var_os("STRATA_G4_CPU").is_some() || std::env::var_os("STRATA_G4_RESIDENT").is_some() { return; }
    for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_GPU_FRACTION", "0.9"), ("STRATA_DS_NOEVICT", "1")] {
        if std::env::var_os(k).is_none() { unsafe { std::env::set_var(k, v) } }
    }
}

/// The MTP drafter file and the drafts to take from it a step (`--mtp-model`, `--mtp`).
pub type Mtp<'a> = Option<(&'a Gguf, usize)>;

/// `rustingstrata generate` for gemma4: raw prompt (BOS prepended, no template), sampled with `sampler`, drafting
/// with the MTP file when one is loaded.
/// STRATA_G4_FORCE=<file of comma-separated ids> teacher-forces those tokens, STRATA_G4_TOP5 prints top-5 log-probs per step.
pub fn generate(g: &Gguf, prompt: &str, n: usize, sampler: crate::ops::Sampler, mtp: Mtp) -> anyhow::Result<()> {
    gpu_defaults();
    let tok = crate::tokenizer::Tokenizer::from_gguf(g)?;
    let seq = prompt_seq(&tok, prompt, None)?;
    let mut m = forward::Gemma4Model::with_mtp(g, mtp)?;
    let logits = feed(&mut m, &seq)?;
    decode(&tok, &mut m, logits, n, &mut sampler.clone())
}

/// Image prompt: each `<image>` becomes `<|image>` (BOI) + one soft token per projector output row +
/// `<image|>` (EOI). The soft tokens are fed as the projector's embeddings, unscaled like llama.cpp's
/// embedding batches. Positions are the token index (Gemma 4 uses normal RoPE, not M-RoPE).
pub fn generate_image(
    g: &Gguf,
    prompt: &str,
    grids: &[(usize, usize)],
    embeddings: &[Vec<Vec<f32>>],
    n: usize,
    sampler: crate::ops::Sampler,
    mtp: Mtp,
) -> anyhow::Result<()> {
    gpu_defaults();
    let tok = crate::tokenizer::Tokenizer::from_gguf(g)?;
    let seq = prompt_seq(&tok, prompt, Some((grids, embeddings)))?;
    if std::env::var_os("STRATA_G4_TRACE").is_some() { crate::say!("prompt ids {} tokens", seq.len()); }
    let mut m = forward::Gemma4Model::with_mtp(g, mtp)?;
    let logits = feed(&mut m, &seq)?;
    decode(&tok, &mut m, logits, n, &mut sampler.clone())
}

/// What one `<image>` mark of a prompt stands for: an image, or a video as llama.cpp lays out one for Gemma 4, the
/// text `lead` and then each frame as an image with `marks[i]` after frame `i`.
pub struct Attachment { pub lead: String, pub marks: Vec<String> }

impl Attachment {
    fn image() -> Attachment { Attachment { lead: String::new(), marks: vec![String::new()] } }
    pub fn video(marks: Vec<String>) -> Attachment { Attachment { lead: "Video:".into(), marks } }
}

/// Build the BOS + prompt token sequence, expanding each `<image>` into BOI + one soft token per projector
/// row + EOI. When the prompt has no marker, all images are placed first.
fn prompt_seq<'a>(
    tok: &crate::tokenizer::Tokenizer,
    prompt: &str,
    images: Option<(&[(usize, usize)], &'a [Vec<Vec<f32>>])>,
) -> anyhow::Result<Vec<(u32, Option<&'a [f32]>)>> {
    let atts: Vec<Attachment> = (0..images.map_or(0, |i| i.0.len())).map(|_| Attachment::image()).collect();
    prompt_seq_with(tok, prompt, &atts, images)
}

/// `prompt_seq` for `atts`, one per mark; `images` holds the grids and embeddings of all their frames in order.
pub fn prompt_seq_with<'a>(
    tok: &crate::tokenizer::Tokenizer,
    prompt: &str,
    atts: &[Attachment],
    images: Option<(&[(usize, usize)], &'a [Vec<Vec<f32>>])>,
) -> anyhow::Result<Vec<(u32, Option<&'a [f32]>)>> {
    let (grids, embeddings) = images.unwrap_or((&[], &[]));
    anyhow::ensure!(embeddings.len() == grids.len(), "image count mismatch");
    anyhow::ensure!(atts.iter().map(|a| a.marks.len()).sum::<usize>() == grids.len(), "attachments and images do not match");
    let begin = tok.token_id("<|image>").context("tokenizer has no <|image>")?;
    let soft = tok.token_id("<|image|>").context("tokenizer has no <|image|>")?;
    let end = tok.token_id("<image|>").context("tokenizer has no <image|>")?;
    // The text around each attachment is tokenized apart from it, as mtmd does with its chunks.
    let put = |ids: &mut Vec<u32>, a: &Attachment| -> anyhow::Result<()> {
        if !a.lead.is_empty() { ids.extend(tok.encode(&a.lead)?); }
        for m in &a.marks {
            ids.extend([begin, soft, end]);
            if !m.is_empty() { ids.extend(tok.encode(m)?); }
        }
        Ok(())
    };

    let parts: Vec<&str> = prompt.split(crate::chat::image_mark(prompt)).collect();
    let n_mark = if atts.is_empty() { 0 } else { parts.len() - 1 };
    anyhow::ensure!(n_mark == 0 || n_mark == atts.len(),
        "prompt has {n_mark} <image> placeholder(s) for {} image(s)", atts.len());
    let mut ids = vec![2u32];
    if n_mark == 0 {
        for a in atts { put(&mut ids, a)?; }
        ids.extend(tok.encode(prompt)?);
    } else {
        for (i, part) in parts.iter().enumerate() {
            if i > 0 { put(&mut ids, &atts[i - 1])?; }
            ids.extend(tok.encode(part)?);
        }
    }

    let mut seq = Vec::with_capacity(ids.len());
    let (mut img, mut row) = (0usize, 0usize);
    for &id in &ids {
        if id == soft && img < grids.len() {
            let (nx, ny) = grids[img];
            let ntok = nx * ny;
            anyhow::ensure!(embeddings[img].len() == ntok, "image {img}: {} rows for {ntok} tokens", embeddings[img].len());
            for _ in 0..ntok {
                seq.push((soft, Some(&embeddings[img][row][..])));
                row += 1;
            }
            img += 1;
            row = 0;
        } else {
            seq.push((id, None));
        }
    }
    anyhow::ensure!(img == grids.len(), "used {img} of {} image(s)", grids.len());
    Ok(seq)
}

/// Feed `seq`, returning the logits for its last token. Embedding rows are passed unscaled.
fn feed(m: &mut forward::Gemma4Model, seq: &[(u32, Option<&[f32]>)]) -> anyhow::Result<Vec<f32>> {
    if let Some((_, Some(e))) = seq.iter().find(|(_, e)| e.is_some()) {
        anyhow::ensure!(e.len() == m.cfg.n_embd,
            "projector produces {} features but the text model expects {}", e.len(), m.cfg.n_embd);
    }
    let t = std::time::Instant::now();
    let logits = m.prefill_seq(seq);
    if std::env::var_os("STRATA_G4_PROF").is_some() {
        crate::say!("PROF prefill {} tokens in {:.2} s ({:.1} tok/s)", seq.len(), t.elapsed().as_secs_f64(), seq.len() as f64 / t.elapsed().as_secs_f64());
    }
    Ok(logits)
}

const VISUAL_CACHE_BYTES: usize = 64 * 1024 * 1024;
type VisualRows = Vec<(usize, Vec<f32>)>;

fn visual_rows<'a>(seq: &'a [(u32, Option<&'a [f32]>)]) -> impl Iterator<Item = (usize, &'a [f32])> {
    seq.iter().enumerate().filter_map(|(i, (_, row))| row.map(|r| (i, r)))
}

fn visual_snapshot(seq: &[(u32, Option<&[f32]>)]) -> Option<VisualRows> {
    let bytes = visual_rows(seq).fold(0usize, |acc, (_, row)| acc.saturating_add(std::mem::size_of_val(row)));
    if bytes > VISUAL_CACHE_BYTES { return None; }
    Some(visual_rows(seq).map(|(i, row)| (i, row.to_vec())).collect())
}

/// Tokens whose KV can be reused: the longest common prefix of the cached sequence and `ids`, when
/// the cvec state matches. `starts_with` on the whole cached sequence never held across turns: the
/// cache ends with the generation header and the raw reply, while the next prompt re-renders the
/// reply as a closed turn under a fresh header. Images stay strict: any visual row within the
/// reused span that differs, appears or disappears reuses nothing.
fn reusable_prefix(cached: &[u32], visual: Option<&VisualRows>, ids: &[u32], seq: &[(u32, Option<&[f32]>)], cvec_ok: bool) -> usize {
    if !cvec_ok { return 0; }
    let keep = cached.iter().zip(ids).position(|(a, b)| a != b).unwrap_or(cached.len().min(ids.len()));
    // Too few tokens to be meaningful: any two chats share the first few template tokens, and reusing
    // only those would make a repeated request depend on the one before it.
    if keep < 16 { return 0; }
    match visual {
        // No snapshot means either images over the byte budget (can't verify) or no images at all.
        // Distinguish by checking whether the new sequence has visual tokens inside the prefix.
        Some(old) => {
            // Different images can have identical soft token IDs.
            let mut rows = visual_rows(&seq[..keep]);
            for (pos, saved) in old.iter().take_while(|(pos, _)| *pos < keep) {
                let Some((i, row)) = rows.next() else { return 0 };
                if *pos != i || !saved.iter().map(|v| v.to_bits()).eq(row.iter().map(|v| v.to_bits())) { return 0; }
            }
            if rows.next().is_some() { return 0; }
            keep
        }
        None => {
            // If the new sequence has visual rows in the reused span, we can't verify them (snapshot was
            // dropped over budget or absent), so reuse nothing to avoid leaking cached K/V across different images.
            if seq[..keep].iter().any(|(_, emb)| emb.is_some()) { return 0; }
            keep
        }
    }
}

/// `rustingstrata chat` for gemma4: samples with `sampler` (greedy when it is the greedy default), KV kept across
/// turns while the history extends it.
/// `images` are encoded once by the caller and placed at the first `<image>` marker (or before the first user
/// turn when the marker is absent).
pub fn chat(
    g: &Gguf,
    system: Option<String>,
    n: usize,
    think: bool,
    images: Option<(&[(usize, usize)], &[Vec<Vec<f32>>])>,
    sampler: crate::ops::Sampler,
    mtp: Mtp,
) -> anyhow::Result<()> {
    use std::io::{BufRead, Write};
    gpu_defaults();
    let tok = crate::tokenizer::Tokenizer::from_gguf(g)?;
    let mut m = forward::Gemma4Model::with_mtp(g, mtp)?;
    let stop = stop_ids(&tok);
    let ctx = crate::ctx_limit(m.cfg.n_ctx_train);
    let mut msgs: Vec<(String, String)> = system.into_iter().map(|s| ("system".to_string(), s)).collect();
    let mut first_user = true;
    loop {
        print!("{}", crate::term::prompt());
        std::io::stdout().flush()?;
        let mut line = String::new();
        if std::io::stdin().lock().read_line(&mut line)? == 0 { break; }
        if line.trim().is_empty() { continue; }
        let mut text = line.trim_end().to_string();
        if first_user {
            first_user = false;
            if let Some((grids, _)) = images && !text.contains("<image>") {
                text = format!("{}{}", "<image>".repeat(grids.len()), text);
            }
        }
        msgs.push(("user".into(), text));
        let view: Vec<(&str, &str)> = msgs.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        let seq = prompt_seq(&tok, &chat_prompt(&view, think), images)?;
        let ids: Vec<u32> = seq.iter().map(|(id, _)| *id).collect();
        if ids.len() >= ctx {
            crate::say!("context full ({} tokens)", ids.len());
            break;
        }
        // Reuse the longest common prefix; the last token is always re-fed so an identical prompt
        // still produces logits. The resident cache drops the rows a sliding window has moved past,
        // so a prefix it can no longer serve falls back to the full prompt.
        let mut keep = reusable_prefix(&m.toks, None, &ids, &seq, true).min(seq.len().saturating_sub(1));
        if keep < m.kv_floor() { keep = 0; }
        m.truncate_to(keep);
        let logits = feed(&mut m, &seq[keep..])?;
        let room = n.min(ctx - ids.len());
        // A fresh sampler per reply: the penalties and DRY look back over one reply's tokens.
        let mut smp = sampler.clone();
        let (out, _) = decode_turn(&tok, &mut m, &stop, &mut smp, logits, room, &mut |t| {
            print!("{t}");
            let _ = std::io::stdout().flush();
            true
        });
        println!();
        msgs.push(("assistant".into(), tok.decode(&out)?));
    }
    Ok(())
}

/// The chat of `rustingstrata serve` for gemma4 (see `serve::Own`): one request at a time, JSON or SSE.
/// `sampler` is the server's default, each request's own fields override it; prompt + reply limited
/// to the trained context; KV reused when the prompt extends it. Images in messages are encoded with
/// `mmproj` when given. With `mtp` a reply drafts, except under a grammar.
pub fn serve<'a>(g: &'a Gguf, tok: &'a crate::tokenizer::Tokenizer, name: &'a str, mmproj: Option<&std::path::Path>, mtp: Mtp, sampler: crate::ops::Sampler, seed: Option<u64>) -> anyhow::Result<crate::serve::Own<'a>> {
    use serde_json::json;
    use std::io::Write;
    gpu_defaults();
    let mut m = forward::Gemma4Model::with_mtp(g, mtp)?;
    crate::serve::warm_up(tok, |ids| { m.prefill(ids); m.reset(); })?;
    let projector = mmproj.map(crate::vision::VisionProjector::open).transpose()?;
    let stop = stop_ids(tok);
    let ctx = crate::ctx_limit(m.cfg.n_ctx_train);
    // A video is every frame at `STRATA_VIDEO_FPS` (llama.cpp's `--video-fps`, 4 by default), at most
    // `STRATA_VIDEO_MAX_TOKENS` of the context (half of it by default): a longer video gets a lower rate.
    let video_fps = std::env::var("STRATA_VIDEO_FPS").ok().and_then(|v| v.parse().ok()).unwrap_or(crate::vision::video::DEFAULT_FPS);
    let video_tokens = std::env::var("STRATA_VIDEO_MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(ctx / 2);
    let mut visual = Some(vec![]);
    let mut owner = 0;
    Ok(Box::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
        let mut lim = crate::grammar::Constraint::new(q, tok)?;
        if let Some(l) = &mut lim { l.eos.extend(&stop); }
        // The request's sampling fields override the server's defaults, as elsewhere; the seed restarts the RNG.
        let mut smp = sampler.clone();
        if let Some(t) = q.temperature { smp.temp = t; }
        if let Some(k) = q.top_k { smp.top_k = k; }
        if let Some(p) = q.top_p { smp.top_p = p; }
        if let Some(p) = q.min_p { smp.min_p = p; }
        if let Some(p) = q.presence_penalty { smp.presence = p; }
        if let Some(f) = q.frequency_penalty { smp.frequency = f; }
        if let Some(rp) = q.repeat_penalty { smp.repeat = rp; }
        if let Some(ln) = q.penalty_last_n { smp.last_n = ln; }
        if let Some(dm) = q.dry_multiplier { smp.dry_mult = dm; }
        if let Some(db) = q.dry_base { smp.dry_base = db; }
        if let Some(da) = q.dry_allowed_length { smp.dry_allowed = da; }
        smp.rng = crate::ops::seed(q.seed.or(seed));
        smp.limit = lim;
        anyhow::ensure!(q.tools.is_empty() && !q.messages.iter().any(|m| m.role == "tool"), "tools are not supported for gemma4");
        let mut grids = vec![];
        let mut embs = vec![];
        let mut atts = vec![];
        for msg in &q.messages {
            for src in &msg.images {
                let p = projector.as_ref().context("this server has no --mmproj")?;
                if let Some(url) = crate::chat::video_source(src) {
                    let bytes = crate::vision::load_remote_bytes(url, crate::vision::video::max_video_bytes()).context("video")?;
                    let t = std::time::Instant::now();
                    let set = crate::vision::video::encode_frames(p, &crate::vision::VideoSource::Bytes(bytes.into()), video_fps, video_tokens)?;
                    crate::say!("video: {} frames at {:.2} fps encoded in {:.1} s", set.frames.len(), set.fps, t.elapsed().as_secs_f64());
                    atts.push(Attachment::video(set.marks));
                    for (grid, feats) in set.frames { grids.push(grid); embs.push(feats); }
                    continue;
                }
                let img = crate::vision::load_image(src)?;
                let (feats, nx, ny) = crate::vision::encode_image(p, &img)?;
                grids.push((nx, ny));
                embs.push(feats);
                atts.push(Attachment::image());
            }
        }
        let view: Vec<(&str, &str)> = q.messages.iter().map(|m| (m.role.as_str(), m.content.as_str())).collect();
        let images = if grids.is_empty() { None } else { Some((&grids[..], &embs[..])) };
        let seq = prompt_seq_with(&tok, &chat_prompt(&view, q.think.unwrap_or(false)), &atts, images)?;
        let ids: Vec<u32> = seq.iter().map(|(id, _)| *id).collect();
        anyhow::ensure!(ids.len() < ctx, "{}", crate::serve::too_long(ids.len(), ctx - 1));
        let t = std::time::Instant::now();
        #[cfg(feature = "cvec")]
        let cvec_ok = if m.has_cvec() {
            let want = q.cvec.unwrap_or_else(crate::cvec::active_enabled);
            let ok = m.cvec_kv_on() == want;
            if !ok { m.set_cvec_enabled(want); }
            ok
        } else {
            true
        };
        #[cfg(not(feature = "cvec"))]
        let cvec_ok = true;
        // Another key's conversation is not reused, and `cached_tokens` must not tell how much of it a prompt matches.
        if q.owner != std::mem::replace(&mut owner, q.owner) { m.reset(); }
        // Reuse the longest common prefix of the cached state and this prompt; the last token is
        // always re-fed so an identical prompt still produces logits. A rewritten history now costs
        // only the tokens after its first difference. The resident cache drops the rows a sliding
        // window has moved past, so a prefix it can no longer serve falls back to the full prompt.
        let mut keep = reusable_prefix(&m.toks, visual.as_ref(), &ids, &seq, cvec_ok).min(seq.len().saturating_sub(1));
        if keep < m.kv_floor() { keep = 0; }
        m.truncate_to(keep);
        // A failed feed leaves part of the prompt in the cache, so the next request starts over.
        if q.stream && !q.head_sent { let _ = write!(c, "{}", crate::serve::sse_head(c)); }
        let logits = match crate::serve::alive_prompt(c, q, name, ids.len(), || { crate::term::reused(keep); feed(&mut m, &seq[keep..]) }) {
            Ok(l) => l,
            Err(e) => {
                m.reset();
                visual = None;
                // The head of a stream is out, so the error is its last line (a response with a status cannot follow).
                if !q.stream { return Err(e); }
                crate::say!("request: {e:#}");
                let _ = write!(c, "data: {}\n\n", json!({"error": {"message": format!("{e:#}"), "type": "server_error"}}));
                return Ok(crate::serve::Done { prompt: ids.len(), cached: keep, completion: 0, prefill_s: t.elapsed().as_secs_f64(), finish: "error", drafts: None });
            }
        };
        visual = visual_snapshot(&seq);
        let prefill_s = t.elapsed().as_secs_f64();
        let n = q.max_tokens.unwrap_or(usize::MAX).min(ctx - ids.len());
        let stream = q.stream;
        let chunk = |d: serde_json::Value, fin: Option<&str>| json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]});
        let mut hold = crate::chat::Hold::new(false, q.stop.clone());
        let d0 = m.drafts();
        // `decode_turn` finishes with "stop" when the callback ends the reply.
        let (out, done) = decode_turn(&tok, &mut m, &stop, &mut smp, logits, n, &mut |t| {
            let t = hold.push(t);
            (!stream || t.is_empty() || write!(c, "data: {}\n\n", chunk(json!({"content": t}), None)).is_ok()) && !hold.stopped
        });
        let d = crate::serve::Done { prompt: ids.len(), cached: keep, completion: out.len(), prefill_s, finish: done,
                                       drafts: crate::serve::draft_delta(crate::serve::draft_kind(crate::serve::DraftModel::Mtp, false), d0, m.drafts()) };
        let timings = d.timings(t);
        let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(), "prompt_tokens_details": {"cached_tokens": keep}});
        if stream {
            if !hold.rest().is_empty() { let _ = write!(c, "data: {}\n\n", chunk(json!({"content": hold.rest()}), None)); }
            let mut last = chunk(json!({}), Some(done));
            last["usage"] = usage;
            last["timings"] = timings;
            let _ = write!(c, "data: {last}\n\ndata: [DONE]\n\n");
        } else {
            let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": {"role": "assistant", "content": hold.text}, "finish_reason": done}],
                "usage": usage, "timings": timings});
            crate::serve::send(c, "200 OK", "application/json", &b.to_string());
        }
        Ok(d)
    }))
}

/// EOS plus the end-of-turn token that llama.cpp treats as EOG for gemma4.
fn stop_ids(tok: &crate::tokenizer::Tokenizer) -> Vec<u32> {
    let mut e = tok.eos_ids();
    if let Some(t) = tok.token_id("<turn|>") && !e.contains(&t) { e.push(t); }
    e
}

fn decode_greedy(
    tok: &crate::tokenizer::Tokenizer,
    m: &mut forward::Gemma4Model,
    stop: &[u32],
    lim: &mut Option<crate::grammar::Constraint>,
    logits: Vec<f32>,
    n: usize,
    emit: &mut dyn FnMut(&str) -> bool,
) -> (Vec<u32>, &'static str) {
    let (mut out, mut shown) = (vec![], 0);
    let done = greedy_run(m, lim, logits, stop, n, &mut |next| {
        out.push(next);
        crate::term::decoded(1);
        let s = tok.decode(&out).unwrap_or_default();
        if s.ends_with('\u{FFFD}') || s.len() <= shown || !s.is_char_boundary(shown) { return true; }
        let ok = emit(&s[shown..]);
        shown = s.len();
        ok
    });
    (out, done)
}

/// Hand `emit` up to `n` greedy tokens from `logits` on, until one of `stop` or until it returns false ("stop"), else
/// "length". The model has then been fed the tokens a loop of single steps would have fed it: every token handed out,
/// but not the last one when `emit` or `n` ended the run. A grammar (`lim`) sees every token's logits and gets no drafts.
pub fn greedy_run(m: &mut forward::Gemma4Model, lim: &mut Option<crate::grammar::Constraint>, mut logits: Vec<f32>, stop: &[u32], n: usize,
                  emit: &mut dyn FnMut(u32) -> bool) -> &'static str {
    if n == 0 { return "length"; }
    let mut run = vec![crate::grammar::greedy(lim, &mut logits)];
    let mut left = n;
    loop {
        for (i, &next) in run.iter().enumerate() {
            if stop.contains(&next) || !emit(next) { m.rewind(run.len() - 1 - i); return "stop"; }
            left -= 1;
            if left == 0 { return "length"; }
        }
        let next = run[run.len() - 1];
        run = if lim.is_some() { vec![crate::grammar::greedy(lim, &mut m.step(next))] } else { m.greedy_step(next, left) };
    }
}

/// One reply: `smp` picks each token (its grammar `limit`, when any, masks the logits and gets no drafts). The
/// raw-argmax fast path keeps a greedy run identical to before sampling existed, drafting in batches like `greedy_run`.
/// A sampled run drafts one token a step and feeds it beside the next one: when the sampler picks the draft the step
/// is saved, and when it does not the draft is rewound and the picked token takes its place. A draft still being
/// checked when the reply ends is not part of it. `pub` for the resident decode tests, as `greedy_run` is.
pub fn decode_turn(
    tok: &crate::tokenizer::Tokenizer,
    m: &mut forward::Gemma4Model,
    stop: &[u32],
    smp: &mut crate::ops::Sampler,
    mut logits: Vec<f32>,
    n: usize,
    emit: &mut dyn FnMut(&str) -> bool,
) -> (Vec<u32>, &'static str) {
    if smp.is_raw_greedy() {
        return decode_greedy(tok, m, stop, &mut smp.limit, logits, n, emit);
    }
    let mut carry: Option<(u32, Vec<f32>)> = None;
    let (mut out, mut shown, mut done) = (vec![], 0, "length");
    for i in 0..n {
        let next = smp.pick(&logits).unwrap_or_else(|_| crate::ops::argmax(&logits)) as u32;
        if stop.contains(&next) { done = "stop"; break; }
        out.push(next);
        crate::term::decoded(1);
        let s = tok.decode(&out).unwrap_or_default();
        if !s.ends_with('\u{FFFD}') && s.len() > shown && s.is_char_boundary(shown) {
            let ok = emit(&s[shown..]);
            shown = s.len();
            if !ok { done = "stop"; break; }
        }
        if i + 1 < n {
            match carry.take() {
                // The sampler took the draft: its logits are the next ones, and the model has already fed it.
                Some((d, after)) if d == next => { m.note_draft(true); logits = after; }
                // The reply takes another token: the draft goes back and `next` is fed in its place.
                Some(_) => { m.note_draft(false); m.rewind(1); logits = m.step(next); }
                None => {
                    let mut row = vec![next];
                    // A grammar sees every token's logits, so it gets no drafts, as in `greedy_run`.
                    if smp.limit.is_none() && let Some(d) = m.draft_one(next) { row.push(d); }
                    if row.len() > 1 {
                        let mut rows = m.step_rows(&row);
                        let after = rows.pop().unwrap_or_default();
                        logits = rows.swap_remove(0);
                        carry = Some((row[1], after));
                    } else {
                        logits = m.step(next);
                    }
                }
            }
        }
    }
    if carry.is_some() { m.rewind(1); }
    (out, done)
}

fn decode(tok: &crate::tokenizer::Tokenizer, m: &mut forward::Gemma4Model, logits: Vec<f32>, n: usize, smp: &mut crate::ops::Sampler) -> anyhow::Result<()> {
    use std::io::Write;
    let eos = tok.eos_ids();
    forward::PROF.iter().for_each(|a| a.store(0, std::sync::atomic::Ordering::Relaxed));
    let t_dec = std::time::Instant::now();
    let (mut out, mut shown) = (vec![], 0);
    let top5 = std::env::var_os("STRATA_G4_TOP5").or_else(|| std::env::var_os("STRATA_TOP5")).is_some();
    let forced: Vec<u32> = std::env::var("STRATA_G4_FORCE").or_else(|_| std::env::var("STRATA_FORCE")).ok().and_then(|p| std::fs::read_to_string(p).ok()).map(|t| t.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
    // The test aids look at or replace the token of every step, so they take no drafts.
    if !top5 && forced.is_empty() {
        decode_turn(tok, m, &eos, smp, logits, n, &mut |s| { print!("{s}"); std::io::stdout().flush().is_ok() });
    } else {
        let mut logits = logits;
        for i in 0..n {
            let mut next = if smp.is_raw_greedy() {
                logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32
            } else {
                smp.pick(&logits).unwrap_or_else(|_| crate::ops::argmax(&logits)) as u32
            };
            if top5 {
                let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lz = mx as f64 + logits.iter().map(|&l| ((l - mx) as f64).exp()).sum::<f64>().ln();
                let mut idx: Vec<usize> = (0..logits.len()).collect();
                idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
                let t: Vec<String> = idx[..5].iter().map(|&k| format!("{k}:{:.4}", logits[k] as f64 - lz)).collect();
                crate::say!("TOP5 {i} {}", t.join(" "));
            }
            if let Some(&f) = forced.get(i) { next = f; }
            if eos.contains(&next) { break; }
            out.push(next);
            let s = tok.decode(&out)?;
            if !s.ends_with('\u{FFFD}') && s.len() > shown && s.is_char_boundary(shown) {
                print!("{}", &s[shown..]);
                std::io::stdout().flush()?;
                shown = s.len();
            }
            if i + 1 < n { logits = m.step(next); }
        }
    }
    println!();
    if m.drafts().0 > 0 { crate::say!("MTP drafts accepted {}/{}", m.drafts().1, m.drafts().0); }
    if std::env::var_os("STRATA_G4_PROF").is_some() {
        let p: Vec<f64> = forward::PROF.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6).collect();
        crate::say!("PROF decode {:.1} ms/token over {n} tokens", t_dec.elapsed().as_secs_f64() * 1e3 / n as f64);
        crate::say!("PROF ms attn={:.0} (prep={:.0} qkv={:.0} core={:.0} wo={:.0}) ffn={:.0} (router={:.0} card={:.0} cpu_exp={:.0}) head={:.0}", p[0], p[11], p[6], p[7], p[8], p[1], p[10], p[4], p[5], p[2]);
    }
    Ok(())
}

#[cfg(test)]
mod chat_tests {
    use super::{VISUAL_CACHE_BYTES, chat_prompt, reusable_prefix, visual_snapshot};

    #[test]
    fn prefix_reuse_checks_image_rows() {
        let red = [1.0, 0.0];
        let blue = [0.0, 1.0];
        // Build a 16-token prefix with an image at position 2,3.
        // IDs 100..116, with positions 2 and 3 having image embeddings.
        let ids_full: Vec<u32> = (100..117).collect(); // 17 tokens total (16 prefix + 1 new)
        let cached: Vec<u32> = ids_full[..16].to_vec();
        let seq_full: Vec<(u32, Option<&[f32]>)> = (100..117u32).map(|id| {
            if id == 102 || id == 103 { (id, Some(&red[..])) } else { (id, None) }
        }).collect();
        let visual = visual_snapshot(&seq_full[..16]);
        // Same images → reuse 16
        assert_eq!(reusable_prefix(&cached, visual.as_ref(), &ids_full, &seq_full, true), 16);

        // Changed image at position 2 → no reuse
        let mut changed = seq_full.clone();
        changed[2].1 = Some(&blue);
        assert_eq!(reusable_prefix(&cached, visual.as_ref(), &ids_full, &changed, true), 0);

        // Missing image at position 2 → no reuse
        let mut missing = seq_full.clone();
        missing[2].1 = None;
        assert_eq!(reusable_prefix(&cached, visual.as_ref(), &ids_full, &missing, true), 0);

        // Extra image where there was none → no reuse
        let mut extra = seq_full.clone();
        extra[4].1 = Some(&blue);
        assert_eq!(reusable_prefix(&cached, visual.as_ref(), &ids_full, &extra, true), 0);

        // No visual snapshot but sequence has images in prefix → no reuse (over budget or unknown)
        assert_eq!(reusable_prefix(&cached, None, &ids_full, &seq_full, true), 0);

        // No visual snapshot and no images in sequence → reuse
        let text_only: Vec<(u32, Option<&[f32]>)> = (100..117u32).map(|id| (id, None)).collect();
        assert_eq!(reusable_prefix(&cached, None, &ids_full, &text_only, true), 16);
    }

    #[test]
    fn prefix_reuse_invalidates_on_cvec_change() {
        let red = [1.0, 0.0];
        let ids_full: Vec<u32> = (100..117).collect();
        let cached: Vec<u32> = ids_full[..16].to_vec();
        let img_seq: Vec<(u32, Option<&[f32]>)> = (100..117u32).map(|id| {
            if id == 102 { (id, Some(&red[..])) } else { (id, None) }
        }).collect();
        let img_visual = visual_snapshot(&img_seq[..16]);
        assert_eq!(reusable_prefix(&cached, img_visual.as_ref(), &ids_full, &img_seq, true), 16);
        assert_eq!(reusable_prefix(&cached, img_visual.as_ref(), &ids_full, &img_seq, false), 0);
    }

    #[test]
    fn prefix_reuse_minimum_threshold() {
        // Fewer than 16 matching tokens → no reuse regardless of content.
        let short_cached = [2, 3, 4, 5];
        let short_ids = [2, 3, 4, 5, 6];
        let short_seq: Vec<(u32, Option<&[f32]>)> = short_ids.iter().map(|&id| (id, None)).collect();
        assert_eq!(reusable_prefix(&short_cached, None, &short_ids, &short_seq, true), 0);
    }

    #[test]
    fn prefix_reuse_same_image_reuses() {
        // Verifies that when the exact same image is sent again, the prefix IS reused.
        let img_feat = [0.5, 0.3, 0.7, 0.1];
        let ids_full: Vec<u32> = (200..220).collect();
        let cached: Vec<u32> = ids_full[..16].to_vec();
        let seq: Vec<(u32, Option<&[f32]>)> = (200..220u32).map(|id| {
            if id == 200 || id == 201 { (id, Some(&img_feat[..])) } else { (id, None) }
        }).collect();
        let visual = visual_snapshot(&seq[..16]);
        assert!(visual.is_some());
        assert_eq!(reusable_prefix(&cached, visual.as_ref(), &ids_full, &seq, true), 16);
    }

    #[test]
    fn prefix_reuse_different_image_no_reuse() {
        // Verifies that replacing an image with a different one of the same size forces a fresh prefill.
        let img_a = [0.5, 0.3, 0.7, 0.1];
        let img_b = [0.9, 0.8, 0.2, 0.4];
        let ids_full: Vec<u32> = (200..220).collect();
        let cached: Vec<u32> = ids_full[..16].to_vec();
        let seq_a: Vec<(u32, Option<&[f32]>)> = (200..220u32).map(|id| {
            if id == 200 || id == 201 { (id, Some(&img_a[..])) } else { (id, None) }
        }).collect();
        let visual = visual_snapshot(&seq_a[..16]);
        // Now the new request has different image features at the same positions.
        let seq_b: Vec<(u32, Option<&[f32]>)> = (200..220u32).map(|id| {
            if id == 200 || id == 201 { (id, Some(&img_b[..])) } else { (id, None) }
        }).collect();
        assert_eq!(reusable_prefix(&cached, visual.as_ref(), &ids_full, &seq_b, true), 0);
    }

    #[test]
    fn visual_snapshot_drops_when_over_budget() {
        let row = vec![0.0f32; 1024];
        let count = VISUAL_CACHE_BYTES / std::mem::size_of_val(row.as_slice()) + 1;
        let seq: Vec<(u32, Option<&[f32]>)> = (0..count).map(|_| (3, Some(row.as_slice()))).collect();
        assert!(visual_snapshot(&seq).is_none());
    }

    #[test]
    fn text_prefix_reuse() {
        // 16+ tokens of plain text
        let ids: Vec<u32> = (100..120).collect();
        let cached: Vec<u32> = ids[..16].to_vec();
        let seq: Vec<(u32, Option<&[f32]>)> = ids.iter().map(|&id| (id, None)).collect();
        let visual = visual_snapshot(&seq[..16]);
        assert_eq!(reusable_prefix(&cached, visual.as_ref(), &ids, &seq, true), 16);
    }

    #[test]
    fn prompt_matches_template() {
        assert_eq!(chat_prompt(&[("user", "Hi")], false), "<|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
        assert_eq!(chat_prompt(&[("system", "Be brief."), ("user", "Hi")], false),
            "<|turn>system\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
        assert_eq!(chat_prompt(&[("system", "Be brief."), ("user", "Hi")], true),
            "<|turn>system\n<|think|>\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n");
        assert_eq!(chat_prompt(&[("user", "Hi")], true),
            "<|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n");
        assert_eq!(
            chat_prompt(&[("user", "Hi"), ("assistant", "<|channel>thought\nsecret\n<channel|>Hello")], false),
            "<|turn>user\nHi<turn|>\n<|turn>model\nHello<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        );
    }
}
