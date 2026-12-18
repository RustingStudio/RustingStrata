//! `rustingstrata generate|chat|serve` for NemoChonk Nano: greedy, the projections and resident experts on the GPU
//! when it is open, the K/V and the recurrent state kept across requests while the new prompt extends them.
//! The model has no tool calling and no vision; a request with either is refused.
use super::forward::NemoModel;
use crate::{chat::Msg, gguf::Gguf, tokenizer::Tokenizer};
use anyhow::{Result, bail, ensure};
use std::io::{BufRead, Write};

const THINK: &str = "[THINK]";
const THINK_END: &str = "[/THINK]";
const EOS_TEXT: &str = "</s>";

pub use crate::deepseek::chat::gpu_defaults;

/// The levels the template knows. Anything else (including "none" and "medium") is what it falls back to: low.
pub const EFFORTS: [&str; 3] = ["low", "high", "max"];

/// The template's `reasoning_effort`: the request's when it is `low`, `high` or `max`, else "low". Without an
/// explicit level, `think == Some(true)` (`--think` in `chat`) asks for "high".
pub fn effort(think: Option<bool>, requested: Option<&str>) -> &'static str {
    match requested.and_then(|r| EFFORTS.iter().find(|&&e| e == r)) {
        Some(e) => e,
        None if requested.is_none() && think == Some(true) => "high",
        None => "low",
    }
}

/// What the GGUF's chat template renders (it has no generation prompt: the model answers after `[/INST]`). The
/// template raises on a role other than user, assistant and a leading system message; so does this.
pub fn render(msgs: &[Msg], effort: &str) -> Result<String> {
    let effort = EFFORTS.iter().find(|&&e| e == effort).unwrap_or(&"low");
    let mut s = String::from("<s>");
    let rest = match msgs.first() {
        Some(m) if m.role == "system" => { s += &format!("[SYSTEM_PROMPT]{}[/SYSTEM_PROMPT]", m.content); &msgs[1..] }
        _ => msgs,
    };
    s += &settings(effort);
    for m in msgs {
        ensure!(m.calls.is_empty() && m.images.is_empty(), "tool calls and images are not supported for nemochonk");
    }
    for m in rest {
        match m.role.as_str() {
            "user" => s += &format!("[INST]{}[/INST]", m.content),
            "assistant" => s += &format!("{}{EOS_TEXT}", m.content),
            role => bail!("expected text messages with user, assistant or initial system role, got {role:?}"),
        }
    }
    Ok(s)
}

fn settings(effort: &str) -> String { format!("[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS]") }

/// Splits the reply into reasoning (between `[THINK]` and `[/THINK]`) and answer as pieces of text arrive.
#[derive(Default)]
pub struct Split { thinking: bool, lead: bool }

impl Split {
    pub fn new() -> Split { Split { thinking: false, lead: false } }
    /// Feeds a piece; returns the (reasoning, answer) parts of it. A marker is a special token, so it never
    /// arrives cut in two. The whitespace right after `[/THINK]` is dropped.
    pub fn feed(&mut self, piece: &str) -> (String, String) {
        let (mut r, mut a) = (String::new(), String::new());
        let mut rest = piece;
        loop {
            let (mark, len) = if self.thinking { (rest.find(THINK_END), THINK_END.len()) } else { (rest.find(THINK), THINK.len()) };
            let (text, after) = match mark { Some(i) => (&rest[..i], Some(&rest[i + len..])), None => (rest, None) };
            if self.thinking {
                r += text;
            } else {
                let text = if self.lead { text.trim_start() } else { text };
                if !text.is_empty() { self.lead = false; }
                a += text;
            }
            match after {
                Some(x) => { self.thinking = !self.thinking; self.lead = !self.thinking; rest = x; }
                None => break,
            }
        }
        (r, a)
    }
}

/// Greedy decode of up to `n` tokens after `logits`; `piece` gets each new piece of text and returns false to stop.
/// Returns the tokens and whether the model ended the reply itself.
fn decode(m: &mut NemoModel, tok: &Tokenizer, lim: &mut Option<crate::grammar::Constraint>, mut logits: Vec<f32>, n: usize, mut piece: impl FnMut(&str) -> bool) -> (Vec<u32>, bool) {
    let eos = tok.eos_ids();
    let (mut out, mut shown) = (vec![], 0);
    for i in 0..n {
        let next = crate::grammar::greedy(lim, &mut logits);
        if eos.contains(&next) { return (out, true); }
        out.push(next);
        crate::term::decoded(1);
        let s = tok.decode(&out).unwrap_or_default();
        if !s.ends_with('\u{FFFD}') && s.len() > shown && s.is_char_boundary(shown) {
            if !piece(&s[shown..]) { break; }
            shown = s.len();
        }
        if i + 1 < n { logits = m.step(next); }
    }
    (out, false)
}

fn show(s: &str) -> bool {
    print!("{s}");
    std::io::stdout().flush().is_ok()
}

/// `rustingstrata generate`: raw prompt (no template, BOS in front), greedy, prints the continuation.
pub fn generate(g: &Gguf, prompt: &str, n: usize) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = NemoModel::new(g)?;
    let max_ctx = m.cfg.n_ctx;
    let ids = tok.encode_special(prompt, true)?;
    ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("prompt tokens: {ids:?}"); }
    let logits = m.prefill(&ids);
    let (out, _) = decode(&mut m, &tok, &mut None, logits, n.min(max_ctx - ids.len()), show);
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("\noutput tokens: {out:?}"); }
    println!();
    Ok(())
}

pub fn chat(g: &Gguf, system: Option<String>, n: usize, think: bool) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = NemoModel::new(g)?;
    let max_ctx = m.cfg.n_ctx;
    let effort = effort(Some(think), None);
    let stdin = std::io::stdin();
    loop {
        print!("{}", crate::term::prompt());
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 { break; }
        let line = line.trim_end();
        if line.is_empty() { continue; }
        // First turn: the full template. Later turns: the cache holds everything up to the reply (thinking included),
        // so only the end token and the next user turn go in.
        let text = if m.toks.is_empty() {
            let msgs: Vec<Msg> = system.iter().map(|s| Msg::new("system", s)).chain([Msg::new("user", line)]).collect();
            render(&msgs, effort)?
        } else {
            format!("{EOS_TEXT}[INST]{line}[/INST]")
        };
        let ids = tok.encode(&text)?;
        if m.toks.len() + ids.len() >= max_ctx {
            println!("context is full ({max_ctx} tokens); restart the chat");
            break;
        }
        let logits = m.prefill(&ids);
        let left = max_ctx - m.toks.len();
        decode(&mut m, &tok, &mut None, logits, n.min(left), show);
        println!();
    }
    Ok(())
}

/// The chat of `rustingstrata serve` for NemoChonk Nano (see `serve::Own`): one request at a time, JSON or SSE.
/// ponytail: greedy only; the text between `[THINK]` and `[/THINK]` arrives as `reasoning_content`; tools, tool
/// messages and images are refused. The recurrent state and the K/V cannot be cut back, so the cache is reused only
/// when the new prompt starts with every token fed so far, else the model starts over.
pub fn serve<'a>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str) -> Result<crate::serve::Own<'a>> {
    use anyhow::Context;
    use serde_json::json;
    gpu_defaults();
    let mut m = NemoModel::new(g)?;
    crate::serve::warm_up(tok, |ids| { m.prefill(ids); m.reset(); })?;
    let max_ctx = m.cfg.n_ctx;
    Ok(Box::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
        let mut lim = crate::grammar::Constraint::new(q, tok)?;
        ensure!(q.tools.is_empty() && !q.messages.iter().any(|m| m.role == "tool"), "tools are not supported for nemochonk");
        let text = render(&q.messages, effort(q.think, q.reasoning_effort.as_deref()))?;
        let ids = tok.encode(&text).ok().filter(|i| !i.is_empty()).context("cannot encode prompt")?;
        ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
        let t = std::time::Instant::now();
        let keep = if m.toks.len() < ids.len() && ids.starts_with(&m.toks) { m.toks.len() } else { m.reset(); 0 };
        if q.stream && !q.head_sent { let _ = write!(c, "{}", crate::serve::sse_head(c)); }
        let logits = crate::serve::alive(c, q.stream, || m.prefill(&ids[keep..]));
        let prefill_s = t.elapsed().as_secs_f64();
        let n = q.max_tokens.unwrap_or(usize::MAX).min(max_ctx - ids.len());
        let chunk = |d: serde_json::Value, fin: Option<&str>| json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]});
        let mut hold = crate::chat::Hold::new(false, q.stop.clone());
        let mut alive = std::time::Instant::now();
        let (mut split, mut reasoning) = (Split::new(), String::new());
        let (out, stopped) = decode(&mut m, tok, &mut lim, logits, n, |p| {
            let (r, a) = split.feed(p);
            if !r.is_empty() {
                reasoning += &r;
                if q.stream && write!(c, "data: {}\n\n", chunk(json!({"reasoning_content": r}), None)).is_err() { return false; }
            }
            let t = hold.push(&a);
            (!q.stream || if t.is_empty() { crate::serve::held(c, &mut alive) } else { write!(c, "data: {}\n\n", chunk(json!({"content": t}), None)).is_ok() }) && !hold.stopped
        });
        let done = if stopped || hold.stopped { "stop" } else { "length" };
        let d = crate::serve::Done { prompt: ids.len(), cached: keep, completion: out.len(), prefill_s, finish: done, drafts: None };
        let timings = d.timings(t);
        let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(), "prompt_tokens_details": {"cached_tokens": keep}});
        if q.stream {
            if !hold.rest().is_empty() { let _ = write!(c, "data: {}\n\n", chunk(json!({"content": hold.rest()}), None)); }
            let mut last = chunk(json!({}), Some(done));
            last["usage"] = usage.clone();
            last["timings"] = timings;
            let _ = write!(c, "data: {last}\n\n");
            if q.include_usage { let _ = write!(c, "data: {}\n\n", json!({"object": "chat.completion.chunk", "model": name, "choices": [], "usage": usage})); }
            let _ = write!(c, "data: [DONE]\n\n");
        } else {
            let mut message = json!({"role": "assistant", "content": hold.text});
            if !reasoning.is_empty() { message["reasoning_content"] = reasoning.into(); }
            let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": done}], "usage": usage, "timings": timings});
            crate::serve::send(c, "200 OK", "application/json", &b.to_string());
        }
        Ok(d)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    // The strings below come from rendering the GGUF's `tokenizer.chat_template` with jinja2
    // (`bos_token` `<s>`, `eos_token` `</s>`).
    #[test]
    fn template_matches_the_gguf() {
        let m = |r: &str, c: &str| Msg::new(r, c);
        let r = |msgs: &[Msg], e: &str| render(msgs, e).unwrap();
        assert_eq!(r(&[m("user", "hi")], "low"),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]hi[/INST]");
        assert_eq!(r(&[m("system", "S"), m("user", "hi")], "low"),
            "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]hi[/INST]");
        assert_eq!(r(&[m("system", "S"), m("user", "q"), m("assistant", "a"), m("user", "q2")], "low"),
            "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]q[/INST]a</s>[INST]q2[/INST]");
        for e in ["low", "high", "max"] {
            assert_eq!(r(&[m("user", "hi")], e), format!("<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{e}\"}}[/MODEL_SETTINGS][INST]hi[/INST]"));
        }
        // Any other level is "low", as in the template.
        for e in ["medium", "none", "xhigh", ""] {
            assert_eq!(r(&[m("user", "hi")], e), "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]hi[/INST]");
        }
        assert!(render(&[m("user", "a"), m("tool", "b")], "low").is_err());
        assert!(render(&[m("user", "a"), m("system", "b")], "low").is_err());
    }

    #[test]
    fn effort_levels() {
        assert_eq!(effort(None, None), "low");
        assert_eq!(effort(Some(false), None), "low");
        assert_eq!(effort(Some(true), None), "high");
        assert_eq!(effort(Some(true), Some("max")), "max");
        assert_eq!(effort(None, Some("high")), "high");
        assert_eq!(effort(Some(true), Some("medium")), "low");
        assert_eq!(effort(None, Some("none")), "low");
    }

    #[test]
    fn reasoning_is_split_from_the_answer() {
        let mut s = Split::new();
        let parts: Vec<_> = ["[THINK]plan", " it[/THINK]", "\n", "42", "[THINK]x[/THINK]y"].iter().map(|p| s.feed(p)).collect();
        let parts: Vec<(&str, &str)> = parts.iter().map(|(r, a)| (r.as_str(), a.as_str())).collect();
        assert_eq!(parts, [("plan", ""), (" it", ""), ("", ""), ("", "42"), ("x", "y")]);
        // A reply without thinking is all answer.
        let mut s = Split::new();
        assert_eq!(s.feed("hello"), ("".into(), "hello".into()));
    }

    /// The prompt of the GGUF's template tokenizes to what llama.cpp gives (ids from `llama-tokenize --ids`, one BOS
    /// from the `<s>` of the template). Skipped when the GGUF is not on this machine.
    #[test]
    fn rendered_prompt_tokenizes_with_one_bos() {
        let path = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("models/NemoChonk-Nano-IQ2_M/NemoChonk-Nano-IQ2_M.gguf");
        if !path.exists() { eprintln!("skipped: {} not found", path.display()); return; }
        let tok = Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
        let text = render(&[Msg::new("system", "You are helpful."), Msg::new("user", "Hi")], "low").unwrap();
        assert_eq!(tok.encode(&text).unwrap(), [1, 17, 8683, 1907, 30469, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 25415, 4]);
    }
}
