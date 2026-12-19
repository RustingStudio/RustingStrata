//! `rustingstrata generate|chat|serve` for NemoChonk Nano: the engine's sampler, the thinking budget and the
//! template's reasoning effort; the projections and resident experts on the GPU when it is open, the K/V and the
//! recurrent state kept across requests while the new prompt extends them.
//! The model has no tool calling and no vision; a request with either is refused.
use super::forward::NemoModel;
use crate::{chat::Msg, gguf::Gguf, ops::Sampler, tokenizer::Tokenizer};
use anyhow::{Result, bail, ensure};
use std::io::{BufRead, Write};

const THINK: &str = "[THINK]";
const THINK_END: &str = "[/THINK]";
const EOS_TEXT: &str = "</s>";

pub use crate::deepseek::chat::gpu_defaults;

/// The levels the template knows. Anything else (including "none" and "medium") is what it falls back to: low.
pub const EFFORTS: [&str; 3] = ["low", "high", "max"];

/// The template's `reasoning_effort` (low, high or max; default high) for a request's thinking switch and effort: the
/// API's level names in any case, and numbers from 0 to 1 in thirds. The template has no level without reasoning:
/// "none" and thinking off give low. A value it cannot place gives the default.
pub fn effort(think: Option<bool>, requested: Option<&str>) -> &'static str {
    if think == Some(false) { return "low"; }
    let Some(r) = requested else { return "high" };
    match r.to_ascii_lowercase().as_str() {
        "none" | "off" | "minimal" | "low" => "low",
        "medium" | "high" => "high",
        "xhigh" | "max" => "max",
        x => match x.parse::<f32>() {
            Ok(f) if (0.0..1.0 / 3.0).contains(&f) => "low",
            Ok(f) if (2.0 / 3.0..=1.0).contains(&f) => "max",
            _ => "high",
        },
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

/// What a reply token belongs to: the reasoning (`[THINK]` as the reply's first token to `[/THINK]`) or the answer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part { Think, Text }

/// Splits reply tokens into parts and text pieces, as llama.cpp's Ministral 3 parser: `[THINK]` as the first token
/// opens the reasoning, `[/THINK]` closes it; other markers are text. The text of each part is decoded as a whole, so
/// a piece never ends inside a character. The whitespace right after `[/THINK]` is dropped.
struct Parts { marks: [Option<u32>; 2], part: Part, buf: Vec<u32>, shown: usize, first: bool, lead: bool }

impl Parts {
    fn new(tok: &Tokenizer) -> Self {
        Parts { marks: [THINK, THINK_END].map(|t| tok.token_id(t)), part: Part::Text, buf: vec![], shown: 0, first: true, lead: false }
    }

    /// Takes token `t`; false when `piece` asked to stop.
    fn push(&mut self, tok: &Tokenizer, t: u32, piece: &mut impl FnMut(Part, &str) -> bool) -> bool {
        let first = std::mem::take(&mut self.first);
        let to = match self.marks.iter().position(|&m| m == Some(t)) {
            Some(0) if first => Some(Part::Think),
            Some(1) if self.part == Part::Think => Some(Part::Text),
            _ => None,
        };
        if let Some(p) = to {
            (self.part, self.shown, self.lead) = (p, 0, p == Part::Text);
            self.buf.clear();
            return true;
        }
        self.buf.push(t);
        let s = tok.decode(&self.buf).unwrap_or_default();
        if !s.ends_with('\u{FFFD}') && s.len() > self.shown && s.is_char_boundary(self.shown) {
            let mut p = &s[self.shown..];
            if self.lead { p = p.trim_start(); self.lead = p.is_empty(); }
            if !p.is_empty() && !piece(self.part, p) { return false; }
            self.shown = s.len();
        }
        true
    }
}

/// What `decode` forces on top of sampling: `[/THINK]` once the reasoning has used `budget` tokens (0: no limit).
#[derive(Default)]
pub struct Steer {
    budget: usize,
    think_n: usize,
    queue: std::collections::VecDeque<u32>,
    think_end: Option<u32>,
}

impl Steer {
    pub fn new(tok: &Tokenizer, budget: usize) -> Self {
        Steer { budget, think_end: tok.token_id(THINK_END), ..Default::default() }
    }

    /// `new` with the request's `thinking_budget`, else `budget`.
    pub fn for_request(tok: &Tokenizer, q: &crate::serve::ChatRequest, budget: usize) -> Result<Self> {
        Ok(Steer::new(tok, q.thinking_budget.unwrap_or(budget)))
    }

    /// The token to force next, the reply now in `part`.
    fn next(&mut self, part: Part) -> Option<u32> {
        if self.budget > 0 && part == Part::Think && self.think_n >= self.budget && self.queue.is_empty() { self.queue.extend(self.think_end); }
        self.queue.pop_front()
    }

    /// A token moved the reply from part `was` to `now`.
    fn took(&mut self, was: Part, now: Part) {
        if was == Part::Think && now == Part::Think { self.think_n += 1; }
    }
}

/// A grammar (`response_format`) holds for the answer: the first token may open a think block, and then the grammar
/// holds from its end on; any other first token is the grammar's. Decided on the token the sampler takes, not the argmax.
fn think_or_grammar(smp: &mut Sampler, tok: &Tokenizer) {
    if let (Some(c), Some(open), Some(close)) = (smp.limit.as_mut(), tok.token_id(THINK), tok.token_id(THINK_END)) { c.may_think(open, close); }
}

/// Samples up to `n` tokens after `logits`, stepping each through the model, with what `steer` forces; `piece` gets
/// each new piece of text with its part (see `Parts`) and returns false to stop. Returns the tokens and whether the
/// model ended the reply itself (EOS).
fn decode(m: &mut NemoModel, tok: &Tokenizer, smp: &mut Sampler, steer: &mut Steer, mut logits: Vec<f32>, n: usize, mut piece: impl FnMut(Part, &str) -> bool) -> (Vec<u32>, bool) {
    let eos = tok.eos_ids();
    let base = smp.temp;
    let (mut parts, mut out) = (Parts::new(tok), vec![]);
    think_or_grammar(smp, tok);
    for i in 0..n {
        if smp.think_temp.is_some() || smp.answer_temp.is_some() { smp.temp = smp.phase_temp(parts.part == Part::Think, base); }
        let next = match steer.next(parts.part) {
            Some(t) => { smp.note(t as usize); t }
            None => smp.pick(&logits).unwrap_or_else(|_| crate::ops::argmax(&logits)) as u32,
        };
        if eos.contains(&next) { return (out, true); }
        out.push(next);
        crate::term::decoded(1);
        let was = parts.part;
        if !parts.push(tok, next, &mut piece) { return (out, false); }
        steer.took(was, parts.part);
        if i + 1 < n { logits = m.step(next); }
    }
    (out, false)
}

fn show(s: &str) -> bool {
    print!("{s}");
    std::io::stdout().flush().is_ok()
}

/// `rustingstrata generate`: raw prompt (no template, BOS in front), sampled with `smp`, prints the continuation.
pub fn generate(g: &Gguf, prompt: &str, n: usize, mut smp: Sampler) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = NemoModel::new(g)?;
    let max_ctx = m.cfg.n_ctx;
    let ids = tok.encode_special(prompt, true)?;
    ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("prompt tokens: {ids:?}"); }
    let logits = m.prefill(&ids);
    // A raw prompt: the text of every part is printed, the marker tokens ([THINK] first, [/THINK], [TOOL_CALLS]) are not.
    let (out, _) = decode(&mut m, &tok, &mut smp, &mut Steer::default(), logits, n.min(max_ctx - ids.len()), |_, s| show(s));
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("\noutput tokens: {out:?}"); }
    println!();
    Ok(())
}

/// `rustingstrata chat`: the first turn renders the template, later turns add the end of the reply and the next user
/// turn to the cache. Reasoning prints dimmed in brackets; `budget` caps it.
pub fn chat(g: &Gguf, system: Option<String>, n: usize, effort: &str, smp: Sampler, budget: usize) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = NemoModel::new(g)?;
    let max_ctx = m.cfg.n_ctx;
    let mut rng = smp.rng;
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
        // A fresh sampler a turn (the penalties count this reply only), the random state going on from the last one.
        let (mut turn, mut last) = (Sampler { rng, ..smp.clone() }, Part::Text);
        decode(&mut m, &tok, &mut turn, &mut Steer::new(&tok, budget), logits, n.min(left), |p, s| {
            if p != last {
                let on = crate::term::out();
                print!("{}", match (last, p) {
                    (_, Part::Think) => if on { "\x1b[2m[" } else { "[" },
                    (Part::Think, _) => if on { "]\x1b[0m\n" } else { "]\n" },
                    _ => "\n",
                });
                last = p;
            }
            show(s)
        });
        rng = turn.rng;
        if last == Part::Think { print!("{}", if crate::term::out() { "]\x1b[0m" } else { "]" }); }
        println!();
    }
    Ok(())
}

/// The request's sampling fields over the server's sampler `smp`, and its grammar. As the main engine's server: the
/// random state starts from the request's `seed`, else the server's `seed`, else the clock, so requests without one
/// differ; DRY gets the model's breaker tokens (`name` keys their cache).
fn request_sampler(smp: &Sampler, q: &crate::serve::ChatRequest, tok: &Tokenizer, name: &str, seed: Option<u64>) -> Result<Sampler> {
    let mut smp = smp.clone();
    if let Some(t) = q.temperature { smp.temp = t; }
    if let Some(t) = q.think_temperature { smp.think_temp = Some(t); }
    if let Some(t) = q.answer_temperature { smp.answer_temp = Some(t); }
    if let Some(k) = q.top_k { smp.top_k = k; }
    if let Some(p) = q.top_p { smp.top_p = p; }
    if let Some(p) = q.min_p { smp.min_p = p; }
    if let Some(p) = q.presence_penalty { smp.presence = p; }
    if let Some(f) = q.frequency_penalty { smp.frequency = f; }
    if let Some(r) = q.repeat_penalty { smp.repeat = r; }
    if let Some(n) = q.penalty_last_n { smp.last_n = n; }
    if let Some(d) = q.dry_multiplier { smp.dry_mult = d; }
    if let Some(d) = q.dry_base { smp.dry_base = d; }
    if let Some(d) = q.dry_allowed_length { smp.dry_allowed = d; }
    if smp.dry_mult > 0.0 { smp.dry_breakers = crate::ops::dry_breakers(tok, name); }
    smp.rng = crate::ops::seed(q.seed.or(seed));
    smp.limit = crate::grammar::Constraint::new(q, tok)?;
    Ok(smp)
}

/// The chat of `rustingstrata serve` for NemoChonk Nano (see `serve::Own`): one request at a time, JSON or SSE, the
/// request's sampling over the server's `smp`, `thinking_budget` over `budget`. The text between `[THINK]` and
/// `[/THINK]` arrives as `reasoning_content`; tools, tool messages and images are refused. The recurrent state and the
/// K/V cannot be cut back, so the cache is reused only when the new prompt starts with every token fed so far, else
/// the model starts over.
pub fn serve<'a>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str, smp: Sampler, seed: Option<u64>, budget: usize) -> Result<crate::serve::Own<'a>> {
    use anyhow::Context;
    use serde_json::json;
    gpu_defaults();
    let mut m = NemoModel::new(g)?;
    crate::serve::warm_up(tok, |ids| { m.prefill(ids); m.reset(); })?;
    let max_ctx = m.cfg.n_ctx;
    Ok(Box::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
        let mut smp = request_sampler(&smp, q, tok, name, seed)?;
        let mut steer = Steer::for_request(tok, q, budget)?;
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
        let mut reasoning = String::new();
        let (out, stopped) = decode(&mut m, tok, &mut smp, &mut steer, logits, n, |p, s| match p {
            Part::Think => {
                reasoning += s;
                !q.stream || write!(c, "data: {}\n\n", chunk(json!({"reasoning_content": s}), None)).is_ok()
            }
            Part::Text => {
                let t = hold.push(s);
                (!q.stream || if t.is_empty() { crate::serve::held(c, &mut alive) } else { write!(c, "data: {}\n\n", chunk(json!({"content": t}), None)).is_ok() }) && !hold.stopped
            }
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
        assert_eq!(effort(None, None), "high");
        assert_eq!(effort(Some(false), None), "low");
        assert_eq!(effort(Some(true), None), "high");
        assert_eq!(effort(Some(true), Some("max")), "max");
        assert_eq!(effort(Some(false), Some("max")), "low");
        assert_eq!(effort(None, Some("LOW")), "low");
        assert_eq!(effort(Some(true), Some("medium")), "high");
        assert_eq!(effort(None, Some("none")), "low");
        assert_eq!(effort(None, Some("xhigh")), "max");
        assert_eq!(effort(None, Some("0.1")), "low");
        assert_eq!(effort(None, Some("0.5")), "high");
        assert_eq!(effort(None, Some("0.9")), "max");
        assert_eq!(effort(None, Some("foo")), "high");
    }

    /// The full tekken vocabulary: the GGUF of `STRATA_TEST_TEKKEN_GGUF`, else the IQ2_M one in `~/models`; None (and a
    /// line saying the test was skipped) when it is not on this machine.
    fn tekken_full(test: &str) -> Option<Tokenizer> {
        let path = std::env::var_os("STRATA_TEST_TEKKEN_GGUF").map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("models/NemoChonk-Nano-IQ2_M/NemoChonk-Nano-IQ2_M.gguf"));
        if !path.exists() {
            // Past the test harness's capture, so a plain `cargo test` shows it.
            let _ = writeln!(std::io::stderr(), "SKIPPED {test}: needs the full tekken vocabulary, {} not found (set STRATA_TEST_TEKKEN_GGUF to a NemoChonk Nano GGUF)", path.display());
            return None;
        }
        Some(Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap())
    }

    /// The tokenizer for the tests: `tests/fixtures/tekken-tokenizer.gguf` (`tools/gen_tekken_fixture.py`), the control
    /// tokens at their real ids and the ordinary ones the tests' strings need; `STRATA_TEST_TEKKEN_GGUF` names a full
    /// GGUF to run them with instead.
    pub(super) fn tekken() -> Tokenizer {
        let path = std::env::var_os("STRATA_TEST_TEKKEN_GGUF").map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tekken-tokenizer.gguf"));
        Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap()
    }

    /// The fixture splits the tests' strings into the same pieces as the full vocabulary (its ordinary ids differ).
    #[test]
    fn fixture_tokenizes_as_the_full_vocabulary() {
        let fix = Tokenizer::from_gguf(&Gguf::open(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tekken-tokenizer.gguf")).unwrap()).unwrap();
        for t in [THINK, THINK_END, "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[MODEL_SETTINGS]"] {
            assert!(fix.token_id(t).is_some_and(|id| id < 1000), "{t}");
        }
        let Some(full) = tekken_full("fixture_tokenizes_as_the_full_vocabulary") else { return };
        let pieces = |tok: &Tokenizer, s: &str| tok.encode(s).unwrap().iter().map(|&t| tok.decode(&[t]).unwrap()).collect::<Vec<_>>();
        let rendered = render(&[Msg::new("system", "S"), Msg::new("user", "q"), Msg::new("assistant", "a"), Msg::new("user", "q2")], "low").unwrap();
        for s in ["[THINK]Der Nutzer fragt: 2+2 😀[/THINK]\nDas ist 4.", "plain answer", "a [THINK]b", " a b c d e f", &rendered] {
            assert_eq!(pieces(&fix, s), pieces(&full, s), "{s:?}");
            assert_eq!(fix.encode(s).unwrap().iter().filter(|&&t| t < 1000).collect::<Vec<_>>(), full.encode(s).unwrap().iter().filter(|&&t| t < 1000).collect::<Vec<_>>());
        }
    }

    /// The parts of a reply's tokens in order, a new entry at each part change.
    fn split(tok: &Tokenizer, text: &str) -> Vec<(Part, String)> {
        let mut got: Vec<(Part, String)> = vec![];
        let mut parts = Parts::new(tok);
        for t in tok.encode(text).unwrap() {
            parts.push(tok, t, &mut |p, s| {
                match got.last_mut() { Some((q, x)) if *q == p && !s.is_empty() => *x += s, _ => got.push((p, s.to_string())) }
                true
            });
        }
        got
    }

    #[test]
    fn reasoning_is_split_from_the_answer() {
        let tok = tekken();
        assert_eq!(split(&tok, "[THINK]Der Nutzer fragt: 2+2 😀[/THINK]\nDas ist 4."), [(Part::Think, "Der Nutzer fragt: 2+2 😀".into()), (Part::Text, "Das ist 4.".into())]);
        assert_eq!(split(&tok, "plain answer"), [(Part::Text, "plain answer".into())]);
        // [THINK] later than the first token is text
        assert_eq!(split(&tok, "a [THINK]b"), [(Part::Text, "a [THINK]b".into())]);
    }

    /// The budget: three reasoning tokens, then [/THINK] forced, and the answer goes on.
    #[test]
    fn thinking_budget() {
        let tok = tekken();
        let (think, end) = (tok.token_id(THINK).unwrap(), tok.token_id(THINK_END).unwrap());
        let words = tok.encode(" a b c d e f").unwrap();
        let script: Vec<u32> = [think].into_iter().chain(words.iter().copied()).collect();
        let (mut steer, mut parts, mut out) = (Steer::new(&tok, 3), Parts::new(&tok), vec![]);
        for &want in &script {
            let t = steer.next(parts.part).unwrap_or(want);
            out.push(t);
            let was = parts.part;
            parts.push(&tok, t, &mut |_, _| true);
            steer.took(was, parts.part);
        }
        assert_eq!(out[..5], [think, words[0], words[1], words[2], end]);
        assert_eq!(out[5..], script[5..]);
    }

    /// A grammar is decided on the first token the sampler takes, not on the argmax: a penalty on the argmax makes
    /// them differ.
    #[test]
    fn grammar_follows_the_sampled_first_token() {
        let tok = tekken();
        let think = tok.token_id(THINK).unwrap();
        let word = tok.encode(" a b c d e f").unwrap()[0];
        let q = crate::serve::chat_request(br#"{"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_object"}}"#).unwrap();
        let mut logits = vec![0f32; tok.vocab_size()];
        // argmax [THINK], penalised: the sampler takes another token, and the grammar holds for it and from then on
        (logits[think as usize], logits[word as usize]) = (10.0, 5.0);
        let mut smp = request_sampler(&Sampler::greedy(), &q, &tok, "nemochonk", None).unwrap();
        (smp.presence, smp.hist) = (20.0, vec![think as usize]);
        think_or_grammar(&mut smp, &tok);
        let t = smp.pick(&logits).unwrap() as u32;
        assert!(t != think && t != word, "the grammar refuses a word as the start of a JSON object");
        assert!(tok.decode(&[t]).unwrap().trim_start().starts_with('{'));
        let c = smp.limit.as_ref().unwrap();
        assert!(!c.waiting() && !c.allows(think));
        // argmax a word, penalised: the sampler takes [THINK], and the grammar waits for [/THINK]
        (logits[think as usize], logits[word as usize]) = (9.0, 10.0);
        let mut smp = request_sampler(&Sampler::greedy(), &q, &tok, "nemochonk", None).unwrap();
        (smp.presence, smp.hist) = (20.0, vec![word as usize]);
        think_or_grammar(&mut smp, &tok);
        assert_eq!(smp.pick(&logits).unwrap() as u32, think);
        let c = smp.limit.as_ref().unwrap();
        assert!(c.waiting() && c.allows(word));
    }

    /// As the main engine's server: DRY gets the breaker tokens, and the random state starts from the request's seed,
    /// else the server's, else the clock.
    #[test]
    fn request_sampler_as_the_main_engine() {
        let tok = tekken();
        let req = |extra: &str| crate::serve::chat_request(format!(r#"{{"messages":[{{"role":"user","content":"x"}}]{extra}}}"#).as_bytes()).unwrap();
        let smp = request_sampler(&Sampler::greedy(), &req(r#","dry_multiplier":0.8"#), &tok, "nemochonk-test", None).unwrap();
        let nl = tok.encode("\n").unwrap();
        assert_eq!(smp.dry_breakers.len(), tok.vocab_size());
        assert!(smp.dry_breakers[nl[0] as usize] && !smp.dry_breakers[tok.encode(" a").unwrap()[0] as usize]);
        assert!(request_sampler(&Sampler::greedy(), &req(""), &tok, "nemochonk-test", None).unwrap().dry_breakers.is_empty());
        let rng = |extra: &str, seed: Option<u64>| request_sampler(&Sampler::greedy(), &req(extra), &tok, "nemochonk-test", seed).unwrap().rng;
        assert_ne!(rng("", None), rng("", None), "two requests without a seed draw the same");
        assert_eq!(rng("", Some(5)), rng("", Some(5)));
        assert_eq!(rng(r#","seed":7"#, Some(5)), crate::ops::seed(Some(7)));
    }

    /// The prompt of the GGUF's template tokenizes to what llama.cpp gives (ids from `llama-tokenize --ids`, one BOS
    /// from the `<s>` of the template). Needs the full vocabulary: skipped without it.
    #[test]
    fn rendered_prompt_tokenizes_with_one_bos() {
        let Some(tok) = tekken_full("rendered_prompt_tokenizes_with_one_bos") else { return };
        let text = render(&[Msg::new("system", "You are helpful."), Msg::new("user", "Hi")], "low").unwrap();
        assert_eq!(tok.encode(&text).unwrap(), [1, 17, 8683, 1907, 30469, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 25415, 4]);
    }
}
