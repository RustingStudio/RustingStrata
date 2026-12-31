//! `rustingstrata generate|chat|serve` for Hy4-flash: greedy, CUDA or Vulkan for the matvecs and expert staging, KV kept across turns.
use super::forward::Hy4Model;
use crate::{chat::{Json, Msg}, gguf::Gguf, tokenizer::Tokenizer};
use std::io::{BufRead, Write};

// The AngelSlim 4.1 conversion uses a different namespace. Only template
// markers change, never strings supplied in a message or tool argument.
macro_rules! markers {
    ($($name:ident => ($left:literal, $right:literal)),+ $(,)?) => {
        #[derive(Clone, Copy)]
        struct Tags { $($name: &'static str),+ }
        const OPEN: Tags = Tags { $($name: concat!($left, "opensource", $right)),+ };
        const ANGEL: Tags = Tags { $($name: concat!($left, "6124c78e", $right)),+ };
    };
}

markers! {
    start_tag => ("<｜hy_start:", "｜>"),
    mid_tag => ("<｜hy_middle:", "｜>"),
    end_tag => ("<｜hy_end:", "｜>"),
    think_tag => ("<think:", ">"),
    think_end_tag => ("</think:", ">"),
    calls_tag => ("<tool_calls:", ">"),
    calls_end_tag => ("</tool_calls:", ">"),
    call_tag => ("<tool_call:", ">"),
    call_end_tag => ("</tool_call:", ">"),
    key_tag => ("<arg_key:", ">"),
    key_end_tag => ("</arg_key:", ">"),
    val_tag => ("<arg_value:", ">"),
    val_end_tag => ("</arg_value:", ">"),
    mode_tag => ("<｜reasoning_mode:", "｜>"),
    resp_tag => ("<tool_response:", ">"),
    resp_end_tag => ("</tool_response:", ">"),
}

fn tags(tok: &Tokenizer) -> Tags {
    if tok.token_id(ANGEL.start_tag).is_some() { ANGEL } else { OPEN }
}

pub use crate::deepseek::chat::gpu_defaults;

/// The GGUF's chat template with `add_generation_prompt`. `think` picks `reasoning_effort` high or no_think;
/// `preserve` is the template's `preserved_thinking` (on when tools are given, unless said otherwise).
// ponytail: tool responses keep the message order (the template reorders them by call id); no image/video parts.
pub fn render(msgs: &[Msg], tools: &[Json], think: bool, preserve: Option<bool>) -> String {
    render_with(OPEN, msgs, tools, think, preserve)
}

fn render_with(tags: Tags, msgs: &[Msg], tools: &[Json], think: bool, preserve: Option<bool>) -> String {
    let Tags { start_tag, mid_tag, end_tag, think_tag, think_end_tag, calls_tag, calls_end_tag, call_tag, call_end_tag, key_tag, key_end_tag, val_tag, val_end_tag, mode_tag, resp_tag, resp_end_tag } = tags;
    let preserve = preserve.unwrap_or(!tools.is_empty());
    let mode = format!("{mode_tag}reasoning_effort:{}", if think { "high" } else { "no_think" });
    let tools_prompt = || {
        format!("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{}\n</tools>\n\n\
            For function call returns, you should first print {calls_tag}\nFor each function call, you should return object like:\n\
            {call_tag}{{function-name}}{key_tag}{{arg-key-1}}{key_end_tag}{val_tag}{{arg-value-1}}{val_end_tag}{key_tag}{{arg-key-2}}{key_end_tag}{val_tag}{{arg-value-2}}{val_end_tag}...{call_end_tag}\n\
            At the end of function call returns, you should print {calls_end_tag}",
            tools.iter().map(|t| t.get("function").dump()).collect::<Vec<_>>().join("\n"))
    };
    let mut s = String::new();
    if msgs.first().is_none_or(|m| m.role != "system") {
        s += &format!("{start_tag}system{mid_tag}{}{mode}{end_tag}", if tools.is_empty() { String::new() } else { tools_prompt() });
    }
    let last_user = msgs.iter().rposition(|m| m.role == "user");
    for (i, m) in msgs.iter().enumerate() {
        // Consecutive tool messages share one turn.
        let (tool, prev_tool, next_tool) = (m.role == "tool", i > 0 && msgs[i - 1].role == "tool", msgs.get(i + 1).is_some_and(|x| x.role == "tool"));
        if !(tool && prev_tool) { s += &format!("{start_tag}{}{mid_tag}", m.role); }
        match m.role.as_str() {
            "system" if i == 0 => {
                if !tools.is_empty() {
                    s += &tools_prompt();
                    if !m.content.is_empty() { s += "\n\n"; }
                }
                s += &m.content;
                s += &mode;
            }
            "assistant" => {
                let r = m.reasoning.as_deref().filter(|r| !r.is_empty() && think && (preserve || last_user.is_none_or(|u| i > u))).unwrap_or("");
                s += &format!("{think_tag}{r}{think_end_tag}{}", m.content);
                if !m.calls.is_empty() {
                    s += calls_tag;
                    for c in &m.calls {
                        s += &format!("{call_tag}{}", c.name);
                        if let Json::Obj(args) = &c.args {
                            for (k, v) in args {
                                s += &format!("{key_tag}{k}{key_end_tag}{val_tag}{}{val_end_tag}", v.as_str().map_or_else(|| v.dump(), str::to_string));
                            }
                        }
                        s += call_end_tag;
                    }
                    s += calls_end_tag;
                }
            }
            "tool" => s += &format!("{resp_tag}{}{resp_end_tag}", m.content),
            _ => s += &m.content,
        }
        if !(tool && next_tool) { s += end_tag; }
    }
    if msgs.last().is_none_or(|m| m.role != "assistant") {
        s += &format!("{start_tag}assistant{mid_tag}{think_tag}{}", if think { "" } else { think_end_tag });
    }
    s
}

/// The tool calls of a reply: the text before the call block and (name, JSON arguments) per call. An argument is
/// JSON when it parses as JSON, else a string. The thinking part is skipped, so a tag inside it is not a call.
pub fn parse_calls(text: &str) -> Option<(String, Vec<(String, String)>)> {
    parse_with(OPEN, text)
}

fn parse_with(tags: Tags, text: &str) -> Option<(String, Vec<(String, String)>)> {
    crate::chat::parse_after_think(text, tags.think_tag, tags.think_end_tag, |from| {
        let start = from + text[from..].find(tags.calls_tag)?;
        let (body, tail) = text[start + tags.calls_tag.len()..].split_once(tags.calls_end_tag)?;
        if !tail.trim().is_empty() { return None; }
        let end = text.len() - tail.len();
        let mut rest = body;
        let mut calls = vec![];
        loop {
            rest = rest.trim_start();
            if rest.is_empty() { break; }
            let (c, next) = rest.strip_prefix(tags.call_tag)?.split_once(tags.call_end_tag)?;
            rest = next;
            let at = c.find(tags.key_tag).unwrap_or(c.len());
            let name = c[..at].trim();
            if !crate::chat::valid_tool_name(name) { return None; }
            let mut a = &c[at..];
            let mut args = serde_json::Map::new();
            while !a.trim_start().is_empty() {
                let (k, x) = a.trim_start().strip_prefix(tags.key_tag)?.split_once(tags.key_end_tag)?;
                let (v, x) = x.trim_start().strip_prefix(tags.val_tag)?.split_once(tags.val_end_tag)?;
                a = x;
                args.insert(k.to_string(), serde_json::from_str(v).unwrap_or_else(|_| v.into()));
            }
            calls.push((name.to_string(), serde_json::Value::Object(args).to_string()));
        }
        (!calls.is_empty()).then(|| (start, end, (text[from..start].trim().to_string(), calls)))
    })
}

/// Greedy decode of up to `n` tokens after `logits`; `piece` gets each new piece of text and returns false to stop.
/// Returns the tokens and whether the model ended the reply itself.
fn decode(m: &mut Hy4Model, tok: &Tokenizer, lim: &mut Option<crate::grammar::Constraint>, mut logits: Vec<f32>, n: usize, mut piece: impl FnMut(&str) -> bool) -> (Vec<u32>, bool) {
    let eos = tok.eos_ids();
    let (mut out, mut shown) = (vec![], 0);
    for i in 0..n {
        let next = crate::grammar::greedy(lim, &mut logits);
        if eos.contains(&next) { return (out, true); }
        out.push(next);
        crate::term::decoded(1);
        let s = tok.decode(&out[shown..]).unwrap_or_default();
        if !s.ends_with('\u{FFFD}') && !s.is_empty() {
            if !piece(&s) { break; }
            shown = out.len();
        }
        if i + 1 < n { logits = m.step(next); }
    }
    (out, false)
}

fn show(s: &str) -> bool {
    print!("{s}");
    std::io::stdout().flush().is_ok()
}

/// `rustingstrata generate`: raw prompt (no template), greedy, prints the continuation.
pub fn generate(g: &Gguf, prompt: &str, n: usize) -> anyhow::Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = Hy4Model::new(g)?;
    let max_ctx = m.cfg.n_ctx;
    let ids = tok.encode(prompt)?;
    anyhow::ensure!(!ids.is_empty() && ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("prompt tokens: {ids:?}"); }
    let logits = m.prefill(&ids);
    let (out, _) = decode(&mut m, &tok, &mut None, logits, n.min(max_ctx - ids.len()), show);
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("\noutput tokens: {out:?}"); }
    println!();
    Ok(())
}

pub fn chat(g: &Gguf, system: Option<String>, n: usize, think: bool) -> anyhow::Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = Hy4Model::new(g)?;
    let max_ctx = m.cfg.n_ctx;
    let tags = tags(&tok);
    let stdin = std::io::stdin();
    loop {
        print!("{}", crate::term::prompt());
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 { break; }
        let line = line.trim_end();
        if line.is_empty() { continue; }
        // First turn: the full template. Later turns: the cache already holds everything up to the reply, so append only
        // the end token and the next user turn (earlier think blocks stay in the cache).
        let user = [Msg::new("user", line)];
        let text = if m.toks.is_empty() {
            let msgs: Vec<Msg> = system.iter().map(|s| Msg::new("system", s)).chain(user).collect();
            render_with(tags, &msgs, &[], think, None)
        } else {
            format!("{}{}", tags.end_tag, render_with(tags, &user, &[], think, None).split_once(tags.end_tag).unwrap().1)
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

/// The chat of `rustingstrata serve` for Hy4-flash (see `serve::Own`): one request at a time, JSON or SSE.
/// ponytail: greedy only; thinking (`"think": true`) arrives inside `content` through the closing think marker;
/// the KV cache is reused only when the new prompt extends the last sequence.
pub fn serve<'a>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str) -> anyhow::Result<crate::serve::Own<'a>> {
    use anyhow::Context;
    use serde_json::json;
    gpu_defaults();
    let mut m = Hy4Model::new(g)?;
    let tags = tags(tok);
    crate::serve::warm_up(tok, |ids| { m.prefill(ids); m.reset(); })?;
    let max_ctx = m.cfg.n_ctx;
    Ok(Box::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
        let mut lim = crate::grammar::Constraint::new(q, tok)?;
        let ids = tok.encode(&render_with(tags, &q.messages, &q.tools, q.think.unwrap_or(false), q.preserve_thinking)).ok().filter(|i| !i.is_empty()).context("cannot encode prompt")?;
        anyhow::ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
        let t = std::time::Instant::now();
        #[cfg(feature = "cvec")]
        if m.has_cvec() {
            let want = q.cvec.unwrap_or_else(crate::cvec::active_enabled);
            if m.cvec_kv_on() != want { m.reset(); m.set_cvec_enabled(want); }
        }
        let keep = if m.toks.len() < ids.len() && ids.starts_with(&m.toks) { m.toks.len() } else { m.reset(); 0 };
        if q.stream && !q.head_sent { let _ = write!(c, "{}", crate::serve::sse_head(c)); }
        let logits = crate::serve::read_prompt(c, q, name, ids.len(), || { crate::term::reused(keep); Ok(m.prefill(&ids[keep..])) })?;
        let prefill_s = t.elapsed().as_secs_f64();
        let n = q.max_tokens.unwrap_or(usize::MAX).min(max_ctx - ids.len());
        let chunk = |d: serde_json::Value, fin: Option<&str>| json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]});
        let tools = q.tool_calls && !q.tools.is_empty();
        let mut hold = crate::chat::Hold::new(tools, q.stop.clone()).tagged(tags.calls_tag);
        let mut alive = std::time::Instant::now();
        let (out, stopped) = decode(&mut m, &tok, &mut lim, logits, n, |p| {
            let t = hold.push(p);
            (!q.stream || if t.is_empty() { crate::serve::held(c, &mut alive) } else { write!(c, "data: {}\n\n", chunk(json!({"content": t}), None)).is_ok() }) && !hold.stopped
        });
        let calls = if tools { parse_with(tags, &hold.text) } else { None };
        let done = if calls.is_some() { "tool_calls" } else if stopped || hold.stopped { "stop" } else { "length" };
        let calls_json = |(content, calls): &(String, Vec<(String, String)>), stream: bool| {
            let c: Vec<_> = calls.iter().enumerate().map(|(k, (f, a))| {
                let mut c = json!({"id": crate::serve::call_id(), "type": "function", "function": {"name": f, "arguments": a}});
                if stream { c["index"] = k.into(); }
                c
            }).collect();
            if stream { json!({"tool_calls": c}) } else { json!({"role": "assistant", "content": if content.is_empty() { None } else { Some(content) }, "tool_calls": c}) }
        };
        let d = crate::serve::Done { prompt: ids.len(), cached: keep, completion: out.len(), prefill_s, finish: done, drafts: None };
        let timings = d.timings(t);
        let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(), "prompt_tokens_details": {"cached_tokens": keep}});
        if q.stream {
            match &calls {
                Some(x) => { let _ = write!(c, "data: {}\n\n", chunk(calls_json(x, true), None)); }
                None if !hold.rest().is_empty() => { let _ = write!(c, "data: {}\n\n", chunk(json!({"content": hold.rest()}), None)); }
                None => {}
            }
            let mut last = chunk(json!({}), Some(done));
            last["usage"] = usage;
            last["timings"] = timings;
            let _ = write!(c, "data: {last}\n\ndata: [DONE]\n\n");
        } else {
            let message = match &calls { Some(x) => calls_json(x, false), None => json!({"role": "assistant", "content": hold.text}) };
            let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": done}],
                "usage": usage, "timings": timings});
            crate::serve::send(c, "200 OK", "application/json", &b.to_string());
        }
        Ok(d)
    }))
}

#[test]
fn template_and_calls() {
    let user = [Msg::new("user", "hi")];
    assert_eq!(render(&user, &[], false, None),
        "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜><｜reasoning_mode:opensource｜>reasoning_effort:no_think<｜hy_end:opensource｜>\
         <｜hy_start:opensource｜>user<｜hy_middle:opensource｜>hi<｜hy_end:opensource｜>\
         <｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>");
    let reply = "<think:opensource>plan</think:opensource>ok<tool_calls:opensource><tool_call:opensource>get<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Kyiv</arg_value:opensource><arg_key:opensource>n</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
    assert_eq!(parse_calls(reply), Some(("ok".into(), vec![("get".into(), r#"{"city":"Kyiv","n":3}"#.into())])));
}

#[test]
fn angel_template_and_tools() {
    let user = [Msg::new("user", "literal <think:opensource>")];
    let prompt = render_with(ANGEL, &user, &[], true, None);
    assert_eq!(prompt, "<｜hy_start:6124c78e｜>system<｜hy_middle:6124c78e｜><｜reasoning_mode:6124c78e｜>reasoning_effort:high<｜hy_end:6124c78e｜>\
        <｜hy_start:6124c78e｜>user<｜hy_middle:6124c78e｜>literal <think:opensource><｜hy_end:6124c78e｜>\
        <｜hy_start:6124c78e｜>assistant<｜hy_middle:6124c78e｜><think:6124c78e>");
    let reply = "ok<tool_calls:6124c78e><tool_call:6124c78e>get<arg_key:6124c78e>n</arg_key:6124c78e><arg_value:6124c78e>3</arg_value:6124c78e></tool_call:6124c78e></tool_calls:6124c78e>";
    assert_eq!(parse_with(ANGEL, reply), Some(("ok".into(), vec![("get".into(), r#"{"n":3}"#.into())])));
}

#[test]
fn angel_gguf_prompt_ids() {
    let Ok(path) = std::env::var("STRATA_HY41_MODEL") else { return };
    let g = Gguf::open(std::path::Path::new(&path)).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let prompt = render_with(tags(&tok), &[Msg::new("user", "hi")], &[], false, None);
    let ids = tok.encode(&prompt).unwrap();
    let markers: Vec<_> = ids.into_iter().filter(|&t| t >= 120000).collect();
    assert_eq!(markers, [120000, 120001, 120039, 120025, 120000, 120001, 120025, 120000, 120001, 120029, 120030]);
    assert!(tok.eos_ids().contains(&120025));
    let cfg = super::Hy4Config::from_gguf(&g).unwrap();
    assert_eq!((cfg.n_layer, cfg.n_expert, cfg.n_used, cfg.n_swa), (42, 512, 16, 512));
    assert_eq!((cfg.kpool, cfg.idx_top), (4, 511));
}
