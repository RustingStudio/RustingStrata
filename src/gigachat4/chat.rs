//! `rustingstrata generate|chat|serve` for GigaChat 4: greedy, CUDA for the matvecs and expert staging, the cache kept
//! across turns. Tools go in a `function descriptions` turn as a TypeScript namespace, calls come back as a
//! `<｜GCML｜tool_calls>` block, results go in a `function result` turn.
use super::forward::GigaChat4Model;
use crate::{chat::{Json, Msg}, gguf::Gguf, tokenizer::Tokenizer};
use std::io::{BufRead, Write};

const SEP: &str = "<|role_sep|>\n";
const END: &str = "<|message_sep|>\n\n";
const THINK_END: &str = "</think>";
const CALL: &str = "<｜GCML｜tool_calls>";

pub use crate::deepseek::chat::gpu_defaults;

/// The GGUF's chat template with `add_generation_prompt`; `think` is its `reasoning` (off: every think block is empty
/// and the reply starts after an empty one).
// ponytail: tool results are matched to the calls by position (the template re-sorts them by tool_call_id; Msg keeps
// no ids); a tool's `return_parameters` and `few_shot_examples` are dropped by `chat::tool_def`.
pub fn render(msgs: &[Msg], tools: &[Json], think: bool) -> String {
    let mut s = String::from("<s>");
    let sys = msgs.first().filter(|m| m.role == "system");
    s += &format!("system{SEP}{}{END}", sys.map_or("", |m| m.content.as_str()));
    if !tools.is_empty() { s += &format!("function descriptions{SEP}{}\n\n{END}", namespace(tools)); }
    let rest = &msgs[sys.is_some() as usize..];
    let mut names: Vec<&str> = vec![];
    for (i, m) in rest.iter().enumerate() {
        match m.role.as_str() {
            "assistant" => {
                let (mut content, mut reasoning) = (m.content.as_str(), m.reasoning.as_deref().unwrap_or(""));
                if let Some((r, c)) = content.rsplit_once(THINK_END) {
                    reasoning = r.rsplit("<think>").next().unwrap_or("");
                    content = c.trim_start_matches('\n');
                }
                let mut blocks = vec![format!("<think>{}</think>", if think { reasoning } else { "" })];
                if !content.is_empty() { blocks.push(content.to_string()); }
                if !m.calls.is_empty() {
                    blocks.push(format!("{CALL}\n{}\n</｜GCML｜tool_calls>", m.calls.iter().map(|c| invoke(&c.name, &c.args)).collect::<Vec<_>>().join("\n")));
                    names = m.calls.iter().map(|c| c.name.as_str()).collect();
                }
                s += &format!("assistant{SEP}{}{END}", blocks.join("\n\n"));
            }
            // A run of tool messages is one turn; the k-th result takes the name of the k-th call.
            "tool" => {
                let k = rest[..i].iter().rev().take_while(|x| x.role == "tool").count();
                if k == 0 { s += &format!("function result{SEP}"); } else { s += "\n"; }
                let name = names.get(k).or(names.last()).copied().unwrap_or("");
                s += &format!("<function_response name=\"{name}\">{}</function_response>", m.content);
                if rest.get(i + 1).is_none_or(|x| x.role != "tool") { s += END; }
            }
            role => s += &format!("{role}{SEP}{}{END}", m.content),
        }
    }
    s += &format!("assistant{SEP}<think>");
    if !think { s += "</think>\n\n"; }
    s
}

/// One call of a `<｜GCML｜tool_calls>` block: strings as they are, other values as JSON.
fn invoke(name: &str, args: &Json) -> String {
    let mut s = format!("<｜GCML｜invoke name=\"{name}\">\n");
    if let Json::Obj(o) = args && !o.is_empty() {
        let p: Vec<String> = o.iter().map(|(k, v)| match v {
            Json::Str(x) => format!("<｜GCML｜parameter name=\"{k}\" string=\"true\">{x}</｜GCML｜parameter>"),
            v => format!("<｜GCML｜parameter name=\"{k}\" string=\"false\">{}</｜GCML｜parameter>", v.dump()),
        }).collect();
        s += &p.join("\n");
        s += "\n";
    }
    s + "</｜GCML｜invoke>"
}

/// The template's `render_tool_namespace('functions', tools)`.
fn namespace(tools: &[Json]) -> String {
    let mut sections = vec!["namespace functions {".to_string()];
    for t in tools {
        let f = if matches!(t.get("function"), Json::Null) { t } else { t.get("function") };
        let mut lines: Vec<String> = f.get("description").as_str().unwrap_or("").split('\n').filter(|l| !l.trim().is_empty()).map(|l| format!("// {l}")).collect();
        let name = f.get("name").as_str().unwrap_or("");
        let p = f.get("parameters");
        let args = if truthy(p.get("properties")) { format!("_: {}", ts(p, "  ", p, &mut vec![])) } else { String::new() };
        lines.push(format!("type {name} = ({args}) => any;\n"));
        sections.push(lines.join("\n"));
    }
    sections.push("} // namespace functions".into());
    sections.join("\n")
}

fn truthy(v: &Json) -> bool {
    match v { Json::Null => false, Json::Bool(b) => *b, Json::Str(s) => !s.is_empty(), Json::Arr(a) => !a.is_empty(), Json::Obj(o) => !o.is_empty(), Json::Num(n) => n.as_f64() != Some(0.0) }
}

fn obj(kv: Vec<(&str, Json)>) -> Json { Json::Obj(kv.into_iter().map(|(k, v)| (k.to_string(), v)).collect()) }

/// The template's `json_schema_to_typescript`: a JSON schema as a TypeScript type. `chain` holds the `$ref`s being
/// expanded, so a recursive one becomes `any`.
fn ts(s: &Json, indent: &str, root: &Json, chain: &mut Vec<String>) -> String {
    const EXTRA: [&str; 14] = ["format", "maxItems", "maximum", "minItems", "minimum", "pattern", "minLength", "maxLength", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "uniqueItems", "minProperties", "maxProperties"];
    let Json::Obj(o) = s else { return "any".into() };
    let has = |k: &str| o.iter().any(|(x, _)| x == k);
    let lit = |c: &Json| match c { Json::Str(x) => format!("\"{x}\""), Json::Bool(b) => b.to_string(), Json::Num(_) => c.param(), Json::Null => "null".into(), _ => "any".into() };
    let join = |list: &Json, sep: &str, chain: &mut Vec<String>| match list {
        Json::Arr(a) => a.iter().map(|b| format!("({})", ts(b, indent, root, chain))).collect::<Vec<_>>().join(sep),
        _ => unreachable!(),
    };
    if let Some(r) = s.get("$ref").as_str() {
        if chain.iter().any(|c| c == r) { return "any".into(); }
        let Some(path) = r.strip_prefix("#/") else { return "any".into() };
        let mut n = root;
        for seg in path.split('/') {
            let seg = seg.replace("~1", "/").replace("~0", "~");
            n = match n { Json::Obj(_) => n.get(&seg), Json::Arr(a) => seg.parse::<usize>().ok().and_then(|i| a.get(i)).unwrap_or(&Json::Null), _ => &Json::Null };
        }
        if !matches!(n, Json::Obj(_)) { return "any".into(); }
        chain.push(r.into());
        let t = ts(n, indent, root, chain);
        chain.pop();
        return t;
    }
    for (k, sep) in [("anyOf", " | "), ("oneOf", " | "), ("allOf", " & ")] {
        if let Json::Arr(_) = s.get(k) { return join(s.get(k), sep, chain); }
    }
    let ty = s.get("type");
    if let Json::Arr(types) = ty {
        let bits: Vec<String> = types.iter().map(|t| {
            let t = t.as_str().unwrap_or("");
            let with = |kv: Vec<(&str, Json)>, chain: &mut Vec<String>| ts(&obj(kv), indent, root, chain);
            let f = match t {
                "null" => "null".into(),
                "string" if has("const") => with(vec![("type", Json::Str("string".into())), ("const", s.get("const").clone())], chain),
                "string" if truthy(s.get("enum")) => with(vec![("type", Json::Str("string".into())), ("enum", s.get("enum").clone())], chain),
                "string" if matches!(s.get("format").as_str(), Some("date-time" | "date")) => "Date".into(),
                "string" => "string".into(),
                "number" | "integer" | "int" | "float" if has("const") => with(vec![("type", Json::Str(t.into())), ("const", s.get("const").clone())], chain),
                "number" | "integer" | "int" | "float" => with(vec![("type", Json::Str(t.into())), ("enum", s.get("enum").clone())], chain),
                "boolean" if has("const") => with(vec![("type", Json::Str("boolean".into())), ("const", s.get("const").clone())], chain),
                "boolean" => "boolean".into(),
                "object" | "dict" => {
                    let or = |v: &Json, d: Json| if truthy(v) { v.clone() } else { d };
                    let mut kv = vec![("type", Json::Str("object".into())), ("properties", or(s.get("properties"), Json::Obj(vec![]))), ("required", or(s.get("required"), Json::Arr(vec![])))];
                    if has("additionalProperties") { kv.push(("additionalProperties", s.get("additionalProperties").clone())); }
                    with(kv, chain)
                }
                "array" => {
                    let mut kv = vec![("type", Json::Str("array".into()))];
                    if let Json::Arr(_) = s.get("prefixItems") { kv.push(("prefixItems", s.get("prefixItems").clone())); } else if has("items") { kv.push(("items", s.get("items").clone())); }
                    with(kv, chain)
                }
                _ => "any".into(),
            };
            format!("({f})")
        }).collect();
        return bits.join(" | ");
    }
    let ty = match ty.as_str() { Some("dict") => Some("object"), t => t };
    let props_map = matches!(s.get("properties"), Json::Obj(_));
    if has("const") && ty.is_none() && !props_map { return lit(s.get("const")); }
    if truthy(s.get("enum")) && ty.is_none() && !props_map {
        let Json::Arr(e) = s.get("enum") else { return "any".into() };
        return e.iter().map(|x| match x { Json::Str(v) => format!("\"{v}\""), v => v.param() }).collect::<Vec<_>>().join(" | ");
    }
    match ty {
        Some("object") | None if ty.is_some() || props_map => {
            let mut out = String::from("{\n");
            let mut props: Vec<(String, Json)> = match s.get("properties") { Json::Obj(p) => p.clone(), _ => vec![] };
            match s.get("additionalProperties") {
                Json::Bool(true) => props.push(("[key: string]".into(), obj(vec![("type", Json::Str("any".into()))]))),
                a @ Json::Obj(_) => props.push(("[key: string]".into(), a.clone())),
                _ => {}
            }
            let required: Vec<&str> = match s.get("required") { Json::Arr(r) => r.iter().filter_map(Json::as_str).collect(), _ => vec![] };
            for (key, val) in &props {
                if let Some(d) = val.get("description").as_str() {
                    for l in d.split('\n').filter(|l| !l.trim().is_empty()) { out += &format!("{indent}// {l}\n"); }
                }
                if let Json::Obj(vo) = val {
                    for (k, v) in vo.iter().filter(|(k, v)| EXTRA.contains(&k.as_str()) && !matches!(v, Json::Null)) {
                        out += &match v { Json::Str(x) => format!("{indent}// {k}: \"{x}\"\n"), v => format!("{indent}// {k}: {}\n", v.param()) };
                    }
                }
                let t = ts(val, &format!("{indent}  "), root, chain);
                let opt = if key == "[key: string]" || required.contains(&key.as_str()) { "" } else { "?" };
                out += &format!("{indent}{key}{opt}: {t},");
                if let Json::Obj(vo) = val && let Some((_, d)) = vo.iter().find(|(k, _)| k == "default").or_else(|| vo.iter().find(|(k, _)| k == "defalut_value")) {
                    out += &match d { Json::Str(x) => format!(" // default: \"{x}\""), d => format!(" // default: {}", d.param()) };
                }
                out += "\n";
            }
            out + &indent[..indent.len().saturating_sub(2)] + "}"
        }
        Some("string") => {
            if has("const") { return lit(s.get("const")); }
            if let Json::Arr(e) = s.get("enum") && !e.is_empty() { return e.iter().filter_map(Json::as_str).map(|v| format!("\"{v}\"")).collect::<Vec<_>>().join(" | "); }
            if matches!(s.get("format").as_str(), Some("date-time" | "date")) { "Date".into() } else { "string".into() }
        }
        Some(t @ ("number" | "integer" | "int" | "float")) => {
            if has("const") { return lit(s.get("const")); }
            if let Json::Arr(e) = s.get("enum") && !e.is_empty() { return e.iter().map(Json::param).collect::<Vec<_>>().join(" | "); }
            if matches!(t, "integer" | "int") { "integer".into() } else { "number".into() }
        }
        Some("boolean") => match s.get("const") { Json::Bool(b) => b.to_string(), _ => "boolean".into() },
        Some("null") => "null".into(),
        Some("array") => {
            let items = s.get("items");
            match (s.get("prefixItems"), items) {
                (Json::Arr(a), _) | (_, Json::Arr(a)) => format!("[{}]", a.iter().map(|x| ts(x, indent, root, chain)).collect::<Vec<_>>().join(", ")),
                (_, Json::Obj(_)) => format!("({})[]", ts(items, indent, root, chain)),
                _ => "Array<any>".into(),
            }
        }
        _ if matches!(s.get("not"), Json::Obj(_)) => "unknown".into(),
        _ => "any".into(),
    }
}

/// The tool calls of a reply: the text before the block and (name, JSON arguments) per call.
pub fn parse_calls(text: &str) -> Option<(String, Vec<(String, String)>)> { crate::chat::markup_calls(text, "｜GCML｜", "tool_calls") }

/// Greedy decode of up to `n` tokens after `logits`; `piece` gets each new piece of text and returns false to stop.
/// Returns the tokens and whether the model ended the reply itself.
fn decode(m: &mut GigaChat4Model, tok: &Tokenizer, lim: &mut Option<crate::grammar::Constraint>, logits: Vec<f32>, n: usize, mut piece: impl FnMut(&str) -> bool) -> (Vec<u32>, bool) {
    let (mut out, mut shown) = (vec![], 0);
    let stopped = greedy_run(m, lim, logits, &tok.eos_ids(), n, |next| {
        out.push(next);
        crate::term::decoded(1);
        let s = tok.decode(&out).unwrap_or_default();
        if !s.ends_with('\u{FFFD}') && s.len() > shown && s.is_char_boundary(shown) {
            if !piece(&s[shown..]) { return false; }
            shown = s.len();
        }
        true
    });
    (out, stopped)
}

/// Greedy tokens after `logits`, up to `n` or an end token; `emit` gets each and returns false to stop. Returns
/// whether the model ended the reply itself. With MTP and no grammar, each step drafts the token after its own and
/// checks both in one trunk pass, so an accepted draft is a token for free.
pub fn greedy_run(m: &mut GigaChat4Model, lim: &mut Option<crate::grammar::Constraint>, mut logits: Vec<f32>, eos: &[u32], n: usize, mut emit: impl FnMut(u32) -> bool) -> bool {
    // An accepted draft: already in the caches, and `logits` are those after it.
    let mut ahead = None;
    for i in 0..n {
        let (next, cached) = match ahead.take() { Some(d) => (d, true), None => (crate::grammar::greedy(lim, &mut logits), false) };
        if eos.contains(&next) { return true; }
        if !emit(next) { break; }
        if cached { continue; }
        // Only when the draft has room to be emitted (the step after this one).
        if lim.is_none() && i + 2 < n && m.mtp_ready() {
            let d = m.draft(next);
            if !eos.contains(&d) {
                let (ok, l) = m.verify(next, d);
                logits = l;
                if ok { ahead = Some(d); }
                continue;
            }
        }
        if i + 1 < n { logits = m.step(next); }
    }
    false
}

fn show(s: &str) -> bool {
    print!("{s}");
    std::io::stdout().flush().is_ok()
}

/// `rustingstrata generate`: raw prompt (BOS, no template), greedy, prints the continuation.
pub fn generate(g: &Gguf, prompt: &str, n: usize) -> anyhow::Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = GigaChat4Model::new(g)?;
    let max_ctx = m.cfg.n_ctx;
    let ids = tok.encode_special(prompt, true)?;
    anyhow::ensure!(!ids.is_empty() && ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("prompt tokens: {ids:?}"); }
    let logits = m.prefill(&ids);
    let (out, _) = decode(&mut m, &tok, &mut None, logits, n.min(max_ctx - ids.len()), show);
    if m.drafts.0 > 0 {
        crate::say!("\nMTP drafts accepted {}/{} ({:.1}%)", m.drafts.1, m.drafts.0, 100.0 * m.drafts.1 as f64 / m.drafts.0 as f64);
    }
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("\noutput tokens: {out:?}"); }
    println!();
    Ok(())
}

pub fn chat(g: &Gguf, system: Option<String>, n: usize, think: bool) -> anyhow::Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = GigaChat4Model::new(g)?;
    let max_ctx = m.cfg.n_ctx;
    let stdin = std::io::stdin();
    loop {
        print!("{}", crate::term::prompt());
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 { break; }
        let line = line.trim_end();
        if line.is_empty() { continue; }
        // First turn: the full template. Later turns: the cache holds everything up to the reply, so append the end of
        // the turn and the next user turn.
        let user = [Msg::new("user", line)];
        let text = if m.toks.is_empty() {
            let msgs: Vec<Msg> = system.iter().map(|s| Msg::new("system", s)).chain(user).collect();
            render(&msgs, &[], think)
        } else {
            let r = render(&user, &[], think);
            format!("{END}{}", &r[r.find("user").unwrap()..])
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

/// The chat of `rustingstrata serve` for GigaChat 4 (see `serve::Own`): one request at a time, JSON or SSE.
/// ponytail: greedy only, no stop strings; thinking arrives as `reasoning_content`; the
/// cache is reused only when the new prompt extends the last sequence.
pub fn serve<'a>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str) -> anyhow::Result<crate::serve::Own<'a>> {
    use anyhow::Context;
    use serde_json::json;
    gpu_defaults();
    let mut m = GigaChat4Model::new(g)?;
    let max_ctx = m.cfg.n_ctx;
    // One untimed prefill at load: the model does not fit in free RAM on a 30 GB desktop, so the first prompt read its
    // experts off the drive one page fault at a time (33 tok/s instead of ~400). This fills the VRAM expert cache and
    // reads the CPU's experts into the page cache before a request waits on them. STRATA_WARMUP=0 skips it.
    if std::env::var("STRATA_WARMUP").as_deref() != Ok("0") {
        let t = std::time::Instant::now();
        let text = "The river town woke before dawn. Fishermen checked their nets, bakers lit ovens, and a clockmaker argued with his apprentice about gears, tides and the price of brass. ";
        let ids: Vec<u32> = tok.encode(&text.repeat(16))?.into_iter().take(512).collect();
        m.prefill(&ids);
        m.reset();
        crate::say!("warm-up: {} tokens in {:.1} s", ids.len(), t.elapsed().as_secs_f32());
    }
    Ok(Box::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
        let mut lim = crate::grammar::Constraint::new(q, tok)?;
        let think = q.think.unwrap_or(true) && q.reasoning_effort.as_deref() != Some("none");
        let text = render(&q.messages, &q.tools, think);
        let ids = tok.encode(&text).ok().filter(|i| !i.is_empty()).context("cannot encode prompt")?;
        anyhow::ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
        let t = std::time::Instant::now();
        let keep = if m.toks.len() < ids.len() && ids.starts_with(&m.toks) { m.toks.len() } else { m.reset(); 0 };
        if q.stream && !q.head_sent { let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"); }
        let logits = crate::serve::alive(c, q.stream, || m.prefill(&ids[keep..]));
        let prefill_s = t.elapsed().as_secs_f64();
        let n = q.max_tokens.unwrap_or(usize::MAX).min(max_ctx - ids.len());
        let chunk = |d: serde_json::Value, fin: Option<&str>| json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]});
        let tools = q.tool_calls && !q.tools.is_empty();
        let mut hold = crate::chat::Hold::new(tools, vec![]).tagged(CALL);
        let mut alive = std::time::Instant::now();
        // The prompt opens `<think>`: text up to `</think>` is reasoning, the answer starts after its blank line.
        let (mut reasoning, mut thinking, mut lead) = (String::new(), think, true);
        let (out, stopped) = decode(&mut m, tok, &mut lim, logits, n, |p| {
            let mut p = p;
            if thinking {
                let (r, rest) = match p.find(THINK_END) { Some(i) => (&p[..i], Some(&p[i + THINK_END.len()..])), None => (p, None) };
                reasoning += r;
                if q.stream && !r.is_empty() && write!(c, "data: {}\n\n", chunk(json!({"reasoning_content": r}), None)).is_err() { return false; }
                match rest { Some(x) => { thinking = false; p = x; } None => return true }
            }
            if lead { p = p.trim_start(); lead = p.is_empty(); }
            let t = hold.push(p);
            !q.stream || if t.is_empty() { crate::serve::held(c, &mut alive) } else { write!(c, "data: {}\n\n", chunk(json!({"content": t}), None)).is_ok() }
        });
        let calls = if tools { parse_calls(&hold.text) } else { None };
        let done = if calls.is_some() { "tool_calls" } else if stopped { "stop" } else { "length" };
        let calls_json = |(content, calls): &(String, Vec<(String, String)>), stream: bool| {
            let c: Vec<_> = calls.iter().enumerate().map(|(k, (f, a))| {
                let mut c = json!({"id": format!("call_{k}"), "type": "function", "function": {"name": f, "arguments": a}});
                if stream { c["index"] = k.into(); }
                c
            }).collect();
            if stream { json!({"tool_calls": c}) } else { json!({"role": "assistant", "content": if content.is_empty() { None } else { Some(content) }, "tool_calls": c}) }
        };
        let d = crate::serve::Done { prompt: ids.len(), cached: keep, completion: out.len(), prefill_s, finish: done };
        let timings = d.timings(t);
        let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(), "prompt_tokens_details": {"cached_tokens": keep}});
        if q.stream {
            match &calls {
                Some(x) => { let _ = write!(c, "data: {}\n\n", chunk(calls_json(x, true), None)); }
                None if !hold.rest().is_empty() => { let _ = write!(c, "data: {}\n\n", chunk(json!({"content": hold.rest()}), None)); }
                None => {}
            }
            let mut last = chunk(json!({}), Some(done));
            last["usage"] = usage.clone();
            last["timings"] = timings;
            let _ = write!(c, "data: {last}\n\n");
            if q.include_usage { let _ = write!(c, "data: {}\n\n", json!({"object": "chat.completion.chunk", "model": name, "choices": [], "usage": usage})); }
            let _ = write!(c, "data: [DONE]\n\n");
        } else {
            let mut message = match &calls { Some(x) => calls_json(x, false), None => json!({"role": "assistant", "content": hold.text}) };
            if !reasoning.is_empty() { message["reasoning_content"] = reasoning.into(); }
            let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": done}], "usage": usage, "timings": timings});
            crate::serve::send(c, "200 OK", "application/json", &b.to_string());
        }
        Ok(d)
    }))
}

#[test]
fn template() {
    // the strings from the GGUF's jinja template (rendered with jinja2)
    let user = [Msg::new("user", "hi")];
    assert_eq!(render(&user, &[], true), "<s>system<|role_sep|>\n<|message_sep|>\n\nuser<|role_sep|>\nhi<|message_sep|>\n\nassistant<|role_sep|>\n<think>");
    assert_eq!(render(&user, &[], false), "<s>system<|role_sep|>\n<|message_sep|>\n\nuser<|role_sep|>\nhi<|message_sep|>\n\nassistant<|role_sep|>\n<think></think>\n\n");
    let mut a = Msg::new("assistant", "ok");
    a.reasoning = Some("plan".into());
    let msgs = [Msg::new("user", "q"), a, Msg::new("user", "q2")];
    assert_eq!(render(&msgs, &[], true), "<s>system<|role_sep|>\n<|message_sep|>\n\nuser<|role_sep|>\nq<|message_sep|>\n\nassistant<|role_sep|>\n<think>plan</think>\n\nok<|message_sep|>\n\nuser<|role_sep|>\nq2<|message_sep|>\n\nassistant<|role_sep|>\n<think>");
    let msgs = [Msg::new("system", "S"), Msg::new("user", "q"), Msg::new("assistant", "<think>plan</think>\n\nok"), Msg::new("user", "q2")];
    assert_eq!(render(&msgs, &[], false), "<s>system<|role_sep|>\nS<|message_sep|>\n\nuser<|role_sep|>\nq<|message_sep|>\n\nassistant<|role_sep|>\n<think></think>\n\nok<|message_sep|>\n\nuser<|role_sep|>\nq2<|message_sep|>\n\nassistant<|role_sep|>\n<think></think>\n\n");
}

#[test]
fn tools() {
    use crate::chat::Call;
    // rendered with jinja2 from the GGUF's template
    let tools: Vec<Json> = match serde_json::from_str::<Json>(r#"[{"type": "function", "function": {"name": "get_weather", "description": "Weather now.\nUse for cities.", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "unit": {"type": "string", "enum": ["c", "f"], "default": "c"}, "days": {"type": "integer", "minimum": 1, "maximum": 7}, "tags": {"type": "array", "items": {"type": ["string", "null"]}}, "opts": {"type": "object", "properties": {"deep": {"type": "boolean"}}, "required": ["deep"]}, "when": {"anyOf": [{"type": "string", "format": "date"}, {"type": "number"}]}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "ping", "description": "", "parameters": {}}}]"#).unwrap() { Json::Arr(a) => a.iter().map(|t| crate::chat::tool_def(t).unwrap()).collect(), _ => unreachable!() };
    let args = |s: &str| serde_json::from_str::<Json>(s).unwrap();
    let mut a = Msg::new("assistant", "");
    a.reasoning = Some("plan".into());
    a.calls = vec![Call { name: "get_weather".into(), args: args(r#"{"city": "Kyiv", "days": 3, "opts": {"deep": true}}"#) }, Call { name: "ping".into(), args: args("{}") }];
    let msgs = [Msg::new("system", "S"), Msg::new("user", "weather?"), a, Msg::new("tool", "sun"), Msg::new("tool", r#"{"ok": true}"#)];
    assert_eq!(render(&msgs, &tools, true), r#"<s>system<|role_sep|>
S<|message_sep|>

function descriptions<|role_sep|>
namespace functions {
// Weather now.
// Use for cities.
type get_weather = (_: {
  // City name
  city: string,
  unit?: "c" | "f", // default: "c"
  // minimum: 1
  // maximum: 7
  days?: integer,
  tags?: ((string) | (null))[],
  opts?: {
    deep: boolean,
  },
  when?: (Date) | (number),
}) => any;

type ping = () => any;

} // namespace functions

<|message_sep|>

user<|role_sep|>
weather?<|message_sep|>

assistant<|role_sep|>
<think>plan</think>

<｜GCML｜tool_calls>
<｜GCML｜invoke name="get_weather">
<｜GCML｜parameter name="city" string="true">Kyiv</｜GCML｜parameter>
<｜GCML｜parameter name="days" string="false">3</｜GCML｜parameter>
<｜GCML｜parameter name="opts" string="false">{"deep": true}</｜GCML｜parameter>
</｜GCML｜invoke>
<｜GCML｜invoke name="ping">
</｜GCML｜invoke>
</｜GCML｜tool_calls><|message_sep|>

function result<|role_sep|>
<function_response name="get_weather">sun</function_response>
<function_response name="ping">{"ok": true}</function_response><|message_sep|>

assistant<|role_sep|>
<think>"#);
    // the model's reply parses back into the calls
    let reply = "plan</think>\n\n<｜GCML｜tool_calls>\n<｜GCML｜invoke name=\"get_weather\">\n<｜GCML｜parameter name=\"city\" string=\"true\">Kyiv</｜GCML｜parameter>\n<｜GCML｜parameter name=\"days\" string=\"false\">3</｜GCML｜parameter>\n</｜GCML｜invoke>\n</｜GCML｜tool_calls>";
    assert_eq!(parse_calls(reply), Some(("plan</think>".into(), vec![("get_weather".into(), r#"{"city": "Kyiv", "days": 3}"#.into())])));
    assert_eq!(parse_calls("<think>x <｜GCML｜tool_calls></think>\n\nno call"), None);
}
