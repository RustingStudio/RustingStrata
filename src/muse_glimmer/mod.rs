//! Muse Glimmer 1.5 (`muse-glimmer`): dense 30B transformer with SWA `[L,L,L,G]` attention, gated attention,
//! QK-norm, NORM RoPE on the local layers only, post-norms, logit scaling and tanh softcap.
//! Separate CPU/CUDA-matvec forward (mirrors llama.cpp `muse-glimmer.cpp`), ViT-G/14 perception encoder for images
//! (`muse-glimmer-1.5` projector) and the bundled DFlash2 drafter (`--draft-model`).
mod dev;
pub mod dflash;
pub mod forward;
mod room;
#[cfg(test)]
mod tiny;

use crate::chat::{Json, Msg, IMAGE_MARK};
use crate::gguf::Gguf;
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, bail, ensure};
use std::io::{BufRead, Write};
use std::path::Path;

pub const ARCH: &str = "muse-glimmer";

const BOS: &str = "<|begin_of_text|>";
const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
const IMAGE_START: &str = "<|image_start|>";
const IMAGE_END: &str = "<|image_end|>";
const PATCH: &str = "<|patch|>";

pub use crate::deepseek::chat::gpu_defaults;

fn escape(s: &str) -> String {
    s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}
fn escape_header(s: &str) -> String { escape(s).replace('\r', " ").replace('\n', " ") }
fn escape_attr(s: &str) -> String {
    escape_header(s).replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;")
}

/// Current UTC date as `YYYY-MM-DD` (the template's `strftime_now('%Y-%m-%d')`).
fn today() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let z = secs.div_euclid(86_400) + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

fn render_content(content: &str, n_images: usize) -> String {
    let marks = content.matches(IMAGE_MARK).count();
    let mut s = String::new();
    if marks == 0 {
        if n_images > 0 { s.push_str(&PATCH.repeat(n_images)); }
        s.push_str(&escape(content));
        return s;
    }
    let parts: Vec<&str> = content.split(IMAGE_MARK).collect();
    for (i, part) in parts.iter().enumerate() {
        if i > 0 { s.push_str(PATCH); }
        // `Msg::from_json` joins typed content parts with newlines; llama.cpp does not add
        // newlines around media markers, so drop the separators directly touching one.
        let mut p = *part;
        if i > 0 { p = p.strip_prefix('\n').unwrap_or(p); }
        if i + 1 < parts.len() { p = p.strip_suffix('\n').unwrap_or(p); }
        s.push_str(&escape(p));
    }
    s
}

fn json_str(s: &str) -> String { Json::Str(s.to_string()).dump() }

fn fn_line(name: &str, f: &Json, deferred: bool) -> String {
    let desc = f.get("description").as_str().unwrap_or("");
    let p = f.get("parameters");
    if deferred {
        let desc = format!("{} [deferred: use tool_search to load full schema]", if desc.is_empty() { String::new() } else { format!("{desc} ") });
        return format!("\n{{\"name\": {}, \"description\": {}, \"defer_loading\": true}}", escape(&json_str(name)), escape(&json_str(&desc)));
    }
    let pj = match p {
        Json::Obj(o) => {
            let v = Json::Obj(o.clone());
            let has_ap = o.iter().any(|(k, _)| k == "additionalProperties");
            if o.is_empty() {
                "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string()
            } else if !has_ap {
                let mut s = v.dump();
                s.pop();
                format!("{s}, \"additionalProperties\": false}}")
            } else {
                v.dump()
            }
        }
        Json::Null => "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}".to_string(),
        other => other.dump(),
    };
    format!("\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}", escape(&json_str(name)), escape(&json_str(desc)), escape(&pj))
}

fn render_tool_defs(tools: &[Json]) -> String {
    let mut s = String::new();
    s.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    s.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    s.push_str("Here are the functions available in JSONSchema format:\n");
    let (mut meta, mut fns) = (String::new(), String::new());
    let mut loose = false;
    for tool in tools {
        if tool.get("type").as_str() == Some("namespace") {
            let ns_deferred = matches!(tool.get("defer_loading"), Json::Bool(true));
            let ns_desc = tool.get("description").as_str().unwrap_or("");
            let members: &[Json] = match tool.get("tools") { Json::Arr(a) => a.as_slice(), _ => &[] };
            let (mut t, mut f) = (false, false);
            for m in members {
                let mfn = if matches!(m.get("function"), Json::Obj(_)) { m.get("function") } else { m };
                match mfn.get("defer_loading") {
                    Json::Bool(false) => f = true,
                    _ => t = true,
                }
            }
            let ns_desc = if ns_deferred {
                format!("{}[deferred: use tool_search to discover functions]", if ns_desc.is_empty() { String::new() } else { format!("{ns_desc} ") })
            } else { ns_desc.to_string() };
            if ns_deferred {
                meta += &format!("\n{{\"name\": {}, \"description\": {}, \"has_deferred_functions\": true}}", escape(&json_str(tool.get("name").as_str().unwrap_or(""))), escape(&json_str(&ns_desc)));
            } else {
                meta += &format!("\n{{\"name\": {}, \"description\": {}}}", escape(&json_str(tool.get("name").as_str().unwrap_or(""))), escape(&json_str(&ns_desc)));
            }
            for m in members {
                let mfn = if matches!(m.get("function"), Json::Obj(_)) { m.get("function") } else { m };
                let d = mfn.get("defer_loading");
                let eager = t && f && matches!(d, Json::Bool(false));
                if !ns_deferred || eager {
                    let name = format!("{}.{}", tool.get("name").as_str().unwrap_or(""), mfn.get("name").as_str().unwrap_or(""));
                    let deferred = if ns_deferred { !eager } else { matches!(d, Json::Bool(true)) };
                    fns += &fn_line(&name, mfn, deferred);
                }
            }
        } else {
            let f = if matches!(tool.get("function"), Json::Obj(_)) { tool.get("function") } else { tool };
            if !loose {
                meta += "\n{\"name\": \"\", \"description\": \"\"}";
                loose = true;
            }
            fns += &fn_line(f.get("name").as_str().unwrap_or(""), f, matches!(f.get("defer_loading"), Json::Bool(true)));
        }
    }
    s.push_str("// Tool metadata");
    s.push_str(&meta);
    s.push_str("\n// Function schemas");
    s.push_str(&fns);
    s.push_str("\n\n");
    s.push_str("Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    s.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    s.push_str("to=example_tool_name_1.example_function_name_1\n\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n");
    s.push_str("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n");
    s.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("to=example_tool_name_2.example_function_name_2\n\n");
    s.push_str("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n");
    s.push_str("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines</atem:parameter>\n");
    s.push_str("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n");
    s.push_str("</atem:invoke>\n</atem:function_calls>\n\n");
    s.push_str("Tool Use Constraints:\n");
    s.push_str("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    s
}

fn render_valid_recipients(tools: &[Json]) -> String {
    let mut s = String::from("Use the appropriate recipient for each message:\n\n");
    s.push_str("- \"self\": private reasoning and tool planning.\n");
    s.push_str("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    let mut recipients = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    if !tools.is_empty() {
        let mut names: Vec<String> = Vec::new();
        let mut first = false;
        for tool in tools {
            if tool.get("type").as_str() == Some("namespace") {
                names.push(format!("{}.*", tool.get("name").as_str().unwrap_or("")));
            } else if !first {
                let f = if matches!(tool.get("function"), Json::Obj(_)) { tool.get("function") } else { tool };
                let name = f.get("name").as_str().unwrap_or("");
                first = true;
                names.push(format!("[func_name] (e.g., {name})"));
            }
        }
        names.sort();
        names.dedup();
        for n in &names { recipients.push(format!("\"{}\"", escape_header(n))); }
        s.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".into());
    s.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n");
    s.push_str(&format!("\n# Valid recipients: {}.", recipients.join(", ")));
    s
}

fn render_atem(name: &str, args: &Json) -> String {
    let mut s = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", escape_attr(name));
    if let Json::Obj(o) = args {
        for (k, v) in o {
            s += &format!("<atem:parameter name=\"{}\">", escape_attr(k));
            match v {
                Json::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
                Json::Null => s.push_str("null"),
                Json::Arr(_) | Json::Obj(_) => s.push_str(&escape(&v.dump())),
                Json::Str(x) => s.push_str(&escape(x)),
                Json::Num(_) => s.push_str(&escape(&v.dump())),
            }
            s += "</atem:parameter>\n";
        }
    }
    s += "</atem:invoke>\n</atem:function_calls>";
    s
}

fn effort_value(effort: &str) -> Result<(&'static str, u32)> {
    Ok(match effort {
        "low" => ("low", 8),
        "medium" => ("medium", 32),
        "high" => ("high", 256),
        "xhigh" | "max" => ("xhigh", 512),
        other => bail!("Unsupported reasoning_effort: {other}. Expected one of: low, medium, high, xhigh."),
    })
}

/// Render the GGUF's Muse Glimmer chat template (no generation-only `think` toggling beyond the effort level).
pub fn render(msgs: &[Msg], tools: &[Json], effort: &str) -> String {
    let (_, effort_n) = effort_value(effort).unwrap_or(("xhigh", 512));
    let mut s = String::from(BOS);
    let first_sys = msgs.first().is_some_and(|m| m.role == "system" || m.role == "developer");
    let instructions = if first_sys {
        let c = render_content(&msgs[0].content, msgs[0].images.len());
        c.replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH")
    } else { String::new() };
    let rest = if first_sys { &msgs[1..] } else { msgs };
    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
        format!("Current date: {}.", today()),
    ];
    if !instructions.is_empty() { parts.push(instructions.clone()); }
    if !tools.is_empty() { parts.push(render_tool_defs(tools).trim().to_string()); }
    if !instructions.to_lowercase().contains("reasoning strength:") {
        parts.push(format!("Reasoning strength: {effort_n}."));
    }
    parts.push(render_valid_recipients(tools));
    s += START; s += "system"; s += MESSAGE;
    s += &parts.join("\n\n");
    s += EOT;

    let mut tool_names: std::collections::VecDeque<String> = Default::default();
    for (i, m) in rest.iter().enumerate() {
        let next_same = rest.get(i + 1).is_some_and(|n| n.role == m.role);
        let end_token = if next_same { EOM } else { EOT };
        match m.role.as_str() {
            "system" | "developer" => {
                s += START; s += &m.role; s += MESSAGE;
                s += &render_content(&m.content, m.images.len());
                s += EOT;
            }
            "user" => {
                s += START; s += "user"; s += MESSAGE;
                s += &render_content(&m.content, m.images.len());
                s += EOT;
            }
            "tool" => {
                let name = tool_names.pop_front().unwrap_or_else(|| "tool".into());
                s += START; s += "tool "; s += &escape_header(&name); s += MESSAGE;
                s += &format!("<tool_output name=\"{}\">\n", escape_attr(&name));
                s += &render_content(&m.content, m.images.len());
                s += "\n</tool_output>"; s += EOT;
            }
            "assistant" => {
                let reasoning = m.reasoning.as_deref().unwrap_or("");
                let body = render_content(&m.content, m.images.len());
                if !reasoning.is_empty() {
                    s += START; s += "assistant to=self"; s += MESSAGE;
                    s += &escape(reasoning); s += EOM;
                }
                if !m.calls.is_empty() {
                    if !body.is_empty() {
                        s += START; s += "assistant to=commentary"; s += MESSAGE;
                        s += &body; s += EOM;
                    }
                    for (ci, c) in m.calls.iter().enumerate() {
                        s += START; s += "assistant to="; s += &escape_header(&c.name); s += MESSAGE;
                        s += &render_atem(&c.name, &c.args);
                        s += if ci + 1 == m.calls.len() { end_token } else { EOM };
                        tool_names.push_back(c.name.clone());
                    }
                } else if !body.is_empty() || reasoning.is_empty() {
                    s += START; s += "assistant to=user"; s += MESSAGE;
                    s += &body; s += EOT;
                }
            }
            _ => {}
        }
    }
    s += START; s += "assistant";
    s
}

/// Reasoning effort for a request/CLI flag. Muse's levels are low/medium/high/xhigh; `none` maps to low.
pub fn effort_for(think: Option<bool>, requested: Option<&str>) -> &'static str {
    let e = requested.map(str::trim).filter(|s| !s.is_empty());
    match e {
        Some("low") | Some("minimal") | Some("none") | Some("off") => "low",
        Some("medium") => "medium",
        Some("high") => "high",
        Some("xhigh") | Some("max") => "xhigh",
        Some(other) => other.parse::<f32>().map_or("xhigh", |n| if n < 0.2 { "low" } else if n < 0.5 { "medium" } else if n < 0.8 { "high" } else { "xhigh" }),
        None => match think {
            Some(false) => "low",
            _ => "xhigh",
        },
    }
}

/// Expand `<|patch|>` image markers into `<|image_start|>`, projector rows and `<|image_end|>`, prepending BOS when absent.
pub fn prompt_seq<'a>(
    tok: &Tokenizer,
    text: &str,
    images: Option<(&[(usize, usize)], &'a [Vec<Vec<f32>>])>,
) -> Result<Vec<(u32, Option<&'a [f32]>)>> {
    let (grids, embs) = images.unwrap_or((&[], &[]));
    let parts: Vec<&str> = text.split(PATCH).collect();
    let n_mark = parts.len().saturating_sub(1);
    if n_mark == 0 && !grids.is_empty() {
        // No marker in the text: images go in front.
        let text2 = format!("{}{}", PATCH.repeat(grids.len()), text);
        return prompt_seq(tok, &text2, Some((grids, embs)));
    }
    ensure!(n_mark == grids.len(), "prompt has {n_mark} image placeholder(s) for {} image(s)", grids.len());
    ensure!(embs.len() == grids.len(), "image count mismatch");
    let img_start = tok.token_id(IMAGE_START).context("tokenizer has no <image_start|>")?;
    let img_end = tok.token_id(IMAGE_END).context("tokenizer has no <image_end|>")?;
    let soft = tok.token_id(PATCH).or_else(|| tok.token_id(IMAGE_START)).context("tokenizer has no <patch>")?;
    let mut seq: Vec<(u32, Option<&'a [f32]>)> = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            seq.push((img_start, None));
            let (nx, ny) = grids[i - 1];
            let rows = &embs[i - 1];
            ensure!(rows.len() == nx * ny, "image {}: {} rows for {nx}x{ny} tokens", i - 1, rows.len());
            for r in rows { seq.push((soft, Some(r.as_slice()))); }
            seq.push((img_end, None));
        }
        if !part.is_empty() {
            for id in tok.encode(part)? { seq.push((id, None)); }
        }
    }
    let bos = tok.token_id(BOS).unwrap_or(200000);
    if seq.first().map(|x| x.0) != Some(bos) { seq.insert(0, (bos, None)); }
    Ok(seq)
}

/// Token count of the prompt `prompt_seq` would build, without allocating projector-row buffers.
pub fn count_prompt_tokens(tok: &Tokenizer, text: &str, grids: &[(usize, usize)]) -> Result<usize> {
    let parts: Vec<&str> = text.split(PATCH).collect();
    let n_mark = parts.len().saturating_sub(1);
    if n_mark == 0 && !grids.is_empty() {
        return count_prompt_tokens(tok, &format!("{}{}", PATCH.repeat(grids.len()), text), grids);
    }
    ensure!(n_mark == grids.len(), "prompt has {n_mark} image placeholder(s) for {} image(s)", grids.len());
    let img_start = tok.token_id(IMAGE_START).context("tokenizer has no <image_start|>")?;
    let img_end = tok.token_id(IMAGE_END).context("tokenizer has no <image_end|>")?;
    let soft = tok.token_id(PATCH).unwrap_or(img_start);
    let bos = tok.token_id(BOS).unwrap_or(200000);
    let mut ids: Vec<u32> = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            ids.push(img_start);
            let (nx, ny) = grids[i - 1];
            ensure!(nx > 0 && ny > 0, "image {} has an empty grid", i - 1);
            ids.extend(std::iter::repeat_n(soft, nx * ny));
            ids.push(img_end);
        }
        if !part.is_empty() { ids.extend(tok.encode(part)?); }
    }
    if ids.first() != Some(&bos) { ids.insert(0, bos); }
    Ok(ids.len())
}

fn raw_prompt_with_images(prompt: &str, n_images: usize) -> String {
    if n_images == 0 { return prompt.to_string(); }
    if prompt.contains(PATCH) { return prompt.to_string(); }
    if prompt.contains(IMAGE_MARK) { return prompt.replace(IMAGE_MARK, PATCH); }
    if prompt.contains("<image>") { return prompt.replace("<image>", PATCH); }
    format!("{}{}", PATCH.repeat(n_images), prompt)
}

// ---------------------------------------------------------------------------------------------------------------
// Reply parsing
// ---------------------------------------------------------------------------------------------------------------

#[derive(Debug, Default, Clone)]
pub struct ParsedReply {
    pub reasoning: String,
    pub content: String,
    pub calls: Vec<(String, Json)>,
}

fn unescape_xml(s: &str) -> String {
    s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&amp;", "&")
}

fn parse_atem_calls(body: &str, fallback: &str) -> Vec<(String, Json)> {
    let mut calls = Vec::new();
    let mut rest = body;
    while let Some(p) = rest.find("<atem:invoke") {
        let after = &rest[p + "<atem:invoke".len()..];
        let Some(eq) = after.find("name=\"") else { rest = after; continue };
        let name_start = eq + 6;
        let Some(endq) = after[name_start..].find('"') else { break };
        let mut name = unescape_xml(&after[name_start..name_start + endq]);
        if name.is_empty() { name = fallback.to_string(); }
        let Some(gt) = after[name_start + endq..].find('>') else { break };
        let body_start = name_start + endq + gt + 1;
        let (inner, after_invoke) = match after[body_start..].find("</atem:invoke>") {
            Some(e) => (&after[body_start..body_start + e], &after[body_start + e + "</atem:invoke>".len()..]),
            None => (&after[body_start..], ""),
        };
        let mut args: Vec<(String, Json)> = Vec::new();
        let mut r = inner;
        while let Some(pp) = r.find("<atem:parameter") {
            let a = &r[pp + "<atem:parameter".len()..];
            let Some(peq) = a.find("name=\"") else { r = a; continue };
            let ns = peq + 6;
            let Some(neq) = a[ns..].find('"') else { break };
            let key = unescape_xml(&a[ns..ns + neq]);
            let Some(pgt) = a[ns + neq..].find('>') else { break };
            let vstart = ns + neq + pgt + 1;
            let (val, next) = match a[vstart..].find("</atem:parameter>") {
                Some(e) => (&a[vstart..vstart + e], &a[vstart + e + "</atem:parameter>".len()..]),
                None => (&a[vstart..], ""),
            };
            let jv = match serde_json::from_str::<serde_json::Value>(val) {
                Ok(serde_json::Value::String(s)) => Json::Str(s),
                Ok(v) => serde_json::from_str::<Json>(&v.to_string()).unwrap_or_else(|_| Json::Str(val.to_string())),
                Err(_) => Json::Str(val.to_string()),
            };
            args.push((key, jv));
            r = next;
        }
        calls.push((name, Json::Obj(args)));
        rest = after_invoke;
    }
    calls
}

/// Parse a Muse Glimmer ATEM reply (`to=self` reasoning, `to=user`/`to=commentary` content, `to=<tool>` tool calls).
pub fn parse_reply(text: &str, tools_allowed: bool) -> ParsedReply {
    parse_segments(text, tools_allowed, true)
}

// A bare segment can still become reasoning when the next header arrives. A tool call
// can look like plain text until its closing tag. Only expose unambiguous text early.
fn parse_segments(text: &str, tools_allowed: bool, finished: bool) -> ParsedReply {
    let mut out = ParsedReply::default();
    let mut i = 0usize;
    while i < text.len() {
        let Some(rel) = text[i..].find(MESSAGE) else { break };
        let mpos = i + rel;
        let header = &text[i..mpos];
        let recip = if let Some(rp) = header.rfind(" to=") {
            &header[rp + 4..]
        } else if let Some(rest) = header.trim_start().strip_prefix("to=") {
            // The first header can start with to= and no leading space.
            rest
        } else {
            // A header with no recipient (bare <|start|>assistant or assistant) is a final reply to the user,
            // as in llama.cpp where " to=user" is optional.
            let h = header.trim();
            let h = h.strip_prefix(START).map_or(h, str::trim);
            if !(h.is_empty() || h == "assistant") { i = mpos + MESSAGE.len(); continue }
            // Only the last segment of a turn is the final reply; an earlier bare segment is reasoning.
            if text[mpos + MESSAGE.len()..].contains(MESSAGE) { "self" } else if finished { "user" } else { break }
        };
        let recip_raw = recip.trim();
        // Tolerate a stray retained <start|assistant prefix before the recipient.
        let recip = recip_raw.rsplit_once(START).map_or(recip_raw, |x| x.1);
        let recip = recip.strip_prefix("assistant").map_or(recip, str::trim);
        let recip = recip.trim();
        let start = mpos + MESSAGE.len();
        let mut end = text.len();
        let mut next_i = text.len();
        for (tag, _) in [(EOM, 0), (EOT, 0), (START, 0)] {
            if let Some(p) = text[start..].find(tag) {
                let abs = start + p;
                if abs < end { end = abs; next_i = abs + tag.len(); }
            }
        }
        let body = &text[start..end];
        match recip {
            "self" => out.reasoning.push_str(body),
            "user" | "commentary" => out.content.push_str(body),
            _ if tools_allowed && !finished && end == text.len() => break,
            other => {
                let calls = parse_atem_calls(body, other);
                if !calls.is_empty() {
                    if tools_allowed { out.calls.extend(calls); }
                    else { out.content.push_str(body); }
                } else if !body.is_empty() {
                    out.content.push_str(body);
                }
            }
        }
        i = next_i;
    }
    out
}

// Keep any suffix that could complete a marker on the next token.
fn stable_prefix<'a>(s: &'a str, markers: impl IntoIterator<Item = &'a str>) -> &'a str {
    let mut end = s.len();
    for marker in markers {
        for (i, _) in marker.char_indices().skip(1) {
            if s.ends_with(&marker[..i]) { end = end.min(s.len() - i); }
        }
    }
    &s[..end]
}

#[derive(Default)]
struct StreamReply {
    raw: String,
    reasoning: usize,
    content: usize,
}

impl StreamReply {
    fn push(&mut self, piece: &str, tools: bool, stops: &[String], mut send: impl FnMut(bool, &str) -> bool) -> bool {
        self.raw.push_str(piece);
        let text = stable_prefix(&self.raw, [START, EOM, EOT, MESSAGE]);
        let parsed = parse_segments(text, tools, false);
        for (reasoning, body, sent) in [(true, parsed.reasoning, &mut self.reasoning), (false, parsed.content, &mut self.content)] {
            let end = stops.iter().filter_map(|s| body.find(s)).min().unwrap_or(body.len());
            let ready = stable_prefix(&body[..end], stops.iter().map(String::as_str));
            if let Some(delta) = ready.get(*sent..) && !delta.is_empty() {
                if !send(reasoning, delta) { return false; }
                *sent = ready.len();
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------------------------------------------

// Count the anchor in the block size. Grow only on a full match and back off
// when most proposals were wasted. Keep the decision local to this response.
fn next_block(block: usize, accepted: usize, max: usize) -> (usize, usize) {
    // A miss even at one proposal costs a full draft pass. Decode four
    // tokens directly before probing with one proposal again.
    if accepted + 1 == block {
        ((block * 2).min(max), 0)
    } else if block == 2 {
        (2, 4)
    } else if accepted < block / 2 {
        // Fall back to a single four-row GPU launch after a wide miss.
        (if block > 4 { 4 } else { 2 }, 0)
    } else {
        (block, 0)
    }
}

fn decode_tokens(
    v: &mut impl room::Feed,
    tok: &Tokenizer,
    lim: &mut Option<crate::grammar::Constraint>,
    mut logits: Vec<f32>,
    n: usize,
    drafts: &mut (usize, usize),
    mut piece: impl FnMut(&str) -> bool,
) -> (Vec<u32>, bool) {
    let eos = tok.eos_ids();
    let spec_on = lim.is_none() && std::env::var("STRATA_MUSE_SPEC").or_else(|_| std::env::var("STRATA_SPEC")).ok().as_deref() != Some("0");
    let fixed = std::env::var("STRATA_DFLASH_BLOCK").ok().and_then(|v| v.parse::<usize>().ok());
    let max_block = v.block().map_or(2, |b| b.max(2));
    let mut block = fixed.unwrap_or(4).clamp(2, max_block);
    let mut pause = 0usize;
    let has_drafter = v.block().is_some() && spec_on;
    v.start(has_drafter);
    let (mut out, mut shown) = (Vec::new(), 0usize);
    let mut emit = |out: &[u32], shown: &mut usize| -> bool {
        tok.next_piece(out, shown).unwrap_or_default().is_none_or(|s| piece(&s))
    };
    while out.len() < n {
        let next = crate::grammar::greedy(lim, &mut logits);
        if eos.contains(&next) { return (out, true); }
        out.push(next);
        if !emit(&out, &mut shown) { break; }
        if out.len() >= n { break; }
        let rem = n - out.len();
        // While it pauses the target features are kept. The next draft commits them in a single batch.
        let k = if !has_drafter || pause > 0 { 0 } else { rem.min(block - 1) };
        pause = pause.saturating_sub(1);
        let (drafted, accepted, next_logits) = v.feed(next, if rem >= 2 { k } else { 0 }, &eos);
        logits = next_logits;
        if drafted == 0 { continue; }
        if fixed.is_none() && drafted == block - 1 {
            (block, pause) = next_block(block, accepted.len(), max_block);
        }
        drafts.0 += drafted;
        drafts.1 += accepted.len();
        for t in accepted {
            out.push(t);
            if !emit(&out, &mut shown) { return (out, false); }
            if out.len() >= n { return (out, false); }
        }
    }
    (out, false)
}

fn show(s: &str) -> bool {
    print!("{s}");
    std::io::stdout().flush().is_ok()
}

// ---------------------------------------------------------------------------------------------------------------
// generate / chat / serve
// ---------------------------------------------------------------------------------------------------------------

pub fn generate(
    g: &Gguf,
    prompt: &str,
    n: usize,
    images: Option<(&[(usize, usize)], &[Vec<Vec<f32>>])>,
    draft_model: Option<&Path>,
) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = forward::MuseModel::new(g)?;
    let mut df = draft_model.map(dflash::MuseDFlash::open).transpose()?;
    if let Some(d) = &df { m.set_capture_layers(d.target_layers.clone()); }
    let max_ctx = m.cfg.n_ctx;
    let imgs = images.unwrap_or((&[], &[]));
    let text = raw_prompt_with_images(prompt, imgs.0.len());
    let seq = prompt_seq(&tok, &text, (!imgs.0.is_empty()).then_some(imgs))?;
    ensure!(!seq.is_empty() && seq.len() < max_ctx, "{}", crate::serve::too_long(seq.len(), max_ctx));
    let logits = m.prefill_seq_with(&seq, |m| {
        if let Some(d) = df.as_mut() { let feats = m.take_pending_feats(); d.commit_ctx(&feats); }
    });
    let mut drafts = (0, 0);
    let mut no_lim = None;
    decode_tokens(&mut room::Alone { m: &mut m, df: df.as_mut() }, &tok, &mut no_lim, logits, n.min(max_ctx - seq.len()), &mut drafts, show);
    println!();
    Ok(())
}

pub fn chat(
    g: &Gguf,
    system: Option<String>,
    n: usize,
    think: bool,
    images: Option<(&[(usize, usize)], &[Vec<Vec<f32>>])>,
    draft_model: Option<&Path>,
) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = forward::MuseModel::new(g)?;
    let mut df = draft_model.map(dflash::MuseDFlash::open).transpose()?;
    if let Some(d) = &df { m.set_capture_layers(d.target_layers.clone()); }
    let max_ctx = m.cfg.n_ctx;
    let effort = effort_for(Some(think), None);
    let stdin = std::io::stdin();
    let mut history: Vec<Msg> = system.into_iter().map(|s| Msg::new("system", &s)).collect();
    let imgs = images.unwrap_or((&[], &[]));
    let mut images_placed = false;
    loop {
        print!("{}", crate::term::prompt());
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 { break; }
        let line = line.trim_end();
        if line.is_empty() { continue; }
        let mut msg = Msg::new("user", line);
        if !images_placed && !imgs.0.is_empty() {
            msg.content = format!("{}{}", IMAGE_MARK.repeat(imgs.0.len()), line);
            msg.images = vec![String::new(); imgs.0.len()];
            images_placed = true;
        }
        history.push(msg);
        let text = render(&history, &[], effort);
        let seq = prompt_seq(&tok, &text, (!imgs.0.is_empty()).then_some(imgs))?;
        if seq.len() >= max_ctx {
            println!("context is full ({max_ctx} tokens); restart the chat");
            break;
        }
        let ids: Vec<u32> = seq.iter().map(|x| x.0).collect();
        let keep = if imgs.0.is_empty() {
            let k = m.reuse_prefix(&ids, df.is_none());
            if k == 0 && let Some(d) = df.as_mut() { d.reset(); }
            k
        } else if !m.toks.is_empty() && m.toks.len() < ids.len() && ids.starts_with(&m.toks) {
            m.toks.len()
        } else {
            m.reset();
            if let Some(d) = df.as_mut() { d.reset(); }
            0
        };
        let logits = m.prefill_seq_with(&seq[keep..], |m| {
            if let Some(d) = df.as_mut() { let feats = m.take_pending_feats(); d.commit_ctx(&feats); }
        });
        let mut drafts = (0, 0);
        let mut no_lim = None;
        let (out, _) = decode_tokens(&mut room::Alone { m: &mut m, df: df.as_mut() }, &tok, &mut no_lim, logits, n.min(max_ctx - seq.len()), &mut drafts, |_| true);
        let raw = tok.decode(&out).unwrap_or_default();
        let parsed = parse_reply(&raw, false);
        let shown = if parsed.content.is_empty() { parsed.reasoning.trim() } else { parsed.content.trim() };
        println!("{shown}");
        let mut assist = Msg::new("assistant", parsed.content.trim());
        assist.reasoning = (!parsed.reasoning.is_empty()).then_some(parsed.reasoning.trim().to_string());
        history.push(assist);
    }
    Ok(())
}

/// The chat of `rustingstrata serve`, and how many requests it answers at once (`parallel`, at most two). Earlier conversations wait in up
/// to `cache_ram` bytes of host memory.
#[allow(clippy::too_many_arguments)]
pub fn serve<'a>(
    g: &'a Gguf,
    tok: &'a Tokenizer,
    name: &'a str,
    mmproj: Option<std::path::PathBuf>,
    draft_model: Option<std::path::PathBuf>,
    think_default: bool,
    cache_ram: usize,
    parallel: usize,
) -> Result<(crate::serve::Shared<'a>, usize)> {
    use serde_json::json;
    gpu_defaults();
    let mut m = forward::MuseModel::new(g)?;
    let mut df = draft_model.as_deref().map(dflash::MuseDFlash::open).transpose()?;
    if let Some(d) = &df { m.set_capture_layers(d.target_layers.clone()); }
    let seats = if parallel > 1 && m.open_second() { 2 } else { 1 };
    if parallel > seats {
        if seats == 2 { crate::say!("muse-glimmer answers at most two requests at once: --parallel counts as 2"); }
        else { crate::say!("warning: muse-glimmer answers two requests at once only with the whole model on the GPU and VRAM for a second K/V cache: --parallel is ignored"); }
    }
    crate::serve::warm_up(tok, |ids| { m.prefill(ids); m.reset(); if let Some(d) = df.as_mut() { d.reset(); } })?;
    let projector = mmproj.as_deref().map(crate::vision::VisionProjector::open).transpose()?;
    if let Some(p) = &projector { crate::vision::validate_projection(p.cfg(), m.cfg.n_embd)?; }
    let max_ctx = m.cfg.n_ctx;
    let user = tok.encode(&format!("{START}user{MESSAGE}")).unwrap_or_default();
    let has_projector = projector.is_some();
    let count = std::sync::atomic::AtomicU64::new(0);
    let room = room::Room::new(m, df, projector, seats, cache_ram);
    Ok((std::sync::Arc::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
        let req_n = count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let id = format!("chatcmpl-{req_n}");
        let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let (mut grids, mut embs) = (vec![], vec![]);
        for msg in &q.messages {
            for src in &msg.images {
                ensure!(has_projector, "this server has no --mmproj");
                let img = crate::vision::load_image(src)?;
                let (feats, nx, ny) = crate::vision::encode_image(room.lock().projector.as_ref().unwrap(), &img)?;
                grids.push((nx, ny));
                embs.push(feats);
            }
        }
        let has_images = !grids.is_empty();
        let effort = effort_for(Some(q.think.unwrap_or(think_default)), q.reasoning_effort.as_deref());
        let text = render(&q.messages, &q.tools, effort);
        let seq = prompt_seq(tok, &text, has_images.then_some((&grids[..], &embs[..])))?;
        let ids: Vec<u32> = seq.iter().map(|x| x.0).collect();
        ensure!(!ids.is_empty(), "cannot encode prompt");
        ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
        let mut lim = crate::grammar::Constraint::new(q, tok)?;
        if q.stream && !q.head_sent { let _ = write!(c, "{}", crate::serve::sse_head(c)); }
        let (mut chair, keep_seq, logits, t, prefill_s) = crate::serve::read_prompt(c, q, name, ids.len(), || -> Result<_> {
            let (chair, mut f) = room.take_seat(&ids, q.owner)?;
            let t = std::time::Instant::now();
            q.taken.set(Some(t));
            let keep = if has_images { f.begin_bare(chair.i); 0 } else { f.begin(chair.i, &ids, q.owner) };
            crate::term::reused(keep);
            let keeps = f.lot.room > 0 && !has_images;
            let start = ids.windows(user.len().max(1)).rposition(|w| w == user);
            let mark = if keeps { f.m.mark_at(keep, start, ids.len()) } else { None };
            let mut at = keep;
            let logits = loop {
                let n = f.piece(chair.i, ids.len() - at);
                let g = &mut *f;
                let flush = |m: &mut forward::MuseModel<'a>| m.feed_drafter(&mut g.df);
                if at + n == ids.len() { break g.m.prefill_marked(&seq[at..], mark, flush); }
                g.m.read_on(&seq[at..at + n], mark, flush);
                crate::serve::check_prefill()?;
                at += n;
                f = room.pause(f, chair.i);
            };
            if keeps { f.m.prompt_read(); }
            f.reply(chair.i);
            drop(f);
            Ok((chair, keep, logits, t, t.elapsed().as_secs_f64()))
        })?;
        let n = q.max_tokens.unwrap_or(usize::MAX).min(max_ctx - ids.len());
        let mut drafts = (0, 0);
        let mut alive = std::time::Instant::now();
        let chunk = |delta: serde_json::Value, fin: Option<&str>| json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": name, "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]});
        let tools_allowed = q.tool_calls && !q.tools.is_empty();
        if q.stream {
            let _ = write!(c, "data: {}\n\n", chunk(json!({"role": "assistant", "content": ""}), None));
        }
        let mut stream = StreamReply::default();
        let (out, stopped) = decode_tokens(&mut chair, tok, &mut lim, logits, n, &mut drafts, |piece| {
            if !q.stream { return true; }
            stream.push(piece, tools_allowed, &q.stop, |reasoning, delta| {
                let body = if reasoning { json!({"reasoning_content": delta}) } else { json!({"content": delta}) };
                alive = std::time::Instant::now();
                write!(c, "data: {}\n\n", chunk(body, None)).is_ok()
            }) && crate::serve::held(c, &mut alive)
        });
        // The next request can have the seat while this one writes the rest.
        drop(chair);
        let raw = tok.decode(&out).unwrap_or_default();
        let mut parsed = parse_reply(&raw, tools_allowed);
        let mut stop_hit = stopped;
        for s in &q.stop {
            let cut = |v: &mut String| {
                if let Some(p) = v.find(s.as_str()) { v.truncate(p); true } else { false }
            };
            if cut(&mut parsed.content) | cut(&mut parsed.reasoning) { stop_hit = true; }
        }
        let call_items: Vec<(String, &str, String)> = parsed.calls.iter().map(|(f, a)| (crate::serve::call_id(), f.as_str(), a.tool_args())).collect();
        let done = if !call_items.is_empty() { "tool_calls" } else if stop_hit { "stop" } else { "length" };
        let draft_info = (drafts.0 > 0).then(|| ("DFlash", drafts.0, drafts.1));
        let d = crate::serve::Done { prompt: ids.len(), cached: keep_seq, completion: out.len(), prefill_s, finish: done, drafts: draft_info };
        let timings = d.timings(t);
        let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(), "prompt_tokens_details": {"cached_tokens": keep_seq}});
        if q.stream {
            if let Some(rest) = parsed.reasoning.get(stream.reasoning..) && !rest.is_empty() {
                let _ = write!(c, "data: {}\n\n", chunk(json!({"reasoning_content": rest}), None));
            }
            if let Some(rest) = parsed.content.get(stream.content..) && !rest.is_empty() {
                let _ = write!(c, "data: {}\n\n", chunk(json!({"content": rest}), None));
            }
            // Match Qwen4's two-step OpenAI streaming tool_calls format: header with empty arguments, then arguments delta.
            for (k, (cid, f, args)) in call_items.iter().enumerate() {
                let head = json!({"index": k, "id": cid, "type": "function", "function": {"name": f, "arguments": ""}});
                let _ = write!(c, "data: {}\n\n", chunk(json!({"tool_calls": [head]}), None));
                if !args.is_empty() {
                    let body = json!({"index": k, "function": {"arguments": args}});
                    let _ = write!(c, "data: {}\n\n", chunk(json!({"tool_calls": [body]}), None));
                }
            }
            let mut last = chunk(json!({}), Some(done));
            last["usage"] = usage.clone();
            last["timings"] = timings;
            let _ = write!(c, "data: {last}\n\ndata: [DONE]\n\n");
        } else {
            let mut message = json!({"role": "assistant", "content": if !call_items.is_empty() && parsed.content.is_empty() { serde_json::Value::Null } else { json!(parsed.content) }});
            if !parsed.reasoning.is_empty() { message["reasoning_content"] = parsed.reasoning.into(); }
            if !call_items.is_empty() {
                let calls: Vec<_> = call_items.iter().map(|(cid, f, args)| json!({"id": cid, "type": "function", "function": {"name": f, "arguments": args}})).collect();
                message["tool_calls"] = calls.into();
            }
            let b = json!({"id": id, "object": "chat.completion", "created": created, "model": name, "choices": [{"index": 0, "message": message, "finish_reason": done}], "usage": usage, "timings": timings});
            crate::serve::send(c, "200 OK", "application/json", &b.to_string());
        }
        Ok(d)
    }), seats))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_sends_explicit_text_before_eos_without_leaking_tags_or_stops() {
        let mut stream = StreamReply::default();
        let mut got = [String::new(), String::new()];
        for ch in " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>café STOP hidden".chars() {
            assert!(stream.push(&ch.to_string(), true, &["STOP".into()], |r, text| {
                got[r as usize].push_str(text);
                true
            }));
        }
        assert_eq!(got, ["café ", "plan"]);
        assert_eq!(stream.content, "café ".len());
        assert_eq!(stream.reasoning, 4);
    }

    #[test]
    fn stream_holds_ambiguous_headers_and_tool_arguments() {
        let mut stream = StreamReply::default();
        assert!(stream.push("<|message|>private", true, &[], |_, _| panic!("ambiguous")));
        let mut got = String::new();
        assert!(stream.push("<|eom|>assistant to=write<|message|><atem:func", true, &[], |r, text| {
            assert!(r);
            got.push_str(text);
            true
        }));
        assert_eq!(got, "private");
        assert!(!StreamReply::default().push("to=user<|message|>hi", false, &[], |_, _| false));
    }

    #[test]
    fn muse_block_tracks_acceptance_within_drafter_limits() {
        let mut b = 4;
        for (accepted, expected) in [(3, 8), (7, 16), (15, 16), (11, 16), (3, 4),
                                     (1, 2), (0, 2), (1, 4), (2, 4)] {
            (b, _) = next_block(b, accepted, 16);
            assert_eq!(b, expected);
        }
        assert_eq!(next_block(4, 3, 6), (6, 0));
        assert_eq!(next_block(2, 1, 2), (2, 0));
        assert_eq!(next_block(2, 0, 16), (2, 4));
        assert_eq!(next_block(2, 1, 16), (4, 0));
    }

    #[test]
    fn renders_system_and_user_turns() {
        let p = render(&[Msg::new("user", "hi")], &[], "high");
        assert!(p.starts_with(BOS));
        assert!(p.contains("<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs"));
        assert!(p.contains("Reasoning strength: 256."));
        assert!(p.contains("# Valid recipients: \"self\", \"commentary\", \"user\"."));
        assert!(p.contains("<|start|>user<|message|>hi<|eot|>"));
        assert!(p.ends_with("<|start|>assistant"));
    }

    #[test]
    fn renders_image_marker_without_extra_newlines() {
        let m = Msg::new("user", &format!("look\n{IMAGE_MARK}\ncloser"));
        let p = render(&[m], &[], "low");
        assert!(p.contains(&format!("look{PATCH}closer")));
    }

    #[test]
    fn parses_reasoning_content_and_tool_call() {
        let raw = " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>hi<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "hi"));
        let raw = " to=write<|message|><atem:function_calls>\n<atem:invoke name=\"write\">\n<atem:parameter name=\"path\">a.txt</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let p = parse_reply(raw, true);
        assert_eq!(p.calls.len(), 1);
        assert_eq!(p.calls[0].0, "write");
    }

    #[test]
    fn parses_bare_assistant_final_reply_as_content() {
        let raw = " to=self<|message|>plan<|eom|><|start|>assistant<|message|>Sliding window attention is local.<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "Sliding window attention is local."));
        let raw = " to=self<|message|>plan<|eom|>assistant<|message|>hi<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "hi"));
        let p = parse_reply("<|message|>hi<|eot|>", false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("", "hi"));
        // A multi-turn reply can open with a bare <|message|> reasoning segment.
        let raw = "<|message|>plan<|eom|><|start|>assistant<|message|>Mistral 7B uses it.<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "Mistral 7B uses it."));
    }

    #[test]
    fn parses_unspaced_recipient_at_header_start() {
        let raw = r#"to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>checking<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>
<atem:invoke name="get_weather">
<atem:parameter name="city">Denver</atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|>"#;
        let p = parse_reply(raw, true);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "checking"));
        assert_eq!(p.calls.len(), 1);
        assert_eq!(p.calls[0].0, "get_weather");
        assert_eq!(p.calls[0].1.dump(), r#"{"city": "Denver"}"#);
    }

    #[test]
    fn keeps_existing_recipients_and_skips_unknown_bare_headers() {
        let raw = " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>hi<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "hi"));
        let raw = " to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>note<|eot|>";
        let p = parse_reply(raw, false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("plan", "note"));
        let p = parse_reply("<|start|>user<|message|>not a reply<|eot|>", false);
        assert_eq!((p.reasoning.as_str(), p.content.as_str()), ("", ""));
    }
}
