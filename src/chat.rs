//! Chat templates. Renders OpenAI-style messages and tools as llama.cpp's Jinja engine renders the model's
//! `tokenizer.chat_template`, and parses tool calls out of a reply. Two template families are covered, picked by
//! markers in the template text: Qwen3.6 (`<function=..>` XML calls) and Qwen3 2507 / Qwen3-Next (JSON calls).
//! `tests/serve.rs` checks the output byte for byte against llama-server's `/apply-template`.

use anyhow::{Context, bail};
use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};

/// A JSON value that keeps object key order. serde_json's `Map` sorts keys without its `preserve_order` feature,
/// and templates print tools and arguments in the client's order.
#[derive(Clone, Debug, PartialEq)]
pub enum Json { Null, Bool(bool), Num(serde_json::Number), Str(String), Arr(Vec<Json>), Obj(Vec<(String, Json)>) }

static NULL: Json = Json::Null;

impl Json {
    /// Field `k` of an object; null when missing or not an object.
    pub fn get(&self, k: &str) -> &Json {
        match self { Json::Obj(o) => o.iter().find(|(x, _)| x == k).map_or(&NULL, |x| &x.1), _ => &NULL }
    }
    pub fn as_str(&self) -> Option<&str> { if let Json::Str(s) = self { Some(s) } else { None } }
    /// Jinja's `tojson` as llama.cpp prints it: `", "` and `": "` separators, non-ASCII kept, floats as C `%g`.
    pub fn dump(&self) -> String {
        let mut s = String::new();
        self.write_json(&mut s, num);
        s
    }
    /// Reply arguments keep the parsed numbers at full precision, unlike the template's `%g`.
    pub(crate) fn tool_args(&self) -> String {
        let mut s = String::new();
        self.write_json(&mut s, ToString::to_string);
        s
    }
    fn write_json(&self, s: &mut String, number: fn(&serde_json::Number) -> String) {
        let key = |k: &str| serde_json::to_string(k).unwrap();
        match self {
            Json::Null => s.push_str("null"),
            Json::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
            Json::Num(n) => s.push_str(&number(n)),
            Json::Str(x) => s.push_str(&key(x)),
            Json::Arr(a) => {
                s.push('[');
                for (i, v) in a.iter().enumerate() {
                    if i > 0 { s.push_str(", "); }
                    v.write_json(s, number);
                }
                s.push(']');
            }
            Json::Obj(o) => {
                s.push('{');
                for (i, (k, v)) in o.iter().enumerate() {
                    if i > 0 { s.push_str(", "); }
                    s.push_str(&key(k));
                    s.push_str(": ");
                    v.write_json(s, number);
                }
                s.push('}');
            }
        }
    }
    /// A tool-call parameter value as the Qwen3.6 template prints it: lists and objects as JSON, other values
    /// through Jinja's `string` filter (Python spelling for booleans and null).
    pub(crate) fn param(&self) -> String {
        match self {
            Json::Str(s) => s.clone(),
            Json::Bool(b) => (if *b { "True" } else { "False" }).into(),
            Json::Null => "None".into(),
            Json::Num(n) => num(n),
            _ => self.dump(),
        }
    }
}

/// Number text: integers exact, floats like C's `%g` (6 significant digits), which is what llama.cpp prints.
fn num(n: &serde_json::Number) -> String {
    let Some(f) = n.as_f64().filter(|_| n.is_f64()) else { return n.to_string() };
    if f == 0.0 { return (if f.is_sign_negative() { "-0" } else { "0" }).into(); }
    let strip = |s: &str| if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s.to_string() };
    let e = format!("{f:.5e}");
    let (m, x) = e.split_once('e').unwrap();
    let x: i32 = x.parse().unwrap();
    if (-4..6).contains(&x) { strip(&format!("{f:.*}", (5 - x) as usize)) }
    else { format!("{}e{}{:02}", strip(m), if x < 0 { '-' } else { '+' }, x.abs()) }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Json, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Json;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { f.write_str("JSON") }
            fn visit_unit<E>(self) -> Result<Json, E> { Ok(Json::Null) }
            fn visit_bool<E>(self, b: bool) -> Result<Json, E> { Ok(Json::Bool(b)) }
            fn visit_i64<E>(self, n: i64) -> Result<Json, E> { Ok(Json::Num(n.into())) }
            fn visit_u64<E>(self, n: u64) -> Result<Json, E> { Ok(Json::Num(n.into())) }
            fn visit_f64<E: serde::de::Error>(self, f: f64) -> Result<Json, E> {
                serde_json::Number::from_f64(f).map(Json::Num).ok_or_else(|| E::custom("bad number"))
            }
            fn visit_str<E>(self, s: &str) -> Result<Json, E> { Ok(Json::Str(s.into())) }
            fn visit_string<E>(self, s: String) -> Result<Json, E> { Ok(Json::Str(s)) }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Json, A::Error> {
                let mut v = Vec::new();
                while let Some(x) = a.next_element()? { v.push(x); }
                Ok(Json::Arr(v))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Json, A::Error> {
                let mut v: Vec<(String, Json)> = Vec::new();
                // Key positions, so a body with many keys parses in linear time.
                let mut at = std::collections::HashMap::<String, usize>::new();
                while let Some((k, x)) = a.next_entry::<String, Json>()? {
                    // A repeated key keeps its first place and its last value, as in nlohmann's ordered_json.
                    match at.get(&k) { Some(&i) => v[i].1 = x, None => { at.insert(k.clone(), v.len()); v.push((k, x)) } }
                }
                Ok(Json::Obj(v))
            }
        }
        d.deserialize_any(V)
    }
}

/// Where an image part of a chat message goes in its text. Not `<image>`, which a message can hold as plain text (a
/// client's history keeps it after dropping the image): only the image parts make this mark.
pub const IMAGE_MARK: &str = "\u{FFFC}";

/// Prefix of an entry of `Msg::images` that is a video (a `video_url` / `input_video` part), as llama.cpp's server
/// takes it. The rest is a `data:` or `http(s)` URL, like an image's. One mark stands for the whole video.
pub const VIDEO_TAG: &str = "video\u{1}";

/// The source of a video entry of `Msg::images`; `None` for an image.
pub fn video_source(entry: &str) -> Option<&str> { entry.strip_prefix(VIDEO_TAG) }

/// The URL of a `video_url` / `input_video` part. llama.cpp also takes raw base64 in `input_video.data`: it becomes a
/// data URL here, so a plain path never reaches a file read.
fn video_entry(p: &Json, key: &str) -> Option<String> {
    let v = p.get(key);
    let data = v.get("data").as_str().unwrap_or("");
    let url = if data.is_empty() { v.get("url").as_str().or_else(|| v.as_str()).unwrap_or("") } else { data };
    if url.is_empty() { return None; }
    let raw_b64 = !data.is_empty() && !["data:", "http://", "https://"].iter().any(|s| url.starts_with(s))
        && url.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/' | b'=' | b'\n' | b'\r'));
    Some(if raw_b64 { format!("{VIDEO_TAG}data:video/mp4;base64,{}", url.replace(['\n', '\r'], "")) } else { format!("{VIDEO_TAG}{url}") })
}

/// The image mark of `prompt`: `IMAGE_MARK` when chat messages made it, else `<image>` (a prompt typed with `--image`).
pub fn image_mark(prompt: &str) -> &'static str { if prompt.contains(IMAGE_MARK) { IMAGE_MARK } else { "<image>" } }

/// One chat message. `content` is already text (content parts joined with newlines, as llama.cpp does), with one
/// `IMAGE_MARK` per image in `images`. `texts` holds the text parts one by one when the content was a list of parts,
/// for a template that joins them its own way.
#[derive(Clone, Debug, PartialEq)]
pub struct Msg { pub role: String, pub content: String, pub reasoning: Option<String>, pub calls: Vec<Call>, pub images: Vec<String>, pub texts: Option<Vec<String>> }

/// A tool call in an assistant message; `args` is the parsed arguments object.
#[derive(Clone, Debug, PartialEq)]
pub struct Call { pub name: String, pub args: Json }

impl Msg {
    pub fn new(role: &str, content: &str) -> Msg { Msg { role: role.into(), content: content.into(), reasoning: None, calls: vec![], images: vec![], texts: None } }

    /// `content` for a template that puts nothing between an image and its text: without the line breaks that joined
    /// the parts there. Line breaks between two text parts stay, and so do typed ones and a content that was a string.
    fn content_tight(&self) -> std::borrow::Cow<'_, str> {
        if self.texts.is_none() || !self.content.contains(IMAGE_MARK) { return self.content.as_str().into(); }
        let runs: Vec<&str> = self.content.split(IMAGE_MARK).collect();
        runs.iter().enumerate().map(|(i, run)| {
            let run = if i > 0 { run.strip_prefix('\n').unwrap_or(run) } else { run };
            if i + 1 < runs.len() { run.strip_suffix('\n').unwrap_or(run) } else { run }
        }).collect::<Vec<_>>().join(IMAGE_MARK).into()
    }

    /// Parses one OpenAI message. Roles are limited to the ones the templates know, because the role goes into the
    /// prompt verbatim. OpenAI's `developer` role means `system` and is read as one (#136).
    pub fn from_json(m: &Json) -> anyhow::Result<Msg> {
        let role = m.get("role").as_str().context("message without role")?;
        let role = if role == "developer" { "system" } else { role };
        if !["system", "user", "assistant", "tool"].contains(&role) { bail!("unknown role {role:?}"); }
        let mut images = vec![];
        let texts = match m.get("content") {
            Json::Arr(parts) => Some(parts.iter().filter(|p| p.get("type").as_str() == Some("text")).map(|p| p.get("text").as_str().unwrap_or("").to_string()).collect()),
            _ => None,
        };
        let content = match m.get("content") {
            Json::Str(s) => s.clone(),
            Json::Arr(parts) => {
                let mut text = String::new();
                let mut first = true;
                for p in parts {
                    let piece = match p.get("type").as_str().unwrap_or("") {
                        "text" => p.get("text").as_str().unwrap_or("").to_string(),
                        "input_audio" => {
                            let audio = p.get("input_audio");
                            if audio.get("format").as_str() != Some("wav") { bail!("input_audio requires format wav"); }
                            let data = audio.get("data").as_str().filter(|s| !s.is_empty()).context("missing input_audio.data")?;
                            images.push(format!("data:audio/wav;base64,{data}"));
                            IMAGE_MARK.to_string()
                        }
                        "image_url" => {
                            let u = p.get("image_url");
                            let url = u.get("url").as_str().or_else(|| u.as_str()).unwrap_or("");
                            if url.is_empty() { continue; }
                            images.push(url.to_string());
                            IMAGE_MARK.to_string()
                        }
                        "video_url" | "input_video" => {
                            let key = p.get("type").as_str().unwrap_or("");
                            let Some(entry) = video_entry(p, key) else { continue };
                            images.push(entry);
                            IMAGE_MARK.to_string()
                        }
                        "image" => {
                            let src = p.get("source");
                            let url = src.get("url").as_str().map(str::to_owned).or_else(|| {
                                (src.get("type").as_str() == Some("base64")).then(|| {
                                    format!("data:{};base64,{}", src.get("media_type").as_str().unwrap_or("image/png"), src.get("data").as_str().unwrap_or(""))
                                })
                            });
                            let Some(url) = url.filter(|u| !u.is_empty() && !u.ends_with(";base64,")) else { continue };
                            images.push(url);
                            IMAGE_MARK.to_string()
                        }
                        _ => continue,
                    };
                    if !first { text.push('\n'); }
                    text.push_str(&piece);
                    first = false;
                }
                text
            }
            Json::Null if role == "assistant" => String::new(),
            Json::Null => bail!("{role} message without content"),
            _ => bail!("bad content"),
        };
        // Messages come from the network: a plain path would make the server read a local file.
        if let Some(u) = images.iter().map(|u| video_source(u).unwrap_or(u)).find(|u| !["data:", "http://", "https://"].iter().any(|p| u.starts_with(p))) {
            bail!("image source {u:?} is not a data: or http(s) URL");
        }
        let calls = match m.get("tool_calls") {
            Json::Null => vec![],
            Json::Arr(a) if role == "assistant" => a.iter().map(|c| {
                let f = c.get("function");
                let name = f.get("name").as_str().context("tool call without function name")?.to_string();
                // llama.cpp parses string arguments, so both families print them as JSON.
                let args = match f.get("arguments") {
                    Json::Str(s) => serde_json::from_str(s).context("tool call arguments are not valid JSON")?,
                    Json::Null => bail!("tool call without arguments"),
                    a => a.clone(),
                };
                Ok(Call { name, args })
            }).collect::<anyhow::Result<_>>()?,
            _ => bail!("tool_calls must be an array on an assistant message"),
        };
        Ok(Msg { role: role.into(), content, reasoning: m.get("reasoning_content").as_str().or_else(|| m.get("reasoning").as_str()).map(Into::into), calls, images, texts })
    }
}

/// A tool as llama.cpp hands it to the template: the type, then the function's name, description and parameters,
/// nothing else.
pub fn tool_def(t: &Json) -> anyhow::Result<Json> {
    if !matches!(t.get("type"), Json::Null) && t.get("type").as_str() != Some("function") { bail!("tool type must be \"function\""); }
    let f = t.get("function");
    let name = f.get("name").as_str().context("tool without function name")?;
    let or = |v: &Json, d: Json| if matches!(v, Json::Null) { d } else { v.clone() };
    Ok(Json::Obj(vec![("type".into(), Json::Str("function".into())), ("function".into(), Json::Obj(vec![
        ("name".into(), Json::Str(name.into())),
        ("description".into(), or(f.get("description"), Json::Str(String::new()))),
        ("parameters".into(), or(f.get("parameters"), Json::Obj(vec![]))),
    ]))]))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Template {
    /// Qwen3.6: `<function=name><parameter=key>` calls, contents trimmed, an empty think block when thinking is off.
    Xml,
    /// Qwen3 2507 and Qwen3-Next: `{"name": .., "arguments": ..}` calls. `reasoning` (2507) puts the turns after the
    /// last user query in a think block; `hybrid` (Qwen3, which has `enable_thinking`) closes an empty think block
    /// when thinking is off.
    Json { reasoning: bool, hybrid: bool },
    /// Mellum Instruct uses JSON calls and strips past reasoning from assistant text.
    MellumInstruct,
    /// DeepSeek-V4.1: `<｜User｜>`/`<｜Assistant｜>` turns, think mode with a reasoning-effort line. Plain chat only;
    // ponytail: no DSML tool calls, add when serving DeepSeek tools matters.
    Ds,
    /// Recursive Flint: `<|system|>`/`<|user|>`/`<|assistant|>`/`<|observation|>` turns and compact
    /// `<tool_call>name<arg_key>..</arg_key><arg_value>..</arg_value></tool_call>` calls.
    Flint,
    /// MiniCPM5 uses a BOS token and `<function name="...">` calls with named `<param>` elements.
    MiniCpm5,
    /// Qwen4: a system turn with `Reasoning effort is set to xhigh|high|low|off.` (and the tools) before every
    /// conversation, an always-present `<think>..</think>` in each assistant turn, `<function=name>` calls as in
    /// Qwen3.6. `effort` is a request's `reasoning_effort` (see `with_effort`); without one, think on renders high.
    // ponytail: tool results print in message order; the template re-sorts them by tool_call_id (Msg keeps no ids).
    // Clients send results in call order, so add ids to Msg only if one does not.
    Qwen4 { effort: Option<&'static str> },
}

const XML_RULES: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
const JSON_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const JSON_TAIL: &str = "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n";
const TAG: &str = "<tool_call>";
const MINICPM5_CALL: &str = "<function name=\"";

const DS_TOOLS_HEAD: &str = "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n";
const DS_TOOLS_TAIL: &str = "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
const DS_CALLS: &str = "<｜DSML｜ calls>";

/// DeepSeek-V4.1 (Unsloth template): tool results merge into the user turn, the tools go after the system text
/// (a new empty system message when there is none), and tools anywhere keep the reasoning of earlier turns.
// ponytail: tool results print in message order; the template re-sorts them by tool_call_id (Msg keeps no ids).
fn render_ds(msgs: &[Msg], tools: &[Json], think: bool, preserve: bool, generate: bool) -> String {
    enum It<'a> { Sys(&'a str), User(Vec<String>, bool), Asst(&'a Msg) }
    let mut items: Vec<It> = vec![];
    if !tools.is_empty() && msgs.first().is_none_or(|m| m.role != "system") { items.push(It::Sys("")); }
    for m in msgs {
        match m.role.as_str() {
            "tool" => {
                let p = format!("<tool_result>{}</tool_result>", m.content);
                match items.last_mut() { Some(It::User(v, _)) => v.push(p), _ => items.push(It::User(vec![p], false)) }
            }
            "user" => match items.last_mut() {
                Some(It::User(v, real)) => { v.push(m.content.clone()); *real = true }
                _ => items.push(It::User(vec![m.content.clone()], true)),
            },
            "assistant" => items.push(It::Asst(m)),
            "system" => items.push(It::Sys(&m.content)),
            _ => {}
        }
    }
    let last_user = items.iter().rposition(|x| matches!(x, It::User(_, true)) || matches!(x, It::Sys(_))).filter(|&i| i > 0 || matches!(items[0], It::User(..))).map_or(-1, |i| i as i64);
    let keep_all = preserve || !tools.is_empty();
    let mut s = String::from("<｜begin▁of▁sentence｜>");
    for (i, it) in items.iter().enumerate() {
        if i == 0 {
            if think || matches!(it, It::Sys(_)) { s += "<｜System｜>"; }
            if think { s += "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"; }
        }
        match it {
            It::Sys(c) => {
                if i > 0 { s += "<｜System｜>"; }
                s += c;
                if i == 0 && !tools.is_empty() {
                    s += "\n\n";
                    s += DS_TOOLS_HEAD;
                    s += &tools.iter().map(|t| t.get("function").dump()).collect::<Vec<_>>().join("\n");
                    s += DS_TOOLS_TAIL;
                }
            }
            It::User(v, _) => { s += "<｜User｜>"; s += &v.join("\n\n"); }
            It::Asst(m) => {
                let (r, c) = split_think(m, &m.content);
                if think && (keep_all || i as i64 > last_user) { s += r; s += "</think>"; }
                s += c;
                if !m.calls.is_empty() {
                    let inv: Vec<String> = m.calls.iter().map(|call| {
                        let params: Vec<String> = match &call.args {
                            Json::Obj(o) => o.iter().map(|(k, v)| format!("<｜DSML｜ parameter name=\"{k}\" string=\"{}\">{}</｜DSML｜ parameter>",
                                v.as_str().is_some(), v.as_str().map_or_else(|| v.dump(), String::from))).collect(),
                            _ => vec![],
                        };
                        format!("<｜DSML｜ invoke name=\"{}\">\n{}\n</｜DSML｜ invoke>", call.name, params.join("\n"))
                    }).collect();
                    s += &format!("\n\n{DS_CALLS}\n{}\n</｜DSML｜ calls>", inv.join("\n"));
                }
                s += "<｜end▁of▁sentence｜>";
            }
        }
        let last = i + 1 == items.len();
        if (last || matches!(items[i + 1], It::Asst(_))) && (matches!(it, It::User(..)) || (matches!(it, It::Sys(_)) && i > 0)) && (generate || !last) {
            s += "<｜Assistant｜>";
            s += if think && (keep_all || i as i64 >= last_user) { "<think>" } else { "</think>" };
        }
    }
    s
}

/// Qwen4's chat template (the GGUF's `tokenizer.chat_template`): see `Template::Qwen4`.
fn render_qwen4(msgs: &[Msg], tools: &[Json], effort: Option<&str>, think: bool, preserve: bool, generate: bool) -> String {
    let effort = effort.unwrap_or(if think { "high" } else { "off" });
    let think = effort != "off";
    let mut s = format!("<|im_start|>system\nReasoning effort is set to {effort}.");
    if !tools.is_empty() {
        s += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for t in tools { s += &t.dump(); s += "\n"; }
        s += "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    s += "<|im_end|>\n";
    let last_user = if preserve { None } else { msgs.iter().rposition(|m| m.role == "user") };
    for (i, m) in msgs.iter().enumerate() {
        match m.role.as_str() {
            "system" | "user" => s += &format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content_tight()),
            "assistant" => {
                let (r, c) = split_think(m, &m.content);
                let r = if last_user.is_some_and(|u| i < u) { "" } else { r.trim() };
                s += &format!("<|im_start|>assistant\n<think>{r}</think>{}", c.trim());
                for call in &m.calls {
                    s += &format!("<tool_call>\n<function={}>\n", call.name);
                    if let Json::Obj(o) = &call.args {
                        for (k, v) in o { s += &format!("<parameter={k}>\n{}\n</parameter>\n", v.as_str().map_or_else(|| v.dump(), String::from)); }
                    }
                    s += "</function>\n</tool_call>";
                }
                s += "<|im_end|>\n";
            }
            "tool" => s += &format!("<|im_start|>tool\n{}\n<|im_end|>\n", m.content_tight()),
            _ => {}
        }
    }
    if generate { s += if think { "<|im_start|>assistant\n<think>" } else { "<|im_start|>assistant\n<think></think>" }; }
    s
}

/// Recursive Flint: escape the template's own markers in user text and drop NULs and think tags.
fn flint_text(s: &str) -> String {
    let mut t = s.replace('\0', "").replace(" thinking", "").replace("</think>", "");
    for m in ["<|begin_of_text|>", "<|end_of_text|>", "<|system|>", "<|developer|>", "<|user|>", "<|assistant|>", "<|observation|>"] {
        t = t.replace(m, &m.replace('<', "&lt;").replace('>', "&gt;"));
    }
    t
}

/// The tool block Flint puts in a system turn before the first non-system message.
fn flint_preamble(tools: &[Json]) -> String {
    let mut s = String::from("<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
    for t in tools {
        s += &t.dump();
    }
    s += "</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>";
    s
}

/// Flint's chat template: turn markers with no trailing newline, `<tool_call>` calls and an always-on think block.
fn render_flint(msgs: &[Msg], tools: &[Json], generate: bool) -> String {
    let preamble = flint_preamble(tools);
    let mut pending = !tools.is_empty();
    let mut s = String::new();
    for m in msgs {
        if pending && m.role != "system" {
            s += &preamble;
            pending = false;
        }
        match m.role.as_str() {
            "system" => { s += "<|system|>"; s += &flint_text(&m.content); }
            "developer" => { s += "<|developer|>"; s += &flint_text(&m.content); }
            "user" => { s += "<|user|>"; s += &flint_text(&m.content); }
            "assistant" => {
                s += "<|assistant|>";
                let (r, c) = split_think(m, &m.content);
                let reasoning = m.reasoning.as_deref().unwrap_or(r);
                if !reasoning.is_empty() { s += " thinking"; s += reasoning; s += "</think>"; }
                s += c;
                for call in &m.calls {
                    s += "<tool_call>";
                    s += &call.name;
                    if let Json::Obj(o) = &call.args {
                        for (k, v) in o {
                            s += "<arg_key>";
                            s += k;
                            s += "</arg_key><arg_value>";
                            match v { Json::Str(x) => s += x, _ => s += &v.dump() }
                            s += "</arg_value>";
                        }
                    }
                    s += "</tool_call>";
                }
            }
            "tool" => { s += "<|observation|><tool_response>"; s += &flint_text(&m.content); s += "</tool_response>"; }
            _ => {}
        }
    }
    if pending { s += &preamble; }
    if generate { s += "<|assistant|>"; }
    s
}

/// One `<arg_value>` as JSON text. Values that parse as JSON keep their type; anything else is a string.
fn flint_arg(raw: &str) -> String {
    serde_json::from_str::<serde_json::Value>(raw).map_or_else(|_| serde_json::to_string(raw).unwrap(), |v| v.to_string())
}

/// Whether `name` is a plausible unquoted tool/function name (non-empty, no whitespace or angle-bracket markup).
pub(crate) fn valid_tool_name(name: &str) -> bool {
    !name.is_empty() && !name.chars().any(|c| c.is_whitespace() || matches!(c, '<' | '>'))
}

/// Run `parse(from)` after skipping any leading think block delimited by `open`/`close`.
///
/// `parse` receives the byte offset `from` in `text` to begin scanning from, and returns
/// `Some((call_start, call_end, value))` where `call_start..call_end` is the byte span of
/// the parsed call block(s).
///
/// - When `text` starts with `open` (ignoring leading whitespace unless `open` itself starts
///   with whitespace, as in Flint's `" thinking"`), requires a matching `close` and runs
///   `parse` only after that first `close` so unclosed thinking never fires tool calls and a
///   later `close` inside a tool argument never hides the calls.
/// - Otherwise, when `close` appears in `text`, first tries `parse(0)` and accepts it only
///   when `close` lies strictly inside `call_start..call_end` (literal text inside a tool
///   argument rather than a think-block terminator, preserving earlier calls when later calls
///   follow); otherwise runs `parse` after that first `close` (covering prompt-opened think
///   blocks that omit `open`).
pub fn parse_after_think<T>(
    text: &str,
    open: &str,
    close: &str,
    mut parse: impl FnMut(usize) -> Option<(usize, usize, T)>,
) -> Option<T> {
    let open_match = if let Some(after) = text.strip_prefix(open) {
        Some((open.len(), after))
    } else if !open.starts_with(char::is_whitespace) {
        let trimmed = text.trim_start();
        trimmed.strip_prefix(open).map(|after| (text.len() - trimmed.len() + open.len(), after))
    } else {
        None
    };
    if let Some((after_open_pos, after_open)) = open_match {
        let close_rel = after_open.find(close)?;
        let from = after_open_pos + close_rel + close.len();
        return parse(from).map(|(_, _, v)| v);
    }
    if let Some(close_pos) = text.find(close) {
        if let Some((_, _, v)) = parse(0)
            .filter(|&(start, end, _)| start < close_pos && close_pos + close.len() <= end)
        {
            return Some(v);
        }
        let from = close_pos + close.len();
        return parse(from).map(|(_, _, v)| v);
    }
    parse(0).map(|(_, _, v)| v)
}

/// Flint reply calls: `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call>`.
fn flint_calls(text: &str) -> Option<(String, Vec<(String, String)>)> {
    parse_after_think(text, " thinking", "</think>", |from| {
        let start = from + text[from..].find(TAG)?;
        let mut rest = &text[start..];
        let mut calls = Vec::new();
        let mut end = start;
        loop {
            rest = rest.trim_start();
            if rest.is_empty() { break; }
            let (body, tail) = rest.strip_prefix(TAG)?.split_once("</tool_call>")?;
            end = text.len() - tail.len();
            rest = tail;
            let at = body.find("<arg_key>").unwrap_or(body.len());
            let name = body[..at].trim();
            if !valid_tool_name(name) { return None; }
            let mut args = String::from("{");
            let mut b = &body[at..];
            let mut first = true;
            while let Some(x) = b.strip_prefix("<arg_key>") {
                let (k, x) = x.split_once("</arg_key>")?;
                let x = x.strip_prefix("<arg_value>")?;
                let (v, x) = x.split_once("</arg_value>")?;
                b = x;
                if !first { args.push(','); }
                first = false;
                args += &serde_json::to_string(k.trim()).ok()?;
                args.push(':');
                args += &flint_arg(v);
            }
            if !b.trim().is_empty() { return None; }
            args.push('}');
            calls.push((name.to_string(), args));
        }
        (!calls.is_empty()).then(|| (start, end, (text[..start].trim_end().to_string(), calls)))
    })
}

/// Index of the last user turn that is not a tool response (the templates' `last_query_index`).
fn last_query(msgs: &[Msg], trim: bool) -> usize {
    msgs.iter().rposition(|m| {
        let c = if trim { m.content.trim() } else { &m.content };
        m.role == "user" && !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>"))
    }).unwrap_or(msgs.len().saturating_sub(1))
}

/// Reasoning and answer of an assistant turn: `reasoning_content` when given, else the `<think>` part of `c`.
fn split_think<'a>(m: &'a Msg, c: &'a str) -> (&'a str, &'a str) {
    if let Some(r) = &m.reasoning { return (r, c); }
    if !c.contains("</think>") { return ("", c); }
    let r = c.split("</think>").next().unwrap().trim_end_matches('\n').rsplit("<think>").next().unwrap();
    (r.trim_start_matches('\n'), c.rsplit("</think>").next().unwrap().trim_start_matches('\n'))
}

/// One native MiniCPM5 call. JSON-encode compound arguments to keep them intact in the conversation history.
fn minicpm5_call(call: &Call) -> String {
    let mut s = format!("<function name=\"{}\">", call.name);
    if let Json::Obj(args) = &call.args {
        for (key, val) in args {
            let value = val.param();
            s += &format!("<param name=\"{key}\">");
            if value.contains(['<', '&', '\n']) || value.contains("]]>") {
                s += "<![CDATA["; s += &value.replace("]]>", "]]]]><![CDATA[>"); s += "]]>";
            } else { s += &value; }
            s += "</param>";
        }
    }
    s += "</function>";
    s
}

/// Replace each separator with its call; retain text on both sides and append any remaining calls.
fn minicpm5_content(content: &str, calls: &[Call]) -> String {
    if calls.is_empty() { return content.to_string(); }
    let mut parts = content.split("<tool_sep>");
    let mut out = parts.next().unwrap_or("").to_string();
    let mut remaining = calls.iter();
    for part in parts {
        if let Some(call) = remaining.next() { out += &minicpm5_call(call); }
        out += part;
    }
    for call in remaining {
        if !out.is_empty() { out.push('\n'); }
        out += &minicpm5_call(call);
    }
    out
}

/// MiniCPM5's official template includes BOS and renders tool calls without a `<tool_call>` wrapper.
fn render_minicpm5(msgs: &[Msg], tools: &[Json], think: bool, generate: bool) -> String {
    const HEAD: &str = "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
    const TAIL: &str = "\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";
    let mut s = String::from("<s>"); // Chat tokenization uses encode(), which does not add BOS.
    let first_sys = msgs.first().filter(|m| m.role == "system").map(|m| m.content.as_str());
    if !tools.is_empty() {
        let mut defs = HEAD.to_string();
        for tool in tools { defs.push('\n'); defs += &tool.dump(); }
        defs += TAIL;
        let system = match first_sys {
            Some(text) if text.contains("<tool_def_sep>") => text.replace("<tool_def_sep>", &defs),
            Some(text) => format!("{text}\n\n{defs}"),
            None => defs,
        };
        s += &format!("<|im_start|>system\n{system}<|im_end|>\n");
    } else if let Some(text) = first_sys {
        s += &format!("<|im_start|>system\n{text}<|im_end|>\n");
    }
    for (i, m) in msgs.iter().enumerate() {
        match m.role.as_str() {
            "system" if i == 0 => {},
            "system" | "user" => s += &format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content),
            "assistant" => {
                let (reasoning, content) = split_think(m, &m.content);
                let has_think_tags = content.contains("<think>") || content.contains("</think>");
                let content = minicpm5_content(content, &m.calls);
                s += "<|im_start|>assistant\n";
                if !reasoning.is_empty() {
                    s += &format!("<think>\n{}\n</think>\n\n{}", reasoning.trim_matches('\n'), content.trim_start_matches('\n'));
                } else if !has_think_tags {
                    s += "<think>\n\n</think>\n\n";
                    s += content.trim_start_matches('\n');
                } else { s += &content; }
                s += "<|im_end|>\n";
            }
            "tool" => {
                if i == 0 || msgs[i - 1].role != "tool" { s += "<|im_start|>user"; }
                s += &format!("\n<tool_response>\n{}\n</tool_response>", m.content);
                if i + 1 == msgs.len() || msgs[i + 1].role != "tool" { s += "<|im_end|>\n"; }
            }
            _ => {},
        }
    }
    if generate { s += if think { "<|im_start|>assistant\n<think>\n" } else { "<|im_start|>assistant\n<think>\n\n</think>\n\n" }; }
    s
}

fn parse_minicpm5_call<'a>(text: &'a str, tools: &[Json]) -> Option<((String, String), &'a str)> {
    let (name, mut rest) = text.strip_prefix(MINICPM5_CALL)?.split_once("\">")?;
    if name.is_empty() || name.contains(['<', '>', '"', '\r', '\n']) { return None; }
    let props = tools.iter().map(|t| t.get("function")).find(|f| f.get("name").as_str() == Some(name))
        .map_or(&NULL, |f| f.get("parameters").get("properties"));
    let mut args = Vec::new();
    loop {
        rest = rest.trim_start();
        if let Some(after) = rest.strip_prefix("</function>") {
            return Some(((name.to_string(), Json::Obj(args).tool_args()), after));
        }
        let (key, raw) = rest.strip_prefix("<param name=\"")?.split_once("\">")?;
        if key.is_empty() || key.contains(['<', '>', '"', '\r', '\n']) { return None; }
        let prop = props.get(key);
        let (parsed, after) = if raw.starts_with("<![CDATA[") {
            let mut value = String::new();
            let mut tail = raw;
            while let Some(cdata) = tail.strip_prefix("<![CDATA[") {
                let (part, after) = cdata.split_once("]]>")?;
                value.push_str(part);
                tail = after;
            }
            let parsed = if prop.get("type").as_str() == Some("string") {
                Json::Str(value)
            } else {
                xml_value(&value, prop)
            };
            (parsed, tail.trim_start().strip_prefix("</param>")?)
        } else {
            let (value, after) = raw.split_once("</param>")?;
            if value.contains("<param name=\"") || value.contains("</function>") { return None; }
            (xml_value(value, prop), after)
        };
        args.push((key.to_string(), parsed));
        rest = after;
    }
}

fn minicpm5_calls(text: &str, tools: &[Json], finished_only: bool) -> Option<(String, Vec<(String, String)>)> {
    // A leading reasoning block may contain examples of the tool syntax.
    let from = if text.trim_start().starts_with("<think>") {
        text.find("</think>")? + "</think>".len()
    } else {
        0
    };
    let mut content = text[..from].to_owned();
    let mut rest = &text[from..];
    let mut calls = Vec::new();
    while let Some(start) = rest.find(MINICPM5_CALL) {
        content.push_str(&rest[..start]);
        match parse_minicpm5_call(&rest[start..], tools) {
            Some((call, after)) => {
                calls.push(call);
                rest = after;
            }
            None if finished_only => {
                rest = "";
                break;
            }
            None => return None,
        }
    }
    content.push_str(rest);
    // The prefix may already have been sent in a stream. Preserve all text outside the tool markup.
    (!calls.is_empty()).then_some((content, calls))
}

impl Template {
    /// The family of a GGUF's `tokenizer.chat_template`. Files without one get Qwen3.6's format.
    pub fn detect(src: Option<&str>) -> Template {
        match src {
            // Qwen4 GGUFs in the wild contain equivalent templates with different
            // Jinja variable names (`reasoning` or `think_completion`). Match the
            // stable protocol markers rather than one source-template expression.
            Some(s) if s.contains("Reasoning effort is set to") && s.contains("<think>") && s.contains("content") => Template::Qwen4 { effort: None },
            Some(s) if s.contains("<tool_sep>") && s.contains("Tool usage guidelines:") && s.contains("<function name=") => Template::MiniCpm5,
            Some(s) if s.contains("｜DSML｜") => Template::Ds,
            Some(s) if s.contains("<|observation|>") && s.contains("<|begin_of_text|>") => Template::Flint,
            Some(s) if s.contains("macro normalize_content(") && s.contains("content.split('</think>')") && s.contains("<|im_start|>assistant") => Template::MellumInstruct,
            Some(s) if !s.contains("<function=") && s.contains(TAG) => Template::Json { reasoning: s.contains("reasoning_content"), hybrid: s.contains("enable_thinking") },
            _ => Template::Xml,
        }
    }

    /// Whether forced `--thinking-budget` close uses newlines (`\n</think>\n\n`, e.g. Qwen3.6) vs bare `</think>`
    /// (Qwen4 renders `<think>{r.trim()}</think>{c.trim()}` with no newlines around `</think>`).
    pub fn think_close_newlines(&self) -> bool { !matches!(self, Template::Qwen4 { .. }) }

    /// The prompt for `msgs` and `tools` (from `tool_def`). `generate` adds the assistant header the reply follows;
    /// `think` false closes the think block at once where the template has one. `preserve` prints the think block of
    /// every earlier reply, not only of those after the last user turn (Qwen3.6's `preserve_thinking`), so a new user
    /// turn leaves the text of the earlier ones as it was and their cached state can be reused.
    pub fn render(&self, msgs: &[Msg], tools: &[Json], think: bool, preserve: bool, generate: bool) -> String {
        let mut s = String::new();
        let tool_end = |s: &mut String, i: usize| {
            if i + 1 == msgs.len() || msgs[i + 1].role != "tool" { *s += "<|im_end|>\n"; }
        };
        match *self {
            Template::MiniCpm5 => s += &render_minicpm5(msgs, tools, think, generate),
            Template::Flint => s += &render_flint(msgs, tools, generate),
            Template::Ds => s += &render_ds(msgs, tools, think, preserve, generate),
            Template::Qwen4 { effort } => s += &render_qwen4(msgs, tools, effort, think, preserve, generate),
            Template::Xml => {
                // Every leading system message goes into the one system block (SillyTavern sends a card as many).
                let n_sys = msgs.iter().take_while(|m| m.role == "system").count();
                let sys = msgs[..n_sys].iter().map(|m| m.content.trim()).collect::<Vec<_>>().join("\n");
                if !tools.is_empty() {
                    s += "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
                    for t in tools { s += "\n"; s += &t.dump(); }
                    s += "\n</tools>";
                    s += XML_RULES;
                    if !sys.is_empty() { s += "\n\n"; s += &sys; }
                    s += "<|im_end|>\n";
                } else if !sys.is_empty() {
                    s += &format!("<|im_start|>system\n{sys}<|im_end|>\n");
                }
                let lq = last_query(msgs, true);
                for (i, m) in msgs.iter().enumerate().skip(n_sys) {
                    let c = m.content.trim();
                    match m.role.as_str() {
                        "user" => s += &format!("<|im_start|>user\n{c}<|im_end|>\n"),
                        "assistant" => {
                            let (r, c) = split_think(m, c);
                            if preserve || i > lq { s += &format!("<|im_start|>assistant\n<think>\n{}\n</think>\n\n{c}", r.trim()); }
                            else { s += &format!("<|im_start|>assistant\n{c}"); }
                            for (k, call) in m.calls.iter().enumerate() {
                                s += if k > 0 { "\n" } else if c.trim().is_empty() { "" } else { "\n\n" };
                                s += &format!("<tool_call>\n<function={}>\n", call.name);
                                if let Json::Obj(o) = &call.args {
                                    for (k, v) in o { s += &format!("<parameter={k}>\n{}\n</parameter>\n", v.param()); }
                                }
                                s += "</function>\n</tool_call>";
                            }
                            s += "<|im_end|>\n";
                        }
                        "tool" => {
                            if i > 0 && msgs[i - 1].role != "tool" { s += "<|im_start|>user"; }
                            s += &format!("\n<tool_response>\n{c}\n</tool_response>");
                            tool_end(&mut s, i);
                        }
                        // Qwen's own template refuses a later system message; dropping it lost text without a word (#143).
                        _ => s += &format!("<|im_start|>system\n{c}<|im_end|>\n"),
                    }
                }
                if generate { s += if think { "<|im_start|>assistant\n<think>\n" } else { "<|im_start|>assistant\n<think>\n\n</think>\n\n" }; }
            }
            Template::Json { .. } | Template::MellumInstruct => {
                let reasoning = matches!(self, Template::Json { reasoning: true, .. });
                let hybrid = matches!(self, Template::Json { hybrid: true, .. });
                let sys = msgs.first().filter(|m| m.role == "system").map(|m| m.content.as_str());
                if !tools.is_empty() {
                    s += "<|im_start|>system\n";
                    if let Some(c) = sys { s += c; s += "\n\n"; }
                    s += JSON_HEAD;
                    for t in tools { s += "\n"; s += &t.dump(); }
                    s += JSON_TAIL;
                } else if let Some(c) = sys {
                    s += &format!("<|im_start|>system\n{c}<|im_end|>\n");
                }
                let lq = last_query(msgs, false);
                for (i, m) in msgs.iter().enumerate() {
                    let c = m.content.as_str();
                    match m.role.as_str() {
                        "user" => s += &format!("<|im_start|>user\n{c}<|im_end|>\n"),
                        "system" if i > 0 => s += &format!("<|im_start|>system\n{c}<|im_end|>\n"),
                        "assistant" => {
                            let (r, c) = if reasoning { split_think(m, c) }
                                else if *self == Template::MellumInstruct {
                                    ("", c.rsplit_once("</think>").map_or(c, |(_, text)| text.trim_start_matches('\n')))
                                } else { ("", c) };
                            if reasoning && i > lq && (i + 1 == msgs.len() || !r.is_empty()) {
                                s += &format!("<|im_start|>assistant\n<think>\n{}\n</think>\n\n{}", r.trim_matches('\n'), c.trim_start_matches('\n'));
                            } else {
                                s += &format!("<|im_start|>assistant\n{c}");
                            }
                            for (k, call) in m.calls.iter().enumerate() {
                                if k > 0 || !c.is_empty() { s += "\n"; }
                                s += &format!("<tool_call>\n{{\"name\": \"{}\", \"arguments\": {}}}\n</tool_call>", call.name, call.args.dump());
                            }
                            s += "<|im_end|>\n";
                        }
                        "tool" => {
                            if i == 0 || msgs[i - 1].role != "tool" { s += "<|im_start|>user"; }
                            s += &format!("\n<tool_response>\n{c}\n</tool_response>");
                            tool_end(&mut s, i);
                        }
                        _ => {}
                    }
                }
                if generate { s += if hybrid && !think { "<|im_start|>assistant\n<think>\n\n</think>\n\n" } else { "<|im_start|>assistant\n" }; }
            }
        }
        s
    }

    /// The template a request renders with, and its thinking switch. Qwen4 takes the request's `reasoning_effort`:
    /// its own levels xhigh, high, low and off, and the OpenAI names clients send (max, medium, minimal, none) as the
    /// nearest of them. Where its jinja raises, a request still gets a reply: an unknown level is ignored, and
    /// thinking is off when either the level or `enable_thinking` (or a grammar) says so. Other templates are
    /// returned as they are.
    pub fn with_effort(self, effort: Option<&str>, think: Option<bool>) -> (Template, Option<bool>) {
        let Template::Qwen4 { .. } = self else { return (self, think) };
        let e = match effort.unwrap_or("") {
            "xhigh" | "max" => "xhigh",
            "high" | "medium" => "high",
            "low" | "minimal" => "low",
            "off" | "none" => "off",
            _ => return (self, think),
        };
        let e = if think == Some(false) { "off" } else { e };
        (Template::Qwen4 { effort: Some(e) }, Some(e != "off"))
    }

    /// The prompt that ends inside the last message when it is an assistant message without tool calls, so the
    /// model continues that reply (prefill, as llama.cpp's server and the Anthropic Messages API do). `None` when
    /// the last message is not one.
    pub fn render_open(&self, msgs: &[Msg], tools: &[Json], think: bool, preserve: bool) -> Option<String> {
        msgs.last().filter(|m| m.role == "assistant" && m.calls.is_empty())?;
        let s = self.render(msgs, tools, think, preserve, false);
        let end = match self { Template::Ds => "<｜end▁of▁sentence｜>", Template::Flint => "", _ => "<|im_end|>\n" };
        Some(s.strip_suffix(end).unwrap_or(&s).to_string())
    }

    /// `render` through the Jinja template `j` when there is one (Qwen4's effort level goes in as `reasoning_effort`).
    pub fn prompt(&self, j: Option<&Jinja>, msgs: &[Msg], tools: &[Json], think: bool, preserve: bool, generate: bool) -> anyhow::Result<String> {
        let effort = if let Template::Qwen4 { effort } = self { *effort } else { None };
        match j {
            // The Jinja template gets each content as one string, so Qwen4's goes in the way its template joins parts.
            Some(j) if matches!(self, Template::Qwen4 { .. }) && msgs.iter().any(|m| !m.images.is_empty()) => {
                let msgs: Vec<Msg> = msgs.iter().map(|m| Msg { content: m.content_tight().into_owned(), texts: None, ..m.clone() }).collect();
                j.render(&msgs, tools, think, preserve, effort, generate)
            }
            Some(j) => j.render(msgs, tools, think, preserve, effort, generate),
            None => Ok(self.render(msgs, tools, think, preserve, generate)),
        }
    }

    /// `render_open` through `j` when there is one: the whole chat is rendered and cut where the last message's
    /// content ends, so a thinking template writes its (closed) think block before the prefill as it does for a reply.
    pub fn prompt_open(&self, j: Option<&Jinja>, msgs: &[Msg], tools: &[Json], think: bool, preserve: bool) -> anyhow::Result<Option<String>> {
        let Some(j) = j else { return Ok(self.render_open(msgs, tools, think, preserve)) };
        let Some(last) = msgs.last().filter(|m| m.role == "assistant" && m.calls.is_empty()) else { return Ok(None) };
        // A mark after the content shows where it ends, even when the template trims or reshapes it.
        const MARK: &str = "\u{1}strata-prefill-end\u{1}";
        let mut marked = msgs.to_vec();
        marked.last_mut().unwrap().content = format!("{}{MARK}", last.content);
        let s = self.prompt(Some(j), &marked, tools, think, preserve, false)?;
        let end = s.rfind(MARK).ok_or_else(|| anyhow::anyhow!("the chat template drops the assistant prefill"))?;
        Ok(Some(s[..end].to_string()))
    }

    /// Prompt for generation, continuing the last assistant message when it is a prefill.
    pub fn generation_prompt(&self, j: Option<&Jinja>, msgs: &[Msg], tools: &[Json], think: bool, preserve: bool) -> anyhow::Result<(bool, String)> {
        match self.prompt_open(j, msgs, tools, think, preserve)? {
            Some(p) => Ok((true, p)),
            None => Ok((false, self.prompt(j, msgs, tools, think, preserve, true)?)),
        }
    }

    /// The text that starts a tool call in a reply.
    pub fn call_tag(&self) -> &'static str { match self { Template::Ds => DS_CALLS, Template::MiniCpm5 => MINICPM5_CALL, _ => TAG } }

    /// Tool calls in a reply: the visible text and the name and arguments (JSON text) of each call.
    /// None when the reply has no call or a call is malformed; the reply then goes out as plain text.
    // ponytail: a literal `<tool_call>` inside the thinking part makes the reply plain text; strip the think block
    // first if thinking with tools matters.
    pub fn parse_calls(&self, text: &str, tools: &[Json]) -> Option<(String, Vec<(String, String)>)> {
        if let Template::MiniCpm5 = self { return minicpm5_calls(text, tools, false); }
        if let Template::Ds = self { return ds_calls(text); }
        if let Template::Flint = self { return flint_calls(text); }
        if matches!(self, Template::Json { .. } | Template::MellumInstruct) { return parse_json_calls(text, false); }
        let start = text.find(TAG)?;
        let mut rest = &text[start..];
        let mut calls = Vec::new();
        loop {
            rest = rest.trim_start();
            if rest.is_empty() { break; }
            let inner;
            (inner, rest) = rest.strip_prefix(TAG)?.split_once("</tool_call>")?;
            calls.push(xml_call(inner, tools)?);
        }
        Some((text[..start].trim_end().to_string(), calls))
    }
    /// The calls of a reply that broke off inside a later call (max_tokens, a stop string) or went on past its
    /// calls: those up to the last `</tool_call>`, the rest dropped. `None` when no call finished.
    pub fn finished_calls(&self, text: &str, tools: &[Json]) -> Option<(String, Vec<(String, String)>)> {
        if let Template::MiniCpm5 = self { return minicpm5_calls(text, tools, true); }
        if matches!(self, Template::Ds | Template::Flint) { return None; }
        if matches!(self, Template::Json { .. } | Template::MellumInstruct) { return parse_json_calls(text, true); }
        let end = text.rfind("</tool_call>")? + "</tool_call>".len();
        self.parse_calls(&text[..end], tools)
    }
    /// The calls of a reply that is still being written, as (name, arguments) for a stream: the arguments of each are
    /// a prefix of what `parse_calls` gives for the finished reply. A finished call is whole; in the call still open
    /// (`<function=` form, for a tool the request names) a string parameter grows as it comes, another value is added
    /// when its `</parameter>` arrives. Other templates give finished calls only (DeepSeek and Flint none).
    // ponytail: rescans the whole reply each token (quadratic); fine for the size of a reply.
    pub fn partial_calls(&self, text: &str, tools: &[Json]) -> Vec<(String, String)> {
        if let Template::MiniCpm5 = self { return self.finished_calls(text, tools).map_or_else(Vec::new, |(_, calls)| calls); }
        let mut out = Vec::new();
        if matches!(self, Template::Ds | Template::Flint) { return out; }
        if matches!(self, Template::Json { .. } | Template::MellumInstruct) { return parse_json_calls(text, true).map_or(out, |(_, c)| c); }
        let Some(start) = text.find(TAG) else { return out };
        let mut rest = &text[start..];
        while let Some(r) = rest.trim_start().strip_prefix(TAG) {
            let Some((inner, after)) = r.split_once("</tool_call>") else {
                if let Some(c) = xml_partial(r, tools) { out.push(c); }
                break;
            };
            match xml_call(inner, tools) { Some(c) => out.push(c), None => break }
            rest = after;
        }
        out
    }
}

/// A Jinja chat template (`--chat-template FILE`, `--jinja`), rendered with the context llama.cpp gives it. The prompt
/// comes from it; tool calls and thinking still follow the family `Template` detected from the GGUF.
pub struct Jinja { env: minijinja::Environment<'static>, name: String, bos: String, eos: String, add_bos: bool }

impl Jinja {
    /// Compiles `src` (named `name` in errors) and renders a one-message chat with it, so that syntax and render
    /// errors show at load. `add_bos`: the model wants BOS first, which goes in front when the template has not
    /// printed it (llama.cpp adds it when tokenizing).
    pub fn new(name: &str, src: String, bos: &str, eos: &str, add_bos: bool) -> anyhow::Result<Jinja> {
        use minijinja::{Error, ErrorKind, Value, value::Kwargs};
        let mut env = minijinja::Environment::new();
        // HF transformers and llama.cpp render chat templates with both on.
        env.set_syntax(minijinja::syntax::SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build().unwrap());
        env.set_auto_escape_callback(|_| minijinja::AutoEscape::None);
        env.set_undefined_behavior(minijinja::UndefinedBehavior::Chainable);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        // llama.cpp prints none as nothing and booleans as Python does.
        env.set_formatter(|out, state, v| match py(v) {
            Some(s) => out.write_str(if v.is_none() { "" } else { s }).map_err(|_| Error::from(ErrorKind::WriteFailure)),
            None => minijinja::escape_formatter(out, state, v),
        });
        env.add_function("raise_exception", |msg: String| -> Result<Value, Error> { Err(Error::new(ErrorKind::InvalidOperation, msg)) });
        env.add_function("strftime_now", |fmt: String| strftime_now(&fmt));
        // ponytail: `indent` and the other json.dumps options are ignored; add when a template needs them.
        env.add_filter("tojson", |v: Value, _: Kwargs| to_json(&v).dump());
        env.add_filter("string", |v: Value| py(&v).map_or_else(|| v.to_string(), str::to_string));
        env.add_template_owned(name.to_string(), no_generation(&src)).map_err(|e| jinja_err(name, &e))?;
        let j = Jinja { env, name: name.into(), bos: bos.into(), eos: eos.into(), add_bos };
        j.render(&[Msg::new("user", "hi")], &[], true, false, None, true)?;
        Ok(j)
    }

    /// The prompt, with llama.cpp's context: `messages` (content as one string, image marks kept; `reasoning_content`
    /// and `tool_calls` when present), `tools` when there are any, `add_generation_prompt`, `bos_token`,
    /// `eos_token`, `enable_thinking`, `preserve_thinking` and `reasoning_effort` when given.
    pub fn render(&self, msgs: &[Msg], tools: &[Json], think: bool, preserve: bool, effort: Option<&str>, generate: bool) -> anyhow::Result<String> {
        let s = |x: &str| Json::Str(x.into());
        let msg = |m: &Msg| {
            let mut o = vec![("role".into(), s(&m.role)), ("content".into(), s(&m.content))];
            if let Some(r) = m.reasoning.as_deref().filter(|r| !r.is_empty()) { o.push(("reasoning_content".into(), s(r))); }
            if !m.calls.is_empty() {
                o.push(("tool_calls".into(), Json::Arr(m.calls.iter().map(|c| Json::Obj(vec![
                    ("type".into(), s("function")),
                    ("function".into(), Json::Obj(vec![("name".into(), s(&c.name)), ("arguments".into(), c.args.clone())])),
                ])).collect())));
            }
            Json::Obj(o)
        };
        let mut ctx = vec![
            ("messages".into(), Json::Arr(msgs.iter().map(msg).collect())),
            ("add_generation_prompt".into(), Json::Bool(generate)),
            ("bos_token".into(), s(&self.bos)),
            ("eos_token".into(), s(&self.eos)),
            ("enable_thinking".into(), Json::Bool(think)),
            ("preserve_thinking".into(), Json::Bool(preserve)),
        ];
        if !tools.is_empty() { ctx.push(("tools".into(), Json::Arr(tools.to_vec()))); }
        if let Some(e) = effort { ctx.push(("reasoning_effort".into(), s(e))); }
        let out = self.env.get_template(&self.name).and_then(|t| t.render(jinja_value(&Json::Obj(ctx)))).map_err(|e| jinja_err(&self.name, &e))?;
        Ok(if self.add_bos && !self.bos.is_empty() && !out.starts_with(&self.bos) { format!("{}{out}", self.bos) } else { out })
    }
}

/// `src` with HF's `{% generation %}` blocks (an assistant-token mask for training) made plain `if true` blocks, as
/// llama.cpp renders them; MiniJinja does not know the tag. Lines stay where they were.
fn no_generation(src: &str) -> String {
    let mut out = String::new();
    let mut rest = src;
    while let Some(i) = rest.find("{%") {
        let after = &rest[i + 2..];
        let body = after.trim_start_matches(['-', '+']).trim_start();
        out += &rest[..i + 2 + after.len() - body.len()];
        let word = |w: &str| body.strip_prefix(w).filter(|r| r.starts_with(|c: char| c.is_whitespace() || c == '-' || c == '%'));
        rest = if let Some(r) = word("endgeneration") { out += "endif"; r } else if let Some(r) = word("generation") { out += "if true"; r } else { body };
    }
    out + rest
}

/// One plain line for a template error: the file, the line and what went wrong.
fn jinja_err(name: &str, e: &minijinja::Error) -> anyhow::Error {
    let what = e.detail().map_or_else(|| e.kind().to_string(), str::to_string);
    match e.line() {
        Some(l) => anyhow::anyhow!("chat template {name} line {l}: {what}"),
        None => anyhow::anyhow!("chat template {name}: {what}"),
    }
}

/// Python's spelling of booleans and none, as the `string` filter gives them (printing gives booleans so too).
fn py(v: &minijinja::Value) -> Option<&'static str> {
    match v.kind() {
        minijinja::value::ValueKind::Bool => Some(if v.is_true() { "True" } else { "False" }),
        minijinja::value::ValueKind::None => Some("None"),
        _ => None,
    }
}

fn jinja_value(j: &Json) -> minijinja::Value {
    use minijinja::Value;
    match j {
        Json::Null => Value::from(()),
        Json::Bool(b) => Value::from(*b),
        Json::Num(n) => n.as_i64().map(Value::from).or_else(|| n.as_u64().map(Value::from)).unwrap_or_else(|| Value::from(n.as_f64().unwrap_or(0.0))),
        Json::Str(s) => Value::from(s.as_str()),
        Json::Arr(a) => a.iter().map(jinja_value).collect(),
        Json::Obj(o) => Value::from(o.iter().map(|(k, v)| (Value::from(k.as_str()), jinja_value(v))).collect::<indexmap::IndexMap<_, _>>()),
    }
}

/// A template value as `Json`, so `tojson` prints it as llama.cpp does (`Json::dump`).
fn to_json(v: &minijinja::Value) -> Json {
    use minijinja::value::ValueKind as K;
    let items = || v.try_iter().into_iter().flatten();
    match v.kind() {
        K::Undefined | K::None => Json::Null,
        K::Bool => Json::Bool(v.is_true()),
        K::Number => match v.as_i64().filter(|_| v.is_integer()) {
            Some(i) => Json::Num(i.into()),
            None => f64::try_from(v.clone()).ok().and_then(serde_json::Number::from_f64).map_or(Json::Null, Json::Num),
        },
        K::String => Json::Str(v.as_str().unwrap_or("").into()),
        K::Map => Json::Obj(items().map(|k| (k.as_str().map_or_else(|| k.to_string(), str::to_string), to_json(&v.get_item(&k).unwrap_or_default()))).collect()),
        K::Seq | K::Iterable => Json::Arr(items().map(|x| to_json(&x)).collect()),
        _ => Json::Str(v.to_string()),
    }
}

/// `strftime_now(fmt)` with `%Y %m %d %e %b %B %H %M %S %%`.
// ponytail: UTC, not local time as llama.cpp; add a time zone when a template's date matters.
fn strftime_now(fmt: &str) -> String {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()) as i64;
    let (days, secs) = (t.div_euclid(86400), t.rem_euclid(86400));
    // Civil date from days since 1970-01-01 (Howard Hinnant's days_from_civil, inverted).
    let z = days + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + (m <= 2) as i64;
    const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
    let month = MONTHS[(m - 1) as usize];
    let mut s = String::new();
    let mut it = fmt.chars();
    while let Some(c) = it.next() {
        if c != '%' { s.push(c); continue; }
        match it.next() {
            Some('Y') => s += &y.to_string(),
            Some('m') => s += &format!("{m:02}"),
            Some('d') => s += &format!("{d:02}"),
            Some('e') => s += &format!("{d:2}"),
            Some('b') => s += &month[..3],
            Some('B') => s += month,
            Some('H') => s += &format!("{:02}", secs / 3600),
            Some('M') => s += &format!("{:02}", secs / 60 % 60),
            Some('S') => s += &format!("{:02}", secs % 60),
            Some(x) => { s.push('%'); if x != '%' { s.push(x); } }
            None => s.push('%'),
        }
    }
    s
}

/// DeepSeek reply: a `<｜DSML｜ calls>` block of `invoke` items with `parameter name=".." string="true|false"`.
// ponytail: not run against the real model (the weights are deleted); the format is the template's own.
fn ds_calls(text: &str) -> Option<(String, Vec<(String, String)>)> { markup_calls(text, "｜DSML｜ ", "calls") }

/// A `<{p}{block}>` block of `<{p}invoke name="..">` items with `<{p}parameter name=".." string="true|false">`
/// (DeepSeek DSML, GigaChat 4 GCML). A parameter is a string when the model says so, else JSON (a string if it does
/// not parse). The reply's thinking part is skipped, so a tag inside it is not taken for a call.
pub fn markup_calls(text: &str, p: &str, block: &str) -> Option<(String, Vec<(String, String)>)> {
    let (open, close) = (format!("<{p}{block}>"), format!("</{p}{block}>"));
    let (inv, inv_end, par, par_end) = (format!("<{p}invoke name=\""), format!("</{p}invoke>"), format!("<{p}parameter name=\""), format!("</{p}parameter>"));
    parse_after_think(text, "<think>", "</think>", |from| {
        let start = from + text[from..].find(&open)?;
        let mut rest = &text[start + open.len()..];
        let mut calls = Vec::new();
        let end;
        loop {
            rest = rest.trim_start();
            if let Some(x) = rest.strip_prefix(close.as_str()) {
                if !x.trim().is_empty() || calls.is_empty() { return None; }
                end = text.len() - x.len();
                break;
            }
            let (name, mut r) = rest.strip_prefix(inv.as_str())?.split_once("\">")?;
            if name.trim().is_empty() { return None; }
            let mut args = Vec::new();
            loop {
                r = r.trim_start();
                if let Some(x) = r.strip_prefix(inv_end.as_str()) { rest = x; break; }
                let (head, x) = r.strip_prefix(par.as_str())?.split_once("\">")?;
                let (k, string) = head.split_once("\" string=\"")?;
                let (v, x) = x.split_once(par_end.as_str())?;
                r = x;
                args.push((k.to_string(), if string == "true" { Json::Str(v.into()) } else { serde_json::from_str(v).unwrap_or_else(|_| Json::Str(v.into())) }));
            }
            calls.push((name.to_string(), Json::Obj(args).tool_args()));
        }
        Some((start, end, (text[..start].trim_end().to_string(), calls)))
    })
}

/// `{"name": .., "arguments": {..}}`; arguments given as a JSON string are accepted too.
fn json_call_value(v: &Json) -> Option<(String, String)> {
    let name = v.get("name").as_str()?.trim();
    if name.is_empty() { return None; }
    let args = match v.get("arguments") {
        Json::Str(s) => serde_json::from_str(s).ok()?,
        a => a.clone(),
    };
    let Json::Obj(_) = args else { return None };
    Some((name.to_string(), args.tool_args()))
}

fn parse_json_calls(text: &str, allow_trailing: bool) -> Option<(String, Vec<(String, String)>)> {
    parse_after_think(text, "<think>", "</think>", |from| {
        let start = from + text[from..].find(TAG)?;
        let mut rest = &text[start..];
        let mut calls = Vec::new();
        let mut end = start;
        loop {
            rest = rest.trim_start();
            if rest.is_empty() { break; }
            let Some(after_open) = rest.strip_prefix(TAG) else {
                if allow_trailing { break; }
                return None;
            };
            let mut de = serde_json::Deserializer::from_str(after_open).into_iter::<Json>();
            let Some(Ok(v)) = de.next() else {
                if allow_trailing { break; }
                return None;
            };
            let Some(after_close) = after_open[de.byte_offset()..].trim_start().strip_prefix("</tool_call>") else {
                if allow_trailing { break; }
                return None;
            };
            let Some(call) = json_call_value(&v) else {
                if allow_trailing { break; }
                return None;
            };
            end = text.len() - after_close.len();
            calls.push(call);
            rest = after_close;
        }
        (!calls.is_empty()).then(|| (start, end, (text[..start].trim_end().to_string(), calls)))
    })
}

/// Opening tag of an XML tool parameter: standard `<parameter=key>` (`bare = false`), or tolerant `<key>`
/// (`bare = true`) when `key` is a declared property in the tool's schema.
fn xml_param_open<'a>(r: &'a str, props: &Json) -> Option<(&'a str, &'a str, bool)> {
    if let Some(rest) = r.strip_prefix("<parameter=") {
        let (k, after) = rest.split_once('>')?;
        let k = k.trim();
        return (!k.is_empty()).then_some((k, after, false));
    }
    if let Some(rest) = r.strip_prefix('<')
        && !rest.starts_with('/')
        && let Some((raw, after)) = rest.split_once('>')
    {
        let tag = raw.trim();
        if !tag.is_empty()
            && !tag.contains(|c: char| c.is_whitespace() || c == '<' || c == '=')
            && !matches!(props.get(tag), Json::Null)
        {
            return Some((tag, after, true));
        }
    }
    None
}

/// Closing tag of an XML tool parameter: `<parameter=key>` closes only on `</parameter>`, while a bare `<key>` closes
/// on `</key>` or `</parameter>`, whichever comes first.
fn xml_param_close<'a>(x: &'a str, key: &str, bare: bool) -> Option<(&'a str, &'a str)> {
    let std_pos = x.find("</parameter>").map(|p| (p, "</parameter>".len()));
    if !bare {
        let (p, len) = std_pos?;
        return Some((&x[..p], &x[p + len..]));
    }
    let alt = format!("</{key}>");
    let alt_pos = x.find(&alt).map(|p| (p, alt.len()));
    let (p, len) = match (std_pos, alt_pos) {
        (Some(a), Some(b)) => if a.0 <= b.0 { a } else { b },
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => return None,
    };
    Some((&x[..p], &x[p + len..]))
}

/// `<function=name>` with `<parameter=key>\nvalue\n</parameter>` items. A value is a string when the tool's schema
/// says so, else JSON if it parses as JSON, else a string.
fn xml_call(inner: &str, tools: &[Json]) -> Option<(String, String)> {
    let (name, mut r) = inner.trim_start().strip_prefix("<function=")?.split_once('>')?;
    let props = tools.iter().map(|t| t.get("function")).find(|f| f.get("name").as_str() == Some(name))
        .map_or(&NULL, |f| f.get("parameters").get("properties"));
    let mut args = Vec::new();
    loop {
        r = r.trim_start();
        if let Some(x) = r.strip_prefix("</function>") {
            if !x.trim().is_empty() { return None; }
            break;
        }
        let (k, x, bare) = xml_param_open(r, props)?;
        let (v, x) = xml_param_close(x, k, bare)?;
        r = x;
        let schema = props.get(k);
        args.push((k.to_string(), repair_json_schema(xml_value(v, schema), schema)));
    }
    Some((name.to_string(), Json::Obj(args).tool_args()))
}

fn xml_value(v: &str, prop: &Json) -> Json {
    let v = v.strip_prefix('\n').unwrap_or(v);
    let v = v.strip_suffix('\n').unwrap_or(v);
    // The template prints earlier calls' booleans and null in Python spelling, and the model copies it.
    let py = |v: &str| match v.trim() { "True" => Some(Json::Bool(true)), "False" => Some(Json::Bool(false)), "None" => Some(Json::Null), _ => None };
    if prop.get("type").as_str() == Some("string") { Json::Str(v.into()) } else { serde_json::from_str(v).ok().or_else(|| py(v)).unwrap_or_else(|| Json::Str(v.into())) }
}

/// Repair unambiguous argument shapes against the declared parameter schema: XML tool
/// calls carry scalar values as text, so string-encoded numbers are converted for
/// number/integer parameters and nested object/array elements are checked recursively.
/// Arrays are never mapped onto object properties (JSON Schema required keys do not
/// define positional order, so positional mapping could swap fields); ambiguous arrays
/// are left unchanged.
fn repair_json_schema(v: Json, schema: &Json) -> Json {
    let kind = schema.get("type").as_str().or_else(|| {
        if !matches!(schema.get("properties"), Json::Null) { Some("object") }
        else if !matches!(schema.get("items"), Json::Null) { Some("array") }
        else { None }
    });
    match (kind, v) {
        (Some("object"), Json::Obj(o)) => {
            let props = schema.get("properties");
            Json::Obj(o.into_iter().map(|(k, x)| {
                let child = props.get(&k);
                let x = repair_json_schema(x, child);
                (k, x)
            }).collect())
        }
        (Some("array"), Json::Arr(a)) => {
            let items = schema.get("items");
            if matches!(items, Json::Null) {
                Json::Arr(a)
            } else {
                Json::Arr(a.into_iter().map(|x| repair_json_schema(x, items)).collect())
            }
        }
        (Some("number" | "integer"), Json::Str(s)) => {
            match serde_json::from_str::<Json>(s.trim()) {
                Ok(Json::Num(n)) if kind == Some("number") || n.is_i64() || n.is_u64() => Json::Num(n),
                _ => Json::Str(s),
            }
        }
        (_, v) => v,
    }
}

/// The open call of `partial_calls`: `r` is the text after its `<tool_call>`.
fn xml_partial(r: &str, tools: &[Json]) -> Option<(String, String)> {
    let (name, mut r) = r.trim_start().strip_prefix("<function=")?.split_once('>')?;
    let props = tools.iter().map(|t| t.get("function")).find(|f| f.get("name").as_str() == Some(name))?.get("parameters").get("properties");
    let key = |k: &str| serde_json::to_string(k).unwrap();
    let mut s = String::from("{");
    let mut saw_param = false;
    while let Some((k, x, bare)) = xml_param_open(r.trim_start(), props) {
        saw_param = true;
        let sep = if s.len() > 1 { ", " } else { "" };
        if let Some((v, x)) = xml_param_close(x, k, bare) {
            let schema = props.get(k);
            let value = repair_json_schema(xml_value(v, schema), schema);
            s += &format!("{sep}{}: {}", key(k), value.tool_args());
            r = x;
            continue;
        }
        if props.get(k).get("type").as_str() == Some("string") {
            // Hold back a tail that could still be the closing tag, with or without its preceding newline.
            let v = x.strip_prefix('\n').unwrap_or(x);
            let alt_n = bare.then(|| format!("\n</{k}>"));
            let alt = bare.then(|| format!("</{k}>"));
            let mut hold = 0;
            for end in ["\n</parameter>", "</parameter>"]
                .into_iter()
                .chain(alt_n.as_deref())
                .chain(alt.as_deref())
            {
                if let Some(n) = (1..=end.len().min(v.len())).rev().find(|&n| v.ends_with(&end[..n])) {
                    hold = hold.max(n);
                }
            }
            let q = key(&v[..v.len() - hold]);
            s += &format!("{sep}{}: {}", key(k), &q[..q.len() - 1]);
        }
        break;
    }
    // Hold back the opening `{` until a valid parameter or `</function>` is seen so a malformed call
    // never leaks a dangling `Raw JSON: {` tool-call delta to the client.
    if !saw_param && !r.trim_start().starts_with("</function>") {
        return None;
    }
    Some((name.to_string(), s))
}

/// Streams reply text but holds back everything from a `<tool_call>` tag on (unless `no_tag`), so a call is never
/// sent as content, and ends the reply before the first of the `stops` strings.
#[derive(Default)]
pub struct Hold { pub text: String, sent: usize, held: bool, no_tag: bool, tag: &'static str, stops: Vec<String>, matched: Option<usize>, pub stopped: bool }

impl Hold {
    pub fn new(tag: bool, stops: Vec<String>) -> Hold { Hold { no_tag: !tag, stops, ..Hold::default() } }
    /// Holds back from `tag` instead of `<tool_call>` (the DeepSeek call block).
    pub fn tagged(mut self, tag: &'static str) -> Hold { self.tag = tag; self }
    /// Adds a piece of the reply; returns the text that is safe to send now.
    pub fn push(&mut self, piece: &str) -> &str {
        let from = self.sent;
        if self.stopped { return ""; }
        self.text += piece;
        // A stop string starts in the unsent text: a tail that could start one is never sent.
        if let Some((p, i)) = self.stops.iter().enumerate()
            .filter_map(|(i, s)| self.text[from..].find(s.as_str()).map(|p| (p, i))).min()
        {
            self.text.truncate(from + p);
            self.matched = Some(i);
            self.stopped = true;
        }
        if !self.held {
            self.sent = match self.text[from..].find(self.tag()).filter(|_| !self.no_tag) {
                Some(p) => { self.held = true; from + p }
                None if self.stopped => self.text.len(),
                None => (self.text.len() - self.tail()).max(from),
            };
        }
        &self.text[from..self.sent]
    }
    /// The stop sequence that ended the reply, if any.
    pub fn stop_sequence(&self) -> Option<&str> { self.matched.map(|i| self.stops[i].as_str()) }
    fn tag(&self) -> &'static str { if self.tag.is_empty() { TAG } else { self.tag } }
    /// The longest end of the text that could be the start of the tag or of a stop string.
    fn tail(&self) -> usize {
        (!self.no_tag).then_some(self.tag()).into_iter().chain(self.stops.iter().map(String::as_str))
            .flat_map(|s| s.char_indices().skip(1).map(move |(k, _)| &s[..k]))
            .filter(|p| self.text.ends_with(p)).map(str::len).max().unwrap_or(0)
    }
    /// The text not sent yet.
    pub fn rest(&self) -> &str { &self.text[self.sent..] }

    /// Unsent text after complete tool markup was removed from a reply.
    pub fn rest_of<'a>(&self, content: &'a str) -> &'a str {
        content.strip_prefix(&self.text[..self.sent]).unwrap_or("")
    }
}

/// Splits a reply that starts inside an open think block into reasoning and answer at `</think>`,
/// holding back a tail that could still become the tag.
pub struct Think { open: bool, lead: bool, start: bool, rlead: bool, buf: String }

impl Think {
    const TAG: &'static str = "</think>";
    pub fn new(open: bool) -> Think { Think { open, lead: false, start: !open, rlead: false, buf: String::new() } }
    /// (reasoning, answer) that are safe to send after adding `piece`.
    pub fn feed(&mut self, piece: &str) -> (String, String) {
        self.buf += piece;
        // A template that does not open the block (Qwen3-0.6B) leaves the model to write `<think>` itself.
        if self.start {
            let t = self.buf.trim_start();
            if t.len() < 7 && "<think>".starts_with(t) { return (String::new(), String::new()); }
            self.start = false;
            if let Some(r) = t.strip_prefix("<think>") { (self.buf, self.open, self.rlead) = (r.to_string(), true, true); }
        }
        // The newlines after a model-written `<think>`, which may come in later pieces.
        if self.rlead {
            let t = self.buf.trim_start_matches('\n');
            if t.is_empty() { self.buf.clear(); return (String::new(), String::new()); }
            (self.buf, self.rlead) = (t.to_string(), false);
        }
        if !self.open { let b = std::mem::take(&mut self.buf); return (String::new(), self.answer(b)); }
        if let Some(p) = self.buf.find(Self::TAG) {
            self.open = false;
            self.lead = true;
            let r = self.buf[..p].trim_end_matches('\n').to_string();
            let rest = self.buf[p + Self::TAG.len()..].to_string();
            self.buf.clear();
            let a = self.answer(rest);
            return (r, a);
        }
        let keep = (1..Self::TAG.len()).rev().find(|&k| self.buf.ends_with(&Self::TAG[..k])).unwrap_or(0);
        let cut = self.buf.len() - keep;
        let r = self.buf[..cut].to_string();
        self.buf.drain(..cut);
        (r, String::new())
    }
    /// The answer without the blank lines after `</think>`.
    fn answer(&mut self, a: String) -> String {
        if !self.lead { return a; }
        let t = a.trim_start_matches('\n');
        self.lead = t.is_empty();
        t.to_string()
    }
    /// What is still held when the reply ends.
    pub fn finish(&mut self) -> (String, String) {
        let b = std::mem::take(&mut self.buf);
        if self.open { (b, String::new()) } else { (String::new(), self.answer(b)) }
    }
}

#[cfg(test)]
mod think_tests {
    use super::*;
    /// Issue 143: SillyTavern sends a card as many system messages, some after the chat starts; none is lost.
    #[test]
    fn xml_keeps_every_system_message() {
        let m = |r, c| Msg::new(r, c);
        let p = Template::Xml.render(&[m("system", "A"), m("system", "B"), m("system", "C"), m("user", "hi"), m("system", "D"), m("user", "x")], &[], false, false, true);
        assert!(p.starts_with("<|im_start|>system\nA\nB\nC<|im_end|>\n<|im_start|>user\nhi"), "{p}");
        assert!(p.contains("<|im_end|>\n<|im_start|>system\nD<|im_end|>\n<|im_start|>user\nx"), "{p}");
    }
    /// Issue 136: a `developer` message is a `system` message; a role no template knows is still refused.
    #[test]
    fn developer_role_is_system() {
        let m = |r: &str| Msg::from_json(&serde_json::from_str::<Json>(&format!(r#"{{"role":"{r}","content":"be brief"}}"#)).unwrap());
        assert_eq!(m("developer").unwrap().role, "system");
        assert!(m("narrator").is_err());
    }
    /// Issue 122: at every point of a reply, each streamed call is a prefix of the call the finished reply parses to,
    /// and a long string parameter streams before its call ends.
    #[test]
    fn partial_calls_are_prefixes() {
        let tools: Vec<Json> = serde_json::from_str(r#"[{"type":"function","function":{"name":"write","parameters":{"properties":
            {"path":{"type":"string"},"n":{"type":"integer"},"content":{"type":"string"}}}}}]"#).unwrap();
        let text = "Ok.\n<tool_call>\n<function=write>\n<parameter=path>\na \"b\".rs\n</parameter>\n<parameter=n>\n3\n</parameter>\n\
            <parameter=content>\nfn main() {\n\tprintln!(\"é\");\n}\n\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n\
            <function=write>\n<parameter=path>\nx\n</parameter>\n</function>\n</tool_call>";
        let (_, done) = Template::Xml.parse_calls(text, &tools).unwrap();
        let mut grew = false;
        for (p, _) in text.char_indices() {
            for (k, (f, a)) in Template::Xml.partial_calls(&text[..p], &tools).iter().enumerate() {
                assert_eq!(f, &done[k].0);
                assert!(done[k].1.starts_with(a.as_str()), "at {p}: {a:?} vs {:?}", done[k].1);
                grew |= k == 0 && a.contains("println");
            }
        }
        assert!(grew);
        assert_eq!(Template::Xml.partial_calls(text, &tools), done);
        assert!(Template::Xml.partial_calls("<tool_call>\n<function=other>\n<parameter=a>\nx", &tools).is_empty());
    }

    /// Positional arrays for object schemas are left unchanged: required keys do not define positional order.
    #[test]
    fn xml_integer_items_keep_fractional_and_overflow_strings() {
        let schema = serde_json::from_str(r#"{"type":"array","items":{"type":"integer"}}"#).unwrap();
        let args = serde_json::from_str(r#"["-3","1.5","18446744073709551616"]"#).unwrap();
        let expected: Json = serde_json::from_str(r#"[-3,"1.5","18446744073709551616"]"#).unwrap();
        assert_eq!(repair_json_schema(args, &schema), expected);
    }

    #[test]
    fn xml_tool_arguments_leave_positional_arrays_unchanged() {
        let schema = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "move",
                "parameters": {
                    "type": "object",
                    "properties": { "point": { "type": "object", "properties": { "x": { "type": "number" }, "y": { "type": "number" } } } }
                }
            }
        }]);
        let tools: Vec<Json> = serde_json::from_str(&schema.to_string()).unwrap();
        let text = "<tool_call>\n<function=move>\n<parameter=point>\n[0.5, 1.5]\n</parameter>\n</function>\n</tool_call>";
        let (_, done) = Template::Xml.parse_calls(text, &tools).unwrap();
        let args: Json = serde_json::from_str(&done[0].1).unwrap();
        assert_eq!(args.get("point").dump(), "[0.5, 1.5]");
        assert_eq!(Template::Xml.partial_calls(text, &tools), done);
    }

    /// String-encoded numbers are repaired for number parameters, and arrays declared by the schema stay arrays.
    #[test]
    fn xml_tool_arguments_repair_numbers_and_keep_declared_arrays() {
        let schema = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "key",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "count": { "type": "integer" },
                        "chord": { "type": "array", "items": { "type": "string" } }
                    }
                }
            }
        }]);
        let tools: Vec<Json> = serde_json::from_str(&schema.to_string()).unwrap();
        let text = "<tool_call>\n<function=key>\n<parameter=count>\n\"3\"\n</parameter>\n<parameter=chord>\n[\"Ctrl\", \"L\"]\n</parameter>\n</function>\n</tool_call>";
        let (_, done) = Template::Xml.parse_calls(text, &tools).unwrap();
        let args: Json = serde_json::from_str(&done[0].1).unwrap();
        assert_eq!(args.get("count").dump(), "3");
        let chord = args.get("chord");
        assert!(matches!(chord, Json::Arr(a) if a.len() == 2));
        assert_eq!(Template::Xml.partial_calls(text, &tools), done);
    }

    #[test]
    fn xml_call_recovers_bare_schema_param_tag_and_avoids_dangling_brace() {
        let tools: Vec<Json> = serde_json::from_str(r#"[
            {"type":"function","function":{"name":"todo","parameters":{"properties":
                {"op":{"type":"string"},"intent":{"type":"string"},"list":{"type":"array"}}}}},
            {"type":"function","function":{"name":"render","parameters":{"properties":
                {"body":{"type":"string"},"title":{"type":"string"}}}}}
        ]"#).unwrap();
        let check_prefixes = |text: &str, want_fn: &str| -> Json {
            let (_, done) = Template::Xml.parse_calls(text, &tools).unwrap();
            assert_eq!(done.len(), 1);
            assert_eq!(done[0].0, want_fn);
            for (p, _) in text.char_indices() {
                for (k, (f, a)) in Template::Xml.partial_calls(&text[..p], &tools).iter().enumerate() {
                    assert_eq!(f, &done[k].0);
                    assert!(done[k].1.starts_with(a.as_str()), "at byte {p}: {a:?} vs {:?}", done[k].1);
                }
            }
            assert_eq!(Template::Xml.partial_calls(text, &tools), done);
            serde_json::from_str(&done[0].1).unwrap()
        };

        // 1. Bare `<op>` closed by `</parameter>`, followed by a normal `<parameter=list>`.
        let bare_param_close = "<tool_call>\n<function=todo>\n<op>\ninit\n</parameter>\n<parameter=list>\n[{\"phase\":\"Build\"}]\n</parameter>\n</function>\n</tool_call>";
        let args = check_prefixes(bare_param_close, "todo");
        assert_eq!(args.get("op").as_str(), Some("init"));
        assert!(!matches!(args.get("list"), Json::Null));

        // 2. Bare `<op>` closed by `</op>`, followed by a normal `<parameter=list>...</parameter>`:
        //    must close on whichever comes first (`</op>`) so `list` is not swallowed into `op`.
        let bare_self_close = "<tool_call>\n<function=todo>\n<op>\ninit\n</op>\n<parameter=list>\n[{\"phase\":\"Build\"}]\n</parameter>\n</function>\n</tool_call>";
        let args = check_prefixes(bare_self_close, "todo");
        assert_eq!(args.get("op").as_str(), Some("init"));
        assert!(!matches!(args.get("list"), Json::Null));

        // 3. Normal `<parameter=body>` containing HTML `</body>` must close ONLY on `</parameter>`.
        let html_body = "<tool_call>\n<function=render>\n<parameter=body>\n<html><body>hi</body></html>\n</parameter>\n<parameter=title>\nDemo\n</parameter>\n</function>\n</tool_call>";
        let args = check_prefixes(html_body, "render");
        assert_eq!(args.get("body").as_str(), Some("<html><body>hi</body></html>"));
        assert_eq!(args.get("title").as_str(), Some("Demo"));

        // 4. Leading/trailing whitespace around parameter names normalizes cleanly.
        let ws = "<tool_call>\n<function=todo>\n<parameter=\nop>\ninit\n</parameter>\n</function>\n</tool_call>";
        let args = check_prefixes(ws, "todo");
        assert_eq!(args.get("op").as_str(), Some("init"));

        // 5. Unknown malformed tag must NOT leak a dangling `{` streaming tool_call delta.
        assert!(Template::Xml.partial_calls("<tool_call>\n<function=todo>\n<bogus>\nfoo\n</parameter>", &tools).is_empty());

        // 6. Zero-arg call still works cleanly once `</function>` arrives.
        let zero = "<tool_call>\n<function=todo>\n</function>\n</tool_call>";
        assert_eq!(Template::Xml.partial_calls("<tool_call>\n<function=todo>\n</function>", &tools), vec![("todo".into(), "{".into())]);
        assert_eq!(Template::Xml.parse_calls(zero, &tools).unwrap().1, vec![("todo".into(), "{}".into())]);
    }
    /// Issue 247: an empty string parameter has no value newline before its closing tag.
    #[test]
    fn partial_empty_string_parameter_does_not_leak_closing_tag() {
        let tools: Vec<Json> = serde_json::from_str(r#"[{"type":"function","function":{"name":"edit","parameters":{"properties":
            {"file_path":{"type":"string"},"new_string":{"type":"string"},"old_string":{"type":"string"}}}}}]"#).unwrap();
        let close = "</parameter>";
        let text = format!(
            "<tool_call>\n<function=edit>\n<parameter=file_path>\nreport.js\n{close}\n<parameter=new_string>\n{close}\n<parameter=old_string>\nlegacy\n{close}\n</function>\n</tool_call>"
        );
        let (_, done) = Template::Xml.parse_calls(&text, &tools).unwrap();
        let args: Json = serde_json::from_str(&done[0].1).unwrap();
        assert_eq!(args.get("new_string").as_str(), Some(""));
        assert_eq!(args.get("old_string").as_str(), Some("legacy"));

        for (p, _) in text.char_indices() {
            let partial = Template::Xml.partial_calls(&text[..p], &tools);
            if partial.is_empty() {
                continue;
            }
            assert_eq!(partial.len(), 1);
            assert_eq!(partial[0].0, "edit");
            assert!(
                done[0].1.starts_with(&partial[0].1),
                "at byte {p}: {:?} is not a prefix of {:?}",
                partial[0].1,
                done[0].1
            );
        }
    }

    #[test]
    fn image_source_must_be_a_url() {
        let req = |url: &str| crate::serve::chat_request(format!(r#"{{"messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"{url}"}}}}]}}]}}"#).as_bytes());
        assert!(req("/etc/hostname").is_err());
        assert_eq!(req("data:image/png;base64,AA==").unwrap().messages[0].images.len(), 1);
    }

    #[test]
    fn minicpm_audio_part() {
        let req = br#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AA==","format":"wav"}}]}]}"#;
        let m = &crate::serve::chat_request(req).unwrap().messages[0];
        assert_eq!(m.images, ["data:audio/wav;base64,AA=="]);
        assert_eq!(m.content, IMAGE_MARK);
    }

    #[test]
    fn video_parts_are_tagged_sources_under_one_mark() {
        let q = |part: &str| crate::serve::chat_request(format!(r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"what happens?"}},{part}]}}]}}"#).as_bytes());
        // llama.cpp's `input_video` takes raw base64 in `data`, or a URL; `video_url` is an alias of it.
        for part in [
            r#"{"type":"input_video","input_video":{"data":"AAAA"}}"#,
            r#"{"type":"input_video","input_video":{"url":"data:video/mp4;base64,AAAA"}}"#,
            r#"{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}}"#,
        ] {
            let m = &q(part).unwrap().messages[0];
            assert_eq!(m.images, [format!("{VIDEO_TAG}data:video/mp4;base64,AAAA")], "{part}");
            assert_eq!(m.content.matches(IMAGE_MARK).count(), 1);
            assert_eq!(video_source(&m.images[0]), Some("data:video/mp4;base64,AAAA"));
        }
        let m = &q(r#"{"type":"video_url","video_url":{"url":"https://example.com/a.mp4"}}"#).unwrap().messages[0];
        assert_eq!(video_source(&m.images[0]), Some("https://example.com/a.mp4"));
        // A path, a file URL or a path-shaped `data` is never read as a file.
        for bad in ["/etc/hostname", "file:///etc/hostname", "../x.mp4"] {
            let r = q(&format!(r#"{{"type":"video_url","video_url":{{"url":"{bad}"}}}}"#));
            assert!(r.is_err(), "{bad}");
        }
        let m = &q(r#"{"type":"input_video","input_video":{"data":"/etc/hostname"}}"#).unwrap().messages[0];
        assert!(video_source(&m.images[0]).unwrap().starts_with("data:video/mp4;base64,"), "a path-shaped `data` is only ever base64");
        assert!(video_source("data:image/png;base64,AA==").is_none());
    }

    /// Qwen4's template puts nothing between an image and the text beside it, so the line breaks that join the parts go
    /// there. Typed line breaks and the join of two texts stay, and other templates keep the content as it was.
    #[test]
    fn qwen4_images_get_no_line_break() {
        let image = r#"{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}"#;
        let msg = |content: &str| crate::serve::chat_request(format!(r#"{{"messages":[{{"role":"user","content":{content}}}]}}"#).as_bytes()).unwrap().messages;
        let jinja = Jinja::new("qwen4", include_str!("../tools/qwen4_ref/template.jinja").into(), "", "", false).unwrap();
        let user = |m: &[Msg]| {
            let p = Template::Qwen4 { effort: None }.render(m, &[], false, false, true);
            let p = p.split_once("<|im_start|>user\n").unwrap().1;
            p.split_once("<|im_end|>\n<|im_start|>assistant").unwrap().0.replace(IMAGE_MARK, "#")
        };
        for (parts, want) in [
            (vec!["#", "What is this?"], "#What is this?"),
            (vec!["a", "b", "#", "c", "#", "#", "d"], "a\nb#c##d"),
            (vec!["a\\n", "#", "\\nb"], "a\n#\nb"),
            (vec!["", "#", "", "#"], "##"),
        ] {
            let list: Vec<String> = parts.iter().map(|&t| if t == "#" { image.into() } else { format!(r#"{{"type":"text","text":"{t}"}}"#) }).collect();
            let m = msg(&format!("[{}]", list.join(",")));
            assert_eq!(user(&m), want, "{parts:?}");
            // The same prompt through the model's own template (`--jinja`).
            let t = Template::Qwen4 { effort: None };
            assert_eq!(t.prompt(Some(&jinja), &m, &[], false, false, true).unwrap(), t.render(&m, &[], false, false, true), "{parts:?}");
        }
        let m = msg(&format!(r#"[{image},{{"type":"text","text":"What is this?"}}]"#));
        assert!(Template::Xml.render(&m, &[], false, false, true).contains(&format!("{IMAGE_MARK}\nWhat is this?")));
        // A content that was a string, with a mark of its own, stays as it is.
        assert_eq!(user(&[Msg::new("user", &format!("{IMAGE_MARK}\nx"))]), "#\nx");
    }

    #[test]
    fn typed_image_text_is_not_an_image_mark() {
        // A history that kept `<image>` as text after dropping the image, then one image part.
        let q = crate::serve::chat_request(br#"{"messages":[
            {"role":"user","content":"<image>\n<image> what is this?"},
            {"role":"assistant","content":"a cat"},
            {"role":"user","content":[{"type":"text","text":"and <image>?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]}"#).unwrap();
        let all: String = q.messages.iter().map(|m| m.content.as_str()).collect();
        let n: usize = q.messages.iter().map(|m| m.images.len()).sum();
        assert_eq!((n, all.matches(image_mark(&all)).count()), (1, 1));
        assert_eq!(all.matches("<image>").count(), 3);
    }
    #[test]
    fn splits_across_tokens() {
        let mut t = Think::new(true);
        let mut r = String::new(); let mut a = String::new();
        for p in ["hm", " ok\n</th", "ink>", "\n\nHi", "!"] { let (x, y) = t.feed(p); r += &x; a += &y; }
        let (x, y) = t.finish(); r += &x; a += &y;
        assert_eq!((r.trim_end(), a.as_str()), ("hm ok", "Hi!"));
    }
    /// The model opens the block itself when the template did not: it is still reasoning; other text is not.
    #[test]
    fn model_written_think_tag_opens_the_block() {
        let run = |ps: &[&str]| {
            let (mut t, mut r, mut a) = (Think::new(false), String::new(), String::new());
            for p in ps { let (x, y) = t.feed(p); r += &x; a += &y; }
            let (x, y) = t.finish(); r += &x; a += &y;
            (r.trim_end().to_string(), a)
        };
        assert_eq!(run(&["<th", "ink>\nhm", "</think>\n\n4"]), ("hm".into(), "4".into()));
        assert_eq!(run(&["<think>", "\n", "hm</think>", "4"]), ("hm".into(), "4".into()));
        assert_eq!(run(&["<b>", "4"]), ("".into(), "<b>4".into()));
        assert_eq!(run(&["<"]), ("".into(), "<".into()));
    }
}

#[cfg(test)]
mod ds_tests {
    use super::*;
    // Expected strings come from rendering models/deepseek-v4.1/chat_template.jinja with jinja2 (tools/deepseek_ref/render_template.py).
    #[test]
    fn deepseek_plain_chat() {
        let t = Template::Ds;
        let u = [Msg::new("user", "Hi")];
        assert_eq!(t.render(&u, &[], true, false, true), "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>Hi<｜Assistant｜><think>");
        assert_eq!(t.render(&u, &[], false, false, true), "<｜begin▁of▁sentence｜><｜User｜>Hi<｜Assistant｜></think>");
        let m = [Msg::new("system", "Be brief."), Msg::new("user", "Hi"), Msg::new("assistant", "Hello."), Msg::new("user", "Bye")];
        assert_eq!(t.render(&m, &[], false, false, true), "<｜begin▁of▁sentence｜><｜System｜>Be brief.<｜User｜>Hi<｜Assistant｜></think>Hello.<｜end▁of▁sentence｜><｜User｜>Bye<｜Assistant｜></think>");
        let mut a = Msg::new("assistant", "Hello.");
        a.reasoning = Some("greet".into());
        let m = [Msg::new("system", "Be brief."), Msg::new("user", "Hi"), a, Msg::new("user", "Bye")];
        assert_eq!(t.render(&m, &[], true, false, true), "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\nBe brief.<｜User｜>Hi<｜Assistant｜></think>Hello.<｜end▁of▁sentence｜><｜User｜>Bye<｜Assistant｜><think>");
        // llama-server /apply-template default (reasoning of earlier turns kept): checked against build b12116.
        let mut r = Msg::new("assistant", "Hello!");
        r.reasoning = Some("greet".into());
        let m = [Msg::new("user", "Hi"), r, Msg::new("user", "Bye")];
        assert_eq!(t.render(&m, &[], true, true, true), "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>Hi<｜Assistant｜><think>greet</think>Hello!<｜end▁of▁sentence｜><｜User｜>Bye<｜Assistant｜><think>");
        let m = [Msg::new("system", "Be brief."), Msg::new("user", "Hi"), Msg::new("assistant", "Hello!"), Msg::new("user", "Bye")];
        assert_eq!(t.render(&m, &[], true, true, true), "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\nBe brief.<｜User｜>Hi<｜Assistant｜><think></think>Hello!<｜end▁of▁sentence｜><｜User｜>Bye<｜Assistant｜><think>");
    }

    #[test]
    fn deepseek_tools() {
        // tools/deepseek_ref/render_tools.py renders the model's template with jinja2.
        let j: Json = serde_json::from_str(include_str!("../tools/deepseek_ref/tpl_tools.json")).unwrap();
        let Json::Arr(cases) = j else { panic!() };
        for c in &cases {
            let q = crate::serve::chat_request(c.get("req").dump().as_bytes()).unwrap();
            let think = matches!(c.get("think"), Json::Bool(true));
            assert_eq!(Template::Ds.render(&q.messages, &q.tools, think, true, true), c.get("prompt").as_str().unwrap());
        }
    }

    #[test]
    fn deepseek_parses_calls() {
        let t = "<think>a <｜DSML｜ calls> b</think>ok\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"s\" string=\"true\">12</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"n\" string=\"false\">[1, 2]</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"g\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (txt, c) = Template::Ds.parse_calls(t, &[]).unwrap();
        assert_eq!(txt, "<think>a <｜DSML｜ calls> b</think>ok");
        assert_eq!(c, vec![("f".to_string(), r#"{"s": "12", "n": [1, 2]}"#.to_string()), ("g".to_string(), "{}".to_string())]);
        assert!(Template::Ds.parse_calls("plain", &[]).is_none());
        assert!(Template::Ds.parse_calls("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">", &[]).is_none());
    }
}

#[cfg(test)]
mod minicpm5_tests {
    use super::*;

    #[test]
    fn render_includes_bos_and_the_requested_thinking_mode() {
        let t = Template::MiniCpm5;
        let m = [Msg::new("user", "Olá! 123456")];
        assert_eq!(t.render(&m, &[], true, false, true), "<s><|im_start|>user\nOlá! 123456<|im_end|>\n<|im_start|>assistant\n<think>\n");
        assert_eq!(t.render(&m, &[], false, false, true), "<s><|im_start|>user\nOlá! 123456<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    }

    #[test]
    fn parse_multiple_native_tool_calls_with_cdata() {
        let tool: Json = serde_json::from_str(r#"{"function":{"name":"run","parameters":{"properties":{"code":{"type":"string"},"n":{"type":"integer"}}}}}"#).unwrap();
        let text = "First.\n<function name=\"run\"><param name=\"code\"><![CDATA[a < b\n</param>]]></param><param name=\"n\">3</param></function>\n<function name=\"run\"><param name=\"code\">second</param><param name=\"n\">7</param></function>";
        let (content, calls) = Template::MiniCpm5.parse_calls(text, &[tool]).unwrap();
        assert_eq!(content, "First.\n\n");
        assert_eq!(calls.len(), 2);
        let args: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args["code"], "a < b\n</param>");
        assert_eq!(args["n"], 3);
    }

    #[test]
    fn minicpm5_cdata_terminator_round_trips() {
        let tool: Json = serde_json::from_str(r#"{"function":{"name":"run","parameters":{"properties":{"code":{"type":"string"}}}}}"#).unwrap();
        let call = Call { name: "run".into(), args: Json::Obj(vec![("code".into(), Json::Str("a ]]> b <think>x</think>".into()))]) };
        let xml = minicpm5_call(&call);
        assert!(xml.contains("]]]]><![CDATA[>"));
        let mut msg = Msg::new("assistant", "");
        msg.calls.push(call);
        let prompt = Template::MiniCpm5.render(&[msg], &[], false, false, false);
        assert!(prompt.starts_with("<s><|im_start|>assistant\n<think>\n\n</think>\n\n<function"));
        let text = format!("<think>ignore <function name=\"fake\"></function></think>\n{xml}");
        let (_, calls) = Template::MiniCpm5.parse_calls(&text, &[tool]).unwrap();
        let args: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args["code"], "a ]]> b <think>x</think>");
    }

    #[test]
    fn streaming_holds_native_function_markup() {
        let t = Template::MiniCpm5;
        let mut hold = Hold::new(true, vec![]).tagged(t.call_tag());
        let mut visible = String::new();
        for ch in "Hello\n<function name=\"run\"></function>".chars() { visible += hold.push(&ch.to_string()); }
        assert_eq!(visible, "Hello\n");
        assert!(hold.rest().starts_with("<function name=\""));
        let (content, calls) = t.parse_calls(&hold.text, &[]).unwrap();
        visible += hold.rest_of(&content);
        assert_eq!(visible, content);
        assert_eq!(calls[0].0, "run");
    }

    #[test]
    fn minicpm5_keeps_prose_around_completed_calls() {
        let template = Template::MiniCpm5;
        let reply = "before\n<function name=\"first\"></function>\nmiddle\n<function name=\"second\"></function>\nafter";
        let (content, calls) = template.parse_calls(reply, &[]).unwrap();
        assert_eq!(content, "before\n\nmiddle\n\nafter");
        assert_eq!(calls, [("first".into(), "{}".into()), ("second".into(), "{}".into())]);

        let mut hold = Hold::new(true, vec![]).tagged(template.call_tag());
        assert_eq!(hold.push(reply), "before\n");
        assert_eq!(hold.rest_of(&content), "\nmiddle\n\nafter");
        assert_eq!(template.partial_calls(&hold.text, &[]), calls);
    }

    #[test]
    fn minicpm5_retains_finished_call_when_next_cdata_is_cut_off() {
        let template = Template::MiniCpm5;
        let reply = "<function name=\"first\"></function>\nlook\n<function name=\"second\"><param name=\"code\"><![CDATA[</function>";
        assert!(template.parse_calls(reply, &[]).is_none());
        let (content, calls) = template.finished_calls(reply, &[]).unwrap();
        assert_eq!(content, "\nlook\n");
        assert_eq!(calls, [("first".into(), "{}".into())]);
        assert_eq!(template.partial_calls(reply, &[]), calls);
    }
}

#[cfg(test)]
mod flint_tests {
    use super::*;

    // Expected strings are llama-server `/apply-template` output for the GGUF's own template.
    #[test]
    fn flint_plain_chat() {
        let t = Template::Flint;
        let m = [Msg::new("system", "You are helpful."), Msg::new("user", "Hi <|user|>")];
        assert_eq!(t.render(&m, &[], false, false, true), "<|system|>You are helpful.<|user|>Hi &lt;|user|&gt;<|assistant|>");
        let mut a = Msg::new("assistant", "Hello");
        a.reasoning = Some("think".into());
        let m = [Msg::new("user", "Hi"), a, Msg::new("user", "Bye")];
        assert_eq!(t.render(&m, &[], false, false, true), "<|user|>Hi<|assistant|> thinkingthink</think>Hello<|user|>Bye<|assistant|>");
    }

    #[test]
    fn flint_tools() {
        let tool: Json = serde_json::from_str(
            r#"{"name":"calc","description":"do math","parameters":{"type":"object","properties":{"x":{"type":"integer"}}}}"#,
        ).unwrap();
        let m = [Msg::new("user", "What is 2+2?")];
        assert_eq!(Template::Flint.render(&m, &[tool], false, false, true),
            "<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>{\"name\": \"calc\", \"description\": \"do math\", \"parameters\": {\"type\": \"object\", \"properties\": {\"x\": {\"type\": \"integer\"}}}}</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call><|user|>What is 2+2?<|assistant|>");
    }

    #[test]
    fn flint_parses_calls() {
        let t = "Hel<tool_call>calc<arg_key>x</arg_key><arg_value>2</arg_value></tool_call>";
        assert_eq!(Template::Flint.parse_calls(t, &[]).unwrap(), ("Hel".into(), vec![("calc".into(), r#"{"x":2}"#.into())]));
        assert_eq!(Template::Flint.parse_calls("plain", &[]), None);
    }
}

#[cfg(test)]
mod qwen4_tests {
    use super::*;
    // Expected strings come from rendering the Qwen4-35B-A3B GGUF's chat template with jinja2 (tools/qwen4_ref/render_template.py).
    const SYS_HIGH: &str = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n";

    #[test]
    fn qwen4_plain_chat() {
        let t = Template::Qwen4 { effort: None };
        let u = [Msg::new("user", "Hi")];
        assert_eq!(t.render(&u, &[], true, false, true), "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>");
        assert_eq!(t.render(&u, &[], false, false, true), "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>");
        let mut a = Msg::new("assistant", "Hello.");
        a.reasoning = Some("greet".into());
        let m = [Msg::new("system", "Be brief."), Msg::new("user", "Hi"), a, Msg::new("user", "Bye")];
        assert_eq!(t.render(&m, &[], true, false, true), format!("{SYS_HIGH}<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>Hello.<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think>"));
        assert_eq!(t.render(&m, &[], true, true, true), format!("{SYS_HIGH}<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>greet</think>Hello.<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n<think>"));
        // Reasoning inline in the content is split off like a reasoning field; the reply after the last user turn keeps it.
        let m = [Msg::new("user", "Hi"), Msg::new("assistant", "<think>\ngreet\n</think>\n\nHello.\n")];
        assert_eq!(t.render(&m, &[], true, false, false), format!("{SYS_HIGH}<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>greet</think>Hello.<|im_end|>\n"));
    }

    #[test]
    fn qwen4_tools() {
        let tool: Json = serde_json::from_str(r#"{"type":"function","function":{"name":"get_weather","description":"Get the weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name"},"days":{"type":"integer","description":"Days ahead"}},"required":["city"]}}}"#).unwrap();
        let tool = tool_def(&tool).unwrap();
        let mut a = Msg::new("assistant", "");
        a.calls.push(Call { name: "get_weather".into(), args: serde_json::from_str(r#"{"city":"Paris","days":3}"#).unwrap() });
        let m = [Msg::new("user", "Weather in Paris?"), a, Msg::new("tool", "Sunny, 21C")];
        assert_eq!(Template::Qwen4 { effort: None }.render(&m, &[tool], true, false, true), "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the weather for a city.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\", \"description\": \"City name\"}, \"days\": {\"type\": \"integer\", \"description\": \"Days ahead\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nSunny, 21C\n<|im_end|>\n<|im_start|>assistant\n<think>");
    }

    #[test]
    fn qwen4_detect() {
        let src = include_str!("../tools/qwen4_ref/template.jinja");
        assert_eq!(Template::detect(Some(src)), Template::Qwen4 { effort: None });
        let q4_km = r#"{# Qwen4 GGUF variant #}
{{- 'Reasoning effort is set to ' + effort + '.' -}}
{{- '<|im_start|>assistant\\n<think>' -}}
{{- think_completion + content -}}"#;
        assert_eq!(Template::detect(Some(q4_km)), Template::Qwen4 { effort: None });
        assert_eq!(Template::detect(Some("{{ 'Reasoning effort is set to high' }}")), Template::Xml);
    }

    #[test]
    fn qwen4_effort() {
        let t = Template::Qwen4 { effort: None };
        let u = [Msg::new("user", "Hi")];
        let render = |effort: &str, think: Option<bool>| {
            let (t, think) = t.with_effort(Some(effort), think);
            t.render(&u, &[], think.unwrap_or(true), false, true)
        };
        let want = |e: &str, open: &str| format!("<|im_start|>system\nReasoning effort is set to {e}.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n{open}");
        assert_eq!(render("low", None), want("low", "<think>"));
        assert_eq!(render("xhigh", Some(true)), want("xhigh", "<think>"));
        assert_eq!(render("off", None), want("off", "<think></think>"));
        assert_eq!(render("none", None), want("off", "<think></think>"));
        assert_eq!(render("off", Some(false)), want("off", "<think></think>"));
        // The OpenAI names that the template does not have (clients send "medium" by default).
        assert_eq!(render("medium", None), want("high", "<think>"));
        assert_eq!(render("minimal", None), want("low", "<think>"));
        assert_eq!(render("max", None), want("xhigh", "<think>"));
        // Where the jinja raises: off wins a contradiction, and an unknown level leaves the default.
        assert_eq!(render("off", Some(true)), want("off", "<think></think>"));
        assert_eq!(render("low", Some(false)), want("off", "<think></think>"));
        assert_eq!(render("7", None), want("high", "<think>"));
        assert_eq!(render("7", Some(false)), want("off", "<think></think>"));
        // Other templates ignore the level.
        assert_eq!(Template::Xml.with_effort(Some("medium"), None), (Template::Xml, None));
    }

    /// The reply continues the prompt: after `<think>` it is reasoning until `</think>`; after `<think></think>` it is all answer.
    #[test]
    fn qwen4_reply_split() {
        let run = |open: bool, ps: &[&str]| {
            let (mut t, mut r, mut a) = (Think::new(open), String::new(), String::new());
            for p in ps { let (x, y) = t.feed(p); r += &x; a += &y; }
            let (x, y) = t.finish(); r += &x; a += &y;
            (r, a)
        };
        let on = Template::Qwen4 { effort: None }.render(&[Msg::new("user", "Hi")], &[], true, false, true);
        let off = Template::Qwen4 { effort: None }.render(&[Msg::new("user", "Hi")], &[], false, false, true);
        assert!(on.trim_end().ends_with("<think>") && !off.trim_end().ends_with("<think>"));
        assert_eq!(run(true, &["hm ok", "</think>", "Hi!"]), ("hm ok".into(), "Hi!".into()));
        assert_eq!(run(false, &["Hi!", " there"]), ("".into(), "Hi! there".into()));
    }
}
