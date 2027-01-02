//! `rustingstrata generate|chat|serve` for NemoChonk Nano: the engine's sampler, the thinking budget and the
//! template's reasoning effort; the projections and resident experts on the GPU when it is open, the K/V and the
//! recurrent state kept across requests while the new prompt extends them or a checkpoint of them (`serve`).
//! Tool calls (`[TOOL_CALLS]name[ARGS]{..}`) go out as OpenAI `tool_calls`, `tool_choice` is enforced; `serve` takes images.
use super::forward::{Logits, NemoModel};
use crate::{chat::{Json, Msg}, gguf::Gguf, ops::Sampler, tokenizer::Tokenizer};
use anyhow::{Context, Result, bail, ensure};
use std::io::{BufRead, Write};

mod room;
use room::Feed;

const THINK: &str = "[THINK]";
const THINK_END: &str = "[/THINK]";
const EOS_TEXT: &str = "</s>";
const CALLS: &str = "[TOOL_CALLS]";
const ARGS: &str = "[ARGS]";
const IMG: &str = "[IMG]";

pub use crate::deepseek::chat::gpu_defaults;

/// The levels the template knows; it raises on any other (`effort` maps the API's levels onto these).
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

/// Jinja's `tojson` as llama.cpp and jinja2 print it for this template: `", "` and `": "`, non-ASCII kept, numbers
/// as written (`Json::dump` prints floats as `%g`, which would change call arguments the model wrote).
fn dump(j: &Json) -> String {
    match j {
        Json::Num(n) => n.to_string(),
        Json::Arr(a) => format!("[{}]", a.iter().map(dump).collect::<Vec<_>>().join(", ")),
        Json::Obj(o) => format!("{{{}}}", o.iter().map(|(k, v)| format!("{}: {}", serde_json::to_string(k).unwrap(), dump(v))).collect::<Vec<_>>().join(", ")),
        j => j.dump(),
    }
}

/// The GGUF's chat template as llama.cpp renders it (its Ministral 3 handler: a message's `reasoning_content` becomes a
/// thinking block before its text), BOS included; it has no generation prompt: the reply follows `[/INST]` or
/// `[/TOOL_RESULTS]` directly. An assistant message last is a start of the reply the model continues (llama.cpp's
/// continuation: its thinking block, empty or not, then its text, no `</s>`; with reasoning and no text the thinking
/// block stays open, so the model goes on reasoning). Content given as parts is joined without a separator, as the
/// template loops over them; an image is `[IMG]` (`image_prompt` puts its rows there). An effort the template does not
/// know, a system message after the first and images outside user and tool messages are refused, as the template raises
/// on them.
// ponytail: the template's role-alternation check is not enforced.
pub fn render(msgs: &[Msg], tools: &[Json], effort: &str) -> Result<String> {
    ensure!(EFFORTS.contains(&effort), "reasoning_effort should be one of low, high, max, got {effort:?}");
    let text = msg_text;
    let think = |m: &Msg| m.reasoning.as_deref().filter(|r| !r.is_empty()).map_or(String::new(), |r| format!("{THINK}{r}{THINK_END}"));
    ensure!(msgs.iter().all(|m| m.images.is_empty() || matches!(m.role.as_str(), "user" | "tool")), "only user and tool messages can hold images");
    let mut s = String::from("<s>");
    let sys = msgs.first().filter(|m| m.role == "system");
    if let Some(m) = sys { s += &format!("[SYSTEM_PROMPT]{}{}[/SYSTEM_PROMPT]", think(m), text(m)); }
    if !tools.is_empty() { s += &format!("[AVAILABLE_TOOLS]{}[/AVAILABLE_TOOLS]", dump(&Json::Arr(tools.to_vec()))); }
    s += &settings(effort);
    let rest = &msgs[sys.is_some() as usize..];
    for (i, m) in rest.iter().enumerate() {
        match m.role.as_str() {
            "user" => s += &format!("[INST]{}[/INST]", text(m)),
            "assistant" if i + 1 == rest.len() && m.calls.is_empty() => {
                let r = m.reasoning.as_deref().unwrap_or("");
                s += &if continues_thinking(msgs) { format!("{THINK}{r}") } else { format!("{THINK}{r}{THINK_END}{}", text(m)) };
            }
            "assistant" => {
                ensure!(!text(m).is_empty() || m.reasoning.as_deref().is_some_and(|r| !r.is_empty()) || !m.calls.is_empty(),
                    "an assistant message needs content, reasoning or tool calls");
                s += &think(m);
                s += &text(m);
                for c in &m.calls { s += &format!("{CALLS}{}{ARGS}{}", c.name, dump(&c.args)); }
                s += EOS_TEXT;
            }
            "tool" => s += &format!("[TOOL_RESULTS]{}[/TOOL_RESULTS]", text(m)),
            role => bail!("expected user, assistant, tool or initial system messages, got {role:?}"),
        }
    }
    Ok(s)
}

/// The calls of a reply, one `name[ARGS]{json}` body each (the text after each `[TOOL_CALLS]` token): (name,
/// arguments) each. None when a body has no `[ARGS]`, names a tool outside `tools` (all names allowed when empty), or
/// its arguments are not a JSON object (closing braces too many after it are dropped); only the first call when
/// `parallel` is false.
pub fn parse_calls(bodies: &[String], tools: &[Json], parallel: bool) -> Option<Vec<(String, String)>> {
    let known = |n: &str| tools.is_empty() || tools.iter().any(|t| t.get("function").get("name").as_str() == Some(n));
    let calls: Option<Vec<_>> = bodies.iter().take(if parallel { usize::MAX } else { 1 }).map(|b| {
        let (name, args) = b.split_once(ARGS)?;
        let (name, args) = (name.trim(), args.trim());
        let mut json = serde_json::Deserializer::from_str(args).into_iter::<serde_json::Value>();
        let object = json.next()?.ok()?.is_object();
        let (args, rest) = args.split_at(json.byte_offset());
        (known(name) && object && rest.chars().all(|c| c == '}' || c.is_whitespace())).then(|| (name.to_string(), args.to_string()))
    }).collect();
    calls.filter(|c| !c.is_empty())
}

/// The calls of a reply to `q` and its `finish_reason`; `stop`: the reply ended by itself or at a stop string, not at
/// the token limit. As the main engine's server: when the reply broke off inside its last call, the calls before it
/// stand and the rest is dropped, and at the token limit it still finishes with "length".
fn reply_calls(bodies: &[String], q: &crate::serve::ChatRequest, stop: bool) -> (Option<Vec<(String, String)>>, &'static str) {
    let parse = |b: &[String]| if q.tool_calls && !q.tools.is_empty() { parse_calls(b, &q.tools, q.parallel_tool_calls) } else { None };
    let broke_off = |b: &String| b.split_once(ARGS).is_none_or(|(_, a)| serde_json::from_str::<serde_json::Value>(a).is_err_and(|e| e.is_eof()));
    let all = parse(bodies);
    let whole = all.is_some();
    let calls = all.or_else(|| bodies.split_last().filter(|(last, _)| broke_off(last)).and_then(|(_, before)| parse(before)));
    let finish = if calls.is_some() && (whole || stop) { "tool_calls" } else if stop { "stop" } else { "length" };
    (calls, finish)
}

/// A message's text as the template sees it: its parts joined without a separator, `[IMG]` for an image, else its content.
fn msg_text(m: &Msg) -> String {
    let Some(texts) = &m.texts else { return m.content.clone() };
    if m.images.is_empty() { return texts.concat(); }
    // `content` holds the parts in order, a line break between two and `IMAGE_MARK` for each image.
    let (mut rest, mut texts, mut s) = (m.content.as_str(), texts.iter().peekable(), String::new());
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix(crate::chat::IMAGE_MARK) { (rest, s) = (r, s + IMG); }
        else if let Some(r) = texts.next().and_then(|t| { s += t; rest.strip_prefix(t.as_str()) }) { rest = r; }
        else { break; }
        rest = rest.strip_prefix('\n').unwrap_or(rest);
    }
    s
}

/// `text` as typed beside `n` images: `[IMG]` where it has `<image>`, else all of them before it.
fn with_images(text: &str, n: usize) -> String {
    if n == 0 { text.into() } else if text.contains("<image>") { text.replace("<image>", IMG) } else { IMG.repeat(n) + text }
}

/// The prompt's tokens `ids` with each `[IMG]` replaced by the pseudo tokens of the next of `images` (hash of its source, rows of
/// the encoder) and `[IMG_END]`; the `[IMG_BREAK]`s are among the rows.
fn image_prompt(tok: &Tokenizer, ids: Vec<u32>, images: &[(u64, usize)]) -> Result<Vec<u32>> {
    if images.is_empty() { return Ok(ids); }
    let mark = tok.token_id(IMG).context("the vocabulary has no [IMG]")?;
    let end = tok.token_id("[IMG_END]").context("the vocabulary has no [IMG_END]")?;
    let places = ids.iter().filter(|&&t| t == mark).count();
    ensure!(places == images.len(), "the prompt has {places} place(s) for {} image(s)", images.len());
    let (mut next, mut out) = (images.iter(), Vec::with_capacity(ids.len() + images.iter().map(|i| i.1).sum::<usize>()));
    for t in ids {
        if t != mark { out.push(t); continue; }
        let &(hash, rows) = next.next().unwrap();
        out.extend(super::forward::image_ids(hash, rows));
        out.push(end);
    }
    Ok(out)
}

/// The projector, and the images of the last prompt as it encoded them, by the hash of their source.
struct Images { projector: Option<crate::vision::VisionProjector>, rows: std::collections::HashMap<u64, std::sync::Arc<Vec<Vec<f32>>>> }

impl Images {
    fn open(mmproj: Option<&std::path::Path>, m: &NemoModel) -> Result<Images> {
        let projector = mmproj.map(crate::vision::VisionProjector::open).transpose()?;
        if let Some(p) = &projector {
            ensure!(p.cfg().kind == crate::vision::ProjectorKind::Pixtral, "nemochonk needs a pixtral projector, not {}", p.cfg().projector_type);
            crate::vision::validate_projection(p.cfg(), m.cfg.n_embd)?;
        }
        Ok(Images { projector, rows: Default::default() })
    }

    /// The images `srcs` of a prompt, encoded where the last one did not have them: hash and number of rows of each.
    fn encode<'s>(&mut self, m: &mut NemoModel, srcs: impl Iterator<Item = &'s String>) -> Result<Vec<(u64, usize)>> {
        use std::hash::{Hash, Hasher};
        let t = std::time::Instant::now();
        let (mut images, mut used) = (vec![], std::collections::HashMap::new());
        for src in srcs {
            ensure!(crate::chat::video_source(src).is_none(), "video input is not supported for nemochonk");
            let p = self.projector.as_ref().context("image input needs --mmproj")?;
            let mut h = std::collections::hash_map::DefaultHasher::new();
            src.hash(&mut h);
            let h = h.finish();
            let rows = match used.get(&h).or_else(|| self.rows.get(&h)) {
                Some(r) => std::sync::Arc::clone(r),
                None => {
                    let img = crate::vision::load_image_on_white(src)?;
                    let room = p.room(img.width() as usize, img.height() as usize);
                    if let Some(r) = room { m.make_way(r); }
                    let rows = crate::vision::encode_image(p, &img);
                    if room.is_some() { m.take_back(); }
                    std::sync::Arc::new(rows?.0)
                }
            };
            images.push((h, rows.len()));
            used.insert(h, rows);
        }
        if !images.is_empty() { crate::detail!("nemochonk: {} image(s), {} rows, after {:.1} s", images.len(), images.iter().map(|i| i.1).sum::<usize>(), t.elapsed().as_secs_f32()); }
        self.rows = used;
        Ok(images)
    }

    /// `encode` for a command that takes its images once: the model has their rows, the projector and its memory go.
    fn once(mmproj: Option<&std::path::Path>, m: &mut NemoModel, srcs: &[String]) -> Result<Vec<(u64, usize)>> {
        if srcs.is_empty() { return Ok(vec![]); }
        let mut all = Images::open(mmproj, m)?;
        let images = all.encode(m, srcs.iter())?;
        m.set_images(all.rows.into_iter());
        Ok(images)
    }
}

/// The prompt ends inside a thinking block: the last message is the assistant's, with reasoning and no text or calls
/// (llama.cpp's reasoning continuation).
pub fn continues_thinking(msgs: &[Msg]) -> bool {
    msgs.last().is_some_and(|m| m.role == "assistant" && m.calls.is_empty() && m.reasoning.as_deref().is_some_and(|r| !r.is_empty()) && msg_text(m).is_empty())
}

fn settings(effort: &str) -> String { format!("[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS]") }

/// What a reply token belongs to: the reasoning (`[THINK]` as the reply's first token to `[/THINK]`), the answer, or
/// the tool calls (from the first `[TOOL_CALLS]` token on).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part { Think, Text, Call }

/// Splits reply tokens into parts and text pieces, as llama.cpp's Ministral 3 parser: `[THINK]` as the first token
/// opens the reasoning, `[/THINK]` closes it, each `[TOOL_CALLS]` token starts a call (an empty piece of the call part;
/// the call's text follows). Other markers are text. A piece never ends inside a character. The whitespace right after `[/THINK]` is dropped.
struct Parts { marks: [Option<u32>; 3], part: Part, buf: Vec<u32>, shown: usize, first: bool, lead: bool }

impl Parts {
    fn new(tok: &Tokenizer) -> Self {
        Parts { marks: [THINK, THINK_END, CALLS].map(|t| tok.token_id(t)), part: Part::Text, buf: vec![], shown: 0, first: true, lead: false }
    }

    /// Takes token `t`; false when `piece` asked to stop.
    fn push(&mut self, tok: &Tokenizer, t: u32, piece: &mut impl FnMut(Part, &str) -> bool) -> bool {
        let first = std::mem::take(&mut self.first);
        let to = match self.marks.iter().position(|&m| m == Some(t)) {
            Some(0) if first => Some(Part::Think),
            Some(1) if self.part == Part::Think => Some(Part::Text),
            Some(2) => Some(Part::Call),
            _ => None,
        };
        if let Some(p) = to {
            (self.part, self.shown, self.lead) = (p, 0, p == Part::Text);
            self.buf.clear();
            return p != Part::Call || piece(p, "");
        }
        self.buf.push(t);
        if let Some(s) = tok.next_piece(&self.buf, &mut self.shown).unwrap_or_default() {
            let mut p = s.as_str();
            if self.lead { p = p.trim_start(); self.lead = p.is_empty(); }
            if !p.is_empty() && !piece(self.part, p) { return false; }
        }
        true
    }
}

/// What `decode` forces on top of sampling: the thinking budget (`[/THINK]` after `budget` reasoning tokens, 0: no
/// limit), a tool call for `tool_choice` "required" or a named function (`[TOOL_CALLS]`, for a named one also its name
/// and `[ARGS]`, right after the think block or at once without one, EOS held off until then, and the first call's
/// arguments held to a JSON object, the function's parameter schema when named), and no tool call for "none"
/// (`[TOOL_CALLS]` banned).
#[derive(Default)]
pub struct Steer {
    budget: usize,
    think_n: usize,
    call: Option<Vec<u32>>,
    args: Option<crate::grammar::Constraint>,
    ban: Option<u32>,
    queue: std::collections::VecDeque<u32>,
    /// [THINK], [/THINK], [ARGS]
    ids: [Option<u32>; 3],
    eos: Vec<u32>,
    /// The prompt ends inside a thinking block (an assistant message last with reasoning and no text): the reply
    /// starts in the reasoning.
    pub think_open: bool,
    /// The text may end the reply (stop strings): no token is read before its text is out, so the next request goes on from the end.
    stops: bool,
}

impl Steer {
    pub fn new(tok: &Tokenizer, budget: usize) -> Self {
        Steer { budget, ids: [THINK, THINK_END, ARGS].map(|t| tok.token_id(t)), eos: tok.eos_ids(), ..Default::default() }
    }

    /// `new` with the request's `thinking_budget` (else `budget`) and `tool_choice`.
    pub fn for_request(tok: &Tokenizer, q: &crate::serve::ChatRequest, budget: usize) -> Result<Self> {
        let mut s = Steer::new(tok, q.thinking_budget.unwrap_or(budget));
        s.stops = !q.stop.is_empty();
        let calls = tok.token_id(CALLS);
        if !q.tool_calls || q.tools.is_empty() { s.ban = calls; }
        if !q.tool_calls || !q.tool_required || q.tools.is_empty() { return Ok(s); }
        let mut call: Vec<u32> = calls.into_iter().collect();
        let mut schema = None;
        if let Some(name) = &q.tool_name {
            let f = q.tools.iter().map(|t| t.get("function")).find(|f| f.get("name").as_str() == Some(name.as_str()))
                .with_context(|| format!("tool_choice names {name:?}, which is not among the tools"))?;
            call.extend(tok.encode(name)?);
            call.extend(s.ids[2]);
            schema = Some(dump(f.get("parameters"))).filter(|p| p.contains("\"properties\""));
        }
        let rf = match schema {
            Some(p) => format!(r#"{{"type": "json_schema", "json_schema": {{"schema": {p}}}}}"#),
            None => r#"{"type": "json_object"}"#.into(),
        };
        let g = crate::grammar::response_format(&serde_json::from_str(&rf)?)?.context("tool arguments grammar")?;
        s.args = crate::grammar::Constraint::of(&[], Some(std::sync::Arc::new(g)), tok)?;
        s.call = Some(call);
        Ok(s)
    }

    /// The token to force at step `i` of the reply, now in `part`; bans what may not come next in `logits`.
    fn next(&mut self, i: usize, part: Part, logits: &mut [f32]) -> Option<u32> {
        if let Some(b) = self.ban { logits[b as usize] = f32::NEG_INFINITY; }
        // A forced call starts the reply unless a think block comes first: the first token is [THINK] or the call's
        // [TOOL_CALLS], whichever the sampler picks (`took` queues the rest of the call).
        if i == 0 && !self.think_open && let Some(c) = &self.call && let Some(&first) = c.first() {
            for (t, l) in logits.iter_mut().enumerate() { if t as u32 != first && Some(t as u32) != self.ids[0] { *l = f32::NEG_INFINITY; } }
        }
        if self.call.is_some() { for &e in &self.eos { logits[e as usize] = f32::NEG_INFINITY; } }
        self.forced(part)
    }

    fn forced(&mut self, part: Part) -> Option<u32> {
        if self.budget > 0 && part == Part::Think && self.think_n >= self.budget && self.queue.is_empty() { self.queue.extend(self.ids[1]); }
        self.queue.pop_front()
    }

    /// `next` where only the best logits are at hand; None (nothing changed) where it bans by the whole row.
    fn next_best(&mut self, part: Part, best: &mut Vec<(u32, f32)>) -> Option<Option<u32>> {
        if self.call.is_some() { return None; }
        if let Some(b) = self.ban { best.retain(|x| x.0 != b); }
        Some(self.forced(part))
    }

    /// Token `t` moved the reply from part `was` to `now`.
    fn took(&mut self, t: u32, was: Part, now: Part, smp: &mut Sampler) {
        if was == Part::Think && now == Part::Think { self.think_n += 1; }
        if was == Part::Think && now == Part::Text && let Some(c) = self.call.take() { self.queue.extend(c); }
        // the forced call's [TOOL_CALLS] opened the reply or ended the reasoning: its name and [ARGS] follow
        if was != Part::Call && now == Part::Call && let Some(c) = self.call.take() { self.queue.extend(c.into_iter().skip(1)); }
        // the model calls by itself
        if now == Part::Call { self.call = None; }
        if now == Part::Call && Some(t) == self.ids[2] && let Some(a) = self.args.take() { smp.limit = Some(a); }
    }
}

/// A grammar (`response_format`) holds for the answer: the first token may open a think block, and then the grammar
/// holds from its end on; any other first token is the grammar's. Decided on the token the sampler takes, not the argmax.
/// `think_open`: the reply starts inside a think block, and the grammar holds from its end on.
fn think_or_grammar(smp: &mut Sampler, tok: &Tokenizer, think_open: bool) {
    if let (Some(c), Some(open), Some(close)) = (smp.limit.as_mut(), tok.token_id(THINK), tok.token_id(THINK_END)) {
        if think_open { c.after_think(close) } else { c.may_think(open, close) }
    }
}

/// Samples up to `n` tokens after `logits`, stepping each through the model, with what `steer` forces; `piece` gets
/// each new piece of text with its part (see `Parts`) and returns false to stop. Returns the tokens and whether the
/// model ended the reply itself (EOS). Where the card has no room for the next token the reply ends as at the context's
/// end; the error says what is missing.
fn decode(m: &mut impl Feed, tok: &Tokenizer, smp: &mut Sampler, steer: &mut Steer, logits: Vec<f32>, n: usize, piece: impl FnMut(Part, &str) -> bool) -> (Vec<u32>, bool, Option<anyhow::Error>) {
    let mut carry = Carry::new();
    let (out, eos, full) = decode_steps(m, tok, smp, steer, logits, n, piece, &mut carry);
    m.ahead_end();
    // A draft still being checked when the reply ends is not part of it: the model goes back to the token before.
    let back = if carry.is_empty() { None } else { m.back().err() };
    (out, eos, full.or(back))
}

/// `decode`'s loop; `carry` is the draft being checked when it ends (`feed`).
#[allow(clippy::too_many_arguments)]
fn decode_steps(m: &mut impl Feed, tok: &Tokenizer, smp: &mut Sampler, steer: &mut Steer, logits: Vec<f32>, n: usize, mut piece: impl FnMut(Part, &str) -> bool,
                carry: &mut Carry) -> (Vec<u32>, bool, Option<anyhow::Error>) {
    let eos = tok.eos_ids();
    let base = smp.temp;
    let (mut parts, mut out) = (Parts::new(tok), vec![]);
    if steer.think_open { (parts.part, parts.first) = (Part::Think, false); }
    think_or_grammar(smp, tok, steer.think_open);
    let mut logits = Logits::Row(logits);
    for i in 0..n {
        if smp.think_temp.is_some() || smp.answer_temp.is_some() { smp.temp = smp.phase_temp(parts.part == Part::Think, base); }
        let settled = match &mut logits {
            Logits::Best(best, floor) => match steer.next_best(parts.part, best) {
                Some(Some(t)) => { smp.note(t as usize); Some(t) }
                Some(None) => smp.pick_best(best, *floor).ok().flatten().map(|t| t as u32),
                None => None,
            },
            Logits::Row(_) => None,
        };
        let next = settled.unwrap_or_else(|| {
            let mut row = match std::mem::replace(&mut logits, Logits::Row(vec![])) { Logits::Row(l) => l, Logits::Best(..) => m.last_row() };
            match steer.next(i, parts.part, &mut row) {
                Some(t) => { smp.note(t as usize); t }
                None => smp.pick(&row).unwrap_or_else(|_| crate::ops::argmax(&row)) as u32,
            }
        });
        if eos.contains(&next) { return (out, true, None); }
        out.push(next);
        crate::term::decoded(1);
        // The text goes out while the card runs the next step, which needs only the token. It goes first where no step follows and where it may
        // end the reply. Where it ends it all the same (the client is gone), the caller takes back the drafts that went in with the token.
        let mut emit = |parts: &mut Parts, steer: &mut Steer, smp: &mut Sampler| {
            let was = parts.part;
            let goes_on = parts.push(tok, next, &mut piece);
            if goes_on { steer.took(next, was, parts.part, smp); }
            goes_on
        };
        let (mut due, mut goes_on) = (true, true);
        if i + 1 == n || steer.stops { (due, goes_on) = (false, emit(&mut parts, steer, smp)); }
        if !goes_on { return (out, false, None); }
        if i + 1 < n {
            let range = smp.best_range();
            let mut work = || if std::mem::take(&mut due) { goes_on = emit(&mut parts, steer, smp) };
            let l = m.feed(next, n - i - 1, carry, range, &mut work);
            // Beside no step: the token was a draft that held, or the step failed first.
            work();
            if !goes_on { return (out, false, None); }
            match l { Ok(l) => logits = l, Err(e) => return (out, false, Some(e)) }
        }
    }
    (out, false, None)
}

/// The drafts still being checked, each with the logits after it.
type Carry = std::collections::VecDeque<(u32, Logits)>;

/// Feeds the model `next` and returns the logits after it, of which `left` tokens are still to be taken. With an MTP head drafts of the tokens after
/// `next` go in beside it (`NemoModel::step_drafts`); `carry` has those and the logits after each. The next token fed either is the first of
/// them, which then costs no step, or the model goes back and takes the token that was sampled instead. An error when the card has
/// no room for `next`. The best logits within `range` do (`NemoModel::step_best`). `work` is
/// done while the card runs the step, where there is one (`NemoModel::step_best_while`).
fn feed(m: &mut NemoModel, next: u32, left: usize, carry: &mut Carry, range: Option<f32>, work: &mut dyn FnMut()) -> Result<Logits> {
    match carry.pop_front() {
        Some((d, after)) if d == next => { m.accept(); return Ok(after); }
        Some(_) => {
            carry.clear();
            m.draft_failed();
            // Where a step with drafts is one submission, `next` goes in with drafts of its own like any other token.
            if !m.pairs_on_card() { work(); return m.rollback(Some(next)).map(Logits::Row); }
            m.rollback(None)?;
        }
        None => {}
    }
    let (now, drafts) = m.step_drafts(next, left, range, work)?;
    carry.extend(drafts);
    Ok(now)
}

/// Greedy decode of up to `n` tokens after `logits` for `bench`, drafting with the head when one is attached (the same
/// steps as `decode_steps`). Returns the tokens taken; the model ends with no draft pending.
pub fn decode_greedy(m: &mut NemoModel, logits: Vec<f32>, eos: &[u32], n: usize) -> Result<usize> {
    let (mut logits, mut carry, mut k) = (Logits::Row(logits), Carry::new(), 0);
    for i in 0..n {
        let next = match &logits { Logits::Row(l) => crate::ops::argmax(l) as u32, Logits::Best(b, _) => b[0].0 };
        if eos.contains(&next) { break; }
        k += 1;
        if i + 1 == n { break; }
        logits = feed(m, next, n - i - 1, &mut carry, Some(0.0), &mut || ())?;
    }
    m.ahead_end();
    if !carry.is_empty() { m.rollback(None)?; }
    Ok(k)
}

fn show(s: &str) -> bool {
    print!("{s}");
    std::io::stdout().flush().is_ok()
}

/// Reads the prompt's next tokens `ids`; without room on the card for its rows the error of a prompt longer than the
/// context, which `total` tokens are. The limit it names is the longest context the card has room for now, or the
/// tokens read so far where that is not known.
fn read(m: &mut NemoModel, ids: &[u32], total: usize) -> Result<Vec<f32>> {
    m.prefill(ids).map_err(|e| {
        if e.is::<crate::serve::ClientGone>() { return e; }
        let fits = e.downcast_ref::<crate::deepseek::mat::dev::NoRoom>().map_or(0, |r| r.fits).max(m.toks.len());
        anyhow::anyhow!("{}", crate::serve::too_long_for(total, fits, format!("{e:#}")))
    })
}

/// The model, with the MTP head of `mtp` (`--mtp-model`) when given.
fn open_model<'a>(g: &'a Gguf, mtp: Option<&'a Gguf>) -> Result<NemoModel<'a>> {
    let mut m = NemoModel::new(g)?;
    if let Some(h) = mtp {
        m.attach_mtp(h)?;
        crate::say!("nemochonk: MTP head loaded, drafting up to {} tokens a step", super::MTP.load(std::sync::atomic::Ordering::Relaxed));
    }
    Ok(m)
}

/// `rustingstrata generate`: raw prompt (no template, BOS in front) with the images `srcs`, sampled with `smp`, prints the continuation.
pub fn generate<'a>(g: &'a Gguf, prompt: &str, n: usize, mut smp: Sampler, mtp: Option<&'a Gguf>, srcs: &[String], mmproj: Option<&std::path::Path>) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = open_model(g, mtp)?;
    let max_ctx = m.cfg.n_ctx;
    let ids = tok.encode_special(&with_images(prompt, srcs.len()), true)?;
    let images = Images::once(mmproj, &mut m, srcs)?;
    let ids = image_prompt(&tok, ids, &images)?;
    ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("prompt tokens: {ids:?}"); }
    let logits = read(&mut m, &ids, ids.len())?;
    // A raw prompt: the text of every part is printed, the marker tokens ([THINK] first, [/THINK], [TOOL_CALLS]) are not.
    let (out, _, full) = decode(&mut m, &tok, &mut smp, &mut Steer::default(), logits, n.min(max_ctx - ids.len()), |_, s| show(s));
    if std::env::var_os("STRATA_DS_TRACE").is_some() { crate::say!("\noutput tokens: {out:?}"); }
    println!();
    let (n, ok) = m.drafts();
    if n > 0 { crate::say!("MTP drafts accepted {ok}/{n} ({:.1}%)", 100.0 * ok as f64 / n as f64); }
    full.map_or(Ok(()), Err)
}

/// `rustingstrata chat`: the first turn renders the template, later turns add the end of the reply and the next user
/// turn to the cache. Reasoning prints dimmed in brackets; `budget` caps it. The images `srcs` belong to the first turn.
#[allow(clippy::too_many_arguments)]
pub fn chat<'a>(g: &'a Gguf, system: Option<String>, n: usize, effort: &str, smp: Sampler, budget: usize, mtp: Option<&'a Gguf>, srcs: &[String], mmproj: Option<&std::path::Path>) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = open_model(g, mtp)?;
    let max_ctx = m.cfg.n_ctx;
    let images = Images::once(mmproj, &mut m, srcs)?;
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
        let ids = if m.toks.is_empty() {
            let msgs: Vec<Msg> = system.iter().map(|s| Msg::new("system", s)).chain([Msg::new("user", &with_images(line, srcs.len()))]).collect();
            match image_prompt(&tok, tok.encode(&render(&msgs, &[], effort)?)?, &images) { Ok(ids) => ids, Err(e) => { println!("{e:#}"); continue; } }
        } else {
            tok.encode(&format!("{EOS_TEXT}[INST]{line}[/INST]"))?
        };
        if m.toks.len() + ids.len() >= max_ctx {
            println!("context is full ({max_ctx} tokens); restart the chat");
            break;
        }
        let logits = match m.prefill(&ids) {
            Ok(l) => l,
            Err(e) => { println!("context is full ({} tokens: {e:#}); restart the chat", m.toks.len()); break; }
        };
        let left = max_ctx - m.toks.len();
        // A fresh sampler a turn (the penalties count this reply only), the random state going on from the last one.
        let (mut turn, mut last) = (Sampler { rng, ..smp.clone() }, Part::Text);
        let (.., full) = decode(&mut m, &tok, &mut turn, &mut Steer::new(&tok, budget), logits, n.min(left), |p, s| {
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
        if let Some(e) = full { println!("context is full ({} tokens: {e:#}); restart the chat", m.toks.len()); break; }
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

/// The most checkpoints `serve` keeps (about 32 MB of host memory each) and the spacing below which older ones are
/// thinned out: llama.cpp's `--ctx-checkpoints` and `--checkpoint-min-step` with a smaller cap.
const CKPT_CAP: usize = 8;
const CKPT_MIN_STEP: usize = 8192;

/// The checkpoints of the conversation in `serve`, after llama.cpp's server context checkpoints
/// (tools/server/server-context.cpp, `create_checkpoint` and `server_prompt::get_reuse`): each is the model's state
/// after a prefix of the tokens it holds, oldest first, with the logits there when it ends a prompt (as Inkling 2's
/// checkpoint of the last prompt keeps them), and the request that made it.
#[derive(Default, Clone)]
struct Ckpts(Vec<std::sync::Arc<(super::forward::Checkpoint, Option<Vec<f32>>, u64)>>);

impl Ckpts {
    /// The newest checkpoint `ids` starts with that leaves a token to read or kept its logits.
    fn best(&self, ids: &[u32]) -> Option<usize> {
        self.0.iter().rposition(|c| ids.starts_with(&c.0.toks) && (c.0.toks.len() < ids.len() || c.1.is_some()))
    }

    /// The first `n`, shared with these.
    fn first(&self, n: usize) -> Ckpts { Ckpts(self.0[..n].to_vec()) }

    /// The host memory they take; one that two conversations share counts for both.
    fn bytes(&self) -> usize { self.0.iter().map(|c| c.0.bytes() + c.1.as_ref().map_or(0, |l| 4 * l.len())).sum() }

    /// Add `c`, made by request `req`. As llama.cpp: of the older checkpoints that are not this request's, more than
    /// `CKPT_MIN_STEP` before `c` and not the oldest, only the newest of each `CKPT_MIN_STEP` span stays; then the
    /// oldest but the first go beyond `CKPT_CAP`, and one at the same token count is replaced.
    fn add(&mut self, c: super::forward::Checkpoint, logits: Option<Vec<f32>>, req: u64) {
        let n = c.toks.len();
        let keep = thin(&self.0.iter().map(|c| (c.0.toks.len(), c.2)).collect::<Vec<_>>(), n, req);
        let mut k = keep.into_iter();
        self.0.retain(|_| k.next().unwrap());
        // The first stays: it ends the beginning that another conversation may share.
        while self.0.len() >= CKPT_CAP { self.0.remove(1); }
        self.0.retain(|x| x.0.toks.len() != n);
        self.0.push(std::sync::Arc::new((c, logits, req)));
    }
}

/// How a conversation of tokens `have` with checkpoints `ckpts` can go on as the prompt `ids`: how many of its tokens stay,
/// and the checkpoint it goes back to for that (none: it goes on from its end).
fn goes_on(have: &[u32], ckpts: &Ckpts, ids: &[u32]) -> (usize, Option<usize>) {
    if have.len() < ids.len() && ids.starts_with(have) { return (have.len(), None); }
    ckpts.best(ids).map_or((0, None), |i| (ckpts.0[i].0.toks.len(), Some(i)))
}

/// A conversation that waits in host memory while the model serves another.
struct Parked { s: super::forward::Session, ckpts: Ckpts, owner: u64, waits: Option<std::time::Instant>, bytes: usize }

/// The parked conversations, the last used at the end, in at most `room` bytes (`--cache-ram`).
struct Lot { parked: Vec<Parked>, room: usize }

/// The RAM that parked conversations leave to the rest of the machine.
const LOT_SPARE: u64 = 2 << 30;
/// Shorter conversations are not parked: the recurrent states take 32 MB however few the tokens, which are soon read again.
const LOT_MIN: usize = 256;
/// A tool call nobody answered for this long counts no more.
const LOT_WAIT: std::time::Duration = std::time::Duration::from_secs(3600);

impl Lot {
    /// Keep a conversation, unless it is larger than the room by itself; others go (`victim`) when the room, or the machine's
    /// memory, runs out. `waits`: `Talk::waits`.
    fn push(&mut self, s: super::forward::Session, ckpts: Ckpts, owner: u64, waits: Option<std::time::Instant>) {
        let bytes = s.bytes() + ckpts.bytes();
        if bytes > self.room {
            crate::detail!("nemochonk: a conversation of {} tokens, {} MB, is not parked: --cache-ram is smaller", s.toks.len(), bytes >> 20);
            return;
        }
        // One that this one continues adds nothing.
        self.parked.retain(|p| p.owner != owner || !s.toks.starts_with(&p.s.toks));
        crate::detail!("nemochonk: parked a conversation of {} tokens, {} MB, beside {}", s.toks.len(), bytes >> 20, self.parked.len());
        self.parked.push(Parked { s, ckpts, owner, waits, bytes });
        while !self.parked.is_empty() && (self.parked.iter().map(|p| p.bytes).sum::<usize>() > self.room || crate::memory::available_ram().is_some_and(|a| a < LOT_SPARE)) {
            self.parked.remove(self.victim());
        }
    }

    /// The one to drop next: unused the longest, and one that waits for a tool's result only when all do. Its client comes back,
    /// while the subagents it may have started for that are done when their reply ends.
    fn victim(&self) -> usize {
        (0..self.parked.len()).min_by_key(|&i| self.parked[i].waits.is_some_and(|t| t.elapsed() < LOT_WAIT)).unwrap_or(0)
    }

    /// The conversation of `owner` that keeps the most of `ids`: its place, and what `goes_on` says.
    fn best(&self, ids: &[u32], owner: u64) -> Option<(usize, usize, Option<usize>)> {
        self.parked.iter().enumerate().filter(|(_, p)| p.owner == owner)
            .map(|(i, p)| { let (n, c) = goes_on(&p.s.toks, &p.ckpts, ids); (i, n, c) }).filter(|x| x.1 > 0).max_by_key(|x| x.1)
    }
}

/// The conversation in the model, or in one of its two seats: its checkpoints and the API key it belongs to.
#[derive(Default)]
struct Talk {
    ckpts: Ckpts,
    owner: u64,
    /// When its last reply ended with a tool call, whose result the next request brings.
    waits: Option<std::time::Instant>,
}

impl Talk {
    /// Make the model hold the longest start of `ids` that a conversation of `owner` has: the one in the model, or a
    /// parked one that takes its place. The one that leaves is parked. So is one that `ids` leaves before the end of its
    /// last prompt: that is another conversation with the same beginning (a system prompt), which gets a copy. After
    /// that end only the reply is dropped, which the next request of the same conversation may send back changed.
    /// Returns the tokens kept and, when they are all of `ids`, the logits after them.
    fn turn_to(&mut self, m: &mut NemoModel, lot: &mut Lot, ids: &[u32], owner: u64) -> (usize, Option<Vec<f32>>) {
        let waits = self.waits.take();
        let (live, back) = if self.owner == owner { goes_on(&m.toks, &self.ckpts, ids) } else { (0, None) };
        let other = lot.best(ids, owner).filter(|x| x.1 > live);
        let whole = |c: &Ckpts, i: usize| (c.0[i].0.toks.len(), c.0[i].1.clone().filter(|_| c.0[i].0.toks.len() == ids.len()));
        if live > 0 && other.is_none() {
            let Some(i) = back else { return (live, None) };
            if i + 1 == self.ckpts.0.len() || lot.room == 0 {
                m.restore(&self.ckpts.0[i].0);
            } else {
                let s = m.park();
                m.resume(s.at(&self.ckpts.0[i].0));
                lot.push(s, self.ckpts.clone(), owner, waits);
            }
            self.ckpts = self.ckpts.first(i + 1);
            return whole(&self.ckpts, i);
        }
        let next = other.map(|(at, n, back)| {
            let p = lot.parked.remove(at);
            match back {
                None => (p.s, p.ckpts, (n, None)),
                Some(i) => {
                    let (s, c, kept) = (p.s.at(&p.ckpts.0[i].0), p.ckpts.first(i + 1), whole(&p.ckpts, i));
                    if i + 1 < p.ckpts.0.len() { lot.parked.push(p); }
                    (s, c, kept)
                }
            }
        });
        let ckpts = std::mem::take(&mut self.ckpts);
        if lot.room > 0 && m.toks.len() >= LOT_MIN { let s = m.park(); lot.push(s, ckpts, self.owner, waits); } else { m.reset(); }
        self.owner = owner;
        let Some((s, c, kept)) = next else { return (0, None) };
        m.resume(s);
        self.ckpts = c;
        kept
    }
}

/// Which of the checkpoints `have` (token count, request; oldest first) stay when request `req` adds one at `n` (`Ckpts::add`).
fn thin(have: &[(usize, u64)], n: usize, req: u64) -> Vec<bool> {
    let mut keep = vec![true; have.len()];
    let mut next = n;
    for (i, &(at, r)) in have.iter().enumerate().rev() {
        keep[i] = r == req || i == 0 || at + CKPT_MIN_STEP >= n || at + CKPT_MIN_STEP <= next;
        if keep[i] { next = at; }
    }
    keep
}

/// Where `serve` takes checkpoints in a prompt `ids` it reads from `keep` on, as llama.cpp places them: at the start
/// of the last user or tool message, 4 tokens before the end (that much of a prompt's tail can change in the next
/// request: the logits then come from 4 tokens), and at its end. Unlike there, a piece of a few tokens runs on the host
/// path here, at several decode tokens' time, so a split needs `CKPT_MIN_PIECE` tokens on both sides, and the one
/// before the end, which leaves 4 tokens for the host path, only pays
/// when it saves reading `CKPT_MIN_STEP` tokens again (the template does not change a turn's tail: the next turn
/// extends `[/INST]` or `[/TOOL_RESULTS]`, which the checkpoint at the end covers).
fn ckpt_points(tok: &Tokenizer, ids: &[u32], keep: usize) -> Vec<usize> {
    let starts = ["[INST]", "[TOOL_RESULTS]"].map(|t| tok.token_id(t));
    let mut at = keep;
    let mut p = vec![];
    // A short message after a long beginning that is new: other conversations may share that beginning (a system prompt, tools).
    let long = |u: usize| u >= at + CKPT_SHARED;
    if let Some(u) = ids.iter().rposition(|t| starts.contains(&Some(*t))) && u >= at + CKPT_MIN_PIECE && (u + CKPT_MIN_PIECE <= ids.len() || long(u)) { p.push(u); at = u; }
    if let Some(e) = ids.len().checked_sub(4) && e >= at + CKPT_MIN_STEP { p.push(e); }
    if ids.len() > keep { p.push(ids.len()); }
    p
}

/// The shortest piece of a prompt that `serve` splits off for a checkpoint (`ckpt_points`).
const CKPT_MIN_PIECE: usize = 64;
/// From this many new tokens before the last message on, the message may be shorter than that.
const CKPT_SHARED: usize = 2048;

/// The chat of `rustingstrata serve` for NemoChonk Nano (see `serve::Shared`) and how many
/// requests it answers at once: two with `parallel` above 1 where the card takes two conversations (`NemoModel::open_second`), each in its
/// own seat (`room.rs`), else one. JSON or SSE, the request's sampling over the server's `smp`, `thinking_budget` over `budget`. The text between `[THINK]` and
/// `[/THINK]` arrives as `reasoning_content`, `[TOOL_CALLS]` as `tool_calls`; images need a projector (`mmproj`). The recurrent state
/// cannot be cut back, so the prompt is read on from the model's state when it starts with every token fed so far,
/// else in fast mode from the newest checkpoint it starts with (`Ckpts`; a client need not send `reasoning_content`
/// back), else from the start. In fast mode the conversations of earlier requests wait in up to `cache_ram` bytes of host memory and
/// go on the same way (`Talk`).
#[allow(clippy::too_many_arguments)]
pub fn serve<'a>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str, smp: Sampler, seed: Option<u64>, budget: usize, think_default: bool, mtp: Option<&'a Gguf>, mmproj: Option<&std::path::Path>, cache_ram: usize, parallel: usize) -> Result<(crate::serve::Shared<'a>, usize)> {
    use serde_json::json;
    gpu_defaults();
    let mut m = open_model(g, mtp)?;
    // Before the warm-up: with `--fixed-experts` that settles what the experts have room for.
    let seats = if parallel > 1 && m.open_second() { 2 } else { 1 };
    if parallel > seats {
        if seats == 2 { crate::say!("nemochonk answers at most two requests at once: --parallel counts as 2"); }
        else { crate::say!("warning: nemochonk answers two requests at once only in fast mode where the card chooses the experts (STRATA_NEMO_FAST=1, Vulkan or HIP): --parallel is ignored"); }
    }
    crate::serve::warm_up(tok, |ids| { if let Err(e) = m.prefill(ids) { crate::say!("warm-up: {e:#}"); } m.reset(); })?;
    m.hold_experts();
    super::forward::LOADED.store(true, std::sync::atomic::Ordering::Relaxed);
    let max_ctx = m.cfg.n_ctx;
    let images = Images::open(mmproj, &m)?;
    if let Some(p) = &images.projector { p.prepare(); }
    // The number of the request, which its checkpoints keep (`Ckpts::add`).
    let count = std::sync::atomic::AtomicU64::new(0);
    // Checkpoints split a prompt into pieces, which round differently: fast mode only.
    let keeps = super::forward::fast();
    let room = room::Room::new(m, images, seats, if keeps { cache_ram } else { 0 });
    Ok((std::sync::Arc::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
        let req = count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let mut smp = request_sampler(&smp, q, tok, name, seed)?;
        let mut steer = Steer::for_request(tok, q, budget)?;
        let text = render(&q.messages, &q.tools, effort(q.think.or(Some(think_default)), q.reasoning_effort.as_deref()))?;
        steer.think_open = continues_thinking(&q.messages);
        // Its images stay with the request: the next one's replace them in `Images`.
        let (found, rows) = if q.messages.iter().all(|msg| msg.images.is_empty()) { Default::default() } else {
            let f = &mut *room.lock();
            // The card may have begun the next step of a reply.
            f.m.ahead_end();
            (f.images.encode(&mut f.m, q.messages.iter().flat_map(|msg| &msg.images))?, f.images.rows.clone())
        };
        let ids = image_prompt(tok, tok.encode(&text)?, &found)?;
        ensure!(!ids.is_empty(), "cannot encode prompt");
        ensure!(ids.len() < max_ctx, "{}", crate::serve::too_long(ids.len(), max_ctx));
        if q.stream && !q.head_sent { let _ = write!(c, "{}", crate::serve::sse_head(c)); }
        q.head_out.set(q.stream);
        let (mut chair, keep, logits, t, prefill_s, d0) = crate::serve::read_prompt(c, q, name, ids.len(), || -> Result<_> {
            let (chair, mut f) = room.take_seat(&ids, q.owner)?;
            let t = std::time::Instant::now();
            q.taken.set(Some(t));
            let (keep, mut logits) = f.begin(chair.i, &ids, q.owner);
            crate::term::reused(keep);
            // Whatever the model still reads is part of this prompt now.
            f.m.set_images(rows.iter().map(|(&h, r)| (h, r.clone())));
            // The prompt goes in pieces that end where a checkpoint is taken.
            let mut at = keep;
            f.m.expect_prompt(ids.len());
            for p in if keeps { ckpt_points(tok, &ids, keep) } else { vec![ids.len()] } {
                let l = loop {
                    let n = f.piece(chair.i, p - at);
                    let l = read(&mut f.m, &ids[at..at + n], ids.len())?;
                    at += n;
                    if at == p { break l; }
                    f = room.pause(f, chair.i);
                };
                let end = p == ids.len();
                if keeps { let c = f.m.checkpoint(); f.ckpts(chair.i).add(c, end.then(|| l.clone()), req); }
                if end { logits = Some(l); }
            }
            // With a seed, and without sampling, the same request gives the same reply: no drafts by the clock then.
            f.m.begin_drafts(q.seed.or(seed).is_none() && smp.temp > 0.0);
            f.reply(chair.i);
            let d0 = f.m.drafts();
            drop(f);
            Ok((chair, keep, logits.expect("nemochonk: the prompt's logits"), t, t.elapsed().as_secs_f64(), d0))
        })?;
        let n = q.max_tokens.unwrap_or(usize::MAX).min(max_ctx - ids.len());
        let chunk = |d: serde_json::Value, fin: Option<&str>| json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]});
        let mut hold = crate::chat::Hold::new(false, q.stop.clone());
        let mut alive = std::time::Instant::now();
        let (mut reasoning, mut bodies) = (String::new(), Vec::<String>::new());
        let (out, stopped, full) = decode(&mut chair, tok, &mut smp, &mut steer, logits, n, |p, s| match p {
            Part::Think => {
                reasoning += s;
                !q.stream || write!(c, "data: {}\n\n", chunk(json!({"reasoning_content": s}), None)).is_ok()
            }
            // held back until the reply ends: the calls go out parsed
            Part::Call => {
                if s.is_empty() { bodies.push(String::new()); } else { *bodies.last_mut().unwrap() += s; }
                !q.stream || crate::serve::held(c, &mut alive)
            }
            Part::Text => {
                let t = hold.push(s);
                (!q.stream || if t.is_empty() { crate::serve::held(c, &mut alive) } else { write!(c, "data: {}\n\n", chunk(json!({"content": t}), None)).is_ok() }) && !hold.stopped
            }
        });
        let (d1, held) = chair.counts();
        let (calls, mut done) = reply_calls(&bodies, q, stopped || hold.stopped);
        if calls.is_some() { chair.waits(); }
        // The next request can have the seat while this one writes the rest.
        drop(chair);
        if let Some(e) = full { crate::say!("request: the reply ends at {held} tokens of context: {e:#}"); }
        // calls that do not parse (or were not asked for) stay in the answer as the model wrote them
        let mut tail = String::new();
        if calls.is_none() && !bodies.is_empty() {
            tail += hold.push(&bodies.iter().map(|b| format!("{CALLS}{b}")).collect::<String>());
            if hold.stopped { done = "stop"; }
        }
        tail += hold.rest();
        let calls_json = |calls: &[(String, String)], stream: bool| -> Vec<serde_json::Value> {
            calls.iter().enumerate().map(|(k, (f, a))| {
                let mut c = json!({"id": crate::serve::call_id(), "type": "function", "function": {"name": f, "arguments": a}});
                if stream { c["index"] = k.into(); }
                c
            }).collect()
        };
        let d = crate::serve::Done { prompt: ids.len(), cached: keep, completion: out.len(), prefill_s, finish: done,
                                       drafts: crate::serve::draft_delta(crate::serve::draft_kind(crate::serve::DraftModel::Mtp, false), d0, d1) };
        let timings = d.timings(t);
        let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(), "prompt_tokens_details": {"cached_tokens": keep}});
        if q.stream {
            if !tail.is_empty() { let _ = write!(c, "data: {}\n\n", chunk(json!({"content": tail}), None)); }
            if let Some(x) = &calls { let _ = write!(c, "data: {}\n\n", chunk(json!({"tool_calls": calls_json(x, true)}), None)); }
            let mut last = chunk(json!({}), Some(done));
            last["usage"] = usage.clone();
            last["timings"] = timings;
            let _ = write!(c, "data: {last}\n\n");
            if q.include_usage { let _ = write!(c, "data: {}\n\n", json!({"object": "chat.completion.chunk", "model": name, "choices": [], "usage": usage})); }
            let _ = write!(c, "data: [DONE]\n\n");
        } else {
            // the whitespace before a call is not part of the answer; a text-only reply stays as written
            let content = if calls.is_some() { hold.text.trim_end() } else { hold.text.as_str() };
            let mut message = json!({"role": "assistant", "content": if content.is_empty() && calls.is_some() { None } else { Some(content) }});
            if let Some(x) = &calls { message["tool_calls"] = calls_json(x, false).into(); }
            if !reasoning.is_empty() { message["reasoning_content"] = reasoning.into(); }
            let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": done}], "usage": usage, "timings": timings});
            crate::serve::send(c, "200 OK", "application/json", &b.to_string());
        }
        Ok(d)
    }), seats))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoints_thin_out_as_llama_cpp() {
        // This request's stay, the oldest stays, the ones within a step of the new one stay; before that only the
        // newest of each step does.
        let s = CKPT_MIN_STEP;
        assert_eq!(thin(&[(100, 1), (200, 1), (300, 1), (s + 400, 1), (3 * s, 2)], 3 * s + 10, 2), [true, false, true, true, true]);
        assert_eq!(thin(&[(100, 1), (s + 50, 1), (s + 60, 1)], 3 * s, 3), [true, false, true]);
        assert_eq!(thin(&[(5, 1), (6, 1)], 7, 2), [true, true]);
        assert!(thin(&[], 7, 2).is_empty());
    }

    #[test]
    fn a_prompt_takes_the_conversation_that_keeps_the_most_of_it() {
        use crate::nemochonk::forward::{Checkpoint, Session};
        let ck = |toks: &[u32], logits: bool| { let mut c = Ckpts::default(); c.add(Checkpoint::bare(toks), logits.then(Vec::new), 1); c };
        let ids: Vec<u32> = (0..100).collect();
        // From the end; from a checkpoint; a whole prompt only where its logits were kept; not at all.
        assert_eq!(goes_on(&ids[..60], &ck(&ids[..50], false), &ids), (60, None));
        assert_eq!(goes_on(&[&ids[..60], &[7]].concat(), &ck(&ids[..50], false), &ids), (50, Some(0)));
        assert_eq!(goes_on(&ids, &ck(&ids, false), &ids), (0, None));
        assert_eq!(goes_on(&ids, &ck(&ids, true), &ids), (100, Some(0)));
        assert_eq!(goes_on(&[9, 9], &ck(&[9], true), &ids), (0, None));
        // After many turns a conversation can still share its beginning.
        let mut many = Ckpts::default();
        for (req, n) in (10..).step_by(4).take(2 * CKPT_CAP).enumerate() { many.add(Checkpoint::bare(&ids[..n]), None, req as u64); }
        assert_eq!((many.0.len(), many.0[0].0.toks.len(), many.0.last().unwrap().0.toks.len()), (CKPT_CAP, 10, 10 + 4 * (2 * CKPT_CAP - 1)));
        assert_eq!(goes_on(&ids[..90], &many, &[&ids[..12], &[7, 7]].concat()), (10, Some(0)));
        let mut lot = Lot { parked: vec![], room: 1 << 20 };
        lot.push(Session::bare(&ids[..20]), Ckpts::default(), 1, None);
        lot.push(Session::bare(&ids[..40]), Ckpts::default(), 2, None);
        lot.push(Session::bare(&[5, 6]), Ckpts::default(), 1, None);
        assert_eq!(lot.best(&ids, 1), Some((0, 20, None)));
        assert_eq!(lot.best(&ids, 2), Some((1, 40, None)), "a key goes on with its own conversations");
        assert_eq!(lot.best(&ids, 3), None);
        // The same conversation again, longer: the shorter one goes, the other key's stays.
        lot.push(Session::bare(&ids[..50]), Ckpts::default(), 1, None);
        assert_eq!(lot.parked.iter().map(|p| (p.s.toks.len(), p.owner)).collect::<Vec<_>>(), [(40, 2), (2, 1), (50, 1)]);
        // Room for the newest alone.
        lot.room = 4 * 60;
        lot.push(Session::bare(&[8; 30]), Ckpts::default(), 1, None);
        assert_eq!(lot.parked.iter().map(|p| p.s.toks.len()).collect::<Vec<_>>(), [30]);
    }

    #[test]
    fn parked_conversations_make_room() {
        use crate::nemochonk::forward::Session;
        let now = std::time::Instant::now();
        let held = |lot: &Lot| lot.parked.iter().map(|p| p.s.toks[0]).collect::<Vec<_>>();
        let push = |lot: &mut Lot, tok: u32, n: usize, waits| lot.push(Session::bare(&vec![tok; n]), Ckpts::default(), 1, waits);
        // Room for 60 tokens. One that is too long alone is not kept, and neither the others nor its own beginning go for it.
        let mut lot = Lot { parked: vec![], room: 4 * 60 };
        for t in [1, 2, 3] { push(&mut lot, t, 20, None); }
        push(&mut lot, 3, 61, None);
        assert_eq!(held(&lot), [1, 2, 3]);
        // An agent that waits for its subagents' results stays; they go one after the other, the last one too.
        let mut lot = Lot { parked: vec![], room: 4 * 60 };
        push(&mut lot, 1, 30, Some(now));
        for t in [2, 3] { push(&mut lot, t, 30, None); }
        assert_eq!(held(&lot), [1, 3]);
        push(&mut lot, 4, 40, None);
        assert_eq!(held(&lot), [1]);
        // Where all wait, the oldest goes.
        for t in [5, 6] { push(&mut lot, t, 30, Some(now)); }
        assert_eq!(held(&lot), [5, 6]);
        // One that has waited for too long counts as the others do.
        if let Some(old) = now.checked_sub(LOT_WAIT) {
            let mut lot = Lot { parked: vec![], room: 4 * 60 };
            push(&mut lot, 1, 30, Some(old));
            for t in [2, 3] { push(&mut lot, t, 30, None); }
            assert_eq!(held(&lot), [2, 3]);
        }
    }

    // The strings below come from rendering the GGUF's `tokenizer.chat_template` with jinja2
    // (`bos_token` `<s>`, `eos_token` `</s>`).
    #[test]
    fn template_matches_the_gguf() {
        let m = |r: &str, c: &str| Msg::new(r, c);
        let r = |msgs: &[Msg], e: &str| render(msgs, &[], e).unwrap();
        assert_eq!(r(&[m("user", "hi")], "low"),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]hi[/INST]");
        assert_eq!(r(&[m("system", "S"), m("user", "hi")], "low"),
            "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]hi[/INST]");
        assert_eq!(r(&[m("system", "S"), m("user", "q"), m("assistant", "a"), m("user", "q2")], "low"),
            "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]q[/INST]a</s>[INST]q2[/INST]");
        for e in ["low", "high", "max"] {
            assert_eq!(r(&[m("user", "hi")], e), format!("<s>[MODEL_SETTINGS]{{\"reasoning_effort\": \"{e}\"}}[/MODEL_SETTINGS][INST]hi[/INST]"));
        }
        // The template raises on any other level (`effort` maps the API's levels first).
        for e in ["medium", "none", "xhigh", ""] {
            assert!(render(&[m("user", "hi")], &[], e).is_err(), "{e:?}");
        }
        assert!(render(&[m("user", "a"), m("system", "b")], &[], "low").is_err());
        // An image is [IMG] where it stands among the parts, without a separator.
        let parts = |role: &str| Msg::from_json(&serde_json::from_str::<Json>(&format!(r#"{{"role": "{role}", "content": [{{"type": "text", "text": "a"}},
            {{"type": "image_url", "image_url": {{"url": "data:image/png;base64,AA=="}}}}, {{"type": "text", "text": "b\nc"}}]}}"#)).unwrap()).unwrap();
        assert_eq!(r(&[parts("user")], "low"), "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]a[IMG]b\nc[/INST]");
        assert!(render(&[parts("system"), m("user", "a")], &[], "low").is_err());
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

    /// `<image>` in a typed prompt is where an image goes, else all go before it; each takes its rows and an end token.
    #[test]
    fn typed_prompts_take_images() {
        assert_eq!(with_images("no picture", 0), "no picture");
        assert_eq!(with_images("a <image> stays text", 0), "a <image> stays text");
        assert_eq!(with_images("what is this?", 2), "[IMG][IMG]what is this?");
        assert_eq!(with_images("this: <image>, and that: <image>?", 2), "this: [IMG], and that: [IMG]?");
        let tok = tekken();
        let ids = |s: &str| tok.encode(s).unwrap();
        let end = tok.token_id("[IMG_END]").unwrap();
        let rows = |hash, n| crate::nemochonk::forward::image_ids(hash, n).chain([end]).collect::<Vec<_>>();
        let prompt = |s: &str, images: &[(u64, usize)]| image_prompt(&tok, ids(&with_images(s, images.len())), images);
        assert_eq!(prompt("one", &[]).unwrap(), ids("one"));
        assert_eq!(prompt("one", &[(7, 3)]).unwrap(), [rows(7, 3), ids("one")].concat());
        assert_eq!(prompt("[INST]<image><image>[/INST]", &[(7, 3), (9, 2)]).unwrap(), [ids("[INST]"), rows(7, 3), rows(9, 2), ids("[/INST]")].concat());
        // One place for two images, and two for one.
        assert!(prompt("<image>", &[(7, 3), (9, 2)]).is_err());
        assert!(prompt("<image><image>", &[(7, 3)]).is_err());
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
        let rendered = render(&[Msg::new("system", "S"), Msg::new("user", "q"), Msg::new("assistant", "a"), Msg::new("user", "q2")], &[], "low").unwrap();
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

    fn msgs(j: &str) -> Vec<Msg> {
        match serde_json::from_str::<Json>(j).unwrap() { Json::Arr(a) => a.iter().map(|m| Msg::from_json(m).unwrap()).collect(), _ => unreachable!() }
    }
    fn tools(j: &str) -> Vec<Json> {
        match serde_json::from_str::<Json>(j).unwrap() { Json::Arr(a) => a.iter().map(|t| crate::chat::tool_def(t).unwrap()).collect(), _ => unreachable!() }
    }

    /// The prompts of llama-server's `/apply-template` (`--jinja`, the GGUF's template, its Ministral 3 handler) for the
    /// same messages, with the BOS it adds when it tokenizes.
    #[test]
    fn template_matches_llama_cpp() {
        assert_eq!(render(&msgs(r#"[{"role":"user","content":"Hallo, wie geht's?"}]"#), &[], "high").unwrap(),
            r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hallo, wie geht's?[/INST]"#);
        let m = msgs(r#"[{"role":"system","content":"S"},{"role":"user","content":"q1"},{"role":"assistant","content":"a1","reasoning_content":"r1"},{"role":"user","content":"q2"},{"role":"assistant","content":"a2"},{"role":"user","content":"q3"}]"#);
        assert_eq!(render(&m, &[], "max").unwrap(),
            r#"<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]q1[/INST][THINK]r1[/THINK]a1</s>[INST]q2[/INST]a2</s>[INST]q3[/INST]"#);
        let m = msgs(r#"[{"role":"user","content":"Wetter in Berlin?"},{"role":"assistant","content":"","reasoning_content":"need tool","tool_calls":[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Berlin\", \"days\": 2}"}}]},{"role":"tool","tool_call_id":"call_0","content":"sonnig, 5 Grad"},{"role":"assistant","content":"Sonnig, 5 Grad."},{"role":"user","content":"und morgen?"}]"#);
        let t = tools(r#"[{"type":"function","function":{"name":"get_weather","description":"Weather <now> & 'later' für Städte","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City"},"days":{"type":"integer","minimum":1,"default":1}},"required":["city"]}}},{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}]"#);
        assert_eq!(render(&m, &t, "high").unwrap(), r#"<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_weather", "description": "Weather <now> & 'later' für Städte", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City"}, "days": {"type": "integer", "minimum": 1, "default": 1}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "ping", "description": "", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Wetter in Berlin?[/INST][THINK]need tool[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Berlin", "days": 2}</s>[TOOL_RESULTS]sonnig, 5 Grad[/TOOL_RESULTS]Sonnig, 5 Grad.</s>[INST]und morgen?[/INST]"#);
        let m = msgs(r#"[{"role":"user","content":"a"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"x\":1,\"y\":[1.5,\"z\"]}"}},{"id":"c2","type":"function","function":{"name":"g","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":"r1"},{"role":"tool","tool_call_id":"c2","content":"r2"}]"#);
        let t = tools(r#"[{"type":"function","function":{"name":"f","description":"F","parameters":{"type":"object","properties":{"x":{"type":"number"}}}}},{"type":"function","function":{"name":"g","description":"G","parameters":{}}}]"#);
        assert_eq!(render(&m, &t, "high").unwrap(), r#"<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "F", "parameters": {"type": "object", "properties": {"x": {"type": "number"}}}}}, {"type": "function", "function": {"name": "g", "description": "G", "parameters": {}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[/INST][TOOL_CALLS]f[ARGS]{"x": 1, "y": [1.5, "z"]}[TOOL_CALLS]g[ARGS]{}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]"#);
        // an empty reasoning_content adds no thinking block
        let m = msgs(r#"[{"role":"system","content":"Ä <x> & \"q\""},{"role":"user","content":"hi"},{"role":"assistant","content":"ok","reasoning_content":""},{"role":"user","content":"again"}]"#);
        assert_eq!(render(&m, &[], "high").unwrap(), r#"<s>[SYSTEM_PROMPT]Ä <x> & "q"[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]hi[/INST]ok</s>[INST]again[/INST]"#);
        // an earlier answer with reasoning and no text keeps its thinking block (llama.cpp)
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"","reasoning_content":"r"},{"role":"user","content":"q2"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]q[/INST][THINK]r[/THINK]</s>[INST]q2[/INST]"));
        assert!(render(&msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":""},{"role":"user","content":"q2"}]"#), &[], "high").is_err());
        // an assistant message last is continued: its reasoning alone stays open, with text the block is closed
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"","reasoning_content":"r"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]q[/INST][THINK]r") && continues_thinking(&m));
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"a","reasoning_content":"r"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]q[/INST][THINK]r[/THINK]a") && !continues_thinking(&m));
        let m = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"a"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]q[/INST][THINK][/THINK]a"));
        // the calls of a Msg built in code
        let mut a = Msg::new("assistant", "");
        a.calls = vec![crate::chat::Call { name: "f".into(), args: serde_json::from_str("{}").unwrap() }];
        assert!(render(&[Msg::new("user", "u"), a], &[], "high").unwrap().ends_with("[INST]u[/INST][TOOL_CALLS]f[ARGS]{}</s>"));
    }

    /// Content given as a list of parts: the template joins their texts without a separator (llama-server
    /// `/apply-template` on the same messages); the prompt's tokens (its `/tokenize` of that prompt with the BOS: 80).
    #[test]
    fn parts_and_count() {
        let body = r#"{"messages":[{"role":"system","content":[{"type":"text","text":"Sei kurz."},{"type":"text","text":" Antworte auf Deutsch."}]},{"role":"user","content":[{"type":"text","text":"Wie spät"},{"type":"text","text":" ist es?"}]}],"tools":[{"type":"function","function":{"name":"clock","description":"Uhrzeit","parameters":{"type":"object","properties":{"tz":{"type":"string"}}}}}]}"#;
        let q = crate::serve::chat_request(body.as_bytes()).unwrap();
        assert_eq!(render(&q.messages, &q.tools, "high").unwrap(), r#"<s>[SYSTEM_PROMPT]Sei kurz. Antworte auf Deutsch.[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{"type": "function", "function": {"name": "clock", "description": "Uhrzeit", "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Wie spät ist es?[/INST]"#);
        let m = msgs(r#"[{"role":"user","content":"a"},{"role":"assistant","content":[{"type":"text","text":"x"},{"type":"text","text":"y"}]},{"role":"user","content":"q"}]"#);
        assert!(render(&m, &[], "high").unwrap().ends_with("[INST]a[/INST]xy</s>[INST]q[/INST]"));
        let tok = tekken();
        assert_eq!(tok.encode(&render(&q.messages, &q.tools, "high").unwrap()).unwrap().len(), 80);
    }

    #[test]
    fn tool_call_parts() {
        let tok = tekken();
        let r = split(&tok, r#"[THINK]need weather[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "München"}[TOOL_CALLS]ping[ARGS]{}"#);
        assert_eq!(r, [(Part::Think, "need weather".into()), (Part::Call, r#"get_weather[ARGS]{"city": "München"}"#.into()), (Part::Call, "ping[ARGS]{}".into())]);
        let bodies: Vec<String> = r[1..].iter().map(|x| x.1.clone()).collect();
        assert_eq!(parse_calls(&bodies, &[], true), Some(vec![("get_weather".into(), r#"{"city": "München"}"#.into()), ("ping".into(), "{}".into())]));
        // [TOOL_CALLS] also ends the reasoning
        assert_eq!(split(&tok, "[THINK]r[TOOL_CALLS]f[ARGS]{}"), [(Part::Think, "r".into()), (Part::Call, "f[ARGS]{}".into())]);
    }

    #[test]
    fn tool_calls_parse() {
        let b = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let tools = tools(r#"[{"type":"function","function":{"name":"get_weather","parameters":{}}},{"type":"function","function":{"name":"g","parameters":{}}}]"#);
        assert_eq!(parse_calls(&b(&[r#"get_weather[ARGS]{"city": "Berlin"}"#]), &tools, true), Some(vec![("get_weather".into(), r#"{"city": "Berlin"}"#.into())]));
        // a [TOOL_CALLS] inside a string is text: the calls are split at the token, not here
        assert_eq!(parse_calls(&b(&[r#"get_weather[ARGS]{"city": "[TOOL_CALLS]x"} "#, "g[ARGS]{}"]), &tools, true),
            Some(vec![("get_weather".into(), r#"{"city": "[TOOL_CALLS]x"}"#.into()), ("g".into(), "{}".into())]));
        assert_eq!(parse_calls(&b(&["get_weather[ARGS]{}", "g[ARGS]{}"]), &tools, false), Some(vec![("get_weather".into(), "{}".into())]));
        assert_eq!(parse_calls(&b(&[r#"get_weather[ARGS]{"x": "#]), &tools, true), None);
        assert_eq!(parse_calls(&b(&["get_weather[ARGS][1, 2]"]), &tools, true), None);
        assert_eq!(parse_calls(&b(&["unknown[ARGS]{}"]), &tools, true), None);
        assert_eq!(parse_calls(&b(&["[ARGS]{}"]), &tools, true), None);
        assert_eq!(parse_calls(&b(&["get_weather{}"]), &tools, true), None);
        assert_eq!(parse_calls(&[], &tools, true), None);
        // closing braces too many are dropped, anything else after the object is not
        assert_eq!(parse_calls(&b(&["g[ARGS]{}", r#"get_weather[ARGS]{"at": {"city": "Berlin"}}} }"#]), &tools, true),
            Some(vec![("g".into(), "{}".into()), ("get_weather".into(), r#"{"at": {"city": "Berlin"}}"#.into())]));
        assert_eq!(parse_calls(&b(&[r#"get_weather[ARGS]{"city": "Berlin"}, "days": 2}"#]), &tools, true), None);
    }

    /// A reply of two calls cut after each of its tokens: the finished calls stand, the one it broke off in is dropped.
    #[test]
    fn cut_reply_keeps_its_finished_calls() {
        let tok = tekken();
        let q = |extra: &str| crate::serve::chat_request(format!(r#"{{"messages":[{{"role":"user","content":"x"}}],"tools":[{{"type":"function","function":{{"name":"get_weather","parameters":{{}}}}}},{{"type":"function","function":{{"name":"ping","parameters":{{}}}}}}]{extra}}}"#).as_bytes()).unwrap();
        let ids = tok.encode(r#"[TOOL_CALLS]ping[ARGS]{}[TOOL_CALLS]get_weather[ARGS]{"city": "München"}"#).unwrap();
        let second = ids.iter().rposition(|&t| Some(t) == tok.token_id(CALLS)).unwrap();
        // the call bodies as `serve` collects them
        let bodies = |ids: &[u32]| {
            let (mut parts, mut b) = (Parts::new(&tok), Vec::<String>::new());
            for &t in ids { parts.push(&tok, t, &mut |_, s| { if s.is_empty() { b.push(String::new()); } else { *b.last_mut().unwrap() += s; } true }); }
            b
        };
        let ping = ("ping".to_string(), "{}".to_string());
        for n in second + 1..ids.len() {
            assert_eq!(reply_calls(&bodies(&ids[..n]), &q(""), false), (Some(vec![ping.clone()]), "length"), "cut after {n} tokens");
            assert_eq!(reply_calls(&bodies(&ids[..n]), &q(""), true), (Some(vec![ping.clone()]), "tool_calls"));
        }
        let both = Some(vec![ping.clone(), ("get_weather".into(), r#"{"city": "München"}"#.into())]);
        assert_eq!(reply_calls(&bodies(&ids), &q(""), false), (both.clone(), "tool_calls"));
        assert_eq!(reply_calls(&bodies(&ids), &q(""), true), (both, "tool_calls"));
        // the one call asked for is whole
        assert_eq!(reply_calls(&bodies(&ids[..second + 1]), &q(r#","parallel_tool_calls":false"#), false), (Some(vec![ping]), "tool_calls"));
        // no finished call, or a last call that is malformed rather than cut: the reply is text
        assert_eq!(reply_calls(&bodies(&ids[second..ids.len() - 1]), &q(""), false), (None, "length"));
        assert_eq!(reply_calls(&["ping[ARGS]{}".into(), "nope[ARGS]{}".into()], &q(""), true), (None, "stop"));
        assert_eq!(reply_calls(&bodies(&ids), &q(r#","tool_choice":"none""#), true), (None, "stop"));
        assert_eq!(reply_calls(&[], &q(""), true), (None, "stop"));
    }

    /// `decode`'s forcing without a model: the "model" prefers `script[i]` at step i (logit 10, the rest 0).
    fn steered(tok: &Tokenizer, steer: &mut Steer, smp: &mut Sampler, script: &[u32]) -> Vec<u32> {
        let mut parts = Parts::new(tok);
        if steer.think_open { (parts.part, parts.first) = (Part::Think, false); }
        let mut out = vec![];
        for (i, &want) in script.iter().enumerate() {
            let mut logits = vec![0f32; tok.vocab_size()];
            logits[want as usize] = 10.0;
            let t = match steer.next(i, parts.part, &mut logits) {
                Some(t) => { smp.note(t as usize); t }
                None => smp.pick(&logits).unwrap() as u32,
            };
            out.push(t);
            let was = parts.part;
            parts.push(tok, t, &mut |_, _| true);
            steer.took(t, was, parts.part, smp);
        }
        out
    }

    #[test]
    fn budget_and_tool_choice() {
        let tok = tekken();
        let id = |t: &str| tok.token_id(t).unwrap();
        let (think, end, calls, args, eos) = (id(THINK), id(THINK_END), id(CALLS), id(ARGS), 2);
        let words = tok.encode(" a b c d e f").unwrap();
        // the budget: three reasoning tokens, then [/THINK] forced and the answer goes on
        let script: Vec<u32> = [think].into_iter().chain(words.iter().copied()).collect();
        let out = steered(&tok, &mut Steer::new(&tok, 3), &mut Sampler::greedy(), &script);
        assert_eq!(out[..5], [think, words[0], words[1], words[2], end]);
        assert_eq!(out[5..], script[5..]);
        let req = |extra: &str| crate::serve::chat_request(format!(r#"{{"messages":[{{"role":"user","content":"x"}}],"tools":[{{"type":"function","function":{{"name":"get_weather","parameters":{{"type":"object","properties":{{"city":{{"type":"string"}}}},"required":["city"]}}}}}},{{"type":"function","function":{{"name":"ping","parameters":{{}}}}}}]{extra}}}"#).as_bytes()).unwrap();
        // a named function: after the think block its call starts, EOS held off before
        let q = req(r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#);
        let mut smp = Sampler::greedy();
        let mut st = Steer::for_request(&tok, &q, 0).unwrap();
        let script: Vec<u32> = [think, words[0], eos, end].into_iter().chain(std::iter::repeat_n(words[1], 8)).collect();
        let out = steered(&tok, &mut st, &mut smp, &script);
        let name = tok.encode("get_weather").unwrap();
        assert_eq!(out[..2], [think, words[0]]);
        assert_ne!(out[2], eos, "EOS before the forced call");
        let at = out.iter().position(|&t| t == calls).expect("a call");
        assert_eq!(out[at + 1..at + 1 + name.len()], name[..]);
        assert_eq!(out[at + 1 + name.len()], args);
        // the arguments follow the function's schema: the grammar is in place, and a word is not a JSON object
        assert!(smp.limit.is_some());
        let mut st = Steer::for_request(&tok, &q, 0).unwrap();
        let mut smp = Sampler::greedy();
        let script: Vec<u32> = [words[0]].into_iter().chain(std::iter::repeat_n(words[1], 3 + name.len())).collect();
        let out = steered(&tok, &mut st, &mut smp, &script);
        assert_eq!(out[0], calls, "no think block: the call starts at once");
        assert_ne!(*out.last().unwrap(), words[1], "the grammar refuses a word as arguments");
        assert!(tok.decode(&out[1 + name.len() + 1..]).unwrap().trim_start().starts_with("{"));
        // "required": [TOOL_CALLS] forced, the name is the model's
        let q = req(r#","tool_choice":"required""#);
        let out = steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut Sampler::greedy(), &[words[0], words[1]]);
        assert_eq!(out, [calls, words[1]]);
        // "none": the model cannot start a call; "auto": it may
        let q = req(r#","tool_choice":"none""#);
        assert_ne!(steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut Sampler::greedy(), &[calls])[0], calls);
        let q = req("");
        assert_eq!(steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut Sampler::greedy(), &[calls])[0], calls);
        // a sampler that does not take the argmax at step 0 (here a penalty on [THINK]) still starts the forced call,
        // and the reply does not run on with EOS banned
        let q = req(r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#);
        let mut smp = Sampler::greedy();
        (smp.presence, smp.hist) = (20.0, vec![think as usize]);
        let script: Vec<u32> = [think].into_iter().chain(std::iter::repeat_n(words[1], 3 + name.len())).collect();
        let out = steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut smp, &script);
        assert_eq!(out[0], calls, "the sampler's pick at step 0 is the call");
        assert_eq!(out[1..1 + name.len()], name[..]);
        assert_eq!(out[1 + name.len()], args);
        // [TOOL_CALLS] right in the reasoning, without [/THINK]: the named call's name and [ARGS] still follow
        let mut smp = Sampler::greedy();
        let script: Vec<u32> = [think, words[0], calls].into_iter().chain(std::iter::repeat_n(words[1], 3 + name.len())).collect();
        let out = steered(&tok, &mut Steer::for_request(&tok, &q, 0).unwrap(), &mut smp, &script);
        assert_eq!(out[..3], [think, words[0], calls]);
        assert_eq!(out[3..3 + name.len()], name[..]);
        assert_eq!(out[3 + name.len()], args);
        assert!(smp.limit.is_some(), "the arguments' grammar is in place");
        assert_ne!(*out.last().unwrap(), words[1], "the grammar refuses a word as arguments");
        // a continued reasoning: no call before the think block ends
        let mut st = Steer::for_request(&tok, &q, 0).unwrap();
        st.think_open = true;
        let out = steered(&tok, &mut st, &mut Sampler::greedy(), &[words[0], words[1]]);
        assert_eq!(out, [words[0], words[1]]);
        // a name outside the tools is an error
        assert!(Steer::for_request(&tok, &req(r#","tool_choice":{"type":"function","function":{"name":"nope"}}"#), 0).is_err());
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
        think_or_grammar(&mut smp, &tok, false);
        let t = smp.pick(&logits).unwrap() as u32;
        assert!(t != think && t != word, "the grammar refuses a word as the start of a JSON object");
        assert!(tok.decode(&[t]).unwrap().trim_start().starts_with('{'));
        let c = smp.limit.as_ref().unwrap();
        assert!(!c.waiting() && !c.allows(think));
        // argmax a word, penalised: the sampler takes [THINK], and the grammar waits for [/THINK]
        (logits[think as usize], logits[word as usize]) = (9.0, 10.0);
        let mut smp = request_sampler(&Sampler::greedy(), &q, &tok, "nemochonk", None).unwrap();
        (smp.presence, smp.hist) = (20.0, vec![word as usize]);
        think_or_grammar(&mut smp, &tok, false);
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
        let text = render(&[Msg::new("system", "You are helpful."), Msg::new("user", "Hi")], &[], "low").unwrap();
        assert_eq!(tok.encode(&text).unwrap(), [1, 17, 8683, 1907, 30469, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 25415, 4]);
    }
}
