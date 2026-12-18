//! Constrained decoding: `logit_bias` and llama.cpp's GBNF grammars (the request field `grammar`). A `Constraint`
//! changes the logits before a token is picked, greedy or sampled, and follows the tokens the reply gets.

use anyhow::{Context, bail, ensure};
use serde_json::Value;
use std::sync::Arc;

/// A `logit_bias` entry: a token id, or a text whose every token gets the bias (llama.cpp).
#[derive(Clone, Debug, PartialEq)]
pub enum BiasKey { Id(u32), Text(String) }

/// `logit_bias` as OpenAI (`{"<id>": bias}`) or llama.cpp (`[[id or text, bias or false], ...]`) sends it; a key
/// that is not a number is a text. A bias is in [-100, 100]; -100 and `false` ban the token.
pub fn parse_bias(v: &Value) -> anyhow::Result<Vec<(BiasKey, f32)>> {
    let key = |k: &Value| match k {
        Value::String(s) => Ok(s.parse().map_or_else(|_| BiasKey::Text(s.clone()), BiasKey::Id)),
        x => x.as_u64().and_then(|n| u32::try_from(n).ok()).map(BiasKey::Id).context("logit_bias: a key must be a token id or a text"),
    };
    let bias = |b: &Value| match b {
        Value::Bool(false) => Ok(f32::NEG_INFINITY),
        x => x.as_f64().filter(|f| (-100.0..=100.0).contains(f))
            .map(|f| if f <= -100.0 { f32::NEG_INFINITY } else { f as f32 }).context("logit_bias: a bias must be a number in [-100, 100] or false"),
    };
    match v {
        Value::Null => Ok(vec![]),
        Value::Object(o) => o.iter().map(|(k, b)| Ok((key(&Value::String(k.clone()))?, bias(b)?))).collect(),
        Value::Array(a) => a.iter().map(|e| match e.as_array().map(Vec::as_slice) {
            Some([k, b]) => Ok((key(k)?, bias(b)?)),
            _ => bail!("logit_bias: an entry must be [token, bias]"),
        }).collect(),
        _ => bail!("logit_bias must be an object or an array"),
    }
}

/// llama.cpp's `grammars/json.gbnf`: any JSON object (`response_format` `json_object`).
pub const JSON_GBNF: &str = r#"
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws

object ::=
  "{" ws (
            string ":" ws value
    ("," ws string ":" ws value)*
  )? "}" ws

array  ::=
  "[" ws (
            value
    ("," ws value)*
  )? "]" ws

string ::=
  "\"" (
    [^"\\\x7F\x00-\x1F] |
    "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}) # escapes
  )* "\"" ws

number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [0-9]{0,15})? ws

# Optional space: by convention, applied in this grammar after literal chars when allowed
ws ::= | " " | "\n" [ \t]{0,20}
"#;

/// The JSON rules a schema grammar uses (json.gbnf without its root).
const JSON_RULES: &str = r#"
value  ::= object | array | string | number | ("true" | "false" | "null") ws
object ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws
array  ::= "[" ws ( value ("," ws value)* )? "]" ws
string ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}) )* "\"" ws
number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [0-9]{0,15})? ws
integer ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ws
boolean ::= ("true" | "false") ws
null ::= "null" ws
ws ::= | " " | "\n" [ \t]{0,20}
"#;

/// JSON that keeps the order of an object's keys (`serde_json::Value` sorts them), so a schema's properties are
/// written in the order the schema gives.
#[derive(Debug)]
pub enum Json { Map(Vec<(String, Json)>), List(Vec<Json>), Leaf(Value) }

impl<'de> serde::Deserialize<'de> for Json {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Json, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = Json;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { f.write_str("JSON") }
            fn visit_bool<E>(self, b: bool) -> Result<Json, E> { Ok(Json::Leaf(b.into())) }
            fn visit_i64<E>(self, n: i64) -> Result<Json, E> { Ok(Json::Leaf(n.into())) }
            fn visit_u64<E>(self, n: u64) -> Result<Json, E> { Ok(Json::Leaf(n.into())) }
            fn visit_f64<E>(self, n: f64) -> Result<Json, E> { Ok(Json::Leaf(n.into())) }
            fn visit_str<E>(self, s: &str) -> Result<Json, E> { Ok(Json::Leaf(s.into())) }
            fn visit_unit<E>(self) -> Result<Json, E> { Ok(Json::Leaf(Value::Null)) }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut a: A) -> Result<Json, A::Error> {
                let mut v = vec![];
                while let Some(x) = a.next_element()? { v.push(x); }
                Ok(Json::List(v))
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut a: A) -> Result<Json, A::Error> {
                let mut v = vec![];
                while let Some(kv) = a.next_entry()? { v.push(kv); }
                Ok(Json::Map(v))
            }
        }
        d.deserialize_any(V)
    }
}

static NULL: Json = Json::Leaf(Value::Null);

impl Json {
    fn get_opt(&self, k: &str) -> Option<&Json> {
        match self { Json::Map(m) => m.iter().rev().find(|(n, _)| n == k).map(|(_, v)| v), _ => None }
    }
    pub fn get(&self, k: &str) -> &Json { self.get_opt(k).unwrap_or(&NULL) }
    fn str(&self) -> Option<&str> { if let Json::Leaf(Value::String(s)) = self { Some(s) } else { None } }
    fn null(&self) -> bool { matches!(self, Json::Leaf(Value::Null)) }
    fn opt(&self) -> Option<&Json> { (!self.null()).then_some(self) }
    /// The JSON text, keys in their order.
    fn text(&self) -> String {
        match self {
            Json::Leaf(v) => v.to_string(),
            Json::List(l) => format!("[{}]", l.iter().map(Json::text).collect::<Vec<_>>().join(",")),
            Json::Map(m) => format!("{{{}}}", m.iter().map(|(k, v)| format!("{}:{}", Value::from(k.as_str()), v.text())).collect::<Vec<_>>().join(",")),
        }
    }
    /// A JSON pointer (RFC 6901) into maps and lists.
    fn pointer(&self, p: &str) -> Option<&Json> {
        if p.is_empty() { return Some(self); }
        p.strip_prefix('/')?.split('/').try_fold(self, |j, t| {
            let t = t.replace("~1", "/").replace("~0", "~");
            match j {
                Json::Map(_) => j.get_opt(&t).and_then(Json::opt),
                Json::List(l) => t.parse::<usize>().ok().and_then(|i| l.get(i)).and_then(Json::opt),
                Json::Leaf(_) => None,
            }
        })
    }
}

/// Percent-decodes an RFC 6901 URI fragment before JSON Pointer evaluation.
fn percent_decode(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            let hi = char::from(*b.get(i + 1)?).to_digit(16)? as u8;
            let lo = char::from(*b.get(i + 2)?).to_digit(16)? as u8;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// The grammar of a request's `response_format`: `text` is none, `json_object` any JSON object (or, with a
/// `schema`, that schema as llama.cpp's server takes it), `json_schema` the OpenAI form `{"json_schema": {"schema"}}`.
pub fn response_format(v: &Json) -> anyhow::Result<Option<Grammar>> {
    let schema = match v.get("type").str() {
        _ if v.null() => return Ok(None),
        Some("text") => return Ok(None),
        Some("json_object") if v.get("schema").null() => return Grammar::parse(JSON_GBNF).map(Some),
        Some("json_object") => v.get("schema"),
        Some("json_schema") => v.get("json_schema").get("schema").opt().unwrap_or(v.get("schema")),
        _ => bail!("response_format.type must be text, json_object or json_schema"),
    };
    ensure!(matches!(schema, Json::Map(_) | Json::Leaf(Value::Bool(_))), "response_format: the schema must be an object");
    let mut g = Schema { root: schema, rules: vec![], refs: vec![], size: 0, depth: 0 };
    let root = g.rule(schema)?;
    let mut src = format!("root ::= {root}\n");
    for (i, r) in g.rules.iter().enumerate() { src += &format!("s{i} ::= {r}\n"); }
    Grammar::parse(&(src + JSON_RULES)).map(Some)
}

/// A JSON schema written out as GBNF rules `s0`, `s1`, ...: `type` (one or a list), `properties` with `required`
/// (in the schema's order) and `additionalProperties`, `items` / `prefixItems` tuples with `minItems`/`maxItems`,
/// `enum`, `const`, `anyOf`/`oneOf`, `allOf` of one, and local `$ref`s (with RFC 6901 URI-fragment percent-decoding).
/// ponytail: string lengths, patterns, formats and numeric bounds are not enforced; any value that fits the
/// structure passes them.
/// `size` counts the bytes written so far and `depth` the schemas being written, both bounded, so a schema that
/// repeats a large `const` through many `$ref`s or chains `$ref`s deep is refused before it takes memory or stack.
struct Schema<'a> { root: &'a Json, rules: Vec<String>, refs: Vec<(*const Json, usize)>, size: usize, depth: usize }

impl<'a> Schema<'a> {
    fn add(&mut self, body: String) -> anyhow::Result<String> {
        self.grow(body.len())?;
        self.rules.push(body);
        Ok(format!("s{}", self.rules.len() - 1))
    }

    /// Counts `n` more bytes of grammar.
    fn grow(&mut self, n: usize) -> anyhow::Result<()> {
        self.size += n;
        ensure!(self.size <= MAX_CHARS, "response_format: the schema's grammar is longer than {MAX_CHARS} characters");
        Ok(())
    }

    /// A GBNF literal of the JSON text of `v`, then `ws`.
    fn lit(v: &Json) -> String {
        let mut o = String::from("\"");
        for c in v.text().chars() {
            match c { '"' => o += "\\\"", '\\' => o += "\\\\", c => o.push(c) }
        }
        o + "\" ws"
    }

    /// The rule (or a GBNF expression) that takes the values of `s`.
    fn rule(&mut self, s: &'a Json) -> anyhow::Result<String> {
        ensure!(self.depth < 64, "response_format: the schema nests deeper than 64");
        self.depth += 1;
        let r = self.rule_in(s);
        self.depth -= 1;
        let r = r?;
        self.grow(r.len())?;
        Ok(r)
    }

    fn rule_in(&mut self, s: &'a Json) -> anyhow::Result<String> {
        if !matches!(s, Json::Map(_)) {
            ensure!(!matches!(s, Json::Leaf(Value::Bool(false))), "response_format: a false schema takes no value");
            return Ok("value".into());
        }
        if let Some(r) = s.get("$ref").str() {
            let path = r.strip_prefix('#').with_context(|| format!("response_format: only local $refs work, not {r}"))?;
            let path = percent_decode(path).with_context(|| format!("response_format: bad percent-encoding in $ref {r}"))?;
            let target = self.root.pointer(&path).with_context(|| format!("response_format: $ref {r} is not in the schema"))?;
            // Keyed by the node, so two spellings of one $ref share its rule.
            if let Some(&(_, i)) = self.refs.iter().find(|(n, _)| std::ptr::eq(*n, target)) { return Ok(format!("s{i}")); }
            // The rule gets its name first, so a schema that refers to itself is a recursive rule.
            let i = self.rules.len();
            self.rules.push(String::new());
            self.refs.push((target, i));
            self.rules[i] = self.rule(target)?;
            return Ok(format!("s{i}"));
        }
        if let Some(c) = s.get_opt("const") { return Ok(Self::lit(c)); }
        if let Some(e) = s.get("enum").opt() {
            let Json::List(e) = e else { bail!("response_format: enum must be a non-empty array") };
            ensure!(!e.is_empty(), "response_format: enum must be a non-empty array");
            return Ok(format!("({})", e.iter().map(Self::lit).collect::<Vec<_>>().join(" | ")));
        }
        for k in ["anyOf", "oneOf"] {
            if let Some(a) = s.get(k).opt() {
                let Json::List(a) = a else { bail!("response_format: {k} must be a non-empty array") };
                ensure!(!a.is_empty(), "response_format: {k} must be a non-empty array");
                let alts = a.iter().map(|x| self.rule(x)).collect::<anyhow::Result<Vec<_>>>()?;
                return Ok(format!("({})", alts.join(" | ")));
            }
        }
        if let Json::List(a) = s.get("allOf") {
            ensure!(a.len() == 1, "response_format: allOf works only with one schema");
            return self.rule(&a[0]);
        }
        let types: Vec<&str> = match s.get("type") {
            Json::Leaf(Value::Null) => return Ok(
                if s.get_opt("properties").is_some_and(|v| !v.null()) || s.get_opt("additionalProperties").is_some_and(|v| !v.null()) {
                    self.object(s)?
                } else if s.get_opt("items").is_some_and(|v| !v.null()) || s.get_opt("prefixItems").is_some_and(|v| !v.null()) {
                    self.array(s)?
                } else {
                    "value".into()
                }
            ),
            Json::Leaf(Value::String(t)) => vec![t],
            Json::List(a) => {
                ensure!(!a.is_empty(), "response_format: type must not be an empty array");
                a.iter().map(|t| t.str().context("response_format: a type must be a string")).collect::<anyhow::Result<_>>()?
            }
            _ => bail!("response_format: type must be a string or an array"),
        };
        let alts = types.iter().map(|&t| Ok(match t {
            "object" => self.object(s)?,
            "array" => self.array(s)?,
            "string" | "number" | "integer" | "boolean" | "null" => t.into(),
            t => bail!("response_format: unknown type {t}"),
        })).collect::<anyhow::Result<Vec<_>>>()?;
        Ok(if alts.len() == 1 { alts.into_iter().next().unwrap() } else { format!("({})", alts.join(" | ")) })
    }

    /// An object with the listed properties (the required ones always, the rest each optional, all in the schema's
    /// order) and `additionalProperties` (`false` for strict empty objects, a schema for typed maps or trailing
    /// dynamic entries, `true` for open objects). Without `properties` or `additionalProperties`, any object.
    // ponytail: when both `properties` and `additionalProperties` are present, GBNF does not forbid a dynamic entry
    // from repeating a declared key name.
    fn object(&mut self, s: &'a Json) -> anyhow::Result<String> {
        let req: Vec<&str> = match s.get("required") { Json::List(r) => r.iter().filter_map(Json::str).collect(), _ => vec![] };
        let add_prop = s.get_opt("additionalProperties").and_then(Json::opt);
        let props = match s.get("properties") {
            Json::Map(p) => p.as_slice(),
            Json::Leaf(Value::Null) => &[],
            _ => bail!("response_format: properties must be an object"),
        };
        let mut extra_req: Vec<&str> = vec![];
        for &r in &req {
            if !props.iter().any(|(k, _)| k == r) && !extra_req.contains(&r) {
                extra_req.push(r);
            }
        }
        if matches!(add_prop, Some(Json::Leaf(Value::Bool(false)))) && let Some(&r) = extra_req.first() {
            bail!("response_format: required property {r:?} is disallowed by additionalProperties: false");
        }
        let extra_val = match add_prop {
            None => (props.is_empty() && !extra_req.is_empty()).then(|| "value".into()),
            Some(Json::Leaf(Value::Bool(false))) => {
                if props.is_empty() { return self.add("\"{\" ws \"}\" ws".into()); }
                None
            }
            Some(Json::Leaf(Value::Bool(true))) => Some("value".into()),
            Some(ap @ Json::Map(_)) => Some(self.rule(ap)?),
            Some(_) => bail!("response_format: additionalProperties must be a boolean or an object"),
        };
        if props.is_empty() && extra_req.is_empty() {
            return match extra_val {
                Some(val) if val != "value" => self.add(format!("\"{{\" ws (string \":\" ws {val} (\",\" ws string \":\" ws {val})*)? \"}}\" ws")),
                _ => Ok("object".into()),
            };
        }
        let mut kv = vec![];
        for (k, v) in props {
            let val = self.rule(v)?;
            kv.push((req.contains(&k.as_str()), format!("{} \":\" ws {val}", Self::lit(&Json::Leaf(k.as_str().into())))));
        }
        let req_extra_val = extra_val.as_deref().unwrap_or("value");
        for &k in &extra_req {
            kv.push((true, format!("{} \":\" ws {req_extra_val}", Self::lit(&Json::Leaf(k.into())))));
        }
        let extra = match extra_val {
            Some(val) => {
                let kv_rule = format!("string \":\" ws {val}");
                let tail = self.add(format!("(\",\" ws {kv_rule})*"))?;
                Some((kv_rule, tail))
            }
            None => None,
        };
        // rests[i]: the properties from i on, each after a comma; the optional ones may be left out.
        let mut rests = vec![String::new(); kv.len() + 1];
        if let Some((_, tail)) = &extra { rests[kv.len()] = tail.clone(); }
        for i in (0..kv.len()).rev() {
            let (r, x) = &kv[i];
            let tail = if rests[i + 1].is_empty() { String::new() } else { format!(" {}", rests[i + 1]) };
            rests[i] = self.add(if *r { format!("\",\" ws {x}{tail}") } else { format!("(\",\" ws {x})?{tail}") })?;
        }
        // The first property written: the first required one, any optional one before it, or (none required) extra/none.
        let mut first = vec![];
        for (i, (r, x)) in kv.iter().enumerate() {
            let tail = if rests[i + 1].is_empty() { String::new() } else { format!(" {}", rests[i + 1]) };
            first.push(format!("{x}{tail}"));
            if *r { break; }
        }
        let any_req = kv.iter().any(|(r, _)| *r);
        if !any_req && let Some((kv_rule, tail)) = &extra {
            first.push(format!("{kv_rule} {tail}"));
        }
        let empty = if any_req { "" } else { " | " };
        self.add(format!("\"{{\" ws ({}{empty}) \"}}\" ws", first.join(" | ")))
    }

    fn array_repeat(item: &str, min: usize, max: Option<usize>) -> String {
        match (min, max) {
            (0, None) => format!("(\",\" ws {item})*"),
            (m, None) => format!("(\",\" ws {item}){{{m},}}"),
            (_, Some(0)) => String::new(),
            (m, Some(n)) if m == n => format!("(\",\" ws {item}){{{m}}}"),
            (m, Some(n)) => format!("(\",\" ws {item}){{{m},{n}}}"),
        }
    }

    fn array(&mut self, s: &'a Json) -> anyhow::Result<String> {
        let (prefix, rest) = match (s.get_opt("prefixItems").and_then(Json::opt), s.get_opt("items").and_then(Json::opt)) {
            (Some(Json::List(p)), items) => (p.as_slice(), items),
            (Some(_), _) => bail!("response_format: prefixItems must be an array"),
            (None, Some(Json::List(p))) => (p.as_slice(), s.get_opt("additionalItems").and_then(Json::opt)),
            (None, items) => (&[][..], items),
        };
        let count = |k: &str| match s.get_opt(k).and_then(Json::opt) {
            None => Ok(None),
            Some(Json::Leaf(v)) => v.as_u64().and_then(|n| usize::try_from(n).ok()).map(Some)
                .with_context(|| format!("response_format: {k} must be a non-negative integer")),
            Some(_) => bail!("response_format: {k} must be a non-negative integer"),
        };
        let min_items = count("minItems")?.unwrap_or(0);
        let max_items = count("maxItems")?;
        if let Some(max) = max_items {
            ensure!(min_items <= max, "response_format: minItems ({min_items}) exceeds maxItems ({max})");
        }
        let mut closed = matches!(rest, Some(Json::Leaf(Value::Bool(false))));
        let prefix = if let Some(max) = max_items {
            if max <= prefix.len() { closed = true; }
            &prefix[..prefix.len().min(max)]
        } else {
            prefix
        };
        if closed && min_items > prefix.len() {
            bail!("response_format: array minItems ({min_items}) cannot be satisfied when additional items are disallowed");
        }
        if prefix.is_empty() {
            if closed { return self.add("\"[\" ws \"]\" ws".into()); }
            let item = match rest { Some(i) => self.rule(i)?, None => "value".into() };
            let tail = Self::array_repeat(&item, min_items.saturating_sub(1), max_items.map(|m| m.saturating_sub(1)));
            let sep = if tail.is_empty() { String::new() } else { format!(" {tail}") };
            let body = if min_items > 0 { format!("{item}{sep}") } else { format!("({item}{sep})?") };
            return self.add(format!("\"[\" ws {body} \"]\" ws"));
        }
        let elems: Vec<String> = prefix.iter().map(|p| self.rule(p)).collect::<anyhow::Result<_>>()?;
        let mut cur = if closed {
            String::new()
        } else {
            let t = match rest { Some(i) => self.rule(i)?, None => "value".into() };
            Self::array_repeat(&t, min_items.saturating_sub(elems.len()), max_items.map(|m| m.saturating_sub(elems.len())))
        };
        let req = min_items.min(elems.len());
        for i in (1..elems.len()).rev() {
            let e = &elems[i];
            let sep = if cur.is_empty() { String::new() } else { format!(" {cur}") };
            cur = self.add(if i < req { format!("\",\" ws {e}{sep}") } else { format!("(\",\" ws {e}{sep})?") })?;
        }
        let e0 = &elems[0];
        let sep = if cur.is_empty() { String::new() } else { format!(" {cur}") };
        let body = if req > 0 { format!("{e0}{sep}") } else { format!("({e0}{sep})?") };
        self.add(format!("\"[\" ws {body} \"]\" ws"))
    }
}

/// One element of a rule's sequence: a character (in or, negated, not in the ranges) or another rule.
#[derive(Clone, Debug, PartialEq)]
enum Elem { Chars(bool, Vec<(u32, u32)>), Rule(usize) }

/// A parsed GBNF grammar: each rule is a list of alternatives, each a sequence; repetitions and groups are rules of
/// their own, as in llama.cpp.
#[derive(Debug)]
pub struct Grammar { rules: Vec<Vec<Vec<Elem>>>, root: usize }

/// Limits for a grammar that comes with a request: its length, the nesting of groups, the elements and rules the
/// parser writes out (repetitions copy their body), and the expansion steps a check may take.
const MAX_CHARS: usize = 64 << 10;
const MAX_NEST: usize = 64;
const MAX_ELEMS: usize = 64 << 10;
/// Expansion budgets: a step costs 1 + the frames of its stack. One token's bytes (`allows`, `accept`), a whole
/// mask of the vocabulary, and checking every rule start at parse time. A budget that runs out drops the rest of the
/// stacks, so the grammar stays enforced but may refuse a valid token (only grammars far past what JSON needs).
const STEPS: usize = 200_000;
const MASK_STEPS: usize = 20_000_000;
const CHECK_STEPS: usize = 200_000;
/// Stacks kept after a character. ponytail: more are dropped (an odd ambiguous grammar may then refuse a valid text).
const MAX_STACKS: usize = 1024;

struct Parser { c: Vec<char>, i: usize, names: Vec<String>, rules: Vec<Option<Vec<Vec<Elem>>>>, nest: usize, elems: usize }

impl Parser {
    fn peek(&self) -> Option<char> { self.c.get(self.i).copied() }
    fn at(&self, s: &str) -> bool { s.chars().enumerate().all(|(k, ch)| self.c.get(self.i + k) == Some(&ch)) }
    /// Spaces and `#` comments, and line ends when `lines`.
    fn ws(&mut self, lines: bool) {
        while let Some(ch) = self.peek() {
            match ch {
                ' ' | '\t' => self.i += 1,
                '\r' | '\n' if lines => self.i += 1,
                '#' => while self.peek().is_some_and(|c| c != '\n') { self.i += 1 },
                _ => break,
            }
        }
    }
    fn name(&mut self) -> anyhow::Result<String> {
        let s = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') { self.i += 1; }
        ensure!(self.i > s, "grammar: a rule name was expected at character {}", s);
        Ok(self.c[s..self.i].iter().collect())
    }
    fn id(&mut self, name: &str) -> usize {
        self.names.iter().position(|n| n == name).unwrap_or_else(|| { self.names.push(name.into()); self.rules.push(None); self.names.len() - 1 })
    }
    /// Counts `n` more elements written out, and fails past `MAX_ELEMS`.
    fn grow(&mut self, n: usize) -> anyhow::Result<()> {
        self.elems = self.elems.saturating_add(n);
        ensure!(self.elems <= MAX_ELEMS, "grammar: more than {MAX_ELEMS} elements once repetitions are written out");
        Ok(())
    }
    fn new_rule(&mut self, alts: Vec<Vec<Elem>>) -> usize {
        self.names.push(String::new());
        self.rules.push(Some(alts));
        self.rules.len() - 1
    }
    fn hex(&mut self, n: usize) -> anyhow::Result<u32> {
        let s: String = self.c.get(self.i..self.i + n).context("grammar: a short escape")?.iter().collect();
        self.i += n;
        u32::from_str_radix(&s, 16).ok().context("grammar: a bad hex escape")
    }
    /// One character of a literal or a class, escapes read.
    fn chr(&mut self) -> anyhow::Result<u32> {
        let ch = self.peek().context("grammar: unexpected end")?;
        self.i += 1;
        if ch != '\\' { return Ok(ch as u32); }
        let e = self.peek().context("grammar: unexpected end")?;
        self.i += 1;
        Ok(match e { 'x' => self.hex(2)?, 'u' => self.hex(4)?, 'U' => self.hex(8)?, 'n' => 10, 'r' => 13, 't' => 9, c => c as u32 })
    }
    fn alts(&mut self, nested: bool) -> anyhow::Result<Vec<Vec<Elem>>> {
        let mut out = vec![self.seq(nested)?];
        while self.peek() == Some('|') {
            self.i += 1;
            self.ws(true);
            out.push(self.seq(nested)?);
        }
        Ok(out)
    }
    fn seq(&mut self, nested: bool) -> anyhow::Result<Vec<Elem>> {
        let (mut out, mut last) = (vec![], 0);
        while let Some(ch) = self.peek() {
            let start = out.len();
            match ch {
                '"' => {
                    self.i += 1;
                    while self.peek() != Some('"') { let c = self.chr()?; out.push(Elem::Chars(false, vec![(c, c)])); }
                    self.i += 1;
                }
                '[' => {
                    self.i += 1;
                    let neg = self.peek() == Some('^');
                    if neg { self.i += 1; }
                    let mut r = vec![];
                    while self.peek() != Some(']') {
                        let lo = self.chr()?;
                        let hi = if self.peek() == Some('-') && self.c.get(self.i + 1) != Some(&']') { self.i += 1; self.chr()? } else { lo };
                        r.push((lo, hi));
                    }
                    self.i += 1;
                    out.push(Elem::Chars(neg, r));
                }
                '.' => { self.i += 1; out.push(Elem::Chars(true, vec![])); }
                '(' => {
                    self.i += 1;
                    self.ws(true);
                    self.nest += 1;
                    ensure!(self.nest <= MAX_NEST, "grammar: groups nested more than {MAX_NEST} deep");
                    let alts = self.alts(true)?;
                    self.nest -= 1;
                    ensure!(self.peek() == Some(')'), "grammar: ')' expected at character {}", self.i);
                    self.i += 1;
                    out.push(Elem::Rule(self.new_rule(alts)));
                }
                '*' | '+' | '?' | '{' => {
                    ensure!(last < out.len(), "grammar: '{ch}' with nothing before it at character {}", self.i);
                    self.i += 1;
                    let (min, max) = match ch {
                        '*' => (0, None),
                        '+' => (1, None),
                        '?' => (0, Some(1)),
                        _ => {
                            let num = |p: &mut Parser| { p.ws(false); let s = p.i; while p.peek().is_some_and(|c| c.is_ascii_digit()) { p.i += 1; }
                                p.c[s..p.i].iter().collect::<String>().parse::<usize>().ok() };
                            let min = num(self).context("grammar: a number expected after '{'")?;
                            self.ws(false);
                            let max = if self.peek() == Some(',') { self.i += 1; num(self) } else { Some(min) };
                            self.ws(false);
                            ensure!(self.peek() == Some('}') && max.is_none_or(|m| m >= min), "grammar: a bad {{m,n}} at character {}", self.i);
                            self.i += 1;
                            (min, max)
                        }
                    };
                    let body = out.split_off(last);
                    self.repeat(&mut out, body, min, max)?;
                    self.ws(nested);
                    continue;
                }
                c if c.is_ascii_alphanumeric() || c == '-' || c == '_' => {
                    // `name ::=` starts the next rule.
                    let save = self.i;
                    let n = self.name()?;
                    self.ws(false);
                    if self.at("::=") { self.i = save; break; }
                    let id = self.id(&n);
                    out.push(Elem::Rule(id));
                }
                _ => break,
            }
            last = start;
            self.ws(nested);
        }
        Ok(out)
    }
    /// `body` from `min` to `max` (None: no limit) times, as llama.cpp writes it out.
    fn repeat(&mut self, out: &mut Vec<Elem>, body: Vec<Elem>, min: usize, max: Option<usize>) -> anyhow::Result<()> {
        // The copies, checked before they are made.
        self.grow((body.len() + 1).saturating_mul(max.unwrap_or(min).max(1)))?;
        for _ in 0..min { out.extend(body.iter().cloned()); }
        match max {
            None => {
                // r ::= body r |
                let r = self.new_rule(vec![]);
                let mut a = body;
                a.push(Elem::Rule(r));
                self.rules[r] = Some(vec![a, vec![]]);
                out.push(Elem::Rule(r));
            }
            Some(max) => {
                let mut inner: Option<usize> = None;
                for _ in min..max {
                    let mut a = body.clone();
                    a.extend(inner.map(Elem::Rule));
                    inner = Some(self.new_rule(vec![a, vec![]]));
                }
                out.extend(inner.map(Elem::Rule));
            }
        }
        Ok(())
    }
}

impl Grammar {
    pub fn parse(src: &str) -> anyhow::Result<Grammar> {
        ensure!(src.chars().count() <= MAX_CHARS, "grammar: longer than {MAX_CHARS} characters");
        let mut p = Parser { c: src.chars().collect(), i: 0, names: vec![], rules: vec![], nest: 0, elems: 0 };
        p.ws(true);
        while p.i < p.c.len() {
            let name = p.name()?;
            p.ws(false);
            ensure!(p.at("::="), "grammar: '::=' expected after {name}");
            p.i += 3;
            p.ws(true);
            let id = p.id(&name);
            let alts = p.alts(false)?;
            ensure!(p.rules[id].is_none(), "grammar: rule {name} is defined twice");
            p.rules[id] = Some(alts);
            p.ws(true);
            ensure!(p.i == p.c.len() || p.peek().is_some_and(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'),
                "grammar: unexpected {:?} at character {}", p.peek().unwrap_or(' '), p.i);
        }
        let root = p.names.iter().position(|n| n == "root").context("grammar: no root rule")?;
        let rules = p.rules.into_iter().zip(&p.names).map(|(r, n)| r.with_context(|| format!("grammar: rule {n} is used but not defined")))
            .collect::<anyhow::Result<Vec<_>>>()?;
        ensure!(rules.iter().flatten().map(Vec::len).sum::<usize>() <= MAX_ELEMS, "grammar: more than {MAX_ELEMS} elements");
        let g = Grammar { rules, root };
        // Every rule start expands within one budget, so a grammar whose expansion blows up is refused here and not
        // while it runs.
        let mut steps = CHECK_STEPS;
        for (r, alts) in g.rules.iter().enumerate() {
            for a in 0..alts.len() { g.expand(vec![(r, a, 0)], 0, &mut steps, &mut vec![]); }
        }
        ensure!(steps > 0, "grammar: its expansion takes too many steps (left recursion, or alternatives that multiply)");
        Ok(g)
    }

    /// The stacks of the grammar's start.
    fn start(&self) -> Vec<Vec<(usize, usize, usize)>> {
        let (mut out, mut steps) = (vec![], CHECK_STEPS);
        for alt in 0..self.rules[self.root].len() { self.expand(vec![(self.root, alt, 0)], 0, &mut steps, &mut out); }
        out
    }

    /// The stacks `st` stands for with a character at the top of each (an empty stack: the grammar is complete).
    /// `steps` is the budget of calls left; at 0 the rest is dropped (`parse` refuses a grammar that gets there).
    fn expand(&self, mut st: Vec<(usize, usize, usize)>, depth: usize, steps: &mut usize, out: &mut Vec<Vec<(usize, usize, usize)>>) {
        // ponytail: a depth cut instead of rejecting left recursion when parsing.
        if depth > 200 || *steps <= st.len() { *steps = 0; return; }
        if out.len() >= MAX_STACKS { return; }
        *steps -= 1 + st.len();
        loop {
            let Some(&(r, a, e)) = st.last() else { out.push(st); return };
            match self.rules[r][a].get(e) {
                None => { st.pop(); }
                Some(Elem::Chars(..)) => { out.push(st); return; }
                Some(&Elem::Rule(k)) => {
                    st.last_mut().unwrap().2 += 1;
                    // A finished frame goes before the rule starts, so a repetition does not grow the stack.
                    while let Some(&(r, a, e)) = st.last() && e == self.rules[r][a].len() { st.pop(); }
                    for alt in 0..self.rules[k].len() {
                        let mut s = st.clone();
                        s.push((k, alt, 0));
                        self.expand(s, depth + 1, steps, out);
                    }
                    return;
                }
            }
        }
    }

    /// The stacks after the character `c`.
    fn advance(&self, stacks: &[Vec<(usize, usize, usize)>], c: u32, steps: &mut usize) -> Vec<Vec<(usize, usize, usize)>> {
        let mut out = vec![];
        for st in stacks {
            let Some(&(r, a, e)) = st.last() else { continue };
            if let Elem::Chars(neg, rs) = &self.rules[r][a][e] && *neg != rs.iter().any(|&(lo, hi)| (lo..=hi).contains(&c)) {
                let mut s = st.clone();
                s.last_mut().unwrap().2 += 1;
                self.expand(s, 0, steps, &mut out);
            }
        }
        if out.len() > 1 { (out.sort_unstable(), out.dedup()); }
        out.truncate(MAX_STACKS);
        out
    }

    /// Whether some top could match a character from `lo` to `hi` (the start of a character split across tokens).
    fn may(&self, stacks: &[Vec<(usize, usize, usize)>], lo: u32, hi: u32) -> bool {
        stacks.iter().any(|st| st.last().is_some_and(|&(r, a, e)| match &self.rules[r][a][e] {
            Elem::Chars(false, rs) => rs.iter().any(|&(l, h)| l <= h && l <= hi && h >= lo),
            Elem::Chars(true, rs) => {
                let mut cur = lo;
                while let Some(&(_, h)) = rs.iter().filter(|&&(l, h)| l <= h && l <= cur && h >= cur).max_by_key(|&&(_, h)| h) {
                    if h >= hi { return false; }
                    cur = h + 1;
                }
                true
            }
            Elem::Rule(_) => false,
        }))
    }

    /// The stacks and the unfinished UTF-8 bytes after `bytes`, or None when the grammar does not allow them.
    fn feed(&self, stacks: &[Vec<(usize, usize, usize)>], part: &[u8], bytes: &[u8], steps: &mut usize) -> Option<(Vec<Vec<(usize, usize, usize)>>, Vec<u8>)> {
        let buf: std::borrow::Cow<[u8]> = if part.is_empty() { bytes.into() } else { [part, bytes].concat().into() };
        let mut cur = std::borrow::Cow::Borrowed(stacks);
        let mut i = 0;
        while i < buf.len() {
            let b = buf[i];
            let n = match b { 0..0x80 => 1, 0xc2..0xe0 => 2, 0xe0..0xf0 => 3, 0xf0..0xf5 => 4, _ => return None };
            let have = (buf.len() - i).min(n);
            let mut c = if n == 1 { b as u32 } else { (b & (0x7f >> n)) as u32 };
            for &x in &buf[i + 1..i + have] {
                if x & 0xc0 != 0x80 { return None; }
                c = c << 6 | (x & 0x3f) as u32;
            }
            // The smallest code point of each length: a longer (overlong) form, such as F0 80 81 BB for "{", is not
            // UTF-8, nor are surrogates.
            let least = [0, 0, 0x80, 0x800, 0x10000][n];
            if have < n {
                let k = 6 * (n - have) as u32;
                let (lo, mut hi) = ((c << k).max(least), ((c << k) | ((1 << k) - 1)).min(0x10ffff));
                // Surrogates (U+D800..=U+DFFF) sit at the top of 0xED's range and have no valid UTF-8 completion.
                if lo < 0xe000 && hi >= 0xd800 { hi = 0xd7ff; }
                return (lo <= hi && self.may(&cur, lo, hi)).then(|| (cur.into_owned(), buf[i..].to_vec()));
            }
            if c < least || c > 0x10ffff || (0xd800..0xe000).contains(&c) { return None; }
            cur = self.advance(&cur, c, steps).into();
            if cur.is_empty() { return None; }
            i += n;
        }
        Some((cur.into_owned(), vec![]))
    }
}

/// Where a grammar is in the reply.
#[derive(Clone)]
struct Matcher { g: Arc<Grammar>, stacks: Vec<Vec<(usize, usize, usize)>>, part: Vec<u8>, bytes: Arc<Vec<Vec<u8>>> }

/// The `logit_bias` and `grammar` of one request.
#[derive(Clone)]
pub struct Constraint {
    bias: Vec<(u32, f32)>,
    gram: Option<Matcher>,
    /// The tokens that end the reply, which the grammar allows once it is complete.
    pub eos: Vec<u32>,
    /// `</think>` while the reply is still reasoning: the grammar holds for the answer after it (as llama.cpp's), so
    /// a thinking model can think before a constrained answer and the answer is not read as reasoning.
    wait: Option<u32>,
    /// `(open, close)` while no token is out yet and the reply may open a think block with `open` (`may_think`).
    think: Option<(u32, u32)>,
}

impl std::fmt::Debug for Constraint {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { write!(f, "Constraint({} biases, grammar: {})", self.bias.len(), self.gram.is_some()) }
}

impl Constraint {
    /// None when the request has neither.
    pub fn new(q: &crate::serve::ChatRequest, tok: &crate::tokenizer::Tokenizer) -> anyhow::Result<Option<Constraint>> {
        Constraint::of(&q.logit_bias, q.grammar.clone(), tok)
    }

    pub fn of(bias: &[(BiasKey, f32)], grammar: Option<Arc<Grammar>>, tok: &crate::tokenizer::Tokenizer) -> anyhow::Result<Option<Constraint>> {
        if bias.is_empty() && grammar.is_none() { return Ok(None); }
        let mut b = vec![];
        for (k, v) in bias {
            match k {
                BiasKey::Id(id) => {
                    ensure!((*id as usize) < tok.vocab_size(), "logit_bias: {id} is not a token id");
                    b.push((*id, *v));
                }
                BiasKey::Text(s) => b.extend(tok.encode(s)?.into_iter().map(|id| (id, *v))),
            }
        }
        let gram = grammar.map(|g| {
            let stacks = g.start();
            Matcher { g, stacks, part: vec![], bytes: tok.grammar_bytes() }
        });
        Ok(Some(Constraint { bias: b, gram, eos: tok.eos_ids(), wait: None, think: None }))
    }

    /// The reply starts inside a think block that `close` ends: the grammar waits for it.
    pub fn after_think(&mut self, close: u32) {
        if self.gram.is_some() { self.wait = Some(close); }
    }

    /// The reply may open a think block with `open` as its first token: the grammar allows it then, and when it comes
    /// waits for `close` (`after_think`); any other first token is the grammar's.
    pub fn may_think(&mut self, open: u32, close: u32) {
        if self.gram.is_some() { self.think = Some((open, close)); }
    }

    /// Whether the grammar still waits for the end of the think block.
    pub fn waiting(&self) -> bool { self.wait.is_some() }

    pub fn add_bias(&self, l: &mut [f32]) {
        for &(t, b) in &self.bias { if let Some(x) = l.get_mut(t as usize) { *x += b; } }
    }

    /// Whether the grammar allows token `t` next: an end-of-turn token only once the grammar is complete, a special
    /// token never.
    pub fn allows(&self, t: u32) -> bool { self.allows_in(t, &mut STEPS.clone()) }

    fn allows_in(&self, t: u32, steps: &mut usize) -> bool {
        let Some(m) = &self.gram else { return true };
        if self.wait.is_some() || self.think.is_some_and(|(open, _)| open == t) { return true; }
        if self.eos.contains(&t) { return m.part.is_empty() && m.stacks.iter().any(Vec::is_empty); }
        let b = m.bytes.get(t as usize).map_or(&[][..], Vec::as_slice);
        !b.is_empty() && m.g.feed(&m.stacks, &m.part, b, steps).is_some()
    }

    /// Sets the logits of the tokens the grammar does not allow to -inf.
    /// ponytail: one walk of the whole vocabulary (about 10 ms for 150K tokens); a token trie if that matters.
    pub fn mask(&self, l: &mut [f32]) {
        if self.gram.is_none() || self.wait.is_some() { return; }
        let mut steps = MASK_STEPS;
        for (t, x) in l.iter_mut().enumerate() {
            // Each token gets at most its own budget, taken from what the mask has left.
            let mut mine = steps.min(STEPS);
            let left = steps - mine;
            if *x != f32::NEG_INFINITY && !self.allows_in(t as u32, &mut mine) { *x = f32::NEG_INFINITY; }
            steps = left + mine;
        }
    }

    /// The bias, then the mask when the best token is not allowed (else it is not needed for a greedy pick).
    pub fn apply(&self, l: &mut [f32], greedy: bool) {
        self.add_bias(l);
        if !greedy || !self.allows(crate::ops::argmax(l) as u32) { self.mask(l); }
    }

    /// The reply got token `t`.
    pub fn accept(&mut self, t: u32) {
        if let Some((open, close)) = self.think.take() && t == open {
            self.wait = Some(close);
            return;
        }
        if let Some(close) = self.wait {
            if t == close { self.wait = None; }
            return;
        }
        let Some(m) = &mut self.gram else { return };
        if self.eos.contains(&t) { return; }
        let b = m.bytes.get(t as usize).map_or(&[][..], Vec::as_slice);
        (m.stacks, m.part) = m.g.feed(&m.stacks, &m.part, b, &mut STEPS.clone()).unwrap_or_default();
    }
}

/// The greedy choice of the separate model forwards: their argmax (the last of equal logits) unchanged without a
/// constraint, else after it, and the constraint follows the token.
pub fn greedy(lim: &mut Option<Constraint>, logits: &mut [f32]) -> u32 {
    let pick = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
    let Some(c) = lim else { return pick(logits) };
    c.add_bias(logits);
    let mut t = pick(logits);
    if !c.allows(t) { c.mask(logits); t = pick(logits); }
    c.accept(t);
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `after_think`: inside the think block every token goes; from `</think>` on the grammar holds.
    #[test]
    fn grammar_waits_for_think_close() {
        let g = Arc::new(Grammar::parse(JSON_GBNF).unwrap());
        // tokens: 0 "{", 1 "}", 2 "hello", 3 `</think>` (special: no bytes), 4 end of turn
        let bytes = Arc::new(vec![b"{".to_vec(), b"}".to_vec(), b"hello".to_vec(), vec![], vec![]]);
        let mut c = Constraint { bias: vec![], gram: Some(Matcher { stacks: g.start(), g, part: vec![], bytes }), eos: vec![4], wait: None, think: None };
        c.after_think(3);
        assert!(c.allows(2) && c.allows(3));
        c.accept(2);
        c.accept(3);
        assert!(!c.allows(2) && c.allows(0) && !c.allows(4));
        let mut l = vec![0.0; 5];
        c.mask(&mut l);
        assert!(l[2] == f32::NEG_INFINITY && l[0] == 0.0);
        c.accept(0);
        c.accept(1);
        assert!(c.allows(4));
    }

    /// `may_think`: the first token may be the think opener (then the grammar waits for its end), else it is the
    /// grammar's and the opener is refused from then on.
    #[test]
    fn grammar_may_start_with_a_think_block() {
        let g = Arc::new(Grammar::parse(JSON_GBNF).unwrap());
        // tokens: 0 "{", 1 "}", 2 "hello", 3 `[/THINK]`, 4 end of turn, 5 `[THINK]` (specials: no bytes)
        let bytes = Arc::new(vec![b"{".to_vec(), b"}".to_vec(), b"hello".to_vec(), vec![], vec![], vec![]]);
        let c0 = Constraint { bias: vec![], gram: Some(Matcher { stacks: g.start(), g, part: vec![], bytes }), eos: vec![4], wait: None, think: None };
        let mut c = c0.clone();
        c.may_think(5, 3);
        assert!(c.allows(5) && c.allows(0) && !c.allows(2));
        c.accept(5);
        assert!(c.waiting() && c.allows(2));
        c.accept(2);
        c.accept(3);
        assert!(!c.waiting() && !c.allows(2) && c.allows(0));
        let mut c = c0.clone();
        c.may_think(5, 3);
        c.accept(0);
        assert!(!c.waiting() && !c.allows(5) && c.allows(1));
    }

    /// Whether the grammar takes `s` whole.
    fn full(g: &Grammar, s: &str) -> bool {
        let st = g.start();
        match g.feed(&st, &[], s.as_bytes(), &mut STEPS.clone()) { Some((st, part)) => part.is_empty() && st.iter().any(Vec::is_empty), None => false }
    }
    /// Whether `s` can start a text the grammar takes.
    fn prefix(g: &Grammar, s: &str) -> bool {
        let st = g.start();
        g.feed(&st, &[], s.as_bytes(), &mut STEPS.clone()).is_some()
    }


    // llama.cpp grammars/arithmetic.gbnf.
    const ARITH: &str = r#"
root  ::= (expr "=" ws term "\n")+
expr  ::= term ([-+*/] term)*
term  ::= ident | num | "(" ws expr ")" ws
ident ::= [a-z] [a-z0-9_]* ws
num   ::= [0-9]+ ws
ws    ::= [ \t\n]*
"#;

    // llama.cpp grammars/list.gbnf.
    const LIST: &str = r#"
root ::= item+

# Excludes various line break characters
item ::= "- " [^\r\n\x0b\x0c\x85  ]+ "\n"
"#;

    #[test]
    fn response_format_schema() {
        let rf = |v: &str| response_format(&serde_json::from_str(v).unwrap()).unwrap().unwrap();
        let rv = |v: &str| response_format(&serde_json::from_str(v).unwrap());
        let g = rf(r##"{"type": "json_object"}"##);
        assert!(full(&g, r#"{"a": 1}"#) && !full(&g, "[1]"));
        assert!(rv(r##"{"type": "text"}"##).unwrap().is_none());
        assert!(rv(r##"{"type": "xml"}"##).is_err());
        let g = rf(r##"{"type": "json_schema", "json_schema": {"name": "p", "schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "tags": {"type": "array", "items": {"enum": ["a", "b\"c"]}},
                "kind": {"$ref": "#/$defs/k"}},
            "required": ["name", "kind"],
            "$defs": {"k": {"anyOf": [{"const": 1}, {"type": "null"}]}}}}}"##);
        assert!(full(&g, r#"{"name": "x", "kind": 1}"#));
        assert!(full(&g, r#"{"name": "x", "age": -3, "tags": ["a", "b\"c"], "kind": null}"#));
        assert!(!full(&g, r#"{"name": "x"}"#), "kind is required");
        assert!(!full(&g, r#"{"kind": 1, "name": "x"}"#), "schema order");
        assert!(!full(&g, r#"{"name": "x", "age": 1.5, "kind": 1}"#));
        assert!(!full(&g, r#"{"name": "x", "tags": ["c"], "kind": 1}"#));
        // No required property: any subset in order, or none.
        let g = rf(r##"{"type": "json_object", "schema": {"type": "object", "properties": {"a": {"type": "boolean"}, "b": {"type": "number"}}}}"##);
        for t in ["{}", r#"{"a": true}"#, r#"{"b": 2.5}"#, r#"{"a": false, "b": 1}"#] { assert!(full(&g, t), "{t}"); }
        assert!(!full(&g, r#"{"b": 1, "a": true}"#) && !full(&g, r#"{,"b": 1}"#));
        // A schema that refers to itself.
        let g = rf(r##"{"type": "json_schema", "json_schema": {"schema": {"$ref": "#/$defs/n", "$defs": {"n": {
            "type": "object", "properties": {"next": {"anyOf": [{"$ref": "#/$defs/n"}, {"type": "null"}]}}, "required": ["next"]}}}}}"##);
        assert!(full(&g, r#"{"next": {"next": null}}"#) && !full(&g, "{}"));
        // Explicit `"const": null` must match only `null`, not any JSON value.
        let g = rf(r##"{"type": "json_schema", "json_schema": {"schema": {
            "type": "object",
            "properties": {"err": {"const": null}, "val": {"anyOf": [{"type": "string"}, {"const": null}]}},
            "required": ["err", "val"]}}}"##);
        assert!(full(&g, r#"{"err": null, "val": null}"#));
        assert!(full(&g, r#"{"err": null, "val": "ok"}"#));
        assert!(!full(&g, r#"{"err": 1, "val": null}"#), "const: null must reject non-null");
        assert!(!full(&g, r#"{"err": "x", "val": null}"#), "const: null must reject strings");
        assert!(!full(&g, r#"{"err": null, "val": 123}"#), "anyOf string|const:null must reject numbers");
        // RFC 8259 escaped slashes and exponents containing zero digits in schema-derived JSON rules.
        let g = rf(r##"{"type": "json_schema", "json_schema": {"schema": {
            "type": "object",
            "properties": {"url": {"type": "string"}, "scale": {"type": "number"}},
            "required": ["url", "scale"]}}}"##);
        assert!(full(&g, r#"{"url": "https:\/\/example.com\/a", "scale": 1e10}"#));
        assert!(full(&g, r#"{"url": "<\/script>", "scale": 2.5e-10}"#));
        // A $ref pointing to a null definition (in a map or list) must be rejected as unresolved.
        assert!(rv(r##"{"type": "json_schema", "json_schema": {"schema": {"$ref": "#/$defs/n", "$defs": {"n": null}}}}"##).is_err());
        assert!(rv(r##"{"type": "json_schema", "json_schema": {"schema": {"$ref": "#/$defs/arr/0", "$defs": {"arr": [null]}}}}"##).is_err());
        let g = rf(r##"{"type": "json_schema", "json_schema": {"schema": {"$ref": "#/$defs/arr/0", "$defs": {"arr": [{"type": "string"}]}}}}"##);
        assert!(full(&g, r#""ok""#) && !full(&g, "123"));
        // A large const repeated through $refs, and a $ref chain past the depth bound, are refused.
        let big = "x".repeat(4000);
        let refs = vec![r##"{"$ref": "#/$defs/a"}"##; 100].join(",");
        assert!(rv(&format!(r##"{{"type": "json_object", "schema": {{"anyOf": [{refs}], "$defs": {{"a": {{"const": "{big}"}}}}}}}}"##)).is_ok());
        let wide = (0..100).map(|_| format!(r#"{{"const": "{big}"}}"#)).collect::<Vec<_>>().join(",");
        assert!(rv(&format!(r#"{{"type": "json_object", "schema": {{"anyOf": [{wide}]}}}}"#)).is_err());
        let defs = (0..100).map(|i| format!(r##""d{i}": {{"$ref": "#/$defs/d{}"}}"##, i + 1)).collect::<Vec<_>>().join(",");
        assert!(rv(&format!(r##"{{"type": "json_object", "schema": {{"$ref": "#/$defs/d0", "$defs": {{{defs}, "d100": {{"type": "null"}}}}}}}}"##)).is_err());
    }

    #[test]
    fn response_format_additional_properties_tuples_empty_type_and_percent_refs() {
        let rf = |v: &str| response_format(&serde_json::from_str(v).unwrap()).unwrap().unwrap();
        let rv = |v: &str| response_format(&serde_json::from_str(v).unwrap());

        // Empty `type: []` must be rejected rather than producing an empty-string grammar.
        assert!(rv(r#"{"type": "json_schema", "json_schema": {"schema": {"type": []}}}"#).is_err());

        // Strict empty objects (`additionalProperties: false` with missing or empty `properties`).
        for schema in [
            r#"{"type": "object", "properties": {}, "additionalProperties": false}"#,
            r#"{"type": "object", "additionalProperties": false}"#,
            r#"{"additionalProperties": false}"#,
        ] {
            let g = rf(&format!(r#"{{"type": "json_schema", "json_schema": {{"schema": {schema}}}}}"#));
            assert!(full(&g, "{}") && full(&g, "{ }"), "{schema}");
            assert!(!full(&g, r#"{"a": 1}"#) && !full(&g, "123"), "{schema}");
        }

        // Typed map / dictionary schemas (`additionalProperties: <schema>`).
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "object", "additionalProperties": {"type": "integer"}}}}"#);
        assert!(full(&g, "{}") && full(&g, r#"{"a": 1, "b": -2}"#));
        assert!(!full(&g, r#"{"a": "no"}"#) && !full(&g, r#"{"a": 1.5}"#));
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {"additionalProperties": {"type": "boolean"}}}}"#);
        assert!(full(&g, "{}") && full(&g, r#"{"ok": true}"#));
        assert!(!full(&g, r#"{"ok": 1}"#) && !full(&g, "true"));

        // Declared `properties` combined with `additionalProperties` (schema or `true`).
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {
            "type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"],
            "additionalProperties": {"type": "integer"}}}}"#);
        assert!(full(&g, r#"{"id": "x"}"#) && full(&g, r#"{"id": "x", "a": 1, "b": 2}"#));
        assert!(!full(&g, r#"{"a": 1}"#) && !full(&g, r#"{"id": "x", "a": "bad"}"#));
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {
            "type": "object", "properties": {"a": {"type": "boolean"}},
            "additionalProperties": {"type": "integer"}}}}"#);
        for ok in ["{}", r#"{"a": true}"#, r#"{"a": true, "x": 1}"#, r#"{"x": 1, "y": 2}"#] { assert!(full(&g, ok), "{ok}"); }
        assert!(!full(&g, r#"{"x": "bad"}"#));
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {
            "type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"], "additionalProperties": true}}}"#);
        assert!(full(&g, r#"{"id": "x"}"#) && full(&g, r#"{"id": "x", "extra": [1, "a"]}"#) && !full(&g, r#"{"extra": 1}"#));

        // Unsatisfiable `required` when `additionalProperties: false` must be rejected.
        assert!(rv(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "object", "properties": {}, "required": ["a"], "additionalProperties": false}}}"#).is_err());
        assert!(rv(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a", "missing"], "additionalProperties": false}}}"#).is_err());

        // `required` keys outside `properties` must still be required when allowed by `additionalProperties`.
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {
            "type": "object", "properties": {"id": {"type": "string"}}, "required": ["id", "extra", "extra"],
            "additionalProperties": {"type": "integer"}}}}"#);
        assert!(full(&g, r#"{"id": "x", "extra": 1}"#) && full(&g, r#"{"id": "x", "extra": 1, "more": 2}"#));
        assert!(!full(&g, r#"{"id": "x"}"#) && !full(&g, r#"{"id": "x", "extra": "bad"}"#) && !full(&g, r#"{"extra": 1}"#));
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {
            "type": "object", "properties": {"opt": {"type": "boolean"}}, "required": ["extra"],
            "additionalProperties": {"type": "integer"}}}}"#);
        for ok in [r#"{"extra": 1}"#, r#"{"extra": 1, "more": 2}"#, r#"{"opt": true, "extra": 1}"#, r#"{"opt": true, "extra": 1, "more": 2}"#] {
            assert!(full(&g, ok), "{ok}");
        }
        assert!(!full(&g, "{}") && !full(&g, r#"{"opt": true}"#) && !full(&g, r#"{"more": 2}"#));
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {
            "type": "object", "required": ["a", "b"], "additionalProperties": {"type": "integer"}}}}"#);
        assert!(full(&g, r#"{"a": 1, "b": 2}"#) && full(&g, r#"{"a": 1, "b": 2, "c": 3}"#));
        assert!(!full(&g, "{}") && !full(&g, r#"{"a": 1}"#) && !full(&g, r#"{"a": 1, "b": "bad"}"#) && !full(&g, r#"{"a": 1, "b": 2, "c": "bad"}"#));
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {
            "type": "object", "required": ["a"], "additionalProperties": true}}}"#);
        assert!(full(&g, r#"{"a": 1}"#) && full(&g, r#"{"a": "ok", "b": true}"#));
        assert!(!full(&g, "{}") && !full(&g, r#"{"b": 1}"#));
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "object", "required": ["a"]}}}"#);
        assert!(full(&g, r#"{"a": 1}"#) && full(&g, r#"{"a": null, "b": 2}"#));
        assert!(!full(&g, "{}") && !full(&g, r#"{"b": 1}"#));

        // `items: false` produces an empty-array grammar rather than failing on a false schema.
        for schema in [r#"{"type": "array", "items": false}"#, r#"{"items": false}"#] {
            let g = rf(&format!(r#"{{"type": "json_schema", "json_schema": {{"schema": {schema}}}}}"#));
            assert!(full(&g, "[]") && !full(&g, "[1]") && !full(&g, "{}"), "{schema}");
        }

        // Draft 2020-12 closed tuple (e.g. Pydantic `tuple[str, int]`) with `minItems`.
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {
            "type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}], "items": false, "minItems": 2}}}"#);
        assert!(full(&g, r#"["a", 1]"#));
        assert!(!full(&g, "[]") && !full(&g, r#"["a"]"#) && !full(&g, r#"[1, "a"]"#) && !full(&g, r#"["a", 1, true]"#));

        // Closed tuple without `minItems`: any prefix up to `prefixItems.len()`, no extra items.
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {
            "type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}], "items": false}}}"#);
        assert!(full(&g, "[]") && full(&g, r#"["a"]"#) && full(&g, r#"["a", 1]"#));
        assert!(!full(&g, "[1]") && !full(&g, r#"["a", "b"]"#) && !full(&g, r#"["a", 1, 2]"#));

        // Variadic tuple (`prefixItems` + typed `items`), open tuple, Draft-07 `items: [...]`, and `maxItems`.
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {
            "type": "array", "prefixItems": [{"type": "string"}], "items": {"type": "boolean"}, "minItems": 1}}}"#);
        assert!(full(&g, r#"["x"]"#) && full(&g, r#"["x", true, false]"#));
        assert!(!full(&g, "[]") && !full(&g, "[true]") && !full(&g, r#"["x", 1]"#));
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {"prefixItems": [{"type": "integer"}, {"type": "boolean"}]}}}"#);
        assert!(full(&g, "[]") && full(&g, "[1]") && full(&g, "[1, true]") && full(&g, r#"[1, true, "extra"]"#));
        assert!(!full(&g, r#"["bad"]"#) && !full(&g, r#"[1, "bad"]"#));
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {
            "type": "array", "items": [{"type": "string"}, {"type": "number"}], "additionalItems": false, "minItems": 2}}}"#);
        assert!(full(&g, r#"["k", 2.5]"#) && !full(&g, r#"["k"]"#) && !full(&g, r#"["k", 2.5, true]"#));
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {
            "type": "array", "prefixItems": [{"type": "string"}, {"type": "integer"}], "maxItems": 1}}}"#);
        assert!(full(&g, "[]") && full(&g, r#"["a"]"#) && !full(&g, r#"["a", 1]"#));
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {
            "type": "array", "prefixItems": [{"type": "string"}], "items": {"type": "integer"}, "minItems": 2, "maxItems": 3}}}"#);
        assert!(full(&g, r#"["a", 1]"#) && full(&g, r#"["a", 1, 2]"#));
        assert!(!full(&g, r#"["a"]"#) && !full(&g, r#"["a", 1, 2, 3]"#));
        assert!(rv(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "array", "prefixItems": [{"type": "string"}], "items": false, "minItems": 2}}}"#).is_err());
        assert!(rv(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "array", "prefixItems": [{"type": "string"}], "minItems": 2, "maxItems": 1}}}"#).is_err());
        assert!(rv(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "array", "prefixItems": [{"type": "string"}], "items": {"type": "integer"}, "minItems": 100000}}}"#).is_err());
        assert!(rv(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "array", "prefixItems": "bad"}}}"#).is_err());
        assert!(rv(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "object", "additionalProperties": 123}}}"#).is_err());

        // Homogeneous arrays (and empty `prefixItems: []`) also enforce `minItems` / `maxItems` and size bounds.
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 3}}}"#);
        assert!(full(&g, "[1, 2]") && full(&g, "[1, 2, 3]"));
        assert!(!full(&g, "[]") && !full(&g, "[1]") && !full(&g, "[1, 2, 3, 4]"));
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "array", "prefixItems": [], "items": {"type": "integer"}, "minItems": 2}}}"#);
        assert!(full(&g, "[1, 2]") && full(&g, "[1, 2, 3, 4]"));
        assert!(!full(&g, "[]") && !full(&g, "[1]"));
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "array", "items": {"type": "integer"}, "maxItems": 2}}}"#);
        assert!(full(&g, "[]") && full(&g, "[1]") && full(&g, "[1, 2]") && !full(&g, "[1, 2, 3]"));
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "array", "items": {"type": "integer"}, "maxItems": 0}}}"#);
        assert!(full(&g, "[]") && !full(&g, "[1]"));
        let g = rf(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 1}}}"#);
        assert!(full(&g, "[7]") && !full(&g, "[]") && !full(&g, "[7, 8]"));
        assert!(rv(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "array", "items": {"type": "integer"}, "minItems": 100000}}}"#).is_err());
        assert!(rv(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "array", "items": {"type": "integer"}, "maxItems": 100000}}}"#).is_err());

        // RFC 6901 URI fragment percent-decoding in local `$ref`s (percent-decoded before JSON Pointer evaluation).
        let g = rf(r##"{"type": "json_schema", "json_schema": {"schema": {
            "type": "object",
            "properties": {
                "u": {"$ref": "#/$defs/User%20Info"},
                "c": {"$ref": "#/$defs/caf%C3%A9"},
                "s": {"$ref": "#/$defs/a~1b"},
                "p": {"$ref": "#/$defs/c%25d"},
                "t": {"$ref": "#/$defs/m%7E0n"}
            },
            "required": ["u", "c", "s", "p", "t"],
            "$defs": {
                "User Info": {"type": "string"},
                "café": {"type": "integer"},
                "a/b": {"type": "boolean"},
                "c%d": {"type": "null"},
                "m~n": {"type": "integer"}
            }}}}"##);
        assert!(full(&g, r#"{"u": "hi", "c": 42, "s": true, "p": null, "t": 7}"#) && !full(&g, r#"{"u": 1, "c": 42, "s": true, "p": null, "t": 7}"#));
        assert!(rv(r##"{"type": "json_schema", "json_schema": {"schema": {"$ref": "#/$defs/bad%2", "$defs": {"bad%2": {"type": "string"}}}}}"##).is_err());
        assert!(rv(r##"{"type": "json_schema", "json_schema": {"schema": {"$ref": "#/$defs/bad%ZZ", "$defs": {"bad%ZZ": {"type": "string"}}}}}"##).is_err());
    }

    #[test]
    fn json_grammar() {
        let g = Grammar::parse(JSON_GBNF).unwrap();
        assert!(full(&g, r#"{"a": [1, -2.5e3, 1e10, 1e-10, 3e100, true, null], "b": {"c": "x\"\/é ✓"}}"#));
        assert!(full(&g, "{}"));
        assert!(!full(&g, r#"{"a": 1,}"#));
        assert!(!full(&g, "[1]"));
        assert!(!full(&g, r#"{"a": 01x}"#));
        assert!(prefix(&g, r#"{"key": [1, 2"#));
        assert!(!prefix(&g, "hello"));
        // A character split across tokens: the start of "é" is allowed inside a string, not after "{".
        let st = g.start();
        let (s1, p) = g.feed(&st, &[], b"{\"", &mut STEPS.clone()).unwrap();
        assert!(p.is_empty());
        let (s2, p) = g.feed(&s1, &[], &[0xc3], &mut STEPS.clone()).unwrap();
        assert_eq!(p, [0xc3]);
        assert!(g.feed(&s2, &p, &[0xa9], &mut STEPS.clone()).is_some_and(|(_, p)| p.is_empty()));
        assert!(g.feed(&st, &[], b"{\xc3", &mut STEPS.clone()).is_none());
    }

    #[test]
    fn utf8_surrogate_prefix_is_rejected_before_deadlocking() {
        let g = Arc::new(Grammar::parse(JSON_GBNF).unwrap());
        let st = g.start();
        let (s1, p) = g.feed(&st, &[], b"{\"", &mut STEPS.clone()).unwrap();
        assert!(p.is_empty());

        // Korean Hangul "한" (U+D55C = ED 95 9C) shares lead byte 0xED with UTF-8 surrogates and must still work split.
        let (s2, p1) = g.feed(&s1, &[], &[0xed], &mut STEPS.clone()).unwrap();
        assert_eq!(p1, [0xed]);
        let (s3, p2) = g.feed(&s2, &p1, &[0x95], &mut STEPS.clone()).unwrap();
        assert_eq!(p2, [0xed, 0x95]);
        assert!(g.feed(&s3, &p2, &[0x9c], &mut STEPS.clone()).is_some_and(|(_, p)| p.is_empty()));

        // Every 2-byte surrogate prefix (ED A0..=BF) has no valid UTF-8 completion and must be rejected immediately,
        // both in one token and split across tokens, so constrained decoding cannot enter an all--inf deadlock.
        for b2 in 0xa0u8..=0xbf {
            assert!(g.feed(&s1, &[], &[0xed, b2], &mut STEPS.clone()).is_none(), "combined 0xed 0x{b2:02x}");
            assert!(g.feed(&s2, &p1, &[b2], &mut STEPS.clone()).is_none(), "split 0xed + 0x{b2:02x}");
        }

        // End-to-end Constraint check: after `{"` and 0xED, surrogate continuation bytes are masked out while valid
        // Hangul continuation bytes stay allowed.
        // 0: `{"`, 1: [0xed], 2: [0x95], 3: [0x9c], 4: [0xa0], 5: [0xed, 0xa0], 6: [0x80], 7: eos
        let bytes = Arc::new(vec![
            b"{\"".to_vec(), vec![0xed], vec![0x95], vec![0x9c], vec![0xa0], vec![0xed, 0xa0], vec![0x80], vec![],
        ]);
        let mut c = Constraint { bias: vec![], gram: Some(Matcher { stacks: g.start(), g: g.clone(), part: vec![], bytes }), eos: vec![7], wait: None, think: None };
        c.accept(0);
        assert!(c.allows(1) && !c.allows(5));
        c.accept(1);
        assert!(c.allows(2) && !c.allows(4));
        let mut logits = vec![0.0; 8];
        c.mask(&mut logits);
        assert_eq!(logits[2], 0.0);
        assert_eq!(logits[4], f32::NEG_INFINITY);

        // With 0x0000..=0xD7FF excluded, lead byte 0xED can only lead to surrogates and must be refused, while 0xEE
        // (U+E000..=U+EFFF) stays allowed.
        let high_only = Grammar::parse(r"root ::= [^\x00-\ud7ff]").unwrap();
        let hs = high_only.start();
        assert!(high_only.feed(&hs, &[], &[0xed], &mut STEPS.clone()).is_none());
        assert!(high_only.feed(&hs, &[], &[0xee], &mut STEPS.clone()).is_some());
    }

    #[test]
    fn partial_utf8_respects_negated_range_unions_and_inverted_ranges() {
        // Adjacent negated ranges [0x80..=0x9F] and [0xA0..=0xBF] together cover all code points starting with 0xC2.
        let g = Grammar::parse(r"root ::= [^\u0080-\u009f\u00a0-\u00bf]").unwrap();
        let st = g.start();
        assert!(g.feed(&st, &[], &[0xc2], &mut STEPS.clone()).is_none());
        assert!(g.feed(&st, &[], &[0xc3], &mut STEPS.clone()).is_some());

        // Leaving a single uncovered code point (U+009F) still allows 0xC2.
        let g_gap = Grammar::parse(r"root ::= [^\u0080-\u009e\u00a0-\u00bf]").unwrap();
        let st_gap = g_gap.start();
        assert!(g_gap.feed(&st_gap, &[], &[0xc2], &mut STEPS.clone()).is_some());
        assert!(g_gap.feed(&st_gap, &[], &[0xc2, 0x9f], &mut STEPS.clone()).is_some());
        assert!(g_gap.feed(&st_gap, &[], &[0xc2, 0x9e], &mut STEPS.clone()).is_none());

        // An inverted positive range [0xB0..=0x90] matches no character, so 0xC2 must not be allowed as its prefix.
        let g_inv = Grammar::parse(r"root ::= [\u00b0-\u0090]").unwrap();
        assert!(g_inv.feed(&g_inv.start(), &[], &[0xc2], &mut STEPS.clone()).is_none());

        // Exhaustive check inside a JSON string: every 2-byte prefix of a 3- or 4-byte UTF-8 sequence is accepted iff
        // at least one valid UTF-8 completion exists.
        let json = Grammar::parse(JSON_GBNF).unwrap();
        let (in_str, _) = json.feed(&json.start(), &[], b"{\"", &mut STEPS.clone()).unwrap();
        for b1 in 0xe0u8..=0xf4 {
            let n = if b1 < 0xf0 { 3 } else { 4 };
            for b2 in 0x80u8..=0xbf {
                let got = json.feed(&in_str, &[], &[b1, b2], &mut STEPS.clone()).is_some();
                let valid = if n == 3 {
                    (0x80u8..=0xbf).any(|b3| std::str::from_utf8(&[b1, b2, b3]).is_ok())
                } else {
                    (0x80u8..=0xbf).any(|b3| std::str::from_utf8(&[b1, b2, b3, 0x80]).is_ok())
                };
                assert_eq!(got, valid, "prefix [0x{b1:02x}, 0x{b2:02x}]");
            }
        }
    }

    #[test]
    fn arithmetic_and_list_grammars() {
        let g = Grammar::parse(ARITH).unwrap();
        assert!(full(&g, "1+2=3\n"));
        assert!(full(&g, "(a*b_2) -7 = x\nx=1\n"));
        assert!(!full(&g, "(a * b) = 1\n"));
        assert!(!full(&g, "1+=3\n"));
        assert!(!full(&g, "1+2=3"));
        let g = Grammar::parse(LIST).unwrap();
        assert!(full(&g, "- one\n- two words\n"));
        assert!(!full(&g, "- \n"));
        assert!(!full(&g, "* one\n"));
    }

    #[test]
    fn grammar_syntax() {
        let g = Grammar::parse("root ::= \"a\"{2,3} [^x]? . # note\n").unwrap();
        assert!(full(&g, "aab") && full(&g, "aaa") && full(&g, "aaaqx") && full(&g, "aaaab") && !full(&g, "aaaxq") && !full(&g, "aaaaab") && !full(&g, "ab"));
        assert!(full(&Grammar::parse("root ::= (\"x\" | [0-9]){3,}").unwrap(), "x12x"));
        assert!(Grammar::parse("root ::= foo").is_err());
        assert!(Grammar::parse("start ::= \"a\"").is_err());
        assert!(Grammar::parse("root ::= \"a\"\nroot ::= \"b\"").is_err());
        assert!(Grammar::parse("root ::= (\"a\"").is_err());
        // Left recursion, and grammars that are too big to write out or expand, are refused (a request's grammar).
        assert!(Grammar::parse("root ::= root \"a\" | \"b\"").is_err());
        assert!(Grammar::parse(&format!("root ::= {}\"a\"{}", "(".repeat(100), ")".repeat(100))).is_err());
        assert!(Grammar::parse("root ::= \"a\"{100000}").is_err() && Grammar::parse("root ::= ((\"a\"{1000}){1000}){1000}").is_ok());
        let blow: String = (0..40).map(|i| format!("r{i} ::= r{} r{} | \"\"\n", i + 1, i + 1)).collect();
        assert!(Grammar::parse(&format!("root ::= r0\n{blow}r40 ::= \"y\"")).is_err());
        assert!(Grammar::parse(&"a".repeat(MAX_CHARS + 1)).is_err());
        // Stacks that grow with the text spend the budget by their depth and end (refused) instead of running on.
        let g = Grammar::parse("root ::= \"a\" root \"b\" | \"\"").unwrap();
        assert!(full(&g, &format!("{}{}", "a".repeat(50), "b".repeat(50))) && !prefix(&g, &"a".repeat(5000)));
    }

    #[test]
    fn logit_bias_forms() {
        use serde_json::json;
        assert_eq!(parse_bias(&json!({"15": 5, "hi": -100})).unwrap(), [(BiasKey::Id(15), 5.0), (BiasKey::Text("hi".into()), f32::NEG_INFINITY)]);
        assert_eq!(parse_bias(&json!([[15, false], ["hi", 1.5]])).unwrap(), [(BiasKey::Id(15), f32::NEG_INFINITY), (BiasKey::Text("hi".into()), 1.5)]);
        assert!(parse_bias(&json!({"1": 101})).is_err() && parse_bias(&json!([[1]])).is_err() && parse_bias(&json!(3)).is_err());
    }
}
