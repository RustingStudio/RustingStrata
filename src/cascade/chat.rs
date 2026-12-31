//! Greedy text generation and one cached conversation for Cascade.
use super::Cascade;
pub use crate::deepseek::chat::gpu_defaults;
use crate::{
    chat::{Hold, Jinja, Msg, Think},
    gguf::Gguf,
    serve,
    tokenizer::Tokenizer,
};
use anyhow::{Context, Result, ensure};
use std::io::{BufRead, Write};

fn template(g: &Gguf) -> Result<Jinja> {
    let source = g
        .get("tokenizer.chat_template")?
        .as_str()
        .context("missing Cascade chat template")?;
    Jinja::new("Cascade", source.to_owned(), "<s>", "<|im_end|>", false)
}

fn begin(m: &mut Cascade, ids: &[u32]) -> Result<usize> {
    ensure!(
        !ids.is_empty() && ids.len() < m.cfg.n_ctx,
        "{}",
        serve::too_long(ids.len(), m.cfg.n_ctx)
    );
    if ids.len() <= m.toks.len() || !ids.starts_with(&m.toks) {
        m.reset();
    }
    Ok(m.toks.len())
}

fn decode(
    m: &mut Cascade,
    tok: &Tokenizer,
    mut logits: Vec<f32>,
    n: usize,
    lim: &mut Option<crate::grammar::Constraint>,
    mut emit: impl FnMut(&str) -> bool,
) -> Result<(Vec<u32>, bool)> {
    let eos = tok.eos_ids();
    let mut ids = Vec::new();
    let mut bytes = vec![];
    for _ in 0..n.min(m.cfg.n_ctx - m.toks.len()) {
        let id = crate::grammar::greedy(lim, &mut logits);
        if eos.contains(&id) {
            return Ok((ids, true));
        }
        ids.push(id);
        crate::term::decoded(1);
        bytes.extend_from_slice(tok.token_bytes(id));
        let piece = match std::str::from_utf8(&bytes) {
            Ok(s) => Some(std::borrow::Cow::Borrowed(s)),
            Err(e) if e.error_len().is_none() => None,
            Err(_) => Some(String::from_utf8_lossy(&bytes)),
        };
        if let Some(piece) = piece {
            if !emit(&piece) {
                break;
            }
            bytes.clear();
        }
        if ids.len() == n || m.toks.len() + 1 == m.cfg.n_ctx {
            break;
        }
        logits = m.step(id);
    }
    Ok((ids, false))
}

fn show(s: &str) -> bool {
    print!("{s}");
    std::io::stdout().flush().is_ok()
}

pub fn generate(g: &Gguf, prompt: &str, n: usize) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = Cascade::new(g)?;
    let ids = tok.encode_special(prompt, true)?;
    begin(&mut m, &ids)?;
    let logits = m.prefill(&ids);
    let (out, _) = decode(&mut m, &tok, logits, n, &mut None, show)?;
    println!();
    if std::env::var_os("STRATA_DS_TRACE").is_some() {
        crate::say!("prompt tokens: {ids:?}, output tokens: {out:?}");
        crate::say!(
            "GPU (backend, expert matrices, bytes): {:?}",
            crate::deepseek::mat::dev_info()
        );
    }
    Ok(())
}

pub fn chat(g: &Gguf, system: Option<String>, n: usize, think: bool) -> Result<()> {
    gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = Cascade::new(g)?;
    let tpl = template(g)?;
    let mut msgs: Vec<_> = system.iter().map(|s| Msg::new("system", s)).collect();
    let mut lines = std::io::stdin().lock().lines();
    loop {
        print!("{}", crate::term::prompt());
        std::io::stdout().flush()?;
        let Some(line) = lines.next() else { break };
        let line = line?;
        if line.is_empty() {
            continue;
        }
        msgs.push(Msg::new("user", &line));
        let ids = tok.encode_special(&tpl.render(&msgs, &[], think, false, None, true)?, true)?;
        let keep = begin(&mut m, &ids)?;
        let logits = m.prefill(&ids[keep..]);
        let (out, _) = decode(&mut m, &tok, logits, n, &mut None, show)?;
        println!();
        let reply = tok.decode(&out)?;
        msgs.push(Msg::new(
            "assistant",
            reply.split_once("</think>").map_or(&reply, |(_, a)| a.trim_start()),
        ));
    }
    Ok(())
}

pub fn serve<'a>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str, default_think: bool) -> Result<serve::Own<'a>> {
    use serde_json::json;
    gpu_defaults();
    let tpl = template(g)?;
    let mut m = Cascade::new(g)?;
    // Warm up the dense projections without filling the expert cache with a synthetic prompt.
    if std::env::var("STRATA_WARMUP").as_deref() != Ok("0") {
        m.step(tok.bos().context("missing Cascade BOS")?);
        m.reset();
    }
    Ok(Box::new(move |c, q| {
        ensure!(
            q.tools.is_empty() && q.messages.iter().all(|m| m.images.is_empty()),
            "Cascade currently supports text only"
        );
        let mut lim = crate::grammar::Constraint::new(q, tok)?;
        let think = q.think.unwrap_or(default_think) && !matches!(q.reasoning_effort.as_deref(), Some("none" | "off"));
        let text = tpl.render(&q.messages, &[], think, false, None, true)?;
        let ids = tok.encode_special(&text, true)?;
        let keep = begin(&mut m, &ids)?;
        let start = std::time::Instant::now();
        if q.stream && !q.head_sent {
            write!(c, "{}", serve::sse_head(c))?;
        }
        let logits = serve::read_prompt(c, q, name, ids.len(), || {
            crate::term::reused(keep);
            Ok(m.prefill(&ids[keep..]))
        })?;
        let prefill_s = start.elapsed().as_secs_f64();
        let mut split = Think::new(text.trim_end().ends_with("<think>"));
        let mut reasoning = String::new();
        let mut hold = Hold::new(false, q.stop.clone());
        let chunk = |delta: serde_json::Value, finish: Option<&str>| json!({"object":"chat.completion.chunk","model":name,"choices":[{"index":0,"delta":delta,"finish_reason":finish}]});
        let mut send = |(r, a): (String, String)| {
            reasoning.push_str(&r);
            let visible = hold.push(&a);
            if q.stream {
                if !r.is_empty() && writeln!(c, "data: {}\n", chunk(json!({"reasoning_content":r}), None)).is_err() {
                    return false;
                }
                if !visible.is_empty() && writeln!(c, "data: {}\n", chunk(json!({"content":visible}), None)).is_err() {
                    return false;
                }
            }
            !hold.stopped
        };
        let (out, stop) = decode(&mut m, tok, logits, q.max_tokens.unwrap_or(usize::MAX), &mut lim, |p| {
            send(split.feed(p))
        })?;
        send(split.finish());
        let finish = if stop || hold.stopped { "stop" } else { "length" };
        let done = serve::Done {
            prompt: ids.len(),
            cached: keep,
            completion: out.len(),
            prefill_s,
            finish,
            drafts: None,
        };
        let usage = json!({"prompt_tokens":ids.len(),"completion_tokens":out.len(),"total_tokens":ids.len()+out.len(),"prompt_tokens_details":{"cached_tokens":keep}});
        if q.stream {
            if !hold.rest().is_empty() {
                writeln!(c, "data: {}\n", chunk(json!({"content":hold.rest()}), None))?;
            }
            let mut last = chunk(json!({}), Some(finish));
            last["timings"] = done.timings(start);
            last["usage"] = usage.clone();
            writeln!(c, "data: {last}\n")?;
            if q.include_usage {
                writeln!(
                    c,
                    "data: {}\n",
                    json!({"object":"chat.completion.chunk","model":name,"choices":[],"usage":usage})
                )?;
            }
            write!(c, "data: [DONE]\n\n")?;
        } else {
            let msg = json!({"role":"assistant","content":hold.text,"reasoning_content":reasoning});
            let body = json!({"object":"chat.completion","model":name,"choices":[{"index":0,"message":msg,"finish_reason":finish}],"usage":usage,"timings":done.timings(start)});
            serve::send(c, "200 OK", "application/json", &body.to_string());
        }
        Ok(done)
    }))
}
