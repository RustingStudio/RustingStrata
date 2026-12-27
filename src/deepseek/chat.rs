//! `rustingstrata chat` for DeepSeek-V4.1: greedy, CUDA or Vulkan for the matvecs and expert staging, KV kept across turns.
use super::forward::DsModel;
use crate::{chat::{Msg, Template}, gguf::{Gguf, Value}, tokenizer::Tokenizer};
use std::io::{BufRead, Write};

pub fn gpu_defaults() {
    // GPU on by default. The expert cache is sized from free VRAM unless STRATA_DS_GPU_EXPERTS says otherwise.
    if std::env::var_os("STRATA_DS_GPU").is_none() { unsafe { std::env::set_var("STRATA_DS_GPU", "1") } }
}

/// `gpu_defaults` for DeepSeek itself: without `--device` (STRATA_DS_DEVICES unset) it runs on every CUDA device, as
/// `rustingstrata interface` does, so a second card adds VRAM for the expert cache instead of sitting idle.
pub fn ds_defaults() {
    gpu_defaults();
    let cuda = std::env::var("STRATA_DS_BACKEND").map_or(true, |b| b == "cuda");
    if cuda && std::env::var_os("STRATA_DS_DEVICES").is_none() {
        let n = crate::cuda::device_uuids().len();
        if let Some(v) = default_devices(n) { unsafe { std::env::set_var("STRATA_DS_DEVICES", v) } }
    }
}

/// STRATA_DS_DEVICES for `n` CUDA devices: all of them, or None (the default device 0) for fewer than two.
fn default_devices(n: usize) -> Option<String> {
    (n > 1).then(|| (0..n).map(|d| d.to_string()).collect::<Vec<_>>().join(","))
}

#[test]
fn every_cuda_device_by_default() {
    assert_eq!(default_devices(0), None);
    assert_eq!(default_devices(1), None);
    assert_eq!(default_devices(2).as_deref(), Some("0,1"));
    assert_eq!(default_devices(4).as_deref(), Some("0,1,2,3"));
}

fn with_images(text: &str, count: usize) -> String {
    if count == 0 { return text.into(); }
    let mark = crate::chat::IMAGE_MARK;
    if text.contains("<image>") { return text.replace("<image>", mark); }
    format!("{}{text}", format!("{mark}\n\n").repeat(count))
}

/// Keep actual features separate from the token history. An image row is never a vocabulary lookup.
fn prompt(m: &DsModel, tok: &Tokenizer, text: &str, images: &[&str], path: Option<&std::path::Path>, ctx: usize)
    -> anyhow::Result<(Vec<u32>, Vec<Vec<f32>>)>
{
    use crate::vision;
    use anyhow::{Context, ensure};
    if images.is_empty() { return Ok((tok.encode(text)?, vec![])); }
    ensure!(m.supports_images(), "DeepSeek image input needs the 1214 text weights with vision routing bias");
    let mark = crate::chat::IMAGE_MARK;
    ensure!(text.matches(mark).count() == images.len(), "image placeholder count differs from the number of images");
    let p = vision::VisionProjector::open(path.context("DeepSeek images need a deepseek41v mmproj")?)?;
    ensure!(p.cfg().kind == vision::ProjectorKind::DeepSeek41V, "expected a deepseek41v projector");
    vision::validate_projection(p.cfg(), m.cfg.n_embd)?;
    let mut parts = text.split(mark);
    let mut ids = tok.encode(parts.next().unwrap())?;
    let mut features = Vec::new();
    for (src, rest) in images.iter().zip(parts) {
        ensure!(crate::chat::video_source(src).is_none(), "video input is not supported for deepseek41");
        let img = vision::load_image(src)?;
        let (n, _) = p.count_tokens(img.width() as usize, img.height() as usize)?;
        let tail = tok.encode(rest)?;
        let total = ids.len() + n + tail.len();
        ensure!(total <= ctx, "{}", crate::serve::too_long(total, ctx));
        let (block, _, _) = vision::encode_image(&p, &img)?;
        ids.extend(std::iter::repeat_n(super::forward::IMAGE, block.len()));
        features.extend(block);
        ids.extend(tail);
    }
    Ok((ids, features))
}

/// `rustingstrata generate`: raw prompt (no template), greedy, prints the continuation.
pub fn generate(g: &Gguf, prompt: &str, n: usize) -> anyhow::Result<()> {
    generate_images(g, prompt, n, &[], None)
}

pub fn generate_images(g: &Gguf, text: &str, n: usize, images: &[String], mmproj: Option<&std::path::Path>) -> anyhow::Result<()> {
    ds_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = DsModel::new(g)?;
    let eos = tok.eos_ids();
    let sources: Vec<_> = images.iter().map(String::as_str).collect();
    let (ids, features) = prompt(&m, &tok, &with_images(text, images.len()), &sources, mmproj, ctx_limit(g))?;
    anyhow::ensure!(!ids.is_empty(), "empty prompt");
    let mut logits = m.prefill_images(&ids, &features)?;
    let (mut out, mut shown) = (vec![], 0);
    for i in 0..n {
        let next = logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
        if eos.contains(&next) { break; }
        out.push(next);
        crate::term::decoded(1);
        let s = tok.decode(&out)?;
        if !s.ends_with('\u{FFFD}') && s.len() > shown && s.is_char_boundary(shown) {
            print!("{}", &s[shown..]);
            std::io::stdout().flush()?;
            shown = s.len();
        }
        if i + 1 < n { logits = m.step(next); }
    }
    println!();
    Ok(())
}

pub fn chat(g: &Gguf, system: Option<String>, n: usize, think: bool) -> anyhow::Result<()> {
    chat_images(g, system, n, think, &[], None)
}

pub fn chat_images(g: &Gguf, system: Option<String>, n: usize, think: bool, images: &[String], mmproj: Option<&std::path::Path>) -> anyhow::Result<()> {
    ds_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = DsModel::new(g)?;
    let eos = tok.eos_ids();
    let tpl = Template::Ds;
    let mut first = true;
    let stdin = std::io::stdin();
    loop {
        print!("{}", crate::term::prompt());
        std::io::stdout().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 { break; }
        let line = line.trim_end();
        if line.is_empty() { continue; }
        // First turn: the full template. Later turns: the cache already holds everything up to the reply, so append only
        // the end-of-sentence token and the next user turn (earlier think blocks stay in the cache).
        let text = if first {
            let mut msgs: Vec<Msg> = system.iter().map(|s| Msg::new("system", s)).collect();
            msgs.push(Msg::new("user", &with_images(line, images.len())));
            tpl.render(&msgs, &[], think, false, true)
        } else {
            format!("<｜end▁of▁sentence｜><｜User｜>{line}<｜Assistant｜>{}", if think { "<think>" } else { "</think>" })
        };
        let sources: Vec<_> = if first { images.iter().map(String::as_str).collect() } else { vec![] };
        let (ids, features) = prompt(&m, &tok, &text, &sources, mmproj, ctx_limit(g))?;
        first = false;
        let mut logits = m.prefill_images(&ids, &features)?;
        let (mut out, mut shown) = (vec![], 0);
        for i in 0..n {
            let next = logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
            if eos.contains(&next) { break; }
            out.push(next);
            crate::term::decoded(1);
            let s = tok.decode(&out)?;
            if !s.ends_with('\u{FFFD}') && s.len() > shown && s.is_char_boundary(shown) {
                print!("{}", &s[shown..]);
                std::io::stdout().flush()?;
                shown = s.len();
            }
            if i + 1 < n { logits = m.step(next); }
        }
        println!();
    }
    Ok(())
}

/// Prompt plus reply limit per request: `--ctx`, else `STRATA_DS_CTX`, else the model's trained context.
/// ponytail: only checked against llama.cpp up to a 1425-token prompt; the candidate-block prune (beyond 4096 compressed rows) is not implemented.
fn ctx_limit(g: &Gguf) -> usize {
    let arch = g.meta.get("general.architecture").and_then(Value::as_str).unwrap_or_default();
    crate::ctx_limit(std::env::var("STRATA_DS_CTX").ok().and_then(|v| v.parse().ok())
        .or_else(|| g.meta.get(&format!("{arch}.context_length")).and_then(Value::as_u64).map(|v| v as usize)).unwrap_or(usize::MAX))
}

/// The chat of `rustingstrata serve` for DeepSeek (see `serve::Own`): one request at a time, JSON or SSE.
/// Earlier reasoning is kept by default, like llama-server (`chat_template_kwargs.preserve_thinking:false` drops it).
/// ponytail: greedy only; the KV cache is reused only when the new prompt extends the last sequence.
pub fn serve<'a>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str) -> anyhow::Result<crate::serve::Own<'a>> {
    serve_images(g, tok, name, None)
}

fn begin_sse(c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest) {
    if q.stream && !q.head_sent {
        let _ = write!(c, "{}", crate::serve::sse_head(c));
        q.head_out.set(true);
    }
}

pub fn serve_images<'a>(g: &'a Gguf, tok: &'a Tokenizer, name: &'a str, mmproj: Option<std::path::PathBuf>) -> anyhow::Result<crate::serve::Own<'a>> {
    use serde_json::json;
    ds_defaults();
    let mut m = DsModel::new(g)?;
    crate::serve::warm_up(tok, |ids| { m.prefill(ids); m.reset(); })?;
    let eos = tok.eos_ids();
    let ctx = ctx_limit(g);
    Ok(Box::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
        let mut lim = crate::grammar::Constraint::new(q, tok)?;
        let text = Template::Ds.render(&q.messages, &q.tools, q.think.unwrap_or(false), q.preserve_thinking.unwrap_or(true), true);
        let images: Vec<_> = q.messages.iter().flat_map(|msg| msg.images.iter().map(String::as_str)).collect();
        let (ids, features) = prompt(&m, tok, &text, &images, mmproj.as_deref(), ctx)?;
        anyhow::ensure!(!ids.is_empty(), "cannot encode prompt");
        anyhow::ensure!(ids.len() <= ctx, "{}", crate::serve::too_long(ids.len(), ctx));
        let t = std::time::Instant::now();
        #[cfg(feature = "cvec")]
        if m.has_cvec() {
            let want = q.cvec.unwrap_or_else(crate::cvec::active_enabled);
            if m.cvec_kv_on() != want { m.reset(); m.set_cvec_enabled(want); }
        }
        let keep = if images.is_empty() && m.toks.len() < ids.len() && ids.starts_with(&m.toks) { m.toks.len() } else { m.reset(); 0 };
        begin_sse(c, q);
        let mut logits = crate::serve::alive_prompt(c, q, name, ids.len(), || { crate::term::reused(keep); m.prefill_images(&ids[keep..], &features) })?;
        let prefill_s = t.elapsed().as_secs_f64();
        let n = q.max_tokens.unwrap_or(usize::MAX).min(ctx - ids.len());
        let chunk = |d: serde_json::Value, fin: Option<&str>| json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]});
        let tools = q.tool_calls && !q.tools.is_empty();
        let mut hold = crate::chat::Hold::new(tools, q.stop.clone()).tagged(Template::Ds.call_tag());
        let (mut out, mut shown, mut done) = (vec![], 0, "length");
        let mut alive = std::time::Instant::now();
        for i in 0..n {
            let next = crate::grammar::greedy(&mut lim, &mut logits);
            if eos.contains(&next) { done = "stop"; break; }
            out.push(next);
            crate::term::decoded(1);
            let s = tok.decode(&out).unwrap_or_default();
            if !s.ends_with('\u{FFFD}') && s.len() > shown && s.is_char_boundary(shown) {
                let t = hold.push(&s[shown..]);
                shown = s.len();
                if q.stream && !(if t.is_empty() { crate::serve::held(c, &mut alive) } else { write!(c, "data: {}\n\n", chunk(json!({"content": t}), None)).is_ok() }) { break; }
                if hold.stopped { break; }
            }
            if i + 1 < n { logits = m.step(next); }
        }
        let s = tok.decode(&out).unwrap_or_default();
        if s.len() > shown && s.is_char_boundary(shown) { hold.push(&s[shown..]); }
        let calls = if tools { Template::Ds.parse_calls(&hold.text, &q.tools) } else { None };
        let done = if calls.is_some() { "tool_calls" } else if hold.stopped { "stop" } else { done };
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
        }
        else {
            let message = match &calls { Some(x) => calls_json(x, false), None => json!({"role": "assistant", "content": hold.text}) };
            let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": done}],
                "usage": usage, "timings": timings});
            crate::serve::send(c, "200 OK", "application/json", &b.to_string());
        }
        Ok(d)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn sse_error_after_head_writes_data_frame_not_second_http_status() {
        for after_token in [false, true] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let addr = listener.local_addr().unwrap();
            let client = std::thread::spawn(move || {
                let mut stream = std::net::TcpStream::connect(addr).expect("connect loopback");
                let mut out = String::new();
                stream.read_to_string(&mut out).expect("read loopback");
                out
            });
            let (mut srv, _) = listener.accept().expect("accept loopback");
            let q = crate::serve::chat_request(br#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#).unwrap();
            assert!(!q.head_sent && !q.head_out.get());
            begin_sse(&mut srv, &q);
            assert!(q.head_out.get(), "begin_sse must mark head_out so main.rs emits SSE errors");
            if after_token {
                write!(srv, "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"hi\"}}}}]}}\n\n").unwrap();
            }
            let err = anyhow::anyhow!("GPU 0 sync failed after expert slot copy");
            let reply = crate::serve::error_reply(&srv, q.head_sent || q.head_out.get(), &err);
            srv.write_all(reply.as_bytes()).unwrap();
            drop(srv);
            let raw = client.join().unwrap();
            assert_eq!(raw.matches("HTTP/1.1 ").count(), 1, "must emit exactly one HTTP status line: {raw}");
            assert!(raw.starts_with("HTTP/1.1 200 OK\r\n"));
            assert!(raw.contains("data: {\"error\":"));
            assert!(raw.contains("GPU 0 sync failed after expert slot copy"));
        }
    }
}
