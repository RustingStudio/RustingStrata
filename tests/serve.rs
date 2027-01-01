use rusting_strata::chat::{Hold, Jinja, Json, Msg, Template};
use rusting_strata::serve::{Deadline, Keys, Who, chat_request, host_ok, hub_models, key_ok, list_models, messages_body, models, read_request};

/// Requests in tests/fixtures/chat match llama.cpp's Jinja rendering (tools/gen_chat_fixtures.py), apart from the
/// intentional preservation cases below; a request llama.cpp rejects must be rejected too.
#[test]
fn prompts_match_llama_cpp() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat/");
    let read = |f: &str| std::fs::read_to_string(format!("{dir}{f}")).unwrap();
    // Json keeps key order, which the prompt depends on (serde_json's map sorts keys).
    let Json::Obj(reqs) = serde_json::from_str(&read("requests.json")).unwrap() else { panic!() };
    for name in ["qwen36", "qwen3-4b-2507", "qwen3-30b-2507", "qwen3next", "minicpm5"] {
        let tpl = Template::detect(Some(&read(&format!("{name}.jinja"))));
        let want: serde_json::Value = serde_json::from_str(&read(&format!("{name}.json"))).unwrap();
        for (case, body) in &reqs {
            // Qwen's own template drops a system message after the first two; ours keeps it in place (#143).
            if case == "two_systems" && matches!(tpl, Template::Xml) { continue }
            // Preserve structured MiniCPM5 arguments instead of llama.cpp's lossy Jinja string conversion.
            if case == "value_types" && matches!(tpl, Template::MiniCpm5) { continue }
            let q = chat_request(body.dump().as_bytes());
            match want[case].as_str() {
                // llama-server applies BOS when tokenizing, but MiniCPM5's renderer writes it explicitly.
                Some(w) => { let q = q.unwrap(); let expected = if name == "minicpm5" { format!("<s>{w}") } else { w.to_owned() }; assert_eq!(tpl.render(&q.messages, &q.tools, q.think.unwrap_or(false), false, true), expected, "{name} {case}") }
                None => assert!(q.is_err(), "{name} {case} should be rejected"),
            }
        }
    }
}

/// The fixture templates rendered by the Jinja engine (`--chat-template`) give llama.cpp's prompts exactly (one noted
/// exception): this checks the context (messages, tools, calls, thinking) is the one llama.cpp passes.
#[test]
fn jinja_prompts_match_llama_cpp() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat/");
    let read = |f: &str| std::fs::read_to_string(format!("{dir}{f}")).unwrap();
    let Json::Obj(reqs) = serde_json::from_str(&read("requests.json")).unwrap() else { panic!() };
    for name in ["qwen36", "qwen3-4b-2507", "qwen3-30b-2507", "qwen3next", "minicpm5"] {
        let src = read(&format!("{name}.jinja"));
        let tpl = Template::detect(Some(&src));
        // llama.cpp drops the BOS the template prints and adds it when tokenizing; MiniCPM5 asks for it.
        let bos = if name == "minicpm5" { "<s>" } else { "" };
        let j = Jinja::new(name, src, bos, "", !bos.is_empty()).unwrap();
        let want: serde_json::Value = serde_json::from_str(&read(&format!("{name}.json"))).unwrap();
        for (case, body) in &reqs {
            // llama.cpp prints a list argument as its items run together and an object as nothing; we print both.
            if case == "value_types" && name == "minicpm5" { continue }
            let got = chat_request(body.dump().as_bytes()).and_then(|q| tpl.prompt(Some(&j), &q.messages, &q.tools, q.think.unwrap_or(false), false, true));
            match want[case].as_str() {
                Some(w) => assert_eq!(got.unwrap(), format!("{bos}{w}"), "{name} {case}"),
                None => assert!(got.is_err(), "{name} {case} should be rejected"),
            }
        }
    }
}

/// The chat templates of GGUFs on this machine, rendered by the Jinja engine, give the built-in renderer's prompt
/// for the fixture requests. Skips the files that are missing.
#[test]
fn jinja_matches_builtin_on_gguf_templates() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat/");
    let Json::Obj(reqs) = serde_json::from_str(&std::fs::read_to_string(format!("{dir}requests.json")).unwrap()).unwrap() else { panic!() };
    let home = std::env::var("HOME").unwrap_or_default();
    for path in [
        format!("{home}/models/Qwen4-35B-A3B-Uncensored/Qwen4-35B-A3B-Uncensored-AD-Q5_K_M.gguf"),
        format!("{home}/models/Qwen3-0.6B-Q8_0.gguf"),
        "/mnt/ollama/models/bonsai/Ternary-Bonsai-2-2B-Q2_0.gguf".into(),
    ] {
        let Ok(g) = rusting_strata::gguf::Gguf::open(std::path::Path::new(&path)) else { continue };
        let Some(src) = g.meta.get("tokenizer.chat_template").and_then(|v| v.as_str()) else { continue };
        let tpl = Template::detect(Some(src));
        let j = Jinja::new(&path, src.into(), "", "", false).unwrap();
        for (case, body) in &reqs {
            // The built-in renderer keeps a later system message that Qwen's template drops or refuses.
            if case == "two_systems" { continue }
            let Ok(q) = chat_request(body.dump().as_bytes()) else { continue };
            // Qwen4's template keeps a `<think>` block written into a reply's content; the built-in one moves it out.
            if matches!(tpl, Template::Qwen4 { .. }) && q.messages.iter().any(|m| m.content.contains("</think>")) { continue }
            for (think, preserve, effort) in [(false, false, None), (true, false, None), (true, true, None), (true, false, Some("xhigh")), (true, true, Some("low")), (false, false, Some("off"))] {
                // The built-in renderer keeps earlier think blocks for templates that have no `preserve_thinking`.
                if preserve && !src.contains("preserve_thinking") { continue }
                let (tpl, think) = tpl.with_effort(effort, Some(think));
                let think = think.unwrap();
                let want = tpl.render(&q.messages, &q.tools, think, preserve, true);
                assert_eq!(tpl.prompt(Some(&j), &q.messages, &q.tools, think, preserve, true).unwrap(), want, "{path} {case} think={think} preserve={preserve} {effort:?}");
                // A prefill: the reply is continued from the text of a last assistant message.
                let mut msgs = q.messages.clone();
                if msgs.last().is_some_and(|m| m.role == "assistant") { continue }
                msgs.push(Msg::new("assistant", "Sure, the answer is"));
                let want = tpl.render_open(&msgs, &q.tools, think, preserve).unwrap();
                assert_eq!(tpl.prompt_open(Some(&j), &msgs, &q.tools, think, preserve).unwrap().unwrap(), want, "prefill {path} {case} think={think} preserve={preserve} {effort:?}");
            }
        }
    }
}

/// A hand-written template: Python string and dict methods, namespace, slicing, dict-literal `tojson`, image marks
/// passing through, `raise_exception`, and load errors that name the file and line.
#[test]
fn jinja_base_template() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat/");
    let src = std::fs::read_to_string(format!("{dir}base.jinja")).unwrap();
    let j = Jinja::new("base.jinja", src, "<s>", "</s>", true).unwrap();
    let body = r#"{"messages": [{"role": "system", "content": " Be kind. "}, {"role": "user", "content": [{"type": "text", "text": "Look"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]},
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": "{\"b\": 1.5, \"a\": [true, null]}"}}]},
        {"role": "user", "content": "/help me"}],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]}"#;
    let q = chat_request(body.as_bytes()).unwrap();
    let got = Template::Xml.prompt(Some(&j), &q.messages, &q.tools, true, false, true).unwrap();
    let want = format!("<s>System: Be kind.\nTool: {{\"name\": \"f\", \"n\": 1}}\nUser: Look\n{}\nBot: \nCall: f {{\"b\": 1.5, \"a\": [true, null]}}\nUser (command): /help\nBot:", rusting_strata::chat::IMAGE_MARK);
    assert_eq!(got, want);
    let bad = [Msg::new("user", "hi"), Msg::new("tool", "x")];
    let e = j.render(&bad, &[], true, false, None, true).unwrap_err().to_string();
    assert!(e.contains("base.jinja") && e.contains("unknown role tool"), "{e}");
    let e = Jinja::new("bad.jinja", "hi\n\n{% if x %}".into(), "", "", false).err().unwrap().to_string();
    assert!(e.starts_with("chat template bad.jinja line 3"), "{e}");
}

#[test]
fn minicpm5_tool_separators_preserve_history() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat/");
    let read = |f: &str| std::fs::read_to_string(format!("{dir}{f}")).unwrap();
    let Json::Obj(reqs) = serde_json::from_str(&read("minicpm5-extra-requests.json")).unwrap() else { panic!() };
    let want: serde_json::Value = serde_json::from_str(&read("minicpm5-extra.json")).unwrap();
    let tpl = Template::detect(Some(&read("minicpm5.jinja")));
    for (case, body) in reqs {
        let q = chat_request(body.dump().as_bytes()).unwrap();
        let prompt = tpl.render(&q.messages, &q.tools, q.think.unwrap_or(false), false, true);
        // The reference drops `middle` and `after`; keep them around the two calls instead.
        let reference = want[&case].as_str().unwrap();
        assert!(!reference.contains("middle") && !reference.contains("after<|im_end|>"));
        assert!(prompt.contains("before<function name=\"get_weather\">"), "{prompt}");
        assert!(prompt.contains("</function>middle<function name=\"get_time\">"), "{prompt}");
        assert!(prompt.contains("</function>after<|im_end|>"), "{prompt}");
        assert!(!prompt.contains("<tool_sep>"));
    }
}

#[test]
fn minicpm5_structured_tool_arguments_survive_history() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat/");
    let read = |f: &str| std::fs::read_to_string(format!("{dir}{f}")).unwrap();
    let Json::Obj(reqs) = serde_json::from_str(&read("requests.json")).unwrap() else { panic!() };
    let body = &reqs.iter().find(|(name, _)| name == "value_types").unwrap().1;
    let q = chat_request(body.dump().as_bytes()).unwrap();
    let prompt = Template::MiniCpm5.render(&q.messages, &q.tools, false, false, true);
    assert!(prompt.contains(r#"<param name="n">None</param>"#), "{prompt}");
    assert!(prompt.contains(r#"<param name="l">[1, "é\u0001"]</param>"#), "{prompt}");
    assert!(prompt.contains(r#"<param name="o">{"b": 1, "a": 2}</param>"#), "{prompt}");
}

#[test]
fn json_keeps_key_order_and_scales() {
    let j: Json = serde_json::from_str(r#"{"b": 1, "a": 2, "b": 3}"#).unwrap();
    assert_eq!(j.dump(), r#"{"b": 3, "a": 2}"#);
    // 200k distinct keys: quadratic duplicate checks would take minutes.
    let big = format!("{{{}}}", (0..200_000).map(|i| format!("\"k{i}\":0")).collect::<Vec<_>>().join(","));
    let t = std::time::Instant::now();
    let Json::Obj(o) = serde_json::from_str(&big).unwrap() else { panic!() };
    assert_eq!(o.len(), 200_000);
    assert!(t.elapsed().as_secs() < 5);
}

#[test]
fn detects_template_family() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat/");
    let t = |f: &str| Template::detect(Some(&std::fs::read_to_string(format!("{dir}{f}.jinja")).unwrap()));
    assert_eq!(t("qwen36"), Template::Xml);
    assert_eq!(t("qwen3-4b-2507"), Template::Json { reasoning: true, hybrid: false });
    assert_eq!(t("qwen3next"), Template::Json { reasoning: false, hybrid: false });
}

#[test]
fn parses_tool_calls() {
    let tools: Vec<Json> = serde_json::from_str(r#"[{"type":"function","function":{"name":"get_weather","parameters":
        {"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"code":{"type":"string"}}}}}]"#).unwrap();
    let xml = "Checking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n\
        <parameter=code>\n12\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=other>\n<parameter=x>\n[1, \"a\"]\n</parameter>\n\
        <parameter=y>\nnot json\n</parameter>\n<parameter=z>\nFalse\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(Template::Xml.parse_calls(xml, &tools), Some(("Checking.".into(), vec![
        ("get_weather".into(), r#"{"city": "Paris", "days": 3, "code": "12"}"#.into()),
        ("other".into(), r#"{"x": [1, "a"], "y": "not json", "z": false}"#.into())])));
    let js = Template::Json { reasoning: true, hybrid: false };
    assert_eq!(js.parse_calls("<tool_call>\n{\"name\": \"f\", \"arguments\": {\"b\": 1, \"a\": \"é\"}}\n</tool_call>", &[]),
        Some((String::new(), vec![("f".into(), r#"{"b": 1, "a": "é"}"#.into())])));
    assert_eq!(js.parse_calls(r#"<tool_call>{"name": "f", "arguments": "{\"a\": 1}"}</tool_call>"#, &[]),
        Some((String::new(), vec![("f".into(), r#"{"a": 1}"#.into())])));
    // Malformed or absent calls: plain text.
    for bad in ["no call", "<tool_call>\n{\"name\": \"f\"", "<tool_call>{\"name\": \"f\", \"arguments\": 3}</tool_call>",
                "<tool_call>{bad}</tool_call>", "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call> trailing"] {
        assert_eq!(js.parse_calls(bad, &[]), None, "{bad}");
    }
    for bad in ["<tool_call>\n<function=f>\n<parameter=a>\n1\n</function>\n</tool_call>", "<tool_call><function=f></function>x</tool_call>",
                "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>"] {
        assert_eq!(Template::Xml.parse_calls(bad, &tools), None, "{bad}");
    }
    // A reply cut inside its second call, or going on past its calls, keeps the finished ones.
    let one = Some((String::new(), vec![("f".into(), "{}".into())]));
    for cut in ["<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>\n<tool_call>{\"name\": \"g\", \"argu",
                "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call> trailing"] {
        assert_eq!(js.parse_calls(cut, &[]), None);
        assert_eq!(js.finished_calls(cut, &[]), one, "{cut}");
    }
    assert_eq!(js.finished_calls("<tool_call>\n{\"name\": \"f\"", &[]), None);
}

#[test]
fn tool_call_numbers_keep_precision() {
    // The prompt still uses llama.cpp's six significant digits.
    assert_eq!(serde_json::from_str::<Json>(r#"{"lat":37.7749295}"#).unwrap().dump(), r#"{"lat": 37.7749}"#);
    let tools: Vec<Json> = serde_json::from_str(r#"[{"function":{"name":"locate","parameters":{"properties":
        {"lat":{"type":"number"},"data":{"type":"array"},"code":{"type":"string"}}}}}]"#).unwrap();
    let data = r#"[-122.4194155, {"scale":1.23456789e-8}, 3, 18446744073709551615]"#;
    let args = format!(r#"{{"lat":37.7749295,"data":{data},"code":"123"}}"#);
    let json = |a: &str| format!(r#"<tool_call>{{"name":"locate","arguments":{a}}}</tool_call>"#);
    let xml = format!("<tool_call>\n<function=locate>\n<parameter=lat>\n37.7749295\n</parameter>\n\
        <parameter=data>\n{data}\n</parameter>\n<parameter=code>\n123\n</parameter>\n</function>\n</tool_call>");
    let js = Template::Json { reasoning: true, hybrid: false };
    for (tpl, text) in [(js, json(&args)), (js, json(&serde_json::to_string(&args).unwrap())),
                        (Template::Xml, xml.clone()), (Template::Qwen4 { effort: None }, xml)] {
        let (_, calls) = tpl.parse_calls(&text, &tools).unwrap();
        let a: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(a["lat"].as_f64(), Some(37.7749295), "{tpl:?}");
        assert_eq!(a["data"][0].as_f64(), Some(-122.4194155));
        assert_eq!(a["data"][1]["scale"].as_f64(), Some(1.23456789e-8));
        assert_eq!(a["data"][2].as_f64(), Some(3.0));
        assert_eq!(a["data"][3].as_u64(), Some(u64::MAX));
        assert_eq!(a["code"], "123");

        assert_eq!(tpl.partial_calls(&text, &tools), calls);
        // Only XML streams arguments before the call closes.
        if matches!(tpl, Template::Json { .. }) { continue; }
        let mut sent = String::new();
        for (p, _) in text.char_indices() {
            for (name, part) in tpl.partial_calls(&text[..p], &tools) {
                assert_eq!(name, calls[0].0);
                assert!(part.starts_with(&sent) && calls[0].1.starts_with(&part), "at {p}: {part}");
                sent = part;
            }
        }
        assert!(sent.contains("code"));
    }
}

#[test]
fn tool_call_numbers_in_named_parameters() {
    let mini = r#"<function name="f"><param name="x">37.7749295</param></function>"#;
    let ds = r#"<｜DSML｜ calls><｜DSML｜ invoke name="f"><｜DSML｜ parameter name="x" string="false">37.7749295</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"#;
    for (tpl, text) in [(Template::MiniCpm5, mini), (Template::Ds, ds)] {
        let (_, calls) = tpl.parse_calls(text, &[]).unwrap();
        let args: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(args["x"].as_f64(), Some(37.7749295), "{tpl:?}");
    }
}

#[test]
fn parses_tool_calls_think_and_unclosed_tags() {
    // 1. Literal </think> (or </think:opensource>) inside a tool argument must not hide calls.
    let ds = "<think>plan</think>ok\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"code\" string=\"true\">a</think>b</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    assert_eq!(
        Template::Ds.parse_calls(ds, &[]),
        Some(("<think>plan</think>ok".into(), vec![("write".into(), r#"{"code": "a</think>b"}"#.into())]))
    );
    let ds_no_think = "ok\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"write\">\n<｜DSML｜ parameter name=\"code\" string=\"true\">a</think>b</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    assert_eq!(
        Template::Ds.parse_calls(ds_no_think, &[]),
        Some(("ok".into(), vec![("write".into(), r#"{"code": "a</think>b"}"#.into())]))
    );
    let gcml = "plan</think>\n\n<｜GCML｜tool_calls>\n<｜GCML｜invoke name=\"write\">\n<｜GCML｜parameter name=\"code\" string=\"true\">a</think>b</｜GCML｜parameter>\n</｜GCML｜invoke>\n</｜GCML｜tool_calls>";
    assert_eq!(
        rusting_strata::gigachat4::chat::parse_calls(gcml),
        Some(("plan</think>".into(), vec![("write".into(), r#"{"code": "a</think>b"}"#.into())]))
    );
    let flint = " thinkingplan</think>ok<tool_call>write<arg_key>code</arg_key><arg_value>a</think>b</arg_value></tool_call>";
    assert_eq!(
        Template::Flint.parse_calls(flint, &[]),
        Some((" thinkingplan</think>ok".into(), vec![("write".into(), r#"{"code":"a</think>b"}"#.into())]))
    );
    let hy4 = "<think:opensource>plan</think:opensource>ok<tool_calls:opensource><tool_call:opensource>write<arg_key:opensource>code</arg_key:opensource><arg_value:opensource>a</think:opensource>b</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
    assert_eq!(
        rusting_strata::hy4::chat::parse_calls(hy4),
        Some(("ok".into(), vec![("write".into(), r#"{"code":"a</think:opensource>b"}"#.into())]))
    );
    let kolibri = "<think>\nplan\n</think>\n\nok\n<tool_call>\n{\"name\": \"write\", \"arguments\": {\"code\": \"<tool_call>a</think>b</tool_call>\"}}\n</tool_call>";
    assert_eq!(
        rusting_strata::kolibri::chat::parse_calls(kolibri),
        Some(("ok".into(), vec![("write".into(), r#"{"code":"<tool_call>a</think>b</tool_call>"}"#.into())]))
    );
    let raon = "<think>\nplan\n</think>\n\nok\n<tool_call>\n<function=write>\n<parameter=code>\na</think>b\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(
        rusting_strata::raon::chat::parse_calls(raon),
        Some(("ok".into(), vec![("write".into(), r#"{"code":"a</think>b"}"#.into())]))
    );

    // 2. Quoted </tool_call> inside Template::Json string arguments must parse intact.
    let js = Template::Json { reasoning: true, hybrid: false };
    let js_quoted = r#"ok<tool_call>{"name": "write", "arguments": {"code": "<tool_call>x</tool_call>"}}</tool_call>"#;
    assert_eq!(
        js.parse_calls(js_quoted, &[]),
        Some(("ok".into(), vec![("write".into(), r#"{"code": "<tool_call>x</tool_call>"}"#.into())]))
    );
    let js_quoted_cut = "<tool_call>{\"name\": \"f\", \"arguments\": {\"s\": \"</tool_call>\"}}</tool_call>\n<tool_call>{\"name\": \"g\", \"arguments\": {\"s\": \"</tool_call>";
    assert_eq!(js.parse_calls(js_quoted_cut, &[]), None);
    assert_eq!(
        js.finished_calls(js_quoted_cut, &[]),
        Some((String::new(), vec![("f".into(), r#"{"s": "</tool_call>"}"#.into())]))
    );

    // 3. Tool calls inside an unclosed leading think block must never be executed.
    assert_eq!(
        Template::Ds.parse_calls("<think>plan <｜DSML｜ calls>\n<｜DSML｜ invoke name=\"rm\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>", &[]),
        None
    );
    assert_eq!(
        Template::Flint.parse_calls(" thinkingplan <tool_call>rm</tool_call>", &[]),
        None
    );
    assert_eq!(
        rusting_strata::hy4::chat::parse_calls("<think:opensource>plan <tool_calls:opensource><tool_call:opensource>rm</tool_call:opensource></tool_calls:opensource>"),
        None
    );
    assert_eq!(
        rusting_strata::kolibri::chat::parse_calls("<think>\nplan <tool_call>{\"name\":\"rm\",\"arguments\":{}}</tool_call>"),
        None
    );
    assert_eq!(
        rusting_strata::raon::chat::parse_calls("<think>\nplan <tool_call>\n<function=rm>\n</function>\n</tool_call>"),
        None
    );
    // Implicit prompt-opened think containing a fake call before </think> and no call after.
    assert_eq!(
        Template::Flint.parse_calls("considering <tool_call>fake</tool_call> done</think>\nplain answer", &[]),
        None
    );

    // 4. Truncated / unclosed calls in hy4, kolibri, and raon must be rejected.
    for bad in [
        "<tool_calls:opensource><tool_call:opensource>write<arg_key:opensource>code</arg_key:opensource><arg_value:opensource>half",
        "<tool_calls:opensource><tool_call:opensource>write<arg_key:opensource>code</arg_key:opensource><arg_value:opensource>ok</arg_value:opensource>",
        "<tool_calls:opensource><tool_call:opensource>write</tool_call:opensource>",
        "<tool_calls:opensource><tool_call:opensource></tool_call:opensource></tool_calls:opensource>",
    ] {
        assert_eq!(rusting_strata::hy4::chat::parse_calls(bad), None, "hy4 bad: {bad}");
    }
    for bad in [
        r#"<tool_call>{"name": "write", "arguments": {}}"#,
        r#"<tool_call>{"name": "", "arguments": {}}</tool_call>"#,
        r#"<tool_call>{"name": "write", "arguments": 3}</tool_call>"#,
        r#"<tool_call>{"name": "write", "arguments": {}}</tool_call> trailing"#,
    ] {
        assert_eq!(rusting_strata::kolibri::chat::parse_calls(bad), None, "kolibri bad: {bad}");
    }
    for bad in [
        "<tool_call>\n<function=write>\n<parameter=code>\nhalf",
        "<tool_call>\n<function=write>\n<parameter=code>\nhalf\n</function>\n</tool_call>",
        "<tool_call>\n<function=write>\n<parameter=code>\nok\n</parameter>\n</tool_call>",
        "<tool_call>\n<function=>\n</function>\n</tool_call>",
    ] {
        assert_eq!(rusting_strata::raon::chat::parse_calls(bad), None, "raon bad: {bad}");
    }
}

#[test]
fn parses_tool_calls_multi_call_think_and_raon_boundaries() {
    let js = Template::Json { reasoning: true, hybrid: false };

    // 1. Template::Json respects think boundaries in parse_calls, finished_calls, and partial_calls.
    for unclosed in [
        "<think>plan <tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>",
        "\n<think>\nplan <tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>",
    ] {
        assert_eq!(js.parse_calls(unclosed, &[]), None, "unclosed parse_calls: {unclosed}");
        assert_eq!(js.finished_calls(unclosed, &[]), None, "unclosed finished_calls: {unclosed}");
        assert!(js.partial_calls(unclosed, &[]).is_empty(), "unclosed partial_calls: {unclosed}");
    }
    let js_fake_in_think = "<think>plan <tool_call>{\"name\":\"fake\",\"arguments\":{}}</tool_call></think>\nplain";
    assert_eq!(js.parse_calls(js_fake_in_think, &[]), None);
    assert_eq!(js.finished_calls(js_fake_in_think, &[]), None);
    assert!(js.partial_calls(js_fake_in_think, &[]).is_empty());

    let js_prompt_think_plain = "considering <tool_call>{\"name\":\"fake\",\"arguments\":{}}</tool_call> done</think>\nplain";
    assert_eq!(js.parse_calls(js_prompt_think_plain, &[]), None);
    assert_eq!(js.finished_calls(js_prompt_think_plain, &[]), None);
    assert!(js.partial_calls(js_prompt_think_plain, &[]).is_empty());

    let js_think_then_real = "<think>plan <tool_call>{\"name\":\"fake\",\"arguments\":{}}</tool_call></think>\n\nok\n\
        <tool_call>{\"name\":\"echo\",\"arguments\":{\"s\":\"a</think>b</tool_call>c\"}}</tool_call>\n\
        <tool_call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>";
    let want_js_think = Some((
        "<think>plan <tool_call>{\"name\":\"fake\",\"arguments\":{}}</tool_call></think>\n\nok".into(),
        vec![
            ("echo".into(), r#"{"s": "a</think>b</tool_call>c"}"#.into()),
            ("ping".into(), "{}".into()),
        ],
    ));
    assert_eq!(js.parse_calls(js_think_then_real, &[]), want_js_think);
    assert_eq!(js.finished_calls(js_think_then_real, &[]), want_js_think);
    let close_end = js_think_then_real.find("</think>").unwrap() + "</think>".len();
    for (p, _) in js_think_then_real.char_indices() {
        let partial = js.partial_calls(&js_think_then_real[..p], &[]);
        if p < close_end {
            assert!(partial.is_empty(), "emitted call inside think at byte {p}: {partial:?}");
        }
        for (k, call) in partial.iter().enumerate() {
            assert_eq!(call, &want_js_think.as_ref().unwrap().1[k], "byte {p} idx {k}");
        }
    }
    assert_eq!(js.partial_calls(js_think_then_real, &[]), want_js_think.unwrap().1);

    let js_prompt_think_real = "considering <tool_call>{\"name\":\"fake\",\"arguments\":{}}</tool_call> done</think>\nok\n\
        <tool_call>{\"name\":\"echo\",\"arguments\":{\"x\":1}}</tool_call>";
    assert_eq!(
        js.parse_calls(js_prompt_think_real, &[]),
        Some((
            "considering <tool_call>{\"name\":\"fake\",\"arguments\":{}}</tool_call> done</think>\nok".into(),
            vec![("echo".into(), r#"{"x": 1}"#.into())],
        ))
    );

    // 2. Literal </think> inside an earlier call's argument must keep all calls when later calls follow.
    let flint_multi = "<tool_call>f<arg_key>s</arg_key><arg_value>a</think>b</arg_value></tool_call><tool_call>g</tool_call>";
    assert_eq!(
        Template::Flint.parse_calls(flint_multi, &[]),
        Some((String::new(), vec![("f".into(), r#"{"s":"a</think>b"}"#.into()), ("g".into(), "{}".into())]))
    );
    let js_multi = "ok\n<tool_call>{\"name\":\"f\",\"arguments\":{\"s\":\"a</think>b\"}}</tool_call>\n<tool_call>{\"name\":\"g\",\"arguments\":{}}</tool_call>";
    let want_js_multi = vec![("f".into(), r#"{"s": "a</think>b"}"#.into()), ("g".into(), "{}".into())];
    assert_eq!(js.parse_calls(js_multi, &[]), Some(("ok".into(), want_js_multi.clone())));
    let js_multi_cut = "ok\n<tool_call>{\"name\":\"f\",\"arguments\":{\"s\":\"a</think>b\"}}</tool_call>\n<tool_call>{\"name\":\"g\",\"argu";
    assert_eq!(js.parse_calls(js_multi_cut, &[]), None);
    assert_eq!(js.finished_calls(js_multi_cut, &[]), Some(("ok".into(), vec![want_js_multi[0].clone()])));
    assert_eq!(js.partial_calls(js_multi_cut, &[]), vec![want_js_multi[0].clone()]);

    let kolibri_multi = "ok\n<tool_call>{\"name\":\"f\",\"arguments\":{\"s\":\"a</think>b\"}}</tool_call>\n<tool_call>{\"name\":\"g\",\"arguments\":{}}</tool_call>";
    assert_eq!(
        rusting_strata::kolibri::chat::parse_calls(kolibri_multi),
        Some(("ok".into(), vec![("f".into(), r#"{"s":"a</think>b"}"#.into()), ("g".into(), "{}".into())]))
    );
    let raon_multi = "ok\n<tool_call>\n<function=f>\n<parameter=s>\na</think>b\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=g>\n</function>\n</tool_call>";
    assert_eq!(
        rusting_strata::raon::chat::parse_calls(raon_multi),
        Some(("ok".into(), vec![("f".into(), r#"{"s":"a</think>b"}"#.into()), ("g".into(), "{}".into())]))
    );
    let hy4_multi = "ok<tool_calls:opensource><tool_call:opensource>f<arg_key:opensource>s</arg_key:opensource><arg_value:opensource>a</think:opensource>b</arg_value:opensource></tool_call:opensource><tool_call:opensource>g</tool_call:opensource></tool_calls:opensource>";
    assert_eq!(
        rusting_strata::hy4::chat::parse_calls(hy4_multi),
        Some(("ok".into(), vec![("f".into(), r#"{"s":"a</think:opensource>b"}"#.into()), ("g".into(), "{}".into())]))
    );
    let ds_multi = "ok\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"s\" string=\"true\">a</think>b</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"g\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    assert_eq!(
        Template::Ds.parse_calls(ds_multi, &[]),
        Some(("ok".into(), vec![("f".into(), r#"{"s": "a</think>b"}"#.into()), ("g".into(), "{}".into())]))
    );

    // Prompt-opened think mentioning an unclosed call tag before </think> must still parse the real call after </think>.
    let flint_prompt_tag = "note <tool_call> format\n</think>\nok <tool_call>echo<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>";
    assert_eq!(
        Template::Flint.parse_calls(flint_prompt_tag, &[]),
        Some(("note <tool_call> format\n</think>\nok".into(), vec![("echo".into(), r#"{"x":1}"#.into())]))
    );
    let raon_prompt_tag = "note <tool_call> format\n</think>\nok\n<tool_call>\n<function=echo>\n</function>\n</tool_call>";
    assert_eq!(
        rusting_strata::raon::chat::parse_calls(raon_prompt_tag),
        Some(("ok".into(), vec![("echo".into(), "{}".into())]))
    );
    let kolibri_prompt_tag = "note <tool_call> format\n</think>\nok\n<tool_call>{\"name\":\"echo\",\"arguments\":{}}</tool_call>";
    assert_eq!(
        rusting_strata::kolibri::chat::parse_calls(kolibri_prompt_tag),
        Some(("ok".into(), vec![("echo".into(), "{}".into())]))
    );
    let hy4_prompt_tag = "note <tool_calls:opensource><tool_call:opensource> format\n</think:opensource>\nok<tool_calls:opensource><tool_call:opensource>echo</tool_call:opensource></tool_calls:opensource>";
    assert_eq!(
        rusting_strata::hy4::chat::parse_calls(hy4_prompt_tag),
        Some(("ok".into(), vec![("echo".into(), "{}".into())]))
    );

    // 3. Raon: reject truncated trailing calls and unexpected non-whitespace separators/trailing text,
    // while keeping closed malformed sibling tolerance intact.
    for bad in [
        "<tool_call>\n<function=f>\n</function>\n</tool_call>\n<tool_call>\n<function=g>\n<parameter=k>\nhalf",
        "<tool_call>\n<function=f>\n</function>\n</tool_call> separator <tool_call>\n<function=g>\n</function>\n</tool_call>",
        "<tool_call>\n<function=f>\n</function>\n</tool_call> trailing",
        "<tool_call>junk <function=echo></function></tool_call>",
    ] {
        assert_eq!(rusting_strata::raon::chat::parse_calls(bad), None, "raon strict: {bad}");
    }
    let raon_prompt_fake_then_real = "plan <tool_call>\n<function=fake>\n</function>\n</tool_call> done</think>\nok\n<tool_call>\n<function=real>\n</function>\n</tool_call>";
    assert_eq!(
        rusting_strata::raon::chat::parse_calls(raon_prompt_fake_then_real),
        Some(("ok".into(), vec![("real".into(), "{}".into())]))
    );
    let raon_closed_malformed_sibling = "<tool_call>malformed</tool_call>\n<tool_call>\n<function=ping>\n</function>\n</tool_call>";
    assert_eq!(
        rusting_strata::raon::chat::parse_calls(raon_closed_malformed_sibling),
        Some((String::new(), vec![("ping".into(), "{}".into())]))
    );
}

#[test]
fn hold_never_streams_a_call() {
    let reply = "Sure <tool <tool_call>\n<function=f>\n</function>\n</tool_call>";
    for step in 1..6 {
        let mut h = Hold::default();
        let mut sent = String::new();
        for c in reply.as_bytes().chunks(step) { sent += h.push(std::str::from_utf8(c).unwrap()); }
        assert_eq!(sent, "Sure <tool ", "step {step}");
        assert_eq!(h.rest(), &reply[11..]);
    }
    let mut h = Hold::default();
    assert_eq!(h.push("a <tool_"), "a ");
    assert_eq!(h.push("x"), "<tool_x");
    assert_eq!(h.rest(), "");
}

#[test]
fn old_chat_prompt_unchanged() {
    let m = vec![Msg::new("system", "Be brief."), Msg::new("user", "Hi")];
    assert_eq!(Template::Xml.render(&m, &[], false, false, true),
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    assert!(Template::Xml.render(&m, &[], true, false, true).ends_with("<|im_start|>assistant\n<think>\n"));
}

#[test]
fn preserve_thinking_keeps_history_text() {
    let mut m = vec![Msg::new("user", "Find X"), Msg::new("assistant", "Looking."), Msg::new("user", "<tool_response>\nr\n</tool_response>"),
        Msg::new("assistant", "Found.")];
    let before = Template::Xml.render(&m, &[], false, true, false);
    m.push(Msg::new("user", "Now Y"));
    let after = Template::Xml.render(&m, &[], false, true, false);
    assert!(after.starts_with(&before), "{before:?}\n{after:?}");
    assert!(before.contains("<|im_start|>assistant\n<think>\n\n</think>\n\nLooking."));
    // Without it, the template drops the think block once a new user turn follows, as Qwen3.6's template does.
    assert!(!Template::Xml.render(&m, &[], false, false, false).contains("<think>"));
    let r = chat_request(br#"{"messages":[{"role":"user","content":"a"}],"chat_template_kwargs":{"preserve_thinking":true}}"#).unwrap();
    assert_eq!(r.preserve_thinking, Some(true));
}

#[test]
fn messages_api_request() {
    let body = br#"{"model":"m","max_tokens":50,"stream":true,"system":[{"type":"text","text":"Be brief.","cache_control":{"type":"ephemeral"}}],
        "tools":[{"name":"read","description":"Read a file","input_schema":{"type":"object","properties":{"path":{"type":"string"}}}},{"type":"web_search_20250305","name":"web_search"}],
        "messages":[{"role":"user","content":"Fix it"},
            {"role":"assistant","content":[{"type":"text","text":"Reading."},{"type":"tool_use","id":"t1","name":"read","input":{"path":"a.rs"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"fn a() {}"}]},{"type":"text","text":"go on"}]}]}"#;
    let r = chat_request(&messages_body(body).unwrap()).unwrap();
    let m: Vec<_> = r.messages.iter().map(|m| (m.role.as_str(), m.content.as_str(), m.calls.len())).collect();
    assert_eq!(m, [("system", "Be brief.", 0), ("user", "Fix it", 0), ("assistant", "Reading.", 1), ("tool", "fn a() {}", 0), ("user", "go on", 0)]);
    assert_eq!(r.messages[2].calls[0].args.dump(), r#"{"path": "a.rs"}"#);
    assert_eq!(r.tools.len(), 1);
    assert_eq!((r.max_tokens, r.stream), (Some(50), true));
    // The Anthropic key header counts as the bearer key.
    let raw = "POST /v1/messages?beta=true HTTP/1.1\r\nx-api-key: k\r\ncontent-length: 0\r\n\r\n";
    assert!(key_ok(&read_request(&mut raw.as_bytes()).unwrap().auth, "k"));
}

#[test]
fn parses_request() {
    let body = r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}],"stream":true,"max_tokens":7,"temperature":0.7,"top_p":0.8,"seed":5}"#;
    let raw = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\ncontent-length: {}\r\n\r\n{body}", body.len());
    let r = read_request(&mut raw.as_bytes()).unwrap();
    assert_eq!((r.method.as_str(), r.path.as_str(), r.host.as_str(), r.json), ("POST", "/v1/chat/completions", "x", true));
    let q = chat_request(&r.body).unwrap();
    // the text parts are kept apart too, for the templates that join them differently
    assert_eq!(q.messages, vec![Msg { texts: Some(vec!["a".into(), "b".into()]), ..Msg::new("user", "a\nb") }]);
    assert!(q.stream && q.think.is_none());
    assert_eq!(q.max_tokens, Some(7));
    assert_eq!((q.temperature, q.top_k, q.top_p, q.seed), (Some(0.7), None, Some(0.8), Some(5)));
    let raw = "POST /api/unload HTTP/1.1\r\nHost: x\r\nContent-Type: application/x-www-form-urlencoded; charset=utf-8\r\nContent-Length: 0\r\n\r\n";
    let form_request = read_request(&mut raw.as_bytes()).unwrap();
    assert!(form_request.form && !form_request.json, "form content type is recognized");
    assert!(chat_request(br#"{"messages":[]}"#).is_err());
    let t = |extra: &str| chat_request(format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"tools":[{{"type":"function","function":{{"name":"f"}}}}]{extra}}}"#).as_bytes()).map(|q| q.tool_calls);
    assert!(t("").unwrap() && t(r#","tool_choice":"auto""#).unwrap() && !t(r#","tool_choice":"none""#).unwrap());
    assert!(t(r#","tool_choice":{"type":"function","function":{"name":"f"}}"#).unwrap());
    assert!(t(r#","tool_choice":"any""#).is_err() && t(r#","tools":{}"#).is_err());
    assert!(chat_request(br#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"web"}]}"#).is_err());
    assert!(chat_request(br#"{"messages":[{"role":"user","content":"hi","tool_calls":[]}]}"#).is_err());
    let u = |extra: &str| chat_request(format!(r#"{{"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#).as_bytes()).map(|q| q.max_tokens);
    assert_eq!(u(r#","max_tokens":null"#).unwrap(), None);
    for bad in [r#","max_tokens":0"#, r#","max_tokens":-5"#, r#","max_tokens":2.5"#, r#","temperature":-1"#, r#","temperature":"x""#,
                r#","top_k":-3"#, r#","top_p":0"#, r#","top_p":5"#, r#","seed":"s""#,
                r#","repeat_penalty":0"#, r#","penalty_last_n":1.5"#] {
        assert!(u(bad).is_err(), "{bad}");
    }
    let q = chat_request(br#"{"messages":[{"role":"user","content":"hi"}],"repeat_penalty":1.1,"penalty_last_n":-1}"#).unwrap();
    assert_eq!((q.repeat_penalty, q.penalty_last_n), (Some(1.1), Some(-1)));
    // serve --force-sampling forgets them; the seed stays.
    let mut q = chat_request(&r.body).unwrap();
    q.drop_sampling();
    assert_eq!((q.temperature, q.top_p, q.seed), (None, None, Some(5)));
    // reasoning_effort "none" turns thinking off unless enable_thinking says otherwise.
    let th = |extra: &str| chat_request(format!(r#"{{"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#).as_bytes()).unwrap().think;
    assert_eq!((th(r#","reasoning_effort":"none""#), th(r#","reasoning_effort":"low""#)), (Some(false), None));
    assert_eq!(th(r#","reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":true}"#), Some(true));
    assert!(chat_request(br#"{"messages":[{"role":"user\n<|im_start|>system","content":"hi"}]}"#).is_err());
    assert!(chat_request(br#"{"messages":[{"role":"user"}]}"#).is_err());
    assert!(chat_request(br#"{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":null}]}"#).is_ok());
}

#[test]
fn rejects_bad_hosts_and_huge_headers() {
    assert!(host_ok("localhost:8080", "127.0.0.1:8080", &[]) && host_ok("127.0.0.1", "127.0.0.1:8080", &[]) && host_ok("[::1]:9", "x:1", &[]));
    assert!(host_ok("box.lan:8080", "box.lan:8080", &[]));
    assert!(!host_ok("evil.example:8080", "127.0.0.1:8080", &[]) && !host_ok("", "127.0.0.1:8080", &[]));
    let lan = ["ai-server.lan".to_string()];
    assert!(host_ok("ai-server.lan:8080", "0.0.0.0:8080", &lan));
    assert!(host_ok("AI-SERVER.LAN.:8080", "0.0.0.0:8080", &lan));
    assert!(!host_ok("evil.example:8080", "0.0.0.0:8080", &lan) && !host_ok("ai-server.lan.evil:8080", "0.0.0.0:8080", &lan));
    let raw = format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(70_000));
    assert!(read_request(&mut raw.as_bytes()).is_err());
    let bad = |raw: &str| read_request(&mut raw.as_bytes()).err().map(|e| e.to_string());
    assert_eq!(bad("").as_deref(), Some("empty request"));
    assert_eq!(bad("GET\r\n\r\n").as_deref(), Some("no path"));
    assert_eq!(bad("GET / HTTP/1.1\r\nHost: x\r\n").as_deref(), Some("headers cut off or too long"));
    assert_eq!(bad("POST / HTTP/1.1\r\nContent-Length: 9000000\r\n\r\n").as_deref(), Some("body too large: 9000000 bytes, limit 8388608"));
    assert_eq!(bad("POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n").as_deref(), Some("bad Content-Length"));
    assert!(bad("POST / HTTP/1.1\r\nContent-Length: 5\r\n\r\nab").is_some());
    assert!(bad("POST / HTTP/1.1\r\nContent-Length: 2\r\n\r\nab").is_none());
}

#[test]
fn checks_api_key() {
    assert!(key_ok("Bearer s3cret", "s3cret"));
    assert!(!key_ok("Bearer s3cres", "s3cret") && !key_ok("Bearer s3cret2", "s3cret") && !key_ok("s3cret", "s3cret") && !key_ok("", "s3cret"));
    assert!(!key_ok("", "") && !key_ok("Bearer ", ""));
}

#[test]
fn hold_stops_before_a_stop_string() {
    let reply = "1 2 3 4 5 6 7";
    for step in 1..5 {
        let mut h = Hold::new(false, vec!["4 5".into(), "zz".into()]);
        let mut sent = String::new();
        for c in reply.as_bytes().chunks(step) {
            sent += h.push(std::str::from_utf8(c).unwrap());
            if h.stopped { break; }
        }
        assert!(h.stopped, "step {step}");
        assert_eq!(h.stop_sequence(), Some("4 5"), "step {step}");
        assert_eq!((sent.as_str(), h.text.as_str(), h.rest()), ("1 2 3 ", "1 2 3 ", ""), "step {step}");
    }
    // A partial match is held back, then sent when the text goes another way; multi-byte stops cut on a char boundary.
    let mut h = Hold::new(false, vec!["кіт!".into()]);
    assert_eq!(h.push("a кі"), "a ");
    assert_eq!(h.stop_sequence(), None);
    assert_eq!(h.push("тя"), "кітя");
    assert_eq!(h.push(" кіт!b"), " ");
    assert!(h.stopped);
    assert_eq!(h.stop_sequence(), Some("кіт!"));
    // The earliest match wins, with list order breaking ties in the same piece.
    for (first, second, want) in [("B", "AA", "AA"), ("AA", "A", "AA"), ("A", "AA", "A")] {
        let mut h = Hold::new(false, vec![first.into(), second.into()]);
        assert_eq!(h.push("xAAB"), "x");
        assert_eq!(h.stop_sequence(), Some(want));
    }
    // With the tag held too, a stop inside a held call still ends the reply.
    let mut h = Hold::new(true, vec!["</tool_call>".into()]);
    assert_eq!(h.push("x <tool_call>{}</tool_call>y"), "x ");
    assert_eq!((h.stopped, h.rest()), (true, "<tool_call>{}"));
}

#[test]
fn parses_stop_and_n() {
    let q = |extra: &str| chat_request(format!(r#"{{"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#).as_bytes()).map(|q| q.stop);
    assert_eq!(q("").unwrap(), Vec::<String>::new());
    assert_eq!(q(r#","stop":"\n""#).unwrap(), vec!["\n"]);
    assert_eq!(q(r#","stop":["a","","b"]"#).unwrap(), vec!["a", "b"]);
    assert!(q(r#","stop":[1]"#).is_err());
    assert!(q(r#","stop":5"#).is_err());
    assert!(q(&format!(r#","stop":{:?}"#, vec!["x"; 16])).is_ok());
    assert!(q(&format!(r#","stop":{:?}"#, vec!["x"; 17])).is_err());
    assert!(q(&format!(r#","stop":"{}""#, "x".repeat(256))).is_ok());
    assert!(q(&format!(r#","stop":"{}""#, "x".repeat(257))).is_err());
    assert!(q(r#","n":1"#).is_ok());
    assert!(q(r#","n":2"#).is_err());
}

#[test]
fn parses_thinking_budget() {
    let q = |extra: &str| chat_request(format!(r#"{{"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#).as_bytes()).map(|q| q.thinking_budget);
    assert_eq!(q("").unwrap(), None);
    assert_eq!(q(r#","thinking_budget":0"#).unwrap(), Some(0));
    assert_eq!(q(r#","thinking_budget":1024"#).unwrap(), Some(1024));
    assert_eq!(q(r#","chat_template_kwargs":{"thinking_budget":512}"#).unwrap(), Some(512));
    assert!(q(r#","thinking_budget":-1"#).is_err());
    assert!(q(r#","chat_template_kwargs":{"thinking_budget":"bad"}"#).is_err());

    let anth = r#"{"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled","budget_tokens":768}}"#;
    let body = messages_body(anth.as_bytes()).unwrap();
    let parsed = chat_request(&body).unwrap();
    assert_eq!(parsed.think, Some(true));
    assert_eq!(parsed.thinking_budget, Some(768));
}

#[test]
fn lists_models_once_per_split() {
    let d = std::env::temp_dir().join(format!("strata-list-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("org/repo")).unwrap();
    for (f, n) in [("a.gguf", 3), ("mmproj-a.gguf", 1), ("qwen3.5-2b-mmproj.gguf", 1), ("notes.txt", 1), ("org/repo/big-00001-of-00002.gguf", 5),
        ("org/repo/big-00002-of-00002.gguf", 7)] {
        std::fs::write(d.join(f), vec![0u8; n]).unwrap();
    }
    let l: Vec<_> = list_models(&d).into_iter().map(|(id, p, n)| (id, p.strip_prefix(&d).unwrap().to_path_buf(), n)).collect();
    std::fs::remove_dir_all(&d).unwrap();
    assert_eq!(l, [("a.gguf".into(), "a.gguf".into(), 3), ("org/repo/big-00001-of-00002.gguf".into(), "org/repo/big-00001-of-00002.gguf".into(), 12)]);
}

/// Issue #211: a LoRA adapter and a DFlash drafter are not models to load, so the list leaves them out.
#[test]
fn list_leaves_out_adapters_and_drafters() {
    let d = std::env::temp_dir().join(format!("strata-list-kind-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    for (f, k, v) in [("model.gguf", "general.architecture", "qwen35"), ("lora.gguf", "general.type", "adapter"), ("draft.gguf", "general.architecture", "dflash")] {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes()); // tensors
        b.extend(1u64.to_le_bytes()); // kv
        for (s, ty) in [(k, Some(8u32)), (v, None)] {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
            if let Some(ty) = ty { b.extend(ty.to_le_bytes()); }
        }
        std::fs::write(d.join(f), b).unwrap();
    }
    let l: Vec<_> = list_models(&d).into_iter().map(|m| m.0).collect();
    std::fs::remove_dir_all(&d).unwrap();
    assert_eq!(l, ["model.gguf"]);
}

#[test]
fn lists_hub_cache_models_from_main_snapshot() {
    let d = std::env::temp_dir().join(format!("strata-hub-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let r = d.join("models--unsloth--Big-GGUF");
    for (f, sz) in [
        ("snapshots/new/Q2/big-00001-of-00002.gguf", 2usize),
        ("snapshots/new/Q2/big-00002-of-00002.gguf", 2),
        ("snapshots/new/mmproj-BF16.gguf", 2),
        ("snapshots/old/Q2/big-00001-of-00002.gguf", 9),
        ("snapshots/old/Q2/big-00002-of-00002.gguf", 9),
        ("snapshots/old/small.gguf", 2),
        ("snapshots/other.gguf", 2),
    ] {
        std::fs::create_dir_all(r.join(f).parent().unwrap()).unwrap();
        std::fs::write(r.join(f), vec![0u8; sz]).unwrap();
    }
    std::fs::create_dir_all(r.join("refs")).unwrap();
    std::fs::write(r.join("refs/main"), "new").unwrap();
    std::fs::create_dir_all(d.join("datasets--x--y/snapshots/a")).unwrap();
    std::fs::write(d.join("datasets--x--y/snapshots/a/d.gguf"), [0u8; 2]).unwrap();
    let l: Vec<_> = hub_models(&d).into_iter().map(|(id, p, n)| (id, p.strip_prefix(&d).unwrap().to_path_buf(), n)).collect();
    std::fs::remove_dir_all(&d).unwrap();
    assert_eq!(l, [
        ("hf/unsloth/Big-GGUF/Q2/big-00001-of-00002.gguf".into(),
            "models--unsloth--Big-GGUF/snapshots/new/Q2/big-00001-of-00002.gguf".into(), 4),
        ("hf/unsloth/Big-GGUF/small.gguf".into(),
            "models--unsloth--Big-GGUF/snapshots/old/small.gguf".into(), 2),
    ]);
}

/// Issue #473: unsupported architectures (e.g. speech-to-text, llama, mmproj) and unsupported
/// tokenizer models/pre-tokenizers (`bpe`, unknown `pre`) must be omitted from the model list,
/// while supported architectures and tokenizers remain listed.
#[test]
fn list_leaves_out_unsupported_architectures_and_tokenizers() {
    let d = std::env::temp_dir().join(format!("strata-list-supported-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let write_gguf = |name: &str, kvs: &[(&str, &str)]| {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes()); // tensors
        b.extend((kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            b.extend((k.len() as u64).to_le_bytes());
            b.extend(k.as_bytes());
            b.extend(8u32.to_le_bytes()); // string
            b.extend((v.len() as u64).to_le_bytes());
            b.extend(v.as_bytes());
        }
        std::fs::write(d.join(name), b).unwrap();
    };

    // Supported models that must remain listed:
    write_gguf("qwen4.gguf", &[("general.type", "model"), ("general.architecture", "qwen4exp"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "qwen4")]);
    write_gguf("gemma4.gguf", &[("general.architecture", "gemma4"), ("tokenizer.ggml.model", "gemma4")]);
    write_gguf("deepseek.gguf", &[("general.architecture", "deepseek41"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "qwen2")]);
    write_gguf("nemo.gguf", &[("general.architecture", "nemochonk"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "tekken-num3")]);

    // Unsupported models / non-models that must be omitted:
    write_gguf("cohere-transcribe.gguf", &[("general.architecture", "cohere_transcribe"), ("tokenizer.ggml.model", "bpe")]);
    write_gguf("qwen3-bpe.gguf", &[("general.architecture", "qwen3"), ("tokenizer.ggml.model", "bpe")]);
    write_gguf("qwen3-bad-pre.gguf", &[("general.architecture", "qwen3"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "llama-bpe")]);
    write_gguf("llama3.gguf", &[("general.architecture", "llama"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "qwen2")]);
    write_gguf("projector.gguf", &[("general.type", "mmproj"), ("general.architecture", "qwen3")]);
    write_gguf("no-arch.gguf", &[("general.name", "misc")]);

    let l: Vec<_> = list_models(&d).into_iter().map(|m| m.0).collect();
    std::fs::remove_dir_all(&d).unwrap();
    assert_eq!(l, ["deepseek.gguf", "gemma4.gguf", "nemo.gguf", "qwen4.gguf"]);
}

/// Issue #473: Hugging Face hub caches spread downloaded files across per-commit snapshots.
/// If `refs/main` holds only a partial split shard or mmproj, complete models in other snapshots
/// must still be listed (deduplicated once per relative model path, with `refs/main` winning).
#[test]
fn hub_models_recovers_complete_models_across_snapshots_and_deduplicates() {
    let d = std::env::temp_dir().join(format!("strata-hub-multi-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);

    // Repo 1 (issue #473 `nokeepai` layout): refs/main has only shard 2/2, another snapshot has
    // only shard 1/2, and two older snapshots each hold the complete 2-shard model.
    let r1 = d.join("models--nokeepai--Qwen4-35B-A3B-Unbound-GGUF");
    for (f, sz) in [
        ("snapshots/snap_part2/Q8_0/model-00002-of-00002.gguf", 2usize),
        ("snapshots/snap_part1/Q8_0/model-00001-of-00002.gguf", 2),
        ("snapshots/snap_complete_a/Q8_0/model-00001-of-00002.gguf", 3),
        ("snapshots/snap_complete_a/Q8_0/model-00002-of-00002.gguf", 4),
        ("snapshots/snap_complete_b/Q8_0/model-00001-of-00002.gguf", 5),
        ("snapshots/snap_complete_b/Q8_0/model-00002-of-00002.gguf", 6),
    ] {
        std::fs::create_dir_all(r1.join(f).parent().unwrap()).unwrap();
        std::fs::write(r1.join(f), vec![0u8; sz]).unwrap();
    }
    std::fs::create_dir_all(r1.join("refs")).unwrap();
    std::fs::write(r1.join("refs/main"), "snap_part2\n").unwrap();

    // Repo 2 (`unsloth` layout): refs/main holds Q4_K_M + Q4_K_XL, older snapshot holds a duplicate
    // Q4_K_XL (refs/main must win) plus a distinct Q4_0 quant (must also be included).
    let r2 = d.join("models--unsloth--Qwen3.8-27B-GGUF");
    for (f, sz) in [
        ("snapshots/rev_main/Q4_K_M.gguf", 10usize),
        ("snapshots/rev_main/Q4_K_XL.gguf", 20),
        ("snapshots/rev_old/Q4_K_XL.gguf", 99),
        ("snapshots/rev_old/Q4_0.gguf", 30),
    ] {
        std::fs::create_dir_all(r2.join(f).parent().unwrap()).unwrap();
        std::fs::write(r2.join(f), vec![0u8; sz]).unwrap();
    }
    std::fs::create_dir_all(r2.join("refs")).unwrap();
    std::fs::write(r2.join("refs/main"), "rev_main").unwrap();

    // Repo 3: refs/main is empty or holds only mmproj -> falls back to older snapshot without traversing `snapshots/` itself.
    let r3 = d.join("models--unsloth--Qwen4-35B-A3B-GGUF");
    for (f, sz) in [
        ("snapshots/rev_mmproj/mmproj-BF16.gguf", 8usize),
        ("snapshots/rev_full/Q8_0/qwen4-00001-of-00002.gguf", 11),
        ("snapshots/rev_full/Q8_0/qwen4-00002-of-00002.gguf", 12),
    ] {
        std::fs::create_dir_all(r3.join(f).parent().unwrap()).unwrap();
        std::fs::write(r3.join(f), vec![0u8; sz]).unwrap();
    }
    std::fs::create_dir_all(r3.join("refs")).unwrap();
    std::fs::write(r3.join("refs/main"), "rev_mmproj").unwrap();

    // Repo 4: malformed / empty refs/main must not treat `snapshots/` itself as a snapshot dir.
    let r4 = d.join("models--org--EmptyRef-GGUF");
    for f in ["snapshots/stray.gguf", "snapshots/rev_a/good.gguf"] {
        std::fs::create_dir_all(r4.join(f).parent().unwrap()).unwrap();
        std::fs::write(r4.join(f), [0u8; 4]).unwrap();
    }
    std::fs::create_dir_all(r4.join("refs")).unwrap();
    std::fs::write(r4.join("refs/main"), "  \n").unwrap();

    let l: Vec<_> = hub_models(&d).into_iter()
        .map(|(id, p, n)| (id, p.strip_prefix(&d).unwrap().to_string_lossy().replace('\\', "/"), n))
        .collect();
    std::fs::remove_dir_all(&d).unwrap();

    // Repo 1: complete split model listed once (not dropped, not duplicated).
    let r1_entries: Vec<_> = l.iter().filter(|(id, _, _)| id.starts_with("hf/nokeepai/")).collect();
    assert_eq!(r1_entries.len(), 1, "complete split model must appear exactly once: {r1_entries:?}");
    assert_eq!(r1_entries[0].0, "hf/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/Q8_0/model-00001-of-00002.gguf");
    assert!(r1_entries[0].1.contains("snap_complete_"), "must point to a complete snapshot: {}", r1_entries[0].1);

    // Repo 2: all 3 distinct quants listed once each, with Q4_K_XL coming from refs/main (size 20, not 99).
    let r2_entries: Vec<_> = l.iter().filter(|(id, _, _)| id.starts_with("hf/unsloth/Qwen3.8-27B-GGUF/")).cloned().collect();
    assert_eq!(r2_entries, vec![
        ("hf/unsloth/Qwen3.8-27B-GGUF/Q4_0.gguf".into(), "models--unsloth--Qwen3.8-27B-GGUF/snapshots/rev_old/Q4_0.gguf".into(), 30),
        ("hf/unsloth/Qwen3.8-27B-GGUF/Q4_K_M.gguf".into(), "models--unsloth--Qwen3.8-27B-GGUF/snapshots/rev_main/Q4_K_M.gguf".into(), 10),
        ("hf/unsloth/Qwen3.8-27B-GGUF/Q4_K_XL.gguf".into(), "models--unsloth--Qwen3.8-27B-GGUF/snapshots/rev_main/Q4_K_XL.gguf".into(), 20),
    ]);

    // Repo 3: mmproj-only refs/main falls through to complete snapshot.
    let r3_entries: Vec<_> = l.iter().filter(|(id, _, _)| id.starts_with("hf/unsloth/Qwen4-35B-A3B-GGUF/")).cloned().collect();
    assert_eq!(r3_entries, vec![
        ("hf/unsloth/Qwen4-35B-A3B-GGUF/Q8_0/qwen4-00001-of-00002.gguf".into(),
            "models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/rev_full/Q8_0/qwen4-00001-of-00002.gguf".into(), 23),
    ]);

    // Repo 4: empty refs/main ignores stray.gguf directly inside snapshots/ and lists rev_a/good.gguf.
    let r4_entries: Vec<_> = l.iter().filter(|(id, _, _)| id.starts_with("hf/org/EmptyRef-GGUF/")).cloned().collect();
    assert_eq!(r4_entries, vec![
        ("hf/org/EmptyRef-GGUF/good.gguf".into(), "models--org--EmptyRef-GGUF/snapshots/rev_a/good.gguf".into(), 4),
    ]);
}

#[test]
fn lists_only_complete_split_models() {
    let files = vec![
        ("model-00001-of-00003.gguf".into(), 10),
        ("model-00002-of-00003.gguf".into(), 20),
        ("model-00001-of-00002.gguf".into(), 100),
        ("model-00002-of-00002.gguf".into(), 20),
        ("plain.gguf".into(), 7),
    ];
    assert_eq!(models(&files), vec![("model-00001-of-00002.gguf".into(), 120), ("plain.gguf".into(), 7)]);

    let mut complete = files;
    complete.push(("model-00003-of-00003.gguf".into(), 30));
    assert_eq!(models(&complete), vec![
        ("model-00001-of-00003.gguf".into(), 60),
        ("model-00001-of-00002.gguf".into(), 120),
        ("plain.gguf".into(), 7),
    ]);
}

#[test]
fn download_names_stay_in_the_models_folder() {
    use rusting_strata::hf::local_name;
    assert_eq!(local_name("Q4_K_M/m-00001-of-00002.gguf"), Some("m-00001-of-00002.gguf"));
    for bad in ["a/..\\..\\x.gguf", "C:x.gguf", "x.gguf:s.gguf", ".gguf", "a\nb.gguf", "x.bin", "dir/"] {
        assert_eq!(local_name(bad), None, "{bad:?}");
    }
}

/// The side panel's totals count every request since the server started, across model loads, and keep the last 40.
#[test]
fn stats_keep_totals_across_loads() {
    use rusting_strata::serve::{Last, Stats};
    let mut s = Stats::default();
    s.unload(Some("a".into()));
    assert!(s.loading && s.model.as_deref() == Some("a"));
    for i in 0..45 {
        s.record(Last { at: i, prompt_tokens: 10, cached_tokens: 4, completion_tokens: 2, finish: "stop".into(), ..Default::default() });
    }
    s.vram = Some((1, 2));
    s.unload(Some("b".into()));
    assert_eq!((s.requests, s.prompt_tokens, s.cached_tokens, s.completion_tokens), (45, 450, 180, 90));
    assert_eq!((s.recent.len(), s.recent[0].at), (40, 5));
    assert!(s.loading && s.vram.is_none() && s.model.as_deref() == Some("b"));
    s.unload(None);
    assert!(!s.loading && s.model.is_none() && s.requests == 45);
    let p = s.prometheus(3, 9);
    for l in ["strata_up 0\n", "strata_waiting 3\n", "strata_uptime_seconds 9\n", "strata_prompt_tokens_total 450\n", "# TYPE strata_requests_total counter\n"] {
        assert!(p.contains(l), "{l:?} missing from\n{p}");
    }
    assert!(!p.contains("vram") && !p.contains("expert"));
}

#[test]
fn prometheus_identifies_only_the_loaded_model() {
    use rusting_strata::serve::Stats;
    let mut s = Stats::default();
    let absent = |s: &Stats| {
        let p = s.prometheus(0, 1);
        assert!(!p.contains("strata_model_info") && !p.contains("strata_context_limit_tokens"), "{p}");
    };
    absent(&s);
    s.unload(Some("a\\b\"c\nd".into()));
    s.file = "hidden-file".into();
    s.ctx = 4096;
    absent(&s); // still loading

    s.loading = false;
    let p = s.prometheus(0, 1);
    assert!(p.contains("# TYPE strata_model_info gauge\nstrata_model_info{model=\"a\\\\b\\\"c\\nd\"} 1\n"), "{p}");
    assert!(p.contains("# TYPE strata_context_limit_tokens gauge\nstrata_context_limit_tokens 4096\n"), "{p}");
    assert!(!p.contains("hidden-file"));

    s.unloaded = true; // auto-unload keeps the name for the next chat
    absent(&s);
    s.unload(Some("next".into()));
    s.loading = false;
    let p = s.prometheus(0, 1);
    assert!(p.contains("strata_model_info{model=\"next\"} 1\n") && !p.contains("strata_context_limit_tokens"), "{p}");
}

#[test]
fn draft_kind_and_ngram_enabled_are_consistent() {
    use rusting_strata::ngram::{NgramConfig, NgramDrafter, SpecType};
    use rusting_strata::serve::{DraftModel, draft_kind, ngram_enabled};

    let disabled = NgramDrafter::new(NgramConfig::default(), None).unwrap();
    let enabled = NgramDrafter::new(
        NgramConfig { types: vec![SpecType::NgramMod], draft_max: 3, ..Default::default() },
        None,
    ).unwrap();
    assert!(!ngram_enabled(None));
    assert!(!ngram_enabled(Some(&disabled)));
    assert!(ngram_enabled(Some(&enabled)));

    assert_eq!(draft_kind(DraftModel::DFlash, true), "FlashCascade (DFlash + suffix/ngram)");
    assert_eq!(draft_kind(DraftModel::DFlash, false), "DFlash");
    assert_eq!(draft_kind(DraftModel::External, true), "FlashCascade (external draft + suffix/ngram)");
    assert_eq!(draft_kind(DraftModel::External, false), "external draft");
    assert_eq!(draft_kind(DraftModel::Dspark, true), "DSpark + speculative ngram");
    assert_eq!(draft_kind(DraftModel::Dspark, false), "DSpark");
    assert_eq!(draft_kind(DraftModel::Mtp, true), "speculative ngram");
    assert_eq!(draft_kind(DraftModel::Mtp, false), "MTP");
    assert_eq!(draft_kind(DraftModel::None, true), "speculative ngram");
    assert_eq!(draft_kind(DraftModel::None, false), "speculative");
}

#[test]
fn draft_delta_and_format_suffix() {
    use rusting_strata::serve::{draft_delta, format_drafts_suffix};

    assert_eq!(draft_delta("MTP", (0, 0), (0, 0)), None);
    assert_eq!(draft_delta("MTP", (50, 30), (50, 30)), None);
    assert_eq!(draft_delta("MTP", (20, 15), (10, 5)), None);
    assert_eq!(draft_delta("MTP", (10, 0), (15, 99)), Some(("MTP", 5, 5)));
    assert_eq!(draft_delta("speculative ngram", (50, 30), (170, 114)), Some(("speculative ngram", 120, 84)));
    assert_eq!(draft_delta("DFlash", (10, 5), (20, 5)), Some(("DFlash", 10, 0)));

    assert_eq!(format_drafts_suffix(None), "");
    assert_eq!(format_drafts_suffix(Some(("MTP", 0, 0))), "");
    assert_eq!(
        format_drafts_suffix(Some(("speculative ngram", 120, 84))),
        ", speculative ngram drafts accepted 84/120 (70.0%)",
    );
    assert_eq!(
        format_drafts_suffix(Some(("MTP", 300, 210))),
        ", MTP drafts accepted 210/300 (70.0%)",
    );
    assert_eq!(
        format_drafts_suffix(Some(("DFlash", 10, 0))),
        ", DFlash drafts accepted 0/10 (0.0%)",
    );
}

#[test]
fn stats_add_drafts_accumulates_and_resets_on_unload() {
    use rusting_strata::serve::Stats;

    let mut s = Stats::default();
    assert_eq!(s.drafts, None);
    assert_eq!(s.draft_kind, None);

    s.add_drafts("speculative ngram", 0, 0);
    assert_eq!(s.drafts, None);
    assert_eq!(s.draft_kind, None);

    s.add_drafts("speculative ngram", 120, 84);
    assert_eq!(s.drafts, Some((120, 84)));
    assert_eq!(s.draft_kind, Some("speculative ngram"));

    s.add_drafts("speculative ngram", 80, 95);
    assert_eq!(s.drafts, Some((200, 164)));

    let j = serde_json::to_value(&s).unwrap();
    assert_eq!(j["drafts"], serde_json::json!([200, 164]));
    assert_eq!(j["draft_kind"], "speculative ngram");

    s.unload(Some("next".into()));
    assert_eq!(s.drafts, None);
    assert_eq!(s.draft_kind, None);
}

#[test]
fn keys_file_and_access() {
    let users = Keys::parse("# customers\nacme  acme-0123456789abcdef  # first\n\nbeta beta-0123456789abcdef\n").unwrap();
    assert_eq!(users, [("acme".to_string(), "acme-0123456789abcdef".to_string()), ("beta".into(), "beta-0123456789abcdef".into())]);
    assert!(Keys::parse("acme short").is_err() && Keys::parse("acme").is_err() && Keys::parse("a b c").is_err());
    assert!(Keys::parse("a acme-0123456789abcdef\na beta-0123456789abcdef").is_err(), "repeated name");
    assert!(Keys::parse("a acme-0123456789abcdef\nb acme-0123456789abcdef").is_err(), "repeated key");
    let open = Keys::default();
    assert_eq!(open.who(""), Some(Who { name: "".into(), id: 0, admin: true }));
    let k = Keys { admin: Some("root-key".into()), users };
    assert_eq!(k.who("Bearer root-key").map(|w| (w.id, w.admin)), Some((0, true)));
    let beta = k.who("Bearer beta-0123456789abcdef").unwrap();
    assert!(beta.name == "beta" && beta.id != 0 && !beta.admin && beta.id != k.who("Bearer acme-0123456789abcdef").unwrap().id);
    // A reloaded file with the lines in another order keeps each key's id (its cached conversations).
    let swapped = Keys { admin: None, users: k.users.iter().rev().cloned().collect() };
    assert_eq!(swapped.who("Bearer beta-0123456789abcdef"), Some(beta));
    assert_eq!(k.who("Bearer nope"), None);
    assert_eq!(k.who(""), None);
    let only_users = Keys { admin: None, users: k.users.clone() };
    assert_eq!(only_users.who(""), None, "customer keys alone close the server to keyless requests");
}

#[test]
fn per_key_holds() {
    use rusting_strata::serve::{Hold, Open};
    let open = Open::default();
    let (a, b) = (Hold::take(&open, 7, 2), Hold::take(&open, 7, 2));
    assert!(a.is_some() && b.is_some() && Hold::take(&open, 7, 2).is_none());
    assert!(Hold::take(&open, 8, 2).is_some(), "another key has its own count");
    drop(a);
    let c = Hold::take(&open, 7, 2);
    assert!(c.is_some());
    drop((b, c));
    assert!(open.lock().unwrap().is_empty());
}

#[test]
fn slots_list_shows_a_customer_key_only_its_own_slots() {
    use rusting_strata::serve::slots_for;
    let v = serde_json::json!({"n_slots": 3, "slots": [{"id": 0, "owner": 0}, {"id": 1, "owner": 7}, {"id": 2, "owner": 9}]});
    let ids = |v: serde_json::Value| v["slots"].as_array().unwrap().iter().map(|x| x["id"].as_u64().unwrap()).collect::<Vec<_>>();
    let who = |id, admin| Who { name: String::new(), id, admin };
    assert_eq!(ids(slots_for(v.clone(), Some(&who(0, true)))), [0, 1, 2]);
    assert_eq!(ids(slots_for(v.clone(), Some(&who(7, false)))), [1]);
    assert_eq!(ids(slots_for(v.clone(), Some(&who(5, false)))), Vec::<u64>::new());
    assert_eq!(ids(slots_for(v, None)), Vec::<u64>::new());
}

/// A server with no keys checks `Host`; `--allowed-hosts` adds a LAN name without opening it to other names.
#[test]
fn serve_allows_configured_host_names() {
    use std::io::{Read, Write};
    let dir = std::env::temp_dir().join(format!("strata-host-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut p = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
        .args(["serve", "--addr", &addr, "--allowed-hosts", "ai-server.lan"])
        .arg("--models-dir").arg(&dir)
        .env_remove("STRATA_API_KEY").env_remove("STRATA_ALLOWED_HOSTS")
        .stderr(std::process::Stdio::null()).spawn().unwrap();
    let get = |host: &str| -> String {
        let mut c = (0..100).find_map(|_| std::net::TcpStream::connect(&addr).ok().or_else(|| { std::thread::sleep(std::time::Duration::from_millis(50)); None }))
            .expect("server up");
        c.write_all(format!("GET / HTTP/1.1\r\nHost: {host}\r\n\r\n").as_bytes()).unwrap();
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        s.lines().next().unwrap_or_default().to_string()
    };
    assert!(get("ai-server.lan:8080").contains("200"));
    assert!(get("evil.example:8080").contains("403"));
    let _ = p.kill();
    let _ = p.wait();
    let _ = std::fs::remove_dir_all(&dir);
}

/// `strata serve` without a model, over HTTP: what the connection threads answer before the queue, a customer key
/// refused an admin route by `handle`, and a SIGTERM that exits.
#[test]
fn serve_without_a_model() {
    use std::io::{Read, Write};
    let dir = std::env::temp_dir().join(format!("strata-serve-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("keys.txt"), "acme acme-0123456789abcdef\n").unwrap();
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut p = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
        .args(["serve", "--addr", &addr, "--api-key", "root-0123456789abcdef", "--api-keys"]).arg(dir.join("keys.txt"))
        .arg("--models-dir").arg(&dir).current_dir(&dir).stderr(std::process::Stdio::null()).spawn().unwrap();
    // The status line and body of one request.
    let get = |raw: &str| -> (String, String) {
        let mut c = (0..100).find_map(|_| std::net::TcpStream::connect(&addr).ok().or_else(|| { std::thread::sleep(std::time::Duration::from_millis(50)); None }))
            .expect("server up");
        c.write_all(raw.as_bytes()).unwrap();
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        let (head, body) = s.split_once("\r\n\r\n").unwrap();
        (head.lines().next().unwrap().to_string(), body.to_string())
    };
    let req = |method: &str, path: &str, key: &str| {
        get(&format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Length: 0\r\n\r\n"))
    };
    let unload = |key: &str| {
        get(&format!("POST /api/unload HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}"))
    };
    let malformed_unload = || get(&format!("POST /api/unload HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer root-0123456789abcdef\r\nContent-Type: application/json\r\nContent-Length: 4\r\n\r\nnope"));
    let empty_form_unload = || get(&format!("POST /api/unload HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer root-0123456789abcdef\r\nContent-Type: application/x-www-form-urlencoded\r\nContent-Length: 0\r\n\r\n"));
    let empty_unload = || get(&format!("POST /api/unload HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer root-0123456789abcdef\r\nContent-Length: 0\r\n\r\n"));
    let (s, b) = req("GET", "/health", "");
    assert!(s.contains("503") && b.contains("no model"), "{s} {b}");
    let (s, b) = req("POST", "/v1/chat/completions", "wrong");
    assert!(s.contains("401") && b.contains("invalid_api_key"), "{s} {b}");
    assert!(req("GET", "/", "").0.contains("200"), "the page loads without a key");
    let (s, b) = req("GET", "/v1/models?x=1", "acme-0123456789abcdef");
    assert!(s.contains("200") && b.contains(r#""data":[]"#), "{s} {b}");
    let (s, b) = req("GET", "/props", "acme-0123456789abcdef");
    assert!(s.contains("200") && b.contains(r#""n_ctx":"#), "llama-server props: {s} {b}");
    let (s, b) = req("GET", "/api/stats", "acme-0123456789abcdef");
    assert!(s.contains("403") && b.contains("permission_error"), "{s} {b}");
    let (s, b) = unload("acme-0123456789abcdef");
    assert!(s.contains("403") && b.contains("permission_error"), "{s} {b}");
    let (s, b) = unload("wrong");
    assert!(s.contains("401") && b.contains("invalid_api_key"), "{s} {b}");
    let (s, b) = malformed_unload();
    assert!(s.contains("400") && b.contains("invalid_request_error"), "{s} {b}");
    let no_auth = get(&format!("POST /api/unload HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/x-www-form-urlencoded\r\nContent-Length: 0\r\n\r\n"));
    assert!(no_auth.0.contains("401"), "form posts follow the existing admin authentication policy: {no_auth:?}");
    let (s, b) = empty_form_unload();
    assert!(s.contains("200") && b.contains(r#""status":"ok""#) && b.contains(r#""model":null"#), "empty form unload: {s} {b}");
    let (s, b) = empty_unload();
    assert!(s.contains("200") && b.contains(r#""model":null"#), "empty body unload: {s} {b}");
    // An incomplete peer connection must not block an idle unload.
    let mut slow = std::net::TcpStream::connect(&addr).unwrap();
    slow.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: 200\r\n\r\n{{}}").as_bytes()).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(100));
    let (s, b) = empty_form_unload();
    assert!(s.contains("200") && b.contains(r#""model":null"#), "{s} {b}");
    drop(slow);
    let (s, b) = empty_form_unload();
    assert!(s.contains("200") && b.contains(r#""model":null"#), "{s} {b}");
    for _ in 0..2 {
        let (s, b) = unload("root-0123456789abcdef");
        assert!(s.contains("200") && b.contains(r#""unloaded":true"#) && b.contains(r#""model":null"#), "{s} {b}");
    }
    // llama-server's route and body: the model id is taken and ignored; other fields are refused.
    let llama = |route: &str, body: &str| get(&format!("POST {route} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer root-0123456789abcdef\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
    for route in ["/models/unload", "/v1/models/unload", "/api/unload"] {
        let (s, b) = llama(route, r#"{"model":"whatever"}"#);
        assert!(s.contains("200") && b.contains(r#""success":true"#) && b.contains(r#""unloaded":true"#), "{route}: {s} {b}");
    }
    assert!(llama("/models/unload", r#"{"model":1}"#).0.contains("400"));
    assert!(llama("/models/unload", r#"{"other":"x"}"#).0.contains("400"));
    assert!(req("GET", "/health", "").1.contains("no model"), "unloading with no model changes no state");
    assert!(req("GET", "/metrics", "root-0123456789abcdef").1.contains("strata_up"));
    assert!(get("GARBAGE\r\n\r\n").0.contains("400"));
    // Slot files: admin only, and 501 without --slot-save-path.
    let slot = |key: &str| get(&format!("POST /slots/0?action=save HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}"));
    let (s, b) = slot("acme-0123456789abcdef");
    assert!(s.contains("403"), "{s} {b}");
    let (s, b) = slot("root-0123456789abcdef");
    assert!(s.contains("501") && b.contains("--slot-save-path"), "{s} {b}");
    // /api/load with a path: admin only, a full path, and a file that starts with the GGUF magic.
    let load = |path: &std::path::Path, key: &str| {
        let body = serde_json::json!({"path": path}).to_string();
        get(&format!("POST /api/load HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()))
    };
    assert!(load(&dir.join("keys.txt"), "acme-0123456789abcdef").0.contains("403"));
    let (s, b) = load(&dir, "root-0123456789abcdef");
    assert!(s.contains("400") && b.contains("is a folder. Select the .gguf file inside it."), "{s} {b}");
    let (s, b) = load(&dir.join("keys.txt"), "root-0123456789abcdef");
    assert!(s.contains("400") && b.contains("not a GGUF file"), "{s} {b}");
    let (s, b) = load("model.gguf".as_ref(), "root-0123456789abcdef");
    assert!(s.contains("400") && b.contains("full path"), "{s} {b}");
    assert!(load(&dir.join("none.gguf"), "root-0123456789abcdef").0.contains("400"));
    // A file outside the models folder that has the magic joins the list, even though this one then fails to load.
    let far = std::env::temp_dir().join(format!("strata-serve-far-{}.gguf", std::process::id()));
    std::fs::write(&far, b"GGUFjunk").unwrap();
    let (s, b) = load(&far, "root-0123456789abcdef");
    assert!(!s.contains("200"), "{s} {b}");
    let (s, b) = req("GET", "/api/models", "root-0123456789abcdef");
    assert!(s.contains("200") && b.contains(far.file_name().unwrap().to_str().unwrap()), "{s} {b}");
    // `/v1/models` lists it for the admin key only. A chat request with the admin key that names it makes the server
    // load it: the load fails, the chat gets the error and the server has no model, as before. A customer key loads
    // nothing.
    let name = far.file_stem().unwrap().to_str().unwrap();
    assert!(req("GET", "/v1/models", "root-0123456789abcdef").1.contains(&format!(r#""id":"{name}""#)));
    assert!(req("GET", "/v1/models", "acme-0123456789abcdef").1.contains(r#""data":[]"#));
    let chat = |key: &str| {
        let body = serde_json::json!({"model": name, "messages": [{"role": "user", "content": "hi"}]}).to_string();
        get(&format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()))
    };
    let (s, b) = chat("root-0123456789abcdef");
    assert!(s.contains("503") && b.contains(&format!("loading {name}")), "{s} {b}");
    let (s, b) = chat("acme-0123456789abcdef");
    assert!(s.contains("503") && b.contains("no model loaded"), "{s} {b}");
    assert!(req("GET", "/health", "").1.contains("no model"));
    let _ = std::fs::remove_file(&far);
    #[cfg(unix)]
    {
        std::process::Command::new("kill").args(["-TERM", &p.id().to_string()]).status().unwrap();
        let t = std::time::Instant::now();
        while p.try_wait().unwrap().is_none() {
            assert!(t.elapsed().as_secs() < 15, "no exit after SIGTERM");
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        assert!(p.wait().unwrap().success());
    }
    let _ = p.kill();
    let _ = std::fs::remove_dir_all(&dir);
}

/// `--parallel` outside 1..=255 is an invalid request: the server exits non-zero before it loads a model, naming the
/// flag and the allowed range. No GPU, no model needed.
#[test]
fn serve_rejects_a_bad_parallel_count() {
    for n in ["0", "256"] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
            .args(["serve", "--addr", "127.0.0.1:0", "--parallel", n])
            .output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "--parallel {n} exited 0: {err}");
        assert!(err.contains(&format!("--parallel {n}: 1 to 255 slots")), "--parallel {n}: {err}");
    }
}

/// `--slot-save-path`: the slot of prompt A saved and erased, B asked, the file restored into another slot: A is
/// answered with its prompt cached (no prefill of it), with one slot and with `--parallel 2`. Model- and GPU-gated like
/// `serve_parallel_smoke`.
#[test]
fn serve_slot_save_restore() {
    let Some(model) = std::env::var_os("STRATA_MODEL").filter(|p| std::path::Path::new(p).exists()) else {
        eprintln!("SKIP: no STRATA_MODEL"); return
    };
    if !std::env::var("STRATA_TEST_BACKENDS").is_ok_and(|v| v.split(',').any(|b| b.trim().eq_ignore_ascii_case("cuda"))) {
        eprintln!("SKIP: STRATA_TEST_BACKENDS does not select cuda");
        return
    }
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    use std::io::{Read, Write};
    let dir = std::env::temp_dir().join(format!("strata-slots-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for parallel in ["1", "2"] {
        let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
        let mut p = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
            .args(["serve", "--model"]).arg(&model)
            .args(["--gpu", "--backend", "cuda", "--ctx", "1024", "--parallel", parallel, "--fixed-experts", "--cache-ram", "0", "--addr", &addr, "--slot-save-path"]).arg(&dir)
            .spawn().unwrap();
        let post = |path: &str, body: &str| -> String {
            let mut c = std::net::TcpStream::connect(&addr).unwrap();
            write!(c, "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let mut s = String::new();
            c.read_to_string(&mut s).unwrap();
            s
        };
        let json = |r: &str| -> serde_json::Value { serde_json::from_str(r.split_once("\r\n\r\n").map_or("", |x| x.1)).unwrap_or_default() };
        let result = (|| -> Result<(), String> {
            let mut up = false;
            for _ in 0..3000 {
                if let Ok(mut c) = std::net::TcpStream::connect(&addr) {
                    let _ = write!(c, "GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
                    let mut s = String::new();
                    let _ = c.read_to_string(&mut s);
                    if s.starts_with("HTTP/1.1 200") { up = true; break; }
                }
                if p.try_wait().unwrap().is_some() { return Err("server exited before it loaded the model".into()) }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            if !up { return Err("server did not become healthy within 300 s".into()) }
            let chat = |text: &str| {
                let body = serde_json::json!({"messages": [{"role": "user", "content": text}], "max_tokens": 4, "temperature": 0}).to_string();
                json(&post("/v1/chat/completions", &body))
            };
            let a = format!("Here is a list of numbers: {}. Reply with one word.", (0..120).map(|i| i.to_string()).collect::<Vec<_>>().join(", "));
            let b = "Tell me a short fact about the moon. Reply with one word.";
            let first = chat(&a);
            let n = first["usage"]["prompt_tokens"].as_u64().ok_or(format!("chat A: {first}"))?;
            // The slot that took A saves it; the others hold no prompt.
            let slots = parallel.parse::<usize>().unwrap();
            // GET /slots: llama-server's list, answered inline from the model thread snapshot.
            let list = {
                let mut c = std::net::TcpStream::connect(&addr).unwrap();
                write!(c, "GET /slots HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").unwrap();
                let mut s = String::new();
                c.read_to_string(&mut s).unwrap();
                json(&s)
            };
            if list["n_slots"] != slots || !list["slots"].as_array().is_some_and(|a| a.iter().any(|x| x["n_cache_tokens"].as_u64() > Some(0))) {
                return Err(format!("GET /slots after chat A: {list}"))
            }
            let (src, saved) = (0..slots).map(|i| (i, json(&post(&format!("/slots/{i}?action=save"), r#"{"filename":"a.bin"}"#))))
                .find(|(_, v)| v["n_saved"].as_u64().is_some_and(|k| k > 0)).ok_or("no slot saved A")?;
            let bad = post("/slots/0?action=restore", r#"{"filename":"../a.bin"}"#);
            if !bad.starts_with("HTTP/1.1 400") { return Err(format!("a path outside the folder: {bad}")) }
            // A's state leaves the GPU; it comes back from the file into the last slot.
            let erased = json(&post(&format!("/slots/{src}?action=erase"), "{}"));
            if erased["n_erased"] != saved["n_saved"] { return Err(format!("erase: {erased} after {saved}")) }
            chat(b);
            let dst = (src + 1) % slots;
            let restored = json(&post(&format!("/slots/{dst}?action=restore"), r#"{"filename":"a.bin"}"#));
            if restored["n_restored"] != saved["n_saved"] { return Err(format!("restore: {restored} after {saved}")) }
            let again = chat(&a);
            let cached = again["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0);
            if cached + 16 < n { return Err(format!("A after restore: {cached} of {n} prompt tokens cached: {again}")) }
            Ok(())
        })();
        #[cfg(unix)]
        let _ = std::process::Command::new("kill").args(["-TERM", &p.id().to_string()]).status();
        let _ = p.kill();
        let _ = p.wait();
        if let Err(e) = result { let _ = std::fs::remove_dir_all(&dir); panic!("--parallel {parallel}: {e}") }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Concurrent chat requests through the CUDA server. MiniCPM5 uses six slots to cover prompt admission above
/// STEP_ROWS, and compares each reply against the same prompt sent on its own.
#[test]
fn serve_parallel_smoke() {
    let Some(model) = std::env::var_os("STRATA_MODEL").filter(|p| std::path::Path::new(p).exists()) else {
        eprintln!("SKIP: no STRATA_MODEL"); return
    };
    if !std::env::var("STRATA_TEST_BACKENDS").is_ok_and(|v| v.split(',').any(|b| b.trim().eq_ignore_ascii_case("cuda"))) {
        eprintln!("SKIP: STRATA_TEST_BACKENDS does not select cuda");
        return
    }
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    use std::io::{Read, Write};
    let minicpm5 = {
        let gguf = rusting_strata::gguf::Gguf::open(std::path::Path::new(&model)).unwrap();
        gguf.get("general.architecture").unwrap().as_str() == Some("minicpm5_moe")
    };
    let slots = if minicpm5 { 6 } else { 2 };
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"));
    command
        .args(["serve", "--model"]).arg(&model)
        .args(["--gpu", "--backend", "cuda", "--kv", "q8", "--ctx", "512", "--parallel", &slots.to_string(), "--addr", &addr]);
    if minicpm5 {
        command.args(["--chunk", "64", "--short", "0", "--threads", "4", "--fixed-experts", "--mtp", "0"])
            .env("STRATA_VERIFY_GEMM", "1");
    }
    let mut p = command.spawn().unwrap();
    let result = (|| -> Result<_, String> {
        // The listener opens before the model is loaded: wait until `/health` answers 200.
        let mut up = false;
        for _ in 0..3000 {
            if let Ok(mut c) = std::net::TcpStream::connect(&addr) {
                let _ = write!(c, "GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
                let mut s = String::new();
                let _ = c.read_to_string(&mut s);
                if s.starts_with("HTTP/1.1 200") { up = true; break; }
            }
            if p.try_wait().unwrap().is_some() { return Err("server exited before it loaded the model".into()) }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        if !up { return Err("server did not become healthy within 300 s".into()) }
        let ask = |i: usize| -> String {
            let body = if minicpm5 {
                let start = 1 + 30 * i;
                let end = start + 19;
                serde_json::json!({
                    "messages": [{"role": "user", "content": format!("List the consecutive integers from {start} through {end}, separated by commas.")}],
                    "chat_template_kwargs": {"enable_thinking": false},
                    "temperature": 0,
                    "max_tokens": 80,
                }).to_string()
            } else {
                r#"{"messages":[{"role":"user","content":"Reply with one word."}],"max_tokens":4}"#.to_owned()
            };
            let mut c = std::net::TcpStream::connect(&addr).unwrap();
            c.set_read_timeout(Some(std::time::Duration::from_secs(120))).unwrap();
            write!(c, "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let mut s = String::new();
            c.read_to_string(&mut s).unwrap();
            s
        };
        let serial: Vec<_> = if minicpm5 { (0..slots).map(ask).collect() } else { Vec::new() };
        let start = std::sync::Barrier::new(slots);
        let concurrent: Vec<_> = std::thread::scope(|sc| {
            let start = &start;
            (0..slots).map(|i| sc.spawn(move || {
                start.wait();
                ask(i)
            })).collect::<Vec<_>>().into_iter().map(|thread| thread.join().unwrap()).collect()
        });
        Ok((serial, concurrent))
    })();
    #[cfg(unix)]
    let _ = std::process::Command::new("kill").args(["-TERM", &p.id().to_string()]).status();
    let _ = p.kill();
    let _ = p.wait();
    let (serial, concurrent) = result.unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(concurrent.len(), slots);
    for r in serial.iter().chain(&concurrent) {
        assert!(r.contains("200 OK"), "{r}");
        assert!(r.contains("\"choices\""), "{r}");
    }
    let content = |reply: &str| -> String {
        let (_, body) = reply.split_once("\r\n\r\n").unwrap();
        let response: serde_json::Value = serde_json::from_str(body).unwrap();
        response["choices"][0]["message"]["content"].as_str().unwrap().to_string()
    };
    for (i, (single, grouped)) in serial.iter().zip(&concurrent).enumerate() {
        let expected = content(single);
        assert!(!expected.is_empty(), "slot {i} returned no text");
        assert_eq!(content(grouped), expected, "slot {i}");
    }
}

/// A multi-turn conversation on the GPU under `--kv-stream`: the second request continues the first's history, and
/// the server's parked-state path must not touch the paged layers' empty contiguous caches (their KV lives in the
/// pool — nothing is parked under `--kv-stream`). The `--mtp 2` pass adds the draft head, which composes with the
/// paged pool: its layer sits past the model's layers and keeps a contiguous cache (`kv_pl.get` is None there), so
/// it must not index past the paged pool's per-layer table. Both passes must log the paged pool (never the
/// "--kv-stream is not used here" fallback). Model- and GPU-gated like `serve_parallel_smoke`.
#[test]
fn serve_kv_stream_multi_turn() {
    let Some(model) = std::env::var_os("STRATA_MODEL").filter(|p| std::path::Path::new(p).exists()) else {
        eprintln!("SKIP: no STRATA_MODEL"); return
    };
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    use std::io::{Read, Write};
    for extra in [Vec::<&str>::new(), vec!["--mtp", "2"]] {
        let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
        let log = std::env::temp_dir().join(format!("strata_kv_stream_serve_{}.log", std::process::id()));
        let lf = std::fs::File::create(&log).unwrap();
        let lf2 = lf.try_clone().unwrap();
        let mut p = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
            .args(["serve", "--model"]).arg(&model)
            .args(["--gpu", "--kv", "q8", "--ctx", "4096", "--kv-stream", "--kv-resident-mib", "64",
                    "--vram-margin", "0", "--addr", &addr])
            .args(&extra)
            .env_remove("STRATA_API_KEY")
            .stdout(std::process::Stdio::from(lf))
            .stderr(std::process::Stdio::from(lf2))
            .spawn().unwrap();
        let result = (|| -> Result<(), String> {
            let mut up = false;
            for _ in 0..3000 {
                if let Ok(mut c) = std::net::TcpStream::connect(&addr) {
                    let _ = write!(c, "GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
                    let mut s = String::new();
                    let _ = c.read_to_string(&mut s);
                    if s.starts_with("HTTP/1.1 200") { up = true; break; }
                }
                if p.try_wait().unwrap().is_some() { return Err("server exited before it loaded the model".into()) }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            if !up { return Err("server did not become healthy within 300 s".into()) }
            let ask = |body: &str| -> String {
                let mut c = std::net::TcpStream::connect(&addr).unwrap();
                write!(c, "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
                let mut s = String::new();
                c.read_to_string(&mut s).unwrap();
                s
            };
            let t1 = ask(r#"{"messages":[{"role":"user","content":"Reply with one word."}],"max_tokens":4}"#);
            if !t1.contains("200 OK") || !t1.contains("\"choices\"") { return Err(format!("first turn: {t1}")) }
            let t2 = ask(r#"{"messages":[{"role":"user","content":"Reply with one word."},{"role":"assistant","content":"OK"},{"role":"user","content":"Now another word."}],"max_tokens":4}"#);
            if !t2.contains("200 OK") || !t2.contains("\"choices\"") { return Err(format!("second turn: {t2}")) }
            Ok(())
        })();
        #[cfg(unix)]
        let _ = std::process::Command::new("kill").args(["-TERM", &p.id().to_string()]).status();
        let _ = p.kill();
        let _ = p.wait();
        result.unwrap_or_else(|e| panic!("serve with {extra:?}: {e}"));
        // The server took the paged path (never the contiguous fallback), and did not panic.
        let log_text = std::fs::read_to_string(&log).unwrap_or_default();
        let _ = std::fs::remove_file(&log);
        assert!(log_text.contains("paged pool"), "serve with {extra:?} did not log the paged pool");
        assert!(!log_text.contains("not used here"), "serve with {extra:?} fell back to the contiguous caches");
        assert!(!log_text.contains("panicked"), "serve with {extra:?} panicked");
    }
}

#[test]
fn assistant_last_message_is_continued() {
    let m = vec![Msg::new("user", "Count to five."), Msg::new("assistant", "One, two,")];
    let xml = Template::Xml.render_open(&m, &[], false, false).unwrap();
    assert!(xml.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\nOne, two,"), "{xml}");
    let js = Template::Json { reasoning: false, hybrid: false }.render_open(&m, &[], false, false).unwrap();
    assert!(js.ends_with("<|im_start|>assistant\nOne, two,"), "{js}");
    let ds = Template::Ds.render_open(&m, &[], false, false).unwrap();
    assert!(ds.ends_with("One, two,"), "{ds}");
    let flint = Template::Flint.render_open(&m, &[], false, false).unwrap();
    assert!(flint.ends_with("<|assistant|>One, two,"), "{flint}");
    // Reasoning of the cut-off reply stays in front of its text.
    let mut r = m.clone();
    r[1].reasoning = Some("Easy.".into());
    let xml = Template::Xml.render_open(&r, &[], true, false).unwrap();
    assert!(xml.ends_with("<think>\nEasy.\n</think>\n\nOne, two,"), "{xml}");
    // A user-last request is not a continuation.
    assert_eq!(Template::Xml.render_open(&m[..1], &[], false, false), None);
}

#[test]
fn generation_prompt_selects_prefill_or_new_turn() {
    use rusting_strata::chat::Call;
    let tpl = Template::Xml;
    let m = [Msg::new("user", "Count to five."), Msg::new("assistant", "One, two,")];
    let mut with_call = m.clone();
    with_call[1].calls.push(Call { name: "f".into(), args: Json::Obj(vec![]) });
    for think in [false, true] {
        let open = tpl.render_open(&m, &[], think, false).unwrap();
        assert_eq!(tpl.generation_prompt(None, &m, &[], think, false).unwrap(), (true, open));
        let fresh = tpl.render(&m[..1], &[], think, false, true);
        assert_eq!(tpl.generation_prompt(None, &m[..1], &[], think, false).unwrap(), (false, fresh));
    }
    let fresh = tpl.render(&with_call, &[], false, false, true);
    assert_eq!(tpl.generation_prompt(None, &with_call, &[], false, false).unwrap(), (false, fresh));

    let j = Jinja::new("base.jinja", include_str!("fixtures/chat/base.jinja").into(), "<s>", "</s>", true).unwrap();
    let (open, prompt) = tpl.generation_prompt(Some(&j), &m, &[], false, false).unwrap();
    assert!(open, "{prompt}");
    assert_eq!(prompt, "<s>User: Count to five.\nBot: One, two,");
    for msgs in [&m[..1], &with_call[..]] {
        let fresh = tpl.prompt(Some(&j), msgs, &[], false, false, true).unwrap();
        assert!(fresh.ends_with("Bot:"), "{fresh}");
        assert_eq!(tpl.generation_prompt(Some(&j), msgs, &[], false, false).unwrap(), (false, fresh));
    }
    let bad = [Msg::new("user", "hi"), Msg::new("tool", "x"), Msg::new("assistant", "ok")];
    for msgs in [&bad[..2], &bad[..]] {
        let err = tpl.generation_prompt(Some(&j), msgs, &[], false, false).unwrap_err();
        assert!(format!("{err:#}").contains("unknown role tool"), "{err:#}");
    }
}

#[test]
fn gpu_dead_matches_only_unrecoverable_errors() {
    use anyhow::Context;
    use cudarc::driver::{DriverError, sys::CUresult};
    use rusting_strata::serve::gpu_dead;
    let wrap = |e: anyhow::Error| Err::<(), _>(e).context("kernel moe_gemv failed").unwrap_err();
    assert!(gpu_dead(&wrap(ash::vk::Result::ERROR_DEVICE_LOST.into())));
    assert!(gpu_dead(&wrap(DriverError(CUresult::CUDA_ERROR_ILLEGAL_ADDRESS).into())));
    assert!(!gpu_dead(&wrap(DriverError(CUresult::CUDA_ERROR_OUT_OF_MEMORY).into())));
    assert!(!gpu_dead(&wrap(ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.into())));
    assert!(gpu_dead(&rusting_strata::serve::copy_err(&wrap(ash::vk::Result::ERROR_DEVICE_LOST.into()))));
    assert!(!gpu_dead(&rusting_strata::serve::copy_err(&anyhow::anyhow!("device has been lost"))));
    // Text never counts: a message can quote what the client sent.
    assert!(!gpu_dead(&anyhow::anyhow!("bad tool name \"device has been lost CUDA_ERROR_ILLEGAL_ADDRESS\"")));
}

/// The MCP routes: admin only, JSON only, and a tool call reaches the server of the config file.
#[test]
fn serve_mcp_routes() {
    use std::io::{Read, Write};
    if !std::process::Command::new("python3").arg("--version").output().is_ok_and(|o| o.status.success()) { eprintln!("skip: no python3"); return; }
    let dir = std::env::temp_dir().join(format!("strata-serve-mcp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("keys.txt"), "acme acme-0123456789abcdef\n").unwrap();
    let echo = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/mcp_echo.py");
    std::fs::write(dir.join("mcp.json"), serde_json::json!({"mcpServers": {"echo": {"command": "python3", "args": [echo]}}}).to_string()).unwrap();
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut p = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
        .args(["serve", "--addr", &addr, "--api-key", "root-0123456789abcdef", "--api-keys"]).arg(dir.join("keys.txt"))
        .arg("--models-dir").arg(&dir).arg("--mcp").arg(dir.join("mcp.json")).stderr(std::process::Stdio::null()).spawn().unwrap();
    let req = |method: &str, path: &str, key: &str, ctype: &str, body: &str| -> (String, String) {
        let mut c = (0..100).find_map(|_| std::net::TcpStream::connect(&addr).ok().or_else(|| { std::thread::sleep(std::time::Duration::from_millis(50)); None }))
            .expect("server up");
        write!(c, "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        let (head, body) = s.split_once("\r\n\r\n").unwrap_or((&s, ""));
        (head.lines().next().unwrap_or_default().to_string(), body.to_string())
    };
    let (root, acme, js) = ("root-0123456789abcdef", "acme-0123456789abcdef", "application/json");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (st, b) = req("GET", "/api/mcp", root, js, "");
        assert!(st.contains("200"), "{st} {b}");
        let v: serde_json::Value = serde_json::from_str(&b).unwrap();
        assert_eq!(v["servers"][0]["name"], "echo");
        assert_eq!(v["servers"][0]["tools"][0]["name"], "echo");

        let call = r#"{"server": "echo", "tool": "echo", "arguments": {"text": "hi"}}"#;
        let (st, b) = req("POST", "/api/mcp/call", root, js, call);
        assert!(st.contains("200"), "{st} {b}");
        assert_eq!(serde_json::from_str::<serde_json::Value>(&b).unwrap(), serde_json::json!({"content": "hi\n[image]", "is_error": false}));

        // A customer key, a form post (no CORS preflight in a browser) and an unknown server are refused.
        assert!(req("GET", "/api/mcp", acme, js, "").0.contains("403"));
        assert!(req("POST", "/api/mcp/call", acme, js, call).0.contains("403"));
        assert!(req("POST", "/api/mcp/call", root, "text/plain", call).0.contains("415"));
        assert!(req("POST", "/api/mcp/call", "wrong", js, call).0.contains("401"));
        assert!(req("POST", "/api/mcp/call", root, js, r#"{"server": "nope", "tool": "x", "arguments": {}}"#).0.contains("502"));
        assert!(req("POST", "/api/mcp/reload", root, js, "{}").0.contains("200"));
    }));
    let _ = p.kill();
    let _ = p.wait();
    let _ = std::fs::remove_dir_all(&dir);
    r.unwrap();
}

/// The project routes: admin only; a project's chats share its folder; deleting it keeps its chats and a real folder.
#[test]
fn serve_project_routes() {
    use std::io::{Read, Write};
    let dir = std::env::temp_dir().join(format!("strata-serve-projects-{}", std::process::id()));
    let real = std::env::temp_dir().join(format!("strata-serve-projects-real-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::create_dir_all(&real).unwrap();
    std::fs::write(dir.join("keys.txt"), "acme acme-0123456789abcdef\n").unwrap();
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut p = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
        .args(["serve", "--addr", &addr, "--api-key", "root-0123456789abcdef", "--api-keys"]).arg(dir.join("keys.txt"))
        .arg("--models-dir").arg(&dir).arg("--mcp").arg(dir.join("mcp.json")).stderr(std::process::Stdio::null()).spawn().unwrap();
    let req = |method: &str, path: &str, key: &str, body: &str| -> (String, serde_json::Value) {
        let mut c = (0..100).find_map(|_| std::net::TcpStream::connect(&addr).ok().or_else(|| { std::thread::sleep(std::time::Duration::from_millis(50)); None }))
            .expect("server up");
        write!(c, "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        let (head, body) = s.split_once("\r\n\r\n").unwrap_or((&s, ""));
        (head.lines().next().unwrap_or_default().to_string(), serde_json::from_str(body).unwrap_or_default())
    };
    let (root, acme) = ("root-0123456789abcdef", "acme-0123456789abcdef");
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let ok = |m: &str, p: &str, b: serde_json::Value| { let (st, v) = req(m, p, root, &b.to_string()); assert!(st.contains("200"), "{p} {st} {v}"); v };
        ok("POST", "/api/project", serde_json::json!({"id": "proj0001", "name": "Site", "at": 1, "system": "Use tabs."}));
        assert!(req("GET", "/api/projects", acme, "").0.contains("403"));
        assert_eq!(ok("GET", "/api/projects", serde_json::json!(null))["projects"][0]["name"], "Site");
        ok("POST", "/api/chat", serde_json::json!({"id": "chat0001", "title": "c", "at": 2, "project": "proj0001"}));
        assert_eq!(ok("GET", "/api/chats", serde_json::json!(null))["chats"][0]["project"], "proj0001");
        // The project key reaches the project's folder from the file routes.
        ok("POST", "/api/sandbox/file", serde_json::json!({"chat": "proj0001", "path": "a.txt", "content": "A"}));
        assert!(dir.join("workspaces/proj0001/a.txt").exists());
        // A real folder: the store and the disk root are refused, a test folder is used and never emptied whole.
        for f in ["/".to_string(), dir.display().to_string()] {
            assert!(req("POST", "/api/project", root, &serde_json::json!({"id": "proj0002", "at": 3, "folder": f}).to_string()).0.contains("400"), "{f}");
        }
        ok("POST", "/api/project", serde_json::json!({"id": "proj0002", "name": "Real", "at": 3, "folder": real}));
        ok("POST", "/api/sandbox/file", serde_json::json!({"chat": "proj0002", "path": "b.txt", "content": "B"}));
        assert!(real.join("b.txt").exists());
        assert!(req("POST", "/api/sandbox/delete", root, r#"{"chat": "proj0002"}"#).0.contains("400"));
        ok("POST", "/api/project/delete", serde_json::json!({"id": "proj0002"}));
        assert!(real.join("b.txt").exists());
        // Deleting a project deletes its managed folder; its chat stays, without a project.
        ok("POST", "/api/project/delete", serde_json::json!({"id": "proj0001"}));
        assert!(!dir.join("workspaces/proj0001").exists());
        assert!(ok("GET", "/api/chat?id=chat0001", serde_json::json!(null)).get("project").is_none());
        assert_eq!(ok("GET", "/api/projects", serde_json::json!(null))["projects"], serde_json::json!([]));
    }));
    let _ = p.kill();
    let _ = p.wait();
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&real);
    r.unwrap();
}

/// Without an API key the MCP routes answer only a loopback peer that names a loopback host and came through no proxy.
#[test]
fn keyless_mcp_routes_refuse_a_proxy() {
    use std::io::{Read, Write};
    let dir = std::env::temp_dir().join(format!("strata-serve-mcp-keyless-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut p = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
        .args(["serve", "--addr", &addr, "--allowed-hosts", "chat.example.com", "--models-dir"]).arg(&dir).arg("--mcp").arg(dir.join("mcp.json"))
        .stderr(std::process::Stdio::null()).spawn().unwrap();
    let get = |headers: &str| -> String {
        let mut c = (0..100).find_map(|_| std::net::TcpStream::connect(&addr).ok().or_else(|| { std::thread::sleep(std::time::Duration::from_millis(50)); None }))
            .expect("server up");
        write!(c, "{}{headers}\r\n\r\n", if headers.starts_with("POST ") { "" } else { "GET /api/mcp HTTP/1.1\r\n" }).unwrap();
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        s.lines().next().unwrap_or_default().to_string()
    };
    let port = addr.rsplit_once(':').unwrap().1;
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        assert!(get(&format!("Host: localhost:{port}")).contains("200"));
        assert!(get(&format!("Host: {addr}")).contains("200"));
        assert!(get("Host: chat.example.com").contains("403"));
        assert!(get(&format!("Host: {addr}\r\nX-Forwarded-For: 203.0.113.9")).contains("403"));
        assert!(get(&format!("Host: {addr}\r\nForwarded: for=203.0.113.9")).contains("403"));
        // Without a key `/api/unload` takes only JSON: a form post or an empty body needs no preflight, so any web
        // page could send it from the browser.
        let unload = |ty: &str, body: &str| get(&format!("POST /api/unload HTTP/1.1\r\nHost: {addr}\r\n{ty}Content-Length: {}\r\n\r\n{body}", body.len()));
        assert!(unload("Content-Type: application/x-www-form-urlencoded\r\n", "").contains("415"));
        assert!(unload("", "").contains("415"));
        assert!(unload("Content-Type: application/json\r\n", "{}").contains("200"));
    }));
    let _ = p.kill();
    let _ = p.wait();
    let _ = std::fs::remove_dir_all(&dir);
    r.unwrap();
}

/// A chunked body (#48): sizes in hex with an extension, a trailer, and the 8 MiB cap.
#[test]
fn reads_a_chunked_body() {
    let raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n5;a=b\r\n{\"a\":\r\nA\r\n[1,2,3,4]}\r\n0\r\nX-T: 1\r\n\r\n";
    let r = read_request(&mut raw.as_bytes()).unwrap();
    assert_eq!(r.body, br#"{"a":[1,2,3,4]}"#);
    let bad = |body: &str| read_request(&mut format!("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n{body}").as_bytes()).is_err();
    assert!(bad("zz\r\nab\r\n0\r\n\r\n"));
    assert!(bad("900000\r\n"));
    assert!(bad("5\r\nab"));
    assert!(bad("2\r\nabXX\r\n0\r\n\r\n"));
}

/// A saved chat or a sandbox file may be larger than 8 MiB only when the guard passes its head; for anyone else (and
/// for every other route) the claimed size alone ends the request.
#[test]
fn large_bodies_only_past_the_guard() {
    let head = |path: &str, host: &str| format!("POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", 9 << 20);
    let guard = |r: &rusting_strata::serve::Request| r.host == "localhost" && r.body.is_empty();
    let err = |raw: String| rusting_strata::serve::read_request_with(&mut raw.as_bytes(), &guard).err().map(|e| e.to_string());
    let want = format!("body too large: {} bytes, limit {}", 9 << 20, rusting_strata::serve::MAX_BODY);
    for p in ["/api/chat", "/api/sandbox/file"] {
        assert_eq!(err(head(p, "evil.example.com")).as_deref(), Some(want.as_str()), "{p}");
        // Past the guard the size is allowed; this body is just short.
        assert_ne!(err(head(p, "localhost")).as_deref(), Some(want.as_str()), "{p}");
    }
    assert_eq!(err(head("/v1/chat/completions", "localhost")).as_deref(), Some(want.as_str()));
    assert_eq!(read_request(&mut head("/api/chat", "localhost").as_bytes()).err().map(|e| e.to_string()).as_deref(), Some(want.as_str()));
}

/// `read_request_limited` applies a custom default cap, preserves the higher guarded caps for `/api/chat` and
/// `/api/sandbox/file`, and reports structured `BodyTooLarge` sizes for both `Content-Length` and chunked bodies.
#[test]
fn read_request_limited_and_body_too_large_details() {
    use rusting_strata::serve::{BodyTooLarge, read_request_limited};
    let guard = |r: &rusting_strata::serve::Request| r.host == "localhost";
    let head = |path: &str, len: usize| {
        format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nOrigin: https://app.example\r\nContent-Type: application/json\r\nContent-Length: {len}\r\n\r\n")
    };
    // Raised default cap allows 9 MiB on /v1/chat/completions (fails only because this stub has no body bytes).
    let err = read_request_limited(&mut head("/v1/chat/completions", 9 << 20).as_bytes(), 16 << 20, &guard).err().unwrap();
    assert!(err.downcast_ref::<BodyTooLarge>().is_none(), "9 MiB should fit under 16 MiB cap: {err}");
    // Over the raised cap returns typed BodyTooLarge with exact size, limit, and Origin.
    let err = read_request_limited(&mut head("/v1/chat/completions", 17 << 20).as_bytes(), 16 << 20, &guard).err().unwrap();
    let big = err.downcast_ref::<BodyTooLarge>().expect("BodyTooLarge");
    assert_eq!((big.size, big.limit, big.chunked, big.origin.as_str()), (Some(17 << 20), 16 << 20, false, "https://app.example"));
    assert_eq!(err.to_string(), format!("body too large: {} bytes, limit {}", 17 << 20, 16 << 20));
    // Lower default cap still preserves guarded 48 MiB / 256 MiB routes; a higher default cap raises them too.
    let err = read_request_limited(&mut head("/api/sandbox/file", 40 << 20).as_bytes(), 1 << 20, &guard).err().unwrap();
    assert!(err.downcast_ref::<BodyTooLarge>().is_none(), "guarded /api/sandbox/file keeps 48 MiB floor: {err}");
    let err = read_request_limited(&mut head("/api/chat", 280 << 20).as_bytes(), 300 << 20, &guard).err().unwrap();
    assert!(err.downcast_ref::<BodyTooLarge>().is_none(), "300 MiB cap raises /api/chat above 256 MiB: {err}");
    // Chunked body over limit reports at-least size, and usize-overflowing chunk header does not panic.
    let chunked = format!("POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n{:x}\r\n", 1 << 20);
    let err = read_request_limited(&mut chunked.as_bytes(), 1 << 20, &guard).err().unwrap();
    let big = err.downcast_ref::<BodyTooLarge>().expect("chunked BodyTooLarge");
    assert_eq!((big.size, big.limit, big.chunked), (Some((1 << 20) + 5), 1 << 20, true));
    assert_eq!(err.to_string(), format!("body too large: at least {} bytes, limit {}", (1 << 20) + 5, 1 << 20));
    let overflow = format!("POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1\r\na\r\n{:x}\r\n", usize::MAX);
    let err = read_request_limited(&mut overflow.as_bytes(), 1 << 20, &guard).err().unwrap();
    let big = err.downcast_ref::<BodyTooLarge>().expect("overflow BodyTooLarge");
    assert_eq!((big.size, big.limit, big.chunked), (None, 1 << 20, true));
    assert_eq!(err.to_string(), format!("body too large: over limit {} bytes", 1 << 20));
}

/// `drain_before_close` delivers an early error reply to a synchronous client writing a multi-MiB body without RST,
/// and stops promptly once `max_bytes` or `idle` is reached.
#[test]
fn drain_before_close_delivers_early_reply_and_respects_caps() {
    use rusting_strata::serve::drain_before_close;
    use std::io::{Read, Write};
    use std::time::{Duration, Instant};

    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let payload = vec![b'a'; 10 << 20];
    let want = "HTTP/1.1 413 Content Too Large\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok";
    let srv = std::thread::spawn(move || {
        let (mut s, _) = l.accept().unwrap();
        let mut head = [0u8; 64];
        let _ = s.read(&mut head);
        s.write_all(want.as_bytes()).unwrap();
        s.flush().unwrap();
        drain_before_close(&s, 16 << 20, Duration::from_secs(3), Duration::from_millis(500));
    });
    let mut c = std::net::TcpStream::connect(addr).unwrap();
    c.write_all(&payload).unwrap();
    let mut got = String::new();
    c.read_to_string(&mut got).unwrap();
    drop(c);
    srv.join().unwrap();
    assert_eq!(got, want);

    // A silent peer that holds its socket open stops draining at `idle` rather than hanging.
    let l2 = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr2 = l2.local_addr().unwrap();
    let _hold = std::net::TcpStream::connect(addr2).unwrap();
    let (s2, _) = l2.accept().unwrap();
    let t0 = Instant::now();
    drain_before_close(&s2, 1 << 20, Duration::from_secs(2), Duration::from_millis(120));
    assert!(t0.elapsed() < Duration::from_secs(1), "idle drain took {:?}", t0.elapsed());
}

/// An oversized POST body (both `Content-Length` and chunked) receives `413 Content Too Large` with size and limit in
/// both the response JSON and server log instead of an aborted connection, `--cors-origin` is preserved on `413`,
/// `--max-body` raises the limit, and `--max-body 0` is rejected at startup.
#[test]
fn serve_body_too_large_reaches_client_and_respects_max_body() {
    use std::io::{Read, Write};

    // `--max-body 0` exits non-zero before loading a model.
    let bad = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
        .args(["serve", "--addr", "127.0.0.1:0", "--max-body", "0"])
        .output().unwrap();
    let bad_err = String::from_utf8_lossy(&bad.stderr);
    assert!(!bad.status.success(), "--max-body 0 exited 0: {bad_err}");
    assert!(bad_err.contains("--max-body"), "--max-body 0 stderr: {bad_err}");

    let dir = std::env::temp_dir().join(format!("strata-serve-max-body-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let log_path = dir.join("stderr.log");
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut p = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
        .args(["serve", "--addr", &addr, "--cors-origin", "https://app.example", "--models-dir"]).arg(&dir)
        .stderr(std::fs::File::create(&log_path).unwrap()).spawn().unwrap();

    let wait_up = |a: &str| {
        for _ in 0..100 {
            if let Ok(mut c) = std::net::TcpStream::connect(a) {
                let _ = write!(c, "GET /health HTTP/1.1\r\nHost: {a}\r\nConnection: close\r\n\r\n");
                let mut s = String::new();
                if c.read_to_string(&mut s).is_ok() && s.starts_with("HTTP/1.1 ") { return; }
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        panic!("server on {a} did not come up");
    };
    let send_raw = |a: &str, req: &[u8]| -> (String, String, String) {
        let mut c = std::net::TcpStream::connect(a).unwrap();
        c.write_all(req).unwrap();
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        let (head, body) = s.split_once("\r\n\r\n").unwrap_or((&s, ""));
        (head.lines().next().unwrap_or_default().to_string(), head.to_string(), body.to_string())
    };

    let big_body = format!(r#"{{"model":"x","messages":[{{"role":"user","content":"{}"}}]}}"#, "a".repeat(9 << 20));
    let expected_msg = format!("body too large: {} bytes, limit {}", big_body.len(), rusting_strata::serve::MAX_BODY);

    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        wait_up(&addr);
        // Full 9 MiB Content-Length POST written synchronously before reading the reply.
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nOrigin: https://app.example\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{big_body}",
            big_body.len()
        );
        let (status, head, body) = send_raw(&addr, raw.as_bytes());
        assert!(status.contains("413 Content Too Large"), "{status}\n{body}");
        assert!(head.contains("Access-Control-Allow-Origin: https://app.example"), "missing CORS on 413: {head}");
        assert!(body.contains(&expected_msg), "expected {expected_msg:?} in {body:?}");

        // Chunked 9 MiB POST also delivers 413 cleanly without ECONNRESET/EPIPE.
        let chunked = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{big_body}\r\n0\r\n\r\n",
            big_body.len()
        );
        let (status, _, body) = send_raw(&addr, chunked.as_bytes());
        assert!(status.contains("413 Content Too Large"), "{status}\n{body}");
        assert!(body.contains(&format!("body too large: at least {} bytes, limit {}", big_body.len(), rusting_strata::serve::MAX_BODY)), "{body:?}");
    }));
    let _ = p.kill();
    let _ = p.wait();
    let stderr = std::fs::read_to_string(&log_path).unwrap_or_default();
    let _ = std::fs::remove_dir_all(&dir);
    r.unwrap();
    assert!(stderr.contains(&expected_msg), "server log missing size/limit ({expected_msg:?}):\n{stderr}");

    // With `--max-body 10`, the same 9 MiB body is accepted past read_request (reaches 503 no model loaded).
    let dir2 = std::env::temp_dir().join(format!("strata-serve-max-body-raised-{}", std::process::id()));
    std::fs::create_dir_all(&dir2).unwrap();
    let addr2 = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut p2 = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
        .args(["serve", "--addr", &addr2, "--max-body", "10", "--models-dir"]).arg(&dir2)
        .stderr(std::process::Stdio::null()).spawn().unwrap();
    let r2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        wait_up(&addr2);
        let raw = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr2}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{big_body}",
            big_body.len()
        );
        let (status, _, body) = send_raw(&addr2, raw.as_bytes());
        assert!(status.contains("503"), "9 MiB body should pass --max-body 10: {status} {body}");
        assert!(body.contains("no model loaded"), "{status} {body}");
    }));
    let _ = p2.kill();
    let _ = p2.wait();
    let _ = std::fs::remove_dir_all(&dir2);
    r2.unwrap();
}

/// Headers that claim an 8 MB body (Content-Length, or a first chunk of 0x7a1200 bytes) and then nothing: the body
/// is read as it arrives, so no read asks the socket for the claimed size (a `read_exact` into a buffer of that size,
/// allocated and zeroed first, did) and the request fails.
#[test]
fn a_body_takes_memory_as_it_arrives() {
    use std::io::Read;
    /// Records the largest buffer it was asked to fill.
    struct Peak(std::io::Cursor<Vec<u8>>, usize);
    impl Read for Peak {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> { self.1 = self.1.max(b.len()); self.0.read(b) }
    }
    let peak = |head: &str| {
        let raw = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{head}");
        let mut r = std::io::BufReader::new(Peak(std::io::Cursor::new(raw.into_bytes()), 0));
        assert!(read_request(&mut r).is_err(), "{head:?}");
        r.get_ref().1
    };
    let peaks = [peak("Content-Length: 8000000\r\n\r\n"), peak("Transfer-Encoding: chunked\r\n\r\n7a1200\r\n")];
    assert!(peaks.iter().all(|&p| p <= 64 << 10), "largest reads: {peaks:?}");
}

/// A body shorter than it claims fails as `read_exact` made it fail: an `io::Error` of kind `UnexpectedEof`, with a
/// `Content-Length` and inside a chunk.
#[test]
fn a_cut_off_body_is_an_unexpected_eof() {
    let kind = |raw: &str| read_request(&mut raw.as_bytes()).err().and_then(|e| e.downcast_ref::<std::io::Error>().map(|e| e.kind()));
    assert_eq!(kind("POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\nabc"), Some(std::io::ErrorKind::UnexpectedEof));
    assert_eq!(kind("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nab"), Some(std::io::ErrorKind::UnexpectedEof));
}

/// A whole request must arrive by its deadline, though each read may wait 30 s for the next byte: one body byte every
/// 100 ms against a deadline of 400 ms fails at the deadline with `TimedOut`, long before the 100 bytes are in. The
/// same request sent at once is read.
#[test]
fn a_request_that_trickles_in_fails_at_its_deadline() {
    use std::{io::Write, time::{Duration, Instant}};
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let head = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 100\r\n\r\n";
    // The body one byte every `gap`; a zero gap sends the whole request in one write.
    let read = |gap: Duration| {
        std::thread::spawn(move || {
            let mut c = std::net::TcpStream::connect(addr).unwrap();
            c.set_nodelay(true).unwrap();
            if gap.is_zero() { c.write_all(&[&head[..], &[b'x'; 100]].concat()).unwrap(); return; }
            c.write_all(head).unwrap();
            // Until the server closes the connection.
            for _ in 0..100 { std::thread::sleep(gap); if c.write_all(b"x").is_err() { break; } }
        });
        let (s, _) = l.accept().unwrap();
        let t = Instant::now();
        let r = read_request(&mut std::io::BufReader::new(Deadline::new(&s, t + Duration::from_millis(400))));
        (r, t.elapsed())
    };
    let (r, took) = read(Duration::from_millis(100));
    let e = r.err().expect("the trickled request was read");
    assert_eq!(e.downcast_ref::<std::io::Error>().map(|e| e.kind()), Some(std::io::ErrorKind::TimedOut), "{e:#}");
    assert!(took < Duration::from_millis(1500), "failed after {took:?}");
    assert_eq!(read(Duration::ZERO).0.unwrap().body, [b'x'; 100]);
}

/// One at a time for the tests that load the whole model on the GPU: two do not fit in 12 GB.
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// `serve --auto-unload 2` frees the model after two idle seconds (`/health` says `unloaded`) and the next chat request
/// loads it again and is answered, with one slot and with two (the two serve loops). Model- and GPU-gated like
/// `serve_parallel_smoke`.
#[test]
fn serve_auto_unload_loads_again_on_a_chat() {
    let Some(model) = std::env::var_os("STRATA_MODEL").filter(|p| std::path::Path::new(p).exists()) else {
        eprintln!("SKIP: no STRATA_MODEL"); return
    };
    if !std::env::var("STRATA_TEST_BACKENDS").is_ok_and(|v| v.split(',').any(|b| b.trim().eq_ignore_ascii_case("cuda"))) {
        eprintln!("SKIP: STRATA_TEST_BACKENDS does not select cuda");
        return
    }
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    use std::io::{Read, Write};
    for parallel in ["1", "2"] {
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut p = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
        .args(["serve", "--model"]).arg(&model)
        .args(["--gpu", "--backend", "cuda", "--ctx", "512", "--auto-unload", "2", "--parallel", parallel, "--addr", &addr])
        .spawn().unwrap();
    let send = |raw: String| -> String {
        let Ok(mut c) = std::net::TcpStream::connect(&addr) else { return String::new() };
        let _ = c.write_all(raw.as_bytes());
        let mut s = String::new();
        let _ = c.read_to_string(&mut s);
        s
    };
    let health = || send(format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"));
    let body = r#"{"messages":[{"role":"user","content":"Reply with one word."}],"max_tokens":4}"#;
    let chat = || send(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
    // Polls `/health` (which must not count as use) until `want` holds, for at most 300 s.
    let mut until = |want: &dyn Fn(&str) -> bool| (0..3000).any(|_| {
        if want(&health()) { return true; }
        assert!(p.try_wait().unwrap().is_none(), "server exited");
        std::thread::sleep(std::time::Duration::from_millis(100));
        false
    });
    let result = (|| -> Result<(String, String), String> {
        if !until(&|h| h.starts_with("HTTP/1.1 200")) { return Err("server did not become healthy".into()) }
        let first = chat();
        if !until(&|h| h.contains("\"unloaded\":true")) { return Err("the model was not unloaded".into()) }
        let second = chat();
        if health().contains("unloaded") { return Err("the model is still unloaded after a chat".into()) }
        Ok((first, second))
    })();
    #[cfg(unix)]
    let _ = std::process::Command::new("kill").args(["-TERM", &p.id().to_string()]).status();
    let _ = p.kill();
    let _ = p.wait();
    let (first, second) = result.unwrap_or_else(|e| panic!("--parallel {parallel}: {e}"));
    for r in [first, second] { assert!(r.contains("200 OK") && r.contains("\"choices\""), "--parallel {parallel}: {r}"); }
    }
}

/// `STRATA_IMAGE_MTP=1` on Qwen4 (#442): on one server, two image requests with the same system prompt and different
/// images, then a text request. The image requests draft with the MTP head, the second image request and the text
/// request reuse the system prompt from the cache, and every greedy reply matches the same request sent to a fresh
/// server. `--fixed-experts`: with the placement learned from replies, two fresh servers can already split at a
/// near-tie. Needs STRATA_QWEN4 (a GGUF with its MTP head), STRATA_QWEN4_MMPROJ and the cuda backend.
#[test]
fn serve_qwen4_image_mtp_keeps_the_cache_and_the_replies() {
    let Some(model) = std::env::var_os("STRATA_QWEN4").filter(|p| std::path::Path::new(p).exists()) else {
        eprintln!("SKIP: no STRATA_QWEN4"); return
    };
    let Some(mmproj) = std::env::var_os("STRATA_QWEN4_MMPROJ").filter(|p| std::path::Path::new(p).exists()) else {
        eprintln!("SKIP: no STRATA_QWEN4_MMPROJ"); return
    };
    if !std::env::var("STRATA_TEST_BACKENDS").is_ok_and(|v| v.split(',').any(|b| b.trim().eq_ignore_ascii_case("cuda"))) {
        eprintln!("SKIP: STRATA_TEST_BACKENDS does not select cuda");
        return
    }
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    use base64::Engine;
    use std::io::{Read, Write};
    let png = |f: &dyn Fn(u32, u32) -> [u8; 3]| -> String {
        let img = image::RgbImage::from_fn(256, 192, |x, y| image::Rgb(f(x, y)));
        let mut bytes = std::io::Cursor::new(Vec::new());
        img.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes.into_inner()))
    };
    let system = "You describe images in one short sentence. Name the main colors.";
    let with_image = |url: String| serde_json::json!({
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "What is this?"}]},
        ],
        "temperature": 0, "max_tokens": 48,
    }).to_string();
    let requests = [
        with_image(png(&|x, y| [(x % 256) as u8, (y % 256) as u8, 90])),
        with_image(png(&|x, y| [200, ((x + y) % 256) as u8, 40])),
        serde_json::json!({
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": "Name three primary colors."}],
            "temperature": 0, "max_tokens": 48,
        }).to_string(),
    ];
    let log = std::env::temp_dir().join(format!("strata-image-mtp-{}.log", std::process::id()));
    // One server per call; `ask` sends the requests in order and returns (reply, cache_n) for each.
    let run = |reqs: &[&String]| -> Result<Vec<(String, u64)>, String> {
        let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
        let mut p = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
            .args(["serve", "--model"]).arg(&model).arg("--mmproj").arg(&mmproj)
            .args(["--gpu", "--backend", "cuda", "--kv", "q8", "--ctx", "8192", "--mtp", "1", "--think", "false",
                "--no-webui", "--fixed-experts", "--addr", &addr])
            .env("STRATA_IMAGE_MTP", "1").env("STRATA_NO_UPDATE_CHECK", "1")
            .stderr(std::fs::File::create(&log).unwrap())
            .spawn().unwrap();
        let result = (|| -> Result<Vec<(String, u64)>, String> {
            let mut up = false;
            for _ in 0..6000 {
                if let Ok(mut c) = std::net::TcpStream::connect(&addr) {
                    let _ = write!(c, "GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
                    let mut s = String::new();
                    let _ = c.read_to_string(&mut s);
                    if s.starts_with("HTTP/1.1 200") { up = true; break; }
                }
                if p.try_wait().unwrap().is_some() { return Err("server exited before it loaded the model".into()) }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            if !up { return Err("server did not become healthy within 600 s".into()) }
            reqs.iter().map(|body| {
                let mut c = std::net::TcpStream::connect(&addr).unwrap();
                c.set_read_timeout(Some(std::time::Duration::from_secs(300))).unwrap();
                write!(c, "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
                let mut s = String::new();
                c.read_to_string(&mut s).unwrap();
                let json = s.split_once("\r\n\r\n").map(|(_, b)| b).ok_or_else(|| format!("no body: {s}"))?;
                let v: serde_json::Value = serde_json::from_str(json).map_err(|e| format!("{e}: {json}"))?;
                let text = v["choices"][0]["message"]["content"].as_str().ok_or_else(|| format!("no reply: {json}"))?;
                Ok((text.to_owned(), v["timings"]["cache_n"].as_u64().unwrap_or(0)))
            }).collect()
        })();
        #[cfg(unix)]
        let _ = std::process::Command::new("kill").args(["-TERM", &p.id().to_string()]).status();
        let _ = p.kill();
        let _ = p.wait();
        result
    };
    let together = run(&requests.iter().collect::<Vec<_>>()).unwrap_or_else(|e| panic!("{e}"));
    let served = std::fs::read_to_string(&log).unwrap_or_default();
    let image_drafts = served.lines().filter(|l| l.contains("done:")).take(2).filter(|l| l.contains("drafts accepted")).count();
    for (i, (text, cached)) in together.iter().enumerate() { eprintln!("request {i}: cache_n {cached}, reply {text:?}"); }
    assert_eq!(image_drafts, 2, "both image requests draft with the MTP head:\n{served}");
    assert_eq!(together[0].1, 0, "the first request starts cold");
    assert!(together[1].1 > 0, "the second image request reuses the system prompt");
    assert!(together[2].1 > 0, "the text request after the images reuses the system prompt");
    for (i, body) in requests.iter().enumerate() {
        let fresh = run(&[body]).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(fresh[0].1, 0, "request {i} on a fresh server starts cold");
        assert_eq!(together[i].0, fresh[0].0, "request {i}: the reply after the cached requests matches a fresh server");
    }
    let _ = std::fs::remove_file(&log);
}

/// A manual admin unload works without `--auto-unload`, waits for model cleanup, and the next chat reloads the same
/// model and alias. Exercise both serving loops; GPU/model-gated like `serve_auto_unload_loads_again_on_a_chat`.
#[test]
fn serve_manual_unload_loads_again_on_a_chat() {
    let Some(model) = std::env::var_os("STRATA_MODEL").filter(|p| std::path::Path::new(p).exists()) else {
        eprintln!("SKIP: no STRATA_MODEL"); return
    };
    if !std::env::var("STRATA_TEST_BACKENDS").is_ok_and(|v| v.split(',').any(|b| b.trim().eq_ignore_ascii_case("cuda"))) {
        eprintln!("SKIP: STRATA_TEST_BACKENDS does not select cuda");
        return
    }
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    use std::io::{Read, Write};
    for parallel in ["1", "2"] {
        let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
        let mut p = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
            .args(["serve", "--model"]).arg(&model)
            .args(["--gpu", "--backend", "cuda", "--ctx", "512", "--parallel", parallel, "--addr", &addr,
                "--api-key", "root-0123456789abcdef", "--alias", "manual-test"])
            .spawn().unwrap();
        let send = |raw: String| -> String {
            let Ok(mut c) = std::net::TcpStream::connect(&addr) else { return String::new() };
            let _ = c.write_all(raw.as_bytes());
            let mut s = String::new();
            let _ = c.read_to_string(&mut s);
            s
        };
        let health = || send(format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"));
        let form_unload = || {
            send(format!("POST /api/unload HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer root-0123456789abcdef\r\nContent-Type: application/x-www-form-urlencoded\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"))
        };
        let malformed_unload = || send(format!("POST /api/unload HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer root-0123456789abcdef\r\nContent-Type: application/json\r\nContent-Length: 4\r\nConnection: close\r\n\r\nnope"));
        let body = r#"{"model":"manual-test","messages":[{"role":"user","content":"Reply with one word."}],"max_tokens":4}"#;
        let chat = || send(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer root-0123456789abcdef\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
        let mut until = |want: &dyn Fn(&str) -> bool| (0..3000).any(|_| {
            if want(&health()) { return true; }
            assert!(p.try_wait().unwrap().is_none(), "server exited");
            std::thread::sleep(std::time::Duration::from_millis(100));
            false
        });
        let result = (|| -> Result<(), String> {
            if !until(&|h| h.starts_with("HTTP/1.1 200")) { return Err("server did not become healthy".into()) }
            let first = chat();
            if !first.contains("200 OK") || !first.contains("\"choices\"") { return Err(format!("first chat failed: {first}")) }
            let bad = malformed_unload();
            if !bad.contains("400 Bad Request") || health().contains("\"unloaded\":true") { return Err(format!("malformed unload changed state: {bad}")) }
            let u = form_unload();
            if !u.contains("200 OK") || !u.contains("\"unloaded\":true") || !u.contains("manual-test") {
                return Err(format!("form unload failed: {u}"));
            }
            let repeat = send(format!("POST /models/unload HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer root-0123456789abcdef\r\nContent-Type: application/json\r\nContent-Length: 17\r\nConnection: close\r\n\r\n{{\"model\":\"other\"}}"));
            if !repeat.contains("200 OK") || !repeat.contains("\"unloaded\":true") || !repeat.contains("manual-test") {
                return Err(format!("repeat unload (llama-server route) failed: {repeat}"));
            }
            if !health().contains("\"unloaded\":true") { return Err("health did not report unloaded".into()) }
            let second = chat();
            if !second.contains("200 OK") || !second.contains("\"choices\"") { return Err(format!("reload chat failed: {second}")) }
            if parallel == "2" {
                // The scheduler must finish active generation before releasing the model, while avoiding an
                // accept-time connection-count check that can reject harmless polling requests.
                let chat_body = r#"{"model":"manual-test","messages":[{"role":"user","content":"Write a long, detailed essay about the history of mathematics. Continue until you reach the token limit."}],"max_tokens":400}"#.to_string();
                let chat_addr = addr.clone();
                let (chat_tx, chat_rx) = std::sync::mpsc::channel();
                std::thread::spawn(move || {
                    let result = (|| -> std::io::Result<String> {
                        let mut c = std::net::TcpStream::connect(&chat_addr)?;
                        c.set_read_timeout(Some(std::time::Duration::from_secs(120)))?;
                        write!(c, "POST /v1/chat/completions HTTP/1.1\r\nHost: {chat_addr}\r\nAuthorization: Bearer root-0123456789abcdef\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{chat_body}", chat_body.len())?;
                        let mut response = String::new();
                        c.read_to_string(&mut response)?;
                        Ok(response)
                    })();
                    let _ = chat_tx.send(result);
                });
                let mut generating = false;
                for _ in 0..500 {
                    let stats = send(format!("GET /api/stats HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer root-0123456789abcdef\r\nConnection: close\r\n\r\n"));
                    generating = stats.split_once("\r\n\r\n").and_then(|(_, b)| serde_json::from_str::<serde_json::Value>(b).ok())
                        .is_some_and(|v| v["busy"].as_u64().unwrap_or(0) > 0);
                    if generating { break; }
                    if chat_rx.try_recv().is_ok() { break; }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                if !generating { return Err("concurrent chat did not enter generation".into()) }
                let unload_addr = addr.clone();
                let (unload_tx, unload_rx) = std::sync::mpsc::channel();
                std::thread::spawn(move || {
                    let result = (|| -> std::io::Result<String> {
                        let mut c = std::net::TcpStream::connect(&unload_addr)?;
                        c.set_read_timeout(Some(std::time::Duration::from_secs(120)))?;
                        c.write_all(format!("POST /api/unload HTTP/1.1\r\nHost: {unload_addr}\r\nAuthorization: Bearer root-0123456789abcdef\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}").as_bytes())?;
                        let mut response = String::new();
                        c.read_to_string(&mut response)?;
                        Ok(response)
                    })();
                    let _ = unload_tx.send(result);
                });
                let early = unload_rx.recv_timeout(std::time::Duration::from_millis(100));
                let (chat, unload) = match early {
                    Ok(unload) => {
                        let stats = send(format!("GET /api/stats HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer root-0123456789abcdef\r\nConnection: close\r\n\r\n"));
                        let busy = stats.split_once("\r\n\r\n").and_then(|(_, b)| serde_json::from_str::<serde_json::Value>(b).ok())
                            .is_some_and(|v| v["busy"].as_u64().unwrap_or(0) > 0);
                        if busy { return Err(format!("unload returned while a chat was still running: {}", unload.unwrap_or_default())); }
                        let chat = chat_rx.recv_timeout(std::time::Duration::from_secs(30)).map_err(|e| format!("chat did not finish: {e}"))?
                            .map_err(|e| format!("concurrent chat failed: {e}"))?;
                        (chat, unload.map_err(|e| format!("unload failed: {e}"))?)
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        let chat = chat_rx.recv_timeout(std::time::Duration::from_secs(120)).map_err(|e| format!("chat did not finish: {e}"))?
                            .map_err(|e| format!("concurrent chat failed: {e}"))?;
                        let unload = unload_rx.recv_timeout(std::time::Duration::from_secs(30)).map_err(|e| format!("unload did not finish after chat: {e}"))?
                            .map_err(|e| format!("unload failed: {e}"))?;
                        (chat, unload)
                    }
                    Err(e) => return Err(format!("unload worker failed: {e}")),
                };
                if !chat.contains("200 OK") || !chat.contains("\"choices\"") { return Err(format!("concurrent chat failed: {chat}")) }
                if !unload.contains("200 OK") || !unload.contains("\"unloaded\":true") || !health().contains("\"unloaded\":true") {
                    return Err(format!("unload did not wait for concurrent generation: {unload}"));
                }
            }
            Ok(())
        })();
        #[cfg(unix)]
        let _ = std::process::Command::new("kill").args(["-TERM", &p.id().to_string()]).status();
        let _ = p.kill();
        let _ = p.wait();
        result.unwrap_or_else(|e| panic!("--parallel {parallel}: {e}"));
    }
}

/// A stream with held text writes an SSE comment once its last write is 15 s old, and nothing before that.
#[test]
fn held_stream_writes_a_comment_after_15_seconds() {
    use rusting_strata::serve::held;
    use std::time::{Duration, Instant};
    let (mut out, mut last) = (Vec::new(), Instant::now());
    assert!(held(&mut out, &mut last) && out.is_empty());
    last = Instant::now().checked_sub(Duration::from_secs(16)).expect("uptime under 16 s");
    assert!(held(&mut out, &mut last));
    assert_eq!(out, b": keep-alive\n\n");
    assert!(held(&mut out, &mut last) && out.len() == 14, "the comment restarts the 15 s");
}

/// A stream whose prompt is still running gets an SSE comment at each interval and nothing after the prompt ends;
/// a request that is not a stream gets nothing.
#[test]
fn a_running_prompt_keeps_the_stream_alive() {
    use rusting_strata::serve::alive_every;
    use std::io::Read;
    use std::time::Duration;
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let mut peer = std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap();
    let (c, _) = l.accept().unwrap();
    let work = || { std::thread::sleep(Duration::from_millis(330)); 7 };
    assert_eq!(alive_every(&c, None, work), 7);
    assert_eq!(alive_every(&c, Some(Duration::from_millis(100)), work), 7);
    std::thread::sleep(Duration::from_millis(250));
    drop(c);
    let mut got = String::new();
    peer.read_to_string(&mut got).unwrap();
    assert_eq!(got, ": keep-alive\n\n".repeat(3));
}

/// An image the server cannot use is answered with a 400 that names the reason, not a dropped connection: a model
/// served with `--mmproj none` gets an image in a chat request and in `/v1/messages/count_tokens`. Model-gated like
/// `serve_parallel_smoke`, but on the CPU: the request fails before the model runs.
#[test]
fn serve_answers_an_image_it_cannot_use_with_a_400() {
    let Some(model) = std::env::var_os("STRATA_MODEL").filter(|p| std::path::Path::new(p).exists()) else {
        eprintln!("SKIP: no STRATA_MODEL"); return
    };
    use std::io::{Read, Write};
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let mut p = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
        .args(["serve", "--model"]).arg(&model)
        .args(["--mmproj", "none", "--ctx", "512", "--addr", &addr])
        .spawn().unwrap();
    // The whole reply; empty when the server closes the connection without one.
    let send = |raw: String| -> String {
        let Ok(mut c) = std::net::TcpStream::connect(&addr) else { return String::new() };
        let _ = c.write_all(raw.as_bytes());
        let mut s = String::new();
        let _ = c.read_to_string(&mut s);
        s
    };
    let result = (|| -> Result<(), String> {
        // The listener opens before the model is loaded: wait until `/health` answers 200.
        for i in 0.. {
            if send(format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")).starts_with("HTTP/1.1 200") { break; }
            if i == 3000 || p.try_wait().unwrap().is_some() { return Err("server exited, or not healthy within 300 s".into()) }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        // A 1x1 PNG, as an OpenAI `image_url` part and as an Anthropic `image` block.
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
        let chat = serde_json::json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{png}")}}]}], "max_tokens": 4});
        let count = serde_json::json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "What is this?"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}}]}]});
        // A video part gets the same answer: the missing projector, not the video.
        let video = serde_json::json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "What happens?"},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}]}], "max_tokens": 4});
        for (path, body) in [("/v1/chat/completions", chat), ("/v1/chat/completions", video), ("/v1/messages/count_tokens", count)] {
            let body = body.to_string();
            let r = send(format!("POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
            if !r.starts_with("HTTP/1.1 400") || !r.contains("--mmproj") { return Err(format!("{path}: {r:?}")) }
        }
        Ok(())
    })();
    #[cfg(unix)]
    let _ = std::process::Command::new("kill").args(["-TERM", &p.id().to_string()]).status();
    let _ = p.kill();
    let _ = p.wait();
    result.unwrap_or_else(|e| panic!("{e}"));
}

/// `POST /v1/vram`'s body: MiB to bytes, null or no key for the margin each device loaded with, anything else refused.
#[test]
fn parses_vram_reserve() {
    use rusting_strata::serve::vram_reserve_request as req;
    assert_eq!(req(br#"{"reserve_mib": 4096}"#).unwrap(), Some(4096 << 20));
    assert_eq!(req(br#"{"reserve_mib": 0}"#).unwrap(), Some(0));
    assert_eq!(req(br#"{"reserve_mib": null}"#).unwrap(), None);
    assert_eq!(req(b"{}").unwrap(), None);
    assert_eq!(req(br#"{"reserve_mib": 18446744073709551615}"#).unwrap(), Some(usize::MAX));
    for bad in [&br#"{"reserve_mib": -1}"#[..], br#"{"reserve_mib": 1.5}"#, br#"{"reserve_mib": "8000"}"#, br#"{"reserve_mib": true}"#, b"", b"not json"] {
        assert!(req(bad).is_err(), "{}", String::from_utf8_lossy(bad));
    }
}

/// `serve --router`: aliases of one file each keep their settings, while the folder copy stays hidden.
/// `/api/load` validates against the selected section without registering a rejected `path`.
#[test]
fn serve_router_dedup_per_model_image_and_load_validation() {
    use std::io::{Read, Write};
    let dir = std::env::temp_dir().join(format!("strata-serve-router-{}", std::process::id()));
    let cfg = dir.join("cfg");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&cfg).unwrap();
    for f in ["a.gguf", "b.gguf", "c.gguf", "chat+v2 small.gguf", "chat+v2%20small.gguf", "模型.gguf"] {
        std::fs::write(dir.join(f), b"GGUFjunk").unwrap();
    }

    let cache = dir.join("rusting_strata");
    std::fs::create_dir_all(&cache).unwrap();
    std::fs::write(cache.join("strata-a-vulkan-dev0-1.json"), "{}").unwrap();
    let router = cfg.join("router.toml");
    std::fs::write(&router, format!(
        "[vision]\nmodel = '../a.gguf'\nmmproj = '{}'\ndevice = 0\n\n[text]\nmodel = '../cfg/../a.gguf'\nmmproj = 'none'\ndevice = [0, 1]\n\n[big]\nmodel = '../b.gguf'\nmmproj = 'none'\ndevice = [0, 1]\n",
        dir.join("mmproj-fake.gguf").display()
    )).unwrap();
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().to_string();
    let key = "root-0123456789abcdef";
    let mut p = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
        .env("XDG_CACHE_HOME", &dir)
        .args(["serve", "--router"]).arg(&router)
        .args(["--addr", &addr, "--api-key", key, "--models-dir"]).arg(&dir)
        .arg("--mcp").arg(dir.join("mcp.json"))
        .stderr(std::process::Stdio::null()).spawn().unwrap();
    let req = |method: &str, path: &str, body: &str| -> (String, serde_json::Value) {
        let mut c = (0..100).find_map(|_| std::net::TcpStream::connect(&addr).ok().or_else(|| { std::thread::sleep(std::time::Duration::from_millis(50)); None }))
            .expect("server up");
        write!(c, "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut s = String::new();
        c.read_to_string(&mut s).unwrap();
        let (head, body) = s.split_once("\r\n\r\n").unwrap_or((&s, ""));
        (head.lines().next().unwrap_or_default().to_string(), serde_json::from_str(body).unwrap_or_default())
    };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (st, v) = req("GET", "/api/models", "");
        assert!(st.contains("200"), "{st} {v}");
        let models = v["models"].as_array().unwrap();
        assert_eq!(models[0]["calibrations"], serde_json::json!([]));
        assert_eq!(models[1]["calibrations"], serde_json::json!(["vulkan"]));
        let got: Vec<(&str, bool)> = models.iter()
            .filter(|m| matches!(m["id"].as_str(), Some("vision" | "text" | "big" | "a.gguf" | "b.gguf" | "c.gguf")))
            .map(|m| (m["id"].as_str().unwrap(), m["image"].as_bool().unwrap()))
            .collect();
        assert_eq!(got, [("vision", true), ("text", false), ("big", false), ("c.gguf", false)], "routed files deduplicated with per-model image flag");

        let (_, list) = req("GET", "/v1/models", "");
        let ids: Vec<_> = list["data"].as_array().unwrap().iter().filter_map(|m| m["id"].as_str()).collect();
        assert!(ids.starts_with(&["vision", "text", "big"]), "{ids:?}");
        // Decode each listed ID exactly once. A plus in the path is literal.
        for (id, path) in [
            ("chat+v2 small", "chat+v2%20small"),
            ("chat+v2%20small", "chat+v2%2520small"),
            ("模型", "%E6%A8%A1%E5%9E%8B"),
        ] {
            assert!(ids.contains(&id), "{ids:?}");
            let (st, model) = req("GET", &format!("/v1/models/{path}?x=1"), "");
            assert!(st.contains("200") && model["id"] == id, "{st} {model}");
        }
        assert!(req("GET", "/v1/models/no%20such%20model", "").0.contains("404"));

        // Same GGUF as vision, but this section accepts two margins and gets as far as opening the file.
        let (st, v) = req("POST", "/api/load", r#"{"model":"text","options":{"vram_margin":"512,256"}}"#);
        assert!(st.contains("500"), "expected text to use its own two-device engine, got {st} {v}");

        // Loading `big` (`device = [0, 1]`) with a 2-device `vram_margin` must validate against `big`'s engine
        // (proceeding to the GGUF open -> 500, not 400 for 1 device).
        let (st, v) = req("POST", "/api/load", r#"{"model":"big","options":{"vram_margin":"512,256"}}"#);
        assert!(st.contains("500"), "expected big load validation to pass and fail opening dummy GGUF, got {st} {v}");

        // Loading `vision` (`device = 0`) with a 2-device `vram_margin` must be rejected up front as 400.
        let (st, v) = req("POST", "/api/load", r#"{"model":"vision","options":{"vram_margin":"512,256"}}"#);
        assert!(st.contains("400"), "expected 400 for 2-device margin on 1-device vision section, got {st} {v}");

        // Loading a routed file by its absolute `path` must still resolve to its routed section for validation and dedup.
        let body = serde_json::json!({"path": dir.join("a.gguf"), "options": {"vram_margin": "512,256"}}).to_string();
        let (st, v) = req("POST", "/api/load", &body);
        assert!(st.contains("400"), "expected 400 for 2-device margin via absolute path to 1-device vision, got {st} {v}");
        let body = serde_json::json!({"path": dir.join("b.gguf"), "options": {"vram_margin": "512,256"}}).to_string();
        let (st, v) = req("POST", "/api/load", &body);
        assert!(st.contains("500"), "expected path load of 2-device big to pass validation and hit dummy GGUF open, got {st} {v}");

        // A rejected `options` payload alongside `path` must not register `path` in `/api/models`.
        let far = std::env::temp_dir().join(format!("strata-serve-router-far-{}.gguf", std::process::id()));
        std::fs::write(&far, b"GGUFjunk").unwrap();
        let body = serde_json::json!({"path": far, "options": {"vram_margin": "512,256"}}).to_string();
        let (st, v) = req("POST", "/api/load", &body);
        assert!(st.contains("400"), "{st} {v}");
        let (_, m) = req("GET", "/api/models", "");
        assert!(!m["models"].as_array().unwrap().iter().any(|x| x["id"].as_str() == far.to_str()), "rejected load must not register path");
        let (st, h) = req("GET", "/health", "");
        assert!(st.contains("503") && h["status"] == "no model", "server must remain healthy: {st} {h}");
        let _ = std::fs::remove_file(&far);
    }));
    let _ = p.kill();
    let _ = p.wait();
    let _ = std::fs::remove_dir_all(&dir);
    r.unwrap();
}

/// A chat naming a router section must load its file even if an earlier section uses that name as a file stem.
#[test]
fn serve_router_section_name_beats_filename() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::time::Duration;

    let dir = std::env::temp_dir().join(format!("strata-router-chat-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let router = dir.join("router.toml");
    let legacy = "[legacy]\nmodel = 'fast.gguf'\n";
    let fast = "[fast]\nmodel = 'new.gguf'\n";
    for config in [[fast, legacy], [legacy, fast]] {
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["fast.gguf", "new.gguf"] { std::fs::write(dir.join(f), b"GGUFjunk").unwrap(); }
        std::fs::write(&router, config.concat()).unwrap();
        let addr = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let key = "root-0123456789abcdef";
        let mut p = std::process::Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
            .args(["serve", "--router"]).arg(&router).args(["--addr", &addr.to_string(), "--api-key", key, "--models-dir"]).arg(&dir)
            .stderr(std::process::Stdio::null()).spawn().unwrap();
        let result = std::panic::catch_unwind(|| {
            let mut c = (0..100).find_map(|_| TcpStream::connect_timeout(&addr, Duration::from_millis(100)).ok()
                .or_else(|| { std::thread::sleep(Duration::from_millis(50)); None })).expect("server up");
            c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
            c.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
            let body = r#"{"model":"fast","messages":[{"role":"user","content":"Hello"}],"max_tokens":1}"#;
            write!(c, "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let mut s = String::new();
            c.read_to_string(&mut s).unwrap();
            // Both dummy files fail to load. The error identifies which one the server tried.
            let (head, body) = s.split_once("\r\n\r\n").unwrap();
            let v: serde_json::Value = serde_json::from_str(body).unwrap();
            assert!(head.starts_with("HTTP/1.1 503 ") && v["error"]["message"].as_str().is_some_and(|m| m.starts_with("loading new:")), "{config:?}: {s}");
        });
        let _ = p.kill();
        let _ = p.wait();
        let _ = std::fs::remove_dir_all(&dir);
        result.unwrap();
    }
}

/// RFC 9110 media types are ASCII case-insensitive and exact (not prefix matches).
#[test]
fn content_type_matches_exact_media_type_case_insensitively() {
    let parse = |ct: &str| {
        let raw = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: {ct}\r\nContent-Length: 2\r\n\r\n{{}}");
        read_request(&mut raw.as_bytes()).unwrap()
    };
    for ct in ["application/json", "Application/JSON", "APPLICATION/JSON; charset=utf-8", "application/json ; charset=UTF-8"] {
        let r = parse(ct);
        assert!(r.json && !r.form, "{ct}: json={} form={}", r.json, r.form);
    }
    for ct in ["application/json-patch+json", "application/jsonl", "text/plain"] {
        let r = parse(ct);
        assert!(!r.json && !r.form, "{ct}: json={} form={}", r.json, r.form);
    }
    let form = parse("Application/X-WWW-Form-Urlencoded; charset=UTF-8");
    assert!(!form.json && form.form);
}

/// Sampling parameters must stay finite and inside their documented range after casting to `f32`.
#[test]
fn chat_request_rejects_f32_overflow_underflow_and_endpoint_rounding() {
    let mk = |extra: &str| format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],{extra}}}"#);
    for extra in [
        r#""temperature": 1e39"#,
        r#""think_temperature": 1e39"#,
        r#""answer_temperature": 1e39"#,
        r#""top_p": 1e-50"#,
        r#""repeat_penalty": 1e-50"#,
        r#""dry_base": 1.00000001"#,
        // A value outside the request range must not round back into it.
        r#""top_p": 1.00000001"#,
        r#""repeat_penalty": 5.00000001"#,
        r#""temperature": -1e-50"#,
    ] {
        assert!(chat_request(mk(extra).as_bytes()).is_err(), "{extra} should be rejected");
    }
    let ok = chat_request(mk(r#""temperature": 0.0, "top_p": 1.0, "repeat_penalty": 5.0, "dry_base": 1.0001"#).as_bytes()).unwrap();
    assert_eq!(ok.temperature, Some(0.0));
    assert_eq!(ok.top_p, Some(1.0));
    assert_eq!(ok.repeat_penalty, Some(5.0));
    assert!(ok.dry_base.unwrap() > 1.0);
}

/// Inline `GET /slots` at `--parallel 1` distinguishes unloaded/loading/asleep (503), loaded CPU/own backend without
/// slot state (501), and loaded GPU slots (200 with live `is_processing` and customer-key filtering).
#[test]
fn inline_slots_reply_matches_model_state_and_owner_filter() {
    use rusting_strata::serve::{SlotSnapshot, Stats, inline_slots_reply};
    let admin = Who { name: "admin".into(), id: 0, admin: true };
    let owner7 = Who { name: "k7".into(), id: 7, admin: false };
    let owner9 = Who { name: "k9".into(), id: 9, admin: false };

    let (st, v) = inline_slots_reply(&Stats::default(), Some(&admin));
    assert_eq!(st, "503 Service Unavailable");
    assert_eq!(v["error"]["message"], "no model loaded");

    let mut loading = Stats::default();
    loading.unload(Some("m".into()));
    assert_eq!(inline_slots_reply(&loading, Some(&admin)).0, "503 Service Unavailable");

    let mut asleep = Stats::default();
    asleep.model = Some("m".into());
    asleep.unloaded = true;
    assert_eq!(inline_slots_reply(&asleep, Some(&admin)).0, "503 Service Unavailable");

    let mut cpu = Stats::default();
    cpu.model = Some("m".into());
    let (st, v) = inline_slots_reply(&cpu, Some(&admin));
    assert_eq!(st, "501 Not Implemented");
    assert_eq!(v["error"]["type"], "not_supported_error");

    let mut gpu = Stats::default();
    gpu.model = Some("m".into());
    gpu.busy = 1;
    gpu.slot_list = vec![SlotSnapshot {
        id: 0, n_ctx: 4096, is_processing: false, n_ctx_processed: 42,
        n_prompt_tokens: 0, n_prompt_tokens_processed: 0, n_cache_tokens: 42, owner: 7, search_start: 0, n_evaluated_tokens: 0,
    }];
    gpu.slot_list[0].begin(7, 512);
    gpu.slot_list[0].advance(128);
    gpu.slot_list[0].advance(64);
    let (st, v) = inline_slots_reply(&gpu, Some(&admin));
    assert_eq!(v["slots"][0]["n_prompt_tokens"], 512);
    assert_eq!(v["slots"][0]["n_prompt_tokens_processed"], 128);
    assert_eq!(v["slots"][0]["n_ctx_processed"], 128);
    assert_eq!(st, "200 OK");
    assert_eq!(v["n_slots"], 1);
    assert_eq!(v["slots"][0]["is_processing"], true);
    assert_eq!(v["slots"][0]["n_cache_tokens"], 42);

    let (st, v) = inline_slots_reply(&gpu, Some(&owner7));
    assert_eq!(st, "200 OK");
    assert_eq!(v["slots"].as_array().unwrap().len(), 1);

    let (st, v) = inline_slots_reply(&gpu, Some(&owner9));
    assert_eq!(st, "200 OK");
    assert!(v["slots"].as_array().unwrap().is_empty());

    let mut second = gpu.slot_list[0].clone();
    second.id = 1;
    second.begin(9, 25);
    second.advance(1024);
    gpu.slot_list.push(second);
    let (_, v) = inline_slots_reply(&gpu, Some(&owner9));
    assert_eq!(v["slots"].as_array().unwrap().len(), 1);
    assert_eq!(v["slots"][0]["n_cache_tokens"], 0);
    assert_eq!(v["slots"][0]["n_prompt_tokens_processed"], 25);
    let (_, v) = inline_slots_reply(&gpu, Some(&owner7));
    assert_eq!(v["slots"][0]["n_prompt_tokens_processed"], 128);
}

// A one-layer CPU Qwen3 model that emits A on every step, with no external weights.
fn write_tiny_qwen3(path: &std::path::Path) {
    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }
    let tokens: Vec<String> = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"].into_iter().map(str::to_owned)
        .chain((b'!'..=b'~').map(|b| char::from(b).to_string()))
        .chain(["\u{120}".into(), "\u{10a}".into()]).collect(); // byte-level space and newline
    let mut kv = Vec::new();
    for (key, value) in [("general.architecture", "qwen3"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "qwen2")] {
        string(&mut kv, key);
        kv.extend(8u32.to_le_bytes());
        string(&mut kv, value);
    }
    for (key, value) in [("tokenizer.ggml.eos_token_id", 1u32), ("qwen3.block_count", 1), ("qwen3.embedding_length", 64),
        ("qwen3.feed_forward_length", 64), ("qwen3.attention.head_count", 1), ("qwen3.attention.head_count_kv", 1), ("qwen3.context_length", 4096)] {
        string(&mut kv, key);
        kv.extend(4u32.to_le_bytes());
        kv.extend(value.to_le_bytes());
    }
    string(&mut kv, "qwen3.attention.layer_norm_rms_epsilon");
    kv.extend(6u32.to_le_bytes());
    kv.extend(1e-5f32.to_le_bytes());
    for (key, ty, len) in [("tokens", 8u32, tokens.len()), ("token_type", 4, tokens.len()), ("merges", 8, 0)] {
        string(&mut kv, &format!("tokenizer.ggml.{key}"));
        kv.extend(9u32.to_le_bytes()); kv.extend(ty.to_le_bytes()); kv.extend((len as u64).to_le_bytes());
        for (i, token) in tokens.iter().take(len).enumerate() {
            if ty == 8 { string(&mut kv, token); } else { kv.extend((if i < 4 { 3u32 } else { 1 }).to_le_bytes()); }
        }
    }
    let tensors = [("token_embd", tokens.len()), ("output_norm", 0), ("output", tokens.len()), ("blk.0.attn_norm", 0),
        ("blk.0.ffn_norm", 0), ("blk.0.attn_q_norm", 0), ("blk.0.attn_k_norm", 0), ("blk.0.attn_q", 64), ("blk.0.attn_k", 64),
        ("blk.0.attn_v", 64), ("blk.0.attn_output", 64), ("blk.0.ffn_up", 64), ("blk.0.ffn_gate", 64), ("blk.0.ffn_down", 64)];
    let mut header = b"GGUF".to_vec();
    header.extend(3u32.to_le_bytes());
    header.extend((tensors.len() as u64).to_le_bytes());
    header.extend(14u64.to_le_bytes());
    header.extend(kv);
    let mut data = Vec::new();
    let a = tokens.iter().position(|t| t == "A").unwrap();
    for (name, rows) in tensors {
        string(&mut header, &format!("{name}.weight"));
        header.extend((if rows == 0 { 1u32 } else { 2 }).to_le_bytes()); header.extend(64u64.to_le_bytes());
        if rows != 0 { header.extend((rows as u64).to_le_bytes()); }
        header.extend(0u32.to_le_bytes()); header.extend((data.len() as u64).to_le_bytes());
        for i in 0..64 * rows.max(1) {
            let v = if name == "output" && i == 64 * a { 12.0f32 } else if rows == 0 || name == "token_embd" { 1.0 } else { 0.0 };
            data.extend(v.to_le_bytes());
        }
    }
    header.resize(header.len().next_multiple_of(32), 0);
    header.extend(data);
    std::fs::write(path, header).unwrap();
}

fn with_tiny_server(test: impl FnOnce(&dyn Fn(&str, &str, &str) -> String)) {
    use serde_json::Value;
    use std::{fs, io::{self, ErrorKind, Read, Write}, net::{SocketAddr, TcpListener, TcpStream}, path::PathBuf,
        process::{Child, Command, Stdio}, time::{Duration, Instant, SystemTime, UNIX_EPOCH}};

    struct TestDir(PathBuf);
    impl TestDir {
        fn new() -> Self {
            let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            for n in 0..100 {
                let path = std::env::temp_dir().join(format!("strata-messages-{}-{now}-{n}", std::process::id()));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!("create {}: {e}", path.display()),
                }
            }
            panic!("could not allocate a test directory");
        }
    }
    impl Drop for TestDir {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }
    struct TestChild(Child);
    impl Drop for TestChild {
        fn drop(&mut self) { let _ = self.0.kill(); let _ = self.0.wait(); }
    }

    fn request(addr: SocketAddr, method: &str, path: &str, body: &str, timeout: Duration) -> io::Result<String> {
        let mut c = TcpStream::connect_timeout(&addr, timeout)?;
        c.set_read_timeout(Some(timeout))?;
        c.set_write_timeout(Some(timeout))?;
        write!(c, "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len())?;
        let mut reply = String::new();
        c.read_to_string(&mut reply)?;
        Ok(reply)
    }

    let dir = TestDir::new();
    write_tiny_qwen3(&dir.0.join("test.gguf"));
    let log = dir.0.join("server.log");
    let server_log = || fs::read_to_string(&log).unwrap_or_default();
    let (addr, _child) = (1..=3).find_map(|attempt| {
        let addr = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let mut child = TestChild(Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
            .args(["serve", "--model", "test.gguf", "--models-dir", ".", "--addr", &addr.to_string(), "--ctx", "4096", "--threads", "2"])
            .current_dir(&dir.0).env("XDG_DATA_HOME", &dir.0).env("XDG_CACHE_HOME", &dir.0).env("RAYON_NUM_THREADS", "2")
            .env_remove("STRATA_API_KEY").env("NO_COLOR", "1").stdout(Stdio::null())
            .stderr(fs::File::create(&log).unwrap()).spawn().unwrap());
        let until = Instant::now() + Duration::from_secs(15);
        while Instant::now() < until {
            if let Some(status) = child.0.try_wait().unwrap() {
                assert!(attempt < 3, "test server exited with {status}:\n{}", server_log());
                return None;
            }
            if let Ok(reply) = request(addr, "GET", "/health", "", Duration::from_millis(250))
                && let Some((head, body)) = reply.split_once("\r\n\r\n")
                && head.starts_with("HTTP/1.1 200 ")
                && let Ok(v) = serde_json::from_str::<Value>(body)
                && v["service"] == "rustingstrata" && v["model"] == "test"
                && child.0.try_wait().unwrap().is_none()
            { return Some((addr, child)); }
            std::thread::sleep(Duration::from_millis(50));
        }
        drop(child);
        panic!("test server on {addr} did not become healthy:\n{}", server_log());
    }).unwrap();

    let send = |method: &str, path: &str, body: &str| {
        let reply = request(addr, method, path, body, Duration::from_secs(15))
            .unwrap_or_else(|e| panic!("{path}: {e}\n{}", server_log()));
        let (head, body) = reply.split_once("\r\n\r\n").unwrap_or_else(|| panic!("{path}: {reply:?}"));
        assert!(head.starts_with("HTTP/1.1 200 "), "{path}: {}\n{body}", head.lines().next().unwrap_or_default());
        body.to_owned()
    };
    test(&send);
}

#[test]
fn serve_models_lists_reasoning_efforts_for_loaded_model() {
    use serde_json::{Value, json};

    with_tiny_server(|send| {
        let body = send("GET", "/v1/models", "");
        let list: Value = serde_json::from_str(&body).unwrap_or_else(|e| panic!("/v1/models: {e}\n{body}"));
        let model = list["data"].as_array().unwrap().iter()
            .find(|m| m["id"] == "test").expect("loaded test model");
        // llama-swap reads the top-level field. Keep the existing metadata in sync.
        assert_eq!(model["reasoning_efforts"], json!(["none", "high"]));
        assert_eq!(model["meta"]["reasoning_effort"], model["reasoning_efforts"]);
    });
}

#[test]
fn serve_messages_count_tokens_matches_assistant_prefill() {
    use serde_json::{Value, json};

    with_tiny_server(|send| {
        let post_json = |path, q: &Value| -> Value {
            let body = send("POST", path, &q.to_string());
            serde_json::from_str(&body).unwrap_or_else(|e| panic!("{path}: {e}\n{body}"))
        };
        let user = json!({"role":"user","content":"Count to five."});
        let prefill = json!({"role":"assistant","content":"One, two,"});
        let check = |case, messages: Vec<Value>| {
            let q = json!({"model":"test","max_tokens":1,"thinking":{"type":"disabled"},"messages":messages});
            let count = post_json("/v1/messages/count_tokens", &q);
            let generated = post_json("/v1/messages", &q);
            let usage = &generated["usage"];
            let used: u64 = ["input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"].into_iter()
                .map(|key| usage[key].as_u64().unwrap_or_else(|| panic!("{case}: invalid usage.{key}: {usage}"))).sum();
            assert!(used > 0, "{case}: {usage}");
            let counted = count["input_tokens"].as_u64().expect("count_tokens input_tokens");
            assert_eq!(counted, used, "{case}: {count}; usage: {usage}");
            used
        };
        let used_user = check("user-last", vec![user.clone()]);
        let used_prefill = check("assistant prefill", vec![user, prefill]);
        assert!(used_prefill > used_user, "user-last: {used_user}; assistant prefill: {used_prefill}");
    });
}

#[test]
fn serve_messages_reports_matched_stop_sequence() {
    use serde_json::{Value, json};

    with_tiny_server(|send| {
        let mut q = json!({"model":"test","max_tokens":4,"thinking":{"type":"disabled"},"stream":false,
            "stop_sequences":["NEXT","AA"],"messages":[{"role":"user","content":"Write A"}]});
        for stream in [false, true] {
            q["stream"] = json!(stream);
            let body = send("POST", "/v1/messages", &q.to_string());
            let end: Value = if stream {
                let mut events = body.lines().filter_map(|line| line.strip_prefix("data: "))
                    .map(|data| serde_json::from_str::<Value>(data).unwrap());
                let start = events.next().expect("missing message_start");
                assert_eq!(start["type"], "message_start");
                assert_eq!(start["message"].get("stop_reason"), Some(&Value::Null));
                assert_eq!(start["message"].get("stop_sequence"), Some(&Value::Null));
                let events: Vec<_> = events.collect();
                for event in &events {
                    if event["delta"]["type"] == "text_delta" { assert_eq!(event["delta"]["text"], ""); }
                }
                events.iter().find(|event| event["type"] == "message_delta").expect("missing message_delta")["delta"].clone()
            } else {
                let reply: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(reply["content"], json!([]));
                reply
            };
            assert_eq!(end["stop_reason"], "stop_sequence", "stream={stream}");
            assert_eq!(end["stop_sequence"], "AA", "stream={stream}");
        }

        q["stream"] = json!(false);
        q["max_tokens"] = json!(1);
        let end: Value = serde_json::from_str(&send("POST", "/v1/messages", &q.to_string())).unwrap();
        assert_eq!(end["stop_reason"], "max_tokens");
        assert_eq!(end.get("stop_sequence"), Some(&Value::Null));
        assert_eq!(end["content"][0]["text"], "A");
    });
}

#[cfg(feature = "cvec")]
#[test]
fn chat_request_and_messages_body_parse_cvec() {
    let base = |extra: &str| format!(r#"{{"messages": [{{"role": "user", "content": "hi"}}]{extra}}}"#);

    assert_eq!(chat_request(base("").as_bytes()).unwrap().cvec, None);
    assert_eq!(chat_request(base(r#", "cvec": true"#).as_bytes()).unwrap().cvec, Some(true));
    assert_eq!(chat_request(base(r#", "cvec": false"#).as_bytes()).unwrap().cvec, Some(false));
    assert_eq!(
        chat_request(base(r#", "chat_template_kwargs": {"cvec": false}"#).as_bytes()).unwrap().cvec,
        Some(false)
    );
    // Top-level `cvec` takes precedence over `chat_template_kwargs.cvec`.
    assert_eq!(
        chat_request(base(r#", "cvec": true, "chat_template_kwargs": {"cvec": false}"#).as_bytes()).unwrap().cvec,
        Some(true)
    );
    // Removed legacy alias is ignored.
    assert_eq!(
        chat_request(base(r#", "experimental_speed_projection": true"#).as_bytes()).unwrap().cvec,
        None
    );

    // Anthropic `/v1/messages` conversion forwards `cvec` cleanly.
    for val in [false, true] {
        let mbody = format!(r#"{{"messages": [{{"role": "user", "content": "hi"}}], "max_tokens": 8, "cvec": {val}}}"#);
        let converted = messages_body(mbody.as_bytes()).unwrap();
        let req = chat_request(&converted).unwrap();
        assert_eq!(req.cvec, Some(val));
    }
    let legacy = r#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "experimental_speed_projection": true}"#;
    let converted = messages_body(legacy.as_bytes()).unwrap();
    assert_eq!(chat_request(&converted).unwrap().cvec, None);
}

#[cfg(feature = "cvec")]
#[test]
fn serve_cvec_toggles_between_requests_with_same_prompt() {
    use serde_json::{Value, json};
    use std::{fs, io::{self, ErrorKind, Read, Write}, net::{SocketAddr, TcpListener, TcpStream}, path::PathBuf,
        process::{Child, Command, Stdio}, time::{Duration, Instant, SystemTime, UNIX_EPOCH}};

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    fn write_tiny_qwen3_2layer(path: &std::path::Path) {
        let tokens: Vec<String> = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"].into_iter().map(str::to_owned)
            .chain((b'!'..=b'~').map(|b| char::from(b).to_string()))
            .chain(["\u{120}".into(), "\u{10a}".into()]).collect();
        let mut kv = Vec::new();
        for (key, value) in [("general.architecture", "qwen3"), ("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "qwen2")] {
            push_str(&mut kv, key);
            kv.extend(8u32.to_le_bytes());
            push_str(&mut kv, value);
        }
        for (key, value) in [("tokenizer.ggml.eos_token_id", 1u32), ("qwen3.block_count", 2), ("qwen3.embedding_length", 64),
            ("qwen3.feed_forward_length", 64), ("qwen3.attention.head_count", 1), ("qwen3.attention.head_count_kv", 1), ("qwen3.context_length", 4096)] {
            push_str(&mut kv, key);
            kv.extend(4u32.to_le_bytes());
            kv.extend(value.to_le_bytes());
        }
        push_str(&mut kv, "qwen3.attention.layer_norm_rms_epsilon");
        kv.extend(6u32.to_le_bytes());
        kv.extend(1e-5f32.to_le_bytes());
        for (key, ty, len) in [("tokens", 8u32, tokens.len()), ("token_type", 4, tokens.len()), ("merges", 8, 0)] {
            push_str(&mut kv, &format!("tokenizer.ggml.{key}"));
            kv.extend(9u32.to_le_bytes()); kv.extend(ty.to_le_bytes()); kv.extend((len as u64).to_le_bytes());
            for (i, token) in tokens.iter().take(len).enumerate() {
                if ty == 8 { push_str(&mut kv, token); } else { kv.extend((if i < 4 { 3u32 } else { 1 }).to_le_bytes()); }
            }
        }
        let mut tensors = vec![("token_embd".to_string(), tokens.len()), ("output_norm".to_string(), 0), ("output".to_string(), tokens.len())];
        for il in 0..2 {
            for (n, r) in [("attn_norm", 0), ("ffn_norm", 0), ("attn_q_norm", 0), ("attn_k_norm", 0),
                ("attn_q", 64), ("attn_k", 64), ("attn_v", 64), ("attn_output", 64), ("ffn_up", 64), ("ffn_gate", 64), ("ffn_down", 64)] {
                tensors.push((format!("blk.{il}.{n}"), r));
            }
        }
        let mut header = b"GGUF".to_vec();
        header.extend(3u32.to_le_bytes());
        header.extend((tensors.len() as u64).to_le_bytes());
        header.extend(14u64.to_le_bytes());
        header.extend(kv);
        let mut data = Vec::new();
        let a = tokens.iter().position(|t| t == "A").unwrap();
        let b = tokens.iter().position(|t| t == "B").unwrap();
        for (name, rows) in tensors {
            push_str(&mut header, &format!("{name}.weight"));
            header.extend((if rows == 0 { 1u32 } else { 2 }).to_le_bytes()); header.extend(64u64.to_le_bytes());
            if rows != 0 { header.extend((rows as u64).to_le_bytes()); }
            header.extend(0u32.to_le_bytes()); header.extend((data.len() as u64).to_le_bytes());
            for i in 0..64 * rows.max(1) {
                let v = if name == "output" {
                    if i == 64 * a || i == 64 * b + 1 { 1.0f32 } else { 0.0 }
                } else if name == "token_embd" {
                    if i % 64 == 0 { 1.0f32 } else { 0.0 }
                } else if rows == 0 {
                    1.0f32
                } else {
                    0.0f32
                };
                data.extend(v.to_le_bytes());
            }
        }
        header.resize(header.len().next_multiple_of(32), 0);
        header.extend(data);
        fs::write(path, header).unwrap();
    }

    fn write_tiny_cvec(path: &std::path::Path) {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(1u64.to_le_bytes());
        out.extend(2u64.to_le_bytes());
        for (k, v) in [("general.architecture", "controlvector"), ("controlvector.model_hint", "qwen3")] {
            push_str(&mut out, k);
            out.extend(8u32.to_le_bytes());
            push_str(&mut out, v);
        }
        push_str(&mut out, "direction.1");
        out.extend(1u32.to_le_bytes());
        out.extend(64u64.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.resize(out.len().next_multiple_of(32), 0);
        for d in 0..64 {
            let v = if d == 1 { 10.0f32 } else { 0.0f32 };
            out.extend(v.to_le_bytes());
        }
        fs::write(path, out).unwrap();
    }

    struct TestDir(PathBuf);
    impl TestDir {
        fn new() -> Self {
            let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            for n in 0..100 {
                let path = std::env::temp_dir().join(format!("strata-cvec-{}-{now}-{n}", std::process::id()));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!("create {}: {e}", path.display()),
                }
            }
            panic!("could not allocate a test directory");
        }
    }
    impl Drop for TestDir {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }
    struct TestChild(Child);
    impl Drop for TestChild {
        fn drop(&mut self) { let _ = self.0.kill(); let _ = self.0.wait(); }
    }

    fn request(addr: SocketAddr, method: &str, path: &str, body: &str, timeout: Duration) -> io::Result<String> {
        let mut c = TcpStream::connect_timeout(&addr, timeout)?;
        c.set_read_timeout(Some(timeout))?;
        c.set_write_timeout(Some(timeout))?;
        write!(c, "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len())?;
        let mut reply = String::new();
        c.read_to_string(&mut reply)?;
        Ok(reply)
    }

    let dir = TestDir::new();
    write_tiny_qwen3_2layer(&dir.0.join("test.gguf"));
    write_tiny_cvec(&dir.0.join("cvec.gguf"));
    let log = dir.0.join("server.log");
    let server_log = || fs::read_to_string(&log).unwrap_or_default();
    let (addr, _child) = (1..=3).find_map(|attempt| {
        let addr = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let mut child = TestChild(Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
            .args(["serve", "--model", "test.gguf", "--control-vector", "cvec.gguf", "--models-dir", ".", "--addr", &addr.to_string(), "--ctx", "4096", "--threads", "2"])
            .current_dir(&dir.0).env("XDG_DATA_HOME", &dir.0).env("XDG_CACHE_HOME", &dir.0).env("RAYON_NUM_THREADS", "2")
            .env_remove("STRATA_API_KEY").env("NO_COLOR", "1").stdout(Stdio::null())
            .stderr(fs::File::create(&log).unwrap()).spawn().unwrap());
        let until = Instant::now() + Duration::from_secs(15);
        while Instant::now() < until {
            if let Some(status) = child.0.try_wait().unwrap() {
                assert!(attempt < 3, "test server exited with {status}:\n{}", server_log());
                return None;
            }
            if let Ok(reply) = request(addr, "GET", "/health", "", Duration::from_millis(250))
                && let Some((head, body)) = reply.split_once("\r\n\r\n")
                && head.starts_with("HTTP/1.1 200 ")
                && let Ok(v) = serde_json::from_str::<Value>(body)
                && v["service"] == "rustingstrata" && v["model"] == "test"
                && child.0.try_wait().unwrap().is_none()
            { return Some((addr, child)); }
            std::thread::sleep(Duration::from_millis(50));
        }
        drop(child);
        panic!("test server on {addr} did not become healthy:\n{}", server_log());
    }).unwrap();

    let call = |method, path, body: Option<Value>| -> Value {
        let raw = body.map(|b| b.to_string()).unwrap_or_default();
        let reply = request(addr, method, path, &raw, Duration::from_secs(15))
            .unwrap_or_else(|e| panic!("{method} {path}: {e}\n{}", server_log()));
        let (head, body) = reply.split_once("\r\n\r\n").unwrap_or_else(|| panic!("{method} {path}: {reply:?}"));
        assert!(head.starts_with("HTTP/1.1 200 "), "{method} {path}: {}\n{body}", head.lines().next().unwrap_or_default());
        serde_json::from_str(body).unwrap_or_else(|e| panic!("{method} {path}: {e}\n{body}"))
    };

    let ask = |cvec: Option<bool>| -> String {
        let mut q = json!({
            "model": "test",
            "max_tokens": 1,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": "hi"}]
        });
        if let Some(on) = cvec { q["cvec"] = json!(on); }
        let res = call("POST", "/v1/chat/completions", Some(q));
        res["choices"][0]["message"]["content"].as_str().unwrap_or_default().to_string()
    };

    assert_eq!(ask(None), "B", "default cvec=on should steer output to B");
    assert_eq!(ask(Some(false)), "A", "per-request cvec=false on same prompt must yield A");
    assert_eq!(ask(Some(true)), "B", "per-request cvec=true on same prompt must yield B");

    let off = call("POST", "/api/cvec", Some(json!({"enabled": false})));
    assert_eq!(off["loaded"], true);
    assert_eq!(off["enabled"], false);
    let state = call("GET", "/api/cvec", None);
    assert_eq!(state["loaded"], true);
    assert_eq!(state["enabled"], false);
    assert_eq!(ask(None), "A", "server default off should yield A");
    assert_eq!(ask(Some(true)), "B", "per-request override on should yield B");
    assert_eq!(ask(None), "A", "server default must stay off after per-request override");

    let toggled = call("POST", "/api/cvec", Some(json!({"toggle": true})));
    assert_eq!(toggled["enabled"], true);
    assert_eq!(call("GET", "/api/cvec", None)["enabled"], true);
    assert_eq!(ask(None), "B", "server default toggled back on should yield B");
}
