use rusting_strata::mcp::{Hub, Spec, parse};
use serde_json::json;

const ECHO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/mcp_echo.py");

fn python() -> bool { std::process::Command::new("python3").arg("--version").output().is_ok_and(|o| o.status.success()) }

/// A hub over a config file with the fake server and one command that does not exist.
fn hub(name: &str) -> Hub {
    let f = std::env::temp_dir().join(format!("strata-mcp-{name}-{}.json", std::process::id()));
    std::fs::write(&f, json!({"mcpServers": {"echo": {"command": "python3", "args": [ECHO]}, "gone": {"command": "strata-no-such-command"}}}).to_string()).unwrap();
    Hub::new(f)
}

#[test]
fn parses_the_config() {
    let s = parse(r#"{"mcpServers": {"fs": {"command": "npx", "args": ["-y", "x"], "env": {"A": "b"}}, "web": {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer k"}}}}"#).unwrap();
    assert_eq!(s.len(), 2);
    assert!(matches!(&s[0], (n, Spec::Stdio { command, args, env }) if n == "fs" && command == "npx" && args == &["-y", "x"] && env == &[("A".to_string(), "b".to_string())]));
    assert!(matches!(&s[1], (n, Spec::Http { url, headers }) if n == "web" && url == "https://example.com/mcp" && headers.len() == 1));
    assert!(parse("{}").unwrap().is_empty());
    assert!(parse(r#"{"mcpServers": {"x": {}}}"#).is_err(), "neither command nor url");
    assert!(parse(r#"{"mcpServers": {"x": {"url": "file:///etc/passwd"}}}"#).is_err(), "only http and https");
    assert!(parse("not json").is_err());
}

#[test]
fn lists_and_calls_tools() {
    if !python() { eprintln!("skip: no python3"); return; }
    let h = hub("list");
    let v = h.list(false);
    let echo = &v["servers"][0];
    assert_eq!(echo["name"], "echo");
    assert_eq!(echo["error"], json!(null));
    assert_eq!(echo["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect::<Vec<_>>(), ["echo", "fail", "hang"]);
    assert_eq!(echo["tools"][0]["inputSchema"]["required"], json!(["text"]));
    // A server that does not start is listed with its error and does not hide the others.
    assert_eq!(v["servers"][1]["name"], "gone");
    assert!(v["servers"][1]["error"].as_str().unwrap().contains("strata-no-such-command"));
    assert_eq!(v["servers"][1]["tools"], json!([]));

    // Text blocks join; a block that is not text becomes a placeholder.
    assert_eq!(h.call("echo", "echo", json!({"text": "hi"})).unwrap(), json!({"content": "hi\n[image]", "is_error": false}));
    assert_eq!(h.call("echo", "fail", json!({})).unwrap(), json!({"content": "boom", "is_error": true}));
    assert!(h.call("echo", "nope", json!({})).unwrap_err().to_string().contains("unknown tool"));
    assert!(h.call("nope", "echo", json!({})).unwrap_err().to_string().contains("no MCP server"));
}

#[test]
fn a_hung_call_times_out_and_the_server_restarts() {
    if !python() { eprintln!("skip: no python3"); return; }
    // SAFETY: set before the hub starts any thread that reads it.
    unsafe { std::env::set_var("STRATA_MCP_TIMEOUT", "1") };
    let h = hub("hang");
    let t = std::time::Instant::now();
    assert!(h.call("echo", "hang", json!({})).unwrap_err().to_string().contains("no answer"));
    assert!(t.elapsed().as_secs() < 10);
    // The stuck process was dropped; the next call starts a new one.
    assert_eq!(h.call("echo", "echo", json!({"text": "again"})).unwrap()["content"], "again\n[image]");
}

#[test]
fn a_missing_file_is_an_empty_list() {
    let v = Hub::new(std::env::temp_dir().join("strata-mcp-no-such-file.json")).list(false);
    assert_eq!(v["servers"], json!([]));
    assert!(v["path"].as_str().unwrap().ends_with("strata-mcp-no-such-file.json"));
}

/// The streamable-HTTP transport against a fake server on a local port: a JSON answer, an event-stream answer (with a
/// server request before the result), the session id sent back on later requests, and 202 for the notification.
#[test]
fn http_server_lists_and_calls() {
    use std::io::{BufRead, BufReader, Read, Write};
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/mcp", l.local_addr().unwrap());
    std::thread::spawn(move || for c in l.incoming() {
        let mut c = c.unwrap();
        let mut r = BufReader::new(c.try_clone().unwrap());
        let (mut len, mut session, mut auth) = (0, false, false);
        loop {
            let mut h = String::new();
            r.read_line(&mut h).unwrap();
            let h = h.trim().to_ascii_lowercase();
            if h.is_empty() { break; }
            if let Some(n) = h.strip_prefix("content-length:") { len = n.trim().parse().unwrap(); }
            session |= h == "mcp-session-id: s1";
            auth |= h == "authorization: bearer k";
        }
        let mut b = vec![0; len];
        r.read_exact(&mut b).unwrap();
        let m: serde_json::Value = serde_json::from_slice(&b).unwrap();
        let (id, method) = (&m["id"], m["method"].as_str().unwrap());
        let mut answer = |status: &str, head: &str, body: String| write!(c, "HTTP/1.1 {status}\r\n{head}Content-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        let js = "Content-Type: application/json\r\n";
        match method {
            _ if !auth => answer("401 Unauthorized", "", String::new()),
            "initialize" => answer("200 OK", &format!("{js}Mcp-Session-Id: s1\r\n"), json!({"jsonrpc": "2.0", "id": id, "result": {"protocolVersion": "2025-06-18", "capabilities": {}}}).to_string()),
            _ if !session => answer("400 Bad Request", "", String::new()),
            "notifications/initialized" => answer("202 Accepted", "", String::new()),
            "tools/list" => answer("200 OK", js, json!({"jsonrpc": "2.0", "id": id, "result": {"tools": [{"name": "up", "description": "Upper case", "inputSchema": {"type": "object"}}]}}).to_string()),
            _ => answer("200 OK", "Content-Type: text/event-stream\r\n", format!("event: message\ndata: {}\n\ndata: {}\n\n",
                json!({"jsonrpc": "2.0", "id": "srv-1", "method": "ping"}),
                json!({"jsonrpc": "2.0", "id": id, "result": {"content": [{"type": "text", "text": m["params"]["arguments"]["text"].as_str().unwrap().to_uppercase()}]}}))),
        }
    });
    let f = std::env::temp_dir().join(format!("strata-mcp-http-{}.json", std::process::id()));
    std::fs::write(&f, json!({"mcpServers": {"web": {"url": url, "headers": {"Authorization": "Bearer k"}}}}).to_string()).unwrap();
    let h = Hub::new(f);
    let v = h.list(false);
    assert_eq!(v["servers"][0]["error"], json!(null), "{v}");
    assert_eq!(v["servers"][0]["tools"][0]["name"], "up");
    assert_eq!(h.call("web", "up", json!({"text": "hi"})).unwrap(), json!({"content": "HI", "is_error": false}));
}

fn read_http_request(c: &std::net::TcpStream) -> (Vec<(String, String)>, serde_json::Value) {
    use std::io::{BufRead, BufReader, Read};
    let mut r = BufReader::new(c.try_clone().unwrap());
    let mut headers = Vec::new();
    let mut len = 0usize;
    loop {
        let mut h = String::new();
        r.read_line(&mut h).unwrap();
        let h = h.trim_end_matches(['\r', '\n']);
        if h.is_empty() { break; }
        if let Some((k, v)) = h.split_once(':') {
            let k = k.trim().to_ascii_lowercase();
            let v = v.trim().to_string();
            if k == "content-length" { len = v.parse().unwrap(); }
            headers.push((k, v));
        }
    }
    let mut b = vec![0; len];
    r.read_exact(&mut b).unwrap();
    (headers, serde_json::from_slice(&b).unwrap())
}

fn write_http_response(c: &mut std::net::TcpStream, status: &str, head: &str, body: &str) {
    use std::io::Write;
    write!(c, "HTTP/1.1 {status}\r\n{head}Content-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
}

fn header_value<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
}

fn http_hub(name: &str, url: &str) -> (std::path::PathBuf, Hub) {
    let f = std::env::temp_dir().join(format!("strata-mcp-{name}-{}.json", std::process::id()));
    std::fs::write(&f, json!({"mcpServers": {"web": {"url": url}}}).to_string()).unwrap();
    (f.clone(), Hub::new(f))
}

#[test]
fn http_multiline_sse_eof_batch_null_error_and_negotiated_protocol() {
    use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}};
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/mcp", l.local_addr().unwrap());
    let seen_protocols = Arc::new(Mutex::new(Vec::<(String, Option<String>)>::new()));
    let list_calls = Arc::new(AtomicUsize::new(0));
    let seen_protocols_srv = Arc::clone(&seen_protocols);
    let list_calls_srv = Arc::clone(&list_calls);
    std::thread::spawn(move || for c in l.incoming() {
        let mut c = c.unwrap();
        let (headers, m) = read_http_request(&c);
        let id = &m["id"];
        let method = m["method"].as_str().unwrap();
        seen_protocols_srv.lock().unwrap().push((method.to_string(), header_value(&headers, "mcp-protocol-version").map(String::from)));
        match method {
            "initialize" => write_http_response(
                &mut c,
                "200 OK",
                "Content-Type: application/json\r\nMcp-Session-Id: s-proto\r\n",
                &json!({"jsonrpc": "2.0", "id": id, "error": null, "result": {"protocolVersion": "2025-03-26", "capabilities": {}}}).to_string(),
            ),
            "notifications/initialized" => write_http_response(&mut c, "202 Accepted", "", ""),
            "tools/list" => {
                let n = list_calls_srv.fetch_add(1, Ordering::SeqCst);
                let next_cursor = if n == 0 { json!("") } else { json!(null) };
                let batch = json!([
                    {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"},
                    {"jsonrpc": "2.0", "id": id, "error": null, "result": {
                        "tools": [{"name": "echo", "description": "Echo", "inputSchema": {"type": "object"}}],
                        "nextCursor": next_cursor
                    }}
                ]);
                write_http_response(&mut c, "200 OK", "Content-Type: application/json\r\n", &batch.to_string());
            }
            "tools/call" => {
                let text = m["params"]["arguments"]["text"].as_str().unwrap();
                if text == "batch" {
                    let payload = json!([
                        {"jsonrpc": "2.0", "id": "srv-2", "method": "ping"},
                        {"jsonrpc": "2.0", "id": id, "error": null, "result": {"content": [{"type": "text", "text": "BATCH"}]}}
                    ]);
                    let body = format!("event: message\ndata: {}\n", payload);
                    write_http_response(&mut c, "200 OK", "Content-Type: Text/Event-Stream; charset=UTF-8\r\n", &body);
                } else {
                    let pretty = serde_json::to_string_pretty(&json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": null,
                        "result": {"content": [{"type": "text", "text": text.to_uppercase()}]}
                    })).unwrap();
                    let multiline: String = pretty.lines().map(|line| format!("data: {line}\n")).collect();
                    // No trailing blank line before EOF on purpose.
                    let body = format!(": keepalive\nevent: message\ndata: {}\n\n{multiline}", json!({"jsonrpc": "2.0", "id": "srv-1", "method": "ping"}));
                    write_http_response(&mut c, "200 OK", "Content-Type: Text/Event-Stream; charset=UTF-8\r\n", &body);
                }
            }
            _ => write_http_response(&mut c, "400 Bad Request", "", ""),
        }
    });

    let (f, h) = http_hub("http-sse-proto", &url);
    let v = h.list(false);
    assert_eq!(v["servers"][0]["error"], json!(null), "{v}");
    assert_eq!(v["servers"][0]["tools"][0]["name"], "echo");
    assert_eq!(list_calls.load(Ordering::SeqCst), 1, "empty nextCursor should stop pagination");
    assert_eq!(h.call("web", "echo", json!({"text": "multi"})).unwrap(), json!({"content": "MULTI", "is_error": false}));
    assert_eq!(h.call("web", "echo", json!({"text": "batch"})).unwrap(), json!({"content": "BATCH", "is_error": false}));

    let protos = seen_protocols.lock().unwrap();
    for (method, proto) in protos.iter().filter(|(m, _)| m != "initialize") {
        assert_eq!(proto.as_deref(), Some("2025-03-26"), "expected negotiated protocol header on {method}");
    }
    let _ = std::fs::remove_file(f);
}

#[test]
fn http_expired_session_and_dropped_stream_reinitialize_while_remote_error_keeps_session() {
    use std::sync::{Arc, atomic::{AtomicBool, AtomicUsize, Ordering}};
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/mcp", l.local_addr().unwrap());
    let init_count = Arc::new(AtomicUsize::new(0));
    let s1_expired = Arc::new(AtomicBool::new(false));
    let init_count_srv = Arc::clone(&init_count);
    let s1_expired_srv = Arc::clone(&s1_expired);
    std::thread::spawn(move || for c in l.incoming() {
        let mut c = c.unwrap();
        let (headers, m) = read_http_request(&c);
        let id = &m["id"];
        let method = m["method"].as_str().unwrap();
        let current_session = format!("s{}", init_count_srv.load(Ordering::SeqCst));
        let sent_session = header_value(&headers, "mcp-session-id");
        match method {
            "initialize" => {
                let n = init_count_srv.fetch_add(1, Ordering::SeqCst) + 1;
                let sid = format!("s{n}");
                write_http_response(
                    &mut c,
                    "200 OK",
                    &format!("Content-Type: application/json\r\nMcp-Session-Id: {sid}\r\n"),
                    &json!({"jsonrpc": "2.0", "id": id, "result": {"protocolVersion": "2025-06-18", "capabilities": {}}}).to_string(),
                );
            }
            _ if sent_session != Some(current_session.as_str())
                || (sent_session == Some("s1") && s1_expired_srv.load(Ordering::SeqCst)) =>
            {
                write_http_response(&mut c, "404 Not Found", "", "");
            }
            "notifications/initialized" => write_http_response(&mut c, "202 Accepted", "", ""),
            "tools/list" => write_http_response(
                &mut c,
                "200 OK",
                "Content-Type: application/json\r\n",
                &json!({"jsonrpc": "2.0", "id": id, "result": {"tools": [{"name": "work", "description": "Work", "inputSchema": {"type": "object"}}]}}).to_string(),
            ),
            "tools/call" => {
                let tool = m["params"]["name"].as_str().unwrap();
                let mode = m["params"]["arguments"]["mode"].as_str().unwrap_or("");
                if tool == "bad" {
                    write_http_response(
                        &mut c,
                        "200 OK",
                        "Content-Type: application/json\r\n",
                        &json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32602, "message": "unknown tool"}}).to_string(),
                    );
                } else if tool == "bad_str" {
                    write_http_response(
                        &mut c,
                        "200 OK",
                        "Content-Type: application/json\r\n",
                        &json!({"jsonrpc": "2.0", "id": id, "error": "rate limited"}).to_string(),
                    );
                } else if mode == "expire" && current_session == "s1" {
                    s1_expired_srv.store(true, Ordering::SeqCst);
                    write_http_response(&mut c, "404 Not Found", "", "");
                } else if mode == "drop-stream" && current_session == "s2" {
                    write_http_response(&mut c, "200 OK", "Content-Type: text/event-stream\r\n", ": ping\n\n");
                } else if mode == "wrong-id" && current_session == "s3" {
                    write_http_response(
                        &mut c,
                        "200 OK",
                        "Content-Type: application/json\r\n",
                        &json!({"jsonrpc": "2.0", "id": 999999, "result": {}}).to_string(),
                    );
                } else {
                    write_http_response(
                        &mut c,
                        "200 OK",
                        "Content-Type: application/json\r\n",
                        &json!({"jsonrpc": "2.0", "id": id, "result": {"content": [{"type": "text", "text": format!("ok:{current_session}")}]}}).to_string(),
                    );
                }
            }
            _ => write_http_response(&mut c, "400 Bad Request", "", ""),
        }
    });

    let (f, h) = http_hub("http-session-reset", &url);
    assert_eq!(h.call("web", "work", json!({"mode": "ok"})).unwrap(), json!({"content": "ok:s1", "is_error": false}));
    assert!(h.call("web", "bad", json!({})).unwrap_err().to_string().contains("unknown tool"));
    assert!(h.call("web", "bad_str", json!({})).unwrap_err().to_string().contains("rate limited"));
    // JSON-RPC application errors must not drop the live session.
    assert_eq!(h.call("web", "work", json!({"mode": "ok"})).unwrap(), json!({"content": "ok:s1", "is_error": false}));
    assert_eq!(init_count.load(Ordering::SeqCst), 1);

    // HTTP 404 (expired session) must drop the stale connection so the next call re-initializes.
    assert!(h.call("web", "work", json!({"mode": "expire"})).unwrap_err().to_string().contains("HTTP 404"));
    assert_eq!(h.call("web", "work", json!({"mode": "ok"})).unwrap(), json!({"content": "ok:s2", "is_error": false}));
    assert_eq!(init_count.load(Ordering::SeqCst), 2);

    // Dropped SSE stream must also reset the connection so the next call recovers cleanly.
    assert!(h.call("web", "work", json!({"mode": "drop-stream"})).unwrap_err().to_string().contains("stream ended without an answer"));
    assert_eq!(h.call("web", "work", json!({"mode": "ok"})).unwrap(), json!({"content": "ok:s3", "is_error": false}));
    assert_eq!(init_count.load(Ordering::SeqCst), 3);

    // Non-matching JSON-RPC id response must fail and reset the connection.
    assert!(h.call("web", "work", json!({"mode": "wrong-id"})).unwrap_err().to_string().contains("did not match request"));
    assert_eq!(h.call("web", "work", json!({"mode": "ok"})).unwrap(), json!({"content": "ok:s4", "is_error": false}));
    assert_eq!(init_count.load(Ordering::SeqCst), 4);
    let _ = std::fs::remove_file(f);
}

#[test]
fn tools_list_pagination_rejects_cursor_cycles_and_page_cap_overflow() {
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

    #[derive(Clone, Copy)]
    enum Mode {
        RepeatSame,
        AlternateAB,
        Distinct(usize),
    }

    let run_case = |name: &str, mode: Mode| -> (usize, serde_json::Value) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/mcp", l.local_addr().unwrap());
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_srv = Arc::clone(&calls);
        std::thread::spawn(move || for c in l.incoming() {
            let mut c = c.unwrap();
            let (_, m) = read_http_request(&c);
            let id = &m["id"];
            match m["method"].as_str().unwrap() {
                "initialize" => write_http_response(
                    &mut c,
                    "200 OK",
                    "Content-Type: application/json\r\n",
                    &json!({"jsonrpc": "2.0", "id": id, "result": {"protocolVersion": "2025-06-18", "capabilities": {}}}).to_string(),
                ),
                "notifications/initialized" => write_http_response(&mut c, "202 Accepted", "", ""),
                "tools/list" => {
                    let n = calls_srv.fetch_add(1, Ordering::SeqCst) + 1;
                    let (tools, next) = match mode {
                        Mode::RepeatSame => (json!([]), if n >= 5 { json!(null) } else { json!("same") }),
                        Mode::AlternateAB => (json!([]), if n >= 10 { json!(null) } else if n % 2 == 1 { json!("A") } else { json!("B") }),
                        Mode::Distinct(total) => (
                            json!([{"name": format!("t{n}"), "description": "", "inputSchema": {"type": "object"}}]),
                            if n >= total { json!(null) } else { json!(format!("p{n}")) },
                        ),
                    };
                    write_http_response(
                        &mut c,
                        "200 OK",
                        "Content-Type: application/json\r\n",
                        &json!({"jsonrpc": "2.0", "id": id, "result": {"tools": tools, "nextCursor": next}}).to_string(),
                    );
                }
                _ => write_http_response(&mut c, "400 Bad Request", "", ""),
            }
        });
        let (f, h) = http_hub(name, &url);
        let v = h.list(false);
        let _ = std::fs::remove_file(f);
        (calls.load(Ordering::SeqCst), v)
    };

    // Immediate repeated cursor fails loudly on page 2 instead of silently truncating.
    let (n, v) = run_case("repeat-cursor", Mode::RepeatSame);
    assert_eq!(n, 2, "immediate repeated cursor should fail on page 2");
    assert!(v["servers"][0]["error"].as_str().unwrap_or_default().contains("repeated pagination cursor"), "{v}");
    assert_eq!(v["servers"][0]["tools"], json!([]));

    // Alternating cursor cycle A -> B -> A fails loudly on page 3 instead of looping to the page cap.
    let (n, v) = run_case("cycle-cursor", Mode::AlternateAB);
    assert_eq!(n, 3, "alternating A -> B -> A cursor cycle should fail on page 3");
    assert!(v["servers"][0]["error"].as_str().unwrap_or_default().contains("repeated pagination cursor"), "{v}");
    assert_eq!(v["servers"][0]["tools"], json!([]));

    // Exceeding the 100-page cap fails loudly instead of silently returning a truncated tool list.
    let (n, v) = run_case("overflow-pages", Mode::Distinct(105));
    assert_eq!(n, 100, "pagination should stop after 100 pages");
    assert!(v["servers"][0]["error"].as_str().unwrap_or_default().contains("exceeded 100 pages"), "{v}");
    assert_eq!(v["servers"][0]["tools"], json!([]));

    // Exactly 100 pages ending without nextCursor succeeds with all 100 tools intact.
    let (n, v) = run_case("exact-100-pages", Mode::Distinct(100));
    assert_eq!(n, 100);
    assert_eq!(v["servers"][0]["error"], json!(null), "{v}");
    assert_eq!(v["servers"][0]["tools"].as_array().unwrap().len(), 100);
}

#[test]
fn initialize_rejects_unsupported_protocol_version() {
    use std::sync::{Arc, Mutex, atomic::{AtomicUsize, Ordering}};

    let run_case = |name: &str, version: serde_json::Value| -> (usize, Vec<(String, Option<String>)>, serde_json::Value) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/mcp", l.local_addr().unwrap());
        let requests = Arc::new(AtomicUsize::new(0));
        let seen_protocols = Arc::new(Mutex::new(Vec::<(String, Option<String>)>::new()));
        let requests_srv = Arc::clone(&requests);
        let seen_protocols_srv = Arc::clone(&seen_protocols);
        std::thread::spawn(move || for c in l.incoming() {
            let mut c = c.unwrap();
            let (headers, m) = read_http_request(&c);
            requests_srv.fetch_add(1, Ordering::SeqCst);
            let id = &m["id"];
            let method = m["method"].as_str().unwrap();
            seen_protocols_srv.lock().unwrap().push((method.to_string(), header_value(&headers, "mcp-protocol-version").map(String::from)));
            match method {
                "initialize" => write_http_response(
                    &mut c,
                    "200 OK",
                    "Content-Type: application/json\r\n",
                    &json!({"jsonrpc": "2.0", "id": id, "result": {"protocolVersion": version, "capabilities": {}}}).to_string(),
                ),
                "notifications/initialized" => write_http_response(&mut c, "202 Accepted", "", ""),
                "tools/list" => write_http_response(
                    &mut c,
                    "200 OK",
                    "Content-Type: application/json\r\n",
                    &json!({"jsonrpc": "2.0", "id": id, "result": {"tools": []}}).to_string(),
                ),
                _ => write_http_response(&mut c, "400 Bad Request", "", ""),
            }
        });
        let (f, h) = http_hub(name, &url);
        let v = h.list(false);
        let _ = std::fs::remove_file(f);
        (requests.load(Ordering::SeqCst), seen_protocols.lock().unwrap().clone(), v)
    };

    for (name, bad) in [("future-ver", json!("2099-01-01")), ("typo-ver", json!("2025-06-99")), ("empty-ver", json!("")), ("num-ver", json!(20250618))] {
        let (n, _, v) = run_case(name, bad);
        assert_eq!(n, 1, "{name}: must stop at initialize without sending initialized/tools/list");
        assert!(v["servers"][0]["error"].as_str().unwrap_or_default().contains("unsupported MCP protocolVersion"), "{name}: {v}");
    }

    // Supported older protocol version (2024-11-05) succeeds and is echoed on subsequent requests.
    let (n, protos, v) = run_case("v2024", json!("2024-11-05"));
    assert_eq!(n, 3);
    assert_eq!(v["servers"][0]["error"], json!(null), "{v}");
    for (method, proto) in protos.iter().filter(|(m, _)| m != "initialize") {
        assert_eq!(proto.as_deref(), Some("2024-11-05"), "expected negotiated protocol on {method}");
    }
}

#[test]
fn tools_list_enforces_1000_tool_limit_without_silent_truncation() {
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

    let run_pages = |name: &str, page_sizes: &'static [usize]| -> (usize, serde_json::Value) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/mcp", l.local_addr().unwrap());
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_srv = Arc::clone(&calls);
        std::thread::spawn(move || for c in l.incoming() {
            let mut c = c.unwrap();
            let (_, m) = read_http_request(&c);
            let id = &m["id"];
            match m["method"].as_str().unwrap() {
                "initialize" => write_http_response(
                    &mut c,
                    "200 OK",
                    "Content-Type: application/json\r\n",
                    &json!({"jsonrpc": "2.0", "id": id, "result": {"protocolVersion": "2025-06-18", "capabilities": {}}}).to_string(),
                ),
                "notifications/initialized" => write_http_response(&mut c, "202 Accepted", "", ""),
                "tools/list" => {
                    let idx = calls_srv.fetch_add(1, Ordering::SeqCst);
                    let count = page_sizes[idx];
                    let offset: usize = page_sizes[..idx].iter().sum();
                    let tools: Vec<_> = (0..count)
                        .map(|i| json!({"name": format!("t{}", offset + i), "description": "", "inputSchema": {"type": "object"}}))
                        .collect();
                    let next = if idx + 1 < page_sizes.len() { json!(format!("p{}", idx + 1)) } else { json!(null) };
                    write_http_response(
                        &mut c,
                        "200 OK",
                        "Content-Type: application/json\r\n",
                        &json!({"jsonrpc": "2.0", "id": id, "result": {"tools": tools, "nextCursor": next}}).to_string(),
                    );
                }
                _ => write_http_response(&mut c, "400 Bad Request", "", ""),
            }
        });
        let (f, h) = http_hub(name, &url);
        let v = h.list(false);
        let _ = std::fs::remove_file(f);
        (calls.load(Ordering::SeqCst), v)
    };

    // 1. Exactly 1000 tools and complete (no nextCursor on final page) succeeds with all 1000 tools.
    let (n, v) = run_pages("exact-1000", &[500, 500]);
    assert_eq!(n, 2);
    assert_eq!(v["servers"][0]["error"], json!(null), "{v}");
    assert_eq!(v["servers"][0]["tools"].as_array().unwrap().len(), 1000);

    // 2. Exactly 1000 tools followed by an empty terminating page also succeeds with all 1000 tools.
    let (n, v) = run_pages("exact-1000-empty-tail", &[1000, 0]);
    assert_eq!(n, 2);
    assert_eq!(v["servers"][0]["error"], json!(null), "{v}");
    assert_eq!(v["servers"][0]["tools"].as_array().unwrap().len(), 1000);

    // 3. Reaching 1000 tools when another page still carries tools fails loudly instead of silently truncating.
    let (n, v) = run_pages("full-with-next-page", &[500, 500, 1]);
    assert_eq!(n, 3);
    assert!(v["servers"][0]["error"].as_str().unwrap_or_default().contains("exceeded 1000 tools"), "{v}");
    assert_eq!(v["servers"][0]["tools"], json!([]));

    // 4. Crossing 1000 tools within a single page (no nextCursor) fails loudly instead of exceeding the cap.
    let (n, v) = run_pages("single-page-1001", &[1001]);
    assert_eq!(n, 1);
    assert!(v["servers"][0]["error"].as_str().unwrap_or_default().contains("exceeded 1000 tools"), "{v}");
    assert_eq!(v["servers"][0]["tools"], json!([]));

    // 5. Crossing 1000 tools across pages (600 + 600, no nextCursor on page 2) also fails loudly.
    let (n, v) = run_pages("two-pages-1200", &[600, 600]);
    assert_eq!(n, 2);
    assert!(v["servers"][0]["error"].as_str().unwrap_or_default().contains("exceeded 1000 tools"), "{v}");
    assert_eq!(v["servers"][0]["tools"], json!([]));
}
