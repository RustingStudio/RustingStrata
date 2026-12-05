//! The chat page's chats on disk: `chats/<id>.json`, one chat per file, beside the sandbox's `workspaces/`.
use crate::sandbox::{Fail, chat_ok};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

type R<T> = Result<T, Fail>;

fn file(root: &Path, id: &str) -> R<PathBuf> {
    if !chat_ok(id) { return Err(("400 Bad Request", "chat id must be 6 to 40 letters a-z and digits".into())); }
    Ok(root.join("chats").join(format!("{id}.json")))
}

fn io(e: std::io::Error) -> Fail { ("500 Internal Server Error", e.to_string()) }

/// `{id, title, at}` of each chat, newest first; with `q`, only chats whose file holds it (any case).
pub fn list(root: &Path, q: Option<&str>) -> Vec<Value> {
    let q = q.map(str::to_lowercase).filter(|q| !q.is_empty());
    let mut out: Vec<Value> = std::fs::read_dir(root.join("chats")).into_iter().flatten().flatten().filter_map(|e| {
        let id = e.file_name().to_str()?.strip_suffix(".json")?.to_string();
        if !chat_ok(&id) || !e.file_type().ok()?.is_file() { return None; }
        let t = std::fs::read_to_string(e.path()).ok()?;
        if let Some(q) = &q && !t.to_lowercase().contains(q.as_str()) { return None; }
        let v: Value = serde_json::from_str(&t).ok()?;
        Some(json!({"id": id, "title": v["title"], "at": v["at"]}))
    }).collect();
    out.sort_by(|a, b| b["at"].as_f64().unwrap_or(0.).total_cmp(&a["at"].as_f64().unwrap_or(0.)));
    out
}

pub fn read(root: &Path, id: &str) -> R<Value> {
    let t = std::fs::read_to_string(file(root, id)?).map_err(|_| ("404 Not Found", format!("no chat {id}")))?;
    serde_json::from_str(&t).map_err(|e| ("500 Internal Server Error", format!("chat {id}: {e}")))
}

/// Saves `chat` (an object with a valid `id`) through a temporary file renamed into place.
pub fn write(root: &Path, chat: &Value) -> R<()> {
    let id = chat["id"].as_str().unwrap_or_default();
    let f = file(root, id)?;
    if !chat.is_object() { return Err(("400 Bad Request", "the chat must be an object".into())); }
    std::fs::create_dir_all(f.parent().unwrap()).map_err(io)?;
    let tmp = f.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::write(&tmp, chat.to_string()).and_then(|_| std::fs::rename(&tmp, &f)).map_err(|e| { let _ = std::fs::remove_file(&tmp); io(e) })
}

pub fn delete(root: &Path, id: &str) -> R<()> {
    match std::fs::remove_file(file(root, id)?) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(io(e)),
        _ => Ok(()),
    }
}

/// A route this module answers.
pub fn route(method: &str, route: &str) -> bool {
    matches!((method, route), ("GET", "/api/chats" | "/api/chat") | ("POST", "/api/chat" | "/api/chat/delete"))
}

/// Answers one request (the caller has checked who may ask): status and JSON body.
pub fn answer(root: &Path, method: &str, path: &str, body: &[u8]) -> (&'static str, Value) {
    let route = path.split('?').next().unwrap_or_default();
    let v: Value = serde_json::from_slice(body).unwrap_or_default();
    let r = match (method, route) {
        ("GET", "/api/chats") => Ok(json!({"chats": list(root, crate::sandbox::query(path, "q").as_deref())})),
        ("GET", "/api/chat") => read(root, &crate::sandbox::query(path, "id").unwrap_or_default()),
        ("POST", "/api/chat") => write(root, &v).map(|_| json!({"ok": true})),
        ("POST", "/api/chat/delete") => delete(root, v["id"].as_str().unwrap_or_default()).map(|_| json!({"ok": true})),
        _ => Err(("404 Not Found", "no such route".into())),
    };
    r.map_or_else(|(st, m)| (st, json!({"error": {"message": m, "type": if st.starts_with('4') { "invalid_request_error" } else { "server_error" }}})), |v| ("200 OK", v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn store_round_trip() {
        let root = std::env::temp_dir().join(format!("strata-chats-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        assert!(list(&root, None).is_empty());
        let a = json!({"id": "chat0001", "title": "Old", "at": 1, "nodes": [{"role": "user", "content": "Hello Brass"}]});
        let b = json!({"id": "chat0002", "title": "New", "at": 2, "nodes": []});
        write(&root, &a).unwrap();
        write(&root, &b).unwrap();
        assert_eq!(read(&root, "chat0001").unwrap(), a);
        assert_eq!(list(&root, None), [json!({"id": "chat0002", "title": "New", "at": 2}), json!({"id": "chat0001", "title": "Old", "at": 1})]);
        assert_eq!(list(&root, Some("bRASS")), [json!({"id": "chat0001", "title": "Old", "at": 1})]);
        assert!(list(&root, Some("nothing")).is_empty());
        write(&root, &json!({"id": "chat0001", "title": "Changed", "at": 3})).unwrap();
        assert_eq!(read(&root, "chat0001").unwrap()["title"], "Changed");
        assert!(write(&root, &json!({"id": "../x", "at": 1})).is_err());
        assert!(read(&root, "../../etc/passwd").is_err());
        assert_eq!(read(&root, "chat9999").unwrap_err().0, "404 Not Found");
        delete(&root, "chat0001").unwrap();
        delete(&root, "chat0001").unwrap();
        assert_eq!(list(&root, None).len(), 1);
        assert_eq!(answer(&root, "GET", "/api/chat?id=chat0002", b"").1["title"], "New");
        assert_eq!(answer(&root, "POST", "/api/chat/delete", br#"{"id": "BAD"}"#).0, "400 Bad Request");
        let _ = std::fs::remove_dir_all(&root);
    }
}
