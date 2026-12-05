//! The sandbox with a real container. Needs docker; pulls `alpine:3.21` if it is missing. Skipped, with a note, when
//! docker does not answer.
use rusting_strata::sandbox::{delete, read, run, setup, status, workspace};
use serde_json::json;
use std::time::{Duration, Instant};

#[test]
fn runs_a_real_container() {
    if status()["available"] != true { eprintln!("skip: docker does not answer: {}", status()["error"]); return; }
    // SAFETY: the only test of this file.
    unsafe { std::env::set_var("STRATA_SANDBOX_IMAGE", "alpine:3.21") };
    if status()["ready"] != true { setup().unwrap(); }
    let root = std::env::temp_dir().join(format!("strata-sandbox-run-{}", std::process::id()));
    let chat = "test0chat1";
    let r = run(&root, chat, "echo hi; mkdir -p out; printf abc > out/f.txt; id -u", None, &|| false).unwrap();
    eprintln!("run: {r}");
    assert_eq!(r["exit_code"], 0, "{r}");
    assert!(r["stdout"].as_str().unwrap().starts_with("hi\n"));
    assert_ne!(r["stdout"].as_str().unwrap().lines().nth(1), Some("0"), "runs as root: {r}");
    assert_eq!(r["files"], json!([{"path": "out/f.txt", "bytes": 3}]));
    let ws = workspace(&root, chat).unwrap();
    assert_eq!(read(&ws, "out/f.txt").unwrap(), b"abc");
    // The same file again: unchanged, so not listed.
    assert_eq!(run(&root, chat, "cat out/f.txt", None, &|| false).unwrap()["files"], json!([]));
    let net = run(&root, chat, "wget -q -T 3 -O- http://1.1.1.1 >/dev/null 2>&1 && echo online || echo offline", None, &|| false).unwrap();
    eprintln!("network: {net}");
    assert_eq!(net["stdout"], "offline\n", "{net}");
    let ro = run(&root, chat, "touch /etc/x 2>&1; echo $?", None, &|| false).unwrap();
    eprintln!("read-only root: {ro}");
    assert_ne!(ro["stdout"].as_str().unwrap().lines().last(), Some("0"), "{ro}");
    let t = Instant::now();
    let slow = run(&root, chat, "sleep 30", Some(2), &|| false).unwrap();
    eprintln!("timeout: {slow} in {:.1} s", t.elapsed().as_secs_f32());
    assert_eq!(slow["timed_out"], true, "{slow}");
    assert!(t.elapsed() < Duration::from_secs(15));
    // A client that goes away: the run stops and its container is removed.
    let t = Instant::now();
    let gone = run(&root, chat, "sleep 30", Some(30), &|| t.elapsed() > Duration::from_secs(1)).unwrap();
    eprintln!("client gone: {gone} in {:.1} s", t.elapsed().as_secs_f32());
    assert!(t.elapsed() < Duration::from_secs(10));
    let left = std::process::Command::new("docker").args(["ps", "-aq", "--filter", &format!("name=strata-sandbox-{chat}")]).output().unwrap();
    assert!(left.stdout.is_empty(), "containers left: {}", String::from_utf8_lossy(&left.stdout));
    let big = run(&root, chat, "yes | head -c 200000", None, &|| false).unwrap();
    assert_eq!((big["truncated"].as_bool(), big["stdout"].as_str().unwrap().len()), (Some(true), 65536));
    delete(&ws, None).unwrap();
    let _ = std::fs::remove_dir_all(&root);
}
