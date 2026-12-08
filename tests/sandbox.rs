//! The sandbox with a real container. Needs docker; pulls `alpine:3.21` if it is missing. Skipped, with a note, when
//! docker does not answer.
use rusting_strata::sandbox::{answer, delete, read, run, setup, status, workspace};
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
    // While a command runs, the file routes of its chat wait (409); after it they answer.
    let q = format!("/api/sandbox/file?chat={chat}&path=out/f.txt");
    let r2 = root.clone();
    let h = std::thread::spawn(move || run(&r2, chat, "sleep 3", None, &|| false).unwrap());
    std::thread::sleep(Duration::from_millis(500));
    let during = answer(&root, "GET", &q, b"", &|| false);
    eprintln!("file read during a run: {} {}", during.0, String::from_utf8_lossy(&during.2));
    assert_eq!(during.0, "409 Conflict");
    assert_eq!(run(&root, chat, "true", None, &|| false).err().unwrap().0, "409 Conflict");
    h.join().unwrap();
    let after = answer(&root, "GET", &q, b"", &|| false);
    eprintln!("file read after it: {} {}", after.0, String::from_utf8_lossy(&after.2));
    assert_eq!((after.0, after.2.as_slice()), ("200 OK", &b"abc"[..]));
    let big = run(&root, chat, "yes | head -c 200000", None, &|| false).unwrap();
    assert_eq!((big["truncated"].as_bool(), big["stdout"].as_str().unwrap().len()), (Some(true), 65536));
    delete(&ws, None).unwrap();
    // A project with a folder on this computer: its commands run in that folder and the files stay there.
    let real = std::env::temp_dir().join(format!("strata-sandbox-real-{}", std::process::id()));
    std::fs::create_dir_all(&real).unwrap();
    std::fs::create_dir_all(root.join("projects")).unwrap();
    std::fs::write(root.join("projects/proj0real.json"), json!({"folder": real}).to_string()).unwrap();
    let r = run(&root, "proj0real", "printf made > made.txt", None, &|| false).unwrap();
    assert_eq!(r["files"], json!([{"path": "made.txt", "bytes": 4}]), "{r}");
    assert_eq!(std::fs::read(real.join("made.txt")).unwrap(), b"made");
    // Its .git is read-only in the container: no hook git on this computer would run later.
    std::fs::create_dir_all(real.join(".git/hooks")).unwrap();
    let g = run(&root, "proj0real", "echo x > .git/hooks/pre-commit; echo $?; echo y > ok.txt", None, &|| false).unwrap();
    eprintln!(".git write: {g}");
    assert_ne!(g["stdout"], "0\n", "{g}");
    assert!(!real.join(".git/hooks/pre-commit").exists() && real.join("ok.txt").exists());
    // A .git the command makes in a folder on this computer is removed after it: a folder, or a link.
    std::fs::remove_dir_all(real.join(".git")).unwrap();
    let m = run(&root, "proj0real", "mkdir -p .git/hooks && echo x > .git/hooks/pre-commit", None, &|| false).unwrap();
    eprintln!("new .git: {m}");
    assert!(std::fs::symlink_metadata(real.join(".git")).is_err() && m["stderr"].as_str().unwrap().contains(".git cannot be made"), "{m}");
    // A .git deeper in (a submodule) that was there is read-only too.
    std::fs::create_dir_all(real.join("sub/.git/hooks")).unwrap();
    let n = run(&root, "proj0real", "echo x > sub/.git/hooks/pre-commit; echo $?", None, &|| false).unwrap();
    assert!(n["stdout"] != "0\n" && !real.join("sub/.git/hooks/pre-commit").exists(), "{n}");
    std::fs::remove_dir_all(real.join("sub")).unwrap();
    #[cfg(windows)]
    {
        let target = real.join("link-target");
        std::fs::create_dir(&target).unwrap();
        let link = real.join(".git");
        match std::os::windows::fs::symlink_dir(&target, &link) {
            Ok(()) => {
                let e = run(&root, "proj0real", "true", None, &|| false).unwrap_err();
                assert_eq!(e.1, "this folder's .git is a link, remove it first");
                std::fs::remove_dir(&link).unwrap();
                eprintln!("Windows host-created .git symlink was rejected");
            }
            Err(e) if e.raw_os_error() == Some(1314) => eprintln!("skip host-created symlink: Windows did not grant symlink creation"),
            Err(e) => panic!("create test .git symlink: {e}"),
        }
    }
    let d = run(&root, "proj0real", "mkdir -p a/b/.git a/.GIT && touch a/b/keep", None, &|| false).unwrap();
    assert!(!real.join("a/.GIT").exists(), "{d}");
    assert!(!real.join("a/b/.git").exists() && real.join("a/b/keep").exists(), "{d}");
    let l = run(&root, "proj0real", "ln -s /etc .git", None, &|| false).unwrap();
    assert!(std::fs::symlink_metadata(real.join(".git")).is_err(), "{l}");
    // A .git link that is there anyway (made on this computer): no command runs.
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("/etc", real.join(".git")).unwrap();
        let e = run(&root, "proj0real", "cat .git/hostname", None, &|| false).unwrap_err();
        assert_eq!(e.1, "this folder's .git is a link, remove it first");
    }
    // A managed folder may keep a .git it makes.
    let k = run(&root, chat, "mkdir .git", None, &|| false).unwrap();
    assert!(ws.join(".git").is_dir(), "{k}");
    let _ = std::fs::remove_dir_all(&real);
    let _ = std::fs::remove_dir_all(&root);
}
