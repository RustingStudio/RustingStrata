//! Commands a model runs for the chat page, each in a new locked-down container (the `docker` CLI), and the files of
//! each chat. A chat's files are a host folder, `workspaces/<chat id>` (or its project's, see `workspace`), mounted at
//! `/workspace`; the file routes read it with `std::fs` and never follow a link a command made.
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime};

const MAX_COMMAND: usize = 16 << 10;
const MAX_OUTPUT: usize = 64 << 10;
const MAX_FILE: u64 = 32 << 20;
const MAX_FILES: usize = 1000;
const DEFAULT_TIMEOUT: u64 = 20;
const MAX_TIMEOUT: u64 = 60;
/// Built from the embedded Dockerfile by `setup`. Change the tag when the Dockerfile changes.
pub const DEFAULT_IMAGE: &str = "rustingstrata-sandbox:1";
const DOCKERFILE: &str = include_str!("sandbox.Dockerfile");

/// A refusal: HTTP status and a plain message.
pub type Fail = (&'static str, String);
type R<T> = Result<T, Fail>;
fn bad<T>(m: &str) -> R<T> { Err(("400 Bad Request", m.into())) }

/// Per folder (`lock_key`): -1 while a command runs, else the number of file requests in progress. While a command runs nothing
/// else touches the workspace, so a link the command makes cannot swap a folder under a file request.
static BUSY: std::sync::Mutex<std::collections::BTreeMap<String, i64>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
const RUNNING: &str = "a command is running in this chat, try again when it ends";

/// Holds a chat's place in [`BUSY`]; dropping it (on any return or panic) lets the next one in.
pub struct Busy(String);

impl Busy {
    /// For a command: refused while another command runs; waits up to 5 s for file requests to end.
    pub fn run(chat: &str) -> R<Busy> {
        let end = Instant::now() + Duration::from_secs(5);
        loop {
            {
                let mut m = BUSY.lock().unwrap_or_else(|e| e.into_inner());
                match m.get(chat).copied().unwrap_or(0) {
                    0 => { m.insert(chat.into(), -1); return Ok(Busy(chat.into())); }
                    n if n < 0 || Instant::now() >= end => return Err(("409 Conflict", RUNNING.into())),
                    _ => {}
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// For a file request: refused while a command runs.
    pub fn file(chat: &str) -> R<Busy> {
        let mut m = BUSY.lock().unwrap_or_else(|e| e.into_inner());
        let n = m.entry(chat.into()).or_insert(0);
        if *n < 0 { return Err(("409 Conflict", RUNNING.into())); }
        *n += 1;
        Ok(Busy(chat.into()))
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        let mut m = BUSY.lock().unwrap_or_else(|e| e.into_inner());
        let left = m.get(&self.0).map_or(0, |&n| if n < 0 { 0 } else { n - 1 });
        if left == 0 { m.remove(&self.0); } else { m.insert(self.0.clone(), left); }
    }
}

/// The image commands run in [`DEFAULT_IMAGE`; `STRATA_SANDBOX_IMAGE`].
pub fn image() -> String { std::env::var("STRATA_SANDBOX_IMAGE").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| DEFAULT_IMAGE.into()) }

/// A chat id as the page makes them: 6 to 40 of `a-z0-9`.
pub fn chat_ok(id: &str) -> bool { (6..=40).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()) }

/// A relative file path with `/` between parts: no empty, `.` or `..` part, no NUL, no `\` or `:` (a Windows root, drive
/// or stream), no Windows device name.
pub fn path_ok(p: &str) -> bool {
    let device = |c: &str| {
        let s = c.split('.').next().unwrap_or_default().to_ascii_uppercase();
        matches!(s.as_str(), "CON" | "PRN" | "AUX" | "NUL") || (s.len() == 4 && (s.starts_with("COM") || s.starts_with("LPT")) && s.as_bytes()[3].is_ascii_digit())
    };
    !p.is_empty() && p.len() <= 512 && !p.contains(['\0', '\\', ':', '\n', '\r'])
        && p.split('/').all(|c| !c.is_empty() && !c.ends_with(['.', ' ']) && !device(c))   // Windows drops a trailing dot or space
}

/// The folder of a chat or project under `root` (it may not exist yet): `workspaces/<key>`, or the folder on this
/// computer that project `key` names (`projects/<key>.json`), checked again each time.
pub fn workspace(root: &Path, chat: &str) -> R<PathBuf> {
    if !chat_ok(chat) { return bad("chat id must be 6 to 40 letters a-z and digits"); }
    let p: Value = std::fs::read(root.join("projects").join(format!("{chat}.json"))).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    match p["folder"].as_str() {
        Some(f) if !f.is_empty() => project_folder(root, chat, f),
        _ => Ok(root.join("workspaces").join(chat)),
    }
}

/// `real_folder`, and not the same as, inside or around the folder of another project than `id`: two projects never
/// share files, so the lock of one folder ([`Busy`]) covers every request that reaches it.
pub fn project_folder(root: &Path, id: &str, f: &str) -> R<PathBuf> {
    let c = real_folder(root, f)?;
    for e in std::fs::read_dir(root.join("projects")).into_iter().flatten().flatten() {
        if e.file_name().to_str() == Some(&format!("{id}.json")) { continue; }
        let v: Value = std::fs::read(e.path()).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        let Some(o) = v["folder"].as_str().filter(|o| !o.is_empty()).and_then(|o| real_folder(root, o).ok()) else { continue };
        if c.starts_with(&o) || o.starts_with(&c) { return bad("another project already uses this folder"); }
    }
    Ok(c)
}

/// `f` as a folder on this computer a project may work in: a full path to a folder that exists. Refused: the disk
/// root, the home folder and the folders around it, hidden folders of home (`.ssh`, `.config` and so on) and what is
/// inside them, system folders, and the store `root` or anything inside it or around it. Paths are compared with
/// links resolved.
pub fn real_folder(root: &Path, f: &str) -> R<PathBuf> {
    if !Path::new(f).is_absolute() { return bad("folder must be a full path"); }
    let c = std::fs::canonicalize(f).or_else(|_| bad("no such folder"))?;
    if !c.is_dir() { return bad("not a folder"); }
    if c.parent().is_none() { return bad("the disk root cannot be a project folder"); }
    let env_home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
        .and_then(|h| std::fs::canonicalize(h).ok());
    // On Unix, use only the OS passwd database (`getpwuid_r(getuid())->pw_dir`) for the system-directory
    // denylist exemption so a forged `HOME=/etc` can never grant access to system folders (even if
    // `getpwuid_r` fails or is unavailable on the target).
    #[cfg(unix)]
    let pw_home = unix_pw_dir().and_then(|h| std::fs::canonicalize(h).ok());
    #[cfg(not(unix))]
    let pw_home: Option<PathBuf> = None;
    #[cfg(unix)]
    let trusted_home = pw_home.as_ref();
    #[cfg(not(unix))]
    let trusted_home = env_home.as_ref();
    for h in [pw_home.as_ref(), env_home.as_ref()].into_iter().flatten() {
        if h.starts_with(&c) { return bad("the home folder, or a folder that holds it, cannot be a project folder"); }
        if c.strip_prefix(h).ok().and_then(|r| r.components().next()).is_some_and(|p| p.as_os_str().to_string_lossy().starts_with('.')) {
            return bad("a hidden folder of home (settings, keys) cannot be a project folder");
        }
    }
    // Reject shared temporary roots themselves (`/tmp`, `/private/tmp`, `/var/tmp`), while still permitting
    // proper subdirectories strictly inside `/tmp`.
    #[cfg(unix)]
    for tmp in ["/tmp", "/private/tmp", "/var/tmp"] {
        let tmp = Path::new(tmp);
        if c == tmp || std::fs::canonicalize(tmp).is_ok_and(|t| c == t) {
            return bad("a shared temporary folder cannot be a project folder; use a subfolder");
        }
    }
    // A trusted home under /var (some systems), a proper subdirectory of `/tmp` (`/private/tmp` on macOS),
    // or a proper subdirectory of the trusted macOS per-user temp dir (`confstr(_CS_DARWIN_USER_TEMP_DIR)`,
    // under `/private/var/folders/...`) is allowed; the rest of the system folders, their ancestors, and
    // anything controlled by `TMPDIR`/`HOME` are not for projects.
    #[cfg(unix)]
    let unix_tmp = std::fs::canonicalize("/tmp")
        .ok()
        .filter(|t| t.as_path() == Path::new("/tmp") || t.as_path() == Path::new("/private/tmp"));
    #[cfg(not(unix))]
    let unix_tmp: Option<PathBuf> = None;
    let in_tmp_sub = unix_tmp.as_ref().is_some_and(|t| c != *t && c.starts_with(t));
    #[cfg(target_os = "macos")]
    let macos_tmp = macos_user_temp_dir();
    #[cfg(not(target_os = "macos"))]
    let macos_tmp: Option<PathBuf> = None;
    let in_macos_tmp_sub = macos_tmp.as_ref().is_some_and(|t| c != *t && c.starts_with(t));
    if cfg!(unix)
        && !trusted_home.is_some_and(|h| c.starts_with(h))
        && !in_tmp_sub
        && !in_macos_tmp_sub
    {
        const UNIX_SYS: &[&str] = &[
            "/etc", "/usr", "/bin", "/sbin", "/lib", "/lib64", "/boot", "/dev", "/proc", "/sys",
            "/var", "/root", "/opt", "/run", "/nix",
        ];
        #[cfg(target_os = "macos")]
        const EXTRA_SYS: &[&str] = &["/private", "/System", "/Library", "/Applications"];
        #[cfg(not(target_os = "macos"))]
        const EXTRA_SYS: &[&str] = &[];
        let blocked = |s: &Path| c.starts_with(s) || s.starts_with(&c);
        for s in UNIX_SYS.iter().chain(EXTRA_SYS.iter()).copied() {
            let s = Path::new(s);
            if blocked(s) || std::fs::canonicalize(s).is_ok_and(|s| blocked(&s)) {
                return bad("a system folder cannot be a project folder");
            }
        }
    }
    let store = std::fs::canonicalize(root).or_else(|_| std::path::absolute(root)).unwrap_or_else(|_| root.to_path_buf());
    if c.starts_with(&store) || store.starts_with(&c) { return bad("the server's own folder cannot be a project folder"); }
    Ok(c)
}

/// Trusted Unix home directory from `getpwuid_r(getuid())->pw_dir`, never reading `HOME`.
#[cfg(unix)]
fn unix_pw_dir() -> Option<PathBuf> {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        use std::ffi::{CStr, OsString, c_char, c_int};
        use std::os::unix::ffi::OsStringExt;

        #[cfg(target_os = "linux")]
        #[repr(C)]
        struct Passwd {
            pw_name: *mut c_char,
            pw_passwd: *mut c_char,
            pw_uid: u32,
            pw_gid: u32,
            pw_gecos: *mut c_char,
            pw_dir: *mut c_char,
            pw_shell: *mut c_char,
        }

        #[cfg(target_os = "macos")]
        #[repr(C)]
        struct Passwd {
            pw_name: *mut c_char,
            pw_passwd: *mut c_char,
            pw_uid: u32,
            pw_gid: u32,
            pw_change: std::ffi::c_long,
            pw_class: *mut c_char,
            pw_gecos: *mut c_char,
            pw_dir: *mut c_char,
            pw_shell: *mut c_char,
            pw_expire: std::ffi::c_long,
        }

        const ERANGE: c_int = 34;
        unsafe extern "C" {
            fn getuid() -> u32;
            fn getpwuid_r(
                uid: u32,
                pwd: *mut Passwd,
                buf: *mut c_char,
                buflen: usize,
                result: *mut *mut Passwd,
            ) -> c_int;
        }

        let uid = unsafe { getuid() };
        let mut pwd = std::mem::MaybeUninit::<Passwd>::zeroed();
        let mut buf_len = 4096usize;
        loop {
            let mut buf = vec![0u8; buf_len];
            let mut res: *mut Passwd = std::ptr::null_mut();
            let rc = unsafe {
                getpwuid_r(uid, pwd.as_mut_ptr(), buf.as_mut_ptr().cast(), buf.len(), &mut res)
            };
            if rc == ERANGE && buf_len < (1 << 20) {
                buf_len *= 2;
                continue;
            }
            if rc != 0 || res.is_null() {
                return None;
            }
            let pwd = unsafe { pwd.assume_init() };
            if pwd.pw_dir.is_null() {
                return None;
            }
            let bytes = unsafe { CStr::from_ptr(pwd.pw_dir) }.to_bytes();
            if bytes.is_empty() {
                return None;
            }
            return Some(PathBuf::from(OsString::from_vec(bytes.to_vec())));
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// Trusted macOS per-user temp root from `confstr(_CS_DARWIN_USER_TEMP_DIR)` (canonicalized), never reading `TMPDIR`.
#[cfg(target_os = "macos")]
fn macos_user_temp_dir() -> Option<PathBuf> {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;
    const CS_DARWIN_USER_TEMP_DIR: i32 = 65537;
    unsafe extern "C" {
        fn confstr(name: i32, buf: *mut std::ffi::c_char, len: usize) -> usize;
    }
    let len = unsafe { confstr(CS_DARWIN_USER_TEMP_DIR, std::ptr::null_mut(), 0) };
    if len <= 1 { return None; }
    let mut buf = vec![0u8; len];
    let got = unsafe { confstr(CS_DARWIN_USER_TEMP_DIR, buf.as_mut_ptr().cast(), buf.len()) };
    if got <= 1 || got > buf.len() { return None; }
    buf.truncate(got - 1);
    let p = std::fs::canonicalize(PathBuf::from(OsString::from_vec(buf))).ok()?;
    p.starts_with("/private/var/folders").then_some(p)
}

/// The key of folder `ws` in [`BUSY`]: its full path with links resolved, so two names of one folder share one lock.
/// A folder not made yet: the nearest folder above it that exists, resolved, and the rest as it is.
fn lock_key(ws: &Path) -> String {
    let ws = std::path::absolute(ws).unwrap_or_else(|_| ws.to_path_buf());
    let mut rest = Vec::new();
    for a in ws.ancestors() {
        if let Ok(c) = std::fs::canonicalize(a) { return rest.iter().rev().fold(c, |p: PathBuf, r| p.join(r)).to_string_lossy().into_owned(); }
        if let Some(n) = a.file_name() { rest.push(n.to_os_string()); }
    }
    ws.to_string_lossy().into_owned()
}

/// `rel` under `ws`, refused when it is not a plain relative path or when a folder on the way is a link. The last
/// part may be a link: `read` refuses it, `write` replaces it, `delete` removes the link itself.
pub fn inside(ws: &Path, rel: &str) -> R<PathBuf> {
    if !path_ok(rel) { return bad("file path must be relative, without .. or a drive"); }
    // git runs hooks and config from .git on this computer: the file routes never touch one (GIT~1: its Windows short name).
    if rel.split('/').any(|c| c.eq_ignore_ascii_case(".git") || c.to_ascii_uppercase().starts_with("GIT~")) { return bad("files in .git cannot be read or changed from here"); }
    let mut p = ws.to_path_buf();
    for c in rel.split('/') {
        if std::fs::symlink_metadata(&p).is_ok_and(|m| m.file_type().is_symlink()) { return bad("file path goes through a link"); }
        p.push(c);
    }
    Ok(p)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Entry { pub path: String, pub bytes: u64, pub modified: u64 }

/// The files under `ws` (links are skipped, not followed; so are `.git`, `node_modules` and `target`), sorted, at
/// most `MAX_FILES`.
pub fn list(ws: &Path) -> Vec<Entry> {
    fn walk(dir: &Path, rel: &str, depth: usize, out: &mut Vec<Entry>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            if out.len() >= MAX_FILES { return; }
            let (Ok(t), Some(name)) = (e.file_type(), e.file_name().to_str().map(String::from)) else { continue };
            if t.is_dir() && matches!(name.as_str(), ".git" | "node_modules" | "target") { continue; }
            let path = if rel.is_empty() { name } else { format!("{rel}/{name}") };
            if t.is_dir() && depth < 32 { walk(&e.path(), &path, depth + 1, out); }
            else if t.is_file() && let Ok(m) = e.metadata() {
                let modified = m.modified().ok().and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok()).map_or(0, |d| d.as_millis() as u64);
                out.push(Entry { path, bytes: m.len(), modified });
            }
        }
    }
    let mut out = Vec::new();
    walk(ws, "", 0, &mut out);
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

/// Files in `after` that are new or whose size or time differs from `before`.
pub fn changed(before: &[Entry], after: &[Entry]) -> Vec<Entry> {
    after.iter().filter(|a| !before.iter().any(|b| b == *a)).cloned().collect()
}

pub fn read(ws: &Path, rel: &str) -> R<Vec<u8>> {
    let p = inside(ws, rel)?;
    let missing = || ("404 Not Found", format!("no file {rel}"));
    if !std::fs::symlink_metadata(&p).is_ok_and(|m| m.is_file()) { return Err(missing()); }
    let f = std::fs::File::open(&p).map_err(|_| missing())?;
    let m = f.metadata().map_err(|_| missing())?;
    if !m.is_file() { return Err(missing()); }
    // The file opened must be the one checked: a command running meanwhile may have put a link in its place.
    #[cfg(unix)] {
        use std::os::unix::fs::MetadataExt;
        if !std::fs::symlink_metadata(&p).is_ok_and(|n| n.is_file() && n.ino() == m.ino() && n.dev() == m.dev()) { return bad("file path goes through a link"); }
    }
    if m.len() > MAX_FILE { return Err(("413 Content Too Large", "the file is over 32 MB".into())); }
    let mut b = Vec::new();
    f.take(MAX_FILE).read_to_end(&mut b).map_err(|e| ("500 Internal Server Error", e.to_string()))?;
    Ok(b)
}

/// Writes through a new file renamed into place, so a link at `rel` is replaced, never written through.
pub fn write(ws: &Path, rel: &str, b: &[u8]) -> R<u64> {
    if b.len() as u64 > MAX_FILE { return Err(("413 Content Too Large", "the file is over 32 MB".into())); }
    let p = inside(ws, rel)?;
    let io = |e: std::io::Error| ("500 Internal Server Error", format!("{rel}: {e}"));
    let dir = p.parent().unwrap();
    std::fs::create_dir_all(dir).map_err(io)?;
    inside(ws, rel)?;
    let tmp = dir.join(format!(".strata-{}.tmp", SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default().as_nanos()));
    let r = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp).and_then(|mut f| f.write_all(b)).and_then(|_| std::fs::rename(&tmp, &p));
    if r.is_err() { let _ = std::fs::remove_file(&tmp); }
    r.map_err(io)?;
    Ok(b.len() as u64)
}

/// Deletes one file or folder, or the whole workspace without `rel`. A link is removed, not followed.
pub fn delete(ws: &Path, rel: Option<&str>) -> R<()> {
    let p = match rel { Some(r) => inside(ws, r)?, None => ws.to_path_buf() };
    let r = match std::fs::symlink_metadata(&p) {
        Err(_) => return if rel.is_some() { Err(("404 Not Found", "no such file".into())) } else { Ok(()) },
        Ok(m) if m.is_dir() => std::fs::remove_dir_all(&p),
        Ok(_) => std::fs::remove_file(&p),
    };
    r.map_err(|e| ("500 Internal Server Error", e.to_string()))
}

/// What a finished process left.
struct Out { code: Option<i32>, out: Vec<u8>, err: Vec<u8>, cut: bool, late: bool }

/// Runs `docker args`: output past `cap` bytes per stream is read and dropped; past `limit` or when `stop` says so,
/// the container `name` is removed and the docker client killed.
fn exec(args: &[String], input: Option<&[u8]>, limit: Duration, cap: usize, name: Option<&str>, stop: &dyn Fn() -> bool) -> Result<Out, String> {
    let mut child = Command::new("docker").args(args).stdin(if input.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()
        .map_err(|e| if e.kind() == std::io::ErrorKind::NotFound { "Docker is not installed".to_string() } else { format!("cannot start docker: {e}") })?;
    if let (Some(i), Some(mut w)) = (input, child.stdin.take()) { let _ = w.write_all(i); }
    let drain = |r: Box<dyn Read + Send>| std::thread::spawn(move || {
        let mut r = r;
        let mut b = Vec::new();
        let _ = r.by_ref().take(cap as u64 + 1).read_to_end(&mut b);
        let _ = std::io::copy(&mut r, &mut std::io::sink());
        let cut = b.len() > cap;
        b.truncate(cap);
        (b, cut)
    });
    let (o, e) = (drain(Box::new(child.stdout.take().unwrap())), drain(Box::new(child.stderr.take().unwrap())));
    let end = Instant::now() + limit;
    let (mut late, mut n) = (false, 0u32);
    let status = loop {
        if let Ok(Some(s)) = child.try_wait() { break Some(s); }
        // `stop` (a closed connection) is looked at every 0.5 s.
        n += 1;
        if Instant::now() >= end || (n % 10 == 0 && stop()) {
            late = Instant::now() >= end;
            let _ = child.kill();
            let _ = child.wait();
            if let Some(name) = name {
                // Gone for sure before the workspace is free again: `rm -f` and then up to 10 s until docker no longer
                // knows the name (the timer inside the container kills it anyway).
                let quiet = |a: &[&str]| Command::new("docker").args(a).stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success());
                let _ = quiet(&["rm", "-f", name]);
                let t = Instant::now();
                while quiet(&["container", "inspect", name]) && t.elapsed() < Duration::from_secs(10) {
                    std::thread::sleep(Duration::from_millis(200));
                    let _ = quiet(&["rm", "-f", name]);
                }
            }
            break None;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let ((out, a), (err, b)) = (o.join().unwrap_or_default(), e.join().unwrap_or_default());
    Ok(Out { code: status.and_then(|s| s.code()), out, err, cut: a || b, late: late || status.is_none() })
}

fn last_line(b: &[u8]) -> String {
    String::from_utf8_lossy(b).lines().map(str::trim).rfind(|l| !l.is_empty()).unwrap_or("no message").to_string()
}

fn docker(args: &[&str], secs: u64) -> Result<Out, String> {
    exec(&args.iter().map(|s| s.to_string()).collect::<Vec<_>>(), None, Duration::from_secs(secs), MAX_OUTPUT, None, &|| false)
}

/// `{available, ready, image, error}`: docker answers, and the image is there.
pub fn status() -> Value {
    let image = image();
    let err = match docker(&["version", "--format", "{{.Server.Version}}"], 15) {
        Err(e) => Some(e),
        Ok(o) if o.late => Some("Docker does not answer".into()),
        Ok(o) if o.code != Some(0) => Some(format!("Docker does not answer: {}", last_line(&o.err))),
        Ok(_) => None,
    };
    let ready = err.is_none() && docker(&["image", "inspect", "--format", "{{.Id}}", &image], 15).is_ok_and(|o| o.code == Some(0));
    json!({"available": err.is_none(), "ready": ready, "image": image, "error": err})
}

/// Builds the runner image from the embedded Dockerfile, or pulls `STRATA_SANDBOX_IMAGE`. Takes minutes.
pub fn setup() -> R<()> {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let image = image();
    let args: Vec<String> = if image == DEFAULT_IMAGE { vec!["build".into(), "-t".into(), image.clone(), "-".into()] } else { vec!["pull".into(), image.clone()] };
    let o = exec(&args, (image == DEFAULT_IMAGE).then_some(DOCKERFILE.as_bytes()), Duration::from_secs(3600), MAX_OUTPUT, None, &|| false)
        .map_err(|e| ("502 Bad Gateway", e))?;
    if o.code != Some(0) { return Err(("502 Bad Gateway", format!("could not make the image {image}: {}", last_line(&o.err)))); }
    Ok(())
}

#[cfg(windows)]
fn windows_mount_path(path: &Path) -> Option<std::borrow::Cow<'_, str>> {
    use std::path::{Component, Prefix};

    let Component::Prefix(prefix) = path.components().next()? else { return None };
    if !path.is_absolute() { return None; }
    let source = path.to_str()?.strip_prefix(r"\\?\")?;
    match prefix.kind() {
        Prefix::VerbatimDisk(_) => Some(source.into()),
        Prefix::VerbatimUNC(_, _) => Some(format!(r"\\{}", source.strip_prefix(r"UNC\")?).into()),
        _ => None,
    }
}

/// Use an ordinary Windows mount path only after it resolves to the same canonical source.
fn docker_bind_source(path: &Path) -> std::borrow::Cow<'_, str> {
    #[cfg(windows)]
    if let Some(source) = windows_mount_path(path)
        && std::fs::canonicalize(source.as_ref()).is_ok_and(|canonical| canonical == path)
    {
        return source;
    }
    path.to_string_lossy()
}

/// The `docker run` arguments for one command: no network (unless `net`), read-only root, no capabilities, no new
/// privileges, a non-root user, CPU, memory, process and /tmp limits, files up to 32 MB, and a kill inside the
/// container `timeout` + 2 seconds in, in case this process is gone by then. `git` (from [`git_mount`]) are the
/// folder's `.git` entries (real path, path in the folder), mounted read-only: a command cannot add a hook or a config
/// that git on this computer would run later.
pub fn docker_args(name: &str, image: &str, ws: &Path, user: Option<(u32, u32)>, net: bool, git: &[(PathBuf, String)], timeout: u64, command: &str) -> Vec<String> {
    let mut a: Vec<String> = ["run", "--rm", "--init", "--pull", "never", "--name", name].map(String::from).into();
    if !net { a.extend(["--network", "none"].map(String::from)); }
    let (u, g) = user.unwrap_or((65534, 65534));
    let q = |s: &str| s.replace('"', "\"\"");
    let src = q(&docker_bind_source(ws));
    a.extend([
        "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true", "--pids-limit", "128", "--memory", "512m",
        "--memory-swap", "512m", "--cpus", "1", "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m", "--workdir", "/workspace",
        "--env", "HOME=/tmp", "--stop-timeout", "1",
    ].map(String::from));
    a.extend(["--user".into(), format!("{u}:{g}"), "--mount".into(), format!("type=bind,\"src={src}\",dst=/workspace")]);
    for (g, rel) in git { a.extend(["--mount".into(), format!("type=bind,\"src={}\",\"dst=/workspace/{}\",readonly", q(&docker_bind_source(g)), q(rel))]); }
    a.extend([image.into(), "/bin/sh".into(), "-c".into(),
        format!("ulimit -f 65536; (sleep {}; kill -9 -1) >/dev/null 2>&1 & exec /bin/sh -c \"$1\"", timeout + 2), "sh".into(), command.into()]);
    a
}

/// Most `.git` entries one folder may hold (each is one read-only mount).
const MAX_GITS: usize = 64;

/// Every `.git` in folder `ws`, at any depth, to mount read-only: (real path, path in the folder). Only real folders
/// and files whose real path is that same place in `ws`. Refused when one is a link (docker would mount what it points
/// to, anywhere on this computer), or when there are more than `MAX_GITS`.
pub fn git_mount(ws: &Path) -> R<Vec<(PathBuf, String)>> {
    let Ok(w) = std::fs::canonicalize(ws) else { return Ok(Vec::new()) };
    let mut out = Vec::new();
    for g in gits(ws, Some(Duration::from_secs(2)))? {
        let Ok(m) = std::fs::symlink_metadata(&g) else { continue };
        if m.file_type().is_symlink() { return bad("this folder's .git is a link, remove it first"); }
        if !m.is_dir() && !m.is_file() { continue; }
        // Fail closed: a .git that cannot be mounted read-only at its own place refuses the command.
        let odd = || bad("this folder has a .git in a folder whose name cannot be mounted; rename that folder");
        let (Ok(c), Ok(rel)) = (std::fs::canonicalize(&g), g.strip_prefix(ws)) else { return odd() };
        if c != w.join(rel) { return odd(); }
        // Names that are not UTF-8, or (outside Windows) hold a backslash, would mount somewhere else.
        let Some(r) = rel.to_str().filter(|r| cfg!(windows) || !r.contains('\\')) else { return odd() };
        if out.len() >= MAX_GITS { return bad("this folder has more than 64 .git folders"); }
        out.push((c, r.replace('\\', "/")));
    }
    Ok(out)
}

/// Every entry named `.git` (any case: a Windows folder sees `.GIT` as the same) under `ws`, at any depth. Links are
/// not followed, a `.git` is not walked into. With a `limit`, a walk that takes longer is refused, not cut short.
fn gits(ws: &Path, limit: Option<Duration>) -> R<Vec<PathBuf>> {
    let (mut out, mut todo, t) = (Vec::new(), vec![ws.to_path_buf()], Instant::now());
    while let Some(d) = todo.pop() {
        if limit.is_some_and(|l| t.elapsed() > l) { return bad("this folder is too big to check for .git folders; use a smaller folder"); }
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            if e.file_name().to_str().is_some_and(|n| n.eq_ignore_ascii_case(".git")) { out.push(e.path()); }
            else if e.file_type().is_ok_and(|t| t.is_dir()) { todo.push(e.path()); }
        }
    }
    Ok(out)
}

/// What tells one `.git` from another after a command: on Unix the device and inode, so a .git moved to a new path is
/// still known and one put at an old path in place of the real one is not. Elsewhere the path.
#[derive(PartialEq)]
#[cfg_attr(not(unix), allow(dead_code))]
enum GitId { Ino(u64, u64), Path(PathBuf) }

fn git_id(g: &Path) -> Option<GitId> {
    let m = std::fs::symlink_metadata(g).ok()?;
    #[cfg(unix)]
    { use std::os::unix::fs::MetadataExt; if !m.file_type().is_symlink() { return Some(GitId::Ino(m.dev(), m.ino())); } }
    let _ = m;
    Some(GitId::Path(g.to_path_buf()))
}

fn git_ids(ws: &Path) -> R<Vec<GitId>> { Ok(gits(ws, None)?.iter().filter_map(|g| git_id(g)).collect()) }

/// Removes each `.git` under `ws` that is not one of `before`: in a folder on this computer git would later run its
/// hooks and config. A .git that was there before (read-only to the command) is kept even when moved. Links are
/// removed, never followed. True when something was removed.
fn drop_new_git(ws: &Path, before: &[GitId]) -> bool {
    let mut gone = false;
    // No time limit here: after a command every new .git must go.
    for g in gits(ws, None).unwrap_or_default() {
        if git_id(&g).is_some_and(|i| before.contains(&i)) { continue; }
        let Ok(m) = std::fs::symlink_metadata(&g) else { continue };
        let _ = if m.is_dir() { std::fs::remove_dir_all(&g) } else { std::fs::remove_file(&g) };
        gone = true;
    }
    gone
}

/// Runs `command` for `chat` in a new container: `{exit_code, stdout, stderr, timed_out, truncated, files}`, where
/// `files` are those the command created or changed.
pub fn run(root: &Path, chat: &str, command: &str, timeout: Option<u64>, stop: &dyn Fn() -> bool) -> R<Value> {
    if command.trim().is_empty() || command.len() > MAX_COMMAND { return bad("command must be 1 to 16384 bytes"); }
    if command.contains('\0') { return bad("command has a NUL byte"); }
    let ws = workspace(root, chat)?;
    let real = !ws.starts_with(root.join("workspaces"));   // a folder on this computer
    // Held until the container is gone: `exec` returns only after that.
    let _busy = Busy::run(&lock_key(&ws))?;
    std::fs::create_dir_all(&ws).map_err(|e| ("500 Internal Server Error", format!("{}: {e}", ws.display())))?;
    let ws = std::path::absolute(&ws).unwrap_or(ws);
    // Files belong to the user who runs the server: the owner of the folder just made.
    #[cfg(unix)]
    let user = { use std::os::unix::fs::MetadataExt; std::fs::metadata(&ws).ok().map(|m| (m.uid(), m.gid())).filter(|u| u.0 != 0) };
    #[cfg(not(unix))]
    let user = None;
    let secs = timeout.unwrap_or(DEFAULT_TIMEOUT).clamp(1, MAX_TIMEOUT);
    let net = std::env::var("STRATA_SANDBOX_NET").as_deref() == Ok("1");
    let name = format!("strata-sandbox-{chat}-{}", SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default().as_nanos());
    let before = list(&ws);
    let git = git_mount(&ws)?;
    let had = if real { git_ids(&ws)? } else { Vec::new() };
    let args = docker_args(&name, &image(), &ws, user, net, &git, secs, command);
    crate::detail!("sandbox: docker {}", args.join(" "));
    let started = Instant::now();
    // A few seconds more than the command's own time: a new container takes a moment to start.
    let o = exec(&args, None, Duration::from_secs(secs + 5), MAX_OUTPUT, Some(&name), stop).map_err(|e| ("502 Bad Gateway", e))?;
    // 137: killed by the timer inside the container.
    let timed_out = o.late || (o.code == Some(137) && started.elapsed() >= Duration::from_secs(secs));
    let mut err = String::from_utf8_lossy(&o.err).into_owned();
    if real && drop_new_git(&ws, &had) {
        if !err.is_empty() && !err.ends_with('\n') { err.push('\n'); }
        err.push_str(".git cannot be made in a folder on this computer: it was removed\n");
    }
    let files: Vec<_> = changed(&before, &list(&ws)).into_iter().map(|e| json!({"path": e.path, "bytes": e.bytes})).collect();
    Ok(json!({"exit_code": if o.late { None } else { o.code }, "stdout": String::from_utf8_lossy(&o.out), "stderr": err,
        "timed_out": timed_out, "truncated": o.cut, "files": files}))
}

/// A route this module answers.
pub fn route(method: &str, route: &str) -> bool {
    matches!((method, route), ("GET", "/api/sandbox" | "/api/sandbox/files" | "/api/sandbox/file")
        | ("POST", "/api/sandbox/setup" | "/api/sandbox/run" | "/api/sandbox/file" | "/api/sandbox/delete"))
}

/// The value of `key` in the query string, percent-decoded.
pub fn query(path: &str, key: &str) -> Option<String> {
    let v = path.split_once('?')?.1.split('&').find_map(|kv| kv.strip_prefix(key)?.strip_prefix('='))?;
    let (b, mut out, mut i) = (v.as_bytes(), Vec::new(), 0);
    while i < b.len() {
        match b[i] {
            b'%' => { out.push(u8::from_str_radix(v.get(i + 1..i + 3)?, 16).ok()?); i += 3; }
            b'+' => { out.push(b' '); i += 1; }
            c => { out.push(c); i += 1; }
        }
    }
    String::from_utf8(out).ok()
}

/// A type a browser will not run as a page or script: images it can show, text, else bytes.
pub fn content_type(path: &str) -> &'static str {
    let ext = path.rsplit_once('.').map_or(String::new(), |(_, e)| e.to_ascii_lowercase());
    match ext.as_str() {
        "png" => "image/png", "jpg" | "jpeg" => "image/jpeg", "gif" => "image/gif", "webp" => "image/webp",
        "txt" | "md" | "csv" | "tsv" | "json" | "py" | "rs" | "js" | "ts" | "c" | "h" | "cpp" | "go" | "java" | "sh" | "toml" | "yaml" | "yml"
        | "log" | "html" | "htm" | "svg" | "css" | "xml" => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// Answers one sandbox request (the caller has checked who may ask): status, the head lines after the status line
/// (each ending in CRLF) and the body. `stop` tells a run that the client has gone.
pub fn answer(root: &Path, method: &str, path: &str, body: &[u8], stop: &dyn Fn() -> bool) -> (&'static str, String, Vec<u8>) {
    let js = |st: &'static str, v: Value| (st, "Content-Type: application/json\r\n".to_string(), v.to_string().into_bytes());
    let route = path.split('?').next().unwrap_or_default();
    let v: Value = serde_json::from_slice(body).unwrap_or_default();
    let s = |k: &str| v[k].as_str().unwrap_or_default().to_string();
    let r: R<(&'static str, String, Vec<u8>)> = (|| {
    // File routes wait their turn behind a running command of the same chat (409).
    let _busy = match (method, route) {
        ("GET", "/api/sandbox/files" | "/api/sandbox/file") => Some(Busy::file(&lock_key(&workspace(root, &query(path, "chat").unwrap_or_default())?))?),
        ("POST", "/api/sandbox/file" | "/api/sandbox/delete") => Some(Busy::file(&lock_key(&workspace(root, &s("chat"))?))?),
        _ => None,
    };
    Ok(match (method, route) {
        ("GET", "/api/sandbox") => js("200 OK", status()),
        ("POST", "/api/sandbox/setup") => { setup()?; js("200 OK", json!({"ready": true})) }
        ("POST", "/api/sandbox/run") => js("200 OK", run(root, &s("chat"), &s("command"), v["timeout_seconds"].as_u64(), stop)?),
        ("GET", "/api/sandbox/files") => {
            let ws = workspace(root, &query(path, "chat").unwrap_or_default())?;
            js("200 OK", json!({"files": list(&ws).into_iter().map(|e| json!({"path": e.path, "bytes": e.bytes, "modified": e.modified})).collect::<Vec<_>>()}))
        }
        ("GET", "/api/sandbox/file") => {
            let (ws, rel) = (workspace(root, &query(path, "chat").unwrap_or_default())?, query(path, "path").unwrap_or_default());
            let b = read(&ws, &rel)?;
            // nosniff and the sandbox policy: a file a model wrote never runs script in the page's origin.
            ("200 OK", format!("Content-Type: {}\r\nX-Content-Type-Options: nosniff\r\nContent-Security-Policy: sandbox\r\nContent-Disposition: attachment\r\n", content_type(&rel)), b)
        }
        ("POST", "/api/sandbox/file") => {
            let ws = workspace(root, &s("chat"))?;
            let b = match (v["content"].as_str(), v["base64"].as_str()) {
                (Some(t), _) => t.as_bytes().to_vec(),
                (None, Some(b)) => { use base64::Engine; base64::engine::general_purpose::STANDARD.decode(b).or_else(|_| bad("base64 does not decode"))? }
                _ => return bad("give content or base64"),
            };
            js("200 OK", json!({"bytes": write(&ws, &s("path"), &b)?}))
        }
        ("POST", "/api/sandbox/delete") => {
            let ws = workspace(root, &s("chat"))?;
            // A folder on this computer is never emptied whole; its files one at a time are fine.
            if v["path"].is_null() && !ws.starts_with(root.join("workspaces")) { return bad("a folder on this computer is never deleted whole"); }
            delete(&ws, v["path"].as_str())?;
            js("200 OK", json!({"deleted": true}))
        }
        _ => js("404 Not Found", json!({"error": {"message": "no such route", "type": "not_found_error"}})),
    })})();
    r.unwrap_or_else(|(st, m)| {
        let ty = if st.starts_with('4') { "invalid_request_error" } else { "server_error" };
        js(st, json!({"error": {"message": m, "type": ty}}))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_and_paths() {
        for id in ["abc123", "k3j4h5g6f7d8s9a0", &"a".repeat(40)] { assert!(chat_ok(id), "{id}"); }
        for id in ["", "abc12", "ABC123", "abc-123", "../etc", "abc 123", &"a".repeat(41)] { assert!(!chat_ok(id), "{id}"); }
        for p in ["a.txt", "src/main.py", "a/b/c.d", ".hidden", "cone.txt/com10"] { assert!(path_ok(p), "{p}"); }
        for p in ["", "/etc/passwd", "../x", "a/../x", "a//b", "a/./b", "a/", "x\0y", "a\\b", "C:/x", "C:x", "\\\\srv\\s", "a:stream",
            "NUL", "con.txt", "a/COM1", "a./b", "a ", "x.txt.", "lpt9.log", "a\nb", &"a".repeat(513)] { assert!(!path_ok(p), "{p:?}"); }
        for p in [".git/hooks/pre-commit", "a/.GIT/config", ".git", ".git./config", ".git /x", "GIT~1/config"] { assert!(inside(Path::new("/w"), p).is_err(), "{p}"); }
        assert!(inside(Path::new("/w"), ".gitignore").is_ok());
        assert_eq!(query("/f?chat=abc123&path=a%2Fb+c.txt", "path").as_deref(), Some("a/b c.txt"));
        assert_eq!(query("/f?chat=abc123", "path"), None);
        assert_eq!(query("/f?path=%zz", "path"), None);
        for p in ["a.html", "b.SVG", "c.htm", "d.xhtml", "e", "f.pdf"] { assert!(!content_type(p).contains("html") && !content_type(p).contains("svg"), "{p}"); }
    }

    #[test]
    fn project_folders() {
        let t = std::env::temp_dir().join(format!("strata-sbx-proj-{}", std::process::id()));
        let (root, real) = (t.join("store"), t.join("real"));
        let _ = std::fs::remove_dir_all(&t);
        std::fs::create_dir_all(real.join("node_modules/x")).unwrap();
        std::fs::create_dir_all(real.join(".git")).unwrap();
        std::fs::create_dir_all(root.join("projects")).unwrap();
        std::fs::write(real.join("a.txt"), "a").unwrap();
        std::fs::write(real.join("node_modules/x/b.js"), "b").unwrap();
        std::fs::write(real.join(".git/HEAD"), "h").unwrap();
        // A plain key and a project without a folder: the managed folder.
        assert_eq!(workspace(&root, "proj0001").unwrap(), root.join("workspaces/proj0001"));
        std::fs::write(root.join("projects/proj0001.json"), json!({"folder": ""}).to_string()).unwrap();
        assert_eq!(workspace(&root, "proj0001").unwrap(), root.join("workspaces/proj0001"));
        // A project with a folder on this computer: that folder, with the heavy folders left out of the list.
        let rc = std::fs::canonicalize(&real).unwrap();
        std::fs::write(root.join("projects/proj0002.json"), json!({"folder": rc}).to_string()).unwrap();
        assert_eq!(workspace(&root, "proj0002").unwrap(), rc);
        assert_eq!(list(&rc).iter().map(|e| e.path.as_str()).collect::<Vec<_>>(), ["a.txt"]);
        // Refused: the disk root, home, the store, inside it, around it, a file, a relative path; checked again on use.
        let home = std::env::var(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).unwrap();
        let disk_root = rc.ancestors().last().unwrap().display().to_string();
        for f in [disk_root.clone(), home, root.display().to_string(), root.join("projects").display().to_string(), t.display().to_string(),
            real.join("a.txt").display().to_string(), "real".into()] { assert!(real_folder(&root, &f).is_err(), "{f}"); }
        std::fs::write(root.join("projects/proj0003.json"), json!({"folder": disk_root}).to_string()).unwrap();
        assert!(workspace(&root, "proj0003").is_err());
        // The whole folder is never deleted through the route; one file is.
        let no = || false;
        let del = |b: Value| answer(&root, "POST", "/api/sandbox/delete", b.to_string().as_bytes(), &no).0;
        assert_eq!(del(json!({"chat": "proj0002"})), "400 Bad Request");
        assert_eq!(del(json!({"chat": "proj0002", "path": "a.txt"})), "200 OK");
        assert!(rc.exists() && !rc.join("a.txt").exists() && rc.join(".git/HEAD").exists());
        std::fs::create_dir_all(root.join("workspaces/proj0001")).unwrap();
        assert_eq!(del(json!({"chat": "proj0001"})), "200 OK");
        assert!(!root.join("workspaces/proj0001").exists());
        // The lock key is the folder's real path: two names of one folder (a link) share one lock.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&rc, t.join("link")).unwrap();
            assert_eq!(lock_key(&t.join("link")), lock_key(&rc));
            assert_eq!(lock_key(&t.join("link/new/x")), rc.join("new/x").to_string_lossy());
            let _b = Busy::run(&lock_key(&rc)).unwrap();
            assert_eq!(Busy::file(&lock_key(&t.join("link"))).err().unwrap().0, "409 Conflict");
        }
        let _ = std::fs::remove_dir_all(&t);
    }

    #[cfg(unix)]
    #[test]
    fn git_mounts_only_a_real_git() {
        let t = std::env::temp_dir().join(format!("strata-sbx-git-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&t);
        let ws = |n: &str| { let w = t.join(n); std::fs::create_dir_all(&w).unwrap(); std::fs::canonicalize(w).unwrap() };
        let (none, dir, file, link) = (ws("none"), ws("dir"), ws("file"), ws("link"));
        std::fs::create_dir(dir.join(".git")).unwrap();
        std::fs::write(file.join(".git"), "gitdir: /elsewhere").unwrap();
        std::os::unix::fs::symlink("/etc", link.join(".git")).unwrap();
        assert_eq!(git_mount(&none).unwrap(), []);
        assert_eq!(git_mount(&dir).unwrap(), [(dir.join(".git"), ".git".into())]);
        assert_eq!(git_mount(&file).unwrap(), [(file.join(".git"), ".git".into())]);
        assert_eq!(git_mount(&link).unwrap_err().1, "this folder's .git is a link, remove it first");
        // A .git a command made is removed (a link without following it); one that was there stays.
        let had = git_ids(&dir).unwrap();
        assert!(!drop_new_git(&dir, &had) && dir.join(".git").exists());
        assert!(drop_new_git(&dir, &[]) && !dir.join(".git").exists());
        assert!(drop_new_git(&link, &[]) && std::fs::symlink_metadata(link.join(".git")).is_err() && Path::new("/etc").is_dir());
        assert!(!drop_new_git(&none, &[]));
        // At any depth: a/b/.git made by a command is removed, a .git that was there stays.
        std::fs::create_dir_all(none.join("old/.git")).unwrap();
        let had = git_ids(&none).unwrap();
        std::fs::create_dir_all(none.join("a/b/.git/hooks")).unwrap();
        std::os::unix::fs::symlink("/etc", none.join("a/.git")).unwrap();
        assert!(drop_new_git(&none, &had));
        assert!(!none.join("a/b/.git").exists() && std::fs::symlink_metadata(none.join("a/.git")).is_err());
        assert!(none.join("old/.git").is_dir() && none.join("a/b").is_dir());
        // A .GIT is a .git; nested ones (submodules) are mounted too, each read-only; a nested link is refused.
        std::fs::create_dir_all(none.join("a/b/.GIT")).unwrap();
        let mut m = git_mount(&none).unwrap();
        m.sort();
        assert_eq!(m, [(none.join("a/b/.GIT"), "a/b/.GIT".into()), (none.join("old/.git"), "old/.git".into())]);
        let old = [git_id(&none.join("old/.git")).unwrap()];
        assert!(drop_new_git(&none, &old) && !none.join("a/b/.GIT").exists());
        // A .git moved away is kept; a new one put at its old path is removed.
        std::fs::create_dir_all(none.join("swap/.git")).unwrap();
        let had = git_ids(&none).unwrap();
        std::fs::rename(none.join("swap"), none.join("moved")).unwrap();
        std::fs::create_dir_all(none.join("swap/.git/hooks")).unwrap();
        assert!(drop_new_git(&none, &had) && !none.join("swap/.git").exists() && none.join("moved/.git").is_dir());
        std::fs::remove_dir_all(none.join("moved")).unwrap();
        std::fs::remove_dir_all(none.join("swap")).unwrap();
        // A .git under a name that would mount elsewhere is refused.
        std::fs::create_dir_all(none.join("x\\y/.git")).unwrap();
        assert!(git_mount(&none).unwrap_err().1.contains("cannot be mounted"));
        std::fs::remove_dir_all(none.join("x\\y")).unwrap();
        // APFS on macOS rejects non-UTF-8 filenames at the VFS layer (EILSEQ); exercise when the filesystem allows them.
        {
            use std::os::unix::ffi::OsStrExt;
            let bad = none.join(std::ffi::OsStr::from_bytes(b"\xff"));
            if std::fs::create_dir_all(bad.join(".git")).is_ok() {
                assert!(git_mount(&none).unwrap_err().1.contains("cannot be mounted"));
                std::fs::remove_dir_all(&bad).unwrap();
            }
        }
        std::os::unix::fs::symlink("/etc", none.join("old/sub")).unwrap();
        std::fs::create_dir_all(none.join("deep")).unwrap();
        std::os::unix::fs::symlink("/etc", none.join("deep/.git")).unwrap();
        assert_eq!(git_mount(&none).unwrap_err().1, "this folder's .git is a link, remove it first");
        std::fs::remove_file(none.join("deep/.git")).unwrap();
        // More than 64: refused.
        for i in 0..65 { std::fs::create_dir_all(none.join(format!("many/{i}/.git"))).unwrap(); }
        assert_eq!(git_mount(&none).unwrap_err().1, "this folder has more than 64 .git folders");
        // Walked in full, never cut short: a .git past many folders is still found; a walk over its time is refused.
        for i in 0..1500 { std::fs::create_dir_all(none.join(format!("wide/{i}"))).unwrap(); }
        std::fs::create_dir_all(none.join("wide/1499/.git")).unwrap();
        assert!(gits(&none, None).unwrap().contains(&none.join("wide/1499/.git")));
        assert_eq!(gits(&none, Some(Duration::ZERO)).unwrap_err().1, "this folder is too big to check for .git folders; use a smaller folder");
        let _ = std::fs::remove_dir_all(&t);
    }

    #[cfg(unix)]
    #[test]
    fn real_folder_refusals() {
        // The store outside /tmp: a folder around the store is refused for that reason alone.
        let root = std::env::current_dir().unwrap().join(format!("target/strata-sbx-refuse-{}", std::process::id()));
        let home = std::fs::canonicalize(std::env::var("HOME").unwrap()).unwrap();
        let code = if home.join("Code").is_dir() { home.join("Code") } else { home.clone() };
        let (ok, hidden) = (code.join(format!("strata-refuse-test-{}", std::process::id())), home.join(format!(".strata-refuse-test-{}", std::process::id())));
        let scratch = std::env::temp_dir().join(format!("strata-refuse-tmp-{}", std::process::id()));
        for d in [&root, &ok, &hidden.join("sub"), &scratch] { std::fs::create_dir_all(d).unwrap(); }
        let why = |f: &Path| real_folder(&root, &f.to_string_lossy()).err().map(|e| e.1).unwrap_or_default();
        // Home, every folder around it, hidden folders of home and what is inside them.
        for a in home.ancestors() { assert!(!why(a).is_empty(), "{}", a.display()); }
        for f in [hidden.clone(), hidden.join("sub")] { assert!(why(&f).contains("hidden"), "{}", f.display()); }
        // System folders and folders inside them.
        for f in ["/etc", "/usr", "/usr/lib", "/bin", "/var", "/var/tmp", "/proc/self", "/sys", "/dev", "/boot", "/run", "/opt"] {
            if Path::new(f).is_dir() { assert!(!why(Path::new(f)).is_empty(), "{f}"); }
        }
        // Shared temporary roots themselves are refused, while proper subdirectories inside /tmp are allowed.
        for f in ["/tmp", "/private/tmp", "/var/tmp"] {
            if Path::new(f).is_dir() {
                assert!(!why(Path::new(f)).is_empty(), "{f} root itself must be refused");
            }
        }
        let tmp_sub = PathBuf::from("/tmp").join(format!("strata-refuse-sub-{}", std::process::id()));
        std::fs::create_dir_all(&tmp_sub).unwrap();
        // A normal folder under home, a scratch folder under the OS temp dir, and a subfolder inside /tmp are fine.
        for f in [&ok, &scratch, &tmp_sub] {
            assert_eq!(real_folder(&root, &f.to_string_lossy()).ok(), std::fs::canonicalize(f).ok(), "{}", f.display());
        }
        for d in [&root, &ok, &hidden, &scratch, &tmp_sub] { let _ = std::fs::remove_dir_all(d); }
    }

    #[cfg(unix)]
    #[test]
    fn real_folder_ignores_evil_home_env() {
        let root = std::env::current_dir().unwrap().join(format!("target/strata-sbx-home-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        if std::env::var_os("STRATA_SANDBOX_HOME_CHILD").is_some() {
            assert!(real_folder(&root, "/etc").is_err(), "HOME=/etc must not allow /etc");
            if let Ok(rd) = std::fs::read_dir("/etc") {
                let mut checked = 0usize;
                for entry in rd.flatten() {
                    if entry.file_type().is_ok_and(|t| t.is_dir()) {
                        let p = entry.path();
                        assert!(
                            real_folder(&root, &p.to_string_lossy()).is_err(),
                            "HOME=/etc must not allow system subfolder {}",
                            p.display()
                        );
                        checked += 1;
                        if checked >= 3 { break; }
                    }
                }
                assert!(checked > 0, "expected at least one subdirectory under /etc");
            }
            if Path::new("/usr/lib").is_dir() {
                assert!(real_folder(&root, "/usr/lib").is_err(), "HOME=/usr must not allow /usr/lib");
            }
            let _ = std::fs::remove_dir_all(&root);
            return;
        }
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        assert!(unix_pw_dir().is_some(), "getpwuid_r should resolve current user home directory");
        let exe = std::env::current_exe().unwrap();
        for evil in ["/etc", "/usr"] {
            let status = Command::new(&exe)
                .args(["--exact", "sandbox::tests::real_folder_ignores_evil_home_env"])
                .env("STRATA_SANDBOX_HOME_CHILD", "1")
                .env("HOME", evil)
                .status()
                .unwrap();
            assert!(status.success(), "child test failed with HOME={evil}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn real_folder_ignores_tmpdir_and_rejects_temp_root() {
        let root = std::env::current_dir().unwrap().join(format!("target/strata-sbx-tmpdir-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        if std::env::var_os("STRATA_SANDBOX_TMPDIR_CHILD").is_some() {
            assert!(real_folder(&root, "/etc").is_err(), "TMPDIR=/etc must not allow /etc");
            assert!(real_folder(&root, "/var").is_err(), "TMPDIR=/var must not allow /var");
            if Path::new("/var/log").is_dir() {
                assert!(real_folder(&root, "/var/log").is_err(), "TMPDIR=/var must not allow /var/log");
            }
            for base in ["/etc", "/var"] {
                if let Ok(rd) = std::fs::read_dir(base) {
                    let mut checked = 0usize;
                    for entry in rd.flatten() {
                        if entry.file_type().is_ok_and(|t| t.is_dir()) {
                            let p = entry.path();
                            assert!(
                                real_folder(&root, &p.to_string_lossy()).is_err(),
                                "TMPDIR={base} must not allow system subfolder {}",
                                p.display()
                            );
                            checked += 1;
                            if checked >= 3 { break; }
                        }
                    }
                    assert!(checked > 0, "expected at least one subdirectory under {base}");
                }
            }
            let _ = std::fs::remove_dir_all(&root);
            return;
        }
        #[cfg(target_os = "macos")]
        {
            let tmp = macos_user_temp_dir().expect("macOS user temp dir");
            assert!(real_folder(&root, &tmp.to_string_lossy()).is_err(), "mounting macOS temp root itself must be refused");
            let sub = tmp.join(format!("strata-sbx-sub-{}", std::process::id()));
            std::fs::create_dir_all(&sub).unwrap();
            assert_eq!(real_folder(&root, &sub.to_string_lossy()).ok(), std::fs::canonicalize(&sub).ok());
            let _ = std::fs::remove_dir_all(&sub);
        }
        let exe = std::env::current_exe().unwrap();
        for evil in ["/etc", "/var"] {
            let status = Command::new(&exe)
                .args(["--exact", "sandbox::tests::real_folder_ignores_tmpdir_and_rejects_temp_root"])
                .env("STRATA_SANDBOX_TMPDIR_CHILD", "1")
                .env("TMPDIR", evil)
                .status()
                .unwrap();
            assert!(status.success(), "child test failed with TMPDIR={evil}");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn real_folder_macos_system_roots_and_temp_subdirs() {
        let root = std::env::current_dir().unwrap().join(format!("target/strata-sbx-macos-{}", std::process::id()));
        let tmp_sub = PathBuf::from("/tmp").join(format!("strata-sbx-macos-tmp-{}", std::process::id()));
        let user_tmp = macos_user_temp_dir().expect("macOS user temp dir");
        let user_tmp_sub = user_tmp.join(format!("strata-sbx-macos-utmp-{}", std::process::id()));
        for d in [&root, &tmp_sub, &user_tmp_sub] { std::fs::create_dir_all(d).unwrap(); }
        for f in ["/private", "/private/etc", "/private/var", "/private/tmp", "/System", "/Library", "/Applications"] {
            assert!(real_folder(&root, f).is_err(), "macOS system path {f} must be refused");
        }
        for f in ["/System/Library", "/Library/Logs", "/private/var/log"] {
            if Path::new(f).is_dir() {
                assert!(real_folder(&root, f).is_err(), "macOS system subdir {f} must be refused");
            }
        }
        assert!(real_folder(&root, &user_tmp.to_string_lossy()).is_err(), "macOS user temp root itself must be refused");
        let tmp_sub_canon = std::fs::canonicalize(&tmp_sub).unwrap();
        assert_eq!(real_folder(&root, &tmp_sub.to_string_lossy()).ok().as_ref(), Some(&tmp_sub_canon));
        assert_eq!(real_folder(&root, &tmp_sub_canon.to_string_lossy()).ok().as_ref(), Some(&tmp_sub_canon));
        let user_tmp_sub_canon = std::fs::canonicalize(&user_tmp_sub).unwrap();
        assert_eq!(real_folder(&root, &user_tmp_sub.to_string_lossy()).ok().as_ref(), Some(&user_tmp_sub_canon));
        for d in [&root, &tmp_sub, &user_tmp_sub] { let _ = std::fs::remove_dir_all(d); }
    }

    #[test]
    fn files_round_trip_and_diff() {
        let ws = std::env::temp_dir().join(format!("strata-sandbox-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ws);
        assert_eq!(write(&ws, "a/b.txt", b"hi").unwrap(), 2);
        assert_eq!(read(&ws, "a/b.txt").unwrap(), b"hi");
        let before = list(&ws);
        assert_eq!(before.iter().map(|e| (e.path.as_str(), e.bytes)).collect::<Vec<_>>(), [("a/b.txt", 2)]);
        write(&ws, "c.txt", b"x").unwrap();
        write(&ws, "a/b.txt", b"hello").unwrap();
        let ch: Vec<_> = changed(&before, &list(&ws)).into_iter().map(|e| e.path).collect();
        assert_eq!(ch, ["a/b.txt", "c.txt"]);
        assert!(changed(&list(&ws), &list(&ws)).is_empty());
        assert_eq!(read(&ws, "nope").unwrap_err().0, "404 Not Found");
        assert_eq!(read(&ws, "a").unwrap_err().0, "404 Not Found");
        delete(&ws, Some("a")).unwrap();
        assert_eq!(list(&ws).len(), 1);
        delete(&ws, None).unwrap();
        assert!(!ws.exists());
    }

    #[cfg(unix)]
    #[test]
    fn links_are_never_followed() {
        let base = std::env::temp_dir().join(format!("strata-sandbox-link-{}", std::process::id()));
        let (ws, outside) = (base.join("ws"), base.join("outside"));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("secret"), "s").unwrap();
        std::os::unix::fs::symlink(outside.join("secret"), ws.join("f")).unwrap();
        std::os::unix::fs::symlink(&outside, ws.join("d")).unwrap();
        assert!(read(&ws, "f").is_err());
        assert!(read(&ws, "d/secret").is_err());
        assert!(write(&ws, "d/new", b"x").is_err());
        assert!(!outside.join("new").exists());
        assert!(list(&ws).is_empty());
        // Writing at a link's name replaces the link; deleting a link removes the link.
        write(&ws, "f", b"x").unwrap();
        assert!(std::fs::symlink_metadata(ws.join("f")).unwrap().is_file());
        delete(&ws, Some("d")).unwrap();
        assert!(outside.join("secret").exists());
        delete(&ws, None).unwrap();
        assert_eq!(std::fs::read_to_string(outside.join("secret")).unwrap(), "s");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[cfg(windows)]
    #[test]
    fn windows_docker_bind_paths() {
        for (canonical, ordinary) in [
            (r"\\?\C:\project, notes", r"C:\project, notes"),
            (r"\\?\UNC\server\share\project", r"\\server\share\project"),
        ] {
            assert_eq!(windows_mount_path(Path::new(canonical)).as_deref(), Some(ordinary));
        }
        assert!(windows_mount_path(Path::new(r"C:\project")).is_none());

        let canonical = std::fs::canonicalize(env!("CARGO_MANIFEST_DIR")).unwrap();
        let ordinary = windows_mount_path(&canonical).unwrap();
        assert_eq!(docker_bind_source(&canonical), ordinary);

        let alternate = PathBuf::from(format!(r"{}\.", canonical.display()));
        let normalized = windows_mount_path(&alternate).unwrap();
        assert_eq!(std::fs::canonicalize(normalized.as_ref()).unwrap(), canonical);
        assert_ne!(alternate, canonical);
        assert_eq!(docker_bind_source(&alternate), alternate.to_str().unwrap());
    }

    #[test]
    fn docker_args_lock_the_container_down() {
        let a = docker_args("n", "img", Path::new("/w,s"), Some((1000, 1000)), false, &[], 20, "echo hi");
        let has = |k: &str, v: &str| a.windows(2).any(|w| w[0] == k && w[1] == v);
        for (k, v) in [("--network", "none"), ("--cap-drop", "ALL"), ("--security-opt", "no-new-privileges:true"), ("--user", "1000:1000"), ("--pull", "never"),
            ("--pids-limit", "128"), ("--memory", "512m"), ("--memory-swap", "512m"), ("--cpus", "1"), ("--tmpfs", "/tmp:rw,noexec,nosuid,size=64m"),
            ("--mount", "type=bind,\"src=/w,s\",dst=/workspace"), ("--name", "n")] {
            assert!(has(k, v), "{k} {v}: {a:?}");
        }
        for f in ["--read-only", "--rm", "--init"] { assert!(a.iter().any(|x| x == f), "{f}"); }
        assert!(!a.iter().any(|x| x == "--privileged" || x.contains("docker.sock")));
        assert_eq!(a.last().unwrap(), "echo hi");
        assert!(a[a.len() - 3].contains("sleep 22"));
        let open = docker_args("n", "img", Path::new("/w"), None, true, &[], 20, "x");
        assert!(!open.iter().any(|x| x == "--network") && open.windows(2).any(|w| w[0] == "--user" && w[1] == "65534:65534"));
        // A folder with .git: it is mounted again, read-only, after the folder itself; without one, only the folder.
        assert_eq!(a.iter().filter(|x| *x == "--mount").count(), 1);
        let g = docker_args("n", "img", Path::new("/w,s"), None, false, &[("/w,s/.git".into(), ".git".into()), ("/w,s/a/.git".into(), "a/.git".into())], 20, "x");
        let m: Vec<_> = g.windows(2).filter(|w| w[0] == "--mount").map(|w| w[1].as_str()).collect();
        assert_eq!(m, ["type=bind,\"src=/w,s\",dst=/workspace", "type=bind,\"src=/w,s/.git\",\"dst=/workspace/.git\",readonly",
            "type=bind,\"src=/w,s/a/.git\",\"dst=/workspace/a/.git\",readonly"]);
    }

    #[test]
    fn a_running_command_locks_its_chat() {
        let r = Busy::run("busyaa1").unwrap();
        assert_eq!(Busy::file("busyaa1").err().unwrap().0, "409 Conflict");
        assert_eq!(Busy::run("busyaa1").err().unwrap().0, "409 Conflict");
        let other = Busy::file("busyaa2").unwrap();
        drop(r);
        // Two file requests at once are fine; a command waits for them.
        let (f1, f2) = (Busy::file("busyaa1").unwrap(), Busy::file("busyaa1").unwrap());
        let t = Instant::now();
        let h = std::thread::spawn(|| Busy::run("busyaa1").map(drop).is_ok());
        std::thread::sleep(Duration::from_millis(200));
        drop((f1, f2));
        assert!(h.join().unwrap() && t.elapsed() >= Duration::from_millis(200));
        drop(other);
        // Early return and panic both let go.
        fn early() -> R<()> { let _b = Busy::run("busyaa3")?; bad("stop")? }
        assert!(early().is_err() && Busy::run("busyaa3").is_ok());
        assert!(std::panic::catch_unwind(|| { let _b = Busy::run("busyaa4").unwrap(); panic!("boom") }).is_err());
        assert!(Busy::file("busyaa4").is_ok());
        assert!(BUSY.lock().unwrap().is_empty());
    }
}
