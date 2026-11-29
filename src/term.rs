//! Terminal styling. It is off when the stream is not a terminal, when `NO_COLOR` is set and when `TERM` is `dumb`,
//! so a pipe, a log file and a script get the same bytes as without it.
use std::io::IsTerminal;
use std::sync::OnceLock;

/// Windows consoles before Windows Terminal print escape codes as text until the mode is set.
#[cfg(windows)]
fn vt(handle: u32) -> bool {
    unsafe extern "system" {
        fn GetStdHandle(n: u32) -> *mut core::ffi::c_void;
        fn GetConsoleMode(h: *mut core::ffi::c_void, mode: *mut u32) -> i32;
        fn SetConsoleMode(h: *mut core::ffi::c_void, mode: u32) -> i32;
    }
    let mut mode = 0;
    // 4 is ENABLE_VIRTUAL_TERMINAL_PROCESSING.
    unsafe {
        let h = GetStdHandle(handle);
        GetConsoleMode(h, &mut mode) != 0 && SetConsoleMode(h, mode | 4) != 0
    }
}
#[cfg(not(windows))]
fn vt(_: u32) -> bool {
    true
}

fn wanted(tty: bool, handle: u32) -> bool {
    tty && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
        && std::env::var_os("TERM").is_none_or(|v| v != "dumb")
        && vt(handle)
}

/// Styling of stderr, where the status lines go.
pub fn err() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| wanted(std::io::stderr().is_terminal(), -12i32 as u32))
}

/// Whether stderr can safely receive an in-place progress row, independent of the color preference.
fn progress_enabled() -> bool {
    std::io::stderr().is_terminal()
        && std::env::var_os("TERM").is_none_or(|v| v != "dumb")
        && vt(-12i32 as u32)
}

/// Styling of stdout, where the model's text and the prompts go.
pub fn out() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| wanted(std::io::stdout().is_terminal(), -11i32 as u32))
}

/// `s` in the SGR style `code` (`1` bold, `2` dim, `36` cyan) when `on`, else `s`.
pub fn paint(on: bool, code: &str, s: &str) -> String {
    if on {
        format!("\x1b[{code}m{s}\x1b[0m")
    } else {
        s.to_string()
    }
}

/// One status line for stderr: a leading `warning` or `error` in colour, any other line dim, so the model's text
/// stands out from the engine's notes.
pub fn status(s: &str) -> String {
    // Leading blank lines stay before the time.
    let t = s.trim_start_matches('\n');
    format!(
        "{}{} {}",
        &s[..s.len() - t.len()],
        paint(err(), "2", &clock()),
        status_on(err(), t)
    )
}

/// The local wall-clock time as `[HH:MM:SS]`, which starts each status line.
pub fn clock() -> String {
    let (h, m, s) = local_hms();
    format!("[{h:02}:{m:02}:{s:02}]")
}

#[cfg(unix)]
fn local_hms() -> (i32, i32, i32) {
    // `struct tm` starts with tm_sec, tm_min, tm_hour (ints) on every Unix; the buffer is larger than any `struct tm`.
    unsafe extern "C" {
        fn localtime_r(t: *const i64, tm: *mut [i32; 16]) -> *mut [i32; 16];
    }
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    let mut tm = [0i32; 16];
    if unsafe { localtime_r(&t, &mut tm) }.is_null() {
        return (
            (t / 3600 % 24) as i32,
            (t / 60 % 60) as i32,
            (t % 60) as i32,
        );
    }
    (tm[2], tm[1], tm[0])
}

#[cfg(windows)]
fn local_hms() -> (i32, i32, i32) {
    // SYSTEMTIME: year, month, day of week, day, hour, minute, second, milliseconds.
    unsafe extern "system" {
        fn GetLocalTime(t: *mut [u16; 8]);
    }
    let mut t = [0u16; 8];
    unsafe { GetLocalTime(&mut t) };
    (t[4] as i32, t[5] as i32, t[6] as i32)
}

#[cfg(not(any(unix, windows)))]
fn local_hms() -> (i32, i32, i32) {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    (
        (t / 3600 % 24) as i32,
        (t / 60 % 60) as i32,
        (t % 60) as i32,
    )
}

use console::Term;
use indicatif::{MultiProgress, ProgressBar, ProgressDrawTarget, ProgressStyle};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// Prompt and reply tokens run so far, for the speed line (`live`).
static PREFILLED: AtomicUsize = AtomicUsize::new(0);
static DECODED: AtomicUsize = AtomicUsize::new(0);
static HIDE_DECODE_AT: AtomicUsize = AtomicUsize::new(usize::MAX);
#[derive(Clone)]
struct Rows {
    multi: MultiProgress,
    header: ProgressBar,
    prefill: ProgressBar,
    prefill_bar: ProgressBar,
    decode: ProgressBar,
    details: ProgressBar,
    quality: ProgressBar,
    graph: Option<Vec<ProgressBar>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Inference,
    Calibration,
}

#[derive(Clone, Default)]
struct Quality {
    drafts: Option<(usize, usize)>,
    experts: Option<(usize, usize)>,
}

#[derive(Clone, Default)]
struct CalibrationStatus {
    completed: usize,
    total: usize,
    sample: String,
    sample_started: Option<Instant>,
    started: Option<Instant>,
    result: String,
}

#[derive(Clone)]
struct Run {
    started: Instant,
    p0: usize,
    d0: usize,
    active: usize,
    persistent: bool,
    dirty: bool,
    decode: bool,
    graph_enabled: bool,
    interval: Duration,
    ugly: bool,
    hidden_decode: bool,
    expected_prefill: usize,
    cached_prefill: usize,
    quality: Quality,
    prefill_tokens: usize,
    prefill_seconds: f64,
    decode_tokens: usize,
    decode_seconds: f64,
    requests: usize,
    last_prefill_tokens: usize,
    last_cached_tokens: usize,
    last_prefill_seconds: f64,
    last_decode_tokens: usize,
    last_decode_seconds: f64,
    mode: Mode,
    calibration: CalibrationStatus,
    rows: Option<Rows>,
}
static RUN: OnceLock<(Mutex<Option<Run>>, Condvar)> = OnceLock::new();
fn run() -> &'static (Mutex<Option<Run>>, Condvar) {
    RUN.get_or_init(|| (Mutex::new(None), Condvar::new()))
}
static SETTINGS: OnceLock<Mutex<(bool, Duration, bool, bool)>> = OnceLock::new();
fn settings() -> &'static Mutex<(bool, Duration, bool, bool)> {
    SETTINGS.get_or_init(|| Mutex::new((false, Duration::from_millis(500), false, false)))
}

/// Counts `n` prompt tokens that ran through the model.
pub fn prefilled(n: usize) {
    PREFILLED.fetch_add(n, Relaxed);
}

/// Counts `n` reply tokens.
pub fn decoded(n: usize) {
    let before = DECODED.fetch_add(n, Relaxed);
    if n > 0 && before == HIDE_DECODE_AT.load(Relaxed) && before != usize::MAX {
        HIDE_DECODE_AT.store(usize::MAX, Relaxed);
        let mut guard = run().0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = guard.as_mut().filter(|r| !r.decode) {
            r.hidden_decode = true;
            if let Some(rows) = r.rows.take() {
                clear_rows(rows);
            }
        }
    }
}

fn make_rows(graph: bool) -> Rows {
    let multi = MultiProgress::with_draw_target(ProgressDrawTarget::stderr_with_hz(10));
    let header = multi.add(ProgressBar::no_length());
    let graph_prefill = graph.then(|| {
        (0..4)
            .map(|_| multi.add(ProgressBar::no_length()))
            .collect::<Vec<_>>()
    });
    let prefill = multi.add(ProgressBar::no_length());
    let graph_decode = graph.then(|| {
        (0..4)
            .map(|_| multi.add(ProgressBar::no_length()))
            .collect::<Vec<_>>()
    });
    let decode = multi.add(ProgressBar::no_length());
    let graph_rows: Option<Vec<ProgressBar>> = graph_prefill
        .zip(graph_decode)
        .map(|(p, d)| p.into_iter().chain(d).collect());
    // Each phase caption follows its own graph. Side-by-side captions are aligned beneath their graph columns.
    let prefill_bar = multi.add(ProgressBar::no_length());
    let details = multi.add(ProgressBar::no_length());
    let quality = multi.add(ProgressBar::no_length());
    let plain = ProgressStyle::with_template("{wide_msg:!}").unwrap();
    header.set_style(
        ProgressStyle::with_template(if err() {
            "{spinner:.cyan.bold} {wide_msg:!}"
        } else {
            "{spinner} {wide_msg:!}"
        })
        .unwrap()
        .tick_chars("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏ "),
    );
    prefill.set_style(plain.clone());
    prefill_bar.set_style(plain.clone());
    decode.set_style(plain.clone());
    quality.set_style(plain.clone());
    details.set_style(plain.clone());
    if let Some(graph_rows) = &graph_rows {
        for row in graph_rows {
            row.set_style(plain.clone());
        }
    }
    Rows {
        multi,
        header,
        prefill,
        prefill_bar,
        decode,
        details,
        quality,
        graph: graph_rows,
    }
}

fn clear_rows(rows: Rows) {
    for bar in [
        &rows.header,
        &rows.prefill,
        &rows.prefill_bar,
        &rows.decode,
        &rows.details,
        &rows.quality,
    ] {
        bar.finish_and_clear();
    }
    if let Some(graph_rows) = rows.graph {
        for row in graph_rows {
            row.finish_and_clear();
        }
    }
    let _ = rows.multi.clear();
}

/// Configure the shared terminal renderer. Chat and generate suppress decode updates while text streams to stdout.
pub fn live(decode: bool, interval: Duration, ugly: bool, graph: bool) {
    *settings().lock().unwrap_or_else(|e| e.into_inner()) = (decode, interval, ugly, graph);
    let (lock, wake) = run();
    if let Some(r) = lock.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        r.decode = decode;
        r.interval = interval;
        r.ugly = ugly;
        r.graph_enabled = graph;
    }
    wake.notify_all();
    if ugly || progress_enabled() {
        static WORKER: OnceLock<()> = OnceLock::new();
        WORKER.get_or_init(|| {
            std::thread::Builder::new()
                .name("strata-status".into())
                .spawn(status_worker)
                .expect("status worker");
        });
    }
}

const MAX_GRAPH_COLUMNS: usize = 30;

fn render_graphs(
    prefill: &[f64],
    decode: &[f64],
    show_prefill: bool,
    show_decode: bool,
    width: usize,
) -> (Vec<String>, Vec<String>) {
    (
        if show_prefill {
            braille_graph(prefill, width)
        } else {
            vec![String::new(); 4]
        },
        if show_decode {
            braille_graph(decode, width)
        } else {
            vec![String::new(); 4]
        },
    )
}

fn graph_side_by_side(prefill: &str, decode: &str, width: usize) -> bool {
    prefill.chars().count() + decode.chars().count() + 3 <= width
}

fn set_graph_rows(
    rows: &Rows,
    prefill: &[f64],
    decode: &[f64],
    show_prefill: bool,
    show_decode: bool,
    width: usize,
    side_by_side: bool,
) {
    let Some(graph_rows) = &rows.graph else {
        return;
    };
    let (p, d) = render_graphs(
        prefill,
        decode,
        show_prefill,
        show_decode,
        width.min(MAX_GRAPH_COLUMNS),
    );
    for i in 0..4 {
        graph_rows[i].set_message(if side_by_side && show_prefill && show_decode {
            format!("{} │ {}", p[i], d[i])
        } else if show_prefill {
            p[i].clone()
        } else {
            String::new()
        });
        graph_rows[i + 4].set_message(if !side_by_side && show_decode {
            d[i].clone()
        } else {
            String::new()
        });
    }
}

fn terminal_width() -> usize {
    Term::stderr()
        .size_checked()
        .map_or(80, |(_, columns)| usize::from(columns).max(1))
}

fn prefill_bar_style() -> ProgressStyle {
    ProgressStyle::with_template(if err() {
        "{prefix:.green.bold} {bar:12.green/green} {wide_msg:!}"
    } else {
        "{prefix} {bar:12} {wide_msg:!}"
    })
    .unwrap()
    .progress_chars("─╸ ")
}

/// Four rows high; each time sample uses only the left Braille dot column, so one sample is one terminal column.
fn braille_graph(values: &[f64], width: usize) -> Vec<String> {
    let width = width.min(MAX_GRAPH_COLUMNS);
    let n = values.len().min(width);
    if n == 0 {
        return vec![String::new(); 4];
    }
    let recent = &values[values.len() - n..];
    let max = recent.iter().copied().fold(0.0f64, f64::max);
    let mut rows = vec![String::new(); 4];
    for &rate in recent {
        let filled = if max <= 0.0 {
            0
        } else {
            ((rate / max) * 16.0).round().clamp(0.0, 16.0) as usize
        };
        for (row, line) in rows.iter_mut().enumerate() {
            let mut bits = 0u32;
            for y in 0..4 {
                if 15 - (row * 4 + y) < filled {
                    bits |= [0x01, 0x02, 0x04, 0x40][y];
                }
            }
            line.push(char::from_u32(0x2800 + bits).unwrap_or(' '));
        }
    }
    for row in &mut rows {
        row.push_str(&"⠀".repeat(width - n));
    }
    rows
}

fn push_graph_sample(history: &mut std::collections::VecDeque<f64>, rate: f64) {
    if history.len() < MAX_GRAPH_COLUMNS {
        history.push_back(rate);
    }
}

fn calibration_progress(completed: usize, total: usize, elapsed: Duration) -> String {
    let percent = if total == 0 {
        100
    } else {
        (100.0 * completed.min(total) as f64 / total as f64).round() as usize
    };
    let remaining = total.saturating_sub(completed);
    let eta = if completed > 0 {
        format!(
            "ETA {}",
            format_eta(Duration::from_secs_f64(
                elapsed.as_secs_f64() * remaining as f64 / completed as f64
            ))
        )
    } else {
        "ETA —".to_string()
    };
    format!("{percent}% · {eta} · {remaining} left")
}

fn format_eta(d: Duration) -> String {
    let seconds = d.as_secs_f64();
    if seconds >= 3600.0 {
        format!("{:.0}h", seconds / 3600.0)
    } else if seconds >= 60.0 {
        format!("{}m{:02}s", d.as_secs() / 60, d.as_secs() % 60)
    } else if seconds >= 10.0 {
        format!("{:.0}s", seconds)
    } else {
        format!("{seconds:.1}s")
    }
}

fn weighted_rate(tokens: usize, seconds: f64) -> Option<f64> {
    (seconds.is_finite() && seconds > 0.0).then(|| tokens as f64 / seconds)
}

fn average_status(phase: &str, tokens: usize, seconds: f64) -> String {
    weighted_rate(tokens, seconds).map_or_else(String::new, |rate| {
        format!(
            "AVG {phase} · {rate:.1} tok/s · {} tokens · {} elapsed",
            format_count(tokens),
            format_duration(Duration::from_secs_f64(seconds))
        )
    })
}

fn server_average_status(requests: usize, phase: &str, tokens: usize, seconds: f64) -> String {
    if requests == 0 {
        String::new()
    } else {
        average_status(phase, tokens, seconds)
    }
}

fn server_last_status(phase: &str, tokens: usize, seconds: f64) -> String {
    let mut s = format!("LAST {} tokens", format_count(tokens));
    if let Some(rate) = weighted_rate(tokens, seconds) {
        s.push_str(&format!(
            " · {} tok/s · {}",
            format_rate(rate),
            format_duration(Duration::from_secs_f64(seconds))
        ));
    }
    format!("{phase} {s}")
}

fn calibration_result(
    prefill: Option<f64>,
    decode: Option<f64>,
    drafts: Option<(usize, usize)>,
) -> String {
    let mut result = Vec::new();
    if let Some(rate) = prefill {
        result.push(format!("PREFILL {:.0} tok/s", rate));
    }
    if let Some(rate) = decode {
        result.push(format!("DECODE {:.1} tok/s", rate));
    }
    if let Some((offered, accepted)) = drafts.filter(|(offered, _)| *offered > 0) {
        result.push(format!(
            "DRAFT {:.1}%",
            accepted as f64 * 100.0 / offered as f64
        ));
    }
    result.join(" · ")
}

fn draw_rows(rows: &Rows, r: &Run, state: Sample) {
    let elapsed = format_duration(state.elapsed);
    let active = if r.active > 1 {
        format!(" · {} active requests (aggregate)", r.active)
    } else {
        String::new()
    };
    let title = if r.mode == Mode::Calibration {
        "CALIBRATION"
    } else if r.persistent {
        "SERVER"
    } else {
        "INFERENCE"
    };
    rows.header
        .set_message(format!("{title} · {elapsed}{active}"));

    if r.mode == Mode::Calibration {
        rows.prefill_bar.set_style(prefill_bar_style());
        rows.prefill.set_message(format!(
            "SAMPLE {}/{} · {}",
            r.calibration.completed, r.calibration.total, r.calibration.sample
        ));
        rows.prefill_bar
            .set_length(r.calibration.total.max(1) as u64);
        rows.prefill_bar
            .set_position(r.calibration.completed.min(r.calibration.total) as u64);
        rows.prefill_bar.set_prefix("CAL");
        let elapsed = r
            .calibration
            .started
            .map_or(Duration::ZERO, |t| t.elapsed());
        rows.prefill_bar.set_message(calibration_progress(
            r.calibration.completed,
            r.calibration.total,
            elapsed,
        ));
        rows.decode.set_message(r.calibration.result.clone());
        rows.details.set_message(String::new());
        rows.quality.set_message(String::new());
        clear_graph(rows);
        return;
    }

    if r.persistent && r.active == 0 {
        rows.header.set_message(if r.requests == 0 {
            "SERVER · waiting for requests".into()
        } else {
            format!("SERVER · idle · {} requests", r.requests)
        });
        let p_avg = server_average_status(
            r.requests,
            "AVG PREFILL",
            r.prefill_tokens,
            r.prefill_seconds,
        );
        let d_avg =
            server_average_status(r.requests, "AVG DECODE", r.decode_tokens, r.decode_seconds);
        let p_last = if r.requests == 0 {
            String::new()
        } else {
            format!(
                "PREFILL LAST {} new · {} cached{}",
                format_count(r.last_prefill_tokens),
                format_count(r.last_cached_tokens),
                weighted_rate(r.last_prefill_tokens, r.last_prefill_seconds).map_or_else(
                    String::new,
                    |rate| format!(" · {} tok/s", format_rate(rate))
                )
            )
        };
        let d_last = if r.requests == 0 {
            String::new()
        } else {
            server_last_status("DECODE", r.last_decode_tokens, r.last_decode_seconds)
        };
        let p = [p_avg, p_last]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" · ");
        let d = [d_avg, d_last]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" · ");
        let width = terminal_width();
        let show_p = !state.prefill_history.is_empty();
        let show_d = !state.decode_history.is_empty();
        let (pg, dg) = render_graphs(
            &state.prefill_history,
            &state.decode_history,
            show_p,
            show_d,
            width.min(MAX_GRAPH_COLUMNS),
        );
        let side = show_p
            && show_d
            && p.chars().count() + d.chars().count() + 3 <= width
            && graph_side_by_side(&pg[0], &dg[0], width);
        rows.prefill.set_message(p);
        rows.decode
            .set_message(if side { String::new() } else { d.clone() });
        rows.prefill_bar.set_message(String::new());
        rows.prefill_bar.set_prefix("");
        rows.prefill_bar
            .set_style(ProgressStyle::with_template("{wide_msg:!}").unwrap());
        rows.details.set_message(String::new());
        rows.quality.set_message(styled_quality_status(&r.quality));
        set_graph_rows(
            rows,
            &state.prefill_history,
            &state.decode_history,
            show_p,
            show_d,
            width,
            side,
        );
        if side && !d.is_empty() {
            set_side_decode_caption(rows, &d);
        }
        return;
    }

    let prefill_pending = r.expected_prefill > state.prefill;
    let (prefill_active, decode_active) = visible_phases(
        state.prefill_delta,
        state.decode_delta,
        prefill_pending,
        r.decode,
        state.prefill,
        state.decode,
    );
    let prefill_active = prefill_active || !state.prefill_history.is_empty();
    let decode_active = decode_active || (r.decode && !state.decode_history.is_empty());
    let p_info = if prefill_active {
        let tokens = if r.expected_prefill > 0 {
            format!(
                "{}/{} uncached · {} cached",
                format_count(state.prefill),
                format_count(r.expected_prefill),
                format_count(r.cached_prefill)
            )
        } else {
            format!(
                "{} processed · {} cached · completion unknown",
                format_count(state.prefill),
                format_count(r.cached_prefill)
            )
        };
        let rate = if state.prefill_rate > 0.0 {
            format!(" · {} tok/s", format_rate(state.prefill_rate))
        } else {
            String::new()
        };
        let eta = if prefill_pending && state.prefill_rate > 0.0 {
            format!(
                " · ETA {}",
                format_duration(Duration::from_secs_f64(
                    ((r.expected_prefill - state.prefill) as f64 / state.prefill_rate)
                        .min(u64::MAX as f64)
                ))
            )
        } else {
            String::new()
        };
        Some(format!("PREFILL {tokens}{rate}{eta}"))
    } else {
        None
    };
    let d_info = decode_active.then(|| {
        format!(
            "DECODE {} generated · {} tok/s",
            format_count(state.decode),
            format_rate(state.decode_rate)
        )
    });
    let width = terminal_width();
    let (show_prefill_graph, show_decode_graph) = visible_graphs(
        prefill_active,
        decode_active,
        state.prefill_history.len(),
        state.decode_history.len(),
    );
    let graph = r.graph_enabled.then(|| {
        render_graphs(
            &state.prefill_history,
            &state.decode_history,
            show_prefill_graph,
            show_decode_graph,
            width.min(MAX_GRAPH_COLUMNS),
        )
    });
    let side_graphs = graph.as_ref().is_some_and(|(p, d)| {
        show_prefill_graph && show_decode_graph && graph_side_by_side(&p[0], &d[0], width)
    });
    rows.prefill
        .set_message(p_info.as_ref().map_or_else(String::new, |s| {
            format!("{}{}", paint(err(), "1;32", "PREFILL"), &s[7..])
        }));
    if p_info.is_some() {
        rows.prefill_bar.set_style(prefill_bar_style());
        rows.prefill_bar.set_prefix("PREFILL");
        rows.prefill_bar
            .set_length(r.expected_prefill.max(1) as u64);
        rows.prefill_bar
            .set_position(state.prefill.min(r.expected_prefill) as u64);
        rows.prefill_bar.set_message(if r.expected_prefill == 0 {
            "completion unknown".into()
        } else {
            format!(
                "{} / {} new tokens",
                format_count(state.prefill),
                format_count(r.expected_prefill)
            )
        });
    } else {
        rows.prefill.set_message(String::new());
        rows.prefill_bar.set_message(String::new());
        rows.prefill_bar.set_prefix("");
        rows.prefill_bar
            .set_style(ProgressStyle::with_template("{wide_msg:!}").unwrap());
    }
    let decode_caption = d_info.as_ref().map_or_else(String::new, |s| {
        format!("{}{}", paint(err(), "1;33", "DECODE"), &s[6..])
    });
    rows.decode.set_message(if side_graphs {
        String::new()
    } else {
        decode_caption.clone()
    });
    set_graph_rows(
        rows,
        &state.prefill_history,
        &state.decode_history,
        show_prefill_graph,
        show_decode_graph,
        width,
        side_graphs,
    );
    if side_graphs && !decode_caption.is_empty() {
        set_side_decode_caption(rows, &decode_caption);
    }
    rows.details.set_message(format!(
        "ELAPSED {} · {} active request{}",
        elapsed,
        r.active,
        if r.active == 1 { "" } else { "s" }
    ));
    rows.quality.set_message(styled_quality_status(&r.quality));
}

fn set_side_decode_caption(rows: &Rows, caption: &str) {
    if let Some(graph_rows) = &rows.graph {
        if let Some(row) = graph_rows.get(4) {
            row.set_message(format!("{}{}", " ".repeat(MAX_GRAPH_COLUMNS + 3), caption));
        }
    }
}

fn clear_graph(rows: &Rows) {
    if let Some(graph_rows) = &rows.graph {
        for row in graph_rows {
            row.set_message(String::new());
        }
    }
}

fn draft_status(value: Option<(usize, usize)>) -> String {
    value.map_or_else(
        || "DRAFT acceptance —".to_string(),
        |(made, accepted)| {
            if made == 0 {
                "DRAFT acceptance —".into()
            } else {
                format!(
                    "DRAFT acceptance {:.1}% · {}/{} · cumulative",
                    accepted as f64 * 100.0 / made as f64,
                    format_count(accepted),
                    format_count(made)
                )
            }
        },
    )
}

fn expert_status(value: Option<(usize, usize)>) -> String {
    value.map_or_else(
        || "EXPERT hit rate —".to_string(),
        |(hits, misses)| {
            let total = hits + misses;
            if total == 0 {
                "EXPERT hit rate —".into()
            } else {
                format!(
                    "EXPERT hit rate {:.1}% · {} hits / {} misses · cumulative",
                    hits as f64 * 100.0 / total as f64,
                    format_count(hits),
                    format_count(misses)
                )
            }
        },
    )
}

fn quality_status(quality: &Quality) -> String {
    [
        quality.drafts.map(|v| draft_status(Some(v))),
        quality.experts.map(|v| expert_status(Some(v))),
    ]
    .into_iter()
    .flatten()
    .filter(|s| !s.ends_with('—'))
    .collect::<Vec<_>>()
    .join("   ·   ")
}

fn styled_quality_status(quality: &Quality) -> String {
    quality_status(quality)
        .replace(
            "DRAFT acceptance",
            &paint(err(), "1;33", "DRAFT acceptance"),
        )
        .replace("EXPERT hit rate", &paint(err(), "1;36", "EXPERT hit rate"))
}

fn visible_phases(
    prefill_delta: usize,
    decode_delta: usize,
    prefill_pending: bool,
    decode_enabled: bool,
    prefilled: usize,
    decoded: usize,
) -> (bool, bool) {
    let prefill = prefill_delta > 0 || prefill_pending || prefilled > 0;
    let decode = decode_enabled && (decode_delta > 0 || decoded > 0);
    (prefill, decode)
}

fn visible_graphs(
    prefill_active: bool,
    decode_active: bool,
    prefill_samples: usize,
    decode_samples: usize,
) -> (bool, bool) {
    (
        prefill_active || prefill_samples > 0,
        decode_active || decode_samples > 0,
    )
}

fn status_worker() {
    let (lock, wake) = run();
    let (mut last_p, mut last_d, mut at) = (0usize, 0usize, Instant::now());
    let (mut p_rate, mut d_rate) = (0.0f64, 0.0f64);
    let (mut p_history, mut d_history) = (
        std::collections::VecDeque::new(),
        std::collections::VecDeque::new(),
    );
    let mut session = None;
    let mut drawn_width = terminal_width();
    let mut last_draw = Instant::now();
    loop {
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        let (r, idle) = loop {
            while guard.is_none() {
                guard = wake.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            let current = guard.as_ref().unwrap();
            if current.active == 0 {
                if current.persistent {
                    if current.dirty {
                        let snapshot = current.clone();
                        guard.as_mut().unwrap().dirty = false;
                        break (snapshot, true);
                    }
                    let idle_interval = current.interval.min(Duration::from_millis(250));
                    let (next, timed) = wake
                        .wait_timeout(guard, idle_interval)
                        .unwrap_or_else(|e| e.into_inner());
                    guard = next;
                    if timed.timed_out() && terminal_width() != drawn_width {
                        if let Some(snapshot) = guard.as_ref().cloned() {
                            break (snapshot, true);
                        }
                    }
                    continue;
                }
                guard = wake.wait(guard).unwrap_or_else(|e| e.into_inner());
                continue;
            }
            let interval = current.interval;
            let probe = interval.min(Duration::from_millis(100));
            let (next, timed) = wake
                .wait_timeout(guard, probe)
                .unwrap_or_else(|e| e.into_inner());
            guard = next;
            if timed.timed_out()
                && (last_draw.elapsed() >= interval || terminal_width() != drawn_width)
                && let Some(snapshot) = guard.as_ref().cloned()
            {
                break (snapshot, false);
            }
        };
        if idle {
            if r.persistent {
                if session != Some(r.started) {
                    last_p = r.p0;
                    last_d = r.d0;
                    at = r.started;
                    p_rate = 0.0;
                    d_rate = 0.0;
                }
                let now = Instant::now();
                let (p, d) = (PREFILLED.load(Relaxed), DECODED.load(Relaxed));
                let (dp, dd) = (p.saturating_sub(last_p), d.saturating_sub(last_d));
                let secs = now.duration_since(at).as_secs_f64().max(1e-9);
                if dp > 0 {
                    p_rate = smooth_rate(p_rate, dp, secs);
                    push_graph_sample(&mut p_history, p_rate);
                }
                if dd > 0 {
                    d_rate = smooth_rate(d_rate, dd, secs);
                    push_graph_sample(&mut d_history, d_rate);
                }
                (last_p, last_d, at) = (p, d, now);
            }
            let prefill_history = p_history.iter().copied().collect();
            let decode_history = d_history.iter().copied().collect();
            drop(guard);
            if let Some(rows) = &r.rows {
                draw_rows(
                    rows,
                    &r,
                    Sample {
                        elapsed: r.started.elapsed(),
                        prefill: 0,
                        decode: 0,
                        prefill_delta: 0,
                        decode_delta: 0,
                        prefill_rate: p_rate,
                        decode_rate: d_rate,
                        prefill_history,
                        decode_history,
                    },
                );
                drawn_width = terminal_width();
                last_draw = Instant::now();
            }
            session = None;
            continue;
        }
        drop(guard);
        if session != Some(r.started) {
            session = Some(r.started);
            if r.persistent {
                last_p = r.p0;
                last_d = r.d0;
                at = r.started;
            } else {
                last_p = r.p0;
                last_d = r.d0;
                at = r.started;
            }
            p_rate = 0.0;
            d_rate = 0.0;
            p_history.clear();
            d_history.clear();
        }
        let now = Instant::now();
        let (p, d) = (PREFILLED.load(Relaxed), DECODED.load(Relaxed));
        let (p_total, d_total) = (p.saturating_sub(r.p0), d.saturating_sub(r.d0));
        let (dp, dd) = (p.saturating_sub(last_p), d.saturating_sub(last_d));
        let secs = now.duration_since(at).as_secs_f64().max(1e-9);
        p_rate = smooth_rate(p_rate, dp, secs);
        d_rate = smooth_rate(d_rate, dd, secs);
        // Prefill may still be in flight after another parallel slot starts decoding.
        if dp > 0 {
            push_graph_sample(&mut p_history, p_rate);
        }
        if dd > 0 {
            push_graph_sample(&mut d_history, d_rate);
        }
        if r.ugly {
            if r.mode == Mode::Inference {
                if let Some(line) = speed_line(
                    p_total,
                    d_total,
                    dp,
                    dd,
                    now.duration_since(r.started).as_secs_f64(),
                    secs,
                    r.decode,
                ) {
                    crate::say!("{line}");
                }
            }
            last_draw = Instant::now();
            drawn_width = terminal_width();
        } else if let Some(rows) = &r.rows {
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            if guard.as_ref().is_some_and(|current| {
                current.started == r.started && current.active > 0 && !current.hidden_decode
            }) {
                draw_rows(
                    rows,
                    &r,
                    Sample {
                        elapsed: now.duration_since(r.started),
                        prefill: p_total,
                        decode: d_total,
                        prefill_delta: dp,
                        decode_delta: dd,
                        prefill_rate: p_rate,
                        decode_rate: d_rate,
                        prefill_history: p_history.iter().copied().collect(),
                        decode_history: d_history.iter().copied().collect(),
                    },
                );
                rows.header.tick();
                drawn_width = terminal_width();
                last_draw = Instant::now();
            }
        }
        (last_p, last_d, at) = (p, d, now);
    }
}

struct Sample {
    elapsed: Duration,
    prefill: usize,
    decode: usize,
    prefill_delta: usize,
    decode_delta: usize,
    prefill_rate: f64,
    decode_rate: f64,
    prefill_history: Vec<f64>,
    decode_history: Vec<f64>,
}

fn smooth_rate(previous: f64, delta: usize, elapsed_s: f64) -> f64 {
    if delta == 0 || !elapsed_s.is_finite() || elapsed_s <= 0.0 {
        return previous;
    }
    let alpha = 1.0 - (-elapsed_s).exp();
    let sample = delta as f64 / elapsed_s;
    previous + alpha * (sample - previous)
}

fn format_rate(n: f64) -> String {
    if n >= 1_000_000.0 {
        format!("{:.1}M", n / 1_000_000.0)
    } else if n >= 10_000.0 {
        format!("{:.1}k", n / 1000.0)
    } else if n >= 100.0 {
        format_count(n.round() as usize)
    } else {
        format!("{n:.1}")
    }
}
fn format_count(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}
fn format_duration(d: Duration) -> String {
    format!("{:.2}s", d.as_secs_f64())
}

/// The speed line from the tokens of this run (`dp`, `dd`), those since the last line (`np`, `nd`), the seconds the
/// prompt tokens took and the seconds since the last line. None when nothing ran.
fn speed_line(
    dp: usize,
    dd: usize,
    np: usize,
    nd: usize,
    prefill_s: f64,
    window_s: f64,
    decode: bool,
) -> Option<String> {
    if dd > 0 {
        return (decode && nd > 0).then(|| {
            format!(
                "decode: {:.1} tok/s, {dd} tok",
                nd as f64 / window_s.max(1e-9)
            )
        });
    }
    (np > 0).then(|| {
        format!(
            "prefill: {:.1} tok/s, {dp} tok",
            dp as f64 / prefill_s.max(1e-9)
        )
    })
}

/// A request or chat turn that generates; the speed line (`live`) covers it until it is dropped. Requests that run
/// at once (`serve --parallel`) share one line.
pub struct Live {
    prefill_goal: usize,
    cached_goal: usize,
}

impl Live {
    pub fn start() -> Live {
        let (lock, wake) = run();
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = guard.as_mut() {
            if r.persistent && r.active == 0 {
                r.started = Instant::now();
                r.p0 = PREFILLED.load(Relaxed);
                r.d0 = DECODED.load(Relaxed);
                r.expected_prefill = 0;
                r.cached_prefill = 0;
                r.quality = Quality::default();
                r.hidden_decode = false;
                r.mode = Mode::Inference;
                r.calibration = CalibrationStatus::default();
            }
            r.active += 1;
        } else {
            let (decode, interval, ugly, graph_enabled) =
                *settings().lock().unwrap_or_else(|e| e.into_inner());
            let rows = (!ugly && progress_enabled()).then(|| make_rows(graph_enabled));
            let d0 = DECODED.load(Relaxed);
            if !decode {
                HIDE_DECODE_AT.store(d0, Relaxed);
            }
            *guard = Some(Run {
                started: Instant::now(),
                p0: PREFILLED.load(Relaxed),
                d0,
                active: 1,
                persistent: false,
                dirty: false,
                decode,
                graph_enabled,
                interval,
                ugly,
                hidden_decode: false,
                expected_prefill: 0,
                cached_prefill: 0,
                quality: Quality::default(),
                prefill_tokens: 0,
                prefill_seconds: 0.0,
                decode_tokens: 0,
                decode_seconds: 0.0,
                requests: 0,
                last_prefill_tokens: 0,
                last_cached_tokens: 0,
                last_prefill_seconds: 0.0,
                last_decode_tokens: 0,
                last_decode_seconds: 0.0,
                mode: Mode::Inference,
                calibration: CalibrationStatus::default(),
                rows,
            });
        }
        wake.notify_all();
        Live {
            prefill_goal: 0,
            cached_goal: 0,
        }
    }

    /// Set a known number of model-processed prompt tokens for ETA estimation.
    pub fn prefill_total(&mut self, total: usize) {
        let add = total.saturating_sub(self.prefill_goal);
        self.prefill_goal = total;
        if let Some(r) = run().0.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            r.expected_prefill = r.expected_prefill.saturating_add(add);
        }
    }
    /// Count reusable prompt tokens separately from work that actually reaches the model.
    pub fn prefill_cached(&mut self, cached: usize) {
        let (add, remove) = (
            cached.saturating_sub(self.cached_goal),
            self.cached_goal.saturating_sub(cached),
        );
        self.cached_goal = cached;
        if let Some(r) = run().0.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            r.cached_prefill = r.cached_prefill.saturating_add(add).saturating_sub(remove);
        }
    }
    /// Attach completed request counters for the experts and speculative drafter rows.
    pub fn quality(&mut self, experts: Option<(usize, usize)>, drafts: Option<(usize, usize)>) {
        if let Some(r) = run().0.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            if experts.is_some() {
                r.quality.experts = experts;
            }
            if drafts.is_some() {
                r.quality.drafts = drafts;
            }
        }
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        let (lock, wake) = run();
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = guard.as_mut() {
            r.active = r.active.saturating_sub(1);
            if r.active == 0 {
                if r.persistent {
                    r.dirty = true;
                } else {
                    if let Some(rows) = r.rows.take() {
                        clear_rows(rows);
                    }
                    *guard = None;
                }
                wake.notify_all();
            }
        }
    }
}

/// A calibration run uses the same bottom-anchored rows as inference and clears them on every exit path.
pub struct CalibrationLive {
    _live: Live,
}

pub fn calibration_start(total: usize) -> CalibrationLive {
    let live = Live::start();
    if let Some(r) = run().0.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        r.mode = Mode::Calibration;
        r.calibration = CalibrationStatus {
            total,
            started: Some(Instant::now()),
            ..CalibrationStatus::default()
        };
    }
    CalibrationLive { _live: live }
}

pub fn calibration_sample_start(label: &str) {
    if let Some(r) = run().0.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        r.calibration.sample = label.to_string();
        r.calibration.sample_started = Some(Instant::now());
        r.calibration.result.clear();
    }
}

pub fn calibration_sample_done(
    label: &str,
    prefill: Option<f64>,
    decode: Option<f64>,
    drafts: Option<(usize, usize)>,
) {
    if let Some(r) = run().0.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        r.calibration.completed = r.calibration.completed.saturating_add(1);
        r.calibration.sample = label.to_string();
        r.calibration.sample_started = None;
        r.calibration.result = calibration_result(prefill, decode, drafts);
    }
}

/// Publish cumulative draft and expert counters for the active inference request(s).
pub fn quality(experts: Option<(usize, usize)>, drafts: Option<(usize, usize)>) {
    if let Some(r) = run().0.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        if experts.is_some() {
            r.quality.experts = experts;
        }
        if drafts.is_some() {
            r.quality.drafts = drafts;
        }
    }
}

/// Replace server quality summaries after a request, clearing metrics that the current model cannot report.
pub fn server_quality(experts: Option<(usize, usize)>, drafts: Option<(usize, usize)>) {
    if let Some(r) = run()
        .0
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .filter(|r| r.persistent)
    {
        r.quality = Quality { experts, drafts };
        r.dirty = true;
    }
}

/// Keep one aggregate server panel mounted between requests and until the server exits.
pub struct ServerStatus;

pub fn server_status(interval: Duration, ugly: bool, graph: bool) -> ServerStatus {
    live(true, interval, ugly, graph);
    let (lock, wake) = run();
    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(r) = guard.as_mut() {
        r.persistent = true;
        r.dirty = true;
    } else {
        let (decode, interval, ugly, graph_enabled) =
            *settings().lock().unwrap_or_else(|e| e.into_inner());
        let rows = (!ugly && progress_enabled()).then(|| make_rows(graph_enabled));
        *guard = Some(Run {
            started: Instant::now(),
            p0: PREFILLED.load(Relaxed),
            d0: DECODED.load(Relaxed),
            active: 0,
            persistent: true,
            dirty: true,
            decode,
            graph_enabled,
            interval,
            ugly,
            hidden_decode: false,
            expected_prefill: 0,
            cached_prefill: 0,
            quality: Quality::default(),
            prefill_tokens: 0,
            prefill_seconds: 0.0,
            decode_tokens: 0,
            decode_seconds: 0.0,
            requests: 0,
            last_prefill_tokens: 0,
            last_cached_tokens: 0,
            last_prefill_seconds: 0.0,
            last_decode_tokens: 0,
            last_decode_seconds: 0.0,
            mode: Mode::Inference,
            calibration: CalibrationStatus::default(),
            rows,
        });
    }
    wake.notify_all();
    ServerStatus
}

/// Update the weighted server averages from one completed (or partially completed) request.
pub fn server_sample(
    prefill_tokens: usize,
    cached_tokens: usize,
    prefill_seconds: f64,
    decode_tokens: usize,
    decode_seconds: f64,
) {
    let (lock, wake) = run();
    if let Some(r) = lock
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .filter(|r| r.persistent)
    {
        r.prefill_tokens = r.prefill_tokens.saturating_add(prefill_tokens);
        r.prefill_seconds += prefill_seconds.max(0.0);
        r.decode_tokens = r.decode_tokens.saturating_add(decode_tokens);
        r.decode_seconds += decode_seconds.max(0.0);
        r.last_prefill_tokens = prefill_tokens;
        r.last_cached_tokens = cached_tokens;
        r.last_prefill_seconds = prefill_seconds.max(0.0);
        r.last_decode_tokens = decode_tokens;
        r.last_decode_seconds = decode_seconds.max(0.0);
        r.requests = r.requests.saturating_add(1);
        r.dirty = true;
        wake.notify_all();
    }
}

impl Drop for ServerStatus {
    fn drop(&mut self) {
        let (lock, wake) = run();
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = guard.as_mut().filter(|r| r.persistent) {
            if let Some(rows) = r.rows.take() {
                clear_rows(rows);
            }
            *guard = None;
        }
        wake.notify_all();
    }
}

fn status_on(on: bool, s: &str) -> String {
    if !on {
        return s.to_string();
    }
    for (label, code) in [("warning", "1;33"), ("error", "1;31")] {
        if let Some(rest) = s.strip_prefix(label) {
            return format!("\x1b[{code}m{label}\x1b[0m{rest}");
        }
    }
    let s = s
        .replace("expert hit rate", "\x1b[1;36mexpert hit rate\x1b[0m")
        .replace("draft acceptance", "\x1b[1;33mdraft acceptance\x1b[0m")
        .replace("prefill", "\x1b[1;32mprefill\x1b[0m")
        .replace("decode", "\x1b[1;33mdecode\x1b[0m")
        .replace("tok/s", "\x1b[1mtok/s\x1b[0m");
    format!("\x1b[2m{s}\x1b[0m")
}

/// A part of a dim status line that the user acts on (an address), in bold.
pub fn hl(s: &str) -> String {
    if err() {
        format!("\x1b[0;1m{s}\x1b[0;2m")
    } else {
        s.to_string()
    }
}

/// Print an ordinary timestamped status line while keeping an active inline bar intact.
pub fn say(s: &str) {
    let line = status(s);
    let multi = run()
        .0
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|r| r.rows.as_ref().map(|rows| rows.multi.clone()));
    if let Some(multi) = multi {
        multi.suspend(|| eprintln!("{line}"));
    } else {
        eprintln!("{line}");
    }
}

/// The input prompt of the terminal chats.
pub fn prompt() -> String {
    paint(out(), "1;36", "> ")
}

/// `eprintln!` for a status line, styled by [`term::status`](crate::term::status).
#[macro_export]
macro_rules! say {
    ($($t:tt)*) => { $crate::term::say(&format!($($t)*)) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_styles_by_prefix_and_is_plain_when_off() {
        assert_eq!(status_on(false, "warning: x"), "warning: x");
        assert_eq!(status_on(true, "warning: x"), "\x1b[1;33mwarning\x1b[0m: x");
        assert_eq!(status_on(true, "error: x"), "\x1b[1;31merror\x1b[0m: x");
        assert_eq!(status_on(true, "loaded m"), "\x1b[2mloaded m\x1b[0m");
        assert!(status_on(true, "attn_decode_gqa*").contains("\x1b[1;33mdecode\x1b[0m"));
        assert!(status_on(true, "attn_prefill_*").contains("\x1b[1;32mprefill\x1b[0m"));
        assert_eq!(paint(false, "1", "a"), "a");
    }

    #[test]
    fn clock_and_speed_lines() {
        let c = clock();
        assert!(
            c.len() == 10 && c.starts_with('[') && c.ends_with(']') && c.as_bytes()[3] == b':',
            "{c}"
        );
        assert_eq!(speed_line(0, 0, 0, 0, 0.0, 2.0, true), None);
        assert_eq!(
            speed_line(1000, 0, 500, 0, 4.0, 2.0, true).as_deref(),
            Some("prefill: 250.0 tok/s, 1000 tok")
        );
        // A prompt chunk still running: no new prompt tokens, no line.
        assert_eq!(speed_line(1000, 0, 0, 0, 4.0, 2.0, true), None);
        assert_eq!(
            speed_line(1000, 40, 0, 30, 4.0, 2.0, true).as_deref(),
            Some("decode: 15.0 tok/s, 40 tok")
        );
        assert_eq!(speed_line(1000, 40, 0, 30, 4.0, 2.0, false), None);
        assert_eq!(server_average_status(0, "PREFILL", 0, 0.0), "");
        assert!(server_average_status(1, "PREFILL", 24, 2.0).contains("AVG PREFILL · 12.0 tok/s"));
        assert!(server_last_status("DECODE", 8, 2.0).contains("LAST 8 tokens · 4.0 tok/s · 2.00s"));
    }

    #[test]
    fn phase_switching_only_shows_active_work_and_eta_is_prefill_only() {
        assert_eq!(visible_phases(0, 10, false, true, 4096, 10), (true, true));
        assert_eq!(visible_phases(10, 0, true, true, 100, 0), (true, false));
        assert_eq!(visible_phases(10, 4, true, true, 100, 4), (true, true));
        assert_eq!(visible_phases(0, 0, false, true, 4096, 128), (true, true));
        assert_eq!(visible_phases(0, 0, false, true, 0, 0), (false, false));
        assert_eq!(visible_graphs(false, true, 8, 1), (true, true));
        assert_eq!(visible_graphs(false, false, 8, 3), (true, true));
        assert_eq!(visible_graphs(false, true, 0, 2), (false, true));
        let p = format!(
            "PREFILL {}/{} uncached · {} cached · {} tok/s · ETA {}",
            format_count(4096),
            format_count(8192),
            format_count(512),
            format_rate(1284.0),
            format_duration(Duration::from_millis(3190))
        );
        let d = format!(
            "DECODE {} generated · {} tok/s",
            format_count(128),
            format_rate(32.6)
        );
        assert!(
            p.contains("4,096/8,192 uncached")
                && p.contains("512 cached")
                && p.contains("ETA 3.19s")
        );
        assert!(d.contains("128 generated") && d.contains("32.6 tok/s") && !d.contains("ETA"));
        assert!(
            !p.chars()
                .chain(d.chars())
                .any(|c| matches!(c, '█' | '▓' | '▒' | '░'))
        );
        assert_eq!(format_rate(1284.0), "1,284");
        assert_eq!(format_rate(32.6), "32.6");
        assert_eq!(format_count(4096), "4,096");
        assert!("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏".chars().count() == 10);
        assert!(
            ProgressStyle::with_template("{spinner:.green} {prefix:.green.bold} {msg:!}").is_ok()
        );
        assert!(
            ProgressStyle::with_template("{prefix:.green.bold} {bar:12.green/green} {wide_msg:!}")
                .is_ok()
        );
        let graph = braille_graph(&[0.0, 1.0], 30);
        assert_eq!(graph.len(), 4);
        assert!(graph.iter().all(|line| line.chars().count() == 30));
        assert!(
            graph
                .iter()
                .all(|line| line.chars().skip(2).all(|c| c == '⠀'))
        );
        assert!(
            graph
                .iter()
                .flat_map(|line| line.chars())
                .all(|c| ((c as u32 - 0x2800) & !0x47) == 0)
        );
        let long = vec![1.0; 50];
        assert!(
            braille_graph(&long, 100)
                .iter()
                .all(|line| line.chars().count() == 30)
        );
        let fixed = braille_graph(&[1.0, 2.0], 30);
        assert!(
            fixed
                .iter()
                .all(|line| line.chars().skip(2).all(|c| c == '⠀'))
        );
        let mut history = std::collections::VecDeque::from(vec![1.0; 30]);
        push_graph_sample(&mut history, 2.0);
        assert_eq!(history.len(), 30);
        assert_eq!(history[0], 1.0);
        assert_eq!(history[29], 1.0);
        assert!(
            braille_graph(&[1.0, 2.0, 3.0], 2)
                .iter()
                .all(|line| line.chars().count() == 2)
        );
        let (pf, dc) = render_graphs(&[1.0, 4.0], &[2.0], true, false, 30);
        assert!(pf.iter().all(|line| line.chars().count() == 30));
        assert!(dc.iter().all(String::is_empty));
        let (pf, dc) = render_graphs(&[1.0], &[2.0, 8.0], true, true, 30);
        assert!(graph_side_by_side(&pf[0], &dc[0], 80));
        assert!(!graph_side_by_side(&pf[0], &dc[0], 5));
        assert!(graph_side_by_side("PREFILL", "DECODE", 120));
        assert!(draft_status(Some((100, 75))).contains("75.0% · 75/100"));
        assert!(expert_status(Some((80, 20))).contains("80.0% · 80 hits / 20 misses"));
        assert_eq!(draft_status(Some((0, 0))), "DRAFT acceptance —");
        assert_eq!(expert_status(None), "EXPERT hit rate —");
        assert_eq!(quality_status(&Quality::default()), "");
        let quality = styled_quality_status(&Quality {
            drafts: Some((100, 75)),
            experts: Some((80, 20)),
        });
        assert!(quality.contains("DRAFT acceptance") && quality.contains("75.0%"));
        assert!(quality.contains("EXPERT hit rate") && quality.contains("80.0%"));
        assert_eq!(
            calibration_progress(1, 4, Duration::from_secs(8)),
            "25% · ETA 24s · 3 left"
        );
        assert_eq!(
            calibration_result(Some(1284.0), Some(32.6), Some((100, 75))),
            "PREFILL 1284 tok/s · DECODE 32.6 tok/s · DRAFT 75.0%"
        );
        assert_eq!(weighted_rate(120, 2.0), Some(60.0));
        assert_eq!(weighted_rate(0, 2.0), Some(0.0));
        assert_eq!(weighted_rate(20, 0.0), None);
        assert!(average_status("PREFILL", 120, 2.0).contains("60.0 tok/s"));
        assert_eq!(average_status("DECODE", 0, 0.0), "");
    }

    #[test]
    fn smoothing_uses_actual_elapsed_and_handles_empty_windows() {
        assert_eq!(smooth_rate(0.0, 0, 0.5), 0.0);
        assert_eq!(smooth_rate(12.0, 0, 0.5), 12.0);
        assert_eq!(smooth_rate(12.0, 0, 4.0), 12.0);
        let one_second = smooth_rate(0.0, 100, 1.0);
        let quarter_second = smooth_rate(0.0, 25, 0.25);
        assert!((one_second - 63.2).abs() < 0.2);
        assert!((quarter_second - 22.1).abs() < 0.2);
        assert!(smooth_rate(one_second, 0, 1.0) < one_second);
    }
}
