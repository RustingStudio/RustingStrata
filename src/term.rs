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
use std::sync::atomic::{AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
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
    phase: ProgressBar,
    prefill_progress: ProgressBar,
    summary: ProgressBar,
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
    pretty: bool,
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

/// The number of prompt tokens processed so far (`prefilled`'s counter), for live per-request progress.
pub fn prefilled_count() -> usize { PREFILLED.load(Relaxed) }

/// For `return_progress`: the tokens the running prompt took from the cache (`MAX`: not known yet), and
/// `PREFILLED` at that moment. One prompt at a time only, so `serve` does not report progress under `--parallel`.
static REUSED: AtomicUsize = AtomicUsize::new(usize::MAX);
static REUSED_BASE: AtomicUsize = AtomicUsize::new(0);

/// Forgets the previous prompt's cache count, before a new one starts.
pub fn reuse_reset() { REUSED.store(usize::MAX, Release); }

/// The running prompt takes `n` tokens from the cache; call before the rest runs.
pub fn reused(n: usize) {
    REUSED_BASE.store(PREFILLED.load(Relaxed), Relaxed);
    REUSED.store(n, Release);
}

/// `(cached, read since)` of the running prompt, once its cache count is known.
pub fn reuse_progress() -> Option<(usize, usize)> {
    let cached = REUSED.load(Acquire);
    (cached != usize::MAX).then(|| (cached, PREFILLED.load(Relaxed).saturating_sub(REUSED_BASE.load(Relaxed))))
}


/// Counts `n` reply tokens.
pub fn decoded(n: usize) {
    let before = DECODED.fetch_add(n, Relaxed);
    if n > 0 && before == HIDE_DECODE_AT.load(Relaxed) && before != usize::MAX {
        HIDE_DECODE_AT.store(usize::MAX, Relaxed);
        let mut guard = run().0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = guard.as_mut().filter(|r| !r.decode) {
            hide_decode_rows(r);
        }
    }
}

fn hide_decode_rows(r: &mut Run) {
    r.hidden_decode = true;
    if let Some(rows) = r.rows.take() {
        clear_rows(rows);
    }
}

fn make_rows(graph: bool) -> Rows {
    let multi = MultiProgress::with_draw_target(ProgressDrawTarget::stderr_with_hz(10));
    let header = multi.add(ProgressBar::no_length());
    let graph = graph.then(|| {
        (0..GRAPH_ROWS)
            .map(|_| multi.add(ProgressBar::no_length()))
            .collect::<Vec<_>>()
    });
    let phase = multi.add(ProgressBar::no_length());
    let prefill_progress = multi.add(ProgressBar::no_length());
    let summary = multi.add(ProgressBar::no_length());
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
    phase.set_style(plain.clone());
    prefill_progress.set_style(ProgressStyle::with_template("{msg}").unwrap());
    summary.set_style(plain.clone());
    details.set_style(plain.clone());
    quality.set_style(plain.clone());
    if let Some(graph) = &graph {
        for row in graph {
            row.set_style(plain.clone());
        }
    }

    Rows {
        multi,
        header,
        phase,
        prefill_progress,
        summary,
        details,
        quality,
        graph,
    }
}

fn clear_rows(rows: Rows) {
    for bar in [
        &rows.header,
        &rows.phase,
        &rows.prefill_progress,
        &rows.summary,
        &rows.details,
        &rows.quality,
    ] {
        bar.finish_and_clear();
    }
    if let Some(graph) = rows.graph {
        for row in graph {
            row.finish_and_clear();
        }
    }
    let _ = rows.multi.clear();
}

/// Configure the shared terminal renderer. Chat and generate suppress decode updates while text streams to stdout.
pub fn live(decode: bool, interval: Duration, pretty: bool, graph: bool) {
    *settings().lock().unwrap_or_else(|e| e.into_inner()) = (decode, interval, pretty, graph);
    let (lock, wake) = run();
    if let Some(r) = lock.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        r.decode = decode;
        r.interval = interval;
        r.pretty = pretty;
        r.graph_enabled = graph;
    }
    wake.notify_all();
    if !pretty || progress_enabled() {
        static WORKER: OnceLock<()> = OnceLock::new();
        WORKER.get_or_init(|| {
            std::thread::Builder::new()
                .name("strata-status".into())
                .spawn(status_worker)
                .expect("status worker");
        });
    }
}

const MAX_GRAPH_COLUMNS: usize = 50;
const MAX_GRAPH_SAMPLES: usize = MAX_GRAPH_COLUMNS * 2;
const MAX_PREFILL_COLUMN_WIDTH: usize = 30;

/// Width available to each side of a paired status line.
fn paired_column_width(width: usize) -> usize {
    width.saturating_sub(3) / 2
}

fn graph_column_width(width: usize) -> usize {
    // Each graph gets up to 50 columns, while narrow terminals scale down to
    // half the available width so both graphs and their separator still fit.
    paired_column_width(width).min(MAX_GRAPH_COLUMNS)
}

fn fit_column(value: &str, width: usize) -> String {
    let mut chars = value.chars();
    let mut out: String = chars.by_ref().take(width).collect();
    if chars.next().is_some() && width > 0 {
        out.pop();
        out.push('…');
    }
    let used = out.chars().count();
    out.push_str(&" ".repeat(width.saturating_sub(used)));
    out
}

fn paired_text(left: &str, right: &str, width: usize) -> String {
    // Status text should use all available terminal width, not the graph's cap.
    let column_width = paired_column_width(width);
    format!(
        "{} │ {}",
        fit_column(left, column_width),
        fit_column(right, column_width)
    )
}

/// Four terminal rows, with each Braille cell encoding two adjacent time samples.
const GRAPH_ROWS: usize = 4;
const BRAILLE_DOTS_PER_COLUMN: [u32; 4] = [0x40, 0x04, 0x02, 0x01];
const BRAILLE_DOTS_PER_RIGHT_COLUMN: [u32; 4] = [0x80, 0x20, 0x10, 0x08];

/// Convert a rate into a 0..=16 vertical height. A terminal row contains four
/// Braille dot rows, so the four stacked terminal rows form one 16-dot bar.
fn graph_height(rate: f64, max_rate: f64) -> usize {
    if !rate.is_finite() || rate <= 0.0 || !max_rate.is_finite() || max_rate <= 0.0 {
        0
    } else {
        (rate / max_rate * (GRAPH_ROWS * 4) as f64)
            .ceil()
            .clamp(1.0, (GRAPH_ROWS * 4) as f64) as usize
    }
}

/// Return the dots for one quarter of a vertically stacked bar. Rows are
/// ordered top-to-bottom, while Braille dot indices are filled bottom-to-top.
fn braille_row_bits(height: usize, dots: &[u32; 4], row: usize) -> u32 {
    let levels_below = (GRAPH_ROWS - 1 - row) * 4;
    let filled_here = height.saturating_sub(levels_below).min(4);
    dots.iter()
        .take(filled_here)
        .copied()
        .fold(0, |bits, dot| bits | dot)
}

/// Four terminal rows form a vertical graph. Each Braille cell carries two
/// adjacent time samples: the left dot column is the older sample and the
/// right dot column is the newer sample. The stacked rows extend bar height,
/// not the time axis.
fn braille_graph(values: &[f64], width: usize) -> Vec<String> {
    let width = width.min(MAX_GRAPH_COLUMNS);
    if width == 0 {
        return vec![String::new(); GRAPH_ROWS];
    }

    let sample_count = values.len().min(width * 2);
    let recent = &values[values.len().saturating_sub(sample_count)..];
    let max_rate = recent
        .iter()
        .copied()
        .filter(|rate| rate.is_finite() && *rate > 0.0)
        .fold(0.0_f64, f64::max);
    let mut rows = vec![String::new(); GRAPH_ROWS];

    for pair in recent.chunks(2) {
        let left = graph_height(pair[0], max_rate);
        let right = pair.get(1).map_or(0, |rate| graph_height(*rate, max_rate));
        for (row, output) in rows.iter_mut().enumerate() {
            let bits = braille_row_bits(left, &BRAILLE_DOTS_PER_COLUMN, row)
                | braille_row_bits(right, &BRAILLE_DOTS_PER_RIGHT_COLUMN, row);
            output.push(char::from_u32(0x2800 + bits).unwrap_or('⠀'));
        }
    }

    for row in &mut rows {
        let rendered = row.chars().count();
        row.push_str(&"⠀".repeat(width.saturating_sub(rendered)));
    }
    rows
}

fn set_graph_rows(
    rows: &Rows,
    prefill: &[f64],
    decode: &[f64],
    show_prefill: bool,
    show_decode: bool,
    width: usize,
) {
    let Some(graph) = &rows.graph else {
        return;
    };
    if width < 3 {
        clear_graph(rows);
        return;
    }
    let column_width = graph_column_width(width);
    let blank = vec!["⠀".repeat(column_width); GRAPH_ROWS];
    let p = if show_prefill {
        braille_graph(prefill, column_width)
    } else {
        blank.clone()
    };
    let d = if show_decode {
        braille_graph(decode, column_width)
    } else {
        blank
    };
    for row in 0..GRAPH_ROWS {
        graph[row].set_message(format!("{} │ {}", p[row], d[row]));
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

fn prefill_progress_style(bar_width: usize) -> ProgressStyle {
    ProgressStyle::with_template(&format!("{{bar:{bar_width}.green/green}} {{msg}}"))
        .unwrap()
        .progress_chars("─╸ ")
}

fn format_progress_count(n: usize) -> String {
    if n >= 10_000 {
        format!("{}k", n / 1_000)
    } else {
        format_count(n)
    }
}

/// Draw the prompt progress bar in the left column and reserve the right column
/// for the decode graph. Keeping both columns the same width prevents wrapping.
fn draw_prefill_progress(rows: &Rows, r: &Run, state: &Sample, width: usize) {
    let idle = r.persistent && r.active == 0;
    let total = if idle {
        r.last_prefill_tokens
    } else {
        r.expected_prefill
    };

    if total == 0 {
        rows.prefill_progress
            .set_style(ProgressStyle::with_template("{msg}").unwrap());
        rows.prefill_progress.set_message(String::new());
        return;
    }

    let completed = if idle {
        total
    } else {
        state.prefill.min(total)
    };
    // Keep the prefill progress layout unchanged; only the graph and paired
    // status text use the wider terminal-aware columns.
    let column_width = graph_column_width(width).min(MAX_PREFILL_COLUMN_WIDTH);
    let bar_width = column_width.saturating_sub(3).min(8).max(1);
    let message_width = column_width.saturating_sub(bar_width + 1);
    let eta = if completed >= total {
        "complete".to_string()
    } else if state.prefill_rate.is_finite() && state.prefill_rate > 0.0 {
        let remaining = total.saturating_sub(completed);
        let seconds = remaining as f64 / state.prefill_rate;
        let eta_duration = if !seconds.is_finite() || seconds >= u64::MAX as f64 {
            Duration::MAX
        } else {
            Duration::from_secs_f64(seconds.max(0.0))
        };
        format!("ETA {}", format_eta(eta_duration))
    } else {
        "ETA —".to_string()
    };
    let label = format!(
        "{}/{} {eta}",
        format_progress_count(completed),
        format_progress_count(total)
    );

    rows.prefill_progress
        .set_style(prefill_progress_style(bar_width));
    rows.prefill_progress.set_length(total.max(1) as u64);
    rows.prefill_progress
        .set_position(completed.min(total) as u64);
    rows.prefill_progress.set_message(format!(
        "{} │ {}",
        fit_column(&label, message_width),
        " ".repeat(column_width)
    ));
}

fn push_graph_sample(history: &mut std::collections::VecDeque<f64>, rate: f64) {
    if history.len() == MAX_GRAPH_SAMPLES {
        let _ = history.pop_front();
    }
    history.push_back(rate);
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

#[cfg(test)]
fn average_status(phase: &str, tokens: usize, seconds: f64) -> String {
    weighted_rate(tokens, seconds).map_or_else(String::new, |rate| {
        format!(
            "AVG {phase} · {rate:.1} tok/s · {} tokens · {} elapsed",
            format_count(tokens),
            format_duration(Duration::from_secs_f64(seconds))
        )
    })
}

#[cfg(test)]
fn server_average_status(requests: usize, phase: &str, tokens: usize, seconds: f64) -> String {
    if requests == 0 {
        String::new()
    } else {
        average_status(phase, tokens, seconds)
    }
}

#[cfg(test)]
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
        rows.phase.set_message(format!(
            "SAMPLE {}/{}",
            r.calibration.completed, r.calibration.total
        ));
        rows.prefill_progress.set_style(prefill_bar_style());
        rows.prefill_progress
            .set_length(r.calibration.total.max(1) as u64);
        rows.prefill_progress
            .set_position(r.calibration.completed.min(r.calibration.total) as u64);
        rows.prefill_progress.set_prefix("CAL");
        let calibration_elapsed = r
            .calibration
            .started
            .map_or(Duration::ZERO, |t| t.elapsed());
        rows.prefill_progress.set_message(calibration_progress(
            r.calibration.completed,
            r.calibration.total,
            calibration_elapsed,
        ));
        rows.summary.set_message(r.calibration.result.clone());
        rows.details.set_message(String::new());
        rows.quality.set_message(String::new());
        clear_graph(rows);
        return;
    }

    let width = terminal_width();
    if r.persistent && r.active == 0 {
        rows.header.set_message(if r.requests == 0 {
            "SERVER · waiting for requests".into()
        } else {
            format!("SERVER · idle · {} requests", r.requests)
        });

        let p_avg = weighted_rate(r.prefill_tokens, r.prefill_seconds).map_or_else(
            || "—".to_string(),
            |rate| format!("{} tok/s", format_compact_rate(rate)),
        );
        let d_avg = weighted_rate(r.decode_tokens, r.decode_seconds).map_or_else(
            || "—".to_string(),
            |rate| format!("{} tok/s", format_compact_rate(rate)),
        );
        let p_last_rate = weighted_rate(r.last_prefill_tokens, r.last_prefill_seconds)
            .map_or_else(String::new, |rate| {
                format!(" · {} tok/s", format_compact_rate(rate))
            });
        let d_last_rate = weighted_rate(r.last_decode_tokens, r.last_decode_seconds)
            .map_or_else(String::new, |rate| {
                format!(" · {} tok/s", format_compact_rate(rate))
            });
        let p_last = if r.requests == 0 {
            "LAST —".to_string()
        } else {
            let cached = if r.last_cached_tokens > 0 {
                format!(" +{}c", format_progress_count(r.last_cached_tokens))
            } else {
                String::new()
            };
            format!(
                "LAST {} new{cached}{p_last_rate}",
                format_compact_count(r.last_prefill_tokens)
            )
        };
        let d_last = if r.requests == 0 {
            "LAST —".to_string()
        } else {
            format!(
                "LAST {}{d_last_rate}",
                format_compact_count(r.last_decode_tokens)
            )
        };

        rows.phase.set_message(paired_text(
            &format!("PREFILL AVG {p_avg}"),
            &format!("DECODE AVG {d_avg}"),
            width,
        ));
        draw_prefill_progress(rows, r, &state, width);
        rows.summary
            .set_style(ProgressStyle::with_template("{wide_msg:!}").unwrap());
        rows.summary.set_prefix("");
        rows.summary
            .set_message(paired_text(&p_last, &d_last, width));
        rows.details.set_message(String::new());
        rows.quality.set_message(styled_quality_status(&r.quality));
        set_graph_rows(
            rows,
            &state.prefill_history,
            &state.decode_history,
            !state.prefill_history.is_empty(),
            !state.decode_history.is_empty(),
            width,
        );
        return;
    }

    let prefill_pending = r.expected_prefill > state.prefill;
    let (mut prefill_visible, mut decode_visible) = visible_phases(
        state.prefill_delta,
        state.decode_delta,
        prefill_pending,
        r.decode,
        state.prefill,
        state.decode,
    );
    prefill_visible |= !state.prefill_history.is_empty();
    decode_visible |= r.decode && !state.decode_history.is_empty();

    let p_rate = if state.prefill_rate > 0.0 {
        format!("{} tok/s", format_compact_rate(state.prefill_rate))
    } else {
        "— tok/s".to_string()
    };
    let d_rate = if state.decode_rate > 0.0 {
        format!("{} tok/s", format_compact_rate(state.decode_rate))
    } else {
        "— tok/s".to_string()
    };
    let p_phase = if prefill_visible {
        format!("PREFILL {} · {p_rate}", format_compact_count(state.prefill))
    } else {
        "PREFILL —".to_string()
    };
    let d_phase = if decode_visible {
        format!("DECODE {} · {d_rate}", format_compact_count(state.decode))
    } else {
        "DECODE —".to_string()
    };
    rows.phase
        .set_message(paired_text(&p_phase, &d_phase, width));
    draw_prefill_progress(rows, r, &state, width);

    if r.persistent {
        let p_avg = weighted_rate(r.prefill_tokens, r.prefill_seconds).map_or_else(
            || "—".to_string(),
            |rate| format!("{} tok/s", format_compact_rate(rate)),
        );
        let d_avg = weighted_rate(r.decode_tokens, r.decode_seconds).map_or_else(
            || "—".to_string(),
            |rate| format!("{} tok/s", format_compact_rate(rate)),
        );
        let p_last_rate = weighted_rate(r.last_prefill_tokens, r.last_prefill_seconds)
            .map_or_else(String::new, |rate| {
                format!(" · {} tok/s", format_compact_rate(rate))
            });
        let d_last_rate = weighted_rate(r.last_decode_tokens, r.last_decode_seconds)
            .map_or_else(String::new, |rate| {
                format!(" · {} tok/s", format_compact_rate(rate))
            });
        let p_last = if r.requests == 0 {
            "LAST —".to_string()
        } else {
            let cached = if r.last_cached_tokens > 0 {
                format!(" +{}c", format_progress_count(r.last_cached_tokens))
            } else {
                String::new()
            };
            format!(
                "LAST {} new{cached}{p_last_rate}",
                format_compact_count(r.last_prefill_tokens)
            )
        };
        let d_last = if r.requests == 0 {
            "LAST —".to_string()
        } else {
            format!(
                "LAST {}{d_last_rate}",
                format_compact_count(r.last_decode_tokens)
            )
        };
        rows.summary
            .set_style(ProgressStyle::with_template("{wide_msg:!}").unwrap());
        rows.summary.set_prefix("");
        rows.summary.set_message(paired_text(
            &format!("AVG {p_avg} · {p_last}"),
            &format!("AVG {d_avg} · {d_last}"),
            width,
        ));
    } else {
        rows.summary
            .set_style(ProgressStyle::with_template("{wide_msg:!}").unwrap());
        rows.summary.set_prefix("");
        rows.summary.set_message(String::new());
    }

    set_graph_rows(
        rows,
        &state.prefill_history,
        &state.decode_history,
        prefill_visible,
        decode_visible,
        width,
    );
    rows.details.set_message(format!(
        "ELAPSED {} · {} active request{}",
        elapsed,
        r.active,
        if r.active == 1 { "" } else { "s" }
    ));
    rows.quality.set_message(styled_quality_status(&r.quality));
}

fn clear_graph(rows: &Rows) {
    if let Some(graph) = &rows.graph {
        for row in graph {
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

// Hold the run lock through drawing so a turn cannot end or start streaming after validation.
fn with_current_status(snapshot: &Run, draw: impl FnOnce()) {
    let guard = run().0.lock().unwrap_or_else(|e| e.into_inner());
    if guard.as_ref().is_some_and(|current| {
        current.started == snapshot.started && current.active > 0 && !current.hidden_decode
    }) {
        draw();
    }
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
            // Time the draw by the clock, not by `timed_out`: a wait can wake spuriously (on Windows many times a
            // second while the expert threads run), and then no line was drawn for the whole reply.
            if let Some(snapshot) = guard.as_ref().filter(|r| r.active > 0)
                && (last_draw.elapsed() >= interval || timed.timed_out() && terminal_width() != drawn_width)
            {
                let snapshot = snapshot.clone();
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
                    p_rate = sample_rate(dp, secs);
                    push_graph_sample(&mut p_history, p_rate);
                }
                if dd > 0 {
                    d_rate = sample_rate(dd, secs);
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
            session = Some(r.started);
            continue;
        }
        drop(guard);
        if session != Some(r.started) {
            session = Some(r.started);
            if !r.persistent {
                p_history.clear();
                d_history.clear();
            }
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
        }
        let now = Instant::now();
        let (p, d) = (PREFILLED.load(Relaxed), DECODED.load(Relaxed));
        let (p_total, d_total) = (p.saturating_sub(r.p0), d.saturating_sub(r.d0));
        let (dp, dd) = (p.saturating_sub(last_p), d.saturating_sub(last_d));
        let secs = now.duration_since(at).as_secs_f64().max(1e-9);
        if dp > 0 {
            p_rate = sample_rate(dp, secs);
        }
        if dd > 0 {
            d_rate = sample_rate(dd, secs);
        }
        // Prefill may still be in flight after another parallel slot starts decoding.
        if dp > 0 {
            push_graph_sample(&mut p_history, p_rate);
        }
        if dd > 0 {
            push_graph_sample(&mut d_history, d_rate);
        }
        if !r.pretty {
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
                    // Plain status has no inline rows. Use status directly because say locks the run.
                    with_current_status(&r, || eprintln!("{}", status(&line)));
                }
            }
            last_draw = Instant::now();
            drawn_width = terminal_width();
        } else if let Some(rows) = &r.rows {
            with_current_status(&r, || {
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
            });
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

fn sample_rate(delta: usize, elapsed_s: f64) -> f64 {
    if delta == 0 || !elapsed_s.is_finite() || elapsed_s <= 0.0 {
        0.0
    } else {
        delta as f64 / elapsed_s
    }
}

fn format_compact_count(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 10_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        format_count(n)
    }
}

fn format_compact_rate(n: f64) -> String {
    if n >= 100.0 {
        format_count(n.round() as usize)
    } else {
        format!("{n:.1}")
    }
}

#[cfg(test)]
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

fn format_speed(phase: &str, count: usize, rate: f64, suffix: &str) -> String {
    format!("{phase}: {rate:.1} tok/s, {count} tok{suffix}")
}

fn completed_speed(phase: &str, count: usize, elapsed: Duration, suffix: &str) -> String {
    let rate = if elapsed.is_zero() {
        0.0
    } else {
        count as f64 / elapsed.as_secs_f64()
    };
    format_speed(phase, count, rate, suffix)
}

/// Report completed interactive work. Prefill counts only tokens processed on this turn.
pub fn completed_turn(
    prefill: Option<(usize, Duration)>,
    decode: (usize, Duration),
    decode_suffix: &str,
) {
    if let Some((count, elapsed)) = prefill {
        say(&completed_speed("prefill", count, elapsed, ""));
    }
    let (count, elapsed) = decode;
    say(&completed_speed("decode", count, elapsed, decode_suffix));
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
        return (decode && nd > 0)
            .then(|| format_speed("decode", dd, nd as f64 / window_s.max(1e-9), ""));
    }
    (np > 0).then(|| format_speed("prefill", dp, dp as f64 / prefill_s.max(1e-9), ""))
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
            let (decode, interval, pretty, graph_enabled) =
                *settings().lock().unwrap_or_else(|e| e.into_inner());
            let rows = (pretty && progress_enabled()).then(|| make_rows(graph_enabled));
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
                pretty,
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
    /// Process a known number of new prompt tokens in a serial interactive turn, keeping any
    /// incremental backend counts and filling in the remainder after the work returns.
    pub fn prefill<T>(
        &mut self,
        new_tokens: usize,
        cached: usize,
        work: impl FnOnce() -> T,
    ) -> (T, Duration) {
        self.prefill_total(new_tokens);
        self.prefill_cached(cached);
        let before = prefilled_count();
        let start = Instant::now();
        let result = work();
        let elapsed = start.elapsed();
        let counted = prefilled_count().wrapping_sub(before);
        prefilled(new_tokens.saturating_sub(counted));
        (result, elapsed)
    }

    /// Clear prefill rows before the first streamed text when live decode is disabled.
    pub fn streaming(&self) {
        let mut guard = run().0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = guard.as_mut().filter(|r| !r.decode) {
            HIDE_DECODE_AT.store(usize::MAX, Relaxed);
            hide_decode_rows(r);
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

pub fn server_status(interval: Duration, pretty: bool, graph: bool) -> ServerStatus {
    live(true, interval, pretty, graph);
    let (lock, wake) = run();
    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(r) = guard.as_mut() {
        r.persistent = true;
        r.dirty = true;
    } else {
        let (decode, interval, pretty, graph_enabled) =
            *settings().lock().unwrap_or_else(|e| e.into_inner());
        let rows = (pretty && progress_enabled()).then(|| make_rows(graph_enabled));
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
            pretty,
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
        .replace("draft acceptance", "\x1b[1;33mdraft acceptance\x1b[0m");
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

/// `STRATA_VERBOSE` is set: the run also prints the lines for developers and bug reports ([`detail!`](crate::detail)).
pub fn verbose() -> bool {
    std::env::var_os("STRATA_VERBOSE").is_some()
}

/// A [`say!`](crate::say) line that only a developer reads: printed with `STRATA_VERBOSE=1`.
#[macro_export]
macro_rules! detail {
    ($($t:tt)*) => { if $crate::term::verbose() { $crate::say!($($t)*) } };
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
        assert!(!status_on(true, "attn_decode_gqa*").contains("\x1b[1;33mdecode\x1b[0m"));
        assert!(!status_on(true, "attn_prefill_*").contains("\x1b[1;32mprefill\x1b[0m"));
        assert_eq!(paint(false, "1", "a"), "a");
    }

    #[test]
    fn paired_metrics_use_available_terminal_width_without_changing_graph_caps() {
        assert_eq!(format_compact_count(512), "512");
        assert_eq!(format_compact_count(12_345), "12.3k");
        assert_eq!(format_compact_rate(32.6), "32.6");
        assert_eq!(format_compact_rate(1_284.0), "1,284");

        assert_eq!(paired_column_width(2), 0);
        assert_eq!(paired_column_width(120), 58);
        assert_eq!(graph_column_width(2), 0);
        assert_eq!(graph_column_width(3), 0);
        assert_eq!(graph_column_width(80), 38);
        assert_eq!(graph_column_width(120), 50);
        assert_eq!(graph_column_width(300), 50);
        assert_eq!(MAX_GRAPH_SAMPLES, 100);

        let width = 120;
        let left = "AVG 90.2 tok/s · LAST 57 new";
        let right = "AVG 25.8 tok/s · LAST 511 · 3.0s";
        let paired = paired_text(left, right, width);
        assert_eq!(paired.chars().count(), paired_column_width(width) * 2 + 3);
        let divider = paired.find('│').unwrap();
        assert!(paired[..divider].trim_end().ends_with(left));
        assert!(
            paired[divider + '│'.len_utf8()..]
                .trim_start()
                .starts_with(right)
        );
        assert!(!paired.contains('…'));
        assert!(!paired.contains('\n'));

        // Narrow terminals still trim safely rather than wrapping the row.
        let narrow = paired_text(left, right, 24);
        assert_eq!(narrow.chars().count(), paired_column_width(24) * 2 + 3);
        assert!(narrow.contains('…'));
    }

    #[test]
    fn prefill_progress_helpers_are_present_and_handle_large_counts() {
        assert_eq!(format_progress_count(0), "0");
        assert_eq!(format_progress_count(9_999), "9,999");
        assert_eq!(format_progress_count(10_000), "10k");
        assert_eq!(format_progress_count(15_999), "15k");

        // Constructing these styles validates their indicatif templates.
        let _ = prefill_bar_style();
        let _ = prefill_progress_style(1);
        let _ = prefill_progress_style(8);
        assert!(terminal_width() >= 1);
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

    static LIVE_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn consecutive_chat_turns_have_independent_live_accounting() {
        let _test_guard = LIVE_TEST_LOCK.lock().unwrap();
        for (new_tokens, cached, incremental, reply) in [(12, 0, 12, 4), (5, 15, 2, 0)] {
            let (p0, d0) = (prefilled_count(), DECODED.load(Relaxed));
            let mut live = Live::start();
            live.prefill(new_tokens, cached, || prefilled(incremental));
            live.streaming();
            decoded(reply);
            {
                let guard = run().0.lock().unwrap();
                let state = guard.as_ref().unwrap();
                assert_eq!(state.active, 1);
                assert_eq!(state.p0, p0);
                assert_eq!(state.d0, d0);
                assert_eq!(state.expected_prefill, new_tokens);
                assert_eq!(state.cached_prefill, cached);
                assert_eq!(prefilled_count() - state.p0, new_tokens);
                assert_eq!(DECODED.load(Relaxed) - state.d0, reply);
                assert!(state.hidden_decode);
            }
            drop(live);
            assert!(run().0.lock().unwrap().is_none());
        }
    }

    #[test]
    fn live_status_discards_snapshots_after_streaming_and_between_turns() {
        let _test_guard = LIVE_TEST_LOCK.lock().unwrap();
        let snapshot = || run().0.lock().unwrap().as_ref().unwrap().clone();
        let mut drawn = Vec::new();

        let first_turn = Live::start();
        let first_prefill = snapshot();
        with_current_status(&first_prefill, || drawn.push("first prefill"));
        first_turn.streaming();
        with_current_status(&first_prefill, || drawn.push("first stream"));
        drop(first_turn);
        with_current_status(&first_prefill, || drawn.push("between turns"));

        let second_turn = Live::start();
        let second_prefill = snapshot();
        with_current_status(&first_prefill, || drawn.push("stale first prefill"));
        with_current_status(&second_prefill, || drawn.push("second prefill"));
        second_turn.streaming();
        with_current_status(&second_prefill, || drawn.push("second stream"));
        drop(second_turn);

        assert_eq!(drawn, ["first prefill", "second prefill"]);
    }

    #[test]
    fn completed_speed_formats_chat_summaries_and_empty_replies() {
        assert_eq!(
            completed_speed("prefill", 256, Duration::from_secs_f64(8.65), ""),
            "prefill: 29.6 tok/s, 256 tok"
        );
        assert_eq!(
            completed_speed(
                "decode",
                64,
                Duration::from_secs_f64(13.6),
                ", expert hit rate 75.0%"
            ),
            "decode: 4.7 tok/s, 64 tok, expert hit rate 75.0%"
        );
        assert_eq!(
            completed_speed("decode", 0, Duration::ZERO, ""),
            "decode: 0.0 tok/s, 0 tok"
        );
        assert_eq!(
            completed_speed("decode", 1, Duration::ZERO, ""),
            "decode: 0.0 tok/s, 1 tok"
        );
    }

    #[test]
    fn phase_switching_only_shows_active_work_and_eta_is_prefill_only() {
        assert_eq!(visible_phases(0, 10, false, true, 4096, 10), (true, true));
        assert_eq!(visible_phases(10, 0, true, true, 100, 0), (true, false));
        assert_eq!(visible_phases(10, 4, true, true, 100, 4), (true, true));
        assert_eq!(visible_phases(0, 0, false, true, 4096, 128), (true, true));
        assert_eq!(visible_phases(0, 0, false, true, 0, 0), (false, false));
        assert_eq!(format_count(4096), "4,096");
        assert_eq!(format_compact_count(15_000), "15.0k");
        assert_eq!(format_compact_rate(500.0), "500");
        assert_eq!(format_compact_rate(5_000.0), "5,000");
        assert_eq!(format_compact_rate(32.6), "32.6");
        assert_eq!(sample_rate(500, 1.0), 500.0);
        assert_eq!(sample_rate(2_500, 0.5), 5_000.0);
        assert_eq!(sample_rate(0, 1.0), 0.0);

        assert_eq!(graph_height(1.0, 16.0), 1);
        assert_eq!(graph_height(4.0, 16.0), 4);
        assert_eq!(graph_height(8.0, 16.0), 8);
        assert_eq!(graph_height(16.0, 16.0), 16);
        assert_eq!(graph_height(f64::NAN, 16.0), 0);
        assert_eq!(graph_height(f64::INFINITY, 16.0), 0);

        // One cell has two temporal samples, left-to-right. Four terminal
        // rows extend each bar vertically to 16 Braille dot levels.
        let graph = braille_graph(&[16.0, 1.0], 1);
        assert_eq!(graph.len(), GRAPH_ROWS);
        assert!(graph.iter().all(|row| row.chars().count() == 1));
        let codes: Vec<u32> = graph
            .iter()
            .map(|row| row.chars().next().unwrap() as u32 - 0x2800)
            .collect();
        assert_eq!(codes, vec![0x47, 0x47, 0x47, 0xC7]);

        // A newer/right-hand sample alone fills only the right Braille column.
        let right_only = braille_graph(&[0.0, 16.0], 1);
        let right_codes: Vec<u32> = right_only
            .iter()
            .map(|row| row.chars().next().unwrap() as u32 - 0x2800)
            .collect();
        assert_eq!(right_codes, vec![0xB8; GRAPH_ROWS]);

        // Each pair occupies one glyph; samples beyond the visible window are
        // cropped from the left, preserving the most recent rates.
        let graph = braille_graph(&[1.0, 2.0, 3.0], 2);
        assert_eq!(graph.len(), GRAPH_ROWS);
        assert!(graph.iter().all(|row| row.chars().count() == 2));
        let narrow = graph_column_width(2);
        assert_eq!(narrow, 0);
        assert_eq!(graph_column_width(3), 0);
        assert_eq!(graph_column_width(80), 38);
        assert_eq!(graph_column_width(120), 50);
        assert_eq!(graph_column_width(300), 50);

        let mut history = std::collections::VecDeque::new();
        for n in 1..=MAX_GRAPH_SAMPLES {
            push_graph_sample(&mut history, n as f64);
        }
        assert_eq!(history.len(), MAX_GRAPH_SAMPLES);
        assert_eq!(history.front(), Some(&1.0));
        assert_eq!(history.back(), Some(&(MAX_GRAPH_SAMPLES as f64)));
        push_graph_sample(&mut history, (MAX_GRAPH_SAMPLES + 1) as f64);
        assert_eq!(history.len(), MAX_GRAPH_SAMPLES);
        assert_eq!(history.front(), Some(&2.0));
        assert_eq!(history.back(), Some(&((MAX_GRAPH_SAMPLES + 1) as f64)));

        let p = format!(
            "PREFILL {}/{} uncached · {} cached · {} tok/s · ETA {}",
            format_count(4096),
            format_count(8192),
            format_count(512),
            format_compact_rate(1284.0),
            format_duration(Duration::from_millis(3190))
        );
        let d = format!(
            "DECODE {} generated · {} tok/s",
            format_count(128),
            format_compact_rate(32.6)
        );
        assert!(
            p.contains("4,096/8,192 uncached")
                && p.contains("512 cached")
                && p.contains("ETA 3.19s")
        );
        assert!(d.contains("128 generated") && d.contains("32.6 tok/s") && !d.contains("ETA"));
        assert_eq!(format_eta(Duration::from_millis(3190)), "3.2s");
        assert_eq!(format_progress_count(15_000), "15k");
        assert!(ProgressStyle::with_template("{bar:8.green/green} {msg}").is_ok());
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
    fn measured_rate_uses_the_actual_elapsed_window() {
        assert_eq!(sample_rate(500, 1.0), 500.0);
        assert_eq!(sample_rate(250, 0.5), 500.0);
        assert_eq!(sample_rate(2_500, 0.5), 5_000.0);
        assert_eq!(sample_rate(0, 0.5), 0.0);
        assert_eq!(sample_rate(100, 0.0), 0.0);
        assert_eq!(format_compact_rate(500.0), "500");
        assert_eq!(format_compact_rate(5_000.0), "5,000");
    }
}
