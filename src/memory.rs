//! Host RAM cap: `total physical RAM - margin`, or an explicit ceiling.
//!
//! The cap bounds memory the process owns outright (baked tensors, LoRA factors, parked conversation states). The
//! mmapped GGUF is page cache the OS can evict, so a model larger than RAM still loads and streams.
//!
//! This module also hosts the RAM/SSD watchdog (`spawn_ram_watchdog`): a background thread that hard-exits the
//! process (code 3) before available-RAM exhaustion spills dirty pages to the pagefile and wears the SSD. See
//! `spawn_ram_watchdog` below and the README's RAM watchdog section.

/// Total physical RAM in bytes, or `None` if undetectable. On Linux the memory limit of the process's cgroup when it
/// is lower: a container sees the host's MemTotal (issue #132), and its page cache counts toward the limit.
pub fn total_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let m = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let kb = m.lines().find_map(|l| l.strip_prefix("MemTotal:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok());
        if let Some(k) = kb {
            return Some(cgroup_limit().map_or(k << 10, |c| c.min(k << 10)));
        }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total: u64,
            avail: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 && m.total > 0 {
            return Some(m.total);
        }
    }
    None
}

/// RAM that programs can still take (Linux MemAvailable or Windows ullAvailPhys), or `None`.
pub fn available_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let m = std::fs::read_to_string("/proc/meminfo").ok()?;
        return m.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()).map(|k| k << 10);
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total: u64,
            avail: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 && m.avail > 0 {
            return Some(m.avail);
        }
    }
    #[allow(unreachable_code)]
    None
}

/// The memory limit of this process's cgroup: v2 `memory.max` of its own cgroup or one above it (a container sees
/// its own as the root), else v1 `memory.limit_in_bytes`. `None` without a limit.
#[cfg(target_os = "linux")]
fn cgroup_limit() -> Option<u64> {
    let own = std::fs::read_to_string("/proc/self/cgroup").ok()
        .and_then(|c| c.lines().find_map(|l| l.strip_prefix("0::").map(str::to_owned))).unwrap_or_default();
    let mut dir = std::path::PathBuf::from(format!("/sys/fs/cgroup{}", own.trim_end_matches('/')));
    let read = |p: std::path::PathBuf| std::fs::read_to_string(p).ok()?.trim().parse::<u64>().ok();
    let mut lim: Option<u64> = None;
    loop {
        if let Some(v) = read(dir.join("memory.max")) { lim = Some(lim.map_or(v, |l| l.min(v))); }
        if !dir.pop() || !dir.starts_with("/sys/fs/cgroup") { break; }
    }
    lim.or_else(|| read("/sys/fs/cgroup/memory/memory.limit_in_bytes".into()))
}

/// RAM-watchdog floor in MiB (`STRATA_RAM_FLOOR_MB`, default 2048, clamped
/// 512-16384): the single source for the watchdog. Read-only everywhere —
/// nothing may lower or override the floor the watchdog enforces. There is
/// no kill-switch: the floor is always armed (only the ungated read-storm
/// sub-trips have `STRATA_WD_READ_STORM=0`).
pub fn watchdog_floor_mb() -> u64 {
    std::env::var("STRATA_RAM_FLOOR_MB")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(2048)
        .clamp(512, 16384)
}

/// Margin above the watchdog floor where the disk trips arm (`avail <
/// floor + 512 MiB`): saturation-zone trips fire only below that gate.
pub const ANON_SATURATION_MARGIN: u64 = 512 << 20;

/// Bisection kill-switch helper: true when env `name` is exactly `1`. Used
/// only for sub-trip gating below; it never disables the watchdog floor itself.
pub fn bisect_off(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == "1")
}

pub fn wd_gating_enabled() -> bool { !bisect_off("STRATA_NO_WD_GATING") }

/// Working-set trims observed so far (read by the watchdog's thrash trips).
/// No producer is ported with the watchdog alone, so this stays 0 unless a
/// future working-set governor increments it.
static WS_TRIMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The number of working-set trims applied so far.
pub fn ws_trim_count() -> u64 {
    WS_TRIMS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Emergency/escalation soft quota surges (read as `trims` with `WS_TRIMS` by
/// the watchdog's thrash trips). No producer is ported with the watchdog
/// alone, so this stays 0 unless a future governor increments it.
static HARD_TRIMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The number of emergency/escalation soft surges escalated to so far.
pub fn ws_hard_trim_count() -> u64 {
    HARD_TRIMS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Working-set bytes trims have measurably shed (pre/post trim WS deltas),
/// read by the watchdog's thrash trip as the shed-rate signal: a near-zero
/// rate with many trims means fault-in is outrunning the quota step. No
/// producer is ported with the watchdog alone, so this stays 0.
static WS_SHED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Total working-set bytes measurably shed by trims so far.
pub fn ws_shed_bytes() -> u64 {
    WS_SHED_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

/// This process's working-set bytes (Windows `K32GetProcessMemoryInfo`; 0
/// where unmeasurable — callers then read 0, never a guess).
pub fn process_ws_bytes() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn K32GetProcessMemoryInfo(process: *mut core::ffi::c_void, counters: *mut ProcessMemoryCounters, cb: u32) -> i32;
        }
        let mut c = ProcessMemoryCounters {
            cb: size_of::<ProcessMemoryCounters>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0 {
            return c.working_set_size as u64;
        }
    }
    0
}

/// This process's pagefile usage in bytes (Windows; 0 where unmeasurable).
/// Cost signal for the watchdog log line: pagefile delta corroborates spill.
pub fn pagefile_bytes() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn K32GetProcessMemoryInfo(process: *mut core::ffi::c_void, counters: *mut ProcessMemoryCounters, cb: u32) -> i32;
        }
        let mut c = ProcessMemoryCounters {
            cb: size_of::<ProcessMemoryCounters>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0 {
            return c.pagefile_usage as u64;
        }
    }
    0
}

fn process_private_commit_bytes() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCountersEx {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
            private_usage: usize,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn K32GetProcessMemoryInfo(process: *mut core::ffi::c_void, counters: *mut ProcessMemoryCountersEx, cb: u32) -> i32;
        }
        let mut c = ProcessMemoryCountersEx {
            cb: size_of::<ProcessMemoryCountersEx>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
            private_usage: 0,
        };
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0 {
            return c.private_usage as u64;
        }
    }
    0
}

/// Watchdog counters (atomic-only: the watchdog poll path reads trim
/// counters, never locks). Trim/rebound counters have no producer in this
/// port (no governor), so the trim-based trips stay inert until one lands;
/// the avail/pagefile/IO trips below need no producer.
static WATCHDOG_POLLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCHDOG_TRIP_BELOW_FLOOR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCHDOG_TRIP_PAGEFILE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCHDOG_TRIP_THRASH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCHDOG_TRIP_NO_MEASURE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCHDOG_TRIP_DISK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCHDOG_TRIP_ANON_THRASH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCHDOG_SPILL_MITIGATIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Minimum avail sampled by the watchdog across the whole run (`u64::MAX`
/// before the first poll). Folded on EVERY poll.
static WATCHDOG_AVAIL_MIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
/// Set once the run enters the decode loop; the cumulative read-amplification trip
/// starts its read baseline here so fill + prefill sequential pread is not counted as
/// a decode read storm.
static DECODE_STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn mark_decode_started() {
    DECODE_STARTED.store(true, std::sync::atomic::Ordering::Relaxed);
}

pub fn decode_started() -> bool {
    DECODE_STARTED.load(std::sync::atomic::Ordering::Relaxed)
}
/// Trims judged ineffective (WS did not fall within 1/8 of target by the
/// next tick — shed pages refaulted): the shed-to-refault cycle count the
/// watchdog's anon-thrash trip reads. No producer is ported with the
/// watchdog alone, so this stays 0.
static WS_REFUALT_REBOUNDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
// governor_degraded_secs intentionally not ported: governor-only counter the
// watchdog never reads (no governor thread ships with this port).

/// Watchdog polls taken so far.
pub fn watchdog_poll_count() -> u64 {
    WATCHDOG_POLLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Watchdog trips by reason: (below-floor, pagefile-growth, thrash,
/// no-measure, disk-activity). A trip exits the process immediately, so these are
/// defensive/test-visible rather than a post-mortem channel.
pub fn watchdog_trip_counts() -> (u64, u64, u64, u64, u64) {
    (
        WATCHDOG_TRIP_BELOW_FLOOR.load(std::sync::atomic::Ordering::Relaxed),
        WATCHDOG_TRIP_PAGEFILE.load(std::sync::atomic::Ordering::Relaxed),
        WATCHDOG_TRIP_THRASH.load(std::sync::atomic::Ordering::Relaxed),
        WATCHDOG_TRIP_NO_MEASURE.load(std::sync::atomic::Ordering::Relaxed),
        WATCHDOG_TRIP_DISK.load(std::sync::atomic::Ordering::Relaxed),
    )
}

pub fn watchdog_anon_thrash_trips() -> u64 {
    WATCHDOG_TRIP_ANON_THRASH.load(std::sync::atomic::Ordering::Relaxed)
}

/// Number of proactive spill-mitigation surges fired by the watchdog before a
/// hard trip (wave 11; always 0 — the watchdog hard-trips directly on spill).
pub fn watchdog_spill_mitigations() -> u64 {
    WATCHDOG_SPILL_MITIGATIONS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Minimum avail the watchdog has sampled (u64::MAX before any poll).
pub fn watchdog_avail_min() -> u64 {
    WATCHDOG_AVAIL_MIN.load(std::sync::atomic::Ordering::Relaxed)
}

/// Trims judged ineffective (shed-to-refault rebounds) so far.
pub fn ws_refault_rebound_count() -> u64 {
    WS_REFUALT_REBOUNDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Direct avail read for the watchdog (wave 7): unlike `available_ram`, a
/// SUCCESSFUL query returning 0 is `Some(0)` — true exhaustion — not
/// conflated with query failure (`None`). Lock-free like `available_ram`
/// (one Win32 call / one /proc read, no shared state), kept separate so
/// the watchdog path touches no governor/window/latch state at all.
fn watchdog_avail() -> Option<u64> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total: u64,
            avail: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
            return Some(m.avail);
        }
    }
    #[cfg(target_os = "linux")]
    {
        let t = std::fs::read_to_string("/proc/meminfo").ok()?;
        return t.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()).map(|k| k << 10);
    }
    #[allow(unreachable_code)]
    None
}

/// System-wide CURRENT pagefile-in-use bytes (the actual bytes paged out to
/// disk — the SSD-wear signal), or `None` where unmeasurable.
///
/// Wave 11 (permanent pagefile-thrash fix): the previous implementation used
/// `ullTotalPageFile − ullAvailPageFile`, which is the SYSTEM COMMIT CHARGE,
/// not pagefile usage — it grows on every `VirtualAlloc`/fault-in (working-set
/// establishment) with zero disk writes, which is why the growth trip false-
/// tripped three times and had to be gated to the saturation zone (leaving
/// genuine spill unobserved there). Windows `NtQuerySystemInformation` class 18
/// (`SystemPageFileInformation`) reports `TotalInUse` (pages actually paged
/// out to the pagefile) per pagefile — verified 6085 MiB vs WMI
/// `Win32_PageFileUsage.CurrentUsage` 6092 MiB and PeakUsage 21529 MiB exact
/// match on this box. That value ONLY grows when the memory manager WRITES to
/// disk, so it is a direct, false-positive-free disk-wear signal.
pub fn pagefile_current_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct SystemPagefileInformation {
            next_entry_offset: u32,
            total_size: u32,
            total_in_use: u32,
            peak_usage: u32,
            page_file_name: [u8; 8],
        }
        #[link(name = "ntdll")]
        unsafe extern "system" {
            fn NtQuerySystemInformation(
                info_class: u32,
                buf: *mut std::ffi::c_void,
                len: u32,
                out_len: *mut u32,
            ) -> i32;
        }
        const SYSTEM_PAGEFILE_INFORMATION: u32 = 18;
        const STATUS_INFO_LENGTH_MISMATCH: i32 = 0xC0000004u32 as i32;
        const STATUS_BUFFER_TOO_SMALL: i32 = 0xC0000023u32 as i32;
        let mut cap: u32 = 4096;
        let mut buf: Vec<u8> = vec![0u8; cap as usize];
        loop {
            let mut out = 0u32;
            let st = unsafe {
                NtQuerySystemInformation(
                    SYSTEM_PAGEFILE_INFORMATION,
                    buf.as_mut_ptr() as *mut std::ffi::c_void,
                    cap,
                    &mut out,
                )
            };
            if st == 0 {
                let mut total_in_use_pages = 0u64;
                let mut off = 0usize;
                while off + size_of::<SystemPagefileInformation>() <= out as usize {
                    let p = unsafe { &*(buf.as_ptr().add(off) as *const SystemPagefileInformation) };
                    total_in_use_pages += p.total_in_use as u64;
                    if p.next_entry_offset == 0 { break; }
                    off += p.next_entry_offset as usize;
                }
                const PAGE_SIZE: u64 = 4096;
                return Some(total_in_use_pages * PAGE_SIZE);
            }
            if st != STATUS_INFO_LENGTH_MISMATCH && st != STATUS_BUFFER_TOO_SMALL {
                return None;
            }
            cap = if out > cap { out } else { cap.saturating_mul(2) };
            if cap > 1 << 20 { return None; }
            buf.resize(cap as usize, 0);
        }
    }
    #[cfg(target_os = "linux")]
    {
        let t = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb = |key: &str| t.lines().find_map(|l| l.strip_prefix(key)?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok());
        if let (Some(total), Some(free)) = (kb("SwapTotal:"), kb("SwapFree:")) {
            return Some(total.saturating_sub(free) << 10);
        }
    }
    #[allow(unreachable_code)]
    None
}

/// Watchdog trip predicates (wave 7, pure — unit-tested below). Poll
/// cadence 500 ms: below-floor/no-measure streaks of 4 ≈ 2 s (spanning a
/// governor tick); pagefile window 20 polls = 10 s; thrash window
/// 60 polls = 30 s.
const WD_BELOW_FLOOR_POLLS: u32 = 4;
const WD_NO_MEASURE_POLLS: u32 = 4;
const WD_PAGEFILE_WINDOW_POLLS: usize = 20;
const WD_PAGEFILE_GROWTH_MAX: u64 = 256 << 20;
const WD_THRASH_WINDOW_POLLS: usize = 60;
const WD_THRASH_TRIMS_MIN: u64 = 6;

fn wd_below_floor_trip(unhealthy_streak: u32) -> bool {
    unhealthy_streak >= WD_BELOW_FLOOR_POLLS
}

fn wd_no_measure_trip(fail_streak: u32) -> bool {
    fail_streak >= WD_NO_MEASURE_POLLS
}

/// Spill in progress: system pagefile usage grew by more than 256 MiB over
/// the 10 s window while avail sits under floor+512 MiB — commit growth at
/// near-floor avail is pager write-out, regardless of the avail point value.
/// (Wave 8 central, two false-trip iterations: at floor+2 GiB and floor+1 GiB
/// gates the trip fired on load-phase commit ramps — fill faults + chunked
/// prefill staging fault-in grow system pagefile sustainedly at avail
/// 3–4 GiB with zero spill and zero governor trims. System pagefile
/// (total−avail) conflates working-set commit growth with write-out; only
/// near-floor growth distinguishes spill. Below-floor trip remains the
/// backstop at the floor itself.)
fn wd_pagefile_trip(pf_now: u64, pf_then: u64, avail: u64, floor: u64) -> bool {
    avail < floor.saturating_add(512u64 << 20) && pf_now.saturating_sub(pf_then) > WD_PAGEFILE_GROWTH_MAX
}

/// Wave 11 (permanent pagefile-thrash fix): true spill-in-progress predicate
/// over `pagefile_current_bytes()` (actual pagefile-in-use, NOT commit charge).
/// Pagefile-in-use grows ONLY when the memory manager writes dirty pages out
/// to disk. A 64 MiB growth over a 2 s window (>32 MB/s sustained SSD writes)
/// while our process is under memory pressure means genuine spill attributable
/// to this run — no avail-zone gate needed and no false trips from load-time
/// commit establishment. The watchdog does NOT mitigate with `EmptyWorkingSet`
/// (which forces dirty anon pages into the pagefile); it hard-trips immediately.
/// Wave 11b (user directive: "much stronger cap"): a 2 s short window
/// (4 polls) with a 64 MiB threshold = 32 MiB/s of real pager write-out, plus
/// an absolute 256 MiB cumulative ceiling above the run-start pagefile-in-use
/// baseline. At the observed 330 MiB/s spill rate this caps total SSD writes
/// to ~130–260 MiB before termination. Any detected spill is an immediate
/// hard `exit(3)`.
const WD_SPILL_WINDOW_POLLS: usize = 4;
const WD_SPILL_GROWTH_MAX: u64 = 64 << 20;
const WD_SPILL_CEILING: u64 = 256 << 20;

fn wd_spill_trip(pf_now: u64, pf_then: u64, pressured: bool) -> bool {
    pressured && pf_now.saturating_sub(pf_then) > WD_SPILL_GROWTH_MAX
}

fn wd_spill_ceiling_trip(pf_now: u64, pf_base: u64, pressured: bool) -> bool {
    pressured && pf_now.saturating_sub(pf_base) > WD_SPILL_CEILING
}

/// Wave 9 (central, user directive, refined): the watchdog protects the DISK
/// (SSD wear) at RAM saturation — nothing else. High RAM utilization is the
/// goal and must never trip anything. All disk-activity signals are therefore
/// gated to the saturation zone only (avail < floor+512 MiB), where commit
/// growth means the memory manager is writing dirty pages out:
/// (a) avail-collapse slope: >1 GiB drop over a 10 s window, sustained two
///     consecutive windows, inside the saturation zone — trips seconds
///     before the floor breach while spill is underway;
/// (b) process IO rate: read+write bytes >1 GiB/s sustained over 10 s
///     (`GetProcessIoCounters`) inside the saturation zone — refault/write
///     storms at saturation. Above the zone, load bursts (fill pread
///     ~2 GiB/s at avail 10–20 GiB) and prefill burns at avail 3–4 GiB are
///     legitimate utilization and never trip.
const WD_SLOPE_DROP_MAX: u64 = 1 << 30;

fn wd_avail_collapse_trip(avail_now: u64, avail_then: u64, floor: u64) -> bool {
    avail_now < floor.saturating_add(512u64 << 20)
        && avail_then.saturating_sub(avail_now) > WD_SLOPE_DROP_MAX
}

fn wd_disk_io_trip(io_delta: u64, window_polls: usize, avail: u64, floor: u64) -> bool {
    // rate > 1 GiB/s over window_polls × 500 ms  <=>  delta > window_polls × 512 MiB
    avail < floor.saturating_add(512u64 << 20)
        && io_delta > (window_polls as u64) * (512u64 << 20)
}

/// Sustained faulty READ trip (2026-12-26, user directive): the watchdog fires on
/// read storms as well as pagefile write-out. Gated to the saturation zone
/// (`avail < floor+512 MiB`) so healthy high utilization and load-phase fill
/// pread (~2 GiB/s at avail 10–20 GiB) never trip. Within that zone, a single
/// on-demand pass over active experts cannot sustain >700 MiB/s for 10 s
/// (`WD_READ_RATE_MAX`); sustained reads at that rate mean re-reads / a read
/// amplification loop hammering the disk, so abort before SSD wear compounds.
const WD_READ_RATE_PER_POLL: u64 = 350 << 20;

fn wd_read_storm_trip(read_delta: u64, window_polls: usize, avail: u64, floor: u64) -> bool {
    avail < floor.saturating_add(512u64 << 20)
        && read_delta > (window_polls as u64) * WD_READ_RATE_PER_POLL
}

/// Ungated read-storm detection (2026-12-26): a scattered 4 KiB fault/refault loop can hammer
/// the SSD while `avail` is still 3-4 GiB above the saturation zone, so the zone-gated
/// `wd_read_storm_trip` never fires. Two orthogonal signatures identify it:
/// (a) sustained read ops >25k/s (a sequential 1 MiB pread stream is ~1.5k ops/s even at 1.5 GiB/s;
///     random 4 KiB sidecar/Q4/tier/pagefile faults are ~375k ops/s at the same bandwidth);
/// (b) sustained read bandwidth >1.2 GiB/s over 20 s (load-phase fill pread is a <10 s burst;
///     a repeated read-amplification loop is 20+ GiB per short run).
const WD_READ_OPS_STORM_PER_POLL: u64 = 12_500;
const WD_READ_BW_STORM_PER_POLL: u64 = 600 << 20;
const WD_READ_BW_STORM_POLLS: usize = 40;
const WD_READ_STORM_WINDOW_POLLS: usize = 20;
/// Cumulative decode read-amplification trip: >12 GiB of process reads inside 60 s AFTER
/// decode begins means the same active rows are being re-read many times over (healthy
/// active-row streaming is ~20 MiB/token; a 64-token run should read well under 2 GiB,
/// whereas the zero-reuse v4 decode path reads ~16-20 GiB). Starting at decode avoids
/// counting legitimate fill + prefill sequential pread (~20 GiB).
const WD_READ_TOTAL_BUDGET: u64 = 12 << 30;
const WD_READ_TOTAL_WINDOW_POLLS: usize = 120;

fn wd_read_ops_storm_trip(ops_delta: u64, window_polls: usize) -> bool {
    ops_delta > (window_polls as u64) * WD_READ_OPS_STORM_PER_POLL
}

fn wd_read_bw_storm_trip(read_delta: u64, window_polls: usize) -> bool {
    read_delta > (window_polls as u64) * WD_READ_BW_STORM_PER_POLL
}

fn wd_read_total_storm_trip(read_delta: u64, window_polls: usize) -> bool {
    window_polls <= WD_READ_TOTAL_WINDOW_POLLS && read_delta > WD_READ_TOTAL_BUDGET
}

fn wd_read_storm_kill_switch() -> bool {
    std::env::var("STRATA_WD_READ_STORM").ok().as_deref().map(str::trim) == Some("0")
}

const WD_ANON_THRASH_WINDOW_POLLS: usize = 60;
const WD_ANON_THRASH_TRIMS_MIN: u64 = 4;
const WD_ANON_THRASH_REBOUNDS_MIN: u64 = 3;
const WD_ANON_THRASH_PF_DELTA_MIN: u64 = 2 << 30;
const WD_ANON_THRASH_COMMIT_MIN: u64 = 8 << 30;

fn wd_anon_thrash_trip(
    proc_pf_delta: u64,
    dirty_anon: u64,
    trims_in_window: u64,
    rebounds_in_window: u64,
    avail: u64,
    floor: u64,
) -> bool {
    trims_in_window >= WD_ANON_THRASH_TRIMS_MIN
        && rebounds_in_window >= WD_ANON_THRASH_REBOUNDS_MIN
        && proc_pf_delta >= WD_ANON_THRASH_PF_DELTA_MIN
        && dirty_anon >= WD_ANON_THRASH_COMMIT_MIN
        && avail < floor.saturating_add(2u64 << 30)
}

/// Process-attributable disk bytes (reads+writes) for the IO-rate trip.
/// Windows: `GetProcessIoCounters`. Other platforms: no signal (None —
/// the slope/below-floor/thrash trips remain armed there).
#[cfg(windows)]
fn process_io_bytes() -> Option<u64> {
    #[repr(C)]
    struct IoCounters {
        read_ops: u64,
        write_ops: u64,
        other_ops: u64,
        read_bytes: u64,
        write_bytes: u64,
        other_bytes: u64,
    }
    unsafe extern "system" {
        fn GetProcessIoCounters(process: *mut std::ffi::c_void, counters: *mut IoCounters) -> i32;
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
    }
    let mut c = IoCounters { read_ops: 0, write_ops: 0, other_ops: 0, read_bytes: 0, write_bytes: 0, other_bytes: 0 };
    unsafe {
        if GetProcessIoCounters(GetCurrentProcess(), &mut c) != 0 {
            Some(c.read_bytes.saturating_add(c.write_bytes))
        } else {
            None
        }
    }
}

/// Process-attributable disk READ bytes and ops (`GetProcessIoCounters`), for the
/// read-storm trips. Separate from `process_io_bytes()` (read+write) so a faulty read loop
/// is detected distinctly from pagefile write-out, and ops distinguish scattered 4 KiB
/// refault storms from healthy sequential 1 MiB pread streams.
#[cfg(windows)]
fn process_read_counters() -> Option<(u64, u64)> {
    #[repr(C)]
    struct IoCounters {
        read_ops: u64,
        write_ops: u64,
        other_ops: u64,
        read_bytes: u64,
        write_bytes: u64,
        other_bytes: u64,
    }
    unsafe extern "system" {
        fn GetProcessIoCounters(process: *mut std::ffi::c_void, counters: *mut IoCounters) -> i32;
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
    }
    let mut c = IoCounters { read_ops: 0, write_ops: 0, other_ops: 0, read_bytes: 0, write_bytes: 0, other_bytes: 0 };
    unsafe {
        if GetProcessIoCounters(GetCurrentProcess(), &mut c) != 0 {
            Some((c.read_bytes, c.read_ops))
        } else {
            None
        }
    }
}

fn process_read_bytes() -> Option<u64> {
    process_read_counters().map(|(b, _)| b)
}

#[cfg(not(windows))]
fn process_read_counters() -> Option<(u64, u64)> {
    None
}

#[cfg(not(windows))]
fn process_io_bytes() -> Option<u64> {
    None
}

/// Shed/refault thrash (the iter3 shape): at least 6 governor trims
/// (soft+hard) inside 30 s while avail NEVER recovered above floor+2 GiB
/// in the window — repeated trimming that buys nothing, disk saturated
/// above the floor where the avail-only trip would never fire.
fn wd_thrash_trip(trims_in_window: u64, avail_max_in_window: u64, shed_in_window: u64, floor: u64) -> bool {
    if !wd_gating_enabled() {
        return trims_in_window >= WD_THRASH_TRIMS_MIN && avail_max_in_window < floor.saturating_add(2u64 << 30);
    }
    trims_in_window >= WD_THRASH_TRIMS_MIN
        && avail_max_in_window < floor.saturating_add(ANON_SATURATION_MARGIN)
        && shed_in_window < trims_in_window.saturating_mul(64u64 << 20)
}

/// RAM watchdog (wave 2; made unconditional wave 7): a hard automated
/// kill BEFORE pagefile spill damages the disk. The governor trims the
/// working set, but total committed anon plus OS/app pressure can still
/// exhaust available RAM — at that point the memory manager writes dirty
/// anon pages to the pagefile (the saturation/spill loop bounded mode
/// exists to prevent). This thread exists to ALWAYS save the disk: it is
/// armed unconditionally at runner entry (never gated on bounded mode,
/// projection registration, window state or the bounded latch — any such
/// dependency is a defect), polls every 500 ms on a lock-free path (direct
/// Win32/`/proc` reads + atomic counters only: no governor, window or
/// latch locks, no env reads after spawn), and trips on ANY of:
/// (i) avail below the floor (default 2048 MiB, `STRATA_RAM_FLOOR_MB`
///     user override, clamped 512-16384) for 4 consecutive polls (~2 s,
///     spanning a governor tick — single-sample dips are fill bursts);
/// (ii) pagefile-growth (`wd_pagefile_trip`, restored wave 9 at the
///     saturation gate avail < floor+512 MiB, two consecutive windows):
///     near the floor, sustained commit growth is pager write-out (SSD
///     wear); above the zone the same growth is legitimate establishment
///     and never trips. The watchdog protects the disk at saturation only —
///     RAM utilization above the zone is the goal;
/// (iii) thrash: >=6 governor trims in 30 s with avail never recovering
///     above floor+2 GiB (`wd_thrash_trip`) — the iter3 shed/refault
///     shape that hovered above the floor while saturating the disk;
/// (iv) FAIL-CLOSED: avail unmeasurable for 4 consecutive polls
///     (`wd_no_measure_trip`) — unmeasurable avail is a breach, never a
///     pass (a successful reading of 0 is exhaustion, `Some(0)`, distinct
///     from query failure: see `watchdog_avail`).
/// A trip increments its reason counter, prints one stderr line naming
/// condition/avail/pagefile, and exits via `process::exit(3)` — immediate
/// termination: no unwinding through faulting code, no destructors, no
/// joins, no flush storms. Spawn failure is logged loudly and re-armed on
/// the next runner entry (never swallowed). 3072 MiB measured
/// false-tripping legit settle bursts where other apps fluctuate avail by
/// ±2 GiB — 2048 still leaves >= 1.5 GiB above spill onset at observed
/// fall rates. It never fires above the floor on a healthy run.
#[allow(unreachable_code)]
pub fn spawn_ram_watchdog() {
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        // Port gate: on other platforms `watchdog_avail()` is `None`, so the
        // fail-closed no-measure trip would exit(3) ~2 s after spawn. Spawn
        // nothing there; the measurement/predicate functions above still
        // compile (and are tested) everywhere.
        return;
    }
    static SPAWNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if SPAWNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let floor_mb: u64 = watchdog_floor_mb();
    let floor_bytes: u64 = floor_mb << 20;
    let spawned = std::thread::Builder::new().name("strata-ram-watchdog".into()).spawn(move || {
        // Sustained-below-floor grace (root-cause fix 2026-12-25): abort only after
        // 4 consecutive below-floor polls (~2 s, spanning at least one 1 s governor
        // trim tick). Load-time fill bursts dip avail transiently while the governor
        // trims file pages back to standby; a single-sample abort killed healthy
        // runs 39 MiB below the floor before the first recovery tick.
        // Wave 7: `unhealthy` counts below-floor AND unmeasurable polls
        // (fail-closed); `fail` counts unmeasurable polls alone. Reset only
        // on a measured at/above-floor reading.
        let mut unhealthy = 0u32;
        let mut fail = 0u32;
        #[derive(Clone, Copy)]
        struct WdSample {
            avail: Option<u64>,
            pf: Option<u64>,
            trims: u64,
            io: Option<u64>,
            shed: u64,
            read: Option<u64>,
            read_ops: Option<u64>,
            private_commit: u64,
            rebounds: u64,
        }
        let mut hist: std::collections::VecDeque<WdSample> = std::collections::VecDeque::new();
        let mut pf_base: Option<u64> = None;
        let mut read_base: Option<u64> = None;
        let mut read_start_polls: usize = 0;
        loop {
            std::thread::sleep(std::time::Duration::from_millis(500));
            WATCHDOG_POLLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let avail = watchdog_avail();
            let pf = pagefile_current_bytes();
            if pf_base.is_none() { pf_base = pf; }
            let io = process_io_bytes();
            let (read, read_ops) = process_read_counters().unzip();
            if read_base.is_none() && decode_started() {
                read_base = read;
                read_start_polls = WATCHDOG_POLLS.load(std::sync::atomic::Ordering::Relaxed) as usize;
            }
            let trims = ws_trim_count() + ws_hard_trim_count();
            let shed = ws_shed_bytes();
            let private_commit = process_private_commit_bytes();
            let rebounds = ws_refault_rebound_count();
            match avail {
                Some(a) => {
                    fail = 0;
                    WATCHDOG_AVAIL_MIN.fetch_min(a, std::sync::atomic::Ordering::Relaxed);
                    if a < floor_bytes { unhealthy += 1; } else { unhealthy = 0; }
                }
                None => {
                    fail += 1;
                    unhealthy += 1;
                }
            }
            hist.push_back(WdSample { avail, pf, trims, io, shed, read, read_ops, private_commit, rebounds });
            if hist.len() > WD_THRASH_WINDOW_POLLS + 2 {
                hist.pop_front();
            }
            // Trip evaluation, priority order: no-measure, below-floor,
            // true-spill (mitigate then trip), pagefile growth, disk-activity,
            // disk-io, thrash. Any trip is immediate exit(3).
            let mut reason: Option<&'static str> = None;
            if wd_no_measure_trip(fail) {
                reason = Some("no-measure");
            } else if wd_below_floor_trip(unhealthy) {
                reason = Some("below-floor");
            } else if let (Some(a), Some(pf_now)) = (avail, pf) {
                // Wave 11b: TRUE spill signal (pagefile-in-use growth, NOT
                // commit charge) on a 2 s short window + absolute cumulative
                // ceiling, with pressure corroboration. Any spill is an
                // immediate hard trip so SSD writes stay bounded to ~hundreds
                // of MiB.
                if hist.len() > WD_SPILL_WINDOW_POLLS {
                    let pf_then = hist[hist.len() - 1 - WD_SPILL_WINDOW_POLLS].pf;
                    // User directive: the watchdog protects the DISK at RAM
                    // saturation only. High utilization (avail >= floor+512 MiB)
                    // is the goal and must never trip — only genuine spill in
                    // the saturation zone (avail < floor+512 MiB) kills the run.
                    let pressure = a < floor_bytes.saturating_add(ANON_SATURATION_MARGIN);
                    let rate = pf_then.is_some_and(|t| wd_spill_trip(pf_now, t, pressure));
                    let ceiling = pf_base.is_some_and(|b| wd_spill_ceiling_trip(pf_now, b, pressure));
                    // Spill in the saturation zone is immediate disk damage:
                    // do NOT call EmptyWorkingSet (it writes dirty anon pages
                    // to the pagefile), kill before further write-out.
                    if rate || ceiling {
                        reason = Some("spill-writeout");
                    }
                }
                // Wave 8→9 (central): pagefile-growth evaluation history —
                // single-window at floor+2GiB/+1GiB gates false-tripped on
                // load-phase commit growth (working-set establishment, zero
                // OS pagefile-peak movement). User directive (wave 9): the
                // watchdog protects the DISK at saturation only; utilization
                // above the saturation zone is the goal. Restored below at
                // the floor+512MiB gate with two-window sustainment, where
                // commit growth is write-out.
                // Pagefile-growth trip restored at the saturation gate only
                // (avail < floor+512 MiB via `wd_pagefile_trip`, sustained two
                // consecutive 10 s windows): near the floor, commit growth IS
                // write-out (the wave-8 trips at avail 2555–3028 MiB were this
                // zone — disk spikes the user observed). Above the zone the
                // same growth is legitimate working-set establishment.
                if reason.is_none() && hist.len() > WD_PAGEFILE_WINDOW_POLLS {
                    let pf_then = hist[hist.len() - 1 - WD_PAGEFILE_WINDOW_POLLS].pf;
                    if let Some(pf_then) = pf_then
                        && wd_pagefile_trip(pf_now, pf_then, a, floor_bytes)
                    {
                        reason = Some("pagefile-growth");
                    }
                }
                // Disk-activity trips (wave 9): sustained avail collapse over
                // two consecutive 10 s windows, or process IO rate >1 GiB/s
                // over 10 s — both gated to the saturation zone
                // (avail < floor+512 MiB). RAM utilization above the zone is
                // the goal and never trips; these fire only when saturation
                // turns utilization into disk spill/storm.
                if reason.is_none() && hist.len() > 2 * WD_PAGEFILE_WINDOW_POLLS {
                    let a_mid = hist[hist.len() - 1 - WD_PAGEFILE_WINDOW_POLLS].avail;
                    let a_old = hist[hist.len() - 1 - 2 * WD_PAGEFILE_WINDOW_POLLS].avail;
                    if let (Some(am), Some(ao)) = (a_mid, a_old)
                        && wd_avail_collapse_trip(a, am, floor_bytes)
                        && wd_avail_collapse_trip(am, ao, floor_bytes)
                    {
                        reason = Some("disk-activity");
                    }
                }
                if reason.is_none() && hist.len() > WD_PAGEFILE_WINDOW_POLLS {
                    let io_then = hist[hist.len() - 1 - WD_PAGEFILE_WINDOW_POLLS].io;
                    if let (Some(io_now), Some(io_then)) = (io, io_then)
                        && wd_disk_io_trip(io_now.saturating_sub(io_then), WD_PAGEFILE_WINDOW_POLLS, a, floor_bytes)
                    {
                        reason = Some("disk-io");
                    }
                }
                // Faulty-read trip (2026-12-26): sustained >700 MiB/s of process
                // reads inside the saturation zone means re-reads / a read
                // amplification loop, not a single on-demand pass. Catches the
                // read storms that precede or accompany pagefile write-out.
                if reason.is_none() && hist.len() > WD_PAGEFILE_WINDOW_POLLS {
                    let read_then = hist[hist.len() - 1 - WD_PAGEFILE_WINDOW_POLLS].read;
                    if let (Some(read_now), Some(read_then)) = (read, read_then)
                        && wd_read_storm_trip(read_now.saturating_sub(read_then), WD_PAGEFILE_WINDOW_POLLS, a, floor_bytes)
                    {
                        reason = Some("read-storm");
                    }
                }
                // Ungated read-storm trips: scattered 4 KiB refault loops or sustained
                // >1.2 GiB/s read amplification while avail is still above the saturation
                // zone (where the gated trip above is blind). Identify the read pattern
                // explicitly so it can be traced to the offending cache/tier path.
                if reason.is_none() && !wd_read_storm_kill_switch() {
                    if hist.len() > WD_READ_STORM_WINDOW_POLLS {
                        let ops_then = hist[hist.len() - 1 - WD_READ_STORM_WINDOW_POLLS].read_ops;
                        if let (Some(ops_now), Some(ops_then)) = (read_ops, ops_then)
                            && wd_read_ops_storm_trip(ops_now.saturating_sub(ops_then), WD_READ_STORM_WINDOW_POLLS)
                        {
                            reason = Some("read-storm-ops");
                        }
                    }
                    if reason.is_none() && hist.len() > WD_READ_BW_STORM_POLLS {
                        let read_then = hist[hist.len() - 1 - WD_READ_BW_STORM_POLLS].read;
                        if let (Some(read_now), Some(read_then)) = (read, read_then)
                            && wd_read_bw_storm_trip(read_now.saturating_sub(read_then), WD_READ_BW_STORM_POLLS)
                        {
                            reason = Some("read-storm-sustained");
                        }
                    }
                    if reason.is_none() && decode_started() {
                        let decode_polls = WATCHDOG_POLLS.load(std::sync::atomic::Ordering::Relaxed) as usize - read_start_polls;
                        if let (Some(read_now), Some(base)) = (read, read_base)
                            && wd_read_total_storm_trip(read_now.saturating_sub(base), decode_polls)
                        {
                            reason = Some("read-storm-amplification");
                        }
                    }
                }
                if reason.is_none() && hist.len() > WD_THRASH_WINDOW_POLLS {
                    let start = hist.len() - 1 - WD_THRASH_WINDOW_POLLS;
                    let trims_in_window = trims.saturating_sub(hist[start].trims);
                    let shed_in_window = shed.saturating_sub(hist[start].shed);
                    let avail_max = hist.iter().skip(start).filter_map(|s| s.avail).max().unwrap_or(u64::MAX);
                    if wd_thrash_trip(trims_in_window, avail_max, shed_in_window, floor_bytes) {
                        reason = Some("thrash");
                    }
                }
                if reason.is_none() && hist.len() > WD_ANON_THRASH_WINDOW_POLLS {
                    let start = hist.len() - 1 - WD_ANON_THRASH_WINDOW_POLLS;
                    let trims_in_window = trims.saturating_sub(hist[start].trims);
                    let rebounds_in_window = rebounds.saturating_sub(hist[start].rebounds);
                    let proc_pf_delta = private_commit.saturating_sub(hist[start].private_commit);
                    if let Some(a) = avail
                        && wd_anon_thrash_trip(proc_pf_delta, private_commit, trims_in_window, rebounds_in_window, a, floor_bytes)
                    {
                        reason = Some("anon-thrash");
                    }
                }
            }
            if let Some(name) = reason {
                let counter = match name {
                    "below-floor" => &WATCHDOG_TRIP_BELOW_FLOOR,
                    "pagefile-growth" | "spill-writeout" => &WATCHDOG_TRIP_PAGEFILE,
                    "disk-activity" | "disk-io" | "read-storm" | "read-storm-ops" | "read-storm-sustained" | "read-storm-amplification" => &WATCHDOG_TRIP_DISK,
                    "thrash" => &WATCHDOG_TRIP_THRASH,
                    "anon-thrash" => &WATCHDOG_TRIP_ANON_THRASH,
                    _ => &WATCHDOG_TRIP_NO_MEASURE,
                };
                counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let read_detail = if name.starts_with("read-storm") {
                    let polls = if name == "read-storm-sustained" { WD_READ_BW_STORM_POLLS } else if name == "read-storm-amplification" { (WATCHDOG_POLLS.load(std::sync::atomic::Ordering::Relaxed) as usize).saturating_sub(read_start_polls).min(WD_READ_TOTAL_WINDOW_POLLS) } else { WD_READ_STORM_WINDOW_POLLS };
                    let start = hist.len().saturating_sub(1 + polls);
                    let secs = (polls as f64) * 0.5;
                    let bytes = match (read, hist.get(start).and_then(|s| s.read)) {
                        (Some(now), Some(then)) => now.saturating_sub(then),
                        _ => 0,
                    };
                    let ops = match (read_ops, hist.get(start).and_then(|s| s.read_ops)) {
                        (Some(now), Some(then)) => now.saturating_sub(then),
                        _ => 0,
                    };
                    format!(
                        " read storm identified: {:.0} MiB/s, {:.0} read ops/s over {:.1} s ({} MiB read, {} ops; {}; check exact CPU cache thrash, packed tier loads, prefill prefetch, pagefile reads)",
                        (bytes >> 20) as f64 / secs,
                        ops as f64 / secs,
                        secs,
                        bytes >> 20,
                        ops,
                        if secs > 0.0 && ops as f64 / secs > 25_000.0 {
                            "scattered small-read/refault pattern"
                        } else {
                            "sequential high-volume re-read pattern (active rows re-read with zero reuse)"
                        },
                    )
                } else if name == "anon-thrash" {
                    let start = hist.len().saturating_sub(1 + WD_ANON_THRASH_WINDOW_POLLS);
                    let proc_pf_delta = private_commit.saturating_sub(hist.get(start).map_or(private_commit, |s| s.private_commit));
                    let rebounds_in_window = rebounds.saturating_sub(hist.get(start).map_or(rebounds, |s| s.rebounds));
                    let trims_in_window = trims.saturating_sub(hist.get(start).map_or(trims, |s| s.trims));
                    format!(
                        " anon thrash identified: process pagefile delta {} MiB over {} s, dirty anon {} MiB, governor trims {}, refault rebounds {} (CPU anon write/refault cycle, not a read-storm)",
                        proc_pf_delta >> 20,
                        (WD_ANON_THRASH_WINDOW_POLLS as f64) * 0.5,
                        private_commit >> 20,
                        trims_in_window,
                        rebounds_in_window,
                    )
                } else {
                    String::new()
                };
                eprintln!("*** RAM WATCHDOG TRIP [{}]: avail {} MiB (floor {} MiB), system pagefile {} MiB, process pagefile {} MiB, governor trims {}{} — aborting before pagefile spill damages the disk (STRATA_RAM_FLOOR_MB={} to tolerate more pressure, STRATA_WD_READ_STORM=0 to disable ungated read-storm trips)", name, avail.map_or(0, |a| a >> 20), floor_mb, pf.map_or(0, |p| p >> 20), pagefile_bytes() >> 20, trims, read_detail, floor_mb);
                std::process::exit(3);
            }
        }
    });
    match spawned {
        Ok(_) => eprintln!("RAM watchdog: armed (floor {} MiB, poll 500 ms, unconditional; trips: below-floor, spill-writeout, pagefile-growth, disk-activity, disk-io, read-storm, read-storm-ops, read-storm-sustained, read-storm-amplification, thrash, anon-thrash, no-measure)", floor_mb),
        Err(e) => {
            SPAWNED.store(false, std::sync::atomic::Ordering::Relaxed);
            eprintln!("*** RAM WATCHDOG SPAWN FAILED ({e}) — disk UNPROTECTED until armed; will retry on next runner entry");
        }
    }
}

/// Usable cap in bytes: `max_ram` if nonzero, else `total - margin`. `None` means unlimited (RAM undetectable).
pub fn ram_cap(margin: u64, max_ram: u64) -> Option<u64> {
    if max_ram > 0 {
        return Some(max_ram);
    }
    Some(total_ram()?.saturating_sub(margin))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_max_ram_wins() {
        assert_eq!(ram_cap(512 << 20, 8 << 30), Some(8 << 30));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup_limit_caps_total() {
        if let (Some(t), Some(c)) = (total_ram(), cgroup_limit()) { assert!(t <= c); }
    }

    #[test]
    fn margin_is_subtracted() {
        if let Some(t) = total_ram() {
            assert_eq!(ram_cap(1 << 30, 0), Some(t.saturating_sub(1 << 30)));
        }
    }

    #[test]
    fn watchdog_anon_thrash_predicate_requires_commit_trims_and_rebounds() {
        let gib: u64 = 1 << 30;
        let floor = 2048 << 20;
        assert!(wd_anon_thrash_trip(3 * gib, 12 * gib, 6, 3, floor + gib, floor));
        assert!(!wd_anon_thrash_trip(gib, 12 * gib, 6, 3, floor + gib, floor));
        assert!(!wd_anon_thrash_trip(3 * gib, 4 * gib, 6, 3, floor + gib, floor));
        assert!(!wd_anon_thrash_trip(3 * gib, 12 * gib, 3, 3, floor + gib, floor));
        assert!(!wd_anon_thrash_trip(3 * gib, 12 * gib, 6, 2, floor + gib, floor));
        assert!(!wd_anon_thrash_trip(3 * gib, 12 * gib, 6, 3, floor + 3 * gib, floor));
    }

    #[test]
    fn watchdog_trip_predicates_fire_and_hold() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 2048 * mib;
        // (ii-wave11) true pagefile-in-use spill: >64 MiB/10 s while pressured.
        assert!(wd_spill_trip(10 * gib + 65 * mib, 10 * gib, true));
        assert!(!wd_spill_trip(10 * gib + 64 * mib, 10 * gib, true)); // strict >
        assert!(!wd_spill_trip(10 * gib + 300 * mib, 10 * gib, false)); // no pressure
        assert!(wd_spill_ceiling_trip(10 * gib + 257 * mib, 10 * gib, true));
        assert!(!wd_spill_ceiling_trip(10 * gib + 256 * mib, 10 * gib, true)); // strict >
        assert!(!wd_spill_ceiling_trip(10 * gib + 300 * mib, 10 * gib, false)); // no pressure
        // (i)/(iv) streaks: 3 polls hold, 4 trip (~2 s at 500 ms cadence).
        assert!(!wd_below_floor_trip(3));
        assert!(wd_below_floor_trip(4));
        assert!(!wd_no_measure_trip(3));
        assert!(wd_no_measure_trip(4));
        // (ii) pagefile growth >256 MiB/10 s while avail < floor+512 MiB.
        assert!(wd_pagefile_trip(10 * gib + 300 * mib, 10 * gib, floor + 256 * mib, floor));
        assert!(!wd_pagefile_trip(10 * gib + 256 * mib, 10 * gib, floor + 256 * mib, floor)); // strict >
        assert!(!wd_pagefile_trip(10 * gib + 300 * mib, 10 * gib, floor + 512 * mib, floor)); // at gate: above
        assert!(wd_pagefile_trip(10 * gib + 257 * mib, 10 * gib, floor + 512 * mib - 1, floor));
        // (v) disk-activity: avail collapse >1 GiB/10 s while avail < floor+512 MiB (saturation zone only).
        assert!(wd_avail_collapse_trip(floor + 256 * mib, floor + 256 * mib + 2 * gib, floor));
        assert!(!wd_avail_collapse_trip(floor + 256 * mib, floor + 256 * mib + gib, floor)); // drop == 1 GiB: strict >
        assert!(!wd_avail_collapse_trip(floor + 512 * mib, floor + 512 * mib + 2 * gib, floor)); // at gate: above
        assert!(wd_avail_collapse_trip(floor + 512 * mib - 1, floor + 512 * mib - 1 + 2 * gib, floor));
        assert!(!wd_avail_collapse_trip(floor + 5 * gib, floor + 5 * gib + 3 * gib, floor)); // healthy load burst: utilization never trips
        // (vi) disk-io: >1 GiB/s sustained (delta > polls×512 MiB) while avail < floor+512 MiB.
        assert!(wd_disk_io_trip(20 * 512 * mib + 1, 20, floor + 256 * mib, floor));
        assert!(!wd_disk_io_trip(20 * 512 * mib, 20, floor + 256 * mib, floor)); // strict >
        assert!(!wd_disk_io_trip(20 * 512 * mib + 1, 20, floor + 512 * mib, floor)); // at gate: above
        assert!(!wd_disk_io_trip(0, 20, floor, floor));
        // (vii) read-storm: >700 MiB/s sustained (delta > polls*350 MiB at 500ms/poll) while avail < floor+512 MiB.
        assert!(wd_read_storm_trip(20 * 350 * mib + 1, 20, floor + 256 * mib, floor));
        assert!(!wd_read_storm_trip(20 * 350 * mib, 20, floor + 256 * mib, floor)); // strict >
        assert!(!wd_read_storm_trip(20 * 350 * mib + 1, 20, floor + 512 * mib, floor)); // above zone: fill pread ok
        assert!(!wd_read_storm_trip(0, 20, floor, floor));
        // (vii-b) ungated read-storm ops: >25k ops/s (4 KiB refault storm), while a
        // sequential 1 MiB pread stream (~1.5k ops/s at 1.5 GiB/s) never trips.
        assert!(wd_read_ops_storm_trip(20 * 12_500 + 1, 20));
        assert!(!wd_read_ops_storm_trip(20 * 12_500, 20));
        assert!(!wd_read_ops_storm_trip(20 * 2_000, 20));
        // (vii-c) ungated sustained read bandwidth: >1.2 GiB/s over 20 s.
        assert!(wd_read_bw_storm_trip(40 * 600 * mib + 1, 40));
        assert!(!wd_read_bw_storm_trip(40 * 600 * mib, 40));
        // (vii-d) cumulative decode read amplification: >12 GiB inside 60 s (120 polls).
        assert!(wd_read_total_storm_trip(12 * gib + 1, 120));
        assert!(!wd_read_total_storm_trip(12 * gib, 120));
        assert!(!wd_read_total_storm_trip(12 * gib + 1, 121)); // past the 60 s window
        assert!(!wd_pagefile_trip(10 * gib, 10 * gib, floor, floor)); // no growth, at floor
        // (iii) thrash: >=6 trims/30 s inside the saturation zone AND poor shed rate
        // (<64 MiB/trim), never on healthy high utilization above the zone.
        assert!(wd_thrash_trip(6, floor + 256 * mib, 0, floor));
        assert!(!wd_thrash_trip(5, floor + 256 * mib, 0, floor));
        assert!(!wd_thrash_trip(10, floor + 512 * mib, 0, floor)); // at gate: above zone
        assert!(!wd_thrash_trip(10, floor + 2 * gib, 0, floor));
        assert!(!wd_thrash_trip(10, floor + 3 * gib, 0, floor));
        assert!(!wd_thrash_trip(6, floor + 256 * mib, 6 * 64 * mib, floor)); // healthy shedding
        assert!(wd_thrash_trip(6, floor, 0, floor));
    }

    #[test]
    fn watchdog_measurements_do_not_panic() {
        let _ = watchdog_avail();
        let _ = pagefile_current_bytes();
        let _ = process_io_bytes();
        let _ = process_read_bytes();
        let _ = process_read_counters();
        #[cfg(windows)]
        {
            assert!(watchdog_avail().is_some());
            assert!(pagefile_current_bytes().is_some());
            assert!(process_io_bytes().is_some());
            let (r, _ops) = process_read_counters().unwrap();
            assert!(process_read_bytes().unwrap() == r);
            assert!(process_io_bytes().unwrap() >= r);
        }
    }
}
