//! Host RAM cap: `total physical RAM - margin`, or an explicit ceiling.
//!
//! The cap bounds memory the process owns outright (baked tensors, LoRA factors, parked conversation states). The
//! mmapped GGUF is page cache the OS can evict, so a model larger than RAM still loads and streams.
//!
//! This module also hosts the RAM/SSD watchdog (`spawn_ram_watchdog`): a background thread that hard-exits the
//! process (code 3) before available-RAM exhaustion spills dirty pages to the pagefile and wears the SSD. See
//! `spawn_ram_watchdog` below and the README's RAM watchdog section. The general working-set governor
//! (`spawn_ws_governor`, Windows) trims the process working set toward a measured-private-commit target so the
//! watchdog's floor is reached later — or never.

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
/// nothing may lower or override the floor the watchdog enforces. The guards
/// are opt-in (enabled via the `--watchdog` CLI flag or
/// [`enable_ram_guards`]); when enabled, arming itself is unconditional-once
/// with no kill-switch thereafter (only the ungated read-storm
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
/// Producer: `spawn_ws_governor`.
static WS_TRIMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The number of working-set trims applied so far.
pub fn ws_trim_count() -> u64 {
    WS_TRIMS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Emergency/escalation soft quota surges (read as `trims` with `WS_TRIMS` by
/// the watchdog's thrash trips). Producer: `spawn_ws_governor`.
static HARD_TRIMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The number of emergency/escalation soft surges escalated to so far.
pub fn ws_hard_trim_count() -> u64 {
    HARD_TRIMS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Working-set bytes trims have measurably shed (pre/post trim WS deltas),
/// read by the watchdog's thrash trip as the shed-rate signal: a near-zero
/// rate with many trims means fault-in is outrunning the quota step.
/// Producer: `spawn_ws_governor`.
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
/// counters, never locks). Producer for the trim/rebound counters:
/// `spawn_ws_governor`; the avail/pagefile/IO trips need no producer.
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
/// watchdog's anon-thrash trip reads. Producer: `spawn_ws_governor`.
static WS_REFUALT_REBOUNDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The last tick's working-set excess over target (`ws - target`, 0 when at/below): the trim-effectiveness signal
/// a persistently large value with many trims blames on an un-reclaimable WS (locked pages or a re-fault hot set),
/// not on the quota. Producer: `spawn_ws_governor`.
static WS_OVER_TARGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Governor ticks (1 s each) spent with the target clamped by
/// `sustainable_target_cap` (graceful-degradation time, in seconds).
/// Producer: `spawn_ws_governor`.
static WS_DEGRADED_SECS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The last governor tick's working-set excess over target (0 when at/below target).
pub fn ws_over_target() -> u64 {
    WS_OVER_TARGET.load(std::sync::atomic::Ordering::Relaxed)
}

/// Seconds the governor spent target-clamped by the sustainable cap.
pub fn governor_degraded_secs() -> u64 {
    WS_DEGRADED_SECS.load(std::sync::atomic::Ordering::Relaxed)
}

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

/// Minimum sheddable clean excess (WS minus measured private commit) for an
/// emergency/escalation soft quota surge to be worth its refault cost: below
/// this the WS is mostly un-trimmable anon pages and a surge only thrashes.
const HARD_CLEAN_EXCESS_MIN: usize = 512 << 20;

/// Governor quota step for one tick (wave 3): under avail pressure step by
/// `clamp(excess/2, 256 MiB, 1 GiB)` so the quota sheds at least half the
/// excess (capped) instead of a flat 256 MiB that fault-in (>=768 MiB/s)
/// outruns, forcing periodic full dumps. Without pressure keep the gentle
/// 256 MiB step.
fn quota_step(excess: usize, under_pressure: bool) -> usize {
    if !under_pressure { return 256 << 20; }
    (excess / 2).clamp(256 << 20, 1usize << 30)
}

/// Anti-thrash post-trim cool-down (wave 7, pure): after a quota/surge trim,
/// suppress further governor trims for 2 s base + 1 s per GiB shed in one
/// step + 2 s per consecutive ineffective trim (shed→refault rebound),
/// capped at 30 s. Suppression ESCALATES on ineffectiveness and never
/// increases the shed rate: the iter3 failure (quota shed, serves
/// immediately refault, disk thrash with avail hovering above the floor)
/// is broken by waiting, not by shedding harder. Released early only when
/// avail recovers above the engagement band (see the tick gate).
fn trim_cooldown(step_bytes: usize, ineffective_streak: u32) -> std::time::Duration {
    let base = 2u64;
    let secs = base + (step_bytes as u64 >> 30) + 2 * ineffective_streak as u64;
    std::time::Duration::from_secs(secs.min(30))
}

/// File-page room for the general governor target (pure, unit-tested):
/// legacy fixed 5 GiB, clamped to the current headroom above watchdog
/// floor + `ANON_SATURATION_MARGIN` and to at least a third of measured
/// avail (floored at 2 GiB). At/below floor+margin the room collapses to 0
/// (target = measured private commit): maximum shedding exactly when avail
/// approaches the saturation zone.
fn gov_file_room(avail: Option<u64>, floor_bytes: u64) -> u64 {
    const LEGACY_ROOM: u64 = 5 << 30;
    const MIN_ROOM: u64 = 2 << 30;
    let want = LEGACY_ROOM;
    match avail {
        Some(a) => want.min(a.saturating_sub(floor_bytes.saturating_add(ANON_SATURATION_MARGIN)))
            .min((a / 3).max(MIN_ROOM)),
        None => want,
    }
}

/// Sustainable governor target (wave 7, pure): while measured avail sits
/// below floor+4 GiB, the target may not bless growth beyond the CURRENT
/// working set plus measured headroom:
/// `target = min(target, ws_now + (avail − floor − 256 MiB))`, floored at
/// `untrimmable` (trimming measured private commit would spill it — worse
/// than the pressure it relieves). Inert at healthy avail (>= floor+4 GiB)
/// and when avail is unmeasurable.
fn sustainable_target_cap(target: u64, ws_now: u64, avail: Option<u64>, floor: u64, untrimmable: u64) -> u64 {
    let Some(a) = avail else { return target; };
    if a >= floor.saturating_add(4u64 << 30) { return target; }
    let margin = 256u64 << 20;
    let headroom = a.saturating_sub(floor).saturating_sub(margin);
    let cap = ws_now.saturating_add(headroom).max(untrimmable);
    target.min(cap)
}

const ANON_SAFE_CLEAN_ROOM: u64 = 512 << 20;
const ANON_THRASH_REBOUND_LIMIT: u64 = 4;

fn anon_safe_target(target: u64, private_commit: u64, clean_room: u64) -> u64 {
    target.max(private_commit.saturating_add(clean_room))
}

fn anon_safe_shed_ok(ws: u64, private_commit: u64, clean_room: u64, rebounds: u64) -> bool {
    rebounds < ANON_THRASH_REBOUND_LIMIT
        && ws > private_commit.saturating_add(clean_room).saturating_add(HARD_CLEAN_EXCESS_MIN as u64)
}

/// General governor target (pure, unit-tested): measured private commit is
/// the un-trimmable floor (an over-estimate of genuine anon, the safe
/// direction) plus `gov_file_room`. `STRATA_WS_CAP_MB` (`env_cap_mb`, 0 =
/// unset) tightens only, never below private + 2 GiB; avail below
/// floor+2 GiB tightens by the shortfall, floored at private + 2 GiB; the
/// sustainable cap then bounds growth into measured headroom (reported via
/// the `degraded` flag); finally the anon-safe floor holds the target at
/// private + 512 MiB. Returns `(target, degraded)` in bytes.
fn gov_target(ws: u64, private: u64, avail: Option<u64>, floor: u64, env_cap_mb: u64) -> (u64, bool) {
    let mut target = private.saturating_add(gov_file_room(avail, floor));
    if env_cap_mb > 0 {
        target = target.min((env_cap_mb << 20).max(private.saturating_add(2u64 << 30)));
    }
    if let Some(a) = avail {
        let want = floor.saturating_add(2u64 << 30);
        if a < want {
            let short = want - a;
            target = target.saturating_sub(short).max(private.saturating_add(2u64 << 30));
        }
    }
    let before = target;
    target = sustainable_target_cap(target, ws, avail, floor, private);
    let degraded = target < before;
    target = anon_safe_target(target, private, ANON_SAFE_CLEAN_ROOM);
    (target, degraded)
}

/// RAM watchdog (wave 2; made unconditional-once wave 7, opt-in since the
/// `--watchdog` gate): a hard automated
/// kill BEFORE pagefile spill damages the disk. The governor trims the
/// working set, but total committed anon plus OS/app pressure can still
/// exhaust available RAM — at that point the memory manager writes dirty
/// anon pages to the pagefile (the saturation/spill loop bounded mode
/// exists to prevent). This thread exists to ALWAYS save the disk when
/// enabled: it is enabled via the `--watchdog` CLI flag or
/// [`enable_ram_guards`], and when enabled arming itself is
/// unconditional-once at runner entry (never gated on bounded mode,
/// projection registration, window state or the bounded latch — any such
/// dependency is a defect; no kill-switch thereafter), polls every 500 ms
/// on a lock-free path (direct Win32/`/proc` reads + atomic counters only:
/// no governor, window or latch locks, no env reads after spawn), and trips on ANY of:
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
        Ok(_) => eprintln!("RAM watchdog: armed (floor {} MiB, poll 500 ms, opt-in; trips: below-floor, spill-writeout, pagefile-growth, disk-activity, disk-io, read-storm, read-storm-ops, read-storm-sustained, read-storm-amplification, thrash, anon-thrash, no-measure)", floor_mb),
        Err(e) => {
            SPAWNED.store(false, std::sync::atomic::Ordering::Relaxed);
            eprintln!("*** RAM WATCHDOG SPAWN FAILED ({e}) — disk UNPROTECTED until armed; will retry on next runner entry");
        }
    }
}

/// Spawn the general working-set governor (Windows; no-op elsewhere, returns false).
/// Spawned only via [`arm_ram_guards`] when the guards are enabled (opt-in via
/// the `--watchdog` CLI flag or [`enable_ram_guards`]; when enabled, spawn is
/// unconditional-once per process, no kill-switch thereafter).
/// The governor is the SINGLE owner of the WS quota: spawn is once-per-process, and the first tick runs
/// immediately (re-asserting after any load-time trim reset the quota). Every 1 s it measures the true
/// working set (`K32GetProcessMemoryInfo` — NOT `GetProcessWorkingSetSize`, which returns min/max
/// *quotas*) and, when WS exceeds the live target by 25% near the floor, sets the quota toward it.
/// Wave 2 fix for err 203 (ERROR_ENVVAR_NOT_FOUND) on quota raises: the governor first ENABLES
/// `SeIncreaseWorkingSetPrivilege`/`SeIncreaseQuotaPrivilege` in the process token (granted-but-disabled
/// by default; raising the max quota requires it), then tries trim variants in order —
/// `SetEx(qmin, target, 0)` (qmin floored at the 204800 default minimum; a literal 0 min is rejected
/// with err 87 where a quota floor exists), `SetEx(0, target, 0)`,
/// `SetProcessWorkingSetSize(qmin, target)` — remembers the first that works and logs it; total failure
/// is logged once (the RAM watchdog still bounds the run). Verified in-sandbox 2026-12-24: SetEx with
/// min=current quota minimum succeeds where min=0 fails.
/// Target = measured private commit (over-estimate of genuine un-trimmable anon — the safe direction:
/// the quota can never go below private + 512 MiB, so dirty anon can never be forced to spill) +
/// 5 GiB file-page room, headroom-clamped (`gov_target`/`gov_file_room`); `STRATA_WS_CAP_MB` folds into
/// its target as a tightening-only ceiling (floored at private + 2 GiB). Soft quota trim only:
/// `EmptyWorkingSet` dumps dirty anon pages into the pagefile (the SSD wear the watchdog exists to
/// prevent) and is never used here. Applied trims are counted and logged at most once a minute.
/// Thread lives until process exit.
pub fn spawn_ws_governor() -> bool {
    static SPAWNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if SPAWNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct CountersEx {
            cb: u32,
            page_fault_count: u32,
            peak_ws: usize,
            ws: usize,
            quota_peak_paged: usize,
            quota_paged: usize,
            quota_peak_nonpaged: usize,
            quota_nonpaged: usize,
            pagefile_usage: usize,
            peak_pagefile: usize,
            private_usage: usize,
        }
        let spawn = std::thread::Builder::new().name("strata-ws-governor".into()).spawn(move || {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn GetCurrentProcess() -> *mut core::ffi::c_void;
                fn GetProcessWorkingSetSize(proc: *mut core::ffi::c_void, min: *mut usize, max: *mut usize) -> i32;
                fn SetProcessWorkingSetSizeEx(proc: *mut core::ffi::c_void, min: usize, max: usize, flags: u32) -> i32;
                fn SetProcessWorkingSetSize(proc: *mut core::ffi::c_void, min: usize, max: usize) -> i32;
                fn K32GetProcessMemoryInfo(proc: *mut core::ffi::c_void, counters: *mut CountersEx, cb: u32) -> i32;
                fn GetLastError() -> u32;
            }
            #[link(name = "advapi32")]
            unsafe extern "system" {
                fn OpenProcessToken(proc: *mut core::ffi::c_void, access: u32, tok: *mut *mut core::ffi::c_void) -> i32;
                fn LookupPrivilegeValueW(system: *const u16, name: *const u16, luid: *mut (u32, i32)) -> i32;
                fn AdjustTokenPrivileges(tok: *mut core::ffi::c_void, disable_all: i32, new_state: *const u32, len: u32, prev: *mut core::ffi::c_void, ret_len: *mut u32) -> i32;
            }
            // Enable WS-quota privileges (wave 2, err-203 fix; see doc above).
            unsafe {
                #[repr(C)]
                struct TokenPrivs { count: u32, low: u32, high: i32, attr: u32 }
                let mut tok: *mut core::ffi::c_void = core::ptr::null_mut();
                if OpenProcessToken(GetCurrentProcess(), 0x28, &mut tok) != 0 {
                    for name in ["SeIncreaseWorkingSetPrivilege", "SeIncreaseQuotaPrivilege"] {
                        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
                        let mut luid = (0u32, 0i32);
                        if LookupPrivilegeValueW(core::ptr::null(), wide.as_ptr(), &mut luid) != 0 {
                            let mut tp = TokenPrivs { count: 1, low: luid.0, high: luid.1, attr: 2 };
                            let ok = AdjustTokenPrivileges(tok, 0, &mut tp as *mut TokenPrivs as *const u32, std::mem::size_of::<TokenPrivs>() as u32, core::ptr::null_mut(), core::ptr::null_mut());
                            let err = GetLastError();
                            if ok != 0 && err == 0 {
                                eprintln!("working-set governor: {name} enabled");
                            } else {
                                eprintln!("working-set governor: {name} not enabled (ok={ok} err={err}; 1300=not assigned in token)");
                            }
                        }
                    }
                }
            }
            // Soft quota trim (same primitive as the normal path): lower the
            // max WS quota to `quota`, preserving the current minimum (or
            // 204800 when absent/above quota). The OS sheds clean file-backed
            // pages preferentially — zero dirty-anon pagefile write-out.
            let soft_quota_trim = |proc: *mut core::ffi::c_void, quota: usize| -> bool {
                unsafe {
                    let (mut cur_min, mut _cur_max) = (0usize, 0usize);
                    if GetProcessWorkingSetSize(proc, &mut cur_min, &mut _cur_max) == 0 {
                        cur_min = 0;
                    }
                    let qmin = if cur_min == usize::MAX || cur_min == 0 || cur_min > quota {
                        204800usize.min(quota)
                    } else {
                        cur_min
                    };
                    SetProcessWorkingSetSizeEx(proc, qmin, quota, 0) != 0
                }
            };
            let mut logged_fail = false;
            let mut trims: u64 = 0;
            let mut variant: u8 = 0;
            let mut last_log: Option<std::time::Instant> = None;
            // Per-trim ws-delta + emergency/escalation surge state: `last_trim_ws`
            // is the WS measured at the last soft trim; `ineffective` counts
            // consecutive trims that failed to shrink it; after a sustained
            // storm, surge the soft quota down to `target` and measure whether
            // it reclaims anything.
            let mut last_trim_ws: usize = 0;
            let mut ineffective: u32 = 0;
            let mut hard_trims: u64 = 0;
            // Cooldown between emergency/escalation surges: firing repeatedly
            // would thrash the file-backed pages decode is actively reading
            // (evict -> re-fault -> more pressure). At most one surge per 30 s
            // on the escalation path, and only after a sustained storm
            // (5 ineffective soft trims).
            let mut last_hard: Option<std::time::Instant> = None;
            // Wave-7 anti-thrash cool-down (see `trim_cooldown`): after any
            // soft/surge trim, further quota trims are suppressed until this
            // instant (released early only if avail recovers above
            // floor+3 GiB — engagement + 1 GiB hysteresis). The
            // avail-emergency soft surge below is NOT suppressed: it is the
            // last-resort recovery inside the watchdog grace, not quota shed.
            let mut suppress_until: Option<std::time::Instant> = None;
            // Current applied WS quota (gradual lowering state): 0 = not yet
            // set by a trim. Reset on ANY surge: a quota carried across an
            // emergency re-measure is stale against the fresh WS and re-trims
            // from a fiction.
            let mut quota_cur: usize = 0;
            // Last tick-start WS measurement, for shed accounting (credited
            // once per tick here, plus immediately on a surge re-measure).
            let mut shed_baseline: usize = 0;
            loop {
                unsafe {
                    let proc = GetCurrentProcess();
                    let mut c = CountersEx {
                        cb: std::mem::size_of::<CountersEx>() as u32,
                        page_fault_count: 0, peak_ws: 0, ws: 0, quota_peak_paged: 0,
                        quota_paged: 0, quota_peak_nonpaged: 0, quota_nonpaged: 0,
                        pagefile_usage: 0, peak_pagefile: 0, private_usage: 0,
                    };
                    // Skip the tick on measurement failure: never trim on zeros.
                    if K32GetProcessMemoryInfo(proc, &mut c, c.cb) != 0 {
                        let floor_b: u64 = watchdog_floor_mb() << 20;
                        let mut avail_now = watchdog_avail();
                        let env_cap_mb: u64 = std::env::var("STRATA_WS_CAP_MB")
                            .ok()
                            .and_then(|v| v.trim().parse::<u64>().ok())
                            .unwrap_or(0);
                        let private_commit = c.private_usage as u64;
                        let (target_u64, degraded) = gov_target(c.ws as u64, private_commit, avail_now, floor_b, env_cap_mb);
                        if degraded {
                            WS_DEGRADED_SECS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        let target = target_u64 as usize;
                        let rebounds = ws_refault_rebound_count();
                        // Trim-effectiveness signal: the live working-set excess over target.
                        // Large + many trims == the trim cannot reclaim the WS (locked pages or
                        // a re-fault hot set), which is the trim-storm diagnosis, not a quota mistake.
                        WS_OVER_TARGET.store(c.ws.saturating_sub(target) as u64, std::sync::atomic::Ordering::Relaxed);
                        // Shed accounting: credit last tick's soft-trim drop once.
                        if shed_baseline > 0 && c.ws < shed_baseline {
                            WS_SHED_BYTES.fetch_add((shed_baseline - c.ws) as u64, std::sync::atomic::Ordering::Relaxed);
                        }
                        shed_baseline = c.ws;
                        // Sheddable clean excess: WS minus measured private commit (the
                        // genuine un-trimmable estimate for this general governor).
                        let mut clean_excess = c.ws.saturating_sub(private_commit as usize);
                        // Avail-emergency soft surge: inside the saturation zone
                        // (avail < floor + 512 MiB), lower the WS quota by half the
                        // clean excess (floored at `target`) so it steps rather than
                        // one-shot dumping. Soft quota trim lets the OS shed clean
                        // file-backed pages preferentially; `target` already reserves
                        // the private-commit floor, so dirty anon is NOT forced to the
                        // pagefile (the SSD wear the watchdog exists to prevent).
                        // Cooldown 2 s; never suppressed by trim_cooldown. The watchdog
                        // floor itself is never overridden — sustained exhaustion still aborts.
                        let emergency_gate = floor_b + ANON_SATURATION_MARGIN;
                        let emergency_quota = c.ws.saturating_sub(clean_excess / 2).max(target);
                        if let Some(av) = avail_now
                            && av < emergency_gate
                            && clean_excess >= HARD_CLEAN_EXCESS_MIN
                            && anon_safe_shed_ok(c.ws as u64, private_commit, ANON_SAFE_CLEAN_ROOM, rebounds)
                            && last_hard.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(2))
                            && soft_quota_trim(proc, emergency_quota)
                        {
                            hard_trims += 1;
                            last_hard = Some(std::time::Instant::now());
                            HARD_TRIMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            eprintln!("working-set governor: avail-emergency soft trim #{} (quota lowered to {} MiB); avail {} MiB, ws {} MiB, target {} MiB", hard_trims, emergency_quota >> 20, av >> 20, c.ws >> 20, target >> 20);
                            // Quota state is stale across a surge — re-measure NOW
                            // before any soft trim this tick (the soft gate below
                            // reads the fresh c.ws/avail). Carry `emergency_quota`
                            // forward so the normal step below can only lower the
                            // quota further, never raise it back above the surge.
                            quota_cur = emergency_quota;
                            last_trim_ws = 0;
                            ineffective = 0;
                            let pre_ws = c.ws;
                            let mut c2 = CountersEx {
                                cb: std::mem::size_of::<CountersEx>() as u32,
                                page_fault_count: 0, peak_ws: 0, ws: 0, quota_peak_paged: 0,
                                quota_paged: 0, quota_peak_nonpaged: 0, quota_nonpaged: 0,
                                pagefile_usage: 0, peak_pagefile: 0, private_usage: 0,
                            };
                            if K32GetProcessMemoryInfo(proc, &mut c2, c2.cb) != 0 {
                                WS_SHED_BYTES.fetch_add(pre_ws.saturating_sub(c2.ws) as u64, std::sync::atomic::Ordering::Relaxed);
                                c = c2;
                                shed_baseline = c.ws;
                                WS_OVER_TARGET.store(c.ws.saturating_sub(target) as u64, std::sync::atomic::Ordering::Relaxed);
                                avail_now = watchdog_avail();
                                clean_excess = c.ws.saturating_sub(c.private_usage);
                            }
                        }
                        // Soft-trim gate: only lower the quota when system avail is
                        // actually below floor+256 MiB. Trimming on WS excess alone
                        // (avail healthy) just writes dirty anon to the pagefile and
                        // evicts clean pages decode is about to refault — the
                        // intermittent spike-settle sawtooth seen in Task Manager.
                        // Bounded-mode avail legitimately hovers ~2.4 GiB in decode, so
                        // the gate must sit near the floor, not at floor+2 GiB.
                        // Wave-7 anti-thrash suppression: after a trim,
                        // shed→refault oscillation is broken by waiting
                        // (`trim_cooldown`, escalating on ineffective trims),
                        // released early only when avail recovers above
                        // floor+3 GiB (engagement + 1 GiB hysteresis: the
                        // post-window soft gate at floor+256 MiB).
                        let trim_suppressed = suppress_until.is_some_and(|t| std::time::Instant::now() < t)
                            && avail_now.is_some_and(|a| a < floor_b + (3u64 << 30));
                        if (c.ws > target + target / 4
                            && avail_now.is_some_and(|a| a < floor_b + (256u64 << 20)))
                            && !trim_suppressed
                            && anon_safe_shed_ok(c.ws as u64, private_commit, ANON_SAFE_CLEAN_ROOM, rebounds)
                        {
                            // Per-trim ws-delta + surge escalation. If the last soft trim did not
                            // shrink the WS (within 1/8 of target), count it ineffective; after a sustained storm
                            // (5 consecutive) AND a 30 s cooldown, lower the soft quota to `target`
                            // and measure whether it reclaims anything. A surge that still leaves the WS over target
                            // proves the excess is un-trimmable (locked pages or a re-fault hot set), not a quota mistake.
                            // The cooldown keeps surges from thrashing the file pages decode reads.
                            if last_trim_ws > 0 && c.ws + target / 8 >= last_trim_ws {
                                ineffective += 1;
                                // Shed→refault rebound — counted, and the cool-down below
                                // escalates on the streak (never a larger shed step).
                                WS_REFUALT_REBOUNDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            } else {
                                ineffective = 0;
                            }
                            let hard_due = last_hard.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(30));
                            // Escalate only on LARGE clean excess (WS minus measured
                            // private commit) — a surge cannot reclaim un-trimmable
                            // pages and only forces their refault.
                            if ineffective >= 5 && hard_due
                                && clean_excess >= HARD_CLEAN_EXCESS_MIN
                                && anon_safe_shed_ok(c.ws as u64, c.private_usage as u64, ANON_SAFE_CLEAN_ROOM, rebounds)
                                && avail_now.is_some_and(|a| a < floor_b + (1u64 << 30))
                            {
                                ineffective = 0;
                                if soft_quota_trim(proc, target) {
                                    hard_trims += 1;
                                    last_hard = Some(std::time::Instant::now());
                                    HARD_TRIMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    suppress_until = Some(std::time::Instant::now() + trim_cooldown(quota_step(c.ws.saturating_sub(target), true), ineffective));
                                    eprintln!("working-set governor: soft surge #{} (quota lowered to {} MiB) after ineffective soft trims; ws {} MiB, target {} MiB", hard_trims, target >> 20, c.ws >> 20, target >> 20);
                                    // Re-measure before the soft trim below, so it
                                    // steps from the fresh WS. Carry `target` forward
                                    // so the normal step cannot raise the quota back
                                    // above the surge.
                                    quota_cur = target;
                                    last_trim_ws = 0;
                                    let pre_ws = c.ws;
                                    let mut c2 = CountersEx {
                                        cb: std::mem::size_of::<CountersEx>() as u32,
                                        page_fault_count: 0, peak_ws: 0, ws: 0, quota_peak_paged: 0,
                                        quota_paged: 0, quota_peak_nonpaged: 0, quota_nonpaged: 0,
                                        pagefile_usage: 0, peak_pagefile: 0, private_usage: 0,
                                    };
                                    if K32GetProcessMemoryInfo(proc, &mut c2, c2.cb) != 0 {
                                        WS_SHED_BYTES.fetch_add(pre_ws.saturating_sub(c2.ws) as u64, std::sync::atomic::Ordering::Relaxed);
                                        c = c2;
                                        shed_baseline = c.ws;
                                        WS_OVER_TARGET.store(c.ws.saturating_sub(target) as u64, std::sync::atomic::Ordering::Relaxed);
                                        avail_now = watchdog_avail();
                                    }
                                }
                            }
                            last_trim_ws = c.ws;
                            let (mut cur_min, mut _cur_max) = (0usize, 0usize);
                            if GetProcessWorkingSetSize(proc, &mut cur_min, &mut _cur_max) == 0 {
                                cur_min = 0;
                            }
                            // A literal 0 minimum is rejected (err 87) where a
                            // quota floor exists; 204800 is the observed
                            // default minimum quota.
                            // Gradual quota lowering: step the quota down toward
                            // target by clamp(excess/2, 256 MiB, 1 GiB) under avail
                            // pressure instead of a flat 256 MiB — fault-in runs
                            // >=768 MiB/s, so a flat step can never catch up and
                            // periodically forces a full quota surge. Half-the-excess
                            // (capped at 1 GiB) sheds faster than faults arrive while
                            // still avoiding a one-shot cut's write/read spike pair.
                            // Raises apply immediately.
                            let step = quota_step(
                                c.ws.saturating_sub(target),
                                avail_now.is_some_and(|a| a < floor_b + (2u64 << 30)),
                            );
                            if quota_cur == 0 || quota_cur > target + step {
                                quota_cur = (if quota_cur == 0 { c.ws } else { quota_cur }).saturating_sub(step).max(target);
                            } else if quota_cur < target {
                                quota_cur = target;
                            }
                            let quota = quota_cur;
                            let qmin = if cur_min == usize::MAX || cur_min > quota || cur_min == 0 {
                                204800usize.min(quota)
                            } else {
                                cur_min
                            };
                            // Variant fallback: first success wins and is remembered;
                            // logged once per variant discovery.
                            let mut ok = false;
                            let mut used = variant;
                            if variant == 0 || variant == 1 {
                                if SetProcessWorkingSetSizeEx(proc, qmin, quota, 0) != 0 { ok = true; used = 1; }
                            }
                            if !ok && (variant == 0 || variant == 2) {
                                if SetProcessWorkingSetSizeEx(proc, 0, quota, 0) != 0 { ok = true; used = 2; }
                            }
                            if !ok && (variant == 0 || variant == 3) {
                                if SetProcessWorkingSetSize(proc, qmin, quota) != 0 { ok = true; used = 3; }
                            }
                            if ok {
                                if variant == 0 {
                                    variant = used;
                                    eprintln!("working-set governor: trim variant {variant} active (target {} MiB)", target >> 20);
                                }
                                trims += 1;
                                WS_TRIMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                suppress_until = Some(std::time::Instant::now() + trim_cooldown(step, ineffective));
                                if last_log.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(60)) {
                                    last_log = Some(std::time::Instant::now());
                                    eprintln!("working-set governor: trim #{trims}: ws {} MiB above target {} MiB (private {} MiB), quota lowered", c.ws >> 20, target >> 20, private_commit >> 20);
                                }
                            } else if !logged_fail {
                                logged_fail = true;
                                eprintln!("working-set governor: all trim variants refused (target {} MiB, err {})", target >> 20, GetLastError());
                            }
                        }
                    }
                }
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
        });
        match spawn {
            Ok(_) => {
                eprintln!("working-set governor: armed (1 s tick, soft quota trim only)");
                true
            }
            Err(e) => {
                SPAWNED.store(false, std::sync::atomic::Ordering::Relaxed);
                eprintln!("*** WORKING-SET GOVERNOR SPAWN FAILED ({e}) — governor INACTIVE until armed; will retry on next arm_ram_guards entry");
                false
            }
        }
    }
    #[cfg(not(windows))]
    false
}

/// Opt-in gate for the RAM guards (watchdog + working-set governor): default
/// off. `arm_ram_guards` is a no-op until enabled.
static RAM_GUARDS_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Enable the RAM guards (watchdog + working-set governor) for this process:
/// opt-in, callable by library embedders before running inference (the CLI
/// sets it from `--watchdog`). Once enabled it cannot be disabled —
/// process-lifetime.
pub fn enable_ram_guards() {
    RAM_GUARDS_ENABLED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the RAM guards (watchdog + working-set governor) are enabled.
pub fn ram_guards_enabled() -> bool {
    RAM_GUARDS_ENABLED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Arm both RAM guards (watchdog + working-set governor), once per process each
/// and only when enabled via [`enable_ram_guards`] (the CLI's `--watchdog`
/// flag): the watchdog hard-exits before pagefile spill wears the SSD, and the
/// governor (Windows) trims the working set toward its measured-private target
/// so the floor is reached later — or never. No-op when not enabled.
pub fn arm_ram_guards() {
    if !ram_guards_enabled() {
        return;
    }
    spawn_ram_watchdog();
    let _ = spawn_ws_governor();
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

    // Fork governor test -> general governor equivalent test mapping
    // (fork = Kaleidoscope quant RustingStrata/src/memory.rs tests):
    // - quota_step_scales_with_excess_under_pressure
    //   -> quota_step_scales_with_excess_under_pressure (present, verbatim)
    // - governor_accounting_counts_evict_once_and_locked_inside_file_room
    //   -> governor_accounting_equivalent_counts_private_once (equivalent;
    //      fork `governor_accounting` has no upstream counterpart)
    //      Literal targets: fork 9G->general 6G (case1), 8G->5G (case2),
    //      12G->9G (case5); case3 floors at private+512MiB (anon-safe), not
    //      exact untrimmable (see per-test). Tuple outputs private/untrimmable
    //      have no general return. Decode pin-remainder case F:2835-2837 NOT
    //      covered here; see decode_pin_remainder_charged_once_general.
    // - effective_file_room_projects_and_clamps_to_headroom
    //   -> gov_file_room_legacy_and_clamps (adapted; projected-clean cases
    //      dropped-with-reason: no fill projection upstream, `gov_file_room`
    //      takes no projection param; general legacy room is 5 GiB, not the
    //      fork's 8 GiB)
    //      E2 output (5G) coincides with legacy-5G assert — coincidence, not
    //      projection coverage. E3 (proj 100MiB->2G) diverges: general None
    //      room is 5G. Margin 512MiB unchanged (via ANON_SATURATION_MARGIN).
    // - anon_safe_governor_bounds_never_shed_dirty_anon
    //   -> anon_safe_governor_bounds_never_shed_dirty_anon (adapted;
    //      `discretionary_anon_budget` asserts dropped-with-reason: that
    //      fork admission-substrate fn does not exist upstream; every
    //      `anon_safe_target`/`anon_safe_shed_ok` assert is verbatim)
    //      Fork fn (headroom/12)*5 with u64::MAX unpublished sentinel; no
    //      discretionary scaling upstream; fixed 5GiB room is NOT a
    //      discretionary share (A1 5G coincidence flagged per-test).
    // - wd_thrash_gating_never_trips_healthy_high_utilization
    //   -> wd_thrash_gating_never_trips_healthy_high_utilization (present,
    //      verbatim; thrash asserts inside watchdog_trip_predicates_fire_and_hold
    //      also confirmed present)
    // - sustainable_cap_clamps_to_measured_headroom
    //   -> sustainable_cap_clamps_to_measured_headroom (adapted;
    //      `window_active=false` inert case dropped-with-reason: general
    //      `sustainable_target_cap` has no window param and always applies
    //      below floor+4 GiB; all other fork asserts verbatim)
    //      Margin fixed 256MiB = fork gov_recovery default branch; disabled
    //      1GiB branch dropped (fork S1=9G,S2=8G under it); fork doc 1GiB
    //      formula stale vs code/test. S5 inputs assert inverted (8.75G). In
    //      gov_target the cap floor arg is measured private, not fork
    //      private+locked_only.
    // - trim_cooldown_scales_and_caps
    //   -> trim_cooldown_scales_and_caps (present verbatim under fork default
    //      env only (fixed 2s base = gov_recovery branch; disabled 6s branch
    //      dropped; fork 6s doc stale vs code/test), plus exact-cap boundary
    //      cases)
    // - genuine_untrimmable_excludes_tl_arc_double_count
    //   -> genuine_untrimmable_equivalent_excludes_double_counted_terms
    //      (equivalent; fork `genuine_untrimmable` has no upstream counterpart,
    //      the general floor IS the measured private commit)
    //      U2 tl-inclusive 12GiB deliberately unreproduced (general floor at
    //      same measured pages is 10GiB; per-test).
    // - watchdog_trip_predicates_fire_and_hold / watchdog_anon_thrash_predicate_*
    //   -> same names (present, verbatim; confirmed)
    // Dropped-with-reason (fork admission substrate, helpers absent upstream):
    // pin_headroom_books_the_whole_remaining_projection,
    // decode_growth_books_pin_remainder_plus_exact_idle: governor part
    // partially covered — pin=3G adapted in governor_accounting_equivalent;
    // pin=3G+G/4 room=0 case (F:2835-2837) covered by
    // decode_pin_remainder_charged_once_general. decode_projected_growth
    // asserts (F:2827,2828,2830), admission asserts (F:2845,2846), all
    // pin_headroom_ok asserts (F:2788-2802) have NO general equivalent
    // (helpers absent); nearest expressible boundary is file-room margin
    // asserts in gov_file_room_legacy_and_clamps,
    // decode_horizon_is_smooth_without_cliff, reconcile_anon_budget_is_monotone,
    // bounded_cap_scales_with_footprint / bounded_mode_threshold /
    // ws_cap_unset_is_noop.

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
    fn wd_thrash_gating_never_trips_healthy_high_utilization() {
        // Fork: wd_thrash_gating_never_trips_healthy_high_utilization (verbatim;
        // target `wd_thrash_trip` keeps the fork gate semantics: gated path
        // requires avail_max < floor+512 MiB and shed < 64 MiB/trim).
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 2048 * mib;
        // Healthy high utilization: many trims, avail above saturation zone.
        assert!(!wd_thrash_trip(60, floor + 30 * gib, 0, floor));
    }

    #[test]
    fn quota_step_scales_with_excess_under_pressure() {
        let mib = 1usize << 20;
        assert_eq!(quota_step(100 * mib, true), 256 * mib);
        assert_eq!(quota_step(2 * 1024 * mib, true), 1024 * mib);
        assert_eq!(quota_step(8 * 1024 * mib, true), 1024 * mib);
        assert_eq!(quota_step(8 * 1024 * mib, false), 256 * mib);
    }

    #[test]
    fn trim_cooldown_scales_and_caps() {
        let mib = 1usize << 20;
        let gib = 1usize << 30;
        // Fork mapping: asserts verbatim under fork default env. Base fixed
        // 2s = fork `gov_recovery_enabled()` branch (F:1300); fork disabled
        // branch (6s base: (256MiB,0)=6s, (1G,0)=7s, (1G,3)=13s, cap case
        // unchanged 30s) dropped. Fork doc F:1287-1294 (6s rationale) is
        // stale vs fork code/test; port follows code/test.
        assert_eq!(trim_cooldown(256 * mib, 0), std::time::Duration::from_secs(2));
        assert_eq!(trim_cooldown(gib, 0), std::time::Duration::from_secs(3));
        assert_eq!(trim_cooldown(gib, 3), std::time::Duration::from_secs(9));
        assert_eq!(trim_cooldown(8 * gib, 20), std::time::Duration::from_secs(30));
        // Exact-cap boundary (extension of fork asserts, same logic):
        // 2 s base + 2 s/streak hits the 30 s cap exactly at streak 14 and
        // stays clamped beyond it.
        assert_eq!(trim_cooldown(0, 13), std::time::Duration::from_secs(28));
        assert_eq!(trim_cooldown(0, 14), std::time::Duration::from_secs(30));
        assert_eq!(trim_cooldown(0, 15), std::time::Duration::from_secs(30));
        // Monotone in both inputs (escalation never sheds faster).
        assert!(trim_cooldown(gib, 1) > trim_cooldown(gib, 0));
        assert!(trim_cooldown(2 * gib, 0) > trim_cooldown(gib, 0));
    }

    #[test]
    fn anon_safe_governor_bounds_never_shed_dirty_anon() {
        // Fork asserts verbatim, except `discretionary_anon_budget` (12 GiB ->
        // 5 GiB; u64::MAX saturated): dropped-with-reason, that fork
        // admission-substrate fn does not exist in the general governor (no
        // upstream counterpart). Rebound-limit boundary (LIMIT refused,
        // LIMIT-1 allowed) is asserted below exactly as in the fork.
        // Fork fn `(headroom/12)*5` (F:1078) with MAX=unpublished sentinel has
        // no general counterpart and no scaling exists upstream; A1's 5G
        // output coinciding with the 5GiB room cap (gov_file_room(None)=5G)
        // is NOT coverage. Nearest saturating case is
        // anon_safe_target(MAX,MAX) below (different fn).
        let gib: u64 = 1 << 30;
        let mib: u64 = 1 << 20;
        let room = 512 * mib;
        let private_commit = 12 * gib;
        assert_eq!(anon_safe_target(10 * gib, private_commit, room), private_commit + room);
        assert_eq!(anon_safe_target(14 * gib, private_commit, room), 14 * gib);
        assert_eq!(anon_safe_target(u64::MAX, u64::MAX, room), u64::MAX);
        let ws = private_commit + room + HARD_CLEAN_EXCESS_MIN as u64;
        assert!(!anon_safe_shed_ok(ws, private_commit, room, 0));
        assert!(anon_safe_shed_ok(ws + 1, private_commit, room, 0));
        assert!(!anon_safe_shed_ok(ws + gib, private_commit, room, ANON_THRASH_REBOUND_LIMIT));
        assert!(anon_safe_shed_ok(ws + gib, private_commit, room, ANON_THRASH_REBOUND_LIMIT - 1));
        assert!(!anon_safe_shed_ok(20 * gib, 19 * gib, room, 0));
    }

    #[test]
    fn sustainable_cap_clamps_to_measured_headroom() {
        // Fork asserts verbatim (default env) except `window_active=false`
        // (F:2984): general fn has no window param and always applies below
        // floor+4GiB, so fork S5 inputs assert INVERTED at floor+1GiB assert
        // below (8.75G, not inert 12G). Margin fixed 256MiB = fork
        // `gov_recovery_enabled()` default branch (F:1408); fork disabled
        // branch (1GiB, STRATA_NO_GOV_RECOVERY=1) dropped — fork S1/S2 would
        // be 9G/8G under it. Fork helper doc F:1395 (1GiB formula) is stale
        // vs fork code/test; port follows code/test.
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 2048 * mib;
        // Avail floor+2 GiB: headroom 2 GiB - 256 MiB = 1.75 GiB.
        assert_eq!(sustainable_target_cap(12 * gib, 8 * gib, Some(floor + 2 * gib), floor, 5 * gib), 8 * gib + 7 * gib / 4);
        // Avail floor+1 GiB: headroom 1 GiB - 256 MiB = 768 MiB.
        // Fork S5 counterpart: same inputs with window=false were inert (12G) in fork; inverted/generalized here.
        assert_eq!(sustainable_target_cap(12 * gib, 8 * gib, Some(floor + gib), floor, 5 * gib), 8 * gib + 3 * gib / 4);
        // Healthy avail (>= floor+4 GiB): inert.
        assert_eq!(sustainable_target_cap(12 * gib, 8 * gib, Some(floor + 4 * gib), floor, 5 * gib), 12 * gib);
        assert_eq!(sustainable_target_cap(12 * gib, 8 * gib, Some(floor + 5 * gib), floor, 5 * gib), 12 * gib);
        // Unmeasurable: inert.
        assert_eq!(sustainable_target_cap(12 * gib, 8 * gib, None, floor, 5 * gib), 12 * gib);
        // Never below untrimmable (measured private commit must not be shed).
        assert_eq!(sustainable_target_cap(12 * gib, 8 * gib, Some(floor), floor, 10 * gib), 10 * gib);
        // Target already below the cap: unchanged.
        assert_eq!(sustainable_target_cap(7 * gib, 8 * gib, Some(floor + 2 * gib), floor, 5 * gib), 7 * gib);
    }

    #[test]
    fn gov_file_room_legacy_and_clamps() {
        // Fork: effective_file_room_projects_and_clamps_to_headroom, adapted.
        // Every clamp/collapse fork case has an equivalent below with the same
        // numbers (avail/3 clamp, headroom clamp gib-512 MiB, collapse to 0 at
        // floor+256 MiB — the headroom min() can still yield 0 despite the
        // avail/3 term's 2 GiB floor — and the 2 GiB min-room case at
        // floor+3 GiB). Intentional differences, dropped-with-reason:
        // (1) no-projection legacy room is 5 GiB here vs the fork's 8 GiB;
        // (2) projection-sized cases (5 GiB registered -> 5 GiB room;
        // 100 MiB projection -> 2 GiB floor) have no general equivalent: there
        // is no fill projection upstream and `gov_file_room` takes no
        // projected-clean param.
        // E2 (proj 5G,None->5G) output coincides with legacy-5G assert below —
        // not coverage of projection input. E3 (proj 100MiB->2G) diverges at
        // None (general 5G). Margin-boundary asserts below are extensions
        // (fork pin-headroom margin cases F:2795-2799 have no pin-admission
        // equivalent upstream; only this room-collapse boundary is
        // expressible).
        let gib: u64 = 1 << 30;
        let mib: u64 = 1 << 20;
        let floor = 2048u64 << 20;
        // No measurement: legacy 5 GiB room.
        assert_eq!(gov_file_room(None, floor), 5 * gib);
        // Healthy huge avail: legacy room in full.
        assert_eq!(gov_file_room(Some(floor + 20 * gib), floor), 5 * gib);
        // Avail/3 clamp: excess room is cut to a third of avail.
        let avail = floor + 10 * gib;
        assert_eq!(gov_file_room(Some(avail), floor), avail / 3);
        // Headroom clamp: room is cut to avail above floor+512 MiB.
        assert_eq!(gov_file_room(Some(floor + gib), floor), gib - (512 * mib));
        // At/below floor+margin the room collapses to 0 (target = measured
        // private commit): maximum shedding exactly when avail approaches
        // the saturation zone.
        assert_eq!(gov_file_room(Some(floor + (256 << 20)), floor), 0);
        // MIN_ROOM floor via the avail/3 clamp.
        assert_eq!(gov_file_room(Some(floor + 3 * gib), floor), 2 * gib);
        assert_eq!(gov_file_room(Some(floor + (512 << 20)), floor), 0);
        assert_eq!(gov_file_room(Some(floor + (512 << 20) + mib), floor), mib);
        assert_eq!(gov_file_room(Some(floor + (512 << 20) + 2 * mib), floor), 2 * mib);
        for avail in [None, Some(floor), Some(floor + gib), Some(floor + 20 * gib)] {
            assert!(gov_file_room(avail, floor) <= 5 * gib);
        }
    }

    #[test]
    fn gov_target_env_cap_never_below_private_plus_2gib() {
        let gib: u64 = 1 << 30;
        let mib: u64 = 1 << 20;
        let floor = 2048 * mib;
        let private = 4 * gib;
        let avail = floor + 10 * gib;
        // No env cap: private + room (room = avail/3 here).
        let (t0, d0) = gov_target(8 * gib, private, Some(avail), floor, 0);
        assert_eq!(t0, private + gov_file_room(Some(avail), floor));
        assert!(!d0);
        // A 1 GiB env cap tightens only to private+2 GiB, never below it.
        let (t, d) = gov_target(8 * gib, private, Some(avail), floor, 1024);
        assert_eq!(t, private + 2 * gib);
        assert!(!d);
    }

    #[test]
    fn gov_target_tightening_floors_at_private_plus_2gib() {
        let gib: u64 = 1 << 30;
        let mib: u64 = 1 << 20;
        let floor = 2048 * mib;
        let private = 4 * gib;
        // Avail at the floor: tightening by the shortfall is floored at
        // private+2 GiB (ws large so the sustainable cap does not bind).
        let (t, d) = gov_target(8 * gib, private, Some(floor), floor, 0);
        assert_eq!(t, private + 2 * gib);
        assert!(!d);
    }

    #[test]
    fn gov_target_never_below_private_plus_512mib() {
        let gib: u64 = 1 << 30;
        let mib: u64 = 1 << 20;
        let floor = 2048 * mib;
        let private = 4 * gib;
        for avail in [Some(0), Some(floor), None] {
            let (t, _) = gov_target(gib, private, avail, floor, 0);
            assert!(t >= private + 512 * mib, "avail {avail:?} target {t}");
        }
        // Equality case: at the floor with a small ws the sustainable cap
        // binds at private commit and the anon-safe floor binds exactly.
        let (t, d) = gov_target(gib, private, Some(floor), floor, 0);
        assert_eq!(t, private + 512 * mib);
        assert!(d);
    }

    #[test]
    fn gov_target_degraded_flag_and_healthy_unchanged() {
        let gib: u64 = 1 << 30;
        let mib: u64 = 1 << 20;
        let floor = 2048 * mib;
        let private = 4 * gib;
        // Degraded: avail floor+2 GiB, ws 3 GiB — target 5.5 GiB (private +
        // 1.5 GiB room) is clamped to ws + 1.75 GiB headroom.
        let (t, d) = gov_target(3 * gib, private, Some(floor + 2 * gib), floor, 0);
        assert!(d);
        assert_eq!(t, 3 * gib + 7 * gib / 4);
        // Healthy avail (>= floor+4 GiB): sustainable cap inert, target
        // unchanged at private + file room.
        let avail = floor + 4 * gib;
        let (t2, d2) = gov_target(3 * gib, private, Some(avail), floor, 0);
        assert!(!d2);
        assert_eq!(t2, private + gov_file_room(Some(avail), floor));
    }

    #[test]
    fn governor_accounting_equivalent_counts_private_once() {
        // Fork: governor_accounting_counts_evict_once_and_locked_inside_file_room.
        // The fork fn (arena/extra/evict/host/locked/idle/tl_upload/
        // pin_projected/file_room) does not exist upstream: the general
        // governor takes the single OS-measured private commit, where every
        // resident page is already counted exactly once and idle capacity is
        // already excluded. Fork numeric totals are translated to that one
        // `private` input; the room is the computed `gov_file_room` (legacy
        // 5 GiB unmeasured/healthy) instead of a free file_room param.
        // `private`/`untrimmable` are not return values generally (gov_target
        // returns (target,degraded)); fork components pre-merged into the
        // `private` input — see mapping note.
        let gib: u64 = 1 << 30;
        let mib: u64 = 1 << 20;
        let floor = 2048 * mib;
        // Fork case 1 (evict=locked=1 GiB charged once -> private 1 GiB):
        // healthy avail => target == private + gov_file_room exactly, with no
        // second stacked term. (Unmeasured and healthy-measured agree: 5 GiB.)
        for avail in [None, Some(floor + 20 * gib)] {
            let (t, d) = gov_target(8 * gib, gib, avail, floor, 0);
            assert_eq!(t, gib + gov_file_room(avail, floor));
            assert_eq!(t, 6 * gib); // fork 9G room 8G
            assert!(!d);
        }
        // Fork case 5 (arena 1 GiB + pin projection 3 GiB -> private 4 GiB,
        // booked once): same healthy equality.
        let (t, d) = gov_target(8 * gib, 4 * gib, None, floor, 0);
        assert_eq!(t, 4 * gib + gov_file_room(None, floor));
        assert_eq!(t, 9 * gib); // fork 12G
        assert!(!d);
        // Fork case 4 (arena 1 + extra 10 - idle 4 + tl 2 -> private 9 GiB;
        // idle capacity dropped by the measurement itself): same equality.
        let (t, _) = gov_target(8 * gib, 9 * gib, None, floor, 0);
        assert_eq!(t, 9 * gib + gov_file_room(None, floor));
        assert_eq!(t, 14 * gib);
        // Fork case 2 (locked 3 GiB, private 0: locked consumes room and the
        // target equals the room, nothing stacked on it): exactly 0 + room.
        let (t, _) = gov_target(8 * gib, 0, None, floor, 0);
        assert_eq!(t, gov_file_room(None, floor));
        assert_eq!(t, 5 * gib); // fork 8G
        // Bounds with env=0 at healthy avail: never below private+512 MiB and
        // never above private+room (healthy sustainable cap is inert).
        for private in [gib, 4 * gib, 9 * gib] {
            for avail in [None, Some(floor + 20 * gib)] {
                let (t, _) = gov_target(8 * gib, private, avail, floor, 0);
                assert!(t >= private + 512 * mib, "private {private} avail {avail:?} target {t}");
                assert!(t <= private + gov_file_room(avail, floor));
            }
        }
        // Fork env intent (env cap floored at untrimmable+2 GiB): an env cap
        // below private+2 GiB clamps UP to private+2 GiB.
        let (t, d) = gov_target(8 * gib, gib, None, floor, 512);
        assert_eq!(t, gib + 2 * gib);
        assert!(!d);
        let (t, _) = gov_target(8 * gib, 4 * gib, Some(floor + 10 * gib), floor, 1024);
        assert_eq!(t, 4 * gib + 2 * gib);
        // Fork case 3 (locked 9 GiB beyond the 8 GiB room floors the target at
        // untrimmable) -> general: the room collapses to 0 at avail=floor, the
        // sustainable cap floors at private (= untrimmable) with degraded set,
        // and the anon-safe floor then holds private+512 MiB: an intentional
        // +512 MiB delta vs the fork's exact-untrimmable floor.
        let (t, d) = gov_target(gib, 9 * gib, Some(floor), floor, 0);
        assert_eq!(t, 9 * gib + 512 * mib);
        assert!(d);
    }

    #[test]
    fn decode_pin_remainder_charged_once_general() {
        // Fork: decode_growth_books_pin_remainder_plus_exact_idle governor part
        // F:2835-2837: governor_accounting(arena=1G, pin=3G+G/4, room=0) ->
        // private == untrimmable == target == 17G/4. General gov_target has no
        // pin/room params and returns no untrimmable, so the pin remainder is
        // pre-summed into `private` by this test; the asserts below are the
        // honest decomposition (healthy / collapsed / exact sustainable floor).
        let gib: u64 = 1 << 30;
        let mib: u64 = 1 << 20;
        let floor = 2048 * mib;
        let private = gib + 3 * gib + gib / 4; // 17G/4 = 4352 MiB
        let (t, d) = gov_target(8 * gib, private, None, floor, 0);
        assert_eq!(t, private + 5 * gib); // 37G/4; fork room was 0, general legacy room 5G
        assert!(!d);
        let (t, d) = gov_target(gib, private, Some(floor), floor, 0);
        assert_eq!(t, private + 512 * mib); // 19G/4: room collapses to 0, sustainable floors at private, anon-safe adds 512MiB
        assert!(d);
        assert_eq!(sustainable_target_cap(12 * gib, gib, Some(floor), floor, private), private);
        assert_eq!(anon_safe_target(private, private, 512 * mib), private + 512 * mib);
    }

    #[test]
    fn genuine_untrimmable_equivalent_excludes_double_counted_terms() {
        // Fork: genuine_untrimmable_excludes_tl_arc_double_count. The fork fn
        // (arena/extra/evict/host/locked/idle/pin) does not exist upstream.
        // Intent: the untrimmable floor excludes double-counted upload/TL
        // terms. Generally the floor IS the measured private commit: TL stage
        // arcs are clones of arena pages and the OS counter counts each
        // resident page once, so the fork totals translate to one private
        // input with no second TL term to exclude (fork genuine total
        // 4 GiB arena + 6 GiB evict/locked = 10 GiB; the fork governor-side
        // 12 GiB figure re-added a 2 GiB tl_upload term that has no general
        // input).
        let gib: u64 = 1 << 30;
        let mib: u64 = 1 << 20;
        let floor = 2048 * mib;
        let room = 512 * mib;
        let private = 10 * gib;
        // Floor is exactly measured private + clean room (no extra term).
        assert_eq!(anon_safe_target(gib, private, room), private + room);
        // Shed boundaries at the translated floor (fork anon_safe shape):
        // refused at private+room+512 MiB excess, allowed 1 byte above it;
        // rebound limit 4 refused, limit-1 (3) allowed.
        let ws = private + room + HARD_CLEAN_EXCESS_MIN as u64;
        assert!(!anon_safe_shed_ok(ws, private, room, 0));
        assert!(anon_safe_shed_ok(ws + 1, private, room, 0));
        assert!(!anon_safe_shed_ok(ws + gib, private, room, ANON_THRASH_REBOUND_LIMIT));
        assert!(anon_safe_shed_ok(ws + gib, private, room, ANON_THRASH_REBOUND_LIMIT - 1));
        // gov_target floor invariant at the same private: the sustainable cap
        // floors at private (degraded set) and anon-safe holds
        // private+512 MiB — NOT the fork's tl-inclusive 12 GiB + 512 MiB.
        let (t, d) = gov_target(gib, private, Some(floor), floor, 0);
        assert_eq!(t, private + 512 * mib);
        assert!(d);
    }

    #[test]
    fn ram_guards_opt_in_gate() {
        let prev = ram_guards_enabled();
        enable_ram_guards();
        assert!(ram_guards_enabled());
        RAM_GUARDS_ENABLED.store(prev, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(ram_guards_enabled(), prev);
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
