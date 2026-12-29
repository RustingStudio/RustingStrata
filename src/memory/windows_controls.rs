//! Windows process controls split out of `memory` (maintainer review on
//! PR #671): every Win32/NT FFI declaration lives here so `memory.rs`
//! carries no `extern` blocks. The pagefile parser validates the
//! kernel-returned length and per-entry alignment before reading anything,
//! and privilege enabling judges success by `GetLastError`
//! (`ERROR_NOT_ALL_ASSIGNED` = 1300) rather than `AdjustTokenPrivileges`'s
//! return value alone.
//!
//! Always compiled: FFI is `#[cfg(windows)]`, stubs otherwise, so the pure
//! pagefile parser (and its tests) run on Linux CI too.

#[cfg(windows)]
use std::ffi::c_void;

/// `GlobalMemoryStatusEx` totals we consume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryStatus {
    pub total_phys: u64,
    pub avail_phys: u64,
}

/// `K32GetProcessMemoryInfo` counters we consume (`PROCESS_MEMORY_COUNTERS_EX`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcessMemory {
    pub working_set: usize,
    pub pagefile_usage: usize,
    pub private_usage: usize,
}

/// `GetProcessIoCounters` totals we consume. One call serves both the
/// read+write signal (`process_io_bytes` in `memory`) and the read-only /
/// read-ops signals (`process_read_counters`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcessIoCounters {
    pub read_bytes: u64,
    pub write_bytes: u64,
    pub read_ops: u64,
}

/// Outcome of [`enable_privileges`]: per-privilege tallies so the caller can
/// judge partial assignment. `AdjustTokenPrivileges` returns nonzero even
/// when a privilege is not assigned to the token
/// (`ERROR_NOT_ALL_ASSIGNED`), so `enabled` requires `GetLastError() == 0`.
#[derive(Default, Debug, PartialEq, Eq)]
pub struct PrivilegeOutcome {
    pub attempted: usize,
    pub token_open_failed: bool,
    pub lookup_failed: usize,
    pub adjust_failed: usize,
    pub not_assigned: usize,
    pub enabled: usize,
}

/// Fixed prefix of an `NtQuerySystemInformation` class-18
/// (`SystemPageFileInformation`) entry: 24 bytes (4x u32 + 8-byte name
/// prefix; the name is variable-length in the full kernel struct, and the
/// entry stride comes from `next_entry_offset`). Only the size/alignment
/// anchors are used — fields are read by byte-copy in the parser.
#[repr(C)]
struct SystemPagefileEntryPrefix {
    next_entry_offset: u32,
    total_size: u32,
    total_in_use: u32,
    peak_usage: u32,
    page_file_name: [u8; 8],
}

const ENTRY_SIZE: usize = std::mem::size_of::<SystemPagefileEntryPrefix>();
const ENTRY_ALIGN: usize = std::mem::align_of::<SystemPagefileEntryPrefix>();
const _: () = assert!(ENTRY_SIZE == 24 && ENTRY_ALIGN == 4);
const PAGE_SIZE_BYTES: u64 = 4096;

#[cfg(windows)]
#[repr(C)]
struct MemoryStatusEx {
    len: u32,
    load: u32,
    total_phys: u64,
    avail_phys: u64,
    rest: [u64; 5],
}

#[cfg(windows)]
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

#[cfg(windows)]
#[repr(C)]
struct IoCountersRaw {
    read_op_count: u64,
    write_op_count: u64,
    other_op_count: u64,
    read_transfer_count: u64,
    write_transfer_count: u64,
    other_transfer_count: u64,
}

#[cfg(windows)]
#[repr(C)]
struct Luid {
    low: u32,
    high: i32,
}

#[cfg(windows)]
#[repr(C)]
struct TokenPrivileges {
    privilege_count: u32,
    luid: Luid,
    attributes: u32,
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GlobalMemoryStatusEx(m: *mut MemoryStatusEx) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
    fn K32GetProcessMemoryInfo(
        process: *mut c_void,
        counters: *mut ProcessMemoryCountersEx,
        cb: u32,
    ) -> i32;
    fn GetProcessIoCounters(process: *mut c_void, counters: *mut IoCountersRaw) -> i32;
    fn GetProcessWorkingSetSize(process: *mut c_void, min: *mut usize, max: *mut usize) -> i32;
    fn SetProcessWorkingSetSizeEx(process: *mut c_void, min: usize, max: usize, flags: u32) -> i32;
    fn SetProcessWorkingSetSize(process: *mut c_void, min: usize, max: usize) -> i32;
    fn GetLastError() -> u32;
    fn CloseHandle(handle: *mut c_void) -> i32;
}

#[cfg(windows)]
#[link(name = "advapi32")]
unsafe extern "system" {
    fn OpenProcessToken(process: *mut c_void, desired_access: u32, token: *mut *mut c_void) -> i32;
    fn LookupPrivilegeValueW(system_name: *const u16, name: *const u16, luid: *mut Luid) -> i32;
    fn AdjustTokenPrivileges(
        token: *mut c_void,
        disable_all: i32,
        new_state: *const TokenPrivileges,
        buffer_length: u32,
        previous_state: *mut TokenPrivileges,
        return_length: *mut u32,
    ) -> i32;
}

#[cfg(windows)]
#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtQuerySystemInformation(
        info_class: u32,
        info: *mut c_void,
        info_length: u32,
        return_length: *mut u32,
    ) -> i32;
}

/// Total/avail physical RAM via `GlobalMemoryStatusEx`; `None` where the
/// call fails (or off Windows). A successful call returning 0 is
/// `Some(..0)` — callers that treat 0 as failure apply their own guard
/// (see `total_ram`/`available_ram` in `memory`).
pub fn global_memory_status() -> Option<MemoryStatus> {
    #[cfg(windows)]
    {
        let mut m = MemoryStatusEx {
            len: std::mem::size_of::<MemoryStatusEx>() as u32,
            load: 0,
            total_phys: 0,
            avail_phys: 0,
            rest: [0; 5],
        };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
            return Some(MemoryStatus {
                total_phys: m.total_phys,
                avail_phys: m.avail_phys,
            });
        }
    }
    #[cfg(not(windows))]
    {
        // No GlobalMemoryStatusEx off Windows.
    }
    None
}

/// This process's working set / pagefile usage / private commit via a
/// single `K32GetProcessMemoryInfo` call (`CountersEx`, `cb`-sized);
/// `None` where unmeasurable (or off Windows).
pub fn process_memory_counters() -> Option<ProcessMemory> {
    #[cfg(windows)]
    {
        let mut c = ProcessMemoryCountersEx {
            cb: std::mem::size_of::<ProcessMemoryCountersEx>() as u32,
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
            return Some(ProcessMemory {
                working_set: c.working_set_size,
                pagefile_usage: c.pagefile_usage,
                private_usage: c.private_usage,
            });
        }
    }
    #[cfg(not(windows))]
    {
        // No K32GetProcessMemoryInfo off Windows.
    }
    None
}

/// This process's IO totals via a single `GetProcessIoCounters` call;
/// `None` where unmeasurable (or off Windows).
pub fn process_io_counters() -> Option<ProcessIoCounters> {
    #[cfg(windows)]
    {
        let mut c = IoCountersRaw {
            read_op_count: 0,
            write_op_count: 0,
            other_op_count: 0,
            read_transfer_count: 0,
            write_transfer_count: 0,
            other_transfer_count: 0,
        };
        if unsafe { GetProcessIoCounters(GetCurrentProcess(), &mut c) } != 0 {
            return Some(ProcessIoCounters {
                read_bytes: c.read_transfer_count,
                write_bytes: c.write_transfer_count,
                read_ops: c.read_op_count,
            });
        }
    }
    #[cfg(not(windows))]
    {
        // No GetProcessIoCounters off Windows.
    }
    None
}

/// Sum of `TotalInUse` (pages) over a `SystemPageFileInformation`
/// (class 18) buffer, times the 4 KiB page size. Pure and
/// platform-independent.
///
/// Validation — ANY failure returns `None` (never a partial sum, never
/// `Some(0)` on truncated data):
/// * `returned_len` exceeds `buf.len()`, or is smaller than one entry
///   (covers 0);
/// * an entry offset (relative or absolute) is not aligned to the entry
///   alignment;
/// * an entry would run past `returned_len` (truncated trailing entry);
/// * a `next_entry_offset` makes no progress (`< ENTRY_SIZE`), does not
///   land inside `returned_len`, or overflows.
///
/// Fields are read by byte-copy (`from_le_bytes` on chunks), never by
/// aligned dereference, so parsing is sound even if the checks pass on a
/// buffer the kernel filled at a misaligned address.
pub fn parse_system_pagefile_entries(buf: &[u8], returned_len: u32) -> Option<u64> {
    let len = returned_len as usize;
    if len > buf.len() || len < ENTRY_SIZE {
        return None;
    }
    let base = buf.as_ptr() as usize;
    let mut total_in_use_pages: u64 = 0;
    let mut off: usize = 0;
    loop {
        if off % ENTRY_ALIGN != 0 || (base + off) % ENTRY_ALIGN != 0 {
            return None;
        }
        let end = off.checked_add(ENTRY_SIZE)?;
        if end > len {
            return None;
        }
        let entry = &buf[off..end];
        let field = |at: usize| {
            u32::from_le_bytes([entry[at], entry[at + 1], entry[at + 2], entry[at + 3]])
        };
        let next = field(0) as usize;
        let in_use = field(8);
        total_in_use_pages += in_use as u64;
        if next == 0 {
            return Some(total_in_use_pages * PAGE_SIZE_BYTES);
        }
        // Progress guarantee: the next entry must start at least one full
        // entry past this one (kernel offsets include the variable name),
        // and inside the returned buffer. Alignment/fit of the landing
        // offset are re-checked at the loop top.
        if next < ENTRY_SIZE {
            return None;
        }
        off = off.checked_add(next)?;
        if off > len {
            return None;
        }
    }
}

/// System-wide pagefile-in-use bytes (`SystemPageFileInformation`,
/// class 18): retries with a grown buffer on
/// `STATUS_INFO_LENGTH_MISMATCH`/`STATUS_BUFFER_TOO_SMALL` (cap 1 MiB),
/// backing storage aligned (`Vec<u32>` viewed as bytes), then validates
/// via [`parse_system_pagefile_entries`]. `None` where unmeasurable (or
/// off Windows).
#[allow(unreachable_code)] // Windows retry loop diverges before the trailing None.
pub fn system_pagefile_in_use_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        const SYSTEM_PAGEFILE_INFORMATION: u32 = 18;
        const STATUS_INFO_LENGTH_MISMATCH: i32 = 0xC0000004u32 as i32;
        const STATUS_BUFFER_TOO_SMALL: i32 = 0xC0000023u32 as i32;
        let mut cap: u32 = 4096;
        loop {
            // Aligned backing: u32 words viewed as bytes
            // (Vec<u8> is only 1-byte aligned).
            let mut words: Vec<u32> = vec![0u32; (cap as usize).div_ceil(4)];
            let mut out: u32 = 0;
            let st = unsafe {
                NtQuerySystemInformation(
                    SYSTEM_PAGEFILE_INFORMATION,
                    words.as_mut_ptr() as *mut c_void,
                    cap,
                    &mut out,
                )
            };
            if st == 0 {
                // SAFETY: `words` holds `cap` readable bytes (rounded up
                // to whole words) and outlives this slice.
                let bytes = unsafe {
                    std::slice::from_raw_parts(words.as_ptr() as *const u8, cap as usize)
                };
                return parse_system_pagefile_entries(bytes, out);
            }
            if st != STATUS_INFO_LENGTH_MISMATCH && st != STATUS_BUFFER_TOO_SMALL {
                return None;
            }
            cap = if out > cap {
                out
            } else {
                cap.saturating_mul(2)
            };
            if cap > 1 << 20 {
                return None;
            }
        }
    }
    #[cfg(not(windows))]
    {
        // No NtQuerySystemInformation off Windows.
    }
    None
}

/// Enable each named privilege in the process token
/// (`TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY` = 0x28). Returns the full
/// [`PrivilegeOutcome`] tallies; logs nothing (the governor logs).
/// Off Windows no token API exists: `token_open_failed` is reported for
/// any nonempty request (the empty request is a trivially successful
/// no-op everywhere).
pub fn enable_privileges(names: &[&str]) -> PrivilegeOutcome {
    #[cfg(windows)]
    {
        let mut outcome = PrivilegeOutcome {
            attempted: names.len(),
            ..Default::default()
        };
        if names.is_empty() {
            return outcome;
        }
        unsafe {
            const TOKEN_ADJUST_PRIVILEGES: u32 = 0x20;
            const TOKEN_QUERY: u32 = 0x08;
            const SE_PRIVILEGE_ENABLED: u32 = 0x02;
            const ERROR_NOT_ALL_ASSIGNED: u32 = 1300;
            let mut tok: *mut c_void = std::ptr::null_mut();
            if OpenProcessToken(
                GetCurrentProcess(),
                TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
                &mut tok,
            ) == 0
            {
                outcome.token_open_failed = true;
                return outcome;
            }
            for name in names {
                let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
                let mut luid = Luid { low: 0, high: 0 };
                if LookupPrivilegeValueW(std::ptr::null(), wide.as_ptr(), &mut luid) == 0 {
                    outcome.lookup_failed += 1;
                    continue;
                }
                let tp = TokenPrivileges {
                    privilege_count: 1,
                    luid: Luid {
                        low: luid.low,
                        high: luid.high,
                    },
                    attributes: SE_PRIVILEGE_ENABLED,
                };
                let ok = AdjustTokenPrivileges(
                    tok,
                    0,
                    &tp,
                    std::mem::size_of::<TokenPrivileges>() as u32,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                );
                if ok == 0 {
                    outcome.adjust_failed += 1;
                } else {
                    // AdjustTokenPrivileges returns nonzero even when the
                    // privilege is not assigned to the token
                    // (ERROR_NOT_ALL_ASSIGNED) — judge by GetLastError.
                    match GetLastError() {
                        0 => outcome.enabled += 1,
                        ERROR_NOT_ALL_ASSIGNED => outcome.not_assigned += 1,
                        _ => outcome.adjust_failed += 1,
                    }
                }
            }
            CloseHandle(tok);
        }
        outcome
    }
    #[cfg(not(windows))]
    {
        if names.is_empty() {
            PrivilegeOutcome::default()
        } else {
            PrivilegeOutcome {
                attempted: names.len(),
                token_open_failed: true,
                ..Default::default()
            }
        }
    }
}

/// Soft working-set quota trimmer: owns the physical trim attempt for the
/// governor (which keeps its gradual `quota_cur` lowering and all trim
/// accounting). The minimum quota preserves the current minimum from
/// `GetProcessWorkingSetSize`, floored at the observed 204800 default
/// when absent/zero/`usize::MAX`/above the target (a literal 0 minimum is
/// rejected with err 87 where a quota floor exists). Variants are tried
/// in order — `SetProcessWorkingSetSizeEx(qmin, target, 0)`,
/// `SetProcessWorkingSetSizeEx(0, target, 0)`,
/// `SetProcessWorkingSetSize(qmin, target)` — remembering the first that
/// works (discovery logged once); total failure is logged once.
#[derive(Default, Debug)]
pub struct SoftQuotaTrimmer {
    variant: u32,
    logged_fail: bool,
}

impl SoftQuotaTrimmer {
    /// Attempt one soft quota trim toward `target` (bytes). Returns
    /// whether a variant succeeded; `false` off Windows.
    #[cfg(windows)]
    pub fn trim(&mut self, target: usize) -> bool {
        unsafe {
            let proc = GetCurrentProcess();
            let (mut cur_min, mut _cur_max) = (0usize, 0usize);
            if GetProcessWorkingSetSize(proc, &mut cur_min, &mut _cur_max) == 0 {
                cur_min = 0;
            }
            let qmin = if cur_min == usize::MAX || cur_min == 0 || cur_min > target {
                204800usize.min(target)
            } else {
                cur_min
            };
            let mut ok = false;
            let mut used = self.variant;
            if self.variant == 0 || self.variant == 1 {
                if SetProcessWorkingSetSizeEx(proc, qmin, target, 0) != 0 {
                    ok = true;
                    used = 1;
                }
            }
            if !ok && (self.variant == 0 || self.variant == 2) {
                if SetProcessWorkingSetSizeEx(proc, 0, target, 0) != 0 {
                    ok = true;
                    used = 2;
                }
            }
            if !ok && (self.variant == 0 || self.variant == 3) {
                if SetProcessWorkingSetSize(proc, qmin, target) != 0 {
                    ok = true;
                    used = 3;
                }
            }
            if ok {
                if self.variant == 0 {
                    self.variant = used;
                    eprintln!(
                        "working-set governor: trim variant {used} active (target {} MiB)",
                        target >> 20
                    );
                }
                return true;
            }
            if !self.logged_fail {
                self.logged_fail = true;
                eprintln!(
                    "working-set governor: all trim variants refused (target {} MiB, err {})",
                    target >> 20,
                    GetLastError()
                );
            }
            false
        }
    }

    #[cfg(not(windows))]
    pub fn trim(&mut self, _target: usize) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_entry(next: u32, in_use: u32) -> [u8; 24] {
        let mut e = [0u8; 24];
        e[0..4].copy_from_slice(&next.to_le_bytes());
        e[8..12].copy_from_slice(&in_use.to_le_bytes());
        e
    }

    // 8-aligned backing so entry offsets land on aligned addresses
    // regardless of allocator behaviour for plain Vec<u8>.
    #[repr(align(8))]
    struct Fixture {
        bytes: [u8; 256],
    }

    impl Fixture {
        fn new() -> Self {
            Fixture { bytes: [0u8; 256] }
        }
        fn put_entry(&mut self, off: usize, next: u32, in_use: u32) {
            self.bytes[off..off + 24].copy_from_slice(&make_entry(next, in_use));
        }
        fn as_slice(&self, len: usize) -> &[u8] {
            &self.bytes[..len]
        }
    }

    #[test]
    fn valid_single_entry() {
        let mut f = Fixture::new();
        f.put_entry(0, 0, 100);
        assert_eq!(
            parse_system_pagefile_entries(f.as_slice(24), 24),
            Some(100 * 4096)
        );
    }

    #[test]
    fn valid_two_entries() {
        let mut f = Fixture::new();
        f.put_entry(0, 32, 10);
        f.put_entry(32, 0, 5);
        assert_eq!(
            parse_system_pagefile_entries(f.as_slice(64), 64),
            Some(15 * 4096)
        );
    }

    #[test]
    fn truncated_returned_len() {
        let mut f = Fixture::new();
        f.put_entry(0, 0, 100);
        assert_eq!(parse_system_pagefile_entries(f.as_slice(64), 10), None);
    }

    #[test]
    fn returned_len_exceeds_buf() {
        let mut f = Fixture::new();
        f.put_entry(0, 0, 100);
        assert_eq!(parse_system_pagefile_entries(f.as_slice(24), 4096), None);
    }

    #[test]
    fn returned_len_zero() {
        let f = Fixture::new();
        assert_eq!(parse_system_pagefile_entries(f.as_slice(64), 0), None);
    }

    #[test]
    fn truncated_trailing_entry() {
        let mut f = Fixture::new();
        f.put_entry(0, 32, 10);
        f.put_entry(32, 0, 5);
        // Second entry starts at 32 but only 10 of its 24 bytes were returned.
        assert_eq!(parse_system_pagefile_entries(f.as_slice(64), 32 + 10), None);
    }

    #[test]
    fn misaligned_offset() {
        let mut f = Fixture::new();
        f.put_entry(0, 26, 10);
        f.put_entry(26, 0, 5);
        assert_eq!(parse_system_pagefile_entries(f.as_slice(64), 64), None);
    }

    #[test]
    fn next_beyond_buffer() {
        let mut f = Fixture::new();
        f.put_entry(0, 200, 10);
        assert_eq!(parse_system_pagefile_entries(f.as_slice(48), 48), None);
    }

    #[test]
    fn next_zero_stops() {
        let mut f = Fixture::new();
        f.put_entry(0, 0, 7);
        f.put_entry(24, 0, 999);
        assert_eq!(
            parse_system_pagefile_entries(f.as_slice(48), 48),
            Some(7 * 4096)
        );
    }

    #[test]
    fn offset_progress() {
        let mut f = Fixture::new();
        f.put_entry(0, 4, 10);
        assert_eq!(parse_system_pagefile_entries(f.as_slice(64), 64), None);
    }

    #[test]
    fn base_misalignment() {
        let mut f = Fixture::new();
        f.put_entry(1, 0, 100);
        // Base shifted by 1: absolute entry address is not 4-aligned.
        assert_eq!(
            parse_system_pagefile_entries(&f.as_slice(64)[1..], 24),
            None
        );
    }

    #[cfg(windows)]
    #[test]
    fn privileges_empty_is_noop() {
        let o = enable_privileges(&[]);
        assert_eq!(o, PrivilegeOutcome::default());
    }

    #[cfg(windows)]
    #[test]
    fn privileges_bogus_name_fails_lookup() {
        let o = enable_privileges(&["SeBogusPrivilegeXYZ123"]);
        assert_eq!(o.attempted, 1);
        assert!(!o.token_open_failed);
        assert_eq!(o.lookup_failed, 1);
        assert_eq!(o.enabled, 0);
    }

    #[cfg(windows)]
    #[test]
    fn privileges_real_name_outcome_tallies() {
        let o = enable_privileges(&["SeIncreaseWorkingSetPrivilege"]);
        assert_eq!(o.attempted, 1);
        assert!(!o.token_open_failed);
        assert_eq!(o.lookup_failed, 0);
        // Runner-dependent: enabled (assigned to the test token) or
        // not_assigned (1300) or adjust_failed — exactly one bucket.
        assert_eq!(o.enabled + o.not_assigned + o.adjust_failed, 1);
    }

    #[cfg(not(windows))]
    #[test]
    fn privileges_stub_reports_token_open_failed() {
        assert_eq!(enable_privileges(&[]), PrivilegeOutcome::default());
        let o = enable_privileges(&["SeIncreaseWorkingSetPrivilege"]);
        assert_eq!(o.attempted, 1);
        assert!(o.token_open_failed);
        assert_eq!(o.enabled, 0);
    }
}
