//! Host RAM cap: `total physical RAM - margin`, or an explicit ceiling.
//!
//! The cap bounds memory the process owns outright (baked tensors, LoRA factors, parked conversation states). The
//! mmapped GGUF is page cache the OS can evict, so a model larger than RAM still loads and streams.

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
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                oldp: *mut std::ffi::c_void,
                oldlenp: *mut usize,
                newp: *mut std::ffi::c_void,
                newlen: usize,
            ) -> std::ffi::c_int;
        }
        let mut memsize = 0u64;
        let mut len = size_of::<u64>();
        let ok = unsafe { sysctlbyname(c"hw.memsize".as_ptr(), (&raw mut memsize).cast(), &mut len, std::ptr::null_mut(), 0) };
        if ok == 0 && memsize > 0 {
            return Some(memsize);
        }
    }
    None
}

/// Conservative, non-overlapping Darwin available page count:
/// `free_count` on XNU includes `speculative_count` (which is also counted in `external_page_count`),
/// so subtract `speculative_count` first, then add only inactive reclaimable file-backed pages
/// (`inactive_count.min(external_page_count)`), avoiding both speculative double-counting and
/// active file-backed pages.
#[cfg(any(target_os = "macos", test))]
fn darwin_available_pages(
    free_count: u32,
    speculative_count: u32,
    inactive_count: u32,
    external_page_count: u32,
) -> u64 {
    let free = u64::from(free_count.saturating_sub(speculative_count));
    let reclaimable = u64::from(inactive_count.min(external_page_count));
    free.saturating_add(reclaimable)
}

/// RAM that programs can still take (Linux MemAvailable, Windows ullAvailPhys, or macOS non-speculative free +
/// inactive file-backed VM pages), or `None`.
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
    #[cfg(target_os = "macos")]
    {
        #[repr(C)]
        #[derive(Default)]
        struct VmStatistics64 {
            free_count: u32,
            active_count: u32,
            inactive_count: u32,
            wire_count: u32,
            zero_fill_count: u64,
            reactivations: u64,
            pageins: u64,
            pageouts: u64,
            faults: u64,
            cow_faults: u64,
            lookups: u64,
            hits: u64,
            purges: u64,
            purgeable_count: u32,
            speculative_count: u32,
            decompressions: u64,
            compressions: u64,
            swapins: u64,
            swapouts: u64,
            compressor_page_count: u32,
            throttled_count: u32,
            external_page_count: u32,
            internal_page_count: u32,
            total_uncompressed_pages_in_compressor: u64,
            swapped_count: u64,
            tag_fields: [u64; 11],
        }
        const HOST_VM_INFO64: i32 = 4;
        const MACH_PORT_NULL: u32 = 0;
        unsafe extern "C" {
            static mach_task_self_: u32;
            fn mach_host_self() -> u32;
            fn mach_port_deallocate(task: u32, name: u32) -> i32;
            fn host_page_size(host: u32, out_page_size: *mut usize) -> i32;
            fn host_statistics64(host: u32, flavor: i32, info: *mut i32, count: *mut u32) -> i32;
        }
        struct MachHostPort(u32);
        impl Drop for MachHostPort {
            fn drop(&mut self) {
                if self.0 != MACH_PORT_NULL {
                    unsafe { mach_port_deallocate(mach_task_self_, self.0); }
                }
            }
        }
        let host = MachHostPort(unsafe { mach_host_self() });
        if host.0 == MACH_PORT_NULL {
            return None;
        }
        let mut page_size = 0usize;
        if unsafe { host_page_size(host.0, &mut page_size) } != 0 || page_size == 0 {
            return None;
        }
        let mut vm = VmStatistics64::default();
        let mut count = (size_of::<VmStatistics64>() / size_of::<i32>()) as u32;
        let ok = unsafe { host_statistics64(host.0, HOST_VM_INFO64, (&raw mut vm).cast(), &mut count) };
        if ok == 0 {
            let pages = darwin_available_pages(
                vm.free_count,
                vm.speculative_count,
                vm.inactive_count,
                vm.external_page_count,
            );
            let bytes = pages.saturating_mul(page_size as u64);
            return Some(total_ram().map_or(bytes, |t| bytes.min(t)));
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
    fn darwin_available_pages_is_conservative_and_non_overlapping() {
        // Speculative pages are part of free_count and must not be double-counted with external_page_count.
        assert_eq!(darwin_available_pages(100, 30, 50, 80), 70 + 50);
        // Speculative exceeding free_count saturates at 0.
        assert_eq!(darwin_available_pages(20, 50, 40, 10), 10);
        // Active-only file-backed pages (inactive == 0) are not counted as immediately reclaimable.
        assert_eq!(darwin_available_pages(100, 10, 0, 500), 90);
        // Anonymous-only inactive pages (external == 0) are not counted as immediately reclaimable.
        assert_eq!(darwin_available_pages(100, 10, 500, 0), 90);
        // Inactive file-backed contribution is bounded by the smaller of inactive and external.
        assert_eq!(darwin_available_pages(100, 0, 200, 75), 175);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_ram_queries_succeed() {
        let total = total_ram().expect("total_ram on macOS");
        let avail = available_ram().expect("available_ram on macOS");
        eprintln!("macOS RAM: available {} MiB / total {} MiB", avail >> 20, total >> 20);
        assert!(total > (1 << 30), "unexpected total_ram: {total}");
        assert!(avail > 0 && avail <= total, "unexpected available_ram: {avail} vs {total}");
    }
}
