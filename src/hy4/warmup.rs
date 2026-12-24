//! Some hosts can cache the routed experts but not the entire GGUF. Read
//! just those file ranges, in order, without making a second copy in RAM.
use crate::gguf::Gguf;
use std::{
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

type Range = (PathBuf, u64, usize);

pub(super) struct Warmup {
    ranges: Vec<Range>,
    stop: Arc<AtomicBool>,
    ready: Arc<AtomicBool>,
}

fn fits(bytes: u64, ram: u64) -> bool {
    bytes > 0 && bytes.saturating_add(6 << 30) <= ram
}

impl Warmup {
    pub fn plan(g: &Gguf, layers: usize) -> Option<Self> {
        if crate::weights::fits_ram()
            || std::env::var_os("STRATA_PRELOAD").is_some()
            || std::env::var_os("STRATA_DS_NOPREFETCH").is_some()
        {
            return None;
        }
        let ram = crate::weights::ram_budget()?;
        let mut ranges = Vec::new();
        let mut bytes = 0u64;
        for (name, t) in &g.tensors {
            if !name.ends_with("_exps.weight") || !name.starts_with("blk.") {
                continue;
            }
            let il = name.split('.').nth(1)?.parse::<usize>().ok()?;
            if il >= layers {
                continue;
            }
            let (path, off) = g.file_of(t);
            let len = g.bytes(t).len();
            bytes = bytes.checked_add(len as u64)?;
            ranges.push((path.to_owned(), off, len));
        }
        if !fits(bytes, ram) {
            return None;
        }
        ranges.sort_unstable();
        for group in ranges.chunk_by(|a, b| a.0 == b.0) {
            if crate::weights::net_fs(&group[0].0) {
                return None;
            }
        }
        Some(Self {
            ranges,
            stop: Arc::default(),
            ready: Arc::default(),
        })
    }

    pub fn start(&mut self) {
        if self.ranges.is_empty() {
            return;
        }
        let ranges = std::mem::take(&mut self.ranges);
        let (stop, ready) = (self.stop.clone(), self.ready.clone());
        let _ = std::thread::Builder::new()
            .name("hy4-experts".into())
            .spawn(move || {
                if read_ranges(&ranges, &stop).is_ok() {
                    ready.store(true, Ordering::Release);
                }
            });
    }

    pub fn done(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }
}

impl Drop for Warmup {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn read_ranges(ranges: &[Range], stop: &AtomicBool) -> std::io::Result<()> {
    let mut buf = vec![0; 1 << 20];
    for group in ranges.chunk_by(|a, b| a.0 == b.0) {
        let mut f = std::fs::File::open(&group[0].0)?;
        for &(_, offset, mut len) in group {
            f.seek(SeekFrom::Start(offset))?;
            while len > 0 {
                if stop.load(Ordering::Relaxed) {
                    return Err(std::io::ErrorKind::Interrupted.into());
                }
                let n = len.min(buf.len());
                f.read_exact(&mut buf[..n])?;
                len -= n;
            }
        }
    }
    Ok(())
}

#[test]
fn budget_leaves_space_for_kv_and_the_os() {
    assert!(!fits(44_496_322_560, 30 << 30));
    assert!(fits(44_496_322_560, 56 << 30));
    assert!(!fits(0, 64 << 30));
}

#[test]
fn warmup_checks_ranges_and_cancellation() {
    let path = std::path::PathBuf::from("Cargo.toml");
    let end = path.metadata().unwrap().len();
    let stop = AtomicBool::new(false);
    read_ranges(&[(path.clone(), 1, 4), (path.clone(), end - 1, 1)], &stop).unwrap();
    let past = [(path, end, 1)];
    assert_eq!(
        read_ranges(&past, &stop).unwrap_err().kind(),
        std::io::ErrorKind::UnexpectedEof
    );
    stop.store(true, Ordering::Relaxed);
    assert_eq!(
        read_ranges(&past, &stop).unwrap_err().kind(),
        std::io::ErrorKind::Interrupted
    );
}
