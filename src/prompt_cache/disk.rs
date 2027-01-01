//! Persistent immutable object store for the prompt cache.
//!
//! Objects (KV blocks, tails, checkpoints, entry records) are content-addressed
//! files in a directory. Object files are immutable and never rewritten: a cache
//! hit reads from RAM without touching disk. Recovery is descriptor-authoritative:
//! committed entry descriptors in `entries/` are the sole source of object
//! references, rebuilt on startup; objects whose reference count drops to zero are
//! garbage collected. There is no journal: descriptors are committed atomically
//! (tmp + fsync + rename), so a crash can only lose uncommitted work, never
//! resurrect or corrupt a committed entry.
//!
//! Directory layout:
//!
//! ```text
//! <dir>/
//!   meta            store metadata (version, policy, reserve, counters)
//!   lock            exclusive lock for single-writer access
//!   blocks/<hash>   immutable KV block (16 rows per block)
//!   tails/<hash>    immutable tail rows
//!   ckpts/<hash>    immutable checkpoint (slot buffers + ring position)
//!   entries/<hash>  immutable entry record (references objects by hash)
//! ```
//!
//! Object file names are the hash the RAM store assigns (FNV-1a over salt+tag+
//! prev+data for blocks, salt+tag+data for tails/checkpoints), so the RAM store's
//! id doubles as the disk file name. Subdirectories separate object types. The
//! store never exposes prompt text or token IDs.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write, BufWriter, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use anyhow::{bail, Context};
use crate::gguf::fnv1a64;

/// Format version of the on-disk store.
const STORE_VERSION: u64 = 1;
const OBJECT_MAGIC: &[u8; 8] = b"STRAPOBJ";

/// No single payload object may exceed this size. A corrupt descriptor claiming a
/// larger block must be treated as a miss, not as an allocation request.
const MAX_OBJECT_SIZE: u64 = 512 * 1024 * 1024;

/// Recovery processes at most this many entry descriptors; a store with more is
/// treated as corrupt rather than allocating unbounded memory.
const MAX_ENTRIES: usize = 1_000_000;

/// Object type tags (select the subdirectory; content is raw bytes, no prefix).
pub const OBJ_BLOCK: u8 = 0;
pub const OBJ_TAIL: u8 = 1;
pub const OBJ_CKPT: u8 = 2;
pub const OBJ_ENTRY: u8 = 3;

/// Deterministic fault-injection points for unit tests.
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FailPoint {
    PutBlock,
    PutTail,
    PutCkpt,
    PutEntry,
    NoteRefs,
}

/// Exclusive writer lock. `create_new` is atomic on local filesystems, so a second process cannot race an
/// immutable-object rename. A stale lock after a crash fails closed with a useful message.
struct WriterLock { path: PathBuf, file: File }

impl Drop for WriterLock {
    fn drop(&mut self) {
        let _ = self.file.sync_all();
        let _ = fs::remove_file(&self.path);
    }
}

/// Metadata persisted in `meta`: store identity and counters.
#[derive(Clone, Debug)]
struct Meta {
    version: u64,
    policy: &'static str,
    reserve_mb: usize,
    /// Total logical bytes written to disk (write-byte counter).
    bytes_written: u64,
    /// Total bytes of live objects on disk.
    disk_bytes: u64,
}

/// In-memory reference-counted object handle.
#[derive(Clone)]
struct ObjectHandle {
    data: Arc<[u8]>,
}

/// The persistent store. All object files are immutable; only the metadata file is rewritten.
pub struct DiskStore {
    dir: PathBuf,
    /// Serializes object creation with its metadata accounting.
    write_gate: Mutex<()>,
    /// Objects currently resident in RAM (keyed by content hash), for fast
    /// lookup without a disk read on a cache hit.
    objects: Mutex<HashMap<u64, ObjectHandle>>,
    cached_bytes: Mutex<usize>,
    cache_limit: usize,
    /// Reference counts: how many RAM entries reference each object hash.
    refs: Mutex<HashMap<u64, usize>>,
    /// Metadata (rewritten atomically on change).
    meta: Mutex<Meta>,
    /// Exclusive lock file handle (held for the store's life).
    _lock: WriterLock,
    /// Running write-byte counter.
    bytes_written: Mutex<u64>,
    #[cfg(test)]
    fail_once: Mutex<Option<FailPoint>>,
}

impl DiskStore {
    /// Open (or create) a store at `dir`. Holds the lock file for the store's
    /// life. A second writer is refused. A stale lock left by a crash must be removed by the user after confirming
    /// that no process still owns the store.
    pub fn open(dir: &Path) -> anyhow::Result<DiskStore> {
        fs::create_dir_all(dir)?;
        for sub in ["blocks", "tails", "ckpts", "entries", "stats"] {
            fs::create_dir_all(dir.join(sub))?;
        }

        let lock_path = dir.join("writer.lock");
        let mut lock_file = OpenOptions::new().write(true).create_new(true).open(&lock_path)
            .with_context(|| format!("Prompt Store is already open or has a stale writer lock at {}", lock_path.display()))?;
        writeln!(lock_file, "pid={}", std::process::id())?;
        lock_file.sync_all()?;
        let lock = WriterLock { path: lock_path, file: lock_file };

        // Descriptor-authoritative recovery: no journal. Remove a legacy journal left by an older build.
        let _ = fs::remove_file(dir.join("journal"));

        let (mut meta, mut needs_upgrade) = Self::read_meta(dir)?;
        Self::sweep_tmp(dir);
        let actual_disk_bytes = Self::measure_disk_bytes(dir)?;
        if meta.disk_bytes != actual_disk_bytes {
            meta.disk_bytes = actual_disk_bytes;
            needs_upgrade = true;
        }
        let bytes_written = Mutex::new(meta.bytes_written);

        Ok(DiskStore {
            dir: dir.to_path_buf(),
            write_gate: Mutex::new(()),
            objects: Mutex::new(HashMap::new()),
            cached_bytes: Mutex::new(0),
            cache_limit: 64 << 20,
            refs: Mutex::new(HashMap::new()),
            meta: Mutex::new(meta),
            _lock: lock,
            bytes_written,
            #[cfg(test)]
            fail_once: Mutex::new(None),
        })
        .and_then(|store| {
            if needs_upgrade { store.write_meta()?; }
            Ok(store)
        })
    }

    /// Read metadata from disk, or return defaults.
    fn read_meta(dir: &Path) -> anyhow::Result<(Meta, bool)> {
        let path = dir.join("meta");
        match File::open(&path) {
            Ok(mut f) => {
                let mut buf = Vec::new();
                f.read_to_end(&mut buf)?;
                if buf.len() < 33 { bail!("Prompt Store metadata is truncated; preserving cache files") }
                let version = u64::from_le_bytes(buf[0..8].try_into()?);
                if version != STORE_VERSION {
                    bail!("store version {} is not compatible (expected {})", version, STORE_VERSION);
                }
                let policy = if buf[8] == b'r' { "ranked" } else { "lru" };
                let reserve_mb = u64::from_le_bytes(buf[9..17].try_into()?) as usize;
                let bytes_written = u64::from_le_bytes(buf[17..25].try_into()?);
                let disk_bytes = u64::from_le_bytes(buf[25..33].try_into()?);
                Ok((Meta { version, policy, reserve_mb, bytes_written, disk_bytes }, false))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                Ok((Meta { version: STORE_VERSION, policy: "ranked", reserve_mb: 0,
                    bytes_written: 0, disk_bytes: 0 }, false))
            }
            Err(e) => bail!("cannot read meta: {e}"),
        }
    }

    /// Remove leftover `.tmp-*` staging files from an interrupted write.
    fn sweep_tmp(dir: &Path) {
        if let Ok(rd) = fs::read_dir(dir) {
            for item in rd.flatten() {
                let name = item.file_name();
                if let Some(s) = name.to_str() && (s.starts_with(".tmp-") || s == "meta.tmp") {
                    let _ = fs::remove_file(item.path());
                }
            }
        }
        if let Ok(rd) = fs::read_dir(dir.join("stats")) {
            for item in rd.flatten() {
                let name = item.file_name();
                if let Some(s) = name.to_str() && s.ends_with(".tmp") {
                    let _ = fs::remove_file(item.path());
                }
            }
        }
    }

    /// Reconcile logical payload accounting after an unclean exit or a partial metadata update.
    /// Counts object payloads in `blocks`, `tails`, `ckpts`, and `entries` (file size minus the 24-byte header).
    /// Small control files (`meta`, `writer.lock`, and `stats/` sidecars) are excluded from this payload budget.
    fn measure_disk_bytes(dir: &Path) -> anyhow::Result<u64> {
        let mut total = 0u64;
        for sub in ["blocks", "tails", "ckpts", "entries"] {
            for item in fs::read_dir(dir.join(sub))? {
                let item = item?;
                if item.file_type()?.is_file() {
                    total = total.saturating_add(item.metadata()?.len().saturating_sub(24));
                }
            }
        }
        Ok(total)
    }

    /// Write metadata atomically (tmp + fsync + rename).
    fn write_meta(&self) -> anyhow::Result<()> {
        let m = self.meta.lock().unwrap().clone();
        let dir = &self.dir;
        let mut buf = Vec::with_capacity(33);
        buf.extend_from_slice(&m.version.to_le_bytes());
        buf.extend_from_slice(&[if m.policy == "ranked" { b'r' } else { b'l' }]);
        buf.extend_from_slice(&(m.reserve_mb as u64).to_le_bytes());
        buf.extend_from_slice(&m.bytes_written.to_le_bytes());
        buf.extend_from_slice(&m.disk_bytes.to_le_bytes());

        let tmp = dir.join("meta.tmp");
        {
            let mut f = BufWriter::new(File::create(&tmp)?);
            f.write_all(&buf)?;
            f.flush()?;
            f.into_inner()?.sync_all()?;
        }
        fs::rename(&tmp, dir.join("meta"))?;
        #[cfg(unix)]
        if let Ok(df) = File::open(dir) { let _ = df.sync_all(); }
        Ok(())
    }

    /// Object file path for a hash and type.
    fn obj_path(dir: &Path, kind: u8, hash: u64) -> PathBuf {
        let sub = match kind { OBJ_BLOCK => "blocks", OBJ_TAIL => "tails", OBJ_CKPT => "ckpts", OBJ_ENTRY => "entries", _ => "objects" };
        dir.join(sub).join(format!("{:016x}", hash))
    }

    #[cfg(test)]
    pub fn set_fail_once(&self, fp: Option<FailPoint>) {
        *self.fail_once.lock().unwrap() = fp;
    }

    #[cfg(test)]
    fn take_fault(&self, fp: FailPoint) -> anyhow::Result<()> {
        let mut slot = self.fail_once.lock().unwrap();
        if *slot == Some(fp) {
            *slot = None;
            bail!("injected fault: {fp:?}");
        }
        Ok(())
    }

    /// Write an immutable object file (tmp + fsync + rename). Returns whether
    /// the file was newly created. `hash` is the RAM store's content address.
    pub fn put_obj(&self, kind: u8, hash: u64, data: &[u8]) -> anyhow::Result<bool> {
        #[cfg(test)]
        {
            let fp = match kind {
                OBJ_BLOCK => FailPoint::PutBlock,
                OBJ_TAIL => FailPoint::PutTail,
                OBJ_CKPT => FailPoint::PutCkpt,
                _ => FailPoint::PutEntry,
            };
            self.take_fault(fp)?;
        }
        let _write = self.write_gate.lock().unwrap();
        let path = Self::obj_path(&self.dir, kind, hash);

        // Already present: immutable, so nothing to write.
        if path.exists() {
            let existing = self.get_obj(kind, hash)?.context("existing object is corrupt")?;
            anyhow::ensure!(existing.as_ref() == data, "content-address collision for object {hash:016x}");
            return Ok(false);
        }

        let tmp = self.dir.join(format!(".tmp-{:016x}-{}", hash, std::process::id()));
        {
            let mut f = BufWriter::new(File::create(&tmp)?);
            f.write_all(OBJECT_MAGIC)?;
            f.write_all(&(data.len() as u64).to_le_bytes())?;
            f.write_all(&fnv1a64(data).to_le_bytes())?;
            f.write_all(data)?;
            f.flush()?;
            f.into_inner()?.sync_all()?;
        }
        fs::rename(&tmp, &path).with_context(|| format!("cannot rename {} to {}", tmp.display(), path.display()))?;

        // Parent directory fsync for durability (Unix only; Windows cannot open a directory with File::open).
        #[cfg(unix)]
        if let Some(parent) = path.parent() {
            if let Ok(df) = File::open(parent) { let _ = df.sync_all(); }
        }

        let mut bw = self.bytes_written.lock().unwrap();
        *bw = bw.saturating_add(data.len() as u64);
        let mut m = self.meta.lock().unwrap();
        m.bytes_written = *bw;
        m.disk_bytes = m.disk_bytes.saturating_add(data.len() as u64);
        drop(m);
        self.write_meta()?;
        Ok(true)
    }

    /// Enumerate valid immutable entry records for startup recovery. Corrupt records are skipped;
    /// referenced object validation happens lazily when a matching entry is restored.
    pub fn read_entries(&self) -> anyhow::Result<Vec<(u64, Arc<[u8]>)>> {
        let dir = self.dir.join("entries");
        let mut out = Vec::new();
        for item in fs::read_dir(dir)? {
            if out.len() >= MAX_ENTRIES {
                bail!("too many entry descriptors: {}", MAX_ENTRIES);
            }
            let item = item?;
            if !item.file_type()?.is_file() { continue; }
            let name = item.file_name();
            let Some(name) = name.to_str() else { continue };
            let Ok(hash) = u64::from_str_radix(name, 16) else { continue };
            if let Some(data) = self.get_obj(OBJ_ENTRY, hash)? { out.push((hash, data)); }
        }
        Ok(out)
    }

    /// Remove an entry descriptor once its references have been released.
    pub fn remove_entry(&self, hash: u64) -> anyhow::Result<()> {
        let path = Self::obj_path(&self.dir, OBJ_ENTRY, hash);
        match fs::metadata(&path) {
            Ok(m) => {
                let payload_bytes = m.len().saturating_sub(24);
                fs::remove_file(&path)?;
                #[cfg(unix)]
                if let Some(parent) = path.parent() { if let Ok(d) = File::open(parent) { d.sync_all()?; } }
                let mut meta = self.meta.lock().unwrap();
                meta.disk_bytes = meta.disk_bytes.saturating_sub(payload_bytes);
                drop(meta);
                self.write_meta()?;
                Ok(())
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e.into()),
        }
    }

    /// Seed recovered references from committed descriptors on startup.
    pub fn seed_refs(&self, obj_hashes: &[u64]) {
        let mut refs = self.refs.lock().unwrap();
        for &hash in obj_hashes { *refs.entry(hash).or_insert(0) += 1; }
    }

    /// Read an object file by hash. Returns None when missing or unreadable
    /// (treated as a miss, never an error).
    pub fn get_obj(&self, kind: u8, hash: u64) -> anyhow::Result<Option<Arc<[u8]>>> {
        let path = Self::obj_path(&self.dir, kind, hash);
        match File::open(&path) {
            Ok(f) => {
                let file_len = match f.metadata() { Ok(m) => m.len(), Err(_) => return Ok(None) };
                if file_len < 24 { return Ok(None); }
                let mut r = BufReader::new(f);
                let mut magic = [0u8; 8];
                let mut len = [0u8; 8];
                let mut checksum = [0u8; 8];
                if r.read_exact(&mut magic).is_err() || &magic != OBJECT_MAGIC
                    || r.read_exact(&mut len).is_err() || r.read_exact(&mut checksum).is_err() {
                    return Ok(None);
                }
                let len = u64::from_le_bytes(len);
                let checksum = u64::from_le_bytes(checksum);
                if len > MAX_OBJECT_SIZE || len != file_len - 24 { return Ok(None); }
                let mut buf = Vec::new();
                buf.try_reserve_exact(len as usize).context("object too large to allocate")?;
                buf.resize(len as usize, 0);
                if r.read_exact(&mut buf).is_err() || fnv1a64(&buf) != checksum { return Ok(None); }
                let mut extra = [0u8; 1];
                if r.read(&mut extra)? != 0 { return Ok(None); }
                Ok(Some(buf.into()))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(_) => Ok(None), // corrupt or unreadable → miss, not failure
        }
    }

    /// Get an object from RAM, falling back to disk (lazy read on hit).
    pub fn get(&self, kind: u8, hash: u64) -> anyhow::Result<Option<Arc<[u8]>>> {
        // RAM first.
        {
            let objs = self.objects.lock().unwrap();
            if let Some(h) = objs.get(&hash) { return Ok(Some(h.data.clone())); }
        }
        // Lazy disk read.
        let data = self.get_obj(kind, hash)?;
        if let Some(d) = &data {
            self.register_obj(hash, d.clone());
        }
        Ok(data)
    }

    /// Insert an object into RAM (no disk write). `hash` is the caller's content address.
    fn register_obj(&self, hash: u64, data: Arc<[u8]>) {
        let mut objs = self.objects.lock().unwrap();
        if objs.contains_key(&hash) { return; }
        let mut bytes = self.cached_bytes.lock().unwrap();
        if bytes.saturating_add(data.len()) <= self.cache_limit {
            *bytes += data.len();
            objs.insert(hash, ObjectHandle { data });
        }
    }

    /// Increment the reference count for an object hash.
    pub fn inc_ref(&self, hash: u64) {
        let mut refs = self.refs.lock().unwrap();
        *refs.entry(hash).or_insert(0) += 1;
    }

    /// Decrement the reference count for an object hash. Returns true when it
    /// reaches zero (caller may GC).
    pub fn dec_ref(&self, hash: u64) -> bool {
        let mut refs = self.refs.lock().unwrap();
        match refs.get_mut(&hash) {
            Some(c) if *c > 0 => {
                *c -= 1;
                *c == 0
            }
            _ => false,
        }
    }

    /// Record that `entry_hash` references `obj_hashes` (called when an entry is registered in RAM). The object
    /// data itself must already be on disk or in RAM. Reference counts are in memory; committed descriptors are the
    /// authoritative source on recovery.
    pub fn note_refs(&self, _entry_hash: u64, obj_hashes: &[u64]) -> anyhow::Result<()> {
        #[cfg(test)]
        self.take_fault(FailPoint::NoteRefs)?;
        for &oh in obj_hashes { self.inc_ref(oh); }
        Ok(())
    }

    /// Record that an entry no longer references `obj_hashes`.
    /// Returns `true` if at least one object's reference count reached zero.
    pub fn note_unrefs(&self, obj_hashes: &[u64]) -> anyhow::Result<bool> {
        let mut any_zero = false;
        for &oh in obj_hashes {
            if self.dec_ref(oh) { any_zero = true; }
        }
        Ok(any_zero)
    }

    /// Remove orphaned ranking sidecars whose generation no longer matches any live entry descriptor.
    pub fn gc_stats(&self, live_gens: &std::collections::HashSet<u64>) -> anyhow::Result<usize> {
        let mut removed = 0usize;
        let dir = self.dir.join("stats");
        for item in fs::read_dir(dir)? {
            let item = item?;
            if !item.file_type()?.is_file() { continue; }
            let Some(name) = item.file_name().to_str().map(str::to_owned) else { continue };
            let Ok(g) = u64::from_str_radix(&name, 16) else { continue };
            if !live_gens.contains(&g) {
                let _ = fs::remove_file(item.path());
                removed += 1;
            }
        }
        Ok(removed)
    }

    /// Path of the small ranking sidecar for one entry, keyed by durable generation identity.
    pub fn stats_path(&self, generation: u64) -> PathBuf {
        self.dir.join("stats").join(format!("{:016x}", generation))
    }

    /// Write a ranking sidecar (tmp + fsync + rename) so popularity survives restart.
    /// Called from `flush_to_disk()`, never on every hit.
    pub fn write_stats(&self, generation: u64, payload: &[u8]) -> anyhow::Result<()> {
        let path = self.stats_path(generation);
        let tmp = path.with_extension("tmp");
        {
            let mut f = BufWriter::new(File::create(&tmp)?);
            f.write_all(payload)?;
            f.flush()?;
            f.into_inner()?.sync_all()?;
        }
        fs::rename(&tmp, &path).with_context(|| format!("cannot rename stats sidecar for generation {generation:016x}"))?;
        #[cfg(unix)]
        if let Some(parent) = path.parent() {
            if let Ok(df) = File::open(parent) { let _ = df.sync_all(); }
        }
        Ok(())
    }

    /// Remove a ranking sidecar when its entry is released. Missing files are ignored.
    pub fn remove_stats(&self, generation: u64) {
        let _ = fs::remove_file(self.stats_path(generation));
    }

    /// Read a ranking sidecar. A missing or corrupt sidecar is a cache miss for popularity,
    /// not a failure: the KV entry itself is unaffected.
    pub fn read_stats(&self, generation: u64) -> anyhow::Result<Option<Arc<[u8]>>> {
        let path = self.stats_path(generation);
        match File::open(&path) {
            Ok(f) => {
                let file_len = match f.metadata() { Ok(m) => m.len(), Err(_) => return Ok(None) };
                if file_len != 56 { return Ok(None); }
                let mut r = BufReader::new(f);
                let mut buf = Vec::new();
                buf.try_reserve_exact(file_len as usize).context("stats sidecar too large")?;
                buf.resize(file_len as usize, 0);
                if r.read_exact(&mut buf).is_err() { return Ok(None); }
                Ok(Some(buf.into()))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(_) => Ok(None), // corrupt → ignore, keep KV entry
        }
    }

    /// Total bytes of live objects on disk.
    pub fn disk_bytes(&self) -> u64 {
        self.meta.lock().unwrap().disk_bytes
    }

    /// Total logical bytes written to disk.
    pub fn bytes_written(&self) -> u64 {
        *self.bytes_written.lock().unwrap()
    }

    /// Flush metadata to disk for clean shutdown (Ctrl+C / SIGTERM / exit).
    pub fn flush(&self) -> anyhow::Result<()> {
        let _write = self.write_gate.lock().unwrap();
        self.write_meta()?;
        Ok(())
    }

    /// Garbage collect payload objects with no references. Scanning directories also removes objects orphaned by a
    /// crash before their descriptor was committed or their references were released.
    pub fn gc(&self) -> anyhow::Result<usize> {
        let refs = self.refs.lock().unwrap();
        let mut removed = 0;
        let mut bytes_removed = 0u64;
        let mut removed_hashes = Vec::new();
        for (kind, sub) in [(OBJ_BLOCK, "blocks"), (OBJ_TAIL, "tails"), (OBJ_CKPT, "ckpts")] {
            for item in fs::read_dir(self.dir.join(sub))? {
                let item = item?;
                if !item.file_type()?.is_file() { continue; }
                let Some(name) = item.file_name().to_str().map(str::to_owned) else { continue };
                let Ok(hash) = u64::from_str_radix(&name, 16) else { continue };
                if refs.get(&hash).copied().unwrap_or(0) != 0 { continue; }
                let len = item.metadata()?.len();
                fs::remove_file(item.path())?;
                bytes_removed = bytes_removed.saturating_add(len.saturating_sub(24));
                removed_hashes.push(hash);
                let _ = kind;
                removed += 1;
            }
        }
        drop(refs);
        if !removed_hashes.is_empty() {
            let mut objs = self.objects.lock().unwrap();
            let mut cached = self.cached_bytes.lock().unwrap();
            for h in removed_hashes {
                if let Some(old) = objs.remove(&h) {
                    *cached = cached.saturating_sub(old.data.len());
                }
            }
        }
        self.refs.lock().unwrap().retain(|_, &mut v| v > 0);
        if bytes_removed > 0 {
            let mut meta = self.meta.lock().unwrap();
            meta.disk_bytes = meta.disk_bytes.saturating_sub(bytes_removed);
            drop(meta);
            self.write_meta()?;
        }
        Ok(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_dir() -> PathBuf {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut h = DefaultHasher::new();
        std::any::type_name::<DiskStore>().hash(&mut h);
        std::thread::current().id().hash(&mut h);
        std::time::SystemTime::now().hash(&mut h);
        let d = std::env::temp_dir().join(format!("strata-pc-disk-test-{:x}", h.finish()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn put_get_block_round_trip() {
        let dir = test_dir();
        let store = DiskStore::open(&dir).unwrap();
        let data: Vec<u8> = (0..100).map(|i| (i % 251) as u8).collect();
        let hash = fnv1a64(&data);
        let new = store.put_obj(OBJ_BLOCK, hash, &data).unwrap();
        assert!(new, "first put creates the file");
        let new2 = store.put_obj(OBJ_BLOCK, hash, &data).unwrap();
        assert!(!new2, "second put does not rewrite");
        let got = store.get(OBJ_BLOCK, hash).unwrap().unwrap();
        assert_eq!(&got[..], &data[..], "round-trip is byte-identical");
    }

    #[test]
    fn different_types_dont_collide() {
        let dir = test_dir();
        let store = DiskStore::open(&dir).unwrap();
        let data: Vec<u8> = vec![42u8; 16];
        // Same content, different object types → different file names via caller-provided hashes.
        let mut block_bytes = vec![OBJ_BLOCK, 0];
        block_bytes.extend_from_slice(&data);
        let h_block = fnv1a64(&block_bytes);
        let mut tail_bytes = vec![OBJ_TAIL, 0];
        tail_bytes.extend_from_slice(&data);
        let h_tail = fnv1a64(&tail_bytes);
        assert_ne!(h_block, h_tail);
        store.put_obj(OBJ_BLOCK, h_block, &data).unwrap();
        store.put_obj(OBJ_TAIL, h_tail, &data).unwrap();
        assert!(store.get(OBJ_BLOCK, h_block).unwrap().is_some());
        assert!(store.get(OBJ_TAIL, h_tail).unwrap().is_some());
    }

    #[test]
    fn refcount_and_gc() {
        let dir = test_dir();
        let store = DiskStore::open(&dir).unwrap();
        let data: Vec<u8> = vec![7u8; 64];
        let hash = fnv1a64(&data);
        store.put_obj(OBJ_BLOCK, hash, &data).unwrap();
        store.inc_ref(hash);
        store.inc_ref(hash);
        assert!(!store.dec_ref(hash), "still one ref");
        assert!(store.dec_ref(hash), "last ref reaches zero");
        let removed = store.gc().unwrap();
        assert_eq!(removed, 1, "GC removes the unreferenced object");
    }

    #[test]
    fn corrupt_object_is_a_miss() {
        let dir = test_dir();
        let store = DiskStore::open(&dir).unwrap();
        let data: Vec<u8> = vec![1u8; 32];
        let hash = fnv1a64(&data);
        store.put_obj(OBJ_BLOCK, hash, &data).unwrap();
        // Corrupt the file.
        let path = DiskStore::obj_path(&dir, OBJ_BLOCK, hash);
        fs::write(&path, b"corrupt").unwrap();
        let got = store.get(OBJ_BLOCK, hash).unwrap();
        assert!(got.is_none(), "corrupt object is a miss, not an error");
    }

    #[test]
    fn missing_object_is_a_miss() {
        let dir = test_dir();
        let store = DiskStore::open(&dir).unwrap();
        let got = store.get(OBJ_BLOCK, 0xdeadbeefcafebabe).unwrap();
        assert!(got.is_none(), "missing object is a miss");
    }

    #[test]
    fn lazy_read_populates_ram() {
        let dir = test_dir();
        let store = DiskStore::open(&dir).unwrap();
        let data: Vec<u8> = vec![9u8; 128];
        let hash = fnv1a64(&data);
        store.put_obj(OBJ_CKPT, hash, &data).unwrap();
        // First get reads from disk and populates RAM.
        let got1 = store.get(OBJ_CKPT, hash).unwrap().unwrap();
        assert_eq!(&got1[..], &data[..]);
        // Second get comes from RAM.
        let got2 = store.get(OBJ_CKPT, hash).unwrap().unwrap();
        assert_eq!(&got2[..], &data[..]);
    }

    #[test]
    fn byte_written_counter_matches_actual_writes() {
        let dir = test_dir();
        let store = DiskStore::open(&dir).unwrap();
        let before = store.bytes_written();
        let data: Vec<u8> = vec![3u8; 256];
        let hash = fnv1a64(&data);
        let _ = store.put_obj(OBJ_BLOCK, hash, &data).unwrap();
        let after = store.bytes_written();
        assert_eq!(after - before, 256, "write counter matches data length");
        // Re-putting same content does not increment.
        let _ = store.put_obj(OBJ_BLOCK, hash, &data).unwrap();
        assert_eq!(store.bytes_written(), after, "dedup does not recount");
    }

    #[test]
    fn concurrent_writes_remain_complete_and_accounted() {
        let dir = test_dir();
        let store = std::sync::Arc::new(DiskStore::open(&dir).unwrap());
        let mut workers = Vec::new();
        for hash in [101, 202] {
            let store = store.clone();
            workers.push(std::thread::spawn(move || {
                let data = vec![hash as u8; 1 << 20];
                store.put_obj(OBJ_BLOCK, hash, &data).map(|_| data)
            }));
        }
        let written: Vec<_> = workers.into_iter().map(|worker| worker.join().unwrap().unwrap()).collect();
        assert_eq!(store.disk_bytes(), 2 << 20);
        assert_eq!(store.get_obj(OBJ_BLOCK, 101).unwrap().unwrap().as_ref(), written[0].as_slice());
        assert_eq!(store.get_obj(OBJ_BLOCK, 202).unwrap().unwrap().as_ref(), written[1].as_slice());
    }

    #[test]
    fn reconciles_live_payload_bytes_after_stale_metadata() {
        let dir = test_dir();
        fs::create_dir_all(&dir).unwrap();
        let mut old = Vec::new();
        old.extend_from_slice(&1u64.to_le_bytes());
        old.push(b'r');
        old.extend_from_slice(&16u64.to_le_bytes());
        old.extend_from_slice(&1234u64.to_le_bytes());
        old.extend_from_slice(&0u64.to_le_bytes());
        fs::write(dir.join("meta"), old).unwrap();
        fs::create_dir_all(dir.join("blocks")).unwrap();
        fs::write(dir.join("blocks/0000000000000001"), vec![0; 24 + 5678]).unwrap();
        let store = DiskStore::open(&dir).unwrap();
        let reconciled = fs::read(dir.join("meta")).unwrap();
        assert_eq!(u64::from_le_bytes(reconciled[..8].try_into().unwrap()), STORE_VERSION);
        assert_eq!(u64::from_le_bytes(reconciled[17..25].try_into().unwrap()), 1234);
        assert_eq!(u64::from_le_bytes(reconciled[25..33].try_into().unwrap()), 5678);
        drop(store);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn only_one_process_can_open_a_store_for_writing() {
        let dir = test_dir();
        let first = DiskStore::open(&dir).unwrap();
        let second = DiskStore::open(&dir);
        assert!(second.err().is_some_and(|e| e.to_string().contains("already open or has a stale writer lock")));
        drop(first);
        assert!(DiskStore::open(&dir).is_ok(), "dropping the writer releases its lock");
    }
}
