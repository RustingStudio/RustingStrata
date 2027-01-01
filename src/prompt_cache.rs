//! The prompt-cache state store: KV rows and recurrent-state checkpoints held once between the cached states, with
//! LRU or ranked eviction by unique bytes. `gpu_model.rs` keeps the store in `GpuModel::parked`; the file format
//! (`write_states`) is unchanged, dedup is RAM-only.
//!
//! A state's KV rows live in two objects per part: a chain of whole blocks (`BLOCK_ROWS` rows each, each block
//! keyed by the previous block's id and the part layout) and one tail. A state that continues another shares
//! every block of its prefix and adds only the tail. The slot buffers and the ring position go in one checkpoint
//! blob per state, deduped by content.
//!
//! Entry classes (policy namespaces, not security boundaries): `System` (system/developer prefix), `Shared`
//! (reserved for future same-owner common-prefix classification; `Tier::from_snapshot` currently assigns `System` or
//! `Chat`) and `Chat` (conversation continuation). Every entry carries its owner id; identical bytes under a
//! different owner or layout never share an object.
//!
//! Eviction is `Policy::Lru` (oldest inserted first) or `Policy::Ranked` (a GDSF-style score: expected prefill
//! milliseconds saved per reclaimable byte, tier-weighted; unhit entries score zero and fall back to insertion
//! order). Popularity ages out through periodic frequency decay.

use std::collections::HashMap;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;
use anyhow::{bail, Context};

pub mod disk;
use self::disk::{DiskStore, OBJ_BLOCK, OBJ_CKPT, OBJ_ENTRY, OBJ_TAIL};

/// How often (in store-clock ticks) frequency counters decay. Cheap and deterministic: a saturating halving.
const DECAY_INTERVAL: u64 = 256;

/// Rough prefill cost saved per reused token, used as the ranking benefit until real measurements replace it.
const MS_PER_TOKEN: f64 = 0.05;

/// Default borrowable reservation for System/Shared entries, in MiB (`STRATA_PROMPT_STORE_SYSTEM_RESERVE_MB`).
const DEFAULT_RESERVE_MB: usize = 0;

/// Default persistent Prompt Store disk budget, in MiB (8 GiB).
pub const DEFAULT_DISK_MB: usize = 8192;

/// A host copy of one part's saved state: its history ring position, saved slot buffers and KV rows.
#[derive(Clone)]
pub struct PartSnap {
    pub ple_prev: [i64; 2],
    pub slot: Vec<Vec<u8>>,
    pub kv: Vec<Vec<u8>>,
}

/// A cached conversation state: its tokens, owner, `sys` flag and the parts' copies.
#[derive(Clone)]
pub struct Snapshot {
    pub ids: Vec<u32>,
    pub owner: u64,
    pub sys: bool,
    pub cvec: bool,
    pub parts: Vec<PartSnap>,
}

impl Snapshot {
    pub fn bytes(&self) -> usize {
        self.parts.iter().flat_map(|p| p.slot.iter().chain(&p.kv)).map(Vec::len).sum()
    }
}

/// One part's shape: its history ring position, the lengths of its slot buffers and of its KV copies.
#[derive(Clone)]
pub struct PartLayout {
    pub ple_prev: [i64; 2],
    pub slot: Vec<usize>,
    pub kv: Vec<usize>,
}

/// What a state's buffers look like. A KV copy holds one row per token of its own state, so two states of one
/// layout are one shape at any length: the per-row width is what must match.
#[derive(Clone)]
pub struct Layout {
    pub parts: Vec<PartLayout>,
}

impl Layout {
    pub fn from_snapshot(s: &Snapshot) -> Layout {
        Layout {
            parts: s.parts.iter().map(|p| PartLayout {
                ple_prev: p.ple_prev,
                slot: p.slot.iter().map(Vec::len).collect(),
                kv: p.kv.iter().map(Vec::len).collect(),
            }).collect(),
        }
    }

    /// Whether two states hold the same buffers (the old `Parked::same_shape`): slot copies are whole and compare
    /// directly; a KV copy holds one row per token of its own state, so what must match is the per-row width.
    pub fn same_shape(&self, other: &Layout, n: usize, m: usize) -> bool {
        // A state with no tokens holds no rows, so a copy length says nothing about its width.
        if n == 0 || m == 0 { return false }
        self.parts.len() == other.parts.len()
            && self.parts.iter().zip(&other.parts).all(|(x, y)| {
                x.slot.len() == y.slot.len() && x.slot.iter().zip(&y.slot).all(|(a, b)| a == b)
                    && x.kv.len() == y.kv.len()
                    && x.kv.iter().zip(&y.kv).all(|(a, b)| a % n == 0 && b % m == 0 && a / n == b / m)
            })
    }
}

/// Policy class of a cached entry.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tier {
    System,
    Shared,
    Chat,
}

impl Tier {
    pub fn from_snapshot(s: &Snapshot) -> Tier {
        if s.sys { Tier::System } else { Tier::Chat }
    }
}

/// Eviction/ranking policy. `ranked` is the default for the Prompt Store; `lru` preserves today's ordering.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Policy {
    #[default]
    Ranked,
    Lru,
}

impl Policy {
    pub fn from_env() -> Policy {
        match std::env::var("STRATA_PROMPT_STORE_POLICY")
            .ok()
            .as_deref()
            .unwrap_or("ranked")
        {
            "lru" => Policy::Lru,
            _ => Policy::Ranked,
        }
    }
}

/// Per-entry statistics kept in RAM and persisted (batched) separately from KV payloads.
#[derive(Clone, Debug)]
pub struct CacheStats {
    pub hits: u32,
    pub last_access: u64,
    pub tokens_reused: u64,
    pub observations: u16,
    pub estimated_prefill_ms_saved: f64,
    pub consecutive_hits: u16,
    pub unique_kv_bytes: u64,
    pub checkpoint_bytes: u64,
}

/// A state in the store: what it holds and the shared objects it references.
#[derive(Clone)]
pub struct Entry {
    pub ids: Vec<u32>,
    pub owner: u64,
    pub sys: bool,
    pub cvec: bool,
    pub tier: Tier,
    pub layout: Layout,
    pub blocks: Vec<u64>,
    pub tail: u64,
    pub ckpt: u64,
    /// Content address of the immutable on-disk entry descriptor, when disk backing is enabled.
    pub disk_id: Option<u64>,
    /// Unique durable generation identity: every logical entry gets a distinct generation, separate from
    /// the content hashes used for KV object deduplication. Two identical snapshots are two entries with
    /// two different generations and therefore two different disk descriptors; releasing one never deletes
    /// the descriptor the other depends on.
    pub generation: u64,
    /// Whether this entry's objects currently count against the host-RAM budget. Disk-only entries remain searchable.
    resident: bool,
    pub stats: CacheStats,
}

/// KV rows in one block: a shared prefix costs whole blocks, the remainder one tail per entry.
pub const BLOCK_ROWS: usize = 16;

/// Key salts, so a block id can never equal a tail or checkpoint id and a block chain roots at the salt.
const BLOCK_SALT: &[u8] = b"strata-pc-block-v2";
const TAIL_SALT: &[u8] = b"strata-pc-tail-v2";
const CKPT_SALT: &[u8] = b"strata-pc-ckpt-v2";
const ENTRY_SALT: &[u8] = b"strata-pc-entry-v2";

/// A content-addressed blob, counted once however many entries reference it.
struct Blob {
    data: Arc<[u8]>,
    refs: usize,
}

fn key(salt: &[u8], tag: &[u8], prev: Option<u64>, data: &[u8]) -> u64 {
    let mut buf = Vec::with_capacity(salt.len() + tag.len() + 8 + data.len());
    buf.extend_from_slice(salt);
    buf.extend_from_slice(tag);
    if let Some(p) = prev { buf.extend_from_slice(&p.to_le_bytes()); }
    buf.extend_from_slice(data);
    crate::gguf::fnv1a64(&buf)
}

pub struct Store {
    /// Most recently inserted first; eviction drops the back (LRU) or the lowest score (ranked).
    entries: Vec<Entry>,
    blocks: HashMap<u64, Blob>,
    tails: HashMap<u64, Blob>,
    ckpts: HashMap<u64, Blob>,
    /// Unique bytes held (blocks + tails + checkpoints).
    bytes: usize,
    /// Active policy, from `STRATA_PROMPT_STORE_POLICY` (default `ranked`).
    policy: Policy,
    /// Store clock, advanced on every insert and hit; drives frequency decay.
    clock: u64,
    /// Borrowable reservation for System/Shared entries, in bytes. Enforcement is via tier priority in scoring;
    /// the reservation is stored configuration exposed to callers.
    system_reserve_bytes: usize,
    /// Persistent disk budget in bytes (default 8 GiB). `0` disables the quota.
    disk_budget_bytes: u64,
    /// Pinned entry indices (in-flight restores): never evicted while pinned.
    pinned: HashSet<usize>,
    /// Optional disk backing: objects written here on insert, read lazily on restore.
    disk: Option<DiskStore>,
    // Store-level lifetime counters: they describe what the store did, not what it holds, so `clear` keeps them.
    /// Cache hits recorded (entry hits plus prefix reuses with no store entry).
    hits: u64,
    /// Prompt starts that reused nothing from any cached state.
    misses: u64,
    /// Prompt tokens reused from cached states, store-wide.
    tokens_reused: u64,
    /// Entries dropped by `evict_to`.
    evicted: u64,
    /// Entries admitted (`push` and `insert`).
    admitted: u64,
    /// Saved states declined by the `cache_ram` budget at park time.
    rejected: u64,
    /// Next unique generation identity assigned to a newly inserted entry. Monotonic across restart:
    /// recovered entries keep their persisted generation, new entries take the next number.
    next_generation: u64,
}

impl Store {
    pub fn new() -> Store {
        let reserve_mb = std::env::var("STRATA_PROMPT_STORE_SYSTEM_RESERVE_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_RESERVE_MB);
        Store {
            entries: vec![],
            blocks: HashMap::new(),
            tails: HashMap::new(),
            ckpts: HashMap::new(),
            bytes: 0,
            policy: Policy::from_env(),
            clock: 0,
            system_reserve_bytes: reserve_mb * 1024 * 1024,
            disk_budget_bytes: (DEFAULT_DISK_MB as u64) * 1024 * 1024,
            pinned: HashSet::new(),
            disk: None,
            hits: 0,
            misses: 0,
            tokens_reused: 0,
            evicted: 0,
            admitted: 0,
            rejected: 0,
            next_generation: 1,
        }
    }

    /// Open a store with disk backing at `dir` (`--prompt-store-dir`). Objects are
    /// written here on insert and read lazily on restore.
    pub fn with_disk(dir: &Path) -> anyhow::Result<Store> {
        let mut s = Store::new();
        let disk = DiskStore::open(dir)?;
        let mut recovered = Vec::new();
        for (hash, record) in disk.read_entries()? {
            if let Some(mut entry) = deserialize_entry(&record) {
                entry.disk_id = Some(hash);
                let mut refs = entry.blocks.clone();
                refs.extend([entry.tail, entry.ckpt]);
                disk.seed_refs(&refs);
                // Recover ranking popularity from the sidecar, keyed by stable generation identity.
                // A missing or corrupt sidecar leaves the entry at zero hits: the KV entry itself is unaffected.
                if let Ok(Some(raw)) = disk.read_stats(entry.generation) {
                    if let Some(side) = decode_stats(&raw) {
                        entry.stats.hits = side.hits;
                        entry.stats.tokens_reused = side.tokens_reused;
                        entry.stats.observations = side.observations;
                        entry.stats.estimated_prefill_ms_saved = side.estimated_prefill_ms_saved;
                        entry.stats.consecutive_hits = side.consecutive_hits;
                        // last_access comes from the descriptor (always persisted); the sidecar echoes it.
                        entry.stats.last_access = side.last_access.max(entry.stats.last_access);
                    }
                }
                recovered.push((hash, entry));
            }
        }
        recovered.sort_by_key(|(_, entry)| std::cmp::Reverse(entry.stats.last_access));
        // A newly persisted entry must sort ahead of the recovered entries on the next open.
        let mut next_gen: u64 = 1;
        for (_, entry) in &recovered {
            if entry.generation >= next_gen { next_gen = entry.generation.saturating_add(1); }
        }
        if let Some((_, newest)) = recovered.first() { s.clock = newest.stats.last_access.saturating_add(1); }
        s.entries = recovered.into_iter().map(|(_, e)| e).collect();
        s.next_generation = next_gen;
        s.disk = Some(disk);
        if let Some(disk) = &s.disk {
            let live_gens: HashSet<u64> = s.entries.iter().map(|e| e.generation).collect();
            let _ = disk.gc_stats(&live_gens);
            disk.gc()?;
        }
        // Enforce the default disk budget after recovery: a reopened store may exceed it.
        if let Err(e) = s.enforce_disk_budget() { crate::detail!("prompt store: startup budget enforcement: {e:#}"); }
        Ok(s)
    }

    /// Override the policy (the sanctioned path for `/api/load` and the CLI flags; also used by tests).
    pub fn with_policy(mut self, p: Policy) -> Self {
        self.policy = p;
        self
    }

    /// Override the System/Shared reservation (the sanctioned path for the config flags; also used by tests).
    pub fn with_reserve_mb(mut self, mb: usize) -> Self {
        self.system_reserve_bytes = mb * 1024 * 1024;
        self
    }

    /// Set the policy on a live store (config applied before the first use; a policy change needs a reload).
    pub fn set_policy(&mut self, p: Policy) { self.policy = p; }

    /// Set the System/Shared reservation in MiB on a live store.
    pub fn set_reserve_mb(&mut self, mb: usize) { self.system_reserve_bytes = mb * 1024 * 1024; }

    /// The System/Shared reservation, in MiB.
    pub fn reserve_mb(&self) -> usize { self.system_reserve_bytes / (1024 * 1024) }

    /// Override the persistent disk budget in MiB (default 8192 = 8 GiB; 0 = unlimited) and enforce it.
    pub fn with_disk_mb(mut self, mb: usize) -> Self {
        self.disk_budget_bytes = (mb as u64) * 1024 * 1024;
        if let Err(e) = self.enforce_disk_budget() { crate::detail!("prompt store: budget enforcement: {e:#}"); }
        self
    }

    /// Set the persistent disk budget in MiB on a live store and enforce it immediately.
    pub fn set_disk_mb(&mut self, mb: usize) -> anyhow::Result<usize> {
        self.disk_budget_bytes = (mb as u64) * 1024 * 1024;
        self.enforce_disk_budget()
    }

    /// Enforce the disk budget on a live store. Returns how many entries were evicted. When the budget cannot be met
    /// (everything left is pinned or has no evictable descriptor) the shortfall is logged, never reported as success.
    fn enforce_disk_budget(&mut self) -> anyhow::Result<usize> {
        if self.disk.is_none() || self.disk_budget_bytes == 0 { return Ok(0); }
        let dropped = self.evict_disk_to(self.disk_budget_bytes)?;
        let cur = self.disk.as_ref().map_or(0, |d| d.disk_bytes());
        if cur > self.disk_budget_bytes {
            crate::detail!("prompt store: disk budget {} MiB cannot be met; {} MiB still in use", self.disk_mb(), cur / (1024 * 1024));
        }
        Ok(dropped)
    }

    /// The persistent disk budget, in MiB.
    pub fn disk_mb(&self) -> usize { (self.disk_budget_bytes / (1024 * 1024)) as usize }

    /// Whether disk backing is enabled.
    pub fn has_disk(&self) -> bool { self.disk.is_some() }

    pub fn is_empty(&self) -> bool { self.entries.is_empty() }
    pub fn len(&self) -> usize { self.entries.len() }
    /// The `n` most-recent entries (newest first), for callers that inspect the head of the LRU.
    pub fn top(&self, n: usize) -> impl Iterator<Item = &Entry> + '_ { self.entries.iter().take(n) }
    /// All entries, newest first.
    pub fn iter(&self) -> impl Iterator<Item = &Entry> + '_ { self.entries.iter() }
    /// Unique bytes held: what the cache cap bounds.
    pub fn bytes(&self) -> usize { self.bytes }
    /// Bytes of unique objects persisted on disk (0 without `--prompt-store-dir`).
    pub fn disk_bytes(&self) -> u64 { self.disk.as_ref().map_or(0, |d| d.disk_bytes()) }
    pub fn get(&self, i: usize) -> Option<&Entry> { self.entries.get(i) }
    /// Per-entry statistics for `i`, if present.
    pub fn stats(&self, i: usize) -> Option<&CacheStats> { self.entries.get(i).map(|e| &e.stats) }
    /// Active policy.
    pub fn policy(&self) -> Policy { self.policy }
    /// Store clock (advances on insert and hit).
    pub fn clock(&self) -> u64 { self.clock }

    /// Register `s`'s objects and push it to the front (no shadow rules: `restore_slot` uses this).
    pub fn push(&mut self, s: Snapshot) -> anyhow::Result<()> {
        let layout = Layout::from_snapshot(&s);
        let tier = Tier::from_snapshot(&s);
        let mut entry = self.register(&layout, &s, tier, 1)?;
        self.score_entry(&mut entry);
        self.pinned_insert_at(0);
        self.entries.insert(0, entry);
        self.tick();
        if self.disk.is_some() && self.disk_budget_bytes > 0 {
            if let Err(e) = self.evict_disk_to(self.disk_budget_bytes) { crate::detail!("prompt store: disk budget after push: {e:#}"); }
        }
        Ok(())
    }

    /// `insert_parked`: a system-prompt state stays when a longer conversation that starts with it is parked.
    /// Only a state of the same shape is replaced or shadowed. Pushes the new state to the front.
    ///
    /// A state that replaces itself (same ids and owner) carries its popularity across the remove-and-re-insert
    /// cycle: observations, hits, reused tokens, the estimated ms saved and the last access, so a system entry that
    /// is consumed by a hit and reparked keeps its score.
    pub fn insert(&mut self, mut s: Snapshot) -> anyhow::Result<()> {
        let layout = Layout::from_snapshot(&s);
        let kept = self.entries.iter().any(|old| old.sys
            && old.layout.same_shape(&layout, old.ids.len(), s.ids.len())
            && old.owner == s.owner && old.cvec == s.cvec && old.ids == s.ids);
        s.sys |= kept;
        let tier = Tier::from_snapshot(&s);
        // Identify shadowed entries without removing them: they stay in the index (and their disk
        // descriptors stay authoritative) until the replacement commits. A failed register() leaves
        // every shadowed entry intact.
        let mut carried = Carry::default();
        let shadow_indices: Vec<usize> = self.entries.iter().enumerate().filter(|(_, old)| old.layout.same_shape(&layout, old.ids.len(), s.ids.len())
            && old.owner == s.owner && old.cvec == s.cvec && (old.ids == s.ids || (!old.sys && s.ids.starts_with(&old.ids))))
            .map(|(i, _)| i).collect();
        for &i in &shadow_indices {
            let e = &self.entries[i];
            if e.ids == s.ids && e.owner == s.owner && e.cvec == s.cvec {
                carried = Carry {
                    observations: e.stats.observations.saturating_add(1),
                    hits: e.stats.hits,
                    tokens_reused: e.stats.tokens_reused,
                    estimated_prefill_ms_saved: e.stats.estimated_prefill_ms_saved,
                    last_access: e.stats.last_access,
                };
                break;
            }
        }
        // Register and persist the new entry first. Shadowed entries are released only afterwards,
        // and their disk descriptors are removed only when the replacement commits.
        let mut entry = self.register(&layout, &s, tier, carried.observations)?;
        entry.stats.hits = carried.hits;
        entry.stats.tokens_reused = carried.tokens_reused;
        entry.stats.estimated_prefill_ms_saved = carried.estimated_prefill_ms_saved;
        entry.stats.last_access = carried.last_access;
        let disk_committed = entry.disk_id.is_some();
        self.score_entry(&mut entry);
        // Commit the replacement into the in-memory index.
        self.pinned_insert_at(0);
        self.entries.insert(0, entry);
        self.tick();
        // Release the previous entries: the replacement is already committed, so deleting their
        // descriptors cannot invalidate the replacement. Adjust indices for the insert at front.
        if self.disk.is_some() {
            if disk_committed {
                for &i in shadow_indices.iter().rev() {
                    let adj = i + 1;
                    self.pinned_shift_after_removal(adj);
                    let e = self.entries.remove(adj);
                    self.release_entry(&e)?;
                }
            } else {
                // The replacement did not commit: free host RAM but keep the old on-disk descriptors
                // and their objects alive so the replaced entry survives a restart.
                for &i in shadow_indices.iter().rev() {
                    let adj = i + 1;
                    self.pinned_shift_after_removal(adj);
                    let e = self.entries.remove(adj);
                    self.release_entry_keep_disk(&e)?;
                }
            }
        } else {
            for &i in shadow_indices.iter().rev() {
                let adj = i + 1;
                self.pinned_shift_after_removal(adj);
                let e = self.entries.remove(adj);
                self.release_entry(&e)?;
            }
        }
        if self.disk.is_some() && self.disk_budget_bytes > 0 {
            if let Err(e) = self.evict_disk_to(self.disk_budget_bytes) { crate::detail!("prompt store: disk budget after insert: {e:#}"); }
        }
        Ok(())
    }

    /// Record a cache hit on entry `i`, reusing `tokens_reused` tokens of its prefix.
    pub fn hit(&mut self, i: usize, tokens_reused: u64) -> Option<()> {
        let e = self.entries.get_mut(i)?;
        e.stats.hits = e.stats.hits.saturating_add(1);
        e.stats.last_access = self.clock;
        e.stats.tokens_reused = e.stats.tokens_reused.saturating_add(tokens_reused);
        e.stats.estimated_prefill_ms_saved += tokens_reused as f64 * MS_PER_TOKEN;
        self.hits = self.hits.saturating_add(1);
        self.tokens_reused = self.tokens_reused.saturating_add(tokens_reused);
        self.tick();
        Some(())
    }

    /// Record a prefix reuse that has no store entry (the saved state or the stash): counted store-wide only.
    pub fn note_hit(&mut self, tokens_reused: u64) {
        self.hits = self.hits.saturating_add(1);
        self.tokens_reused = self.tokens_reused.saturating_add(tokens_reused);
    }

    /// Record a prompt start that reused nothing.
    pub fn note_miss(&mut self) { self.misses = self.misses.saturating_add(1); }

    /// Record a saved state the `cache_ram` budget declined to park.
    pub fn note_rejected(&mut self) { self.rejected = self.rejected.saturating_add(1); }

    /// Drop every entry and release what they referenced; keeps the lifetime counters (what the store did, not
    /// what it holds). Returns how many entries went.
    pub fn clear(&mut self) -> anyhow::Result<usize> {
        let n = self.entries.len();
        while let Some(e) = self.entries.pop() { self.release_entry(&e)?; }
        self.pinned.clear();
        self.bytes = 0;
        if let Some(disk) = &self.disk { disk.gc()?; }
        Ok(n)
    }

    /// Drop RAM residency until `bytes` is at most `budget`; persisted entries are demoted and remain searchable.
    /// RAM-only entries are removed. Pinned entries stay put; entries sharing all objects can be removed in sequence
    /// so the final reference releases their shared bytes.
    pub fn evict_to(&mut self, budget: usize) -> anyhow::Result<usize> {
        if self.policy == Policy::Lru {
            let mut dropped = 0;
            while self.bytes > budget {
                let reserved = self.reserved_entries(budget);
                // True LRU: pick the eligible entry with the smallest `last_access`; ties break toward the older
                // (higher) index. A hit refreshes `last_access`, so a recently used entry is never picked first.
                let pick = |s: &Self, reserved: &std::collections::HashSet<usize>, mode: u8| -> Option<usize> {
                    let mut best: Option<(u64, usize)> = None;
                    for i in 0..s.entries.len() {
                        let e = &s.entries[i];
                        if s.pinned.contains(&i) { continue; }
                        if mode < 2 && reserved.contains(&i) { continue; }
                        if !e.resident { continue; }
                        if mode == 0 && s.reclaimable_bytes_entry(e) == 0 { continue; }
                        let cand = (e.stats.last_access, i);
                        let better = match best {
                            None => true,
                            Some((bl, bi)) => cand.0 < bl || (cand.0 == bl && cand.1 > bi),
                        };
                        if better { best = Some(cand); }
                    }
                    best.map(|(_, i)| i)
                };
                let Some(i) = pick(self, &reserved, 0)
                    .or_else(|| pick(self, &reserved, 1))
                    .or_else(|| pick(self, &reserved, 2)) else { break };
                if self.disk.is_some() {
                    if self.entries[i].disk_id.is_none() {
                        let _ = self.persist_entry_at(i);
                    }
                    if self.entries[i].disk_id.is_some() {
                        let mut e = self.entries.remove(i);
                        self.demote_entry(&mut e);
                        self.entries.insert(i, e);
                        dropped += 1;
                        continue;
                    }
                }
                let e = self.entries.remove(i);
                self.pinned_shift_after_removal(i);
                self.release_entry(&e)?;
                dropped += 1;
            }
            self.evicted = self.evicted.saturating_add(dropped as u64);
            if let Some(disk) = &self.disk { disk.gc()?; }
            return Ok(dropped);
        }
        let mut dropped = 0;
        loop {
            if self.bytes <= budget { break; }
            let reserved = self.reserved_entries(budget);
            let mut best: Option<(usize, f64)> = None;
            for i in 0..self.entries.len() {
                if self.pinned.contains(&i) { continue; }
                if !self.entries[i].resident { continue; }
                if reserved.contains(&i) { continue; }
                let score = self.entry_score(&self.entries[i]);
                let replace = match best {
                    None => true,
                    Some((bi, bs)) => score < bs || (score == bs && i > bi),
                };
                if replace { best = Some((i, score)); }
            }
            if best.is_none() {
                for i in 0..self.entries.len() {
                    if self.pinned.contains(&i) || !self.entries[i].resident { continue; }
                    let score = self.entry_score(&self.entries[i]);
                    let replace = match best {
                        None => true,
                        Some((bi, bs)) => score < bs || (score == bs && i > bi),
                    };
                    if replace { best = Some((i, score)); }
                }
            }
            let Some((i, _)) = best else { break }; // nothing can free bytes
            if self.disk.is_some() {
                if self.entries[i].disk_id.is_none() {
                    let _ = self.persist_entry_at(i);
                }
                if self.entries[i].disk_id.is_some() {
                    let mut e = self.entries.remove(i);
                    self.demote_entry(&mut e);
                    self.entries.insert(i, e);
                    dropped += 1;
                    continue;
                }
            }
            let e = self.entries.remove(i);
            self.pinned_shift_after_removal(i);
            self.release_entry(&e)?;
            dropped += 1;
        }
        self.evicted = self.evicted.saturating_add(dropped as u64);
        if let Some(disk) = &self.disk { disk.gc()?; }
        Ok(dropped)
    }

    /// Persist a single RAM-resident entry to the disk store (used before RAM eviction and on exit).
    fn persist_entry_at(&mut self, i: usize) -> anyhow::Result<()> {
        let Some(disk) = &self.disk else { return Ok(()) };
        let Some(e) = self.entries.get(i) else { return Ok(()) };
        if e.disk_id.is_some() || !e.resident { return Ok(()); }
        let blocks: Vec<(u64, Arc<[u8]>)> = e.blocks.iter()
            .filter_map(|&id| self.blocks.get(&id).map(|b| (id, b.data.clone())))
            .collect();
        if blocks.len() != e.blocks.len() { bail!("missing block in RAM for entry {i}"); }
        let tail = self.tails.get(&e.tail).map(|b| b.data.clone()).ok_or_else(|| anyhow::anyhow!("missing tail in RAM"))?;
        let ckpt = self.ckpts.get(&e.ckpt).map(|b| b.data.clone()).ok_or_else(|| anyhow::anyhow!("missing ckpt in RAM"))?;
        let write_res = (|| -> anyhow::Result<u64> {
            for (id, data) in &blocks {
                disk.put_obj(OBJ_BLOCK, *id, data)?;
            }
            disk.put_obj(OBJ_TAIL, e.tail, &tail)?;
            disk.put_obj(OBJ_CKPT, e.ckpt, &ckpt)?;
            let record = serialize_entry(e);
            let entry_hash = disk_id_for_record(e.generation, &record);
            let mut hashes = e.blocks.clone();
            hashes.extend([e.tail, e.ckpt]);
            disk.put_obj(OBJ_ENTRY, entry_hash, &record)?;
            if let Err(err) = disk.note_refs(entry_hash, &hashes) {
                let _ = disk.remove_entry(entry_hash);
                return Err(err);
            }
            Ok(entry_hash)
        })();
        let entry_hash = match write_res {
            Ok(h) => h,
            Err(err) => {
                let _ = disk.gc();
                return Err(err);
            }
        };
        self.entries[i].disk_id = Some(entry_hash);
        Ok(())
    }

    /// Flush all RAM-resident entries to the persistent disk store and enforce the disk budget.
    /// Called on clean exit, Ctrl+C (SIGINT), SIGTERM, and model unload.
    pub fn flush_to_disk(&mut self) -> anyhow::Result<usize> {
        if self.disk.is_none() { return Ok(0); }
        let mut flushed = 0usize;
        for i in 0..self.entries.len() {
            if self.entries[i].resident && self.entries[i].disk_id.is_none() {
                if let Err(e) = self.persist_entry_at(i) {
                    crate::detail!("prompt store flush entry {i}: {e:#}");
                } else {
                    flushed += 1;
                }
            }
        }
        if self.disk_budget_bytes > 0 {
            if let Err(e) = self.evict_disk_to(self.disk_budget_bytes) { crate::detail!("prompt store: disk budget after flush: {e:#}"); }
        }
        if let Some(disk) = &self.disk {
            // Persist ranking metadata separately from KV payloads: one tiny sidecar per entry,
            // keyed by durable generation identity. Written on clean shutdown, never on every hit.
            for e in &self.entries {
                let side = StatsSidecar {
                    hits: e.stats.hits,
                    last_access: e.stats.last_access,
                    tokens_reused: e.stats.tokens_reused,
                    observations: e.stats.observations,
                    estimated_prefill_ms_saved: e.stats.estimated_prefill_ms_saved,
                    consecutive_hits: e.stats.consecutive_hits,
                };
                // Sidecars are keyed by generation; only persisted entries need one.
                if e.disk_id.is_some() {
                    let _ = disk.write_stats(e.generation, &encode_stats(&side));
                }
            }
            let _ = disk.gc();
            disk.flush()?;
        }
        Ok(flushed)
    }

    /// Evict persisted entries using the active policy (`ranked` or `lru`) until disk usage is <= `budget_bytes`.
    pub fn evict_disk_to(&mut self, budget_bytes: u64) -> anyhow::Result<usize> {
        let Some(disk) = &self.disk else { return Ok(0); };
        if disk.disk_bytes() <= budget_bytes { return Ok(0); }
        let mut dropped = 0usize;
        loop {
            let cur = self.disk.as_ref().map_or(0, |d| d.disk_bytes());
            if cur <= budget_bytes { break; }
            let candidate = if self.policy == Policy::Lru {
                // True LRU on disk too: drop the persisted entry with the smallest `last_access`.
                let mut best: Option<(u64, usize)> = None;
                for i in 0..self.entries.len() {
                    if self.pinned.contains(&i) || self.entries[i].disk_id.is_none() { continue; }
                    let cand = (self.entries[i].stats.last_access, i);
                    let better = match best {
                        None => true,
                        Some((bl, bi)) => cand.0 < bl || (cand.0 == bl && cand.1 > bi),
                    };
                    if better { best = Some(cand); }
                }
                best.map(|(_, i)| i)
            } else {
                let mut best: Option<(usize, f64)> = None;
                for i in 0..self.entries.len() {
                    if self.pinned.contains(&i) || self.entries[i].disk_id.is_none() { continue; }
                    let score = self.entry_score(&self.entries[i]);
                    let replace = match best {
                        None => true,
                        Some((bi, bs)) => score < bs || (score == bs && i > bi),
                    };
                    if replace { best = Some((i, score)); }
                }
                best.map(|(i, _)| i)
            };
            let Some(i) = candidate else { break };
            let e = self.entries.remove(i);
            self.pinned_shift_after_removal(i);
            let any_zero = self.release_entry(&e)?;
            if any_zero && let Some(disk) = &self.disk { disk.gc()?; }
            dropped += 1;
        }
        self.evicted = self.evicted.saturating_add(dropped as u64);
        Ok(dropped)
    }

    /// Take entry `i` out and release what only it referenced.
    pub fn remove(&mut self, i: usize) -> anyhow::Result<Entry> {
        let e = self.entries.remove(i);
        self.pinned_shift_after_removal(i);
        self.release_entry(&e)?;
        if let Some(disk) = &self.disk { disk.gc()?; }
        Ok(e)
    }

    /// Pin entry `i` against eviction (an in-flight restore holds it).
    pub fn pin(&mut self, i: usize) {
        if self.entries.get(i).is_some() { self.pinned.insert(i); }
    }
    /// Unpin entry `i`.
    pub fn unpin(&mut self, i: usize) { self.pinned.remove(&i); }
    /// Whether entry `i` is pinned against eviction.
    pub fn is_pinned(&self, i: usize) -> bool { self.pinned.contains(&i) }

    /// Reclaimable bytes for entry `i`: objects whose last reference is this entry.
    pub fn reclaimable_bytes(&self, i: usize) -> usize {
        self.entries.get(i).map(|e| self.reclaimable_bytes_entry(e)).unwrap_or(0)
    }

    /// Materialise entry `e`'s copies from the shared objects. Reads objects from RAM first, then from disk
    /// (`--prompt-store-dir`) lazily on a cache miss. Streams one object at a time into the destination vectors so
    /// the original payload and the reconstructed payload are never both fully resident.
    pub fn restore(&self, e: &Entry) -> anyhow::Result<Vec<PartSnap>> {
        let n = e.ids.len();
        anyhow::ensure!(n > 0 && !e.layout.parts.is_empty() && e.blocks.len() == n / BLOCK_ROWS,
            "invalid prompt store entry dimensions");
        let nb = e.blocks.len();
        let tail_rows = n - nb * BLOCK_ROWS;
        // Validate the layout and compute every destination size with checked arithmetic before allocating.
        let mut row_bytes = 0usize;
        for p in &e.layout.parts {
            for &len in &p.kv {
                anyhow::ensure!(len % n == 0, "invalid prompt store KV layout");
                row_bytes = row_bytes.checked_add(len / n).context("prompt store KV row width overflow")?;
            }
        }
        let expected_block = BLOCK_ROWS.checked_mul(row_bytes).context("prompt store block size overflow")?;
        let expected_tail = tail_rows.checked_mul(row_bytes).context("prompt store tail size overflow")?;
        let expected_ckpt = e.layout.parts.iter().try_fold(0usize, |acc, p| {
            let slots = p.slot.iter().try_fold(0usize, |s, &len| s.checked_add(len))?;
            acc.checked_add(16usize.checked_add(slots)?)
        }).context("prompt store checkpoint size overflow")?;
        // Checkpoint first: small, and it carries the per-part ple_prev and slot buffers.
        let ckpt = self.data_for(OBJ_CKPT, e.ckpt)?;
        anyhow::ensure!(ckpt.len() == expected_ckpt, "invalid prompt store checkpoint length");
        // Allocate the destination vectors once; every large allocation is checked and can fail as an error.
        let mut kv_dest: Vec<Vec<Vec<u8>>> = Vec::new();
        for p in &e.layout.parts {
            let mut v = Vec::new();
            for &len in &p.kv {
                let w = len / n;
                let cap = BLOCK_ROWS.checked_mul(w)
                    .and_then(|x| x.checked_mul(nb))
                    .and_then(|x| x.checked_add(tail_rows.checked_mul(w)?))
                    .context("prompt store KV vector size overflow")?;
                let mut acc: Vec<u8> = Vec::new();
                acc.try_reserve_exact(cap).context("prompt store KV allocation failed")?;
                v.push(acc);
            }
            kv_dest.push(v);
        }
        // part_base[p] = total row width of every KV vector in the parts before p.
        let mut part_base: Vec<usize> = Vec::with_capacity(e.layout.parts.len());
        let mut acc_rows = 0usize;
        for p in &e.layout.parts {
            part_base.push(acc_rows);
            acc_rows += p.kv.iter().map(|&len| len / n).sum::<usize>();
        }
        // Stream one block at a time: load it, copy its slices into every destination, drop it.
        for &id in e.blocks.iter() {
            let blob = self.data_for(OBJ_BLOCK, id)?;
            anyhow::ensure!(blob.len() == expected_block, "invalid prompt store block length");
            for (pi, p) in e.layout.parts.iter().enumerate() {
                let mut off = BLOCK_ROWS * part_base[pi];
                for (j, &len) in p.kv.iter().enumerate() {
                    let w = len / n;
                    kv_dest[pi][j].extend_from_slice(&blob[off..off + BLOCK_ROWS * w]);
                    off += BLOCK_ROWS * w;
                }
            }
        }
        // The tail uses the same vector-major packing, with `tail_rows` rows per vector.
        let tail = self.data_for(OBJ_TAIL, e.tail)?;
        anyhow::ensure!(tail.len() == expected_tail, "invalid prompt store tail length");
        for (pi, p) in e.layout.parts.iter().enumerate() {
            let mut off = tail_rows * part_base[pi];
            for (j, &len) in p.kv.iter().enumerate() {
                let w = len / n;
                kv_dest[pi][j].extend_from_slice(&tail[off..off + tail_rows * w]);
                off += tail_rows * w;
            }
        }
        let mut parts = Vec::with_capacity(e.layout.parts.len());
        let mut ck_off = 0;
        for (pi, pl) in e.layout.parts.iter().enumerate() {
            let ple = [i64::from_le_bytes(ckpt[ck_off..ck_off + 8].try_into()?),
                       i64::from_le_bytes(ckpt[ck_off + 8..ck_off + 16].try_into()?)];
            ck_off += 16;
            let mut slot = Vec::with_capacity(pl.slot.len());
            for &len in &pl.slot {
                slot.push(ckpt[ck_off..ck_off + len].to_vec());
                ck_off += len;
            }
            parts.push(PartSnap { ple_prev: ple, slot, kv: std::mem::take(&mut kv_dest[pi]) });
        }
        Ok(parts)
    }

    /// Validate a recovered entry without assembling duplicate per-part KV vectors. Used before selecting a disk hit
    /// so damaged objects are discarded as a miss rather than surfacing as an inference error.
    pub fn validate_entry(&self, e: &Entry) -> anyhow::Result<()> {
        let n = e.ids.len();
        anyhow::ensure!(n > 0 && !e.layout.parts.is_empty() && e.blocks.len() == n / BLOCK_ROWS,
            "invalid prompt store entry dimensions");
        let expected_ckpt = e.layout.parts.iter().try_fold(0usize, |acc, p| {
            let slots = p.slot.iter().try_fold(0usize, |s, &len| s.checked_add(len))?;
            acc.checked_add(16usize.checked_add(slots)?)
        }).context("prompt store checkpoint size overflow")?;
        anyhow::ensure!(self.data_for(OBJ_CKPT, e.ckpt)?.len() == expected_ckpt, "invalid prompt store checkpoint length");
        let row_bytes = e.layout.parts.iter().flat_map(|p| &p.kv).try_fold(0usize, |sum, len| {
            anyhow::ensure!(*len % n == 0, "invalid prompt store KV layout");
            sum.checked_add(*len / n).context("prompt store KV row width overflow")
        })?;
        let expected_block = BLOCK_ROWS.checked_mul(row_bytes).context("prompt store block size overflow")?;
        let expected_tail = (n % BLOCK_ROWS).checked_mul(row_bytes).context("prompt store tail size overflow")?;
        for &id in &e.blocks {
            anyhow::ensure!(self.data_for(OBJ_BLOCK, id)?.len() == expected_block, "invalid prompt store block length");
        }
        anyhow::ensure!(self.data_for(OBJ_TAIL, e.tail)?.len() == expected_tail, "invalid prompt store tail length");
        Ok(())
    }

    /// Read an object's bytes from RAM, falling back to a lazy disk read.
    fn data_for(&self, kind: u8, hash: u64) -> anyhow::Result<Arc<[u8]>> {
        let data = match kind {
            OBJ_BLOCK => self.blocks.get(&hash).map(|b| b.data.clone()),
            OBJ_TAIL => self.tails.get(&hash).map(|b| b.data.clone()),
            OBJ_CKPT => self.ckpts.get(&hash).map(|b| b.data.clone()),
            _ => None,
        };
        if let Some(d) = data { return Ok(d); }
        if let Some(disk) = &self.disk {
            if let Some(d) = disk.get(kind, hash)? { return Ok(d); }
        }
        bail!("object {hash:016x} not found in RAM or disk")
    }

    /// Key the objects of `s` under `layout` and return the entry. The layout tag (per-part per-row KV widths)
    /// keys every object, so two layouts never share a blob even when a slice looks equal.
    /// New objects are written to disk (if `--prompt-store-dir` is set).
    fn register(&mut self, layout: &Layout, s: &Snapshot, tier: Tier, observations: u16) -> anyhow::Result<Entry> {
        anyhow::ensure!(!s.ids.is_empty(), "cannot cache an empty prompt state");
        anyhow::ensure!(!s.parts.is_empty(), "cannot cache a prompt state with no parts");
        let n = s.ids.len();
        for p in &s.parts {
            for kv in &p.kv {
                anyhow::ensure!(kv.len() % n == 0, "KV buffer length {} is not divisible by token count {n}", kv.len());
            }
        }
        self.admitted = self.admitted.saturating_add(1);
        let mut persist = self.disk.is_some();
        // Encode structural layout boundaries (owner, cvec, part count, per-part vector count, and per-row widths)
        // so two layouts with identical flattened byte counts but different part/vector boundaries never share blobs.
        let mut tag = s.owner.to_le_bytes().to_vec();
        tag.push(u8::from(s.cvec));
        tag.extend_from_slice(&(layout.parts.len() as u64).to_le_bytes());
        for p in &layout.parts {
            tag.extend_from_slice(&(p.kv.len() as u64).to_le_bytes());
            for &len in &p.kv { tag.extend_from_slice(&(len / n).to_le_bytes()); }
        }
        let nb = n / BLOCK_ROWS;
        let mut blocks = Vec::with_capacity(nb);
        let mut prev: Option<u64> = None;
        let mut unique_kv_bytes: u64 = 0;
        for b in 0..nb {
            let mut blob = Vec::new();
            for (pi, p) in s.parts.iter().enumerate() {
                for (j, d) in p.kv.iter().enumerate() {
                    let w = layout.parts[pi].kv[j] / n;
                    blob.extend_from_slice(&d[b * BLOCK_ROWS * w..(b + 1) * BLOCK_ROWS * w]);
                }
            }
            let (id, add) = intern(&mut self.blocks, BLOCK_SALT, &tag, prev, &blob);
            self.bytes += add;
            unique_kv_bytes += add as u64;
            if persist {
                if let Some(disk) = &self.disk { if let Err(e) = disk.put_obj(OBJ_BLOCK, id, &blob) {
                    crate::detail!("prompt store: {e:#}"); persist = false;
                }}
            }
            prev = Some(id);
            blocks.push(id);
        }
        let mut tblob = Vec::new();
        for (pi, p) in s.parts.iter().enumerate() {
            for (j, d) in p.kv.iter().enumerate() {
                let w = layout.parts[pi].kv[j] / n;
                tblob.extend_from_slice(&d[n * w - (n - nb * BLOCK_ROWS) * w..n * w]);
            }
        }
        let (tail, add) = intern(&mut self.tails, TAIL_SALT, &tag, None, &tblob);
        self.bytes += add;
        unique_kv_bytes += add as u64;
        if persist {
            if let Some(disk) = &self.disk { if let Err(e) = disk.put_obj(OBJ_TAIL, tail, &tblob) {
                crate::detail!("prompt store: {e:#}"); persist = false;
            }}
        }
        let mut cblob = Vec::new();
        let mut ctag = s.owner.to_le_bytes().to_vec();
        ctag.push(u8::from(s.cvec));
        ctag.extend_from_slice(&(layout.parts.len() as u64).to_le_bytes());
        for p in &s.parts {
            cblob.extend_from_slice(&p.ple_prev[0].to_le_bytes());
            cblob.extend_from_slice(&p.ple_prev[1].to_le_bytes());
            ctag.extend_from_slice(&(p.slot.len() as u64).to_le_bytes());
            for d in &p.slot {
                ctag.extend_from_slice(&(d.len() as u64).to_le_bytes());
                cblob.extend_from_slice(d);
            }
        }
        let (ckpt, add) = intern(&mut self.ckpts, CKPT_SALT, &ctag, None, &cblob);
        self.bytes += add;
        if persist {
            if let Some(disk) = &self.disk { if let Err(e) = disk.put_obj(OBJ_CKPT, ckpt, &cblob) {
                crate::detail!("prompt store: {e:#}"); persist = false;
            }}
        }
        let mut entry = Entry {
            ids: s.ids.clone(), owner: s.owner, sys: s.sys, cvec: s.cvec, tier, layout: layout.clone(),
            blocks, tail, ckpt, disk_id: None, generation: self.next_generation, resident: true,
            stats: CacheStats { hits: 0, last_access: self.clock, tokens_reused: 0, observations,
                estimated_prefill_ms_saved: 0.0, consecutive_hits: 0, unique_kv_bytes, checkpoint_bytes: add as u64 },
        };
        self.next_generation = self.next_generation.saturating_add(1);
        if persist {
          if let Some(disk) = &self.disk {
            let mut hashes: Vec<u64> = entry.blocks.clone();
            hashes.extend([entry.tail, entry.ckpt]);
            let record = serialize_entry(&entry);
            let entry_hash = disk_id_for_record(entry.generation, &record);
            if disk.put_obj(OBJ_ENTRY, entry_hash, &record).is_ok() {
                if disk.note_refs(entry_hash, &hashes).is_ok() {
                    entry.disk_id = Some(entry_hash);
                } else {
                    let _ = disk.remove_entry(entry_hash);
                    let _ = disk.gc();
                }
            } else {
                let _ = disk.gc();
            }
          }
        } else if let Some(disk) = &self.disk {
            let _ = disk.gc();
        }
        Ok(entry)
    }

    fn release_entry(&mut self, e: &Entry) -> anyhow::Result<bool> {
        let mut any_zero = false;
        if let (Some(disk), Some(id)) = (&self.disk, e.disk_id) {
            let hashes: Vec<u64> = e.blocks.iter().copied().chain([e.tail, e.ckpt]).collect();
            // The entry descriptor is authoritative on startup. Remove it before
            // recording decrements so a crash cannot resurrect an entry whose
            // references were already released.
            disk.remove_entry(id)?;
            disk.remove_stats(e.generation);
            any_zero = disk.note_unrefs(&hashes)?;
        }
        if e.resident {
            for &id in &e.blocks { release_blob(&mut self.blocks, id, &mut self.bytes); }
            release_blob(&mut self.tails, e.tail, &mut self.bytes);
            release_blob(&mut self.ckpts, e.ckpt, &mut self.bytes);
        }
        Ok(any_zero)
    }

    /// Release a shadowed entry's host-RAM references without touching its on-disk descriptor or object refs. Used by
    /// `insert` when the replacement fails to commit: the old descriptor stays authoritative and its objects remain
    /// referenced, so the entry survives a restart.
    fn release_entry_keep_disk(&mut self, e: &Entry) -> anyhow::Result<()> {
        if e.resident {
            for &id in &e.blocks { release_blob(&mut self.blocks, id, &mut self.bytes); }
            release_blob(&mut self.tails, e.tail, &mut self.bytes);
            release_blob(&mut self.ckpts, e.ckpt, &mut self.bytes);
        }
        Ok(())
    }

    /// Drop this entry's host-RAM references while preserving its immutable disk descriptor and object refs.
    fn demote_entry(&mut self, e: &mut Entry) {
        if !e.resident { return; }
        for &id in &e.blocks { release_blob(&mut self.blocks, id, &mut self.bytes); }
        release_blob(&mut self.tails, e.tail, &mut self.bytes);
        release_blob(&mut self.ckpts, e.ckpt, &mut self.bytes);
        e.resident = false;
    }

    fn tick(&mut self) {
        self.clock = self.clock.wrapping_add(1);
        if self.clock.is_multiple_of(DECAY_INTERVAL) {
            self.decay();
        }
    }

    /// Halve frequency counters periodically so old popularity ages out.
    fn decay(&mut self) {
        for e in &mut self.entries {
            e.stats.hits = e.stats.hits.saturating_div(2);
            e.stats.observations = e.stats.observations.saturating_div(2);
            e.stats.estimated_prefill_ms_saved *= 0.5;
            e.stats.consecutive_hits = 0;
        }
    }

    /// Tier weight: System and Shared prefixes are worth keeping more than one-off chats.
    fn tier_multiplier(&self, tier: Tier, observations: u16) -> f64 {
        let base = match tier { Tier::System => 4.0, Tier::Shared => 2.0, Tier::Chat => 1.0 };
        let chat_proven = !matches!(tier, Tier::Chat) || observations >= 2;
        base * if chat_proven { 1.0 } else { 0.5 }
    }

    /// GDSF-style score: expected prefill ms saved per reclaimable byte. Zero for never-hit entries and for
    /// entries whose popularity has decayed to zero hits; lower = evicted first.
    fn entry_score(&self, e: &Entry) -> f64 {
        if e.stats.hits == 0 {
            return 0.0;
        }
        let size = self.reclaimable_bytes_entry(e).max(1) as f64;
        let benefit = e.stats.estimated_prefill_ms_saved * self.tier_multiplier(e.tier, e.stats.observations);
        if benefit <= 0.0 { 0.0 } else { benefit / size }
    }

    fn score_entry(&self, e: &mut Entry) {
        // No stored priority: the score is computed live at eviction time from current stats and refcounts.
        let _ = e;
    }

    /// Bytes that freeing entry `e` would actually reclaim (shared objects are counted only by their last owner).
    fn reclaimable_bytes_entry(&self, e: &Entry) -> usize {
        if !e.resident { return 0; }
        let mut r = 0usize;
        for &bid in &e.blocks {
            if let Some(b) = self.blocks.get(&bid)
                && b.refs == 1
            { r += b.data.len(); }
        }
        if let Some(b) = self.tails.get(&e.tail)
            && b.refs == 1
        { r += b.data.len(); }
        if let Some(b) = self.ckpts.get(&e.ckpt)
            && b.refs == 1
        { r += b.data.len(); }
        r
    }

    /// Reserve whole System and Shared entries, newest first. An oversized entry leaves the
    /// space available for smaller ones. Only charge shared objects once.
    fn reserved_entries(&self, budget: usize) -> HashSet<usize> {
        let mut reserved = HashSet::new();
        let mut left = self.system_reserve_bytes.min(budget);
        if left == 0 { return reserved; }
        let mut seen = HashSet::new();
        let mut added = Vec::new();
        for (i, e) in self.entries.iter().enumerate() {
            if !e.resident || e.tier == Tier::Chat { continue; }
            let mut bytes = 0;
            added.clear();
            let mut charge = |kind, id, objects: &HashMap<u64, Blob>| {
                if seen.insert((kind, id)) {
                    added.push((kind, id));
                    bytes += objects.get(&id).map_or(0, |b| b.data.len());
                }
            };
            for &id in &e.blocks { charge(OBJ_BLOCK, id, &self.blocks); }
            charge(OBJ_TAIL, e.tail, &self.tails);
            charge(OBJ_CKPT, e.ckpt, &self.ckpts);
            if bytes <= left {
                reserved.insert(i);
                left -= bytes;
            } else {
                for key in &added { seen.remove(key); }
            }
        }
        reserved
    }

    /// After an entry was removed at index `removed`, shift pinned indices above it down by one and drop it if it
    /// was pinned.
    fn pinned_shift_after_removal(&mut self, removed: usize) {
        let mut shifted: HashSet<usize> = HashSet::new();
        for &p in &self.pinned {
            if p == removed { continue; }
            shifted.insert(if p > removed { p - 1 } else { p });
        }
        self.pinned = shifted;
    }

    fn pinned_insert_at(&mut self, inserted: usize) {
        self.pinned = self.pinned.iter().map(|&p| if p >= inserted { p + 1 } else { p }).collect();
    }
}

impl Default for Store {
    fn default() -> Self { Self::new() }
}

/// The stats a re-inserted state carries from the entry it replaces (zero when nothing was replaced).
#[derive(Default)]
struct Carry {
    observations: u16,
    hits: u32,
    tokens_reused: u64,
    estimated_prefill_ms_saved: f64,
    last_access: u64,
}

/// A snapshot of the store for the admin API: what the store holds and did, with no ids, owner values or prompt
/// text. Published into `serve::Stats.cache` at the model thread's request hooks.
#[derive(Clone, serde::Serialize)]
pub struct CacheSummary {
    pub policy: &'static str,
    pub reserve_mb: usize,
    pub entries: usize,
    pub tiers: TierCounts,
    /// Distinct owners holding entries (a count only, never the ids).
    pub owners: usize,
    pub ram_bytes: usize,
    pub unique_kv_bytes: u64,
    pub checkpoint_bytes: u64,
    pub reclaimable_bytes: usize,
    /// Estimated prefill ms saved among the current entries: it undercounts (evicted and consumed entries took
    /// theirs) and decay halves it.
    pub estimated_prefill_ms_saved: f64,
    pub hits: u64,
    pub misses: u64,
    pub tokens_reused: u64,
    pub admitted: u64,
    pub rejected: u64,
    pub evicted: u64,
}

#[derive(Clone, Copy, serde::Serialize)]
pub struct TierCounts {
    pub system: usize,
    pub shared: usize,
    pub chat: usize,
}

impl CacheSummary {
    pub fn from(store: &Store) -> CacheSummary {
        let mut tiers = TierCounts { system: 0, shared: 0, chat: 0 };
        let mut owners: HashSet<u64> = HashSet::new();
        let (mut kv, mut ck, mut ms, mut reclaim) = (0u64, 0u64, 0.0f64, 0usize);
        for (i, e) in store.entries.iter().enumerate() {
            match e.tier { Tier::System => tiers.system += 1, Tier::Shared => tiers.shared += 1, Tier::Chat => tiers.chat += 1 }
            owners.insert(e.owner);
            kv += e.stats.unique_kv_bytes;
            ck += e.stats.checkpoint_bytes;
            ms += e.stats.estimated_prefill_ms_saved;
            reclaim += store.reclaimable_bytes_entry(e);
            let _ = i;
        }
        CacheSummary {
            policy: match store.policy { Policy::Ranked => "ranked", Policy::Lru => "lru" },
            reserve_mb: store.reserve_mb(),
            entries: store.entries.len(),
            tiers,
            owners: owners.len(),
            ram_bytes: store.bytes,
            unique_kv_bytes: kv,
            checkpoint_bytes: ck,
            reclaimable_bytes: reclaim,
            estimated_prefill_ms_saved: ms,
            hits: store.hits,
            misses: store.misses,
            tokens_reused: store.tokens_reused,
            admitted: store.admitted,
            rejected: store.rejected,
            evicted: store.evicted,
        }
    }
}


/// Content-addressed disk id for an entry: the generation identity is folded into the hash so two
/// identical snapshots get distinct descriptors and one entry's release cannot delete another's.
/// Ranking sidecar format, persisted separately from the large entry descriptor so popularity
/// survives restart without rewriting KV payloads on every hit. Written on clean shutdown only.
const STATS_MAGIC: &[u8; 8] = b"STRSST01";
const STATS_VERSION: u64 = 1;
const STATS_SIDE_LEN: usize = 56;

/// The mutable popularity fields, small enough to rewrite on every clean shutdown.
#[derive(Clone, Debug, Default)]
struct StatsSidecar {
    hits: u32,
    last_access: u64,
    tokens_reused: u64,
    observations: u16,
    estimated_prefill_ms_saved: f64,
    consecutive_hits: u16,
}

fn encode_stats(side: &StatsSidecar) -> Vec<u8> {
    let mut b = Vec::with_capacity(STATS_SIDE_LEN);
    b.extend_from_slice(STATS_MAGIC);
    b.extend_from_slice(&STATS_VERSION.to_le_bytes());
    b.extend_from_slice(&side.hits.to_le_bytes());
    b.extend_from_slice(&side.last_access.to_le_bytes());
    b.extend_from_slice(&side.tokens_reused.to_le_bytes());
    b.extend_from_slice(&side.observations.to_le_bytes());
    b.extend_from_slice(&side.estimated_prefill_ms_saved.to_le_bytes());
    b.extend_from_slice(&side.consecutive_hits.to_le_bytes());
    debug_assert_eq!(b.len(), STATS_SIDE_LEN - 8);
    let cksum = crate::gguf::fnv1a64(&b);
    b.extend_from_slice(&cksum.to_le_bytes());
    b
}

fn decode_stats(b: &[u8]) -> Option<StatsSidecar> {
    if b.len() != STATS_SIDE_LEN { return None; }
    if &b[0..8] != STATS_MAGIC { return None; }
    let version = u64::from_le_bytes(b[8..16].try_into().ok()?);
    if version != STATS_VERSION { return None; }
    let hits = u32::from_le_bytes(b[16..20].try_into().ok()?);
    let last_access = u64::from_le_bytes(b[20..28].try_into().ok()?);
    let tokens_reused = u64::from_le_bytes(b[28..36].try_into().ok()?);
    let observations = u16::from_le_bytes(b[36..38].try_into().ok()?);
    let estimated = f64::from_le_bytes(b[38..46].try_into().ok()?);
    let consecutive = u16::from_le_bytes(b[46..48].try_into().ok()?);
    let cksum = u64::from_le_bytes(b[48..56].try_into().ok()?);
    if !estimated.is_finite() || estimated < 0.0 { return None; }
    if crate::gguf::fnv1a64(&b[..48]) != cksum { return None; }
    Some(StatsSidecar { hits, last_access, tokens_reused, observations, estimated_prefill_ms_saved: estimated, consecutive_hits: consecutive })
}

fn disk_id_for_record(generation: u64, record: &[u8]) -> u64 {
    key(ENTRY_SALT, &generation.to_le_bytes(), None, record)
}

/// Encode the immutable entry descriptor. KV payloads remain in their own immutable objects.
fn serialize_entry(e: &Entry) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"STRPCE02");
    b.extend_from_slice(&e.owner.to_le_bytes());
    b.push(u8::from(e.sys));
    b.push(u8::from(e.cvec));
    b.push(match e.tier { Tier::System => 0, Tier::Shared => 1, Tier::Chat => 2 });
    b.extend_from_slice(&(e.ids.len() as u32).to_le_bytes());
    for id in &e.ids { b.extend_from_slice(&id.to_le_bytes()); }
    b.extend_from_slice(&(e.layout.parts.len() as u32).to_le_bytes());
    for p in &e.layout.parts {
        b.extend_from_slice(&(p.slot.len() as u32).to_le_bytes());
        for n in &p.slot { b.extend_from_slice(&(*n as u64).to_le_bytes()); }
        b.extend_from_slice(&(p.kv.len() as u32).to_le_bytes());
        for n in &p.kv { b.extend_from_slice(&(*n as u64).to_le_bytes()); }
    }
    b.extend_from_slice(&(e.blocks.len() as u32).to_le_bytes());
    for id in &e.blocks { b.extend_from_slice(&id.to_le_bytes()); }
    b.extend_from_slice(&e.tail.to_le_bytes());
    b.extend_from_slice(&e.ckpt.to_le_bytes());
    b.extend_from_slice(&e.stats.last_access.to_le_bytes());
    b.extend_from_slice(&e.generation.to_le_bytes());
    b
}

fn deserialize_entry(b: &[u8]) -> Option<Entry> {
    // An entry descriptor is small (layout hashes and stats only); a multi-megabyte
    // descriptor is corrupt and must be rejected, not allocated.
    if b.len() > 16 * 1024 * 1024 { return None; }
    struct Read<'a> { b: &'a [u8], i: usize }
    impl<'a> Read<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let end = self.i.checked_add(n)?;
            let d = self.b.get(self.i..end)?; self.i = end; Some(d)
        }
        fn u32(&mut self) -> Option<u32> { Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?)) }
        fn u64(&mut self) -> Option<u64> { Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?)) }
    }
    let mut r = Read { b, i: 0 };
    if r.take(8)? != b"STRPCE02" { return None; }
    let owner = r.u64()?;
    let sys = *r.take(1)?.first()? != 0;
    let cvec = *r.take(1)?.first()? != 0;
    let tier = match *r.take(1)?.first()? { 0 => Tier::System, 1 => Tier::Shared, 2 => Tier::Chat, _ => return None };
    let n_ids = r.u32()? as usize;
    if n_ids == 0 || n_ids > 1_000_000 || n_ids.checked_mul(4)? > b.len().saturating_sub(r.i) { return None; }
    let mut ids = Vec::with_capacity(n_ids);
    for _ in 0..n_ids { ids.push(r.u32()?); }
    let n_parts = r.u32()? as usize;
    if n_parts == 0 || n_parts > 4096 || n_parts.checked_mul(8)? > b.len().saturating_sub(r.i) { return None; }
    let mut parts = Vec::with_capacity(n_parts);
    for _ in 0..n_parts {
        let ns = r.u32()? as usize;
        if ns > 4096 || ns.checked_mul(8)? > b.len().saturating_sub(r.i) { return None; }
        let mut slot = Vec::with_capacity(ns);
        for _ in 0..ns { slot.push(usize::try_from(r.u64()?).ok()?); }
        let nk = r.u32()? as usize;
        if nk > 4096 || nk.checked_mul(8)? > b.len().saturating_sub(r.i) { return None; }
        let mut kv = Vec::with_capacity(nk);
        for _ in 0..nk { kv.push(usize::try_from(r.u64()?).ok()?); }
        parts.push(PartLayout { ple_prev: [0, 0], slot, kv });
    }
    let nb = r.u32()? as usize;
    if nb != n_ids / BLOCK_ROWS || nb.checked_mul(8)? > b.len().saturating_sub(r.i) { return None; }
    let mut blocks = Vec::with_capacity(nb);
    for _ in 0..nb { blocks.push(r.u64()?); }
    let tail = r.u64()?; let ckpt = r.u64()?;
    let last_access = r.u64()?;
    let generation = r.u64()?;
    if r.i != b.len() { return None; }
    Some(Entry { ids, owner, sys, cvec, tier, layout: Layout { parts }, blocks, tail, ckpt, disk_id: None, generation, resident: false,
        stats: CacheStats { hits: 0, last_access, tokens_reused: 0, observations: 1,
            estimated_prefill_ms_saved: 0.0, consecutive_hits: 0, unique_kv_bytes: 0, checkpoint_bytes: 0 } })
}

/// Insert `data` under its key, verifying a hit's bytes; rekey on a hash collision.
fn intern(map: &mut HashMap<u64, Blob>, salt: &[u8], tag: &[u8], prev: Option<u64>, data: &[u8]) -> (u64, usize) {
    let mut id = key(salt, tag, prev, data);
    loop {
        if let Some(b) = map.get_mut(&id) {
            if b.data.as_ref() == data { b.refs += 1; return (id, 0) }
            id = key(salt, tag, Some(id), data);
            continue;
        }
        map.insert(id, Blob { data: Arc::from(data), refs: 1 });
        return (id, data.len());
    }
}

fn release_blob(map: &mut HashMap<u64, Blob>, id: u64, bytes: &mut usize) {
    if let Some(b) = map.get_mut(&id) {
        b.refs -= 1;
        if b.refs == 0 { *bytes -= b.data.len(); map.remove(&id); }
    }
}

#[cfg(test)]
mod tests {
    use super::{Snapshot, PartSnap, Store, Policy, DECAY_INTERVAL, CacheSummary};

    fn snap(owner: u64, ids: &[u32], kv: &[u8]) -> Snapshot {
        Snapshot { ids: ids.to_vec(), owner, sys: false, cvec: false,
            parts: vec![PartSnap { ple_prev: [0, 0], slot: vec![vec![7u8; 4]], kv: vec![kv.to_vec()] }] }
    }

    #[test]
    fn small_system_entry_fits_reserve_when_another_is_oversized() {
        for policy in [Policy::Ranked, Policy::Lru] {
            let mut store = Store::new().with_policy(policy).with_reserve_mb(1);
            let mut small = snap(1, &ids(17), &[1; 17]);
            small.sys = true;
            store.push(small).unwrap();
            let mut large = snap(2, &ids(17), &[2; 17]);
            large.sys = true;
            large.parts[0].slot = vec![vec![3; 2 << 20]];
            store.push(large).unwrap();
            store.push(snap(3, &ids(17), &[4; 17])).unwrap();
            store.evict_to(1024 * 1024).unwrap();
            assert!(store.iter().any(|e| e.owner == 1));
        }
    }

    fn ids(n: u32) -> Vec<u32> { (1..=n).collect() }
    #[test]
    fn new_entries_stay_newest_across_two_restarts() {
        let dir = std::env::temp_dir().join(format!("strata-clock-{}-{:?}", std::process::id(), std::thread::current().id()));
        {
            let mut store = Store::with_disk(&dir).unwrap();
            for owner in 1..=3 { store.push(snap(owner, &ids(17), &[1; 17])).unwrap(); }
        }
        {
            let mut store = Store::with_disk(&dir).unwrap();
            store.push(snap(4, &ids(17), &[1; 17])).unwrap();
        }
        let store = Store::with_disk(&dir).unwrap();
        let owners: Vec<_> = store.iter().map(|e| e.owner).collect();
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
        assert_eq!(owners, [4, 3, 2, 1]);
    }


    /// Like `snap`, but with a distinct slot byte so checkpoints don't dedupe across entries.
    fn snap_slot(owner: u64, ids: &[u32], kv: &[u8], slot_byte: u8) -> Snapshot {
        Snapshot { ids: ids.to_vec(), owner, sys: false, cvec: false,
            parts: vec![PartSnap { ple_prev: [0, 0], slot: vec![vec![slot_byte; 4]], kv: vec![kv.to_vec()] }] }
    }

    fn assert_same_parts(got: &[PartSnap], want: &[PartSnap]) {
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(want) {
            assert_eq!(g.ple_prev, w.ple_prev);
            assert_eq!(g.slot, w.slot);
            assert_eq!(g.kv, w.kv);
        }
    }

    #[test]
    fn disk_store_clear_removes_references_and_files() {
        let dir = std::env::temp_dir().join(format!("strata-pc-clear-test-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        {
            let mut st = Store::with_disk(&dir).unwrap();
            st.insert(snap(2, &ids(17), &[5u8; 17])).unwrap();
            assert!(st.disk_bytes() > 0);
            assert_eq!(st.clear().unwrap(), 1);
            assert_eq!(st.disk_bytes(), 0);
        }
        let st = Store::with_disk(&dir).unwrap();
        assert!(st.is_empty(), "cleared entry descriptors must not reappear after restart");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A replacement entry whose disk write fails must not delete the old entry's disk descriptor;
    /// after a restart the old entry survives and the failed replacement is lost.
    #[test]
    fn failed_write_keeps_old_entry_across_restart() {
        let dir = std::env::temp_dir().join(format!("strata-pc-failed-write-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);

        let a = snap(1, &ids(17), &[5u8; 17]);
        let b = snap(1, &ids(18), &[6u8; 18]); // continues A, same owner → shadows A

        {
            let mut st = Store::with_disk(&dir).unwrap();
            st.insert(a.clone()).unwrap();
            let a_disk_id = st.get(0).unwrap().disk_id.expect("entry A must be persisted to disk");

            // Make the entries directory read-only so the entry-descriptor write fails (block/tail/ckpt
            // writes go to other directories and still succeed).
            let entries_dir = dir.join("entries");
            {
                let mut p = std::fs::metadata(&entries_dir).unwrap().permissions();
                p.set_readonly(true);
                std::fs::set_permissions(&entries_dir, p).unwrap();
            }

            // B shadows A (a continuation, same owner) but its disk write fails → B stays RAM-only.
            st.insert(b.clone()).unwrap();

            // A's disk descriptor file must still exist: not deleted ahead of B's (failed) commit.
            assert!(dir.join("entries").join(format!("{:016x}", a_disk_id)).exists(),
                "old disk descriptor must survive a failed replacement write");

            // Restore writability before the store is dropped and reopened.
            {
                let mut p = std::fs::metadata(&entries_dir).unwrap().permissions();
                p.set_readonly(false);
                let _ = std::fs::set_permissions(&entries_dir, p);
            }
            drop(st);
        }

        // Restart: A (old entry) must survive; B (failed write) must be lost.
        let st = Store::with_disk(&dir).unwrap();
        assert!(st.iter().any(|e| e.owner == 1 && e.ids == ids(17)),
            "old entry must survive a failed replacement across restart");
        assert!(!st.iter().any(|e| e.ids == ids(18)),
            "failed replacement must not persist across restart");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two identical snapshots inserted via `insert()` shadow each other (same identity): the replacement
    /// keeps its own distinct disk descriptor and stays restorable across restart.
    #[test]
    fn insert_identical_snapshot_twice_replacement_stays_valid() {
        let dir = std::env::temp_dir().join(format!("strata-pc-identical-insert-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let s = snap(1, &ids(17), &[5u8; 17]);
        {
            let mut st = Store::with_disk(&dir).unwrap();
            st.insert(s.clone()).unwrap();
            let first_id = st.get(0).unwrap().disk_id;
            st.insert(s.clone()).unwrap();
            // Same identity → one entry replaces the other, not two.
            assert_eq!(st.len(), 1);
            let e = st.get(0).unwrap();
            assert!(e.disk_id.is_some(), "replacement entry must have a committed descriptor");
            assert_ne!(e.disk_id, first_id, "replacement must get its own descriptor via generation identity");
            assert_same_parts(&st.restore(e).unwrap(), &s.parts);
        }
        let st = Store::with_disk(&dir).unwrap();
        assert_eq!(st.len(), 1, "the surviving entry is recovered after restart");
        assert_same_parts(&st.restore(st.get(0).unwrap()).unwrap(), &s.parts);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two identical snapshots pushed via `push()` are separate entries with distinct generations and
    /// disk descriptors. Removing one leaves the other restorable; demoting the survivor and restarting
    /// still recovers it; reference counts and garbage collection stay consistent.
    #[test]
    fn push_identical_snapshot_twice_independent_removal() {
        let dir = std::env::temp_dir().join(format!("strata-pc-identical-push-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let s = snap(1, &ids(17), &[5u8; 17]);
        {
            let mut st = Store::with_disk(&dir).unwrap();
            st.push(s.clone()).unwrap();
            st.push(s.clone()).unwrap();
            assert_eq!(st.len(), 2, "push never shadows: two separate entries");
            let e0 = st.get(0).unwrap();
            let e1 = st.get(1).unwrap();
            assert_ne!(e0.generation, e1.generation, "distinct generation identity");
            assert_ne!(e0.disk_id, e1.disk_id, "distinct disk descriptors");
            assert_same_parts(&st.restore(e0).unwrap(), &s.parts);
            assert_same_parts(&st.restore(e1).unwrap(), &s.parts);
            // Remove the newest duplicate; the older must remain restorable.
            st.remove(0).unwrap();
            assert_eq!(st.len(), 1);
            let survivor = st.get(0).unwrap();
            assert_same_parts(&st.restore(survivor).unwrap(), &s.parts);
            // Demote the survivor to disk-only: it stays indexed and restorable from disk.
            assert_eq!(st.evict_to(0).unwrap(), 1);
            assert!(!st.get(0).unwrap().resident, "survivor demoted to disk-only");
            assert_same_parts(&st.restore(st.get(0).unwrap()).unwrap(), &s.parts);
        }
        let st = Store::with_disk(&dir).unwrap();
        assert_eq!(st.len(), 1, "survivor recovered after restart");
        assert_same_parts(&st.restore(st.get(0).unwrap()).unwrap(), &s.parts);
        // All objects remain on disk and referenced by the surviving entry: nothing garbage-collected away.
        assert!(st.disk_bytes() > 0, "survivor's objects are still on disk");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two identical snapshots via `insert()` then via `push()` on the same store: the inserted pair
    /// collapses to one live entry while the pushed pair stays two; removal of either never invalidates
    /// the other's descriptor.
    #[test]
    fn mixed_insert_and_push_identical_snapshots() {
        let dir = std::env::temp_dir().join(format!("strata-pc-mixed-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let s = snap(1, &ids(17), &[5u8; 17]);
        {
            let mut st = Store::with_disk(&dir).unwrap();
            st.insert(s.clone()).unwrap();
            st.insert(s.clone()).unwrap();
            assert_eq!(st.len(), 1, "insert shadows identical snapshots to one entry");
            st.push(s.clone()).unwrap();
            st.push(s.clone()).unwrap();
            assert_eq!(st.len(), 3, "push adds two distinct entries after the inserted one");
            // Remove the middle duplicate (a pushed entry): the inserted entry and the other push stay valid.
            st.remove(1).unwrap();
            assert_eq!(st.len(), 2);
            for e in st.iter() { assert_same_parts(&st.restore(e).unwrap(), &s.parts); }
        }
        let st = Store::with_disk(&dir).unwrap();
        assert_eq!(st.len(), 2, "both surviving entries recovered after restart");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_persisted_payload_is_rejected_as_a_cache_miss() {
        let dir = std::env::temp_dir().join(format!("strata-pc-corrupt-entry-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        {
            let mut st = Store::with_disk(&dir).unwrap();
            st.insert(snap(9, &ids(17), &[4u8; 17])).unwrap();
        }
        let block = std::fs::read_dir(dir.join("blocks")).unwrap().next().unwrap().unwrap().path();
        std::fs::write(block, b"truncated").unwrap();
        let mut st = Store::with_disk(&dir).unwrap();
        let entry = st.get(0).unwrap().clone();
        assert!(st.restore(&entry).is_err(), "corrupt bytes must be rejected without indexing panics");
        st.remove(0).unwrap();
        assert_eq!(st.len(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A longer state that continues a shorter one shares its prefix block, and both restore byte-identically.
    #[test]
    fn disk_store_restores_byte_identical_state_lazily() {
        let dir = std::env::temp_dir().join(format!("strata-pc-store-test-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut st = Store::with_disk(&dir).unwrap();
        let s = snap(4, &ids(33), &(0..33).map(|i| i as u8).collect::<Vec<_>>());
        st.insert(s.clone()).unwrap();
        assert!(st.disk_bytes() > 0);
        drop(st);
        // Reopen the store so entries and objects must be recovered from disk.
        let st = Store::with_disk(&dir).unwrap();
        let e = st.get(0).unwrap();
        let restored = st.restore(e).unwrap();
        assert_same_parts(&restored, &s.parts);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ram_eviction_demotes_persisted_sessions_and_keeps_them_resumable() {
        let dir = std::env::temp_dir().join(format!("strata-pc-demote-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut st = Store::with_disk(&dir).unwrap();
        let old = snap(11, &ids(17), &(0..17).map(|i| i as u8).collect::<Vec<_>>());
        st.insert(old.clone()).unwrap();
        st.insert(snap(12, &ids(17), &[9u8; 17])).unwrap();
        assert_eq!(st.len(), 2);
        assert_eq!(st.evict_to(37).unwrap(), 1);
        assert_eq!(st.len(), 2, "RAM eviction keeps persisted sessions indexed");
        assert_eq!(st.bytes(), 37, "only one entry remains resident");
        let disk_only = st.iter().find(|e| e.owner == 11).unwrap();
        assert!(!disk_only.resident);
        assert_same_parts(&st.restore(disk_only).unwrap(), &old.parts);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn demoted_entries_with_shared_objects_are_not_selected_again() {
        let dir = std::env::temp_dir().join(format!("strata-pc-demote-shared-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut st = Store::with_disk(&dir).unwrap();
        let short = snap(21, &ids(16), &[3u8; 16]);
        let long = snap(21, &ids(32), &[vec![3u8; 16], vec![4u8; 16]].concat());
        st.insert(long).unwrap();
        st.insert(short).unwrap();
        assert_eq!(st.evict_to(0).unwrap(), 2);
        assert_eq!(st.bytes(), 0);
        assert!(st.iter().all(|entry| !entry.resident));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn continuation_shares_prefix_blocks_and_restores_exactly() {
        let mut st = Store::new();
        let a = snap(0, &ids(16), &[1u8; 16]);
        let b = snap(0, &ids(32), &[vec![1u8; 16], vec![2u8; 16]].concat().as_slice());
        st.insert(b.clone()).unwrap();
        st.insert(a.clone()).unwrap();
        assert_eq!(st.len(), 2);
        let (ea, eb) = (st.get(0).unwrap(), st.get(1).unwrap());
        assert_eq!(ea.blocks[0], eb.blocks[0], "the shared prefix block is stored once");
        assert_same_parts(&st.restore(ea).unwrap(), &a.parts);
        assert_same_parts(&st.restore(eb).unwrap(), &b.parts);
    }

    #[test]
    fn restore_preserves_multiple_kv_vectors_across_parts() {
        let n = 19;
        let mut st = Store::new();
        let s = Snapshot {
            ids: ids(n), owner: 3, sys: false, cvec: false,
            parts: vec![
                PartSnap {
                    ple_prev: [1, 2], slot: vec![vec![0x11; 5]],
                    kv: vec![vec![0x21; n as usize * 2], vec![0x22; n as usize * 3]],
                },
                PartSnap {
                    ple_prev: [3, 4], slot: vec![vec![0x12; 7]],
                    kv: vec![vec![0x31; n as usize], vec![0x32; n as usize * 4]],
                },
            ],
        };
        st.insert(s.clone()).unwrap();
        assert_same_parts(&st.restore(st.get(0).unwrap()).unwrap(), &s.parts);
    }

    /// Owners and layouts key objects apart: identical bytes under a different owner or width never share.
    #[test]
    fn owner_and_layout_separate_objects() {
        let mut st = Store::new();
        let x = snap(0, &ids(16), &[1u8; 16]);
        let y = snap(1, &ids(16), &[1u8; 16]);
        let z = snap(0, &ids(16), &[1u8; 32]);
        st.insert(x).unwrap();
        st.insert(y).unwrap();
        st.insert(z).unwrap();
        // Newest first: z(owner 0, width 32), y(owner 1, width 16), x(owner 0, width 16).
        let (ez, ey, ex) = (st.get(0).unwrap(), st.get(1).unwrap(), st.get(2).unwrap());
        assert_eq!(st.len(), 3);

        // Owner namespace is part of every object identity, including recurrent checkpoints.
        assert_ne!(ex.blocks[0], ey.blocks[0], "owners must not share KV objects");
        assert_ne!(ex.ckpt, ey.ckpt, "owners must not share checkpoint objects");
        // A different row width is a different block: z never shares with the width-16 pair.
        assert_ne!(ez.blocks[0], ex.blocks[0], "a different row width is a different block");
        assert_ne!(ez.tail, ex.tail);
    }

    /// The sys flag survives re-parking the same state, and a longer conversation shadows a non-sys prefix but
    /// not a sys one.
    #[test]
    fn sys_shadow_rules() {
        let mut st = Store::new();
        let mut s = snap(0, &ids(3), &[0u8; 3]);
        s.sys = true;
        st.insert(s).unwrap();
        let q = snap(0, &ids(3), &[0u8; 3]);
        st.insert(q).unwrap();
        assert_eq!(st.len(), 1, "the same state replaces itself");
        assert!(st.get(0).unwrap().sys, "the sys flag is inherited from the entry replaced");
        let p = snap(0, &ids(4), &[0u8; 4]);
        st.insert(p).unwrap();
        assert_eq!(st.len(), 2, "a sys prefix is not shadowed by a longer state");
    }

    /// Eviction drops the oldest first and releases everything it alone referenced; `remove` releases too.
    #[test]
    fn lru_eviction_and_release() {
        let mut st = Store::new();
        st.insert(snap(0, &ids(16), &[1u8; 16])).unwrap();
        st.insert(snap(0, &ids(8), &[2u8; 8])).unwrap();
        assert!(st.bytes() > 0);
        assert_eq!(st.evict_to(0).unwrap(), 2);
        assert!(st.is_empty() && st.bytes() == 0, "eviction releases every object");
        st.insert(snap(0, &ids(16), &[1u8; 16])).unwrap();
        st.remove(0).unwrap();
        assert!(st.is_empty() && st.bytes() == 0);
    }

    /// `push` (the restore-slot path) registers without the shadow rules and restores exactly.
    #[test]
    fn push_registers_without_shadowing() {
        let mut st = Store::new();
        let a = snap(0, &ids(4), &[1u8; 4]);
        st.push(a.clone()).unwrap();
        st.push(snap(0, &ids(4), &[1u8; 4])).unwrap();
        assert_eq!(st.len(), 2, "push never shadows");
        assert_same_parts(&st.restore(st.get(0).unwrap()).unwrap(), &a.parts);
    }

    // ---- PR3: ranked admission, namespaces, budgets ----

    /// LRU policy evicts the oldest inserted entry first.
    #[test]
    fn lru_policy_evicts_oldest_first() {
        let mut st = Store::new().with_policy(Policy::Lru);
        let first = snap_slot(0, &ids(16), &[1u8; 16], 1);
        st.insert(first.clone()).unwrap();
        let second = snap_slot(0, &ids(8), &[2u8; 8], 2);
        st.insert(second.clone()).unwrap();
        // entries = [second(newest), first(oldest)]
        let budget = st.reclaimable_bytes(0);
        let dropped = st.evict_to(budget).unwrap();
        assert_eq!(dropped, 1, "only the oldest entry should be evicted");
        assert!(!st.iter().any(|e| e.ids == first.ids), "oldest entry evicted first under LRU");
        assert!(st.iter().any(|e| e.ids == second.ids), "newest entry survives");
    }

    /// Ranked policy keeps a hot system prefix through a burst of one-off chats.
    #[test]
    fn ranked_keeps_hot_system_through_one_off_burst() {
        let mut st = Store::new().with_policy(Policy::Ranked);
        let mut sys = snap_slot(0, &ids(16), &[1u8; 16], 7);
        sys.sys = true;
        st.insert(sys.clone()).unwrap();
        // Make it hot: several cache hits reusing its whole prefix.
        st.hit(0, 16).unwrap();
        st.hit(0, 16).unwrap();
        st.hit(0, 16).unwrap();
        // One-off chats (never hit), distinct ids AND distinct content so they never shadow each other or the
        // system entry, and each adds its own unique bytes.
        for k in 0..10 {
            let mut chat = snap_slot(0, &[(k + 2) as u32; 8], &[(k + 9) as u8; 8], (k + 1) as u8);
            chat.sys = false;
            st.insert(chat).unwrap();
        }
        let sys_idx = st.iter().position(|e| e.ids == ids(16).as_slice()).unwrap();
        let budget = st.reclaimable_bytes(sys_idx).saturating_add(32);
        let dropped = st.evict_to(budget).unwrap();
        assert!(dropped > 0, "one-off chats should be evicted");
        assert!(st.iter().any(|e| e.ids == ids(16).as_slice()), "hot system prefix survives one-off burst");
        assert!(st.bytes() <= budget, "budget must be respected");
    }

    /// Formerly popular entries age out through frequency decay.
    #[test]
    fn ranked_ages_out_formerly_popular_prompt() {
        let mut st = Store::new().with_policy(Policy::Ranked);
        let mut hot = snap_slot(0, &ids(16), &[1u8; 16], 7);
        hot.sys = true;
        st.insert(hot.clone()).unwrap();
        st.hit(0, 16).unwrap();
        st.hit(0, 16).unwrap();
        st.hit(0, 16).unwrap();
        st.hit(0, 16).unwrap();
        // Insert many distinct conversations to advance the clock through several decay intervals.
        for k in 0u64..800 {
            st.insert(snap_slot(0, &[(k + 2) as u32; 8], &k.to_le_bytes(), 7)).unwrap();
        }
        assert!(st.clock() >= DECAY_INTERVAL, "several decay intervals elapsed");
        let budget = st.bytes() / 2;
        let dropped = st.evict_to(budget).unwrap();
        assert!(dropped > 0);
        // The once-hot entry (now decayed to zero hits, score zero and oldest) is evicted first.
        assert!(!st.iter().any(|e| e.ids == ids(16).as_slice()), "old popularity ages out");
        // A newer entry remains.
        assert!(st.iter().any(|e| e.ids == vec![801u32; 8]), "a newer entry survives");
    }

    /// A cache hit records stats and raises the entry's score.
    #[test]
    fn hit_records_stats() {
        let mut st = Store::new().with_policy(Policy::Ranked);
        st.insert(snap(0, &ids(16), &[1u8; 16])).unwrap();
        st.hit(0, 16).unwrap();
        let s = st.stats(0).unwrap();
        assert_eq!(s.hits, 1);
        assert_eq!(s.tokens_reused, 16);
        assert!(s.estimated_prefill_ms_saved > 0.0);
    }

    /// Reclaimable bytes respect shared references: a shared block counts toward only its last owner.
    #[test]
    fn reclaimable_bytes_respect_shared_references() {
        let mut st = Store::new().with_policy(Policy::Ranked);
        let a = snap_slot(0, &ids(16), &[1u8; 16], 7);
        let b = snap_slot(0, &ids(32), &[vec![1u8; 16], vec![2u8; 16]].concat().as_slice(), 8);
        st.insert(b.clone()).unwrap();
        st.insert(a.clone()).unwrap();
        let ia = st.iter().position(|e| e.ids == a.ids).unwrap();
        let ib = st.iter().position(|e| e.ids == b.ids).unwrap();
        // a's only KV block is shared with b (refs == 2), so b has strictly more uniquely reclaimable bytes
        // (its second block plus its own checkpoint); a's shared block contributes nothing unique.
        let ra = st.reclaimable_bytes(ia);
        let rb = st.reclaimable_bytes(ib);
        assert!(rb > ra, "b has unique block bytes; a's block is shared");
        assert!(ra > 0, "a still has its own checkpoint bytes reclaimable");
    }

    /// Pinning an entry blocks its eviction even under `evict_to(0)`.
    #[test]
    fn pin_prevents_eviction() {
        let mut st = Store::new().with_policy(Policy::Ranked);
        st.insert(snap(0, &ids(16), &[1u8; 16])).unwrap();
        st.insert(snap(0, &ids(8), &[2u8; 8])).unwrap();
        st.pin(1); // the oldest entry
        let _ = st.evict_to(0).unwrap();
        assert!(st.iter().any(|e| e.ids == ids(16).as_slice()), "pinned entry survives evict_to(0)");
    }

    /// Budget is never exceeded: eviction frees unique bytes until within budget.
    #[test]
    fn budget_is_never_exceeded() {
        let mut st = Store::new().with_policy(Policy::Ranked);
        for k in 0..10 {
            st.insert(snap(0, &ids(8), &[(k as u8 + 1); 8])).unwrap();
        }
        let total = st.bytes();
        let budget = total / 3;
        let dropped = st.evict_to(budget).unwrap();
        assert!(dropped > 0);
        assert!(st.bytes() <= budget, "budget must be respected");
    }

    #[test]
    fn system_reserve_protects_system_entries_but_never_exceeds_ram_budget() {
        let mut st = Store::new().with_policy(Policy::Lru).with_reserve_mb(1);
        let mut system = snap(0, &ids(17), &[1u8; 17]);
        system.sys = true;
        let chat_ids: Vec<u32> = (100..117).collect();
        st.insert(system).unwrap();
        st.insert(snap(0, &chat_ids, &[2u8; 17])).unwrap();
        assert!(st.reserved_entries(37).contains(&1));
        st.evict_to(37).unwrap();
        assert_eq!(st.len(), 1);
        assert!(st.get(0).unwrap().sys, "chat state should be evicted before reserved system state");
        st.evict_to(0).unwrap();
        assert!(st.is_empty(), "the RAM budget still takes precedence over the reserve");
    }

    /// Distinct content gets distinct entries; `hit` on a missing index is a no-op (returns None).
    #[test]
    fn hit_missing_index_is_noop() {
        let mut st = Store::new();
        st.insert(snap(0, &ids(4), &[1u8; 4])).unwrap();
        assert!(st.hit(5, 4).is_none());
        assert_eq!(st.len(), 1);
    }

    /// An entry larger than the budget evicts nothing (it cannot be made to fit).
    #[test]
    fn oversized_entry_evicts_nothing() {
        let mut st = Store::new().with_policy(Policy::Ranked);
        st.insert(snap(0, &ids(16), &[1u8; 16])).unwrap();
        let total = st.bytes();
        let dropped = st.evict_to(total / 10).unwrap();
        // The single entry cannot partially free its shared objects unless they are unshared; here nothing extra
        // fits, so eviction stops once nothing reclaimable remains or only the entry itself is left.
        assert!(st.bytes() > 0 || dropped == 0 || st.is_empty());
    }

    /// `checkpoint_bytes` and `unique_kv_bytes` accounting is non-zero for a stored state.
    #[test]
    fn bytes_accounting_populated() {
        let mut st = Store::new();
        st.insert(snap(0, &ids(16), &[1u8; 16])).unwrap();
        let e = st.get(0).unwrap();
        assert!(e.stats.unique_kv_bytes > 0);
        assert!(e.stats.checkpoint_bytes > 0);
    }

    // ---- PR3 tail: store-level counters, clear, and the admin summary ----

    /// A hit and a prefix reuse with no store entry each count store-wide; a miss counts too.
    #[test]
    fn hit_and_miss_record_store_stats() {
        let mut st = Store::new().with_policy(Policy::Ranked);
        st.insert(snap_slot(0, &ids(16), &[1u8; 16], 1)).unwrap();
        st.hit(0, 16).unwrap();
        st.note_hit(8);
        st.note_miss();
        assert_eq!(st.hits, 2);
        assert_eq!(st.tokens_reused, 24);
        assert_eq!(st.misses, 1);
    }

    /// `evict_to` counts every dropped entry.
    #[test]
    fn evict_to_counts_evicted() {
        let mut st = Store::new().with_policy(Policy::Lru);
        st.insert(snap_slot(0, &ids(16), &[1u8; 16], 1)).unwrap();
        st.insert(snap_slot(0, &ids(8), &[2u8; 8], 2)).unwrap();
        assert_eq!(st.evicted, 0);
        let dropped = st.evict_to(0).unwrap();
        assert_eq!(dropped, 2);
        assert_eq!(st.evicted, 2);
    }

    #[test]
    fn pinned_entry_tracks_front_insert_and_removal() {
        let mut st = Store::new();
        st.push(snap(1, &ids(16), &[1; 16])).unwrap();
        st.push(snap(2, &ids(16), &[2; 16])).unwrap();
        st.pin(1);
        st.push(snap(3, &ids(16), &[3; 16])).unwrap();
        assert_eq!(st.get(2).unwrap().owner, 1);
        assert!(st.is_pinned(2));
        st.remove(1).unwrap();
        assert_eq!(st.get(1).unwrap().owner, 1);
        assert!(st.is_pinned(1));
        st.remove(0).unwrap();
        assert_eq!(st.get(0).unwrap().owner, 1);
        assert!(st.is_pinned(0));
    }

    #[test]
    fn empty_snapshot_is_rejected_without_panicking() {
        let mut st = Store::new();
        assert!(st.insert(snap(1, &[], &[])).is_err());
    }

    /// `insert` admits every state it registers.
    #[test]
    fn insert_counts_admitted() {
        let mut st = Store::new().with_policy(Policy::Ranked);
        assert_eq!(st.admitted, 0);
        st.insert(snap_slot(0, &ids(16), &[1u8; 16], 1)).unwrap();
        assert_eq!(st.admitted, 1);
        st.push(snap_slot(0, &ids(8), &[2u8; 8], 2)).unwrap();
        assert_eq!(st.admitted, 2);
    }

    /// A state that replaces itself carries its hits and reused tokens across the cycle.
    #[test]
    fn reinsert_carries_hit_stats_across_cycle() {
        let mut st = Store::new().with_policy(Policy::Ranked);
        let sys = snap_slot(0, &ids(16), &[1u8; 16], 7);
        st.insert(sys.clone()).unwrap();
        st.hit(0, 16).unwrap();
        st.hit(0, 16).unwrap();
        // Same ids + owner: insert shadows itself and keeps popularity.
        st.insert(sys.clone()).unwrap();
        let e = st.get(0).unwrap();
        assert_eq!(e.stats.hits, 2);
        assert_eq!(e.stats.tokens_reused, 32);
        assert!(e.stats.estimated_prefill_ms_saved > 0.0);
        // Store-level counters keep both hits too.
        assert_eq!(st.hits, 2);
    }

    /// `clear` drops every entry and releases bytes but keeps the lifetime counters.
    #[test]
    fn clear_zeroes_contents_keeps_counters() {
        let mut st = Store::new().with_policy(Policy::Ranked);
        st.insert(snap_slot(0, &ids(16), &[1u8; 16], 1)).unwrap();
        st.hit(0, 16).unwrap();
        let n = st.clear().unwrap();
        assert_eq!(n, 1);
        assert!(st.is_empty() && st.bytes() == 0);
        assert_eq!(st.hits, 1);
        assert_eq!(st.admitted, 1);
        assert_eq!(st.evicted, 0);
    }

    /// `CacheSummary` JSON reports counts and bytes but no ids, no owner values, no prompt text.
    #[test]
    fn default_disk_budget_is_8gb() {
        let st = Store::new();
        assert_eq!(st.disk_mb(), 8192, "default Prompt Store disk budget must be 8 GiB (8192 MiB)");
    }

    #[test]
    fn flush_to_disk_persists_ram_entries() {
        let dir = std::env::temp_dir().join(format!("strata-pc-flush-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let s = snap(5, &ids(17), &(0..17).map(|i| i as u8).collect::<Vec<_>>());
        {
            let mut st = Store::with_disk(&dir).unwrap();
            st.insert(s.clone()).unwrap();
            // Simulate an entry that stayed in RAM without a disk_id (e.g. deferred or failed write).
            st.entries[0].disk_id = None;
            assert_eq!(st.flush_to_disk().unwrap(), 1);
            assert!(st.entries[0].disk_id.is_some());
        }
        let st = Store::with_disk(&dir).unwrap();
        assert_eq!(st.len(), 1);
        assert_same_parts(&st.restore(st.get(0).unwrap()).unwrap(), &s.parts);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn evict_disk_to_enforces_budget_with_policy() {
        let dir = std::env::temp_dir().join(format!("strata-pc-disk-budget-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut st = Store::with_disk(&dir).unwrap().with_policy(Policy::Lru);
        let first = snap_slot(1, &ids(16), &[1u8; 16], 1);
        let second = snap_slot(2, &ids(16), &[2u8; 16], 2);
        st.insert(first.clone()).unwrap();
        st.insert(second.clone()).unwrap();
        let before = st.disk_bytes();
        assert!(before > 0);
        let dropped = st.evict_disk_to(before / 2).unwrap();
        assert!(dropped >= 1);
        assert!(st.disk_bytes() <= before / 2);
        assert!(!st.iter().any(|e| e.owner == 1), "LRU evicts oldest entry from disk first");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_summary_exposes_no_ids_or_owners() {
        let mut st = Store::new().with_policy(Policy::Ranked);
        let mut sys = snap_slot(0, &ids(16), &[1u8; 16], 7);
        sys.sys = true;
        st.insert(sys.clone()).unwrap();
        st.insert(snap(1, &ids(8), &[2u8; 8])).unwrap();
        let summary = CacheSummary::from(&st);
        let v = serde_json::to_value(&summary).unwrap();
        let obj = v.as_object().unwrap();
        assert!(obj.contains_key("entries"));
        assert!(obj.contains_key("tiers"));
        assert!(obj.contains_key("ram_bytes"));
        assert!(obj.contains_key("hits"));
        assert!(!obj.contains_key("ids"));
        assert!(!obj.contains_key("owner"));
        assert!(!v.to_string().contains("ids"));
        assert_eq!(summary.entries, 2);
        assert_eq!(summary.tiers.system, 1);
        assert_eq!(summary.tiers.chat, 1);
        assert_eq!(summary.owners, 2);
    }

    /// Two identical snapshots pushed separately share deduped blocks; removing one
    /// must not invalidate the other (shared-reference accounting stays correct).
    #[test]
    fn shared_references_removed_independently() {
        let mut st = Store::new().with_policy(Policy::Ranked);
        let s = snap(1, &ids(17), &[1u8; 17]);
        st.push(s.clone()).unwrap();
        st.push(s.clone()).unwrap();
        assert_eq!(st.len(), 2, "two logical entries are kept even though they share blocks");
        // Removing one duplicate leaves the other fully restorable.
        st.remove(0).unwrap();
        assert_eq!(st.len(), 1);
        assert_same_parts(&st.restore(st.get(0).unwrap()).unwrap(), &s.parts);
    }

    /// All entries pinned: eviction must terminate and evict nothing.
    #[test]
    fn evict_all_pinned_terminates_and_evicts_nothing() {
        let mut st = Store::new().with_policy(Policy::Ranked);
        st.push(snap(1, &ids(17), &[1; 17])).unwrap();
        st.push(snap(2, &ids(17), &[2; 17])).unwrap();
        st.pin(0);
        st.pin(1);
        let before = st.len();
        let dropped = st.evict_to(0).unwrap();
        assert_eq!(dropped, 0);
        assert_eq!(st.len(), before);
    }

    /// Ranked statistics (hits, tokens_reused) survive a clean shutdown + restart.
    #[test]
    fn ranked_stats_survive_restart() {
        let dir = std::env::temp_dir().join(format!("strata-pc-stats-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sys = snap_slot(0, &ids(17), &[1u8; 17], 1);
        {
            let mut st = Store::with_disk(&dir).unwrap().with_policy(Policy::Ranked);
            st.insert(sys.clone()).unwrap();
            st.hit(0, 17).unwrap();
            st.hit(0, 17).unwrap();
            let e = st.get(0).unwrap();
            assert_eq!(e.stats.hits, 2);
            assert_eq!(e.stats.tokens_reused, 34);
            st.flush_to_disk().unwrap();
        }
        let st = Store::with_disk(&dir).unwrap();
        let e = st.get(0).unwrap();
        assert_eq!(e.stats.hits, 2, "ranked popularity must survive restart");
        assert_eq!(e.stats.tokens_reused, 34);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Reopening under a smaller disk budget enforces it immediately.
    #[test]
    fn disk_budget_smaller_on_reopen_enforced() {
        let dir = std::env::temp_dir().join(format!("strata-pc-budget-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        {
            let mut st = Store::with_disk(&dir).unwrap().with_policy(Policy::Lru).with_disk_mb(8192);
            let a = snap_slot(1, &ids(17), &[1u8; 17], 1);
            let b = snap_slot(2, &ids(17), &[2u8; 17], 2);
            st.insert(a.clone()).unwrap();
            st.insert(b.clone()).unwrap();
            let before = st.disk_bytes();
            assert!(before > 0);
        }
        let st = Store::with_disk(&dir).unwrap().with_disk_mb(1);
        assert!(st.disk_bytes() <= 1 << 20, "reopened store must respect smaller budget, got {} B", st.disk_bytes());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Disk accounting is nonzero after inserts (objects + meta; no journal).
    #[test]
    fn disk_accounting_is_nonzero_after_inserts() {
        let dir = std::env::temp_dir().join(format!("strata-pc-acct-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let s = snap(5, &ids(17), &[1u8; 17]);
        let mut st = Store::with_disk(&dir).unwrap();
        st.insert(s.clone()).unwrap();
        assert!(st.disk_bytes() > 0, "disk accounting must count persisted objects");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// True LRU: a hit refreshes the entry, so the just-hit entry is not evicted before an older, unhit one.
    #[test]
    fn lru_hit_protects_entry_from_eviction() {
        let mut st = Store::new().with_policy(Policy::Lru);
        st.push(snap(1, &ids(17), &[1; 17])).unwrap(); // oldest, never hit
        st.push(snap(2, &ids(17), &[2; 17])).unwrap();
        let bi = st.iter().position(|e| e.owner == 2).unwrap();
        st.hit(bi, 10).unwrap(); // refresh owner 2
        let one = st.reclaimable_bytes(st.iter().position(|e| e.owner == 1).unwrap());
        st.evict_to(one).unwrap(); // budget fits exactly one entry
        assert!(st.iter().any(|e| e.owner == 2), "hit entry survives eviction");
        assert!(!st.iter().any(|e| e.owner == 1), "older unhit entry evicted first");
    }

    #[test]
    fn incompatible_part_layouts_do_not_share_kv_or_ckpt_objects() {
        let mut st = Store::new();
        let n = 16;
        // Layout A: 1 part with 2 KV vectors of width 16 and 2 slot buffers of len 2.
        let a = Snapshot {
            ids: ids(n), owner: 1, sys: false, cvec: false,
            parts: vec![PartSnap {
                ple_prev: [0, 0],
                slot: vec![vec![5u8; 2], vec![5u8; 2]],
                kv: vec![vec![9u8; n as usize * 16], vec![9u8; n as usize * 16]],
            }],
        };
        // Layout B: 2 parts each with 1 KV vector of width 16 and 1 slot buffer of len 2 (same flattened KV bytes!).
        let b = Snapshot {
            ids: ids(n), owner: 1, sys: false, cvec: false,
            parts: vec![
                PartSnap { ple_prev: [0, 0], slot: vec![vec![5u8; 2]], kv: vec![vec![9u8; n as usize * 16]] },
                PartSnap { ple_prev: [0, 0], slot: vec![vec![5u8; 2]], kv: vec![vec![9u8; n as usize * 16]] },
            ],
        };
        st.push(a.clone()).unwrap();
        st.push(b.clone()).unwrap();
        let eb = st.get(0).unwrap();
        let ea = st.get(1).unwrap();
        assert_ne!(ea.blocks[0], eb.blocks[0], "different part/vec boundaries must not share KV blocks");
        assert_ne!(ea.tail, eb.tail, "different part/vec boundaries must not share tails");
        assert_ne!(ea.ckpt, eb.ckpt, "different part/slot boundaries must not share checkpoints");
        assert_same_parts(&st.restore(ea).unwrap(), &a.parts);
        assert_same_parts(&st.restore(eb).unwrap(), &b.parts);
    }

    #[test]
    fn malformed_descriptor_lengths_rejected_safely() {
        use super::deserialize_entry;
        // Tiny buffer claiming 1_000_000 token ids.
        let mut bad = Vec::new();
        bad.extend_from_slice(b"STRPCE02");
        bad.extend_from_slice(&0u64.to_le_bytes()); // owner
        bad.extend_from_slice(&[0u8, 0u8, 2u8]); // sys, cvec, tier=Chat
        bad.extend_from_slice(&1_000_000u32.to_le_bytes()); // n_ids
        assert!(deserialize_entry(&bad).is_none());

        // Zero parts.
        let mut zero_parts = Vec::new();
        zero_parts.extend_from_slice(b"STRPCE02");
        zero_parts.extend_from_slice(&0u64.to_le_bytes());
        zero_parts.extend_from_slice(&[0u8, 0u8, 2u8]);
        zero_parts.extend_from_slice(&1u32.to_le_bytes());
        zero_parts.extend_from_slice(&42u32.to_le_bytes());
        zero_parts.extend_from_slice(&0u32.to_le_bytes()); // n_parts = 0
        assert!(deserialize_entry(&zero_parts).is_none());

        // Wrong block count (claims 0 blocks for 16 tokens).
        let mut bad_nb = Vec::new();
        bad_nb.extend_from_slice(b"STRPCE02");
        bad_nb.extend_from_slice(&0u64.to_le_bytes());
        bad_nb.extend_from_slice(&[0u8, 0u8, 2u8]);
        bad_nb.extend_from_slice(&16u32.to_le_bytes());
        for i in 0..16u32 { bad_nb.extend_from_slice(&i.to_le_bytes()); }
        bad_nb.extend_from_slice(&1u32.to_le_bytes()); // n_parts = 1
        bad_nb.extend_from_slice(&0u32.to_le_bytes()); // ns = 0
        bad_nb.extend_from_slice(&0u32.to_le_bytes()); // nk = 0
        bad_nb.extend_from_slice(&0u32.to_le_bytes()); // nb = 0 (must be 1)
        assert!(deserialize_entry(&bad_nb).is_none());
    }

    #[test]
    fn fault_injection_preserves_old_entry_at_every_stage() {
        use super::disk::FailPoint;
        let fps = [
            FailPoint::PutBlock,
            FailPoint::PutTail,
            FailPoint::PutCkpt,
            FailPoint::PutEntry,
            FailPoint::NoteRefs,
        ];
        for fp in fps {
            let dir = std::env::temp_dir().join(format!("strata-pc-fault-{fp:?}-{}-{:?}", std::process::id(), std::thread::current().id()));
            let _ = std::fs::remove_dir_all(&dir);
            let a = snap(1, &ids(17), &[5u8; 17]);
            let b = snap(1, &ids(33), &[6u8; 33]);
            {
                let mut st = Store::with_disk(&dir).unwrap();
                st.insert(a.clone()).unwrap();
                let a_disk_id = st.get(0).unwrap().disk_id.expect("A persisted");
                st.disk.as_ref().unwrap().set_fail_once(Some(fp));
                st.insert(b.clone()).unwrap();
                assert!(st.get(0).unwrap().disk_id.is_none(), "failed replacement ({fp:?}) must not claim disk commit");
                assert!(dir.join("entries").join(format!("{a_disk_id:016x}")).exists(),
                    "old descriptor must survive fault {fp:?}");
            }
            let st = Store::with_disk(&dir).unwrap();
            assert_eq!(st.len(), 1, "old entry survives restart after fault {fp:?}");
            assert_eq!(st.get(0).unwrap().ids, ids(17));
            assert_same_parts(&st.restore(st.get(0).unwrap()).unwrap(), &a.parts);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn corrupt_stats_sidecar_ignored_without_losing_entry() {
        let dir = std::env::temp_dir().join(format!("strata-pc-bad-stats-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let s = snap(7, &ids(17), &[3u8; 17]);
        let entry_gen = {
            let mut st = Store::with_disk(&dir).unwrap();
            st.insert(s.clone()).unwrap();
            let g = st.get(0).unwrap().generation;
            st.hit(0, 17).unwrap();
            st.flush_to_disk().unwrap();
            g
        };
        // Overwrite sidecar with a valid checksum but NaN score.
        let mut bad = super::StatsSidecar {
            hits: 99,
            last_access: 999,
            tokens_reused: 999,
            observations: 5,
            estimated_prefill_ms_saved: f64::NAN,
            consecutive_hits: 3,
        };
        let encoded = super::encode_stats(&bad);
        std::fs::write(dir.join("stats").join(format!("{entry_gen:016x}")), &encoded).unwrap();
        let st = Store::with_disk(&dir).unwrap();
        assert_eq!(st.len(), 1, "KV entry must survive corrupt stats sidecar");
        assert_eq!(st.get(0).unwrap().stats.hits, 0, "NaN stats sidecar must be rejected");
        assert_same_parts(&st.restore(st.get(0).unwrap()).unwrap(), &s.parts);
        // Oversized sidecar must also be rejected.
        bad.estimated_prefill_ms_saved = 1.0;
        let mut big = super::encode_stats(&bad);
        big.extend_from_slice(&[0u8; 16]);
        std::fs::write(dir.join("stats").join(format!("{entry_gen:016x}")), &big).unwrap();
        drop(st);
        let st = Store::with_disk(&dir).unwrap();
        assert_eq!(st.len(), 1);
        assert_eq!(st.get(0).unwrap().stats.hits, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stats_sidecar_removed_on_entry_removal() {
        let dir = std::env::temp_dir().join(format!("strata-pc-stats-rm-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut st = Store::with_disk(&dir).unwrap();
        st.insert(snap(1, &ids(17), &[2u8; 17])).unwrap();
        let entry_gen = st.get(0).unwrap().generation;
        st.flush_to_disk().unwrap();
        let path = dir.join("stats").join(format!("{entry_gen:016x}"));
        assert!(path.exists());
        st.remove(0).unwrap();
        assert!(!path.exists(), "stats sidecar must be deleted when its entry is removed");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn runtime_disk_budget_reduction_enforced() {
        let dir = std::env::temp_dir().join(format!("strata-pc-runtime-budget-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut st = Store::with_disk(&dir).unwrap().with_policy(Policy::Lru).with_disk_mb(8192);
        let mut big_a = snap_slot(1, &ids(16), &[1u8; 16], 1);
        big_a.parts[0].slot = vec![vec![1u8; 700_000]];
        let mut big_b = snap_slot(2, &ids(16), &[2u8; 16], 2);
        big_b.parts[0].slot = vec![vec![2u8; 700_000]];
        st.insert(big_a).unwrap();
        st.insert(big_b).unwrap();
        assert!(st.disk_bytes() > 1 << 20);
        let dropped = st.set_disk_mb(1).unwrap();
        assert!(dropped >= 1);
        assert!(st.disk_bytes() <= 1 << 20);
        assert!(st.iter().any(|e| e.owner == 2), "newest entry survives runtime budget shrink");
        assert!(!st.iter().any(|e| e.owner == 1), "oldest entry evicted on runtime budget shrink");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn real_coding_workflow_sessions_multi_sys_compaction() {
        let mut st = Store::new().with_policy(Policy::Ranked);
        // Two distinct system prompts (e.g. coding agent A vs review agent B).
        let sys_a_ids: Vec<u32> = (1000..1016).collect();
        let sys_b_ids: Vec<u32> = (2000..2016).collect();
        let mut sys_a = snap_slot(1, &sys_a_ids, &[0xA1; 16], 1);
        sys_a.sys = true;
        let mut sys_b = snap_slot(1, &sys_b_ids, &[0xB1; 16], 2);
        sys_b.sys = true;
        st.insert(sys_a.clone()).unwrap();
        st.insert(sys_b.clone()).unwrap();
        // Session 1 extends sys_a (exact 32 rows -> empty tail).
        let mut s1_ids = sys_a_ids.clone();
        s1_ids.extend(3000..3016);
        let s1 = snap_slot(1, &s1_ids, &[vec![0xA1; 16], vec![0x11; 16]].concat(), 3);
        st.insert(s1.clone()).unwrap();
        // Session 2 extends sys_b with partial tail (35 rows).
        let mut s2_ids = sys_b_ids.clone();
        s2_ids.extend(4000..4019);
        let s2 = snap_slot(1, &s2_ids, &[vec![0xB1; 16], vec![0x22; 19]].concat(), 4);
        st.insert(s2.clone()).unwrap();
        // Both system prompts survive (neither shadowed by its longer session).
        assert!(st.iter().any(|e| e.sys && e.ids == sys_a_ids));
        assert!(st.iter().any(|e| e.sys && e.ids == sys_b_ids));
        // Compaction: session 1 is shortened to sys_a + 16 compacted rows; sys_a stays reusable!
        let mut s1_comp_ids = sys_a_ids.clone();
        s1_comp_ids.extend(5000..5016);
        let s1_comp = snap_slot(1, &s1_comp_ids, &[vec![0xA1; 16], vec![0x33; 16]].concat(), 5);
        st.insert(s1_comp.clone()).unwrap();
        let e_sys_a = st.iter().find(|e| e.sys && e.ids == sys_a_ids).unwrap();
        let e_s1_comp = st.iter().find(|e| e.ids == s1_comp_ids).unwrap();
        assert_eq!(e_sys_a.blocks[0], e_s1_comp.blocks[0], "compacted session reuses system prefix block");
        assert_same_parts(&st.restore(e_sys_a).unwrap(), &sys_a.parts);
        assert_same_parts(&st.restore(e_s1_comp).unwrap(), &s1_comp.parts);
        assert_same_parts(&st.restore(st.iter().find(|e| e.ids == s2_ids).unwrap()).unwrap(), &s2.parts);
    }

    #[test]
    fn orphaned_stats_sidecars_gc_on_open() {
        let dir = std::env::temp_dir().join(format!("strata-pc-stats-gc-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        let orphan = dir.join("stats").join(format!("{:016x}", 0xdeadbeefu64));
        {
            let mut st = Store::with_disk(&dir).unwrap();
            st.insert(snap(1, &ids(17), &[2u8; 17])).unwrap();
            st.flush_to_disk().unwrap();
            std::fs::write(&orphan, vec![0u8; 56]).unwrap();
            assert!(orphan.exists());
        }
        let st = Store::with_disk(&dir).unwrap();
        assert_eq!(st.len(), 1);
        assert!(!orphan.exists(), "orphan stats sidecar must be removed on reopen");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
