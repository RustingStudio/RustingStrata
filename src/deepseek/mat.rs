//! Quantised matrix view over the GGUF mmap with an f32 matvec (slow reference path).
use crate::gguf::{Gguf, TensorInfo};
use crate::quant::{GgmlType, dequant_row};
use rayon::prelude::*;
use std::sync::{LazyLock, Mutex};

/// Optional GPU offload of the non-expert matvecs (STRATA_DS_GPU=1). Weights stay resident in VRAM; the activation is
/// copied up and the result down per call, so everything else in the forward stays the CPU reference code.
/// STRATA_DS_BACKEND (cuda or vulkan; unset: CUDA if it loads, else Vulkan) and STRATA_DS_DEVICES (such as 0,1) pick the GPUs; with several,
/// the weights fill them in order and the expert budget is divided in proportion to free VRAM.
pub(crate) mod dev {
    mod prefill_chain { include!("prefill_chain.rs"); }
    use super::*;
    use crate::backend::{Backend, Buf, GpuTensor};
    use crate::weights::Tensor;
    /// The activation rows of a call (`relu2_core`): on the host, or `nt` rows at a device address on the first GPU.
    #[derive(Clone, Copy)]
    enum Rows<'a> { Host(&'a [f32]), Dev { addr: u64, nt: usize } }
    /// Where `idx_attn` finds the cache rows and the indexer's queries and weights: all on the host (the cache rows up to
    /// the chunk's last, the weights scaled), or the chunk's on the card (`KvSrc`).
    enum Keys<'a> { Host { ik: &'a [f32], k: &'a [f32], v: &'a [f32], iq: &'a [f32], w: &'a [f32] }, Card(&'a KvSrc<'a>) }
    /// A prompt chunk's attention rows on the card for `Dev::idx_attn_card`: the projections' K, V and indexer-key rows
    /// (`k_at`, `v_at`, `ik_at`, before rounding and the key's layer norm with `nw`, `nb`, `eps`), the indexer queries
    /// `iq_at` and raw weights `w_at` (times `wscale` on the card); `k`, `v`, `ik` the host's cache rows before the chunk;
    /// `host` the addresses for the host's copy of the chunk's rounded rows (K, V, indexer keys as f32), or None.
    pub struct KvSrc<'a> { pub k_at: u64, pub v_at: u64, pub ik_at: u64, pub iq_at: u64, pub w_at: u64, pub nw: u64, pub nb: u64, pub eps: f32, pub wscale: f32,
                           pub k: &'a [f32], pub v: &'a [f32], pub ik: &'a [f32], pub host: Option<[u64; 3]> }
    /// Scratch slot for experts that missed the VRAM cache: copied up per use, so the CPU never dequantises them.
    pub const STAGE: usize = 16 << 20;
    pub const STAGED: u32 = u32::MAX;
    /// Queries a piece of `Dev::idx_attn` that come from the host: its scratch grows with them.
    pub const PIECE: usize = 2048;
    /// A slot of `swiglu_chunk`'s streamed experts: three of them, so one uploads while one computes.
    const SLOT: usize = 64 << 20;
    /// Floats in each of the two activation scratch buffers of a GPU.
    pub const SCRATCH: usize = 5_000_000;
    /// Words at the end of each part's `y` scratch that `gemv_many` keeps for its ids.
    const IDS: usize = 1024;
    /// A tensor id holds its GPU in the top 8 bits (so STAGED, GPU 255, is never a real id) and its index there below.
    const SHIFT: u32 = 24;
    /// Holes in a `Part`'s `ts`. A `BTreeSet` so the lowest hole and the tail run are both cheap.
    type FreeTs = std::collections::BTreeSet<usize>;
    /// Rows a model needs on the first GPU: the key, the bytes a row, whether they lie in memory of the host that the
    /// card reads and writes, and how many.
    pub type RowsAt = (usize, usize, bool, usize);
    /// The card lacks the room for the rows of a context: `fits` tokens are the longest whose rows it has room for.
    #[derive(Debug)]
    pub struct NoRoom { pub fits: usize, tokens: usize, need: usize, room: usize }
    impl std::fmt::Display for NoRoom {
        fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            write!(f, "the card has no room for a context of {} tokens: it needs {} MiB more and {} MiB are free; use a smaller --ctx",
                self.tokens, self.need.div_ceil(1 << 20), self.room >> 20)
        }
    }
    impl std::error::Error for NoRoom {}
    /// The key of the V rows whose K rows are under `key`.
    pub fn v_key(key: usize) -> usize { key | 1 << (usize::BITS - 1) }
    pub fn gpu_of(id: u32) -> usize { (id >> SHIFT) as usize }
    /// The most pairs a unit of `relu2_core` runs at once.
    const MAX_PAIRS: usize = 8192;
    /// `relu2_core`'s sections of the part's scratch: the tables of `ints` tile words, `np` pairs and `nt` tokens of `k`
    /// slots (weights for each of `ns` sums), the sums (none when they go to the caller's rows), a unit's activation rows (`maxp` pairs of `nf`, halves
    /// with `f8`), every pair's down row of `nl`, and with `f8` also the E4M3 rows of x (`nx` wide) and of a unit's
    /// activations (two parts a row) and their scales.
    #[allow(clippy::too_many_arguments)]
    fn relu2_sizes(ints: usize, np: usize, maxp: usize, nt: usize, k: usize, ns: usize, (nx, nf, nl): (usize, usize, usize), f8: bool, sums: bool) -> [usize; 8] {
        let q8 = |n: usize| if f8 { n } else { 0 };
        [4 * (ints + np + (ns + 1) * nt * k), if sums { 4 * nt * nl } else { 0 }, (if f8 { 2 } else { 4 }) * maxp * nf, 4 * np * nl,
            q8(2 * maxp * nx), q8(4 * maxp), q8(2 * maxp * nf), q8(4 * maxp)]
    }
    /// The most scratch `relu2_core` takes for `nt` device rows of `k` picks among `ne` experts, however the picks fall:
    /// every pair there, a full unit, and per side a part-filled tile for each run of an expert's pairs.
    fn relu2_room(nt: usize, k: usize, ne: usize, dims: (usize, usize, usize), f8: bool) -> usize {
        let np = nt * k;
        let tiles = np / crate::backend::GEMM_BM + np / MAX_PAIRS + 1 + ne;
        relu2_sizes(8 * tiles, np, np.min(MAX_PAIRS), nt, k, 1, dims, f8, false).iter().map(|s| s.next_multiple_of(16)).sum()
    }
    /// The scratch of the indexer for a prompt chunk of `nt` tokens over `keys` keys, as `idx_attn_rows_dev` takes it.
    fn idx_room(nt: usize, keys: usize, ih: usize, top: usize) -> usize {
        let nk = keys.max(1);
        let block = ((32usize << 20) / nk).max(1).min(nt);
        [4 * nt * ih, 4 * nt * top, 4 * nt, 4 * block * nk].iter().map(|s| s.next_multiple_of(16)).sum()
    }
    pub(crate) struct Part {
        // Logical slot in Dev::parts. May differ from the physical --device index.
        index: usize,
        pub(crate) be: Box<dyn Backend>, ts: Vec<GpuTensor>, x: Buf, y: Buf, stage: Buf, bytes: usize,
        pub(crate) budget: usize, room: usize, device: usize, hits: u64, fills: u64,
        /// `sections`' scratch: grow-only, reused by every call (an allocation, memset and free a call cost ~0.3 ms
        /// a decode token).
        scr: Mutex<Buf>,
        /// `swiglu_chunk`'s staging slots for streamed experts (3 x `SLOT`), allocated on first use.
        slots: Mutex<Buf>,
        /// Positions in `ts` whose `pin` was dropped: the pool re-pins the same expert over a long run, and without
        /// reuse its `ts` grows by a few entries a token. Sorted so the lowest hole and the tail run are both cheap.
        free_ts: std::collections::BTreeSet<usize>,
        /// Chunks the cached experts are carved from (`upload_expert`), with the bytes used of each; the last one
        /// takes the next expert. Counted whole in `bytes`.
        arena: Vec<(Buf, usize)>,
        /// The chunk dense matrices (`upload_dense`) are carved from. Kept apart from `arena`: `release` frees whole
        /// `arena` chunks, and a dense matrix is never evicted.
        dense: Option<(Buf, usize)>,
    }
    impl Part {
        fn resident_ptr(&self, id: u32) -> Option<u64> {
            if gpu_of(id) != self.index { return None; }
            Some(self.ts.get((id & (1 << SHIFT) - 1) as usize)?.ptr)
        }
    }
    /// Bytes of one `arena` chunk. A HIP allocation rounds up to 2 MiB, so a 1.7 MiB expert matrix allocated on its
    /// own took 2 MiB (a 2.46 MiB one 4 MiB) of VRAM; carved from 64 MiB chunks it takes its size.
    const CHUNK: usize = 64 << 20;
    /// Offset alignment of an expert in its chunk.
    const CHUNK_ALIGN: usize = 256;
    /// Largest vector `Dev::small_f32` carves from a shared chunk, and the size of that chunk.
    const SMALL_MAX: usize = 1 << 20;
    const SMALL_CHUNK: usize = 4 << 20;
    /// The size of a new chunk for an expert of `len` bytes when `left` bytes of budget remain: `CHUNK`, or the 2 MiB
    /// multiples left below it; an expert over `CHUNK` gets a chunk of its own, its size rounded up to 2 MiB. None
    /// when the expert does not fit.
    fn chunk_size(left: usize, len: usize) -> Option<usize> {
        let n = CHUNK.max(len.next_multiple_of(2 << 20)).min(left / (2 << 20) * (2 << 20));
        (n >= len).then_some(n)
    }
    /// Whether `be` takes its buffers from shared chunks. Only HIP: it rounds every allocation up to 2 MiB, while
    /// Vulkan does not, and there the whole chunks the budget counts only cost slots (4550 against 4970 on NemoChonk
    /// Q4_K_M). `STRATA_DS_ARENA=0` gives each buffer its own allocation on HIP too.
    fn arena_on(be: &dyn Backend) -> bool { be.name() == "hip" && std::env::var("STRATA_DS_ARENA").map_or(true, |v| v != "0") }
    #[test]
    fn chunks_shrink_to_the_budget_left() {
        let mib = 1 << 20;
        assert_eq!(chunk_size(1 << 30, mib), Some(CHUNK));
        assert_eq!(chunk_size(9 * mib, mib), Some(8 * mib));
        assert_eq!(chunk_size(3 * mib, 2 * mib + 1), None);
        assert_eq!(chunk_size(mib, 1000), None);
        // An expert over a chunk takes a chunk of its own, as the plain path would allocate it.
        assert_eq!(chunk_size(1 << 30, 70 * mib), Some(70 * mib));
        assert_eq!(chunk_size(1 << 30, 70 * mib + 1), Some(72 * mib));
        assert_eq!(chunk_size(71 * mib, 70 * mib), Some(70 * mib));
        assert_eq!(chunk_size(69 * mib, 70 * mib), None);
    }
    /// The position a `pin` takes: the lowest hole a previous `unpin` gave back, else the end of `ts`.
    ///
    /// Lowest, not highest: a high hole sits next to the tail, and refilling it keeps the tail occupied, so `give_ts`
    /// could never reclaim it and `ts` would stay at its high-water mark under churn.
    fn take_ts(ts: &mut Vec<GpuTensor>, free: &mut FreeTs, t: GpuTensor) -> usize {
        match free.pop_first() {
            Some(i) => { ts[i] = t; i }
            None => { ts.push(t); ts.len() - 1 }
        }
    }
    /// Give a position back. The tail run is reclaimed from the back, one entry per pop.
    fn give_ts(ts: &mut Vec<GpuTensor>, free: &mut FreeTs, i: usize) {
        ts[i] = GpuTensor::new(ts[i].ty, 0, 0, Buf::new(0, 0, ()));
        // A duplicate would hand the same position out twice, and two pins would then write two experts into it.
        // Not a panic: `unpin_all` runs from `Drop`, and a panic on an unwind path aborts.
        if !free.insert(i) {
            debug_assert!(false, "give_ts: position {i} was already a hole");
            return;
        }
        while free.last().is_some_and(|&s| s + 1 == ts.len()) {
            ts.pop();
            free.pop_last();
        }
    }
    pub struct SlabBuf { buf: Buf, bytes: usize, acct: usize, freed: std::sync::Arc<std::sync::atomic::AtomicUsize> }
    impl SlabBuf {
        pub fn addr(&self) -> u64 { self.buf.addr() }
        pub fn len(&self) -> usize { self.bytes }
    }
    impl Drop for SlabBuf {
        fn drop(&mut self) {
            self.freed.fetch_add(self.acct, std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[derive(Clone)]
    pub(crate) struct NemoSparse {
        buf: Buf,
        capacity: usize,
        rows: usize,
    }

    /// Buffers of one NemoChonk recurrent layer on the first GPU (see `Dev::nemo_gdp_new`).
    pub struct NemoGdp { conv_w: Buf, a: Buf, dtb: Buf, norm: Buf, conv: Buf, state: Buf, work: Buf }
    #[derive(Default)]
    pub struct Dev {
        pub(crate) parts: Vec<Part>,
        pub ex: std::collections::HashMap<usize, usize>,
        pub exs: Vec<(u32, usize, u64, f32)>,
        // Built on the first Hy4 eviction. Slot numbers survive hits and
        // replacements, but not a pool resize, unpin or snapshot restore.
        placed_lru: Option<PlacedLru>,
        uploaded: std::collections::HashMap<(usize, usize), u32>,
        slabs: std::collections::HashMap<(usize, usize), std::sync::Weak<SlabBuf>>,
        freed: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        /// The chunk `small_f32` carves its buffers from and the bytes used of it.
        small: Mutex<Option<(Buf, usize)>>,
        now: u64,
        cur: usize,
        lookups: u64,
        /// Local patch (multi-GPU): the stacked expert tensor (base address, bytes) of the expert being looked up.
        group: Option<(usize, usize)>,
        /// Scratch of `nemo_gdp_chunk`, `nemo_moe_chunk_in` and `nemo_attn_chunk` (grows to the largest chunk).
        nemo_scratch: std::sync::Mutex<Option<Buf>>,
        /// Local patch: stacked expert tensor base address -> GPU that holds all of its experts; bytes promised per GPU.
        aff: std::collections::HashMap<usize, usize>,
        aff_bytes: Vec<usize>,
        deepseek: bool,
        // Slots reserved by chunk-order replay. Their old bytes must not be
        // used until the requested matrix has actually been uploaded.
        pending: std::collections::HashSet<u32>,
        /// Rows kept on a GPU: caller key -> (buffer, rows uploaded). Under a key of `ranges` the buffer is the part of
        /// the range that has memory.
        kv: std::collections::HashMap<usize, (Buf, usize)>,
        /// The address ranges of rows that grow in place (`rows_ensure`).
        ranges: std::collections::HashMap<usize, std::sync::Arc<dyn crate::backend::Portions>>,
        /// `gdn_prompt` states on the first GPU: caller key -> [s | conv] (f32).
        gdn: std::collections::HashMap<usize, Buf>,
        /// Use counts of expert matrices that missed, keyed like `ex` and halved with the slots' counts (see `admit`).
        seen: std::collections::HashMap<usize, f32>,
        /// Entries that are views of slots someone else owns (`pin`): never evicted or released here.
        pinned: std::collections::HashSet<usize>,
        /// Expert slots lent to a prompt (`lend`): (tensor id, file address, the slot, last use, uses) each, put back
        /// by `restore`. While some are lent, a miss takes no free room.
        lent: Vec<(u32, usize, GpuTensor, u64, f32)>,
        lending: bool,
        /// The first GPU's free bytes and heap usage when it was opened (`room_left`).
        free0: usize,
        used0: usize,
        /// Absolute ceiling for the first GPU's weight budget (`STRATA_DS_GPU_EXPERTS`): what the expert arena is sized to.
        cache_limit: usize,
        /// Host pages registered with the first GPU (`HostPins`).
        pub(in crate::deepseek) pins: crate::deepseek::host_pins::PinTable,
        #[cfg(test)]
        arena_override: Option<bool>,
    }
    static DEV: LazyLock<Mutex<Dev>> = LazyLock::new(Default::default);
    /// VRAM each device keeps free beyond the weight budget (`--vram-margin`, in bytes, in `--device` order): empty
    /// when no caller gave one.
    static MARGIN: LazyLock<Mutex<Vec<usize>>> = LazyLock::new(|| Mutex::new(vec![]));
    /// VRAM each device keeps free beyond the weight budget and the margin for the buffers the budget does not cover
    /// (K/V, state, prompt scratch; in bytes). One value for every device; 0 until the architecture's entry sets one.
    static RESERVE: LazyLock<Mutex<usize>> = LazyLock::new(|| Mutex::new(0));
    /// The part of the reserve that only a Vulkan device keeps (`set_reserve_vulkan`).
    static RESERVE_VK: LazyLock<Mutex<usize>> = LazyLock::new(|| Mutex::new(0));
    /// Whether `DEV` is open: None before the first `get` and after `free`.
    static OPEN: Mutex<Option<bool>> = Mutex::new(None);
    pub fn get() -> Option<&'static Mutex<Dev>> {
        init(None)
    }
    /// The GPU path if it is open, without opening it; also after a panic poisoned the locks (it runs from `Drop`).
    pub fn opened() -> Option<&'static Mutex<Dev>> {
        (*OPEN.lock().unwrap_or_else(|e| e.into_inner()) == Some(true)).then(|| &*DEV)
    }

    /// The device as it is: unlike `get` this never opens it, and it has no `parts` while closed. For a `Drop`, so a
    /// lock poisoned by a panic is taken too.
    pub(in crate::deepseek) fn lock_as_is() -> std::sync::MutexGuard<'static, Dev> { DEV.lock().unwrap_or_else(|e| e.into_inner()) }

    /// DeepSeek knows the size of its layer matrices before the first upload.
    pub(in crate::deepseek) fn init(layer_bytes: Option<&[usize]>) -> Option<&'static Mutex<Dev>> {
        let mut on = OPEN.lock().unwrap();
        if on.is_none() {
            let d = open(layer_bytes);
            *on = Some(d.is_some());
            *DEV.lock().unwrap() = d.unwrap_or_default();
        }
        on.unwrap().then(|| &*DEV)
    }
    /// Keep `margins[i]` bytes of the i-th device free beyond the weight budget (`--vram-margin`, set by
    /// `Engine::own_margin` for every model on this path). Set before the GPUs open: `open` caps the budget with it and
    /// hands it to the backend (`Backend::set_vram_margin`), which keeps it free for every later allocation. Empty or a
    /// zero entry: no cap.
    pub fn set_margin(margins: &[usize]) {
        *MARGIN.lock().unwrap() = margins.to_vec();
    }
    /// The i-th device's margin, 0 when none was given.
    fn margin_of(i: usize) -> usize { MARGIN.lock().unwrap().get(i).copied().unwrap_or(0) }
    /// The reserve every device leaves free beyond the margin, 0 when none was set.
    fn reserve() -> usize { *RESERVE.lock().unwrap() }
    /// The largest of the margins: what a buffer allocated after the weights (the expert pool) leaves free on GPU 0.
    pub fn max_margin() -> usize { MARGIN.lock().unwrap().iter().copied().max().unwrap_or(0) }
    /// Keep `bytes` free on every device beyond the weight budget and the margin, for the buffers allocated after the
    /// budget fills (K/V, state, prompt scratch). Set before the GPUs open, by the architecture's entry; 0 (the
    /// default) leaves the budget as the fraction alone sizes it.
    pub fn set_reserve(bytes: usize) { *RESERVE.lock().unwrap() = bytes; }
    /// `set_reserve` for buffers only the Vulkan backend allocates (NemoChonk's prompt path): a device of another
    /// backend does not keep these bytes free.
    pub fn set_reserve_vulkan(bytes: usize) { *RESERVE_VK.lock().unwrap() = bytes; }
    /// The reserve of a device of backend `name`.
    fn reserve_on(name: &str) -> usize { reserve() + if name == "vulkan" { *RESERVE_VK.lock().unwrap() } else { 0 } }
    /// The weight budget a part gets: the fraction's (or the GB setting's) share, capped so that `margin + reserve`
    /// bytes stay free for everything allocated after the weights.
    fn capped_budget(budget: usize, free: usize, margin: usize, reserve: usize) -> usize {
        budget.min(free.saturating_sub(margin).saturating_sub(reserve))
    }
    /// A returned prompt can free some of the initial reserve, but never raise the weights above their requested cap.
    fn restore_budget_limit(requested: usize, initial: usize, reserve: usize) -> usize {
        requested.min(initial.saturating_add(reserve))
    }
    /// Frees the GPUs and everything uploaded to them; the next `get` opens them again from the environment. For a
    /// server that changes models: call it once the model that used them is dropped.
    pub fn free() {
        // Runs from `Drop` too: after a worker panicked (a lost device) the locks are poisoned, and a second panic
        // here would abort the process instead of letting the first error end it.
        let mut on = OPEN.lock().unwrap_or_else(|e| e.into_inner());
        // The expert cache's arena is the old device's.
        TIER_UNIT.store(0, std::sync::atomic::Ordering::Relaxed);
        tier_set(None);
        *DEV.lock().unwrap_or_else(|e| e.into_inner()) = Dev::default();
        *on = None;
        // A load that never sets one (before the architecture is known) keeps the other families' old budget.
        MARGIN.lock().unwrap_or_else(|e| e.into_inner()).clear();
        *RESERVE.lock().unwrap_or_else(|e| e.into_inner()) = 0;
        *RESERVE_VK.lock().unwrap_or_else(|e| e.into_inner()) = 0;
    }
    /// The share of `free` bytes of VRAM that `STRATA_DS_GPU_FRACTION` gives to the weights: one value, or
    /// `small,large` with `small` for a card that has less than 8 GB free.
    fn gpu_fraction(v: &str, free: usize) -> f64 {
        let f: Vec<f64> = v.split(',').filter_map(|p| p.trim().parse().ok()).collect();
        match f[..] { [small, large] => if free < 8 << 30 { small } else { large }, [v] => v, _ => 0.8 }
    }
    /// Free VRAM GPU 0 keeps after the plain weights for the decode state, the KV growth and the prefill scratch.
    /// Those buffers are allocated outside the weight budget, so the reserve is checked against live free VRAM.
    const STATE_RESERVE: usize = 768 << 20;
    /// Whether `len` more plain-weight bytes fit GPU 0's budget and still leave `STATE_RESERVE` free there.
    fn plain_first_fits(bytes: usize, len: usize, budget: usize, free: usize) -> bool {
        bytes.saturating_add(len) <= budget && free >= len.saturating_add(STATE_RESERVE)
    }
    /// The GPU a new stacked expert tensor goes to: the one with the smallest share of its budget already promised.
    fn least_promised(promised: &[usize], budgets: &[usize]) -> Option<usize> {
        let frac = |d: usize| promised[d] as f64 / budgets[d].max(1) as f64;
        (0..promised.len()).min_by(|&a, &b| frac(a).total_cmp(&frac(b)))
    }
    // Give each card its share of the routed layers using the space left after the dense
    // weights. Match local shared experts first, then assign only the overflow elsewhere.
    fn expert_cards(local: &[Option<usize>], free: &[usize]) -> Vec<usize> {
        let total: u128 = free.iter().map(|&b| b as u128).sum();
        if total == 0 { return vec![]; }
        let mut used = vec![0; free.len()];
        let mut quota = vec![0; free.len()];
        let (mut sum, mut assigned) = (0u128, 0);
        for (i, &bytes) in free.iter().enumerate() {
            sum += bytes as u128 * local.len() as u128;
            let end = ((sum + total / 2) / total) as usize;
            quota[i] = end - assigned;
            assigned = end;
        }
        let mut cards = local.to_vec();
        for card in &mut cards {
            if let Some(d) = *card {
                if used[d] < quota[d] { used[d] += 1; } else { *card = None; }
            }
        }
        let mut spare = quota.iter().zip(used).enumerate()
            .flat_map(|(d, (q, u))| std::iter::repeat_n(d, q - u));
        cards.into_iter().map(|d| d.unwrap_or_else(|| spare.next().unwrap())).collect()
    }

    #[test]
    fn deepseek_experts_follow_shared_weights_within_cache_shares() {
        let local = [Some(0), Some(0), Some(1), Some(1)];
        assert_eq!(expert_cards(&local, &[8, 8]), [0, 0, 1, 1]);
        assert_eq!(expert_cards(&local, &[4, 12]), [0, 1, 1, 1]);
        assert_eq!(expert_cards(&local, &[0, 8]), [1; 4]);
        assert_eq!(expert_cards(&[None, Some(1), Some(0)], &[4, 4, 4]), [2, 1, 0]);
        assert!(expert_cards(&local, &[0, 0]).is_empty());
    }

    // Staged weights have no device until the copy. Upload them beside the resident
    // matrices so one staged expert does not break the fused batch on secondary GPUs.
    fn batch_card(flexible: bool, ids: impl Iterator<Item = Option<u32>>) -> Option<usize> {
        let mut card = None;
        for id in ids {
            let id = id?;
            if flexible && id == STAGED { continue; }
            let d = if id == STAGED { 0 } else { gpu_of(id) };
            if card.is_some_and(|c| c != d) { return None; }
            card = Some(d);
        }
        Some(card.unwrap_or(0))
    }

    #[test]
    fn deepseek_staging_follows_the_resident_gpu() {
        let secondary = Some(1 << SHIFT);
        let stage = Some(STAGED);
        assert_eq!(batch_card(false, [stage, secondary].into_iter()), None);
        assert_eq!(batch_card(true, [stage, secondary, stage].into_iter()), Some(1));
        assert_eq!(batch_card(true, [stage, stage].into_iter()), Some(0));
        assert_eq!(batch_card(true, [secondary, Some(0)].into_iter()), None);
        assert_eq!(batch_card(true, [secondary, None].into_iter()), None);
    }

    type PlacedShape = (usize, u32, usize, usize);
    #[derive(Default)]
    struct PlacedLru {
        // Ties use scan order. Each unpinned slot has exactly one entry.
        buckets: std::collections::HashMap<PlacedShape, std::collections::BTreeSet<(u64, usize)>>,
    }
    impl PlacedLru {
        fn oldest(&self, shape: PlacedShape, cutoff: u64) -> Option<usize> {
            let &(age, slot) = self.buckets.get(&shape)?.first()?;
            (age <= cutoff).then_some(slot)
        }
    }

    // Build an LRU heap only on the first eviction of a shape in a large batch.
    // The device lock keeps slot indices stable. Hits and replacements change the
    // timestamp, so a stale entry cannot evict a matrix this batch will read.
    #[derive(Default)]
    struct Victims {
        heaps: std::collections::HashMap<(u32, usize, usize), std::collections::BinaryHeap<std::cmp::Reverse<(u64, usize)>>>,
    }
    impl Victims {
        fn oldest(&mut self, shape: (u32, usize, usize), slots: &[(u32, usize, u64, f32)],
                  cutoff: u64, matches: impl Fn(u32, usize) -> bool) -> Option<usize> {
            use std::cmp::Reverse;
            let heap = self.heaps.entry(shape).or_insert_with(|| {
                let entries: Vec<_> = slots.iter().enumerate().filter_map(|(i, &(id, key, age, _))| {
                    matches(id, key).then_some(Reverse((age, i)))
                }).collect();
                entries.into()
            });
            while let Some(&Reverse((age, i))) = heap.peek() {
                if age > cutoff { break; }
                if slots[i].2 == age { return Some(i); }
                heap.pop();
            }
            None
        }
    }

    #[test]
    fn deepseek_large_prefill_preserves_live_slots_and_lru_order() {
        let mut slots: Vec<_> = (0..512).map(|i| (i, i as usize, (i * 13 % 512) as u64, 1.0)).collect();
        let mut index = Victims::default();
        for now in 513u64..1100 {
            let cutoff = (now - 96).min(512);
            let shape = (now % 2) as u32;
            let matches = |id: u32, key: usize| id % 2 == shape && key % 7 != 0;
            let expected = slots.iter().enumerate().filter(|(_, s)| s.2 <= cutoff && matches(s.0, s.1))
                .min_by_key(|(_, s)| s.2).map(|(i, _)| i);
            let got = index.oldest((shape, 64, 128), &slots, cutoff, matches);
            assert_eq!(got, expected);
            if let Some(i) = got { slots[i].2 = now; }
            slots[now as usize % 512].2 = now;
        }
    }

    #[derive(Debug)]
    pub(in crate::deepseek) struct Snapshot {
        slots: Vec<(u32, usize, u64, f32)>,
        now: u64,
        lookups: u64,
    }

    #[derive(Debug)]
    pub(in crate::deepseek) enum GroupReady {
        /// One GPU: grouped prefill runs without split cache replay.
        SingleCard,
        /// Multi-GPU split with a full, replayable LRU pool.
        Ready(Snapshot),
        /// Multi-GPU split cannot group; carries the user-facing reason.
        Disabled(&'static str),
    }

    // A split can change the fused vs per-matrix decode path when an expert
    // moves to another card. Replay only a stable, fully allocated LRU pool.
    pub(in crate::deepseek) fn snapshot(min_bytes: usize) -> GroupReady {
        let Some(dev) = get() else { return GroupReady::Disabled("no GPU device"); };
        let mut d = dev.lock().unwrap();
        snapshot_of(
            &mut d,
            min_bytes,
            std::env::var_os("STRATA_DS_LFU").is_some(),
            std::env::var_os("STRATA_DS_NOEVICT").is_some(),
        )
    }

    fn snapshot_of(d: &mut Dev, min_bytes: usize, lfu: bool, noevict: bool) -> GroupReady {
        if d.parts.len() < 2 { return GroupReady::SingleCard; }
        d.reclaim();
        if noevict { return GroupReady::Disabled("STRATA_DS_NOEVICT is set"); }
        if lfu { return GroupReady::Disabled("STRATA_DS_LFU is set"); }
        if !d.pinned.is_empty() { return GroupReady::Disabled("pinned expert slots are active"); }
        if d.lending { return GroupReady::Disabled("expert slots are lent to another prompt"); }
        if min_bytes == 0 { return GroupReady::Disabled("the model has no expert matrices"); }
        if (0..d.parts.len()).any(|i| d.expert_fits(i, min_bytes)) {
            return GroupReady::Disabled("the expert cache still has allocation capacity");
        }
        GroupReady::Ready(Snapshot { slots: d.exs.clone(), now: d.now, lookups: d.lookups })
    }

    // Route the same IDs in the order of ungrouped prefill, using the real
    // eviction policy. Finish physical restoration before the first decode kernel.
    pub(in crate::deepseek) fn restore_order(saved: Snapshot, layers: &[[Mat; 3]], ne: usize, order: &[Vec<usize>]) {
        let start = std::time::Instant::now();
        let mut d = get().unwrap().lock().unwrap();
        if !replay_order(&mut d, saved, layers, ne, order) { return; }
        let changed = d.pending.len();
        let bytes = materialize(&mut d, layers, ne);
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            eprintln!("DS_LRU replayed {} batches pending {} restored {} bytes {} ms {:.1}",
                order.len(), d.pending.len(), changed - d.pending.len(), bytes, start.elapsed().as_secs_f64() * 1e3);
        }
    }

    fn replay_order(d: &mut Dev, saved: Snapshot, layers: &[[Mat; 3]], ne: usize, order: &[Vec<usize>]) -> bool {
        // A KV allocation may have released slots. Never reinstate a freed buffer.
        if !d.exs.iter().map(|s| s.0).eq(saved.slots.iter().map(|s| s.0)) {
            eprintln!("DS_LRU pool changed");
            return false;
        }
        d.placed_lru = None;
        let physical = std::mem::replace(&mut d.exs, saved.slots);
        d.ex = d.exs.iter().enumerate().map(|(i, s)| (s.1, i)).collect();
        d.now = saved.now;
        d.lookups = saved.lookups;
        for (tensors, ids) in layers.iter().cycle().zip(order) {
            let before = d.now;
            let mut victims = Victims::default();
            for &e in ids {
                for stack in tensors {
                    let m = stack.expert_host(e, ne);
                    d.expert_before(m.data, m.ty, m.rows, m.cols, m.scale, true, before, Some(&mut victims), true);
                }
            }
        }
        let Dev { exs, pending, .. } = &mut *d;
        for (actual, logical) in physical.iter().zip(exs.iter()) {
            if actual.1 != logical.1 { pending.insert(logical.0); }
        }
        true
    }

    // Only the final occupants need copies. Walk mapped stacks in storage order,
    // without dereferencing raw cache keys or touching the replayed LRU clocks.
    // The normal prefetch helper would re-enter the device lock here.
    fn materialize(d: &mut Dev, layers: &[[Mat; 3]], ne: usize) -> usize {
        if d.pending.is_empty() { return 0; }
        let mut jobs = Vec::with_capacity(d.pending.len());
        for stack in layers.iter().flatten() {
            for e in 0..ne {
                let m = stack.expert_host(e, ne);
                if let Some(&slot) = d.ex.get(&(m.data.as_ptr() as usize)) {
                    let id = d.exs[slot].0;
                    if d.pending.contains(&id) { jobs.push((id, m)); }
                }
            }
        }
        jobs.sort_unstable_by_key(|(_, m)| m.data.as_ptr() as usize);
        let prefetch = !crate::weights::preloaded() && std::env::var_os("STRATA_DS_NOPREFETCH").is_none();
        let mut bytes = 0;
        let mut rest = jobs.as_slice();
        while !rest.is_empty() {
            let mut size = 0;
            let mut count = 0;
            for (_, m) in rest {
                if count > 0 && size + m.data.len() > SLOT { break; }
                if prefetch { crate::weights::will_need(m.data.as_ptr() as usize, m.data.len()); }
                count += 1;
                size += m.data.len();
            }
            for &(id, m) in &rest[..count] {
                // A failed copy stays pending, never a hit on stale bytes.
                if d.refill(id, m.data, m.scale) { bytes += m.data.len(); }
            }
            rest = &rest[count..];
        }
        bytes
    }

    /// One lock for the whole layer. The indices are consumed after all lookups finish,
    /// so the usual 96-lookup eviction delay alone cannot protect a large prefill batch.
    pub(in crate::deepseek) fn routed<'a>(tensors: [Mat<'a>; 3], ne: usize, ids: impl Iterator<Item = usize>, share: f32)
        -> (Vec<(usize, [Mat<'a>; 3], bool)>, usize)
    {
        let mut dev = get().map(|d| d.lock().unwrap());
        let mut victims = (ids.size_hint().0 >= 8).then(Victims::default);
        let before = dev.as_ref().map_or(0, |d| d.now);
        let group = (tensors[0].data.as_ptr() as usize, tensors.iter().map(|m| m.data.len()).sum());
        let mut lookup = |m: &mut Mat, evict| {
            if let Some(d) = dev.as_mut() {
                d.group = Some(group);
                m.gpu = d.expert_before(m.data, m.ty, m.rows, m.cols, m.scale, evict, before, victims.as_mut(), false);
            }
        };
        let mut misses = 0;
        let mut batch: Vec<_> = ids.map(|e| {
            let mut mats = tensors.map(|t| t.expert_host(e, ne));
            for m in &mut mats { lookup(m, share == 0.0); }
            let miss = mats.iter().any(|m| m.gpu.is_none());
            misses += usize::from(miss);
            (e, mats, miss)
        }).collect();
        let mut left = (share * misses as f32).round() as usize;
        for (_, mats, cpu) in &mut batch {
            if !*cpu { continue; }
            if left > 0 {
                left -= 1;
                for m in mats { m.gpu = None; }
            } else {
                *cpu = false;
                for m in mats {
                    if m.gpu.is_none() {
                        lookup(m, true);
                        m.gpu.get_or_insert(STAGED);
                    }
                }
            }
        }
        (batch, misses)
    }

    // Both backends address a matrix as base + uint64(id) * stride. The common
    // divisor lets separately allocated matrices share one launch even across 4 GiB.
    fn expert_offsets(ptrs: &[u64]) -> Option<(u64, usize, Vec<i32>)> {
        let base = *ptrs.iter().min()?;
        let gcd = |mut a: u64, mut b: u64| { while b != 0 { (a, b) = (b, a % b); } a };
        let stride = ptrs.iter().fold(0, |g, &p| gcd(g, p - base)).max(1);
        let ids = ptrs.iter().map(|&p| i32::try_from((p - base) / stride).ok()).collect::<Option<_>>()?;
        Some((base, stride.try_into().ok()?, ids))
    }

    #[test]
    fn scattered_expert_addresses() {
        let ptrs = [0x2_0000_0100, 0x100, 0x200];
        let (base, stride, ids) = expert_offsets(&ptrs).unwrap();
        for (ptr, id) in ptrs.into_iter().zip(ids) { assert_eq!(ptr, base + id as u64 * stride as u64); }
        assert_eq!(expert_offsets(&[42]), Some((42, 1, vec![0])));
        assert!(expert_offsets(&[0, 1, 1 << 32]).is_none());
    }

    /// The coldest slot `(position, gpu, uses)` on `gpu` (any GPU when None): the victim `Dev::admit` overwrites.
    fn coldest(slots: impl Iterator<Item = (usize, usize, f32)>, gpu: Option<usize>, count: f32,
               eligible: impl Fn(usize) -> bool) -> Option<(usize, usize, f32)> {
        let mut best = None;
        for (p, device, freq) in slots {
            // Skip tensor lookups for slots that cannot win. Keep the first slot on ties.
            if count <= freq + 1.0 || best.is_some_and(|(_, _, f)| freq >= f)
                || gpu.is_some_and(|g| device != g) || !eligible(p) { continue; }
            best = Some((p, device, freq));
            if freq == 0.0 { break; }
        }
        best
    }
    #[test]
    fn layers_spread_over_the_gpus_by_promised_share() {
        let gb = 1usize << 30;
        assert_eq!(least_promised(&[0, 0], &[40 * gb, 40 * gb]), Some(0));
        assert_eq!(least_promised(&[gb, 0], &[40 * gb, 40 * gb]), Some(1));
        // The bigger budget takes the next layer at the same bytes promised.
        assert_eq!(least_promised(&[gb, gb], &[10 * gb, 40 * gb]), Some(1));
        assert_eq!(least_promised(&[], &[]), None);
        // Placing 8 equal layers on two equal budgets alternates, 4 each.
        let mut p = [0usize; 2];
        for _ in 0..8 { let d = least_promised(&p, &[40 * gb, 40 * gb]).unwrap(); p[d] += gb; }
        assert_eq!(p, [4 * gb, 4 * gb]);
    }
    #[test]
    fn admit_victims_stay_on_one_gpu() {
        let slots = [(0, 0, 5.0), (1, 1, 1.0), (2, 0, 2.0)];
        assert_eq!(coldest(slots.into_iter(), None, 2.0, |_| true), None);
        assert_eq!(coldest(slots.into_iter(), None, 4.0, |p| p != 1), Some((2, 0, 2.0)));
        assert_eq!(coldest(slots.into_iter(), None, 10.0, |_| true), Some((1, 1, 1.0)));
        assert_eq!(coldest(slots.into_iter(), Some(0), 10.0, |_| true), Some((2, 0, 2.0)));
        assert_eq!(coldest(slots.into_iter(), Some(3), 10.0, |_| true), None);
    }
    fn plain_first_enabled_from(v: Option<&str>) -> bool { v.is_some_and(|v| v != "0") }
    fn plain_first_enabled() -> bool { plain_first_enabled_from(std::env::var("STRATA_DS_PLAIN_FIRST").ok().as_deref()) }
    #[test]
    fn gpu_fraction_takes_one_value_or_a_pair() {
        let gb = |n: usize| n << 30;
        assert_eq!([gpu_fraction("", gb(4)), gpu_fraction("0.9", gb(4)), gpu_fraction("x", gb(4))], [0.8, 0.9, 0.8]);
        assert_eq!([gpu_fraction("0.6,0.9", gb(4)), gpu_fraction("0.6, 0.9", gb(11))], [0.6, 0.9]);
    }
    #[test]
    fn plain_first_reserves_the_state() {
        let budget = 1 << 30;
        assert!(plain_first_fits(0, 100, budget, 100 + STATE_RESERVE));
        assert!(!plain_first_fits(0, 100, budget, 100 + STATE_RESERVE - 1)); // free VRAM too low
        assert!(!plain_first_fits(budget, 100, budget, 1 << 40));            // budget full
    }
    #[test]
    fn plain_first_env_zero_is_off() {
        assert!(!plain_first_enabled_from(None));
        assert!(!plain_first_enabled_from(Some("0")));
        assert!(plain_first_enabled_from(Some("1")));
    }
    /// `--vram-margin` caps each part's weight budget at `free - margin`; without one the fraction's budget stands
    /// (the other model families keep theirs). An architecture's reserve comes off first, so the buffers allocated
    /// after the budget keep their room too.
    #[test]
    fn budget_leaves_the_vram_margin_free() {
        let mib = 1 << 20;
        // The fraction's budget when it already leaves the margin free.
        assert_eq!(capped_budget(6 << 30, 8 << 30, 512 * mib, 0), 6 << 30);
        // Capped by the margin: free less 512 MB, as `--vram-margin 512` should.
        assert_eq!(capped_budget(8 << 30, 8 << 30, 512 * mib, 0), (8 << 30) - 512 * mib);
        // No margin given: the budget stands.
        assert_eq!(capped_budget(8 << 30, 8 << 30, 0, 0), 8 << 30);
        // A card with less free VRAM than the margin: no weight budget rather than a negative one.
        assert_eq!(capped_budget(1 << 30, 256 * mib, 512 * mib, 0), 0);
        // The reserve comes off on top of the margin, whether the fraction's budget or the cap binds.
        assert_eq!(capped_budget(5 << 30, 8 << 30, 512 * mib, 1 << 30), 5 << 30);
        assert_eq!(capped_budget(8 << 30, 8 << 30, 512 * mib, 1 << 30), (8 << 30) - 512 * mib - (1 << 30));
        assert_eq!(capped_budget(8 << 30, 8 << 30, 0, 1 << 30), 7 << 30);
        // A reserve and margin larger than free VRAM: no weight budget, not a wrapped one.
        assert_eq!(capped_budget(8 << 30, 1 << 30, 512 * mib, 1 << 30), 0);
    }
    /// Gemma 4, Kolibri and Raon have a measured reserve that grows with `--ctx` and the chunk; the architectures
    /// without one keep the budget `free - margin`, which no `--ctx` or chunk changes.
    #[test]
    fn measured_reserves_cover_the_measured_points() {
        let mib = 1usize << 20;
        // (arch, ctx, chunk, MiB measured outside the budget): each estimate must cover its measurement.
        for (arch, ctx, chunk, got) in [("gemma4", 8192, 256, 83), ("gemma4", 16384, 1024, 134), ("gemma4", 32768, 256, 83),
            (crate::kolibri::ARCH, 8192, 1024, 332), (crate::kolibri::ARCH, 16384, 1024, 370),
            (crate::raon::ARCH, 8192, 256, 104), (crate::raon::ARCH, 16384, 1024, 174)] {
            let est = super::reserve_for(arch, ctx, chunk);
            assert!(est >= got * mib && est <= 2 * got * mib, "{arch} ctx {ctx} chunk {chunk}: {} MiB for {got}", est / mib);
        }
        // Not measured yet: 0, the fraction's room alone.
        for arch in ["glm5-next", "deepseek41", crate::hy4::ARCH, crate::gigachat4::ARCH, crate::inkling2::ARCH] {
            assert_eq!(super::reserve_for(arch, 65536, 4096), 0, "{arch}");
        }
        // The formula's shape: fixed + per_chunk_token * chunk + per_ctx_token * ctx.
        assert_eq!(super::reserve_for("", 0, 0), 0);
        // NemoChonk's buffers are Vulkan's alone (`reserve_vulkan_for`): nothing for CUDA and HIP.
        assert_eq!(super::reserve_for(crate::nemochonk::ARCH, 65536, 4096), 0);
        assert_eq!(super::card_prompt_reserve(1 << 18, 1024), 1280 * mib + (272 << 10) * 1024 + (13 << 10) * (1 << 18));
        assert_eq!(super::card_prompt_reserve(65536, 16384), 1280 * mib + (272 << 10) * 16384 + (13 << 10) * 65536);
        assert_eq!(super::reserve_vulkan_for("gemma4", 1 << 18, false), 0);
    }
    /// The public setter `Engine::own_reserve` calls reaches the same value `open` reads into `capped_budget`, and
    /// a run that never sets one keeps 0.
    #[test]
    fn dev_set_reserve_reaches_the_budget() {
        let mib = 1 << 20;
        assert_eq!(reserve(), 0);
        super::dev_set_reserve(768 * mib);
        assert_eq!(reserve(), 768 * mib);
        assert_eq!(capped_budget(8 << 30, 8 << 30, 512 * mib, reserve()), (8 << 30) - 512 * mib - 768 * mib);
        // The Vulkan-only part counts on a Vulkan device alone.
        super::dev_set_reserve_vulkan(256 * mib);
        assert_eq!([reserve_on("vulkan"), reserve_on("cuda"), reserve_on("hip")], [1024 * mib, 768 * mib, 768 * mib]);
        super::dev_set_reserve(0);
        super::dev_set_reserve_vulkan(0);
        assert_eq!(reserve_on("vulkan"), 0);
    }
    #[test]
    fn prompt_room_excludes_vram_usage_already_counted_at_open() {
        let mib = 1 << 20;
        let free = 15300 * mib;
        let opened_used = 500 * mib;
        let reserve = 650 * mib;
        assert_eq!(Dev::room_from_usage(free, opened_used, opened_used, reserve), free - reserve);
        assert_eq!(Dev::room_from_usage(free, opened_used, opened_used + 200 * mib, reserve), free - reserve - 200 * mib);
        assert_eq!(Dev::room_from_usage(free, opened_used, opened_used - 100 * mib, reserve), free - reserve);
    }
    #[test]
    fn expert_scratch_of_a_chunk_covers_every_routing() {
        // NemoChonk's widths, 10 picks of 512 experts: all pairs on ten experts, spread evenly, or one use here and there.
        let (nt, k, ne, dims) = (8192, 10, 512, (768, 4096, 768));
        let even = vec![nt * k / ne; ne];
        let ten: Vec<usize> = vec![nt; k];
        let mut odd = vec![1; ne - 9];
        odd.extend([nt - 57; 9]);
        odd[0] += nt * k - odd.iter().sum::<usize>();
        for f8 in [false, true] {
            let room = relu2_room(nt, k, ne, dims, f8);
            for uses in [&even, &ten, &odd] {
                assert_eq!(uses.iter().sum::<usize>(), nt * k);
                let tiles: usize = uses.iter().flat_map(|&n| (0..n).step_by(MAX_PAIRS).map(move |a| (n - a).min(MAX_PAIRS).div_ceil(crate::backend::GEMM_BM))).sum();
                let took: usize = relu2_sizes(8 * tiles, nt * k, MAX_PAIRS, nt, k, 1, dims, f8, false).iter().map(|s| s.next_multiple_of(16)).sum();
                assert!(took <= room && room - took < 1 << 20, "{took} of {room}");
            }
        }
    }
    #[test]
    fn prompt_rows_count_only_what_the_card_caches_grow_by() {
        let mut d = Dev { free0: 4 << 30, ..Default::default() };
        d.parts.push(test_part(crate::expert_cache::tests::portions_stub(4 << 30, |_, _| Ok(()), |_, _, _| (), |_, _| ()), 0));
        let step = d.parts[0].be.bind_granule();
        let rows = |n: usize| [(1, 1024, false, n), (2, 512, false, n), (3, 512, true, n)];
        // A first prompt: every range up to its last row, rounded up to the driver's granule; the host's do not count.
        assert_eq!(d.rows_growth(&rows(20000)), (20000 * 1024usize).next_multiple_of(step) + (20000 * 512usize).next_multiple_of(step));
        // A follow-up turn: what has memory is in the heap's usage.
        assert!(d.rows_ensure(&rows(20000), 1 << 20, 0).unwrap());
        assert_eq!(d.rows_growth(&rows(20000)), 0);
        // The narrower rows still fit in their last step.
        assert_eq!(d.rows_growth(&rows(20000 + step / 1024)), step);
    }
    #[test]
    fn heap_upload_keeps_host_bytes_when_the_model_exceeds_ram() {
        // A load-time repack lives on the heap; the CPU paths read it after the upload. With `fits_ram` false, `cold`
        // (MADV_DONTNEED) would zero-fill its pages.
        let empty = || Buf::new(0, 0, ());
        let mut d = Dev::default();
        d.parts.push(Part { index: 0, be: crate::expert_cache::tests::copy_stub(|_, _| Ok(())), ts: vec![], x: empty(), y: empty(),
            stage: empty(), bytes: 0, budget: 1 << 30, room: 1 << 30, device: 0, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()), free_ts: Default::default(), arena: vec![], dense: None });
        let heap: Vec<u8> = (0..4usize << 20).map(|i| (i % 251) as u8 + 1).collect();
        crate::weights::NO_FIT.set(true);
        let src = [0u8; 64];
        let id = d.upload_heap(&src, &heap, GgmlType::F32, 1024, 1024, 1.0);
        crate::weights::NO_FIT.set(false);
        assert!(id.is_some());
        assert!(heap.iter().enumerate().all(|(i, &b)| b == (i % 251) as u8 + 1), "heap bytes dropped after the upload");
    }
    #[test]
    fn a_second_model_of_the_file_shares_the_copy_of_a_repacked_matrix() {
        // Each model repacks a tensor onto a heap of its own; the copy in VRAM is found under the tensor in the file.
        let empty = || Buf::new(0, 0, ());
        let mut d = Dev::default();
        d.parts.push(Part { index: 0, be: crate::expert_cache::tests::copy_stub(|_, _| Ok(())), ts: vec![], x: empty(), y: empty(),
            stage: empty(), bytes: 0, budget: 1 << 30, room: 1 << 30, device: 0, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()), free_ts: Default::default(), arena: vec![], dense: None });
        let (tensor, other) = ([0u8; 64], [0u8; 64]);
        let first: Vec<u8> = (0..4usize << 20).map(|i| (i % 251) as u8 + 1).collect();
        let id = d.upload_heap(&tensor, &first, GgmlType::F32, 1024, 1024, 1.0);
        assert!(id.is_some());
        let bytes = d.bytes();
        let second = first.clone();
        assert_eq!(d.upload_heap(&tensor, &second, GgmlType::F32, 1024, 1024, 1.0), id, "a second upload of one tensor");
        assert_eq!(d.bytes(), bytes, "VRAM grew for a tensor that is already there");
        // Another tensor gets a copy of its own, also when its repack lands on the first one's heap bytes.
        assert_ne!(d.upload_heap(&other, &first, GgmlType::F32, 1024, 1024, 1.0), id);
        assert!(d.bytes() > bytes);
    }
    #[test]
    fn expert_group_is_consumed_on_a_cache_hit() {
        let mut d = Dev::default();
        let data = vec![0u8; 8];
        let k = data.as_ptr() as usize;
        d.ex.insert(k, 0);
        d.exs.push((0, k, 1, 1.0));
        assert_eq!(d.expert_grouped((0x1000, 64), &data, GgmlType::F32, 0, 0, 1.0, false), Some(0));
        assert!(d.group.is_none());
    }
    #[test]
    fn placed_lru_matches_scan() {
        use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
        let mut d = Dev { now: 1024, ..Default::default() };
        let fail = Arc::new(AtomicBool::new(false));
        let words: Vec<_> = (0u32..2048).map(u32::to_le_bytes).collect();
        let matrix = |i: usize| Mat { data: &words[i], ty: GgmlType::F32, rows: 1, cols: 1,
            scale: 1.0, gpu: None, cpu: false };
        for device in 0..2 {
            let reject = fail.clone();
            let be = crate::expert_cache::tests::copy_stub(move |src, _| {
                anyhow::ensure!(!reject.load(Ordering::Relaxed) && src.len() == 4, "failed copy");
                Ok(())
            });
            let empty = || Buf::new(0, 0, ());
            let mut ts = vec![];
            for i in 0..256 {
                let pos = d.exs.len();
                let id = (device as u32) << SHIFT | i;
                let key = words[pos].as_ptr() as usize;
                ts.push(GpuTensor::new(GgmlType::F32, 1, 1, Buf::new(pos as u64 * 8, 4, ())));
                d.ex.insert(key, pos);
                d.exs.push((id, key, pos as u64 / 3, 1.0));
            }
            d.parts.push(Part { index: device, be, ts, x: empty(), y: empty(), stage: empty(), bytes: 1024,
                budget: 1024, room: 0, device, hits: 0, fills: 0, scr: Mutex::new(empty()), slots: Mutex::new(empty()),
                free_ts: Default::default(), arena: vec![], dense: None });
        }
        let shape = |card| (card, GgmlType::F32 as u32, 1, 1);
        let mut rng = 9u32;
        for i in 0..10000 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            let card = (rng >> 31) as usize;
            let cutoff = if i % 11 == 0 { 0 } else { d.now - 95 };
            let scan = d.exs.iter().enumerate().filter(|(_, s)| gpu_of(s.0) == card
                && s.2 <= cutoff && !d.pinned.contains(&s.1)).min_by_key(|(_, s)| s.2).map(|(p, _)| p);
            assert_eq!(d.placed_oldest(shape(card), cutoff), scan);
            assert_eq!(d.placed_oldest((card, 0, 2, 1), cutoff), None);
            d.placed_expert(&matrix(512 + card * 512 + rng as usize % 512), card, true);
            match i {
                16 => d.pin(&words[2000], GgmlType::F32, 1, 1, 1., 99999),
                64 => d.unpin(&words[2000]),
                512 => { assert_eq!(d.release(0, 64), 64); }
                1024 => {
                    let saved = Snapshot { slots: d.exs.clone(), now: d.now, lookups: d.lookups };
                    d.placed_expert(&matrix(1800), 0, true);
                    assert!(replay_order(&mut d, saved, &[], 0, &[]));
                    assert!(d.placed_lru.is_none());
                }
                _ => {}
            }
        }
        let mut jobs = [(matrix(1801), 0), (matrix(1802), 1)];
        fail.store(true, Ordering::Relaxed);
        d.placed_many(&mut jobs);
        for (m, _) in &jobs { assert_eq!(m.gpu, Some(STAGED)); assert!(!d.resident(m.data)); }
        fail.store(false, Ordering::Relaxed);
        d.placed_many(&mut jobs);
        for (m, card) in &jobs { assert_eq!(gpu_of(m.gpu.unwrap()), *card); assert!(d.resident(m.data)); }
        let mut fresh = [(matrix(1811), 1), (matrix(1812), 0)];
        d.placed_many(&mut fresh);
        for (m, card) in &fresh { assert_eq!(gpu_of(m.gpu.unwrap()), *card); assert!(d.resident(m.data)); }
    }
    #[test]
    fn split_replay_restores_payloads_and_decode_uploads() {
        use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
        const NE: usize = 64;
        let data: Vec<_> = (0u32..(6 * NE) as u32).flat_map(u32::to_le_bytes).collect();
        let stack = |i: usize| Mat { data: &data[i*NE*4..(i+1)*NE*4], ty: GgmlType::F32, rows: NE,
            cols: 1, cpu: false, gpu: None, scale: (i + 1) as f32 };
        let layers = [[stack(0), stack(1), stack(2)], [stack(3), stack(4), stack(5)]];
        let order: Vec<Vec<usize>> = [0, 0, 17, 13, 29, 28, 6, 21].map(|start| (start..start+32).collect()).into();
        let grouped = [0, 2, 4, 6, 1, 3, 5, 7];
        // A full two-card pool. Each copy records the source bytes at the
        // destination address, independently of the cache's lookup table.
        let make = || {
            let mut d = Dev { now: 512, lookups: 512, ..Dev::default() };
            let mem = Arc::new(Mutex::new(vec![vec![]; 192]));
            let fail = Arc::new(AtomicBool::new(false));
            for device in 0..2 {
                let bytes = mem.clone();
                let reject = fail.clone();
                let be = crate::expert_cache::tests::copy_stub(move |src, addr| {
                    anyhow::ensure!(!reject.load(Ordering::Relaxed), "injected failure");
                    bytes.lock().unwrap()[addr as usize] = src.to_vec();
                    Ok(())
                });
                let mut ts = vec![];
                for i in 0..96 {
                    let pos = d.exs.len();
                    let id = (device as u32) << SHIFT | i;
                    ts.push(GpuTensor::new(GgmlType::F32, 1, 1, Buf::new(pos as u64, 4, ())));
                    d.ex.insert(pos, pos);
                    d.exs.push((id, pos, pos as u64, 1.0));
                }
                let empty = || Buf::new(0, 0, ());
                d.parts.push(Part { index: device, be, ts, x: empty(), y: empty(), stage: empty(), bytes: 384, budget: 384, room: 0,
                    device, hits: 0, fills: 0, scr: Mutex::new(empty()), slots: Mutex::new(empty()), free_ts: Default::default(), arena: vec![], dense: None });
            }
            (d, mem, fail)
        };
        let prefill = |d: &mut Dev, schedule: &[usize]| {
            let saved = Snapshot { slots: d.exs.clone(), now: d.now, lookups: d.lookups };
            for &step in schedule {
                let mut victims = Victims::default();
                let before = d.now;
                for &e in &order[step] {
                    for stack in layers[step % 2] {
                        let m = stack.expert_host(e, NE);
                        d.expert_before(m.data, m.ty, 1, 1, m.scale, true, before, Some(&mut victims), false).unwrap();
                    }
                }
            }
            saved
        };
        let (mut main, expected, _) = make();
        prefill(&mut main, &[0, 1, 2, 3, 4, 5, 6, 7]);
        let (mut fixed, actual, fail) = make();
        let saved = prefill(&mut fixed, &grouped);
        let card = |d: &Dev, k: usize| d.ex.get(&k).map(|&p| gpu_of(d.exs[p].0));
        let moved = main.ex.keys().filter(|&&k| fixed.ex.contains_key(&k) && card(&main, k) != card(&fixed, k)).count();
        assert!(moved > 0, "grouped order must change placement");
        // The arithmetic path depends on whether six experts can run on
        // one card. Compare identical requests resident in both schedules.
        let dispatch = |d: &Dev| {
            let mut paths = Vec::new();
            for stacks in layers {
                for start in 0..=NE-6 {
                    let ids: Option<Vec<_>> = (start..start+6).flat_map(|e| stacks.map(|m| m.expert_host(e, NE)))
                        .map(|m| d.ex.get(&(m.data.as_ptr() as usize)).map(|&p| d.exs[p].0)).collect();
                    paths.push(ids.map(|ids| batch_card(true, ids.into_iter().map(Some)).is_some()));
                }
            }
            paths
        };
        let baseline = dispatch(&main);
        let changed = baseline.iter().zip(dispatch(&fixed))
            .filter(|(a, b)| a.is_some() && b.is_some() && **a != *b).count();
        assert!(changed > 0, "grouping alone must change fusion eligibility in this fixture");
        assert!(replay_order(&mut fixed, saved, &layers, NE, &order));
        assert_eq!(dispatch(&fixed), baseline);
        assert_eq!(main.exs, fixed.exs);
        assert_eq!(main.ex, fixed.ex);
        let pending = fixed.pending.len();
        assert!(pending > 0);
        fail.store(true, Ordering::Relaxed);
        assert_eq!(materialize(&mut fixed, &layers, NE), 0);
        assert_eq!(fixed.pending.len(), pending);
        fail.store(false, Ordering::Relaxed);
        assert_eq!(materialize(&mut fixed, &layers, NE), pending * 4);
        assert!(fixed.pending.is_empty());
        assert_eq!(materialize(&mut fixed, &layers, NE), 0);
        assert_eq!(*actual.lock().unwrap(), *expected.lock().unwrap());
        for &(id, ..) in &main.exs { assert_eq!(fixed.tensor(id).scale, main.tensor(id).scale); }

        let (mut lazy, _, _) = make();
        let saved = prefill(&mut lazy, &grouped);
        assert!(replay_order(&mut lazy, saved, &layers, NE, &order));
        let decode = |d: &mut Dev| {
            for p in &mut d.parts { p.fills = 0; p.hits = 0; }
            let mut steps = vec![];
            for t in 0..128 {
                let mut ids = vec![];
                for (il, stacks) in layers.iter().enumerate() {
                    for e in [6 + (t % 24) + il * 15, (17 * t + il) % NE] {
                        for stack in stacks {
                            let m = stack.expert_host(e, NE);
                            ids.push(d.expert(m.data, m.ty, 1, 1, m.scale, true).unwrap());
                        }
                    }
                }
                steps.push((ids, d.parts.iter().map(|p| (p.hits, p.fills)).collect::<Vec<_>>()));
            }
            steps
        };
        let reference = decode(&mut main);
        assert_eq!(decode(&mut fixed), reference);
        assert_eq!(main.exs, fixed.exs);
        assert_eq!(*actual.lock().unwrap(), *expected.lock().unwrap());
        let old = decode(&mut lazy);
        let uploads = |d: &Dev| d.parts.iter().map(|p| p.fills).sum::<u64>();
        assert_eq!(old.iter().map(|s| &s.0).collect::<Vec<_>>(), reference.iter().map(|s| &s.0).collect::<Vec<_>>());
        assert!(uploads(&lazy) > uploads(&main));
        eprintln!("split stub moved {moved} changed_dispatch {changed} pending {pending} decode uploads main {} lazy {} fixed {}", uploads(&main), uploads(&lazy), uploads(&fixed));
    }

    #[test]
    fn replay_hit_ages_the_slot_without_exposing_pending_bytes() {
        let mut d = Dev::default();
        let data = [0u8; 8];
        let k = data.as_ptr() as usize;
        d.ex.insert(k, 0);
        d.exs.push((0, k, 1, 1.0));
        d.now = 8;
        d.pending.insert(0);
        assert!(!d.resident(&data));
        assert_eq!(d.expert_before(&data, GgmlType::F32, 1, 2, 1.0, true, 8, None, true), Some(0));
        assert_eq!(d.exs[0], (0, k, 9, 2.0));
        assert!(!d.resident(&data));
        d.pending.remove(&0);
        assert!(d.resident(&data));
    }

    #[cfg(test)]
    struct HipStub {
        next: std::sync::atomic::AtomicU64,
        chunks: Mutex<Vec<(u64, usize)>>,
        writes: Option<std::sync::Arc<Mutex<std::collections::BTreeMap<u64, Vec<u8>>>>>,
        fail: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }
    #[cfg(test)]
    impl HipStub {
        fn new() -> Box<dyn Backend> {
            Box::new(HipStub {
                next: std::sync::atomic::AtomicU64::new(0x1_0000_0000),
                chunks: Mutex::new(vec![]),
                writes: None,
                fail: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            })
        }
        fn with_log(
            base: u64,
            writes: std::sync::Arc<Mutex<std::collections::BTreeMap<u64, Vec<u8>>>>,
            fail: std::sync::Arc<std::sync::atomic::AtomicBool>,
        ) -> Box<dyn Backend> {
            Box::new(HipStub {
                next: std::sync::atomic::AtomicU64::new(base),
                chunks: Mutex::new(vec![]),
                writes: Some(writes),
                fail,
            })
        }
    }
    #[cfg(test)]
    impl Backend for HipStub {
        fn name(&self) -> &'static str { "hip" }
        fn device(&self) -> String { "hip stub".into() }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
            let n = bytes.max(1);
            let at = self.next.fetch_add(n.next_multiple_of(2 << 20) as u64, std::sync::atomic::Ordering::Relaxed);
            self.chunks.lock().unwrap().push((at, n));
            Ok(Buf::new(at, n, ()))
        }
        fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
            anyhow::ensure!(!self.fail.load(std::sync::atomic::Ordering::Relaxed), "injected failure");
            let at = dst.addr() + off as u64;
            let in_chunk = self.chunks.lock().unwrap().iter().any(|&(base, len)| {
                at >= base && at.saturating_add(src.len() as u64) <= base.saturating_add(len as u64)
            });
            anyhow::ensure!(in_chunk, "htod target outside allocated HIP chunk");
            if let Some(writes) = &self.writes {
                writes.lock().unwrap().insert(at, src.to_vec());
            }
            Ok(())
        }
        fn dtoh(&self, _src: &Buf, _off: usize, _dst: &mut [u8]) -> anyhow::Result<()> { Ok(()) }
        fn dtod(&self, _a: &Buf, _b: usize, _c: &Buf, _d: usize, _e: usize) -> anyhow::Result<()> { Ok(()) }
        fn memset(&self, _dst: &Buf) -> anyhow::Result<()> { Ok(()) }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
        fn sync(&self) -> anyhow::Result<()> { Ok(()) }
        fn host_mailbox(&self, _words: usize) -> anyhow::Result<(Buf, *mut u32)> {
            anyhow::bail!("host_mailbox unsupported in HipStub")
        }
        fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
        fn kv_rows(&self) -> bool { true }
        fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
        fn graph(&self, _k: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
        fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemm_dense(&self, _w: &crate::backend::GpuTensor, _n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemv(&self, _w: &crate::backend::GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { Ok(()) }
        fn gemvn(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemvq(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
        fn dequant(&self, _w: &crate::backend::GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32, _xq: u64, _res: u64) -> anyhow::Result<()> { Ok(()) }
        fn argmax_rows(&self, _x: u64, _n: usize, _r: usize, _o: u64) -> anyhow::Result<()> { Ok(()) }
        fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn rope_pairs(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _st: u64, _b: f32, _lo: usize, _hi: usize) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_rope_kv(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _n: usize, _r: usize, _e: f32, _p: usize, _nr: usize, _st: u64, _b: f32, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { Ok(()) }
        fn add(&self, _x: u64, _y: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_silu(&self, _q: u64, _s: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn deltanet(&self, y: u64, s: u64, b: u64, g: u64, d: u64, a: u64, o: u64, nk: usize, nv: usize, i: bool, dk: usize, dv: usize, sc: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
            let _ = (y, s, b, g, d, a, o, nk, nv, i, dk, dv, sc, t, ych, snap, nsnap);
            Ok(())
        }
        fn conv_seq(&self, _q: u64, _s: u64, _w: u64, _y: u64, _c: usize, _k: usize, _t: usize, _snap: u64, _ns: usize) -> anyhow::Result<()> { Ok(()) }
        fn dflash2_conv(&self, _x: u64, _dw: u64, _b: u64, _o: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _p: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _st: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine_seq(&self, _x: u64, _ye: u64, _wt: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
        fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _st: u64, _hd: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _p: u64, _st: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wt: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
        fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wt: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _st: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _st: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
    }

    #[test]
    fn snapshot_matches_hip_arena_capacity() {
        const MIB: usize = 1 << 20;
        let empty = || Buf::new(0, 0, ());
        let make_hip = |budget: usize| {
            let mut d = Dev { arena_override: Some(true), ..Dev::default() };
            for device in 0..2 {
                d.parts.push(Part { index: device, be: HipStub::new(), ts: vec![], x: empty(), y: empty(), stage: empty(),
                    bytes: 0, budget, room: 0, device, hits: 0, fills: 0, scr: Mutex::new(empty()), slots: Mutex::new(empty()),
                    free_ts: Default::default(), arena: vec![], dense: None });
            }
            assert!(d.arena_on_part(0));
            assert!(d.parts[0].be.host_mailbox(1).is_err());
            d
        };
        let mat3m = vec![0u8; 3 * MIB];
        // Case 1 (false-full on HIP): allocating one 3 MiB matrix allocates a 64 MiB arena chunk and charges the full
        // 64 MiB to `p.bytes`, leaving `budget - bytes == 0` while 61 MiB remain usable inside `p.arena.last()`.
        let mut d = make_hip(64 * MIB);
        assert!(d.upload_expert(0, &mat3m, GgmlType::F32, 768, 1024, 1.0).is_some());
        assert!(d.upload_expert(1, &mat3m, GgmlType::F32, 768, 1024, 1.0).is_some());
        assert_eq!((d.parts[0].bytes, d.parts[1].bytes), (64 * MIB, 64 * MIB));
        assert!(matches!(snapshot_of(&mut d, 3 * MIB, false, false), GroupReady::Disabled("the expert cache still has allocation capacity")));
        // Fill the remaining 20 × 3 MiB slots per card (63 MiB used, 1 MiB tail left in each 64 MiB chunk).
        for _ in 0..20 {
            assert!(d.upload_expert(0, &mat3m, GgmlType::F32, 768, 1024, 1.0).is_some());
            assert!(d.upload_expert(1, &mat3m, GgmlType::F32, 768, 1024, 1.0).is_some());
        }
        assert!(matches!(snapshot_of(&mut d, 3 * MIB, false, false), GroupReady::Ready(_)));
        // Mixed-size check: a smaller 512 KiB matrix still fits in the 1 MiB chunk tail, so `min_bytes = 512 KiB`
        // keeps the pool classified as capable of growth even when 3 MiB matrices do not fit.
        assert!(matches!(snapshot_of(&mut d, 512 << 10, false, false), GroupReady::Disabled("the expert cache still has allocation capacity")));

        // Case 2 (false-not-full on HIP): 67 MiB budget leaves 3 MiB uncharged after the 64 MiB chunk (63 MiB used),
        // which is >= 2.5 MiB nominally, yet `chunk_size(3 MiB, 2.5 MiB)` rounds down to 2 MiB and returns None.
        let mut d2 = make_hip(67 * MIB);
        for _ in 0..21 {
            assert!(d2.upload_expert(0, &mat3m, GgmlType::F32, 768, 1024, 1.0).is_some());
            assert!(d2.upload_expert(1, &mat3m, GgmlType::F32, 768, 1024, 1.0).is_some());
        }
        let mat25 = 5 * MIB / 2;
        assert!(d2.parts[0].budget.saturating_sub(d2.parts[0].bytes) >= mat25);
        assert!(!d2.expert_fits(0, mat25) && !d2.expert_fits(1, mat25));
        assert!(matches!(snapshot_of(&mut d2, mat25, false, false), GroupReady::Ready(_)));
        // With arenas disabled (`STRATA_DS_ARENA=0`), the same 3 MiB remaining budget fits a 2.5 MiB plain allocation.
        d2.arena_override = Some(false);
        assert!(d2.expert_fits(0, mat25) && d2.expert_fits(1, mat25));
        assert!(matches!(snapshot_of(&mut d2, mat25, false, false), GroupReady::Disabled("the expert cache still has allocation capacity")));
    }

    #[test]
    fn hip_arena_grouped_replay_restores_routed_payloads() {
        use std::collections::BTreeMap;
        use std::io::Write;
        use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
        const MIB: usize = 1 << 20;
        const NE: usize = 56;
        const ROWS: usize = 72;
        const COLS: usize = 128;
        const SLOT_BYTES: usize = ROWS * COLS * 4; // 36,864 B: 113 slots in a 4 MiB chunk with a 28 KiB tail.
        const SLOTS_PER_CARD: usize = (4 * MIB) / SLOT_BYTES;
        assert_eq!(SLOTS_PER_CARD, 113);

        let fnv64 = |bytes: &[u8]| {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        };
        let total_mats = 6 * NE;
        let mut raw = vec![0u8; total_mats * SLOT_BYTES];
        let mut mat_fps = Vec::with_capacity(total_mats);
        for m in 0..total_mats {
            let slot = &mut raw[m * SLOT_BYTES..(m + 1) * SLOT_BYTES];
            let mut v = (m as u32 + 1).wrapping_mul(0x9e37_79b9);
            for w in slot.chunks_exact_mut(4) {
                v = v.wrapping_mul(1664525).wrapping_add(1013904223);
                w.copy_from_slice(&v.to_le_bytes());
            }
            mat_fps.push(fnv64(slot));
        }
        let raw_fp = fnv64(&raw);

        // Back weights with a read-only file mapping so `weights::cold()` (`MADV_DONTNEED`) cannot zero pages
        // when `fits_ram()` is false. Exercise `NO_FIT = true` explicitly and verify source integrity afterward.
        struct TempFile(std::path::PathBuf);
        impl Drop for TempFile {
            fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
        }
        struct NoFitGuard;
        impl Drop for NoFitGuard {
            fn drop(&mut self) { crate::weights::NO_FIT.set(false); }
        }
        let tmp_path = std::env::temp_dir().join(format!(
            "rs-hip-replay-{}-{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        let _tmp = TempFile(tmp_path.clone());
        {
            let mut f = std::fs::File::create(&tmp_path).expect("create hip fixture file");
            f.write_all(&raw).expect("write hip fixture file");
            f.sync_all().expect("sync hip fixture file");
        }
        drop(raw);
        let ro = std::fs::File::open(&tmp_path).expect("open hip fixture file");
        let mmap = unsafe { memmap2::Mmap::map(&ro).expect("mmap hip fixture file") };
        let data: &[u8] = &mmap;
        assert_eq!(fnv64(data), raw_fp);
        let key_fp: std::collections::HashMap<usize, u64> = (0..total_mats)
            .map(|m| (data[m * SLOT_BYTES..].as_ptr() as usize, mat_fps[m]))
            .collect();

        crate::weights::NO_FIT.set(true);
        let _no_fit = NoFitGuard;

        // Exact `swiglu_chunk` eligibility predicate (`mat.rs`: requires unit scales and one common card).
        let swiglu_eligible = |mats: &[Mat]| {
            batch_card(true, mats.iter().map(|m| if m.scale == 1.0 { m.gpu } else { None })).is_some()
        };

        let run_case = |unit_scale: bool| {
            let stack = |i: usize| Mat {
                data: &data[i * NE * SLOT_BYTES..(i + 1) * NE * SLOT_BYTES],
                ty: GgmlType::F32, rows: NE * ROWS, cols: COLS, cpu: false, gpu: None,
                scale: if unit_scale { 1.0 } else { (i + 1) as f32 },
            };
            let layers = [[stack(0), stack(1), stack(2)], [stack(3), stack(4), stack(5)]];
            // Include both 28-expert batches (driving pool evictions) and 6-expert batches (small enough for
            // single-card `swiglu_chunk` fusion to flip during the actual schedules when `unit_scale` is true).
            let order: Vec<Vec<usize>> = [
                (0, 28), (3, 28), (18, 28), (12, 28), (26, 28), (22, 6), (7, 6), (19, 28),
            ].into_iter()
                .map(|(start, count)| (0..count).map(|k| (start + k) % NE).collect())
                .collect();
            let grouped = [0, 2, 4, 6, 1, 3, 5, 7];

            let make = || {
                let mut d = Dev { arena_override: Some(true), ..Dev::default() };
                let mem = Arc::new(Mutex::new(BTreeMap::new()));
                let fail = Arc::new(AtomicBool::new(false));
                let empty = || Buf::new(0, 0, ());
                // Budget 5 MiB per card: allocates one 4 MiB arena chunk (113 slots, 28 KiB tail), leaving 1 MiB
                // uncharged. Nominal `budget - bytes == 1 MiB >= SLOT_BYTES`, yet `chunk_size(1 MiB, SLOT_BYTES)` is None.
                for device in 0..2 {
                    let be = HipStub::with_log(0x1_0000_0000 * (device as u64 + 1), mem.clone(), fail.clone());
                    d.parts.push(Part {
                        index: device, be, ts: vec![], x: empty(), y: empty(), stage: empty(),
                        bytes: 0, budget: 5 * MIB, room: 0, device, hits: 0, fills: 0,
                        scr: Mutex::new(empty()), slots: Mutex::new(empty()),
                        free_ts: Default::default(), arena: vec![], dense: None,
                    });
                }
                // Populate the pool through real routed lookups, checking mid-fill (false-full guard) and post-fill
                // (false-not-full 2 MiB rounding fix).
                let mut populated = 0usize;
                for e in 0..NE {
                    for stacks in &layers {
                        for stack in stacks {
                            let m = stack.expert_host(e, NE);
                            let before = d.now;
                            assert!(d.expert_before(m.data, m.ty, m.rows, m.cols, m.scale, true, before, None, false).is_some());
                            populated += 1;
                            if populated == 2 {
                                assert_eq!((d.parts[0].bytes, d.parts[1].bytes), (4 * MIB, 4 * MIB));
                                assert!(matches!(
                                    snapshot_of(&mut d, SLOT_BYTES, false, false),
                                    GroupReady::Disabled("the expert cache still has allocation capacity")
                                ));
                            }
                        }
                    }
                    if d.exs.len() == 2 * SLOTS_PER_CARD && d.now >= 240 { break; }
                }
                assert_eq!(d.exs.len(), 2 * SLOTS_PER_CARD);
                for p in &d.parts {
                    assert_eq!(p.bytes, 4 * MIB);
                    assert!(p.budget.saturating_sub(p.bytes) >= SLOT_BYTES);
                }
                assert!(!d.expert_fits(0, SLOT_BYTES) && !d.expert_fits(1, SLOT_BYTES));
                (d, mem, fail)
            };

            let run_schedule = |d: &mut Dev, schedule: &[usize]| {
                let mut step_fused = vec![false; order.len()];
                let mut step_sub6 = vec![Vec::new(); order.len()];
                for &step in schedule {
                    let mut victims = Victims::default();
                    let before = d.now;
                    let mut resolved = Vec::with_capacity(order[step].len() * 3);
                    for &e in &order[step] {
                        for stack in layers[step % 2] {
                            let mut m = stack.expert_host(e, NE);
                            let id = d.expert_before(m.data, m.ty, m.rows, m.cols, m.scale, true, before, Some(&mut victims), false).unwrap();
                            assert_ne!(id, STAGED, "routed eviction must succeed on populated HIP arena pool");
                            m.gpu = Some(id);
                            resolved.push(m);
                        }
                    }
                    step_fused[step] = swiglu_eligible(&resolved);
                    step_sub6[step] = resolved.chunks_exact(18).map(swiglu_eligible).collect();
                }
                (step_fused, step_sub6)
            };

            let (mut main, expected, _) = make();
            assert!(matches!(snapshot_of(&mut main, SLOT_BYTES, false, false), GroupReady::Ready(_)));
            let (main_fused, main_sub6) = run_schedule(&mut main, &[0, 1, 2, 3, 4, 5, 6, 7]);

            let (mut fixed, actual, fail) = make();
            let GroupReady::Ready(saved) = snapshot_of(&mut fixed, SLOT_BYTES, false, false) else {
                panic!("expected HIP arena pool with unallocatable 1 MiB remainder to be Ready");
            };
            let (grp_fused, grp_sub6) = run_schedule(&mut fixed, &grouped);

            let card = |d: &Dev, k: usize| d.ex.get(&k).map(|&p| gpu_of(d.exs[p].0));
            let moved = main.ex.keys().filter(|&&k| fixed.ex.contains_key(&k) && card(&main, k) != card(&fixed, k)).count();
            assert!(moved > 0, "grouped order must change card placement on HIP arena pool");

            let post_swiglu = |d: &Dev| {
                let mut paths = Vec::new();
                for stacks in layers {
                    for start in 0..=NE - 6 {
                        let mats: Option<Vec<Mat>> = (start..start + 6)
                            .flat_map(|e| stacks.map(|m| m.expert_host(e, NE)))
                            .map(|mut m| {
                                let &p = d.ex.get(&(m.data.as_ptr() as usize))?;
                                m.gpu = Some(d.exs[p].0);
                                Some(m)
                            })
                            .collect();
                        paths.push(mats.map(|ms| swiglu_eligible(&ms)));
                    }
                }
                paths
            };
            let baseline = post_swiglu(&main);
            if unit_scale {
                let sched_diff = main_fused.iter().zip(&grp_fused).filter(|(a, b)| a != b).count()
                    + main_sub6.iter().flatten().zip(grp_sub6.iter().flatten()).filter(|(a, b)| a != b).count();
                let post_diff = baseline.iter().zip(post_swiglu(&fixed))
                    .filter(|(a, b)| a.is_some() && b.is_some() && **a != *b).count();
                assert!(sched_diff > 0, "unit-scale grouping must change swiglu_chunk eligibility during scheduled batches");
                assert!(post_diff > 0, "unit-scale grouping must change post-schedule swiglu_chunk eligibility before replay");
            } else {
                assert!(main_fused.iter().all(|&x| !x) && grp_fused.iter().all(|&x| !x), "non-unit scales must decline swiglu_chunk");
                assert!(baseline.iter().flatten().all(|&x| !x), "non-unit scales must decline post-schedule swiglu_chunk");
            }

            assert!(replay_order(&mut fixed, saved, &layers, NE, &order));
            assert_eq!(post_swiglu(&fixed), baseline);
            assert_eq!(fixed.exs, main.exs);
            assert_eq!(fixed.ex, main.ex);
            assert_eq!((fixed.now, fixed.lookups), (main.now, main.lookups));
            let pending = fixed.pending.len();
            assert!(pending > 0);
            fail.store(true, Ordering::Relaxed);
            assert_eq!(materialize(&mut fixed, &layers, NE), 0);
            assert_eq!(fixed.pending.len(), pending);
            fail.store(false, Ordering::Relaxed);
            assert_eq!(materialize(&mut fixed, &layers, NE), pending * SLOT_BYTES);
            assert!(fixed.pending.is_empty());
            assert_eq!(materialize(&mut fixed, &layers, NE), 0);
            assert_eq!(actual.lock().unwrap().len(), 2 * SLOTS_PER_CARD);
            assert_eq!(*actual.lock().unwrap(), *expected.lock().unwrap());
            for &(id, key, ..) in &main.exs {
                assert_eq!(fixed.tensor(id).scale, main.tensor(id).scale);
                let bytes = &actual.lock().unwrap()[&fixed.tensor(id).ptr];
                assert_eq!(fnv64(bytes), key_fp[&key], "restored slot payload must match original source bytes");
            }

            let subsequent = |d: &mut Dev| {
                for p in &mut d.parts { p.fills = 0; p.hits = 0; }
                let mut steps = vec![];
                for t in 0..64 {
                    let mut ids = vec![];
                    for (il, stacks) in layers.iter().enumerate() {
                        for e in [(t * 5 + il * 11) % NE, (t * 13 + il * 7 + 3) % NE] {
                            for stack in stacks {
                                let m = stack.expert_host(e, NE);
                                ids.push(d.expert(m.data, m.ty, m.rows, m.cols, m.scale, true).unwrap());
                            }
                        }
                    }
                    steps.push((ids, d.parts.iter().map(|p| (p.hits, p.fills)).collect::<Vec<_>>()));
                }
                steps
            };
            assert_eq!(subsequent(&mut fixed), subsequent(&mut main));
            assert_eq!(fixed.exs, main.exs);
            assert_eq!(*actual.lock().unwrap(), *expected.lock().unwrap());
            assert_eq!(fnv64(data), raw_fp, "file-backed source weights must remain intact after MADV_DONTNEED");
        };

        // Run both unit-scale (actual `swiglu_chunk` eligibility during and after schedules) and non-unit-scale
        // (distinct scale restoration across all 226 arena slots).
        run_case(true);
        run_case(false);
    }

    #[test]
    fn snapshot_reclaims_freed_bytes_and_checks_all_gates() {
        const MIB: usize = 1 << 20;
        let empty = || Buf::new(0, 0, ());
        let part = |device: usize, bytes: usize, budget: usize| Part {
            index: device, be: crate::expert_cache::tests::copy_stub(|_, _| Ok(())), ts: vec![], x: empty(), y: empty(),
            stage: empty(), bytes, budget, room: 0, device, hits: 0, fills: 0, scr: Mutex::new(empty()), slots: Mutex::new(empty()),
            free_ts: Default::default(), arena: vec![], dense: None,
        };
        // Single GPU always returns SingleCard (groups without split replay), even with free capacity.
        let mut one = Dev::default();
        one.parts.push(part(0, 0, 8 * MIB));
        assert!(matches!(snapshot_of(&mut one, 2 * MIB, false, false), GroupReady::SingleCard));

        // Two-GPU pool appears full, but pending freed bytes on GPU 0 restore capacity once reclaimed.
        let mut d = Dev::default();
        d.parts.push(part(0, 8 * MIB, 8 * MIB));
        d.parts.push(part(1, 8 * MIB, 8 * MIB));
        d.freed.store(4 * MIB, std::sync::atomic::Ordering::Relaxed);
        assert!(matches!(snapshot_of(&mut d, 2 * MIB, false, false), GroupReady::Disabled("the expert cache still has allocation capacity")));
        assert_eq!(d.parts[0].bytes, 4 * MIB, "snapshot must run reclaim before checking expert_fits");
        assert_eq!(d.freed.load(std::sync::atomic::Ordering::Relaxed), 0);

        // Once GPU 0 is genuinely full, snapshot succeeds and checks all permanent/state gates.
        d.parts[0].bytes = 8 * MIB;
        assert!(matches!(snapshot_of(&mut d, 2 * MIB, false, false), GroupReady::Ready(_)));
        assert!(matches!(snapshot_of(&mut d, 0, false, false), GroupReady::Disabled("the model has no expert matrices")));
        assert!(matches!(snapshot_of(&mut d, 2 * MIB, false, true), GroupReady::Disabled("STRATA_DS_NOEVICT is set")));
        assert!(matches!(snapshot_of(&mut d, 2 * MIB, true, false), GroupReady::Disabled("STRATA_DS_LFU is set")));
        d.lending = true;
        assert!(matches!(snapshot_of(&mut d, 2 * MIB, false, false), GroupReady::Disabled("expert slots are lent to another prompt")));
        d.lending = false;
        d.pinned.insert(0x1000);
        assert!(matches!(snapshot_of(&mut d, 2 * MIB, false, false), GroupReady::Disabled("pinned expert slots are active")));
        d.pinned.clear();
        assert!(matches!(snapshot_of(&mut d, 2 * MIB, false, false), GroupReady::Ready(_)));
    }

    /// The pool pins and unpins its slots for as long as it runs: `ts` must not grow with the swaps, and every hole
    /// at the end is reclaimed. Drives the helpers `Dev::pin`/`unpin` use, on the vectors alone (no device).
    #[test]
    fn a_pool_swap_reuses_its_ts_position_and_reclaims_the_tail() {
        let (mut ts, mut free) = (vec![], FreeTs::new());
        let t = |i: u64| GpuTensor::new(GgmlType::F32, 1, 1, Buf::new(0x1000 + 8 * i, 8, ()));
        for i in 0..5 { take_ts(&mut ts, &mut free, t(i)); }
        assert_eq!(ts.len(), 5);
        // The order a top-only shrink gets wrong: 3 and 1 free while 4 is still live.
        give_ts(&mut ts, &mut free, 3);
        give_ts(&mut ts, &mut free, 1);
        assert_eq!((ts.len(), free.iter().copied().collect::<Vec<_>>()), (5, vec![1, 3]), "holes under a live tail stay");
        give_ts(&mut ts, &mut free, 4);
        assert_eq!((ts.len(), free.iter().copied().collect::<Vec<_>>()), (3, vec![1]), "the tail run 4, 3 is reclaimed");
        // The lowest hole is reused, so the high ones stay free for the next tail reclaim.
        assert_eq!(take_ts(&mut ts, &mut free, t(9)), 1);
        assert_eq!((ts.len(), ts[1].ptr, free.len()), (3, 0x1000 + 72, 0));
        // The tail goes as soon as its slot is freed, with no holes left behind.
        give_ts(&mut ts, &mut free, 2);
        assert_eq!((ts.len(), free.len()), (2, 0), "the tail shrinks");
        // A pool that drains ends at its starting size.
        give_ts(&mut ts, &mut free, 0);
        give_ts(&mut ts, &mut free, 1);
        assert!(ts.is_empty() && free.is_empty(), "the pool ends at its starting size");
    }

    /// A second `give_ts` of one position is a caller bug that would hand it out twice. It is ignored rather than
    /// raised: `unpin_all` runs from `Drop`, where a panic aborts. Debug builds flag it.
    #[test]
    fn a_duplicate_give_ts_does_not_hand_the_position_out_twice() {
        let (mut ts, mut free) = (vec![], FreeTs::new());
        let t = |i: u64| GpuTensor::new(GgmlType::F32, 1, 1, Buf::new(0x1000 + 8 * i, 8, ()));
        take_ts(&mut ts, &mut free, t(0));
        give_ts(&mut ts, &mut free, 0);
        // The second give is ignored: run it on a fresh set so a debug_assert here does not abort the test process.
        let mut ignored = FreeTs::new();
        ignored.insert(0);
        assert!(!ignored.insert(0), "a duplicate insert reports itself");
        assert_eq!(ignored.len(), 1);
    }

    /// Take the whole layers closest to this card's share of the remaining plain weights.
    fn layer_room(layers: &mut &[usize], budget: usize, total: usize) -> usize {
        let bytes: usize = layers.iter().sum();
        let target = (bytes as u128 * budget as u128 / total.max(1) as u128) as usize;
        let mut room = 0;
        while let Some((&size, rest)) = layers.split_first() {
            let next = room + size;
            if next > budget || next.abs_diff(target) > target.abs_diff(room) { break; }
            room = next;
            *layers = rest;
        }
        room
    }

    #[test]
    fn deepseek_splits_plain_weights_inside_the_budget() {
        let mut layers = &[6, 4][..];
        assert_eq!(layer_room(&mut layers, 16, 36), 6);
        assert_eq!(layer_room(&mut layers, 20, 20), 4);
        assert!(layers.is_empty());
        let mut layers = &[10, 10, 10][..];
        assert_eq!(layer_room(&mut layers, 0, 0), 0);
        assert_eq!(layer_room(&mut layers, 16, 20), 10);
    }

    fn open(layer_bytes: Option<&[usize]>) -> Option<Dev> {
        // Unset or 0: every matvec runs on the CPU.
        if std::env::var("STRATA_DS_GPU").map_or(true, |v| v == "0") { return None; }
        let kind = std::env::var("STRATA_DS_BACKEND").ok();
        let ids: Vec<usize> = std::env::var("STRATA_DS_DEVICES").ok()
            .map(|v| v.split(',').filter_map(|d| d.trim().parse().ok()).collect()).filter(|v: &Vec<usize>| !v.is_empty()).unwrap_or(vec![0]);
        // `STRATA_DS_GPU_EXPERTS` is the absolute weight budget in GB (plain weights and expert cache). Unset:
        // `STRATA_DS_GPU_FRACTION` of free VRAM (80% by default, 90% for GLM), which keeps the old defaults on a
        // 12 GB card and uses most of an 80 GB one. A pair `small,large` gives a card with less than 8 GB free its
        // own share: Inkling 2 sets 0.6,0.9, because at 0.9 such a card has no room left to stage a routed expert.
        let gb: Option<f64> = std::env::var("STRATA_DS_GPU_EXPERTS").ok().and_then(|v| v.parse().ok());
        let fracs = std::env::var("STRATA_DS_GPU_FRACTION").unwrap_or_else(|_| if layer_bytes.is_some() { "0.8,0.95".into() } else { String::new() });
        let frac = |free: usize| gpu_fraction(&fracs, free);
        let mut bes = vec![];
        for &d in &ids {
            match crate::backend::open(kind.as_deref(), d) {
                Ok(be) => bes.push(be),
                Err(e) => { crate::say!("GPU {d}: {e:#}; running without it"); return None; }
            }
        }
        let free: Vec<usize> = bes.iter().map(|b| b.mem_info().map_or(1, |m| m.0.max(1))).collect();
        let used0 = bes.first().and_then(|b| b.mem_used()).unwrap_or(0);
        let total: usize = free.iter().sum();
        let mut cache_limit = 0;
        let mut parts = bes.into_iter().zip(&free).enumerate().map(|(i, (be, &f))| {
            // `--vram-margin` of the caller: every allocation on the device from here on, these buffers included, keeps
            // that much free. State, K/V and prompt scratch come later and live outside the budget.
            if crate::backend::margin_floor() { be.set_vram_margin(margin_of(i)); }
            // Room for a prefill chunk of activations and outputs, so row batches reuse them instead of allocating per expert.
            let (x, y, stage) = (be.alloc(4 * SCRATCH).ok()?, be.alloc(4 * SCRATCH).ok()?, be.alloc(STAGE).ok()?);
            let budget = match gb {
                Some(g) => (g * 1e9 * f as f64 / total as f64) as usize,
                None => (f.saturating_sub(56 << 20) as f64 * frac(f)) as usize,
            };
            // `--vram-margin` of the caller, when it gave one: that much of this device stays free beyond the weights.
            // The architecture's reserve (K/V, state, prompt scratch) stays free on top of it.
            let reserve = reserve_on(be.name());
            let requested = budget;
            let budget = capped_budget(requested, f, margin_of(i), reserve);
            if i == 0 { cache_limit = restore_budget_limit(requested, budget, reserve); }
            let device = ids[i];
            crate::say!("GPU {device}: {:.0} MiB free, weight budget {:.0} MiB (margin {:.0}, reserve {:.0})",
                f as f64 / 1048576.0, budget as f64 / 1048576.0, margin_of(i) as f64 / 1048576.0, reserve as f64 / 1048576.0);
            // Room for the plain weights before moving on to the next GPU: what is free, less the expert cache and a margin.
            // `STRATA_DS_ROOM_GB` sets that room by hand (DeepSeek keeps a layer's plain weights on one GPU, so this
            // splits the layers between the cards).
            let room = std::env::var("STRATA_DS_ROOM_GB").ok().and_then(|v| v.parse::<f64>().ok())
                .map_or(f.saturating_sub(budget + (768 << 20)), |g| (g * 1e9) as usize);
            Some(Part { index: i, device, hits: 0, fills: 0, be, ts: vec![], x, y, stage, bytes: 0, budget, room, scr: Mutex::new(Buf::new(0, 0, ())), slots: Mutex::new(Buf::new(0, 0, ())), free_ts: FreeTs::new(), arena: vec![], dense: None })
        }).collect::<Option<Vec<_>>>()?;
        // The budget includes both plain weights and experts. At 95% the space outside it can be
        // smaller than a single layer, which would otherwise send every layer to the last GPU.
        if let Some(mut layers) = layer_bytes.filter(|_| std::env::var_os("STRATA_DS_ROOM_GB").is_none()) {
            let mut total = parts.iter().map(|p| p.budget).sum();
            for p in &mut parts {
                p.room = layer_room(&mut layers, p.budget, total);
                total -= p.budget;
            }
        }
        Some(Dev { parts, deepseek: layer_bytes.is_some(), free0: free.first().copied().unwrap_or(0), used0, cache_limit, ..Default::default() })
    }
    /// One buffer for sections of these byte sizes, and the offset of each (a multiple of 16): the part's scratch,
    /// grown when short. Not zeroed: every caller uploads a section or has a kernel write all of it before reading.
    /// The calls run one at a time under the `Dev` lock, and each reads its results back before returning.
    fn bytes_of<T: Copy>(v: &[T]) -> &[u8] { unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) } }
    /// Whether `relu2_core` runs experts of these matrices on 8-bit float cooperative matrices (`moe_f8`).
    fn moe_f8(be: &dyn Backend, up: &Mat, down: &Mat) -> bool {
        up.ty == GgmlType::MXFP4 && down.ty == GgmlType::MXFP4 && up.cols % 64 == 0 && down.cols % 64 == 0 && up.rows % 8 == 0 && down.rows % 8 == 0
            && be.moe_f8_ok()
    }
    pub(crate) fn sections(p: &Part, sizes: &[usize]) -> Option<(Buf, Vec<usize>)> {
        let mut n = 0;
        // 16-byte sections: float4 loads (deltanet_seq)
        let offs = sizes.iter().map(|s| { n += s.next_multiple_of(16); n - s.next_multiple_of(16) }).collect();
        let mut scr = p.scr.lock().unwrap();
        if scr.len() < n { *scr = Buf::new(0, 0, ()); *scr = big_alloc(&*p.be, n).ok()?; }
        Some((scr.clone(), offs))
    }
    /// The expert cache's VRAM on a Vulkan card whose prompts borrow it (`Dev::tier_open`). The cache's slots come
    /// from the lowest free addresses, so what a prompt borrows is the arena's end. One buffer per expert matrix
    /// instead left free VRAM in holes that a large buffer could not use, and the driver then put it in system memory.
    ///
    /// The arena is one address range with memory bound under it in portions (after Basalt's segmented `ExpertCache`):
    /// its end goes back to the driver (`give_back`), which has the room for a prompt's buffers and the session's rows
    /// then, and is bound again as far as the card has room (`grow`). A slot may span two portions.
    pub(crate) struct SlotArena {
        range: std::sync::Arc<dyn crate::backend::Portions>,
        /// Free ranges of what is bound (address, bytes), ascending, merged.
        free: crate::gpu_arena::FreeRanges,
        /// The card's free bytes and heap usage at open and what stays free (`Dev::room_left`).
        free0: usize, used0: usize, keep: usize,
    }
    const SLOT_ALIGN: usize = crate::gpu_arena::SLOT_ALIGN;
    /// The bytes of a portion of the arena: binding or unbinding one took under 0.25 ms on an RX 9070 XT.
    const PORTION: usize = crate::gpu_arena::DEFAULT_PORTION;
    /// What stays free of the card's room when the arena grows after a prompt: a decode step's buffers.
    const DECODE_ROOM: usize = 256 << 20;
    impl SlotArena {
        /// An arena over `range`: what is bound of it is free.
        fn new(range: std::sync::Arc<dyn crate::backend::Portions>, free0: usize, used0: usize, keep: usize) -> SlotArena {
            let free = crate::gpu_arena::FreeRanges::with_initial(range.addr(), range.bound(), SLOT_ALIGN);
            SlotArena { range, free, free0, used0, keep }
        }
        /// The bytes this process may still take on the card, by its own count (`Dev::room_left`).
        fn room(&self, be: &dyn Backend) -> usize {
            be.mem_used().map_or(usize::MAX, |u| Dev::room_from_usage(self.free0, self.used0, u, self.keep))
        }
        /// Bind portions at the range's end while the card has room for them beside `leave` bytes. The room is this
        /// process's count, which sees a free at once, and the kernel driver's, which sees it a moment later: where only
        /// the second lacks it, it is waited for (`FREE_SETTLE` in all).
        fn grow(&mut self, be: &dyn Backend, leave: usize) {
            let r = self.range.clone();
            let (free0, used0, keep) = (self.free0, self.used0, self.keep);
            let (from, done) = crate::gpu_arena::grow_portions(
                &*r,
                be,
                |b| b.mem_used().map_or(usize::MAX, |u| Dev::room_from_usage(free0, used0, u, keep)),
                leave,
                keep,
            );
            if let Err(e) = done { crate::detail!("expert cache: the arena stays at {} MiB: {e:#}", r.bound() >> 20); }
            if r.bound() > from { self.give(r.addr() + from as u64, r.bound() - from); }
        }
        /// Where the bound part ends once its last portions, `want` bytes or more, are gone; not below `floor`.
        fn end_without(&self, want: usize, floor: usize) -> usize {
            crate::gpu_arena::end_without_portions(self.range.bound(), self.range.portion(), want, floor)
        }
        /// The slots' bytes that must leave the arena before `want` bytes of portions can go from its end.
        fn over_by(&self, want: usize) -> usize {
            crate::gpu_arena::over_by_bytes(self.range.bound(), self.free_bytes(), self.range.portion(), want)
        }
        /// Give portions at the range's end that hold no slot back to the driver, until `want` bytes are gone or none
        /// is left. Returns the bytes given back.
        fn give_back(&mut self, want: usize) -> usize {
            let r = self.range.clone();
            let (base, bound) = (r.addr(), r.bound());
            let Some(tail) = self.free.tail_offset(base, bound) else { return 0 };
            if let Err(e) = r.unbind_from(self.end_without(want, tail)) { crate::detail!("expert cache: a portion of the arena stays bound: {e:#}"); }
            self.free.trim_tail(tail, r.bound());
            bound - r.bound()
        }
        fn holds(&self, a: u64) -> bool { self.range.addr() <= a && a < self.range.addr() + self.range.len() as u64 }
        fn fits(&self, n: usize) -> bool { self.free.fits(n) }
        fn free_bytes(&self) -> usize { self.free.free_bytes() }
        /// `n` bytes from the lowest free range, below address `below` if given.
        fn take(&mut self, n: usize, below: Option<u64>) -> Option<u64> { self.free.take(n, below) }
        fn give(&mut self, a: u64, n: usize) { self.free.give(a, n); }
    }
    #[test]
    fn slots_take_the_lowest_free_address_and_free_ranges_merge() {
        // Six slots of 1024 bytes in portions of four.
        let unit = 1024usize;
        let be = crate::expert_cache::tests::portions_stub(1 << 20, |_, _| Ok(()), |_, _, _| (), |_, _| ());
        let range = be.portions(6 * unit, 4 * unit, false).unwrap().unwrap();
        let base = range.addr();
        let tier = std::sync::Arc::new(Mutex::new(SlotArena::new(range, 1 << 20, 0, 0)));
        assert!(tier_slot(&tier, unit, None).is_none(), "nothing is bound yet");
        tier.lock().unwrap().grow(&*be, 0);
        let at = |i: u64| base + i * unit as u64;
        let mut slots: Vec<Option<Buf>> = (0..6).map(|_| tier_slot(&tier, unit, None)).collect();
        assert_eq!(slots.iter().map(|b| b.as_ref().unwrap().addr()).collect::<Vec<_>>(), (0..6).map(at).collect::<Vec<_>>());
        assert!(tier_slot(&tier, unit, None).is_none(), "the arena is full");
        // Lend slots 1, 3 and 5: three holes, and none takes two slots.
        for i in [1, 3, 5] { slots[i] = None; }
        assert_eq!(tier.lock().unwrap().free_bytes(), 3 * unit);
        assert!(tier_slot(&tier, 2 * unit, None).is_none(), "holes of one slot each");
        // Compacting as `Dev::compact` does: the highest slot moves into the lowest hole below it.
        let moved = tier_slot(&tier, unit, Some(at(4))).expect("a hole below the highest slot");
        assert_eq!(moved.addr(), at(1));
        assert!(tier_slot(&tier, unit, Some(at(3))).is_none(), "no hole below slot 3");
        slots[4] = None;
        assert_eq!(tier.lock().unwrap().free.ranges(), &[(at(3), 3 * unit)], "the holes merge into the arena's end");
        // The portion behind slot 2 goes, the free slot in the one before it stays.
        assert_eq!(tier.lock().unwrap().give_back(usize::MAX), 2 * unit);
        assert_eq!(tier.lock().unwrap().free.ranges(), &[(at(3), unit)]);
    }
    #[test]
    fn v190_reserve_and_tier_headroom_preserved() {
        assert_eq!(Dev::default().room_kept(), (650usize << 20).max(margin_of(0)));
        assert_eq!(Dev::room_from_usage(1024 << 20, 100 << 20, 300 << 20, 650 << 20), 174 << 20);
    }
    /// A slot of the arena, given back when its last `Buf` drops.
    struct TierSlot { tier: std::sync::Arc<Mutex<SlotArena>>, addr: u64, len: usize }
    impl Drop for TierSlot {
        fn drop(&mut self) { self.tier.lock().unwrap_or_else(|e| e.into_inner()).give(self.addr, self.len); }
    }
    #[cfg(not(test))]
    static TIER: Mutex<Option<std::sync::Arc<Mutex<SlotArena>>>> = Mutex::new(None);
    // The unit tests build their caches side by side in one process: each test thread has its own arena.
    #[cfg(test)]
    thread_local! { static TIER: std::cell::RefCell<Option<std::sync::Arc<Mutex<SlotArena>>>> = const { std::cell::RefCell::new(None) }; }
    /// The slot size of a model whose prompts borrow the expert cache (0: none): its cache opens the arena before its
    /// first expert is uploaded, so every slot lies in it.
    static TIER_UNIT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    /// Whether prompts borrow from the arena: its slots may then take the reserve of a prompt's buffers too.
    static TIER_LENDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    pub fn tier_plan(unit: usize, lends: bool) {
        TIER_LENDS.store(lends, std::sync::atomic::Ordering::Relaxed);
        TIER_UNIT.store(unit, std::sync::atomic::Ordering::Relaxed);
    }
    /// Whether the load planned the arena (`tier_plan`): every expert has its home in the host arena.
    pub fn tier_planned() -> bool { TIER_UNIT.load(std::sync::atomic::Ordering::Relaxed) != 0 }
    #[cfg(not(test))]
    fn tier() -> Option<std::sync::Arc<Mutex<SlotArena>>> { TIER.lock().unwrap_or_else(|e| e.into_inner()).clone() }
    #[cfg(not(test))]
    fn tier_set(t: Option<std::sync::Arc<Mutex<SlotArena>>>) { *TIER.lock().unwrap_or_else(|e| e.into_inner()) = t; }
    #[cfg(test)]
    fn tier() -> Option<std::sync::Arc<Mutex<SlotArena>>> { TIER.with(|t| t.borrow().clone()) }
    #[cfg(test)]
    fn tier_set(t: Option<std::sync::Arc<Mutex<SlotArena>>>) { TIER.with(|x| *x.borrow_mut() = t); }
    /// The lowest free slot of `n` bytes in `t`, below address `below` if given.
    fn tier_slot(t: &std::sync::Arc<Mutex<SlotArena>>, n: usize, below: Option<u64>) -> Option<Buf> {
        let addr = t.lock().unwrap_or_else(|e| e.into_inner()).take(n, below)?;
        Some(Buf::new(addr, n, TierSlot { tier: t.clone(), addr, len: n }))
    }
    /// A slot for an expert matrix of `n` bytes: from the arena where the cache has one, else an allocation of its own.
    fn slot_or_alloc(be: &dyn Backend, n: usize) -> anyhow::Result<Buf> {
        match tier() {
            Some(t) => tier_slot(&t, n, None).ok_or_else(|| anyhow::anyhow!("the expert arena is full")),
            None => be.alloc(n),
        }
    }
    /// A buffer of a prompt or of the session (rows, scratch). On a card with the expert arena an error where the card
    /// has no room beside it: the driver would take the request and keep the buffer in system memory.
    pub(crate) fn big_alloc(be: &dyn Backend, n: usize) -> anyhow::Result<Buf> {
        if n >= 1 << 20 && let Some(t) = tier() {
            anyhow::ensure!(t.lock().unwrap_or_else(|e| e.into_inner()).room(be) >= n, "no room for a buffer of {} MiB on the card", n >> 20);
        }
        be.alloc(n)
    }
    /// Whether device address `a` lies in the expert arena.
    fn in_tier(a: u64) -> bool { tier().is_some_and(|t| t.lock().unwrap_or_else(|e| e.into_inner()).holds(a)) }
    /// The card's memory by address for the tests: what was uploaded or copied there last.
    #[cfg(test)]
    type CardMem = std::sync::Arc<Mutex<std::collections::HashMap<u64, Vec<u8>>>>;
    /// A cache for the tests on a card that binds memory in portions, its arena one range as long as `data`, all bound,
    /// in portions of `portion` bytes, and full from the start with the expert matrices `data` (the last use of each its
    /// index, so the first is the least recently used). The card has `spare` bytes beside it and what stays free
    /// (`Dev::room_kept`).
    #[cfg(test)]
    fn portions_dev(portion: usize, spare: usize, data: &[Vec<u8>]) -> (Dev, CardMem) {
        let mem = CardMem::default();
        let (up, mv, gone) = (mem.clone(), mem.clone(), mem.clone());
        let len: usize = data.iter().map(Vec::len).sum();
        let keep = Dev::default().room_kept();
        let size = keep + len + spare;
        let be = crate::expert_cache::tests::portions_stub(size, move |src, dst| { up.lock().unwrap().insert(dst, src.to_vec()); Ok(()) },
            move |src, dst, n| {
                let mut m = mv.lock().unwrap();
                if let Some(v) = m.get(&src).cloned() { assert_eq!(v.len(), n, "a matrix is copied whole"); m.insert(dst, v); }
            },
            // What lies in a portion that goes, wholly or in part, is lost.
            move |from, to| gone.lock().unwrap().retain(|a, v| a + v.len() as u64 <= from || *a >= to));
        let mut a = SlotArena::new(be.portions(len, portion, false).unwrap().unwrap(), size, 0, keep);
        a.grow(&*be, 0);
        assert_eq!(a.free_bytes(), len, "the whole range is bound");
        tier_set(Some(std::sync::Arc::new(Mutex::new(a))));
        let mut d = Dev { free0: size, ..Default::default() };
        let mut ts = vec![];
        for (i, m) in data.iter().enumerate() {
            let b = slot_or_alloc(&*be, m.len()).expect("the arena holds the test's experts");
            mem.lock().unwrap().insert(b.addr(), m.clone());
            ts.push(GpuTensor::new(GgmlType::F32, 1, m.len() / 4, b));
            d.ex.insert(m.as_ptr() as usize, i);
            d.exs.push((i as u32, m.as_ptr() as usize, i as u64, 1.0));
        }
        d.parts.push(Part { ts, bytes: len, ..test_part(be, len) });
        (d, mem)
    }
    #[cfg(test)]
    fn test_part(be: Box<dyn Backend>, budget: usize) -> Part {
        let empty = || Buf::new(0, 0, ());
        Part { index: 0, be, ts: vec![], x: empty(), y: empty(), stage: empty(), bytes: 0, budget, room: 0,
            device: 0, hits: 0, fills: 0, scr: Mutex::new(empty()), slots: Mutex::new(empty()), free_ts: Default::default(), arena: vec![], dense: None }
    }
    /// The expert matrices of `data` that are resident, by index, each checked: its slot lies in the arena, apart
    /// from every other and from `rows`, and holds the matrix's bytes.
    #[cfg(test)]
    fn resident_checked(d: &Dev, mem: &CardMem, data: &[Vec<u8>], rows: &[&Buf]) -> Vec<usize> {
        let mem = mem.lock().unwrap();
        let mut taken: Vec<(u64, u64)> = rows.iter().map(|b| (b.addr(), b.addr() + b.len() as u64)).collect();
        let mut out = vec![];
        for (i, m) in data.iter().enumerate() {
            let Some(&p) = d.ex.get(&(m.as_ptr() as usize)) else { continue };
            let t = d.tensor(d.exs[p].0);
            let (a, e) = (t.ptr, t.ptr + m.len() as u64);
            assert!(in_tier(a) && in_tier(e - 1), "expert {i} lies in the arena");
            assert!(taken.iter().all(|&(x, y)| e <= x || y <= a), "expert {i} shares no byte with another slot or the rows");
            assert_eq!(mem.get(&a), Some(m), "expert {i}'s slot holds its bytes");
            taken.push((a, e));
            out.push(i);
        }
        out
    }
    #[test]
    fn the_reserve_of_a_prompt_chunk_gives_way_to_plain_weights_and_stays_without_a_loan() {
        let mib = 1usize << 20;
        // 8 GiB free, 7 GiB asked for, 3 GiB of them reserved.
        let dev = || {
            let mut d = Dev { free0: 8 << 30, cache_limit: 7 << 30, ..Default::default() };
            d.parts.push(test_part(crate::expert_cache::tests::vulkan_stub(0, |_, _| Ok(())), 4 << 30));
            d
        };
        let mut d = dev();
        assert_eq!([d.arena_limit(true), d.arena_limit(false)], [7 << 30, 4 << 30]);
        // Plain weights that fit take nothing of the reserve; larger ones what they lack, at most `give`, never past the cap.
        for (weights, give, budget) in [(3 << 30, 2 << 30, 4096), (4300 * mib, 2 << 30, 4300), (9 << 30, 1 << 30, 5120), (9 << 30, 6 << 30, 7168)] {
            let mut d = dev();
            d.reserve_give(weights, give);
            assert_eq!(d.parts[0].budget / mib, budget);
        }
        // More to reserve comes off the budget, down to what is up already.
        d.reserve_take(mib);
        assert_eq!(d.parts[0].budget, (4 << 30) - mib);
        d.parts[0].bytes = 3 << 30;
        d.reserve_take(2 << 30);
        assert_eq!(d.parts[0].budget, 3 << 30);
        // A chunk's buffers against what is left of the card beside what stays free (`room_kept`).
        let room = d.room_left();
        assert!(d.chunk_fits(room - 4096, 512, 2048) && !d.chunk_fits(room - 4096, 512, 2049));
    }
    #[test]
    fn a_card_without_memory_in_portions_keeps_one_buffer_a_matrix_and_lends_nothing() {
        // The Vulkan backend's name, room for the arena, a planned slot size, but no `Backend::portions`.
        let unit = 1usize << 20;
        let data: Vec<Vec<u8>> = (1..=3u8).map(|i| vec![i; unit]).collect();
        let be = crate::expert_cache::tests::vulkan_stub(0, |_, _| Ok(()));
        let mut d = Dev { free0: 8 << 30, cache_limit: 1 << 30, ..Default::default() };
        d.parts.push(test_part(be, 2 * unit));
        assert!(!d.tier_open(unit), "the loan of a prompt starts with the arena (`lend_begin`)");
        assert!(tier().is_none());
        assert_eq!(d.parts[0].budget, 2 * unit, "the budget stays what it was");
        for m in &data[..2] { assert!(d.upload_expert(0, m, GgmlType::F32, 1, unit / 4, 1.0).is_some()); }
        assert!(d.parts[0].ts.iter().all(|t| t.bytes() == unit && !in_tier(t.ptr)));
        assert_eq!((d.parts[0].bytes, d.expert_fits(0, unit)), (2 * unit, false));
        // What the arena's steps do without one: nothing, and the buffers grow where they are used.
        assert_eq!((d.compact(), d.tier_give_back(usize::MAX), d.tier_free(), d.tier_portion()), (0, 0, 0, 0));
        let rows = [(7, 1024, false, 100)];
        assert!(!d.rows_ensure(&rows, 8192, unit).unwrap());
        assert!(d.rows_short(&rows) && d.rows_renew(&rows).is_some());
        assert_eq!((d.rows_cap(7, 1024), d.rows_room(0, 7, 0, 100, 1024)), (4096, Some(0)));
    }
    #[test]
    fn a_prompt_gets_the_arenas_last_portions_and_they_come_back_as_far_as_the_card_has_room() {
        // Eight experts of 1 MiB in portions of 1.5 MiB: experts 1, 4 and 7 lie across two portions, and the last portion
        // is 0.5 MiB.
        let (unit, portion) = (1usize << 20, 3usize << 19);
        let data: Vec<Vec<u8>> = (1..=8u8).map(|i| vec![i; unit]).collect();
        let (mut d, mem) = portions_dev(portion, DECODE_ROOM + unit, &data);
        let bound = || tier().unwrap().lock().unwrap().range.bound();
        let room0 = d.room_left();
        let base = d.tensor(d.exs[0].0).ptr;
        let lent = d.lend(&[&data[1][..], &data[3][..], &data[4][..], &data[6][..]]);
        assert_eq!(lent, [1, 3, 4, 6].map(|i| (unit, base + (i * unit) as u64)));
        assert!(d.lending);
        assert_eq!(d.parts[0].bytes, 4 * unit);
        d.lent_free();
        assert_eq!(d.tier_free(), 4 * unit);
        assert_eq!(d.compact(), 2 * unit, "experts 7 and 5 move into the holes at 1 and 3 MiB");
        // The driver does not get what a buffer needs by itself, and the buffer does not go into the arena.
        assert!(big_alloc(&*d.parts[0].be, room0 + unit).is_err());
        // The four experts that stay end at 4 MiB: the portions from 4.5 MiB on go, and the driver has their room.
        assert_eq!(d.tier_give_back(usize::MAX), 7 * unit / 2);
        assert_eq!((bound(), d.tier_free(), d.room_left()), (3 * portion, unit / 2, room0 + 7 * unit / 2));
        assert_eq!(resident_checked(&d, &mem, &data, &[]), [0, 2, 5, 7]);
        assert_eq!(d.tier_give_back(usize::MAX), 0, "nothing more to give");
        let big = big_alloc(&*d.parts[0].be, room0 + unit).expect("the driver has the room now");
        assert!(!in_tier(big.addr()));
        drop(big);
        // The prompt's rows stay and leave room for two portions beside the decode step's: three lent experts come back,
        // the ones used last.
        let rows = big_alloc(&*d.parts[0].be, d.room_left() - DECODE_ROOM - 2 * portion - 4096).unwrap();
        // SAFETY: `data` outlives the restores.
        assert_eq!(unsafe { d.restore(&[]) }, 3 * unit);
        assert!(!d.lending);
        assert_eq!(bound(), 5 * portion);
        assert_eq!(resident_checked(&d, &mem, &data, &[&rows]), [0, 2, 3, 4, 5, 6, 7]);
        // Without the rows the next restore binds the rest, and the fill takes it.
        drop(rows);
        let one = (data[1].as_ptr() as usize, unit, GgmlType::F32, 1, unit / 4, 1.0);
        assert_eq!(unsafe { d.restore(&[one]) }, unit);
        assert_eq!((bound(), d.tier_free(), d.parts[0].bytes), (8 * unit, 0, 8 * unit));
        assert_eq!(resident_checked(&d, &mem, &data, &[]).len(), 8);
        drop(d);
        tier_set(None);
    }
    #[test]
    fn rows_grow_in_place_into_portions_the_least_used_experts_left() {
        let (unit, portion) = (1usize << 20, 3usize << 19);
        let data: Vec<Vec<u8>> = (1..=8u8).map(|i| vec![i; unit]).collect();
        let (mut d, mem) = portions_dev(portion, 0, &data);
        d.now = 1000;
        for i in [1usize, 4, 6] { let at = d.ex[&(data[i].as_ptr() as usize)]; d.now += 1; d.exs[at].2 = d.now; }
        let (key, per, ctx) = (7usize, 1024usize, 8192usize);
        let step = d.parts[0].be.bind_granule();
        let rows = |n: usize| [(key, per, false, n)];
        let budget = d.parts[0].budget;
        // The first row takes one step, for which one portion, the short one, and one expert leave the full card.
        assert!(d.rows_ensure(&rows(100), ctx, 0).unwrap());
        let at = d.rows_addr(key).unwrap();
        d.kv.get_mut(&key).unwrap().1 = 100;
        assert_eq!((d.rows_cap(key, per) * per, d.parts[0].budget, in_tier(at)), (step, budget, false));
        assert_eq!(resident_checked(&d, &mem, &data, &[&d.kv[&key].0]), [1, 2, 3, 4, 5, 6, 7]);
        // Inside a token nothing is bound: a row past the memory is refused, the rows stay.
        assert_eq!(d.rows_room(0, key, 100, 300, per), None);
        // 4 MiB in one piece: the rows stay where they are, and the experts looked up last are the last to leave.
        assert!(d.rows_ensure(&rows(4096), ctx, 0).unwrap());
        assert_eq!((d.rows_addr(key), d.rows_cap(key, per), d.rows_held(key)), (Some(at), 4096, 100));
        assert_eq!(resident_checked(&d, &mem, &data, &[&d.kv[&key].0]), [1, 4, 6]);
        d.rows_ensure(&rows(4096), ctx, 0).unwrap();
        // While a prompt borrows, nothing leaves.
        d.lending = true;
        assert!(d.rows_ensure(&rows(8192), ctx, 0).is_err());
        assert_eq!(d.ex.len(), 3);
        d.lending = false;
        // The attention's scratch is secured the same way.
        d.rows_ensure(&rows(4096), ctx, unit).unwrap();
        let scr = d.parts[0].scr.lock().unwrap().clone();
        assert_eq!((scr.len(), in_tier(scr.addr())), (unit, false));
        resident_checked(&d, &mem, &data, &[&d.kv[&key].0, &scr]);
        assert!(d.rows_ensure(&rows(ctx + 1), ctx, 0).unwrap_err().to_string().contains("is full"));
        drop((d, scr));
        tier_set(None);
    }
    #[test]
    fn rows_the_card_has_no_room_for_leave_everything_as_it_was() {
        let (unit, portion) = (1usize << 20, 3usize << 19);
        let data: Vec<Vec<u8>> = (1..=8u8).map(|i| vec![i; unit]).collect();
        let (mut d, _mem) = portions_dev(portion, DECODE_ROOM + unit, &data);
        let (per, ctx) = (1024usize, 1usize << 20);
        let step = d.parts[0].be.bind_granule();
        assert!(d.rows_ensure(&[(7, per, false, 100)], ctx, 0).unwrap());
        d.kv.get_mut(&7).unwrap().1 = 100;
        let (at, budget, room) = (d.rows_addr(7), d.parts[0].budget, d.room_left());
        // More than the card has with the whole cache gone: the error says what is missing and what to lower.
        let e = d.rows_ensure(&[(7, per, false, 200_000), (8, per, false, 200_000)], ctx, unit).unwrap_err();
        let fits = e.downcast_ref::<NoRoom>().unwrap().fits;
        let e = e.to_string();
        assert!(e.contains("200000 tokens") && e.contains("MiB more") && e.contains("264 MiB are free") && e.contains("smaller --ctx"), "{e}");
        assert_eq!((d.rows_addr(7), d.rows_cap(7, per) * per, d.rows_held(7), d.rows_cap(8, per)), (at, step, 100, 0));
        // The arena is bound again as a whole and the budget what it was: the cache fills it with the next experts.
        assert_eq!((d.tier_free(), d.parts[0].budget, d.room_left(), d.parts[0].scr.lock().unwrap().len()), (8 * unit, budget, room, 0));
        // The error's limit is exact: one token more fails with the same limit, that many run.
        assert!(fits * per % step == 0 && fits > 100, "{fits}");
        let both = |n: usize| [(7, per, false, n), (8, per, false, n)];
        let e = d.rows_ensure(&both(fits + 1), ctx, unit).unwrap_err();
        assert_eq!(e.downcast_ref::<NoRoom>().unwrap().fits, fits);
        // The next context that fits runs.
        assert!(d.rows_ensure(&[(7, per, false, 2000), (8, per, false, 2000)], ctx, 0).unwrap());
        assert_eq!((d.rows_addr(7), d.rows_held(7)), (at, 100));
        assert!(d.rows_ensure(&both(fits), ctx, unit).unwrap());
        drop(d);
        tier_set(None);
    }
    #[test]
    fn slots_keep_their_bytes_when_the_cards_portions_behind_them_go_and_come_back() {
        let Ok(be) = crate::backend::open(Some("vulkan"), 0) else { eprintln!("skipping: no Vulkan device"); return };
        // Slots of 1.6 MiB, 100 of them: two portions and a short one, a slot across each border.
        let (unit, n) = (1671usize << 10, 100usize);
        let Some(range) = be.portions(n * unit, PORTION, false).unwrap() else { eprintln!("skipping: no memory in portions"); return };
        let (free0, used0) = (be.mem_info().unwrap().0, be.mem_used().unwrap());
        if free0 < 1 << 30 { eprintln!("skipping: no room on the card"); return; }
        let arena = std::sync::Arc::new(Mutex::new(SlotArena::new(range.clone(), free0, used0, 0)));
        arena.lock().unwrap().grow(&*be, 0);
        assert_eq!(range.bound(), n * unit);
        let bytes = |seed: usize| -> Vec<u8> { (0..unit).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8 ^ seed as u8).collect() };
        let fill = |seed: usize| { let b = tier_slot(&arena, unit, None).expect("a free slot"); be.htod(&bytes(seed), &b, 0).unwrap(); b };
        let check = |b: &Buf, seed: usize| { let mut v = vec![0u8; unit]; be.dtoh(b, 0, &mut v).unwrap(); assert!(v == bytes(seed), "slot {seed} lost its bytes"); };
        let mut slots: Vec<Buf> = (0..n).map(fill).collect();
        assert!(tier_slot(&arena, unit, None).is_none(), "the arena is full");
        for (i, b) in slots.iter().enumerate() { check(b, i); }
        // Slots 0 to 39 stay (they reach into the second portion): the third goes, then comes back.
        slots.truncate(40);
        be.sync().unwrap();
        let gone = arena.lock().unwrap().give_back(usize::MAX);
        assert_eq!((gone, range.bound()), (n * unit - 2 * PORTION, 2 * PORTION));
        for (i, b) in slots.iter().enumerate() { check(b, i); }
        arena.lock().unwrap().grow(&*be, 0);
        assert_eq!(range.bound(), n * unit);
        for i in 40..n { slots.push(fill(i + 100)); }
        for (i, b) in slots.iter().enumerate() { check(b, if i < 40 { i } else { i + 100 }); }
    }
    #[test]
    fn rows_count_as_written_only_once_their_attention_has_its_scratch() {
        // A full arena on a full card: the scratch of an attention over 300000 keys (over a MiB)
        // is not to be had inside the token.
        let unit = 256usize << 10;
        let data: Vec<Vec<u8>> = (1..=8u8).map(|i| vec![i; unit]).collect();
        let (mut d, _mem) = portions_dev(2 * unit, 0, &data);
        let up: std::sync::Arc<Mutex<Vec<(u64, usize)>>> = Default::default();
        let seen = up.clone();
        d.parts[0].be = crate::expert_cache::tests::vulkan_stub(d.free0, move |src, dst| { seen.lock().unwrap().push((dst, src.len())); Ok(()) });
        let (ikey, kvkey, p0, hd, id) = (1usize, 2usize, 300_000usize, 2usize, 128usize);
        let (ib, kb, vb) = (0x4000_0000_0000u64, 0x5000_0000_0000u64, 0x6000_0000_0000u64);
        // The caches hold the rows before the token and have room for the ones after it.
        d.kv.insert(ikey, (Buf::new(ib, (p0 + 8) * 4 * id, ()), p0));
        for (key, at) in [(kvkey, kb), (v_key(kvkey), vb)] { d.kv.insert(key, (Buf::new(at, (p0 + 8) * 2 * hd, ()), p0)); }
        let (k, v, ik) = (vec![0f32; (p0 + 1) * hd], vec![0f32; (p0 + 1) * hd], vec![0f32; (p0 + 1) * id]);
        let src = |n: usize| KvSrc { k_at: 16, v_at: 32, ik_at: 48, iq_at: 64, w_at: 80, nw: 96, nb: 112, eps: 1e-5, wscale: 1.0,
            k: &k[..n * hd], v: &v[..n * hd], ik: &ik[..n * id], host: None };
        // The token at `p0` is refused for want of the scratch: its rows are not on the card and do not count.
        assert!(d.idx_attn_card(ikey, kvkey, p0, 1, &src(p0), 8, 24, 1, hd, 4, id, 2048).is_none());
        assert_eq!((d.rows_held(ikey), d.rows_held(kvkey)), (p0, p0));
        assert!(up.lock().unwrap().is_empty());
        // The host ran it and holds its row. The next token on the card brings that row up first: the indexer key and
        // the K and V rows at row `p0` of their buffers.
        assert!(d.idx_attn_card(ikey, kvkey, p0 + 1, 1, &src(p0 + 1), 8, 24, 1, hd, 4, id, 2048).is_none());
        assert_eq!(*up.lock().unwrap(), [(ib + (p0 * 4 * id) as u64, 4 * id), (kb + (p0 * 2 * hd) as u64, 2 * hd), (vb + (p0 * 2 * hd) as u64, 2 * hd)]);
        assert_eq!((d.rows_held(ikey), d.rows_held(kvkey)), (p0 + 1, p0 + 1));
        drop(d);
        tier_set(None);
    }
    impl Dev {
        fn reclaim(&mut self) {
            let n = self.freed.swap(0, std::sync::atomic::Ordering::Relaxed);
            if n > 0 && let Some(p) = self.parts.first_mut() {
                p.bytes = p.bytes.saturating_sub(n);
            }
        }
        /// Spread complete Hy4 layers across the selected cards before uploading any matrices.
        pub(crate) fn split_layers(&mut self, mut layers: &[usize]) {
            if self.parts.len() < 2 || std::env::var_os("STRATA_DS_ROOM_GB").is_some() { return; }
            let mut total = self.parts.iter().map(|p| p.budget).sum();
            for p in &mut self.parts {
                p.room = layer_room(&mut layers, p.budget, total);
                total -= p.budget;
            }
        }
        pub(crate) fn expert_capacity(&self) -> Vec<usize> {
            self.parts.iter().map(|p| p.budget.saturating_sub(p.bytes)).collect()
        }
        pub fn bytes(&self) -> usize {
            self.parts.iter().map(|p| p.bytes).sum::<usize>().saturating_sub(self.freed.load(std::sync::atomic::Ordering::Relaxed))
        }
        pub(in crate::deepseek) fn profile_parts(&mut self, cards: &[usize]) {
            for (i, p) in self.parts.iter_mut().enumerate() {
                eprintln!("{} device {}: weights {} MiB, attention layers {}, expert matrix hits {} uploads {}",
                    p.be.name(), p.device, p.bytes >> 20, cards.iter().filter(|&&c| c == i).count(),
                    std::mem::take(&mut p.hits), std::mem::take(&mut p.fills));
            }
        }
        pub fn info(&self) -> (&'static str, usize, usize) { (self.parts[0].be.name(), self.ex.len(), self.bytes()) }
        /// Bytes still available under the expert budget (plain weights already subtracted).
        pub fn budget_left(&self) -> usize {
            let f = self.freed.load(std::sync::atomic::Ordering::Relaxed);
            self.parts.iter().enumerate().map(|(i, p)| {
                let b = if i == 0 { p.bytes.saturating_sub(f) } else { p.bytes };
                let left = p.budget.saturating_sub(b);
                if i == 0 && tier().is_some() { left.min(self.tier_free()) } else { left }
            }).sum()
        }
        /// Allocates and uploads a contiguous buffer on GPU `d` when both `p.budget` and live `mem_info()` keep the given byte
        /// reserves free; static mmap slices with `cache_key` deduplicate across model instances. A slab on a GPU other than 0 is checked against
        /// the live free VRAM only, and stays out of the expert budget bookkeeping (which `freed` tracks for GPU 0).
        pub fn alloc_slab_on(&mut self, d: usize, data: &[u8], cache_key: Option<(usize, usize)>, budget_reserve: usize, free_reserve: usize) -> Option<std::sync::Arc<SlabBuf>> {
            self.reclaim();
            let cache_key = cache_key.map(|k| (k.0, k.1 | d << 60));
            if let Some(k) = cache_key && let Some(hit) = self.slabs.get(&k).and_then(std::sync::Weak::upgrade) {
                return Some(hit);
            }
            let p = self.parts.get_mut(d)?;
            if d == 0 && p.bytes + data.len() + budget_reserve > p.budget { return None; }
            if let Ok((free, _)) = p.be.mem_info() && free < data.len() + free_reserve { return None; }
            let b = p.be.alloc(data.len()).ok()?;
            if p.be.htod(data, &b, 0).is_err() { return None; }
            if d == 0 { p.bytes += data.len(); }
            let arc = std::sync::Arc::new(SlabBuf { buf: b, bytes: data.len(), acct: if d == 0 { data.len() } else { 0 }, freed: self.freed.clone() });
            if let Some(k) = cache_key {
                self.slabs.retain(|_, v| v.strong_count() > 0);
                self.slabs.insert(k, std::sync::Arc::downgrade(&arc));
            }
            Some(arc)
        }
        /// `alloc_slab_on` GPU 0 without contents: room for slots the caller fills.
        pub fn alloc_room(&mut self, bytes: usize, budget_reserve: usize, free_reserve: usize) -> Option<std::sync::Arc<SlabBuf>> {
            self.reclaim();
            let p = self.parts.first_mut()?;
            if bytes == 0 || p.bytes + bytes + budget_reserve > p.budget { return None; }
            if let Ok((free, _)) = p.be.mem_info() && free < bytes + free_reserve { return None; }
            let b = p.be.alloc(bytes).ok()?;
            p.bytes += bytes;
            Some(std::sync::Arc::new(SlabBuf { buf: b, bytes, acct: bytes, freed: self.freed.clone() }))
        }
        /// The GPU that takes `len` more bytes of plain weights: the current one while they fit, then the next; the last takes all.
        pub fn pick(&mut self, len: usize) -> usize {
            self.reclaim();
            // Local patch (Inkling 2 on several GPUs): the decode state lives on GPU 0 and reads the plain weights
            // there, so they stay on GPU 0 while the budget has room and the live free VRAM keeps the state reserve.
            // The state, KV and prefill scratch are allocated outside the budget; `room` alone would move the plain
            // weights to GPU 1 (it is ~0.4 GB at 0.9), which is what this branch avoids.
            if self.parts.len() > 1 && self.cur == 0 && plain_first_enabled() {
                let free = self.parts[0].be.mem_info().map_or(usize::MAX, |m| m.0);
                if plain_first_fits(self.parts[0].bytes, len, self.parts[0].budget, free) { return 0; }
            }
            while self.cur + 1 < self.parts.len() && self.parts[self.cur].bytes + len > self.parts[self.cur].room { self.cur += 1; }
            self.cur
        }
        /// Uploads mapped file bytes to GPU `d`, then drops their host pages (`weights::cold`): a later read faults
        /// them back in from the file.
        pub fn upload_on(&mut self, d: usize, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32) -> Option<u32> {
            self.upload_to(d, data, ty, rows, cols, scale, false)
        }
        /// `upload_on`; `heap` bytes have no file behind them, so their pages are only marked cold (`weights::cold_heap`).
        #[allow(clippy::too_many_arguments)]
        fn upload_to(&mut self, d: usize, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, heap: bool) -> Option<u32> {
            self.reclaim();
            let p = &mut self.parts[d];
            let t = p.be.upload(&Tensor { ty, cols, rows, data, scale }).ok()?;
            p.bytes += data.len();
            p.ts.push(t);
            if heap { crate::weights::cold_heap(data) } else { crate::weights::cold(data) }
            Some((d as u32) << SHIFT | (p.ts.len() as u32 - 1))
        }
        fn arena_on_part(&self, d: usize) -> bool {
            #[cfg(test)]
            if let Some(on) = self.arena_override { return self.parts[d].be.name() == "hip" && on; }
            arena_on(&*self.parts[d].be)
        }
        /// Whether GPU `d` takes a cached expert of `len` bytes: in its current chunk, or in a new one the budget has
        /// room for.
        fn expert_fits(&self, d: usize, len: usize) -> bool {
            let p = &self.parts[d];
            // The arena may have less memory bound than the budget: a prompt's rows can hold some of the room.
            if d == 0 && let Some(t) = tier() { return p.bytes.saturating_add(len) <= p.budget && t.lock().unwrap_or_else(|e| e.into_inner()).fits(len); }
            if !self.arena_on_part(d) { return p.bytes.saturating_add(len) <= p.budget; }
            p.arena.last().is_some_and(|(b, used)| used.saturating_add(len.next_multiple_of(CHUNK_ALIGN)) <= b.len())
                || chunk_size(p.budget.saturating_sub(p.bytes), len.next_multiple_of(CHUNK_ALIGN)).is_some()
        }
        /// `upload_on` for a cached expert: a slice of GPU `d`'s current arena chunk, after a new chunk when it is full.
        /// A type `Backend::upload` converts (F16) still gets its own allocation.
        fn upload_expert(&mut self, d: usize, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32) -> Option<u32> {
            if d == 0 && tier().is_none() {
                let unit = TIER_UNIT.load(std::sync::atomic::Ordering::Relaxed);
                if unit != 0 { self.tier_open(unit); }
            }
            if d == 0 && crate::backend::upload_type(ty) == ty && let Some(t) = tier() {
                self.reclaim();
                let b = tier_slot(&t, data.len(), None)?;
                let p = &mut self.parts[0];
                p.be.htod(data, &b, 0).ok()?;
                p.bytes += data.len();
                p.ts.push(GpuTensor::new(ty, rows, cols, b).with_scale(scale));
                crate::weights::cold(data);
                return Some(p.ts.len() as u32 - 1);
            }
            if !self.arena_on_part(d) || crate::backend::upload_type(ty) != ty { return self.upload_on(d, data, ty, rows, cols, scale); }
            self.reclaim();
            let p = &mut self.parts[d];
            let len = data.len().next_multiple_of(CHUNK_ALIGN);
            if !p.arena.last().is_some_and(|(b, used)| used + len <= b.len()) {
                let n = chunk_size(p.budget.saturating_sub(p.bytes), len)?;
                let b = p.be.alloc(n).ok()?;
                p.bytes += n;
                p.arena.push((b, 0));
            }
            let (chunk, used) = p.arena.last_mut().unwrap();
            // The slice keeps the chunk alive: it is freed once `release` dropped the chunk and every slice of it.
            let view = Buf::new(chunk.addr() + *used as u64, data.len(), chunk.clone());
            *used += len;
            p.be.htod(data, &view, 0).ok()?;
            p.ts.push(GpuTensor::new(ty, rows, cols, view).with_scale(scale));
            crate::weights::cold(data);
            Some((d as u32) << SHIFT | (p.ts.len() as u32 - 1))
        }
        /// `upload_to` for a dense matrix, as a slice of GPU `d`'s dense chunk (a new one when it is full). None when
        /// the matrix takes the plain path: arenas off, a type `Backend::upload` converts (F16), a matrix larger than a
        /// chunk, or no budget left for a chunk. A failed copy is also None, and the caller then retries on its own.
        #[allow(clippy::too_many_arguments)]
        fn upload_dense(&mut self, d: usize, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, heap: bool) -> Option<u32> {
            if !self.arena_on_part(d) || crate::backend::upload_type(ty) != ty || data.len() > CHUNK { return None; }
            self.reclaim();
            let p = &mut self.parts[d];
            let len = data.len().next_multiple_of(CHUNK_ALIGN);
            if !p.dense.as_ref().is_some_and(|(b, used)| used + len <= b.len()) {
                let n = chunk_size(p.budget.saturating_sub(p.bytes), len)?;
                let b = p.be.alloc(n).ok()?;
                p.bytes += n;
                p.dense = Some((b, 0));
            }
            let (chunk, used) = p.dense.as_mut().unwrap();
            let view = Buf::new(chunk.addr() + *used as u64, data.len(), chunk.clone());
            p.be.htod(data, &view, 0).ok()?;
            *used += len;
            p.ts.push(GpuTensor::new(ty, rows, cols, view).with_scale(scale));
            if heap { crate::weights::cold_heap(data) } else { crate::weights::cold(data) }
            Some((d as u32) << SHIFT | (p.ts.len() as u32 - 1))
        }
        pub fn upload(&mut self, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32) -> Option<u32> {
            self.upload_any(data, data, ty, rows, cols, scale, false)
        }
        /// `upload` of bytes on the heap (a load-time repack): the CPU paths read them after the upload, so they are
        /// never dropped like the pages of a mapped file. `src` is the mapped tensor they were made from: the copy is
        /// found again under it, so a second model of the same file shares it instead of uploading its own repack, and
        /// a heap address used again after a model is gone never finds that model's copy.
        pub fn upload_heap(&mut self, src: &[u8], data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32) -> Option<u32> {
            self.upload_any(src, data, ty, rows, cols, scale, true)
        }
        fn upload_any(&mut self, src: &[u8], data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, heap: bool) -> Option<u32> {
            let key = (src.as_ptr() as usize, src.len());
            if let Some(&id) = self.uploaded.get(&key) {
                return Some(id);
            }
            let d = self.pick(data.len());
            let id = match self.upload_dense(d, data, ty, rows, cols, scale, heap) {
                Some(id) => id,
                None => self.upload_to(d, data, ty, rows, cols, scale, heap)?,
            };
            self.uploaded.insert(key, id);
            Some(id)
        }
        pub(crate) fn tensor(&self, i: u32) -> &GpuTensor { &self.parts[gpu_of(i)].ts[(i & (1 << SHIFT) - 1) as usize] }
        pub fn slot_of(&self, data: &[u8]) -> Option<(u64, u64)> {
            let &p = self.ex.get(&(data.as_ptr() as usize))?;
            let (id, _, now, _) = self.exs[p];
            if self.pending.contains(&id) || self.pinned.contains(&self.exs[p].1) || gpu_of(id) != 0 { return None; }
            Some((now, self.tensor(id).ptr))
        }
        /// Give the expert cache of a single Vulkan card its arena (`SlotArena`) for slots of `unit` bytes, when it
        /// has none yet: as large as the cache may get (the requested weight budget less what the budget already
        /// counts; where prompts borrow nothing, the budget that leaves the reserve of their buffers), less what must stay
        /// free for the session's rows. The budget becomes what the arena holds. False
        /// where the cache keeps one buffer per matrix (another backend, more than one GPU, no room, no memory in
        /// portions, `Backend::portions`); prompts borrow nothing from it then.
        pub fn tier_open(&mut self, unit: usize) -> bool {
            if tier().is_some() { return true; }
            if self.parts.len() != 1 || self.parts[0].be.name() != "vulkan" || unit == 0 { return false; }
            self.reclaim();
            let unit = unit.next_multiple_of(SLOT_ALIGN);
            let keep = self.room_kept();
            let want = self.arena_limit(TIER_LENDS.load(std::sync::atomic::Ordering::Relaxed)).saturating_sub(self.parts[0].bytes).min(self.room_left().saturating_sub(5 << 29)) / unit * unit;
            if want < unit { return false; }
            let be = &*self.parts[0].be;
            let range = be.portions(want, PORTION, false).unwrap_or_else(|e| { crate::detail!("expert cache: no address range: {e:#}"); None });
            let Some(range) = range else { return false };
            let mut a = SlotArena::new(range, self.free0, self.used0, keep);
            a.grow(be, 0);
            if a.free_bytes() < unit { return false; }
            crate::detail!("expert cache: an arena of {} MiB in portions of {} MiB, {} MiB bound, for slots of {} KiB", want >> 20, PORTION >> 20, a.free_bytes() >> 20, unit >> 10);
            let p = &mut self.parts[0];
            p.budget = p.bytes + want;
            tier_set(Some(std::sync::Arc::new(Mutex::new(a))));
            true
        }
        /// The arena's free bytes (0 without one).
        pub fn tier_free(&self) -> usize { tier().map_or(0, |t| t.lock().unwrap_or_else(|e| e.into_inner()).free_bytes()) }
        /// The bytes of a portion of the arena (0 without one): its end goes back to the driver in whole ones.
        pub fn tier_portion(&self) -> usize { tier().map_or(0, |t| t.lock().unwrap_or_else(|e| e.into_inner()).range.portion()) }
        /// Give up to `want` bytes of free portions at the arena's end back to the driver (`SlotArena::give_back`).
        pub fn tier_give_back(&mut self, want: usize) -> usize { tier().map_or(0, |t| t.lock().unwrap_or_else(|e| e.into_inner()).give_back(want)) }
        /// Bind what the arena gave back again, as far as the card has room beside a decode step's buffers.
        fn tier_grow(&mut self) {
            if let (Some(t), Some(p)) = (tier(), self.parts.first()) { t.lock().unwrap_or_else(|e| e.into_inner()).grow(&*p.be, DECODE_ROOM); }
        }
        /// A free slot of `n` bytes in the arena, the lowest.
        pub fn slot_alloc(&self, n: usize) -> Option<Buf> { tier_slot(&tier()?, n, None) }
        /// Give the lent slots' VRAM back to the arena (`lend`); `restore` takes slots for them again.
        pub fn lent_free(&mut self) {
            for (_, _, t, _, _) in &mut self.lent {
                *t = GpuTensor::new(t.ty, t.rows, t.cols, Buf::new(0, 0, ())).with_scale(t.scale);
            }
        }
        /// Move the resident experts of the arena down into its lowest free slots, highest address first, until none
        /// has a free slot below it: the free room is then the arena's end. Returns the bytes moved.
        pub fn compact(&mut self) -> usize {
            let Some(t) = tier() else { return 0 };
            if self.parts[0].be.sync().is_err() { return 0; }
            let mut c: Vec<(u64, u32, usize)> = self.exs.iter().filter(|e| gpu_of(e.0) == 0 && !self.pinned.contains(&e.1) && !self.pending.contains(&e.0))
                .map(|e| { let x = self.tensor(e.0); (x.ptr, e.0, x.bytes()) }).filter(|x| in_tier(x.0)).collect();
            c.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            let mut moved = 0;
            for (ptr, i, n) in c {
                let Some(b) = tier_slot(&t, n, Some(ptr)) else { continue };
                let p = &mut self.parts[0];
                let at = (i & (1 << SHIFT) - 1) as usize;
                if p.be.dtod(p.ts[at].buf(), 0, &b, 0, n).is_err() { break; }
                // The copy must have run before the old slot is handed out again.
                if p.be.sync().is_err() { break; }
                let (ty, rows, cols, scale) = (p.ts[at].ty, p.ts[at].rows, p.ts[at].cols, p.ts[at].scale);
                p.ts[at] = GpuTensor::new(ty, rows, cols, b).with_scale(scale);
                moved += n;
            }
            moved
        }
        /// Lend the VRAM slots of the expert matrices `ms` (those that have one, on the first GPU) to a prompt, which
        /// writes its own data into them: they leave the cache, keeping their memory, until `restore`. Until then a miss
        /// takes no free room. Returns each lent slot's (bytes, device address).
        pub fn lend(&mut self, ms: &[&[u8]]) -> Vec<(usize, u64)> {
            if self.parts.is_empty() || self.parts[0].be.sync().is_err() { return vec![]; }
            self.reclaim();
            self.lending = true;
            let mut out = vec![];
            for m in ms {
                let k = m.as_ptr() as usize;
                let Some(&p) = self.ex.get(&k) else { continue };
                let (i, _, now, uses) = self.exs[p];
                if gpu_of(i) != 0 || self.pinned.contains(&k) || self.pending.contains(&i) { continue; }
                self.ex.remove(&k);
                self.exs.swap_remove(p);
                if p < self.exs.len() { self.ex.insert(self.exs[p].1, p); }
                // The slot index stays taken (tensor ids are positions in `ts`) until `restore` puts the slot back.
                let t = &mut self.parts[0].ts[(i & (1 << SHIFT) - 1) as usize];
                let t = std::mem::replace(t, GpuTensor::new(t.ty, 0, 0, Buf::new(0, 0, ())));
                out.push((m.len(), t.ptr));
                self.parts[0].bytes -= m.len();
                self.lent.push((i, k, t, now, uses));
            }
            out
        }
        /// Put the lent slots back (`lend`): each expert matrix is copied in again from host memory, into a free slot, with its last use and use count. Then `fill` (file address,
        /// bytes, type, rows, cols, scale of expert matrices, most wanted first) takes the budget's room that is left.
        /// Returns the bytes copied in.
        /// SAFETY: every file address (lent or in `fill`) must still be mapped: the caller lends only matrices of a
        /// model that restores, or drops the lent slots (`forget_lent`), before it unmaps its file.
        pub unsafe fn restore(&mut self, fill: &[(usize, usize, GgmlType, usize, usize, f32)]) -> usize {
            self.reclaim();
            self.lending = false;
            if self.parts.is_empty() { self.lent.clear(); return 0; }
            let _ = self.parts[0].be.sync();
            self.tier_grow();
            let mut lent = std::mem::take(&mut self.lent);
            let lent_bytes: usize = lent.iter().map(|x| x.2.bytes()).sum();
            let mut left = self.parts[0].budget.saturating_sub(self.parts[0].bytes + lent_bytes);
            if tier().is_some() {
                // The prompt's K/V rows may hold some of the room the arena had: the experts used last come back
                // first, and the fill takes what is left after them.
                lent.sort_by(|a, b| b.3.cmp(&a.3));
                left = left.min(self.tier_free().saturating_sub(lent_bytes));
            }
            let mut more = vec![];
            for &x in fill {
                if x.1 > left { break; }
                if self.ex.contains_key(&x.0) || lent.iter().any(|l| l.1 == x.0) { continue; }
                left -= x.1;
                more.push(x);
            }
            // SAFETY: the caller keeps the file mapped (above).
            let slice = |k: usize, n: usize| unsafe { std::slice::from_raw_parts(k as *const u8, n) };
            let ms: Vec<&[u8]> = lent.iter().map(|x| slice(x.1, x.2.bytes())).chain(more.iter().map(|x| slice(x.0, x.1))).collect();
            let mut done = 0;
            for (x, m) in lent.into_iter().zip(ms.iter()) {
                let (i, k, t, now, uses) = x;
                // `lent_free` gave its slot back.
                let Ok(b) = slot_or_alloc(&*self.parts[0].be, m.len()) else { continue };
                let t = GpuTensor::new(t.ty, t.rows, t.cols, b).with_scale(t.scale);
                if self.parts[0].be.htod(m, t.buf(), 0).is_err() { continue; }
                let p = &mut self.parts[0];
                p.ts[(i & (1 << SHIFT) - 1) as usize] = t;
                p.bytes += m.len();
                self.ex.insert(k, self.exs.len());
                self.exs.push((i, k, now, uses));
                done += m.len();
            }
            let n_lent = ms.len() - more.len();
            for (x, m) in more.iter().zip(&ms[n_lent..]) {
                let p = &self.parts[0];
                let Ok(b) = slot_or_alloc(&*p.be, m.len()) else { break };
                if p.be.htod(m, &b, 0).is_err() { break; }
                let p = &mut self.parts[0];
                p.ts.push(GpuTensor::new(x.2, x.3, x.4, b).with_scale(x.5));
                p.bytes += m.len();
                self.ex.insert(x.0, self.exs.len());
                self.exs.push((p.ts.len() as u32 - 1, x.0, self.now, 0.0));
                done += m.len();
            }
            let _ = self.parts[0].be.sync();
            done
        }
        /// `room_left` from the free bytes and heap usage at open and the heap usage now: `free` already lacks the usage
        /// at open, so only what was added since counts against it.
        fn room_from_usage(free: usize, opened_used: usize, used: usize, reserve: usize) -> usize {
            crate::gpu_arena::room_from_usage(free, opened_used, used, reserve)
        }
        /// What stays free of the first GPU (`room_left`).
        pub fn room_kept(&self) -> usize { (650usize << 20).max(margin_of(0)) }
        /// The bytes this process may still take on the first GPU: what was free when it opened, less the heap usage
        /// added since and what stays free: the `--vram-margin`, at least the part of the heap the driver does not
        /// keep resident (measured as the fixed part of the Vulkan reserve, `reserve_vulkan_for`; on an RX 9070 XT
        /// a buffer that would have left 673 MiB free went to system memory). Where the driver does not count the
        /// usage, its free bytes less that.
        pub fn room_left(&self) -> usize {
            let keep = self.room_kept();
            let Some(p) = self.parts.first() else { return 0 };
            match p.be.mem_used() {
                Some(u) => Self::room_from_usage(self.free0, self.used0, u, keep),
                None => p.be.mem_info().map_or(0, |m| m.0.saturating_sub(keep)),
            }
        }
        /// The weight bytes an arena may bring the first GPU to: where prompts borrow from it (`lends`) the reserve too,
        /// else the budget, which leaves the reserve free.
        fn arena_limit(&self, lends: bool) -> usize { if lends { self.cache_limit } else { self.parts[0].budget } }
        /// Before the first weight is up, on a single card: raise the weight budget to `weights` bytes by at most `give` of
        /// the reserve, for plain weights that do not fit beside the whole of it.
        pub fn reserve_give(&mut self, weights: usize, give: usize) {
            let (limit, one) = (self.cache_limit, self.parts.len() == 1);
            let Some(p) = self.parts.first_mut().filter(|p| one && p.budget < weights) else { return };
            p.budget = weights.min(p.budget + give).min(limit).max(p.budget);
        }
        /// Before the first expert is up, on a single card: keep `bytes` more free of weights for a prompt's buffers.
        pub fn reserve_take(&mut self, bytes: usize) {
            if let [p] = &mut self.parts[..] { p.budget = p.budget.saturating_sub(bytes).max(p.bytes); }
        }
        /// Whether the card has room for a prompt chunk's buffers: `rows` bytes, and its scratch (`prepare_nemo_chunk`
        /// of `floats` f32 and `scr` bytes) beyond what of it is there.
        pub fn chunk_fits(&self, rows: usize, floats: usize, scr: usize) -> bool {
            let Some(p) = self.parts.first() else { return false };
            let grows = |need: usize, held: usize| if held < need { (need, held) } else { (0, 0) };
            let (a, a0) = grows(4 * floats, self.nemo_scratch.lock().unwrap().as_ref().map_or(0, |b| b.len()));
            let (b, b0) = grows(scr, p.scr.lock().unwrap().len());
            // Held buffers are freed before their larger ones come: only the rest has to be free.
            let need = (rows + a + b).saturating_sub(a0 + b0);
            need <= self.room_for(need)
        }
        /// The bytes of the part's scratch a NemoChonk prompt chunk of `nt` tokens takes: the more of what the indexer
        /// needs for `keys` keys and, for `experts` = (up matrix, down matrix, experts, picks a token), what the routed
        /// experts need (`relu2_stream_at`, `relu2_stream_dev`), which use it in turns.
        pub fn chunk_scratch(&self, nt: usize, keys: usize, ih: usize, top: usize, experts: Option<(&Mat, &Mat, usize, usize)>) -> usize {
            let ex = experts.zip(self.parts.first()).map_or(0, |((up, down, ne, k), p)| relu2_room(nt, k, ne, (up.cols, down.cols, down.rows), moe_f8(&*p.be, up, down)));
            idx_room(nt, keys, ih, top).max(ex)
        }
        /// The scratch of a NemoChonk prompt chunk of `nt` tokens, allocated before its first layer: the recurrent layers'
        /// `nemo_scratch` (`gdp` floats a token, `nemo_gdp_floats`) and `scr` bytes of the part's scratch (`chunk_scratch`),
        /// at their full size at once, since growing the part's scratch holds the old buffer beside the new one. Returns
        /// the first `att` floats a token of `nemo_scratch` for the attention's rows: the recurrent and the attention
        /// layers take turns, so they share it. None when it does not fit.
        pub fn prepare_nemo_chunk(&self, nt: usize, gdp: usize, att: usize, scr: usize) -> Option<Buf> {
            let p = self.parts.first()?;
            let floats = gdp.max(att) * nt;
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * floats) {
                *sc = None;
                *sc = Some(big_alloc(&*p.be, 4 * floats).ok()?);
            }
            let scratch = sc.as_ref()?;
            let att = Buf::new(scratch.addr(), 4 * nt * att, scratch.clone());
            drop(sc);
            sections(p, &[scr])?;
            Some(att)
        }
        /// Free a prompt's scratch (`prepare_nemo_chunk`) before the expert cache takes its room back.
        pub fn finish_nemo_chunk(&self) {
            let Some(p) = self.parts.first() else { return };
            let _ = p.be.sync();
            *self.nemo_scratch.lock().unwrap() = None;
            *p.scr.lock().unwrap() = Buf::new(0, 0, ());
        }
        /// Drop the lent slots without copying them back (their model goes away).
        pub fn forget_lent(&mut self) {
            self.lent.clear();
            self.lending = false;
            self.tier_grow();
        }
        /// Free the least recently used expert slots of GPU `d` until `bytes` are freed or none is left, for state
        /// that is allocated after the cache filled. The budget falls by the same amount, so the cache does not take
        /// the room back. Returns the bytes freed.
        pub fn release(&mut self, d: usize, bytes: usize) -> usize {
            if self.parts[d].be.sync().is_err() { return 0; }
            // What frees VRAM is a whole arena chunk, or a slot allocated on its own: blocks (address, bytes) with
            // their slots, the block whose newest use is oldest first (an empty chunk before any). A chunk with a
            // pinned slot stays: that slot keeps it alive, so dropping it would free nothing.
            let chunks: Vec<(u64, usize)> = self.parts[d].arena.iter().map(|(b, _)| (b.addr(), b.len())).collect();
            let in_chunk = |ptr: u64| chunks.iter().copied().find(|&(a, n)| a <= ptr && ptr < a + n as u64);
            let mut blocks: std::collections::HashMap<(u64, usize), (u64, Vec<usize>)> = chunks.iter().map(|&c| (c, (0, vec![]))).collect();
            let mut held = std::collections::HashSet::new();
            for e in self.exs.iter().filter(|e| gpu_of(e.0) == d) {
                let t = self.tensor(e.0);
                let block = in_chunk(t.ptr).unwrap_or((t.ptr, t.bytes()));
                if self.pinned.contains(&e.1) { held.insert(block); continue; }
                let b = blocks.entry(block).or_default();
                b.0 = b.0.max(e.2);
                b.1.push(e.1);
            }
            blocks.retain(|k, _| !held.contains(k));
            let mut order: Vec<_> = blocks.into_iter().collect();
            order.sort_unstable_by_key(|&((a, _), (t, _))| (t, a));
            let mut freed = 0;
            self.placed_lru = None;
            for ((addr, len), (_, keys)) in order {
                if freed >= bytes { break; }
                for k in keys {
                    let p = self.ex.remove(&k).unwrap();
                    let (i, ..) = self.exs.swap_remove(p);
                    if p < self.exs.len() { self.ex.insert(self.exs[p].1, p); }
                    self.pending.remove(&i);
                    // The slot index stays taken: tensor ids are positions in `ts`.
                    let t = &mut self.parts[d].ts[(i & (1 << SHIFT) - 1) as usize];
                    *t = GpuTensor::new(t.ty, 0, 0, Buf::new(0, 0, ()));
                }
                self.parts[d].arena.retain(|(b, _)| b.addr() != addr);
                freed += len;
            }
            let p = &mut self.parts[d];
            p.bytes -= freed;
            p.budget = p.budget.saturating_sub(freed);
            freed
        }
        /// VRAM copy of one routed expert: uploaded on first use while under a GPU's STRATA_DS_GPU_EXPERTS share (GB), then the
        /// least recently used slot of the same shape is overwritten. Slots touched in the last 96 lookups are kept (the
        /// matrices of one layer's experts are in flight together). No slot to take: STAGED (copied up per use).
        /// `evict` false: a miss with no free room returns None, so the caller can run that expert on the CPU.
        /// Whether the expert that starts at `data` has a VRAM slot (no lookup is counted).
        pub fn resident(&self, data: &[u8]) -> bool {
            self.ex.get(&(data.as_ptr() as usize)).is_some_and(|&p| !self.pending.contains(&self.exs[p].0))
        }
        pub(super) fn plan_deepseek(&mut self, groups: &[(usize, usize, Option<usize>)]) {
            if self.parts.len() < 2 || !self.aff.is_empty() || std::env::var_os("STRATA_DS_NO_AFFINITY").is_some() { return; }
            let free: Vec<_> = self.parts.iter().map(|p| p.budget.saturating_sub(p.bytes)).collect();
            let local: Vec<_> = groups.iter().map(|g| g.2).collect();
            self.aff_bytes = vec![0; free.len()];
            for (&(base, len, _), d) in groups.iter().zip(expert_cards(&local, &free)) {
                self.aff.insert(base, d);
                self.aff_bytes[d] += len;
            }
        }

        /// The GPU that holds the experts of the stacked tensor at `base` (`len` bytes): picked on first sight as the
        /// GPU with the smallest share of its expert budget already promised. None with one GPU or
        /// STRATA_DS_NO_AFFINITY set (the old per-expert choice).
        fn affinity(&mut self, base: usize, len: usize) -> Option<usize> {
            let n = self.parts.len();
            if n < 2 || std::env::var_os("STRATA_DS_NO_AFFINITY").is_some() { return None; }
            if let Some(&d) = self.aff.get(&base) { return Some(d); }
            if self.aff_bytes.len() != n { self.aff_bytes = vec![0; n]; }
            let d = least_promised(&self.aff_bytes, &self.parts.iter().map(|p| p.budget).collect::<Vec<_>>())?;
            self.aff_bytes[d] += len;
            self.aff.insert(base, d);
            Some(d)
        }
        /// `expert` for an expert that belongs to the stacked tensor (`base`, `len`): see `affinity`.
        pub fn expert_grouped(&mut self, group: (usize, usize), data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, evict: bool) -> Option<u32> {
            self.group = Some(group);
            self.expert(data, ty, rows, cols, scale, evict)
        }
        pub fn expert(&mut self, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, evict: bool) -> Option<u32> {
            self.expert_before(data, ty, rows, cols, scale, evict, u64::MAX, None, false)
        }
        fn expert_before(&mut self, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, evict: bool, before: u64, victims: Option<&mut Victims>, replay: bool) -> Option<u32> {
            self.expert_on(data, ty, rows, cols, scale, evict, before, victims, replay, None, false)
        }
        fn placed_shape(&self, id: u32) -> PlacedShape {
            let t = self.tensor(id);
            (gpu_of(id), t.ty as u32, t.rows, t.cols)
        }
        fn placed_oldest(&mut self, shape: PlacedShape, cutoff: u64) -> Option<usize> {
            if self.placed_lru.is_none() {
                let mut index = PlacedLru::default();
                for (p, &(id, key, time, _)) in self.exs.iter().enumerate() {
                    if !self.pinned.contains(&key) {
                        index.buckets.entry(self.placed_shape(id)).or_default().insert((time, p));
                    }
                }
                self.placed_lru = Some(index);
            }
            self.placed_lru.as_ref()?.oldest(shape, cutoff)
        }
        fn placed_touch(&mut self, p: usize, new_slot: bool) {
            if self.placed_lru.is_none() { return; }
            let (id, key, time, _) = self.exs[p];
            if self.pinned.contains(&key) { return; }
            let shape = self.placed_shape(id);
            let bucket = self.placed_lru.as_mut().unwrap().buckets.entry(shape).or_default();
            if !new_slot { bucket.remove(&(time, p)); }
            bucket.insert((self.now, p));
        }
        pub(crate) fn placed_expert(&mut self, m: &Mat, card: usize, evict: bool) -> Option<u32> {
            self.expert_on(m.data, m.ty, m.rows, m.cols, m.scale, evict, u64::MAX, None, false, Some(card), false)
        }
        /// Reserve in router order under the cache lock, then let each card
        /// fill its own slots concurrently. No handle escapes before the join.
        pub(crate) fn placed_many(&mut self, jobs: &mut [(Mat, usize)]) {
            // The LRU protects the previous 96 lookups. A reservation must
            // never be reused while a transfer to it is outstanding.
            for batch in jobs.chunks_mut(96) {
                let mut copies = vec![vec![]; self.parts.len()];
                for (j, (m, card)) in batch.iter_mut().enumerate() {
                    let id = self.expert_on(m.data, m.ty, m.rows, m.cols, m.scale, true,
                        u64::MAX, None, false, Some(*card), true).unwrap_or(STAGED);
                    m.gpu = Some(id);
                    if id != STAGED && self.pending.contains(&id) {
                        copies[gpu_of(id)].push((j, id));
                    }
                }
                if copies.iter().all(Vec::is_empty) { continue; }
                let transfer = |(part, list): (&mut Part, &mut Vec<(usize, u32)>)| {
                    for (j, id) in list {
                        let m = &batch[*j].0;
                        if !Self::copy_slot(part, *id, m.data, m.scale) { *id = STAGED; }
                    }
                };
                if copies.iter().filter(|v| !v.is_empty()).count() > 1 {
                    self.parts.par_iter_mut().zip(&mut copies).for_each(transfer);
                } else {
                    self.parts.iter_mut().zip(&mut copies).for_each(transfer);
                }
                for (j, id) in copies.into_iter().flatten() {
                    // A failed copy stays pending. Stage this use and retry on the next hit.
                    if id == STAGED { batch[j].0.gpu = Some(STAGED); }
                    else { self.pending.remove(&id); }
                }
            }
        }
        fn expert_on(&mut self, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, evict: bool, before: u64, victims: Option<&mut Victims>, replay: bool, card: Option<usize>, defer: bool) -> Option<u32> {
            let group = self.group.take();
            self.reclaim();
            let k = data.as_ptr() as usize;
            self.now += 1;
            self.lookups += 1;
            let now = self.now;
            if self.lookups % 4096 == 0 {
                for e in &mut self.exs { e.3 *= 0.5; }
                if !replay { self.seen.retain(|_, c| { *c *= 0.5; *c >= 0.25 }); }
            }
            if let Some(&p) = self.ex.get(&k) {
                self.placed_touch(p, false);
                self.exs[p].2 = now;
                self.exs[p].3 += 1.0;
                let id = self.exs[p].0;
                if replay { return Some(id); }
                if self.pending.contains(&id) {
                    EX_LOOKUPS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return Some(if self.refill(id, data, scale) { id } else { STAGED });
                }
                if let Some(part) = self.parts.get_mut(gpu_of(id)) { part.hits += 1; }
                EX_LOOKUPS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Some(id);
            }
            if !replay { EX_LOOKUPS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
            // Local patch: all experts of one stacked tensor (a layer's gate_up or down) go to the same GPU, so a
            // layer's matvecs hit `batch_mats`' single-GPU path instead of two sequential batches with two readbacks.
            // The GPU with the most free budget used to win per expert, which spread every layer over both cards.
            let pref = group.and_then(|(base, len)| self.affinity(base, len));
            let room = |s: &Self, d: usize| s.expert_fits(d, data.len()).then(|| s.parts[d].budget.saturating_sub(s.parts[d].bytes));
            let pick = match card {
                Some(d) => room(self, d).map(|_| d),
                None => pref.filter(|&d| room(self, d).is_some())
                    .or_else(|| (0..self.parts.len()).filter_map(|d| room(self, d).map(|r| (r, d))).max().map(|(_, d)| d)),
            }.filter(|_| !self.lending);
            if !replay && let Some(d) = pick {
                let i = self.upload_expert(d, data, ty, rows, cols, scale)?;
                self.parts[d].fills += 1;
                self.ex.insert(k, self.exs.len());
                self.exs.push((i, k, now, 1.0));
                self.placed_touch(self.exs.len() - 1, true);
                return Some(i);
            }
            if !evict || self.parts.iter().all(|p| p.budget == 0) || data.len() > STAGE || std::env::var_os("STRATA_DS_NOEVICT").is_some() { return None; }
            let lfu = std::env::var_os("STRATA_DS_LFU").is_some();
            let Some(cutoff) = now.checked_sub(96).map(|n| n.min(before)) else { return Some(STAGED) };
            let matches = |id, key| {
                let t = self.tensor(id);
                card.is_none_or(|d| d == gpu_of(id)) && t.ty == ty && t.rows == rows && t.cols == cols && !self.pinned.contains(&key)
            };
            let victim = if let Some(d) = card && !lfu && !replay && victims.is_none() {
                self.placed_oldest((d, ty as u32, rows, cols), cutoff)
            } else if let Some(index) = victims.filter(|_| !lfu) {
                index.oldest((ty as u32, rows, cols), &self.exs, cutoff, matches)
            } else {
                self.exs.iter().enumerate().filter(|(_, e)| e.2 <= cutoff && matches(e.0, e.1))
                    .min_by(|(_, a), (_, b)| if lfu { a.3.total_cmp(&b.3).then(a.2.cmp(&b.2)) } else { a.2.cmp(&b.2) })
                    .map(|(p, _)| p)
            };
            let Some(p) = victim else { return Some(STAGED) };
            if lfu && self.exs[p].3 > 4.0 { return Some(STAGED); }
            let (i, old, _, _) = self.exs[p];
            if defer {
                // Mark the logical replacement unreadable until its card finishes copying.
                self.pending.insert(i);
            } else if !replay && !self.refill(i, data, scale) { return Some(STAGED); }
            self.ex.remove(&old);
            self.ex.insert(k, p);
            self.placed_touch(p, false);
            self.exs[p] = (i, k, now, 1.0);
            Some(i)
        }
        fn refill(&mut self, i: u32, data: &[u8], scale: f32) -> bool {
            if !Self::copy_slot(&mut self.parts[gpu_of(i)], i, data, scale) { return false; }
            self.pending.remove(&i);
            true
        }
        fn copy_slot(part: &mut Part, id: u32, data: &[u8], scale: f32) -> bool {
            let t = &mut part.ts[(id & (1 << SHIFT) - 1) as usize];
            if part.be.htod(data, &Buf::new(t.ptr, data.len(), ()), 0).is_err() { return false; }
            crate::weights::cold(data);
            t.scale = scale;
            part.fills += 1;
            true
        }
        /// Count one use of each candidate (an expert's matrices that are not all in VRAM, given as
        /// `(data, type, rows, cols, scale)`), then copy the most used of them into the slots of the least used resident
        /// expert when it has been used more often (by more than one). One expert at most a call: a copy over PCIe costs
        /// as much as the CPU takes for several experts, so a slot changes hands only for a lasting difference.
        /// The victim's slots were not touched in the last 96 lookups and the caller has synchronised the queue, so no
        /// kernel still reads them. Returns the index of the candidate that now is resident.
        pub fn admit(&mut self, cands: &[[(&[u8], GgmlType, usize, usize, f32); 2]]) -> Option<usize> {
            self.reclaim();
            let mut best: Option<(usize, f32)> = None;
            for (i, c) in cands.iter().enumerate() {
                let n = self.seen.entry(c[0].0.as_ptr() as usize).or_insert(0.0);
                *n += 1.0;
                if best.is_none_or(|b| *n > b.1) { best = Some((i, *n)); }
            }
            let (i, count) = best?;
            // Even a zero-frequency victim needs a lead of more than one.
            if count <= 1.0 { return None; }
            let now = self.now;
            // The coldest slot of each matrix's shape that is free to overwrite, on `gpu`: with several GPUs all the
            // matrices of the candidate end up on the GPU of the first one placed (resident or victim), so an expert's
            // GEMVs stay on one card.
            let victim = |s: &Self, ty: GgmlType, rows: usize, cols: usize, not: Option<usize>, gpu: Option<usize>| {
                coldest(s.exs.iter().enumerate().map(|(p, e)| (p, gpu_of(e.0), e.3)), gpu, count, |p| {
                    let (id, key, time, _) = s.exs[p];
                    if time + 96 > now || Some(p) == not { return false; }
                    let t = s.tensor(id);
                    t.ty == ty && t.rows == rows && t.cols == cols && !s.pinned.contains(&key)
                })
            };
            let mut gpu = cands[i].iter().find_map(|m| self.ex.get(&(m.0.as_ptr() as usize)).map(|&p| gpu_of(self.exs[p].0)));
            let mut plan = vec![];
            for &(data, ty, rows, cols, _) in &cands[i] {
                if self.ex.contains_key(&(data.as_ptr() as usize)) { continue; }
                let (p, d, _) = victim(self, ty, rows, cols, plan.first().map(|&(p, _)| p), gpu)?;
                gpu = Some(d);
                plan.push((p, data));
            }
            for (p, data) in plan {
                let (id, old, _, c) = self.exs[p];
                let (be, t) = (&self.parts[gpu_of(id)].be, self.tensor(id));
                if data.len() > t.bytes() || be.htod(data, &Buf::new(t.ptr, data.len(), ()), 0).is_err() { return None; }
                let scale = cands[i].iter().find(|m| std::ptr::eq(m.0, data)).unwrap().4;
                self.parts[gpu_of(id)].ts[(id & (1 << SHIFT) - 1) as usize].scale = scale;
                self.ex.remove(&old);
                self.seen.insert(old, c);
                let k = data.as_ptr() as usize;
                self.ex.insert(k, p);
                self.placed_lru = None;
                self.exs[p] = (id, k, now, self.seen.remove(&k).unwrap_or(count));
            }
            Some(i)
        }

        /// Make the matrix at `data` resident as a view of VRAM at `addr` that the caller owns (an expert pool slot),
        /// so lookups such as a prompt chunk's find it. Not counted against the budget, never evicted here; `unpin`
        /// before the slot changes. Nothing changes when the matrix already has an entry.
        pub fn pin(&mut self, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, addr: u64) {
            let k = data.as_ptr() as usize;
            if self.ex.contains_key(&k) { return; }
            let t = GpuTensor::new(ty, rows, cols, Buf::new(addr, data.len(), ())).with_scale(scale);
            // A position `unpin` gave back, else the end: a pool slot is pinned and unpinned for as long as it runs,
            // so appending would grow `ts` without bound.
            let Part { ts, free_ts, .. } = &mut self.parts[0];
            let i = take_ts(ts, free_ts, t) as u32;
            self.ex.insert(k, self.exs.len());
            self.exs.push((i, k, self.now, 0.0));
            self.placed_lru = None;
            self.pinned.insert(k);
        }
        /// Drop the `pin` of the matrix at `data`.
        pub fn unpin(&mut self, data: &[u8]) {
            let k = data.as_ptr() as usize;
            if !self.pinned.remove(&k) { return; }
            self.placed_lru = None;
            let p = self.ex.remove(&k).unwrap();
            let (i, ..) = self.exs.swap_remove(p);
            if p < self.exs.len() { self.ex.insert(self.exs[p].1, p); }
            { let Part { ts, free_ts, .. } = &mut self.parts[gpu_of(i)]; give_ts(ts, free_ts, (i & (1 << SHIFT) - 1) as usize) }
        }
        pub fn gemv(&self, i: u32, x: &[f32], y: &mut [f32], staged: Option<(&[u8], GgmlType, usize, usize, f32)>) {
            let p = &self.parts[if i == STAGED { 0 } else { gpu_of(i) }];
            p.be.put(x, &p.x, 0).unwrap();
            if let Some((d, ty, rows, cols, scale)) = staged {
                p.be.htod(d, &p.stage, 0).unwrap();
                let w = GpuTensor::new(ty, rows, cols, Buf::new(p.stage.addr(), d.len(), ())).with_scale(scale);
                p.be.gemv(&w, p.x.addr(), p.y.addr()).unwrap();
            } else {
                p.be.gemv(self.tensor(i), p.x.addr(), p.y.addr()).unwrap();
            }
            trip();
            let got: Vec<f32> = p.be.get(&p.y, 0, y.len()).unwrap();
            y.copy_from_slice(&got);
        }
        /// One gemv per matrix, all queued before a single readback per GPU. Job i reads x[i*xs..] (xs = 0: every
        /// job reads x) and writes its rows after job i-1's. Staged experts are uploaded once each into a temporary
        /// buffer, so a layer with both resident and staged experts still batches.
        pub fn batch_mats(&self, ms: &[Mat], x: &[f32], xs: usize) -> Option<Vec<f32>> {
            let on: Vec<usize> = ms.iter().map(|m| self.part_of(m)).collect::<Option<_>>()?;
            let first = *on.first()?;
            if on.iter().all(|&d| d == first) { return self.batch_on(first, ms, x, xs); }
            // Every GPU's batch is queued before the first readback, so the cards run their GEMVs at the same time.
            let mut y = vec![0f32; ms.iter().map(|m| m.rows).sum()];
            let mut queued = vec![];
            for d in 0..self.parts.len() {
                let idx: Vec<usize> = (0..ms.len()).filter(|&i| on[i] == d).collect();
                if idx.is_empty() { continue; }
                let sub: Vec<Mat> = idx.iter().map(|&i| ms[i]).collect();
                let subx: Vec<f32> = if xs == 0 { x.to_vec() } else { idx.iter().flat_map(|&i| x[i * xs..(i + 1) * xs].iter().copied()).collect() };
                queued.push((d, idx, self.batch_queue(d, &sub, &subx, xs)?));
            }
            for (d, idx, (owned, n)) in queued {
                let p = &self.parts[d];
                trip();
                let r = p.be.get(&p.y, 0, n).ok()?;
                drop(owned);
                let mut from = 0;
                for &i in &idx {
                    let to: usize = ms[..i].iter().map(|m| m.rows).sum();
                    y[to..to + ms[i].rows].copy_from_slice(&r[from..from + ms[i].rows]);
                    from += ms[i].rows;
                }
            }
            Some(y)
        }
        fn batch_on(&self, d: usize, ms: &[Mat], x: &[f32], xs: usize) -> Option<Vec<f32>> {
            let (owned, off) = self.batch_queue(d, ms, x, xs)?;
            let p = &self.parts[d];
            trip();
            let y = p.be.get(&p.y, 0, off).ok()?;
            drop(owned);
            Some(y)
        }
        /// `batch_on` without the readback: the staged weights (keep them until the results are read) and the rows queued.
        fn batch_queue(&self, d: usize, ms: &[Mat], x: &[f32], xs: usize) -> Option<(Buf, usize)> {
            let p = &self.parts[d];
            let nx = if xs == 0 { x.len() } else { ms.len() * xs };
            if nx > p.x.len() / 4 { return None; }
            let xsrc = &x[..nx];
            p.be.put(xsrc, &p.x, 0).ok()?;
            let (owned, ts) = self.tensors(p, &[ms])?;
            let mut off = 0;
            for (i, m) in ms.iter().enumerate() {
                if off + m.rows > p.y.len() / 4 { return None; }
                p.be.gemv(&ts[i], p.x.addr() + (4 * i * xs) as u64, p.y.addr() + (4 * off) as u64).ok()?;
                off += m.rows;
            }
            Some((owned, off))
        }
        /// `weights` as tensors for the GEMV: a view of each matrix (the staged ones live in the buffer returned first).
        pub(crate) fn tensors(&self, p: &Part, sides: &[&[Mat]]) -> Option<(Buf, Vec<GpuTensor>)> {
            Self::tensors_on(p, sides)
        }
        fn tensors_on(p: &Part, sides: &[&[Mat]]) -> Option<(Buf, Vec<GpuTensor>)> {
            let (b, ptrs) = Self::weights_on(p, sides)?;
            Some((b, Self::as_tensors(sides, ptrs)))
        }
        fn as_tensors(sides: &[&[Mat]], ptrs: Vec<u64>) -> Vec<GpuTensor> {
            sides.iter().flat_map(|s| s.iter()).zip(ptrs).map(|(m, a)| GpuTensor::new(m.ty, m.rows, m.cols, Buf::new(a, m.data.len(), ())).with_scale(m.scale)).collect()
        }
        /// The device addresses of the matrices of `sides`, in order. The staged ones are copied into one buffer (the
        /// first value; the caller keeps it until the results are read): one allocation for the chunk, because an
        /// allocation a matrix costs Vulkan over a millisecond each.
        pub(crate) fn weights(&self, p: &Part, sides: &[&[Mat]]) -> Option<(Buf, Vec<u64>)> {
            Self::weights_on(p, sides)
        }
        fn weights_on(p: &Part, sides: &[&[Mat]]) -> Option<(Buf, Vec<u64>)> {
            let n = Self::stage_bytes(sides);
            let b = if n == 0 { Buf::new(0, 0, ()) } else { p.be.alloc(n).ok()? };
            let ptrs = Self::stage_weights_on(p, sides, &b, 0)?;
            Some((b, ptrs))
        }
        fn stage_bytes(sides: &[&[Mat]]) -> usize {
            sides.iter().flat_map(|s| s.iter()).filter(|m| m.gpu == Some(STAGED))
                .map(|m| m.data.len().next_multiple_of(64)).sum()
        }
        /// The large recurrent projections share one prompt. Upload it once and
        /// read each output directly into its final vector, even past SCRATCH.
        pub(crate) fn nemo_projections(&self, ms: &[&Mat], xs: &[&[f32]]) -> Option<Vec<Vec<f32>>> {
            let d = self.part_of(ms.first()?)?;
            let p = &self.parts[d];
            let (cols, n) = (ms[0].cols, xs.len());
            if p.be.name() != "cuda" || xs.iter().any(|x| x.len() != cols)
                || ms.iter().any(|m| m.cols != cols || m.gpu == Some(STAGED) || self.part_of(m) != Some(d)) { return None; }
            let mut sizes = vec![4 * cols * n];
            sizes.extend(ms.iter().map(|m| 4 * m.rows * n));
            let (buf, off) = sections(p, &sizes)?;
            p.be.put(&xs.concat(), &buf, 0).ok()?;
            for (m, &at) in ms.iter().zip(&off[1..]) {
                p.be.gemm_dense(self.tensor(m.gpu?), n, buf.addr(), cols, buf.addr() + at as u64, m.rows, 0).ok()?;
            }
            trip();
            ms.iter().zip(&off[1..]).map(|(m, &at)| p.be.get(&buf, at / 4, n * m.rows).ok()).collect()
        }

        /// One projection of a group of Nemo experts. Preserve expert-major pair order
        /// so that the host can use the same tanh and weighted sum as the CPU path.
        pub(crate) fn nemo_iq_rows(&self, mats: &[Mat], counts: &[usize], ids: Option<&[i32]>, x: &[f32]) -> Option<Vec<f32>> {
            let first = mats.first()?;
            let d = self.part_of(first)?;
            let p = &self.parts[d];
            let (ty, rows, cols) = (first.ty, first.rows, first.cols);
            if p.be.name() != "cuda" || mats.len() != counts.len() || rows == 0 || cols == 0 || x.len() % cols != 0
                || rows % 16 != 0 || cols % 256 != 0 || first.int_dot().is_none()
                || mats.iter().any(|m| self.part_of(m) != Some(d) || m.scale != 1.0
                    || (m.ty, m.rows, m.cols) != (ty, rows, cols)) { return None; }
            let nx = x.len() / cols;
            let np = counts.iter().sum::<usize>();
            if np == 0 || ids.map_or(nx != np, |v| v.len() != np || v.iter().any(|&i| i as usize >= nx)) { return None; }
            let nt = counts.iter().map(|n| n.div_ceil(4)).sum::<usize>();
            // Output, float inputs, Q8_K bytes plus one f32 scale per block,
            // tile descriptors, optional source indices and staged weights.
            let (b, off) = sections(p, &[4 * np * rows, 4 * x.len(), 260 * (x.len() / 256),
                16 * nt, 4 * ids.map_or(0, |v| v.len()), Self::stage_bytes(&[mats])])?;
            let ptrs = self.stage_weights(p, &[mats], &b, off[5])?;
            let mut tiles = Vec::with_capacity(2 * nt);
            let mut start = 0;
            for (ptr, &count) in ptrs.into_iter().zip(counts) {
                for j in (0..count).step_by(4) {
                    tiles.extend([ptr, (start + j) as u64 | ((count - j).min(4) as u64) << 32]);
                }
                start += count;
            }
            p.be.htod(bytes_of(&tiles), &b, off[3]).ok()?;
            p.be.htod(bytes_of(x), &b, off[1]).ok()?;
            let at = |i: usize| b.addr() + off[i] as u64;
            let index = if let Some(ids) = ids { p.be.htod(bytes_of(ids), &b, off[4]).ok()?; at(4) } else { 0 };
            p.be.nemo_iq(ty, at(3), nt, index, at(1), at(2), b.addr(), rows, cols, nx).ok()?;
            trip();
            p.be.get(&b, 0, np * rows).ok()
        }

        fn stage_weights(&self, p: &Part, sides: &[&[Mat]], b: &Buf, off: usize) -> Option<Vec<u64>> {
            Self::stage_weights_on(p, sides, b, off)
        }
        fn stage_weights_on(p: &Part, sides: &[&[Mat]], b: &Buf, mut off: usize) -> Option<Vec<u64>> {
            sides.iter().flat_map(|s| s.iter()).map(|m| Some(match m.gpu? {
                STAGED => {
                    let ptr = b.addr() + off as u64;
                    p.be.htod(m.data, b, off).ok()?;
                    off += m.data.len().next_multiple_of(64);
                    ptr
                }
                t => p.resident_ptr(t)?,
            })).collect()
        }
        /// Inkling's routed experts of one token in one round trip: `gus[i]` x (n gates, then n ups), the activation
        /// on the device (`Backend::situ`, the gate and up rows of expert i times `gs[i]`), then `downs[i]` of that.
        /// The down outputs, one after another. None unless the matrices share one GPU that has the kernel.
        pub fn situ_experts(&self, gus: &[Mat], downs: &[Mat], gs: &[f32], x: &[f32], beta: f32, lb: f32) -> Option<Vec<f32>> {
            let d = self.part_of(gus.first()?)?;
            if gus.iter().chain(downs).any(|m| self.part_of(m) != Some(d)) { return None; }
            let (p, ne, nf, nl) = (&self.parts[d], gus.len(), downs[0].cols, downs[0].rows);
            if x.len() > p.x.len() / 4 || ne * (2 * nf + nl + 1) > p.y.len() / 4 { return None; }
            p.be.put(x, &p.x, 0).ok()?;
            p.be.put(gs, &p.y, ne * (2 * nf + nl)).ok()?;
            let ((owned, ts), at) = (self.tensors(p, &[gus, downs])?, |i: usize| p.y.addr() + (4 * i) as u64);
            for i in 0..ne { p.be.gemv(&ts[i], p.x.addr(), at(i * 2 * nf)).ok()?; }
            p.be.situ(p.y.addr(), nf, ne, at(ne * (2 * nf + nl)), beta, lb).ok()?;
            for i in 0..ne { p.be.gemv(&ts[ne + i], at(i * 2 * nf), at(ne * 2 * nf + i * nl)).ok()?; }
            trip();
            let y = p.be.get(&p.y, ne * 2 * nf, ne * nl).ok()?;
            drop(owned);
            Some(y)
        }
        /// Routed experts with separate gate/up/down matrices in one GPU round trip using `Backend::situ` on device.
        pub fn situ_experts_split(&self, gs: &[Mat], us: &[Mat], downs: &[Mat], x: &[f32], beta: f32, lb: f32) -> Option<Vec<f32>> {
            let d = self.part_of(gs.first()?)?;
            if gs.len() != us.len() || gs.len() != downs.len() { return None; }
            if gs.iter().chain(us).chain(downs).any(|m| self.part_of(m) != Some(d)) { return None; }
            let (p, ne, nf, nl) = (&self.parts[d], gs.len(), downs[0].cols, downs[0].rows);
            if x.len() > p.x.len() / 4 || ne * (2 * nf + nl) > p.y.len() / 4 { return None; }
            p.be.put(x, &p.x, 0).ok()?;
            let ((owned, ts), at) = (self.tensors(p, &[gs, us, downs])?, |i: usize| p.y.addr() + (4 * i) as u64);
            for i in 0..ne {
                p.be.gemv(&ts[i], p.x.addr(), at(i * 2 * nf)).ok()?;
                p.be.gemv(&ts[ne + i], p.x.addr(), at(i * 2 * nf + nf)).ok()?;
            }
            p.be.situ(p.y.addr(), nf, ne, 0, beta, lb).ok()?;
            for i in 0..ne {
                p.be.gemv(&ts[2 * ne + i], at(i * 2 * nf), at(ne * 2 * nf + i * nl)).ok()?;
            }
            trip();
            let y = p.be.get(&p.y, ne * 2 * nf, ne * nl).ok()?;
            drop(owned);
            Some(y)
        }
        /// The experts of `nt` tokens (1 to 4, rows of `x`) with a clamped SwiGLU (`Backend::swiglu_clamp`, `lim` > 0)
        /// in one round trip: GEMVs of the gates and ups, the clamp on the device, GEMVs of the downs, each weight read
        /// once for all the tokens. The down outputs [expert][token][rows].
        pub fn swiglu_experts(&self, gs: &[Mat], us: &[Mat], downs: &[Mat], x: &[f32], nt: usize, lim: f32) -> Option<Vec<f32>> {
            gs.first()?;
            if lim <= 0.0 || !(1..=4).contains(&nt) || gs.len() != us.len() || gs.len() != downs.len() { return None; }
            let d = batch_card(self.deepseek, gs.iter().chain(us).chain(downs).map(|m| m.gpu))?;
            Self::swiglu_experts_on(&self.parts[d], gs, us, downs, x, nt, lim)
        }
        pub(crate) fn swiglu_experts_on(p: &Part, gs: &[Mat], us: &[Mat], downs: &[Mat], x: &[f32], nt: usize, lim: f32) -> Option<Vec<f32>> {
            let (ne, nf, nl) = (gs.len(), downs[0].cols, downs[0].rows);
            if x.len() > p.x.len() / 4 || ne * nt * (2 * nf + nl) > p.y.len() / 4 - IDS { return None; }
            p.be.put(x, &p.x, 0).ok()?;
            // The same staging space serves successive layers and tokens. Reuse
            // prefill slots once their transfer stream has joined.
            let sides = [gs, us, downs];
            let bytes = Self::stage_bytes(&sides);
            let (owned, ts) = if bytes > 0 && bytes <= 3 * SLOT {
                let mut slots = p.slots.lock().unwrap();
                if slots.len() < bytes { *slots = p.be.alloc(bytes).ok()?; }
                let ptrs = Self::stage_weights_on(p, &sides, &slots, 0)?;
                (slots.clone(), Self::as_tensors(&sides, ptrs))
            } else {
                Self::tensors_on(p, &sides)?
            };
            let at = |i: usize| p.y.addr() + (4 * i) as u64;
            let mv = |w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize| if nt == 1 { p.be.gemv(w, x, y) } else { p.be.gemvn(w, x, xs, y, ys, nt) };
            let (cols, gu) = (gs[0].cols, ne * nt * nf);
            let refs: Vec<&GpuTensor> = ts.iter().collect();
            if nt > 1 || Self::gemv_many_on(p, &refs[..2 * ne], p.x.addr(), 0, 2 * ne, at(0)).is_none() {
                for i in 0..ne {
                    mv(&ts[i], p.x.addr(), cols, at(i * nt * nf), nf).ok()?;
                    mv(&ts[ne + i], p.x.addr(), cols, at(gu + i * nt * nf), nf).ok()?;
                }
            }
            p.be.swiglu_clamp(at(0), at(gu), gu, lim).ok()?;
            if nt > 1 || Self::gemv_many_on(p, &refs[2 * ne..], at(0), nf, 1, at(2 * gu)).is_none() {
                for i in 0..ne { mv(&ts[2 * ne + i], at(i * nt * nf), nf, at(2 * gu + i * nt * nl), nl).ok()?; }
            }
            trip();
            let y = p.be.get(&p.y, 2 * gu, ne * nt * nl).ok()?;
            drop(owned);
            Some(y)
        }
        /// `Backend::moe_gemv` over matrices of one shape wherever they sit: y + j * rows = W_j x[j / xg] (rows `xs`
        /// apart) for each W_j of `ws`, in one launch in place of one a matrix. The ids go to the last `IDS` words of
        /// `p.y`. None (the caller runs its loop) off CUDA, on mixed shapes, scaled weights or offsets past i32.
        /// ponytail: CUDA only; the Vulkan moe_gemv's id * stride may not be 64-bit, check before enabling it there.
        fn gemv_many(&self, p: &Part, ws: &[&GpuTensor], x: u64, xs: usize, xg: usize, y: u64) -> Option<()> {
            Self::gemv_many_on(p, ws, x, xs, xg, y)
        }
        /// One CUDA launch for all Hy4 heads even when a short context
        /// still uses the host attention reduction.
        pub(crate) fn head_rows(&self, ms: &[Mat], x: &[f32], stride: usize) -> Option<Vec<f32>> {
            let first = ms.first()?;
            let card = self.part_of(first)?;
            let p = self.parts.get(card)?;
            let n = ms.len() * first.rows;
            if p.be.name() != "cuda" || x.len() != stride * ms.len() || stride < first.cols
                || x.len() > p.x.len() / 4 || n + IDS > p.y.len() / 4 { return None; }
            let ws: Vec<_> = ms.iter().map(|m| {
                let id = m.gpu?;
                if id == STAGED || gpu_of(id) != card { return None; }
                Some(self.tensor(id))
            }).collect::<Option<_>>()?;
            p.be.put(x, &p.x, 0).ok()?;
            Self::gemv_many_on(p, &ws, p.x.addr(), stride, 1, p.y.addr())?;
            trip();
            p.be.get(&p.y, 0, n).ok()
        }
        pub(crate) fn gemv_many_on(p: &Part, ws: &[&GpuTensor], x: u64, xs: usize, xg: usize, y: u64) -> Option<()> {
            let w0 = ws.first()?;
            if p.be.name() != "cuda" || ws.len() > IDS || ws.iter().any(|w| w.ty != w0.ty || w.rows != w0.rows || w.cols != w0.cols || w.scale != 1.0) { return None; }
            let (base, g, ids) = expert_offsets(&ws.iter().map(|w| w.ptr).collect::<Vec<_>>())?;
            let at = p.y.len() / 4 - IDS;
            p.be.put(&ids, &p.y, at).ok()?;
            p.be.moe_gemv(w0.ty, w0.rows, w0.cols, base, g as usize, p.y.addr() + 4 * at as u64, ws.len(), x, xs, xg, y, None, 0).ok()
        }
        /// Whether `m` lives in VRAM of the first GPU (a staged matrix is copied up to it per use).
        pub fn on_first(&self, m: &Mat) -> bool { self.part_of(m) == Some(0) }
        pub(crate) fn part_of(&self, m: &Mat) -> Option<usize> {
            let i = m.gpu?;
            Some(if i == STAGED { 0 } else { gpu_of(i) })
        }
        /// W x[t] for every row of `xs` (one matrix, several activations). Uses the tensor-core GEMM when there are
        /// enough rows and the GEMV otherwise; staged weights are uploaded once for the whole batch.
        pub fn rows(&self, m: &Mat, xs: &[&[f32]]) -> Option<Vec<f32>> {
            if xs.is_empty() { return Some(vec![]); }
            self.rows_with(m, xs, |be, b, at, n| be.get(b, at, n).ok())
        }
        pub(in crate::deepseek) fn rows_with<R>(&self, m: &Mat, xs: &[&[f32]],
            read: impl FnOnce(&dyn Backend, &Buf, usize, usize) -> Option<R>) -> Option<R> {
            let i = m.gpu?;
            let d = if i == STAGED { 0 } else { gpu_of(i) };
            let p = &self.parts[d];
            if xs.is_empty() { return None; }
            if xs.iter().any(|x| x.len() != m.cols) { return None; }
            let n = xs.len();
            let mut flat = Vec::with_capacity(n * m.cols);
            for x in xs { flat.extend_from_slice(x); }
            let mut owned = vec![];
            let w = if i == STAGED {
                let b = p.be.alloc(m.data.len()).ok()?;
                p.be.htod(m.data, &b, 0).ok()?;
                owned.push(GpuTensor::new(m.ty, m.rows, m.cols, b).with_scale(m.scale));
                &owned[0]
            } else { self.tensor(i) };
            // Reuse the scratch pair when the chunk fits; otherwise allocate a GEMM-sized pair for this call.
            let y = if n * m.cols <= p.x.len() / 4 && n * m.rows <= p.y.len() / 4 {
                p.be.put(&flat, &p.x, 0).ok()?;
                if n <= 4 {
                    p.be.gemvn(w, p.x.addr(), m.cols, p.y.addr(), m.rows, n).ok()?;
                } else {
                    p.be.gemm_dense(w, n, p.x.addr(), m.cols, p.y.addr(), m.rows, 0).ok()?;
                }
                trip();
                read(&*p.be, &p.y, 0, n * m.rows)?
            } else {
                let xb = p.be.zeros::<f32>(n * m.cols).ok()?;
                let yb = p.be.zeros::<f32>(n * m.rows).ok()?;
                p.be.put(&flat, &xb, 0).ok()?;
                p.be.gemm_dense(w, n, xb.addr(), m.cols, yb.addr(), m.rows, 0).ok()?;
                trip();
                read(&*p.be, &yb, 0, n * m.rows)?
            };
            drop(owned);
            Some(y)
        }
        /// The routed experts of a chunk of tokens, all on the device. `x`: one row of activations a token. Expert i
        /// (`gus[i]`: its gate rows then its up rows, both times `gs[i]`; `downs[i]`) runs on `pairs[i]`, a list of (token, slot of the
        /// expert among the `k` of that token, router weight). Returns per token the weighted sum of these experts'
        /// outputs: one upload and one readback of a row a token, whatever the number of pairs.
        /// None when a matrix is on another GPU or the device has no room for the chunk.
        pub fn situ_chunk(&self, gus: &[Mat], downs: &[Mat], gs: &[f32], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, beta: f32, lb: f32) -> Option<Vec<f32>> {
            use crate::backend::GEMM_BM;
            let d = self.part_of(gus.first()?)?;
            if gus.iter().chain(downs).any(|m| self.part_of(m) != Some(d) || m.scale != 1.0) { return None; }
            let (p, nf, nl) = (&self.parts[d], downs[0].cols, downs[0].rows);
            let (nt, np) = (x.len() / nl, pairs.iter().map(|v| v.len()).sum::<usize>());
            // GEMM tiles [weights, first pair | pairs << 32] of the gate and up matrices, then of the down ones;
            // then per pair its token, and per (token, slot) the router weight and the pair (weight 0: not here).
            let (mut tiles, mut xrow) = (vec![], vec![]);
            let (mut wts, mut inv) = (vec![0f32; nt * k], vec![0i32; nt * k]);
            let mut shape = [(GgmlType::F32, 0, 0); 2];
            let (owned, ptrs) = self.weights(p, &[gus, downs])?;
            let mut ptrs = ptrs.into_iter();
            for (side, mats) in [gus, downs].into_iter().enumerate() {
                let mut m0 = 0;
                for (m, ps) in mats.iter().zip(pairs) {
                    let w = ptrs.next()?;
                    shape[side] = (m.ty, m.rows, m.cols);
                    for at in (0..ps.len()).step_by(GEMM_BM) {
                        tiles.extend([w, (m0 + at) as u64 | (GEMM_BM.min(ps.len() - at) as u64) << 32]);
                    }
                    m0 += ps.len();
                }
            }
            for &(t, j, w) in pairs.iter().flatten() {
                (wts[t * k + j], inv[t * k + j]) = (w, xrow.len() as i32);
                xrow.push(t as i32);
            }
            let (n_tiles, ints) = (tiles.len() / 4, 2 * tiles.len());
            let sc: Vec<f32> = pairs.iter().zip(gs).flat_map(|(ps, &s)| std::iter::repeat_n(s, ps.len())).collect();
            if x.len() > p.x.len() / 4 || ints + 2 * np + 2 * nt * k > p.y.len() / 4 { return None; }
            // Zeroed: the sums, then per pair the gate and up rows, then per pair the down rows.
            let b = p.be.alloc(4 * (nt * nl + np * (2 * nf + nl))).ok()?;
            let (ia, ya) = (|i: usize| p.y.addr() + 4 * i as u64, |i: usize| b.addr() + 4 * i as u64);
            let (gate_up, down) = (nt * nl, nt * nl + np * 2 * nf);
            p.be.put(x, &p.x, 0).ok()?;
            p.be.put(&tiles, &p.y, 0).ok()?;
            p.be.put(&xrow, &p.y, ints).ok()?;
            p.be.put(&wts, &p.y, ints + np).ok()?;
            p.be.put(&inv, &p.y, ints + np + nt * k).ok()?;
            p.be.put(&sc, &p.y, ints + np + 2 * nt * k).ok()?;
            let [(ty, rows, cols), (dty, drows, dcols)] = shape;
            p.be.gemm(ty, rows, cols, ia(0), n_tiles, p.x.addr(), nl, nt, ia(ints), ya(gate_up), 2 * nf, 0).ok()?;
            p.be.situ(ya(gate_up), nf, np, ia(ints + np + 2 * nt * k), beta, lb).ok()?;
            p.be.gemm(dty, drows, dcols, ia(4 * n_tiles), n_tiles, ya(gate_up), 2 * nf, np, 0, ya(down), nl, 0).ok()?;
            p.be.moe_combine_seq(b.addr(), ya(down), ia(ints + np), ia(ints + np + nt * k), k, 0, 0, nl, nt).ok()?;
            trip();
            let y = p.be.get(&b, 0, nt * nl).ok()?;
            drop(owned);
            Some(y)
        }
        /// SwiGLU experts of a chunk of tokens, all on the device, in four launches whatever the number of experts.
        /// `x`: one row of activations a token. Expert i (`gates[i]`, `ups[i]`, `downs[i]`) runs on `pairs[i]`, a list
        /// of (token, slot of the expert among the `k` of that token, router weight). Returns per token the weighted
        /// sum of these experts' outputs. `lim` > 0 clamps as `ops::swiglu_clamp` (an extra launch). None when a matrix
        /// is on another GPU or the chunk does not fit.
        pub fn swiglu_chunk(&self, gates: &[Mat], ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
            gates.first()?;
            let d = batch_card(self.deepseek, gates.iter().chain(ups).chain(downs).map(|m| if m.scale == 1.0 { m.gpu } else { None }))?;
            Self::swiglu_chunk_on(&self.parts[d], gates, ups, downs, pairs, x, k, lim)
        }
        pub(crate) fn swiglu_chunk_on(p: &Part, gates: &[Mat], ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
            use crate::backend::GEMM_BM;
            let (nf, nl) = (downs[0].cols, downs[0].rows);
            let (nt, np) = (x.len() / gates[0].cols, pairs.iter().map(|v| v.len()).sum::<usize>());
            // GEMM tiles [weights, first pair | pairs << 32] of the gates, the ups, the downs.
            let (mut tiles, mut xrow) = (vec![], vec![]);
            let (mut wts, mut inv) = (vec![0f32; nt * k], vec![0i32; nt * k]);
            let mut shape = [(GgmlType::F32, 0, 0); 3];
            let sides = [gates, ups, downs];
            // Experts with a staged matrix stream through three VRAM slots (on CUDA, where the copies overlap the
            // GEMMs): the resident experts first, then groups that fit a slot. Elsewhere `weights` copies them all.
            let staged = |i: usize| sides.iter().map(|s| if s[i].gpu == Some(STAGED) { s[i].data.len().next_multiple_of(256) } else { 0 }).sum::<usize>();
            let stream = p.be.beside_overlaps() && (0..gates.len()).any(|i| staged(i) > 0) && (0..gates.len()).all(|i| staged(i) <= SLOT);
            let slots = if stream {
                let mut b = p.slots.lock().unwrap();
                if b.len() < 3 * SLOT && let Ok(big) = p.be.alloc(3 * SLOT) { *b = big; }
                (b.len() >= 3 * SLOT).then(|| b.clone())
            } else { None };
            let mut order: Vec<usize> = (0..gates.len()).collect();
            // groups: (first, end) in `order`; copies: per group (host bytes, offset in the group's slot)
            let (mut groups, mut copies): (Vec<(usize, usize)>, Vec<Vec<(&[u8], usize)>>) = (vec![], vec![]);
            let mut at_of = vec![0u64; 3 * gates.len()];
            let owned = match &slots {
                Some(sb) => {
                    order.sort_by_key(|&i| staged(i) > 0);
                    let mut fill = SLOT;
                    for (o, &i) in order.iter().enumerate() {
                        for (side, mats) in sides.iter().enumerate() {
                            if mats[i].gpu != Some(STAGED) { at_of[3 * i + side] = p.resident_ptr(mats[i].gpu?)?; }
                        }
                        if staged(i) == 0 { continue; }
                        if fill + staged(i) > SLOT { groups.push((o, o)); copies.push(vec![]); fill = 0; }
                        let g = groups.len() - 1;
                        groups[g].1 = o + 1;
                        for (side, mats) in sides.iter().enumerate() {
                            if mats[i].gpu != Some(STAGED) { continue; }
                            at_of[3 * i + side] = sb.addr() + ((g % 3) * SLOT + fill) as u64;
                            copies[g].push((mats[i].data, (g % 3) * SLOT + fill));
                            fill += mats[i].data.len().next_multiple_of(256);
                        }
                    }
                    Buf::new(0, 0, ())
                }
                None => {
                    let (owned, ptrs) = Self::weights_on(p, &sides)?;
                    for (j, a) in ptrs.into_iter().enumerate() { at_of[3 * (j % gates.len()) + j / gates.len()] = a; }
                    owned
                }
            };
            // per expert in `order`: its first tile and its first pair
            let (mut tile_at, mut pair_at) = (vec![0usize; gates.len() + 1], vec![0usize; gates.len() + 1]);
            for (side, mats) in sides.iter().enumerate() {
                let mut m0 = 0;
                for (o, &i) in order.iter().enumerate() {
                    let (m, ps) = (&mats[i], &pairs[i]);
                    if m0 > 0 && shape[side] != (m.ty, m.rows, m.cols) { return None; }
                    shape[side] = (m.ty, m.rows, m.cols);
                    if side == 0 { (tile_at[o], pair_at[o]) = (tiles.len() / 2, m0); }
                    for at in (0..ps.len()).step_by(GEMM_BM) {
                        tiles.extend([at_of[3 * i + side], (m0 + at) as u64 | (GEMM_BM.min(ps.len() - at) as u64) << 32]);
                    }
                    m0 += ps.len();
                }
                if side == 0 { (tile_at[gates.len()], pair_at[gates.len()]) = (tiles.len() / 2, m0); }
            }
            for &i in &order {
                for &(t, j, w) in &pairs[i] {
                    (wts[t * k + j], inv[t * k + j]) = (w, xrow.len() as i32);
                    xrow.push(t as i32);
                }
            }
            let (n_tiles, ints) = (tiles.len() / 6, 2 * tiles.len());
            if ints + np + 2 * nt * k > p.y.len() / 4 { return None; }
            // A chunk whose activations do not fit the scratch (more than about 1950 tokens of 2560) gets its own
            // buffer for this call, as `rows` does, instead of each expert going through a round trip of its own.
            let xb = if x.len() > p.x.len() / 4 { Some(p.be.alloc(4 * x.len()).ok()?) } else { None };
            let xd = xb.as_ref().unwrap_or(&p.x);
            // Zeroed: the sums, then per pair the activation rows, then per pair the down rows.
            // A clamp keeps the ups apart (after the down rows) for the `swiglu_clamp` launch.
            let clamp = lim > 0.0;
            let b = p.be.alloc(4 * (nt * nl + np * (nf + nl) + if clamp { np * nf } else { 0 })).ok()?;
            let (ia, ya) = (|i: usize| p.y.addr() + 4 * i as u64, |i: usize| b.addr() + 4 * i as u64);
            let (act, down, upr) = (nt * nl, nt * nl + np * nf, nt * nl + np * (nf + nl));
            p.be.put(x, xd, 0).ok()?;
            p.be.put(&tiles, &p.y, 0).ok()?;
            p.be.put(&xrow, &p.y, ints).ok()?;
            p.be.put(&wts, &p.y, ints + np).ok()?;
            p.be.put(&inv, &p.y, ints + np + nt * k).ok()?;
            let [(gt, gr, gc), (ut, ur, uc), (dt, dr, dc)] = shape;
            // The experts order[a..b]: their tiles are contiguous on each side, their pairs too.
            let run = |a: usize, b: usize| -> Option<()> {
                let (t0, nn, p0, pn) = (tile_at[a], tile_at[b] - tile_at[a], pair_at[a], pair_at[b] - pair_at[a]);
                if nn == 0 { return Some(()); }
                p.be.gemm(gt, gr, gc, ia(4 * t0), nn, xd.addr(), gc, nt, ia(ints), ya(act), nf, 0).ok()?;
                if clamp {
                    p.be.gemm(ut, ur, uc, ia(4 * (n_tiles + t0)), nn, xd.addr(), uc, nt, ia(ints), ya(upr), nf, 0).ok()?;
                    p.be.swiglu_clamp(ya(act + p0 * nf), ya(upr + p0 * nf), pn * nf, lim).ok()?;
                } else {
                    p.be.gemm(ut, ur, uc, ia(4 * (n_tiles + t0)), nn, xd.addr(), uc, nt, ia(ints), ya(act), nf, 1).ok()?;
                }
                p.be.gemm(dt, dr, dc, ia(4 * (2 * n_tiles + t0)), nn, ya(act), nf, np, 0, ya(down), nl, 0).ok()
            };
            match &slots {
                None => run(0, gates.len())?,
                Some(sb) => {
                    // Step s: the GEMMs of group s - 2 (whose copies the stream waits for after step s - 1), then the
                    // copies of group s into the slot of group s - 3 (its GEMMs queued before this step's copies).
                    let ng = groups.len();
                    for st in 0..ng + 2 {
                        p.be.beside(&mut || {
                            let e = || anyhow::anyhow!("swiglu_chunk");
                            if st == 1 { run(0, groups[0].0).ok_or_else(e)?; }
                            if st >= 2 { run(groups[st - 2].0, groups[st - 2].1).ok_or_else(e)?; }
                            if st < ng { for &(d, off) in &copies[st] { p.be.htod(d, sb, off)?; } }
                            Ok(())
                        }).ok()?;
                    }
                    p.be.beside_join().ok()?;
                }
            }
            p.be.moe_combine_seq(b.addr(), ya(down), ia(ints + np), ia(ints + np + nt * k), k, 0, 0, nl, nt).ok()?;
            trip();
            let y = p.be.get(&b, 0, nt * nl).ok()?;
            drop(owned);
            Some(y)
        }
        /// NemoChonk's routed experts of a chunk of tokens (a decode token: one), all on the device. `x`: one row of
        /// activations a token. Expert i (`ups[i]`, `downs[i]`) runs on `pairs[i]` = (token, slot of the expert among the
        /// `k` of that token, router weight). Returns per token the weighted sum of these experts' down rows, bit for bit what
        /// one call for each run of equal `sums[i]` gives when the calls' results are added in turn (`relu2_chunk` calls, but for
        /// MXFP4 on 8-bit float products, `moe_f8`).
        /// The experts run in units of at most `MAX_PAIRS` pairs (an expert with more is split into runs of that many),
        /// each through the same activation rows: the GEMM of the ups, the clamped relu² (`Backend::relu_sqr`, `lim`)
        /// and the GEMM of the downs, its rows written to the pair's place in one buffer for all units; at the
        /// end one `moe_combine_seq` for each of the `sums` adds each token's slots in their order, whatever units the experts ran in. The
        /// activation scratch stays one unit's however long the chunk, and every expert of a prompt chunk can go into
        /// one call. Experts without a VRAM slot stream through the three staging slots (a
        /// unit with staged experts is one slot's group): where the copies run beside the GEMMs (`beside_overlaps`) a
        /// slot fills while the other two compute, elsewhere they queue in order. A staged expert goes up once a call (once
        /// a run when split).
        /// None when a matrix is on another GPU or scaled, the shapes differ, or a launch fails.
        #[allow(clippy::too_many_arguments)]
        pub fn relu2_stream(&self, ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], sums: &[usize], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
            self.relu2_core(ups, downs, pairs, Some(sums), Rows::Host(x), k, lim, None, None)
        }
        /// `relu2_chunk` on device rows: the activations are `nt` rows at `x` on the first GPU, the sums go to `out`
        /// (`nt` rows of the latent width), queued without a readback.
        #[allow(clippy::too_many_arguments)]
        pub fn relu2_stream_dev(&self, ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: u64, nt: usize, k: usize, lim: f32, out: &Buf) -> Option<()> {
            self.relu2_core(ups, downs, pairs, None, Rows::Dev { addr: x, nt }, k, lim, Some(out), None).map(|_| ())
        }
        /// `relu2_stream_dev` with each expert's (up, down) weights at the device addresses `at` on the first GPU (its VRAM
        /// slot or a prompt's staging), the matrices `ups` and `downs` giving only their shapes: nothing is staged here.
        #[allow(clippy::too_many_arguments)]
        pub fn relu2_stream_at(&self, ups: &[Mat], downs: &[Mat], at: &[(u64, u64)], pairs: &[Vec<(usize, usize, f32)>], x: u64, nt: usize, k: usize, lim: f32, out: &Buf) -> Option<()> {
            if at.len() != ups.len() { return None; }
            self.relu2_core(ups, downs, pairs, None, Rows::Dev { addr: x, nt }, k, lim, Some(out), Some(at)).map(|_| ())
        }
        /// NemoChonk's routed experts of a prompt chunk: expert i is `ups[i]`, the squared ReLU (clamped at `lim`) and
        /// `downs[i]`, applied to the token rows `pairs[i]` = (token, slot, weight) of `x`. Returns, per token, the
        /// weighted sum of the down rows of its slots `0..k` that these experts cover. Staged experts are copied up
        /// into one buffer for the call, so the caller bounds how many it passes. None when a matrix is on another GPU
        /// or the chunk does not fit the scratch buffers.
        pub fn relu2_chunk(&self, ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
            use crate::backend::GEMM_BM;
            let t0 = std::time::Instant::now();
            let d = self.part_of(ups.first()?)?;
            if ups.iter().chain(downs).any(|m| self.part_of(m) != Some(d) || m.scale != 1.0) { return None; }
            let (p, nf, nl) = (&self.parts[d], downs[0].cols, downs[0].rows);
            let (n, nt, np) = (ups.len(), x.len() / ups[0].cols, pairs.iter().map(|v| v.len()).sum::<usize>());
            let sides = [ups, downs];
            // Keep the staging area after the output rows. The synchronous readback
            // below finishes both GEMMs before the next group reuses this scratch.
            let need = 4 * (nt * nl + np * (nf + nl));
            let (b, off) = sections(p, &[need.next_multiple_of(64), Self::stage_bytes(&sides)])?;
            let ptrs = self.stage_weights(p, &sides, &b, off[1])?;
            // GEMM tiles [weights, first pair | pairs << 32] of the ups, then of the downs.
            let (mut tiles, mut xrow) = (vec![], vec![]);
            let (mut wts, mut inv) = (vec![0f32; nt * k], vec![0i32; nt * k]);
            let mut shape = [(GgmlType::F32, 0, 0); 2];
            for (side, mats) in sides.iter().enumerate() {
                let mut m0 = 0;
                for (i, (m, ps)) in mats.iter().zip(pairs).enumerate() {
                    if m0 > 0 && shape[side] != (m.ty, m.rows, m.cols) { return None; }
                    shape[side] = (m.ty, m.rows, m.cols);
                    for at in (0..ps.len()).step_by(GEMM_BM) {
                        tiles.extend([ptrs[side * n + i], (m0 + at) as u64 | (GEMM_BM.min(ps.len() - at) as u64) << 32]);
                    }
                    m0 += ps.len();
                }
            }
            for ps in pairs {
                for &(t, j, w) in ps {
                    (wts[t * k + j], inv[t * k + j]) = (w, xrow.len() as i32);
                    xrow.push(t as i32);
                }
            }
            let (n_tiles, ints) = (tiles.len() / 4, 2 * tiles.len());
            if np == 0 || ints + np + 2 * nt * k > p.y.len() / 4 { return None; }
            let xb = if x.len() > p.x.len() / 4 { Some(p.be.alloc(4 * x.len()).ok()?) } else { None };
            let xd = xb.as_ref().unwrap_or(&p.x);
            // Only the combine adds to old values. Both GEMMs overwrite every pair.
            p.be.memset(&Buf::new(b.addr(), 4 * nt * nl, b.clone())).ok()?;
            let (ia, ya) = (|i: usize| p.y.addr() + 4 * i as u64, |i: usize| b.addr() + 4 * i as u64);
            let (act, down) = (nt * nl, nt * nl + np * nf);
            p.be.put(x, xd, 0).ok()?;
            // One copy for the two tile lists, input row indices, weights and inverse map.
            let mut meta = Vec::with_capacity(4 * (ints + np + 2 * nt * k));
            // Decode has just one activation per selected expert. Put both ID lists in
            // the tile space so the two GEMVs share the same metadata upload.
            let vectors = if nt == 1 && pairs.iter().all(|ps| ps.len() == 1)
                && matches!(p.be.name(), "cuda" | "vulkan")
                && crate::nemochonk::forward::fast() {
                expert_offsets(&ptrs[..n]).zip(expert_offsets(&ptrs[n..]))
            } else { None };
            if let Some((up, down)) = &vectors {
                meta.extend_from_slice(bytes_of(&up.2));
                meta.extend_from_slice(bytes_of(&down.2));
                meta.resize(4 * ints, 0);
            } else {
                meta.extend_from_slice(bytes_of(&tiles));
            }
            meta.extend_from_slice(bytes_of(&xrow));
            meta.extend_from_slice(bytes_of(&wts));
            meta.extend_from_slice(bytes_of(&inv));
            p.be.htod(&meta, &p.y, 0).ok()?;
            let t1 = std::time::Instant::now();
            let [(ut, ur, uc), (dt, dr, dc)] = shape;
            if let Some((up, dn)) = vectors {
                p.be.moe_gemv(ut, ur, uc, up.0, up.1, ia(0), n, xd.addr(), uc, n, ya(act), None, 0).ok()?;
                p.be.relu_sqr(ya(act), np * nf, lim).ok()?;
                p.be.moe_gemv(dt, dr, dc, dn.0, dn.1, ia(n), n, ya(act), nf, 1, ya(down), None, 0).ok()?;
            } else {
                p.be.gemm(ut, ur, uc, ia(0), n_tiles, xd.addr(), uc, nt, ia(ints), ya(act), nf, 0).ok()?;
                p.be.relu_sqr(ya(act), np * nf, lim).ok()?;
                p.be.gemm(dt, dr, dc, ia(4 * n_tiles), n_tiles, ya(act), nf, np, 0, ya(down), nl, 0).ok()?;
            }
            p.be.moe_combine_seq(b.addr(), ya(down), ia(ints + np), ia(ints + np + nt * k), k, 0, 0, nl, nt).ok()?;
            let t2 = std::time::Instant::now();
            trip();
            let y = p.be.get(&b, 0, nt * nl).ok()?;
            let t3 = std::time::Instant::now();
            RELU2_T[0].fetch_add((t1 - t0).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            RELU2_T[1].fetch_add((t2 - t1).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            RELU2_T[2].fetch_add((t3 - t2).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            Some(y)
        }
        /// `relu2_chunk` with the activations on the host or at a device address (`Rows`), the sums read back or left
        /// in `out`. `sums`: as `relu2_stream`, None one sum.
        #[allow(clippy::too_many_arguments)]
        fn relu2_core(&self, ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], sums: Option<&[usize]>, x: Rows, k: usize, lim: f32, out: Option<&Buf>, at: Option<&[(u64, u64)]>) -> Option<Vec<f32>> {
            use crate::backend::GEMM_BM;
            let t0 = std::time::Instant::now();
            let ne = ups.len();
            if ne == 0 || downs.len() != ne || pairs.len() != ne || sums.is_some_and(|s| s.len() != ne || !s.is_sorted()) { return None; }
            let d = match at {
                Some(_) => if ups.iter().chain(downs).all(|m| m.scale == 1.0) { 0 } else { return None },
                None => batch_card(self.deepseek, ups.iter().chain(downs).map(|m| if m.scale == 1.0 { m.gpu } else { None }))?,
            };
            // Device rows live on the first GPU.
            if matches!(x, Rows::Dev { .. }) && d != 0 { return None; }
            let (p, nf, nl) = (&self.parts[d], downs[0].cols, downs[0].rows);
            let nt = match x { Rows::Host(x) => x.len() / ups[0].cols, Rows::Dev { nt, .. } => nt };
            if out.is_some_and(|o| o.len() < 4 * nt * nl) { return None; }
            let sides = [ups, downs];
            let shape = |m: &Mat| (m.ty, m.rows, m.cols);
            if ups.iter().any(|m| shape(m) != shape(&ups[0])) || downs.iter().any(|m| shape(m) != shape(&downs[0])) { return None; }
            // Items: an expert's pairs in runs of at most MAX_PAIRS (an expert used by more tokens is split, its weights
            // named by each run).
            let its: Vec<(usize, &[(usize, usize, f32)])> = (0..ne).flat_map(|i| pairs[i].chunks(MAX_PAIRS).map(move |c| (i, c))).collect();
            let staged = |i: usize| if at.is_some() { 0 } else { sides.iter().map(|s| { let m = &s[its[i].0]; if m.gpu == Some(STAGED) { m.data.len().next_multiple_of(256) } else { 0 } }).sum::<usize>() };
            if (0..its.len()).any(|i| staged(i) > SLOT) { return None; }
            let mut order: Vec<usize> = (0..its.len()).collect();
            order.sort_by_key(|&i| staged(i) > 0);
            // Units: (first, end) in `order`, the resident experts first; a unit with staged experts is one slot's group.
            let (mut units, mut group): (Vec<(usize, usize)>, Vec<Option<usize>>) = (vec![], vec![]);
            let (mut fill, mut np_u, mut ng) = (0usize, 0usize, 0usize);
            for (o, &i) in order.iter().enumerate() {
                let st = staged(i);
                let new = units.is_empty() || np_u + its[i].1.len() > MAX_PAIRS || (st > 0 && (group.last() == Some(&None) || fill + st > SLOT));
                if new {
                    units.push((o, o));
                    group.push(if st > 0 { ng += 1; Some(ng - 1) } else { None });
                    (fill, np_u) = (0, 0);
                }
                units.last_mut().unwrap().1 = o + 1;
                np_u += its[i].1.len();
                fill += st;
            }
            let slots = if ng > 0 {
                let mut b = p.slots.lock().unwrap();
                if b.len() < 3 * SLOT { *b = p.be.alloc(3 * SLOT).ok().unwrap_or(Buf::new(0, 0, ())); }
                if b.len() < 3 * SLOT { return None; }
                Some(b.clone())
            } else { None };
            // Per unit: the weights' addresses, and the copies of its slot group.
            let mut at_of = vec![0u64; 2 * its.len()];
            let mut copies: Vec<Vec<(&[u8], usize)>> = vec![vec![]; ng];
            for (u, &(a, b)) in units.iter().enumerate() {
                let mut off = 0;
                for &i in &order[a..b] {
                    for (side, m) in sides.iter().map(|s| &s[its[i].0]).enumerate() {
                        if let Some(at) = at { at_of[2 * i + side] = if side == 0 { at[its[i].0].0 } else { at[its[i].0].1 }; continue; }
                        if m.gpu != Some(STAGED) { at_of[2 * i + side] = self.tensor(m.gpu?).ptr; continue; }
                        let at = (group[u]? % 3) * SLOT + off;
                        at_of[2 * i + side] = slots.as_ref()?.addr() + at as u64;
                        copies[group[u]?].push((m.data, at));
                        off += m.data.len().next_multiple_of(256);
                    }
                }
            }
            let ((ut, ur, uc), (dt, dr, dc)) = (shape(&ups[0]), shape(&downs[0]));
            // MXFP4 experts on 8-bit float cooperative matrices (`moe_f8`) where the device has them, the rows as two
            // E4M3 parts (hi + lo); elsewhere the int8 GEMM (`gemm`).
            let f8 = moe_f8(&*p.be, &ups[0], &downs[0]);
            // Device tables: per unit its up tiles, then its down tiles [weights, first pair | pairs << 32] (pairs counted
            // from the unit's first); per pair its token; per unit and (token, slot) the router weight and the pair in the
            // unit (weight 0: another unit's). With `moe_f8` an expert of at least 512 pairs takes tiles of 256 rows
            // while 256 are left (its weights decoded once for twice the rows), at the front of each side.
            let big = |n: usize| if f8 && n >= 512 { n / 256 * 256 } else { 0 };
            let (mut tiles, mut xrow, mut meta) = (vec![], vec![], vec![]);  // meta: first up tile, tiles a side, first pair, pairs, 256-row tiles a side
            for &(a, b) in &units {
                let t0 = tiles.len() / 2;
                for side in 0..2 {
                    for wide in [true, false] {
                        let mut m0 = 0;
                        for &i in &order[a..b] {
                            let (ps, nb) = (its[i].1.len(), big(its[i].1.len()));
                            let (r, bm) = if wide { (0..nb, 256) } else { (nb..ps, GEMM_BM) };
                            for at in r.step_by(bm) {
                                tiles.extend([at_of[2 * i + side], (m0 + at) as u64 | (bm.min(ps - at) as u64) << 32]);
                            }
                            m0 += ps;
                        }
                    }
                }
                let pn: usize = order[a..b].iter().map(|&i| its[i].1.len()).sum();
                let nb: usize = order[a..b].iter().map(|&i| big(its[i].1.len()) / 256).sum();
                meta.push((t0, (tiles.len() / 2 - t0) / 2, xrow.len(), pn, nb));
                for &i in &order[a..b] { xrow.extend(its[i].1.iter().map(|&(t, ..)| t as i32)); }
            }
            let (ints, nu, np) = (2 * tiles.len(), units.len(), xrow.len());
            if np == 0 { return None; }
            // Per (token, slot) one row index, and in the table of its expert's sum the weight, the same whatever unit the pair
            // ran in. Elsewhere the weight is 0 (another sum's slot, or an expert that runs on the CPU, with row 0): an f32 sum
            // with 0 leaves it unchanged.
            let ns = sums.map_or(0, |s| s[ne - 1]) + 1;
            let (mut wts, mut inv) = (vec![0f32; ns * nt * k], vec![0i32; nt * k]);
            let mut grow = 0usize;
            for &(a, b) in &units {
                for &i in &order[a..b] {
                    for &(t, j, w) in its[i].1 {
                        (wts[(sums.map_or(0, |s| s[its[i].0]) * nt + t) * k + j], inv[t * k + j]) = (w, grow as i32);
                        grow += 1;
                    }
                }
            }
            if grow != np { return None; }
            let maxp = meta.iter().map(|m| m.3).max().unwrap_or(0);
            // `chunk_scratch` allows for these sizes.
            let (sb, o) = sections(p, &relu2_sizes(ints, np, maxp, nt, k, ns, (uc, nf, nl), f8, out.is_none()))?;
            let xb = match x { Rows::Host(x) if x.len() > p.x.len() / 4 => Some(p.be.alloc(4 * x.len()).ok()?), _ => None };
            let xa = match x { Rows::Host(_) => xb.as_ref().unwrap_or(&p.x).addr(), Rows::Dev { addr, .. } => addr };
            let (ia, ya) = (|i: usize| sb.addr() + 4 * i as u64, |i: usize| sb.addr() + o[i] as u64);
            if let Rows::Host(x) = x { p.be.put(x, xb.as_ref().unwrap_or(&p.x), 0).ok()?; }
            // The sums: in the scratch, or in the caller's rows.
            let sum = out.map_or(ya(1), |b| b.addr());
            p.be.put(&tiles, &sb, 0).ok()?;
            p.be.put(&xrow, &sb, ints).ok()?;
            p.be.put(&inv, &sb, ints + np).ok()?;
            p.be.put(&wts, &sb, ints + np + nt * k).ok()?;
            // The sums start at zero, cleared on the device rather than uploaded.
            p.be.memset(&Buf::new(sum, 4 * nt * nl, out.cloned().unwrap_or_else(|| sb.clone()))).ok()?;
            let t1 = std::time::Instant::now();
            let run = |u: usize| -> Option<()> {
                let (t0, nn, p0, pn, nb) = meta[u];
                if nn == 0 { return Some(()); }
                if f8 {
                    // The unit's x rows in pair order to E4M3, the ups with the squared ReLU in their epilogue (halves),
                    // its rows to E4M3, the downs; the 256-row tiles first, then the others.
                    p.be.quant_f8(xa, uc, false, ia(ints + p0), uc, pn, ya(4), 2 * uc, ya(5)).ok()?;
                    p.be.moe_f8(ia(4 * t0), nb, true, ur, uc, ya(4), 2 * uc, ya(5), 0, ya(2), nf, Some(lim)).ok()?;
                    p.be.moe_f8(ia(4 * (t0 + nb)), nn - nb, false, ur, uc, ya(4), 2 * uc, ya(5), 0, ya(2), nf, Some(lim)).ok()?;
                    p.be.quant_f8(ya(2), nf, true, 0, nf, pn, ya(6), 2 * nf, ya(7)).ok()?;
                    p.be.moe_f8(ia(4 * (t0 + nn)), nb, true, dr, dc, ya(6), 2 * nf, ya(7), 0, ya(3) + 4 * (p0 * nl) as u64, nl, None).ok()?;
                    p.be.moe_f8(ia(4 * (t0 + nn + nb)), nn - nb, false, dr, dc, ya(6), 2 * nf, ya(7), 0, ya(3) + 4 * (p0 * nl) as u64, nl, None).ok()?;
                } else {
                    p.be.gemm(ut, ur, uc, ia(4 * t0), nn, xa, uc, nt, ia(ints + p0), ya(2), nf, 0).ok()?;
                    p.be.relu_sqr(ya(2), pn * nf, lim).ok()?;
                    p.be.gemm(dt, dr, dc, ia(4 * (t0 + nn)), nn, ya(2), nf, pn, 0, ya(3) + 4 * (p0 * nl) as u64, nl, 0).ok()?;
                }
                Some(())
            };
            match &slots {
                None => for u in 0..nu { run(u)?; },
                Some(sl) => {
                    // Step s: the units of group s - 2 (whose copies the queue waits for after step s - 1), then the
                    // copies of group s into the slot of group s - 3 (whose units were queued before them).
                    let first_staged = group.iter().position(|g| g.is_some()).unwrap_or(nu);
                    let steps = (0..ng + 2).try_for_each(|st| p.be.beside(&mut || {
                        let e = || anyhow::anyhow!("relu2_chunk");
                        if st == 1 { for u in 0..first_staged { run(u).ok_or_else(e)?; } }
                        if st >= 2 { run(first_staged + st - 2).ok_or_else(e)?; }
                        if st < ng { for &(d, off) in &copies[st] { p.be.htod(d, sl, off)?; } }
                        Ok(())
                    }));
                    // Joined also when a step failed (a backend without `relu_sqr`, CUDA and HIP, fails the first unit),
                    // so no copy is left running into the slots.
                    p.be.beside_join().ok()?;
                    steps.ok()?;
                }
            }
            // Each sum in slot order, added to the ones before: no result depends on how the units split the experts.
            for s in 0..ns { p.be.moe_combine_seq(sum, ya(3), ia(ints + np + (s + 1) * nt * k), ia(ints + np), k, 0, 0, nl, nt).ok()?; }
            let t2 = std::time::Instant::now();
            if out.is_some() {
                RELU2_T[0].fetch_add((t1 - t0).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                RELU2_T[1].fetch_add((t2 - t1).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                return Some(vec![]);
            }
            trip();
            let y = p.be.get(&sb, o[1] / 4, nt * nl).ok()?;
            let t3 = std::time::Instant::now();
            RELU2_T[0].fetch_add((t1 - t0).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            RELU2_T[1].fetch_add((t2 - t1).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            RELU2_T[2].fetch_add((t3 - t2).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            Some(y)
        }
        /// A device copy of `v` on the first GPU. Up to `SMALL_MAX` bytes it is a slice of a shared 4 MiB chunk (256 B
        /// aligned), because a HIP allocation rounds up to 2 MiB and NemoChonk's ~480 per-layer vectors would otherwise
        /// take ~870 MiB for 84 MiB of data. Larger vectors get their own allocation.
        pub fn small_f32(&self, v: &[f32]) -> Option<Buf> {
            let p = self.parts.first()?;
            let bytes = 4 * v.len().max(1);
            let b = if bytes > SMALL_MAX || !arena_on(&*p.be) { p.be.alloc(bytes).ok()? } else {
                let mut cur = self.small.lock().unwrap();
                let len = bytes.next_multiple_of(CHUNK_ALIGN);
                if !cur.as_ref().is_some_and(|(c, used)| used + len <= c.len()) { *cur = Some((p.be.alloc(SMALL_CHUNK).ok()?, 0)); }
                let (chunk, used) = cur.as_mut().unwrap();
                let view = Buf::new(chunk.addr() + *used as u64, bytes, chunk.clone());
                *used += len;
                view
            };
            if !v.is_empty() { p.be.put(v, &b, 0).ok()?; } else { p.be.put(&[0f32], &b, 0).ok()?; }
            Some(b)
        }
        /// Device copy of one NemoChonk recurrent layer's state and small weights (`nemo_gdp_step`), on the first GPU.
        /// `conv_w` is `[channel][tap]`; `a`, `dtb` and `norm` are the layer's f32 vectors.
        pub fn nemo_gdp_new(&self, conv_w: &[f32], a: &[f32], dtb: &[f32], norm: &[f32], conv_len: usize, state_len: usize, work_len: usize) -> Option<NemoGdp> {
            self.parts.first()?;
            let up = |v: &[f32]| self.small_f32(v);
            let zero = |n: usize| -> Option<Buf> { up(&vec![0f32; n]) };
            Some(NemoGdp { conv_w: up(conv_w)?, a: up(a)?, dtb: up(dtb)?, norm: up(norm)?, conv: zero(conv_len)?, state: zero(state_len)?, work: zero(work_len)? })
        }
        /// Replace the device conv state and delta-net state of `g` (host values are authoritative after a CPU forward).
        pub fn nemo_gdp_set(&self, g: &NemoGdp, conv: &[f32], state: &[f32]) -> Option<()> {
            let p = self.parts.first()?;
            p.be.put(conv, &g.conv, 0).ok()?;
            p.be.put(state, &g.state, 0).ok()
        }
        /// The device conv state and delta-net state of `g`.
        pub fn nemo_gdp_get(&self, g: &NemoGdp, conv_len: usize, state_len: usize) -> Option<(Vec<f32>, Vec<f32>)> {
            let p = self.parts.first()?;
            trip();
            Some((p.be.get(&g.conv, 0, conv_len).ok()?, p.be.get(&g.state, 0, state_len).ok()?))
        }
        /// NemoChonk's MoE input of one token in one round trip: the router logits `gate` and the latent `lat` of `xr`, then the
        /// shared expert on `xc` (its up `up_sh`, the clamped squared ReLU, its down `down_sh`). Returns (logits, latent, shared
        /// down rows). None unless the four matrices are in VRAM on the first GPU.
        pub fn nemo_moe_in(&self, gate: &Mat, lat: &Mat, up_sh: &Mat, down_sh: &Mat, xr: &[f32], xc: &[f32], lim: f32) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            let p = self.parts.first()?;
            let all = [*gate, *lat, *up_sh, *down_sh];
            if all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (ng, nl, nu, nd) = (gate.rows, lat.rows, up_sh.rows, down_sh.rows);
            if xr.len() + xc.len() > p.x.len() / 4 || ng + nl + nu + nd > p.y.len() / 4 { return None; }
            let (owned, ts) = self.tensors(p, &[&all[..]])?;
            p.be.put(xr, &p.x, 0).ok()?;
            p.be.put(xc, &p.x, xr.len()).ok()?;
            let (xa, ya) = (p.x.addr(), p.y.addr());
            let y = |i: usize| ya + 4 * i as u64;
            p.be.gemv(&ts[0], xa, y(0)).ok()?;
            p.be.gemv(&ts[1], xa, y(ng)).ok()?;
            p.be.gemv(&ts[2], xa + 4 * xr.len() as u64, y(ng + nl)).ok()?;
            p.be.relu_sqr(y(ng + nl), nu, lim).ok()?;
            p.be.gemv(&ts[3], y(ng + nl), y(ng + nl + nu)).ok()?;
            trip();
            let mut v = p.be.get(&p.y, 0, ng + nl + nu + nd).ok()?;
            drop(owned);
            let shared = v.split_off(ng + nl + nu)[..].to_vec();
            v.truncate(ng + nl);
            let latent = v.split_off(ng);
            Some((v, latent, shared))
        }
        /// NemoChonk's MoE projections of a prompt chunk of `nt` tokens in one round trip: the router `gate` and the
        /// latent `lat` on the routed rows `xr`, the shared expert (`up_sh`, the clamped squared ReLU, `down_sh`) on
        /// the conditioned rows `xc`. Returns (logits, latent, shared down rows), each token-major. None unless the
        /// four matrices are in VRAM on the first GPU or the chunk does not fit the scratch.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_moe_chunk_in(&self, gate: &Mat, lat: &Mat, up_sh: &Mat, down_sh: &Mat, xr: &[f32], xc: &[f32], nt: usize, lim: f32) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            let p = self.parts.first()?;
            let all = [*gate, *lat, *up_sh, *down_sh];
            if all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (ne, nl, nu, nd) = (gate.rows, lat.rows, up_sh.rows, down_sh.rows);
            if nt == 0 || xr.len() != nt * gate.cols || xc.len() != nt * up_sh.cols
                || lat.cols != gate.cols || up_sh.cols != gate.cols || down_sh.cols != nu { return None; }
            // Scratch floats: xr, xc, the up rows, then the logits, latent and shared down rows (contiguous outputs).
            let sizes = [xr.len(), xc.len(), nt * nu, nt * ne, nt * nl, nt * nd];
            let total: usize = sizes.iter().sum();
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * total) { *sc = None; *sc = Some(p.be.alloc(4 * total).ok()?); }
            let base = sc.as_ref()?.addr();
            let at = |i: usize| base + 4 * sizes[..i].iter().sum::<usize>() as u64;
            let (xa, xca, act, lg, la, sh) = (at(0), at(1), at(2), at(3), at(4), at(5));
            let (owned, ts) = self.tensors(p, &[&all[..]])?;
            p.be.put(xr, sc.as_ref()?, 0).ok()?;
            p.be.put(xc, sc.as_ref()?, sizes[0]).ok()?;
            if nt <= 4 {
                p.be.gemvn(&ts[0], xa, gate.cols, lg, ne, nt).ok()?;
                p.be.gemvn(&ts[1], xa, lat.cols, la, nl, nt).ok()?;
                p.be.gemvn(&ts[2], xca, up_sh.cols, act, nu, nt).ok()?;
                p.be.relu_sqr(act, nt * nu, lim).ok()?;
                p.be.gemvn(&ts[3], act, nu, sh, nd, nt).ok()?;
            } else {
                p.be.gemm_dense(&ts[0], nt, xa, gate.cols, lg, ne, 0).ok()?;
                p.be.gemm_dense(&ts[1], nt, xa, lat.cols, la, nl, 0).ok()?;
                p.be.gemm_dense(&ts[2], nt, xca, up_sh.cols, act, nu, 0).ok()?;
                p.be.relu_sqr(act, nt * nu, lim).ok()?;
                p.be.gemm_dense(&ts[3], nt, act, nu, sh, nd, 0).ok()?;
            }
            trip();
            let mut v = p.be.get(sc.as_ref()?, (lg - base) as usize / 4, nt * (ne + nl + nd)).ok()?;
            drop(owned);
            let shared = v.split_off(nt * (ne + nl));
            let latent = v.split_off(nt * ne);
            Some((v, latent, shared))
        }
        /// `nemo_moe_chunk_in` queued on device rows: the routed rows `xr` and the conditioned rows `xc` (`nt` each) in, the
        /// logits, latent and shared down rows out to `lg`, `la` and `sh`, without a readback. The up rows of the shared
        /// expert live in `nemo_scratch`. None unless the four matrices are in VRAM on the first GPU.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_moe_chunk_in_dev(&self, gate: &Mat, lat: &Mat, up_sh: &Mat, down_sh: &Mat, xr: u64, xc: u64, nt: usize, lim: f32, lg: Option<u64>, la: u64, sh: u64) -> Option<()> {
            let p = self.parts.first()?;
            let all = [*gate, *lat, *up_sh, *down_sh];
            if all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (ne, nl, nu, nd) = (gate.rows, lat.rows, up_sh.rows, down_sh.rows);
            if nt <= 4 || lat.cols != gate.cols || up_sh.cols != gate.cols || down_sh.cols != nu { return None; }
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * nt * nu) { *sc = None; *sc = Some(p.be.alloc(4 * nt * nu).ok()?); }
            let act = sc.as_ref()?.addr();
            let (owned, ts) = self.tensors(p, &[&all[..]])?;
            if let Some(lg) = lg { p.be.gemm_dense(&ts[0], nt, xr, gate.cols, lg, ne, 0).ok()?; }
            p.be.gemm_dense(&ts[1], nt, xr, lat.cols, la, nl, 0).ok()?;
            p.be.gemm_dense(&ts[2], nt, xc, up_sh.cols, act, nu, 0).ok()?;
            p.be.relu_sqr(act, nt * nu, lim).ok()?;
            p.be.gemm_dense(&ts[3], nt, act, nu, sh, nd, 0).ok()?;
            // All four matrices are resident: `owned` holds no staged copy the launches would read.
            drop(owned);
            Some(())
        }
        /// NemoChonk's router on a prompt chunk, queued: the logits of `gate` on the routed rows `xr` into `lg`, then per
        /// token the `k` experts with the best sigmoid score plus `bias` (ties to the lower index), weighted by their
        /// plain scores normalized over the chosen ones times `scale` (`Backend::ink_route`), into `ids` and `wts`
        /// (rows of `k`). None unless `gate` is in VRAM on the first GPU or the backend lacks the kernel.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_route_chunk_dev(&self, gate: &Mat, bias: u64, xr: u64, nt: usize, k: usize, scale: f32, lg: u64, ids: u64, wts: u64) -> Option<()> {
            let p = self.parts.first()?;
            if nt <= 4 || self.part_of(gate) != Some(0) || gate.gpu == Some(STAGED) { return None; }
            let (owned, ts) = self.tensors(p, &[&[*gate][..]])?;
            p.be.gemm_dense(&ts[0], nt, xr, gate.cols, lg, gate.rows, 0).ok()?;
            drop(owned);
            p.be.ink_route(lg, bias, ids, wts, 0, 0, 0, gate.rows, k, scale, nt).ok()
        }
        /// NemoChonk's dense FFN on `nt` device rows, queued: `up`, the clamped squared ReLU (`lim`), `down`, from `x` into
        /// `y`. The up rows live in `nemo_scratch`. None unless both matrices are in VRAM on the first GPU.
        pub fn nemo_dense_chunk_dev(&self, up: &Mat, down: &Mat, x: u64, y: u64, nt: usize, lim: f32) -> Option<()> {
            let p = self.parts.first()?;
            let all = [*up, *down];
            if nt <= 4 || down.cols != up.rows || all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * nt * up.rows) { *sc = None; *sc = Some(p.be.alloc(4 * nt * up.rows).ok()?); }
            let act = sc.as_ref()?.addr();
            let (owned, ts) = self.tensors(p, &[&all[..]])?;
            p.be.gemm_dense(&ts[0], nt, x, up.cols, act, up.rows, 0).ok()?;
            p.be.relu_sqr(act, nt * up.rows, lim).ok()?;
            p.be.gemm_dense(&ts[1], nt, act, up.rows, y, down.rows, 0).ok()?;
            // Both matrices are resident: `owned` holds no staged copy the launches would read.
            drop(owned);
            Some(())
        }
        /// One token through a NemoChonk recurrent layer in one round trip: `nemo_gdp_dev` on the host slice `x`, read back.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_gdp_step(&self, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, x: &[f32], h: usize, dk: usize, dv: usize, r: usize, eps: f32, conv_eps: f32, dmin: Option<f32>) -> Option<Vec<f32>> {
            let p = self.parts.first()?;
            let (xa, ya) = (g.work.addr(), g.work.addr() + 4 * (x.len() + 2 * h * (dk + r * (dk + dv)) + h + r * h + h * dv + h * dv) as u64);
            if (x.len() + 2 * h * (dk + r * (dk + dv)) + 2 * h * dv + h + r * h + o.rows) * 4 > g.work.len() { return None; }
            p.be.put(x, &g.work, 0).ok()?;
            self.nemo_gdp_dev(g, ms, o, xa, ya, x.len(), h, dk, dv, r, eps, conv_eps, dmin)?;
            trip();
            p.be.get(&g.work, (ya - xa) as usize / 4, o.rows).ok()
        }
        /// A NemoChonk recurrent layer, one token, queued without a readback: the six projections `ms` = q, k, v, alpha,
        /// beta, gate of the `n_in` floats at device address `x`, the conv, the delta-net core with the gate and the norm,
        /// then the output projection `o` into `y`. Scratch is the part of `g.work` after its first `n_in` floats. None
        /// unless all seven matrices are in VRAM on the first GPU.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_gdp_dev(&self, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, x: u64, y: u64, n_in: usize, h: usize, dk: usize, dv: usize, r: usize, eps: f32, conv_eps: f32, dmin: Option<f32>) -> Option<()> {
            let p = self.parts.first()?;
            let all: Vec<Mat> = ms.iter().map(|m| **m).chain([*o]).collect();
            if all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (owned, ts) = self.tensors(p, &[&all])?;
            let ch = h * (dk + r * (dk + dv));
            // work: (x's place), qkv, conv out, alpha, beta, gate, read, (y's place).
            let offs = [n_in, n_in + ch, n_in + 2 * ch, n_in + 2 * ch + h, n_in + 2 * ch + h + r * h, n_in + 2 * ch + h + r * h + h * dv];
            let at = |i: usize| g.work.addr() + 4 * offs[i] as u64;
            if offs[5] + h * dv > g.work.len() / 4 { return None; }
            let (qkv, mixed, al, be, gt, rd) = (at(0), at(1), at(2), at(3), at(4), at(5));
            let outs = [qkv, qkv + 4 * (h * dk) as u64, qkv + 4 * (h * dk * (1 + r)) as u64, al, be, gt];
            for i in 0..6 { p.be.gemv(&ts[i], x, outs[i]).ok()?; }
            p.be.conv_silu(qkv, g.conv.addr(), g.conv_w.addr(), mixed, ch, 4, 0, conv_eps).ok()?;
            p.be.nemo_gdp(mixed, al, be, gt, g.dtb.addr(), g.a.addr(), g.norm.addr(), g.state.addr(), rd, h, dk, dv, r, 1.0 / (dk as f32).sqrt(), eps, dmin).ok()?;
            p.be.gemv(&ts[6], rd, y).ok()?;
            drop(owned);
            Some(())
        }
        /// A NemoChonk recurrent layer on a chunk of `nt` tokens, all on the device: `x` is `nt` rows of the block input; the six
        /// projections `ms` (q, k, v, alpha, beta, gate) land in [token][channel] buffers, then `nemo_conv_chunk`, `nemo_gdp_scan`
        /// (the state and conv state of `g` advance by the chunk) and the output projection `o`. One upload and one readback.
        /// None means the state is untouched and the caller can retry on the host. Once
        /// the convolution state advances, retrying would consume the same tokens twice.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_gdp_chunk(&self, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, x: &[f32], nt: usize, h: usize, dk: usize, dv: usize, r: usize, eps: f32, dmin: Option<f32>) -> Option<Vec<f32>> {
            let p = self.parts.first()?;
            let all: Vec<Mat> = ms.iter().map(|m| **m).chain([*o]).collect();
            if nt == 0 || x.len() % nt != 0 || all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (owned, ts) = self.tensors(p, &[&all])?;
            let (n_in, ch) = (x.len() / nt, h * (dk + r * (dk + dv)));
            // Scratch floats: x, qkv, conv out, alpha, beta, gate, read, y (each a block of nt rows).
            let sizes = [n_in, ch, ch, h, r * h, h * dv, h * dv, o.rows];
            let total: usize = sizes.iter().map(|s| s * nt).sum();
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * total) { *sc = None; *sc = Some(p.be.alloc(4 * total).ok()?); }
            let base = sc.as_ref()?.addr();
            let mut at = [0u64; 8];
            let mut off = 0u64;
            for (i, s) in sizes.iter().enumerate() { at[i] = base + 4 * off; off += (s * nt) as u64; }
            let [xa, qkv, mixed, al, be, gt, rd, ya] = at;
            p.be.put(x, sc.as_ref()?, 0).ok()?;
            // (matrix, output address, output row stride)
            let outs = [(qkv, ch), (qkv + 4 * (h * dk) as u64, ch), (qkv + 4 * (h * dk * (1 + r)) as u64, ch), (al, h), (be, r * h), (gt, h * dv)];
            for (i, (y, st)) in outs.iter().enumerate() {
                if nt <= 4 { p.be.gemvn(&ts[i], xa, n_in, *y, *st, nt).ok()?; } else { p.be.gemm_dense(&ts[i], nt, xa, n_in, *y, *st, 0).ok()?; }
            }
            p.be.nemo_conv_chunk(qkv, g.conv.addr(), g.conv_w.addr(), mixed, ch, nt, h * (1 + r)).ok()?;
            p.be.nemo_conv_state(qkv, g.conv.addr(), ch, nt).expect("nemochonk: advance convolution state");
            p.be.nemo_gdp_scan(mixed, al, be, gt, g.dtb.addr(), g.a.addr(), g.norm.addr(), g.state.addr(), rd, h, dk, dv, r, nt, ch, 1.0 / (dk as f32).sqrt(), eps, dmin).expect("nemochonk: recurrent scan");
            if nt <= 4 { p.be.gemvn(&ts[6], rd, o.cols, ya, o.rows, nt).expect("nemochonk: project recurrent output"); } else { p.be.gemm_dense(&ts[6], nt, rd, o.cols, ya, o.rows, 0).expect("nemochonk: project recurrent output"); }
            trip();
            let y = p.be.get(sc.as_ref()?, (ya - base) as usize / 4, nt * o.rows).expect("nemochonk: read recurrent output");
            drop(owned);
            Some(y)
        }
        /// The persistent buffer holds the keys, values and index keys of just
        /// this layer. Only the appended suffix crosses PCIe after the first call.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn nemo_sparse(&self, cache: &mut Option<NemoSparse>, k: &[f32], v: &[f32], ik: &[f32],
                                  q: &[f32], iq: &[f32], iw: &[f32], nt: usize, n: usize) -> Option<Vec<f32>> {
            let p = self.parts.first()?;
            let be = &*p.be;
            // Bound temporary memory and use the CPU path for larger shapes.
            if !matches!(be.name(), "cuda" | "vulkan") || n > 32768 || nt == 0 || nt > n
                || nt > 1024 || nt * n > 16 * 1024 * 1024
                || k.len() != n * 256 || v.len() != k.len() || ik.len() != n * 128
                || q.len() != nt * 4096 || iq.len() != nt * 512 || iw.len() != nt * 4 { return None; }
            if cache.as_ref().is_none_or(|c| c.capacity < n || c.rows > n - nt) {
                *cache = None;
                // Leave room for decode even at exact prompt chunk boundaries.
                let capacity = (n + 128).next_multiple_of(2048).min(32768);
                *cache = Some(NemoSparse { buf: be.alloc(4 * capacity * 640).ok()?, capacity, rows: 0 });
            }
            let c = cache.as_mut()?;
            let m = c.capacity * 256;
            be.put(&k[c.rows * 256..], &c.buf, c.rows * 256).ok()?;
            be.put(&v[c.rows * 256..], &c.buf, m + c.rows * 256).ok()?;
            be.put(&ik[c.rows * 128..], &c.buf, 2 * m + c.rows * 128).ok()?;
            c.rows = n;
            let (tmp, off) = sections(p, &[4*q.len(), 4*iq.len(), 4*iw.len(), 4*nt*n, 4*nt*2048, 4*q.len()])?;
            let addr = |i: usize| tmp.addr() + off[i] as u64;
            for (i, src) in [q, iq, iw].into_iter().enumerate() { be.put(src, &tmp, off[i] / 4).ok()?; }
            let ka = c.buf.addr();
            let va = ka + (4 * m) as u64;
            let ia = ka + (8 * m) as u64;
            be.nemo_select(addr(1), addr(2), ia, addr(3), addr(4), nt, n, 1.0 / 512f32.sqrt()).ok()?;
            be.nemo_attend(addr(0), ka, va, addr(4), addr(5), n - nt, nt, 16, 1.0 / 16.0).ok()?;
            trip();
            be.get(&tmp, off[5] / 4, q.len()).ok()
        }

        /// `nemo_gdp_chunk` queued on device rows, without an upload or a readback: the block input is `nt` rows of `n_in`
        /// floats at `x`, the output `nt` rows of `o.rows` floats go to `y`. The intermediates live in `nemo_scratch`.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_gdp_chunk_dev(&self, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, x: u64, y: u64, n_in: usize, nt: usize, h: usize, dk: usize, dv: usize, r: usize, eps: f32, dmin: Option<f32>) -> Option<()> {
            let p = self.parts.first()?;
            let all: Vec<Mat> = ms.iter().map(|m| **m).chain([*o]).collect();
            if nt == 0 || all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (owned, ts) = self.tensors(p, &[&all])?;
            let sizes = super::nemo_gdp_sizes(h, dk, dv, r);
            let ch = sizes[0];
            let total: usize = sizes.iter().map(|s| s * nt).sum();
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * total) { *sc = None; *sc = Some(p.be.alloc(4 * total).ok()?); }
            let base = sc.as_ref()?.addr();
            let mut at = [0u64; 7];
            let mut off = 0u64;
            for (i, s) in sizes.iter().enumerate() { at[i] = base + 4 * off; off += (s * nt) as u64; }
            let [qkv, mixed, al, be, gt, rd, rec] = at;
            let outs = [(qkv, ch), (qkv + 4 * (h * dk) as u64, ch), (qkv + 4 * (h * dk * (1 + r)) as u64, ch), (al, h), (be, r * h), (gt, h * dv)];
            for (i, (yo, st)) in outs.iter().enumerate() {
                if nt <= 4 { p.be.gemvn(&ts[i], x, n_in, *yo, *st, nt).ok()?; } else { p.be.gemm_dense(&ts[i], nt, x, n_in, *yo, *st, 0).ok()?; }
            }
            p.be.nemo_conv_chunk(qkv, g.conv.addr(), g.conv_w.addr(), mixed, ch, nt, h * (1 + r)).ok()?;
            p.be.nemo_conv_state(qkv, g.conv.addr(), ch, nt).ok()?;
            p.be.nemo_gdp_ring(mixed, al, be, gt, g.dtb.addr(), g.a.addr(), g.norm.addr(), g.state.addr(), rd, rec, h, dk, dv, r, nt, ch, 1.0 / (dk as f32).sqrt(), eps, dmin).ok()?;
            if nt <= 4 { p.be.gemvn(&ts[6], rd, o.cols, y, o.rows, nt).ok()?; } else { p.be.gemm_dense(&ts[6], nt, rd, o.cols, y, o.rows, 0).ok()?; }
            // All seven matrices are resident: `owned` holds no staged copy the launches would read.
            drop(owned);
            Some(())
        }
        /// NemoChonk attention of a chunk of `nt` queries at position `p0`, plain causal over all `p0 + nt` cached keys:
        /// `q` is [nt][nh][hd], `kc` and `vc` are [p0 + nt][hd] (f16-rounded f32 values), the result [nt][nh][hd]. One
        /// upload and one readback into the shared `nemo_scratch`. None unless the first GPU has the kernel or the
        /// shape is outside its limits or does not fit the scratch.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_attn_chunk(&self, q: &[f32], kc: &[f32], vc: &[f32], p0: usize, nt: usize, nh: usize, hd: usize, scale: f32) -> Option<Vec<f32>> {
            let p = self.parts.first()?;
            // CUDA currently uses host attention. Avoid uploading Q and the full
            // prefix K/V only to hit the unsupported backend method.
            if p.be.name() == "cuda" { return None; }
            let n = p0 + nt;
            if nt == 0 || nh == 0 || hd == 0 || n > 2048 || hd > 256 || q.len() != nt * nh * hd
                || kc.len() < n * hd || vc.len() < n * hd { return None; }
            let qo = nt * nh * hd;
            let total = 2 * qo + 2 * n * hd;
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * total) { *sc = None; *sc = Some(p.be.alloc(4 * total).ok()?); }
            let base = sc.as_ref()?.addr();
            let (qa, oa, ka, va) = (base, base + 4 * qo as u64, base + 8 * qo as u64, base + 4 * (2 * qo + n * hd) as u64);
            p.be.put(q, sc.as_ref()?, 0).ok()?;
            p.be.put(&kc[..n * hd], sc.as_ref()?, 2 * qo).ok()?;
            p.be.put(&vc[..n * hd], sc.as_ref()?, 2 * qo + n * hd).ok()?;
            p.be.nemo_attn_chunk(qa, ka, va, oa, p0, nt, nh, hd, scale).ok()?;
            trip();
            p.be.get(sc.as_ref()?, qo, qo).ok()
        }
        /// `rows` for several matrices on one chunk of `n` rows: matrix i reads input set `ms[i].1` of `x` (set after
        /// set). One upload of the sets and one readback for all matrices. None when a matrix is staged or on
        /// another GPU, or the chunk does not fit the scratch buffers.
        pub fn rows_sets(&self, ms: &[(Mat, usize)], x: &[f32], n: usize, verify: bool) -> Option<Vec<f32>> {
            let (d, cols) = (self.part_of(&ms.first()?.0)?, ms[0].0.cols);
            if ms.iter().any(|(m, j)| self.part_of(m) != Some(d) || m.gpu == Some(STAGED) || m.cols != cols || (j + 1) * n * cols > x.len()) { return None; }
            let p = &self.parts[d];
            if (!verify && n <= 4) || x.len() > p.x.len() / 4 || ms.iter().map(|m| n * m.0.rows).sum::<usize>() > p.y.len() / 4 { return None; }
            p.be.put(x, &p.x, 0).ok()?;
            let mut yo = 0;
            for (m, j) in ms {
                let w = self.tensor(m.gpu?);
                let src = p.x.addr() + (4 * j * n * cols) as u64;
                let dst = p.y.addr() + 4 * yo as u64;
                if verify {
                    // Preserve decode arithmetic across speculative widths, including
                    // backends whose multi-vector kernel accepts at most four rows.
                    for t in (0..n).step_by(4) {
                        p.be.gemvn(w, src + (4 * t * cols) as u64, cols,
                            dst + (4 * t * m.rows) as u64, m.rows, (n - t).min(4)).ok()?;
                    }
                } else {
                    p.be.gemm_dense(w, n, src, cols, dst, m.rows, 0).ok()?;
                }
                yo += n * m.rows;
            }
            trip();
            p.be.get(&p.y, 0, yo).ok()
        }
        /// Causal attention of `nt` consecutive queries (`q`: `nh` heads of `hd` each) over the f16 rows `k`, `v`
        /// (`nkv` heads a position; the first query sits at row `base`), a query seeing its last `win` keys
        /// (0: all). None when the backend has no kernel for it or the cache is not f16 there.
        pub fn attn_rows(&self, q: &[f32], k: &[u16], v: &[u16], base: usize, nt: usize, nh: usize, nkv: usize, hd: usize, win: usize) -> Option<Vec<f32>> {
            let be = &self.parts.first()?.be;
            if be.kv_words(k.len(), hd) != k.len() { return None; }
            let (b, o) = sections(&self.parts[0], &[4 * q.len(), 2 * k.len(), 2 * v.len(), 4, 4 * q.len()])?;
            be.put(q, &b, 0).ok()?;
            be.put(k, &b, o[1] / 2).ok()?;
            be.put(v, &b, o[2] / 2).ok()?;
            be.put(&[base as i32], &b, o[3] / 4).ok()?;
            let a = |i: usize| b.addr() + o[i] as u64;
            be.attn_prefill_m(a(0), a(1), a(2), 0, a(4), a(3), nt, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), 0, 0, 0, win).ok()?;
            trip();
            be.get(&b, o[4] / 4, q.len()).ok()
        }
        /// Attention of `nt` queries over their own key lists (`Backend::attn_sel`): `idx` holds `idx.len() / nt`
        /// positions a query, `cnt` how many of them count; `k`/`v` are all the f16 rows of the layer.
        pub fn attn_sel(&self, q: &[f32], k: &[u16], v: &[u16], idx: &[u32], cnt: &[i32], nt: usize, nh: usize, nkv: usize, hd: usize) -> Option<Vec<f32>> {
            let be = &self.parts.first()?.be;
            if be.kv_words(k.len(), hd) != k.len() { return None; }
            let (b, o) = sections(&self.parts[0], &[4 * q.len(), 2 * k.len(), 2 * v.len(), 4 * idx.len(), 4 * nt, 4 * q.len()])?;
            be.put(q, &b, 0).ok()?;
            be.put(k, &b, o[1] / 2).ok()?;
            be.put(v, &b, o[2] / 2).ok()?;
            be.put(idx, &b, o[3] / 4).ok()?;
            be.put(cnt, &b, o[4] / 4).ok()?;
            let a = |i: usize| b.addr() + o[i] as u64;
            be.attn_sel(a(0), a(1), a(2), a(3), a(4), a(5), nt, nh, nkv, hd, idx.len() / nt, 1.0 / (hd as f32).sqrt()).ok()?;
            trip();
            be.get(&b, o[5] / 4, q.len()).ok()
        }
        /// `Backend::mla_attn` on the first GPU: `sel` gives each query its `ns` key positions (the first `cnt[t]`
        /// valid); without it query t sees rows 0..cnt[t] of `kc`.
        /// The key rows stay on the card under `key`: rows from `new` on (and any not yet uploaded) go up, the ones
        /// before are taken as unchanged since the last call.
        pub fn mla_attn(&mut self, key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], nh: usize, hd: usize, vd: usize) -> Option<Vec<f32>> {
            self.mla_attn_on(0, key, new, q, kc, sel, cnt, nh, hd, vd)
        }
        /// `mla_attn` on GPU `d`, its key rows kept there.
        pub fn mla_attn_on(&mut self, d: usize, key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], nh: usize, hd: usize, vd: usize) -> Option<Vec<f32>> {
            self.mla_with(d, key, new, q, kc, sel, cnt, nh, hd, vd, |be, b, at, n| be.get(b, at, n).ok())
        }
        pub(in crate::deepseek) fn mla_with<R>(&mut self, d: usize, key: usize, new: usize, q: &[f32],
            kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], nh: usize, hd: usize, vd: usize,
            read: impl FnOnce(&dyn Backend, &Buf, usize, usize) -> Option<R>) -> Option<R> {
            let kaddr = self.rows_on(d, key, new, bytes_of(kc), 2 * hd)?;
            let be = &self.parts[d].be;
            let (nt, idx) = (cnt.len(), sel.map_or(&[][..], |s| s.0));
            let (b, o) = sections(&self.parts[d], &[4 * q.len(), 4 * idx.len().max(1), 4 * nt, 4 * nt * nh * vd])?;
            be.put(q, &b, 0).ok()?;
            if !idx.is_empty() { be.put(idx, &b, o[1] / 4).ok()?; }
            be.put(cnt, &b, o[2] / 4).ok()?;
            let a = |i: usize| b.addr() + o[i] as u64;
            be.mla_attn(a(0), kaddr, if idx.is_empty() { 0 } else { a(1) }, a(2), a(3), nt, nh, hd, vd, sel.map_or(0, |s| s.1), *cnt.iter().max()? as usize, 0, 0, 1.0).ok()?;
            trip();
            read(&**be, &b, o[3] / 4, nt * nh * vd)
        }
        /// DeepSeek-V4.1 attention of one decode token on GPU `d` in one round trip: q = wq_b qr, roped into the
        /// padded query rows of `mla_attn_on` (`cs`: cos, sin of each rope pair at the token's position; times
        /// `scale`, sink dims from vd), attention over the rows `idx` of the key rows under `key`, the output de-roped,
        /// wo_a group by group (`wo_a[g]` reads heads' slice g) and wo_b. None when a matrix is on another GPU or the
        /// backend lacks a kernel.
        pub fn ds_attn_on(&mut self, d: usize, key: usize, new: usize, kc: &[u16], idx: &[u32], qr: &[f32], wq_b: &Mat, wo_a: &[Mat], wo_b: &Mat, cs: &[f32], nh: usize, w: usize, vd: usize, scale: f32) -> Option<Vec<f32>> {
            if std::iter::once(wq_b).chain(wo_a).chain([wo_b]).any(|m| self.part_of(m) != Some(d)) { return None; }
            let (hd, n_rot, og) = (wq_b.rows / nh, cs.len(), wo_a.len());
            let (gsz, r) = (nh * hd / og, wo_a.first()?.rows);
            let kaddr = self.rows_on(d, key, new, bytes_of(kc), 2 * w)?;
            let p = &self.parts[d];
            let (owned, ts) = self.tensors(p, &[&[*wq_b], wo_a, &[*wo_b]])?;
            let be = &p.be;
            let (b, o) = sections(p, &[4 * qr.len(), 4 * nh * hd, 4 * nh * w, 4 * idx.len(), 4, 4 * nh * vd, 4 * nh * hd, 4 * og * r, 4 * wo_b.rows, 4 * n_rot])?;
            let a = |i: usize| b.addr() + o[i] as u64;
            be.put(qr, &b, 0).ok()?;
            be.put(idx, &b, o[3] / 4).ok()?;
            be.put(&[idx.len() as i32], &b, o[4] / 4).ok()?;
            be.put(cs, &b, o[9] / 4).ok()?;
            be.gemv(&ts[0], a(0), a(1)).ok()?;
            be.ds_rope(a(1), hd, a(2), w, nh, nh, hd, w, n_rot, a(9), false, scale, vd).ok()?;
            be.mla_attn(a(2), kaddr, a(3), a(4), a(5), 1, nh, w, vd, idx.len(), idx.len(), 0, 0, 1.0).ok()?;
            be.ds_rope(a(5), vd, a(6), hd, nh, nh, hd, hd, n_rot, a(9), true, 1.0, 0).ok()?;
            for g in 0..og { be.gemv(&ts[1 + g], a(6) + 4 * (g * gsz) as u64, a(7) + 4 * (g * r) as u64).ok()?; }
            be.gemv(&ts[1 + og], a(7), a(8)).ok()?;
            trip();
            let y = be.get(&b, o[8] / 4, wo_b.rows).ok();
            drop(owned);
            y
        }
        /// A whole absorbed MLA attention of a prompt on the first GPU: `q` [t][head][kd] (nope dims, then rope dims,
        /// roped), `kb[h]` (kl x nope) absorbs head h's query, `mla_attn` runs on the cached rows `kc` (hd = kl + rope
        /// a row, scores times `scale`), `vb[h]` (vd x kl) maps head h's output. Returns [t][head][vd]. None when a
        /// matrix is not on that GPU or the backend lacks a kernel.
        pub fn mla_prompt(&mut self, key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], kb: &[Mat], vb: &[Mat], hd: usize, scale: f32) -> Option<Vec<f32>> {
            let (nt, nh, kl, vd) = (cnt.len(), kb.len(), kb.first()?.rows, vb.first()?.rows);
            let kd = q.len() / (nt * nh);
            if kb.iter().chain(vb).any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let kaddr = self.rows_on_card(key, new, bytes_of(kc), 2 * hd)?;
            let idx = sel.map_or(&[][..], |s| s.0);
            let sz = [4 * q.len(), 4 * nt * nh * hd, 4 * idx.len().max(1), 4 * nt, 4 * nt * nh * kl, 4 * nt * nh * vd];
            // Short of VRAM (the expert cache took it): the two halves of the queries one after the other, as the CPU
            // fallback is far slower. Each query's result does not depend on the others.
            let Some((b, o)) = sections(&self.parts[0], &sz) else {
                if nt < 16 { return None; }
                let (h, ns) = (nt / 2, sel.map_or(0, |s| s.1));
                let mut y = self.mla_prompt(key, new, &q[..h * nh * kd], kc, sel.map(|s| (&s.0[..h * ns], ns)), &cnt[..h], kb, vb, hd, scale)?;
                y.extend(self.mla_prompt(key, new, &q[h * nh * kd..], kc, sel.map(|s| (&s.0[h * ns..], ns)), &cnt[h..], kb, vb, hd, scale)?);
                return Some(y);
            };
            let be = &self.parts[0].be;
            be.put(q, &b, 0).ok()?;
            if !idx.is_empty() { be.put(idx, &b, o[2] / 4).ok()?; }
            be.put(cnt, &b, o[3] / 4).ok()?;
            let a = |i: usize| b.addr() + o[i] as u64;
            let mm = |m: &Mat, x: u64, xs: usize, y: u64, ys: usize| -> Option<()> {
                let w = self.tensor(m.gpu?);
                if nt <= 4 { be.gemvn(w, x, xs, y, ys, nt).ok() } else { be.gemm_dense(w, nt, x, xs, y, ys, 0).ok() }
            };
            // nt <= 4: every (token, head) in one launch; the absorbed query rows are kl apart (`mla_attn` with qp).
            let per_head = |ms: &[Mat]| -> Option<Vec<&GpuTensor>> { (0..nt * nh).map(|j| Some(self.tensor(ms[j % nh].gpu?))).collect() };
            let many = |ms: &[Mat], x: u64, xs: usize, y: u64| nt <= 4 && per_head(ms).and_then(|ws| self.gemv_many(&self.parts[0], &ws, x, xs, 1, y)).is_some();
            if !many(kb, a(0), kd, a(1)) {
                for (h, m) in kb.iter().enumerate() { mm(m, a(0) + 4 * (h * kd) as u64, nh * kd, a(1) + 4 * (h * kl) as u64, nh * kl)?; }
            }
            be.mla_attn(a(1), kaddr, if idx.is_empty() { 0 } else { a(2) }, a(3), a(4), nt, nh, hd, kl, sel.map_or(0, |s| s.1), *cnt.iter().max()? as usize,
                        a(0) + 4 * (kd - (hd - kl)) as u64, kd, scale).ok()?;
            if !many(vb, a(4), kl, a(5)) {
                for (h, m) in vb.iter().enumerate() { mm(m, a(4) + 4 * (h * kl) as u64, nh * kl, a(5) + 4 * (h * vd) as u64, nh * vd)?; }
            }
            trip();
            be.get(&b, o[5] / 4, nt * nh * vd).ok()
        }
        /// The address of rows (`rb` bytes each) that stay on the first GPU under `key`: the rows from `new` on (and
        /// any not yet uploaded) go up, the ones before are taken as unchanged since the last call.
        fn rows_on_card(&mut self, key: usize, new: usize, data: &[u8], rb: usize) -> Option<u64> {
            self.rows_on(0, key, new, data, rb)
        }
        /// `rows_on_card` on GPU `d` (a `key` stays on one GPU).
        fn rows_on(&mut self, d: usize, key: usize, new: usize, data: &[u8], rb: usize) -> Option<u64> {
            let n = data.len() / rb;
            let from = self.rows_room(d, key, new, n, rb)?;
            let be = &self.parts[d].be;
            let (b, f) = self.kv.get_mut(&key)?;
            if from < n { be.htod(&data[from * rb..], b, from * rb).ok()?; }
            *f = n;
            Some(b.addr())
        }
        /// The buffer under `key` on GPU `d` for `n` rows of `per` bytes: kept when it holds them, else allocated anew.
        /// Returns the first row to upload: `new`, or an earlier one not yet up, or 0 for a new buffer. The rows from
        /// there on count as stale until the caller's copy is through. None too for rows in an address range that lacks
        /// the memory: `rows_ensure` binds it.
        fn rows_room(&mut self, d: usize, key: usize, new: usize, n: usize, per: usize) -> Option<usize> {
            let from = match self.kv.get(&key) {
                Some((b, f)) if b.len() >= n * per => (*f).min(new),
                _ if self.ranges.contains_key(&key) => return None,
                _ => {
                    // Room for a quarter more rows (at least 4096): doubling overshot --ctx by up to 2x and ran a long
                    // prompt out of VRAM. Short of VRAM, give back expert slots first.
                    self.kv.remove(&key);
                    let bytes = per * (n + n / 4).max(4096);
                    let b = match self.parts.get(d)?.be.alloc(bytes) {
                        Ok(b) => b,
                        Err(_) => { self.release(d, bytes); self.parts[d].be.alloc(bytes).ok()? }
                    };
                    self.kv.insert(key, (b, 0));
                    0
                }
            };
            self.kv.get_mut(&key)?.1 = from;
            Some(from)
        }
        /// The scratch `idx_attn` takes for a decode step of `nt` tokens over at most `keys` keys, its queries and output in it.
        pub fn attn_scratch(nt: usize, keys: usize, nh: usize, hd: usize, ih: usize, top: usize) -> usize {
            idx_room(nt, keys, ih, top) + 2 * (4 * nt * nh * hd).next_multiple_of(16) + (4 * nt * ih * 128).next_multiple_of(16)
        }
        /// `release` for experts whose slots go back to the arena and not to the driver, so the budget stays: what the
        /// cache can hold is what the arena has free (`expert_fits`).
        fn evict_to_arena(&mut self, bytes: usize) -> usize {
            let budget = self.parts[0].budget;
            let freed = self.release(0, bytes);
            self.parts[0].budget = budget;
            freed
        }
        /// Memory for `rows` and `scr` bytes of the part's scratch, before a prompt chunk or a decode step uses them,
        /// after Basalt's `ensure_positions`: each has an address range as long as the context of `ctx` tokens, and what
        /// is missing before its last row is bound in one piece, rounded up to the driver's granule
        /// (`Backend::bind_granule`), so nothing held moves. Where the card lacks the room, the least used experts
        /// leave the cache: as many as it takes, then all it can spare.
        /// While a prompt borrows the cache none leaves, its plan holds their addresses. An error when the room is not
        /// there (the driver itself would report none): nothing stays bound that was not before, and the cache takes
        /// its room back. Ok(false), and nothing done, on a device without memory in portions.
        pub fn rows_ensure(&mut self, rows: &[RowsAt], ctx: usize, scr: usize) -> anyhow::Result<bool> {
            if self.parts.is_empty() { return Ok(false); }
            for &(key, per, host, _) in rows {
                if self.ranges.contains_key(&key) { continue; }
                let step = self.parts[0].be.bind_granule();
                let Some(r) = self.parts[0].be.portions((ctx * per).next_multiple_of(step.max(1)), step, host)? else { return Ok(false) };
                self.kv.insert(key, (Buf::new(r.addr(), 0, r.clone()), 0));
                self.ranges.insert(key, r);
            }
            anyhow::ensure!(rows.iter().all(|r| r.3 * r.1 <= self.ranges[&r.0].len()), "the context of {ctx} tokens is full");
            let had: Vec<usize> = rows.iter().map(|r| self.ranges[&r.0].bound()).collect();
            let scr = if self.parts[0].scr.lock().unwrap().len() < scr { scr } else { 0 };
            let (need, budget) = (self.rows_growth(rows) + scr, self.parts[0].budget);
            let done = (|| {
                if need > 0 { self.make_room(need, rows, scr)?; }
                for r in rows { self.ranges[&r.0].bind_to(r.3 * r.1)?; }
                if scr > 0 {
                    // The calls that use the scratch read their results back before they return: it is idle here.
                    let b = self.parts[0].be.alloc(scr)?;
                    *self.parts[0].scr.lock().unwrap() = b;
                }
                Ok(true)
            })();
            if done.is_err() {
                for (r, &had) in rows.iter().zip(&had) { let _ = self.ranges[&r.0].unbind_from(had); }
                self.parts[0].budget = budget;
                if !self.lending { self.tier_grow(); }
            }
            for (key, ..) in rows {
                let r = &self.ranges[key];
                let x = self.kv.get_mut(key).unwrap();
                if x.0.len() != r.bound() { x.0 = Buf::new(r.addr(), r.bound(), r.clone()); }
            }
            done
        }
        /// Room on the card for the `need` bytes that `rows` and `scr` bytes of scratch take (`rows_ensure`).
        fn make_room(&mut self, need: usize, rows: &[RowsAt], scr: usize) -> anyhow::Result<()> {
            let n = rows.iter().map(|r| r.3).max().unwrap_or(0);
            let (mut room, had) = (self.room_for(need), self.exs.len());
            if room < need && !self.lending {
                for all in [false, true] {
                    let want = if all { usize::MAX } else { need - room };
                    if let Some(t) = tier() {
                        let over = t.lock().unwrap_or_else(|e| e.into_inner()).over_by(want);
                        if over > 0 { self.evict_to_arena(over); }
                        self.compact();
                        self.tier_give_back(want);
                    } else {
                        self.release(0, want);
                        let _ = self.parts[0].be.sync_freed();
                    }
                    room = self.room_for(need);
                    if room >= need { break; }
                }
            }
            if room < need {
                // What `n` tokens take grows with `n`: the first count without room, by bisection.
                let takes = |n: usize| self.rows_growth(&rows.iter().map(|r| (r.0, r.1, r.2, r.3.min(n))).collect::<Vec<_>>()) + scr;
                let (mut fits, mut over) = (0, n);
                while over - fits > 1 { let m = fits.midpoint(over); if takes(m) <= room { fits = m } else { over = m } }
                return Err(NoRoom { fits, tokens: n, need, room }.into());
            }
            if self.exs.len() < had {
                crate::say!("warning: the context of {n} tokens takes room from the expert cache, which now holds {} expert matrices in VRAM", self.exs.len());
            }
            Ok(())
        }
        /// The bytes the card has for `need` more: this process's count, which sees a free at once, and the kernel
        /// driver's, which sees it a moment later and is waited for where only it lacks them (as `SlotArena::grow`).
        fn room_for(&self, need: usize) -> usize {
            let (own, t) = (self.room_left(), std::time::Instant::now());
            loop {
                let room = self.parts[0].be.free_now().map_or(own, |f| own.min(f.saturating_sub(self.room_kept())));
                if room >= need || own < need || t.elapsed() > crate::backend::FREE_SETTLE { return room; }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        /// The VRAM the address ranges of `rows` take on (`rows_ensure`).
        pub fn rows_growth(&self, rows: &[RowsAt]) -> usize {
            rows.iter().filter(|r| !r.2).map(|&(key, per, _, n)| {
                let (step, bound) = self.ranges.get(&key).map_or_else(|| (self.parts[0].be.bind_granule().max(1), 0), |r| (r.portion(), r.bound()));
                (n * per).next_multiple_of(step).saturating_sub(bound)
            }).sum()
        }
        /// Whether a buffer under one of `rows` is short of its rows.
        pub fn rows_short(&self, rows: &[RowsAt]) -> bool { rows.iter().any(|&(key, per, _, n)| self.rows_cap(key, per) < n) }
        /// Buffers for `rows` on a device without memory in portions (`rows_room`); a new one holds no row yet. Between
        /// two tokens: it may take slots from the expert cache.
        pub fn rows_renew(&mut self, rows: &[RowsAt]) -> Option<()> {
            for &(key, per, host, n) in rows {
                if host && self.rows_cap(key, per) < n && !self.ranges.contains_key(&key)
                    && let Ok(Some((b, _))) = self.parts.first()?.be.alloc_host_mapped(per * (n + n / 4).max(4096)) {
                    self.kv.insert(key, (b, 0));
                }
                self.rows_room(0, key, usize::MAX, n, per)?;
            }
            Some(())
        }
        /// The f16 copies of K and V rows (`hd` f32 values a row, already on the f16 grid, so the copy is exact) that stay
        /// on the first GPU, K under `key` and V under `v_key`. The rows from `new` on (and any not yet uploaded) go up,
        /// the ones before are taken as unchanged since the last call. Returns the addresses of the K and the V rows.
        fn kv_rows_f16(&mut self, key: usize, new: usize, k: &[f32], v: &[f32], hd: usize) -> Option<(u64, u64)> {
            if hd == 0 || v.len() != k.len() || k.len() % hd != 0 { return None; }
            let n = k.len() / hd;
            Some((self.rows_up(key, new, n, n, k, hd, true)?, self.rows_up(v_key(key), new, n, n, v, hd, true)?))
        }
        /// Room for `n` rows of `w` values of `x` under `key` (as f16 or f32), with those from `new` on, and any not yet
        /// up, uploaded as far as row `to`. Returns the rows' address.
        #[allow(clippy::too_many_arguments)]
        fn rows_up(&mut self, key: usize, new: usize, to: usize, n: usize, x: &[f32], w: usize, f16: bool) -> Option<u64> {
            let per = if f16 { 2 * w } else { 4 * w };
            let from = self.rows_room(0, key, new, n, per)?;
            let be = &self.parts[0].be;
            let (b, f) = self.kv.get_mut(&key)?;
            if from < to {
                let x = x.get(from * w..to * w)?;
                if f16 {
                    let half: Vec<u16> = x.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
                    be.htod(bytes_of(&half), b, from * per).ok()?;
                } else { be.htod(bytes_of(x), b, from * per).ok()?; }
            }
            *f = to;
            Some(b.addr())
        }
        /// Forget the rows kept on the card under `keys` (`rows_on`, `kv_rows_f16`) and free their VRAM: their owner was
        /// reset or dropped.
        pub fn forget_rows(&mut self, keys: &[usize]) {
            for k in keys { self.kv.remove(k); self.ranges.remove(k); }
        }
        /// The card address of the buffer under `key`; None without one.
        pub fn rows_addr(&self, key: usize) -> Option<u64> { self.kv.get(&key).map(|x| x.0.addr()) }
        /// The rows of `per` bytes the buffer under `key` has room for; 0 without one.
        pub fn rows_cap(&self, key: usize, per: usize) -> usize { self.kv.get(&key).map_or(0, |x| x.0.len() / per.max(1)) }
        /// Count at most `n` rows as up under each of `keys`: their owner dropped the rows past them (a checkpoint
        /// restored), and what it writes there next comes up from its host copy.
        pub fn rows_cut(&mut self, keys: &[usize], n: usize) {
            for k in keys { if let Some(x) = self.kv.get_mut(k) { x.1 = x.1.min(n); } }
        }
        /// The rows that are up under `key` (`rows_on`, `kv_rows_f16`, `idx_attn_card`); 0 without a buffer.
        pub fn rows_held(&self, key: usize) -> usize { self.kv.get(&key).map_or(0, |x| x.1) }
        /// A Gated DeltaNet scan of `nt` tokens on the GPU (`conv_seq`, `l2_norm`, `deltanet` with raw gates): `qkv`
        /// [nt][ch] before the conv, `beta`/`alpha` [nt][nv] raw; the conv state `conv` and the state `s` are read and
        /// written back. Returns o [nt][nv * dv] (scaled, before the norm).
        pub fn gdn_scan(&self, qkv: &[f32], beta: &[f32], alpha: &[f32], w: &[f32], dtb: &[f32], a: &[f32], conv: &mut [f32], s: &mut [f32], nk: usize, dk: usize, dv: usize, eps: f32) -> Option<Vec<f32>> {
            let be = &self.parts.first()?.be;
            let (nv, nt) = (dtb.len(), beta.len() / dtb.len());
            let (ch, kw) = (qkv.len() / nt, w.len() / (qkv.len() / nt));
            let f = |v: &[f32]| 4 * v.len();
            let (b, o) = sections(&self.parts[0], &[f(s), f(qkv), f(qkv), f(beta), f(alpha), f(conv), f(w), f(dtb), f(a), 4 * nt * nv * dv])?;
            for (i, v) in [&*s, qkv, &[][..], beta, alpha, &*conv, w, dtb, a].into_iter().enumerate() {
                if !v.is_empty() { be.put(v, &b, o[i] / 4).ok()?; }
            }
            let at = |i: usize| b.addr() + o[i] as u64;
            be.conv_seq(at(1), at(5), at(6), at(2), ch, kw, nt, 0, 0).ok()?;
            be.l2_norm(at(2), dk, 2 * nk, ch, nt * 2 * nk, eps).ok()?;
            be.deltanet(at(2), at(0), at(3), at(4), at(7), at(8), at(9), nk, nv, true, dk, dv, 1.0 / (dk as f32).sqrt(), nt, ch, 0, 0).ok()?;
            trip();
            s.copy_from_slice(&be.get::<f32>(&b, o[0] / 4, s.len()).ok()?);
            trip();
            conv.copy_from_slice(&be.get::<f32>(&b, o[5] / 4, conv.len()).ok()?);
            trip();
            be.get(&b, o[9] / 4, nt * nv * dv).ok()
        }
        /// A whole Gated DeltaNet layer of a prompt chunk on the first GPU: `ms` = [qkv, z, beta, alpha, out] on the
        /// token rows `x`, the scan as `gdn_scan`, then o = rms_norm(o) * `norm` * sigmoid(z) per head of `dv` (fold
        /// any constant gate factor into `norm`) and the out projection. Reads and writes back `conv` and `s`.
        /// `conv` and `s` stay on the card under `key`: `fresh` uploads them first, `back` reads them back after.
        /// Returns [nt][out rows]. None when a matrix is on another GPU or a kernel is missing, or (a few tokens) a
        /// matrix is staged.
        #[allow(clippy::too_many_arguments)]
        pub fn gdn_prompt(&mut self, key: usize, fresh: bool, back: bool, ms: &[Mat; 5], x: &[f32], w: &[f32], dtb: &[f32], a: &[f32], norm: &[f32], conv: &mut [f32], s: &mut [f32], nk: usize, dk: usize, eps: f32) -> Option<Vec<f32>> {
            if ms.iter().any(|m| self.part_of(m) != Some(0)) { return None; }
            let (nt, nv, dv) = (x.len() / ms[0].cols, dtb.len(), norm.len());
            if nt <= 4 && ms.iter().any(|m| m.gpu == Some(STAGED)) { return None; }
            // [s | conv] and the same again for the state after the first token of a call (`gdn_rollback`)
            let sb = 4 * (s.len() + conv.len());
            if fresh || self.gdn.get(&key).is_none_or(|b| b.len() < 2 * sb) {
                self.gdn.remove(&key);
                let b = match self.parts[0].be.alloc(2 * sb) {
                    Ok(b) => b,
                    Err(_) => { self.release(0, 2 * sb); self.parts[0].be.alloc(2 * sb).ok()? }
                };
                self.parts[0].be.put(s, &b, 0).ok()?;
                self.parts[0].be.put(conv, &b, s.len()).ok()?;
                self.gdn.insert(key, b);
            }
            let be = &self.parts[0].be;
            let sbuf = &self.gdn[&key];
            let (s_at, conv_at) = (sbuf.addr(), sbuf.addr() + 4 * s.len() as u64);
            let (snap, nsnap) = if nt <= 4 { (sbuf.addr() + sb as u64, 1) } else { (0, 0) };
            let ch = ms[0].rows;
            let f = |v: &[f32]| 4 * v.len();
            // staged weights go up once for this call
            let owned: Vec<Option<GpuTensor>> = ms.iter().map(|m| match m.gpu? {
                STAGED => {
                    let b = be.alloc(m.data.len()).ok()?;
                    be.htod(m.data, &b, 0).ok()?;
                    Some(Some(GpuTensor::new(m.ty, m.rows, m.cols, b).with_scale(m.scale)))
                }
                _ => Some(None),
            }).collect::<Option<_>>()?;
            let wt = |i: usize| owned[i].as_ref().unwrap_or_else(|| self.tensor(ms[i].gpu.unwrap()));
            let sz = [f(x), 0, 0, f(w), f(dtb), f(a), f(norm), 4 * nt * ch, 4 * nt * ch, 4 * nt * nv * dv, 4 * nt * nv, 4 * nt * nv, 4 * nt * nv * dv, 4 * nt * ms[4].rows];
            let (b, o) = sections(&self.parts[0], &sz)?;
            for (i, v) in [x, &[][..], &[][..], w, dtb, a, norm].into_iter().enumerate() { if !v.is_empty() { be.put(v, &b, o[i] / 4).ok()?; } }
            let at = |i: usize| match i { 1 => s_at, 2 => conv_at, _ => b.addr() + o[i] as u64 };
            let mm = |i: usize, x: u64, y: u64| -> Option<()> {
                let (w, m) = (wt(i), &ms[i]);
                if nt <= 4 { be.gemvn(w, x, m.cols, y, m.rows, nt).ok() } else { be.gemm_dense(w, nt, x, m.cols, y, m.rows, 0).ok() }
            };
            // 7 qkv, 8 conv out, 9 z, 10 beta, 11 alpha, 12 o, 13 out
            for (i, y) in [(0, 7), (1, 9), (2, 10), (3, 11)] { mm(i, at(0), at(y))?; }
            be.conv_seq(at(7), at(2), at(3), at(8), ch, w.len() / ch, nt, snap + 4 * s.len() as u64, nsnap).ok()?;
            be.l2_norm(at(8), dk, 2 * nk, ch, nt * 2 * nk, eps).ok()?;
            be.deltanet(at(8), at(1), at(10), at(11), at(4), at(5), at(12), nk, nv, true, dk, dv, 1.0 / (dk as f32).sqrt(), nt, ch, snap, nsnap).ok()?;
            be.norm_gate_sig(at(12), at(6), at(9), dv, nt * nv, eps, 0).ok()?;
            mm(4, at(12), at(13))?;
            if back {
                trip();
                s.copy_from_slice(&be.get::<f32>(sbuf, 0, s.len()).ok()?);
                trip();
                conv.copy_from_slice(&be.get::<f32>(sbuf, s.len(), conv.len()).ok()?);
            }
            trip();
            let y = be.get(&b, o[13] / 4, nt * ms[4].rows).ok();
            drop(owned);
            y
        }
        /// Back to the state `gdn_prompt` kept after the first token of its last call (of 2 to 4 tokens) under `key`;
        /// `n` is the length of s plus conv.
        pub fn gdn_rollback(&self, key: usize, n: usize) -> bool {
            let (Some(b), Some(p)) = (self.gdn.get(&key), self.parts.first()) else { return false };
            p.be.dtod(b, 4 * n, b, 0, 4 * n).is_ok()
        }
        /// The `conv` and `s` that `gdn_prompt` keeps under `key`; false when it keeps none.
        pub fn gdn_fetch(&self, key: usize, conv: &mut [f32], s: &mut [f32]) -> bool {
            let (Some(b), Some(p)) = (self.gdn.get(&key), self.parts.first()) else { return false };
            trip();
            let (Ok(a), Ok(c)) = (p.be.get::<f32>(b, 0, s.len()), p.be.get::<f32>(b, s.len(), conv.len())) else { return false };
            s.copy_from_slice(&a);
            conv.copy_from_slice(&c);
            true
        }
        /// Lightning-indexer scores (`Backend::idx_score`) of `nt` queries over the keys `ik` (f32 rows of `hd`, kept
        /// on the card under `key` as in `rows_on_card`): [t][key].
        pub fn idx_score(&mut self, key: usize, new: usize, ik: &[f32], q: &[f32], w: &[f32], nh: usize, hd: usize) -> Option<Vec<f32>> {
            let kaddr = self.rows_on_card(key, new, bytes_of(ik), 4 * hd)?;
            let be = &self.parts[0].be;
            let (nt, nk) = (w.len() / nh, ik.len() / hd);
            let (b, o) = sections(&self.parts[0], &[4 * q.len(), 4 * w.len(), 4 * nt * nk])?;
            be.put(q, &b, 0).ok()?;
            be.put(w, &b, o[1] / 4).ok()?;
            let a = |i: usize| b.addr() + o[i] as u64;
            be.idx_score(a(0), a(1), kaddr, a(2), nt, nk, nh, hd).ok()?;
            trip();
            be.get(&b, o[2] / 4, nt * nk).ok()
        }
        /// NemoChonk's attention past the indexer's `top` keys with no readback but its output: the scores and the pick
        /// (`Backend::nemo_select`, in blocks of queries that keep the scores under 128 MB) and the attention over the
        /// picked rows (`Backend::attn_sel`), all on the card. `ik` the indexer keys (f32 rows of `id`, kept under
        /// `ikey`), `k`/`v` the cache rows (kept as f16 under `kvkey`), all up to the last position; the rows from `p0` on
        /// are new. `q` [t][nh][hd], `iq` [t][ih][id], `w` [t][ih] already scaled. Returns [t][nh][hd]; None when a
        /// kernel refuses (nothing is changed but the rows on the card).
        #[allow(clippy::too_many_arguments)]
        pub fn idx_attn_rows(&mut self, ikey: usize, kvkey: usize, p0: usize, ik: &[f32], k: &[f32], v: &[f32], q: &[f32], iq: &[f32], w: &[f32], nh: usize, hd: usize, ih: usize, id: usize, top: usize) -> Option<Vec<f32>> {
            self.idx_attn(ikey, kvkey, p0, Keys::Host { ik, k, v, iq, w }, Rows::Host(q), 0, nh, hd, ih, id, top)
        }
        /// `idx_attn_rows` with the queries [t][nh][hd] at device address `q` on the first GPU and the output written to
        /// `out` there, queued: no upload of the queries and no readback. None as there; `q` is not written, so the
        /// host path can read it back.
        #[allow(clippy::too_many_arguments)]
        pub fn idx_attn_rows_dev(&mut self, ikey: usize, kvkey: usize, p0: usize, ik: &[f32], k: &[f32], v: &[f32], q: u64, out: u64, iq: &[f32], w: &[f32], nh: usize, hd: usize, ih: usize, id: usize, top: usize) -> Option<()> {
            if ih == 0 || out == 0 { return None; }
            self.idx_attn(ikey, kvkey, p0, Keys::Host { ik, k, v, iq, w }, Rows::Dev { addr: q, nt: w.len() / ih }, out, nh, hd, ih, id, top).map(|_| ())
        }
        /// `idx_attn_rows_dev` with the chunk's rows still where its projections left them (`src`, see `KvSrc`): they
        /// go into the caches on the card there (`Backend::nemo_kv_rows`), so nothing waits on the host. The host's copy
        /// of the cache comes back on its own (`KvSrc::host`), read once the chunk is through. None as there, with nothing
        /// queued but the rows on the card.
        #[allow(clippy::too_many_arguments)]
        pub fn idx_attn_card(&mut self, ikey: usize, kvkey: usize, p0: usize, nt: usize, src: &KvSrc, q: u64, out: u64, nh: usize, hd: usize, ih: usize, id: usize, top: usize) -> Option<()> {
            if ih == 0 || out == 0 { return None; }
            self.idx_attn(ikey, kvkey, p0, Keys::Card(src), Rows::Dev { addr: q, nt }, out, nh, hd, ih, id, top).map(|_| ())
        }

        #[allow(clippy::too_many_arguments)]
        fn idx_attn(&mut self, ikey: usize, kvkey: usize, p0: usize, keys: Keys, q: Rows, out_at: u64, nh: usize, hd: usize, ih: usize, id: usize, top: usize) -> Option<Vec<f32>> {
            let be = &self.parts.first()?.be;
            if be.name() != "vulkan" || (ih, id, top) != (4, 128, 2048) { return None; }
            let nt = match (&keys, &q) { (Keys::Host { w, .. }, _) => w.len() / ih, (Keys::Card(_), Rows::Dev { nt, .. }) => *nt, _ => return None };
            let nk = p0 + nt;
            let q_ok = match q { Rows::Host(q) => q.len() == nt * nh * hd, Rows::Dev { nt: n, .. } => n == nt };
            if nt == 0 || !q_ok { return None; }
            if let Keys::Host { ik, k, v, iq, .. } = &keys && (ik.len() != nk * id || iq.len() != nt * ih * id || k.len() != nk * hd || v.len() != k.len()) { return None; }
            // The host's rows before the chunk are read only where the card lacks them (a decode token past the prompt
            // finds them all on the card, its host copy stale).
            if let Keys::Card(s) = &keys && self.rows_held(ikey).min(self.rows_held(kvkey)) < p0
                && (s.ik.len() < p0 * id || s.k.len() < p0 * hd || s.v.len() < p0 * hd) { return None; }
            let (kaddr, ka, va) = match &keys {
                Keys::Host { ik, k, v, .. } => {
                    let kaddr = self.rows_on_card(ikey, p0, bytes_of(ik), 4 * id)?;
                    let (ka, va) = self.kv_rows_f16(kvkey, p0, k, v, hd)?;
                    (kaddr, ka, va)
                }
                // The rows before the chunk from the host where the card lacks them (a new or grown buffer), the
                // chunk's own on the card below.
                Keys::Card(s) => {
                    // The chunk's own rows count once they are queued below: a refusal before that (no scratch)
                    // leaves them to the host, and the next call brings them up from there.
                    (self.rows_up(ikey, p0, p0, nk, s.ik, id, false)?, self.rows_up(kvkey, p0, p0, nk, s.k, hd, true)?,
                        self.rows_up(v_key(kvkey), p0, p0, nk, s.v, hd, true)?)
                }
            };
            let (p, row) = (&self.parts[0], nh * hd);
            let block = ((32usize << 20) / nk).max(1).min(nt);
            let piece = PIECE.min(nt);
            // The queries and the output need room here only when they come from and go to the host, the indexer
            // queries only when they come from there.
            let qo = if matches!(q, Rows::Host(_)) { 4 * piece * row } else { 0 };
            let iqb = if let Keys::Host { iq, .. } = &keys { 4 * iq.len() } else { 0 };
            let (b, o) = sections(p, &[iqb, 4 * nt * ih, 4 * nt * top, 4 * nt, 4 * block * nk, qo, qo])?;
            let a = |i: usize| b.addr() + o[i] as u64;
            let iqa = match &keys {
                Keys::Host { iq, w, .. } => {
                    p.be.put(iq, &b, 0).ok()?;
                    p.be.put(w, &b, o[1] / 4).ok()?;
                    a(0)
                }
                Keys::Card(s) => {
                    let h = |i: usize| s.host.map_or(0, |h| h[i]);
                    p.be.nemo_kv_rows(s.k_at, s.v_at, s.ik_at, s.nw, s.nb, ka + (2 * p0 * hd) as u64, va + (2 * p0 * hd) as u64, kaddr + (4 * p0 * id) as u64,
                        s.w_at, a(1), [h(0), h(1), h(2)], nt, hd, id, ih, s.eps, s.wscale).ok()?;
                    for key in [ikey, kvkey, v_key(kvkey)] { if let Some(x) = self.kv.get_mut(&key) { x.1 = nk; } }
                    s.iq_at
                }
            };
            // A query that sees at most `top` keys keeps them all (`nemo_select`).
            let cnt: Vec<i32> = (0..nt).map(|i| (p0 + i + 1).min(top) as i32).collect();
            p.be.put(&cnt, &b, o[3] / 4).ok()?;
            for s0 in (0..nt).step_by(block) {
                let m = block.min(nt - s0);
                p.be.nemo_select(iqa + (4 * s0 * ih * id) as u64, a(1) + (4 * s0 * ih) as u64, kaddr, a(4), a(2) + (4 * s0 * top) as u64, m, p0 + s0 + m, 1.0).ok()?;
            }
            let mut out = Vec::new();
            for t0 in (0..nt).step_by(piece) {
                let m = piece.min(nt - t0);
                let (qa, oa) = match q {
                    Rows::Host(q) => {
                        p.be.put(&q[t0 * row..(t0 + m) * row], &b, o[5] / 4).ok()?;
                        (a(5), a(6))
                    }
                    Rows::Dev { addr, .. } => (addr + (4 * t0 * row) as u64, out_at + (4 * t0 * row) as u64),
                };
                let (ia, ca, scale) = (a(2) + (4 * t0 * top) as u64, a(3) + (4 * t0) as u64, 1.0 / (hd as f32).sqrt());
                p.be.attn_sel(qa, ka, va, ia, ca, oa, m, nh, 1, hd, top, scale).ok()?;
                if let Rows::Host(_) = q {
                    trip();
                    out.extend(p.be.get::<f32>(&b, o[6] / 4, m * row).ok()?);
                }
            }
            Some(out)
        }
        /// `rows` for several matrices: job i runs its matrix on its own `n` rows of `x` (after job i-1's rows).
        /// One upload and one readback for all jobs. None when the batch does not fit the scratch buffers.
        /// ponytail: None too when the weights are on different GPUs; batch per GPU if a multi-GPU prompt waits here.
        pub fn rows_many(&self, jobs: &[(Mat, usize)], x: &[f32]) -> Option<Vec<f32>> {
            let d = self.part_of(&jobs.first()?.0)?;
            if jobs.iter().any(|j| self.part_of(&j.0) != Some(d)) { return None; }
            let p = &self.parts[d];
            let (nx, ny): (usize, usize) = jobs.iter().fold((0, 0), |a, (m, n)| (a.0 + n * m.cols, a.1 + n * m.rows));
            if nx != x.len() || nx > p.x.len() / 4 || ny > p.y.len() / 4 { return None; }
            p.be.put(x, &p.x, 0).ok()?;
            let mut owned = vec![];
            let (mut xo, mut yo) = (0, 0);
            for (m, n) in jobs {
                let w = match m.gpu? {
                    STAGED => {
                        let b = p.be.alloc(m.data.len()).ok()?;
                        p.be.htod(m.data, &b, 0).ok()?;
                        owned.push(GpuTensor::new(m.ty, m.rows, m.cols, b).with_scale(m.scale));
                        owned.last().unwrap()
                    }
                    t => self.tensor(t),
                };
                let (xa, ya) = (p.x.addr() + 4 * xo as u64, p.y.addr() + 4 * yo as u64);
                if *n <= 4 {
                    p.be.gemvn(w, xa, m.cols, ya, m.rows, *n).ok()?;
                } else {
                    p.be.gemm_dense(w, *n, xa, m.cols, ya, m.rows, 0).ok()?;
                }
                xo += n * m.cols;
                yo += n * m.rows;
            }
            trip();
            let y = p.be.get(&p.y, 0, yo).ok()?;
            drop(owned);
            Some(y)
        }
    }
}
/// Matvecs of several matrices on one activation (xs = 0) or on consecutive slices x[i*xs..] (xs > 0); outputs concatenated.
/// One GPU round trip when the matrices share a GPU (staged experts included). Otherwise each runs on its own, as
/// `Mat::matvec`.
pub fn matvec_many(ms: &[Mat], x: &[f32], xs: usize) -> Vec<f32> {
    if let Some(y) = matvec_many_opt(ms, x, xs) { return y; }
    if xs > 0 && ms.len() > 1 {
        let slices: Vec<&[f32]> = (0..ms.len()).map(|i| &x[i * xs..i * xs + ms[i].cols]).collect();
        if let Some(y) = matvec_many_cpu(ms, &slices) { return y; }
    }
    let mut y = vec![0f32; ms.iter().map(|m| m.rows).sum()];
    if xs == 0 && ms.len() > 1 && std::env::var_os("STRATA_CPU_REF").is_none() {
        let mut int_ms: Vec<(usize, usize, Mat, usize, fn(&[u8], &[crate::cpu_moe::Q8K]) -> f32)> = Vec::new();
        let mut other: Vec<(usize, Mat)> = Vec::new();
        let (mut off, mut int_total) = (0, 0);
        for &m in ms {
            if m.gpu.is_none() && m.cols == x.len() && (m.cpu || m.rows >= 512) && m.cols % m.ty.block_elems() == 0
                && let Some(dot) = crate::cpu_moe::int_dot(m.ty)
            {
                let rb = m.ty.row_bytes(m.cols as u64);
                int_ms.push((int_total, off, m, rb, dot));
                int_total += m.rows;
            } else {
                other.push((off, m));
            }
            off += m.rows;
        }
        if int_ms.len() > 1 {
            let xq = crate::cpu_moe::quantize_q8k(x);
            let mut tmp = vec![0f32; int_total];
            tmp.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
                for (k, o) in ys.iter_mut().enumerate() {
                    let r = c * 32 + k;
                    let i = int_ms.partition_point(|(s, ..)| *s <= r) - 1;
                    let (s, _, m, rb, dot) = int_ms[i];
                    *o = dot(&m.data[(r - s) * rb..(r - s + 1) * rb], &xq) * m.scale;
                }
            });
            for (s, dst_off, m, ..) in &int_ms {
                y[*dst_off..*dst_off + m.rows].copy_from_slice(&tmp[*s..*s + m.rows]);
            }
            for (dst_off, m) in other {
                m.matvec(x, &mut y[dst_off..dst_off + m.rows]);
            }
            return y;
        }
    }
    let mut off = 0;
    for (i, m) in ms.iter().enumerate() {
        m.matvec(&x[i * xs..i * xs + m.cols], &mut y[off..off + m.rows]);
        off += m.rows;
    }
    y
}

/// Host integer dot of several matrices sharing ONE activation `x`, in a single `quantize_q8k` + single Rayon pass.
/// Supports mixed `GgmlType`s across `ms` as long as every matrix is host-only and has an integer dot kernel.
pub fn matvec_many_cpu_shared<'a>(ms: &[Mat<'a>], x: &[f32]) -> Option<Vec<f32>> {
    if ms.is_empty() || std::env::var_os("STRATA_CPU_REF").is_some() { return None; }
    let cols = x.len();
    let mut dots = Vec::with_capacity(ms.len());
    let mut starts = Vec::with_capacity(ms.len());
    let mut off = 0;
    for m in ms {
        if m.gpu.is_some() || m.cols != cols || (!m.cpu && m.rows < 512) || cols % m.ty.block_elems() != 0 {
            return None;
        }
        let dot = crate::cpu_moe::int_dot(m.ty)?;
        let rb = m.ty.row_bytes(cols as u64);
        starts.push((off, *m, rb));
        dots.push(dot);
        off += m.rows;
    }
    let xq = crate::cpu_moe::quantize_q8k(x);
    let mut y = vec![0f32; off];
    y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
        for (k, o) in ys.iter_mut().enumerate() {
            let r = c * 32 + k;
            let i = starts.partition_point(|(s, ..)| *s <= r) - 1;
            let (s, m, rb) = starts[i];
            *o = dots[i](&m.data[(r - s) * rb..(r - s + 1) * rb], &xq) * m.scale;
        }
    });
    Some(y)
}

/// Host integer dot of several matrices, one activation each, in a single Rayon pass: the rows of all matrices, in
/// order. Supports mixed `GgmlType`s. None when a matrix is on the GPU or `Mat::matvec` would not take the integer dot.
pub fn matvec_many_cpu<'a>(ms: &[Mat<'a>], xs: &[&[f32]]) -> Option<Vec<f32>> {
    if ms.is_empty() || ms.len() != xs.len() || std::env::var_os("STRATA_CPU_REF").is_some() { return None; }
    let mut dots = Vec::with_capacity(ms.len());
    let mut starts = Vec::with_capacity(ms.len());
    let mut off = 0;
    for (m, x) in ms.iter().zip(xs) {
        if m.gpu.is_some() || m.cols != x.len() || (!m.cpu && m.rows < 512) || m.cols % m.ty.block_elems() != 0 {
            return None;
        }
        let dot = crate::cpu_moe::int_dot(m.ty)?;
        let rb = m.ty.row_bytes(m.cols as u64);
        starts.push((off, *m, rb));
        dots.push(dot);
        off += m.rows;
    }
    let xq: Vec<_> = xs.par_iter().map(|x| crate::cpu_moe::quantize_q8k(x)).collect();
    let mut y = vec![0f32; off];
    y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
        for (k, o) in ys.iter_mut().enumerate() {
            let r = c * 32 + k;
            let i = starts.partition_point(|(s, ..)| *s <= r) - 1;
            let (s, m, rb) = starts[i];
            *o = dots[i](&m.data[(r - s) * rb..(r - s + 1) * rb], &xq[i]) * m.scale;
        }
    });
    Some(y)
}

/// The batched path of `matvec_many`, or None when the matrices cannot share one GPU batch (or batching is off).
pub fn matvec_many_opt(ms: &[Mat], x: &[f32], xs: usize) -> Option<Vec<f32>> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("STRATA_DS_BATCH").ok().as_deref() != Some("0")) { return None; }
    dev::get().and_then(|d| d.lock().unwrap().batch_mats(ms, x, xs))
}

/// `Dev::situ_experts`, or None where it does not apply.
/// `Dev::situ_chunk` on the open GPU path (None without one).
pub fn situ_chunk(gus: &[Mat], downs: &[Mat], gs: &[f32], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, beta: f32, lb: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().situ_chunk(gus, downs, gs, pairs, x, k, beta, lb))
}
/// `Dev::swiglu_chunk` on the open GPU path (None without one).
pub fn swiglu_chunk(gates: &[Mat], ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().swiglu_chunk(gates, ups, downs, pairs, x, k, lim))
}
/// `Dev::forget_rows` on the GPU path if it is open (it is not opened for this). Runs from `Drop`, so a poisoned
/// lock is taken over instead of panicking again.
pub fn forget_rows(keys: &[usize]) {
    if let Some(d) = dev::opened() { d.lock().unwrap_or_else(|e| e.into_inner()).forget_rows(keys) }
}
/// `Dev::rows_cut` on the open GPU path.
pub fn rows_cut(keys: &[usize], n: usize) {
    if let Some(d) = dev::opened() { d.lock().unwrap_or_else(|e| e.into_inner()).rows_cut(keys, n) }
}
/// `Dev::relu2_chunk` on the open GPU path (None without one).
pub fn relu2_chunk(ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().relu2_chunk(ups, downs, pairs, x, k, lim))
}
/// `Dev::relu2_stream` on the open GPU path (None without one).
pub fn relu2_stream(ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], sums: &[usize], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().relu2_stream(ups, downs, pairs, sums, x, k, lim))
}
pub fn situ_experts(gus: &[Mat], downs: &[Mat], gs: &[f32], x: &[f32], beta: f32, lb: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().situ_experts(gus, downs, gs, x, beta, lb))
}
pub fn swiglu_experts(gs: &[Mat], us: &[Mat], downs: &[Mat], x: &[f32], nt: usize, lim: f32) -> Option<Vec<f32>> {
    dev::get()?.lock().unwrap().swiglu_experts(gs, us, downs, x, nt, lim)
}
pub fn situ_experts_split(gs: &[Mat], us: &[Mat], downs: &[Mat], x: &[f32], beta: f32, lb: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().situ_experts_split(gs, us, downs, x, beta, lb))
}

/// W x[t] for each row of `xs` (all rows of one matrix). Batches on the GPU when the weight is resident.
pub fn matvec_rows(m: &Mat, xs: &[&[f32]]) -> Vec<f32> {
    // A host matrix does not take the device lock: its rows run while another thread holds the device.
    if let Some(y) = dev::get().filter(|_| m.gpu.is_some()).and_then(|d| d.lock().unwrap().rows(m, xs)) { return y; }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if m.ty == GgmlType::MXFP4 && m.gpu.is_none() && m.int_dot().is_some()
        && let Some(y) = crate::cpu_moe::mxfp4::rows(m.data, m.rows, m.cols, m.scale, xs) { return y; }
    let (n, mut y) = (xs.len(), vec![0f32; xs.len() * m.rows]);
    // On the CPU each weight row is read once for all the activations: the dots of `matvec`, in another order.
    if let Some(dot) = m.int_dot().filter(|_| n > 1 && (m.gpu.is_none() || dev::get().is_none()) && xs.iter().all(|x| x.len() == m.cols)) {
        let rb = m.ty.row_bytes(m.cols as u64);
        let xq: Vec<_> = xs.par_iter().map(|x| crate::cpu_moe::quantize_q8k(x)).collect();
        let mut by_row = vec![0f32; m.rows * n];
        let dot4 = crate::cpu_moe::int_dot4(m.ty);
        let dot8 = if n >= 8 { crate::cpu_moe::int_dot8(m.ty) } else { None };
        let sc = m.scale;
        // Q6_K, Q3_K and Q2_K: the one-row 4-activation kernels win below 8 activations (measured at 4, DeepSeek-V3 shapes,
        // 12 threads: Q6_K 30.4 against 43.6 ms, Q2_K 16.0 against 22.5 ms).
        let x8 = m.rows % 8 == 0 && match m.ty { GgmlType::Q4K | GgmlType::Q8_0 => true, GgmlType::Q6K | GgmlType::Q3K | GgmlType::Q2K => n >= 8, _ => false };
        by_row.par_chunks_mut(32 * n).enumerate().for_each(|(c, o)| {
            if x8 && crate::cpu_moe::rows_x8(m.ty, &m.data[c * 32 * rb..][..o.len() / n * rb], rb, &xq, sc, o) { return; }
            for (k, o) in o.chunks_exact_mut(n).enumerate() {
                let w = &m.data[(c * 32 + k) * rb..(c * 32 + k + 1) * rb];
                let mut t = 0;
                if let Some(dot8) = dot8 {
                    while t + 8 <= n {
                        let v = dot8(w, std::array::from_fn(|j| xq[t + j].as_slice()));
                        for j in 0..8 { o[t + j] = v[j] * sc; }
                        t += 8;
                    }
                }
                if let Some(dot4) = dot4 {
                    while t + 4 <= n {
                        let v4 = dot4(w, [&xq[t], &xq[t + 1], &xq[t + 2], &xq[t + 3]]);
                        for j in 0..4 { o[t + j] = v4[j] * sc; }
                        t += 4;
                    }
                }
                // Short expert batches frequently end in two or three rows. Decode the
                // IQ grid once and discard the padded lanes.
                if n - t >= 2 && matches!(m.ty, GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S)
                    && let Some(dot4) = dot4 {
                    let v = dot4(w, std::array::from_fn(|j| xq[(t + j).min(n - 1)].as_slice()));
                    for j in 0..n - t { o[t + j] = v[j] * sc; }
                } else {
                    for j in t..n { o[j] = dot(w, &xq[j]) * sc; }
                }
            }
        });
        y.par_chunks_mut(m.rows).enumerate().for_each(|(t, y)| {
            for (r, v) in y.iter_mut().enumerate() { *v = by_row[r * n + t]; }
        });
        return y;
    }
    for (i, x) in xs.iter().enumerate() {
        m.matvec(x, &mut y[i * m.rows..(i + 1) * m.rows]);
    }
    y
}

/// `matvec_rows` of several matrices on one chunk of `n` tokens: matrix i reads input set `ms[i].1` of `x` (set after
/// set, a row a token). Outputs concatenated. On the GPU the sets go up once and the outputs come back in one copy.
pub fn matvec_rows_sets(ms: &[(Mat, usize)], x: &[f32], n: usize) -> Vec<f32> {
    if let Some(y) = dev::get().filter(|_| ms.iter().all(|m| m.0.gpu.is_some())).and_then(|d| d.lock().unwrap().rows_sets(ms, x, n, false)) { return y; }
    let w = n * ms[0].0.cols;
    ms.iter().flat_map(|(m, j)| matvec_rows(m, &x[j * w..(j + 1) * w].chunks_exact(m.cols).collect::<Vec<_>>())).collect()
}

/// `matvec_rows` for several matrices: job i runs its matrix on its own `n` rows of `x` (after job i-1's rows);
/// outputs concatenated. On the GPU each run of jobs that fits the scratch buffers is one round trip.
pub fn matvec_rows_many(jobs: &[(Mat, usize)], x: &[f32]) -> Vec<f32> {
    let size = |j: &(Mat, usize)| (j.1 * j.0.cols, j.1 * j.0.rows);
    let mut y = Vec::with_capacity(jobs.iter().map(|j| size(j).1).sum());
    let (mut i, mut at) = (0, 0);
    while i < jobs.len() {
        let (mut j, mut nx, mut ny) = (i + 1, size(&jobs[i]).0, size(&jobs[i]).1);
        while j < jobs.len() && nx + size(&jobs[j]).0 <= dev::SCRATCH && ny + size(&jobs[j]).1 <= dev::SCRATCH {
            nx += size(&jobs[j]).0;
            ny += size(&jobs[j]).1;
            j += 1;
        }
        match dev::get().and_then(|d| d.lock().unwrap().rows_many(&jobs[i..j], &x[at..at + nx])) {
            Some(r) => y.extend(r),
            None => {
                let mut o = at;
                for (m, n) in &jobs[i..j] {
                    y.extend(matvec_rows(m, &x[o..o + n * m.cols].chunks_exact(m.cols).collect::<Vec<_>>()));
                    o += n * m.cols;
                }
            }
        }
        (i, at) = (j, at + nx);
    }
    y
}
/// Expert cache lookups since the last PROF print: [hit, miss].
/// GPU readbacks (each one waits for the queue): the round trips STRATA_DS_PROF reports.
pub static RELU2_T: [std::sync::atomic::AtomicU64; 3] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
pub static TRIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn trip() { TRIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
pub static EX_LOOKUPS: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
pub fn gpu_bytes() -> usize { dev::get().map_or(0, |d| d.lock().unwrap().bytes()) }
/// Expert-budget bytes not yet used (0 without a GPU).
pub fn budget_left() -> usize { dev::get().map_or(0, |d| d.lock().unwrap().budget_left()) }
pub(super) fn plan_deepseek(groups: &[(usize, usize, Option<usize>)]) {
    if let Some(d) = dev::get() { d.lock().unwrap().plan_deepseek(groups); }
}

/// (backend, resident expert slots, bytes of all uploaded weights) when the GPU path is open.
pub fn dev_info() -> Option<(&'static str, usize, usize)> {
    dev::get().map(|d| d.lock().unwrap().info())
}
/// `Dev::attn_rows` on the open GPU path (None without one).
pub fn attn_rows(q: &[f32], k: &[u16], v: &[u16], base: usize, nt: usize, nh: usize, nkv: usize, hd: usize, win: usize) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().attn_rows(q, k, v, base, nt, nh, nkv, hd, win))
}
/// `Dev::attn_sel` on the first GPU. None without a GPU or when the backend has no such kernel.
pub fn attn_sel(q: &[f32], k: &[u16], v: &[u16], idx: &[u32], cnt: &[i32], nt: usize, nh: usize, nkv: usize, hd: usize) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().attn_sel(q, k, v, idx, cnt, nt, nh, nkv, hd))
}
/// `Dev::mla_attn` on the first GPU. None without a GPU or when the backend has no such kernel.
/// `Dev::gdn_scan` on the first GPU. None without a GPU.
pub fn gdn_scan(qkv: &[f32], beta: &[f32], alpha: &[f32], w: &[f32], dtb: &[f32], a: &[f32], conv: &mut [f32], s: &mut [f32], nk: usize, dk: usize, dv: usize, eps: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().gdn_scan(qkv, beta, alpha, w, dtb, a, conv, s, nk, dk, dv, eps))
}
/// `Dev::idx_attn_rows` on the open GPU path (None without one).
#[allow(clippy::too_many_arguments)]
pub fn idx_attn_rows(ikey: usize, kvkey: usize, p0: usize, ik: &[f32], k: &[f32], v: &[f32], q: &[f32], iq: &[f32], w: &[f32], nh: usize, hd: usize, ih: usize, id: usize, top: usize) -> Option<Vec<f32>> {
    dev::get()?.lock().unwrap().idx_attn_rows(ikey, kvkey, p0, ik, k, v, q, iq, w, nh, hd, ih, id, top)
}
/// `Dev::idx_attn_card` on the open GPU path (None without one).
#[allow(clippy::too_many_arguments)]
pub fn idx_attn_card(ikey: usize, kvkey: usize, p0: usize, nt: usize, src: &dev::KvSrc, q: u64, out: u64, nh: usize, hd: usize, ih: usize, id: usize, top: usize) -> Option<()> {
    dev::get()?.lock().unwrap().idx_attn_card(ikey, kvkey, p0, nt, src, q, out, nh, hd, ih, id, top)
}
/// `Dev::idx_attn_rows_dev` on the open GPU path (None without one).
#[allow(clippy::too_many_arguments)]
pub fn idx_attn_rows_dev(ikey: usize, kvkey: usize, p0: usize, ik: &[f32], k: &[f32], v: &[f32], q: u64, out: u64, iq: &[f32], w: &[f32], nh: usize, hd: usize, ih: usize, id: usize, top: usize) -> Option<()> {
    dev::get()?.lock().unwrap().idx_attn_rows_dev(ikey, kvkey, p0, ik, k, v, q, out, iq, w, nh, hd, ih, id, top)
}
/// `Dev::idx_score` on the first GPU. None without a GPU or when the backend has no such kernel.
pub fn idx_score(key: usize, new: usize, ik: &[f32], q: &[f32], w: &[f32], nh: usize, hd: usize) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().idx_score(key, new, ik, q, w, nh, hd))
}
#[allow(clippy::too_many_arguments)]
pub fn gdn_prompt(key: usize, fresh: bool, back: bool, ms: &[Mat; 5], x: &[f32], w: &[f32], dtb: &[f32], a: &[f32], norm: &[f32], conv: &mut [f32], s: &mut [f32], nk: usize, dk: usize, eps: f32) -> Option<Vec<f32>> {
    dev::get()?.lock().unwrap().gdn_prompt(key, fresh, back, ms, x, w, dtb, a, norm, conv, s, nk, dk, eps)
}
pub fn gdn_rollback(key: usize, n: usize) -> bool {
    dev::get().is_some_and(|d| d.lock().unwrap().gdn_rollback(key, n))
}
pub fn gdn_fetch(key: usize, conv: &mut [f32], s: &mut [f32]) -> bool {
    dev::get().is_some_and(|d| d.lock().unwrap().gdn_fetch(key, conv, s))
}
pub fn mla_prompt(key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], kb: &[Mat], vb: &[Mat], hd: usize, scale: f32) -> Option<Vec<f32>> {
    dev::get()?.lock().unwrap().mla_prompt(key, new, q, kc, sel, cnt, kb, vb, hd, scale)
}
pub fn mla_attn(key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], nh: usize, hd: usize, vd: usize) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().mla_attn(key, new, q, kc, sel, cnt, nh, hd, vd))
}
/// `Dev::mla_attn_on` on the open GPU path.
pub fn mla_attn_on(d: usize, key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], nh: usize, hd: usize, vd: usize) -> Option<Vec<f32>> {
    dev::get().and_then(|g| g.lock().unwrap().mla_attn_on(d, key, new, q, kc, sel, cnt, nh, hd, vd))
}
/// `Dev::ds_attn_on` on the open GPU path.
/// The shapes come from the GGUF: launch only when they agree (`chain_ok`), else None and the CPU path runs.
pub fn ds_attn_on(d: usize, key: usize, new: usize, kc: &[u16], idx: &[u32], qr: &[f32], wq_b: &Mat, wo_a: &[Mat], wo_b: &Mat, cs: &[f32], nh: usize, hd: usize, w: usize, vd: usize, scale: f32) -> Option<Vec<f32>> {
    let sh = |m: &Mat| (m.rows, m.cols);
    if !chain_ok(nh, hd, w, vd, cs.len(), qr.len(), sh(wq_b), &wo_a.iter().map(sh).collect::<Vec<_>>(), sh(wo_b), kc.len(), idx) { return None; }
    dev::get().and_then(|g| g.lock().unwrap().ds_attn_on(d, key, new, kc, idx, qr, wq_b, wo_a, wo_b, cs, nh, w, vd, scale))
}
/// Whether the shapes of `ds_attn_on` are ones its kernels index safely: (rows, cols) of wq_b, each wo_a group and
/// wo_b; `n_rot` rope dims (even, at most `hd`); key rows of `w` = at least `vd` + `nh` halves, `vd` >= `hd`; every
/// `idx` a row of `kc_len` halves.
pub fn chain_ok(nh: usize, hd: usize, w: usize, vd: usize, n_rot: usize, qr: usize, wq_b: (usize, usize), wo_a: &[(usize, usize)],
                wo_b: (usize, usize), kc_len: usize, idx: &[u32]) -> bool {
    let og = wo_a.len();
    if nh == 0 || hd == 0 || og == 0 || n_rot > hd || n_rot % 2 != 0 || hd > vd || vd + nh > w || (nh * hd) % og != 0 { return false; }
    let (gsz, r) = (nh * hd / og, wo_a[0].0);
    wq_b == (nh * hd, qr) && wo_a.iter().all(|&g| g == (r, gsz)) && wo_b.1 == og * r && !idx.is_empty()
        && kc_len % w == 0 && idx.iter().all(|&i| (i as usize) < kc_len / w)
}
/// `Dev::pick`: move the plain weights on to the next GPU unless `len` more bytes fit on the current one (a whole
/// layer before loading it, so its matrices share a GPU).
pub fn dev_pick(len: usize) { if let Some(d) = dev::get() { d.lock().unwrap().pick(len); } }
/// `dev::free`, for a server that changes models.
pub fn dev_free() { dev::free() }
/// `dev::set_margin`: the VRAM each device keeps free beyond the weight budget (`--vram-margin`, in bytes, in
/// `--device` order).
pub fn dev_set_margin(margins: &[usize]) { dev::set_margin(margins) }
/// `dev::set_margin` from a per-device margin list (`--vram-margin`, MB), for every model on the `deepseek::mat` path.
pub fn dev_set_margin_mb(margins: &[usize]) { dev::set_margin(&margins.iter().map(|mb| mb << 20).collect::<Vec<_>>()) }
/// The largest per-device `--vram-margin`, for the buffers a forward allocates after the weight budget (Inkling 2's
/// expert pool leaves that much free on GPU 0).
pub fn dev_margin() -> usize { dev::max_margin() }
/// `dev::set_reserve`: VRAM in bytes each device keeps free beyond the weight budget and the margin, for the buffers
/// allocated after the budget fills (K/V, state, prompt scratch). Set before the GPUs open; 0 (the default) leaves
/// the budget as the fraction alone sizes it.
pub fn dev_set_reserve(bytes: usize) { dev::set_reserve(bytes) }
/// The reserve an architecture needs from `--ctx` and its prefill chunk, in bytes: the buffers that the weight budget
/// does not cover (K/V, state, prompt scratch), as a `fixed + per_chunk_token * chunk + per_ctx_token * ctx` form.
/// Gemma 4, Kolibri and Raon have measured constants; the others return 0 until a model is at hand to measure on.
pub fn reserve_for(arch: &str, ctx: usize, chunk: usize) -> usize {
    // Measured as the process's own VRAM (DRM fdinfo) less a full weight budget, on Vulkan, with about a quarter on
    // top. The other architectures have no model to measure on yet and keep 0, which is the
    // fraction's room alone.
    const KIB: usize = 1 << 10;
    const MIB: usize = 1 << 20;
    let (fixed, per_chunk_token, per_ctx_token): (usize, usize, usize) = match arch {
        // 83 MiB at chunk 256, 134 MiB at chunk 1024; the same at 2k, 8k and 16k tokens (K/V lives on the host).
        "gemma4" => (80 * MIB, 80 * KIB, 0),
        "glm5-next" => (0, 0, 0),
        "deepseek41" => (0, 0, 0),
        crate::hy4::ARCH => (0, 0, 0),
        // 332 MiB at --ctx 8192, 370 MiB at --ctx 16384, both at its default chunk of 1024. A larger chunk used less
        // VRAM (a step moved to the CPU), so no chunk term is measured: the fixed part covers the default chunk.
        crate::kolibri::ARCH => (370 * MIB, 0, 6 * KIB),
        crate::gigachat4::ARCH => (0, 0, 0),
        // 104 MiB at chunk 256, 174 MiB at chunk 1024; the same at 2k and 8k tokens.
        crate::raon::ARCH => (100 * MIB, 116 * KIB, 0),
        // Inkling 2 keeps its own reserve in `inkling2::forward` (the pool floor); this one stays 0.
        _ => (0, 0, 0),
    };
    fixed + per_chunk_token * chunk + per_ctx_token * ctx
}
/// `dev::set_reserve_vulkan`: the reserve only a Vulkan device keeps, on top of `dev_set_reserve`'s.
pub fn dev_set_reserve_vulkan(bytes: usize) { dev::set_reserve_vulkan(bytes) }
/// The reserve of the buffers only the Vulkan backend allocates, from the context (`--ctx`; without it the caller caps
/// the trained one at 65536) and the prompt chunk: NemoChonk's prompt path keeps its K/V and indexer rows and its chunk
/// scratch on the card there; CUDA and HIP have neither. 0 for the others. `lends`: prompts can borrow the expert cache
/// (`--arena`), which leaves less to reserve (`nemochonk::forward::reserved_chunk`).
pub fn reserve_vulkan_for(arch: &str, ctx: usize, lends: bool) -> usize {
    if arch != crate::nemochonk::ARCH || !crate::nemochonk::forward::fast() { return 0; }
    card_prompt_reserve(ctx, crate::nemochonk::forward::reserved_chunk(lends, ctx))
}
/// The reserve of one token of a NemoChonk prompt chunk on the card (`card_prompt_reserve`).
pub(crate) const CHUNK_TOKEN: usize = 272 << 10;
/// Measured on an RX 9070 XT (RADV's count of the process's VRAM less the weight budget) at chunks of 4096 and 8192 and
/// 16K and 64K tokens, before the attention's rows shared the recurrent layers' scratch: a chunk token took 268 KiB, 144
/// KiB of them in that scratch (`nemo_gdp_chunk_dev`), 113 KiB in the chunk's rows (`ChunkDev`) and the rest in the
/// indexer attention's scratch; a context token 12.8 KiB of f16 K/V and f32 indexer rows in the 8 attention layers; fixed
/// are about 600 MiB (the experts' three 64 MB staging slots, the indexer scores' 128 MB block, the decode path's caches)
/// and the 650 MiB of the heap the kernel driver did not hand out (the most resident was 15.65 of 16.3 GB).
fn card_prompt_reserve(ctx: usize, chunk: usize) -> usize {
    1280 * (1 << 20) + CHUNK_TOKEN * chunk + 13 * (1 << 10) * ctx
}
/// The blocks of `nemo_scratch` a NemoChonk recurrent layer on the card (`Dev::nemo_gdp_chunk_dev`) takes, floats a
/// token each: q, k and v, the conv output, alpha, beta, gate, the read, the scan's records.
fn nemo_gdp_sizes(h: usize, dk: usize, dv: usize, r: usize) -> [usize; 7] {
    let ch = h * (dk + r * (dk + dv));
    [ch, ch, h, r * h, h * dv, h * dv, 16 * h]
}
/// The floats a token of a prompt chunk takes in the recurrent layers' scratch (`nemo_gdp_sizes`).
pub fn nemo_gdp_floats(h: usize, dk: usize, dv: usize, r: usize) -> usize { nemo_gdp_sizes(h, dk, dv, r).iter().sum() }
/// For tests: the margin at which the first GPU has no room left (`Dev::room_left`), set while the margin is 0.
#[doc(hidden)]
pub fn dev_full_margin() -> usize { dev::get().map_or(0, |d| { let d = d.lock().unwrap(); let all = d.room_left() + d.room_kept(); d.parts[0].be.free_now().map_or(all, |f| all.min(f)) }) }
/// The first GPU's backend, device name and (used, total) bytes of memory, for the server's side panel.
pub fn dev_stats() -> Option<(&'static str, String, Option<(u64, u64)>)> {
    dev::get().map(|d| { let b = &d.lock().unwrap().parts[0].be; (b.name(), b.device(), b.mem_info().ok().map(|(f, t)| ((t - f) as u64, t as u64))) })
}

/// Row-major weight: `rows` rows of `cols` elements (ggml dims[0] = cols, dims[1] = rows).
/// A 3-D expert tensor is addressed with `expert(e)`.
#[derive(Clone, Copy)]
pub struct Mat<'a> {
    pub data: &'a [u8],
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    /// Routed-expert tensor: llama.cpp runs these on the CPU (Q8_K activations); the rest runs on CUDA (Q8_1 blocks of 32).
    pub cpu: bool,
    /// Index of the VRAM copy (STRATA_DS_GPU).
    pub gpu: Option<u32>,
    /// Multiplier of every value: the scalar F32 `<stem>.scale` of the file, else 1. A per-expert `.scale` (one value
    /// per expert) is not read here: the forward that owns the experts applies it (`inkling2::forward`).
    pub scale: f32,
}

impl<'a> Mat<'a> {
    pub fn load(g: &'a Gguf, name: &str) -> anyhow::Result<Self> {
        let t: &TensorInfo = g.tensors.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        let ty = GgmlType::from_u32(t.ty)?;
        let cols = t.dims[0] as usize;
        let rows = t.dims[1..].iter().product::<u64>() as usize;
        let cpu = name.contains("_exps");
        let data = g.bytes(t);
        let scale = name.strip_suffix(".weight").and_then(|stem| g.tensors.get(&format!("{stem}.scale")))
            .filter(|st| st.ty == 0).and_then(|st| g.bytes(st).try_into().ok()).map_or(1.0, f32::from_le_bytes);
        let gpu = if cpu || !crate::gguf::is_matrix(&t.dims) { None } else { dev::get().and_then(|d| d.lock().unwrap().upload(data, ty, rows, cols, scale)) };
        Ok(Mat { data, ty, rows, cols, cpu, gpu, scale })
    }

    /// Load a tensor strictly on the host mmap (never uploaded to VRAM, e.g. `token_embd.weight` read only via `row_into`).
    pub fn load_host(g: &'a Gguf, name: &str) -> anyhow::Result<Self> {
        let t: &TensorInfo = g.tensors.get(name).ok_or_else(|| anyhow::anyhow!("missing tensor {name}"))?;
        let ty = GgmlType::from_u32(t.ty)?;
        let cols = t.dims[0] as usize;
        let rows = t.dims[1..].iter().product::<u64>() as usize;
        let cpu = name.contains("_exps");
        let data = g.bytes(t);
        let scale = name.strip_suffix(".weight").and_then(|stem| g.tensors.get(&format!("{stem}.scale")))
            .filter(|st| st.ty == 0).and_then(|st| g.bytes(st).try_into().ok()).map_or(1.0, f32::from_le_bytes);
        Ok(Mat { data, ty, rows, cols, cpu, gpu: None, scale })
    }

    /// Like `load` for a matrix used as `n` row groups (grouped output projection): each group gets its own VRAM copy.
    pub fn load_groups(g: &'a Gguf, name: &str, n: usize) -> anyhow::Result<Self> {
        // From the host: `load` would upload the whole matrix too, a second copy no one reads.
        let mut m = Self::load_host(g, name)?;
        if let Some(d) = dev::get() {
            let (gr, rb) = (m.rows / n, m.ty.row_bytes(m.cols as u64));
            let mut d = d.lock().unwrap();
            let gpu = d.pick(m.data.len());  // the groups get consecutive ids on one GPU
            let ids: Vec<_> = (0..n).map(|i| d.upload_on(gpu, &m.data[i * gr * rb..(i + 1) * gr * rb], m.ty, gr, m.cols, m.scale)).collect();
            if ids.iter().all(|i| i.is_some()) { m.gpu = ids[0]; }
        }
        Ok(m)
    }

    /// Row group `i` of `n` (see `load_groups`).
    pub fn group(&self, i: usize, n: usize) -> Mat<'a> {
        let rows = self.rows / n;
        let sz = rows * self.ty.row_bytes(self.cols as u64);
        Mat { data: &self.data[i * sz..(i + 1) * sz], rows, gpu: self.gpu.map(|b| b + i as u32), ..*self }
    }

    /// Slice of a [cols, rows, n_expert] tensor for expert e.
    pub fn expert(&self, e: usize, n_expert: usize) -> Mat<'a> {
        self.expert_opt(e, n_expert, true)
    }

    /// `expert` that never overwrites a VRAM slot when `evict` is false: an expert that is not resident and has no
    /// free room comes back host-only, for the CPU.
    pub fn expert_opt(&self, e: usize, n_expert: usize, evict: bool) -> Mat<'a> {
        self.expert_opt_in(e, n_expert, evict, self, 0)
    }

    /// `expert_opt` where the GPU is chosen per `key` (a layer's gate_up tensor) instead of per tensor, so the gate_up
    /// and down experts of a layer share a GPU: `extra` is the bytes of the other tensors of the group.
    pub fn expert_opt_in(&self, e: usize, n_expert: usize, evict: bool, key: &Mat<'a>, extra: usize) -> Mat<'a> {
        let mut m = self.expert_host(e, n_expert);
        let group = (key.data.as_ptr() as usize, key.data.len() + extra);
        m.gpu = dev::get().and_then(|d| d.lock().unwrap().expert_grouped(group, m.data, m.ty, m.rows, m.cols, m.scale, evict));
        m
    }

    /// This matrix copied to the GPU for each use (no VRAM cache slot). Unchanged without a GPU.
    pub fn staged(mut self) -> Self {
        if dev::get().is_some() { self.gpu = Some(dev::STAGED); }
        self
    }

    /// Expert e read from the mapped file, without a VRAM cache lookup.
    pub fn expert_host(&self, e: usize, n_expert: usize) -> Mat<'a> {
        let rows = self.rows / n_expert;
        let sz = rows * self.ty.row_bytes(self.cols as u64);
        Mat { data: &self.data[e * sz..(e + 1) * sz], ty: self.ty, rows, cols: self.cols, cpu: self.cpu, gpu: None, scale: self.scale }
    }

    /// Whether this matrix has no VRAM copy and must be read from the mapped file (CPU or staged expert).
    pub fn host_only(&self) -> bool { self.gpu.is_none() || self.gpu == Some(dev::STAGED) }

    /// Ask the kernel to read expert e's pages now (madvise WILLNEED), so all selected experts of a layer queue on the SSD together.
    /// One madvise reads at most one readahead window of its range (256 KB on the desktop, a quarter of a GigaChat 4
    /// expert matrix); the rest comes in a page fault at a time. `prefetch_expert_whole` asks for all of it.
    pub fn prefetch_expert(&self, e: usize, n_expert: usize) { self.prefetch(e, n_expert, false) }

    /// `prefetch_expert` of the whole matrix, in `weights::will_need` steps: a cold GigaChat 4 prompt chunk took 12.3
    /// to 13.4 s instead of 18.9 to 19.7. A decode step calls it too often for that (its decode lost 5%).
    pub fn prefetch_expert_whole(&self, e: usize, n_expert: usize) { self.prefetch(e, n_expert, true) }

    #[cfg(target_os = "linux")]
    fn prefetch(&self, e: usize, n_expert: usize, whole: bool) {
        // A model that fits in RAM is read into the page cache at start (`weights::preload`) and stays there: once
        // those reads are queued the call would only cost its page-table walk, about 4 us per expert matrix.
        if crate::weights::preloaded() { return; }
        let sz = self.rows / n_expert * self.ty.row_bytes(self.cols as u64);
        // An expert with a VRAM slot runs from there: its host pages are not needed, and reading them would push
        // other experts out of the page cache.
        if dev::get().is_some_and(|d| d.lock().unwrap().resident(&self.data[e * sz..])) { return; }
        let a = self.data[e * sz..].as_ptr() as usize;
        if whole { return crate::weights::will_need(a, sz); }
        unsafe extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32; }
        let start = a & !4095;
        unsafe { madvise(start as *mut std::ffi::c_void, a + sz - start, 3) };
    }
    /// No madvise outside Linux (the MSVC linker has no such symbol, issue #21): the pages are read when touched.
    #[cfg(not(target_os = "linux"))]
    fn prefetch(&self, _e: usize, _n_expert: usize, _whole: bool) {}

    pub fn row_into(&self, r: usize, out: &mut [f32]) {
        let rb = self.ty.row_bytes(self.cols as u64);
        dequant_row(self.ty, &self.data[r * rb..(r + 1) * rb], out);
        if self.scale != 1.0 {
            for v in out.iter_mut() { *v *= self.scale; }
        }
    }

    /// y = W x
    /// The integer dot of the CPU path, when this matrix uses it. Integer Q8_K dots are several times faster than
    /// dequantising each row, and match llama.cpp's CPU path. `STRATA_CPU_REF=1` keeps the f32 reference for
    /// debugging and exact old numerics.
    fn int_dot(&self) -> Option<fn(&[u8], &[crate::cpu_moe::Q8K]) -> f32> {
        if (self.cpu || self.rows >= 512) && std::env::var_os("STRATA_CPU_REF").is_none() && self.cols % self.ty.block_elems() == 0 {
            crate::cpu_moe::int_dot(self.ty)
        } else {
            None
        }
    }

    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(y.len(), self.rows);
        if let (Some(i), Some(d)) = (self.gpu, dev::get()) {
            return d.lock().unwrap().gemv(i, x, y, (i == dev::STAGED).then_some((self.data, self.ty, self.rows, self.cols, self.scale)));
        }
        let rb = self.ty.row_bytes(self.cols as u64);
        let sc = self.scale;
        if let Some(dot) = self.int_dot() {
            let xq = crate::cpu_moe::quantize_q8k(x);
            y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
                for (k, o) in ys.iter_mut().enumerate() {
                    let r = c * 32 + k;
                    *o = dot(&self.data[r * rb..(r + 1) * rb], &xq) * sc;
                }
            });
            return;
        }
        if self.ty == GgmlType::F32 {
            let calc = |(r, o): (usize, &mut f32)| {
                let bytes = &self.data[r * rb..(r + 1) * rb];
                let mut s = 0.0f32;
                for (chunk, &xv) in bytes.chunks_exact(4).zip(x) {
                    s += f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * xv;
                }
                *o = s * sc;
            };
            if self.rows <= 64 {
                y.iter_mut().enumerate().for_each(calc);
            } else {
                y.par_iter_mut().enumerate().for_each(calc);
            }
            return;
        }
        let xq = q8_roundtrip(self.ty, self.cpu, x);
        let x = &xq[..];
        y.par_iter_mut().enumerate().for_each_init(
            || vec![0f32; self.cols],
            |tmp, (r, o)| {
                dequant_row(self.ty, &self.data[r * rb..(r + 1) * rb], tmp);
                *o = tmp.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() * sc;
            },
        );
    }
}

/// ggml quantises the activation to Q8_K (k-quants, IQ1/IQ2) or Q8_0 (Q8_0, IQ4_NL) before a quantised dot.
/// Reproduce that rounding so the f32 reference tracks llama.cpp; other types see the activation unchanged.
fn q8_roundtrip(ty: GgmlType, cpu: bool, x: &[f32]) -> Vec<f32> {
    use GgmlType::*;
    let mut out = x.to_vec();
    match ty {
        Q5K | IQ1M | IQ2XXS | IQ2XS | IQ2S if cpu => {
            for b in out.chunks_exact_mut(256) {
                let (mut amax, mut max) = (0f32, 0f32);
                for &v in b.iter() {
                    if v.abs() > amax { amax = v.abs(); max = v; }
                }
                if amax == 0.0 { b.fill(0.0); continue; }
                let iscale = -127.0 / max;
                for v in b.iter_mut() { *v = (iscale * *v).round_ties_even().min(127.0) / iscale; }
            }
        }
        Q5K | IQ1M | IQ2XXS | IQ2XS | IQ2S | Q8_0 | IQ4NL => {
            for b in out.chunks_exact_mut(32) {
                let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                if d == 0.0 { continue; }
                let dh = half::f16::from_f32(d).to_f32();
                for v in b.iter_mut() { *v = (*v / d).round() * dh; }
            }
        }
        _ => {}
    }
    out
}

/// Small F32/BF16 tensor fully dequantised.
pub fn vec_f32(g: &Gguf, name: &str) -> anyhow::Result<Vec<f32>> {
    let m = Mat::load(g, name)?;
    let mut v = vec![0f32; m.rows * m.cols];
    for r in 0..m.rows {
        m.row_into(r, &mut v[r * m.cols..(r + 1) * m.cols]);
    }
    Ok(v)
}

