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
    /// Scratch slot for experts that missed the VRAM cache: copied up per use, so the CPU never dequantises them.
    pub const STAGE: usize = 16 << 20;
    pub const STAGED: u32 = u32::MAX;
    /// Queries a piece of `Dev::attn_sel_rows`: its scratch grows with them.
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
    pub fn gpu_of(id: u32) -> usize { (id >> SHIFT) as usize }
    pub(crate) struct Part {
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
    /// Buffers of one NemoChonk recurrent layer on the first GPU (see `Dev::nemo_gdp_new`).
    pub struct NemoGdp { conv_w: Buf, a: Buf, dtb: Buf, norm: Buf, conv: Buf, state: Buf, work: Buf }
    #[derive(Default)]
    pub struct Dev {
        pub(crate) parts: Vec<Part>,
        pub ex: std::collections::HashMap<usize, usize>,
        pub exs: Vec<(u32, usize, u64, f32)>,
        uploaded: std::collections::HashMap<(usize, usize), u32>,
        slabs: std::collections::HashMap<(usize, usize), std::sync::Weak<SlabBuf>>,
        freed: std::sync::Arc<std::sync::atomic::AtomicUsize>,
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
        /// `mla_attn` key caches on the first GPU: caller key -> (buffer, rows uploaded).
        kv: std::collections::HashMap<usize, (Buf, usize)>,
        /// `gdn_prompt` states on the first GPU: caller key -> [s | conv] (f32).
        gdn: std::collections::HashMap<usize, Buf>,
        /// Use counts of expert matrices that missed, keyed like `ex` and halved with the slots' counts (see `admit`).
        seen: std::collections::HashMap<usize, f32>,
        /// Entries that are views of slots someone else owns (`pin`): never evicted or released here.
        pinned: std::collections::HashSet<usize>,
        /// Homes in host-visible memory for streamed experts (`--arena`, `set_expert_arena`), filled at load (`arena_fill`) or on
        /// first use.
        arena: Mutex<Arena>,
    }
    /// Streamed experts' homes in host memory the GPU copies from (`Backend::alloc_host_mapped`), so a staged expert
    /// goes to its slot by a GPU copy instead of a host memcpy into the staging ring. Blocks of up to `ARENA_BLOCK`,
    /// taken as experts arrive while the size cap and free RAM allow; an expert that does not fit keeps the old path.
    #[derive(Default)]
    pub(crate) struct Arena {
        /// (buffer, host address) per block; the last one fills.
        blocks: Vec<(Buf, usize)>,
        /// Bytes used in the last block, all blocks' bytes, experts (matrices) placed.
        used: usize, bytes: usize, n: usize,
        /// The size cap (bytes) and RAM reserve, decided at first use; None before.
        cap: Option<(usize, usize)>,
        /// No more blocks: the cap, RAM or the driver said no.
        full: bool,
    }
    /// An arena block's size: an expert matrix never spans two.
    const ARENA_BLOCK: usize = 1 << 30;
    /// Whether any expert lives in the arena: `arena_view` costs one load until then.
    static ARENA_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    /// Mapped-file address of an expert matrix -> (its host address in the arena, its bytes).
    static ARENA_MAP: LazyLock<std::sync::RwLock<std::collections::HashMap<usize, (usize, usize)>>> = LazyLock::new(Default::default);
    /// Bytes of staged experts copied to their slots from the arena (0) and from the host through the staging ring
    /// (1), for `STRATA_DS_PROF`.
    pub static STAGE_BYTES: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
    /// Nanoseconds the arena spent taking blocks from the driver (0) and filling homes (1).
    pub static ARENA_NS: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
    /// The arena's home of the matrix at `data` (an expert of the mapped file), when it has one: the CPU paths then
    /// read it there too, so its file pages are not needed in the page cache.
    pub fn arena_view(data: &[u8]) -> Option<&[u8]> {
        if !ARENA_ON.load(std::sync::atomic::Ordering::Relaxed) { return None; }
        let &(h, n) = ARENA_MAP.read().unwrap_or_else(|e| e.into_inner()).get(&(data.as_ptr() as usize))?;
        // SAFETY: arena blocks are never written after an expert is placed and live until `free`, which runs after
        // the model whose matrices point there is dropped.
        (n == data.len()).then(|| unsafe { std::slice::from_raw_parts(h as *const u8, n) })
    }
    /// (experts, bytes, cap) of the arena: matrices placed, bytes of its blocks, the size cap (0 before first use or
    /// off).
    pub fn arena_stats() -> (usize, usize, usize) {
        get().map_or((0, 0, 0), |d| { let d = d.lock().unwrap(); let a = d.arena.lock().unwrap(); (a.n, a.bytes, a.cap.map_or(0, |c| c.0)) })
    }
    /// Give the expert matrices `ms` (slices of the mapped file, in the order they should get homes) homes in the arena
    /// of the first GPU while it takes them (`Dev::arena_srcs`): at load, so every reader, the CPU's included, uses the
    /// arena from the first token and the file's pages of those experts are not read again. Returns (matrices, bytes)
    /// placed by this call; (0, 0) without a GPU path or arena.
    /// `read(i, home)` fills the home of `ms[i]` and returns true (a read from the file), else it is copied from
    /// `ms[i]`. Also returns which matrices got a home.
    pub fn arena_fill(ms: &[&[u8]], read: &(dyn Fn(usize, &mut [u8]) -> bool + Sync)) -> (usize, usize, Vec<bool>) {
        let mut homed = vec![false; ms.len()];
        let Some(d) = get() else { return (0, 0, homed) };
        let d = d.lock().unwrap();
        let Some(p) = d.parts.first() else { return (0, 0, homed) };
        let mut done = (0, 0);
        // A layer's worth at a time: the RAM check before each new block sees what the reads just took.
        for (c, at0) in ms.chunks(1024).zip((0..).step_by(1024)) {
            for (j, at) in d.arena_srcs_by(p, c, &|i, h| read(at0 + i, h)).into_iter().enumerate() {
                if at.is_some() { done = (done.0 + 1, done.1 + c[j].len()); homed[at0 + j] = true; }
            }
            if d.arena.lock().unwrap().full { break; }
        }
        (done.0, done.1, homed)
    }
    /// The arena's size cap in bytes, decided now if it was not yet (0: off, or no host-visible heap).
    pub fn arena_cap_bytes() -> usize {
        let Some(d) = get() else { return 0 };
        let d = d.lock().unwrap();
        let Some(p) = d.parts.first() else { return 0 };
        let mut a = d.arena.lock().unwrap();
        a.cap.get_or_insert_with(|| arena_cap(&*p.be)).0
    }
    /// The arena's cap as asked (`set_expert_arena`): 0 off, the default.
    static ARENA_WANT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    /// Let streamed experts have homes in the host-visible arena, up to `cap` bytes (`usize::MAX`: as many as fit; None:
    /// none, the default). `--arena` turns it on for NemoChonk. Takes effect where the arena's cap is not decided yet
    /// (at its first use).
    pub fn set_expert_arena(cap: Option<usize>) {
        ARENA_WANT.store(cap.unwrap_or(0), std::sync::atomic::Ordering::Relaxed);
    }
    /// Models alive that loaded with the arena (`ArenaUse`): their experts may be read from its homes.
    static ARENA_USERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    /// A model's hold on the arena (`arena_for_load`), given back when it drops.
    pub struct ArenaUse(());
    impl Drop for ArenaUse {
        fn drop(&mut self) { ARENA_USERS.fetch_sub(1, std::sync::atomic::Ordering::Relaxed); }
    }
    /// A model load's arena decision (`set_expert_arena` with `cap`), from a clean state: with no model alive that
    /// loaded with the arena, its blocks, homes and cap go and the new load decides afresh; the hold it returns
    /// (Some when `cap` is) keeps the arena for that model. While an earlier model still holds it, the new load gets
    /// no hold and no expert gets a new home: the earlier model keeps the homes it has, and its file stays mapped, so
    /// an address of another file can be no key of them (a second model of the same file reads the same homes).
    /// None without a GPU path.
    pub fn arena_for_load(cap: Option<usize>) -> Option<ArenaUse> {
        let d = get()?;
        let d = d.lock().unwrap();
        let mut a = d.arena.lock().unwrap();
        if ARENA_USERS.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            if cap.is_some() { crate::say!("arena: an earlier model holds the host-visible arena; this load adds no experts to it"); }
            a.full = true;
            return None;
        }
        *a = Arena::default();
        ARENA_ON.store(false, std::sync::atomic::Ordering::Relaxed);
        ARENA_MAP.write().unwrap_or_else(|e| e.into_inner()).clear();
        set_expert_arena(cap);
        cap?;
        ARENA_USERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(ArenaUse(()))
    }
    /// The RAM `--arena` keeps free (`gguf::arena_wanted`'s 6 GB to spare), checked before every block.
    const ARENA_RESERVE: usize = 6 << 30;
    /// The arena's size cap and RAM reserve: off unless `set_expert_arena` asked for it; then at most what it asked,
    /// the free bytes of the host-visible heap the driver reports less 1 GiB, and the available RAM less the reserve,
    /// which every later block checks again. 0 on another backend or where the driver reports no heap.
    fn arena_cap(be: &dyn Backend) -> (usize, usize) {
        let want = ARENA_WANT.load(std::sync::atomic::Ordering::Relaxed);
        if want == 0 || be.name() != "vulkan" { return (0, ARENA_RESERVE); }
        let (Some(heap), Some(avail)) = (be.host_heap_free(), crate::memory::available_ram()) else { return (0, ARENA_RESERVE) };
        (want.min(heap.saturating_sub(1 << 30)).min((avail as usize).saturating_sub(ARENA_RESERVE)), ARENA_RESERVE)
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
    /// Frees the GPUs and everything uploaded to them; the next `get` opens them again from the environment. For a
    /// server that changes models: call it once the model that used them is dropped.
    pub fn free() {
        // Runs from `Drop` too: after a worker panicked (a lost device) the locks are poisoned, and a second panic
        // here would abort the process instead of letting the first error end it.
        let mut on = OPEN.lock().unwrap_or_else(|e| e.into_inner());
        // The arena's blocks go with `DEV`: no matrix may point there after.
        ARENA_ON.store(false, std::sync::atomic::Ordering::Relaxed);
        ARENA_MAP.write().unwrap_or_else(|e| e.into_inner()).clear();
        set_expert_arena(None);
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

    pub(in crate::deepseek) struct Snapshot {
        slots: Vec<(u32, usize, u64, f32)>,
        now: u64,
        lookups: u64,
    }

    // A split can change the fused vs per-matrix decode path when an expert
    // moves to another card. Replay only a stable, fully allocated LRU pool.
    pub(in crate::deepseek) fn snapshot(min_bytes: usize) -> Result<Option<Snapshot>, ()> {
        let d = get().ok_or(())?.lock().unwrap();
        if d.parts.len() < 2 { return Ok(None); }
        if d.parts.iter().any(|p| p.budget.saturating_sub(p.bytes) >= min_bytes)
            || !d.pinned.is_empty() || std::env::var_os("STRATA_DS_LFU").is_some()
            || std::env::var_os("STRATA_DS_NOEVICT").is_some() { return Err(()); }
        Ok(Some(Snapshot { slots: d.exs.clone(), now: d.now, lookups: d.lookups }))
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

    /// The coldest slot `(position, gpu, uses)` on `gpu` (any GPU when None): the victim `Dev::admit` overwrites.
    fn coldest(slots: impl Iterator<Item = (usize, usize, f32)>, gpu: Option<usize>) -> Option<(usize, usize, f32)> {
        slots.filter(|s| gpu.is_none_or(|g| s.1 == g)).min_by(|a, b| a.2.total_cmp(&b.2))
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
        assert_eq!(coldest(slots.into_iter(), None), Some((1, 1, 1.0)));
        assert_eq!(coldest(slots.into_iter(), Some(0)), Some((2, 0, 2.0)));
        assert_eq!(coldest(slots.into_iter(), Some(3)), None);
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
        assert_eq!(super::reserve_vulkan_for(crate::nemochonk::ARCH, 1 << 18, 1024), 512 * mib + (220 << 10) * 1024 + (15 << 10) * (1 << 18));
        assert_eq!(super::reserve_vulkan_for("gemma4", 1 << 18, 1024), 0);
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
    fn heap_upload_keeps_host_bytes_when_the_model_exceeds_ram() {
        // A load-time repack lives on the heap; the CPU paths read it after the upload. With `fits_ram` false, `cold`
        // (MADV_DONTNEED) would zero-fill its pages.
        let empty = || Buf::new(0, 0, ());
        let mut d = Dev::default();
        d.parts.push(Part { be: crate::expert_cache::tests::copy_stub(|_, _| Ok(())), ts: vec![], x: empty(), y: empty(),
            stage: empty(), bytes: 0, budget: 1 << 30, room: 1 << 30, device: 0, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()), free_ts: Default::default() });
        let heap: Vec<u8> = (0..4usize << 20).map(|i| (i % 251) as u8 + 1).collect();
        crate::weights::NO_FIT.set(true);
        let id = d.upload_heap(&heap, GgmlType::F32, 1024, 1024, 1.0);
        crate::weights::NO_FIT.set(false);
        assert!(id.is_some());
        assert!(heap.iter().enumerate().all(|(i, &b)| b == (i % 251) as u8 + 1), "heap bytes dropped after the upload");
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
                d.parts.push(Part { be, ts, x: empty(), y: empty(), stage: empty(), bytes: 384, budget: 384, room: 0,
                    device, hits: 0, fills: 0, scr: Mutex::new(empty()), slots: Mutex::new(empty()), free_ts: Default::default() });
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
        let total: usize = free.iter().sum();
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
            let budget = capped_budget(budget, f, margin_of(i), reserve);
            let device = ids[i];
            crate::say!("GPU {device}: {:.0} MiB free, weight budget {:.0} MiB (margin {:.0}, reserve {:.0})",
                f as f64 / 1048576.0, budget as f64 / 1048576.0, margin_of(i) as f64 / 1048576.0, reserve as f64 / 1048576.0);
            // Room for the plain weights before moving on to the next GPU: what is free, less the expert cache and a margin.
            // `STRATA_DS_ROOM_GB` sets that room by hand (DeepSeek keeps a layer's plain weights on one GPU, so this
            // splits the layers between the cards).
            let room = std::env::var("STRATA_DS_ROOM_GB").ok().and_then(|v| v.parse::<f64>().ok())
                .map_or(f.saturating_sub(budget + (768 << 20)), |g| (g * 1e9) as usize);
            Some(Part { device, hits: 0, fills: 0, be, ts: vec![], x, y, stage, bytes: 0, budget, room, scr: Mutex::new(Buf::new(0, 0, ())), slots: Mutex::new(Buf::new(0, 0, ())), free_ts: FreeTs::new() })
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
        Some(Dev { parts, deepseek: layer_bytes.is_some(), ..Default::default() })
    }
    /// One buffer for sections of these byte sizes, and the offset of each (a multiple of 16): the part's scratch,
    /// grown when short. Not zeroed: every caller uploads a section or has a kernel write all of it before reading.
    /// The calls run one at a time under the `Dev` lock, and each reads its results back before returning.
    fn bytes_of<T: Copy>(v: &[T]) -> &[u8] { unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) } }
    fn sections(p: &Part, sizes: &[usize]) -> Option<(Buf, Vec<usize>)> {
        let mut n = 0;
        // 16-byte sections: float4 loads (deltanet_seq)
        let offs = sizes.iter().map(|s| { n += s.next_multiple_of(16); n - s.next_multiple_of(16) }).collect();
        let mut scr = p.scr.lock().unwrap();
        if scr.len() < n { *scr = p.be.alloc(n).ok()?; }
        Some((scr.clone(), offs))
    }
    impl Dev {
        fn reclaim(&mut self) {
            let n = self.freed.swap(0, std::sync::atomic::Ordering::Relaxed);
            if n > 0 && let Some(p) = self.parts.first_mut() {
                p.bytes = p.bytes.saturating_sub(n);
            }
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
                p.budget.saturating_sub(b)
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
        pub fn upload(&mut self, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32) -> Option<u32> {
            self.upload_any(data, ty, rows, cols, scale, false)
        }
        /// `upload` of bytes on the heap (a load-time repack): the CPU paths read them after the upload, so they are
        /// never dropped like the pages of a mapped file.
        pub fn upload_heap(&mut self, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32) -> Option<u32> {
            self.upload_any(data, ty, rows, cols, scale, true)
        }
        fn upload_any(&mut self, data: &[u8], ty: GgmlType, rows: usize, cols: usize, scale: f32, heap: bool) -> Option<u32> {
            let key = (data.as_ptr() as usize, data.len());
            if let Some(&id) = self.uploaded.get(&key) {
                return Some(id);
            }
            let d = self.pick(data.len());
            let id = self.upload_to(d, data, ty, rows, cols, scale, heap)?;
            self.uploaded.insert(key, id);
            Some(id)
        }
        pub(crate) fn tensor(&self, i: u32) -> &GpuTensor { &self.parts[gpu_of(i)].ts[(i & (1 << SHIFT) - 1) as usize] }
        /// Free the least recently used expert slots of GPU `d` until `bytes` are freed or none is left, for state
        /// that is allocated after the cache filled. The budget falls by the same amount, so the cache does not take
        /// the room back. Returns the bytes freed.
        pub fn release(&mut self, d: usize, bytes: usize) -> usize {
            if self.parts[d].be.sync().is_err() { return 0; }
            let mut old: Vec<(u64, usize)> = self.exs.iter().filter(|e| gpu_of(e.0) == d && !self.pinned.contains(&e.1)).map(|e| (e.2, e.1)).collect();
            old.sort_unstable();
            let mut freed = 0;
            for (_, k) in old {
                if freed >= bytes { break; }
                let p = self.ex.remove(&k).unwrap();
                let (i, ..) = self.exs.swap_remove(p);
                if p < self.exs.len() { self.ex.insert(self.exs[p].1, p); }
                self.pending.remove(&i);
                // The slot index stays taken: tensor ids are positions in `ts`.
                let t = &mut self.parts[d].ts[(i & (1 << SHIFT) - 1) as usize];
                freed += t.bytes();
                *t = GpuTensor::new(t.ty, 0, 0, Buf::new(0, 0, ()));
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
            let room = |p: &Part| (p.bytes + data.len() <= p.budget).then(|| p.budget - p.bytes);
            let pick = pref.filter(|&d| room(&self.parts[d]).is_some())
                .or_else(|| (0..self.parts.len()).filter_map(|d| room(&self.parts[d]).map(|r| (r, d))).max().map(|(_, d)| d));
            if !replay && let Some(d) = pick {
                let i = self.upload_on(d, data, ty, rows, cols, scale)?;
                self.parts[d].fills += 1;
                self.ex.insert(k, self.exs.len());
                self.exs.push((i, k, now, 1.0));
                return Some(i);
            }
            if !evict || self.parts.iter().all(|p| p.budget == 0) || data.len() > STAGE || std::env::var_os("STRATA_DS_NOEVICT").is_some() { return None; }
            let lfu = std::env::var_os("STRATA_DS_LFU").is_some();
            let Some(cutoff) = now.checked_sub(96).map(|n| n.min(before)) else { return Some(STAGED) };
            let matches = |id, key| {
                let t = self.tensor(id);
                t.ty == ty && t.rows == rows && t.cols == cols && !self.pinned.contains(&key)
            };
            let victim = if let Some(index) = victims.filter(|_| !lfu) {
                index.oldest((ty as u32, rows, cols), &self.exs, cutoff, matches)
            } else {
                self.exs.iter().enumerate().filter(|(_, e)| e.2 <= cutoff && matches(e.0, e.1))
                    .min_by(|(_, a), (_, b)| if lfu { a.3.total_cmp(&b.3).then(a.2.cmp(&b.2)) } else { a.2.cmp(&b.2) })
                    .map(|(p, _)| p)
            };
            let Some(p) = victim else { return Some(STAGED) };
            if lfu && self.exs[p].3 > 4.0 { return Some(STAGED); }
            let (i, old, _, _) = self.exs[p];
            if !replay && !self.refill(i, data, scale) { return Some(STAGED); }
            self.ex.remove(&old);
            self.ex.insert(k, p);
            self.exs[p] = (i, k, now, 1.0);
            Some(i)
        }
        fn refill(&mut self, i: u32, data: &[u8], scale: f32) -> bool {
            let (be, t) = (&self.parts[gpu_of(i)].be, self.tensor(i));
            if be.htod(data, &Buf::new(t.ptr, data.len(), ()), 0).is_err() { return false; }
            crate::weights::cold(data);
            self.parts[gpu_of(i)].ts[(i & (1 << SHIFT) - 1) as usize].scale = scale;
            self.parts[gpu_of(i)].fills += 1;
            self.pending.remove(&i);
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
            let now = self.now;
            // The coldest slot of each matrix's shape that is free to overwrite, on `gpu`: with several GPUs all the
            // matrices of the candidate end up on the GPU of the first one placed (resident or victim), so an expert's
            // GEMVs stay on one card.
            let victim = |s: &Self, ty: GgmlType, rows: usize, cols: usize, not: Option<usize>, gpu: Option<usize>| coldest(s.exs.iter().enumerate()
                .filter(|&(p, e)| e.2 + 96 <= now && Some(p) != not && !s.pinned.contains(&e.1) && { let t = s.tensor(e.0); t.ty == ty && t.rows == rows && t.cols == cols })
                .map(|(p, e)| (p, gpu_of(e.0), e.3)), gpu);
            let mut gpu = cands[i].iter().find_map(|m| self.ex.get(&(m.0.as_ptr() as usize)).map(|&p| gpu_of(self.exs[p].0)));
            let mut plan = vec![];
            for &(data, ty, rows, cols, _) in &cands[i] {
                if self.ex.contains_key(&(data.as_ptr() as usize)) { continue; }
                let (p, d, c) = victim(self, ty, rows, cols, plan.first().map(|&(p, _)| p), gpu)?;
                if count <= c + 1.0 { return None; }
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
            self.pinned.insert(k);
        }
        /// Drop the `pin` of the matrix at `data`.
        pub fn unpin(&mut self, data: &[u8]) {
            let k = data.as_ptr() as usize;
            if !self.pinned.remove(&k) { return; }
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
            let (b, ptrs) = self.weights(p, sides)?;
            let ts = sides.iter().flat_map(|s| s.iter()).zip(ptrs).map(|(m, a)| GpuTensor::new(m.ty, m.rows, m.cols, Buf::new(a, m.data.len(), ())).with_scale(m.scale)).collect();
            Some((b, ts))
        }
        /// The device addresses of the matrices of `sides`, in order. The staged ones are copied into one buffer (the
        /// first value; the caller keeps it until the results are read): one allocation for the chunk, because an
        /// allocation a matrix costs Vulkan over a millisecond each.
        pub(crate) fn weights(&self, p: &Part, sides: &[&[Mat]]) -> Option<(Buf, Vec<u64>)> {
            let pad = |m: &Mat| m.data.len().next_multiple_of(64);
            let all = || sides.iter().flat_map(|s| s.iter());
            let n: usize = all().filter(|m| m.gpu == Some(STAGED)).map(pad).sum();
            let b = if n == 0 { Buf::new(0, 0, ()) } else { p.be.alloc(n).ok()? };
            let mut off = 0;
            let ptrs = all().map(|m| Some(match m.gpu? {
                STAGED => { p.be.htod(m.data, &b, off).ok()?; off += pad(m); b.addr() + (off - pad(m)) as u64 }
                t => self.tensor(t).ptr,
            })).collect::<Option<Vec<_>>>()?;
            Some((b, ptrs))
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
            let (p, ne, nf, nl) = (&self.parts[d], gs.len(), downs[0].cols, downs[0].rows);
            if x.len() > p.x.len() / 4 || ne * nt * (2 * nf + nl) > p.y.len() / 4 - IDS { return None; }
            p.be.put(x, &p.x, 0).ok()?;
            let ((owned, ts), at) = (self.tensors(p, &[gs, us, downs])?, |i: usize| p.y.addr() + (4 * i) as u64);
            let mv = |w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize| if nt == 1 { p.be.gemv(w, x, y) } else { p.be.gemvn(w, x, xs, y, ys, nt) };
            let (cols, gu) = (gs[0].cols, ne * nt * nf);
            let refs: Vec<&GpuTensor> = ts.iter().collect();
            if nt > 1 || self.gemv_many(p, &refs[..2 * ne], p.x.addr(), 0, 2 * ne, at(0)).is_none() {
                for i in 0..ne {
                    mv(&ts[i], p.x.addr(), cols, at(i * nt * nf), nf).ok()?;
                    mv(&ts[ne + i], p.x.addr(), cols, at(gu + i * nt * nf), nf).ok()?;
                }
            }
            p.be.swiglu_clamp(at(0), at(gu), gu, lim).ok()?;
            if nt > 1 || self.gemv_many(p, &refs[2 * ne..], at(0), nf, 1, at(2 * gu)).is_none() {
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
            let w0 = ws.first()?;
            if p.be.name() != "cuda" || ws.len() > IDS || ws.iter().any(|w| w.ty != w0.ty || w.rows != w0.rows || w.cols != w0.cols || w.scale != 1.0) { return None; }
            let base = ws.iter().map(|w| w.ptr).min()?;
            let gcd = |mut a: u64, mut b: u64| { while b != 0 { (a, b) = (b, a % b); } a };
            let g = ws.iter().fold(0, |g, w| gcd(g, w.ptr - base)).max(1);
            let ids = ws.iter().map(|w| i32::try_from((w.ptr - base) / g).ok()).collect::<Option<Vec<_>>>()?;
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
            use crate::backend::GEMM_BM;
            gates.first()?;
            let d = batch_card(self.deepseek, gates.iter().chain(ups).chain(downs).map(|m| if m.scale == 1.0 { m.gpu } else { None }))?;
            let (p, nf, nl) = (&self.parts[d], downs[0].cols, downs[0].rows);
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
                if b.len() < 3 * SLOT { *b = p.be.alloc(3 * SLOT).ok().unwrap_or(Buf::new(0, 0, ())); }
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
                            if mats[i].gpu != Some(STAGED) { at_of[3 * i + side] = self.tensor(mats[i].gpu?).ptr; }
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
                    let (owned, ptrs) = self.weights(p, &sides)?;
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
        /// `k` of that token, router weight). Returns per token the weighted sum of these experts' down rows.
        /// The experts run in units of at most `MAX_PAIRS` pairs (an expert with more is split into runs of that many),
        /// each through the same activation rows: the GEMM of the
        /// ups, the clamped relu² (`Backend::relu_sqr`, `lim`), the GEMM of the downs, its weighted rows added to the
        /// sums (`moe_combine_seq`). So the scratch stays one unit's however long the chunk, and every expert of a
        /// prompt chunk can go into one call. Experts without a VRAM slot stream through the three staging slots (a
        /// unit with staged experts is one slot's group): where the copies run beside the GEMMs (`beside_overlaps`) a
        /// slot fills while the other two compute, elsewhere they queue in order. A staged expert goes up once a call (once
        /// a run when split).
        /// None when a matrix is on another GPU or scaled, the shapes differ, or a launch fails.
        pub fn relu2_chunk(&self, ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
            self.relu2_core(ups, downs, pairs, Rows::Host(x), k, lim, None)
        }
        /// `relu2_chunk` on device rows: the activations are `nt` rows at `x` on the first GPU, the sums go to `out`
        /// (`nt` rows of the latent width), queued without a readback.
        #[allow(clippy::too_many_arguments)]
        pub fn relu2_chunk_dev(&self, ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: u64, nt: usize, k: usize, lim: f32, out: &Buf) -> Option<()> {
            self.relu2_core(ups, downs, pairs, Rows::Dev { addr: x, nt }, k, lim, Some(out)).map(|_| ())
        }
        /// The arena addresses (`Arena`) of the staged matrices `ms` (distinct), None for one that goes through the
        /// staging ring. A matrix not there yet gets a home while the cap and free RAM allow (a new block is taken
        /// only with the RAM reserve still free after it), copied in by the host once. A matrix with a VRAM slot gets
        /// none: its lookups go by its file address, which a home would change.
        fn arena_srcs(&self, p: &Part, ms: &[&[u8]]) -> Vec<Option<u64>> { self.arena_srcs_by(p, ms, &|_, _| false) }
        /// `arena_srcs` where `read(i, home)` fills the home of `ms[i]` (from the file, say) and returns true, else the
        /// host copies it from `ms[i]`.
        fn arena_srcs_by(&self, p: &Part, ms: &[&[u8]], read: &(dyn Fn(usize, &mut [u8]) -> bool + Sync)) -> Vec<Option<u64>> {
            let mut a = self.arena.lock().unwrap();
            let (cap, reserve) = *a.cap.get_or_insert_with(|| arena_cap(&*p.be));
            if cap == 0 { a.full = true; }
            let dev_of = |a: &Arena, h: usize| a.blocks.iter().find(|(b, base)| h >= *base && h < base + b.len()).map(|(b, base)| b.addr() + (h - base) as u64);
            let (mut out, mut fills, mut homes) = (Vec::with_capacity(ms.len()), vec![], vec![]);
            {
                let map = ARENA_MAP.read().unwrap_or_else(|e| e.into_inner());
                for (i, &m) in ms.iter().enumerate() {
                    let k = m.as_ptr() as usize;
                    // A view of the arena already (`arena_view`), or a file address with a home.
                    if let Some(at) = dev_of(&a, k) { out.push(Some(at)); continue; }
                    if let Some(&(h, n)) = map.get(&k) && n == m.len() { out.push(dev_of(&a, h)); continue; }
                    let need = m.len().next_multiple_of(256);
                    if a.full || self.ex.contains_key(&k) || need > ARENA_BLOCK { out.push(None); continue; }
                    if a.blocks.last().is_none_or(|(b, _)| a.used + need > b.len()) {
                        let size = ARENA_BLOCK.min(cap.saturating_sub(a.bytes));
                        let ram = crate::memory::available_ram().map_or(0, |v| v as usize);
                        let t = std::time::Instant::now();
                        let block = if size >= need && ram >= size + reserve { p.be.alloc_host_mapped(size).ok().flatten() } else { None };
                        let Some((b, h)) = block else { a.full = true; out.push(None); continue; };
                        ARENA_NS[0].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                        a.blocks.push((b, h as usize));
                        (a.bytes, a.used) = (a.bytes + size, 0);
                    }
                    let (b, base) = a.blocks.last().unwrap();
                    let (h, at) = (base + a.used, b.addr() + a.used as u64);
                    (a.used, a.n) = (a.used + need, a.n + 1);
                    fills.push((i, m, h));
                    homes.push((k, (h, m.len())));
                    out.push(Some(at));
                }
            }
            drop(a);
            // SAFETY: each home is `m.len()` bytes of a live block that nothing else reads or writes yet.
            let t = std::time::Instant::now();
            fills.par_iter().for_each(|&(i, m, h)| {
                let home = unsafe { std::slice::from_raw_parts_mut(h as *mut u8, m.len()) };
                if !read(i, home) { home.copy_from_slice(m); }
            });
            ARENA_NS[1].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            if !homes.is_empty() {
                ARENA_MAP.write().unwrap_or_else(|e| e.into_inner()).extend(homes);
                ARENA_ON.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            out
        }
        /// `relu2_chunk` with the activations on the host or at a device address (`Rows`), the sums read back or left
        /// in `out`.
        #[allow(clippy::too_many_arguments)]
        fn relu2_core(&self, ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: Rows, k: usize, lim: f32, out: Option<&Buf>) -> Option<Vec<f32>> {
            use crate::backend::GEMM_BM;
            const MAX_PAIRS: usize = 8192;
            let t0 = std::time::Instant::now();
            let ne = ups.len();
            if ne == 0 || downs.len() != ne || pairs.len() != ne { return None; }
            let d = batch_card(self.deepseek, ups.iter().chain(downs).map(|m| if m.scale == 1.0 { m.gpu } else { None }))?;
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
            let staged = |i: usize| sides.iter().map(|s| { let m = &s[its[i].0]; if m.gpu == Some(STAGED) { m.data.len().next_multiple_of(256) } else { 0 } }).sum::<usize>();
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
            // The staged matrices' homes in the arena (first GPU only): those go to their slots by a GPU copy.
            let homes: std::collections::HashMap<usize, u64> = if ng > 0 && d == 0 {
                let mut ms: Vec<&[u8]> = its.iter().flat_map(|&(i, _)| sides.map(|s| s[i])).filter(|m| m.gpu == Some(STAGED)).map(|m| m.data).collect();
                ms.sort_by_key(|m| m.as_ptr() as usize);
                ms.dedup_by_key(|m| m.as_ptr() as usize);
                ms.iter().zip(self.arena_srcs(p, &ms)).filter_map(|(m, at)| Some((m.as_ptr() as usize, at?))).collect()
            } else { Default::default() };
            // Per unit: the weights' addresses, and the copies of its slot group (from the host, or from the arena).
            let mut at_of = vec![0u64; 2 * its.len()];
            let mut copies: Vec<Vec<(&[u8], Option<u64>, usize)>> = vec![vec![]; ng];
            for (u, &(a, b)) in units.iter().enumerate() {
                let mut off = 0;
                for &i in &order[a..b] {
                    for (side, m) in sides.iter().map(|s| &s[its[i].0]).enumerate() {
                        if m.gpu != Some(STAGED) { at_of[2 * i + side] = self.tensor(m.gpu?).ptr; continue; }
                        let at = (group[u]? % 3) * SLOT + off;
                        at_of[2 * i + side] = slots.as_ref()?.addr() + at as u64;
                        copies[group[u]?].push((m.data, homes.get(&(m.data.as_ptr() as usize)).copied(), at));
                        off += m.data.len().next_multiple_of(256);
                    }
                }
            }
            // Device tables: per unit its up tiles, then its down tiles [weights, first pair | pairs << 32] (pairs counted
            // from the unit's first); per pair its token; per unit and (token, slot) the router weight and the pair in the
            // unit (weight 0: another unit's).
            let (mut tiles, mut xrow, mut meta) = (vec![], vec![], vec![]);  // meta: first up tile, tiles a side, first pair, pairs
            for &(a, b) in &units {
                let t0 = tiles.len() / 2;
                for side in 0..2 {
                    let mut m0 = 0;
                    for &i in &order[a..b] {
                        let ps = its[i].1;
                        for at in (0..ps.len()).step_by(GEMM_BM) {
                            tiles.extend([at_of[2 * i + side], (m0 + at) as u64 | (GEMM_BM.min(ps.len() - at) as u64) << 32]);
                        }
                        m0 += ps.len();
                    }
                }
                let pn: usize = order[a..b].iter().map(|&i| its[i].1.len()).sum();
                meta.push((t0, (tiles.len() / 2 - t0) / 2, xrow.len(), pn));
                for &i in &order[a..b] { xrow.extend(its[i].1.iter().map(|&(t, ..)| t as i32)); }
            }
            let (ints, nu, np) = (2 * tiles.len(), units.len(), xrow.len());
            if np == 0 { return None; }
            let (mut wts, mut inv) = (vec![0f32; nu * nt * k], vec![0i32; nu * nt * k]);
            for (u, &(a, b)) in units.iter().enumerate() {
                let mut m = 0;
                for &i in &order[a..b] {
                    for &(t, j, w) in its[i].1 {
                        (wts[(u * nt + t) * k + j], inv[(u * nt + t) * k + j]) = (w, m);
                        m += 1;
                    }
                }
            }
            let maxp = meta.iter().map(|m| m.3).max().unwrap_or(0);
            // The part's scratch: the tables, then the sums (zeroed; none when they go to `out`), a unit's activation
            // rows and its down rows.
            let (sb, o) = sections(p, &[4 * (ints + np + 2 * nu * nt * k), if out.is_some() { 0 } else { 4 * nt * nl }, 4 * maxp * nf, 4 * maxp * nl])?;
            let xb = match x { Rows::Host(x) if x.len() > p.x.len() / 4 => Some(p.be.alloc(4 * x.len()).ok()?), _ => None };
            let xa = match x { Rows::Host(_) => xb.as_ref().unwrap_or(&p.x).addr(), Rows::Dev { addr, .. } => addr };
            let (ia, ya) = (|i: usize| sb.addr() + 4 * i as u64, |i: usize| sb.addr() + o[i] as u64);
            if let Rows::Host(x) = x { p.be.put(x, xb.as_ref().unwrap_or(&p.x), 0).ok()?; }
            // The sums: in the scratch, or in the caller's rows.
            let sum = out.map_or(ya(1), |b| b.addr());
            p.be.put(&tiles, &sb, 0).ok()?;
            p.be.put(&xrow, &sb, ints).ok()?;
            p.be.put(&wts, &sb, ints + np).ok()?;
            p.be.put(&inv, &sb, ints + np + nu * nt * k).ok()?;
            // The sums start at zero, cleared on the device rather than uploaded.
            p.be.memset(&Buf::new(sum, 4 * nt * nl, out.cloned().unwrap_or_else(|| sb.clone()))).ok()?;
            let t1 = std::time::Instant::now();
            let ((ut, ur, uc), (dt, dr, dc)) = (shape(&ups[0]), shape(&downs[0]));
            let run = |u: usize| -> Option<()> {
                let (t0, nn, p0, pn) = meta[u];
                if nn == 0 { return Some(()); }
                p.be.gemm(ut, ur, uc, ia(4 * t0), nn, xa, uc, nt, ia(ints + p0), ya(2), nf, 0).ok()?;
                p.be.relu_sqr(ya(2), pn * nf, lim).ok()?;
                p.be.gemm(dt, dr, dc, ia(4 * (t0 + nn)), nn, ya(2), nf, pn, 0, ya(3), nl, 0).ok()?;
                let w0 = ints + np + u * nt * k;
                p.be.moe_combine_seq(sum, ya(3), ia(w0), ia(w0 + nu * nt * k), k, 0, 0, nl, nt).ok()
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
                        if st < ng {
                            for &(d, home, off) in &copies[st] {
                                match home {
                                    Some(h) => p.be.dtod_side(&Buf::new(h, d.len(), ()), 0, sl, off, d.len())?,
                                    None => p.be.htod(d, sl, off)?,
                                }
                                STAGE_BYTES[home.is_none() as usize].fetch_add(d.len() as u64, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        Ok(())
                    }));
                    // Joined also when a step failed (a backend without `relu_sqr`, CUDA and HIP, fails the first unit),
                    // so no copy is left running into the slots.
                    p.be.beside_join().ok()?;
                    steps.ok()?;
                }
            }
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
        /// Attention of a prompt chunk over one K/V head on the first GPU (`Backend::attn_sel`): `q` [t][nh][hd] over the
        /// rows idx[t * ns ..] (the first cnt[t]) of `k` and `v`, f32 rows of `hd` whose values are on the f16 grid. The
        /// rows stay on the card as f16 under `key` (`kv_rows_f16`), the queries go in pieces of `PIECE`. Returns
        /// [t][nh][hd]; None when the backend's caches are not plain f16 or it lacks the kernel.
        #[allow(clippy::too_many_arguments)]
        pub fn attn_sel_rows(&mut self, key: usize, new: usize, k: &[f32], v: &[f32], q: &[f32], idx: &[u32], cnt: &[i32], nh: usize, hd: usize) -> Option<Vec<f32>> {
            let nt = cnt.len();
            let be = &self.parts.first()?.be;
            if nt == 0 || idx.len() % nt != 0 || q.len() != nt * nh * hd || be.kv_words(k.len(), hd) != k.len() || be.kv_words_v(v.len(), hd) != v.len() { return None; }
            let mut t = std::time::Instant::now();
            let (ka, va) = self.kv_rows_f16(key, new, k, v, hd)?;
            let (p, ns, row) = (&self.parts[0], idx.len() / nt, nh * hd);
            let mut out = Vec::with_capacity(q.len());
            for t0 in (0..nt).step_by(PIECE) {
                let m = PIECE.min(nt - t0);
                let (b, o) = sections(p, &[4 * m * row, 4 * m * ns, 4 * m, 4 * m * row])?;
                p.be.put(&q[t0 * row..(t0 + m) * row], &b, 0).ok()?;
                p.be.put(&idx[t0 * ns..(t0 + m) * ns], &b, o[1] / 4).ok()?;
                p.be.put(&cnt[t0..t0 + m], &b, o[2] / 4).ok()?;
                attp(2, &mut t, &*p.be, true);
                let a = |i: usize| b.addr() + o[i] as u64;
                p.be.attn_sel(a(0), ka, va, a(1), a(2), a(3), m, nh, 1, hd, ns, 1.0 / (hd as f32).sqrt()).ok()?;
                attp(3, &mut t, &*p.be, true);
                trip();
                out.extend(p.be.get::<f32>(&b, o[3] / 4, m * row).ok()?);
                attp(4, &mut t, &*p.be, false);
            }
            Some(out)
        }
        /// Device copy of one NemoChonk recurrent layer's state and small weights (`nemo_gdp_step`), on the first GPU.
        /// `conv_w` is `[channel][tap]`; `a`, `dtb` and `norm` are the layer's f32 vectors.
        pub fn nemo_gdp_new(&self, conv_w: &[f32], a: &[f32], dtb: &[f32], norm: &[f32], conv_len: usize, state_len: usize, work_len: usize) -> Option<NemoGdp> {
            let p = self.parts.first()?;
            let up = |v: &[f32]| -> Option<Buf> { let b = p.be.alloc(4 * v.len()).ok()?; p.be.put(v, &b, 0).ok()?; Some(b) };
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
        pub fn nemo_moe_chunk_in_dev(&self, gate: &Mat, lat: &Mat, up_sh: &Mat, down_sh: &Mat, xr: u64, xc: u64, nt: usize, lim: f32, lg: u64, la: u64, sh: u64) -> Option<()> {
            let p = self.parts.first()?;
            let all = [*gate, *lat, *up_sh, *down_sh];
            if all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (ne, nl, nu, nd) = (gate.rows, lat.rows, up_sh.rows, down_sh.rows);
            if nt <= 4 || lat.cols != gate.cols || up_sh.cols != gate.cols || down_sh.cols != nu { return None; }
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * nt * nu) { *sc = None; *sc = Some(p.be.alloc(4 * nt * nu).ok()?); }
            let act = sc.as_ref()?.addr();
            let (owned, ts) = self.tensors(p, &[&all[..]])?;
            p.be.gemm_dense(&ts[0], nt, xr, gate.cols, lg, ne, 0).ok()?;
            p.be.gemm_dense(&ts[1], nt, xr, lat.cols, la, nl, 0).ok()?;
            p.be.gemm_dense(&ts[2], nt, xc, up_sh.cols, act, nu, 0).ok()?;
            p.be.relu_sqr(act, nt * nu, lim).ok()?;
            p.be.gemm_dense(&ts[3], nt, act, nu, sh, nd, 0).ok()?;
            // All four matrices are resident: `owned` holds no staged copy the launches would read.
            drop(owned);
            Some(())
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
        /// None unless all seven matrices are in VRAM on the first GPU.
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
            p.be.nemo_conv_state(qkv, g.conv.addr(), ch, nt).ok()?;
            p.be.nemo_gdp_scan(mixed, al, be, gt, g.dtb.addr(), g.a.addr(), g.norm.addr(), g.state.addr(), rd, h, dk, dv, r, nt, ch, 1.0 / (dk as f32).sqrt(), eps, dmin).ok()?;
            if nt <= 4 { p.be.gemvn(&ts[6], rd, o.cols, ya, o.rows, nt).ok()?; } else { p.be.gemm_dense(&ts[6], nt, rd, o.cols, ya, o.rows, 0).ok()?; }
            trip();
            let y = p.be.get(sc.as_ref()?, (ya - base) as usize / 4, nt * o.rows).ok();
            drop(owned);
            y
        }
        /// `nemo_gdp_chunk` queued on device rows, without an upload or a readback: the block input is `nt` rows of `n_in`
        /// floats at `x`, the output `nt` rows of `o.rows` floats go to `y`. The intermediates live in `nemo_scratch`.
        #[allow(clippy::too_many_arguments)]
        pub fn nemo_gdp_chunk_dev(&self, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, x: u64, y: u64, n_in: usize, nt: usize, h: usize, dk: usize, dv: usize, r: usize, eps: f32, dmin: Option<f32>) -> Option<()> {
            let p = self.parts.first()?;
            let all: Vec<Mat> = ms.iter().map(|m| **m).chain([*o]).collect();
            if nt == 0 || all.iter().any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
            let (owned, ts) = self.tensors(p, &[&all])?;
            let ch = h * (dk + r * (dk + dv));
            // Scratch floats: qkv, conv out, alpha, beta, gate, read (each a block of nt rows).
            let sizes = [ch, ch, h, r * h, h * dv, h * dv];
            let total: usize = sizes.iter().map(|s| s * nt).sum();
            let mut sc = self.nemo_scratch.lock().unwrap();
            if sc.as_ref().is_none_or(|b| b.len() < 4 * total) { *sc = None; *sc = Some(p.be.alloc(4 * total).ok()?); }
            let base = sc.as_ref()?.addr();
            let mut at = [0u64; 6];
            let mut off = 0u64;
            for (i, s) in sizes.iter().enumerate() { at[i] = base + 4 * off; off += (s * nt) as u64; }
            let [qkv, mixed, al, be, gt, rd] = at;
            let outs = [(qkv, ch), (qkv + 4 * (h * dk) as u64, ch), (qkv + 4 * (h * dk * (1 + r)) as u64, ch), (al, h), (be, r * h), (gt, h * dv)];
            for (i, (yo, st)) in outs.iter().enumerate() {
                if nt <= 4 { p.be.gemvn(&ts[i], x, n_in, *yo, *st, nt).ok()?; } else { p.be.gemm_dense(&ts[i], nt, x, n_in, *yo, *st, 0).ok()?; }
            }
            p.be.nemo_conv_chunk(qkv, g.conv.addr(), g.conv_w.addr(), mixed, ch, nt, h * (1 + r)).ok()?;
            p.be.nemo_conv_state(qkv, g.conv.addr(), ch, nt).ok()?;
            p.be.nemo_gdp_scan(mixed, al, be, gt, g.dtb.addr(), g.a.addr(), g.norm.addr(), g.state.addr(), rd, h, dk, dv, r, nt, ch, 1.0 / (dk as f32).sqrt(), eps, dmin).ok()?;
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
        pub fn rows_sets(&self, ms: &[(Mat, usize)], x: &[f32], n: usize) -> Option<Vec<f32>> {
            let (d, cols) = (self.part_of(&ms.first()?.0)?, ms[0].0.cols);
            if ms.iter().any(|(m, j)| self.part_of(m) != Some(d) || m.gpu == Some(STAGED) || m.cols != cols || (j + 1) * n * cols > x.len()) { return None; }
            let p = &self.parts[d];
            if n <= 4 || x.len() > p.x.len() / 4 || ms.iter().map(|m| n * m.0.rows).sum::<usize>() > p.y.len() / 4 { return None; }
            p.be.put(x, &p.x, 0).ok()?;
            let mut yo = 0;
            for (m, j) in ms {
                p.be.gemm_dense(self.tensor(m.gpu?), n, p.x.addr() + (4 * j * n * cols) as u64, cols, p.y.addr() + 4 * yo as u64, m.rows, 0).ok()?;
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
        /// The buffer under `key` on GPU `d` for `n` rows of `per` bytes (`rows_on`, `kv_rows_f16`): kept when it holds
        /// them, else allocated anew. Returns the first row to upload: `new`, or an earlier one not yet up, or 0 for a
        /// new buffer. The rows from there on count as stale until the caller's copy is through.
        fn rows_room(&mut self, d: usize, key: usize, new: usize, n: usize, per: usize) -> Option<usize> {
            let from = match self.kv.get(&key) {
                Some((b, f)) if b.len() >= n * per => (*f).min(new),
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
        /// The f16 copies of K and V rows (`hd` f32 values a row, already on the f16 grid, so the copy is exact) that stay
        /// on the first GPU under `key`: one allocation, K rows then as many V rows, so K and V move and fail together.
        /// The rows from `new` on (and any not yet uploaded) go up, the ones before are taken as unchanged since the
        /// last call. Returns the addresses of the K and the V rows.
        fn kv_rows_f16(&mut self, key: usize, new: usize, k: &[f32], v: &[f32], hd: usize) -> Option<(u64, u64)> {
            if hd == 0 || v.len() != k.len() || k.len() % hd != 0 { return None; }
            let (n, rb) = (k.len() / hd, 2 * hd);
            let from = self.rows_room(0, key, new, n, 2 * rb)?;
            let be = &self.parts[0].be;
            let (b, f) = self.kv.get_mut(&key)?;
            let cap = b.len() / (2 * rb);
            if from < n {
                let half = |x: &[f32]| x[from * hd..].iter().map(|&x| half::f16::from_f32(x).to_bits()).collect::<Vec<u16>>();
                be.htod(bytes_of(&half(k)), b, from * rb).ok()?;
                be.htod(bytes_of(&half(v)), b, (cap + from) * rb).ok()?;
            }
            *f = n;
            Some((b.addr(), b.addr() + (cap * rb) as u64))
        }
        /// Forget the rows kept on the card under `keys` (`rows_on`, `kv_rows_f16`) and free their VRAM: their owner was
        /// reset or dropped.
        pub fn forget_rows(&mut self, keys: &[usize]) {
            for k in keys { self.kv.remove(k); }
        }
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
        /// on the card under `key` as in `rows_on_card`): [t][key]. `f16_keys`: the keys are on the f16 grid
        /// (`Backend::idx_score_f16_keys`).
        pub fn idx_score(&mut self, key: usize, new: usize, ik: &[f32], q: &[f32], w: &[f32], nh: usize, hd: usize, f16_keys: bool) -> Option<Vec<f32>> {
            // Vulkan's kernel takes 1 to 4 heads (NemoChonk has 4): with more (GigaChat 4) the rows are not put up for
            // nothing.
            if self.parts.first()?.be.name() == "vulkan" && !(1..=4).contains(&nh) { return None; }
            let kaddr = self.rows_on_card(key, new, bytes_of(ik), 4 * hd)?;
            let be = &self.parts[0].be;
            let (nt, nk) = (w.len() / nh, ik.len() / hd);
            let (b, o) = sections(&self.parts[0], &[4 * q.len(), 4 * w.len(), 4 * nt * nk])?;
            be.put(q, &b, 0).ok()?;
            be.put(w, &b, o[1] / 4).ok()?;
            let a = |i: usize| b.addr() + o[i] as u64;
            let mut t = std::time::Instant::now();
            if f16_keys { be.idx_score_f16_keys(a(0), a(1), kaddr, a(2), nt, nk, nh, hd) } else { be.idx_score(a(0), a(1), kaddr, a(2), nt, nk, nh, hd) }.ok()?;
            attp(0, &mut t, &**be, true);
            trip();
            let r = be.get(&b, o[2] / 4, nt * nk).ok();
            attp(1, &mut t, &**be, false);
            r
        }
        /// NemoChonk's prompt attention past `top` keys with no readback but its output (`STRATA_NEMO_NOGPUSEL` turns it
        /// off; the scores stay on cooperative matrices unless `STRATA_NEMO_IDXSCORE=f32`): the indexer scores (`Backend::idx_score`, blocks of queries that keep them under 128 MB), the key
        /// selection (`Backend::idx_select`: the host path's order and tie-break on the same scores, so the same keys as
        /// `idx_score` followed by the host pick) and the attention over the picked rows (`Backend::attn_sel`, f16 K/V
        /// rows as in `attn_sel_rows`), all on the card. `ik` the indexer keys (rows of `id`, under `ikey` as in
        /// `idx_score`), `k`/`v` the cache rows (under `kvkey`), all up to the chunk's last position; the rows from `p0`
        /// on are new. `q` [t][nh][hd], `iq` [t][ih][id], `w` [t][ih] already scaled. Returns [t][nh][hd]; None when
        /// a kernel refuses (nothing is changed but the rows on the card, which the old path uses as they are).
        #[allow(clippy::too_many_arguments)]
        pub fn idx_attn_rows(&mut self, ikey: usize, kvkey: usize, p0: usize, ik: &[f32], k: &[f32], v: &[f32], q: &[f32], iq: &[f32], w: &[f32], nh: usize, hd: usize, ih: usize, id: usize, top: usize) -> Option<Vec<f32>> {
            let be = &self.parts.first()?.be;
            if be.name() != "vulkan" || !(1..=4).contains(&ih) || ih == 0 || id == 0 || hd == 0 || top == 0 { return None; }
            let nt = w.len() / ih;
            let nk = ik.len() / id;
            if nt == 0 || nk != p0 + nt || q.len() != nt * nh * hd || iq.len() != nt * ih * id || k.len() != nk * hd
                || be.kv_words(k.len(), hd) != k.len() || be.kv_words_v(v.len(), hd) != v.len() { return None; }
            let kaddr = self.rows_on_card(ikey, p0, bytes_of(ik), 4 * id)?;
            let mut t = std::time::Instant::now();
            let (ka, va) = self.kv_rows_f16(kvkey, p0, k, v, hd)?;
            let (p, row) = (&self.parts[0], nh * hd);
            let block = ((32usize << 20) / nk).max(1).min(nt);
            let piece = PIECE.min(nt);
            let (b, o) = sections(p, &[4 * iq.len(), 4 * w.len(), 4 * nt * top, 4 * nt, 4 * block * nk, 4 * piece * row, 4 * piece * row])?;
            let a = |i: usize| b.addr() + o[i] as u64;
            p.be.put(iq, &b, 0).ok()?;
            p.be.put(w, &b, o[1] / 4).ok()?;
            attp(2, &mut t, &*p.be, true);
            // Queries before `sel` see at most `top` keys: idx_select keeps all of them without reading a score.
            let sel = top.saturating_sub(p0).min(nt);
            p.be.idx_select(a(4), a(2), a(3), sel, p0, p0 + sel, top, top).ok()?;
            for s0 in (sel..nt).step_by(block) {
                let s1 = (s0 + block).min(nt);
                p.be.idx_score_f16_keys(a(0) + (4 * s0 * ih * id) as u64, a(1) + (4 * s0 * ih) as u64, kaddr, a(4), s1 - s0, p0 + s1, ih, id).ok()?;
                attp(0, &mut t, &*p.be, true);
                p.be.idx_select(a(4), a(2) + (4 * s0 * top) as u64, a(3) + (4 * s0) as u64, s1 - s0, p0 + s0, p0 + s1, top, top).ok()?;
                attp(5, &mut t, &*p.be, true);
            }
            let mut out = Vec::with_capacity(q.len());
            for t0 in (0..nt).step_by(piece) {
                let m = piece.min(nt - t0);
                p.be.put(&q[t0 * row..(t0 + m) * row], &b, o[5] / 4).ok()?;
                attp(2, &mut t, &*p.be, true);
                p.be.attn_sel(a(5), ka, va, a(2) + (4 * t0 * top) as u64, a(3) + (4 * t0) as u64, a(6), m, nh, 1, hd, top, 1.0 / (hd as f32).sqrt()).ok()?;
                attp(3, &mut t, &*p.be, true);
                trip();
                out.extend(p.be.get::<f32>(&b, o[6] / 4, m * row).ok()?);
                attp(4, &mut t, &*p.be, false);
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
/// `Dev::attn_sel_rows` on the open GPU path (None without one).
#[allow(clippy::too_many_arguments)]
pub fn attn_sel_rows(key: usize, new: usize, k: &[f32], v: &[f32], q: &[f32], idx: &[u32], cnt: &[i32], nh: usize, hd: usize) -> Option<Vec<f32>> {
    dev::get()?.lock().unwrap().attn_sel_rows(key, new, k, v, q, idx, cnt, nh, hd)
}
/// `Dev::forget_rows` on the GPU path if it is open (it is not opened for this). Runs from `Drop`, so a poisoned
/// lock is taken over instead of panicking again.
pub fn forget_rows(keys: &[usize]) {
    if let Some(d) = dev::opened() { d.lock().unwrap_or_else(|e| e.into_inner()).forget_rows(keys) }
}
/// The arena of streamed experts (`--arena`): its switch, and its counters for tests and `STRATA_DS_PROF`.
pub use dev::{ARENA_NS, ArenaUse, STAGE_BYTES, arena_cap_bytes, arena_fill, arena_for_load, arena_stats, set_expert_arena};
/// `Dev::relu2_chunk` on the open GPU path (None without one).
pub fn relu2_chunk(ups: &[Mat], downs: &[Mat], pairs: &[Vec<(usize, usize, f32)>], x: &[f32], k: usize, lim: f32) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().relu2_chunk(ups, downs, pairs, x, k, lim))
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
        let sc = m.scale;
        // Q6_K, Q3_K and Q2_K: the one-row 4-activation kernels win below 8 activations (measured at 4, DeepSeek-V3 shapes,
        // 12 threads: Q6_K 30.4 against 43.6 ms, Q2_K 16.0 against 22.5 ms).
        let x8 = m.rows % 8 == 0 && match m.ty { GgmlType::Q4K | GgmlType::Q8_0 => true, GgmlType::Q6K | GgmlType::Q3K | GgmlType::Q2K => n >= 8, _ => false };
        by_row.par_chunks_mut(32 * n).enumerate().for_each(|(c, o)| {
            if x8 && crate::cpu_moe::rows_x8(m.ty, &m.data[c * 32 * rb..][..o.len() / n * rb], rb, &xq, sc, o) { return; }
            for (k, o) in o.chunks_exact_mut(n).enumerate() {
                let w = &m.data[(c * 32 + k) * rb..(c * 32 + k + 1) * rb];
                let mut t = 0;
                if let Some(dot4) = dot4 {
                    while t + 4 <= n {
                        let v4 = dot4(w, [&xq[t], &xq[t + 1], &xq[t + 2], &xq[t + 3]]);
                        for j in 0..4 { o[t + j] = v4[j] * sc; }
                        t += 4;
                    }
                }
                for t in t..n { o[t] = dot(w, &xq[t]) * sc; }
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
    if let Some(y) = dev::get().filter(|_| ms.iter().all(|m| m.0.gpu.is_some())).and_then(|d| d.lock().unwrap().rows_sets(ms, x, n)) { return y; }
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
/// `STRATA_DS_PROF=2` split of the prompt attention past `idx_top_k` keys, ns: score kernel, score readback, K/V/query
/// uploads, attention kernel, attention readback, GPU key selection. The kernels are timed by a wait after them.
pub static ATTP_T: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
pub fn prof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("STRATA_DS_PROF").is_some_and(|v| v == "2"))
}
fn attp(i: usize, t: &mut std::time::Instant, be: &dyn crate::backend::Backend, wait: bool) {
    if !prof_on() { return; }
    if wait { let _ = be.sync(); }
    let n = std::time::Instant::now();
    ATTP_T[i].fetch_add((n - *t).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    *t = n;
}
fn trip() { TRIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed); }
pub static EX_LOOKUPS: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
pub fn gpu_bytes() -> usize { dev::get().map_or(0, |d| d.lock().unwrap().bytes()) }
/// Expert-budget bytes not yet used (0 without a GPU).
pub fn budget_left() -> usize { dev::get().map_or(0, |d| d.lock().unwrap().budget_left()) }
/// Page-lock `data` (a range of the mapped model file) for the first GPU's DMA (`Backend::pin_host`), so staged
/// copies from it skip the pinned ring. False without a GPU or when the backend cannot.
pub fn pin_host(data: &[u8]) -> bool {
    dev::get().is_some_and(|d| d.lock().unwrap().parts.first().is_some_and(|p| p.be.pin_host(data).unwrap_or(false)))
}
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
/// `Dev::idx_score` on the first GPU. None without a GPU or when the backend has no such kernel.
pub fn idx_score(key: usize, new: usize, ik: &[f32], q: &[f32], w: &[f32], nh: usize, hd: usize) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().idx_score(key, new, ik, q, w, nh, hd, false))
}
/// `idx_score` for keys on the f16 grid (NemoChonk's indexer cache: `Backend::idx_score_f16_keys`).
pub fn idx_score_f16_keys(key: usize, new: usize, ik: &[f32], q: &[f32], w: &[f32], nh: usize, hd: usize) -> Option<Vec<f32>> {
    dev::get().and_then(|d| d.lock().unwrap().idx_score(key, new, ik, q, w, nh, hd, true))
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
/// scratch on the card there; CUDA and HIP have neither. 0 for the others.
pub fn reserve_vulkan_for(arch: &str, ctx: usize, chunk: usize) -> usize {
    match arch {
        // Computed from the buffers of the prompt path, with a quarter on top: a chunk token takes 172 KB in the
        // recurrent layer's scratch (`nemo_gdp_chunk`, 3072 x 16896 channels) and a few KB in the routed experts'
        // sums and tables (`relu2_chunk`, whose GEMM scratch is bounded by its units); fixed are the experts' three
        // 64 MB staging slots, the indexer scores' 128 MB block and the decode path's caches. A context token keeps
        // 1.5 KB of f16 K/V and f32 indexer rows on the card in each of the 8 attention layers.
        crate::nemochonk::ARCH => 512 * (1 << 20) + 220 * (1 << 10) * chunk + 15 * (1 << 10) * ctx,
        _ => 0,
    }
}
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
        let gpu = if cpu || t.dims.len() != 2 { None } else { dev::get().and_then(|d| d.lock().unwrap().upload(data, ty, rows, cols, scale)) };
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

    /// Expert e read from the mapped file, without a VRAM cache lookup; from its home in the arena when it has one
    /// (`dev::arena_view`, `--arena`).
    pub fn expert_host(&self, e: usize, n_expert: usize) -> Mat<'a> {
        let rows = self.rows / n_expert;
        let sz = rows * self.ty.row_bytes(self.cols as u64);
        let data = &self.data[e * sz..(e + 1) * sz];
        Mat { data: dev::arena_view(data).unwrap_or(data), ty: self.ty, rows, cols: self.cols, cpu: self.cpu, gpu: None, scale: self.scale }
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

