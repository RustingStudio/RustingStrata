// After chunk-order replay on a multi-GPU CUDA split (`replay_order`), expert matrices that are
// already resident in another slot on their destination GPU are copied in VRAM via `dtod` before
// host uploads (`materialize`). Dependency chains are drained before overwriting sources, and
// cycles allocate one temporary spare buffer only when encountered.
use super::*;
use std::collections::{BTreeMap, HashMap};

/// Non-pending slot occupancy before replay: matrix address -> (slot_id, scale).
/// Pending slots are excluded so partially written or unverified payloads are never copied.
pub(super) struct Held(HashMap<usize, (u32, f32)>);
impl Held {
    pub(super) fn of(d: &Dev) -> Held {
        Held(
            d.exs
                .iter()
                .filter(|e| !d.pending.contains(&e.0))
                .map(|e| (e.1, (e.0, d.tensor(e.0).scale)))
                .collect(),
        )
    }
}

/// Copies on one GPU, `into[to] = from`, in an order that reads every source slot before it is
/// overwritten. `copy(from, to, spare)` uses `None` for the temporary spare buffer. `alloc_spare()`
/// is called at most once, only when the first cycle is encountered; when it returns `None`, one
/// slot per cycle is skipped and returned in the output list so it stays `pending`.
fn in_order<T>(
    mut into: BTreeMap<u32, u32>,
    mut alloc_spare: impl FnMut() -> Option<T>,
    mut copy: impl FnMut(Option<u32>, Option<u32>, Option<&T>),
) -> (Vec<u32>, Option<T>) {
    let mut reader: HashMap<u32, u32> = into.iter().map(|(&to, &from)| (from, to)).collect();
    let mut ready: Vec<u32> = into.keys().copied().filter(|to| !reader.contains_key(to)).collect();
    let (mut parked, mut out) = (None, vec![]);
    let mut spare: Option<Option<T>> = None;
    loop {
        while let Some(to) = ready.pop() {
            if parked == Some(to) {
                copy(None, Some(to), spare.as_ref().and_then(Option::as_ref));
                parked = None;
                into.remove(&to);
                continue;
            }
            let from = into.remove(&to).unwrap();
            copy(Some(from), Some(to), None);
            reader.remove(&from);
            if into.contains_key(&from) {
                ready.push(from);
            }
        }
        // Only cycles remain. Request the spare buffer lazily on the first cycle.
        let Some((&to, _)) = into.first_key_value() else { return (out, spare.flatten()) };
        let last = reader.remove(&to).unwrap();
        let slot = spare.get_or_insert_with(&mut alloc_spare);
        if slot.is_some() {
            copy(Some(to), None, slot.as_ref());
            parked = Some(last);
        } else {
            into.remove(&last);
            out.push(last);
        }
        if last == to {
            unreachable!("a matrix already in its own slot is not pending");
        }
        ready.push(to);
    }
}

/// Copy matrices already resident on their target GPU into their replayed slots.
/// Returns `(moved_slots, moved_bytes, err)`. When a GPU fails post-submission synchronization
/// (`sync` or `sync_freed`), its target slots remain in `d.pending` and `err` is `Some`, while
/// counts and bytes already committed on other GPUs are preserved so `DS_LRU` / `DS_RESTORE`
/// accounting stays consistent.
pub(super) fn run(d: &mut Dev, held: &Held) -> (usize, usize, Option<String>) {
    let same = |d: &Dev, a: u32, b: u32| {
        let (x, y) = (d.tensor(a), d.tensor(b));
        x.bytes() > 0 && (x.ty, x.rows, x.cols, x.bytes()) == (y.ty, y.rows, y.cols, y.bytes())
    };
    let mut by_gpu: BTreeMap<usize, BTreeMap<u32, u32>> = BTreeMap::new();
    let mut scale = HashMap::new();
    for &(to, key, ..) in &d.exs {
        if !d.pending.contains(&to) {
            continue;
        }
        if let Some(&(from, s)) = held.0.get(&key)
            && from != to
            && gpu_of(from) == gpu_of(to)
            && same(d, from, to)
        {
            by_gpu.entry(gpu_of(to)).or_default().insert(to, from);
            scale.insert(to, s);
        }
    }
    let (mut count, mut bytes) = (0usize, 0usize);
    let mut sync_err: Option<String> = None;
    for (g, into) in by_gpu {
        let largest = into.keys().map(|&to| d.tensor(to).bytes()).max().unwrap_or(0);
        let be = &d.parts[g].be;
        let (mut done, mut parked, mut submitted) = (vec![], false, false);
        let (_, spare) = in_order(
            into,
            || be.alloc(largest).ok(),
            |from, to, spare_buf| {
                let at = |id: u32| {
                    let t = d.tensor(id);
                    (t.ptr, t.bytes())
                };
                let n = to.or(from).map(at).unwrap().1;
                let buf = |id: Option<u32>| {
                    id.map_or_else(|| spare_buf.unwrap().clone(), |id| Buf::new(at(id).0, n, ()))
                };
                let src_ok = if from.is_some() {
                    true
                } else {
                    let was = parked;
                    parked = false;
                    was
                };
                let ok = if src_ok {
                    submitted = true;
                    be.dtod(&buf(from), 0, &buf(to), 0, n).is_ok()
                } else {
                    false
                };
                match to {
                    Some(to) => {
                        if ok {
                            done.push((to, n));
                        }
                    }
                    None => parked = ok,
                }
            },
        );
        // Verify stream completion before trusting moved payloads or releasing the spare buffer.
        let sync_res = if submitted { be.sync() } else { Ok(()) };
        let had_spare = spare.is_some();
        drop(spare);
        let freed_res = if had_spare { be.sync_freed() } else { Ok(()) };
        if let Err(e) = sync_res {
            sync_err.get_or_insert_with(|| format!("GPU {g} sync failed after expert slot copy: {e:#}"));
            continue;
        }
        if let Err(e) = freed_res {
            sync_err.get_or_insert_with(|| format!("GPU {g} sync_freed failed after expert slot copy: {e:#}"));
            continue;
        }
        for (to, n) in done {
            d.pending.remove(&to);
            d.parts[g].ts[(to & (1 << SHIFT) - 1) as usize].scale = scale[&to];
            count += 1;
            bytes += n;
        }
    }
    (count, bytes, sync_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst},
    };

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum HtodMode {
        Ok,
        FailBeforeWrite,
        FailAfterPartialWrite,
        FailAfterFullWrite,
        FailOnSync,
    }

    struct MovesStub {
        next: AtomicU64,
        room: AtomicUsize,
        allocs: Arc<AtomicUsize>,
        syncs: Arc<AtomicUsize>,
        sync_freeds: Arc<AtomicUsize>,
        mem: Arc<Mutex<HashMap<u64, Vec<u8>>>>,
        moved: Arc<AtomicUsize>,
        htod_mode: Arc<Mutex<HtodMode>>,
        htod_fails: Arc<AtomicUsize>,
        dtod_fail_at: Arc<AtomicUsize>,
        dtod_calls: Arc<AtomicUsize>,
        fail_sync: Arc<AtomicBool>,
        fail_sync_freed: Arc<AtomicBool>,
    }

    impl MovesStub {
        fn new(
            base: u64,
            room: usize,
            mem: Arc<Mutex<HashMap<u64, Vec<u8>>>>,
            moved: Arc<AtomicUsize>,
        ) -> (Box<dyn Backend>, MovesCtl) {
            let ctl = MovesCtl {
                allocs: Arc::new(AtomicUsize::new(0)),
                syncs: Arc::new(AtomicUsize::new(0)),
                sync_freeds: Arc::new(AtomicUsize::new(0)),
                htod_mode: Arc::new(Mutex::new(HtodMode::Ok)),
                htod_fails: Arc::new(AtomicUsize::new(0)),
                dtod_fail_at: Arc::new(AtomicUsize::new(usize::MAX)),
                dtod_calls: Arc::new(AtomicUsize::new(0)),
                fail_sync: Arc::new(AtomicBool::new(false)),
                fail_sync_freed: Arc::new(AtomicBool::new(false)),
            };
            let stub = MovesStub {
                next: AtomicU64::new(base),
                room: AtomicUsize::new(room),
                allocs: ctl.allocs.clone(),
                syncs: ctl.syncs.clone(),
                sync_freeds: ctl.sync_freeds.clone(),
                mem,
                moved,
                htod_mode: ctl.htod_mode.clone(),
                htod_fails: ctl.htod_fails.clone(),
                dtod_fail_at: ctl.dtod_fail_at.clone(),
                dtod_calls: ctl.dtod_calls.clone(),
                fail_sync: ctl.fail_sync.clone(),
                fail_sync_freed: ctl.fail_sync_freed.clone(),
            };
            (Box::new(stub), ctl)
        }
    }

    #[derive(Clone)]
    struct MovesCtl {
        allocs: Arc<AtomicUsize>,
        syncs: Arc<AtomicUsize>,
        sync_freeds: Arc<AtomicUsize>,
        htod_mode: Arc<Mutex<HtodMode>>,
        htod_fails: Arc<AtomicUsize>,
        dtod_fail_at: Arc<AtomicUsize>,
        dtod_calls: Arc<AtomicUsize>,
        fail_sync: Arc<AtomicBool>,
        fail_sync_freed: Arc<AtomicBool>,
    }

    impl Backend for MovesStub {
        fn name(&self) -> &'static str { "cuda" }
        fn device(&self) -> String { "cuda moves stub".into() }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
            self.allocs.fetch_add(1, SeqCst);
            let n = bytes.max(1);
            let left = self.room.load(SeqCst);
            anyhow::ensure!(n <= left, "stub OOM");
            let at = self.next.fetch_add(n.next_multiple_of(256) as u64, SeqCst);
            Ok(Buf::new(at, n, ()))
        }
        fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
            let at = dst.addr() + off as u64;
            let mode = *self.htod_mode.lock().unwrap();
            let should_fail = self.htod_fails.load(SeqCst) > 0;
            if should_fail {
                self.htod_fails.fetch_sub(1, SeqCst);
                match mode {
                    HtodMode::Ok | HtodMode::FailBeforeWrite => anyhow::bail!("injected htod failure before write"),
                    HtodMode::FailAfterPartialWrite => {
                        let mut m = self.mem.lock().unwrap();
                        let entry = m.entry(at).or_insert_with(|| vec![0u8; src.len()]);
                        let half = (src.len() / 2).max(1).min(src.len());
                        if entry.len() < src.len() {
                            entry.resize(src.len(), 0);
                        }
                        entry[..half].copy_from_slice(&src[..half]);
                        anyhow::bail!("injected htod failure after partial write");
                    }
                    HtodMode::FailAfterFullWrite => {
                        self.mem.lock().unwrap().insert(at, src.to_vec());
                        anyhow::bail!("injected htod failure after full write");
                    }
                    HtodMode::FailOnSync => {
                        self.mem.lock().unwrap().insert(at, src.to_vec());
                        anyhow::bail!("injected htod failure on completion sync");
                    }
                }
            }
            self.mem.lock().unwrap().insert(at, src.to_vec());
            Ok(())
        }
        fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
            let at = src.addr() + off as u64;
            let m = self.mem.lock().unwrap();
            dst.copy_from_slice(&m[&at][..dst.len()]);
            Ok(())
        }
        fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()> {
            anyhow::ensure!(src_off + bytes <= src.len() && dst_off + bytes <= dst.len(), "dtod out of range");
            let call = self.dtod_calls.fetch_add(1, SeqCst);
            anyhow::ensure!(call != self.dtod_fail_at.load(SeqCst), "injected dtod failure at {call}");
            self.moved.fetch_add(1, SeqCst);
            let mut m = self.mem.lock().unwrap();
            let v = m[&(src.addr() + src_off as u64)][..bytes].to_vec();
            m.insert(dst.addr() + dst_off as u64, v);
            Ok(())
        }
        fn memset(&self, _dst: &Buf) -> anyhow::Result<()> { Ok(()) }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
        fn sync(&self) -> anyhow::Result<()> {
            self.syncs.fetch_add(1, SeqCst);
            anyhow::ensure!(!self.fail_sync.load(SeqCst), "injected sync failure");
            Ok(())
        }
        fn sync_freed(&self) -> anyhow::Result<()> {
            self.sync_freeds.fetch_add(1, SeqCst);
            anyhow::ensure!(!self.fail_sync_freed.load(SeqCst), "injected sync_freed failure");
            Ok(())
        }
        fn host_mailbox(&self, _words: usize) -> anyhow::Result<(Buf, *mut u32)> {
            anyhow::bail!("host_mailbox unsupported in MovesStub")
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

    fn fnv64(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    struct TempWeights {
        path: std::path::PathBuf,
        mmap: memmap2::Mmap,
        raw_fp: u64,
        mat_fps: Vec<u64>,
    }
    impl Drop for TempWeights {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }
    impl TempWeights {
        fn new(tag: &str, count: usize, slot_bytes: usize) -> Self {
            let mut raw = vec![0u8; count * slot_bytes];
            let mut mat_fps = Vec::with_capacity(count);
            for m in 0..count {
                let slice = &mut raw[m * slot_bytes..(m + 1) * slot_bytes];
                let mut v = (m as u32 + 1).wrapping_mul(0x9e37_79b9);
                for w in slice.chunks_exact_mut(4) {
                    v = v.wrapping_mul(1664525).wrapping_add(1013904223);
                    w.copy_from_slice(&v.to_le_bytes());
                }
                mat_fps.push(fnv64(slice));
            }
            let raw_fp = fnv64(&raw);
            let path = std::env::temp_dir().join(format!(
                "rs-moves-{tag}-{}-{:?}.bin",
                std::process::id(),
                std::thread::current().id()
            ));
            {
                let mut f = std::fs::File::create(&path).expect("create moves fixture");
                f.write_all(&raw).expect("write moves fixture");
                f.sync_all().expect("sync moves fixture");
            }
            let ro = std::fs::File::open(&path).expect("open moves fixture");
            let mmap = unsafe { memmap2::Mmap::map(&ro).expect("mmap moves fixture") };
            assert_eq!(fnv64(&mmap), raw_fp);
            Self { path, mmap, raw_fp, mat_fps }
        }
        fn slice(&self) -> &[u8] { &self.mmap }
    }

    struct NoFitGuard;
    impl Drop for NoFitGuard {
        fn drop(&mut self) { crate::weights::NO_FIT.set(false); }
    }

    fn random(seed: &mut u32, n: usize) -> usize {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 8) as usize % n
    }

    /// Chains, cycles, and mixed graphs: every slot ends with the exact bytes its source had at
    /// the start, and chain-only graphs never request a spare allocation.
    #[test]
    fn every_slot_is_read_before_it_is_overwritten() {
        let mut seed = 3;
        let (mut rings, mut chains, mut chain_only_graphs) = (0, 0, 0);
        for round in 0..3000 {
            let n = 1 + random(&mut seed, 12);
            let mut to: Vec<u32> = (0..n as u32).collect();
            for i in (1..n).rev() {
                to.swap(i, random(&mut seed, i + 1));
            }
            let into: BTreeMap<u32, u32> = (0..n)
                .filter(|&i| to[i] != i as u32 && (round % 2 == 0 || random(&mut seed, 4) > 0))
                .map(|i| (to[i], i as u32))
                .collect();
            let start: Vec<u32> = (0..n as u32).map(|i| 100 + i).collect();
            for spare_ok in [true, false] {
                let (mut mem, mut side) = (start.clone(), 0);
                let mut copies = 0;
                let mut alloc_calls = 0usize;
                let (out, _) = in_order(
                    into.clone(),
                    || {
                        alloc_calls += 1;
                        spare_ok.then_some(())
                    },
                    |from, to, _| {
                        let v = from.map_or(side, |f| mem[f as usize]);
                        match to {
                            Some(t) => {
                                mem[t as usize] = v;
                                copies += 1;
                            }
                            None => side = v,
                        }
                    },
                );
                assert_eq!(copies + out.len(), into.len());
                assert!(!spare_ok || out.is_empty());
                assert!(alloc_calls <= 1, "spare allocator must be called at most once per GPU");
                if alloc_calls == 0 && !into.is_empty() {
                    chain_only_graphs += 1;
                }
                for (&t, &f) in into.iter().filter(|(t, _)| !out.contains(t)) {
                    assert_eq!(mem[t as usize], start[f as usize], "round {round}: {into:?}");
                }
                for i in (0..n as u32).filter(|i| !into.contains_key(i)) {
                    assert_eq!(mem[i as usize], start[i as usize], "untargeted slot modified");
                }
                if spare_ok { chains += 1 } else { rings += out.len() }
            }
        }
        assert!(rings > 500 && chains > 0 && chain_only_graphs > 50, "{rings} {chains} {chain_only_graphs}");
    }

    #[test]
    fn moves_surfaces_sync_and_sync_freed_errors_without_clearing_pending() {
        let make_one = |room: usize, n: usize| {
            let mem = Arc::new(Mutex::new(HashMap::new()));
            let moved = Arc::new(AtomicUsize::new(0));
            let (be, ctl) = MovesStub::new(0x10_0000, room, mem.clone(), moved.clone());
            let mut d = Dev::default();
            let mut ts = vec![];
            for i in 0..n {
                let addr = 0x1000 + (i as u64) * 256;
                mem.lock().unwrap().insert(addr, vec![(i + 1) as u8; 16]);
                ts.push(GpuTensor::new(GgmlType::F32, 2, 2, Buf::new(addr, 16, ())).with_scale((i + 1) as f32));
                let key = 0x8000 + i * 16;
                d.ex.insert(key, i);
                d.exs.push((i as u32, key, i as u64, 1.0));
            }
            let empty = || Buf::new(0, 0, ());
            d.parts.push(Part {
                index: 0, be, ts, x: empty(), y: empty(), stage: empty(),
                bytes: n * 16, budget: n * 16, room: 0, device: 0, hits: 0, fills: 0,
                scr: Mutex::new(empty()), slots: Mutex::new(empty()), free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default(),
            });
            (d, mem, ctl)
        };

        // 1. Chain-only graph: slot 0 wants old slot 1, slot 1 wants old slot 2 -> zero alloc() and zero sync_freed() calls.
        let (mut d, mem, ctl) = make_one(4096, 3);
        let held = Held::of(&d);
        d.exs[0].1 = 0x8010; // old slot 1
        d.exs[1].1 = 0x8020; // old slot 2
        d.exs[2].1 = 0x9000; // external matrix (not in held)
        d.pending.extend([0u32, 1, 2]);
        assert_eq!(run(&mut d, &held), (2, 32, None));
        assert_eq!(ctl.allocs.load(SeqCst), 0, "chain-only moves must not allocate a spare");
        assert_eq!(ctl.sync_freeds.load(SeqCst), 0, "chain-only moves must not call sync_freed");
        assert_eq!(ctl.syncs.load(SeqCst), 1);
        assert_eq!(d.pending, [2u32].into_iter().collect());
        assert_eq!(mem.lock().unwrap()[&0x1000], vec![2u8; 16]);
        assert_eq!(mem.lock().unwrap()[&0x1100], vec![3u8; 16]);
        assert_eq!((d.tensor(0).scale, d.tensor(1).scale), (2.0, 3.0));

        // 2. Cycle with `sync()` failure: returns error and clears ZERO slots from `d.pending`.
        let (mut d, _, ctl) = make_one(4096, 2);
        let held = Held::of(&d);
        d.exs[0].1 = 0x8010;
        d.exs[1].1 = 0x8000;
        d.pending.extend([0u32, 1]);
        ctl.fail_sync.store(true, SeqCst);
        let (m, b, err) = run(&mut d, &held);
        assert_eq!((m, b), (0, 0));
        assert!(err.is_some());
        assert_eq!(ctl.allocs.load(SeqCst), 1);
        assert_eq!(ctl.sync_freeds.load(SeqCst), 1);
        assert_eq!(d.pending, [0u32, 1].into_iter().collect());

        // 3. Cycle with `sync_freed()` failure: returns error and clears ZERO slots from `d.pending`.
        let (mut d, _, ctl) = make_one(4096, 2);
        let held = Held::of(&d);
        d.exs[0].1 = 0x8010;
        d.exs[1].1 = 0x8000;
        d.pending.extend([0u32, 1]);
        ctl.fail_sync_freed.store(true, SeqCst);
        let (m, b, err) = run(&mut d, &held);
        assert_eq!((m, b), (0, 0));
        assert!(err.is_some());
        assert_eq!(d.pending, [0u32, 1].into_iter().collect());

        // 4. Cycle with injected `dtod` failure on `park` (call 0): slot 0 still receives slot 1's valid bytes,
        // while slot 1 (which depends on the failed park) stays `pending` and never reads uninitialized spare memory.
        let (mut d, mem, ctl) = make_one(4096, 2);
        let held = Held::of(&d);
        d.exs[0].1 = 0x8010;
        d.exs[1].1 = 0x8000;
        d.pending.extend([0u32, 1]);
        ctl.dtod_fail_at.store(0, SeqCst);
        assert_eq!(run(&mut d, &held), (1, 16, None));
        assert_eq!(d.pending, [1u32].into_iter().collect());
        assert_eq!(mem.lock().unwrap()[&0x1000], vec![2u8; 16]);

        // 5. Partial multi-GPU failure: GPU 0 succeeds while GPU 1 fails `sync()`.
        // GPU 0's committed moves and bytes must be preserved alongside the error so accounting never
        // reports restored slots with zero bytes.
        let mem = Arc::new(Mutex::new(HashMap::new()));
        let moved = Arc::new(AtomicUsize::new(0));
        let mut d = Dev::default();
        let mut ctls = vec![];
        for g in 0..2usize {
            let (be, ctl) = MovesStub::new(0x10_0000 * (g as u64 + 1), 4096, mem.clone(), moved.clone());
            let mut ts = vec![];
            for i in 0..2usize {
                let addr = (g as u64 + 1) * 0x1000 + (i as u64) * 256;
                mem.lock().unwrap().insert(addr, vec![(g * 10 + i + 1) as u8; 16]);
                ts.push(GpuTensor::new(GgmlType::F32, 2, 2, Buf::new(addr, 16, ())).with_scale((g * 10 + i + 1) as f32));
                let id = ((g as u32) << SHIFT) | (i as u32);
                let key = 0x8000 + (g * 2 + i) * 16;
                let pos = d.exs.len();
                d.ex.insert(key, pos);
                d.exs.push((id, key, pos as u64, 1.0));
            }
            let empty = || Buf::new(0, 0, ());
            d.parts.push(Part {
                index: g, be, ts, x: empty(), y: empty(), stage: empty(),
                bytes: 32, budget: 32, room: 0, device: g, hits: 0, fills: 0,
                scr: Mutex::new(empty()), slots: Mutex::new(empty()), free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default(),
            });
            ctls.push(ctl);
        }
        let held = Held::of(&d);
        // GPU 0: swap 0 <-> 1; GPU 1: swap 0 <-> 1 (fails sync).
        d.exs[0].1 = 0x8010;
        d.exs[1].1 = 0x8000;
        d.exs[2].1 = 0x8030;
        d.exs[3].1 = 0x8020;
        let ids: Vec<u32> = d.exs.iter().map(|e| e.0).collect();
        d.pending.extend(ids.iter().copied());
        let before_pending = d.pending.len();
        ctls[1].fail_sync.store(true, SeqCst);
        let (mc, mb, err) = run(&mut d, &held);
        assert!(err.is_some());
        assert_eq!(mc, 2, "GPU 0 committed 2 slots before GPU 1 failed");
        assert_eq!(mb, 32, "committed byte count must match committed slots");
        assert_eq!(before_pending - d.pending.len(), mc, "pending delta must match reported moved slots");
        assert!(d.pending.contains(&ids[2]) && d.pending.contains(&ids[3]));
        assert!(!d.pending.contains(&ids[0]) && !d.pending.contains(&ids[1]));
    }

    /// P1: A failed `refill()` during eviction (before write, after partial write, after full write,
    /// or on completion sync) must mark the slot `pending` so neither a subsequent `Held::of()` nor a
    /// lookup of the previous cache key can ever trust or propagate overwritten bytes.
    #[test]
    fn failed_refill_marks_slot_pending_so_held_never_copies_overwritten_bytes() {
        const SLOT_BYTES: usize = 4096;
        let weights = TempWeights::new("p1-failed-refill", 4, SLOT_BYTES);
        let data = weights.slice();
        crate::weights::NO_FIT.set(true);
        let _no_fit = NoFitGuard;

        for mode in [
            HtodMode::FailBeforeWrite,
            HtodMode::FailAfterPartialWrite,
            HtodMode::FailAfterFullWrite,
            HtodMode::FailOnSync,
        ] {
            let mem = Arc::new(Mutex::new(HashMap::new()));
            let moved = Arc::new(AtomicUsize::new(0));
            let (be, ctl) = MovesStub::new(0x10_0000, 1 << 20, mem.clone(), moved.clone());
            let mut d = Dev { now: 200, lookups: 200, ..Dev::default() };
            let mut ts = vec![];
            for i in 0..2 {
                let slice = &data[i * SLOT_BYTES..(i + 1) * SLOT_BYTES];
                let addr = 0x1_0000 + (i as u64) * (SLOT_BYTES as u64);
                mem.lock().unwrap().insert(addr, slice.to_vec());
                ts.push(GpuTensor::new(GgmlType::F32, 32, 32, Buf::new(addr, SLOT_BYTES, ())).with_scale(1.0));
                let k = slice.as_ptr() as usize;
                d.ex.insert(k, i);
                d.exs.push((i as u32, k, (i + 1) as u64, 1.0));
            }
            let empty = || Buf::new(0, 0, ());
            d.parts.push(Part {
                index: 0, be, ts, x: empty(), y: empty(), stage: empty(),
                bytes: 2 * SLOT_BYTES, budget: 2 * SLOT_BYTES, room: 0, device: 0, hits: 0, fills: 0,
                scr: Mutex::new(empty()), slots: Mutex::new(empty()), free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default(),
            });

            // Evict oldest slot (slot 0, holding matrix 0) with matrix 2, injecting failure under `mode`.
            let old_m = &data[0..SLOT_BYTES];
            let new_m = &data[2 * SLOT_BYTES..3 * SLOT_BYTES];
            *ctl.htod_mode.lock().unwrap() = mode;
            ctl.htod_fails.store(1, SeqCst);
            let res = d.expert(new_m, GgmlType::F32, 32, 32, 1.0, true);
            assert_eq!(res, Some(STAGED));
            // Old key stays mapped to slot 0, AND slot 0 MUST now be pending so overwritten bytes are untrusted.
            assert_eq!(d.exs[0].1, old_m.as_ptr() as usize);
            assert!(d.pending.contains(&0), "failed refill must mark slot pending");
            assert!(!d.resident(old_m));

            // `Held::of` MUST exclude slot 0, so `moves::run` cannot copy overwritten bytes to slot 1.
            let held = Held::of(&d);
            assert!(!held.0.contains_key(&(old_m.as_ptr() as usize)));
            d.exs[1].1 = old_m.as_ptr() as usize;
            d.pending.insert(1);
            assert_eq!(run(&mut d, &held), (0, 0, None));
            assert_eq!(moved.load(SeqCst), 0);

            // Subsequent lookup of old_m on slot 0 must refill clean bytes from the file-backed mapping.
            d.pending.remove(&1);
            d.exs[1].1 = data[SLOT_BYTES..2 * SLOT_BYTES].as_ptr() as usize;
            *ctl.htod_mode.lock().unwrap() = HtodMode::Ok;
            let id = d.expert(old_m, GgmlType::F32, 32, 32, 1.0, true).unwrap();
            assert_eq!(id, 0);
            assert!(!d.pending.contains(&0));
            assert_eq!(fnv64(&mem.lock().unwrap()[&0x1_0000]), weights.mat_fps[0]);
            assert_eq!(fnv64(data), weights.raw_fp);
        }
    }

    #[test]
    fn moves_and_eager_materialize_match_plain_order_payloads() {
        const NE: usize = 64;
        const SLOT_BYTES: usize = 256; // 8 x 8 F32
        let weights = TempWeights::new("eager-parity", 6 * NE, SLOT_BYTES);
        let data = weights.slice();
        crate::weights::NO_FIT.set(true);
        let _no_fit = NoFitGuard;

        let stack = |i: usize| Mat {
            data: &data[i * NE * SLOT_BYTES..(i + 1) * NE * SLOT_BYTES],
            ty: GgmlType::F32, rows: NE * 8, cols: 8, cpu: false, gpu: None, scale: (i + 1) as f32,
        };
        let layers = [[stack(0), stack(1), stack(2)], [stack(3), stack(4), stack(5)]];
        let order: Vec<Vec<usize>> = [0, 0, 17, 13, 29, 28, 6, 21]
            .map(|start| (start..start + 32).collect())
            .into();
        let grouped = [0, 2, 4, 6, 1, 3, 5, 7];

        let make = |room: usize| {
            let mem = Arc::new(Mutex::new(HashMap::new()));
            let moved = Arc::new(AtomicUsize::new(0));
            let mut d = Dev { now: 512, lookups: 512, ..Dev::default() };
            for device in 0..2 {
                let (be, _) = MovesStub::new(0x100_0000 * (device as u64 + 1), room, mem.clone(), moved.clone());
                let mut ts = vec![];
                for i in 0..96 {
                    let pos = d.exs.len();
                    let addr = (pos as u64 + 1) * (SLOT_BYTES as u64);
                    ts.push(GpuTensor::new(GgmlType::F32, 8, 8, Buf::new(addr, SLOT_BYTES, ())));
                    d.ex.insert(pos, pos);
                    d.exs.push(((device as u32) << SHIFT | i, pos, pos as u64, 1.0));
                }
                let empty = || Buf::new(0, 0, ());
                d.parts.push(Part {
                    index: device, be, ts, x: empty(), y: empty(), stage: empty(),
                    bytes: 96 * SLOT_BYTES, budget: 96 * SLOT_BYTES, room: 0, device, hits: 0, fills: 0,
                    scr: Mutex::new(empty()), slots: Mutex::new(empty()), free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default(),
                });
            }
            (d, mem, moved)
        };
        let run_prompt = |d: &mut Dev, sched: &[usize]| {
            let saved = Snapshot { slots: d.exs.clone(), now: d.now, lookups: d.lookups };
            for &step in sched {
                let (mut victims, before) = (Victims::default(), d.now);
                for &e in &order[step] {
                    for stack in layers[step % 2] {
                        let m = stack.expert_host(e, NE);
                        d.expert_before(m.data, m.ty, m.rows, m.cols, m.scale, true, before, Some(&mut victims), false).unwrap();
                    }
                }
            }
            saved
        };

        for room in [1 << 20, 0] {
            let (mut main, expected, _) = make(1 << 20);
            let (mut cand, actual, moved) = make(room);
            for _ in 0..2 {
                run_prompt(&mut main, &[0, 1, 2, 3, 4, 5, 6, 7]);
                let saved = run_prompt(&mut cand, &grouped);
                let held = Held::of(&cand);
                assert!(replay_order(&mut cand, saved, &layers, NE, &order));
                let (mc, mb, err) = run(&mut cand, &held);
                assert!(err.is_none() && mc > 0 && mb == mc * SLOT_BYTES);
                let up_bytes = materialize(&mut cand, &layers, NE);
                assert!(up_bytes > 0 && cand.pending.is_empty());
                assert_eq!((&cand.exs, &cand.ex, cand.now, cand.lookups), (&main.exs, &main.ex, main.now, main.lookups));
                assert_eq!(*actual.lock().unwrap(), *expected.lock().unwrap());
                for &(id, ..) in &main.exs {
                    assert_eq!(cand.tensor(id).scale, main.tensor(id).scale);
                }
            }
            assert!(moved.load(SeqCst) > 0);
            assert_eq!(fnv64(data), weights.raw_fp);
        }
    }

    /// Direct CUDA GPU test: exercises real `cuMemcpyDtoDAsync_v2` chains, cycles (with and
    /// without a spare buffer), and verifies exact `dtoh` payloads on GPU 0.
    #[test]
    #[ignore]
    fn cuda_moves_chains_and_cycles_match_expected_payloads() {
        const N: usize = 12;
        const SLOT_BYTES: usize = 64 * 1024; // 64 KiB per slot
        let be = crate::backend::open(Some("cuda"), 0).expect("open CUDA device 0");
        let mut init: Vec<Vec<u8>> = (0..N)
            .map(|i| {
                let mut v = vec![0u8; SLOT_BYTES];
                let mut s = (i as u32 + 1).wrapping_mul(0x9e37_79b9);
                for w in v.chunks_exact_mut(4) {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    w.copy_from_slice(&s.to_le_bytes());
                }
                v
            })
            .collect();

        // Build a graph with a 3-slot chain (0<-1<-2), a 3-slot cycle (3<-4<-5<-3), a 2-slot swap
        // (6<->7), a 4-slot cycle (8<-9<-10<-11<-8), and run with real CUDA dtod.
        let mut d = Dev::default();
        let mut ts = vec![];
        for i in 0..N {
            let b = be.alloc(SLOT_BYTES).expect("alloc CUDA slot");
            be.htod(&init[i], &b, 0).expect("upload slot");
            ts.push(GpuTensor::new(GgmlType::F32, 128, 128, b).with_scale((i + 1) as f32));
            let key = 0x10_0000 + i * SLOT_BYTES;
            d.ex.insert(key, i);
            d.exs.push((i as u32, key, i as u64, 1.0));
        }
        be.sync().expect("sync initial uploads");
        let empty = || Buf::new(0, 0, ());
        d.parts.push(Part {
            index: 0, be, ts, x: empty(), y: empty(), stage: empty(),
            bytes: N * SLOT_BYTES, budget: N * SLOT_BYTES, room: 0, device: 0, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()), free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default(),
        });

        let held = Held::of(&d);
        // Assign target logical keys: chain 0<-1<-2 (2 external), cycles (3<-4<-5<-3), (6<->7), (8<-9<-10<-11<-8).
        let want_from: [Option<usize>; N] = [
            Some(1), Some(2), None,
            Some(4), Some(5), Some(3),
            Some(7), Some(6),
            Some(9), Some(10), Some(11), Some(8),
        ];
        for to in 0..N {
            d.exs[to].1 = match want_from[to] {
                Some(from) => 0x10_0000 + from * SLOT_BYTES,
                None => 0x90_0000,
            };
            d.pending.insert(to as u32);
        }
        let (moved, bytes, err) = run(&mut d, &held);
        assert!(err.is_none(), "CUDA moves::run: {err:?}");
        assert_eq!(moved, 11);
        assert_eq!(bytes, 11 * SLOT_BYTES);
        assert_eq!(d.pending, [2u32].into_iter().collect());

        let mut readback = vec![0u8; SLOT_BYTES];
        for to in 0..N {
            if let Some(from) = want_from[to] {
                let t = d.tensor(to as u32);
                d.parts[0].be.dtoh(&Buf::new(t.ptr, SLOT_BYTES, ()), 0, &mut readback).expect("dtoh");
                assert_eq!(readback, init[from], "slot {to} mismatch (expected bytes from {from})");
                assert_eq!(t.scale, (from + 1) as f32);
            }
        }
        // Also exercise the no-spare cycle fallback directly through `in_order` on real CUDA dtod.
        for i in 0..4 {
            init[i].reverse();
            let t = d.tensor(i as u32);
            d.parts[0].be.htod(&init[i], &Buf::new(t.ptr, SLOT_BYTES, ()), 0).expect("re-upload");
        }
        d.parts[0].be.sync().expect("sync re-upload");
        let into: BTreeMap<u32, u32> = [(0, 1), (1, 2), (2, 3), (3, 0)].into_iter().collect();
        let (skipped, _) = in_order(into.clone(), || None::<()>, |from, to, _| {
            let (f, t) = (from.unwrap(), to.unwrap());
            let (sf, st) = (d.tensor(f).ptr, d.tensor(t).ptr);
            d.parts[0].be.dtod(&Buf::new(sf, SLOT_BYTES, ()), 0, &Buf::new(st, SLOT_BYTES, ()), 0, SLOT_BYTES).expect("dtod");
        });
        d.parts[0].be.sync().expect("sync no-spare cycle");
        assert_eq!(skipped.len(), 1);
        for (&t, &f) in &into {
            if skipped.contains(&t) { continue; }
            d.parts[0].be.dtoh(&Buf::new(d.tensor(t).ptr, SLOT_BYTES, ()), 0, &mut readback).expect("dtoh");
            assert_eq!(readback, init[f as usize], "no-spare cycle slot {t} mismatch");
        }
    }
}
