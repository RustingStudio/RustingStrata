//! The CPU side of the expert pool in a decode token (see `pool`): the mailboxes and flags of `crate::cpu_worker`,
//! one per layer run whose experts are not all in VRAM, answered with `run_experts` as `plan`'s CPU experts are.
//! `ink_slots` raises a run's request flag when one of its experts missed, else its skip flag;
//! `ink_ffn_sum_mb` waits for the done flag only after a miss.
use super::*;
use crate::backend::{Backend, Buf};
use crate::cpu_worker::{DONE, IDS, Mailbox, REQ, SKIP, read_wc};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;

/// A layer's routed experts in the mapped file, for the worker thread.
#[derive(Clone)]
pub(super) struct HostExperts { pub gate_up: Mat<'static>, pub down: Mat<'static>, pub gu_scale: Vec<f32> }

pub(super) struct InkWorker {
    _mem: Buf,
    host: usize,
    /// Device address of the mailboxes: run `il` at `dev + 4 * il * layout.stride()`.
    dev: u64,
    layout: Mailbox,
    n_slots: usize,
    seq: u32,
    tx: Option<mpsc::Sender<u32>>,
    stop: Arc<AtomicBool>,
    busy_ns: Arc<AtomicU64>,
    thread: Option<JoinHandle<()>>,
}

impl InkWorker {
    /// `runs`: (mailbox index, layer) of every layer run with a mailbox, in the order a token runs them;
    /// `experts[ip]` the host experts of each such layer.
    pub fn new(be: &dyn Backend, cfg: &Inkling2Config, runs: Vec<(usize, usize)>, experts: Vec<Option<HostExperts>>) -> Result<Self> {
        for &(_, ip) in &runs {
            anyhow::ensure!(ip < experts.len(), "InkWorker: expert layer index {ip} out of range (len={})", experts.len());
        }
        let layout = Mailbox::try_new(cfg.n_used, cfg.n_embd)?;
        let n_slots = runs.iter().try_fold(1usize, |acc, r| {
            r.0.checked_add(1).map(|next| acc.max(next))
        }).ok_or_else(|| anyhow::anyhow!("InkWorker: mailbox slot count overflow"))?;
        let len = layout.stride().checked_mul(n_slots)
            .ok_or_else(|| anyhow::anyhow!("InkWorker: mailbox word count overflow"))?;
        let total_bytes = len.checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| anyhow::anyhow!("InkWorker: mailbox byte size overflow"))?;
        let (mem, host) = be.host_mailbox(len)?;
        anyhow::ensure!(mem.len() >= total_bytes, "InkWorker: backend mailbox too small ({} < {total_bytes})", mem.len());
        let (host, dev) = (host as usize, mem.addr());
        anyhow::ensure!(
            host != 0 && host % 16 == 0,
            "InkWorker: mailbox host pointer {host:#x} must be non-null and 16-byte aligned"
        );
        anyhow::ensure!(host.checked_add(total_bytes).is_some(), "InkWorker: mailbox host address overflow");
        anyhow::ensure!(dev.checked_add(total_bytes as u64).is_some(), "InkWorker: mailbox device address overflow");
        let (tx, rx) = mpsc::channel::<u32>();
        let (stop, busy_ns) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)));
        let (st, bn, cfg) = (stop.clone(), busy_ns.clone(), cfg.clone());
        let lay = layout;
        // Its own pool, as `CpuWorker`'s: the expert passes start on the spinning thread at once.
        let pool = rayon::ThreadPoolBuilder::new().num_threads(rayon::current_num_threads())
            .thread_name(|i| format!("inkling-experts-{i}")).build()?;
        let thread = std::thread::Builder::new().name("inkling-cpu-experts".into()).spawn(move || pool.install(move || {
            let w = |i: usize| {
                let byte_off = i.checked_mul(std::mem::size_of::<u32>()).expect("InkWorker: mailbox byte offset overflow");
                host.checked_add(byte_off).expect("InkWorker: mailbox host address overflow") as *mut u32
            };
            let ne = cfg.n_expert;
            while let Ok(seq) = rx.recv() {
                for &(il, ip) in &runs {
                    let base = lay.layer_word_offset(il).expect("InkWorker: mailbox layer offset overflow");
                    let at = |o: usize| w(base.checked_add(o).expect("InkWorker: mailbox field offset overflow"));
                    // A newer seq anywhere: the GPU moved on without waiting for this one.
                    let ahead = |v: u32| v != 0 && (v.wrapping_sub(seq) as i32) >= 0;
                    let mut r;
                    while { r = unsafe { at(REQ).read_volatile() }; r != seq } {
                        if st.load(Ordering::Relaxed) { return; }
                        if ahead(r) || ahead(unsafe { at(SKIP).read_volatile() }) { break; }
                        std::hint::spin_loop();
                    }
                    if r != seq { continue; }
                    fence(Ordering::SeqCst);
                    let t0 = std::time::Instant::now();
                    let k = lay.k();
                    let mut v = vec![0u32; (3 * k).next_multiple_of(4)];
                    unsafe { read_wc(at(IDS), &mut v) };
                    let mut h = vec![0u32; lay.n().next_multiple_of(4)];
                    unsafe { read_wc(at(lay.h()), &mut h) };
                    let h: Vec<f32> = h[..lay.n()].iter().map(|&b| f32::from_bits(b)).collect();
                    let ex = experts[ip].as_ref().expect("a mailbox run of a layer without host experts");
                    // `--tail-skip`; when it drops every CPU expert, `run_experts` of nothing writes the zeros the
                    // combine adds.
                    let keep = crate::cpu_worker::tail_select(&v, k, k);
                    let list: Vec<_> = (0..k).filter(|&j| (v[2 * k + j] as i32) < 0 && keep[j]).map(|j| {
                        let e = v[j] as usize;
                        (ex.gate_up.expert_host(e, ne), ex.down.expert_host(e, ne), f32::from_bits(v[k + j]), ex.gu_scale[e])
                    }).collect();
                    let y = run_experts(&list, &h, &cfg);
                    unsafe { std::ptr::copy_nonoverlapping(y.as_ptr(), at(lay.y()) as *mut f32, lay.n()) };
                    fence(Ordering::SeqCst);
                    unsafe { at(DONE).write_volatile(seq) };
                    fence(Ordering::SeqCst);
                    bn.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }
        }))?;
        Ok(InkWorker { _mem: mem, host, dev, layout, n_slots, seq: 0, tx: Some(tx), stop, busy_ns, thread: Some(thread) })
    }

    /// Read-only mailbox geometry allocated for this worker.
    pub fn layout(&self) -> &Mailbox { &self.layout }

    /// Start a token: the sequence number the kernels must find in `step[1]`.
    pub fn begin(&mut self) -> u32 {
        self.seq = self.seq.wrapping_add(1).max(1);
        let _ = self.tx.as_ref().unwrap().send(self.seq);
        self.seq
    }

    /// Mailbox of run `il` on the device.
    pub fn mb(&self, il: usize) -> u64 {
        assert!(il < self.n_slots, "InkWorker: mailbox slot {il} out of range (n_slots={})", self.n_slots);
        let byte_off = self.layout.layer_byte_offset(il).expect("InkWorker::mb: mailbox byte offset overflow");
        self.dev.checked_add(byte_off as u64).expect("InkWorker::mb: device address overflow")
    }

    /// The routing of run `il` in the last token: (expert, slot or -1) for each of its k experts.
    pub fn routing(&self, il: usize) -> Vec<(usize, i32)> {
        assert!(il < self.n_slots, "InkWorker: mailbox slot {il} out of range (n_slots={})", self.n_slots);
        let k = self.layout.k();
        let base = self.layout.layer_word_offset(il).expect("InkWorker::routing: mailbox offset overflow");
        let mut v = vec![0u32; (3 * k).next_multiple_of(4)];
        unsafe { read_wc((self.host as *const u32).add(base + IDS), &mut v) };
        (0..k).map(|j| (v[j] as usize, v[2 * k + j] as i32)).collect()
    }

    /// Time the worker spent computing experts.
    pub fn busy(&self) -> std::time::Duration { std::time::Duration::from_nanos(self.busy_ns.load(Ordering::Relaxed)) }
}

impl Drop for InkWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.tx = None;
        if let Some(t) = self.thread.take() { let _ = t.join(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::GpuTensor;

    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct Aligned16([u32; 4]);

    #[derive(Clone, Copy)]
    enum MailboxMode {
        Aligned,
        Misaligned,
        Null,
    }

    struct MockBackend {
        mode: MailboxMode,
    }

    impl Backend for MockBackend {
        fn name(&self) -> &'static str { "mock-ink-worker" }
        fn device(&self) -> String { "mock".into() }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> { Ok(Buf::new(0x1000, bytes.max(1), ())) }
        fn htod(&self, _src: &[u8], _dst: &Buf, _off: usize) -> anyhow::Result<()> { Ok(()) }
        fn dtoh(&self, _src: &Buf, _off: usize, _dst: &mut [u8]) -> anyhow::Result<()> { Ok(()) }
        fn dtod(&self, _a: &Buf, _b: usize, _c: &Buf, _d: usize, _e: usize) -> anyhow::Result<()> { Ok(()) }
        fn memset(&self, _dst: &Buf) -> anyhow::Result<()> { Ok(()) }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
        fn sync(&self) -> anyhow::Result<()> { Ok(()) }
        fn graph(&self, _k: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
        fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
            let n = words.max(1);
            match self.mode {
                MailboxMode::Aligned => {
                    let blocks = n.div_ceil(4);
                    let mut v = vec![Aligned16([0; 4]); blocks].into_boxed_slice();
                    let ptr = v.as_mut_ptr().cast::<u32>();
                    let bytes = v.len() * std::mem::size_of::<Aligned16>();
                    Ok((Buf::new(0x2000, bytes, v), ptr))
                }
                MailboxMode::Misaligned => {
                    let blocks = n.div_ceil(4) + 1;
                    let mut v = vec![Aligned16([0; 4]); blocks].into_boxed_slice();
                    let ptr = unsafe { v.as_mut_ptr().cast::<u32>().add(1) };
                    let bytes = n * std::mem::size_of::<u32>();
                    Ok((Buf::new(0x2000, bytes, v), ptr))
                }
                MailboxMode::Null => {
                    let bytes = n * std::mem::size_of::<u32>();
                    Ok((Buf::new(0x2000, bytes, ()), std::ptr::null_mut()))
                }
            }
        }
        fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
        fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
        fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemm_dense(&self, _w: &GpuTensor, _n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemv(&self, _w: &GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { Ok(()) }
        fn gemvn(&self, _w: &GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemvq(&self, _w: &GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
        fn dequant(&self, _w: &GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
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
        fn deltanet(&self, _y: u64, _s: u64, _b: u64, _g: u64, _d: u64, _a: u64, _o: u64, _nk: usize, _nv: usize, _i: bool, _dk: usize, _dv: usize, _sc: f32, _t: usize, _ych: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> { Ok(()) }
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

    fn test_cfg() -> Inkling2Config {
        Inkling2Config {
            n_layer: 2,
            n_ctx: 64,
            n_embd: 16,
            n_head: 1,
            n_head_kv: 1,
            head_dim: 16,
            n_expert: 4,
            n_used: 2,
            n_ff_exp: 16,
            n_vocab: 32,
            eps: 1e-6,
            n_swa: 16,
            swa: vec![false, false],
            n_conv: 2,
            exp_scale: 1.0,
            situ_beta: 1.0,
            situ_linear_beta: 1.0,
            block_size: 1,
            softcap: 0.0,
            n_rel: 1,
            rel_extent: 1,
            qk_clip: 0.0,
            rel_clip: 0.0,
            log_floor: 1.0,
            log_alpha: 0.0,
            loop_start: 0,
            loop_end: 1,
            loop_count: 1,
            ctx: 64,
        }
    }

    #[test]
    fn new_rejects_out_of_range_expert_layer() {
        let be = MockBackend { mode: MailboxMode::Aligned };
        let cfg = test_cfg();
        let err = match InkWorker::new(&be, &cfg, vec![(0, 2)], vec![None, None]) {
            Ok(_) => panic!("expected out-of-range ip to be rejected"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("expert layer index 2 out of range"), "{err:#}");
    }

    #[test]
    fn new_rejects_misaligned_and_null_host_pointer() {
        let cfg = test_cfg();
        for mode in [MailboxMode::Misaligned, MailboxMode::Null] {
            let be = MockBackend { mode };
            let err = match InkWorker::new(&be, &cfg, vec![(0, 0)], vec![None]) {
                Ok(_) => panic!("expected invalid host pointer to be rejected"),
                Err(e) => e,
            };
            assert!(err.to_string().contains("non-null and 16-byte aligned"), "{err:#}");
        }
    }

    #[test]
    fn valid_slots_return_mailbox_addr_and_routing() {
        let be = MockBackend { mode: MailboxMode::Aligned };
        let cfg = test_cfg();
        let w = InkWorker::new(&be, &cfg, vec![(0, 0), (1, 1)], vec![None, None]).unwrap();
        let stride_bytes = (w.layout().stride() * std::mem::size_of::<u32>()) as u64;
        assert_eq!(w.mb(0), 0x2000);
        assert_eq!(w.mb(1), 0x2000 + stride_bytes);
        assert_eq!(w.routing(0), vec![(0, 0); cfg.n_used]);
        assert_eq!(w.routing(1), vec![(0, 0); cfg.n_used]);
    }

    #[test]
    #[should_panic(expected = "mailbox slot 2 out of range")]
    fn mb_panics_when_slot_out_of_range() {
        let be = MockBackend { mode: MailboxMode::Aligned };
        let cfg = test_cfg();
        let w = InkWorker::new(&be, &cfg, vec![(0, 0), (1, 1)], vec![None, None]).unwrap();
        let _ = w.mb(2);
    }

    #[test]
    #[should_panic(expected = "mailbox slot 2 out of range")]
    fn routing_panics_when_slot_out_of_range() {
        let be = MockBackend { mode: MailboxMode::Aligned };
        let cfg = test_cfg();
        let w = InkWorker::new(&be, &cfg, vec![(0, 0), (1, 1)], vec![None, None]).unwrap();
        let _ = w.routing(2);
    }
}
