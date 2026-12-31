//! One decode token on the device: the stream, the depth mix, the loop controllers, the attention rows and the
//! convolution state stay in VRAM. A layer run comes back to the host once, for the router's input; the routed
//! experts then run where `Inkling2Model::plan` puts them, as in `ffn`.
//! `Inkling2Model::run` is the reference and the path of a prompt chunk. The attention rows and the convolution
//! state move between the two when the other side runs next (`to_device`, `to_host`).
//! The state is made at the first decoded token, after the prompt filled the expert cache, so `room` frees the least
//! recently used experts when VRAM is short.
use super::*;
use crate::backend::{Backend, Buf, GemvInput, GpuTensor};
use crate::deepseek::mat::dev::{self, SlabBuf};
use crate::quant::GgmlType;
use half::slice::HalfBitsSliceExt;
use std::sync::Arc;

fn situ_needs_float(be: &dyn Backend, ty: GgmlType) -> bool {
    // Opted-in Vulkan Q8_0 consumes the float activation and packs privately.
    ty.float_x() || (be.name() == "vulkan" && be.gemv_input(ty) == GemvInput::F32)
}

/// Contiguous all-expert weights + F32 router uploaded once for a layer, enabling zero-round-trip GPU MoE.
struct FullExps {
    /// The GPU of the slabs: 0, or 1 when GPU 0 had no room (the FFN of that layer runs there, see `Remote`).
    part: usize,
    _gi: Arc<SlabBuf>,
    gate_inp: GpuTensor,
    bias: Arc<SlabBuf>,
    gu: Arc<SlabBuf>,
    gu_ty: GgmlType,
    gu_rows: usize,
    gu_cols: usize,
    gu_stride: usize,
    dn: Arc<SlabBuf>,
    dn_ty: GgmlType,
    dn_rows: usize,
    dn_cols: usize,
    dn_stride: usize,
    gu_scale: Option<Arc<SlabBuf>>,
    dn_scale: Option<Arc<SlabBuf>>,
}

struct DLayer { res_query: Option<Buf>, norms: Buf, q_clip: Buf, rel_bias: Buf, rel_clip: Buf, convs: [Buf; 4], ffn_query: Buf, ffn_norm: Buf, full_exps: Option<FullExps> }
/// The controllers of a core layer, Q, K, V and FFN one after another, as f16.
struct DLoop { msg_query: Buf, down: Buf, gain: Buf, forget: Buf }
/// Attention rows as f16 `[row][key head][channel]` and the four convolution histories, one after another. A
/// sliding-window slot is a ring of `n_swa` rows (position p in row p % n_swa); the others grow.
struct DSlot { k: Buf, v: Buf, hist: Buf, cap: usize }

/// What GPU 1 needs to run the FFN of the layers whose experts live there: a decode scratch (`s`) and, from the first
/// prompt chunk on, a prefill scratch. The activations come over the host once per layer run (about 10 KB per token).
struct Remote { part: usize, scr: Buf, s: Scratch, pf: Option<PrefillScratch> }

/// Tokens of one prompt chunk on the device: `STRATA_DS_PF_TOKENS` (default 2048 on one card, 512 on two or more;
/// at most 2048). On one card each chunk copies the pool's missing experts into the
/// staging slots again, so a longer chunk spreads that copy over more tokens; the scratch costs about 0.55 GB of VRAM
/// per 1024 rows, and `prefill_rows` halves the chunk when VRAM has no room for it.
static AUTO_PF_TOKENS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(super) fn pf_tokens() -> usize {
    if let Ok(v) = std::env::var("STRATA_DS_PF_TOKENS")
        && let Ok(n) = v.parse::<usize>()
    {
        return n.clamp(1, 2048);
    }
    let auto = AUTO_PF_TOKENS.load(std::sync::atomic::Ordering::Relaxed);
    if auto > 0 { return auto; }
    let multi = std::env::var("STRATA_DS_DEVICES")
        .map_or(false, |v| v.split(',').filter(|d| !d.trim().is_empty()).count() > 1);
    if multi { 512 } else { 2048 }
}

/// Device addresses of the regions of the decode scratch buffer (`sc` lives in `Device::sc_buf` so `--ctx` scales dynamically).
#[derive(Clone, Copy)]
pub(super) struct Scratch {
    cur: u64, x: u64, blocks: u64, bank: u64, outb: u64, prelude: u64, msg: u64, ins: u64, ins2: u64, gate: u64, nrm: u64, nrm_xq: u64,
    q: u64, r: u64, sink: u64, og: u64, k: u64, v: u64, kp: u64, vp: u64, att: u64, proj: u64, h: u64, h2: u64, hn: u64, wh: u64, step: u64,
    y: u64, d: u64, ids: u64, xh: u64, xq: u64, wc: u64, rlogits: u64, amax: u64, pos: u64, acc: u64, logits: u64, end: u64,
}

impl Scratch {
    fn at(base: u64, c: &Inkling2Config, rank: usize, vocab: usize) -> Self {
        let (n, q, mut a) = (c.n_embd, c.n_head * c.head_dim, base);
        let xq_row_floats = (n + n.div_ceil(32) * 4).div_ceil(16) * 4;
        // Every region starts at a multiple of 4 floats (16 bytes): `situ_q` and the other kernels read `float4`, and
        // an unaligned address faults on CUDA. `wh` and `step` are padded at their fields too, so a reader of
        // `c.n_used` floats reads what it always did; the rounding here also covers `ids`, `wc`, `pos` and any other
        // region whose width is not a multiple of 4 floats on some config.
        let mut f = |floats: usize| {
            let at = a;
            a += 4 * floats.next_multiple_of(4) as u64;
            at
        };
        Scratch {
            cur: f(n), x: f(n), blocks: f(4 * n), bank: f(4 * n), outb: f(n), prelude: f(n), msg: f(4 * n), ins: f(3 * n), ins2: f(3 * n),
            gate: f(4 * rank), nrm: f(3 * n), nrm_xq: f(3 * xq_row_floats), q: f(q), r: f(c.n_head * c.n_rel), sink: f(c.n_head), og: f(q), k: f(c.n_head_kv * c.head_dim),
            v: f(c.n_head_kv * c.head_dim), kp: f(c.n_head_kv * c.n_conv), vp: f(c.n_head_kv * c.n_conv), att: f(q), proj: f(n), h: f(n),
            h2: f(n), hn: f(n), wh: f(c.n_used.next_multiple_of(4)), step: f(4), y: f(c.n_used * 2 * c.n_ff_exp), d: f(c.n_used * n), ids: f(3 * c.n_used), xh: f(n), xq: f(c.n_used * c.n_ff_exp), wc: f(c.n_used + n), rlogits: f(c.n_expert), amax: f(16), pos: f(1), acc: f(n),
            logits: f(vocab), end: a - base,
        }
    }

    /// Every region starts on a multiple of 4 floats and the buffer's total is one too: the kernels that read `float4`
    /// need the first, and `end` is the size the scratch buffer is allocated with, so a misaligned `end` would make
    /// the last region run past the allocation. `end` is an offset from `base` (the size), so it is checked directly
    /// rather than against `base`.
    #[cfg(test)]
    pub(super) fn aligned(base: u64, c: &Inkling2Config, rank: usize, vocab: usize) -> bool {
        let s = Self::at(base, c, rank, vocab);
        [s.cur, s.x, s.blocks, s.bank, s.outb, s.prelude, s.msg, s.ins, s.ins2, s.gate, s.nrm, s.nrm_xq, s.q, s.r,
            s.sink, s.og, s.k, s.v, s.kp, s.vp, s.att, s.proj, s.h, s.h2, s.hn, s.wh, s.step, s.y, s.d, s.ids, s.xh,
            s.xq, s.wc, s.rlogits, s.amax, s.pos, s.acc, s.logits]
            .iter().all(|&at| (at - base) % 16 == 0)
            && s.end % 16 == 0
    }
}

#[derive(Clone, Copy)]
struct PrefillLayout {
    cur: u64, x: u64, blocks: u64, bank: u64, outb: u64, prelude: u64, msg: u64,
    ins: u64, ins2: u64, gate: u64, nrm: u64, nrm_xq: u64, xh: u64,
    q: u64, r: u64, sink: u64, og: u64, k: u64, k2: u64, v: u64, v2: u64, kp: u64, vp: u64,
    att: u64, proj: u64, h: u64, h2: u64, hn: u64, acc2: u64,
    rlogits: u64, ids: u64, wts: u64, gsc: u64, y: u64, d: u64, xq: u64, end: u64,
}

impl PrefillLayout {
    fn at(base: u64, c: &Inkling2Config, rank: usize, cmax: usize) -> Self {
        let (n, nh, nkv, hd) = (c.n_embd, c.n_head, c.n_head_kv, c.head_dim);
        let (qd, kw, nr, nc, nf, k) = (nh * hd, nkv * hd, c.n_rel, c.n_conv, c.n_ff_exp, c.n_used);
        let xq_row = (n + n.div_ceil(32) * 4).div_ceil(16) * 4;
        let xq_nf_row = (nf + nf.div_ceil(32) * 4).div_ceil(16) * 4;
        let f = |a: &mut u64, floats: usize| { let at = *a; *a += 4 * floats.next_multiple_of(4) as u64; at };
        let mut a = base;
        // Persistent across both Attention and FFN phases of a layer (and across layers).
        let cur = f(&mut a, cmax * n);
        let x = f(&mut a, cmax * n);
        let blocks = f(&mut a, 4 * cmax * n);
        let bank = f(&mut a, 4 * cmax * n);
        let outb = f(&mut a, cmax * n);
        let prelude = f(&mut a, cmax * n);
        let msg = f(&mut a, 4 * cmax * n);
        let gate = f(&mut a, cmax * 4 * rank);
        // Attention-only and FFN-only scratch have strictly disjoint lifetimes inside every layer, so alias them
        // starting at `phase_base` (~75 MiB saved at cmax = 512 on Inkling 2 Mini).
        let phase_base = a;
        let ins = f(&mut a, 3 * cmax * n);
        let ins2 = f(&mut a, 3 * cmax * n);
        let nrm = f(&mut a, 3 * cmax * n);
        let nrm_xq = f(&mut a, 3 * cmax * xq_row);
        let q = f(&mut a, cmax * qd);
        let r = f(&mut a, cmax * nh * nr);
        let sink = f(&mut a, cmax * nh);
        let og = f(&mut a, cmax * qd);
        let k_buf = f(&mut a, cmax * kw);
        let k2 = f(&mut a, cmax * kw);
        let v = f(&mut a, cmax * kw);
        let v2 = f(&mut a, cmax * kw);
        let kp = f(&mut a, cmax * nkv * nc);
        let vp = f(&mut a, cmax * nkv * nc);
        let att = f(&mut a, cmax * qd);
        let proj = f(&mut a, cmax * n);
        let attn_end = a;

        a = phase_base;
        let xh = f(&mut a, cmax * xq_row);
        let h = f(&mut a, cmax * n);
        let h2 = f(&mut a, cmax * n);
        let hn = f(&mut a, cmax * n);
        let acc2 = f(&mut a, cmax * n);
        let rlogits = f(&mut a, cmax * c.n_expert);
        let ids = f(&mut a, cmax * k);
        let wts = f(&mut a, cmax * k);
        let gsc = f(&mut a, cmax * k);
        let y = f(&mut a, cmax * k * 2 * nf);
        let d = f(&mut a, cmax * k * n);
        let xq = f(&mut a, cmax.min(16) * k * xq_nf_row);
        let end = attn_end.max(a) - base;
        Self {
            cur, x, blocks, bank, outb, prelude, msg,
            ins, ins2, gate, nrm, nrm_xq, xh,
            q, r, sink, og, k: k_buf, k2, v, v2, kp, vp,
            att, proj, h, h2, hn, acc2,
            rlogits, ids, wts, gsc, y, d, xq, end,
        }
    }
}

pub(super) const VERIFY_MAX: usize = 16;
const DSPARK_VISITS: [usize; 3] = [5, 23, 41];

struct PrefillScratch {
    max_nt: usize,
    buf: Buf,
    acc_buf: Buf,
    kc_tmp: Buf,
    vc_tmp: Buf,
    meta: Buf,
    logits_buf: Buf,
    dspark_buf: Buf,
    hist_bak: Buf,
    conv_log: Buf,
    swa_kc_log: Buf,
    swa_vc_log: Buf,
    verify_sc: Buf,
    att_xq: Buf,
    commit_ptrs: Buf,
    commit_ptrs_vals: Vec<u64>,
    p: PrefillLayout,
}

impl PrefillScratch {
    /// Bytes `alloc` takes (plus a little for the allocator).
    fn bytes(be: &dyn Backend, c: &Inkling2Config, rank: usize, vocab_rows: usize, max_nt: usize, light: bool) -> usize {
        let (kw, n_slot) = (c.n_head_kv * c.head_dim, c.n_slot());
        let rb = 2 * be.kv_words(kw, c.head_dim).max(be.kv_words_v(kw, c.head_dim));
        let lay = PrefillLayout::at(0, c, rank, max_nt).end as usize;
        let swa = (n_slot * VERIFY_MAX * rb).max(1024);
        let qd = c.n_head * c.head_dim;
        let vsc = 4 * VERIFY_MAX * c.n_head * 16 * (c.head_dim + 2) + VERIFY_MAX * (qd + qd / 8);
        let extra = if light { 0 } else {
            2 * max_nt * rb + 4 * VERIFY_MAX * vocab_rows + 16 * max_nt * c.n_embd + 4 * n_slot * hists(c).1
                + 4 * n_slot * VERIFY_MAX * (2 * kw + 2 * c.n_embd) + 2 * swa + vsc
        };
        lay + 4 * max_nt * c.n_embd + (40 * max_nt * c.n_used).max(1024) + extra + (16 << 20)
    }

    /// `light`: only what the routed experts of a layer need (GPU 1 runs nothing else): the attention logs are tiny.
    fn alloc(be: &dyn Backend, c: &Inkling2Config, rank: usize, vocab_rows: usize, max_nt: usize, light: bool) -> Result<Self> {
        let lay0 = PrefillLayout::at(0, c, rank, max_nt);
        let buf = be.alloc(lay0.end as usize)?;
        let p = PrefillLayout::at(buf.addr(), c, rank, max_nt);
        let acc_buf = be.alloc(4 * max_nt * c.n_embd)?;
        let kw = c.n_head_kv * c.head_dim;
        // Row bytes of the wider side: the scratch holds K rows or V rows, each at its own stride.
        let rb = 2 * be.kv_words(kw, c.head_dim).max(be.kv_words_v(kw, c.head_dim));
        let kv_bytes = if light { 256 } else { max_nt * rb };
        let (kc_tmp, vc_tmp) = (be.alloc(kv_bytes)?, be.alloc(kv_bytes)?);
        let max_np = max_nt * c.n_used;
        let meta = be.alloc((40 * max_np).max(1024))?;
        let lt = |b: usize| if light { 256 } else { b };
        let logits_buf = be.alloc(lt(4 * VERIFY_MAX * vocab_rows))?;
        let dspark_buf = be.alloc(lt(4 * 4 * max_nt * c.n_embd))?;
        let n_slot = c.n_slot();
        let hist_bak = be.alloc(lt(4 * n_slot * hists(c).1))?;
        let conv_log = be.alloc(lt(4 * n_slot * VERIFY_MAX * (2 * kw + 2 * c.n_embd)))?;
        let swa_log_bytes = lt((n_slot * VERIFY_MAX * rb).max(1024));
        let (swa_kc_log, swa_vc_log) = (be.alloc(swa_log_bytes)?, be.alloc(swa_log_bytes)?);
        let qd = c.n_head * c.head_dim;
        let verify_sc = be.alloc(lt(4 * VERIFY_MAX * c.n_head * 16 * (c.head_dim + 2)))?;
        let att_xq = be.alloc(lt((VERIFY_MAX * (qd + qd / 8)).next_multiple_of(16)))?;
        let commit_ptrs = be.alloc(lt((n_slot * 3 * 8).max(64)))?;
        Ok(Self {
            max_nt, buf, acc_buf, kc_tmp, vc_tmp, meta, logits_buf, dspark_buf,
            hist_bak, conv_log, swa_kc_log, swa_vc_log, verify_sc, att_xq,
            commit_ptrs, commit_ptrs_vals: Vec::new(), p,
        })
    }
}

pub(super) struct Device {
    layers: Vec<DLayer>,
    loops: Vec<DLoop>,
    slots: Vec<DSlot>,
    out_query: Buf,
    out_norm: Buf,
    scr: Buf,
    sc_buf: Buf,
    pf: Option<PrefillScratch>,
    s: Scratch,
    rank: usize,
    /// Every layer's experts run on the device: in a slab, or in `pool` with the CPU worker for the rest.
    all_full: bool,
    /// GPU 1's share of the FFN layers (None when every layer's experts are on GPU 0).
    rem: Option<Remote>,
    /// With `rem`: the loop layers are all on GPU 0, so the loop runs as one graph, and the layers around it launch one by one.
    seg_graph: bool,
    /// Blocks in the depth mix after the loop (what `layer_attn` counted when the loop graph was recorded).
    loop_nb: usize,
    /// VRAM slots and the CPU worker for the layers without a slab (decode only; None under `--fixed-experts`).
    pool: Option<super::pool::Pool>,
    /// Keys of the recorded `step_fast` graphs, by `argmax`, and of `core_graph` (0: none).
    graph_keys: [u64; 3],
    /// Keys of the recorded `verify_forward` graphs.
    verify_graph_keys: Vec<u64>,
    /// Positions whose rows both sides hold, and whether the device has run tokens after them.
    synced: usize,
    ahead: bool,
    /// The paged KV streaming pool for the full-attention layer-executions (`Some` when `--kv-stream` is on). `None`
    /// otherwise, when the contiguous `DSlot.k`/`v` caches are used. Step B wires the paged attention through it.
    kvrt: Option<crate::kv_runtime::KvRuntime>,
    /// One page-table buffer per full-attention layer-execution (n_pages I32s each), when `kvrt` is `Some`: each
    /// layer's table is uploaded just before that layer's own store + attention (`layer_table`), so no layer's
    /// upload can overwrite another's before it is read. Allocated once at the context's full page count.
    ptables: Vec<Buf>,
}

fn up<T: crate::backend::Plain>(be: &dyn Backend, v: &[T]) -> Result<Buf> {
    let b = be.alloc(size_of_val(v))?;
    be.put(v, &b, 0)?;
    Ok(b)
}

fn f(floats: usize) -> u64 { 4 * floats as u64 }

/// Rows of a K/V buffer that grows to hold `need`: a quarter more, so that a reply does not grow it at every token
/// and a long prompt does not take twice its rows from the experts.
/// K/V rows the expert pool leaves room for at load; a longer context rebuilds the pool in `prepare`.
const KV_RESERVE: usize = 16384;

fn grown(need: usize, max_ctx: usize) -> usize { (need + need / 4).next_multiple_of(1024).min(max_ctx) }

/// The `--vram-margin` the backend holds free on GPU 0, which what the forward allocates later has to leave alone:
/// 0 when the flag was not given (the margin only sized the pool then).
fn margin_held() -> usize { if crate::backend::margin_floor() { crate::deepseek::mat::dev_margin() } else { 0 } }

/// Frees expert cache entries until `need` bytes are free on GPU 0 above the margin the backend holds.
fn room(d: &mut dev::Dev, need: usize) {
    let need = need + margin_held();
    let free = d.parts[0].be.mem_info().map_or(0, |m| m.0);
    if free < need { d.release(0, need - free); }
}

/// Bytes GPU 0 still needs free after the expert pool: the K/V rows of the layers that grow, to `rows` (the configured
/// context), plus as many again for the rows they hold during a growth (`prepare` allocates the new buffer before it
/// frees the old, and after earlier prompts the old one can be up to `rows` long, not the rows of the load), the
/// score buffer for them, the prefill scratch of `pf_tokens()` rows (allocated before the K/V growth) and the reserve
/// `prepare` keeps. The pool leaves this much (or `--vram-margin`, whichever is larger) free, so the K/V growth of a 16k
/// prompt finds the room it needs instead of dropping the pool, and the prompt scratch is allocated once instead of
/// being halved to 256 rows (`prefill_rows`).
/// `STRATA_KV_HOST=1`: place Inkling 2's growing full-attention KV slots in host-visible GTT memory on Vulkan,
/// keeping all 24/24 expert slabs and 40/48 SWA rings in VRAM so 128K+ contexts run without slab eviction.
pub(crate) fn ink_kv_host() -> bool {
    std::env::var("STRATA_KV_HOST").is_ok_and(|v| v != "0" && !v.is_empty())
}

fn state_bytes(be: &dyn Backend, c: &Inkling2Config, kw: usize, rows: usize, nt: usize, vocab_rows: usize, rank: usize) -> usize {
    let n_att = (0..c.n_slot()).filter(|&il| !c.swa[layer_of(c, il)]).count();
    let kv = |r: usize| 2 * n_att * r * be.kv_row_words(kw, c.head_dim);
    if be.name() == "vulkan" {
        // Vulkan command buffers take < 4 MiB (not a 512 MiB CUDA graph), `Scratch` and initial KV rows are already
        // allocated before the slab loop, and `prepare` grows KV one buffer at a time.
        let kv_vram = if ink_kv_host() { 0 } else { kv(rows) };
        kv_vram + sc_bytes(c, rows) + PrefillScratch::bytes(be, c, rank, vocab_rows, nt, false) + (192 << 20)
    } else {
        2 * kv(rows) + sc_bytes(c, rows) + PrefillScratch::bytes(be, c, rank, vocab_rows, nt, false)
            + Scratch::at(0, c, rank, vocab_rows).end as usize + (512 << 20)
    }
}

/// The paged KV streaming pool for the full-attention layer-executions, when `--kv-stream` is on
/// (`STRATA_KV_STREAM`); `None` otherwise (the contiguous `DSlot.k`/`v` caches are used). The pool keeps `n_slots`
/// resident pages per full-attention layer in VRAM (sized from `--kv-resident-mib`, the K+V of every layer per cell;
/// 0 = a quarter of the free VRAM) + one ring slot of `n_ring` pages per layer the attended non-resident pages stream through.
/// `k_row`/`v_row` are the bytes one cell's K (or V) row takes in the active KV format, so the pool is laid out like
/// `DSlot` (value offset `(pos * nkv + kh) * hd + col`). Step B drives it per layer.
fn paged_kvrt(be: &dyn Backend, c: &Inkling2Config, max_ctx: usize) -> Option<crate::kv_runtime::KvRuntime> {
    if !crate::kv_stream::enabled() || be.name() == "metal" { return None; }
    // The paged kernels implement modes 0..3 (f16/q8/q4/q2); turbo modes and q5 are not paged.
    if crate::cuda::kv_k_mode() >= 4 || crate::cuda::kv_v_mode() >= 4 { return None; }
    if crate::cuda::llama_numerics() { return None; }
    let kw = c.n_head_kv * c.head_dim;
    let (k_row, v_row) = (be.kv_words(kw, c.head_dim) * 2, be.kv_words_v(kw, c.head_dim) * 2);
    let n_layers = (0..c.n_slot()).filter(|&il| !c.swa[layer_of(c, il)]).count();
    if n_layers == 0 { return None; }
    let page_size = crate::kv_stream::PAGE_SIZE;
    let n_pages = max_ctx.div_ceil(page_size);
    let mib = std::env::var("STRATA_KV_RESIDENT_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
    let resident = if mib > 0 { mib * (1 << 20) } else { be.mem_info().map_or(0, |m| m.0) / 4 };
    let n_slots = crate::kv_stream::KvStream::slots_for(resident, n_layers * (k_row + v_row)).min(n_pages.max(1));
    if n_slots == 0 { return None; }
    // The ring slots hold the attended non-resident pages a ubatch streams; prefill and decode both attend every
    // page 0 .. n_kv on Inkling 2, so size the ring to the non-resident page span (it is only two shared banks, not
    // one per layer, so it does not grow per layer).
    let n_ring = n_pages.saturating_sub(n_slots).max(1);
    // Two ping-pong ring banks: each layer streams its attended non-resident pages just before its own attention
    // (`layer_table`), so a bank's next writer is two layers back and its stream-in is queued after this layer's
    // attention is submitted ‒ the ordering `gpu_model`'s paged path relies on. One bank per layer would cost
    // `n_layers` x the ring in VRAM (~4 GiB at 60 layers), defeating the pool's purpose.
    match crate::kv_runtime::KvRuntime::new(be, n_layers, n_slots, 0, n_ring, 2, page_size, k_row, v_row, n_pages, k_row + v_row) {
        Ok(rt) => Some(rt),
        Err(e) => { crate::say!("inkling2: paged KV pool not allocated ({e:#}); the contiguous caches are used"); None }
    }
}

/// Bytes of the attention partials for `rows` full-attention rows.
fn sc_bytes(c: &Inkling2Config, rows: usize) -> usize { 4 * c.n_head * rows.div_ceil(64) * (c.head_dim + 2) }

/// `moe_gemv` operands for matrices at `ptrs`: the lowest address, a step every address is a multiple of from it, and
/// each one's index in steps. None when an index does not fit an i32.
fn slab(ptrs: &[u64]) -> Option<(u64, usize, Vec<i32>)> {
    let base = *ptrs.iter().min()?;
    let gcd = |mut a: u64, mut b: u64| { while b != 0 { (a, b) = (b, a % b); } a };
    let step = ptrs.iter().fold(0, |g, &p| gcd(g, p - base)).max(1);
    Some((base, step as usize, ptrs.iter().map(|&p| i32::try_from((p - base) / step).ok()).collect::<Option<_>>()?))
}

/// The kernels index the scratch buffer and the small tensors with the config's sizes and do not check bounds: a file
/// whose tensors have other lengths runs on the host, where a wrong length panics instead of reading or writing past a
/// buffer on the card.
fn shapes_fit(m: &Inkling2Model, rank: usize) -> bool {
    let c = &m.cfg;
    let (n, q, kw, nh, nc, nf) = (c.n_embd, c.n_head * c.head_dim, c.n_head_kv * c.head_dim, c.n_head, c.n_conv, c.n_ff_exp);
    let mat = |x: &Mat, rows: usize, cols: usize| x.rows == rows && x.cols == cols;
    // Residual blocks held at once: those of the prelude, one pass of the core and the coda (the `blocks` region).
    let starts = |r: std::ops::Range<usize>| r.filter(|i| i % c.block_size == 0).count();
    let blocks = starts(0..c.loop_start) + starts(c.loop_start..c.loop_end) + starts(c.loop_end..c.n_layer);
    blocks <= 4 && rank > 0 && mat(&m.output, m.output.rows, n) && m.out_query.len() == n && m.out_norm.len() == n
        && m.loops.iter().all(|l| {
            l.msg_query.len() == 4 * n && [(&l.down, 2 * n), (&l.gain, n), (&l.forget, n)].iter().all(|(w, cols)| w.len() == 4 && w.iter().all(|x| x.len() == rank * cols))
        })
        && m.layers.iter().all(|l| {
            let (gu, dn) = (l.gate_up.expert_host(0, c.n_expert), l.down.expert_host(0, c.n_expert));
            [(&l.wq, q), (&l.gate, q), (&l.wk, kw), (&l.wv, kw), (&l.rel, nh * c.n_rel), (&l.sink, nh)].iter().all(|(x, r)| mat(x, *r, n))
                && mat(&l.wo, n, q) && mat(&gu, 2 * nf, n) && mat(&dn, n, nf)
                && l.conv_proj.as_ref().is_none_or(|p| p.iter().all(|x| mat(x, c.n_head_kv * nc, n)))
                && l.res_query.as_ref().is_none_or(|r| !r.is_empty() && r.len() % n == 0 && r.len() <= 3 * n)
                && (1..=3).contains(&l.norms.len()) && l.norms.iter().all(|x| x.len() == n)
                && l.q_clip.len() == q && l.rel_clip.len() == nh * c.n_rel && l.rel_bias.len() == c.n_rel * c.rel_extent
                && [kw, kw, n, n].iter().zip(&l.convs).all(|(ch, w)| w.len() == ch * nc)
                && l.ffn_query.len() == n && l.ffn_norm.len() == n
        })
}

/// The layer whose weights slot `il` runs.
/// (slot, layer) of each layer run of a token, in the order it runs them.
fn run_order(c: &Inkling2Config) -> Vec<(usize, usize)> {
    let core = c.loop_end - c.loop_start;
    let mut runs: Vec<(usize, usize)> = (0..c.loop_start).map(|il| (il, il)).collect();
    for pass in 0..c.loop_count {
        runs.extend((c.loop_start..c.loop_end).map(|ip| (if pass == 0 { ip } else { c.n_layer + (pass - 1) * core + ip - c.loop_start }, ip)));
    }
    runs.extend((c.loop_end..c.n_layer).map(|il| (il, il)));
    runs
}

fn layer_of(c: &Inkling2Config, il: usize) -> usize {
    if il < c.n_layer { il } else { c.loop_start + (il - c.n_layer) % (c.loop_end - c.loop_start) }
}

/// Floats in the histories of a slot's K, V, attention-output and FFN-output convolutions, and where each starts.
fn hists(c: &Inkling2Config) -> ([usize; 4], usize) {
    let (kw, n, m) = (c.n_head_kv * c.head_dim, c.n_embd, c.n_conv - 1);
    ([0, m * kw, 2 * m * kw, 2 * m * kw + m * n], 2 * m * (kw + n))
}

/// The runs of the positions `from..to` that are contiguous rows of a slot: `(first position, first row, rows)`.
fn runs(from: usize, to: usize, ring: usize) -> impl Iterator<Item = (usize, usize, usize)> {
    let mut a = from.max(to.saturating_sub(ring));
    std::iter::from_fn(move || (a < to).then(|| {
        let b = to.min((a / ring + 1) * ring);
        let r = (a, a % ring, b - a);
        a = b;
        r
    }))
}

impl Device {
    pub(super) fn slab_layers(&self) -> usize { self.layers.iter().filter(|l| l.full_exps.is_some()).count() }

    /// The index of the full-attention layer-execution `il` among the full-attention layer-executions (its layer in the
    /// paged pool), or `None` when `il` is not full-attention or the paged pool (`kvrt`) is off. The pool is laid out in
    /// `il` order, so this is the count of full-attention executions before `il`.
    fn paged_layer_of(&self, c: &Inkling2Config, il: usize) -> Option<usize> {
        if self.kvrt.as_ref().is_none() || c.swa[layer_of(c, il)] { return None; }
        Some((0..il).filter(|&j| !c.swa[layer_of(c, j)]).count())
    }

    /// Whether the paged KV pool is on (`--kv-stream`). When so, the full-attention layers read/write the pool through
    /// the page table instead of the contiguous `DSlot.k`/`v`, + the decode runs one by one (out of the captured graphs;
    /// `ink_attn_paged_pos`, paged decode inside graphs, is the perf follow-on).
    fn paged(&self) -> bool { self.kvrt.as_ref().is_some() }

    /// None when a token cannot run on the device: no GPU or more than one, a dense matrix that is not in VRAM, a
    /// shape the kernels do not take, a tensor trace, no room, or `STRATA_DS_DEVICE=0`.
    pub(super) fn new(m: &Inkling2Model) -> Option<Self> {
        let (c, pos) = (&m.cfg, m.toks.len());
        let off = std::env::var("STRATA_DS_DEVICE").is_ok_and(|v| v == "0") || m.trace || std::env::var_os("STRATA_DS_DUMP").or_else(|| std::env::var_os("STRATA_DUMP")).is_some();
        let decline = |why: &str| crate::detail!("inkling2: device path declined ({why}); the tokens run as prompt chunks do");
        if off { return None; }
        if c.n_conv > 8 { decline(&format!("n_conv {}", c.n_conv)); return None; }
        if 128 % c.head_dim != 0 { decline(&format!("head_dim {}", c.head_dim)); return None; }
        if m.loops.is_empty() { decline("no core loop"); return None; }
        let rank = m.loops[0].down[0].len() / (2 * c.n_embd);
        if !shapes_fit(m, rank) { decline("shapes the kernels do not take"); return None; }
        let (kw, nr, ext) = (c.n_head_kv * c.head_dim, c.n_rel, c.rel_extent);
        let full = (2 * (pos + 1)).clamp(4096.min(m.max_ctx), m.max_ctx);
        {
            let Some(g) = dev::get() else { decline("no GPU pool (STRATA_DS_GPU=0?)"); return None };
            let mut d = g.lock().unwrap();
            // Local patch: several GPUs are fine as long as the plain weights are on GPU 0 (see STRATA_DS_PLAIN_FIRST); the
            // experts that live on another GPU run as a third share in `layer`.
            let dense = |x: &Mat| !x.host_only() && d.on_first(x);
            if !dense(&m.output) { decline("the output head is not in VRAM"); return None; }
            if let Some((ip, name)) = m.layers.iter().enumerate().find_map(|(ip, l)| {
                let bad = [("wq", &l.wq), ("wk", &l.wk), ("wv", &l.wv), ("wo", &l.wo), ("gate", &l.gate), ("rel", &l.rel), ("sink", &l.sink)]
                    .into_iter().find(|(_, x)| !dense(x)).map(|(n, _)| n)
                    .or(l.conv_proj.iter().flatten().find(|x| !dense(x)).map(|_| "conv_proj"));
                bad.map(|n| (ip, n))
            }) {
                decline(&format!("layer {ip} weight {name} is not in VRAM")); return None;
            }
            let kv_host = ink_kv_host() && d.parts[0].be.name() == "vulkan";
            let rows: usize = (0..c.n_slot()).map(|il| if c.swa[layer_of(c, il)] { c.n_swa } else if kv_host { 0 } else { full }).sum();
            let kv_bytes = 2 * rows * d.parts[0].be.kv_row_words(kw, c.head_dim);
            room(&mut d, kv_bytes + sc_bytes(c, full) + Scratch::at(0, c, rank, m.output.rows).end as usize + (512 << 20));
        }
        let made = (|| -> Result<Self> {
            let (mut layers, loops, slots, out_query, out_norm, scr, sc_buf) = {
                let d = dev::get().unwrap().lock().unwrap();
                let be = &*d.parts[0].be;
                let layers = m.layers.iter().map(|l| Ok(DLayer {
                    res_query: l.res_query.as_ref().map(|q| up(be, q)).transpose()?,
                    norms: up(be, &l.norms.concat())?,
                    q_clip: up(be, &l.q_clip)?,
                    // The file's order, `[distance][channel]`.
                    rel_bias: up(be, &(0..nr * ext).map(|i| l.rel_bias[i % nr * ext + ext - 1 - i / nr]).collect::<Vec<_>>())?,
                    rel_clip: up(be, &l.rel_clip)?,
                    convs: [up(be, &l.convs[0])?, up(be, &l.convs[1])?, up(be, &l.convs[2])?, up(be, &l.convs[3])?],
                    ffn_query: up(be, &l.ffn_query)?,
                    ffn_norm: up(be, &l.ffn_norm)?,
                    full_exps: None,
                })).collect::<Result<Vec<_>>>()?;
                let half = |w: &[Vec<f16>]| up(be, w.concat().reinterpret_cast());
                let loops = m.loops.iter().map(|l| {
                    Ok(DLoop { msg_query: up(be, &l.msg_query)?, down: half(&l.down)?, gain: half(&l.gain)?, forget: half(&l.forget)? })
                }).collect::<Result<Vec<_>>>()?;
                let (kwk, kwv) = (be.kv_words(kw, c.head_dim), be.kv_words_v(kw, c.head_dim));
                let kv_host = ink_kv_host() && be.name() == "vulkan";
                let slots = (0..c.n_slot()).map(|il| {
                    let is_swa = c.swa[layer_of(c, il)];
                    let rows = if is_swa { c.n_swa } else { full };
                    let alloc_kv = |bytes: usize| -> Result<Buf> {
                        if !is_swa && kv_host {
                            be.alloc_host(bytes)
                        } else {
                            match be.alloc(bytes) {
                                Ok(b) => Ok(b),
                                Err(_) if !is_swa && be.name() == "vulkan" => be.alloc_host(bytes),
                                Err(e) => Err(e),
                            }
                        }
                    };
                    Ok(DSlot { k: alloc_kv(2 * rows * kwk)?, v: alloc_kv(2 * rows * kwv)?, hist: be.zeros::<f32>(hists(c).1)?, cap: rows })
                }).collect::<Result<Vec<_>>>()?;
                let sc_buf = be.alloc(sc_bytes(c, (pos + 1).max(64)))?;
                let (out_query, out_norm, scr) = (up(be, &m.out_query)?, up(be, &m.out_norm)?, be.alloc(Scratch::at(0, c, rank, m.output.rows).end as usize)?);
                (layers, loops, slots, out_query, out_norm, scr, sc_buf)
            };
            let s = Scratch::at(scr.addr(), c, rank, m.output.rows);

            // Preload full-layer expert slabs so selected layers skip CPU routing, uploads, and host syncs.
            // Core loop layers run 3x per token (75% of FFN compute), so they go first, and to GPU 0, where the attention is.
            // Local patch: with two GPUs the layers that run once (outside the loop) prefer GPU 1, and a layer that does not
            // fit on its GPU goes to the other one: every layer's experts end up in VRAM, and the FFN of a layer on GPU 1
            // runs there (`Remote`). GPU 0 keeps free what the state still needs: prompt chunk scratch and KV growth.
            let cpu_share = std::env::var("STRATA_DS_CPU_SHARE").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
            let (mut n_full, mut slab_bytes, mut per_part) = (0usize, 0usize, [0usize; 2]);
            let mut rem: Option<Remote> = None;
            // With the expert pool (`pool`), every layer keeps its most used experts in VRAM instead: no slabs.
            // STRATA_INK_SLABS=1 keeps the slabs and pools only the layers they leave out. One GPU only: a split
            // keeps upstream's slabs on both cards.
            let one_gpu = dev::get().unwrap().lock().unwrap().parts.len() == 1;
            if one_gpu {
                // On <= 14 GiB single cards, aliased Attention/FFN prefill scratch fits 512 tokens while keeping
                // all 24/24 expert slabs + DSpark + 128K Q4 KV 100% VRAM-resident with zero host spill, doubling MoE
                // tile density (16 -> 32 tokens/expert) and halving router readback syncs.
                let total_vram = dev::get().unwrap().lock().unwrap().parts[0].be.mem_info().map_or(usize::MAX, |(_, t)| t);
                AUTO_PF_TOKENS.store(if total_vram <= (14usize << 30) { 768 } else { 2048 }, std::sync::atomic::Ordering::Relaxed);
            } else {
                AUTO_PF_TOKENS.store(512, std::sync::atomic::Ordering::Relaxed);
            }
            let pooled = one_gpu && cpu_share <= 0.0 && std::env::var_os("STRATA_FIXED_EXPERTS").is_none()
                && std::env::var_os("STRATA_INK_SLABS").is_none() && dev::get().unwrap().lock().unwrap().parts[0].be.ink_pool();
            if cpu_share <= 0.0 && c.n_expert <= 512 && c.n_used <= 32 && !pooled {
                let (b_res, f_res) = (64 << 20, 384 << 20);
                let (n_parts, pf_cap, vocab) = (dev::get().unwrap().lock().unwrap().parts.len().min(2), pf_tokens(), m.output.rows);
                let (res0, res1) = {
                    let d = dev::get().unwrap().lock().unwrap();
                    let be0 = &*d.parts[0].be;
                    // The KV rows GPU 0 must still be able to take: all of `--ctx` unless STRATA_DS_KV_TOKENS says less (a
                    // lower value frees room for more expert slabs on GPU 0, at the price of a host fallback past it).
                    let kv_rows = std::env::var("STRATA_DS_KV_TOKENS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(m.max_ctx)
                        .min(m.max_ctx).max(full);
                    let n_att = (0..c.n_slot()).filter(|&il| !c.swa[layer_of(c, il)]).count();
                    let kv = 4 * n_att * kv_rows * be0.kv_words(kw, c.head_dim) + sc_bytes(c, kv_rows);
                    let pf0 = PrefillScratch::bytes(be0, c, rank, vocab, pf_cap, false);
                    let pf1 = if n_parts > 1 { PrefillScratch::bytes(&*d.parts[1].be, c, rank, vocab, pf_cap, true) } else { 0 };
                    // One card keeps the floor the pool keeps (`pool_floor` of `state_bytes`): with 384 MB the decode
                    // graph ran out of memory under --fixed-experts on 12 GB. The KV/prefill reserve is for the two-card plan.
                    let kv_res_rows = std::env::var("STRATA_DS_KV_TOKENS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(KV_RESERVE);
                    let state = state_bytes(be0, c, kw, m.max_ctx.min(full.max(kv_res_rows)), pf_cap, vocab, rank);
                    let res0 = if n_parts > 1 {
                        margin_held() + f_res + pf0 + kv
                    } else if be0.name() == "vulkan" {
                        let m = crate::deepseek::mat::dev_margin();
                        let room = (256usize << 20).max(state);
                        if crate::backend::margin_floor() { m + room } else { m.max(room) }
                    } else {
                        super::pool::pool_floor(f_res, crate::deepseek::mat::dev_margin(), state)
                    };
                    (res0, (192 << 20) + pf1 + Scratch::at(0, c, rank, 0).end as usize)
                };
                let key = |s: &[u8]| Some((s.as_ptr() as usize, s.len()));
                let on_loop = |ip: usize| (c.loop_start..c.loop_end).contains(&ip);
                let order = (c.loop_start..c.loop_end).chain(0..c.loop_start).chain(c.loop_end..c.n_layer);
                for ip in order {
                    let ml = &m.layers[ip];
                    let gi_bytes: Vec<u8> = ml.gate_inp.iter().flat_map(|x| x.to_le_bytes()).collect();
                    let bias_bytes: Vec<u8> = ml.bias.iter().flat_map(|x| x.to_le_bytes()).collect();
                    let gs_bytes: Vec<u8> = ml.gu_scale.iter().flat_map(|x| x.to_le_bytes()).collect();
                    let ds_bytes: Vec<u8> = ml.down_scale.iter().flat_map(|x| x.to_le_bytes()).collect();
                    let place = |part: usize| -> Option<(usize, Arc<SlabBuf>, Arc<SlabBuf>, Arc<SlabBuf>, Arc<SlabBuf>, Option<Arc<SlabBuf>>, Option<Arc<SlabBuf>>)> {
                        let mut d = dev::get().unwrap().lock().unwrap();
                        let fr = if part == 0 { res0 } else { res1 };
                        let gu = d.alloc_slab_on(part, ml.gate_up.data, key(ml.gate_up.data), b_res, fr)?;
                        let dn = d.alloc_slab_on(part, ml.down.data, key(ml.down.data), b_res, fr)?;
                        let gi = d.alloc_slab_on(part, &gi_bytes, None, b_res, fr)?;
                        let bi = d.alloc_slab_on(part, &bias_bytes, None, b_res, fr)?;
                        let gs = if gs_bytes.is_empty() { None } else { Some(d.alloc_slab_on(part, &gs_bytes, None, b_res, fr)?) };
                        let ds = if ds_bytes.is_empty() { None } else { Some(d.alloc_slab_on(part, &ds_bytes, None, b_res, fr)?) };
                        Some((part, gu, dn, gi, bi, gs, ds))
                    };
                    let prefs: &[usize] = match (n_parts > 1, on_loop(ip)) { (false, _) => &[0], (true, true) => &[0, 1], (true, false) => &[1, 0] };
                    let Some((part, gu, dn, gi_slab, bias, gu_scale, dn_scale)) = prefs.iter().find_map(|&p| place(p)) else {
                        break;
                    };
                    let bytes = gu.len() + dn.len() + gi_slab.len() + bias.len()
                        + gu_scale.as_ref().map_or(0, |b| b.len())
                        + dn_scale.as_ref().map_or(0, |b| b.len());
                    slab_bytes += bytes;
                    per_part[part] += bytes;
                    n_full += 1;
                    let (gu_rows, gu_cols) = (ml.gate_up.rows / c.n_expert, ml.gate_up.cols);
                    let (dn_rows, dn_cols) = (ml.down.rows / c.n_expert, ml.down.cols);
                    layers[ip].full_exps = Some(FullExps {
                        part,
                        gate_inp: GpuTensor::new(GgmlType::F32, c.n_expert, c.n_embd, Buf::new(gi_slab.addr(), gi_slab.len(), ())),
                        _gi: gi_slab,
                        bias,
                        gu, gu_ty: ml.gate_up.ty, gu_rows, gu_cols,
                        gu_stride: gu_rows * ml.gate_up.ty.row_bytes(gu_cols as u64),
                        dn, dn_ty: ml.down.ty, dn_rows, dn_cols,
                        dn_stride: dn_rows * ml.down.ty.row_bytes(dn_cols as u64),
                        gu_scale,
                        dn_scale,
                    });
                }
                if layers.iter().any(|l| l.full_exps.as_ref().is_some_and(|fe| fe.part == 1)) {
                    let d = dev::get().unwrap().lock().unwrap();
                    let be1 = &*d.parts[1].be;
                    let r_scr = be1.alloc(Scratch::at(0, c, rank, 0).end as usize)?;
                    let r_s = Scratch::at(r_scr.addr(), c, rank, 0);
                    let pf = PrefillScratch::alloc(be1, c, rank, vocab, pf_cap, true).ok();
                    rem = Some(Remote { part: 1, scr: r_scr, s: r_s, pf });
                }
            }
            if std::env::var_os("STRATA_DS_PROF").is_some() {
                crate::say!("inkling2: preloaded {n_full}/{} expert layers ({:.2} GB: {:.2} on GPU 0, {:.2} on GPU 1) as contiguous slabs; {} experts, {} used, core {}..{} x{}, budget left {:.2} GB",
                    c.n_layer, slab_bytes as f64 / 1e9, per_part[0] as f64 / 1e9, per_part[1] as f64 / 1e9,
                    c.n_expert, c.n_used, c.loop_start, c.loop_end, c.loop_count, crate::deepseek::mat::budget_left() as f64 / 1e9);
            }
            // The layers without a slab: a pool of expert slots in what the budget has left, the CPU worker for the
            // rest. Not under --fixed-experts, whose numerics must not depend on the placement, and not on a split.
            let need: Vec<usize> = (0..c.n_layer).filter(|&ip| layers[ip].full_exps.is_none()).collect();
            let pooling = one_gpu && !need.is_empty() && cpu_share <= 0.0 && std::env::var_os("STRATA_FIXED_EXPERTS").is_none();
            // Before the pool, whose first fill copies from these pages.
            if pooling && HostPins::wanted(std::env::var_os("STRATA_INK_PIN").is_some()) && dev::get().unwrap().lock().unwrap().parts[0].be.ink_pool() { m.pin_experts(&need); }
            let pool = pooling.then(|| {
                let runs = run_order(c).into_iter().filter(|r| need.contains(&r.1)).collect();
                let state = {
                    let g = dev::get().unwrap();
                    let d = g.lock().unwrap();
                    // The K/V rows to `KV_RESERVE` (or the rows it holds at load, `full`) and the full prefill chunk:
                    // a 16k prompt's growth finds its room. Past that `prepare` rebuilds the pool smaller, so a large
                    // `--ctx` does not take its whole K/V from the experts up front (#173).
                    state_bytes(&*d.parts[0].be, c, kw, m.max_ctx.min(full.max(KV_RESERVE)), pf_tokens(), m.output.rows, rank)
                };
                super::pool::Pool::new(m, &mut dev::get().unwrap().lock().unwrap(), &need, runs, state)
            }).flatten();
            // The expert cache takes what is left of the budget as experts miss: on one card it must leave the same
            // floor, or after a few tokens the next CUDA graph (or the K/V growth) finds no room.
            if one_gpu {
                let state = state_bytes(&*dev::get().unwrap().lock().unwrap().parts[0].be, c, kw, m.max_ctx.min(full.max(KV_RESERVE)), pf_tokens(), m.output.rows, rank);
                let mut d = dev::get().unwrap().lock().unwrap();
                let room = d.parts[0].be.mem_info().map_or(0, |m| m.0).saturating_sub(super::pool::pool_floor(384 << 20, crate::deepseek::mat::dev_margin(), state));
                let over = d.budget_left().saturating_sub(room);
                d.parts[0].budget = d.parts[0].budget.saturating_sub(over);
            }
            let all_full = rem.is_none() && (0..c.n_layer).all(|ip| layers[ip].full_exps.is_some() || pool.as_ref().is_some_and(|p| p.layer(ip).is_some()));
            crate::detail!("inkling2: device path on: expert slabs {n_full}/{}, pool {}, everything on device: {}", c.n_layer, pool.is_some(), all_full);
            let core = c.loop_end - c.loop_start;
            let seg_graph = rem.is_some() && std::env::var_os("STRATA_DS_NO_SEG_GRAPH").is_none()
                && layers.iter().all(|l| l.full_exps.is_some())
                && (c.loop_start..c.loop_end).all(|ip| layers[ip].full_exps.as_ref().is_some_and(|fe| fe.part == 0))
                && (c.loop_count * core) % 2 == 0;
            // The paged KV streaming pool (Some when --kv-stream is on), allocated beside the contiguous caches; Step B
            // drives the full-attention layers through it. One page-table buffer per full-attention layer: each layer's
            // table uploads just before its own attention, so the tables never collide.
            let (kvrt, ptables) = {
                let d = dev::get().unwrap().lock().unwrap();
                let be = &*d.parts[0].be;
                let kvrt = paged_kvrt(be, c, m.max_ctx);
                let ptables = match &kvrt {
                    Some(rt) => (0..rt.bus.n_layers()).map(|_| be.alloc(rt.pool.layout.n_pages * 4)).collect::<Result<Vec<Buf>>>(),
                    None => Ok(Vec::new()),
                }?;
                (kvrt, ptables)
            };
            Ok(Device { layers, loops, slots, out_query, out_norm, scr, sc_buf, pf: None, s, rank, all_full, rem, seg_graph, loop_nb: 0, pool, graph_keys: [0; 3], verify_graph_keys: Vec::new(), synced: 0, ahead: false, kvrt, ptables })
        })();
        made.inspect_err(|e| crate::say!("inkling2: no room in VRAM for the decode state ({e:#}); the tokens run as prompt chunks do")).ok()
    }

    /// The model starts over: nothing is shared with the host's rows.
    pub(super) fn forget(&mut self) {
        (self.synced, self.ahead) = (0, false);
        // Paged KV: the cache was cleared (a new conversation) ‒ forget every page + the ring state. The pool buffers
        // and the per-layer page-table buffers stay allocated: the pages written next overwrite the slots they need,
        // and every layer re-uploads its table before its attention reads it, so the stale contents are never read.
        if let Some(rt) = self.kvrt.as_mut() { rt.clear(); }
    }

    /// Save conv histories and SWA ring buffers for fast prefix rollback (full-attention KV rows `< pos` are untouched by later tokens).
    pub(super) fn save_checkpoint(&self, c: &Inkling2Config) -> (Vec<Vec<f32>>, Vec<Option<(Vec<u16>, Vec<u16>)>>, usize, bool) {
        if !self.ahead { return (vec![], vec![], self.synced, false); }
        let d = dev::get().unwrap().lock().unwrap();
        let be = &*d.parts[0].be;
        let len = hists(c).1;
        let kw = c.n_head_kv * c.head_dim;
        let (swa_k, swa_v) = (c.n_swa * be.kv_words(kw, c.head_dim), c.n_swa * be.kv_words_v(kw, c.head_dim));
        let mut dev_hist = Vec::with_capacity(self.slots.len());
        let mut dev_swa = Vec::with_capacity(self.slots.len());
        for (il, ds) in self.slots.iter().enumerate() {
            dev_hist.push(be.get(&ds.hist, 0, len).expect("inkling2 save_checkpoint hist"));
            if c.swa[layer_of(c, il)] {
                let k: Vec<u16> = be.get(&ds.k, 0, swa_k).expect("inkling2 save_checkpoint swa k");
                let v: Vec<u16> = be.get(&ds.v, 0, swa_v).expect("inkling2 save_checkpoint swa v");
                dev_swa.push(Some((k, v)));
            } else {
                dev_swa.push(None);
            }
        }
        (dev_hist, dev_swa, self.synced, true)
    }

    /// Restore conv histories and SWA ring buffers from a `Checkpoint`.
    pub(super) fn restore_checkpoint(
        &mut self,
        hist: &[Vec<f32>],
        swa: &[Option<(Vec<u16>, Vec<u16>)>],
        synced: usize,
        ahead: bool,
    ) {
        (self.synced, self.ahead) = (synced, ahead);
        if !ahead || hist.is_empty() { return; }
        let d = dev::get().unwrap().lock().unwrap();
        let be = &*d.parts[0].be;
        for ((ds, h), kv) in self.slots.iter().zip(hist).zip(swa) {
            be.put(h, &ds.hist, 0).expect("inkling2 restore_checkpoint hist");
            if let Some((k, v)) = kv {
                be.put(k, &ds.k, 0).expect("inkling2 restore_checkpoint swa k");
                be.put(v, &ds.v, 0).expect("inkling2 restore_checkpoint swa v");
            }
        }
    }

    /// Room for the rows of position `need_pos` in the slots that grow and `sc_buf`.
    pub(super) fn prepare(&mut self, m: &Inkling2Model, need_pos: usize) -> Result<()> {
        let (c, kw) = (&m.cfg, m.cfg.n_head_kv * m.cfg.head_dim);
        let need = need_pos + 1;
        ensure!(need <= m.max_ctx, "context is limited to {} tokens", m.max_ctx);
        let mut d = dev::get().unwrap().lock().unwrap();
        // The pooled layers, when the pool went for the K/V rows: it comes back smaller once they are in.
        let mut rebuild: Option<Vec<usize>> = None;
        let (kwk, kwv) = (d.parts[0].be.kv_words(kw, c.head_dim), d.parts[0].be.kv_words_v(kw, c.head_dim));
        let is_vk = d.parts[0].be.name() == "vulkan";
        let mut use_host_kv = ink_kv_host() && is_vk;
        let full_cap = self.slots.iter().enumerate().find(|&(il, _)| !c.swa[layer_of(c, il)]).map(|(_, s)| s.cap);
        if let Some(cap) = full_cap && need > cap && !use_host_kv {
            let new_cap = grown(need, m.max_ctx);
            let n = (0..c.n_slot()).filter(|&il| !c.swa[layer_of(c, il)]).count();
            let pad = if is_vk { 128 << 20 } else { 512 << 20 };
            let bytes = if is_vk {
                // `kwk` and `kwv` are u16 word counts (2 bytes/word). Include 1-buffer peak overlap during dtod growth.
                2 * n * new_cap * (kwk + kwv) + 2 * new_cap * kwk.max(kwv) + sc_bytes(c, new_cap) + pad
            } else {
                2 * n * new_cap * (kwk + kwv) + sc_bytes(c, new_cap) + pad
            };
            room(&mut d, bytes);
            // Free above the margin, as `room` counts it: the backend refuses what would cut into the margin.
            let bytes = bytes + margin_held();
            // The expert cache was not enough: on Vulkan keep all expert slabs in VRAM and spill only the 8 growing
            // full-attention KV slots to host-visible GTT; on other backends evict whole expert slabs.
            let free = |d: &dev::Dev| d.parts[0].be.mem_info().map_or(0, |m| m.0);
            if free(&d) < bytes && !is_vk {
                d.parts[0].be.sync()?;
                rebuild = self.pool.as_ref().map(|p| p.layers.iter().enumerate().filter_map(|(ip, l)| l.as_ref().map(|_| ip)).collect());
                // Counted here: the driver may report the freed bytes late.
                let mut short = bytes - free(&d);
                if let Some(mut p) = self.pool.take() {
                    let got = p.unpin_all(&mut d);
                    let freed = got.min(short);
                    d.parts[0].budget = d.parts[0].budget.saturating_sub(freed);
                    short -= freed;
                    drop(p);
                    // The pooled layers have no experts on the device now: `step_fast` would skip their FFN.
                    self.all_full = false;
                }
                let order: Vec<usize> = (c.loop_start..c.loop_end).chain(0..c.loop_start).chain(c.loop_end..c.n_layer).collect();
                for &ip in order.iter().rev() {
                    if short == 0 { break; }
                    if let Some(fe) = self.layers[ip].full_exps.take() {
                        // The budget falls too, so the expert cache does not take the room back.
                        d.parts[0].budget = d.parts[0].budget.saturating_sub(fe.gu.len() + fe.dn.len());
                        short = short.saturating_sub(fe.gu.len() + fe.dn.len());
                        self.all_full = false;
                    }
                }
            }
        }
        let be = &*d.parts[0].be;
        // The score buffer follows the K/V rows: it is in the room made above, and a reply does not grow it every 64 tokens.
        let need_sc = sc_bytes(c, full_cap.map_or(need, |cap| if need > cap { grown(need, m.max_ctx) } else { cap }));
        if self.sc_buf.len() < need_sc {
            be.sync()?;
            self.sc_buf = match be.alloc(need_sc) {
                Ok(buf) => buf,
                Err(_) if is_vk => be.alloc_host(need_sc)?,
                Err(e) => return Err(e),
            };
        }
        let mut grew_kv = false;
        let mut vram_slots = 0usize;
        let mut host_slots = 0usize;
        let mut grown_to = 0usize;
        let vk_keep_free = margin_held() + (128 << 20);
        for (il, s) in self.slots.iter_mut().enumerate() {
            if c.swa[layer_of(c, il)] || need <= s.cap { continue; }
            let new_cap = grown(need, m.max_ctx);
            grown_to = new_cap;
            // On Vulkan, keep as many full-attention slots in VRAM as fit above the safety headroom and spill only the
            // remaining slots to host-visible GTT (instead of spilling all 8 slots when 6-7 fit in VRAM).
            let slot_bytes = 2 * new_cap * (kwk + kwv);
            let slot_host = use_host_kv || (is_vk && be.mem_info().is_ok_and(|(free, _)| free < slot_bytes + vk_keep_free));
            let mut slot_in_host = false;
            // K and V are separate buffers with their own word width; allocate both before swapping so a failure
            // cannot leave K and V with mismatched capacities.
            let mut alloc_one = |bytes: usize| -> Result<Buf> {
                if slot_host || use_host_kv {
                    slot_in_host = true;
                    be.alloc_host(bytes)
                } else {
                    match be.alloc(bytes) {
                        Ok(buf) => Ok(buf),
                        Err(_) if is_vk => {
                            use_host_kv = true;
                            slot_in_host = true;
                            be.alloc_host(bytes)
                        }
                        Err(e) => Err(e),
                    }
                }
            };
            let nk = alloc_one(2 * new_cap * kwk)?;
            let nv = alloc_one(2 * new_cap * kwv)?;
            be.dtod(&s.k, 0, &nk, 0, s.k.len())?;
            be.dtod(&s.v, 0, &nv, 0, s.v.len())?;
            be.sync()?;  // the copies read the buffers that swapping frees
            s.k = nk;
            s.v = nv;
            s.cap = new_cap;
            grew_kv = true;
            if slot_in_host { host_slots += 1; } else { vram_slots += 1; }
        }
        if grew_kv {
            for k in self.verify_graph_keys.drain(..) { be.graph_drop(k)?; }
            for k in &mut self.graph_keys {
                if *k != 0 {
                    be.graph_drop(*k)?;
                    *k = 0;
                }
            }
            if host_slots > 0 {
                crate::say!("inkling2: grew full-attention KV to {grown_to} rows ({vram_slots} VRAM, {host_slots} host-visible; keeping {}/{} expert slabs in VRAM)",
                    self.slab_layers(), c.n_layer);
            }
        }
        if let Some(need) = rebuild.filter(|n| !n.is_empty()) {
            // The rows are in: the pool leaves room for the scratch only, and the next growth rebuilds it again.
            // ponytail: a rebuild re-uploads the pool (a second or two); a pool that gives back part of its slots
            // would skip that.
            let cap = grown(need_pos + 1, m.max_ctx);
            let state = state_bytes(&*d.parts[0].be, c, kw, 0, pf_tokens(), m.output.rows, self.rank);
            let runs = run_order(c).into_iter().filter(|r| need.contains(&r.1)).collect();
            self.pool = super::pool::Pool::new(m, &mut d, &need, runs, state);
            self.all_full = self.rem.is_none() && (0..c.n_layer).all(|ip| self.layers[ip].full_exps.is_some()
                || self.pool.as_ref().is_some_and(|p| p.layer(ip).is_some()));
            crate::say!("inkling2: the expert pool was rebuilt for {cap} K/V rows ({})", if self.pool.is_some() { "ok" } else { "no room" });
        }
        Ok(())
    }

    /// Copy what the host has run since the last exchange: the rows of the positions `synced..pos` that a token
    /// still sees, and the convolution histories.
    fn to_device(&mut self, m: &Inkling2Model, be: &dyn Backend, pos: usize) -> Result<()> {
        let (c, hd) = (&m.cfg, m.cfg.head_dim);
        let (kw, (at, len)) = (c.n_head_kv * hd, hists(c));
        ensure!(self.synced == pos || crate::cuda::kv_mode() == 0,
            "quantized KV cache (--kv) cannot resume mid-context from host slots");
        for (il, (ds, hs)) in self.slots.iter().zip(&m.slots).enumerate() {
            let mut h = vec![0f32; len];
            for (j, x) in hs.hist.iter().enumerate() { h[at[j]..at[j] + x.len()].copy_from_slice(x); }
            be.put(&h, &ds.hist, 0)?;
            let ring = if c.swa[layer_of(c, il)] { c.n_swa } else { m.max_ctx };
            for (a, row, rows) in runs(self.synced, pos, ring) {
                for (host, buf) in [(&hs.k, &ds.k), (&hs.v, &ds.v)] {
                    // The host keeps a run of rows per key head, the row of position `pos - 1` last.
                    let first = host[0].len() / hd - (pos - a);
                    let mut x = vec![f16::ZERO; rows * kw];
                    for (r, x) in x.chunks_exact_mut(hd).enumerate() {
                        x.copy_from_slice(&host[r % c.n_head_kv][(first + r / c.n_head_kv) * hd..][..hd]);
                    }
                    be.put(x.reinterpret_cast(), buf, row * kw)?;
                }
            }
        }
        (self.synced, self.ahead) = (pos, true);
        Ok(())
    }

    /// The reverse of `to_device`, before the host runs tokens after the device did.
    pub(super) fn to_host(&mut self, c: &Inkling2Config, layers: &[Layer], slots: &mut [Slot], pos: usize, max_ctx: usize) {
        if !self.ahead { return; }
        assert!(crate::cuda::kv_mode() == 0 || self.synced == pos,
            "the GPU prefill failed (no room for the K/V cache, or the device was lost), and a quantized KV cache (--kv q8/q4/q2) cannot move to the CPU: if there was no room, run with a smaller --ctx");
        let d = dev::get().unwrap().lock().unwrap();
        let be = &*d.parts[0].be;
        let (hd, (at, len)) = (c.head_dim, hists(c));
        let kw = c.n_head_kv * hd;
        for (il, (ds, hs)) in self.slots.iter().zip(slots).enumerate() {
            let h: Vec<f32> = be.get(&ds.hist, 0, len).expect("inkling2 device state");
            for j in 0..4 { hs.hist[j] = h[at[j]..if j < 3 { at[j + 1] } else { len }].to_vec(); }
            let ring = if layers[layer_of(c, il)].swa { c.n_swa } else { max_ctx };
            for (_, row, rows) in runs(self.synced, pos, ring) {
                for (host, buf) in [(&mut hs.k, &ds.k), (&mut hs.v, &ds.v)] {
                    let x: Vec<u16> = be.get(buf, row * kw, rows * kw).expect("inkling2 device state");
                    host.resize(c.n_head_kv, vec![]);
                    for (r, x) in x.chunks_exact(hd).enumerate() { host[r % c.n_head_kv].extend_from_slice(x.reinterpret_cast::<f16>()); }
                }
            }
        }
        (self.synced, self.ahead) = (pos, false);
    }

    fn step_fast(&mut self, m: &Inkling2Model, tok: u32, argmax: bool) -> (Vec<f32>, u32) {
        let (c, pos) = (&m.cfg, m.toks.len());
        let (n, core, o) = (c.n_embd, c.loop_end - c.loop_start, self.scr.addr());
        let (mut emb, mut cur) = (vec![0f32; n], vec![0f32; n]);
        m.tok_embd.row_into(tok as usize, &mut emb);
        rms_norm_w(&emb, &m.tok_norm, c.eps, &mut cur);
        let mut d = dev::get().unwrap().lock().unwrap();
        let be = &*d.parts[0].be;
        let out = (|| -> Result<(Vec<f32>, u32)> {
            if !self.ahead { self.to_device(m, be, pos)?; }
            be.put(&cur, &self.scr, ((self.s.cur - o) / 4) as usize)?;
            be.put(&[pos as i32], &self.scr, ((self.s.pos - o) / 4) as usize)?;
            let seq = self.pool.as_mut().map_or(0, |p| p.worker.begin());
            be.put(&[pos as i32, seq as i32], &self.scr, ((self.s.step - o) / 4) as usize)?;
            let key = {
                use std::hash::{Hash, Hasher};
                let mut h = std::hash::DefaultHasher::new();
                (argmax, pos / 64, self.sc_buf.addr(), self.s.cur).hash(&mut h);
                for sl in &self.slots { sl.k.addr().hash(&mut h); }
                0x494E_4B32_0000_0000u64 | (h.finish() & 0x0000_FFFF_FFFF_FFFF)
            };
            // The key changes every 64 positions: one graph per kind of step stays (on CUDA a graph holds about
            // 17 MiB of device memory, and the backend stops recording at 32 of them).
            let last = std::mem::replace(&mut self.graph_keys[argmax as usize], key);
            if last != 0 && last != key { be.graph_drop(last)?; }
            if !self.seg_graph {
                be.graph(key, &mut || {
                    let prof = std::env::var_os("STRATA_DS_PROF").is_some() && !be.capturing();
                    let mut tt = std::time::Instant::now();
                    let mut nb = 0usize;
                    for il in 0..c.loop_start {
                        self.layer_attn(be, &d, m, il, il, false, pos, true, &mut nb)?;
                        if prof { be.sync()?; m.lap(8, tt); tt = std::time::Instant::now(); }
                        self.layer_ffn_gpu(be, m, il, il)?;
                        if prof { be.sync()?; m.lap(9, tt); tt = std::time::Instant::now(); }
                    }
                    if prof { be.sync()?; m.lap(0, tt); tt = std::time::Instant::now(); }
                    be.dtod(&self.scr, (self.s.cur - o) as usize, &self.scr, (self.s.prelude - o) as usize, 4 * n)?;
                    let n_pre = nb;
                    for pass in 0..c.loop_count {
                        let n_bank = nb.saturating_sub(n_pre + 1);
                        if pass > 0 {
                            let s = self.s;
                            if n_bank > 0 {
                                be.dtod(&self.scr, (s.blocks - o) as usize + 4 * (n_pre + 1) * n, &self.scr, (s.bank - o) as usize, 4 * n_bank * n)?;
                            }
                            be.dtod(&self.scr, (s.cur - o) as usize, &self.scr, (s.outb - o) as usize, 4 * n)?;
                            be.dtod(&self.scr, (s.prelude - o) as usize, &self.scr, (s.cur - o) as usize, 4 * n)?;
                            nb = n_pre;
                        }
                        let pt = tt;
                        for ip in c.loop_start..c.loop_end {
                            let il = if pass == 0 { ip } else { c.n_layer + (pass - 1) * core + ip - c.loop_start };
                            if pass > 0 {
                                let s = self.s;
                                be.ink_mix(s.bank, n_bank, s.outb, self.loops[ip - c.loop_start].msg_query.addr(), 4, s.msg, n)?;
                            }
                            self.layer_attn(be, &d, m, il, ip, pass > 0, pos, true, &mut nb)?;
                            if prof { be.sync()?; m.lap(8, tt); tt = std::time::Instant::now(); }
                            self.layer_ffn_gpu(be, m, il, ip)?;
                            if prof { be.sync()?; m.lap(9, tt); tt = std::time::Instant::now(); }
                        }
                        if prof { m.lap(1 + pass, pt); }
                    }
                    for il in c.loop_end..c.n_layer {
                        self.layer_attn(be, &d, m, il, il, false, pos, true, &mut nb)?;
                        if prof { be.sync()?; m.lap(8, tt); tt = std::time::Instant::now(); }
                        self.layer_ffn_gpu(be, m, il, il)?;
                        if prof { be.sync()?; m.lap(9, tt); tt = std::time::Instant::now(); }
                    }
                    if prof { be.sync()?; m.lap(4, tt); tt = std::time::Instant::now(); }
                    self.finish_logits(be, &d, m, nb)?;
                    if argmax {
                        be.argmax_rows(self.s.logits, c.n_vocab, 1, self.s.amax)?;
                    }
                    if prof { be.sync()?; m.lap(7, tt); }
                    Ok(())
                })?;
            } else {
                // Local patch: layers 0..loop_start and loop_end.. launch one by one (their FFN may be on GPU 1, which needs
                // the host between the attention and the experts); the loop between them is one graph.
                let prof = std::env::var_os("STRATA_DS_PROF").is_some();
                let mut tt = std::time::Instant::now();
                let mut nb = 0usize;
                for il in 0..c.loop_start {
                    self.layer_attn(be, &d, m, il, il, false, pos, true, &mut nb)?;
                    if !self.layer_ffn_remote(&d, m, il, il)? { self.layer_ffn_gpu(be, m, il, il)?; }
                }
                if prof { be.sync()?; m.lap(1, tt); tt = std::time::Instant::now(); }
                let n_pre = nb;
                be.graph(key, &mut || {
                    let mut nb = n_pre;
                    be.dtod(&self.scr, (self.s.cur - o) as usize, &self.scr, (self.s.prelude - o) as usize, 4 * n)?;
                    for pass in 0..c.loop_count {
                        let n_bank = nb.saturating_sub(n_pre + 1);
                        if pass > 0 {
                            let s = self.s;
                            if n_bank > 0 {
                                be.dtod(&self.scr, (s.blocks - o) as usize + 4 * (n_pre + 1) * n, &self.scr, (s.bank - o) as usize, 4 * n_bank * n)?;
                            }
                            be.dtod(&self.scr, (s.cur - o) as usize, &self.scr, (s.outb - o) as usize, 4 * n)?;
                            be.dtod(&self.scr, (s.prelude - o) as usize, &self.scr, (s.cur - o) as usize, 4 * n)?;
                            nb = n_pre;
                        }
                        for ip in c.loop_start..c.loop_end {
                            let il = if pass == 0 { ip } else { c.n_layer + (pass - 1) * core + ip - c.loop_start };
                            if pass > 0 {
                                let s = self.s;
                                be.ink_mix(s.bank, n_bank, s.outb, self.loops[ip - c.loop_start].msg_query.addr(), 4, s.msg, n)?;
                            }
                            self.layer_attn(be, &d, m, il, ip, pass > 0, pos, true, &mut nb)?;
                            self.layer_ffn_gpu(be, m, il, ip)?;
                        }
                    }
                    self.loop_nb = nb;
                    Ok(())
                })?;
                if prof { be.sync()?; m.lap(2, tt); tt = std::time::Instant::now(); }
                let mut nb = self.loop_nb;
                for il in c.loop_end..c.n_layer {
                    self.layer_attn(be, &d, m, il, il, false, pos, true, &mut nb)?;
                    if !self.layer_ffn_remote(&d, m, il, il)? { self.layer_ffn_gpu(be, m, il, il)?; }
                }
                if prof { be.sync()?; m.lap(3, tt); }
                self.finish_logits(be, &d, m, nb)?;
                if argmax {
                    be.argmax_rows(self.s.logits, c.n_vocab, 1, self.s.amax)?;
                }
            }
            let out = if argmax {
                (Vec::new(), be.get::<i32>(&self.scr, ((self.s.amax - o) / 4) as usize, 1)?[0] as u32)
            } else {
                (be.get(&self.scr, ((self.s.logits - o) / 4) as usize, c.n_vocab)?, 0)
            };
            Ok(out)
        })().expect("inkling2 device fast step");
        // The read waited for the token: the pool's slots are free to change.
        if let Some(p) = &mut self.pool {
            p.adapt(&mut d).expect("inkling2 expert pool");
            if std::env::var_os("STRATA_DS_PROF").is_some() && pos % 32 == 0 {
                let [hit, miss, moved] = std::mem::take(&mut p.stats);
                eprintln!("PROF pool at {pos}: {hit} expert uses in VRAM, {miss} on the CPU, {moved} copied in; CPU worker {:.1} ms a token",
                    p.worker.busy().as_secs_f64() * 1e3 / p.tokens.max(1) as f64);
            }
        }
        out
    }

    /// The core passes as one HIP/CUDA graph when every core layer has its experts in VRAM: about 1100 launches a
    /// token that would otherwise each leave the card idle for a few microseconds. Recorded again every 64
    /// positions (the attention's row bound) and when a buffer moves. False: the caller runs the layers one by one.
    fn core_graph(&mut self, m: &Inkling2Model, pos: usize, nb: &mut usize) -> bool {
        let c = &m.cfg;
        // Paged KV: the core runs one by one (out of the graphs), the paged attention reading the pool through the page
        // table; `ink_attn_paged_pos` (paged decode inside graphs) is the perf follow-on.
        if self.paged() { return false; }
        if !(c.loop_start..c.loop_end).all(|ip| self.layers[ip].full_exps.as_ref().is_some_and(|fe| fe.part == 0)) { return false; }
        let (n, core, o) = (c.n_embd, c.loop_end - c.loop_start, self.scr.addr());
        let n_pre = *nb;
        // The block count after the last pass: the passes after the first start again from the prelude's.
        let nb_end = n_pre + (c.loop_start..c.loop_end).filter(|ip| ip % c.block_size == 0).count();
        let swaps = core * c.loop_count;
        let d = dev::get().unwrap().lock().unwrap();
        let be = &*d.parts[0].be;
        let key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::hash::DefaultHasher::new();
            (pos / 64, n_pre, self.sc_buf.addr(), self.s.cur).hash(&mut h);
            for sl in &self.slots { sl.k.addr().hash(&mut h); }
            0x494E_4B43_0000_0000u64 | (h.finish() & 0x0000_FFFF_FFFF_FFFF)
        };
        let last = std::mem::replace(&mut self.graph_keys[2], key);
        let s0 = self.s;
        (|| -> Result<()> {
            if last != 0 && last != key { be.graph_drop(last)?; }
            be.put(&[pos as i32], &self.scr, ((self.s.pos - o) / 4) as usize)?;
            let mut ran = false;
            be.graph(key, &mut || {
                ran = true;
                self.s = s0;
                let mut nb = n_pre;
                for pass in 0..c.loop_count {
                    let n_bank = nb.saturating_sub(n_pre + 1);
                    if pass > 0 {
                        let s = self.s;
                        if n_bank > 0 {
                            be.dtod(&self.scr, (s.blocks - o) as usize + 4 * (n_pre + 1) * n, &self.scr, (s.bank - o) as usize, 4 * n_bank * n)?;
                        }
                        be.dtod(&self.scr, (s.cur - o) as usize, &self.scr, (s.outb - o) as usize, 4 * n)?;
                        be.dtod(&self.scr, (s.prelude - o) as usize, &self.scr, (s.cur - o) as usize, 4 * n)?;
                        nb = n_pre;
                    }
                    for ip in c.loop_start..c.loop_end {
                        let il = if pass == 0 { ip } else { c.n_layer + (pass - 1) * core + ip - c.loop_start };
                        if pass > 0 {
                            let s = self.s;
                            be.ink_mix(s.bank, n_bank, s.outb, self.loops[ip - c.loop_start].msg_query.addr(), 4, s.msg, n)?;
                        }
                        self.layer_attn(be, &d, m, il, ip, pass > 0, pos, true, &mut nb)?;
                        self.layer_ffn_gpu(be, m, il, ip)?;
                    }
                }
                anyhow::ensure!(nb == nb_end, "inkling2 core graph: {nb} blocks, expected {nb_end}");
                Ok(())
            })?;
            // A replay runs nothing here: put the scratch roles where the layers would have left them.
            if !ran {
                self.s = s0;
                if swaps % 2 == 1 { (self.s.cur, self.s.x) = (s0.x, s0.cur); }
            }
            Ok(())
        })().unwrap_or_else(|e| panic!("inkling2 device core graph: {e:#}"));
        *nb = nb_end;
        true
    }

    fn step_layers(&mut self, m: &Inkling2Model, tok: u32) -> usize {
        let (c, pos) = (&m.cfg, m.toks.len());
        let (n, core, o) = (c.n_embd, c.loop_end - c.loop_start, self.scr.addr());
        let (mut emb, mut cur) = (vec![0f32; n], vec![0f32; n]);
        m.tok_embd.row_into(tok as usize, &mut emb);
        rms_norm_w(&emb, &m.tok_norm, c.eps, &mut cur);
        let lock = || dev::get().unwrap().lock().unwrap();
        let copy = |be: &dyn Backend, scr: &Buf, from: u64, to: u64| be.dtod(scr, (from - o) as usize, scr, (to - o) as usize, 4 * n).unwrap();
        {
            let d = lock();
            let be = &*d.parts[0].be;
            if !self.ahead { self.to_device(m, be, pos).expect("inkling2 device state"); }
            be.put(&cur, &self.scr, ((self.s.cur - o) / 4) as usize).unwrap();
        }
        // Paged KV: this decode step's placement (Step B4) ‒ the written cell's page resident under the decode budget
        // (which promotes the last step's attended pages into the extra slots), the evicted victims' KV written back
        // pool->host, and the re-promoted pages loaded host->pool, all before any layer's stream-in reads the host
        // store. Each layer's attended pages stream just before that layer's attention (layer_attn → `layer_table`),
        // which keeps the two ping-pong ring banks safe: a bank's next writer is two layers back, and its stream-in
        // is queued after this layer's attention is submitted. The sync lands the previous step's attentions ‒ a
        // bank must not be refilled while it still reads.
        if self.paged() {
            let written: Vec<usize> = vec![pos];
            let d = lock();
            let be = &*d.parts[0].be;
            be.sync().expect("inkling2 paged decode sync");
            let rt = self.kvrt.as_mut().unwrap();
            let (victims, reloades) = rt.place(&written, true).expect("inkling2 paged decode place");
            rt.write_back(be, &victims).expect("inkling2 paged decode write-back");
            rt.load_page(be, &reloades).expect("inkling2 paged decode load");
        }
        let mut nb = 0;
        for il in 0..c.loop_start { self.layer(m, il, il, false, pos, &mut nb); }
        // Every pass of the core starts from the prelude output.
        copy(&*lock().parts[0].be, &self.scr, self.s.cur, self.s.prelude);
        let n_pre = nb;
        if self.core_graph(m, pos, &mut nb) {
            for il in c.loop_end..c.n_layer { self.layer(m, il, il, false, pos, &mut nb); }
            return nb;
        }
        for pass in 0..c.loop_count {
            // The bank of the previous pass: its blocks after the first core block, and its output.
            let n_bank = nb.saturating_sub(n_pre + 1);
            if pass > 0 {
                let d = lock();
                let (be, s) = (&*d.parts[0].be, self.s);
                if n_bank > 0 {
                    be.dtod(&self.scr, (s.blocks - o) as usize + 4 * (n_pre + 1) * n, &self.scr, (s.bank - o) as usize, 4 * n_bank * n).unwrap();
                }
                copy(be, &self.scr, s.cur, s.outb);
                copy(be, &self.scr, s.prelude, s.cur);
                nb = n_pre;
            }
            for ip in c.loop_start..c.loop_end {
                let il = if pass == 0 { ip } else { c.n_layer + (pass - 1) * core + ip - c.loop_start };
                if pass > 0 {
                    let s = self.s;
                    lock().parts[0].be.ink_mix(s.bank, n_bank, s.outb, self.loops[ip - c.loop_start].msg_query.addr(), 4, s.msg, n).unwrap();
                }
                self.layer(m, il, ip, pass > 0, pos, &mut nb);
            }
        }
        for il in c.loop_end..c.n_layer { self.layer(m, il, il, false, pos, &mut nb); }
        nb
    }

    fn finish_logits(&self, be: &dyn Backend, d: &dev::Dev, m: &Inkling2Model, nb: usize) -> Result<()> {
        let (c, s) = (&m.cfg, self.s);
        let n = c.n_embd;
        be.ink_mix(s.blocks, nb, s.cur, self.out_query.addr(), 1, s.h, n)?;
        be.rms_norm_q(s.h, n, self.out_norm.addr(), s.hn, n, n, 1, c.eps, s.nrm_xq, 0)?;
        be.gemvq(d.tensor(m.output.gpu.unwrap()), s.hn, n, s.nrm_xq, s.logits, c.n_vocab, 1)?;
        if c.softcap != 0.0 { be.softcap(s.logits, c.n_vocab, c.softcap)?; }
        Ok(())
    }

    /// Run one token at the end of `m.toks` (the caller appends it). Returns the logits of the next one.
    pub(super) fn step(&mut self, m: &Inkling2Model, tok: u32) -> Vec<f32> {
        let pos = m.toks.len();
        assert!(pos < m.max_ctx, "context is limited to {} tokens", m.max_ctx);
        assert!((tok as usize) < m.tok_embd.rows, "token {tok} is outside the vocabulary");
        if (self.all_full || self.seg_graph) && !self.paged() {
            let t = std::time::Instant::now();
            let (logits, _) = self.step_fast(m, tok, false);
            m.lap(10, t);
            return logits;
        }
        let nb = self.step_layers(m, tok);
        let (c, s, o) = (&m.cfg, self.s, self.scr.addr());
        let t = std::time::Instant::now();
        let d = dev::get().unwrap().lock().unwrap();
        let be = &*d.parts[0].be;
        let logits = (|| -> Result<Vec<f32>> {
            self.finish_logits(be, &d, m, nb)?;
            be.get(&self.scr, ((s.logits - o) / 4) as usize, c.n_vocab)
        })().expect("inkling2 device step");
        m.lap(7, t);
        logits
    }

    /// Run one token at the end of `m.toks` and return the greedy argmax token ID (4-byte readback).
    pub(super) fn step_argmax(&mut self, m: &Inkling2Model, tok: u32) -> u32 {
        let pos = m.toks.len();
        assert!(pos < m.max_ctx, "context is limited to {} tokens", m.max_ctx);
        assert!((tok as usize) < m.tok_embd.rows, "token {tok} is outside the vocabulary");
        if (self.all_full || self.seg_graph) && !self.paged() {
            let t = std::time::Instant::now();
            let (_, id) = self.step_fast(m, tok, true);
            m.lap(10, t);
            return id;
        }
        let nb = self.step_layers(m, tok);
        let (c, s, o) = (&m.cfg, self.s, self.scr.addr());
        let t = std::time::Instant::now();
        let d = dev::get().unwrap().lock().unwrap();
        let be = &*d.parts[0].be;
        let next = (|| -> Result<u32> {
            self.finish_logits(be, &d, m, nb)?;
            be.argmax_rows(s.logits, c.n_vocab, 1, s.amax)?;
            Ok(be.get::<i32>(&self.scr, ((s.amax - o) / 4) as usize, 1)?[0] as u32)
        })().expect("inkling2 device step_argmax");
        m.lap(7, t);
        next
    }

    fn ensure_pf(&mut self, be: &dyn Backend, c: &Inkling2Config, vocab_rows: usize, need_nt: usize) -> Result<()> {
        if self.pf.as_ref().is_some_and(|pf| pf.max_nt >= need_nt) { return Ok(()); }
        if self.pf.is_some() {
            be.sync()?;
            for k in self.verify_graph_keys.drain(..) { be.graph_drop(k)?; }
            self.pf = None;
        }
        let target = need_nt.max(pf_tokens());
        let mut tries = vec![target];
        // A smaller scratch when VRAM is short: halve down to 256 rows, then the old small sizes.
        let mut cap = target / 2;
        while cap >= 256 && cap >= need_nt { tries.push(cap); cap /= 2; }
        if need_nt < 256 { tries.push(need_nt.max(128)); tries.push(need_nt.max(64)); tries.push(need_nt); }
        let mut last_err = None;
        for cap in tries {
            match PrefillScratch::alloc(be, c, self.rank, vocab_rows, cap, false) {
                Ok(pf) => { self.pf = Some(pf); return Ok(()); }
                Err(e) => last_err = Some(e),
            }
        }
        Err(last_err.unwrap())
    }

    /// GPU 1's prefill scratch for `need_nt` rows, when some layer's experts live there.
    fn ensure_pf_remote(&mut self, d: &dev::Dev, c: &Inkling2Config, vocab_rows: usize, need_nt: usize) -> Result<()> {
        let rank = self.rank;
        let Some(r) = &mut self.rem else { return Ok(()) };
        if r.pf.as_ref().is_some_and(|pf| pf.max_nt >= need_nt) { return Ok(()); }
        let be1 = &*d.parts[r.part].be;
        if r.pf.is_some() { be1.sync()?; r.pf = None; }
        r.pf = Some(PrefillScratch::alloc(be1, c, rank, vocab_rows, need_nt.max(pf_tokens()), true)?);
        Ok(())
    }

    /// Project a single corrected hidden vector `h_corr` (`[n_embd]`) through the target's LM head on GPU
    /// and return the argmax token ID (`0..c.n_vocab`). No softcap: `softcap * tanh(x / softcap)` keeps the
    /// order of the logits (two that differ by a few ulp may become equal), and the token is a draft that
    /// the target checks.
    pub(super) fn lm_head_argmax(&self, m: &Inkling2Model, h_corr: &[f32]) -> Result<u32> {
        let c = &m.cfg;
        let (s, o) = (self.s, self.scr.addr());
        let d = dev::get().unwrap().lock().unwrap();
        let be = &*d.parts[0].be;
        be.put(h_corr, &self.scr, ((s.hn - o) / 4) as usize)?;
        be.gemvq(d.tensor(m.output.gpu.unwrap()), s.hn, c.n_embd, 0, s.logits, c.n_vocab, 1)?;
        be.argmax_rows(s.logits, c.n_vocab, 1, s.amax)?;
        let id = be.get::<i32>(&self.scr, ((s.amax - o) / 4) as usize, 1)?[0] as u32;
        Ok(id)
    }

    /// Project `nt` hidden vectors (`[nt, n_embd]`) through the target's LM head on GPU into `pf.logits_buf`
    /// (`[nt, m.output.rows]`), keeping the logits on device for `markov_w2_argmax_gpu`.
    pub(super) fn lm_head_batch_gpu(&mut self, m: &Inkling2Model, h_rows: &[f32], nt: usize) -> Result<()> {
        let c = &m.cfg;
        let vrows = m.output.rows;
        let d = dev::get().context("no GPU device")?.lock().map_err(|_| anyhow::anyhow!("GPU device lock poisoned"))?;
        let be = &*d.parts[0].be;
        self.ensure_pf(be, c, vrows, nt)?;
        let pf = self.pf.as_ref().unwrap();
        let o = pf.buf.addr();
        be.put(h_rows, &pf.buf, ((pf.p.hn - o) / 4) as usize)?;
        be.gemvq(d.tensor(m.output.gpu.context("output.weight not on GPU")?), pf.p.hn, c.n_embd, 0, pf.logits_buf.addr(), vrows, nt)?;
        Ok(())
    }

    /// Add low-rank `w2 @ latent + bias` onto `pf.logits_buf[step]` on GPU and return the argmax token ID.
    pub(super) fn markov_w2_argmax_gpu(
        &self, m: &Inkling2Model, w2: &crate::backend::GpuTensor, bias_addr: u64, bias_len: usize, latent: &[f32], step: usize,
    ) -> Result<u32> {
        let c = &m.cfg;
        let vrows = m.output.rows;
        let nv = c.n_vocab.min(w2.rows).min(bias_len);
        ensure!(nv > 0, "markov_w2: empty vocabulary intersection");
        let pf = self.pf.as_ref().context("lm_head_batch_gpu not called")?;
        let (s, o) = (self.s, self.scr.addr());
        let d = dev::get().context("no GPU device")?.lock().map_err(|_| anyhow::anyhow!("GPU device lock poisoned"))?;
        let be = &*d.parts[0].be;
        be.put(latent, &self.scr, ((s.hn - o) / 4) as usize)?;
        be.gemvq(w2, s.hn, w2.cols, 0, s.logits, w2.rows, 1)?;
        be.add(s.logits, pf.logits_buf.addr() + (step * vrows * 4) as u64, nv)?;
        be.add(s.logits, bias_addr, nv)?;
        be.argmax_rows(s.logits, nv, 1, s.amax)?;
        let id = be.get::<i32>(&self.scr, ((s.amax - o) / 4) as usize, 1)?[0] as u32;
        Ok(id)
    }

    pub(super) fn dspark_gpu_args(&mut self, m: &Inkling2Model, nt: usize) -> Result<(u64, u32, usize)> {
        let d = dev::get().context("no GPU device")?.lock().map_err(|_| anyhow::anyhow!("GPU device lock poisoned"))?;
        let be = &*d.parts[0].be;
        self.ensure_pf(be, &m.cfg, m.output.rows, nt)?;
        let pf = self.pf.as_ref().unwrap();
        let out_gpu = m.output.gpu.context("output.weight not on GPU")?;
        Ok((pf.logits_buf.addr(), out_gpu, m.output.rows))
    }

    pub(super) fn dspark_buf_addr(&self) -> Option<u64> {
        Some(self.pf.as_ref()?.dspark_buf.addr())
    }

    fn record_dspark_visit_on(&self, be: &dyn Backend, visit: usize, cur_a: u64, nt: usize, n: usize) -> Result<()> {
        let Some(k) = DSPARK_VISITS.iter().position(|&v| v == visit) else { return Ok(()) };
        let pf = self.pf.as_ref().unwrap();
        let o = pf.buf.addr();
        be.dtod(&pf.buf, (cur_a - o) as usize, &pf.dspark_buf, k * 4 * nt * n, 4 * nt * n)
    }

    fn record_dspark_visit(&self, visit: usize, cur_a: u64, nt: usize, n: usize) -> Result<()> {
        if !DSPARK_VISITS.contains(&visit) { return Ok(()); }
        let d = dev::get().unwrap().lock().unwrap();
        self.record_dspark_visit_on(&*d.parts[0].be, visit, cur_a, nt, n)
    }

    /// Run a chunk of token IDs or raw vision embeddings (`Some(emb)` skips `tok_norm`, matching `inkling2.cpp::build_inputs`).
    /// When `capture_dspark` is true, also returns the 4 target layer hidden states `[5, 23, 41, 48]` (`[4][nt][n_embd]`).
    /// Rows the next prompt chunks may have: `want`, or half of it down to 256 when VRAM has no room for that scratch.
    pub(super) fn prefill_rows(&mut self, m: &Inkling2Model, want: usize) -> usize {
        let d = dev::get().unwrap().lock().unwrap();
        let be = &*d.parts[0].be;
        let mut cap = want;
        while cap > 256 && self.ensure_pf(be, &m.cfg, m.output.rows, cap).is_err() { cap /= 2; }
        cap
    }

    pub(super) fn prefill_chunk_seq(
        &mut self,
        m: &Inkling2Model,
        seq: &[(u32, Option<&[f32]>)],
        want: bool,
        capture_dspark: bool,
        download_dspark: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let (c, pos0, nt) = (&m.cfg, m.toks.len(), seq.len());
        ensure!(nt > 0 && pos0 + nt <= m.max_ctx, "prefill_chunk: invalid range {pos0} + {nt}");
        let (n, core) = (c.n_embd, c.loop_end - c.loop_start);
        let t0 = std::time::Instant::now();
        let mut cur_host = vec![0f32; nt * n];
        let mut emb = vec![0f32; n];
        for (t, &(tok, raw_emb)) in seq.iter().enumerate() {
            if let Some(e) = raw_emb {
                ensure!(e.len() == n, "prefill_chunk_seq: embedding length {} != {n}", e.len());
                cur_host[t * n..(t + 1) * n].copy_from_slice(e);
            } else {
                ensure!((tok as usize) < m.tok_embd.rows, "token {tok} is outside the vocabulary");
                m.tok_embd.row_into(tok as usize, &mut emb);
                rms_norm_w(&emb, &m.tok_norm, c.eps, &mut cur_host[t * n..(t + 1) * n]);
            }
        }
        let (mut cur_a, mut x_a) = {
            let d = dev::get().unwrap().lock().unwrap();
            let be = &*d.parts[0].be;
            self.ensure_pf(be, c, m.output.rows, nt)?;
            self.ensure_pf_remote(&d, c, m.output.rows, nt)?;
            if !self.ahead { self.to_device(m, be, pos0)?; }
            let pf = self.pf.as_ref().unwrap();
            be.put(&cur_host, &pf.buf, 0)?;
            (pf.p.cur, pf.p.x)
        };
        // Optional prefill phase breakdown (STRATA_KV_PROF): time the paged placement coordination (place + write-back
        // + load) against the layer compute. The per-layer stream-ins + table uploads ride inside the layers' time
        // now (each streams just before its own attention). Gated, so it costs nothing normally.
        let kv_prof = std::env::var_os("STRATA_KV_PROF").is_some();
        let t_stream = std::time::Instant::now();
        // Paged KV: place this chunk's written pages resident under the prefill budget, + write back the evicted
        // victims (pool->host, before the stream-ins read them) + load the re-promoted pages, all before any layer's
        // stream-in reads the host store (Step B3). The layers' attended pages stream per layer just before that
        // layer's attention (prefill_layer → `layer_table`), which keeps the two ping-pong ring banks safe; the sync
        // lands the previous chunk's attentions ‒ a bank must not be refilled while it still reads.
        if self.kvrt.as_ref().is_some() {
            let written: Vec<usize> = (pos0..pos0 + nt).collect();
            let d = dev::get().unwrap().lock().unwrap();
            let be = &*d.parts[0].be;
            be.sync()?;
            let rt = self.kvrt.as_mut().unwrap();
            let (victims, reloades) = rt.place(&written, false)?;
            rt.write_back(be, &victims)?;
            rt.load_page(be, &reloades)?;
        }
        let stream_ms = t_stream.elapsed().as_secs_f64() * 1e3;
        let t_compute = std::time::Instant::now();
        let mut nb = 0usize;
        let mut visit = 0usize;
        for il in 0..c.loop_start {
            if capture_dspark { self.record_dspark_visit(visit, cur_a, nt, n)?; }
            visit += 1;
            self.prefill_layer(m, il, il, false, pos0, nt, false, &mut nb, &mut cur_a, &mut x_a)?;
        }
        {
            let d = dev::get().unwrap().lock().unwrap();
            let be = &*d.parts[0].be;
            let pf = self.pf.as_ref().unwrap();
            let o = pf.buf.addr();
            be.dtod(&pf.buf, (cur_a - o) as usize, &pf.buf, (pf.p.prelude - o) as usize, 4 * nt * n)?;
        }
        let n_pre = nb;
        for pass in 0..c.loop_count {
            let n_bank = nb.saturating_sub(n_pre + 1);
            if pass > 0 {
                let d = dev::get().unwrap().lock().unwrap();
                let be = &*d.parts[0].be;
                let pf = self.pf.as_ref().unwrap();
                let o = pf.buf.addr();
                if n_bank > 0 {
                    be.dtod(&pf.buf, (pf.p.blocks - o) as usize + 4 * (n_pre + 1) * nt * n,
                            &pf.buf, (pf.p.bank - o) as usize, 4 * n_bank * nt * n)?;
                }
                be.dtod(&pf.buf, (cur_a - o) as usize, &pf.buf, (pf.p.outb - o) as usize, 4 * nt * n)?;
                be.dtod(&pf.buf, (pf.p.prelude - o) as usize, &pf.buf, (cur_a - o) as usize, 4 * nt * n)?;
                nb = n_pre;
            }
            for ip in c.loop_start..c.loop_end {
                let il = if pass == 0 { ip } else { c.n_layer + (pass - 1) * core + ip - c.loop_start };
                if pass > 0 {
                    let d = dev::get().unwrap().lock().unwrap();
                    let be = &*d.parts[0].be;
                    let pf = self.pf.as_ref().unwrap();
                    be.ink_mix_n(pf.p.bank, n_bank, pf.p.outb, self.loops[ip - c.loop_start].msg_query.addr(), 4, pf.p.msg, n, nt)?;
                }
                if capture_dspark { self.record_dspark_visit(visit, cur_a, nt, n)?; }
                visit += 1;
                self.prefill_layer(m, il, ip, pass > 0, pos0, nt, false, &mut nb, &mut cur_a, &mut x_a)?;
            }
        }
        for il in c.loop_end..c.n_layer {
            if capture_dspark { self.record_dspark_visit(visit, cur_a, nt, n)?; }
            visit += 1;
            self.prefill_layer(m, il, il, false, pos0, nt, false, &mut nb, &mut cur_a, &mut x_a)?;
        }
        let compute_ms = t_compute.elapsed().as_secs_f64() * 1e3;
        if kv_prof {
            crate::say!("KVPROF chunk at {pos0} +{nt} tok: place {stream_ms:.2} ms, layers (incl. per-layer stream-ins) {compute_ms:.2} ms");
        }
        let dspark_feats = if capture_dspark {
            let d = dev::get().unwrap().lock().unwrap();
            let be = &*d.parts[0].be;
            let pf = self.pf.as_ref().unwrap();
            let o = pf.buf.addr();
            be.ink_mix_n(pf.p.blocks, nb, cur_a, self.out_query.addr(), 1, pf.p.h, n, nt)?;
            be.rms_norm(pf.p.h, n, self.out_norm.addr(), pf.p.hn, n, n, nt, c.eps)?;
            be.dtod(&pf.buf, (pf.p.hn - o) as usize, &pf.dspark_buf, 3 * 4 * nt * n, 4 * nt * n)?;
            if download_dspark {
                Some(be.get(&pf.dspark_buf, 0, 4 * nt * n)?)
            } else {
                None
            }
        } else {
            None
        };
        let logits = if want {
            let t = std::time::Instant::now();
            let d = dev::get().unwrap().lock().unwrap();
            let be = &*d.parts[0].be;
            let pf = self.pf.as_ref().unwrap();
            let (s, o) = (self.s, self.scr.addr());
            if !capture_dspark {
                be.ink_mix_n(pf.p.blocks, nb, cur_a, self.out_query.addr(), 1, pf.p.h, n, nt)?;
            }
            let last_h = pf.p.h + f((nt - 1) * n);
            be.rms_norm_q(last_h, n, self.out_norm.addr(), s.hn, n, n, 1, c.eps, s.nrm_xq, 0)?;
            be.gemvq(d.tensor(m.output.gpu.unwrap()), s.hn, n, s.nrm_xq, s.logits, c.n_vocab, 1)?;
            if c.softcap != 0.0 { be.softcap(s.logits, c.n_vocab, c.softcap)?; }
            let out = be.get(&self.scr, ((s.logits - o) / 4) as usize, c.n_vocab)?;
            m.lap(7, t);
            out
        } else {
            vec![]
        };
        m.report(pos0, nt, t0);
        Ok((logits, dspark_feats))
    }

    /// Run `1 <= nt <= VERIFY_MAX` candidate tokens `[anchor, drafts..]` on the GPU in a single batched pass,
    /// returning all `nt` logit vectors (`[nt][c.n_vocab]`) and optional CPU DSpark target features (`[4][nt][n_embd]`).
    /// When `download_dspark` is false, target features stay in `pf.dspark_buf` on GPU for zero-copy `inject_subset_gpu`.
    pub(super) fn verify_forward(
        &mut self,
        m: &Inkling2Model,
        toks: &[u32],
        capture_dspark: bool,
        download_dspark: bool,
    ) -> Result<(Vec<Vec<f32>>, Option<Vec<f32>>)> {
        let (logits, _, dspark) = self.verify_forward_impl(m, toks, capture_dspark, download_dspark, false)?;
        Ok((logits, dspark))
    }

    /// Greedy variant of `verify_forward`: runs `argmax_rows` on GPU and downloads only `nt` token IDs (`<= 64` bytes).
    pub(super) fn verify_forward_argmax(
        &mut self,
        m: &Inkling2Model,
        toks: &[u32],
        capture_dspark: bool,
        download_dspark: bool,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>)> {
        let (_, argmax, dspark) = self.verify_forward_impl(m, toks, capture_dspark, download_dspark, true)?;
        Ok((argmax, dspark))
    }

    fn verify_forward_impl(
        &mut self,
        m: &Inkling2Model,
        toks: &[u32],
        capture_dspark: bool,
        download_dspark: bool,
        argmax_only: bool,
    ) -> Result<(Vec<Vec<f32>>, Vec<u32>, Option<Vec<f32>>)> {
        let (c, pos0, nt) = (&m.cfg, m.toks.len(), toks.len());
        ensure!(nt > 0 && nt <= VERIFY_MAX && pos0 + nt <= m.max_ctx, "verify_forward: invalid range {pos0} + {nt}");
        let (n, core) = (c.n_embd, c.loop_end - c.loop_start);
        let h_total = hists(c).1;
        let t0 = std::time::Instant::now();
        let mut cur_host = vec![0f32; nt * n];
        let mut emb = vec![0f32; n];
        for (t, &tok) in toks.iter().enumerate() {
            ensure!((tok as usize) < m.tok_embd.rows, "token {tok} is outside the vocabulary");
            m.tok_embd.row_into(tok as usize, &mut emb);
            rms_norm_w(&emb, &m.tok_norm, c.eps, &mut cur_host[t * n..(t + 1) * n]);
        }

        // Fast all-VRAM graphed path: all 24 layers resident as slabs on GPU 0, Vulkan backend (`ink_attn_prefill_pos`).
        let can_fast_graph = self.all_full && self.pool.is_none() && self.rem.is_none()
            && self.layers.iter().all(|l| l.full_exps.as_ref().is_some_and(|fe| fe.part == 0));
        let fast_graph = can_fast_graph && {
            let d = dev::get().unwrap().lock().unwrap();
            let be = &*d.parts[0].be;
            be.name() == "vulkan" && Self::small(be, nt, true)
        };
        if fast_graph {
            let d = dev::get().unwrap().lock().unwrap();
            let be = &*d.parts[0].be;
            self.ensure_pf(be, c, m.output.rows, nt)?;
            if !self.ahead { self.to_device(m, be, pos0)?; }
            {
                let pf = self.pf.as_mut().unwrap();
                let mut want = Vec::with_capacity(self.slots.len() * 3);
                for (il, ds) in self.slots.iter().enumerate() {
                    let ip = layer_of(c, il);
                    want.push(ds.hist.addr());
                    if m.layers[ip].swa {
                        want.push(ds.k.addr());
                        want.push(ds.v.addr());
                    } else {
                        want.push(0);
                        want.push(0);
                    }
                }
                if pf.commit_ptrs_vals != want {
                    be.put(&want, &pf.commit_ptrs, 0)?;
                    pf.commit_ptrs_vals = want;
                }
            }
            let pf = self.pf.as_ref().unwrap();
            let o_scr = self.scr.addr();
            // Upload cur_host in <= 64 KB chunks so Vulkan uses inline cmd_update_buffer with zero staging stall.
            let chunk_floats = 16384; // 64 KiB
            for off in (0..cur_host.len()).step_by(chunk_floats) {
                let end = (off + chunk_floats).min(cur_host.len());
                be.put(&cur_host[off..end], &pf.buf, off)?;
            }
            be.put(&[pos0 as i32], &self.scr, ((self.s.pos - o_scr) / 4) as usize)?;

            let attn_splits_full = Self::verify_attn_splits(pos0 + nt, nt, false);
            let key = {
                use std::hash::{Hash, Hasher};
                let mut h = std::hash::DefaultHasher::new();
                (nt, capture_dspark, argmax_only, attn_splits_full, pf.buf.addr(), pf.logits_buf.addr()).hash(&mut h);
                for sl in &self.slots { sl.k.addr().hash(&mut h); }
                0x494E_4B56_0000_0000u64 | (h.finish() & 0x0000_FFFF_FFFF_FFFF)
            };
            if !self.verify_graph_keys.contains(&key) {
                self.verify_graph_keys.push(key);
            }
            let pf = self.pf.as_ref().unwrap();
            let o_pf = pf.buf.addr();
            let mut out_w = d.tensor(m.output.gpu.unwrap()).clone();
            out_w.rows = c.n_vocab.min(out_w.rows);
            let vrows = out_w.rows;

            let kw = c.n_head_kv * c.head_dim;
            let (rk_b, rv_b) = (2 * be.kv_words(kw, c.head_dim), 2 * be.kv_words_v(kw, c.head_dim));
            be.graph(key, &mut || {
                if !be.ink_commit_verify(
                    pf.commit_ptrs.addr(), pf.hist_bak.addr(), pf.conv_log.addr(), pf.swa_kc_log.addr(), pf.swa_vc_log.addr(),
                    self.slots.len(), kw, n, c.n_conv - 1, VERIFY_MAX, 0, 0, nt, c.n_swa, rk_b, rv_b, 0,
                )? {
                    be.batch(&mut || {
                        for (il, ds) in self.slots.iter().enumerate() {
                            be.dtod(&ds.hist, 0, &pf.hist_bak, il * 4 * h_total, 4 * h_total)?;
                        }
                        Ok(())
                    })?;
                }
                let (mut cur_a, mut x_a) = (pf.p.cur, pf.p.x);
                let mut nb = 0usize;
                let mut visit = 0usize;
                for il in 0..c.loop_start {
                    if capture_dspark { self.record_dspark_visit_on(be, visit, cur_a, nt, n)?; }
                    visit += 1;
                    self.verify_layer_gpu(be, &d, m, il, il, false, pos0, nt, true, &mut nb, &mut cur_a, &mut x_a)?;
                }
                be.dtod(&pf.buf, (cur_a - o_pf) as usize, &pf.buf, (pf.p.prelude - o_pf) as usize, 4 * nt * n)?;
                let n_pre = nb;
                for pass in 0..c.loop_count {
                    let n_bank = nb.saturating_sub(n_pre + 1);
                    if pass > 0 {
                        // cur_a -> outb must complete before prelude -> cur_a overwrites cur_a.
                        be.batch(&mut || {
                            if n_bank > 0 {
                                be.dtod(&pf.buf, (pf.p.blocks - o_pf) as usize + 4 * (n_pre + 1) * nt * n,
                                        &pf.buf, (pf.p.bank - o_pf) as usize, 4 * n_bank * nt * n)?;
                            }
                            be.dtod(&pf.buf, (cur_a - o_pf) as usize, &pf.buf, (pf.p.outb - o_pf) as usize, 4 * nt * n)
                        })?;
                        be.dtod(&pf.buf, (pf.p.prelude - o_pf) as usize, &pf.buf, (cur_a - o_pf) as usize, 4 * nt * n)?;
                        nb = n_pre;
                    }
                    for ip in c.loop_start..c.loop_end {
                        let il = if pass == 0 { ip } else { c.n_layer + (pass - 1) * core + ip - c.loop_start };
                        if pass > 0 {
                            be.ink_mix_n(pf.p.bank, n_bank, pf.p.outb, self.loops[ip - c.loop_start].msg_query.addr(), 4, pf.p.msg, n, nt)?;
                        }
                        if capture_dspark { self.record_dspark_visit_on(be, visit, cur_a, nt, n)?; }
                        visit += 1;
                        self.verify_layer_gpu(be, &d, m, il, ip, pass > 0, pos0, nt, true, &mut nb, &mut cur_a, &mut x_a)?;
                    }
                }
                for il in c.loop_end..c.n_layer {
                    if capture_dspark { self.record_dspark_visit_on(be, visit, cur_a, nt, n)?; }
                    visit += 1;
                    self.verify_layer_gpu(be, &d, m, il, il, false, pos0, nt, true, &mut nb, &mut cur_a, &mut x_a)?;
                }
                be.ink_mix_norm_q(pf.p.blocks, nb, cur_a, self.out_query.addr(), self.out_norm.addr(), pf.p.hn, pf.p.nrm_xq, n, nt, 1, 1, 1, 0, c.eps)?;
                if capture_dspark {
                    be.batch(&mut || {
                        be.dtod(&pf.buf, (pf.p.hn - o_pf) as usize, &pf.dspark_buf, 3 * 4 * nt * n, 4 * nt * n)?;
                        be.gemvq(&out_w, pf.p.hn, n, pf.p.nrm_xq, pf.logits_buf.addr(), vrows, nt)
                    })?;
                } else {
                    be.gemvq(&out_w, pf.p.hn, n, pf.p.nrm_xq, pf.logits_buf.addr(), vrows, nt)?;
                }
                if argmax_only {
                    // softcap is strictly monotonic, so argmax over pre-softcap logits is identical.
                    be.argmax_rows(pf.logits_buf.addr(), vrows, nt, self.s.amax)?;
                } else if c.softcap != 0.0 {
                    be.softcap(pf.logits_buf.addr(), nt * vrows, c.softcap)?;
                }
                Ok(())
            })?;

            let dspark = if capture_dspark && download_dspark {
                Some(be.get(&pf.dspark_buf, 0, 4 * nt * n)?)
            } else {
                None
            };
            let (logits_all, argmax_ids) = if argmax_only {
                let raw: Vec<i32> = be.get(&self.scr, ((self.s.amax - o_scr) / 4) as usize, nt)?;
                (Vec::new(), raw.into_iter().map(|id| id as u32).collect())
            } else {
                let raw: Vec<f32> = be.get(&pf.logits_buf, 0, nt * vrows)?;
                let logits: Vec<Vec<f32>> = (0..nt).map(|i| raw[i * vrows..i * vrows + c.n_vocab].to_vec()).collect();
                (logits, Vec::new())
            };
            m.report(pos0, nt, t0);
            return Ok((logits_all, argmax_ids, dspark));
        }

        let (mut cur_a, mut x_a) = {
            let d = dev::get().unwrap().lock().unwrap();
            let be = &*d.parts[0].be;
            self.ensure_pf(be, c, m.output.rows, nt)?;
            self.ensure_pf_remote(&d, c, m.output.rows, nt)?;
            if !self.ahead { self.to_device(m, be, pos0)?; }
            let pf = self.pf.as_ref().unwrap();
            be.batch(&mut || {
                for (il, ds) in self.slots.iter().enumerate() {
                    be.dtod(&ds.hist, 0, &pf.hist_bak, il * 4 * h_total, 4 * h_total)?;
                }
                Ok(())
            })?;
            be.put(&cur_host, &pf.buf, 0)?;
            (pf.p.cur, pf.p.x)
        };
        let mut nb = 0usize;
        let mut visit = 0usize;
        for il in 0..c.loop_start {
            if capture_dspark { self.record_dspark_visit(visit, cur_a, nt, n)?; }
            visit += 1;
            self.prefill_layer(m, il, il, false, pos0, nt, true, &mut nb, &mut cur_a, &mut x_a)?;
        }
        {
            let d = dev::get().unwrap().lock().unwrap();
            let be = &*d.parts[0].be;
            let pf = self.pf.as_ref().unwrap();
            let o = pf.buf.addr();
            be.dtod(&pf.buf, (cur_a - o) as usize, &pf.buf, (pf.p.prelude - o) as usize, 4 * nt * n)?;
        }
        let n_pre = nb;
        for pass in 0..c.loop_count {
            let n_bank = nb.saturating_sub(n_pre + 1);
            if pass > 0 {
                let d = dev::get().unwrap().lock().unwrap();
                let be = &*d.parts[0].be;
                let pf = self.pf.as_ref().unwrap();
                let o = pf.buf.addr();
                be.batch(&mut || {
                    if n_bank > 0 {
                        be.dtod(&pf.buf, (pf.p.blocks - o) as usize + 4 * (n_pre + 1) * nt * n,
                                &pf.buf, (pf.p.bank - o) as usize, 4 * n_bank * nt * n)?;
                    }
                    be.dtod(&pf.buf, (cur_a - o) as usize, &pf.buf, (pf.p.outb - o) as usize, 4 * nt * n)
                })?;
                be.dtod(&pf.buf, (pf.p.prelude - o) as usize, &pf.buf, (cur_a - o) as usize, 4 * nt * n)?;
                nb = n_pre;
            }
            for ip in c.loop_start..c.loop_end {
                let il = if pass == 0 { ip } else { c.n_layer + (pass - 1) * core + ip - c.loop_start };
                if pass > 0 {
                    let d = dev::get().unwrap().lock().unwrap();
                    let be = &*d.parts[0].be;
                    let pf = self.pf.as_ref().unwrap();
                    be.ink_mix_n(pf.p.bank, n_bank, pf.p.outb, self.loops[ip - c.loop_start].msg_query.addr(), 4, pf.p.msg, n, nt)?;
                }
                if capture_dspark { self.record_dspark_visit(visit, cur_a, nt, n)?; }
                visit += 1;
                self.prefill_layer(m, il, ip, pass > 0, pos0, nt, true, &mut nb, &mut cur_a, &mut x_a)?;
            }
        }
        for il in c.loop_end..c.n_layer {
            if capture_dspark { self.record_dspark_visit(visit, cur_a, nt, n)?; }
            visit += 1;
            self.prefill_layer(m, il, il, false, pos0, nt, true, &mut nb, &mut cur_a, &mut x_a)?;
        }
        let (logits_all, argmax_ids, dspark_feats) = {
            let t = std::time::Instant::now();
            let d = dev::get().unwrap().lock().unwrap();
            let be = &*d.parts[0].be;
            let pf = self.pf.as_ref().unwrap();
            let (o, o_scr) = (pf.buf.addr(), self.scr.addr());
            let mut out_w = d.tensor(m.output.gpu.unwrap()).clone();
            out_w.rows = c.n_vocab.min(out_w.rows);
            let vrows = out_w.rows;
            be.ink_mix_n(pf.p.blocks, nb, cur_a, self.out_query.addr(), 1, pf.p.h, n, nt)?;
            if Self::small(be, nt, true) {
                be.rms_norm_q(pf.p.h, n, self.out_norm.addr(), pf.p.hn, n, n, nt, c.eps, pf.p.nrm_xq, 0)?;
                be.gemvq(&out_w, pf.p.hn, n, pf.p.nrm_xq, pf.logits_buf.addr(), vrows, nt)?;
            } else {
                be.rms_norm(pf.p.h, n, self.out_norm.addr(), pf.p.hn, n, n, nt, c.eps)?;
                be.gemm_dense(&out_w, nt, pf.p.hn, n, pf.logits_buf.addr(), vrows, 0)?;
            }
            if !argmax_only && c.softcap != 0.0 {
                be.softcap(pf.logits_buf.addr(), nt * vrows, c.softcap)?;
            }
            let dspark = if capture_dspark {
                be.dtod(&pf.buf, (pf.p.hn - o) as usize, &pf.dspark_buf, 3 * 4 * nt * n, 4 * nt * n)?;
                if download_dspark {
                    Some(be.get(&pf.dspark_buf, 0, 4 * nt * n)?)
                } else {
                    None
                }
            } else {
                None
            };
            let (logits, argmax) = if argmax_only {
                be.argmax_rows(pf.logits_buf.addr(), vrows, nt, self.s.amax)?;
                let raw: Vec<i32> = be.get(&self.scr, ((self.s.amax - o_scr) / 4) as usize, nt)?;
                (Vec::new(), raw.into_iter().map(|id| id as u32).collect())
            } else {
                let raw: Vec<f32> = be.get(&pf.logits_buf, 0, nt * vrows)?;
                let logits: Vec<Vec<f32>> = (0..nt).map(|i| raw[i * vrows..i * vrows + c.n_vocab].to_vec()).collect();
                (logits, Vec::new())
            };
            m.lap(7, t);
            (logits, argmax, dspark)
        };
        m.report(pos0, nt, t0);
        Ok((logits_all, argmax_ids, dspark_feats))
    }

    /// All-VRAM single-layer verify pass recorded directly into `be` (lock already held by caller).
    #[allow(clippy::too_many_arguments)]
    fn verify_layer_gpu(
        &self, be: &dyn Backend, d: &dev::Dev, m: &Inkling2Model, il: usize, ip: usize, msgs: bool,
        pos0: usize, nt: usize, graph: bool, nb: &mut usize, cur_a: &mut u64, x_a: &mut u64,
    ) -> Result<()> {
        let (c, ml, l, ds, rank) = (&m.cfg, &m.layers[ip], &self.layers[ip], &self.slots[il], self.rank);
        let (n, hd, nh, nkv, nr, nc) = (c.n_embd, c.head_dim, c.n_head, c.n_head_kv, c.n_rel, c.n_conv);
        let kw = nkv * hd;
        let lp = &self.loops[ip.clamp(c.loop_start, c.loop_end - 1) - c.loop_start];
        let hist = |j: usize| ds.hist.addr() + f(hists(c).0[j]);
        let pf = self.pf.as_ref().unwrap();
        let (p, buf_o) = (pf.p, pf.buf.addr());
        let log_base = il * 4 * VERIFY_MAX * (2 * kw + 2 * n);
        let w = |x: &Mat| d.tensor(x.gpu.unwrap());
        let fe = l.full_exps.as_ref().unwrap();

        let (mut ins, mut n_in) = (*cur_a, 1);
        let n_w = l.norms.len() / (4 * n);
        let xq_stride_floats = ((n + n.div_ceil(32) * 4).div_ceil(16) * 4) * nt;
        let xq_stride_bytes = 4 * xq_stride_floats;
        let n_n = if msgs {
            3usize.max(n_w)
        } else if let Some(q) = &l.res_query {
            (q.len() / (4 * n)).max(n_w)
        } else {
            n_w
        };
        let norm_xq = |j: usize| p.nrm_xq + f(j.min(n_n - 1) * xq_stride_floats);
        if !msgs {
            if let Some(q) = &l.res_query {
                let q_in = q.len() / (4 * n);
                be.ink_mix_norm_q(p.blocks, *nb, *cur_a, q.addr(), l.norms.addr(), p.nrm, p.nrm_xq, n, nt, q_in, n_w, n_n, xq_stride_bytes, c.eps)?;
            } else if n_n > 1 {
                be.batch(&mut || {
                    for j in 0..n_n {
                        let wj = l.norms.addr() + f(j.min(n_w - 1) * n);
                        let oj = p.nrm + f(j * nt * n);
                        be.rms_norm_q(ins, n, wj, oj, n, n, nt, c.eps, norm_xq(j), 0)?;
                    }
                    Ok(())
                })?;
            } else {
                be.rms_norm_q(ins, n, l.norms.addr(), p.nrm, n, n, nt, c.eps, norm_xq(0), 0)?;
            }
        } else {
            if let Some(q) = &l.res_query {
                (ins, n_in) = (p.ins, q.len() / (4 * n));
                be.ink_mix_n(p.blocks, *nb, *cur_a, q.addr(), n_in, ins, n, nt)?;
            }
            be.ink_ctrl_n(lp.down.addr(), lp.gain.addr(), lp.forget.addr(), ins, n_in, p.msg, p.gate, p.ins2, n, rank, 3, nt)?;
            be.batch(&mut || {
                for j in 0..n_n {
                    let xj = p.ins2 + f(j.min(2) * nt * n);
                    let wj = l.norms.addr() + f(j.min(n_w - 1) * n);
                    let oj = p.nrm + f(j * nt * n);
                    be.rms_norm_q(xj, n, wj, oj, n, n, nt, c.eps, norm_xq(j), 0)?;
                }
                Ok(())
            })?;
        }
        let inp = |j: usize| p.nrm + f(j.min(n_n - 1) * nt * n);
        be.batch(&mut || {
            be.gemvq2(w(&ml.wq), w(&ml.gate), inp(0), n, norm_xq(0), p.q, p.og, nt)?;
            be.gemvq(w(&ml.rel), inp(0), n, norm_xq(0), p.r, ml.rel.rows, nt)?;
            be.gemvq(w(&ml.sink), inp(0), n, norm_xq(0), p.sink, ml.sink.rows, nt)?;
            if n_n == 1 {
                be.gemvq2(w(&ml.wk), w(&ml.wv), inp(1), n, norm_xq(1), p.k, p.v, nt)?;
            } else {
                be.gemvq(w(&ml.wk), inp(1), n, norm_xq(1), p.k, ml.wk.rows, nt)?;
                be.gemvq(w(&ml.wv), inp(2), n, norm_xq(2), p.v, ml.wv.rows, nt)?;
            }
            if let Some([kp, vp]) = &ml.conv_proj {
                be.gemvq(w(kp), inp(1), n, norm_xq(1), p.kp, kp.rows, nt)?;
                be.gemvq(w(vp), inp(2), n, norm_xq(2), p.vp, vp.rows, nt)?;
            }
            Ok(())
        })?;
        let log_alpha = if ml.swa { 0.0 } else { c.log_alpha };
        let taps = if ml.conv_proj.is_some() { [p.kp, p.vp] } else { [0, 0] };
        let conv_log_a = pf.conv_log.addr();
        let (rk, rv) = (2 * be.kv_words(kw, c.head_dim), 2 * be.kv_words_v(kw, c.head_dim));
        let (bk, bv) = (il * VERIFY_MAX * rk, il * VERIFY_MAX * rv);
        let (kd, vd, kv_at0, kv_ring, kv_pos_ptr, kc_new, vc_new, ring, win) = if ml.swa {
            let (kd, vd) = (pf.swa_kc_log.addr() + bk as u64, pf.swa_vc_log.addr() + bv as u64);
            (kd, vd, 0usize, nt, 0u64, kd, vd, c.n_swa, c.n_swa)
        } else {
            let (at0, pp) = if graph { (0usize, self.s.pos) } else { (pos0, 0u64) };
            (ds.k.addr(), ds.v.addr(), at0, ds.cap, pp, 0u64, 0u64, ds.cap, 0usize)
        };
        let mut fused_kv = false;
        be.batch(&mut || {
            let fk = be.ink_conv_clip_kv(p.k, l.convs[0].addr(), taps[0], hist(0), conv_log_a + log_base as u64, kd, kv_pos_ptr, nkv, hd, nc, nt, c.qk_clip, 0.0, kv_at0, kv_ring, 0)?;
            let fv = if fk {
                be.ink_conv_clip_kv(p.v, l.convs[1].addr(), taps[1], hist(1), conv_log_a + (log_base + 4 * VERIFY_MAX * kw) as u64, vd, kv_pos_ptr, nkv, hd, nc, nt, 0.0, c.eps, kv_at0, kv_ring, 1)?
            } else { false };
            fused_kv = fk && fv;
            if !fused_kv {
                be.ink_conv_fused(p.k, 0, l.convs[0].addr(), taps[0], hist(0), conv_log_a + log_base as u64, p.k2, 0, kw, nc, hd, nt, 0)?;
                be.ink_conv_fused(p.v, 0, l.convs[1].addr(), taps[1], hist(1), conv_log_a + (log_base + 4 * VERIFY_MAX * kw) as u64, p.v2, 0, kw, nc, hd, nt, 0)?;
            }
            if graph {
                be.ink_clip_pos(p.q, l.q_clip.addr(), hd, nh, nt, c.qk_clip, 0.0, 1.0, 0, 1, self.s.pos, log_alpha, c.log_floor)?;
                be.ink_clip_pos(p.r, l.rel_clip.addr(), nr, nh, nt, c.rel_clip, 0.0, 1.0, 0, 1, self.s.pos, log_alpha, c.log_floor)
            } else {
                be.ink_clip_n(p.q, l.q_clip.addr(), hd, nh, nt, c.qk_clip, 0.0, 1.0, 0, 0, 1, pos0, log_alpha, c.log_floor)?;
                be.ink_clip_n(p.r, l.rel_clip.addr(), nr, nh, nt, c.rel_clip, 0.0, 1.0, 0, 0, 1, pos0, log_alpha, c.log_floor)
            }
        })?;
        if !fused_kv {
            if ml.swa {
                be.batch(&mut || {
                    be.ink_clip_n(p.k2, 0, hd, nkv, nt, c.qk_clip, 0.0, 1.0, kd, 0, nt, 0, 0.0, 1.0)?;
                    be.ink_clip_n_v(p.v2, 0, hd, nkv, nt, 0.0, c.eps, 1.0, vd, 0, nt, 0, 0.0, 1.0)
                })?;
            } else {
                be.batch(&mut || {
                    if graph {
                        be.ink_clip_pos(p.k2, 0, hd, nkv, nt, c.qk_clip, 0.0, 1.0, ds.k.addr(), ds.cap, self.s.pos, 0.0, 1.0)?;
                        be.ink_clip_pos_v(p.v2, 0, hd, nkv, nt, 0.0, c.eps, 1.0, ds.v.addr(), ds.cap, self.s.pos, 0.0, 1.0)
                    } else {
                        be.ink_clip_n(p.k2, 0, hd, nkv, nt, c.qk_clip, 0.0, 1.0, ds.k.addr(), pos0, ds.cap, 0, 0.0, 1.0)?;
                        be.ink_clip_n_v(p.v2, 0, hd, nkv, nt, 0.0, c.eps, 1.0, ds.v.addr(), pos0, ds.cap, 0, 0.0, 1.0)
                    }
                })?;
            }
        }
        let splits = Self::verify_attn_splits(pos0 + nt, nt, ml.swa);
        let att_xq = match be.ink_attn_verify(
            p.q, p.r, p.sink, p.og, ds.k.addr(), ds.v.addr(), kc_new, vc_new, l.rel_bias.addr(),
            pf.verify_sc.addr(), p.att, pf.att_xq.addr(),
            if graph { self.s.pos } else { 0 }, pos0, nt, nh, nkv, hd, nr, c.rel_extent, ring, win, splits,
        )? {
            Some(xq) => xq,
            None => {
                if graph {
                    be.ink_attn_prefill_pos(
                        p.q, p.r, p.sink, p.og, ds.k.addr(), ds.v.addr(), kc_new, vc_new, l.rel_bias.addr(), p.att,
                        self.s.pos, nt, nh, nkv, hd, nr, c.rel_extent, ring, win,
                    )?;
                } else {
                    be.ink_attn_prefill(
                        p.q, p.r, p.sink, p.og, ds.k.addr(), ds.v.addr(), kc_new, vc_new, l.rel_bias.addr(), p.att,
                        pos0, nt, nh, nkv, hd, nr, c.rel_extent, ring, win,
                    )?;
                }
                0
            }
        };
        be.gemvq(w(&ml.wo), p.att, ml.wo.cols, att_xq, p.proj, ml.wo.rows, nt)?;
        let conv_log_wo = conv_log_a + (log_base + 4 * VERIFY_MAX * 2 * kw) as u64;
        if ip % c.block_size == 0 {
            be.batch(&mut || {
                be.ink_conv_fused(p.proj, 0, l.convs[2].addr(), 0, hist(2), conv_log_wo, *x_a, 0, n, nc, hd, nt, 0)?;
                be.dtod(&pf.buf, (*cur_a - buf_o) as usize, &pf.buf, (p.blocks - buf_o) as usize + 4 * (*nb) * nt * n, 4 * nt * n)
            })?;
            *nb += 1;
        } else {
            be.ink_conv_fused(p.proj, 0, l.convs[2].addr(), 0, hist(2), conv_log_wo, *x_a, *cur_a, n, nc, hd, nt, 0)?;
        }
        let ffn_xq = if fe.gu_ty.float_x() { 0 } else { p.xh };
        if !msgs {
            be.ink_mix_norm_q(p.blocks, *nb, *x_a, l.ffn_query.addr(), l.ffn_norm.addr(), p.hn, ffn_xq, n, nt, 1, 1, 1, 0, c.eps)?;
        } else {
            be.ink_mix_n(p.blocks, *nb, *x_a, l.ffn_query.addr(), 1, p.h, n, nt)?;
            let at = |b: &Buf, cols: usize| b.addr() + 2 * (3 * rank * cols) as u64;
            be.ink_ctrl_n(at(&lp.down, 2 * n), at(&lp.gain, n), at(&lp.forget, n), p.h, 1, p.msg + f(3 * nt * n), p.gate, p.h2, n, rank, 1, nt)?;
            if fe.gu_ty.float_x() {
                be.rms_norm(p.h2, n, l.ffn_norm.addr(), p.hn, n, n, nt, c.eps)?;
            } else {
                be.rms_norm_q(p.h2, n, l.ffn_norm.addr(), p.hn, n, n, nt, c.eps, p.xh, 0)?;
            }
        }
        // Fused MoE FFN + conv + residual add (`nt <= VERIFY_MAX = 16`, single MoE batch).
        let (nf, k) = (c.n_ff_exp, c.n_used);
        be.gemvq(&fe.gate_inp, p.hn, fe.gate_inp.cols, 0, p.rlogits, fe.gate_inp.rows, nt)?;
        let gu_sc = fe.gu_scale.as_ref().map_or(0, |b| b.addr());
        let dn_sc = fe.dn_scale.as_ref().map_or(0, |b| b.addr());
        let gsc_out = if gu_sc != 0 { p.gsc } else { 0 };
        be.ink_moe_ffn(
            p.rlogits, fe.bias.addr(), p.ids, p.wts, gu_sc, dn_sc, gsc_out,
            c.n_expert, k, c.exp_scale, nt,
            fe.gu_ty, fe.gu_rows, fe.gu_cols, fe.gu.addr(), fe.gu_stride,
            fe.dn_ty, fe.dn_rows, fe.dn_cols, fe.dn.addr(), fe.dn_stride,
            p.hn, n, p.xh, p.y, p.xq, p.d,
            nf, c.situ_beta, c.situ_linear_beta,
        )?;
        let conv_log_ffn = conv_log_a + (log_base + 4 * VERIFY_MAX * (2 * kw + n)) as u64;
        be.ink_conv_fused(p.d, p.wts, l.convs[3].addr(), 0, hist(3), conv_log_ffn, *x_a, *x_a, n, nc, hd, nt, k)?;
        std::mem::swap(cur_a, x_a);
        Ok(())
    }

    /// Commit the first `keep` (`1 <= keep <= nt`) tokens of a `verify_forward` pass on the GPU in place.
    pub(super) fn commit_verify(&self, m: &Inkling2Model, pos0: usize, keep: usize, nt: usize) -> Result<()> {
        let c = &m.cfg;
        let (n, kw, hm) = (c.n_embd, c.n_head_kv * c.head_dim, c.n_conv - 1);
        let (h_offs, h_total) = hists(c);
        let conv_widths = [kw, kw, n, n];
        let log_slot_bytes = 4 * VERIFY_MAX * (2 * kw + 2 * n);
        let log_offs = [0, 4 * VERIFY_MAX * kw, 4 * VERIFY_MAX * 2 * kw, 4 * VERIFY_MAX * (2 * kw + n)];
        let d = dev::get().unwrap().lock().unwrap();
        let be = &*d.parts[0].be;
        let pf = self.pf.as_ref().unwrap();
        let (rk, rv) = (2 * be.kv_words(kw, c.head_dim), 2 * be.kv_words_v(kw, c.head_dim));
        if !pf.commit_ptrs_vals.is_empty() && be.ink_commit_verify(
            pf.commit_ptrs.addr(), pf.hist_bak.addr(), pf.conv_log.addr(), pf.swa_kc_log.addr(), pf.swa_vc_log.addr(),
            self.slots.len(), kw, n, hm, VERIFY_MAX, pos0, keep, nt, c.n_swa, rk, rv, 1,
        )? {
            return Ok(());
        }
        be.batch(&mut || {
            for (il, ds) in self.slots.iter().enumerate() {
                let ip = layer_of(c, il);
                if m.layers[ip].swa && keep > 0 {
                    // SWA candidate K/V rows were staged in swa_kc_log/swa_vc_log; commit the `keep` accepted rows.
                    let (bk, bv) = (il * VERIFY_MAX * rk, il * VERIFY_MAX * rv);
                    let dst0 = pos0 % c.n_swa;
                    let first = keep.min(c.n_swa - dst0);
                    be.dtod(&pf.swa_kc_log, bk, &ds.k, dst0 * rk, first * rk)?;
                    be.dtod(&pf.swa_vc_log, bv, &ds.v, dst0 * rv, first * rv)?;
                    if first < keep {
                        be.dtod(&pf.swa_kc_log, bk + first * rk, &ds.k, 0, (keep - first) * rk)?;
                        be.dtod(&pf.swa_vc_log, bv + first * rv, &ds.v, 0, (keep - first) * rv)?;
                    }
                }
                if keep < nt {
                    let bak_base = il * 4 * h_total;
                    let log_base = il * log_slot_bytes;
                    for j in 0..4 {
                        let w = conv_widths[j];
                        let dst_off = 4 * h_offs[j];
                        if keep >= hm {
                            let src_off = log_base + log_offs[j] + 4 * (keep - hm) * w;
                            be.dtod(&pf.conv_log, src_off, &ds.hist, dst_off, 4 * hm * w)?;
                        } else {
                            let old_rows = hm - keep;
                            let bak_off = bak_base + dst_off + 4 * keep * w;
                            be.dtod(&pf.hist_bak, bak_off, &ds.hist, dst_off, 4 * old_rows * w)?;
                            let log_off = log_base + log_offs[j];
                            be.dtod(&pf.conv_log, log_off, &ds.hist, dst_off + 4 * old_rows * w, 4 * keep * w)?;
                        }
                    }
                }
            }
            Ok(())
        })
    }

    /// Whether a draft check of `nt` rows runs the matvec kernels (`gemvq`, `moe_gemv`) and not the GEMM. Measured on
    /// an RTX 3060: on CUDA a check of 7 rows or more is faster through the GEMM (16 rows take 184 ms against 254 ms),
    /// on Vulkan the matvec kernels are faster up to `VERIFY_MAX` rows. A prompt chunk keeps the old limit, so the
    /// logits of a plain run are unchanged.
    fn small(be: &dyn Backend, nt: usize, verify: bool) -> bool {
        nt <= if verify && be.name() == "cuda" { 6 } else { VERIFY_MAX }
    }

    /// Split-K count for `ink_attn_verify`: scales up to 64 splits at deep context inside the existing `verify_sc`
    /// allocation (`VERIFY_MAX * 16` slots per head = 256, so `nt <= 4` fits up to 64 splits with zero extra VRAM).
    fn verify_attn_splits(pos_end: usize, nt: usize, swa: bool) -> usize {
        if pos_end <= 384 { return 1; }
        let want = if swa || pos_end <= 2048 {
            8
        } else if pos_end <= 16384 {
            32
        } else {
            64
        };
        want.min((VERIFY_MAX * 16) / nt.max(1)).max(1)
    }

    fn proj_n(be: &dyn Backend, w: &GpuTensor, small: bool, nt: usize, x: u64, xq: u64, y: u64, act: i32) -> Result<()> {
        if small {
            be.gemvq(w, x, w.cols, xq, y, w.rows, nt)
        } else {
            be.gemm_dense(w, nt, x, w.cols, y, w.rows, act)
        }
    }

    fn prefill_layer(
        &self, m: &Inkling2Model, il: usize, ip: usize, msgs: bool,
        pos0: usize, nt: usize, verify_mode: bool, nb: &mut usize, cur_a: &mut u64, x_a: &mut u64,
    ) -> Result<()> {
        let (c, ml, l, ds, rank) = (&m.cfg, &m.layers[ip], &self.layers[ip], &self.slots[il], self.rank);
        let (n, hd, nh, nkv, nr, nc) = (c.n_embd, c.head_dim, c.n_head, c.n_head_kv, c.n_rel, c.n_conv);
        let kw = nkv * hd;
        let lp = &self.loops[ip.clamp(c.loop_start, c.loop_end - 1) - c.loop_start];
        let hist = |j: usize| ds.hist.addr() + f(hists(c).0[j]);
        let pf = self.pf.as_ref().unwrap();
        let (p, buf_o) = (pf.p, pf.buf.addr());
        let log_base = il * 4 * VERIFY_MAX * (2 * kw + 2 * n);

        let has_full_exps = {
            let t_prep = std::time::Instant::now();
            let d = dev::get().unwrap().lock().unwrap();
            let be = &*d.parts[0].be;
            let w = |x: &Mat| d.tensor(x.gpu.unwrap());
            let small = Self::small(be, nt, verify_mode);
            let n_w = l.norms.len() / (4 * n);
            let xq_stride = ((n + n.div_ceil(32) * 4).div_ceil(16) * 4) * nt;
            let (mut ins, mut n_in) = (*cur_a, 1);
            let n_n;
            if !msgs && !small && let Some(q) = &l.res_query {
                let q_in = q.len() / (4 * n);
                n_n = q_in.max(n_w);
                be.ink_mix_norm_q(p.blocks, *nb, *cur_a, q.addr(), l.norms.addr(), p.nrm, 0, n, nt, q_in, n_w, n_n, 0, c.eps)?;
            } else {
                if let Some(q) = &l.res_query {
                    (ins, n_in) = (p.ins, q.len() / (4 * n));
                    be.ink_mix_n(p.blocks, *nb, *cur_a, q.addr(), n_in, ins, n, nt)?;
                }
                if msgs {
                    be.ink_ctrl_n(lp.down.addr(), lp.gain.addr(), lp.forget.addr(), ins, n_in, p.msg, p.gate, p.ins2, n, rank, 3, nt)?;
                    (ins, n_in) = (p.ins2, 3);
                }
                n_n = n_in.max(n_w);
                let norm_xq = |j: usize| p.nrm_xq + f(j.min(n_n - 1) * xq_stride);
                be.batch(&mut || {
                    for j in 0..n_n {
                        let xj = ins + f(j.min(n_in - 1) * nt * n);
                        let wj = l.norms.addr() + f(j.min(n_w - 1) * n);
                        let oj = p.nrm + f(j * nt * n);
                        if small {
                            be.rms_norm_q(xj, n, wj, oj, n, n, nt, c.eps, norm_xq(j), 0)?;
                        } else {
                            be.rms_norm(xj, n, wj, oj, n, n, nt, c.eps)?;
                        }
                    }
                    Ok(())
                })?;
            }
            let norm_xq = |j: usize| p.nrm_xq + f(j.min(n_n - 1) * xq_stride);
            let inp = |j: usize| p.nrm + f(j.min(n_n - 1) * nt * n);
            let sx = crate::backend::SAME_X;
            Self::proj_n(be, w(&ml.wq), small, nt, inp(0), norm_xq(0), p.q, 0)?;
            be.batch(&mut || {
                Self::proj_n(be, w(&ml.gate), small, nt, inp(0), norm_xq(0), p.og, sx)?;
                Self::proj_n(be, w(&ml.rel), small, nt, inp(0), norm_xq(0), p.r, sx)?;
                Self::proj_n(be, w(&ml.sink), small, nt, inp(0), norm_xq(0), p.sink, sx)
            })?;
            let k_sx = if n_n == 1 { sx } else { 0 };
            Self::proj_n(be, w(&ml.wk), small, nt, inp(1), norm_xq(1), p.k, k_sx)?;
            if let Some([kp, _]) = &ml.conv_proj {
                Self::proj_n(be, w(kp), small, nt, inp(1), norm_xq(1), p.kp, sx)?;
            }
            Self::proj_n(be, w(&ml.wv), small, nt, inp(2), norm_xq(2), p.v, k_sx)?;
            if let Some([_, vp]) = &ml.conv_proj {
                Self::proj_n(be, w(vp), small, nt, inp(2), norm_xq(2), p.vp, sx)?;
            }
            if verify_mode {
                be.batch(&mut || {
                    be.dtod(&pf.buf, (p.k - buf_o) as usize, &pf.conv_log, log_base, 4 * nt * kw)?;
                    be.dtod(&pf.buf, (p.v - buf_o) as usize, &pf.conv_log, log_base + 4 * VERIFY_MAX * kw, 4 * nt * kw)
                })?;
            }
            let taps = if ml.conv_proj.is_some() { [p.kp, p.vp] } else { [0, 0] };
            be.batch(&mut || {
                be.ink_conv_batch(p.k, l.convs[0].addr(), taps[0], hist(0), p.k2, kw, nc, hd, nt)?;
                be.ink_conv_batch(p.v, l.convs[1].addr(), taps[1], hist(1), p.v2, kw, nc, hd, nt)
            })?;
            let log_alpha = if ml.swa { 0.0 } else { c.log_alpha };
            let (rk, rv) = (2 * be.kv_words(kw, c.head_dim), 2 * be.kv_words_v(kw, c.head_dim));
            if verify_mode {
                let (bk, bv) = (il * VERIFY_MAX * rk, il * VERIFY_MAX * rv);
                let (kd, vd, at0, kvr) = if ml.swa {
                    (pf.swa_kc_log.addr() + bk as u64, pf.swa_vc_log.addr() + bv as u64, 0, nt)
                } else {
                    (ds.k.addr(), ds.v.addr(), pos0, ds.cap)
                };
                be.batch(&mut || {
                    be.ink_clip_n(p.q, l.q_clip.addr(), hd, nh, nt, c.qk_clip, 0.0, 1.0, 0, 0, 1, pos0, log_alpha, c.log_floor)?;
                    be.ink_clip_n(p.r, l.rel_clip.addr(), nr, nh, nt, c.rel_clip, 0.0, 1.0, 0, 0, 1, pos0, log_alpha, c.log_floor)?;
                    be.ink_clip_n(p.k2, 0, hd, nkv, nt, c.qk_clip, 0.0, 1.0, kd, at0, kvr, 0, 0.0, 1.0)?;
                    be.ink_clip_n_v(p.v2, 0, hd, nkv, nt, 0.0, c.eps, 1.0, vd, at0, kvr, 0, 0.0, 1.0)
                })?;
                let (kc_new, vc_new, ring, win) = if ml.swa {
                    (kd, vd, c.n_swa, c.n_swa)
                } else {
                    (0, 0, ds.cap, 0)
                };
                be.ink_attn_prefill(
                    p.q, p.r, p.sink, p.og, ds.k.addr(), ds.v.addr(), kc_new, vc_new, l.rel_bias.addr(), p.att,
                    pos0, nt, nh, nkv, hd, nr, c.rel_extent, ring, win,
                )?;
            } else if !ml.swa && self.kvrt.as_ref().is_some() {
                // Paged KV: stream this layer's attended non-resident pages + upload its page table just before its
                // store + attention (Step B3). The ping-pong banks are safe: a bank's next writer is two layers back,
                // and its stream-in is queued after this layer's attention is submitted. Full attention attends every
                // cell so far, so one representative cell per page is enough — pages are what stream, and the table is
                // per-page. The clip/scale/quantize match the contiguous ink_clip_n/ink_clip_n_v below (log_alpha 0,
                // as there), so the stored rows + the attention output are the same; only the addressing (pool via
                // the page table) differs.
                let pl = self.paged_layer_of(c, il).unwrap();
                let rt = self.kvrt.as_ref().unwrap();
                let (pool_k, pool_v) = (rt.pool.layout.pool_k_base[pl], rt.pool.layout.pool_v_base[pl]);
                let (ring_k, ring_v) = (rt.pool.layout.ring_k_base[pl], rt.pool.layout.ring_v_base[pl]);
                let page_size = rt.pool.layout.page_size;
                let n_kv = pos0 + nt;
                let attended: Vec<usize> = (0..n_kv.div_ceil(page_size)).map(|p| p * page_size).collect();
                let table = rt.layer_table(be, pl, &attended, n_kv)?;
                be.put(&table, &self.ptables[pl], 0)?;
                let table = self.ptables[pl].addr();
                be.ink_clip_paged(p.k2, 0, hd, nkv, nt, c.qk_clip, 0.0, 1.0, pool_k, table, pos0, 0.0, 1.0, 0, page_size)?;
                be.ink_clip_paged(p.v2, 0, hd, nkv, nt, 0.0, c.eps, 1.0, pool_v, table, pos0, 0.0, 1.0, 1, page_size)?;
                be.ink_attn_prefill_paged(p.q, p.r, p.sink, p.og, pool_k, pool_v, ring_k, ring_v, table, l.rel_bias.addr(), p.att,
                    pos0, nt, nh, nkv, hd, nr, c.rel_extent, page_size)?;

            } else {
                let (kd, vd, at0, kvr) = if ml.swa {
                    (pf.kc_tmp.addr(), pf.vc_tmp.addr(), 0, nt)
                } else {
                    (ds.k.addr(), ds.v.addr(), pos0, ds.cap)
                };
                be.batch(&mut || {
                    be.ink_clip_n(p.q, l.q_clip.addr(), hd, nh, nt, c.qk_clip, 0.0, 1.0, 0, 0, 1, pos0, log_alpha, c.log_floor)?;
                    be.ink_clip_n(p.r, l.rel_clip.addr(), nr, nh, nt, c.rel_clip, 0.0, 1.0, 0, 0, 1, pos0, log_alpha, c.log_floor)?;
                    be.ink_clip_n(p.k2, 0, hd, nkv, nt, c.qk_clip, 0.0, 1.0, kd, at0, kvr, 0, 0.0, 1.0)?;
                    be.ink_clip_n_v(p.v2, 0, hd, nkv, nt, 0.0, c.eps, 1.0, vd, at0, kvr, 0, 0.0, 1.0)
                })?;
                let (kc_new, vc_new, ring, win) = if ml.swa {
                    (kd, vd, c.n_swa, c.n_swa)
                } else {
                    (0, 0, ds.cap, 0)
                };
                be.ink_attn_prefill(p.q, p.r, p.sink, p.og, ds.k.addr(), ds.v.addr(), kc_new, vc_new, l.rel_bias.addr(), p.att,
                    pos0, nt, nh, nkv, hd, nr, c.rel_extent, ring, win)?;
                if ml.swa {
                    let keep = nt.min(c.n_swa);
                    let src0 = nt - keep;
                    let dst0 = (pos0 + src0) % c.n_swa;
                    let first = keep.min(c.n_swa - dst0);
                    be.batch(&mut || {
                        be.dtod(&pf.kc_tmp, src0 * rk, &ds.k, dst0 * rk, first * rk)?;
                        be.dtod(&pf.vc_tmp, src0 * rv, &ds.v, dst0 * rv, first * rv)?;
                        if first < keep {
                            be.dtod(&pf.kc_tmp, (src0 + first) * rk, &ds.k, 0, (keep - first) * rk)?;
                            be.dtod(&pf.vc_tmp, (src0 + first) * rv, &ds.v, 0, (keep - first) * rv)?;
                        }
                        Ok(())
                    })?;
                }
            }
            Self::proj_n(be, w(&ml.wo), small, nt, p.att, 0, p.proj, 0)?;
            if verify_mode {
                be.dtod(&pf.buf, (p.proj - buf_o) as usize, &pf.conv_log, log_base + 4 * VERIFY_MAX * 2 * kw, 4 * nt * n)?;
            }
            be.ink_conv_batch(p.proj, l.convs[2].addr(), 0, hist(2), *x_a, n, nc, hd, nt)?;
            if ip % c.block_size == 0 {
                be.dtod(&pf.buf, (*cur_a - buf_o) as usize, &pf.buf, (p.blocks - buf_o) as usize + 4 * (*nb) * nt * n, 4 * nt * n)?;
                *nb += 1;
            } else {
                be.add(*x_a, *cur_a, nt * n)?;
            }
            if let Some(fe) = &l.full_exps {
                let use_gemm = (!small || fe.part != 0) && fe.gu_cols % 64 == 0 && fe.dn_cols % 64 == 0;
                if !msgs {
                    let ffn_xq = if use_gemm || fe.gu_ty.float_x() { 0 } else { p.xh };
                    be.ink_mix_norm_q(p.blocks, *nb, *x_a, l.ffn_query.addr(), l.ffn_norm.addr(), p.hn, ffn_xq, n, nt, 1, 1, 1, 0, c.eps)?;
                } else {
                    be.ink_mix_n(p.blocks, *nb, *x_a, l.ffn_query.addr(), 1, p.h, n, nt)?;
                    let at = |b: &Buf, cols: usize| b.addr() + 2 * (3 * rank * cols) as u64;
                    be.ink_ctrl_n(at(&lp.down, 2 * n), at(&lp.gain, n), at(&lp.forget, n), p.h, 1, p.msg + f(3 * nt * n), p.gate, p.h2, n, rank, 1, nt)?;
                    if use_gemm || fe.gu_ty.float_x() {
                        be.rms_norm(p.h2, n, l.ffn_norm.addr(), p.hn, n, n, nt, c.eps)?;
                    } else {
                        be.rms_norm_q(p.h2, n, l.ffn_norm.addr(), p.hn, n, n, nt, c.eps, p.xh, 0)?;
                    }
                }
                m.lap(0, t_prep);
                let t_gpu = std::time::Instant::now();
                if fe.part == 0 {
                    Self::pf_ffn_core(be, m, ip, fe, pf, nt, small, use_gemm)?;
                } else {
                    // Experts on GPU 1: the normed rows cross over, the experts run there, the sum comes back.
                    let r = self.rem.as_ref().ok_or_else(|| anyhow::anyhow!("experts on GPU 1 without a scratch there"))?;
                    let pf1 = r.pf.as_ref().ok_or_else(|| anyhow::anyhow!("no prefill scratch on GPU 1"))?;
                    let be1 = &*d.parts[r.part].be;
                    let (o0, o1) = (buf_o, pf1.buf.addr());
                    let hn: Vec<f32> = be.get(&pf.buf, ((p.hn - o0) / 4) as usize, nt * n)?;
                    be1.put(&hn, &pf1.buf, ((pf1.p.hn - o1) / 4) as usize)?;
                    if !use_gemm && !fe.gu_ty.float_x() {
                        let xw = (n + n.div_ceil(32) * 4).div_ceil(16) * 4;
                        let xh: Vec<f32> = be.get(&pf.buf, ((p.xh - o0) / 4) as usize, nt * xw)?;
                        be1.put(&xh, &pf1.buf, ((pf1.p.xh - o1) / 4) as usize)?;
                    }
                    Self::pf_ffn_core(be1, m, ip, fe, pf1, nt, small, use_gemm)?;
                    let acc: Vec<f32> = be1.get(&pf1.acc_buf, 0, nt * n)?;
                    be.put(&acc, &pf.acc_buf, 0)?;
                }
                if verify_mode {
                    be.dtod(&pf.acc_buf, 0, &pf.conv_log, log_base + 4 * VERIFY_MAX * (2 * kw + n), 4 * nt * n)?;
                }
                be.ink_conv_batch(pf.acc_buf.addr(), l.convs[3].addr(), 0, hist(3), p.acc2, n, nc, hd, nt)?;
                be.add(*x_a, p.acc2, nt * n)?;
                m.lap(5, t_gpu);
                true
            } else if self.pool.as_ref().is_some_and(|q| q.has_room(ip)) {
                be.ink_mix_n(p.blocks, *nb, *x_a, l.ffn_query.addr(), 1, p.h, n, nt)?;
                let mut h = p.h;
                if msgs {
                    let at = |b: &Buf, cols: usize| b.addr() + 2 * (3 * rank * cols) as u64;
                    be.ink_ctrl_n(at(&lp.down, 2 * n), at(&lp.gain, n), at(&lp.forget, n), h, 1, p.msg + f(3 * nt * n), p.gate, p.h2, n, rank, 1, nt)?;
                    h = p.h2;
                }
                m.lap(0, t_prep);
                let t_gpu = std::time::Instant::now();
                let on = self.prefill_ffn_pool(be, m, ip, nt, small, h)?;
                if on {
                    if verify_mode {
                        be.dtod(&pf.acc_buf, 0, &pf.conv_log, log_base + 4 * VERIFY_MAX * (2 * kw + n), 4 * nt * n)?;
                    }
                    be.ink_conv_batch(pf.acc_buf.addr(), l.convs[3].addr(), 0, hist(3), p.acc2, n, nc, hd, nt)?;
                    be.add(*x_a, p.acc2, nt * n)?;
                    m.lap(5, t_gpu);
                }
                on
            } else {
                if !msgs {
                    be.ink_mix_norm_q(p.blocks, *nb, *x_a, l.ffn_query.addr(), l.ffn_norm.addr(), p.hn, 0, n, nt, 1, 1, 1, 0, c.eps)?;
                } else {
                    be.ink_mix_n(p.blocks, *nb, *x_a, l.ffn_query.addr(), 1, p.h, n, nt)?;
                    let at = |b: &Buf, cols: usize| b.addr() + 2 * (3 * rank * cols) as u64;
                    be.ink_ctrl_n(at(&lp.down, 2 * n), at(&lp.gain, n), at(&lp.forget, n), p.h, 1, p.msg + f(3 * nt * n), p.gate, p.h2, n, rank, 1, nt)?;
                    be.rms_norm(p.h2, n, l.ffn_norm.addr(), p.hn, n, n, nt, c.eps)?;
                }
                m.lap(0, t_prep);
                false
            }
        };
        if !has_full_exps {
            let hn_flat: Vec<f32> = {
                let d = dev::get().unwrap().lock().unwrap();
                d.parts[0].be.get(&pf.buf, ((p.hn - buf_o) / 4) as usize, nt * n)?
            };
            let hn_rows: Vec<Vec<f32>> = hn_flat.chunks_exact(n).map(|r| r.to_vec()).collect();
            let ys = m.ffn_batch(ip, &hn_rows);
            let y_flat: Vec<f32> = ys.into_iter().flatten().collect();
            let d = dev::get().unwrap().lock().unwrap();
            let be = &*d.parts[0].be;
            be.put(&y_flat, &pf.acc_buf, 0)?;
            if verify_mode {
                be.dtod(&pf.acc_buf, 0, &pf.conv_log, log_base + 4 * VERIFY_MAX * (2 * kw + n), 4 * nt * n)?;
            }
            be.ink_conv_batch(pf.acc_buf.addr(), l.convs[3].addr(), 0, hist(3), p.acc2, n, nc, hd, nt)?;
            be.add(*x_a, p.acc2, nt * n)?;
        }
        std::mem::swap(cur_a, x_a);
        Ok(())
    }

    /// The routed experts of a prompt chunk on the GPU `be` runs on: from the normed rows in `pf.p.hn` (and, below the
    /// GEMM size, their quantized copy in `pf.p.xh`) to the weighted sum in `pf.acc_buf`.
    #[allow(clippy::too_many_arguments)]
    fn pf_ffn_core(be: &dyn Backend, m: &Inkling2Model, ip: usize, fe: &FullExps, pf: &PrefillScratch, nt: usize, small: bool, use_gemm: bool) -> Result<()> {
        let (c, ml) = (&m.cfg, &m.layers[ip]);
        let (n, nf, k) = (c.n_embd, c.n_ff_exp, c.n_used);
        let (p, buf_o) = (pf.p, pf.buf.addr());
        Self::proj_n(be, &fe.gate_inp, small, nt, p.hn, 0, p.rlogits, 0)?;
        let gu_sc = fe.gu_scale.as_ref().map_or(0, |b| b.addr());
        let dn_sc = fe.dn_scale.as_ref().map_or(0, |b| b.addr());
        let gsc_out = if gu_sc != 0 { p.gsc } else { 0 };
        be.ink_route(p.rlogits, fe.bias.addr(), p.ids, p.wts, gu_sc, dn_sc, gsc_out, c.n_expert, k, c.exp_scale, nt)?;
        if !use_gemm {
            // Process up to 16 tokens per moe_gemv batch so zero host sync is needed (exact decode speed for nt <= 16).
            for tok0 in (0..nt).step_by(16) {
                let bt = (nt - tok0).min(16);
                let np = bt * k;
                let xh_tok_floats = (n + n.div_ceil(32) * 4).div_ceil(16) * 4;
                let ids_a = p.ids + (4 * tok0 * k) as u64;
                let wts_a = p.wts + f(tok0 * k);
                let gsc_a = if gu_sc != 0 { p.gsc + f(tok0 * k) } else { 0 };
                let hn_a = p.hn + f(tok0 * n);
                let xh_a = p.xh + f(tok0 * xh_tok_floats);
                let y_a = p.y;
                let d_a = p.d;
                let acc_a = pf.acc_buf.addr() + f(tok0 * n);
                be.moe_gemv(fe.gu_ty, fe.gu_rows, fe.gu_cols, fe.gu.addr(), fe.gu_stride, ids_a, np, hn_a, n, k, y_a, None, xh_a)?;
                if situ_needs_float(be, fe.dn_ty) || nf % 32 != 0 {
                    be.situ(y_a, nf, np, gsc_a, c.situ_beta, c.situ_linear_beta)?;
                    be.moe_gemv(fe.dn_ty, fe.dn_rows, fe.dn_cols, fe.dn.addr(), fe.dn_stride, ids_a, np, y_a, 2 * nf, 1, d_a, None, 0)?;
                } else {
                    be.situ_q(y_a, nf, np, gsc_a, c.situ_beta, c.situ_linear_beta, p.xq)?;
                    be.moe_gemv(fe.dn_ty, fe.dn_rows, fe.dn_cols, fe.dn.addr(), fe.dn_stride, ids_a, np, y_a, 2 * nf, 1, d_a, None, p.xq)?;
                }
                be.ink_ffn_sum_n(acc_a, d_a, wts_a, k, n, bt, 0)?;
            }
        } else {
            use crate::backend::GEMM_BM;
            let ids: Vec<i32> = be.get(&pf.buf, ((p.ids - buf_o) / 4) as usize, nt * k)?;
            let mut by_e: Vec<Vec<(usize, usize)>> = vec![vec![]; c.n_expert];
            for (t, row) in ids.chunks_exact(k).enumerate() {
                for (j, &e) in row.iter().enumerate() { by_e[e as usize].push((t, j)); }
            }
            let np = nt * k;
            let mut tiles_gu: Vec<u64> = Vec::with_capacity(2 * (c.n_expert + np / GEMM_BM));
            let mut tiles_dn: Vec<u64> = Vec::with_capacity(2 * (c.n_expert + np / GEMM_BM));
            let mut xrow: Vec<i32> = Vec::with_capacity(np);
            let mut inv: Vec<i32> = vec![0i32; nt * k];
            let mut gsc_rows: Vec<f32> = if ml.gu_scale.is_empty() { Vec::new() } else { Vec::with_capacity(np) };
            let mut m0 = 0usize;
            for e in 0..c.n_expert {
                if by_e[e].is_empty() { continue; }
                let wg = fe.gu.addr() + (e * fe.gu_stride) as u64;
                let wd = fe.dn.addr() + (e * fe.dn_stride) as u64;
                for at in (0..by_e[e].len()).step_by(GEMM_BM) {
                    let cnt = GEMM_BM.min(by_e[e].len() - at) as u64;
                    tiles_gu.extend([wg, (m0 + at) as u64 | (cnt << 32)]);
                    tiles_dn.extend([wd, (m0 + at) as u64 | (cnt << 32)]);
                }
                for &(t, j) in &by_e[e] {
                    inv[t * k + j] = xrow.len() as i32;
                    xrow.push(t as i32);
                    if !ml.gu_scale.is_empty() { gsc_rows.push(ml.gu_scale[e]); }
                }
                m0 += by_e[e].len();
            }
            let n_tiles = tiles_gu.len() / 2;
            let dn_off = 8 * tiles_gu.len();
            let xr_off = dn_off + 8 * tiles_dn.len();
            let inv_off = xr_off + 4 * np;
            ensure!(inv_off + 4 * nt * k <= pf.meta.len(), "prefill meta overflow");
            be.put(&tiles_gu, &pf.meta, 0)?;
            be.put(&tiles_dn, &pf.meta, dn_off / 8)?;
            be.put(&xrow, &pf.meta, xr_off / 4)?;
            be.put(&inv, &pf.meta, inv_off / 4)?;
            let gsc_a = if !gsc_rows.is_empty() {
                be.put(&gsc_rows, &pf.buf, ((p.gsc - buf_o) / 4) as usize)?;
                p.gsc
            } else {
                0
            };
            let ma = pf.meta.addr();
            be.gemm(fe.gu_ty, fe.gu_rows, fe.gu_cols, ma, n_tiles, p.hn, n, nt, ma + xr_off as u64, p.y, 2 * nf, 0)?;
            be.situ(p.y, nf, np, gsc_a, c.situ_beta, c.situ_linear_beta)?;
            be.gemm(fe.dn_ty, fe.dn_rows, fe.dn_cols, ma + dn_off as u64, n_tiles, p.y, 2 * nf, np, 0, p.d, n, 0)?;
            be.memset(&pf.acc_buf)?;
            be.moe_combine_seq(pf.acc_buf.addr(), p.d, p.wts, ma + inv_off as u64, k, 0, 0, n, nt)?;
        }
        Ok(())
    }

    /// The routed experts of a prompt chunk in a pool layer: the pool's slots, and the chunk's other experts copied
    /// into the staging slots in rounds of `pool::STAGE`, with a wait before each refill. The experts run in the
    /// order of their rounds, so a round's rows are one block. False: a small batch with more misses than staging
    /// slots, left to the host path (`p.hn` holds the normed input).
    fn prefill_ffn_pool(&self, be: &dyn Backend, m: &Inkling2Model, ip: usize, nt: usize, small: bool, h: u64) -> Result<bool> {
        use super::pool::STAGE;
        let (c, ml, l) = (&m.cfg, &m.layers[ip], &self.layers[ip]);
        let pool = self.pool.as_ref().unwrap();
        let pl = pool.layer(ip).unwrap();
        let pf = self.pf.as_ref().unwrap();
        let (p, buf_o) = (pf.p, pf.buf.addr());
        let (n, nf, k) = (c.n_embd, c.n_ff_exp, c.n_used);
        let ((gt, gr, gc), (dt, dr, dc)) = (pl.gu, pl.dn);
        let (base, stride) = pool.base(pl);
        let (dn_base, st0) = (base + pl.dn_off as u64, pool.stage(pl));
        let use_gemm = !small && gc % 64 == 0 && dc % 64 == 0;
        if use_gemm || gt.float_x() {
            be.rms_norm(h, n, l.ffn_norm.addr(), p.hn, n, n, nt, c.eps)?;
        } else {
            be.rms_norm_q(h, n, l.ffn_norm.addr(), p.hn, n, n, nt, c.eps, p.xh, 0)?;
        }
        Self::proj_n(be, &pl.gate_inp, small, nt, p.hn, 0, p.rlogits, 0)?;
        let gu_sc = pl.gu_scale.as_ref().map_or(0, |b| b.addr());
        let dn_sc = pl.dn_scale.as_ref().map_or(0, |b| b.addr());
        be.ink_route(p.rlogits, pl.bias.addr(), p.ids, p.wts, gu_sc, dn_sc, if gu_sc != 0 { p.gsc } else { 0 }, c.n_expert, k, c.exp_scale, nt)?;
        let ids: Vec<i32> = be.get(&pf.buf, ((p.ids - buf_o) / 4) as usize, nt * k)?;
        let mut by_e: Vec<Vec<(usize, usize)>> = vec![vec![]; c.n_expert];
        for (t, row) in ids.chunks_exact(k).enumerate() {
            for (j, &e) in row.iter().enumerate() { by_e[e as usize].push((t, j)); }
        }
        let mut slot = vec![-1i32; c.n_expert];
        let (mut resident, mut missing) = (vec![], vec![]);
        for e in (0..c.n_expert).filter(|&e| !by_e[e].is_empty()) {
            slot[e] = pool.slot(ip, e);
            if slot[e] >= 0 { resident.push(e) } else { missing.push(e) }
        }
        // Staging copies go on the copy queue (`Backend::htod_side`) into `st0 + first..`, and return its mark. The
        // copy queue first waits for the kernels queued so far, which may still read those slots (an earlier round or
        // layer run).
        // `early`: the copy queue waits for the point the kernel queue had reached when the routing came back, not for
        // the kernels queued since (the resident experts' GEMMs, which do not read the staging slots): the first two
        // rounds then copy while those run instead of after them.
        // Only the gemm path with misses stages anything, so only then is the mark taken.
        let early_mark = if use_gemm && !missing.is_empty() { be.main_mark()? } else { 0 };
        let stage = |round: &[usize], first: usize, slot: &mut [i32], early: bool| -> Result<usize> {
            be.side_waits(if early { early_mark } else { be.main_mark()? })?;
            for (j, &e) in round.iter().enumerate() {
                pool.upload_on(be, ip, e, st0 + first + j, true)?;
                slot[e] = (st0 + first + j) as i32;
            }
            be.side_mark()
        };
        if !use_gemm {
            if missing.len() > STAGE { return Ok(false); }
            if !missing.is_empty() { let m = stage(&missing, 0, &mut slot, false)?; be.main_waits(m)?; }
            let sids: Vec<i32> = ids.iter().map(|&e| slot[e as usize]).collect();
            be.put(&sids, &pf.buf, ((p.ids - buf_o) / 4) as usize)?;
            let xh_tok_floats = (n + n.div_ceil(32) * 4).div_ceil(16) * 4;
            for tok0 in (0..nt).step_by(16) {
                let (bt, ids_a) = ((nt - tok0).min(16), p.ids + (4 * tok0 * k) as u64);
                let np = bt * k;
                let gsc_a = if gu_sc != 0 { p.gsc + f(tok0 * k) } else { 0 };
                let (hn_a, xh_a, acc_a) = (p.hn + f(tok0 * n), p.xh + f(tok0 * xh_tok_floats), pf.acc_buf.addr() + f(tok0 * n));
                be.moe_gemv(gt, gr, gc, base, stride, ids_a, np, hn_a, n, k, p.y, None, xh_a)?;
                if situ_needs_float(be, dt) || nf % 32 != 0 {
                    be.situ(p.y, nf, np, gsc_a, c.situ_beta, c.situ_linear_beta)?;
                    be.moe_gemv(dt, dr, dc, dn_base, stride, ids_a, np, p.y, 2 * nf, 1, p.d, None, 0)?;
                } else {
                    be.situ_q(p.y, nf, np, gsc_a, c.situ_beta, c.situ_linear_beta, p.xq)?;
                    be.moe_gemv(dt, dr, dc, dn_base, stride, ids_a, np, p.y, 2 * nf, 1, p.d, None, p.xq)?;
                }
                be.ink_ffn_sum_n(acc_a, p.d, p.wts + f(tok0 * k), k, n, bt, 0)?;
            }
            return Ok(true);
        }
        use crate::backend::GEMM_BM;
        // Groups: the residents, then one per round of misses. The rounds alternate between the two halves of the
        // staging slots: while the kernels run on one half, the copy queue fills the other, and the residents run
        // while the first two rounds copy in.
        const HALF: usize = STAGE / 2;
        let mut groups: Vec<Vec<usize>> = vec![resident];
        groups.extend(missing.chunks(HALF).map(|r| r.to_vec()));
        let rounds = groups.len() - 1;
        let mut ready = vec![0usize; rounds];
        let np = nt * k;
        let (mut xrow, mut inv, mut gsc_rows) = (Vec::with_capacity(np), vec![0i32; np], Vec::with_capacity(np));
        let mut rows = vec![(0usize, 0usize); c.n_expert];
        for &e in groups.iter().flatten() {
            rows[e] = (xrow.len(), by_e[e].len());
            for &(t, j) in &by_e[e] {
                inv[t * k + j] = xrow.len() as i32;
                xrow.push(t as i32);
                if !ml.gu_scale.is_empty() { gsc_rows.push(ml.gu_scale[e]); }
            }
        }
        let max_tiles = (0..c.n_expert).map(|e| by_e[e].len().div_ceil(GEMM_BM)).sum::<usize>();
        let dn_off = 16 * max_tiles;
        let xr_off = 2 * dn_off;
        let inv_off = xr_off + 4 * np;
        ensure!(inv_off + 4 * np <= pf.meta.len(), "prefill meta overflow");
        be.put(&xrow, &pf.meta, xr_off / 4)?;
        be.put(&inv, &pf.meta, inv_off / 4)?;
        let gsc_a = if !gsc_rows.is_empty() { be.put(&gsc_rows, &pf.buf, ((p.gsc - buf_o) / 4) as usize)?; p.gsc } else { 0 };
        let ma = pf.meta.addr();
        for (gi, g) in groups.iter().enumerate() {
            // The first two rounds are staged once the residents' kernels are queued: the host's part of a copy (into
            // the pinned ring) then runs while the card works.
            if gi == 1 { for i in 0..rounds.min(2) { ready[i] = stage(&groups[1 + i], (i % 2) * HALF, &mut slot, true)?; } }
            if gi > 0 { be.main_waits(ready[gi - 1])?; }
            let (mut tg, mut td) = (vec![], vec![]);
            for &e in g {
                let (m0, cnt) = rows[e];
                let at = slot[e] as u64 * stride as u64;
                for a in (0..cnt).step_by(GEMM_BM) {
                    let tag = (m0 + a) as u64 | ((GEMM_BM.min(cnt - a) as u64) << 32);
                    tg.extend([base + at, tag]);
                    td.extend([dn_base + at, tag]);
                }
            }
            if tg.is_empty() { continue; }
            be.put(&tg, &pf.meta, 0)?;
            be.put(&td, &pf.meta, dn_off / 8)?;
            let (r0, r1) = (rows[g[0]].0, g.iter().map(|&e| rows[e].0 + rows[e].1).max().unwrap());
            be.gemm(gt, gr, gc, ma, tg.len() / 2, p.hn, n, nt, ma + xr_off as u64, p.y, 2 * nf, 0)?;
            be.situ(p.y + f(r0 * 2 * nf), nf, r1 - r0, if gsc_a != 0 { gsc_a + f(r0) } else { 0 }, c.situ_beta, c.situ_linear_beta)?;
            be.gemm(dt, dr, dc, ma + dn_off as u64, td.len() / 2, p.y, 2 * nf, np, 0, p.d, n, 0)?;
            // Round r + 2 takes this round's half once the kernels above are done with it (`stage` waits for them).
            if gi > 0 && gi + 1 < rounds { ready[gi + 1] = stage(&groups[gi + 2], ((gi - 1) % 2) * HALF, &mut slot, false)?; }
        }
        be.memset(&pf.acc_buf)?;
        be.moe_combine_seq(pf.acc_buf.addr(), p.d, p.wts, ma + inv_off as u64, k, 0, 0, n, nt)?;
        Ok(true)
    }

    fn layer_attn(&self, be: &dyn Backend, d: &dev::Dev, m: &Inkling2Model, il: usize, ip: usize, msgs: bool, pos: usize, graph: bool, nb: &mut usize) -> Result<()> {
        let (c, ml, l, ds, s, rank) = (&m.cfg, &m.layers[ip], &self.layers[ip], &self.slots[il], self.s, self.rank);
        let (n, hd, nh, nkv, nr, nc) = (c.n_embd, c.head_dim, c.n_head, c.n_head_kv, c.n_rel, c.n_conv);
        let (kw, o) = (nkv * hd, self.scr.addr());
        let lp = &self.loops[ip.clamp(c.loop_start, c.loop_end - 1) - c.loop_start];
        let hist = |j: usize| ds.hist.addr() + f(hists(c).0[j]);
        let w = |x: &Mat| d.tensor(x.gpu.unwrap());
        let (mut ins, mut n_in) = (s.cur, 1);
        if let Some(q) = &l.res_query {
            (ins, n_in) = (s.ins, q.len() / (4 * n));
            be.ink_mix(s.blocks, *nb, s.cur, q.addr(), n_in, ins, n)?;
        }
        if msgs {
            be.ink_ctrl(lp.down.addr(), lp.gain.addr(), lp.forget.addr(), ins, n_in, s.msg, s.gate, s.ins2, n, rank, 3)?;
            (ins, n_in) = (s.ins2, 3);
        }
        let n_w = l.norms.len() / (4 * n);
        let n_n = n_in.max(n_w);
        let xq_step = ((n + n.div_ceil(32) * 4).div_ceil(16) * 16) as u64;
        let norm_xq = |j: usize| s.nrm_xq + j.min(n_n - 1) as u64 * xq_step;
        if n_n == 1 {
            be.rms_norm_q(ins, n, l.norms.addr(), s.nrm, n, n, 1, c.eps, norm_xq(0), 0)?;
        } else {
            be.batch(&mut || {
                for j in 0..n_n {
                    be.rms_norm_q(ins + f(j.min(n_in - 1) * n), n, l.norms.addr() + f(j.min(n_w - 1) * n), s.nrm + f(j * n), n, n, 1, c.eps, norm_xq(j), 0)?;
                }
                Ok(())
            })?;
        }
        let inp = |j: usize| s.nrm + f(j.min(n_n - 1) * n);
        be.batch(&mut || {
            be.gemvq2(w(&ml.wq), w(&ml.gate), inp(0), n, norm_xq(0), s.q, s.og, 1)?;
            be.gemvq(w(&ml.rel), inp(0), n, norm_xq(0), s.r, ml.rel.rows, 1)?;
            be.gemvq(w(&ml.sink), inp(0), n, norm_xq(0), s.sink, ml.sink.rows, 1)?;
            if n_n == 1 {
                be.gemvq2(w(&ml.wk), w(&ml.wv), inp(0), n, norm_xq(0), s.k, s.v, 1)?;
            } else {
                be.gemvq(w(&ml.wk), inp(1), n, norm_xq(1), s.k, ml.wk.rows, 1)?;
                be.gemvq(w(&ml.wv), inp(2), n, norm_xq(2), s.v, ml.wv.rows, 1)?;
            }
            if let Some([kp, vp]) = &ml.conv_proj {
                be.gemvq(w(kp), inp(1), n, norm_xq(1), s.kp, kp.rows, 1)?;
                be.gemvq(w(vp), inp(2), n, norm_xq(2), s.vp, vp.rows, 1)?;
            }
            Ok(())
        })?;
        let taps = if ml.conv_proj.is_some() { [s.kp, s.vp] } else { [0, 0] };
        be.batch(&mut || {
            be.ink_conv(s.k, l.convs[0].addr(), taps[0], hist(0), s.k, kw, nc, hd)?;
            be.ink_conv(s.v, l.convs[1].addr(), taps[1], hist(1), s.v, kw, nc, hd)
        })?;
        // Log-scaled positions sharpen the full-attention layers in a long context.
        let log_alpha = if ml.swa { 0.0 } else { c.log_alpha };
        let ring = ds.cap;
        if graph {
            let max_rows = ((pos / 64 + 1) * 64).min(ring);
            be.batch(&mut || {
                be.ink_clip_pos(s.q, l.q_clip.addr(), hd, nh, 1, c.qk_clip, 0.0, 1.0, 0, 1, s.pos, log_alpha, c.log_floor)?;
                be.ink_clip_pos(s.k, 0, hd, nkv, 1, c.qk_clip, 0.0, 1.0, ds.k.addr(), ring, s.pos, 0.0, 1.0)?;
                be.ink_clip_pos_v(s.v, 0, hd, nkv, 1, 0.0, c.eps, 1.0, ds.v.addr(), ring, s.pos, 0.0, 1.0)?;
                be.ink_clip_pos(s.r, l.rel_clip.addr(), nr, nh, 1, c.rel_clip, 0.0, 1.0, 0, 1, s.pos, log_alpha, c.log_floor)
            })?;
            be.ink_attn_pos(s.q, s.r, s.sink, s.og, ds.k.addr(), ds.v.addr(), l.rel_bias.addr(), self.sc_buf.addr(), s.att, max_rows, ring, s.pos, nh, nkv, hd, nr, c.rel_extent)?;
        } else if !ml.swa && self.kvrt.as_ref().is_some() {
            // Paged KV decode: stream this layer's attended non-resident pages + upload its page table just before
            // its store + attention (Step B4), out of the captured graphs (the caller runs the paged layers one by
            // one). The ping-pong banks are safe: a bank's next writer is two layers back, and its stream-in is
            // queued after this layer's attention is submitted. Full attention attends every cell so far, so one
            // representative cell per page is enough — pages are what stream, and the table is per-page. The
            // clip/scale/quantize match the contiguous ink_clip_n/ink_clip_n_v below; ink_attn_paged merges the
            // partialls with the gate into out.
            let pl = self.paged_layer_of(c, il).unwrap();
            let rt = self.kvrt.as_ref().unwrap();
            let (pool_k, pool_v) = (rt.pool.layout.pool_k_base[pl], rt.pool.layout.pool_v_base[pl]);
            let (ring_k, ring_v) = (rt.pool.layout.ring_k_base[pl], rt.pool.layout.ring_v_base[pl]);
            let page_size = rt.pool.layout.page_size;
            let n_kv = pos + 1;
            let attended: Vec<usize> = (0..n_kv.div_ceil(page_size)).map(|p| p * page_size).collect();
            let table = rt.layer_table(be, pl, &attended, n_kv)?;
            be.put(&table, &self.ptables[pl], 0)?;
            let table = self.ptables[pl].addr();
            let (k_row, v_row) = (rt.pool.layout.k_row, rt.pool.layout.v_row);
            let rows = pos + 1;
            be.batch(&mut || {
                be.ink_clip_n(s.q, l.q_clip.addr(), hd, nh, 1, c.qk_clip, 0.0, 1.0, 0, 0, 1, pos, log_alpha, c.log_floor)?;
                be.ink_clip_paged(s.k, 0, hd, nkv, 1, c.qk_clip, 0.0, 1.0, pool_k, table, pos, 0.0, 1.0, 0, page_size)?;
                be.ink_clip_paged(s.v, 0, hd, nkv, 1, 0.0, c.eps, 1.0, pool_v, table, pos, 0.0, 1.0, 1, page_size)?;
                be.ink_clip_n(s.r, l.rel_clip.addr(), nr, nh, 1, c.rel_clip, 0.0, 1.0, 0, 0, 1, pos, log_alpha, c.log_floor)
            })?;
            be.ink_attn_paged(s.q, s.r, s.sink, s.og, pool_k, pool_v, ring_k, ring_v, table, l.rel_bias.addr(), self.sc_buf.addr(), s.att,
                rows, pos, nh, nkv, hd, nr, c.rel_extent, page_size, k_row, v_row)?;
        } else {
            let (rows, at) = if ml.swa { ((pos + 1).min(c.n_swa), pos % c.n_swa) } else { (pos + 1, pos) };
            be.batch(&mut || {
                be.ink_clip_n(s.q, l.q_clip.addr(), hd, nh, 1, c.qk_clip, 0.0, 1.0, 0, 0, 1, pos, log_alpha, c.log_floor)?;
                be.ink_clip_n(s.k, 0, hd, nkv, 1, c.qk_clip, 0.0, 1.0, ds.k.addr(), at, ring, 0, 0.0, 1.0)?;
                be.ink_clip_n_v(s.v, 0, hd, nkv, 1, 0.0, c.eps, 1.0, ds.v.addr(), at, ring, 0, 0.0, 1.0)?;
                be.ink_clip_n(s.r, l.rel_clip.addr(), nr, nh, 1, c.rel_clip, 0.0, 1.0, 0, 0, 1, pos, log_alpha, c.log_floor)
            })?;
            be.ink_attn(s.q, s.r, s.sink, s.og, ds.k.addr(), ds.v.addr(), l.rel_bias.addr(), self.sc_buf.addr(), s.att, rows, at, nh, nkv, hd, nr, c.rel_extent)?;
        }
        be.gemv(w(&ml.wo), s.att, s.proj)?;
        be.ink_conv(s.proj, l.convs[2].addr(), 0, hist(2), s.x, n, nc, hd)?;
        // The first layer of each block starts a new residual stream; the earlier one joins the mixed blocks.
        if ip % c.block_size == 0 {
            be.dtod(&self.scr, (s.cur - o) as usize, &self.scr, (s.blocks - o) as usize + 4 * *nb * n, 4 * n)?;
            *nb += 1;
        } else {
            be.add(s.x, s.cur, n)?;
        }
        be.ink_mix(s.blocks, *nb, s.x, l.ffn_query.addr(), 1, s.h, n)?;
        let mut h = s.h;
        if msgs {
            let at = |b: &Buf, cols: usize| b.addr() + 2 * (3 * rank * cols) as u64;
            be.ink_ctrl(at(&lp.down, 2 * n), at(&lp.gain, n), at(&lp.forget, n), h, 1, s.msg + f(3 * n), s.gate, s.h2, n, rank, 1)?;
            h = s.h2;
        }
        be.rms_norm_q(h, n, l.ffn_norm.addr(), s.hn, n, n, 1, c.eps, s.xh, 0)
    }

    /// The routed experts of one token on the GPU `be` runs on, from the normed input in `s.hn` (and its quantized
    /// copy `s.xh`) to the weighted sum in `s.acc`. All of it stays on that device.
    fn ffn_core(be: &dyn Backend, c: &Inkling2Config, s: Scratch, fe: &FullExps) -> Result<()> {
        let (n, nf, k) = (c.n_embd, c.n_ff_exp, c.n_used);
        be.gemv(&fe.gate_inp, s.hn, s.rlogits)?;
        let gu_sc = fe.gu_scale.as_ref().map_or(0, |b| b.addr());
        let dn_sc = fe.dn_scale.as_ref().map_or(0, |b| b.addr());
        let gsc_a = if gu_sc != 0 { s.ids + f(2 * k) } else { 0 };
        be.ink_route(s.rlogits, fe.bias.addr(), s.ids, s.wc, gu_sc, dn_sc, gsc_a, c.n_expert, k, c.exp_scale, 1)?;
        be.moe_gemv(fe.gu_ty, fe.gu_rows, fe.gu_cols, fe.gu.addr(), fe.gu_stride, s.ids, k, s.hn, n, k, s.y, None, s.xh)?;
        if situ_needs_float(be, fe.dn_ty) {
            be.situ(s.y, nf, k, gsc_a, c.situ_beta, c.situ_linear_beta)?;
            be.moe_gemv(fe.dn_ty, fe.dn_rows, fe.dn_cols, fe.dn.addr(), fe.dn_stride, s.ids, k, s.y, 2 * nf, 1, s.d, None, 0)?;
        } else {
            be.situ_q(s.y, nf, k, gsc_a, c.situ_beta, c.situ_linear_beta, s.xq)?;
            be.moe_gemv(fe.dn_ty, fe.dn_rows, fe.dn_cols, fe.dn.addr(), fe.dn_stride, s.ids, k, s.y, 2 * nf, 1, s.d, None, s.xq)?;
        }
        be.ink_ffn_sum(s.acc, s.d, s.wc, k, n, 0)
    }

    /// What follows the experts of a layer run: the short convolution, the residual add, and the swap of the streams.
    fn ffn_tail(&mut self, be: &dyn Backend, m: &Inkling2Model, il: usize, ip: usize) -> Result<()> {
        let (c, ds, s) = (&m.cfg, &self.slots[il], self.s);
        let (n, hd, nc) = (c.n_embd, c.head_dim, c.n_conv);
        let hist3 = ds.hist.addr() + f(hists(c).0[3]);
        be.ink_conv(s.acc, self.layers[ip].convs[3].addr(), 0, hist3, s.acc, n, nc, hd)?;
        be.add(s.x, s.acc, n)?;
        (self.s.cur, self.s.x) = (s.x, s.cur);
        Ok(())
    }

    fn layer_ffn_gpu(&mut self, be: &dyn Backend, m: &Inkling2Model, il: usize, ip: usize) -> Result<bool> {
        let Some(fe) = &self.layers[ip].full_exps else { return self.layer_ffn_pool(be, m, il, ip) };
        Self::ffn_core(be, &m.cfg, self.s, fe)?;
        self.ffn_tail(be, m, il, ip)?;
        Ok(true)
    }

    /// `layer_ffn_gpu` for a layer whose experts are on GPU 1: the normed input crosses to it through the host, the
    /// experts run there, and the sum comes back (two small copies and two syncs per layer run). False: not that kind of layer.
    fn layer_ffn_remote(&mut self, d: &dev::Dev, m: &Inkling2Model, il: usize, ip: usize) -> Result<bool> {
        let (Some(fe), Some(r)) = (&self.layers[ip].full_exps, &self.rem) else { return Ok(false) };
        if fe.part == 0 { return Ok(false) }
        let (c, s, rs) = (&m.cfg, self.s, r.s);
        let (be0, be1) = (&*d.parts[0].be, &*d.parts[r.part].be);
        let (n, o0, o1) = (c.n_embd, self.scr.addr(), r.scr.addr());
        let xh_words = (n + n.div_ceil(32) * 4).div_ceil(16) * 4;
        let hn: Vec<f32> = be0.get(&self.scr, ((s.hn - o0) / 4) as usize, n)?;
        let xh: Vec<f32> = be0.get(&self.scr, ((s.xh - o0) / 4) as usize, xh_words)?;
        be1.put(&hn, &r.scr, ((rs.hn - o1) / 4) as usize)?;
        be1.put(&xh, &r.scr, ((rs.xh - o1) / 4) as usize)?;
        Self::ffn_core(be1, c, rs, fe)?;
        let acc: Vec<f32> = be1.get(&r.scr, ((rs.acc - o1) / 4) as usize, n)?;
        be0.put(&acc, &self.scr, ((s.acc - o0) / 4) as usize)?;
        self.ffn_tail(be0, m, il, ip)?;
        Ok(true)
    }

    /// `layer_ffn_gpu` of a layer in the expert pool: the router and the slot lookup on the device, the experts in a
    /// slot there, the others on the CPU worker (mailbox `il`), whose sum the combine waits for only after a miss.
    fn layer_ffn_pool(&mut self, be: &dyn Backend, m: &Inkling2Model, il: usize, ip: usize) -> Result<bool> {
        let Some(pool) = &self.pool else { return Ok(false) };
        let Some(pl) = pool.layer(ip) else { return Ok(false) };
        let (c, ds, s) = (&m.cfg, &self.slots[il], self.s);
        let (n, hd, nc, nf, k) = (c.n_embd, c.head_dim, c.n_conv, c.n_ff_exp, c.n_used);
        let hist3 = ds.hist.addr() + f(hists(c).0[3]);
        let (base, stride) = pool.base(pl);
        let mb = pool.worker.mb(il);
        let slots = s.ids + f(k);
        be.gemv(&pl.gate_inp, s.hn, s.rlogits)?;
        let gu_sc = pl.gu_scale.as_ref().map_or(0, |b| b.addr());
        let dn_sc = pl.dn_scale.as_ref().map_or(0, |b| b.addr());
        let gsc_a = if gu_sc != 0 { s.ids + f(2 * k) } else { 0 };
        be.ink_route(s.rlogits, pl.bias.addr(), s.ids, s.wc, gu_sc, dn_sc, gsc_a, c.n_expert, k, c.exp_scale, 1)?;
        be.ink_slots(s.ids, s.wc, pl.table_dev.addr(), slots, s.wh, s.hn, mb, n, pool.worker.layout().h(), s.step, k)?;
        let ((gt, gr, gc), (dt, dr, dc)) = (pl.gu, pl.dn);
        be.moe_gemv(gt, gr, gc, base, stride, slots, k, s.hn, n, k, s.y, None, s.xh)?;
        if situ_needs_float(be, dt) {
            be.situ(s.y, nf, k, gsc_a, c.situ_beta, c.situ_linear_beta)?;
            be.moe_gemv(dt, dr, dc, base + pl.dn_off as u64, stride, slots, k, s.y, 2 * nf, 1, s.d, None, 0)?;
        } else {
            be.situ_q(s.y, nf, k, gsc_a, c.situ_beta, c.situ_linear_beta, s.xq)?;
            be.moe_gemv(dt, dr, dc, base + pl.dn_off as u64, stride, slots, k, s.y, 2 * nf, 1, s.d, None, s.xq)?;
        }
        be.ink_ffn_sum_mb(s.acc, s.d, s.wh, k, n, mb, pool.worker.layout().y(), s.step, slots)?;
        be.ink_conv(s.acc, self.layers[ip].convs[3].addr(), 0, hist3, s.acc, n, nc, hd)?;
        be.add(s.x, s.acc, n)?;
        (self.s.cur, self.s.x) = (s.x, s.cur);
        Ok(true)
    }

    /// One layer run of the token (hybrid path): slot `il` with weights of layer `ip`.
    fn layer(&mut self, m: &Inkling2Model, il: usize, ip: usize, msgs: bool, pos: usize, nb: &mut usize) {
        let (c, ml, ds, s) = (&m.cfg, &m.layers[ip], &self.slots[il], self.s);
        let (n, hd, nc, nf) = (c.n_embd, c.head_dim, c.n_conv, c.n_ff_exp);
        let o = self.scr.addr();
        let hist3 = ds.hist.addr() + f(hists(c).0[3]);
        let lock = || dev::get().unwrap().lock().unwrap();
        let t = std::time::Instant::now();
        let mut hn = vec![];
        {
            let d = lock();
            let be = &*d.parts[0].be;
            self.layer_attn(be, &d, m, il, ip, msgs, pos, false, nb).expect("inkling2 device step");
            if self.layer_ffn_remote(&d, m, il, ip).expect("inkling2 device step remote") || self.layer_ffn_gpu(be, m, il, ip).expect("inkling2 device step") {
                m.lap(0, t);
                return;
            }
            hn = be.get(&self.scr, ((s.hn - o) / 4) as usize, n).expect("inkling2 device step");
        }
        m.lap(0, t);
        // The experts: those of the GPU read the device's copy of the input and leave their outputs there.
        let (on_gpu, on_cpu, adapt) = m.plan(ip, &hn);
        // Local patch: an expert with a matrix on another GPU cannot run in this GPU's queue; `remote` runs through
        // `run_experts` (each matrix where it lives), next to the CPU share.
        let on_first = |x: &Mat| x.gpu.is_none_or(|i| i == dev::STAGED || dev::gpu_of(i) == 0);
        let (list, remote): (Vec<_>, Vec<_>) = Inkling2Model::resident(ml, c.n_expert, &on_gpu).into_iter().partition(|e| on_first(&e.0) && on_first(&e.1));
        let gpu_side = || -> Option<f32> {
            let t = std::time::Instant::now();
            let d = lock();
            let (p, mut staged) = (&d.parts[0], None);
            (|| -> Option<()> {
                // One moe_gemv per matrix kind for all of them (8 small gemvs leave most of the card idle).
                let Some((gu, dn, ..)) = list.first() else { return Some(()) };
                let (k, gs) = (list.len(), list.iter().map(|e| e.3).collect::<Vec<f32>>());
                let (gm, dm): (Vec<_>, Vec<_>) = list.iter().map(|e| (e.0, e.1)).unzip();
                let (buf, ptrs) = d.weights(p, &[&gm, &dm])?;
                let (pg, pd) = (ptrs[..k].to_vec(), ptrs[k..].to_vec());
                staged = (buf.len() > 0).then_some(buf);
                match (slab(&pg), slab(&pd)) {
                    (Some((bg, sg, ig)), Some((bd, sd, id))) => {
                        p.be.put(&[ig, id].concat(), &self.scr, ((s.ids - o) / 4) as usize).ok()?;
                        p.be.put(&gs, &self.scr, ((s.ids - o) / 4) as usize + 2 * k).ok()?;
                        // The inputs go in quantized (s.xh from the norm, s.xq here): the gemvs skip that step.
                        p.be.moe_gemv(gu.ty, gu.rows, gu.cols, bg, sg, s.ids, k, s.hn, n, k, s.y, None, s.xh).ok()?;
                        if situ_needs_float(&*p.be, dn.ty) {
                            p.be.situ(s.y, nf, k, s.ids + f(2 * k), c.situ_beta, c.situ_linear_beta).ok()?;
                            p.be.moe_gemv(dn.ty, dn.rows, dn.cols, bd, sd, s.ids + 4 * k as u64, k, s.y, 2 * nf, 1, s.d, None, 0).ok()?;
                        } else {
                            p.be.situ_q(s.y, nf, k, s.ids + f(2 * k), c.situ_beta, c.situ_linear_beta, s.xq).ok()?;
                            p.be.moe_gemv(dn.ty, dn.rows, dn.cols, bd, sd, s.ids + 4 * k as u64, k, s.y, 2 * nf, 1, s.d, None, s.xq).ok()?;
                        }
                    }
                    // ponytail: addresses too far apart for i32 ids; one gemv per expert, slower but never hit with one slab per layer.
                    _ => {
                        let t = |m: &Mat, at: u64| crate::backend::GpuTensor::new(m.ty, m.rows, m.cols, Buf::new(at, m.data.len(), ()));
                        for i in 0..k { p.be.gemv(&t(gu, pg[i]), s.hn, s.y + f(i * 2 * nf)).ok()?; }
                        p.be.put(&gs, &self.scr, ((s.ids - o) / 4) as usize + 2 * k).ok()?;
                        p.be.situ(s.y, nf, k, s.ids + f(2 * k), c.situ_beta, c.situ_linear_beta).ok()?;
                        for i in 0..k { p.be.gemv(&t(dn, pd[i]), s.y + f(i * 2 * nf), s.d + f(i * n)).ok()?; }
                    }
                }
                // Wait when an expert came from the file: its copy lives until the run ends, and the CPU share
                // follows the time. With every expert in VRAM the queue runs on.
                if adapt || staged.is_some() { p.be.sync().ok()?; }
                Some(())
            })()?;
            Some(t.elapsed().as_secs_f32())
        };
        let cpu_side = || {
            let t = std::time::Instant::now();
            (run_experts(&on_cpu, &hn, c), t.elapsed().as_secs_f32())
        };
        let remote_side = || (!remote.is_empty()).then(|| run_experts(&remote, &hn, c));
        let (gpu, ((cpu, tc), rem)) = rayon::join(gpu_side, || rayon::join(cpu_side, remote_side));
        let d = lock();
        let be = &*d.parts[0].be;
        match gpu {
            Some(tg) => {
                m.balance_split(adapt, tg, tc);
                // `cpu` and `r` are per-dimension sums (`run_experts` returns the weighted mix), not per-expert
                // weights: both have length `n`, and the elementwise add is the host total.
                debug_assert_eq!(cpu.len(), n);
                let host: Vec<f32> = match rem {
                    Some(r) => { debug_assert_eq!(r.len(), n); cpu.iter().zip(&r).map(|(a, b)| a + b).collect() }
                    None => cpu,
                };
                debug_assert_eq!(host.len(), n);
                let wc: Vec<f32> = (0..c.n_used).map(|i| list.get(i).map_or(0.0, |e| e.2)).chain(host).collect();
                be.put(&wc, &self.scr, ((s.wc - o) / 4) as usize).expect("inkling2 device step");
                be.ink_ffn_sum(s.acc, s.d, s.wc, list.len(), n, s.wc + f(c.n_used)).expect("inkling2 device step");
            }
            None => {
                // No room to stage a routed weight (a card with little free VRAM): the experts of the GPU run on
                // the host too, and the sum goes straight into `s.acc`. The conv and residual stay on the device.
                let y: Vec<f32> = m.experts_host(ip, &on_gpu, &hn).iter().zip(&cpu).map(|(a, b)| a + b).collect();
                be.put(&y, &self.scr, ((s.acc - o) / 4) as usize).expect("inkling2 device step");
            }
        }
        (|| -> Result<()> {
            be.ink_conv(s.acc, self.layers[ip].convs[3].addr(), 0, hist3, s.acc, n, nc, hd)?;
            be.add(s.x, s.acc, n)
        })().expect("inkling2 device step");
        (self.s.cur, self.s.x) = (s.x, s.cur);
    }
}
