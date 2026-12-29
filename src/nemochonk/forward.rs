//! NemoChonk forward, mirroring llama.cpp PR #35028 `src/models/nemochonk.cpp`. Trace names are its callback names
//! (`STRATA_DS_DUMP=dir` writes `l_out-N.f32` and friends in llama.cpp's layout, so they diff against
//! `llama-eval-callback` dumps). The pass is layer-major over a chunk of tokens: a weight row is read once for all of
//! them, and a routed expert once for every token that picked it.
//! Prompt chunks can offload projections, experts, recurrent state and sparse attention.
//! `forward_dev` runs one decode token with the streams on the GPU. The K/V and indexer caches
//! are f32 values rounded to f16, like llama.cpp's f16 cache.
use super::{HOUSEHOLDER, NemoConfig, RELU_CLAMP};
use crate::deepseek::mat::{Mat, matvec_rows, matvec_rows_many};
use crate::deepseek::host_pins::HostPins;
use crate::deepseek::ops::rms_norm_w;
use crate::gguf::Gguf;
use crate::hy4::forward::{sigmoid, silu};
use crate::ops::{grouped_attention, pack_heads, packed_dots};
use anyhow::{Context, Result};
use half::f16;
use rayon::prelude::*;

mod devroute;
mod mtp;
pub use devroute::{devroute_copies, devroute_drafts, devroute_layers, devroute_long, devroute_picks, devroute_stalls, picks_at, trace_picks};

/// Weights of one residual-stream read and write.
struct Hc {
    read: Vec<f32>,
    write: Vec<f32>,
    /// `mix[out * 3 + in]`.
    mix: Vec<f32>,
}

enum Mixer<'a> {
    Gdp { q: Mat<'a>, k: Mat<'a>, v: Mat<'a>, o: Mat<'a>, gate: Mat<'a>, alpha: Mat<'a>, beta: Mat<'a>,
          /// `conv[channel * 4 + tap]`.
          conv: Vec<f32>, a: Vec<f32>, dt_b: Vec<f32>, norm: Vec<f32> },
    Attn { q: Mat<'a>, k: Mat<'a>, v: Mat<'a>, o: Mat<'a>,
           idx_k: Mat<'a>, idx_q: Mat<'a>, idx_w: Mat<'a>,
           q_norm: (Vec<f32>, Vec<f32>), k_norm: (Vec<f32>, Vec<f32>) },
}

enum Ffn<'a> {
    Dense { up: Mat<'a>, down: Mat<'a> },
    Moe { read_route: Vec<f32>, pre_norm: Vec<f32>, gate_inp: Mat<'a>, bias: Vec<f32>, lat_down: Mat<'a>, lat_up: Mat<'a>,
          routed_norm: Vec<f32>, up_exps: Mat<'a>, down_exps: Mat<'a>, up_sh: Mat<'a>, down_sh: Mat<'a> },
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    hc_attn: Hc,
    mixer: Mixer<'a>,
    /// FFN norm and stream weights; None on a layer without an FFN.
    ffn: Option<(Vec<f32>, Hc, Ffn<'a>)>,
}

/// Recurrent state of one layer: the last three inputs of the conv, and the delta-net state per head.
#[derive(Default, Clone)]
struct Rec {
    conv: Vec<f32>,
    state: Vec<f32>,
}

/// K, V and indexer keys of an attention layer, one row per position.
#[derive(Default, Clone)]
struct Kv {
    k: Vec<f32>,
    v: Vec<f32>,
    idx: Vec<f32>,
    // Device mirror for sparse attention. Reset and device-to-host transitions
    // replace the whole Kv, so a new sequence cannot reuse stale rows.
    sparse: Option<crate::deepseek::mat::dev::NemoSparse>,
}

/// The state of a `NemoModel` after `toks` (`NemoModel::checkpoint`), after Inkling 2's: the K, V and indexer rows of
/// the positions before `toks.len()` are never written again by later tokens (host, card and decode caches alike), so
/// only their count is kept; the recurrent layers' conv and delta-net states are overwritten by every token, so they
/// are copied (to the host, about 32 MB for the 32 recurrent layers of NemoChonk Nano). Valid until the model's `reset`.
#[derive(Clone)]
pub struct Checkpoint {
    pub toks: Vec<u32>,
    rec: Vec<Rec>,
    /// The decode caches on the device held the rows (`kv_dev`), not the host `kv`.
    kv_dev: bool,
    /// The MTP head's place (`head_state`); its cache rows before that are never written again either.
    head: Option<mtp::HeadAt>,
}

pub struct NemoModel<'a> {
    pub cfg: NemoConfig,
    tok_embd: Mat<'a>,
    out_norm: Vec<f32>,
    out_w: Mat<'a>,
    head_read: Vec<f32>,
    layers: Vec<Layer<'a>>,
    rec: Vec<Rec>,
    kv: Vec<Kv>,
    pub toks: Vec<u32>,
    pub trace: bool,
    /// CUDA can keep the squared activation between GEMMs on device, with different
    /// rounding from the old host path. Choose once when loading the model.
    device_moe: bool,
    /// `--fixed-experts` (`STRATA_FIXED_EXPERTS`): no expert changes place once `held`, so a repeated prompt gives the same bits.
    fixed: bool,
    /// The experts in VRAM are final (`hold_experts`): lookups neither fill nor swap slots.
    held: bool,
    /// The experts (layer, expert; the MTP head's layer last) that were in VRAM then: the ones that come back when a prompt's loan of the slots ends.
    held_set: Vec<(usize, usize)>,
    /// Device copies of the recurrent layers (`Dev::nemo_gdp_new`), None for an attention layer; empty when a decode
    /// token cannot run them on the GPU (no GPU, or a matrix is not in VRAM).
    gdev: Vec<Option<crate::deepseek::mat::dev::NemoGdp>>,
    /// Where the recurrent state is current: the host `rec` (after a CPU forward) or the device copies (after GPU tokens).
    on_device: bool,
    /// The streams, norms and caches of the all-device decode (`dev.rs`); None when an attention layer or the head is not in VRAM.
    ndev: Option<super::dev::NemoDev>,
    /// The rows of the on-card prompt chunk (`forward_chunk_dev`), allocated by the first chunk that runs there.
    cdev: Option<super::dev::ChunkDev>,
    /// Host-mapped memory where an on-card chunk's attention layers leave their rounded K, V and indexer-key rows
    /// (f32, `cdev`'s capacity of each a layer) for `kv`, read once the chunk is through: (buffer, pointer, tokens).
    kvh: Option<(crate::backend::Buf, usize, usize)>,
    /// The position where the prompt being prefilled ends (`prefill`): the room the card's caches take at once.
    prompt_end: usize,
    /// Where the prompt that a server reads in pieces ends (`expect_prompt`); 0: the running `prefill` call is all of it.
    prompt_total: usize,
    /// The chunk size found for the prompt being read (`fit_chunk`) and that prompt's end; an end of 0: none yet.
    chunk_found: (usize, usize),
    /// The K/V and indexer caches are current on the device (rows `0..dev_rows`) instead of in `kv`.
    kv_dev: bool,
    dev_rows: usize,
    /// The caches the prompt path keeps on the card (`card_key`) hold rows `0..card_rows`, written by steps of the device
    /// route past `CTX` keys; `kv` may hold fewer (`kv_to_host` brings the rest).
    kv_card: bool,
    card_rows: usize,
    /// The decode path that chooses the experts on the card (`devroute.rs`).
    route: devroute::Route,
    /// `STRATA_NEMO_CHECK_DEV`: the token that is running is the host-path reference run.
    force_host: bool,
    /// Streams after each layer of the host reference token (`STRATA_NEMO_CHECK_DEV`).
    chk: Vec<Vec<f32>>,
    /// The same, right after each layer's mixer.
    chk_mid: Vec<Vec<f32>>,
    /// This model's number among the ones opened in the process: the keys of its K/V and indexer rows on the card.
    id: usize,
    /// The expert slots lent to the prompt that is running and its staging (`lend_begin`); None outside a prompt.
    lend: std::sync::Mutex<Option<Lend>>,
    /// The CPU's share of a short chunk's experts off the card.
    split: std::sync::Mutex<super::ways::Split>,
    /// Every routed expert lies in host memory the card copies from (`expert_homes`): a prompt may borrow the cache.
    homed: bool,
    /// The MTP head and its state (`mtp.rs`), once `attach_mtp` has loaded it.
    mtp: Option<mtp::Head<'a>>,
    /// The head's input row of every token of the last forward, while a head is attached.
    rows: Vec<Vec<f32>>,
    /// The next forward returns the logits of every token, not the last one's.
    all_logits: bool,
    /// How often the prompt's chunks used each expert (`[layer][expert]`, the MTP head's layer last), in tokens, and the
    /// tokens counted; older chunks count half (`reseed_experts`).
    uses: std::sync::Mutex<(Vec<f32>, f32)>,
    /// The prompt that was read still borrows the expert cache: `reseed_experts` runs when the loan ends.
    reseed_due: bool,
    /// The experts' mapped pages registered with the device (`pin_experts`): the trunk's and the head's.
    pins: Vec<HostPins<'a>>,
    /// Heap bytes of the MXFP8 matrices (`repack_fp8`) the `Mat`s point into: read through those `Mat`s only, never
    /// through this field. Declared last, so it drops after them; a `Mat` copied out of the model must not outlive it.
    _repacked: Vec<Box<[u8]>>,
    /// The file addresses of the down experts `column_homes` moved, or that are not to be registered from the file.
    columns: Vec<usize>,
    arena_tensors: usize,
    /// The host memory of the expert tensors `expert_homes` and `column_homes` moved: the same rule.
    _homes: Vec<crate::backend::Buf>,
}

/// Whether prompt chunks take the path that keeps their streams and attention on the card: fast mode on Vulkan and HIP,
/// the backends with its kernels. Everywhere else a chunk runs stage by stage, as `forward_inner` has it. The
/// experts' choice and the cache rows come to host-mapped memory (`host_words`); without it the host computes both.
pub(crate) fn card_prompt() -> bool { fast() && crate::deepseek::mat::dev_info().is_some_and(|d| matches!(d.0, "vulkan" | "hip")) }

/// The prompt chunk the user asked for (`--chunk`, `set_chunk`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Chunk {
    /// No `--chunk`: `CARD_CHUNK` tokens on the card's path, halved where the card lacks the room, `MIN_CHUNK` elsewhere.
    Unset,
    /// `--chunk N`: N tokens, never halved.
    Fixed(usize),
    /// `--chunk dynamic`: on the card's path each prompt takes the largest chunk that fits, from this many tokens down.
    Dynamic(usize),
}

/// The prompt chunk on the card's path without `--chunk`, and the largest one a load with `--arena` reserves room for
/// (`reserved_chunk`): a larger one borrows its room from the expert cache (`lend_begin`).
const CARD_CHUNK: usize = 8192;
/// The prompt chunk off the card's path, and where halving ends on it.
const MIN_CHUNK: usize = 1024;
/// The most tokens one stream read or write launches.
const MAX_ROWS: usize = 65535;

static CHUNK: std::sync::Mutex<Chunk> = std::sync::Mutex::new(Chunk::Unset);
/// `--chunk` for the models loaded from now on. Before the GPU opens: the reserve follows it (`reserved_chunk`).
pub fn set_chunk(c: Chunk) { *CHUNK.lock().unwrap_or_else(|e| e.into_inner()) = c; }

/// `STRATA_NEMO_CHUNK` as a fixed chunk, else `set_chunk`'s.
fn chunk_asked() -> Chunk {
    std::env::var("STRATA_NEMO_CHUNK").ok().and_then(|v| v.parse().ok())
        .map_or_else(|| *CHUNK.lock().unwrap_or_else(|e| e.into_inner()), Chunk::Fixed)
}

impl Chunk {
    /// The chunk a prompt starts with and the smallest it is halved to, on the card's path (`card`) or elsewhere.
    fn sizes(self, card: bool) -> (usize, usize) {
        match self {
            Chunk::Fixed(n) => (n.max(1), n.max(1)),
            Chunk::Unset if card => (CARD_CHUNK, MIN_CHUNK),
            Chunk::Dynamic(max) if card => (max.max(1), MIN_CHUNK.min(max.max(1))),
            _ => (MIN_CHUNK, MIN_CHUNK),
        }
    }

    /// The tokens of the chunk whose buffers a load with a context of `ctx` tokens keeps free of weights; `lends`: a
    /// prompt can borrow the expert cache. A dynamic chunk then borrows all but the smallest, and a fixed one what it
    /// takes past `CARD_CHUNK`.
    fn reserved(self, lends: bool, ctx: usize) -> usize {
        match (self, self.sizes(true)) {
            (Chunk::Dynamic(_), (_, min)) if lends => min,
            (Chunk::Fixed(_), (n, _)) if !lends => n.min(ctx.max(CARD_CHUNK)),
            (_, (n, _)) => n.min(CARD_CHUNK),
        }
    }
}

/// `Chunk::reserved` of the chunk asked for (`deepseek::mat::reserve_vulkan_for`).
pub(crate) fn reserved_chunk(lends: bool, ctx: usize) -> usize { chunk_asked().reserved(lends, ctx) }

/// The models opened so far (`NemoModel::id`).
static MODELS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The prompt-chunk stages that fell back to the CPU, each said once (`cpu_fallback`).
static FALLBACK: [std::sync::atomic::AtomicBool; 4] = [const { std::sync::atomic::AtomicBool::new(false) }; 4];
const STAGES: [&str; 4] = ["recurrent layers", "attention", "MoE input", "routed experts"];
const REC: usize = 0;
const ATT: usize = 1;
const MOE_IN: usize = 2;
const EXPERTS: usize = 3;

/// A prompt chunk that should have run stage `i` of `STAGES` on the GPU runs it on the CPU: say so, once a stage. Only
/// where the backend has the prompt-chunk kernels: Vulkan, and HIP in fast mode; elsewhere the CPU is the expected path.
fn cpu_fallback(i: usize) {
    let kernels = crate::deepseek::mat::dev::opened().is_some_and(|d| match d.lock().unwrap_or_else(|e| e.into_inner()).info().0 { "vulkan" => true, "hip" => fast(), _ => false });
    if kernels && !FALLBACK[i].swap(true, std::sync::atomic::Ordering::Relaxed) {
        crate::say!("warning: nemochonk: the GPU could not take a prompt chunk's {}; it runs on the CPU", STAGES[i]);
    }
}

/// The prompt-chunk stages that fell back to the CPU so far in this process (`cpu_fallback`).
pub fn cpu_fallbacks() -> Vec<&'static str> {
    STAGES.iter().zip(&FALLBACK).filter(|(_, f)| f.load(std::sync::atomic::Ordering::Relaxed)).map(|(s, _)| *s).collect()
}

/// The stages of an on-card prompt chunk (`forward_chunk_dev`) that read their input back and ran on the host path
/// instead, each said once; and the number of chunks that ran on the card.
static DEV_FALLBACK: [std::sync::atomic::AtomicBool; 5] = [const { std::sync::atomic::AtomicBool::new(false) }; 5];
const DEV_STAGES: [&str; 5] = ["recurrent layers", "attention", "MoE", "dense FFN", "attention key selection"];
static DEV_CHUNKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn dev_fallback(i: usize) {
    if !DEV_FALLBACK[i].swap(true, std::sync::atomic::Ordering::Relaxed) {
        crate::say!("warning: nemochonk: an on-card prompt chunk's {} ran through the host", DEV_STAGES[i]);
    }
}

/// The stages of on-card prompt chunks that went through the host so far in this process (`dev_fallback`).
pub fn dev_chunk_fallbacks() -> Vec<&'static str> {
    DEV_STAGES.iter().zip(&DEV_FALLBACK).filter(|(_, f)| f.load(std::sync::atomic::Ordering::Relaxed)).map(|(s, _)| *s).collect()
}

/// The prompt chunks that ran on the card (`forward_chunk_dev`) so far in this process.
pub fn dev_chunks() -> usize { DEV_CHUNKS.load(std::sync::atomic::Ordering::Relaxed) }

static DEV_ATT_KEPT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The attention layers of on-card prompt chunks whose queries and output stayed on the card (`idx_attn_rows_dev`)
/// so far in this process.
pub fn dev_attn_kept() -> usize { DEV_ATT_KEPT.load(std::sync::atomic::Ordering::Relaxed) }

/// A small tensor as f32 values, read from the host map (a GPU copy of it would never be used).
fn vec_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let m = Mat::load_host(g, name)?;
    let mut v = vec![0f32; m.rows * m.cols];
    for r in 0..m.rows { m.row_into(r, &mut v[r * m.cols..(r + 1) * m.cols]); }
    Ok(v)
}

/// Whether weights of type `ty` can run on `backend`. A plain matrix of F16 is converted to F32 on upload; routed
/// experts (`expert`) are handed to the GPU in their own type (resident or staged), so F16 has no kernels there.
fn gpu_ok(ty: crate::quant::GgmlType, backend: &str, expert: bool) -> bool {
    ty.gpu(backend) || ty == crate::quant::GgmlType::F16 && !expert
}

/// `Mat::load`, but a weight whose GGUF shape has trailing 1-dims (`[3072, 24, 1, 1]`) goes to VRAM too.
/// A weight type without kernels on the open backend (for example, F16 experts) is an error: the expert paths
/// would hand it to the GPU anyway. A BF16 matrix on the FP8 grid (`repack_fp8`) is loaded as its MXFP8 repack, whose
/// bytes go to `packs`.
fn load<'a>(g: &'a Gguf, name: &str, packs: &std::cell::RefCell<Packs>) -> Result<Mat<'a>> {
    let mut m = Mat::load_host(g, name)?;
    let src = m.data;
    let t0 = std::time::Instant::now();
    let pack = repack_fp8(g, name, &m);
    packs.borrow_mut().secs += t0.elapsed().as_secs_f64();
    let heap = if let Some((b, rounded)) = pack {
        let mut p = packs.borrow_mut();
        (p.bf16, p.fp8, p.rounded) = (p.bf16 + m.data.len(), p.fp8 + b.len(), p.rounded + rounded as usize);
        // SAFETY: the box's heap bytes stay put when it moves into `NemoModel::_repacked`, which drops after every Mat
        // of the model and is never written. Their pages are never dropped either (`Dev::upload_heap` below): the CPU
        // paths read `m.data` (a matvec without a VRAM copy, `STRATA_NEMO_CHECK`).
        (m.data, m.ty) = (unsafe { std::slice::from_raw_parts(b.as_ptr(), b.len()) }, crate::quant::GgmlType::MXFP8);
        p.boxes.push(b);
        true
    } else { false };
    if let Some((backend, ..)) = crate::deepseek::mat::dev_info() {
        anyhow::ensure!(gpu_ok(m.ty, backend, name.contains("_exps")),
            "{name} is {}, which has no {backend} kernels (STRATA_DS_GPU=0 runs the model on the CPU)", m.ty.name());
    }
    if !name.contains("_exps") {
        m.gpu = crate::deepseek::mat::dev::get().and_then(|d| {
            let mut d = d.lock().unwrap();
            if heap { d.upload_heap(src, m.data, m.ty, m.rows, m.cols, m.scale) } else { d.upload(m.data, m.ty, m.rows, m.cols, m.scale) }
        });
    }
    Ok(m)
}

/// The MXFP8 repacks of a model's load and their sizes (`load`).
#[derive(Default)]
struct Packs { boxes: Vec<Box<[u8]>>, bf16: usize, fp8: usize, rounded: usize, secs: f64 }

impl Packs {
    /// One line on what the repack saved: always when it rounded weights, else with `STRATA_VERBOSE=1`.
    fn report(&self, of: &str) {
        if self.boxes.is_empty() { return; }
        let s = format!("{of}: {} BF16 matrices repacked as MXFP8 ({} rounded, the others on the FP8 grid): {:.2} GB -> {:.2} GB, {:.2} GB saved, {:.1} s",
            self.boxes.len(), self.rounded, self.bf16 as f64 / 1e9, self.fp8 as f64 / 1e9, (self.bf16 - self.fp8) as f64 / 1e9, self.secs);
        if self.rounded > 0 { crate::say!("{s}"); } else { crate::detail!("{s}"); }
    }
}

/// The least `STRATA_NEMO_FP8` that rounds the matrix `name` to MXFP8, as the targets of papillon's
/// tools/convert_nemochonk_mxfp8.py. 1: the original checkpoint has FP8 block scales for it (attention, indexer queries,
/// shared experts, dense FFN, MTP projection). 2: it has none, and Basalt rounds it all the same (a recurrent layer's
/// projections, the output head). None: routers, latent projections, decay, indexer keys and weights, experts.
fn fp8_level(name: &str, recurrent: bool) -> Option<u8> {
    if name == "output.weight" { return Some(2); }
    match name.strip_prefix("blk.")?.split_once('.')?.1 {
        "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight" => Some(if recurrent { 2 } else { 1 }),
        "attn_gate.weight" => recurrent.then_some(2),
        "indexer.attn_q_b.weight" | "ffn_up_shexp.weight" | "ffn_down_shexp.weight" | "ffn_up.weight" | "ffn_down.weight" | "nextn.eh_proj.weight" => Some(1),
        _ => None,
    }
}

/// A BF16 matrix outside the routed experts whose values all lie on an FP8 grid (each block of 32 along a row an E4M3
/// value times one power of two, as weights dequantised from block-scaled FP8 are) comes back as MXFP8: the same values
/// in 33 bytes a block instead of 64 (`quant::bf16_blocks_to_mxfp8`, exact to the bit or nothing: a matrix with a block off
/// the grid stays BF16, the check stopping at that block). Which of a file's matrices qualify is decided per matrix at load;
/// `Packs::report` says how many. On the CPU, Vulkan and HIP: CUDA has no MXFP8 kernels, so there the
/// matrices stay BF16. `STRATA_NEMO_NOFP8=1` turns it off.
/// `STRATA_NEMO_FP8=1` and `2` also round the matrices off the grid that `fp8_level` names (`true` in the result): the
/// published BF16 weights are off it, though the checkpoint means those of level 1 to be rounded, with scales that follow
/// the rule of `quant::bf16_blocks_to_mxfp8_rounded`.
fn repack_fp8(g: &Gguf, name: &str, m: &Mat) -> Option<(Box<[u8]>, bool)> {
    use crate::quant::GgmlType;
    if m.ty != GgmlType::BF16 || m.cols % 32 != 0 || name.contains("_exps") || std::env::var_os("STRATA_NEMO_NOFP8").is_some() { return None; }
    if let Some((be, ..)) = crate::deepseek::mat::dev_info() && !GgmlType::MXFP8.gpu(be) { return None; }
    const CHUNK: usize = 1 << 16;  // values a task: 128 KiB of BF16
    let mut out = vec![0u8; m.data.len() / 64 * 33].into_boxed_slice();
    let mut pack = |f: fn(&[u8], &mut [u8]) -> bool| m.data.par_chunks(2 * CHUNK).zip(out.par_chunks_mut(CHUNK / 32 * 33)).all(|(s, d)| f(s, d));
    if pack(crate::quant::bf16_blocks_to_mxfp8) { return Some((out, false)); }
    (fp8_rounds(g, name) && pack(crate::quant::bf16_blocks_to_mxfp8_rounded)).then_some((out, true))
}

/// Whether `STRATA_NEMO_FP8` asks to round the BF16 matrix `name` of `g`.
fn fp8_rounds(g: &Gguf, name: &str) -> bool {
    let level = std::env::var("STRATA_NEMO_FP8").ok().and_then(|v| v.trim().parse::<u8>().ok()).unwrap_or(0);
    let recurrent = name.strip_prefix("blk.").and_then(|n| n.split_once('.')).is_some_and(|(il, _)| g.tensors.contains_key(&format!("blk.{il}.ssm_alpha.weight")));
    fp8_level(name, recurrent).is_some_and(|l| l <= level)
}

/// Says once when RADV offers no transfer queue: a prompt that borrows the expert cache then copies and computes in turn.
/// Mesa has the switch since 24.0 as `RADV_PERFTEST` and since 26.1 as `RADV_EXPERIMENTAL`, for GFX9 and newer cards.
fn note_no_transfer_queue() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    let Some(d) = crate::deepseek::mat::dev::get() else { return };
    let d = d.lock().unwrap();
    let Some(p) = d.parts.first() else { return };
    if p.be.beside_overlaps() || !p.be.device().contains("RADV") || std::env::var_os("STRATA_VK_NO_TQ").is_some() { return; }
    let asked = ["RADV_EXPERIMENTAL", "RADV_PERFTEST"].into_iter().find(|k| std::env::var(k).is_ok_and(|v| v.contains("transfer_queue")));
    ONCE.call_once(|| match asked {
        None => crate::say!("note: RADV has no transfer queue here, so experts are not copied while the GPU computes and long prompts take \
            almost twice as long. Set RADV_EXPERIMENTAL=transfer_queue (Mesa before 26.1: RADV_PERFTEST=transfer_queue) to turn it on."),
        Some(k) => crate::say!("note: {k}=transfer_queue is set, but this driver offers no transfer queue, so long prompts take almost twice as \
            long. It needs Mesa 26.1 or newer, or RADV_PERFTEST=transfer_queue with Mesa 24.0 to 26.0, and a GFX9 or newer card."),
    });
}

/// `--arena` where the GPU copies from host memory in place (`Backend::alloc_host_mapped`, Vulkan on a discrete card):
/// the routed experts move there, tensor by tensor from the first layer on, at most `cap` bytes and as long as 6 GB of
/// RAM stay free. Staged experts and expert cache fills then skip the staging buffer, and the CPU experts read the same
/// copy. The tensors after that stay where the file is (mapped, or in RAM when `--arena` read all of it). The returned
/// buffers own the memory the `Mat`s of `layers` point into.
fn expert_homes(g: &Gguf, layers: &mut [Layer], cap: usize) -> Vec<crate::backend::Buf> {
    const SPARE: usize = 6 << 30;
    let Some(d) = crate::deepseek::mat::dev::get() else { return vec![] };
    let d = d.lock().unwrap();
    let Some(p) = d.parts.first() else { return vec![] };
    let t0 = std::time::Instant::now();
    let offered = matches!(p.be.alloc_host_mapped(1 << 20), Ok(Some(_)));
    let (mut homes, mut bytes, mut all, mut full) = (vec![], 0usize, 0usize, false);
    for (il, l) in layers.iter_mut().enumerate() {
        let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &mut l.ffn else { continue };
        for (name, m) in [("ffn_up_exps", up_exps), ("ffn_down_exps", down_exps)] {
            let n = m.data.len();
            all += n;
            if full { continue; }
            full = bytes + n > cap || crate::memory::available_ram().is_none_or(|r| (r as usize) < n + SPARE);
            let home = if full { None } else { p.be.alloc_host_mapped(n).unwrap_or_else(|e| { crate::say!("arena: {e:#}"); None }) };
            let Some((b, at)) = home else { full = true; continue };
            // SAFETY: `n` bytes of a live allocation nothing else uses yet. After the copy they are only read, and `b`
            // goes to `NemoModel::_homes`, which drops after every `Mat` of the model.
            let to = unsafe { std::slice::from_raw_parts_mut(at, n) };
            if let Err(e) = g.move_out(&g.tensors[&format!("blk.{il}.{name}.weight")], to) {
                crate::say!("arena: {e:#}");
                full = true;
                continue;
            }
            m.data = unsafe { std::slice::from_raw_parts(at, n) };
            bytes += n;
            homes.push(b);
        }
    }
    if p.be.name() == "vulkan" {
        crate::say!("arena: {} of {} MB of NemoChonk's experts in host memory the GPU copies from, {:.1} s", bytes >> 20, all >> 20, t0.elapsed().as_secs_f64());
        if fast() && offered && bytes < all {
            crate::say!("note: a prompt borrows the expert cache only with all of them there, so long prompts are read more slowly; {} MB more free RAM \
                or driver memory (on AMD the GTT size, `ttm.pages_limit`) would hold them", (all - bytes) >> 20);
        }
    }
    homes
}

static HITS: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
/// The staged experts of on-card prompt chunks (`moe_chunk_dev`): streamed through the slots, run on the CPU.
static DEV_STAGED: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
/// The staged experts of on-card prompt chunks so far in this process: (streamed through the slots, run on the CPU).
pub fn dev_chunk_staged() -> (u64, u64) {
    (DEV_STAGED[0].load(std::sync::atomic::Ordering::Relaxed), DEV_STAGED[1].load(std::sync::atomic::Ordering::Relaxed))
}
static DEV_LENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// MoE layers of on-card chunks whose experts ran from the borrowed expert cache (`Lend`), for the tests.
pub fn dev_chunk_lent() -> u64 { DEV_LENT.load(std::sync::atomic::Ordering::Relaxed) }
/// The copies of a prompt's staging (`NemoModel::issue`), ns: queueing them; from start to end (`STRATA_NEMO_LENDSYNC`).
static ISSUE_NS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
static PROJ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TAIL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WO_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static R2_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static M_PROJ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static M_UP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CPU_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GPUS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static JOIN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ROUTE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADMITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CORE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ATT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Prompt chunks of at least this many tokens run their routed experts through `relu2_chunk`.
pub fn fast() -> bool { std::env::var("STRATA_NEMO_FAST").as_deref() == Ok("1") }

/// Whether a prompt can borrow the expert cache (`lend_begin`): on HIP from the experts' registered file pages
/// (`STRATA_MLOCK_EXPERTS`), elsewhere from the host arena (`arena`, `--arena`). `STRATA_NEMO_NOLEND` turns the first off.
pub fn lends(hip: bool, arena: bool) -> bool {
    if !hip { return arena; }
    fast() && crate::weights::mlock_experts_on() && crate::weights::fits_ram() && std::env::var_os("STRATA_NEMO_NOLEND").is_none()
}
/// `lends` on the open device.
fn lends_here(arena: bool) -> bool { lends(crate::deepseek::mat::dev_info().is_some_and(|d| d.0 == "hip"), arena) }
/// On HIP, prompt chunks of at least this many tokens borrow the expert cache: a chunk then copies every expert off the
/// card whatever its size, where the slots stream only the chosen ones and the CPU helps (RX 9070 XT: 4000 tokens in 2.76 s,
/// with the loan in 3.14 s and 0.3 s to take and return it).
fn lend_min() -> usize { std::env::var("STRATA_NEMO_LEND_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(5000) }
/// The most tokens of a chunk that borrows on HIP without `--chunk`: its copies cost the same however long it is.
const LENT_CHUNK: usize = 16384;
/// The tokens of the next chunk of `left` where each chunk copies all experts off the card: `limit`, but no short last one.
fn even_chunk(left: usize, limit: usize, min: usize) -> usize {
    if left >= limit.saturating_add(min) { limit } else { left.div_ceil(left.div_ceil(limit.max(1)).max(1)) }
}

/// `STRATA_MLOCK_EXPERTS` with the model in RAM, on a GPU: page-lock the expert tensors of `g` with the device, so a
/// prompt's staged copies DMA from the mapped file as Qwen4's do (`gpu_model.rs`). Stops at the first refusal or
/// error (one warning line); the rest stage through the ring.
/// `skip`: the tensors that `column_homes` moved, whose file pages nothing reads.
fn pin_experts<'a>(g: &'a Gguf, skip: &[usize]) -> Option<HostPins<'a>> {
    if !(crate::weights::mlock_experts_on() && crate::weights::fits_ram()) { return None; }
    let d = crate::deepseek::mat::dev::get()?;
    // A backend whose registration may copy the pages into RAM is left alone (`pin_cold_only`: CUDA on every card,
    // since its GeForce fallback remaps the pages).
    if d.lock().unwrap().parts.first().is_none_or(|p| p.be.pin_cold_only()) { return None; }
    let t0 = std::time::Instant::now();
    let tensors: Vec<&[u8]> = g.expert_tensors().into_iter().filter(|t| !skip.contains(&(t.as_ptr() as usize))).collect();
    let (pins, r) = HostPins::register(&tensors);
    if let Err(e) = r { crate::say!("warning: registering the expert pages stopped ({e:#}); the rest stage through the ring"); }
    if pins.bytes() > 0 { crate::say!("expert pages: registered {} MB with the device in {:.1} s (staging copies DMA from them)", pins.bytes() >> 20, t0.elapsed().as_secs_f64()); }
    Some(pins)
}

/// The down experts of some layers by column in memory of their own (`column_homes`).
#[derive(Default)]
struct Columns {
    mem: Vec<crate::backend::Buf>,
    /// The tensors' addresses in the file.
    moved: Vec<usize>,
}

/// RAM that stays free beside the down experts by column.
const COLUMN_SPARE: usize = 8 << 30;
/// RAM that stays free beside the down experts by row, when they are locked again.
const ROW_SPARE: usize = 2 << 30;

/// Whether the down experts are to lie by column: fast mode with the device route on HIP, whose card copies them from
/// registered memory (`STRATA_MLOCK_EXPERTS`), with the kernels for them. The other paths that read them take both layouts.
/// `STRATA_NEMO_DOWN_ROWS=1` keeps the rows.
fn wants_columns() -> bool {
    cfg!(all(target_arch = "x86_64", target_feature = "avx2")) && crate::weights::mlock_experts_on() && crate::weights::fits_ram() && card_prompt()
        && std::env::var_os("STRATA_NEMO_DEVROUTE").is_some() && std::env::var_os("STRATA_NEMO_DOWN_ROWS").is_none()
        && crate::deepseek::mat::dev::get().is_some_and(|d| {
            let d = d.lock().unwrap();
            d.parts.len() == 1 && d.parts[0].be.name() == "hip" && d.parts[0].be.nemo_dev_route_ok() && d.parts[0].be.moe_f8_cols_ok()
        })
}

/// The down experts of `layers` (with their numbers) stored by column (`GgmlType::MXFP4Cols`) in host
/// memory of the driver, which the card copies from: after the squared ReLU 85 to 91 % of their input is zero, and a reader of columns skips those
/// (Basalt's layout, by way of papillon's `--arena`). The mapped file cannot take them, so each tensor gives back its file
/// pages as soon as its copy is made: at most one tensor more RAM than by row. All tensors or none: without the RAM, or
/// when the driver refuses the memory, they stay as they are in the file. (Registered anonymous memory worked too, but the
/// kernel moved some of its pages now and then, and the card stood still for up to a second.)
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
fn column_homes<'a>(g: &'a Gguf, layers: &mut [(usize, &mut Layer<'a>)], ne: usize) -> Columns {
    use crate::{cpu_moe::mxfp4_cols, quant::GgmlType};
    let none = Columns::default();
    if !wants_columns() { return none; }
    let mut downs: Vec<(&crate::gguf::TensorInfo, &mut Mat<'a>)> = vec![];
    for (il, l) in layers.iter_mut() {
        let Some((_, _, Ffn::Moe { up_exps, down_exps: m, .. })) = &mut l.ffn else { continue };
        if up_exps.ty != GgmlType::MXFP4 || m.ty != GgmlType::MXFP4 || m.scale != 1.0 || m.rows % ne != 0 || !mxfp4_cols::takes(m.rows / ne, m.cols) { return none; }
        downs.push((&g.tensors[&format!("blk.{il}.ffn_down_exps.weight")], m));
    }
    if downs.is_empty() { return none; }
    let (t0, total) = (std::time::Instant::now(), downs.iter().map(|d| d.1.data.len()).sum::<usize>());
    // Locked pages do not count as available, and these are to go.
    for (t, _) in &downs { g.lock_tensor(t, false); }
    let free = crate::memory::available_ram().unwrap_or(0) as usize;
    let file: Vec<&'a [u8]> = downs.iter().map(|d| d.1.data).collect();
    let mut out = Columns::default();
    let made = (|| -> Result<()> {
        anyhow::ensure!(free >= total + COLUMN_SPARE, "{} MB of RAM are available for {} MB and {} MB to spare", free >> 20, total >> 20, COLUMN_SPARE >> 20);
        let mut took = [0f64; 3];
        for (t, m) in &mut downs {
            let (len, one) = (m.data.len(), m.data.len() / ne);
            // Another program may have taken RAM meanwhile.
            anyhow::ensure!(crate::memory::available_ram().unwrap_or(0) as usize >= len + COLUMN_SPARE, "less than {} MB of RAM are left", (len + COLUMN_SPARE) >> 20);
            let t1 = std::time::Instant::now();
            let home = crate::deepseek::mat::dev::get().context("no device")?.lock().unwrap().parts[0].be.alloc_pinned(len)?;
            let (mem, at) = home.context("the backend has no memory for them")?;
            took[0] += t1.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            // SAFETY: `len` bytes of a live allocation nothing else uses yet, whose pages the kernel gave zeroed.
            unsafe { std::slice::from_raw_parts_mut(at, len) }.par_chunks_mut(one).zip(m.data.par_chunks(one)).for_each_init(Vec::new, |buf, (d, s)| { d.copy_from_slice(s); mxfp4_cols::to_cols(d, m.cols, buf); });
            took[1] += t1.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            out.mem.push(mem);
            out.moved.push(m.data.as_ptr() as usize);
            // SAFETY: the same bytes, only read from here on. `mem` goes after every `Mat` of the model (`NemoModel::_homes`),
            // or below, with the slices put back.
            (m.data, m.ty) = (unsafe { std::slice::from_raw_parts(at, len) }, GgmlType::MXFP4Cols);
            g.drop_pages(t);
            took[2] += t1.elapsed().as_secs_f64();
        }
        crate::detail!("down experts by column: {:.1} s for the memory, {:.1} s to copy and turn them, {:.1} s to give back the file's pages", took[0], took[1], took[2]);
        Ok(())
    })();
    match made {
        Ok(()) => {
            crate::say!("expert pages: {} MB of down experts stored by column in pinned memory, {:.1} s", total >> 20, t0.elapsed().as_secs_f64());
            out
        }
        Err(e) => {
            crate::say!("note: the down experts stay stored by row, decode reads the columns of zeros too: {e:#}");
            for ((_, m), s) in downs.iter_mut().zip(file) { (m.data, m.ty) = (s, GgmlType::MXFP4); }
            // The copies made so far go first.
            drop(out);
            // Another model of this file by column gave its rows' pages back: locked or registered they would come back into RAM
            // that is not there. Left alone they stay in the page cache, and their copies go through the ring.
            if crate::memory::available_ram().unwrap_or(0) as usize >= total + ROW_SPARE {
                for (t, _) in &downs { g.lock_tensor(t, true); }
                return none;
            }
            crate::say!("note: not enough RAM to lock the down experts either; their copies to the card are slower");
            Columns { mem: vec![], moved: downs.iter().map(|d| d.1.data.as_ptr() as usize).collect() }
        }
    }
}
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
fn column_homes<'a>(_g: &'a Gguf, _layers: &mut [(usize, &mut Layer<'a>)], _ne: usize) -> Columns { Columns::default() }

fn gpu_moe_min() -> usize { std::env::var("STRATA_NEMO_GPU_MOE_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(48) }

fn hc(g: &Gguf, il: usize, what: &str) -> Result<Hc> {
    let v = |n: &str| vec_f32(g, &format!("blk.{il}.hc_{what}_{n}.weight"));
    Ok(Hc { read: v("read")?, write: v("write")?, mix: v("mix")? })
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for (((o, x), w), b) in out.iter_mut().zip(x).zip(w).zip(b) { *o = (x - mean) * inv * w + b; }
}

/// `x / sqrt(sum x^2 + eps)`, as llama.cpp's `build_gdn_l2_norm`.
fn l2_norm(x: &mut [f32], eps: f32) {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    for v in x { *v *= inv; }
}

// Keep the exact routing order (including ties) without sorting unused experts.
fn top_experts(probs: &[f32], bias: &[f32], used: usize) -> Vec<usize> {
    let mut ids: Vec<_> = (0..probs.len()).collect();
    let rank = |&a: &usize, &b: &usize| (probs[b] + bias[b]).total_cmp(&(probs[a] + bias[a])).then(a.cmp(&b));
    if used < ids.len() {
        ids.select_nth_unstable_by(used, rank);
        ids.truncate(used);
    }
    ids.sort_unstable_by(rank);
    ids
}

fn softplus(x: f32) -> f32 { if x > 20.0 { x } else { x.exp().ln_1p() } }

fn relu_sqr(x: f32) -> f32 {
    let y = (RELU_CLAMP * (x / RELU_CLAMP).tanh()).max(0.0);
    y * y
}

fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(a, b)| a * b).sum() }

// Keep independent recurrent rows side by side. Each lane still visits the
// state dimension in order, and the next token sees all three updates.
fn scan_rows<const W: usize>(
    state: &mut [f32], mixed: &[f32], q: &[f32], k: &[f32], decay: &[f32], beta: &[f32],
    h: usize, d: usize, dv: usize, scale: f32,
) -> Vec<Vec<f32>> {
    debug_assert_eq!(dv % W, 0);
    let nt = decay.len() / h;
    let r = HOUSEHOLDER;
    let channels = h * (d + r * (d + dv));
    let blocks: Vec<_> = state.par_chunks_mut(W * d).enumerate().map(|(index, block)| {
        let hd = index * W / dv;
        let j = index * W % dv;
        let mut packed = pack_heads::<W>(block, d);
        let mut result = vec![[0.0; W]; nt];
        for t in 0..nt {
            let e = decay[t * h + hd];
            for row in &mut packed { for x in row { *x *= e; } }
            for step in 0..r {
                let i = (t * r + step) * h + hd;
                let kh = &k[i * d..(i + 1) * d];
                let start = t * channels + h * d * (1 + r) + (step * h + hd) * dv + j;
                let mut delta = crate::ops::head_dots(&packed, kh);
                for lane in 0..W { delta[lane] = (mixed[start + lane] - delta[lane]) * beta[i]; }
                for (row, &v) in packed.iter_mut().zip(kh) {
                    for lane in 0..W { row[lane] += delta[lane] * v; }
                }
            }
            let i = (t * h + hd) * d;
            result[t] = crate::ops::head_dots(&packed, &q[i..i + d]).map(|v| v * scale);
        }
        for (i, row) in packed.iter().enumerate() {
            for lane in 0..W { block[lane * d + i] = row[lane]; }
        }
        result
    }).collect();
    (0..nt).map(|t| blocks.iter().flat_map(|b| b[t]).collect()).collect()
}

fn rows_of(v: &[Vec<f32>]) -> Vec<&[f32]> { v.iter().map(|x| x.as_slice()).collect() }

/// Several matrices, each on its own activations: one GPU round trip when they are all in VRAM. One flat,
/// token-major vector per matrix.
fn proj_x(jobs: &[(&Mat, &[&[f32]])]) -> Vec<Vec<f32>> {
    let mut x = Vec::new();
    for (_, xs) in jobs { for r in *xs { x.extend_from_slice(r); } }
    let y = matvec_rows_many(&jobs.iter().map(|(m, xs)| (**m, xs.len())).collect::<Vec<_>>(), &x);
    let mut at = 0;
    jobs.iter().map(|(m, xs)| { at += xs.len() * m.rows; y[at - xs.len() * m.rows..at].to_vec() }).collect()
}

/// Several matrices applied to the same activations.
fn proj(ms: &[&Mat], xs: &[&[f32]]) -> Vec<Vec<f32>> {
    if xs.len() >= 16 && let Some(dev) = crate::deepseek::mat::dev::get()
        && let Some(y) = dev.lock().unwrap().nemo_projections(ms, xs) { return y; }
    proj_x(&ms.iter().map(|m| (*m, xs)).collect::<Vec<_>>())
}

/// The blocks of an on-card chunk's attention rows (`ChunkDev::att`), floats a token: q, k, v, indexer key, indexer
/// query, indexer weights (the projections), then the attention's output, which the output projection reads.
fn att_widths(cfg: &NemoConfig) -> [usize; 7] {
    let q = cfg.n_head * cfg.head_dim;
    [q, cfg.head_dim, cfg.head_dim, cfg.idx_dim, cfg.idx_heads * cfg.idx_dim, cfg.idx_heads, q]
}

fn round_f16(x: &[f32]) -> impl Iterator<Item = f32> + '_ { x.iter().map(|&v| f16::from_f32(v).to_f32()) }

/// The model's rows on the card go with it.
impl Drop for NemoModel<'_> {
    fn drop(&mut self) {
        // Its worker and its planned copies read the experts' pages, which `pins` and `_homes` release after this.
        self.route_drop();
        crate::deepseek::mat::forget_rows(&self.card_keys());
        let lend = self.lend.get_mut().unwrap_or_else(|e| e.into_inner()).take();
        if lend.is_some() && let Some(d) = crate::deepseek::mat::dev::opened() {
            // After a panic (a lost device) the lock is poisoned: a second one here would abort the process.
            let mut d = d.lock().unwrap_or_else(|e| e.into_inner());
            // The staging's slots go back to the arena without waiting for the card: its copies must have run.
            if let Some(p) = d.parts.first() { let _ = p.be.sync(); }
            drop(lend);
            d.forget_lent();
        }
        // The memory of the down experts by column goes with the model: no copy may still read it, and the cache must not find
        // its addresses again.
        if self.down_by_column() && let Some(d) = crate::deepseek::mat::dev::opened() {
            let mut d = d.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = d.parts.first() { let _ = p.be.sync(); }
            for b in &self._homes { d.forget_memory(b.addr() as usize, b.addr() as usize + b.len()); }
        }
    }
}

/// A prompt's hold on the expert cache, after Basalt's prompt path (src/models/mistral5/prompt.hpp): at the prompt's
/// start the cache lends the VRAM of its least recently used slots, evenly over the MoE layers, until two layers'
/// staging of the experts off the card fits; per chunk each MoE layer's off-card experts (all of them, whatever the
/// router picks) are copied from the arena into one half of the staging in one batch on the transfer queue, two layers
/// ahead; the experts of a layer wait for their layer's copy. When decode resumes, the slots come back and the room
/// left takes the experts the prompt used most (`lend_end`).
pub(super) struct Lend {
    /// The staging's buffers beyond the lent slots, which the cache takes as slots after the prompt.
    spare: Vec<crate::backend::Buf>,
    /// MoE layer index of each layer.
    moe: Vec<Option<usize>>,
    /// Per MoE layer and expert, the (up, down) weights' device addresses: its VRAM slots or its staging.
    at: Vec<Vec<(u64, u64)>>,
    /// Per MoE layer, its copies (address and bytes in the experts' host memory, staging).
    copies: Vec<Vec<(usize, usize, u64)>>,
    /// Per MoE layer, the transfer-queue mark of its copy; per staging half, the compute mark after its last reader.
    copied: Vec<usize>,
    done: [usize; 2],
    /// Per MoE layer and expert, the tokens routed to it in this prompt.
    uses: Vec<Vec<u32>>,
    /// The expert matrices in the cache and the bytes its arena had before the loan.
    was: (usize, usize),
}

impl<'a> NemoModel<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> { Self::with_arena(g, if g.moe.arena { usize::MAX } else { 0 }) }

    /// `new` with at most `arena` bytes of routed experts in host memory the GPU copies from (`expert_homes`).
    pub fn with_arena(g: &'a Gguf, arena: usize) -> Result<Self> {
        let cfg = NemoConfig::from_gguf(g)?;
        // `Mat::load` puts a matrix in VRAM when the GPU path is open (STRATA_DS_GPU=1); the routed experts stay mapped.
        let packs = std::cell::RefCell::new(Packs::default());
        let m = |il: usize, n: &str| load(g, &format!("blk.{il}.{n}.weight"), &packs);
        let v = |il: usize, n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
        let asked = chunk_asked();
        // Plain weights that do not fit beside the reserve of a chunk that may be halved take of it: without them in VRAM
        // no chunk runs on the card.
        if card_prompt() && !matches!(asked, Chunk::Fixed(_)) && let Some(d) = crate::deepseek::mat::dev::get() {
            let plain: usize = g.tensors.values().filter(|t| !t.name.contains("_exps") && t.name != "token_embd.weight").map(|t| {
                let n = g.bytes(t).len();
                // Rounded to MXFP8 (`repack_fp8`), a matrix takes 33 bytes for 64.
                if t.ty == 30 && std::env::var_os("STRATA_NEMO_NOFP8").is_none() && fp8_rounds(g, &t.name) { n / 64 * 33 } else { n }
            }).sum();
            let give = asked.reserved(lends_here(g.moe.arena), cfg.n_ctx).saturating_sub(asked.sizes(true).1);
            d.lock().unwrap().reserve_give(plain, give * crate::deepseek::mat::CHUNK_TOKEN);
        }
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let mixer = if cfg.recurrent(il) {
                Mixer::Gdp {
                    q: m(il, "attn_q")?, k: m(il, "attn_k")?, v: m(il, "attn_v")?, o: m(il, "attn_output")?, gate: m(il, "attn_gate")?,
                    alpha: m(il, "ssm_alpha")?, beta: m(il, "ssm_beta")?,
                    conv: v(il, "ssm_conv1d.weight")?, a: v(il, "ssm_a.weight")?, dt_b: v(il, "ssm_dt.bias")?, norm: v(il, "ssm_norm.weight")?,
                }
            } else {
                Mixer::Attn {
                    q: m(il, "attn_q")?, k: m(il, "attn_k")?, v: m(il, "attn_v")?, o: m(il, "attn_output")?,
                    idx_k: m(il, "indexer.attn_k")?, idx_q: m(il, "indexer.attn_q_b")?, idx_w: m(il, "indexer.proj")?,
                    q_norm: (v(il, "indexer.q_norm.weight")?, v(il, "indexer.q_norm.bias")?),
                    k_norm: (v(il, "indexer.k_norm.weight")?, v(il, "indexer.k_norm.bias")?),
                }
            };
            let ffn = if cfg.n_ff_exp[il] > 0 {
                Some((v(il, "ffn_norm.weight")?, hc(g, il, "ffn")?, Ffn::Moe {
                    read_route: v(il, "hc_moe_read.weight")?, pre_norm: v(il, "ffn_pre_exp_norm.weight")?,
                    gate_inp: m(il, "ffn_gate_inp")?, bias: v(il, "exp_probs_b.bias")?,
                    lat_down: m(il, "ffn_latent_down")?, lat_up: m(il, "ffn_latent_up")?, routed_norm: v(il, "ffn_routed_norm.weight")?,
                    up_exps: m(il, "ffn_up_exps")?, down_exps: m(il, "ffn_down_exps")?,
                    up_sh: m(il, "ffn_up_shexp")?, down_sh: m(il, "ffn_down_shexp")?,
                }))
            } else if cfg.n_ff[il] > 0 {
                Some((v(il, "ffn_norm.weight")?, hc(g, il, "ffn")?, Ffn::Dense { up: m(il, "ffn_up")?, down: m(il, "ffn_down")? }))
            } else {
                None
            };
            layers.push(Layer { attn_norm: v(il, "attn_norm.weight")?, hc_attn: hc(g, il, "attn")?, mixer, ffn });
        }
        let channels = cfg.n_group * (cfg.d_state + HOUSEHOLDER * (cfg.d_state + cfg.d_value));
        let rec = (0..cfg.n_layer).map(|il| if cfg.recurrent(il) {
            Rec { conv: vec![0.0; (cfg.d_conv - 1) * channels], state: vec![0.0; cfg.n_group * cfg.d_value * cfg.d_state] }
        } else { Rec::default() }).collect();
        let out_w = load(g, "output.weight", &packs)?;
        let mut homes = if arena > 0 { expert_homes(g, &mut layers, arena) } else { vec![] };
        let Columns { mem, mut moved } = if homes.is_empty() { column_homes(g, &mut layers.iter_mut().enumerate().collect::<Vec<_>>(), cfg.n_expert) } else { Columns::default() };
        // An MTP head in the same file follows the trunk (`attach_mtp`), and registers what it keeps.
        if !moved.is_empty() && let Some(t) = g.tensors.get(&format!("blk.{}.ffn_down_exps.weight", cfg.n_layer)) { moved.push(g.bytes(t).as_ptr() as usize); }
        // On the card's prompt path the expert cache's slots go in an arena (`Dev::tier_open`): the attention's rows take room
        // from its end, and with every expert in host memory the card copies from a prompt borrows it (`lend_begin`).
        let moe: Vec<_> = layers.iter().filter_map(|l| match &l.ffn { Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) => Some((up_exps, down_exps)), _ => None }).collect();
        // On HIP the mapped file is that memory, once its pages are registered.
        let pins = pin_experts(g, &moved);
        let dma = lends_here(false) && card_prompt() && crate::deepseek::mat::dev::get().is_some_and(|d| {
            let d = d.lock().unwrap();
            d.parts.len() == 1 && moe.iter().all(|m| d.parts[0].be.host_is_pinned(m.0.data) && d.parts[0].be.host_is_pinned(m.1.data))
        });
        let homed = dma || fast() && !moe.is_empty() && homes.len() == 2 * moe.len();
        if homed && !dma && card_prompt() { note_no_transfer_queue(); }
        crate::deepseek::mat::dev::tier_plan(match moe.first() {
            Some((u, d)) if card_prompt() => {
                let size = |m: &Mat| (m.data.len() / cfg.n_expert).next_multiple_of(256);
                if size(u) == size(d) { size(u) } else { size(u) + size(d) }
            }
            _ => 0,
        }, homed);
        // The reserve was sized for a loan (`--arena`) there is not: the chunk's buffers need room of their own.
        let owed = asked.reserved(false, cfg.n_ctx).saturating_sub(asked.reserved(lends_here(g.moe.arena), cfg.n_ctx));
        if card_prompt() && !homed && owed > 0 && let Some(d) = crate::deepseek::mat::dev::get() {
            d.lock().unwrap().reserve_take(owed * crate::deepseek::mat::CHUNK_TOKEN);
        }
        if let Chunk::Dynamic(max) = asked {
            if !card_prompt() {
                crate::say!("prefill chunk: dynamic needs STRATA_NEMO_FAST=1 on Vulkan or HIP, this load runs a {MIN_CHUNK} token chunk");
            } else if homed {
                crate::say!("prefill chunk: dynamic, up to {max} tokens for a prompt (STRATA_CHUNK_MAX bounds it)");
            } else {
                crate::say!("prefill chunk: dynamic, up to {max} tokens as far as the card has room; with --arena a prompt borrows it from the expert cache");
            }
        }
        let packs = packs.into_inner();
        packs.report("nemochonk");
        let arena_tensors = homes.len();
        homes.extend(mem);
        Ok(NemoModel {
            arena_tensors,
            tok_embd: Mat::load_host(g, "token_embd.weight")?,
            out_norm: vec_f32(g, "output_norm.weight")?,
            out_w,
            head_read: vec_f32(g, "hc_head_read.weight")?,
            kv: vec![Kv::default(); cfg.n_layer],
            rec,
            layers,
            cfg,
            toks: vec![],
            trace: std::env::var("STRATA_DS_TRACE").is_ok(),
            device_moe: crate::deepseek::mat::dev_info().is_some_and(|(backend, ..)| {
                backend != "cuda" || fast() || std::env::var("STRATA_NEMO_CUDA_MOE").as_deref() == Ok("1")
            }),
            fixed: std::env::var_os("STRATA_FIXED_EXPERTS").is_some(),
            held: false,
            held_set: vec![],
            gdev: vec![],
            on_device: false,
            ndev: None,
            cdev: None,
            kvh: None,
            prompt_end: 0,
            prompt_total: 0,
            chunk_found: (0, 0),
            kv_dev: false,
            dev_rows: 0,
            kv_card: false,
            card_rows: 0,
            route: Default::default(),
            force_host: false,
            chk: vec![],
            chk_mid: vec![],
            id: MODELS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            lend: Default::default(),
            split: Default::default(),
            mtp: None,
            rows: vec![],
            all_logits: false,
            uses: Default::default(),
            reseed_due: false,
            pins: pins.into_iter().collect(),
            columns: moved,
            _repacked: packs.boxes,
            homed,
            _homes: homes,
        })
    }

    /// The routed-expert tensors `--arena` moved to host memory the GPU copies from.
    pub fn arena_tensors(&self) -> usize { self.arena_tensors }

    /// Whether the down experts lie by column (`column_homes`).
    pub fn down_by_column(&self) -> bool {
        self.layers.iter().any(|l| matches!(&l.ffn, Some((_, _, Ffn::Moe { down_exps, .. })) if down_exps.ty == crate::quant::GgmlType::MXFP4Cols))
    }

    pub fn reset(&mut self) {
        self.route_rest();
        for r in &mut self.rec { r.conv.fill(0.0); r.state.fill(0.0); }
        self.on_device = false;
        self.kv_dev = false;
        self.dev_rows = 0;
        (self.kv_card, self.card_rows) = (false, 0);
        for k in &mut self.kv { *k = Kv::default(); }
        self.toks.clear();
        self.prompt_total = 0;
        self.chunk_found.1 = 0;
        crate::deepseek::mat::forget_rows(&self.card_keys());
        self.rows.clear();
        if let Some(h) = &mut self.mtp { h.reset(); }
        *self.uses.lock().unwrap() = Default::default();
    }

    /// Snapshot the state after `toks` for `restore` (see `Checkpoint`): the recurrent states come from where they
    /// are current, the device copies or the host's.
    pub fn checkpoint(&self) -> Checkpoint {
        let mut rec = self.rec.clone();
        if self.on_device {
            let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
            for (il, g) in self.gdev.iter().enumerate() {
                let Some(g) = g else { continue };
                (rec[il].conv, rec[il].state) = d.nemo_gdp_get(g, rec[il].conv.len(), rec[il].state.len()).expect("nemochonk: read back a recurrent state");
            }
        }
        Checkpoint { toks: self.toks.clone(), rec, kv_dev: self.kv_dev, head: self.head_state() }
    }

    /// Roll the model back to `c`, taken since its last `reset`: the cache rows past it are dropped (the card's count
    /// as not written from there on), the recurrent states go up again with the next GPU token.
    pub fn restore(&mut self, c: &Checkpoint) {
        let n = c.toks.len();
        assert!(n <= self.toks.len() && self.toks[..n] == c.toks[..], "nemochonk: a checkpoint of another sequence");
        // Steps of the device route past `CTX` keys left their rows on the card only: they come to the host first, so that
        // the cut below leaves `kv` with the checkpoint's rows and nothing reads the dropped ones back later.
        if self.kv_card { self.kv_to_host(); }
        self.toks.truncate(n);
        self.rec.clone_from(&c.rec);
        self.on_device = false;
        // With the rows on the device, `dev_rows` was `n` (`forward_dev`) and its rows below `n` are as they were; the
        // host's may be fewer. Otherwise the host held all `n`.
        let (hd, id) = (self.cfg.head_dim, self.cfg.idx_dim);
        for kv in &mut self.kv { kv.k.truncate(n * hd); kv.v.truncate(n * hd); kv.idx.truncate(n * id); }
        self.kv_dev = c.kv_dev;
        if c.kv_dev { self.dev_rows = n; }
        // The card's caches count rows of the dropped tokens as written: a continuation on the host puts none up, and
        // the next token on the card would read theirs at its positions.
        crate::deepseek::mat::rows_cut(&self.card_keys(), n);
        // The prompt the loan was planned for ends here.
        (self.prompt_end, self.prompt_total) = (n, 0);
        self.chunk_found.1 = 0;
        if let Some(h) = &c.head { self.head_back(h); }
    }

    /// Where attention layer `il` keeps its rows on the card (`attention_prompt`): K and V (`j` 0) and the indexer
    /// keys (`j` 1), apart from every other model's (`id`) and from the address-derived keys of other engines.
    fn card_key(&self, il: usize, j: usize) -> usize { 0x4e43 << 48 | self.id << 24 | il << 1 | j }

    fn card_keys(&self) -> Vec<usize> { self.trunk_rows(0).iter().map(|r| r.0).collect() }

    /// The first `n` rows of attention layer `il` on the card (`Dev::rows_ensure`): its indexer keys, K and V.
    fn layer_rows(&self, il: usize, n: usize) -> [crate::deepseek::mat::dev::RowsAt; 3] {
        let (cfg, k) = (&self.cfg, self.card_key(il, 0));
        [(self.card_key(il, 1), 4 * cfg.idx_dim, false, n), (k, 2 * cfg.head_dim, false, n), (crate::deepseek::mat::dev::v_key(k), 2 * cfg.head_dim, false, n)]
    }

    /// `layer_rows` of every attention layer, the MTP head's (the layer after the last) included: it never holds more rows
    /// than the trunk, so room for the trunk's `n` is room for its own.
    fn trunk_rows(&self, n: usize) -> Vec<crate::deepseek::mat::dev::RowsAt> {
        (0..self.cfg.n_layer).filter(|&il| !self.cfg.recurrent(il)).chain(self.mtp.as_ref().map(|_| self.cfg.n_layer)).flat_map(|il| self.layer_rows(il, n)).collect()
    }

    /// For tests: the address, the rows with memory and the rows written of each of the trunk's caches on the card.
    #[doc(hidden)]
    pub fn card_rows_at(&self) -> Vec<(u64, usize, usize)> {
        let Some(dv) = crate::deepseek::mat::dev::get() else { return vec![] };
        let d = dv.lock().unwrap();
        self.trunk_rows(0).iter().filter_map(|&(key, per, ..)| Some((d.rows_addr(key)?, d.rows_cap(key, per), d.rows_held(key)))).collect()
    }

    /// `Dev::chunk_scratch` of a prompt chunk of `nt` tokens that ends at key `keys`, for this model's indexer and experts.
    fn chunk_scratch(&self, d: &crate::deepseek::mat::dev::Dev, nt: usize, keys: usize) -> usize {
        let (cfg, ne) = (&self.cfg, self.cfg.n_expert);
        let scr = |e: Option<(&Mat, &Mat, usize, usize)>| d.chunk_scratch(nt, keys, cfg.idx_heads, cfg.idx_top_k, e);
        // The most of any layer: a file can mix the experts' types from layer to layer.
        self.layers.iter().filter_map(|l| match &l.ffn {
            Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) => Some(scr(Some((&up_exps.expert_host(0, ne), &down_exps.expert_host(0, ne), ne, cfg.n_used)))),
            _ => None,
        }).max().unwrap_or_else(|| scr(None)).max(match &self.mtp {
            // The head runs after each chunk with its queries and output on the host.
            Some(_) => crate::deepseek::mat::dev::Dev::attn_scratch(nt.min(MIN_CHUNK), keys, cfg.n_head, cfg.head_dim, cfg.idx_heads, cfg.idx_top_k),
            None => 0,
        })
    }

    /// Before a prompt chunk (`nt` 0) or a decode step of `nt` tokens on the card changes anything, after Basalt's
    /// `ensure_positions`: memory for `n` rows of the caches there, and for the step's attention scratch. Experts leave the
    /// cache for it where the card is full (`Dev::rows_ensure`); a prompt's loan ends first, and its chunk buffers go. An
    /// error when the card cannot hold the context: the model is as it was. On a device without memory in portions a
    /// decode step's buffers are renewed here, their rows coming up from the host again; a prompt's are where it uses them.
    fn ensure_positions(&mut self, n: usize, nt: usize) -> Result<()> {
        let rows = if n > 0 { self.trunk_rows(n) } else { vec![] };
        self.ensure_rows(rows, n, nt)
    }

    /// `ensure_positions` for the caches `rows` names, of `n` rows each.
    fn ensure_rows(&mut self, rows: Vec<crate::deepseek::mat::dev::RowsAt>, n: usize, nt: usize) -> Result<()> {
        use crate::deepseek::mat::dev::{self, Dev};
        let Some(dv) = dev::get().filter(|_| !rows.is_empty()) else { return Ok(()) };
        let cfg = &self.cfg;
        let (ctx, scr) = (cfg.n_ctx, if nt > 0 { Dev::attn_scratch(nt, cfg.n_ctx.max(n), cfg.n_head, cfg.head_dim, cfg.idx_heads, cfg.idx_top_k) } else { 0 });
        // Rows or scratch that must grow can push experts out or move them: the route's planned copies come first.
        let grows = { let d = dv.lock().unwrap(); d.rows_short(&rows) || d.scratch_len() < scr };
        if grows { self.route_settle(); }
        let ensure = || dv.lock().unwrap().rows_ensure(&rows, ctx, scr);
        let mut done = ensure();
        if done.is_err() && (nt == 0 || self.lend.lock().unwrap().is_some()) {
            self.lend_end();
            // The chunk buffers and scratch of this prompt, or of one that ended without decode, make room for the rows
            // too: a chunk they no longer fit beside runs on the host path.
            if nt == 0 { dv.lock().unwrap().finish_nemo_chunk(); }
            done = ensure();
        }
        if done? || nt == 0 { return Ok(()); }
        {
            // Without memory in portions the scratch would grow where the attention uses it, in the middle of a queued step.
            // Taken at once, the steps after this one find it and leave the route's planned copies alone.
            let d = dv.lock().unwrap();
            if self.route.built() && d.scratch_len() < scr { d.reserve_scratch(scr); }
            if !d.rows_short(&rows) { return Ok(()); }
        }
        self.kv_to_host();
        self.head_to_host();
        dv.lock().unwrap().rows_renew(&rows).with_context(|| format!("the card has no room for a context of {n} tokens; use a smaller --ctx"))
    }

    /// Before `forward_chunk_dev` of `nt` tokens at `p0`: the loan of the expert cache, planned with room for the
    /// chunk's buffers and the rows, comes first, so the lent slots the staging does not take are free before
    /// anything is allocated.
    fn chunk_ready(&mut self, nt: usize, p0: usize) -> Result<()> {
        self.lend_plan(nt);
        let lent = self.lend.lock().unwrap().is_some();
        self.ensure_positions(if self.gpu_attention() && self.sel_chunk(nt, p0 + nt) { p0 + nt } else { 0 }, 0)?;
        // The rows found no room beside the loan, which ended: it is planned again with them there.
        if lent && self.lend.lock().unwrap().is_none() { self.lend_plan(nt); }
        Ok(())
    }

    /// Whether the next `nt` tokens can run as one chunk on the card: its loan, rows and buffers are there then. If not,
    /// what they took is given back.
    fn chunk_fits(&mut self, nt: usize) -> Result<bool> {
        if nt > MAX_ROWS { return Ok(false); }
        let p0 = self.toks.len();
        self.chunk_ready(nt, p0)?;
        let cfg = &self.cfg;
        let fits = {
            let dv = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
            let rows = if self.cdev.as_ref().is_some_and(|c| c.cap >= nt) { 0 } else { super::dev::ChunkDev::bytes(cfg.n_embd, cfg.n_expert, cfg.latent, cfg.n_used, nt) };
            let floats = nt * crate::deepseek::mat::nemo_gdp_floats(cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER).max(att_widths(cfg).iter().sum());
            // The scratch as the prompt's last chunk needs it, as in `lend_begin`: it grows with the keys.
            dv.chunk_fits(rows, floats, self.chunk_scratch(&dv, nt, self.prompt_end.max(p0 + nt)))
        };
        if fits && self.chunk_buffers(nt, p0).is_some() { return Ok(true); }
        self.lend_end();
        crate::deepseek::mat::dev::get().unwrap().lock().unwrap().finish_nemo_chunk();
        Ok(false)
    }

    /// The chunk size for the next tokens of the prompt, `left` of them: `limit`, halved until the chunk fits on the card
    /// (`chunk_fits`) or it is `min` tokens. Where the weights keep every chunk off the card's path, `min`.
    fn fit_chunk(&mut self, left: usize, mut limit: usize, min: usize) -> Result<usize> {
        if limit <= min || left.min(limit) < gpu_moe_min().max(2) { return Ok(limit); }
        self.open_gdev();
        if self.gdev.is_empty() || self.ndev.is_none() { return Ok(min); }
        while limit > min && !self.chunk_fits(left.min(limit))? {
            let n = left.min(limit);
            while limit > min && limit >= n { limit = (limit / 2).max(min); }
            crate::detail!("nemochonk: no room on the card for a {n}-token prompt chunk");
        }
        Ok(limit)
    }

    /// For tests: the chunk size the last prompt was read with (`fit_chunk`).
    #[doc(hidden)]
    pub fn chunk_size(&self) -> usize { self.chunk_found.0 }

    /// The prompt that the next `prefill` calls read in pieces ends at `end` tokens (a server reads it up to each
    /// checkpoint): the loan of the expert cache leaves room for the rows of all of it, not of the first piece.
    pub fn expect_prompt(&mut self, end: usize) { self.prompt_total = end; }

    /// For tests: the end `expect_prompt` announced, 0 once the prompt is read.
    #[doc(hidden)]
    pub fn prompt_expected(&self) -> usize { self.prompt_total }

    /// For tests: a decode step from here on waits for a layer's mixer before it reads the router (`NemoDev::ahead`), as on a
    /// backend that cannot signal the host. False when it did so anyway.
    #[doc(hidden)]
    pub fn mixer_first(&mut self) -> bool {
        self.open_gdev();
        self.ndev.as_mut().is_some_and(|nd| nd.ahead.take().is_some())
    }

    /// Dump or print `v`, token-major (`llama.cpp` layout), when tracing is on.
    fn tr(&self, name: &str, il: i32, v: &[f32]) {
        if let Ok(dir) = std::env::var("STRATA_DS_DUMP").or_else(|_| std::env::var("STRATA_DUMP")) {
            use std::io::Write;
            let fname = if il < 0 { format!("{dir}/{name}.f32") } else { format!("{dir}/{name}-{il}.f32") };
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::OpenOptions::new().create(true).append(true).open(fname).unwrap().write_all(&bytes).unwrap();
        }
        if self.trace {
            let n = v.len();
            let f = |i: usize| format!("{:12.4}", v[i]);
            eprintln!("TRACE {name}-{il} [{} {} {} ... {} {} {}] sum={:.6}", f(0), f(1), f(2), f(n - 3), f(n - 2), f(n - 1), v.iter().sum::<f32>());
        }
    }

    fn dumping(&self) -> bool { self.trace || std::env::var_os("STRATA_DS_DUMP").or_else(|| std::env::var_os("STRATA_DUMP")).is_some() }

    /// A block's input: the streams weighted by `w`, then RMS-normed with `norm`.
    fn read(&self, xs: &[Vec<f32>], w: &[f32], norm: &[f32]) -> Vec<Vec<f32>> {
        let n = self.cfg.n_embd;
        xs.par_iter().map(|x| {
            let sum: Vec<f32> = (0..n).map(|e| (0..3).map(|s| w[s] * x[s * n + e]).sum()).collect();
            let mut out = vec![0f32; n];
            rms_norm_w(&sum, norm, self.cfg.eps, &mut out);
            out
        }).collect()
    }

    /// A block's output goes back: the streams are mixed, and each gets `write[s]` times the update.
    fn write(&self, xs: &mut [Vec<f32>], h: &Hc, upd: &[Vec<f32>]) {
        let n = self.cfg.n_embd;
        xs.par_iter_mut().zip(upd).for_each(|(x, u)| {
            let old = x.clone();
            for o in 0..3 {
                for e in 0..n {
                    x[o * n + e] = (0..3).map(|i| h.mix[o * 3 + i] * old[i * n + e]).sum::<f32>() + h.write[o] * u[e];
                }
            }
        });
    }

    /// The streams of every token in llama.cpp's layout: token, embedding, stream.
    fn streams_ref_layout(&self, xs: &[Vec<f32>]) -> Vec<f32> {
        let n = self.cfg.n_embd;
        xs.iter().flat_map(|x| (0..n).flat_map(move |e| (0..3).map(move |s| x[s * n + e]))).collect()
    }

    /// Open the device copies of the recurrent layers on the first call. Empty (and the CPU path for good) without a
    /// GPU, with `STRATA_NEMO_NOGDP` set, or when a recurrent layer's matrices are not all in VRAM.
    fn open_gdev(&mut self) {
        if !self.gdev.is_empty() || std::env::var_os("STRATA_NEMO_NOGDP").is_some() { return; }
        let Some(d) = crate::deepseek::mat::dev::get() else { return };
        let d = d.lock().unwrap();
        let cuda = d.info().0 == "cuda";
        if cuda {
            if !fast()
                || self.cfg.d_state != 128 || self.cfg.d_value != 64 || HOUSEHOLDER != 3 { return; }
        } else if !matches!(d.info().0, "vulkan" | "hip") { return; }  // the other backends keep the recurrent state on the host
        let cfg = &self.cfg;
        let (h, dv, r) = (cfg.n_group, cfg.d_value, HOUSEHOLDER);
        let ch = h * (cfg.d_state + r * (cfg.d_state + dv));
        // With an MTP head the layer takes a token and its draft together and keeps the state between them. The last 16 h
        // floats: the scan's records (`Dev::nemo_gdp_dev`).
        let pair = self.mtp.is_some();
        let work = (cfg.n_embd + 2 * ch + h + r * h + 2 * h * dv + cfg.n_embd) * if pair { super::dev::ROWS } else { 1 } + 16 * h;
        let mut out = vec![];
        for (il, l) in self.layers.iter().enumerate() {
            let Mixer::Gdp { q, k, v, o, gate, alpha, beta, conv, a, dt_b, norm } = &l.mixer else { out.push(None); continue };
            if [q, k, v, o, gate, alpha, beta].iter().any(|m| d.part_of(m) != Some(0) || m.gpu == Some(crate::deepseek::mat::dev::STAGED)) { return; }
            match d.nemo_gdp_new(conv, a, dt_b, norm, self.rec[il].conv.len(), self.rec[il].state.len(), work, pair) {
                Some(g) => out.push(Some(g)),
                None => return,
            }
        }
        self.gdev = out;
        // The attention and residual stream kernels are still Vulkan-only.
        if !cuda { self.ndev = self.build_ndev(&d); }
    }

    /// The device streams, norms and caches of the all-device decode; None unless every attention layer's matrices and the
    /// output head are in VRAM.
    fn build_ndev(&self, d: &crate::deepseek::mat::dev::Dev) -> Option<super::dev::NemoDev> {
        use super::dev::{self as nd, DevFfn, DevKv, DevLayer};
        if std::env::var_os("STRATA_NEMO_NODEV").is_some() { return None; }
        let cfg = &self.cfg;
        let n = cfg.n_embd;
        let ok = |m: &Mat| m.gpu.is_some() && m.gpu != Some(crate::deepseek::mat::dev::STAGED);
        if !ok(&self.out_w) { return None; }
        let mut layers = vec![];
        for l in &self.layers {
            let kv = match &l.mixer {
                Mixer::Attn { q, k, v, o, idx_k, k_norm, q_norm, .. } => {
                    if ![q, k, v, o, idx_k].iter().all(|m| ok(m)) { return None; }
                    Some(DevKv { kc: nd::zeros(d, nd::CTX * cfg.head_dim)?, vc: nd::zeros(d, nd::CTX * cfg.head_dim)?, ic: nd::zeros(d, nd::CTX * cfg.idx_dim)?,
                                 nw: nd::upload(d, &k_norm.0)?, nb: nd::upload(d, &k_norm.1)?, qw: nd::upload(d, &q_norm.0)?, qb: nd::upload(d, &q_norm.1)? })
                }
                Mixer::Gdp { .. } => None,
            };
            let ffn = match &l.ffn {
                Some((norm, h, f)) => {
                    let route = match f { Ffn::Moe { read_route, pre_norm, .. } => Some((nd::upload(d, read_route)?, nd::upload(d, pre_norm)?)), _ => None };
                    let rnorm = match f { Ffn::Moe { routed_norm, .. } => Some(nd::upload(d, routed_norm)?), _ => None };
                    let bias = match f { Ffn::Moe { bias, .. } => Some(nd::upload(d, bias)?), _ => None };
                    Some(DevFfn { norm: nd::upload(d, norm)?, hc: nd::hc_buf(d, &h.read, &h.write, &h.mix)?, route, rnorm, bias })
                }
                None => None,
            };
            layers.push(DevLayer { attn_norm: nd::upload(d, &l.attn_norm)?, attn_hc: nd::hc_buf(d, &l.hc_attn.read, &l.hc_attn.write, &l.hc_attn.mix)?, ffn, kv });
        }
        let head = match &self.mtp { Some(h) => { let (l, x) = h.dev(d)?; layers.push(l); Some(x) } None => None };
        let nt = if self.mtp.is_some() { nd::ROWS } else { 1 };
        // The widest up matrix that runs in `hid`.
        let hid = self.layers.iter().chain(self.mtp.as_ref().map(|h| &h.layer)).map(|l| match &l.ffn { Some((_, _, Ffn::Dense { up, .. } | Ffn::Moe { up_sh: up, .. })) => up.rows, None => 1 }).max().unwrap_or(1);
        Some(nd::NemoDev {
            n, xs: nd::zeros(d, 3 * n * nt)?, cur: nd::zeros(d, n * nt)?, fin: nd::zeros(d, 2 * n * nt)?, upd: nd::zeros(d, n * nt)?,
            hid: nd::zeros(d, hid * nt)?, shared: nd::zeros(d, n * nt)?, sums: nd::zeros(d, cfg.latent * nt)?, normed: nd::zeros(d, cfg.latent * nt)?,
            q: nd::zeros(d, cfg.n_head * cfg.head_dim * nt)?, k: nd::zeros(d, cfg.head_dim * nt)?, v: nd::zeros(d, cfg.head_dim * nt)?, ik: nd::zeros(d, cfg.idx_dim * nt)?,
            iq: nd::zeros(d, cfg.idx_heads * cfg.idx_dim * nt)?, iw: nd::zeros(d, cfg.idx_heads * nt)?,
            att: nd::zeros(d, cfg.n_head * cfg.head_dim * nt)?, logits: nd::zeros(d, cfg.n_vocab * nt)?,
            head_read: nd::upload(d, &self.head_read)?, out_norm: nd::upload(d, &self.out_norm)?, ahead: nd::Ahead::new(d, nt * (cfg.n_expert + cfg.latent + n)), layers, head,
        })
    }

    fn attn_dims(&self) -> super::dev::AttnDims {
        super::dev::AttnDims { nh: self.cfg.n_head, hd: self.cfg.head_dim, id: self.cfg.idx_dim, ih: self.cfg.idx_heads, top: self.cfg.idx_top_k }
    }

    /// The host `kv` is current (rows `0..dev_rows` come back from the device, or the rows past its own from the card's
    /// caches after steps of the device route there).
    fn kv_to_host(&mut self) {
        if self.kv_card {
            let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
            let (hd, id) = (self.cfg.head_dim, self.cfg.idx_dim);
            for il in 0..self.layers.len() {
                if self.cfg.recurrent(il) { continue; }
                let (ikey, kvkey) = (self.card_key(il, 1), self.card_key(il, 0));
                let kv = &mut self.kv[il];
                let (k, v, idx) = d.kv_rows_back(ikey, kvkey, kv.k.len() / hd, self.card_rows, hd, id).expect("nemochonk: read back the card's K/V rows");
                kv.k.extend(k);
                kv.v.extend(v);
                kv.idx.extend(idx);
            }
            self.kv_card = false;
        }
        if !self.kv_dev { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let nd = self.ndev.as_ref().unwrap();
        for il in 0..self.layers.len() {
            if nd.layers[il].kv.is_none() { continue; }
            let (k, v, idx) = nd.kv_down(&d, il, self.dev_rows, self.attn_dims()).expect("nemochonk: read back a K/V cache");
            self.kv[il] = Kv { k, v, idx, sparse: None };
        }
        self.kv_dev = false;
    }

    /// The device caches are current: `rows` rows of the host `kv` go up.
    fn kv_to_device(&mut self, rows: usize) {
        if self.kv_dev { return; }
        self.kv_to_host();
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let nd = self.ndev.as_ref().unwrap();
        for il in 0..self.layers.len() {
            if nd.layers[il].kv.is_none() { continue; }
            let kv = &self.kv[il];
            assert_eq!(kv.k.len(), rows * self.cfg.head_dim, "nemochonk: host K cache rows");
            nd.kv_up(&d, il, &kv.k, &kv.v, &kv.idx).expect("nemochonk: upload a K/V cache");
        }
        self.kv_dev = true;
        self.dev_rows = rows;
    }

    /// Make the host `rec` current (a CPU forward follows a run of GPU tokens).
    fn rec_to_host(&mut self) {
        if !self.on_device { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        for (il, g) in self.gdev.iter().enumerate() {
            let Some(g) = g else { continue };
            let (c, s) = d.nemo_gdp_get(g, self.rec[il].conv.len(), self.rec[il].state.len()).expect("nemochonk: read back a recurrent state");
            self.rec[il].conv = c;
            self.rec[il].state = s;
        }
        self.on_device = false;
    }

    /// Make the device copies current (GPU tokens follow a CPU forward).
    fn rec_to_device(&mut self) {
        if self.on_device { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        for (il, g) in self.gdev.iter().enumerate() {
            let Some(g) = g else { continue };
            d.nemo_gdp_set(g, &self.rec[il].conv, &self.rec[il].state).expect("nemochonk: upload a recurrent state");
        }
        self.on_device = true;
    }

    /// `gdp_gpu` next to the CPU `gdp` on a copy of the same state: prints the relative error of the layer's output and of
    /// the state it leaves. Returns the GPU's output.
    fn gdp_checked(&self, il: usize, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let (cl, sl) = (self.rec[il].conv.len(), self.rec[il].state.len());
        let g = self.gdev[il].as_ref().unwrap();
        let (c0, s0) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let mut rec = Rec { conv: c0, state: s0 };
        let want = self.gdp(il, curs, &mut rec).pop().unwrap();
        let got = self.gdp_gpu(il, &curs[0]);
        let (c1, s1) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let rel = |a: &[f32], b: &[f32]| { let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2))); (n / d.max(1e-30)).sqrt() };
        eprintln!("CHECK gdp layer {il}: out {:.2e} state {:.2e} conv {:.2e}", rel(&got, &want), rel(&s1, &rec.state), rel(&c1, &rec.conv));
        vec![got]
    }

    /// One token through recurrent layer `il` on the GPU, one round trip.
    fn gdp_gpu(&self, il: usize, cur: &[f32]) -> Vec<f32> { self.gdp_step_gpu(il, cur, 1) }

    /// `nt` tokens (rows of `cur`) through recurrent layer `il` on the GPU, one round trip. Two: the state after the first
    /// is kept (`rec_restore`).
    fn gdp_step_gpu(&self, il: usize, cur: &[f32], nt: usize) -> Vec<f32> {
        let Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        d.nemo_gdp_step(self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, cur, nt, nt > 1, cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER, cfg.eps, 1e-6, cfg.decay_min)
            .expect("nemochonk: recurrent layer on the GPU")
    }

    /// The device's recurrent states go back to after the first token of the last pair.
    fn rec_restore(&mut self) {
        debug_assert!(self.on_device);
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        for g in self.gdev.iter().flatten() { d.nemo_gdp_restore(g).expect("nemochonk: restore a recurrent state"); }
    }

    /// A chunk of tokens through recurrent layer `il` on the GPU, a round trip per `MIN_CHUNK` tokens (state and conv
    /// state stay on the device): a larger `--chunk` that did not fit on the card must not need its scratch here.
    fn gdp_chunk_gpu(&self, il: usize, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        curs.chunks(MIN_CHUNK).flat_map(|c| self.gdp_piece_gpu(il, c)).collect()
    }

    fn gdp_piece_gpu(&self, il: usize, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let x = curs.concat();
        let t0 = std::time::Instant::now();
        let Some(y) = d.nemo_gdp_chunk(self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, &x, curs.len(), cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER, cfg.eps, cfg.decay_min) else {
            // The projections fit but their chunk scratch may not. Keep the device
            // state current for the next chunk or decode. CPU projections can lock d.
            let g = self.gdev[il].as_ref().unwrap();
            let (conv, state) = d.nemo_gdp_get(g, self.rec[il].conv.len(), self.rec[il].state.len())
                .expect("nemochonk: read recurrent state for host prefill");
            drop(d);
            let mut rec = Rec { conv, state };
            let out = self.gdp(il, curs, &mut rec);
            crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_set(g, &rec.conv, &rec.state)
                .expect("nemochonk: upload recurrent state after host prefill");
            return out;
        };
        CORE_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        y.chunks_exact(o.rows).map(|c| c.to_vec()).collect()
    }

    /// `gdp_chunk_gpu` next to the CPU `gdp` on a copy of the same state (`STRATA_NEMO_CHECK_GDP`): prints the relative errors.
    fn gdp_chunk_checked(&self, il: usize, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let (cl, sl) = (self.rec[il].conv.len(), self.rec[il].state.len());
        let g = self.gdev[il].as_ref().unwrap();
        let (c0, s0) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let mut rec = Rec { conv: c0, state: s0 };
        let want = self.gdp(il, curs, &mut rec);
        let got = self.gdp_chunk_gpu(il, curs);
        let (c1, s1) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let rel = |a: &[f32], b: &[f32]| { let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2))); (n / d.max(1e-30)).sqrt() };
        eprintln!("CHECK gdp chunk of {} layer {il}: out {:.2e} state {:.2e} conv {:.2e}", curs.len(), rel(&got.concat(), &want.concat()), rel(&s1, &rec.state), rel(&c1, &rec.conv));
        got
    }

    /// An error when the card has no room for the token's rows (`ensure_positions`); the model is as before it.
    pub fn step(&mut self, tok: u32) -> Result<Vec<f32>> {
        let logits = self.forward(&[tok], true);
        if logits.is_ok() { self.head_catch_up(); } else { self.head_undo(); }
        logits
    }

    /// Run `toks` through the model; logits only for the last one. They go in chunks of the size asked for (`Chunk`; a
    /// tensor dump without a fixed one takes the prompt whole). On the card's path a size that is not fixed is halved for
    /// the rest of the prompt where the card has no room for it (`fit_chunk`).
    /// An error when the card has no room for the rows of a chunk: the model holds the chunks before it (`toks`).
    pub fn prefill(&mut self, toks: &[u32]) -> Result<Vec<f32>> {
        let card = card_prompt() && !self.dumping() && !self.force_host;
        let asked = chunk_asked();
        let (mut limit, min) = if self.dumping() && !matches!(asked, Chunk::Fixed(_)) { (usize::MAX, usize::MAX) } else { asked.sizes(card) };
        let mut done = 0;
        self.reseed_due = false;
        self.prompt_end = (self.toks.len() + toks.len()).max(self.prompt_total);
        if self.toks.len() + toks.len() >= self.prompt_total { self.prompt_total = 0; }
        // Room that other programs gave back since the last prompt goes to the experts again.
        if !self.held && let Some(d) = crate::deepseek::mat::dev::opened() { d.lock().unwrap().tier_regrow(); }
        let even = card && self.homed && !matches!(asked, Chunk::Fixed(_)) && lends_here(false);
        if even && asked == Chunk::Unset { limit = LENT_CHUNK; }
        // A server's next piece of the same prompt keeps the size found for the one before.
        if self.chunk_found.1 == self.prompt_end { limit = limit.min(self.chunk_found.0); }
        while done < toks.len() {
            let mut n = (toks.len() - done).min(limit);
            // A loan taken for smaller chunks (a server's warm-up, an earlier prompt not followed by decode) was planned
            // without room for these chunk's buffers: it ends, and the loan is planned again.
            if self.cdev.as_ref().is_some_and(|c| c.cap < n) && self.lend.lock().unwrap().is_some() {
                self.lend_end();
            }
            if card {
                let left = toks.len() - done;
                let size = |limit: usize| if even { even_chunk(left, limit, lend_min()) } else { left.min(limit) };
                // The chunk that runs is the one that was found to fit: a smaller limit can divide the rest differently.
                loop {
                    n = size(limit);
                    // A chunk too small to copy every expert for streams the chosen ones through the slots.
                    if even && n < lend_min() && self.lend.lock().unwrap().is_some() { self.lend_end(); }
                    limit = self.fit_chunk(n, limit, min)?;
                    if size(limit) == n { break; }
                }
                if self.chunk_found != (limit, self.prompt_end) { crate::detail!("nemochonk: prompt chunks of {limit} tokens"); }
            }
            self.chunk_found = (limit, self.prompt_end);
            let last = done + n == toks.len();
            let out = self.forward(&toks[done..done + n], last)?;
            self.head_catch_up();
            done += n;
            if last {
                // A server's prompt goes on in its next piece, and one that borrows the cache first gives the slots back
                // (`lend_end`).
                if self.prompt_total == 0 {
                    self.reseed_due = self.lend.lock().unwrap().is_some();
                    if !self.reseed_due { self.reseed_experts(); }
                }
                self.hold_experts();
                return Ok(out);
            }
            crate::term::prefilled(n);
        }
        Ok(vec![])
    }

    /// With `--fixed-experts`, settles which experts are in VRAM: fills the room the first prompt left, then keeps the
    /// placement for the life of the model. Runs after the first `prefill`; `serve` also calls it before its first
    /// request, for `STRATA_WARMUP=0`. Does nothing without the flag.
    pub fn hold_experts(&mut self) {
        if !self.fixed || self.held { return; }
        self.route_rest();
        // A prompt on the card may still hold the slots.
        self.lend_end();
        // The device copies of the recurrent layers come first, as in a prompt: the experts get what is left.
        self.open_gdev();
        // Fast mode's K/V rows on the card grow with the context, at the cost of experts: here all of it comes first.
        if card_prompt() && self.gpu_attention() && let Err(e) = self.ensure_positions(self.cfg.n_ctx, if self.mtp.is_some() { super::dev::ROWS } else { 1 }) {
            crate::say!("--fixed-experts: a longer context can still take the room of experts: {e:#}");
        }
        let ne = self.cfg.n_expert;
        // Expert by expert across the layers, the MTP head's included, so that no layer is left without.
        'fill: for e in 0..ne {
            for l in self.layers.iter().chain(self.mtp.as_ref().map(|h| &h.layer)) {
                let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &l.ffn else { continue };
                if crate::deepseek::mat::budget_left() < (up_exps.data.len() + down_exps.data.len()) / ne { break 'fill; }
                up_exps.expert_opt(e, ne, false);
                down_exps.expert_opt(e, ne, false);
            }
        }
        self.held = true;
        self.held_set = crate::deepseek::mat::dev::get().map_or(vec![], |d| {
            let d = d.lock().unwrap();
            let moe = self.layers.iter().chain(self.mtp.as_ref().map(|h| &h.layer)).enumerate().filter_map(|(il, l)| match &l.ffn { Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) => Some((il, up_exps, down_exps)), _ => None });
            moe.flat_map(|(il, up, down)| (0..ne).map(move |e| (il, up, down, e))).filter(|&(_, up, down, e)| d.resident(up.expert_host(e, ne).data) && d.resident(down.expert_host(e, ne).data))
                .map(|(il, _, _, e)| (il, e)).collect()
        });
    }

    /// Expert `e`'s two matrices with their VRAM slots. A miss takes free room, and has no slot when there is none.
    /// Once `held`, a miss takes nothing, and an expert with one matrix in VRAM counts as a miss.
    fn cached_expert<'m>(&self, up_exps: &Mat<'m>, down_exps: &Mat<'m>, e: usize) -> (Mat<'m>, Mat<'m>) {
        let ne = self.cfg.n_expert;
        if self.held {
            let (up, down) = (up_exps.expert_host(e, ne), down_exps.expert_host(e, ne));
            let resident = crate::deepseek::mat::dev::get().is_some_and(|d| {
                let d = d.lock().unwrap();
                d.resident(up.data) && d.resident(down.data)
            });
            if !resident { return (up, down); }
        }
        (up_exps.expert_opt(e, ne, false), down_exps.expert_opt(e, ne, false))
    }

    /// After a prompt: the expert cache takes the experts the prompt used most (`Dev::reseed`), so decode starts with
    /// them instead of whatever the first chunk touched first. A prompt that borrowed the cache does so once it is given
    /// back, with the first token of the reply. `STRATA_NEMO_RESEED` caps the experts copied (0: off);
    /// `STRATA_NEMO_NOADMIT` and `--fixed-experts` keep the cache as it is.
    fn reseed_experts(&self) {
        let max: usize = std::env::var("STRATA_NEMO_RESEED").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
        let (uses, nt) = std::mem::take(&mut *self.uses.lock().unwrap());
        if self.fixed || max == 0 || nt < 64.0 || std::env::var_os("STRATA_NEMO_NOADMIT").is_some() { return; }
        let Some(d) = crate::deepseek::mat::dev::get() else { return };
        let (t0, ne) = (std::time::Instant::now(), self.cfg.n_expert);
        let mut all = vec![];
        for il in 0..uses.len() / ne {
            let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &self.layer_at(il).ffn else { continue };
            let mat = |m: Mat<'a>| (m.data, m.ty, m.rows, m.cols, m.scale);
            for e in 0..ne { all.push(([mat(up_exps.expert_host(e, ne)), mat(down_exps.expert_host(e, ne))], uses[il * ne + e] / nt)); }
        }
        // A swap costs about one CPU expert run a few times over: it must save a use in some 50 tokens.
        let n = d.lock().unwrap().reseed(&all, 0.02, max);
        if std::env::var_os("STRATA_DS_PROF").is_some() { eprintln!("PROF reseed: {n} experts in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3); }
    }

    /// `STRATA_NEMO_CHECK_DEV=1`: each all-device decode token is also run on the host path from the same state, and
    /// the logits are compared.
    fn forward(&mut self, toks: &[u32], want: bool) -> Result<Vec<f32>> {
        let p0 = self.toks.len();
        if std::env::var_os("STRATA_NEMO_CHECK_DEV").is_some() && toks.len() == 1 && want && !self.dumping() && !self.force_host {
            self.open_gdev();
            if self.ndev.is_some() && p0 < super::dev::CTX {
                self.rec_to_host();
                self.kv_to_host();
                let (rec, kv) = (self.rec.clone(), self.kv.clone());
                self.force_host = true;
                self.chk.clear();
                self.chk_mid.clear();
                let want_l = self.forward_inner(toks, want)?;
                self.force_host = false;
                self.rec = rec;
                self.kv = kv;
                self.toks.truncate(p0);
                self.on_device = false;
                self.kv_dev = false;
                let got = self.forward_inner(toks, want)?;
                let (num, den) = got.iter().zip(&want_l).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                let top = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|x| x.0).unwrap();
                eprintln!("CHECK dev token {p0}: logits rel err {:.2e}, argmax {} vs {}", (num / den.max(1e-30)).sqrt(), top(&got), top(&want_l));
                return Ok(got);
            }
        }
        self.forward_inner(toks, want)
    }

    fn forward_inner(&mut self, toks: &[u32], want: bool) -> Result<Vec<f32>> {
        self.forward_impl(toks, want, None)
    }

    /// `forward_inner` of a token and its draft, keeping the recurrent state after the first: on the device when it runs there
    /// (`rec_restore`), else in `mid`.
    fn forward_pair(&mut self, toks: &[u32], want: bool, mid: &mut Vec<Rec>) -> Result<Vec<f32>> {
        self.forward_impl(toks, want, Some(mid))
    }

    /// `forward_at`; an error leaves `toks` as they were, like everything else.
    fn forward_impl(&mut self, toks: &[u32], want: bool, mid: Option<&mut Vec<Rec>>) -> Result<Vec<f32>> {
        let p0 = self.toks.len();
        let out = self.forward_at(toks, want, mid);
        if out.is_err() { self.toks.truncate(p0); }
        out
    }

    fn forward_at(&mut self, toks: &[u32], want: bool, mut mid: Option<&mut Vec<Rec>>) -> Result<Vec<f32>> {
        let t0 = std::time::Instant::now();
        let (n, nt) = (self.cfg.n_embd, toks.len());
        let p0 = self.toks.len();
        self.toks.extend_from_slice(toks);
        let dump = self.dumping();
        // One token with no dump: the recurrent layers run on the GPU. Anything else reads the host state.
        if nt == 1 && !dump && !self.force_host { self.open_gdev(); }
        let gpu_gdp = nt == 1 && !dump && !self.force_host && !self.gdev.is_empty();
        // A prompt chunk: the recurrent layers run on the GPU too, their state staying there.
        if nt > 1 && !dump && !self.force_host && std::env::var_os("STRATA_NEMO_NOGDPCHUNK").is_none() { self.open_gdev(); }
        let gpu_chunk = nt > 1 && !dump && !self.force_host && !self.gdev.is_empty() && std::env::var_os("STRATA_NEMO_NOGDPCHUNK").is_none();
        // A matrix not in VRAM, or no device state for a layer: the recurrent layers of the chunk run on the CPU.
        if nt >= gpu_moe_min() && !dump && !self.force_host && self.gdev.is_empty()
            && std::env::var_os("STRATA_NEMO_NOGDPCHUNK").is_none() && std::env::var_os("STRATA_NEMO_NOGDP").is_none() { cpu_fallback(REC); }
        let pair = gpu_chunk && mid.is_some();
        if (gpu_gdp || pair) && self.ndev.is_some() && (p0 + nt <= super::dev::CTX || std::env::var_os("STRATA_NEMO_NODEVLONG").is_none()) {
            self.lend_end();
            // Past `CTX` keys the attention layers run from the host caches, between two stretches of device layers.
            let long = p0 + nt > super::dev::CTX;
            // With the device route (`STRATA_NEMO_DEVROUTE`) they run on the card too, over the caches of the prompt path.
            let route = self.route_ready(nt, long);
            if !route { self.route_rest(); }
            if long {
                if !route || self.kv_dev { self.kv_to_host(); }
                // Their rows on the card (`attention_prompt`), before anything changes.
                if self.gpu_attention() { self.ensure_positions(p0 + nt, nt)?; }
            }
            self.chunk_found.1 = 0;
            self.rec_to_device();
            if !long { self.kv_to_device(p0); }
            if route {
                if let Some(l) = self.forward_route(toks, want, p0, long, t0)? { return Ok(l); }
                // The step did not count: the state is the one before it, and the host chooses the experts of this one.
                if long { self.kv_to_host(); }
            }
            return Ok(self.forward_dev(toks, want, p0, t0));
        }
        // Every other path reads the expert cache as the host knows it.
        self.route_rest();
        // A prompt chunk with every dense matrix in VRAM: the streams and activations stay on the card.
        if gpu_chunk && self.ndev.is_some() && nt >= gpu_moe_min() && card_prompt() && !self.all_logits {
            self.chunk_ready(nt, p0)?;
            if let Some(l) = self.forward_chunk_dev(toks, want, p0, t0) { return Ok(l); }
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| crate::say!("warning: nemochonk: the card has no room for a prompt chunk of {nt} tokens, its layers run one by one through host memory (a smaller --chunk or --ctx leaves room)"));
        }
        self.lend_end();
        self.kv_to_host();
        // The attention reads the rows on the card (`attention_prompt`), a decode token's too.
        if self.gpu_attention() && p0 + nt > self.cfg.idx_top_k { self.ensure_positions(p0 + nt, if nt < gpu_moe_min() { nt } else { 0 })?; }
        if gpu_gdp || gpu_chunk { self.rec_to_device(); } else { self.rec_to_host(); }
        // The embedding goes into all three streams.
        let mut xs: Vec<Vec<f32>> = toks.iter().map(|&t| {
            let mut emb = vec![0f32; n];
            self.tok_embd.row_into(t as usize, &mut emb);
            emb.repeat(3)
        }).collect();
        let (mut t_mix, mut t_ffn) = (0f64, 0f64);
        for il in 0..self.cfg.n_layer {
            let t1 = std::time::Instant::now();
            let l = &self.layers[il];
            let curs = self.read(&xs, &l.hc_attn.read, &l.attn_norm);
            // The router reads the streams as they are before the mixer, with its own weights.
            let routed = match &l.ffn { Some((_, _, Ffn::Moe { read_route, pre_norm, .. })) => Some(self.read(&xs, read_route, pre_norm)), _ => None };
            if dump { self.tr("attn_norm", il as i32, &curs.concat()); }
            let slot = mid.as_deref_mut().map(|m| &mut m[il]);
            let upd = match &l.mixer {
                Mixer::Gdp { .. } if slot.is_some() => {
                    if gpu_chunk {
                        self.gdp_step_gpu(il, &curs.concat(), curs.len()).chunks_exact(n).map(|c| c.to_vec()).collect()
                    } else {
                        let save = slot.unwrap();
                        let mut rec = std::mem::take(&mut self.rec[il]);
                        let mut out = self.gdp(il, &curs[..1], &mut rec);
                        *save = rec.clone();
                        out.extend(self.gdp(il, &curs[1..], &mut rec));
                        self.rec[il] = rec;
                        out
                    }
                }
                Mixer::Gdp { .. } if gpu_gdp && std::env::var_os("STRATA_NEMO_CHECK_GDP").is_some() => self.gdp_checked(il, &curs),
                Mixer::Gdp { .. } if gpu_gdp => vec![self.gdp_gpu(il, &curs[0])],
                Mixer::Gdp { .. } if gpu_chunk && std::env::var_os("STRATA_NEMO_CHECK_GDP").is_some() => self.gdp_chunk_checked(il, &curs),
                Mixer::Gdp { .. } if gpu_chunk => self.gdp_chunk_gpu(il, &curs),
                Mixer::Gdp { .. } => {
                    let mut rec = std::mem::take(&mut self.rec[il]);
                    let upd = self.gdp(il, &curs, &mut rec);
                    self.rec[il] = rec;
                    upd
                }
                Mixer::Attn { .. } => {
                    let mut kv = std::mem::take(&mut self.kv[il]);
                    let upd = self.attention(il, &curs, p0, &mut kv);
                    self.kv[il] = kv;
                    upd
                }
            };
            if dump { self.tr("dbg_mixer_out", il as i32, &upd.concat()); }
            self.write(&mut xs, &l.hc_attn, &upd);
            if dump { self.tr("dbg_streams_mid", il as i32, &self.streams_ref_layout(&xs)); }
            if self.force_host { self.chk_mid.push(xs[0].clone()); }
            t_mix += t1.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            if let Some((norm, h, ffn)) = &l.ffn {
                let curs = self.read(&xs, &h.read, norm);
                let upd = match ffn {
                    Ffn::Dense { up, down } => self.dense(up, down, &curs),
                    Ffn::Moe { .. } => self.moe(il, &curs, routed.as_ref().unwrap()),
                };
                if dump { self.tr("dbg_ffn_out", il as i32, &upd.concat()); }
                self.write(&mut xs, h, &upd);
            }
            t_ffn += t1.elapsed().as_secs_f64();
            if dump { self.tr("l_out", il as i32, &self.streams_ref_layout(&xs)); }
            if self.force_host { self.chk.push(xs[0].clone()); }
        }
        let mut logits = vec![];
        // A head reads the normed trunk row of every token; else only the last one is needed, and only when `want`.
        let all = self.mtp.is_some();
        let hs = if all || want { self.read(if all { &xs[..] } else { &xs[nt - 1..] }, &self.head_read, &self.out_norm) } else { vec![] };
        if want {
            let from = if self.all_logits { 0 } else { hs.len() - 1 };
            if let Some(cur) = hs.last() { self.tr("result_norm", -1, cur); }
            for cur in &hs[from..] {
                let at = logits.len();
                logits.resize(at + self.out_w.rows, 0f32);
                self.out_w.matvec(cur, &mut logits[at..]);
            }
        }
        self.rows = if all { hs } else { vec![] };
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!("PROF {nt} at {p0}: {:.0} ms (mixers {:.0}, ffn {:.0}), {} GPU round trips", t0.elapsed().as_secs_f64() * 1e3, t_mix * 1e3, t_ffn * 1e3,
                crate::deepseek::mat::TRIPS.swap(0, Relaxed));
            eprintln!("  gdp proj {:.0} tail {:.0} wo {:.0} ms", PROJ_NS.swap(0, Relaxed) as f64 / 1e6, TAIL_NS.swap(0, Relaxed) as f64 / 1e6, WO_NS.swap(0, Relaxed) as f64 / 1e6);
            eprintln!("  relu2_chunk {:.0} ms, moe proj {:.0} ms, lat_up {:.0} ms, cpu experts {:.0} ms, join {:.0} ms", R2_NS.swap(0, Relaxed) as f64 / 1e6, M_PROJ_NS.swap(0, Relaxed) as f64 / 1e6, M_UP_NS.swap(0, Relaxed) as f64 / 1e6, CPU_NS.swap(0, Relaxed) as f64 / 1e6, JOIN_NS.swap(0, Relaxed) as f64 / 1e6);
            { let t = &crate::deepseek::mat::RELU2_T; eprintln!("  relu2 call: host setup {:.1} ms, queue {:.1} ms, wait+readback {:.1} ms", t[0].swap(0, Relaxed) as f64 / 1e6, t[1].swap(0, Relaxed) as f64 / 1e6, t[2].swap(0, Relaxed) as f64 / 1e6); }
            eprintln!("  recurrent cores {:.1} ms, attention {:.1} ms, experts in VRAM {} of {}, admitted {}", CORE_NS.swap(0, Relaxed) as f64 / 1e6, ATT_NS.swap(0, Relaxed) as f64 / 1e6, HITS[0].swap(0, Relaxed), HITS[1].swap(0, Relaxed), ADMITS.swap(0, Relaxed));
        }
        Ok(logits)
    }

    /// The buffers of an on-card chunk of `nt` tokens at `p0`: its scratch and rows, those there where they are large
    /// enough. None when they do not fit on the card or the chunk has more than `MAX_ROWS` tokens.
    fn chunk_buffers(&mut self, nt: usize, p0: usize) -> Option<()> {
        use crate::deepseek::mat::dev;
        use super::dev::ChunkDev;
        if nt > MAX_ROWS { return None; }
        let lock = || dev::get().unwrap().lock().unwrap();
        let cfg = &self.cfg;
        let gdp = crate::deepseek::mat::nemo_gdp_floats(cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let scr = self.chunk_scratch(&lock(), nt, p0 + nt);
        let att = lock().prepare_nemo_chunk(nt, gdp, att_widths(cfg).iter().sum(), scr)?;
        if let Some(c) = self.cdev.as_mut().filter(|c| c.cap >= nt) { c.att = att; } else {
            self.cdev = None;
            let cfg = &self.cfg;
            self.cdev = Some(ChunkDev::new(&lock(), cfg.n_embd, cfg.n_expert, cfg.latent, cfg.n_used, nt, att)?);
            self.kvh = None;
            let na = self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Attn { .. })).count();
            self.kvh = super::dev::host_words(&*lock().parts[0].be, na * nt * (2 * cfg.head_dim + cfg.idx_dim)).map(|(b, p)| (b, p as usize, nt));
        }
        Some(())
    }

    /// A prompt chunk with the streams on the card (`dev::ChunkDev`): every stream read and write runs there, and the
    /// recurrent layers run between them without a readback. The stages not on the card yet read their block input back,
    /// run on the host path and put their output up. None (nothing has run) without the chunk's buffers (`chunk_buffers`).
    fn forward_chunk_dev(&mut self, toks: &[u32], want: bool, p0: usize, t0: std::time::Instant) -> Option<Vec<f32>> {
        use crate::deepseek::mat::dev;
        use super::dev::ChunkDev;
        let (n, nt) = (self.cfg.n_embd, toks.len());
        let lock = || dev::get().unwrap().lock().unwrap();
        // A MoE layer on the host path would skip the copy of the experts two layers on (`lend_issue`).
        let up = |m: &Mat| m.gpu.is_some_and(|g| g != dev::STAGED);
        if self.layers.iter().any(|l| matches!(&l.ffn, Some((_, _, Ffn::Moe { gate_inp, lat_down, up_sh, down_sh, .. })) if ![gate_inp, lat_down, up_sh, down_sh].into_iter().all(up))) { return None; }
        self.chunk_buffers(nt, p0)?;
        self.lend_issue();
        self.kv_to_host();
        self.rec_to_device();
        DEV_CHUNKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (nd, c) = (self.ndev.take().unwrap(), self.cdev.take().unwrap());
        let cfg = self.cfg.clone();
        let (h, dk, dv, r) = (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        {
            let mut es = vec![0f32; n * nt];
            es.par_chunks_mut(n).zip(toks).for_each(|(e, &tok)| self.tok_embd.row_into(tok as usize, e));
            let d = lock();
            let be = &d.parts[0].be;
            // One copy over the link and three on the card where the backend spreads them, by way of `c.upd`.
            let spread = be.name() == "hip" && be.put(&es, &c.upd, 0).and_then(|()| be.nemo_spread(c.upd.addr(), c.xs.addr(), n, nt)).is_ok();
            if !spread {
                let xs: Vec<f32> = es.chunks_exact(n).flat_map(|e| [e, e, e]).flatten().copied().collect();
                be.put(&xs, &c.xs, 0).expect("nemochonk: chunk embedding");
            }
        }
        let (mut t_mix, mut t_ffn) = (0f64, 0f64);
        // The attention layers whose cache rows wait in `kvh` (layer, slot).
        let mut pend: Vec<(usize, usize)> = vec![];
        for il in 0..cfg.n_layer {
            let t1 = std::time::Instant::now();
            // The router reads the streams before the mixer: its choice is queued first and comes back while the
            // mixer runs (`route_chunk_dev`).
            let mark = {
                let d = lock();
                nd.chunk_route_in(&d, &c, il, nt, cfg.eps).expect("nemochonk: chunk router input");
                let mark = self.route_chunk_dev(il, &d, &nd, &c, nt);
                nd.chunk_mixer_in(&d, &c, il, nt, cfg.eps).expect("nemochonk: chunk block input");
                mark
            };
            let on_card = match &self.layers[il].mixer {
                Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } => {
                    let d = lock();
                    d.nemo_gdp_chunk_dev(self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, c.cur.addr(), c.upd.addr(), n, nt, h, dk, dv, r, cfg.eps, cfg.decay_min).is_some()
                }
                Mixer::Attn { .. } => {
                    let mut kv = std::mem::take(&mut self.kv[il]);
                    let done = self.attention_chunk_dev(il, &nd, &c, p0, nt, &mut kv, &mut pend);
                    self.kv[il] = kv;
                    done
                }
            };
            if !on_card {
                dev_fallback(if matches!(self.layers[il].mixer, Mixer::Gdp { .. }) { 0 } else { 1 });
                let curs = ChunkDev::down(&lock(), &c.cur, n, nt).expect("nemochonk: chunk block input readback");
                let upd = match &self.layers[il].mixer {
                    Mixer::Gdp { .. } => self.gdp_chunk_gpu(il, &curs),
                    Mixer::Attn { .. } => {
                        let mut kv = std::mem::take(&mut self.kv[il]);
                        let upd = self.attention(il, &curs, p0, &mut kv);
                        self.kv[il] = kv;
                        upd
                    }
                };
                ChunkDev::up(&lock(), &c.upd, &upd).expect("nemochonk: chunk mixer output");
            }
            nd.chunk_mixer_out(&lock(), &c, il, nt).expect("nemochonk: chunk stream write");
            t_mix += t1.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            if let Some((_, _, ffn)) = &self.layers[il].ffn {
                nd.chunk_ffn_in(&lock(), &c, il, nt, cfg.eps).expect("nemochonk: chunk FFN input");
                let on_card = match ffn {
                    Ffn::Moe { .. } => self.moe_chunk_dev(il, &nd, &c, nt, mark),
                    Ffn::Dense { up, down } => lock().nemo_dense_chunk_dev(up, down, c.cur.addr(), c.upd.addr(), nt, RELU_CLAMP).is_some(),
                };
                if on_card {
                    nd.chunk_ffn_out(&lock(), &c, il, nt).expect("nemochonk: chunk FFN stream write");
                    t_ffn += t1.elapsed().as_secs_f64();
                    continue;
                }
                dev_fallback(if matches!(ffn, Ffn::Moe { .. }) { 2 } else { 3 });
                let (curs, routed) = {
                    let d = lock();
                    let curs = ChunkDev::down(&d, &c.cur, n, nt).expect("nemochonk: chunk FFN input readback");
                    let routed = matches!(ffn, Ffn::Moe { .. }).then(|| ChunkDev::down(&d, &c.routed, n, nt).expect("nemochonk: chunk router input readback"));
                    (curs, routed)
                };
                let upd = match ffn {
                    Ffn::Dense { up, down } => self.dense(up, down, &curs),
                    Ffn::Moe { .. } => self.moe(il, &curs, routed.as_ref().unwrap()),
                };
                let d = lock();
                ChunkDev::up(&d, &c.upd, &upd).expect("nemochonk: chunk FFN output");
                nd.chunk_ffn_out(&d, &c, il, nt).expect("nemochonk: chunk FFN stream write");
            }
            t_ffn += t1.elapsed().as_secs_f64();
        }
        self.on_device = true;
        // An MTP head reads the normed trunk row of every token.
        self.rows = if self.mtp.is_some() { nd.chunk_rows(&lock(), &c, nt, cfg.eps).expect("nemochonk: chunk rows readback") } else { vec![] };
        let logits = if want { nd.head_at(&lock(), &self.out_w, c.row(n, nt - 1), cfg.eps).expect("nemochonk: head") } else {
            // The chunk's work must finish before the next one reuses the rows: a wait without a readback is a 1-float read.
            let d = lock();
            d.parts[0].be.get::<f32>(&c.xs, 0, 1).expect("nemochonk: chunk wait");
            vec![]
        };
        self.ndev = Some(nd);
        self.cdev = Some(c);
        if !pend.is_empty() { self.kv_from_host_mapped(&pend, nt); }
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!("PROF {nt} at {p0}: {:.0} ms (mixers {:.0}, ffn {:.0}), {} GPU round trips [chunk on the card]", t0.elapsed().as_secs_f64() * 1e3, t_mix * 1e3, t_ffn * 1e3,
                crate::deepseek::mat::TRIPS.swap(0, Relaxed));
            let (t, r2) = (&crate::deepseek::mat::RELU2_T, R2_NS.swap(0, Relaxed));
            eprintln!("  staging copies: queued in {:.0} ms, run in {:.0} ms (STRATA_NEMO_LENDSYNC)",
                ISSUE_NS[0].swap(0, Relaxed) as f64 / 1e6, ISSUE_NS[1].swap(0, Relaxed) as f64 / 1e6);
            eprintln!("  CPU experts {:.0} ms, {:?}, staged on the card / CPU so far {:?}", CPU_NS.swap(0, Relaxed) as f64 / 1e6, self.split.lock().unwrap(), dev_chunk_staged());
            eprintln!("  relu2_stream {:.0} ms (host setup {:.0}, queue {:.0}); staged {:.2} GB on the transfer queue",
                r2 as f64 / 1e6, t[0].swap(0, Relaxed) as f64 / 1e6, t[1].swap(0, Relaxed) as f64 / 1e6, crate::backend::SIDE_BYTES.swap(0, Relaxed) as f64 / 1e9);
        }
        Some(logits)
    }

    /// The rounded cache rows of the chunk's attention layers `pend` (layer, slot in `kvh`) into `kv`. The
    /// caller's last readback waited for the whole chunk and made its writes visible to the host.
    fn kv_from_host_mapped(&mut self, pend: &[(usize, usize)], nt: usize) {
        let (hd, id) = (self.cfg.head_dim, self.cfg.idx_dim);
        let (_, hp, cap) = *self.kvh.as_ref().unwrap();
        let per = cap * (2 * hd + id);
        let mut work: Vec<(&mut Kv, usize)> = self.kv.iter_mut().enumerate().filter_map(|(il, kv)| pend.iter().find(|p| p.0 == il).map(|p| (kv, p.1))).collect();
        work.par_iter_mut().for_each(|(kv, slot)| {
            // SAFETY: `kvh` holds `per` floats a slot, which the card wrote before the wait above, and nothing
            // writes until the next chunk.
            let at = |o: usize, n: usize| unsafe { std::slice::from_raw_parts((hp as *const f32).add(*slot * per + o), n) };
            kv.k.extend_from_slice(at(0, nt * hd));
            kv.v.extend_from_slice(at(cap * hd, nt * hd));
            kv.idx.extend_from_slice(at(2 * cap * hd, nt * id));
        });
    }

    /// Attention layer `il` of an on-card chunk: its block input in `c.cur`, its output into `c.upd`. The projections run
    /// on the card. Past `idx_top_k` keys with host-mapped memory (`kvh`) the cache rows go into the card's caches there and
    /// the layer queues without a readback (`idx_attn_card`; the host's copy in `pend`, read at the end of the chunk).
    /// Without it the cache rows and the indexer's inputs come back in one readback (the cache rows keep the host path's
    /// order and rounding: `kv_extend`), while the queries and the attention's output stay (`idx_attn_rows_dev`). Within
    /// `idx_top_k` keys, or when the card refuses, the queries come back as well, `attention_core` runs the attention and
    /// its output goes up once. False (nothing queued) when a matrix is not in VRAM.
    #[allow(clippy::too_many_arguments)]
    fn attention_chunk_dev(&self, il: usize, nd: &super::dev::NemoDev, c: &super::dev::ChunkDev, p0: usize, nt: usize, kv: &mut Kv, pend: &mut Vec<(usize, usize)>) -> bool {
        use crate::deepseek::mat::dev::{self, STAGED};
        let Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, .. } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let (n, nh, hd) = (cfg.n_embd, cfg.n_head, cfg.head_dim);
        let sel_on = self.sel_chunk(nt, p0 + nt);
        let q_on_card = sel_on && self.gpu_attention();
        let lock = || dev::get().unwrap().lock().unwrap();
        let Some(dkv) = nd.layers[il].kv.as_ref() else { return false };
        let widths = att_widths(cfg);
        let mut at = [0usize; 8];
        for i in 0..7 { at[i + 1] = at[i] + widths[i] * nt; }
        let addr = |i: usize| c.att.addr() + 4 * at[i] as u64;
        // The blocks read back: from k on (q too when the host runs the attention), up to the indexer's when it runs.
        let from = if q_on_card { at[1] } else { 0 };
        let all = [*q, *k, *v, *idx_k, *idx_q, *idx_w, *o];
        // With the key selection on the card and host-mapped memory for the rows, the cache rows go into the card's
        // caches there and come back to `kv` once the chunk is through (`kv_from_host_mapped`), as Basalt keeps its
        // attention cache on the card: nothing in the layer waits on the host.
        let slot = self.layers[..il].iter().filter(|l| matches!(l.mixer, Mixer::Attn { .. })).count();
        let card = q_on_card && self.kvh.as_ref().is_some_and(|h| h.2 >= nt);
        let queued = {
            let d = lock();
            if all.iter().any(|m| d.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return false; }
            let p = &d.parts[0];
            let Some((owned, ts)) = d.tensors(p, &[&all[..]]) else { return false };
            let run = || -> Option<()> {
                for i in 0..4 { p.be.gemm_dense(&ts[i], nt, c.cur.addr(), n, addr(i), widths[i], 0).ok()?; }
                if sel_on {
                    // The indexer query reads the layer-normed block input (in `c.upd` until the output lands there).
                    p.be.vit_norm(c.cur.addr(), c.upd.addr(), dkv.qw.addr(), dkv.qb.addr(), nt, n, cfg.norm_eps).ok()?;
                    p.be.gemm_dense(&ts[4], nt, c.upd.addr(), n, addr(4), widths[4], 0).ok()?;
                    p.be.gemm_dense(&ts[5], nt, c.cur.addr(), n, addr(5), widths[5], 0).ok()?;
                }
                Some(())
            };
            let r = run();
            drop(owned);
            r.is_some()
        };
        if !queued { return false; }
        let (ih, id) = (cfg.idx_heads, cfg.idx_dim);
        let wscale = 1.0 / ((id * ih) as f32).sqrt();
        if card {
            let (hb, _, cap) = self.kvh.as_ref().unwrap();
            let base = hb.addr() + (4 * slot * cap * (2 * hd + id)) as u64;
            let src = crate::deepseek::mat::dev::KvSrc { k_at: addr(1), v_at: addr(2), ik_at: addr(3), iq_at: addr(4), w_at: addr(5), nw: dkv.nw.addr(), nb: dkv.nb.addr(),
                eps: cfg.norm_eps, wscale, k: &kv.k, v: &kv.v, ik: &kv.idx, host: Some([base, base + (4 * cap * hd) as u64, base + (8 * cap * hd) as u64]) };
            let t_core = std::time::Instant::now();
            if crate::deepseek::mat::idx_attn_card(self.card_key(il, 1), self.card_key(il, 0), p0, nt, &src, addr(0), addr(6), nh, hd, ih, id, cfg.idx_top_k).is_some() {
                pend.push((il, slot));
                DEV_ATT_KEPT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                return self.chunk_attn_out(il, c, addr(6), nt);
            }
            // Refused: the host path below reads the projections back, which the card left as they were.
        }
        let host = {
            let d = lock();
            crate::deepseek::mat::TRIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            d.parts[0].be.get::<f32>(&c.att, from, if sel_on { at[6] } else { at[4] } - from).expect("nemochonk: chunk projections readback")
        };
        let blk = |i: usize| &host[at[i] - from..at[i + 1] - from];
        self.kv_extend(il, kv, blk(1), blk(2), blk(3), nt);
        let (iq, iw) = if sel_on { (blk(4), blk(5)) } else { (&[][..], &[][..]) };
        let mut kept = false;
        if q_on_card && !card {
            let t_core = std::time::Instant::now();
            let w: Vec<f32> = iw.iter().map(|x| x * wscale).collect();
            kept = crate::deepseek::mat::idx_attn_rows_dev(self.card_key(il, 1), self.card_key(il, 0), p0, &kv.idx[..(p0 + nt) * id],
                &kv.k, &kv.v, addr(0), addr(6), iq, &w, nh, hd, ih, id, cfg.idx_top_k).is_some();
            if kept {
                DEV_ATT_KEPT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            } else { dev_fallback(4); }
        }
        if !kept {
            let qb = if q_on_card {
                let d = lock();
                crate::deepseek::mat::TRIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                d.parts[0].be.get::<f32>(&c.att, 0, at[1]).expect("nemochonk: chunk queries readback")
            } else { blk(0).to_vec() };
            // The card refused the key selection just now: the host picks (`attention_core` without it).
            let att = self.attention_core(il, &qb, iq, iw, p0, kv, nt, !q_on_card);
            lock().parts[0].be.put(&att, &c.att, at[6]).expect("nemochonk: chunk attention output");
        }
        self.chunk_attn_out(il, c, addr(6), nt)
    }

    /// The output projection of attention layer `il` of an on-card chunk: the attention at `att` into `c.upd`.
    fn chunk_attn_out(&self, il: usize, c: &super::dev::ChunkDev, att: u64, nt: usize) -> bool {
        let Mixer::Attn { o, .. } = &self.layers[il].mixer else { unreachable!() };
        let (n, nh, hd) = (self.cfg.n_embd, self.cfg.n_head, self.cfg.head_dim);
        {
            let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
            let p = &d.parts[0];
            let (owned, ts) = d.tensors(p, &[&[*o][..]]).expect("nemochonk: output projection");
            p.be.gemm_dense(&ts[0], nt, att, nh * hd, c.upd.addr(), n, 0).expect("nemochonk: chunk output projection");
            drop(owned);
        }
        true
    }

    /// MoE layer `il` of an on-card chunk: its block input in `c.cur` and router input in `c.routed`, its output into
    /// `c.upd`. The expert choice comes from the card when `mark` names it (`route_chunk_dev`), else the router logits
    /// come back for the choice on the host; the experts read the latent on the card
    /// and leave their sums there. False (nothing queued) when the layer's input matrices are not in VRAM; experts the
    /// GPU refuses run on the host path from the latent read back.
    fn moe_chunk_dev(&self, il: usize, nd: &super::dev::NemoDev, c: &super::dev::ChunkDev, nt: usize, mark: Option<crate::backend::HostSignal>) -> bool {
        use crate::deepseek::mat::dev::{self, STAGED};
        let Some((_, _, Ffn::Moe { gate_inp, lat_down, lat_up, up_exps, down_exps, up_sh, down_sh, .. })) = &self.layers[il].ffn else { unreachable!() };
        let cfg = &self.cfg;
        let (n, ne, nl, k) = (cfg.n_embd, cfg.n_expert, cfg.latent, cfg.n_used);
        let lock = || dev::get().unwrap().lock().unwrap();
        let t_m = std::time::Instant::now();
        let (sels, by_e) = if let (Some(m), Some((_, hp))) = (mark, &c.host) {
            // The choice the card made before the mixer: the mixer is submitted, then only the router's part is waited for.
            let d = lock();
            let be = &d.parts[0].be;
            be.kick().expect("nemochonk: chunk submit");
            be.signal_waiter().expect("nemochonk: host signal")(m).expect("nemochonk: chunk router choice");
            if d.nemo_moe_chunk_in_dev(gate_inp, lat_down, up_sh, down_sh, c.routed.addr(), c.cur.addr(), nt, RELU_CLAMP, None, c.lat.addr(), c.shared.addr()).is_none() { return false; }
            be.kick().expect("nemochonk: chunk submit");
            // SAFETY: `host` holds `2 k cap` words that the card wrote before the mark and nothing writes until the
            // next layer's router, which is queued after this layer's work.
            let (ids, wts) = unsafe { (std::slice::from_raw_parts(*hp as *const i32, nt * k), std::slice::from_raw_parts((*hp as *const f32).add(k * c.cap), nt * k)) };
            let sels: Vec<Vec<(usize, f32)>> = ids.chunks_exact(k).zip(wts.chunks_exact(k)).map(|(i, w)| i.iter().map(|&e| e as usize).zip(w.iter().copied()).collect()).collect();
            drop(d);
            for (t, s) in sels.iter().enumerate() { devroute::note_picks(self.toks.len() - nt + t, il, s.iter().map(|x| x.0)); }
            let by_e = Self::by_expert(&sels);
            (sels, by_e)
        } else {
            let logits = {
                let d = lock();
                if d.nemo_moe_chunk_in_dev(gate_inp, lat_down, up_sh, down_sh, c.routed.addr(), c.cur.addr(), nt, RELU_CLAMP, Some(c.logits.addr()), c.lat.addr(), c.shared.addr()).is_none() { return false; }
                crate::deepseek::mat::TRIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                d.parts[0].be.get::<f32>(&c.logits, 0, nt * ne).expect("nemochonk: chunk router logits")
            };
            self.select(il, &logits)
        };
        self.count_uses(il, nt, &by_e);
        M_PROJ_NS.fetch_add(t_m.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // With the expert cache lent to the prompt (`Lend`), every expert has its weights on the card when its layer
        // runs: in its VRAM slot or in the staging its layer's copy filled. Otherwise the staged ones stream through
        // the three slots and the rarely used ones run on the CPU (`STRATA_NEMO_CPUMIN`).
        let lent = {
            let mut lg = self.lend.lock().unwrap();
            match lg.as_mut().and_then(|l| l.moe[il].map(|m| (l, m))) {
                Some((l, m)) => {
                    let ups: Vec<Mat> = by_e.keys().map(|&e| up_exps.expert_host(e, ne)).collect();
                    let downs: Vec<Mat> = by_e.keys().map(|&e| down_exps.expert_host(e, ne)).collect();
                    let at: Vec<(u64, u64)> = by_e.keys().map(|&e| l.at[m][e]).collect();
                    let pairs: Vec<Vec<(usize, usize, f32)>> = by_e.values().map(|uses| uses.iter().map(|&(t, kk)| (t, kk, sels[t][kk].1)).collect()).collect();
                    for (&e, u) in &by_e { l.uses[m][e] += u.len() as u32; }
                    DEV_LENT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let d = lock();
                    let be = &d.parts[0].be;
                    let t_r2 = std::time::Instant::now();
                    be.main_mark().expect("nemochonk: chunk submit");
                    be.main_waits(l.copied[m]).expect("nemochonk: chunk staging wait");
                    let ran = d.relu2_stream_at(&ups, &downs, &at, &pairs, c.lat.addr(), nt, k, RELU_CLAMP, &c.sums).is_some();
                    l.done[m & 1] = be.main_mark().expect("nemochonk: chunk submit");
                    if std::env::var_os("STRATA_NEMO_CHECK").is_some() {
                        // Each expert's weights where the kernels read them (a kept slot or the staging), against the file:
                        // the first and last 4 KB of each matrix, before the next copy into this half can overwrite them.
                        let mut bad = 0;
                        for ((u, dn), &(ua, da)) in ups.iter().zip(&downs).zip(&at) {
                            for (m8, a) in [(u.data, ua), (dn.data, da)] {
                                let n = m8.len().min(4096);
                                for off in [0, m8.len() - n] {
                                    let mut got = vec![0u8; n];
                                    be.dtoh(&crate::backend::Buf::new(a, m8.len(), ()), off, &mut got).expect("nemochonk: check read");
                                    if got[..] != m8[off..off + n] { bad += 1; }
                                }
                            }
                        }
                        eprintln!("CHECK lent experts layer {il}: {} experts, {bad} of {} pieces differ from the file", ups.len(), 4 * ups.len());
                    }
                    if m + 2 < l.copies.len() { Self::issue(&**be, l, m + 2).expect("nemochonk: chunk staging"); }
                    R2_NS.fetch_add(t_r2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    Some(ran)
                }
                None => None,
            }
        };
        let ran = if let Some(ran) = lent { ran } else {
            let exs: Vec<(Mat, Mat, Vec<(usize, usize, f32)>)> = by_e.iter().map(|(&e, uses)| {
                let (up, down) = self.cached_expert(up_exps, down_exps, e);
                let both = up.gpu.is_some_and(|g| g != STAGED) && down.gpu.is_some_and(|g| g != STAGED);
                let (up, down) = if both { (up, down) } else { (up_exps.expert_host(e, ne).staged(), down_exps.expert_host(e, ne).staged()) };
                (up, down, uses.iter().map(|&(t, k)| (t, k, sels[t][k].1)).collect())
            }).collect();
            HITS[0].fetch_add(exs.iter().filter(|x| x.0.gpu != Some(STAGED)).count() as u64, std::sync::atomic::Ordering::Relaxed);
            HITS[1].fetch_add(exs.len() as u64, std::sync::atomic::Ordering::Relaxed);
            // Staged experts with at most `STRATA_NEMO_CPUMIN` uses run on the CPU from the latent read back, beside the
            // GPU call, as in `moe_experts_chunk`; their weighted sums go up into `c.lat` and are added to `c.sums`.
            // On HIP the copies read the registered pages, and of the staged experts, fewest tokens first, the CPU takes what it
            // is through with when the others are copied (`Split`); not with `--fixed-experts`, since that follows measured
            // times and the two round differently.
            let asked = std::env::var("STRATA_NEMO_CPUMIN").ok().and_then(|v| v.parse::<usize>().ok());
            let cpumin = asked.unwrap_or(24);
            let bytes = (up_exps.data.len() + down_exps.data.len()) / ne;
            let last = (asked.is_none() && self.homed && !self.fixed && lock().info().0 == "hip").then(|| {
                let mut uses: Vec<(usize, usize)> = by_e.iter().zip(&exs).filter(|(_, x)| x.0.gpu == Some(STAGED)).map(|((&e, u), _)| (u.len(), e)).collect();
                uses.sort_unstable();
                let n: Vec<usize> = uses.iter().map(|x| x.0).collect();
                let cpu = self.split.lock().unwrap().on_cpu(&n, bytes, 64);
                if cpu == 0 { (0, 0) } else { uses[cpu - 1] }
            });
            let few = |e: usize, n: usize| last.map_or(cpumin > 0 && n <= cpumin, |l| (n, e) <= l);
            let (cpu_exs, exs): (Vec<_>, Vec<_>) = by_e.keys().zip(exs).partition(|(e, x)| x.0.gpu == Some(STAGED) && few(**e, x.2.len()));
            DEV_STAGED[0].fetch_add(exs.iter().filter(|x| x.1.0.gpu == Some(STAGED)).count() as u64, std::sync::atomic::Ordering::Relaxed);
            DEV_STAGED[1].fetch_add(cpu_exs.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let ups: Vec<Mat> = exs.iter().map(|x| x.1.0).collect();
            let downs: Vec<Mat> = exs.iter().map(|x| x.1.1).collect();
            let pairs: Vec<Vec<(usize, usize, f32)>> = exs.into_iter().map(|x| x.1.2).collect();
            let lat_host = (!cpu_exs.is_empty()).then(|| lock().parts[0].be.get::<f32>(&c.lat, 0, nt * nl).expect("nemochonk: chunk latent"));
            let cpu_sums = || -> Vec<f32> {
                let Some(lat) = &lat_host else { return vec![] };
                let t = std::time::Instant::now();
                let outs: Vec<Vec<f32>> = cpu_exs.par_iter().map(|&(&e, ref x)| {
                    let xs: Vec<&[f32]> = x.2.iter().map(|&(t, ..)| &lat[t * nl..(t + 1) * nl]).collect();
                    let (up, down) = (up_exps.expert_host(e, ne), down_exps.expert_host(e, ne));
                    let mut y = matvec_rows(&up, &xs);
                    y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                    matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                }).collect();
                let mut sums = vec![0f32; nt * nl];
                for ((_, x), dy) in cpu_exs.iter().zip(&outs) {
                    for (&(t, _, w), d) in x.2.iter().zip(dy.chunks_exact(nl)) { for (a, b) in sums[t * nl..(t + 1) * nl].iter_mut().zip(d) { *a += w * b; } }
                }
                CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                self.split.lock().unwrap().ran(t.elapsed().as_secs_f64(), (cpu_exs.iter().map(|x| x.1.2.len()).sum::<usize>() * bytes) as f64);
                sums
            };
            let t_r2 = std::time::Instant::now();
            let (ran, cpu) = std::thread::scope(|sc| {
                let h = sc.spawn(cpu_sums);
                let ran = if ups.is_empty() {
                    lock().parts[0].be.memset(&crate::backend::Buf::new(c.sums.addr(), 4 * nt * nl, c.sums.clone())).is_ok()
                } else {
                    lock().relu2_stream_dev(&ups, &downs, &pairs, c.lat.addr(), nt, cfg.n_used, RELU_CLAMP, &c.sums).is_some()
                };
                (ran, h.join().expect("nemochonk: CPU experts"))
            });
            R2_NS.fetch_add(t_r2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            if ran && !cpu.is_empty() {
                let d = lock();
                let p = &d.parts[0];
                p.be.put(&cpu, &c.lat, 0).expect("nemochonk: chunk CPU expert sums");
                const STEP: usize = 65535 * 256;
                for at in (0..nt * nl).step_by(STEP) {
                    p.be.add(c.sums.addr() + 4 * at as u64, c.lat.addr() + 4 * at as u64, (nt * nl - at).min(STEP)).expect("nemochonk: chunk CPU expert sums");
                }
            }
            ran
        };
        // The sums normed, projected up, and the shared expert's rows added, on the card.
        let finish = |d: &dev::Dev| -> Option<()> {
            let p = &d.parts[0];
            let rnorm = nd.layers[il].ffn.as_ref()?.rnorm.as_ref()?;
            if d.part_of(lat_up) != Some(0) || lat_up.gpu == Some(STAGED) { return None; }
            let (owned, ts) = d.tensors(p, &[&[*lat_up][..]])?;
            p.be.rms_norm(c.sums.addr(), nl, rnorm.addr(), c.lat.addr(), nl, nl, nt, cfg.eps).ok()?;
            p.be.gemm_dense(&ts[0], nt, c.lat.addr(), nl, c.upd.addr(), n, 0).ok()?;
            drop(owned);
            const STEP: usize = 65535 * 256;
            for at in (0..nt * n).step_by(STEP) { p.be.add(c.upd.addr() + 4 * at as u64, c.shared.addr() + 4 * at as u64, (nt * n - at).min(STEP)).ok()?; }
            Some(())
        };
        if ran && finish(&lock()).is_some() { return true; }
        // The host path from the latent and the shared rows on the card.
        dev_fallback(2);
        let (lat, shared) = {
            let d = lock();
            let b = &d.parts[0].be;
            (b.get::<f32>(&c.lat, 0, nt * nl).expect("nemochonk: chunk latent"), b.get::<f32>(&c.shared, 0, nt * n).expect("nemochonk: chunk shared rows"))
        };
        let (sums, shared) = if ran {
            (super::dev::ChunkDev::down(&lock(), &c.sums, nl, nt).expect("nemochonk: chunk sums"), shared)
        } else {
            self.moe_experts_chunk(&by_e, &sels, &lat, &[], up_exps, down_exps, down_sh, Some(shared))
        };
        let upd = self.moe_finish(il, sums, shared, nt);
        super::dev::ChunkDev::up(&lock(), &c.upd, &upd).expect("nemochonk: chunk MoE output");
        true
    }

    /// One token, or a token and its draft, with the streams on the GPU (`dev.rs`): the mixers queue without a readback; each layer's FFN runs on the host
    /// from one readback of its block input and router input.
    fn forward_dev(&mut self, toks: &[u32], want: bool, p0: usize, t0: std::time::Instant) -> Vec<f32> {
        use crate::deepseek::mat::dev;
        // What the host FFN starts from: the block input and the router input, or the signals of a MoE layer's router logits
        // and latent (up before the mixer has run) and of its shared expert's row.
        enum FfnIn { None, Host(Vec<Vec<f32>>, Vec<Vec<f32>>), Ahead(crate::backend::HostSignal, crate::backend::HostSignal) }
        let cfg = &self.cfg;
        let (h, dk, dv, r) = (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let nt = toks.len();
        let nd = self.ndev.as_ref().unwrap();
        let lock = || dev::get().unwrap().lock().unwrap();
        for (t, &tok) in toks.iter().enumerate() {
            let mut emb = vec![0f32; cfg.n_embd];
            self.tok_embd.row_into(tok as usize, &mut emb);
            nd.embed(&lock(), t, &emb).expect("nemochonk: embed");
        }
        let (mut t_mix, mut t_ffn, mut t_rb) = (0f64, 0f64, 0f64);
        // The conditions of `moe` for its device path of these few tokens.
        let ahead = nd.ahead.as_ref().filter(|_| self.device_moe && nt < gpu_moe_min() && std::env::var_os("STRATA_NEMO_NOFUSE").is_none());
        // With the device route a step off it runs the dense FFN as the route does; `STRATA_NEMO_NODENSE_DEV=1`: from a readback (`dense`).
        let dense_dev = std::env::var_os("STRATA_NEMO_DEVROUTE").is_some() && std::env::var_os("STRATA_NEMO_NODENSE_DEV").is_none();
        for il in 0..cfg.n_layer {
            let t1 = std::time::Instant::now();
            let l = &self.layers[il];
            let mut early = None;
            let host_attn = matches!(l.mixer, Mixer::Attn { .. }) && !self.kv_dev;
            if matches!(&l.ffn, Some((_, _, Ffn::Moe { .. }))) { nd.route_read(&lock(), il, nt, cfg.eps).expect("nemochonk: router input"); }
            // The router reads the streams before the mixer: its logits and the latent come back while the mixer runs.
            if let (Some(_), Some((_, _, Ffn::Moe { gate_inp, lat_down, up_sh, down_sh, .. }))) = (ahead, &l.ffn) {
                early = nd.moe_route_ahead(&lock(), [gate_inp, lat_down, up_sh, down_sh], nt).map(|s| (s, up_sh, down_sh));
            }
            if host_attn {
                let curs = nd.mixer_in(&lock(), il, nt, cfg.eps).expect("nemochonk: attention input");
                let mut kv = std::mem::take(&mut self.kv[il]);
                let upd = self.attention(il, &curs, p0, &mut kv);
                self.kv[il] = kv;
                nd.mixer_out(&lock(), il, &upd).expect("nemochonk: attention output");
            }
            // The device lock is held for the queued ops and the readback only: the host FFN takes it for its own GPU work.
            let fin = {
                let d = lock();
                match &l.mixer {
                    Mixer::Attn { .. } if host_attn => Some(()),
                    Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } =>
                        nd.mix_gdp(&d, il, self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, nt, nt > 1, (h, dk, dv, r), cfg.eps, cfg.decay_min),
                    Mixer::Attn { q, k, v, o, idx_k, .. } =>
                        nd.mix_attn(&d, il, [q, k, v, o, idx_k], cfg.norm_eps, self.attn_dims(), p0, nt, cfg.eps),
                }.expect("nemochonk: mixer on the GPU");
                t_mix += t1.elapsed().as_secs_f64();
                let t_r = std::time::Instant::now();
                let r = match early {
                    Some((s, up_sh, down_sh)) => FfnIn::Ahead(s, nd.moe_shared_ahead(&d, il, up_sh, down_sh, nt, nt * (cfg.n_expert + cfg.latent), RELU_CLAMP, cfg.eps).expect("nemochonk: shared expert")),
                    // Both matrices in VRAM: wholly on the card, no readback.
                    None if dense_dev && matches!(&l.ffn, Some((_, _, Ffn::Dense { up, down })) if nd.ffn_dense(&d, il, up, down, nt, cfg.eps).is_some()) => FfnIn::None,
                    None => l.ffn.as_ref().map_or(FfnIn::None, |_| { let (c, r) = nd.ffn_in(&d, il, nt, cfg.eps).expect("nemochonk: FFN input"); FfnIn::Host(c, r) }),
                };
                t_rb += t_r.elapsed().as_secs_f64();
                r
            };
            if let Some(want) = self.chk_mid.get(il) {
                let got = nd.streams(&lock()).unwrap();
                let (num, den) = got.iter().zip(want).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                eprintln!("CHECK dev layer {il} mixer: streams rel err {:.2e}", (num / den.max(1e-30)).sqrt());
            }
            let t1 = std::time::Instant::now();
            let upd = match (&l.ffn, fin) {
                (Some((_, _, Ffn::Dense { up, down })), FfnIn::Host(curs, _)) => Some(self.dense(up, down, &curs)),
                (Some(_), FfnIn::Host(curs, routed)) => Some(self.moe(il, &curs, &routed)),
                (Some(_), FfnIn::Ahead(route, shared)) => {
                    let (a, ng, nl) = (ahead.unwrap(), nt * cfg.n_expert, nt * cfg.latent);
                    let mut logits = a.take(route, 0, ng + nl).expect("nemochonk: router logits and latent");
                    let lat = logits.split_off(ng);
                    let shared = Box::new(|| a.take(shared, ng + nl, nt * cfg.n_embd).expect("nemochonk: shared expert"));
                    Some(self.moe_routed(il, &logits, &lat, &[], Some(shared), nt))
                }
                _ => None,
            };
            if let Some(upd) = upd { nd.ffn_out(&lock(), il, &upd).expect("nemochonk: FFN output"); }
            t_ffn += t1.elapsed().as_secs_f64();
            if let Some(want) = self.chk.get(il) {
                let got = nd.streams(&lock()).unwrap();
                let (num, den) = got.iter().zip(want).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                eprintln!("CHECK dev layer {il} ({}): streams rel err {:.2e}", if matches!(l.mixer, Mixer::Gdp { .. }) { "gdp" } else { "attn" }, (num / den.max(1e-30)).sqrt());
            }
        }
        if self.kv_dev { self.dev_rows = p0 + nt; }
        let from = if !want { nt } else if self.all_logits { 0 } else { nt - 1 };
        // An MTP head reads the normed trunk row of every token.
        let all = self.mtp.is_some();
        let (logits, hs) = if want || all { nd.head(&lock(), &self.out_w, nt, from, all, cfg.eps).expect("nemochonk: head") } else { (vec![], vec![]) };
        self.rows = hs;
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!("PROF {nt} at {p0}: {:.0} ms (mixers {:.0} queued + {:.0} waited, ffn {:.0}), {} GPU round trips [device streams]", t0.elapsed().as_secs_f64() * 1e3, t_mix * 1e3, t_rb * 1e3, t_ffn * 1e3,
                crate::deepseek::mat::TRIPS.swap(0, Relaxed));
            { let t = &crate::deepseek::mat::RELU2_T; eprintln!("  relu2 call: host setup {:.1} ms, queue {:.1} ms, wait+readback {:.1} ms", t[0].swap(0, Relaxed) as f64 / 1e6, t[1].swap(0, Relaxed) as f64 / 1e6, t[2].swap(0, Relaxed) as f64 / 1e6); }
            eprintln!("  moe: join {:.1} ms (cpu experts {:.1}, gpu side {:.1}), host routing {:.1} ms", JOIN_NS.swap(0, Relaxed) as f64 / 1e6, CPU_NS.swap(0, Relaxed) as f64 / 1e6, GPUS_NS.swap(0, Relaxed) as f64 / 1e6, ROUTE_NS.swap(0, Relaxed) as f64 / 1e6);
            eprintln!("  relu2_chunk {:.0} ms, moe proj {:.0} ms, lat_up {:.0} ms, experts in VRAM {} of {}, admitted {}", R2_NS.swap(0, Relaxed) as f64 / 1e6,
                M_PROJ_NS.swap(0, Relaxed) as f64 / 1e6, M_UP_NS.swap(0, Relaxed) as f64 / 1e6, HITS[0].swap(0, Relaxed), HITS[1].swap(0, Relaxed), ADMITS.swap(0, Relaxed));
        }
        logits
    }

    /// Whether a chunk of `nt` tokens that ends at key `nk` goes by the indexer's key lists: past `idx_top_k` keys, and on HIP
    /// from the start, where a list of all keys costs less than the readback for the host's attention.
    fn sel_chunk(&self, nt: usize, nk: usize) -> bool {
        nk > self.cfg.idx_top_k || nt >= gpu_moe_min() && self.gpu_attention() && crate::deepseek::mat::dev_info().is_some_and(|d| d.0 == "hip")
    }

    /// Whether the attention over more than `idx_top_k` keys runs over the rows on the card (`attention_prompt`): on the
    /// card's prompt path (`card_prompt`; its softmax and dot sums round differently from the host path's), with no dump.
    fn gpu_attention(&self) -> bool {
        !self.dumping() && !self.force_host && card_prompt() && std::env::var_os("STRATA_NEMO_NOGPUATT").is_none()
    }

    /// The indexer and the attention of a prompt chunk or a decode token on the GPU, its K/V rows already in `kv`
    /// (`idx_attn_rows`): the scores, the pick with the CPU path's order and tie-break (the higher score, then the lower
    /// position) and the attention over the picked keys. The GPU sums in its own order, so scores can differ from the CPU
    /// path's in the last bits and a near tie at the top-k border can pick another key. The K, V and indexer rows stay on
    /// the card under `card_key`, as f16 and f32 whatever `--kv` says. Returns [token][head][hd]; None without the kernels.
    fn attention_prompt(&self, il: usize, qp: &[f32], iq: &[f32], iw: &[f32], p0: usize, kv: &Kv) -> Option<Vec<f32>> {
        let cfg = &self.cfg;
        let (nh, hd, ih, id) = (cfg.n_head, cfg.head_dim, cfg.idx_heads, cfg.idx_dim);
        let (nt, wscale) = (qp.len() / (nh * hd), 1.0 / ((id * ih) as f32).sqrt());
        let w: Vec<f32> = iw.iter().map(|x| x * wscale).collect();
        crate::deepseek::mat::idx_attn_rows(self.card_key(il, 1), self.card_key(il, 0), p0, &kv.idx[..(p0 + nt) * id],
            &kv.k, &kv.v, qp, iq, &w, nh, hd, ih, id, cfg.idx_top_k)
    }

    /// Layer `il`; the MTP head is the one after the last.
    fn layer_at(&self, il: usize) -> &Layer<'a> {
        if il < self.layers.len() { &self.layers[il] } else { &self.mtp.as_ref().expect("nemochonk: no MTP head").layer }
    }

    fn dense(&self, up: &Mat, down: &Mat, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let mut y = matvec_rows(up, &rows_of(curs));
        y.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
        let out = matvec_rows(down, &y.chunks_exact(up.rows).collect::<Vec<_>>());
        out.chunks_exact(down.rows).map(|c| c.to_vec()).collect()
    }

    /// Recurrent layer: conv over time, three Householder updates of a delta-net state per token, gated output.
    fn gdp(&self, il: usize, curs: &[Vec<f32>], rec: &mut Rec) -> Vec<Vec<f32>> {
        let Mixer::Gdp { q, k, v, o, gate, alpha, beta, conv, a, dt_b, norm } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let (h, d, dv, r) = (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let channels = h * (d + r * (d + dv));
        let xs = rows_of(curs);
        let nt = curs.len();
        let t_proj = std::time::Instant::now();
        let mut p = proj(&[q, k, v, alpha, beta, gate], &xs).into_iter();
        let (qp, kp, vp, al, be, gt) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap());
        PROJ_NS.fetch_add(t_proj.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let scale = 1.0 / (d as f32).sqrt();
        let t_core = std::time::Instant::now();
        // Conv input: the three rows before this chunk, then the chunk's q, k and v.
        let mut inp = std::mem::take(&mut rec.conv);
        inp.reserve(nt * channels);
        for t in 0..nt {
            inp.extend_from_slice(&qp[t * h * d..(t + 1) * h * d]);
            inp.extend_from_slice(&kp[t * h * d * r..(t + 1) * h * d * r]);
            inp.extend_from_slice(&vp[t * h * dv * r..(t + 1) * h * dv * r]);
        }
        // out[c] = sum_j w[c][j] * input[t - 3 + j], then silu.
        let mut mixed = vec![0f32; nt * channels];
        mixed.par_chunks_mut(channels).enumerate().for_each(|(t, m)| {
            for (c, m) in m.iter_mut().enumerate() {
                let w = &conv[c * 4..c * 4 + 4];
                *m = silu(w[0] * inp[t * channels + c] + w[1] * inp[(t + 1) * channels + c] + w[2] * inp[(t + 2) * channels + c] + w[3] * inp[(t + 3) * channels + c]);
            }
        });
        rec.conv = inp[nt * channels..].to_vec();
        // Per token and head: the normalized q and k of each update, the decay and the update strengths.
        let mut qn = vec![0f32; nt * h * d];
        qn.par_chunks_mut(d).enumerate().for_each(|(i, x)| {
            let (t, hd) = (i / h, i % h);
            x.copy_from_slice(&mixed[t * channels + hd * d..][..d]);
            l2_norm(x, 1e-6);
        });
        let mut kn = vec![0f32; nt * r * h * d];
        kn.par_chunks_mut(d).enumerate().for_each(|(i, x)| {
            let (t, step, hd) = (i / (r * h), i / h % r, i % h);
            x.copy_from_slice(&mixed[t * channels + h * d + step * h * d + hd * d..][..d]);
            l2_norm(x, 1e-6);
        });
        let gs: Vec<f32> = (0..nt * h).map(|i| {
            let g = softplus(al[i] + dt_b[i % h]) * a[i % h];
            cfg.decay_min.map_or(g, |m| g.clamp(m, 0.0)).exp()
        }).collect();
        let bs: Vec<f32> = be.iter().map(|&x| sigmoid(x)).collect();
        let outs = if nt >= 16 && dv % 32 == 0 {
            scan_rows::<32>(&mut rec.state, &mixed, &qn, &kn, &gs, &bs, h, d, dv, scale)
        } else {
            // Every row of a head's state evolves on its own, so a task takes one row through all the tokens: the row stays
            // in cache, and a head's 64 rows run on different threads.
            let rows: Vec<Vec<f32>> = rec.state.par_chunks_mut(d).enumerate().map(|(idx, row)| {
                let (hd, j) = (idx / dv, idx % dv);
                let mut res = vec![0f32; nt];
                for t in 0..nt {
                    // The decay is applied on the first update only.
                    let e = gs[t * h + hd];
                    for x in row.iter_mut() { *x *= e; }
                    for step in 0..r {
                        let kh = &kn[((t * r + step) * h + hd) * d..][..d];
                        let vv = mixed[t * channels + h * d * (1 + r) + step * h * dv + hd * dv + j];
                        let delta = (vv - dot(row, kh)) * bs[(t * r + step) * h + hd];
                        for (x, kk) in row.iter_mut().zip(kh) { *x += delta * kk; }
                    }
                    // The state is read after the last update.
                    res[t] = dot(row, &qn[(t * h + hd) * d..][..d]) * scale;
                }
                res
            }).collect();
            (0..nt).map(|t| rows.iter().map(|r| r[t]).collect()).collect()
        };
        CORE_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if self.dumping() {
            // llama.cpp's `attn_output` holds the read of every update ([128, heads, 3 * tokens]); only the last update of
            // a token carries the output, and `new_state` pads the value width to 128.
            let mut o3 = vec![0f32; nt * r * h * d];
            for (t, out) in outs.iter().enumerate() {
                for hd in 0..h { o3[(((t * r + r - 1) * h) + hd) * d..][..dv].copy_from_slice(&out[hd * dv..(hd + 1) * dv]); }
            }
            self.tr("attn_output", il as i32, &o3);
            let mut st = vec![0f32; h * d * d];
            for hd in 0..h { st[hd * d * d..][..dv * d].copy_from_slice(&rec.state[hd * dv * d..(hd + 1) * dv * d]); }
            self.tr("new_state", il as i32, &st);
        }
        let t_tail = std::time::Instant::now();
        // Gate, per-head RMS norm over the value width, then the output projection.
        let mut act: Vec<Vec<f32>> = outs;
        for (t, out) in act.iter_mut().enumerate() {
            for (j, x) in out.iter_mut().enumerate() { *x *= silu(gt[t * h * dv + j]); }
            if self.dumping() { self.tr("dbg_gated", il as i32, out); }
            let mut tmp = vec![0f32; dv];
            for (c, ch) in out.chunks_exact_mut(dv).enumerate() {
                let ones = vec![1f32; dv];
                rms_norm_w(ch, &ones, cfg.eps, &mut tmp);
                for (j, x) in ch.iter_mut().enumerate() { *x = tmp[j] * norm[c * dv + j]; }
            }
            if self.dumping() { self.tr("dbg_normed", il as i32, out); }
        }
        TAIL_NS.fetch_add(t_tail.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let t_wo = std::time::Instant::now();
        let y = matvec_rows(o, &rows_of(&act));
        WO_NS.fetch_add(t_wo.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        y.chunks_exact(o.rows).map(|c| c.to_vec()).collect()
    }

    /// Attention layer: one K/V head, no positions, over the keys the indexer picks (all of them while the context is
    /// no longer than `top_k`).
    fn attention(&self, il: usize, curs: &[Vec<f32>], p0: usize, kv: &mut Kv) -> Vec<Vec<f32>> {
        let Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, q_norm, .. } = &self.layer_at(il).mixer else { unreachable!() };
        let cfg = &self.cfg;
        let (nh, hd, nt) = (cfg.n_head, cfg.head_dim, curs.len());
        let xs = rows_of(curs);
        let mut p = proj(&[q, k, v, idx_k], &xs).into_iter();
        let (qp, kp, vp, ik) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap());
        self.kv_extend(il, kv, &kp, &vp, &ik, nt);
        // The indexer is skipped while no query can see more than `top_k` keys.
        let sel_on = p0 + nt > cfg.idx_top_k;
        let (iq, iw) = if sel_on {
            let normed: Vec<Vec<f32>> = curs.iter().map(|c| { let mut y = vec![0f32; c.len()]; layer_norm(c, &q_norm.0, &q_norm.1, cfg.norm_eps, &mut y); y }).collect();
            (matvec_rows(idx_q, &rows_of(&normed)), matvec_rows(idx_w, &xs))
        } else { (vec![], vec![]) };
        let att = self.attention_core(il, &qp, &iq, &iw, p0, kv, nt, true);
        let y = matvec_rows(o, &att.chunks_exact(nh * hd).collect::<Vec<_>>());
        y.chunks_exact(o.rows).map(|c| c.to_vec()).collect()
    }

    /// The chunk's K, V and indexer-key rows (the keys layer-normed) into the cache `kv`, rounded to f16.
    fn kv_extend(&self, il: usize, kv: &mut Kv, kp: &[f32], vp: &[f32], ik: &[f32], nt: usize) {
        let Mixer::Attn { k_norm, .. } = &self.layer_at(il).mixer else { unreachable!() };
        let cfg = &self.cfg;
        let (hd, id) = (cfg.head_dim, cfg.idx_dim);
        let mut nk = vec![0f32; id];
        for t in 0..nt {
            layer_norm(&ik[t * id..(t + 1) * id], &k_norm.0, &k_norm.1, cfg.norm_eps, &mut nk);
            kv.idx.extend(round_f16(&nk));
            kv.k.extend(round_f16(&kp[t * hd..(t + 1) * hd]));
            kv.v.extend(round_f16(&vp[t * hd..(t + 1) * hd]));
        }
    }

    /// The attention of a chunk of `nt` queries `qp` at `p0` over the cache `kv` (the chunk's rows in it), the indexer
    /// queries `iq` and weights `iw` given when some query sees more than `idx_top_k` keys; `try_sel` false skips the key
    /// selection on the card (`attention_prompt`). Returns [token][head][hd] before the output projection.
    #[allow(clippy::too_many_arguments)]
    fn attention_core(&self, il: usize, qp: &[f32], iq: &[f32], iw: &[f32], p0: usize, kv: &mut Kv, nt: usize, try_sel: bool) -> Vec<f32> {
        let cfg = &self.cfg;
        let (nh, hd) = (cfg.n_head, cfg.head_dim);
        let (ih, id) = (cfg.idx_heads, cfg.idx_dim);
        let sel_on = p0 + nt > cfg.idx_top_k;
        let wscale = 1.0 / ((id * ih) as f32).sqrt();
        let scale = 1.0 / (hd as f32).sqrt();
        let t_core = std::time::Instant::now();
        // The prompt path on the card: the indexer and the attention over the rows it keeps there.
        if sel_on && self.gpu_attention() {
            if try_sel && let Some(a) = self.attention_prompt(il, qp, iq, iw, p0, kv) {
                ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                return a;
            }
            cpu_fallback(ATT);
        }
        // A decode step takes the card's sparse attention on Vulkan; a prompt chunk, and CUDA, only with `STRATA_NEMO_FAST`.
        let sparse = fast() || nt <= super::dev::ROWS && crate::deepseek::mat::dev_info().is_some_and(|i| i.0 == "vulkan");
        if sel_on && sparse && !self.force_host && !self.dumping()
            && (ih, id, cfg.idx_top_k, nh, hd) == (4, 128, 2048, 16, 256)
            && std::env::var_os("STRATA_NEMO_NOGPUATT").is_none()
            && let Some(d) = crate::deepseek::mat::dev::get()
        {
            let got = d.lock().unwrap().nemo_sparse(&mut kv.sparse, &kv.k, &kv.v, &kv.idx, qp, iq, iw, nt, p0 + nt);
            if let Some(a) = got {
                ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                return a;
            }
            kv.sparse = None;
        }
        let (kc, vc, ic) = (&kv.k, &kv.v, &kv.idx);
        // The keys each query attends, ascending (None: all that precede it).
        let picks: Vec<Option<Vec<u32>>> = (0..nt).into_par_iter().map(|t| {
            let valid = p0 + t + 1;
            (sel_on && valid > cfg.idx_top_k).then(|| {
                let qs = &iq[t * ih * id..(t + 1) * ih * id];
                let ws = &iw[t * ih..(t + 1) * ih];
                let packed = (ih == 4).then(|| pack_heads::<4>(qs, id));
                let key = |p: usize| &ic[p * id..(p + 1) * id];
                let weight = |dots: [f32; 4]| -> f32 {
                    dots.into_iter().zip(ws).map(|(v, &w)| v.max(0.0) * w * wscale).sum()
                };
                let fill = |base: usize, out: &mut [(f32, u32)]| {
                    if let Some(q) = &packed {
                        packed_dots(q, out.len(), |i| key(base + i), |i, row| {
                            out[i] = (weight(row), (base + i) as u32);
                        });
                    } else {
                        for (i, dst) in out.iter_mut().enumerate() {
                            let p = base + i;
                            let s = (0..ih).map(|h| dot(&qs[h * id..(h + 1) * id], key(p)).max(0.0) * ws[h] * wscale).sum();
                            *dst = (s, p as u32);
                        }
                    }
                };
                let mut scored = vec![(0.0, 0); valid];
                if nt >= 4 {
                    fill(0, &mut scored);
                } else {
                    scored.par_chunks_mut(64).enumerate().for_each(|(i, out)| fill(i * 64, out));
                }
                scored.select_nth_unstable_by(cfg.idx_top_k - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                scored.truncate(cfg.idx_top_k);
                let mut p: Vec<u32> = scored.into_iter().map(|s| s.1).collect();
                p.sort_unstable();
                p
            })
        }).collect();
        if self.dumping() && sel_on {
            // llama.cpp's `indexer_top_k` layout: a row of `top_k` ids a token; -1 where a token has fewer keys.
            let mut rows = vec![-1i32; nt * cfg.idx_top_k];
            for (t, p) in picks.iter().enumerate() {
                let all: Vec<u32>;
                let p = match p { Some(p) => p, None => { all = (0..(p0 + t + 1) as u32).collect(); &all } };
                for (d, &k) in rows[t * cfg.idx_top_k..].iter_mut().zip(p) { *d = k as i32; }
            }
            self.tr("indexer_top_k", il as i32, &rows.iter().map(|&x| f32::from_bits(x as u32)).collect::<Vec<_>>());
        }
        let mut att = vec![0f32; nt * nh * hd];
        if !sel_on && !self.dumping() && std::env::var_os("STRATA_NEMO_NOGPUATT").is_none()
            && let Some(d) = crate::deepseek::mat::dev::get()
        {
            let got = { let d = d.lock().unwrap(); d.nemo_attn_chunk(qp, &kv.k, &kv.v, p0, nt, nh, hd, scale) };
            if let Some(a) = got {
                ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                return a;
            }
            if nt >= gpu_moe_min() { cpu_fallback(ATT); }
        }
        att.par_chunks_mut(nh * hd).zip(picks.into_par_iter()).enumerate().for_each(|(t, (out, picked))| {
            let keys = picked.unwrap_or_else(|| (0..(p0 + t + 1) as u32).collect());
            let n = keys.len();
            let query = &qp[t * nh * hd..(t + 1) * nh * hd];
            let normalize = |p: &mut [f32]| {
                let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                let mut z = 0f32;
                for s in p.iter_mut() { *s = (*s - mx).exp(); z += *s; }
                for s in p.iter_mut() { *s /= z; }
            };
            if nh == 16 && n > 0 {
                let offset = |i: usize| keys[i] as usize * hd;
                if nt >= 4 {
                    grouped_attention::<16>(query, out, kc, vc, n, scale, offset, normalize);
                } else {
                    // For short chunks, parallelize across groups of heads sharing the same KV rows.
                    out.par_chunks_mut(4 * hd).zip(query.par_chunks(4 * hd)).for_each(|(rows, q)| {
                        grouped_attention::<4>(q, rows, kc, vc, n, scale, offset, normalize);
                    });
                }
                return;
            }
            if nt >= 4 {
                let mut sc = vec![0f32; nh * n];
                for (i, &k) in keys.iter().enumerate() {
                    let key = &kc[k as usize * hd..(k as usize + 1) * hd];
                    for h in 0..nh { sc[h * n + i] = dot(&query[h * hd..(h + 1) * hd], key) * scale; }
                }
                for p in sc.chunks_exact_mut(n) { normalize(p); }
                for (i, &k) in keys.iter().enumerate() {
                    let vr = &vc[k as usize * hd..(k as usize + 1) * hd];
                    for h in 0..nh {
                        let w = sc[h * n + i];
                        for (x, vv) in out[h * hd..(h + 1) * hd].iter_mut().zip(vr) { *x += w * vv; }
                    }
                }
                return;
            }
            out.par_chunks_mut(hd).enumerate().for_each(|(h, o)| {
                let qh = &qp[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                let mut p: Vec<f32> = keys.iter().map(|&k| dot(qh, &kc[k as usize * hd..(k as usize + 1) * hd]) * scale).collect();
                let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                let mut z = 0f32;
                for s in p.iter_mut() { *s = (*s - mx).exp(); z += *s; }
                for (s, &k) in p.iter().zip(&keys) {
                    let w = s / z;
                    for (x, vv) in o.iter_mut().zip(&vc[k as usize * hd..(k as usize + 1) * hd]) { *x += w * vv; }
                }
            });
        });
        ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        att
    }

    /// The routed experts of a prompt chunk on the GPU: every expert in VRAM or streamed up (`staged`), in groups that
    /// bound the temporary VRAM, each group one `relu2_chunk` call; a group the GPU cannot take runs on the CPU. Fast
    /// mode runs all of them in one `relu2_stream` call.
    /// Returns the weighted sums of the experts' down rows per token, and the shared expert's down rows (`shared`
    /// when the device path already produced them, else computed from `sh_act`).
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_chunk(&self, by_e: &std::collections::BTreeMap<usize, Vec<(usize, usize)>>, sels: &[Vec<(usize, f32)>], lat: &[f32],
                         sh_act: &[f32], up_exps: &Mat, down_exps: &Mat, down_sh: &Mat, shared: Option<Vec<f32>>) -> (Vec<Vec<f32>>, Vec<f32>) {
        let cfg = &self.cfg;
        let (ne, nl, nt, k) = (cfg.n_expert, cfg.latent, sels.len(), cfg.n_used);
        let speed = fast() && self.device_moe;
        let cpumin: usize = std::env::var("STRATA_NEMO_CPUMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(if speed { 4 } else { 24 });
        let exs: Vec<(usize, &Vec<(usize, usize)>, Mat, Mat)> = by_e.iter().map(|(&e, uses)| {
            // Reserve cache space for hot experts across the model. Otherwise the
            // first few layers can fill it with experts used only once in the prompt.
            if speed && uses.len() <= cpumin {
                let up = up_exps.expert_host(e, ne);
                let down = down_exps.expert_host(e, ne);
                let cached = crate::deepseek::mat::dev::get().is_some_and(|d| {
                    let d = d.lock().unwrap();
                    d.resident(up.data) && d.resident(down.data)
                });
                if !cached { return (e, uses, up.staged(), down.staged()); }
            }
            let (up, down) = self.cached_expert(up_exps, down_exps, e);
            // An expert with only one matrix in VRAM streams both: the call needs them on one device.
            let both = up.gpu.is_some_and(|g| g != crate::deepseek::mat::dev::STAGED) && down.gpu.is_some_and(|g| g != crate::deepseek::mat::dev::STAGED);
            if both { (e, uses, up, down) } else { (e, uses, up_exps.expert_host(e, ne).staged(), down_exps.expert_host(e, ne).staged()) }
        }).collect();
        let resident = exs.iter().filter(|x| x.2.gpu != Some(crate::deepseek::mat::dev::STAGED)).count();
        HITS[0].fetch_add(resident as u64, std::sync::atomic::Ordering::Relaxed);
        HITS[1].fetch_add(exs.len() as u64, std::sync::atomic::Ordering::Relaxed);
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            const NB: usize = 6;
            let edges = [1usize, 5, 9, 17, 33, usize::MAX];
            let mut cnt = [0usize; NB];
            let mut bts = [0usize; NB];
            let mut tot = 0usize;
            for x in &exs {
                if x.2.gpu != Some(crate::deepseek::mat::dev::STAGED) { continue; }
                let n = x.1.len();
                let b = edges.iter().position(|&e| n < e).unwrap_or(NB - 1);
                cnt[b] += 1;
                bts[b] += x.2.data.len() + x.3.data.len();
                tot += x.2.data.len() + x.3.data.len();
            }
            let names = ["1", "2..4", "5..8", "9..16", "17..32", "33+"];
            let line: Vec<String> = (0..NB).map(|i| format!("{}: {} ({:.1}%)", names[i], cnt[i], if tot > 0 { 100.0 * bts[i] as f64 / tot as f64 } else { 0.0 })).collect();
            eprintln!("CHUNK HIST staged experts {} ({} MiB): {}", cnt.iter().sum::<usize>(), tot >> 20, line.join("  "));
        }
        // Staged experts with at most `STRATA_NEMO_CPUMIN` token uses run on the CPU concurrently with the GPU groups.
        let staged = |x: &(usize, &Vec<(usize, usize)>, Mat, Mat)| x.2.gpu == Some(crate::deepseek::mat::dev::STAGED);
        let (cpu_exs, gpu_exs): (Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)>, Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)>) =
            exs.iter().partition(|x| cpumin > 0 && staged(x) && x.1.len() <= cpumin);
        // Fast mode takes every expert in one call: `relu2_stream` moves the staged ones through its slots. The default
        // runs groups that bound the temporary VRAM. A token's experts are summed by those groups in both.
        let one_call = speed && nt > 1;
        let budget = 192usize << 20;
        // Match the AVX2 Q8_K dots. Keep the CPU activation and combine, including
        // the original order of small staged experts at the end of the sum.
        use crate::quant::GgmlType::{IQ1S, IQ2S, IQ2XS, IQ2XXS};
        let supported = |m: &Mat| matches!(m.ty, IQ1S | IQ2S | IQ2XS | IQ2XXS);
        let exact_iq = !self.device_moe && supported(up_exps) && supported(down_exps)
            && cfg!(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))
            && ["STRATA_SCALAR", "STRATA_AVX512", "STRATA_CPU_REF", "STRATA_NEMO_CUDA_MOE"]
                .iter().all(|name| std::env::var_os(name).is_none());
        let sums_gpu = || {
            let mut sums = vec![vec![0f32; nl]; nt];
            let exs = &gpu_exs;
            // The end of the group that starts at expert i.
            let group_end = |i: usize| {
                let (mut j, mut bytes) = (i, 0usize);
                while j < exs.len() && (j == i || bytes + exs[j].2.data.len() + exs[j].3.data.len() <= budget) {
                    if exs[j].2.gpu == Some(crate::deepseek::mat::dev::STAGED) { bytes += exs[j].2.data.len() + exs[j].3.data.len(); }
                    j += 1;
                }
                j
            };
            let mut i = 0;
            while i < exs.len() {
                let j = if one_call { exs.len() } else { group_end(i) };
                let g = &exs[i..j];
                let ups: Vec<Mat> = g.iter().map(|x| x.2).collect();
                let downs: Vec<Mat> = g.iter().map(|x| x.3).collect();
                let t_r2 = std::time::Instant::now();
                let got = if self.device_moe {
                    let pairs: Vec<Vec<_>> = g.iter().map(|x| x.1.iter().map(|&(t, kk)| (t, kk, sels[t][kk].1)).collect()).collect();
                    if one_call {
                        let mut sums = Vec::with_capacity(exs.len());
                        for s in 0.. {
                            if sums.len() == exs.len() { break; }
                            sums.resize(group_end(sums.len()), s);
                        }
                        crate::deepseek::mat::relu2_stream(&ups, &downs, &pairs, &sums, lat, k, RELU_CLAMP)
                    } else { crate::deepseek::mat::relu2_chunk(&ups, &downs, &pairs, lat, k, RELU_CLAMP) }
                } else { None };
                let iq_rows = || {
                    let dev = crate::deepseek::mat::dev::get()?;
                    let counts: Vec<_> = g.iter().map(|x| x.1.len()).collect();
                    let ids: Vec<_> = g.iter().flat_map(|x| x.1.iter().map(|&(t, _)| t as i32)).collect();
                    let mut h = dev.lock().unwrap().nemo_iq_rows(&ups, &counts, Some(&ids), lat)?;
                    h.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
                    dev.lock().unwrap().nemo_iq_rows(&downs, &counts, None, &h)
                };
                let rows = exact_iq.then(iq_rows).flatten();
                R2_NS.fetch_add(t_r2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                if let Some(y) = rows {
                    let uses = g.iter().flat_map(|x| x.1.iter());
                    for (&(t, kk), row) in uses.zip(y.chunks_exact(nl)) {
                        let w = sels[t][kk].1;
                        for (a, b) in sums[t].iter_mut().zip(row) { *a += w * b; }
                    }
                    i = j;
                    continue;
                }
                match got {
                    Some(y) => {
                        if std::env::var_os("STRATA_NEMO_CHECK").is_some() {
                            // The same group on the CPU, to compare the GPU kernel with.
                            let mut want = vec![0f32; nt * nl];
                            for x in g {
                                let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                                let (up, down) = (up_exps.expert_host(x.0, ne), down_exps.expert_host(x.0, ne));
                                let mut h = matvec_rows(&up, &xs);
                                h.iter_mut().for_each(|v| *v = relu_sqr(*v));
                                let o = matvec_rows(&down, &h.chunks_exact(up.rows).collect::<Vec<_>>());
                                for (&(t, kk), d) in x.1.iter().zip(o.chunks_exact(nl)) { for (a, b) in want[t * nl..(t + 1) * nl].iter_mut().zip(d) { *a += sels[t][kk].1 * b; } }
                            }
                            let num: f32 = want.iter().zip(&y).map(|(a, b)| (a - b) * (a - b)).sum();
                            let den: f32 = want.iter().map(|a| a * a).sum();
                            eprintln!("CHECK group of {} experts: relu2_chunk vs CPU rel err {:.3e}", g.len(), (num / den).sqrt());
                        }
                        for (s, y) in sums.iter_mut().zip(y.chunks_exact(nl)) { for (a, b) in s.iter_mut().zip(y) { *a += b; } }
                    }
                    None => {
                        if self.device_moe { cpu_fallback(EXPERTS); }
                        let outs: Vec<Vec<f32>> = g.par_iter().map(|x| {
                            let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                            let (up, down) = (up_exps.expert_host(x.0, ne), down_exps.expert_host(x.0, ne));
                            let mut y = matvec_rows(&up, &xs);
                            y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                            matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                        }).collect();
                        for (x, dy) in g.iter().zip(&outs) {
                            for (&(t, kk), d) in x.1.iter().zip(dy.chunks_exact(nl)) { for (a, b) in sums[t].iter_mut().zip(d) { *a += sels[t][kk].1 * b; } }
                        }
                    }
                }
                i = j;
            }
            sums
        };
        let cpu_outs = || -> Vec<Vec<f32>> {
            let t = std::time::Instant::now();
            let r: Vec<Vec<f32>> = cpu_exs.par_iter().map(|x| {
                let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                let (up, down) = (up_exps.expert_host(x.0, ne), down_exps.expert_host(x.0, ne));
                let mut y = matvec_rows(&up, &xs);
                y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
            }).collect();
            CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            r
        };
        let t_join = std::time::Instant::now();
        // The GPU loop stays on this thread (its staging memcpy is the bottleneck and ran 10% slower on a pool worker);
        // the CPU experts run on the pool from a helper thread.
        let (mut sums, cpu_outs) = std::thread::scope(|sc| {
            let h = sc.spawn(cpu_outs);
            let sums = sums_gpu();
            (sums, h.join().expect("nemochonk: CPU experts"))
        });
        JOIN_NS.fetch_add(t_join.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // The CPU experts' contributions are added after the GPU groups.
        for (x, dy) in cpu_exs.iter().zip(&cpu_outs) {
            for (&(t, kk), d) in x.1.iter().zip(dy.chunks_exact(nl)) {
                let w = sels[t][kk].1;
                for (a, b) in sums[t].iter_mut().zip(d) { *a += w * b; }
            }
        }
        let shared = shared.unwrap_or_else(|| matvec_rows(down_sh, &sh_act.chunks_exact(down_sh.cols).collect::<Vec<_>>()));
        (sums, shared)
    }

    /// Latent MoE: routing on `routed`, experts on its 768-wide projection, the shared expert on `curs`.
    fn moe(&self, il: usize, curs: &[Vec<f32>], routed: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let Some((_, _, Ffn::Moe { gate_inp, lat_down, up_sh, down_sh, .. })) = &self.layer_at(il).ffn else { unreachable!() };
        let nt = curs.len();
        let rs = rows_of(routed);
        // The router, the latent projection and the shared expert's up read inputs that are all ready: one round trip.
        let t_m = std::time::Instant::now();
        let cs = rows_of(curs);
        // One token (decode, no dump): the shared expert's down joins the same round trip, so the grouped expert call below
        // is the only other one. A prompt chunk (no dump) does the same for the whole chunk (`nemo_moe_chunk_in`).
        // `STRATA_NEMO_NOFUSE=1` keeps the separate trips.
        let flat = |v: &[Vec<f32>]| v.iter().flat_map(|r| r.iter().copied()).collect::<Vec<f32>>();
        let fused: Option<(Vec<f32>, Vec<f32>, Vec<f32>)> = if self.device_moe && !self.dumping() && std::env::var_os("STRATA_NEMO_NOFUSE").is_none() {
            let dev = || crate::deepseek::mat::dev::get().map(|d| d.lock().unwrap());
            if nt == 1 && nt < gpu_moe_min() {
                dev().and_then(|d| d.nemo_moe_in(gate_inp, lat_down, up_sh, down_sh, &routed[0], &curs[0], RELU_CLAMP))
            } else if nt > 1 {
                let (xr, xc) = (flat(routed), flat(curs));
                let got = dev().and_then(|d| d.nemo_moe_chunk_in(gate_inp, lat_down, up_sh, down_sh, &xr, &xc, nt, RELU_CLAMP));
                if got.is_none() { cpu_fallback(MOE_IN); }
                got
            } else { None }
        } else { None };
        let (logits, lat, sh_act, pre_shared) = match fused {
            Some((lg, la, sh)) => {
                if nt > 1 && std::env::var_os("STRATA_NEMO_CHECK").is_some() {
                    // The same inputs through the host path, to compare the device chunk with.
                    let mut p = proj_x(&[(gate_inp, &rs), (lat_down, &rs), (up_sh, &cs)]).into_iter();
                    let (wl, wla, want_sh) = (p.next().unwrap(), p.next().unwrap(), p.nth(0).unwrap());
                    let mut ha = want_sh;
                    ha.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
                    let wsh = matvec_rows(down_sh, &ha.chunks_exact(down_sh.cols).collect::<Vec<_>>());
                    let rel = |a: &[f32], b: &[f32]| {
                        let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2)));
                        (n / d.max(1e-30)).sqrt()
                    };
                    eprintln!("CHECK shared expert layer {il}: rel err {:.3e}", rel(&sh, &wsh));
                    eprintln!("CHECK moe proj layer {il}: logits {:.3e} latent {:.3e}", rel(&lg, &wl), rel(&la, &wla));
                }
                (lg, la, Vec::new(), Some(sh))
            }
            None => {
                let mut p = proj_x(&[(gate_inp, &rs), (lat_down, &rs), (up_sh, &cs)]).into_iter();
                let (logits, lat, mut sh_act) = (p.next().unwrap(), p.next().unwrap(), p.nth(0).unwrap());
                sh_act.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
                (logits, lat, sh_act, None)
            }
        };
        M_PROJ_NS.fetch_add(t_m.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        self.moe_routed(il, &logits, &lat, &sh_act, pre_shared.map(|s| Box::new(move || s) as Box<dyn FnOnce() -> Vec<f32>>), nt)
    }

    /// `moe` from the router logits and the latent on. The shared expert's rows come from `shared`, called once the routed
    /// experts are done, or without it from its activations `sh_act`.
    fn moe_routed(&self, il: usize, logits: &[f32], lat: &[f32], sh_act: &[f32], shared: Option<Box<dyn FnOnce() -> Vec<f32> + '_>>, nt: usize) -> Vec<Vec<f32>> {
        let Some((_, _, Ffn::Moe { up_exps, down_exps, down_sh, .. })) = &self.layer_at(il).ffn else { unreachable!() };
        let cfg = &self.cfg;
        let nl = cfg.latent;
        if self.dumping() && nt == 1 { self.tr("ffn_moe_logits", il as i32, logits); }
        let (sels, by_e) = self.select(il, logits);
        let big = nt >= gpu_moe_min() && crate::deepseek::mat::dev_info().is_some();
        if big { self.count_uses(il, nt, &by_e); }
        let (sums, shared): (Vec<Vec<f32>>, Vec<f32>) = if big {
            self.moe_experts_chunk(&by_e, &sels, lat, sh_act, up_exps, down_exps, down_sh, shared.map(|s| s()))
        } else {
            // Where each expert runs: the ones in VRAM on the GPU (one round trip for the ups, one for the downs), the
            // others on the CPU from the mapped file, both at once. `cached_expert` fills free expert-cache room
            // and never evicts.
            let mut exs: Vec<(usize, &Vec<(usize, usize)>, Mat, Mat)> = by_e.iter()
                .map(|(&e, uses)| { let (up, down) = self.cached_expert(up_exps, down_exps, e); (e, uses, up, down) }).collect();
            let resident = |x: &(usize, &Vec<(usize, usize)>, Mat, Mat)| x.2.gpu.is_some() && x.3.gpu.is_some();
            HITS[0].fetch_add(exs.iter().filter(|x| resident(x)).count() as u64, std::sync::atomic::Ordering::Relaxed);
            HITS[1].fetch_add(exs.len() as u64, std::sync::atomic::Ordering::Relaxed);
            // The cache follows what the text routes to: the most used of the experts that missed may take the slots of
            // a less used resident one (`Dev::admit`, one expert a layer at most). `STRATA_NEMO_NOADMIT=1` and
            // `--fixed-experts` turn it off. While a prompt borrows the cache (the MTP head runs then too) no slot may change
            // hands: the loan's plan holds their addresses.
            // Between steps of the device route (the MTP head runs then) its own admission decides: what it looks up counts nothing here.
            if !self.fixed && !self.route.live && self.lend.lock().unwrap().is_none() && std::env::var_os("STRATA_NEMO_NOADMIT").is_none() && let Some(d) = crate::deepseek::mat::dev::get() {
                let mut d = d.lock().unwrap();
                let mat = |m: Mat<'a>| (m.data, m.ty, m.rows, m.cols, m.scale);
                let miss: Vec<usize> = (0..exs.len()).filter(|&i| !resident(&exs[i])).collect();
                let cands: Vec<_> = miss.iter().map(|&i| [mat(exs[i].2), mat(exs[i].3)]).collect();
                if let Some(c) = d.admit(&cands) {
                    let x = &mut exs[miss[c]];
                    for m in [&mut x.2, &mut x.3] { m.gpu = d.ex.get(&(m.data.as_ptr() as usize)).map(|&p| d.exs[p].0); }
                    ADMITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            let gather = |uses: &Vec<(usize, usize)>| -> Vec<f32> { uses.iter().flat_map(|&(t, _)| lat[t * nl..(t + 1) * nl].iter().copied()).collect() };
            if let Some(shared) = shared {
                // The experts in VRAM run as one grouped pair of GEMMs, the others on the CPU at the same time.
                let g: Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)> = exs.iter().filter(|x| resident(x)).collect();
                let c: Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)> = exs.iter().filter(|x| !resident(x)).collect();
                let cpu_run = |list: &[&(usize, &Vec<(usize, usize)>, Mat, Mat)]| -> Vec<Vec<f32>> {
                    list.par_iter().map(|x| {
                        let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                        let (up, down) = (Mat { gpu: None, ..x.2 }, Mat { gpu: None, ..x.3 });
                        let mut y = matvec_rows(&up, &xs);
                        y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                        matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                    }).collect()
                };
                let (ups, downs): (Vec<Mat>, Vec<Mat>) = g.iter().map(|x| (x.2, x.3)).unzip();
                let pairs: Vec<Vec<(usize, usize, f32)>> = g.iter().map(|x| x.1.iter().map(|&(t, k)| (t, k, sels[t][k].1)).collect()).collect();
                let t_join = std::time::Instant::now();
                let (gsum, cpu_out) = rayon::join(|| {
                    let t = std::time::Instant::now();
                    let r = if g.is_empty() { Some(vec![0f32; nt * nl]) } else { crate::deepseek::mat::relu2_chunk(&ups, &downs, &pairs, lat, cfg.n_used, RELU_CLAMP) };
                    GPUS_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    r
                }, || { let t = std::time::Instant::now(); let r = cpu_run(&c); CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); r });
                JOIN_NS.fetch_add(t_join.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                // A grouped call the GPU refused (a scaled matrix, no room): those experts run on the CPU after all.
                let (mut sums, extra): (Vec<Vec<f32>>, Vec<Vec<f32>>) = match gsum {
                    Some(v) => (v.chunks_exact(nl).map(|c| c.to_vec()).collect(), vec![]),
                    None => (vec![vec![0f32; nl]; nt], cpu_run(&g)),
                };
                // The CPU experts of a token are added in its selection order.
                let mut add: Vec<Vec<(usize, &[f32])>> = vec![vec![]; nt];
                let cpu_list: Vec<&&(usize, &Vec<(usize, usize)>, Mat, Mat)> = if extra.is_empty() { c.iter().collect() } else { c.iter().chain(g.iter()).collect() };
                let outs = cpu_out.iter().chain(extra.iter());
                for (x, dy) in cpu_list.iter().zip(outs) {
                    for (&(t, k), d) in x.1.iter().zip(dy.chunks_exact(nl)) { add[t].push((k, d)); }
                }
                for (t, a) in add.iter_mut().enumerate() {
                    a.sort_by_key(|x| x.0);
                    for &(k, d) in a.iter() { let w = sels[t][k].1; for j in 0..nl { sums[t][j] += w * d[j]; } }
                }
                return self.moe_finish(il, sums, shared(), nt);
            }
            // The shared expert's down rides in the round trip of the routed downs.
            let gpu_side = || -> (Vec<Vec<f32>>, Vec<f32>) {
                let t = std::time::Instant::now();
                let r = (|| {
                let g: Vec<_> = exs.iter().filter(|x| resident(x)).collect();
                let x: Vec<f32> = g.iter().flat_map(|x| gather(x.1)).collect();
                let mut y = if g.is_empty() { vec![] } else { matvec_rows_many(&g.iter().map(|x| (x.2, x.1.len())).collect::<Vec<_>>(), &x) };
                y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                y.extend_from_slice(sh_act);
                let mut jobs: Vec<(Mat, usize)> = g.iter().map(|x| (x.3, x.1.len())).collect();
                jobs.push((*down_sh, nt));
                let d = matvec_rows_many(&jobs, &y);
                let mut at = 0;
                let outs = g.iter().map(|x| { at += x.1.len() * nl; d[at - x.1.len() * nl..at].to_vec() }).collect();
                (outs, d[at..].to_vec())
                })();
                GPUS_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                r
            };
            let cpu_side = || -> Vec<Vec<f32>> {
                let t = std::time::Instant::now();
                let c: Vec<_> = exs.iter().filter(|x| !resident(x)).collect();
                let r = c.par_iter().map(|x| {
                    let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                    // An expert with only one matrix in VRAM runs wholly on the CPU: its GPU half would cost a round trip.
                    let (up, down) = (Mat { gpu: None, ..x.2 }, Mat { gpu: None, ..x.3 });
                    let mut y = matvec_rows(&up, &xs);
                    y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                    matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                }).collect();
                CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                r
            };
            let t_join = std::time::Instant::now();
            let ((mut a, shared), mut b) = rayon::join(gpu_side, cpu_side);
            JOIN_NS.fetch_add(t_join.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            let (mut a, mut b) = (a.drain(..), b.drain(..));
            let res: Vec<Vec<f32>> = exs.iter().map(|x| if resident(x) { a.next().unwrap() } else { b.next().unwrap() }).collect();
            let mut ds: Vec<Vec<&[f32]>> = sels.iter().map(|s| vec![&[][..]; s.len()]).collect();
            for (x, dy) in exs.iter().zip(&res) {
                for (&(t, k), d) in x.1.iter().zip(dy.chunks_exact(nl)) { ds[t][k] = d; }
            }
        // The experts of a token are summed in its selection order.
        let sums: Vec<Vec<f32>> = (0..nt).map(|t| {
            let mut sum = vec![0f32; nl];
            for (d, &(_, w)) in ds[t].iter().zip(&sels[t]) { for j in 0..nl { sum[j] += w * d[j]; } }
            sum
        }).collect();
        (sums, shared)
        };
        self.moe_finish(il, sums, shared, nt)
    }

    /// Per token of MoE layer `il`: the experts with the best sigmoid score plus bias, weighted by the plain score; and
    /// per expert its (token, slot) uses.
    #[allow(clippy::type_complexity)]
    fn select(&self, il: usize, logits: &[f32]) -> (Vec<Vec<(usize, f32)>>, std::collections::BTreeMap<usize, Vec<(usize, usize)>>) {
        let Some((_, _, Ffn::Moe { bias, .. })) = &self.layer_at(il).ffn else { unreachable!() };
        let cfg = &self.cfg;
        let ne = cfg.n_expert;
        let t_route = std::time::Instant::now();
        let sels: Vec<Vec<(usize, f32)>> = logits.par_chunks_exact(ne).map(|lg| {
            let probs: Vec<f32> = lg.iter().map(|&x| sigmoid(x)).collect();
            let idx = top_experts(&probs, bias, cfg.n_used);
            let mut w: Vec<f32> = idx.iter().map(|&e| probs[e]).collect();
            if cfg.weights_norm {
                let sum = w.iter().sum::<f32>().max(6.103515625e-5);
                for x in &mut w { *x /= sum; }
            }
            for x in &mut w { *x *= cfg.weights_scale; }
            idx.into_iter().zip(w).collect()
        }).collect();
        if self.dumping() {
            // Expert ids as i32, like llama.cpp's `ffn_moe_topk`.
            let ids: Vec<f32> = sels.iter().flat_map(|s| s.iter().map(|x| f32::from_bits(x.0 as u32))).collect();
            self.tr("ffn_moe_topk", il as i32, &ids);
        }
        if il < cfg.n_layer { for (t, s) in sels.iter().enumerate() { devroute::note_picks(self.toks.len() - sels.len() + t, il, s.iter().map(|x| x.0)); } }
        let by_e = Self::by_expert(&sels);
        ROUTE_NS.fetch_add(t_route.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        (sels, by_e)
    }

    /// Adds a prompt chunk's uses of layer `il`'s experts to `uses`.
    fn count_uses(&self, il: usize, nt: usize, by_e: &std::collections::BTreeMap<usize, Vec<(usize, usize)>>) {
        let ne = self.cfg.n_expert;
        let mut u = self.uses.lock().unwrap();
        let (uses, total) = &mut *u;
        uses.resize((self.layers.len() + self.mtp.is_some() as usize) * ne, 0.0);
        // The first layer with experts starts a chunk.
        if (0..il).all(|l| !matches!(self.layers[l].ffn, Some((_, _, Ffn::Moe { .. })))) {
            uses.iter_mut().for_each(|x| *x *= 0.5);
            *total = 0.5 * *total + nt as f32;
        }
        for (&e, t) in by_e { uses[il * ne + e] += t.len() as f32; }
    }

    /// Per expert its (token, slot) uses, in token order.
    fn by_expert(sels: &[Vec<(usize, f32)>]) -> std::collections::BTreeMap<usize, Vec<(usize, usize)>> {
        let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = Default::default();
        for (t, sel) in sels.iter().enumerate() {
            for (k, &(e, _)) in sel.iter().enumerate() { by_e.entry(e).or_default().push((t, k)); }
        }
        by_e
    }

    /// The router of MoE layer `il` for a prompt chunk on the card, queued before the mixer (its input, `c.routed`, is
    /// ready then): the choice (`select`'s) goes to `c.ids` and on to `c.host`, submitted with a mark the FFN waits for
    /// (`moe_chunk_dev`). None (the FFN reads the logits back and the host chooses) on a layer without experts, without
    /// host-mapped memory, or when the router is not in VRAM.
    fn route_chunk_dev(&self, il: usize, d: &crate::deepseek::mat::dev::Dev, nd: &super::dev::NemoDev, c: &super::dev::ChunkDev, nt: usize) -> Option<crate::backend::HostSignal> {
        let Some((_, _, Ffn::Moe { gate_inp, .. })) = &self.layers[il].ffn else { return None };
        let cfg = &self.cfg;
        if !cfg.weights_norm || self.dumping() { return None; }
        let (host, _) = c.host.as_ref()?;
        let bias = nd.layers[il].ffn.as_ref()?.bias.as_ref()?;
        let k = cfg.n_used;
        // HIP's kernel writes the choice to the host's memory itself: a copy between the two would queue on the copy engine.
        let hip = d.info().0 == "hip";
        let ids = if hip { host.addr() } else { c.ids.addr() };
        let wts = ids + 4 * (k * c.cap) as u64;
        d.nemo_route_chunk_dev(gate_inp, bias.addr(), c.routed.addr(), nt, k, cfg.weights_scale, c.logits.addr(), ids, wts)?;
        let be = &d.parts[0].be;
        if !hip {
            be.dtod(&c.ids, 0, host, 0, 4 * nt * k).ok()?;
            be.dtod(&c.ids, 4 * k * c.cap, host, 4 * k * c.cap, 4 * nt * k).ok()?;
        }
        be.kick_signal().ok()?
    }

    /// The prompt's hold on the expert cache (`Lend`), taken by its first on-card chunk. Each MoE layer keeps the
    /// same number of its most recently used experts whose two matrices have VRAM slots, as many as leave room for
    /// two layers' staging of the experts off the card; the other slots are lent (`Dev::lend`). None (the experts
    /// stream through the three slots) with more than one GPU, when that room cannot be found,
    /// or when an off-card expert has no home in the arena (`--arena`) to copy from.
    fn lend_begin(&self, nt: usize) -> Option<Lend> {
        use crate::deepseek::mat::dev;
        if self.dumping() { return None; }
        let (cfg, ne) = (&self.cfg, self.cfg.n_expert);
        let mut d = dev::get()?.lock().unwrap();
        if d.parts.len() != 1 { return None; }
        let mut moe = vec![None; cfg.n_layer];
        let mut mats: Vec<Vec<(Mat, Mat)>> = vec![];
        for il in 0..cfg.n_layer {
            let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &self.layers[il].ffn else { continue };
            moe[il] = Some(mats.len());
            mats.push((0..ne).map(|e| (up_exps.expert_host(e, ne), down_exps.expert_host(e, ne))).collect());
        }
        if mats.is_empty() { return None; }
        // The staging's places serve every layer in turn, so they are as large as the largest layer's experts: a file can
        // mix types from layer to layer.
        let size = |f: fn(&(Mat, Mat)) -> usize| mats.iter().map(|l| f(&l[0]).next_multiple_of(256)).max().unwrap_or(0);
        let (ub, db) = (size(|e| e.0.data.len()), size(|e| e.1.data.len()));
        let slot = ub + db;
        // The cache's slots live in an arena whose end the prompt borrows; without one (no --arena, an expert without
        // a home in it, another backend, a device without memory in portions) nothing is lent.
        let hip = d.info().0 == "hip";
        if hip && nt < lend_min() { return None; }
        if !self.homed || !crate::deepseek::mat::dev::tier_planned() || !d.tier_open(if ub == db { ub } else { slot }) { return None; }
        // Per MoE layer its experts with both matrices in VRAM, most recently used first.
        let res: Vec<Vec<(u64, usize, u64, u64)>> = mats.iter().map(|l| {
            let mut v: Vec<_> = l.iter().enumerate().filter_map(|(e, (u, dn))| {
                let ((a, pu), (b, pd)) = (d.slot_of(u.data)?, d.slot_of(dn.data)?);
                Some((a.max(b), e, pu, pd))
            }).collect();
            v.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            v
        }).collect();
        // The staging (two places a layer for each of the most experts off the card in a layer) takes the lent slots
        // first, and the lent slots it does not take are freed. The new staging and the prompt's buffers must fit in
        // the room this process has left with that: the chunk's rows (`ChunkDev`, unless they are there), the
        // scratch of the recurrent layers and the one the indexer and the routed experts share
        // (`Dev::prepare_nemo_chunk`), what the K/V and indexer
        // rows on the card grow by to the prompt's end (the rows they hold, such as a follow-up turn's, count in the
        // heap's usage already), and a margin.
        const MARGIN: usize = 256 << 20;
        let room = if hip { d.room_now() } else { d.room_left() };
        let (tier_free, edge) = (d.tier_free(), d.tier_portion());
        let gdp = 4 * nt * crate::deepseek::mat::nemo_gdp_floats(cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let rows = if self.cdev.as_ref().is_some_and(|c| c.cap >= nt) { 0 } else {
            super::dev::ChunkDev::bytes(cfg.n_embd, cfg.n_expert, cfg.latent, cfg.n_used, nt)
        };
        let scr = self.chunk_scratch(&d, nt, self.prompt_end);
        let kv = d.rows_growth(&self.trunk_rows(self.prompt_end));
        // The MTP head's experts off the card stream through the three slots (`relu2_stream`), beside the loan.
        let head = if self.mtp.is_some() { 3 * dev::SLOT } else { 0 };
        let need = rows + gdp + scr + kv + head + MARGIN;
        let maxr = res.iter().map(|v| v.len()).max().unwrap_or(0);
        let mut nearest = (usize::MAX, 0usize);  // the smallest shortfall, at which number of kept experts
        let plan = (0..=maxr).rev().find_map(|keep| {
            let most = ne - res.iter().map(|v| v.len().min(keep)).min().unwrap_or(0);
            let lent: usize = res.iter().zip(&mats).map(|(v, l)| v.len().saturating_sub(keep) * (l[0].0.data.len() + l[0].1.data.len())).sum();
            // The staging takes arena slots; the prompt's buffers take the card's own room and that of the arena's end,
            // which goes back to the driver in whole portions (`edge`).
            // What the arena cannot hold of the staging (a cache smaller than two layers' experts) comes from the card.
            let (free, stage) = (tier_free + lent, 2 * most * slot);
            let short = (stage.saturating_sub(free) + need).saturating_sub(room + free.saturating_sub(stage + edge));
            if short < nearest.0 { nearest = (short, keep); }
            (short == 0).then_some((keep, most))
        });
        let Some((keep, most)) = plan else {
            crate::detail!("nemochonk: {nt}-token prompt chunks need {} MiB more than the {} MiB left beside the expert cache's staging ({} experts a layer kept)",
                nearest.0 >> 20, room >> 20, nearest.1);
            return None;
        };
        // The matrices the staging takes, per layer the experts not kept in ascending order.
        let ms: Vec<&[u8]> = res.iter().zip(&mats).flat_map(|(v, l)| {
            let kept: std::collections::HashSet<usize> = v.iter().take(keep).map(|x| x.1).collect();
            (0..ne).filter(move |e| !kept.contains(e)).flat_map(move |e| [l[e].0.data, l[e].1.data])
        }).collect();
        let lend: Vec<&[u8]> = res.iter().zip(&mats).flat_map(|(v, l)| v.iter().skip(keep).flat_map(move |x| [l[x.1].0.data, l[x.1].1.data])).collect();
        let was = (d.exs.len(), d.tier_bound());
        let lent = d.lend(&lend);
        let lent_bytes: usize = lent.iter().map(|x| x.0).sum();
        // The lent slots go back to the arena and the kept experts move to its start, so the staging takes the
        // lowest slots after them and the portions behind go back to the driver, for the prompt's buffers.
        d.lent_free();
        let moved = d.compact();
        let mut spare = vec![];
        let mut place = |n: usize, d: &dev::Dev| -> Option<u64> {
            let b = d.slot_alloc(n).or_else(|| d.parts[0].be.alloc(n).ok())?;
            let a = b.addr();
            spare.push(b);
            Some(a)
        };
        let places: Option<Vec<(u64, u64)>> = if hip {
            // All the ups, then all the downs: a run of experts then lies in the staging as it does in the file, and its
            // copies merge (`Backend::stage_many`).
            let mut side = |n: usize| (0..2 * most).map(|_| place(n, &d)).collect::<Option<Vec<u64>>>();
            side(ub).and_then(|u| Some(u.into_iter().zip(side(db)?).collect()))
        } else { (0..2 * most).map(|_| Some((place(ub, &d)?, place(db, &d)?))).collect() };
        let back = |d: &mut dev::Dev| { unsafe { d.restore(&[]) }; };
        let Some(places) = places else { drop(spare); back(&mut d); return None };
        let end = d.tier_give_back(usize::MAX);
        // Per layer: the kept experts' slots, the others' places in the staging half of the layer, filled from the arena.
        let mut at = vec![vec![(0u64, 0u64); ne]; mats.len()];
        let mut want: Vec<(usize, usize, u64, usize)> = vec![];  // (layer, expert, staging address, side)
        for m in 0..mats.len() {
            let kept: std::collections::HashMap<usize, (u64, u64)> = res[m].iter().take(keep)
                .map(|x| (x.1, (d.slot_of(mats[m][x.1].0.data).map_or(x.2, |s| s.1), d.slot_of(mats[m][x.1].1.data).map_or(x.3, |s| s.1)))).collect();
            let mut k = 0;
            for e in 0..ne {
                if let Some(&a) = kept.get(&e) { at[m][e] = a; continue; }
                let a = places[(m & 1) * most + k];
                at[m][e] = a;
                want.push((m, e, a.0, 0));
                want.push((m, e, a.1, 1));
                k += 1;
            }
        }
        let mut copies = vec![vec![]; mats.len()];
        for (&(m, _, dst, _), mm) in want.iter().zip(&ms) { copies[m].push((mm.as_ptr() as usize, mm.len(), dst)); }
        if hip { for c in &mut copies { c.sort_unstable_by_key(|x| x.2); } }
        crate::detail!("nemochonk: the prompt borrows {:.2} GiB of the expert cache ({:.2} GiB of kept experts moved to the arena's start): {keep} experts a layer stay in VRAM, the staging holds 2 x {most} ({:.2} GiB), the arena's end leaves {:.2} GiB for the prompt's buffers",
            lent_bytes as f64 / (1u64 << 30) as f64, moved as f64 / (1u64 << 30) as f64, (2 * most * slot) as f64 / (1u64 << 30) as f64, end as f64 / (1u64 << 30) as f64);
        let n = mats.len();
        Some(Lend { spare, moe, at, copies, copied: vec![0; n], done: [0; 2], uses: vec![vec![0; ne]; n], was })
    }

    /// The prompt's hold on the expert cache (`lend_begin`), unless it has one.
    fn lend_plan(&self, nt: usize) {
        let mut g = self.lend.lock().unwrap();
        if g.is_none() { *g = self.lend_begin(nt); }
    }

    /// The start of an on-card prompt chunk: with the expert cache on loan, the copies of the first two MoE layers. The
    /// chunk before ended with a wait for the card, so both staging halves are free.
    fn lend_issue(&self) {
        let mut g = self.lend.lock().unwrap();
        let Some(l) = g.as_mut() else { return };
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let be = &d.parts[0].be;
        let m = be.main_mark().expect("nemochonk: chunk submit");
        l.done = [m, m];
        for i in 0..l.copies.len().min(2) { Self::issue(&**be, l, i).expect("nemochonk: chunk staging"); }
    }

    /// The copy of MoE layer `m`'s off-card experts into its staging half, on the transfer queue after the last
    /// reader of that half (Basalt's `issue`).
    fn issue(be: &dyn crate::backend::Backend, l: &mut Lend, m: usize) -> anyhow::Result<()> {
        // `STRATA_NEMO_LENDSYNC`: nothing runs beside the copies. The reference for the ordering, and the copies' time.
        let sync = std::env::var_os("STRATA_NEMO_LENDSYNC").is_some();
        if sync { be.sync()?; }
        let t = std::time::Instant::now();
        // SAFETY: slices of the model's experts in `_homes` or its mapped file, which outlive its loan.
        let copies: Vec<(&[u8], u64)> = l.copies[m].iter().map(|&(p, n, to)| (unsafe { std::slice::from_raw_parts(p as *const u8, n) }, to)).collect();
        l.copied[m] = be.stage_many(&copies, l.done[m & 1])?;
        ISSUE_NS[0].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if sync {
            be.sync()?;
            ISSUE_NS[1].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    }

    /// The end of a prompt, when decode resumes: the prompt's buffers (`ChunkDev`, `Dev::prepare_nemo_chunk`) are
    /// freed, the lent slots get their experts back, then the budget's room that is left takes the experts the prompt
    /// routed most tokens to (`Dev::restore`).
    fn lend_end(&mut self) {
        let l = self.lend.lock().unwrap().take();
        if self.cdev.is_some() || l.is_some() {
            let Some(dv) = crate::deepseek::mat::dev::get() else { return };
            let d = dv.lock().unwrap();
            let _ = d.parts[0].be.sync();
            self.cdev = None;
            self.kvh = None;
            d.finish_nemo_chunk();
        }
        let Some(l) = l else { return };
        let Some(dv) = crate::deepseek::mat::dev::get() else { return };
        let t = std::time::Instant::now();
        let mut d = dv.lock().unwrap();
        let Lend { spare, moe, uses, was, .. } = l;
        let mut order: Vec<(u32, usize, usize)> = vec![];
        for (il, m) in moe.iter().enumerate() {
            let Some(m) = *m else { continue };
            order.extend(uses[m].iter().enumerate().filter(|x| *x.1 > 0).map(|(e, &u)| (u, il, e)));
        }
        order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        // `--fixed-experts`: the placement stays the one `hold_experts` settled, whatever this prompt used.
        if self.held { order = self.held_set.iter().map(|&(il, e)| (0, il, e)).collect(); }
        let ne = self.cfg.n_expert;
        let mut fill = vec![];
        for &(_, il, e) in &order {
            let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &self.layer_at(il).ffn else { continue };
            for m in [up_exps.expert_host(e, ne), down_exps.expert_host(e, ne)] { fill.push((m.data.as_ptr() as usize, m.data.len(), m.ty, m.rows, m.cols, m.scale)); }
        }
        // The staging's slots go back to the arena first: the lent experts and the fill take the lowest free ones.
        let _ = d.parts[0].be.sync();
        drop(spare);
        // SAFETY: the lent and the listed matrices are this model's, whose file stays mapped while it lives.
        let mut n = unsafe { d.restore(&fill) };
        // Experts of several sizes leave gaps that some no longer fit in. A settled placement is then packed anew: all of it
        // out of the arena and in again, one after the other.
        if self.held {
            // SAFETY: as above.
            let ms: Vec<&[u8]> = fill.iter().map(|f| unsafe { std::slice::from_raw_parts(f.0 as *const u8, f.1) }).collect();
            if ms.iter().any(|m| !d.resident(m)) {
                d.lend(&ms);
                d.lent_free();
                n += unsafe { d.restore(&fill) };
            }
        }
        crate::detail!("nemochonk: the expert cache takes back its slots after the prompt: {:.2} GiB copied in, {:.0} ms; {} matrices in {:.2} GiB (before it {} in {:.2})",
            n as f64 / (1u64 << 30) as f64, t.elapsed().as_secs_f64() * 1e3, d.exs.len(), d.tier_bound() as f64 / (1u64 << 30) as f64, was.0, was.1 as f64 / (1u64 << 30) as f64);
        if std::env::var_os("STRATA_NEMO_CHECK").is_some() {
            // SAFETY: as above.
            let (slots, bad) = unsafe { d.check_slots() };
            eprintln!("CHECK slots after the prompt: {slots}, {bad} differ from the file");
        }
        drop(d);
        if std::mem::take(&mut self.reseed_due) { self.reseed_experts(); }
    }

    /// The latent sums of a MoE layer: normed, projected back up, and the shared expert's rows added.
    fn moe_finish(&self, il: usize, sums: Vec<Vec<f32>>, shared: Vec<f32>, nt: usize) -> Vec<Vec<f32>> {
        let Some((_, _, Ffn::Moe { lat_up, routed_norm, down_sh, .. })) = &self.layer_at(il).ffn else { unreachable!() };
        let (cfg, nl) = (&self.cfg, self.cfg.latent);
        debug_assert_eq!(sums.len(), nt);
        let mut latent: Vec<Vec<f32>> = sums.iter().map(|sum| {
            let mut out = vec![0f32; nl];
            rms_norm_w(sum, routed_norm, cfg.eps, &mut out);
            out
        }).collect();
        let t_m = std::time::Instant::now();
        let up = matvec_rows(lat_up, &rows_of(&latent));
        M_UP_NS.fetch_add(t_m.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        latent.clear();
        up.chunks_exact(lat_up.rows).zip(shared.chunks_exact(down_sh.rows)).map(|(u, s)| u.iter().zip(s).map(|(a, b)| a + b).collect()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_prompt_that_copies_all_experts_a_chunk_has_no_short_last_chunk() {
        let split = |mut left: usize, limit: usize| { let mut v = vec![]; while left > 0 { let n = even_chunk(left, limit, 4096); v.push(n); left -= n; } v };
        assert_eq!(split(8192, 8192), [8192]);
        assert_eq!(split(8200, 8192), [4100, 4100]);
        assert_eq!(split(12288, 8192), [8192, 4096]);
        assert_eq!(split(20000, 8192), [8192, 5904, 5904]);
        assert_eq!(split(3000, 8192), [3000]);
        assert_eq!(split(9000, 2048), [2048, 2048, 1635, 1635, 1634]);
        assert_eq!(split(5, usize::MAX), [5]);
    }

    #[test]
    fn chunk_sizes_and_reserves_follow_the_option() {
        let (auto, dynamic, fixed) = (Chunk::Unset, Chunk::Dynamic(16384), Chunk::Fixed);
        // (first size, smallest size) on the card's path, and elsewhere: without `--chunk N` always 1024 there.
        assert_eq!([auto, dynamic, fixed(4096), fixed(16384), fixed(0), Chunk::Dynamic(512)].map(|c| c.sizes(true)),
            [(8192, 1024), (16384, 1024), (4096, 4096), (16384, 16384), (1, 1), (512, 512)]);
        assert_eq!([auto, dynamic, fixed(4096)].map(|c| c.sizes(false)), [(1024, 1024), (1024, 1024), (4096, 4096)]);
        // What a load reserves where a prompt can borrow the expert cache, and where it cannot.
        let all = [auto, dynamic, Chunk::Dynamic(512), fixed(2048), fixed(16384), fixed(1 << 20)];
        assert_eq!(all.map(|c| c.reserved(true, 65536)), [8192, 1024, 512, 2048, 8192, 8192]);
        assert_eq!(all.map(|c| c.reserved(false, 65536)), [8192, 8192, 512, 2048, 16384, 65536]);
    }

    #[test]
    fn recurrent_prompt_groups_match_single_rows() {
        let (h, d, dv, nt) = (2, 128, 64, 37);
        let make = |n, f: f32| (0..n).map(|i| (i as f32 * f).sin() * 0.05).collect::<Vec<_>>();
        let mut a = make(h * d * dv, 0.012);
        let mut b = a.clone();
        let mixed = make(nt * h * (d + HOUSEHOLDER * (d + dv)), 0.01);
        let q = make(nt * h * d, 0.029);
        let k = make(nt * HOUSEHOLDER * h * d, 0.047);
        let decay = vec![0.95; nt * h];
        let beta = make(nt * HOUSEHOLDER * h, 0.031);
        let scale = 1.0 / (d as f32).sqrt();
        let want = scan_rows::<1>(&mut a, &mixed, &q, &k, &decay, &beta, h, d, dv, scale);
        let got = scan_rows::<32>(&mut b, &mixed, &q, &k, &decay, &beta, h, d, dv, scale);
        assert_eq!(got, want);
        assert_eq!(a, b);
    }

    #[test]
    fn router_matches_full_sort_at_ties() {
        let p: Vec<_> = (0..256).map(|i| (i * 13 % 16) as f32 / 16.0).collect();
        let b: Vec<_> = (0..256).map(|i| (i % 3) as f32 / 8.0).collect();
        let mut ids: Vec<usize> = (0..256).collect();
        ids.sort_by(|&i, &j| (p[j] + b[j]).total_cmp(&(p[i] + b[i])));
        for n in [0, 1, 8, 24, 255, 256] {
            assert_eq!(top_experts(&p, &b, n), ids[..n]);
        }
    }

    #[test]
    fn fp8_levels_follow_the_converter() {
        let of = |n: &str| (fp8_level(&format!("blk.3.{n}.weight"), false), fp8_level(&format!("blk.3.{n}.weight"), true));
        assert_eq!(fp8_level("output.weight", false), Some(2));
        for n in ["attn_q", "attn_k", "attn_v", "attn_output"] { assert_eq!(of(n), (Some(1), Some(2)), "{n}"); }
        assert_eq!(of("attn_gate").1, Some(2));
        for n in ["indexer.attn_q_b", "ffn_up_shexp", "ffn_down_shexp", "ffn_up", "ffn_down", "nextn.eh_proj"] { assert_eq!(of(n).0, Some(1), "{n}"); }
        for n in ["ssm_alpha", "ssm_beta", "ssm_conv1d", "indexer.attn_k", "indexer.proj", "ffn_gate_inp", "ffn_latent_down", "ffn_latent_up", "ffn_up_exps", "ffn_down_exps"] {
            assert_eq!(of(n), (None, None), "{n}");
        }
        assert_eq!(fp8_level("token_embd.weight", false), None);
    }

    #[test]
    fn f16_runs_as_a_plain_matrix_only() {
        use crate::quant::GgmlType::*;
        assert!(gpu_ok(F16, "vulkan", false) && gpu_ok(F16, "cuda", false));
        assert!(!gpu_ok(F16, "vulkan", true) && !gpu_ok(F16, "cuda", true), "F16 experts have no kernels");
        assert!(gpu_ok(MXFP4, "vulkan", true) && gpu_ok(MXFP4, "hip", true) && gpu_ok(MXFP4, "cuda", true));
        assert!(gpu_ok(BF16, "vulkan", true) && gpu_ok(Q4K, "cuda", true));
        assert!(gpu_ok(MXFP8, "vulkan", false) && gpu_ok(MXFP8, "hip", false) && !gpu_ok(MXFP8, "cuda", false));
    }

    #[test]
    fn relu_clamp_squares_the_clamped_value() {
        assert_eq!(relu_sqr(-3.0), 0.0);
        assert!((relu_sqr(2.0) - (16.0f32 * (2.0f32 / 16.0).tanh()).powi(2)).abs() < 1e-6);
        assert!(relu_sqr(1000.0) < 256.0 + 1e-3);
    }

    #[test]
    fn l2_norm_matches_llama_cpp() {
        let mut x = [3.0, 4.0];
        l2_norm(&mut x, 0.0);
        assert!((x[0] - 0.6).abs() < 1e-6 && (x[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn softplus_is_stable() {
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-6);
        assert_eq!(softplus(50.0), 50.0);
        assert!(softplus(-50.0) > 0.0);
    }
}
