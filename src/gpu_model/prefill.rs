//! Chunked prefill: the prompt runs through each layer `chunk` tokens at a time with tensor-core GEMMs. Routed experts
//! run as grouped GEMMs over the chunk's (token, expert) pairs sorted by expert; experts not resident in the cache are
//! copied into a small staging area, a group of them at a time, each group's copy beside the previous group's GEMMs.

#[derive(Default)]
pub(super) struct GatherStats {
    chunks: usize,
    gathered: usize,
}

impl GatherStats {
    fn record(&mut self, layers: usize) {
        self.chunks += 1;
        self.gathered += usize::from(layers > 0);
    }
}

use super::{Ffn, GpuModel, HcAt, Mixer};
use anyhow::Context;
use crate::backend::{BATCHED, Backend, Buf, GEMM_BM, MOE_GATE_X, SAME_X};
use crate::expert_cache::{ExpertCache, MATS};
use crate::model::Model;
use crate::weights::Prefetch;
use super::pf_prof::{self, Pp};

/// What one part of a pipelined prefill hands the next: the chunk's `n` hidden-row values in `buf` (pinned, reused)
/// or else in `xs`, and the PLE input.
#[derive(Default)]
pub(super) struct HandOut {
    buf: Option<Box<dyn crate::backend::SharedHost>>,
    pub(super) xs: Vec<f32>,
    pe: Vec<f32>,
    n: usize,
}

/// Experts staged per group when a layer routes to experts outside the cache. Staging holds three groups.
const STAGE: usize = 16;

/// `STRATA_ZERO_COPY_EXPERTS=1`: the GEMMs of a missed expert read its weights in place, from the file pages
/// `STRATA_MLOCK_EXPERTS` registered with the device (`Backend::host_ptr`, HIP only), instead of a staged copy.
/// Off by default because it is slower. A direct read moves the same bytes over the link as the copy (an expert's
/// second 128-slot tile comes from the cache), but kernel reads reach ~11.8 GB/s against the DMA's 14.1, and blocks
/// waiting on the bus hold the CUs that the resident experts' tiles would use. RX 9070 XT on PCIe 3.0 x16, this step loop
/// on 10 GB of Qwen3.8-Flash-Next UD-IQ4_XS experts with a 4096-token chunk's slot counts: 2.91 ms a step staged,
/// 4.18 in place. Prefill, two runs each: pp 9000 953/1023 tok/s staged, 879/906 in place; pp 32000 1005/1001
/// staged, 894/892 in place. The logits are bit-identical either way.
static ZERO_COPY: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_ZERO_COPY_EXPERTS").is_some_and(|v| v != "0"));
static MTP_FILL_FULL: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_MTP_FILL_FULL").is_some_and(|v| v == "1"));

/// Number of staging sections rotated by the copy and compute pipeline.
const STAGE_GROUPS: usize = 3;

/// `STRATA_STAGE_EARLY=N`: stage up to N of the next layer's predicted missed experts while its mixer runs (HIP: on a
/// copy queue of its own, see `hip::STAGE_EARLY`) instead of the three sections (48 experts). The sections past the first `STAGE_GROUPS` live in the slab,
/// so `--chunk dynamic` lends expert slots for them only while a prompt's buffer is grown. Unset: as before.
static STAGE_EARLY: std::sync::LazyLock<Option<usize>> = std::sync::LazyLock::new(||
    std::env::var("STRATA_STAGE_EARLY").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0));

/// `STRATA_STAGE_EARLY_SCALE=1`: N is the window at a 16384-token chunk and scales with the chunk's tokens, as the
/// mixer's time does (a 4096-token chunk stages N / 4), so a short mixer is not left waiting on copies.
static STAGE_EARLY_SCALE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(||
    std::env::var_os("STRATA_STAGE_EARLY_SCALE").is_some_and(|v| v != "0"));

/// Chunks below this keep the three sections: a resting buffer does not pay slab bytes for the early window.
const EARLY_MIN_CHUNK: usize = 1024;

/// Experts the early window holds for a chunk of `t` tokens (`STRATA_STAGE_EARLY`), at least the three sections.
fn early_window(n: usize, t: usize) -> usize {
    let n = if *STAGE_EARLY_SCALE { n * t / 16384 } else { n };
    n.max(STAGE_GROUPS * STAGE)
}

/// Staging sections for a buffer of `chunk` tokens.
fn stage_groups(chunk: usize) -> usize {
    match *STAGE_EARLY {
        Some(n) if chunk >= EARLY_MIN_CHUNK => early_window(n, chunk).div_ceil(STAGE),
        _ => STAGE_GROUPS,
    }
}

/// Pick whole experts by transfer and compute cost. Every miss saves one expert's
/// weight transfer, and its CPU cost grows with the number of routed rows.
fn split_cpu_experts(missed: &mut Vec<usize>, off: &[usize], early_ids: &[usize], frac: f64, fixed: bool, probe: bool) -> Vec<usize> {
    let count = missed.len();
    let n_cpu = (count as f64 * frac).round() as usize;
    if fixed || n_cpu == 0 && !probe || n_cpu == count {
        return missed.split_off(count - n_cpu);
    }
    let rows = |e: usize| off[e + 1] - off[e];
    let row_total: usize = missed.iter().map(|&e| rows(e)).sum();
    let cost = |e: usize| row_total + count * rows(e);
    let target = 2.0 * count as f64 * row_total as f64 * frac;
    missed.sort_unstable_by_key(|&e| (early_ids.binary_search(&e).is_ok(), rows(e), std::cmp::Reverse(e)));
    let mut cpu_cost = 0;
    let mut take = 0;
    for &e in missed.iter() {
        let c = cost(e);
        if (cpu_cost as f64 + c as f64 * 0.5) > target { break; }
        cpu_cost += c;
        take += 1;
    }
    let mut cpu: Vec<_> = missed.drain(..take.max(1)).collect();
    cpu.sort_unstable();
    missed.sort_unstable();
    cpu
}

/// Keep GPU expert rows in expert order, with CPU expert rows in one contiguous tail.
fn pack_expert_rows(off: &[usize], cpu: &[usize]) -> Vec<std::ops::Range<usize>> {
    if cpu.is_empty() { return off.windows(2).map(|p| p[0]..p[1]).collect(); }
    let mut ranges: Vec<_> = off.windows(2).map(|p| p[0]..p[1]).collect();
    let mut next = 0;
    for on_cpu in [false, true] {
        for (e, range) in ranges.iter_mut().enumerate() {
            if cpu.binary_search(&e).is_ok() == on_cpu {
                let end = next + off[e + 1] - off[e];
                *range = next..end;
                next = end;
            }
        }
    }
    ranges
}

fn adjust_cpu_frac(frac: f64, cpu: std::time::Duration, gpu: std::time::Duration) -> f64 {
    const STEP: f64 = 0.02;
    (frac + if cpu > gpu { -STEP } else { STEP }).clamp(STEP, 1.0)
}

/// Float offsets into the scratch slab (each region holds `chunk` rows). Mixer and FFN regions alias, and so do the
/// hyper-connection read and PLE temporaries (`xn` .. `pv`), which run outside both.
struct Lay { h: usize, a: usize, b: usize, c: usize, d: usize, e: usize, rl: usize, wts: usize, ge: usize, ye: usize, shg: usize, shy: usize, sg: usize, hr: usize,
             xn: usize, lo: usize, hg: usize, pk: usize, pq: usize, pg: usize, pn: usize, pv: usize, inj: usize, mix: usize, mo: usize, emb: usize }

pub(super) struct Scratch {
    pub chunk: usize,
    /// `STRATA_PLE_TILE` rows a PLE slice (0: the whole chunk, today's layout and behaviour).
    pub ple_rows: usize,
    lay: Lay,
    slab: Buf,
    /// `[chunk, 3 * n_embd]` hidden states captured before EAGLE3 `extract_layers`.
    feat: Option<Buf>,
    /// `[chunk, n_ids * n_embd]` post-layer hidden states captured for DFlash `target_layer_ids`.
    dflash_feat: Option<Buf>,
    /// ids | xrow | inv, `chunk * k` each.
    ints: Buf,
    tiles: Buf,
    /// The first `STAGE_GROUPS` staging sections; sections past them (`STRATA_STAGE_EARLY`) are in the slab.
    staging: Buf,
    /// Staging sections in all, the bytes of one, and the slab byte offset of section `STAGE_GROUPS`.
    groups: usize,
    sec: usize,
    stage_off: usize,
}

struct Plan { lay: Lay, total: usize, ple_rows: usize, feat: usize, dflash_feat: usize, ints: usize, tiles: usize, staging: usize, groups: usize, sec: usize, stage_off: usize }

fn plan(m: &Model, chunk: usize) -> Plan {
    let ple_rows = if m.cfg.hc_n > 0 { std::env::var("STRATA_PLE_TILE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) } else { 0 };
    plan_with(m, chunk, ple_rows)
}

/// `plan` with the PLE slice rows given (`0`: the whole chunk).
fn plan_with(m: &Model, chunk: usize, ple_rows: usize) -> Plan {
    let c = &m.cfg;
    let mut stage_bytes = 0;
    let max_il = if c.n_nextn > 0 && c.eagle3.is_none() { c.n_layer + 1 } else { c.n_layer };
    for il in 0..max_il {
        if il < c.n_layer && !c.is_moe_layer(il) { continue; }
        let mut b = 0;
        for name in MATS {
            if let Ok(t) = m.w.layer(il, name) {
                b = (b + t.expert(0, c.n_expert).data.len()).next_multiple_of(16); // as ExpertCache lays out a slot
            }
        }
        stage_bytes = stage_bytes.max(b);
    }
    let (ne, k) = (c.n_embd, c.n_expert_used.max(1));
    let (nv, kv, channels) = (c.ssm_dt_rank, c.n_head_kv * c.head_dim, c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state);
    let q = c.n_head * c.head_dim;
    let hd = c.hc_n.max(1) * ne;
    let (h, base) = (hd * chunk, (hd + ne) * chunk); // x (hc_n streams a token) at 0, then h
    let mut at = base;
    let mut take = |n: usize| { let o = at; at += n * chunk; o };
    let (a, b, c2, d, e) = (take((2 * q).max(channels).max(2 * ne)), take(q.max(c.ssm_d_inner)), take(channels.max(3 * kv).max(if c.idx_top_k > 0 { (1 + 2 * super::QSA_H) * super::QSA_D } else { 0 })), take(q.max(c.ssm_d_inner)), take(2 * nv));
    let mix_end = at;
    at = base;
    let mut take = |n: usize| { let o = at; at += n * chunk; o };
    let (rl, wts, ge) = (take(c.n_expert), take(k), take((k * c.n_ff_exp).max(c.n_ff)));
    let (ye, shg, shy, sg) = (take(k * ne), take(c.n_ff_shexp), take(ne), take(1));
    let hr = take(if c.hadamard.is_some() { ne } else { 0 });  // Gyro files: the rotated h
    let mut total = at.max(mix_end);
    // A dense file's hr also holds the rotated attention and ssm_out inputs, which can be wider than n_embd.
    let hw = ne.max(c.n_head * c.head_dim).max(c.ssm_d_inner);
    let hr = if c.hadamard.as_ref().is_some_and(|r| r.dense) { total += hw * chunk; total - hw * chunk } else { hr };
    let (mut xn, mut lo, mut hg, mut pk, mut pq, mut pg, mut pn, mut pv, mut inj, mut mix, mut mo, mut emb) = Default::default();
    // STRATA_PLE_TILE=N: the PLE temporaries (`pk pq pg pn pv`) hold N rows of a slice, not the whole chunk, so the
    // shared region they alias is sized by the mixer/FFN or by the PLE slice, whichever is larger. 0 = off.
    if c.hc_n > 0 {
        at = base;
        let mut take = |n: usize| { let o = at; at += n * chunk; o };
        (xn, lo, hg) = (take(hd), take(c.hc_rank), take(hd));
        let pt = if ple_rows == 0 { chunk } else { ple_rows.min(chunk).max(crate::cpu_worker::TMAX.min(chunk)).max(1) };
        // ple_prep finishes before hc_read uses lo and hg. Start the PLE slice there.
        // After key normalization xn is free for the gate output. Once the gate has
        // consumed pk, the conv norm can overwrite it. ple_conv needs only pg and pn.
        let hc_end = at;
        at = lo;
        let mut take_p = |n: usize| { let o = at; at += n * pt; o };
        (pk, pq, pv) = (take_p(hd), take_p(hd), take_p(ne));
        (pg, pn) = (xn, pk);
        at = at.max(hc_end).max(total);
        let mut take = |n: usize| { let o = at; at += n * chunk; o };
        (inj, mix, mo, emb) = (take(c.hc_n), take(ne), take(ne), take(ne));
        total = at;
    } else if c.mhc_streams > 0 {
        let md = c.mhc_streams * ne;
        at = base;
        let mut take = |n: usize| { let o = at; at += n * chunk; o };
        xn = take(md);
        at = at.max(total);
        let mut take = |n: usize| { let o = at; at += n * chunk; o };
        (hg, mix, mo) = (take(md), take(ne), take(ne));
        total = at;
    }
    let n_tiles = 3 * (chunk * k / GEMM_BM + 2 * c.n_expert);
    let sec = STAGE * stage_bytes;
    let groups = if c.is_moe() { stage_groups(chunk) } else { STAGE_GROUPS };
    // The early window's sections past the first three, at the end of the slab on a 256-byte boundary.
    let stage_off = 4 * total.next_multiple_of(64);
    if groups > STAGE_GROUPS { total = (stage_off + (groups - STAGE_GROUPS) * sec).div_ceil(4); }
    Plan {
        lay: Lay { h, a, b, c: c2, d, e, rl, wts, ge, ye, shg, shy, sg, hr, xn, lo, hg, pk, pq, pg, pn, pv, inj, mix, mo, emb },
        total, ple_rows,
        feat: if c.eagle3.is_some() { 3 * ne * chunk } else { 0 },
        dflash_feat: c.dflash.as_ref().map_or(0, |dc| dc.target_layer_ids.len() * ne * chunk),
        ints: 4 * chunk * k,
        tiles: 2 * n_tiles,
        staging: if c.is_moe() { STAGE_GROUPS * sec } else { 0 },
        groups, sec, stage_off,
    }
}

impl Scratch {
    pub fn new(m: &Model, gpu: &dyn Backend, chunk: usize) -> anyhow::Result<Scratch> {
        let p = plan(m, chunk);
        Scratch::from_plan(gpu, chunk, gpu.zeros::<f32>(p.total)?, p)
    }

    pub fn with_slab(m: &Model, gpu: &dyn Backend, chunk: usize, slab: Buf) -> anyhow::Result<Scratch> {
        let p = plan(m, chunk);
        anyhow::ensure!(slab.len() >= 4 * p.total, "prefill slab: {} bytes, {} needed for {chunk} tokens", slab.len(), 4 * p.total);
        gpu.memset(&slab)?;
        Scratch::from_plan(gpu, chunk, slab, p)
    }

    fn from_plan(gpu: &dyn Backend, chunk: usize, slab: Buf, p: Plan) -> anyhow::Result<Scratch> {
        if p.ple_rows > 0 && chunk > 0 {
            crate::say!("prefill slab: {} bytes per token ({} KB), PLE tiled in {} rows a slice (STRATA_PLE_TILE)",
                p.total * 4 / chunk, p.total * 4 / chunk >> 10, p.ple_rows.min(chunk));
        }
        Ok(Scratch {
            chunk, ple_rows: p.ple_rows, lay: p.lay,
            slab,
            feat: (p.feat > 0).then(|| gpu.zeros::<f32>(p.feat)).transpose()?,
            dflash_feat: (p.dflash_feat > 0).then(|| gpu.zeros::<f32>(p.dflash_feat)).transpose()?,
            ints: gpu.zeros::<i32>(p.ints)?, tiles: gpu.zeros::<u64>(p.tiles)?,
            staging: gpu.zeros::<u8>(p.staging)?,
            groups: p.groups, sec: p.sec, stage_off: p.stage_off,
        })
    }

    /// Staging section `j` (< `groups`): its buffer and byte offset there.
    fn section(&self, j: usize) -> (&Buf, usize) {
        if j < STAGE_GROUPS { (&self.staging, j * self.sec) } else { (&self.slab, self.stage_off + (j - STAGE_GROUPS) * self.sec) }
    }

    pub(super) fn clear_hc_output(&self, gpu: &dyn Backend) -> anyhow::Result<()> {
        gpu.memset(&self.slab.view(4 * self.lay.mo, 4 * (self.lay.emb - self.lay.mo))?)
    }

    pub fn slab_bytes(m: &Model, chunk: usize) -> usize { 4 * plan(m, chunk).total }

    pub fn bytes_for(m: &Model, chunk: usize) -> usize {
        let p = plan(m, chunk);
        4 * (p.total + p.feat + p.dflash_feat + p.ints) + 8 * p.tiles + p.staging
    }

    pub fn extra_bytes(m: &Model, chunk: usize) -> usize { Scratch::bytes_for(m, chunk) - Scratch::slab_bytes(m, chunk) }

    pub fn fit_chunk(m: &Model, budget: usize, min: usize, max: usize) -> usize {
        let (mut lo, mut hi, mut best) = (min, max.max(min), min);
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            if Scratch::slab_bytes(m, mid) <= budget { best = mid; lo = mid + 1 } else { hi = mid - 1 }
        }
        best
    }

    /// Bytes of VRAM this scratch takes.
    pub fn bytes(&self) -> usize {
        self.slab.len()
            + self.feat.as_ref().map_or(0, Buf::len)
            + self.dflash_feat.as_ref().map_or(0, Buf::len)
            + self.ints.len()
            + self.tiles.len()
            + self.staging.len()
    }
}

impl GpuModel<'_> {
    /// Run `tokens` from the current position; returns the logits after the last one. Short prompts (and models
    /// loaded without a prefill chunk) go through the decode step.
    pub fn prefill(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        self.ensure_expert_caches_available()?;
        self.check_stream_ready()?;
        if self.stream.is_some() {
            anyhow::ensure!(!tokens.is_empty() && tokens.len() <= self.ctx.saturating_sub(self.pos),
                "streamed dense prefill requires a nonempty prompt that fits the remaining context");
        }
        self.stream_operation(|model| model.prefill_inner(tokens))
    }

    fn prefill_inner(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let t0 = std::time::Instant::now();
        let fresh = self.pos == 0;
        if fresh { self.reset_shortlist(); }
        self.note_short_tokens(tokens);
        if self.prompt_cache_path.is_some() && fresh && tokens.len() > 1 {
            let (logits, reused) = self.prefill_cached_with_inner(tokens, 0, tokens.len() - 1, &mut |_| Ok(()))?;
            if reused > 0 {
                crate::say!(
                    "warm start: reused {reused}/{} prompt tokens from cache (TTFT {:.1} ms)",
                    tokens.len(),
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
            return Ok(logits);
        }
        let r = self.prefill_with_inner(tokens, &mut |_| Ok(()));
        let done = self.pf_end().and_then(|rest| if rest { self.adapt_experts() } else { Ok(()) });
        let r = r?;
        if let Err(e) = done {
            if self.stream.is_some() || self.ensure_expert_caches_available().is_err() { return Err(e); }
            crate::say!("prefill buffer: {e:#}; the reply runs with the buffer it has");
        }
        if fresh {
            self.ext_draft_sync_prompt(tokens)?;
        } else if self.tail().ext_draft.is_some() {
            self.tail_mut().ext_draft_pend.extend_from_slice(tokens);
        }
        if let Some(ng) = self.ngram.as_mut() { ng.begin(tokens); }
        Ok(r)
    }

    /// `prefill`, calling `between` between two chunks (`serve --parallel` decodes the other slots there; it may
    /// make another slot current, and the prompt's slot is made current again after it).
    pub fn prefill_with(&mut self, tokens: &[u32], between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<Vec<f32>> {
        self.ensure_expert_caches_available()?;
        self.check_stream_ready()?;
        if self.stream.is_some() {
            anyhow::ensure!(!tokens.is_empty() && tokens.len() <= self.ctx.saturating_sub(self.pos),
                "streamed dense prefill requires a nonempty prompt that fits the remaining context");
        }
        self.stream_operation(|model| model.prefill_with_inner(tokens, between))
    }

    fn prefill_with_inner(&mut self, tokens: &[u32], between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<Vec<f32>> {
        self.prefill_with_ckpt(tokens, None, between)
    }

    /// `prefill_with` on `tokens`, which are `prompt[from..]`. With `prompt` (the whole prompt the slot is prefilled
    /// with, from its current position on), a context checkpoint is taken at each chunk boundary whose position
    /// reaches `ck_next` (`checkpoint_due`), before the chunk runs.
    fn prefill_with_ckpt(&mut self, tokens: &[u32], prompt: Option<&[u32]>, between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<Vec<f32>> {
        crate::serve::check_prefill()?;
        let short = |s: &mut Self| { let logits = s.step_all_inner(tokens)?; crate::term::prefilled(tokens.len()); Ok(logits) };
        if self.pf_missing() {
            if let Some((min, _)) = self.pf_chunk_bounds() {
                if let Err(e) = self.pf_set(min) { crate::say!("prefill buffer: {e:#}; the prompt goes through the decode step"); }
            }
        }
        let Some(chunk) = self.pf.as_ref().map(|p| p.chunk) else { return short(self) };
        if tokens.len() < self.short { return short(self); }
        if let Err(e) = self.pf_grow(tokens.len()) {
            let now = self.pf.as_ref().map_or(0, |p| p.chunk);
            crate::say!("prefill buffer: {e:#}; the prompt takes {now} tokens a pass");
        }
        if self.pf_missing() {
            if let Some((min, _)) = self.pf_chunk_bounds() {
                if let Err(e) = self.pf_set(min) { crate::say!("prefill buffer: {e:#}; the prompt goes through the decode step"); }
            }
            if self.pf_missing() { return short(self); }
        }
        let chunk = match self.pf_chunk_min() { 0 => chunk, c => c };
        anyhow::ensure!(self.pos + tokens.len() <= self.ctx, "context full ({} tokens; raise --ctx)", self.ctx);
        // The whole prompt's K/V at once, or a window when it does not fit (each chunk then makes its own room).
        self.kv_reserve(self.pos + tokens.len())?;
        // STRATA_PF_ADAPT=N: place the hot experts after every N-th chunk of a long prompt, not only after all of it,
        // so the later chunks run with the placement the first ones showed (0 = off, the default; untested on real hardware).
        let every = std::env::var("STRATA_PF_ADAPT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let nchunks = tokens.len().div_ceil(chunk);
        // The n-gram (PLE) table is not preloaded, so each prompt reads its rows from the drive. Queue the whole
        // prompt's rows on a `Prefetch` thread, `PLE_AHEAD_BATCH` tokens a batch in order, so they arrive while the chunks run
        // instead of one page fault per row at the start of each chunk. STRATA_PLE_AHEAD=0 turns it off.
        let ple_pre = (self.ple_ring.is_some() && std::env::var("STRATA_PLE_AHEAD").map_or(true, |v| v != "0")).then(|| {
            let pre = crate::weights::Prefetch::start();
            for rs in self.m.ple_page_batches(self.ple_prev, tokens) {
                if rs.is_empty() { break; }
                pre.send(rs);
            }
            pre
        });
        if self.pipe_ok(every, nchunks) {
            self.prefill_pipelined(tokens, chunk)?;
        } else {
            for (i, ch) in tokens.chunks(chunk).enumerate() {
                if i > 0 {
                    // A chunk boundary, not the start of the call: the state there is the one the prompt resumed
                    // from or the one the end of the history saves. Taken before `between`, which may end the
                    // prefill early: the checkpoint of the last completed boundary stays for the next attempt.
                    if let Some(prompt) = prompt { self.checkpoint_due(prompt)?; }
                    crate::serve::check_prefill()?;
                    let cur = self.cur;
                    let result = between(self);
                    self.use_slot(cur);
                    result?;
                    crate::serve::check_prefill()?;
                }
                self.kv_room(ch.len())?;
                self.prefill_chunk(ch, None, None)?;
                crate::term::prefilled(ch.len());
                if every > 0 && (i + 1) % every == 0 && i + 1 < nchunks { self.adapt_experts()?; }
            }
        }
        drop(ple_pre);
        // The prompt's routing predicts the reply's: place its hot experts now instead of 64 per adapt during decode.
        self.adapt_experts()?;
        self.prefill_logits()
    }

    pub(super) fn prefill_logits(&mut self) -> anyhow::Result<Vec<f32>> {
        let s = self.tail();
        let (g, ne) = (&s.gpu, s.m.cfg.n_embd);
        let h = s.bufs["h"].addr();
        // `prefill_chunk` leaves the last hidden state in row 0 of `x`, as after `step` (the MTP draft reads it).
        match (&s.output_norm, &s.output_hc) {
            (Some(on), _) => g.rms_norm(s.x.addr(), 0, on.ptr, h, 0, ne, 1, s.m.cfg.eps)?,
            (None, Some(hr)) => s.hc_read(hr, s.x.addr(), 1, &s.hc_at(), None)?,
            _ => unreachable!(),
        }
        let h = s.dense_head(h, 1)?;
        g.gemv(s.output.as_ref().unwrap(), h, s.logits.addr())?;
        s.add_output_lora(h, 1, s.logits.addr())?;
        let logits = g.get::<f32>(&s.logits, 0, s.m.cfg.n_vocab)?;
        // Chunked prefill rotates the dense head in place, unlike decode.
        self.last_head = Some(("h", 0));
        Ok(logits)
    }

    /// Whether `prefill_with` may pipeline this prompt over the parts of a `--device` split: one request
    /// (`--parallel 1`, so `between` has no other slot to decode), a text prompt of two or more chunks, no
    /// `STRATA_PF_ADAPT`, no DFlash draft. `STRATA_PF_PIPE=0` turns it off.
    fn pipe_ok(&self, every: usize, nchunks: usize) -> bool {
        self.next.is_some() && nchunks > 1 && every == 0 && self.slots() == 1 && self.pf_mrope.is_none()
            && self.parts().all(|p| p.dflash.is_none() && p.pf.is_some())
            && std::env::var("STRATA_PF_PIPE").map_or(true, |v| v != "0")
    }

    /// Pipelined prefill over a `--device` split: each part runs on its own thread, and a part starts chunk k + 1
    /// as soon as it has handed chunk k to the next part, so the devices compute different chunks at the same time
    /// instead of taking turns. Each part reads only its own layers' state (KV, recurrent state) from the chunks
    /// before, and it takes the chunks in order, so the result is the same as the sequential loop's.
    fn prefill_pipelined(&mut self, tokens: &[u32], chunk: usize) -> anyhow::Result<()> {
        use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
        type Hand = (usize, HandOut);
        type Pool = Box<dyn crate::backend::SharedHost>;
        // Detach the parts after this one, so that each can be lent to its own thread; reattached below.
        let ro = self.rope_offset;
        let mut rest: Vec<Box<Self>> = Vec::new();
        let mut nx = self.next.take();
        while let Some(mut b) = nx { nx = b.next.take(); b.rope_offset = ro; rest.push(b); }
        let n = rest.len();
        // Two pinned hand-off buffers per hop, kept on the receiving part and reused (`STRATA_PF_PINNED=0`: Vecs).
        // A sender takes a free one from the hop's return channel, the receiver gives it back once its upload is done.
        let cap = self.pf.as_ref().unwrap().chunk * self.m.cfg.hc_n.max(1) * self.m.cfg.n_embd;
        let pinned = std::env::var("STRATA_PF_PINNED").map_or(true, |v| v != "0");
        let mut pools: Vec<(Option<SyncSender<Pool>>, Option<Receiver<Pool>>)> = Vec::with_capacity(n);
        for part in rest.iter_mut() {
            if part.hand.iter_mut().any(|b| b.f32s().len() < cap) { part.hand.clear(); }
            // A failed allocation falls back to Vecs for this hop: an early return here would lose the detached parts.
            while pinned && part.hand.len() < 2 {
                let Ok(Some(b)) = part.gpu.alloc_shared_host(cap) else { break };
                part.hand.push(b);
            }
            if part.hand.is_empty() { pools.push((None, None)); continue; }
            let (rtx, rrx) = sync_channel::<Pool>(part.hand.len());
            for b in part.hand.drain(..) { rtx.send(b).expect("hand-off pool"); }
            pools.push((Some(rtx), Some(rrx)));
        }
        // A sender: run the chunk, waiting first for a free buffer of the hop after it (when it has a pool).
        fn send_chunk<P: FnOnce(&mut HandOut) -> anyhow::Result<()>>(run: P, ci: usize, free: Option<&Receiver<Pool>>, tx: &SyncSender<Hand>)
                                                                     -> anyhow::Result<bool> {
            let tw = std::time::Instant::now();
            let mut out = HandOut { buf: free.and_then(|r| r.recv().ok()), ..Default::default() };
            pf_prof::add_wait(0.0, tw.elapsed().as_secs_f64());
            run(&mut out)?;
            let tw = std::time::Instant::now();
            let ok = tx.send((ci, out)).is_ok();
            pf_prof::add_wait(0.0, tw.elapsed().as_secs_f64());
            Ok(ok)
        }
        let mut leftovers: Vec<(usize, Receiver<Pool>)> = Vec::new();
        // A panic on this (the head's) thread must not skip the reattachment below: the server catches a request's
        // panic and keeps the model, which would be left without its later parts.
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| std::thread::scope(|sc| -> anyhow::Result<()> {
            let (mut txs, mut rxs) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for _ in 0..n { let (tx, rx) = sync_channel::<Hand>(1); txs.push(Some(tx)); rxs.push(Some(rx)); }
            let head_tx = txs[0].take().unwrap();
            let mut frees: Vec<Option<Receiver<Pool>>> = pools.iter_mut().map(|p| p.1.take()).collect();
            let head_free = frees[0].take();
            let mut handles = Vec::with_capacity(n);
            for (i, part) in rest.iter_mut().enumerate() {
                let rx = rxs[i].take().unwrap();
                let tx = txs.get_mut(i + 1).and_then(Option::take);
                let back = pools[i].0.take();
                let free = frees.get_mut(i + 1).and_then(Option::take);
                handles.push(sc.spawn(move || -> anyhow::Result<Option<(usize, Receiver<Pool>)>> {
                    let mut rx = rx.into_iter();
                    loop {
                        let tw = std::time::Instant::now();
                        let Some((ci, mut hin)) = rx.next() else { break };
                        pf_prof::add_wait(tw.elapsed().as_secs_f64(), 0.0);
                        let ch = &tokens[ci * chunk..((ci + 1) * chunk).min(tokens.len())];
                        let pe = std::mem::take(&mut hin.pe);
                        let nrow = hin.n;
                        let xs: &[f32] = match hin.buf.as_mut() { Some(b) => &b.f32s()[..nrow], None => &hin.xs };
                        let go = match &tx {
                            Some(tx) => send_chunk(|out| part.prefill_chunk_to(ch, Some((xs, &pe)), None, Some(out)), ci, free.as_ref(), tx)?,
                            None => {
                                part.prefill_chunk_to(ch, Some((xs, &pe)), None, None)?;
                                // The upload from the buffer is asynchronous: done before the buffer goes back.
                                if hin.buf.is_some() { part.gpu.sync()?; }
                                crate::term::prefilled(ch.len());
                                true
                            }
                        };
                        // A part with a next part ends `prefill_chunk_to` with a blocking `dtoh` on the stream that ran
                        // the upload, so that upload is done here too; only the last part needed the `sync` above.
                        if let (Some(b), Some(back)) = (hin.buf.take(), &back) { let _ = back.send(b); }
                        if !go { break; }
                    }
                    Ok(free.map(|f| (i + 1, f)))
                }));
            }
            let mut r = Ok(());
            for (ci, ch) in tokens.chunks(chunk).enumerate() {
                // Close the input and drain already submitted chunks before reattaching the parts.
                if let Err(e) = crate::serve::check_prefill() { r = Err(e); break; }
                match send_chunk(|out| self.prefill_chunk_to(ch, None, None, Some(out)), ci, head_free.as_ref(), &head_tx) {
                    Err(e) => { r = Err(e); break; }
                    Ok(false) => break,
                    Ok(true) => {}
                }
            }
            drop(head_tx);
            if let Some(f) = head_free { leftovers.push((0, f)); }
            for h in handles {
                match h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("prefill pipeline: a device thread panicked"))) {
                    Ok(f) => leftovers.extend(f),
                    Err(e) => if r.is_ok() { r = Err(e) },
                }
            }
            r
        })));
        // Every buffer is back in its hop's return channel (or lost with an error, then allocated again next time).
        for (i, rrx) in leftovers { rest[i].hand.extend(rrx.try_iter()); }
        let mut acc = None;
        for mut b in rest.into_iter().rev() { b.next = acc; acc = Some(b); }
        self.next = acc;
        res.unwrap_or_else(|p| std::panic::resume_unwind(p))
    }

    /// Image rows of a prompt in one batched forward, up to a chunk. Returns how many rows it ran: 0 when this model
    /// has no batched prefill for them, and never `ids`' last row (the caller takes that row's logits from
    /// `step_embed`).
    pub(super) fn prefill_image_rows(&mut self, embs: &[Vec<f32>], pos: &[[i32; 4]], ids: &[u32]) -> anyhow::Result<usize> {
        self.check_reload()?;
        let c = &self.m.cfg;
        let Some(chunk) = self.pf.as_ref().map(|p| p.chunk) else { return Ok(0) };
        if c.mrope_sections.is_none() { return Ok(0); }
        let min = self.pf_chunk_min();
        let chunk = if min == 0 { chunk } else { min.min(chunk) }.max(1);
        let n = embs.len().min(chunk).min(pos.len().saturating_sub(1));
        if n < 2 { return Ok(0); }
        let segs = crate::backend::mrope_segments(&pos[..n]);
        let first = segs.iter().flat_map(|&(a, ..)| pos[a].map(|p| [p, 0]).concat()).collect();
        anyhow::ensure!(self.pos + n <= self.ctx, "context full ({} tokens; raise --ctx)", self.ctx);
        self.kv_need(self.cur, self.pos + n)?;
        let emb: Vec<f32> = embs[..n].iter().flat_map(|x| x.repeat(c.hc_n.max(1))).collect();
        let pe: Vec<f32> = if self.ple_ring.is_some() {
            ids[..n].iter().flat_map(|&tk| self.m.ple_embed(&mut self.ple_prev, tk)).collect()
        } else {
            vec![]
        };
        self.pf_mrope = Some((segs, first));
        let r = self.prefill_chunk(&ids[..n], Some((&emb, &pe)), None);
        self.pf_mrope = None;
        r?;
        crate::term::prefilled(n);
        Ok(n)
    }

    /// `rope_neox` of `t` tokens' heads at `x` (`per` a token, `stride` floats apart). Image rows (`pf_mrope`) turn
    /// each M-RoPE section by its own position: in each segment a section that moves turns token by token, one that
    /// stays turns the segment's rows as one token.
    fn rope_chunk(&self, x: u64, stride: usize, t: usize, per: usize, rope: u64) -> anyhow::Result<()> {
        let c = &self.m.cfg;
        let (Some((segs, _)), Some(sec), Some(buf)) = (&self.pf_mrope, c.mrope_sections, &self.pf_mrope_buf) else {
            return self.gpu.rope_neox(x, stride, t * per, per, c.n_rot, rope, c.rope_base);
        };
        crate::backend::rope_mrope_segments(&*self.gpu, x, stride, per, segs, buf.addr(), c.n_rot, c.rope_base, sec)
    }

    /// A dense rotated file (`config::Hadamard::dense`): the head reads H(s·h), in place over `nr` rows at `h`.
    pub(super) fn dense_head(&self, h: u64, nr: usize) -> anyhow::Result<u64> {
        if let Some((s, r)) = self.hada.as_ref().zip(self.m.cfg.hadamard.as_ref()).filter(|(_, r)| r.dense) {
            self.gpu.hadamard(h, 0, s[0].addr(), 0, h, self.m.cfg.n_embd, r.block, nr)?;
        }
        Ok(h)
    }

    /// Move the hot missed experts into VRAM (all parts of a split model). A fully resident cache has no hot missed
    pub(super) fn adapt_experts(&mut self) -> anyhow::Result<()> {
        let (adapt, keep) = (self.adapt_every > 0, self.keep_decode_set);
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            let big = q.pf_chunk() > q.pf_chunk_bounds().map_or(usize::MAX, |b| b.0);
            if let Some(cache) = q.cache.as_mut() {
                if adapt && !big && !cache.fully_resident() {
                    super::finish_cache_update(&*q.gpu, cache.settle(q.m, &*q.gpu, keep))?;
                }
            }
            p = q.next.as_deref_mut();
        }
        Ok(())
    }

    /// A fresh sequence: `prefill(tokens)` from position 0, reusing earlier work. The state after `tokens[..keep]` is
    /// saved; when the saved tokens are a prefix of the next call's `tokens[..keep]`, that call starts from them
    /// (KV past them is rewritten, the recurrent state is copied back). The state after `tokens[..sys]` (the system
    /// prompt, `sys <= keep`) is stashed in host memory: a call whose history does not extend the saved one but
    /// starts with the same system prompt starts from there. A saved state that a call replaces is parked in host
    /// memory (up to `cache_ram`), and a later call that continues it takes it back, so a side request with another
    /// prompt does not cost the main conversation its cache. With `--ctx-checkpoints`, the state is also checkpointed
    /// in host memory every `--checkpoint-min-step` tokens while the prompt is prefilled (at most that many per
    /// slot): a call that keeps only an earlier part of the prompt starts from the last checkpoint inside that part.
    /// Returns the logits and the tokens reused.
    pub fn prefill_cached(&mut self, tokens: &[u32], sys: usize, keep: usize) -> anyhow::Result<(Vec<f32>, usize)> {
        self.prefill_cached_with(tokens, sys, keep, &mut |_| Ok(()))
    }

    /// `prefill_cached` with `prefill_with`'s `between`.
    pub fn prefill_cached_with(&mut self, tokens: &[u32], sys: usize, keep: usize, between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>)
        -> anyhow::Result<(Vec<f32>, usize)> {
        self.check_stream_ready()?;
        let r = self.stream_operation(|model| model.prefill_cached_body(tokens, sys, keep, between));
        if r.is_err() { let _ = self.pf_end(); }
        r
    }

    fn prefill_cached_with_inner(&mut self, tokens: &[u32], sys: usize, keep: usize, between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>)
        -> anyhow::Result<(Vec<f32>, usize)> {
        let r = self.prefill_cached_body(tokens, sys, keep, between);
        if r.is_err() { let _ = self.pf_end(); }
        r
    }

    fn prefill_cached_body(&mut self, tokens: &[u32], sys: usize, keep: usize, between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>)
        -> anyhow::Result<(Vec<f32>, usize)> {
        self.ensure_expert_caches_available()?;
        anyhow::ensure!(sys <= keep && keep < tokens.len(), "prefill_cached: sys {sys}, keep {keep} of {} tokens", tokens.len());
        self.drafts_back()?;
        self.reset_shortlist();
        self.note_short_tokens(tokens);
        let reused = self.cache_begin(tokens, keep)?;
        crate::term::reused(reused);
        // A context checkpoint from the first multiple of the step past the position the prompt resumed from; the
        // ones before it are the slot's already (`cache_begin` keeps those it does not go past).
        self.ck_next = (reused / self.ck_step + 1) * self.ck_step;
        if sys > reused {
            self.prefill_with_ckpt(&tokens[reused..sys], Some(tokens), between)?;
            self.stash(&tokens[..sys])?;
        }
        let from = reused.max(sys);
        if keep > from {
            self.prefill_with_ckpt(&tokens[from..keep], Some(tokens), between)?;
            self.save_state()?;
            (self.saved_ids, self.saved_owner, self.saved_cvec) = (tokens[..keep].to_vec(), self.owner, self.cvec_enabled());
            if let Err(e) = self.sync_saved_to_prompt_cache() {
                crate::say!("warning: could not save prompt cache: {e:#}");
            }
        }
        let logits = self.prefill_with_ckpt(&tokens[keep..], Some(tokens), between)?;
        let resting = self.pf_end().unwrap_or_else(|e| { crate::say!("prefill buffer: {e:#}; the reply runs with the buffer it has"); false });
        if resting { if let Err(e) = self.adapt_experts() { crate::say!("prefill buffer: {e:#}; the experts stay where they are"); } }
        self.ext_draft_sync_prompt(tokens)?;
        if let Some(ng) = self.ngram.as_mut() { ng.begin(tokens); }
        self.reply_base = tokens.to_vec();
        Ok((logits, reused))
    }

    /// The start of `prefill_cached`: return to the longest state that `tokens[..keep]` continues — the saved one, the
    /// `sys` stash, a context checkpoint or a parked state — and return its length. The checkpoints past it go: this
    /// prompt rewrites their K/V rows.
    pub(super) fn cache_begin(&mut self, tokens: &[u32], keep: usize) -> anyhow::Result<usize> {
        // A text prompt: positions are KV rows again (after an image prompt they were offset).
        self.rope_offset = 0;
        self.reply_base.clear();
        self.reply_mark = 0;
        // A slot whose K/V slid (`kv_reserve`) holds no prefix any prompt could reuse: it starts over.
        let win = self.windowed(self.cur);
        if win { self.reset()?; }
        let (hit, own, cv) = (self.saved_ids.len(), self.owner, self.cvec_enabled());
        let stashed = self.sys().filter(|c| c.owner == own && c.cvec == cv).map_or(0, |c| if tokens[..keep].starts_with(&c.ids) { c.n() } else { 0 });
        let extends = hit > 0 && hit >= stashed && self.saved_owner == own && self.saved_cvec == cv && tokens[..keep].starts_with(&self.saved_ids);
        // The longest context checkpoint of this owner, taken under the control vector's current setting, that
        // `tokens[..keep]` continues. Its K/V rows are in place: the slot's K/V was not rewritten since it was taken
        // (`reset`, `unpark` and a sliding window drop them).
        let ckn = self.checkpoints.iter()
            .filter(|c| !c.sys && c.owner == own && c.cvec == cv && tokens[..keep].starts_with(&c.ids))
            .map(|c| c.n()).max().unwrap_or(0);
        // The longest state this prompt continues that needs no copy of K/V: a parked state has to be longer to win.
        let local = if extends { hit.max(stashed).max(ckn) } else { stashed.max(ckn) };
        // Why a request reused nothing (the caller reports only the count): one line per request at STRATA_VERBOSE=1.
        crate::detail!("cache_begin: keep {keep} of {} windowed {win} | saved {hit} (owner {} vs {own}, cvec {} vs {cv}) | stash {stashed} | checkpoints {} {:?}, best {ckn} | parked {} {:?}",
            tokens.len(), self.saved_owner, self.saved_cvec, self.checkpoints.len(),
            self.checkpoints.iter().map(|c| (c.n(), c.owner, c.sys, c.cvec)).collect::<Vec<_>>(), self.parked.len(),
            self.parked.iter().map(|p| (p.owner, p.cvec, p.ids.len())).collect::<Vec<_>>());
        // The longest parked state this prompt continues and whose buffers this prompt's shape still fits (an image
        // prompt leaves the head aside, so a state parked with it is skipped, not dropped: the text prompt that
        // follows takes it back). One parked by another conversation is left for that conversation's own prompt.
        let mut best = self.parked.iter().enumerate().filter(|(_, p)| p.owner == own && p.cvec == cv && tokens[..keep].starts_with(&p.ids) && self.layout_fits(p))
            .max_by_key(|(_, p)| p.ids.len()).map(|(i, p)| (i, p.ids.len()))
            .filter(|&(_, n)| n > local);
        let mut best_parts = None;
        if let Some((i, _)) = best {
            let restored = self.parked.get(i).ok_or_else(|| anyhow::anyhow!("no parked state {i}"))
                .and_then(|e| self.parked.restore(e));
            match restored {
                Ok(parts) => best_parts = Some(parts),
                Err(err) => {
                    crate::detail!("prompt store: dropping unreadable entry ({err:#}); prefilling normally");
                    // A cleanup failure can leave unreachable files behind, but must not fail this cache miss.
                    if let Err(cleanup) = self.parked.remove(i) {
                        crate::detail!("prompt store: cleanup after corrupt entry failed: {cleanup:#}");
                    }
                    best = None;
                }
            }
        }
        let reused = if let Some((i, n)) = best {
            let _ = self.parked.hit(i, n as u64);
            // A system-prompt state stays when a longer conversation takes it back; materialise it before unpark.
            let copy = if let Some(e) = self.parked.get(i).filter(|e| e.sys) {
                Some(crate::prompt_cache::Snapshot {
                    ids: e.ids.clone(), owner: e.owner, sys: true, cvec: e.cvec, parts: best_parts.as_ref().unwrap().clone(),
                })
            } else { None };
            self.unpark_with_parts(i, best_parts.take().unwrap())?;
            if let Some(c) = copy { self.insert_snapshot(c)?; }
            n
        } else if extends && hit >= stashed && hit >= ckn {
            self.parked.note_hit(hit as u64);
            self.restore_state()?;
            hit
        } else if ckn > stashed {
            // The state the slot holds is parked for its own conversation (a kept reply too: the stash it sits on is
            // past this checkpoint and goes below), then the checkpoint's state is taken back.
            // Parking may drop the oldest checkpoints to fit `cache_ram`: the chosen one may have moved or gone, so
            // it is found again by its position, owner and tokens; without it the prompt goes on from the stash, or
            // starts over.
            self.park_conversation()?;
            match self.checkpoints.iter().position(|c| !c.sys && c.owner == own && c.n() == ckn && tokens[..keep].starts_with(&c.ids)) {
                Some(i) => { self.restore_checkpoint(i)?; ckn }
                None if stashed > 0 => { self.unstash()?; stashed }
                None => { self.reset()?; 0 }
            }
        } else if stashed > 0 {
            self.parked.note_hit(stashed as u64);
            // A shared prefix can also start a different conversation under
            // the same owner. Keep the outgoing state before overwriting its KV.
            self.park()?;
            self.unstash()?;
            stashed
        } else {
            self.parked.note_miss();
            self.park_conversation()?;
            self.reset()?;
            0
        };
        self.reply_kept = false;
        // The checkpoints (the stash among them) stay valid while their K/V entries do: this prompt rewrites them
        // only past `reused`. A parked state brings its own K/V, which may have been computed in other chunks
        // (`unpark` dropped them).
        self.checkpoints.retain(|c| c.n() <= reused);
        crate::detail!("cache_begin: reused {reused} of keep {keep}");
        Ok(reused)
    }

    /// `prefill_cached` for several slots in shared forwards (models with `batch_cap`): `jobs` holds (slot, owner,
    /// tokens, sys, keep) for distinct slots, each prompt within the context. The rows of all prompts go through the
    /// batched forward in job order; `between` runs between two forwards (it may make another slot current, and an
    /// unshifted slot is made current again after it). Returns per job the logits and the tokens reused. On an error
    /// the jobs' slots are reset. Context checkpoints (`--ctx-checkpoints`) are taken after a forward for each prompt
    /// whose position passed its next one.
    pub fn prefill_slots(&mut self, jobs: &[(usize, u64, &[u32], usize, usize)], between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>)
        -> anyhow::Result<Vec<(Vec<f32>, usize)>> {
        self.prefill_slots_cancellable(jobs, between, &|_| false)?.into_iter().collect()
    }

    /// The callback takes the job index. A dropped client loses only its own slot,
    /// even when the same forward also contains the end of another prompt.
    pub fn prefill_slots_cancellable(&mut self, jobs: &[(usize, u64, &[u32], usize, usize)],
        between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>, cancelled: &dyn Fn(usize) -> bool)
        -> anyhow::Result<Vec<anyhow::Result<(Vec<f32>, usize)>>> {
        let r = self.prefill_slots_run(jobs, between, cancelled);
        if r.is_err() { for j in jobs { self.use_slot(j.0); self.reset()?; } }
        r
    }

    fn prefill_slots_run(&mut self, jobs: &[(usize, u64, &[u32], usize, usize)],
        between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>, cancelled: &dyn Fn(usize) -> bool)
        -> anyhow::Result<Vec<anyhow::Result<(Vec<f32>, usize)>>> {
        self.ensure_expert_caches_available()?;
        use crate::backend::ATT_SPLITS;
        let (cap, max) = (self.batch_cap(), self.bt.as_ref().map_or(0, |b| b.rows));
        anyhow::ensure!((1..=cap).contains(&jobs.len()), "prefill_slots: {} prompts, {cap} at most", jobs.len());
        let dense = self.bt.as_ref().is_some_and(|b| b.dense);
        // Rows of three phases: up to `sys`, up to `keep`, the rest. A model without recurrent state runs them as one
        // (a saved state is a position, and the forwards write its KV); else a phase's forwards end where the
        // states of its prompts are stashed or saved.
        let (mut phases, mut reused, mut next) = ([vec![], vec![], vec![]], vec![], vec![]);
        for &(sl, owner, tokens, sys, keep) in jobs {
            anyhow::ensure!(sys <= keep && keep < tokens.len() && tokens.len() <= self.ctx, "prefill_slots: sys {sys}, keep {keep} of {} tokens", tokens.len());
            self.use_slot(sl);
            self.kv_need(sl, tokens.len())?;
            self.owner = owner;
            let n = self.cache_begin(tokens, keep)?;
            // Its next context checkpoint: the first multiple of the step past the position it resumed from.
            next.push(if self.ck_max > 0 { (n / self.ck_step + 1) * self.ck_step } else { usize::MAX });
            if dense {
                if sys > n { self.pos = sys; self.stash(&tokens[..sys])?; }
                if keep > n.max(sys) {
                    self.pos = keep;
                    self.save_state()?;
                    (self.saved_ids, self.saved_owner, self.saved_cvec) = (tokens[..keep].to_vec(), owner, self.cvec_enabled());
                }
            }
            self.pos = n;
            let cut = if dense { [n, n, n] } else { [n, sys.max(n), keep.max(n)] };
            for (ph, w) in phases.iter_mut().zip([cut[0]..cut[1], cut[1]..cut[2], cut[2]..tokens.len()]) {
                ph.extend(w.map(|i| (sl, tokens[i], i + 1 == tokens.len())));
            }
            reused.push(n);
        }
        // The attention partials hold `cap` rows at ATT_SPLITS splits; short prompts need fewer splits a row.
        let splits = jobs.iter().map(|j| j.2.len()).max().unwrap().div_ceil(256).clamp(1, ATT_SPLITS);
        let mut out = vec![None; self.slots()];
        let mut dropped = vec![false; self.slots()];
        let mut filtered = Vec::new();
        let mut first = true;
        for (p, rows) in phases.iter().enumerate() {
            for ch in rows.chunks(max.min(cap * ATT_SPLITS / splits)) {
                for (i, job) in jobs.iter().enumerate() { dropped[job.0] |= cancelled(i); }
                let ch = if ch.iter().any(|r| dropped[r.0]) {
                    filtered.clear();
                    filtered.extend(ch.iter().copied().filter(|r| !dropped[r.0]));
                    if filtered.is_empty() { continue; }
                    &filtered[..]
                } else { ch };
                if !first {
                    let cur = self.cur;
                    let r = between(self);
                    self.use_slot(cur);
                    r?;
                }
                first = false;
                let logits = self.batch_rows(ch, false)?;
                for (row, (_, l)) in ch.iter().filter(|r| r.2).zip(logits) { out[row.0] = Some(l); }
                if self.ck_max > 0 {
                    // Each prompt whose position passed its next checkpoint in this forward gets it, on its own slot,
                    // as `prefill_cached` does at a chunk boundary; not at `sys` or `keep`, where the phase's stash or
                    // save follows.
                    let cur = self.cur;
                    for (j, &(sl, owner, tokens, sys, keep)) in jobs.iter().enumerate() {
                        if !ch.iter().any(|r| r.0 == sl) { continue; }
                        let pos = self.slot_position(sl);
                        if pos < next[j] || pos == sys || pos == keep { continue; }
                        next[j] = (pos / self.ck_step + 1) * self.ck_step;
                        self.use_slot(sl);
                        self.owner = owner;
                        self.checkpoint(&tokens[..pos])?;
                    }
                    self.use_slot(cur);
                }
            }
            if rows.is_empty() || p == 2 { continue; }
            for &(sl, owner, tokens, sys, keep) in jobs {
                let at = if p == 0 { sys } else { keep };
                if dropped[sl] || !rows.iter().any(|r| r.0 == sl) { continue; }
                self.use_slot(sl);
                self.owner = owner;
                anyhow::ensure!(self.pos == at, "prefill_slots: slot {sl} at {} after phase {p}, not {at}", self.pos);
                if p == 0 { self.stash(&tokens[..sys])?; } else {
                    self.save_state()?;
                    (self.saved_ids, self.saved_owner, self.saved_cvec) = (tokens[..keep].to_vec(), owner, self.cvec_enabled());
                }
            }
        }
        let mut result = Vec::with_capacity(jobs.len());
        for (job, n) in jobs.iter().zip(reused) {
            let sl = job.0;
            if dropped[sl] {
                // Dense slots register their saved prefix before the first forward.
                // Discard it because its KV rows may never have been written.
                self.use_slot(sl);
                self.reset()?;
                result.push(Err(crate::serve::ClientGone.into()));
            } else {
                result.push(Ok((out[sl].take().context("missing prompt logits")?, n)));
            }
        }
        Ok(result)
    }

    fn step_all_inner(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let mut logits = Vec::new();
        // Hyper-connection / mHC models: TMAX tokens per forward (prompts too short for the chunked GEMM prefill).
        if self.m.cfg.hc_n > 0 || self.m.cfg.mhc_streams > 0 {
            // The draft head's entry for a token pairs it with the stack of the token before: row 0 of `x` at the
            // start (as below), then the rows of the chunk.
            let mut last = 0;
            for ch in tokens.chunks(self.tmax()) {
                crate::serve::check_prefill()?;
                let fill = self.mtp_synced();
                if fill && self.pos > 0 { let r = self.row_ptr(last); self.mtp_run(&ch[..1], r, false)?; }
                logits = self.verify(ch)?.pop().unwrap();
                if fill && ch.len() > 1 { let r = self.row_ptr(0); self.mtp_run(&ch[1..], r, false)?; }
                last = ch.len() - 1;
            }
            return Ok(logits);
        }
        for &t in tokens {
            crate::serve::check_prefill()?;
            // The draft head's entry for `t` pairs it with the hidden state of the token before (row 0 of `x`).
            if self.pos > 0 && self.mtp_synced() { let r = self.row_ptr(0); self.mtp_run(&[t], r, false)?; }
            logits = self.step(t)?;
        }
        Ok(logits)
    }

    /// `input`: the hidden rows and PLE input from the part before (None: embed `toks`).
    /// `rows`: the chunk is a step of a batch (`batch_rows` on a model with recurrent layers or experts): per row its
    /// slot, and the attention splits. Row r runs at the position in `Batch::step` on its own slot's state, the KV
    /// through `Batch::kvt`; the hidden rows are left in the slab, and no position moves.
    fn prefill_chunk(&mut self, toks: &[u32], input: Option<(&[f32], &[f32])>, rows: Option<(&[usize], usize)>) -> anyhow::Result<()> {
        self.prefill_chunk_to(toks, input, rows, None)
    }

    /// `prefill_chunk` on this part only. With `out`, the hidden rows and PLE input this part leaves for the next
    /// part are returned there instead of being handed to `next` (the pipelined prefill hands them on itself).
    pub(super) fn prefill_chunk_to(&mut self, toks: &[u32], input: Option<(&[f32], &[f32])>, rows: Option<(&[usize], usize)>,
                        out: Option<&mut HandOut>) -> anyhow::Result<()> {
        self.ensure_expert_caches_available()?;
        let chunk = match self.pf.as_ref() { Some(p) => p.chunk, None => anyhow::bail!("prefill pass without a prefill buffer") };
        anyhow::ensure!(toks.len() <= chunk, "prefill pass of {} tokens into a buffer of {chunk}", toks.len());
        let tl0 = std::time::Instant::now();
        self.dflash_commit_ctx()?;
        // Paged KV: this chunk's placement (the written cells' pages resident for every layer, victims written back,
        // saved pages reloaded); each Attn layer's attended pages stream + its table uploads in its branch below
        // (a QSA layer's selection is not known until its turn). Image/batch rows keep contiguous caches (the runtime
        // is single-sequence). Before the self borrows below; its sync lands the previous chunk's attention (a ring
        // slot must not refill while it reads).
        let (pos0, nt0) = (self.pos, toks.len());
        let kv_prof = std::env::var_os("STRATA_KV_PROF").is_some() && self.kvrt.is_some();
        let mut stream_ms = 0.0f64;
        if self.kvrt.is_some() {
            anyhow::ensure!(rows.is_none(), "paged KV: image/batch-row prefill is not supported yet");
            let t0 = std::time::Instant::now();
            let hpos = self.mtp.as_ref().filter(|_| self.kv_pl.get(self.m.cfg.n_layer).is_some_and(|x| x.is_some())).map(|h| h.pos);
            let place0 = hpos.map_or(pos0, |hp| hp.min(pos0));
            self.kv_stream_ubatch(place0, pos0 + nt0 - place0)?;
            stream_ms = t0.elapsed().as_secs_f64() * 1e3;
        }
        let t_compute = std::time::Instant::now();
        if let Some((_, first)) = &self.pf_mrope {
            if self.pf_mrope_buf.is_none() { self.pf_mrope_buf = Some(self.gpu.zeros::<i32>(8 * self.pf_rows_max())?); }
            self.gpu.put(first, self.pf_mrope_buf.as_ref().unwrap(), 0)?;
        }
        // Missed experts are read from the mapped weights in the order the staging copies take them.
        let pre = (self.cache.is_some() && !(crate::weights::fits_ram() && crate::weights::preloaded())).then(Prefetch::start);
        let anon = pre.as_ref().map(|_| self.m.w.g.anon_spans()).unwrap_or_default();
        let tl1 = std::time::Instant::now();
        let owned: (Vec<f32>, Vec<f32>);
        let (emb, pe): (&[f32], &[f32]) = match input {
            Some(v) => v,
            None => {
                let hcn = self.m.cfg.hc_n.max(1);
                // Rows dequantized (and un-rotated) on the rayon pool: one thread took ~300 ms a 4096-token chunk on
                // the head part, outside its GPU work, and set the whole pipeline's pace.
                use rayon::prelude::*;
                let (m, ne) = (&self.m, self.m.cfg.n_embd);
                let pe = if self.ple_ring.is_some() { m.ple_batch(&mut self.ple_prev, toks) } else { Vec::new() };
                let mut e = vec![0f32; toks.len() * ne * hcn];
                e.par_chunks_mut(ne * hcn).zip(toks.par_iter()).for_each(|(o, &tk)| {
                    let (first, rest) = o.split_at_mut(ne);
                    m.embed_into(tk, first);
                    for h in rest.chunks_mut(ne) { h.copy_from_slice(first); }
                });
                for r in &mut self.rpc { r.prefill(self.pos, toks, &mut e)?; }
                owned = (e, pe);
                (&owned.0, &owned.1)
            }
        };
        let c = &self.m.cfg;
        let pf = self.pf.as_ref().unwrap();
        let (g, mut t, n, eps, ne) = (&self.gpu, toks.len(), pf.chunk, c.eps, c.n_embd);
        let d = c.hc_n.max(1) * ne;
        let tl2 = std::time::Instant::now();
        let mut pp = Pp::new(&**g)?;
        pf_prof::lead((tl1 - tl0).as_secs_f64(), (tl2 - tl1).as_secs_f64());
        let pos0 = self.pos;
        g.put(emb, &pf.slab, 0)?;
        if !pe.is_empty() { g.put(pe, &pf.slab, pf.lay.emb)?; }
        g.put(&[self.kv_row(self.pos) as i32, 0], &self.step_buf, 0)?;
        g.put(&[self.pos as i32 + self.rope_offset, 0], &self.rope_buf, 0)?;
        let mut step = self.step_buf.addr();
        let mut rope = self.rope_buf.addr();
        if rows.is_some() { step = self.bt.as_ref().unwrap().step.addr(); }
        pp.mark(&**g, pf_prof::IN)?;
        let base = pf.slab.addr();
        let at = |o: usize| base + 4 * o as u64;
        let l = &pf.lay;
        let (x, h) = (at(0), at(l.h));
        let ple_rows = pf.ple_rows;
        let ha = HcAt { xn: at(l.xn), xnq: 0, lo: at(l.lo), hg: at(l.hg), inj: at(l.inj), h, hq: 0, emb: at(l.emb), pk: at(l.pk), pq: at(l.pq), pg: at(l.pg),
                        pn: at(l.pn), pv: at(l.pv), gemm: true };
        let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
        let (dv, channels) = (c.ssm_dv(), c.ssm_d_inner + 2 * nk * dk);
        let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
        let kv = nkv * hd;
        // QSA gather is selected per eligible prompt position. CUDA exposes an explicit threshold opt-in and an
        // `auto` mode resolved against this model's QSA top-k; HIP retains its existing STRATA_QSA_GATHER/default
        // policy; Vulkan is opt-in through STRATA_VK_QSA_GATHER.
        let mut gather_layers = 0;
        let gather = self.gpu.qsa_gather_min(self.m.cfg.idx_top_k).is_some_and(|n| self.pos + t >= n)
            && self.kv_window().0 == 0;  // the gather kernel has no window: a windowed slot takes the mask path
        // The draft head runs as one more layer on the chunk while it is in step with the main model.
        // Skip during M-RoPE image chunks (matching `step_embed`, which does not feed placeholder tokens to MTP).
        let fill = self.mtp_synced() && self.pf_mrope.is_none();
        let is_eagle = self.mtp.as_ref().is_some_and(|mh| mh.eagle.is_some());
        // STRATA_MTP_FILL_STEP=1: fill a hyper-connection head after the chunk, TMAX rows a time (the old way; to compare).
        let hc_step = c.hc_n > 0 && std::env::var("STRATA_MTP_FILL_STEP").is_ok_and(|v| v == "1");
        let mtp = self.mtp.as_ref().filter(|mh| fill && mh.eagle.is_none() && !hc_step);
        // STRATA_NAN_TRACE[=N]: from position N (default 0), one line per layer with the largest magnitude of each intermediate buffer, and the first
        // row of one holding a non-finite value. Each probe waits for the GPU: diagnostic runs only.
        let trace = std::env::var("STRATA_NAN_TRACE").is_ok_and(|v| self.pos >= v.parse::<usize>().unwrap_or(0));
        let mut tr = String::new();
        let probe = |tr: &mut String, what: &str, b: &Buf, o: u64, w: usize, rows: usize| -> anyhow::Result<()> {
            if !trace { return Ok(()); }
            let v: Vec<f32> = g.get(b, ((o - b.addr()) / 4) as usize, rows * w)?;
            let max = v.iter().filter(|a| a.is_finite()).fold(0f32, |m, a| m.max(a.abs()));
            tr.push_str(&format!(" {what} {max:.2e}"));
            if let Some(i) = v.iter().position(|a| !a.is_finite()) { tr.push_str(&format!(" (non-finite row {})", i / w)); }
            Ok(())
        };
        // A dense rotated file (`config::Hadamard::dense`): the matrices that read h read its rotation (`hm`, region
        // hr), except ssm_beta and ssm_alpha; the attention and ssm_out outputs and the SwiGLU output are rotated
        // before their matrices. SAME_X never spans h and hr. Set per block in the loop: the MTP draft block (il =
        // n_layer) is stored plain (`config::Hadamard::from_gguf`).
        let file_dense = self.hada.as_ref().zip(c.hadamard.as_ref()).filter(|(_, r)| r.dense);
        let cpu_enabled = c.hadamard.is_none() && (rows.is_some() || self.m.w.g.moe.prefill_cpu);
        let fixed_cpu_frac = self.m.w.g.moe.cpu_frac
            .filter(|v| v.is_finite()).map(|v| v.clamp(0.0, 1.0));
        let early_enabled = self.stream.is_none() && rows.is_none() && g.beside_overlaps() && g.copy_beside_overlaps();
        let mut early_utilization = 1.0f64;
        let mut ahead = None;
        let mut pending_timing: Option<(Box<dyn crate::backend::DeviceTimer>, std::time::Duration)> = None;
        let model = self.m;
        let plan_early = |cache: &ExpertCache, il: usize, t: usize, frac: f64, utilization: f64, predicted: bool| {
            if !early_enabled || il >= c.n_layer || t * c.n_expert_used < 4 * c.n_expert {
                return Vec::new();
            }
            if cache.layer(il).is_none() { return Vec::new(); }
            let mut cold: Vec<_> = if predicted { cache.cold_experts(il) }
                else { (0..c.n_expert).filter(|&e| cache.slot(il, e) < 0).collect() };
            let window = STAGE_EARLY.map_or(pf.groups * STAGE, |n| early_window(n, t).min(pf.groups * STAGE)) as f64 * utilization;
            let gpu_share = cold.len() - (cold.len() as f64 * frac).round() as usize;
            cold.truncate(gpu_share.min(window.round() as usize));
            cold.sort_unstable();
            cold
        };
        // Returns a copy mark per staged group when `STRATA_STAGE_EARLY` is set: the step that reads group j waits for
        // mark j only, so the resident experts' GEMMs start while the later groups still copy.
        let stage_early = |cache: &ExpertCache, il, experts: &[usize]| -> anyhow::Result<Vec<usize>> {
            let mut marks = Vec::new();
            let Some(lx) = cache.layer(il).filter(|_| !experts.is_empty()) else { return Ok(marks); };
            g.copy_beside(&mut || {
                for (j, grp) in experts.chunks(STAGE).enumerate() {
                    for (name, mat) in MATS.iter().zip(&lx.mats) {
                        let w = model.w.layer(il, name)?;
                        let mut i = 0;
                        for run in grp.chunk_by(|a, b| *b == a + 1) {
                            let slice = &w.data[run[0] * mat.bytes..(run[0] + run.len()) * mat.bytes];
                            let (buf, o) = pf.section(j);
                            g.htod(slice, buf, o + STAGE * mat.off + i * mat.bytes)?;
                            crate::weights::cold(slice);
                            i += run.len();
                        }
                    }
                    if STAGE_EARLY.is_some() { marks.push(g.copy_mark()?); }
                }
                Ok(())
            })?;
            Ok(marks)
        };
        self.prefetch_first_stream_layer(self.first)?;
        for (il, ly) in self.layers.iter().enumerate().map(|(i, ly)| (self.first + i, ly)).chain(mtp.map(|mh| (c.n_layer, &mh.layer))) {
            // A layer-wise KVBits pass reuses one KV allocation across layers.
            if let Some(only) = self.kvbits.as_ref().and_then(|c| c.only_layer) && only != il { continue; }
            let dense = file_dense.filter(|_| il < c.n_layer);
            let hm = if dense.is_some() { at(l.hr) } else { h };
            let rot = |src: u64, n: usize, perm: u64, t: usize| -> anyhow::Result<u64> {
                let Some((s, r)) = dense else { return Ok(src) };
                g.hadamard(src, 0, s[if n == ne { 0 } else { 2 }].addr(), perm, at(l.hr), n, r.block, t)?;
                Ok(at(l.hr))
            };
            let sx = if dense.is_some() { 0 } else { SAME_X };
            let cpu_frac = if cpu_enabled { fixed_cpu_frac.unwrap_or(self.cpu_frac) } else { 0.0 };
            let (early, early_marks) = if let Some(ahead) = ahead.take() {
                ahead
            } else if let Some(cache) = self.cache.as_ref().filter(|_| matches!(ly.ffn, Ffn::Moe { .. })) {
                let experts = plan_early(cache, il, t, cpu_frac, early_utilization, false);
                let marks = stage_early(cache, il, &experts)?;
                (experts, marks)
            } else {
                (Vec::new(), Vec::new())
            };
            if il < c.n_layer {
                self.begin_stream_layer(il)?;
                if let (Some(pff), Some(eg)) = (&pf.feat, self.mtp.as_ref().and_then(|mh| mh.eagle.as_ref()).filter(|_| fill)) {
                    if let Some(idx) = eg.cfg.extract_layers.iter().position(|&el| el == il) {
                        for r in 0..t {
                            g.dtod(&pf.slab, 4 * r * ne, pff, 4 * (r * 3 + idx) * ne, 4 * ne)?;
                        }
                    }
                }
            }
            if let Some(mh) = mtp.filter(|_| il == c.n_layer && c.hc_n > 0) {
                // Hyper-connections: every stream of the stack before each token is projected on its own from
                // [enorm(embed), hnorm(stream)] (`mtp_forward`), in place: output row r is token skip + r, whose
                // stack is row skip + r - 1 (row 0 of `x` before the chunk when skip = 0).
                let skip = (self.pos == 0) as usize;
                let tm = t - skip;
                if tm == 0 {
                    g.dtod(&pf.slab, 0, &self.x, 0, 4 * d)?;
                    t = 0;
                    break;
                }
                let emb: Vec<f32> = toks[skip..].iter().flat_map(|&tk| self.m.embed(tk)).collect();
                g.put(&emb, &pf.slab, l.emb)?;
                g.rms_norm(at(l.emb), ne, mh.enorm.ptr, at(l.a), 2 * ne, ne, tm, eps)?;
                for s in 0..c.hc_n {
                    let so = 4 * (s * ne) as u64;
                    let eo = at(l.a + ne);
                    if skip == 0 {
                        g.rms_norm(self.x.addr() + so, d, mh.hnorm.ptr + so, eo, 2 * ne, ne, 1, eps)?;
                        if t > 1 {
                            g.rms_norm(x + so, d, mh.hnorm.ptr + so, eo + 4 * (2 * ne) as u64, 2 * ne, ne, t - 1, eps)?;
                        }
                    } else {
                        g.rms_norm(x + so, d, mh.hnorm.ptr + so, eo, 2 * ne, ne, tm, eps)?;
                    }
                    // The last stack goes to row 0 of `x` (the next chunk's first entry, and the logits) before it is
                    // overwritten.
                    g.dtod(&pf.slab, 4 * ((t - 1) * d + s * ne), &self.x, 4 * s * ne, 4 * ne)?;
                    g.gemm_dense(mh.eh_proj.as_ref().unwrap(), tm, at(l.a), 2 * ne, x + so, d, 0)?;
                }
                t = tm;
                g.put(&[mh.pos as i32, 0], &self.step_buf, 2)?;
                g.put(&[mh.pos as i32 + self.rope_offset, 0], &self.rope_buf, 2)?;
                step += 8;
                rope += 8;
            } else if let Some(mh) = mtp.filter(|_| il == c.n_layer) {
                // Its entry for token i pairs the token with the hidden state before it (`mtp_run`): h gets the last
                // hidden state of the previous chunk, then rows 0..t - 1; the first token of the sequence has none.
                let skip = (self.pos == 0) as usize;
                let tm = t - skip;
                if tm == 0 {
                    g.dtod(&pf.slab, 0, &self.x, 0, 4 * d)?;
                    t = 0;
                    break;
                }
                if skip == 0 { g.dtod(&self.x, 0, &pf.slab, 4 * l.h, 4 * ne)?; }
                if t > 1 { g.dtod(&pf.slab, 0, &pf.slab, 4 * (l.h + (1 - skip) * ne), 4 * (t - 1) * ne)?; }
                g.dtod(&pf.slab, 4 * (t - 1) * ne, &self.x, 0, 4 * ne)?;
                let emb: Vec<f32> = toks[skip..].iter().flat_map(|&tk| self.m.embed(tk)).collect();
                g.put(&emb, &pf.slab, 0)?;
                t = tm;
                g.rms_norm(x, ne, mh.enorm.ptr, at(l.a), 2 * ne, ne, t, eps)?;
                g.rms_norm(h, ne, mh.hnorm.ptr, at(l.a + ne), 2 * ne, ne, t, eps)?;
                g.gemm_dense(mh.eh_proj.as_ref().unwrap(), t, at(l.a), 2 * ne, x, ne, 0)?;
                g.put(&[mh.pos as i32, 0], &self.step_buf, 2)?;
                g.put(&[mh.pos as i32 + self.rope_offset, 0], &self.rope_buf, 2)?;
                step += 8;
                rope += 8;
            }
            // Hyper-connections / mHC: mixer and FFN outputs go to "mix" and "mo", then into the streams.
            // A batched step (`rows`) may take the decode GEMM; one request keeps the prefill GEMM's bits.
            let bf = if rows.is_some() { BATCHED } else { 0 };
            let (mx, mact) = if c.hc_n > 0 || ly.mhc.is_some() { (at(l.mix), 0) } else { (x, 2) };
            if let Some(pl) = &ly.ple { self.ple(pl, x, step, t, &ha, ple_rows)?; }
            if let Some((mk, mhc_a, _)) = &ly.mhc {
                let s = c.mhc_streams;
                let md = s * ne;
                let ones = self.mhc_ones.as_ref().unwrap().addr();
                if mk & 1 != 0 {
                    g.hc_write(at(l.hg), x, 0, ne, 0x100 | 0x400 | s, t, false)?;
                }
                g.rms_norm(at(l.hg), md, ones, at(l.xn), md, md, t, 1e-6)?;
                if mhc_a.weight.cols % 64 == 0 {
                    g.gemm_dense(&mhc_a.weight, t, at(l.xn), md, mhc_a.buf.addr() + 128, mhc_a.out_dim, 0)?;
                } else {
                    self.mv(&mhc_a.weight, at(l.xn), md, mhc_a.buf.addr() + 128, mhc_a.out_dim, t)?;
                }
                g.hc_mix(at(l.hg), mhc_a.buf.addr(), h, ne, 0x100 | s | (mhc_a.out_dim << 16), t)?;
                g.rms_norm(h, ne, ly.attn_norm.as_ref().unwrap().ptr, h, ne, ne, t, eps)?;
            } else {
                match (&ly.attn_norm, &ly.hc) {
                    (Some(an), _) => g.rms_norm(x, ne, an.ptr, h, ne, ne, t, eps)?,
                    (None, Some(hr)) => self.hc_read(&hr[0], x, t, &ha, None)?,
                    _ => unreachable!(),
                }
            }
            if dense.is_some() { rot(h, ne, 0, t)?; }
            pp.mark(&**g, pf_prof::PRE)?;
            match &ly.mixer {
                Mixer::Delta { qkv, gate, beta, alpha, dt_bias, a, conv_w, norm, out, conv, s, .. } => {
                    let (eb, eg) = (at(l.e), at(l.e + n * nv));
                    // Rows mode: this layer's part of `Batch::kvt` holds each row's conv and scan state (`batch_rows`).
                    // Rows of one slot scan in order, so a launch takes a run of rows with distinct slots.
                    let tab = |r0: usize| self.bt.as_ref().map_or(0, |bt| bt.kvt.addr() + (8 * ((il - self.first) * bt.rows + r0) * 2) as u64);
                    let runs = |sl: &[usize]| {
                        let mut v = vec![];
                        let mut r0 = 0;
                        for r in 1..=sl.len() {
                            if r == sl.len() || sl[r0..r].contains(&sl[r]) { v.push((r0, r)); r0 = r; }
                        }
                        v
                    };
                    g.gemm_dense(qkv, t, hm, ne, at(l.a), channels, bf)?;
                    // The qkv GEMM above already quantized `h`; when it did not (IQ2_XS, or a shape the int8 GEMM
                    // skips), prepare it now so beta, alpha and the gate can all reuse one copy.
                    if dense.is_none() { g.prequant_gemm_x(gate, t, h, ne)?; }
                    match rows {
                        // A row a slot: each its own conv state, in row order.
                        Some((sl, _)) => for (r0, r1) in runs(sl) {
                            let (st, o) = (sl[r0..r1].iter().map(|&s| conv[s].addr()).collect::<Vec<_>>(), (4 * r0 * channels) as u64);
                            g.conv_silu_rows(at(l.a) + o, tab(r0), &st, conv_w.ptr, at(l.c) + o, channels, c.ssm_conv, eps)?;
                        },
                        None => g.conv_seq(at(l.a), conv[self.cur].addr(), conv_w.ptr, at(l.c), channels, c.ssm_conv, t, 0, 0)?,
                    }
                    // The beta and alpha GEMMs (16 blocks each) run beside the norm: batch launches alternate streams.
                    g.batch(&mut || {
                        g.gemm_dense(beta, t, h, ne, eb, nv, sx | bf)?;
                        g.l2_norm(at(l.c), dk, 2 * nk, channels, t * 2 * nk, eps)?;
                        g.gemm_dense(alpha, t, h, ne, eg, nv, SAME_X | bf)
                    })?;
                    g.ssm_gates(eb, eg, dt_bias.ptr, a.ptr, t * nv, nv)?;
                    probe(&mut tr, "qkv", &pf.slab, at(l.a), channels, t)?;
                    probe(&mut tr, "conv", &pf.slab, at(l.c), channels, t)?;
                    probe(&mut tr, "beta", &pf.slab, eb, nv, t)?;
                    probe(&mut tr, "alpha", &pf.slab, eg, nv, t)?;
                    let scan = || -> anyhow::Result<()> {
                        let scale = 1.0 / (dk as f32).sqrt();
                        match rows {
                            Some((sl, _)) => for (r0, r1) in runs(sl) {
                                let st: Vec<u64> = sl[r0..r1].iter().map(|&q| s[q].addr()).collect();
                                g.deltanet_rows(at(l.c) + (4 * r0 * channels) as u64, tab(r0), &st, eb + (4 * r0 * nv) as u64, eg + (4 * r0 * nv) as u64,
                                                at(l.d) + (4 * r0 * c.ssm_d_inner) as u64, nk, nv, c.k_interleave, dk, dv, scale, channels)?;
                            },
                            None => g.deltanet(at(l.c), s[self.cur].addr(), eb, eg, 0, 0, at(l.d), nk, nv, c.k_interleave, dk, dv, scale, t, channels, 0, 0)?,
                        }
                        Ok(())
                    };
                    // The z GEMM runs beside the scan, on the SMs its last wave of blocks leaves idle. Runs of rows of
                    // one slot read each other's state, so those go in order, outside a batch.
                    if rows.is_some_and(|(sl, _)| runs(sl).len() > 1) {
                        scan()?;
                        g.gemm_dense(gate, t, hm, ne, at(l.b), c.ssm_d_inner, sx | bf)?;
                    } else {
                        g.batch(&mut || { scan()?; g.gemm_dense(gate, t, hm, ne, at(l.b), c.ssm_d_inner, sx | bf) })?;
                    }
                    probe(&mut tr, "deltanet", &pf.slab, at(l.d), c.ssm_d_inner, t)?;
                    probe(&mut tr, "state", &s[self.cur], s[self.cur].addr(), s[self.cur].len() / 4, 1)?;
                    probe(&mut tr, "z", &pf.slab, at(l.b), c.ssm_d_inner, t)?;
                    if ly.hc.is_some() { g.norm_gate_sig(at(l.d), norm.ptr, at(l.b), dv, t * nv, eps, 0)?; } else { g.norm_gate(at(l.d), norm.ptr, at(l.b), dv, t * nv, eps)?; }
                    let perm = self.bufs.get("hperm").map_or(0, |b| b.addr());
                    g.gemm_dense(out, t, rot(at(l.d), c.ssm_d_inner, perm, t)?, c.ssm_d_inner, mx, ne, mact | bf)?;
                    pp.mark(&**g, pf_prof::DELTA)?;
                }
                Mixer::Attn { q, k, v, gate: Some(gate), o, kc, vc, .. } if c.arch == "minicpm5_moe" => {
                    anyhow::ensure!(rows.is_none(), "MiniCPM5 prefill currently supports one sequence");
                    let (kk, vv) = (at(l.c), at(l.c + 2 * n * kv));
                    g.gemm_dense(q, t, hm, ne, at(l.b), nh * hd, 0)?;
                    g.gemm_dense(k, t, hm, ne, kk, kv, SAME_X)?;
                    g.gemm_dense(v, t, hm, ne, vv, kv, SAME_X)?;
                    g.gemm_dense(gate, t, hm, ne, at(l.a), nh * hd, SAME_X)?;
                    if c.rope_layer.get(il).copied().unwrap_or(true) {
                        self.rope_chunk(at(l.b), hd, t, nh, rope)?;
                        self.rope_chunk(kk, hd, t, nkv, rope)?;
                    }
                    g.kv_store(kk, vv, kc[self.cur].addr(), vc[self.cur].addr(), kv, t, step, hd)?;
                    g.attn_prefill_m_at(at(l.b), kc[self.cur].addr(), vc[self.cur].addr(), 0, at(l.d), step, t, nh, nkv, hd,
                        1.0 / (hd as f32).sqrt(), 0, 0, 0, 0, self.pos)?;
                    g.sigmoid_mul(at(l.d), at(l.a), t * nh * hd)?;
                    g.gemm_dense(o, t, at(l.d), nh * hd, mx, ne, mact)?;
                }
                Mixer::Attn { q, k, v, qn, kn, o, sink, .. } if let Some((_, splits)) = rows => {
                    let (qn, kn) = (qn.as_ref().context("missing Q normalization")?, kn.as_ref().context("missing K normalization")?);
                    // As `batch_rows` on a dense model: each row reads and extends its own slot's KV.
                    let (kraw, kk, vv) = (at(l.c), at(l.c + n * kv), at(l.c + 2 * n * kv));
                    let qs = if c.q_gate { 2 * hd } else { hd };
                    let bt = self.bt.as_ref().unwrap();
                    let kvt = bt.kvt.addr() + (8 * (il - self.first) * 2 * bt.rows) as u64;
                    g.gemm_dense(q, t, hm, ne, at(l.a), nh * qs, BATCHED)?;
                    g.gemm_dense(k, t, hm, ne, kraw, kv, SAME_X | BATCHED)?;
                    g.gemm_dense(v, t, hm, ne, vv, kv, SAME_X | BATCHED)?;
                    let win = c.swa.get(il).copied().unwrap_or(false).then_some(c.n_swa).unwrap_or(0);
                    g.rms_norm_rope_qk_rows(at(l.a), qs, qn.ptr, at(l.b), nh, kraw, kn.ptr, kk, nkv, hd, eps, c.n_rot, step, c.rope_base, vv, kvt, t)?;
                    g.attn_rows(at(l.b), if c.q_gate { at(l.a) } else { 0 }, at(l.d), bt.attp.addr(), step, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), t,
                                sink.as_ref().map_or(0, |s| s.ptr), win, kvt, splits)?;
                    g.gemm_dense(o, t, rot(at(l.d), nh * hd, 0, t)?, nh * hd, mx, ne, mact | BATCHED)?;
                }
                Mixer::Attn { q, k, v, qn, kn, o, kc, vc, qsa, sink, .. } => {
                    let (qn, kn) = (qn.as_ref().context("missing Q normalization")?, kn.as_ref().context("missing K normalization")?);
                    // A sliding K/V window (`kv_reserve`): `step` holds rows. None opens with an MTP head, so the draft layer has none.
                    let (kw, kd) = if il < c.n_layer { self.kv_window() } else { (0, 0) };
                    let win = super::win_min(c.swa.get(il).copied().unwrap_or(false).then_some(c.n_swa).unwrap_or(0), kw);
                    let (kraw, kk, vv) = (at(l.c), at(l.c + n * kv), at(l.c + 2 * n * kv));
                    let qs = if c.q_gate { 2 * hd } else { hd };
                    // The paged pool's bases + this layer's page table when its KV lives in it (table 0: contiguous).
                    // The MTP head layer (il == n_layer) is outside kv_pl: its KV stays contiguous.
                    let kv_pl = self.kv_pl.get(il).copied().flatten();
                    let pl = kv_pl.unwrap_or(0);
                    let (pool_k, pool_v, ring_k, ring_v, table, page_size) = match (self.kvrt.as_ref(), kv_pl) {
                        (Some(rt), Some(pl)) => {
                            let lay = &rt.pool.layout;
                            (lay.pool_k_base[pl], lay.pool_v_base[pl], lay.ring_k_base[pl], lay.ring_v_base[pl],
                             self.ptables[pl].addr(), lay.page_size)
                        }
                        _ => (0u64, 0u64, 0u64, 0u64, 0u64, 0usize),
                    };
                    let paged = table != 0;
                    let use_rope = c.rope_layer.get(il).copied().unwrap_or(true);
                    g.gemm_dense(q, t, hm, ne, at(l.a), nh * qs, 0)?;
                    g.rms_norm(at(l.a), qs, qn.ptr, at(l.b), hd, hd, t * nh, eps)?;
                    if use_rope { self.rope_chunk(at(l.b), hd, t, nh, rope)?; }
                    g.gemm_dense(k, t, hm, ne, kraw, kv, SAME_X)?;
                    g.gemm_dense(v, t, hm, ne, vv, kv, SAME_X)?;
                    g.rms_norm(kraw, hd, kn.ptr, kk, hd, hd, t * nkv, eps)?;
                    if use_rope { self.rope_chunk(kk, hd, t, nkv, rope)?; }
                    if paged {
                        // The store runs before the QSA block below: that block's indexer scratch aliases this
                        // layer's k/v scratch (region c, free only after the store), so the store must read kk/vv
                        // first. Its table is fresh: the placement-only table (the written pages' current slots,
                        // uploaded here); the layer's attention reads the full table re-uploaded after its
                        // selection streams (below).
                        let pos_end = if il >= c.n_layer { self.mtp.as_ref().map_or(self.pos, |h| h.pos) + t } else { self.pos + t };
                        let place = self.kvrt.as_ref().unwrap().placement_table(pos_end);
                        self.gpu.put(&place, &self.ptables[pl], 0)?;
                        g.kv_store_paged(kk, vv, pool_k, pool_v, table, kv, t, step, hd, page_size)?;
                    } else {
                        g.kv_store(kk, vv, kc[self.cur].addr(), vc[self.cur].addr(), kv, t, step, hd)?;
                        if let Some(cache) = &self.kvbits {
                            cache.observe(at(l.b), kc[self.cur].addr(), self.pos, t)?;
                        }
                    }
                    pp.mark(&**g, pf_prof::ATTN_PROJ)?;
                    // The draft head's prompt rows only fill its KV: nothing reads its attention, FFN or output
                    // rows (row 0 of `x` took the last hidden state above). STRATA_MTP_FILL_FULL=1 runs them (A/B).
                    if il == c.n_layer && qsa.is_none() && !*MTP_FILL_FULL { g.kick()?; continue; }
                    // QSA: region c (free after kv_store) holds the raw indexer keys, raw queries and normed queries.
                    // Under `gather` the QSA rows are prefill's own cell lists instead of a block mask (same binary,
                    // the mask path as the default A/B side).
                    // A layer the gather kernel has no variant for, or with a sink or window, keeps the mask.
                    // The gather kernel reads the contiguous caches, so a paged layer keeps the mask path.
                    let gather = gather && !paged && sink.is_none() && win == 0 && crate::cuda::attn_prefill_gather_fits(nh, nkv, hd);
                    let (qm, mw, qsel) = match (qsa, &self.qsa) {
                        (Some(a), Some(b)) => {
                            let (ik, iq, iqn) = (at(l.c), at(l.c + n * super::QSA_D), at(l.c + n * (1 + super::QSA_H) * super::QSA_D));
                            let (dq, nq) = (super::QSA_D, super::QSA_H * super::QSA_D);
                            g.gemm_dense(&a.kp, t, h, ne, ik, dq, 0)?;
                            g.gemm_dense(&a.qp, t, h, ne, iq, nq, SAME_X)?;
                            // A sliding K/V window (`kv_reserve`): `step` holds rows, so the pool's RoPE turns by row + `kd`.
                            g.qsa_pool(ik, b.ring[self.cur].addr() + a.ring, a.pool[self.cur].addr(), a.kn.ptr, step, t, c.n_rot, c.rope_base, eps, kd)?;
                            // Rows with at most `top` complete blocks attend densely: no mask while all of them do.
                            if self.pos + t >= super::QSA_POOL * (b.top + 1) {
                                g.rms_norm(iq, dq, a.qn.ptr, iqn, dq, dq, t * super::QSA_H, eps)?;
                                self.rope_chunk(iqn, dq, t, super::QSA_H, rope)?;
                                pp.mark(&**g, pf_prof::QSA_IDX)?;
                                for r0 in (0..t).step_by(super::QSA_ROWS) {
                                    let rows = super::QSA_ROWS.min(t - r0);
                                    if gather {
                                        g.qsa_select(iqn + (4 * r0 * nq) as u64, a.pool[self.cur].addr(), b.score.addr(), b.sel.addr() + (4 * r0 * b.sst) as u64,
                                                     0, step, r0, rows, b.nbs, b.top, b.sst, 0, kw, false)?;
                                    } else {
                                        g.qsa_select(iqn + (4 * r0 * nq) as u64, a.pool[self.cur].addr(), b.score.addr(), 0, b.mask.addr() + (4 * r0 * b.mw) as u64,
                                                     step, r0, rows, b.nbs, b.top, 0, b.mw, kw, false)?;
                                    }
                                }
                                pp.mark(&**g, pf_prof::QSA_SEL)?;
                                if gather { (0, 0, (b.sel.addr(), b.sst)) } else { (b.mask.addr(), b.mw, (0, 0)) }
                            } else { pp.mark(&**g, pf_prof::QSA_IDX)?; (0, 0, (0, 0)) }
                        }
                        _ => (0, 0, (0, 0)),
                    };
                    let sink_addr = sink.as_ref().map_or(0, |s| s.ptr);
                    if paged {
                        // This layer's attended non-resident pages stream into the shared ring slab here, and its full
                        // page table (the placement the store ran on, plus this layer's streamed pages) re-uploads to
                        // its own buffer for the attention below. A QSA row attends its selected blocks (the mask read
                        // back from the device; every bit set is a dense row, cells clamped to the context); rows
                        // without a mask yet (or a dense layer) attend every cell so far. The window tail and the
                        // chunk's own cells always attend.
                        let n_kv = self.pos + t;
                        let mut attended: Vec<usize> = Vec::new();
                        if qm != 0 {
                            let b = self.qsa.as_ref().unwrap();
                            let mut raw = vec![0u8; 4 * t * mw];
                            self.gpu.dtoh(&b.mask, 0, &mut raw)?;
                            for r in 0..t {
                                for w in 0..mw {
                                    let at = 4 * (r * mw + w);
                                    let mut word = u32::from_le_bytes(raw[at..at + 4].try_into().unwrap());
                                    while word != 0 {
                                        let blk = w * 32 + word.trailing_zeros() as usize;
                                        word &= word - 1;
                                        attended.extend((4 * blk..(4 * blk + 4).min(n_kv)).map(|c| c as usize));
                                    }
                                }
                            }
                        } else {
                            attended.extend(0..n_kv);
                        }
                        attended.extend(self.pos..self.pos + t);
                        // The window's tail. `win` can exceed the context so far (the first chunk of a layer whose
                        // window is wider than the prompt): subtracting naively underflows usize — a panic in a debug
                        // build, and a wrapped start that yields an empty range in release, silently dropping the tail.
                        // Saturating gives the window's intended meaning there: it covers everything so far.
                        if win > 0 { attended.extend((n_kv.saturating_sub(win))..n_kv); }
                        self.paged_table_for(pl, &attended, n_kv)?;
                        g.attn_prefill_m_paged(at(l.b), pool_k, pool_v, ring_k, ring_v, table, if c.q_gate { at(l.a) } else { 0 },
                            at(l.d), step, t, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), page_size, qm, mw, sink_addr, win)?;
                    } else {
                        let (kca, vca) = match &self.kv_stage {
                            Some((sk, sv)) if crate::host_attn::on_host(il) => {
                                // K and V may have types of their own (`--k`, `--v`), so rows of different sizes.
                                let rows = (self.pos + t) * kv;
                                g.dtod(&kc[self.cur], 0, sk, 0, (g.kv_words(rows, hd) * 2).min(sk.len()))?;
                                g.dtod(&vc[self.cur], 0, sv, 0, (g.kv_words_v(rows, hd) * 2).min(sv.len()))?;
                                (sk.addr(), sv.addr())
                            }
                            _ => (kc[self.cur].addr(), vc[self.cur].addr()),
                        };
                        if qsel.0 != 0 {
                            // `gather` held for this layer; a batch step keeps the mask path (its KV lives in the per-row
                            // table, not this slot's cache, and rows never take the gather gate).
                            g.attn_prefill_gather(at(l.b), kca, vca, if c.q_gate { at(l.a) } else { 0 }, at(l.d), step, t, nh, nkv, hd,
                                                  1.0 / (hd as f32).sqrt(), qsel.0, qsel.1)?;
                            gather_layers += 1;
                        } else if rows.is_none() {
                            g.attn_prefill_m_at(at(l.b), kca, vca, if c.q_gate { at(l.a) } else { 0 }, at(l.d), step, t, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), qm, mw, sink_addr, win, self.pos)?;
                        } else {
                            g.attn_prefill_m(at(l.b), kca, vca, if c.q_gate { at(l.a) } else { 0 }, at(l.d), step, t, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), qm, mw, sink_addr, win)?;
                        }
                    }
                    probe(&mut tr, "q", &pf.slab, at(l.a), nh * qs, t)?;
                    probe(&mut tr, "k", &pf.slab, kk, kv, t)?;
                    probe(&mut tr, "v", &pf.slab, vv, kv, t)?;
                    probe(&mut tr, "attn", &pf.slab, at(l.d), nh * hd, t)?;
                    g.gemm_dense(o, t, rot(at(l.d), nh * hd, 0, t)?, nh * hd, mx, ne, mact)?;
                    pp.mark(&**g, pf_prof::ATTN)?;
                }
            }
            probe(&mut tr, "| mixer", &pf.slab, x, d, t)?;
            if let Some((_, mhc_a, mhc_f)) = &ly.mhc {
                let s = c.mhc_streams;
                let md = s * ne;
                let ones = self.mhc_ones.as_ref().unwrap().addr();
                g.hc_write(at(l.hg), mx, mhc_a.buf.addr(), ne, 0x100 | s | (mhc_a.out_dim << 16), t, false)?;
                g.rms_norm(at(l.hg), md, ones, at(l.xn), md, md, t, 1e-6)?;
                if mhc_f.weight.cols % 64 == 0 {
                    g.gemm_dense(&mhc_f.weight, t, at(l.xn), md, mhc_f.buf.addr() + 128, mhc_f.out_dim, 0)?;
                } else {
                    self.mv(&mhc_f.weight, at(l.xn), md, mhc_f.buf.addr() + 128, mhc_f.out_dim, t)?;
                }
                g.hc_mix(at(l.hg), mhc_f.buf.addr(), h, ne, 0x100 | s | (mhc_f.out_dim << 16), t)?;
                g.rms_norm(h, ne, ly.post_norm.as_ref().unwrap().ptr, h, ne, ne, t, eps)?;
            } else {
                match (&ly.post_norm, &ly.hc) {
                    (Some(pn), _) => g.rms_norm(x, ne, pn.ptr, h, ne, ne, t, eps)?,
                    (None, Some(hr)) => {
                        g.hc_write(x, mx, at(l.inj), ne, c.hc_n, t, false)?;
                        self.hc_read(&hr[1], x, t, &ha, None)?;
                    }
                    _ => unreachable!(),
                }
            }
            if dense.is_some() { rot(h, ne, 0, t)?; }
            pp.mark(&**g, pf_prof::POST)?;
            match &ly.ffn {
                Ffn::Dense { gate, up, down } => {
                    g.gemm_dense(gate, t, hm, ne, at(l.ge), c.n_ff, bf)?;
                    g.gemm_dense(up, t, hm, ne, at(l.ge), c.n_ff, 1 | SAME_X | bf)?;
                    probe(&mut tr, "gate_up", &pf.slab, at(l.ge), c.n_ff, t)?;
                    if let Some((s, r)) = dense { g.hadamard(at(l.ge), 0, s[1].addr(), 0, at(l.ge), c.n_ff, r.block, t)?; }
                    if let Some((mk, _, mhc_f)) = &ly.mhc {
                        g.gemm_dense(down, t, at(l.ge), c.n_ff, at(l.mo), ne, 0)?;
                        let leave_bit = if mk & 2 != 0 { 0x200 } else { 0 };
                        let code_f = 0x100 | leave_bit | c.mhc_streams | (mhc_f.out_dim << 16);
                        g.hc_write(at(l.hg), at(l.mo), mhc_f.buf.addr(), ne, code_f, t, false)?;
                        if mk & 2 != 0 {
                            g.dtod(&pf.slab, 4 * l.mo, &pf.slab, 0, 4 * t * ne)?;
                        }
                    } else if ly.hc.is_some() {
                        g.gemm_dense(down, t, at(l.ge), c.n_ff, at(l.mo), ne, 0)?;
                        g.hc_write(x, at(l.mo), at(l.inj), ne, c.hc_n, t, false)?;
                    } else {
                        g.gemm_dense(down, t, at(l.ge), c.n_ff, x, ne, 2 | bf)?;
                    }
                }
                Ffn::Moe { router, shared, bias } => {
                    let k = c.n_expert_used;
                    let ids_d = pf.ints.addr();
                    let read = if cpu_enabled && fixed_cpu_frac != Some(0.0) {
                        g.begin_prefill_read(&pf.slab, 4 * l.h, t * ne)?
                    } else { None };
                    // The 1-row shared gate_inp GEMM runs beside the router GEMM (both float: one launch each).
                    g.batch(&mut || {
                        g.gemm_dense(router, t, h, ne, at(l.rl), c.n_expert, 0)?;
                        if let Some(s) = shared { if let Some(gi) = &s.gate_inp { g.gemm_dense(gi, t, h, ne, at(l.sg), 1, SAME_X)?; } }
                        Ok(())
                    })?;
                    if let Some(bias) = bias {
                        g.minicpm5_router_topk(at(l.rl), bias.ptr, c.n_expert, k, c.expert_weights_scale, ids_d, at(l.wts), t)?;
                    } else {
                        g.router_topk(at(l.rl), c.n_expert, k, c.expert_weights_scale, ids_d, at(l.wts), t, c.router_sigmoid)?;
                    }
                    let (sh, sg) = match shared {
                        Some(s) => {
                            g.gemm_dense(&s.gate, t, h, ne, at(l.shg), c.n_ff_shexp, SAME_X | bf)?;
                            g.gemm_dense(&s.up, t, h, ne, at(l.shg), c.n_ff_shexp, 1 | SAME_X | bf)?;
                            (at(l.shy), if s.gate_inp.is_some() { at(l.sg) } else { 0 })
                        }
                        None => (0, 0),
                    };
                    pp.mark(&**g, pf_prof::MOE_SHARED)?;
                    probe(&mut tr, "router", &pf.slab, at(l.rl), c.n_expert, t)?;
                    probe(&mut tr, "weights", &pf.slab, at(l.wts), k, t)?;
                    let ids = g.get::<i32>(&pf.ints, 0, t * k)?;
                    // Ids outside 0..n_expert mean the router ran on corrupt logits (issue #25: one prefill past ~128k
                    // tokens). Fail here with the place, not in the index math below. ponytail: the root cause is still open.
                    if let Some(&bad) = ids.iter().find(|&&e| e < 0 || e as usize >= c.n_expert) {
                        anyhow::bail!("prefill: router gave expert id {bad} at layer {il}, chunk of {t} tokens from position {}; \
                            lower --chunk (for example --chunk 1024) or --ctx, and try STRATA_NAN_TRACE=1 for a non-finite hidden state", self.pos);
                    }
                    if let Some((timer, cpu_time)) = pending_timing.take() {
                        self.cpu_frac = adjust_cpu_frac(self.cpu_frac, cpu_time, timer.elapsed()?);
                    }
                    let cpu_frac = if cpu_enabled { fixed_cpu_frac.unwrap_or(self.cpu_frac) } else { 0.0 };
                    let cache = self.cache.as_mut().unwrap();
                    anyhow::ensure!(!cache.poisoned(), "expert cache is poisoned; cannot run MoE forward");
                    cache.record_prompt(il, &ids);
                    // Sort (token, j) pairs by expert: slot s holds token xrow[s]; inv maps t * k + j to its slot.
                    let mut off = vec![0usize; c.n_expert + 1];
                    for &e in &ids { off[e as usize + 1] += 1; }
                    for e in 0..c.n_expert { off[e + 1] += off[e]; }
                    let lx = cache.layer(il).unwrap();
                    let used = |e: &usize| off[e + 1] > off[*e];
                    let mut missed: Vec<usize> = (0..c.n_expert).filter(used).filter(|&e| cache.slot(il, e) < 0).collect();
                    let probe_cpu = cpu_enabled && fixed_cpu_frac.is_none() && self.cpu_unsampled >= 7;
                    let cpu_experts = split_cpu_experts(&mut missed, &off, &early, cpu_frac, fixed_cpu_frac.is_some(), probe_cpu);
                    if cpu_enabled && fixed_cpu_frac.is_none() && (!missed.is_empty() || !cpu_experts.is_empty()) {
                        self.cpu_unsampled = if cpu_experts.is_empty() { self.cpu_unsampled + 1 } else { 0 };
                    }
                    let row_ranges = pack_expert_rows(&off, &cpu_experts);
                    let mut fill: Vec<_> = row_ranges.iter().map(|r| r.start).collect();
                    let (mut xrow, mut inv) = (vec![0i32; t * k], vec![0i32; t * k]);
                    for (i, &e) in ids.iter().enumerate() {
                        let slot = &mut fill[e as usize];
                        xrow[*slot] = (i / k) as i32;
                        inv[i] = *slot as i32;
                        *slot += 1;
                    }
                    g.put(&xrow, &pf.ints, n * k)?;
                    g.put(&inv, &pf.ints, 2 * n * k)?;
                    let cpu = if cpu_experts.is_empty() { None } else {
                        let mut pairs: Vec<_> = cpu_experts.iter().flat_map(|&e| {
                            let xrow = &xrow;
                            row_ranges[e].clone().map(move |s| (xrow[s] as usize, e, 0.0))
                        }).collect();
                        let mut remap = vec![usize::MAX; t];
                        for &(row, _, _) in &pairs { remap[row] = 0; }
                        let needed: Vec<_> = (0..t).filter(|&row| remap[row] == 0).collect();
                        let runs = needed.chunk_by(|a, b| *b == a + 1);
                        let hs: Vec<Vec<f32>> = if let Some(read) = &read {
                            let all = read.rows()?;
                            for (i, &row) in needed.iter().enumerate() { remap[row] = i; }
                            for (row, _, _) in &mut pairs { *row = remap[*row]; }
                            needed.iter().map(|&row| all[row * ne..(row + 1) * ne].to_vec()).collect()
                        } else {
                            // Few rows in few runs: gather them into `ye` (not written yet in this layer) and read only those.
                            let hv = if needed.len() * 4 <= t * 3 && runs.clone().count() <= 16 {
                                let mut dst = 0;
                                for run in runs {
                                    g.dtod(&pf.slab, 4 * (l.h + run[0] * ne), &pf.slab, 4 * (l.ye + dst * ne), 4 * run.len() * ne)?;
                                    dst += run.len();
                                }
                                for (i, &row) in needed.iter().enumerate() { remap[row] = i; }
                                for (row, _, _) in &mut pairs { *row = remap[*row]; }
                                g.get::<f32>(&pf.slab, l.ye, needed.len() * ne)?
                            } else {
                                g.get::<f32>(&pf.slab, l.h, t * ne)?
                            };
                            hv.chunks_exact(ne).map(<[f32]>::to_vec).collect()
                        };
                        Some((pairs, hs))
                    };
                    drop(read);
                    let mut early_runs = Vec::new();
                    if !early.is_empty() {
                        early_runs = early.chunks(STAGE).map(|grp| grp.iter().enumerate()
                            .filter(|&(_, e)| missed.binary_search(e).is_ok())
                            .map(|(i, &e)| (e, i)).collect::<Vec<_>>()).collect();
                        let used = early_runs.iter().map(Vec::len).sum::<usize>();
                        early_utilization = (0.5 * early_utilization + 0.5 * used as f64 / early.len() as f64).max(0.25);
                        missed.retain(|e| early.binary_search(e).is_err());
                        early_runs.truncate(early_runs.iter().rposition(|grp| !grp.is_empty()).map_or(0, |j| j + 1));
                    }
                    if let Some(pre) = &pre {
                        let w: Vec<_> = MATS.iter().map(|name| self.m.w.layer(il, name)).collect::<anyhow::Result<_>>()?;
                        let mut rs: Vec<(usize, usize)> = missed.chunks(STAGE).flat_map(|grp| w.iter().zip(&lx.mats).flat_map(move |(w, mat)| grp.chunk_by(|a, b| *b == a + 1)
                            .map(move |run| (w.data.as_ptr() as usize + run[0] * mat.bytes, run.len() * mat.bytes)))).collect();
                        // Overlap NVMe read-ahead for the next MoE layer's hottest cold experts behind this layer's GEMMs.
                        if let Some(next_il) = (il + 1..c.n_layer).find(|&j| cache.layer(j).is_some()) {
                            rs.extend(cache.cold_ranges_for_next(self.m, next_il, 16));
                        }
                        rs.retain(|&(p, n)| !anon.iter().any(|&(a, len)| p >= a && p + n <= a + len));
                        if !rs.is_empty() { pre.send(rs); }
                    }
                    // Staged groups of at most STAGE missed experts, group j in staging section j % pf.groups. Staging holds
                    // each matrix in its own section (all gates, then ups, then downs), so experts with consecutive
                    // ids are contiguous there as in the weights and copy in one call.
                    let half = |j: usize| pf.section(j % pf.groups);  // group j's section: buffer and offset
                    let ne0 = early_runs.len();
                    let npin: Option<Vec<u64>> = if *ZERO_COPY {
                        MATS.iter().map(|name| self.m.w.layer(il, name).ok().and_then(|w| g.host_ptr(w.data))).collect()
                    } else { None };
                    let slot_at = |j: usize, i: usize| { let (b, o) = half(j); lx.mats.each_ref().map(|m| b.addr() + (o + STAGE * m.off + i * m.bytes) as u64) };
                    // A run's expert addresses: its weights in the registered file (STRATA_ZERO_COPY_EXPERTS) or its
                    // staging slot. Only experts missed at this layer read in place; the early (pre-staged) ones stay
                    // in their slots.
                    let run_at = |j: usize, run: &[(usize, usize)]| -> Vec<(usize, [u64; 3])> {
                        run.iter().map(|&(e, i)| (e, match &npin {
                            Some(b) if j >= ne0 => [0, 1, 2].map(|mi| b[mi] + (e * lx.mats[mi].bytes) as u64),
                            _ => slot_at(j, i),
                        })).collect()
                    };
                    let staged: Vec<Vec<(usize, [u64; 3])>> = early_runs.iter().enumerate()
                        .map(|(j, run)| run_at(j, run))
                        .chain(missed.chunks(STAGE).enumerate()
                            .map(|(jj, grp)| run_at(ne0 + jj, &grp.iter().enumerate().map(|(i, &e)| (e, i)).collect::<Vec<_>>())))
                        .collect();
                    // The resident experts split into one chunk per staged group, of about equal positions, so the
                    // copies run beside them too: step s runs group s - 2 and chunk s beside the copy of group s
                    // (into the section group s - pf.groups used, done by step s - 1 or earlier). A step waits only for the copies of the
                    // step two before it (`beside`), so each copy has two steps of GEMMs to hide behind.
                    // Without overlap (Vulkan without a transfer queue) one chunk: more, smaller GEMMs only cost there.
                    let ns = if g.beside_overlaps() { staged.len().max(1) } else { 1 };
                    let res: Vec<(usize, [u64; 3])> = (0..c.n_expert).filter(used)
                        .filter_map(|e| cache.expert_mat_addrs(il, e).map(|addrs| (e, addrs))).collect();
                    let total = res.iter().map(|r| off[r.0 + 1] - off[r.0]).sum::<usize>().max(1);
                    let mut chunks = vec![Vec::new(); ns];
                    let mut acc = 0;
                    for &r in &res {
                        chunks[(acc * ns / total).min(ns - 1)].push(r);
                        acc += off[r.0 + 1] - off[r.0];
                    }
                    let mut chunks = chunks.into_iter();
                    let mut groups = vec![];
                    // Per step: its groups and the staged group it copies.
                    let mut steps = vec![];
                    for s in 0..staged.len() + 2 {
                        let g0 = groups.len();
                        groups.extend(s.checked_sub(2).and_then(|j| staged.get(j)).cloned());
                        groups.extend(chunks.next());
                        steps.push((g0..groups.len(), (s < staged.len()).then_some(s)));
                    }
                    let mut tiles = Vec::new();
                    let push = |tiles: &mut Vec<u64>, grp: &[(usize, [u64; 3])], mi: usize, base: usize| {
                        let start = tiles.len() / 2;
                        for &(e, w) in grp {
                            for m0 in row_ranges[e].clone().step_by(GEMM_BM) {
                                tiles.extend([w[mi], (m0 - base) as u64 | (GEMM_BM.min(row_ranges[e].end - m0) as u64) << 32]);
                            }
                        }
                        (start, tiles.len() / 2 - start)
                    };
                    // Per step: the gate and up tiles of all its groups (one launch each: more blocks, less tail), then
                    // per group its down tiles and the slot rows lo..hi it covers. The down GEMM reads rows lo..hi of
                    // `ge` only, so its tiles count from lo and it quantizes just those rows.
                    let mut spans = Vec::new();
                    for (gs, _) in &steps {
                        let gu = [0, 1].map(|mi| { let s = tiles.len() / 2; for gi in gs.clone() { push(&mut tiles, &groups[gi], mi, 0); } (s, tiles.len() / 2 - s) });
                        let downs: Vec<_> = gs.clone().filter(|&gi| !groups[gi].is_empty()).map(|gi| {
                            let grp = &groups[gi];
                            let (lo, hi) = (row_ranges[grp[0].0].start, row_ranges[grp[grp.len() - 1].0].end);
                            (push(&mut tiles, grp, 2, lo), lo, hi)
                        }).collect();
                        spans.push((gu, downs));
                    }
                    anyhow::ensure!(8 * tiles.len() <= pf.tiles.len(), "prefill tile list overflow");
                    g.put(&tiles, &pf.tiles, 0)?;
                    let tp = |s: usize| pf.tiles.addr() + 16 * s as u64;
                    let xrow_d = pf.ints.addr() + 4 * (n * k) as u64;
                    let [mg, mu, md] = lx.mats;
                    // Gyro files: the routed experts read the rotated h and the rotated SwiGLU output (`config::Hadamard`).
                    let rot = self.hada.as_ref().zip(c.hadamard.as_ref());
                    let hx = match rot {
                        Some((s, r)) => { g.hadamard(h, 0, s[0].addr(), 0, at(l.hr), ne, r.block, t)?; at(l.hr) }
                        None => h,
                    };
                    // Groups the layer start staged already (`early`): their copies are not repeated.
                    let pre_staged = |j: usize| j < ne0;
                    // The routed GEMMs below read the early groups: wait for their copies (long done behind the mixer).
                    // With per-group marks (`STRATA_STAGE_EARLY`) each step waits for its own early group instead.
                    if !early.is_empty() && early_marks.is_empty() { g.copy_join()?; }
                    let copy = |j: usize| -> anyhow::Result<()> {
                        if npin.is_some() { return Ok(()); }
                        let grp = &staged[j];
                        for (name, mat) in MATS.iter().zip(&lx.mats) {
                            let w = self.m.w.layer(il, name)?;
                            let mut i = 0;
                            for run in grp.chunk_by(|a, b| b.0 == a.0 + 1) {
                                let e = run[0].0;
                                let slice = &w.data[e * mat.bytes..(e + run.len()) * mat.bytes];
                                let (buf, o) = half(j);
                                g.htod(slice, buf, o + STAGE * mat.off + i * mat.bytes)?;
                                // Release cold streamed prefill experts from OS page cache when the model exceeds RAM.
                                crate::weights::cold(slice);
                                i += run.len();
                            }
                        }
                        Ok(())
                    };
                    // `beside` starts a step's copies after the GEMMs before it. They queue last, so the GEMMs need not
                    // wait for the host to stage them.
                    // The CPU experts run as a job of the current rayon pool (a `serve` load with the page's threads
                    // has its own), beside the host side of the staging copies below.
                    let m = self.m;
                    let balance = cpu.is_some() && fixed_cpu_frac.is_none();
                    let mut timer = if balance { g.device_timer()? } else { None };
                    let start = std::time::Instant::now();
                    let mut cpu_out = None;
                    let gpu_time = rayon::in_place_scope(|sc| -> anyhow::Result<_> {
                        if let Some((pairs, hs)) = cpu.as_ref() {
                            let out = &mut cpu_out;
                            sc.spawn(move |_| *out = Some((crate::cpu_moe::expert_rows(m, il, hs, pairs), start.elapsed())));
                        }
                        let mut gate_flags = MOE_GATE_X;
                        pp.mark(&**g, pf_prof::MOE_SETUP)?;
                        for (s, ((_, cp), (gu, downs))) in steps.iter().zip(&spans).enumerate() {
                            // Step s runs staged group s - 2: an early one waits for its copy mark.
                            if let Some(&m) = s.checked_sub(2).filter(|&j| j < ne0).and_then(|j| early_marks.get(j)) { g.copy_wait(m)?; }
                            // A copy into a section whose early group was dropped as unused (past ne0) waits for that
                            // early copy first, so the two queues never write one section at once.
                            if let Some(&m) = cp.filter(|&j| !pre_staged(j)).map(|j| j % pf.groups).filter(|&k| k >= ne0).and_then(|k| early_marks.get(k)) { g.copy_wait(m)?; }
                            g.beside(&mut || {
                                if gu[0].1 > 0 {
                                    g.gemm_grouped(mg.ty, mg.rows, mg.cols, tp(gu[0].0), &tiles[2 * gu[0].0..2 * (gu[0].0 + gu[0].1)], hx, ne, t, xrow_d, at(l.ge), c.n_ff_exp, gate_flags)?;
                                    pp.mark(&**g, pf_prof::MOE_GATE)?;
                                    gate_flags |= SAME_X;
                                    g.gemm_grouped(mu.ty, mu.rows, mu.cols, tp(gu[1].0), &tiles[2 * gu[1].0..2 * (gu[1].0 + gu[1].1)], hx, ne, t, xrow_d, at(l.ge), c.n_ff_exp, 1 | gate_flags)?;
                                    pp.mark(&**g, pf_prof::MOE_UP)?;
                                }
                                for &((s0, n0), lo, hi) in downs {
                                    let ge = at(l.ge) + (4 * lo * c.n_ff_exp) as u64;
                                    if let Some((s, r)) = rot { g.hadamard(ge, 0, s[1].addr(), 0, ge, c.n_ff_exp, r.block, hi - lo)?; }
                                    g.gemm_grouped(md.ty, md.rows, md.cols, tp(s0), &tiles[2 * s0..2 * (s0 + n0)], at(l.ge) + (4 * lo * c.n_ff_exp) as u64, c.n_ff_exp, hi - lo, 0, at(l.ye) + (4 * lo * ne) as u64, ne, 0)?;
                                }
                                if !downs.is_empty() { pp.mark(&**g, pf_prof::MOE_DOWN)?; }
                                if let Some(j) = *cp { if !pre_staged(j) { copy(j)?; pp.mark(&**g, pf_prof::MOE_COPY)?; } }
                                Ok(())
                            })?;
                        }
                        g.beside_join()?;
                        let gpu_time = if let Some(timer) = timer.as_mut() {
                            timer.stop()?;
                            None
                        } else if balance {
                            g.sync()?;
                            Some(start.elapsed())
                        } else { None };
                        Ok(gpu_time)
                    })?;
                    if let Some((o, cpu_time)) = cpu_out {
                        let dst = l.ye + (t * k * ne - o.len());
                        g.copy_independent(&mut || g.put(&o, &pf.slab, dst))?;
                        g.copy_join()?;
                        if let Some(timer) = timer {
                            pending_timing = Some((timer, cpu_time));
                        } else if let Some(gpu_time) = gpu_time {
                            self.cpu_frac = adjust_cpu_frac(self.cpu_frac, cpu_time, gpu_time);
                        }
                    }
                    // The shared down runs last, so the routed gate and up above reuse the int8 h of the shared up.
                    if let Some(s) = shared { g.gemm_dense(&s.down, t, at(l.shg), c.n_ff_shexp, at(l.shy), ne, bf)?; }
                    pp.mark(&**g, pf_prof::MOE_SHARED_DOWN)?;
                    // Expert rows are slots (token, j) sorted by expert, not tokens.
                    probe(&mut tr, "experts_gate_up", &pf.slab, at(l.ge), c.n_ff_exp, t * k)?;
                    probe(&mut tr, "experts_down", &pf.slab, at(l.ye), ne, t * k)?;
                    if shared.is_some() {
                        probe(&mut tr, "shared_gate_up", &pf.slab, at(l.shg), c.n_ff_shexp, t)?;
                        probe(&mut tr, "shared_down", &pf.slab, at(l.shy), ne, t)?;
                        probe(&mut tr, "shared_gate", &pf.slab, at(l.sg), 1, t)?;
                    }
                    // "mo" is zero: hc_write clears it after use.
                    let fx = if ly.hc.is_some() { at(l.mo) } else { x };
                    if early_enabled && c.hadamard.is_none()
                        && self.layers.get(il + 1 - self.first).is_some_and(|next| matches!(next.ffn, Ffn::Moe { .. }))
                        && MATS.iter().all(|name| model.w.layer(il + 1, name).is_ok_and(|w| g.host_is_pinned(w.data))) {
                        let frac = if cpu_enabled { fixed_cpu_frac.unwrap_or(self.cpu_frac) } else { 0.0 };
                        let experts = plan_early(cache, il + 1, t, frac, early_utilization, true);
                        let marks = stage_early(cache, il + 1, &experts)?;
                        ahead = Some((experts, marks));
                    }
                    // Routed-expert LoRA on the resident rows of `ye` (unweighted, before the combine). The CPU rows
                    // (expert -1 here) come from `expert_rows` with their delta added.
                    if let Some(ds) = self.lora_down.get(&il) {
                        let mut rexp = vec![-1i32; t * k];
                        for e in (0..c.n_expert).filter(|e| cpu_experts.binary_search(e).is_err()) {
                            for s in row_ranges[e].clone() { rexp[s] = e as i32; }
                        }
                        g.put(&rexp, &pf.ints, 3 * n * k)?;
                        let (re, tmp) = (pf.ints.addr() + 4 * (3 * n * k) as u64, self.lora_tmp.as_ref().unwrap().addr());
                        for d in ds {
                            g.lora_rows(d.a.addr(), d.b.addr(), d.rank, c.n_ff_exp, ne, d.nexp, at(l.ge), 0, t * k, re, re, 0, d.mult, tmp, 1, at(l.ye))?;
                        }
                    }
                    g.moe_combine_seq(fx, at(l.ye), at(l.wts), pf.ints.addr() + 4 * (2 * n * k) as u64, k, sh, sg, ne, t)?;
                    if ly.hc.is_some() { g.hc_write(x, fx, at(l.inj), ne, c.hc_n, t, true)?; }
                }
            }
            #[cfg(feature = "cvec")]
            if let Some(cv) = &self.cvec && cv.covers(il) {
                let (on_addr, on_stride) = cv.active_on(rows.is_some());
                let (target, hc_streams) = match &ly.mhc {
                    Some((mk, _, _)) if mk & 2 == 0 => (at(l.hg), c.mhc_streams),
                    Some(_) => (x, 1),
                    None => (x, c.hc_n.max(1)),
                };
                g.cvec_apply(target, cv.dir.addr(), cv.s.addr(), on_addr, cv.mode, il as i32, ne, hc_streams, t, on_stride)?;
            }
            pp.mark(&**g, pf_prof::MOE)?;
            probe(&mut tr, "| ffn", &pf.slab, x, d, t)?;
            if trace { crate::say!("nan-trace pos {} layer {il}:{tr}", self.pos); tr.clear(); }
            if il < c.n_layer {
                self.finish_stream_layer(il)?;
                if let (Some(dff), Some(df)) = (&pf.dflash_feat, self.dflash.as_ref()) {
                    if let Some(idx) = df.cfg.target_layer_ids.iter().position(|&tl| tl == il) {
                        g.dflash_capture(&pf.slab, dff, &df.dfg, &df.dfm, ne, c.hc_n, t, idx, df.cfg.target_layer_ids.len())?;
                    }
                }
            }
            g.kick()?;
        }
        if kv_prof {
            crate::say!("KVPROF chunk at {pos0} +{nt0} tok: stream {stream_ms:.2} ms, layers {:.2} ms", t_compute.elapsed().as_secs_f64() * 1e3);
        }
        if let Some((timer, cpu_time)) = pending_timing {
            self.cpu_frac = adjust_cpu_frac(self.cpu_frac, cpu_time, timer.elapsed()?);
        }
        if rows.is_some() {
            // A --device split: the next part takes the rows' hidden states as its input.
            let Some(nx) = self.next.as_deref_mut() else { return Ok(()) };
            let xs = self.gpu.get::<f32>(&self.pf.as_ref().unwrap().slab, 0, t * d)?;
            return nx.prefill_chunk(toks, Some((&xs, pe)), rows);
        }
        if fill && is_eagle {
            g.dtod(&pf.slab, 4 * (t - 1) * d, &self.x, 0, 4 * d)?;
            let (lh, slab_h, old_cur_g) = {
                let pf = self.pf.as_ref().unwrap();
                let eg = self.mtp.as_ref().unwrap().eagle.as_ref().unwrap();
                self.gpu.gemm_dense(&eg.fc, t, pf.feat.as_ref().unwrap().addr(), 3 * ne, pf.slab.addr() + 4 * l.h as u64, ne, 0)?;
                (l.h, pf.slab.addr() + 4 * l.h as u64, eg.cur_g.addr())
            };
            if self.pos > 0 {
                self.mtp_run(&toks[..1], old_cur_g, false)?;
            }
            let tm = self.tmax();
            for (off, ch) in toks[1..].chunks(tm).enumerate() {
                self.mtp_run(ch, slab_h + 4 * (off * tm * ne) as u64, false)?;
            }
            let pf = self.pf.as_ref().unwrap();
            let eg = self.mtp.as_ref().unwrap().eagle.as_ref().unwrap();
            self.gpu.dtod(&pf.slab, 4 * (lh + (t - 1) * ne), &eg.cur_g, 0, 4 * ne)?;
        } else if fill && hc_step {
            // A hyper-connection draft head runs after the chunk, as `step_all` runs it: the first token with the
            // stack before the chunk (row 0 of `x`), then the rest with the chunk's rows, TMAX at a time through `x`
            // so one recorded graph serves every block. Without it the head starts with no prompt and drafts poorly.
            if self.pos > 0 { self.mtp_run(&toks[..1], self.x.addr(), false)?; }
            let tm = self.tmax();
            for (off, ch) in toks[1..].chunks(tm).enumerate() {
                self.gpu.dtod(&self.pf.as_ref().unwrap().slab, 4 * off * tm * d, &self.x, 0, 4 * ch.len() * d)?;
                self.mtp_run(ch, self.x.addr(), false)?;
            }
            let pf = self.pf.as_ref().unwrap();
            self.gpu.dtod(&pf.slab, 4 * (t - 1) * d, &self.x, 0, 4 * d)?;
        } else {
            if let Some(mh) = self.mtp.as_mut().filter(|_| fill) { mh.pos += t; }
            // Row 0 of `x` gets the last hidden state (the draft head's layer above did it when it ran).
            if !fill { g.dtod(&pf.slab, 4 * (t - 1) * d, &self.x, 0, 4 * d)?; }
        }
        if let (Some(pf), Some(df)) = (&self.pf, &self.dflash)
            && let Some(dff) = &pf.dflash_feat
        {
            let g = &self.gpu;
            let (l, n, base) = (&pf.lay, pf.chunk, pf.slab.addr());
            let at = |o: usize| base + 4 * o as u64;
            let h = at(l.h);
            let dc = &df.cfg;
            let n_ids = dc.target_layer_ids.len();
            let (df_ne, df_nkv, df_hd, df_eps) = (dc.n_embd, dc.n_head_kv, dc.head_dim, dc.eps);
            let df_kv = df_nkv * df_hd;
            g.gemm_dense(&df.fc, t, dff.addr(), n_ids * ne, at(l.a), df_ne, 0)?;
            g.rms_norm(at(l.a), df_ne, df.hidden_norm.ptr, h, df_ne, df_ne, t, df_eps)?;
            g.put(&[df.pos as i32, 0], &df.ctx_step, 0)?;
            let (kraw, kk, vv) = (at(l.c), at(l.c + n * df_kv), at(l.c + 2 * n * df_kv));
            for (li, dl) in df.layers.iter().enumerate() {
                let first_act = if li == 0 { 0 } else { SAME_X };
                g.gemm_dense(&dl.k, t, h, df_ne, kraw, df_kv, first_act)?;
                g.gemm_dense(&dl.v, t, h, df_ne, vv, df_kv, SAME_X)?;
                g.rms_norm_rope_kv(
                    kraw, df_hd, dl.kn.ptr, kk,
                    df_hd, t * df_nkv, df_eps, df_nkv, dc.n_rot, df.ctx_step.addr(), dc.rope_base,
                    vv, dl.kc[self.cur].addr(), dl.vc[self.cur].addr(),
                )?;
            }
        }
        if let Some(df) = self.dflash.as_mut() {
            df.pos += t;
            df.pend_ctx = 0;
        }
        self.pos += toks.len();
        pp.mark(&*self.gpu, pf_prof::TAIL)?;
        if let Some(stats) = self.qsa.as_mut().and_then(|q| q.stats.as_mut()) {
            stats.record(gather_layers);
            crate::say!("QSA first_layer={} pos={pos0} rows={t} gather_layers={gather_layers} gather_chunks={}/{}",
                self.first, stats.gathered, stats.chunks);
        }
        if let Some(o) = out {
            let nrow = toks.len() * d;
            let slab = &self.pf.as_ref().unwrap().slab;
            match o.buf.as_mut() {
                Some(b) => {
                    let s = &mut b.f32s()[..nrow];
                    self.gpu.dtoh(slab, 0, unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), 4 * nrow) })?;
                }
                None => o.xs = self.gpu.get::<f32>(slab, 0, nrow)?,
            }
            (o.n, o.pe) = (nrow, pe.to_vec());
            pp.mark(&*self.gpu, pf_prof::OUT)?;
            pp.report(self.first, pos0, toks.len());
            return Ok(());
        }
        let Some(nx) = self.next.as_deref_mut() else { pp.report(self.first, pos0, toks.len()); return Ok(()) };
        (nx.rope_offset, nx.pf_mrope) = (self.rope_offset, self.pf_mrope.clone());
        let xs = self.gpu.get::<f32>(&self.pf.as_ref().unwrap().slab, 0, toks.len() * d)?;
        pp.mark(&*self.gpu, pf_prof::OUT)?;
        pp.report(self.first, pos0, toks.len());
        let r = nx.prefill_chunk(toks, Some((&xs, pe)), None);
        nx.pf_mrope = None;
        r
    }

    /// `step_rows` for up to `batch_cap` distinct slots, on the GEMM kernels of prefill: one decode step a row, each
    /// row reading and extending its own slot's KV. Faster than `step_rows` forwards from some row count up; its
    /// logits differ from theirs in the last bits (as prefill's do), so a greedy token at a near-tie can differ.
    pub fn step_batch(&mut self, rows: &[(usize, u32, bool)]) -> anyhow::Result<Vec<(u32, Vec<f32>)>> { self.batch_rows(rows, true) }

    /// `step_batch` over up to `Batch::rows` rows, where adjacent rows of one slot take consecutive positions (K/V of
    /// every row is stored before attention reads it, and a row reads up to its own position). `all`: an answer for
    /// every row; else only for the rows that ask for logits (a prompt's last row), in row order.
    fn batch_rows(&mut self, rows: &[(usize, u32, bool)], all: bool) -> anyhow::Result<Vec<(u32, Vec<f32>)>> {
        self.ensure_expert_caches_available()?;
        anyhow::ensure!(self.stream.is_none(), "step_batch is not supported with dense layer streaming");
        let t = rows.len();
        // ponytail: the attention-only branch below has no dense rotation; no such file exists yet (Bonsai has GDN).
        anyhow::ensure!(!self.bt.as_ref().is_some_and(|b| b.dense) || !self.m.cfg.hadamard.as_ref().is_some_and(|r| r.dense), "step_batch: dense Hadamard needs recurrent layers");
        let pos: Vec<usize> = rows.iter().enumerate().map(|(r, &(s, ..))| *self.slot_pos(s) + rows[..r].iter().filter(|x| x.0 == s).count()).collect();
        let heads: Vec<usize> = (0..t).filter(|&r| all || rows[r].2).collect();
        // The batched forwards address K/V by position: a slot with a sliding window steps alone (`slot_shifted`).
        anyhow::ensure!(rows.iter().all(|r| !self.windowed(r.0)), "step_batch: a slot with a sliding K/V window");
        for (&(s, ..), &p) in rows.iter().zip(&pos) { self.kv_need(s, p + 1)?; }
        // Recurrent layers or experts: the layers of `prefill_chunk` in rows mode (`Batch::dense` is the forward below).
        if self.bt.as_ref().is_some_and(|b| !b.dense) {
            let (bt_rows, bt_cap) = { let bt = self.bt.as_ref().unwrap(); (bt.rows, bt.cap) };
            anyhow::ensure!((1..=bt_rows).contains(&t) && heads.len() <= bt_cap && self.rope_offset == 0, "step_batch: {t} rows, {} answers", heads.len());
            if pos.iter().any(|&p| p >= self.ctx) { anyhow::bail!("context full ({} tokens; raise --ctx)", self.ctx); }
            // Every part of a --device split holds the positions and the cache table of its own layers.
            #[cfg(feature = "cvec")]
            let cvec_flags: Vec<i32> = rows.iter().map(|&(sl, ..)| i32::from(self.slot_cvec_state(sl))).collect();
            let mut qp = Some(&mut *self);
            while let Some(q) = qp {
                let (g, bt) = (&q.gpu, q.bt.as_ref().unwrap());
                g.put(&pos.iter().flat_map(|&p| [p as i32, 0]).collect::<Vec<_>>(), &bt.step, 0)?;
                let mut table = vec![0u64; q.layers.len() * 2 * bt.rows];
                for (i, ly) in q.layers.iter().enumerate() {
                    let (a, b) = match &ly.mixer { Mixer::Attn { kc, vc, .. } => (kc, vc), Mixer::Delta { conv, s, .. } => (conv, s) };
                    for (r, &(sl, ..)) in rows.iter().enumerate() { table[(i * bt.rows + r) * 2..][..2].copy_from_slice(&[a[sl].addr(), b[sl].addr()]); }
                }
                g.put(&table, &bt.kvt, 0)?;
                #[cfg(feature = "cvec")]
                if let Some(cv) = q.cvec.as_mut() {
                    if cv.set_row_flags(&*q.gpu, &cvec_flags)? {
                        q.gpu.graph_clear()?;
                    }
                }
                qp = q.next.as_deref_mut();
            }
            let splits = (pos.iter().max().unwrap() + 1).div_ceil(256).clamp(1, crate::backend::ATT_SPLITS);
            anyhow::ensure!(t * splits <= bt_cap * crate::backend::ATT_SPLITS, "step_batch: {t} rows at {splits} splits");
            let (toks, slots): (Vec<u32>, Vec<usize>) = rows.iter().map(|r| (r.1, r.0)).unzip();
            self.prefill_chunk(&toks, None, Some((&slots, splits)))?;
        }
        #[cfg(feature = "cvec")]
        if self.bt.as_ref().is_some_and(|b| b.dense) && self.cvec.is_some() {
            let flags: Vec<i32> = rows.iter().map(|&(sl, ..)| i32::from(self.slot_cvec_state(sl))).collect();
            if self.cvec.as_mut().unwrap().set_row_flags(&*self.gpu, &flags)? {
                self.gpu.graph_clear()?;
            }
        }
        let res = {
            // The logits come from the last part of a --device split (only a model with recurrent layers or experts
            // splits here, so the dense forward below runs on one part).
            let tl = self.tail();
            let (Some(bt), Some(pf)) = (&tl.bt, &tl.pf) else { anyhow::bail!("step_batch: this model decodes with step_rows") };
            anyhow::ensure!((1..=bt.rows).contains(&t) && heads.len() <= bt.cap && self.rope_offset == 0, "step_batch: {t} rows, {} answers", heads.len());
            if pos.iter().any(|&p| p >= self.ctx) { anyhow::bail!("context full ({} tokens; raise --ctx)", self.ctx); }
            let c = &self.m.cfg;
            let (g, eps, ne, nvoc) = (&tl.gpu, c.eps, c.n_embd, c.n_vocab);
            let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
            let (kv, qs) = (nkv * hd, if c.q_gate { 2 * hd } else { hd });
            let base = pf.slab.addr();
            let at = |o: usize| base + 4 * o as u64;
            let (l, n, step) = (&pf.lay, pf.chunk, bt.step.addr());
            let (x, h) = (at(0), at(l.h));
            if bt.dense {
            g.put(&rows.iter().flat_map(|r| self.m.embed(r.1)).collect::<Vec<f32>>(), &pf.slab, 0)?;
            g.put(&pos.iter().flat_map(|&p| [p as i32, 0]).collect::<Vec<_>>(), &bt.step, 0)?;
            let mut table = vec![0u64; self.layers.len() * 2 * bt.rows];
            for (i, ly) in self.layers.iter().enumerate() {
                let Mixer::Attn { kc, vc, .. } = &ly.mixer else { unreachable!() };
                for (r, &(sl, ..)) in rows.iter().enumerate() { table[(i * bt.rows + r) * 2..][..2].copy_from_slice(&[kc[sl].addr(), vc[sl].addr()]); }
            }
            g.put(&table, &bt.kvt, 0)?;
            // The GQA kernel in every regime: with many rows the GPU is full of blocks already, so a head group takes
            // one block per 256 positions of the longest row (64 rows of 130 positions, 36 layers of Qwen3-4B on a
            // 3060: 17 ms with the splits of `step_rows`, 3.5 ms so).
            let splits = (pos.iter().max().unwrap() + 1).div_ceil(256).clamp(1, crate::backend::ATT_SPLITS);
            anyhow::ensure!(t * splits <= bt.cap * crate::backend::ATT_SPLITS, "step_batch: {t} rows at {splits} splits");
            let (kraw, kk, vv) = (at(l.c), at(l.c + n * kv), at(l.c + 2 * n * kv));
            for (i, ly) in self.layers.iter().enumerate() {
                let (Mixer::Attn { q, k, v, qn, kn, o, sink, .. }, Ffn::Dense { gate, up, down }) = (&ly.mixer, &ly.ffn) else { unreachable!() };
                let (qn, kn) = (qn.as_ref().context("missing Q normalization")?, kn.as_ref().context("missing K normalization")?);
                let kvt = bt.kvt.addr() + (8 * i * 2 * bt.rows) as u64;
                g.rms_norm(x, ne, ly.attn_norm.as_ref().unwrap().ptr, h, ne, ne, t, eps)?;
                g.gemm_dense(q, t, h, ne, at(l.a), nh * qs, BATCHED)?;
                g.gemm_dense(k, t, h, ne, kraw, kv, SAME_X | BATCHED)?;
                g.gemm_dense(v, t, h, ne, vv, kv, SAME_X | BATCHED)?;
                let win = c.swa.get(self.first + i).copied().unwrap_or(false).then_some(c.n_swa).unwrap_or(0);
                g.rms_norm_rope_qk_rows(at(l.a), qs, qn.ptr, at(l.b), nh, kraw, kn.ptr, kk, nkv, hd, eps, c.n_rot, step, c.rope_base, vv, kvt, t)?;
                g.attn_rows(at(l.b), if c.q_gate { at(l.a) } else { 0 }, at(l.d), bt.attp.addr(), step, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), t,
                            sink.as_ref().map_or(0, |s| s.ptr), win, kvt, splits)?;
                g.gemm_dense(o, t, at(l.d), nh * hd, x, ne, 2 | BATCHED)?;
                g.rms_norm(x, ne, ly.post_norm.as_ref().unwrap().ptr, h, ne, ne, t, eps)?;
                g.gemm_dense(gate, t, h, ne, at(l.ge), c.n_ff, BATCHED)?;
                g.gemm_dense(up, t, h, ne, at(l.ge), c.n_ff, 1 | SAME_X | BATCHED)?;
                g.gemm_dense(down, t, at(l.ge), c.n_ff, x, ne, 2 | BATCHED)?;
                #[cfg(feature = "cvec")]
                if let Some(cv) = &self.cvec && cv.covers(self.first + i) {
                    let (on_addr, on_stride) = cv.active_on(true);
                    g.cvec_apply(x, cv.dir.addr(), cv.s.addr(), on_addr, cv.mode, (self.first + i) as i32, ne, 1, t, on_stride)?;
                }
                g.kick()?;
            }
            }
            // Region a, not h: the next forward's first GEMM reads h, and the backend may keep the quantized rows of
            // the last GEMM input by its address.
            let (on, nr) = (tl.output_norm.as_ref().unwrap().ptr, heads.len());
            if nr == 0 { vec![] } else {
            if all { g.rms_norm(x, ne, on, at(l.a), ne, ne, t, eps)?; }
            else { for (j, &r) in heads.iter().enumerate() { g.rms_norm(at(r * ne), ne, on, at(l.a + j * ne), ne, ne, 1, eps)?; } }
            let hx = tl.dense_head(at(l.a), nr)?;
            g.gemm_dense(tl.output.as_ref().unwrap(), nr, hx, ne, bt.logits.addr(), nvoc, BATCHED)?;
            tl.add_output_lora(hx, nr, bt.logits.addr())?;
            g.argmax_rows(bt.logits.addr(), nvoc, nr, bt.amax.addr())?;
            let am = g.get::<i32>(&bt.amax, 0, nr)?;
            heads.iter().zip(am).enumerate()
                .map(|(j, (&r, tk))| Ok((tk as u32, if rows[r].2 { g.get::<f32>(&bt.logits, j * nvoc, nvoc)? } else { vec![] })))
                .collect::<anyhow::Result<Vec<_>>>()?
            }
        };
        let mut q = Some(&mut *self);
        while let Some(p) = q {
            for &(s, ..) in rows { *p.slot_pos(s) += 1; }
            p.row_tokens += t;
            p.after_experts(t, p.row_tokens)?;
            q = p.next.as_deref_mut();
        }
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::{GpuModel, pack_expert_rows, split_cpu_experts};

    #[test]
    fn gather_counts_chunks_once_even_with_many_layers() {
        let mut stats = super::GatherStats::default();
        for layers in [0, 0, 10, 4, 0] { stats.record(layers); }
        assert_eq!((stats.gathered, stats.chunks), (2, 5));
    }
    use crate::backend::{Backend, Buf, GpuTensor};
    use crate::gguf::Gguf;
    use crate::model::Model;
    use crate::quant::GgmlType;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct StubBackend {
        next_addr: AtomicU64,
        htod_left: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        dtod_left: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl StubBackend {
        fn new() -> Box<dyn Backend> {
            Self::with_faults(
                std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            )
        }
        fn with_faults(
            htod_left: std::sync::Arc<std::sync::atomic::AtomicUsize>,
            dtod_left: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        ) -> Box<dyn Backend> {
            Box::new(StubBackend { next_addr: AtomicU64::new(0x1000), htod_left, dtod_left })
        }
    }

    impl Backend for StubBackend {
        fn name(&self) -> &'static str { "stub" }
        fn device(&self) -> String { "stub".into() }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
            let len = bytes.max(1);
            let addr = self.next_addr.fetch_add((len as u64).next_multiple_of(256), Ordering::Relaxed);
            Ok(Buf::new(addr, len, ()))
        }
        fn htod(&self, _src: &[u8], _dst: &Buf, _off: usize) -> anyhow::Result<()> {
            let n = self.htod_left.load(Ordering::Relaxed);
            if n > 0 && self.htod_left.fetch_sub(1, Ordering::Relaxed) == 1 {
                anyhow::bail!("injected htod failure");
            }
            Ok(())
        }
        fn dtoh(&self, _src: &Buf, _off: usize, dst: &mut [u8]) -> anyhow::Result<()> { dst.fill(0); Ok(()) }
        fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()> {
            let n = self.dtod_left.load(Ordering::Relaxed);
            if n > 0 && self.dtod_left.fetch_sub(1, Ordering::Relaxed) == 1 {
                anyhow::bail!("injected dtod failure");
            }
            anyhow::ensure!(bytes > 0, "dtod: zero bytes");
            anyhow::ensure!(src_off + bytes <= src.len() && dst_off + bytes <= dst.len(), "dtod: {bytes} bytes out of range");
            Ok(())
        }
        fn memset(&self, _dst: &Buf) -> anyhow::Result<()> { Ok(()) }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((4 << 30, 8 << 30)) }
        fn sync(&self) -> anyhow::Result<()> { Ok(()) }
        fn graph(&self, _key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
        fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
            let mut v = vec![0u32; words.max(1)].into_boxed_slice();
            let ptr = v.as_mut_ptr();
            let addr = self.next_addr.fetch_add(((words.max(1) * 4) as u64).next_multiple_of(256), Ordering::Relaxed);
            Ok((Buf::new(addr, words.max(1) * 4, v), ptr))
        }
        fn kv_words(&self, n: usize, _hd: usize) -> usize { n }
        fn kv_rows(&self) -> bool { true }
        fn rms_norm_rope_qk_rows(&self, _q: u64, _qs: usize, _qw: u64, _qo: u64, _nh: usize, _k: u64, _kw: u64, _ko: u64, _nkv: usize, _hd: usize, _eps: f32, _nr: usize, _step: u64, _base: f32, _v: u64, _kvt: u64, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_rows(&self, _q: u64, _qg: u64, _out: u64, _part: u64, _step: u64, _nh: usize, _nkv: usize, _hd: usize, _scale: f32, _nt: usize, _sink: u64, _win: usize, _kvt: u64, _splits: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _act: i32) -> anyhow::Result<()> { Ok(()) }
        fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
        fn gemm_dense(&self, _w: &GpuTensor, n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _act: i32) -> anyhow::Result<()> {
            anyhow::ensure!(n > 0, "launch gemm_dense: zero rows");
            Ok(())
        }
        fn gemv(&self, _w: &GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { Ok(()) }
        fn gemvn(&self, _w: &GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemvq(&self, _w: &GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
        fn dequant(&self, _w: &GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _os: usize, _n: usize, r: usize, _eps: f32) -> anyhow::Result<()> {
            anyhow::ensure!(r > 0, "launch rms_norm: zero rows");
            Ok(())
        }
        fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _os: usize, _n: usize, r: usize, _eps: f32, _xq: u64, _res: u64) -> anyhow::Result<()> {
            anyhow::ensure!(r > 0, "launch rms_norm: zero rows");
            Ok(())
        }
        fn hc_silu(&self, _x: u64, _sc: f32, n: usize) -> anyhow::Result<()> {
            anyhow::ensure!(n > 0, "launch hc_silu: zero elements");
            Ok(())
        }
        fn hc_mix(&self, _xn: u64, _g: u64, _out: u64, _n: usize, _hc: usize, nt: usize) -> anyhow::Result<()> {
            anyhow::ensure!(nt > 0, "launch hc_mix: zero rows");
            Ok(())
        }
        fn hc_write(&self, _r: u64, _out: u64, _inj: u64, _n: usize, _hc: usize, nt: usize, _clear: bool) -> anyhow::Result<()> {
            anyhow::ensure!(nt > 0, "launch hc_write: zero rows");
            Ok(())
        }
        #[cfg(feature = "cvec")]
        fn cvec_apply(&self, _r: u64, _dir: u64, _s: u64, _on: u64, _mode: i32, _layer: i32, _n: usize, _hc: usize, _nt: usize, _on_stride: i32) -> anyhow::Result<()> { Ok(()) }
        fn argmax_rows(&self, _x: u64, _n: usize, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _r: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
        fn rope_pairs(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _step: u64, _base: f32, _lo: usize, _hi: usize) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_rope_kv(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _n: usize, _r: usize, _eps: f32, _p: usize, _nr: usize, _step: u64, _base: f32, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { Ok(()) }
        fn add(&self, _x: u64, _y: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_silu(&self, _qkv: u64, _st: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
        fn deltanet(&self, _y: u64, _s: u64, _b: u64, _g: u64, _d: u64, _a: u64, _o: u64, _nk: usize, _nv: usize, _i: bool, _dk: usize, _dv: usize, _sc: f32, _t: usize, _ych: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_seq(&self, _qkv: u64, _st: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _t: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> { Ok(()) }
        fn dflash2_conv(&self, _x: u64, _dw: u64, _base: u64, _out: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _part: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _out: u64, _step: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine_seq(&self, _x: u64, _ye: u64, _wts: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
        fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
        fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _step: u64, _hd: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _out: u64, _part: u64, _step: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wts: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
        fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wts: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _step: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _step: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
    }

    struct TempFile(std::path::PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
    }

    fn write_tiny_qwen3_gguf(tag: &str) -> TempFile {
        let mut kvs = Vec::new();
        let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
        let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
        let mut arch_v = Vec::new();
        w_s(&mut arch_v, "qwen3");
        w_kv(&mut kvs, "general.architecture", 8, &arch_v);
        w_kv(&mut kvs, "qwen3.block_count", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.embedding_length", 4, &64u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.feed_forward_length", 4, &64u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.head_count", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.head_count_kv", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.key_length", 4, &64u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut add_t = |name: &str, dims: &[u64]| {
            w_s(&mut hdr, name);
            hdr.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { hdr.extend(d.to_le_bytes()); }
            hdr.extend(0u32.to_le_bytes()); // F32
            hdr.extend((body.len() as u64).to_le_bytes());
            let n: usize = dims.iter().product::<u64>() as usize;
            body.resize(body.len() + n * 4, 0);
            while body.len() % 32 != 0 { body.push(0); }
        };
        add_t("token_embd.weight", &[64, 16]);
        add_t("output_norm.weight", &[64]);
        add_t("output.weight", &[64, 16]);
        add_t("blk.0.attn_norm.weight", &[64]);
        add_t("blk.0.ffn_norm.weight", &[64]);
        add_t("blk.0.attn_q_norm.weight", &[64]);
        add_t("blk.0.attn_k_norm.weight", &[64]);
        add_t("blk.0.attn_q.weight", &[64, 64]);
        add_t("blk.0.attn_k.weight", &[64, 64]);
        add_t("blk.0.attn_v.weight", &[64, 64]);
        add_t("blk.0.attn_output.weight", &[64, 64]);
        add_t("blk.0.ffn_gate.weight", &[64, 64]);
        add_t("blk.0.ffn_up.weight", &[64, 64]);
        add_t("blk.0.ffn_down.weight", &[64, 64]);

        let mut gg = Vec::new();
        gg.extend(b"GGUF");
        gg.extend(3u32.to_le_bytes());
        gg.extend(14u64.to_le_bytes());
        gg.extend(8u64.to_le_bytes());
        gg.extend(kvs);
        gg.extend(hdr);
        while gg.len() % 32 != 0 { gg.push(0); }
        gg.extend(body);

        let path = std::env::temp_dir().join(format!("strata_prefill_slots_{}_{}.gguf", tag, std::process::id()));
        std::fs::write(&path, &gg).unwrap();
        TempFile(path)
    }

    #[test]
    fn prefill_packs_cpu_rows_after_gpu_rows_without_reordering_each_group() {
        let off = [0, 3, 5, 5, 6, 10];
        assert_eq!(pack_expert_rows(&off, &[0, 3]), [6..9, 0..2, 2..2, 9..10, 2..6]);
        assert_eq!(pack_expert_rows(&off, &[]), [0..3, 3..5, 5..5, 5..6, 6..10]);
    }

    #[test]
    fn prefill_cpu_split_uses_routed_rows_and_keeps_staged_experts_on_gpu_first() {
        let off = [0, 3, 4, 5, 15, 16];
        let mut missed = vec![0, 1, 2, 3, 4];
        assert_eq!(split_cpu_experts(&mut missed, &off, &[0, 1], 0.4, false, false), [2, 4]);
        assert_eq!(missed, [0, 1, 3]);
    }

    #[test]
    fn prefill_cpu_split_can_probe_a_small_batch_without_changing_fixed_shares() {
        let off = [0, 1, 4];
        let mut missed = vec![0, 1];
        assert!(split_cpu_experts(&mut missed, &off, &[], 0.02, true, true).is_empty());
        assert_eq!(split_cpu_experts(&mut missed, &off, &[], 0.02, false, true), [0]);
        assert_eq!(missed, [1]);
    }

    #[test]
    fn cancelled_prefill_stops_at_boundary_and_slot_can_retry() {
        let path = write_tiny_qwen3_gguf("cancel_prompt");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut g = GpuModel::load_slots(&m, StubBackend::new(), 128, 4, 0, 5).unwrap();
        let ids: Vec<u32> = (0..100).map(|i| i % 16).collect();
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let result = crate::serve::PrefillWatch::Flag(flag.clone()).run(|| {
            g.prefill_cached_with(&ids, 0, 99, &mut |_| {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            })
        });
        assert!(result.unwrap_err().is::<crate::serve::ClientGone>());
        assert!((1..99).contains(&g.slot_position(0)));
        assert!(g.slot_saved(0).0.is_empty());
        assert_eq!(g.prefill_cached(&ids, 0, 99).unwrap().1, 0);
        assert_eq!(g.slot_position(0), ids.len());
    }

    #[test]
    fn cancelled_prefill_in_a_batch_does_not_cancel_its_neighbor() {
        let path = write_tiny_qwen3_gguf("cancel_batch");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut g = GpuModel::load_slots(&m, StubBackend::new(), 128, 4, 0, 5).unwrap();
        let ids: Vec<u32> = (0..100).map(|i| i % 16).collect();
        let jobs = [(1, 1, &ids[..], 0, 99), (0, 2, &ids[..], 0, 99)];
        let cancel = std::cell::Cell::new(false);
        let result = g.prefill_slots_cancellable(&jobs, &mut |_| { cancel.set(true); Ok(()) },
            &|i| i == 0 && cancel.get()).unwrap();
        assert!(result[0].as_ref().unwrap_err().is::<crate::serve::ClientGone>());
        assert_eq!(g.slot_position(1), 0);
        assert!(g.slot_saved(1).0.is_empty());
        assert!(!result[1].as_ref().unwrap().0.is_empty());
        assert_eq!(g.slot_position(0), ids.len());
        assert_eq!(g.slot_saved(0).0, &ids[..99]);
        g.use_slot(1);
        assert_eq!(g.prefill_cached(&ids, 0, 99).unwrap().1, 0);
    }

    /// An error from `between` (a card that failed for good while other slots decoded) ends a batched prompt at once.
    #[test]
    fn an_error_between_two_chunks_ends_a_batched_prefill() {
        let path = write_tiny_qwen3_gguf("between_error");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots(&m, StubBackend::new(), 64, 4, 0, 5).unwrap();
        assert!(gm.batch_cap() > 0);
        let ids: Vec<u32> = (0..30).map(|i| i % 16).collect();
        let mut calls = 0;
        let r = gm.prefill_slots(&[(0, 0, &ids, 0, 0), (1, 0, &ids, 0, 0)], &mut |_| { calls += 1; anyhow::bail!("lost") });
        assert!(r.unwrap_err().to_string().contains("lost"));
        assert_eq!(calls, 1);
    }

    /// Under `--parallel`, `between` runs `Sched::run`. When only a shifted image slot (`rope_offset != 0`) decodes
    /// alone in `lone`, `Sched::run` leaves `self.cur` on that shifted slot, so `prefill_slots` must make an unshifted
    /// job slot current again before calling `batch_rows` for the next chunk.
    #[test]
    fn prefill_slots_restores_unshifted_slot_after_between_switches_to_shifted_slot() {
        let path = write_tiny_qwen3_gguf("shifted");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        // ns > STEP_ROWS (4) enables `Batch` (`batch_cap() > 0`) for `prefill_slots`.
        let mut gm = GpuModel::load_slots(&m, StubBackend::new(), 64, 4, 0, 5).unwrap();
        assert!(gm.batch_cap() > 0);

        // Slot 0 holds an image prompt with a non-zero RoPE offset.
        gm.use_slot(0);
        gm.rope_offset = 7;

        let p1 = [1u32, 2, 3, 4, 5];
        let p2 = [6u32, 7, 8, 9, 10];
        let jobs = [(1usize, 0u64, &p1[..], 0usize, 4usize), (2usize, 0u64, &p2[..], 0usize, 4usize)];
        let mut between_calls = 0usize;
        let out = gm.prefill_slots(&jobs, &mut |g| {
            between_calls += 1;
            g.use_slot(0);
            Ok(())
        }).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(between_calls, 2);
        assert_eq!(*gm.slot_pos(1), p1.len());
        assert_eq!(*gm.slot_pos(2), p2.len());
        assert_eq!(*gm.slot_pos(0), 0);
        assert!(gm.slot_shifted(0), "slot 0's rope_offset must remain intact");
        assert!(!gm.slot_shifted(gm.cur), "prefill_slots must leave an unshifted slot current");

        // Follow-up batched decode on the prefilled slots must also succeed.
        let dec = gm.step_batch(&[(1, 11, true), (2, 12, true)]).unwrap();
        assert_eq!(dec.len(), 2);
        assert_eq!(*gm.slot_pos(1), p1.len() + 1);
        assert_eq!(*gm.slot_pos(2), p2.len() + 1);
    }

    #[test]
    fn interrupted_prefill_reuses_completed_checkpoint() {
        let path = write_tiny_mtp_gguf("interrupted_prefix", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load(&m, StubBackend::new(), 4200, 512, 0, 0).unwrap();
        gm.short = 1;
        gm.cache_ram = 8 << 20;
        let tokens = vec![1; 4100];
        let result = gm.prefill_cached_with(&tokens, 0, 4099, &mut |g| {
            anyhow::ensure!(g.pos < 4096, "interrupt");
            Ok(())
        });
        assert_eq!(result.unwrap_err().to_string(), "interrupt");
        assert_eq!(gm.prefill_cached(&tokens, 0, 4099).unwrap().1, 4096);
    }

    #[test]
    fn live_prefix_survives_diverging_tails() {
        let path = write_tiny_mtp_gguf("live_prefix", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.short = 1;
        gm.cache_ram = 8 << 20;
        gm.prefill(&[1, 2, 3]).unwrap();
        gm.checkpoint(&[1, 2, 3]).unwrap();
        for tail in [4, 5, 6] {
            assert_eq!(gm.prefill_cached(&[1, 2, 3, tail, 7], 0, 4).unwrap().1, 3);
        }
        gm.owner += 1;
        assert_eq!(gm.prefill_cached(&[1, 2, 3, 5, 7], 0, 4).unwrap().1, 0);
        assert!(gm.checkpoints.iter().all(|c| c.sys));
    }

    /// A prompt that keeps only an earlier part of a conversation goes to the slot holding that conversation's
    /// context checkpoints (`--ctx-checkpoints` on); with them off a slot counts its saved state only, and the
    /// choice is exactly what it was.
    #[test]
    fn slot_match_counts_checkpoints_only_when_on() {
        let path = write_tiny_qwen3_gguf("slot_match");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots(&m, StubBackend::new(), 64, 4, 0, 5).unwrap();
        let ids: Vec<u32> = (100..164).collect();
        gm.ck_max = 0;
        // Slot 1: a checkpoint after 40 of these tokens. Slot 2: a saved state after 60 that `ids` extend.
        gm.use_slot(1);
        gm.checkpoints.push(super::super::Checkpoint { ids: ids[..40].to_vec(), owner: 7, sys: false, cvec: false, parts: vec![] });
        gm.use_slot(2);
        (gm.saved_ids, gm.saved_owner) = (ids[..60].to_vec(), 7);
        gm.use_slot(0);
        assert_eq!((gm.slot_match(1, &ids, 50, 7, false), gm.slot_match(0, &ids, 50, 7, false)), (0, 0), "off: a checkpoint must not count");
        assert_eq!(gm.slot_match(2, &ids, 60, 7, false), 60, "off: the saved state counts, as before");
        assert_eq!(gm.slot_match(2, &ids, 50, 7, false), 0, "off: a saved state the prompt does not extend counts for nothing");
        gm.ck_max = 8;
        assert_eq!(gm.slot_match(1, &ids, 50, 7, false), 40, "on: the checkpoint the prompt continues");
        assert_eq!(gm.slot_match(1, &ids, 50, 8, false), 0, "another owner's checkpoint counts for nothing");
        assert_eq!(gm.slot_match(1, &ids, 30, 7, false), 0, "a checkpoint past keep counts for nothing");
        assert_eq!(gm.slot_match(2, &ids, 60, 7, false), 60, "the saved state still counts");
        // The current slot's checkpoints count too.
        gm.use_slot(1);
        assert_eq!(gm.slot_match(1, &ids, 50, 7, false), 40);
    }

    /// A checkpoint as the tests below build them: `n` of `ids`, `data` bytes of state in one part.
    fn fake_checkpoint(ids: &[u32], n: usize, data: usize) -> super::super::Checkpoint {
        super::super::Checkpoint {
            ids: ids[..n].to_vec(), owner: 0, sys: false, cvec: false,
            parts: vec![super::super::CheckpointPart { data: vec![vec![0u8; data]], pos: n, ple_prev: [-1, -1] }],
        }
    }

    /// The parked conversations and the context checkpoints share `--cache-ram`: a parked state that needs room
    /// drops the oldest checkpoint first (of any slot), a checkpoint never drops a parked state, a slot holds at
    /// most `--ctx-checkpoints`, and off (0) takes none.
    #[test]
    fn checkpoints_and_parked_states_share_cache_ram() {
        let path = write_tiny_qwen3_gguf("shares");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots(&m, StubBackend::new(), 64, 4, 0, 1).unwrap();
        let ids: Vec<u32> = (100..164).collect();
        // One checkpoint of this model is its (empty) state plus 4 B per token of its list: 256 B at 64 tokens.
        assert_eq!(gm.ck_bytes_at(64), 256);
        assert_eq!((gm.ck_max, gm.ck_step), (8, 4096), "on by default: 8 per slot, 4096 tokens apart");
        // Distinct id ranges and distinct slot bytes (so the content-addressed Store does not deduplicate them).
        let parked = |base: u32, n: usize, bytes: usize, tag: u8| crate::prompt_cache::Snapshot {
            ids: (base..base + n as u32).collect(), owner: 0, sys: false, cvec: false,
            parts: vec![crate::prompt_cache::PartSnap { ple_prev: [-1, -1], slot: vec![vec![tag; bytes]], kv: vec![] }],
        };
        // 4096 B for everything: two checkpoints (1040 and 1120 B) and a parked state of 1400 B (+16 ple_prev) fit;
        // a second parked state needs room and drops the oldest checkpoint, not a parked state.
        gm.cache_ram = 4096;
        gm.checkpoints = vec![fake_checkpoint(&ids, 10, 1000), fake_checkpoint(&ids, 30, 1000)];
        gm.insert_snapshot(parked(1000, 10, 1400, 1)).unwrap();
        assert_eq!(gm.checkpoints.iter().filter(|c| !c.sys).count(), 2);
        gm.insert_snapshot(parked(2000, 20, 1400, 2)).unwrap();
        let at: Vec<usize> = gm.checkpoints.iter().filter(|c| !c.sys).map(super::super::Checkpoint::n).collect();
        assert_eq!(at, [30], "the oldest checkpoint went for the parked state");
        assert_eq!(gm.parked.len(), 2, "both parked states stay");
        // A new checkpoint of 40 B fits in what is left (3952 + 40); a parked state is never dropped for one.
        gm.checkpoint(&ids[..10]).unwrap();
        let at: Vec<usize> = gm.checkpoints.iter().filter(|c| !c.sys).map(super::super::Checkpoint::n).collect();
        assert_eq!(at, [10, 30]);
        assert_eq!(gm.parked.len(), 2);
        // A slot holds at most `ck_max`: the oldest goes for a new one.
        gm.ck_max = 2;
        gm.cache_ram = 1 << 20;
        gm.checkpoint(&ids[..50]).unwrap();
        let at: Vec<usize> = gm.checkpoints.iter().filter(|c| !c.sys).map(super::super::Checkpoint::n).collect();
        assert_eq!(at, [30, 50], "the oldest of three went for the third");
        // Parked states filling the budget: a checkpoint that does not fit is not taken, the parked states stay.
        gm.parked = crate::prompt_cache::Store::new();
        gm.cache_ram = 4096;
        gm.insert_snapshot(parked(1000, 10, 2030, 3)).unwrap();
        gm.insert_snapshot(parked(2000, 20, 2030, 4)).unwrap();
        gm.checkpoints.clear();
        gm.checkpoint(&ids[..10]).unwrap();
        assert!(gm.checkpoints.iter().all(|c| c.sys), "over a full budget: not taken");
        assert_eq!(gm.parked.len(), 2);
        // Off: nothing taken, the budget is the parked states' alone.
        gm.set_ctx_checkpoints(0, 4096);
        assert_eq!(gm.ck_max, 0);
        gm.insert_snapshot(parked(3000, 30, 2030, 5)).unwrap();
        assert_eq!(gm.parked.len(), 2, "the parked states evict each other within cache_ram alone");
    }

    /// Taking a checkpoint back parks the state the slot holds first, and in the shared budget that may drop the
    /// oldest checkpoints to fit `cache_ram` (`insert_parked`): the checkpoint the prompt continues is then found
    /// again by its position, not restored through an index that has moved; without it the prompt starts over.
    #[test]
    fn checkpoint_is_found_again_after_parking() {
        let path = write_tiny_qwen3_gguf("park_then_checkpoint");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots(&m, StubBackend::new(), 64, 4, 0, 1).unwrap();
        let ids: Vec<u32> = (100..164).collect();
        gm.ck_max = 8;
        let ck = |n: usize| fake_checkpoint(&ids, n, 0);
        // Two checkpoints after 20 and 40 tokens (80 and 160 B), and a saved state of 60 tokens that a prompt of 50
        // does not extend (the Store includes 16 B per part for ple_prev in its checkpoint blob).
        let parked = gm.kv_bufs().iter().map(|(b, r)| b.len() / r * 60).sum::<usize>() + gm.slot().iter().map(|b| b.len()).sum::<usize>() + 16;
        let setup = |gm: &mut GpuModel<'_>| { gm.checkpoints = vec![ck(20), ck(40)]; (gm.saved_ids, gm.saved_owner, gm.saved_pos) = (ids[..60].to_vec(), 0, 60); };
        // Room for the parked state and the checkpoint at 40, not for the one at 20: parking drops the latter, and
        // the prompt still resumes from the checkpoint at 40.
        setup(&mut gm);
        gm.cache_ram = parked + 160;
        assert_eq!(gm.cache_begin(&ids[..50], 50).unwrap(), 40, "the prompt resumes from the checkpoint at 40");
        assert_eq!((gm.saved_ids.clone(), gm.pos), (ids[..40].to_vec(), 40));
        let at: Vec<usize> = gm.checkpoints.iter().map(super::super::Checkpoint::n).collect();
        assert_eq!(at, [40], "the oldest checkpoint went for the parked state");
        assert_eq!(gm.parked.len(), 1);
        // Room for the parked state only: both checkpoints go, and the prompt starts over.
        setup(&mut gm);
        gm.cache_ram = parked;
        assert_eq!(gm.cache_begin(&ids[..50], 50).unwrap(), 0, "without its checkpoint the prompt starts over");
        assert!(gm.checkpoints.is_empty() && gm.pos == 0);
        assert_eq!(gm.parked.len(), 1);
        // Room for everything: the state is parked and both checkpoints stay.
        setup(&mut gm);
        let _ = gm.parked.clear();
        gm.cache_ram = parked + 1 << 10;
        assert_eq!(gm.cache_begin(&ids[..50], 50).unwrap(), 40);
        let at: Vec<usize> = gm.checkpoints.iter().map(super::super::Checkpoint::n).collect();
        assert_eq!(at, [20, 40]);
    }

    /// A full `cache_ram` drops the oldest checkpoint of the current slot first, then that of the slot made
    /// current least recently, never a parked state.
    #[test]
    fn a_full_cache_ram_drops_the_least_recently_used_slots_checkpoints_first() {
        let path = write_tiny_qwen3_gguf("share_slots");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load_slots(&m, StubBackend::new(), 64, 4, 0, 3).unwrap();
        let ids: Vec<u32> = (100..164).collect();
        gm.ck_max = 8;
        gm.cache_ram = 2048;
        // Each slot holds one checkpoint of 1040 bytes (slot 2 is used after slot 1, slot 0 last): 3120 in all.
        gm.use_slot(1);
        gm.checkpoints = vec![fake_checkpoint(&ids, 10, 1000)];
        gm.use_slot(2);
        gm.checkpoints = vec![fake_checkpoint(&ids, 10, 1000)];
        gm.use_slot(0);
        gm.checkpoints = vec![fake_checkpoint(&ids, 10, 1000)];
        // A new one of 40 bytes: the current slot's goes first, then slot 1's (used before slot 2); 1080 is left.
        gm.checkpoint(&ids[..10]).unwrap();
        let count = |gm: &GpuModel<'_>, s: usize| if s == gm.cur { gm.checkpoints.iter().filter(|c| !c.sys).count() }
            else { gm.seqs[s].checkpoints.iter().filter(|c| !c.sys).count() };
        assert_eq!((count(&gm, 0), count(&gm, 1), count(&gm, 2)), (1, 0, 1));
        assert_eq!(gm.all_checkpoint_bytes(), 1000 + 4 * 10 + 4 * 10);
        assert!(gm.parked.is_empty());
    }

    fn write_tiny_mtp_gguf(tag: &str, hc_n: usize) -> TempFile {
        let mut kvs = Vec::new();
        let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
        let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
        let arch = if hc_n > 0 { "qwen3moe" } else { "qwen3" };
        let mut arch_v = Vec::new();
        w_s(&mut arch_v, arch);
        let mut kv_n = 0u64;
        let mut push_kv = |k: &str, t: u32, p: &[u8]| { w_kv(&mut kvs, k, t, p); kv_n += 1; };
        push_kv("general.architecture", 8, &arch_v);
        push_kv(&format!("{arch}.block_count"), 4, &2u32.to_le_bytes());
        push_kv(&format!("{arch}.nextn_predict_layers"), 4, &1u32.to_le_bytes());
        push_kv(&format!("{arch}.embedding_length"), 4, &64u32.to_le_bytes());
        push_kv(&format!("{arch}.feed_forward_length"), 4, &64u32.to_le_bytes());
        push_kv(&format!("{arch}.attention.head_count"), 4, &1u32.to_le_bytes());
        push_kv(&format!("{arch}.attention.head_count_kv"), 4, &1u32.to_le_bytes());
        push_kv(&format!("{arch}.attention.key_length"), 4, &64u32.to_le_bytes());
        push_kv(&format!("{arch}.attention.layer_norm_rms_epsilon"), 6, &1e-6f32.to_le_bytes());
        if hc_n > 0 {
            push_kv(&format!("{arch}.expert_count"), 4, &2u32.to_le_bytes());
            push_kv(&format!("{arch}.expert_used_count"), 4, &1u32.to_le_bytes());
            push_kv(&format!("{arch}.expert_feed_forward_length"), 4, &64u32.to_le_bytes());
            push_kv(&format!("{arch}.hyper_connection.count"), 4, &(hc_n as u32).to_le_bytes());
            push_kv(&format!("{arch}.hyper_connection.low_rank"), 4, &16u32.to_le_bytes());
        }

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut t_n = 0u64;
        let mut add_t = |name: &str, dims: &[u64]| {
            w_s(&mut hdr, name);
            hdr.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { hdr.extend(d.to_le_bytes()); }
            hdr.extend(0u32.to_le_bytes()); // F32
            hdr.extend((body.len() as u64).to_le_bytes());
            let n: usize = dims.iter().product::<u64>() as usize;
            body.resize(body.len() + n * 4, 0);
            while body.len() % 32 != 0 { body.push(0); }
            t_n += 1;
        };
        let add_hc = |add: &mut dyn FnMut(&str, &[u64]), p: &str| {
            let d = (hc_n * 64) as u64;
            add(&format!("{p}norm.weight"), &[d]);
            add(&format!("{p}down.weight"), &[d, 16]);
            add(&format!("{p}up.weight"), &[16, d]);
        };

        add_t("token_embd.weight", &[64, 16]);
        add_t("output.weight", &[64, 16]);
        add_t("output_norm.weight", &[64]);
        if hc_n > 0 {
            add_hc(&mut add_t, "output_hc_");
        }
        for il in 0..2 {
            if hc_n > 0 {
                add_hc(&mut add_t, &format!("blk.{il}.hc_attn_"));
                add_hc(&mut add_t, &format!("blk.{il}.hc_ffn_"));
                add_t(&format!("blk.{il}.ffn_gate_inp.weight"), &[64, 2]);
                add_t(&format!("blk.{il}.ffn_gate_exps.weight"), &[64, 64, 2]);
                add_t(&format!("blk.{il}.ffn_up_exps.weight"), &[64, 64, 2]);
                add_t(&format!("blk.{il}.ffn_down_exps.weight"), &[64, 64, 2]);
            } else {
                add_t(&format!("blk.{il}.attn_norm.weight"), &[64]);
                add_t(&format!("blk.{il}.ffn_norm.weight"), &[64]);
                add_t(&format!("blk.{il}.ffn_gate.weight"), &[64, 64]);
                add_t(&format!("blk.{il}.ffn_up.weight"), &[64, 64]);
                add_t(&format!("blk.{il}.ffn_down.weight"), &[64, 64]);
            }
            add_t(&format!("blk.{il}.attn_q_norm.weight"), &[64]);
            add_t(&format!("blk.{il}.attn_k_norm.weight"), &[64]);
            add_t(&format!("blk.{il}.attn_q.weight"), &[64, 64]);
            add_t(&format!("blk.{il}.attn_k.weight"), &[64, 64]);
            add_t(&format!("blk.{il}.attn_v.weight"), &[64, 64]);
            add_t(&format!("blk.{il}.attn_output.weight"), &[64, 64]);
        }
        add_t("blk.1.nextn.enorm.weight", &[64]);
        add_t("blk.1.nextn.hnorm.weight", &[(hc_n.max(1) * 64) as u64]);
        add_t("blk.1.nextn.eh_proj.weight", &[128, 64]);
        if hc_n > 0 {
            add_hc(&mut add_t, "blk.1.nextn.hc_head_");
        } else {
            add_t("blk.1.nextn.shared_head_norm.weight", &[64]);
        }

        let mut gg = Vec::new();
        gg.extend(b"GGUF");
        gg.extend(3u32.to_le_bytes());
        gg.extend(t_n.to_le_bytes());
        gg.extend(kv_n.to_le_bytes());
        gg.extend(kvs);
        gg.extend(hdr);
        while gg.len() % 32 != 0 { gg.push(0); }
        gg.extend(body);

        let path = std::env::temp_dir().join(format!("strata_prefill_mtp_{}_{}.gguf", tag, std::process::id()));
        std::fs::write(&path, &gg).unwrap();
        TempFile(path)
    }

    #[test]
    fn prefill_hc_mtp_handles_single_token_trailing_and_initial_chunks() {
        let path = write_tiny_mtp_gguf("hc_mtp", 2);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();

        // Trailing 1-token chunk (5 = 4 + 1 with chunk=4, pos > 0) reproduces issue #282:
        // `t - 1 == 0` must not launch `rms_norm` with zero rows.
        let mut gm = GpuModel::load(&m, StubBackend::new(), 32, 4, 0, 2).unwrap();
        gm.short = 1;
        gm.prefill(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(gm.pos, 5);
        assert_eq!(gm.mtp.as_ref().unwrap().pos, 4);
        assert!(gm.mtp_synced());
        gm.prefill(&[6]).unwrap();
        assert_eq!(gm.pos, 6);
        assert_eq!(gm.mtp.as_ref().unwrap().pos, 5);
        assert!(gm.mtp_synced());

        // Single-token chunk at pos == 0 (`skip == 1`, `tm == 0`) followed by a second 1-token chunk.
        let mut gm1 = GpuModel::load(&m, StubBackend::new(), 32, 1, 0, 2).unwrap();
        gm1.short = 1;
        gm1.prefill(&[1]).unwrap();
        assert_eq!(gm1.pos, 1);
        assert_eq!(gm1.mtp.as_ref().unwrap().pos, 0);
        assert!(gm1.mtp_synced());
        gm1.prefill(&[2]).unwrap();
        assert_eq!(gm1.pos, 2);
        assert_eq!(gm1.mtp.as_ref().unwrap().pos, 1);
        assert!(gm1.mtp_synced());
    }

    #[test]
    fn prefill_plain_mtp_handles_single_token_trailing_and_initial_chunks() {
        let path = write_tiny_mtp_gguf("plain_mtp", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();

        let mut gm = GpuModel::load(&m, StubBackend::new(), 32, 4, 0, 2).unwrap();
        gm.short = 1;
        gm.prefill(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(gm.pos, 5);
        assert_eq!(gm.mtp.as_ref().unwrap().pos, 4);
        assert!(gm.mtp_synced());
        gm.prefill(&[6]).unwrap();
        assert_eq!(gm.pos, 6);
        assert_eq!(gm.mtp.as_ref().unwrap().pos, 5);
        assert!(gm.mtp_synced());

        let mut gm1 = GpuModel::load(&m, StubBackend::new(), 32, 1, 0, 2).unwrap();
        gm1.short = 1;
        gm1.prefill(&[1]).unwrap();
        assert_eq!(gm1.pos, 1);
        assert_eq!(gm1.mtp.as_ref().unwrap().pos, 0);
        assert!(gm1.mtp_synced());
        gm1.prefill(&[2]).unwrap();
        assert_eq!(gm1.pos, 2);
        assert_eq!(gm1.mtp.as_ref().unwrap().pos, 1);
        assert!(gm1.mtp_synced());
    }

    #[test]
    fn prompt_cache_rejects_directory_or_file_parent_without_binding_path() {
        let path = write_tiny_mtp_gguf("pc_dir_guard", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();

        let dir = std::env::temp_dir().join(format!("strata_pc_guard_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("regular.bin");
        std::fs::write(&file, b"not-a-dir").unwrap();

        let mut gm = GpuModel::load(&m, StubBackend::new(), 32, 4, 0, 2).unwrap();
        gm.cache_ram = 1 << 20;

        assert!(gm.load_prompt_cache(&dir).is_err(), "passing a directory directly must fail");
        assert!(gm.prompt_cache_path.is_none(), "failed directory load must not bind prompt_cache_path");

        let under_file = file.join("model.stratapc");
        assert!(gm.load_prompt_cache(&under_file).is_err(), "passing a file as parent directory must fail");
        assert!(gm.prompt_cache_path.is_none(), "failed file-parent load must not bind prompt_cache_path");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prompt_cache_per_model_files_survive_model_switch_and_flush_kept_reply() {
        let path_a = write_tiny_mtp_gguf("pc_model_a", 2);
        let path_b = write_tiny_mtp_gguf("pc_model_b", 0);
        let gg_a = Gguf::open(&path_a.0).unwrap();
        let gg_b = Gguf::open(&path_b.0).unwrap();
        let m_a = Model::load(&gg_a).unwrap();
        let m_b = Model::load(&gg_b).unwrap();

        let dir = std::env::temp_dir().join(format!("strata_pc_models_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file_a = dir.join("model_a.stratapc");
        let file_b = dir.join("model_b.stratapc");

        // Model A prefills, keeps a reply in saved state, and flushes on unload.
        {
            let mut gm_a = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm_a.short = 1;
            gm_a.cache_ram = 8 << 20;
            gm_a.load_prompt_cache(&file_a).unwrap();
            let (_, reused) = gm_a.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            assert_eq!(reused, 0);
            assert!(file_a.exists());
            // Simulate a generated reply token kept in GPU state before model switch.
            gm_a.prefill(&[5]).unwrap();
            gm_a.save_state().unwrap();
            (gm_a.saved_ids, gm_a.saved_owner) = (vec![1, 2, 3, 4, 5], gm_a.owner);
            gm_a.sync_saved_to_prompt_cache().unwrap();
            // Drafter-off image turn must not overwrite the drafter-enabled cache file.
            let before = std::fs::read(&file_a).unwrap();
            let mtp = gm_a.mtp.take();
            gm_a.drafts_off = Some((mtp, None, None));
            gm_a.saved_ids = vec![9, 10, 11, 12, 13];
            gm_a.sync_saved_to_prompt_cache().unwrap();
            assert_eq!(std::fs::read(&file_a).unwrap(), before);
        }

        // Switching to Model B (different layout/fingerprint: k=0 vs k=2) writes its own cache file without touching Model A's.
        {
            let mut gm_b = GpuModel::load(&m_b, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm_b.short = 1;
            gm_b.cache_ram = 8 << 20;
            gm_b.load_prompt_cache(&file_b).unwrap();
            let (_, reused) = gm_b.prefill_cached(&[7, 8, 9, 10], 0, 3).unwrap();
            assert_eq!(reused, 0);
            assert!(file_b.exists());
            assert!(file_a.exists());
        }

        // Reloading Model A and Model B restores each model's cached tokens (including A's flushed reply).
        {
            let mut gm_a = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm_a.short = 1;
            gm_a.cache_ram = 8 << 20;
            gm_a.load_prompt_cache(&file_a).unwrap();
            let (_, reused_a) = gm_a.prefill_cached(&[1, 2, 3, 4, 5, 6], 0, 5).unwrap();
            assert_eq!(reused_a, 5, "Model A must reuse its flushed prompt + reply tokens after Model B ran");

            let mut gm_b = GpuModel::load(&m_b, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm_b.short = 1;
            gm_b.cache_ram = 8 << 20;
            gm_b.load_prompt_cache(&file_b).unwrap();
            let (_, reused_b) = gm_b.prefill_cached(&[7, 8, 9, 11], 0, 3).unwrap();
            assert_eq!(reused_b, 3, "Model B must reuse its own cached prefix after Model A reloaded");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prompt_cache_keeps_the_history_before_a_kept_reply() {
        // A kept reply's state supersedes the state at the end of its history, but a next turn that renders the
        // reply differently (its reasoning dropped) continues only that history. In memory the stash serves it;
        // after a restart the prompt cache file must too.
        let path = write_tiny_mtp_gguf("pc_stash", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let dir = std::env::temp_dir().join(format!("strata_pc_stash_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("stash.stratapc");
        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.load_prompt_cache(&file).unwrap();
            // History [1, 2, 3] (kept), generation prompt [4], then a reply token 5 kept as the saved state.
            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            assert_eq!(reused, 0);
            gm.prefill(&[5]).unwrap();
            gm.save_reply_state(0).unwrap();
            (gm.saved_ids, gm.saved_owner, gm.reply_kept) = (vec![1, 2, 3, 4, 5], gm.owner, true);
            gm.sync_saved_to_prompt_cache().unwrap();
        }
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.short = 1;
        gm.cache_ram = 8 << 20;
        gm.load_prompt_cache(&file).unwrap();
        // The next turn renders the reply as 6, not 5: only the history before it is a prefix.
        let (_, reused) = gm.prefill_cached(&[1, 2, 3, 6, 7, 8], 0, 5).unwrap();
        assert_eq!(reused, 3, "the history before the kept reply must survive a restart");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Two histories with the same system prompt and owner alternate on one slot, one turn keeping a reply: the
    /// alternating turns are served the same with checkpoints on and off (the system-prompt stash, the parked states
    /// and the history before a kept reply decide; a checkpoint of one history never serves the other, whose tokens
    /// differ past the system prompt). A turn that then keeps the first tokens of its own conversation's last turn
    /// resumes from that turn's checkpoint with the feature on, and from the system prompt with it off.
    #[test]
    fn alternating_histories_with_a_kept_reply_serve_the_same_with_checkpoints_on_and_off() {
        let path = write_tiny_mtp_gguf("pc_alternating", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let run = |on: bool| {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 2, 0, 0).unwrap();
            (gm.short, gm.cache_ram) = (1, 8 << 20);
            if on { (gm.ck_max, gm.ck_step) = (8, 1); } else { gm.ck_max = 0; }
            let (a, b, sys, keep) = ([1, 2, 3, 4, 5, 6, 7], [1, 2, 8, 9, 10, 11, 12], 2, 6);
            let mut reused = vec![];
            let (_, r) = gm.prefill_cached(&a, sys, keep).unwrap(); reused.push(r);   // A, fresh (a checkpoint at 4 when on)
            let (_, r) = gm.prefill_cached(&b, sys, keep).unwrap(); reused.push(r);   // B: the system-prompt stash, A parked
            let (_, r) = gm.prefill_cached(&a, sys, keep).unwrap(); reused.push(r);   // A again: its parked state
            // A's reply is kept: the saved state becomes prompt + reply, the stash the history before it.
            gm.prefill(&[13]).unwrap();
            gm.save_reply_state(0).unwrap();
            let mut kept = a.to_vec(); kept.push(13);
            (gm.saved_ids, gm.saved_owner, gm.reply_kept) = (kept, gm.owner, true);
            let (_, r) = gm.prefill_cached(&b, sys, keep).unwrap(); reused.push(r);   // B past the kept reply: its parked state
            let (next, other) = ([1, 2, 3, 4, 5, 6, 7, 13, 14, 15], [1, 2, 3, 4, 5, 6, 7, 16, 17, 18]);
            let (_, r) = gm.prefill_cached(&next, sys, 9).unwrap(); reused.push(r);  // A's next turn keeps the reply: the parked reply state (8)
            let (_, r) = gm.prefill_cached(&other, sys, 9).unwrap(); reused.push(r);  // the reply rendered differently: the system prompt
            let part = [1, 2, 3, 4, 19, 20];
            let (_, r) = gm.prefill_cached(&part, sys, 5).unwrap(); reused.push(r);  // A keeps the first four tokens of that turn
            (reused, gm.checkpoints.iter().filter(|c| !c.sys).map(super::super::Checkpoint::n).collect::<Vec<_>>())
        };
        let off = run(false).0;
        // Because failure-atomic `unpark_with_parts` keeps `checkpoints` (including the `sys` stash) until Commit,
        // `park_conversation()` preserves the history before the kept reply (6 tokens), so regenerating with a
        // differently rendered reply reuses all 6 tokens instead of falling back to the 2-token system prompt.
        assert_eq!(off, [0, 2, 6, 6, 8, 6, 2], "with checkpoints off: {off:?}");
        let (on, left) = run(true);
        assert_eq!(on[..6], off[..6], "the alternating turns are served the same with checkpoints on: {on:?}");
        // Step 5 reused the preserved pre-reply state via `unpark`, which replaced the slot's K/V rows and cleared
        // checkpoint 4; so the last turn falls back to the 2-token system prompt.
        assert_eq!(on[6], 2, "checkpoint 4 was cleared when step 5 unparked the pre-reply state");
        assert!(left.iter().all(|&n| n >= 2), "remaining checkpoints are from the last turn's fresh prefill: {left:?}");
    }

    /// A kept reply, then a prompt that branches off inside the history and resumes from a checkpoint: the reply's
    /// state is parked first, so the conversation can return to it.
    #[test]
    fn a_checkpoint_resume_parks_the_kept_reply() {
        let path = write_tiny_mtp_gguf("pc_ck_reply", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 2, 0, 0).unwrap();
        (gm.short, gm.cache_ram, gm.ck_max, gm.ck_step) = (1, 8 << 20, 8, 1);
        gm.prefill_cached(&[1, 2, 3, 4, 5, 6, 7], 2, 6).unwrap();
        gm.prefill(&[13]).unwrap();
        gm.save_reply_state(0).unwrap();
        (gm.saved_ids, gm.saved_owner, gm.reply_kept) = (vec![1, 2, 3, 4, 5, 6, 7, 13], gm.owner, true);
        let (_, reused) = gm.prefill_cached(&[1, 2, 3, 4, 19, 20], 2, 5).unwrap();
        assert_eq!(reused, 4, "the branch resumes from the checkpoint at 4");
        let (_, reused) = gm.prefill_cached(&[1, 2, 3, 4, 5, 6, 7, 13, 14, 15], 2, 9).unwrap();
        assert_eq!(reused, 8, "back on the first conversation: the kept reply's state");
    }

    #[test]
    fn prompt_cache_keeps_the_reply_when_cache_ram_holds_one_state() {
        // `--cache-ram` room for the kept reply's state but not for it and the history before it as well: the reply
        // stays parked (and in the file), the history is left out, rather than the history pushing the reply out.
        let path = write_tiny_mtp_gguf("pc_evict", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let dir = std::env::temp_dir().join(format!("strata_pc_evict_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("evict.stratapc");
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.short = 1;
        gm.cache_ram = 8 << 20;
        gm.load_prompt_cache(&file).unwrap();
        gm.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
        gm.prefill(&[5]).unwrap();
        gm.save_reply_state(0).unwrap();
        (gm.saved_ids, gm.saved_owner, gm.reply_kept) = (vec![1, 2, 3, 4, 5], gm.owner, true);
        let reply = gm.snapshot_saved(usize::MAX).unwrap().unwrap();
        let stash = gm.stash_parked(&reply).unwrap().unwrap();
        gm.cache_ram = reply.bytes() + stash.bytes() - 1;
        gm.sync_saved_to_prompt_cache().unwrap();
        assert!(gm.parked.iter().any(|p| p.ids == [1, 2, 3, 4, 5]), "the kept reply's state must stay parked");
        let mut gm2 = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm2.short = 1;
        gm2.cache_ram = 8 << 20;
        gm2.load_prompt_cache(&file).unwrap();
        let (_, reused) = gm2.prefill_cached(&[1, 2, 3, 4, 5, 6, 7], 0, 6).unwrap();
        assert_eq!(reused, 5, "a turn that keeps the reply continues its state after a restart");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prompt_cache_failed_validation_does_not_bind_or_overwrite_existing_file() {
        let path_a = write_tiny_mtp_gguf("pc_nobind_a", 2);
        let path_b = write_tiny_mtp_gguf("pc_nobind_b", 0);
        let gg_a = Gguf::open(&path_a.0).unwrap();
        let gg_b = Gguf::open(&path_b.0).unwrap();
        let m_a = Model::load(&gg_a).unwrap();
        let m_b = Model::load(&gg_b).unwrap();

        let dir = std::env::temp_dir().join(format!("strata_pc_nobind_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Unrelated non-STRATAPC file must not be bound or overwritten.
        let unrelated = dir.join("notes.txt");
        let sentinel = b"important user notes";
        std::fs::write(&unrelated, sentinel).unwrap();
        {
            let mut gm = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            assert!(gm.load_prompt_cache(&unrelated).is_err());
            assert!(gm.prompt_cache_path.is_none(), "non-STRATAPC load error must not bind prompt_cache_path");
            gm.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            gm.sync_saved_to_prompt_cache().unwrap();
            assert_eq!(std::fs::read(&unrelated).unwrap(), sentinel);
        }

        // 2. Truncated/corrupt STRATAPC file must not be bound or overwritten.
        let corrupt = dir.join("corrupt.stratapc");
        let corrupt_bytes = b"STRATAPC\x01\x00\x00\x00";
        std::fs::write(&corrupt, corrupt_bytes).unwrap();
        {
            let mut gm = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            assert!(gm.load_prompt_cache(&corrupt).is_err());
            assert!(gm.prompt_cache_path.is_none(), "corrupt file load error must not bind prompt_cache_path");
            gm.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            gm.sync_saved_to_prompt_cache().unwrap();
            assert_eq!(std::fs::read(&corrupt).unwrap(), corrupt_bytes);
        }

        // 3. Incompatible fingerprint (Model B loading Model A's file) must not bind or clobber Model A's cache.
        let shared = dir.join("shared.stratapc");
        {
            let mut gm_a = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm_a.short = 1;
            gm_a.cache_ram = 8 << 20;
            gm_a.load_prompt_cache(&shared).unwrap();
            gm_a.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            assert!(shared.exists());
        }
        let saved_a = std::fs::read(&shared).unwrap();
        {
            let mut gm_b = GpuModel::load(&m_b, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm_b.short = 1;
            gm_b.cache_ram = 8 << 20;
            assert!(gm_b.load_prompt_cache(&shared).is_err());
            assert!(gm_b.prompt_cache_path.is_none(), "fingerprint mismatch must not bind prompt_cache_path");
            gm_b.prefill_cached(&[7, 8, 9, 10], 0, 3).unwrap();
            gm_b.sync_saved_to_prompt_cache().unwrap();
            assert_eq!(std::fs::read(&shared).unwrap(), saved_a, "rejected cache file must remain intact");
        }
        // 4. Nor by Model A without drafts or with another context, and the error names them.
        for (ctx, drafts, named) in [(32, 0, "drafts on/off"), (64, 2, "--ctx")] {
            let mut gm_a = GpuModel::load(&m_a, StubBackend::new(), ctx, 4, 0, drafts).unwrap();
            let e = gm_a.load_prompt_cache(&shared).unwrap_err().to_string();
            assert!(e.contains(named), "{e}");
        }
        // Model A can still reload its intact cache after Model B refused it.
        {
            let mut gm_a = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm_a.short = 1;
            gm_a.cache_ram = 8 << 20;
            gm_a.load_prompt_cache(&shared).unwrap();
            let (_, reused) = gm_a.prefill_cached(&[1, 2, 3, 5], 0, 3).unwrap();
            assert_eq!(reused, 3);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "cvec")]
    fn stub_cvec_host(n_layer: usize, n_embd: usize, val: f32, default_on: bool) -> crate::cvec::CvecHost {
        let mut dir = vec![0.0f32; n_layer * n_embd];
        let mut s = vec![0.0f32; n_layer];
        let mut steered = vec![false; n_layer];
        if n_layer > 1 {
            dir[n_embd] = val;
            s[1] = 1.0;
            steered[1] = true;
        }
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (crate::cvec::CvecMode::Add as i32).hash(&mut h);
        1usize.hash(&mut h);
        (n_layer - 1).hash(&mut h);
        for &v in &dir { v.to_bits().hash(&mut h); }
        for &v in &s { v.to_bits().hash(&mut h); }
        crate::cvec::CvecHost {
            dir,
            s,
            steered,
            mode: crate::cvec::CvecMode::Add,
            first: 1,
            last: n_layer - 1,
            n_embd,
            default_on,
            digest: h.finish().max(1),
            summary: "add:1-1 (1 steered)".to_string(),
        }
    }

    #[cfg(feature = "cvec")]
    #[test]
    fn cvec_cache_isolation_and_prompt_cache_survives_toggle() {
        let path = write_tiny_mtp_gguf("cvec_pc", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let dir = std::env::temp_dir().join(format!("strata_cvec_pc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("cvec.stratapc");

        let host_on = stub_cvec_host(2, 64, 1.0, true);
        let host_off = stub_cvec_host(2, 64, 1.0, false);
        let host_other = stub_cvec_host(2, 64, 2.0, true);


        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.set_cvec(&host_on).unwrap();
            gm.load_prompt_cache(&file).unwrap();

            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            assert_eq!(reused, 0);
            gm.sync_saved_to_prompt_cache().unwrap();

            gm.set_cvec_enabled(false).unwrap();
            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 5], 0, 3).unwrap();
            assert_eq!(reused, 0, "cvec=false must not reuse cvec=true state");
            gm.sync_saved_to_prompt_cache().unwrap();

            gm.set_cvec_enabled(true).unwrap();
            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 6], 0, 3).unwrap();
            assert_eq!(reused, 3, "parked cvec=true state must be preserved");
            gm.sync_saved_to_prompt_cache().unwrap();
        }

        // Reload with same vector (different default_on) — fingerprint must still match and both states survive.
        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.set_cvec(&host_off).unwrap();
            gm.load_prompt_cache(&file).unwrap();

            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 7], 0, 3).unwrap();
            assert_eq!(reused, 3, "persisted cvec=false state must reload");

            gm.set_cvec_enabled(true).unwrap();
            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 8], 0, 3).unwrap();
            assert_eq!(reused, 3, "persisted cvec=true state must reload");
        }

        // Different control vector digest must fail fingerprint check.
        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.set_cvec(&host_other).unwrap();
            assert!(gm.load_prompt_cache(&file).is_err(), "different cvec digest must fail fingerprint check");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "cvec")]
    #[test]
    fn cvec_save_slot_and_restore_slot_preserve_saved_and_sys_cvec() {
        let path = write_tiny_mtp_gguf("cvec_slot", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let dir = std::env::temp_dir().join(format!("strata_cvec_slot_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("slot0.stratapc");

        let host_on = stub_cvec_host(2, 64, 1.0, true);
        let host_off = stub_cvec_host(2, 64, 1.0, false);

        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.set_cvec(&host_on).unwrap();

            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 4, 5], 2, 4).unwrap();
            assert_eq!(reused, 0);
            // Toggle off before save_slot to ensure current cv.enabled doesn't corrupt saved_cvec / sys_cvec metadata.
            gm.set_cvec_enabled(false).unwrap();
            gm.save_slot(0, &file).unwrap();
        }

        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.set_cvec(&host_off).unwrap();
            gm.restore_slot(0, &file, 0).unwrap();

            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 4, 6], 0, 4).unwrap();
            assert_eq!(reused, 0, "cvec=false must not reuse restored cvec=true slot or stash");

            gm.restore_slot(0, &file, 0).unwrap();
            gm.set_cvec_enabled(true).unwrap();
            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 4, 6], 0, 4).unwrap();
            assert_eq!(reused, 4, "cvec=true must reuse restored saved state");

            let (_, reused) = gm.prefill_cached(&[1, 2, 9, 10], 0, 3).unwrap();
            assert_eq!(reused, 2, "cvec=true must reuse restored sys stash");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "cvec")]
    #[test]
    fn cvec_same_prompt_toggle_isolates_cache() {
        let path = write_tiny_mtp_gguf("cvec_same", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let host_on = stub_cvec_host(2, 64, 1.0, true);
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.short = 1;
        gm.cache_ram = 8 << 20;
        gm.set_cvec(&host_on).unwrap();

        let prompt = [1u32, 2, 3, 4];
        let (_, reused) = gm.prefill_cached(&prompt, 2, 3).unwrap();
        assert_eq!(reused, 0);

        gm.set_cvec_enabled(false).unwrap();
        let (_, reused) = gm.prefill_cached(&prompt, 2, 3).unwrap();
        assert_eq!(reused, 0, "cvec=false must not reuse cvec=true state for the same prompt");

        let (_, reused) = gm.prefill_cached(&prompt, 2, 3).unwrap();
        assert_eq!(reused, 3, "repeated cvec=false same prompt should reuse its cached prefix");

        gm.set_cvec_enabled(true).unwrap();
        let (_, reused) = gm.prefill_cached(&prompt, 2, 3).unwrap();
        assert_eq!(reused, 3, "toggling back to cvec=true should reuse parked cvec=true state");

        gm.set_cvec_enabled(false).unwrap();
        let (_, reused) = gm.prefill_cached(&prompt, 2, 3).unwrap();
        assert_eq!(reused, 3, "toggling back to cvec=false should reuse parked cvec=false state");
    }



    #[test]
    fn prompt_cache_distinguishes_same_shape_adapter_weights() {
        let path = write_tiny_mtp_gguf("pc_lora", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let fingerprint = |a: f32, b: f32| {
            let mut m = Model::load(&gg).unwrap();
            let entry = crate::model::LoraEntry {
                rank: 1, in_dim: 64, out_dim: 64, n_expert: 1,
                a: vec![vec![a; 64]], b: vec![vec![b; 64]],
            };
            m.loras.push(crate::model::Lora {
                scale: 1.0, alpha: 1.0, entries: [("blk.0.attn_q.weight".into(), entry)].into(),
            });
            let gm = GpuModel::load(&m, StubBackend::new(), 32, 4, 0, 0).unwrap();
            gm.prompt_cache_fingerprint()
        };
        let fp = fingerprint(1.0, 1.0);
        assert_eq!(fp, fingerprint(1.0, 1.0));
        assert_ne!(fp, fingerprint(2.0, 1.0));
        assert_ne!(fp, fingerprint(1.0, 2.0));
    }

    /// K/V format collision: two models with the same row widths but different K/V mode identifiers must have
    /// different fingerprints. A width match alone is not format compatibility.
    #[test]
    fn prompt_cache_kv_format_collision_is_rejected() {
        let path = write_tiny_mtp_gguf("pc_kv_collide", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let mut gm = GpuModel::load(&m, StubBackend::new(), 32, 4, 0, 2).unwrap();
        let fp_default = gm.prompt_cache_fingerprint();
        // Simulate a different K/V mode (e.g. q4 vs turbo4) by changing kv_kind directly.
        gm.kv_kind = ("q4".to_string(), "turbo4".to_string());
        let fp_changed = gm.prompt_cache_fingerprint();
        assert_ne!(fp_default, fp_changed, "K/V mode change must alter the fingerprint");
    }

    /// sys flag preservation: a parked state with sys=true must survive save/load round-trip.
    #[test]
    fn prompt_cache_sys_flag_survives_save_load() {
        let path = write_tiny_mtp_gguf("pc_sys_flag", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let dir = std::env::temp_dir().join(format!("strata_pc_sys_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("sys.stratapc");
        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.load_prompt_cache(&file).unwrap();
            gm.prefill(&[1, 2, 3]).unwrap();
            gm.save_state().unwrap();
            // save_state clears saved_ids; set it so snapshot_saved can capture the state.
            gm.saved_ids = vec![1, 2, 3];
            let mut pk = gm.snapshot_saved(usize::MAX).unwrap().unwrap();
            pk.sys = true;
            gm.insert_snapshot(pk).unwrap();
            assert!(gm.parked.iter().any(|p| p.sys), "sys flag must be set before save");
            gm.save_prompt_cache().unwrap();
        }
        {
            let mut gm2 = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm2.short = 1;
            gm2.cache_ram = 8 << 20;
            gm2.load_prompt_cache(&file).unwrap();
            assert!(gm2.parked.iter().any(|p| p.sys), "sys flag must survive save/load round-trip");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// v1 format rejection: a v1 cache file must be rejected with a clear error and left untouched.
    #[test]
    fn prompt_cache_old_files_are_rejected_without_overwriting() {
        let path = write_tiny_mtp_gguf("pc_v1_reject", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let dir = std::env::temp_dir().join(format!("strata_pc_v1_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("v1.stratapc");
        for ver in [1u32, 2] {
            let bytes: Vec<u8> = b"STRATAPC".iter().copied().chain(ver.to_le_bytes()).collect();
            std::fs::write(&file, &bytes).unwrap();
            let mut gm = GpuModel::load(&m, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm.cache_ram = 8 << 20;
            let err = gm.load_prompt_cache(&file).unwrap_err().to_string();
            assert!(err.contains(&format!("version {ver}")), "{err}");
            assert!(gm.prompt_cache_path.is_none());
            assert_eq!(std::fs::read(&file).unwrap(), bytes);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unpark_failure_atomic_before_during_and_restore() {
        let path = write_tiny_mtp_gguf("pc_unpark_atomic", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let ids: Vec<u32> = (10..30).collect();

        // 1. Failure BEFORE transfer (parked index missing): checkpoints stay intact.
        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 2, 0, 0).unwrap();
            gm.checkpoints = vec![fake_checkpoint(&ids, 8, 64)];
            assert!(gm.unpark_with_parts(0, vec![]).is_err());
            assert_eq!(gm.checkpoints.len(), 1, "checkpoints must survive pre-transfer validation failure");
        }

        // 2. Failure DURING transfer (htod): entry is kept & unpinned, checkpoints stay intact, saved metadata invalidated.
        {
            let htod_fault = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let dtod_fault = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let mut gm = GpuModel::load(&m, StubBackend::with_faults(htod_fault.clone(), dtod_fault), 64, 2, 0, 0).unwrap();
            gm.cache_ram = 8 << 20;
            gm.save_state().unwrap();
            let slot_lens = gm.slot_lens();
            let kv_lens: Vec<usize> = gm.kv_bufs().iter().map(|(b, r)| b.len() / r * 4).collect();
            let snap = crate::prompt_cache::Snapshot {
                ids: vec![1, 2, 3, 4], owner: 0, sys: false, cvec: false,
                parts: vec![crate::prompt_cache::PartSnap {
                    ple_prev: [0, 0],
                    slot: slot_lens.iter().map(|&n| vec![1u8; n]).collect(),
                    kv: kv_lens.iter().map(|&n| vec![2u8; n]).collect(),
                }],
            };
            gm.insert_snapshot(snap.clone()).unwrap();
            gm.checkpoints = vec![fake_checkpoint(&ids, 8, 64)];
            htod_fault.store(1, Ordering::Relaxed);
            assert!(gm.unpark_with_parts(0, snap.parts).is_err());
            assert_eq!(gm.checkpoints.len(), 1, "checkpoints must survive mid-transfer failure");
            assert_eq!(gm.parked.len(), 1, "target entry must remain parked on failure");
            assert!(!gm.parked.is_pinned(0), "target entry must be unpinned on failure");
            assert_eq!(gm.saved_pos, 0, "saved_pos must be invalidated after partial transfer");
            assert!(gm.saved_ids.is_empty(), "saved_ids must be invalidated after partial transfer");
        }

        // 3. Failure DURING restore_state (dtod): entry is kept & unpinned, checkpoints stay intact, saved metadata invalidated.
        {
            let htod_fault = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let dtod_fault = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let mut gm = GpuModel::load(&m, StubBackend::with_faults(htod_fault, dtod_fault.clone()), 64, 2, 0, 2).unwrap();
            assert!(gm.mtp.is_some(), "tiny MTP model with k=2 must have mtp buffer for restore_state dtod");
            gm.cache_ram = 8 << 20;
            gm.save_state().unwrap();
            let slot_lens = gm.slot_lens();
            let kv_lens: Vec<usize> = gm.kv_bufs().iter().map(|(b, r)| b.len() / r * 4).collect();
            let snap = crate::prompt_cache::Snapshot {
                ids: vec![1, 2, 3, 4], owner: 0, sys: false, cvec: false,
                parts: vec![crate::prompt_cache::PartSnap {
                    ple_prev: [0, 0],
                    slot: slot_lens.iter().map(|&n| vec![1u8; n]).collect(),
                    kv: kv_lens.iter().map(|&n| vec![2u8; n]).collect(),
                }],
            };
            gm.insert_snapshot(snap.clone()).unwrap();
            gm.checkpoints = vec![fake_checkpoint(&ids, 8, 64)];
            // 1st dtod is save_state() (because saved is empty on pure-attn model); 2nd dtod is restore_state().
            dtod_fault.store(2, Ordering::Relaxed);
            assert!(gm.unpark_with_parts(0, snap.parts).is_err());
            assert_eq!(gm.checkpoints.len(), 1, "checkpoints must survive restore failure");
            assert_eq!(gm.parked.len(), 1, "target entry must remain parked on restore failure");
            assert!(!gm.parked.is_pinned(0), "target entry must be unpinned on restore failure");
            assert_eq!(gm.saved_pos, 0, "saved_pos must be invalidated after restore failure");
            assert!(gm.saved_ids.is_empty(), "saved_ids must be invalidated after restore failure");
        }
    }
}
