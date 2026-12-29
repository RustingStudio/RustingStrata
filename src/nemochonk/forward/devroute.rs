//! A decode step on the device route (`STRATA_NEMO_DEVROUTE=1`, `route.rs`): the whole token, or a token and its MTP draft,
//! is queued at once. The router's choice, the experts in VRAM and their sums stay on the card, a worker thread runs the
//! other experts, and the host reads the step's results at its end. After papillon's `forward_dev`.
use super::*;
use super::super::dev::CARD_ATTN;
use super::super::route::{DevRoute, Finish};
use crate::backend::Buf;
use crate::deepseek::mat::dev::{self, Dev, STAGED};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static LAYERS: AtomicU64 = AtomicU64::new(0);
static CPU: AtomicU64 = AtomicU64::new(0);
static ALL: AtomicU64 = AtomicU64::new(0);
static STALLS: AtomicU64 = AtomicU64::new(0);
static DRAFTS: AtomicU64 = AtomicU64::new(0);
/// The MoE layers that ran on the device route so far in this process.
pub fn devroute_layers() -> u64 { LAYERS.load(Relaxed) }
/// The picks of the device route's steps so far in this process: (run by the CPU worker, all).
pub fn devroute_picks() -> (u64, u64) { (CPU.load(Relaxed), ALL.load(Relaxed)) }
/// The expert matrices copied for the route's admission so far in this process: (beside a step, between two steps).
pub fn devroute_copies() -> (u64, u64) { (super::super::route::COPIES[0].load(Relaxed), super::super::route::COPIES[1].load(Relaxed)) }
/// The MTP head's guesses that came from the device route so far in this process.
pub fn devroute_drafts() -> u64 { DRAFTS.load(Relaxed) }
/// The steps of the device route that ran again on the split path so far in this process.
pub fn devroute_stalls() -> u64 { STALLS.load(Relaxed) }

/// For tests: the experts chosen per (position, layer), sorted, on the route and by the host, while `trace_picks` is on.
static PICKS: std::sync::Mutex<std::collections::BTreeMap<(usize, usize), Vec<usize>>> = std::sync::Mutex::new(std::collections::BTreeMap::new());
static TRACE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[doc(hidden)]
pub fn trace_picks(on: bool) { TRACE.store(on, Relaxed); }
/// The picks of the token at `pos`, layer by layer, by the last run over it.
#[doc(hidden)]
pub fn picks_at(pos: usize) -> Vec<Vec<usize>> { PICKS.lock().unwrap().range((pos, 0)..(pos + 1, 0)).map(|x| x.1.clone()).collect() }
/// Notes the picks of layer `il` for the token at `pos` if a test asked for them.
pub(super) fn note_picks(pos: usize, il: usize, ids: impl Iterator<Item = usize>) {
    if !TRACE.load(Relaxed) { return; }
    let mut ids: Vec<usize> = ids.collect();
    ids.sort_unstable();
    PICKS.lock().unwrap().insert((pos, il), ids);
}

/// Whether a step past the indexer's `top_k` keys can stay on the route.
#[doc(hidden)]
pub fn devroute_long() -> bool { CARD_ATTN }

/// The steps whose worker did not answer after which a model stays on the split path.
const MOST_STALLS: u32 = 3;

/// The device route of a model, built by the first step that can take it.
#[derive(Default)]
pub(super) struct Route {
    run: Option<DevRoute>,
    /// Per recurrent layer, room for its state before the step (`Dev::nemo_gdp_keep`).
    keep: Vec<Option<(Buf, Buf)>>,
    /// The last step ran here: the expert cache belongs to the route's admission until `route_rest`.
    pub(super) live: bool,
    stalls: u32,
    /// The card had no room for the tables, or the experts' shapes have no kernels.
    refused: bool,
}

impl Route {
    pub(super) fn built(&self) -> bool { self.run.is_some() }
}

impl NemoModel<'_> {
    /// Whether a step of `nt` tokens takes the device route, which is built here if need be; `long`: it attends past `CTX`
    /// keys. The backend has the kernels, the experts are MXFP4 and every matrix outside them is in VRAM.
    pub(super) fn route_ready(&mut self, nt: usize, long: bool) -> bool {
        if std::env::var_os("STRATA_NEMO_DEVROUTE").is_none() || self.route.refused || self.route.stalls >= MOST_STALLS { return false; }
        let cfg = &self.cfg;
        if self.dumping() || self.force_host || !self.chk.is_empty() || !self.chk_mid.is_empty() || !cfg.weights_norm { return false; }
        if long && !(CARD_ATTN && self.gpu_attention()) { return false; }
        let (Some(nd), Some(dv)) = (&self.ndev, dev::get()) else { return false };
        let d = dv.lock().unwrap();
        if d.parts.len() != 1 || !d.parts[0].be.nemo_dev_route_ok() { return false; }
        let card = |ms: &[&Mat]| ms.iter().all(|m| d.part_of(m) == Some(0) && m.gpu != Some(STAGED));
        let all = self.layers.iter().zip(&nd.layers).all(|(l, dl)| {
            (match &l.mixer {
                Mixer::Attn { idx_q, idx_w, .. } => !long || card(&[idx_q, idx_w]),
                Mixer::Gdp { .. } => true,
            }) && match (&l.ffn, &dl.ffn) {
                (Some((_, _, Ffn::Moe { gate_inp, lat_down, lat_up, up_sh, down_sh, .. })), Some(f)) =>
                    f.bias.is_some() && f.rnorm.is_some() && card(&[gate_inp, lat_down, lat_up]) && nd.ffn_fits(&d, up_sh, down_sh, nt),
                (Some((_, _, Ffn::Dense { up, down })), Some(_)) => nd.ffn_fits(&d, up, down, nt),
                _ => true,
            }
        });
        if !all { return false; }
        if self.route.run.is_none() {
            fn experts<'a>(il: usize, l: &Layer<'a>) -> Option<(usize, Mat<'a>, Mat<'a>)> {
                match &l.ffn { Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) => Some((il, *up_exps, *down_exps)), _ => None }
            }
            let mut moe: Vec<(usize, Mat, Mat)> = self.layers.iter().enumerate().filter_map(|(il, l)| experts(il, l)).collect();
            // The MTP head is the layer after the last (`draft_route`); one with experts of other shapes stays off the route.
            if let Some(x) = self.mtp.as_ref().and_then(|h| experts(cfg.n_layer, &h.layer)) {
                moe.push(x);
                if !DevRoute::can(cfg, &moe) { moe.pop(); }
            }
            let keep: Option<Vec<_>> = self.gdev.iter().map(|g| match g { Some(g) => d.nemo_gdp_room(g).map(Some), None => Some(None) }).collect();
            // The worker reads the experts by address: `route_drop` ends it before the model's file and homes go.
            match keep.and_then(|k| Some((DevRoute::new(cfg, &moe, &d)?, k))) {
                Some((rt, k)) => (self.route.run, self.route.keep) = (Some(rt), k),
                None => {
                    self.route.refused = true;
                    crate::say!("note: nemochonk: STRATA_NEMO_DEVROUTE needs MXFP4 experts and room for its tables on the card; the host chooses the experts");
                    return false;
                }
            }
        }
        true
    }

    /// The route's planned expert copies are done and its tables written: before anything else moves slots or reads them.
    pub(super) fn route_settle(&mut self) {
        let Some(rt) = &mut self.route.run else { return };
        // After a panic elsewhere the lock is poisoned: `Drop` still comes through here.
        let Some(dv) = dev::opened() else { return };
        let mut d = dv.lock().unwrap_or_else(|e| e.into_inner());
        if rt.flush_pending(&mut d).is_none() && !std::thread::panicking() { panic!("nemochonk: settle the planned expert copies"); }
    }

    /// Another path takes over the expert cache.
    pub(super) fn route_rest(&mut self) {
        self.route_settle();
        self.route.live = false;
    }

    /// End the route and its worker.
    pub(super) fn route_drop(&mut self) {
        self.route_rest();
        self.route.run = None;
        self.route.keep.clear();
    }

    /// For tests: the route's CPU worker is gone, as after a crash (`abort`: one that its panic handler noticed).
    #[doc(hidden)]
    pub fn end_route_worker(&mut self, abort: bool) -> bool { self.route.run.as_mut().map(|r| r.end_worker(abort)).is_some() }

    /// For tests: the experts the route's tables name, each found at its address on the card (`DevRoute::check`).
    #[doc(hidden)]
    pub fn check_route(&self) -> Result<usize> {
        let Some(rt) = &self.route.run else { return Ok(0) };
        rt.check(&dev::get().context("no device")?.lock().unwrap())
    }

    /// The step after `route_ready`. None when the CPU worker did not answer in time: the model is as before the step, its
    /// route is gone, and the caller runs the tokens another way.
    pub(super) fn forward_route(&mut self, toks: &[u32], want: bool, p0: usize, long: bool, t0: std::time::Instant) -> Result<Option<Vec<f32>>> {
        let (cfg, nt) = (self.cfg.clone(), toks.len());
        let (h, dk, dv, r) = (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let mut rt = self.route.run.take().expect("nemochonk: device route");
        let nd = self.ndev.take().expect("nemochonk: device streams");
        let from = if !want { nt } else if self.all_logits { 0 } else { nt - 1 };
        // An MTP head reads the normed trunk row of every token.
        let rows = if self.mtp.is_some() { nt } else { 0 };
        let fin = (|| -> Result<Finish> {
            let mut d = dev::get().context("no device")?.lock().unwrap();
            rt.sync_tables(&d).context("nemochonk: expert tables")?;
            let seq = rt.begin_step(&d);
            for (t, &tok) in toks.iter().enumerate() {
                let mut emb = vec![0f32; cfg.n_embd];
                self.tok_embd.row_into(tok as usize, &mut emb);
                nd.embed(&d, t, &emb).context("nemochonk: embed")?;
            }
            for (g, k) in self.gdev.iter().zip(&self.route.keep) {
                if let (Some(g), Some(k)) = (g, k) { d.nemo_gdp_keep(g, k, false).context("nemochonk: keep a recurrent state")?; }
            }
            for il in 0..cfg.n_layer { self.route_layer(&mut d, &mut rt, &nd, il, p0, nt, long, seq, (h, dk, dv, r)).with_context(|| format!("nemochonk: layer {il} on the card"))?; }
            if rows > 0 || from < nt { nd.head_queue(&d, &self.out_w, nt, from, cfg.eps).context("nemochonk: head")?; }
            rt.finish(&d, seq, &nd.logits, nt - from, self.out_w.rows, &nd.cur, rows, cfg.n_embd)
        })();
        (self.ndev, self.route.run) = (Some(nd), Some(rt));
        // A device error leaves the recurrent state in the middle of a step, as on the other paths of the card.
        let (logits, hs) = match fin.expect("nemochonk: decode step on the card") {
            Finish::Done(y, hs) => (y, hs),
            Finish::Stalled => { self.route_undo(p0); return Ok(None); }
        };
        let t_step = t0.elapsed();
        self.rows = hs;
        if long { (self.kv_card, self.card_rows) = (true, p0 + nt); } else { self.dev_rows = p0 + nt; }
        self.route.live = true;
        let rt = self.route.run.as_mut().unwrap();
        for il in 0..if TRACE.load(Relaxed) { cfg.n_layer } else { 0 } {
            if let Some(m) = rt.layer_of(il) { for t in 0..nt { note_picks(p0 + t, il, rt.picks(m, t).into_iter()); } }
        }
        if !self.fixed && std::env::var_os("STRATA_NEMO_NOADMIT").is_none() {
            let (cpu, all, admitted) = rt.admit_after_token(&mut dev::get().unwrap().lock().unwrap());
            HITS[0].fetch_add(all.saturating_sub(cpu), Relaxed);
            HITS[1].fetch_add(all, Relaxed);
            ADMITS.fetch_add(admitted as u64, Relaxed);
            CPU.fetch_add(cpu, Relaxed);
            ALL.fetch_add(all, Relaxed);
        } else {
            let (cpu, all) = rt.count_picks();
            CPU.fetch_add(cpu, Relaxed);
            ALL.fetch_add(all, Relaxed);
        }
        rt.end_step();
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            eprintln!("PROF {nt} at {p0}: {:.1} ms (admission {:.2}), {} GPU round trips [device route], experts in VRAM {} of {}, admitted {}, CPU worker {:.1} ms so far",
                t0.elapsed().as_secs_f64() * 1e3, (t0.elapsed() - t_step).as_secs_f64() * 1e3, crate::deepseek::mat::TRIPS.swap(0, Relaxed),
                HITS[0].swap(0, Relaxed), HITS[1].swap(0, Relaxed), ADMITS.swap(0, Relaxed), rt.busy_ns() as f64 / 1e6);
        }
        Ok(Some(logits))
    }

    /// The head's guess at the token after `next` with its probability, its pending rows (`Head::hs`) in one step on the device
    /// route: the join and projection, the attention over the head's cache rows on the card and, for the last row, whose
    /// guess it is, the experts and the output. The rows before it only leave their cache rows. After papillon's
    /// `draft_card`. None when the head stays on the host path (`head_run`), which finds its state as it was.
    /// `STRATA_NEMO_MTP_HOST=1` keeps it there.
    pub(super) fn draft_route(&mut self, next: u32) -> Option<(u32, f32)> {
        let t0 = std::time::Instant::now();
        let (rows, done) = self.mtp.as_ref().map(|h| (h.hs.len(), h.done))?;
        if rows == 0 || rows > super::super::dev::ROWS || std::env::var_os("STRATA_NEMO_MTP_HOST").is_some() || std::env::var_os("STRATA_NEMO_DEVROUTE").is_none() { return None; }
        self.open_gdev();
        self.ndev.as_ref()?.head.as_ref()?;
        self.lend_end();
        // The head's attention runs over the prompt path's caches at any length.
        if !self.route_ready(rows, true) { return None; }
        let il = self.cfg.n_layer;
        let m = self.route.run.as_ref()?.layer_of(il)?;
        self.ensure_rows(self.layer_rows(il, done + rows).to_vec(), done + rows, rows).ok()?;
        let cfg = self.cfg.clone();
        let mut rt = self.route.run.take()?;
        let nd = self.ndev.take();
        let mut t = [0f64; 2];
        let got = (|| -> Option<Option<Vec<f32>>> {
            let nd = nd.as_ref()?;
            let mt = self.mtp.as_ref()?;
            let (Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, .. }, Some((_, _, Ffn::Moe { gate_inp, lat_down, lat_up, up_sh, down_sh, .. }))) = (&mt.layer.mixer, &mt.layer.ffn) else { return None };
            let mut d = dev::get()?.lock().unwrap();
            let card = |ms: &[&Mat]| ms.iter().all(|m| d.part_of(m) == Some(0) && m.gpu != Some(STAGED));
            if !card(&[&mt.eh_proj, q, k, v, o, idx_k, idx_q, idx_w, gate_inp, lat_down, lat_up, &self.out_w]) || !nd.ffn_fits(&d, up_sh, down_sh, 1) { return None; }
            // The token of row q is the one at position q + 1.
            let embs: Vec<Vec<f32>> = (0..rows).map(|i| {
                let mut e = vec![0f32; cfg.n_embd];
                self.tok_embd.row_into(self.toks.get(done + i + 1).copied().unwrap_or(next) as usize, &mut e);
                e
            }).collect();
            t[0] = t0.elapsed().as_secs_f64() * 1e3;
            rt.sync_tables(&d)?;
            let seq = rt.begin_step(&d);
            rt.set_rows(m, 1);
            nd.draft_in(&d, &mt.eh_proj, &embs, &mt.hs, cfg.eps)?;
            nd.draft_route_read(&d, il, rows - 1, cfg.eps)?;
            let (xr, xs) = nd.route_at();
            rt.route_gemvs_rows(&d, gate_inp, lat_down, xr, xs, 1)?;
            rt.lookup_rows(&d, m, 1, nd.layers[il].ffn.as_ref()?.bias.as_ref()?.addr(), cfg.weights_scale, seq)?;
            nd.mix_attn_card(&mut d, il, [q, k, v, o, idx_k, idx_q, idx_w], (self.card_key(il, 1), self.card_key(il, 0)), (&mt.kv.k, &mt.kv.v, &mt.kv.idx),
                cfg.norm_eps, self.attn_dims(), done, rows, cfg.eps)?;
            nd.draft_only(&d, rows - 1)?;
            nd.ffn_read(&d, il, 1, cfg.eps)?;
            nd.moe_shared(&d, up_sh, down_sh, 1)?;
            rt.experts_rows(&d, m, 1, RELU_CLAMP)?;
            rt.issue_pending(&d, m);
            rt.combine_rows(&d, nd.sums.addr(), m, 1, seq)?;
            nd.ffn_moe_tail_card_pre(&d, il, lat_up, 1, cfg.eps)?;
            let picked = nd.draft_out(&d, &self.out_w, cfg.eps)?;
            t[1] = t0.elapsed().as_secs_f64() * 1e3;
            Some(rt.finish_draft(&d, seq, picked.then_some(&nd.head.as_ref()?.pick), &nd.logits, self.out_w.rows).expect("nemochonk: draft on the card"))
        })();
        (self.ndev, self.route.run) = (nd, Some(rt));
        let y = match got {
            Some(Some(y)) => y,
            Some(None) => { self.draft_stalled(done); return None; }
            None => {
                // The rows a refused step wrote do not count.
                crate::deepseek::mat::rows_cut(&self.layer_rows(il, 0).map(|r| r.0), done);
                self.route.run.as_mut()?.end_step();
                return None;
            }
        };
        let mt = self.mtp.as_mut()?;
        mt.done += rows;
        mt.hs.clear();
        LAYERS.fetch_add(1, Relaxed);
        DRAFTS.fetch_add(1, Relaxed);
        let rt = self.route.run.as_mut()?;
        // Its experts stay out of the admission (`DevRoute::mtp_m`).
        let (cpu, all) = rt.count_picks();
        CPU.fetch_add(cpu, Relaxed);
        ALL.fetch_add(all, Relaxed);
        rt.end_step();
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            eprintln!("PROF draft of {rows} at {done}: {:.2} ms [device route] (ready {:.2}, queued {:.2}), experts in VRAM {} of {all}, CPU worker {:.1} ms so far", t0.elapsed().as_secs_f64() * 1e3, t[0], t[1], all - cpu.min(all), rt.busy_ns() as f64 / 1e6);
        }
        Some(if y.len() == 2 { (y[0].to_bits(), y[1]) } else { super::mtp::sure(&y) })
    }

    /// A draft whose combine gave up on the CPU worker: its rows do not count and the route ends with its worker, as in
    /// `route_undo`. The trunk was not touched.
    fn draft_stalled(&mut self, done: usize) {
        STALLS.fetch_add(1, Relaxed);
        self.route.stalls += 1;
        crate::say!("warning: nemochonk: the CPU expert worker did not answer the card in time, the draft runs again with the experts chosen by the host");
        crate::deepseek::mat::rows_cut(&self.layer_rows(self.cfg.n_layer, 0).map(|r| r.0), done);
        self.route_drop();
    }

    /// Layer `il` of a route step, queued: the router on the streams before the mixer, whose misses the worker computes
    /// while the card runs the mixer, then the FFN with the experts in VRAM.
    #[allow(clippy::too_many_arguments)]
    fn route_layer(&self, d: &mut Dev, rt: &mut DevRoute, nd: &super::super::dev::NemoDev, il: usize, p0: usize, nt: usize, long: bool, seq: u32, dims: (usize, usize, usize, usize)) -> Option<()> {
        let (cfg, l) = (&self.cfg, &self.layers[il]);
        if let Some((_, _, Ffn::Moe { gate_inp, lat_down, .. })) = &l.ffn {
            let m = rt.layer_of(il)?;
            rt.set_rows(m, nt);
            nd.route_read(d, il, nt, cfg.eps)?;
            let (xr, xs) = nd.route_at();
            rt.route_gemvs_rows(d, gate_inp, lat_down, xr, xs, nt)?;
            rt.lookup_rows(d, m, nt, nd.layers[il].ffn.as_ref()?.bias.as_ref()?.addr(), cfg.weights_scale, seq)?;
        }
        match &l.mixer {
            Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } =>
                nd.mix_gdp(d, il, self.gdev[il].as_ref()?, [q, k, v, alpha, beta, gate], o, nt, nt > 1, dims, cfg.eps, cfg.decay_min)?,
            Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, .. } if long => {
                let kv = &self.kv[il];
                nd.mix_attn_card(d, il, [q, k, v, o, idx_k, idx_q, idx_w], (self.card_key(il, 1), self.card_key(il, 0)), (&kv.k, &kv.v, &kv.idx),
                    cfg.norm_eps, self.attn_dims(), p0, nt, cfg.eps)?
            }
            Mixer::Attn { q, k, v, o, idx_k, .. } => nd.mix_attn(d, il, [q, k, v, o, idx_k], cfg.norm_eps, self.attn_dims(), p0, nt, cfg.eps)?,
        }
        match &l.ffn {
            None => {}
            Some((_, _, Ffn::Dense { up, down })) => nd.ffn_dense(d, il, up, down, nt, cfg.eps)?,
            Some((_, _, Ffn::Moe { lat_up, up_sh, down_sh, .. })) => {
                let m = rt.layer_of(il)?;
                nd.ffn_read(d, il, nt, cfg.eps)?;
                nd.moe_shared(d, up_sh, down_sh, nt)?;
                rt.experts_rows(d, m, nt, RELU_CLAMP)?;
                rt.issue_pending(d, m);
                rt.combine_rows(d, nd.sums.addr(), m, nt, seq)?;
                nd.ffn_moe_tail_card_pre(d, il, lat_up, nt, cfg.eps)?;
                LAYERS.fetch_add(1, Relaxed);
            }
        }
        Some(())
    }

    /// A step whose combine gave up on the CPU worker: the recurrent states and the caches go back to `p0` tokens, and the
    /// route ends with its worker. The next step builds a new one, until `MOST_STALLS`.
    fn route_undo(&mut self, p0: usize) {
        STALLS.fetch_add(1, Relaxed);
        self.route.stalls += 1;
        crate::say!("warning: nemochonk: the CPU expert worker did not answer the card in time, the token runs again with the experts chosen by the host{}",
            if self.route.stalls >= MOST_STALLS { ", as do all after it" } else { "" });
        self.route_settle();
        {
            let d = dev::get().unwrap().lock().unwrap();
            for (g, k) in self.gdev.iter().zip(&self.route.keep) {
                if let (Some(g), Some(k)) = (g, k) { d.nemo_gdp_keep(g, k, true).expect("nemochonk: restore a recurrent state"); }
            }
        }
        // The rows the step wrote past `p0` do not count; `dev_rows` and `card_rows` still say so.
        crate::deepseek::mat::rows_cut(&self.card_keys(), p0);
        self.route_drop();
    }
}
