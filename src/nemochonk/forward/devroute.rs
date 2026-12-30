//! A decode step whose experts are chosen on the card (`route.rs`), in fast mode where the card can: no layer waits for the host. The
//! router's choice, the experts in VRAM and their sums stay on the card, a worker thread runs the other experts, and the host
//! reads the step's results at its end.
use super::*;
use super::super::dev::{NemoDev, together};
use super::super::route::DevRoute;
use crate::deepseek::mat::dev::{self, Beside, Dev, STAGED};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Host time of the device route's between-token admission and its worker's busy time.
static ADMIT_NS: AtomicU64 = AtomicU64::new(0);
static WORKER_NS: AtomicU64 = AtomicU64::new(0);
/// What ran on the device route in this process, for tests: MoE layers, the picks of its tokens and those of them on the CPU, steps
/// that went on from a combine that had given up waiting for the CPU, drafts and prompt rows of the MTP head.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Routed { pub layers: u64, pub picks: u64, pub on_cpu: u64, pub resumed: u64, pub head_drafts: u64, pub head_rows: u64 }
static ROUTED: std::sync::Mutex<Routed> = std::sync::Mutex::new(Routed { layers: 0, picks: 0, on_cpu: 0, resumed: 0, head_drafts: 0, head_rows: 0 });
#[doc(hidden)]
pub fn routed() -> Routed { *ROUTED.lock().unwrap_or_else(|e| e.into_inner()) }
pub(in crate::nemochonk) fn count(f: impl FnOnce(&mut Routed)) { f(&mut ROUTED.lock().unwrap_or_else(|e| e.into_inner())) }

impl NemoModel<'_> {
    /// Why decode tokens cannot choose their experts on the card with this model, card and settings; None: they can.
    pub(super) fn no_route(cfg: &NemoConfig, layers: &[Layer]) -> Option<&'static str> {
        let moe: Vec<_> = layers.iter().enumerate().filter_map(|(il, l)| match &l.ffn { Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) => Some((il, *up_exps, *down_exps)), _ => None }).collect();
        let d = dev::get().map(|d| d.lock().unwrap());
        let Some(d) = d.filter(|d| d.parts.first().is_some_and(|p| p.be.nemo_dev_route_ok())) else {
            return Some("the card needs Vulkan with 8-bit float cooperative matrices, conditional rendering and, on AMD, device-coherent memory, or HIP on gfx12");
        };
        if !cfg.weights_norm || !DevRoute::can(cfg, &moe) { return Some("the experts are not in MXFP4"); }
        let there = |m: &Mat| d.part_of(m) == Some(0) && m.gpu != Some(STAGED);
        let all = layers.iter().all(|l| (match &l.mixer {
            Mixer::Attn { q, k, v, o, idx_k, .. } => [q, k, v, o, idx_k].into_iter().all(there),
            Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } => [q, k, v, o, gate, alpha, beta].into_iter().all(there),
        }) && match &l.ffn { Some((_, _, Ffn::Moe { gate_inp, lat_down, lat_up, up_sh, down_sh, .. })) => [gate_inp, lat_down, lat_up, up_sh, down_sh].into_iter().all(there),
            Some((_, _, Ffn::Dense { up, down })) => there(up) && there(down), None => true });
        (!all).then_some("not all dense matrices of the model are in VRAM on the first GPU")
    }

    /// Whether a token and its draft run on the card together (`route.rs`).
    pub fn pairs_on_card(&self) -> bool { fast() && !self.route_off && !self.route_held }

    /// Whether the experts of the `nt` tokens to run can be chosen on the card (`route.rs`): fast mode, a
    /// normalized router with its bias there, at most 32 picks (`Backend::nemo_moe_route`), and every MoE layer's matrices but the experts in VRAM on the first GPU.
    pub(super) fn can_route(&self, nt: usize) -> bool {
        let Some(nd) = &self.ndev else { return false };
        if !fast() || self.route_off || self.route_held || nt * self.cfg.n_used > 32 || self.dumping() || !self.chk.is_empty() || !self.chk_mid.is_empty() { return false; }
        let Some(d) = dev::get().map(|d| d.lock().unwrap()) else { return false };
        self.layers.iter().enumerate().all(|(il, l)| match &l.ffn {
            Some((_, _, Ffn::Moe { gate_inp, lat_down, lat_up, up_sh, down_sh, .. })) => nd.router_bias(il).is_some()
                && [gate_inp, lat_down, lat_up, up_sh, down_sh].iter().all(|m| d.part_of(m) == Some(0) && m.gpu != Some(STAGED)),
            _ => true,
        })
    }

    /// Start a step of `nt` tokens whose experts are chosen on the card: the route is built at the first one and its tables
    /// follow the cache. Returns the step's number for the CPU worker; None: the tokens take the other way.
    pub(super) fn route_begin(&mut self, nt: usize) -> Option<u32> {
        let d = dev::get()?.lock().unwrap();
        if self.route.is_none() {
            // The MTP head's layer last, unless its experts are stored another way than the trunk's.
            let mut moe: Vec<(usize, Mat, Mat)> = self.layers.iter().chain(self.mtp.as_ref().map(|h| &h.layer)).enumerate()
                .filter_map(|(il, l)| match &l.ffn { Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) => Some((il, *up_exps, *down_exps)), _ => None }).collect();
            if self.mtp.is_some() && !DevRoute::can(&self.cfg, &moe) { moe.pop(); }
            self.route = DevRoute::new(&self.cfg, &moe, self.pin, &d);
            if self.route.is_none() {
                self.route_off = true;
                crate::say!("warning: nemochonk: no room for the buffers with which the card chooses a token's experts, the host chooses them");
            }
        }
        let rt = self.route.as_mut()?;
        rt.sync_tables(&d)?;
        Some(rt.begin_step(&d, nt))
    }

    /// End that step, whose work is done: the experts it missed enter the cache (`DevRoute::admit_after_token`).
    pub(super) fn route_end(&mut self) {
        let t = std::time::Instant::now();
        let mut d = dev::get().unwrap().lock().unwrap();
        let admits = self.admits();
        let rt = self.route.as_mut().unwrap();
        if admits {
            let (miss, picks, adm) = rt.admit_after_token(&mut d);
            HITS[0].fetch_add(picks.saturating_sub(miss), Relaxed);
            HITS[1].fetch_add(picks, Relaxed);
            ADMITS.fetch_add(adm as u64, Relaxed);
            count(|r| { r.on_cpu += miss; r.picks += picks; });
        } else { rt.flush_pending(&mut d).expect("nemochonk: settle pending expert admission"); }
        if rt.dead() {
            crate::say!("warning: nemochonk: the CPU expert worker stopped, from here on the host chooses the experts");
            // The copies just planned: their experts count as resident.
            rt.flush_pending(&mut d).expect("nemochonk: settle pending expert admission");
            (self.route, self.route_off) = (None, true);
            return;
        }
        ADMIT_NS.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        WORKER_NS.store(rt.busy_ns(), Relaxed);
    }

    /// For tests: tokens from here on do not (`held`) or do choose their experts on the card. Without it the host chooses them, and the
    /// same kernels run them.
    #[doc(hidden)]
    pub fn hold_route(&mut self, held: bool) { self.route_held = held; }

    /// For tests: the CPU worker is gone, as after a panic in it. False without one.
    #[doc(hidden)]
    pub fn end_route_worker(&mut self) -> bool { self.route.as_mut().map(|r| r.end_worker()).is_some() }

    /// Settle a pending device-route admission before a path that uses the expert cache outside the device route.
    pub(super) fn flush_route(&mut self) {
        if self.route.is_none() { return; }
        let Some(dv) = dev::get() else { return };
        let mut d = dv.lock().unwrap();
        self.route.as_mut().unwrap().flush_pending(&mut d).expect("nemochonk: settle pending expert admission");
    }

    /// A step of `toks` at `p0` whose experts are chosen on the card. `card`: past the indexer's `top_k` keys, with the attention
    /// over the card's caches. None, and nothing done, where the route could not be set up.
    pub(super) fn forward_route(&mut self, toks: &[u32], want: bool, p0: usize, card: bool, t0: std::time::Instant) -> Option<Vec<f32>> {
        let nt = toks.len();
        let seq = self.route_begin(nt)?;
        let cfg = &self.cfg;
        let nd = self.ndev.as_ref().unwrap();
        let mut d = dev::get().unwrap().lock().unwrap();
        for (t, &tok) in toks.iter().enumerate() {
            let mut emb = vec![0f32; cfg.n_embd];
            self.tok_embd.row_into(tok as usize, &mut emb);
            nd.embed(&d, t, &emb).expect("nemochonk: embed");
        }
        // The layer a pass starts at, and whether it goes on from that layer's combine, which had given up waiting for the CPU.
        let (mut from, mut resumed) = (0, false);
        let (logits, hs) = loop {
            for il in from..cfg.n_layer {
                self.route_layer(&mut d, nd, il, p0, nt, card, seq, resumed && il == from).unwrap_or_else(|| panic!("nemochonk: layer {il} on the card"));
            }
            self.route.as_ref().unwrap().copy_miss(&d).expect("nemochonk: miss counters to the host");
            let first = if !want { nt } else if self.all_logits { 0 } else { nt - 1 };
            // An MTP head reads the normed trunk row of every token.
            let all = self.mtp.is_some();
            let out = if want || all { nd.head(&d, &self.out_w, nt, first, all, cfg.eps).expect("nemochonk: head") } else {
                d.parts[0].be.sync().expect("nemochonk: token sync");
                (vec![], vec![])
            };
            if !d.parts[0].be.stalled() { break out; }
            let rt = self.route.as_mut().unwrap();
            let m = rt.resume(&mut d);
            let il = rt.layer_at(m);
            // The answer was there the last time.
            assert!(!resumed || il != from, "nemochonk: the card does not see what the CPU computed for the experts of layer {il}");
            (from, resumed) = (il, true);
        };
        drop(d);
        if card { (self.kv_card, self.card_rows) = (true, p0 + nt); } else { self.dev_rows = p0 + nt; }
        self.rows = hs;
        self.route_end();
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            let (hits, total) = prof_hits_delta();
            prof_refused();
            eprintln!("PROF {nt} at {p0}: {:.1} ms (admission {:.1}), {} GPU round trips [experts chosen on the card], experts in VRAM {} of {}, admitted {}, CPU worker {:.1} ms so far", t0.elapsed().as_secs_f64() * 1e3,
                ADMIT_NS.swap(0, Relaxed) as f64 / 1e6, crate::deepseek::mat::TRIPS.swap(0, Relaxed), hits, total, ADMITS.swap(0, Relaxed), WORKER_NS.load(Relaxed) as f64 / 1e6);
        }
        Some(logits)
    }

    /// Layer `il` of that step, queued. A MoE layer's router reads the streams before the mixer, so the CPU has its experts while
    /// the card runs the mixer. `resumed`: only from the combine on.
    #[allow(clippy::too_many_arguments)]
    fn route_layer(&self, d: &mut Dev, nd: &NemoDev, il: usize, p0: usize, nt: usize, card: bool, seq: u32, resumed: bool) -> Option<()> {
        let (cfg, l) = (&self.cfg, &self.layers[il]);
        let Some((_, _, Ffn::Moe { gate_inp, lat_down, lat_up, up_sh, down_sh, .. })) = &l.ffn else {
            self.route_mixer(d, nd, il, p0, nt, card, true, None)?;
            return match &l.ffn { Some((_, _, Ffn::Dense { up, down })) => nd.ffn_dense(d, il, up, down, nt, cfg.eps), _ => Some(()) };
        };
        let rt = self.route.as_ref()?;
        let m = rt.layer_of(il)?;
        let rnorm = nd.routed_norm(il)?;
        let combine = |d: &Dev| rt.combine(d, nd.sums.addr(), m, seq, rnorm, cfg.eps);
        if !resumed {
            nd.block_in(d, il, nt, cfg.eps)?;
            let (xr, xs) = nd.router_input();
            let bias = nd.router_bias(il)?;
            let gdp = matches!(l.mixer, Mixer::Gdp { .. });
            // The routed experts read the streams before the mixer, so they run beside it, the choice first: the CPU has its
            // request as early as without. Attention has no steps to spare past its projections; there they run beside the shared
            // expert.
            let beside = |d: &Dev, step: usize| match step {
                0 => rt.route_gemvs(d, gate_inp, lat_down, xr, xs),
                1 => rt.route(d, m, bias, cfg.weights_scale, seq).and_then(|()| rt.experts(d, m, 0, RELU_CLAMP)),
                _ => rt.experts(d, m, step - 1, RELU_CLAMP),
            };
            self.route_mixer(d, nd, il, p0, nt, card, false, Some(&beside))?;
            let next = self.layers.get(il + 1).map_or(vec![], |l| match (&l.ffn, &l.mixer) {
                (Some((_, _, Ffn::Moe { gate_inp, lat_down, .. })), _) => vec![gate_inp, lat_down],
                (_, Mixer::Gdp { q, k, v, gate, .. }) => vec![q, k, v, gate],
                _ => vec![],
            });
            let last = &[&[lat_up][..], &next].concat();
            let d = &*d;
            for step in 0..4 {
                together(d, || {
                    nd.moe_shared(d, Some(il), up_sh, down_sh, nt, step, RELU_CLAMP, cfg.eps)?;
                    match (gdp, step) {
                        (_, 0) | (true, 2) => Some(()),
                        (true, 1) => rt.experts(d, m, 3, RELU_CLAMP),
                        // The combine last: where it gives up, only what is queued behind it is skipped (`DevRoute::resume`).
                        (true, _) => rt.prefetch(d, last).and_then(|()| combine(d)),
                        (false, _) => rt.experts(d, m, step, RELU_CLAMP),
                    }
                })?;
                // Behind the last read of the experts' slots.
                if step == if gdp { 1 } else { 3 } { rt.issue_pending(d, m); }
            }
            if !gdp { together(d, || rt.prefetch(d, last).and_then(|()| combine(d)))?; }
        } else { combine(d)?; }
        nd.moe_tail(d, il, lat_up, nt)?;
        // The card starts while the rest of the step is recorded.
        if il % 2 == 0 { d.parts[0].be.kick().ok()?; }
        count(|r| r.layers += 1);
        Some(())
    }

    /// Layer `il`'s mixer, queued, with `beside` its steps. `read`: its block inputs are not there yet (`NemoDev::block_in`).
    #[allow(clippy::too_many_arguments)]
    fn route_mixer(&self, d: &mut Dev, nd: &NemoDev, il: usize, p0: usize, nt: usize, card: bool, read: bool, beside: Option<Beside>) -> Option<()> {
        let cfg = &self.cfg;
        match &self.layers[il].mixer {
            Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } =>
                nd.mix_gdp(d, il, self.gdev[il].as_ref()?, [q, k, v, alpha, beta, gate], o, nt, nt > 1, true, read, (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER), cfg.eps, cfg.decay_min, beside),
            Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, .. } if card => {
                let kv = &self.kv[il];
                nd.mix_attn_card(d, il, [q, k, v, o, idx_k, idx_q, idx_w], (self.card_key(il, 1), self.card_key(il, 0)), (&kv.k, &kv.v, &kv.idx),
                    cfg.norm_eps, self.attn_dims(), p0, nt, read, cfg.eps, beside)
            }
            Mixer::Attn { q, k, v, o, idx_k, .. } => nd.mix_attn(d, il, [q, k, v, o, idx_k], cfg.norm_eps, self.attn_dims(), p0, nt, read, cfg.eps, beside),
        }
    }
}
