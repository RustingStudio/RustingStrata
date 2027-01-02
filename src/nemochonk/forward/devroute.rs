//! A decode step whose experts are chosen on the card (`route.rs`), in fast mode where the card can: no layer waits for the host. The
//! router's choice, the experts in VRAM and their sums stay on the card, a worker thread runs the other experts, and the host
//! reads the step's results at its end.
use super::*;
use super::super::dev::{CardSeq, NemoDev, together};
use super::super::route::{DevRoute, LOGITS, PICKS};
use crate::deepseek::mat::dev::{self, Beside, Dev, STAGED};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Host time of the device route's between-token admission and its worker's busy time.
static ADMIT_NS: AtomicU64 = AtomicU64::new(0);
static WORKER_NS: AtomicU64 = AtomicU64::new(0);
/// What ran on the device route in this process, for tests: MoE layers, the picks of its tokens and those of them on the CPU, steps
/// that went on from a combine that had given up waiting for the CPU, drafts of the MTP head and their picks on the CPU, its prompt rows, steps begun before their
/// token was known and those of them begun again because it came too late.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Routed { pub layers: u64, pub picks: u64, pub on_cpu: u64, pub resumed: u64, pub head_drafts: u64, pub head_on_cpu: u64, pub head_rows: u64, pub ahead: u64, pub again: u64 }
static ROUTED: std::sync::Mutex<Routed> = std::sync::Mutex::new(Routed { layers: 0, picks: 0, on_cpu: 0, resumed: 0, head_drafts: 0, head_on_cpu: 0, head_rows: 0, ahead: 0, again: 0 });
#[doc(hidden)]
pub fn routed() -> Routed { *ROUTED.lock().unwrap_or_else(|e| e.into_inner()) }
pub(in crate::nemochonk) fn count(f: impl FnOnce(&mut Routed)) { f(&mut ROUTED.lock().unwrap_or_else(|e| e.into_inner())) }

impl NemoModel<'_> {
    /// Why decode tokens cannot choose their experts on the card with this model, card and settings; None: they can.
    pub(super) fn no_route(cfg: &NemoConfig, layers: &[Layer]) -> Option<&'static str> {
        let moe: Vec<_> = layers.iter().enumerate().filter_map(|(il, l)| match &l.ffn { Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) => Some((il, *up_exps, *down_exps)), _ => None }).collect();
        let d = dev::get().map(|d| d.lock().unwrap());
        let Some(d) = d.filter(|d| d.parts.first().is_some_and(|p| p.be.nemo_dev_route_ok())) else {
            return Some("the card needs Vulkan with conditional rendering, a mailbox it does not cache (on AMD device-coherent memory) and room for the kernels' shared memory, or HIP on gfx12");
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
    /// normalized router with its bias there, at most `Backend::nemo_step_rows` tokens, and every MoE layer's matrices but the experts in VRAM on the first GPU.
    pub(super) fn can_route(&self, nt: usize) -> bool {
        let Some(nd) = &self.ndev else { return false };
        if !fast() || self.route_off || self.route_held || self.dumping() || !self.chk.is_empty() || !self.chk_mid.is_empty() { return false; }
        let Some(d) = dev::get().map(|d| d.lock().unwrap()) else { return false };
        if nt > d.parts[0].be.nemo_step_rows(self.cfg.n_used, self.cfg.latent).min(super::super::dev::ROWS) { return false; }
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

    /// The experts that step missed enter the cache (`DevRoute::admit_after_token`), once its work is done or, `beside`, while the
    /// card still runs its output projection.
    fn route_admit(&mut self, d: &mut Dev, beside: bool) {
        let t = std::time::Instant::now();
        let admits = self.admits();
        let rt = self.route.as_mut().unwrap();
        if admits {
            let (miss, picks, adm) = rt.admit_after_token(d, beside);
            HITS[0].fetch_add(picks.saturating_sub(miss), Relaxed);
            HITS[1].fetch_add(picks, Relaxed);
            ADMITS.fetch_add(adm as u64, Relaxed);
            count(|r| { r.on_cpu += miss; r.picks += picks; });
        } else { rt.flush_pending(d).expect("nemochonk: settle pending expert admission"); }
        ADMIT_NS.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        WORKER_NS.store(rt.busy_ns(), Relaxed);
    }

    /// End that step, whose work is done and whose experts are admitted.
    fn route_end(&mut self, d: &mut Dev) {
        let rt = self.route.as_mut().unwrap();
        if rt.dead() {
            self.ahead_drop(d);
            let rt = self.route.as_mut().unwrap();
            crate::say!("warning: nemochonk: the CPU expert worker stopped, from here on the host chooses the experts");
            // The copies just planned: their experts count as resident.
            rt.flush_pending(d).expect("nemochonk: settle pending expert admission");
            (self.route, self.route_off) = (None, true);
        }
    }

    /// For tests: tokens from here on do not (`held`) or do choose their experts on the card. Without it the host chooses them, and the
    /// same kernels run them.
    #[doc(hidden)]
    pub fn hold_route(&mut self, held: bool) { self.route_held = held; }

    /// For tests: the CPU worker is gone, as after a panic in it. False without one.
    #[doc(hidden)]
    pub fn end_route_worker(&mut self) -> bool { self.route.as_mut().map(|r| r.end_worker()).is_some() }

    /// For tests: the card, not the CPU worker, gives up the step that waits for its token.
    #[doc(hidden)]
    pub fn hold_token_wait(&self) { if let Some(rt) = &self.route { rt.hold_token_wait(); } }

    /// Whether the start of the step at `p0`, the one after a step on the card like it, can be queued before its token is known: nothing of
    /// it comes from or goes to the host, and its rows have their memory already, so that no expert has to leave under the running step.
    fn ahead_fits(&self, d: &Dev, p0: usize, card: bool) -> bool {
        self.more && (self.mtp.is_none() || self.plain_next) && !d.tier_late() && p0 < self.cfg.n_ctx && self.first_experts() > 0
            && d.parts.first().is_some_and(|p| p.be.nemo_ahead_ok()) && self.route.as_ref().is_some_and(|rt| rt.reports(d) && !rt.dead())
            && if card { !d.rows_short(&self.trunk_rows(p0 + 1)) } else { p0 < super::super::dev::CTX }
    }

    /// The first layer with experts.
    fn first_experts(&self) -> usize { self.layers.iter().position(|l| matches!(l.ffn, Some((_, _, Ffn::Moe { .. })))).unwrap_or(0) }

    /// Queue the start of the step at `p0` behind the running one: a wait for the token, then the layers before the first experts. No table of
    /// experts is read and no copies of new ones start before the token is there, so the admission after the running step may still
    /// change both, and a step that is given up leaves them as they were.
    fn ahead_begin(&mut self, d: &mut Dev, p0: usize, card: bool) {
        let nd = self.ndev.as_ref().unwrap();
        // The token's streams must not get a write that belongs to the step before, nor lose one of these layers when they are skipped.
        nd.settle(d).expect("nemochonk: stream write");
        let id = self.route.as_mut().unwrap().wait_token(d, nd.xs.addr(), nd.n).expect("nemochonk: wait for a token");
        for il in 0..self.first_experts() { self.route_layer(d, nd, il, p0, 1, card, false, 0, false).unwrap_or_else(|| panic!("nemochonk: layer {il} on the card")); }
        nd.settle(d).expect("nemochonk: stream write");
        d.parts[0].be.nemo_token_end();
        self.ahead = Some(Ahead { p0, id, card });
        count(|r| r.ahead += 1);
    }

    /// Give up the step that was begun for a token which does not come: the card skips it, so the states and rows there are as after the
    /// last token.
    pub fn ahead_end(&mut self) {
        if self.ahead.is_none() { return; }
        let dv = dev::get().unwrap();
        self.ahead_drop(&mut dv.lock().unwrap());
    }
    fn ahead_drop(&mut self, d: &mut Dev) {
        if self.ahead.take().is_none() { return; }
        // This wait gives it up.
        d.parts[0].be.sync().expect("nemochonk: give up a step");
        // The skipped rows counted as written.
        let n = self.toks.len();
        d.rows_cut(&self.card_keys(), n);
        self.card_rows = self.card_rows.min(n);
    }

    /// Settle a pending device-route admission before a path that uses the expert cache outside the device route.
    pub(super) fn flush_route(&mut self) {
        self.ahead_end();
        if self.route.is_none() { return; }
        let Some(dv) = dev::get() else { return };
        let mut d = dv.lock().unwrap();
        self.route.as_mut().unwrap().flush_pending(&mut d).expect("nemochonk: settle pending expert admission");
    }

    /// A step of `toks` at `p0` whose experts are chosen on the card. `card`: past the indexer's `top_k` keys, with the attention
    /// over the card's caches. `begun`: the wait of a step whose start the card has already, its token given (`ahead_begin`). None, and nothing
    /// done, where the route could not be set up. `work` (`step_best_while`) runs once the card has the step.
    pub(super) fn forward_route(&mut self, toks: &[u32], want: bool, p0: usize, card: bool, begun: Option<u32>, t0: std::time::Instant, work: &mut dyn FnMut()) -> Option<Vec<f32>> {
        let (logits, row) = self.route_step(toks, want, p0, card, false, begun, work)?;
        if card { (self.kv_card, self.card_rows) = (true, p0 + toks.len()); } else { self.dev_rows = p0 + toks.len(); }
        self.rows = if self.mtp.is_some() { (0..toks.len()).map(|t| super::super::dev::Row::Card(row + t)).collect() } else { vec![] };
        self.route_over(t0, toks.len(), p0);
        Some(logits)
    }

    /// One token of this conversation and one of the other, both past their `seat_ready`: the logits after each, one after the other, or with
    /// `best_range` the best of each in `bests`. None, and nothing done, where the route could not be set up.
    pub(super) fn forward_both(&mut self, toks: [u32; 2], t0: std::time::Instant) -> Option<Vec<f32>> {
        let p0 = self.toks.len();
        let (logits, row) = self.route_step(&toks, true, p0, true, true, None, &mut || ())?;
        let head = self.mtp.is_some();
        let hs = |t: usize| if head { vec![super::super::dev::Row::Card(row + t)] } else { vec![] };
        self.toks.push(toks[0]);
        (self.kv_card, self.card_rows, self.rows) = (true, p0 + 1, hs(0));
        self.other.as_mut().unwrap().fed(toks[1], hs(1));
        self.route_over(t0, 2, p0);
        Some(logits)
    }

    /// The step of both, with the place of the first token's row in `NemoDev::rows`. `both`: the second token is the other conversation's.
    #[allow(clippy::too_many_arguments)]
    fn route_step(&mut self, toks: &[u32], want: bool, p0: usize, card: bool, both: bool, mut begun: Option<u32>, work: &mut dyn FnMut()) -> Option<(Vec<f32>, usize)> {
        let nt = toks.len();
        let seq = self.route_begin(nt)?;
        let mut d = dev::get().unwrap().lock().unwrap();
        let embed = |m: &Self, d: &Dev| for (t, &tok) in toks.iter().enumerate() {
            let mut emb = vec![0f32; m.cfg.n_embd];
            m.tok_embd.row_into(tok as usize, &mut emb);
            m.ndev.as_ref().unwrap().embed(d, t, &emb).expect("nemochonk: embed");
        };
        self.ndev.as_ref().unwrap().joins.store(true, Relaxed);
        if begun.is_none() { embed(self, &d); }
        let first = if !want { nt } else if self.all_logits || both { 0 } else { nt - 1 };
        // An MTP head reads the normed trunk row of every token.
        let all = self.mtp.is_some();
        // The admission needs only the experts' choice, which stands before the output projection.
        let beside = want && self.route.as_ref().unwrap().reports(&d);
        // With a head the best logits come through the mailbox, as with a step begun ahead: its next draft need not wait for the submission to end.
        let near = self.best_range.filter(|_| beside && (all || both));
        // The layer a pass starts at, and whether it goes on from that layer's combine, which had given up waiting for the CPU.
        let (mut from, mut resumed) = (if begun.is_some() { self.first_experts() } else { 0 }, false);
        let mut admitted = false;
        // A pass after a late worker puts the head's rows where the first put them: HIP cannot skip what is queued behind a combine, so
        // there the pass leaves those kernels out, and they write to the first pass's place.
        let place = self.ndev.as_ref().unwrap().next_row.load(Relaxed);
        let (logits, row) = loop {
            let (nd, rt) = (self.ndev.as_ref().unwrap(), self.route.as_ref().unwrap());
            for il in from..self.cfg.n_layer {
                self.route_layer(&mut d, nd, il, p0, nt, card, both, seq, resumed && il == from).unwrap_or_else(|| panic!("nemochonk: layer {il} on the card"));
                // The card starts while the rest of the step is recorded, which takes a sixth of the time to run it: the layers sent so far always last
                // until the next ones come. No more often than that, for the card stands still some 35 us from one submission to the next.
                if if begun.is_some() { il + 1 == from + 8 } else { matches!(il - from, 0 | 3 | 11) } { d.parts[0].be.kick().expect("nemochonk: kick"); }
            }
            if !beside { rt.copy_miss(&d).expect("nemochonk: miss counters to the host"); }
            nd.next_row.store(place, Relaxed);
            let row = if want || all { nd.head_queue(&d, &self.out_w, nt, first, self.cfg.eps, || if beside { rt.report(&d, PICKS) } else { Some(()) }).expect("nemochonk: head") } else { 0 };
            nd.settle(&d).expect("nemochonk: stream write");
            // The next step's start goes with this one's end, one submission. Its best logits then come through the mailbox: waiting for
            // the queue would give up what was begun.
            let next = beside && nt == 1 && self.ahead_fits(&d, p0 + 1, card);
            if next {
                rt.report_near(&d, nd.logits.addr(), self.out_w.rows, 1, self.best_range.unwrap()).expect("nemochonk: best logits");
                self.ahead_begin(&mut d, p0 + 1, card);
                d.parts[0].be.step_turn().expect("nemochonk: next step");
            } else if let Some(r) = near {
                rt.report_near(&d, nd.logits.addr(), self.out_w.rows, nt - first, r).expect("nemochonk: best logits");
                d.parts[0].be.step_turn().expect("nemochonk: step");
            } else if beside { d.parts[0].be.kick().expect("nemochonk: kick"); }
            work();
            if beside && self.route.as_ref().unwrap().wait_report(&d, PICKS, true) {
                self.route_admit(&mut d, true);
                admitted = true;
            }
            let out = if next || near.is_some() {
                if !admitted || !self.route.as_ref().unwrap().wait_report(&d, LOGITS, false) { d.parts[0].be.sync().expect("nemochonk: token sync"); }
                vec![]
            } else if want { self.head_result(&d, nt, first) } else {
                d.parts[0].be.sync().expect("nemochonk: token sync");
                vec![]
            };
            if !d.parts[0].be.stalled() {
                if next || near.is_some() { self.bests = (0..nt - first).map(|t| self.route.as_ref().unwrap().near(t)).collect(); }
                break (out, row);
            }
            // What was begun behind this step was skipped with it.
            self.ahead_drop(&mut d);
            let rt = self.route.as_mut().unwrap();
            if begun.take().is_some_and(|id| rt.token_left(id)) {
                // The token came just after the card had given up on it: nothing of the step has run but the copies of experts.
                rt.flush_pending(&mut d).expect("nemochonk: settle pending expert admission");
                embed(self, &d);
                (from, resumed) = (0, false);
                count(|r| r.again += 1);
                continue;
            }
            let m = rt.resume(&mut d);
            let il = rt.layer_at(m);
            // The answer was there the last time.
            assert!(!resumed || il != from, "nemochonk: the card does not see what the CPU computed for the experts of layer {il}");
            // The layers after it were skipped, and with them what they made of the states.
            let other = self.other.as_ref().filter(|_| both).map_or(&[][..], |o| &o.gdev[il + 1..]);
            for g in self.gdev[il + 1..].iter().chain(other).flatten() { d.nemo_gdp_skipped(g); }
            (from, resumed) = (il, true);
        };
        self.ndev.as_ref().unwrap().joins.store(false, Relaxed);
        // A step that took too long to report has its picks in the mailbox now.
        if !admitted { self.route_admit(&mut d, beside); }
        Some((logits, row))
    }

    /// The end of a step, whose rows are counted.
    fn route_over(&mut self, t0: std::time::Instant, nt: usize, p0: usize) {
        self.route_end(&mut dev::get().unwrap().lock().unwrap());
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            let (hits, total) = prof_hits_delta();
            prof_refused();
            eprintln!("PROF {nt} at {p0}: {:.1} ms (admission {:.1}), {} GPU round trips [experts chosen on the card], experts in VRAM {} of {}, admitted {}, CPU worker {:.1} ms so far", t0.elapsed().as_secs_f64() * 1e3,
                ADMIT_NS.swap(0, Relaxed) as f64 / 1e6, crate::deepseek::mat::TRIPS.swap(0, Relaxed), hits, total, ADMITS.swap(0, Relaxed), WORKER_NS.load(Relaxed) as f64 / 1e6);
        }
    }

    /// Layer `il` of that step, queued. A MoE layer's router reads the streams before the mixer, so the CPU has its experts while
    /// the card runs the mixer. `resumed`: only from the combine on.
    #[allow(clippy::too_many_arguments)]
    fn route_layer(&self, d: &mut Dev, nd: &NemoDev, il: usize, p0: usize, nt: usize, card: bool, both: bool, seq: u32, resumed: bool) -> Option<()> {
        let (cfg, l) = (&self.cfg, &self.layers[il]);
        let Some((_, _, Ffn::Moe { gate_inp, lat_down, lat_up, up_sh, down_sh, .. })) = &l.ffn else {
            self.route_mixer(d, nd, il, p0, nt, card, both, true, None)?;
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
            self.route_mixer(d, nd, il, p0, nt, card, both, false, Some(&beside))?;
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
                // Where the combine gives up, the step goes on from it: no write may wait across it.
                if step == 0 { nd.settle(d)?; }
                // Behind the last read of the experts' slots.
                if step == if gdp { 1 } else { 3 } { rt.issue_pending(d, m); }
            }
            if !gdp { together(d, || rt.prefetch(d, last).and_then(|()| combine(d)))?; }
        } else { combine(d)?; }
        nd.moe_tail(d, il, lat_up, nt)?;
        count(|r| r.layers += 1);
        Some(())
    }

    /// Layer `il`'s mixer, queued, with `beside` its steps. `read`: its block inputs are not there yet (`NemoDev::block_in`).
    #[allow(clippy::too_many_arguments)]
    fn route_mixer(&self, d: &mut Dev, nd: &NemoDev, il: usize, p0: usize, nt: usize, card: bool, both: bool, read: bool, beside: Option<Beside>) -> Option<()> {
        let cfg = &self.cfg;
        let other = if both { Some(self.other.as_ref()?) } else { None };
        match &self.layers[il].mixer {
            Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } =>
                nd.mix_gdp(d, il, self.gdev[il].as_ref()?, other.map(|s| s.gdev[il].as_ref().expect("nemochonk: states of both")), [q, k, v, alpha, beta, gate], o, nt, nt > 1 && !both, true, read, (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER), cfg.eps, cfg.decay_min, beside),
            Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, .. } if card => {
                let at = |id: usize, pos: usize| (pos, (Self::key_of(id, il, 1), Self::key_of(id, il, 0)));
                let mut seqs = vec![(at(self.id, p0), &self.kv[il])];
                seqs.extend(other.map(|s| (at(s.id, s.next()), &s.kv[il])));
                let seqs: Vec<_> = seqs.into_iter().map(|((pos, keys), kv)| CardSeq { pos, keys, host: (&kv.k, &kv.v, &kv.idx) }).collect();
                nd.mix_attn_card(d, il, [q, k, v, o, idx_k, idx_q, idx_w], &seqs, cfg.norm_eps, self.attn_dims(), nt, read, cfg.eps, beside)
            }
            Mixer::Attn { q, k, v, o, idx_k, .. } => nd.mix_attn(d, il, [q, k, v, o, idx_k], cfg.norm_eps, self.attn_dims(), p0, nt, read, cfg.eps, beside),
        }
    }
}
