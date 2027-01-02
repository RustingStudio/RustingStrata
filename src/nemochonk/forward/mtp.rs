//! The MTP head of NemoChonk (llama.cpp `llama_model_nemochonk::graph::build_mtp`). A row of the head joins the
//! embedding of token t+1 and the normed trunk row of token t (`eh_proj`), runs one attention layer with its own K/V and
//! indexer cache and one MoE FFN, and its logits guess token t+2. It has no stream mixing and no recurrent layer.
//!
//! The head's cache holds one row per trunk position. A row is added once the token after its position is known, so the
//! trunk row of the last fed token waits in `hs` until `draft` gets that token.
//!
//! Drafts are checked by feeding the trunk the token and the drafts together (`verify`). The recurrent state cannot be
//! cut back, so a copy of it after each token but the last is kept, on the device when the trunk runs there. `rollback` goes back to
//! the one after the last token that holds and feeds the token that takes the next draft's place. A second draft and those after it come from the head
//! alone: its own output stands in for the trunk row, as in Basalt's drafter (`Session::draft_chain`).
use super::super::dev::{KEPT, ROWS, Row, guessed};
use super::super::route::GUESS;
use super::*;

/// Trunk rows that wait on the card for the next draft before the head runs them: the last steps' stay well clear of where new ones go.
const WAITING: usize = KEPT / 2;

/// Weights and cache of the head, a layer index after the trunk's last.
pub(super) struct Head<'a> {
    /// Attention and MoE FFN of the head, with no stream weights (`Hc` empty).
    pub layer: Layer<'a>,
    eh_proj: Mat<'a>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    shared_norm: Vec<f32>,
    kv: Kv,
    /// Rows in `kv`: the head has run positions `0..done`.
    done: usize,
    /// Trunk rows of positions `done..` (the last fed token's is the last).
    hs: Vec<Row>,
    snap: Option<Snap>,
    /// The head before the last `draft`, until the trunk is fed (`head_undo`).
    undo: Option<HeadAt>,
    /// Drafts checked and accepted.
    pub drafts: (usize, usize),
    /// Trunk tokens seen before drafting starts (`STRATA_NEMO_MTP_MIN_CTX`, default 0).
    min_ctx: usize,
    /// The least probability of a draft worth checking (`STRATA_NEMO_MTP_MIN_P`; `NemoModel::min_p`).
    min_p: Option<f32>,
    /// How many drafts to check (`drafting.rs`), at most `most` a step, and the chances of those being checked.
    pub policy: super::super::drafting::Drafting,
    pub most: usize,
    pub chances: std::collections::VecDeque<f32>,
    /// Its buffers for a draft on the card (`head_run_card`).
    dev: Option<super::super::dev::HeadDev>,
    /// Heap bytes of MXFP8 repacks the head's `Mat`s point into.
    _repacked: Vec<Box<[u8]>>,
}

/// A `verify` of `nt` tokens at `p`, of which the first `kept` hold so far; the recurrent layers after the first token unless the device keeps them.
struct Snap { p: usize, nt: usize, kept: usize, rec: Option<Vec<Rec>> }

/// What the head keeps of a conversation, while another has its place (`seat.rs`).
#[derive(Default)]
pub(super) struct HeadSeat {
    kv: Kv, done: usize, hs: Vec<Row>, snap: Option<Snap>, undo: Option<HeadAt>, drafts: (usize, usize),
    policy: super::super::drafting::Drafting, chances: std::collections::VecDeque<f32>,
}

impl HeadSeat {
    pub(super) fn on_card(&self) -> bool { self.hs.iter().any(|r| matches!(r, Row::Card(_))) }
}

/// Where the head stands: the rows it has run and its pending trunk rows (`Head::done`, `Head::hs`). Rows on the card are there until some steps later.
#[derive(Clone)]
pub(super) struct HeadAt { done: usize, hs: Vec<Row> }

impl HeadAt {
    pub fn done(&self) -> usize { self.done }
    pub fn bytes(&self) -> usize { self.hs.iter().map(|h| match h { Row::Host(h) => 4 * h.len(), _ => 0 }).sum() }
}

impl Head<'_> {
    pub(super) fn swap(&mut self, o: &mut HeadSeat) {
        use std::mem::swap;
        swap(&mut self.kv, &mut o.kv);
        swap(&mut self.done, &mut o.done);
        swap(&mut self.hs, &mut o.hs);
        swap(&mut self.snap, &mut o.snap);
        swap(&mut self.undo, &mut o.undo);
        swap(&mut self.drafts, &mut o.drafts);
        swap(&mut self.policy, &mut o.policy);
        swap(&mut self.chances, &mut o.chances);
    }
    pub fn reset(&mut self) {
        self.kv = Kv::default();
        (self.done, self.snap, self.undo) = (0, None, None);
        self.hs.clear();
    }
}

/// The head's norms and buffers on the card, made at the first use.
fn head_dev(mt: &mut Head, d: &crate::deepseek::mat::dev::Dev, cfg: &NemoConfig) -> Option<()> {
    use super::super::dev::{HeadDev, upload, zeros};
    if mt.dev.is_some() { return Some(()); }
    let Mixer::Attn { q_norm, k_norm, .. } = &mt.layer.mixer else { return None };
    let Some((ffn_norm, _, Ffn::Moe { pre_norm, bias, routed_norm, .. })) = &mt.layer.ffn else { return None };
    let up = |v: &[f32]| upload(d, v);
    mt.dev = Some(HeadDev {
        enorm: up(&mt.enorm)?, hnorm: up(&mt.hnorm)?, attn_norm: up(&mt.layer.attn_norm)?, ffn_norm: up(ffn_norm)?, pre_norm: up(pre_norm)?,
        routed_norm: up(routed_norm)?, shared_norm: up(&mt.shared_norm)?, bias: up(bias)?, k_norm: (up(&k_norm.0)?, up(&k_norm.1)?), q_norm: (up(&q_norm.0)?, up(&q_norm.1)?),
        joined: zeros(d, 2 * cfg.n_embd * ROWS)?, res: zeros(d, cfg.n_embd * ROWS)?, own: zeros(d, cfg.n_embd)?,
    });
    Some(())
}

fn empty_hc() -> Hc { Hc { read: vec![], write: vec![], mix: vec![] } }

impl<'a> NemoModel<'a> {
    /// Load the head from `g`, the file of `--mtp-model` (or a main file that holds it): its block is `blk.{n_layer}`.
    pub fn attach_mtp(&mut self, g: &'a Gguf) -> Result<()> {
        let il = self.cfg.n_layer;
        // Before anything is attached. The head's cache starts empty, so the trunk's must be too; and the device buffers,
        // once open, have room for one token, while a draft is checked with two (`open_gdev`).
        anyhow::ensure!(self.toks.is_empty() && self.gdev.is_empty(), "attach_mtp: the model has run already");
        anyhow::ensure!(g.tensors.contains_key(&format!("blk.{il}.nextn.eh_proj.weight")), "no MTP head (blk.{il}.nextn.eh_proj) in the file");
        let packs = std::cell::RefCell::new(Packs::default());
        let m = |n: &str| load(g, &format!("blk.{il}.{n}.weight"), &packs);
        let v = |n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
        let mut layer = Layer {
            attn_norm: v("attn_norm.weight")?,
            hc_attn: empty_hc(),
            mixer: Mixer::Attn {
                q: m("attn_q")?, k: m("attn_k")?, v: m("attn_v")?, o: m("attn_output")?,
                idx_k: m("indexer.attn_k")?, idx_q: m("indexer.attn_q_b")?, idx_w: m("indexer.proj")?,
                q_norm: (v("indexer.q_norm.weight")?, v("indexer.q_norm.bias")?),
                k_norm: (v("indexer.k_norm.weight")?, v("indexer.k_norm.bias")?),
            },
            ffn: Some((v("ffn_norm.weight")?, empty_hc(), Ffn::Moe {
                read_route: vec![], pre_norm: v("ffn_pre_exp_norm.weight")?,
                gate_inp: m("ffn_gate_inp")?, bias: v("exp_probs_b.bias")?,
                lat_down: m("ffn_latent_down")?, lat_up: m("ffn_latent_up")?, routed_norm: v("ffn_routed_norm.weight")?,
                up_exps: m("ffn_up_exps")?, down_exps: m("ffn_down_exps")?,
                up_sh: m("ffn_up_shexp")?, down_sh: m("ffn_down_shexp")?,
            })),
        };
        let eh_proj = m("nextn.eh_proj")?;
        // With the trunk's experts in the arena the head's go there too, stored alike: the expert cache copies from there, and gives a matrix only the slot of
        // one like it. From the file the CPU would read them off the drive in the middle of a draft.
        if self.homed && crate::deepseek::mat::dev_info().is_some_and(|d| d.0 != "hip") {
            let cols = self.layers.iter().any(|l| matches!(&l.ffn, Some((_, _, Ffn::Moe { down_exps, .. })) if down_exps.ty == crate::quant::GgmlType::MXFP4Cols)).then_some(self.cfg.n_expert);
            self._homes.extend(expert_homes(g, il, std::slice::from_mut(&mut layer), usize::MAX, cols, false));
        }
        let packs = packs.into_inner();
        packs.report("nemochonk MTP head");
        let min_ctx = std::env::var("STRATA_NEMO_MTP_MIN_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let min_p = std::env::var("STRATA_NEMO_MTP_MIN_P").ok().and_then(|v| v.parse().ok());
        let head = Head {
            layer,
            eh_proj,
            enorm: v("nextn.enorm.weight")?,
            hnorm: v("nextn.hnorm.weight")?,
            shared_norm: v("nextn.shared_head_norm.weight")?,
            kv: Kv::default(), done: 0, hs: vec![], snap: None, undo: None, drafts: (0, 0),
            min_ctx, min_p, policy: Default::default(), most: super::super::MTP.load(std::sync::atomic::Ordering::Relaxed).clamp(1, ROWS - 1), chances: Default::default(), dev: None,
            _repacked: packs.boxes,
        };
        anyhow::ensure!(head.eh_proj.cols == 2 * self.cfg.n_embd && head.eh_proj.rows == self.cfg.n_embd, "MTP eh_proj is {}x{}", head.eh_proj.rows, head.eh_proj.cols);
        if let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &head.layer.ffn { self.pins.extend(pin_experts(&[*up_exps, *down_exps])); }
        self.mtp = Some(head);
        Ok(())
    }

    pub fn has_mtp(&self) -> bool { self.mtp.is_some() }

    /// Whether the trunk has seen enough tokens for the head to draft (`STRATA_NEMO_MTP_MIN_CTX`).
    pub fn mtp_ready(&self) -> bool {
        self.mtp.as_ref().is_some_and(|h| self.toks.len() >= h.min_ctx)
    }

    /// Drafts checked and accepted so far.
    pub fn drafts(&self) -> (usize, usize) { self.mtp.as_ref().map_or((0, 0), |h| h.drafts) }

    /// Trunk rows of the last steps that wait on the card for the head, for tests.
    #[doc(hidden)]
    pub fn head_rows_waiting(&self) -> usize { self.mtp.as_ref().map_or(0, |h| h.hs.iter().filter(|r| matches!(r, Row::Card(_))).count()) }

    /// The pending rows come to the host: the card's buffer they lie in does not outlive what follows.
    pub(super) fn head_rows_down(&mut self) {
        let Some(mt) = &mut self.mtp else { return };
        if mt.hs.iter().all(|r| matches!(r, Row::Host(_))) { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let nd = self.ndev.as_ref().unwrap();
        for r in &mut mt.hs {
            match r {
                Row::Card(s) => *r = Row::Host(nd.row_down(&d, *s).expect("nemochonk: trunk row for the MTP head")),
                Row::Own => unreachable!("nemochonk: a draft's row outlives its chain"),
                Row::Host(_) => {}
            }
        }
    }

    /// Before a step that leaves a row of each of two conversations on the card: this one's do not pile up past half of what it keeps.
    pub(super) fn head_make_room(&mut self) { if self.mtp.as_ref().is_some_and(|mt| mt.hs.len() >= WAITING / 2) { self.head_run_but(1); } }

    /// Run the head over its pending rows with the tokens that follow them (`next` after the last): its greedy guess at the token after `next`
    /// with the probability its logits give it, when `want`.
    fn head_run(&mut self, next: u32, want: bool) -> (u32, f32) {
        if let Some(guess) = self.head_run_card(next, want) { return guess; }
        self.head_rows_down();
        let logits = self.head_run_host(next, want);
        if !want { return (0, 0.0); }
        let best = crate::ops::argmax(&logits);
        // What 30 nats below the best adds is lost in the sum's rounding, and most tokens are.
        (best as u32, 1.0 / logits.iter().filter(|&&x| x > logits[best] - 30.0).map(|&x| (x - logits[best]).exp()).sum::<f32>())
    }

    /// The rows of the head's cache that only the card has come to the host's.
    pub(super) fn head_kv_down(&mut self) {
        let (hd, id, il) = (self.cfg.head_dim, self.cfg.idx_dim, self.cfg.n_layer);
        let keys = (self.card_key(il, 1), self.card_key(il, 0));
        let Some(mt) = &mut self.mtp else { return };
        let have = mt.kv.k.len() / hd;
        if have >= mt.done { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let (k, v, idx) = d.kv_rows_back(keys.0, keys.1, have, mt.done, hd, id).expect("nemochonk: read back the MTP head's K/V rows");
        mt.kv.k.extend(k);
        mt.kv.v.extend(v);
        mt.kv.idx.extend(idx);
    }

    fn head_run_host(&mut self, next: u32, want: bool) -> Vec<f32> {
        self.head_kv_down();
        // The head's experts share the cache with the trunk's: copies a token on the card has planned are done first.
        self.flush_route();
        let il = self.cfg.n_layer;
        let (n, eps) = (self.cfg.n_embd, self.cfg.eps);
        let norm = |ys: &[Vec<f32>], w: &[f32]| -> Vec<Vec<f32>> {
            ys.par_iter().map(|y| { let mut o = vec![0f32; n]; rms_norm_w(y, w, eps, &mut o); o }).collect()
        };
        let mt = self.mtp.as_ref().unwrap();
        let (rows, done) = (mt.hs.len(), mt.done);
        debug_assert!(done + rows <= self.toks.len() + 1);
        // The token of row q is the one at position q + 1.
        let joined: Vec<Vec<f32>> = mt.hs.par_iter().enumerate().map(|(i, h)| {
            let t = self.toks.get(done + i + 1).copied().unwrap_or(next);
            let mut e = vec![0f32; n];
            self.tok_embd.row_into(t as usize, &mut e);
            let mut x = vec![0f32; 2 * n];
            rms_norm_w(&e, &mt.enorm, eps, &mut x[..n]);
            let Row::Host(h) = h else { unreachable!() };
            rms_norm_w(h, &mt.hnorm, eps, &mut x[n..]);
            x
        }).collect();
        let xs: Vec<Vec<f32>> = matvec_rows(&mt.eh_proj, &rows_of(&joined)).chunks_exact(n).map(|c| c.to_vec()).collect();
        let curs = norm(&xs, &mt.layer.attn_norm);
        let mut kv = std::mem::take(&mut self.mtp.as_mut().unwrap().kv);
        if !want && fast() {
            // Later rows read nothing else of these: the head is one layer. The default path runs the rest too, whose lookups
            // move the expert cache.
            let Mixer::Attn { k, v, idx_k, .. } = &self.layer_at(il).mixer else { unreachable!() };
            let p = proj(&[k, v, idx_k], &rows_of(&curs));
            self.kv_extend(il, &mut kv, &p[0], &p[1], &p[2], rows);
            let mt = self.mtp.as_mut().unwrap();
            (mt.kv, mt.done) = (kv, done + rows);
            mt.hs.clear();
            return vec![];
        }
        let upd = self.attention(il, &curs, done, &mut kv);
        self.mtp.as_mut().unwrap().kv = kv;
        let res: Vec<Vec<f32>> = xs.iter().zip(&upd).map(|(a, b)| a.iter().zip(b).map(|(a, b)| a + b).collect()).collect();
        let mt = self.mtp.as_ref().unwrap();
        let Some((ffn_norm, _, Ffn::Moe { pre_norm, .. })) = &mt.layer.ffn else { unreachable!() };
        let f = self.moe(il, &norm(&res, ffn_norm), &norm(&xs, pre_norm));
        let mt = self.mtp.as_mut().unwrap();
        mt.done += rows;
        mt.hs.clear();
        if !want { return vec![]; }
        let last: Vec<f32> = res[rows - 1].iter().zip(&f[rows - 1]).map(|(a, b)| a + b).collect();
        let mut cur = vec![0f32; n];
        rms_norm_w(&last, &mt.shared_norm, eps, &mut cur);
        let mut logits = vec![0f32; self.out_w.rows];
        self.out_w.matvec(&cur, &mut logits);
        logits
    }

    /// `head_run` of the few rows a decode step leaves, in one submission with the last row's experts chosen on the card, as the
    /// trunk's are (`route.rs`); the rows before it, and all without `want`, only bring their K, V and indexer keys, which is
    /// all that later rows read of them. None, with nothing changed, where the card does not take it.
    fn head_run_card(&mut self, next: u32, want: bool) -> Option<(u32, f32)> {
        use super::super::dev::together;
        use crate::deepseek::mat::dev::{self, STAGED};
        // Nothing of the head goes behind a step that waits for its token.
        self.ahead_end();
        // Its guess takes the place of the trunk's logits.
        if want { self.other_down(); }
        let il = self.cfg.n_layer;
        let (rows, done) = { let h = self.mtp.as_ref()?; (h.hs.len(), h.done) };
        if !(1..=ROWS).contains(&rows) || !self.card_decode() || !self.can_route(1) || self.lend.lock().unwrap().is_some() { return None; }
        let m = match (want, &self.route) { (true, Some(rt)) => Some(rt.layer_of(il)?), (true, None) => return None, _ => None };
        // Room for the rows before anything changes; the head never holds more than the trunk.
        self.ensure_positions(done + rows, rows).ok()?;
        let embs: Vec<f32> = (0..rows).flat_map(|i| {
            let mut e = vec![0f32; self.cfg.n_embd];
            self.tok_embd.row_into(self.toks.get(done + i + 1).copied().unwrap_or(next) as usize, &mut e);
            e
        }).collect();
        let (cfg, dims, keys) = (self.cfg.clone(), self.attn_dims(), (self.card_key(il, 1), self.card_key(il, 0)));
        let (hd, id) = (cfg.head_dim, cfg.idx_dim);
        let dv = dev::get()?;
        let mut d = dv.lock().unwrap();
        let mt = self.mtp.as_mut()?;
        head_dev(mt, &d, &cfg)?;
        let Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, .. } = &mt.layer.mixer else { return None };
        let Some((_, _, Ffn::Moe { gate_inp, lat_down, lat_up, up_sh, down_sh, .. })) = &mt.layer.ffn else { return None };
        let need = [&mt.eh_proj, q, k, v, o, idx_k, idx_q, idx_w, gate_inp, lat_down, lat_up, up_sh, down_sh, &self.out_w];
        if need.iter().any(|m| d.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
        let (h, nd) = (mt.dev.as_ref()?, self.ndev.as_ref()?);
        // From here on a failure is the card's: what is queued has no way back.
        let ms = [k, v, idx_k, q, idx_q, idx_w];
        let kv = (&mt.kv.k[..], &mt.kv.v[..], &mt.kv.idx[..]);
        let guess = if let Some(m) = m {
            let rt = self.route.as_mut().unwrap();
            if rt.overwritten(m) { rt.flush_pending(&mut d).expect("nemochonk: settle pending expert admission"); }
            rt.sync_tables(&d).expect("nemochonk: expert tables");
            let seq = rt.begin_step(&d, 1);
            let (xr, xs) = nd.router_input();
            let router = |step: usize| if step == 0 { rt.route_gemvs(&d, gate_inp, lat_down, xr, xs) }
                else { rt.route(&d, m, h.bias.addr(), cfg.weights_scale, seq) };
            let src = nd.head_in(&d, h, &mt.eh_proj, ms, &embs, &mt.hs, Some(&router), dims, cfg.eps, cfg.norm_eps, kv).expect("nemochonk: MTP head input on the card");
            d.idx_attn_card(keys.0, keys.1, done, rows, &src, nd.q.addr(), nd.att.addr(), dims.nh, hd, dims.ih, id, dims.top).expect("nemochonk: MTP head attention on the card");
            nd.head_mid(&d, h, o, rows, cfg.eps).expect("nemochonk: MTP head FFN input");
            for step in 0..4 {
                together(&d, || { nd.moe_shared(&d, None, up_sh, down_sh, 1, step, RELU_CLAMP, cfg.eps)?; rt.experts(&d, m, step, RELU_CLAMP) }).expect("nemochonk: MTP head experts");
            }
            let guess = loop {
                rt.combine(&d, nd.sums.addr(), m, seq, h.routed_norm.addr(), cfg.eps).expect("nemochonk: MTP head combine");
                nd.head_out(&d, h, lat_up, &self.out_w, rows, cfg.eps).expect("nemochonk: MTP head output");
                // Where the card can tell the host, nothing waits for the submission to end.
                if rt.reports(&d) {
                    rt.report_guess(&d, nd.logits.addr(), self.out_w.rows.min(guessed(&d))).expect("nemochonk: MTP head guess");
                    d.parts[0].be.kick().expect("nemochonk: kick");
                    if rt.wait_report(&d, GUESS, false) { break rt.guess(); }
                }
                let mut logits = nd.head_read(&d, &self.out_w, 0, 1).expect("nemochonk: MTP head logits");
                logits.truncate(guessed(&d));
                // The combine gave up waiting for the CPU: it runs again with the answer.
                if !d.parts[0].be.stalled() {
                    let best = crate::ops::argmax(&logits);
                    break (best as u32, 1.0 / logits.iter().filter(|&&x| x > logits[best] - 30.0).map(|&x| (x - logits[best]).exp()).sum::<f32>());
                }
                rt.resume(&mut d);
            };
            if want { rt.note_head(); }
            guess
        } else {
            let src = nd.head_in(&d, h, &mt.eh_proj, ms, &embs, &mt.hs, None, dims, cfg.eps, cfg.norm_eps, kv).expect("nemochonk: MTP head input on the card");
            d.kv_rows_card(keys.0, keys.1, done, rows, &src, hd, id).expect("nemochonk: MTP head rows on the card");
            d.parts[0].be.kick().expect("nemochonk: MTP head rows");
            (0, 0.0)
        };
        if m.is_some() { count(|r| r.head_drafts += 1); }
        drop(d);
        // Its K, V and indexer keys are on the card only (`head_kv_down`).
        mt.done += rows;
        mt.hs.clear();
        Some(guess)
    }

    /// The head's rows for a prompt chunk of `nt` tokens at `p0` whose streams are still in `c`: those pending and the chunk's but
    /// the last, which waits for its token. Only their K, V and indexer keys, which is all that later rows read of them; they
    /// come to `kv` through `kvh`, and from there to the card's cache with the next draft. None, with nothing changed, where the
    /// card does not take it. The pending rows are on the host (`head_rows_down`).
    pub(super) fn head_rows_chunk(&mut self, nd: &super::super::dev::NemoDev, c: &super::super::dev::ChunkDev, p0: usize, nt: usize) -> Option<()> {
        use crate::deepseek::mat::dev::{self, STAGED};
        let cfg = self.cfg.clone();
        let (n, hd, id, na) = (cfg.n_embd, cfg.head_dim, cfg.idx_dim, self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Attn { .. })).count());
        self.head_kv_down();
        let (hb, hp, cap) = self.kvh.as_ref()?;
        let mt = self.mtp.as_mut()?;
        let (done, pend) = (mt.done, mt.hs.len());
        let total = pend + nt - 1;
        if done + pend != p0 || pend > nt || !(1..=*cap).contains(&total) || c.att.len() / 4 < nt * (2 * n + 2 * hd + id) { return None; }
        let mut embs = vec![0f32; total * n];
        embs.par_chunks_exact_mut(n).zip(&self.toks[done + 1..p0 + nt]).for_each(|(e, &t)| self.tok_embd.row_into(t as usize, e));
        let d = dev::get()?.lock().unwrap();
        head_dev(mt, &d, &cfg)?;
        let (h, Mixer::Attn { k, v, idx_k, .. }) = (mt.dev.as_ref()?, &mt.layer.mixer) else { return None };
        let ms = [mt.eh_proj, *k, *v, *idx_k];
        if ms.iter().any(|m| d.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
        let (owned, ts) = d.tensors(&d.parts[0], &[&ms[..]])?;
        let b = &*d.parts[0].be;
        let slot = na * cap * (2 * hd + id);
        let mm = |i: usize, rows: usize, x: u64, xs: usize, y: u64| {
            let w = &ts[i];
            if rows <= 4 { b.gemvn(w, x, xs, y, w.rows, rows) } else { b.gemm_dense(w, rows, x, xs, y, w.rows, 0) }
        };
        // `rows` trunk rows in `c.cur` and embeddings in `c.shared`: rows `at..` of this chunk's share of `kvh`.
        let run = |rows: usize, at: usize| -> Option<()> {
            let (joined, x, cur) = (c.att.addr(), c.upd.addr(), c.routed.addr());
            let ka = joined + (8 * rows * n) as u64;
            let (va, ia) = (ka + (4 * rows * hd) as u64, ka + (8 * rows * hd) as u64);
            b.rms_norm(c.shared.addr(), n, h.enorm.addr(), joined, 2 * n, n, rows, cfg.eps).ok()?;
            b.rms_norm(c.cur.addr(), n, h.hnorm.addr(), joined + 4 * n as u64, 2 * n, n, rows, cfg.eps).ok()?;
            mm(0, rows, joined, 2 * n, x).ok()?;
            b.rms_norm(x, n, h.attn_norm.addr(), cur, n, n, rows, cfg.eps).ok()?;
            for (i, y) in [ka, va, ia].into_iter().enumerate() { mm(i + 1, rows, cur, n, y).ok()?; }
            let to = |o: usize| hb.addr() + 4 * (slot + o) as u64;
            // The kernel's rows for the card's cache go to scratch.
            let sc = c.shared.addr();
            b.nemo_kv_rows(ka, va, ia, h.k_norm.0.addr(), h.k_norm.1.addr(), sc, sc + (2 * rows * hd) as u64, sc + (4 * rows * hd) as u64, 0, 0,
                [to(at * hd), to((cap + at) * hd), to(2 * cap * hd + at * id)], rows, hd, id, 0, cfg.norm_eps, 1.0).ok()
        };
        if pend > 0 {
            let hs: Vec<f32> = mt.hs.iter().flat_map(|r| match r { Row::Host(v) => &v[..], _ => unreachable!() }).copied().collect();
            b.put(&hs, &c.cur, 0).ok()?;
            b.put(&embs[..pend * n], &c.shared, 0).ok()?;
            run(pend, 0)?;
        }
        nd.chunk_rows_queue(&d, c, nt, cfg.eps)?;
        if nt > 1 {
            b.put(&embs[pend * n..], &c.shared, 0).ok()?;
            run(nt - 1, pend)?;
        }
        crate::deepseek::mat::TRIPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let last = b.get::<f32>(&c.cur, (nt - 1) * n, n).ok()?;
        drop(owned);
        // SAFETY: the head's share of `kvh`, which the card wrote before the wait above, and nothing writes until the next chunk.
        let at = |o: usize, n: usize| unsafe { std::slice::from_raw_parts((*hp as *const f32).add(slot + o), n) };
        mt.kv.k.extend_from_slice(at(0, total * hd));
        mt.kv.v.extend_from_slice(at(cap * hd, total * hd));
        mt.kv.idx.extend_from_slice(at(2 * cap * hd, total * id));
        mt.done += total;
        mt.hs = vec![Row::Host(last)];
        count(|r| r.head_rows += total as u64);
        Some(())
    }

    /// Hand the head the trunk rows of the last forward.
    pub(super) fn head_take_rows(&mut self) {
        if let Some(mt) = &mut self.mtp { mt.hs.append(&mut self.rows); mt.undo = None; }
    }

    pub(super) fn head_state(&self) -> Option<HeadAt> { self.mtp.as_ref().map(|h| HeadAt { done: h.done, hs: h.hs.clone() }) }

    /// `head_state` that stays good whatever runs next: its rows on the host.
    pub(super) fn head_saved(&self) -> Option<HeadAt> {
        let mut at = self.head_state()?;
        for r in &mut at.hs {
            if let Row::Card(s) = r {
                let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
                *r = Row::Host(self.ndev.as_ref().unwrap().row_down(&d, *s).expect("nemochonk: trunk row for the MTP head"));
            }
        }
        Some(at)
    }

    /// The head's part of `NemoModel::park`: its place and its rows, which `kv_to_host` has brought to the host.
    pub(super) fn head_park(&mut self) -> Option<(HeadAt, Rows)> {
        let at = self.head_saved()?;
        Some((at, self.mtp.as_mut()?.kv.take_host()))
    }

    /// Its part of `NemoModel::copy_at`.
    pub(super) fn head_copy(&self, at: Option<&HeadAt>) -> Option<(HeadAt, Rows)> {
        let (mt, at) = self.mtp.as_ref().zip(at)?;
        Some((at.clone(), mt.kv.first(at.done, mt.done)))
    }

    /// Its part of `NemoModel::resume`, after a `reset`.
    pub(super) fn head_resume(&mut self, (at, kv): (HeadAt, Rows)) {
        if let Some(mt) = &mut self.mtp { (mt.done, mt.hs, mt.kv) = (at.done, at.hs, kv.full()); }
    }

    /// The head goes back to `at`, a state it had since the last `reset`: its cache rows before that are as they were.
    pub(super) fn head_back(&mut self, at: &HeadAt) {
        let (hd, id, il) = (self.cfg.head_dim, self.cfg.idx_dim, self.cfg.n_layer);
        let Some(mt) = &mut self.mtp else { return };
        (mt.done, mt.hs, mt.snap, mt.undo) = (at.done, at.hs.clone(), None, None);
        mt.kv.k.truncate(at.done * hd);
        mt.kv.v.truncate(at.done * hd);
        mt.kv.idx.truncate(at.done * id);
        mt.kv.sparse = None;
        self.rows.clear();
        crate::deepseek::mat::rows_cut(&self.layer_rows(il, 0).map(|r| r.0), at.done);
    }

    /// The token a `draft` was asked for could not be fed: the head goes back to before the draft.
    pub(super) fn head_undo(&mut self) {
        if let Some(at) = self.mtp.as_mut().and_then(|h| h.undo.take()) { self.head_back(&at); }
    }

    /// Take the trunk rows of the last forward and run the head over every pending row but the last, whose next token
    /// is not known yet. At most `MIN_CHUNK` rows at a time: a larger prompt chunk leaves no room on the card for them.
    pub(super) fn head_catch_up(&mut self) {
        self.head_take_rows();
        // Rows on the card can wait there until a draft needs them, as long as no step overwrites them.
        if self.mtp.as_ref().is_some_and(|mt| mt.hs.len() <= WAITING && mt.hs.iter().all(|r| matches!(r, Row::Card(_)))) { return; }
        self.head_run_but(1);
    }

    /// Run the head over the pending rows but the last `n`.
    fn head_run_but(&mut self, n: usize) {
        let Some(mt) = &mut self.mtp else { return };
        if mt.hs.len() <= n { return; }
        let last = mt.hs.split_off(mt.hs.len() - n);
        let mut hs = std::mem::take(&mut mt.hs);
        while !hs.is_empty() {
            let rest = hs.split_off(hs.len().min(if matches!(hs[0], Row::Card(_)) { ROWS } else { MIN_CHUNK }));
            self.mtp.as_mut().unwrap().hs = hs;
            self.head_run(0, false);
            hs = rest;
        }
        self.mtp.as_mut().unwrap().hs = last;
    }

    /// The least probability a guess needs to be checked. A failed check costs most of a step where each layer waits for the
    /// host, and much less where the pair runs on the card in one go (`pairs_on_card`).
    fn min_p(&self) -> f32 { self.mtp.as_ref().and_then(|h| h.min_p).unwrap_or(if self.pairs_on_card() { 0.3 } else { 0.7 }) }

    /// The head's greedy guess at the token after `next`, which the trunk has not been fed. None without a head, or
    /// when the head gives its guess less than `min_p`: checking a draft that fails costs most of a step.
    pub fn draft(&mut self, next: u32) -> Option<u32> {
        let min_p = self.min_p();
        self.draft_chain(next, |_| false).first().filter(|g| g.1 >= min_p).map(|g| g.0)
    }

    /// The most drafts a step takes.
    pub fn most_drafts(&self) -> usize {
        let Some(mt) = &self.mtp else { return 0 };
        (1..ROWS).rev().find(|k| self.can_route(1 + k)).unwrap_or(1).min(mt.most)
    }

    /// A reply begins; `by_clock`: the drafts checked may depend on measured times (`drafting.rs`).
    pub fn begin_drafts(&mut self, by_clock: bool) { if let Some(mt) = &mut self.mtp { mt.policy.begin(by_clock); } }

    /// Feed the trunk `next` with as many drafts behind it as pay, at most `left - 1`, and return the logits after `next` and each draft, with the
    /// draft. An error when the card has no room for `next`; without room for the drafts beside it, `next` goes in alone. Without a head this is `step_best_while`,
    /// and `work` is done as there.
    pub fn step_drafts(&mut self, next: u32, left: usize, range: Option<f32>, work: &mut dyn FnMut()) -> Result<(Logits, Vec<(u32, Logits)>)> {
        let mut ran = false;
        let work = &mut || if !std::mem::replace(&mut ran, true) { work() };
        let most = if left > 1 && self.mtp_ready() { self.most_drafts().min(left - 1) } else { 0 };
        // A fixed bound (`STRATA_NEMO_MTP_MIN_P`), or a pair the host runs layer by layer, where one that fails costs most of a step.
        let min_p = self.mtp.as_ref().and_then(|h| h.min_p).or_else(|| (!self.pairs_on_card()).then(|| self.min_p()));
        let t0 = std::time::Instant::now();
        let guesses = if most > 0 && (min_p.is_some() || self.mtp.as_mut().unwrap().policy.ask()) {
            // The card's rows and the head do not both fit in one borrow: the policy steps aside for the chain.
            let policy = std::mem::take(&mut self.mtp.as_mut().unwrap().policy);
            let g = self.draft_chain(next, |ps| ps.len() < most && min_p.map_or_else(|| policy.go_on(ps), |p| ps[ps.len() - 1] >= p));
            self.mtp.as_mut().unwrap().policy = policy;
            g
        } else { vec![] };
        let ps: Vec<f32> = guesses.iter().map(|g| g.1).collect();
        let m = match min_p { Some(p) => ps.iter().take_while(|&&x| x >= p).count(), None => self.mtp.as_ref().map_or(0, |h| h.policy.check(&ps)) };
        let t1 = std::time::Instant::now();
        let ds: Vec<u32> = guesses[..m].iter().map(|g| g.0).collect();
        let rows = if m > 0 { self.verify_all(next, &ds, range, work).ok() } else { None };
        let m = if rows.is_some() { m } else { 0 };
        let out = match rows {
            Some(rows) => { let mut rows = rows.into_iter(); (rows.next().unwrap(), ds.into_iter().zip(rows).collect()) }
            None => {
                self.plain_next = min_p.is_none() && self.mtp.as_ref().is_some_and(|h| h.policy.plain_next() && h.hs.len() + 1 <= WAITING);
                let l = self.step_best_while(next, range, left > 1, work);
                self.plain_next = false;
                (l?, vec![])
            }
        };
        if let Some(h) = &mut self.mtp {
            h.policy.stepped(&ps, m, (t1 - t0).as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3);
            h.chances = ps[..m].iter().copied().collect();
        }
        Ok(out)
    }

    /// Greedy guesses of the head at the tokens after `next` with their probabilities, each on top of the ones before, as long as `more` says so of
    /// the probabilities so far.
    pub fn draft_chain(&mut self, next: u32, more: impl Fn(&[f32]) -> bool) -> Vec<(u32, f32)> {
        let mut out = vec![];
        // One run takes the last rows; those of steps without a draft go before.
        self.head_run_but(ROWS);
        let Some(at) = self.head_state() else { return out };
        self.mtp.as_mut().unwrap().undo = Some(at);
        let (mut t, mut ps) = (next, vec![]);
        loop {
            let from = self.mtp.as_ref().unwrap().done;
            // The first guess comes from the trunk's rows, on the card or on the host. The chain goes on from the head's own row, which only the card
            // keeps, and only from its last run: where the host made the guess before, or the card does not take this one, it ends.
            let (guess, on_card) = match self.head_run_card(t, true) {
                Some(g) => (g, true),
                None if out.is_empty() => (self.head_run(t, true), false),
                None => { self.mtp.as_mut().unwrap().hs.clear(); break; }
            };
            // Only `next` is known to follow the trunk's rows: a draft's own row goes again when the trunk has run it.
            if !out.is_empty() { self.head_cut(from); }
            out.push(guess);
            ps.push(guess.1);
            t = guess.0;
            if !on_card || !more(&ps) { break; }
            self.mtp.as_mut().unwrap().hs = vec![Row::Own];
        }
        if let (Some(rt), Some(d)) = (&self.route, crate::deepseek::mat::dev::get()) { rt.copies_behind_head(&d.lock().unwrap()); }
        out
    }

    /// The head's cache goes back to its first `n` rows.
    fn head_cut(&mut self, n: usize) {
        let (hd, id, il) = (self.cfg.head_dim, self.cfg.idx_dim, self.cfg.n_layer);
        let Some(mt) = &mut self.mtp else { return };
        mt.done = n;
        mt.kv.k.truncate(n * hd);
        mt.kv.v.truncate(n * hd);
        mt.kv.idx.truncate(n * id);
        mt.kv.sparse = None;
        crate::deepseek::mat::rows_cut(&self.layer_rows(il, 0).map(|r| r.0), n);
    }

    /// Feed the trunk `first` and the draft `d` together, remembering the state after `first`. Returns the logits after
    /// `first` and after `d`. `accept` or `rollback` must follow. An error when the card has no room for both tokens' rows:
    /// the model is as before the `draft`.
    pub fn verify(&mut self, first: u32, d: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut rows = self.verify_all(first, &[d], None, &mut || ())?.into_iter().map(|l| match l { Logits::Row(l) => l, Logits::Best(..) => unreachable!() });
        Ok((rows.next().unwrap(), rows.next().unwrap()))
    }

    /// Feed the trunk `first` and the drafts `ds` together. Returns the logits after each, as `step_best` does with `range`; for each draft
    /// that is the token taken, `accept` follows, and then `rollback` unless all were. An error as from `verify`.
    pub fn verify_all(&mut self, first: u32, ds: &[u32], range: Option<f32>, work: &mut dyn FnMut()) -> Result<Vec<Logits>> {
        self.best_range = range.filter(|_| std::env::var_os("STRATA_NEMO_CHECK_MTP").is_none());
        let r = self.verify_rows(first, ds, work);
        self.all_logits = false;
        let (range, bests) = (self.best_range.take(), std::mem::take(&mut self.bests));
        if r.is_err() { self.head_undo(); }
        let rows = r?;
        self.at_row = 0;
        self.near = (0, bests.len());
        if !bests.is_empty() { return Ok(bests.into_iter().enumerate().map(|(t, b)| self.near_or_row(t, b, range.unwrap())).collect()); }
        Ok(rows.chunks_exact(self.out_w.rows).map(|l| Logits::Row(l.to_vec())).collect())
    }

    fn verify_rows(&mut self, first: u32, ds: &[u32], work: &mut dyn FnMut()) -> Result<Vec<f32>> {
        let (p0, toks) = (self.toks.len(), [&[first][..], ds].concat());
        // `STRATA_NEMO_CHECK_MTP`: the same tokens one at a time from this state, to compare them with.
        let want = if std::env::var_os("STRATA_NEMO_CHECK_MTP").is_some() {
            self.rec_to_host();
            self.kv_to_host();
            let pre = self.rec.clone();
            let mut one = vec![];
            for &t in &toks { one.push(self.forward_inner(&[t], true)?); }
            self.rows.clear();
            // The host caches still hold the rows before these tokens: nothing on the device is needed.
            self.kv_dev = false;
            self.cut_back(p0, Some(pre), 0);
            one
        } else { vec![] };
        self.all_logits = true;
        let mut mid = vec![Rec::default(); self.cfg.n_layer];
        let all = self.forward_pair(&toks, true, &mut mid, work)?;
        self.head_take_rows();
        let rec = (!self.on_device).then_some(mid);
        let mt = self.mtp.as_mut().unwrap();
        mt.snap = Some(Snap { p: p0, nt: toks.len(), kept: 1, rec });
        mt.drafts.0 += ds.len();
        for (t, (x, y)) in all.chunks_exact(self.out_w.rows).zip(&want).enumerate() {
            let (n, d) = x.iter().zip(y).fold((0f64, 0f64), |(n, d), (p, q)| (n + ((p - q) as f64).powi(2), d + (*q as f64).powi(2)));
            eprintln!("CHECK verify at {}: rel err {:.2e} (argmax {} vs {})", p0 + t, (n / d.max(1e-30)).sqrt(), crate::ops::argmax(x), crate::ops::argmax(y));
        }
        Ok(all)
    }

    /// The trunk goes back to its first `p` tokens: the token list, the attention caches where they are, and the recurrent
    /// state to `rec`, or to the device's copy `i`.
    fn cut_back(&mut self, p: usize, rec: Option<Vec<Rec>>, i: usize) {
        match rec {
            Some(rec) => (self.rec, self.on_device) = (rec, false),
            None => self.rec_restore(i),
        }
        self.toks.truncate(p);
        // What the card counts as written past here is the draft's.
        self.cut_card_rows(p);
        if self.kv_dev { self.dev_rows = p; return; }
        let (hd, id) = (self.cfg.head_dim, self.cfg.idx_dim);
        for kv in &mut self.kv {
            kv.k.truncate(p * hd);
            kv.v.truncate(p * hd);
            kv.idx.truncate(p * id);
            if let Some(s) = &mut kv.sparse { s.truncate(p); }
        }
    }

    /// The next draft was the token taken.
    pub fn accept(&mut self) {
        let Some(mt) = &mut self.mtp else { return };
        if let Some(p) = mt.chances.pop_front() { mt.policy.outcome(p, true); }
        mt.drafts.1 += 1;
        self.at_row += 1;
        let Some(s) = &mut mt.snap else { return };
        s.kept += 1;
        if s.kept == s.nt { mt.snap = None; }
    }

    /// The next draft is not the token taken: what `rollback` need not mean, which also ends a reply.
    pub fn draft_failed(&mut self) { if let Some(mt) = &mut self.mtp && let Some(p) = mt.chances.pop_front() { mt.policy.outcome(p, false); } }

    /// The next draft was wrong, or the reply ends: the trunk goes back to after the last token of the `verify` that holds and is fed `then`
    /// instead of the draft. Returns the logits after `then` (none without it). An error when the card has no room for `then`: the
    /// model holds what came before it.
    pub fn rollback(&mut self, then: Option<u32>) -> Result<Vec<f32>> {
        let mt = self.mtp.as_mut().unwrap();
        mt.chances.clear();
        let snap = mt.snap.take().expect("nemochonk: rollback without verify");
        // The head has run nothing since: its last pending rows are the drafts'.
        mt.hs.truncate(mt.hs.len() + snap.kept - snap.nt);
        self.cut_back(snap.p + snap.kept, snap.rec, snap.kept - 1);
        let Some(t) = then else { return Ok(vec![]) };
        let logits = self.forward_inner(&[t], true)?;
        self.head_take_rows();
        Ok(logits)
    }
}
