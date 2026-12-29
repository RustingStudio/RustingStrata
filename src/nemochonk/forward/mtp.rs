//! The MTP head of NemoChonk (llama.cpp `llama_model_nemochonk::graph::build_mtp`). A row of the head joins the
//! embedding of token t+1 and the normed trunk row of token t (`eh_proj`), runs one attention layer with its own K/V and
//! indexer cache and one MoE FFN, and its logits guess token t+2. It has no stream mixing and no recurrent layer.
//!
//! The head's cache holds one row per trunk position. A row is added once the token after its position is known, so the
//! trunk row of the last fed token waits in `hs` until `draft` gets that token.
//!
//! A draft is checked by feeding the trunk the token and the draft together (`verify`). The recurrent state cannot be
//! cut back, so a copy of it after the token is kept, on the device when the trunk runs there. `rollback` goes back to
//! that copy and feeds the token that takes the draft's place.
use super::*;

/// Weights and cache of the head, a layer index after the trunk's last.
pub(super) struct Head<'a> {
    /// Attention and MoE FFN of the head, with no stream weights (`Hc` empty).
    pub layer: Layer<'a>,
    pub(super) eh_proj: Mat<'a>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    shared_norm: Vec<f32>,
    /// The cache rows on the host: the first ones of the `done`. Drafts on the card leave theirs there only (`head_to_host`).
    pub(super) kv: Kv,
    /// Rows of the cache: the head has run positions `0..done`.
    pub(super) done: usize,
    /// Trunk rows of positions `done..` (the last fed token's is the last).
    pub(super) hs: Vec<Vec<f32>>,
    snap: Option<Snap>,
    /// The head before the last `draft`, until the trunk is fed (`head_undo`).
    undo: Option<HeadAt>,
    /// Drafts checked and accepted.
    pub drafts: (usize, usize),
    /// Trunk tokens seen before drafting starts (`STRATA_NEMO_MTP_MIN_CTX`, default 0).
    min_ctx: usize,
    /// The least probability of a draft worth checking (`STRATA_NEMO_MTP_MIN_P`, default 0.7).
    min_p: f32,
    /// Heap bytes of MXFP8 repacks the head's `Mat`s point into.
    _repacked: Vec<Box<[u8]>>,
}

/// The trunk after the first token of a `verify`: its position, and the recurrent layers unless the device keeps them.
struct Snap { p: usize, rec: Option<Vec<Rec>> }

/// Where the head stands: the rows it has run and its pending trunk rows (`Head::done`, `Head::hs`).
#[derive(Clone)]
pub(super) struct HeadAt { done: usize, hs: Vec<Vec<f32>> }

impl Head<'_> {
    /// The head's layer and norms on the card, for `NemoDev`: a layer that reads and writes the first stream only.
    pub fn dev(&self, d: &crate::deepseek::mat::dev::Dev) -> Option<(super::super::dev::DevLayer, super::super::dev::DevHead)> {
        use super::super::dev::{self as nd, DevFfn, DevHc, DevHead, DevKv, DevLayer};
        let up = |v: &[f32]| nd::upload(d, v);
        let Mixer::Attn { k_norm, q_norm, .. } = &self.layer.mixer else { return None };
        let Some((norm, _, Ffn::Moe { pre_norm, bias, routed_norm, .. })) = &self.layer.ffn else { return None };
        // Its cache rows are those of the prompt path at any length (`mix_attn_card`), none of `CTX` here.
        let kv = DevKv { kc: nd::zeros(d, 1)?, vc: nd::zeros(d, 1)?, ic: nd::zeros(d, 1)?, nw: up(&k_norm.0)?, nb: up(&k_norm.1)?, qw: up(&q_norm.0)?, qb: up(&q_norm.1)? };
        let ffn = DevFfn { norm: up(norm)?, hc: DevHc::one(d)?, route: Some((up(&[1.0, 0.0, 0.0])?, up(pre_norm)?)), rnorm: Some(up(routed_norm)?), bias: Some(up(bias)?) };
        Some((DevLayer { attn_norm: up(&self.layer.attn_norm)?, attn_hc: DevHc::one(d)?, ffn: Some(ffn), kv: Some(kv) },
              DevHead { enorm: up(&self.enorm)?, hnorm: up(&self.hnorm)?, norm: up(&self.shared_norm)?, first: up(&[1.0, 0.0, 0.0])?, pick: nd::zeros(d, 4)? }))
    }
    pub fn reset(&mut self) {
        self.kv = Kv::default();
        (self.done, self.snap, self.undo) = (0, None, None);
        self.hs.clear();
    }
}

/// The greedy guess of the head's logits and its probability by them.
pub(super) fn sure(logits: &[f32]) -> (u32, f32) {
    let best = crate::ops::argmax(logits);
    (best as u32, 1.0 / logits.iter().map(|&x| (x - logits[best]).exp()).sum::<f32>())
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
        let layer = Layer {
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
        let packs = packs.into_inner();
        packs.report("nemochonk MTP head");
        let min_ctx = std::env::var("STRATA_NEMO_MTP_MIN_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let min_p = std::env::var("STRATA_NEMO_MTP_MIN_P").ok().and_then(|v| v.parse().ok()).unwrap_or(0.7);
        let head = Head {
            layer,
            eh_proj,
            enorm: v("nextn.enorm.weight")?,
            hnorm: v("nextn.hnorm.weight")?,
            shared_norm: v("nextn.shared_head_norm.weight")?,
            kv: Kv::default(), done: 0, hs: vec![], snap: None, undo: None, drafts: (0, 0),
            min_ctx, min_p,
            _repacked: packs.boxes,
        };
        anyhow::ensure!(head.eh_proj.cols == 2 * self.cfg.n_embd && head.eh_proj.rows == self.cfg.n_embd, "MTP eh_proj is {}x{}", head.eh_proj.rows, head.eh_proj.cols);
        self.mtp = Some(head);
        // The head's experts as the trunk's: both layouts run, but only equal shapes exchange slots of the cache.
        if self.down_by_column() {
            let il = self.cfg.n_layer;
            let c = column_homes(g, &mut [(il, &mut self.mtp.as_mut().unwrap().layer)], self.cfg.n_expert);
            self.columns.retain(|&a| g.tensors.get(&format!("blk.{il}.ffn_down_exps.weight")).is_none_or(|t| g.bytes(t).as_ptr() as usize != a));
            self.columns.extend(c.moved);
            self._homes.extend(c.mem);
        }
        self.pins.extend(pin_experts(g, &self.columns));
        Ok(())
    }

    pub fn has_mtp(&self) -> bool { self.mtp.is_some() }

    /// Whether the trunk has seen enough tokens for the head to draft (`STRATA_NEMO_MTP_MIN_CTX`).
    pub fn mtp_ready(&self) -> bool {
        self.mtp.as_ref().is_some_and(|h| self.toks.len() >= h.min_ctx)
    }

    /// Drafts checked and accepted so far.
    pub fn drafts(&self) -> (usize, usize) { self.mtp.as_ref().map_or((0, 0), |h| h.drafts) }

    /// Run the head over its pending rows with the tokens that follow them (`next` after the last). Logits of the last
    /// row when `want`. Without it the rows only leave their cache rows: the head is one layer, so nothing reads what
    /// its attention and its experts make of them.
    fn head_run(&mut self, next: u32, want: bool) -> Vec<f32> {
        self.head_to_host();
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
            rms_norm_w(h, &mt.hnorm, eps, &mut x[n..]);
            x
        }).collect();
        let xs: Vec<Vec<f32>> = matvec_rows(&mt.eh_proj, &rows_of(&joined)).chunks_exact(n).map(|c| c.to_vec()).collect();
        let curs = norm(&xs, &mt.layer.attn_norm);
        let mut kv = std::mem::take(&mut self.mtp.as_mut().unwrap().kv);
        if !want {
            let Mixer::Attn { k, v, idx_k, .. } = &self.layer_at(il).mixer else { unreachable!() };
            let p = proj(&[k, v, idx_k], &rows_of(&curs));
            self.kv_extend(il, &mut kv, &p[0], &p[1], &p[2], rows);
            let mt = self.mtp.as_mut().unwrap();
            mt.kv = kv;
            mt.done += rows;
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
        let last: Vec<f32> = res[rows - 1].iter().zip(&f[rows - 1]).map(|(a, b)| a + b).collect();
        let mut cur = vec![0f32; n];
        rms_norm_w(&last, &mt.shared_norm, eps, &mut cur);
        let mut logits = vec![0f32; self.out_w.rows];
        self.out_w.matvec(&cur, &mut logits);
        logits
    }

    /// The head's cache rows that drafts on the card left there only come to the host.
    pub(super) fn head_to_host(&mut self) {
        let (hd, id, il) = (self.cfg.head_dim, self.cfg.idx_dim, self.cfg.n_layer);
        let (ikey, kvkey) = (self.card_key(il, 1), self.card_key(il, 0));
        let Some(mt) = self.mtp.as_mut().filter(|h| h.kv.k.len() < h.done * hd) else { return };
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let (k, v, idx) = d.kv_rows_back(ikey, kvkey, mt.kv.k.len() / hd, mt.done, hd, id).expect("nemochonk: read back the head's K/V rows");
        mt.kv.k.extend(k);
        mt.kv.v.extend(v);
        mt.kv.idx.extend(idx);
    }

    /// Hand the head the trunk rows of the last forward.
    fn head_take_rows(&mut self) {
        if let Some(mt) = &mut self.mtp { mt.hs.append(&mut self.rows); mt.undo = None; }
    }

    pub(super) fn head_state(&self) -> Option<HeadAt> { self.mtp.as_ref().map(|h| HeadAt { done: h.done, hs: h.hs.clone() }) }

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
        let t0 = std::time::Instant::now();
        self.head_take_rows();
        let Some(mt) = &mut self.mtp else { return };
        let Some(last) = mt.hs.pop() else { return };
        let mut hs = std::mem::take(&mut mt.hs);
        while !hs.is_empty() {
            let rest = hs.split_off(hs.len().min(MIN_CHUNK));
            self.mtp.as_mut().unwrap().hs = hs;
            self.head_run(0, false);
            hs = rest;
        }
        let mt = self.mtp.as_mut().unwrap();
        mt.hs.push(last);
        if std::env::var_os("STRATA_DS_PROF").is_some() { eprintln!("PROF head's cache to {} rows: {:.1} ms", mt.done, t0.elapsed().as_secs_f64() * 1e3); }
    }

    /// The head's greedy guess at the token after `next`, which the trunk has not been fed. None without a head, or
    /// when the head gives its guess less than `min_p`: checking a draft that fails costs most of a step.
    pub fn draft(&mut self, next: u32) -> Option<u32> {
        let at = self.head_state()?;
        self.mtp.as_mut()?.undo = Some(at);
        let (best, p) = match self.draft_route(next) {
            Some(x) => x,
            None => sure(&self.head_run(next, true)),
        };
        (p >= self.mtp.as_ref()?.min_p).then_some(best)
    }

    /// Feed the trunk `first` and the draft `d` together, remembering the state after `first`. Returns the logits after
    /// `first` and after `d`. `accept` or `rollback` must follow. An error when the card has no room for both tokens' rows:
    /// the model is as before the `draft`.
    pub fn verify(&mut self, first: u32, d: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        let r = self.verify_pair(first, d);
        self.all_logits = false;
        if r.is_err() { self.head_undo(); }
        r
    }

    fn verify_pair(&mut self, first: u32, d: u32) -> Result<(Vec<f32>, Vec<f32>)> {
        let p0 = self.toks.len();
        // `STRATA_NEMO_CHECK_MTP`: the same two tokens one at a time from this state, to compare the pair with.
        let want = if std::env::var_os("STRATA_NEMO_CHECK_MTP").is_some() {
            self.rec_to_host();
            self.kv_to_host();
            let pre = self.rec.clone();
            let a = self.forward_inner(&[first], true)?;
            let b = self.forward_inner(&[d], true);
            self.rows.clear();
            // The host caches still hold the rows before the pair: nothing on the device is needed.
            self.kv_dev = false;
            self.cut_back(p0, Some(pre));
            Some((a, b?))
        } else { None };
        self.all_logits = true;
        let mut mid = vec![Rec::default(); self.cfg.n_layer];
        let mut both = self.forward_pair(&[first, d], true, &mut mid)?;
        self.head_take_rows();
        let rec = (!self.on_device).then_some(mid);
        let mt = self.mtp.as_mut().unwrap();
        mt.snap = Some(Snap { p: p0 + 1, rec });
        mt.drafts.0 += 1;
        let l1 = both.split_off(self.out_w.rows);
        if let Some((a, b)) = want {
            let rel = |x: &[f32], y: &[f32]| {
                let (n, d) = x.iter().zip(y).fold((0f64, 0f64), |(n, d), (p, q)| (n + ((p - q) as f64).powi(2), d + (*q as f64).powi(2)));
                (n / d.max(1e-30)).sqrt()
            };
            let am = crate::ops::argmax;
            eprintln!("CHECK verify at {p0}: rel err {:.2e} (argmax {} vs {}), {:.2e} (argmax {} vs {})", rel(&both, &a), am(&both), am(&a), rel(&l1, &b), am(&l1), am(&b));
        }
        Ok((both, l1))
    }

    /// The trunk goes back to its first `p` tokens: the token list, the attention caches where they are, and the recurrent
    /// state to `rec`, or to the device's copy.
    fn cut_back(&mut self, p: usize, rec: Option<Vec<Rec>>) {
        match rec {
            Some(rec) => (self.rec, self.on_device) = (rec, false),
            None => self.rec_restore(),
        }
        self.toks.truncate(p);
        // As in `restore`: what the card counts as written past here is the draft's.
        crate::deepseek::mat::rows_cut(&self.card_keys(), p);
        if self.kv_dev { self.dev_rows = p; return; }
        let (hd, id) = (self.cfg.head_dim, self.cfg.idx_dim);
        // Rows the device route left on the card: those up to `p` count, unless the host has them all.
        self.card_rows = self.card_rows.min(p);
        if self.kv.iter().enumerate().all(|(il, kv)| self.cfg.recurrent(il) || kv.k.len() >= p * hd) { self.kv_card = false; }
        for kv in &mut self.kv {
            kv.k.truncate(p * hd);
            kv.v.truncate(p * hd);
            kv.idx.truncate(p * id);
            if let Some(s) = &mut kv.sparse { s.truncate(p); }
        }
    }

    /// The draft was the token taken.
    pub fn accept(&mut self) {
        if let Some(mt) = &mut self.mtp { mt.snap = None; mt.drafts.1 += 1; }
    }

    /// The draft was wrong, or the reply ends: the trunk goes back to after `verify`'s first token and is fed `then` instead
    /// of the draft. Returns the logits after `then` (none without it). An error when the card has no room for `then`: the
    /// model holds what came before it.
    pub fn rollback(&mut self, then: Option<u32>) -> Result<Vec<f32>> {
        let mt = self.mtp.as_mut().unwrap();
        let snap = mt.snap.take().expect("nemochonk: rollback without verify");
        // The head has run nothing since: its last pending row is the draft's.
        mt.hs.pop();
        self.cut_back(snap.p, snap.rec);
        let Some(t) = then else { return Ok(vec![]) };
        let logits = self.forward_inner(&[t], true)?;
        self.head_take_rows();
        Ok(logits)
    }
}
