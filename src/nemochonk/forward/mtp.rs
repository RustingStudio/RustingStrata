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
    eh_proj: Mat<'a>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    shared_norm: Vec<f32>,
    kv: Kv,
    /// Rows in `kv`: the head has run positions `0..done`.
    done: usize,
    /// Trunk rows of positions `done..` (the last fed token's is the last).
    hs: Vec<Vec<f32>>,
    snap: Option<Snap>,
    /// The head before the last `draft`, until the trunk is fed (`head_undo`).
    undo: Option<HeadAt>,
    /// Drafts checked and accepted.
    pub drafts: (usize, usize),
    /// Trunk tokens seen before drafting starts (`STRATA_NEMO_MTP_MIN_CTX`, default 0).
    min_ctx: usize,
    /// The least probability of a draft worth checking (`STRATA_NEMO_MTP_MIN_P`; `NemoModel::min_p`).
    min_p: Option<f32>,
    /// Its buffers for a draft on the card (`head_run_card`).
    dev: Option<super::super::dev::HeadDev>,
    /// Heap bytes of MXFP8 repacks the head's `Mat`s point into.
    _repacked: Vec<Box<[u8]>>,
}

/// The trunk after the first token of a `verify`: its position, and the recurrent layers unless the device keeps them.
struct Snap { p: usize, rec: Option<Vec<Rec>> }

/// Where the head stands: the rows it has run and its pending trunk rows (`Head::done`, `Head::hs`).
#[derive(Clone)]
pub(super) struct HeadAt { done: usize, hs: Vec<Vec<f32>> }

impl Head<'_> {
    pub fn reset(&mut self) {
        self.kv = Kv::default();
        (self.done, self.snap, self.undo) = (0, None, None);
        self.hs.clear();
    }
}

/// The head's norms and buffers on the card, made at the first use.
fn head_dev(mt: &mut Head, d: &crate::deepseek::mat::dev::Dev, cfg: &NemoConfig) -> Option<()> {
    use super::super::dev::{HeadDev, ROWS, upload, zeros};
    if mt.dev.is_some() { return Some(()); }
    let Mixer::Attn { q_norm, k_norm, .. } = &mt.layer.mixer else { return None };
    let Some((ffn_norm, _, Ffn::Moe { pre_norm, bias, routed_norm, .. })) = &mt.layer.ffn else { return None };
    let up = |v: &[f32]| upload(d, v);
    mt.dev = Some(HeadDev {
        enorm: up(&mt.enorm)?, hnorm: up(&mt.hnorm)?, attn_norm: up(&mt.layer.attn_norm)?, ffn_norm: up(ffn_norm)?, pre_norm: up(pre_norm)?,
        routed_norm: up(routed_norm)?, shared_norm: up(&mt.shared_norm)?, bias: up(bias)?, k_norm: (up(&k_norm.0)?, up(&k_norm.1)?), q_norm: (up(&q_norm.0)?, up(&q_norm.1)?),
        joined: zeros(d, 2 * cfg.n_embd * ROWS)?, res: zeros(d, cfg.n_embd * ROWS)?,
        kvh: d.parts[0].be.alloc_host_mapped(4 * ROWS * (2 * cfg.head_dim + cfg.idx_dim)).ok()?.map(|(b, p)| (b, p as usize))?,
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
        let min_p = std::env::var("STRATA_NEMO_MTP_MIN_P").ok().and_then(|v| v.parse().ok());
        let head = Head {
            layer,
            eh_proj,
            enorm: v("nextn.enorm.weight")?,
            hnorm: v("nextn.hnorm.weight")?,
            shared_norm: v("nextn.shared_head_norm.weight")?,
            kv: Kv::default(), done: 0, hs: vec![], snap: None, undo: None, drafts: (0, 0),
            min_ctx, min_p, dev: None,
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

    /// Run the head over its pending rows with the tokens that follow them (`next` after the last). Logits of the last
    /// row when `want`.
    fn head_run(&mut self, next: u32, want: bool) -> Vec<f32> {
        if let Some(logits) = self.head_run_card(next, want) { return logits; }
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
    fn head_run_card(&mut self, next: u32, want: bool) -> Option<Vec<f32>> {
        use super::super::dev::{ROWS, together};
        use crate::deepseek::mat::dev::{self, STAGED};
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
        let src = nd.head_in(&d, h, &mt.eh_proj, [k, v, idx_k, q, idx_q, idx_w], &embs, &mt.hs.concat(), want, dims, cfg.eps, cfg.norm_eps, (&mt.kv.k, &mt.kv.v, &mt.kv.idx))
            .expect("nemochonk: MTP head input on the card");
        let logits = if let Some(m) = m {
            d.idx_attn_card(keys.0, keys.1, done, rows, &src, nd.q.addr(), nd.att.addr(), dims.nh, hd, dims.ih, id, dims.top).expect("nemochonk: MTP head attention on the card");
            nd.head_mid(&d, h, o, rows, cfg.eps).expect("nemochonk: MTP head FFN input");
            let rt = self.route.as_mut().unwrap();
            if rt.overwritten(m) { rt.flush_pending(&mut d).expect("nemochonk: settle pending expert admission"); }
            rt.sync_tables(&d).expect("nemochonk: expert tables");
            let seq = rt.begin_step(&d, 1);
            let (xr, xs) = nd.router_input();
            together(&d, || rt.route_gemvs(&d, gate_inp, lat_down, xr, xs)).expect("nemochonk: MTP head router");
            rt.route(&d, m, h.bias.addr(), cfg.weights_scale, seq).expect("nemochonk: MTP head expert lookup");
            for step in 0..4 {
                together(&d, || { nd.moe_shared(&d, None, up_sh, down_sh, 1, step, RELU_CLAMP, cfg.eps)?; rt.experts(&d, m, step, RELU_CLAMP) }).expect("nemochonk: MTP head experts");
            }
            rt.issue_pending(&d, m);
            loop {
                rt.combine(&d, nd.sums.addr(), m, seq, h.routed_norm.addr(), cfg.eps).expect("nemochonk: MTP head combine");
                let y = nd.head_out(&d, h, lat_up, &self.out_w, rows, cfg.eps).expect("nemochonk: MTP head output");
                // The combine gave up waiting for the CPU: it runs again with the answer.
                if !d.parts[0].be.stalled() { break y; }
                rt.resume(&mut d);
            }
        } else {
            d.kv_rows_card(keys.0, keys.1, done, rows, &src, hd, id).expect("nemochonk: MTP head rows on the card");
            // The host's copy is read below.
            d.parts[0].be.sync().expect("nemochonk: MTP head rows");
            vec![]
        };
        if m.is_some() { count(|r| r.head_drafts += 1); }
        drop(d);
        let mapped = |at: usize, n: usize| -> &[f32] {
            // SAFETY: inside `kvh`, which the card wrote before the wait above, and nothing writes until the next call.
            unsafe { std::slice::from_raw_parts((h.kvh.1 as *const f32).add(at), n) }
        };
        mt.kv.k.extend_from_slice(mapped(0, rows * hd));
        mt.kv.v.extend_from_slice(mapped(ROWS * hd, rows * hd));
        mt.kv.idx.extend_from_slice(mapped(2 * ROWS * hd, rows * id));
        mt.done += rows;
        mt.hs.clear();
        Some(logits)
    }

    /// The head's rows for a prompt chunk of `nt` tokens at `p0` whose streams are still in `c`: those pending and the chunk's but
    /// the last, which waits for its token. Only their K, V and indexer keys, which is all that later rows read of them; they
    /// come to `kv` through `kvh`, and from there to the card's cache with the next draft. None, with nothing changed, where the
    /// card does not take it.
    pub(super) fn head_rows_chunk(&mut self, nd: &super::super::dev::NemoDev, c: &super::super::dev::ChunkDev, p0: usize, nt: usize) -> Option<()> {
        use crate::deepseek::mat::dev::{self, STAGED};
        let cfg = self.cfg.clone();
        let (n, hd, id, na) = (cfg.n_embd, cfg.head_dim, cfg.idx_dim, self.layers.iter().filter(|l| matches!(l.mixer, Mixer::Attn { .. })).count());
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
            b.put(&mt.hs.concat(), &c.cur, 0).ok()?;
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
        mt.hs = vec![last];
        count(|r| r.head_rows += total as u64);
        Some(())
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
        self.mtp.as_mut().unwrap().hs.push(last);
    }

    /// The least probability a guess needs to be checked. A failed check costs most of a step where each layer waits for the
    /// host, and much less where the pair runs on the card in one go (`pairs_on_card`).
    fn min_p(&self) -> f32 { self.mtp.as_ref().and_then(|h| h.min_p).unwrap_or(if self.pairs_on_card() { 0.3 } else { 0.7 }) }

    /// The head's greedy guess at the token after `next`, which the trunk has not been fed. None without a head, or
    /// when the head gives its guess less than `min_p`: checking a draft that fails costs most of a step.
    pub fn draft(&mut self, next: u32) -> Option<u32> {
        let at = self.head_state()?;
        self.mtp.as_mut()?.undo = Some(at);
        let logits = self.head_run(next, true);
        let best = crate::ops::argmax(&logits);
        // The probability of the guess, by the head's own logits.
        // What 30 nats below the best adds is lost in the sum's rounding, and most tokens are.
        let p = 1.0 / logits.iter().filter(|&&x| x > logits[best] - 30.0).map(|&x| (x - logits[best]).exp()).sum::<f32>();
        (p >= self.min_p()).then_some(best as u32)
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
