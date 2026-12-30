//! Attention of the own-forward models: MLA, DeepSeek and the lightning indexer.

use super::*;
use crate::backend::{Backend, Buf, GpuTensor};

impl Dev {
    /// Causal attention of `nt` consecutive queries (`q`: `nh` heads of `hd` each) over the f16 rows `k`, `v`
    /// (`nkv` heads a position; the first query sits at row `base`), a query seeing its last `win` keys
    /// (0: all). None when the backend has no kernel for it or the cache is not f16 there.
    pub fn attn_rows(&self, q: &[f32], k: &[u16], v: &[u16], base: usize, nt: usize, nh: usize, nkv: usize, hd: usize, win: usize) -> Option<Vec<f32>> {
        let be = &self.parts.first()?.be;
        if be.kv_words(k.len(), hd) != k.len() { return None; }
        let (b, o) = sections(&self.parts[0], &[4 * q.len(), 2 * k.len(), 2 * v.len(), 4, 4 * q.len()])?;
        be.put(q, &b, 0).ok()?;
        be.put(k, &b, o[1] / 2).ok()?;
        be.put(v, &b, o[2] / 2).ok()?;
        be.put(&[base as i32], &b, o[3] / 4).ok()?;
        let a = |i: usize| b.addr() + o[i] as u64;
        be.attn_prefill_m(a(0), a(1), a(2), 0, a(4), a(3), nt, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), 0, 0, 0, win).ok()?;
        trip();
        be.get(&b, o[4] / 4, q.len()).ok()
    }
    /// Attention of `nt` queries over their own key lists (`Backend::attn_sel`): `idx` holds `idx.len() / nt`
    /// positions a query, `cnt` how many of them count; `k`/`v` are all the f16 rows of the layer.
    pub fn attn_sel(&self, q: &[f32], k: &[u16], v: &[u16], idx: &[u32], cnt: &[i32], nt: usize, nh: usize, nkv: usize, hd: usize) -> Option<Vec<f32>> {
        let be = &self.parts.first()?.be;
        if be.kv_words(k.len(), hd) != k.len() { return None; }
        let (b, o) = sections(&self.parts[0], &[4 * q.len(), 2 * k.len(), 2 * v.len(), 4 * idx.len(), 4 * nt, 4 * q.len()])?;
        be.put(q, &b, 0).ok()?;
        be.put(k, &b, o[1] / 2).ok()?;
        be.put(v, &b, o[2] / 2).ok()?;
        be.put(idx, &b, o[3] / 4).ok()?;
        be.put(cnt, &b, o[4] / 4).ok()?;
        let a = |i: usize| b.addr() + o[i] as u64;
        be.attn_sel(a(0), a(1), a(2), a(3), a(4), a(5), nt, nh, nkv, hd, idx.len() / nt, 1.0 / (hd as f32).sqrt()).ok()?;
        trip();
        be.get(&b, o[5] / 4, q.len()).ok()
    }
    /// `Backend::mla_attn` on the first GPU: `sel` gives each query its `ns` key positions (the first `cnt[t]`
    /// valid); without it query t sees rows 0..cnt[t] of `kc`.
    /// The key rows stay on the card under `key`: rows from `new` on (and any not yet uploaded) go up, the ones
    /// before are taken as unchanged since the last call.
    pub fn mla_attn(&mut self, key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], nh: usize, hd: usize, vd: usize) -> Option<Vec<f32>> {
        self.mla_attn_on(0, key, new, q, kc, sel, cnt, nh, hd, vd)
    }
    /// `mla_attn` on GPU `d`, its key rows kept there.
    pub fn mla_attn_on(&mut self, d: usize, key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], nh: usize, hd: usize, vd: usize) -> Option<Vec<f32>> {
        self.mla_with(d, key, new, q, kc, sel, cnt, nh, hd, vd, |be, b, at, n| be.get(b, at, n).ok())
    }
    pub(in crate::deepseek) fn mla_with<R>(&mut self, d: usize, key: usize, new: usize, q: &[f32],
        kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], nh: usize, hd: usize, vd: usize,
        read: impl FnOnce(&dyn Backend, &Buf, usize, usize) -> Option<R>) -> Option<R> {
        let kaddr = self.rows_on(d, key, new, bytes_of(kc), 2 * hd)?;
        let be = &self.parts[d].be;
        let (nt, idx) = (cnt.len(), sel.map_or(&[][..], |s| s.0));
        let (b, o) = sections(&self.parts[d], &[4 * q.len(), 4 * idx.len().max(1), 4 * nt, 4 * nt * nh * vd])?;
        be.put(q, &b, 0).ok()?;
        if !idx.is_empty() { be.put(idx, &b, o[1] / 4).ok()?; }
        be.put(cnt, &b, o[2] / 4).ok()?;
        let a = |i: usize| b.addr() + o[i] as u64;
        be.mla_attn(a(0), kaddr, if idx.is_empty() { 0 } else { a(1) }, a(2), a(3), nt, nh, hd, vd, sel.map_or(0, |s| s.1), *cnt.iter().max()? as usize, 0, 0, 1.0).ok()?;
        trip();
        read(&**be, &b, o[3] / 4, nt * nh * vd)
    }
    /// DeepSeek-V4.1 attention of one decode token on GPU `d` in one round trip: q = wq_b qr, roped into the
    /// padded query rows of `mla_attn_on` (`cs`: cos, sin of each rope pair at the token's position; times
    /// `scale`, sink dims from vd), attention over the rows `idx` of the key rows under `key`, the output de-roped,
    /// wo_a group by group (`wo_a[g]` reads heads' slice g) and wo_b. None when a matrix is on another GPU or the
    /// backend lacks a kernel.
    pub fn ds_attn_on(&mut self, d: usize, key: usize, new: usize, kc: &[u16], idx: &[u32], qr: &[f32], wq_b: &Mat, wo_a: &[Mat], wo_b: &Mat, cs: &[f32], nh: usize, w: usize, vd: usize, scale: f32) -> Option<Vec<f32>> {
        if std::iter::once(wq_b).chain(wo_a).chain([wo_b]).any(|m| self.part_of(m) != Some(d)) { return None; }
        let (hd, n_rot, og) = (wq_b.rows / nh, cs.len(), wo_a.len());
        let (gsz, r) = (nh * hd / og, wo_a.first()?.rows);
        let kaddr = self.rows_on(d, key, new, bytes_of(kc), 2 * w)?;
        let p = &self.parts[d];
        let (owned, ts) = self.tensors(p, &[&[*wq_b], wo_a, &[*wo_b]])?;
        let be = &p.be;
        let (b, o) = sections(p, &[4 * qr.len(), 4 * nh * hd, 4 * nh * w, 4 * idx.len(), 4, 4 * nh * vd, 4 * nh * hd, 4 * og * r, 4 * wo_b.rows, 4 * n_rot])?;
        let a = |i: usize| b.addr() + o[i] as u64;
        be.put(qr, &b, 0).ok()?;
        be.put(idx, &b, o[3] / 4).ok()?;
        be.put(&[idx.len() as i32], &b, o[4] / 4).ok()?;
        be.put(cs, &b, o[9] / 4).ok()?;
        be.gemv(&ts[0], a(0), a(1)).ok()?;
        be.ds_rope(a(1), hd, a(2), w, nh, nh, hd, w, n_rot, a(9), false, scale, vd).ok()?;
        be.mla_attn(a(2), kaddr, a(3), a(4), a(5), 1, nh, w, vd, idx.len(), idx.len(), 0, 0, 1.0).ok()?;
        be.ds_rope(a(5), vd, a(6), hd, nh, nh, hd, hd, n_rot, a(9), true, 1.0, 0).ok()?;
        for g in 0..og { be.gemv(&ts[1 + g], a(6) + 4 * (g * gsz) as u64, a(7) + 4 * (g * r) as u64).ok()?; }
        be.gemv(&ts[1 + og], a(7), a(8)).ok()?;
        trip();
        let y = be.get(&b, o[8] / 4, wo_b.rows).ok();
        drop(owned);
        y
    }
    /// A whole absorbed MLA attention of a prompt on the first GPU: `q` [t][head][kd] (nope dims, then rope dims,
    /// roped), `kb[h]` (kl x nope) absorbs head h's query, `mla_attn` runs on the cached rows `kc` (hd = kl + rope
    /// a row, scores times `scale`), `vb[h]` (vd x kl) maps head h's output. Returns [t][head][vd]. None when a
    /// matrix is not on that GPU or the backend lacks a kernel.
    pub fn mla_prompt(&mut self, key: usize, new: usize, q: &[f32], kc: &[u16], sel: Option<(&[u32], usize)>, cnt: &[i32], kb: &[Mat], vb: &[Mat], hd: usize, scale: f32) -> Option<Vec<f32>> {
        let (nt, nh, kl, vd) = (cnt.len(), kb.len(), kb.first()?.rows, vb.first()?.rows);
        let kd = q.len() / (nt * nh);
        if kb.iter().chain(vb).any(|m| self.part_of(m) != Some(0) || m.gpu == Some(STAGED)) { return None; }
        let kaddr = self.rows_on_card(key, new, bytes_of(kc), 2 * hd)?;
        let idx = sel.map_or(&[][..], |s| s.0);
        let sz = [4 * q.len(), 4 * nt * nh * hd, 4 * idx.len().max(1), 4 * nt, 4 * nt * nh * kl, 4 * nt * nh * vd];
        // Short of VRAM (the expert cache took it): the two halves of the queries one after the other, as the CPU
        // fallback is far slower. Each query's result does not depend on the others.
        let Some((b, o)) = sections(&self.parts[0], &sz) else {
            if nt < 16 { return None; }
            let (h, ns) = (nt / 2, sel.map_or(0, |s| s.1));
            let mut y = self.mla_prompt(key, new, &q[..h * nh * kd], kc, sel.map(|s| (&s.0[..h * ns], ns)), &cnt[..h], kb, vb, hd, scale)?;
            y.extend(self.mla_prompt(key, new, &q[h * nh * kd..], kc, sel.map(|s| (&s.0[h * ns..], ns)), &cnt[h..], kb, vb, hd, scale)?);
            return Some(y);
        };
        let be = &self.parts[0].be;
        be.put(q, &b, 0).ok()?;
        if !idx.is_empty() { be.put(idx, &b, o[2] / 4).ok()?; }
        be.put(cnt, &b, o[3] / 4).ok()?;
        let a = |i: usize| b.addr() + o[i] as u64;
        let mm = |m: &Mat, x: u64, xs: usize, y: u64, ys: usize| -> Option<()> {
            let w = self.tensor(m.gpu?);
            if nt <= 4 { be.gemvn(w, x, xs, y, ys, nt).ok() } else { be.gemm_dense(w, nt, x, xs, y, ys, 0).ok() }
        };
        // nt <= 4: every (token, head) in one launch; the absorbed query rows are kl apart (`mla_attn` with qp).
        let per_head = |ms: &[Mat]| -> Option<Vec<&GpuTensor>> { (0..nt * nh).map(|j| Some(self.tensor(ms[j % nh].gpu?))).collect() };
        let many = |ms: &[Mat], x: u64, xs: usize, y: u64| nt <= 4 && per_head(ms).and_then(|ws| self.gemv_many(&self.parts[0], &ws, x, xs, 1, y)).is_some();
        if !many(kb, a(0), kd, a(1)) {
            for (h, m) in kb.iter().enumerate() { mm(m, a(0) + 4 * (h * kd) as u64, nh * kd, a(1) + 4 * (h * kl) as u64, nh * kl)?; }
        }
        be.mla_attn(a(1), kaddr, if idx.is_empty() { 0 } else { a(2) }, a(3), a(4), nt, nh, hd, kl, sel.map_or(0, |s| s.1), *cnt.iter().max()? as usize,
                    a(0) + 4 * (kd - (hd - kl)) as u64, kd, scale).ok()?;
        if !many(vb, a(4), kl, a(5)) {
            for (h, m) in vb.iter().enumerate() { mm(m, a(4) + 4 * (h * kl) as u64, nh * kl, a(5) + 4 * (h * vd) as u64, nh * vd)?; }
        }
        trip();
        be.get(&b, o[5] / 4, nt * nh * vd).ok()
    }
    /// The scratch `idx_attn` takes for a decode step of `nt` tokens over at most `keys` keys: its queries and output, which
    /// are in it when they come from the host, and the partial sums of the split attention.
    pub fn attn_scratch(nt: usize, keys: usize, nh: usize, hd: usize, ih: usize, top: usize) -> usize {
        idx_room(nt, keys, ih, top) + 2 * (4 * nt * nh * hd).next_multiple_of(16) + (4 * nt * ih * 128).next_multiple_of(16) + split_bytes(nt, nh, hd, top)
    }
    /// Lightning-indexer scores (`Backend::idx_score`) of `nt` queries over the keys `ik` (f32 rows of `hd`, kept
    /// on the card under `key` as in `rows_on_card`): [t][key].
    pub fn idx_score(&mut self, key: usize, new: usize, ik: &[f32], q: &[f32], w: &[f32], nh: usize, hd: usize) -> Option<Vec<f32>> {
        let kaddr = self.rows_on_card(key, new, bytes_of(ik), 4 * hd)?;
        let be = &self.parts[0].be;
        let (nt, nk) = (w.len() / nh, ik.len() / hd);
        let (b, o) = sections(&self.parts[0], &[4 * q.len(), 4 * w.len(), 4 * nt * nk])?;
        be.put(q, &b, 0).ok()?;
        be.put(w, &b, o[1] / 4).ok()?;
        let a = |i: usize| b.addr() + o[i] as u64;
        be.idx_score(a(0), a(1), kaddr, a(2), nt, nk, nh, hd).ok()?;
        trip();
        be.get(&b, o[2] / 4, nt * nk).ok()
    }
    /// NemoChonk's attention past the indexer's `top` keys with no readback but its output: the scores and the pick
    /// (`Backend::nemo_select`, in blocks of queries that keep the scores under 128 MB) and the attention over the
    /// picked rows (`Backend::attn_sel`), all on the card. `ik` the indexer keys (f32 rows of `id`, kept under
    /// `ikey`), `k`/`v` the cache rows (kept as f16 under `kvkey`), all up to the last position; the rows from `p0` on
    /// are new. `q` [t][nh][hd], `iq` [t][ih][id], `w` [t][ih] already scaled. Returns [t][nh][hd]; None when a
    /// kernel refuses (nothing is changed but the rows on the card).
    #[allow(clippy::too_many_arguments)]
    pub fn idx_attn_rows(&mut self, ikey: usize, kvkey: usize, p0: usize, ik: &[f32], k: &[f32], v: &[f32], q: &[f32], iq: &[f32], w: &[f32], nh: usize, hd: usize, ih: usize, id: usize, top: usize) -> Option<Vec<f32>> {
        self.idx_attn(ikey, kvkey, p0, Keys::Host { ik, k, v, iq, w }, Rows::Host(q), 0, nh, hd, ih, id, top)
    }
    /// `idx_attn_rows` with the queries [t][nh][hd] at device address `q` on the first GPU and the output written to
    /// `out` there, queued: no upload of the queries and no readback. None as there; `q` is not written, so the
    /// host path can read it back.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_attn_rows_dev(&mut self, ikey: usize, kvkey: usize, p0: usize, ik: &[f32], k: &[f32], v: &[f32], q: u64, out: u64, iq: &[f32], w: &[f32], nh: usize, hd: usize, ih: usize, id: usize, top: usize) -> Option<()> {
        if ih == 0 || out == 0 { return None; }
        self.idx_attn(ikey, kvkey, p0, Keys::Host { ik, k, v, iq, w }, Rows::Dev { addr: q, nt: w.len() / ih }, out, nh, hd, ih, id, top).map(|_| ())
    }
    /// `idx_attn_rows_dev` with the chunk's rows still where its projections left them (`src`, see `KvSrc`): they
    /// go into the caches on the card there (`Backend::nemo_kv_rows`), so nothing waits on the host. The host's copy
    /// of the cache comes back on its own (`KvSrc::host`), read once the chunk is through. None as there, with nothing
    /// queued but the rows on the card.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_attn_card(&mut self, ikey: usize, kvkey: usize, p0: usize, nt: usize, src: &KvSrc, q: u64, out: u64, nh: usize, hd: usize, ih: usize, id: usize, top: usize) -> Option<()> {
        if ih == 0 || out == 0 { return None; }
        self.idx_attn(ikey, kvkey, p0, Keys::Card(src), Rows::Dev { addr: q, nt }, out, nh, hd, ih, id, top).map(|_| ())
    }
    /// Only the K, V and indexer-key rows of `idx_attn_card`: rows no query of which is ever read. None where the card lacks
    /// rows before `p0` that `src` has not either.
    #[allow(clippy::too_many_arguments)]
    pub fn kv_rows_card(&mut self, ikey: usize, kvkey: usize, p0: usize, nt: usize, src: &KvSrc, hd: usize, id: usize) -> Option<()> {
        if self.rows_held(ikey).min(self.rows_held(kvkey)) < p0 && (src.ik.len() < p0 * id || src.k.len() < p0 * hd || src.v.len() < p0 * hd) { return None; }
        let nk = p0 + nt;
        let ic = self.rows_up(ikey, p0, p0, nk, src.ik, id, false)? + (4 * p0 * id) as u64;
        let kc = self.rows_up(kvkey, p0, p0, nk, src.k, hd, true)? + (2 * p0 * hd) as u64;
        let vc = self.rows_up(v_key(kvkey), p0, p0, nk, src.v, hd, true)? + (2 * p0 * hd) as u64;
        self.parts[0].be.nemo_kv_rows(src.k_at, src.v_at, src.ik_at, src.nw, src.nb, kc, vc, ic, 0, 0, src.host.unwrap_or([0; 3]), nt, hd, id, 0, src.eps, 1.0).ok()?;
        for key in [ikey, kvkey, v_key(kvkey)] { if let Some(x) = self.kv.get_mut(&key) { x.1 = nk; } }
        Some(())
    }
    #[allow(clippy::too_many_arguments)]
    fn idx_attn(&mut self, ikey: usize, kvkey: usize, p0: usize, keys: Keys, q: Rows, out_at: u64, nh: usize, hd: usize, ih: usize, id: usize, top: usize) -> Option<Vec<f32>> {
        let be = &self.parts.first()?.be;
        // HIP has no `nemo_kv_rows` yet, so its keys come from the host (`Keys::Host`).
        let ok_be = matches!(be.name(), "vulkan" | "cuda") || (be.name() == "hip" && matches!(keys, Keys::Host { .. }));
        if !ok_be || (ih, id, top) != (4, 128, 2048) { return None; }
        let nt = match (&keys, &q) { (Keys::Host { w, .. }, _) => w.len() / ih, (Keys::Card(_), Rows::Dev { nt, .. }) => *nt, _ => return None };
        let nk = p0 + nt;
        let q_ok = match q { Rows::Host(q) => q.len() == nt * nh * hd, Rows::Dev { nt: n, .. } => n == nt };
        if nt == 0 || !q_ok { return None; }
        if let Keys::Host { ik, k, v, iq, .. } = &keys && (ik.len() != nk * id || iq.len() != nt * ih * id || k.len() != nk * hd || v.len() != k.len()) { return None; }
        // The host's rows before the chunk are read only where the card lacks them (a decode token past the prompt
        // finds them all on the card, its host copy stale).
        if let Keys::Card(s) = &keys && self.rows_held(ikey).min(self.rows_held(kvkey)) < p0
            && (s.ik.len() < p0 * id || s.k.len() < p0 * hd || s.v.len() < p0 * hd) { return None; }
        let (kaddr, ka, va) = match &keys {
            Keys::Host { ik, k, v, .. } => {
                let kaddr = self.rows_on_card(ikey, p0, bytes_of(ik), 4 * id)?;
                let (ka, va) = self.kv_rows_f16(kvkey, p0, k, v, hd)?;
                (kaddr, ka, va)
            }
            // The rows before the chunk from the host where the card lacks them (a new or grown buffer), the
            // chunk's own on the card below.
            Keys::Card(s) => {
                // The chunk's own rows count once they are queued below: a refusal before that (no scratch)
                // leaves them to the host, and the next call brings them up from there.
                (self.rows_up(ikey, p0, p0, nk, s.ik, id, false)?, self.rows_up(kvkey, p0, p0, nk, s.k, hd, true)?,
                    self.rows_up(v_key(kvkey), p0, p0, nk, s.v, hd, true)?)
            }
        };
        let (p, row) = (&self.parts[0], nh * hd);
        let block = ((32usize << 20) / nk).max(1).min(nt);
        let piece = PIECE.min(nt);
        // The queries and the output need room here only when they come from and go to the host, the indexer
        // queries only when they come from there.
        let qo = if matches!(q, Rows::Host(_)) { 4 * piece * row } else { 0 };
        let iqb = if let Keys::Host { iq, .. } = &keys { 4 * iq.len() } else { 0 };
        // A decode token's attention goes in chunks of keys side by side (`Backend::attn_sel_split`, Basalt's
        // decode split): one query as one workgroup leaves most of the card idle.
        let split = if nt <= SPLIT_ROWS { SPLIT_CHUNK } else { 0 };
        let (b, o) = sections(p, &[iqb, 4 * nt * ih, 4 * nt * top, 4 * nt, 4 * block * nk, qo, qo, split_bytes(nt, nh, hd, top)])?;
        let a = |i: usize| b.addr() + o[i] as u64;
        let iqa = match &keys {
            Keys::Host { iq, w, .. } => {
                p.be.put(iq, &b, 0).ok()?;
                p.be.put(w, &b, o[1] / 4).ok()?;
                a(0)
            }
            Keys::Card(s) => {
                let h = |i: usize| s.host.map_or(0, |h| h[i]);
                p.be.nemo_kv_rows(s.k_at, s.v_at, s.ik_at, s.nw, s.nb, ka + (2 * p0 * hd) as u64, va + (2 * p0 * hd) as u64, kaddr + (4 * p0 * id) as u64,
                    s.w_at, a(1), [h(0), h(1), h(2)], nt, hd, id, ih, s.eps, s.wscale).ok()?;
                for key in [ikey, kvkey, v_key(kvkey)] { if let Some(x) = self.kv.get_mut(&key) { x.1 = nk; } }
                s.iq_at
            }
        };
        // A query that sees at most `top` keys keeps them all (`nemo_select`).
        let cnt: Vec<i32> = (0..nt).map(|i| (p0 + i + 1).min(top) as i32).collect();
        p.be.put(&cnt, &b, o[3] / 4).ok()?;
        for s0 in (0..nt).step_by(block) {
            let m = block.min(nt - s0);
            p.be.nemo_select(iqa + (4 * s0 * ih * id) as u64, a(1) + (4 * s0 * ih) as u64, kaddr, a(4), a(2) + (4 * s0 * top) as u64, m, p0 + s0 + m, 1.0).ok()?;
        }
        let mut out = Vec::new();
        for t0 in (0..nt).step_by(piece) {
            let m = piece.min(nt - t0);
            let (qa, oa) = match q {
                Rows::Host(q) => {
                    p.be.put(&q[t0 * row..(t0 + m) * row], &b, o[5] / 4).ok()?;
                    (a(5), a(6))
                }
                Rows::Dev { addr, .. } => (addr + (4 * t0 * row) as u64, out_at + (4 * t0 * row) as u64),
            };
            let (ia, ca, scale) = (a(2) + (4 * t0 * top) as u64, a(3) + (4 * t0) as u64, 1.0 / (hd as f32).sqrt());
            if split == 0 || p.be.attn_sel_split(qa, ka, va, ia, ca, oa, a(7), m, nh, 1, hd, top, scale, split).is_err() {
                p.be.attn_sel(qa, ka, va, ia, ca, oa, m, nh, 1, hd, top, scale).ok()?;
            }
            if let Rows::Host(_) = q {
                trip();
                out.extend(p.be.get::<f32>(&b, o[6] / 4, m * row).ok()?);
            }
        }
        Some(out)
    }
}
