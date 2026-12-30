//! The MTP drafter of the resident decode (llama.cpp's `gemma4-assistant`): four small dense layers that guess the tokens
//! after the next one. It has no K/V of its own: its sliding layers attend to the cache of the target's last sliding
//! layer and its full layer to that of the target's last layer. Its input joins the target's embedding of a token with
//! the target's normed output row of the token before it, and it returns a row like that one for the next draft.
//!
//! Every draft of a round runs at the position of the token it starts from, which the target has not been fed: the keys
//! end one row before it.
use super::{GpuG4, STEP_ROWS, up_t, up_v};
use crate::backend::{Backend, Buf, GpuTensor, att_gqa_min};
use crate::deepseek::mat::{Mat, vec_f32};
use crate::gemma4::forward::Gemma4Model;
use crate::gguf::Gguf;
use anyhow::{Context, Result, ensure};

/// Candidates a draft's probability is taken over, as llama.cpp's drafts.
const TOP: usize = 10;

struct DLayer {
    swa: bool,
    attn_norm: Buf,
    q_norm: Buf,
    wq: GpuTensor,
    wo: GpuTensor,
    post_attn_norm: Buf,
    ffn_norm: Buf,
    gate: GpuTensor,
    up: GpuTensor,
    down: GpuTensor,
    post_ffw_norm: Buf,
    out_scale: f32,
}

pub(super) struct Drafter {
    n: usize,
    nff: usize,
    eps: f32,
    /// Rope pairs that turn in the full layer.
    rot: usize,
    layers: Vec<DLayer>,
    pre: GpuTensor,
    post: GpuTensor,
    out: GpuTensor,
    out_norm: Buf,
    /// i32 [position, 0]; [last key position, 0]; [its cache row, 0] in a compacted sliding layer
    step: Buf, last: Buf, last_row: Buf,
    /// The input: the token's embedding, then the hidden row.
    xh: Buf,
    x: Buf, xn: Buf, tmp: Buf, tmp2: Buf, g: Buf, u: Buf, logits: Buf,
}

impl Drafter {
    /// The drafter in `g` for the target `m`, uploaded with its scratch.
    pub fn new(be: &dyn Backend, g: &Gguf, m: &Gemma4Model) -> Result<Drafter> {
        let c = &m.cfg;
        let arch = g.get("general.architecture")?.as_str().unwrap_or("");
        ensure!(arch == "gemma4-assistant", "'{arch}' is not a Gemma 4 MTP drafter (gemma4-assistant)");
        let u = |s: &str| -> Result<usize> { let k = format!("{arch}.{s}"); Ok(g.get(&k)?.as_u64().context(k)? as usize) };
        let (n, nff, nl) = (u("embedding_length")?, u("feed_forward_length")?, u("block_count")?);
        ensure!(u("embedding_length_out")? == c.n_embd, "the drafter is for a model of width {}, not {}", u("embedding_length_out")?, c.n_embd);
        ensure!(u("attention.sliding_window")? == c.window && u("attention.head_count")? == c.n_head
            && u("attention.key_length")? == c.hd_full && u("attention.key_length_swa")? == c.hd_swa, "the drafter's attention does not fit this model");
        ensure!(m.n_run() == c.n_layer && c.n_layer >= 2 && c.swa[c.n_layer - 2] && !c.swa[c.n_layer - 1],
            "drafts need the whole model, ending in a sliding and a full layer");
        let base = |s: &str| -> Result<f32> { let k = format!("{arch}.rope.{s}"); g.get(&k)?.as_f32().context(k) };
        ensure!(base("freq_base")? == c.base_full && base("freq_base_swa")? == c.base_swa, "the drafter's rope does not fit this model");
        let swa: Vec<bool> = g.get(&format!("{arch}.attention.sliding_window_pattern"))?.as_arr().context("sliding_window_pattern")?.iter()
            .map(|v| v.as_u64().map(|b| b != 0).context("sliding_window_pattern")).collect::<Result<_>>()?;
        ensure!(swa.len() == nl, "sliding_window_pattern has {} entries for {nl} layers", swa.len());
        let eps = g.get(&format!("{arch}.attention.layer_norm_rms_epsilon"))?.as_f32().context("layer_norm_rms_epsilon")?;
        let freqs = vec_f32(g, "rope_freqs.weight")?;
        let rot = freqs.iter().take_while(|&&f| f == 1.0).count();
        ensure!(freqs.len() == c.hd_full / 2 && freqs[rot..].iter().all(|&f| f >= 1e20), "rope_freqs is not 1 up to a pair and huge after it");
        let t = |name: String, rows: usize, cols: usize| -> Result<GpuTensor> {
            let w = Mat::load_host(g, &name)?;
            ensure!((w.rows, w.cols) == (rows, cols), "{name} is {} x {}, not {rows} x {cols}", w.rows, w.cols);
            up_t(be, &w)
        };
        let layers = swa.iter().enumerate().map(|(il, &swa)| {
            let qw = c.n_head * if swa { c.hd_swa } else { c.hd_full };
            let m = |s: &str, rows: usize, cols: usize| t(format!("blk.{il}.{s}.weight"), rows, cols);
            let v = |s: &str| up_v(be, &vec_f32(g, &format!("blk.{il}.{s}.weight"))?);
            Ok(DLayer {
                swa,
                attn_norm: v("attn_norm")?, q_norm: v("attn_q_norm")?, wq: m("attn_q", qw, n)?, wo: m("attn_output", n, qw)?,
                post_attn_norm: v("post_attention_norm")?, ffn_norm: v("ffn_norm")?,
                gate: m("ffn_gate", nff, n)?, up: m("ffn_up", nff, n)?, down: m("ffn_down", n, nff)?,
                post_ffw_norm: v("post_ffw_norm")?, out_scale: vec_f32(g, &format!("blk.{il}.layer_output_scale.weight"))?[0],
            })
        }).collect::<Result<Vec<_>>>()?;
        let z = |n: usize| be.zeros::<f32>(n);
        let zi = || be.zeros::<i32>(2);
        Ok(Drafter {
            n, nff, eps, rot, layers,
            pre: t("nextn.pre_projection.weight".into(), n, 2 * c.n_embd)?,
            post: t("nextn.post_projection.weight".into(), c.n_embd, n)?,
            out: t("token_embd.weight".into(), c.n_vocab, n)?,
            out_norm: up_v(be, &vec_f32(g, "output_norm.weight")?)?,
            step: zi()?, last: zi()?, last_row: zi()?,
            xh: z(2 * c.n_embd)?, x: z(n)?, xn: z(n)?, tmp: z(n)?, tmp2: z(n)?, g: z(nff)?, u: z(nff)?, logits: z(c.n_vocab)?,
        })
    }
}

impl GpuG4 {
    /// Up to `k` greedy drafts after `next`, the token for position `pos` that the target has not been fed: the top
    /// candidates (id, logit) of each, best first. `go(i, p)` is asked after draft i, of probability p, whether another
    /// one is wanted. Empty when the row before `pos` is not one of the last step's.
    pub fn draft(&self, m: &Gemma4Model, next: u32, pos: usize, k: usize, go: &mut dyn FnMut(usize, f32) -> bool) -> Result<Vec<Vec<(u32, f32)>>> {
        let (Some(d), Some((p0, rows))) = (&self.mtp, self.normed) else { return Ok(vec![]) };
        if k == 0 || pos <= p0 || pos > p0 + rows { return Ok(vec![]); }
        let c = &m.cfg;
        let (n, ne, nh, nff, eps) = (d.n, c.n_embd, c.n_head, d.nff, d.eps);
        let be = self.be.as_ref();
        let a = |b: &Buf| b.addr();
        be.put(&[pos as i32, 0], &d.step, 0)?;
        be.put(&[pos as i32 - 1, 0], &d.last, 0)?;
        be.put(&[(pos - 1 - self.drop) as i32, 0], &d.last_row, 0)?;
        be.dtod(&self.xn, 4 * ne * (pos - 1 - p0), &d.xh, 4 * ne, 4 * ne)?;
        let gq = if pos < att_gqa_min() as usize { i32::MAX } else { 0 };
        let mut tok = next;
        let mut out: Vec<Vec<(u32, f32)>> = vec![];
        loop {
            be.put(&m.embed(tok), &d.xh, 0)?;
            be.gemv(&d.pre, a(&d.xh), a(&d.x))?;
            for dl in &d.layers {
                let il = c.n_layer - if dl.swa { 2 } else { 1 };
                let (l, nkv, hd) = (&self.layers[il], c.n_kv[il], c.hd(il));
                let (base, hi) = if dl.swa { (c.base_swa, hd / 2) } else { (c.base_full, d.rot) };
                be.rms_norm(a(&d.x), n, a(&dl.attn_norm), a(&d.xn), n, n, 1, eps)?;
                be.gemv(&dl.wq, a(&d.xn), a(&self.q))?;
                be.rms_norm(a(&self.q), hd, a(&dl.q_norm), a(&self.q2), hd, hd, nh, eps)?;
                be.rope_pairs(a(&self.q2), hd, nh, nh, hd, a(&d.step), base, 0, hi)?;
                // The window of `pos` holds `pos` itself, which has no key yet: one row less, up to the last key.
                let (last, win) = match (dl.swa, self.swa_compact) {
                    (true, true) => (a(&d.last_row), c.window - 1),
                    (true, false) => (a(&d.last), c.window - 1),
                    (false, _) => (a(&d.last), 0),
                };
                be.attn_decode_gq(a(&self.q2), a(&l.kc), a(&l.vc), 0, a(&self.ao), a(&self.part), last, nh, nkv, hd, 1.0, gq, 1, 0, win)?;
                be.gemv(&dl.wo, a(&self.ao), a(&d.tmp))?;
                be.rms_norm(a(&d.tmp), n, a(&dl.post_attn_norm), a(&d.tmp2), n, n, 1, eps)?;
                be.add(a(&d.x), a(&d.tmp2), n)?;
                be.rms_norm(a(&d.x), n, a(&dl.ffn_norm), a(&d.xn), n, n, 1, eps)?;
                be.gemv(&dl.gate, a(&d.xn), a(&d.g))?;
                be.gemv(&dl.up, a(&d.xn), a(&d.u))?;
                be.geglu(a(&d.g), nff, a(&d.u), nff, nff, 1)?;
                be.gemv(&dl.down, a(&d.g), a(&d.tmp))?;
                be.rms_norm(a(&d.tmp), n, a(&dl.post_ffw_norm), a(&d.tmp2), n, n, 1, eps)?;
                be.add_scale(a(&d.x), a(&d.tmp2), n, dl.out_scale)?;
            }
            be.rms_norm(a(&d.x), n, a(&d.out_norm), a(&d.xn), n, n, 1, eps)?;
            be.gemv(&d.out, a(&d.xn), a(&d.logits))?;
            let top = match be.topk_rows(a(&d.logits), c.n_vocab, 1, TOP)? {
                Some(t) => t,
                None => { be.sync()?; top_of(&be.get::<f32>(&d.logits, 0, c.n_vocab)?, TOP) }
            };
            tok = top[0].0;
            let p = prob(&top);
            out.push(top);
            if !go(out.len() - 1, p) || out.len() >= k { return Ok(out); }
            be.gemv(&d.post, a(&d.xn), a(&self.tmp))?;
            be.dtod(&self.tmp, 0, &d.xh, 4 * ne, 4 * ne)?;
        }
    }
}

/// The probability of the first candidate among `top`.
pub(in crate::gemma4) fn prob(top: &[(u32, f32)]) -> f32 { 1.0 / top.iter().map(|t| (t.1 - top[0].1).exp()).sum::<f32>() }

/// The `k` largest of `x` with their indices, largest first, the first index on ties.
fn top_of(x: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (i, &v) in x.iter().enumerate() {
        if top.len() == k && v <= top[k - 1].1 { continue; }
        let at = top.partition_point(|t| t.1 >= v);
        top.insert(at, (i as u32, v));
        top.truncate(k);
    }
    top
}

const _: () = assert!(STEP_ROWS > 1);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_of_keeps_the_largest_and_the_first_on_ties() {
        assert_eq!(top_of(&[1.0, 5.0, 3.0, 5.0, 4.0], 3), [(1, 5.0), (3, 5.0), (4, 4.0)]);
        assert_eq!(top_of(&[1.0, 2.0], 3), [(1, 2.0), (0, 1.0)]);
        assert!((prob(&[(0, 1.0), (1, 1.0)]) - 0.5).abs() < 1e-6);
    }
}
