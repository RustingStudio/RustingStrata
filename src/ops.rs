//! Scalar f32 reference math.

pub mod reductions;
pub use reductions::{ReductionPolicy, ReductionPrecision};

pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    for ((o, v), w) in out.iter_mut().zip(x).zip(w) { *o = v * s * w; }
}

pub fn l2_norm(x: &mut [f32], eps: f32) {
    let s = 1.0 / x.iter().map(|v| v * v).sum::<f32>().sqrt().max(eps);
    for v in x { *v *= s; }
}

pub fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }
pub fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + (-x).exp()) }
pub fn softplus(x: f32) -> f32 { if x > 20.0 { x } else { x.exp().ln_1p() } }

pub fn softmax(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0;
    for v in x.iter_mut() { *v = (*v - m).exp(); s += *v; }
    for v in x { *v /= s; }
}

/// Softmax over `x` plus one extra learnable logit (`sink`, the attention sink): the sink takes probability
/// mass that the visible keys then do not get. `None` is a plain softmax.
pub fn softmax_sink(x: &mut [f32], sink: Option<f32>) {
    let Some(sink) = sink else { return softmax(x) };
    let m = x.iter().cloned().fold(sink, f32::max);
    let mut s = (sink - m).exp();
    for v in x.iter_mut() { *v = (*v - m).exp(); s += *v; }
    for v in x { *v /= s; }
}

/// Precomputed split-half (NeoX / YaRN) rotary frequencies in F64 and final F32 cos/sin gain.
///
/// Built once at model load for each layer RoPE profile. The supplied `gain` is the final cos/sin
/// multiplier, including any logarithmic correction already present in the model metadata.
#[derive(Clone, Debug)]
pub struct RopeFreq {
    pub inv_freq: Vec<f64>,
    pub gain: f32,
}

impl RopeFreq {
    /// Standard NeoX inverse frequencies `base^(-2i / dim)` in F64 with unit gain.
    pub fn neox(dim: usize, base: f32) -> Self {
        let base = base as f64;
        let pairs = dim / 2;
        let inv_freq = (0..pairs).map(|i| base.powf(-2.0 * i as f64 / dim as f64)).collect();
        Self { inv_freq, gain: 1.0 }
    }

    /// YaRN inverse frequencies in F64 with the final attention `gain` applied to sin/cos.
    pub fn yarn(dim: usize, base: f32, context: usize, factor: f32, fast: f32, slow: f32, gain: f32) -> Self {
        let base = base as f64;
        let pairs = dim / 2;
        let correction = |turns: f32| pairs as f64 * (context as f64 / (std::f64::consts::TAU * turns as f64)).ln() / base.ln();
        let low = correction(fast).floor().max(0.0);
        let high = correction(slow).ceil().min(pairs.saturating_sub(1) as f64);
        let span = (high - low).max(1.0);
        let inv_freq = (0..pairs).map(|i| {
            let freq = base.powf(-2.0 * i as f64 / dim as f64);
            let ramp = ((i as f64 - low) / span).clamp(0.0, 1.0);
            freq * ((1.0 - ramp) + ramp / factor as f64)
        }).collect();
        Self { inv_freq, gain }
    }

    /// Fill `out` with `(gain * sin, gain * cos)` in F32 from F64 angles for `pos`,
    /// avoiding heap allocation when reusing a caller buffer across Q and K heads.
    pub fn fill_sin_cos(&self, pos: usize, out: &mut [(f32, f32)]) {
        assert_eq!(out.len(), self.inv_freq.len());
        let p = pos as f64;
        for (dst, &freq) in out.iter_mut().zip(&self.inv_freq) {
            let (sin, cos) = (p * freq).sin_cos();
            *dst = (self.gain * sin as f32, self.gain * cos as f32);
        }
    }

    /// Compute `(gain * sin, gain * cos)` in F32 from F64 angles once for `pos`, to be reused
    /// across every Q and K head sharing this layer profile.
    pub fn sin_cos(&self, pos: usize) -> Vec<(f32, f32)> {
        let mut out = vec![(0.0, 0.0); self.inv_freq.len()];
        self.fill_sin_cos(pos, &mut out);
        out
    }

    /// Rotate one head in F32 at `pos` without allocating.
    pub fn apply(&self, x: &mut [f32], pos: usize) {
        let half = self.inv_freq.len();
        debug_assert!(x.len() >= 2 * half);
        let p = pos as f64;
        for (i, &freq) in self.inv_freq.iter().enumerate() {
            let (sin, cos) = (p * freq).sin_cos();
            let (s, c) = (self.gain * sin as f32, self.gain * cos as f32);
            let (a, b) = (x[i], x[i + half]);
            x[i] = a * c - b * s;
            x[i + half] = a * s + b * c;
        }
    }
}

/// Apply precomputed NeoX `(sin, cos)` pairs in F32 to one head: pairs `(i, i + n_rot/2)`.
#[inline]
pub fn apply_rope_neox_cs(x: &mut [f32], cs: &[(f32, f32)]) {
    let half = cs.len();
    debug_assert!(x.len() >= 2 * half);
    for (i, &(s, c)) in cs.iter().enumerate() {
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/// NEOX-style rotary embedding on the first `n_rot` dims: pairs (i, i + n_rot/2).
pub fn rope_neox(x: &mut [f32], n_rot: usize, pos: usize, base: f32) {
    let half = n_rot / 2;
    for i in 0..half {
        let theta = pos as f64 * (base as f64).powf(-2.0 * i as f64 / n_rot as f64);
        let (s, c) = (theta.sin() as f32, theta.cos() as f32);
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/// Text-model NORM rope: adjacent pairs `(2i, 2i + 1)`, matching `ggml_rope_ext` with `GGML_ROPE_TYPE_NORMAL`.
pub fn rope_norm(x: &mut [f32], n_rot: usize, pos: usize, base: f32) {
    for i in 0..n_rot / 2 {
        let theta = pos as f64 * (base as f64).powf(-2.0 * i as f64 / n_rot as f64);
        let (s, c) = (theta.sin() as f32, theta.cos() as f32);
        let (a, b) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = a * c - b * s;
        x[2 * i + 1] = a * s + b * c;
    }
}

/// Muse Glimmer vision 2D NORM rope: adjacent pairs in the first half use `pos_w`, the second half `pos_h`.
pub fn rope_vision_norm(x: &mut [f32], pos_w: i32, pos_h: i32, base: f32) {
    let half = x.len() / 2;
    for (off, pos) in [(0usize, pos_w), (half, pos_h)] {
        for i in 0..half / 2 {
            let theta = pos as f64 * (base as f64).powf(-2.0 * i as f64 / half as f64);
            let (s, c) = (theta.sin() as f32, theta.cos() as f32);
            let (a, b) = (x[off + 2 * i], x[off + 2 * i + 1]);
            x[off + 2 * i] = a * c - b * s;
            x[off + 2 * i + 1] = a * s + b * c;
        }
    }
}

/// LayerNorm over one row (`ggml_norm`, not RMS): mean/variance over all features, then `w`/`b`.
pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mean = x.iter().sum::<f32>() / n as f32;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
    let inv = 1.0 / (var + eps).sqrt();
    for (((o, &v), &wv), &bv) in out.iter_mut().zip(x).zip(w).zip(b) { *o = (v - mean) * inv * wv + bv; }
}

/// Quick GELU used by llama.cpp's `ggml_gelu_quick`: `x * sigmoid(1.702 * x)`.
pub fn gelu_quick(x: f32) -> f32 { x * sigmoid(1.702 * x) }

/// Exact GELU used by llama.cpp's `ggml_gelu` (tanh approximation).
pub fn gelu(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_56;
    const A: f32 = 0.044_715;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + A * x * x)).tanh())
}

/// Vision-encoder M-RoPE: `d_head/2` pairs, first `d_head/4` pairs use `y`, next `d_head/4` use `x`.
/// The theta exponent resets at each section, matching `ggml_mrope_cache_init(..., indep_sects=true)`.
pub fn rope_vision(x: &mut [f32], y: i32, x_pos: i32, base: f32) {
    let d = x.len();
    let half = d / 2;
    let section = half / 2;
    let theta_scale = base.powf(-2.0 / half as f32);
    for i in 0..half {
        let (pos, local) = if i < section { (y, i) } else { (x_pos, i - section) };
        let theta = pos as f32 * theta_scale.powi(local as i32);
        let (s, c) = (theta.sin(), theta.cos());
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/// Qwen interleaves time, height and width. A missing axis slot uses the fourth position.
pub(crate) fn imrope_axis(i: usize, sections: [usize; 4]) -> usize {
    let period = sections.iter().copied().sum::<usize>();
    let j = if period == 0 { i } else { i % period };
    let axis = j % 3;
    if j / 3 < sections[axis] { axis } else { 3 }
}

/// Interleaved M-RoPE keeps the global frequency index for each pair.
pub fn rope_mrope(x: &mut [f32], n_rot: usize, pos: [i32; 4], sections: [usize; 4], base: f32) {
    let half = n_rot / 2;
    let theta_scale = base.powf(-2.0 / n_rot as f32);
    for i in 0..half {
        let sec = imrope_axis(i, sections);
        let theta = pos[sec] as f32 * theta_scale.powi(i as i32);
        let (s, c) = (theta.sin(), theta.cos());
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

// Each key serves all query heads. Pack one query once and vectorize across
// heads, preserving the original accumulation order within each dot product.
pub(crate) fn pack_heads_into<const H: usize>(q: &[f32], width: usize, dst: &mut Vec<[f32; H]>) {
    debug_assert_eq!(q.len(), width * H);
    dst.clear();
    dst.reserve(width);
    for i in 0..width {
        dst.push(std::array::from_fn(|h| q[h * width + i]));
    }
}

pub(crate) fn pack_heads<const H: usize>(q: &[f32], width: usize) -> Vec<[f32; H]> {
    let mut dst = Vec::with_capacity(width);
    pack_heads_into::<H>(q, width, &mut dst);
    dst
}

#[inline]
pub(crate) fn head_dots<const H: usize>(q: &[[f32; H]], key: &[f32]) -> [f32; H] {
    debug_assert_eq!(q.len(), key.len());
    let mut scores = [0.0; H];
    for (row, &k) in q.iter().zip(key) {
        for h in 0..H { scores[h] += row[h] * k; }
    }
    scores
}

// Four independent sums hide add latency and share the packed query.
// Keep the original order of operations within each head.
#[inline]
fn four_keys<const H: usize>(q: &[[f32; H]], keys: [&[f32]; 4]) -> [[f32; H]; 4] {
    let mut scores = [[0.0; H]; 4];
    let [a, b, c, d] = keys;
    for (row, (((&a, &b), &c), &d)) in q.iter().zip(a.iter().zip(b).zip(c).zip(d)) {
        for (sum, k) in scores.iter_mut().zip([a, b, c, d]) {
            for h in 0..H { sum[h] += row[h] * k; }
        }
    }
    scores
}

#[inline]
pub(crate) fn packed_dots<'a, const H: usize>(
    q: &[[f32; H]], n: usize, key: impl Fn(usize) -> &'a [f32], mut emit: impl FnMut(usize, [f32; H]),
) {
    let mut i = 0;
    while i + 4 <= n {
        for row in four_keys(q, std::array::from_fn(|j| key(i + j))) {
            emit(i, row);
            i += 1;
        }
    }
    for j in i..n { emit(j, head_dots(q, key(j))); }
}

/// A group of query heads sharing one KV head. The offset maps each visible
/// position to its row in both caches, including sparse and interleaved rows.
pub(crate) fn grouped_attention<const H: usize>(
    query: &[f32], out: &mut [f32], k: &[f32], v: &[f32], n: usize, scale: f32,
    offset: impl Fn(usize) -> usize, normalize: impl Fn(&mut [f32]),
) {
    let width = query.len() / H;
    let packed = pack_heads::<H>(query, width);
    let mut scores = vec![0.0; H * n];
    packed_dots(&packed, n, |i| {
        let start = offset(i);
        &k[start..start + width]
    }, |i, row| {
        for (h, s) in row.into_iter().enumerate() { scores[h * n + i] = s * scale; }
    });
    for row in scores.chunks_exact_mut(n) { normalize(row); }
    for i in 0..n {
        let start = offset(i);
        let value = &v[start..start + width];
        for (h, row) in out.chunks_exact_mut(width).enumerate() {
            let w = scores[h * n + i];
            for (x, y) in row.iter_mut().zip(value) { *x += w * y; }
        }
    }
}

/// Indices of the `k` largest values, descending; ties go to the lower index.
pub fn top_k(p: &[f32], k: usize) -> Vec<usize> {
    if k == 0 { return Vec::new(); }
    let mut idx: Vec<usize> = (0..p.len()).collect();
    // Break ties during selection too, so tied experts at the cutoff keep their original order.
    let rank = |&a: &usize, &b: &usize| p[b].total_cmp(&p[a]).then(a.cmp(&b));
    if k < idx.len() {
        idx.select_nth_unstable_by(k, rank);
        idx.truncate(k);
    }
    idx.sort_unstable_by(rank);
    idx
}

/// Index of the largest value; the first one on ties (same order as `top_k`).
pub fn argmax(x: &[f32]) -> usize {
    (1..x.len()).fold(0, |b, i| if x[i].total_cmp(&x[b]).is_gt() { i } else { b })
}

const NON_FINITE: &str = "the forward pass produced NaN or infinite logits";

/// Token choice after the logits: greedy when `temp` is 0, else softmax(logits / temp) cut to the `top_k` most likely
/// tokens (0 = no cut), then to the smallest set whose probability reaches `top_p`, then to the tokens whose
/// probability before the temperature is at least `min_p` times the best one's (llama.cpp's order and min-p).
#[derive(Clone, Debug)]
pub struct Sampler {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// 0 is off.
    pub min_p: f32,
    /// xorshift64 state; must not be 0.
    pub rng: u64,
    /// OpenAI `presence_penalty`: subtracted once from the logit of every token among the last `last_n` returned ones.
    pub presence: f32,
    /// OpenAI `frequency_penalty`: subtracted from a token's logit once per time it is among the last `last_n` returned.
    pub frequency: f32,
    /// llama.cpp `repeat_penalty`: the logit of a token among the last `last_n` returned ones is divided by it when
    /// positive, multiplied when not. 1 is off.
    pub repeat: f32,
    /// llama.cpp `penalty_last_n`, the window of `repeat`, `presence` and `frequency` (as llama.cpp): 0 turns them
    /// off, a negative value takes the whole reply. Counted over the whole reply, a frequency penalty of 0.2 took
    /// 10 logits from a comma used 50 times: a long reply lost its common tokens and broke apart (#175).
    pub last_n: i32,
    /// DRY ("don't repeat yourself") multiplier; 0 is off. A token that would extend a sequence of `n >=
    /// dry_allowed` tokens that already appeared in the reply loses `dry_mult * dry_base^(n - dry_allowed)` of logit.
    pub dry_mult: f32,
    pub dry_base: f32,
    pub dry_allowed: usize,
    /// Tokens a DRY match does not cross (their text has a newline, colon, quote or asterisk); empty for none.
    pub dry_breakers: std::sync::Arc<Vec<bool>>,
    /// The ids of `<tool_call>` and `</tool_call>`: no penalty applies between them (and those tokens are not
    /// counted), so tool arguments may copy paths and names the reply already wrote.
    pub tool_tags: Option<(usize, usize)>,
    /// The returned tokens in order (outside tool calls), for DRY.
    pub hist: Vec<usize>,
    pub in_tool: bool,
    /// The request's `logit_bias` and grammar, applied after the penalties.
    pub limit: Option<crate::grammar::Constraint>,
    /// Temperature while inside `<think>` and after `</think>`; `None` keeps `temp` for that phase.
    #[doc(hidden)]
    pub think_temp: Option<f32>,
    #[doc(hidden)]
    pub answer_temp: Option<f32>,
}

/// DRY looks back this many reply tokens, and matches at most this long.
const DRY_WINDOW: usize = 4096;
const DRY_MAX_MATCH: usize = 64;

/// A nonzero xorshift state from `s`, or from the clock.
pub fn seed(s: Option<u64>) -> u64 {
    s.unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64))
        .wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1
}

/// Which tokens end a DRY match: those whose text has a newline, colon, double quote or asterisk (llama.cpp's
/// default breakers). Built once per model, as decoding the whole vocabulary takes a moment.
pub fn dry_breakers(tok: &crate::tokenizer::Tokenizer, model: &str) -> std::sync::Arc<Vec<bool>> {
    static CACHE: std::sync::Mutex<Option<(String, std::sync::Arc<Vec<bool>>)>> = std::sync::Mutex::new(None);
    let mut c = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((m, b)) = c.as_ref() { if m == model { return b.clone(); } }
    let b: Vec<bool> = (0..tok.vocab_size() as u32)
        .map(|i| tok.decode(&[i]).is_ok_and(|s| s.contains(['\n', ':', '"', '*']))).collect();
    let b = std::sync::Arc::new(b);
    *c = Some((model.to_owned(), b.clone()));
    b
}

impl Sampler {
    pub fn greedy() -> Self {
        Sampler { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, rng: 1, presence: 0.0, frequency: 0.0, repeat: 1.0, last_n: 64,
            dry_mult: 0.0, dry_base: 1.75, dry_allowed: 2, dry_breakers: Default::default(), tool_tags: None,
            hist: Vec::new(), in_tool: false, limit: None, think_temp: None, answer_temp: None }
    }

    /// True when any sampling penalty is active, so raw unpenalized GPU argmax is NOT equivalent to `pick`.
    pub fn has_penalties(&self) -> bool {
        self.dry_mult > 0.0
            || (self.last_n != 0 && (self.repeat != 1.0 || self.presence != 0.0 || self.frequency != 0.0))
    }

    /// True when `pick` is mathematically identical to raw unpenalized GPU argmax with no history tracking needed.
    pub fn is_raw_greedy(&self) -> bool {
        self.temp <= 0.0 && !self.has_penalties() && self.limit.is_none()
    }

    /// The temperature for the current phase: the phase's own value, else `base` (the request's or the server's).
    pub fn phase_temp(&self, in_think: bool, base: f32) -> f32 {
        if in_think { self.think_temp.unwrap_or(base) } else { self.answer_temp.unwrap_or(base) }
    }

    /// Applies repeat, presence, frequency, DRY, and `limit` penalties in place (zero logit-vector clone).
    pub fn apply_penalties_mut(&self, logits: &mut [f32]) {
        if !self.in_tool {
            let dry = self.dry_penalties();
            let n = usize::try_from(self.last_n).unwrap_or(usize::MAX);
            let rep = self.repeat != 1.0;
            let pf = self.presence != 0.0 || self.frequency != 0.0;
            if rep || pf {
                let mut last = self.hist[self.hist.len().saturating_sub(n)..].to_vec();
                last.sort_unstable();
                for c in last.chunk_by(|a, b| a == b) {
                    let Some(x) = logits.get_mut(c[0]) else { continue };
                    if rep { *x = if *x > 0.0 { *x / self.repeat } else { *x * self.repeat }; }
                    if pf { *x -= self.presence + self.frequency * c.len() as f32; }
                }
            }
            for (t, p) in dry {
                if let Some(x) = logits.get_mut(t) { *x -= p; }
            }
        }
        if let Some(c) = &self.limit { c.apply(logits, self.temp <= 0.0); }
    }

    /// In-place `pick` (zero logit-vector clone; identical math to `pick`).
    pub fn pick_mut(&mut self, logits: &mut [f32]) -> anyhow::Result<usize> {
        let i = if self.temp <= 0.0 {
            self.apply_penalties_mut(logits);
            let i = argmax(logits);
            anyhow::ensure!(logits[i].is_finite(), NON_FINITE);
            i
        } else if let Some(c) = self.limit.take() {
            self.apply_penalties_mut(logits);
            c.add_bias(logits);
            let mut i = self.draw(&self.cands(logits));
            if !matches!(i, Ok(t) if c.allows(t as u32)) {
                c.mask(logits);
                i = self.draw(&self.cands(logits));
            }
            self.limit = Some(c);
            i?
        } else {
            self.apply_penalties_mut(logits);
            let c = self.cands(logits);
            self.draw(&c)?
        };
        self.note(i);
        Ok(i)
    }

    /// True when GPU top-`k_gpu` logits are mathematically guaranteed to be bit-exact (modulo dynamic DRY count check).
    pub fn can_use_topk(&self, k_gpu: usize) -> bool {
        self.temp > 0.0
            && self.limit.is_none()
            && self.top_k > 0
            && self.top_k <= k_gpu
            && self.repeat == 1.0
            && self.presence == 0.0
            && self.frequency == 0.0
    }

    /// Exact `cands` computed from GPU-extracted top-`k_gpu` `(token_id, logit)` pairs.
    /// Returns `None` if DRY penalized more tokens *inside* `topk` than the `k_gpu - top_k` headroom or a logit is
    /// non-finite (caller falls back to full logits).
    fn cands_from_topk(&self, topk: &[(u32, f32)]) -> Option<Vec<(usize, f32)>> {
        if !self.can_use_topk(topk.len()) { return None; }
        if !topk.iter().all(|&(_, l)| l.is_finite()) { return None; }
        let dry = if self.in_tool { Vec::new() } else { self.dry_penalties() };
        if dry.iter().any(|&(_, p)| !p.is_finite() || p < 0.0) { return None; }
        let mut hits = 0usize;
        let mut adj: Vec<(usize, f32)> = topk.iter().map(|&(id, mut l)| {
            let iu = id as usize;
            for &(dt, dp) in &dry {
                if dt == iu { l -= dp; hits += 1; break; }
            }
            (iu, l)
        }).collect();
        // DRY penalties on tokens outside `topk` only lower logits already below `topk.last()`; only `hits` tokens
        // inside `topk` are lowered, leaving `topk.len() - hits` unlowered tokens that strictly beat every outside token.
        if self.top_k + hits > topk.len() { return None; }
        let m = adj.iter().fold(f32::NEG_INFINITY, |a, &(_, x)| a.max(x));
        let lo = m - 21.0 * self.temp;
        let mut c: Vec<(usize, f32)> = adj.drain(..).filter(|x| x.1 >= lo)
            .map(|(i, l)| (i, (l - m) / self.temp)).filter(|x| x.1 > -20.0).map(|(i, x)| (i, x.exp())).collect();
        self.filter_candidates(&mut c);
        Some(c)
    }

    /// Exact `pick` from GPU top-k pairs (`Ok(None)` = caller should fall back to full logits).
    pub fn pick_topk(&mut self, topk: &[(u32, f32)]) -> anyhow::Result<Option<usize>> {
        let Some(c) = self.cands_from_topk(topk) else { return Ok(None); };
        let i = self.draw(&c)?;
        self.note(i);
        Ok(Some(i))
    }

    /// How far below the best logit `pick_best` needs them all to settle a token under these settings; None when it takes the whole row.
    pub fn best_range(&self) -> Option<f32> {
        if self.limit.is_some() || self.has_penalties() { return None; }
        if self.temp <= 0.0 { return Some(0.0); }
        // Min-p keeps a logit of at least the best plus ln(min_p), whatever the temperature (`filter_candidates`); a bit more for the rounding.
        (self.top_k == 0 && self.top_p >= 1.0 && self.min_p >= 1e-4).then(|| 1.0 - self.min_p.ln())
    }

    /// `pick` from the best logits, (token, logit) with the most likely first: every other token the sampler may take has a logit
    /// of at most `floor`. The same token and the same state after it as from the whole row; None (nothing changed) where a token
    /// that is not in `top` could still be drawn.
    pub fn pick_best(&mut self, top: &[(u32, f32)], floor: f32) -> anyhow::Result<Option<usize>> {
        if self.best_range().is_none() || top.is_empty() || !floor.is_finite() || top.iter().any(|x| !x.1.is_finite()) { return Ok(None); }
        let i = if self.temp <= 0.0 { top[0].0 as usize } else {
            // min-p keeps weights of at least `w` (`filter_candidates`). A weight falls with the logit, so with that of `floor` below
            // `w` no token outside `top` stays. A top-p of 1 cuts nothing min-p keeps: a few hundred weights stay, each far above the
            // rounding of their sum.
            let (m, w) = (top[0].1, self.min_p.powf(1.0 / self.temp));
            if ((floor - m) / self.temp).exp() >= w { return Ok(None); }
            let c = self.cands_from(m, top.iter().map(|x| (x.0 as usize, x.1)));
            self.draw(&c)?
        };
        self.note(i);
        Ok(Some(i))
    }

    /// Exact speculative `accept` from GPU top-k pairs (`Ok(None)` = caller should fall back to full logits;
    /// `Ok(Some(None))` = draft accepted; `Ok(Some(Some(x)))` = rejected, draw `x`).
    pub fn accept_topk(&mut self, topk: &[(u32, f32)], d: usize) -> anyhow::Result<Option<Option<usize>>> {
        let Some(c) = self.cands_from_topk(topk) else { return Ok(None); };
        anyhow::ensure!(!c.is_empty(), NON_FINITE);
        let q = c.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1);
        if self.rand() * c.iter().map(|x| x.1).sum::<f32>() < q { self.note(d); return Ok(Some(None)); }
        let x = self.draw(&c.into_iter().filter(|x| x.0 != d).collect::<Vec<_>>())?;
        self.note(x);
        Ok(Some(Some(x)))
    }

    /// In-place speculative sampling `accept` (zero logit-vector clone; identical math to `accept`).
    /// Also supports greedy (`temp <= 0.0`) with active penalties.
    pub fn accept_mut(&mut self, logits: &mut [f32], d: usize) -> anyhow::Result<Option<usize>> {
        self.apply_penalties_mut(logits);
        if self.temp <= 0.0 {
            let i = argmax(logits);
            anyhow::ensure!(logits[i].is_finite(), NON_FINITE);
            self.note(i);
            return Ok((i != d).then_some(i));
        }
        let c = self.cands(logits);
        anyhow::ensure!(!c.is_empty(), NON_FINITE);
        let q = c.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1);
        if self.rand() * c.iter().map(|x| x.1).sum::<f32>() < q { self.note(d); return Ok(None); }
        let x = self.draw(&c.into_iter().filter(|x| x.0 != d).collect::<Vec<_>>())?;
        self.note(x);
        Ok(Some(x))
    }

    /// The logits with the repeat, presence, frequency and DRY penalties applied, or None when there is nothing to change.
    /// Without them a quantized model that samples greedily (or nearly) falls into loops it never leaves.
    fn penalized(&self, logits: &[f32]) -> Option<Vec<f32>> {
        if self.in_tool { return None; }
        let dry = self.dry_penalties();
        let n = usize::try_from(self.last_n).unwrap_or(usize::MAX);
        let rep = self.repeat != 1.0;
        let pf = self.presence != 0.0 || self.frequency != 0.0;
        let mut last = if rep || pf { self.hist[self.hist.len().saturating_sub(n)..].to_vec() } else { vec![] };
        if dry.is_empty() && last.is_empty() { return None; }
        let mut l = logits.to_vec();
        last.sort_unstable();
        for c in last.chunk_by(|a, b| a == b) {
            let Some(x) = l.get_mut(c[0]) else { continue };
            if rep { *x = if *x > 0.0 { *x / self.repeat } else { *x * self.repeat }; }
            if pf { *x -= self.presence + self.frequency * c.len() as f32; }
        }
        for (t, p) in dry {
            if let Some(x) = l.get_mut(t) { *x -= p; }
        }
        Some(l)
    }

    /// `penalized`, then the bias and grammar of `limit`.
    fn adjusted(&self, logits: &[f32]) -> Option<Vec<f32>> {
        let mut l = self.penalized(logits);
        if let Some(c) = &self.limit { c.apply(l.get_or_insert_with(|| logits.to_vec()), self.temp <= 0.0); }
        l
    }

    /// DRY penalties for the next token: for every earlier place where the reply's last tokens already appeared,
    /// the token that followed them there, with the longest such match (as llama.cpp's DRY sampler).
    pub fn dry_penalties(&self) -> Vec<(usize, f32)> {
        let h = &self.hist[self.hist.len().saturating_sub(DRY_WINDOW)..];
        let n = h.len();
        if self.dry_mult <= 0.0 || n < 2 { return vec![]; }
        let brk = |t: usize| self.dry_breakers.get(t).copied().unwrap_or(false);
        let last = h[n - 1];
        if brk(last) { return vec![]; }
        let min_len = self.dry_allowed.max(1);
        let mut best: std::collections::HashMap<usize, usize> = Default::default();
        for i in 0..n - 1 {
            if h[i] != last { continue; }
            let mut len = 1;
            while len < DRY_MAX_MATCH && len <= i && !brk(h[i - len]) && h[i - len] == h[n - 1 - len] { len += 1; }
            if len >= min_len {
                let e = best.entry(h[i + 1]).or_insert(0);
                *e = (*e).max(len);
            }
        }
        best.into_iter()
            .map(|(t, len)| (t, self.dry_mult * self.dry_base.powi((len - min_len) as i32))).collect()
    }

    /// Records a token the reply now has (done by `pick` and `accept` for the tokens they return).
    pub fn note(&mut self, t: usize) {
        if let Some(c) = &mut self.limit { c.accept(t as u32); }
        if let Some((open, close)) = self.tool_tags {
            if t == open { self.in_tool = true; return; }
            if t == close { self.in_tool = false; return; }
        }
        if self.in_tool { return; }
        self.hist.push(t);
    }

    pub fn pick(&mut self, logits: &[f32]) -> anyhow::Result<usize> {
        let i = if self.temp <= 0.0 {
            let pen = self.adjusted(logits);
            let logits = pen.as_deref().unwrap_or(logits);
            let i = argmax(logits);
            anyhow::ensure!(logits[i].is_finite(), NON_FINITE);
            i
        } else if let Some(c) = self.limit.take() {
            // As llama.cpp: draw without the grammar, and mask the whole vocabulary and draw again only when the
            // grammar refuses that token. The mask walks every token, so doing it each step costs ~100 ms (#162).
            let mut l = self.penalized(logits).unwrap_or_else(|| logits.to_vec());
            c.add_bias(&mut l);
            let mut i = self.draw(&self.cands(&l));
            if !matches!(i, Ok(t) if c.allows(t as u32)) {
                c.mask(&mut l);
                i = self.draw(&self.cands(&l));
            }
            self.limit = Some(c);
            i?
        } else {
            let pen = self.penalized(logits);
            let c = self.cands(pen.as_deref().unwrap_or(logits));
            self.draw(&c)?
        };
        self.note(i);
        Ok(i)
    }

    /// Speculative sampling with a fixed draft `d`: keeps `d` (None) with its probability under this sampler, else
    /// returns a token drawn from the others, renormalized. The result has the distribution of `pick`.
    /// Also supports greedy (`temp <= 0.0`) with active penalties.
    pub fn accept(&mut self, logits: &[f32], d: usize) -> anyhow::Result<Option<usize>> {
        let pen = self.adjusted(logits);
        let logits = pen.as_deref().unwrap_or(logits);
        if self.temp <= 0.0 {
            let i = argmax(logits);
            anyhow::ensure!(logits[i].is_finite(), NON_FINITE);
            self.note(i);
            return Ok((i != d).then_some(i));
        }
        let c = self.cands(logits);
        anyhow::ensure!(!c.is_empty(), NON_FINITE);
        let q = c.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1);
        if self.rand() * c.iter().map(|x| x.1).sum::<f32>() < q { self.note(d); return Ok(None); }
        let x = self.draw(&c.into_iter().filter(|x| x.0 != d).collect::<Vec<_>>())?;
        self.note(x);
        Ok(Some(x))
    }

    /// Normalized candidate probabilities `(token_id, prob)` under this sampler (`temp > 0`), sorted descending.
    pub fn draft_dist(&mut self, logits: &[f32]) -> anyhow::Result<(u32, Vec<(usize, f32)>)> {
        let c = self.cands(logits);
        let total: f32 = c.iter().map(|x| x.1).sum();
        anyhow::ensure!(!c.is_empty() && total > 0.0, NON_FINITE);
        let probs: Vec<(usize, f32)> = c.into_iter().map(|(id, w)| (id, w / total)).collect();
        let tok = self.draw(&probs)? as u32;
        Ok((tok, probs))
    }

    /// Leviathan lossless speculative rejection sampling using draft distribution `q` and target `logits` (`temp > 0`).
    /// Keeps `d` (`None`) with probability `min(1, p(d)/q(d))`, otherwise samples from normalized `max(0, p - q)`.
    pub fn accept_dist(&mut self, logits: &[f32], d: usize, q: &[(usize, f32)]) -> anyhow::Result<Option<usize>> {
        let pen = self.adjusted(logits);
        let c = self.cands(pen.as_deref().unwrap_or(logits));
        let total: f32 = c.iter().map(|x| x.1).sum();
        anyhow::ensure!(!c.is_empty() && total > 0.0, NON_FINITE);
        let qd = q.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1);
        if qd <= 0.0 { let x = self.draw(&c)?; self.note(x); return Ok(Some(x)); }
        let pd = c.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1) / total;
        if self.rand() * qd < pd { self.note(d); return Ok(None); }
        let res: Vec<(usize, f32)> = c.iter().filter_map(|&(id, w)| {
            let p = w / total;
            let qv = q.iter().find(|x| x.0 == id).map_or(0.0, |x| x.1);
            let r = p - qv;
            (r > 0.0).then_some((id, r))
        }).collect();
        let x = if res.is_empty() { self.draw(&c)? } else { self.draw(&res)? };
        self.note(x);
        Ok(Some(x))
    }

    /// The tokens `pick` draws from, with their weights (exp of the scaled logit, not normalized), most likely first.
    fn cands(&self, logits: &[f32]) -> Vec<(usize, f32)> {
        // The max in 16 lanes, which vectorizes (a scan with `total_cmp` does not): 0.3 ms per token less on a
        // 248K vocabulary, with the logits that are below e^-21 of the best skipped before the divide.
        let ch = logits.chunks_exact(16);
        let tail = ch.remainder().iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x));
        let m = ch.fold([f32::NEG_INFINITY; 16], |mut a, c| { for j in 0..16 { a[j] = a[j].max(c[j]) } a })
            .into_iter().fold(tail, f32::max);
        self.cands_from(m, logits.iter().copied().enumerate())
    }

    /// `cands` of the logits `l` whose best is `m`.
    fn cands_from(&self, m: f32, l: impl Iterator<Item = (usize, f32)>) -> Vec<(usize, f32)> {
        let lo = m - 21.0 * self.temp;
        // Tokens below e^-20 of the best one are dropped first so only a few are sorted, not the whole vocabulary.
        let mut c: Vec<(usize, f32)> = l.filter(|x| x.1 >= lo)
            .map(|(i, l)| (i, (l - m) / self.temp)).filter(|x| x.1 > -20.0).map(|(i, x)| (i, x.exp())).collect();
        self.filter_candidates(&mut c);
        c
    }

    // Full logits and GPU shortlists must use identical cutoff and tie rules.
    fn filter_candidates(&self, c: &mut Vec<(usize, f32)>) {
        let rank = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if self.top_k > 0 && self.top_k < c.len() {
            c.select_nth_unstable_by(self.top_k, rank);
            c.truncate(self.top_k);
        }
        c.sort_unstable_by(rank);
        let total: f32 = c.iter().map(|x| x.1).sum();
        let (mut acc, mut n) = (0.0, c.len());
        for (j, x) in c.iter().enumerate() {
            acc += x.1;
            if acc >= self.top_p * total { n = j + 1; break; }
        }
        c.truncate(n);
        // llama.cpp cuts at logit >= max + ln(min_p), before the temperature; a weight here is that difference
        // divided by `temp`, exponentiated. The best token (weight 1) always stays.
        if self.min_p > 0.0 {
            let w = self.min_p.powf(1.0 / self.temp);
            c.retain(|x| x.1 >= w);
        }
    }

    /// A token drawn from `c` in proportion to the weights.
    fn draw(&mut self, c: &[(usize, f32)]) -> anyhow::Result<usize> {
        // Empty only when no logit is finite (`cands` drops NaN and infinity).
        anyhow::ensure!(!c.is_empty(), NON_FINITE);
        let mut r = self.rand() * c.iter().map(|x| x.1).sum::<f32>();
        for &(i, p) in c {
            r -= p;
            if r < 0.0 { return Ok(i); }
        }
        Ok(c[c.len() - 1].0)
    }

    /// Uniform in [0, 1).
    fn rand(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `pick_best` from the logits near the best against `pick` from the row: the same tokens and random state, or None and nothing changed.
    #[test]
    fn best_logits_settle_the_same_token() {
        let (mut settled, mut open, mut min_p_settled) = (0, 0, 0);
        for case in 0..400u64 {
            let mut z = seed(Some(case));
            let mut r = || { z ^= z << 13; z ^= z >> 7; z ^= z << 17; (z >> 40) as f32 / (1u64 << 24) as f32 };
            // From a clear favourite to hundreds of near equals, with ties.
            let (spread, sharp) = [(2.0, 3), (12.0, 40), (20.0, 200), (30.0, 600)][case as usize % 4];
            let logits: Vec<f32> = (0..5000).map(|_| (spread * r().powi(sharp) * 8.0).round() / 8.0).collect();
            let mut top: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            for (temp, top_k, top_p, min_p) in [(0.0, 0, 1.0, 0.0), (1.0, 0, 1.0, 0.02), (0.6, 0, 1.0, 0.05), (1.3, 0, 1.0, 0.3), (1.0, 20, 0.9, 0.0), (1.0, 0, 0.9, 0.02), (1.0, 0, 1.0, 0.0)] {
                let new = || Sampler { temp, top_k, top_p, min_p, rng: seed(Some(case + 7)), ..Sampler::greedy() };
                let (mut a, mut b) = (new(), new());
                let want = a.pick(&logits).unwrap();
                let floor = top[0].1 - new().best_range().unwrap_or(1.0);
                let near: Vec<(u32, f32)> = top.iter().copied().filter(|x| x.1 >= floor).take(256).collect();
                let all = near.len() < 256;
                match b.pick_best(if all { &near } else { &[] }, floor).unwrap() {
                    Some(got) => { settled += 1; min_p_settled += (temp > 0.0 && top_k == 0) as usize; assert_eq!((got, b.rng, &b.hist), (want, a.rng, &a.hist), "case {case}, temperature {temp}, top-k {top_k}, top-p {top_p}, min-p {min_p}"); }
                    None => { open += 1; assert!(b.hist.is_empty() && b.rng == new().rng); }
                }
                assert!(temp <= 0.0 || top_k == 0 && top_p >= 1.0 && min_p > 0.0 || b.hist.is_empty(), "a cut that needs the whole row was settled without it");
            }
        }
        assert!(min_p_settled > 700 && open > 800, "{settled} settled, {min_p_settled} of them by min-p, {open} open");
    }

    #[test]
    fn grouped_attention_matches_independent_heads() {
        fn check<const H: usize>(width: usize) {
            let make = |n, f: f32| (0..n).map(|i| (i as f32 * f).sin()).collect::<Vec<_>>();
            let q = make(H * width, 0.031);
            let k = make(256 * width, 0.023);
            let v = make(256 * width, 0.017);
            let scale = 1.0 / (width as f32).sqrt();
            let offset = |i: usize| (i * 3 + 1) * width;
            for n in [1, 3, 4, 64, 65, 66, 67] {
                let mut out = vec![0.0; q.len()];
                grouped_attention::<H>(&q, &mut out, &k, &v, n, scale, offset, softmax);
                for (qh, got) in q.chunks_exact(width).zip(out.chunks_exact(width)) {
                    let mut scores: Vec<_> = (0..n).map(|i| {
                        qh.iter().zip(&k[offset(i)..]).map(|(x, y)| x * y).sum::<f32>() * scale
                    }).collect();
                    softmax(&mut scores);
                    let mut want = vec![0.0; width];
                    for (i, w) in scores.into_iter().enumerate() {
                        for (x, y) in want.iter_mut().zip(&v[offset(i)..]) { *x += w * y; }
                    }
                    assert_eq!(got, want);
                }
            }
        }
        check::<4>(256);
        check::<16>(256);
    }

    #[test]
    fn packed_scores_match_scalar_attention_and_indexer() {
        fn check<const H: usize>(width: usize) {
            let query: Vec<_> = (0..H * width).map(|i| (i as f32 * 0.031).sin()).collect();
            let packed = pack_heads::<H>(&query, width);
            let key = |i: usize| &query[i..i + width];
            for n in 0..12 {
                let mut count = 0;
                packed_dots(&packed, n, key, |i, row| {
                    assert_eq!(i, count);
                    count += 1;
                    for (score, q) in row.iter().zip(query.chunks_exact(width)) {
                        let want: f32 = q.iter().zip(key(i)).map(|(a, b)| a * b).sum();
                        assert_eq!(score.to_bits(), want.to_bits());
                    }
                });
                assert_eq!(count, n);
            }
        }
        check::<4>(128);
        check::<16>(256);
    }

    #[test]
    fn top_k_matches_full_sort_at_the_cutoff() {
        let special = [0.0, -0.0, f32::NAN, f32::NEG_INFINITY, f32::INFINITY, 0.5, 0.5];
        for n in [0, 1, 8, 128, 256, 4096] {
            let p: Vec<_> = (0..n).map(|i| special[(i * 13) % special.len()]).collect();
            let mut ids: Vec<_> = (0..n).collect();
            ids.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
            for k in [0, 1, 8, 32, n / 2, n, n + 1] {
                assert_eq!(top_k(&p, k), &ids[..k.min(n)]);
            }
        }
    }

    #[test]
    fn sampling_top_k_matches_sorted_weights() {
        let logits: Vec<_> = (0..4096).map(|i| (i * 13 % 97) as f32 / 10.0).collect();
        let mut sampler = Sampler { temp: 0.8, ..Sampler::greedy() };
        let mut full = sampler.cands(&logits);
        full.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        for k in [1, 20, 64, 4096, 4097] {
            sampler.top_k = k;
            assert_eq!(sampler.cands(&logits), &full[..k.min(full.len())]);
        }
    }

    #[test]
    fn min_p_drops_the_unlikely_tokens() {
        let l = [4.0f32.ln(), 2.0f32.ln(), 1.0f32.ln(), 0.5f32.ln()]; // probabilities relative to the best: 1, 1/2, 1/4, 1/8
        let kept = |temp: f32, min_p: f32| Sampler { temp, min_p, ..Sampler::greedy() }.cands(&l).iter().map(|x| x.0).collect::<Vec<_>>();
        assert_eq!(kept(1.0, 0.0), [0, 1, 2, 3]);
        assert_eq!(kept(1.0, 0.3), [0, 1]);
        assert_eq!(kept(1.0, 0.2), [0, 1, 2]);
        // As llama.cpp: the cut is on the probabilities before the temperature.
        assert_eq!(kept(2.0, 0.3), [0, 1]);
        assert_eq!(kept(0.5, 0.2), [0, 1, 2]);
        assert_eq!(kept(1.0, 1.0), [0]);
        // After top_k.
        assert_eq!(Sampler { temp: 1.0, top_k: 1, min_p: 0.01, ..Sampler::greedy() }.cands(&l).len(), 1);
        let mut s = Sampler { temp: 1.0, min_p: 0.3, rng: 7, ..Sampler::greedy() };
        assert!((0..200).all(|_| s.pick(&l).unwrap() < 2));
    }

    #[test]
    fn greedy_ignores_seed() {
        for rng in [1, 41, 987654] {
            let mut s = Sampler { rng, ..Sampler::greedy() };
            assert_eq!(s.pick(&[0.1, 0.3, 0.2]).unwrap(), 1);
            assert_eq!(s.rng, rng);
        }
    }

    #[test]
    fn phase_temperature_follows_the_think_state() {
        let mut s = Sampler::greedy();
        s.temp = 0.2;
        assert_eq!(s.phase_temp(true, 0.2), 0.2);
        assert_eq!(s.phase_temp(false, 0.2), 0.2);
        s.think_temp = Some(0.9);
        s.answer_temp = Some(0.6);
        assert_eq!(s.phase_temp(true, 0.2), 0.9);
        assert_eq!(s.phase_temp(false, 0.2), 0.6);
        s.think_temp = None;
        assert_eq!(s.phase_temp(true, 0.2), 0.2);
    }

    #[test]
    fn image_axes_match_qwen_interleaving() {
        let mut x = [0.0; 64];
        x[..32].fill(1.0);
        rope_mrope(&mut x, 64, [1, 2, 3, 4], [11, 11, 10, 0], 1.0);
        for i in 0..32 {
            let angle = (1 + i % 3) as f32;
            assert_eq!((x[i], x[32 + i]), (angle.cos(), angle.sin()));
        }
        assert_eq!((0..6).map(|i| imrope_axis(i, [1, 2, 1, 2])).collect::<Vec<_>>(), [0, 1, 2, 3, 1, 3]);
    }

    #[test]
    fn mrope_matches_neox_for_text_positions() {
        let (n_rot, base, sections) = (64, 1e7f32, [11, 11, 10, 0]);
        for pos in [0usize, 1, 7, 123] {
            let a: Vec<f32> = (0..n_rot).map(|i| (i as f32 * 0.13).sin()).collect();
            let (mut neox, mut mrope) = (a.clone(), a);
            rope_neox(&mut neox, n_rot, pos, base);
            rope_mrope(&mut mrope, n_rot, [pos as i32; 4], sections, base);
            for (x, y) in neox.iter().zip(&mrope) {
                assert!((x - y).abs() < 1e-5, "pos {pos}: {x} vs {y}");
            }
        }
    }

    #[test]
    fn topk_sampling_matches_full_vocab() {
        let n = 4096usize;
        let k_gpu = 32usize;
        let mut logits = vec![0f32; n];
        let mut s = 0x1234_5678_9abc_def0u64;
        for v in &mut logits {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            *v = ((s >> 40) as f32 / (1u64 << 24) as f32) * 16.0 - 8.0;
        }
        // Inject deliberate ties near the top.
        logits[50] = 11.5; logits[12] = 11.5; logits[900] = 11.5;
        let mut ranked: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let topk = &ranked[..k_gpu];

        // History with 3 DRY hits on top tokens (20 + 3 <= 32, well inside headroom).
        let hist = vec![100, 101, 102, 50, 200, 100, 101, 102, 12, 201, 100, 101, 102, 900, 202, 100, 101, 102];
        for (temp, top_k, top_p, min_p) in [(0.6, 20, 0.95, 0.0), (0.8, 20, 0.9, 0.05), (1.0, 28, 1.0, 0.01)] {
            let make = || Sampler {
                temp, top_k, top_p, min_p, rng: 42, dry_mult: 0.8, dry_base: 1.75, dry_allowed: 3,
                hist: hist.clone(), ..Sampler::greedy()
            };
            let mut s_full = make();
            let mut s_mut = make();
            let mut s_topk = make();
            let mut l_mut = logits.clone();
            assert_eq!(s_topk.pick_topk(topk).unwrap(), Some(s_full.pick(&logits).unwrap()));
            assert_eq!(s_mut.pick_mut(&mut l_mut).unwrap(), s_topk.hist.last().copied().unwrap());

            // Also verify speculative `accept_topk` == `accept` == `accept_mut` on both hit and miss drafts.
            for draft in [12usize, 50, 999] {
                let mut a_full = make();
                let mut a_mut = make();
                let mut a_topk = make();
                let mut lm = logits.clone();
                let want = a_full.accept(&logits, draft).unwrap();
                assert_eq!(a_topk.accept_topk(topk, draft).unwrap(), Some(want));
                assert_eq!(a_mut.accept_mut(&mut lm, draft).unwrap(), want);
            }
        }

        // DRY penalties on tokens outside `topk` must NOT trigger fallback even when total `dry.len() > k_gpu - top_k`.
        let topk_ids: std::collections::HashSet<usize> = topk.iter().map(|&(id, _)| id as usize).collect();
        let outside: Vec<usize> = (0..n).filter(|id| !topk_ids.contains(id)).take(18).collect();
        let mut hist_many = Vec::new();
        for &tok in &outside {
            hist_many.extend_from_slice(&[3000, 3001, 3002, tok, 3009]);
        }
        hist_many.extend_from_slice(&[3000, 3001, 3002, 50, 3009, 3000, 3001, 3002, 12, 3009, 3000, 3001, 3002]);
        let mut s_many_full = Sampler {
            temp: 0.6, top_k: 20, top_p: 0.95, rng: 42, dry_mult: 0.8, dry_base: 1.75, dry_allowed: 3,
            hist: hist_many.clone(), ..Sampler::greedy()
        };
        let mut s_many_topk = Sampler {
            temp: 0.6, top_k: 20, top_p: 0.95, rng: 42, dry_mult: 0.8, dry_base: 1.75, dry_allowed: 3,
            hist: hist_many, ..Sampler::greedy()
        };
        assert_eq!(s_many_topk.dry_penalties().len(), 20); // > 12 total, but only 2 inside top-32!
        assert_eq!(s_many_topk.pick_topk(topk).unwrap(), Some(s_many_full.pick(&logits).unwrap()));

        // Exceeding headroom (`top_k + hits_in_topk > k_gpu`) must return `Ok(None)` for clean CPU fallback.
        let mut s_tight = Sampler {
            temp: 0.6, top_k: 31, top_p: 0.95, rng: 42, dry_mult: 0.8, dry_base: 1.75, dry_allowed: 3,
            hist, ..Sampler::greedy()
        };
        assert_eq!(s_tight.pick_topk(topk).unwrap(), None);

        // Non-finite entry must also fall back to full logits (`Ok(None)`).
        let mut bad_topk = topk.to_vec();
        bad_topk[0].1 = f32::NAN;
        let mut s_clean = Sampler { temp: 0.6, top_k: 20, top_p: 0.95, rng: 42, ..Sampler::greedy() };
        assert_eq!(s_clean.pick_topk(&bad_topk).unwrap(), None);
    }

    #[test]
    fn rope_freq_neox_matches_rope_neox_bits() {
        for (head_dim, n_rot, base) in [(32usize, 32usize, 10_000.0f32), (128, 64, 1e6), (128, 128, 1e7)] {
            let profile = RopeFreq::neox(n_rot, base);
            assert_eq!(profile.inv_freq.len(), n_rot / 2);
            assert_eq!(profile.gain, 1.0);
            let mut cs_buf = vec![(0.0f32, 0.0f32); n_rot / 2];
            for pos in [0usize, 1, 7, 123, 4097, 131_072, 262_144] {
                let src: Vec<f32> = (0..head_dim).map(|i| ((i as f32 + pos as f32) * 0.17).sin()).collect();
                let mut ref_x = src.clone();
                let mut prof_x = src.clone();
                let mut cached_x = src.clone();
                rope_neox(&mut ref_x, n_rot, pos, base);
                profile.apply(&mut prof_x, pos);
                profile.fill_sin_cos(pos, &mut cs_buf);
                apply_rope_neox_cs(&mut cached_x, &cs_buf);
                for i in 0..head_dim {
                    assert_eq!(prof_x[i].to_bits(), ref_x[i].to_bits(), "hd={head_dim} n_rot={n_rot} pos={pos} i={i}");
                    assert_eq!(cached_x[i].to_bits(), ref_x[i].to_bits(), "cached hd={head_dim} n_rot={n_rot} pos={pos} i={i}");
                    if i >= n_rot {
                        assert_eq!(cached_x[i].to_bits(), src[i].to_bits(), "partial rot touched dim {i}");
                    }
                }
            }
        }
    }

    #[test]
    fn rope_freq_yarn_scales_frequencies_and_gain() {
        let (dim, base, ctx, factor, fast, slow, gain) = (64usize, 10_000.0f32, 4096usize, 4.0f32, 32.0f32, 1.0f32, 1.2f32);
        let neox = RopeFreq::neox(dim, base);
        let unity = RopeFreq::yarn(dim, base, ctx, 1.0, fast, slow, 1.0);
        for (a, b) in neox.inv_freq.iter().zip(&unity.inv_freq) {
            assert!((a - b).abs() < 1e-15, "{a} vs {b}");
        }
        let yarn = RopeFreq::yarn(dim, base, ctx, factor, fast, slow, gain);
        assert_eq!(yarn.inv_freq.len(), dim / 2);
        assert_eq!(yarn.gain, gain);
        assert!((yarn.inv_freq[0] - neox.inv_freq[0]).abs() < 1e-15);
        let last = dim / 2 - 1;
        assert!((yarn.inv_freq[last] - neox.inv_freq[last] / factor as f64).abs() < 1e-15);
        let cs = yarn.sin_cos(13);
        assert_eq!(cs.len(), dim / 2);
        let (s, c) = cs[0];
        assert!(((s * s + c * c).sqrt() - gain).abs() < 1e-5);
    }

    #[test]
    fn greedy_spec_accept_honors_dry_presence_and_repeat_penalties() {
        let clean = Sampler::greedy();
        assert!(clean.is_raw_greedy());
        assert!(!clean.has_penalties());

        // Presence penalty at temp=0 must not be raw-greedy and must reject a penalized draft.
        let mut s_pres = Sampler { temp: 0.0, presence: 2.0, hist: vec![1], ..Sampler::greedy() };
        assert!(!s_pres.is_raw_greedy());
        let mut logits = vec![0.0, 5.0, 4.0, 1.0];
        assert_eq!(s_pres.accept_mut(&mut logits, 1).unwrap(), Some(2));
        assert_eq!(s_pres.hist, vec![1, 2]);
        assert_eq!(s_pres.accept(&[0.0, 5.0, 1.0, 4.0], 1).unwrap(), Some(3));

        // DRY at temp=0 must reject a cyclic continuation draft.
        let mut s_dry = Sampler {
            temp: 0.0, dry_mult: 3.0, dry_base: 2.0, dry_allowed: 2,
            hist: vec![1, 2, 3, 1, 2], ..Sampler::greedy()
        };
        assert!(!s_dry.is_raw_greedy());
        let mut logits = vec![0.0, 1.0, 1.0, 5.0, 4.0];
        assert_eq!(s_dry.accept_mut(&mut logits, 3).unwrap(), Some(4));
        assert_eq!(s_dry.hist.last(), Some(&4));

        // Repeat penalty at temp=0 must not be raw-greedy.
        let s_rep = Sampler { temp: 0.0, repeat: 1.2, ..Sampler::greedy() };
        assert!(!s_rep.is_raw_greedy());
    }
}
