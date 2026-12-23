use super::cpu_kv::KvBuf;
use super::{LayerState, Model, QSA_POOL, State, swa};

#[inline]
fn kv_truncate(buf: &mut KvBuf, len: usize) {
    match buf {
        KvBuf::F32(v) => v.truncate(len),
        KvBuf::F16(v) => v.truncate(len),
    }
}

fn kv_copy_from(dst: &mut KvBuf, src: &KvBuf) {
    match (dst, src) {
        (KvBuf::F32(d), KvBuf::F32(s)) => {
            d.clear();
            if d.capacity() < s.len() {
                d.reserve_exact(s.len() - d.capacity());
            }
            d.extend_from_slice(s);
        }
        (KvBuf::F16(d), KvBuf::F16(s)) => {
            d.clear();
            if d.capacity() < s.len() {
                d.reserve_exact(s.len() - d.capacity());
            }
            d.extend_from_slice(s);
        }
        _ => unreachable!("KvBuf precision mismatch"),
    }
}

fn kv_slice_clone(buf: &KvBuf, off: usize, len: usize) -> KvBuf {
    match buf {
        KvBuf::F32(v) => KvBuf::F32(v[off..off + len].to_vec()),
        KvBuf::F16(v) => KvBuf::F16(v[off..off + len].to_vec()),
    }
}

fn kv_copy_slice_from(dst: &mut KvBuf, off: usize, src: &KvBuf) {
    match (dst, src) {
        (KvBuf::F32(d), KvBuf::F32(s)) => d[off..off + s.len()].copy_from_slice(s),
        (KvBuf::F16(d), KvBuf::F16(s)) => d[off..off + s.len()].copy_from_slice(s),
        _ => unreachable!("KvBuf precision mismatch"),
    }
}

fn capture_qsa_tail(ik: &[f32], pos: usize) -> Vec<f32> {
    if !ik.is_empty() && pos % QSA_POOL != 0 {
        let n_blocks = pos / QSA_POOL + 1;
        let d = ik.len() / n_blocks;
        ik[ik.len() - d..].to_vec()
    } else {
        Vec::new()
    }
}

fn restore_qsa(ik: &mut Vec<f32>, ik_len: usize, ik_tail: &[f32]) {
    ik.truncate(ik_len);
    if !ik_tail.is_empty() {
        let start = ik_len - ik_tail.len();
        ik[start..ik_len].copy_from_slice(ik_tail);
    }
}

#[derive(Clone, Debug)]
enum LayerSnapshot {
    Recurrent { conv: Vec<f32>, s: Vec<f32> },
    /// Bounded SWA (`window > 0`) copies `k`/`v` because wraparound overwrites in place.
    /// Full-attention (`window == 0`, including QSA) records only `kv_len` and truncates on restore.
    /// `ik_tail` saves the incomplete last QSA block when `pos % QSA_POOL != 0`.
    Attn {
        window: usize,
        kv_len: usize,
        k: Option<KvBuf>,
        v: Option<KvBuf>,
        ik_len: usize,
        ik_tail: Vec<f32>,
    },
}

/// Single full checkpoint used by `State::save_state` / `State::restore_state`.
#[derive(Clone, Debug)]
pub(super) struct StateSnapshot {
    pos: usize,
    rope_pos: [i32; 4],
    kv_precision: super::CpuKvPrecision,
    ple_hist: Vec<f32>,
    ple_prev: [i64; 2],
    layers: Vec<LayerSnapshot>,
}

impl StateSnapshot {
    pub(super) fn capture(st: &State) -> Self {
        let pos = st.pos;
        let layers = st.layers.iter().map(|l| match l {
            LayerState::Recurrent { conv, s } => LayerSnapshot::Recurrent {
                conv: conv.clone(),
                s: s.clone(),
            },
            LayerState::Attn { k, v, ik, window } => {
                let (sk, sv) = if *window > 0 {
                    (Some(k.clone()), Some(v.clone()))
                } else {
                    (None, None)
                };
                LayerSnapshot::Attn {
                    window: *window,
                    kv_len: k.len(),
                    k: sk,
                    v: sv,
                    ik_len: ik.len(),
                    ik_tail: capture_qsa_tail(ik, pos),
                }
            }
        }).collect();
        StateSnapshot {
            pos,
            rope_pos: st.rope_pos,
            kv_precision: st.kv_precision,
            ple_hist: st.ple_hist.clone(),
            ple_prev: st.ple_prev,
            layers,
        }
    }

    pub(super) fn restore_into(&self, st: &mut State) -> anyhow::Result<()> {
        anyhow::ensure!(st.kv_precision == self.kv_precision, "restore_state: KV precision mismatch");
        anyhow::ensure!(st.layers.len() == self.layers.len(), "restore_state: layer count mismatch");
        anyhow::ensure!(
            st.pos >= self.pos,
            "restore_state: saved checkpoint at {} invalidated by rewind to {}",
            self.pos,
            st.pos
        );
        // Validate full-attention prefixes are still present before mutating state.
        for (il, (dst, src)) in st.layers.iter().zip(&self.layers).enumerate() {
            if let (
                LayerState::Attn { k, v, window, .. },
                LayerSnapshot::Attn { window: sw, kv_len, k: None, v: None, .. },
            ) = (dst, src)
            {
                anyhow::ensure!(*window == *sw, "restore_state: window mismatch at layer {il}");
                anyhow::ensure!(
                    k.len() >= *kv_len && v.len() >= *kv_len,
                    "restore_state: full-attention prefix at layer {il} was discarded"
                );
            }
        }
        for (il, (dst, src)) in st.layers.iter_mut().zip(&self.layers).enumerate() {
            match (dst, src) {
                (LayerState::Recurrent { conv, s }, LayerSnapshot::Recurrent { conv: sc, s: ss }) => {
                    conv.clone_from(sc);
                    s.clone_from(ss);
                }
                (
                    LayerState::Attn { k, v, ik, window },
                    LayerSnapshot::Attn { window: sw, kv_len, k: sk, v: sv, ik_len, ik_tail },
                ) => {
                    anyhow::ensure!(*window == *sw, "restore_state: window mismatch at layer {il}");
                    if let (Some(sk), Some(sv)) = (sk, sv) {
                        kv_copy_from(k, sk);
                        kv_copy_from(v, sv);
                    } else {
                        kv_truncate(k, *kv_len);
                        kv_truncate(v, *kv_len);
                    }
                    restore_qsa(ik, *ik_len, ik_tail);
                }
                _ => anyhow::bail!("restore_state: layer kind mismatch at layer {il}"),
            }
        }
        st.pos = self.pos;
        st.rope_pos = self.rope_pos;
        st.ple_hist.clone_from(&self.ple_hist);
        st.ple_prev = self.ple_prev;
        Ok(())
    }

    pub(super) fn payload_bytes(&self) -> usize {
        let mut bytes = self.ple_hist.len() * std::mem::size_of::<f32>();
        for l in &self.layers {
            match l {
                LayerSnapshot::Recurrent { conv, s } => {
                    bytes += (conv.len() + s.len()) * std::mem::size_of::<f32>();
                }
                LayerSnapshot::Attn { k, v, ik_tail, .. } => {
                    if let Some(k) = k { bytes += k.logical_bytes(); }
                    if let Some(v) = v { bytes += v.logical_bytes(); }
                    bytes += ik_tail.len() * std::mem::size_of::<f32>();
                }
            }
        }
        bytes
    }
}

/// Undo record for a single K or V row write in a bounded SWA ring buffer.
/// Stores at most one row (`row_elems * elem_bytes`), so partial-rollback KV overhead
/// scales with rollback depth `R`, not `W * R`.
#[derive(Clone, Debug)]
enum RowUndo {
    Replaced { off: usize, row: KvBuf },
    GrewTo { prev_len: usize },
}

impl RowUndo {
    fn capture(buf: &KvBuf, pos: usize, window: usize, row_width: usize) -> Self {
        let slot = swa::ring_slot(pos, window);
        let off = slot * row_width;
        if off + row_width <= buf.len() {
            RowUndo::Replaced { off, row: kv_slice_clone(buf, off, row_width) }
        } else {
            RowUndo::GrewTo { prev_len: buf.len() }
        }
    }

    fn apply(&self, buf: &mut KvBuf) {
        match self {
            RowUndo::Replaced { off, row } => kv_copy_slice_from(buf, *off, row),
            RowUndo::GrewTo { prev_len } => kv_truncate(buf, *prev_len),
        }
    }

    fn logical_bytes(&self) -> usize {
        match self {
            RowUndo::Replaced { row, .. } => row.logical_bytes(),
            RowUndo::GrewTo { .. } => 0,
        }
    }

    fn allocated_bytes(&self) -> usize {
        match self {
            RowUndo::Replaced { row, .. } => row.allocated_bytes(),
            RowUndo::GrewTo { .. } => 0,
        }
    }
}

#[derive(Clone, Debug)]
enum LayerAttnUndo {
    Swa { layer: usize, window: usize, k: RowUndo, v: RowUndo, ik_len: usize, ik_tail: Vec<f32> },
    Full { layer: usize, kv_len: usize, ik_len: usize, ik_tail: Vec<f32> },
}

/// Per-token attention/position undo entry (NO DeltaNet or PLE copies per token).
#[derive(Clone, Debug)]
struct StepUndo {
    pos: usize,
    rope_pos: [i32; 4],
    attn: Vec<LayerAttnUndo>,
}

impl StepUndo {
    fn capture_before(st: &State, row_width: usize) -> Self {
        let pos = st.pos;
        let attn = st.layers.iter().enumerate().filter_map(|(layer, l)| match l {
            LayerState::Recurrent { .. } => None,
            LayerState::Attn { k, v, ik, window } => {
                let ik_tail = capture_qsa_tail(ik, pos);
                if *window > 0 {
                    Some(LayerAttnUndo::Swa {
                        layer,
                        window: *window,
                        k: RowUndo::capture(k, pos, *window, row_width),
                        v: RowUndo::capture(v, pos, *window, row_width),
                        ik_len: ik.len(),
                        ik_tail,
                    })
                } else {
                    Some(LayerAttnUndo::Full { layer, kv_len: k.len(), ik_len: ik.len(), ik_tail })
                }
            }
        }).collect();
        StepUndo { pos, rope_pos: st.rope_pos, attn }
    }

    fn apply_attn(&self, st: &mut State) -> anyhow::Result<()> {
        for entry in &self.attn {
            match entry {
                LayerAttnUndo::Swa { layer, window: uw, k: uk, v: uv, ik_len, ik_tail } => {
                    let LayerState::Attn { k, v, ik, window } = &mut st.layers[*layer] else {
                        anyhow::bail!("rollback: layer kind mismatch at layer {layer}");
                    };
                    anyhow::ensure!(*window == *uw, "rollback: window mismatch at layer {layer}");
                    uk.apply(k);
                    uv.apply(v);
                    restore_qsa(ik, *ik_len, ik_tail);
                }
                LayerAttnUndo::Full { layer, kv_len, ik_len, ik_tail } => {
                    let LayerState::Attn { k, v, ik, window } = &mut st.layers[*layer] else {
                        anyhow::bail!("rollback: layer kind mismatch at layer {layer}");
                    };
                    anyhow::ensure!(*window == 0, "rollback: window mismatch at layer {layer}");
                    kv_truncate(k, *kv_len);
                    kv_truncate(v, *kv_len);
                    restore_qsa(ik, *ik_len, ik_tail);
                }
            }
        }
        st.pos = self.pos;
        st.rope_pos = self.rope_pos;
        Ok(())
    }

    fn kv_logical_bytes(&self) -> usize {
        self.attn.iter().map(|l| match l {
            LayerAttnUndo::Swa { k, v, .. } => k.logical_bytes() + v.logical_bytes(),
            LayerAttnUndo::Full { .. } => 0,
        }).sum()
    }

    fn kv_allocated_bytes(&self) -> usize {
        self.attn.iter().map(|l| match l {
            LayerAttnUndo::Swa { k, v, .. } => k.allocated_bytes() + v.allocated_bytes(),
            LayerAttnUndo::Full { .. } => 0,
        }).sum()
    }

    fn total_bytes(&self) -> usize {
        self.attn.iter().map(|l| match l {
            LayerAttnUndo::Swa { k, v, ik_tail, .. } => {
                k.logical_bytes() + v.logical_bytes() + ik_tail.len() * std::mem::size_of::<f32>()
            }
            LayerAttnUndo::Full { ik_tail, .. } => ik_tail.len() * std::mem::size_of::<f32>(),
        }).sum()
    }
}

/// Bounded rollback journal captured only during `Model::verify_with_rollback`:
/// - SWA KV (`window > 0`): `O(R)` overwritten-row undo records (never `O(W * R)`).
/// - Full-attention KV (`window == 0`): `O(1)` length truncation.
/// - QSA indexer (`ik`): `O(1)` length + optional incomplete tail block.
/// - DeltaNet (`conv`, `s`) and PLE (`ple_hist`, `ple_prev`): **one** `O(1)` base checkpoint at `start`,
///   replayed over the accepted prefix on `Model::rollback_tokens`.
#[derive(Debug)]
pub(super) struct RollbackJournal {
    start: usize,
    /// Exact `st.pos` expected for this journal to remain valid.
    end: usize,
    /// Verified token IDs accepted in `start..end`, used to validate `rollback_tokens` prefixes before mutation.
    tokens: Vec<u32>,
    base_recurrent: Vec<(usize, Vec<f32>, Vec<f32>)>,
    base_ple_hist: Vec<f32>,
    base_ple_prev: [i64; 2],
    has_ple: bool,
    steps: Vec<StepUndo>,
}

impl RollbackJournal {
    fn has_recurrent_or_ple(&self) -> bool {
        !self.base_recurrent.is_empty() || self.has_ple
    }

    fn restore_base_recurrent_and_ple(&self, st: &mut State) -> anyhow::Result<()> {
        for (il, conv_src, s_src) in &self.base_recurrent {
            let LayerState::Recurrent { conv, s } = &mut st.layers[*il] else {
                anyhow::bail!("rollback: layer kind mismatch at layer {il}");
            };
            conv.clone_from(conv_src);
            s.clone_from(s_src);
        }
        st.ple_hist.clone_from(&self.base_ple_hist);
        st.ple_prev = self.base_ple_prev;
        Ok(())
    }

    pub(super) fn kv_logical_bytes(&self) -> usize {
        self.steps.iter().map(StepUndo::kv_logical_bytes).sum()
    }

    pub(super) fn kv_allocated_bytes(&self) -> usize {
        self.steps.iter().map(StepUndo::kv_allocated_bytes).sum()
    }

    pub(super) fn total_bytes(&self) -> usize {
        let mut bytes = self.base_ple_hist.len() * std::mem::size_of::<f32>()
            + self.tokens.len() * std::mem::size_of::<u32>();
        for (_, conv, s) in &self.base_recurrent {
            bytes += (conv.len() + s.len()) * std::mem::size_of::<f32>();
        }
        bytes += self.steps.iter().map(StepUndo::total_bytes).sum::<usize>();
        bytes
    }

    pub(super) fn len(&self) -> usize {
        self.steps.len()
    }
}

fn invalidate_saved_if_rewound(st: &mut State) {
    if let Some(saved) = &st.saved {
        if st.pos < saved.pos {
            st.saved = None;
        }
    }
}

pub(super) fn save_state(st: &mut State) -> anyhow::Result<()> {
    st.saved = Some(Box::new(StateSnapshot::capture(st)));
    Ok(())
}

pub(super) fn restore_state(st: &mut State) -> anyhow::Result<()> {
    let saved = st.saved.take().ok_or_else(|| anyhow::anyhow!("restore_state without save_state"))?;
    let res = saved.restore_into(st);
    if res.is_ok() {
        st.saved = Some(saved);
        st.undo = None;
    } else if st.pos >= saved.pos {
        // Keep the checkpoint if the error was unrelated to rewinding past it.
        st.saved = Some(saved);
    }
    res
}

pub(super) fn commit_rollback(st: &mut State) {
    st.undo = None;
}

pub(super) fn rollback(st: &mut State, start: usize, keep: usize) -> anyhow::Result<()> {
    let mut undo = st.undo.take().ok_or_else(|| anyhow::anyhow!("rollback without verify_with_rollback"))?;
    if undo.start != start || undo.end != st.pos || !(1..=undo.steps.len()).contains(&keep) {
        let expected = undo.end;
        st.undo = Some(undo);
        anyhow::bail!("rollback: keep {keep} of verify at {start} (pos {}, expected {expected})", st.pos);
    }
    if undo.has_recurrent_or_ple() {
        st.undo = Some(undo);
        anyhow::bail!("rollback on DeltaNet/PLE state requires Model::rollback_tokens");
    }
    let res = (|| -> anyhow::Result<()> {
        for step in undo.steps[keep..].iter().rev() {
            step.apply_attn(st)?;
        }
        Ok(())
    })();
    if res.is_ok() {
        undo.steps.truncate(keep);
        undo.tokens.truncate(keep);
        undo.end = start + keep;
        invalidate_saved_if_rewound(st);
        st.undo = Some(undo);
    } else {
        st.undo = Some(undo);
    }
    res
}

pub(super) fn verify_with_rollback(m: &Model<'_>, st: &mut State, toks: &[u32]) -> anyhow::Result<Vec<f32>> {
    anyhow::ensure!(!toks.is_empty(), "verify_with_rollback: empty tokens");
    let start = st.pos;
    let row_width = m.cfg.n_head_kv * m.cfg.head_dim;
    let base_recurrent: Vec<(usize, Vec<f32>, Vec<f32>)> = st.layers.iter().enumerate().filter_map(|(il, l)| match l {
        LayerState::Recurrent { conv, s } => Some((il, conv.clone(), s.clone())),
        LayerState::Attn { .. } => None,
    }).collect();
    let has_ple = !st.ple_hist.is_empty() || m.cfg.n_embd_ple > 0;
    let base_ple_hist = if has_ple { st.ple_hist.clone() } else { Vec::new() };
    let base_ple_prev = st.ple_prev;

    let mut steps = Vec::with_capacity(toks.len());
    let mut logits = Vec::new();
    for &tok in toks {
        steps.push(StepUndo::capture_before(st, row_width));
        logits = m.step_raw(st, tok);
    }
    let end = st.pos;
    st.undo = Some(Box::new(RollbackJournal {
        start,
        end,
        tokens: toks.to_vec(),
        base_recurrent,
        base_ple_hist,
        base_ple_prev,
        has_ple,
        steps,
    }));
    Ok(logits)
}

pub(super) fn rollback_tokens(m: &Model<'_>, st: &mut State, start: usize, keep: usize, toks: &[u32]) -> anyhow::Result<()> {
    anyhow::ensure!((1..=toks.len()).contains(&keep), "rollback_tokens: keep {keep} out of range 1..={}", toks.len());
    let mut undo = st.undo.take().ok_or_else(|| anyhow::anyhow!("rollback_tokens without verify_with_rollback"))?;
    if undo.start != start || undo.end != st.pos {
        let expected = undo.end;
        st.undo = Some(undo);
        anyhow::bail!("rollback_tokens: stale journal for verify at {start} (pos {}, expected {expected})", st.pos);
    }

    let nsnap = undo.len();
    let check_len = keep.min(nsnap);
    if toks[..check_len] != undo.tokens[..check_len] {
        st.undo = Some(undo);
        anyhow::bail!("rollback_tokens: accepted prefix mismatch for verify at {start}");
    }
    if keep <= nsnap && !undo.has_recurrent_or_ple() {
        st.undo = Some(undo);
        return rollback(st, start, keep);
    }

    if keep <= nsnap {
        // Unwind attention/QSA/position to `start`, restore single O(1) recurrent/PLE checkpoint,
        // and replay the accepted prefix `toks[..keep]`.
        for step in undo.steps.iter().rev() {
            step.apply_attn(st)?;
        }
        undo.restore_base_recurrent_and_ple(st)?;
        for &tok in &toks[..keep] {
            let _ = m.step_raw(st, tok);
        }
        undo.steps.truncate(keep);
        undo.tokens.truncate(keep);
        undo.end = start + keep;
        invalidate_saved_if_rewound(st);
        st.undo = Some(undo);
        return Ok(());
    }

    // `keep > nsnap`: roll back to `nsnap` (if needed), then replay `toks[nsnap..keep]` as ordinary steps
    // and release the journal cleanly.
    if undo.has_recurrent_or_ple() {
        for step in undo.steps.iter().rev() {
            step.apply_attn(st)?;
        }
        undo.restore_base_recurrent_and_ple(st)?;
        for &tok in &toks[..nsnap] {
            let _ = m.step_raw(st, tok);
        }
    }
    invalidate_saved_if_rewound(st);
    for &tok in &toks[nsnap..keep] {
        let _ = m.step_raw(st, tok);
    }
    // Journal is intentionally released because state has advanced past `nsnap`.
    st.undo = None;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::LayerKind;
    use crate::gguf::Gguf;
    use crate::model::CpuKvPrecision;

    #[test]
    fn cpu_save_restore_and_rollback_across_swa_ring_wraps_f32_and_f16() {
        let p = std::env::temp_dir().join(format!("strata-cpu-swa-rollback-{}.gguf", std::process::id()));
        let w = 4usize;
        {
            let mut g = Vec::new();
            let s = |b: &mut Vec<u8>, x: &str| { b.extend((x.len() as u64).to_le_bytes()); b.extend(x.as_bytes()); };
            let kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| { s(b, k); b.extend(4u32.to_le_bytes()); b.extend(v.to_le_bytes()); };
            let kv_f32 = |b: &mut Vec<u8>, k: &str, v: f32| { s(b, k); b.extend(6u32.to_le_bytes()); b.extend(v.to_le_bytes()); };
            let kv_str = |b: &mut Vec<u8>, k: &str, v: &str| { s(b, k); b.extend(8u32.to_le_bytes()); s(b, v); };
            let kv_bools = |b: &mut Vec<u8>, k: &str, vs: &[bool]| {
                s(b, k); b.extend(9u32.to_le_bytes()); b.extend(7u32.to_le_bytes()); b.extend((vs.len() as u64).to_le_bytes());
                for &v in vs { b.push(u8::from(v)); }
            };
            let (vocab, emb, ff, nh, nkv, hd) = (16u64, 16u64, 32u64, 2u64, 2u64, 8u64);
            let mut tensors = vec![
                ("token_embd.weight".to_string(), vec![emb, vocab]),
                ("output_norm.weight".to_string(), vec![emb]),
                ("output.weight".to_string(), vec![emb, vocab]),
            ];
            for il in 0..2 {
                for (name, dims) in [
                    ("attn_norm.weight", vec![emb]),
                    ("attn_q_norm.weight", vec![hd]),
                    ("attn_k_norm.weight", vec![hd]),
                    ("attn_q.weight", vec![emb, nh * hd]),
                    ("attn_k.weight", vec![emb, nkv * hd]),
                    ("attn_v.weight", vec![emb, nkv * hd]),
                    ("attn_output.weight", vec![nh * hd, emb]),
                    ("ffn_norm.weight", vec![emb]),
                    ("ffn_gate.weight", vec![emb, ff]),
                    ("ffn_up.weight", vec![emb, ff]),
                    ("ffn_down.weight", vec![ff, emb]),
                ] { tensors.push((format!("blk.{il}.{name}"), dims)); }
            }
            g.extend(b"GGUF"); g.extend(3u32.to_le_bytes()); g.extend((tensors.len() as u64).to_le_bytes()); g.extend(10u64.to_le_bytes());
            kv_str(&mut g, "general.architecture", "qwen3");
            kv_u32(&mut g, "qwen3.block_count", 2);
            kv_u32(&mut g, "qwen3.embedding_length", emb as u32);
            kv_u32(&mut g, "qwen3.feed_forward_length", ff as u32);
            kv_u32(&mut g, "qwen3.attention.head_count", nh as u32);
            kv_u32(&mut g, "qwen3.attention.head_count_kv", nkv as u32);
            kv_u32(&mut g, "qwen3.attention.key_length", hd as u32);
            kv_f32(&mut g, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
            kv_u32(&mut g, "qwen3.attention.sliding_window", w as u32);
            kv_bools(&mut g, "qwen3.attention.sliding_window_pattern", &[true, false]);
            let mut off = 0u64;
            let mut blobs = Vec::new();
            let mut seed = 0x51a0_0001u32;
            for (name, dims) in &tensors {
                s(&mut g, name);
                g.extend((dims.len() as u32).to_le_bytes());
                for &d in dims { g.extend(d.to_le_bytes()); }
                g.extend(0u32.to_le_bytes());
                g.extend(off.to_le_bytes());
                let n = dims.iter().product::<u64>() as usize;
                let norm = name.ends_with("_norm.weight");
                let mut blob = Vec::with_capacity(n * 4);
                for _ in 0..n {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let v = if norm { 1.0f32 } else { (seed >> 8) as f32 / 134217728.0 - 0.0625 };
                    blob.extend(v.to_le_bytes());
                }
                while blob.len() % 32 != 0 { blob.push(0); }
                off += blob.len() as u64;
                blobs.push(blob);
            }
            while g.len() % 32 != 0 { g.push(0); }
            for b in blobs { g.extend(b); }
            std::fs::write(&p, g).unwrap();
        }

        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();
        let row_elems = m.cfg.n_head_kv * m.cfg.head_dim;
        let prefix: Vec<u32> = (0..5).map(|i| (i * 3 + 1) % m.cfg.n_vocab as u32).collect();
        let verify_toks: Vec<u32> = (0..10).map(|i| (i * 7 + 2) % m.cfg.n_vocab as u32).collect();
        let cont_tok = 9u32;

        for prec in [CpuKvPrecision::F32, CpuKvPrecision::F16] {
            let eb = prec.elem_bytes();
            let mut st = State::new_with_kv(&m.cfg, prec);
            assert_eq!(st.rollback_kv_bytes(), 0);
            assert_eq!(st.rollback_total_bytes(), 0);
            assert_eq!(st.saved_state_bytes(), 0);
            assert!(st.restore_state().is_err(), "restore_state without save_state must fail");
            assert!(st.rollback(0, 1).is_err(), "rollback without verify_with_rollback must fail");

            m.prefill(&mut st, &prefix, &mut |_| {});
            // Ordinary prefill must not allocate rollback or checkpoint buffers.
            assert_eq!(st.rollback_kv_bytes(), 0);
            assert_eq!(st.rollback_total_bytes(), 0);
            assert_eq!(st.saved_state_bytes(), 0);

            let saved_pos = st.pos;
            st.save_state().unwrap();
            assert_eq!(st.saved_state_bytes(), 2 * w * row_elems * eb);

            // Feed 10 tokens (2.5 * W), overwriting every SWA ring slot multiple times.
            for &tok in &verify_toks {
                let _ = m.step(&mut st, tok);
            }
            assert_eq!(st.rollback_kv_bytes(), 0, "ordinary step must not record rollback state");
            st.restore_state().unwrap();
            assert_eq!(st.pos, saved_pos);
            assert_eq!(st.rope_pos, [saved_pos as i32; 4]);
            let mut ref_saved = State::new_with_kv(&m.cfg, prec);
            m.prefill(&mut ref_saved, &prefix, &mut |_| {});
            assert_eq!(m.step(&mut st, cont_tok), m.step(&mut ref_saved, cont_tok), "restore_state mismatch ({:?})", prec);

            // Check bounded partial rollback across repeated ring wraps and verify O(R) KV overhead.
            let expected_journal_kv = verify_toks.len() * 2 * row_elems * eb;
            let old_full_snap_kv = verify_toks.len() * 2 * w * row_elems * eb;
            for keep in [6usize, 3, 1] {
                let mut rb = State::new_with_kv(&m.cfg, prec);
                m.prefill(&mut rb, &prefix, &mut |_| {});
                let start = rb.pos;
                m.verify_with_rollback(&mut rb, &verify_toks).unwrap();
                assert_eq!(rb.rollback_kv_bytes(), expected_journal_kv, "journal KV must scale with R, not W*R ({:?})", prec);
                assert_eq!(rb.rollback_kv_allocated_bytes(), expected_journal_kv);
                assert!(rb.rollback_kv_bytes() * w == old_full_snap_kv);
                if keep == 6 {
                    eprintln!(
                        "rollback-mem ({:?}, W={w}, R={}): full-snap={}B -> undo-journal={}B ({}x smaller)",
                        prec, verify_toks.len(), old_full_snap_kv, rb.rollback_kv_bytes(), w
                    );
                }

                assert!(rb.rollback(start + 1, 1).is_err(), "wrong start must fail");
                assert!(rb.rollback(start, 0).is_err(), "keep=0 must fail");
                assert!(rb.rollback(start, verify_toks.len() + 1).is_err(), "keep>len must fail");
                rb.rollback(start, keep).unwrap();

                assert_eq!(rb.pos, start + keep);
                assert_eq!(rb.rope_pos, [(start + keep) as i32; 4]);
                assert_eq!(rb.rollback_kv_bytes(), keep * 2 * row_elems * eb, "journal must shrink to keep");
                let LayerState::Attn { k: sk, v: sv, window, .. } = &rb.layers[0] else { unreachable!() };
                assert_eq!(*window, w);
                assert!(sk.allocated_bytes() <= w * row_elems * eb, "SWA K exceeded window after rollback");
                assert!(sv.allocated_bytes() <= w * row_elems * eb, "SWA V exceeded window after rollback");
                let LayerState::Attn { k: fk, v: fv, window: fw, .. } = &rb.layers[1] else { unreachable!() };
                assert_eq!(*fw, 0);
                assert_eq!(fk.len(), (start + keep) * row_elems);
                assert_eq!(fv.len(), (start + keep) * row_elems);

                let mut ref_rb = State::new_with_kv(&m.cfg, prec);
                m.prefill(&mut ref_rb, &prefix, &mut |_| {});
                for &tok in &verify_toks[..keep] {
                    let _ = m.step(&mut ref_rb, tok);
                }
                assert_eq!(
                    m.step(&mut rb, cont_tok),
                    m.step(&mut ref_rb, cont_tok),
                    "rollback keep={keep} continuation mismatch ({:?})",
                    prec
                );
            }

            // Check rollback_tokens replay path when keep exceeds captured snapshot count (and releases journal).
            let mut rt = State::new_with_kv(&m.cfg, prec);
            m.prefill(&mut rt, &prefix, &mut |_| {});
            let start = rt.pos;
            m.verify_with_rollback(&mut rt, &verify_toks[..3]).unwrap();
            let mut bad_toks = verify_toks.clone();
            bad_toks[1] = (bad_toks[1] + 1) % m.cfg.n_vocab as u32;
            let pos_before_bad = rt.pos;
            let bytes_before_bad = rt.rollback_total_bytes();
            assert!(
                m.rollback_tokens(&mut rt, start, 7, &bad_toks).is_err(),
                "mismatched accepted prefix must fail before mutating state ({:?})",
                prec
            );
            assert_eq!(rt.pos, pos_before_bad, "failed prefix check must not mutate pos");
            assert_eq!(rt.rollback_total_bytes(), bytes_before_bad, "failed prefix check must keep journal");
            m.rollback_tokens(&mut rt, start, 7, &verify_toks).unwrap();
            assert_eq!(rt.rollback_total_bytes(), 0, "journal must be released after replay past nsnap");
            assert!(rt.rollback(start, 1).is_err(), "stale rollback after replay past nsnap must fail");
            let mut ref_rt = State::new_with_kv(&m.cfg, prec);
            m.prefill(&mut ref_rt, &prefix, &mut |_| {});
            for &tok in &verify_toks[..7] {
                let _ = m.step(&mut ref_rt, tok);
            }
            assert_eq!(
                m.step(&mut rt, cont_tok),
                m.step(&mut ref_rt, cont_tok),
                "rollback_tokens replay mismatch ({:?})",
                prec
            );

            // Lifecycle: verify -> ordinary step invalidates journal -> stale rollback rejected.
            let mut life = State::new_with_kv(&m.cfg, prec);
            m.prefill(&mut life, &prefix, &mut |_| {});
            let lstart = life.pos;
            m.verify_with_rollback(&mut life, &verify_toks[..4]).unwrap();
            assert!(life.rollback_total_bytes() > 0);
            let _ = m.step(&mut life, cont_tok);
            assert_eq!(life.rollback_total_bytes(), 0, "ordinary step must release rollback journal");
            assert!(life.rollback(lstart, 2).is_err(), "stale rollback after ordinary step must fail");
            assert!(m.rollback_tokens(&mut life, lstart, 2, &verify_toks[..4]).is_err());

            // Lifecycle: repeated rollback (6 -> 3 -> 1) on the same journal.
            let mut rep = State::new_with_kv(&m.cfg, prec);
            m.prefill(&mut rep, &prefix, &mut |_| {});
            let rstart = rep.pos;
            m.verify_with_rollback(&mut rep, &verify_toks).unwrap();
            rep.rollback(rstart, 6).unwrap();
            assert_eq!(rep.pos, rstart + 6);
            assert_eq!(rep.rollback_kv_bytes(), 6 * 2 * row_elems * eb);
            rep.rollback(rstart, 3).unwrap();
            assert_eq!(rep.pos, rstart + 3);
            assert_eq!(rep.rollback_kv_bytes(), 3 * 2 * row_elems * eb);
            rep.rollback(rstart, 1).unwrap();
            assert_eq!(rep.pos, rstart + 1);
            assert_eq!(rep.rollback_kv_bytes(), 2 * row_elems * eb);
            let mut ref_rep = State::new_with_kv(&m.cfg, prec);
            m.prefill(&mut ref_rep, &prefix, &mut |_| {});
            let _ = m.step(&mut ref_rep, verify_toks[0]);
            assert_eq!(m.step(&mut rep, cont_tok), m.step(&mut ref_rep, cont_tok), "repeated rollback mismatch ({:?})", prec);

            // Lifecycle: explicit commit releases journal without modifying state.
            let mut com = State::new_with_kv(&m.cfg, prec);
            m.prefill(&mut com, &prefix, &mut |_| {});
            let cstart = com.pos;
            m.verify_with_rollback(&mut com, &verify_toks[..4]).unwrap();
            com.commit_rollback();
            assert_eq!(com.rollback_total_bytes(), 0);
            assert_eq!(com.pos, cstart + 4);
            assert!(com.rollback(cstart, 2).is_err(), "rollback after commit must fail");

            // Lifecycle: rollback past a saved checkpoint permanently invalidates it.
            let mut inv = State::new_with_kv(&m.cfg, prec);
            m.prefill(&mut inv, &prefix, &mut |_| {});
            let istart = inv.pos;
            m.verify_with_rollback(&mut inv, &verify_toks[..6]).unwrap();
            inv.save_state().unwrap();
            assert!(inv.saved_state_bytes() > 0);
            inv.rollback(istart, 2).unwrap();
            assert_eq!(inv.saved_state_bytes(), 0, "rewinding past saved checkpoint must invalidate it");
            assert!(inv.restore_state().is_err(), "restore of invalidated checkpoint must fail");
            for &tok in &verify_toks[2..6] { let _ = m.step(&mut inv, tok); }
            assert!(inv.restore_state().is_err(), "restore must remain rejected after re-advancing");
        }
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn cpu_hybrid_deltanet_rollback_replay_matches_sequential() {
        let p = std::env::temp_dir().join(format!("strata-cpu-hybrid-rollback-{}.gguf", std::process::id()));
        let (vocab, emb, ff, nh, nkv, hd, d_state, n_group, dt_rank, conv_k) =
            (16u64, 16u64, 32u64, 2u64, 1u64, 8u64, 4u64, 1u64, 2u64, 3u64);
        let d_inner = dt_rank * d_state;
        let qkv_ch = d_inner + 2 * n_group * d_state;
        let dv = d_inner / dt_rank;
        {
            let mut g = Vec::new();
            let s = |b: &mut Vec<u8>, x: &str| { b.extend((x.len() as u64).to_le_bytes()); b.extend(x.as_bytes()); };
            let kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| { s(b, k); b.extend(4u32.to_le_bytes()); b.extend(v.to_le_bytes()); };
            let kv_f32 = |b: &mut Vec<u8>, k: &str, v: f32| { s(b, k); b.extend(6u32.to_le_bytes()); b.extend(v.to_le_bytes()); };
            let kv_str = |b: &mut Vec<u8>, k: &str, v: &str| { s(b, k); b.extend(8u32.to_le_bytes()); s(b, v); };
            let mut tensors = vec![
                ("token_embd.weight".to_string(), vec![emb, vocab]),
                ("output_norm.weight".to_string(), vec![emb]),
                ("output.weight".to_string(), vec![emb, vocab]),
            ];
            for (name, dims) in [
                ("attn_norm.weight", vec![emb]),
                ("attn_qkv.weight", vec![emb, qkv_ch]),
                ("attn_gate.weight", vec![emb, d_inner]),
                ("ssm_beta.weight", vec![emb, dt_rank]),
                ("ssm_alpha.weight", vec![emb, dt_rank]),
                ("ssm_dt.bias", vec![dt_rank]),
                ("ssm_a", vec![dt_rank]),
                ("ssm_conv1d.weight", vec![conv_k, qkv_ch]),
                ("ssm_norm.weight", vec![dv]),
                ("ssm_out.weight", vec![d_inner, emb]),
                ("post_attention_norm.weight", vec![emb]),
                ("ffn_gate.weight", vec![emb, ff]),
                ("ffn_up.weight", vec![emb, ff]),
                ("ffn_down.weight", vec![ff, emb]),
            ] { tensors.push((format!("blk.0.{name}"), dims)); }
            for (name, dims) in [
                ("attn_norm.weight", vec![emb]),
                ("attn_q_norm.weight", vec![hd]),
                ("attn_k_norm.weight", vec![hd]),
                ("attn_q.weight", vec![emb, 2 * nh * hd]),
                ("attn_k.weight", vec![emb, nkv * hd]),
                ("attn_v.weight", vec![emb, nkv * hd]),
                ("attn_output.weight", vec![nh * hd, emb]),
                ("post_attention_norm.weight", vec![emb]),
                ("ffn_gate.weight", vec![emb, ff]),
                ("ffn_up.weight", vec![emb, ff]),
                ("ffn_down.weight", vec![ff, emb]),
            ] { tensors.push((format!("blk.1.{name}"), dims)); }

            g.extend(b"GGUF"); g.extend(3u32.to_le_bytes()); g.extend((tensors.len() as u64).to_le_bytes()); g.extend(14u64.to_le_bytes());
            kv_str(&mut g, "general.architecture", "qwen35");
            kv_u32(&mut g, "qwen35.block_count", 2);
            kv_u32(&mut g, "qwen35.embedding_length", emb as u32);
            kv_u32(&mut g, "qwen35.feed_forward_length", ff as u32);
            kv_u32(&mut g, "qwen35.attention.head_count", nh as u32);
            kv_u32(&mut g, "qwen35.attention.head_count_kv", nkv as u32);
            kv_u32(&mut g, "qwen35.attention.key_length", hd as u32);
            kv_f32(&mut g, "qwen35.attention.layer_norm_rms_epsilon", 1e-6);
            kv_u32(&mut g, "qwen35.full_attention_interval", 2);
            kv_u32(&mut g, "qwen35.ssm.conv_kernel", conv_k as u32);
            kv_u32(&mut g, "qwen35.ssm.state_size", d_state as u32);
            kv_u32(&mut g, "qwen35.ssm.group_count", n_group as u32);
            kv_u32(&mut g, "qwen35.ssm.time_step_rank", dt_rank as u32);
            kv_u32(&mut g, "qwen35.ssm.inner_size", d_inner as u32);

            let mut off = 0u64;
            let mut blobs = Vec::new();
            let mut seed = 0x71b5_0003u32;
            for (name, dims) in &tensors {
                s(&mut g, name);
                g.extend((dims.len() as u32).to_le_bytes());
                for &d in dims { g.extend(d.to_le_bytes()); }
                g.extend(0u32.to_le_bytes());
                g.extend(off.to_le_bytes());
                let n = dims.iter().product::<u64>() as usize;
                let norm = name.ends_with("_norm.weight");
                let neg_a = name.ends_with("ssm_a");
                let mut blob = Vec::with_capacity(n * 4);
                for _ in 0..n {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let v = if norm { 1.0f32 } else if neg_a { -0.5f32 } else { (seed >> 8) as f32 / 134217728.0 - 0.0625 };
                    blob.extend(v.to_le_bytes());
                }
                while blob.len() % 32 != 0 { blob.push(0); }
                off += blob.len() as u64;
                blobs.push(blob);
            }
            while g.len() % 32 != 0 { g.push(0); }
            for b in blobs { g.extend(b); }
            std::fs::write(&p, g).unwrap();
        }

        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();
        assert_eq!(m.cfg.layers, vec![LayerKind::Delta, LayerKind::Attn]);
        let prefix: Vec<u32> = vec![1, 4, 7];
        let verify_toks: Vec<u32> = vec![2, 5, 8, 11, 14, 3, 6, 9];
        let cont_tok = 12u32;
        let single_delta_bytes =
            ((conv_k - 1) * qkv_ch + dt_rank * dv * d_state) as usize * std::mem::size_of::<f32>();

        for prec in [CpuKvPrecision::F32, CpuKvPrecision::F16] {
            let mut st = State::new_with_kv(&m.cfg, prec);
            m.prefill(&mut st, &prefix, &mut |_| {});
            let start = st.pos;
            m.verify_with_rollback(&mut st, &verify_toks).unwrap();
            assert_eq!(st.rollback_kv_bytes(), 0);
            assert_eq!(
                st.rollback_total_bytes(),
                single_delta_bytes + verify_toks.len() * std::mem::size_of::<u32>()
            );
            if prec == CpuKvPrecision::F32 {
                eprintln!(
                    "hybrid-deltanet-rollback-mem (R={}): per-token={}B -> single-cp+toks={}B",
                    verify_toks.len(),
                    verify_toks.len() * single_delta_bytes,
                    st.rollback_total_bytes(),
                );
            }
            // Direct State::rollback on DeltaNet state must refuse instead of leaving recurrent state stale.
            assert!(st.rollback(start, 3).is_err());

            // Mismatched accepted prefix must fail before mutating state.
            let mut bad_toks = verify_toks.clone();
            bad_toks[2] = 0;
            let pos_before = st.pos;
            let bytes_before = st.rollback_total_bytes();
            assert!(m.rollback_tokens(&mut st, start, 6, &bad_toks).is_err());
            assert_eq!(st.pos, pos_before);
            assert_eq!(st.rollback_total_bytes(), bytes_before);

            // Repeated rollback_tokens across 6 -> 3 on the same journal.
            m.rollback_tokens(&mut st, start, 6, &verify_toks).unwrap();
            m.rollback_tokens(&mut st, start, 3, &verify_toks).unwrap();
            let mut ref_st = State::new_with_kv(&m.cfg, prec);
            m.prefill(&mut ref_st, &prefix, &mut |_| {});
            for &tok in &verify_toks[..3] { let _ = m.step(&mut ref_st, tok); }
            assert_eq!(
                m.step(&mut st, cont_tok),
                m.step(&mut ref_st, cont_tok),
                "hybrid DeltaNet rollback_tokens continuation mismatch ({:?})",
                prec
            );
            assert_eq!(st.rollback_total_bytes(), 0);
        }
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn cpu_state_snapshot_restores_deltanet_qsa_and_ple() {
        let mut st = State {
            layers: vec![
                LayerState::Recurrent {
                    conv: vec![1.0, 2.0, 3.0],
                    s: vec![4.0, 5.0, 6.0, 7.0],
                },
                LayerState::Attn {
                    k: KvBuf::F32(vec![10.0, 11.0, 12.0, 13.0]),
                    v: KvBuf::F32(vec![20.0, 21.0, 22.0, 23.0]),
                    // Two QSA blocks (d=2): block 0 complete, block 1 incomplete at pos=6 (6 % 4 == 2).
                    ik: vec![1.0, 2.0, 0.25, 0.5],
                    window: 0,
                },
                LayerState::Attn {
                    k: KvBuf::F16(vec![half::f16::from_f32(1.0), half::f16::from_f32(2.0), half::f16::from_f32(3.0)]),
                    v: KvBuf::F16(vec![half::f16::from_f32(4.0), half::f16::from_f32(5.0), half::f16::from_f32(6.0)]),
                    ik: Vec::new(),
                    window: 3,
                },
            ],
            pos: 6,
            rope_pos: [6, 6, 6, 6],
            kv_precision: CpuKvPrecision::F32,
            ple_hist: vec![0.1, 0.2, 0.3],
            ple_prev: [42, 7],
            saved: None,
            undo: None,
        };
        st.save_state().unwrap();
        assert!(st.saved_state_bytes() > 0);

        if let LayerState::Recurrent { conv, s } = &mut st.layers[0] {
            conv.fill(99.0);
            s.fill(-99.0);
        }
        if let LayerState::Attn { k, v, ik, .. } = &mut st.layers[1] {
            k.push_f32(&[14.0, 15.0]);
            v.push_f32(&[24.0, 25.0]);
            ik[2] = 9.0;
            ik[3] = 8.0;
            ik.extend_from_slice(&[7.0, 6.0]);
        }
        if let LayerState::Attn { k, v, .. } = &mut st.layers[2] {
            k.write_slice_f32(0, &[half::f16::from_f32(50.0).to_f32()]);
            v.write_slice_f32(1, &[half::f16::from_f32(60.0).to_f32()]);
        }
        st.pos = 10;
        st.rope_pos = [10, 10, 10, 10];
        st.ple_hist.fill(-1.0);
        st.ple_prev = [99, 42];

        st.restore_state().unwrap();
        assert_eq!(st.pos, 6);
        assert_eq!(st.rope_pos, [6, 6, 6, 6]);
        assert_eq!(st.ple_hist, vec![0.1, 0.2, 0.3]);
        assert_eq!(st.ple_prev, [42, 7]);
        let LayerState::Recurrent { conv, s } = &st.layers[0] else { unreachable!() };
        assert_eq!(conv, &vec![1.0, 2.0, 3.0]);
        assert_eq!(s, &vec![4.0, 5.0, 6.0, 7.0]);
        let LayerState::Attn { k, v, ik, window } = &st.layers[1] else { unreachable!() };
        assert_eq!(*window, 0);
        assert_eq!(k.row_to_f32(0, k.len()), vec![10.0, 11.0, 12.0, 13.0]);
        assert_eq!(v.row_to_f32(0, v.len()), vec![20.0, 21.0, 22.0, 23.0]);
        assert_eq!(ik, &vec![1.0, 2.0, 0.25, 0.5]);
        let LayerState::Attn { k, v, window, .. } = &st.layers[2] else { unreachable!() };
        assert_eq!(*window, 3);
        assert_eq!(k.row_to_f32(0, k.len()), vec![1.0, 2.0, 3.0]);
        assert_eq!(v.row_to_f32(0, v.len()), vec![4.0, 5.0, 6.0]);
    }
}
