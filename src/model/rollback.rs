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
        let mut bytes = self.base_ple_hist.len() * std::mem::size_of::<f32>();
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
