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
enum LayerUndo {
    Recurrent { conv: Vec<f32>, s: Vec<f32> },
    Swa { window: usize, k: RowUndo, v: RowUndo, ik_len: usize, ik_tail: Vec<f32> },
    Full { kv_len: usize, ik_len: usize, ik_tail: Vec<f32> },
}

/// Pre-step undo record for one verified token.
#[derive(Clone, Debug)]
struct StepUndo {
    pos: usize,
    rope_pos: [i32; 4],
    ple_hist: Vec<f32>,
    ple_prev: [i64; 2],
    layers: Vec<LayerUndo>,
}

impl StepUndo {
    fn capture_before(st: &State, row_width: usize) -> Self {
        let pos = st.pos;
        let layers = st.layers.iter().map(|l| match l {
            LayerState::Recurrent { conv, s } => LayerUndo::Recurrent {
                conv: conv.clone(),
                s: s.clone(),
            },
            LayerState::Attn { k, v, ik, window } => {
                let ik_tail = capture_qsa_tail(ik, pos);
                if *window > 0 {
                    LayerUndo::Swa {
                        window: *window,
                        k: RowUndo::capture(k, pos, *window, row_width),
                        v: RowUndo::capture(v, pos, *window, row_width),
                        ik_len: ik.len(),
                        ik_tail,
                    }
                } else {
                    LayerUndo::Full { kv_len: k.len(), ik_len: ik.len(), ik_tail }
                }
            }
        }).collect();
        StepUndo {
            pos,
            rope_pos: st.rope_pos,
            ple_hist: st.ple_hist.clone(),
            ple_prev: st.ple_prev,
            layers,
        }
    }

    fn apply(&self, st: &mut State) -> anyhow::Result<()> {
        anyhow::ensure!(st.layers.len() == self.layers.len(), "rollback: layer count mismatch");
        for (il, (dst, undo)) in st.layers.iter_mut().zip(&self.layers).enumerate() {
            match (dst, undo) {
                (LayerState::Recurrent { conv, s }, LayerUndo::Recurrent { conv: sc, s: ss }) => {
                    conv.clone_from(sc);
                    s.clone_from(ss);
                }
                (
                    LayerState::Attn { k, v, ik, window },
                    LayerUndo::Swa { window: uw, k: uk, v: uv, ik_len, ik_tail },
                ) => {
                    anyhow::ensure!(*window == *uw, "rollback: window mismatch at layer {il}");
                    uk.apply(k);
                    uv.apply(v);
                    restore_qsa(ik, *ik_len, ik_tail);
                }
                (
                    LayerState::Attn { k, v, ik, window },
                    LayerUndo::Full { kv_len, ik_len, ik_tail },
                ) => {
                    anyhow::ensure!(*window == 0, "rollback: window mismatch at layer {il}");
                    kv_truncate(k, *kv_len);
                    kv_truncate(v, *kv_len);
                    restore_qsa(ik, *ik_len, ik_tail);
                }
                _ => anyhow::bail!("rollback: layer kind mismatch at layer {il}"),
            }
        }
        st.pos = self.pos;
        st.rope_pos = self.rope_pos;
        st.ple_hist.clone_from(&self.ple_hist);
        st.ple_prev = self.ple_prev;
        Ok(())
    }

    fn kv_logical_bytes(&self) -> usize {
        self.layers.iter().map(|l| match l {
            LayerUndo::Swa { k, v, .. } => k.logical_bytes() + v.logical_bytes(),
            LayerUndo::Full { .. } | LayerUndo::Recurrent { .. } => 0,
        }).sum()
    }

    fn kv_allocated_bytes(&self) -> usize {
        self.layers.iter().map(|l| match l {
            LayerUndo::Swa { k, v, .. } => k.allocated_bytes() + v.allocated_bytes(),
            LayerUndo::Full { .. } | LayerUndo::Recurrent { .. } => 0,
        }).sum()
    }

    fn total_bytes(&self) -> usize {
        let mut bytes = self.ple_hist.len() * std::mem::size_of::<f32>();
        for l in &self.layers {
            match l {
                LayerUndo::Recurrent { conv, s } => {
                    bytes += (conv.len() + s.len()) * std::mem::size_of::<f32>();
                }
                LayerUndo::Swa { k, v, ik_tail, .. } => {
                    bytes += k.logical_bytes() + v.logical_bytes() + ik_tail.len() * std::mem::size_of::<f32>();
                }
                LayerUndo::Full { ik_tail, .. } => {
                    bytes += ik_tail.len() * std::mem::size_of::<f32>();
                }
            }
        }
        bytes
    }
}

/// Bounded per-step undo journal captured only during `Model::verify_with_rollback`.
#[derive(Debug)]
pub(super) struct RollbackJournal {
    start: usize,
    /// `steps[i]` is the pre-step undo record for token `i` (at logical position `start + i`).
    steps: Vec<StepUndo>,
}

impl RollbackJournal {
    pub(super) fn kv_logical_bytes(&self) -> usize {
        self.steps.iter().map(StepUndo::kv_logical_bytes).sum()
    }

    pub(super) fn kv_allocated_bytes(&self) -> usize {
        self.steps.iter().map(StepUndo::kv_allocated_bytes).sum()
    }

    pub(super) fn total_bytes(&self) -> usize {
        self.steps.iter().map(StepUndo::total_bytes).sum()
    }

    pub(super) fn len(&self) -> usize {
        self.steps.len()
    }
}

pub(super) fn save_state(st: &mut State) -> anyhow::Result<()> {
    st.saved = Some(Box::new(StateSnapshot::capture(st)));
    Ok(())
}

pub(super) fn restore_state(st: &mut State) -> anyhow::Result<()> {
    let saved = st.saved.take().ok_or_else(|| anyhow::anyhow!("restore_state without save_state"))?;
    let res = saved.restore_into(st);
    st.saved = Some(saved);
    res?;
    st.undo = None;
    Ok(())
}

pub(super) fn rollback(st: &mut State, start: usize, keep: usize) -> anyhow::Result<()> {
    let mut undo = st.undo.take().ok_or_else(|| anyhow::anyhow!("rollback without verify_with_rollback"))?;
    if undo.start != start || !(1..=undo.steps.len()).contains(&keep) || start + keep > st.pos {
        st.undo = Some(undo);
        anyhow::bail!("rollback: keep {keep} of verify at {start}");
    }
    let res = (|| -> anyhow::Result<()> {
        for step in undo.steps[keep..].iter().rev() {
            step.apply(st)?;
        }
        Ok(())
    })();
    if res.is_ok() {
        undo.steps.truncate(keep);
    }
    st.undo = Some(undo);
    res
}

pub(super) fn verify_with_rollback(m: &Model<'_>, st: &mut State, toks: &[u32]) -> anyhow::Result<Vec<f32>> {
    anyhow::ensure!(!toks.is_empty(), "verify_with_rollback: empty tokens");
    let start = st.pos;
    let row_width = m.cfg.n_head_kv * m.cfg.head_dim;
    let mut steps = Vec::with_capacity(toks.len());
    let mut logits = Vec::new();
    for &tok in toks {
        steps.push(StepUndo::capture_before(st, row_width));
        logits = m.step(st, tok);
    }
    st.undo = Some(Box::new(RollbackJournal { start, steps }));
    Ok(logits)
}

pub(super) fn rollback_tokens(m: &Model<'_>, st: &mut State, start: usize, keep: usize, toks: &[u32]) -> anyhow::Result<()> {
    anyhow::ensure!((1..=toks.len()).contains(&keep), "rollback_tokens: keep {keep} out of range 1..={}", toks.len());
    let nsnap = st.undo.as_ref().map(|u| u.len()).unwrap_or(0);
    if keep <= nsnap {
        return st.rollback(start, keep);
    }
    anyhow::ensure!(nsnap > 0, "rollback_tokens without verify_with_rollback");
    st.rollback(start, nsnap)?;
    for &tok in &toks[nsnap..keep] {
        let _ = m.step(st, tok);
    }
    Ok(())
}
