use super::*;

const NT: usize = 512;

// A and B alternate as input and output on the same stream. Indices, counts and
// cos/sin stay live throughout the chain and never alias either activation.
#[derive(Debug)]
struct Plan {
    bytes: [usize; 5],
    nmax: usize,
    rows: usize,
    width: usize,
    r: usize,
    output: usize,
}

impl Plan {
    fn new(nh: usize, hd: usize, w: usize, vd: usize, nr: usize, cs: usize, qr: usize,
        q: (usize, usize), groups: &[(usize, usize)], out: (usize, usize),
        kv: usize, idx: &[u32], ns: usize, cnt: &[i32]) -> Option<Self> {
        let og = groups.len();
        let r = groups.first()?.0;
        let rows = NT.checked_mul(nh)?;
        let heads = nh.checked_mul(hd)?;
        let projected = og.checked_mul(r)?;
        let output = NT.checked_mul(out.0)?;
        let valid = |n: usize| n > 0 && n <= i32::MAX as usize;
        if cnt.len() != NT || !valid(ns) || idx.len() != NT.checked_mul(ns)? ||
            cnt.iter().any(|&c| c <= 0 || c as usize > ns) ||
            !valid(qr) || qr != NT.checked_mul(q.1)? || cs != NT.checked_mul(nr)? ||
            !valid(cs) || !valid(output) || !valid(idx.len()) || !valid(projected) ||
            !valid(rows.checked_mul(w)?) || !valid(rows.checked_mul(vd)?) ||
            !valid(NT.checked_mul(projected)?) || !valid(heads) || vd.checked_add(nh)? > w ||
            !super::super::chain_ok(nh, hd, w, vd, nr, q.1, q, groups, out, kv, idx) { return None; }
        let width = heads / og;
        let a = qr.max(rows * w).max(NT * projected).max(output);
        let b = (rows * vd).max(NT * projected);
        Some(Self { bytes: [a, b, idx.len(), NT, cs].map(|n| 4 * n),
            nmax: *cnt.iter().max()? as usize, rows, width, r, output })
    }

    fn group_offsets(&self, g: usize) -> (u64, u64) {
        ((4 * g * NT * self.width) as u64, (4 * g * NT * self.r) as u64)
    }
}

/// Bytes of a chunk's two activations (`Plan`): wq_b, wo_a and wo_b; the heads, the words of a key row, the value width.
pub(super) fn activations([q, _, out]: [&Mat; 3], [nh, w, vd]: [usize; 3]) -> usize {
    4 * NT * (q.cols.max(nh * w).max(out.cols).max(out.rows) + (nh * vd).max(out.cols))
}

fn supported(parts: usize, all_capable: bool) -> bool {
    parts != 0 && all_capable
}

// All sections contain a multiple of NT words. Keep the original contiguous
// layout if it fits. Otherwise borrow the idle input buffer for the three
// read-only tables, under the same Dev lock through the final readback.
pub(super) fn layout(bytes: [usize; 5], capacity: usize, input: usize) -> (usize, bool, [usize; 3]) {
    let [a, b, idx, cnt, cs] = bytes;
    let tables = idx + cnt + cs;
    let separate = a + b + tables > capacity && tables <= input;
    let start = if separate { 0 } else { a + b };
    (a + b + if separate { 0 } else { tables }, separate, [start, start + idx, start + idx + cnt])
}

// No previous call holds a scratch view. Retire its allocation first so
// a grow never needs room for the old and new allocations together.
fn reserve(scr: &mut Buf, need: usize, alloc: impl FnOnce(usize) -> Option<Buf>) -> Option<()> {
    if scr.len() < need {
        *scr = Buf::new(0, 0, ());
        *scr = alloc(need)?;
    }
    Some(())
}

/// Grow a part's scratch to `need` bytes, giving the old one back first (`reserve`).
pub(super) fn grow(p: &Part, scr: &mut Buf, need: usize) -> Option<()> {
    let replacing = scr.len() != 0;
    reserve(scr, need, |n| {
        // A stream-ordered free must reach the allocator before the VRAM margin check.
        if replacing { p.be.sync_freed().ok()?; }
        p.be.alloc(n).ok()
    })
}

impl Dev {
    pub(in crate::deepseek) fn chain_enabled(&self) -> bool {
        supported(self.parts.len(), self.parts.iter().all(|p| p.be.ds_prefill_chain()))
    }

    /// With `dest` the output stays there, for a kernel queued after it, and the result is empty.
    pub(in crate::deepseek) fn prefill_chain(&mut self, d: usize, key: usize, sent: usize,
        kv: &[u16], idx: &[u32], ns: usize, cnt: &[i32], qr: &[f32], q: Mat,
        groups: &[Mat], out: Mat, cs: &[f32], nr: usize, nh: usize, hd: usize,
        w: usize, vd: usize, dest: Option<&Buf>) -> Option<Vec<f32>> {
        if !self.chain_enabled() || d >= self.parts.len() ||
            std::iter::once(&q).chain(groups).chain([&out]).any(|m| self.part_of(m) != Some(d)) { return None; }
        let dims = |m: &Mat| (m.rows, m.cols);
        let plan = Plan::new(nh, hd, w, vd, nr, cs.len(), qr.len(), dims(&q),
            &groups.iter().map(dims).collect::<Vec<_>>(), dims(&out), kv.len(), idx, ns, cnt)?;
        // Checked before any upload or launch: a refusal here leaves nothing queued.
        if dest.is_some_and(|dest| dest.len() < 4 * plan.output) { return None; }
        let k = self.rows_on(d, key, sent, bytes_of(kv), 2 * w)?;
        let p = &self.parts[d];
        let (owned, ts) = self.tensors(p, &[&[q], groups, &[out]])?;
        let be = &p.be;
        let mut scr = p.scr.lock().unwrap();
        let (need, separate, offsets) = layout(plan.bytes, scr.len(), p.x.len());
        grow(p, &mut scr, need)?;
        let buf = scr.clone();
        drop(scr);
        let (a, b) = (buf.addr(), buf.addr() + plan.bytes[0] as u64);
        let aux = if separate { &p.x } else { &buf };
        let [indices, counts, coeff] = offsets.map(|off| aux.addr() + off as u64);
        let og = groups.len();
        be.put(qr, &buf, 0).ok()?;
        be.put(idx, aux, offsets[0] / 4).ok()?;
        be.put(cnt, aux, offsets[1] / 4).ok()?;
        be.put(cs, aux, offsets[2] / 4).ok()?;
        be.gemm_dense(&ts[0], NT, a, q.cols, b, q.rows, 0).ok()?;
        be.ds_rope(b, hd, a, w, plan.rows, nh, hd, w, nr, coeff, false,
            1.0 / (hd as f32).sqrt(), vd).ok()?;
        be.mla_attn(a, k, indices, counts, b, NT, nh, w, vd, ns, plan.nmax, 0, 0, 1.0).ok()?;
        be.ds_rope(b, vd, a, hd, plan.rows, nh, hd, hd, nr, coeff, true, 1.0, 0).ok()?;
        be.ds_transpose(a, b, NT, og, plan.width).ok()?;
        for g in 0..og {
            let (x, y) = plan.group_offsets(g);
            be.gemm_dense(&ts[g + 1], NT, b + x, plan.width, a + y, plan.r, 0).ok()?;
        }
        be.ds_transpose(a, b, og, NT, plan.r).ok()?;
        if let Some(dest) = dest {
            be.gemm_dense(&ts[og + 1], NT, b, out.cols, dest.addr(), out.rows, 0).ok()?;
            return Some(vec![]);
        }
        be.gemm_dense(&ts[og + 1], NT, b, out.cols, a, out.rows, 0).ok()?;
        trip();
        let result = be.get(&buf, 0, plan.output).ok();
        drop(owned);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_chain_accepts_one_or_more_capable_devices() {
        assert!(!supported(0, true));
        assert!(supported(1, true));
        assert!(!supported(1, false));
        assert!(!supported(4, false));
        assert!(supported(2, true));
    }

    #[test]
    fn scratch_growth_drops_old_owner_even_if_allocation_fails() {
        use std::sync::Arc;
        for fail in [false, true] {
            let owner = Arc::new(());
            let previous = Arc::downgrade(&owner);
            let mut buf = Buf::new(1, 64, owner);
            reserve(&mut buf, 64, |_| panic!("unnecessary allocation")).unwrap();
            assert!(previous.upgrade().is_some());
            let result = reserve(&mut buf, 80, |n| {
                assert!(previous.upgrade().is_none());
                (!fail).then(|| Buf::new(2, n, ()))
            });
            assert_eq!(result.is_none(), fail);
            assert_eq!(buf.len(), if fail { 0 } else { 80 });
            reserve(&mut buf, 80, |n| Some(Buf::new(2, n, ()))).unwrap();
            assert_eq!(buf.len(), 80);
        }
    }

    #[test]
    fn scratch_table_bits_at_both_key_strides() {
        let warm = [511*64*576*4usize, 511*640*4, 511*4, 511*64*512*4]
            .map(|n| n.next_multiple_of(16)).iter().sum();
        for stride in [385, 641] {
            let sizes = [72 << 20, 64 << 20, NT * stride * 4, NT * 4, NT * 64 * 4];
            let total = sizes.iter().sum::<usize>();
            let tables = total - sizes[0] - sizes[1];
            let (need, separate, offsets) = layout(sizes, warm, 4 * SCRATCH);
            assert_eq!(separate, stride == 641);
            assert!(need <= warm);
            assert_eq!(layout(sizes, warm, tables - 1).0, total);
            assert!(!layout(sizes, total, tables).1);
            assert_eq!(layout(sizes, 0, tables).0, sizes[0] + sizes[1]);
            let base = if separate { 0 } else { sizes[0] + sizes[1] };
            let mut payload = vec![0u32; tables / 4];
            let mut reference = Vec::new();
            for (i, bits) in [u32::MAX, 0x80000000, 0x7fc01234].into_iter().enumerate() {
                let start = (offsets[i] - base) / 4;
                let n = sizes[i+2] / 4;
                payload[start..start+n].fill(bits);
                reference.extend(std::iter::repeat_n(bits, n));
            }
            assert!(payload == reference);
        }
    }

    #[test]
    fn prefill_chain_causal_shapes_and_scratch() {
        for ratio in [0usize, 2, 1] {
            for start in (0..4096).step_by(NT) {
                let counts: Vec<i32> = (start + 1..=start + NT).map(|p|
                    (1 + p.min(128) + p.checked_div(ratio).unwrap_or(0)) as i32).collect();
                let ns = *counts.last().unwrap() as usize;
                let mut idx = vec![0; NT * ns];
                for (row, &count) in idx.chunks_exact_mut(ns).zip(&counts) {
                    for i in 0..count as usize { row[i] = i as u32; }
                }
                let p = Plan::new(64, 512, 576, 512, 64, NT * 64, NT * 1280,
                    (32768, 1280), &[(1024, 4096); 8], (5120, 8192),
                    ns * 576, &idx, ns, &counts).unwrap();
                assert_eq!(p.bytes, [72 << 20, 64 << 20, 4 * ns * NT, 4 * NT, 4 * NT * 64]);
                assert_eq!((p.nmax, p.rows, p.output), (ns, 32768, NT * 5120));
                for g in 0..8 {
                    assert_eq!(p.group_offsets(g), ((g as u64) << 23, (g as u64) << 21));
                }
                assert_eq!(p.group_offsets(8), (64 << 20, 16 << 20));
            }
        }
    }

    #[test]
    fn prefill_chain_rejects_wrong_tail_tables_counts_keys_and_projections() {
        let mut cnt = vec![2; NT];
        let mut idx = vec![1; NT * 2];
        let plan = |cnt: &[i32], idx: &[u32], cs, group_cols, out_cols| {
            Plan::new(4, 32, 36, 32, 16, cs, NT * 8, (128, 8),
                &[(16, group_cols); 2], (64, out_cols), 72, idx, 2, cnt)
        };
        assert!(plan(&cnt, &idx, NT * 16, 64, 32).is_some());
        assert!(plan(&cnt[..511], &idx, NT * 16, 64, 32).is_none());
        assert!(plan(&cnt, &idx, 16, 64, 32).is_none());
        assert!(plan(&cnt, &idx, NT * 16, 32, 32).is_none());
        assert!(plan(&cnt, &idx, NT * 16, 64, 64).is_none());
        assert!(plan(&cnt, &idx[1..], NT * 16, 64, 32).is_none());
        for bad in [0, -1, 3] {
            cnt[0] = bad;
            assert!(plan(&cnt, &idx, NT * 16, 64, 32).is_none());
        }
        cnt[0] = 1;
        idx[0] = 2;
        assert!(plan(&cnt, &idx, NT * 16, 64, 32).is_none());
    }
}
