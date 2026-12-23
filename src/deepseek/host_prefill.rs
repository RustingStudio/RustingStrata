// Opt-in prefill only. Each parallel task owns whole tokens or contiguous slices of them.
use super::ops::Rope;
use super::mat::{Mat, dev};
use crate::backend::{Backend, Buf, SharedHost};
use rayon::prelude::*;

pub(super) fn enabled(name: &str) -> bool {
    std::env::var(name).as_deref() == Ok("1")
}

pub(super) fn coefficients(rope: &Rope, pos: usize, nt: usize) -> Vec<f32> {
    let mut table = vec![0.; nt * rope.n_dims];
    if rope.n_dims != 0 {
        table.par_chunks_mut(rope.n_dims).enumerate().for_each(|(t, row)| {
            for (i, pair) in row.chunks_exact_mut(2).enumerate() {
                let (c, s) = rope.cs((pos + t) as f32, i);
                pair.copy_from_slice(&[c, s]);
            }
        });
    }
    table
}

pub(super) fn rotate(data: &mut [f32], nh: usize, hd: usize, nr: usize, cs: &[f32], inverse: bool) {
    let sign = if inverse { -1.0 } else { 1.0 };
    data.par_chunks_exact_mut(nh * hd).enumerate().for_each(|(t, token)| {
        let pairs = &cs[t * nr..(t + 1) * nr];
        for head in token.chunks_exact_mut(hd) {
            for (ab, pair) in head[hd - nr..].chunks_exact_mut(2).zip(pairs.chunks_exact(2)) {
                let (a, b, c, s) = (ab[0], ab[1], pair[0], pair[1]);
                ab[0] = a * c - sign * b * s;
                ab[1] = a * s * sign + b * c;
            }
        }
    });
}

fn pad(q: &[f32], dst: &mut [f32], nh: usize, hd: usize, w: usize, vd: usize) {
    let scale = 1.0 / (hd as f32).sqrt();
    dst.par_chunks_exact_mut(nh * w).zip(q.par_chunks_exact(nh * hd)).for_each(|(row, src)| {
        for (h, (d, x)) in row.chunks_exact_mut(w).zip(src.chunks_exact(hd)).enumerate() {
            for (a, b) in d[..hd].iter_mut().zip(x) { *a = *b * scale; }
            d[hd..].fill(0.0);
            d[vd + h] = 1.0;
        }
    });
}

// [outer][inner][width] -> [inner][outer][width], no scalar gathers.
// Swap outer and inner for the return trip, using the projection's output width.
pub(super) fn transpose(src: &[f32], dst: &mut [f32], outer: usize, inner: usize, width: usize) {
    assert_eq!(src.len(), outer * inner * width);
    assert_eq!(dst.len(), src.len());
    dst.par_chunks_exact_mut(width).enumerate().for_each(|(i, chunk)| {
        let start = (i % outer * inner + i / outer) * width;
        chunk.copy_from_slice(&src[start..start + width]);
    });
}

#[derive(Default)]
struct Slab {
    pinned: Option<Box<dyn SharedHost>>,
    ordinary: Vec<f32>,
    capacity: usize,
}

impl Slab {
    fn get(&mut self, n: usize, be: &dyn Backend) -> &mut [f32] {
        self.get_with(n, || be.alloc_shared_host(n).ok().flatten())
    }

    fn get_with(&mut self, n: usize, allocate: impl FnOnce() -> Option<Box<dyn SharedHost>>) -> &mut [f32] {
        if self.capacity < n {
            self.pinned = None;
            self.pinned = allocate();
            if self.pinned.is_none() { self.ordinary.resize(n, 0.0); }
            else { self.ordinary = Vec::new(); }
            self.capacity = n;
            if enabled("STRATA_DS_PROF") {
                eprintln!("DS_HOST_BUFFER floats {n} pinned {}", self.pinned.is_some() as u8);
            }
        }
        match &mut self.pinned {
            Some(p) => &mut p.f32s()[..n],
            None => &mut self.ordinary[..n],
        }
    }
}

#[derive(Default)]
pub(super) struct Workspace {
    // The two readbacks share a slab. The two uploads share the other one.
    result: Slab,
    input: Slab,
}

pub(super) fn read_into(be: &dyn Backend, b: &Buf, at: usize, n: usize, out: &mut [f32]) -> Option<()> {
    if n != out.len() { return None; }
    // All f32 bit patterns are valid. dtoh completes before returning.
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), size_of_val(out)) };
    be.dtoh(b, 4 * at, bytes).ok()
}

// A successful readback fences its pinned input. On a failed submission, drain
// before the caller can overwrite or free either slab, including on fallback.
fn complete<T>(dev: &dev::Dev, card: usize, result: Option<T>) -> Option<T> {
    if result.is_none() { dev.parts[card].be.sync_freed().expect("attention DMA drain"); }
    result
}

impl Workspace {
    pub(super) fn is_empty(&self) -> bool {
        self.result.capacity == 0 && self.input.capacity == 0
    }

    // Successful readbacks and the failure drain in complete() fence both slabs.
    pub(super) fn finish(&mut self) {
        if !self.is_empty() { *self = Self::default(); }
    }

    pub(super) fn project(&mut self, d: usize, key: usize, sent: usize, kv: &[u16],
        idx: &[u32], ns: usize, cnt: &[i32], qr: &[f32], q: Mat, groups: &[Mat],
        nh: usize, hd: usize, w: usize, vd: usize, nr: usize, cs: &[f32]) -> Option<Vec<f32>> {
        let (nt, og) = (cnt.len(), groups.len());
        if vd != hd || q.rows != nh * hd || q.cols * nt != qr.len() || og == 0 || nh * hd % og != 0 { return None; }
        let width = nh * hd / og;
        let r = groups[0].rows;
        if groups.iter().any(|m| m.cols != width || m.rows != r || m.gpu.is_none_or(|i| i == dev::STAGED || dev::gpu_of(i) != d)) { return None; }
        let batch = dev::SCRATCH / (nt * width.max(r));
        if batch == 0 { return None; }
        let gpu = dev::get()?;
        let (out, input) = {
            let guard = gpu.lock().unwrap();
            let be = &*guard.parts.get(d)?.be;
            (self.result.get(nt * nh * hd, be), self.input.get(nt * nh * w, be))
        };
        let xs: Vec<_> = qr.chunks_exact(q.cols).collect();
        {
            let g = gpu.lock().unwrap();
            let result = g.rows_with(&q, &xs, |be, b, at, n| read_into(be, b, at, n, out));
            complete(&g, d, result)?;
        }
        rotate(out, nh, hd, nr, cs, false);
        pad(out, input, nh, hd, w, vd);
        {
            let mut g = gpu.lock().unwrap();
            let result = g.mla_with(d, key, sent, input, kv, Some((idx, ns)), cnt, nh, w, vd,
                |be, b, at, n| read_into(be, b, at, n, out));
            complete(&g, d, result)?;
        }
        rotate(out, nh, hd, nr, cs, true);
        let packed = &mut input[..out.len()];
        transpose(out, packed, nt, og, width);
        let mut y = Vec::with_capacity(og * nt * r);
        for (ms, x) in groups.chunks(batch).zip(packed.chunks(batch * nt * width)) {
            let jobs = ms.iter().map(|m| (*m, nt)).collect::<Vec<_>>();
            let g = gpu.lock().unwrap();
            y.extend(complete(&g, d, g.rows_many(&jobs, x))?);
        }
        let mut oa = vec![0.; y.len()];
        transpose(&y, &mut oa, og, nt, r);
        Some(oa)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn same(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "element {i}");
        }
    }

    #[test]
    fn attention_host_matches_scalar_bits() {
        for (nt, nh, hd, vd, og, rot, pos) in [
            (3, 4, 16, 32, 2, 8, 13), (7, 8, 32, 32, 4, 32, 0),
            (512, 64, 512, 512, 8, 64, 3584),
        ] {
            let w = vd + nh;
            let rope = if pos == 0 { Rope::new(10000., 1., 0., rot, 0, 32., 1.) }
                else { Rope::new(160000., 1. / 16., 1., rot, 65536, 32., 1.) };
            let cs = coefficients(&rope, pos, nt);
            let mut data = (0..nt * nh * hd).map(|i| {
                (i as u32).wrapping_mul(2654435761) as i32 as f32 / 2147483648.
            }).collect::<Vec<_>>();
            data[0] = -0.;
            data[1] = f32::from_bits(1);
            let mut reference = data.clone();
            for inv in [false, true] {
                for (i, head) in reference.chunks_exact_mut(hd).enumerate() {
                    rope.apply(head, pos + i / nh, inv);
                }
                rotate(&mut data, nh, hd, rot, &cs, inv);
                same(&reference, &data);
                let mut padded = vec![f32::NAN; nt * nh * w];
                pad(&data, &mut padded, nh, hd, w, vd);
                let scale = 1.0 / (hd as f32).sqrt();
                let mut want = vec![0.; nt * nh * w];
                for (i, d) in want.chunks_exact_mut(w).enumerate() {
                    for (x, v) in d.iter_mut().zip(&reference[i * hd..(i + 1) * hd]) { *x = v * scale; }
                    d[vd + i % nh] = 1.0;
                }
                same(&want, &padded);
            }
            let width = nh * hd / og;
            data[2] = f32::from_bits(0x7fc12345);
            let packed: Vec<_> = (0..og).flat_map(|g| data.chunks_exact(nh * hd)
                .flat_map(move |o| o[g * width..(g + 1) * width].iter().copied())).collect();
            let mut got = vec![0.; data.len()];
            transpose(&data, &mut got, nt, og, width);
            same(&packed, &got);
            let r = width / 4;
            let want: Vec<_> = (0..nt).flat_map(|t| (0..og).flat_map(move |g|
                (g * nt + t) * r..(g * nt + t + 1) * r)).map(|i| packed[i]).collect();
            transpose(&got[..want.len()], &mut data[..want.len()], og, nt, r);
            same(&want, &data[..want.len()]);
        }
    }

    #[test]
    fn shared_workspace_reuses_both_slabs_across_cards_and_short_tails() {
        struct Mock(Vec<f32>);
        impl SharedHost for Mock { fn f32s(&mut self) -> &mut [f32] { &mut self.0 } }
        let mut ws = Workspace::default();
        for (slab, n) in [(&mut ws.result, 1024), (&mut ws.input, 1152)] {
            let a = slab.get_with(n, || Some(Box::new(Mock(vec![1.; n]))));
            let ptr = a.as_ptr();
            for len in [n, n / 2, n] {
                let b = slab.get_with(len, || panic!("unexpected re-allocation"));
                assert_eq!(ptr, b.as_ptr());
                assert_eq!(b.len(), len);
            }
            assert!(slab.ordinary.is_empty());
        }
    }

    #[test]
    fn decode_workspace_matches_flag_off_after_each_prefill() {
        use std::sync::{Arc, atomic::{AtomicUsize, Ordering::SeqCst}};
        struct Mock(Vec<f32>, Arc<AtomicUsize>);
        impl SharedHost for Mock { fn f32s(&mut self) -> &mut [f32] { &mut self.0 } }
        impl Drop for Mock { fn drop(&mut self) { self.1.fetch_sub(1, SeqCst); } }
        let pins = Arc::new(AtomicUsize::new(0));
        let state = |ws: &Workspace| (
            pins.load(SeqCst), ws.is_empty(), ws.result.ordinary.capacity(), ws.input.ordinary.capacity()
        );
        let mut ws = Workspace::default();
        let off = state(&ws);
        for pinned in [true, false, true] {
            for slab in [&mut ws.result, &mut ws.input] {
                slab.get_with(1024, || pinned.then(|| {
                    pins.fetch_add(1, SeqCst);
                    Box::new(Mock(vec![0.; 1024], pins.clone())) as Box<dyn SharedHost>
                }));
            }
            assert_eq!(pins.load(SeqCst), if pinned { 2 } else { 0 });
            assert!(!ws.is_empty());
            ws.finish();
            assert_eq!(state(&ws), off);
            ws.finish();
            assert_eq!(state(&ws), off);
        }
    }

    #[test]
    fn unpinned_workspace_reuses_capacity_and_exact_prefix() {
        let be = crate::expert_cache::tests::copy_stub(|_, _| Ok(()));
        let mut slab = Slab::default();
        let a = slab.get(1024, &*be);
        a.fill(3.);
        let ptr = a.as_ptr();
        let b = slab.get(32, &*be);
        assert_eq!(b.as_ptr(), ptr);
        assert_eq!(b, &[3.; 32]);
        assert_eq!(slab.get(2048, &*be).len(), 2048);
        assert!(slab.pinned.is_none());
    }
}
