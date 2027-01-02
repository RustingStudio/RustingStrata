//! LoRA adapters beside the weights: a product y = W x of a matrix with an [`Adapter`] becomes y = W x + B (A x), W as it is.
//! The step belongs to the product functions of a backend (`Backend::gemv`, `gemm_dense` and the like), so whoever multiplies with
//! such a matrix gets it. The order of the launches is the same on every backend and lives here ([`AdapterSteps`]).
use super::{Backend, Buf, GpuTensor, SAME_X};
use crate::cpu_worker::TMAX;
use crate::quant::GgmlType;
use anyhow::ensure;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

const ALIGN: usize = 256;
/// The most rows a step takes at once: the room for A x stays the same however long a prompt chunk is.
const PIECE: usize = 2048;

/// The factors of the adapters on one matrix, on the host: A [rank][cols], its rows scaled to length 1, and B [rows][rank] with those
/// lengths and the strength in it. Matrices whose adapters have the same A share it.
pub struct Factors { pub rank: usize, pub a: Arc<Vec<f32>>, pub b: Vec<f32> }

impl Factors {
    /// The GEMMs read their columns in steps of 64, so B has the rank rounded up to that on the device.
    pub const PAD: usize = 64;
    fn padded(&self) -> usize { self.rank.next_multiple_of(Self::PAD) }

    /// The GEMMs multiply in f16. With rows of length 1 the entries of A and of A x stay inside its range whatever the adapter's scale.
    pub fn new(rank: usize, mut a: Vec<f32>, mut b: Vec<f32>) -> anyhow::Result<Factors> {
        ensure!(rank > 0 && a.len().is_multiple_of(rank) && b.len().is_multiple_of(rank), "factors of {} and {} values are not of rank {rank}", a.len(), b.len());
        let cols = a.len() / rank;
        for (k, r) in a.chunks_exact_mut(cols).enumerate() {
            let n = r.iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt();
            if n == 0.0 { continue; }
            for v in r { *v = (*v as f64 / n) as f32; }
            for v in b[k..].iter_mut().step_by(rank) { *v = (*v as f64 * n) as f32; }
        }
        ensure!(a.iter().chain(&b).all(|v| v.is_finite()), "the factors are not finite");
        Ok(Factors { rank, a: Arc::new(a), b })
    }

    /// Several adapters on one matrix of `rows` rows, (rank, A, B, strength) each, behind each other: the ranks add up, and with them the
    /// changes. An A equal to that of one of `near` (matrices cut from one often have the same) becomes that one's.
    pub fn join(rows: usize, parts: &[(usize, &[f32], &[f32], f32)], near: &[Arc<Factors>]) -> anyhow::Result<Factors> {
        let rank = parts.iter().map(|p| p.0).sum();
        let (mut a, mut b, mut at) = (vec![], vec![0f32; rows * rank], 0);
        for &(r, pa, pb, m) in parts {
            a.extend_from_slice(pa);
            for (d, s) in b.chunks_exact_mut(rank).zip(pb.chunks_exact(r)) {
                for (d, s) in d[at..at + r].iter_mut().zip(s) { *d = m * s; }
            }
            at += r;
        }
        let mut f = Factors::new(rank, a, b)?;
        if let Some(n) = near.iter().find(|n| n.a == f.a) { f.a = n.a.clone(); }
        Ok(f)
    }

    /// How many different A of each rank meet in one of `groups` at most, for `AdapterSteps::reserve`.
    pub fn meet<'f>(groups: impl IntoIterator<Item = Vec<&'f Factors>>) -> HashMap<usize, usize> {
        let mut most = HashMap::new();
        for g in groups {
            let mut here = HashMap::<usize, usize>::new();
            for (i, f) in g.iter().enumerate() { if !g[..i].iter().any(|o| Arc::ptr_eq(&o.a, &f.a)) { *here.entry(f.rank).or_default() += 1; } }
            for (rank, n) in here { let m = most.entry(rank).or_default(); *m = n.max(*m); }
        }
        most
    }

    /// About the bytes of these factors on the device; matrices that share A count it each.
    pub fn bytes(rank: usize, rows: usize, cols: usize) -> usize { 4 * (rank * cols + rows * rank.next_multiple_of(Self::PAD)) }

    /// y += B (A x) on the host.
    pub fn add(&self, x: &[f32], y: &mut [f32]) {
        use rayon::prelude::*;
        let z: Vec<f32> = self.a.par_chunks_exact(x.len()).map(|a| crate::weights::dot(a, x)).collect();
        y.par_iter_mut().zip(self.b.par_chunks_exact(self.rank)).with_min_len(256).for_each(|(y, b)| *y += crate::weights::dot(b, &z));
    }
}

/// A on the device and the place for its A x of up to `TMAX` rows, which is its own because a recorded graph keeps the address. `live`: `TMAX`
/// zeros, the row flags `lora_b` reads.
struct Down { w: GpuTensor, z: u64, live: u64 }

impl Down {
    /// The floats from one row of A x to the next. B is as wide, and nothing ever writes the columns past the rank: they stay the zeros they
    /// were allocated as.
    fn stride(&self) -> usize { self.w.rows.next_multiple_of(Factors::PAD) }
}

/// The factors of a matrix on the device (`GpuTensor::adapter`). `b` is [rows][padded rank], its largest value 1 and the rest in its `scale`.
pub struct Adapter { a: Arc<Down>, b: GpuTensor }

impl Adapter {
    /// Whether the factors are of a `rows` x `cols` matrix.
    pub fn fits(&self, rows: usize, cols: usize) -> bool { (self.b.rows, self.a.w.cols) == (rows, cols) }

    /// Where A [rank][cols] and B [rows][the floats from one row to the next] lie, both F32, the rank, that stride, and the factor of B A: for a backend that
    /// adds B A to a copy of the weights instead of a step behind the product.
    pub fn factors(&self) -> (u64, u64, usize, usize, f32) { (self.a.w.ptr, self.b.ptr, self.a.w.rows, self.b.cols, self.b.scale) }

    /// The factors of matrices of (rows, cols) in one allocation (HIP rounds each up to 2 MiB). Returns them in order and its bytes.
    pub fn upload(be: &dyn Backend, list: &[(usize, usize, &Factors)]) -> anyhow::Result<(Vec<Arc<Adapter>>, usize)> {
        ensure!(be.adapter_steps().is_some(), "the {} backend runs no LoRA adapters", be.name());
        let mut bytes = 0;
        let mut take = |n: usize| { let at = bytes; bytes += n.next_multiple_of(ALIGN); at };
        // (the A's factors, its offset, the offset of its A x), and per matrix (its A, the offset of its B).
        let mut downs: Vec<(&Factors, usize, usize, usize)> = vec![];
        let mut at = vec![];
        for &(rows, cols, f) in list {
            ensure!((f.a.len(), f.b.len()) == (f.rank * cols, rows * f.rank), "the factors do not fit a {rows} x {cols} matrix");
            let pad = f.padded();
            let a = downs.iter().position(|d| Arc::ptr_eq(&d.0.a, &f.a)).unwrap_or_else(|| {
                downs.push((f, cols, take(4 * f.rank * cols), take(4 * TMAX * (pad + 1))));
                downs.len() - 1
            });
            at.push((a, take(4 * rows * pad)));
        }
        let buf = be.alloc(bytes)?;
        let tensor = |at: usize, rows: usize, cols: usize| -> anyhow::Result<GpuTensor> { Ok(GpuTensor::new(GgmlType::F32, rows, cols, buf.view(at, 4 * rows * cols)?)) };
        let mut on = vec![];
        for (f, cols, a, z) in downs {
            let pad = f.padded();
            be.put(&f.a, &buf, a / 4)?;
            on.push(Arc::new(Down { w: tensor(a, f.rank, cols)?, z: buf.addr() + z as u64, live: buf.addr() + (z + 4 * TMAX * pad) as u64 }));
        }
        let mut out = vec![];
        for (&(rows, _, f), (a, b)) in list.iter().zip(at) {
            let pad = f.padded();
            let most = f.b.iter().fold(0f32, |m, v| m.max(v.abs()));
            let most = if most > 0.0 { most } else { 1.0 };
            let mut v = vec![0f32; rows * pad];
            for (d, s) in v.chunks_exact_mut(pad).zip(f.b.chunks_exact(f.rank)) { for (d, s) in d.iter_mut().zip(s) { *d = s / most; } }
            be.put(&v, &buf, b / 4)?;
            out.push(Arc::new(Adapter { a: on[a].clone(), b: tensor(b, rows, pad)?.with_scale(most) }));
        }
        Ok((out, bytes))
    }
}

/// A product whose step is still to be queued: y[t] += B (A x[t]) for `nt` rows.
struct Step { f: Arc<Adapter>, x: u64, xs: usize, y: u64, ys: usize, nt: usize }

/// The steps of a backend's products with adapters. A product outside a group is followed by its step at once; in a group (`held`:
/// `Backend::batch`, whose launches have no order among them, and `Backend::adapters_after`) they come together behind it, every A x first, once where matrices share A
/// and x, then every B. `z`: the places for A x of more rows, by rank, so that those of one rank never write the padding of another.
#[derive(Default)]
pub struct AdapterSteps { held: AtomicUsize, todo: Mutex<Vec<Step>>, z: Mutex<HashMap<usize, Buf>>, gated: Mutex<Vec<(u64, u64, usize)>>, up: Mutex<Option<Buf>> }

impl AdapterSteps {
    /// The step of the product y[t] = W x[t] of `nt` rows that was just queued, or y[t] += W x[t]. Nothing for a matrix without an adapter.
    #[allow(clippy::too_many_arguments)]
    pub fn after<B: Backend + ?Sized>(&self, be: &B, w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize, nt: usize) -> anyhow::Result<()> {
        let Some(f) = &w.adapter else { return Ok(()) };
        self.todo.lock().unwrap().push(Step { f: f.clone(), x, xs, y, ys, nt });
        if self.held.load(Relaxed) > 0 { return Ok(()); }
        self.run(be)
    }

    /// Run `f`, whose products' steps wait for its end.
    pub fn held<B: Backend + ?Sized>(&self, be: &B, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        /// Counts the group out also when `f` panics: a count that stayed would hold back every later step.
        struct Group<'a>(&'a AdapterSteps, bool);
        impl Drop for Group<'_> {
            fn drop(&mut self) {
                let last = self.0.held.fetch_sub(1, Relaxed) == 1;
                if last && !self.1 {
                    self.0.todo.lock().unwrap_or_else(|e| e.into_inner()).clear();
                    self.0.gated.lock().unwrap_or_else(|e| e.into_inner()).clear();
                }
            }
        }
        self.held.fetch_add(1, Relaxed);
        let mut group = Group(self, false);
        f()?;
        group.1 = true;
        drop(group);
        if self.held.load(Relaxed) > 0 { Ok(()) } else { self.run(be) }
    }

    /// `gemm_dense` with the SwiGLU, y[m] = silu(y[m]) * W x[m], of a matrix with an adapter: the step belongs before the activation, so the
    /// product gets a place of its own (`act` without the activation) and the gate comes last. One in a group, its rows of y without a gap.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu<B: Backend + ?Sized>(&self, be: &B, w: &GpuTensor, n: usize, x: u64, xs: usize, y: u64, ys: usize, act: i32) -> anyhow::Result<()> {
        ensure!(ys == w.rows && self.gated.lock().unwrap().is_empty(), "a SwiGLU GEMM with an adapter: rows of y with a gap, or a second one in a group");
        let up = Self::room(be, &self.up, 4 * n * w.rows)?.addr();
        be.gemm_dense(w, n, x, xs, up, w.rows, act & !3)?;
        self.gated.lock().unwrap().push((y, up, n * w.rows));
        if self.held.load(Relaxed) > 0 { return Ok(()); }
        self.run(be)
    }

    /// Room for `swiglu` of `floats` output values, which must not be allocated while a graph records.
    pub fn reserve_swiglu<B: Backend + ?Sized>(&self, be: &B, floats: usize) -> anyhow::Result<usize> { Self::room(be, &self.up, 4 * floats).map(|b| b.len()) }

    /// Room for the A x of the groups of `Factors::meet`, so that no prompt has to allocate it. Returns the bytes.
    pub fn reserve<B: Backend + ?Sized>(&self, be: &B, meet: &HashMap<usize, usize>) -> anyhow::Result<usize> {
        meet.iter().map(|(&rank, n)| self.place(be, rank, 4 * n * rank.next_multiple_of(Factors::PAD) * PIECE).map(|b| b.len())).sum()
    }

    fn place<B: Backend + ?Sized>(&self, be: &B, rank: usize, bytes: usize) -> anyhow::Result<Buf> {
        let mut z = self.z.lock().unwrap();
        if z.get(&rank).is_none_or(|b| b.len() < bytes) { z.remove(&rank); z.insert(rank, be.alloc(bytes)?); }
        Ok(z[&rank].clone())
    }

    fn room<B: Backend + ?Sized>(be: &B, room: &Mutex<Option<Buf>>, bytes: usize) -> anyhow::Result<Buf> {
        let mut b = room.lock().unwrap();
        if b.as_ref().is_none_or(|b| b.len() < bytes) { *b = None; *b = Some(be.alloc(bytes)?); }
        Ok(b.clone().unwrap())
    }

    fn run<B: Backend + ?Sized>(&self, be: &B) -> anyhow::Result<()> {
        // Both before any launch: the batches below end in this function too.
        let mut todo = std::mem::take(&mut *self.todo.lock().unwrap());
        let gated = std::mem::take(&mut *self.gated.lock().unwrap());
        while !todo.is_empty() {
            // (step, whether it computes A x, where that is: an address, or an offset in the place of its rank), and the end of each place.
            let (mut now, mut later, mut end): (Vec<(Step, bool, u64)>, Vec<Step>, HashMap<usize, usize>) = (vec![], vec![], HashMap::new());
            for mut s in todo {
                if s.nt > PIECE {
                    later.push(Step { f: s.f.clone(), x: s.x + 4 * (PIECE * s.xs) as u64, y: s.y + 4 * (PIECE * s.ys) as u64, nt: s.nt - PIECE, ..s });
                    s.nt = PIECE;
                }
                let few = s.nt <= TMAX;
                let same_a = |o: &&(Step, bool, u64)| Arc::ptr_eq(&o.0.f.a, &s.f.a) && (o.0.nt <= TMAX) == few;
                if let Some(o) = now.iter().filter(same_a).find(|o| (o.0.x, o.0.xs, o.0.nt) == (s.x, s.xs, s.nt)) { let z = o.2; now.push((s, false, z)); }
                // The place of this A holds another input's A x: after this round.
                else if few && now.iter().any(|o| same_a(&o)) { later.push(s); }
                else if few { let z = s.f.a.z; now.push((s, true, z)); }
                else { let at = end.entry(s.f.a.w.rows).or_default(); let z = *at as u64; *at += 4 * s.f.a.stride() * s.nt; now.push((s, true, z)); }
            }
            let places: HashMap<usize, Buf> = end.into_iter().map(|(rank, n)| Ok((rank, self.place(be, rank, n)?))).collect::<anyhow::Result<_>>()?;
            let z = |s: &Step, at: u64| if s.nt <= TMAX { at } else { places[&s.f.a.w.rows].addr() + at };
            // `SAME_X`: a backend's int8 copy of the last x stays what the product before left, as without the step.
            let mut down = || now.iter().filter(|n| n.1).try_for_each(|(s, _, at)| {
                let (a, z) = (&s.f.a, z(s, *at));
                if s.nt <= TMAX { be.gemvn(&a.w, s.x, s.xs, z, a.stride(), s.nt) } else { be.gemm_dense(&a.w, s.nt, s.x, s.xs, z, a.stride(), SAME_X) }
            });
            let mut up = || now.iter().try_for_each(|(s, _, at)| {
                let (a, b, z) = (&s.f.a, &s.f.b, z(s, *at));
                if s.nt <= TMAX { be.adapter_add(b, a.w.rows, z, a.live, s.y, s.ys, s.nt) } else { be.gemm_dense(b, s.nt, z, b.cols, s.y, s.ys, 2 | SAME_X) }
            });
            // `beside` already gives its launches a place of their own; a batch inside it would end that.
            if now.len() > 1 && !be.beside_active() { be.batch(&mut down)?; be.batch(&mut up)?; } else { down()?; up()?; }
            todo = later;
        }
        // Launches of at most 65535 workgroups of 256.
        const STEP: usize = 65535 * 256;
        for (y, up, n) in gated {
            for at in (0..n).step_by(STEP) { be.swiglu(y + 4 * at as u64, up + 4 * at as u64, (n - at).min(STEP))?; }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two adapters joined give the sum of their changes, and equal A's are one.
    #[test]
    fn joined_adapters_add_up() {
        let v = |n: usize, s: f32| (0..n).map(|i| s - 0.75 * i as f32).collect::<Vec<f32>>();
        let (pa, pb, qa, qb, x) = (v(3, 0.5), v(2, 1.0), v(6, -1.0), v(4, 2.0), [0.5f32, -2.0, 3.0]);
        let parts = [(1, &pa[..], &pb[..], 2.0), (2, &qa[..], &qb[..], 0.25)];
        let f = Arc::new(Factors::join(2, &parts, &[]).unwrap());
        let mut got = [0f32; 2];
        f.add(&x, &mut got);
        for (r, got) in got.iter().enumerate() {
            let want: f32 = parts.iter().map(|(n, a, b, m)| m * (0..*n).map(|k| b[r * n + k] * (0..3).map(|i| a[k * 3 + i] * x[i]).sum::<f32>()).sum::<f32>()).sum();
            assert!((got - want).abs() < 1e-4 * want.abs().max(1.0), "row {r}: {got} against {want}");
        }
        let other = Arc::new(Factors::join(2, &[(1, &pa, &qb[..2], 1.0), (2, &qa, &qb, 1.0)], &[f.clone()]).unwrap());
        assert!(Arc::ptr_eq(&f.a, &other.a));
        let alone = Factors::new(3, v(9, 1.0), v(6, 1.0)).unwrap();
        assert_eq!(Factors::meet([vec![&*f, &other], vec![&f, &alone], vec![&f]]), HashMap::from([(3, 2)]));
    }

    /// Scaling the rows of A into B leaves B A as it was, a zero row included.
    #[test]
    fn factors_keep_their_product() {
        let (a, b) = (vec![3e-6, 4e-6, 0.0, 0.0, 2.0, 0.0], vec![1.0, 5.0, -1.0, 2.0, 7.0, 0.5]);
        let f = Factors::new(3, a.clone(), b.clone()).unwrap();
        assert_eq!(&f.a[..4], [0.6, 0.8, 0.0, 0.0]);
        let x = [1.5f32, -2.0];
        let mut y = [10.0f32, 20.0];
        f.add(&x, &mut y);
        for (r, y) in y.iter().enumerate() {
            let want = [10.0, 20.0][r] + (0..3).map(|k| b[r * 3 + k] * (a[2 * k] * x[0] + a[2 * k + 1] * x[1])).sum::<f32>();
            assert!((y - want).abs() < 1e-5, "row {r}: {y} against {want}");
        }
        assert!(Factors::new(1, vec![1e30], vec![1e30]).is_err());
    }
}
