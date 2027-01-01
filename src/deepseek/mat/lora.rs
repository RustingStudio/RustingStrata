//! LoRA factors beside the dense matrices ([`Mat`]): y = W x + B (A x) wherever one is multiplied, on the host and on the GPUs. They are
//! found by where the weights lie, as the GPU copies are (`Dev::uploaded`), so every copy of a `Mat` has them.
use super::{Mat, dev};
use crate::backend::{Adapter, Factors};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, RwLock};

/// The address and length of a matrix's weights.
type Key = (usize, usize);
/// A matrix's factors, and their copy on the GPU (its number) that has the matrix.
#[derive(Clone)]
struct Beside { host: Arc<Factors>, gpu: Option<(usize, Arc<Adapter>)> }

/// Whether `ALL` holds any: all a product asks without an adapter.
static ANY: AtomicBool = AtomicBool::new(false);
static ALL: RwLock<Option<HashMap<Key, Beside>>> = RwLock::new(None);

fn key(data: &[u8]) -> Key { (data.as_ptr() as usize, data.len()) }
fn of(data: &[u8]) -> Option<Beside> {
    if !ANY.load(Relaxed) { return None; }
    ALL.read().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&key(data)).cloned()
}

/// Whether `m` has factors.
pub(super) fn on(m: &Mat) -> bool { of(m.data).is_some() }

/// The factors of the matrix with the weights `data` on GPU `part`. One that has some, but none there, must not be multiplied there.
pub(super) fn on_gpu(data: &[u8], part: usize) -> Option<Arc<Adapter>> {
    of(data).map(|b| b.gpu.filter(|g| g.0 == part).expect("a matrix with an adapter on a GPU without its factors").1)
}

/// Add the factors of `m` to its products `y`, a row for each of `xs`, computed on the host.
pub(super) fn add<'x>(m: &Mat, xs: impl IntoIterator<Item = &'x [f32]>, y: &mut [f32]) {
    if let Some(b) = of(m.data) { for (x, y) in xs.into_iter().zip(y.chunks_exact_mut(m.rows)) { b.host.add(x, y); } }
}

/// The adapters of a model. They leave its matrices when this drops.
pub struct Attached { on: Vec<(Key, Option<u32>)>, bytes: Vec<(usize, usize)> }

impl Attached {
    /// Put factors on matrices, on their GPU too where they have a copy there. `meet`: the A of each rank that meet in one group of
    /// products (`Factors::meet`). Returns the bytes of VRAM they take too.
    pub fn new(list: &[(Mat, Arc<Factors>)], meet: &HashMap<usize, usize>) -> anyhow::Result<(Attached, usize)> {
        if let Some((m, _)) = list.iter().find(|(m, _)| on(m)) { anyhow::bail!("a loaded model already has an adapter on this {} x {} matrix", m.rows, m.cols); }
        let (gpu, bytes) = match dev::get().filter(|_| list.iter().any(|(m, _)| m.gpu.is_some())) {
            Some(d) => d.lock().unwrap().set_adapters(list, meet)?,
            None => (vec![None; list.len()], vec![]),
        };
        ALL.write().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().extend(list.iter().zip(gpu).map(|((m, f), gpu)| (key(m.data), Beside { host: f.clone(), gpu })));
        ANY.store(true, Relaxed);
        let taken = bytes.iter().map(|b| b.1).sum();
        Ok((Attached { on: list.iter().map(|(m, _)| (key(m.data), m.gpu)).collect(), bytes }, taken))
    }
}

impl Drop for Attached {
    fn drop(&mut self) {
        let mut all = ALL.write().unwrap_or_else(|e| e.into_inner());
        let Some(map) = all.as_mut() else { return };
        let gone: Vec<_> = self.on.iter().filter_map(|(k, id)| Some((*id, map.remove(k)?.gpu?.1))).collect();
        ANY.store(!map.is_empty(), Relaxed);
        drop(all);
        if let Some(d) = dev::opened() { d.lock().unwrap_or_else(|e| e.into_inner()).drop_adapters(&gone, &self.bytes); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek::mat::{matvec_many, matvec_many_cpu, matvec_many_cpu_shared, matvec_rows, matvec_rows_many, matvec_rows_sets};
    use crate::quant::GgmlType;

    /// Every product of a host matrix adds the factors on it, by the float path, the integer dots and the rows of MXFP4 (`cpu`), and none
    /// once they are off. The matrices are the test's own, so other tests do not see the factors.
    #[test]
    fn host_products_add_the_factors() {
        let (cols, rows, rank) = (256usize, 640usize, 3usize);
        let v = |n: usize, k: usize| (0..n).map(|i| ((i * 37 + k * 11 + i / 7) % 101) as f32 / 50.0 - 1.0).collect::<Vec<f32>>();
        let f32s: Vec<u8> = v(rows * cols, 1).iter().flat_map(|v| v.to_le_bytes()).collect();
        let q8: Vec<u8> = v(rows * cols, 2).chunks_exact(32).flat_map(|b| half::f16::from_f32(0.01).to_le_bytes().into_iter().chain(b.iter().map(|v| (v * 100.0) as i8 as u8))).collect();
        let fp4: Vec<u8> = (0..rows * cols / 32).flat_map(|i| std::iter::once(125u8).chain((0..16).map(move |k| (i * 7 + k * 29) as u8))).collect();
        for (ty, data, cpu) in [(GgmlType::F32, &f32s, false), (GgmlType::Q8_0, &q8, false), (GgmlType::Q8_0, &q8, true), (GgmlType::MXFP4, &fp4, true)] {
            let m = Mat { data, ty, rows, cols, cpu, gpu: None, scale: 1.0 };
            // Beside it one without factors, as an expert or a norm would be.
            let other = Mat { data: &data[..data.len() / 2], rows: rows / 2, ..m };
            for n in [1usize, 2, 9] {
                let x = v(n * cols, 3);
                let xs: Vec<&[f32]> = x.chunks_exact(cols).collect();
                let all = || -> Vec<(&str, Vec<f32>)> {
                    let mut one = vec![0f32; rows];
                    m.matvec(xs[0], &mut one);
                    let mut out = vec![("matvec", one), ("matvec_rows", matvec_rows(&m, &xs)), ("matvec_rows_sets", matvec_rows_sets(&[(m, 0)], &x, n)), ("matvec_rows_many", matvec_rows_many(&[(m, n)], &x)),
                        ("matvec_many, one x", matvec_many(&[m, other], xs[0], 0)), ("matvec_many, an x each", matvec_many(&[m, other], &[xs[0], xs[0]].concat(), cols))];
                    // These may leave it to the caller, but not leave the factors out.
                    out.extend(matvec_many_cpu_shared(&[m, other], xs[0]).map(|y| ("matvec_many_cpu_shared", y)));
                    out.extend(matvec_many_cpu(&[m, other], &[xs[0], xs[0]]).map(|y| ("matvec_many_cpu", y)));
                    out
                };
                let plain = all();
                let f = Arc::new(Factors::new(rank, v(rank * cols, 4), v(rows * rank, 5)).unwrap());
                let on = Attached::new(&[(m, f.clone())], &HashMap::new()).unwrap().0;
                assert!(Attached::new(&[(m, f.clone())], &HashMap::new()).is_err(), "a second adapter took the matrix over");
                for (what, got) in all() {
                    let mut want = plain.iter().find(|p| p.0 == what).unwrap().1.clone();
                    let t = if what.contains("rows") { n } else { 1 };
                    for (x, y) in xs[..t].iter().zip(want.chunks_exact_mut(rows)) { f.add(x, y); }
                    assert_eq!(got, want, "{ty:?}, {n} rows, {what}");
                }
                drop(on);
                for ((what, a), (_, b)) in all().iter().zip(&plain) { assert_eq!(a, b, "{ty:?}, {n} rows, {what} after the adapter is gone"); }
            }
        }
    }
}
