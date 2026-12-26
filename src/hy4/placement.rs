//! Hy4 expert routing. Keep all three projections on the same device, including
//! when some matrices have to be staged. Each device owns its stream and scratch.
use crate::deepseek::mat::{
    Mat,
    dev::{self, Dev, Part, STAGED},
};
use rayon::prelude::*;

pub(super) struct Placement {
    cards: Vec<usize>,
    devices: usize,
}

// Smooth weighted round robin keeps consecutive experts spread across cards,
// even when only a small fraction of a layer is selected.
fn distribute(space: &[usize], n: usize) -> Vec<usize> {
    let total: i128 = space.iter().map(|&x| x as i128).sum();
    let mut credit = vec![0i128; space.len()];
    (0..n)
        .map(|i| {
            if total == 0 {
                return i % space.len();
            }
            for (c, &s) in credit.iter_mut().zip(space) {
                *c += s as i128;
            }
            let d = credit
                .iter()
                .enumerate()
                .max_by_key(|(_, c)| **c)
                .unwrap()
                .0;
            credit[d] -= total;
            d
        })
        .collect()
}

type Pair = (usize, usize, f32);

#[derive(Default)]
struct Batch<'a> {
    slots: Vec<usize>,
    gate: Vec<Mat<'a>>,
    up: Vec<Mat<'a>>,
    down: Vec<Mat<'a>>,
    pairs: Vec<Vec<Pair>>,
}

impl Placement {
    pub fn new(ne: usize) -> Self {
        let space = dev::get()
            .map(|d| d.lock().unwrap().expert_capacity())
            .unwrap_or_default();
        let devices = space.len();
        let cards = if devices > 0 {
            distribute(&space, ne)
        } else {
            vec![]
        };
        Self { cards, devices }
    }

    pub fn lookup<'a>(&self, m: &Mat<'a>, e: usize, ne: usize, evict: bool) -> Mat<'a> {
        if self.cards.is_empty() {
            return m.expert_opt(e, ne, evict);
        }
        let mut x = m.expert_host(e, ne);
        x.gpu = dev::get().and_then(|d| d.lock().unwrap().placed_expert(&x, self.cards[e], evict));
        x
    }

    // Consult gates before splitting misses between CPU and GPU. When
    // every miss goes to the GPU, replacements can already run in parallel.
    pub fn gates<'a>(
        &self,
        m: &Mat<'a>,
        sel: &[(usize, f32)],
        ne: usize,
        evict: bool,
    ) -> Vec<Mat<'a>> {
        if evict
            && self.devices > 1
            && let Some(dev) = dev::get()
        {
            let mut jobs: Vec<_> = sel
                .iter()
                .map(|&(e, _)| (m.expert_host(e, ne), self.cards[e]))
                .collect();
            dev.lock().unwrap().placed_many(&mut jobs);
            return jobs.into_iter().map(|j| j.0).collect();
        }
        sel.iter().map(|s| self.lookup(m, s.0, ne, evict)).collect()
    }

    pub fn decode<'a>(
        &self,
        selected: &[(Mat<'a>, usize, f32)],
        gates: &Mat<'a>,
        up: &Mat<'a>,
        down: &Mat<'a>,
        ne: usize,
    ) -> Vec<(Mat<'a>, Mat<'a>, Mat<'a>, f32)> {
        if self.devices > 1
            && let Some(dev) = dev::get()
        {
            let mut jobs = Vec::with_capacity(3 * selected.len());
            for &(g, e, _) in selected {
                let card = self.cards[e];
                if g.gpu.is_none() {
                    jobs.push((g, card));
                }
                jobs.push((up.expert_host(e, ne), card));
                jobs.push((down.expert_host(e, ne), card));
            }
            dev.lock().unwrap().placed_many(&mut jobs);
            let mut mats = jobs.into_iter().map(|j| j.0);
            return selected
                .iter()
                .map(|&(g, _, weight)| {
                    let gate = if g.gpu.is_some() {
                        g
                    } else {
                        mats.next().unwrap()
                    };
                    (gate, mats.next().unwrap(), mats.next().unwrap(), weight)
                })
                .collect();
        }
        let on = |m: &Mat<'a>, e| {
            let x = self.lookup(m, e, ne, true);
            if x.gpu.is_some() { x } else { x.staged() }
        };
        selected
            .iter()
            .map(|&(g, e, weight)| {
                let gate = if g.gpu.is_some() { g } else { on(gates, e) };
                (gate, on(up, e), on(down, e), weight)
            })
            .collect()
    }

    /// The caller holds no device locks. Acquire the device once, then give
    /// each worker exclusive access to one Part. No worker re-enters dev::get.
    pub fn run<'a>(
        &self,
        experts: impl Iterator<Item = usize>,
        gates: &[Mat<'a>],
        ups: &[Mat<'a>],
        downs: &[Mat<'a>],
        x: &[f32],
        lim: f32,
        prompt: Option<(Vec<Vec<Pair>>, usize)>,
    ) -> Option<Vec<f32>> {
        let nl = downs.first()?.rows;
        if self.devices <= 1 {
            return match prompt {
                Some((pairs, k)) => {
                    crate::deepseek::mat::swiglu_chunk(gates, ups, downs, &pairs, x, k, lim)
                }
                None => crate::deepseek::mat::swiglu_experts(gates, ups, downs, x, 1, lim),
            };
        }
        let (mut pairs, k) = prompt.map_or((vec![], 0), |p| p);
        let mut batches: Vec<_> = (0..self.devices).map(|_| Batch::default()).collect();
        for (i, e) in experts.enumerate() {
            let card = self.cards[e];
            let b = &mut batches[card];
            for m in [gates[i], ups[i], downs[i]] {
                let id = m.gpu?;
                if (id != STAGED && dev::gpu_of(id) != card) || (k != 0 && m.scale != 1.0) {
                    return None;
                }
            }
            b.slots.push(i);
            b.gate.push(gates[i]);
            b.up.push(ups[i]);
            b.down.push(downs[i]);
            if k != 0 {
                b.pairs.push(std::mem::take(&mut pairs[i]));
            }
        }
        let run = |p: &mut Part, b: &Batch| {
            if b.slots.is_empty() {
                return Some(vec![]);
            }
            if k == 0 {
                Dev::swiglu_experts_on(p, &b.gate, &b.up, &b.down, x, 1, lim)
            } else {
                Dev::swiglu_chunk_on(p, &b.gate, &b.up, &b.down, &b.pairs, x, k, lim)
            }
        };
        let mut d = dev::get()?.lock().unwrap();
        if d.parts.len() != batches.len() {
            return None;
        }
        let outputs = d
            .parts
            .par_iter_mut()
            .zip(&batches)
            .map(|(p, b)| run(p, b))
            .collect::<Option<Vec<_>>>()?;
        drop(d);
        let rows = if k == 0 {
            gates.len()
        } else {
            x.len() / gates[0].cols
        };
        merge(&batches, outputs, rows, nl, k != 0)
    }
}

// Decode restores original router order. Prefill receives weighted partial
// sums from the devices and adds them in device order, never completion order.
fn merge(
    batches: &[Batch],
    outputs: Vec<Vec<f32>>,
    rows: usize,
    nl: usize,
    prompt: bool,
) -> Option<Vec<f32>> {
    let mut y = vec![0.; rows * nl];
    for (b, out) in batches.iter().zip(outputs) {
        if b.slots.is_empty() {
            continue;
        }
        if prompt {
            if out.len() != y.len() {
                return None;
            }
            for (dst, v) in y.iter_mut().zip(out) {
                *dst += v;
            }
        } else {
            if out.len() != nl * b.slots.len() {
                return None;
            }
            for (&i, row) in b.slots.iter().zip(out.chunks_exact(nl)) {
                y[i * nl..][..nl].copy_from_slice(row);
            }
        }
    }
    Some(y)
}

#[test]
fn placement_uses_remaining_space_and_handles_no_cache() {
    let plan = distribute(&[0, 3, 1], 512);
    assert_eq!(plan.iter().filter(|&&d| d == 1).count(), 384);
    assert_eq!(plan.iter().filter(|&&d| d == 2).count(), 128);
    assert_eq!(distribute(&[0, 0], 5), [0, 1, 0, 1, 0]);
    assert!(
        distribute(&[1, 1], 16)
            .chunks_exact(2)
            .all(|s| s[0] != s[1])
    );
}

#[test]
fn combine_device_outputs_with_an_idle_card() {
    let batches = [
        Batch {
            slots: vec![1],
            ..Default::default()
        },
        Batch::default(),
        Batch {
            slots: vec![0, 2],
            ..Default::default()
        },
    ];
    assert_eq!(
        merge(
            &batches,
            vec![vec![3., 4.], vec![], vec![1., 2., 5., 6.]],
            3,
            2,
            false
        )
        .unwrap(),
        [1., 2., 3., 4., 5., 6.]
    );
    assert_eq!(
        merge(
            &batches,
            vec![vec![3., 4.], vec![], vec![1., 2.]],
            1,
            2,
            true
        )
        .unwrap(),
        [4., 6.]
    );
    assert!(merge(&batches, vec![vec![], vec![], vec![1., 2.]], 1, 2, true).is_none());
}

/// Run in an isolated test process with STRATA_DS_GPU=1, STRATA_DS_DEVICES=0,1
/// and STRATA_HY41_MODEL pointing to the first shard. Reads only four experts.
#[test]
#[ignore = "needs two open devices and Hy4.1 weights"]
fn split_experts_match_one_device() {
    use crate::{deepseek::mat, gguf::Gguf};
    let path = std::env::var("STRATA_HY41_MODEL").unwrap();
    let g = Gguf::open(std::path::Path::new(&path)).unwrap();
    let ne = super::Hy4Config::from_gguf(&g).unwrap().n_expert;
    let plan = Placement::new(ne);
    assert_eq!(plan.devices, 2);
    let first = plan.cards.iter().position(|&d| d == 0).unwrap();
    let other = plan.cards.iter().position(|&d| d == 1).unwrap();
    let ids = [
        other,
        first,
        plan.cards.iter().rposition(|&d| d == 0).unwrap(),
        plan.cards.iter().rposition(|&d| d == 1).unwrap(),
    ];
    let load = |side| Mat::load_host(&g, &format!("blk.1.ffn_{side}_exps.weight")).unwrap();
    let gate = load("gate");
    let side = |name, staged: bool| -> Vec<_> {
        let m = load(name);
        ids.iter()
            .enumerate()
            .map(|(i, &e)| {
                if staged || i >= 2 {
                    return m.expert_host(e, ne).staged();
                }
                let w = plan.lookup(&m, e, ne, false);
                assert_eq!(dev::gpu_of(w.gpu.unwrap()), plan.cards[e]);
                w
            })
            .collect()
    };
    let (gs, us, ds) = (side("gate", false), side("up", false), side("down", false));
    let (g0, u0, d0) = (side("gate", true), side("up", true), side("down", true));
    let x: Vec<_> = (0..gate.cols * 5)
        .map(|i| (i % 43) as f32 / 21. - 1.)
        .collect();
    let check = |a: Vec<f32>, b: Vec<f32>| {
        assert_eq!(a.len(), b.len());
        assert!(a.iter().any(|v| v.abs() > 1e-6));
        for (u, v) in a.iter().zip(b) {
            assert!((u - v).abs() < 1e-4 * (1. + v.abs()), "{u} vs {v}");
        }
    };
    let row = &x[..gate.cols];
    for _ in 0..2 {
        check(
            plan.run(ids.into_iter(), &gs, &us, &ds, row, 10., None)
                .unwrap(),
            mat::swiglu_experts(&g0, &u0, &d0, row, 1, 10.).unwrap(),
        );
    }
    let pairs = vec![
        vec![(0, 0, 0.5), (1, 0, 0.2)],
        vec![(1, 1, 0.8), (2, 0, 1.)],
        vec![(0, 1, 0.5), (3, 0, 1.)],
        vec![(4, 0, 1.)],
    ];
    let expected = mat::swiglu_chunk(&g0, &u0, &d0, &pairs, &x, 2, 10.).unwrap();
    check(
        plan.run(ids.into_iter(), &gs, &us, &ds, &x, 10., Some((pairs, 2)))
            .unwrap(),
        expected,
    );
    mat::dev_free();
}
