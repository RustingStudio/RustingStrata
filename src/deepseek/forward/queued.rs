//! The experts of a prompt chunk queued together (`swiglu_each`) against one after another, on stub GPUs and on the CPU.
use super::*;

/// Experts queued together against today's loop, one after another, on stub GPUs that round each kernel in its own way and run nothing before
/// somebody waits. Matrices on any GPU (also a gate and its up on two), staged or on the CPU, for 1 to 512 tokens; now and then an expert of
/// another shape; much memory, some, and too little; a quantized input that has to grow, more often for the downs than for the gates or the
/// other way round; launches that are refused. Each expert's rows, the launches of each GPU and their inputs, every allocation in its order and
/// whether there was room, the memory left and the least there was are the same. Where nothing may be queued, so is the order of everything.
/// In a process of its own: the GPUs are the process's.
#[test]
fn queued_experts_are_todays_with_fewer_waits() {
    use crate::deepseek::mat::dev::{STAGED, gpu_of, stub_gpus};
    use crate::expert_cache::tests::RowsGpu;
    use std::sync::atomic::Ordering::SeqCst;
    const NAME: &str = "queued_experts_are_todays_with_fewer_waits";
    if std::env::var_os("STUB_GPUS").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", &format!("deepseek::forward::queued::{NAME}"), "--nocapture"]).env("STUB_GPUS", "1").output().unwrap();
        let log = String::from_utf8_lossy(&out.stderr) + String::from_utf8_lossy(&out.stdout);
        eprintln!("{log}");
        assert!(out.status.success() && log.contains("STUB GPUS done"));
        return;
    }
    const N: [usize; 13] = [1, 2, 4, 5, 8, 31, 32, 33, 64, 127, 128, 129, 512];
    let mut rng = 7u64;
    let mut below = move |n: usize| { rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (rng >> 33) as usize % n };
    // What the cases covered.
    let mut seen = std::collections::BTreeMap::<&str, usize>::new();
    let (mut before, mut after) = (0, 0);
    for case in 0..1200 {
        let gpus = [2, 1, 4, 2, 3][case % 5];
        // Gates with more columns than downs, and the reverse; in some cases a few experts have another shape, two of the three with a side that is no multiple of 4.
        let (n_embd, nf) = [(24, 8), (8, 24)][case / 5 % 2];
        let count = 3 + below(12);
        let dims: Vec<(usize, usize)> = (0..count).map(|_| if case % 7 == 3 && below(4) == 0 { [(nf, n_embd), (n_embd + 2, nf), (n_embd, nf + 2)][below(3)] } else { (n_embd, nf) }).collect();
        let heap: Vec<[Vec<f32>; 3]> = dims.iter().map(|&(a, b)| [a * b; 3].map(|n| (0..n).map(|_| below(4001) as f32 / 997.0 - 2.0).collect())).collect();
        let tokens: Vec<Vec<f32>> = (0..512).map(|_| (0..26).map(|_| below(4001) as f32 / 499.0 - 4.0).collect()).collect();
        // Where launches are refused, most experts can be queued: up to 4 rows each in a quarter of those cases, up to 33 in the others.
        let refuses = case % 4 == 0;
        let some = if !refuses { &N[..] } else if case % 16 == 0 { &N[..3] } else { &N[..8] };
        let xs: Vec<Vec<&[f32]>> = dims.iter().map(|&(w, _)| { let n = some[below(some.len())]; (0..n).map(|_| &tokens[below(512)][..w]).collect() }).collect();
        let mat = |e: usize, k: usize| { let (a, b) = dims[e]; Mat { data: unsafe { std::slice::from_raw_parts(heap[e][k].as_ptr().cast(), 4 * a * b) }, ty: crate::quant::GgmlType::F32,
            rows: if k < 2 { b } else { a }, cols: if k < 2 { a } else { b }, scale: [1.0, 1.5][case % 2], gpu: None, cpu: false } };
        // A GPU, then staged, then the CPU; most of them resident.
        let home: Vec<[usize; 3]> = (0..count).map(|_| [0; 3].map(|_| if below(if refuses { 60 } else { 12 }) == 0 { gpus + below(2) } else { below(gpus) })).collect();
        let on = |h: usize| h < gpus;
        let resident: Vec<(usize, Mat)> = (0..count).flat_map(|e| (0..3).map(move |k| (e, k))).filter(|&(e, k)| on(home[e][k])).map(|(e, k)| (home[e][k], mat(e, k))).collect();
        // One matrix, the largest inputs beside or without the one before, a few of them, no limit.
        let input = 512 * n_embd.max(nf) * 11 / 8;
        let free = [usize::MAX / 4, 2 * input + 800, input + 800, input / 3, 700, 100][below(if refuses { 3 } else { 6 })];
        let scratch = [512 * 24 * 3, 512 * 24, 300 * 24][if refuses { 0 } else { below(3) }];
        let lim = [0.0, 2.0, 10.0][case % 3];
        let refuse: Vec<(&'static str, u64)> = if refuses { (0..count).map(|e| (e, below(12))).filter(|r| r.1 < 3).map(|(e, k)| (if xs[e].len() <= 4 { "gemvn" } else { "gemm" }, heap[e][k].as_ptr() as u64)).collect() } else { vec![] };
        // The GPUs round differently; for some of them gates or downs are floats, some have a margin, in some cases none can say what allocates.
        let (floats, margin, mute, share) = ([0, 0, n_embd, nf][below(4)], below(3) == 0, case % 11 == 10, case % 13 == 12);
        let off = gpus == 1 || mute || share;
        let run = |queued: bool| {
            let log = std::sync::Arc::<std::sync::Mutex<Vec<(usize, char)>>>::default();
            let (ids, gpu) = stub_gpus(gpus, scratch, free, &resident, |kind| RowsGpu { kind, floats, margin, mute, log: log.clone(), ..Default::default() });
            for g in &gpu { *g.refuse.lock().unwrap() = refuse.clone(); }
            let mut ids = ids.into_iter();
            let experts: Vec<(usize, [Mat; 3])> = (0..count).map(|e| (e, [0, 1, 2].map(|k| {
                let h = home[e][k];
                Mat { gpu: if on(h) { ids.next() } else { (h == gpus).then_some(STAGED) }, ..mat(e, k) }
            }))).collect();
            // Also when an expert's rows are asked for.
            let rows_of = |e: usize| { log.lock().unwrap().push((e, 'e')); xs[e].clone() };
            let y = if queued { swiglu_experts(&experts, &rows_of, !share, lim) } else { experts.iter().map(|(e, [g, u, d])| (*e, swiglu_rows(g, u, d, &rows_of(*e), lim))).collect() };
            let y: Vec<(usize, Vec<u32>)> = y.iter().map(|(e, y)| (*e, y.iter().map(|v| v.to_bits()).collect())).collect();
            let gpu: Vec<_> = gpu.iter().map(|g| {
                let mut launched = std::mem::take(&mut *g.launched.lock().unwrap());
                launched.sort();
                (launched, std::mem::take(&mut *g.asked.lock().unwrap()), g.left.load(SeqCst) + g.late.load(SeqCst), g.least.load(SeqCst), g.kept.load(SeqCst), g.reads.load(SeqCst), std::mem::take(&mut *g.refused.lock().unwrap()))
            }).collect();
            let log = std::mem::take(&mut *log.lock().unwrap());
            (y, gpu, log)
        };
        let (one, all) = (run(false), run(true));
        for (e, (a, b)) in one.0.iter().zip(&all.0).enumerate() { assert!(a == b, "case {case}: expert {e} of {count}, {} tokens, on {:?} of {gpus} GPUs", xs[e].len(), home[e]); }
        assert_eq!(one.0.len(), all.0.len());
        assert!(!off || one.2 == all.2, "case {case}: nothing may be queued here, and the order of the work is another");
        let mut fewer = 0;
        for (g, (a, b)) in one.1.iter().zip(&all.1).enumerate() {
            assert!(a.0 == b.0, "case {case}: the launches of GPU {g}");
            assert_eq!((&a.1, a.2, a.3, a.4), (&b.1, b.2, b.3, b.4), "case {case}, GPU {g}: allocations, bytes left, the least there were, the kept input");
            assert!(b.5 <= a.5 && (!off || a.5 == b.5), "case {case}, GPU {g}: {} waits, {} before", b.5, a.5);
            let sorted = |r: &[(u64, usize, usize)]| { let mut r: Vec<u64> = r.iter().map(|r| r.0).collect(); r.sort(); r };
            assert_eq!(sorted(&a.6), sorted(&b.6), "case {case}, GPU {g}: the launches refused");
            fewer += usize::from(b.5 < a.5);
            // Rows that go one by one after a refusal wait as ever.
            let single = a.0.iter().filter(|l| l.0 == "gemv").count();
            (before, after) = (before + a.5 - single, after + b.5 - single);
        }
        let mut count = |what, yes: bool| *seen.entry(what).or_default() += usize::from(yes);
        count("one GPU", gpus == 1);
        count("GPUs that cannot say what allocates", mute && gpus > 1);
        count("a share for the CPU", share && gpus > 1 && !mute);
        count("fewer waits on two or more GPUs", fewer > 1);
        count("fewer waits and an allocation refused", fewer > 0 && one.1.iter().any(|g| g.1.iter().any(|a| !a.1)));
        let asked = |f: &dyn Fn(&[(usize, bool)]) -> bool| fewer > 0 && one.1.iter().any(|g| f(&g.1));
        count("fewer waits, two inputs that grew on a GPU", asked(&|a| a.iter().filter(|a| a.1 && a.0 % 11 == 0).count() > 1));
        count("fewer waits, refused and then room on a GPU", asked(&|a| a.iter().skip_while(|a| a.1).any(|a| a.1)));
        count("fewer waits under a margin, an input refused", margin && asked(&|a| a.iter().any(|a| !a.1 && a.0 % 11 == 0)));
        count("fewer waits, only gates or only downs quantized", floats > 0 && fewer > 0);
        // Launches that were refused among others that one readback waited for, by the rows of the matrix's expert.
        let refused = |few: bool, f: fn(usize, usize) -> bool| all.1.iter().flat_map(|g| &g.6).any(|r| f(r.1, r.2) && (0..heap.len()).any(|e| (xs[e].len() <= 4) == few && heap[e].iter().any(|m| m.as_ptr() as u64 == r.0)));
        count("refused before others of a wait, up to 4 rows", refused(true, |a, b| a == 0 && b > 0));
        count("refused between others of a wait, up to 4 rows", refused(true, |a, b| a > 0 && b > 0));
        count("refused after others of a wait, up to 4 rows", refused(true, |a, b| a > 0 && b == 0));
        count("refused before others of a wait, more rows", refused(false, |a, b| a == 0 && b > 0));
        count("refused between others of a wait, more rows", refused(false, |a, b| a > 0 && b > 0));
        count("refused after others of a wait, more rows", refused(false, |a, b| a > 0 && b == 0));
        count("fewer waits, an expert larger than the scratch", fewer > 0 && xs.iter().any(|x| x.len() * n_embd > scratch));
        count("fewer waits, a gate and its up on two GPUs", fewer > 0 && home.iter().any(|h| on(h[0]) && on(h[1]) && h[0] != h[1]));
        count("fewer waits, staged between resident ones", fewer > 0 && home.iter().skip(1).rev().skip(1).any(|h| h.contains(&gpus)));
        count("fewer waits, an expert of another width", fewer > 0 && dims.contains(&(nf, n_embd)));
        count("fewer waits, a side that is no multiple of 4", fewer > 0 && dims.iter().any(|d| (d.0 | d.1) % 4 != 0));
        count("rows one by one after a refusal", one.1.iter().any(|g| g.0.iter().any(|l| l.0 == "gemv")));
    }
    // The kept input is large enough from the start.
    let v: Vec<f32> = (0..64).map(|i| i as f32 / 7.0).collect();
    let m = Mat { data: unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), 256) }, ty: crate::quant::GgmlType::F32, rows: 8, cols: 8, scale: 1.0, gpu: None, cpu: false };
    let large = || RowsGpu { kept: (1 << 20).into(), ..Default::default() };
    // All resident: two waits a GPU for forty experts on three GPUs, 120 one by one.
    let (ids, gpu) = stub_gpus(3, 1 << 20, 0, &[(0, m), (1, m), (2, m)], |_| large());
    let experts: Vec<_> = (0..40).map(|e| ([0, 1, 2].map(|k| Mat { gpu: Some(ids[(e + k) % 3]), ..m }), vec![&v[e..e + 8]; e + 1])).collect();
    let alone: Vec<_> = experts.iter().map(|([g, u, d], x)| swiglu_rows(g, u, d, x, 1.0)).collect();
    let waits = || gpu.iter().map(|g| g.reads.load(SeqCst)).sum::<usize>();
    assert_eq!(waits(), 120);
    assert_eq!(swiglu_each(&experts, 1.0), alone);
    assert_eq!(waits(), 126);
    // An expert without rows or of another shape ends a run, and a side that is no multiple of 4 allows none.
    let ready = |e: &[([Mat; 3], Vec<&[f32]>)]| crate::deepseek::mat::dev::get().unwrap().lock().unwrap().ready_run(e);
    assert_eq!(ready(&experts), 40);
    let mut some = experts[..4].to_vec();
    some[2].1.clear();
    assert_eq!(ready(&some), 2);
    some[2] = ([Mat { rows: 6, ..some[2].0[0] }, Mat { rows: 6, ..some[2].0[1] }, Mat { cols: 6, ..some[2].0[2] }], some[3].1.clone());
    assert_eq!(ready(&some), 2);
    for i in [0, 1, 3] { some[i] = (some[2].0, some[i].1.clone()); }
    assert_eq!(ready(&some), 0);
    // The first and third filling of GPU 0 end with a gate, whose up starts the next one with the rows once more; GPU 1 has launches of its own in each
    // filling, and all launches of a filling come before the first readback.
    let log = std::sync::Arc::<std::sync::Mutex<Vec<(usize, char)>>>::default();
    let (ids, _gpu) = stub_gpus(2, 120, 0, &[(0, m), (1, m)], |kind| RowsGpu { kind, log: log.clone(), ..large() });
    let experts: Vec<_> = [0, 0, 1, 0, 1, 0, 1, 1, 0].map(|g| ([ids[g]; 3].map(|i| Mat { gpu: Some(i), ..m }), vec![&v[3 * g..3 * g + 8]; 5])).into();
    let alone: Vec<_> = experts.iter().map(|([g, u, d], x)| swiglu_rows(g, u, d, x, 1.0)).collect();
    log.lock().unwrap().clear();
    assert_eq!(swiglu_each(&experts, 1.0), alone);
    // Of 120 floats each way: 3 matrices of 5 rows out, 3 inputs in. Ten gates and ups on GPU 0, eight on GPU 1; then five and four downs.
    let wave = |a: usize, b: usize| [(0, a), (1, b)].into_iter().filter(|w| w.1 > 0).flat_map(|(g, n)| std::iter::once((g, 'u')).chain((0..n).map(move |_| (g, 'l')))).chain([(0, a), (1, b)].into_iter().filter(|w| w.1 > 0).map(|w| (w.0, 'r'))).collect::<Vec<_>>();
    assert_eq!(*log.lock().unwrap(), [wave(3, 3), wave(3, 3), wave(3, 2), wave(1, 0), wave(3, 3), wave(2, 1)].concat());
    // A copy that fails, once or for good, before or after it was queued: no reply, nothing left in a queue, and nobody gets the GPUs again.
    std::panic::set_hook(Box::new(|_| {}));
    let (mut ends, mut wrong) = (0, vec![]);
    for (what, copies) in [('u', 9), ('U', 9), ('r', 9)] {
        for (g, n, for_good) in (0..2).flat_map(|g| (0..copies).flat_map(move |n| [(g, n, false), (g, n, true)])) {
            let log = std::sync::Arc::<std::sync::Mutex<Vec<(usize, char)>>>::default();
            let (ids, gpu) = stub_gpus(2, 120, 0, &[(0, m), (1, m)], |kind| RowsGpu { kind, log: log.clone(), ..large() });
            let experts: Vec<_> = experts.iter().map(|(e, x)| (e.map(|m| Mat { gpu: Some(ids[gpu_of(m.gpu.unwrap())]), ..m }), x.clone())).collect();
            *gpu[g].faults.lock().unwrap() = if for_good { (n..99).map(|n| (what, n)).collect() } else { vec![(what, n)] };
            let end = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| swiglu_each(&experts, 1.0)));
            // GPU 0 has six copies each way, GPU 1 five.
            let fails = n < [6, 5][g];
            let as_it_should = if !fails { end.is_ok_and(|y| y == alone) } else {
                ends += 1;
                end.is_err() && gpu.iter().all(|g| g.queue.lock().unwrap().is_empty())
                    && std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| matvec_rows(&experts[0].0[0], &experts[0].1))).is_err()
            };
            if !as_it_should { wrong.push((what, g, n, for_good)); }
        }
    }
    let _ = std::panic::take_hook();
    assert!(ends == 66 && wrong.is_empty(), "{ends} copies failed; not as they should: {wrong:?}");
    stub_gpus(1, 1, 0, &[], |_| Default::default());
    crate::deepseek::mat::dev_free();
    eprintln!("STUB GPUS done: waits {before} -> {after}, copies that failed {ends}, cases {seen:?}");
    assert!(after < before && seen.values().all(|&n| n >= 10), "{before} {after} {seen:?}");
}

/// Without a GPU too, the experts of a chunk get together what each gets on its own.
#[test]
fn experts_together_equal_each_alone_on_the_cpu() {
    let v = |n: usize, k: usize| -> Vec<f32> { (0..n).map(|i| ((i * 7919 + k * 104729) % 2003) as f32 / 250.0 - 4.0).collect() };
    let heap: Vec<[Vec<f32>; 3]> = (0..9).map(|e| [0, 1, 2].map(|k| v(16 * 8, 3 * e + k))).collect();
    let xs: Vec<Vec<f32>> = (0..40).map(|t| v(16, 100 + t)).collect();
    for lim in [0.0, 2.0, 10.0] {
        let experts: Vec<([Mat; 3], Vec<&[f32]>)> = heap.iter().enumerate().map(|(e, h)| {
            let m = |k: usize, rows, cols| Mat { data: unsafe { std::slice::from_raw_parts(h[k].as_ptr().cast(), 4 * rows * cols) }, ty: crate::quant::GgmlType::F32, rows, cols, cpu: false, gpu: None, scale: 1.0 };
            ([m(0, 8, 16), m(1, 8, 16), m(2, 16, 8)], xs.iter().skip(e).step_by(e + 1).map(|x| x.as_slice()).collect())
        }).collect();
        for (y, ([g, u, d], x)) in swiglu_each(&experts, lim).iter().zip(&experts) { assert_eq!(*y, swiglu_rows(g, u, d, x, lim)); }
    }
}
