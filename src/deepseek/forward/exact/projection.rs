//! The projections of several rows that `STRATA_DS_REPRODUCIBLE` makes, against main's in a scratch with room for all.
use super::*;
use crate::deepseek::mat::dev::exact::rows::LAUNCHED;

/// The kernel follows from a projection's own number of rows, not from that of a piece.
#[test]
fn a_cut_projection_keeps_its_kernel() {
    if !alone("projection::a_cut_projection_keeps_its_kernel") { return; }
    let (rows, cols) = (64usize, 96usize);
    let heap: Vec<Vec<f32>> = (0..3).map(|i| { let mut below = chunk::random(i); (0..rows * cols).map(|_| below(1 << 20) as f32 / 524288.0 - 1.0).collect() }).collect();
    let mut below = chunk::random(9);
    let x: Vec<f32> = (0..620 * cols).map(|_| below(1 << 20) as f32 / 524288.0 - 1.0).collect();
    let cards = |scratch: usize| -> (Vec<Arc<RowsGpu>>, Vec<Mat<'static>>) {
        let c = stub_cards(&[(1 << 30, 1 << 30); 2], scratch, false, &Log::default());
        let up = |i: usize| {
            // SAFETY: the bytes live as long as the test.
            let data: &'static [u8] = unsafe { std::slice::from_raw_parts(heap[i].as_ptr().cast(), 4 * rows * cols) };
            dev::exact::upload(usize::from(i == 2), &Mat { data, ty: crate::quant::GgmlType::F32, rows, cols, cpu: true, gpu: None, scale: if i == 1 { 0.5 } else { 1.0 } })
        };
        (c, (0..3).map(up).collect())
    };
    let input = |n: usize| x[..n * cols].chunks_exact(cols).collect::<Vec<_>>();
    // Main, with room for all.
    let lens = [1usize, 2, 3, 4, 5, 127, 128, 129, 130, 131, 132, 133, 259, 260, 261, 512, 515, 600];
    let (_c, ms) = cards(1 << 17);
    let want: Vec<Vec<u32>> = lens.iter().map(|&n| bits(&dev::get().unwrap().lock().unwrap().rows(&ms[1], &input(n)).unwrap())).collect();
    let jobs = |ms: &[Mat<'static>], n: usize| -> Vec<(Mat<'static>, usize)> { ms.iter().map(|m| (*m, n)).collect() };
    let together: Vec<Vec<u32>> = lens.iter().map(|&n| ms.iter().enumerate().flat_map(|(i, m)| bits(&dev::get().unwrap().lock().unwrap().rows(m, &x[i * 7 * cols..][..n * cols].chunks_exact(cols).collect::<Vec<_>>()).unwrap())).collect()).collect();
    drop(_c);
    for (scratch, tiles) in [(128 * cols, 1), (300 * cols, 2), (1 << 17, 4)] {
        let (c, ms) = cards(scratch);
        for ((&n, want), together) in lens.iter().zip(&want).zip(&together) {
            for a in &LAUNCHED { a.store(0, SeqCst); }
            c[0].launched.lock().unwrap().clear();
            let y = bits(&dev::get().unwrap().lock().unwrap().rows_exact(&ms[1], &input(n)).unwrap());
            let fits = n * cols <= scratch;
            let pieces = if fits { 1 } else { n.div_ceil(tiles * 128) };
            let l: Vec<&str> = c[0].launched.lock().unwrap().iter().map(|l| l.0).collect();
            assert_eq!(l, vec![if n <= 4 { "gemvn" } else { "gemm" }; pieces], "{n} rows");
            let rest = n % (tiles * 128);
            let few = |name: &str| c[0].launched.lock().unwrap().iter().filter(|l| l.0 == name && l.4.len() <= 4 * cols).count() as u64;
            assert_eq!(LAUNCHED.each_ref().map(|c| c.load(SeqCst)), [u64::from(!fits), if fits { 0 } else { pieces as u64 }, few("gemm"), few("gemvn")]);
            assert_eq!((few("gemm"), few("gemvn")), (u64::from(!fits && (1..=4).contains(&rest)), u64::from(n <= 4)));
            assert_eq!(&y, want, "{n} rows, scratch for {tiles} tiles");
            // Three jobs, the last on the other card, each on its own rows.
            let input: Vec<f32> = (0..3).flat_map(|i| x[i * 7 * cols..][..n * cols].iter().copied()).collect();
            assert_eq!(&bits(&dev::get().unwrap().lock().unwrap().rows_many_exact(&jobs(&ms, n), &input).unwrap()), together, "{n} rows a job");
        }
        let short = dev::get().unwrap().lock().unwrap().rows_exact(&Mat { gpu: None, ..ms[0] }, &input(2));
        assert!(short.unwrap_err().to_string().contains("not on a card"));
    }
    // Less than a tile.
    let (_c, ms) = cards(128 * cols - 1);
    assert!(dev::get().unwrap().lock().unwrap().rows_exact(&ms[0], &input(200)).unwrap_err().to_string().contains("do not fit the scratch"));
    println!("STUB CARDS done");
}
