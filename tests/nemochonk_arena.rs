//! NemoChonk with `--arena` on Vulkan: the routed experts in host memory the GPU copies from, against the mapped file,
//! on a small synthetic model (4 blocks, F32) whose experts do not fit the VRAM budget. Every logit must be the same bit
//! for bit with no home, with room for one expert tensor only (host-visible memory that runs out) and with all of them.
//! Its own test binary: it opens the process-wide GPU path through the environment.
use rusting_strata::gguf::{Gguf, MoeOptions};
use rusting_strata::nemochonk::forward::NemoModel;
#[path = "common/nemo_tiny.rs"]
mod nemo_tiny;
use nemo_tiny::{VOCAB, build};

#[test]
fn arena_keeps_every_bit() {
    let bk = if std::env::var("NEMO_TEST_BACKEND").as_deref() == Ok("hip") { "hip" } else { "vulkan" };
    let Ok(be) = rusting_strata::backend::open(Some(bk), 0) else { return eprintln!("SKIP: no {bk} device") };
    if !matches!(be.alloc_host_mapped(1 << 20), Ok(Some(_))) { return eprintln!("SKIP: no host memory the device copies from in place") }
    drop(be);
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_arena_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    build(&path);
    let g = Gguf::open(&path).unwrap();
    let (mut plain, mut exps, mut one) = (0usize, 0usize, 0usize);
    for t in g.tensors.values() {
        let n = g.bytes(t).len();
        if t.name.contains("_exps") { (exps, one) = (exps + n, n); } else { plain += n; }
    }
    // SAFETY: the only test of this binary; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", bk);
        // A quarter of the experts fit in VRAM.
        std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 4) as f64 / 1e9));
        std::env::set_var("STRATA_NEMO_CPUMIN", "24");
    }
    // Two chunks, the second one with experts used by few tokens (on the CPU), then decode, which swaps cache slots.
    let prompt: Vec<u32> = (0..1100u32).map(|i| (i * i + 7 * i) % VOCAB as u32).collect();
    let run = |g: &Gguf, arena: Option<usize>| -> (usize, Vec<u32>) {
        let mut m = arena.map_or_else(|| NemoModel::new(g), |cap| NemoModel::with_arena(g, cap)).unwrap();
        let homes = m.arena_tensors();
        let mut bits: Vec<u32> = m.prefill(&prompt).unwrap().iter().map(|v| v.to_bits()).collect();
        for t in 0..24 { bits.extend(m.step(t * 5 % VOCAB as u32).unwrap().iter().map(|v| v.to_bits())); }
        drop(m);
        rusting_strata::deepseek::mat::dev_free();
        (homes, bits)
    };
    let (n, want) = run(&g, None);
    assert_eq!(n, 0, "no --arena, no homes");
    assert!(want.iter().all(|&b| f32::from_bits(b).is_finite()));
    for (cap, homes) in [(one - 1, 0), (one * 3 / 2, 1), (usize::MAX, 6)] {
        let (n, got) = run(&g, Some(cap));
        assert_eq!(n, homes, "expert tensors in host memory with a cap of {cap} bytes");
        assert!(got == want, "cap {cap}: the logits differ from the mapped file's");
    }
    // `--arena` with the file in anonymous memory first, and as the engine opens it for such a card, the file only mapped. It
    // stays readable after the experts left it.
    for arena_moves in [false, true] {
        let ga = Gguf::open_with_moe_options(&path, MoeOptions { arena: true, arena_moves, ..Default::default() }).unwrap();
        if arena_moves { assert!(ga.anon_spans().is_empty(), "the file was read into RAM"); }
        let (n, got) = run(&ga, None);
        if arena_moves || cfg!(target_os = "linux") { assert_eq!(n, 6); }
        assert!(got == want, "--arena, arena_moves {arena_moves}: the logits differ from the mapped file's");
        for t in g.tensors.values() { assert!(g.bytes(t) == ga.bytes(&ga.tensors[&t.name]), "{}", t.name); }
    }
    drop(g);
    let _ = std::fs::remove_dir_all(&dir);
}
