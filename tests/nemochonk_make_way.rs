//! NemoChonk gives up a part of the expert cache for the image encoder and takes it back (`make_way`, `take_back`), on a small
//! synthetic model: afterwards the same experts are on the card, and the model goes on as before. `NEMO_TEST_BACKEND` picks the
//! backend (default: vulkan); on Vulkan the cache is one arena that lends its end, elsewhere a buffer a matrix.
//! Its own test binary: it opens the process-wide GPU path through the environment.
use rusting_strata::gguf::Gguf;
use rusting_strata::nemochonk::forward::NemoModel;
#[path = "common/nemo_tiny.rs"]
mod nemo_tiny;
use nemo_tiny::{VOCAB, build};

#[test]
fn the_experts_come_back() {
    let backend = std::env::var("NEMO_TEST_BACKEND").unwrap_or("vulkan".into());
    if let Err(e) = rusting_strata::backend::open(Some(&backend), 0) { return eprintln!("SKIP: {backend}: {e:#}") }
    let path = std::env::temp_dir().join(format!("strata_nemochonk_way_{}.gguf", std::process::id()));
    build(&path);
    let g = Gguf::open(&path).unwrap();
    let (exps, all) = g.tensors.values().fold((0, 0), |(e, a), t| { let n = g.bytes(t).len(); (if t.name.contains("_exps") { e + n } else { e }, a + n) });
    // SAFETY: the only test of this binary; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", &backend);
        // Room for all of them, and for the blocks HIP cuts its buffers from.
        std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", all as f64 / 1e9 + 0.5));
        std::env::set_var("STRATA_NEMO_NOADMIT", "1");
        // HIP keeps experts on the card in fast mode only.
        std::env::set_var("STRATA_NEMO_FAST", "1");
    }
    let prompt: Vec<u32> = (0..300u32).map(|i| (i * i + 7 * i) % VOCAB as u32).collect();
    let run = |lend: bool| -> Vec<f32> {
        let mut m = NemoModel::new(&g).unwrap();
        m.prefill(&prompt).unwrap();
        let mut out = vec![];
        for t in 0..12u32 {
            if lend && t % 4 == 1 {
                let before = m.experts_on_card();
                assert!(before.len() > 4, "{} expert matrices on the card", before.len());
                // More than what the cache leaves free, so some have to go.
                m.give_up(exps / 2 + (500 << 20));
                let less = m.experts_on_card();
                eprintln!("{backend}: {} of {} expert matrices stay", less.len(), before.len());
                assert!(less.len() < before.len(), "nobody left");
                m.take_back();
                assert_eq!(m.experts_on_card(), before, "round {t}: the same experts are back");
            }
            out.extend(m.step(t * 5 % VOCAB as u32).unwrap());
        }
        drop(m);
        rusting_strata::deepseek::mat::dev_free();
        out
    };
    let (want, got) = (run(false), run(true));
    let (e, s) = got.iter().zip(&want).fold((0f64, 0f64), |(e, s), (a, b)| (e + ((a - b) as f64).powi(2), s + (*b as f64).powi(2)));
    assert!((e / s).sqrt() < 1e-5, "{backend}: the logits differ by {:.1e}", (e / s).sqrt());
    let _ = std::fs::remove_file(&path);
}
