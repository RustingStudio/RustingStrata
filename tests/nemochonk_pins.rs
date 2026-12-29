//! `STRATA_MLOCK_EXPERTS=1` on NemoChonk: the experts' pages are registered with the GPU while the model lives and not
//! after, and the logits do not change. Gated by STRATA_NEMOCHONK_GGUF (path to a NemoChonk GGUF) and a GPU
//! (`STRATA_DS_GPU=1`). Skips when unset.
use rusting_strata::{deepseek::{host_pins::is_registered, mat}, gguf::Gguf, nemochonk::forward::NemoModel, ops::argmax, tokenizer::Tokenizer};

/// Loads the model, reads a prompt and unloads. Returns the top token.
fn run(path: &str, pin: bool) -> usize {
    unsafe { std::env::set_var("STRATA_MLOCK_EXPERTS", if pin { "1" } else { "0" }) };
    let mb = std::env::var("STRATA_TEST_MARGIN_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(3000);
    mat::dev_set_margin_mb(&[mb]);
    let g = Gguf::open(std::path::Path::new(path)).unwrap();
    let ids = Tokenizer::from_gguf(&g).unwrap().encode_special("The capital of Germany is", true).unwrap();
    // SAFETY: page-aligned ranges of the open file; only their addresses are used.
    let registered = || g.expert_ranges().iter().filter(|r| is_registered(unsafe { std::slice::from_raw_parts(r.1 as *const u8, 1) })).count();
    let mut m = NemoModel::new(&g).unwrap();
    let backend = mat::dev_info().expect("the test needs a GPU").0;
    // Vulkan registers no host memory.
    if backend != "vulkan" { assert_eq!(registered() > 0, pin, "registered expert ranges after the load"); }
    let top = argmax(&m.prefill(&ids).unwrap());
    drop(m);
    // CUDA keeps file pages registered until the device closes.
    if backend != "cuda" { assert_eq!(registered(), 0, "the unloaded model left pages registered"); }
    mat::dev_free();
    top
}

#[test]
fn registered_pages_go_with_the_model() {
    let Ok(p) = std::env::var("STRATA_NEMOCHONK_GGUF") else { eprintln!("STRATA_NEMOCHONK_GGUF unset, skipping"); return };
    let plain = run(&p, false);
    // Twice: the second load registers the pages of a file that was unloaded before.
    for _ in 0..2 { assert_eq!(run(&p, true), plain); }
}
