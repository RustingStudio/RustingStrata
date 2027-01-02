//! `STRATA_MLOCK_EXPERTS=1` and `STRATA_DS_PIN=1` on GigaChat 4: the experts' pages are registered with the GPU while the
//! model lives and not after, and the output does not change. Gated by STRATA_GIGACHAT4_MODEL (path to a GigaChat 4 GGUF) and a GPU. Skips when unset.
use rusting_strata::{deepseek::{host_pins::is_registered, mat}, gguf::Gguf, gigachat4, tokenizer::Tokenizer};

/// Loads the model, reads a prompt longer than one chunk, decodes, and unloads. Returns the tokens.
fn run(path: &str, switch: Option<&str>) -> Vec<u32> {
    for k in ["STRATA_MLOCK_EXPERTS", "STRATA_DS_PIN"] { unsafe { std::env::set_var(k, if switch == Some(k) { "1" } else { "0" }) } }
    // VRAM left free for the desktop; closing the device clears it.
    let mb = std::env::var("STRATA_TEST_MARGIN_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(3000);
    mat::dev_set_margin_mb(&[mb]);
    let g = Gguf::open(std::path::Path::new(path)).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    // SAFETY: page-aligned ranges of the open file; only their addresses are used.
    let registered = || g.expert_ranges().iter().filter(|r| is_registered(unsafe { std::slice::from_raw_parts(r.1 as *const u8, 1) })).count();
    let mut m = gigachat4::forward::GigaChat4Model::new(&g).unwrap();
    let backend = mat::dev_info().expect("the test needs a GPU").0;
    // Vulkan registers no host memory, and CUDA only with the older variable.
    let pin = switch.is_some_and(|k| backend != "cuda" || k != "STRATA_MLOCK_EXPERTS");
    if backend != "vulkan" { assert_eq!(registered() > 0, pin, "registered expert ranges after the load"); }
    let text = "The history of the printing press began in Mainz. ".repeat(150);
    let ids = tok.encode(&text).unwrap();
    assert!(ids.len() > 1024, "the prompt must span two chunks");
    let l = m.prefill(&ids);
    let mut out = vec![];
    gigachat4::chat::greedy_run(&mut m, &mut None, l, &[], 32, |t| { out.push(t); true });
    assert!(mat::dev_info().unwrap().1 > 0, "no expert reached the card: the copies under test never ran");
    drop(m);
    // CUDA keeps file pages registered until the device closes.
    if backend != "cuda" { assert_eq!(registered(), 0, "the unloaded model left pages registered"); }
    mat::dev_free();
    out
}

#[test]
fn registered_pages_go_with_the_model() {
    let Ok(p) = std::env::var("STRATA_GIGACHAT4_MODEL") else { eprintln!("STRATA_GIGACHAT4_MODEL unset, skipping"); return };
    // Without this the CPU's share follows timing and two runs can differ after a near-tie.
    unsafe { std::env::set_var("STRATA_DS_CPU_SHARE", "0") };
    // The K/V room of the whole trained context would leave none for experts. 4 GB of weights is less than the model,
    // so the prompt streams experts from the file.
    rusting_strata::CTX.store(4096, std::sync::atomic::Ordering::Relaxed);
    unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", "4") };
    rusting_strata::deepseek::chat::gpu_defaults();
    let plain = run(&p, None);
    // Twice: the second load registers the pages of a file that was unloaded before.
    for k in ["STRATA_MLOCK_EXPERTS", "STRATA_DS_PIN"] { assert_eq!(run(&p, Some(k)), plain, "{k}"); }
}
