//! `STRATA_MLOCK_EXPERTS=1` and `STRATA_INK_PIN` on Inkling 2: the pooled experts' pages are registered with the GPU
//! while the model lives and not after, also when the K/V rows outgrow the pool and it is rebuilt, and the output does not change. Gated by
//! STRATA_INKLING2_MODEL (path to an Inkling 2 GGUF) and a GPU with an expert pool. Skips when unset.
use rusting_strata::{deepseek::{host_pins::is_registered, mat}, gguf::Gguf, inkling2::forward::Inkling2Model, ops::argmax, tokenizer::Tokenizer};

/// The pool leaves room at load for the prompt scratch and twice the K/V of 16384 rows. The first turn takes the scratch
/// and the second needs more rows than that, so the pool is rebuilt ("the expert pool was rebuilt" in the output).
const TURNS: [usize; 2] = [2048, 58000];

/// Loads the model, reads the prompt, decodes, and unloads. Returns the tokens.
fn run(path: &str, switch: Option<&str>) -> Vec<u32> {
    for k in ["STRATA_MLOCK_EXPERTS", "STRATA_INK_PIN"] { unsafe { if switch == Some(k) { std::env::set_var(k, "1") } else { std::env::remove_var(k) } } }
    // VRAM left free for the desktop; closing the device clears it.
    let mb = std::env::var("STRATA_TEST_MARGIN_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(3000);
    mat::dev_set_margin_mb(&[mb]);
    let g = Gguf::open(std::path::Path::new(path)).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    // A byte in the middle: CUDA leaves a tensor's edge pages out.
    let registered = || (0..).map_while(|il| g.tensors.get(&format!("blk.{il}.ffn_down_exps.weight")))
        .filter(|t| { let b = g.bytes(t); is_registered(&b[b.len() / 2..][..1]) }).count();
    let mut m = Inkling2Model::new_with_ctx(&g, 65536).unwrap();
    let backend = mat::dev_info().expect("the test needs a GPU").0;
    // Vulkan registers no host memory, and CUDA only with the older variable.
    let pin = switch.is_some_and(|k| backend != "cuda" || k != "STRATA_MLOCK_EXPERTS");
    if backend != "vulkan" { assert_eq!(registered() > 0, pin, "registered expert tensors after the load"); }
    let ids: Vec<u32> = tok.encode("The history of the printing press began in Mainz. ").unwrap().into_iter().cycle().take(TURNS[0] + TURNS[1]).collect();
    m.prefill(&ids[..TURNS[0]]);
    let mut l = m.prefill(&ids[TURNS[0]..]);
    let mut out = vec![];
    for _ in 0..32 {
        out.push(argmax(&l) as u32);
        l = m.step(*out.last().unwrap());
    }
    if backend != "vulkan" { assert_eq!(registered() > 0, pin, "registered expert tensors after the prompt"); }
    drop(m);
    // CUDA keeps file pages registered until the device closes.
    if backend != "cuda" { assert_eq!(registered(), 0, "the unloaded model left pages registered"); }
    mat::dev_free();
    out
}

#[test]
fn registered_pages_go_with_the_model() {
    let Ok(p) = std::env::var("STRATA_INKLING2_MODEL") else { eprintln!("STRATA_INKLING2_MODEL unset, skipping"); return };
    // The expert profile goes to a folder of the test's own, not over the user's.
    let cache = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("inkling2-pins");
    unsafe { std::env::set_var("XDG_CACHE_HOME", &cache) };
    rusting_strata::deepseek::chat::gpu_defaults();
    // Without a saved profile the pool moves experts between the GPU and the CPU as it runs, and they round
    // differently. This run saves one, and the runs compared below keep its placement.
    run(&p, None);
    let plain = run(&p, None);
    for k in ["STRATA_MLOCK_EXPERTS", "STRATA_INK_PIN"] { assert_eq!(run(&p, Some(k)), plain, "{k}"); }
}
