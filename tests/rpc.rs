//! `--rpc`: the first layers on an `rpc-worker` (here a thread on this machine, on the same GPU) give the same logits
//! as the same split over two local devices, and the same greedy tokens as one device.

mod common;

use rusting_strata::backend::Backend;
use rusting_strata::gguf::Gguf;
use rusting_strata::gpu_model::{rpc, split_ends, GpuModel};
use rusting_strata::model::Model;
use rusting_strata::{ops, tokenizer::Tokenizer};

const BONSAI: &str = "/mnt/ollama/models/bonsai/Ternary-Bonsai-2-2B-Q2_0.gguf";
const KV: &str = "f16/f16";
const MARGIN: usize = 512 << 20;

fn open(bk: &str) -> Option<Box<dyn Backend>> {
    Some(match bk { "cuda" => Box::new(rusting_strata::cuda::Gpu::new(0).ok()?), _ => Box::new(rusting_strata::vulkan::Vk::new(0).ok()?) })
}

/// A worker thread for `path` on backend `bk`, listening on a free local port; it runs until the test ends.
fn worker(path: std::path::PathBuf, bk: &'static str) -> String {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap().to_string();
    std::thread::spawn(move || {
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let opts = rpc::WorkerOpts { kv: KV.into(), llama_numerics: false, fixed_experts: false, vram_margin: MARGIN };
        rpc::serve_worker(&m, &|| open(bk).ok_or_else(|| anyhow::anyhow!("no {bk}")), &opts, l).unwrap();
    });
    addr
}

/// Connect to the worker at `addr` and load the layers `0..b` there, the rest on `gpu`.
fn load_rpc<'a>(m: &'a Model<'a>, g: &Gguf, addr: &str, gpu: Box<dyn Backend>, b: usize) -> GpuModel<'a> {
    let mut r = rpc::Remote::connect(addr).unwrap();
    let h = r.hello().unwrap();
    rpc::check_model(addr, &h, g.header_hash()).unwrap();
    assert_eq!(h.n_layer as usize, m.cfg.n_layer);
    let (nsnap, k) = r.load(0..b, 256, 4, 0, KV, false, true).unwrap();
    let mut gm = GpuModel::load_split_from(m, vec![gpu], 256, 4, &[MARGIN], None, 0, 1, None, b).unwrap();
    gm.set_rpc(vec![(r, nsnap, k)]);
    gm
}

#[test]
fn rpc_matches_local_split() {
    let _gpu = common::gpu_lock();
    let p = std::path::PathBuf::from(std::env::var("STRATA_RPC_MODEL").unwrap_or_else(|_| BONSAI.into()));
    if !p.exists() { eprintln!("SKIP: {} missing", p.display()); return; }
    let _mb = common::EnvVar::set(&_gpu, "STRATA_EXPERT_MB", "0");
    // Verify snapshots, as for n-gram drafts, so a rejected draft rolls back.
    let _snap = common::EnvVar::set(&_gpu, "STRATA_SPEC_SNAP", "1");
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is Paris, and the capital of Spain is").unwrap();
    let b = split_ends(&[1.0, 1.0], m.cfg.n_layer)[1];
    for bk in ["cuda", "vulkan"] {
        if std::env::var("STRATA_TEST_BACKENDS").is_ok_and(|s| !s.to_ascii_lowercase().contains(bk)) { continue; }
        let Some(one) = open(bk) else { eprintln!("SKIP: {bk}"); continue };
        let run = |gm: &mut GpuModel| -> Vec<Vec<f32>> {
            gm.adapt_every = 0;
            let n = ids.len().min(gm.tmax());
            let mut out: Vec<Vec<f32>> = ids.iter().map(|&t| gm.step(t).unwrap()).collect();
            gm.reset().unwrap();
            out.extend(gm.verify(&ids[..n]).unwrap());
            // A rejected draft: keep 2 of 4 verified tokens, then go on from there.
            let start = n;
            out.extend(gm.verify(&[11, 22, 33, 44]).unwrap());
            gm.rollback_tokens(start, 2, &[11, 22, 33, 44]).unwrap();
            out.push(gm.step(55).unwrap());
            gm.reset().unwrap();
            gm.short = 0;
            out.push(gm.prefill(&ids).unwrap());
            // prefill_cached: a fresh prompt with a system prefix, decode steps, then the same prompt again.
            gm.reset().unwrap();
            let h = ids.len() - 2;
            for _ in 0..2 {
                out.push(gm.prefill_cached(&ids, 3, h).unwrap().0);
                for t in [11u32, 22] { out.push(gm.step(t).unwrap()); }
            }
            out
        };
        let greedy = |gm: &mut GpuModel| -> Vec<u32> {
            gm.reset().unwrap();
            let mut l = gm.prefill(&ids).unwrap();
            (0..32).map(|_| { let t = ops::argmax(&l) as u32; l = gm.step(t).unwrap(); t }).collect()
        };
        let mut single = GpuModel::load(&m, one, 256, 4, MARGIN, 0).unwrap();
        let want_tokens = greedy(&mut single);
        drop(single);
        let mut local = GpuModel::load_split_auto(&m, vec![open(bk).unwrap(), open(bk).unwrap()], 256, 4, &[MARGIN; 2], Some(&[1.0, 1.0]), 0, 1, None).unwrap();
        let want = run(&mut local);
        drop(local);

        let addr = worker(p.clone(), bk);
        let mut gm = load_rpc(&m, &g, &addr, open(bk).unwrap(), b);
        let got = run(&mut gm);
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            let diff = g.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("{bk} row {i}: argmax {} vs {}, max |dlogit| {diff}", ops::argmax(g), ops::argmax(w));
            assert_eq!(g, w, "{bk} row {i}");
        }
        assert_eq!(greedy(&mut gm), want_tokens, "{bk}: greedy tokens");
        // A worker error keeps the session: one of a message without an answer comes back at the next STEP.
        let d = m.cfg.hc_n.max(1) * m.cfg.n_embd;
        gm.rpc[0].send(99, &[]).unwrap();
        let e = gm.rpc[0].step(gm.pos, 1, &mut vec![0.0; d]).unwrap_err().to_string();
        assert!(e.contains("unknown message 99"), "{e}");
        let e = gm.rpc[0].step(gm.pos + 5, 1, &mut vec![0.0; d]).unwrap_err().to_string();
        assert!(e.contains("out of step"), "{e}");
        assert_eq!(greedy(&mut gm), want_tokens, "{bk}: greedy tokens after worker errors");
        // Main's own layers failed after the worker ran a step: main runs the step again at its position.
        if !m.cfg.layers.contains(&rusting_strata::config::LayerKind::Delta) {
            gm.reset().unwrap();
            let mut l = gm.prefill(&ids).unwrap();
            let toks: Vec<u32> = (0..32).map(|i| {
                let t = ops::argmax(&l) as u32;
                if i == 3 { gm.rpc[0].step(gm.pos, 1, &mut vec![0.0; d]).unwrap(); }
                l = gm.step(t).unwrap();
                t
            }).collect();
            assert_eq!(toks, want_tokens, "{bk}: greedy tokens after a step main did not finish");
        }
        // The worker takes a new client after this one leaves.
        drop(gm);
        let mut gm = load_rpc(&m, &g, &addr, open(bk).unwrap(), b);
        assert_eq!(greedy(&mut gm), want_tokens, "{bk}: greedy tokens after a reconnect");
        drop(gm);

        // Another file: the worker's header hash tells them apart.
        let mut r = rpc::Remote::connect(&addr).unwrap();
        let h = r.hello().unwrap();
        let other = (g.header_hash().0, g.header_hash().1 ^ 1);
        let e = rpc::check_model(&addr, &h, other).unwrap_err().to_string();
        assert!(e.contains("different model file"), "{e}");
    }
}
