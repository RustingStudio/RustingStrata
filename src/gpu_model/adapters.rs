//! LoRA adapters on the dense matrices of a `GpuModel`, added at run time (`GpuTensor::adapter`): the matrices keep their quantization.
use super::*;
use crate::backend::{Adapter, Factors};
use std::cell::RefCell;
use std::sync::Arc;

/// The adapters of the matrices a part of the model loads (`Model::load_for_gpu`), by the address of their weights.
#[derive(Default)]
pub(super) struct Adapters { on: HashMap<usize, (String, Arc<Adapter>)>, used: RefCell<std::collections::HashSet<usize>> }

fn block(name: &str) -> Option<usize> { name.strip_prefix("blk.")?.split('.').next()?.parse().ok() }

impl Adapters {
    /// The adapters of the blocks `range`, and in the `last` part those of the output head and the draft blocks behind the model's. Also
    /// makes the room their steps take in prompt chunks of `rows` tokens, before the experts take what VRAM is left.
    pub(super) fn upload(m: &Model, gpu: &dyn Backend, range: std::ops::Range<usize>, last: bool, rows: usize) -> anyhow::Result<Adapters> {
        if !m.adapters_beside() { return Ok(Adapters::default()); }
        let c = &m.cfg;
        let layers: Vec<usize> = range.map(|il| c.phys_layer.get(il).copied().unwrap_or(il)).collect();
        let here = |name: &str| block(name).map_or(last, |il| layers.contains(&il) || last && il >= c.n_layer);
        let list: Vec<_> = m.run_time_factors()?.into_iter().filter(|f| here(&f.name)).collect();
        if list.is_empty() { return Ok(Adapters::default()); }
        let (on, bytes) = Adapter::upload(gpu, &list.iter().map(|f| (f.rows, f.cols, &*f.factors)).collect::<Vec<_>>())?;
        let steps = gpu.adapter_steps().unwrap();
        // The products of one block at most meet in a group.
        let meet = Factors::meet(list.chunk_by(|a, b| block(&a.name) == block(&b.name)).map(|l| l.iter().map(|f| &*f.factors).collect()));
        let up = list.iter().filter(|f| f.name.ends_with(".ffn_up.weight") || f.name.ends_with(".ffn_up_shexp.weight")).map(|f| f.rows).max().unwrap_or(0);
        let room = steps.reserve(gpu, &meet)? + if up > 0 { steps.reserve_swiglu(gpu, up * rows.max(TMAX))? } else { 0 };
        crate::say!("lora: {} matrices take their deltas at run time, {} MB of VRAM", list.len(), (bytes + room) >> 20);
        Ok(Adapters { on: list.into_iter().zip(on).map(|(f, a)| (f.at, (f.name, a))).collect(), used: Default::default() })
    }

    /// `gt`, the copy of `t` on the device, with the adapter of `t`.
    pub(super) fn beside(&self, t: &crate::weights::Tensor, gt: GpuTensor) -> anyhow::Result<GpuTensor> {
        let at = t.data.as_ptr() as usize;
        let Some((name, a)) = self.on.get(&at) else { return Ok(gt) };
        ensure!(a.fits(gt.rows, gt.cols), "lora: {name} is not the {} x {} matrix the model multiplies with", gt.rows, gt.cols);
        self.used.borrow_mut().insert(at);
        Ok(gt.with_adapter(Some(a.clone())))
    }

    /// An adapter no matrix took would be left out in silence. The draft blocks (from `n_layer` on) load only when they are used.
    pub(super) fn all_used(&self, n_layer: usize) -> anyhow::Result<()> {
        let used = self.used.borrow();
        match self.on.iter().find(|(at, (name, _))| !used.contains(at) && block(name).is_none_or(|il| il < n_layer)) {
            Some((_, (name, _))) => anyhow::bail!("lora: the model multiplies with no matrix {name} on the GPU"),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::testutil_lora::{dense_targets, make_hybrid, write_lora};

    fn far(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) }

    /// The logits of single tokens, of a prompt in chunks and of a token after it.
    fn run(m: &Model, gpu: &Gpus) -> Vec<Vec<f32>> {
        let mut gm = GpuModel::load(m, gpu.open(), 128, 64, 512 << 20, 0).unwrap();
        assert!(gm.pf.is_some(), "no chunked prefill");
        gm.adapt_every = 0;
        gm.short = 0;  // prompt chunks, however short
        let toks: Vec<u32> = (0..90).map(|i| (i * 5 + i / 7) % 64).collect();
        let mut out: Vec<Vec<f32>> = toks[..5].iter().map(|&t| gm.step(t).unwrap()).collect();
        gm.reset().unwrap();
        out.push(gm.prefill(&toks).unwrap());
        out.push(gm.step(3).unwrap());
        // A shared Vulkan device keeps its graphs by key: the next model has the same keys.
        gpu.1.graph_clear().unwrap();
        out
    }

    /// A backend for many models in turn: one device where the backend shares it, as a driver opens only so many.
    struct Gpus(&'static str, Box<dyn Backend>);
    impl Gpus {
        fn one(b: &'static str) -> Option<Gpus> { crate::backend::open(Some(b), 0).map(|g| Gpus(b, g)).map_err(|e| eprintln!("SKIP: {b}: {e:#}")).ok() }
        fn all() -> Vec<Gpus> { ["vulkan", "hip", "cuda"].into_iter().filter_map(Gpus::one).collect() }
        fn open(&self) -> Box<dyn Backend> { self.1.share().unwrap_or_else(|_| crate::backend::open(Some(self.0), 0).unwrap()) }
    }

    /// An adapter on each kind of dense matrix of a small Q8_0 model in turn, with DeltaNet, attention, a shared expert, and with and without
    /// hyper-connections: the logits move, and as they do with the adapter baked into the weights. All other matrices are F32 copies, because a
    /// quantized one behind the adapter rounds its x to 8 bits, and another rounding of the least change before it then moves the logits by
    /// several percent of an adapter's effect. With an F32 copy of the matrix itself the step is the only difference left; beside
    /// the quantized one there is the rounding of its own x too, and the test measures that without an adapter.
    #[test]
    fn each_adapter_matches_its_baked_one() {
        let dir = std::env::temp_dir().join(format!("strata_gpu_adapters_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, lora) = (dir.join("m.gguf"), dir.join("a.gguf"));
        let gpus = Gpus::all();
        let mut bad = vec![];
        for hc in [false, true] {
            make_hybrid(&path, hc, true, &HashMap::new());
            let g = Gguf::open(&path).unwrap();
            let mut plain = Model::load_for_gpu(&g, None, &[]).unwrap();
            plain.on_f32(|_| false);
            let base: Vec<_> = gpus.iter().map(|gpu| run(&plain, gpu)).collect();
            // By kind, in the last block that has it: `blk.N.` cut off.
            let kinds: std::collections::BTreeMap<String, String> = dense_targets(&g).into_iter().map(|n| (n.trim_start_matches("blk.").trim_start_matches(|c: char| c.is_ascii_digit()).to_string(), n)).collect();
            for name in kinds.into_values() {
                write_lora(&lora, &g, std::slice::from_ref(&name), 3, 0.5);
                let load = |s: f32| Model::load_for_gpu(&g, None, &[(lora.to_str().unwrap().to_string(), s)]).unwrap();
                let (mut rounded, mut quantized, mut step, mut baked) = (load(0.0), load(1.0), load(1.0), Model::load_with_lora(&g, &[(lora.to_str().unwrap().to_string(), 1.0)]).unwrap());
                assert!(rounded.w.lora_baked.is_empty() && rounded.run_time_names().is_empty(), "strength 0 is no adapter");
                let on = quantized.run_time_names();
                // Few rows are cheaper as an F32 copy than their factors, and the hyper-connections have no run-time step.
                let few = ["ssm_beta_alpha", "ssm_ba", "ffn_gate_inp", "hc_"].iter().any(|s| name.contains(s));
                assert_eq!((on.is_empty(), quantized.w.lora_baked.is_empty()), (few, !few), "{name}");
                for m in [&mut rounded, &mut quantized] { m.on_f32(|n| on.iter().any(|o| o == n)); }
                for m in [&mut step, &mut baked] { m.on_f32(|_| false); }
                for (gpu, base) in gpus.iter().zip(&base) {
                    let (want, step, quantized, rounded) = (run(&baked, gpu), run(&step, gpu), run(&quantized, gpu), run(&rounded, gpu));
                    for (i, want) in want.iter().enumerate() {
                        let (moved, off, off_q, noise) = (far(want, &base[i]), far(&step[i], want), far(&quantized[i], want), far(&rounded[i], &base[i]));
                        eprintln!("LORA {} hc {hc} {name} step {i}: moves {moved:.1e}; of that off {:.5} beside F32, {:.4} beside Q8_0, whose rounding alone is {:.4}", gpu.0, off / moved, off_q / moved, noise / moved);
                        // One key takes the whole attention whatever k is. The prompt GEMMs multiply in f16: 5e-4 of logits about 1.
                        let still = i == 0 && name.contains("attn_k.");
                        if (moved < 6e-4) != still || off > 0.01 * moved + 5e-4 || off_q > 3.0 * noise + 0.01 * moved + 5e-4 { bad.push(format!("{}, hc {hc}, {name}, step {i}: moves {moved:.1e}, off {off:.1e} and {off_q:.1e}, noise {noise:.1e}", gpu.0)); }
                    }
                }
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An adapter on `output.weight` alone moves the logits by what one application of it to the file's weights does on the CPU, neither twice
    /// nor not at all: at run time on the CPU (`output.weight` is never baked there), and on every backend both beside the matrix and on the
    /// way a backend without `adapter_steps` takes (Metal: `output_lora`, or an F32 copy where `lora_rows` is missing too).
    #[test]
    fn an_adapter_on_the_output_matrix_applies_once() {
        let dir = std::env::temp_dir().join(format!("strata_output_adapter_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, changed, lora) = (dir.join("m.gguf"), dir.join("changed.gguf"), dir.join("a.gguf"));
        let toks: Vec<u32> = (0..90).map(|i| (i * 5 + i / 7) % 64).collect();
        // As `run`: five single tokens, then a prompt and a token after it.
        let cpu = |m: &Model| -> Vec<Vec<f32>> {
            let mut st = crate::model::State::new(&m.cfg);
            let mut out: Vec<Vec<f32>> = toks[..5].iter().map(|&t| m.step(&mut st, t)).collect();
            let mut st = crate::model::State::new(&m.cfg);
            out.push(toks.iter().map(|&t| m.step(&mut st, t)).last().unwrap());
            out.push(m.step(&mut st, 3));
            out
        };
        let mut gpus = Gpus::all();
        gpus.extend(Gpus::one("metal"));
        let mut bad = vec![];
        for q8 in [false, true] {
            make_hybrid(&path, false, q8, &HashMap::new());
            let g = Gguf::open(&path).unwrap();
            let add = write_lora(&lora, &g, &["output.weight".to_string()], 3, 0.5);
            make_hybrid(&changed, false, q8, &add);
            let gc = Gguf::open(&changed).unwrap();
            let spec = [(lora.to_str().unwrap().to_string(), 1.0)];
            let plain = Model::load(&g).unwrap();
            let (base, once) = (cpu(&plain), cpu(&Model::load(&gc).unwrap()));
            // The matrix behind it all changes nothing before it, so the change of the logits is B (A h) alone. Beside a Q8_0 matrix the F32
            // copy also takes away the rounding of h (twice or not at all would be off by 1).
            let mut check = |how: &str, got: &[Vec<f32>], base_here: &[Vec<f32>]| for i in 0..once.len() {
                let want: Vec<f32> = once[i].iter().zip(&base[i]).map(|(a, b)| a - b).collect();
                let d: Vec<f32> = got[i].iter().zip(&base_here[i]).map(|(a, b)| a - b).collect();
                let (moved, off) = (want.iter().fold(0f32, |m, v| m.max(v.abs())), far(&d, &want));
                eprintln!("OUTPUT {how}, q8 {q8}, step {i}: moves {moved:.2e}, off {:.4} of it", off / moved);
                if !(moved > 0.05 && off < if q8 { 0.3 } else { 0.01 } * moved) { bad.push(format!("{how}, q8 {q8}, step {i}: moves {moved:.2e}, off {off:.2e}")); }
            };
            for fast in [false, true] {
                let m = Model::load_with_matvec(&g, None, &spec, fast).unwrap();
                assert!(m.w.lora_baked.is_empty() && m.run_time_names() == ["output.weight"], "fast {fast}");
                check(&format!("cpu, fast {fast}"), &cpu(&m), &cpu(&Model::load_with_matvec(&g, None, &[], fast).unwrap()));
            }
            for gpu in &gpus {
                let base_here = run(&plain, gpu);
                for beside in [true, false] {
                    if beside && !crate::backend::adds_adapters(Some(gpu.0)) { continue; }
                    let m = if beside { Model::load_for_gpu(&g, None, &spec) } else { Model::load_with_lora(&g, &spec) }.unwrap();
                    let gm = GpuModel::load(&m, gpu.open(), 128, 64, 512 << 20, 0).unwrap();
                    let (on, rows) = (gm.output.as_ref().unwrap(), gm.output_lora.len());
                    assert_eq!((on.adapter.is_some(), rows), (beside, (!beside && gpu.1.has_lora_rows()) as usize), "{}: one way only", gpu.0);
                    drop(gm);
                    check(&format!("{}, {}", gpu.0, if beside { "beside" } else { "fallback" }), &run(&m, gpu), &base_here);
                }
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The same as `each_adapter_matches_its_baked_one` on a real file (`STRATA_QWEN4` or `STRATA_MODEL`), for each kind of dense matrix in the last block that has it. Its other
    /// matrices stay quantized, so the yardstick is what the baked adapter does at 0.999 and 1.001 of its strength. A process a backend, with the same
    /// experts on the GPU in every run: the CPU rounds its experts another way.
    #[test]
    #[ignore = "fills the VRAM with a real file: run it alone, with STRATA_QWEN4 or STRATA_MODEL"]
    fn each_kind_of_a_real_file_matches_its_baked_one() {
        let Some(path) = ["STRATA_QWEN4", "STRATA_MODEL"].iter().filter_map(std::env::var_os).map(std::path::PathBuf::from).find(|p| p.exists()) else { return eprintln!("SKIP: no model") };
        let all = ["vulkan", "hip", "cuda"];
        let Some(bk) = std::env::var("STRATA_TEST_KINDS").ok().and_then(|b| all.into_iter().find(|a| *a == b)) else {
            let bad: Vec<_> = all.into_iter().filter(|bk| Gpus::one(bk).is_some()).filter(|bk| {
                !std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "gpu_model::adapters::tests::each_kind_of_a_real_file_matches_its_baked_one", "--nocapture", "--ignored"])
                    .env("STRATA_TEST_KINDS", bk).env("STRATA_FIXED_EXPERTS", "1").env("STRATA_EXPERT_MB", "1024").status().unwrap().success()
            }).collect();
            return assert!(bad.is_empty(), "failed: {bad:?}");
        };
        let g = Gguf::open(&path).unwrap();
        let mut last = std::collections::BTreeMap::<String, (usize, String)>::new();
        let n_layer = Model::load(&g).unwrap().cfg.n_layer;
        // The indexer selects nothing in so short a context.
        for name in dense_targets(&g) {
            let (il, kind) = name.strip_prefix("blk.").and_then(|n| n.split_once('.')).map_or((0, &*name), |(il, k)| (il.parse().unwrap(), k));
            if il < n_layer && !["ple", "per_layer", "nextn", "indexer"].iter().any(|s| kind.contains(s)) && last.get(kind).is_none_or(|l| l.0 <= il) { last.insert(kind.to_string(), (il, name.clone())); }
        }
        let lora = std::env::temp_dir().join(format!("strata_kinds_{}.gguf", std::process::id()));
        let toks: Vec<u32> = (0..70u32).map(|i| (i * 7919 + 13) % 50000).collect();
        let (gpu, mut bad) = (Gpus::one(bk).unwrap(), vec![]);
        let run = |m: &Model| -> [Vec<f32>; 2] {
            let mut gm = GpuModel::load(m, gpu.open(), 512, 128, 1536 << 20, 0).unwrap();
            gm.adapt_every = 0;
            let mut dec = vec![];
            for &t in &toks[..12] { dec = gm.step(t).unwrap(); }
            gm.reset().unwrap();
            let out = [dec, gm.prefill(&toks).unwrap()];
            gpu.1.graph_clear().unwrap();
            out
        };
        let dist = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt();
        let base = run(&Model::load_for_gpu(&g, None, &[]).unwrap());
        for (kind, (_, name)) in &last {
            write_lora(&lora, &g, std::slice::from_ref(name), 7, 0.5);
            let load = |s: f32| Model::load_for_gpu(&g, None, &[(lora.to_str().unwrap().to_string(), s)]).unwrap();
            let bake = |s: f32| run(&Model::load_with_lora(&g, &[(lora.to_str().unwrap().to_string(), s)]).unwrap());
            let on = load(1.0);
            let beside = on.run_time_names();
            let (want, more, less, got) = (bake(1.0), bake(1.001), bake(0.999), run(&on));
            // The other dense matrices of the block and those behind the last one as F32 too: a quantized one rounds its x to 8 bits, which hides
            // how close the step is.
            let block = name.strip_prefix("blk.").and_then(|n| n.split_once('.')).map(|(il, _)| format!("blk.{il}."));
            let near = |n: &str| beside.iter().any(|o| o == n) || block.as_ref().is_some_and(|b| n.starts_with(b) || n.starts_with("output")) && !n.contains("_exps");
            let (step, exact, plain) = if beside.is_empty() { (got.clone(), want.clone(), base.clone()) } else {
                let (mut a, mut b, mut c) = (on, load(0.0), Model::load_with_lora(&g, &[(lora.to_str().unwrap().to_string(), 1.0)]).unwrap());
                for m in [&mut a, &mut c] { m.on_f32(|n| !near(n)); }
                b.on_f32(|n| !beside.iter().any(|o| o == n));
                (run(&a), run(&c), run(&b))
            };
            for (i, what) in ["decode", "prefill"].iter().enumerate() {
                let (moved, least) = (dist(&want[i], &base[i]), dist(&more[i], &want[i]).max(dist(&less[i], &want[i])));
                let (off, off_q, noise) = (dist(&step[i], &exact[i]), dist(&got[i], &want[i]), dist(&plain[i], &base[i]));
                eprintln!("KIND {bk} {kind} {what} ({}): moves {moved:.1}; off {off:.2} beside F32, 0.1% of the strength {least:.2}; off {off_q:.2} beside the quantized, whose rounding alone is {noise:.2}",
                    if beside.is_empty() { "baked" } else { "run time" });
                if !(moved > 0.0 && off <= 3.0 * least + 0.02 * moved && off_q <= 3.0 * noise.max(least) + 0.02 * moved) { bad.push(format!("{bk} {kind} {what}: moves {moved:.2}, off {off:.2} and {off_q:.2}, least {least:.2}, noise {noise:.2}")); }
            }
        }
        std::fs::remove_file(&lora).ok();
        assert!(bad.is_empty(), "{bad:#?}");
    }
}
