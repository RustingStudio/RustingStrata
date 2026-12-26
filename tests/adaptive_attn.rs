//! Adaptive prefill-attention slice sizing (`STRATA_VK_ATTN_ADAPTIVE=1`) against the fixed budgets: the
//! probe dispatch and the rate-sized slices must not change a single output bit, at any shape or depth.

mod common;

use rusting_strata::backend::Backend;

fn xs(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect()
}

/// Elements whose bits differ.
fn ndiff(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

/// One device, both arms: the gate and the budget are read per call, so `EnvVar` switches the sizing
/// between runs. The fixed arm runs first on the fresh device; the probed arm is the shape's first
/// adaptive call (it probes and records), the cached arm the shape's second (the recorded rate sizes it,
/// no second probe). The deep case is a second shape, so it probes on its own, and where the card is
/// slow enough its adaptive slices split too — both arms must agree bit for bit either way.
#[test]
fn adaptive_probe_matches_fixed_budget() {
    let vk = match common::vk_new() {
        Ok(g) => g,
        Err(e) if format!("{e}") == "Vulkan init" => { eprintln!("SKIP: vulkan: {e:#}"); return; }
        Err(e) => panic!("{e:#}"),
    };
    // The typed helpers (`zeros`, `put`, `get`) live on `dyn Backend`, not on the concrete type.
    let gpu: &dyn Backend = &vk;
    // An inherited pin would win over the adaptive sizing and skip the probe.
    unsafe { std::env::remove_var("STRATA_VK_ATTN_BUDGET") };
    let lock = common::gpu_lock();
    // (pos0, t, nh, nkv, hd)
    for (pos0, t, nh, nkv, hd) in [(5, 100, 4, 2, 64), (200000, 2048, 8, 2, 64)] {
        let n = (pos0 + t) * nkv * hd;
        let (kf, vf) = (xs(n), xs(n + 5)[5..].to_vec());
        let (skf, svf) = (common::up(gpu, &kf), common::up(gpu, &vf));
        let (dk, dv) = (gpu.zeros::<u16>(n).unwrap(), gpu.zeros::<u16>(n).unwrap());
        let zero_step = common::up(gpu, &[0i32]);
        gpu.kv_store(skf.addr(), svf.addr(), dk.addr(), dv.addr(), nkv * hd, pos0 + t, zero_step.addr(), hd).unwrap();
        let q: Vec<f32> = xs(t * nh * hd + 3)[3..].iter().map(|v| 4.0 * v).collect();
        let dq = common::up(gpu, &q);
        let step = common::up(gpu, &[pos0 as i32]);
        let dout = gpu.zeros::<f32>(t * nh * hd).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        let run = |arm: &str| {
            let _env = common::EnvVar::set(&lock, "STRATA_VK_ATTN_ADAPTIVE", arm);
            gpu.attn_prefill(dq.addr(), dk.addr(), dv.addr(), 0, dout.addr(), step.addr(), t, nh, nkv, hd, scale).unwrap();
            common::down::<f32>(gpu, &dout)
        };
        let fixed = run("0");
        let probed = run("1");
        let cached = run("1");
        assert_eq!(ndiff(&probed, &fixed), 0, "adaptive output differs from fixed at pos {pos0} t {t} nh {nh}");
        assert_eq!(ndiff(&cached, &fixed), 0, "cached-rate output differs from fixed at pos {pos0} t {t} nh {nh}");
    }
}
