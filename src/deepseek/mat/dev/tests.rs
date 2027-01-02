//! Tests of the GPU offload in `mat::dev`, with the stub backends and fixtures they share.

use super::*;

#[test]
fn chunks_shrink_to_the_budget_left() {
    let mib = 1 << 20;
    assert_eq!(chunk_size(1 << 30, mib), Some(CHUNK));
    assert_eq!(chunk_size(9 * mib, mib), Some(8 * mib));
    assert_eq!(chunk_size(3 * mib, 2 * mib + 1), None);
    assert_eq!(chunk_size(mib, 1000), None);
    // An expert over a chunk takes a chunk of its own, as the plain path would allocate it.
    assert_eq!(chunk_size(1 << 30, 70 * mib), Some(70 * mib));
    assert_eq!(chunk_size(1 << 30, 70 * mib + 1), Some(72 * mib));
    assert_eq!(chunk_size(71 * mib, 70 * mib), Some(70 * mib));
    assert_eq!(chunk_size(69 * mib, 70 * mib), None);
}
#[test]
fn deepseek_experts_follow_shared_weights_within_cache_shares() {
    let local = [Some(0), Some(0), Some(1), Some(1)];
    assert_eq!(expert_cards(&local, &[8, 8]), [0, 0, 1, 1]);
    assert_eq!(expert_cards(&local, &[4, 12]), [0, 1, 1, 1]);
    assert_eq!(expert_cards(&local, &[0, 8]), [1; 4]);
    assert_eq!(expert_cards(&[None, Some(1), Some(0)], &[4, 4, 4]), [2, 1, 0]);
    assert!(expert_cards(&local, &[0, 0]).is_empty());
}
#[test]
fn deepseek_staging_follows_the_resident_gpu() {
    let secondary = Some(1 << SHIFT);
    let stage = Some(STAGED);
    assert_eq!(batch_card(false, [stage, secondary].into_iter()), None);
    assert_eq!(batch_card(true, [stage, secondary, stage].into_iter()), Some(1));
    assert_eq!(batch_card(true, [stage, stage].into_iter()), Some(0));
    assert_eq!(batch_card(true, [secondary, Some(0)].into_iter()), None);
    assert_eq!(batch_card(true, [secondary, None].into_iter()), None);
}
#[test]
fn deepseek_large_prefill_preserves_live_slots_and_lru_order() {
    let mut slots: Vec<_> = (0..512).map(|i| (i, i as usize, (i * 13 % 512) as u64, 1.0)).collect();
    let mut index = Victims::default();
    for now in 513u64..1100 {
        let cutoff = (now - 96).min(512);
        let shape = (now % 2) as u32;
        let matches = |id: u32, key: usize| id % 2 == shape && key % 7 != 0;
        let expected = slots.iter().enumerate().filter(|(_, s)| s.2 <= cutoff && matches(s.0, s.1))
            .min_by_key(|(_, s)| s.2).map(|(i, _)| i);
        let got = index.oldest((shape, 64, 128), &slots, cutoff, matches);
        assert_eq!(got, expected);
        if let Some(i) = got { slots[i].2 = now; }
        slots[now as usize % 512].2 = now;
    }
}
#[test]
fn scattered_expert_addresses() {
    let ptrs = [0x2_0000_0100, 0x100, 0x200];
    let (base, stride, ids) = expert_offsets(&ptrs).unwrap();
    for (ptr, id) in ptrs.into_iter().zip(ids) { assert_eq!(ptr, base + id as u64 * stride as u64); }
    assert_eq!(expert_offsets(&[42]), Some((42, 1, vec![0])));
    assert!(expert_offsets(&[0, 1, 1 << 32]).is_none());
}
#[test]
fn layers_spread_over_the_gpus_by_promised_share() {
    let gb = 1usize << 30;
    assert_eq!(least_promised(&[0, 0], &[40 * gb, 40 * gb]), Some(0));
    assert_eq!(least_promised(&[gb, 0], &[40 * gb, 40 * gb]), Some(1));
    // The bigger budget takes the next layer at the same bytes promised.
    assert_eq!(least_promised(&[gb, gb], &[10 * gb, 40 * gb]), Some(1));
    assert_eq!(least_promised(&[], &[]), None);
    // Placing 8 equal layers on two equal budgets alternates, 4 each.
    let mut p = [0usize; 2];
    for _ in 0..8 { let d = least_promised(&p, &[40 * gb, 40 * gb]).unwrap(); p[d] += gb; }
    assert_eq!(p, [4 * gb, 4 * gb]);
}
#[test]
fn admit_victims_stay_on_one_gpu() {
    let slots = [(0, 0, 5.0), (1, 1, 1.0), (2, 0, 2.0)];
    assert_eq!(coldest(slots.into_iter(), None, 2.0, |_| true), None);
    assert_eq!(coldest(slots.into_iter(), None, 4.0, |p| p != 1), Some((2, 0, 2.0)));
    assert_eq!(coldest(slots.into_iter(), None, 10.0, |_| true), Some((1, 1, 1.0)));
    assert_eq!(coldest(slots.into_iter(), Some(0), 10.0, |_| true), Some((2, 0, 2.0)));
    assert_eq!(coldest(slots.into_iter(), Some(3), 10.0, |_| true), None);
}
#[test]
fn gpu_fraction_takes_one_value_or_a_pair() {
    let gb = |n: usize| n << 30;
    assert_eq!([gpu_fraction("", gb(4)), gpu_fraction("0.9", gb(4)), gpu_fraction("x", gb(4))], [0.8, 0.9, 0.8]);
    assert_eq!([gpu_fraction("0.6,0.9", gb(4)), gpu_fraction("0.6, 0.9", gb(11))], [0.6, 0.9]);
}
#[test]
fn plain_first_reserves_the_state() {
    let budget = 1 << 30;
    assert!(plain_first_fits(0, 100, budget, 100 + STATE_RESERVE));
    assert!(!plain_first_fits(0, 100, budget, 100 + STATE_RESERVE - 1)); // free VRAM too low
    assert!(!plain_first_fits(budget, 100, budget, 1 << 40));            // budget full
}
#[test]
fn plain_first_env_zero_is_off() {
    assert!(!plain_first_enabled_from(None));
    assert!(!plain_first_enabled_from(Some("0")));
    assert!(plain_first_enabled_from(Some("1")));
}
/// `--vram-margin` caps each part's weight budget at `free - margin`; without one the fraction's budget stands
/// (the other model families keep theirs). An architecture's reserve comes off first, so the buffers allocated
/// after the budget keep their room too.
#[test]
fn budget_leaves_the_vram_margin_free() {
    let mib = 1 << 20;
    // The fraction's budget when it already leaves the margin free.
    assert_eq!(capped_budget(6 << 30, 8 << 30, 512 * mib, 0), 6 << 30);
    // Capped by the margin: free less 512 MB, as `--vram-margin 512` should.
    assert_eq!(capped_budget(8 << 30, 8 << 30, 512 * mib, 0), (8 << 30) - 512 * mib);
    // No margin given: the budget stands.
    assert_eq!(capped_budget(8 << 30, 8 << 30, 0, 0), 8 << 30);
    // A card with less free VRAM than the margin: no weight budget rather than a negative one.
    assert_eq!(capped_budget(1 << 30, 256 * mib, 512 * mib, 0), 0);
    // The reserve comes off on top of the margin, whether the fraction's budget or the cap binds.
    assert_eq!(capped_budget(5 << 30, 8 << 30, 512 * mib, 1 << 30), 5 << 30);
    assert_eq!(capped_budget(8 << 30, 8 << 30, 512 * mib, 1 << 30), (8 << 30) - 512 * mib - (1 << 30));
    assert_eq!(capped_budget(8 << 30, 8 << 30, 0, 1 << 30), 7 << 30);
    // A reserve and margin larger than free VRAM: no weight budget, not a wrapped one.
    assert_eq!(capped_budget(8 << 30, 1 << 30, 512 * mib, 1 << 30), 0);
}
/// Gemma 4, Kolibri and Raon have a measured reserve that grows with `--ctx` and the chunk; the architectures
/// without one keep the budget `free - margin`, which no `--ctx` or chunk changes.
#[test]
fn measured_reserves_cover_the_measured_points() {
    let mib = 1usize << 20;
    // (arch, ctx, chunk, MiB measured outside the budget): each estimate must cover its measurement.
    for (arch, ctx, chunk, got) in [("gemma4", 8192, 256, 83), ("gemma4", 16384, 1024, 134), ("gemma4", 32768, 256, 83),
        (crate::kolibri::ARCH, 8192, 1024, 332), (crate::kolibri::ARCH, 16384, 1024, 370),
        (crate::raon::ARCH, 8192, 256, 104), (crate::raon::ARCH, 16384, 1024, 174)] {
        let est = super::reserve_for(arch, ctx, chunk);
        assert!(est >= got * mib && est <= 2 * got * mib, "{arch} ctx {ctx} chunk {chunk}: {} MiB for {got}", est / mib);
    }
    // Not measured yet: 0, the fraction's room alone.
    for arch in ["glm5-next", "deepseek41", crate::hy4::ARCH, crate::gigachat4::ARCH, crate::inkling2::ARCH] {
        assert_eq!(super::reserve_for(arch, 65536, 4096), 0, "{arch}");
    }
    // The formula's shape: fixed + per_chunk_token * chunk + per_ctx_token * ctx.
    assert_eq!(super::reserve_for("", 0, 0), 0);
    // NemoChonk's on-card prompt buffers are in `reserve_vulkan_for` (Vulkan, HIP and CUDA): nothing in the general reserve.
    assert_eq!(super::reserve_for(crate::nemochonk::ARCH, 65536, 4096), 0);
    assert_eq!(super::card_prompt_reserve(1 << 18, 1024), 1280 * mib + (272 << 10) * 1024 + (13 << 10) * (1 << 18));
    assert_eq!(super::card_prompt_reserve(65536, 16384), 1280 * mib + (272 << 10) * 16384 + (13 << 10) * 65536);
    assert_eq!(super::reserve_vulkan_for("gemma4", 1 << 18, false), 0);
}
/// The public setter `Engine::own_reserve` calls reaches the same value `open` reads into `capped_budget`, and
/// a run that never sets one keeps 0.
#[test]
fn dev_set_reserve_reaches_the_budget() {
    let mib = 1 << 20;
    assert_eq!(reserve(), 0);
    super::dev_set_reserve(768 * mib);
    assert_eq!(reserve(), 768 * mib);
    assert_eq!(capped_budget(8 << 30, 8 << 30, 512 * mib, reserve()), (8 << 30) - 512 * mib - 768 * mib);
    // All three GPU backends can keep prompt chunks on the device.
    super::dev_set_reserve_vulkan(256 * mib);
    assert_eq!([reserve_on("vulkan"), reserve_on("cuda"), reserve_on("hip")], [1024 * mib; 3]);
    super::dev_set_reserve_vulkan(1280 * mib);
    assert_eq!(reserve_on("cuda"), (768 + 1280 - 512) * mib);
    assert_eq!(reserve_on("vulkan"), (768 + 1280) * mib);
    super::dev_set_reserve(0);
    super::dev_set_reserve_vulkan(0);
    assert_eq!(reserve_on("vulkan"), 0);
}
#[test]
fn prompt_room_excludes_vram_usage_already_counted_at_open() {
    let mib = 1 << 20;
    let free = 15300 * mib;
    let opened_used = 500 * mib;
    let reserve = 650 * mib;
    assert_eq!(Dev::room_from_usage(free, opened_used, opened_used, reserve), free - reserve);
    assert_eq!(Dev::room_from_usage(free, opened_used, opened_used + 200 * mib, reserve), free - reserve - 200 * mib);
    assert_eq!(Dev::room_from_usage(free, opened_used, opened_used - 100 * mib, reserve), free - reserve);
}
#[test]
fn expert_scratch_of_a_chunk_covers_every_routing() {
    // NemoChonk's widths, 10 picks of 512 experts: all pairs on ten experts, spread evenly, or one use here and there.
    let (nt, k, ne, dims) = (8192, 10, 512, (768, 4096, 768));
    let even = vec![nt * k / ne; ne];
    let ten: Vec<usize> = vec![nt; k];
    let mut odd = vec![1; ne - 9];
    odd.extend([nt - 57; 9]);
    odd[0] += nt * k - odd.iter().sum::<usize>();
    for f8 in [false, true] {
        let room = relu2_room(nt, k, ne, dims, f8);
        for uses in [&even, &ten, &odd] {
            assert_eq!(uses.iter().sum::<usize>(), nt * k);
            let tiles: usize = uses.iter().flat_map(|&n| (0..n).step_by(MAX_PAIRS).map(move |a| (n - a).min(MAX_PAIRS).div_ceil(crate::backend::GEMM_BM))).sum();
            let took: usize = relu2_sizes(8 * tiles, nt * k, MAX_PAIRS, nt, k, 1, dims, f8, false).iter().map(|s| s.next_multiple_of(16)).sum();
            assert!(took <= room && room - took < 1 << 20, "{took} of {room}");
        }
    }
}
#[test]
fn prompt_rows_count_only_what_the_card_caches_grow_by() {
    let mut d = Dev { free0: 4 << 30, ..Default::default() };
    d.parts.push(test_part(crate::expert_cache::tests::portions_stub(4 << 30, |_, _| Ok(()), |_, _, _| (), |_, _| ()), 0));
    let step = d.parts[0].be.bind_granule();
    let rows = |n: usize| [(1, 1024, false, n), (2, 512, false, n), (3, 512, true, n)];
    // A first prompt: every range up to its last row, rounded up to the driver's granule; the host's do not count.
    assert_eq!(d.rows_growth(&rows(20000)), (20000 * 1024usize).next_multiple_of(step) + (20000 * 512usize).next_multiple_of(step));
    // A follow-up turn: what has memory is in the heap's usage.
    assert!(d.rows_ensure(&rows(20000), 1 << 20, 0, &mut |_| panic!("nothing to settle")).unwrap());
    assert_eq!(d.rows_growth(&rows(20000)), 0);
    // The narrower rows still fit in their last step.
    assert_eq!(d.rows_growth(&rows(20000 + step / 1024)), step);
}
#[test]
fn heap_upload_keeps_host_bytes_when_the_model_exceeds_ram() {
    // A load-time repack lives on the heap; the CPU paths read it after the upload. With `fits_ram` false, `cold`
    // (MADV_DONTNEED) would zero-fill its pages.
    let empty = || Buf::new(0, 0, ());
    let mut d = Dev::default();
    d.parts.push(Part { index: 0, be: crate::expert_cache::tests::copy_stub(|_, _| Ok(())), ts: vec![], x: empty(), y: empty(),
        stage: empty(), bytes: 0, budget: 1 << 30, room: 1 << 30, device: 0, hits: 0, fills: 0,
        scr: Mutex::new(empty()), slots: Mutex::new(empty()), free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default() });
    let heap: Vec<u8> = (0..4usize << 20).map(|i| (i % 251) as u8 + 1).collect();
    crate::weights::NO_FIT.set(true);
    let src = [0u8; 64];
    let id = d.upload_heap(&src, &heap, GgmlType::F32, 1024, 1024, 1.0);
    crate::weights::NO_FIT.set(false);
    assert!(id.is_some());
    assert!(heap.iter().enumerate().all(|(i, &b)| b == (i % 251) as u8 + 1), "heap bytes dropped after the upload");
}
#[test]
fn a_second_model_of_the_file_shares_the_copy_of_a_repacked_matrix() {
    // Each model repacks a tensor onto a heap of its own; the copy in VRAM is found under the tensor in the file.
    let empty = || Buf::new(0, 0, ());
    let mut d = Dev::default();
    d.parts.push(Part { index: 0, be: crate::expert_cache::tests::copy_stub(|_, _| Ok(())), ts: vec![], x: empty(), y: empty(),
        stage: empty(), bytes: 0, budget: 1 << 30, room: 1 << 30, device: 0, hits: 0, fills: 0,
        scr: Mutex::new(empty()), slots: Mutex::new(empty()), free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default() });
    let (tensor, other) = ([0u8; 64], [0u8; 64]);
    let first: Vec<u8> = (0..4usize << 20).map(|i| (i % 251) as u8 + 1).collect();
    let id = d.upload_heap(&tensor, &first, GgmlType::F32, 1024, 1024, 1.0);
    assert!(id.is_some());
    let bytes = d.bytes();
    let second = first.clone();
    assert_eq!(d.upload_heap(&tensor, &second, GgmlType::F32, 1024, 1024, 1.0), id, "a second upload of one tensor");
    assert_eq!(d.bytes(), bytes, "VRAM grew for a tensor that is already there");
    // Another tensor gets a copy of its own, also when its repack lands on the first one's heap bytes.
    assert_ne!(d.upload_heap(&other, &first, GgmlType::F32, 1024, 1024, 1.0), id);
    assert!(d.bytes() > bytes);
}
#[test]
fn expert_group_is_consumed_on_a_cache_hit() {
    let mut d = Dev::default();
    let data = vec![0u8; 8];
    let k = data.as_ptr() as usize;
    d.ex.insert(k, 0);
    d.exs.push((0, k, 1, 1.0));
    assert_eq!(d.expert_grouped((0x1000, 64), &data, GgmlType::F32, 0, 0, 1.0, false), Some(0));
    assert!(d.group.is_none());
}
/// Test only: this process's GPUs are stubs with `scratch` floats of input and of output and `free` bytes each, and hold `resident[i]` = (GPU,
/// matrix) under the ids returned.
pub(in crate::deepseek) fn stub_gpus(gpus: usize, scratch: usize, free: usize, resident: &[(usize, Mat)], like: impl Fn(usize) -> crate::expert_cache::tests::RowsGpu) -> (Vec<u32>, Vec<std::sync::Arc<crate::expert_cache::tests::RowsGpu>>) {
    use std::sync::atomic::Ordering::SeqCst;
    let (mut d, mut seen) = (Dev::default(), vec![]);
    for index in 0..gpus {
        let gpu = std::sync::Arc::new(like(index));
        gpu.left.store(usize::MAX / 2, SeqCst);
        let (be, empty) = (crate::expert_cache::tests::rows_stub(gpu.clone()), || Buf::new(0, 0, ()));
        let [x, y, stage] = [4 * scratch, 4 * scratch, 1 << 14].map(|n| be.alloc(n).unwrap());
        gpu.asked.lock().unwrap().clear();
        (gpu.left.store(free, SeqCst), gpu.least.store(free, SeqCst));
        d.parts.push(Part { index, be, ts: vec![], x, y, stage, bytes: 0, budget: 0, room: 0, device: index, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()), free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default() });
        seen.push(gpu);
    }
    let ids = resident.iter().map(|(g, m)| {
        let ts = &mut d.parts[*g].ts;
        ts.push(GpuTensor::new(m.ty, m.rows, m.cols, Buf::new(m.data.as_ptr() as u64, m.data.len(), ())).with_scale(m.scale));
        seen[*g].held.lock().unwrap().push((m.data.as_ptr() as u64, m.data.len()));
        (*g as u32) << SHIFT | (ts.len() - 1) as u32
    }).collect();
    DEV.clear_poison();
    (*OPEN.lock().unwrap(), *DEV.lock().unwrap()) = (Some(true), d);
    (ids, seen)
}
#[test]
fn placed_lru_matches_scan() {
    use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
    let mut d = Dev { now: 1024, ..Default::default() };
    let fail = Arc::new(AtomicBool::new(false));
    let words: Vec<_> = (0u32..2048).map(u32::to_le_bytes).collect();
    let matrix = |i: usize| Mat { data: &words[i], ty: GgmlType::F32, rows: 1, cols: 1,
        scale: 1.0, gpu: None, cpu: false };
    for device in 0..2 {
        let reject = fail.clone();
        let be = crate::expert_cache::tests::copy_stub(move |src, _| {
            anyhow::ensure!(!reject.load(Ordering::Relaxed) && src.len() == 4, "failed copy");
            Ok(())
        });
        let empty = || Buf::new(0, 0, ());
        let mut ts = vec![];
        for i in 0..256 {
            let pos = d.exs.len();
            let id = (device as u32) << SHIFT | i;
            let key = words[pos].as_ptr() as usize;
            ts.push(GpuTensor::new(GgmlType::F32, 1, 1, Buf::new(pos as u64 * 8, 4, ())));
            d.ex.insert(key, pos);
            d.exs.push((id, key, pos as u64 / 3, 1.0));
        }
        d.parts.push(Part { index: device, be, ts, x: empty(), y: empty(), stage: empty(), bytes: 1024,
            budget: 1024, room: 0, device, hits: 0, fills: 0, scr: Mutex::new(empty()), slots: Mutex::new(empty()),
            free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default() });
    }
    let shape = |card| (card, GgmlType::F32 as u32, 1, 1);
    let mut rng = 9u32;
    for i in 0..10000 {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        let card = (rng >> 31) as usize;
        let cutoff = if i % 11 == 0 { 0 } else { d.now - 95 };
        let scan = d.exs.iter().enumerate().filter(|(_, s)| gpu_of(s.0) == card
            && s.2 <= cutoff && !d.pinned.contains(&s.1)).min_by_key(|(_, s)| s.2).map(|(p, _)| p);
        assert_eq!(d.placed_oldest(shape(card), cutoff), scan);
        assert_eq!(d.placed_oldest((card, 0, 2, 1), cutoff), None);
        d.placed_expert(&matrix(512 + card * 512 + rng as usize % 512), card, true);
        match i {
            16 => d.pin(&words[2000], GgmlType::F32, 1, 1, 1., 99999),
            64 => d.unpin(&words[2000]),
            512 => { assert_eq!(d.release(0, 64), 64); }
            1024 => {
                let saved = Snapshot { slots: d.exs.clone(), now: d.now, lookups: d.lookups };
                d.placed_expert(&matrix(1800), 0, true);
                assert!(replay_order(&mut d, saved, &[], 0, &[]));
                assert!(d.placed_lru.is_none());
            }
            _ => {}
        }
    }
    let mut jobs = [(matrix(1801), 0), (matrix(1802), 1)];
    fail.store(true, Ordering::Relaxed);
    d.placed_many(&mut jobs);
    for (m, _) in &jobs { assert_eq!(m.gpu, Some(STAGED)); assert!(!d.resident(m.data)); }
    fail.store(false, Ordering::Relaxed);
    d.placed_many(&mut jobs);
    for (m, card) in &jobs { assert_eq!(gpu_of(m.gpu.unwrap()), *card); assert!(d.resident(m.data)); }
    let mut fresh = [(matrix(1811), 1), (matrix(1812), 0)];
    d.placed_many(&mut fresh);
    for (m, card) in &fresh { assert_eq!(gpu_of(m.gpu.unwrap()), *card); assert!(d.resident(m.data)); }
}
#[test]
fn split_replay_restores_payloads_and_decode_uploads() {
    use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
    const NE: usize = 64;
    let data: Vec<_> = (0u32..(6 * NE) as u32).flat_map(u32::to_le_bytes).collect();
    let stack = |i: usize| Mat { data: &data[i*NE*4..(i+1)*NE*4], ty: GgmlType::F32, rows: NE,
        cols: 1, cpu: false, gpu: None, scale: (i + 1) as f32 };
    let layers = [[stack(0), stack(1), stack(2)], [stack(3), stack(4), stack(5)]];
    let order: Vec<Vec<usize>> = [0, 0, 17, 13, 29, 28, 6, 21].map(|start| (start..start+32).collect()).into();
    let grouped = [0, 2, 4, 6, 1, 3, 5, 7];
    // A full two-card pool. Each copy records the source bytes at the
    // destination address, independently of the cache's lookup table.
    let make = || {
        let mut d = Dev { now: 512, lookups: 512, ..Dev::default() };
        let mem = Arc::new(Mutex::new(vec![vec![]; 192]));
        let fail = Arc::new(AtomicBool::new(false));
        for device in 0..2 {
            let bytes = mem.clone();
            let reject = fail.clone();
            let be = crate::expert_cache::tests::copy_stub(move |src, addr| {
                anyhow::ensure!(!reject.load(Ordering::Relaxed), "injected failure");
                bytes.lock().unwrap()[addr as usize] = src.to_vec();
                Ok(())
            });
            let mut ts = vec![];
            for i in 0..96 {
                let pos = d.exs.len();
                let id = (device as u32) << SHIFT | i;
                ts.push(GpuTensor::new(GgmlType::F32, 1, 1, Buf::new(pos as u64, 4, ())));
                d.ex.insert(pos, pos);
                d.exs.push((id, pos, pos as u64, 1.0));
            }
            let empty = || Buf::new(0, 0, ());
            d.parts.push(Part { index: device, be, ts, x: empty(), y: empty(), stage: empty(), bytes: 384, budget: 384, room: 0,
                device, hits: 0, fills: 0, scr: Mutex::new(empty()), slots: Mutex::new(empty()), free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default() });
        }
        (d, mem, fail)
    };
    let prefill = |d: &mut Dev, schedule: &[usize]| {
        let saved = Snapshot { slots: d.exs.clone(), now: d.now, lookups: d.lookups };
        for &step in schedule {
            let mut victims = Victims::default();
            let before = d.now;
            for &e in &order[step] {
                for stack in layers[step % 2] {
                    let m = stack.expert_host(e, NE);
                    d.expert_before(m.data, m.ty, 1, 1, m.scale, true, before, Some(&mut victims), false).unwrap();
                }
            }
        }
        saved
    };
    let (mut main, expected, _) = make();
    prefill(&mut main, &[0, 1, 2, 3, 4, 5, 6, 7]);
    let (mut fixed, actual, fail) = make();
    let saved = prefill(&mut fixed, &grouped);
    let card = |d: &Dev, k: usize| d.ex.get(&k).map(|&p| gpu_of(d.exs[p].0));
    let moved = main.ex.keys().filter(|&&k| fixed.ex.contains_key(&k) && card(&main, k) != card(&fixed, k)).count();
    assert!(moved > 0, "grouped order must change placement");
    // The arithmetic path depends on whether six experts can run on
    // one card. Compare identical requests resident in both schedules.
    let dispatch = |d: &Dev| {
        let mut paths = Vec::new();
        for stacks in layers {
            for start in 0..=NE-6 {
                let ids: Option<Vec<_>> = (start..start+6).flat_map(|e| stacks.map(|m| m.expert_host(e, NE)))
                    .map(|m| d.ex.get(&(m.data.as_ptr() as usize)).map(|&p| d.exs[p].0)).collect();
                paths.push(ids.map(|ids| batch_card(true, ids.into_iter().map(Some)).is_some()));
            }
        }
        paths
    };
    let baseline = dispatch(&main);
    let changed = baseline.iter().zip(dispatch(&fixed))
        .filter(|(a, b)| a.is_some() && b.is_some() && **a != *b).count();
    assert!(changed > 0, "grouping alone must change fusion eligibility in this fixture");
    assert!(replay_order(&mut fixed, saved, &layers, NE, &order));
    assert_eq!(dispatch(&fixed), baseline);
    assert_eq!(main.exs, fixed.exs);
    assert_eq!(main.ex, fixed.ex);
    let pending = fixed.pending.len();
    assert!(pending > 0);
    fail.store(true, Ordering::Relaxed);
    assert_eq!(materialize(&mut fixed, &layers, NE), 0);
    assert_eq!(fixed.pending.len(), pending);
    fail.store(false, Ordering::Relaxed);
    assert_eq!(materialize(&mut fixed, &layers, NE), pending * 4);
    assert!(fixed.pending.is_empty());
    assert_eq!(materialize(&mut fixed, &layers, NE), 0);
    assert_eq!(*actual.lock().unwrap(), *expected.lock().unwrap());
    for &(id, ..) in &main.exs { assert_eq!(fixed.tensor(id).scale, main.tensor(id).scale); }

    let (mut lazy, _, _) = make();
    let saved = prefill(&mut lazy, &grouped);
    assert!(replay_order(&mut lazy, saved, &layers, NE, &order));
    let decode = |d: &mut Dev| {
        for p in &mut d.parts { p.fills = 0; p.hits = 0; }
        let mut steps = vec![];
        for t in 0..128 {
            let mut ids = vec![];
            for (il, stacks) in layers.iter().enumerate() {
                for e in [6 + (t % 24) + il * 15, (17 * t + il) % NE] {
                    for stack in stacks {
                        let m = stack.expert_host(e, NE);
                        ids.push(d.expert(m.data, m.ty, 1, 1, m.scale, true).unwrap());
                    }
                }
            }
            steps.push((ids, d.parts.iter().map(|p| (p.hits, p.fills)).collect::<Vec<_>>()));
        }
        steps
    };
    let reference = decode(&mut main);
    assert_eq!(decode(&mut fixed), reference);
    assert_eq!(main.exs, fixed.exs);
    assert_eq!(*actual.lock().unwrap(), *expected.lock().unwrap());
    let old = decode(&mut lazy);
    let uploads = |d: &Dev| d.parts.iter().map(|p| p.fills).sum::<u64>();
    assert_eq!(old.iter().map(|s| &s.0).collect::<Vec<_>>(), reference.iter().map(|s| &s.0).collect::<Vec<_>>());
    assert!(uploads(&lazy) > uploads(&main));
    eprintln!("split stub moved {moved} changed_dispatch {changed} pending {pending} decode uploads main {} lazy {} fixed {}", uploads(&main), uploads(&lazy), uploads(&fixed));
}

/// `cuda_grouped_chunks` (tests/deepseek_synthetic.rs) on the CPU, with the experts its model visits, recorded from a
/// CPU run (bit e: expert e): every case must evict, restore slots and end in another state when the resident chunks
/// leave no visit record. Otherwise the GPU comparison would pass without testing the replay.
#[test]
fn grouped_gpu_cases_evict_and_need_the_visit_record() {
    const NE: usize = 64;
    const PRIME: [u64; 2] = [0x29bb35be4228a286, 0x56f2d101812b0d84];
    // The priming prompt's last token, which runs as a decode step.
    const PRIME_LAST: [[usize; 2]; 2] = [[44, 49], [8, 60]];
    const FULL: [[u64; 2]; 8] = [[0x29bb35be4328a286, 0x56f6d501812b0d9e], [0x25f33577447dbae7, 0x102c0400c0222510],
        [0x16f237d7c43002af, 0x102c0480c0002012], [0xb6a05346c1810b9f, 0x10200481d008201b], [0x750287eea9911b92, 0x102204819008205a],
        [0x354204094b916810, 0x50230481900a2158], [0x31cf05b14f967814, 0x1022140190000158], [0x21f735d249316086, 0x902f9383912c0d58]];
    // (group, prompt tokens, full chunks, the short last chunk's experts)
    let cases: [(usize, usize, usize, Option<[u64; 2]>); 7] = [(2, 1025, 2, None), (4, 2049, 4, None), (8, 4097, 8, None),
        (2, 1300, 2, Some([0x16f237d7c42002ae, 0x102c040080002012])), (2, 1700, 3, Some([0x06205342c1810b9e, 0x1020048090082011])),
        (4, 1700, 3, Some([0x06205342c1810b9e, 0x1020048090082011])), (8, 4300, 8, Some([0x21e335744541a286, 0x10249402d0080550]))];
    let ids = |m: u64| (0..NE).filter(|e| m >> e & 1 == 1).collect::<Vec<_>>();
    // A slot is reused only by its own shape: gate and up 256 x 512, down 512 x 256 in the model, 1 x 2 and 2 x 1 here.
    const EX: usize = 8;
    let data = vec![0u8; 6 * NE * EX];
    let stack = |i: usize| {
        let (rows, cols) = if i % 3 < 2 { (NE, 2) } else { (2 * NE, 1) };
        Mat { data: &data[i * NE * EX..(i + 1) * NE * EX], ty: GgmlType::F32, rows, cols, cpu: false, gpu: None, scale: 1.0 }
    };
    let layers = [[stack(0), stack(1), stack(2)], [stack(3), stack(4), stack(5)]];
    let visit = |d: &mut Dev, il: usize, ids: &[usize]| {
        let (before, mut victims) = (d.now, (ids.len() >= 8).then(Victims::default));
        for &e in ids {
            for t in layers[il] {
                let m = t.expert_host(e, NE);
                d.group = Some((layers[il][0].data.as_ptr() as usize, 3 * NE * EX));
                d.expert_before(m.data, m.ty, m.rows, m.cols, 1.0, true, before, victims.as_mut(), false).unwrap();
            }
        }
    };
    // Both parts of the GPU test's budget: 48 slots on the part with more plain weights, a few more on the other.
    let make = || {
        let mut d = Dev::default();
        for (device, slots) in [52, 48].into_iter().enumerate() {
            let empty = || Buf::new(0, 0, ());
            d.parts.push(Part { index: device, be: crate::expert_cache::tests::copy_stub(|_, _| Ok(())), ts: vec![], x: empty(), y: empty(), stage: empty(),
                bytes: 0, budget: EX * slots, room: 0, device, hits: 0, fills: 0, scr: Mutex::new(empty()), slots: Mutex::new(empty()),
                free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default() });
        }
        for (il, l) in layers.iter().enumerate() { d.aff.insert(l[0].data.as_ptr() as usize, il); }
        for il in 0..2 { visit(&mut d, il, &ids(PRIME[il])); }
        for il in 0..2 { visit(&mut d, il, &PRIME_LAST[il]); }
        assert_eq!((d.exs.len(), d.parts.iter().map(|p| p.budget - p.bytes).sum::<usize>()), (100, 0), "the priming prompt fills both parts");
        d
    };
    for (group, len, full, short) in cases {
        let order: Vec<Vec<usize>> = FULL[..full].iter().chain(&short).flatten().map(|&m| ids(m)).collect();
        let chunks = order.len() / 2;
        let mut plain = make();
        let filled: u64 = plain.parts.iter().map(|p| p.fills).sum();
        for (i, ids) in order.iter().enumerate() { visit(&mut plain, i % 2, ids); }
        let evicted = plain.parts.iter().map(|p| p.fills).sum::<u64>() - filled;
        // The grouped schedule, then the replay with `record`.
        let grouped = |record: &[Vec<usize>]| {
            let mut d = make();
            let saved = Snapshot { slots: d.exs.clone(), now: d.now, lookups: d.lookups };
            for at in (0..chunks).step_by(group) {
                for il in 0..2 { for c in at..(at + group).min(chunks) { visit(&mut d, il, &order[2 * c + il]); } }
            }
            assert!(replay_order(&mut d, saved, &layers, NE, record));
            let changed = d.pending.len();
            materialize(&mut d, &layers, NE);
            (changed, d.pending.len(), d.exs.clone())
        };
        let resident_unrecorded: Vec<Vec<usize>> = order.iter().enumerate().map(|(i, v)| if i < 2 * full { vec![] } else { v.clone() }).collect();
        let (good, bad) = (grouped(&order), grouped(&resident_unrecorded));
        eprintln!("group {group}, {len} tokens: {evicted} evictions, restored {} and {} without the record", good.0, bad.0);
        assert!(evicted > 0 && good.0 > 0 && bad.0 > 0, "group {group}, {len} tokens");
        assert_eq!((good.1, bad.1), (0, 0));
        assert_eq!(good.2, plain.exs, "the replay ends as the chunk-by-chunk schedule does");
        let held = |slots: &[(u32, usize, u64, f32)]| slots.iter().map(|s| s.1).collect::<Vec<_>>();
        assert_ne!(held(&good.2), held(&bad.2), "the slots differ, not only their ages");
    }
}

#[test]
fn replay_hit_ages_the_slot_without_exposing_pending_bytes() {
    let mut d = Dev::default();
    let data = [0u8; 8];
    let k = data.as_ptr() as usize;
    d.ex.insert(k, 0);
    d.exs.push((0, k, 1, 1.0));
    d.now = 8;
    d.pending.insert(0);
    assert!(!d.resident(&data));
    assert_eq!(d.expert_before(&data, GgmlType::F32, 1, 2, 1.0, true, 8, None, true), Some(0));
    assert_eq!(d.exs[0], (0, k, 9, 2.0));
    assert!(!d.resident(&data));
    d.pending.remove(&0);
    assert!(d.resident(&data));
}
struct HipStub {
    next: std::sync::atomic::AtomicU64,
    chunks: Mutex<Vec<(u64, usize)>>,
    writes: Option<std::sync::Arc<Mutex<std::collections::BTreeMap<u64, Vec<u8>>>>>,
    fail: std::sync::Arc<std::sync::atomic::AtomicBool>,
}
impl HipStub {
    fn new() -> Box<dyn Backend> {
        Box::new(HipStub {
            next: std::sync::atomic::AtomicU64::new(0x1_0000_0000),
            chunks: Mutex::new(vec![]),
            writes: None,
            fail: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        })
    }
    fn with_log(
        base: u64,
        writes: std::sync::Arc<Mutex<std::collections::BTreeMap<u64, Vec<u8>>>>,
        fail: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> Box<dyn Backend> {
        Box::new(HipStub {
            next: std::sync::atomic::AtomicU64::new(base),
            chunks: Mutex::new(vec![]),
            writes: Some(writes),
            fail,
        })
    }
}
impl Backend for HipStub {
    fn name(&self) -> &'static str { "hip" }
    fn device(&self) -> String { "hip stub".into() }
    fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
        let n = bytes.max(1);
        let at = self.next.fetch_add(n.next_multiple_of(2 << 20) as u64, std::sync::atomic::Ordering::Relaxed);
        self.chunks.lock().unwrap().push((at, n));
        Ok(Buf::new(at, n, ()))
    }
    fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
        anyhow::ensure!(!self.fail.load(std::sync::atomic::Ordering::Relaxed), "injected failure");
        let at = dst.addr() + off as u64;
        let in_chunk = self.chunks.lock().unwrap().iter().any(|&(base, len)| {
            at >= base && at.saturating_add(src.len() as u64) <= base.saturating_add(len as u64)
        });
        anyhow::ensure!(in_chunk, "htod target outside allocated HIP chunk");
        if let Some(writes) = &self.writes {
            writes.lock().unwrap().insert(at, src.to_vec());
        }
        Ok(())
    }
    fn dtoh(&self, _src: &Buf, _off: usize, _dst: &mut [u8]) -> anyhow::Result<()> { Ok(()) }
    fn dtod(&self, _a: &Buf, _b: usize, _c: &Buf, _d: usize, _e: usize) -> anyhow::Result<()> { Ok(()) }
    fn memset(&self, _dst: &Buf) -> anyhow::Result<()> { Ok(()) }
    fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
    fn sync(&self) -> anyhow::Result<()> { Ok(()) }
    fn host_mailbox(&self, _words: usize) -> anyhow::Result<(Buf, *mut u32)> {
        anyhow::bail!("host_mailbox unsupported in HipStub")
    }
    fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
    fn kv_rows(&self) -> bool { true }
    fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
    fn graph(&self, _k: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
    fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
    fn gemm_dense(&self, _w: &crate::backend::GpuTensor, _n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
    fn gemv(&self, _w: &crate::backend::GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { Ok(()) }
    fn gemvn(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
    fn gemvq(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
    fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
    fn dequant(&self, _w: &crate::backend::GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
    fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
    fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
    fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32, _xq: u64, _res: u64) -> anyhow::Result<()> { Ok(()) }
    fn argmax_rows(&self, _x: u64, _n: usize, _r: usize, _o: u64) -> anyhow::Result<()> { Ok(()) }
    fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
    fn rope_pairs(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _st: u64, _b: f32, _lo: usize, _hi: usize) -> anyhow::Result<()> { Ok(()) }
    fn rms_norm_rope_kv(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _n: usize, _r: usize, _e: f32, _p: usize, _nr: usize, _st: u64, _b: f32, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { Ok(()) }
    fn add(&self, _x: u64, _y: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
    fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
    fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { Ok(()) }
    fn conv_silu(&self, _q: u64, _s: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
    fn deltanet(&self, y: u64, s: u64, b: u64, g: u64, d: u64, a: u64, o: u64, nk: usize, nv: usize, i: bool, dk: usize, dv: usize, sc: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        let _ = (y, s, b, g, d, a, o, nk, nv, i, dk, dv, sc, t, ych, snap, nsnap);
        Ok(())
    }
    fn conv_seq(&self, _q: u64, _s: u64, _w: u64, _y: u64, _c: usize, _k: usize, _t: usize, _snap: u64, _ns: usize) -> anyhow::Result<()> { Ok(()) }
    fn dflash2_conv(&self, _x: u64, _dw: u64, _b: u64, _o: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _p: usize) -> anyhow::Result<()> { Ok(()) }
    fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _st: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
    fn moe_combine_seq(&self, _x: u64, _ye: u64, _wt: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
    fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
    fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _st: u64, _hd: usize) -> anyhow::Result<()> { Ok(()) }
    fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _p: u64, _st: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
    fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wt: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
    fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wt: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _st: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
    fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _st: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
}
#[test]
fn live_vram_skips_a_busy_or_closed_device() {
    let dev = Mutex::new(Dev::default());
    assert_eq!(sample_vram(&dev), None);
    let empty = || Buf::new(0, 0, ());
    {
        let mut d = dev.lock().unwrap();
        d.parts.push(Part { index: 0, be: HipStub::new(), ts: vec![], x: empty(), y: empty(), stage: empty(),
            bytes: 0, budget: 0, room: 0, device: 0, hits: 0, fills: 0, scr: Mutex::new(empty()), slots: Mutex::new(empty()),
            free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default() });
        assert_eq!(sample_vram(&dev), None);
    }
    assert_eq!(sample_vram(&dev), Some((1 << 30, 2 << 30)));
}
#[test]
fn snapshot_matches_hip_arena_capacity() {
    const MIB: usize = 1 << 20;
    let empty = || Buf::new(0, 0, ());
    let make_hip = |budget: usize| {
        let mut d = Dev { arena_override: Some(true), ..Dev::default() };
        for device in 0..2 {
            d.parts.push(Part { index: device, be: HipStub::new(), ts: vec![], x: empty(), y: empty(), stage: empty(),
                bytes: 0, budget, room: 0, device, hits: 0, fills: 0, scr: Mutex::new(empty()), slots: Mutex::new(empty()),
                free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default() });
        }
        assert!(d.arena_on_part(0));
        assert!(d.parts[0].be.host_mailbox(1).is_err());
        d
    };
    let mat3m = vec![0u8; 3 * MIB];
    // Case 1 (false-full on HIP): allocating one 3 MiB matrix allocates a 64 MiB arena chunk and charges the full
    // 64 MiB to `p.bytes`, leaving `budget - bytes == 0` while 61 MiB remain usable inside `p.arena.last()`.
    let mut d = make_hip(64 * MIB);
    assert!(d.upload_expert(0, &mat3m, GgmlType::F32, 768, 1024, 1.0).is_some());
    assert!(d.upload_expert(1, &mat3m, GgmlType::F32, 768, 1024, 1.0).is_some());
    assert_eq!((d.parts[0].bytes, d.parts[1].bytes), (64 * MIB, 64 * MIB));
    assert!(matches!(snapshot_of(&mut d, 3 * MIB, false, false), GroupReady::Disabled("the expert cache still has allocation capacity")));
    // Fill the remaining 20 × 3 MiB slots per card (63 MiB used, 1 MiB tail left in each 64 MiB chunk).
    for _ in 0..20 {
        assert!(d.upload_expert(0, &mat3m, GgmlType::F32, 768, 1024, 1.0).is_some());
        assert!(d.upload_expert(1, &mat3m, GgmlType::F32, 768, 1024, 1.0).is_some());
    }
    assert!(matches!(snapshot_of(&mut d, 3 * MIB, false, false), GroupReady::Ready(_)));
    // Mixed-size check: a smaller 512 KiB matrix still fits in the 1 MiB chunk tail, so `min_bytes = 512 KiB`
    // keeps the pool classified as capable of growth even when 3 MiB matrices do not fit.
    assert!(matches!(snapshot_of(&mut d, 512 << 10, false, false), GroupReady::Disabled("the expert cache still has allocation capacity")));

    // Case 2 (false-not-full on HIP): 67 MiB budget leaves 3 MiB uncharged after the 64 MiB chunk (63 MiB used),
    // which is >= 2.5 MiB nominally, yet `chunk_size(3 MiB, 2.5 MiB)` rounds down to 2 MiB and returns None.
    let mut d2 = make_hip(67 * MIB);
    for _ in 0..21 {
        assert!(d2.upload_expert(0, &mat3m, GgmlType::F32, 768, 1024, 1.0).is_some());
        assert!(d2.upload_expert(1, &mat3m, GgmlType::F32, 768, 1024, 1.0).is_some());
    }
    let mat25 = 5 * MIB / 2;
    assert!(d2.parts[0].budget.saturating_sub(d2.parts[0].bytes) >= mat25);
    assert!(!d2.expert_fits(0, mat25) && !d2.expert_fits(1, mat25));
    assert!(matches!(snapshot_of(&mut d2, mat25, false, false), GroupReady::Ready(_)));
    // With arenas disabled (`STRATA_DS_ARENA=0`), the same 3 MiB remaining budget fits a 2.5 MiB plain allocation.
    d2.arena_override = Some(false);
    assert!(d2.expert_fits(0, mat25) && d2.expert_fits(1, mat25));
    assert!(matches!(snapshot_of(&mut d2, mat25, false, false), GroupReady::Disabled("the expert cache still has allocation capacity")));
}
#[test]
fn hip_arena_grouped_replay_restores_routed_payloads() {
    use std::collections::BTreeMap;
    use std::io::Write;
    use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
    const MIB: usize = 1 << 20;
    const NE: usize = 56;
    const ROWS: usize = 72;
    const COLS: usize = 128;
    const SLOT_BYTES: usize = ROWS * COLS * 4; // 36,864 B: 113 slots in a 4 MiB chunk with a 28 KiB tail.
    const SLOTS_PER_CARD: usize = (4 * MIB) / SLOT_BYTES;
    assert_eq!(SLOTS_PER_CARD, 113);

    let fnv64 = |bytes: &[u8]| {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    };
    let total_mats = 6 * NE;
    let mut raw = vec![0u8; total_mats * SLOT_BYTES];
    let mut mat_fps = Vec::with_capacity(total_mats);
    for m in 0..total_mats {
        let slot = &mut raw[m * SLOT_BYTES..(m + 1) * SLOT_BYTES];
        let mut v = (m as u32 + 1).wrapping_mul(0x9e37_79b9);
        for w in slot.chunks_exact_mut(4) {
            v = v.wrapping_mul(1664525).wrapping_add(1013904223);
            w.copy_from_slice(&v.to_le_bytes());
        }
        mat_fps.push(fnv64(slot));
    }
    let raw_fp = fnv64(&raw);

    // Back weights with a read-only file mapping so `weights::cold()` (`MADV_DONTNEED`) cannot zero pages
    // when `fits_ram()` is false. Exercise `NO_FIT = true` explicitly and verify source integrity afterward.
    struct TempFile(std::path::PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
    }
    struct NoFitGuard;
    impl Drop for NoFitGuard {
        fn drop(&mut self) { crate::weights::NO_FIT.set(false); }
    }
    let tmp_path = std::env::temp_dir().join(format!(
        "rs-hip-replay-{}-{:?}.bin",
        std::process::id(),
        std::thread::current().id()
    ));
    let _tmp = TempFile(tmp_path.clone());
    {
        let mut f = std::fs::File::create(&tmp_path).expect("create hip fixture file");
        f.write_all(&raw).expect("write hip fixture file");
        f.sync_all().expect("sync hip fixture file");
    }
    drop(raw);
    let ro = std::fs::File::open(&tmp_path).expect("open hip fixture file");
    let mmap = unsafe { memmap2::Mmap::map(&ro).expect("mmap hip fixture file") };
    let data: &[u8] = &mmap;
    assert_eq!(fnv64(data), raw_fp);
    let key_fp: std::collections::HashMap<usize, u64> = (0..total_mats)
        .map(|m| (data[m * SLOT_BYTES..].as_ptr() as usize, mat_fps[m]))
        .collect();

    crate::weights::NO_FIT.set(true);
    let _no_fit = NoFitGuard;

    // Exact `swiglu_chunk` eligibility predicate (`mat.rs`: requires unit scales and one common card).
    let swiglu_eligible = |mats: &[Mat]| {
        batch_card(true, mats.iter().map(|m| if m.scale == 1.0 { m.gpu } else { None })).is_some()
    };

    let run_case = |unit_scale: bool| {
        let stack = |i: usize| Mat {
            data: &data[i * NE * SLOT_BYTES..(i + 1) * NE * SLOT_BYTES],
            ty: GgmlType::F32, rows: NE * ROWS, cols: COLS, cpu: false, gpu: None,
            scale: if unit_scale { 1.0 } else { (i + 1) as f32 },
        };
        let layers = [[stack(0), stack(1), stack(2)], [stack(3), stack(4), stack(5)]];
        // Include both 28-expert batches (driving pool evictions) and 6-expert batches (small enough for
        // single-card `swiglu_chunk` fusion to flip during the actual schedules when `unit_scale` is true).
        let order: Vec<Vec<usize>> = [
            (0, 28), (3, 28), (18, 28), (12, 28), (26, 28), (22, 6), (7, 6), (19, 28),
        ].into_iter()
            .map(|(start, count)| (0..count).map(|k| (start + k) % NE).collect())
            .collect();
        let grouped = [0, 2, 4, 6, 1, 3, 5, 7];

        let make = || {
            let mut d = Dev { arena_override: Some(true), ..Dev::default() };
            let mem = Arc::new(Mutex::new(BTreeMap::new()));
            let fail = Arc::new(AtomicBool::new(false));
            let empty = || Buf::new(0, 0, ());
            // Budget 5 MiB per card: allocates one 4 MiB arena chunk (113 slots, 28 KiB tail), leaving 1 MiB
            // uncharged. Nominal `budget - bytes == 1 MiB >= SLOT_BYTES`, yet `chunk_size(1 MiB, SLOT_BYTES)` is None.
            for device in 0..2 {
                let be = HipStub::with_log(0x1_0000_0000 * (device as u64 + 1), mem.clone(), fail.clone());
                d.parts.push(Part {
                    index: device, be, ts: vec![], x: empty(), y: empty(), stage: empty(),
                    bytes: 0, budget: 5 * MIB, room: 0, device, hits: 0, fills: 0,
                    scr: Mutex::new(empty()), slots: Mutex::new(empty()),
                    free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default(),
                });
            }
            // Populate the pool through real routed lookups, checking mid-fill (false-full guard) and post-fill
            // (false-not-full 2 MiB rounding fix).
            let mut populated = 0usize;
            for e in 0..NE {
                for stacks in &layers {
                    for stack in stacks {
                        let m = stack.expert_host(e, NE);
                        let before = d.now;
                        assert!(d.expert_before(m.data, m.ty, m.rows, m.cols, m.scale, true, before, None, false).is_some());
                        populated += 1;
                        if populated == 2 {
                            assert_eq!((d.parts[0].bytes, d.parts[1].bytes), (4 * MIB, 4 * MIB));
                            assert!(matches!(
                                snapshot_of(&mut d, SLOT_BYTES, false, false),
                                GroupReady::Disabled("the expert cache still has allocation capacity")
                            ));
                        }
                    }
                }
                if d.exs.len() == 2 * SLOTS_PER_CARD && d.now >= 240 { break; }
            }
            assert_eq!(d.exs.len(), 2 * SLOTS_PER_CARD);
            for p in &d.parts {
                assert_eq!(p.bytes, 4 * MIB);
                assert!(p.budget.saturating_sub(p.bytes) >= SLOT_BYTES);
            }
            assert!(!d.expert_fits(0, SLOT_BYTES) && !d.expert_fits(1, SLOT_BYTES));
            (d, mem, fail)
        };

        let run_schedule = |d: &mut Dev, schedule: &[usize]| {
            let mut step_fused = vec![false; order.len()];
            let mut step_sub6 = vec![Vec::new(); order.len()];
            for &step in schedule {
                let mut victims = Victims::default();
                let before = d.now;
                let mut resolved = Vec::with_capacity(order[step].len() * 3);
                for &e in &order[step] {
                    for stack in layers[step % 2] {
                        let mut m = stack.expert_host(e, NE);
                        let id = d.expert_before(m.data, m.ty, m.rows, m.cols, m.scale, true, before, Some(&mut victims), false).unwrap();
                        assert_ne!(id, STAGED, "routed eviction must succeed on populated HIP arena pool");
                        m.gpu = Some(id);
                        resolved.push(m);
                    }
                }
                step_fused[step] = swiglu_eligible(&resolved);
                step_sub6[step] = resolved.chunks_exact(18).map(swiglu_eligible).collect();
            }
            (step_fused, step_sub6)
        };

        let (mut main, expected, _) = make();
        assert!(matches!(snapshot_of(&mut main, SLOT_BYTES, false, false), GroupReady::Ready(_)));
        let (main_fused, main_sub6) = run_schedule(&mut main, &[0, 1, 2, 3, 4, 5, 6, 7]);

        let (mut fixed, actual, fail) = make();
        let GroupReady::Ready(saved) = snapshot_of(&mut fixed, SLOT_BYTES, false, false) else {
            panic!("expected HIP arena pool with unallocatable 1 MiB remainder to be Ready");
        };
        let (grp_fused, grp_sub6) = run_schedule(&mut fixed, &grouped);

        let card = |d: &Dev, k: usize| d.ex.get(&k).map(|&p| gpu_of(d.exs[p].0));
        let moved = main.ex.keys().filter(|&&k| fixed.ex.contains_key(&k) && card(&main, k) != card(&fixed, k)).count();
        assert!(moved > 0, "grouped order must change card placement on HIP arena pool");

        let post_swiglu = |d: &Dev| {
            let mut paths = Vec::new();
            for stacks in layers {
                for start in 0..=NE - 6 {
                    let mats: Option<Vec<Mat>> = (start..start + 6)
                        .flat_map(|e| stacks.map(|m| m.expert_host(e, NE)))
                        .map(|mut m| {
                            let &p = d.ex.get(&(m.data.as_ptr() as usize))?;
                            m.gpu = Some(d.exs[p].0);
                            Some(m)
                        })
                        .collect();
                    paths.push(mats.map(|ms| swiglu_eligible(&ms)));
                }
            }
            paths
        };
        let baseline = post_swiglu(&main);
        if unit_scale {
            let sched_diff = main_fused.iter().zip(&grp_fused).filter(|(a, b)| a != b).count()
                + main_sub6.iter().flatten().zip(grp_sub6.iter().flatten()).filter(|(a, b)| a != b).count();
            let post_diff = baseline.iter().zip(post_swiglu(&fixed))
                .filter(|(a, b)| a.is_some() && b.is_some() && **a != *b).count();
            assert!(sched_diff > 0, "unit-scale grouping must change swiglu_chunk eligibility during scheduled batches");
            assert!(post_diff > 0, "unit-scale grouping must change post-schedule swiglu_chunk eligibility before replay");
        } else {
            assert!(main_fused.iter().all(|&x| !x) && grp_fused.iter().all(|&x| !x), "non-unit scales must decline swiglu_chunk");
            assert!(baseline.iter().flatten().all(|&x| !x), "non-unit scales must decline post-schedule swiglu_chunk");
        }

        assert!(replay_order(&mut fixed, saved, &layers, NE, &order));
        assert_eq!(post_swiglu(&fixed), baseline);
        assert_eq!(fixed.exs, main.exs);
        assert_eq!(fixed.ex, main.ex);
        assert_eq!((fixed.now, fixed.lookups), (main.now, main.lookups));
        let pending = fixed.pending.len();
        assert!(pending > 0);
        fail.store(true, Ordering::Relaxed);
        assert_eq!(materialize(&mut fixed, &layers, NE), 0);
        assert_eq!(fixed.pending.len(), pending);
        fail.store(false, Ordering::Relaxed);
        assert_eq!(materialize(&mut fixed, &layers, NE), pending * SLOT_BYTES);
        assert!(fixed.pending.is_empty());
        assert_eq!(materialize(&mut fixed, &layers, NE), 0);
        assert_eq!(actual.lock().unwrap().len(), 2 * SLOTS_PER_CARD);
        assert_eq!(*actual.lock().unwrap(), *expected.lock().unwrap());
        for &(id, key, ..) in &main.exs {
            assert_eq!(fixed.tensor(id).scale, main.tensor(id).scale);
            let bytes = &actual.lock().unwrap()[&fixed.tensor(id).ptr];
            assert_eq!(fnv64(bytes), key_fp[&key], "restored slot payload must match original source bytes");
        }

        let subsequent = |d: &mut Dev| {
            for p in &mut d.parts { p.fills = 0; p.hits = 0; }
            let mut steps = vec![];
            for t in 0..64 {
                let mut ids = vec![];
                for (il, stacks) in layers.iter().enumerate() {
                    for e in [(t * 5 + il * 11) % NE, (t * 13 + il * 7 + 3) % NE] {
                        for stack in stacks {
                            let m = stack.expert_host(e, NE);
                            ids.push(d.expert(m.data, m.ty, m.rows, m.cols, m.scale, true).unwrap());
                        }
                    }
                }
                steps.push((ids, d.parts.iter().map(|p| (p.hits, p.fills)).collect::<Vec<_>>()));
            }
            steps
        };
        assert_eq!(subsequent(&mut fixed), subsequent(&mut main));
        assert_eq!(fixed.exs, main.exs);
        assert_eq!(*actual.lock().unwrap(), *expected.lock().unwrap());
        assert_eq!(fnv64(data), raw_fp, "file-backed source weights must remain intact after MADV_DONTNEED");
    };

    // Run both unit-scale (actual `swiglu_chunk` eligibility during and after schedules) and non-unit-scale
    // (distinct scale restoration across all 226 arena slots).
    run_case(true);
    run_case(false);
}
#[test]
fn snapshot_reclaims_freed_bytes_and_checks_all_gates() {
    const MIB: usize = 1 << 20;
    let empty = || Buf::new(0, 0, ());
    let part = |device: usize, bytes: usize, budget: usize| Part {
        index: device, be: crate::expert_cache::tests::copy_stub(|_, _| Ok(())), ts: vec![], x: empty(), y: empty(),
        stage: empty(), bytes, budget, room: 0, device, hits: 0, fills: 0, scr: Mutex::new(empty()), slots: Mutex::new(empty()),
        free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default(),
    };
    // Single GPU always returns SingleCard (groups without split replay), even with free capacity.
    let mut one = Dev::default();
    one.parts.push(part(0, 0, 8 * MIB));
    assert!(matches!(snapshot_of(&mut one, 2 * MIB, false, false), GroupReady::SingleCard));

    // Two-GPU pool appears full, but pending freed bytes on GPU 0 restore capacity once reclaimed.
    let mut d = Dev::default();
    d.parts.push(part(0, 8 * MIB, 8 * MIB));
    d.parts.push(part(1, 8 * MIB, 8 * MIB));
    d.freed.store(4 * MIB, std::sync::atomic::Ordering::Relaxed);
    assert!(matches!(snapshot_of(&mut d, 2 * MIB, false, false), GroupReady::Disabled("the expert cache still has allocation capacity")));
    assert_eq!(d.parts[0].bytes, 4 * MIB, "snapshot must run reclaim before checking expert_fits");
    assert_eq!(d.freed.load(std::sync::atomic::Ordering::Relaxed), 0);

    // Once GPU 0 is genuinely full, snapshot succeeds and checks all permanent/state gates.
    d.parts[0].bytes = 8 * MIB;
    assert!(matches!(snapshot_of(&mut d, 2 * MIB, false, false), GroupReady::Ready(_)));
    assert!(matches!(snapshot_of(&mut d, 0, false, false), GroupReady::Disabled("the model has no expert matrices")));
    assert!(matches!(snapshot_of(&mut d, 2 * MIB, false, true), GroupReady::Disabled("STRATA_DS_NOEVICT is set")));
    assert!(matches!(snapshot_of(&mut d, 2 * MIB, true, false), GroupReady::Disabled("STRATA_DS_LFU is set")));
    d.lending = true;
    assert!(matches!(snapshot_of(&mut d, 2 * MIB, false, false), GroupReady::Disabled("expert slots are lent to another prompt")));
    d.lending = false;
    d.pinned.insert(0x1000);
    assert!(matches!(snapshot_of(&mut d, 2 * MIB, false, false), GroupReady::Disabled("pinned expert slots are active")));
    d.pinned.clear();
    assert!(matches!(snapshot_of(&mut d, 2 * MIB, false, false), GroupReady::Ready(_)));
}
/// The pool pins and unpins its slots for as long as it runs: `ts` must not grow with the swaps, and every hole
/// at the end is reclaimed. Drives the helpers `Dev::pin`/`unpin` use, on the vectors alone (no device).
#[test]
fn a_pool_swap_reuses_its_ts_position_and_reclaims_the_tail() {
    let (mut ts, mut free) = (vec![], FreeTs::new());
    let t = |i: u64| GpuTensor::new(GgmlType::F32, 1, 1, Buf::new(0x1000 + 8 * i, 8, ()));
    for i in 0..5 { take_ts(&mut ts, &mut free, t(i)); }
    assert_eq!(ts.len(), 5);
    // The order a top-only shrink gets wrong: 3 and 1 free while 4 is still live.
    give_ts(&mut ts, &mut free, 3);
    give_ts(&mut ts, &mut free, 1);
    assert_eq!((ts.len(), free.iter().copied().collect::<Vec<_>>()), (5, vec![1, 3]), "holes under a live tail stay");
    give_ts(&mut ts, &mut free, 4);
    assert_eq!((ts.len(), free.iter().copied().collect::<Vec<_>>()), (3, vec![1]), "the tail run 4, 3 is reclaimed");
    // The lowest hole is reused, so the high ones stay free for the next tail reclaim.
    assert_eq!(take_ts(&mut ts, &mut free, t(9)), 1);
    assert_eq!((ts.len(), ts[1].ptr, free.len()), (3, 0x1000 + 72, 0));
    // The tail goes as soon as its slot is freed, with no holes left behind.
    give_ts(&mut ts, &mut free, 2);
    assert_eq!((ts.len(), free.len()), (2, 0), "the tail shrinks");
    // A pool that drains ends at its starting size.
    give_ts(&mut ts, &mut free, 0);
    give_ts(&mut ts, &mut free, 1);
    assert!(ts.is_empty() && free.is_empty(), "the pool ends at its starting size");
}
/// A second `give_ts` of one position is a caller bug that would hand it out twice. It is ignored rather than
/// raised: `unpin_all` runs from `Drop`, where a panic aborts. Debug builds flag it.
#[test]
fn a_duplicate_give_ts_does_not_hand_the_position_out_twice() {
    let (mut ts, mut free) = (vec![], FreeTs::new());
    let t = |i: u64| GpuTensor::new(GgmlType::F32, 1, 1, Buf::new(0x1000 + 8 * i, 8, ()));
    take_ts(&mut ts, &mut free, t(0));
    give_ts(&mut ts, &mut free, 0);
    // The second give is ignored: run it on a fresh set so a debug_assert here does not abort the test process.
    let mut ignored = FreeTs::new();
    ignored.insert(0);
    assert!(!ignored.insert(0), "a duplicate insert reports itself");
    assert_eq!(ignored.len(), 1);
}
#[test]
fn deepseek_splits_plain_weights_inside_the_budget() {
    let mut layers = &[6, 4][..];
    assert_eq!(layer_room(&mut layers, 16, 36), 6);
    assert_eq!(layer_room(&mut layers, 20, 20), 4);
    assert!(layers.is_empty());
    let mut layers = &[10, 10, 10][..];
    assert_eq!(layer_room(&mut layers, 0, 0), 0);
    assert_eq!(layer_room(&mut layers, 16, 20), 10);
}
#[test]
fn slots_take_the_lowest_free_address_and_free_ranges_merge() {
    // Six slots of 1024 bytes in portions of four.
    let unit = 1024usize;
    let be = crate::expert_cache::tests::portions_stub(1 << 20, |_, _| Ok(()), |_, _, _| (), |_, _| ());
    let range = be.portions(6 * unit, 4 * unit, false).unwrap().unwrap();
    let base = range.addr();
    let tier = std::sync::Arc::new(Mutex::new(SlotArena::new(range, 1 << 20, 0, 0)));
    assert!(tier_slot(&tier, unit, None).is_none(), "nothing is bound yet");
    tier.lock().unwrap().grow(&*be, 0);
    let at = |i: u64| base + i * unit as u64;
    let mut slots: Vec<Option<Buf>> = (0..6).map(|_| tier_slot(&tier, unit, None)).collect();
    assert_eq!(slots.iter().map(|b| b.as_ref().unwrap().addr()).collect::<Vec<_>>(), (0..6).map(at).collect::<Vec<_>>());
    assert!(tier_slot(&tier, unit, None).is_none(), "the arena is full");
    // Lend slots 1, 3 and 5: three holes, and none takes two slots.
    for i in [1, 3, 5] { slots[i] = None; }
    assert_eq!(tier.lock().unwrap().free_bytes(), 3 * unit);
    assert!(tier_slot(&tier, 2 * unit, None).is_none(), "holes of one slot each");
    // Compacting as `Dev::compact` does: the highest slot moves into the lowest hole below it.
    let moved = tier_slot(&tier, unit, Some(at(4))).expect("a hole below the highest slot");
    assert_eq!(moved.addr(), at(1));
    assert!(tier_slot(&tier, unit, Some(at(3))).is_none(), "no hole below slot 3");
    slots[4] = None;
    assert_eq!(tier.lock().unwrap().free.ranges(), &[(at(3), 3 * unit)], "the holes merge into the arena's end");
    // The portion behind slot 2 goes, the free slot in the one before it stays.
    assert_eq!(tier.lock().unwrap().give_back(usize::MAX), 2 * unit);
    assert_eq!(tier.lock().unwrap().free.ranges(), &[(at(3), unit)]);
}
#[test]
fn v190_reserve_and_tier_headroom_preserved() {
    assert_eq!(Dev::default().room_kept(), (650usize << 20).max(margin_of(0)));
    assert_eq!(Dev::room_from_usage(1024 << 20, 100 << 20, 300 << 20, 650 << 20), 174 << 20);
}
/// The card's memory by address for the tests: what was uploaded or copied there last.
type CardMem = std::sync::Arc<Mutex<std::collections::HashMap<u64, Vec<u8>>>>;
/// A cache for the tests on a card that binds memory in portions, its arena one range as long as `data`, all bound,
/// in portions of `portion` bytes, and full from the start with the expert matrices `data` (the last use of each its
/// index, so the first is the least recently used). The card has `spare` bytes beside it and what stays free
/// (`Dev::room_kept`).
fn portions_dev(portion: usize, spare: usize, data: &[Vec<u8>]) -> (Dev, CardMem) {
    let mem = CardMem::default();
    let (up, mv, gone) = (mem.clone(), mem.clone(), mem.clone());
    let len: usize = data.iter().map(Vec::len).sum();
    let keep = Dev::default().room_kept();
    let size = keep + len + spare;
    let be = crate::expert_cache::tests::portions_stub(size, move |src, dst| { up.lock().unwrap().insert(dst, src.to_vec()); Ok(()) },
        move |src, dst, n| {
            let mut m = mv.lock().unwrap();
            if let Some(v) = m.get(&src).cloned() { assert_eq!(v.len(), n, "a matrix is copied whole"); m.insert(dst, v); }
        },
        // What lies in a portion that goes, wholly or in part, is lost.
        move |from, to| gone.lock().unwrap().retain(|a, v| a + v.len() as u64 <= from || *a >= to));
    let mut a = SlotArena::new(be.portions(len, portion, false).unwrap().unwrap(), size, 0, keep);
    a.grow(&*be, 0);
    assert_eq!(a.free_bytes(), len, "the whole range is bound");
    tier_set(Some(std::sync::Arc::new(Mutex::new(a))));
    let mut d = Dev { free0: size, ..Default::default() };
    let mut ts = vec![];
    for (i, m) in data.iter().enumerate() {
        let b = slot_or_alloc(&*be, m.len()).expect("the arena holds the test's experts");
        mem.lock().unwrap().insert(b.addr(), m.clone());
        ts.push(GpuTensor::new(GgmlType::F32, 1, m.len() / 4, b));
        d.ex.insert(m.as_ptr() as usize, i);
        d.exs.push((i as u32, m.as_ptr() as usize, i as u64, 1.0));
    }
    d.parts.push(Part { ts, bytes: len, ..test_part(be, len) });
    (d, mem)
}
fn test_part(be: Box<dyn Backend>, budget: usize) -> Part {
    let empty = || Buf::new(0, 0, ());
    Part { index: 0, be, ts: vec![], x: empty(), y: empty(), stage: empty(), bytes: 0, budget, room: 0,
        device: 0, hits: 0, fills: 0, scr: Mutex::new(empty()), slots: Mutex::new(empty()), free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default() }
}
/// The expert matrices of `data` that are resident, by index, each checked: its slot lies in the arena, apart
/// from every other and from `rows`, and holds the matrix's bytes.
fn resident_checked(d: &Dev, mem: &CardMem, data: &[Vec<u8>], rows: &[&Buf]) -> Vec<usize> {
    let mem = mem.lock().unwrap();
    let mut taken: Vec<(u64, u64)> = rows.iter().map(|b| (b.addr(), b.addr() + b.len() as u64)).collect();
    let mut out = vec![];
    for (i, m) in data.iter().enumerate() {
        let Some(&p) = d.ex.get(&(m.as_ptr() as usize)) else { continue };
        let t = d.tensor(d.exs[p].0);
        let (a, e) = (t.ptr, t.ptr + m.len() as u64);
        assert!(in_tier(a) && in_tier(e - 1), "expert {i} lies in the arena");
        assert!(taken.iter().all(|&(x, y)| e <= x || y <= a), "expert {i} shares no byte with another slot or the rows");
        assert_eq!(mem.get(&a), Some(m), "expert {i}'s slot holds its bytes");
        taken.push((a, e));
        out.push(i);
    }
    out
}
#[test]
fn the_reserve_of_a_prompt_chunk_gives_way_to_plain_weights_and_stays_without_a_loan() {
    let mib = 1usize << 20;
    // 8 GiB free, 7 GiB asked for, 3 GiB of them reserved.
    let dev = || {
        let mut d = Dev { free0: 8 << 30, cache_limit: 7 << 30, ..Default::default() };
        d.parts.push(test_part(crate::expert_cache::tests::vulkan_stub(0, |_, _| Ok(())), 4 << 30));
        d
    };
    let mut d = dev();
    assert_eq!([d.arena_limit(true), d.arena_limit(false)], [7 << 30, 4 << 30]);
    // Plain weights that fit take nothing of the reserve; larger ones what they lack, at most `give`, never past the cap.
    for (weights, give, budget) in [(3 << 30, 2 << 30, 4096), (4300 * mib, 2 << 30, 4300), (9 << 30, 1 << 30, 5120), (9 << 30, 6 << 30, 7168)] {
        let mut d = dev();
        d.reserve_give(weights, give);
        assert_eq!(d.parts[0].budget / mib, budget);
    }
    // More to reserve comes off the budget, down to what is up already.
    d.reserve_take(mib);
    assert_eq!(d.parts[0].budget, (4 << 30) - mib);
    d.parts[0].bytes = 3 << 30;
    d.reserve_take(2 << 30);
    assert_eq!(d.parts[0].budget, 3 << 30);
    // A chunk's buffers against what is left of the card beside what stays free (`room_kept`).
    let room = d.room_left();
    assert!(d.chunk_fits(room - 4096, 512, 2048) && !d.chunk_fits(room - 4096, 512, 2049));
}
#[test]
fn what_other_programs_take_of_the_reserve_costs_as_many_experts_and_no_more() {
    use crate::expert_cache::tests::{vulkan_portions_stub, OTHERS};
    // A card full with 40 experts of 16 MiB, four a portion, and rows of 2.5 GiB, the room an arena leaves them: nothing is
    // left but what stays free.
    let (mib, unit, n, ctx, full_rows) = (1usize << 20, 16usize << 20, 40usize, 4096usize, 2560usize);
    let data: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; unit]).collect();
    let full = || {
        OTHERS.set(0);
        tier_set(None);
        tier_plan(0, false);
        let size = Dev::default().room_kept() + full_rows * mib + n * unit;
        let mut d = Dev { free0: size, cache_limit: n * unit, ..Default::default() };
        d.parts.push(test_part(vulkan_portions_stub(size), n * unit));
        assert!(d.tier_open(unit));
        for (i, m) in data.iter().enumerate() {
            assert!(d.upload_expert(0, m, GgmlType::F32, 1, unit / 4, 1.0).is_some());
            d.ex.insert(m.as_ptr() as usize, i);
            d.exs.push((i as u32, m.as_ptr() as usize, i as u64, 1.0));
        }
        assert!(d.rows_ensure(&[(7, mib, false, full_rows)], ctx, 0, &mut |_| Some(())).unwrap());
        assert_eq!((d.room_left(), d.exs.len()), (0, n));
        d
    };
    // `rows` more MiB of rows.
    let grow = |d: &mut Dev, rows: usize| d.rows_ensure(&[(7, mib, false, full_rows + rows)], ctx, 0, &mut |_| Some(()));
    let bound = || tier().unwrap().lock().unwrap().range.bound() / PORTION;
    // Alone on the card, 4 MiB of rows take one portion.
    let mut d = full();
    assert!(grow(&mut d, 4).unwrap());
    assert_eq!((d.exs.len(), bound()), (n - 4, 9));
    // Another program holds 100 MiB of what stays free: they come back too, with the second portion.
    let mut d = full();
    OTHERS.set(100 * mib);
    assert!(grow(&mut d, 4).unwrap());
    assert_eq!((d.exs.len(), bound()), (n - 8, 8));
    // The next rows find 24 MiB there and take one portion for the rest.
    assert!(grow(&mut d, 28).unwrap());
    assert_eq!((d.exs.len(), bound()), (n - 8, 8));
    assert!(grow(&mut d, 68).unwrap());
    assert_eq!((d.exs.len(), bound()), (n - 12, 7));
    // The buffers of a prompt chunk where the placement is settled, two portions of the arena free: one goes for them,
    // and no expert leaves for what another program holds.
    let mut d = full();
    d.forget_rows(&[7]);
    let held = big_alloc(&*d.parts[0].be, full_rows * mib - DECODE_ROOM).unwrap();
    d.evict_to_arena(8 * unit);
    OTHERS.set(100 * mib);
    assert!(d.chunk_ensure(32 * mib, true, &mut |_| panic!("no expert may leave")));
    assert_eq!((d.exs.len(), bound()), (n - 8, 10));
    OTHERS.set(0);
    assert!(d.chunk_ensure(32 * mib, true, &mut |_| Some(())));
    assert_eq!((d.exs.len(), bound()), (n - 8, 9));
    // The card has 320 MiB now. 400 MiB find no room beside a settled placement; else they and a decode step's 256 MiB take six
    // portions of the experts.
    assert!(!d.chunk_ensure(400 * mib, true, &mut |_| panic!("no expert may leave")));
    assert_eq!((d.room_left() / mib, d.exs.len(), bound()), (320, n - 8, 9));
    assert!(d.chunk_ensure(400 * mib, false, &mut |_| Some(())));
    assert_eq!((d.room_left() / mib, d.exs.len(), bound()), (704, n - 28, 3));
    drop(held);
    // Seven portions leave for 400 MiB. The arena takes back what the card has beside a decode step's buffers once the
    // other program is gone, not before, and then no more.
    let mut d = full();
    OTHERS.set(400 * mib);
    assert!(grow(&mut d, 4).unwrap());
    assert_eq!((d.exs.len(), bound()), (n - 28, 3));
    let t = std::time::Instant::now();
    d.tier_regrow();
    assert!(bound() == 3 && t.elapsed() < crate::backend::FREE_SETTLE / 2, "no wait for the other program");
    OTHERS.set(0);
    for _ in 0..2 { d.tier_regrow(); assert_eq!(bound(), 5); }
    assert!(d.expert_fits(0, unit));
    // Too little with the whole cache gone: the error's limit is what fits, and the experts' room comes back as far as it is there.
    let mut d = full();
    OTHERS.set(400 * mib);
    let e = grow(&mut d, 344).unwrap_err();
    assert_eq!(e.downcast_ref::<NoRoom>().unwrap().fits, full_rows + n * unit / mib - 400);
    assert_eq!((d.rows_cap(7, mib), d.exs.len()), (full_rows, 0));
    assert!(grow(&mut d, n * unit / mib - 400).unwrap());
    OTHERS.set(0);
    drop(d);
    tier_set(None);
}
#[test]
fn a_card_without_memory_in_portions_keeps_one_buffer_a_matrix_and_lends_nothing() {
    // The Vulkan backend's name, room for the arena, a planned slot size, but no `Backend::portions`.
    let unit = 1usize << 20;
    let data: Vec<Vec<u8>> = (1..=3u8).map(|i| vec![i; unit]).collect();
    let be = crate::expert_cache::tests::vulkan_stub(0, |_, _| Ok(()));
    let mut d = Dev { free0: 8 << 30, cache_limit: 1 << 30, ..Default::default() };
    d.parts.push(test_part(be, 2 * unit));
    assert!(!d.tier_open(unit), "the loan of a prompt starts with the arena (`lend_begin`)");
    assert!(tier().is_none());
    assert_eq!(d.parts[0].budget, 2 * unit, "the budget stays what it was");
    for m in &data[..2] { assert!(d.upload_expert(0, m, GgmlType::F32, 1, unit / 4, 1.0).is_some()); }
    assert!(d.parts[0].ts.iter().all(|t| t.bytes() == unit && !in_tier(t.ptr)));
    assert_eq!((d.parts[0].bytes, d.expert_fits(0, unit)), (2 * unit, false));
    // What the arena's steps do without one: nothing, and the buffers grow where they are used.
    assert_eq!((d.compact(), d.tier_give_back(usize::MAX), d.tier_free(), d.tier_portion()), (0, 0, 0, 0));
    let rows = [(7, 1024, false, 100)];
    assert!(!d.rows_ensure(&rows, 8192, unit, &mut |_| panic!("nothing to settle")).unwrap());
    assert!(d.rows_short(&rows) && d.rows_renew(&rows).is_some());
    assert_eq!((d.rows_cap(7, 1024), d.rows_room(0, 7, 0, 100, 1024)), (4096, Some(0)));
}
#[test]
fn a_prompt_gets_the_arenas_last_portions_and_they_come_back_as_far_as_the_card_has_room() {
    // Eight experts of 1 MiB in portions of 1.5 MiB: experts 1, 4 and 7 lie across two portions, and the last portion
    // is 0.5 MiB.
    let (unit, portion) = (1usize << 20, 3usize << 19);
    let data: Vec<Vec<u8>> = (1..=8u8).map(|i| vec![i; unit]).collect();
    let (mut d, mem) = portions_dev(portion, DECODE_ROOM + unit, &data);
    let bound = || tier().unwrap().lock().unwrap().range.bound();
    let room0 = d.room_left();
    let base = d.tensor(d.exs[0].0).ptr;
    let lent = d.lend(&[&data[1][..], &data[3][..], &data[4][..], &data[6][..]]);
    assert_eq!(lent, [1, 3, 4, 6].map(|i| (unit, base + (i * unit) as u64)));
    assert!(d.lending);
    assert_eq!(d.parts[0].bytes, 4 * unit);
    d.lent_free();
    assert_eq!(d.tier_free(), 4 * unit);
    let gen0 = d.res_gen;
    assert_eq!(d.compact(), 2 * unit, "experts 7 and 5 move into the holes at 1 and 3 MiB");
    assert_ne!(d.res_gen, gen0, "the route's tables are rebuilt after a move");
    // The driver does not get what a buffer needs by itself, and the buffer does not go into the arena.
    assert!(big_alloc(&*d.parts[0].be, room0 + unit).is_err());
    // The four experts that stay end at 4 MiB: the portions from 4.5 MiB on go, and the driver has their room.
    assert_eq!(d.tier_give_back(usize::MAX), 7 * unit / 2);
    assert_eq!((bound(), d.tier_free(), d.room_left()), (3 * portion, unit / 2, room0 + 7 * unit / 2));
    assert_eq!(resident_checked(&d, &mem, &data, &[]), [0, 2, 5, 7]);
    assert_eq!(d.tier_give_back(usize::MAX), 0, "nothing more to give");
    let big = big_alloc(&*d.parts[0].be, room0 + unit).expect("the driver has the room now");
    assert!(!in_tier(big.addr()));
    drop(big);
    // The prompt's rows stay and leave room for two portions beside the decode step's: three lent experts come back,
    // the ones used last.
    let rows = big_alloc(&*d.parts[0].be, d.room_left() - DECODE_ROOM - 2 * portion - 4096).unwrap();
    // SAFETY: `data` outlives the restores.
    assert_eq!(unsafe { d.restore(&[]) }, 3 * unit);
    assert!(!d.lending);
    assert_eq!(bound(), 5 * portion);
    assert_eq!(resident_checked(&d, &mem, &data, &[&rows]), [0, 2, 3, 4, 5, 6, 7]);
    // Without the rows the next restore binds the rest, and the fill takes it.
    drop(rows);
    let one = (data[1].as_ptr() as usize, unit, GgmlType::F32, 1, unit / 4, 1.0);
    assert_eq!(unsafe { d.restore(&[one]) }, unit);
    assert_eq!((bound(), d.tier_free(), d.parts[0].bytes), (8 * unit, 0, 8 * unit));
    assert_eq!(resident_checked(&d, &mem, &data, &[]).len(), 8);
    drop(d);
    tier_set(None);
}
#[test]
fn rows_grow_in_place_into_portions_the_least_used_experts_left() {
    let (unit, portion) = (1usize << 20, 3usize << 19);
    let data: Vec<Vec<u8>> = (1..=8u8).map(|i| vec![i; unit]).collect();
    let (mut d, mem) = portions_dev(portion, 0, &data);
    d.note_device_picks(&[1, 4, 6].map(|i: usize| data[i].as_ptr() as usize), 1);
    let (key, per, ctx, mut settled) = (7usize, 1024usize, 8192usize, 0);
    let step = d.parts[0].be.bind_granule();
    let rows = |n: usize| [(key, per, false, n)];
    let (budget, gen0) = (d.parts[0].budget, d.res_gen);
    // The first row takes one step, for which one portion, the short one, and one expert leave the full card.
    assert!(d.rows_ensure(&rows(100), ctx, 0, &mut |_| { settled += 1; Some(()) }).unwrap());
    let at = d.rows_addr(key).unwrap();
    d.kv.get_mut(&key).unwrap().1 = 100;
    assert_eq!((settled, d.rows_cap(key, per) * per, d.parts[0].budget, in_tier(at)), (1, step, budget, false));
    assert_eq!(resident_checked(&d, &mem, &data, &[&d.kv[&key].0]), [1, 2, 3, 4, 5, 6, 7]);
    assert_ne!(d.res_gen, gen0);
    // Inside a token nothing is bound: a row past the memory is refused, the rows stay.
    assert_eq!(d.rows_room(0, key, 100, 300, per), None);
    // 4 MiB in one piece: the rows stay where they are, and the experts looked up last are the last to leave.
    assert!(d.rows_ensure(&rows(4096), ctx, 0, &mut |_| { settled += 1; Some(()) }).unwrap());
    assert_eq!((settled, d.rows_addr(key), d.rows_cap(key, per), d.rows_held(key)), (2, Some(at), 4096, 100));
    assert_eq!(resident_checked(&d, &mem, &data, &[&d.kv[&key].0]), [1, 4, 6]);
    d.rows_ensure(&rows(4096), ctx, 0, &mut |_| panic!("nothing to settle")).unwrap();
    // While a prompt borrows, nothing leaves.
    d.lending = true;
    assert!(d.rows_ensure(&rows(8192), ctx, 0, &mut |_| panic!("no settling while a prompt borrows")).is_err());
    assert_eq!(d.ex.len(), 3);
    d.lending = false;
    // The attention's scratch is secured the same way.
    d.rows_ensure(&rows(4096), ctx, unit, &mut |_| Some(())).unwrap();
    let scr = d.parts[0].scr.lock().unwrap().clone();
    assert_eq!((scr.len(), in_tier(scr.addr())), (unit, false));
    resident_checked(&d, &mem, &data, &[&d.kv[&key].0, &scr]);
    assert!(d.rows_ensure(&rows(ctx + 1), ctx, 0, &mut |_| Some(())).unwrap_err().to_string().contains("is full"));
    drop((d, scr));
    tier_set(None);
}
/// The second of two caches gets no address range: neither keeps one, both move as they grow, and what they hold stays.
#[test]
fn rows_without_an_address_range_grow_by_moving() {
    use crate::expert_cache::tests::RANGES;
    let data: Vec<Vec<u8>> = (1..=2u8).map(|i| vec![i; 1 << 20]).collect();
    let (mut d, _mem) = portions_dev(1 << 20, 64 << 20, &data);
    let (per, ctx) = (1024usize, 1usize << 16);
    let rows = |n: usize| [(7, per, false, n), (8, per, false, n)];
    let ensure = |d: &mut Dev, n: usize| d.rows_ensure(&rows(n), ctx, 0, &mut |_| panic!("nothing to settle"));
    RANGES.set(1);
    assert!(!ensure(&mut d, 100).unwrap());
    RANGES.set(usize::MAX);
    assert!(d.ranges.is_empty() && d.rows_short(&rows(100)));
    for key in [7, 8] {
        assert_eq!(d.rows_room(0, key, 0, 100, per), Some(0));
        d.kv.get_mut(&key).unwrap().1 = 100;
    }
    // Ranges are to be had again, but would come without the rows that are there.
    assert!(!ensure(&mut d, 200).unwrap());
    assert_eq!((d.rows_held(7), d.rows_held(8), d.ranges.len()), (100, 100, 0));
    // The next conversation has them, and without one for more rows beside these the error stays.
    d.forget_rows(&[7, 8]);
    assert!(ensure(&mut d, 100).unwrap());
    assert_eq!(d.ranges.len(), 2);
    RANGES.set(0);
    assert!(d.rows_ensure(&[(7, per, false, 100), (9, per, false, 100)], ctx, 0, &mut |_| Some(())).is_err());
    RANGES.set(usize::MAX);
    drop(d);
    tier_set(None);
}
#[test]
fn rows_the_card_has_no_room_for_leave_everything_as_it_was() {
    let (unit, portion) = (1usize << 20, 3usize << 19);
    let data: Vec<Vec<u8>> = (1..=8u8).map(|i| vec![i; unit]).collect();
    let (mut d, _mem) = portions_dev(portion, DECODE_ROOM + unit, &data);
    let (per, ctx) = (1024usize, 1usize << 20);
    let step = d.parts[0].be.bind_granule();
    assert!(d.rows_ensure(&[(7, per, false, 100)], ctx, 0, &mut |_| Some(())).unwrap());
    d.kv.get_mut(&7).unwrap().1 = 100;
    let (at, budget, room) = (d.rows_addr(7), d.parts[0].budget, d.room_left());
    // More than the card has with the whole cache gone: the error says what is missing and what to lower.
    let e = d.rows_ensure(&[(7, per, false, 200_000), (8, per, false, 200_000)], ctx, unit, &mut |_| Some(())).unwrap_err();
    let fits = e.downcast_ref::<NoRoom>().unwrap().fits;
    let e = e.to_string();
    assert!(e.contains("200000 tokens") && e.contains("MiB more") && e.contains("264 MiB are free") && e.contains("smaller --ctx"), "{e}");
    assert_eq!((d.rows_addr(7), d.rows_cap(7, per) * per, d.rows_held(7), d.rows_cap(8, per)), (at, step, 100, 0));
    // The arena is bound again as a whole and the budget what it was: the cache fills it with the next experts.
    assert_eq!((d.tier_free(), d.parts[0].budget, d.room_left(), d.parts[0].scr.lock().unwrap().len()), (8 * unit, budget, room, 0));
    // The error's limit is exact: one token more fails with the same limit, that many run.
    assert!(fits * per % step == 0 && fits > 100, "{fits}");
    let both = |n: usize| [(7, per, false, n), (8, per, false, n)];
    let e = d.rows_ensure(&both(fits + 1), ctx, unit, &mut |_| Some(())).unwrap_err();
    assert_eq!(e.downcast_ref::<NoRoom>().unwrap().fits, fits);
    // The next context that fits runs.
    assert!(d.rows_ensure(&[(7, per, false, 2000), (8, per, false, 2000)], ctx, 0, &mut |_| Some(())).unwrap());
    assert_eq!((d.rows_addr(7), d.rows_held(7)), (at, 100));
    assert!(d.rows_ensure(&both(fits), ctx, unit, &mut |_| Some(())).unwrap());
    drop(d);
    tier_set(None);
}
#[test]
fn slots_keep_their_bytes_when_the_cards_portions_behind_them_go_and_come_back() {
    for name in ["vulkan", "hip"] { slots_keep_their_bytes_on(name); }
}

fn slots_keep_their_bytes_on(name: &str) {
    let Ok(be) = crate::backend::open(Some(name), 0) else { eprintln!("skipping: no {name} device"); return };
    // Slots of 1.6 MiB, 100 of them: two portions and a short one, a slot across each border.
    let (unit, n) = (1671usize << 10, 100usize);
    let Some(range) = be.portions(n * unit, PORTION, false).unwrap() else { eprintln!("skipping: no memory in portions"); return };
    let (free0, used0) = (be.mem_info().unwrap().0, be.mem_used().unwrap());
    if free0 < 1 << 30 { eprintln!("skipping: no room on the card"); return; }
    let arena = std::sync::Arc::new(Mutex::new(SlotArena::new(range.clone(), free0, used0, 0)));
    arena.lock().unwrap().grow(&*be, 0);
    assert_eq!(range.bound(), n * unit);
    let bytes = |seed: usize| -> Vec<u8> { (0..unit).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8 ^ seed as u8).collect() };
    let fill = |seed: usize| { let b = tier_slot(&arena, unit, None).expect("a free slot"); be.htod(&bytes(seed), &b, 0).unwrap(); b };
    let check = |b: &Buf, seed: usize| { let mut v = vec![0u8; unit]; be.dtoh(b, 0, &mut v).unwrap(); assert!(v == bytes(seed), "slot {seed} lost its bytes"); };
    let mut slots: Vec<Buf> = (0..n).map(fill).collect();
    assert!(tier_slot(&arena, unit, None).is_none(), "the arena is full");
    for (i, b) in slots.iter().enumerate() { check(b, i); }
    // Slots 0 to 39 stay (they reach into the second portion): the third goes, then comes back.
    slots.truncate(40);
    be.sync().unwrap();
    let gone = arena.lock().unwrap().give_back(usize::MAX);
    assert_eq!((gone, range.bound()), (n * unit - 2 * PORTION, 2 * PORTION));
    for (i, b) in slots.iter().enumerate() { check(b, i); }
    arena.lock().unwrap().grow(&*be, 0);
    assert_eq!(range.bound(), n * unit);
    for i in 40..n { slots.push(fill(i + 100)); }
    for (i, b) in slots.iter().enumerate() { check(b, if i < 40 { i } else { i + 100 }); }
}
/// A prompt's loan on the card itself, 320 MiB of experts in five portions: half of them leave, the rest move to the start,
/// what is behind goes to the driver and into another buffer, and all come back with their bytes.
#[test]
fn a_loan_on_hip_comes_back_whole() {
    let Ok(be) = crate::backend::open(Some("hip"), 0) else { eprintln!("skipping: no hip device"); return };
    let (unit, n) = (8usize << 20, 40usize);
    let (free0, used0) = (be.mem_info().unwrap().0, be.mem_used().unwrap());
    if free0 < 4 << 30 || be.portions(unit, unit, false).unwrap().is_none() { eprintln!("skipping: no room, or no memory in portions"); return; }
    let data: Vec<Vec<u8>> = (0..n).map(|e| (0..unit).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8 ^ e as u8).collect()).collect();
    tier_set(None);
    tier_plan(0, true);
    // The cached experts, and those whose slot holds other bytes.
    let slots = |d: &Dev| (d.exs.len(), d.exs.iter().filter(|e| {
        let (t, m) = (d.tensor(e.0), data.iter().find(|m| m.as_ptr() as usize == e.1).unwrap());
        let mut got = vec![0u8; unit];
        d.parts[0].be.dtoh(t.buf(), 0, &mut got).unwrap();
        got != *m
    }).count());
    let bound = || tier().unwrap().lock().unwrap().range.bound();
    let mut d = Dev { free0, used0, cache_limit: n * unit, ..Default::default() };
    d.parts.push(test_part(be, n * unit));
    assert!(d.tier_open(unit));
    assert_eq!(bound(), n * unit);
    for (i, m) in data.iter().enumerate() {
        assert!(d.upload_expert(0, m, GgmlType::F32, 1, unit / 4, 1.0).is_some());
        d.ex.insert(m.as_ptr() as usize, i);
        d.exs.push((i as u32, m.as_ptr() as usize, i as u64, 1.0));
    }
    for round in 0..3 {
        let lent: Vec<&[u8]> = data.iter().skip(round % 2).step_by(2).map(|m| &m[..]).collect();
        assert_eq!(d.lend(&lent).len(), n / 2);
        d.lent_free();
        assert!(d.compact() > 0);
        assert_eq!(d.tier_give_back(usize::MAX), 2 * PORTION);
        assert_eq!(slots(&d), (n / 2, 0), "the kept experts after the move");
        let other = d.parts[0].be.alloc(2 * PORTION).unwrap();
        drop(other);
        // SAFETY: `data` outlives the cache.
        assert_eq!(unsafe { d.restore(&[]) }, n / 2 * unit);
        assert_eq!((bound(), slots(&d)), (n * unit, (n, 0)), "round {round}");
    }
    drop(d);
    tier_set(None);
}
#[test]
fn rows_count_as_written_only_once_their_attention_has_its_scratch() {
    // A full arena on a full card: the scratch of an attention over 300000 keys (over a MiB)
    // is not to be had inside the token.
    let unit = 256usize << 10;
    let data: Vec<Vec<u8>> = (1..=8u8).map(|i| vec![i; unit]).collect();
    let (mut d, _mem) = portions_dev(2 * unit, 0, &data);
    let up: std::sync::Arc<Mutex<Vec<(u64, usize)>>> = Default::default();
    let seen = up.clone();
    d.parts[0].be = crate::expert_cache::tests::vulkan_stub(d.free0, move |src, dst| { seen.lock().unwrap().push((dst, src.len())); Ok(()) });
    let (ikey, kvkey, p0, hd, id) = (1usize, 2usize, 300_000usize, 2usize, 128usize);
    let (ib, kb, vb) = (0x4000_0000_0000u64, 0x5000_0000_0000u64, 0x6000_0000_0000u64);
    // The caches hold the rows before the token and have room for the ones after it.
    d.kv.insert(ikey, (Buf::new(ib, (p0 + 8) * 4 * id, ()), p0));
    for (key, at) in [(kvkey, kb), (v_key(kvkey), vb)] { d.kv.insert(key, (Buf::new(at, (p0 + 8) * 2 * hd, ()), p0)); }
    let (k, v, ik) = (vec![0f32; (p0 + 1) * hd], vec![0f32; (p0 + 1) * hd], vec![0f32; (p0 + 1) * id]);
    let src = |n: usize| KvSrc { k_at: 16, v_at: 32, ik_at: 48, iq_at: 64, w_at: 80, nw: 96, nb: 112, eps: 1e-5, wscale: 1.0,
        k: &k[..n * hd], v: &v[..n * hd], ik: &ik[..n * id], host: None };
    // The token at `p0` is refused for want of the scratch: its rows are not on the card and do not count.
    assert!(d.idx_attn_card(ikey, kvkey, p0, 1, &src(p0), 8, 24, 1, hd, 4, id, 2048).is_none());
    assert_eq!((d.rows_held(ikey), d.rows_held(kvkey)), (p0, p0));
    assert!(up.lock().unwrap().is_empty());
    // The host ran it and holds its row. The next token on the card brings that row up first: the indexer key and
    // the K and V rows at row `p0` of their buffers.
    assert!(d.idx_attn_card(ikey, kvkey, p0 + 1, 1, &src(p0 + 1), 8, 24, 1, hd, 4, id, 2048).is_none());
    assert_eq!(*up.lock().unwrap(), [(ib + (p0 * 4 * id) as u64, 4 * id), (kb + (p0 * 2 * hd) as u64, 2 * hd), (vb + (p0 * 2 * hd) as u64, 2 * hd)]);
    assert_eq!((d.rows_held(ikey), d.rows_held(kvkey)), (p0 + 1, p0 + 1));
    drop(d);
    tier_set(None);
}

#[test]
fn batched_views_keep_uploaded_and_staged_formats_on_secondary_device() {
    let a = Mat { data: &[0; 8], ty: GgmlType::F16, rows: 1, cols: 4, cpu: false, gpu: Some(1 << SHIFT), scale: 0.5 };
    let b = Mat { gpu: Some(STAGED), ..a };
    let uploaded = GpuTensor::new(GgmlType::F32, 1, 4, Buf::new(64, 16, ())).with_scale(a.scale);
    let views = Dev::as_tensors(&[uploaded], &[&[a, b]], vec![64, 128]);
    assert_eq!((views[0].ty, views[0].ptr, views[0].scale), (GgmlType::F32, 64, 0.5));
    assert_eq!((views[1].ty, views[1].ptr, views[1].scale), (GgmlType::F16, 128, 0.5));
}

#[test]
#[ignore = "requires a GPU, set STRATA_TEST_BACKENDS to select a backend"]
fn uploaded_f16_batch_projects_the_first_column() -> anyhow::Result<()> {
    let kinds = std::env::var("STRATA_TEST_BACKENDS").unwrap_or_else(|_| "vulkan".into());
    let (rows, cols) = (64, 256);
    let bytes: Vec<u8> = (0..rows * cols).flat_map(|i| {
        half::f16::from_f32((i / cols) as f32 / 64.0).to_le_bytes()
    }).collect();
    let m = Mat { data: &bytes, ty: GgmlType::F16, rows, cols, cpu: false, gpu: Some(0), scale: 1.0 };
    for kind in kinds.split(',') {
        let be = crate::backend::open(Some(kind), 0)?;
        let resident = be.upload(&Tensor { ty: m.ty, rows, cols, data: m.data, scale: m.scale })?;
        let ptr = resident.ptr;
        let views = Dev::as_tensors(&[resident], &[&[m]], vec![ptr]);
        let mut input = vec![0f32; cols];
        input[0] = 1.0;
        let (x, y) = (be.alloc(cols * 4)?, be.alloc(rows * 4)?);
        be.put(&input, &x, 0)?;
        be.gemv(&views[0], x.addr(), y.addr())?;
        let out = be.get::<f32>(&y, 0, rows)?;
        for (r, value) in out.into_iter().enumerate() { assert_eq!(value, r as f32 / 64.0, "{kind} row {r}"); }
    }
    Ok(())
}


struct AcctStub {
    name: &'static str,
    uma: bool,
    f16_native: bool,
    free: usize,
    total: usize,
    next: std::sync::atomic::AtomicU64,
    fail_alloc: std::sync::Arc<std::sync::atomic::AtomicBool>,
    fail_htod: std::sync::Arc<std::sync::atomic::AtomicBool>,
    fail_sync: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl AcctStub {
    fn new(name: &'static str, uma: bool, f16_native: bool, free: usize, total: usize) -> Self {
        Self {
            name,
            uma,
            f16_native,
            free,
            total,
            next: std::sync::atomic::AtomicU64::new(0x1_0000_0000),
            fail_alloc: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            fail_htod: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            fail_sync: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }
}

impl Backend for AcctStub {
    fn name(&self) -> &'static str { self.name }
    fn device(&self) -> String { format!("{} acct stub", self.name) }
    fn is_uma(&self) -> bool { self.uma }
    fn weight_storage_type(&self, ty: GgmlType, usage: crate::backend::WeightUse) -> GgmlType {
        if self.f16_native && ty == GgmlType::F16 && matches!(usage, crate::backend::WeightUse::Matrix | crate::backend::WeightUse::Embedding) {
            GgmlType::F16
        } else {
            crate::backend::upload_type(ty)
        }
    }
    fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
        anyhow::ensure!(!self.fail_alloc.load(std::sync::atomic::Ordering::Relaxed), "injected alloc failure");
        let n = bytes.max(1);
        let at = self.next.fetch_add(n.next_multiple_of(2 << 20) as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(Buf::new(at, n, ()))
    }
    fn htod(&self, _src: &[u8], _dst: &Buf, _off: usize) -> anyhow::Result<()> {
        anyhow::ensure!(!self.fail_htod.load(std::sync::atomic::Ordering::Relaxed), "injected htod failure");
        Ok(())
    }
    fn dtoh(&self, _src: &Buf, _off: usize, _dst: &mut [u8]) -> anyhow::Result<()> { Ok(()) }
    fn dtod(&self, _a: &Buf, _b: usize, _c: &Buf, _d: usize, _e: usize) -> anyhow::Result<()> { Ok(()) }
    fn memset(&self, _dst: &Buf) -> anyhow::Result<()> { Ok(()) }
    fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((self.free, self.total)) }
    fn sync(&self) -> anyhow::Result<()> {
        anyhow::ensure!(!self.fail_sync.load(std::sync::atomic::Ordering::Relaxed), "injected sync failure");
        Ok(())
    }
    fn host_mailbox(&self, _words: usize) -> anyhow::Result<(Buf, *mut u32)> {
        anyhow::bail!("host_mailbox unsupported in AcctStub")
    }
    fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
    fn kv_rows(&self) -> bool { true }
    fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
    fn graph(&self, _k: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
    fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
    fn gemm_dense(&self, _w: &crate::backend::GpuTensor, _n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
    fn gemv(&self, _w: &crate::backend::GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { Ok(()) }
    fn gemvn(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
    fn gemvq(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
    fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
    fn dequant(&self, _w: &crate::backend::GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
    fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
    fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
    fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32, _xq: u64, _res: u64) -> anyhow::Result<()> { Ok(()) }
    fn argmax_rows(&self, _x: u64, _n: usize, _r: usize, _o: u64) -> anyhow::Result<()> { Ok(()) }
    fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
    fn rope_pairs(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _st: u64, _b: f32, _lo: usize, _hi: usize) -> anyhow::Result<()> { Ok(()) }
    fn rms_norm_rope_kv(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _n: usize, _r: usize, _e: f32, _p: usize, _nr: usize, _st: u64, _b: f32, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { Ok(()) }
    fn add(&self, _x: u64, _y: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
    fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
    fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { Ok(()) }
    fn conv_silu(&self, _q: u64, _s: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
    fn deltanet(&self, y: u64, s: u64, b: u64, g: u64, d: u64, a: u64, o: u64, nk: usize, nv: usize, i: bool, dk: usize, dv: usize, sc: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        let _ = (y, s, b, g, d, a, o, nk, nv, i, dk, dv, sc, t, ych, snap, nsnap);
        Ok(())
    }
    fn conv_seq(&self, _q: u64, _s: u64, _w: u64, _y: u64, _c: usize, _k: usize, _t: usize, _snap: u64, _ns: usize) -> anyhow::Result<()> { Ok(()) }
    fn dflash2_conv(&self, _x: u64, _dw: u64, _b: u64, _o: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _p: usize) -> anyhow::Result<()> { Ok(()) }
    fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _st: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
    fn moe_combine_seq(&self, _x: u64, _ye: u64, _wt: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
    fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
    fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _st: u64, _hd: usize) -> anyhow::Result<()> { Ok(()) }
    fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _p: u64, _st: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
    fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wt: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
    fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wt: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _st: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
    fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _st: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
}

fn acct_part(index: usize, be: Box<dyn Backend>, budget: usize, room: usize) -> Part {
    let (free, total) = be.mem_info().unwrap_or((0, 0));
    let mut acct = PartAcct::new(total, free, 0, be.is_uma(), crate::gpu_arena::StorageStrategy::Contiguous);
    let x = be.alloc(4096).unwrap();
    let y = be.alloc(8192).unwrap();
    let stage = be.alloc(16384).unwrap();
    acct.record_fixed_scratch(x.len(), y.len(), be.name());
    acct.record_fixed_staging(stage.len(), be.name());
    Part {
        index, be, ts: vec![], x, y, stage, bytes: 0, budget, room, device: index, hits: 0, fills: 0,
        scr: Mutex::new(Buf::new(0, 0, ())), slots: Mutex::new(Buf::new(0, 0, ())),
        free_ts: Default::default(), arena: vec![], dense: None, acct,
    }
}

#[test]
fn arena_acct_f16_expansion_and_hip_rounding() {
    const MIB: usize = 1 << 20;
    // 1000-byte F16 matrix (25 x 20 x 2 B) expands to 2000-byte F32 on CUDA/Vulkan/HIP.
    let f16_data = vec![0u8; 1000];
    let f32_small = vec![0u8; 1000];

    for (name, expect_f16, expect_f32, f16_native) in [
        ("vulkan", 2048usize, 1024usize, false),
        ("cuda", 2048usize, 1024usize, false),
        ("hip", 2 * MIB, 2 * MIB, false),
        ("metal", 1024usize, 1024usize, true),
    ] {
        let mut d = Dev { arena_override: Some(false), ..Dev::default() };
        d.parts.push(acct_part(0, Box::new(AcctStub::new(name, name == "metal", f16_native, 1 << 30, 2 << 30)), 512 * MIB, 512 * MIB));
        let id1 = d.upload(&f16_data, GgmlType::F16, 25, 20, 1.0).unwrap();
        let snap1 = d.ledger_snapshots()[0].clone();
        assert_eq!(d.parts[0].bytes, 1000, "{name}: legacy Part.bytes stays logical data.len()");
        assert_eq!(snap1.budget.resident_dense_bytes, expect_f16, "{name}: F16 upload charge");
        assert_eq!(d.tensor(id1).buf().len(), if f16_native { 1000 } else { 2000 });
        assert_eq!(snap1.external_pressure_bytes, 0, "{name}: observational ledger never computes pressure");
        assert_eq!(snap1.host_pinned_bytes, 0);
        assert_eq!(snap1.host_mapped_bytes, 0);

        let _id2 = d.upload(&f32_small, GgmlType::F32, 25, 10, 1.0).unwrap();
        let snap2 = d.ledger_snapshots()[0].clone();
        assert_eq!(d.parts[0].bytes, 2000);
        assert_eq!(snap2.budget.resident_dense_bytes, expect_f16 + expect_f32, "{name}: F16 + F32 upload charge");
    }
}

#[test]
fn arena_acct_shared_chunk_views_and_dedup() {
    const MIB: usize = 1 << 20;
    let mut d = Dev { arena_override: Some(true), ..Dev::default() };
    d.parts.push(acct_part(0, Box::new(AcctStub::new("hip", false, false, 1 << 30, 2 << 30)), 256 * MIB, 256 * MIB));

    // Three dense tensors sharing one HIP 64 MiB chunk: chunk counted once, slices are views.
    let m1 = vec![1u8; 3 * MIB];
    let m2 = vec![2u8; 5 * MIB];
    let m3 = vec![3u8; 2 * MIB];
    let id1 = d.upload(&m1, GgmlType::F32, 1, 3 * MIB / 4, 1.0).unwrap();
    let id2 = d.upload(&m2, GgmlType::F32, 1, 5 * MIB / 4, 1.0).unwrap();
    let id3 = d.upload(&m3, GgmlType::F32, 1, 2 * MIB / 4, 1.0).unwrap();
    let chunk_key = d.parts[0].dense.as_ref().unwrap().0.owner_key();
    for id in [id1, id2, id3] {
        let b = d.tensor(id).buf();
        assert!(b.is_view(), "dense chunk slice must be a Buf::view");
        assert_eq!(b.owner_key(), chunk_key, "dense slice must share chunk owner_key");
    }
    assert_eq!(d.parts[0].bytes, CHUNK);
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, CHUNK);

    // Repeated upload of m1 deduplicates via Dev.uploaded without extra charge.
    assert_eq!(d.upload(&m1, GgmlType::F32, 1, 3 * MIB / 4, 1.0), Some(id1));
    assert_eq!(d.parts[0].bytes, CHUNK);
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, CHUNK);

    // Expert tensors sharing one HIP 64 MiB chunk count the chunk once.
    let e1 = vec![4u8; 4 * MIB];
    let e2 = vec![5u8; 4 * MIB];
    let eid1 = d.upload_expert(0, &e1, GgmlType::F32, 1, 4 * MIB / 4, 1.0).unwrap();
    let eid2 = d.upload_expert(0, &e2, GgmlType::F32, 1, 4 * MIB / 4, 1.0).unwrap();
    let arena_key = d.parts[0].arena[0].0.owner_key();
    for id in [eid1, eid2] {
        let b = d.tensor(id).buf();
        assert!(b.is_view());
        assert_eq!(b.owner_key(), arena_key);
    }
    assert_eq!(d.parts[0].bytes, 2 * CHUNK);
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, 2 * CHUNK);

    // Static slab dedup via cache_key charges once.
    let slab_data = vec![6u8; 1024];
    let s1 = d.alloc_slab_on(0, &slab_data, Some((0x1234, 1024)), 0, 0).unwrap();
    let s2 = d.alloc_slab_on(0, &slab_data, Some((0x1234, 1024)), 0, 0).unwrap();
    assert_eq!(s1.addr(), s2.addr());
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, 2 * CHUNK + 2 * MIB);
    drop(s1);
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, 2 * CHUNK + 2 * MIB);
    drop(s2);
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, 2 * CHUNK);

    // OwnedAllocTracker direct remove: rejects views, removes exact charged bytes.
    let mut tracker = crate::gpu_arena::weights::OwnedAllocTracker::default();
    let owned = Buf::new(0x5000, 4096, ());
    let view = owned.view(128, 512).unwrap();
    assert!(tracker.record(&owned, 8192));
    assert!(!tracker.record(&owned.clone(), 8192));
    assert!(!tracker.record(&view, 512));
    assert_eq!(tracker.remove(&view), None);
    assert_eq!(tracker.bytes(), 8192);
    assert_eq!(tracker.remove(&owned), Some(8192));
    assert_eq!(tracker.bytes(), 0);
}

#[test]
fn arena_acct_failure_no_phantom_charge_and_confirmed_release() {
    use std::sync::atomic::Ordering::Relaxed;
    const MIB: usize = 1 << 20;
    let stub = AcctStub::new("hip", false, false, 1 << 30, 2 << 30);
    let (fail_alloc, fail_htod, fail_sync) = (stub.fail_alloc.clone(), stub.fail_htod.clone(), stub.fail_sync.clone());
    let mut d = Dev { arena_override: Some(true), ..Dev::default() };
    d.parts.push(acct_part(0, Box::new(stub), 256 * MIB, 256 * MIB));
    let base_scratch = d.ledger_snapshots()[0].budget.prefill_scratch_bytes;
    let base_stage = d.ledger_snapshots()[0].budget.staging_bytes;
    assert_eq!((base_scratch, base_stage), (4 * MIB, 2 * MIB)); // 4096+8192 and 16384 rounded to 2 MiB on HIP

    // Failed upload_to (alloc error and htod error): zero phantom charge.
    let big = vec![0u8; 20 * MIB];
    fail_alloc.store(true, Relaxed);
    assert!(d.upload(&big, GgmlType::F32, 1, 20 * MIB / 4, 1.0).is_none());
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, 0);
    fail_alloc.store(false, Relaxed);
    fail_htod.store(true, Relaxed);
    assert!(d.upload(&big, GgmlType::F32, 1, 20 * MIB / 4, 1.0).is_none());
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, 0);
    assert!(d.alloc_slab_on(0, &big[..4096], None, 0, 0).is_none());
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, 0);
    fail_htod.store(false, Relaxed);

    // Failed sections() resize: zero phantom scratch charge.
    fail_alloc.store(true, Relaxed);
    assert!(sections(&d.parts[0], &[8 * MIB]).is_none());
    assert_eq!(d.ledger_snapshots()[0].budget.prefill_scratch_bytes, base_scratch);
    fail_alloc.store(false, Relaxed);
    assert!(sections(&d.parts[0], &[8 * MIB]).is_some());
    assert_eq!(d.ledger_snapshots()[0].budget.prefill_scratch_bytes, base_scratch + 8 * MIB);
    d.finish_nemo_chunk();
    assert_eq!(d.ledger_snapshots()[0].budget.prefill_scratch_bytes, base_scratch);

    // Expert release: arena chunk removed only when sync() confirms.
    let e_arena = vec![1u8; 4 * MIB];
    let id_arena = d.upload_expert(0, &e_arena, GgmlType::F32, 1, 4 * MIB / 4, 1.0).unwrap();
    d.ex.insert(e_arena.as_ptr() as usize, 0);
    d.exs.push((id_arena, e_arena.as_ptr() as usize, 1, 1.0));
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, CHUNK);

    fail_sync.store(true, Relaxed);
    assert_eq!(d.release(0, usize::MAX), 0);
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, CHUNK);
    fail_sync.store(false, Relaxed);
    assert!(d.release(0, usize::MAX) > 0);
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, 0);

    // Standalone (non-arena) expert release removes its rounded charge only after confirmed sync().
    let s_stub = AcctStub::new("hip", false, false, 1 << 30, 2 << 30);
    let s_fail_sync = s_stub.fail_sync.clone();
    let mut ds = Dev { arena_override: Some(false), ..Dev::default() };
    ds.parts.push(acct_part(0, Box::new(s_stub), 64 * MIB, 64 * MIB));
    let e_plain = vec![2u8; 1024]; // F32 standalone: 1024 B logical -> 2 MiB rounded on HIP
    let id_plain = ds.upload_expert(0, &e_plain, GgmlType::F32, 16, 16, 1.0).unwrap();
    ds.ex.insert(e_plain.as_ptr() as usize, 0);
    ds.exs.push((id_plain, e_plain.as_ptr() as usize, 1, 1.0));
    assert_eq!(ds.ledger_snapshots()[0].budget.resident_dense_bytes, 2 * MIB);
    s_fail_sync.store(true, Relaxed);
    assert_eq!(ds.release(0, usize::MAX), 0);
    assert_eq!(ds.ledger_snapshots()[0].budget.resident_dense_bytes, 2 * MIB);
    s_fail_sync.store(false, Relaxed);
    assert_eq!(ds.release(0, usize::MAX), 1024);
    assert_eq!(ds.ledger_snapshots()[0].budget.resident_dense_bytes, 0);

    // Streaming slots release only clears staging charge after confirmed sync().
    *d.parts[0].slots.lock().unwrap() = d.parts[0].be.alloc(3 * SLOT).unwrap();
    d.parts[0].acct.record_slots(3 * SLOT, d.parts[0].be.name());
    assert_eq!(d.ledger_snapshots()[0].budget.staging_bytes, base_stage + 3 * SLOT);
    fail_sync.store(true, Relaxed);
    d.free_stream_slots();
    assert_eq!(d.ledger_snapshots()[0].budget.staging_bytes, base_stage + 3 * SLOT);
    fail_sync.store(false, Relaxed);
    d.free_stream_slots();
    assert_eq!(d.ledger_snapshots()[0].budget.staging_bytes, base_stage);
}

#[test]
fn arena_acct_multi_device_shared_target_drafter_and_uma() {
    const MIB: usize = 1 << 20;
    let mut d = Dev { arena_override: Some(false), ..Dev::default() };
    d.parts.push(acct_part(0, Box::new(AcctStub::new("vulkan", false, false, 8 << 30, 8 << 30)), 16 * MIB, 16 * MIB));
    d.parts.push(acct_part(1, Box::new(AcctStub::new("vulkan", true, false, 4 << 30, 16 << 30)), 64 * MIB, 64 * MIB));

    // Target weights + shared output head + drafter weights on part 0 share one ledger.
    let target_w = vec![0u8; 4 * MIB];
    let shared_head = vec![1u8; 4 * MIB];
    let drafter_w = vec![2u8; 2 * MIB];
    let id_t = d.upload(&target_w, GgmlType::F32, 1, 4 * MIB / 4, 1.0).unwrap();
    let id_h1 = d.upload(&shared_head, GgmlType::F32, 1, 4 * MIB / 4, 1.0).unwrap();
    let id_h2 = d.upload(&shared_head, GgmlType::F32, 1, 4 * MIB / 4, 1.0).unwrap();
    let id_d = d.upload(&drafter_w, GgmlType::F32, 1, 2 * MIB / 4, 1.0).unwrap();
    assert_eq!(id_h1, id_h2);
    for id in [id_t, id_h1, id_d] { assert_eq!(gpu_of(id), 0); }

    // Overflow spills to part 1 (UMA) without mixing part 0 and part 1 ledgers.
    let spill = vec![3u8; 8 * MIB];
    let id_s = d.upload(&spill, GgmlType::F32, 1, 8 * MIB / 4, 1.0).unwrap();
    assert_eq!(gpu_of(id_s), 1);

    let slab1 = d.alloc_slab_on(1, &vec![4u8; 4096], None, 0, 0).unwrap();
    let snaps = d.ledger_snapshots();
    assert_eq!(snaps.len(), 2);
    assert!(!snaps[0].uma && snaps[1].uma);
    assert_eq!(snaps[0].budget.resident_dense_bytes, 10 * MIB);
    assert_eq!(snaps[1].budget.resident_dense_bytes, 8 * MIB + 4096);
    assert_eq!(snaps[0].external_pressure_bytes, 0);
    assert_eq!(snaps[1].external_pressure_bytes, 0);
    assert_eq!((snaps[1].host_pinned_bytes, snaps[1].host_mapped_bytes), (0, 0));
    drop(slab1);
    assert_eq!(d.ledger_snapshots()[1].budget.resident_dense_bytes, 8 * MIB);
}

#[test]
fn arena_acct_lent_restore_and_multi_gpu_load_on() {
    use std::sync::atomic::Ordering::Relaxed;
    const MIB: usize = 1 << 20;

    // 1. Lent-slot lifecycle on standalone (non-tier) Dev: lend -> lent_free -> restore,
    //    lend -> restore without lent_free (both success and htod failure), and forget_lent.
    let stub = AcctStub::new("hip", false, false, 1 << 30, 2 << 30);
    let fail_htod = stub.fail_htod.clone();
    let mut d = Dev { arena_override: Some(false), ..Dev::default() };
    d.parts.push(acct_part(0, Box::new(stub), 64 * MIB, 64 * MIB));
    let ex_a = vec![1u8; 4096];
    let id_a = d.upload_expert(0, &ex_a, GgmlType::F32, 1, 1024, 1.0).unwrap();
    d.ex.insert(ex_a.as_ptr() as usize, 0);
    d.exs.push((id_a, ex_a.as_ptr() as usize, 1, 1.0));
    assert_eq!(d.parts[0].bytes, 4096);
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, 2 * MIB);

    // lend keeps the Buf alive in `self.lent` (still charged); lent_free drops it (charge -> 0).
    let lent = d.lend(&[ex_a.as_slice()]);
    assert_eq!(lent.len(), 1);
    assert_eq!(d.parts[0].bytes, 0);
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, 2 * MIB);
    d.lent_free();
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, 0);

    // restore re-allocates and records the new standalone Buf once.
    let restored = unsafe { d.restore(&[]) };
    assert_eq!(restored, 4096);
    assert_eq!(d.parts[0].bytes, 4096);
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, 2 * MIB);

    // lend -> restore without lent_free, when htod fails: old Buf drops, new Buf drops, zero phantom charge.
    assert_eq!(d.lend(&[ex_a.as_slice()]).len(), 1);
    fail_htod.store(true, Relaxed);
    assert_eq!(unsafe { d.restore(&[]) }, 0);
    assert_eq!(d.parts[0].bytes, 0);
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, 0);
    fail_htod.store(false, Relaxed);

    // lend -> forget_lent drops owned Buf and removes its charge.
    let ex_b = vec![2u8; 4096];
    let id_b = d.upload_expert(0, &ex_b, GgmlType::F32, 1, 1024, 1.0).unwrap();
    d.ex.insert(ex_b.as_ptr() as usize, 0);
    d.exs.push((id_b, ex_b.as_ptr() as usize, 2, 1.0));
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, 2 * MIB);
    assert_eq!(d.lend(&[ex_b.as_slice()]).len(), 1);
    d.forget_lent();
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, 0);

    // 2. Multi-GPU #723 helpers: pick_group, upload_on_cached deduplication, reserve_scratch_on.
    let mut mg = Dev { arena_override: Some(false), ..Dev::default() };
    mg.parts.push(acct_part(0, Box::new(AcctStub::new("cuda", false, false, 8 << 30, 8 << 30)), 16 * MIB, 8 * MIB));
    mg.parts.push(acct_part(1, Box::new(AcctStub::new("cuda", false, false, 8 << 30, 8 << 30)), 16 * MIB, 16 * MIB));
    let w0 = vec![3u8; 4 * MIB];
    let w1_f16 = vec![4u8; 2 * MIB]; // expands to 4 MiB F32 on CUDA
    assert_eq!(mg.part_count(), 2);
    assert_eq!(mg.pick_group(4 * MIB), 0);
    let id0a = mg.upload_on_cached(0, &w0, GgmlType::F32, 1, MIB, 1.0).unwrap();
    let id0b = mg.upload_on_cached(0, &w0, GgmlType::F32, 1, MIB, 1.0).unwrap();
    assert_eq!(id0a, id0b);
    assert_eq!(mg.pick_group(6 * MIB), 1); // 4 MiB + 6 MiB > 8 MiB room on part 0
    let id1 = mg.upload_on_cached(1, &w1_f16, GgmlType::F16, 1, MIB, 1.0).unwrap();
    assert_eq!((gpu_of(id0a), gpu_of(id1)), (0, 1));
    let base_scr1 = mg.ledger_snapshots()[1].budget.prefill_scratch_bytes;
    mg.reserve_scratch_on(1, 3 * MIB);
    let snaps = mg.ledger_snapshots();
    assert_eq!(snaps[0].budget.resident_dense_bytes, 4 * MIB);
    assert_eq!(snaps[1].budget.resident_dense_bytes, 4 * MIB); // expanded F16 -> F32
    assert_eq!(snaps[1].budget.prefill_scratch_bytes, base_scr1 + 3 * MIB);
    assert_eq!((mg.parts[0].bytes, mg.parts[1].bytes), (4 * MIB, 2 * MIB));
}

#[test]
fn arena_acct_preserves_placement_decisions() {
    const MIB: usize = 1 << 20;
    // HIP: small non-F16 tensors pack into dense chunk; F16 and > DENSE_MAX fall back to upload_to;
    // Part.budget, Part.bytes, pick() and tensor IDs remain unchanged.
    let mut d = Dev { arena_override: Some(true), ..Dev::default() };
    d.parts.push(acct_part(0, Box::new(AcctStub::new("hip", false, false, 1 << 30, 2 << 30)), 64 * MIB, 64 * MIB));
    let small = vec![0u8; 4 * MIB];
    let f16 = vec![1u8; 2 * MIB];
    let huge = vec![2u8; DENSE_MAX + 4096];
    let id_small = d.upload(&small, GgmlType::F32, 1, 4 * MIB / 4, 1.0).unwrap();
    let id_f16 = d.upload(&f16, GgmlType::F16, 1, 2 * MIB / 2, 1.0).unwrap();
    let id_huge = d.upload(&huge, GgmlType::F32, 1, (DENSE_MAX + 4096) / 4, 1.0).unwrap();
    assert_eq!((id_small, id_f16, id_huge), (0, 1, 2));
    assert!(d.tensor(id_small).buf().is_view());
    assert!(!d.tensor(id_f16).buf().is_view());
    assert!(!d.tensor(id_huge).buf().is_view());
    // Legacy Part.bytes still counts CHUNK + raw f16.len() + huge.len() (unchanged policy),
    // even though budget (64 MiB) is already full before f16 and huge uploaded via upload_to.
    assert_eq!(d.parts[0].bytes, CHUNK + f16.len() + huge.len());
    assert_eq!(d.parts[0].budget, 64 * MIB);
    // Observational ledger reports exact expanded + HIP-rounded owned allocation bytes:
    // CHUNK (64 MiB) + 4 MiB (F16->F32) + 18 MiB (16 MiB + 4 KiB rounded up to 2 MiB).
    assert_eq!(d.ledger_snapshots()[0].budget.resident_dense_bytes, CHUNK + 4 * MIB + 18 * MIB);
}
#[test]
fn release_subtracts_exact_recorded_f16_charge_and_handles_mixed_and_arena() {
    const MIB: usize = 1 << 20;
    let empty = || Buf::new(0, 0, ());
    let make_dev = |arena_on: bool, budget: usize| {
        let mut d = Dev { arena_override: Some(arena_on), ..Dev::default() };
        d.parts.push(Part {
            index: 0, be: HipStub::new(), ts: vec![], x: empty(), y: empty(), stage: empty(),
            bytes: 0, budget, room: 0, device: 0, hits: 0, fills: 0,
            scr: Mutex::new(empty()), slots: Mutex::new(empty()),
            free_ts: Default::default(), arena: vec![], dense: None, acct: PartAcct::default(),
        });
        d
    };

    // 1. Standalone F16 expert (1024 B raw -> 2048 B expanded F32): release must subtract 1024 B, not 2048 B.
    let mut d = make_dev(false, 64 * MIB);
    let f16_only = vec![1u8; 1024];
    let id_f16 = d.upload_expert(0, &f16_only, GgmlType::F16, 16, 32, 1.0).unwrap();
    assert_eq!(d.tensor(id_f16).ty, GgmlType::F32);
    assert_eq!(d.tensor(id_f16).bytes(), 2048);
    assert_eq!(d.parts[0].bytes, 1024);
    d.ex.insert(f16_only.as_ptr() as usize, 0);
    d.exs.push((id_f16, f16_only.as_ptr() as usize, 1, 1.0));
    assert_eq!(d.release(0, usize::MAX), 1024);
    assert_eq!(d.parts[0].bytes, 0);
    assert_eq!(d.slot_charges.len(), 0);
    // Repeated release must be a no-op.
    assert_eq!(d.release(0, usize::MAX), 0);
    assert_eq!(d.parts[0].bytes, 0);

    // 2. Mixed F16 + F32 standalone allocations: releasing only the older F16 expert must NOT
    //    silently undercount the surviving F32 expert's charge.
    let mut dm = make_dev(false, 64 * MIB);
    let f16_old = vec![2u8; 1024]; // charges 1024 B, expands to 2048 B F32
    let f32_new = vec![3u8; 2048]; // charges 2048 B, stays 2048 B F32
    let id_old = dm.upload_expert(0, &f16_old, GgmlType::F16, 16, 32, 1.0).unwrap();
    let id_new = dm.upload_expert(0, &f32_new, GgmlType::F32, 16, 32, 1.0).unwrap();
    assert_eq!(dm.parts[0].bytes, 3072);
    dm.ex.insert(f16_old.as_ptr() as usize, 0);
    dm.exs.push((id_old, f16_old.as_ptr() as usize, 1, 1.0));
    dm.ex.insert(f32_new.as_ptr() as usize, 1);
    dm.exs.push((id_new, f32_new.as_ptr() as usize, 2, 1.0));
    assert_eq!(dm.release(0, 1024), 1024);
    assert_eq!(dm.parts[0].bytes, 2048, "surviving F32 charge must remain exact");
    assert_eq!(dm.release(0, usize::MAX), 2048);
    assert_eq!(dm.parts[0].bytes, 0);

    // 3. Shared HIP arena chunk + standalone F16 + deduplicated upload + pinned chunk retention.
    let mut da = make_dev(true, 128 * MIB);
    let a1 = vec![4u8; 4 * MIB];
    let a2 = vec![5u8; 4 * MIB];
    let f16_s = vec![6u8; 1024];
    let ida1 = da.upload_expert(0, &a1, GgmlType::F32, 1, 4 * MIB / 4, 1.0).unwrap();
    let ida2 = da.upload_expert(0, &a2, GgmlType::F32, 1, 4 * MIB / 4, 1.0).unwrap();
    let idfs = da.upload_expert(0, &f16_s, GgmlType::F16, 16, 32, 1.0).unwrap();
    // Deduplicated upload via upload() must not double-charge or allocate a second slot.
    let dense_w = vec![7u8; 1024];
    let dw1 = da.upload(&dense_w, GgmlType::F16, 16, 32, 1.0).unwrap();
    let dw2 = da.upload(&dense_w, GgmlType::F16, 16, 32, 1.0).unwrap();
    assert_eq!(dw1, dw2);
    assert_eq!(da.parts[0].bytes, CHUNK + 2048);

    da.ex.insert(a1.as_ptr() as usize, 0);
    da.exs.push((ida1, a1.as_ptr() as usize, 1, 1.0));
    da.ex.insert(a2.as_ptr() as usize, 1);
    da.exs.push((ida2, a2.as_ptr() as usize, 2, 1.0));
    da.ex.insert(f16_s.as_ptr() as usize, 2);
    da.exs.push((idfs, f16_s.as_ptr() as usize, 3, 1.0));

    // Pin one expert inside the shared chunk: chunk must stay alive, only standalone F16 releases.
    da.pinned.insert(a1.as_ptr() as usize);
    assert_eq!(da.release(0, usize::MAX), 1024);
    assert_eq!(da.parts[0].bytes, CHUNK + 1024);
    da.pinned.remove(&(a1.as_ptr() as usize));
    // Releasing remaining unpinned chunk frees the whole 64 MiB chunk once (not 8 MiB or 2x).
    assert_eq!(da.release(0, usize::MAX), CHUNK);
    assert_eq!(da.parts[0].bytes, 1024); // dense_w stays resident
    assert_eq!(da.release(0, usize::MAX), 0);
    assert_eq!(da.parts[0].bytes, 1024);
}
#[test]
fn stage_range_only_joins_adjacent_bytes_in_the_same_block() {
    let a: Vec<u8> = (0..100).collect();
    let mut copies = vec![];
    stage_range(&mut copies, &a[..10], 0, Some(&a));
    stage_range(&mut copies, &a[10..20], 10, Some(&a));
    stage_range(&mut copies, &a[20..30], 20, Some(&a));
    stage_range(&mut copies, &a[40..50], 30, Some(&a)); // promoted expert
    stage_range(&mut copies, &a[50..60], 48, Some(&a)); // alignment padding
    stage_range(&mut copies, &a[60..70], 58, Some(&a[..60])); // outside block
    stage_range(&mut copies, &a[70..80], 68, None);
    assert_eq!(copies, [(&a[..30], 0), (&a[40..50], 30), (&a[50..60], 48), (&a[60..70], 58), (&a[70..80], 68)]);
}
