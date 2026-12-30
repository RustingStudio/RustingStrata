//! The paged KV streaming runtime (`KvRuntime`) end to end on Vulkan: the real `KvPool::stream_in` copies a host-store
//! page into a layer's ring slot, the real `KvBus::page_table` encodes the resident + streamed pages, and the paged
//! prefill kernel reads them through that table ‒ closing the loop the isolated `tests/kv_paged.rs` manual-fill tests
//! left open (those hand-built the pool/ring buffers and the page table; this drives the real components). Small
//! buffers + a tiny model shape, since Ember uses ~12GB of the only GPU. q8 K / q8 V, the paged cache's target mode.
mod common;
use common::{down, up};
use rusting_strata::backend::Backend;
use rusting_strata::kv_runtime::KvRuntime;

/// Force the q8 KV mode around `paged_backend_new` (the backend reads `STRATA_KV_K`/`STRATA_KV_V` at
/// construction), removing them again whichever way it goes — an early SKIP must not leak the vars into the
/// later tests of the process. Call under `gpu_lock` (the env race the kv_paged tests hit; see memory #100).
fn q8_paged_backend() -> anyhow::Result<Box<dyn Backend>> {
    unsafe { std::env::set_var("STRATA_KV_K", "q8"); std::env::set_var("STRATA_KV_V", "q8"); }
    let r = common::paged_backend_new();
    unsafe { std::env::remove_var("STRATA_KV_K"); std::env::remove_var("STRATA_KV_V"); }
    r
}

/// Force split K/V modes around `paged_backend_new` (the backend reads `STRATA_KV_K`/`STRATA_KV_V` at construction),
/// removing them again whichever way it goes. Call under `gpu_lock`.
fn mixed_paged_backend(k: &str, v: &str) -> anyhow::Result<Box<dyn Backend>> {
    unsafe { std::env::set_var("STRATA_KV_K", k); std::env::set_var("STRATA_KV_V", v); }
    let r = common::paged_backend_new();
    unsafe { std::env::remove_var("STRATA_KV_K"); std::env::remove_var("STRATA_KV_V"); }
    r
}

#[test]
fn kv_runtime_streams_pages_and_paged_prefill_reads_them() {
    if std::env::var("STRATA_TEST_BACKEND").as_deref() == Ok("hip") {
        eprintln!("SKIP: ink_attn_prefill_paged requires the Vulkan inkling2 paged prefill kernel");
        return;
    }
    // Serialize + force the q8 KV mode around Vk::new (the env race the kv_paged tests hit; see memory #100).
    let _gpu = common::gpu_lock();
    let vk = match q8_paged_backend() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: paged backend unavailable: {e:#}"); return; }
    };
    let g: &dyn Backend = &*vk;

    // One layer, 2 pool slots, a 4-page ring slot, page_size 4, hd 64, nkv 1, nh 1, a 2-page (8-cell) context. Page 0
    // will be resident (pool slot), page 1 streams (host store -> ring slot). nt query tokens at positions 0..nt-1, so
    // the last token's keys span both pages.
    let (n_layers, n_slots, n_ring, page_size, n_pages, hd, nkv, nh, nt) =
        (1usize, 2usize, 4usize, 4usize, 2usize, 64usize, 1usize, 1usize, 8usize);
    let (pos, nr, ext) = (0usize, 0usize, 0usize);
    let k_row = hd + hd / 16;   // q8 row: hd i8 + hd/32 f16 scales = 68 bytes at hd 64
    let v_row = k_row;
    let n_kv = n_pages * page_size;   // 8

    // The q8 row of a constant decoded value: hd i8 bytes of `iv` + hd/32 f16 1.0 scales (0x00 0x3C), so every value
    // decodes to rh(iv * 1.0) = iv. Page 0 decodes to 1.0, page 1 to 2.0.
    let mut row_1: Vec<u8> = vec![1u8; hd];
    let mut row_2: Vec<u8> = vec![2u8; hd];
    for _ in 0..hd / 32 {
        row_1.push(0x00); row_1.push(0x3C);
        row_2.push(0x00); row_2.push(0x3C);
    }
    assert_eq!(row_1.len(), k_row);
    let page_1: Vec<u8> = (0..page_size).flat_map(|_| row_2.iter().map(|x| *x)).collect();   // page_size rows of 2.0
    let page_0: Vec<u8> = (0..page_size).flat_map(|_| row_1.iter().map(|x| *x)).collect();   // page_size rows of 1.0
    assert_eq!(page_1.len(), page_size * k_row);

    // The runtime + the device pool.
    let mut rt = KvRuntime::new(g, n_layers, n_slots, 0, n_ring, 2, page_size, k_row, v_row, n_pages, k_row + v_row).unwrap();

    // Stage page 1 in the host store (K then V), the page that will stream in.
    rt.pool.write_host(0, false, 1, &page_1).unwrap();
    rt.pool.write_host(0, true, 1, &page_1).unwrap();

    // A ubatch that writes page 0's cells (so page 0 becomes resident) and attends the whole context. prepare places
    // page 0 in a free pool slot + finds page 1 non-resident (it streams) + assigns its ring index + queues the job.
    let written: Vec<usize> = (0..page_size).collect();             // page 0's cells 0..page_size
    let attended: Vec<usize> = (0..n_kv).collect();                 // the whole context
    let (victims, _, streamed) = rt.prepare(&written, &attended).unwrap();
    assert!(victims.is_empty(), "no page should be evicted with 2 slots and 1 written page");
    assert!(streamed, "page 1 is not resident, so it streams");
    assert_eq!(rt.synced(), true);

    // Page 0 is now resident; fill its pool slot (K and V) with the 1.0 pattern, where the paged kernel will read it.
    let slot = rt.stream.slot_of(0);
    assert!(slot >= 0, "page 0 should be resident after prepare");
    let slot = slot as usize;
    let at = slot * page_size * k_row;
    g.put(&page_0, rt.pool.pool_k_buf(0), at).unwrap();
    g.put(&page_0, rt.pool.pool_v_buf(0), at).unwrap();

    // Stream the queud job: host page 1 -> the layer's ring slot, on the copy queue; mark the layer ready.
    rt.stream_copies(g).unwrap();

    // The page table the paged kernel reads: page 0 resident (its pool slot >= 0), page 1 streamed (-1 - ring).
    let table_host = rt.page_table(n_kv);
    assert_eq!(table_host.len(), n_pages);
    assert_eq!(table_host[0], slot as i32);          // page 0 resident at its pool slot
    assert_eq!(table_host[1], -1);                   // page 1 streamed at ring 0 => -1 - 0

    // The paged prefill: causal query tokens at positions pos..pos+nt-1 over the pool + ring through the page table.
    let q_host: Vec<f32> = (0..nt * nh * hd).map(|_| 1.0f32).collect();
    let sink_host: Vec<f32> = vec![0.0f32; nt * nh];
    let gate_host: Vec<f32> = vec![0.0f32; nt * nh * hd];   // sigmoid(0) = 1/2
    let r_host: Vec<f32> = vec![0.0f32; 4];                 // dummies: nr = 0 and ext = 0, so neither is read
    let bias_host: Vec<f32> = vec![0.0f32; 4];
    let (table, qb, sinkb, gateb, rb, biasb) =
        (up(g, &table_host), up(g, &q_host), up(g, &sink_host), up(g, &gate_host), up(g, &r_host), up(g, &bias_host));
    let out = g.zeros::<f32>(nt * nh * hd).unwrap();

    g.ink_attn_prefill_paged(qb.addr(), rb.addr(), sinkb.addr(), gateb.addr(),
                             rt.pool.pool_k_buf(0).addr(), rt.pool.pool_v_buf(0).addr(),
                             rt.pool.ring_k_buf(0).addr(), rt.pool.ring_v_buf(0).addr(),
                             table.addr(), biasb.addr(), out.addr(),
                             pos, nt, nh, nkv, hd, nr, ext, page_size).unwrap();
    g.sync().unwrap();
    let got = down::<f32>(g, &out);

    // The reference per query token: the online softmax over the keys 0..pos+t plus the virtual sink (logit 0, value
    // 0), times the gate-sigmoid. Key kp's K and V decode to 1.0 (kp < page_size, the resident pool page) or 2.0 (after,
    // the streamed ring page), q is all ones, so the logit is hd * kval / sqrt(hd).
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut want = vec![0.0f32; nt * nh * hd];
    for t in 0..nt {
        let q_pos = pos + t;
        let mut logits: Vec<f32> = vec![0.0f32];   // virtual sink logit 0
        let mut vals: Vec<f32> = vec![0.0f32];    // virtual sink value 0
        for kp in 0..=q_pos {
            let kval = if kp < page_size { 1.0f32 } else { 2.0f32 };
            logits.push((hd as f32) * kval * scale);
            vals.push(kval);
        }
        let m = logits.iter().fold(-3.0e38f32, |a, b| f32::max(a, *b));
        let ps: Vec<f32> = logits.iter().map(|x| (*x - m).exp()).collect();
        let l: f32 = ps.iter().sum();
        let num: f32 = ps.iter().zip(vals.iter()).map(|(p, v)| *p * *v).sum();
        let o = num / l * 0.5;   // sigmoid(gate = 0)
        for d in 0..nh * hd { want[t * nh * hd + d] = o; }
    }

    let worst = got.iter().zip(want.iter()).map(|(a, b)| (*a - *b).abs()).fold(0.0f32, f32::max);
    assert!(worst < 1e-3,
        "paged prefill over the streamed runtime off by {worst} (table {table_host:?}): got {:?}, want {:?}",
        &got, &want);

    // Release the layer's slot (the attention read it): free for a later ubatch.
    rt.release(0);
    assert!(rt.bus.is_consumed(0));
}

#[test]
fn kv_writeback_evicted_page_streams_back_with_its_values() {
    // The eviction write-back + the write-back-before-stream-in ordering, on a 2-page context with a single pool slot:
    // page 0 is resident, then a ubatch writes page 1 (evicting page 0) **and** attends page 0, so page 0 is both
    // evicted (its KV must reach the host store) + attended-but-non-resident (it streams host->ring). Without the
    // write-back landing before the stream-in reads the host store, the ring would get zeroed bytes. Small buffers,
    // q8 K / q8 V (the paged cache's target mode), serialized around Vk::new like the test above.
    let _gpu = common::gpu_lock();
    let vk = match q8_paged_backend() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: paged backend unavailable: {e:#}"); return; }
    };
    let g: &dyn Backend = &*vk;

    // One layer, a single pool slot (so writing a second page evicts the first), a 4-page ring slot, page_size 4, hd 64,
    // a 2-page (8-cell) context.
    let (n_layers, n_slots, n_ring, page_size, n_pages, hd) = (1usize, 1usize, 4usize, 4usize, 2usize, 64usize);
    let k_row = hd + hd / 16;   // q8 row: hd i8 + hd/32 f16 scales = 68 bytes at hd 64
    let v_row = k_row;
    let n_kv = n_pages * page_size;   // 8

    // Page 0's pattern: page_size rows that decode to 1.0 (hd i8 bytes of 1 + hd/32 f16 1.0 scales). Distinct from the
    // zeroed ring a missing write-back would leave, so the byte comparison below is meaningful.
    let mut row_1: Vec<u8> = vec![1u8; hd];
    for _ in 0..hd / 32 { row_1.push(0x00); row_1.push(0x3C); }
    assert_eq!(row_1.len(), k_row);
    let page_0: Vec<u8> = (0..page_size).flat_map(|_| row_1.iter().map(|x| *x)).collect();
    assert_eq!(page_0.len(), page_size * k_row);

    let mut rt = KvRuntime::new(g, n_layers, n_slots, 0, n_ring, 2, page_size, k_row, v_row, n_pages, k_row + v_row).unwrap();

    // Ub 1: write page 0 (it becomes resident in the single slot) + attend page 0. No eviction (one written page, one
    // slot). Then fill the pool slot (K and V) with page_0's pattern, where the write-back will read it from.
    let written0: Vec<usize> = (0..page_size).collect();
    let attended0: Vec<usize> = (0..page_size).collect();
    let (victims0, _, _) = rt.prepare(&written0, &attended0).unwrap();
    assert!(victims0.is_empty(), "one written page + one slot: nothing evicted");
    let slot = rt.stream.slot_of(0);
    assert!(slot >= 0, "page 0 resident after ub 1");
    let slot = slot as usize;
    let at = slot * page_size * k_row;
    g.put(&page_0, rt.pool.pool_k_buf(0), at).unwrap();
    g.put(&page_0, rt.pool.pool_v_buf(0), at).unwrap();
    g.sync().unwrap();

    // Ub 2: write page 1 (needs the slot -> evicts page 0, the LRU victim) + attend the whole context (pages 0 + 1).
    // Page 0 is now both evicted + attended-but-non-resident: it streams back host->ring, + its write-back must land
    // first. Page 1 is assigned to page 0's old slot, but its KV is not written until an attention runs (none here), so
    // the slot still holds page_0's rows for the write-back to read.
    let written1: Vec<usize> = (page_size..n_kv).collect();   // page 1's cells
    let attended1: Vec<usize> = (0..n_kv).collect();          // pages 0 + 1
    let (victims1, _, streamed1) = rt.prepare(&written1, &attended1).unwrap();
    assert_eq!(victims1.len(), 1);
    assert_eq!(victims1[0].0, 0, "page 0 is the evicted victim");
    assert_eq!(victims1[0].1, slot, "from the single pool slot");
    assert!(streamed1, "page 0 is non-resident, so it streams back");
    assert!(!rt.stream.is_resident(0), "page 0 evicted");
    assert!(rt.stream.is_resident(1), "page 1 placed in the freed slot");

    // Write page 0's pool slot -> host store (K+V, synchronous dtoh), then stream it host->ring. The dtoh lands before
    // stream_copies queues the stream-in, so the ring reads the written-back bytes, not zeroed ones.
    rt.write_back(g, &victims1).unwrap();
    assert!(rt.stream.is_saved(0), "page 0 saved: the host store holds its KV after the write-back");
    rt.stream_copies(g).unwrap();
    g.sync().unwrap();

    // Verify the ring slot's page 0 (ring index 0) holds page_0's pattern: copy the ring buffer's page 0 back to the
    // host + compare the raw bytes (K then V).
    let mut got_k: Vec<u8> = vec![0u8; page_size * k_row];
    g.dtoh(rt.pool.ring_k_buf(0), 0, &mut got_k).unwrap();
    assert_eq!(got_k, page_0, "the ring slot's page 0 K holds the evicted page's written-back values");
    let mut got_v: Vec<u8> = vec![0u8; page_size * v_row];
    g.dtoh(rt.pool.ring_v_buf(0), 0, &mut got_v).unwrap();
    assert_eq!(got_v, page_0, "the ring slot's page 0 V holds the evicted page's written-back values");

    // The host store holds page 0's KV too (the write-back landed there before the stream-in read it).
    let mut host_k: Vec<u8> = vec![0u8; page_size * k_row];
    rt.pool.read_host(0, false, 0, &mut host_k).unwrap();
    assert_eq!(host_k, page_0, "the host store holds page 0's write-back");

    rt.release(0);
}

#[test]
fn kv_reload_evicted_page_keeps_its_cells_on_repromote() {
    // The re-promotion load ‒ the counterpart of the eviction write-back ‒ on a single-slot context: page 0's cell 0 is
    // written, page 0 is evicted (its KV written back to the host store), + a later ubatch writes page 0's cell 1, which
    // re-promotes page 0 into a pool slot. Without the load, the slot's cells the ubatch does not rewrite (cell 0) hold
    // the previous occupant's stale rows; with it, `load_page` restores them from the host store, so cell 0's original
    // value survives alongside the new cell 1. The slot is first filled with a distinct stale pattern so the reload's
    // effect is observable (a stale row that happened to equel the restored one would not detect its absence). Small
    // buffers, q8 K / q8 V, serialized around Vk::new like the tests above.
    let _gpu = common::gpu_lock();
    let vk = match q8_paged_backend() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: paged backend unavailable: {e:#}"); return; }
    };
    let g: &dyn Backend = &*vk;

    // One layer, a single pool slot (so writing a second page evicts the first), a 4-page ring slot, page_size 4, hd 64,
    // a 2-page (8-cell) context.
    let (n_layers, n_slots, n_ring, page_size, n_pages, hd) = (1usize, 1usize, 4usize, 4usize, 2usize, 64usize);
    let k_row = hd + hd / 16;   // q8 row: hd i8 + hd/32 f16 scales = 68 bytes at hd 64
    let v_row = k_row;
    let n_kv = n_pages * page_size;   // 8

    // Distinct per-cell patterns: q8 rows that decode to 1.0 (cell 0), 2.0 (cell 1), 3.0 (the stale occupant).
    let mut row_1: Vec<u8> = vec![1u8; hd];
    let mut row_2: Vec<u8> = vec![2u8; hd];
    let mut row_3: Vec<u8> = vec![3u8; hd];
    for _ in 0..hd / 32 {
        row_1.push(0x00); row_1.push(0x3C);
        row_2.push(0x00); row_2.push(0x3C);
        row_3.push(0x00); row_3.push(0x3C);
    }
    assert_eq!(row_1.len(), k_row);
    let page_3: Vec<u8> = (0..page_size).flat_map(|_| row_3.iter().map(|x| *x)).collect();   // the stale occupant's page

    let mut rt = KvRuntime::new(g, n_layers, n_slots, 0, n_ring, 2, page_size, k_row, v_row, n_pages, k_row + v_row).unwrap();

    // Ub 1: write page 0's cell 0 (it becomes resident in the single slot) + attend it. No eviction, no reload (page 0
    // is first-time, not saved). Then put the 1.0 pattern into the slot's cell 0 (K + V), where the paged store writes
    // the written cell's KV.
    let written0: Vec<usize> = vec![0];
    let attended0: Vec<usize> = vec![0];
    let (victims0, reloads0, _) = rt.prepare(&written0, &attended0).unwrap();
    assert!(victims0.is_empty(), "one written page + one slot: nothing evicted");
    assert!(reloads0.is_empty(), "page 0 is first-time (not saved): no reload");
    g.put(&row_1, rt.pool.pool_k_buf(0), 0).unwrap();
    g.put(&row_1, rt.pool.pool_v_buf(0), 0).unwrap();
    g.sync().unwrap();

    // Ub 2: write page 1 (needs the slot -> evicts page 0, the LRU victim). Page 0 is dirty, so the write-back saves it
    // to the host store. Then fill the slot with the stale 3.0 pattern (page 1's KV), so the slot's rows differ from
    // page 0's + the reload in ub 3 is observable. Page 1 alone is attended, so nothing streams (this tests the load,
    // not the ring).
    let written1: Vec<usize> = (page_size..n_kv).collect();
    let attended1: Vec<usize> = (page_size..n_kv).collect();
    let (victims1, _, _) = rt.prepare(&written1, &attended1).unwrap();
    assert_eq!(victims1.len(), 1);
    assert_eq!(victims1[0].0, 0, "page 0 is the evicted victim");
    rt.write_back(g, &victims1).unwrap();   // page 0's slot (cell 0 = 1.0) -> the host store
    assert!(rt.stream.is_saved(0), "page 0 saved: the host store holds its KV");
    g.put(&page_3, rt.pool.pool_k_buf(0), 0).unwrap();
    g.put(&page_3, rt.pool.pool_v_buf(0), 0).unwrap();
    g.sync().unwrap();

    // Ub 3: write page 0's cell 1 again, re-promoting page 0. prepare evicts page 1 + re-assigns page 0 to the slot,
    // capturing the reload (page 0 was saved). write_back puts page 1's stale KV into the host store (freeing its slot
    // for reuse); then load_page restores page 0's KV (cell 0 = 1.0) from the host store into the slot, overwriting the
    // stale rows. The paged store then writes the new cell 1 on top.
    let written2: Vec<usize> = vec![1];
    let attended2: Vec<usize> = vec![1];
    let (victims2, reloads2, _) = rt.prepare(&written2, &attended2).unwrap();
    assert_eq!(victims2.len(), 1);
    assert_eq!(victims2[0].0, 1, "page 1 is evicted to make room for page 0");
    assert_eq!(reloads2.len(), 1);
    assert_eq!(reloads2[0].0, 0, "page 0 is the re-promoted saved page");
    rt.write_back(g, &victims2).unwrap();   // page 1's stale KV -> the host store, before its slot is reused
    rt.load_page(g, &reloads2).unwrap();   // page 0's KV (cell 0 = 1.0) host -> slot, restoring cell 0
    g.put(&row_2, rt.pool.pool_k_buf(0), k_row).unwrap();
    g.put(&row_2, rt.pool.pool_v_buf(0), v_row).unwrap();
    g.sync().unwrap();

    // The slot holds cell 0's original 1.0 (restored by the load) alongside the new cell 1's 2.0 ‒ what the paged
    // attention reads. Without the load, cell 0 would still be the stale 3.0. Read the page back + compare the rows.
    let mut got_k: Vec<u8> = vec![0u8; page_size * k_row];
    g.dtoh(rt.pool.pool_k_buf(0), 0, &mut got_k).unwrap();
    assert_eq!(&got_k[0..k_row], &row_1[..], "cell 0's K holds its original value (restored by the load)");
    assert_eq!(&got_k[k_row..2 * k_row], &row_2[..], "cell 1's K holds the new value");
    let mut got_v: Vec<u8> = vec![0u8; page_size * v_row];
    g.dtoh(rt.pool.pool_v_buf(0), 0, &mut got_v).unwrap();
    assert_eq!(&got_v[0..v_row], &row_1[..], "cell 0's V holds its original value (restored by the load)");
    assert_eq!(&got_v[v_row..2 * v_row], &row_2[..], "cell 1's V holds the new value");

    rt.release(0);
}
/// The decode resident budget's warm-up + demotion, on Vulkan: a prefill under the small cap leaves its early pages
/// evicted (saved, host store holding their patterns); a decode ubatch promotes the previous ubatch's attended cold
/// pages into the decode budget's free slots (host->pool loads the patterns back), so a layer's table over that set
/// streams zero ring copies; and the next prefill demotes the warm-up pages above its cap without leaking or
/// corrupting slots. This is the `--kv-resident-mib-decode` story end to end on the real components.
#[test]
fn decode_budget_promotes_warms_the_pool_then_prefill_demotes() {
    let _gpu = common::gpu_lock();
    let vk = match common::paged_backend_new() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: paged backend unavailable: {e:#}"); return; }
    };
    let g: &dyn Backend = &*vk;

    // One layer, prefill cap 1 slot, decode cap 4 (the pool is sized to the larger), a 2-page ring, page_size 4,
    // a 4-page (16-cell) context, q8 rows at hd 64.
    let (n_layers, n_slots, n_slots_decode, n_ring, page_size, n_pages, hd) =
        (1usize, 1usize, 4usize, 2usize, 4usize, 4usize, 64usize);
    let k_row = hd + hd / 16;
    let v_row = k_row;
    let n_kv = n_pages * page_size;
    let mut rt = KvRuntime::new(g, n_layers, n_slots, n_slots_decode, n_ring, 2, page_size, k_row, v_row, n_pages, k_row + v_row).unwrap();
    assert_eq!(rt.stream.n_slots, 4, "the pool is sized to the larger budget");
    assert_eq!(rt.stream.active_cap(), 1, "the active cap starts at the prefill budget");

    // Each page's pattern: K bytes of 0x30 + page, V bytes of 0x80 + page (distinct per page, so a misaddressed
    // copy is caught).
    let pat = |fill: u8| vec![fill; page_size * k_row];
    let (pat_k, pat_v) = ((0..n_pages).map(|pg| pat(0x30 + pg as u8)).collect::<Vec<_>>(),
                           (0..n_pages).map(|pg| pat(0x80 + pg as u8)).collect::<Vec<_>>());

    // Prefill pages 0..3 one by one under the cap of 1: each placement evicts the previous (dirty -> saved -> its
    // pattern writes back to the host store). After each, fill the resident page's pool slot with its pattern, where
    // the next eviction's write-back reads it from.
    for pg in 0..n_pages {
        let written: Vec<usize> = (pg * page_size..(pg + 1) * page_size).collect();
        let (victims, reloades) = rt.place(&written, false).unwrap();
        rt.write_back(g, &victims).unwrap();
        rt.load_page(g, &reloades).unwrap();
        let slot = rt.stream.slot_of(pg);
        assert!(slot >= 0, "page {pg} resident after its placement");
        let at = slot as usize * page_size * k_row;
        g.put(&pat_k[pg], rt.pool.pool_k_buf(0), at).unwrap();
        g.put(&pat_v[pg], rt.pool.pool_v_buf(0), at).unwrap();
        g.sync().unwrap();
        assert_eq!(rt.stream.resident_count(), 1, "prefill never exceeds its cap");
    }
    assert!(rt.stream.is_saved(0) && rt.stream.is_saved(1) && rt.stream.is_saved(2),
        "the evicted pages are saved: the host store holds their patterns");

    // Decode ub 1: the previous ubatch's layers attended the whole context (seeded as the real layer loop would have
    // recorded it); the decode placement promotes the cold pages (0..2, the host store holds them) into the decode
    // budget's free slots, host->pool.
    *rt.prev_attended.borrow_mut() = (0..n_kv).collect::<Vec<_>>();
    let written: Vec<usize> = (3 * page_size..n_kv).collect();   // the decode step writes the last page's cells
    let (victims, reloades) = rt.place(&written, true).unwrap();
    assert_eq!(rt.last_promotes, 3, "the three cold pages promote into the decode budget's free slots");
    assert!(rt.stream.is_resident(0) && rt.stream.is_resident(1) && rt.stream.is_resident(2));
    rt.write_back(g, &victims).unwrap();
    rt.load_page(g, &reloades).unwrap();
    g.sync().unwrap();

    // The promoted slots hold the host store's patterns (the load landed the right bytes at the right slots).
    for pg in 0..3 {
        assert!(rt.stream.is_resident(pg));
        let slot = rt.stream.slot_of(pg) as usize;
        let mut got_k = vec![0u8; page_size * k_row];
        let mut got_v = vec![0u8; page_size * v_row];
        g.dtoh(rt.pool.pool_k_buf(0), slot * page_size * k_row, &mut got_k).unwrap();
        g.dtoh(rt.pool.pool_v_buf(0), slot * page_size * v_row, &mut got_v).unwrap();
        assert_eq!(got_k, pat_k[pg], "page {pg}'s promoted K slot holds the wrong bytes");
        assert_eq!(got_v, pat_v[pg], "page {pg}'s promoted V slot holds the wrong bytes");
    }

    // A layer's table over the promoted set: every attended page is resident, so zero ring copies ‒ the warm-up's
    // goal (before it, these pages streamed over PCIe every token).
    let table = rt.layer_table(g, 0, &(0..n_kv).collect::<Vec<_>>(), n_kv).unwrap();
    assert_eq!(rt.last_jobs.get(), 0, "the warm-up leaves zero ring copies for the attended set");
    for pg in 0..n_pages {
        assert_eq!(table[pg], rt.stream.slot_of(pg), "page {pg}'s table entry is its pool slot");
    }

    // A second decode step: the same attended set, still all resident ‒ zero copies again (no re-promotion churn).
    let (victims2, reloades2) = rt.place(&written, true).unwrap();
    assert!(victims2.is_empty() && reloades2.is_empty(), "the warm pages neither evict nor reload");
    assert_eq!(rt.last_promotes, 0, "nothing left to promote");
    let _ = rt.layer_table(g, 0, &(0..n_kv).collect::<Vec<_>>(), n_kv).unwrap();
    assert_eq!(rt.last_jobs.get(), 0, "still zero ring copies");

    // The next prefill: the cap drops back to 1 and the warm-up pages above it demote (their slots free, the pages
    // cold); the written page (page 3) stays. Its pool slot's bytes are untouched (no corruption).
    let (victims3, _) = rt.place(&written, false).unwrap();
    rt.write_back(g, &victims3).unwrap();
    assert_eq!(victims3.len(), 3, "the three warm-up pages demote above the prefill cap");
    assert!(!rt.stream.is_resident(0) && !rt.stream.is_resident(1) && !rt.stream.is_resident(2));
    assert!(rt.stream.is_resident(3), "the written page stays");
    assert_eq!(rt.stream.resident_count(), 1, "prefill respects its cap again");
    assert!(rt.stream.is_resident(3));
    let slot3 = rt.stream.slot_of(3) as usize;
    let mut got_k = vec![0u8; page_size * k_row];
    g.dtoh(rt.pool.pool_k_buf(0), slot3 * page_size * k_row, &mut got_k).unwrap();
    assert_eq!(got_k, pat_k[3], "the kept page's slot is untouched by the demotion");
    // The freed slots are usable again: another prefill placement evicts nothing and leaks nothing.
    let (victims4, _) = rt.place(&written, false).unwrap();
    assert!(victims4.is_empty(), "the written page is resident: no eviction, no leak");
}

/// The bank collision the PR's scan bot flagged, in the bulk mode (`stream_copies` queues every layer's stream-ins in
/// one pass and the attentions run afterwards): same-parity layers overwrite each other. The banks ping-pong by layer
/// parity (`ring_k_base[pl]` is bank `pl % n_banks`) and every layer streams the same pages at the same ring indices,
/// so L0 and L2 write the same slot with different bytes — the host store is per layer. The production callers
/// (`gpu_model`, Inkling 2) interleave instead — each layer streams just before its own attention (`layer_table`) —
/// so they run on the ping-pong pair; this test guards the `n_banks` machinery for bulk callers, which must pass
/// `n_layers`.
///
/// Four full-attention layers, ONE pool slot (placing two written pages evicts one, so the eviction is real and its
/// victim streams back), three pages, every layer attending the whole context. Each layer's KV decodes to a distinct
/// constant (layer 0 -> 1.0, 1 -> 2.0, 2 -> 3.0, 3 -> 4.0) in its own pool slot AND in the host store, so a layer that
/// reads its own pages produces that constant's output and one reading a neighbour's produces the neighbour's.
/// Vulkan and HIP (`ink_attn_prefill_paged` exists on both).
#[test]
fn kv_runtime_all_layers_at_once_keep_their_own_ring_bank() {
    let _gpu = common::gpu_lock();
    let be = match q8_paged_backend() {
        Ok(b) => b,
        Err(e) => { eprintln!("SKIP: no device: {e:#}"); return; }
    };
    let g: &dyn Backend = &*be;

    let (n_layers, n_slots, n_ring, page_size, n_pages, hd, nkv, nh) =
        (4usize, 1usize, 2usize, 4usize, 3usize, 64usize, 1usize, 1usize);
    let (nt, nr, ext) = (1usize, 0usize, 0usize);
    let n_kv = n_pages * page_size;             // 12
    let pos = n_kv - 1;                         // the one query token sees all 12 keys
    let k_row = hd + hd / 16;                   // the q8 row at hd 64: 68 bytes

    // The q8 row of a constant decoded value: hd i8 bytes of `iv` + hd/32 f16 1.0 scales (0x00 0x3C).
    let row = |iv: u8| -> Vec<u8> {
        let mut r = vec![iv; hd];
        for _ in 0..hd / 32 { r.push(0x00); r.push(0x3C); }
        assert_eq!(r.len(), k_row);
        r
    };
    let page_of_value = |v: &[u8]| -> Vec<u8> { (0..page_size).flat_map(|_| v.iter().map(|x| *x)).collect() };
    let val = |l: usize| (l + 1) as f32;        // layer l's KV decodes to l + 1

    let mut rt = KvRuntime::new(g, n_layers, n_slots, 0, n_ring, n_layers, page_size, k_row, k_row, n_pages, k_row + k_row).unwrap();

    // Every page of every layer sits in the host store carrying that layer's value: a streamed page resolves to the
    // layer that streamed it, and to a neighbour's only if the banks collide.
    for l in 0..n_layers {
        let p = page_of_value(&row((l + 1) as u8));
        for pg in 0..n_pages {
            rt.pool.write_host(l, false, pg, &p).unwrap();
            rt.pool.write_host(l, true, pg, &p).unwrap();
        }
    }

    // The ubatch writes pages 0 and 1's cells into ONE pool slot: placing both evicts one, so the eviction is real.
    let written: Vec<usize> = (0..page_size).collect();
    let attended: Vec<usize> = (0..n_kv).collect();
    let (victims, reloades, _streamed) = rt.prepare(&written, &attended).unwrap();

    // The bulk order: write the victims back, reload what came back, then stream every layer at once.
    rt.write_back(g, &victims).unwrap();
    rt.load_page(g, &reloades).unwrap();
    rt.stream_copies(g).unwrap();
    g.sync().unwrap();

    // Each layer's resident page carries its own value too, in its own pool slot.
    for l in 0..n_layers {
        let p = page_of_value(&row((l + 1) as u8));
        for pg in 0..n_pages {
            let slot = rt.stream.slot_of(pg);
            if slot >= 0 {
                let at = slot as usize * page_size * k_row;
                g.put(&p, rt.pool.pool_k_buf(l), at).unwrap();
                g.put(&p, rt.pool.pool_v_buf(l), at).unwrap();
            }
        }
    }

    // One page table for all layers, as the bulk mode builds it.
    let table_host = rt.page_table(n_kv);
    assert_eq!(table_host.len(), n_pages);
    let q_host: Vec<f32> = (0..nt * nh * hd).map(|_| 1.0f32).collect();
    let sink_host: Vec<f32> = vec![0.0f32; nt * nh];
    let gate_host: Vec<f32> = vec![0.0f32; nt * nh * hd];   // sigmoid(0) = 1/2
    let dummies: Vec<f32> = vec![0.0f32; 4];                // nr = 0 and ext = 0: neither is read
    let (table, qb, sinkb, gateb, rb, biasb) =
        (up(g, &table_host), up(g, &q_host), up(g, &sink_host), up(g, &gate_host), up(g, &dummies), up(g, &dummies));
    let out = g.zeros::<f32>(nt * nh * hd).unwrap();

    for l in 0..n_layers {
        g.ink_attn_prefill_paged(qb.addr(), rb.addr(), sinkb.addr(), gateb.addr(),
                                 rt.pool.pool_k_buf(l).addr(), rt.pool.pool_v_buf(l).addr(),
                                 rt.pool.ring_k_buf(l).addr(), rt.pool.ring_v_buf(l).addr(),
                                 table.addr(), biasb.addr(), out.addr(),
                                 pos, nt, nh, nkv, hd, nr, ext, page_size).unwrap();
        g.sync().unwrap();
        let got = down::<f32>(g, &out);

        // The reference: every key of layer l decodes to val(l) — its own resident page or its own streamed page — so
        // the online softmax over the 12 keys plus the virtual sink (logit 0, value 0) weights them evenly and the
        // output is val(l) through the gate. A layer reading a neighbour's bank gets that neighbour's value instead.
        let v = val(l);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let logit = (hd as f32) * v * scale;
        let (mut mx, mut sum, mut acc) = (0.0f32, 1.0f32, 0.0f32);
        for _ in 0..n_kv {
            let mn = mx.max(logit);
            let c = (mx - mn).exp();
            let e = (logit - mn).exp();
            sum = sum * c + e;
            acc = e * v + acc * c;
            mx = mn;
        }
        let want = acc / sum * 0.5;
        let worst = got.iter().fold(0.0f32, |a, &x| a.max((x - want).abs()));
        // The reference is f64-free f32 arithmetic; the kernel contracts differently, so it drifts by ~3e-4 here.
        // A bank collision is not drift: layer 0 reading layer 2's bank was off by 1.000 — 3000x this tolerance.
        assert!(worst < 5e-3,
            "layer {l} read the wrong KV: off by {worst} (want {want:.4} for its own value {v}; got {:?})",
            got.iter().take(2).copied().collect::<Vec<f32>>());
    }
}

/// Re-promoting a saved page across a page boundary with mixed K/V types (`--k q8 --v f16` and the reverse): the
/// ubatch writes cells on both sides of the boundary, page 0 is reloaded from the host store while page 1 stays
/// resident, and each side's pool/host rows use its own row stride (`k_row != v_row`). Both orders cover whichever
/// side is wider. Verifies the reload restores the untouched cells on both sides of the boundary for both K and V,
/// and the new boundary cells land at their physical rows without disturbing their neighbours.
#[test]
fn mixed_kv_reload_across_page_boundary() {
    let _gpu = common::gpu_lock();
    for (km, vm) in [("q8", "f16"), ("f16", "q8")] {
        let be = match mixed_paged_backend(km, vm) {
            Ok(b) => b,
            Err(e) => { eprintln!("SKIP: no device for {km}/{vm}: {e:#}"); return; }
        };
        let g: &dyn Backend = &*be;
        let (n_layers, n_slots, n_ring, page_size, n_pages, hd, nkv) =
            (1usize, 2usize, 2usize, 4usize, 3usize, 64usize, 1usize);
        let kv = nkv * hd;
        let (k_row, v_row) = (g.kv_words(kv, hd) * 2, g.kv_words_v(kv, hd) * 2);
        assert_ne!(k_row, v_row, "{km}/{vm}: mixed K/V modes must have different row strides");
        let mut rt = KvRuntime::new(g, n_layers, n_slots, 0, n_ring, 2, page_size, k_row, v_row, n_pages, k_row + v_row).unwrap();

        // Distinct per-cell patterns for K and V, built at each side's own row width.
        let old_k = |cell: usize| vec![0x20 + cell as u8; k_row];
        let old_v = |cell: usize| vec![0x80 + cell as u8; v_row];
        let new_k = |cell: usize| vec![0xA0 + cell as u8; k_row];
        let new_v = |cell: usize| vec![0xE0 + cell as u8; v_row];
        let page_bytes = |cell_of: &dyn Fn(usize) -> usize, row: &dyn Fn(usize) -> Vec<u8>| -> Vec<u8> {
            (0..page_size).flat_map(|i| row(cell_of(i))).collect()
        };

        // Per-page patterns kept alive across the async uploads (HIP DMA reads the host source after `put` queues it).
        let old_pages_k: Vec<Vec<u8>> = (0..n_pages).map(|pg| page_bytes(&|i| pg * page_size + i, &old_k)).collect();
        let old_pages_v: Vec<Vec<u8>> = (0..n_pages).map(|pg| page_bytes(&|i| pg * page_size + i, &old_v)).collect();

        // Ubatch 1 writes pages 0 and 1, so the written cells cross the page boundary and both pages are resident.
        let written01: Vec<usize> = (0..2 * page_size).collect();
        let (victims, reloads) = rt.place(&written01, false).unwrap();
        assert!(victims.is_empty() && reloads.is_empty(), "{km}/{vm}: first placement needs no write-back or reload");
        for pg in 0..2 {
            let slot = rt.stream.slot_of(pg) as usize;
            g.put(&old_pages_k[pg], rt.pool.pool_k_buf(0), slot * page_size * k_row).unwrap();
            g.put(&old_pages_v[pg], rt.pool.pool_v_buf(0), slot * page_size * v_row).unwrap();
        }
        g.sync().unwrap();

        // Ubatch 2 writes page 2: with 2 slots it evicts page 0 (the LRU victim); the write-back saves page 0's K/V.
        let written2: Vec<usize> = (2 * page_size..3 * page_size).collect();
        let (victims2, reloads2) = rt.place(&written2, false).unwrap();
        assert_eq!(victims2.len(), 1, "{km}/{vm}: writing page 2 evicts one page");
        assert_eq!(victims2[0].0, 0, "{km}/{vm}: page 0 is the LRU victim");
        assert!(reloads2.is_empty(), "{km}/{vm}: page 2 is first-time");
        rt.write_back(g, &victims2).unwrap();
        rt.load_page(g, &reloads2).unwrap();
        // Fill page 2's slot with its own pattern (the data it will write before the next ubatch).
        let slot2 = rt.stream.slot_of(2) as usize;
        g.put(&old_pages_k[2], rt.pool.pool_k_buf(0), slot2 * page_size * k_row).unwrap();
        g.put(&old_pages_v[2], rt.pool.pool_v_buf(0), slot2 * page_size * v_row).unwrap();
        g.sync().unwrap();

        // Ubatch 3 writes cell 3 (last of page 0) and cell 4 (first of page 1): it straddles the page boundary. Page 0
        // is evicted+saved, so it is promoted and reloaded from the host store; page 1 stays resident; page 2 is
        // evicted to make the slot and its write-back lands before the reload overwrites that slot.
        let written3: Vec<usize> = vec![page_size - 1, page_size];
        let (victims3, reloads3) = rt.place(&written3, false).unwrap();
        assert_eq!(victims3.len(), 1, "{km}/{vm}: the boundary ubatch evicts page 2");
        assert_eq!(victims3[0].0, 2, "{km}/{vm}: page 2 is the victim for page 0's re-promotion");
        assert_eq!(reloads3.len(), 1, "{km}/{vm}: page 0 reloads from the saved host page");
        assert_eq!(reloads3[0].0, 0, "{km}/{vm}: page 0 is the re-promoted saved page");
        assert_eq!(reloads3[0].1, victims3[0].1, "{km}/{vm}: page 0 takes page 2's just-evicted slot");
        rt.write_back(g, &victims3).unwrap();
        rt.load_page(g, &reloads3).unwrap();
        g.sync().unwrap();

        // Apply the boundary cells' new values at their physical rows (each side's own row stride), as the paged store
        // does: cell 3 is local row 3 of page 0, cell 4 is local row 0 of page 1.
        let (slot0, slot1) = (rt.stream.slot_of(0) as usize, rt.stream.slot_of(1) as usize);
        let (c3, c4) = (page_size - 1, page_size);
        let (nk3, nv3, nk4, nv4) = (new_k(c3), new_v(c3), new_k(c4), new_v(c4));
        g.put(&nk3, rt.pool.pool_k_buf(0), slot0 * page_size * k_row + (c3 % page_size) * k_row).unwrap();
        g.put(&nv3, rt.pool.pool_v_buf(0), slot0 * page_size * v_row + (c3 % page_size) * v_row).unwrap();
        g.put(&nk4, rt.pool.pool_k_buf(0), slot1 * page_size * k_row + (c4 % page_size) * k_row).unwrap();
        g.put(&nv4, rt.pool.pool_v_buf(0), slot1 * page_size * v_row + (c4 % page_size) * v_row).unwrap();
        g.sync().unwrap();

        // Page 0's slot holds its reloaded old cells 0..2 and the new cell 3; page 1's slot holds the new cell 4 and
        // its untouched old cells 5..7, for both K and V with their different row widths.
        let mut want0_k = vec![]; let mut want0_v = vec![];
        for i in 0..page_size { want0_k.extend(if i == page_size - 1 { new_k(c3) } else { old_k(i) });
                               want0_v.extend(if i == page_size - 1 { new_v(c3) } else { old_v(i) }); }
        let mut want1_k = vec![]; let mut want1_v = vec![];
        for i in 0..page_size { want1_k.extend(if i == 0 { new_k(c4) } else { old_k(page_size + i) });
                               want1_v.extend(if i == 0 { new_v(c4) } else { old_v(page_size + i) }); }
        let mut got = vec![0u8; page_size * k_row];
        g.dtoh(rt.pool.pool_k_buf(0), slot0 * page_size * k_row, &mut got).unwrap();
        assert_eq!(got, want0_k, "{km}/{vm}: page 0 K (reloaded cells + new boundary cell)");
        g.dtoh(rt.pool.pool_k_buf(0), slot1 * page_size * k_row, &mut got).unwrap();
        assert_eq!(got, want1_k, "{km}/{vm}: page 1 K (new boundary cell + resident cells)");
        let mut got = vec![0u8; page_size * v_row];
        g.dtoh(rt.pool.pool_v_buf(0), slot0 * page_size * v_row, &mut got).unwrap();
        assert_eq!(got, want0_v, "{km}/{vm}: page 0 V (reloaded cells + new boundary cell)");
        g.dtoh(rt.pool.pool_v_buf(0), slot1 * page_size * v_row, &mut got).unwrap();
        assert_eq!(got, want1_v, "{km}/{vm}: page 1 V (new boundary cell + resident cells)");

        // The saved page 0 and evicted page 2 host-store pages hold their own old data at their own K/V strides.
        let mut host_k = vec![0u8; page_size * k_row];
        let mut host_v = vec![0u8; page_size * v_row];
        rt.pool.read_host(0, false, 0, &mut host_k).unwrap();
        rt.pool.read_host(0, true, 0, &mut host_v).unwrap();
        assert_eq!(host_k, old_pages_k[0], "{km}/{vm}: host page 0 K");
        assert_eq!(host_v, old_pages_v[0], "{km}/{vm}: host page 0 V");
        rt.pool.read_host(0, false, 2, &mut host_k).unwrap();
        rt.pool.read_host(0, true, 2, &mut host_v).unwrap();
        assert_eq!(host_k, old_pages_k[2], "{km}/{vm}: host page 2 K");
        assert_eq!(host_v, old_pages_v[2], "{km}/{vm}: host page 2 V");
        rt.release(0);
    }
}

/// A ubatch whose written cells span more pages than the resident cap holds cannot keep every written page
/// resident (the paged store resolves each written cell through the pool table): it must fail up front without
/// mutating placement state, not silently leave a written page non-resident and later read stale rows.
#[test]
fn place_errors_when_written_pages_exceed_the_cap() {
    let _gpu = common::gpu_lock();
    let be = match q8_paged_backend() {
        Ok(b) => b,
        Err(e) => { eprintln!("SKIP: no paged backend device: {e:#}"); return; }
    };
    let g: &dyn Backend = &*be;
    let (n_layers, n_slots, n_ring, page_size, n_pages, hd) = (1usize, 1usize, 2usize, 4usize, 2usize, 64usize);
    let k_row = hd + hd / 16;
    let mut rt = KvRuntime::new(g, n_layers, n_slots, 0, n_ring, 2, page_size, k_row, k_row, n_pages, 2 * k_row).unwrap();
    let written: Vec<usize> = (0..2 * page_size).collect();   // spans both pages
    let err = rt.place(&written, false).unwrap_err();
    assert!(err.to_string().contains("written cells span 2 pages"), "unexpected error: {err:#}");
    assert_eq!(rt.stream.resident_count(), 0, "a rejected ubatch must not place or evict pages");
}

/// Clearing the runtime for a new conversation drops the previous conversation's queued copy jobs and attended
/// cells, so `stream_copies` cannot execute stale copies and the next decode `place` cannot promote old cells.
#[test]
fn clear_drops_stale_jobs_and_prev_attended() {
    let _gpu = common::gpu_lock();
    let be = match q8_paged_backend() {
        Ok(b) => b,
        Err(e) => { eprintln!("SKIP: no paged backend device: {e:#}"); return; }
    };
    let g: &dyn Backend = &*be;
    let (n_layers, n_slots, n_ring, page_size, n_pages, hd) = (1usize, 2usize, 2usize, 4usize, 2usize, 64usize);
    let k_row = hd + hd / 16;
    let mut rt = KvRuntime::new(g, n_layers, n_slots, 0, n_ring, 2, page_size, k_row, k_row, n_pages, 2 * k_row).unwrap();
    let written: Vec<usize> = (0..page_size).collect();
    let attended: Vec<usize> = (0..2 * page_size).collect();
    let (_, _, streamed) = rt.prepare(&written, &attended).unwrap();
    assert!(streamed, "page 1 streams: the test queues a stale copy job");
    assert_eq!(rt.copier.pending(), 1);
    *rt.prev_attended.borrow_mut() = attended;
    rt.clear();
    assert_eq!(rt.copier.pending(), 0, "clear drops the queued copy job");
    assert!(rt.prev_attended.borrow().is_empty(), "clear drops stale attended cells");
    assert_eq!(rt.last_jobs.get(), 0);
    rt.stream_copies(g).unwrap();
    assert_eq!(rt.copier.pending(), 0);
}

/// A decode placement that promotes a saved cold page into a free slot must not then evict that just-promoted page
/// for the ubatch's written page: the write-back would copy the still-stale slot over the host page, and the load
/// would land in the written page's slot. With prepare-first the written page uses the free slot and the promoted
/// page stays cold (to stream), leaving the host copy and both slots coherent.
#[test]
fn decode_promotion_does_not_evict_the_page_it_just_promoted() {
    let _gpu = common::gpu_lock();
    let be = match q8_paged_backend() {
        Ok(b) => b,
        Err(e) => { eprintln!("SKIP: no paged backend device: {e:#}"); return; }
    };
    let g: &dyn Backend = &*be;
    let (n_layers, n_slots, n_slots_decode, n_ring, page_size, n_pages, hd) =
        (1usize, 1usize, 2usize, 2usize, 4usize, 3usize, 64usize);
    let k_row = hd + hd / 16;
    let mut rt = KvRuntime::new(g, n_layers, n_slots, n_slots_decode, n_ring, 2, page_size, k_row, k_row, n_pages, 2 * k_row).unwrap();
    let old_k = vec![0x20u8; page_size * k_row];
    let old_v = vec![0x80u8; page_size * k_row];

    // Prefill page 0, then page 1 (evicts page 0 dirty -> saved to the host store); one prefill slot, so page 0 stays
    // cold in the host store and the decode pool's second slot is free.
    let written0: Vec<usize> = (0..page_size).collect();
    rt.place(&written0, false).unwrap();
    let s0 = rt.stream.slot_of(0) as usize;
    g.put(&old_k, rt.pool.pool_k_buf(0), s0 * page_size * k_row).unwrap();
    g.put(&old_v, rt.pool.pool_v_buf(0), s0 * page_size * k_row).unwrap();
    g.sync().unwrap();
    let written1: Vec<usize> = (page_size..2 * page_size).collect();
    let (victims1, _) = rt.place(&written1, false).unwrap();
    assert_eq!(victims1.len(), 1);
    rt.write_back(g, &victims1).unwrap();
    assert!(rt.stream.is_saved(0));
    let s1 = rt.stream.slot_of(1) as usize;
    g.put(&old_k, rt.pool.pool_k_buf(0), s1 * page_size * k_row).unwrap();
    g.put(&old_v, rt.pool.pool_v_buf(0), s1 * page_size * k_row).unwrap();
    g.sync().unwrap();

    // Decode ubatch writes page 2 while the previous ubatch attended page 0 (saved and cold). A free decode slot
    // exists (slot 1); the written page takes it, so page 0 is not promoted-then-evicted.
    *rt.prev_attended.borrow_mut() = written0.clone();
    let written2: Vec<usize> = (2 * page_size..3 * page_size).collect();
    let (victims2, reloads2) = rt.place(&written2, true).unwrap();
    assert!(victims2.is_empty(), "the free slot holds the written page, leaving page 1 resident");
    assert!(reloads2.is_empty(), "page 0 stays cold: no promotion into a slot the write needs");
    assert_eq!(rt.stream.slot_of(1), s1 as i32);
    assert_eq!(rt.stream.slot_of(2), 1, "page 2 takes the free decode slot");
    assert_eq!(rt.stream.slot_of(0), -1);
    assert!(rt.stream.is_saved(0));
    // The host page 0 must still hold its original bytes (not overwritten by a write-back of a stale promoted slot).
    let mut host_k = vec![0u8; page_size * k_row];
    rt.pool.read_host(0, false, 0, &mut host_k).unwrap();
    assert_eq!(host_k, old_k, "page 0's host copy survived the decode placement");
}
