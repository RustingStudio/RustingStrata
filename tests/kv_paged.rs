//! The paged KV decode kernel's pointer math on Vulkan, with no threads, no DMA and no ring bus: the pool slot and
//! the ring slot are filled by hand with known q8 patterns (every value of page 0 decodes to 1.0, of page 1 to 2.0),
//! the page table is hand-built (page 0 resident at pool slot 0, page 1 streamed at ring page 0), a trivial all-ones
//! query runs, and the partials are checked to weigh each page's K/V at the right address. ROCm is buggy for now (the
//! HIP path is blocked until its PR lands), so this verifies the shader's page-table addressing on Vulkan. The data is
//! already in the right place; this asks only does the shader read it correctly. A page read from the wrong address
//! would shift the softmax weights by O(1), far past the tolerance, so this pins the addressing.
mod common;
use common::{down, up};
use rusting_strata::backend::Backend;

#[test]
fn ink_attn_paged_reads_pool_and_ring_by_page_table() {
    // Serialize against the other paged test in this file: both force the q8 KV mode through the process env around
    // Vk::new, and two threads setting and clearing that env at once would leave one of them reading the default mode.
    let _gpu = common::gpu_lock();
    // Force the q8 compile the paged cache targets; Vk::new reads the mode once at creation, so clean the env up after.
    unsafe { std::env::set_var("STRATA_KV_K", "q8"); std::env::set_var("STRATA_KV_V", "q8"); }
    let vk = match common::paged_backend_new() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: paged backend unavailable: {e:#}"); return; }
    };
    unsafe { std::env::remove_var("STRATA_KV_K"); std::env::remove_var("STRATA_KV_V"); }
    let g: &dyn Backend = &*vk;

    // A tiny paged cache: 2 pages of page_size 4, nkv 1, hd 64, one query head at position 7 (so rows = pos + 1 = 8
    // keys). Page 0 is resident at pool slot 0, page 1 streams at ring page 0.
    let (page_size, nkv, hd, rows, nh, pos) = (4usize, 1usize, 64usize, 8usize, 1usize, 7usize);
    let (nr, ext) = (0usize, 0usize);
    let k_row = hd + hd / 16;   // q8 row: hd i8 bytes + hd/32 f16 block scales = 68 bytes at hd 64
    let v_row = k_row;
    let (n_pool, n_ring) = (1usize, 1usize);
    let chunks = rows.div_ceil(64);

    // The q8 row of a constant decoded value: hd i8 bytes of `iv`, then hd/32 block scales of f16 1.0 (bits 0x3C00,
    // little-endian bytes 0x00 0x3C), so every value decodes to rh(iv * 1.0) = iv exactly.
    let mut row_1: Vec<u8> = vec![1u8; hd];
    let mut row_2: Vec<u8> = vec![2u8; hd];
    for _ in 0..hd / 32 {
        row_1.push(0x00); row_1.push(0x3C);
        row_2.push(0x00); row_2.push(0x3C);
    }
    assert_eq!(row_1.len(), k_row);

    // Pool slot 0 holds the physical rows of logical positions 0..page_size; ring page 0 those of page_size..2*page_size.
    let (n_rows_pool, n_rows_ring) = (n_pool * page_size * nkv, n_ring * page_size * nkv);
    let pool_k_host: Vec<u8> = (0..n_rows_pool).flat_map(|_| row_1.iter().map(|x| *x)).collect();
    let ring_k_host: Vec<u8> = (0..n_rows_ring).flat_map(|_| row_2.iter().map(|x| *x)).collect();
    let pool_v_host: Vec<u8> = (0..n_rows_pool).flat_map(|_| row_1.iter().map(|x| *x)).collect();
    let ring_v_host: Vec<u8> = (0..n_rows_ring).flat_map(|_| row_2.iter().map(|x| *x)).collect();
    // page 0 -> pool slot 0 (>= 0 resident); page 1 -> ring page 0, encoded -1 - 0 = -1 (streamed).
    let table_host: Vec<i32> = [0i32, -1i32].iter().map(|x| *x).collect();
    let q_host: Vec<f32> = (0..nh * hd).map(|_| 1.0f32).collect();
    let sink_host: Vec<f32> = vec![0.0f32; nh];
    let gate_host: Vec<f32> = vec![0.0f32; nh * hd];   // the merge's output gate; this test checks the partials, not out
    let r_host: Vec<f32> = vec![0.0f32; 4];   // dummies: nr = 0 and ext = 0, so neither is read
    let bias_host: Vec<f32> = vec![0.0f32; 4];

    let (pool_k, pool_v, ring_k, ring_v) = (up(g, &pool_k_host), up(g, &pool_v_host), up(g, &ring_k_host), up(g, &ring_v_host));
    let (table, qb, sinkb, rb, biasb) = (up(g, &table_host), up(g, &q_host), up(g, &sink_host), up(g, &r_host), up(g, &bias_host));
    let sc = g.zeros::<f32>(nh * chunks * (hd + 2)).unwrap();
    let (gateb, out) = (up(g, &gate_host), g.zeros::<f32>(nh * hd).unwrap());

    g.ink_attn_paged(qb.addr(), rb.addr(), sinkb.addr(), gateb.addr(), pool_k.addr(), pool_v.addr(), ring_k.addr(),
                     ring_v.addr(), table.addr(), biasb.addr(), sc.addr(), out.addr(), rows, pos, nh, nkv, hd, nr, ext,
                     page_size, k_row, v_row).unwrap();
    g.sync().unwrap();
    let got = down::<f32>(g, &sc);

    // The reference, from the hand-built layout (not the kernel's formula): key i's K is 1.0 for i < page_size and
    // 2.0 after, its V the same, q is all ones, so the logit is hd * kval / sqrt(hd) = 8 * kval and the partial is
    // the softmax-weighted V sum. page 0 and page 1 each hold page_size keys.
    let scale = 1.0f32 / (hd as f32).sqrt();
    let scores: Vec<f32> = (0..rows).map(|i| {
        let kval = if i < page_size { 1.0f32 } else { 2.0f32 };
        (hd as f32) * kval * scale
    }).collect();
    let mx = scores.iter().fold(-3.0e38f32, |a, b| f32::max(a, *b));
    let ps: Vec<f32> = scores.iter().map(|x| (*x - mx).exp()).collect();
    let z: f32 = ps.iter().sum();
    let w0: f32 = (0..page_size).map(|i| ps[i]).sum();
    let w1: f32 = (page_size..rows).map(|i| ps[i]).sum();
    let wsum = w0 * 1.0f32 + w1 * 2.0f32;
    let want: Vec<f32> = (0..hd + 2).map(|i| if i == 0 { mx } else if i == 1 { z } else { wsum }).collect();

    let worst = got.iter().zip(want.iter()).map(|(a, b)| (*a - *b).abs()).fold(0.0f32, f32::max);
    assert!(worst < 1e-3,
        "paged partials off by {worst} (mx {mx}, z {z}, wsum {wsum}): got {:?}, want {:?}", &got, &want);

    // The merge combines the partials with the gate into out: out[d] = sigmoid(gate[d]) * wsum[d] / z. gate is 0
    // (sigmoid 1/2) + V is constant per page, so wsum is the same for every dim: out[d] = 0.5 * wsum / z.
    let got_out = down::<f32>(g, &out);
    let want_out = 0.5f32 * wsum / z;
    let worst_out = got_out.iter().map(|a| (a - want_out).abs()).fold(0.0f32, f32::max);
    assert!(worst_out < 1e-3, "paged decode out off by {worst_out} (want {want_out}): got {:?}", &got_out);
}

/// The paged prefill kernel's pointer math, same isolation as the decode test: hand-fill the pool slot and the ring
/// slot with known q8 patterns, hand-build the page table, run a few causal query tokens, and check each output weighs
/// the pages at the right address. Query token t sits at position t and attends to keys 0 .. t, so the last token
/// spans both pages (pool slot 0 for keys 0..3, ring page 0 for keys 4..7). The reference is the online softmax over
/// the keys plus the virtual sink (logit 0, value 0), times the gate-sigmoid (gate 0 -> 1/2).
#[test]
fn ink_attn_prefill_paged_reads_pool_and_ring_by_page_table() {
    if std::env::var("STRATA_TEST_BACKEND").as_deref() == Ok("hip") {
        eprintln!("SKIP: ink_attn_prefill_paged requires the Vulkan inkling2 paged prefill kernel");
        return;
    }
    // Serialize against the decode test (same env-around-Vk::new race, see there).
    let _gpu = common::gpu_lock();
    unsafe { std::env::set_var("STRATA_KV_K", "q8"); std::env::set_var("STRATA_KV_V", "q8"); }
    let vk = match common::paged_backend_new() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: paged backend unavailable: {e:#}"); return; }
    };
    unsafe { std::env::remove_var("STRATA_KV_K"); std::env::remove_var("STRATA_KV_V"); }
    let g: &dyn Backend = &*vk;

    // 2 pages of page_size 4 (page 0 resident at pool slot 0, page 1 streamed at ring page 0), nkv 1, hd 64, nh 1,
    // and nt query tokens at positions 0 .. nt-1 (pos 0), so the keys span both pages.
    let (page_size, nkv, hd, nh, pos, nt) = (4usize, 1usize, 64usize, 1usize, 0usize, 8usize);
    let (nr, ext) = (0usize, 0usize);
    let k_row = hd + hd / 16;

    // The q8 row of a constant decoded value (as in the decode test): hd i8 bytes of `iv` + hd/32 f16 1.0 scales.
    let mut row_1: Vec<u8> = vec![1u8; hd];
    let mut row_2: Vec<u8> = vec![2u8; hd];
    for _ in 0..hd / 32 {
        row_1.push(0x00); row_1.push(0x3C);
        row_2.push(0x00); row_2.push(0x3C);
    }
    assert_eq!(row_1.len(), k_row);

    // Pool slot 0 holds page 0's page_size positions (decodes to 1.0); ring page 0 holds page 1's (decodes to 2.0).
    let pool_k_host: Vec<u8> = (0..page_size * nkv).flat_map(|_| row_1.iter().map(|x| *x)).collect();
    let ring_k_host: Vec<u8> = (0..page_size * nkv).flat_map(|_| row_2.iter().map(|x| *x)).collect();
    let pool_v_host: Vec<u8> = (0..page_size * nkv).flat_map(|_| row_1.iter().map(|x| *x)).collect();
    let ring_v_host: Vec<u8> = (0..page_size * nkv).flat_map(|_| row_2.iter().map(|x| *x)).collect();
    let table_host: Vec<i32> = [0i32, -1i32].iter().map(|x| *x).collect();
    let q_host: Vec<f32> = (0..nt * nh * hd).map(|_| 1.0f32).collect();
    let sink_host: Vec<f32> = vec![0.0f32; nt * nh];
    let gate_host: Vec<f32> = vec![0.0f32; nt * nh * hd];   // sigmoid(0) = 1/2
    let r_host: Vec<f32> = vec![0.0f32; 4];                 // dummies: nr = 0 and ext = 0, so neither is read
    let bias_host: Vec<f32> = vec![0.0f32; 4];

    let (pool_k, pool_v, ring_k, ring_v) = (up(g, &pool_k_host), up(g, &pool_v_host), up(g, &ring_k_host), up(g, &ring_v_host));
    let (table, qb, sinkb, gateb, rb, biasb) = (up(g, &table_host), up(g, &q_host), up(g, &sink_host), up(g, &gate_host), up(g, &r_host), up(g, &bias_host));
    let out = g.zeros::<f32>(nt * nh * hd).unwrap();

    g.ink_attn_prefill_paged(qb.addr(), rb.addr(), sinkb.addr(), gateb.addr(), pool_k.addr(), pool_v.addr(),
                             ring_k.addr(), ring_v.addr(), table.addr(), biasb.addr(), out.addr(),
                             pos, nt, nh, nkv, hd, nr, ext, page_size).unwrap();
    g.sync().unwrap();
    let got = down::<f32>(g, &out);

    // The reference per query token: the online softmax over the keys 0 .. pos+t plus the virtual sink (logit 0,
    // value 0), times the gate-sigmoid. Key kp's K and V both decode to 1.0 (kp < page_size) or 2.0 (after), q is all
    // ones, so the logit is hd * kval / sqrt(hd).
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
    assert!(worst < 1e-3, "paged prefill partials off by {worst}: got {:?}, want {:?}", &got, &want);
}

/// The Stage C per-layer coordination on Vulkan: `place` makes the written cells' pages resident once (every layer
/// shares the placement), and each layer's `layer_table` streams its own attended non-resident pages into its ping-
/// pong ring bank (even layers bank 0, odd bank 1) at indices packed from 0 + returns its page table. The banks keep
/// each layer's stream-in: layer 0's and layer 1's ring page 0 hold their own pages side by side (no overwrite —
/// the ordering guarantee that a shared bank relies on is pinned by the ping-pong test below). The tables carry the
/// resident page's slot, the streamed pages' `-1 - ring`, and `i32::MIN` for the rest.
#[test]
fn kv_runtime_layer_table_streams_per_layer() {
    let _gpu = common::gpu_lock();
    let vk = match common::paged_backend_new() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: paged backend unavailable: {e:#}"); return; }
    };
    let g: &dyn Backend = &*vk;

    // 2 KV layers, page_size 4, 3 context pages (12 cells), 2 pool slots, 2 ring pages per layer.
    let (n_layers, page_size, n_pages, k_row, v_row, n_slots, n_ring) = (2usize, 4usize, 3usize, 68usize, 68usize, 2usize, 2usize);
    let mut rt = rusting_strata::kv_runtime::KvRuntime::new(g, n_layers, n_slots, 0, n_ring, 2, page_size, k_row, v_row, n_pages, k_row + v_row).unwrap();

    // Known per-layer patterns in the host store: layer 0's page 0 is 0xAA, layer 1's page 0 is 0xBB, and layer 0's
    // page 2 is 0xCC (its V rows double the fill).
    let (k0, v0) = (vec![0xAAu8; rt.pool.page_bytes(false)], vec![0xAAu8.wrapping_mul(2); rt.pool.page_bytes(true)]);
    let (k1, v1) = (vec![0xBBu8; rt.pool.page_bytes(false)], vec![0xBBu8.wrapping_mul(2); rt.pool.page_bytes(true)]);
    let (k2, v2) = (vec![0xCCu8; rt.pool.page_bytes(false)], vec![0x55u8; rt.pool.page_bytes(true)]);
    rt.pool.write_host(0, false, 0, &k0).unwrap();
    rt.pool.write_host(0, true, 0, &v0).unwrap();
    rt.pool.write_host(1, false, 0, &k1).unwrap();
    rt.pool.write_host(1, true, 0, &v1).unwrap();
    rt.pool.write_host(0, false, 2, &k2).unwrap();
    rt.pool.write_host(0, true, 2, &v2).unwrap();

    // Place page 1's cells (4..8) resident: no victims, no reloads (nothing was evicted).
    let (victims, reloades) = rt.place(&(4..8).collect::<Vec<_>>(), false).unwrap();
    assert!(victims.is_empty() && reloades.is_empty(), "a fresh pool places without eviction: {victims:?} {reloades:?}");
    assert!(rt.stream.is_resident(1));

    // Layer 0 attends page 0 (streams at ring 0), page 1 (resident) and page 2 (streams at ring 1).
    let t0 = rt.layer_table(g, 0, &[0, 1, 4, 8, 9], 12).unwrap();
    assert_eq!(t0, vec![-1i32, 0, -2], "layer 0's table: {:?}", t0);

    // Layer 1 attends page 0 (its own ring 0) + resident page 1; page 2 unattended.
    let t1 = rt.layer_table(g, 1, &[0, 1], 12).unwrap();
    assert_eq!(t1, vec![-1i32, 0, i32::MIN], "layer 1's table: {:?}", t1);

    // The ring is two ping-pong banks: layer 0 (even) streams into bank 0, layer 1 (odd) into bank 1 — their bases
    // differ by exactly one bank, in the one allocation.
    let bank_k = n_ring * page_size * k_row;
    let bank_v = n_ring * page_size * v_row;
    assert_eq!(rt.pool.layout.ring_k_base[1] - rt.pool.layout.ring_k_base[0], bank_k as u64,
        "layer 1's bank is one bank past layer 0's");
    assert_eq!(rt.pool.layout.ring_v_base[1] - rt.pool.layout.ring_v_base[0], bank_v as u64, "the V banks likewise");

    // Each bank holds its own layer's stream-in: bank 0's page 0 is layer 0's 0xAA page and its page 1 is layer 0's
    // 0xCC page 2; bank 1's page 0 is layer 1's 0xBB page (side by side, no overwrite).
    let pg = page_size * k_row;
    let (mut b0p0, mut b0p1) = (vec![0u8; pg], vec![0u8; pg]);
    let mut b1p0 = vec![0u8; pg];
    g.dtoh(rt.pool.ring_k_buf(0), 0, &mut b0p0).unwrap();
    g.dtoh(rt.pool.ring_k_buf(0), pg, &mut b0p1).unwrap();
    g.dtoh(rt.pool.ring_k_buf(1), bank_k, &mut b1p0).unwrap();
    assert_eq!(b0p0, k0, "bank 0's page 0 should hold layer 0's stream-in");
    assert_eq!(b0p1, k2, "bank 0's page 1 should hold layer 0's streamed page 2");
    assert_eq!(b1p0, k1, "bank 1's page 0 should hold layer 1's stream-in (not layer 0's)");

    // The V rows landed the same way in their own banks.
    let (mut b0v0, mut b1v0) = (vec![0u8; page_size * v_row], vec![0u8; page_size * v_row]);
    g.dtoh(rt.pool.ring_v_buf(0), 0, &mut b0v0).unwrap();
    g.dtoh(rt.pool.ring_v_buf(1), bank_v, &mut b1v0).unwrap();
    assert_eq!(b0v0, v0, "bank 0's V page 0 should hold layer 0's stream-in");
    assert_eq!(b1v0, v1, "bank 1's V page 0 should hold layer 1's stream-in");
}

/// The ping-pong banks' ordering guarantee across three layers: layer 0 streams page 0 (decodes to 1.0) into bank 0
/// and attends resident page 1 (2.0); layer 1 streams its own page 0 (3.0) into bank 1; layer 2 streams its page 0
/// (5.0) into bank 0 — the same ring index layer 0 used. Layer 2's stream-in is queued after layer 0's attention is
/// submitted (copy_beside submits the pending compute first), so layer 0's output must still be what its own pages
/// say: if layer 2's copies landed before layer 0's attention read bank 0, layer 0's output would weigh 5.0 keys —
/// far past the tolerance. Layer 1 reads its own bank untouched. This pins the copy-after-attention ordering the
/// banks rely on, with the real layer-loop interleaving (table -> attention, per layer).
#[test]
fn pingpong_banks_keep_the_earlier_layers_attention() {
    if std::env::var("STRATA_TEST_BACKEND").as_deref() == Ok("hip") {
        eprintln!("SKIP: ink_attn_prefill_paged requires the Vulkan inkling2 paged prefill kernel");
        return;
    }
    let _gpu = common::gpu_lock();
    unsafe { std::env::set_var("STRATA_KV_K", "q8"); std::env::set_var("STRATA_KV_V", "q8"); }
    let vk = match common::paged_backend_new() {
        Ok(v) => { unsafe { std::env::remove_var("STRATA_KV_K"); std::env::remove_var("STRATA_KV_V"); }; v },
        Err(e) => { unsafe { std::env::remove_var("STRATA_KV_K"); std::env::remove_var("STRATA_KV_V"); }; eprintln!("SKIP: paged backend unavailable: {e:#}"); return },
    };
    let g: &dyn Backend = &*vk;

    // 3 KV layers, page_size 4, 3 context pages, 2 pool slots, a 2-page ring per bank; 8 query tokens at position 0
    // attend keys 0..7 (pages 0 and 1), so each layer streams page 0 and attends resident page 1.
    let (n_layers, page_size, n_pages, k_row, v_row, n_slots, n_ring, nkv, hd) = (3usize, 4usize, 3usize, 68usize, 68usize, 2usize, 2usize, 1usize, 64usize);
    let mut rt = rusting_strata::kv_runtime::KvRuntime::new(g, n_layers, n_slots, 0, n_ring, 2, page_size, k_row, v_row, n_pages, k_row + v_row).unwrap();

    // The banks: layers 0 and 2 share bank 0, layer 1 has bank 1.
    let bank_k = (n_ring * page_size * k_row) as u64;
    assert_eq!(rt.pool.layout.ring_k_base[0], rt.pool.layout.ring_k_base[2], "layers 0 and 2 share bank 0");
    assert_eq!(rt.pool.layout.ring_k_base[1] - rt.pool.layout.ring_k_base[0], bank_k, "layer 1's bank is one past bank 0");

    // The q8 row of a constant decoded value (hd i8 bytes of `iv` + hd/32 f16 1.0 scales): decodes to `iv` exactly.
    let row = |iv: u8| -> Vec<u8> {
        let mut r = vec![iv; hd];
        for _ in 0..hd / 32 { r.push(0x00); r.push(0x3C); }
        r
    };
    assert_eq!(row(1).len(), k_row);
    let (r1, r2, r3, r5) = (row(1), row(2), row(3), row(5));

    // Each layer's page 0 decodes to its own value (1.0 / 3.0 / 5.0); the resident page 1 (every layer's pool slot,
    // filled by hand) decodes to 2.0.
    for (l, r) in [(0usize, &r1), (1, &r3), (2, &r5)] {
        rt.pool.write_host(l, false, 0, r).unwrap();
        rt.pool.write_host(l, true, 0, r).unwrap();
    }

    // Place page 1's cells resident (no victims, no reloads), fill every layer's pool slot with the 2.0 rows.
    let (victims, reloades) = rt.place(&(4..8).collect::<Vec<_>>(), false).unwrap();
    assert!(victims.is_empty() && reloades.is_empty());
    let slot = rt.stream.slot_of(1);
    assert!(slot >= 0, "page 1 should be resident after place");
    let slot = slot as usize;
    let at = slot * page_size * k_row;
    for l in 0..n_layers {
        g.put(&r2, rt.pool.pool_k_buf(l), at).unwrap();
        g.put(&r2, rt.pool.pool_v_buf(l), at).unwrap();
    }

    // The real layer-loop interleaving: each layer's table (its stream-in queued after the previous layers' compute
    // submits) then its attention dispatched. Layer 2's stream-in overwrites bank 0's page 0 only after layer 0's
    // attention is submitted; all three outputs land in their own buffers.
    let (nt, nh, nr, ext, pos) = (8usize, 1usize, 0usize, 0usize, 0usize);
    let q_host: Vec<f32> = (0..nt * nh * hd).map(|_| 1.0f32).collect();
    let sink_host: Vec<f32> = vec![0.0f32; nt * nh];
    let gate_host: Vec<f32> = vec![0.0f32; nt * nh * hd];
    let (r_host, bias_host) = (vec![0.0f32; 4], vec![0.0f32; 4]);
    let (qb, sinkb, gateb, rb, biasb) = (up(g, &q_host), up(g, &sink_host), up(g, &gate_host), up(g, &r_host), up(g, &bias_host));
    let outs: Vec<rusting_strata::backend::Buf> = (0..n_layers).map(|_| g.zeros::<f32>(nt * nh * hd).unwrap()).collect();

    for l in 0..n_layers {
        let t = rt.layer_table(g, l, &(0..8).collect::<Vec<_>>(), 12).unwrap();
        assert_eq!(t, vec![-1i32, 0, i32::MIN], "layer {l}'s table: {t:?}");
        let tb = up(g, &t);
        // The banked ring bases (layers 0 and 2 share bank 0's address, layer 1 bank 1's).
        g.ink_attn_prefill_paged(qb.addr(), rb.addr(), sinkb.addr(), gateb.addr(),
                                 rt.pool.pool_k_buf(l).addr(), rt.pool.pool_v_buf(l).addr(),
                                 rt.pool.layout.ring_k_base[l], rt.pool.layout.ring_v_base[l],
                                 tb.addr(), biasb.addr(), outs[l].addr(),
                                 pos, nt, nh, nkv, hd, nr, ext, page_size).unwrap();
    }
    g.sync().unwrap();

    // The reference per query token: the online softmax over keys 0..pos+t plus the virtual sink (logit 0, value 0),
    // times the gate-sigmoid; key kp's K and V decode to the page's value.
    fn reference(kval: impl Fn(usize) -> f32, nt: usize, nh: usize, hd: usize) -> Vec<f32> {
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut want = vec![0.0f32; nt * nh * hd];
        for t in 0..nt {
            let mut logits: Vec<f32> = vec![0.0f32];
            let mut vals: Vec<f32> = vec![0.0f32];
            for kp in 0..=t {
                let v = kval(kp);
                logits.push((hd as f32) * v * scale);
                vals.push(v);
            }
            let m = logits.iter().fold(-3.0e38f32, |a, b| f32::max(a, *b));
            let ps: Vec<f32> = logits.iter().map(|x| (*x - m).exp()).collect();
            let l: f32 = ps.iter().sum();
            let num: f32 = ps.iter().zip(vals.iter()).map(|(p, v)| *p * *v).sum();
            let o = num / l * 0.5;
            for d in 0..nh * hd { want[t * nh * hd + d] = o; }
        }
        want
    }
    // Each layer's keys 0..3 are its own streamed page (1.0 / 3.0 / 5.0); all attend the resident 2.0 page.
    let wants: Vec<Vec<f32>> = (0..n_layers).map(|l| {
        let v = [1.0f32, 3.0, 5.0][l];
        reference(|kp| if kp < page_size { v } else { 2.0f32 }, nt, nh, hd)
    }).collect();
    for l in 0..n_layers {
        let got = down::<f32>(g, &outs[l]);
        let worst = got.iter().zip(&wants[l]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let note = if l == 0 { " — layer 2's stream-in clobbered bank 0 before layer 0's attention read it: the banks' ordering broke" } else { "" };
        assert!(worst < 1e-3, "layer {l}'s attention is off by {worst}{note}");
    }
}

/// f16 bits to f32, the normal case (the q8 block scales ~0.008..0.016 are normal); enough to dequantize the store's
/// output host-side. Subnormals and inf/nan are not needed here.
fn h2f(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (h >> 10) & 0x1F;
    let man = h & 0x3FF;
    sign * (1.0 + man as f32 / 1024.0) * (2.0f32).powf(exp as f32 - 15.0)
}

/// The paged clip+store kernel's page-aware addressing: hand-build a zeroed pool + a page table (page 0 -> slot 0,
/// page 1 -> slot 1), store known q8 K values through `ink_clip_paged` (page 0's cells 1.0, page 1's 2.0), read the
/// pool back, dequantize each cell's row + check it landed in its own page's slot at the right value. The identity
/// clip (a large `thr`) makes the stored value the quantized input, so the dequantized row round-trips to 1.0 / 2.0;
/// a cell written to the wrong page's slot would dequantize to the other page's value, past the tolerance.
#[test]
fn ink_clip_paged_stores_pages_by_page_table() {
    let _gpu = common::gpu_lock();
    unsafe { std::env::set_var("STRATA_KV_K", "q8"); std::env::set_var("STRATA_KV_V", "q8"); }
    let vk = match common::paged_backend_new() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: paged backend unavailable: {e:#}"); return; }
    };
    unsafe { std::env::remove_var("STRATA_KV_K"); std::env::remove_var("STRATA_KV_V"); }
    let g: &dyn Backend = &*vk;

    // nkv 1, hd 64 (w = 64), page_size 4, 2 pool slots (page 0 -> slot 0, page 1 -> slot 1), 8 cells (2 pages).
    let (nkv, hd, page_size, n_slots, nt) = (1usize, 64usize, 4usize, 2usize, 8usize);
    let (rows, pos0) = (nkv, 0usize);
    let k_row = hd + hd / 16;                       // q8 row: hd i8 + hd/32 f16 scales = 68 bytes
    let pool_bytes = n_slots * page_size * k_row;  // 2 * 4 * 68 = 544

    // The zeroed pool + the page table (page 0 -> slot 0, page 1 -> slot 1, both resident).
    let pool = g.zeros::<u16>(pool_bytes / 2).unwrap();
    let table_host: Vec<i32> = [0i32, 1i32].iter().map(|x| *x).collect();
    let table = up(g, &table_host);

    // The K input, [nt][rows][hd]: each cell's hd values are 1.0 (page 0) or 2.0 (page 1).
    let x_host: Vec<f32> = (0..nt * rows * hd).map(|i| {
        let cell = i / (rows * hd);
        if cell < page_size { 1.0f32 } else { 2.0f32 }
    }).collect();
    let x = up(g, &x_host);

    // Store K (which = 0) into the pool. A large thr makes the clip the identity (f = 1), so the stored value is the
    // quantized input; log_alpha 0 (no position scaling), mul 1.
    g.ink_clip_paged(x.addr(), 0, hd, rows, nt, 1e6, 1.0, 1.0, pool.addr(), table.addr(),
                     pos0, 0.0, 1.0, 0, page_size).unwrap();
    g.sync().unwrap();
    let got = down::<u8>(g, &pool);
    assert_eq!(got.len(), pool_bytes);

    // Dequantize each cell's row + check it is at its own page's slot at the right value. The pool value offset of
    // (cell, head 0, col) is (phys * rows + 0) * hd + col with phys = slot * page_size + within; kv_put maps that to
    // the q8 bytes: i8 at byte phys * k_row + col, the f16 block scale at u16 word (phys * k_row + hd) / 2 + col / 32.
    let mut worst = 0.0f32;
    for cell in 0..nt {
        let (page, within) = (cell / page_size, cell % page_size);
        let slot = table_host[page] as usize;
        let phys = slot * page_size + within;
        let want = if cell < page_size { 1.0f32 } else { 2.0f32 };
        for col in 0..hd {
            let i8 = (got[phys * k_row + col] as i8) as f32;
            let word = (phys * k_row + hd) / 2 + col / 32;
            let scale = h2f((got[2 * word] as u16) | ((got[2 * word + 1] as u16) << 8));
            let deq = i8 * scale;
            worst = f32::max(worst, (deq - want).abs());
        }
    }
    assert!(worst < 0.05,
        "paged store dequantized off by {worst} (a page landed in the wrong slot?): table {table_host:?}");
}