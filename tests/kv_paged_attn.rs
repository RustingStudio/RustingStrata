//! The gpu_model paged KV kernels' pointer math on Vulkan (Stage A of the paged port): the paged `kv_store_paged`
//! writes the same bytes the contiguous `kv_store` writes at the table-resolved pool rows, and the paged decode /
//! prefill attention reads them bit-identically to the contiguous kernels over the same values. qwen4exp runs through
//! the gpu_model path (not inkling2), so these kernels are its paged decode/prefill/store; the addressing mirrors
//! `ink_attn_paged`'s (pool slot >= 0, streamed ring slot -1 - ring, the i32::MIN guard in `kv_resolve`). Small buffers
//! + a tiny GQA shape, since Ember uses ~12GB of the only GPU. q8 K / q8 V (the paged cache's target mode) in the first
//! three; one f16 test covers the UV4/WIDE load paths at the model's head_dim 256.
mod common;
use common::{down, up};
use rusting_strata::backend::{Backend, ATT_SPLITS};

/// Vk::new with the KV mode forced through the env (`Some(("q8", "q8"))`) or left at the default (f16), serialized
/// around creation like the kv_paged/kv_runtime tests (the env race they hit; see memory #100).
fn vk_for_q8() -> anyhow::Result<Box<dyn Backend>> {
    unsafe { std::env::set_var("STRATA_KV_K", "q8"); std::env::set_var("STRATA_KV_V", "q8"); }
    let be = common::paged_backend_new();
    unsafe { std::env::remove_var("STRATA_KV_K"); std::env::remove_var("STRATA_KV_V"); }
    be
}

/// The q8 row of a constant decoded value: hd i8 bytes of `iv`, then hd/32 f16 1.0 scales (0x00 0x3C), so every value
/// decodes to rh(iv * 1.0) = iv exactly (the kv_paged tests' rows).
fn q8_row(iv: u8, hd: usize) -> Vec<u8> {
    let mut row = vec![iv; hd];
    for _ in 0..hd / 32 { row.push(0x00); row.push(0x3C); }
    row
}

/// Bit-exact compare of two f32 outputs (on Vulkan the paged change is addressing only, so the arithmetic must not
/// move — one shader, one pipeline). On HIP the contiguous and paged kernels are separate instantiations of the same
/// source and hiprtc may contract FMAs differently between them: the last bits may move there, while an addressing
/// error would be O(1) — far past this tolerance — so HIP compares with 1e-5 instead of bit-exactness.
fn assert_same(tag: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{tag}: lengths differ");
    let hip = std::env::var("STRATA_TEST_BACKEND").as_deref() == Ok("hip");
    let mut worst = 0.0f32;
    let mut n_bad = 0;
    for (a, b) in got.iter().zip(want.iter()) {
        let d = (a - b).abs();
        // Bit-equal (including NaN == NaN) always passes; HIP additionally allows the last-bits contraction drift.
        if a.to_bits() == b.to_bits() || (hip && d <= 1e-5) { continue; }
        n_bad += 1;
        worst = worst.max(d);
    }
    let got_len = got.len();
    assert_eq!(n_bad, 0, "{tag}: {n_bad} of {got_len} values differ (worst {worst}); got {:?}, want {:?}",
        &got[..got.len().min(6)], &want[..want.len().min(6)]);
}

#[test]
fn kv_store_paged_writes_the_rows_contiguous_store_writes() {
    // The store's page-table addressing: 4 tokens at positions 0..4 (page 0), the table placing page 0 at pool slot 1,
    // so the pool's physical rows are slot 1's (phys = 1 * page_size + cell). The contiguous store at the same positions
    // must land the identical bytes (same kv_put, same mode) at rows 0..4. q8, serialized around Vk::new.
    let _gpu = common::gpu_lock();
    let vk = match vk_for_q8() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: no Vulkan device: {e:#}"); return; }
    };
    let g: &dyn Backend = &*vk;

    let (hd, nkv, page_size, n_pages, t) = (64usize, 1usize, 4usize, 2usize, 4usize);
    let (n, n_kv) = (nkv * hd, n_pages * page_size);
    let k_row = hd + hd / 16;   // q8 row at nkv 1: hd i8 + hd/32 f16 scales = 68 bytes per position
    // Distinct k/v values per cell, so a wrong physical row lands different bytes.
    let k_host: Vec<f32> = (0..t * n).map(|i| (i as f32) * 0.125 - 1.0).collect();
    let v_host: Vec<f32> = (0..t * n).map(|i| -(i as f32) * 0.0625).collect();
    let (kb, vb, stepb) = (up(g, &k_host), up(g, &v_host), up(g, &[0i32]));

    // The contiguous cache (n_kv positions of n values, q8) and the 2-slot pool.
    let (kc, vc) = (g.zeros::<u8>(n_kv * k_row).unwrap(), g.zeros::<u8>(n_kv * k_row).unwrap());
    let (pool_k, pool_v) = (g.zeros::<u8>(2 * page_size * k_row).unwrap(), g.zeros::<u8>(2 * page_size * k_row).unwrap());
    let tableb = up(g, &[1i32, -1i32]);   // page 0 resident at pool slot 1; page 1 streamed (never written here)

    g.kv_store(kb.addr(), vb.addr(), kc.addr(), vc.addr(), n, t, stepb.addr(), hd).unwrap();
    g.kv_store_paged(kb.addr(), vb.addr(), pool_k.addr(), pool_v.addr(), tableb.addr(), n, t, stepb.addr(), hd, page_size).unwrap();
    g.sync().unwrap();

    // Pool slot 1's rows (phys = page_size + cell) are the contiguous cache's positions 0..t, K and V.
    let (got_k, want_k) = (down::<u8>(g, &pool_k), down::<u8>(g, &kc));
    let (got_v, want_v) = (down::<u8>(g, &pool_v), down::<u8>(g, &vc));
    for r in 0..t {
        assert_eq!(&got_k[(page_size + r) * k_row..(page_size + r + 1) * k_row], &want_k[r * k_row..(r + 1) * k_row],
            "K row {r}: the paged store's pool row differs from the contiguous store's");
        assert_eq!(&got_v[(page_size + r) * k_row..(page_size + r + 1) * k_row], &want_v[r * k_row..(r + 1) * k_row],
            "V row {r}: the paged store's pool row differs from the contiguous store's");
    }
}

#[test]
fn attn_decode_q_paged_matches_contiguous_decode_q8() {
    // The decode's page-table addressing at both quantized load widths: hd 64 (ldkv2 word-pair loads) and hd 128
    // (ldkv4 uvec2 loads), one query token at position 7 over the 2-page (8-cell) context, page 0 resident at pool
    // slot 0 (values 1.0), page 1 streamed at ring page 0 (values 2.0). Both gq regimes (gq_min 0: the GQA entry;
    // i32::MAX: the G = 1 entry). The paged output must be bit-identical to the contiguous one over the same values.
    let _gpu = common::gpu_lock();
    let vk = match vk_for_q8() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: no Vulkan device: {e:#}"); return; }
    };
    let g: &dyn Backend = &*vk;

    let (nkv, nh, page_size, n_pages, nt, pos) = (1usize, 2usize, 4usize, 2usize, 1usize, 7usize);
    let n_kv = n_pages * page_size;   // 8
    for hd in [64usize, 128usize] {
        let k_row = hd + hd / 16;
        let scale = 1.0f32 / (hd as f32).sqrt();
        // The hand-built caches: positions 0..4 decode to 1.0 (pool page 0), 4..8 to 2.0 (ring page 0).
        let row_1 = q8_row(1, hd);
        let row_2 = q8_row(2, hd);
        assert_eq!(row_1.len(), k_row);
        let cache_host: Vec<u8> = (0..n_kv).flat_map(|p| if p < page_size { row_1.iter() } else { row_2.iter() }.map(|x| *x)).collect();
        let pool_host: Vec<u8> = (0..page_size).flat_map(|_| row_1.iter().map(|x| *x)).collect();   // pool slot 0: page 0
        let ring_host: Vec<u8> = (0..page_size).flat_map(|_| row_2.iter().map(|x| *x)).collect();   // ring page 0: page 1
        let table_host = [0i32, -1i32];
        let q_host: Vec<f32> = (0..nt * nh * hd).map(|_| 1.0f32).collect();
        let step_host: Vec<i32> = vec![pos as i32, 0];

        let (kc, vc) = (up(g, &cache_host), up(g, &cache_host));
        let (pool_k, pool_v, ring_k, ring_v, tableb) =
            (up(g, &pool_host), up(g, &pool_host), up(g, &ring_host), up(g, &ring_host), up(g, &table_host));
        let (qb, stepb) = (up(g, &q_host), up(g, &step_host));
        let part_sz = nt * nh * ATT_SPLITS * (hd + 2);
        let (part_c, part_p) = (g.zeros::<f32>(part_sz).unwrap(), g.zeros::<f32>(part_sz).unwrap());
        let (out_c, out_p) = (g.zeros::<f32>(nt * nh * hd).unwrap(), g.zeros::<f32>(nt * nh * hd).unwrap());

        for gq_min in [0i32, i32::MAX] {
            g.attn_decode_q(qb.addr(), kc.addr(), vc.addr(), 0, out_c.addr(), part_c.addr(), stepb.addr(),
                nh, nkv, hd, scale, gq_min, nt, 0, 0, 0, 0, 0).unwrap();
            g.attn_decode_q_paged(qb.addr(), pool_k.addr(), pool_v.addr(), ring_k.addr(), ring_v.addr(), tableb.addr(),
                0, out_p.addr(), part_p.addr(), stepb.addr(), nh, nkv, hd, scale, gq_min, nt, page_size, 0, 0, 0, 0, 0).unwrap();
            g.sync().unwrap();
            assert_same(&format!("decode hd {hd} gq_min {gq_min}"), &down::<f32>(g, &out_p), &down::<f32>(g, &out_c));
            g.put(&vec![0.0f32; nt * nh * hd], &out_c, 0).unwrap();
            g.put(&vec![0.0f32; nt * nh * hd], &out_p, 0).unwrap();
        }
    }
}

#[test]
fn attn_prefill_m_paged_matches_contiguous_prefill_q8() {
    // The prefill's page-table addressing: 8 causal query tokens at positions 0..8 over the 2-page context (the last
    // token's keys span both pages), page 0 resident at pool slot 0 (1.0), page 1 streamed at ring page 0 (2.0).
    // The paged output must be bit-identical to the contiguous one (the coop or dp kernel, whichever the device runs).
    let _gpu = common::gpu_lock();
    let vk = match vk_for_q8() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: no Vulkan device: {e:#}"); return; }
    };
    let g: &dyn Backend = &*vk;

    let (hd, nkv, nh, page_size, n_pages, nt) = (64usize, 1usize, 2usize, 4usize, 2usize, 8usize);
    let n_kv = n_pages * page_size;   // 8
    let k_row = hd + hd / 16;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let row_1 = q8_row(1, hd);
    let row_2 = q8_row(2, hd);
    assert_eq!(row_1.len(), k_row);
    let cache_host: Vec<u8> = (0..n_kv).flat_map(|p| if p < page_size { row_1.iter() } else { row_2.iter() }.map(|x| *x)).collect();
    let pool_host: Vec<u8> = (0..page_size).flat_map(|_| row_1.iter().map(|x| *x)).collect();
    let ring_host: Vec<u8> = (0..page_size).flat_map(|_| row_2.iter().map(|x| *x)).collect();
    let table_host = [0i32, -1i32];
    let q_host: Vec<f32> = (0..nt * nh * hd).map(|_| 1.0f32).collect();
    let step_host = [0i32];

    let (kc, vc) = (up(g, &cache_host), up(g, &cache_host));
    let (pool_k, pool_v, ring_k, ring_v, tableb) =
        (up(g, &pool_host), up(g, &pool_host), up(g, &ring_host), up(g, &ring_host), up(g, &table_host));
    let (qb, stepb) = (up(g, &q_host), up(g, &step_host));
    let (out_c, out_p) = (g.zeros::<f32>(nt * nh * hd).unwrap(), g.zeros::<f32>(nt * nh * hd).unwrap());

    g.attn_prefill_m(qb.addr(), kc.addr(), vc.addr(), 0, out_c.addr(), stepb.addr(), nt, nh, nkv, hd, scale, 0, 0, 0, 0).unwrap();
    g.attn_prefill_m_paged(qb.addr(), pool_k.addr(), pool_v.addr(), ring_k.addr(), ring_v.addr(), tableb.addr(),
        0, out_p.addr(), stepb.addr(), nt, nh, nkv, hd, scale, page_size, 0, 0, 0, 0).unwrap();
    g.sync().unwrap();
    assert_same("prefill q8", &down::<f32>(g, &out_p), &down::<f32>(g, &out_c));
}

#[test]
fn paged_attention_matches_contiguous_f16() {
    // The f16 (mode 0) load paths at the model's head_dim: the decode's WIDE uvec4 loads (nt >= 2, PER % 8 == 0 at
    // hd 256) and the prefill's UV4 tile loads. Same 2-page layout (pool 1.0, ring 2.0) in f16 bits (0x3C00, 0x4000).
    let _gpu = common::gpu_lock();
    let vk = match common::paged_backend_new() {   // no STRATA_KV_*: the default f16 cache
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: no Vulkan device: {e:#}"); return; }
    };
    let g: &dyn Backend = &*vk;

    let (hd, nkv, nh, page_size, n_pages) = (256usize, 1usize, 2usize, 4usize, 2usize);
    let n_kv = n_pages * page_size;   // 8
    let row_1 = vec![0x3C00u16; hd];   // f16 1.0
    let row_2 = vec![0x4000u16; hd];   // f16 2.0
    let cache_host: Vec<u16> = (0..n_kv).flat_map(|p| if p < page_size { row_1.iter() } else { row_2.iter() }.map(|x| *x)).collect();
    let pool_host: Vec<u16> = (0..page_size).flat_map(|_| row_1.iter().map(|x| *x)).collect();
    let ring_host: Vec<u16> = (0..page_size).flat_map(|_| row_2.iter().map(|x| *x)).collect();
    let table_host = [0i32, -1i32];
    let (kc, vc) = (up(g, &cache_host), up(g, &cache_host));
    let (pool_k, pool_v, ring_k, ring_v, tableb) =
        (up(g, &pool_host), up(g, &pool_host), up(g, &ring_host), up(g, &ring_host), up(g, &table_host));

    // Decode: 2 tokens (the WIDE path) at positions 6 and 7.
    let (nt_d, scale_d) = (2usize, 1.0f32 / (hd as f32).sqrt());
    let q_d: Vec<f32> = (0..nt_d * nh * hd).map(|_| 1.0f32).collect();
    let step_d = up(g, &[6i32, 0, 7i32, 0]);   // [position, worker seq] per token (`nt_d` = 2)
    let qb_d = up(g, &q_d);
    let part_sz = nt_d * nh * ATT_SPLITS * (hd + 2);
    let (part_c, part_p) = (g.zeros::<f32>(part_sz).unwrap(), g.zeros::<f32>(part_sz).unwrap());
    let (out_c, out_p) = (g.zeros::<f32>(nt_d * nh * hd).unwrap(), g.zeros::<f32>(nt_d * nh * hd).unwrap());
    g.attn_decode_q(qb_d.addr(), kc.addr(), vc.addr(), 0, out_c.addr(), part_c.addr(), step_d.addr(),
        nh, nkv, hd, scale_d, 0, nt_d, 0, 0, 0, 0, 0).unwrap();
    g.attn_decode_q_paged(qb_d.addr(), pool_k.addr(), pool_v.addr(), ring_k.addr(), ring_v.addr(), tableb.addr(),
        0, out_p.addr(), part_p.addr(), step_d.addr(), nh, nkv, hd, scale_d, 0, nt_d, page_size, 0, 0, 0, 0, 0).unwrap();
    g.sync().unwrap();
    assert_same("decode f16 WIDE", &down::<f32>(g, &out_p), &down::<f32>(g, &out_c));

    // Prefill: 8 causal tokens at positions 0..8.
    let nt_p = 8usize;
    let q_p: Vec<f32> = (0..nt_p * nh * hd).map(|_| 1.0f32).collect();
    let step_p = up(g, &[0i32]);
    let qb_p = up(g, &q_p);
    let (outc2, outp2) = (g.zeros::<f32>(nt_p * nh * hd).unwrap(), g.zeros::<f32>(nt_p * nh * hd).unwrap());
    g.attn_prefill_m(qb_p.addr(), kc.addr(), vc.addr(), 0, outc2.addr(), step_p.addr(), nt_p, nh, nkv, hd, scale_d, 0, 0, 0, 0).unwrap();
    g.attn_prefill_m_paged(qb_p.addr(), pool_k.addr(), pool_v.addr(), ring_k.addr(), ring_v.addr(), tableb.addr(),
        0, outp2.addr(), step_p.addr(), nt_p, nh, nkv, hd, scale_d, page_size, 0, 0, 0, 0).unwrap();
    g.sync().unwrap();
    assert_same("prefill f16", &down::<f32>(g, &outp2), &down::<f32>(g, &outc2));
}

/// The qwen4exp shape the paged path had not covered: q8 at hd 256 (272-byte head rows: 256 i8 + 8 f16 scales),
/// GQA 16:2, the output gate, and QSA's selection on both sides ‒ decode's `sel` cell list and prefill's block mask
/// `qm` ‒ across a resident pool page and a streamed ring page. The caches are built by the stores themselves (the
/// paged store must land the contiguous store's exact bytes at hd 256, K and V), then each attention reads its side:
/// page 0 from the pool, page 1 from the ring. Any q8 scale-stride or kv_resolve stride bug at hd 256 moves bits here.
#[test]
fn kv_paged_q8_hd256_qsa_q_gate_matches_contiguous() {
    let _gpu = common::gpu_lock();
    let vk = match vk_for_q8() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: no Vulkan device: {e:#}"); return; }
    };
    let g: &dyn Backend = &*vk;

    let (hd, nh, nkv, page_size, n_pages, nt, t_pre) = (256usize, 16usize, 2usize, 4usize, 2usize, 1usize, 8usize);
    let (n_kv, n) = (n_pages * page_size, nkv * hd);          // 8 positions, 512 values each
    let k_row = hd + hd / 16;                                  // 272 bytes per (position, head) row
    let pos_bytes = nkv * k_row;                               // 544 bytes per position
    let scale = 1.0f32 / (hd as f32).sqrt();
    // Distinct values per value index, so a wrong physical row or scale stride lands different bytes.
    let k_host: Vec<f32> = (0..n_kv * n).map(|i| ((i * 2654435761usize) % 4096) as f32 / 64.0 - 32.0).collect();
    let v_host: Vec<f32> = (0..n_kv * n).map(|i| ((i * 1103515245usize) % 2048) as f32 / 64.0 - 16.0).collect();
    let (kb, vb, step0) = (up(g, &k_host), up(g, &v_host), up(g, &[0i32]));

    // Both caches built by the stores: contiguous at positions 0..8, paged with both pages resident (table [0, 1]).
    let (kc, vc) = (g.zeros::<u8>(n_kv * pos_bytes).unwrap(), g.zeros::<u8>(n_kv * pos_bytes).unwrap());
    // The pool holds n_slots pages of page_size positions each: n_pages * page_size * pos_bytes bytes.
    let (pool_k, pool_v) = (g.zeros::<u8>(n_pages * page_size * pos_bytes).unwrap(), g.zeros::<u8>(n_pages * page_size * pos_bytes).unwrap());
    let table_store = up(g, &[0i32, 1i32]);
    g.kv_store(kb.addr(), vb.addr(), kc.addr(), vc.addr(), n, n_kv, step0.addr(), hd).unwrap();
    g.kv_store_paged(kb.addr(), vb.addr(), pool_k.addr(), pool_v.addr(), table_store.addr(), n, n_kv, step0.addr(), hd, page_size).unwrap();
    g.sync().unwrap();
    let (got_k, want_k) = (down::<u8>(g, &pool_k), down::<u8>(g, &kc));
    let (got_v, want_v) = (down::<u8>(g, &pool_v), down::<u8>(g, &vc));
    assert_eq!(got_k, want_k, "the paged store's bytes differ from the contiguous store's at hd 256 (K)");
    assert_eq!(got_v, want_v, "the paged store's bytes differ from the contiguous store's at hd 256 (V)");

    // The attention layout: page 0 resident at pool slot 0, page 1 streamed at ring page 0 (the ring holds slot 1's
    // rows). The tables: [0, -1].
    let slot_bytes = page_size * pos_bytes;
    let (ring_k, ring_v) = (up(g, &got_k[slot_bytes..]), up(g, &got_v[slot_bytes..]));
    let table_attn = up(g, &[0i32, -1i32]);

    // The output gate: distinct finite values, 2 * hd per head (as the model's `qg` buffers).
    let qg_host: Vec<f32> = (0..t_pre * nh * 2 * hd).map(|i| (i % 7) as f32 * 0.25 - 0.75).collect();
    let qgb = up(g, &qg_host);

    // Decode: one token at position 7, QSA's sel cell list spanning both pages (count 5: cells 0, 2, 3, 5, 7).
    let sst = 16usize;
    let mut sel_host = vec![0i32; sst];
    sel_host[0] = 5;
    sel_host[1..6].copy_from_slice(&[0, 2, 3, 5, 7]);
    let selb = up(g, &sel_host);
    let (qc, _qp) = (up(g, &vec![0.5f32; nh * hd]), up(g, &vec![0.5f32; nh * hd]));
    let step7 = up(g, &[7i32, 0]);
    let part_sz = nt * nh * ATT_SPLITS * (hd + 2);
    for gq_min in [0i32, i32::MAX] {
        let (out_c, out_p) = (g.zeros::<f32>(nt * nh * hd).unwrap(), g.zeros::<f32>(nt * nh * hd).unwrap());
        let (part_c, part_p) = (g.zeros::<f32>(part_sz).unwrap(), g.zeros::<f32>(part_sz).unwrap());
        g.attn_decode_q(qc.addr(), kc.addr(), vc.addr(), qgb.addr(), out_c.addr(), part_c.addr(), step7.addr(),
            nh, nkv, hd, scale, gq_min, nt, 0, selb.addr(), sst, 0, 0).unwrap();
        g.attn_decode_q_paged(qc.addr(), pool_k.addr(), pool_v.addr(), ring_k.addr(), ring_v.addr(), table_attn.addr(),
            qgb.addr(), out_p.addr(), part_p.addr(), step7.addr(), nh, nkv, hd, scale, gq_min, nt, page_size, 0,
            selb.addr(), sst, 0, 0).unwrap();
        g.sync().unwrap();
        assert_same(&format!("decode q8 hd 256 sel gq_min {gq_min}"), &down::<f32>(g, &out_p), &down::<f32>(g, &out_c));
    }

    // Prefill: 8 causal query tokens at positions 0..8, QSA's block mask (mw 1 word a row): every row selects block 0
    // (page 0); rows 4..8 also select block 1 (page 1).
    let mw = 1usize;
    let qm_host: Vec<u32> = (0..t_pre).map(|r| if r >= 4 { 0b11 } else { 0b01 }).collect();
    let qmb = up(g, &qm_host);
    let (q_pre_c, q_pre_p) = (up(g, &vec![0.25f32; t_pre * nh * hd]), up(g, &vec![0.25f32; t_pre * nh * hd]));
    let (out_c, out_p) = (g.zeros::<f32>(t_pre * nh * hd).unwrap(), g.zeros::<f32>(t_pre * nh * hd).unwrap());
    g.attn_prefill_m(q_pre_c.addr(), kc.addr(), vc.addr(), qgb.addr(), out_c.addr(), step0.addr(),
        t_pre, nh, nkv, hd, scale, qmb.addr(), mw, 0, 0).unwrap();
    g.attn_prefill_m_paged(q_pre_p.addr(), pool_k.addr(), pool_v.addr(), ring_k.addr(), ring_v.addr(), table_attn.addr(),
        qgb.addr(), out_p.addr(), step0.addr(), t_pre, nh, nkv, hd, scale, page_size, qmb.addr(), mw, 0, 0).unwrap();
    g.sync().unwrap();
    assert_same("prefill q8 hd 256 qm", &down::<f32>(g, &out_p), &down::<f32>(g, &out_c));
}

/// The production-scale QSA prefill parity: t 256 query rows at position 768 over a 1024-position context in
/// 256-cell pages (the production PAGE_SIZE ‒ the small tests used 4), and a mask with bits spread across many
/// words (mw ~9 ‒ the small tests used 1 word, keys < 128 only). Caches built by the stores (byte parity at scale),
/// then both prefill kernels over the same values + mask: they must agree bit for bit.
#[test]
fn attn_prefill_m_paged_qsa_scale_matches_contiguous() {
    let _gpu = common::gpu_lock();
    let vk = match vk_for_q8() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: no Vulkan device: {e:#}"); return; }
    };
    let g: &dyn Backend = &*vk;

    let (hd, nh, nkv, page_size, n_pages, pos0, t) = (256usize, 16usize, 2usize, 256usize, 4usize, 768usize, 256usize);
    let (n_kv, n) = (n_pages * page_size, nkv * hd);                 // 1024 positions, 512 values each
    let pos_bytes = nkv * (hd + hd / 16);                            // 544 bytes per position
    let scale = 1.0f32 / (hd as f32).sqrt();
    let k_host: Vec<f32> = (0..n_kv * n).map(|i| ((i * 2654435761usize) % 4096) as f32 / 64.0 - 32.0).collect();
    let v_host: Vec<f32> = (0..n_kv * n).map(|i| ((i * 1103515245usize) % 2048) as f32 / 64.0 - 16.0).collect();
    let (kb, vb, step0) = (up(g, &k_host), up(g, &v_host), up(g, &[0i32]));

    let (kc, vc) = (g.zeros::<u8>(n_kv * pos_bytes).unwrap(), g.zeros::<u8>(n_kv * pos_bytes).unwrap());
    let (pool_k, pool_v) = (g.zeros::<u8>(n_pages * page_size * pos_bytes).unwrap(), g.zeros::<u8>(n_pages * page_size * pos_bytes).unwrap());
    let table_store = up(g, &(0..n_pages as i32).collect::<Vec<_>>());
    g.kv_store(kb.addr(), vb.addr(), kc.addr(), vc.addr(), n, n_kv, step0.addr(), hd).unwrap();
    g.kv_store_paged(kb.addr(), vb.addr(), pool_k.addr(), pool_v.addr(), table_store.addr(), n, n_kv, step0.addr(), hd, page_size).unwrap();
    g.sync().unwrap();
    assert_eq!(down::<u8>(g, &pool_k), down::<u8>(g, &kc), "store byte parity at scale (K)");
    assert_eq!(down::<u8>(g, &pool_v), down::<u8>(g, &vc), "store byte parity at scale (V)");

    // The mask: row r (position pos0 + r) selects blocks b < 2, every b with b % 11 == r % 7, and its own trailing
    // block ‒ bits spread across words 0..7 (keys past 128, the word stride the mw-1 tests never touched).
    let nbs = (pos0 + t) / 4;
    let mw = (nbs + 1).div_ceil(32);
    let mut qm_host = vec![0u32; t * mw];
    for r in 0..t {
        let nb = (pos0 + r + 1) / 4;
        for b in 0..nb {
            if b < 2 || b % 11 == r % 7 || b == nb - 1 { qm_host[r * mw + (b >> 5)] |= 1u32 << (b & 31); }
        }
    }
    let qmb = up(g, &qm_host);
    let q_host: Vec<f32> = (0..t * nh * hd).map(|i| ((i * 40503usize) % 1024) as f32 / 64.0 - 8.0).collect();
    let qb = up(g, &q_host);
    let stepc = up(g, &[pos0 as i32]);
    let (out_c, out_p) = (g.zeros::<f32>(t * nh * hd).unwrap(), g.zeros::<f32>(t * nh * hd).unwrap());
    g.attn_prefill_m(qb.addr(), kc.addr(), vc.addr(), 0, out_c.addr(), stepc.addr(), t, nh, nkv, hd, scale, qmb.addr(), mw, 0, 0).unwrap();
    g.attn_prefill_m_paged(qb.addr(), pool_k.addr(), pool_v.addr(), 0, 0, table_store.addr(), 0, out_p.addr(), stepc.addr(),
        t, nh, nkv, hd, scale, page_size, qmb.addr(), mw, 0, 0).unwrap();
    g.sync().unwrap();
    assert_same("prefill q8 QSA scale", &down::<f32>(g, &out_p), &down::<f32>(g, &out_c));
    // The same call twice on the same inputs must be bit-identical.
    let out_c2 = g.zeros::<f32>(t * nh * hd).unwrap();
    g.attn_prefill_m(qb.addr(), kc.addr(), vc.addr(), 0, out_c2.addr(), stepc.addr(), t, nh, nkv, hd, scale, qmb.addr(), mw, 0, 0).unwrap();
    g.sync().unwrap();
    assert_same("prefill q8 QSA scale determinism", &down::<f32>(g, &out_c2), &down::<f32>(g, &out_c));
}

/// The QSA selection kernels' determinism: the same pool + queries scored and selected twice must land the same
/// scores and the same masks bit for bit.
#[test]
fn qsa_score_select_is_deterministic() {
    let _gpu = common::gpu_lock();
    let vk = match common::paged_backend_new() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: no paged backend device: {e:#}"); return; }
    };
    let g: &dyn Backend = &*vk;

    let (t, nbs, top, sst, mw) = (64usize, 256usize, 2usize, 1 + 8 + 4, 9usize);
    // Deterministic patterns: the queries (rows of QSA_H * QSA_D = 512) and the pooled block keys (rows of 128).
    let iqn: Vec<f32> = (0..t * 512).map(|i| ((i * 2654435761usize) % 1024) as f32 / 64.0 - 8.0).collect();
    let pool: Vec<f32> = (0..nbs * 128).map(|i| ((i * 1103515245usize) % 2048) as f32 / 128.0 - 8.0).collect();
    let (qb, poolb) = (up(g, &iqn), up(g, &pool));
    let step = up(g, &[0i32]);
    let scoreb = g.zeros::<f32>(t * nbs).unwrap();
    let maskb = g.zeros::<u32>(t * mw).unwrap();

    g.qsa_select(qb.addr(), poolb.addr(), scoreb.addr(), 0, maskb.addr(), step.addr(), 0, t, nbs, top, sst, mw, 0, false).unwrap();
    g.sync().unwrap();
    let (score1, mask1) = (down::<f32>(g, &scoreb), down::<u32>(g, &maskb));

    g.put(&vec![0.0f32; t * nbs], &scoreb, 0).unwrap();
    g.put(&vec![0u32; t * mw], &maskb, 0).unwrap();
    g.qsa_select(qb.addr(), poolb.addr(), scoreb.addr(), 0, maskb.addr(), step.addr(), 0, t, nbs, top, sst, mw, 0, false).unwrap();
    g.sync().unwrap();
    let (score2, mask2) = (down::<f32>(g, &scoreb), down::<u32>(g, &maskb));

    assert_same("qsa scores determinism", &score2, &score1);
    assert_eq!(mask2, mask1, "qsa masks differ between two identical selections");
}

/// The indexer's two upstream kernels' determinism on identical inputs: the indexer GEMMs (hidden rows x the
/// k_proj/q_proj weights into the raw key/query rows) and `qsa_pool` (the block means, norms and ropes into the
/// pooled-key rows + the ring carry): two identical runs must land bit-identical outputs.
#[test]
fn qsa_indexer_kernels_are_deterministic() {
    let _gpu = common::gpu_lock();
    let vk = match common::paged_backend_new() {
        Ok(v) => v,
        Err(e) => { eprintln!("SKIP: no paged backend device: {e:#}"); return; }
    };
    let g: &dyn Backend = &*vk;

    // The GEMM link: t rows of ne hidden values through a [ne, out] weight, twice.
    let (t, ne, out) = (256usize, 64usize, 128usize);
    let h: Vec<f32> = (0..t * ne).map(|i| ((i * 2654435761usize) % 512) as f32 / 64.0 - 4.0).collect();
    let w: Vec<f32> = (0..ne * out).map(|i| ((i * 1103515245usize) % 256) as f32 / 64.0 - 2.0).collect();
    let hb = up(g, &h);
    let wt = rusting_strata::backend::GpuTensor::new(rusting_strata::quant::GgmlType::F32, out, ne, up(g, &w));
    let (y1, y2) = (g.zeros::<f32>(t * out).unwrap(), g.zeros::<f32>(t * out).unwrap());
    g.gemm_dense(&wt, t, hb.addr(), ne, y1.addr(), out, 0).unwrap();
    g.gemm_dense(&wt, t, hb.addr(), ne, y2.addr(), out, 0).unwrap();
    g.sync().unwrap();
    assert_same("indexer gemm determinism", &down::<f32>(g, &y2), &down::<f32>(g, &y1));

    // The pool link: the same raw keys pooled twice (zero ring, chunk-aligned start): the pool rows + the ring's
    // stored keys must be bit-identical.
    let (tp, nbs, n_rot) = (256usize, 64usize, 64usize);
    let ik: Vec<f32> = (0..tp * 128).map(|i| ((i * 40503usize) % 1024) as f32 / 64.0 - 8.0).collect();
    let kn: Vec<f32> = (0..128).map(|i| 1.0 + (i % 7) as f32 / 8.0).collect();
    let (ikb, knb) = (up(g, &ik), up(g, &kn));
    let (pool1, pool2) = (g.zeros::<f32>(nbs * 128).unwrap(), g.zeros::<f32>(nbs * 128).unwrap());
    let (ring1, ring2) = (g.zeros::<f32>(32 * 128).unwrap(), g.zeros::<f32>(32 * 128).unwrap());
    let step = up(g, &[0i32]);
    g.qsa_pool(ikb.addr(), ring1.addr(), pool1.addr(), knb.addr(), step.addr(), tp, n_rot, 10000.0, 1e-6, 0).unwrap();
    g.qsa_pool(ikb.addr(), ring2.addr(), pool2.addr(), knb.addr(), step.addr(), tp, n_rot, 10000.0, 1e-6, 0).unwrap();
    g.sync().unwrap();
    assert_same("qsa_pool determinism (pool rows)", &down::<f32>(g, &pool2), &down::<f32>(g, &pool1));
    assert_same("qsa_pool determinism (ring)", &down::<f32>(g, &ring2), &down::<f32>(g, &ring1));
    // The stress loop: identical dispatch pairs, 100 times (same buffers, ring rewritten each pass), every pair
    // bit-identical — the kernels have no scheduling-dependent behavior.
    let mut bad = 0;
    for i in 0..100 {
        g.qsa_pool(ikb.addr(), ring1.addr(), pool1.addr(), knb.addr(), step.addr(), tp, n_rot, 10000.0, 1e-6, 0).unwrap();
        g.qsa_pool(ikb.addr(), ring2.addr(), pool2.addr(), knb.addr(), step.addr(), tp, n_rot, 10000.0, 1e-6, 0).unwrap();
        g.sync().unwrap();
        let (a, b) = (down::<f32>(g, &pool1), down::<f32>(g, &pool2));
        if a != b { bad += 1; if bad == 1 { eprintln!("stress pass {i}: pool differs"); } }
    }
    assert_eq!(bad, 0, "qsa_pool diverged between identical dispatches in {bad} of 100 stress passes");
}