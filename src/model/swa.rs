use super::cpu_kv::KvBuf;

/// Map logical token position `pos` to its physical row slot in a KV cache.
/// - `window == 0`: full-attention unbounded storage (slot = `pos`).
/// - `window > 0`: bounded sliding-window ring buffer (slot = `pos % window`).
#[inline]
pub(crate) fn ring_slot(pos: usize, window: usize) -> usize {
    if window > 0 { pos % window } else { pos }
}

/// Store one K or V row at logical position `pos`.
/// - `window == 0`: full-attention unbounded append (physical slot = `pos`).
/// - `window > 0`: bounded sliding-window ring buffer of at most `window` rows (physical slot = `pos % window`),
///   growing with exact capacity up to `window * row.len()` and reusing expired slots in place thereafter.
pub(crate) fn write_row(buf: &mut KvBuf, pos: usize, row: &[f32], window: usize) {
    if window == 0 {
        buf.push_f32(row);
        return;
    }
    let width = row.len();
    let max_elems = window * width;
    let slot = ring_slot(pos, window);
    let off = slot * width;
    if buf.len() < max_elems && off == buf.len() {
        if buf.len() + width > buf.capacity() {
            let target = (buf.capacity() * 2).max(width).min(max_elems);
            buf.reserve_exact(target - buf.len());
        }
        buf.push_f32(row);
    } else {
        if buf.len() < off + width {
            let need = (off + width).min(max_elems);
            if need > buf.capacity() {
                buf.reserve_exact(need - buf.len());
            }
            buf.resize_zero(need);
        }
        buf.write_slice_f32(off, row);
    }
}

#[cfg(test)]
mod tests {
    use crate::gguf::Gguf;
    use crate::model::{CpuKvPrecision, LayerState, Model, State};

    #[test]
    fn cpu_swa_ring_matches_unbounded_reference_f32_and_f16() {
        let p = std::env::temp_dir().join(format!("strata-cpu-swa-ring-{}.gguf", std::process::id()));
        // 2-layer Qwen3 with mixed local SWA (layer 0, W=4) and full attention (layer 1).
        let w = 4usize;
        {
            let s = |b: &mut Vec<u8>, v: &str| { b.extend((v.len() as u64).to_le_bytes()); b.extend(v.as_bytes()); };
            let (mut kv, mut n_kv) = (Vec::new(), 0u64);
            let mut put = |k: &str, t: u32, payload: &[u8]| { s(&mut kv, k); kv.extend(t.to_le_bytes()); kv.extend(payload); n_kv += 1; };
            let mut arch = Vec::new(); s(&mut arch, "qwen3");
            put("general.architecture", 8, &arch);
            for (k, v) in [("block_count", 2u32), ("embedding_length", 16), ("attention.head_count", 2),
                ("attention.head_count_kv", 1), ("attention.key_length", 8), ("feed_forward_length", 16),
                ("context_length", 64), ("attention.sliding_window", w as u32)] {
                put(&format!("qwen3.{k}"), 4, &v.to_le_bytes());
            }
            put("qwen3.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());
            put("qwen3.rope.freq_base", 6, &10000.0f32.to_le_bytes());
            let mut pat = 7u32.to_le_bytes().to_vec();
            pat.extend(2u64.to_le_bytes());
            pat.extend([1u8, 0u8]);
            put("qwen3.attention.sliding_window_pattern", 9, &pat);
            let mut tensors: Vec<(String, Vec<u64>)> = vec![
                ("token_embd.weight".into(), vec![16, 32]), ("output_norm.weight".into(), vec![16]), ("output.weight".into(), vec![16, 32]),
            ];
            for il in 0..2 {
                for (suf, dims) in [
                    ("attn_norm", vec![16]), ("ffn_norm", vec![16]), ("attn_q_norm", vec![8]), ("attn_k_norm", vec![8]),
                    ("attn_q", vec![16, 16]), ("attn_k", vec![16, 8]), ("attn_v", vec![16, 8]), ("attn_output", vec![16, 16]),
                    ("ffn_gate", vec![16, 16]), ("ffn_up", vec![16, 16]), ("ffn_down", vec![16, 16]),
                ] {
                    tensors.push((format!("blk.{il}.{suf}.weight"), dims));
                }
            }
            let mut g = b"GGUF".to_vec();
            g.extend(3u32.to_le_bytes());
            g.extend((tensors.len() as u64).to_le_bytes());
            g.extend(n_kv.to_le_bytes());
            g.extend(kv);
            let (mut off, mut blobs, mut seed) = (0u64, Vec::new(), 17u32);
            for (name, dims) in &tensors {
                s(&mut g, name);
                g.extend((dims.len() as u32).to_le_bytes());
                for &d in dims { g.extend(d.to_le_bytes()); }
                g.extend(0u32.to_le_bytes());
                g.extend(off.to_le_bytes());
                let n = dims.iter().product::<u64>() as usize;
                let norm = name.ends_with("_norm.weight");
                let mut blob = Vec::with_capacity(n * 4);
                for _ in 0..n {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let v = if norm { 1.0f32 } else { (seed >> 8) as f32 / 134217728.0 - 0.0625 };
                    blob.extend(v.to_le_bytes());
                }
                while blob.len() % 32 != 0 { blob.push(0); }
                off += blob.len() as u64;
                blobs.push(blob);
            }
            while g.len() % 32 != 0 { g.push(0); }
            for b in blobs { g.extend(b); }
            std::fs::write(&p, g).unwrap();
        }
        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();
        let mut qsa_cfg = m.cfg.clone();
        qsa_cfg.idx_top_k = 4;
        let qsa_state = State::new(&qsa_cfg);
        let LayerState::Attn { window, .. } = &qsa_state.layers[0] else { panic!("attention layer") };
        assert_eq!(*window, 0, "QSA may select cells outside the local window");

        assert_eq!(m.cfg.n_layer, 2);
        assert_eq!(m.cfg.swa, [true, false]);
        assert_eq!(m.cfg.n_swa, w);
        let row_elems = m.cfg.n_head_kv * m.cfg.head_dim;
        // 14 tokens = 3*W + 2, crossing W-1 (3), W (4), W+1 (5), >2W (9), and repeated ring wraparound.
        let tokens: Vec<u32> = (0..14).map(|i| (i * 5 + 1) % m.cfg.n_vocab as u32).collect();

        let mut f32_unbounded_bytes = (0usize, 0usize);
        let mut f16_bounded_bytes = (0usize, 0usize);
        let mut last_f32 = Vec::new();
        let mut last_f16 = Vec::new();
        for prec in [CpuKvPrecision::F32, CpuKvPrecision::F16] {
            let eb = prec.elem_bytes();
            let mut bounded = State::new_with_kv(&m.cfg, prec);
            // Identically masked unbounded reference: same `m.cfg.swa`/`n_swa`, but `window = 0` on all layers.
            let mut unbounded = State::new_with_kv(&m.cfg, prec);
            for l in &mut unbounded.layers {
                if let LayerState::Attn { window, .. } = l { *window = 0; }
            }

            let mut last_step = Vec::new();
            for (step_idx, &tok) in tokens.iter().enumerate() {
                let got = m.step(&mut bounded, tok);
                let want = m.step(&mut unbounded, tok);
                assert_eq!(got, want, "bounded vs unbounded SWA mismatch at pos {step_idx} ({:?})", prec);
                assert_eq!(bounded.pos, step_idx + 1);
                assert_eq!(bounded.rope_pos, [(step_idx + 1) as i32; 4]);
                for (il, l) in bounded.layers.iter().enumerate() {
                    let LayerState::Attn { k, v, window, .. } = l else { unreachable!() };
                    if il == 0 {
                        assert_eq!(*window, w);
                        let live = (step_idx + 1).min(w);
                        assert_eq!(k.len(), live * row_elems);
                        assert_eq!(v.len(), live * row_elems);
                        assert!(k.allocated_bytes() <= w * row_elems * eb, "SWA K capacity exceeded window");
                        assert!(v.allocated_bytes() <= w * row_elems * eb, "SWA V capacity exceeded window");
                    } else {
                        assert_eq!(*window, 0);
                        assert_eq!(k.len(), (step_idx + 1) * row_elems);
                        assert_eq!(v.len(), (step_idx + 1) * row_elems);
                    }
                }
                last_step = got;
            }
            if prec == CpuKvPrecision::F32 {
                f32_unbounded_bytes = (unbounded.kv_logical_bytes(), unbounded.kv_allocated_bytes());
                last_f32 = last_step.clone();
            } else {
                f16_bounded_bytes = (bounded.kv_logical_bytes(), bounded.kv_allocated_bytes());
                last_f16 = last_step.clone();
            }

            // Single chunk exceeding window (`tokens.len() = 14 > 3W`) must match incremental decode bit-for-bit.
            let mut chunked = State::new_with_kv(&m.cfg, prec);
            let got_chunk = m.prefill(&mut chunked, &tokens, &mut |_| {});
            assert_eq!(got_chunk, last_step, "chunked prefill (>W) mismatch ({:?})", prec);
            assert_eq!(chunked.pos, tokens.len());
            assert_eq!(chunked.kv_logical_bytes(), bounded.kv_logical_bytes());

            // Prefill-to-decode transition across wraparound: prefill 6 tokens (>W), then decode remaining 8.
            let mut split = State::new_with_kv(&m.cfg, prec);
            m.prefill(&mut split, &tokens[..6], &mut |_| {});
            let mut last_split = Vec::new();
            for &tok in &tokens[6..] { last_split = m.step(&mut split, tok); }
            assert_eq!(last_split, last_step, "prefill-to-decode mismatch ({:?})", prec);

            // Reset clears storage and reproduces identical results on reuse.
            bounded.reset(&m.cfg);
            assert_eq!(bounded.kv_logical_bytes(), 0);
            assert_eq!(m.prefill(&mut bounded, &tokens, &mut |_| {}), last_step);
        }
        let max_err = last_f32.iter().zip(&last_f16).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!(
            "qwen3-2L-swa (W={w}, T={}): unbounded F32 logical={}B alloc={}B | bounded F16 logical={}B alloc={}B | max |F16-F32|={max_err:.3e}",
            tokens.len(), f32_unbounded_bytes.0, f32_unbounded_bytes.1, f16_bounded_bytes.0, f16_bounded_bytes.1
        );
        assert!(max_err < 2e-3, "F16 vs F32 SWA max logit diff {max_err}");
        let _ = std::fs::remove_file(&p);
    }
}
