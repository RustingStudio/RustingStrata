fn rh(x: f32) -> f32 { half::f16::from_f32(x).to_f32() }

/// llama.cpp's CPU decode attention (flash_attn_ext_f16_one_chunk with 6 threads, then reduce_partials), optionally gated.
pub fn llama_attn(q: &[f32], kc: &[u16], vc: &[u16], qg: Option<&[f32]>, n_pos: usize, nh: usize, nkv: usize, hd: usize, scale: f32) -> Vec<f32> {
    let f = |b: u16| half::f16::from_bits(b).to_f32();
    let n_kv = n_pos.div_ceil(256) * 256;
    let nc = if n_kv >= 512 { 6 } else { 1 };
    let cs = n_kv.div_ceil(nc);
    let mut out = vec![0f32; nh * hd];
    for h in 0..nh {
        let g = h / (nh / nkv);
        let qh: Vec<f32> = q[h * hd..][..hd].iter().map(|&x| rh(x)).collect();
        let (mut mf, mut sf, mut vf) = (f32::NEG_INFINITY, 0f32, vec![0f32; hd]);
        for c in 0..nc {
            let (p0, p1) = (c * cs, n_pos.min(c * cs + cs));
            if p0 >= p1 { continue; }
            let (mut m, mut l, mut acc) = (f32::NEG_INFINITY, 0f32, vec![0f32; hd]);
            for t in p0..p1 {
                let r = (t * nkv + g) * hd;
                let s = (0..hd).map(|d| qh[d] * f(kc[r + d])).sum::<f32>() * scale;
                let (mut ms, mut vs) = (1f32, 1f32);
                if s > m { ms = (m - s).exp(); m = s; acc.iter_mut().for_each(|a| *a = rh(*a * ms)); } else { vs = (s - m).exp(); }
                for d in 0..hd { acc[d] = rh(f(vc[r + d]).mul_add(vs, acc[d])); }
                l = l * ms + vs;
            }
            let mn = mf.max(m);
            let (so, sn) = ((mf - mn).exp(), (m - mn).exp());
            for d in 0..hd { vf[d] = vf[d] * so + acc[d] * sn; }
            sf = sf * so + l * sn;
            mf = mn;
        }
        for d in 0..hd { out[h * hd + d] = vf[d] / sf / qg.map_or(1.0, |gate| 1.0 + (-gate[h * 2 * hd + hd + d]).exp()); }
    }
    out
}
