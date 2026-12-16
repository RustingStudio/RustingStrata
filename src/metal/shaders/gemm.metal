// Prefill tiled GEMM using Apple Silicon simdgroup_multiply_accumulate (BM=64, BN=64, BK=32).

struct GemmArgs {
    uint64_t w_ptr;       // dense mode weight ptr (0 in tile-list mode)
    uint64_t tiles_ptr;   // tile-list mode ptr to [w_ptr, m0 | (cnt << 32)] pairs (0 in dense mode)
    uint64_t x_ptr;
    uint64_t xrow_ptr;    // optional row indirection (0 = identity)
    uint64_t y_ptr;
    uint64_t tab_ptr;
    uint32_t rows;
    uint32_t cols;
    uint32_t n_m;         // total rows in dense mode
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t act;         // 0 = store, 1 = y = silu(y) * val, 2 = y += val
    float scale;
};

// Decode 16 consecutive elements [k0 + half_blk*16 .. +16) of a single weight row into half[16].
inline void deq16_half(
    const device uint8_t* w_row,
    uint k0,
    uint half_blk,
    uint ty,
    uint64_t tab,
    thread half out[16]
) {
    if (ty == 0u) {
        // F32
        const device float4* p = (const device float4*)(w_row + uint64_t(k0 + half_blk * 16u) * 4ul);
        for (uint i = 0u; i < 4u; i++) {
            float4 v = p[i];
            out[4u * i + 0u] = half(v.x);
            out[4u * i + 1u] = half(v.y);
            out[4u * i + 2u] = half(v.z);
            out[4u * i + 3u] = half(v.w);
        }
    } else if (ty == 1u) {
        // F16
        const device half4* p = (const device half4*)(w_row + uint64_t(k0 + half_blk * 16u) * 2ul);
        for (uint i = 0u; i < 4u; i++) {
            half4 v = p[i];
            out[4u * i + 0u] = v.x;
            out[4u * i + 1u] = v.y;
            out[4u * i + 2u] = v.z;
            out[4u * i + 3u] = v.w;
        }
    } else if (ty == 30u) {
        // BF16
        const device ushort4* p = (const device ushort4*)(w_row + uint64_t(k0 + half_blk * 16u) * 2ul);
        for (uint i = 0u; i < 4u; i++) {
            ushort4 b = p[i];
            out[4u * i + 0u] = half(as_type<float>(uint(b.x) << 16));
            out[4u * i + 1u] = half(as_type<float>(uint(b.y) << 16));
            out[4u * i + 2u] = half(as_type<float>(uint(b.z) << 16));
            out[4u * i + 3u] = half(as_type<float>(uint(b.w) << 16));
        }
    } else if (ty == 8u) {
        // Q8_0 (34 B / 32 elems)
        const device uint8_t* blk = w_row + uint64_t(k0 >> 5) * 34ul;
        float d = float(*((const device half*)blk));
        const device int8_t* qs = (const device int8_t*)(blk + 2u + half_blk * 16u);
        for (uint i = 0u; i < 16u; i++) {
            out[i] = half(float(qs[i]) * d);
        }
    } else if (ty == 2u) {
        // Q4_0 (18 B / 32 elems)
        const device uint8_t* blk = w_row + uint64_t(k0 >> 5) * 18ul;
        float d = float(*((const device half*)blk));
        const device uint8_t* qs = blk + 2u;
        uint sh = half_blk * 4u;
        for (uint i = 0u; i < 16u; i++) {
            int q = int((qs[i] >> sh) & 0xFu) - 8;
            out[i] = half(float(q) * d);
        }
    } else if (ty == 12u || ty == 13u) {
        // Q4_K (144 B / 256 elems) or Q5_K (176 B / 256 elems)
        uint sbb = (ty == 12u) ? 144u : 176u;
        const device uint8_t* sb = w_row + uint64_t(k0 >> 8) * uint64_t(sbb);
        uint sub = (k0 >> 5) & 7u;
        uint chunk = sub >> 1;
        uint is_hi = sub & 1u;
        uint4 hdr = *((const device uint4*)sb);
        uint sc, mn;
        if (sub < 4u) {
            uint sh = sub * 8u;
            sc = (hdr.y >> sh) & 63u;
            mn = (hdr.z >> sh) & 63u;
        } else {
            uint sh = (sub - 4u) * 8u;
            uint b = (hdr.w >> sh) & 0xFFu;
            sc = (b & 0xFu) | (((hdr.y >> (sh + 6u)) & 3u) << 4);
            mn = (b >> 4)   | (((hdr.z >> (sh + 6u)) & 3u) << 4);
        }
        half2 dm = as_type<half2>(hdr.x);
        float d = float(dm.x) * float(sc);
        float m = float(dm.y) * float(mn);
        const device uint8_t* qs = sb + (ty == 12u ? 16u : 48u) + chunk * 32u + half_blk * 16u;
        const device uint8_t* qh = sb + 16u + half_blk * 16u;
        uint sh = is_hi * 4u;
        for (uint i = 0u; i < 16u; i++) {
            uint q = (uint(qs[i]) >> sh) & 0xFu;
            if (ty == 13u) {
                q |= ((uint(qh[i]) >> sub) & 1u) << 4;
            }
            out[i] = half(fma(d, float(q), -m));
        }
    } else if (ty == 14u) {
        // Q6_K (210 B / 256 elems)
        const device uint8_t* sb = w_row + uint64_t(k0 >> 8) * 210ul;
        uint sub = (k0 >> 5) & 7u;
        uint n = sub >> 2;
        uint qt = sub & 3u;
        float d = float(*((const device half*)(sb + 208u)));
        float sc = float(((const device int8_t*)(sb + 192u))[8u * n + 2u * qt + half_blk]);
        float ds = d * sc;
        const device uint8_t* ql = sb + 64u * n + (qt & 1u) * 32u + half_blk * 16u;
        const device uint8_t* qh = sb + 128u + 32u * n + half_blk * 16u;
        uint ns = 4u * (qt >> 1);
        uint hs = 2u * qt;
        for (uint i = 0u; i < 16u; i++) {
            int q = int(((uint(ql[i]) >> ns) & 0xFu) | (((uint(qh[i]) >> hs) & 3u) << 4)) - 32;
            out[i] = half(ds * float(q));
        }
    } else {
        // Generic fallback via deq8 for all remaining 23 GPU-supported quant formats.
        uint k_elem = k0 + half_blk * 16u;
        uint sb_idx = k_elem >> 8;
        uint sub0 = (k_elem & 255u) >> 3;
        const device uint8_t* sb = w_row + uint64_t(sb_idx) * uint64_t(sbb_for_ty(ty));
        float v0[8], v1[8];
        deq8(sb, sub0, ty, tab, v0);
        deq8(sb, sub0 + 1u, ty, tab, v1);
        for (uint i = 0u; i < 8u; i++) {
            out[i]      = half(v0[i]);
            out[8u + i] = half(v1[i]);
        }
    }
}

kernel void gemm_op(
    constant GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint STRIDE = 40u; // padded half stride to avoid bank conflicts

    uint64_t w_base;
    uint m0_tile;
    uint cur_m;
    if (a.tiles_ptr != 0ul) {
        const device uint64_t* tiles = (const device uint64_t*)a.tiles_ptr;
        uint ti = tgid.y;
        w_base = tiles[2u * ti];
        uint64_t mc = tiles[2u * ti + 1u];
        uint m0_all = uint(mc & 0xFFFFFFFFul);
        uint cnt_all = uint(mc >> 32);
        uint sub_m = tgid.z * BM;
        if (sub_m >= cnt_all) return;
        m0_tile = m0_all + sub_m;
        cur_m = min(BM, cnt_all - sub_m);
    } else {
        w_base = a.w_ptr;
        m0_tile = tgid.y * BM;
        if (m0_tile >= a.n_m) return;
        cur_m = min(BM, a.n_m - m0_tile);
    }

    uint n0_tile = tgid.x * BN;
    if (n0_tile >= a.rows) return;
    uint cur_n = min(BN, a.rows - n0_tile);

    uint64_t rb = uint64_t(rowb_for_ty(FC_TY, a.cols));
    const device uint8_t* W = (const device uint8_t*)w_base;
    const device float* X = (const device float*)a.x_ptr;
    const device int* xrow = (const device int*)a.xrow_ptr;
    device float* Y = (device float*)a.y_ptr;

    threadgroup half Xs[BM * STRIDE];
    threadgroup half Ws[BN * STRIDE];
    threadgroup float Os[4u * 64u];

    simdgroup_matrix<float, 8, 8> acc[4][4];
    for (uint mi = 0u; mi < 4u; mi++) {
        for (uint ni = 0u; ni < 4u; ni++) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint sg_m = (simd_id >> 1) * 32u;
    uint sg_n = (simd_id & 1u) * 32u;
    uint row_local = tid >> 1;      // 0..63
    uint half_blk = tid & 1u;       // 0 or 1 (16 elems each)

    uint xr_idx = 0u;
    if (row_local < cur_m) {
        uint gm = m0_tile + row_local;
        xr_idx = (a.xrow_ptr != 0ul) ? uint(xrow[gm]) : gm;
    }

    for (uint k0 = 0u; k0 < a.cols; k0 += BK) {
        // Load 64x32 of X into Xs
        threadgroup half* x_dst = Xs + row_local * STRIDE + half_blk * 16u;
        if (row_local < cur_m) {
            const device float4* xp = (const device float4*)(X + uint64_t(xr_idx) * uint64_t(a.x_stride) + k0 + half_blk * 16u);
            for (uint i = 0u; i < 4u; i++) {
                float4 v = xp[i];
                x_dst[4u * i + 0u] = half(v.x);
                x_dst[4u * i + 1u] = half(v.y);
                x_dst[4u * i + 2u] = half(v.z);
                x_dst[4u * i + 3u] = half(v.w);
            }
        } else {
            for (uint i = 0u; i < 16u; i++) x_dst[i] = half(0.0h);
        }

        // Dequantize 64x32 of W into Ws
        threadgroup half* w_dst = Ws + row_local * STRIDE + half_blk * 16u;
        if (row_local < cur_n) {
            half tmp[16];
            deq16_half(W + uint64_t(n0_tile + row_local) * rb, k0, half_blk, FC_TY, a.tab_ptr, tmp);
            for (uint i = 0u; i < 16u; i++) w_dst[i] = tmp[i];
        } else {
            for (uint i = 0u; i < 16u; i++) w_dst[i] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_matrix<half, 8, 8> a_mat[4];
            simdgroup_matrix<half, 8, 8> b_mat[4];
            for (uint mi = 0u; mi < 4u; mi++) {
                simdgroup_load(a_mat[mi], Xs + (sg_m + mi * 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
            }
            for (uint ni = 0u; ni < 4u; ni++) {
                simdgroup_load(b_mat[ni], Ws + (sg_n + ni * 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            }
            for (uint mi = 0u; mi < 4u; mi++) {
                for (uint ni = 0u; ni < 4u; ni++) {
                    simdgroup_multiply_accumulate(acc[mi][ni], a_mat[mi], b_mat[ni], acc[mi][ni]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store accumulators with activation and scale
    uint act_kind = a.act & 3u;
    threadgroup float* my_os = Os + simd_id * 64u;
    for (uint mi = 0u; mi < 4u; mi++) {
        for (uint ni = 0u; ni < 4u; ni++) {
            simdgroup_store(acc[mi][ni], my_os, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint step = 0u; step < 2u; step++) {
                uint e = lane + step * 32u;
                uint lm = sg_m + mi * 8u + (e >> 3);
                uint ln = sg_n + ni * 8u + (e & 7u);
                if (lm < cur_m && ln < cur_n) {
                    float val = my_os[e] * a.scale;
                    uint64_t idx = uint64_t(m0_tile + lm) * uint64_t(a.y_stride) + uint64_t(n0_tile + ln);
                    if (act_kind == 0u) {
                        Y[idx] = val;
                    } else if (act_kind == 1u) {
                        Y[idx] = silu(Y[idx]) * val;
                    } else {
                        Y[idx] += val;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
