// Prefill tiled GEMM using Apple Silicon simdgroup_multiply_accumulate with BK=64 + deq32_pair_to_tg:
// - deq32_pair_to_tg decodes 32 elements per thread from ONE header/scale/qs/qh/ql fetch (2x fewer weight loads/unpacks).
// - gemm_op:     BM=64, BN=32, BK=64 (2x2 warps of 32x16 -> 8 acc, 13.0 KiB -> 2 TGs/core, M-fastest L2-swizzled dense)
// - gemm_op_m32: BM=32, BN=64, BK=64 (1x4 warps of 32x16 -> 8 acc, 13.0 KiB -> 2 TGs/core, dynamic cur_m<=8/16 skip for MoE)
// - gemm_op_m16: BM=16, BN=64, BK=64 (1x4 warps of 16x16 -> 4 acc, 11.0 KiB -> 2 TGs/core, dynamic cur_m<=8 skip for small MoE)
// - gemm_op_32:  BM=32, BN=32, BK=64 (2x2 warps of 16x16 -> 4 acc, 9.0 KiB -> 3 TGs/core, M-fastest small-grid dense)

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

inline uint2 gemm_ld8_a2(const device uint8_t* p) {
    ushort4 v = ushort4(*(const device packed_ushort4*)p);
    return uint2(uint(v.x) | (uint(v.y) << 16), uint(v.z) | (uint(v.w) << 16));
}

// Decode 32 elements of a BK=64 slice [k0 .. k0+64) for one weight row using thread half `hb` (0 or 1):
// - Q4_K/Q5_K: decodes BOTH lo [hb*16 .. +16) AND hi [32 + hb*16 .. +16) from a single hdr + qs + qh load!
// - Q6_K:      decodes BOTH lower [hb*16 .. +16) AND upper [32 + hb*16 .. +16) sharing ql/qh/d!
// - Q8_0/Q4_0/F32/F16/BF16/generic: decodes contiguous block [hb*32 .. hb*32 + 32) from one block header!
inline void deq32_pair_to_tg(
    const device uint8_t* w_row,
    uint k0,
    uint hb,
    uint cols,
    uint ty,
    uint64_t tab,
    threadgroup half* row_dst
) {
    threadgroup half4* d4 = (threadgroup half4*)row_dst;
    if (ty == 8u) {
        // Q8_0 (34 B / 32 elems): 1 thread = 1 complete 32-elem block (single half d load, 4x packed_ushort4).
        uint k_blk = k0 + hb * 32u;
        uint o4 = hb * 8u;
        if (k_blk >= cols) {
            for (uint i = 0u; i < 8u; ++i) d4[o4 + i] = half4(0.0h);
            return;
        }
        const device uint8_t* blk = w_row + uint64_t(k_blk >> 5) * 34ul;
        float d = float(*((const device half*)blk));
        uint2 q0 = gemm_ld8_a2(blk + 2u);
        uint2 q1 = gemm_ld8_a2(blk + 10u);
        uint2 q2 = gemm_ld8_a2(blk + 18u);
        uint2 q3 = gemm_ld8_a2(blk + 26u);
        d4[o4 + 0u] = half4(float4(as_type<char4>(q0.x)) * d);
        d4[o4 + 1u] = half4(float4(as_type<char4>(q0.y)) * d);
        d4[o4 + 2u] = half4(float4(as_type<char4>(q1.x)) * d);
        d4[o4 + 3u] = half4(float4(as_type<char4>(q1.y)) * d);
        d4[o4 + 4u] = half4(float4(as_type<char4>(q2.x)) * d);
        d4[o4 + 5u] = half4(float4(as_type<char4>(q2.y)) * d);
        d4[o4 + 6u] = half4(float4(as_type<char4>(q3.x)) * d);
        d4[o4 + 7u] = half4(float4(as_type<char4>(q3.y)) * d);
    } else if (ty == 12u || ty == 13u) {
        // Q4_K (144 B) & Q5_K (176 B): 64-elem chunk = 2 sub-blocks sharing qs & qh!
        // hb=0 handles elems [0..16) and [32..48); hb=1 handles [16..32) and [48..64).
        uint sbb = (ty == 12u) ? 144u : 176u;
        const device uint8_t* sb = w_row + uint64_t(k0 >> 8) * uint64_t(sbb);
        uint chunk = (k0 >> 6) & 3u;
        uint4 hdr = *((const device uint4*)sb);
        uint s_lo, m_lo, s_hi, m_hi;
        if (chunk < 2u) {
            uint sh = chunk * 16u;
            s_lo = (hdr.y >> sh) & 63u;
            s_hi = (hdr.y >> (sh + 8u)) & 63u;
            m_lo = (hdr.z >> sh) & 63u;
            m_hi = (hdr.z >> (sh + 8u)) & 63u;
        } else {
            uint sh = (chunk - 2u) * 16u;
            uint b_lo = (hdr.w >> sh) & 0xFFu;
            uint b_hi = (hdr.w >> (sh + 8u)) & 0xFFu;
            s_lo = (b_lo & 0xFu) | (((hdr.y >> (sh + 6u)) & 3u) << 4);
            m_lo = (b_lo >> 4)   | (((hdr.z >> (sh + 6u)) & 3u) << 4);
            s_hi = (b_hi & 0xFu) | (((hdr.y >> (sh + 14u)) & 3u) << 4);
            m_hi = (b_hi >> 4)   | (((hdr.z >> (sh + 14u)) & 3u) << 4);
        }
        half2 dm = as_type<half2>(hdr.x);
        float d0 = float(dm.x) * float(s_lo), nm0 = -(float(dm.y) * float(m_lo));
        float d1 = float(dm.x) * float(s_hi), nm1 = -(float(dm.y) * float(m_hi));
        uint4 qs = *((const device uint4*)(sb + (ty == 12u ? 16u : 48u) + chunk * 32u + hb * 16u));
        uint o_lo = hb * 4u;
        uint o_hi = 8u + hb * 4u;
        if (ty == 12u) {
            for (uint i = 0u; i < 4u; ++i) {
                uint v = qs[i];
                d4[o_lo + i] = half4(fma(float4(as_type<uchar4>(v & 0x0F0F0F0Fu)), d0, nm0));
                d4[o_hi + i] = half4(fma(float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu)), d1, nm1));
            }
        } else {
            uint4 qh = *((const device uint4*)(sb + 16u + hb * 16u));
            uint bit0 = 2u * chunk;
            uint bit1 = bit0 + 1u;
            for (uint i = 0u; i < 4u; ++i) {
                uint v = qs[i];
                uint hv = qh[i];
                uint p0 = (v & 0x0F0F0F0Fu) | (((hv >> bit0) & 0x01010101u) << 4);
                uint p1 = ((v >> 4) & 0x0F0F0F0Fu) | (((hv >> bit1) & 0x01010101u) << 4);
                d4[o_lo + i] = half4(fma(float4(as_type<uchar4>(p0)), d0, nm0));
                d4[o_hi + i] = half4(fma(float4(as_type<uchar4>(p1)), d1, nm1));
            }
        }
    } else if (ty == 14u) {
        // Q6_K (210 B / 256 elems): k0 advances by 64 (2 qt values sharing qh).
        const device uint8_t* sb = w_row + uint64_t(k0 >> 8) * 210ul;
        uint n = (k0 >> 7) & 1u;
        uint q_pair = (k0 >> 6) & 1u; // 0 => qt=0,1 (low nibble of ql); 1 => qt=2,3 (high nibble of ql)
        uint ns = q_pair * 4u;
        uint hs0 = q_pair * 4u;
        uint hs1 = hs0 + 2u;
        float d = float(*((const device half*)(sb + 208u)));
        const device int8_t* sc_p = (const device int8_t*)(sb + 192u + 8u * n + 4u * q_pair);
        float ds0 = d * float(sc_p[hb]);
        float ds1 = d * float(sc_p[2u + hb]);
        // Load qh once for both qt0 and qt1!
        const device uint8_t* qh_p = sb + 128u + 32u * n + hb * 16u;
        uint2 qh0 = gemm_ld8_a2(qh_p);
        uint2 qh1 = gemm_ld8_a2(qh_p + 8u);
        const device uint8_t* ql0_p = sb + 64u * n + hb * 16u;
        uint2 ql0a = gemm_ld8_a2(ql0_p);
        uint2 ql0b = gemm_ld8_a2(ql0_p + 8u);
        const device uint8_t* ql1_p = ql0_p + 32u;
        uint2 ql1a = gemm_ld8_a2(ql1_p);
        uint2 ql1b = gemm_ld8_a2(ql1_p + 8u);
        uint o0 = hb * 4u;
        uint o1 = 8u + hb * 4u;
        d4[o0 + 0u] = half4(float4(as_type<char4>(vsub4(((ql0a.x >> ns) & 0x0F0F0F0Fu) | (((qh0.x >> hs0) & 0x03030303u) << 4), 0x20202020u))) * ds0);
        d4[o0 + 1u] = half4(float4(as_type<char4>(vsub4(((ql0a.y >> ns) & 0x0F0F0F0Fu) | (((qh0.y >> hs0) & 0x03030303u) << 4), 0x20202020u))) * ds0);
        d4[o0 + 2u] = half4(float4(as_type<char4>(vsub4(((ql0b.x >> ns) & 0x0F0F0F0Fu) | (((qh1.x >> hs0) & 0x03030303u) << 4), 0x20202020u))) * ds0);
        d4[o0 + 3u] = half4(float4(as_type<char4>(vsub4(((ql0b.y >> ns) & 0x0F0F0F0Fu) | (((qh1.y >> hs0) & 0x03030303u) << 4), 0x20202020u))) * ds0);
        d4[o1 + 0u] = half4(float4(as_type<char4>(vsub4(((ql1a.x >> ns) & 0x0F0F0F0Fu) | (((qh0.x >> hs1) & 0x03030303u) << 4), 0x20202020u))) * ds1);
        d4[o1 + 1u] = half4(float4(as_type<char4>(vsub4(((ql1a.y >> ns) & 0x0F0F0F0Fu) | (((qh0.y >> hs1) & 0x03030303u) << 4), 0x20202020u))) * ds1);
        d4[o1 + 2u] = half4(float4(as_type<char4>(vsub4(((ql1b.x >> ns) & 0x0F0F0F0Fu) | (((qh1.x >> hs1) & 0x03030303u) << 4), 0x20202020u))) * ds1);
        d4[o1 + 3u] = half4(float4(as_type<char4>(vsub4(((ql1b.y >> ns) & 0x0F0F0F0Fu) | (((qh1.y >> hs1) & 0x03030303u) << 4), 0x20202020u))) * ds1);
    } else if (ty == 2u) {
        // Q4_0 (18 B / 32 elems): 1 thread = 1 full 32-elem block.
        uint k_blk = k0 + hb * 32u;
        uint o4 = hb * 8u;
        if (k_blk >= cols) {
            for (uint i = 0u; i < 8u; ++i) d4[o4 + i] = half4(0.0h);
            return;
        }
        const device uint8_t* blk = w_row + uint64_t(k_blk >> 5) * 18ul;
        half d = *((const device half*)blk);
        uint2 q0 = gemm_ld8_a2(blk + 2u);
        uint2 q1 = gemm_ld8_a2(blk + 10u);
        d4[o4 + 0u] = half4(as_type<char4>(vsub4(q0.x & 0x0F0F0F0Fu, 0x08080808u))) * d;
        d4[o4 + 1u] = half4(as_type<char4>(vsub4(q0.y & 0x0F0F0F0Fu, 0x08080808u))) * d;
        d4[o4 + 2u] = half4(as_type<char4>(vsub4(q1.x & 0x0F0F0F0Fu, 0x08080808u))) * d;
        d4[o4 + 3u] = half4(as_type<char4>(vsub4(q1.y & 0x0F0F0F0Fu, 0x08080808u))) * d;
        d4[o4 + 4u] = half4(as_type<char4>(vsub4((q0.x >> 4) & 0x0F0F0F0Fu, 0x08080808u))) * d;
        d4[o4 + 5u] = half4(as_type<char4>(vsub4((q0.y >> 4) & 0x0F0F0F0Fu, 0x08080808u))) * d;
        d4[o4 + 6u] = half4(as_type<char4>(vsub4((q1.x >> 4) & 0x0F0F0F0Fu, 0x08080808u))) * d;
        d4[o4 + 7u] = half4(as_type<char4>(vsub4((q1.y >> 4) & 0x0F0F0F0Fu, 0x08080808u))) * d;
    } else if (ty == 0u) {
        uint k_blk = k0 + hb * 32u;
        uint o4 = hb * 8u;
        if (k_blk >= cols) {
            for (uint i = 0u; i < 8u; ++i) d4[o4 + i] = half4(0.0h);
            return;
        }
        const device float* pf = (const device float*)(w_row + uint64_t(k_blk) * 4ul);
        if ((ulong(pf) & 15ul) == 0ul) {
            const device float4* p = (const device float4*)pf;
            for (uint i = 0u; i < 8u; ++i) d4[o4 + i] = half4(p[i]);
        } else {
            const device packed_float4* p = (const device packed_float4*)pf;
            for (uint i = 0u; i < 8u; ++i) d4[o4 + i] = half4(float4(p[i]));
        }
    } else if (ty == 1u) {
        uint k_blk = k0 + hb * 32u;
        uint o4 = hb * 8u;
        if (k_blk >= cols) {
            for (uint i = 0u; i < 8u; ++i) d4[o4 + i] = half4(0.0h);
            return;
        }
        const device half4* p = (const device half4*)(w_row + uint64_t(k_blk) * 2ul);
        for (uint i = 0u; i < 8u; ++i) d4[o4 + i] = p[i];
    } else if (ty == 30u) {
        uint k_blk = k0 + hb * 32u;
        uint o4 = hb * 8u;
        if (k_blk >= cols) {
            for (uint i = 0u; i < 8u; ++i) d4[o4 + i] = half4(0.0h);
            return;
        }
        const device ushort4* p = (const device ushort4*)(w_row + uint64_t(k_blk) * 2ul);
        for (uint i = 0u; i < 8u; ++i) {
            ushort4 b = p[i];
            d4[o4 + i] = half4(
                half(as_type<float>(uint(b.x) << 16)),
                half(as_type<float>(uint(b.y) << 16)),
                half(as_type<float>(uint(b.z) << 16)),
                half(as_type<float>(uint(b.w) << 16))
            );
        }
    } else {
        uint k_blk = k0 + hb * 32u;
        uint o4 = hb * 8u;
        if (k_blk >= cols) {
            for (uint i = 0u; i < 8u; ++i) d4[o4 + i] = half4(0.0h);
            return;
        }
        uint sb_idx = k_blk >> 8;
        uint sub0 = (k_blk & 255u) >> 3;
        const device uint8_t* sb = w_row + uint64_t(sb_idx) * uint64_t(sbb_for_ty(ty));
        for (uint q = 0u; q < 4u; ++q) {
            float v[8];
            deq8(sb, sub0 + q, ty, tab, v);
            d4[o4 + 2u * q + 0u] = half4(v[0], v[1], v[2], v[3]);
            d4[o4 + 2u * q + 1u] = half4(v[4], v[5], v[6], v[7]);
        }
    }
}

inline void store_tile_8x8(
    simdgroup_matrix<float, 8, 8> mat,
    threadgroup float* my_os,
    device float* Y,
    uint m0_tile,
    uint n0_tile,
    uint lm0,
    uint ln0,
    uint cur_m,
    uint cur_n,
    uint y_stride,
    uint act_kind,
    float scale,
    uint lane
) {
    if (lm0 >= cur_m || ln0 >= cur_n) return;
    if (act_kind == 0u && scale == 1.0f && (lm0 + 8u <= cur_m) && (ln0 + 8u <= cur_n)) {
        simdgroup_store(mat, Y + uint64_t(m0_tile + lm0) * uint64_t(y_stride) + uint64_t(n0_tile + ln0), y_stride);
        return;
    }
    simdgroup_store(mat, my_os, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 0u; step < 2u; ++step) {
        uint e = lane + step * 32u;
        uint lm = lm0 + (e >> 3);
        uint ln = ln0 + (e & 7u);
        if (lm < cur_m && ln < cur_n) {
            float val = my_os[e] * scale;
            uint64_t idx = uint64_t(m0_tile + lm) * uint64_t(y_stride) + uint64_t(n0_tile + ln);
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

// Primary dense 64x64x32 tiled GEMM (2x2 warps of 32x32, STRIDE=32 -> 8.0 KiB smem -> 3-4 TGs/core,
// warps 0..1 decode W via 1-pass deq32 concurrently with warps 2..3 loading X, epilogue Os aliases Xs,
// M-fastest L2-swizzled dense grid).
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
    constexpr uint STRIDE = 32u;

    uint64_t w_base;
    uint m0_tile;
    uint n0_tile;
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
        n0_tile = tgid.x * BN;
    } else {
        w_base = a.w_ptr;
        m0_tile = tgid.x * BM;
        n0_tile = tgid.y * BN;
        if (m0_tile >= a.n_m) return;
        cur_m = min(BM, a.n_m - m0_tile);
    }

    if (n0_tile >= a.rows) return;
    uint cur_n = min(BN, a.rows - n0_tile);

    uint64_t rb = uint64_t(rowb_for_ty(FC_TY, a.cols));
    const device uint8_t* W = (const device uint8_t*)w_base;
    const device float* X = (const device float*)a.x_ptr;
    const device int* xrow = (const device int*)a.xrow_ptr;
    device float* Y = (device float*)a.y_ptr;

    threadgroup half Xs[BM * STRIDE];
    threadgroup half Ws[BN * STRIDE];

    simdgroup_matrix<float, 8, 8> acc[4][4];
    for (uint mi = 0u; mi < 4u; ++mi) {
        for (uint ni = 0u; ni < 4u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint sg_m = (simd_id >> 1) * 32u;
    uint sg_n = (simd_id & 1u) * 32u;
    bool fast_w32 = (FC_TY == 8u || FC_TY == 2u || FC_TY == 0u || FC_TY == 1u || FC_TY == 30u);
    uint half_tid = tid & 63u;          // 0..63
    bool is_x_warp = (tid >= 64u);
    uint r_x = tid >> 1;                // 0..63 (for non-fast_w32 path)
    uint hb_x = tid & 1u;

    uint xr_row = 0u;
    uint my_x_row = fast_w32 ? half_tid : r_x;
    if (my_x_row < cur_m) {
        uint gm = m0_tile + my_x_row;
        xr_row = (a.xrow_ptr != 0ul) ? uint(xrow[gm]) : gm;
    }

    bool sg_active_m = (sg_m < cur_m);
    const bool x_aligned16 = ((ulong(X) & 15ul) == 0ul) && ((a.x_stride & 3u) == 0u);
    for (uint k0 = 0u; k0 < a.cols; k0 += BK) {
        if (fast_w32) {
            if (is_x_warp) {
                threadgroup half4* x_dst = (threadgroup half4*)(Xs + half_tid * STRIDE);
                if (half_tid < cur_m) {
                    const device float* xpf = X + uint64_t(xr_row) * uint64_t(a.x_stride) + k0;
                    if (x_aligned16) {
                        const device float4* xp = (const device float4*)xpf;
                        for (uint i = 0u; i < 8u; ++i) x_dst[i] = half4(xp[i]);
                    } else {
                        const device packed_float4* xp = (const device packed_float4*)xpf;
                        for (uint i = 0u; i < 8u; ++i) x_dst[i] = half4(float4(xp[i]));
                    }
                } else {
                    for (uint i = 0u; i < 8u; ++i) x_dst[i] = half4(0.0h);
                }
            } else {
                threadgroup half* w_row = Ws + half_tid * STRIDE;
                if (half_tid < cur_n) {
                    deq32_pair_to_tg(W + uint64_t(n0_tile + half_tid) * rb, k0, 0u, a.cols, FC_TY, a.tab_ptr, w_row);
                } else {
                    threadgroup half4* w4 = (threadgroup half4*)w_row;
                    for (uint i = 0u; i < 8u; ++i) w4[i] = half4(0.0h);
                }
            }
        } else {
            threadgroup half4* x_dst = (threadgroup half4*)(Xs + r_x * STRIDE + hb_x * 16u);
            if (r_x < cur_m) {
                const device float* xpf = X + uint64_t(xr_row) * uint64_t(a.x_stride) + k0 + hb_x * 16u;
                if (x_aligned16) {
                    const device float4* xp = (const device float4*)xpf;
                    x_dst[0] = half4(xp[0]); x_dst[1] = half4(xp[1]);
                    x_dst[2] = half4(xp[2]); x_dst[3] = half4(xp[3]);
                } else {
                    const device packed_float4* xp = (const device packed_float4*)xpf;
                    x_dst[0] = half4(float4(xp[0])); x_dst[1] = half4(float4(xp[1]));
                    x_dst[2] = half4(float4(xp[2])); x_dst[3] = half4(float4(xp[3]));
                }
            } else {
                x_dst[0] = half4(0.0h); x_dst[1] = half4(0.0h);
                x_dst[2] = half4(0.0h); x_dst[3] = half4(0.0h);
            }
            threadgroup half* w_dst = Ws + r_x * STRIDE + hb_x * 16u;
            if (r_x < cur_n) {
                uint k_elem = k0 + hb_x * 16u;
                uint sb_idx = k_elem >> 8;
                uint sub0 = (k_elem & 255u) >> 3;
                const device uint8_t* sb = W + uint64_t(n0_tile + r_x) * rb + uint64_t(sb_idx) * uint64_t(sbb_for_ty(FC_TY));
                float v0[8], v1[8];
                deq8(sb, sub0, FC_TY, a.tab_ptr, v0);
                deq8(sb, sub0 + 1u, FC_TY, a.tab_ptr, v1);
                threadgroup half4* w4 = (threadgroup half4*)w_dst;
                w4[0] = half4(v0[0], v0[1], v0[2], v0[3]);
                w4[1] = half4(v0[4], v0[5], v0[6], v0[7]);
                w4[2] = half4(v1[0], v1[1], v1[2], v1[3]);
                w4[3] = half4(v1[4], v1[5], v1[6], v1[7]);
            } else {
                threadgroup half4* w4 = (threadgroup half4*)w_dst;
                w4[0] = half4(0.0h); w4[1] = half4(0.0h); w4[2] = half4(0.0h); w4[3] = half4(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active_m) {
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_matrix<half, 8, 8> a_mat[4];
                simdgroup_matrix<half, 8, 8> b_mat[4];
                for (uint mi = 0u; mi < 4u; ++mi) {
                    simdgroup_load(a_mat[mi], Xs + (sg_m + mi * 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
                }
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_load(b_mat[ni], Ws + (sg_n + ni * 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                }
                for (uint mi = 0u; mi < 4u; ++mi) {
                    for (uint ni = 0u; ni < 4u; ++ni) {
                        simdgroup_multiply_accumulate(acc[mi][ni], a_mat[mi], b_mat[ni], acc[mi][ni]);
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active_m) return;
    uint act_kind = a.act & 3u;
    threadgroup float* my_os = ((threadgroup float*)Xs) + simd_id * 64u;
    for (uint mi = 0u; mi < 4u; ++mi) {
        for (uint ni = 0u; ni < 4u; ++ni) {
            store_tile_8x8(acc[mi][ni], my_os, Y, m0_tile, n0_tile, sg_m + mi * 8u, sg_n + ni * 8u,
                cur_m, cur_n, a.y_stride, act_kind, a.scale, lane);
        }
    }
}

// MoE 16x64x64 tiled GEMM (1x4 warps of 16x16 -> 4 acc, 11.0 KiB -> 2 TGs/core, 1-pass deq32_pair_to_tg).
kernel void gemm_op_m16(
    constant GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 16u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    constexpr uint STRIDE = 64u;

    const device uint64_t* tiles = (const device uint64_t*)a.tiles_ptr;
    uint ti = tgid.y;
    uint64_t w_base = tiles[2u * ti];
    uint64_t mc = tiles[2u * ti + 1u];
    uint m0_all = uint(mc & 0xFFFFFFFFul);
    uint cnt_all = uint(mc >> 32);
    uint sub_m = tgid.z * BM;
    if (sub_m >= cnt_all) return;
    uint m0_tile = m0_all + sub_m;
    uint cur_m = min(BM, cnt_all - sub_m);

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

    simdgroup_matrix<float, 8, 8> acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_n = simd_id * 16u;
    uint r_w = tid >> 1;            // 0..63 (1 pass covers all 64 W rows!)
    uint hb = tid & 1u;             // 0 or 1 (32 elems each)
    uint r_x = tid >> 2;            // 0..31 (first 64 threads cover 0..15)
    uint q_blk = tid & 3u;

    uint xr0 = 0u;
    if (r_x < cur_m) {
        uint gm = m0_tile + r_x;
        xr0 = (a.xrow_ptr != 0ul) ? uint(xrow[gm]) : gm;
    }

    const bool x_aligned16 = ((ulong(X) & 15ul) == 0ul) && ((a.x_stride & 3u) == 0u);
    for (uint k0 = 0u; k0 < a.cols; k0 += BK) {
        if (r_x < BM) {
            uint k_elem = k0 + q_blk * 16u;
            threadgroup half4* x_dst = (threadgroup half4*)(Xs + r_x * STRIDE + q_blk * 16u);
            if (k_elem < a.cols && r_x < cur_m) {
                const device float* xpf = X + uint64_t(xr0) * uint64_t(a.x_stride) + k_elem;
                if (x_aligned16) {
                    const device float4* xp = (const device float4*)xpf;
                    x_dst[0] = half4(xp[0]); x_dst[1] = half4(xp[1]);
                    x_dst[2] = half4(xp[2]); x_dst[3] = half4(xp[3]);
                } else {
                    const device packed_float4* xp = (const device packed_float4*)xpf;
                    x_dst[0] = half4(float4(xp[0])); x_dst[1] = half4(float4(xp[1]));
                    x_dst[2] = half4(float4(xp[2])); x_dst[3] = half4(float4(xp[3]));
                }
            } else {
                x_dst[0] = half4(0.0h); x_dst[1] = half4(0.0h);
                x_dst[2] = half4(0.0h); x_dst[3] = half4(0.0h);
            }
        }

        // Single pass: all 128 threads decode 64x64 of W into Ws via deq32_pair_to_tg!
        threadgroup half* w_row = Ws + r_w * STRIDE;
        if (r_w < cur_n) {
            deq32_pair_to_tg(W + uint64_t(n0_tile + r_w) * rb, k0, hb, a.cols, FC_TY, a.tab_ptr, w_row);
        } else {
            threadgroup half4* w4 = (threadgroup half4*)(w_row + hb * 32u);
            for (uint i = 0u; i < 8u; ++i) w4[i] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (cur_m <= 8u) {
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_matrix<half, 8, 8> a0, b0, b1;
                simdgroup_load(a0, Xs + kk, STRIDE, ulong2(0, 0), false);
                simdgroup_load(b0, Ws + (sg_n + 0u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, Ws + (sg_n + 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            }
        } else {
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
                simdgroup_load(a0, Xs + 0u * STRIDE + kk, STRIDE, ulong2(0, 0), false);
                simdgroup_load(a1, Xs + 8u * STRIDE + kk, STRIDE, ulong2(0, 0), false);
                simdgroup_load(b0, Ws + (sg_n + 0u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, Ws + (sg_n + 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint act_kind = a.act & 3u;
    threadgroup float* my_os = Os + simd_id * 64u;
    store_tile_8x8(acc[0][0], my_os, Y, m0_tile, n0_tile, 0u, sg_n + 0u, cur_m, cur_n, a.y_stride, act_kind, a.scale, lane);
    store_tile_8x8(acc[0][1], my_os, Y, m0_tile, n0_tile, 0u, sg_n + 8u, cur_m, cur_n, a.y_stride, act_kind, a.scale, lane);
    if (cur_m > 8u) {
        store_tile_8x8(acc[1][0], my_os, Y, m0_tile, n0_tile, 8u, sg_n + 0u, cur_m, cur_n, a.y_stride, act_kind, a.scale, lane);
        store_tile_8x8(acc[1][1], my_os, Y, m0_tile, n0_tile, 8u, sg_n + 8u, cur_m, cur_n, a.y_stride, act_kind, a.scale, lane);
    }
}

// MoE 32x64x64 tiled GEMM (1x4 warps of 32x16 -> 8 acc, 13.0 KiB -> 2 TGs/core, 1-pass deq32_pair_to_tg).
kernel void gemm_op_m32(
    constant GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    constexpr uint STRIDE = 64u;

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

    simdgroup_matrix<float, 8, 8> acc[4][2];
    for (uint mi = 0u; mi < 4u; ++mi) {
        acc[mi][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[mi][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint sg_n = simd_id * 16u;
    uint r_w = tid >> 1;            // 0..63 (1 pass covers all 64 W rows!)
    uint hb = tid & 1u;             // 0 or 1
    uint r_x = tid >> 2;            // 0..31 (4 coalesced threads/row)
    uint q_blk = tid & 3u;

    uint xr0 = 0u;
    if (r_x < cur_m) {
        uint gm = m0_tile + r_x;
        xr0 = (a.xrow_ptr != 0ul) ? uint(xrow[gm]) : gm;
    }

    const bool x_aligned16 = ((ulong(X) & 15ul) == 0ul) && ((a.x_stride & 3u) == 0u);
    for (uint k0 = 0u; k0 < a.cols; k0 += BK) {
        uint k_elem = k0 + q_blk * 16u;
        threadgroup half4* x_dst = (threadgroup half4*)(Xs + r_x * STRIDE + q_blk * 16u);
        if (k_elem < a.cols && r_x < cur_m) {
            const device float* xpf = X + uint64_t(xr0) * uint64_t(a.x_stride) + k_elem;
            if (x_aligned16) {
                const device float4* xp = (const device float4*)xpf;
                x_dst[0] = half4(xp[0]); x_dst[1] = half4(xp[1]);
                x_dst[2] = half4(xp[2]); x_dst[3] = half4(xp[3]);
            } else {
                const device packed_float4* xp = (const device packed_float4*)xpf;
                x_dst[0] = half4(float4(xp[0])); x_dst[1] = half4(float4(xp[1]));
                x_dst[2] = half4(float4(xp[2])); x_dst[3] = half4(float4(xp[3]));
            }
        } else {
            x_dst[0] = half4(0.0h); x_dst[1] = half4(0.0h);
            x_dst[2] = half4(0.0h); x_dst[3] = half4(0.0h);
        }

        // Single pass: all 128 threads decode 64x64 of W into Ws via deq32_pair_to_tg!
        threadgroup half* w_row = Ws + r_w * STRIDE;
        if (r_w < cur_n) {
            deq32_pair_to_tg(W + uint64_t(n0_tile + r_w) * rb, k0, hb, a.cols, FC_TY, a.tab_ptr, w_row);
        } else {
            threadgroup half4* w4 = (threadgroup half4*)(w_row + hb * 32u);
            for (uint i = 0u; i < 8u; ++i) w4[i] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (cur_m <= 8u) {
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_matrix<half, 8, 8> a0, b0, b1;
                simdgroup_load(a0, Xs + kk, STRIDE, ulong2(0, 0), false);
                simdgroup_load(b0, Ws + (sg_n + 0u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, Ws + (sg_n + 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            }
        } else if (cur_m <= 16u) {
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
                simdgroup_load(a0, Xs + 0u * STRIDE + kk, STRIDE, ulong2(0, 0), false);
                simdgroup_load(a1, Xs + 8u * STRIDE + kk, STRIDE, ulong2(0, 0), false);
                simdgroup_load(b0, Ws + (sg_n + 0u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, Ws + (sg_n + 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            }
        } else {
            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_matrix<half, 8, 8> a_mat[4], b0, b1;
                for (uint mi = 0u; mi < 4u; ++mi) {
                    simdgroup_load(a_mat[mi], Xs + (mi * 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
                }
                simdgroup_load(b0, Ws + (sg_n + 0u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                simdgroup_load(b1, Ws + (sg_n + 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
                for (uint mi = 0u; mi < 4u; ++mi) {
                    simdgroup_multiply_accumulate(acc[mi][0], a_mat[mi], b0, acc[mi][0]);
                    simdgroup_multiply_accumulate(acc[mi][1], a_mat[mi], b1, acc[mi][1]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint act_kind = a.act & 3u;
    threadgroup float* my_os = Os + simd_id * 64u;
    for (uint mi = 0u; mi < 4u; ++mi) {
        if (mi * 8u >= cur_m) break;
        store_tile_8x8(acc[mi][0], my_os, Y, m0_tile, n0_tile, mi * 8u, sg_n + 0u, cur_m, cur_n, a.y_stride, act_kind, a.scale, lane);
        store_tile_8x8(acc[mi][1], my_os, Y, m0_tile, n0_tile, mi * 8u, sg_n + 8u, cur_m, cur_n, a.y_stride, act_kind, a.scale, lane);
    }
}

// Small-grid dense 32x32x64 tiled GEMM (2x2 warps of 16x16, 9.0 KiB -> 3 TGs/core, concurrent X/W 1-pass deq32_pair_to_tg).
kernel void gemm_op_32(
    constant GemmArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;
    constexpr uint STRIDE = 64u;

    uint m0_tile = tgid.x * BM;
    uint n0_tile = tgid.y * BN;
    if (m0_tile >= a.n_m || n0_tile >= a.rows) return;
    uint cur_m = min(BM, a.n_m - m0_tile);
    uint cur_n = min(BN, a.rows - n0_tile);

    uint64_t rb = uint64_t(rowb_for_ty(FC_TY, a.cols));
    const device uint8_t* W = (const device uint8_t*)a.w_ptr;
    const device float* X = (const device float*)a.x_ptr;
    device float* Y = (device float*)a.y_ptr;

    threadgroup half Xs[BM * STRIDE];
    threadgroup half Ws[BN * STRIDE];
    threadgroup float Os[4u * 64u];

    simdgroup_matrix<float, 8, 8> acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_m = (simd_id >> 1) * 16u;
    uint sg_n = (simd_id & 1u) * 16u;
    uint half_tid = tid & 63u;
    uint row_local = half_tid >> 1; // 0..31
    uint hb = half_tid & 1u;        // 0 or 1 (32 elems)
    bool is_w = (tid >= 64u);

    const bool x_aligned16 = ((ulong(X) & 15ul) == 0ul) && ((a.x_stride & 3u) == 0u);
    for (uint k0 = 0u; k0 < a.cols; k0 += BK) {
        // Warps 0..1 load 32x64 of X concurrently with Warps 2..3 decoding 32x64 of W via deq32_pair_to_tg!
        if (!is_w) {
            uint kx = k0 + hb * 32u;
            threadgroup half4* x_dst = (threadgroup half4*)(Xs + row_local * STRIDE + hb * 32u);
            if (kx < a.cols && row_local < cur_m) {
                const device float* xpf = X + uint64_t(m0_tile + row_local) * uint64_t(a.x_stride) + kx;
                if (x_aligned16) {
                    const device float4* xp = (const device float4*)xpf;
                    for (uint i = 0u; i < 8u; ++i) x_dst[i] = half4(xp[i]);
                } else {
                    const device packed_float4* xp = (const device packed_float4*)xpf;
                    for (uint i = 0u; i < 8u; ++i) x_dst[i] = half4(float4(xp[i]));
                }
            } else {
                for (uint i = 0u; i < 8u; ++i) x_dst[i] = half4(0.0h);
            }
        } else {
            threadgroup half* w_row = Ws + row_local * STRIDE;
            if (row_local < cur_n) {
                deq32_pair_to_tg(W + uint64_t(n0_tile + row_local) * rb, k0, hb, a.cols, FC_TY, a.tab_ptr, w_row);
            } else {
                threadgroup half4* w4 = (threadgroup half4*)(w_row + hb * 32u);
                for (uint i = 0u; i < 8u; ++i) w4[i] = half4(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < BK; kk += 8u) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
            simdgroup_load(a0, Xs + (sg_m + 0u) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
            simdgroup_load(a1, Xs + (sg_m + 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), false);
            simdgroup_load(b0, Ws + (sg_n + 0u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            simdgroup_load(b1, Ws + (sg_n + 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint act_kind = a.act & 3u;
    threadgroup float* my_os = Os + simd_id * 64u;
    store_tile_8x8(acc[0][0], my_os, Y, m0_tile, n0_tile, sg_m + 0u, sg_n + 0u, cur_m, cur_n, a.y_stride, act_kind, a.scale, lane);
    store_tile_8x8(acc[0][1], my_os, Y, m0_tile, n0_tile, sg_m + 0u, sg_n + 8u, cur_m, cur_n, a.y_stride, act_kind, a.scale, lane);
    store_tile_8x8(acc[1][0], my_os, Y, m0_tile, n0_tile, sg_m + 8u, sg_n + 0u, cur_m, cur_n, a.y_stride, act_kind, a.scale, lane);
    store_tile_8x8(acc[1][1], my_os, Y, m0_tile, n0_tile, sg_m + 8u, sg_n + 8u, cur_m, cur_n, a.y_stride, act_kind, a.scale, lane);
}
