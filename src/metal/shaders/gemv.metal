constant uint FC_NT [[function_constant(1)]];
constant uint FC_ROWS_PER_SG [[function_constant(2)]];

struct GemvArgs {
    uint64_t w_ptr;
    uint64_t x_ptr;      // Q8_32 (xq) int8 data; direct-f32 & float weights: x f32 data
    uint64_t xd_ptr;     // Q8_32 (xq) f32 scales; else 0
    uint64_t y_ptr;
    uint64_t w2_ptr;
    uint64_t y2_ptr;
    uint64_t tab_ptr;
    uint32_t x_stride;   // in f32 elements
    uint32_t y_stride;   // in f32 elements
    uint32_t y2_stride;  // in f32 elements
    uint32_t rows;
    uint32_t rows2;
    uint32_t cols;
    float sc1;
    float sc2;
};

inline void load_f_weight_8(const device uint8_t* p, uint ty, thread float4& w0, thread float4& w1) {
    if (ty == 0u) {
        const device float4* pf = (const device float4*)p;
        w0 = pf[0]; w1 = pf[1];
    } else if (ty == 1u) {
        const device half4* ph = (const device half4*)p;
        w0 = float4(ph[0]); w1 = float4(ph[1]);
    } else {
        ushort4 b0 = ((const device ushort4*)p)[0];
        ushort4 b1 = ((const device ushort4*)p)[1];
        w0 = float4(as_type<float>(uint(b0.x) << 16), as_type<float>(uint(b0.y) << 16),
                    as_type<float>(uint(b0.z) << 16), as_type<float>(uint(b0.w) << 16));
        w1 = float4(as_type<float>(uint(b1.x) << 16), as_type<float>(uint(b1.y) << 16),
                    as_type<float>(uint(b1.z) << 16), as_type<float>(uint(b1.w) << 16));
    }
}

kernel void gemv_f(
    constant GemvArgs& a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]])
{
    uint r0 = (tgid * simds_per_tg + simd_id) * FC_ROWS_PER_SG;
    uint tot_rows = a.rows + a.rows2;
    if (r0 >= tot_rows) return;

    uint64_t rb = rowb_for_ty(FC_TY, a.cols);
    uint64_t sbb = uint64_t(sbb_for_ty(FC_TY));
    const device float* x = (const device float*)a.x_ptr;
    uint n_vec8 = a.cols / 8u;

    float acc[4 * 4];
    for (uint i = 0u; i < FC_ROWS_PER_SG * FC_NT; ++i) acc[i] = 0.0f;

    for (uint s = lane; s < n_vec8; s += 32u) {
        uint col = s * 8u;
        float4 xv0[4], xv1[4];
        for (uint t = 0u; t < FC_NT; ++t) {
            const device float4* xp = (const device float4*)(x + uint64_t(t) * uint64_t(a.x_stride) + col);
            xv0[t] = xp[0];
            xv1[t] = xp[1];
        }
        for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
            uint row = r0 + rr;
            if (row < tot_rows) {
                uint lr = (row < a.rows) ? row : (row - a.rows);
                const device uint8_t* base = (const device uint8_t*)((row < a.rows) ? a.w_ptr : a.w2_ptr);
                float4 w0, w1;
                if (FC_TY == 0u || FC_TY == 1u || FC_TY == 30u) {
                    uint elem_bytes = (FC_TY == 0u) ? 4u : 2u;
                    const device uint8_t* p = base + uint64_t(lr) * rb + uint64_t(col) * uint64_t(elem_bytes);
                    load_f_weight_8(p, FC_TY, w0, w1);
                } else {
                    float v[8];
                    const device uint8_t* blk = base + uint64_t(lr) * rb + uint64_t(s >> 5) * sbb;
                    deq8(blk, s & 31u, FC_TY, a.tab_ptr, v);
                    w0 = float4(v[0], v[1], v[2], v[3]);
                    w1 = float4(v[4], v[5], v[6], v[7]);
                }
                for (uint t = 0u; t < FC_NT; ++t) {
                    acc[rr * FC_NT + t] += dot(w0, xv0[t]) + dot(w1, xv1[t]);
                }
            }
        }
    }

    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
        uint row = r0 + rr;
        if (row < tot_rows) {
            bool second = (row >= a.rows);
            uint lr = second ? (row - a.rows) : row;
            float sc = second ? a.sc2 : a.sc1;
            uint ys = second ? a.y2_stride : a.y_stride;
            device float* y = (device float*)(second ? a.y2_ptr : a.y_ptr);
            for (uint t = 0u; t < FC_NT; ++t) {
                float sum = simd_sum(acc[rr * FC_NT + t]);
                if (lane == 0u) y[uint64_t(t) * uint64_t(ys) + lr] = sum * sc;
            }
        }
    }
}

inline int dp4_s8(uint a_packed, uint b_packed) {
    char4 va = as_type<char4>(a_packed);
    char4 vb = as_type<char4>(b_packed);
    return int(va.x) * int(vb.x) + int(va.y) * int(vb.y) + int(va.z) * int(vb.z) + int(va.w) * int(vb.w);
}

inline int sum4_s8(uint x_packed) {
    char4 vx = as_type<char4>(x_packed);
    return int(vx.x) + int(vx.y) + int(vx.z) + int(vx.w);
}

kernel void gemv_q_xq(
    constant GemvArgs& a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]])
{
    uint row = tgid * simds_per_tg + simd_id;
    uint tot_rows = a.rows + a.rows2;
    if (row >= tot_rows) return;
    bool second = (row >= a.rows);
    uint lr = second ? (row - a.rows) : row;
    float sc = second ? a.sc2 : a.sc1;
    uint ys = second ? a.y2_stride : a.y_stride;
    device float* y = (device float*)(second ? a.y2_ptr : a.y_ptr);
    uint sbb = sbb_for_ty(FC_TY);
    uint64_t rb = uint64_t(rowb_for_ty(FC_TY, a.cols));
    const device uint8_t* w = (const device uint8_t*)(second ? a.w2_ptr : a.w_ptr) + uint64_t(lr) * rb;

    const device uint8_t* xq = (const device uint8_t*)a.x_ptr;
    const device float* xd = (const device float*)a.xd_ptr;
    bool has_min = has_min_for_ty(FC_TY);

    uint nsb = a.cols >> 8;
    uint rem = a.cols & 255u;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0u; s < nsb; ++s) {
        uint lo, hi;
        float d, m;
        qi8(w + uint64_t(s) * uint64_t(sbb), lane, FC_TY, a.tab_ptr, lo, hi, d, m);
        uint x_base = s * 256u + lane * 8u;
        uint d_base = s * 8u + (lane >> 2);
        for (uint t = 0u; t < FC_NT; ++t) {
            const device uint* xp = (const device uint*)(xq + uint64_t(t) * uint64_t(a.x_stride) + x_base);
            uint x0 = xp[0], x1 = xp[1];
            int dotp = dp4_s8(lo, x0) + dp4_s8(hi, x1);
            float dx = xd[(uint64_t(t) * uint64_t(a.x_stride)) / 32u + d_base];
            acc[t] = fma(d * dx, float(dotp), acc[t]);
            if (has_min) {
                int sx = sum4_s8(x0) + sum4_s8(x1);
                acc[t] = fma(-(m * dx), float(sx), acc[t]);
            }
        }
    }
    if (rem > lane * 8u) {
        uint lo, hi;
        float d, m;
        qi8(w + uint64_t(nsb) * uint64_t(sbb), lane, FC_TY, a.tab_ptr, lo, hi, d, m);
        uint x_base = nsb * 256u + lane * 8u;
        uint d_base = nsb * 8u + (lane >> 2);
        for (uint t = 0u; t < FC_NT; ++t) {
            const device uint* xp = (const device uint*)(xq + uint64_t(t) * uint64_t(a.x_stride) + x_base);
            uint x0 = xp[0], x1 = xp[1];
            int dotp = dp4_s8(lo, x0) + dp4_s8(hi, x1);
            float dx = xd[(uint64_t(t) * uint64_t(a.x_stride)) / 32u + d_base];
            acc[t] = fma(d * dx, float(dotp), acc[t]);
            if (has_min) {
                int sx = sum4_s8(x0) + sum4_s8(x1);
                acc[t] = fma(-(m * dx), float(sx), acc[t]);
            }
        }
    }

    for (uint t = 0u; t < FC_NT; ++t) {
        float sum = simd_sum(acc[t]);
        if (lane == 0u) y[uint64_t(t) * uint64_t(ys) + lr] = sum * sc;
    }
}

// Direct FP32 x path with coalesced weight loads & multi-row x reuse.
inline float q4k_coal_step_m(
    const device uint8_t* b,
    uint k,
    thread const float4 x_lo[4],
    thread const float4 x_hi[4],
    float sx_lo,
    float sx_hi)
{
    uint4 hdr = *((const device uint4*)b);
    uint4 qs  = *((const device uint4*)(b + 16u + k * 16u));
    uint chunk = k >> 1;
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
    float d0 = float(dm.x) * float(s_lo), mn0 = float(dm.y) * float(m_lo);
    float d1 = float(dm.x) * float(s_hi), mn1 = float(dm.y) * float(m_hi);
    float sum_lo = 0.0f, sum_hi = 0.0f;
    for (uint w = 0u; w < 4u; ++w) {
        uint v = qs[w];
        sum_lo += dot(float4(as_type<uchar4>(v & 0x0F0F0F0Fu)), x_lo[w]);
        sum_hi += dot(float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu)), x_hi[w]);
    }
    return fma(d0, sum_lo, -mn0 * sx_lo) + fma(d1, sum_hi, -mn1 * sx_hi);
}

inline float q5k_coal_step_m(
    const device uint8_t* b,
    uint k,
    thread const float4 x_lo[4],
    thread const float4 x_hi[4],
    float sx_lo,
    float sx_hi)
{
    uint4 hdr = *((const device uint4*)b);
    uint half_c = k & 1u;
    uint4 qh  = *((const device uint4*)(b + 16u + half_c * 16u));
    uint4 qs  = *((const device uint4*)(b + 48u + k * 16u));
    uint chunk = k >> 1;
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
    float d0 = float(dm.x) * float(s_lo), mn0 = float(dm.y) * float(m_lo);
    float d1 = float(dm.x) * float(s_hi), mn1 = float(dm.y) * float(m_hi);
    uint bit0 = 2u * chunk;
    uint bit1 = bit0 + 1u;
    float sum_lo = 0.0f, sum_hi = 0.0f;
    for (uint w = 0u; w < 4u; ++w) {
        uint v = qs[w];
        uint hv = qh[w];
        uint p_lo = (v & 0x0F0F0F0Fu) | (((hv >> bit0) & 0x01010101u) << 4);
        uint p_hi = ((v >> 4) & 0x0F0F0F0Fu) | (((hv >> bit1) & 0x01010101u) << 4);
        sum_lo += dot(float4(as_type<uchar4>(p_lo)), x_lo[w]);
        sum_hi += dot(float4(as_type<uchar4>(p_hi)), x_hi[w]);
    }
    return fma(d0, sum_lo, -mn0 * sx_lo) + fma(d1, sum_hi, -mn1 * sx_hi);
}

inline void ld_u32x8_a2(const device uint8_t* p, thread uint out[8]) {
    if ((uint64_t(p) & 3ul) == 0ul) {
        const device uint* up = (const device uint*)p;
        for (uint i = 0u; i < 8u; ++i) out[i] = up[i];
    } else {
        uint lo = uint(*((const device uint16_t*)p));
        const device uint* up = (const device uint*)(p + 2u);
        for (uint i = 0u; i < 7u; ++i) {
            uint cur = up[i];
            out[i] = lo | (cur << 16);
            lo = cur >> 16;
        }
        uint hi = uint(*((const device uint16_t*)(p + 30u)));
        out[7] = lo | (hi << 16);
    }
}

inline float q6k_coal_step_m(
    const device uint8_t* b,
    uint k,
    thread const float4 x0[4],
    thread const float4 x1[4],
    float sx0,
    float sx1)
{
    uint n = k >> 2, qt = k & 3u;
    uint ns = 4u * (qt >> 1), hs = 2u * qt;
    float d = float(*((const device half*)(b + 208u)));
    const device int8_t* sc_ptr = (const device int8_t*)(b + 192u + 8u * n + 2u * qt);
    float d0 = d * float(sc_ptr[0]);
    float d1 = d * float(sc_ptr[1]);
    uint ql[8], qh[8];
    ld_u32x8_a2(b + 64u * n + (qt & 1u) * 32u, ql);
    ld_u32x8_a2(b + 128u + 32u * n, qh);
    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint w = 0u; w < 4u; ++w) {
        uint qv0 = ((ql[w] >> ns) & 0x0F0F0F0Fu) | (((qh[w] >> hs) & 0x03030303u) << 4);
        uint qv1 = ((ql[4u + w] >> ns) & 0x0F0F0F0Fu) | (((qh[4u + w] >> hs) & 0x03030303u) << 4);
        sum0 += dot(float4(as_type<uchar4>(qv0)), x0[w]);
        sum1 += dot(float4(as_type<uchar4>(qv1)), x1[w]);
    }
    return fma(d0, sum0 - 32.0f * sx0, d1 * (sum1 - 32.0f * sx1));
}

kernel void gemv_q_f32(
    constant GemvArgs& a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]])
{
    uint r0 = (tgid * simds_per_tg + simd_id) * FC_ROWS_PER_SG;
    uint tot_rows = a.rows + a.rows2;
    if (r0 >= tot_rows) return;

    const device float* x = (const device float*)a.x_ptr;
    float acc[4 * 4];
    for (uint i = 0u; i < FC_ROWS_PER_SG * FC_NT; ++i) acc[i] = 0.0f;

    if (FC_TY == 12u || FC_TY == 13u) {
        uint sbb = (FC_TY == 12u) ? 144u : 176u;
        uint nsb = a.cols >> 8;
        uint64_t rb = uint64_t(nsb) * uint64_t(sbb);
        uint sg_sb = lane >> 3, k = lane & 7u;
        uint chunk = k >> 1, half_c = k & 1u;
        for (uint sb_base = 0u; sb_base < nsb; sb_base += 4u) {
            uint sb = sb_base + sg_sb;
            if (sb < nsb) {
                uint elem_lo = sb * 256u + chunk * 64u + half_c * 16u;
                uint b4 = elem_lo >> 2;
                if (FC_NT == 1u) {
                    const device float4* x4 = (const device float4*)x;
                    float4 x_lo[4] = { x4[b4], x4[b4 + 1u], x4[b4 + 2u], x4[b4 + 3u] };
                    float4 x_hi[4] = { x4[b4 + 8u], x4[b4 + 9u], x4[b4 + 10u], x4[b4 + 11u] };
                    float sx_lo = dot(x_lo[0] + x_lo[1] + x_lo[2] + x_lo[3], float4(1.0f));
                    float sx_hi = dot(x_hi[0] + x_hi[1] + x_hi[2] + x_hi[3], float4(1.0f));
                    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                        uint row = r0 + rr;
                        if (row < tot_rows) {
                            bool sec = (row >= a.rows);
                            uint lr = sec ? (row - a.rows) : row;
                            const device uint8_t* w = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                                + uint64_t(lr) * rb + uint64_t(sb) * uint64_t(sbb);
                            acc[rr] += (FC_TY == 12u)
                                ? q4k_coal_step_m(w, k, x_lo, x_hi, sx_lo, sx_hi)
                                : q5k_coal_step_m(w, k, x_lo, x_hi, sx_lo, sx_hi);
                        }
                    }
                } else {
                    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                        uint row = r0 + rr;
                        if (row < tot_rows) {
                            bool sec = (row >= a.rows);
                            uint lr = sec ? (row - a.rows) : row;
                            const device uint8_t* w = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                                + uint64_t(lr) * rb + uint64_t(sb) * uint64_t(sbb);
                            uint4 hdr = *((const device uint4*)w);
                            uint4 qs  = *((const device uint4*)(w + (FC_TY == 12u ? 16u : 48u) + k * 16u));
                            uint4 qh  = (FC_TY == 13u) ? *((const device uint4*)(w + 16u + half_c * 16u)) : uint4(0u);
                            uint s_lo, m_lo, s_hi, m_hi;
                            if (chunk < 2u) {
                                uint sh = chunk * 16u;
                                s_lo = (hdr.y >> sh) & 63u; s_hi = (hdr.y >> (sh + 8u)) & 63u;
                                m_lo = (hdr.z >> sh) & 63u; m_hi = (hdr.z >> (sh + 8u)) & 63u;
                            } else {
                                uint sh = (chunk - 2u) * 16u;
                                uint b_lo = (hdr.w >> sh) & 0xFFu, b_hi = (hdr.w >> (sh + 8u)) & 0xFFu;
                                s_lo = (b_lo & 0xFu) | (((hdr.y >> (sh + 6u)) & 3u) << 4);
                                m_lo = (b_lo >> 4)   | (((hdr.z >> (sh + 6u)) & 3u) << 4);
                                s_hi = (b_hi & 0xFu) | (((hdr.y >> (sh + 14u)) & 3u) << 4);
                                m_hi = (b_hi >> 4)   | (((hdr.z >> (sh + 14u)) & 3u) << 4);
                            }
                            half2 dm = as_type<half2>(hdr.x);
                            float d0 = float(dm.x) * float(s_lo), mn0 = float(dm.y) * float(m_lo);
                            float d1 = float(dm.x) * float(s_hi), mn1 = float(dm.y) * float(m_hi);
                            uint bit0 = 2u * chunk, bit1 = bit0 + 1u;
                            float4 f_lo[4], f_hi[4];
                            for (uint u = 0u; u < 4u; ++u) {
                                uint v = qs[u];
                                uint p0 = (v & 0x0F0F0F0Fu);
                                uint p1 = ((v >> 4) & 0x0F0F0F0Fu);
                                if (FC_TY == 13u) {
                                    uint hv = qh[u];
                                    p0 |= ((hv >> bit0) & 0x01010101u) << 4;
                                    p1 |= ((hv >> bit1) & 0x01010101u) << 4;
                                }
                                f_lo[u] = float4(as_type<uchar4>(p0));
                                f_hi[u] = float4(as_type<uchar4>(p1));
                            }
                            for (uint t = 0u; t < FC_NT; ++t) {
                                const device float4* x4 = (const device float4*)(x + uint64_t(t) * uint64_t(a.x_stride));
                                float sum_lo = 0.0f, sum_hi = 0.0f, sx_lo = 0.0f, sx_hi = 0.0f;
                                for (uint u = 0u; u < 4u; ++u) {
                                    float4 xl = x4[b4 + u], xh = x4[b4 + 8u + u];
                                    sum_lo += dot(f_lo[u], xl); sum_hi += dot(f_hi[u], xh);
                                    sx_lo += dot(xl, float4(1.0f)); sx_hi += dot(xh, float4(1.0f));
                                }
                                acc[rr * FC_NT + t] += fma(d0, sum_lo, -mn0 * sx_lo) + fma(d1, sum_hi, -mn1 * sx_hi);
                            }
                        }
                    }
                }
            }
        }
    } else if (FC_TY == 14u) {
        uint nsb = a.cols >> 8;
        uint64_t rb = uint64_t(nsb) * 210u;
        uint sg_sb = lane >> 3, k = lane & 7u;
        uint n = k >> 2, qt = k & 3u;
        uint ns = 4u * (qt >> 1), hs = 2u * qt;
        for (uint sb_base = 0u; sb_base < nsb; sb_base += 4u) {
            uint sb = sb_base + sg_sb;
            if (sb < nsb) {
                uint elem_base = sb * 256u + n * 128u + qt * 32u;
                if (FC_NT == 1u) {
                    const device float4* x4 = (const device float4*)(x + elem_base);
                    float4 x0[4] = { x4[0], x4[1], x4[2], x4[3] };
                    float4 x1[4] = { x4[4], x4[5], x4[6], x4[7] };
                    float sx0 = dot(x0[0] + x0[1] + x0[2] + x0[3], float4(1.0f));
                    float sx1 = dot(x1[0] + x1[1] + x1[2] + x1[3], float4(1.0f));
                    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                        uint row = r0 + rr;
                        if (row < tot_rows) {
                            bool sec = (row >= a.rows);
                            uint lr = sec ? (row - a.rows) : row;
                            const device uint8_t* w = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                                + uint64_t(lr) * rb + uint64_t(sb) * 210u;
                            acc[rr] += q6k_coal_step_m(w, k, x0, x1, sx0, sx1);
                        }
                    }
                } else {
                    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                        uint row = r0 + rr;
                        if (row < tot_rows) {
                            bool sec = (row >= a.rows);
                            uint lr = sec ? (row - a.rows) : row;
                            const device uint8_t* b = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                                + uint64_t(lr) * rb + uint64_t(sb) * 210u;
                            float d = float(*((const device half*)(b + 208u)));
                            const device int8_t* sc_ptr = (const device int8_t*)(b + 192u + 8u * n + 2u * qt);
                            float d0 = d * float(sc_ptr[0]), d1 = d * float(sc_ptr[1]);
                            const device uint8_t* ql_p = b + 64u * n + (qt & 1u) * 32u;
                            const device uint8_t* qh_p = b + 128u + 32u * n;
                            float4 w0[4], w1[4];
                            for (uint u = 0u; u < 4u; ++u) {
                                const device uint16_t* ql_h = (const device uint16_t*)(ql_p + u * 4u);
                                const device uint16_t* qh_h = (const device uint16_t*)(qh_p + u * 4u);
                                uint qv = vsub4((((uint(ql_h[0]) | (uint(ql_h[1]) << 16)) >> ns) & 0x0F0F0F0Fu)
                                    | ((((uint(qh_h[0]) | (uint(qh_h[1]) << 16)) >> hs) & 0x03030303u) << 4), 0x20202020u);
                                w0[u] = float4(as_type<char4>(qv)) * d0;
                                ql_h = (const device uint16_t*)(ql_p + 16u + u * 4u);
                                qh_h = (const device uint16_t*)(qh_p + 16u + u * 4u);
                                qv = vsub4((((uint(ql_h[0]) | (uint(ql_h[1]) << 16)) >> ns) & 0x0F0F0F0Fu)
                                    | ((((uint(qh_h[0]) | (uint(qh_h[1]) << 16)) >> hs) & 0x03030303u) << 4), 0x20202020u);
                                w1[u] = float4(as_type<char4>(qv)) * d1;
                            }
                            for (uint t = 0u; t < FC_NT; ++t) {
                                const device float4* x4 = (const device float4*)(x + uint64_t(t) * uint64_t(a.x_stride) + elem_base);
                                float s = 0.0f;
                                for (uint u = 0u; u < 4u; ++u) s += dot(w0[u], x4[u]) + dot(w1[u], x4[4u + u]);
                                acc[rr * FC_NT + t] += s;
                            }
                        }
                    }
                }
            }
        }
    } else if (FC_TY == 8u || FC_TY == 2u) {
        // Q8_0 (8, 34B) & Q4_0 (2, 18B): 4 lanes cover one 32-elem block -> 8 blocks per simdgroup.
        uint bb = (FC_TY == 8u) ? 34u : 18u;
        uint nblk = a.cols >> 5;
        uint64_t rb = uint64_t(nblk) * uint64_t(bb);
        uint blk_off = lane >> 2;
        uint j = lane & 3u;
        for (uint b0 = 0u; b0 < nblk; b0 += 8u) {
            uint bi = b0 + blk_off;
            if (bi < nblk) {
                uint elem_base = bi * 32u + j * 8u;
                if (FC_NT == 1u) {
                    const device float4* x4 = (const device float4*)(x + elem_base);
                    float4 xv0 = x4[0], xv1 = x4[1];
                    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                        uint row = r0 + rr;
                        if (row < tot_rows) {
                            bool sec = (row >= a.rows);
                            uint lr = sec ? (row - a.rows) : row;
                            const device uint8_t* blk = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                                + uint64_t(lr) * rb + uint64_t(bi) * uint64_t(bb);
                            float d = float(*((const device half*)blk));
                            if (FC_TY == 8u) {
                                uint2 q = ld8_u8(blk, 2u + j * 8u, 8u);
                                acc[rr] += d * (dot(float4(as_type<char4>(q.x)), xv0) + dot(float4(as_type<char4>(q.y)), xv1));
                            } else {
                                uint sh = (j >= 2u) ? 4u : 0u;
                                uint2 q = ld8_u8(blk, 2u + (j & 1u) * 8u, 2u);
                                char4 c0 = as_type<char4>(vsub4((q.x >> sh) & 0x0F0F0F0Fu, 0x08080808u));
                                char4 c1 = as_type<char4>(vsub4((q.y >> sh) & 0x0F0F0F0Fu, 0x08080808u));
                                acc[rr] += d * (dot(float4(c0), xv0) + dot(float4(c1), xv1));
                            }
                        }
                    }
                } else {
                    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                        uint row = r0 + rr;
                        if (row < tot_rows) {
                            bool sec = (row >= a.rows);
                            uint lr = sec ? (row - a.rows) : row;
                            const device uint8_t* blk = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                                + uint64_t(lr) * rb + uint64_t(bi) * uint64_t(bb);
                            float d = float(*((const device half*)blk));
                            float4 w0, w1;
                            if (FC_TY == 8u) {
                                uint2 q = ld8_u8(blk, 2u + j * 8u, 8u);
                                w0 = float4(as_type<char4>(q.x)) * d;
                                w1 = float4(as_type<char4>(q.y)) * d;
                            } else {
                                uint sh = (j >= 2u) ? 4u : 0u;
                                uint2 q = ld8_u8(blk, 2u + (j & 1u) * 8u, 2u);
                                char4 c0 = as_type<char4>(vsub4((q.x >> sh) & 0x0F0F0F0Fu, 0x08080808u));
                                char4 c1 = as_type<char4>(vsub4((q.y >> sh) & 0x0F0F0F0Fu, 0x08080808u));
                                w0 = float4(c0) * d;
                                w1 = float4(c1) * d;
                            }
                            for (uint t = 0u; t < FC_NT; ++t) {
                                const device float4* x4 = (const device float4*)(x + uint64_t(t) * uint64_t(a.x_stride) + elem_base);
                                acc[rr * FC_NT + t] += dot(w0, x4[0]) + dot(w1, x4[1]);
                            }
                        }
                    }
                }
            }
        }
    } else {
        // Generic FP32 dequant path for all remaining quantized types (including partial tail super-blocks).
        uint64_t sbb = uint64_t(sbb_for_ty(FC_TY));
        uint64_t rb = rowb_for_ty(FC_TY, a.cols);
        uint nsb = a.cols >> 8;
        uint rem = a.cols & 255u;
        for (uint s = 0u; s < nsb; ++s) {
            uint col = s * 256u + lane * 8u;
            float4 xv0[4], xv1[4];
            for (uint t = 0u; t < FC_NT; ++t) {
                const device float4* x4 = (const device float4*)(x + uint64_t(t) * uint64_t(a.x_stride) + col);
                xv0[t] = x4[0];
                xv1[t] = x4[1];
            }
            for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                uint row = r0 + rr;
                if (row < tot_rows) {
                    bool sec = (row >= a.rows);
                    uint lr = sec ? (row - a.rows) : row;
                    const device uint8_t* blk = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                        + uint64_t(lr) * rb + uint64_t(s) * sbb;
                    float v[8];
                    deq8(blk, lane, FC_TY, a.tab_ptr, v);
                    float4 w0 = float4(v[0], v[1], v[2], v[3]);
                    float4 w1 = float4(v[4], v[5], v[6], v[7]);
                    for (uint t = 0u; t < FC_NT; ++t) {
                        acc[rr * FC_NT + t] += dot(w0, xv0[t]) + dot(w1, xv1[t]);
                    }
                }
            }
        }
        if (rem > lane * 8u) {
            uint col = nsb * 256u + lane * 8u;
            float4 xv0[4], xv1[4];
            for (uint t = 0u; t < FC_NT; ++t) {
                const device float4* x4 = (const device float4*)(x + uint64_t(t) * uint64_t(a.x_stride) + col);
                xv0[t] = x4[0];
                xv1[t] = x4[1];
            }
            for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                uint row = r0 + rr;
                if (row < tot_rows) {
                    bool sec = (row >= a.rows);
                    uint lr = sec ? (row - a.rows) : row;
                    const device uint8_t* blk = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                        + uint64_t(lr) * rb + uint64_t(nsb) * sbb;
                    float v[8];
                    deq8(blk, lane, FC_TY, a.tab_ptr, v);
                    float4 w0 = float4(v[0], v[1], v[2], v[3]);
                    float4 w1 = float4(v[4], v[5], v[6], v[7]);
                    for (uint t = 0u; t < FC_NT; ++t) {
                        acc[rr * FC_NT + t] += dot(w0, xv0[t]) + dot(w1, xv1[t]);
                    }
                }
            }
        }
    }

    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
        uint row = r0 + rr;
        if (row < tot_rows) {
            bool sec = (row >= a.rows);
            uint lr = sec ? (row - a.rows) : row;
            float sc = sec ? a.sc2 : a.sc1;
            uint ys = sec ? a.y2_stride : a.y_stride;
            device float* y = (device float*)(sec ? a.y2_ptr : a.y_ptr);
            for (uint t = 0u; t < FC_NT; ++t) {
                float sum = simd_sum(acc[rr * FC_NT + t]);
                if (lane == 0u) y[uint64_t(t) * uint64_t(ys) + lr] = sum * sc;
            }
        }
    }
}


// MoE per-slot GEMV (supports float weights, direct FP32 x, and Q8_32 xq, plus gate/up pairing).
struct MoeGemvArgs {
    uint64_t w_ptr;
    uint64_t w_stride;
    int64_t  w2_off;
    uint64_t ids_ptr;
    uint64_t x_ptr;
    uint64_t xd_ptr;
    uint64_t y_ptr;
    int64_t  y2_off;
    uint64_t tab_ptr;
    uint32_t x_stride;   // in f32 elements (or cols bytes for xq)
    uint32_t rows;
    uint32_t cols;
    uint32_t xg;         // slots per input row
};

kernel void moe_gemv_f(
    constant MoeGemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]])
{
    uint slot = tgid.y;
    int e = ((const device int*)a.ids_ptr)[slot];
    if (e < 0) return;

    uint r0 = (tgid.x * simds_per_tg + simd_id) * FC_ROWS_PER_SG;
    if (r0 >= a.rows) return;

    uint64_t rb = rowb_for_ty(FC_TY, a.cols);
    uint64_t sbb = uint64_t(sbb_for_ty(FC_TY));
    uint64_t w_base_u = a.w_ptr + uint64_t(e) * a.w_stride;
    if (tgid.z != 0u) w_base_u = uint64_t(int64_t(w_base_u) + a.w2_off);
    const device uint8_t* w_base = (const device uint8_t*)w_base_u;

    uint tok = slot / a.xg;
    const device float* x = (const device float*)a.x_ptr + uint64_t(tok) * uint64_t(a.x_stride);
    uint64_t y_base_u = a.y_ptr + uint64_t(slot) * uint64_t(a.rows) * 4ul;
    if (tgid.z != 0u) y_base_u = uint64_t(int64_t(y_base_u) + a.y2_off);
    device float* y = (device float*)y_base_u;

    uint n_vec8 = a.cols / 8u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = lane; s < n_vec8; s += 32u) {
        uint col = s * 8u;
        const device float4* xp = (const device float4*)(x + col);
        float4 xv0 = xp[0], xv1 = xp[1];
        for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
            uint row = r0 + rr;
            if (row < a.rows) {
                float4 w0, w1;
                if (FC_TY == 0u || FC_TY == 1u || FC_TY == 30u) {
                    uint elem_bytes = (FC_TY == 0u) ? 4u : 2u;
                    load_f_weight_8(w_base + uint64_t(row) * rb + uint64_t(col) * uint64_t(elem_bytes), FC_TY, w0, w1);
                } else {
                    float v[8];
                    const device uint8_t* blk = w_base + uint64_t(row) * rb + uint64_t(s >> 5) * sbb;
                    deq8(blk, s & 31u, FC_TY, a.tab_ptr, v);
                    w0 = float4(v[0], v[1], v[2], v[3]);
                    w1 = float4(v[4], v[5], v[6], v[7]);
                }
                acc[rr] += dot(w0, xv0) + dot(w1, xv1);
            }
        }
    }
    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
        uint row = r0 + rr;
        if (row < a.rows) {
            float sum = simd_sum(acc[rr]);
            if (lane == 0u) y[row] = sum;
        }
    }
}

kernel void moe_gemv_q_xq(
    constant MoeGemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]])
{
    uint slot = tgid.y;
    int e = ((const device int*)a.ids_ptr)[slot];
    if (e < 0) return;

    uint row = tgid.x * simds_per_tg + simd_id;
    if (row >= a.rows) return;

    uint sbb = sbb_for_ty(FC_TY);
    uint64_t rb = uint64_t(rowb_for_ty(FC_TY, a.cols));
    uint64_t w_base_u = a.w_ptr + uint64_t(e) * a.w_stride;
    if (tgid.z != 0u) w_base_u = uint64_t(int64_t(w_base_u) + a.w2_off);
    const device uint8_t* w = (const device uint8_t*)w_base_u + uint64_t(row) * rb;

    uint tok = slot / a.xg;
    const device uint8_t* xq = (const device uint8_t*)a.x_ptr + uint64_t(tok) * uint64_t(a.cols);
    const device float* xd = (const device float*)a.xd_ptr + uint64_t(tok) * uint64_t(a.cols >> 5);
    bool has_min = has_min_for_ty(FC_TY);

    uint nsb = a.cols >> 8;
    uint rem = a.cols & 255u;
    float acc = 0.0f;
    for (uint s = 0u; s < nsb; ++s) {
        uint lo, hi;
        float d, m;
        qi8(w + uint64_t(s) * uint64_t(sbb), lane, FC_TY, a.tab_ptr, lo, hi, d, m);
        const device uint* xp = (const device uint*)(xq + s * 256u + lane * 8u);
        uint x0 = xp[0], x1 = xp[1];
        int dotp = dp4_s8(lo, x0) + dp4_s8(hi, x1);
        float dx = xd[s * 8u + (lane >> 2)];
        acc = fma(d * dx, float(dotp), acc);
        if (has_min) {
            int sx = sum4_s8(x0) + sum4_s8(x1);
            acc = fma(-(m * dx), float(sx), acc);
        }
    }
    if (rem > lane * 8u) {
        uint lo, hi;
        float d, m;
        qi8(w + uint64_t(nsb) * uint64_t(sbb), lane, FC_TY, a.tab_ptr, lo, hi, d, m);
        const device uint* xp = (const device uint*)(xq + nsb * 256u + lane * 8u);
        uint x0 = xp[0], x1 = xp[1];
        int dotp = dp4_s8(lo, x0) + dp4_s8(hi, x1);
        float dx = xd[nsb * 8u + (lane >> 2)];
        acc = fma(d * dx, float(dotp), acc);
        if (has_min) {
            int sx = sum4_s8(x0) + sum4_s8(x1);
            acc = fma(-(m * dx), float(sx), acc);
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        uint64_t y_base_u = a.y_ptr + uint64_t(slot) * uint64_t(a.rows) * 4ul;
        if (tgid.z != 0u) y_base_u = uint64_t(int64_t(y_base_u) + a.y2_off);
        ((device float*)y_base_u)[row] = sum;
    }
}

kernel void moe_gemv_q_f32(
    constant MoeGemvArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]])
{
    uint slot = tgid.y;
    int e = ((const device int*)a.ids_ptr)[slot];
    if (e < 0) return;

    uint r0 = (tgid.x * simds_per_tg + simd_id) * FC_ROWS_PER_SG;
    if (r0 >= a.rows) return;

    uint64_t w_base_u = a.w_ptr + uint64_t(e) * a.w_stride;
    if (tgid.z != 0u) w_base_u = uint64_t(int64_t(w_base_u) + a.w2_off);
    const device uint8_t* w_base = (const device uint8_t*)w_base_u;

    uint tok = slot / a.xg;
    const device float* x = (const device float*)a.x_ptr + uint64_t(tok) * uint64_t(a.x_stride);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (FC_TY == 12u || FC_TY == 13u) {
        uint sbb = (FC_TY == 12u) ? 144u : 176u;
        uint nsb = a.cols >> 8;
        uint64_t rb = uint64_t(nsb) * uint64_t(sbb);
        uint sg_sb = lane >> 3, k = lane & 7u;
        uint chunk = k >> 1, half_c = k & 1u;
        const device float4* x4 = (const device float4*)x;
        for (uint sb_base = 0u; sb_base < nsb; sb_base += 4u) {
            uint sb = sb_base + sg_sb;
            if (sb < nsb) {
                uint b4 = (sb * 256u + chunk * 64u + half_c * 16u) >> 2;
                float4 x_lo[4] = { x4[b4], x4[b4 + 1u], x4[b4 + 2u], x4[b4 + 3u] };
                float4 x_hi[4] = { x4[b4 + 8u], x4[b4 + 9u], x4[b4 + 10u], x4[b4 + 11u] };
                float sx_lo = dot(x_lo[0] + x_lo[1] + x_lo[2] + x_lo[3], float4(1.0f));
                float sx_hi = dot(x_hi[0] + x_hi[1] + x_hi[2] + x_hi[3], float4(1.0f));
                for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                    uint row = r0 + rr;
                    if (row < a.rows) {
                        const device uint8_t* w = w_base + uint64_t(row) * rb + uint64_t(sb) * uint64_t(sbb);
                        acc[rr] += (FC_TY == 12u)
                            ? q4k_coal_step_m(w, k, x_lo, x_hi, sx_lo, sx_hi)
                            : q5k_coal_step_m(w, k, x_lo, x_hi, sx_lo, sx_hi);
                    }
                }
            }
        }
    } else if (FC_TY == 14u) {
        uint nsb = a.cols >> 8;
        uint64_t rb = uint64_t(nsb) * 210u;
        uint sg_sb = lane >> 3, k = lane & 7u;
        uint n = k >> 2, qt = k & 3u;
        for (uint sb_base = 0u; sb_base < nsb; sb_base += 4u) {
            uint sb = sb_base + sg_sb;
            if (sb < nsb) {
                uint elem_base = sb * 256u + n * 128u + qt * 32u;
                const device float4* x4 = (const device float4*)(x + elem_base);
                float4 x0[4] = { x4[0], x4[1], x4[2], x4[3] };
                float4 x1[4] = { x4[4], x4[5], x4[6], x4[7] };
                float sx0 = dot(x0[0] + x0[1] + x0[2] + x0[3], float4(1.0f));
                float sx1 = dot(x1[0] + x1[1] + x1[2] + x1[3], float4(1.0f));
                for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                    uint row = r0 + rr;
                    if (row < a.rows) {
                        const device uint8_t* w = w_base + uint64_t(row) * rb + uint64_t(sb) * 210u;
                        acc[rr] += q6k_coal_step_m(w, k, x0, x1, sx0, sx1);
                    }
                }
            }
        }
    } else if (FC_TY == 8u || FC_TY == 2u) {
        uint bb = (FC_TY == 8u) ? 34u : 18u;
        uint nblk = a.cols >> 5;
        uint64_t rb = uint64_t(nblk) * uint64_t(bb);
        uint blk_off = lane >> 2;
        uint j = lane & 3u;
        for (uint b0 = 0u; b0 < nblk; b0 += 8u) {
            uint bi = b0 + blk_off;
            if (bi < nblk) {
                uint elem_base = bi * 32u + j * 8u;
                const device float4* x4 = (const device float4*)(x + elem_base);
                float4 xv0 = x4[0], xv1 = x4[1];
                for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                    uint row = r0 + rr;
                    if (row < a.rows) {
                        const device uint8_t* blk = w_base + uint64_t(row) * rb + uint64_t(bi) * uint64_t(bb);
                        float d = float(*((const device half*)blk));
                        if (FC_TY == 8u) {
                            uint2 q = ld8_u8(blk, 2u + j * 8u, 8u);
                            acc[rr] += d * (dot(float4(as_type<char4>(q.x)), xv0) + dot(float4(as_type<char4>(q.y)), xv1));
                        } else {
                            uint sh = (j >= 2u) ? 4u : 0u;
                            uint2 q = ld8_u8(blk, 2u + (j & 1u) * 8u, 2u);
                            char4 c0 = as_type<char4>(vsub4((q.x >> sh) & 0x0F0F0F0Fu, 0x08080808u));
                            char4 c1 = as_type<char4>(vsub4((q.y >> sh) & 0x0F0F0F0Fu, 0x08080808u));
                            acc[rr] += d * (dot(float4(c0), xv0) + dot(float4(c1), xv1));
                        }
                    }
                }
            }
        }
    } else {
        uint64_t sbb = uint64_t(sbb_for_ty(FC_TY));
        uint64_t rb = rowb_for_ty(FC_TY, a.cols);
        uint nsb = a.cols >> 8;
        uint rem = a.cols & 255u;
        for (uint s = 0u; s < nsb; ++s) {
            uint col = s * 256u + lane * 8u;
            const device float4* x4 = (const device float4*)(x + col);
            float4 xv0 = x4[0], xv1 = x4[1];
            for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                uint row = r0 + rr;
                if (row < a.rows) {
                    const device uint8_t* blk = w_base + uint64_t(row) * rb + uint64_t(s) * sbb;
                    float v[8];
                    deq8(blk, lane, FC_TY, a.tab_ptr, v);
                    float4 w0 = float4(v[0], v[1], v[2], v[3]);
                    float4 w1 = float4(v[4], v[5], v[6], v[7]);
                    acc[rr] += dot(w0, xv0) + dot(w1, xv1);
                }
            }
        }
        if (rem > lane * 8u) {
            uint col = nsb * 256u + lane * 8u;
            const device float4* x4 = (const device float4*)(x + col);
            float4 xv0 = x4[0], xv1 = x4[1];
            for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                uint row = r0 + rr;
                if (row < a.rows) {
                    const device uint8_t* blk = w_base + uint64_t(row) * rb + uint64_t(nsb) * sbb;
                    float v[8];
                    deq8(blk, lane, FC_TY, a.tab_ptr, v);
                    float4 w0 = float4(v[0], v[1], v[2], v[3]);
                    float4 w1 = float4(v[4], v[5], v[6], v[7]);
                    acc[rr] += dot(w0, xv0) + dot(w1, xv1);
                }
            }
        }
    }

    uint64_t y_base_u = a.y_ptr + uint64_t(slot) * uint64_t(a.rows) * 4ul;
    if (tgid.z != 0u) y_base_u = uint64_t(int64_t(y_base_u) + a.y2_off);
    device float* y = (device float*)y_base_u;
    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
        uint row = r0 + rr;
        if (row < a.rows) {
            float sum = simd_sum(acc[rr]);
            if (lane == 0u) y[row] = sum;
        }
    }
}
