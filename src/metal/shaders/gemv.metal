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
    uint64_t ids_ptr;    // non-zero: indirect row indices (gemv_rows / gemv_rows_n)
    uint32_t x_stride;   // in f32 elements
    uint32_t y_stride;   // in f32 elements
    uint32_t y2_stride;  // in f32 elements
    uint32_t rows;
    uint32_t rows2;
    uint32_t cols;
    float sc1;
    float sc2;
    float silu_sc;       // non-zero: apply silu(val * silu_sc) to matrix A outputs (gemvq2_silu)
    uint32_t phys_rows;
};

inline float silu_exact(float x) {
    float e = (-x < -104.0f) ? 0.0f : precise::exp(-x);
    return precise::divide(x, 1.0f + e);
}

inline uint gemv_wrow(constant GemvArgs& a, uint lr, bool sec) {
    if (!sec && a.ids_ptr != 0ul) {
        int raw = ((const device int*)a.ids_ptr)[lr];
        if (raw < 0 || (a.phys_rows > 0u && uint(raw) >= a.phys_rows)) return 0xffffffffu;
        return uint(raw);
    }
    return lr;
}

inline float4 ld_f4(const device float* p, bool aligned16) {
    return aligned16 ? *((const device float4*)p) : float4(*((const device packed_float4*)p));
}

inline void ld_f4x2(const device float* p, bool aligned16, thread float4& v0, thread float4& v1) {
    if (aligned16) {
        const device float4* p4 = (const device float4*)p;
        v0 = p4[0]; v1 = p4[1];
    } else {
        const device packed_float4* p4 = (const device packed_float4*)p;
        v0 = float4(p4[0]); v1 = float4(p4[1]);
    }
}

inline void ld_f4x4(const device float* p, bool aligned16, thread float4& v0, thread float4& v1, thread float4& v2, thread float4& v3) {
    if (aligned16) {
        const device float4* p4 = (const device float4*)p;
        v0 = p4[0]; v1 = p4[1]; v2 = p4[2]; v3 = p4[3];
    } else {
        const device packed_float4* p4 = (const device packed_float4*)p;
        v0 = float4(p4[0]); v1 = float4(p4[1]); v2 = float4(p4[2]); v3 = float4(p4[3]);
    }
}

inline void ld_f4_arr4_pair(const device float* p0, const device float* p1, bool aligned16, thread float4 a[4], thread float4 b[4]) {
    if (aligned16) {
        const device float4* q0 = (const device float4*)p0;
        const device float4* q1 = (const device float4*)p1;
        a[0] = q0[0]; a[1] = q0[1]; a[2] = q0[2]; a[3] = q0[3];
        b[0] = q1[0]; b[1] = q1[1]; b[2] = q1[2]; b[3] = q1[3];
    } else {
        const device packed_float4* q0 = (const device packed_float4*)p0;
        const device packed_float4* q1 = (const device packed_float4*)p1;
        a[0] = float4(q0[0]); a[1] = float4(q0[1]); a[2] = float4(q0[2]); a[3] = float4(q0[3]);
        b[0] = float4(q1[0]); b[1] = float4(q1[1]); b[2] = float4(q1[2]); b[3] = float4(q1[3]);
    }
}

inline void load_f_weight_8(const device uint8_t* p, uint ty, thread float4& w0, thread float4& w1) {
    if (ty == 0u) {
        ld_f4x2((const device float*)p, (ulong(p) & 15ul) == 0ul, w0, w1);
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
    const bool x_aligned16 = ((ulong(x) & 15ul) == 0ul) && (FC_NT == 1u || (a.x_stride & 3u) == 0u);
    uint n_vec8 = a.cols / 8u;

    float acc[4 * 4];
    for (uint i = 0u; i < FC_ROWS_PER_SG * FC_NT; ++i) acc[i] = 0.0f;

    for (uint s = lane; s < n_vec8; s += 32u) {
        uint col = s * 8u;
        float4 xv0[4], xv1[4];
        for (uint t = 0u; t < FC_NT; ++t) {
            ld_f4x2(x + uint64_t(t) * uint64_t(a.x_stride) + col, x_aligned16, xv0[t], xv1[t]);
        }
        for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
            uint row = r0 + rr;
            if (row < tot_rows) {
                bool sec = (row >= a.rows);
                uint lr = sec ? (row - a.rows) : row;
                uint wrow = gemv_wrow(a, lr, sec);
                if (wrow == 0xffffffffu) continue;
                const device uint8_t* base = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr);
                float4 w0, w1;
                if (FC_TY == 0u || FC_TY == 1u || FC_TY == 30u) {
                    uint elem_bytes = (FC_TY == 0u) ? 4u : 2u;
                    const device uint8_t* p = base + uint64_t(wrow) * rb + uint64_t(col) * uint64_t(elem_bytes);
                    load_f_weight_8(p, FC_TY, w0, w1);
                } else {
                    float v[8];
                    const device uint8_t* blk = base + uint64_t(wrow) * rb + uint64_t(s >> 5) * sbb;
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
                if (lane == 0u) {
                    float val = sum * sc;
                    if (!second && a.silu_sc != 0.0f) val = silu_exact(val * a.silu_sc);
                    y[uint64_t(t) * uint64_t(ys) + lr] = val;
                }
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
    uint wrow = gemv_wrow(a, lr, second);
    if (wrow == 0xffffffffu) {
        if (lane == 0u) {
            for (uint t = 0u; t < FC_NT; ++t) y[uint64_t(t) * uint64_t(ys) + lr] = 0.0f;
        }
        return;
    }
    const device uint8_t* w = (const device uint8_t*)(second ? a.w2_ptr : a.w_ptr) + uint64_t(wrow) * rb;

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
        if (lane == 0u) {
            float val = sum * sc;
            if (!second && a.silu_sc != 0.0f) val = silu_exact(val * a.silu_sc);
            y[uint64_t(t) * uint64_t(ys) + lr] = val;
        }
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

inline uint2 ld8_a2(const device uint8_t* p) {
    ushort4 v = ushort4(*(const device packed_ushort4*)p);
    return uint2(uint(v.x) | (uint(v.y) << 16), uint(v.z) | (uint(v.w) << 16));
}

inline void ld_u32x8_a2(const device uint8_t* p, thread uint out[8]) {
    uint2 v0 = ld8_a2(p);
    uint2 v1 = ld8_a2(p + 8u);
    uint2 v2 = ld8_a2(p + 16u);
    uint2 v3 = ld8_a2(p + 24u);
    out[0] = v0.x; out[1] = v0.y;
    out[2] = v1.x; out[3] = v1.y;
    out[4] = v2.x; out[5] = v2.y;
    out[6] = v3.x; out[7] = v3.y;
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

inline float q5k_coal_step_h(
    const device uint8_t* b,
    uint k,
    thread const half4 x_lo[4],
    thread const half4 x_hi[4],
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
    float4 sum_lo = float4(0.0f), sum_hi = float4(0.0f);
    for (uint w = 0u; w < 4u; ++w) {
        uint v = qs[w];
        uint hv = qh[w];
        uint p_lo = (v & 0x0F0F0F0Fu) | (((hv >> bit0) & 0x01010101u) << 4);
        uint p_hi = ((v >> 4) & 0x0F0F0F0Fu) | (((hv >> bit1) & 0x01010101u) << 4);
        sum_lo += float4(half4(as_type<uchar4>(p_lo)) * x_lo[w]);
        sum_hi += float4(half4(as_type<uchar4>(p_hi)) * x_hi[w]);
    }
    float sl = (sum_lo.x + sum_lo.y) + (sum_lo.z + sum_lo.w);
    float sh_v = (sum_hi.x + sum_hi.y) + (sum_hi.z + sum_hi.w);
    return fma(d0, sl, -mn0 * sx_lo) + fma(d1, sh_v, -mn1 * sx_hi);
}

inline float q6k_coal_step_h(
    const device uint8_t* b,
    uint k,
    thread const half4 x0[4],
    thread const half4 x1[4],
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
    float4 sum0 = float4(0.0f), sum1 = float4(0.0f);
    for (uint w = 0u; w < 4u; ++w) {
        uint qv0 = ((ql[w] >> ns) & 0x0F0F0F0Fu) | (((qh[w] >> hs) & 0x03030303u) << 4);
        uint qv1 = ((ql[4u + w] >> ns) & 0x0F0F0F0Fu) | (((qh[4u + w] >> hs) & 0x03030303u) << 4);
        sum0 += float4(half4(as_type<uchar4>(qv0)) * x0[w]);
        sum1 += float4(half4(as_type<uchar4>(qv1)) * x1[w]);
    }
    float s0 = (sum0.x + sum0.y) + (sum0.z + sum0.w);
    float s1 = (sum1.x + sum1.y) + (sum1.z + sum1.w);
    return fma(d0, s0 - 32.0f * sx0, d1 * (s1 - 32.0f * sx1));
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
    const bool x_aligned16 = ((ulong(x) & 15ul) == 0ul) && (FC_NT == 1u || (a.x_stride & 3u) == 0u);
    float acc[4 * 4];
    for (uint i = 0u; i < FC_ROWS_PER_SG * FC_NT; ++i) acc[i] = 0.0f;

    if (FC_TY == 12u || FC_TY == 13u) {
        uint sbb = (FC_TY == 12u) ? 144u : 176u;
        uint nsb = a.cols >> 8;
        uint64_t rb = uint64_t(nsb) * uint64_t(sbb);
        if (FC_NT == 1u && nsb == 2u && FC_ROWS_PER_SG >= 2u) {
            uint half_w = lane >> 4;
            uint sb = (lane >> 3) & 1u;
            uint k = lane & 7u;
            uint chunk = k >> 1, half_c = k & 1u;
            uint elem_lo = sb * 256u + chunk * 64u + half_c * 16u;
            float4 x_lo[4], x_hi[4];
            ld_f4_arr4_pair(x + elem_lo, x + elem_lo + 32u, x_aligned16, x_lo, x_hi);
            float sx_lo = dot(x_lo[0] + x_lo[1] + x_lo[2] + x_lo[3], float4(1.0f));
            float sx_hi = dot(x_hi[0] + x_hi[1] + x_hi[2] + x_hi[3], float4(1.0f));
            for (uint rr = half_w; rr < FC_ROWS_PER_SG; rr += 2u) {
                uint row = r0 + rr;
                if (row < tot_rows) {
                    bool sec = (row >= a.rows);
                    uint lr = sec ? (row - a.rows) : row;
                    uint wrow = gemv_wrow(a, lr, sec);
                    float v = 0.0f;
                    if (wrow != 0xffffffffu) {
                        const device uint8_t* w = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                            + uint64_t(wrow) * rb + uint64_t(sb) * uint64_t(sbb);
                        v = (FC_TY == 12u)
                            ? q4k_coal_step_m(w, k, x_lo, x_hi, sx_lo, sx_hi)
                            : q5k_coal_step_m(w, k, x_lo, x_hi, sx_lo, sx_hi);
                    }
                    v += simd_shuffle_xor(v, 8u);
                    v += simd_shuffle_xor(v, 4u);
                    v += simd_shuffle_xor(v, 2u);
                    v += simd_shuffle_xor(v, 1u);
                    if ((lane & 15u) == 0u) {
                        float sc = sec ? a.sc2 : a.sc1;
                        device float* y = (device float*)(sec ? a.y2_ptr : a.y_ptr);
                        float val = v * sc;
                        if (!sec && a.silu_sc != 0.0f) val = silu_exact(val * a.silu_sc);
                        y[lr] = val;
                    }
                }
            }
            return;
        }
        if (FC_NT == 1u && nsb == 1u && FC_ROWS_PER_SG == 4u) {
            uint qw = lane >> 3;
            uint k = lane & 7u;
            uint chunk = k >> 1, half_c = k & 1u;
            uint elem_lo = chunk * 64u + half_c * 16u;
            float4 x_lo[4], x_hi[4];
            ld_f4_arr4_pair(x + elem_lo, x + elem_lo + 32u, x_aligned16, x_lo, x_hi);
            float sx_lo = dot(x_lo[0] + x_lo[1] + x_lo[2] + x_lo[3], float4(1.0f));
            float sx_hi = dot(x_hi[0] + x_hi[1] + x_hi[2] + x_hi[3], float4(1.0f));
            uint row = r0 + qw;
            if (row < tot_rows) {
                bool sec = (row >= a.rows);
                uint lr = sec ? (row - a.rows) : row;
                uint wrow = gemv_wrow(a, lr, sec);
                float v = 0.0f;
                if (wrow != 0xffffffffu) {
                    const device uint8_t* w = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr) + uint64_t(wrow) * rb;
                    v = (FC_TY == 12u)
                        ? q4k_coal_step_m(w, k, x_lo, x_hi, sx_lo, sx_hi)
                        : q5k_coal_step_m(w, k, x_lo, x_hi, sx_lo, sx_hi);
                }
                v += simd_shuffle_xor(v, 4u);
                v += simd_shuffle_xor(v, 2u);
                v += simd_shuffle_xor(v, 1u);
                if (k == 0u) {
                    float sc = sec ? a.sc2 : a.sc1;
                    device float* y = (device float*)(sec ? a.y2_ptr : a.y_ptr);
                    float val = v * sc;
                    if (!sec && a.silu_sc != 0.0f) val = silu_exact(val * a.silu_sc);
                    y[lr] = val;
                }
            }
            return;
        }
        uint sg_sb = lane >> 3, k = lane & 7u;
        uint chunk = k >> 1, half_c = k & 1u;
        if (FC_NT == 1u && x_aligned16 && a.ids_ptr == 0ul) {
            for (uint sb_base = 0u; sb_base < nsb; sb_base += 4u) {
                uint sb = sb_base + sg_sb;
                if (sb < nsb) {
                    uint elem_lo = sb * 256u + chunk * 64u + half_c * 16u;
                    const device float4* x4 = (const device float4*)(x + elem_lo);
                    float4 x_lo[4] = { x4[0], x4[1], x4[2], x4[3] };
                    float4 x_hi[4] = { x4[8], x4[9], x4[10], x4[11] };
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
                }
            }
        } else {
        for (uint sb_base = 0u; sb_base < nsb; sb_base += 4u) {
            uint sb = sb_base + sg_sb;
            if (sb < nsb) {
                uint elem_lo = sb * 256u + chunk * 64u + half_c * 16u;
                if (FC_NT == 1u) {
                    float4 x_lo[4], x_hi[4];
                    ld_f4_arr4_pair(x + elem_lo, x + elem_lo + 32u, x_aligned16, x_lo, x_hi);
                    float sx_lo = dot(x_lo[0] + x_lo[1] + x_lo[2] + x_lo[3], float4(1.0f));
                    float sx_hi = dot(x_hi[0] + x_hi[1] + x_hi[2] + x_hi[3], float4(1.0f));
                    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                        uint row = r0 + rr;
                        if (row < tot_rows) {
                            bool sec = (row >= a.rows);
                            uint lr = sec ? (row - a.rows) : row;
                            uint wrow = gemv_wrow(a, lr, sec);
                            if (wrow == 0xffffffffu) continue;
                            const device uint8_t* w = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                                + uint64_t(wrow) * rb + uint64_t(sb) * uint64_t(sbb);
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
                            uint wrow = gemv_wrow(a, lr, sec);
                            if (wrow == 0xffffffffu) continue;
                            const device uint8_t* w = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                                + uint64_t(wrow) * rb + uint64_t(sb) * uint64_t(sbb);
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
                                const device float* xt = x + uint64_t(t) * uint64_t(a.x_stride) + elem_lo;
                                float4 x_lo[4], x_hi[4];
                                ld_f4_arr4_pair(xt, xt + 32u, x_aligned16, x_lo, x_hi);
                                float sum_lo = 0.0f, sum_hi = 0.0f, sx_lo = 0.0f, sx_hi = 0.0f;
                                for (uint u = 0u; u < 4u; ++u) {
                                    float4 xl = x_lo[u], xh = x_hi[u];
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
        }
    } else if (FC_TY == 14u) {
        uint nsb = a.cols >> 8;
        uint64_t rb = uint64_t(nsb) * 210u;
        if (FC_NT == 1u && nsb == 2u && FC_ROWS_PER_SG >= 2u) {
            uint half_w = lane >> 4;
            uint sb = (lane >> 3) & 1u;
            uint k = lane & 7u;
            uint n = k >> 2, qt = k & 3u;
            uint elem_base = sb * 256u + n * 128u + qt * 32u;
            float4 x0[4], x1[4];
            ld_f4_arr4_pair(x + elem_base, x + elem_base + 16u, x_aligned16, x0, x1);
            float sx0 = dot(x0[0] + x0[1] + x0[2] + x0[3], float4(1.0f));
            float sx1 = dot(x1[0] + x1[1] + x1[2] + x1[3], float4(1.0f));
            for (uint rr = half_w; rr < FC_ROWS_PER_SG; rr += 2u) {
                uint row = r0 + rr;
                if (row < tot_rows) {
                    bool sec = (row >= a.rows);
                    uint lr = sec ? (row - a.rows) : row;
                    uint wrow = gemv_wrow(a, lr, sec);
                    float v = 0.0f;
                    if (wrow != 0xffffffffu) {
                        const device uint8_t* w = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                            + uint64_t(wrow) * rb + uint64_t(sb) * 210u;
                        v = q6k_coal_step_m(w, k, x0, x1, sx0, sx1);
                    }
                    v += simd_shuffle_xor(v, 8u);
                    v += simd_shuffle_xor(v, 4u);
                    v += simd_shuffle_xor(v, 2u);
                    v += simd_shuffle_xor(v, 1u);
                    if ((lane & 15u) == 0u) {
                        float sc = sec ? a.sc2 : a.sc1;
                        device float* y = (device float*)(sec ? a.y2_ptr : a.y_ptr);
                        float val = v * sc;
                        if (!sec && a.silu_sc != 0.0f) val = silu_exact(val * a.silu_sc);
                        y[lr] = val;
                    }
                }
            }
            return;
        }
        if (FC_NT == 1u && nsb == 1u && FC_ROWS_PER_SG == 4u) {
            uint qw = lane >> 3;
            uint k = lane & 7u;
            uint n = k >> 2, qt = k & 3u;
            uint elem_base = n * 128u + qt * 32u;
            float4 x0[4], x1[4];
            ld_f4_arr4_pair(x + elem_base, x + elem_base + 16u, x_aligned16, x0, x1);
            float sx0 = dot(x0[0] + x0[1] + x0[2] + x0[3], float4(1.0f));
            float sx1 = dot(x1[0] + x1[1] + x1[2] + x1[3], float4(1.0f));
            uint row = r0 + qw;
            if (row < tot_rows) {
                bool sec = (row >= a.rows);
                uint lr = sec ? (row - a.rows) : row;
                uint wrow = gemv_wrow(a, lr, sec);
                float v = 0.0f;
                if (wrow != 0xffffffffu) {
                    const device uint8_t* w = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr) + uint64_t(wrow) * rb;
                    v = q6k_coal_step_m(w, k, x0, x1, sx0, sx1);
                }
                v += simd_shuffle_xor(v, 4u);
                v += simd_shuffle_xor(v, 2u);
                v += simd_shuffle_xor(v, 1u);
                if (k == 0u) {
                    float sc = sec ? a.sc2 : a.sc1;
                    device float* y = (device float*)(sec ? a.y2_ptr : a.y_ptr);
                    float val = v * sc;
                    if (!sec && a.silu_sc != 0.0f) val = silu_exact(val * a.silu_sc);
                    y[lr] = val;
                }
            }
            return;
        }
        uint sg_sb = lane >> 3, k = lane & 7u;
        uint n = k >> 2, qt = k & 3u;
        uint ns = 4u * (qt >> 1), hs = 2u * qt;
        if (FC_NT == 1u && x_aligned16 && a.ids_ptr == 0ul) {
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
                        if (row < tot_rows) {
                            bool sec = (row >= a.rows);
                            uint lr = sec ? (row - a.rows) : row;
                            const device uint8_t* w = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                                + uint64_t(lr) * rb + uint64_t(sb) * 210u;
                            acc[rr] += q6k_coal_step_m(w, k, x0, x1, sx0, sx1);
                        }
                    }
                }
            }
        } else {
        for (uint sb_base = 0u; sb_base < nsb; sb_base += 4u) {
            uint sb = sb_base + sg_sb;
            if (sb < nsb) {
                uint elem_base = sb * 256u + n * 128u + qt * 32u;
                if (FC_NT == 1u) {
                    float4 x0[4], x1[4];
                    ld_f4_arr4_pair(x + elem_base, x + elem_base + 16u, x_aligned16, x0, x1);
                    float sx0 = dot(x0[0] + x0[1] + x0[2] + x0[3], float4(1.0f));
                    float sx1 = dot(x1[0] + x1[1] + x1[2] + x1[3], float4(1.0f));
                    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                        uint row = r0 + rr;
                        if (row < tot_rows) {
                            bool sec = (row >= a.rows);
                            uint lr = sec ? (row - a.rows) : row;
                            uint wrow = gemv_wrow(a, lr, sec);
                            if (wrow == 0xffffffffu) continue;
                            const device uint8_t* w = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                                + uint64_t(wrow) * rb + uint64_t(sb) * 210u;
                            acc[rr] += q6k_coal_step_m(w, k, x0, x1, sx0, sx1);
                        }
                    }
                } else {
                    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                        uint row = r0 + rr;
                        if (row < tot_rows) {
                            bool sec = (row >= a.rows);
                            uint lr = sec ? (row - a.rows) : row;
                            uint wrow = gemv_wrow(a, lr, sec);
                            if (wrow == 0xffffffffu) continue;
                            const device uint8_t* b = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                                + uint64_t(wrow) * rb + uint64_t(sb) * 210u;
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
                                const device float* xt = x + uint64_t(t) * uint64_t(a.x_stride) + elem_base;
                                float4 x0[4], x1[4];
                                ld_f4_arr4_pair(xt, xt + 16u, x_aligned16, x0, x1);
                                float s = 0.0f;
                                for (uint u = 0u; u < 4u; ++u) s += dot(w0[u], x0[u]) + dot(w1[u], x1[u]);
                                acc[rr * FC_NT + t] += s;
                            }
                        }
                    }
                }
            }
        }
        }
    } else if (FC_TY == 8u) {
        // Q8_0 (34B / 32 elems): 2 lanes per 32-elem block (16 elems/lane via 2x packed_ushort4 64-bit loads).
        // Halves scale loads, cuts weight load instructions 4x, and covers 512 cols per simdgroup iteration.
        uint nblk = a.cols >> 5;
        uint64_t rb = uint64_t(nblk) * 34ul;
        if (FC_NT == 1u && nblk == 8u && FC_ROWS_PER_SG >= 2u) {
            // 256 cols = 8 blocks -> 16-lane half-warp covers all 8 blocks with zero idle lanes and zero loop.
            uint half_w = lane >> 4;
            uint bi = (lane >> 1) & 7u;
            uint hb = lane & 1u;
            float4 xv0, xv1, xv2, xv3;
            ld_f4x4(x + bi * 32u + hb * 16u, x_aligned16, xv0, xv1, xv2, xv3);
            for (uint rr = half_w; rr < FC_ROWS_PER_SG; rr += 2u) {
                uint row = r0 + rr;
                if (row < tot_rows) {
                    bool sec = (row >= a.rows);
                    uint lr = sec ? (row - a.rows) : row;
                    uint wrow = gemv_wrow(a, lr, sec);
                    float v = 0.0f;
                    if (wrow != 0xffffffffu) {
                        const device uint8_t* blk = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                            + uint64_t(wrow) * rb + uint64_t(bi) * 34ul;
                        float d = float(*((const device half*)blk));
                        uint2 q0 = ld8_a2(blk + 2u + hb * 16u);
                        uint2 q1 = ld8_a2(blk + 10u + hb * 16u);
                        v = d * (
                            dot(float4(as_type<char4>(q0.x)), xv0) +
                            dot(float4(as_type<char4>(q0.y)), xv1) +
                            dot(float4(as_type<char4>(q1.x)), xv2) +
                            dot(float4(as_type<char4>(q1.y)), xv3)
                        );
                    }
                    v += simd_shuffle_xor(v, 8u);
                    v += simd_shuffle_xor(v, 4u);
                    v += simd_shuffle_xor(v, 2u);
                    v += simd_shuffle_xor(v, 1u);
                    if ((lane & 15u) == 0u) {
                        float sc = sec ? a.sc2 : a.sc1;
                        device float* y = (device float*)(sec ? a.y2_ptr : a.y_ptr);
                        float val = v * sc;
                        if (!sec && a.silu_sc != 0.0f) val = silu_exact(val * a.silu_sc);
                        y[lr] = val;
                    }
                }
            }
            return;
        }
        uint blk_off = lane >> 1;
        uint hb = lane & 1u;
        const device uint8_t* w_rows[4];
        bool row_ok[4];
        for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
            uint row = r0 + rr;
            row_ok[rr] = (row < tot_rows);
            if (row_ok[rr]) {
                bool sec = (row >= a.rows);
                uint lr = sec ? (row - a.rows) : row;
                uint wrow = gemv_wrow(a, lr, sec);
                if (wrow == 0xffffffffu) {
                    row_ok[rr] = false;
                } else {
                    w_rows[rr] = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                        + uint64_t(wrow) * rb + uint64_t(blk_off) * 34ul;
                }
            }
        }
        uint q_off0 = 2u + hb * 16u;
        uint q_off1 = 10u + hb * 16u;
        if (FC_NT == 1u && x_aligned16) {
            for (uint b0 = 0u; b0 < nblk; b0 += 16u) {
                uint bi = b0 + blk_off;
                if (bi < nblk) {
                    const device float4* x4 = (const device float4*)(x + bi * 32u + hb * 16u);
                    float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3];
                    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                        if (row_ok[rr]) {
                            const device uint8_t* blk = w_rows[rr];
                            w_rows[rr] = blk + 16ul * 34ul;
                            float d = float(*((const device half*)blk));
                            uint2 q0 = ld8_a2(blk + q_off0);
                            uint2 q1 = ld8_a2(blk + q_off1);
                            acc[rr] += d * (
                                dot(float4(as_type<char4>(q0.x)), xv0) +
                                dot(float4(as_type<char4>(q0.y)), xv1) +
                                dot(float4(as_type<char4>(q1.x)), xv2) +
                                dot(float4(as_type<char4>(q1.y)), xv3)
                            );
                        }
                    }
                }
            }
        } else if (FC_NT == 1u) {
            for (uint b0 = 0u; b0 < nblk; b0 += 16u) {
                uint bi = b0 + blk_off;
                if (bi < nblk) {
                    float4 xv0, xv1, xv2, xv3;
                    ld_f4x4(x + bi * 32u + hb * 16u, false, xv0, xv1, xv2, xv3);
                    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                        if (row_ok[rr]) {
                            const device uint8_t* blk = w_rows[rr];
                            w_rows[rr] = blk + 16ul * 34ul;
                            float d = float(*((const device half*)blk));
                            uint2 q0 = ld8_a2(blk + q_off0);
                            uint2 q1 = ld8_a2(blk + q_off1);
                            acc[rr] += d * (
                                dot(float4(as_type<char4>(q0.x)), xv0) +
                                dot(float4(as_type<char4>(q0.y)), xv1) +
                                dot(float4(as_type<char4>(q1.x)), xv2) +
                                dot(float4(as_type<char4>(q1.y)), xv3)
                            );
                        }
                    }
                }
            }
        } else {
            for (uint b0 = 0u; b0 < nblk; b0 += 16u) {
                uint bi = b0 + blk_off;
                if (bi < nblk) {
                    uint elem_base = bi * 32u + hb * 16u;
                    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                        if (row_ok[rr]) {
                            const device uint8_t* blk = w_rows[rr];
                            w_rows[rr] = blk + 16ul * 34ul;
                            float d = float(*((const device half*)blk));
                            uint2 q0 = ld8_a2(blk + q_off0);
                            uint2 q1 = ld8_a2(blk + q_off1);
                            float4 c0 = float4(as_type<char4>(q0.x));
                            float4 c1 = float4(as_type<char4>(q0.y));
                            float4 c2 = float4(as_type<char4>(q1.x));
                            float4 c3 = float4(as_type<char4>(q1.y));
                            for (uint t = 0u; t < FC_NT; ++t) {
                                float4 xv0, xv1, xv2, xv3;
                                ld_f4x4(x + uint64_t(t) * uint64_t(a.x_stride) + elem_base, x_aligned16, xv0, xv1, xv2, xv3);
                                acc[rr * FC_NT + t] += d * (
                                    dot(c0, xv0) +
                                    dot(c1, xv1) +
                                    dot(c2, xv2) +
                                    dot(c3, xv3)
                                );
                            }
                        }
                    }
                }
            }
        }
    } else if (FC_TY == 2u) {
        // Q4_0 (2, 18B): 4 lanes cover one 32-elem block -> 8 blocks per simdgroup.
        constexpr uint bb = 18u;
        uint nblk = a.cols >> 5;
        uint64_t rb = uint64_t(nblk) * uint64_t(bb);
        uint blk_off = lane >> 2;
        uint j = lane & 3u;
        if (FC_NT == 1u && x_aligned16 && a.ids_ptr == 0ul) {
            for (uint b0 = 0u; b0 < nblk; b0 += 8u) {
                uint bi = b0 + blk_off;
                if (bi < nblk) {
                    uint elem_base = bi * 32u + j * 8u;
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
                            uint sh = (j >= 2u) ? 4u : 0u;
                            uint2 q = ld8_a2(blk + 2u + (j & 1u) * 8u);
                            char4 c0 = as_type<char4>(vsub4((q.x >> sh) & 0x0F0F0F0Fu, 0x08080808u));
                            char4 c1 = as_type<char4>(vsub4((q.y >> sh) & 0x0F0F0F0Fu, 0x08080808u));
                            acc[rr] += d * (dot(float4(c0), xv0) + dot(float4(c1), xv1));
                        }
                    }
                }
            }
        } else {
            for (uint b0 = 0u; b0 < nblk; b0 += 8u) {
                uint bi = b0 + blk_off;
                if (bi < nblk) {
                    uint elem_base = bi * 32u + j * 8u;
                    if (FC_NT == 1u) {
                        float4 xv0, xv1;
                        ld_f4x2(x + elem_base, x_aligned16, xv0, xv1);
                        for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                            uint row = r0 + rr;
                            if (row < tot_rows) {
                                bool sec = (row >= a.rows);
                                uint lr = sec ? (row - a.rows) : row;
                                uint wrow = gemv_wrow(a, lr, sec);
                                if (wrow == 0xffffffffu) continue;
                                const device uint8_t* blk = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                                    + uint64_t(wrow) * rb + uint64_t(bi) * uint64_t(bb);
                                float d = float(*((const device half*)blk));
                                uint sh = (j >= 2u) ? 4u : 0u;
                                uint2 q = ld8_a2(blk + 2u + (j & 1u) * 8u);
                                char4 c0 = as_type<char4>(vsub4((q.x >> sh) & 0x0F0F0F0Fu, 0x08080808u));
                                char4 c1 = as_type<char4>(vsub4((q.y >> sh) & 0x0F0F0F0Fu, 0x08080808u));
                                acc[rr] += d * (dot(float4(c0), xv0) + dot(float4(c1), xv1));
                            }
                        }
                    } else {
                        for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                            uint row = r0 + rr;
                            if (row < tot_rows) {
                                bool sec = (row >= a.rows);
                                uint lr = sec ? (row - a.rows) : row;
                                uint wrow = gemv_wrow(a, lr, sec);
                                if (wrow == 0xffffffffu) continue;
                                const device uint8_t* blk = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                                    + uint64_t(wrow) * rb + uint64_t(bi) * uint64_t(bb);
                                float d = float(*((const device half*)blk));
                                uint sh = (j >= 2u) ? 4u : 0u;
                                uint2 q = ld8_a2(blk + 2u + (j & 1u) * 8u);
                                float4 c0 = float4(as_type<char4>(vsub4((q.x >> sh) & 0x0F0F0F0Fu, 0x08080808u)));
                                float4 c1 = float4(as_type<char4>(vsub4((q.y >> sh) & 0x0F0F0F0Fu, 0x08080808u)));
                                for (uint t = 0u; t < FC_NT; ++t) {
                                    float4 xv0, xv1;
                                    ld_f4x2(x + uint64_t(t) * uint64_t(a.x_stride) + elem_base, x_aligned16, xv0, xv1);
                                    acc[rr * FC_NT + t] += d * (dot(c0, xv0) + dot(c1, xv1));
                                }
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
                ld_f4x2(x + uint64_t(t) * uint64_t(a.x_stride) + col, x_aligned16, xv0[t], xv1[t]);
            }
            for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                uint row = r0 + rr;
                if (row < tot_rows) {
                    bool sec = (row >= a.rows);
                    uint lr = sec ? (row - a.rows) : row;
                    uint wrow = gemv_wrow(a, lr, sec);
                    if (wrow == 0xffffffffu) continue;
                    const device uint8_t* blk = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                        + uint64_t(wrow) * rb + uint64_t(s) * sbb;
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
                ld_f4x2(x + uint64_t(t) * uint64_t(a.x_stride) + col, x_aligned16, xv0[t], xv1[t]);
            }
            for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                uint row = r0 + rr;
                if (row < tot_rows) {
                    bool sec = (row >= a.rows);
                    uint lr = sec ? (row - a.rows) : row;
                    uint wrow = gemv_wrow(a, lr, sec);
                    if (wrow == 0xffffffffu) continue;
                    const device uint8_t* blk = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr)
                        + uint64_t(wrow) * rb + uint64_t(nsb) * sbb;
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
                if (lane == 0u) {
                    float val = sum * sc;
                    if (!sec && a.silu_sc != 0.0f) val = silu_exact(val * a.silu_sc);
                    y[uint64_t(t) * uint64_t(ys) + lr] = val;
                }
            }
        }
    }
}

// Multi-simdgroup split-K GEMV (1 threadgroup = 4 simdgroups = 128 lanes per output row)
// for small-row, wide-col projections (e.g. hc_down 260x8192) where 1 row/TG saturates all GPU cores.
kernel void gemv_q_f32_sk(
    constant GemvArgs& a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tot_rows = a.rows + a.rows2;
    if (tgid >= tot_rows) return;
    bool sec = (tgid >= a.rows);
    uint lr = sec ? (tgid - a.rows) : tgid;
    const device float* x = (const device float*)a.x_ptr;
    const bool x_aligned16 = ((ulong(x) & 15ul) == 0ul);
    const device uint8_t* w_base = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr);

    float acc = 0.0f;
    if (FC_TY == 8u) {
        uint nblk = a.cols >> 5;
        uint64_t rb = uint64_t(nblk) * 34ul;
        const device uint8_t* w_row = w_base + uint64_t(lr) * rb;
        uint tid = (simd_id << 5) | lane;
        uint blk_off = tid >> 1;
        uint hb = tid & 1u;
        for (uint b0 = 0u; b0 < nblk; b0 += 64u) {
            uint bi = b0 + blk_off;
            if (bi < nblk) {
                float4 xv0, xv1, xv2, xv3;
                ld_f4x4(x + bi * 32u + hb * 16u, x_aligned16, xv0, xv1, xv2, xv3);
                const device uint8_t* blk = w_row + uint64_t(bi) * 34ul;
                float d = float(*((const device half*)blk));
                uint2 q0 = ld8_a2(blk + 2u + hb * 16u);
                uint2 q1 = ld8_a2(blk + 10u + hb * 16u);
                acc += d * (
                    dot(float4(as_type<char4>(q0.x)), xv0) +
                    dot(float4(as_type<char4>(q0.y)), xv1) +
                    dot(float4(as_type<char4>(q1.x)), xv2) +
                    dot(float4(as_type<char4>(q1.y)), xv3)
                );
            }
        }
    } else if (FC_TY == 12u || FC_TY == 13u) {
        uint sbb = (FC_TY == 12u) ? 144u : 176u;
        uint nsb = a.cols >> 8;
        uint64_t rb = uint64_t(nsb) * uint64_t(sbb);
        const device uint8_t* w_row = w_base + uint64_t(lr) * rb;
        uint tid = (simd_id << 5) | lane;
        uint sg_sb = tid >> 3, k = tid & 7u;
        uint chunk = k >> 1, half_c = k & 1u;
        for (uint sb_base = 0u; sb_base < nsb; sb_base += 16u) {
            uint sb = sb_base + sg_sb;
            if (sb < nsb) {
                uint elem_lo = sb * 256u + chunk * 64u + half_c * 16u;
                float4 x_lo[4], x_hi[4];
                ld_f4_arr4_pair(x + elem_lo, x + elem_lo + 32u, x_aligned16, x_lo, x_hi);
                float sx_lo = dot(x_lo[0] + x_lo[1] + x_lo[2] + x_lo[3], float4(1.0f));
                float sx_hi = dot(x_hi[0] + x_hi[1] + x_hi[2] + x_hi[3], float4(1.0f));
                const device uint8_t* w = w_row + uint64_t(sb) * uint64_t(sbb);
                acc += (FC_TY == 12u)
                    ? q4k_coal_step_m(w, k, x_lo, x_hi, sx_lo, sx_hi)
                    : q5k_coal_step_m(w, k, x_lo, x_hi, sx_lo, sx_hi);
            }
        }
    } else if (FC_TY == 14u) {
        uint nsb = a.cols >> 8;
        uint64_t rb = uint64_t(nsb) * 210ul;
        const device uint8_t* w_row = w_base + uint64_t(lr) * rb;
        uint tid = (simd_id << 5) | lane;
        uint sg_sb = tid >> 3, k = tid & 7u;
        uint n = k >> 2, qt = k & 3u;
        for (uint sb_base = 0u; sb_base < nsb; sb_base += 16u) {
            uint sb = sb_base + sg_sb;
            if (sb < nsb) {
                uint elem_base = sb * 256u + n * 128u + qt * 32u;
                float4 x0[4], x1[4];
                ld_f4_arr4_pair(x + elem_base, x + elem_base + 16u, x_aligned16, x0, x1);
                float sx0 = dot(x0[0] + x0[1] + x0[2] + x0[3], float4(1.0f));
                float sx1 = dot(x1[0] + x1[1] + x1[2] + x1[3], float4(1.0f));
                acc += q6k_coal_step_m(w_row + uint64_t(sb) * 210ul, k, x0, x1, sx0, sx1);
            }
        }
    } else if (FC_TY == 0u || FC_TY == 1u || FC_TY == 30u) {
        uint tid = (simd_id << 5) | lane;
        uint n4 = a.cols >> 2;
        if (FC_TY == 0u) {
            const device float* wf = (const device float*)w_base + uint64_t(lr) * uint64_t(n4 * 4u);
            const bool w_aligned16 = ((ulong(wf) & 15ul) == 0ul);
            for (uint c4 = tid; c4 < n4; c4 += 128u) {
                acc += dot(ld_f4(wf + c4 * 4u, w_aligned16), ld_f4(x + c4 * 4u, x_aligned16));
            }
        } else if (FC_TY == 1u) {
            const device half4* w4 = (const device half4*)w_base + uint64_t(lr) * uint64_t(n4);
            for (uint c4 = tid; c4 < n4; c4 += 128u) acc += dot(float4(w4[c4]), ld_f4(x + c4 * 4u, x_aligned16));
        } else {
            const device ushort4* w4 = (const device ushort4*)w_base + uint64_t(lr) * uint64_t(n4);
            for (uint c4 = tid; c4 < n4; c4 += 128u) {
                ushort4 bf = w4[c4];
                float4 wv = float4(
                    as_type<float>(uint(bf.x) << 16),
                    as_type<float>(uint(bf.y) << 16),
                    as_type<float>(uint(bf.z) << 16),
                    as_type<float>(uint(bf.w) << 16)
                );
                acc += dot(wv, ld_f4(x + c4 * 4u, x_aligned16));
            }
        }
    }

    threadgroup float sm[4];
    float sg_sum = simd_sum(acc);
    if (lane == 0u) sm[simd_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u && lane == 0u) {
        float sum = sm[0] + sm[1] + sm[2] + sm[3];
        float sc = sec ? a.sc2 : a.sc1;
        device float* y = (device float*)(sec ? a.y2_ptr : a.y_ptr);
        float val = sum * sc;
        if (!sec && a.silu_sc != 0.0f) val = silu_exact(val * a.silu_sc);
        y[lr] = val;
    }
}

// Single-warp-per-row GEMV (threads = 32, zero threadgroup memory, zero barriers) for medium-small row counts
// (128 <= tot_rows <= 512, cols >= 2048) such as hc_down (260x8192) and router (257x2048).
kernel void gemv_q_f32_w1(
    constant GemvArgs& a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tot_rows = a.rows + a.rows2;
    if (tgid >= tot_rows) return;
    bool sec = (tgid >= a.rows);
    uint lr = sec ? (tgid - a.rows) : tgid;
    const device float* x = (const device float*)a.x_ptr;
    const bool x_aligned16 = ((ulong(x) & 15ul) == 0ul);
    const device uint8_t* w_base = (const device uint8_t*)(sec ? a.w2_ptr : a.w_ptr);

    float acc = 0.0f;
    if (FC_TY == 8u) {
        uint nblk = a.cols >> 5;
        uint64_t rb = uint64_t(nblk) * 34ul;
        const device uint8_t* w_row = w_base + uint64_t(lr) * rb;
        uint blk_off = lane >> 1;
        uint hb = lane & 1u;
        for (uint b0 = 0u; b0 < nblk; b0 += 16u) {
            uint bi = b0 + blk_off;
            if (bi < nblk) {
                float4 xv0, xv1, xv2, xv3;
                ld_f4x4(x + bi * 32u + hb * 16u, x_aligned16, xv0, xv1, xv2, xv3);
                const device uint8_t* blk = w_row + uint64_t(bi) * 34ul;
                float d = float(*((const device half*)blk));
                uint2 q0 = ld8_a2(blk + 2u + hb * 16u);
                uint2 q1 = ld8_a2(blk + 10u + hb * 16u);
                acc += d * (
                    dot(float4(as_type<char4>(q0.x)), xv0) +
                    dot(float4(as_type<char4>(q0.y)), xv1) +
                    dot(float4(as_type<char4>(q1.x)), xv2) +
                    dot(float4(as_type<char4>(q1.y)), xv3)
                );
            }
        }
    } else if (FC_TY == 12u || FC_TY == 13u) {
        uint sbb = (FC_TY == 12u) ? 144u : 176u;
        uint nsb = a.cols >> 8;
        uint64_t rb = uint64_t(nsb) * uint64_t(sbb);
        const device uint8_t* w_row = w_base + uint64_t(lr) * rb;
        uint sg_sb = lane >> 3, k = lane & 7u;
        uint chunk = k >> 1, half_c = k & 1u;
        for (uint sb_base = 0u; sb_base < nsb; sb_base += 4u) {
            uint sb = sb_base + sg_sb;
            if (sb < nsb) {
                uint elem_lo = sb * 256u + chunk * 64u + half_c * 16u;
                float4 x_lo[4], x_hi[4];
                ld_f4_arr4_pair(x + elem_lo, x + elem_lo + 32u, x_aligned16, x_lo, x_hi);
                float sx_lo = dot(x_lo[0] + x_lo[1] + x_lo[2] + x_lo[3], float4(1.0f));
                float sx_hi = dot(x_hi[0] + x_hi[1] + x_hi[2] + x_hi[3], float4(1.0f));
                const device uint8_t* w = w_row + uint64_t(sb) * uint64_t(sbb);
                acc += (FC_TY == 12u)
                    ? q4k_coal_step_m(w, k, x_lo, x_hi, sx_lo, sx_hi)
                    : q5k_coal_step_m(w, k, x_lo, x_hi, sx_lo, sx_hi);
            }
        }
    } else if (FC_TY == 14u) {
        uint nsb = a.cols >> 8;
        uint64_t rb = uint64_t(nsb) * 210ul;
        const device uint8_t* w_row = w_base + uint64_t(lr) * rb;
        uint sg_sb = lane >> 3, k = lane & 7u;
        uint n = k >> 2, qt = k & 3u;
        for (uint sb_base = 0u; sb_base < nsb; sb_base += 4u) {
            uint sb = sb_base + sg_sb;
            if (sb < nsb) {
                uint elem_base = sb * 256u + n * 128u + qt * 32u;
                float4 x0[4], x1[4];
                ld_f4_arr4_pair(x + elem_base, x + elem_base + 16u, x_aligned16, x0, x1);
                float sx0 = dot(x0[0] + x0[1] + x0[2] + x0[3], float4(1.0f));
                float sx1 = dot(x1[0] + x1[1] + x1[2] + x1[3], float4(1.0f));
                acc += q6k_coal_step_m(w_row + uint64_t(sb) * 210ul, k, x0, x1, sx0, sx1);
            }
        }
    } else if (FC_TY == 0u || FC_TY == 1u || FC_TY == 30u) {
        uint n4 = a.cols >> 2;
        if (FC_TY == 0u) {
            const device float* wf = (const device float*)w_base + uint64_t(lr) * uint64_t(n4 * 4u);
            const bool w_aligned16 = ((ulong(wf) & 15ul) == 0ul);
            for (uint c4 = lane; c4 < n4; c4 += 32u) {
                acc += dot(ld_f4(wf + c4 * 4u, w_aligned16), ld_f4(x + c4 * 4u, x_aligned16));
            }
        } else if (FC_TY == 1u) {
            const device half4* w4 = (const device half4*)w_base + uint64_t(lr) * uint64_t(n4);
            for (uint c4 = lane; c4 < n4; c4 += 32u) acc += dot(float4(w4[c4]), ld_f4(x + c4 * 4u, x_aligned16));
        } else {
            const device ushort4* w4 = (const device ushort4*)w_base + uint64_t(lr) * uint64_t(n4);
            for (uint c4 = lane; c4 < n4; c4 += 32u) {
                ushort4 bf = w4[c4];
                float4 wv = float4(
                    as_type<float>(uint(bf.x) << 16),
                    as_type<float>(uint(bf.y) << 16),
                    as_type<float>(uint(bf.z) << 16),
                    as_type<float>(uint(bf.w) << 16)
                );
                acc += dot(wv, ld_f4(x + c4 * 4u, x_aligned16));
            }
        }
    }

    float sum = simd_sum(acc);
    if (lane == 0u) {
        float sc = sec ? a.sc2 : a.sc1;
        device float* y = (device float*)(sec ? a.y2_ptr : a.y_ptr);
        float val = sum * sc;
        if (!sec && a.silu_sc != 0.0f) val = silu_exact(val * a.silu_sc);
        y[lr] = val;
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

    if (a.xg == 0u) return;
    uint tok = slot / a.xg;
    const device float* x = (const device float*)a.x_ptr + uint64_t(tok) * uint64_t(a.x_stride);
    const bool x_aligned16 = ((ulong(x) & 15ul) == 0ul);
    uint64_t y_base_u = a.y_ptr + uint64_t(slot) * uint64_t(a.rows) * 4ul;
    if (tgid.z != 0u) y_base_u = uint64_t(int64_t(y_base_u) + a.y2_off);
    device float* y = (device float*)y_base_u;

    uint n_vec8 = a.cols / 8u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = lane; s < n_vec8; s += 32u) {
        uint col = s * 8u;
        float4 xv0, xv1;
        ld_f4x2(x + col, x_aligned16, xv0, xv1);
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

    if (a.xg == 0u) return;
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

    if (a.xg == 0u) return;
    uint tok = slot / a.xg;
    const device float* x = (const device float*)a.x_ptr + uint64_t(tok) * uint64_t(a.x_stride);
    const bool x_aligned16 = ((ulong(x) & 15ul) == 0ul);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (FC_TY == 12u || FC_TY == 13u) {
        uint sbb = (FC_TY == 12u) ? 144u : 176u;
        uint nsb = a.cols >> 8;
        uint64_t rb = uint64_t(nsb) * uint64_t(sbb);
        if (nsb == 2u && FC_ROWS_PER_SG >= 2u) {
            uint half_w = lane >> 4;
            uint sb = (lane >> 3) & 1u;
            uint k = lane & 7u;
            uint chunk = k >> 1, half_c = k & 1u;
            uint elem_lo = sb * 256u + chunk * 64u + half_c * 16u;
            float4 x_lo[4], x_hi[4];
            ld_f4_arr4_pair(x + elem_lo, x + elem_lo + 32u, x_aligned16, x_lo, x_hi);
            float sx_lo = dot(x_lo[0] + x_lo[1] + x_lo[2] + x_lo[3], float4(1.0f));
            float sx_hi = dot(x_hi[0] + x_hi[1] + x_hi[2] + x_hi[3], float4(1.0f));
            uint64_t y_base_u = a.y_ptr + uint64_t(slot) * uint64_t(a.rows) * 4ul;
            if (tgid.z != 0u) y_base_u = uint64_t(int64_t(y_base_u) + a.y2_off);
            device float* y = (device float*)y_base_u;
            for (uint rr = half_w; rr < FC_ROWS_PER_SG; rr += 2u) {
                uint row = r0 + rr;
                if (row < a.rows) {
                    const device uint8_t* w = w_base + uint64_t(row) * rb + uint64_t(sb) * uint64_t(sbb);
                    float v = (FC_TY == 12u)
                        ? q4k_coal_step_m(w, k, x_lo, x_hi, sx_lo, sx_hi)
                        : q5k_coal_step_m(w, k, x_lo, x_hi, sx_lo, sx_hi);
                    v += simd_shuffle_xor(v, 8u);
                    v += simd_shuffle_xor(v, 4u);
                    v += simd_shuffle_xor(v, 2u);
                    v += simd_shuffle_xor(v, 1u);
                    if ((lane & 15u) == 0u) y[row] = v;
                }
            }
            return;
        }
        uint sg_sb = lane >> 3, k = lane & 7u;
        uint chunk = k >> 1, half_c = k & 1u;
        for (uint sb_base = 0u; sb_base < nsb; sb_base += 4u) {
            uint sb = sb_base + sg_sb;
            if (sb < nsb) {
                uint elem_lo = sb * 256u + chunk * 64u + half_c * 16u;
                float4 x_lo[4], x_hi[4];
                ld_f4_arr4_pair(x + elem_lo, x + elem_lo + 32u, x_aligned16, x_lo, x_hi);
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
        if (nsb == 2u && FC_ROWS_PER_SG >= 2u) {
            uint half_w = lane >> 4;
            uint sb = (lane >> 3) & 1u;
            uint k = lane & 7u;
            uint n = k >> 2, qt = k & 3u;
            uint elem_base = sb * 256u + n * 128u + qt * 32u;
            float4 x0[4], x1[4];
            ld_f4_arr4_pair(x + elem_base, x + elem_base + 16u, x_aligned16, x0, x1);
            float sx0 = dot(x0[0] + x0[1] + x0[2] + x0[3], float4(1.0f));
            float sx1 = dot(x1[0] + x1[1] + x1[2] + x1[3], float4(1.0f));
            uint64_t y_base_u = a.y_ptr + uint64_t(slot) * uint64_t(a.rows) * 4ul;
            if (tgid.z != 0u) y_base_u = uint64_t(int64_t(y_base_u) + a.y2_off);
            device float* y = (device float*)y_base_u;
            for (uint rr = half_w; rr < FC_ROWS_PER_SG; rr += 2u) {
                uint row = r0 + rr;
                if (row < a.rows) {
                    const device uint8_t* w = w_base + uint64_t(row) * rb + uint64_t(sb) * 210u;
                    float v = q6k_coal_step_m(w, k, x0, x1, sx0, sx1);
                    v += simd_shuffle_xor(v, 8u);
                    v += simd_shuffle_xor(v, 4u);
                    v += simd_shuffle_xor(v, 2u);
                    v += simd_shuffle_xor(v, 1u);
                    if ((lane & 15u) == 0u) y[row] = v;
                }
            }
            return;
        }
        uint sg_sb = lane >> 3, k = lane & 7u;
        uint n = k >> 2, qt = k & 3u;
        for (uint sb_base = 0u; sb_base < nsb; sb_base += 4u) {
            uint sb = sb_base + sg_sb;
            if (sb < nsb) {
                uint elem_base = sb * 256u + n * 128u + qt * 32u;
                float4 x0[4], x1[4];
                ld_f4_arr4_pair(x + elem_base, x + elem_base + 16u, x_aligned16, x0, x1);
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
                float4 xv0, xv1;
                ld_f4x2(x + elem_base, x_aligned16, xv0, xv1);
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
            float4 xv0, xv1;
            ld_f4x2(x + col, x_aligned16, xv0, xv1);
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
            float4 xv0, xv1;
            ld_f4x2(x + col, x_aligned16, xv0, xv1);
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

// Fused MoE down projection + weighted combine (+ shared expert add) for fully resident layers (mb == 0, t == 1).
struct MoeDownCombineArgs {
    uint64_t w_ptr;
    uint64_t w_stride;
    uint64_t slots_ptr;
    uint64_t h_ptr;
    uint64_t wh_ptr;
    uint64_t x_ptr;
    uint64_t sh_ptr;
    uint64_t sg_ptr;
    uint32_t rows;
    uint32_t cols;
    uint32_t k;
    uint32_t _pad;
};

kernel void moe_down_combine_f32(
    constant MoeDownCombineArgs& a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]])
{
    uint r0 = (tgid * simds_per_tg + simd_id) * FC_ROWS_PER_SG;
    if (r0 >= a.rows) return;

    const device int* slots = (const device int*)a.slots_ptr;
    const device float* h_all = (const device float*)a.h_ptr;
    const device float* wh = (const device float*)a.wh_ptr;
    device float* x_out = (device float*)a.x_ptr;
    const device float* sh = (const device float*)a.sh_ptr;
    const device float* sg = (const device float*)a.sg_ptr;

    if ((FC_TY == 12u || FC_TY == 13u || FC_TY == 14u) && (a.cols >> 8) == 2u && FC_ROWS_PER_SG >= 2u) {
        uint sbb = (FC_TY == 12u) ? 144u : ((FC_TY == 13u) ? 176u : 210u);
        uint64_t rb = 2ul * uint64_t(sbb);
        uint half_w = lane >> 4;
        uint sb = (lane >> 3) & 1u;
        uint k_sub = lane & 7u;
        float acc[2] = {0.0f, 0.0f};
        for (uint j = 0u; j < a.k; ++j) {
            int e = slots[j];
            float wj = wh[j];
            if (e < 0 || wj == 0.0f) continue;
            const device uint8_t* w_base = (const device uint8_t*)(a.w_ptr + uint64_t(e) * a.w_stride);
            const device float* hj = h_all + uint64_t(j) * uint64_t(a.cols);
            const bool h_aligned16 = ((ulong(hj) & 15ul) == 0ul);
            if (FC_TY == 12u || FC_TY == 13u) {
                uint chunk = k_sub >> 1, half_c = k_sub & 1u;
                uint elem_lo = sb * 256u + chunk * 64u + half_c * 16u;
                float4 x_lo[4], x_hi[4];
                ld_f4_arr4_pair(hj + elem_lo, hj + elem_lo + 32u, h_aligned16, x_lo, x_hi);
                float sx_lo = dot(x_lo[0] + x_lo[1] + x_lo[2] + x_lo[3], float4(1.0f));
                float sx_hi = dot(x_hi[0] + x_hi[1] + x_hi[2] + x_hi[3], float4(1.0f));
                for (uint u = 0u; u < FC_ROWS_PER_SG / 2u; ++u) {
                    uint row = r0 + half_w + 2u * u;
                    if (row < a.rows) {
                        const device uint8_t* w = w_base + uint64_t(row) * rb + uint64_t(sb) * uint64_t(sbb);
                        float v = (FC_TY == 12u)
                            ? q4k_coal_step_m(w, k_sub, x_lo, x_hi, sx_lo, sx_hi)
                            : q5k_coal_step_m(w, k_sub, x_lo, x_hi, sx_lo, sx_hi);
                        acc[u] = fma(wj, v, acc[u]);
                    }
                }
            } else {
                uint n = k_sub >> 2, qt = k_sub & 3u;
                uint elem_base = sb * 256u + n * 128u + qt * 32u;
                float4 x0[4], x1[4];
                ld_f4_arr4_pair(hj + elem_base, hj + elem_base + 16u, h_aligned16, x0, x1);
                float sx0 = dot(x0[0] + x0[1] + x0[2] + x0[3], float4(1.0f));
                float sx1 = dot(x1[0] + x1[1] + x1[2] + x1[3], float4(1.0f));
                for (uint u = 0u; u < FC_ROWS_PER_SG / 2u; ++u) {
                    uint row = r0 + half_w + 2u * u;
                    if (row < a.rows) {
                        const device uint8_t* w = w_base + uint64_t(row) * rb + uint64_t(sb) * 210u;
                        acc[u] = fma(wj, q6k_coal_step_m(w, k_sub, x0, x1, sx0, sx1), acc[u]);
                    }
                }
            }
        }
        float sg_val = (a.sh_ptr != 0ul && a.sg_ptr != 0ul) ? sigmoid(sg[0]) : 1.0f;
        for (uint u = 0u; u < FC_ROWS_PER_SG / 2u; ++u) {
            uint row = r0 + half_w + 2u * u;
            if (row < a.rows) {
                float y = acc[u];
                y += simd_shuffle_xor(y, 8u);
                y += simd_shuffle_xor(y, 4u);
                y += simd_shuffle_xor(y, 2u);
                y += simd_shuffle_xor(y, 1u);
                if ((lane & 15u) == 0u) {
                    if (a.sh_ptr != 0ul) y = (a.sg_ptr != 0ul) ? fma(sg_val, sh[row], y) : (y + sh[row]);
                    x_out[row] += y;
                }
            }
        }
        return;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint nsb = a.cols >> 8;
    if (FC_TY == 12u || FC_TY == 13u) {
        uint sbb = (FC_TY == 12u) ? 144u : 176u;
        uint64_t rb = uint64_t(nsb) * uint64_t(sbb);
        uint sg_sb = lane >> 3, k_sub = lane & 7u;
        uint chunk = k_sub >> 1, half_c = k_sub & 1u;
        for (uint j = 0u; j < a.k; ++j) {
            int e = slots[j];
            float wj = wh[j];
            if (e < 0 || wj == 0.0f) continue;
            const device uint8_t* w_base = (const device uint8_t*)(a.w_ptr + uint64_t(e) * a.w_stride);
            const device float* hj = h_all + uint64_t(j) * uint64_t(a.cols);
            const bool h_aligned16 = ((ulong(hj) & 15ul) == 0ul);
            for (uint sb_base = 0u; sb_base < nsb; sb_base += 4u) {
                uint sb = sb_base + sg_sb;
                if (sb < nsb) {
                    uint elem_lo = sb * 256u + chunk * 64u + half_c * 16u;
                    float4 x_lo[4], x_hi[4];
                    ld_f4_arr4_pair(hj + elem_lo, hj + elem_lo + 32u, h_aligned16, x_lo, x_hi);
                    float sx_lo = dot(x_lo[0] + x_lo[1] + x_lo[2] + x_lo[3], float4(1.0f));
                    float sx_hi = dot(x_hi[0] + x_hi[1] + x_hi[2] + x_hi[3], float4(1.0f));
                    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                        uint row = r0 + rr;
                        if (row < a.rows) {
                            const device uint8_t* w = w_base + uint64_t(row) * rb + uint64_t(sb) * uint64_t(sbb);
                            float v = (FC_TY == 12u)
                                ? q4k_coal_step_m(w, k_sub, x_lo, x_hi, sx_lo, sx_hi)
                                : q5k_coal_step_m(w, k_sub, x_lo, x_hi, sx_lo, sx_hi);
                            acc[rr] = fma(wj, v, acc[rr]);
                        }
                    }
                }
            }
        }
    } else if (FC_TY == 14u) {
        uint64_t rb = uint64_t(nsb) * 210u;
        uint sg_sb = lane >> 3, k_sub = lane & 7u;
        uint n = k_sub >> 2, qt = k_sub & 3u;
        for (uint j = 0u; j < a.k; ++j) {
            int e = slots[j];
            float wj = wh[j];
            if (e < 0 || wj == 0.0f) continue;
            const device uint8_t* w_base = (const device uint8_t*)(a.w_ptr + uint64_t(e) * a.w_stride);
            const device float* hj = h_all + uint64_t(j) * uint64_t(a.cols);
            const bool h_aligned16 = ((ulong(hj) & 15ul) == 0ul);
            for (uint sb_base = 0u; sb_base < nsb; sb_base += 4u) {
                uint sb = sb_base + sg_sb;
                if (sb < nsb) {
                    uint elem_base = sb * 256u + n * 128u + qt * 32u;
                    float4 x0[4], x1[4];
                    ld_f4_arr4_pair(hj + elem_base, hj + elem_base + 16u, h_aligned16, x0, x1);
                    float sx0 = dot(x0[0] + x0[1] + x0[2] + x0[3], float4(1.0f));
                    float sx1 = dot(x1[0] + x1[1] + x1[2] + x1[3], float4(1.0f));
                    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                        uint row = r0 + rr;
                        if (row < a.rows) {
                            const device uint8_t* w = w_base + uint64_t(row) * rb + uint64_t(sb) * 210u;
                            acc[rr] = fma(wj, q6k_coal_step_m(w, k_sub, x0, x1, sx0, sx1), acc[rr]);
                        }
                    }
                }
            }
        }
    } else {
        uint bb = (FC_TY == 8u) ? 34u : 18u;
        uint nblk = a.cols >> 5;
        uint64_t rb = uint64_t(nblk) * uint64_t(bb);
        uint blk_off = lane >> 2, j_sub = lane & 3u;
        for (uint j = 0u; j < a.k; ++j) {
            int e = slots[j];
            float wj = wh[j];
            if (e < 0 || wj == 0.0f) continue;
            const device uint8_t* w_base = (const device uint8_t*)(a.w_ptr + uint64_t(e) * a.w_stride);
            const device float* hj = h_all + uint64_t(j) * uint64_t(a.cols);
            const bool h_aligned16 = ((ulong(hj) & 15ul) == 0ul);
            for (uint b0 = 0u; b0 < nblk; b0 += 8u) {
                uint bi = b0 + blk_off;
                if (bi < nblk) {
                    float4 xv0, xv1;
                    ld_f4x2(hj + bi * 32u + j_sub * 8u, h_aligned16, xv0, xv1);
                    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                        uint row = r0 + rr;
                        if (row < a.rows) {
                            const device uint8_t* blk = w_base + uint64_t(row) * rb + uint64_t(bi) * uint64_t(bb);
                            float d = float(*((const device half*)blk));
                            float v;
                            if (FC_TY == 8u) {
                                uint2 q = ld8_u8(blk, 2u + j_sub * 8u, 8u);
                                v = d * (dot(float4(as_type<char4>(q.x)), xv0) + dot(float4(as_type<char4>(q.y)), xv1));
                            } else {
                                uint sh_b = (j_sub >= 2u) ? 4u : 0u;
                                uint2 q = ld8_u8(blk, 2u + (j_sub & 1u) * 8u, 2u);
                                char4 c0 = as_type<char4>(vsub4((q.x >> sh_b) & 0x0F0F0F0Fu, 0x08080808u));
                                char4 c1 = as_type<char4>(vsub4((q.y >> sh_b) & 0x0F0F0F0Fu, 0x08080808u));
                                v = d * (dot(float4(c0), xv0) + dot(float4(c1), xv1));
                            }
                            acc[rr] = fma(wj, v, acc[rr]);
                        }
                    }
                }
            }
        }
    }
    float sg_val = (a.sh_ptr != 0ul && a.sg_ptr != 0ul) ? sigmoid(sg[0]) : 1.0f;
    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
        uint row = r0 + rr;
        if (row < a.rows) {
            float y = simd_sum(acc[rr]);
            if (lane == 0u) {
                if (a.sh_ptr != 0ul) y = (a.sg_ptr != 0ul) ? fma(sg_val, sh[row], y) : (y + sh[row]);
                x_out[row] += y;
            }
        }
    }
}

// Fused MoE gate + up GEMV + SwiGLU (silu(gate) * up -> ge) reusing input x once across both gate and up rows.
struct MoeGateUpSwigluArgs {
    uint64_t wg_ptr;
    uint64_t wu_ptr;
    uint64_t w_stride;
    uint64_t ids_ptr;
    uint64_t x_ptr;
    uint64_t ge_ptr;
    uint32_t x_stride;
    uint32_t rows;
    uint32_t cols;
    uint32_t xg;
};

kernel void moe_gate_up_swiglu_f32(
    constant MoeGateUpSwigluArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]]
) {
    uint slot = tgid.y;
    int e = ((const device int*)a.ids_ptr)[slot];
    if (e < 0) return;

    uint r0 = (tgid.x * simds_per_tg + simd_id) * FC_ROWS_PER_SG;
    if (r0 >= a.rows) return;

    if (a.xg == 0u) return;
    const device uint8_t* wg_base = (const device uint8_t*)(a.wg_ptr + uint64_t(e) * a.w_stride);
    const device uint8_t* wu_base = (const device uint8_t*)(a.wu_ptr + uint64_t(e) * a.w_stride);
    const device float* x = (const device float*)a.x_ptr + uint64_t(slot / a.xg) * uint64_t(a.x_stride);
    const bool x_aligned16 = ((ulong(x) & 15ul) == 0ul);

    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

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
                float4 x_lo[4], x_hi[4];
                ld_f4_arr4_pair(x + elem_lo, x + elem_lo + 32u, x_aligned16, x_lo, x_hi);
                float sx_lo = dot(x_lo[0] + x_lo[1] + x_lo[2] + x_lo[3], float4(1.0f));
                float sx_hi = dot(x_hi[0] + x_hi[1] + x_hi[2] + x_hi[3], float4(1.0f));
                for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                    uint row = r0 + rr;
                    if (row < a.rows) {
                        uint64_t off = uint64_t(row) * rb + uint64_t(sb) * uint64_t(sbb);
                        ag[rr] += (FC_TY == 12u)
                            ? q4k_coal_step_m(wg_base + off, k, x_lo, x_hi, sx_lo, sx_hi)
                            : q5k_coal_step_m(wg_base + off, k, x_lo, x_hi, sx_lo, sx_hi);
                        au[rr] += (FC_TY == 12u)
                            ? q4k_coal_step_m(wu_base + off, k, x_lo, x_hi, sx_lo, sx_hi)
                            : q5k_coal_step_m(wu_base + off, k, x_lo, x_hi, sx_lo, sx_hi);
                    }
                }
            }
        }
    } else if (FC_TY == 14u) {
        uint nsb = a.cols >> 8;
        uint64_t rb = uint64_t(nsb) * 210ul;
        uint sg_sb = lane >> 3, k = lane & 7u;
        uint n = k >> 2, qt = k & 3u;
        for (uint sb_base = 0u; sb_base < nsb; sb_base += 4u) {
            uint sb = sb_base + sg_sb;
            if (sb < nsb) {
                uint elem_base = sb * 256u + n * 128u + qt * 32u;
                float4 x0[4], x1[4];
                ld_f4_arr4_pair(x + elem_base, x + elem_base + 16u, x_aligned16, x0, x1);
                float sx0 = dot(x0[0] + x0[1] + x0[2] + x0[3], float4(1.0f));
                float sx1 = dot(x1[0] + x1[1] + x1[2] + x1[3], float4(1.0f));
                for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                    uint row = r0 + rr;
                    if (row < a.rows) {
                        uint64_t off = uint64_t(row) * rb + uint64_t(sb) * 210ul;
                        ag[rr] += q6k_coal_step_m(wg_base + off, k, x0, x1, sx0, sx1);
                        au[rr] += q6k_coal_step_m(wu_base + off, k, x0, x1, sx0, sx1);
                    }
                }
            }
        }
    } else {
        uint nblk = a.cols >> 5;
        uint64_t rb = uint64_t(nblk) * 34ul;
        uint blk_off = lane >> 1, hb = lane & 1u;
        for (uint b0 = 0u; b0 < nblk; b0 += 16u) {
            uint bi = b0 + blk_off;
            if (bi < nblk) {
                float4 xv0, xv1, xv2, xv3;
                ld_f4x4(x + bi * 32u + hb * 16u, x_aligned16, xv0, xv1, xv2, xv3);
                for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
                    uint row = r0 + rr;
                    if (row < a.rows) {
                        uint64_t off = uint64_t(row) * rb + uint64_t(bi) * 34ul;
                        const device uint8_t* bg = wg_base + off;
                        float dg = float(*((const device half*)bg));
                        uint2 g0 = ld8_a2(bg + 2u + hb * 16u), g1 = ld8_a2(bg + 10u + hb * 16u);
                        ag[rr] += dg * (
                            dot(float4(as_type<char4>(g0.x)), xv0) + dot(float4(as_type<char4>(g0.y)), xv1) +
                            dot(float4(as_type<char4>(g1.x)), xv2) + dot(float4(as_type<char4>(g1.y)), xv3));
                        const device uint8_t* bu = wu_base + off;
                        float du = float(*((const device half*)bu));
                        uint2 u0 = ld8_a2(bu + 2u + hb * 16u), u1 = ld8_a2(bu + 10u + hb * 16u);
                        au[rr] += du * (
                            dot(float4(as_type<char4>(u0.x)), xv0) + dot(float4(as_type<char4>(u0.y)), xv1) +
                            dot(float4(as_type<char4>(u1.x)), xv2) + dot(float4(as_type<char4>(u1.y)), xv3));
                    }
                }
            }
        }
    }

    device float* ge = (device float*)(a.ge_ptr + uint64_t(slot) * uint64_t(a.rows) * 4ul);
    for (uint rr = 0u; rr < FC_ROWS_PER_SG; ++rr) {
        uint row = r0 + rr;
        if (row < a.rows) {
            float g = simd_sum(ag[rr]);
            float u = simd_sum(au[rr]);
            if (lane == 0u) ge[row] = silu(g) * u;
        }
    }
}
