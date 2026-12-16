// Dequantization primitives for core GGML types (F32=0, F16=1, Q4_0=2, Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, BF16=30)
constant uint FC_TY [[function_constant(0)]];

inline uint u8_(const device uint8_t* w, uint o) { return uint(w[o]); }
inline uint ld16(const device uint8_t* w, uint o) { return uint(*((const device uint16_t*)(w + o))); }
inline float ldh_u8(const device uint8_t* w, uint o) { return float(*((const device half*)(w + o))); }
inline int sbyte(uint x) { return int(int8_t(x & 0xFFu)); }

inline uint2 ld8_u8(const device uint8_t* w, uint o, uint ty) {
    if (ty == 12u || ty == 13u) {
        return *((const device uint2*)(w + o));
    }
    const device uint16_t* h = (const device uint16_t*)(w + o);
    return uint2(uint(h[0]) | (uint(h[1]) << 16), uint(h[2]) | (uint(h[3]) << 16));
}

inline uint sbb_for_ty(uint ty) {
    switch (ty) {
        case 0u: return 1024u;
        case 1u: case 30u: return 512u;
        case 2u: return 144u;
        case 8u: return 272u;
        case 12u: return 144u;
        case 13u: return 176u;
        case 14u: return 210u;
        default: return 1024u;
    }
}

inline uint rowb_for_ty(uint ty, uint cols) {
    return cols * sbb_for_ty(ty) / 256u;
}

inline uint vsub4(uint a, uint c) {
    return ((a | 0x80808080u) - c) ^ 0x80808080u;
}

inline void qi8(const device uint8_t* w, uint sub, uint ty, thread uint& lo, thread uint& hi, thread float& d, thread float& m) {
    m = 0.0f;
    if (ty == 8u) {
        uint p = 34u * (sub >> 2);
        d = ldh_u8(w, p);
        uint2 v = ld8_u8(w, p + 2u + (sub & 3u) * 8u, ty);
        lo = v.x; hi = v.y;
    } else if (ty == 12u || ty == 13u) {
        uint e = sub * 8u, j = e >> 6, h = (e >> 5) & 1u, r = e & 31u;
        uint bit = 2u * j + h;
        const device uint* u = (const device uint*)w;
        uint dm = u[0];
        uint sh = 8u * (bit & 3u);
        uint sa = (u[1] >> sh) & 255u, sc = (u[2] >> sh) & 255u, se = (u[3] >> sh) & 255u;
        uint s, mi;
        if (bit < 4u) {
            s = sa & 63u; mi = sc & 63u;
        } else {
            s = (se & 15u) | ((sa >> 6) << 4);
            mi = (se >> 4) | ((sc >> 6) << 4);
        }
        half2 dmh = as_type<half2>(dm);
        d = float(dmh.x) * float(s);
        m = float(dmh.y) * float(mi);
        uint2 v = ld8_u8(w, (ty == 12u ? 16u : 48u) + 32u * j + r, ty);
        lo = (v.x >> (4u * h)) & 0x0F0F0F0Fu;
        hi = (v.y >> (4u * h)) & 0x0F0F0F0Fu;
        if (ty == 13u) {
            uint2 qh = ld8_u8(w, 16u + r, ty);
            lo |= ((qh.x >> bit) & 0x01010101u) << 4;
            hi |= ((qh.y >> bit) & 0x01010101u) << 4;
        }
    } else if (ty == 2u) {
        uint r = (sub & 3u) * 8u;
        uint p = 18u * (sub >> 2);
        uint sh = (r < 16u) ? 0u : 4u;
        d = ldh_u8(w, p);
        uint2 v = ld8_u8(w, p + 2u + (r & 15u), ty);
        lo = vsub4((v.x >> sh) & 0x0F0F0F0Fu, 0x08080808u);
        hi = vsub4((v.y >> sh) & 0x0F0F0F0Fu, 0x08080808u);
    } else { // Q6_K (14)
        uint e = sub * 8u, n = e >> 7, r = e & 127u, qt = r >> 5, k = r & 31u;
        uint ns = 4u * (qt >> 1), hs = 2u * qt;
        d = ldh_u8(w, 208u) * float(sbyte(u8_(w, 192u + 8u * n + (k >> 4) + 2u * qt)));
        uint2 l = ld8_u8(w, 64u * n + (qt & 1u) * 32u + k, ty);
        uint2 h = ld8_u8(w, 128u + 32u * n + k, ty);
        lo = vsub4(((l.x >> ns) & 0x0F0F0F0Fu) | (((h.x >> hs) & 0x03030303u) << 4), 0x20202020u);
        hi = vsub4(((l.y >> ns) & 0x0F0F0F0Fu) | (((h.y >> hs) & 0x03030303u) << 4), 0x20202020u);
    }
}

inline void deq8(const device uint8_t* w, uint sub, uint ty, thread float v[8]) {
    if (ty == 0u) {
        const device float4* p = (const device float4*)(w + 32u * sub);
        float4 a = p[0], c = p[1];
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = c.x; v[5] = c.y; v[6] = c.z; v[7] = c.w;
        return;
    }
    if (ty == 1u) {
        const device half4* p = (const device half4*)(w + 16u * sub);
        float4 a = float4(p[0]), c = float4(p[1]);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = c.x; v[5] = c.y; v[6] = c.z; v[7] = c.w;
        return;
    }
    if (ty == 30u) {
        const device ushort4* p = (const device ushort4*)(w + 16u * sub);
        ushort4 a = p[0], c = p[1];
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = as_type<float>(uint(a[i]) << 16);
            v[4u + i] = as_type<float>(uint(c[i]) << 16);
        }
        return;
    }
    uint lo, hi;
    float d, m;
    qi8(w, sub, ty, lo, hi, d, m);
    bool has_min = (ty == 12u || ty == 13u);
    if (has_min) {
        for (uint i = 0u; i < 4u; ++i) {
            v[i]      = fma(d, float((lo >> (8u * i)) & 255u), -m);
            v[4u + i] = fma(d, float((hi >> (8u * i)) & 255u), -m);
        }
    } else {
        for (uint i = 0u; i < 4u; ++i) {
            v[i]      = d * float(sbyte(lo >> (8u * i)));
            v[4u + i] = d * float(sbyte(hi >> (8u * i)));
        }
    }
}

struct DequantArgs {
    uint64_t w_ptr;
    uint64_t o_ptr;
    uint32_t cols;
    float sc;
};

kernel void dequant_rows(
    constant DequantArgs& a [[buffer(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const device uint8_t* w = (const device uint8_t*)a.w_ptr;
    device float* o = (device float*)a.o_ptr;
    uint64_t rb = uint64_t(rowb_for_ty(FC_TY, a.cols));
    uint64_t sbb = uint64_t(sbb_for_ty(FC_TY));
    uint n8 = a.cols / 8u;
    float v[8];
    for (uint s = tid; s < n8; s += 256u) {
        const device uint8_t* blk = w + uint64_t(row) * rb + uint64_t(s >> 5) * sbb;
        deq8(blk, s & 31u, FC_TY, v);
        uint64_t oi = uint64_t(row) * uint64_t(a.cols) + uint64_t(s) * 8u;
        for (uint i = 0u; i < 8u; ++i) o[oi + i] = v[i] * a.sc;
    }
}
