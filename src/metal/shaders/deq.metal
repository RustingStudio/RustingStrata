// Dequantization primitives for all 31 GPU-supported GGML quantization formats.
constant uint FC_TY [[function_constant(0)]];

inline uint u8_(const device uint8_t* w, uint o) { return uint(w[o]); }
inline uint ld16(const device uint8_t* w, uint o) { return uint(*((const device uint16_t*)(w + o))); }
inline uint ld32(const device uint8_t* w, uint o) { return ld16(w, o) | (ld16(w, o + 2u) << 16); }
inline float ldh_u8(const device uint8_t* w, uint o) { return float(*((const device half*)(w + o))); }
inline int sbyte(uint x) { return int(int8_t(x & 0xFFu)); }

inline uint pack4_s8(int a, int b, int c, int d) {
    return uint(a & 255) | (uint(b & 255) << 8) | (uint(c & 255) << 16) | (uint(d & 255) << 24);
}

inline uint2 ld8_u8(const device uint8_t* w, uint o, uint ty) {
    if (ty == 12u || ty == 13u || ty == 23u) {
        return *((const device uint2*)(w + o));
    }
    if (ty == 3u || ty == 7u || ty == 10u || ty == 40u || ty == 43u) {
        const device uint* u = (const device uint*)(w + o);
        return uint2(u[0], u[1]);
    }
    const device uint16_t* h = (const device uint16_t*)(w + o);
    return uint2(uint(h[0]) | (uint(h[1]) << 16), uint(h[2]) | (uint(h[3]) << 16));
}

inline uint sbb_for_ty(uint ty) {
    switch (ty) {
        case 0u:   return 1024u; // F32
        case 1u:   return 512u;  // F16
        case 2u:   return 144u;  // Q4_0
        case 3u:   return 160u;  // Q4_1
        case 6u:   return 176u;  // Q5_0
        case 7u:   return 192u;  // Q5_1
        case 8u:   return 272u;  // Q8_0
        case 10u:  return 84u;   // Q2_K
        case 11u:  return 110u;  // Q3_K
        case 12u:  return 144u;  // Q4_K
        case 13u:  return 176u;  // Q5_K
        case 14u:  return 210u;  // Q6_K
        case 16u:  return 66u;   // IQ2_XXS
        case 17u:  return 74u;   // IQ2_XS
        case 18u:  return 98u;   // IQ3_XXS
        case 19u:  return 50u;   // IQ1_S
        case 20u:  return 144u;  // IQ4_NL
        case 21u:  return 110u;  // IQ3_S
        case 22u:  return 82u;   // IQ2_S
        case 23u:  return 136u;  // IQ4_XS
        case 29u:  return 56u;   // IQ1_M
        case 30u:  return 512u;  // BF16
        case 34u:  return 54u;   // TQ1_0
        case 35u:  return 66u;   // TQ2_0
        case 40u:  return 144u;  // NVFP4
        case 42u:  return 72u;   // Q2_0
        case 43u:  return 256u;  // F8_E4M3
        case 143u: return 56u;   // PTQ1_0
        case 144u: return 68u;   // TQ2_T
        case 145u: return 52u;   // TQK6
        case 146u: return 60u;   // TQK7
        default:   return 1024u;
    }
}

inline uint64_t rowb_for_ty(uint ty, uint cols) {
    return (uint64_t(cols) * uint64_t(sbb_for_ty(ty))) / 256ul;
}

inline bool has_min_for_ty(uint ty) {
    return (ty == 3u || ty == 7u || ty == 10u || ty == 12u || ty == 13u);
}

inline uint vsub4(uint a, uint c) {
    return ((a | 0x80808080u) - c) ^ 0x80808080u;
}

inline int iq4_lut(uint nib) {
    uint64_t t = (nib < 8u) ? 0xF6EADDCFBFAD9881ul : 0x7159453526190D01ul;
    return sbyte(uint(t >> (8u * (nib & 7u))));
}

inline int fp4_lut(uint nib) {
    uint64_t t = (nib < 8u) ? 0x0C08060403020100ul : 0xF4F8FAFCFDFEFF00ul;
    return sbyte(uint(t >> (8u * (nib & 7u))));
}

inline float ue4m3(uint x) {
    uint e = (x >> 3) & 15u, m = x & 7u;
    if (x == 0x7Fu) return 0.0f;
    return (e != 0u) ? as_type<float>(((e + 119u) << 23) | (m << 20)) : (float(m) * (1.0f / 1024.0f));
}

inline float f8_e4m3_to_f32(uint x) {
    uint ax = x & 0x7Fu;
    if (ax == 0u || ax == 0x7Fu) return 0.0f;
    uint exp = ax >> 3u, man = ax & 7u;
    float mag = (exp == 0u) ? (float(man) * (1.0f / 512.0f)) : as_type<float>(((exp + 120u) << 23u) | (man << 20u));
    return ((x & 0x80u) != 0u) ? -mag : mag;
}

inline uint tq_pow3(uint n) {
    return (n == 4u) ? 81u : ((0x1B090301u >> (8u * n)) & 255u);
}

inline int tq1_trit(uint v, uint n) {
    uint q = (v * tq_pow3(n)) & 255u;
    return int((q * 3u) >> 8) - 1;
}

inline uint trit4(uint w, uint mk, uint p) {
    uint a = ((w & mk) * p) & 0x00ff00ffu;
    uint c = (((w >> 8) & mk) * p) & 0x00ff00ffu;
    return (((a * 3u) >> 8) & 0x00030003u) | ((((c * 3u) >> 8) & 0x00030003u) << 8);
}

inline uint ksign(uint i) {
    return i | ((popcount(i) & 1u) << 7);
}

inline uint apply_signs(uint g, uint s) {
    uint n = (s * 0x00204081u) & 0x01010101u;
    return (g ^ (n * 0xFFu)) + n;
}

inline void iq1_sub(
    const device uint8_t* w,
    uint ib,
    uint l,
    uint ty,
    thread uint& idx,
    thread float& dl,
    thread bool& neg)
{
    if (ty == 29u) {
        uint s0 = ld16(w, 48u), s1 = ld16(w, 50u), s2 = ld16(w, 52u), s3 = ld16(w, 54u);
        uint dh = (s0 >> 12) | ((s1 >> 8) & 0xF0u) | ((s2 >> 4) & 0xF00u) | (s3 & 0xF000u);
        float d = h2f(uint16_t(dh));
        uint sc = ld16(w, 48u + 2u * (ib >> 1));
        uint qh = u8_(w, 32u + 2u * ib + (l >> 1)) >> (4u * (l & 1u));
        dl = d * float(2u * ((sc >> (6u * (ib & 1u) + 3u * (l >> 1))) & 7u) + 1u);
        idx = u8_(w, 4u * ib + l) | ((qh & 7u) << 8);
        neg = (qh & 8u) != 0u;
    } else {
        uint qh = ld16(w, 34u + 2u * ib);
        dl = ldh_u8(w, 0u) * float(2u * ((qh >> 12) & 7u) + 1u);
        idx = u8_(w, 2u + 4u * ib + l) | (((qh >> (3u * l)) & 7u) << 8);
        neg = (qh & 0x8000u) != 0u;
    }
}

inline void iq_grid(
    const device uint8_t* w,
    uint ib,
    uint l,
    uint ty,
    uint64_t tab,
    thread uint& g0,
    thread uint& g1,
    thread uint& sg,
    thread float& d)
{
    if (ty == 16u || ty == 17u || ty == 22u) {
        uint64_t g;
        if (ty == 16u) {
            uint aux = ld32(w, 6u + 8u * ib);
            const device uint64_t* grid = (const device uint64_t*)(tab + 4096ul);
            g = grid[u8_(w, 2u + 8u * ib + l)];
            sg = ksign((aux >> (7u * l)) & 127u);
            d = ldh_u8(w, 0u) * (0.5f + float(aux >> 28)) * 0.25f;
        } else {
            uint sc = u8_(w, (ty == 22u ? 74u : 66u) + ib);
            if (ty == 17u) {
                uint k = ld16(w, 2u + 2u * (4u * ib + l));
                const device uint64_t* grid = (const device uint64_t*)(tab + 0ul);
                g = grid[k & 511u];
                sg = ksign(k >> 9);
            } else {
                const device uint64_t* grid = (const device uint64_t*)(tab + 6144ul);
                uint idx = u8_(w, 2u + 4u * ib + l) | ((u8_(w, 66u + ib) << (8u - 2u * l)) & 0x300u);
                g = grid[idx];
                sg = u8_(w, 34u + 4u * ib + l);
            }
            d = ldh_u8(w, 0u) * (0.5f + float((l < 2u) ? (sc & 15u) : (sc >> 4))) * 0.25f;
        }
        g0 = uint(g);
        g1 = uint(g >> 32);
    } else {
        uint qq = ld16(w, 2u + 8u * ib + 2u * l);
        if (ty == 18u) {
            uint aux = ld32(w, 66u + 4u * ib);
            d = ldh_u8(w, 0u) * (0.5f + float(aux >> 28)) * 0.5f;
            sg = ksign((aux >> (7u * l)) & 127u);
            const device uint* grid = (const device uint*)(tab + 30720ul);
            g0 = grid[qq & 255u];
            g1 = grid[qq >> 8];
        } else {
            uint hb = u8_(w, 66u + ib);
            sg = u8_(w, 74u + 4u * ib + l);
            d = ldh_u8(w, 0u) * float(1u + 2u * ((u8_(w, 106u + (ib >> 1)) >> (4u * (ib & 1u))) & 15u));
            const device uint* grid = (const device uint*)(tab + 31744ul);
            g0 = grid[(qq & 255u) | ((hb << (8u - 2u * l)) & 256u)];
            g1 = grid[(qq >> 8) | ((hb << (7u - 2u * l)) & 256u)];
        }
    }
}

inline void qi8(
    const device uint8_t* w,
    uint sub,
    uint ty,
    uint64_t tab,
    thread uint& lo,
    thread uint& hi,
    thread float& d,
    thread float& m)
{
    m = 0.0f;
    if (ty == 8u) { // Q8_0
        uint p = 34u * (sub >> 2);
        d = ldh_u8(w, p);
        uint2 v = ld8_u8(w, p + 2u + (sub & 3u) * 8u, ty);
        lo = v.x; hi = v.y;
    } else if (ty == 10u) { // Q2_K
        uint e = sub * 8u, n = e >> 7, r = e & 127u, j = r >> 5, r2 = r & 31u;
        uint s = u8_(w, n * 8u + j * 2u + (r2 >> 4));
        d = ldh_u8(w, 80u) * float(s & 15u);
        m = ldh_u8(w, 82u) * float(s >> 4);
        uint2 v = ld8_u8(w, 16u + 32u * n + r2, ty);
        lo = (v.x >> (2u * j)) & 0x03030303u;
        hi = (v.y >> (2u * j)) & 0x03030303u;
    } else if (ty == 11u) { // Q3_K
        uint e = sub * 8u, n = e >> 7, r = e & 127u, j = r >> 5, i0 = r & 31u;
        uint is = n * 8u + j * 2u + (i0 >> 4);
        uint low = (u8_(w, 96u + (is & 7u)) >> ((is & 8u) >> 1)) & 15u;
        uint hs = (u8_(w, 104u + (is & 3u)) >> (2u * (is >> 2))) & 3u;
        uint hb = 4u * n + j;
        d = ldh_u8(w, 108u) * float(int(low | (hs << 4)) - 32);
        uint2 h = ld8_u8(w, i0, ty);
        uint2 v = ld8_u8(w, 32u + 32u * n + i0, ty);
        lo = vsub4(((v.x >> (2u * j)) & 0x03030303u) | (((h.x >> hb) & 0x01010101u) << 2), 0x04040404u);
        hi = vsub4(((v.y >> (2u * j)) & 0x03030303u) | (((h.y >> hb) & 0x01010101u) << 2), 0x04040404u);
    } else if (ty == 12u || ty == 13u) { // Q4_K, Q5_K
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
    } else if (ty == 3u || ty == 7u) { // Q4_1, Q5_1
        uint r = (sub & 3u) * 8u;
        uint p = (ty == 3u ? 20u : 24u) * (sub >> 2);
        uint dm = *((const device uint*)(w + p));
        uint sh = (r < 16u) ? 0u : 4u;
        half2 dmh = as_type<half2>(dm);
        d = float(dmh.x);
        m = -float(dmh.y);
        uint2 v = ld8_u8(w, p + (ty == 3u ? 4u : 8u) + (r & 15u), ty);
        lo = (v.x >> sh) & 0x0F0F0F0Fu;
        hi = (v.y >> sh) & 0x0F0F0F0Fu;
        if (ty == 7u) {
            uint qh = (*((const device uint*)(w + p + 4u))) >> r;
            lo |= (((qh & 15u) * 0x00204081u) & 0x01010101u) << 4;
            hi |= ((((qh >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 4;
        }
    } else if (ty == 2u || ty == 6u) { // Q4_0, Q5_0
        uint r = (sub & 3u) * 8u;
        uint p = (ty == 2u ? 18u : 22u) * (sub >> 2);
        uint sh = (r < 16u) ? 0u : 4u;
        uint off = (ty == 2u) ? 0x08080808u : 0x10101010u;
        d = ldh_u8(w, p);
        uint2 v = ld8_u8(w, p + (ty == 2u ? 2u : 6u) + (r & 15u), ty);
        lo = (v.x >> sh) & 0x0F0F0F0Fu;
        hi = (v.y >> sh) & 0x0F0F0F0Fu;
        if (ty == 6u) {
            uint qh = ld32(w, p + 2u) >> r;
            lo |= (((qh & 15u) * 0x00204081u) & 0x01010101u) << 4;
            hi |= ((((qh >> 4) & 15u) * 0x00204081u) & 0x01010101u) << 4;
        }
        lo = vsub4(lo, off);
        hi = vsub4(hi, off);
    } else if (ty == 14u) { // Q6_K
        uint e = sub * 8u, n = e >> 7, r = e & 127u, qt = r >> 5, k = r & 31u;
        uint ns = 4u * (qt >> 1), hs = 2u * qt;
        d = ldh_u8(w, 208u) * float(sbyte(u8_(w, 192u + 8u * n + (k >> 4) + 2u * qt)));
        uint2 l = ld8_u8(w, 64u * n + (qt & 1u) * 32u + k, ty);
        uint2 h = ld8_u8(w, 128u + 32u * n + k, ty);
        lo = vsub4(((l.x >> ns) & 0x0F0F0F0Fu) | (((h.x >> hs) & 0x03030303u) << 4), 0x20202020u);
        hi = vsub4(((l.y >> ns) & 0x0F0F0F0Fu) | (((h.y >> hs) & 0x03030303u) << 4), 0x20202020u);
    } else if (ty == 19u || ty == 29u) { // IQ1_S, IQ1_M
        uint idx;
        float dl;
        bool neg;
        iq1_sub(w, sub >> 2, sub & 3u, ty, idx, dl, neg);
        const device uint64_t* grid = (const device uint64_t*)(tab + 14336ul);
        uint64_t g = grid[idx];
        d = dl * 0.125f;
        int delt = neg ? -1 : 1;
        lo = pack4_s8(8 * sbyte(uint(g)) + delt, 8 * sbyte(uint(g >> 8)) + delt,
                      8 * sbyte(uint(g >> 16)) + delt, 8 * sbyte(uint(g >> 24)) + delt);
        hi = pack4_s8(8 * sbyte(uint(g >> 32)) + delt, 8 * sbyte(uint(g >> 40)) + delt,
                      8 * sbyte(uint(g >> 48)) + delt, 8 * sbyte(uint(g >> 56)) + delt);
    } else if (ty == 16u || ty == 17u || ty == 18u || ty == 21u || ty == 22u) { // IQ2_XXS/XS/S, IQ3_XXS/S
        uint g0, g1, sg;
        iq_grid(w, sub >> 2, sub & 3u, ty, tab, g0, g1, sg, d);
        lo = apply_signs(g0, sg & 15u);
        hi = apply_signs(g1, sg >> 4);
    } else if (ty == 42u) { // Q2_0
        uint p0 = 18u * (sub >> 3);
        uint q = ld16(w, p0 + 2u + 2u * (sub & 7u));
        uint c = q >> 8;
        d = ldh_u8(w, p0);
        q = (q & 3u) | ((q << 6) & 0x300u) | ((q << 12) & 0x30000u) | ((q << 18) & 0x3000000u);
        c = (c & 3u) | ((c << 6) & 0x300u) | ((c << 12) & 0x30000u) | ((c << 18) & 0x3000000u);
        lo = vsub4(q, 0x01010101u);
        hi = vsub4(c, 0x01010101u);
    } else if (ty == 34u) { // TQ1_0
        uint e = sub * 8u;
        d = ldh_u8(w, 52u);
        int q[8];
        if (e < 160u) {
            uint n = e >> 5, m0 = e & 31u;
            for (uint i = 0u; i < 8u; ++i) q[i] = tq1_trit(u8_(w, m0 + i), n);
        } else if (e < 240u) {
            uint r = e - 160u, n = r >> 4, m0 = r & 15u;
            for (uint i = 0u; i < 8u; ++i) q[i] = tq1_trit(u8_(w, 32u + m0 + i), n);
        } else {
            uint r = e - 240u;
            for (uint i = 0u; i < 8u; ++i) {
                uint li = r + i;
                q[i] = tq1_trit(u8_(w, 48u + (li & 3u)), li >> 2);
            }
        }
        lo = pack4_s8(q[0], q[1], q[2], q[3]);
        hi = pack4_s8(q[4], q[5], q[6], q[7]);
    } else if (ty == 143u) { // PTQ1_0
        uint p = 28u * (sub >> 4), e = (sub & 15u) * 8u;
        d = ldh_u8(w, p + 26u);
        bool t = (e >= 120u);
        uint n = (e < 80u) ? (e >> 4) : ((e - 80u) >> 3);
        uint p0 = tq_pow3(n);
        uint mk = t ? 0xffu : 0x00ff00ffu;
        uint pl = t ? 0x00030001u : p0;
        uint ph = t ? 0x001b0009u : p0;
        uint ol = p + (t ? 24u : (e < 80u ? (e & 15u) : 16u));
        uint oh = t ? ol : (ol + 4u);
        uint tlo = trit4(ld32(w, ol), mk, pl);
        uint thi = trit4(ld32(w, oh), mk, ph);
        lo = vsub4(tlo, 0x01010101u);
        hi = vsub4(thi, 0x01010101u);
    } else if (ty == 35u) { // TQ2_0
        uint e = sub * 8u, j = e >> 7, l = (e >> 5) & 3u, m0 = e & 31u;
        d = ldh_u8(w, 64u);
        uint2 v = ld8_u8(w, 32u * j + m0, ty);
        lo = vsub4((v.x >> (2u * l)) & 0x03030303u, 0x01010101u);
        hi = vsub4((v.y >> (2u * l)) & 0x03030303u, 0x01010101u);
    } else if (ty == 40u) { // NVFP4
        uint p = 36u * (sub >> 3), s = (sub & 7u) >> 1, sh = 4u * (sub & 1u);
        d = ue4m3(u8_(w, p + s));
        uint2 v = ld8_u8(w, p + 4u + 8u * s, ty);
        uint a = (v.x >> sh) & 0x0F0F0F0Fu;
        uint c = (v.y >> sh) & 0x0F0F0F0Fu;
        lo = pack4_s8(fp4_lut(a & 15u), fp4_lut((a >> 8) & 15u), fp4_lut((a >> 16) & 15u), fp4_lut((a >> 24) & 15u));
        hi = pack4_s8(fp4_lut(c & 15u), fp4_lut((c >> 8) & 15u), fp4_lut((c >> 16) & 15u), fp4_lut((c >> 24) & 15u));
    } else { // IQ4_NL (20) & IQ4_XS (23)
        uint ib = sub >> 2, r = (sub & 3u) * 8u;
        uint o;
        if (ty == 23u) {
            uint2 hd = ld8_u8(w, 0u, 23u);
            uint ls = ((hd.y >> (4u * ib)) & 15u) | (((hd.x >> (16u + 2u * ib)) & 3u) << 4);
            d = h2f(uint16_t(hd.x & 0xFFFFu)) * float(int(ls) - 32);
            o = 8u + 16u * ib + (r & 15u);
        } else {
            uint p = 18u * ib;
            d = ldh_u8(w, p);
            o = p + 2u + (r & 15u);
        }
        uint2 v = ld8_u8(w, o, ty);
        uint sh = (r < 16u) ? 0u : 4u;
        uint a = (v.x >> sh) & 0x0F0F0F0Fu;
        uint c = (v.y >> sh) & 0x0F0F0F0Fu;
        lo = pack4_s8(iq4_lut(a & 15u), iq4_lut((a >> 8) & 15u), iq4_lut((a >> 16) & 15u), iq4_lut((a >> 24) & 15u));
        hi = pack4_s8(iq4_lut(c & 15u), iq4_lut((c >> 8) & 15u), iq4_lut((c >> 16) & 15u), iq4_lut((c >> 24) & 15u));
    }
}

inline void tq_points(const device uint8_t* w, uint o, uint K, uint t, thread uint& pa, thread uint& pb) {
    uint s;
    if (K == 8u) {
        s = (u8_(w, o + ((t + 31u) & 31u)) << 8) | u8_(w, o + t);
    } else {
        uint off = (31u - t) * K;
        uint n = 4u * K;
        uint i = off >> 3;
        s = (u8_(w, o + i) | (u8_(w, o + (i + 1u) % n) << 8) | (u8_(w, o + (i + 2u) % n) << 16)) >> (off & 7u);
    }
    uint x = (s & 0x7FFFu) * 0x9E3779B1u;
    pa = x >> 21;
    pb = (x >> 10) & 2047u;
}

inline void deq8(const device uint8_t* w, uint sub, uint ty, uint64_t tab, thread float v[8]) {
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
    if (ty == 43u) {
        uint2 q = ld8_u8(w, sub * 8u, 43u);
        for (uint i = 0u; i < 4u; ++i) {
            v[i]      = f8_e4m3_to_f32((q.x >> (8u * i)) & 0xFFu);
            v[4u + i] = f8_e4m3_to_f32((q.y >> (8u * i)) & 0xFFu);
        }
        return;
    }
    if (ty >= 144u && ty <= 146u) {
        uint K = (ty == 144u) ? 8u : ((ty == 145u) ? 6u : 7u);
        uint bb = (sub >> 4) * (2u + 4u * K);
        uint t = (sub & 15u) * 2u;
        float d = ldh_u8(w, bb);
        const device float* tq_lut = (const device float*)(tab + 34368ul);
        for (uint i = 0u; i < 2u; ++i) {
            uint pa, pb;
            tq_points(w, bb + 2u, K, t + i, pa, pb);
            v[4u * i + 0u] = tq_lut[2u * pa + 0u] * d;
            v[4u * i + 1u] = tq_lut[2u * pa + 1u] * d;
            v[4u * i + 2u] = tq_lut[2u * pb + 0u] * d;
            v[4u * i + 3u] = tq_lut[2u * pb + 1u] * d;
        }
        return;
    }
    uint lo, hi;
    float d, m;
    qi8(w, sub, ty, tab, lo, hi, d, m);
    if (has_min_for_ty(ty)) {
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
    uint64_t tab_ptr;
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
    uint64_t rb = rowb_for_ty(FC_TY, a.cols);
    uint64_t sbb = uint64_t(sbb_for_ty(FC_TY));
    uint n8 = a.cols / 8u;
    float v[8];
    for (uint s = tid; s < n8; s += 256u) {
        const device uint8_t* blk = w + uint64_t(row) * rb + uint64_t(s >> 5) * sbb;
        deq8(blk, s & 31u, FC_TY, a.tab_ptr, v);
        uint64_t oi = uint64_t(row) * uint64_t(a.cols) + uint64_t(s) * 8u;
        for (uint i = 0u; i < 8u; ++i) o[oi + i] = v[i] * a.sc;
    }
}
