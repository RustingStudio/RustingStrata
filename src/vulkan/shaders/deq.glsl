// Dequantization of weight type T (the ggml type id, specialization constant 1) with SBB bytes per 256-element
// super-block (constant 2): ports of QI<T> and deq8<T> in kernels.cu, which port src/quant/mod.rs (from llama.cpp
// ggml-quants.c, MIT License, ggml authors).
#include "tables.glsl"
layout(constant_id = 1) const uint T = 0;
layout(constant_id = 2) const uint SBB = 1024;
// With SHARED_TABLES defined, the IQ3_S / IQ3_XXS / IQ2_S grids come from shared memory, which the shader fills
// with load_tables (all its invocations) first; the IQ4_NL LUT lives directly in register constants.
// Bytes of kvalues_iq4nl 0-7 and 8-15. A select and a shift: a constant array indexed per value ran IQ4_NL at a
// third of the speed of Q4_0.
int iq4_lut(uint nib) {
    uint64_t t = nib < 8u ? 0xF6EADDCFBFAD9881ul : 0x7159453526190D01ul;
    return int(uint(t >> (8u * (nib & 7u))) << 24) >> 24;
}
// kvalues_fp4 (E2M1 values times 2) in the same form, for NVFP4.
int fp4_lut(uint nib) {
    uint64_t t = nib < 8u ? 0x0C08060403020100ul : 0xF4F8FAFCFDFEFF00ul;
    return int(uint(t >> (8u * (nib & 7u))) << 24) >> 24;
}
// An unsigned E4M3 scale halved (ue4m3 in kernels.cu); 0x7F is 0.
float ue4m3(uint x) {
    uint e = (x >> 3) & 15u, m = x & 7u;
    return x == 0x7Fu ? 0.0 : e != 0u ? uintBitsToFloat((e + 119u) << 23 | m << 20) : float(m) * (1.0 / 1024.0);
}
#ifdef SHARED_TABLES
// Sized by T (1 entry for the other types), so only the table in use takes shared memory.
shared uint s_g3[T == 21 ? 512 : (T == 18 ? 256 : 1)];
shared uint64_t s_g2[T == 22 ? 1024 : 1];
// IQ4_NL / IQ4_XS / NVFP4: the values of two codes (the low nibble of the index, then the high) as the two low bytes.
shared uint s_iq4[T == 20 || T == 23 || T == 40 ? 256 : 1];
#define IQ3S_GRID s_g3
#define IQ3XXS_GRID s_g3
#define IQ2S_GRID s_g2
#else
#define IQ3S_GRID iq3s_grid
#define IQ3XXS_GRID iq3xxs_grid
#define IQ2S_GRID iq2s_grid
void load_tables() {}  // the tables come from the buffer
#endif


uint u8_(U8 w, uint o) { return uint(w.v[o]); }
uint ld16(U8 w, uint o) { return uint(U16(uint64_t(w)).v[o >> 1]); }  // 2-aligned only (every quant field is)
uint ld32(U8 w, uint o) { return ld16(w, o) | ld16(w, o + 2) << 16; }
#ifdef NO_FP16
float h2f(uint h) { return unpackHalf2x16(h).x; }
#else
float h2f(uint h) { return float(uint16BitsToFloat16(uint16_t(h))); }
#endif
float ldh(U8 w, uint o) { return h2f(ld16(w, o)); }
float f8_e4m3_to_f32(uint x) {
    uint ax = x & 0x7Fu;
    if (ax == 0u || ax == 0x7Fu) return 0.0;
    uint exp = ax >> 3u, man = ax & 7u;
    float mag = (exp == 0u) ? float(man) * (1.0 / 512.0) : uintBitsToFloat(((exp + 120u) << 23u) | (man << 20u));
    return (x & 0x80u) != 0u ? -mag : mag;
}
// Bytes of a row of `cols` values (a multiple of the type's block).
uint rowb(uint cols) { return cols * SBB / 256; }
int sb(uint x) { return int(x << 24) >> 24; }  // the low byte, signed
// 3^n, n < 5, with no table (an array indexed by a runtime n may go to local memory).
uint tq_pow3(uint n) { return n == 4u ? 81u : (0x1B090301u >> (8u * n)) & 255u; }
// TQ1_0 trit n of byte v: v * 3^n in u8, then (3 q) >> 8, minus 1 (llama.cpp dequantize_row_tq1_0).
int tq1_trit(uint v, uint n) { uint q = (v * tq_pow3(n)) & 255u; return int((q * 3u) >> 8) - 1; }
// Trit n of each byte of w (p = 3^n) as a byte 0..2, two bytes at a time in 16-bit lanes. mk picks the bytes
// (0x00ff00ff: all four); p may differ between the two 16-bit lanes.
uint trit4(uint w, uint mk, uint p) {
    uint a = ((w & mk) * p) & 0x00ff00ffu, c = (((w >> 8) & mk) * p) & 0x00ff00ffu;
    return (((a * 3u) >> 8) & 0x00030003u) | ((((c * 3u) >> 8) & 0x00030003u) << 8);
}

// IQ1_M (T 29) or IQ1_S (19) sub-block l of block ib: grid index, scale and the sign of the 1/8 offset.
void iq1_sub(U8 w, uint b, uint ib, uint l, out uint idx, out float dl, out bool neg) {
    if (T == 29) {  // d is split over the top nibbles of the four scale words
        uint s0 = ld16(w, b + 48), s1 = ld16(w, b + 50), s2 = ld16(w, b + 52), s3 = ld16(w, b + 54);
        float d = h2f((s0 >> 12) | ((s1 >> 8) & 0xF0) | ((s2 >> 4) & 0xF00) | (s3 & 0xF000));
        uint sc = ld16(w, b + 48 + 2 * (ib / 2)), qh = u8_(w, b + 32 + 2 * ib + l / 2) >> (4 * (l & 1));
        dl = d * float(2 * ((sc >> (6 * (ib & 1) + 3 * (l >> 1))) & 7) + 1);
        idx = u8_(w, b + 4 * ib + l) | (qh & 7) << 8;
        neg = (qh & 8) != 0;
    } else {
        uint qh = ld16(w, b + 34 + 2 * ib);
        dl = ldh(w, b) * float(2 * ((qh >> 12) & 7) + 1);
        idx = u8_(w, b + 2 + 4 * ib + l) | ((qh >> (3 * l)) & 7) << 8;
        neg = (qh & 0x8000) != 0;
    }
}

// Sign j of the 8 sign bits sg applied to grid byte j of g.
int sgn(uint g, uint sg, uint j) { int v = int((g >> (8 * (j & 3))) & 255); return ((sg >> j) & 1) != 0 ? -v : v; }

layout(buffer_reference, std430, buffer_reference_align = 8) buffer U32x2 { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer U32x4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer F32x4 { vec4 v[]; };
// Q4_K, Q5_K and IQ4_XS blocks (144, 176, 136 bytes) and every field ld8 reads in them are 8-aligned; Q2_K's (84) and NVFP4's (36) 4-aligned.
const bool A8 = T == 12 || T == 13 || T == 23;
const bool A4 = T == 10 || T == 3 || T == 7 || T == 40 || T == 43;  // and Q4_1, Q5_1, NVFP4, F8_E4M3 (20, 24, 36, 4n)
// 8 bytes at 2-aligned w + o: one load for the A8 types, two word loads for A4, else the three words around them
// shifted (ld8a2 in kernels.cu) without a branch: in Q8_0 the lanes of a subgroup differ in alignment.
uvec2 ld8(U8 w, uint o) {
    uint64_t a = uint64_t(w) + o;
    if (A8) return U32x2(a).v[0];
    if (A4) { U32 u = U32(a); return uvec2(u.v[0], u.v[1]); }
    uint64_t b4 = a & ~3ul;
    uint w0 = U32(b4).v[0], w1 = U32(b4 + 4ul).v[0], w2 = U32((a + 7ul) & ~3ul).v[0];
    return (uint(a) & 2u) != 0u ? uvec2((w0 >> 16u) | (w1 << 16u), (w1 >> 16u) | (w2 << 16u)) : uvec2(w0, w1);
}
#ifdef SHARED_TABLES
void load_tables() {
    uint li = gl_LocalInvocationIndex, n = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    if (T == 18) { for (uint i = li; i < 256; i += n) s_g3[i] = iq3xxs_grid[i]; barrier(); }
    if (T == 21) { for (uint i = li; i < 512; i += n) s_g3[i] = iq3s_grid[i]; barrier(); }
    if (T == 22) { for (uint i = li; i < 1024; i += n) s_g2[i] = iq2s_grid[i]; barrier(); }
    if (T == 20 || T == 23) { for (uint i = li; i < 256; i += n) s_iq4[i] = uint(iq4_lut(i & 15) & 255) | uint(iq4_lut(i >> 4) & 255) << 8; barrier(); }
    if (T == 40) { for (uint i = li; i < 256; i += n) s_iq4[i] = uint(fp4_lut(i & 15) & 255) | uint(fp4_lut(i >> 4) & 255) << 8; barrier(); }
}
#endif
// Bytewise a - c (each byte of a below 128; CUDA __vsub4).
uint vsub4(uint a, uint c) { return ((a | 0x80808080u) - c) ^ 0x80808080u; }
// The types QI<T> in kernels.cu reads with word loads: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K.
const bool WORDS = T == 2 || T == 3 || T == 6 || T == 7 || T == 8 || (T >= 10 && T <= 14);
// Types with a min (QI<T>::MIN): value d q - m.
const bool MIN = T == 3 || T == 7 || T == 10 || T == 12 || T == 13;

// qi8 for the WORDS types, the 8 int8 values packed in lo, hi (QI<T>::get).
void qw_k(U8 w, uint b, uint sub, out uint lo, out uint hi, out float d, out float m) {
    m = 0.0;
    uvec2 v;
    if (T == 8) {  // Q8_0, 8 blocks of 34
        uint p = b + 34 * (sub >> 2);
        d = ldh(w, p);
        v = ld8(w, p + 2 + (sub & 3) * 8); lo = v.x; hi = v.y;
    } else if (T == 10) {  // Q2_K
        uint e = sub * 8, n = e >> 7, r = e & 127, j = r >> 5, r2 = r & 31;
        uint s = u8_(w, b + n * 8 + j * 2 + (r2 >> 4));
        d = ldh(w, b + 80) * float(s & 15); m = ldh(w, b + 82) * float(s >> 4);
        v = ld8(w, b + 16 + 32 * n + r2);
        lo = (v.x >> (2 * j)) & 0x03030303u; hi = (v.y >> (2 * j)) & 0x03030303u;
    } else if (T == 11) {  // Q3_K: value = 2 low bits + 4 * high bit - 4
        uint e = sub * 8, n = e >> 7, r = e & 127, j = r >> 5, i0 = r & 31, is = n * 8 + j * 2 + (i0 >> 4), sc = b + 96;
        uint low = (u8_(w, sc + (is & 7)) >> ((is & 8) >> 1)) & 15;
        uint hs = (u8_(w, sc + 8 + (is & 3)) >> (2 * (is >> 2))) & 3, hb = 4 * n + j;
        d = ldh(w, b + 108) * float(int(low | hs << 4) - 32);
        uvec2 h = ld8(w, b + i0);
        v = ld8(w, b + 32 + 32 * n + i0);
        lo = vsub4(((v.x >> (2 * j)) & 0x03030303u) | ((h.x >> hb) & 0x01010101u) << 2, 0x04040404u);
        hi = vsub4(((v.y >> (2 * j)) & 0x03030303u) | ((h.y >> hb) & 0x01010101u) << 2, 0x04040404u);
    } else if (T == 12 || T == 13) {  // Q4_K, Q5_K
        uint e = sub * 8, j = e >> 6, h = (e >> 5) & 1, r = e & 31, s, mi, bit = 2 * j + h, dm;
        // k4_dm<true>: d, dmin and the 12 scale bytes from word loads (both blocks are 4-aligned, 144 and 176 bytes)
        U32 u = U32(uint64_t(w) + b);
        uint sh = 8 * (bit & 3), sa = (u.v[1] >> sh) & 255, sc = (u.v[2] >> sh) & 255, se = (u.v[3] >> sh) & 255;
        dm = u.v[0];
        if (bit < 4) { s = sa & 63; mi = sc & 63; }
        else { s = (se & 15) | (sa >> 6) << 4; mi = (se >> 4) | (sc >> 6) << 4; }
        d = h2f(dm & 0xFFFF) * float(s); m = h2f(dm >> 16) * float(mi);
        v = ld8(w, b + (T == 12 ? 16 : 48) + 32 * j + r);
        lo = (v.x >> (4 * h)) & 0x0F0F0F0Fu; hi = (v.y >> (4 * h)) & 0x0F0F0F0Fu;
        if (T == 13) {
            uvec2 qh = ld8(w, b + 16 + r);
            lo |= ((qh.x >> bit) & 0x01010101u) << 4; hi |= ((qh.y >> bit) & 0x01010101u) << 4;
        }
    } else if (T == 3 || T == 7) {  // Q4_1, Q5_1 (QI41 in kernels.cu): value d q + m, so m here is minus the block's m
        uint r = (sub & 3) * 8, p = b + (T == 3 ? 20 : 24) * (sub >> 2), dm = U32(uint64_t(w) + p).v[0], sh = r < 16 ? 0 : 4;
        d = h2f(dm & 0xFFFF); m = -h2f(dm >> 16);
        v = ld8(w, p + (T == 3 ? 4 : 8) + (r & 15));
        lo = (v.x >> sh) & 0x0F0F0F0Fu; hi = (v.y >> sh) & 0x0F0F0F0Fu;
        if (T == 7) {
            uint qh = U32(uint64_t(w) + p + 4).v[0] >> r;
            lo |= (((qh & 15) * 0x00204081u) & 0x01010101u) << 4; hi |= ((((qh >> 4) & 15) * 0x00204081u) & 0x01010101u) << 4;
        }
    } else if (T == 2 || T == 6) {  // Q4_0, Q5_0 (QI40 in kernels.cu): 2-aligned blocks of 18 / 22, codes minus 8 / 16
        uint r = (sub & 3) * 8, p = b + (T == 2 ? 18 : 22) * (sub >> 2), sh = r < 16 ? 0 : 4, off = T == 2 ? 0x08080808u : 0x10101010u;
        d = ldh(w, p);
        v = ld8(w, p + (T == 2 ? 2 : 6) + (r & 15));
        lo = (v.x >> sh) & 0x0F0F0F0Fu; hi = (v.y >> sh) & 0x0F0F0F0Fu;
        if (T == 6) {
            uint qh = ld32(w, p + 2) >> r;
            lo |= (((qh & 15) * 0x00204081u) & 0x01010101u) << 4; hi |= ((((qh >> 4) & 15) * 0x00204081u) & 0x01010101u) << 4;
        }
        lo = vsub4(lo, off); hi = vsub4(hi, off);
    } else {  // Q6_K
        uint e = sub * 8, n = e >> 7, r = e & 127, qt = r >> 5, k = r & 31, ns = 4 * (qt >> 1), hs = 2 * qt;
        d = ldh(w, b + 208) * float(sb(u8_(w, b + 192 + 8 * n + (k >> 4) + 2 * qt)));
        uvec2 l = ld8(w, b + 64 * n + (qt & 1) * 32 + k), h = ld8(w, b + 128 + 32 * n + k);
        lo = vsub4(((l.x >> ns) & 0x0F0F0F0Fu) | ((h.x >> hs) & 0x03030303u) << 4, 0x20202020u);
        hi = vsub4(((l.y >> ns) & 0x0F0F0F0Fu) | ((h.y >> hs) & 0x03030303u) << 4, 0x20202020u);
    }
}

// IQ2_XXS (16), IQ2_XS (17), IQ2_S (22), IQ3_XXS (18), IQ3_S (21): grid bytes of sub-block l of block ib (4 in g0,
// 4 in g1), their 8 sign bits and the scale.
const bool IQG = T == 16 || T == 17 || T == 22 || T == 18 || T == 21;
// ksigns_iq2xs[i]: the 7 sign bits i and their parity as bit 7, computed instead of a table load.
uint ksign(uint i) { return i | (bitCount(i) & 1) << 7; }
void iq_grid(U8 w, uint b, uint ib, uint l, out uint g0, out uint g1, out uint sg, out float d) {
    if (T == 16 || T == 17 || T == 22) {
        uint64_t g;
        if (T == 16) {
            uint aux = ld32(w, b + 6 + 8 * ib);
            g = iq2xxs_grid[u8_(w, b + 2 + 8 * ib + l)];
            sg = ksign((aux >> (7 * l)) & 127);
            d = ldh(w, b) * (0.5 + float(aux >> 28)) * 0.25;
        } else {
            uint sc = u8_(w, b + (T == 22 ? 74 : 66) + ib);
            if (T == 17) {
                uint k = ld16(w, b + 2 + 2 * (4 * ib + l));
                g = iq2xs_grid[k & 511];
                sg = ksign(k >> 9);
            } else {
                g = IQ2S_GRID[u8_(w, b + 2 + 4 * ib + l) | ((u8_(w, b + 66 + ib) << (8 - 2 * l)) & 0x300)];
                sg = u8_(w, b + 34 + 4 * ib + l);
            }
            d = ldh(w, b) * (0.5 + float(l < 2 ? sc & 15 : sc >> 4)) * 0.25;
        }
        g0 = uint(g); g1 = uint(g >> 32);
    } else {
        uint qq = ld16(w, b + 2 + 8 * ib + 2 * l);
        if (T == 18) {
            uint aux = ld32(w, b + 66 + 4 * ib);
            d = ldh(w, b) * (0.5 + float(aux >> 28)) * 0.5;
            sg = ksign((aux >> (7 * l)) & 127);
            g0 = IQ3XXS_GRID[qq & 255]; g1 = IQ3XXS_GRID[qq >> 8];
        } else {
            uint hb = u8_(w, b + 66 + ib);
            sg = u8_(w, b + 74 + 4 * ib + l);
            d = ldh(w, b) * float(1 + 2 * ((u8_(w, b + 106 + ib / 2) >> (4 * (ib & 1))) & 15));
            g0 = IQ3S_GRID[(qq & 255) | ((hb << (8 - 2 * l)) & 256)];
            g1 = IQ3S_GRID[(qq >> 8) | ((hb << (7 - 2 * l)) & 256)];
        }
    }
}
// The 4 bytes of g, negated where bit j of s is set (j < 4), as apply_signs in kernels.cu: ~g + 1 per byte, one
// 32-bit add since no grid byte is 0 (no carries).
uint apply_signs(uint g, uint s) { uint n = (s * 0x00204081u) & 0x01010101u; return (g ^ (n * 0xFFu)) + n; }

// IQ4_XS (23) or IQ4_NL (20, 8 blocks of 18): scale and byte offset of the codes of values [8 sub, 8 sub + 8).
void iq4_at(U8 w, uint b, uint sub, out uint o, out float d) {
    uint ib = sub >> 2, r = (sub & 3) * 8;
    if (T == 23) {
        uvec2 hd = ld8(w, b);  // d, scales_h, scales_l
        uint ls = ((hd.y >> (4 * ib)) & 15) | ((hd.x >> (16 + 2 * ib)) & 3) << 4;
        d = h2f(hd.x & 0xFFFF) * float(int(ls) - 32);
        o = b + 8 + 16 * ib + (r & 15);
    } else {
        uint p = b + 18 * ib;
        d = ldh(w, p);
        o = p + 2 + (r & 15);
    }
}

// Values [8 sub, 8 sub + 8) of the quantized super-block at byte b as value i = d * q[i] - m with q[i] an int8
// (QI<T> in kernels.cu).
void qi8(U8 w, uint b, uint sub, out int q[8], out float d, out float m) {
    m = 0.0;
    uint ib = sub >> 2, l = sub & 3;
    if (WORDS) {
        uint lo, hi;
        qw_k(w, b, sub, lo, hi, d, m);
        [[unroll]] for (uint i = 0; i < 4; i++) { q[i] = sb(lo >> (8 * i)); q[i + 4] = sb(hi >> (8 * i)); }
    } else if (T == 19 || T == 29) {  // IQ1_S, IQ1_M: dl * (g +- 1/8) = (dl / 8) * (8 g +- 1)
        uint idx; float dl; bool neg;
        iq1_sub(w, b, ib, l, idx, dl, neg);
        uint64_t g = iq1s_grid[idx];
        d = dl * 0.125;
        [[unroll]] for (uint j = 0; j < 8; j++) q[j] = 8 * sb(uint(g >> (8 * j))) + (neg ? -1 : 1);
    } else if (IQG) {
        uint g0, g1, sg;
        iq_grid(w, b, ib, l, g0, g1, sg, d);
        [[unroll]] for (uint j = 0; j < 8; j++) q[j] = sgn(j < 4 ? g0 : g1, sg, j);
    } else if (T == 42) {  // Q2_0, 4 blocks of 18: f16 d, then 2-bit codes (value j at bits 2 (j % 4) of byte j / 4), (code - 1) d
        uint p = b + 18 * (sub >> 3), c = ld16(w, p + 2 + 2 * (sub & 7));
        d = ldh(w, p);
        [[unroll]] for (uint i = 0; i < 8; i++) q[i] = int((c >> (2 * i)) & 3) - 1;
    } else if (T == 34) {  // TQ1_0: qs[48] five trits a byte, qh[4] four, f16 d at 52
        uint e = sub * 8;
        d = ldh(w, b + 52);
        if (e < 160) {
            uint n = e >> 5, m = e & 31;
            [[unroll]] for (uint i = 0; i < 8; i++) q[i] = tq1_trit(u8_(w, b + m + i), n);
        } else if (e < 240) {
            uint r = e - 160, n = r >> 4, m = r & 15;
            [[unroll]] for (uint i = 0; i < 8; i++) q[i] = tq1_trit(u8_(w, b + 32 + m + i), n);
        } else {
            uint r = e - 240;
            [[unroll]] for (uint i = 0; i < 8; i++) { uint li = r + i; q[i] = tq1_trit(u8_(w, b + 48 + (li & 3)), li >> 2); }
        }
    } else if (T == 143) {  // PTQ1_0, 2 blocks of 28: qs[24] five trits a byte, qh[2] four, f16 d at 26
        uint p = b + 28 * (sub >> 4), e = (sub & 15) * 8;
        d = ldh(w, p + 26);
        // trit4 with a per-invocation mask and multiplier (functions of sub only). Elements 120..127 are trits 0..3
        // of bytes 24 and 25, interleaved: the word at 24 masked to byte 24 (25 after the shift) is multiplied by
        // 3^n in each 16-bit lane at once (1 | 3 << 16, then 9 | 27 << 16), and the & 0x00ff00ff after the product
        // takes each mod 256. The same integers as tq1_trit, with no tail decode for the whole subgroup to wait on.
        bool t = e >= 120;
        uint n = e < 80 ? e >> 4 : (e - 80) >> 3, p0 = tq_pow3(n);
        uint mk = t ? 0xffu : 0x00ff00ffu, pl = t ? 0x00030001u : p0, ph = t ? 0x001b0009u : p0;
        uint ol = p + (t ? 24 : e < 80 ? (e & 15) : 16), oh = t ? ol : ol + 4;
        uint lo = trit4(ld32(w, ol), mk, pl), hi = trit4(ld32(w, oh), mk, ph);
        [[unroll]] for (uint i = 0; i < 8; i++) q[i] = int(((i < 4 ? lo : hi) >> (8 * (i & 3))) & 3u) - 1;
    } else if (T == 35) {  // TQ2_0: 64 bytes of 2-bit codes, f16 d at 64; value (code - 1) d
        uint e = sub * 8, j = e >> 7, l = (e >> 5) & 3, m = e & 31;
        d = ldh(w, b + 64);
        [[unroll]] for (uint i = 0; i < 8; i++) q[i] = int((u8_(w, b + 32 * j + m + i) >> (2 * l)) & 3) - 1;
    } else if (T == 40) {  // NVFP4, 4 blocks of 36: 4 UE4M3 scales, then 32 code bytes; byte 8 s + j holds values 16 s + j, 16 s + 8 + j
        uint p = b + 36 * (sub >> 3), s = (sub & 7) >> 1, sh = 4 * (sub & 1);
        d = ue4m3(u8_(w, p + s));
        U32 u = U32(uint64_t(w) + p + 4 + 8 * s);
        uvec2 v = uvec2(u.v[0], u.v[1]);
        [[unroll]] for (uint i = 0; i < 8; i++) q[i] = fp4_lut(((i < 4 ? v.x : v.y) >> (8 * (i & 3) + sh)) & 15);
    } else if (T == 39) {  // MXFP4, 8 blocks of 17: an E8M0 scale, then 16 code bytes; byte 1 + j holds values j, 16 + j
        // Blocks start at any byte, so the codes are read bytewise. The scale is halved for the doubled E2M1 values
        // (unpack_mxfp4): 2^(e - 128), with e 0 and 1 as the subnormals 2^-128 and 2^-127. A device that flushes f32
        // subnormals in arithmetic gives 0 for those two (values below 2^-123); the codes are integers here (the MMQ
        // paths dot them with 8-bit activations), so the halving cannot move into them.
        uint p = b + 17 * ib, r = l * 8, o = p + 1 + (r & 15), sh = r < 16 ? 0 : 4, e = u8_(w, p);
        d = uintBitsToFloat(e < 2 ? 0x00200000u << e : (e - 1) << 23);
        [[unroll]] for (uint i = 0; i < 8; i++) q[i] = fp4_lut((u8_(w, o + i) >> sh) & 15);
    } else {  // IQ4_XS (23), IQ4_NL (20, 8 blocks of 18)
        uint r = l * 8, o;
        iq4_at(w, b, sub, o, d);
        uvec2 v = ld8(w, o);
        [[unroll]] for (uint i = 0; i < 8; i++) q[i] = iq4_lut(((i < 4 ? v.x : v.y) >> (8 * (i & 3) + (r < 16 ? 0 : 4))) & 15);
    }
}

// qi8 with the values packed in lo, hi (calling qw_k directly for the WORDS types trips glslc's optimizer).
void qw(U8 w, uint b, uint sub, out uint lo, out uint hi, out float d, out float m) {
    if (IQG) {
        uint g0, g1, sg;
        m = 0.0;
        iq_grid(w, b, sub >> 2, sub & 3, g0, g1, sg, d);
        lo = apply_signs(g0, sg & 15); hi = apply_signs(g1, sg >> 4);
        return;
    }
    if (T == 19 || T == 29) {  // IQ1_S / IQ1_M: fast bytewise 8*trit +- 1 without scalar pack4
        uint idx; float dl; bool neg;
        iq1_sub(w, b, sub >> 2u, sub & 3u, idx, dl, neg);
        d = dl * 0.125; m = 0.0;
        uint off = neg ? 0x09090909u : 0x07070707u;
        uint64_t g = iq1s_grid[idx];
        uint q0 = ((uint(g) & 0x03030303u) + 0x01010101u) & 0x03030303u;
        uint q1 = ((uint(g >> 32u) & 0x03030303u) + 0x01010101u) & 0x03030303u;
        lo = vsub4(q0 << 3u, off);
        hi = vsub4(q1 << 3u, off);
        return;
    }
    if (T == 42) {  // Q2_0 as QI<42>: the 8 codes spread to bytes, minus 1 per byte (code 0 wraps to -1)
        uint p0 = b + 18 * (sub >> 3), q = ld16(w, p0 + 2 + 2 * (sub & 7)), c = q >> 8;
        d = ldh(w, p0); m = 0.0;
        q = (q & 3) | ((q << 6) & 0x300) | ((q << 12) & 0x30000) | ((q << 18) & 0x3000000);
        c = (c & 3) | ((c << 6) & 0x300) | ((c << 12) & 0x30000) | ((c << 18) & 0x3000000);
        lo = vsub4(q, 0x01010101u); hi = vsub4(c, 0x01010101u);
        return;
    }
#ifdef SHARED_TABLES
    if (T == 20 || T == 23) {  // two codes a table lookup
        uint o;
        m = 0.0;
        iq4_at(w, b, sub, o, d);
        uvec2 v = ld8(w, o);
        uint sh = (sub & 3) < 2 ? 0 : 4, a = (v.x >> sh) & 0x0F0F0F0Fu, c = (v.y >> sh) & 0x0F0F0F0Fu;
        lo = s_iq4[(a & 15u) | ((a >> 4) & 0xF0u)] | s_iq4[((a >> 16) & 15u) | ((a >> 20) & 0xF0u)] << 16;
        hi = s_iq4[(c & 15u) | ((c >> 4) & 0xF0u)] | s_iq4[((c >> 16) & 15u) | ((c >> 20) & 0xF0u)] << 16;
        return;
    }
    if (T == 40) {  // NVFP4: two codes a table lookup
        uint p = b + 36u * (sub >> 3u), s = (sub >> 1u) & 3u, sh = (sub & 1u) * 4u;
        m = 0.0;
        d = ue4m3(u8_(w, p + s));
        uvec2 v = ld8(w, p + 4u + 8u * s);
        uint a = (v.x >> sh) & 0x0F0F0F0Fu, c = (v.y >> sh) & 0x0F0F0F0Fu;
        lo = s_iq4[(a & 15u) | ((a >> 4u) & 0xF0u)] | s_iq4[((a >> 16u) & 15u) | ((a >> 20u) & 0xF0u)] << 16u;
        hi = s_iq4[(c & 15u) | ((c >> 4u) & 0xF0u)] | s_iq4[((c >> 16u) & 15u) | ((c >> 20u) & 0xF0u)] << 16u;
        return;
    }
#endif
    int q[8];
    qi8(w, b, sub, q, d, m);
    lo = pack4(q[0], q[1], q[2], q[3]); hi = pack4(q[4], q[5], q[6], q[7]);
}

// Shuffle within a logical 32-lane warp (works on both wave32 and wave64).
uint shfl32(uint v, uint src) { return subgroupShuffle(v, W64 ? ((gl_SubgroupInvocationID & ~31u) | src) : src); }
uint q8_w(uint w0, uint w1, uint w2, uint idx) {
    uint a = shfl32(w0, idx & 31u);
    uint b = shfl32(w1, idx & 31u);
    uint c = shfl32(w2, idx & 3u);
    return idx < 32u ? a : (idx < 64u ? b : c);
}

// Warp-cooperative super-block dequantization for GEMV (all 32 lanes of the logical warp pass the same w and b, with sub = LANE).
// `full` is true for whole 256-element super-blocks; partial tail super-blocks keep the scalar per-lane path.
// `q6k_sb` controls whether Q6_K/Q4_0 use shfl32 (false when x is cached in LDS to avoid RDNA2 LDS/bpermute contention).
void qw_sb_opt(U8 w, uint b, uint sub, bool full, bool q6k_sb, out uint lo, out uint hi, out float d, out float m) {
    if (full && T == 2 && q6k_sb) {  // Q4_0 (144 bytes = 36 uint32 words): 1.125 coalesced U32 loads/lane + uniform shfl32
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        bool off2 = (addr & 2ul) != 0ul;
        U32 wb = U32(base4);
        uint w0 = wb.v[sub];
        uint w1 = (sub < 4u || (off2 && sub == 4u)) ? wb.v[32u + sub] : 0u;
        uint w0_next = shfl32(w0, (sub + 1u) & 31u);
        uint w1_0 = shfl32(w1, 0u);
        uint w1_next = shfl32(w1, min(sub + 1u, 4u));
        uint wa = off2 ? ((w0 >> 16u) | (((sub == 31u) ? w1_0 : w0_next) << 16u)) : w0;
        uint wb_hi = off2 ? ((w1 >> 16u) | (w1_next << 16u)) : w1;
        uint ib = sub >> 2u;
        uint half_ = sub & 1u;
        uint sh = (sub & 2u) << 1u;
        bool odd = (ib & 1u) != 0u;
        uint pair_base = 9u * (ib >> 1u);
        uint dw = shfl32(wa, pair_base + (odd ? 4u : 0u));
        d = h2f(odd ? (dw >> 16u) : (dw & 0xFFFFu));
        uint k0 = pair_base + (odd ? 5u : 0u) + 2u * half_;
        uint a0 = shfl32(wa, min(k0, 31u));
        uint a1 = shfl32(wa, min(k0 + 1u, 31u));
        uint a2 = shfl32(wa, min(k0 + 2u, 31u));
        uint b0 = shfl32(wb_hi, 2u * half_);
        uint b1 = shfl32(wb_hi, 2u * half_ + 1u);
        uint v0 = (ib == 7u) ? b0 : (odd ? a0 : ((a0 >> 16u) | (a1 << 16u)));
        uint v1 = (ib == 7u) ? b1 : (odd ? a1 : ((a1 >> 16u) | (a2 << 16u)));
        lo = vsub4((v0 >> sh) & 0x0F0F0F0Fu, 0x08080808u);
        hi = vsub4((v1 >> sh) & 0x0F0F0F0Fu, 0x08080808u);
        return;
    }
#ifdef SHARED_TABLES
    if (full && T == 23) {  // IQ4_XS (136 bytes, 8-aligned): uniform header + 1 coalesced U32 load per lane (128 B qs) + LDS LUT
        m = 0.0;
        uint64_t base = uint64_t(w) + b;
        uvec2 hd = U32x2(base).v[0];
        uint cw = U32(base + 8ul).v[sub];
        uint ib = sub >> 2u, widx = 4u * ib + 2u * (sub & 1u);
        uint ls = ((hd.y >> (4u * ib)) & 15u) | (((hd.x >> (16u + 2u * ib)) & 3u) << 4u);
        d = h2f(hd.x & 0xFFFFu) * float(int(ls) - 32);
        uint vx = shfl32(cw, widx), vy = shfl32(cw, widx + 1u);
        uint sh = (sub & 3u) < 2u ? 0u : 4u;
        uint a = (vx >> sh) & 0x0F0F0F0Fu, c = (vy >> sh) & 0x0F0F0F0Fu;
        lo = s_iq4[(a & 15u) | ((a >> 4u) & 0xF0u)] | (s_iq4[((a >> 16u) & 15u) | ((a >> 20u) & 0xF0u)] << 16u);
        hi = s_iq4[(c & 15u) | ((c >> 4u) & 0xF0u)] | (s_iq4[((c >> 16u) & 15u) | ((c >> 20u) & 0xF0u)] << 16u);
        return;
    }
#endif
    if (full && (T == 12 || T == 13)) {  // Q4_K (144 B) / Q5_K (176 B), 8-aligned: uniform header + 1 coalesced U32 load per lane for qs (+ 8 words qh for Q5_K)
        uint64_t base = uint64_t(w) + b;
        U32 u = U32(base);
        uint dm = u.v[0], sc1 = u.v[1], sc2 = u.v[2], sc3 = u.v[3];
        uint j = sub >> 3u, h = (sub >> 2u) & 1u, r_w = 2u * (sub & 3u), bit = sub >> 2u;
        uint sh = 8u * (bit & 3u), sa = (sc1 >> sh) & 255u, sc = (sc2 >> sh) & 255u, se = (sc3 >> sh) & 255u;
        uint s = bit < 4u ? (sa & 63u) : ((se & 15u) | ((sa >> 6u) << 4u));
        uint mi = bit < 4u ? (sc & 63u) : ((se >> 4u) | ((sc >> 6u) << 4u));
        d = h2f(dm & 0xFFFFu) * float(s);
        m = h2f(dm >> 16u) * float(mi);
        uint qs_w = U32(base + (T == 12u ? 16ul : 48ul)).v[sub];
        uint vx = shfl32(qs_w, 8u * j + r_w), vy = shfl32(qs_w, 8u * j + r_w + 1u);
        lo = (vx >> (4u * h)) & 0x0F0F0F0Fu;
        hi = (vy >> (4u * h)) & 0x0F0F0F0Fu;
        if (T == 13u) {
            uint qh_w = sub < 8u ? U32(base + 16ul).v[sub] : 0u;
            uint qhx = shfl32(qh_w, r_w), qhy = shfl32(qh_w, r_w + 1u);
            lo |= ((qhx >> bit) & 0x01010101u) << 4u;
            hi |= ((qhy >> bit) & 0x01010101u) << 4u;
        }
        return;
    }
    if (full && T == 8) {  // Q8_0 (272 B = 68 U32 words from 2-aligned base): 2.15 coalesced U32 loads per lane + register shuffles
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        bool unal = (addr & 2ul) != 0ul;
        uint raw0 = U32(base4).v[sub];
        uint raw1 = U32(base4).v[32u + sub];
        uint raw2 = sub < 5u ? U32(base4).v[min(64u + sub, unal ? 68u : 67u)] : 0u;
        uint s0 = shfl32(raw0, min(sub + 1u, 31u)), s1_0 = shfl32(raw1, 0u);
        uint next0 = sub < 31u ? s0 : s1_0;
        uint s1 = shfl32(raw1, min(sub + 1u, 31u)), s2_0 = shfl32(raw2, 0u);
        uint next1 = sub < 31u ? s1 : s2_0;
        uint next2 = shfl32(raw2, min(sub + 1u, 4u));
        uint w0 = unal ? ((raw0 >> 16u) | (next0 << 16u)) : raw0;
        uint w1 = unal ? ((raw1 >> 16u) | (next1 << 16u)) : raw1;
        uint w2 = unal ? ((raw2 >> 16u) | (next2 << 16u)) : raw2;
        uint ib = sub >> 2u, l = sub & 3u;
        bool odd = (ib & 1u) != 0u;
        uint word_d = 17u * (ib >> 1u) + (odd ? 8u : 0u);
        uint dw = q8_w(w0, w1, w2, word_d);
        d = h2f(odd ? (dw >> 16u) : (dw & 0xFFFFu));
        uint wi = word_d + (odd ? 1u : 0u) + 2u * l;
        uint v0 = q8_w(w0, w1, w2, wi);
        uint v1 = q8_w(w0, w1, w2, wi + 1u);
        uint v2 = q8_w(w0, w1, w2, min(wi + 2u, 67u));
        lo = odd ? v0 : ((v0 >> 16u) | (v1 << 16u));
        hi = odd ? v1 : ((v1 >> 16u) | (v2 << 16u));
        return;
    }
    if (full && T == 21) {  // IQ3_S (110 B = 28 U32 words from 4-aligned base): 1 coalesced U32 load per lane + LDS grid
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        uint align_sh = uint(addr & 2ul) * 8u;
        uint raw = U32(base4).v[min(sub, 27u)];
        uint next_raw = shfl32(raw, min(sub + 1u, 27u));
        float d0 = h2f((shfl32(raw, 0u) >> align_sh) & 0xFFFFu);
        uint w32 = align_sh == 0u ? ((raw >> 16u) | (next_raw << 16u)) : next_raw;
        uint ib = sub >> 2u, l = sub & 3u;
        uint qq = (shfl32(w32, sub >> 1u) >> ((sub & 1u) * 16u)) & 0xFFFFu;
        uint hb = (shfl32(w32, 16u + (ib >> 2u)) >> (8u * (ib & 3u))) & 255u;
        uint sg = (shfl32(w32, 18u + ib) >> (8u * l)) & 255u;
        uint sc = (shfl32(w32, 26u) >> (4u * ib)) & 15u;
        d = d0 * float(1u + 2u * sc);
        uint g0 = IQ3S_GRID[(qq & 255u) | ((hb << (8u - 2u * l)) & 256u)];
        uint g1 = IQ3S_GRID[(qq >> 8u) | ((hb << (7u - 2u * l)) & 256u)];
        lo = apply_signs(g0, sg & 15u);
        hi = apply_signs(g1, sg >> 4u);
        return;
    }
    if (full && T == 19) {  // IQ1_S (50 bytes = 13 uint32 words from 4-aligned base)
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        uint align_sh = uint(addr & 2ul) * 8u;
        uint raw = sub < 13u ? U32(base4).v[sub] : 0u;
        uint next_raw = shfl32(raw, min(sub + 1u, 12u));
        float d0 = h2f((shfl32(raw, 0u) >> align_sh) & 0xFFFFu);
        uint w32 = align_sh == 0u ? ((raw >> 16u) | (next_raw << 16u)) : next_raw;
        uint ib = sub >> 2u, l = sub & 3u;
        uint q8 = (shfl32(w32, sub >> 2u) >> (8u * l)) & 255u;
        uint qh = (shfl32(w32, 8u + (ib >> 1u)) >> (16u * (ib & 1u))) & 0xFFFFu;
        d = d0 * float(2u * ((qh >> 12u) & 7u) + 1u) * 0.125;
        uint idx = q8 | (((qh >> (3u * l)) & 7u) << 8u);
        uint64_t g = iq1s_grid[idx];
        uint off = (qh & 0x8000u) != 0u ? 0x09090909u : 0x07070707u;
        uint q0 = ((uint(g) & 0x03030303u) + 0x01010101u) & 0x03030303u;
        uint q1 = ((uint(g >> 32u) & 0x03030303u) + 0x01010101u) & 0x03030303u;
        lo = vsub4(q0 << 3u, off);
        hi = vsub4(q1 << 3u, off);
        return;
    }
    if (full && T == 16) {  // IQ2_XXS (66 bytes = 17 uint32 words from 4-aligned base)
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        uint align_sh = uint(addr & 2ul) * 8u;
        uint raw = sub < 17u ? U32(base4).v[sub] : 0u;
        uint next_raw = shfl32(raw, min(sub + 1u, 16u));
        float d0 = h2f((shfl32(raw, 0u) >> align_sh) & 0xFFFFu);
        uint w32 = align_sh == 0u ? ((raw >> 16u) | (next_raw << 16u)) : next_raw;
        uint ib = sub >> 2u, l = sub & 3u;
        uint qs_b = (shfl32(w32, 2u * ib) >> (8u * l)) & 255u;
        uint aux = shfl32(w32, 2u * ib + 1u);
        uint64_t g = iq2xxs_grid[qs_b];
        uint sg = ksign((aux >> (7u * l)) & 127u);
        d = d0 * (0.5 + float(aux >> 28u)) * 0.25;
        lo = apply_signs(uint(g), sg & 15u);
        hi = apply_signs(uint(g >> 32u), sg >> 4u);
        return;
    }
    if (full && T == 11) {  // Q3_K (110 bytes = 28 uint32 words from 4-aligned base): 1 coalesced U32 load per lane + register shuffles
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        uint align_sh = uint(addr & 2ul) * 8u;
        uint raw = U32(base4).v[min(sub, 27u)];
        uint next_raw = shfl32(raw, min(sub + 1u, 27u));
        uint w32 = align_sh == 0u ? raw : ((raw >> 16) | (next_raw << 16));
        uint n = sub >> 4, j = (sub >> 2) & 3u, hw = (sub & 3u) * 2u, is = sub >> 1, hb = 4u * n + j;
        uint sc_lo_w = shfl32(w32, 24u + ((is >> 2) & 1u)), sc_hi_w = shfl32(w32, 26u);
        uint low = (sc_lo_w >> (8u * (is & 3u) + ((is & 8u) >> 1))) & 15u;
        uint hs = (sc_hi_w >> (8u * (is & 3u) + 2u * (is >> 2))) & 3u;
        d = h2f(shfl32(w32, 27u) & 0xFFFFu) * float(int(low | (hs << 4)) - 32);
        uvec2 h = uvec2(shfl32(w32, hw), shfl32(w32, hw + 1u));
        uint vw = 8u + 8u * n + hw;
        uvec2 v = uvec2(shfl32(w32, vw), shfl32(w32, vw + 1u));
        lo = vsub4(((v.x >> (2u * j)) & 0x03030303u) | ((h.x >> hb) & 0x01010101u) << 2, 0x04040404u);
        hi = vsub4(((v.y >> (2u * j)) & 0x03030303u) | ((h.y >> hb) & 0x01010101u) << 2, 0x04040404u);
        return;
    }
    if (full && q6k_sb && T == 14) {  // Q6_K (210 bytes = 53 uint32 words from 4-aligned base): 2 coalesced U32 loads per lane + register shuffles
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        uint align_sh = uint(addr & 2ul) * 8u;
        uint raw0 = U32(base4).v[sub], raw1 = U32(base4).v[min(sub + 32u, 52u)];
        // A block on a 4-byte boundary (every other one of a row) needs no realignment: the three shuffles are for the odd blocks only
        // (align_sh is the same for the whole subgroup: one row, one block).
        uint w0 = raw0, w1 = raw1;
        if (align_sh != 0u) {
            uint s0 = shfl32(raw0, min(sub + 1u, 31u)), s1 = shfl32(raw1, 0u);
            uint next0 = sub < 31u ? s0 : s1;
            uint next1 = shfl32(raw1, min(sub + 1u, 20u));
            w0 = (raw0 >> 16) | (next0 << 16);
            w1 = (raw1 >> 16) | (next1 << 16);
        }
        uint n = sub >> 4, qt = (sub >> 2) & 3u, kw = (sub & 3u) * 2u, ns = 4u * (qt >> 1), hs = 2u * qt;
        uint sc_idx = 8u * n + ((sub >> 1) & 1u) + 2u * qt;
        uint sc_w = shfl32(w1, 16u + (sc_idx >> 2));
        d = h2f(shfl32(w1, 20u) & 0xFFFFu) * float(sb(sc_w >> (8u * (sc_idx & 3u))));
        uint lw = 16u * n + (qt & 1u) * 8u + kw, hw = 8u * n + kw;
        uvec2 l = uvec2(shfl32(w0, lw), shfl32(w0, lw + 1u));
        uvec2 h = uvec2(shfl32(w1, hw), shfl32(w1, hw + 1u));
        lo = vsub4(((l.x >> ns) & 0x0F0F0F0Fu) | ((h.x >> hs) & 0x03030303u) << 4, 0x20202020u);
        hi = vsub4(((l.y >> ns) & 0x0F0F0F0Fu) | ((h.y >> hs) & 0x03030303u) << 4, 0x20202020u);
        return;
    }
    if (full && T == 18) {  // IQ3_XXS (98 bytes = 25 uint32 words from 4-aligned base): 1 coalesced U32 load per lane + LDS grid
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        uint align_sh = uint(addr & 2ul) * 8u;
        uint raw = U32(base4).v[min(sub, 24u)];
        uint next_raw = shfl32(raw, min(sub + 1u, 24u));
        float d0 = h2f((shfl32(raw, 0u) >> align_sh) & 0xFFFFu);
        uint w32 = align_sh == 0u ? ((raw >> 16) | (next_raw << 16)) : next_raw;
        uint ib = sub >> 2, l = sub & 3u;
        uint qq = (shfl32(w32, sub >> 1) >> ((sub & 1u) * 16u)) & 0xFFFFu;
        uint aux = shfl32(w32, 16u + ib);
        d = d0 * (0.5 + float(aux >> 28)) * 0.5;
        uint sg = ksign((aux >> (7u * l)) & 127u);
        uint g0 = IQ3XXS_GRID[qq & 255u], g1 = IQ3XXS_GRID[qq >> 8];
        lo = apply_signs(g0, sg & 15u); hi = apply_signs(g1, sg >> 4);
        return;
    }
    qw(w, b, sub, lo, hi, d, m);
}
void qw_sb(U8 w, uint b, uint sub, bool full, out uint lo, out uint hi, out float d, out float m) {
    qw_sb_opt(w, b, sub, full, true, lo, hi, d, m);
}

// Codebook points of trellis step t of the 4 K code bytes at o (quant::tq_points; K 8 for TQ2_T, 6 TQK6, 7 TQK7).
void tq_points(U8 w, uint o, uint K, uint t, out uint pa, out uint pb) {
    uint s;
    if (K == 8) s = u8_(w, o + ((t + 31) & 31)) << 8 | u8_(w, o + t);
    else {
        uint off = (31 - t) * K, n = 4 * K, i = off >> 3;
        s = (u8_(w, o + i) | u8_(w, o + (i + 1) % n) << 8 | u8_(w, o + (i + 2) % n) << 16) >> (off & 7);
    }
    uint x = (s & 0x7FFFu) * 0x9E3779B1u;
    pa = x >> 21; pb = (x >> 10) & 2047u;
}

// Values [8 sub, 8 sub + 8) of the super-block at byte b (deq8<T> in kernels.cu; d * q - m is the same float).
void deq8(U8 w, uint b, uint sub, out float o[8]) {
    if (T >= 144 && T <= 146) {  // TQ2_T, TQK6, TQK7: two blocks of f16 d and 32 steps of 4 values; floats only
        uint K = T == 144 ? 8 : (T == 145 ? 6 : 7), bb = b + (sub >> 4) * (2 + 4 * K), t = (sub & 15) * 2;
        float d = ldh(w, bb);
        [[unroll]] for (uint i = 0; i < 2; i++) {
            uint pa, pb;
            tq_points(w, bb + 2, K, t + i, pa, pb);
            o[4 * i] = tq_lut[2 * pa] * d; o[4 * i + 1] = tq_lut[2 * pa + 1] * d;
            o[4 * i + 2] = tq_lut[2 * pb] * d; o[4 * i + 3] = tq_lut[2 * pb + 1] * d;
        }
    } else if (T == 0) {  // F32
        uint64_t a = uint64_t(w) + uint64_t(b) + uint64_t(32u * sub);
        if ((uint(a) & 15u) == 0u) {
            vec4 v0 = F32x4(a).v[0], v1 = F32x4(a + 16ul).v[0];
            o[0] = v0.x; o[1] = v0.y; o[2] = v0.z; o[3] = v0.w;
            o[4] = v1.x; o[5] = v1.y; o[6] = v1.z; o[7] = v1.w;
        } else {
            F32 fw = F32(a);
            [[unroll]] for (uint i = 0; i < 8; i++) o[i] = fw.v[i];
        }
    } else if (T == 30) {  // BF16
        uvec4 q = U32x4(uint64_t(w) + b + 16 * sub).v[0];  // rows of BF16 start 16-aligned (cols % 8 == 0)
        [[unroll]] for (uint i = 0; i < 4; i++) { o[2 * i] = uintBitsToFloat(q[i] << 16); o[2 * i + 1] = uintBitsToFloat(q[i] & 0xFFFF0000u); }
    } else if (T == 43) {  // F8_E4M3
        uvec2 v = ld8(w, b + sub * 8u);
        [[unroll]] for (uint i = 0; i < 8; i++) o[i] = f8_e4m3_to_f32(((i < 4 ? v.x : v.y) >> (8u * (i & 3u))) & 0xFFu);
    } else if (T == 141) {  // MXFP8 (never in a file), 8 blocks of 33: an E8M0 scale 2^(e - 127), then 32 E4M3 bytes
        // Blocks start at any byte, so the values are read bytewise. e = 0 is the subnormal 2^-127.
        uint p = b + 33 * (sub >> 2), o8 = p + 1 + (sub & 3) * 8, e = u8_(w, p);
        float d = uintBitsToFloat(e == 0u ? 0x00400000u : e << 23);
        [[unroll]] for (uint i = 0; i < 8; i++) o[i] = f8_e4m3_to_f32(u8_(w, o8 + i)) * d;
    } else {
        int q[8]; float d, m;
        qi8(w, b, sub, q, d, m);
        [[unroll]] for (uint i = 0; i < 8; i++) o[i] = d * float(q[i]) - m;
    }
}
