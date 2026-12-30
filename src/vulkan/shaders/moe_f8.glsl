// The routed experts' GEMM of a NemoChonk prompt chunk on 8-bit float cooperative matrices (W4A8): MXFP4 weights
// widened to E5M2 times rows that `quant_f8` rounded to E4M3, over a tile list as gemmi's (tile i: its weights, then
// first row | rows << 32, at most TB rows). A weight row's MX block scales are folded into its E5M2 values: code c of
// a block with scale exponent e goes in as E2M1(c) 2^(e - emax + 1) (emax: the row's largest exponent), exact for
// e >= emax - 16, so the whole K sum runs in the products (f32 sums) and the row's 2^(emax - 128) and the x row's
// scale s are applied once at the end; a block further below takes the float conversion (subnormal E5M2, rounded).
// An x row holds two E4M3 parts, hi (bytes 0 .. cols) and lo (cols .. 2 cols, what hi's rounding left), both
// multiplied in. act 1: y = relu(lim tanh(v / lim))^2 (NemoChonk's squared ReLU, lim <= 0 skips the clamp) as
// halves, else y = v as floats. Row r of a tile reads x row xrow[first + r] (xrow 0: first + r) and its scale
// s[that row], and writes y row first + r.
// Workgroup: TB (128, or 256 for an expert's large tiles) rows x 128 weight rows, the first 256 invocations decoding
// W; subgroup w 32 x 64 of it (2 x 4 tiles of 16 x 16 x 16), K steps of 64 (two MX blocks). One shared buffer for X
// and the decoded W: step kb stored, a barrier, step kb + 1 loaded into registers while kb's products run, a barrier
// (two buffers lower the occupancy more than they gain). Tuned on gfx1201 (RDNA4: tile shapes, waves a workgroup, K
// step, 256-row tiles from 512 rows of an expert); other devices with E4M3 x E5M2 cooperative matrices run it untuned.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_float_e4m3 : require
#extension GL_EXT_float_e5m2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#ifndef TB
#define TB 128
#endif
layout(local_size_x = 2 * TB) in;
#include "common.glsl"
layout(buffer_reference, std430, buffer_reference_align = 8) buffer U64 { uint64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer UV4 { uvec4 v[]; };
layout(push_constant) uniform P { U64 tiles; uint64_t x; F32 s; I32 xrow; F32 y; uint xs; uint ys; uint rows; uint nk; uint act; float lim; } p;
// xs: x row stride in bytes (a multiple of 16), ys: y row stride in values (a multiple of 8), nk: K steps of 64 (cols /
// 64); rows a multiple of 8. act 1 writes halves, act 0 floats.
const uint BM = TB, BN = 128, PS = 20;  // PS: a tile row in words, 64 bytes of a K step and 16 of padding
const uint NX = 2;                       // E4M3 parts of x
shared uint xa[NX * BM * PS], wb[BN * PS];
shared float rsc[BM], wsc[BN];
#ifdef WCOL
// The weights by column (`cpu_moe::mxfp4_cols`): 32 columns are an exponent a row, then the columns whole. An invocation takes four
// columns of eight rows and turns them, so that the cooperative matrix reads its rows as from the weights by row.
shared int wem[BN];
#endif
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MA coopmat<floate4m3_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MB coopmat<floate5m2_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>

// Four codes to E5M2 bits for a block d = e - emax binades below the row's largest, d >= -16; sv: 2^(15 + d) in both
// halves. A code's magnitude bits go to bits 9 .. 11 of a half (the exponent's low two, the mantissa's top: its E2M1
// value times 2^-14, the subnormal 0.5 included), two codes a word; one packed multiply scales both (zero stays zero)
// and leaves E5M2 in each half's top byte (exact: one mantissa bit). lo: the low nibbles of u's bytes, else the high
// ones; the signs ORed in.
uint e5m2x4(uint u, f16vec2 sv, bool lo) {
    uint x02 = (lo ? u << 9 : u << 5) & 0x0E000E00u, x13 = (lo ? u << 1 : u >> 3) & 0x0E000E00u;
    uint r02 = packFloat2x16(unpackFloat2x16(x02) * sv), r13 = packFloat2x16(unpackFloat2x16(x13) * sv);
    return ((r02 >> 8) & 0x00FF00FFu) | (r13 & 0xFF00FF00u) | ((lo ? u << 4 : u) & 0x80808080u);
}
#ifdef WCOL
uint e5m2x4b(uint u, f16vec2 s02, f16vec2 s13, bool lo) {
    uint x02 = (lo ? u << 9 : u << 5) & 0x0E000E00u, x13 = (lo ? u << 1 : u >> 3) & 0x0E000E00u;
    uint r02 = packFloat2x16(unpackFloat2x16(x02) * s02), r13 = packFloat2x16(unpackFloat2x16(x13) * s13);
    return ((r02 >> 8) & 0x00FF00FFu) | (r13 & 0xFF00FF00u) | ((lo ? u << 4 : u) & 0x80808080u);
}
#endif
// The same through float conversion, for any d (codes in the low nibbles).
uint e5m2x4_slow(uint u, int d) {
    vec4 v;
    for (uint j = 0; j < 4; j++) {
        uint c = (u >> (8 * j)) & 15u;
        v[j] = ldexp(float[8](0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)[c & 7u], d + 1) * ((c & 8u) != 0u ? -1.0 : 1.0);
    }
    return pack32(floate5m2BitsToUintEXT(fe5m2vec4(v)));
}

#ifdef WCOL
uint e5m2x4b_slow(uint u, ivec4 d) {
    vec4 v;
    for (uint j = 0; j < 4; j++) {
        uint c = (u >> (8 * j)) & 15u;
        v[j] = ldexp(float[8](0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)[c & 7u], d[j] + 1) * ((c & 8u) != 0u ? -1.0 : 1.0);
    }
    return pack32(floate5m2BitsToUintEXT(fe5m2vec4(v)));
}
#endif

void main() {
    uint tid = gl_LocalInvocationID.x, w = WARP, n0 = gl_WorkGroupID.x * BN, cols = p.nk * 64;
    uint64_t t = p.tiles.v[2 * gl_WorkGroupID.y + 1];
    uint64_t wt = p.tiles.v[2 * gl_WorkGroupID.y];
    uint m0 = uint(t), cnt = uint(t >> 32);
    // W: invocation (wr, wbk) decodes the 32 codes of block wbk of a step in row wr (ggml's MXFP4: 17 bytes a block,
    // its scale exponent, then byte j holding codes j and 16 + j), loaded as the 5 aligned words around it (each
    // holds a byte of the block).
    uint wr = (tid & 255) >> 1, wbk = tid & 1, rowb = cols / 32 * 17;
    bool wdec = tid < 256, wok = wdec && n0 + wr < p.rows;
    uint wo = (n0 + wr) * rowb;
    U8 w8 = U8(wt);
    U32 w32 = U32(wt);
#ifdef WCOL
    // The exponents of these 128 rows and their part of the columns, and the steps to the next 32 columns and to the next one.
    uint64_t we = wt + 128 * gl_WorkGroupID.x, wc = wt + p.rows + 64 * gl_WorkGroupID.x;
    uint block = 17 * p.rows, cstep = p.rows >> 1;
    uint ei = tid & 31, eg = (tid & 255) >> 5, ci = tid & 15, cq = (tid & 255) >> 4;
    // The rows' largest scale exponents: 32 invocations hold the 128 rows, 8 sets of them share the column groups.
    if (wdec) {
        ivec4 m = ivec4(0);
        for (uint g = eg; g < 2 * p.nk; g += 64) {
            uint v[8];
            [[unroll]] for (uint i = 0; i < 8; i++) v[i] = g + 8 * i < 2 * p.nk ? U32(we + uint64_t(g + 8 * i) * block + 4 * ei).v[0] : 0u;
            [[unroll]] for (uint i = 0; i < 8; i++) m = max(m, ivec4((uvec4(v[i]) >> uvec4(0, 8, 16, 24)) & 0xFFu));
        }
        [[unroll]] for (uint i = 0; i < 4; i++) wb[eg * 128 + 4 * ei + i] = uint(m[i]);
    }
    barrier();
    if (tid < 128) { uint m = 0; [[unroll]] for (uint i = 0; i < 8; i++) m = max(m, wb[i * 128 + tid]); wem[tid] = int(m); wsc[tid] = ldexp(1.0, int(m) - 128); }
    barrier();
#else
    // The row's largest scale exponent, over the 2 invocations of the row (adjacent lanes); 8 loads in flight at a
    // time (the scan is latency bound otherwise).
    int emax = 0;
    if (wok) for (uint b = wbk; b < 2 * p.nk; b += 16) {
        int v[8];
        [[unroll]] for (uint i = 0; i < 8; i++) v[i] = b + 2 * i < 2 * p.nk ? int(w8.v[wo + (b + 2 * i) * 17]) : 0;
        [[unroll]] for (uint i = 0; i < 8; i++) emax = max(emax, v[i]);
    }
    emax = max(emax, subgroupShuffleXor(emax, 1));
    if (wdec && wbk == 0) wsc[wr] = ldexp(1.0, emax - 128);
#endif
    // X: invocation (xr, xh) copies 32 bytes (half a step) of tile row xr, of each part.
    uint xr = tid >> 1, xh = tid & 1;
    bool xok = xr < cnt;
    uint xro = xok ? (uint64_t(p.xrow) != 0 ? uint(p.xrow.v[m0 + xr]) : m0 + xr) : 0;
    if (xh == 0) rsc[xr] = xok ? p.s.v[xro] : 0.0;
    uint64_t xb = p.x + uint64_t(xro) * p.xs + 32 * xh;
    uint bm = (w >> 1) * 32, bn = (w & 1) * 64;
    ACC c[2][4];
    [[unroll]] for (uint i = 0; i < 2; i++) [[unroll]] for (uint j = 0; j < 4; j++) c[i][j] = ACC(0.0);
    uvec4 xv[NX][2];
#ifdef WCOL
    uint ww[6];
#else
    uint ww[5], bo;
#endif
#ifdef WCOL
    #define LOADW(kb) if (wdec) { uint64_t tb = uint64_t((kb) * 2 + (cq >> 3)) * block, tg = we + tb; \
        [[unroll]] for (uint i = 0; i < 4; i++) ww[i] = U32(wc + tb + cstep * (4 * (cq & 7) + i) + 4 * ci).v[0]; \
        ww[4] = U32(tg + 4 * ci).v[0]; ww[5] = U32(tg + 64 + 4 * ci).v[0]; }
    #define STOREW() if (wdec) [[unroll]] for (uint hl = 0; hl < 2; hl++) { \
        uint r0 = 64 * hl + 4 * ci; \
        ivec4 d = ivec4((uvec4(ww[4 + hl]) >> uvec4(0, 8, 16, 24)) & 0xFFu) - ivec4(wem[r0], wem[r0 + 1], wem[r0 + 2], wem[r0 + 3]); \
        uint q[4], o = r0 * PS + cq; \
        if (all(greaterThanEqual(d, ivec4(-16)))) { \
            uvec4 h = uvec4(d + 30) << 10; \
            f16vec2 s02 = unpackFloat2x16(h.x | (h.z << 16)), s13 = unpackFloat2x16(h.y | (h.w << 16)); \
            [[unroll]] for (uint i = 0; i < 4; i++) q[i] = e5m2x4b(ww[i], s02, s13, hl == 0); \
        } else { [[unroll]] for (uint i = 0; i < 4; i++) q[i] = e5m2x4b_slow((hl == 0 ? ww[i] : ww[i] >> 4) & 0x0F0F0F0Fu, d); } \
        const uint E = 0x00FF00FFu; \
        uint a = (q[0] & E) | ((q[1] & E) << 8), b = ((q[0] >> 8) & E) | (q[1] & ~E), c2 = (q[2] & E) | ((q[3] & E) << 8), e2 = ((q[2] >> 8) & E) | (q[3] & ~E); \
        wb[o] = (a & 0xFFFFu) | (c2 << 16); wb[o + PS] = (b & 0xFFFFu) | (e2 << 16); \
        wb[o + 2 * PS] = (a >> 16) | (c2 & 0xFFFF0000u); wb[o + 3 * PS] = (b >> 16) | (e2 & 0xFFFF0000u); }
#else
    #define LOADW(kb) if (wdec) { bo = wo + ((kb) * 2 + wbk) * 17; \
        [[unroll]] for (uint i = 0; i < 5; i++) ww[i] = wok ? w32.v[bo / 4 + i] : 0u; }
    #define STOREW() \
        if (wdec) { uint sh = 8 * (bo & 3); \
        int d = int((ww[0] >> sh) & 0xFFu) - emax; \
        uint q[4]; \
        if (sh == 24) { [[unroll]] for (uint i = 0; i < 4; i++) q[i] = ww[i + 1]; } \
        else { [[unroll]] for (uint i = 0; i < 4; i++) q[i] = (ww[i] >> (sh + 8)) | (ww[i + 1] << (24 - sh)); } \
        uint o = wr * PS + 8 * wbk; \
        if (d >= -16) { f16vec2 sv = f16vec2(ldexp(1.0, 15 + d)); [[unroll]] for (uint i = 0; i < 4; i++) { wb[o + i] = e5m2x4(q[i], sv, true); wb[o + 4 + i] = e5m2x4(q[i], sv, false); } } \
        else { [[unroll]] for (uint i = 0; i < 4; i++) { wb[o + i] = e5m2x4_slow(q[i] & 0x0F0F0F0Fu, d); wb[o + 4 + i] = e5m2x4_slow((q[i] >> 4) & 0x0F0F0F0Fu, d); } } }
#endif
    // Step kb's raw bytes into registers.
    #define LOAD(kb) { \
        [[unroll]] for (uint g = 0; g < NX; g++) { \
            if (xok) { UV4 xp = UV4(xb + g * cols + (kb) * 64); xv[g][0] = xp.v[0]; xv[g][1] = xp.v[1]; } else { xv[g][0] = uvec4(0); xv[g][1] = uvec4(0); } } \
        LOADW(kb) }
    // Registers into the buffer: x bytes 32 xh .. of row xr; the block's 32 codes decoded, at byte 32 wbk of row wr.
    #define STORE() { \
        [[unroll]] for (uint g = 0; g < NX; g++) { \
            uint xo = (g * BM + xr) * PS + 8 * xh; \
            xa[xo] = xv[g][0].x; xa[xo + 1] = xv[g][0].y; xa[xo + 2] = xv[g][0].z; xa[xo + 3] = xv[g][0].w; \
            xa[xo + 4] = xv[g][1].x; xa[xo + 5] = xv[g][1].y; xa[xo + 6] = xv[g][1].z; xa[xo + 7] = xv[g][1].w; } \
        STOREW() }
    LOAD(0u);
    for (uint kb = 0; kb < p.nk; kb++) {
        STORE();
        barrier();
        if (kb + 1 < p.nk) LOAD(kb + 1);
        if (bm < cnt) [[unroll]] for (uint h = 0; h < 4; h++) {
            MB b[4];
            [[unroll]] for (uint j = 0; j < 4; j++) coopMatLoad(b[j], wb, (bn + 16 * j) * PS + 4 * h, PS, gl_CooperativeMatrixLayoutColumnMajor);
            [[unroll]] for (uint g = 0; g < NX; g++) {
                MA a[2];
                [[unroll]] for (uint i = 0; i < 2; i++) coopMatLoad(a[i], xa, (g * BM + bm + 16 * i) * PS + 4 * h, PS, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint i = 0; i < 2; i++) [[unroll]] for (uint j = 0; j < 4; j++) c[i][j] = coopMatMulAdd(a[i], b[j], c[i][j]);
            }
        }
        barrier();
    }
    if (bm >= cnt) return;
    // Each 16 x 16 sum through the subgroup's 1 KB of the (now free) X buffer, so that an invocation holds 8 adjacent
    // values of a row: scaled, the squared ReLU applied (act 1), stored as 8 halves (act 1) or floats in one go.
    uint lane = LANE, rr = lane >> 1, cc = 8 * (lane & 1), so = w * 256;
    [[unroll]] for (uint i = 0; i < 2; i++) [[unroll]] for (uint j = 0; j < 4; j++) {
        coopMatStore(c[i][j], xa, so, 16, gl_CooperativeMatrixLayoutRowMajor);
        subgroupMemoryBarrierShared();
        subgroupBarrier();
        uint r = bm + 16 * i + rr, nl = bn + 16 * j + cc, n = n0 + nl;
        float v[8];
        [[unroll]] for (uint q = 0; q < 8; q++) {
            v[q] = uintBitsToFloat(xa[so + rr * 16 + cc + q]) * (rsc[r] * wsc[nl + q]);
            if (p.act == 1) {
                if (p.lim > 0.0) v[q] = p.lim * tanh(v[q] / p.lim);
                v[q] = max(v[q], 0.0);
                v[q] = v[q] * v[q];
            }
        }
        subgroupBarrier();
        if (r >= cnt || n >= p.rows) continue;
        uint64_t o = uint64_t(m0 + r) * p.ys + n;
        if (p.act == 1) UV4(uint64_t(p.y) + 2 * o).v[0] = uvec4(packHalf2x16(vec2(v[0], v[1])), packHalf2x16(vec2(v[2], v[3])), packHalf2x16(vec2(v[4], v[5])), packHalf2x16(vec2(v[6], v[7])));
        else {
            UV4 yp = UV4(uint64_t(p.y) + 4 * o);
            yp.v[0] = floatBitsToUint(vec4(v[0], v[1], v[2], v[3]));
            yp.v[1] = floatBitsToUint(vec4(v[4], v[5], v[6], v[7]));
        }
    }
}
