// The routed experts' GEMMs of a NemoChonk prompt chunk on int8 cooperative matrices, in fast mode in place of `moe_f8`: MXFP4 weights
// unpacked to int8 times rows of 8 bits, the whole K sum in int32 (at most 127 * 96 * 4096), over a tile list: a tile's weights, then its first
// row of x (a multiple of 16) | rows << 16 | first row of y << 32, at most TB rows. A code c of a block d binades below its weight row's largest
// exponent emax goes in as 16 E2M1(c) 2^d: exact for d >= -3, below that rounded.
// x and the activations lie in tile order: 16 rows x 16 bytes after one another, the rows of 16 in xs (ys) bytes each.
// The up matrix (weights by row, 768 columns): x int8 with a factor a row in s (`moe_i8_rows`), y = relu(lim tanh(v / lim))^2 (NemoChonk's squared
// ReLU, lim <= 0 skips the clamp) in uint8, each 64 values of a row over a power of two of their own that brings the largest into
// [128, 256), its exponent + 128 a byte in e (0: all zero). Rows past a tile's are written up to a multiple of 16.
// DOWN (weights by column, `cpu_moe::mxfp4_cols`, 4096 columns): x is such a y with its e, a step's exponent brought to the row's largest before it
// is stored; y = v in row order as halves, or as floats with Y32; ys in values.
// Workgroup: TB (256 or 512) rows x 128 weight rows, W the left matrix so that an invocation holds 8 adjacent outputs of a row. A subgroup multiplies
// 64 x 64 of it (4 x 4 tiles of 16 x 16 x 16), K steps of 64 (two MX blocks): step kb goes through shared memory, a barrier, step kb + 1 is
// loaded into registers while kb's products run, a barrier.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_scalar_block_layout : require
layout(local_size_x = TB) in;
#include "common.glsl"
layout(buffer_reference, std430, buffer_reference_align = 8) buffer U64 { uint64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer UV4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer UV2 { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer UV4D { uvec4 v; };
// xs: bytes of an x row, nk: K steps of 64 (cols / 64), rows: a multiple of 128.
layout(push_constant) uniform P { U64 tiles; uint64_t x; F32 s; U8 e; uint64_t y; uint xs; uint ys; uint rows; uint nk; float lim; } p;
const uint BN = 128, PS = 18;  // PS: a row in words, 64 bytes of a K step and 8 of padding
shared uint xa[TB * PS], wb[BN * PS];
shared float rsc[TB], wsc[BN];
#ifdef DOWN
shared int wem[BN];
layout(constant_id = 1) const bool Y32 = false;
#define MX coopmat<uint8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#else
#define MX coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#endif
#define MW coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define ACC coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
const int WE = 131;  // the exponents' bias and the 2^4 of the unpacked values
const uint E = 0x00FF00FFu;

// Nibble j of both halves of u to int8, each in the low byte of its half, s: 2^(15 + d). A code's magnitude at bits 9 .. 11 of a half and its sign
// at bit 15 are its E2M1 value times 2^-14; one packed multiply-add scales it and adds 192, which leaves the integer in the low bits.
uint nib(uint u, int j, f16vec2 s) { return packFloat2x16(fma(unpackFloat2x16(uint(pack32(unpack16(int(u << (12 - 4 * j))) >> int16_t(3))) & 0x8E008E00u), s, f16vec2(192.0))); }
// The low dword of b:a >> c, c at most 31, in the form the driver knows (v_alignbit).
uint shr64(uint a, uint b, uint c) { return (c & 31u) == 0u ? a : ((b << (32u - c)) | (a >> c)); }
uint mix8(uint a, uint b) { return (a & E) | ((b << 8) & ~E); }
// 2^(15 - d) for two exponents d below the row's, at most 29: smaller ones round away.
f16vec2 scale2(uint d) { return unpackFloat2x16(pack32(min(unpack16(d), u16vec2(29)) * uint16_t(64512) + uint16_t(30720))); }
uint lo16(uint a, uint b) { return pack32(u16vec2(uint16_t(a), uint16_t(b))); }
uint hi16(uint a, uint b) { return pack32(u16vec2(unpack16(a).y, unpack16(b).y)); }
// Four floats times f as bytes, to the nearest, at most 255.
uint bytes(vec4 a, float f) {
    vec4 x = fma(a, vec4(f * (256.0 / 65535.0)), vec4(127.5 / 65535.0));
    return ((packUnorm2x16(x.xz) >> 8) & E) | (packUnorm2x16(x.yw) & ~E);
}
// To the nearest: packHalf2x16 may truncate.
uint halves(vec2 a) { return packFloat2x16(f16vec2(a)); }

void main() {
    uint tid = gl_LocalInvocationID.x, w = WARP, lane = LANE, n0 = gl_WorkGroupID.x * BN;
    uint64_t wt = p.tiles.v[2 * gl_WorkGroupID.y], t = p.tiles.v[2 * gl_WorkGroupID.y + 1];
    uint m0 = uint(t) & 0xFFFFu, cnt = uint(t) >> 16, my = uint(t >> 32);
    bool dec = w < BN / 16;  // the first 256 invocations unpack W
#ifdef DOWN
    // W: an invocation four rows of each half (ci) of a column pair's two (cq): a column's 64 bytes hold rows 0 .. 63 in the low nibbles, 64 .. 127 in the high ones.
    uint block = 17 * p.rows, cstep = p.rows >> 1, ci = tid & 15, cq = (tid & 255) >> 4;
    uint og = n0 + (cq >> 3) * block + 4 * ci, ob = p.rows + n0 / 2 + (cq >> 3) * block + cstep * 4 * (cq & 7) + 4 * ci;
    uint ww[6], emp[2];
    #define LOADW(kb) { uint q = (kb) * 2 * block; \
        [[unroll]] for (uint i = 0; i < 4; i++) ww[i] = U32(wt + uint64_t(ob + q + cstep * i)).v[0]; \
        ww[4] = U32(wt + uint64_t(og + q)).v[0]; ww[5] = U32(wt + uint64_t(og + q + 64)).v[0]; }
#else
    // W: an invocation one block of a K step. bo: bit offset of its codes in the first dword. The fifth dword holds their rest, or, without an offset, the
    // exponent before them.
    uint wbk = tid & 1, wr = (tid & 255) >> 1, wo = (n0 + wr) * (p.nk * 34), ww[5], bo;
    #define LOADW(kb) { uint a = wo + ((kb) * 2 + wbk) * 17 + 1, f = a & ~3u; bo = (a & 3u) * 8; uvec4 wa = UV4D(wt + uint64_t(f)).v; \
        ww[0] = wa.x; ww[1] = wa.y; ww[2] = wa.z; ww[3] = wa.w; ww[4] = U32(wt + uint64_t(bo == 0 ? f - 4 : f + 16)).v[0]; }
#endif
    // X: an invocation a row, 64 bytes a step; rows past the tile's repeat its last one.
    uint xro = m0 + min(tid, cnt - 1), xbo = (xro >> 4) * 16 * p.xs + 16 * (xro & 15);
    bool xin = 32 * w < cnt;
    uvec4 xv[4];
    #define LOADX(kb) { UV4 xp = UV4(p.x + uint64_t(xbo + (kb) * 1024)); [[unroll]] for (uint i = 0; i < 4; i++) xv[i] = xp.v[16 * i]; }
    // Which rows a subgroup multiplies changes from workgroup to workgroup, so that a tile's empty rows do not always idle the same SIMDs.
    uint wc = (w + 2 * gl_WorkGroupID.x) % (TB / 32), bm = (wc >> 1) * 64, bn = (wc & 1) * 64;
    bool on = bm < cnt, on2 = bm + 32 < cnt;
    ACC c[4][4];
    [[unroll]] for (uint i = 0; i < 4; i++) [[unroll]] for (uint j = 0; j < 4; j++) c[i][j] = ACC(0);
    // The registers a branch may leave alone are set in its other arm too: a load counts as open there otherwise, and every use waits for all of them.
#ifdef DOWN
    // nk = 64: a row's exponents are 64 bytes from a multiple of 64.
    uint xeo = xro * p.nk, xeb = 0, ve[16]; int xem = 0;
    uvec4 xe[4]; [[unroll]] for (uint i = 0; i < 4; i++) { xe[i] = uvec4(0); if (xin) xe[i] = UV4(uint64_t(p.e) + uint64_t(xeo)).v[i]; }
    uint eg = (tid & 255) >> 5, ei = tid & 31;
    [[unroll]] for (uint i = 0; i < 16; i++) { ve[i] = 0; if (dec) ve[i] = U32(wt + uint64_t(n0 + min(eg + 8 * i, 2 * p.nk - 1) * block + 4 * ei)).v[0]; }
    #define LOAD(kb) { if (xin) { LOADX(kb) xeb = uint(U8(uint64_t(p.e) + uint64_t(xeo + (kb))).v[0]); } if (dec) { LOADW(kb) } }
    LOAD(0)
    if (xin) {
        uvec2 a = uvec2(0);
        [[unroll]] for (uint i = 0; i < 4; i++) [[unroll]] for (uint q = 0; q < 4; q++)
            a = uvec2(pack32(max(unpack16(a.x), unpack16(xe[i][q] & E))), pack32(max(unpack16(a.y), unpack16((xe[i][q] >> 8) & E))));
        u16vec2 b = max(unpack16(a.x), unpack16(a.y)); xem = int(max(b.x, b.y)); rsc[tid] = ldexp(1.0, xem - 128);
    }
    if (dec) {
        uvec2 a = uvec2(0);
        [[unroll]] for (uint i = 0; i < 16; i++) a = uvec2(pack32(max(unpack16(a.x), unpack16(ve[i] & E))), pack32(max(unpack16(a.y), unpack16((ve[i] >> 8) & E))));
        uint o = eg * 128 + 4 * ei; wb[o] = a.x & 0xFFFFu; wb[o + 1] = a.y & 0xFFFFu; wb[o + 2] = a.x >> 16; wb[o + 3] = a.y >> 16;
    }
    barrier();
    if (tid < BN) { uint m = 0; [[unroll]] for (uint i = 0; i < 8; i++) m = max(m, wb[i * 128 + tid]); wem[tid] = int(m); wsc[tid] = ldexp(1.0, int(m) - WE); }
    barrier();
    [[unroll]] for (uint h = 0; h < 2; h++) { uint r = 64 * h + 4 * ci; emp[h] = uint(wem[r] | (wem[r + 1] << 8) | (wem[r + 2] << 16) | (wem[r + 3] << 24)); }
#else
    // nk = 12: twelve exponents an invocation, a row's 24 in two.
    uint ve[12], m = 0; float sx = 0.0;
    [[unroll]] for (uint i = 0; i < 12; i++) { ve[i] = 0; if (dec) ve[i] = uint(U8(wt + uint64_t(wo + (wbk + 2 * min(i, p.nk - 1)) * 17)).v[0]); }
    #define LOAD(kb) { if (xin) { LOADX(kb) } if (dec) { LOADW(kb) } }
    if (dec) { LOADW(0) } else { [[unroll]] for (uint i = 0; i < 5; i++) ww[i] = 0; }
    if (xin) { LOADX(0) sx = p.s.v[xro]; } else { [[unroll]] for (uint i = 0; i < 4; i++) xv[i] = uvec4(0); }
    [[unroll]] for (uint i = 0; i < 12; i++) m = max(m, ve[i]);
    int emax = int(max(m, subgroupShuffleXor(m, 1)));
    if (wbk == 0 && dec) wsc[wr] = ldexp(1.0, emax - WE);
    rsc[tid] = sx;
#endif
    for (uint kb = 0; kb < p.nk; kb++) {
        if (xin) {
#ifdef DOWN
            // Bytes >> xd, rounded to the nearest.
            uint xd = xeb == 0 ? 9u : uint(min(xem - int(xeb), 9)), ma = xd > 8 ? 0u : (255u >> xd) * 0x01010101u, mr = xd > 8 || xd == 0 ? 0u : 0x01010101u, s1 = (xd - 1) & 31;
            [[unroll]] for (uint i = 0; i < 4; i++) { uvec4 v = ((xv[i] >> xd) & ma) + ((xv[i] >> s1) & mr); [[unroll]] for (uint q = 0; q < 4; q++) xa[tid * PS + 4 * i + q] = v[q]; }
#else
            [[unroll]] for (uint i = 0; i < 4; i++) [[unroll]] for (uint q = 0; q < 4; q++) xa[tid * PS + 4 * i + q] = xv[i][q];
#endif
        } else {
            [[unroll]] for (uint i = 0; i < 4; i++) xv[i] = uvec4(0);
#ifdef DOWN
            xeb = 0;
#endif
        }
        if (dec) {
#ifdef DOWN
            // Rows 0 and 1 (ab.x, ab.y) and 2 and 3 (cd) of four columns, turned before they are unpacked; the exponents of the four rows at once.
            uvec2 ab = uvec2(lo16(ww[0], ww[2]), lo16(ww[1], ww[3])), cd = uvec2(hi16(ww[0], ww[2]), hi16(ww[1], ww[3]));
            [[unroll]] for (int h = 0; h < 2; h++) {
                uint o = (64 * h + 4 * ci) * PS + cq, d = emp[h] - ww[4 + h];
                f16vec2 s02 = scale2(d & E), s13 = scale2((d >> 8) & E);
                wb[o] = mix8(nib(ab.x, h, s02.xx), nib(ab.y, h, s02.xx)); wb[o + PS] = mix8(nib(ab.x, h + 2, s13.xx), nib(ab.y, h + 2, s13.xx));
                wb[o + 2 * PS] = mix8(nib(cd.x, h, s02.yy), nib(cd.y, h, s02.yy)); wb[o + 3 * PS] = mix8(nib(cd.x, h + 2, s13.yy), nib(cd.y, h + 2, s13.yy));
            }
#else
            uint o = wr * PS + 8 * wbk;
            f16vec2 sv = unpackFloat2x16(uint(max(int(((bo == 0 ? ww[4] : ww[0]) >> ((bo - 8) & 31)) & 0xFFu) - emax, -29) + 30) << 10).xx;
            [[unroll]] for (uint i = 0; i < 4; i++) {
                uint q = shr64(ww[i], ww[i + 1], bo);
                wb[o + i] = mix8(nib(q, 0, sv), nib(q, 2, sv)); wb[o + 4 + i] = mix8(nib(q, 1, sv), nib(q, 3, sv));
            }
#endif
        } else { [[unroll]] for (uint i = 0; i < ww.length(); i++) ww[i] = 0; }
        barrier();
        uint nx = min(kb + 1, p.nk - 1);
        LOAD(nx)
        if (on) [[unroll]] for (uint h = 0; h < 4; h++) {
            MW a[4];
            [[unroll]] for (uint j = 0; j < 4; j++) coopMatLoad(a[j], wb, (bn + 16 * j) * PS + 4 * h, PS, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint g = 0; g < 4; g += 2) if (g == 0 || on2) {
                MX b[2];
                [[unroll]] for (uint i = 0; i < 2; i++) coopMatLoad(b[i], xa, (bm + 16 * (g + i)) * PS + 4 * h, PS, gl_CooperativeMatrixLayoutColumnMajor);
                [[unroll]] for (uint i = 0; i < 2; i++) [[unroll]] for (uint j = 0; j < 4; j++) c[g + i][j] = coopMatMulAdd(a[j], b[i], c[g + i][j]);
            }
        }
        barrier();
    }
    if (!on) return;
    // Element e of c[i][j]: output 16 j + 8 (lane / 16) + e of row 16 i + lane % 16.
    uint wh = lane >> 4, no = bn + 8 * wh;
    float ws[4][8];
    [[unroll]] for (uint j = 0; j < 4; j++) [[unroll]] for (uint q = 0; q < 8; q++) ws[j][q] = wsc[no + 16 * j + q];
    [[unroll]] for (uint i = 0; i < 4; i++) {
        uint r = bm + 16 * i + (lane & 15);
        if (bm + 16 * i >= cnt) break;
        float s = rsc[r];
#ifndef DOWN
        if (p.lim > 0.0) s *= 2.8853900817779268 / p.lim;  // 2 / (ln 2 lim)
#endif
        vec4 v[4][2];
        [[unroll]] for (uint j = 0; j < 4; j++) [[unroll]] for (uint q = 0; q < 8; q++) v[j][q >> 2][q & 3] = float(c[i][j][q]) * (s * ws[j][q]);
#ifdef DOWN
        if (r >= cnt) continue;
        [[unroll]] for (uint j = 0; j < 4; j++) {
            uint64_t o = (my + r) * p.ys + n0 + no + 16 * j;
            if (Y32) { UV4 yp = UV4(p.y + 4 * o); yp.v[0] = floatBitsToUint(v[j][0]); yp.v[1] = floatBitsToUint(v[j][1]); }
            else UV4(p.y + 2 * o).v[0] = uvec4(halves(v[j][0].xy), halves(v[j][0].zw), halves(v[j][1].xy), halves(v[j][1].zw));
        }
#else
        float m = 0.0, l2 = p.lim > 0.0 ? p.lim * p.lim : 1.0;
        [[unroll]] for (uint j = 0; j < 4; j++) [[unroll]] for (uint q = 0; q < 2; q++) {
            vec4 a = v[j][q];
            if (p.lim > 0.0) a = fma(1.0 / (exp2(a) + 1.0), vec4(-2.0), vec4(1.0));  // tanh(v / lim)
            a = max(a, vec4(0.0));
            a *= a;
            v[j][q] = a;
            m = max(m, max(max(a.x, a.y), max(a.z, a.w)));
        }
        m = max(m, subgroupShuffleXor(m, 16)) * l2;
        int ex = 0;
        if (m > 0.0) frexp(m, ex);
        int b = m > 0.0 ? clamp(120 + ex, 1, 255) : 0;
        float f = m > 0.0 ? ldexp(1.0, 128 - b) * l2 : 0.0;
        if (wh == 0) U8(uint64_t(p.e) + uint64_t((m0 + r) * (p.rows / 64) + (n0 + bn) / 64)).v[0] = uint8_t(b);
        [[unroll]] for (uint j = 0; j < 4; j++)
            UV2(p.y + uint64_t((m0 + bm + 16 * i) * p.ys + 16 * (n0 + bn + 16 * j) + 16 * (lane & 15) + 8 * wh)).v[0] = uvec2(bytes(v[j][0], f), bytes(v[j][1], f));
#endif
    }
}
