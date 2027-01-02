// gemm_i8d_col for a prompt chunk of NemoChonk, the same sums: `GgmlType::MXFP8Cols` weights (layout: gemv_f8c.comp) and an x without a value below 0: uint8, a
// factor a row, nothing turned. A tile of W is read with the 16 rows in a piece and the K steps 256 bytes apart. Workgroup: 128 positions x 256 weight rows, whole
// columns of a piece of W; a subgroup 128 x 32 of it. Shared memory, K steps and results as in gemm_i8d_256.glsl. The workgroups are a row's halves of 256
// positions, and go 12 abreast (half of 3072 rows) over all positions before the next 12, so that more of W is still in the cache when it is asked for again.
// F16: results as halves, ys and y in halves.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_control_flow_attributes : require
layout(local_size_x = 256) in;
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#include "common.glsl"
layout(buffer_reference, std430, buffer_reference_align = 16) buffer UV4 { uvec4 v[]; };
layout(push_constant) uniform P { uint64_t w; uint64_t x; F32 y; F32 xs; uint nd; uint ys; uint rows; uint nk; float sc; } p;
const uint C = 256, BM = 128, BN = C, KS = 64, PS = KS / 4 + 4, XT = 8, WT = 2, XL = 256 / BM, ABR = 12, XV = 4 / XL, H = 256 / BM;
shared uint xa[2 * BM * PS];
#define ACC coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MA coopmat<uint8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MB coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MUL(a, b, c) coopMatMulAdd(b, a, c)
const int XLAY = gl_CooperativeMatrixLayoutColumnMajor, WLAY = gl_CooperativeMatrixLayoutColumnMajor;
void main() {
    uint lin = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x, ny = gl_NumWorkGroups.y;
    uint g0 = lin / (ABR * ny) * ABR, ab = min(ABR, gl_NumWorkGroups.x - g0), at = lin - g0 * ny;  // the last ones may be fewer abreast
    uint gx = g0 + at % ab, gy = at / ab;
    uint tid = gl_LocalInvocationID.x, w = WARP, cols = p.nk * KS, n0 = gx / H * BN, m0 = gy * 256u + gx % H * BM;
    uint xr = tid / XL, xh = tid % XL, bm = (w >> 3) * XT * 16, bn = (w & 7) * WT * 16;
    // Rows past the last position read it again; their results are not stored.
    uint64_t xp = p.x + uint64_t(min(m0 + xr, p.nd - 1)) * cols + KS / XL * xh;
    U32 wp = U32(p.w + uint64_t(n0) * cols + bn);
    F32 ws = F32(p.w + uint64_t(p.rows) * cols);
    ACC c[XT][WT];
    [[unroll]] for (uint i = 0; i < XT; i++) [[unroll]] for (uint j = 0; j < WT; j++) c[i][j] = ACC(0);
    uvec4 xv[XV];
    MB b[4][WT], bb[4][WT];
    #define LOADX(kb) { UV4 a = UV4(xp + KS * (kb)); [[unroll]] for (uint i = 0; i < XV; i++) xv[i] = a.v[i]; }
    #define LOADW(m, kb) [[unroll]] for (uint h = 0; h < 4; h++) [[unroll]] for (uint j = 0; j < WT; j++) \
        coopMatLoad(m[h][j], wp.v, (16 * j + C * (KS * (kb) + 16 * h)) / 4, C / 4, WLAY);
    LOADX(0u) LOADW(b, 0u)
#define PUTX(slot) [[unroll]] for (uint i = 0; i < XV; i++) { uint o = (slot) * BM * PS + xr * PS + 4 * XV * xh + 4 * i; xa[o] = xv[i].x; xa[o + 1] = xv[i].y; xa[o + 2] = xv[i].z; xa[o + 3] = xv[i].w; }
#define LOADP(m, kb) { U32 wk = U32(uint64_t(wp) + uint64_t(C * KS * (kb))); [[unroll]] for (uint h = 0; h < 4; h++) [[unroll]] for (uint j = 0; j < WT; j++) coopMatLoad(m[h][j], wk.v, 4 * j + 4 * C * h, C / 4, WLAY); }
#define STEP(kb, slot, now, next) { \
        PUTX(1 - (slot)) \
        LOADX(min((kb) + 2, p.nk - 1)) LOADP(next, min((kb) + 1, p.nk - 1)) \
        [[unroll]] for (uint h = 0; h < 4; h++) [[unroll]] for (uint i = 0; i < XT; i++) { \
            MA a; \
            coopMatLoad(a, xa, (slot) * BM * PS + (bm + 16 * i) * PS + 4 * h, PS, XLAY); \
            [[unroll]] for (uint j = 0; j < WT; j++) c[i][j] = MUL(a, now[h][j], c[i][j]); \
        } \
        barrier(); }
    PUTX(0u)
    LOADX(min(1u, p.nk - 1))
    barrier();
    for (uint kb = 0; kb < p.nk; kb += 2) { STEP(kb, 0, b, bb) STEP(kb + 1, 1, bb, b) }
    // The scales of W once, then 8 adjacent results of a row at a time.
    uint lane = LANE, rr = lane & 15, cc = 8 * (lane >> 4);
    uvec4 wk[WT][2];
    [[unroll]] for (uint j = 0; j < WT; j++) { UV4 a = UV4(uint64_t(ws) + 4 * (n0 + bn + 16 * j + cc)); wk[j][0] = a.v[0]; wk[j][1] = a.v[1]; }
#define WK(q) uintBitsToFloat(wk[j][(q) >> 2][(q) & 3])
    [[unroll]] for (uint i = 0; i < XT; i++) [[unroll]] for (uint j = 0; j < WT; j++) {
        uint r = m0 + bm + 16 * i + rr, n = n0 + bn + 16 * j + cc;
        float v[8];
        [[unroll]] for (uint q = 0; q < 8; q++) v[q] = float(c[i][j][q]);
        if (r >= p.nd) continue;
        float s = p.xs.v[r] * p.sc;
        [[unroll]] for (uint q = 0; q < 8; q++) v[q] *= s * WK(q);
#ifdef F16
        UV4(uint64_t(p.y) + 2 * (uint64_t(r) * p.ys + n)).v[0] = uvec4(packFloat2x16(f16vec2(v[0], v[1])), packFloat2x16(f16vec2(v[2], v[3])), packFloat2x16(f16vec2(v[4], v[5])), packFloat2x16(f16vec2(v[6], v[7])));
#else
        UV4 yp = UV4(uint64_t(p.y) + 4 * (uint64_t(r) * p.ys + n));
        yp.v[0] = floatBitsToUint(vec4(v[0], v[1], v[2], v[3])); yp.v[1] = floatBitsToUint(vec4(v[4], v[5], v[6], v[7]));
#endif
    }
}
