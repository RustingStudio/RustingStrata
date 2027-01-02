// gemm_h and gemm_f for a prompt chunk of NemoChonk: the same halves and the same 16 x 16 x 16 products, summed in f32 in the same order, so the same bits. W comes as
// halves (`dense_f16`) in tiles of 16 rows, in each the K steps of 16 one after another, a step 16 rows of 16 halves, and goes from VRAM straight into registers; x goes
// through two halves of shared memory in turn, 32 columns a step. Workgroup: 128 positions x 256 weight rows, so that two fit a compute unit. rows a multiple of 256,
// cols (nk steps of 64) of 64. F16: results as halves, ys and y in halves.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
layout(local_size_x = 256) in;
#include "common.glsl"
layout(buffer_reference, std430, buffer_reference_align = 16) buffer UV4 { uvec4 v[]; };
layout(push_constant) uniform P { uint64_t w; uint64_t x; F32 y; uint nd; uint xs; uint ys; uint rows; uint nk; float sc; } p;
const uint BM = 128, BN = 256, KS = 32, PS = KS / 2 + 4, XT = 8, WT = 2;
shared uint xa[2 * BM * PS];
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MX coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MW coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
void main() {
    uint tid = gl_LocalInvocationID.x, w = WARP, cols = p.nk * 64, n0 = gl_WorkGroupID.x * BN, m0 = gl_WorkGroupID.y * BM, last = 2 * p.nk - 1;
    uint xr = tid >> 1, xh = tid & 1, bn = w * 32;
    // Rows past the last position read it again; their results are not stored.
    uint64_t xp = p.x + 4 * (uint64_t(min(m0 + xr, p.nd - 1)) * p.xs + 16 * xh);
    uint64_t wp = p.w + uint64_t(n0 + bn) * (2 * cols);
    ACC c[XT][WT];
    [[unroll]] for (uint i = 0; i < XT; i++) [[unroll]] for (uint j = 0; j < WT; j++) c[i][j] = ACC(0.0);
    uvec4 xv[4];
    MW b[2][WT], bb[2][WT];
    #define LOADX(kb) { UV4 a = UV4(xp + 4 * 32 * (kb)); [[unroll]] for (uint i = 0; i < 4; i++) xv[i] = a.v[i]; }
    #define PUTX(slot) [[unroll]] for (uint i = 0; i < 4; i++) { vec4 v = uintBitsToFloat(xv[i]); uint o = (slot) * BM * PS + xr * PS + 8 * xh + 2 * i; \
        xa[o] = packFloat2x16(f16vec2(v.xy)); xa[o + 1] = packFloat2x16(f16vec2(v.zw)); }
    #define LOADW(m, kb) [[unroll]] for (uint j = 0; j < WT; j++) { U32 wj = U32(wp + uint64_t(32 * j * cols + 1024 * (kb))); [[unroll]] for (uint h = 0; h < 2; h++) \
        coopMatLoad(m[h][j], wj.v, 128 * h, 8, gl_CooperativeMatrixLayoutRowMajor); }
    #define STEP(kb, slot, now, next) { \
        PUTX(1 - (slot)) \
        LOADX(min((kb) + 2, last)) LOADW(next, min((kb) + 1, last)) \
        [[unroll]] for (uint h = 0; h < 2; h++) [[unroll]] for (uint i = 0; i < XT; i++) { \
            MX a; \
            coopMatLoad(a, xa, (slot) * BM * PS + 16 * i * PS + 8 * h, PS, gl_CooperativeMatrixLayoutColumnMajor); \
            [[unroll]] for (uint j = 0; j < WT; j++) c[i][j] = coopMatMulAdd(now[h][j], a, c[i][j]); \
        } \
        barrier(); }
    LOADX(0u) LOADW(b, 0u)
    PUTX(0u)
    LOADX(1u)
    barrier();
    for (uint kb = 0; kb < 2 * p.nk; kb += 2) { STEP(kb, 0, b, bb) STEP(kb + 1, 1, bb, b) }
    // An invocation holds 8 adjacent outputs of a row (the layout `coop_layout` checks).
    uint lane = LANE, rr = lane & 15, cc = 8 * (lane >> 4);
    [[unroll]] for (uint i = 0; i < XT; i++) [[unroll]] for (uint j = 0; j < WT; j++) {
        uint r = m0 + 16 * i + rr, n = n0 + bn + 16 * j + cc;
        if (r >= p.nd) continue;
        float v[8];
        [[unroll]] for (uint q = 0; q < 8; q++) v[q] = c[i][j][q] * p.sc;
#ifdef F16
        UV4(uint64_t(p.y) + 2 * (uint64_t(r) * p.ys + n)).v[0] = uvec4(packFloat2x16(f16vec2(v[0], v[1])), packFloat2x16(f16vec2(v[2], v[3])), packFloat2x16(f16vec2(v[4], v[5])), packFloat2x16(f16vec2(v[6], v[7])));
#else
        UV4 yp = UV4(uint64_t(p.y) + 4 * (uint64_t(r) * p.ys + n));
        yp.v[0] = floatBitsToUint(vec4(v[0], v[1], v[2], v[3])); yp.v[1] = floatBitsToUint(vec4(v[4], v[5], v[6], v[7]));
#endif
    }
}
