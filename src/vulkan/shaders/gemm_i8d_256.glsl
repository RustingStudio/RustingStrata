// gemm_i8d for a prompt chunk of NemoChonk, the same sums: y row m = sc * W * x row m over positions 0 .. nd, the whole K sum in int32, for Q8_0, BF16 and
// `GgmlType::MXFP8Tiles` weights. x comes as int8 rows (`quant_i8h`: cols bytes, a factor a row in xs), W as `dense_i8` leaves it, both through the same
// Hadamard matrix. W: tiles of 16 rows, in each the K steps of 16 one after another, a step 16 rows of 16 bytes; a float scale a row after all of them. rows a
// multiple of 256, cols (nk steps of 64) of 128, ys of 4.
// Workgroup: 128 positions x 256 weight rows, so that two fit a compute unit; a subgroup 128 x 32 of it (8 x 2 tiles of 16 x 16 x 16). W goes from VRAM
// straight into registers, and shared memory carries only x, in two halves in turn: x of step k + 1 goes into one while the products of step k read the other,
// so a step has one barrier. The next step is always loaded (the last one once more): a load behind a branch costs 12 % of the speed on RDNA 4.
// W is the left matrix: an invocation then holds 8 adjacent results of a row (the layout `coop_layout` checks), and storing them needs no shared memory.
// ACT: the squared ReLU of relu_sqr (p.lim) on the results. F16: results as halves, rounded to nearest, ys and y in halves.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
layout(local_size_x = 256) in;
#include "common.glsl"
layout(buffer_reference, std430, buffer_reference_align = 16) buffer UV4 { uvec4 v[]; };
layout(push_constant) uniform P { uint64_t w; uint64_t x; F32 y; F32 xs; uint nd; uint ys; uint rows; uint nk; float sc;
#ifdef ACT
    float lim;
#endif
} p;
// BM positions x BN weight rows a workgroup, XT x WT tiles a subgroup; XL: lanes a row of x.
const uint BM = 128, BN = 256, KS = 64, PS = KS / 4 + 4, XT = 8, WT = 2, WG = BN / (16 * WT), XL = 256 / BM;
shared uint xa[2 * BM * PS];
#define ACC coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define MA coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MB coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MUL(a, b, c) coopMatMulAdd(b, a, c)
const int XLAY = gl_CooperativeMatrixLayoutColumnMajor, WLAY = gl_CooperativeMatrixLayoutRowMajor;
void main() {
    uint tid = gl_LocalInvocationID.x, w = WARP, cols = p.nk * KS, n0 = gl_WorkGroupID.x * BN, m0 = gl_WorkGroupID.y * BM;
    uint xr = tid / XL, xh = tid % XL, bm = w / WG * XT * 16, bn = w % WG * WT * 16;
    // Rows past the last position read it again; their results are not stored.
    uint64_t xp = p.x + uint64_t(min(m0 + xr, p.nd - 1)) * cols + KS / XL * xh;
    U32 wp = U32(p.w + uint64_t(n0 + bn) * cols);
    F32 ws = F32(p.w + uint64_t(p.rows) * cols);
    ACC c[XT][WT];
    [[unroll]] for (uint i = 0; i < XT; i++) [[unroll]] for (uint j = 0; j < WT; j++) c[i][j] = ACC(0);
    const uint XV = KS / 16 / XL;
    uvec4 xv[XV];
    MB b[4][WT], bb[4][WT];
    #define LOADX(kb) { UV4 a = UV4(xp + KS * (kb)); [[unroll]] for (uint i = 0; i < XV; i++) xv[i] = a.v[i]; }
    #define LOADW(m, kb) [[unroll]] for (uint h = 0; h < 4; h++) [[unroll]] for (uint j = 0; j < WT; j++) \
        coopMatLoad(m[h][j], wp.v, (16 * j * cols + 1024 * (kb) + 256 * h) / 4, 4, WLAY);
    LOADX(0u) LOADW(b, 0u)
#define PUTX(slot) [[unroll]] for (uint i = 0; i < XV; i++) { uint o = (slot) * BM * PS + xr * PS + 4 * XV * xh + 4 * i; xa[o] = xv[i].x; xa[o + 1] = xv[i].y; xa[o + 2] = xv[i].z; xa[o + 3] = xv[i].w; }
    PUTX(0u)
    LOADX(min(1u, p.nk - 1))
    barrier();
    // Two steps a turn (nk is even), so that the registers of W change roles without copies; W's address is one pointer a tile row, the same in a whole subgroup.
#define LOADP(m, kb) [[unroll]] for (uint j = 0; j < WT; j++) { U32 wj = U32(uint64_t(wp) + uint64_t(16 * j * cols + 1024 * (kb))); [[unroll]] for (uint h = 0; h < 4; h++) coopMatLoad(m[h][j], wj.v, 64 * h, 4, WLAY); }
#define STEP(kb, slot, now, next) { \
        PUTX(1 - (slot)) \
        LOADX(min((kb) + 2, p.nk - 1)) LOADP(next, min((kb) + 1, p.nk - 1)) \
        [[unroll]] for (uint h = 0; h < 4; h++) [[unroll]] for (uint i = 0; i < XT; i++) { \
            MA a; \
            coopMatLoad(a, xa, (slot) * BM * PS + (bm + 16 * i) * PS + 4 * h, PS, XLAY); \
            [[unroll]] for (uint j = 0; j < WT; j++) c[i][j] = MUL(a, now[h][j], c[i][j]); \
        } \
        barrier(); }
    for (uint kb = 0; kb < p.nk; kb += 2) { STEP(kb, 0, b, bb) STEP(kb + 1, 1, bb, b) }
    // The scales once, then 8 adjacent results of a row at a time.
    uint lane = LANE, rr = lane & 15, cc = 8 * (lane >> 4);
    uvec4 wk[WT][2];
    float xk[XT];
    [[unroll]] for (uint j = 0; j < WT; j++) { UV4 a = UV4(uint64_t(ws) + 4 * (n0 + bn + 16 * j + cc)); wk[j][0] = a.v[0]; wk[j][1] = a.v[1]; }
    [[unroll]] for (uint i = 0; i < XT; i++) xk[i] = p.xs.v[min(m0 + bm + 16 * i + rr, p.nd - 1)];
#define WK(q) uintBitsToFloat(wk[j][(q) >> 2][(q) & 3])
    [[unroll]] for (uint i = 0; i < XT; i++) [[unroll]] for (uint j = 0; j < WT; j++) {
        uint r = m0 + bm + 16 * i + rr, n = n0 + bn + 16 * j + cc;
        float v[8];
        [[unroll]] for (uint q = 0; q < 8; q++) v[q] = float(c[i][j][q]);
        if (r >= p.nd) continue;
        float s = xk[i] * p.sc;
        [[unroll]] for (uint q = 0; q < 8; q++) v[q] *= s * WK(q);
#ifdef ACT
        [[unroll]] for (uint q = 0; q < 8; q++) {
            float a = v[q];
            if (p.lim > 0.0) a = p.lim * tanh(a / p.lim);
            a = max(a, 0.0); v[q] = a * a;
        }
#endif
#ifdef F16
        UV4 yp = UV4(uint64_t(p.y) + 2 * (uint64_t(r) * p.ys + n));
        yp.v[0] = uvec4(packFloat2x16(f16vec2(v[0], v[1])), packFloat2x16(f16vec2(v[2], v[3])), packFloat2x16(f16vec2(v[4], v[5])), packFloat2x16(f16vec2(v[6], v[7])));
#else
        UV4 yp = UV4(uint64_t(p.y) + 4 * (uint64_t(r) * p.ys + n));
        yp.v[0] = floatBitsToUint(vec4(v[0], v[1], v[2], v[3])); yp.v[1] = floatBitsToUint(vec4(v[4], v[5], v[6], v[7]));
#endif
    }
}
