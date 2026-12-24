// gemmi for devices whose int8 cooperative matrices are 16 x 16 x 16 and laid out as RADV does on RDNA4 (coop_layout.comp checks
// it): the same int32 sums, scaled into the f32 sums in the same order and with the same roundings, so the same bits, at about twice the
// speed. An invocation decodes its elements of the weight matrix straight into registers, without shared memory. The one that holds
// column n of an accumulator also holds weight row n, so the weight's scale is in its registers too; the scales of its 8 rows of x take two
// loads. A subgroup multiplies all BM positions by 16 weight rows, so each weight is decoded once a workgroup.
// Without TILES the dense matrix `wd` over positions 0 .. nd; with it a tile list as gemmi's, whose tiles of at most 32 positions are left
// to gemmi_s_16.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_control_flow_attributes : require
layout(local_size_x = 256) in;
#define SHARED_TABLES
#include "common.glsl"
#include "deq.glsl"
layout(buffer_reference, std430, buffer_reference_align = 8) buffer UV2 { uvec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer UV4 { uvec4 v[]; };
layout(push_constant) uniform P { uint64_t tiles; uint64_t wd; uint64_t x; uint64_t xrow; F32 y; uint nd; uint ys; uint rows; uint nk; uint act; float sc; } p;  // as gemmi
const uint BM = 128, BN = 128, PX = 20;
// Values a weight scale covers, at most 32 (gemmi's KS), and the runs of them in a K step of 64.
const uint KS = T == 42 || T == 34 || T == 143 || T == 35 || T == 2 || T == 3 || T == 6 || T == 7 || T == 8 || T == 12 || T == 13 || T == 16 || T == 19 || T == 18 || T == 21 || T == 23 ? 32 : 16;
const uint RUNS = 64 / KS, FR = KS / 16;
const int I2F_BIAS = 0x4B400000;  // see gemmi.glsl
// Double buffered: x's int8 rows, its scales per 32 and, for weights with a min, its sums per run, both by run and then by row.
shared uint xq[2 * BM * PX];
shared vec4 xd[2][2][BM / 4], xsum[2][RUNS][BM / 4];

// An invocation's 32 weights of a K step: 8 in each of the 4 matrices of 16 values, with their scale and min. With KS = 32 the two
// matrices of a run hold its values 0-7 with 16-23 and 8-15 with 24-31 (x alike, see ldx), so an invocation reads 16 values in a row.
struct Weights { uvec2 q[4]; float d[4], m[4]; };
void ldw(out Weights o, U8 w, uint wh, uint kb) {
    [[unroll]] for (uint f = 0; f < 4; f++) {
        uint sub = (kb & 3) * 8 + (KS == 32 ? 4 * (f >> 1) + 2 * wh + (f & 1) : 2 * f + wh), lo, hi;
        float d, m;
        // qw takes the values of the WORDS types apart and packs them again.
        if (WORDS) qw_k(w, kb / 4 * SBB, sub, lo, hi, d, m); else qw(w, kb / 4 * SBB, sub, lo, hi, d, m);
        // nk >> 31 is 0, which the compiler does not know: it would fold the scale's f16 conversion into every product (v_fma_mix, which
        // does not pair) and take the packed weights apart across the loop.
        o.q[f] = uvec2(lo, hi); o.d[f] = uintBitsToFloat(floatBitsToUint(d) | (p.nk >> 31)); o.m[f] = m;
    }
}
// Half xh (32 int8, and the scales or the sums) of K step kb of the quant_q8 row at word xo into row xr of buffer b.
void ldx(uint xr, uint xh, uint xo, uint cols, uint kb, uint b) {
    UV4 a = UV4(p.x + 4 * (uint64_t(xo) + kb * 16 + xh * 8));
    uvec4 u = a.v[0], v = a.v[1];
    if (KS == 32) { uvec4 t = uvec4(u.xy, v.xy); v = uvec4(u.zw, v.zw); u = t; }
    uint o = (b * BM + xr) * PX + 8 * xh;
    [[unroll]] for (uint j = 0; j < 4; j++) { xq[o + j] = u[j]; xq[o + 4 + j] = v[j]; }
    if (xh == 0) {
        vec2 d = uintBitsToFloat(UV2(p.x + 4 * (uint64_t(xo) + cols / 4 + 2 * kb)).v[0]);
        xd[b][0][xr >> 2][xr & 3] = d.x; xd[b][1][xr >> 2][xr & 3] = d.y;
    } else if (MIN) {
        vec4 s = uintBitsToFloat(UV4(p.x + 4 * (uint64_t(xo) + cols / 4 + cols / 32 + 4 * kb)).v[0]);
        if (KS == 32) s = vec4(s.x + s.y, s.z + s.w, 0.0, 0.0);
        [[unroll]] for (uint j = 0; j < RUNS; j++) xsum[b][j][xr >> 2][xr & 3] = s[j];
    }
}

void main() {
    uint tid = gl_LocalInvocationID.x, cols = p.nk * 64;
#ifdef TILES
    uvec4 e = UV4(p.tiles).v[gl_WorkGroupID.y];  // the tile's weights, first position and count
    uint64_t wd = packUint2x32(e.xy);
    uint m0 = e.z, cnt = e.w;
    if (cnt <= 32) return;
#else
    uint64_t wd = p.wd;
    uint m0 = gl_WorkGroupID.y * BM, cnt = min(BM, p.nd - m0);
#endif
    // Rows past the end repeat the last one and are not written.
    uint xr = tid >> 1, xh = tid & 1, xi = m0 + min(xr, cnt - 1);
#ifdef TILES
    if (p.xrow != 0) xi = U32(p.xrow).v[xi];
#endif
    uint xo = xi * (cols + cols / 8 + cols / 4) / 4;
    // Accumulator element e is position 16 i + r8 + e and weight row n; weight element e is value 8 wh + e of that row.
    uint wh = LANE >> 4, r8 = 8 * wh, n = gl_WorkGroupID.x * BN + 16 * WARP + (LANE & 15);
    U8 wr = U8(wd + uint64_t(min(n, p.rows - 1)) * rowb(cols));
    load_tables();
    precise float acc[BM / 16][8];
    [[unroll]] for (uint i = 0; i < BM / 16; i++) [[unroll]] for (uint e = 0; e < 8; e++) acc[i][e] = 0.0;
    // Step kb + 1 is loaded while step kb's products run, as in gemmi.
    Weights w, wn;
    ldw(w, wr, wh, 0);
    ldx(xr, xh, xo, cols, 0, 0);
    for (uint kb = 0; kb < p.nk; kb++) {
        uint xb = kb & 1, nx = min(kb + 1, p.nk - 1);
        barrier();
        if (kb + 1 < p.nk) ldx(xr, xh, xo, cols, nx, xb ^ 1);
        ldw(wn, wr, wh, nx);
        [[unroll]] for (uint h = 0; h < RUNS; h++) {
            coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> a[2];
            coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b[2];
            [[unroll]] for (uint g = 0; g < FR; g++) {
                i8vec4 lo = unpack8(int(w.q[h * FR + g].x | (p.nk >> 31))), hi = unpack8(int(w.q[h * FR + g].y | (p.nk >> 31)));
                [[unroll]] for (uint e = 0; e < 4; e++) { b[g][e] = lo[e]; b[g][e + 4] = hi[e]; }
            }
            float dw = w.d[h * FR], mw = w.m[h * FR];
            [[unroll]] for (uint i = 0; i < BM / 16; i++)
#ifdef TILES
                if (16 * i < cnt)
#endif
            {
                [[unroll]] for (uint g = 0; g < FR; g++) coopMatLoad(a[g], xq, (xb * BM + 16 * i) * PX + (h * FR + g) * 4, PX, gl_CooperativeMatrixLayoutRowMajor);
                vec4 dx[2], sx[2];
                [[unroll]] for (uint e = 0; e < 2; e++) {
                    dx[e] = xd[xb][h * KS / 32][(16 * i + r8) / 4 + e];
                    if (MIN) sx[e] = xsum[xb][h][(16 * i + r8) / 4 + e];
                }
                coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> c = coopMatMulAdd(a[0], b[0],
                    coopmat<int, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(I2F_BIAS));
                if (FR == 2) c = coopMatMulAdd(a[1], b[1], c);
                [[unroll]] for (uint e = 0; e < 8; e++) {  // gemmi's scale_add
                    precise float s = dx[e >> 2][e & 3] * dw, v = intBitsToFloat(c[e]) - 12582912.0;
                    if (MIN) { precise float f = fma(v, s, -(sx[e >> 2][e & 3] * mw)); acc[i][e] = acc[i][e] + f; }
                    else acc[i][e] = fma(v, s, acc[i][e]);
                }
            }
        }
        w = wn;
    }
    if (n >= p.rows) return;
    [[unroll]] for (uint i = 0; i < BM / 16; i++) [[unroll]] for (uint e = 0; e < 8; e++) {
        uint r = 16 * i + r8 + e, o = (m0 + r) * p.ys + n;
        if (r >= cnt) continue;
        float v = acc[i][e] * p.sc;
        p.y.v[o] = p.act == 0 ? v : p.act == 1 ? silu(p.y.v[o]) * v : p.y.v[o] + v;
    }
}
