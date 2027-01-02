// Rows of floats, with HALVES of halves (xs counts those), to 8-bit integers for `moe_i8_up` and `gemm_i8d_col`: output row r (at q + qs r words) from input row idx[r]
// (idx 0: r) at x + xs idx[r] values, `cols` of them, rounded to nearest even after a scale that brings the largest |value| to the
// type's end; s[r] gets the factor that undoes it. mode 0: int8, 1: uint8, for rows without a value below 0. One workgroup a row; cols
// and xs multiples of 4.
layout(local_size_x = 256) in;
#include "common.glsl"
#ifdef HALVES
#define XS U32
#else
#define XS F32
#endif
layout(push_constant) uniform P { XS x; U32 q; F32 s; I32 idx; uint cols; uint xs; uint qs; uint mode; } p;
shared float red[32];

#ifdef HALVES
vec4 at4(uint o) { return vec4(unpackHalf2x16(p.x.v[o / 2]), unpackHalf2x16(p.x.v[o / 2 + 1])); }
#else
vec4 at4(uint o) { return vec4(p.x.v[o], p.x.v[o + 1], p.x.v[o + 2], p.x.v[o + 3]); }
#endif
float top(vec4 v) { vec4 a = abs(v); return max(max(a.x, a.y), max(a.z, a.w)); }

void main() {
    uint r = gl_WorkGroupID.x, tid = gl_LocalInvocationID.x;
    uint xo = (uint64_t(p.idx) != 0 ? uint(p.idx.v[r]) : r) * p.xs;
    float m = 0.0;
    for (uint c = tid; c < p.cols / 4; c += 256) m = max(m, top(at4(xo + 4 * c)));
    m = subgroupMax(m);
    if (gl_SubgroupInvocationID == 0) red[gl_SubgroupID] = m;
    barrier();
    m = 0.0;
    for (uint i = 0; i < gl_NumSubgroups; i++) m = max(m, red[i]);
    float end = p.mode == 1 ? 255.0 : 127.0, f = m > 0.0 ? end / m : 0.0;
    if (tid == 0) p.s.v[r] = m / end;
    for (uint c = tid; c < p.cols / 4; c += 256) {
        vec4 v = roundEven(at4(xo + 4 * c) * f);
        p.q.v[r * p.qs + c] = p.mode == 1 ? pack32(u8vec4(max(v, vec4(0.0)))) : pack32(i8vec4(v));
    }
}
