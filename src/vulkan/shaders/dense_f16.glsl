// A BF16 (TY 1), F32 (TY 2), MXFP8 (TY 0) or Q8_0 (TY 3) matrix as the halves gemm_h_256 reads: tiles of 16 rows, in each the K steps of 16 one after another, a step 16
// rows of 16. The values are those of gemm_h and gemm_f; of Q8_0 the product of factor and code. Workgroup (x, y): tile x, columns 128 y ..; an invocation 8 adjacent
// values of a row. cols a multiple of 128. LORA: plus the matrix's adapter (dense_lora.glsl), before they become halves.
#ifdef LORA
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#endif
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
layout(local_size_x = 256) in;
#include "common.glsl"
layout(buffer_reference, std430, buffer_reference_align = 16) buffer UV4 { uvec4 v[]; };
layout(push_constant) uniform P { uint64_t w; uint64_t o; uint cols;
#ifdef LORA
    LORA
#endif
} p;
#ifdef LORA
#include "dense_lora.glsl"
#endif
uint h2(vec2 v) { return packFloat2x16(f16vec2(v)); }
vec4 e4m3(uint u) {  // gemm_h.glsl
    u &= ~((((u & 0x7F7F7F7Fu) + 0x01010101u) >> 7 & 0x01010101u) * 255u);
    uint a = (u & 0x7Fu) << 7 | (u & 0x80u) << 8 | (u & 0x7F00u) << 15 | (u & 0x8000u) << 16;
    u >>= 16;
    uint b = (u & 0x7Fu) << 7 | (u & 0x80u) << 8 | (u & 0x7F00u) << 15 | (u & 0x8000u) << 16;
    return vec4(unpackHalf2x16(a), unpackHalf2x16(b)) * 256.0;
}
void main() {
    uint t = gl_LocalInvocationID.x, r = t >> 4, col = 128 * gl_WorkGroupID.y + 8 * (t & 15);
    uint64_t row = uint64_t(16 * gl_WorkGroupID.x + r);
    vec4 a, b;
#if TY == 0
    uint64_t e = p.w + row * (p.cols / 32 * 33) + 33 * (col / 32), d = e + 1 + col % 32;
    uint sh = 8 * uint(d & 3), we = uint(U8(e).v[0]);
    U32 s = U32(d & ~uint64_t(3));
    uint w0 = s.v[0], w1 = s.v[1], w2 = sh != 0 ? s.v[2] : 0;
    if (sh != 0) { w0 = (w0 >> sh) | (w1 << (32 - sh)); w1 = (w1 >> sh) | (w2 << (32 - sh)); }
    float sc = uintBitsToFloat(we == 0u ? 0x00400000u : we << 23);
    a = e4m3(w0) * sc; b = e4m3(w1) * sc;
#elif TY == 1
    uvec4 u = UV4(p.w + 2 * (row * p.cols + col)).v[0];
    a = uintBitsToFloat(uvec4(u.x << 16, u.x & 0xFFFF0000u, u.y << 16, u.y & 0xFFFF0000u)); b = uintBitsToFloat(uvec4(u.z << 16, u.z & 0xFFFF0000u, u.w << 16, u.w & 0xFFFF0000u));
#elif TY == 3
    // Blocks of an f16 factor and 32 int8: 34 bytes, so every other one starts 2 bytes off a word.
    uint64_t e = p.w + row * (p.cols / 32 * 34) + 34 * (col / 32), d = e + 2 + col % 32;
    uint sh = 8 * uint(d & 3);
    U32 s = U32(d & ~uint64_t(3));
    uint w0 = s.v[0], w1 = s.v[1];
    if (sh != 0) { w0 = (w0 >> sh) | (w1 << (32 - sh)); w1 = (w1 >> sh) | (s.v[2] << (32 - sh)); }
    float sc = unpackHalf2x16(U32(e & ~uint64_t(3)).v[0] >> (8 * uint(e & 3))).x;
    a = sc * vec4(ivec4(w0 << 24, w0 << 16, w0 << 8, w0) >> 24); b = sc * vec4(ivec4(w1 << 24, w1 << 16, w1 << 8, w1) >> 24);
#else
    UV4 u = UV4(p.w + 4 * (row * p.cols + col)); a = uintBitsToFloat(u.v[0]); b = uintBitsToFloat(u.v[1]);
#endif
#ifdef LORA
    lora_table();
    barrier();
    lora(16 * gl_WorkGroupID.x, 128 * gl_WorkGroupID.y);
    barrier();
    [[unroll]] for (uint i = 0; i < 4; i++) { a[i] += p.ls * lora_at(r, 8 * (t & 15) + i); b[i] += p.ls * lora_at(r, 8 * (t & 15) + 4 + i); }
#endif
    UV4(p.o + 2 * (uint64_t(16 * gl_WorkGroupID.x) * p.cols + 16 * (col & ~15u) + 16 * r + (col & 15))).v[0] = uvec4(h2(a.xy), h2(a.zw), h2(b.xy), h2(b.zw));
}
