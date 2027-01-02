// What `dense_i8` and `dense_i8_lora` read the weights with.
layout(local_size_x = 256) in;
#include "common.glsl"
#include "hadamard.glsl"
layout(constant_id = 1) const uint BYCOL = 0;
layout(constant_id = 2) const uint SRC = 0;
const uint BF16 = 1, MXFP8 = 2;  // 0: Q8_0
layout(buffer_reference, std430, buffer_reference_align = 16) buffer UV4 { uvec4 v[]; };
layout(push_constant) uniform P { uint64_t w; uint64_t q; uint rows; uint cols;
#ifdef LORA
    LORA
#endif
} p;
shared float red[16 * 8];
vec4 of4(uint u) { return vec4(ivec4(u << 24, u << 16, u << 8, u) >> 24); }
// Four E4M3 (no 0x7F among them) as floats: their bits are those of a half 2^-8 times as large.
vec4 e4m3(uint u) {
    vec2 a = unpackHalf2x16(((u << 7) & 0x3F803F80u) | ((u << 8) & 0x80008000u)), b = unpackHalf2x16(((u >> 1) & 0x3F803F80u) | (u & 0x80008000u));
    return 256.0 * vec4(a.x, b.x, a.y, b.y);
}
// Block b of the row at a: its factor, and its values 4 i .. 4 i + 3. Every other block starts 2 bytes off a word.
float factor(uint64_t a, uint b) { uint o = 34 * b; return unpackHalf2x16(U32(a + (o & ~3u)).v[0] >> (8 * (o & 2)))[0]; }
uint word(uint64_t a, uint b, uint i) {
    uint o = 34 * b + 2 + 4 * i, u = U32(a + (o & ~3u)).v[0];
    return (o & 2) == 0 ? u : u >> 16 | U32(a + (o & ~3u)).v[1] << 16;
}
// Columns 4 g .. 4 g + 3 of the Q8_0 or BF16 row at a.
vec4 four(uint64_t a, uint g) {
    if (SRC == BF16) { U32 p = U32(a + 8 * g); uint u = p.v[0], v = p.v[1]; return uintBitsToFloat(uvec4(u << 16, u & 0xFFFF0000u, v << 16, v & 0xFFFF0000u)); }
    return factor(a, g >> 3) * of4(word(a, g >> 3, g & 7));
}
// The scale MXFP8 has for row r.
float scale(uint r) { return SRC == MXFP8 ? F32(p.w + uint64_t(p.rows) * p.cols).v[r] : 1.0; }
// BYCOL: columns 4 g .. 4 g + 3 of the workgroup's rows, t[c][i] rows 4 i .. 4 i + 3 of column c. wr: the first row, o: its place in the columns.
void load(uint64_t wr, uint64_t o, uint rb, uint g, out vec4 t[4][4]) {
    if (SRC == MXFP8) [[unroll]] for (uint c = 0; c < 4; c++) { uvec4 u = UV4(p.w + o + 256 * (4 * g + c)).v[0]; [[unroll]] for (uint i = 0; i < 4; i++) t[c][i] = e4m3(u[i]); }
    else [[unroll]] for (uint i = 0; i < 16; i++) { vec4 v = four(wr + i * rb, g); [[unroll]] for (uint c = 0; c < 4; c++) t[c][i >> 2][i & 3] = v[c]; }
}
