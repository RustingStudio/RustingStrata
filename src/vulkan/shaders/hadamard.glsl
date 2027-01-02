// The Hadamard matrix over 1024 values, a subgroup of 32 lanes holding 32 each, not normalized (twice it is 1024 times the values): an
// input's few large values spread over all of them, so that int8 with one factor a row loses less than half as much.
void hadamard(inout vec4 v[8]) {
    [[unroll]] for (uint i = 0; i < 8; i++) { vec4 a = v[i]; a = vec4(a.xy + a.zw, a.xy - a.zw); v[i] = vec4(a.x + a.y, a.x - a.y, a.z + a.w, a.z - a.w); }
    [[unroll]] for (uint s = 1; s < 8; s <<= 1) [[unroll]] for (uint i = 0; i < 8; i++) if ((i & s) == 0) { vec4 a = v[i], b = v[i + s]; v[i] = a + b; v[i + s] = a - b; }
    [[unroll]] for (uint s = 1; s < 32; s <<= 1) {
        float g = (gl_SubgroupInvocationID & s) == 0 ? 1.0 : -1.0;
        [[unroll]] for (uint i = 0; i < 8; i++) v[i] = fma(v[i], vec4(g), subgroupShuffleXor(v[i], s));
    }
}
float top(vec4 v) { vec4 a = abs(v); return max(max(a.x, a.y), max(a.z, a.w)); }
