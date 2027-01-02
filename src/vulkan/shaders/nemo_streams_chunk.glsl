layout(local_size_x = 256) in;
#include "common.glsl"
// nemo_streams and nemo_read_rows for the prompt chunks of NemoChonk.
// XH: the streams x are halves. Every value is then rounded to a half where it is stored as one or would be: the block's output, its sum with `add`, the streams, and
// the next inputs, unless eps is negative (what the head reads). UH: the block's output u and `add` come as halves. RD: reads only, no u.
// QX (READS = 1, N = 3072): the block input leaves as the int8 rows `quant_i8h` would make of it (q = o[1], a factor a row in w[1]), and its floats nowhere.
#ifdef QX
#include "hadamard.glsl"
shared float sh[3072];
shared float red[3];
#endif
#ifdef XH
// By way of its bits and a 0 that the compiler does not know: RADV drops a conversion to a half and back.
#define R16(f) U16_TO_F32(uint16_t(uint(halfBitsToUint16(float16_t(f))) | (p.n >> 31)))
#else
#define R16(f) f
#endif
#ifdef UH
#define UGET(i) U16_TO_F32(U16(uint64_t(p.u)).v[i])
#define VGET(i) U16_TO_F32(U16(uint64_t(p.add)).v[i])
#else
#define UGET(i) R16(p.u.v[i])
#define VGET(i) R16(p.add.v[i])
#endif
#ifdef XH
#define XBUF U16
#define XGET(v) U16_TO_F32(v)
#define XPUT(f) halfBitsToUint16(float16_t(f))
#else
#define XBUF F32
#define XGET(v) v
#define XPUT(f) f
#endif
// What lies between two blocks of a NemoChonk decode token (or of a few, a workgroup each), in one launch with the bits of the kernels it stands for: u += add (`add`), the
// block output of nemo_write, x'[o] = sum_i mix[o * 3 + i] x[i] + wr[o] u, on the three streams in place, and from these values, not
// read back, nemo_read's inputs of the next block or, before one with experts, of two (READS): o = rms_norm(w . x') * norm.
// Each invocation issues all its loads before it uses the first one, as nemo_read.
layout(constant_id = 1) const uint N = 3072;
layout(constant_id = 2) const uint READS = 1;
layout(constant_id = 3) const uint ADD = 0;
const uint R = (N + 255) / 256;
const bool FULL = N % 256 == 0;
#ifdef XH
#define EPS abs(p.eps)
#else
#define EPS p.eps
#endif
layout(push_constant) uniform P { XBUF x; F32 mix; F32 wr; F32 u; F32 add; F32 w[2]; F32 norm[2]; F32 o[2]; uint n; float eps; uint os[2]; } p;  // os: floats from one token's input to the next
shared float part[2][NWARPS];
void main() {
    uint t = gl_LocalInvocationID.x, tok = gl_WorkGroupID.y, xb = tok * 3 * N, ub = tok * N;
    float x[3][R], u[R], v[R], g[2][R], m[9], wr[3], w[2][3], a[2][R];
    [[unroll]] for (uint i = 0; i < 9; i++) m[i] = p.mix.v[i];
    [[unroll]] for (uint i = 0; i < 3; i++) { wr[i] = p.wr.v[i]; [[unroll]] for (uint k = 0; k < READS; k++) w[k][i] = p.w[k].v[i]; }
    [[unroll]] for (uint r = 0; r < R; r++) {
        uint i = FULL ? t + 256 * r : min(t + 256 * r, N - 1);
        [[unroll]] for (uint s = 0; s < 3; s++) x[s][r] = XGET(p.x.v[xb + s * N + i]);
#ifndef RD
        u[r] = UGET(ub + i);
        if (ADD != 0) v[r] = VGET(ub + i);
#endif
        [[unroll]] for (uint k = 0; k < READS; k++) g[k][r] = p.norm[k].v[i];
    }
#ifndef RD
    [[unroll]] for (uint r = 0; r < R; r++) {
        bool in_ = FULL || t + 256 * r < N;
        precise float ur = ADD != 0 ? R16(u[r] + v[r]) : u[r];
        float y[3];
        [[unroll]] for (uint o = 0; o < 3; o++) {
            float q = m[o * 3] * x[0][r] + m[o * 3 + 1] * x[1][r] + m[o * 3 + 2] * x[2][r];
            y[o] = R16(q + wr[o] * ur);
        }
        [[unroll]] for (uint o = 0; o < 3; o++) { x[o][r] = y[o]; if (in_) p.x.v[xb + o * N + t + 256 * r] = XPUT(y[o]); }
    }
#endif
    [[unroll]] for (uint k = 0; k < READS; k++) {
        float s = uintBitsToFloat(p.n >> 31);  // 0, but not to the compiler (nemo_read)
        [[unroll]] for (uint r = 0; r < R; r++) {
            a[k][r] = w[k][0] * x[0][r] + w[k][1] * x[1][r] + w[k][2] * x[2][r];
            if (FULL || t + 256 * r < N) s += a[k][r] * a[k][r];
        }
        s = warp_sum(s);
        if (LANE == 0) part[k][WARP] = s;
    }
    barrier();
    [[unroll]] for (uint k = 0; k < READS; k++) {
        float inv = fdiv(1.0, sqrt_(warp_sum(LANE < NWARPS ? part[k][LANE] : 0.0) / float(p.n) + EPS));
        [[unroll]] for (uint r = 0; r < R; r++) if (FULL || t + 256 * r < N) {
            float e = a[k][r] * inv * g[k][r];
#ifdef XH
            if (p.eps >= 0.0) e = R16(e);
#endif
#ifndef QX
            p.o[k].v[tok * p.os[k] + t + 256 * r] = e;
#endif
#ifdef QX
            sh[t + 256 * r] = e;
#endif
        }
    }
#ifdef QX
    barrier();
    uint at = 1024 * gl_SubgroupID + 32 * gl_SubgroupInvocationID;
    bool on = gl_SubgroupID < 3;
    vec4 h[8];
    float mx = 0.0;
    if (on) {
        [[unroll]] for (uint i = 0; i < 8; i++) h[i] = vec4(sh[at + 4 * i], sh[at + 4 * i + 1], sh[at + 4 * i + 2], sh[at + 4 * i + 3]);
        hadamard(h);
        [[unroll]] for (uint i = 0; i < 8; i++) mx = max(mx, top(h[i]));
        mx = subgroupMax(mx);
        if (gl_SubgroupInvocationID == 0) red[gl_SubgroupID] = mx;
    }
    barrier();
    if (on) {
        [[unroll]] for (uint i = 0; i < 3; i++) mx = max(mx, red[i]);
        if (at == 0) p.w[1].v[tok] = mx / 127.0;
        float f = mx > 0.0 ? 127.0 / mx : 0.0;
        U32 q = U32(uint64_t(p.o[1]) + uint64_t(tok) * 3072 + at);
        [[unroll]] for (uint i = 0; i < 8; i++) q.v[i] = pack32(i8vec4(roundEven(h[i] * f)));
    }
#endif
}
