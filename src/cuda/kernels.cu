// Decode-path kernels. Dequant ports of src/quant/mod.rs (from llama.cpp ggml-quants.c, MIT License, ggml authors).
// Tables (iq2xs_grid, iq3xxs_grid, ksigns_iq2xs, kvalues_iq4nl, tq_lut) are prepended by src/cuda/mod.rs.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define TURBO(MODE) ((MODE) >= 4 && (MODE) < 7)

// Pascal (sm_60 to sm_62): no tensor cores, no `__nanosleep`, and 48 KB of shared memory a block. 1 in `#if` and
// in code alike (the `defined` form only works in a `#if`).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600 && __CUDA_ARCH__ < 700
#define STRATA_PASCAL 1
#else
#define STRATA_PASCAL 0
#endif
// The mailbox waits sleep on the clock there; Volta and later have the instruction.
#if STRATA_PASCAL
__device__ __forceinline__ void strata_nanosleep(unsigned int ns) {
    long long t0 = clock64(), d = ns + ns / 2;  // cycles; Pascal clocks at 1.5 GHz or less, so the wait is at least ns
    while (clock64() - t0 < d) {}
}
#else
__device__ __forceinline__ void strata_nanosleep(unsigned int ns) { __nanosleep(ns); }
#endif

#if STRATA_HIP
// AMD: the ISA converts f16 in one instruction, the compiler emits it for these.
__device__ __forceinline__ float h2f(u16 h) { return (float)*(const _Float16*)&h; }
__device__ __forceinline__ u16 f2h(float f) { _Float16 x = (_Float16)f; return *(const u16*)&x; }
#else
__device__ __forceinline__ float h2f(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
__device__ __forceinline__ u16 f2h(float f) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
#endif
__device__ __forceinline__ float2 ink_h2f2(unsigned w) { return make_float2(h2f((u16)(w & 0xFFFFu)), h2f((u16)(w >> 16))); }
__device__ __forceinline__ u32 ld16(const u8* p) { return *(const u16*)p; }  // 2-aligned only (every quant field is)
__device__ __forceinline__ u32 ld32(const u8* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((u32)p[3] << 24); }
__device__ __forceinline__ float ldh(const u8* p) { return h2f((u16)ld16(p)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

#if STRATA_HIP
// HIP: the xor reductions are written out (offsets 16, 8, 4, 2, 1, the CUDA loops' order) so xor_lanes<M> gets its mask
// as a template argument: DPP / v_permlanex16 instead of ds_bpermute, and no runtime dispatch.
#define STRATA_XOR_REDUCE(T, v, OP) \
    v = OP(v, xor_lanes<16>(v)); v = OP(v, xor_lanes<8>(v)); v = OP(v, xor_lanes<4>(v)); v = OP(v, xor_lanes<2>(v)); v = OP(v, xor_lanes<1>(v))
#define STRATA_ADD(a, b) ((a) + (b))
__device__ __forceinline__ float warp_sum(float v) { STRATA_XOR_REDUCE(float, v, STRATA_ADD); return v; }
__device__ __forceinline__ float warp_max(float v) { STRATA_XOR_REDUCE(float, v, fmaxf); return v; }
__device__ __forceinline__ unsigned warp_max_u(unsigned v) { STRATA_XOR_REDUCE(unsigned, v, max); return v; }
__device__ __forceinline__ unsigned warp_min_u(unsigned v) { STRATA_XOR_REDUCE(unsigned, v, min); return v; }
__device__ __forceinline__ float warp_min(float v) { STRATA_XOR_REDUCE(float, v, fminf); return v; }
#else
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
// Unsigned integer forms of warp_max (__reduce_max_sync/__reduce_min_sync need sm_80; the shuffles run on sm_70+).
__device__ __forceinline__ unsigned warp_max_u(unsigned v) {
    for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
__device__ __forceinline__ unsigned warp_min_u(unsigned v) {
    for (int o = 16; o > 0; o >>= 1) v = min(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
#endif
// Sum over the whole block; every thread gets the result. blockDim.x must be a multiple of 32.
__device__ float block_sum(float v) {
    __shared__ float s[32];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) s[w] = v;
    __syncthreads();
    v = lane < nw ? s[lane] : 0.0f;
    return warp_sum(v);
}

// ---- dequant: 8 values [8*sub, 8*sub+8) of a 256-element super-block ----

// Max over the whole block; every thread gets the result. blockDim.x must be a multiple of 32.
__device__ float block_max(float v) {
    __shared__ float s[32];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) s[w] = v;
    __syncthreads();
    return warp_max(lane < nw ? s[lane] : -3.0e38f);
}

template <int T> __device__ void deq8(const u8* b, int sub, float* o);

template <> __device__ __forceinline__ void deq8<0>(const u8* b, int sub, float* o) {  // F32
    const float4* f = (const float4*)b + 2 * sub;  // 16-byte loads: rows are 1024-byte multiples
    float4 a = f[0], c = f[1];
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = c.x; o[5] = c.y; o[6] = c.z; o[7] = c.w;
}
template <> __device__ __forceinline__ void deq8<30>(const u8* b, int sub, float* o) {  // BF16
    uint4 q = *(const uint4*)(b + 16 * sub);  // one 16-byte load: rows are 16-byte multiples (cols % 8 == 0)
    u32 w[4] = {q.x, q.y, q.z, q.w};
    for (int i = 0; i < 4; i++) { o[2 * i] = __uint_as_float(w[i] << 16); o[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u); }
}
__device__ __forceinline__ float f8_e4m3_to_f32(u8 x) {
    u32 ax = x & 0x7Fu;
    if (ax == 0 || ax == 0x7Fu) return 0.0f;
    u32 exp = ax >> 3, man = ax & 7u;
    float mag = exp == 0 ? (float)man * (1.0f / 512.0f) : __uint_as_float(((exp + 120u) << 23) | (man << 20));
    return (x & 0x80u) ? -mag : mag;
}
template <> __device__ __forceinline__ void deq8<43>(const u8* b, int sub, float* o) {  // F8_E4M3
    const u8* p = b + 8 * sub;
    for (int i = 0; i < 8; i++) o[i] = f8_e4m3_to_f32(p[i]);
}
template <> __device__ __forceinline__ void deq8<8>(const u8* b, int sub, float* o) {  // Q8_0, 8 blocks of 34
    const u8* p = b + 34 * (sub >> 2);
    float d = ldh(p);
    const signed char* q = (const signed char*)p + 2 + (sub & 3) * 8;
    for (int i = 0; i < 8; i++) o[i] = (float)q[i] * d;
}
template <> __device__ __forceinline__ void deq8<10>(const u8* b, int sub, float* o) {  // Q2_K
    int e = sub * 8, n = e >> 7, r = e & 127, j = r >> 5, r2 = r & 31;
    u8 s = b[n * 8 + j * 2 + (r2 >> 4)];
    float dl = ldh(b + 80) * (float)(s & 0xF), ml = ldh(b + 82) * (float)(s >> 4);
    const u8* q = b + 16 + 32 * n + r2;
    for (int i = 0; i < 8; i++) o[i] = dl * (float)((q[i] >> (2 * j)) & 3) - ml;
}
template <> __device__ __forceinline__ void deq8<11>(const u8* b, int sub, float* o) {  // Q3_K
    int e = sub * 8, n = e >> 7, r = e & 127, j = r >> 5, i0 = r & 31, is = n * 8 + j * 2 + (i0 >> 4);
    const u8* sc = b + 96;
    int low = is < 8 ? (sc[is] & 0xF) : (sc[is - 8] >> 4);
    int hi = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
    float dl = ldh(b + 108) * (float)((low | (hi << 4)) - 32);
    u8 m = 1 << (n * 4 + j);
    for (int i = 0; i < 8; i++) {
        int qi = i0 + i;
        int v = ((b[32 + 32 * n + qi] >> (2 * j)) & 3) - ((b[qi] & m) ? 0 : 4);
        o[i] = dl * (float)v;
    }
}
__device__ __forceinline__ void scale_min_k4(int j, const u8* q, int& s, int& m) {
    if (j < 4) { s = q[j] & 63; m = q[j + 4] & 63; }
    else { s = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
template <> __device__ __forceinline__ void deq8<12>(const u8* b, int sub, float* o) {  // Q4_K
    int e = sub * 8, j = e >> 6, hi = (e >> 5) & 1, l = e & 31, s, m;
    scale_min_k4(2 * j + hi, b + 4, s, m);
    float d = ldh(b) * (float)s, mn = ldh(b + 2) * (float)m;
    const u8* q = b + 16 + 32 * j + l;
    for (int i = 0; i < 8; i++) o[i] = d * (float)(hi ? q[i] >> 4 : q[i] & 0xF) - mn;
}
template <> __device__ __forceinline__ void deq8<13>(const u8* b, int sub, float* o) {  // Q5_K
    int e = sub * 8, j = e >> 6, hi = (e >> 5) & 1, l = e & 31, s, m;
    scale_min_k4(2 * j + hi, b + 4, s, m);
    float d = ldh(b) * (float)s, mn = ldh(b + 2) * (float)m;
    const u8* qh = b + 16 + l;
    const u8* q = b + 48 + 32 * j + l;
    u8 bit = 1 << (2 * j + hi);
    for (int i = 0; i < 8; i++)
        o[i] = d * ((float)(hi ? q[i] >> 4 : q[i] & 0xF) + ((qh[i] & bit) ? 16.0f : 0.0f)) - mn;
}
template <> __device__ __forceinline__ void deq8<14>(const u8* b, int sub, float* o) {  // Q6_K
    int e = sub * 8, n = e >> 7, r = e & 127, qt = r >> 5, l = r & 31;
    const u8* ql = b + 64 * n;
    const u8* qh = b + 128 + 32 * n;
    float d = ldh(b + 208) * (float)((const signed char*)b)[192 + 8 * n + (l >> 4) + 2 * qt];
    for (int i = 0; i < 8; i++) {
        int li = l + i, q;
        switch (qt) {
            case 0: q = (ql[li] & 0xF) | ((qh[li] & 3) << 4); break;
            case 1: q = (ql[li + 32] & 0xF) | (((qh[li] >> 2) & 3) << 4); break;
            case 2: q = (ql[li] >> 4) | (((qh[li] >> 4) & 3) << 4); break;
            default: q = (ql[li + 32] >> 4) | (((qh[li] >> 6) & 3) << 4); break;
        }
        o[i] = d * (float)(q - 32);
    }
}
// IQ1_S / IQ1_M: grid bytes are -1, 0, 1 and the sub-block offset is +-1/8 (IQ1S_DELTA).
__device__ __forceinline__ void iq1_sub(const u8* b, int ib, int l, int& idx, float& dl, bool& neg) {
    // IQ1_M: d is split over the top nibbles of the four scale words.
    u32 s0 = ld16(b + 48), s1 = ld16(b + 50), s2 = ld16(b + 52), s3 = ld16(b + 54);
    float d = h2f((u16)((s0 >> 12) | ((s1 >> 8) & 0xF0) | ((s2 >> 4) & 0xF00) | (s3 & 0xF000)));
    u32 sc = ld16(b + 48 + 2 * (ib / 2)), qh = b[32 + 2 * ib + l / 2] >> (4 * (l & 1));
    dl = d * (float)(2 * ((sc >> (6 * (ib & 1) + 3 * (l >> 1))) & 7) + 1);
    idx = b[4 * ib + l] | ((qh & 7) << 8);
    neg = qh & 8;
}
__device__ __forceinline__ void iq1s_sub(const u8* b, int ib, int l, int& idx, float& dl, bool& neg) {
    u32 qh = ld16(b + 34 + 2 * ib);
    dl = ldh(b) * (float)(2 * ((qh >> 12) & 7) + 1);
    idx = b[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8);
    neg = qh & 0x8000;
}
template <int T> __device__ __forceinline__ void deq8_iq1(const u8* b, int sub, float* o) {
    int idx; float dl; bool neg;
    if (T == 19) iq1s_sub(b, sub >> 2, sub & 3, idx, dl, neg); else iq1_sub(b, sub >> 2, sub & 3, idx, dl, neg);
    u64 g = iq1s_grid[idx];
    for (int j = 0; j < 8; j++) o[j] = dl * ((float)(signed char)(g >> (8 * j)) + (neg ? -0.125f : 0.125f));
}
template <> __device__ __forceinline__ void deq8<19>(const u8* b, int sub, float* o) { deq8_iq1<19>(b, sub, o); }  // IQ1_S
template <> __device__ __forceinline__ void deq8<29>(const u8* b, int sub, float* o) { deq8_iq1<29>(b, sub, o); }  // IQ1_M
template <> __device__ __forceinline__ void deq8<16>(const u8* b, int sub, float* o) {  // IQ2_XXS
    int ib = sub >> 2, l = sub & 3;
    u32 aux = ld16(b + 6 + 8 * ib) | (ld16(b + 8 + 8 * ib) << 16);
    u64 g = iq2xxs_grid[b[2 + 8 * ib + l]];
    u8 sg = ksigns_iq2xs[(aux >> (7 * l)) & 127];
    float db = ldh(b) * (0.5f + (float)(aux >> 28)) * 0.25f;
    for (int j = 0; j < 8; j++) o[j] = db * (float)((g >> (8 * j)) & 0xFF) * ((sg >> j) & 1 ? -1.0f : 1.0f);
}
template <> __device__ __forceinline__ void deq8<22>(const u8* b, int sub, float* o) {  // IQ2_S
    int ib = sub >> 2, l = sub & 3;
    u64 g = iq2s_grid[b[2 + 4 * ib + l] | ((b[66 + ib] << (8 - 2 * l)) & 0x300)];
    u8 sg = b[34 + 4 * ib + l], sc = b[74 + ib];
    float db = ldh(b) * (0.5f + (float)(l < 2 ? sc & 0xF : sc >> 4)) * 0.25f;
    for (int j = 0; j < 8; j++) o[j] = db * (float)((g >> (8 * j)) & 0xFF) * ((sg >> j) & 1 ? -1.0f : 1.0f);
}
template <> __device__ __forceinline__ void deq8<17>(const u8* b, int sub, float* o) {  // IQ2_XS
    int ib = sub >> 2, l = sub & 3;
    u32 q = ld16(b + 2 + 2 * (4 * ib + l));
    u64 g = iq2xs_grid[q & 511];
    u8 sg = ksigns_iq2xs[q >> 9], sc = b[66 + ib];
    float db = ldh(b) * (0.5f + (float)(l < 2 ? sc & 0xF : sc >> 4)) * 0.25f;
    for (int j = 0; j < 8; j++) o[j] = db * (float)((g >> (8 * j)) & 0xFF) * ((sg >> j) & 1 ? -1.0f : 1.0f);
}
template <> __device__ __forceinline__ void deq8<18>(const u8* b, int sub, float* o) {  // IQ3_XXS
    int ib = sub >> 2, l = sub & 3;
    u32 aux = ld32(b + 66 + 4 * ib);
    float db = ldh(b) * (0.5f + (float)(aux >> 28)) * 0.5f;
    u8 sg = ksigns_iq2xs[(aux >> (7 * l)) & 127];
    u32 g1 = iq3xxs_grid[b[2 + 8 * ib + 2 * l]], g2 = iq3xxs_grid[b[3 + 8 * ib + 2 * l]];
    for (int j = 0; j < 4; j++) {
        o[j] = db * (float)((g1 >> (8 * j)) & 0xFF) * ((sg >> j) & 1 ? -1.0f : 1.0f);
        o[j + 4] = db * (float)((g2 >> (8 * j)) & 0xFF) * ((sg >> (j + 4)) & 1 ? -1.0f : 1.0f);
    }
}
template <> __device__ __forceinline__ void deq8<21>(const u8* b, int sub, float* o) {  // IQ3_S
    int ib = sub >> 2, l = sub & 3;
    u32 hb = b[66 + ib], sg = b[74 + 4 * ib + l];
    float db = ldh(b) * (float)(1 + 2 * ((b[106 + ib / 2] >> (4 * (ib & 1))) & 0xF));
    u32 g1 = iq3s_grid[b[2 + 8 * ib + 2 * l] | ((hb << (8 - 2 * l)) & 256)], g2 = iq3s_grid[b[3 + 8 * ib + 2 * l] | ((hb << (7 - 2 * l)) & 256)];
    for (int j = 0; j < 4; j++) {
        o[j] = db * (float)((g1 >> (8 * j)) & 0xFF) * ((sg >> j) & 1 ? -1.0f : 1.0f);
        o[j + 4] = db * (float)((g2 >> (8 * j)) & 0xFF) * ((sg >> (j + 4)) & 1 ? -1.0f : 1.0f);
    }
}
template <> __device__ __forceinline__ void deq8<23>(const u8* b, int sub, float* o) {  // IQ4_XS
    int ib = sub >> 2, r = (sub & 3) * 8;
    u32 sh = ld16(b + 2);
    int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
    float dl = ldh(b) * (float)(ls - 32);
    const u8* q = b + 8 + 16 * ib + (r & 15);
    for (int i = 0; i < 8; i++) o[i] = dl * (float)kvalues_iq4nl[r < 16 ? q[i] & 0xF : q[i] >> 4];
}
template <> __device__ __forceinline__ void deq8<20>(const u8* b, int sub, float* o) {  // IQ4_NL, 8 blocks of 18
    const u8* p = b + 18 * (sub >> 2);
    int r = (sub & 3) * 8;
    float d = ldh(p);
    const u8* q = p + 2 + (r & 15);
    for (int i = 0; i < 8; i++) o[i] = d * (float)kvalues_iq4nl[r < 16 ? q[i] & 0xF : q[i] >> 4];
}
// Q4_1 / Q5_1, 8 blocks of 20 / 24 per 256: f16 d, f16 m, (Q5_1: u32 qh,) 16 bytes of nibbles; element j of a block is the
// low nibble of byte j (j < 16) or the high nibble of byte j - 16, plus 16 for bit j of qh; value d q + m.
template <int T> __device__ __forceinline__ const u8* q41_blk(const u8* b, int sub, int& r) {
    r = (sub & 3) * 8;
    return b + (T == 3 ? 20 : 24) * (sub >> 2);
}
template <int T> __device__ __forceinline__ void deq8_q41(const u8* b, int sub, float* o) {
    int r; const u8* p = q41_blk<T>(b, sub, r);
    float d = ldh(p), m = ldh(p + 2);
    u32 qh = T == 7 ? ld32(p + 4) >> r : 0;
    const u8* q = p + (T == 3 ? 4 : 8) + (r & 15);
    for (int i = 0; i < 8; i++) o[i] = d * (float)((r < 16 ? q[i] & 0xF : q[i] >> 4) | (((qh >> i) & 1) << 4)) + m;
}
template <> __device__ __forceinline__ void deq8<3>(const u8* b, int sub, float* o) { deq8_q41<3>(b, sub, o); }  // Q4_1
template <> __device__ __forceinline__ void deq8<7>(const u8* b, int sub, float* o) { deq8_q41<7>(b, sub, o); }  // Q5_1
// Q2_0, 4 blocks of 18 per 256: f16 d, then 2-bit codes (value j at bits 2 (j % 4) of byte j / 4), value (code - 1) d.
__device__ __forceinline__ u32 q2_0_codes(const u8* b, int sub, float& d) {
    const u8* p = b + 18 * (sub >> 3);
    d = ldh(p);
    return ld16(p + 2 + 2 * (sub & 7));
}
template <> __device__ __forceinline__ void deq8<42>(const u8* b, int sub, float* o) {
    float d; u32 q = q2_0_codes(b, sub, d);
    for (int i = 0; i < 8; i++) o[i] = d * (float)((int)((q >> 2 * i) & 3) - 1);
}
// TQ1_0, 54 bytes: qs[48] five base-3 trits a byte (element 32 n + m from trit n of byte m for 0..160, element
// 160 + 16 n + m from bytes 32..48), qh[4] four trits a byte (element 240 + 4 n + j from trit n of byte 48 + j), d.
// 3^n from a packed constant: a local array indexed by a runtime n went to local memory (gemv_ptq1_0 at 0.4 ms
// a 2048 x 6144 matrix on an RTX 3060).
__device__ __forceinline__ int tq1_trit(u8 v, int n) {
    u8 p = (u8)(0x511B090301ull >> (8 * n));
    return (int)(((u16)(u8)(v * p) * 3) >> 8) - 1;
}
__device__ __forceinline__ void tq1_vals(const u8* b, int sub, int* q) {
    int e = sub * 8;
    if (e < 160) {
        int n = e >> 5, m = e & 31;
        for (int i = 0; i < 8; i++) q[i] = tq1_trit(b[m + i], n);
    } else if (e < 240) {
        int r = e - 160, n = r >> 4, m = r & 15;
        for (int i = 0; i < 8; i++) q[i] = tq1_trit(b[32 + m + i], n);
    } else {
        int r = e - 240;
        for (int i = 0; i < 8; i++) { int li = r + i; q[i] = tq1_trit(b[48 + (li & 3)], li >> 2); }
    }
}
template <> __device__ __forceinline__ void deq8<34>(const u8* b, int sub, float* o) {  // TQ1_0
    int q[8]; tq1_vals(b, sub, q); float d = ldh(b + 52);
    for (int i = 0; i < 8; i++) o[i] = d * (float)q[i];
}
// PTQ1_0 (Ternary Bonsai), a super-block of two 28-byte blocks of 128: qs[24] five trits a byte (element 16 n + m
// from trit n of byte m for 0..80, element 80 + 8 n + m from bytes 16..24), qh[2] four trits a byte (element
// 120 + 2 n + j from trit n of byte 24 + j), d. Trits as TQ1_0. Returns the block's d.
__device__ __forceinline__ float ptq1_vals(const u8* b, int sub, int* q) {
    b += (sub >> 4) * 28;
    int e = (sub & 15) * 8;
    if (e < 80) {
        int n = e >> 4, m = e & 15;
        for (int i = 0; i < 8; i++) q[i] = tq1_trit(b[m + i], n);
    } else if (e < 120) {
        int n = (e - 80) >> 3;
        for (int i = 0; i < 8; i++) q[i] = tq1_trit(b[16 + i], n);
    } else {
        for (int i = 0; i < 8; i++) q[i] = tq1_trit(b[24 + (i & 1)], i >> 1);
    }
    return ldh(b + 26);
}
template <> __device__ __forceinline__ void deq8<143>(const u8* b, int sub, float* o) {  // PTQ1_0
    int q[8]; float d = ptq1_vals(b, sub, q);
    for (int i = 0; i < 8; i++) o[i] = d * (float)q[i];
}
// TQ2_0, 66 bytes: qs[64] two-bit codes (element 128 j + 32 l + m from bits 2 l of byte 32 j + m), value (code - 1) d.
__device__ __forceinline__ void tq2_vals(const u8* b, int sub, int* q) {
    int e = sub * 8, j = e >> 7, l = (e >> 5) & 3, m = e & 31;
    for (int i = 0; i < 8; i++) q[i] = (int)((b[32 * j + m + i] >> (2 * l)) & 3) - 1;
}
template <> __device__ __forceinline__ void deq8<35>(const u8* b, int sub, float* o) {  // TQ2_0
    int q[8]; tq2_vals(b, sub, q); float d = ldh(b + 64);
    for (int i = 0; i < 8; i++) o[i] = d * (float)q[i];
}

// Trellis types of agentionai's llama.cpp fork (Gyro files): blocks of 128 values, {f16 d; u8 qs[4 K]} with K = 8
// (TQ2_T, 144), 6 (TQK6, 145) and 7 (TQK7, 146). Step t of 32 gives values 4 t .. 4 t + 3: the hash x = s * 0x9e3779b1
// of the step's 15-bit state s names two points of the codebook tq_lut (two values each), x >> 21 and (x >> 10) & 2047.
// TQ2_T: s is byte t under byte t - 1. TQK: s is the K * 32 bit ring of qs from bit (31 - t) K.
// The codebook is not on an int8 grid, so these types run as float types (FTYPES).
// The states of steps t and t + 1 (t even): one read of the 4 bytes that hold both (s1 sits K bits below s0).
template <int T> __device__ __forceinline__ void tq_states2(const u8* qs, int t, u32& s0, u32& s1) {
    constexpr int K = T == 144 ? 8 : T == 145 ? 6 : 7, N = 4 * K;
    if (K == 8) {
        s0 = (u32)qs[(t + 31) & 31] << 8 | qs[t];
        s1 = (u32)qs[t] << 8 | qs[t + 1];
    } else {
        int lo = (30 - t) * K, b = lo >> 3;
        u32 w = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) w |= (u32)qs[b + i < N ? b + i : b + i - N] << (8 * i);
        s1 = w >> (lo & 7); s0 = w >> ((lo & 7) + K);
    }
}
__device__ __forceinline__ void tq_hash(u32 s, u32& pa, u32& pb) {
    u32 x = (s & 0x7fff) * 0x9e3779b1u;
    pa = x >> 21; pb = (x >> 10) & 2047;
}
// The block of lane `sub` of a super-block (two blocks); the lane's 8 values are its steps t and t + 1.
template <int T> __device__ __forceinline__ const u8* tq_blk(const u8* b, int sub, int& t) {
    t = (sub & 15) * 2;
    return b + (sub >> 4) * (2 + 4 * (T == 144 ? 8 : T == 145 ? 6 : 7));
}
// The GEMV and GEMM kernels read the codebook from shared memory (SH): its gathers are random, which shared memory
// serves in fewer passes than L1. A kernel that passes SH loads it first (tq_lut_load, then __syncthreads).
// Same values either way, so the results are the same bits.
// The codebook is f16 (ggml-common-tq.h), so the shared copy holds it as f16 pairs, exactly: half the bytes of
// float2, and a 32-bit gather meets fewer bank conflicts than a 64-bit one.
__shared__ u32 s_tq_lut[2048];
__device__ __forceinline__ void tq_lut_load() {
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) s_tq_lut[i] = f2h(tq_lut[2 * i]) | (u32)f2h(tq_lut[2 * i + 1]) << 16;
}
template <int T> __device__ constexpr bool is_tq() { return T >= 144 && T <= 146; }
template <int T, bool SH = false> __device__ __forceinline__ void tq_deq8(const u8* b, int sub, float* o) {
    int t; const u8* p = tq_blk<T>(b, sub, t); float d = ldh(p);
    u32 st[2]; tq_states2<T>(p + 2, t, st[0], st[1]);
    for (int i = 0; i < 2; i++) {
        u32 pa, pb; tq_hash(st[i], pa, pb);
        if constexpr (SH) {
            float2 a = ink_h2f2(s_tq_lut[pa]), c = ink_h2f2(s_tq_lut[pb]);
            o[4 * i] = a.x * d; o[4 * i + 1] = a.y * d; o[4 * i + 2] = c.x * d; o[4 * i + 3] = c.y * d;
        } else {
            o[4 * i] = tq_lut[2 * pa] * d; o[4 * i + 1] = tq_lut[2 * pa + 1] * d;
            o[4 * i + 2] = tq_lut[2 * pb] * d; o[4 * i + 3] = tq_lut[2 * pb + 1] * d;
        }
    }
}
template <> __device__ __forceinline__ void deq8<144>(const u8* b, int sub, float* o) { tq_deq8<144>(b, sub, o); }  // TQ2_T
template <> __device__ __forceinline__ void deq8<145>(const u8* b, int sub, float* o) { tq_deq8<145>(b, sub, o); }  // TQK6
template <> __device__ __forceinline__ void deq8<146>(const u8* b, int sub, float* o) { tq_deq8<146>(b, sub, o); }  // TQK7
// deq8, from the shared codebook for the trellis types (their kernel loaded it).
template <int T> __device__ __forceinline__ void deq8s(const u8* b, int sub, float* o) {
    if constexpr (is_tq<T>()) tq_deq8<T, true>(b, sub, o); else deq8<T>(b, sub, o);
}

// Rows of `cols` values (a multiple of 32, or of the type's block): GEMVs loop over the full super-blocks, then the
// lanes whose 8 values lie inside a partial last one (cols % 256) read it. Only the `_p` kernels (P = true) have that
// tail: full rows keep the plain loop, as the tail cost ~2% of decode.
// Bytes of a row of `cols` values.
#define ROWB(cols, SBB) ((size_t)(cols) * (SBB) / 256)

// One warp per output row; lane `l` covers elements [8l, 8l+8) of every super-block. NT inputs (x + t * xst) share
// each weight load; output t goes to y + t * yst.
// R > 1 (trellis types): rows row .. row + R - 1 (the first nr of them exist, rb bytes apart) share each x load; each
// row sums the same products in the same order as with R = 1. SH: deq8s (the kernel loaded the shared codebook).
template <int T, int SBB, bool P, int NT = 1, int R = 1, bool SH = false>
__device__ __forceinline__ void gemv_row(const u8* __restrict__ w, const float* __restrict__ x, float* y, int row, int cols,
                                         int xst = 0, int yst = 0, float sc = 1.0f, int nr = 1, size_t rb = 0, bool act = false) {
    int lane = threadIdx.x & 31;
    float acc[R][NT] = {}, v[8];
    auto sb = [&](int s) {
        float4 a[NT], c[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
            const float4* xs = (const float4*)(x + (size_t)t * xst + s * 256 + lane * 8);
            a[t] = xs[0]; c[t] = xs[1];
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            const u8* wr = w + (size_t)(r < nr ? r : nr - 1) * rb + (size_t)s * SBB;
            if constexpr (SH) deq8s<T>(wr, lane, v); else deq8<T>(wr, lane, v);
#pragma unroll
            for (int t = 0; t < NT; t++)
                acc[r][t] += v[0] * a[t].x + v[1] * a[t].y + v[2] * a[t].z + v[3] * a[t].w + v[4] * c[t].x + v[5] * c[t].y + v[6] * c[t].z + v[7] * c[t].w;
        }
    };
#if !STRATA_HIP && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
#pragma unroll 2
#else
#pragma unroll 4
#endif
    for (int s = 0; s < cols >> 8; s++) sb(s);
    if (P && (cols & 255) > lane * 8) sb(cols >> 8);
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
    for (int t = 0; t < NT; t++) {
        float a = warp_sum(acc[r][t]);
        // act: hc_silu fused (silu(y * sc), sc = 1 / hc, for a matrix of scale 1: the bits of the two kernels).
        if (lane == 0 && r < nr) y[(size_t)t * yst + row + r] = act ? silu(a * sc) : a * sc;
    }
}
// Trellis GEMV rows: warp w of the block takes rpw (1, 2 or 4) consecutive rows from row0 + w * rpw, with the shared
// codebook (tq_rows_lut loads it). rpw 0: one row, codebook read from global memory (a short row, too little work to
// pay for the load).
__device__ __forceinline__ void tq_rows_lut(int rpw) { if (rpw) { tq_lut_load(); __syncthreads(); } }
template <int T, int SBB, bool P, int NT = 1>
__device__ __forceinline__ void tq_rows(const u8* w, const float* x, float* y, int row0, int rows, int cols, int rpw,
                                        int xst = 0, int yst = 0, float sc = 1.0f, bool silu_out = false) {
    int row = row0 + (threadIdx.x >> 5) * max(rpw, 1), nr = min(max(rpw, 1), rows - row);
    if (nr <= 0) return;
    size_t rb = ROWB(cols, SBB);
    const u8* wr = w + row * rb;
    if (rpw == 0) gemv_row<T, SBB, P, NT>(wr, x, y, row, cols, xst, yst, sc, 1, 0, silu_out);
    else if (rpw == 4) gemv_row<T, SBB, P, NT, 4, true>(wr, x, y, row, cols, xst, yst, sc, nr, rb, silu_out);
    else if (rpw == 2) gemv_row<T, SBB, P, NT, 2, true>(wr, x, y, row, cols, xst, yst, sc, nr, rb, silu_out);
    else gemv_row<T, SBB, P, NT, 1, true>(wr, x, y, row, cols, xst, yst, sc, nr, rb, silu_out);
}

// ---- integer path: 8 weights of a super-block as int8 (two packed words), with dequant value = d * q - m ----
// Activations are quantized per 32 elements to int8 in shared memory, and dot products use dp4a.

__device__ __forceinline__ int pack4(int a, int b, int c, int d) { return (a & 255) | ((b & 255) << 8) | ((c & 255) << 16) | (d << 24); }
__device__ __forceinline__ u32 ldu32(const u8* p) { return *(const u32*)p; }  // 4-byte aligned only
// kvalues_iq4nl of the 8 nibbles of q (llama.cpp's get_int_from_table_16): .x the low nibbles of its 4 bytes, .y
// the high, in byte order. The table lives in 4 registers, so the lookups take no loads.
__device__ __forceinline__ int2 lut16(u32 q, u32 t0, u32 t1, u32 t2, u32 t3) {
    u32 hs = 0x32103210u | ((q & 0x88888888u) >> 1), lo = __byte_perm(t0, t1, q), hi = __byte_perm(t2, t3, q);
    u32 a = __byte_perm(lo, hi, hs);
    lo = __byte_perm(t0, t1, q >> 16); hi = __byte_perm(t2, t3, q >> 16);
    u32 b = __byte_perm(lo, hi, hs >> 16);
    return make_int2((int)__byte_perm(a, b, 0x6420), (int)__byte_perm(a, b, 0x7531));
}
// One half of lut16 for a caller that uses 4 of the 8 values: .x of lut16(q) with sh = 0, .y with sh = 4.
__device__ __forceinline__ int lut16h(u32 q, u32 sh, u32 t0, u32 t1, u32 t2, u32 t3) {
    q = (q >> sh) & 0x0F0F0F0Fu;
#if STRATA_HIP
    // v_perm_b32 selects by byte, which the 4 nibbles already are: no packing into a __byte_perm selector and no
    // unpacking of it again. Bit 3 of a nibble picks the upper half of the table.
    u32 sel = q & 0x07070707u, up = ((q >> 3) & 0x01010101u) * 0xFFu;
    return (int)((__builtin_amdgcn_perm(t1, t0, sel) & ~up) | (__builtin_amdgcn_perm(t3, t2, sel) & up));
#else
    q = __byte_perm(q | (q >> 4), 0, 0x4420);  // the 4 nibbles in the low 16 bits
    return (int)__byte_perm(__byte_perm(t0, t1, q), __byte_perm(t2, t3, q), 0x3210u | ((q & 0x8888u) >> 1));
#endif
}
#define IQ4NL_T 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u  // -127 .. -65, ..., 53 .. 113
__device__ __forceinline__ int2 iq4nl_lut(u32 q) { return lut16(q, IQ4NL_T); }
// kvalues_fp4 (E2M1 values times 2: 0 1 2 3 4 6 8 12, then the same negated) in the same form.
#define FP4_T 0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu
// An unsigned E4M3 scale halved (llama.cpp ggml_ue4m3_to_fp32, which pairs it with the doubled kvalues_fp4); 0x7F is 0.
__device__ __forceinline__ float ue4m3(u32 x) {
    u32 e = (x >> 3) & 15, m = x & 7;
    return x == 0x7F ? 0.0f : e ? __uint_as_float((e + 119) << 23 | m << 20) : (float)m * 0x1p-10f;
}
// E8M0 scale halved for the doubled E2M1 table (quant::mxfp4_scale): 2^(e - 128), with e 0 and 1 as the f32
// subnormals 2^-128 and 2^-127.
__device__ __forceinline__ float mxfp4_scale(u32 e) { return __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23); }
// 8 bytes at 2-aligned p from the three 4-byte words that cover them, shifted when p is not 4-aligned (so the 2
// bytes after p + 8 must be readable). No branch, so the loads of unrolled superblocks can be issued together.
__device__ __forceinline__ uint2 ld8a2(const u8* p) {
    // The align offset comes off as pointer arithmetic: a pointer rebuilt from an integer loses its address space,
    // and HIP then reads every Q6_K/Q3_K weight with flat loads.
    size_t off = (size_t)p & 3;
    const u8* a = p - off;
    u32 sh = (u32)off * 8, a0 = ldu32(a), a1 = ldu32(a + 4), a2 = ldu32(a + (off ? 8 : 4));
    return make_uint2(__funnelshift_r(a0, a1, sh), __funnelshift_r(a1, a2, sh));
}
#if STRATA_HIP
// MXFP8 (blocks of 33 bytes: an E8M0 scale 2^(e - 127), then 32 E4M3; a block starts at any byte).
__device__ __forceinline__ float e8m0(u32 e) { return __uint_as_float(e ? e << 23 : 0x00400000u); }
// The four E4M3 codes of u (byte order) times 2^-8, by bit moves: an E4M3 is an f16 times 2^8, subnormals and -0 included.
// 0x7F and 0xFF read as 0, as in the other backends (from Basalt's and papillon's Vulkan gemv_f8).
__device__ __forceinline__ void e4m3x4(u32 u, float* v) {
    u32 t = u & 0x7F7F7F7Fu, bad = (t + 0x01010101u) & 0x80808080u;
    t ^= bad - (bad >> 7);
    u32 a = ((t << 7) & 0x3F803F80u) | ((u << 8) & 0x80008000u), b = ((t >> 1) & 0x3F803F80u) | (u & 0x80008000u);
    v[0] = h2f((u16)a); v[1] = h2f((u16)b); v[2] = h2f((u16)(a >> 16)); v[3] = h2f((u16)(b >> 16));
}
// 8 bytes at any address in one load, which RDNA takes (3 aligned words and two shifts: a GEMV 10 % slower).
struct __attribute__((packed, aligned(1))) uint2u { u32 x, y; };
__device__ __forceinline__ uint2 ld8u(const u8* p) { uint2u u = *(const uint2u*)p; return make_uint2(u.x, u.y); }
template <> __device__ __forceinline__ void deq8<141>(const u8* b, int sub, float* o) {
    const u8* p = b + 33 * (sub >> 2);
    float d = e8m0(p[0]);
    uint2 q = ld8u(p + 1 + 8 * (sub & 3));
    e4m3x4(q.x, o); e4m3x4(q.y, o + 4);
    for (int i = 0; i < 8; i++) o[i] = o[i] * 256.0f * d;
}
#endif
// Byte j of the result is 0xFF when bit j of s is set (j < 4).
__device__ __forceinline__ u32 smask4(u32 s) { return ((s * 0x00204081u) & 0x01010101u) * 0xFFu; }
// Bytes of g negated where s has bits: ~g + 1 per byte, one 32-bit add since no grid byte is 0 (no carries).
__device__ __forceinline__ int apply_signs(u32 g, u32 s) { u32 n = (s * 0x00204081u) & 0x01010101u; return (int)((g ^ (n * 0xFFu)) + n); }

// QI form of scale_min_k4: d and dmin from one 4-byte load at b; with WORDS the 12 scale bytes from three 4-byte
// loads too (faster for the Q4_K output head in gemv_bandwidth, slower for the Q5_K shapes).
// The WORDS form on the four words already loaded: dm, then the scale bytes 0-3, 4-7, 8-11.
__device__ __forceinline__ void k4_dm_w(u32 dm, u32 w0, u32 w1, u32 w2, int j, float& d, float& m) {
    u32 sh = 8 * (j & 3), a = (w0 >> sh) & 255, c = (w1 >> sh) & 255, e = (w2 >> sh) & 255;
    // Both halves computed, then a select: with an if/else the compiler sinks the w2 load into the j >= 4 side, and
    // as j differs across a warp's lanes both sides run, each waiting on its own load (HIP: two DRAM round trips a
    // super-block instead of one).
    int s = j < 4 ? (int)(a & 63) : (int)((e & 0xF) | ((a >> 6) << 4));
    int mi = j < 4 ? (int)(c & 63) : (int)((e >> 4) | ((c >> 6) << 4));
    d = h2f((u16)dm) * (float)s; m = h2f((u16)(dm >> 16)) * (float)mi;
}
template <bool WORDS>
__device__ __forceinline__ void k4_dm(const u8* b, int j, float& d, float& m) {
    u32 dm = ldu32(b); int s, mi;
    // HIP takes the word form for Q5_K too: scale_min_k4's byte loads sit in a lane-divergent branch.
    if (WORDS || STRATA_HIP) {
        k4_dm_w(dm, ldu32(b + 4), ldu32(b + 8), ldu32(b + 12), j, d, m);
        return;
    } else {
        scale_min_k4(j, b + 4, s, mi);
    }
    d = h2f((u16)dm) * (float)s; m = h2f((u16)(dm >> 16)) * (float)mi;
}
template <int T> struct QI;
template <> struct QI<8> {  // Q8_0, 8 blocks of 34
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        const u8* p = b + 34 * (sub >> 2);
        d = ldh(p);
        const u8* q = p + 2 + (sub & 3) * 8;  // 2-byte aligned
        lo = (int)(ld16(q) | (ld16(q + 2) << 16)); hi = (int)(ld16(q + 4) | (ld16(q + 6) << 16));
    }
};
template <> struct QI<10> {  // Q2_K (84 bytes: rows 4-aligned)
    static constexpr bool MIN = true;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int e = sub * 8, n = e >> 7, r = e & 127, j = r >> 5, r2 = r & 31;
        u8 s = b[n * 8 + j * 2 + (r2 >> 4)];
        u32 dm = ldu32(b + 80);
        d = h2f((u16)dm) * (float)(s & 0xF); m = h2f((u16)(dm >> 16)) * (float)(s >> 4);
        const u8* q = b + 16 + 32 * n + r2;
        lo = (int)((ldu32(q) >> (2 * j)) & 0x03030303u); hi = (int)((ldu32(q + 4) >> (2 * j)) & 0x03030303u);
    }
};
template <> struct QI<11> {  // Q3_K (110 bytes: rows 2-aligned)
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int e = sub * 8, n = e >> 7, r = e & 127, j = r >> 5, i0 = r & 31, is = n * 8 + j * 2 + (i0 >> 4);
        const u8* sc = b + 96;
        int low = (sc[is & 7] >> (4 * (is >> 3))) & 0xF;
        int hs = (sc[8 + (is & 3)] >> (2 * (is >> 2))) & 3;
        d = ldh(b + 108) * (float)((low | (hs << 4)) - 32);
        const u8 *q = b + 32 + 32 * n + i0, *h = b + i0;
        uint2 Q = ld8a2(q), H = ld8a2(h);
        u32 q0 = Q.x, q1 = Q.y, h0 = H.x, h1 = H.y;
        int qs = 2 * j, hb = 4 * n + j;  // value = 2 low bits + 4 * high bit - 4
        lo = (int)__vsub4(((q0 >> qs) & 0x03030303u) | (((h0 >> hb) & 0x01010101u) << 2), 0x04040404u);
        hi = (int)__vsub4(((q1 >> qs) & 0x03030303u) | (((h1 >> hb) & 0x01010101u) << 2), 0x04040404u);
    }
};
template <> struct QI<12> {  // Q4_K (144 bytes)
    static constexpr bool MIN = true;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int e = sub * 8, j = e >> 6, h = (e >> 5) & 1, l = e & 31;
        k4_dm<true>(b, 2 * j + h, d, m);
        const u8* q = b + 16 + 32 * j + l;
        lo = (int)((ldu32(q) >> (4 * h)) & 0x0F0F0F0Fu); hi = (int)((ldu32(q + 4) >> (4 * h)) & 0x0F0F0F0Fu);
    }
    // get(sub) and get(sub + 1) for an even sub with two 16-byte loads; b must be 16-byte aligned.
    __device__ static void get2(const u8* b, int sub, int& lo0, int& hi0, int& lo1, int& hi1, float& d, float& m) {
        int e = sub * 8, j = e >> 6, h = (e >> 5) & 1, l = e & 31;
        uint4 s = *(const uint4*)b, q = *(const uint4*)(b + 16 + 32 * j + l);
        k4_dm_w(s.x, s.y, s.z, s.w, 2 * j + h, d, m);
        lo0 = (int)((q.x >> (4 * h)) & 0x0F0F0F0Fu); hi0 = (int)((q.y >> (4 * h)) & 0x0F0F0F0Fu);
        lo1 = (int)((q.z >> (4 * h)) & 0x0F0F0F0Fu); hi1 = (int)((q.w >> (4 * h)) & 0x0F0F0F0Fu);
    }
};
template <> struct QI<13> {  // Q5_K (176 bytes)
    static constexpr bool MIN = true;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int e = sub * 8, j = e >> 6, h = (e >> 5) & 1, l = e & 31, bit = 2 * j + h;
        k4_dm<false>(b, bit, d, m);
        const u8* qh = b + 16 + l;
        const u8* q = b + 48 + 32 * j + l;
        lo = (int)(((ldu32(q) >> (4 * h)) & 0x0F0F0F0Fu) | (((ldu32(qh) >> bit) & 0x01010101u) << 4));
        hi = (int)(((ldu32(q + 4) >> (4 * h)) & 0x0F0F0F0Fu) | (((ldu32(qh + 4) >> bit) & 0x01010101u) << 4));
    }
};
template <> struct QI<14> {  // Q6_K (210 bytes: rows 2-aligned)
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int e = sub * 8, n = e >> 7, r = e & 127, qt = r >> 5, l = r & 31;
        const u8* ql = b + 64 * n + (qt & 1) * 32 + l;
        const u8* qh = b + 128 + 32 * n + l;
        d = ldh(b + 208) * (float)((const signed char*)b)[192 + 8 * n + (l >> 4) + 2 * qt];
        uint2 L = ld8a2(ql), H = ld8a2(qh);
        u32 l0 = L.x, l1 = L.y, h0 = H.x, h1 = H.y;
        int ns = 4 * (qt >> 1), hs = 2 * qt;
        u32 a = ((l0 >> ns) & 0x0F0F0F0Fu) | (((h0 >> hs) & 0x03030303u) << 4);
        u32 c = ((l1 >> ns) & 0x0F0F0F0Fu) | (((h1 >> hs) & 0x03030303u) << 4);
        lo = (int)__vsub4(a, 0x20202020u); hi = (int)__vsub4(c, 0x20202020u);
    }
};
// Q6_K, half n of a super-block for lane t (gemmd): the ql bytes of blocks 0, 2 and of 1, 3, the qh bytes, the 8
// scales of the half and d. Block qt decodes as QI<14>::get(b, 4 (4 n + qt) + t).
struct H6 { uint2 l0, l1, h, s; u32 d; };
__device__ __forceinline__ void h6_ld(const u8* b, int n, int t, H6& r) {
    r.l0 = ld8a2(b + 64 * n + 8 * t); r.l1 = ld8a2(b + 64 * n + 32 + 8 * t); r.h = ld8a2(b + 128 + 32 * n + 8 * t);
    r.s = ld8a2(b + 192 + 8 * n); r.d = ld16(b + 208);
}
__device__ __forceinline__ void h6_get(const H6& r, int qt, int t, int& lo, int& hi, float& d) {
    const uint2 L = qt & 1 ? r.l1 : r.l0;
    const int ns = 4 * (qt >> 1), hs = 2 * qt, j = (t >> 1) + 2 * qt;
    d = h2f((u16)r.d) * (float)(signed char)(((j & 4 ? r.s.y : r.s.x) >> (8 * (j & 3))) & 0xFF);
    u32 a = ((L.x >> ns) & 0x0F0F0F0Fu) | (((r.h.x >> hs) & 0x03030303u) << 4);
    u32 c = ((L.y >> ns) & 0x0F0F0F0Fu) | (((r.h.y >> hs) & 0x03030303u) << 4);
    lo = (int)__vsub4(a, 0x20202020u); hi = (int)__vsub4(c, 0x20202020u);
}
// IQ1: weight = dl * (g +- 1/8) = (dl / 8) * (8 g +- 1), an exact int8 in {-9, -7, -1, 1, 7, 9}.
template <int T> struct QI1 {
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int idx; float dl; bool neg;
        if (T == 19) iq1s_sub(b, sub >> 2, sub & 3, idx, dl, neg); else iq1_sub(b, sub >> 2, sub & 3, idx, dl, neg);
        u64 g = iq1s_grid[idx];
        u32 s = neg ? 0xFFFFFFFFu : 0x01010101u;
        d = dl * 0.125f;
        lo = (int)__vadd4(((u32)g << 3) & 0xF8F8F8F8u, s); hi = (int)__vadd4(((u32)(g >> 32) << 3) & 0xF8F8F8F8u, s);
    }
};
template <> struct QI<19> : QI1<19> {};  // IQ1_S (50 bytes: rows 2-aligned)
template <> struct QI<29> : QI1<29> {};  // IQ1_M (56 bytes)
template <> struct QI<16> {  // IQ2_XXS (66 bytes: rows 2-aligned)
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int ib = sub >> 2, l = sub & 3;
        u32 aux = ld16(b + 6 + 8 * ib) | (ld16(b + 8 + 8 * ib) << 16);
        d = ldh(b) * (0.5f + (float)(aux >> 28)) * 0.25f;
        u64 g = iq2xxs_grid[b[2 + 8 * ib + l]];
        u32 sg = ksigns_iq2xs[(aux >> (7 * l)) & 127];
        lo = apply_signs((u32)g, sg & 15); hi = apply_signs((u32)(g >> 32), sg >> 4);
    }
};
template <> struct QI<22> {  // IQ2_S (82 bytes: rows 2-aligned)
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int ib = sub >> 2, l = sub & 3;
        u64 g = iq2s_grid[b[2 + 4 * ib + l] | ((b[66 + ib] << (8 - 2 * l)) & 0x300)];
        u32 sg = b[34 + 4 * ib + l], sc = b[74 + ib];
        d = ldh(b) * (0.5f + (float)(l < 2 ? sc & 0xF : sc >> 4)) * 0.25f;
        lo = apply_signs((u32)g, sg & 15); hi = apply_signs((u32)(g >> 32), sg >> 4);
    }
};
template <> struct QI<17> {  // IQ2_XS (74 bytes: rows 2-aligned)
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int ib = sub >> 2, l = sub & 3;
        u32 q = ld16(b + 2 + 2 * (4 * ib + l));
        u64 g = iq2xs_grid[q & 511];
        u32 sg = ksigns_iq2xs[q >> 9], sc = b[66 + ib];
        d = ldh(b) * (0.5f + (float)(l < 2 ? sc & 0xF : sc >> 4)) * 0.25f;
        lo = apply_signs((u32)g, sg & 15); hi = apply_signs((u32)(g >> 32), sg >> 4);
    }
};
template <> struct QI<18> {  // IQ3_XXS (98 bytes: rows 2-aligned)
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int ib = sub >> 2, l = sub & 3;
        u32 aux = ld16(b + 66 + 4 * ib) | (ld16(b + 68 + 4 * ib) << 16);
        d = ldh(b) * (0.5f + (float)(aux >> 28)) * 0.5f;
        u32 sg = ksigns_iq2xs[(aux >> (7 * l)) & 127], qq = ld16(b + 2 + 8 * ib + 2 * l);
        lo = apply_signs(iq3xxs_grid[qq & 255], sg & 15); hi = apply_signs(iq3xxs_grid[qq >> 8], sg >> 4);
    }
};
template <> struct QI<21> {  // IQ3_S (110 bytes: rows 2-aligned)
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int ib = sub >> 2, l = sub & 3;
        u32 hb = b[66 + ib], sg = b[74 + 4 * ib + l], qq = ld16(b + 2 + 8 * ib + 2 * l);
        d = ldh(b) * (float)(1 + 2 * ((b[106 + ib / 2] >> (4 * (ib & 1))) & 0xF));
        lo = apply_signs(iq3s_grid[(qq & 255) | ((hb << (8 - 2 * l)) & 256)], sg & 15);
        hi = apply_signs(iq3s_grid[(qq >> 8) | ((hb << (7 - 2 * l)) & 256)], sg >> 4);
    }
};
template <> struct QI<23> {  // IQ4_XS (136 bytes)
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        // Super-blocks are 8-aligned (136 bytes, rows of whole super-blocks): the header (d, scales_h, scales_l) and
        // each lane's 8 quant bytes are one 8-byte load each.
        int ib = sub >> 2, r = (sub & 3) * 8;
        uint2 hd = *(const uint2*)b, w = *(const uint2*)(b + 8 + 16 * ib + (r & 15));
        int ls = ((hd.y >> (4 * ib)) & 0xF) | (((hd.x >> (16 + 2 * ib)) & 3) << 4);
        d = h2f((u16)hd.x) * (float)(ls - 32);
        int2 a = iq4nl_lut(w.x), c = iq4nl_lut(w.y);
        lo = r < 16 ? a.x : a.y; hi = r < 16 ? c.x : c.y;
    }
};
template <> struct QI<42> {  // Q2_0
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        u32 q = q2_0_codes(b, sub, d);
        // Spread the 8 codes to bytes, then subtract 1 per byte (code 0 wraps to 0xFF = -1).
        u32 a = (q & 3) | ((q << 6) & 0x300) | ((q << 12) & 0x30000) | ((q << 18) & 0x3000000), c = q >> 8;
        c = (c & 3) | ((c << 6) & 0x300) | ((c << 12) & 0x30000) | ((c << 18) & 0x3000000);
        lo = (int)__vsub4(a, 0x01010101u); hi = (int)__vsub4(c, 0x01010101u);
    }
};
template <> struct QI<34> {  // TQ1_0 (54 bytes: rows 2-aligned)
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int q[8]; tq1_vals(b, sub, q); d = ldh(b + 52); m = 0.0f;
        lo = pack4(q[0], q[1], q[2], q[3]); hi = pack4(q[4], q[5], q[6], q[7]);
    }
};
// Trit n of each byte of w (p = 3^n) as a byte 0..2: two bytes at a time in 16-bit lanes, (v p mod 256) 3 >> 8.
// mk picks the bytes (0x00ff00ff: all four); p may differ between the two 16-bit lanes.
__device__ __forceinline__ u32 trit4(u32 w, u32 mk, u32 p) {
    u32 a = ((w & mk) * p) & 0x00ff00ffu, c = (((w >> 8) & mk) * p) & 0x00ff00ffu;
    return (((a * 3) >> 8) & 0x00030003u) | ((((c * 3) >> 8) & 0x00030003u) << 8);
}
template <> struct QI<143> {  // PTQ1_0 (56 bytes: rows 4-aligned, so are the 8 bytes of a sub and the word at 24)
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        m = 0.0f;
        int e = (sub & 15) * 8;
        const u8* r = b + (sub >> 4) * 28;
        // trit4 with a per-lane mask and multiplier, all of them functions of sub only, so a gemv hoists them out of
        // its loop. Elements e < 120: 8 bytes at one power 3^n. Elements 120..127 are trits 0..3 of bytes 24 and 25,
        // interleaved: the word at 24 masked to byte 24 (and 25 after the shift) is multiplied by 3^n in each 16-bit
        // lane at once (1 | 3 << 16, then 9 | 27 << 16). The & 0x00ff00ff after the product takes each mod 256, so
        // these are the integers of ptq1_vals, and the warp no longer issues a scalar tail decode in every lane.
        bool t = e >= 120;
        int n = e < 80 ? e >> 4 : (e - 80) >> 3;
        u32 p = (u8)(0x511B090301ull >> (8 * n)), mk = t ? 0xffu : 0x00ff00ffu, pl = t ? 0x00030001u : p, ph = t ? 0x001b0009u : p;
        int ol = t ? 24 : e < 80 ? (e & 15) : 16, oh = t ? 24 : ol + 4;
        lo = (int)__vsub4(trit4(ldu32(r + ol), mk, pl), 0x01010101u); hi = (int)__vsub4(trit4(ldu32(r + oh), mk, ph), 0x01010101u);
        d = ldh(r + 26);
    }
};
template <> struct QI<35> {  // TQ2_0 (66 bytes: rows 2-aligned)
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int q[8]; tq2_vals(b, sub, q); d = ldh(b + 64); m = 0.0f;
        lo = pack4(q[0], q[1], q[2], q[3]); hi = pack4(q[4], q[5], q[6], q[7]);
    }
};
template <int T> struct QI41 {  // Q4_1 (T = 3, 20 bytes) and Q5_1 (T = 7, 24 bytes): rows 4-aligned
    static constexpr bool MIN = true;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int r; const u8* p = q41_blk<T>(b, sub, r);
        u32 dm = ldu32(p);
        d = h2f((u16)dm); m = -h2f((u16)(dm >> 16));  // the kernels subtract m times the activation sum
        const u8* q = p + (T == 3 ? 4 : 8) + (r & 15);
        int sh = r < 16 ? 0 : 4;
        lo = (int)((ldu32(q) >> sh) & 0x0F0F0F0Fu); hi = (int)((ldu32(q + 4) >> sh) & 0x0F0F0F0Fu);
        if (T == 7) {
            u32 qh = ldu32(p + 4) >> r;
            lo |= (int)((((qh & 15) * 0x00204081u) & 0x01010101u) << 4);
            hi |= (int)(((((qh >> 4) & 15) * 0x00204081u) & 0x01010101u) << 4);
        }
    }
};
template <> struct QI<3> : QI41<3> {};
template <> struct QI<7> : QI41<7> {};
// Q4_0 (T = 2, 18 bytes) and Q5_0 (T = 6, 22: f16 d, u32 qh, nibbles): blocks 2-byte aligned (ld16 only); the unsigned
// codes as in Q4_1 / Q5_1, minus 8 (16) per byte.
template <int T> struct QI40 {
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        const u8* p = b + (T == 2 ? 18 : 22) * (sub >> 2);
        int r = (sub & 3) * 8, sh = r < 16 ? 0 : 4;
        d = ldh(p);
        const u8* q = p + (T == 2 ? 2 : 6) + (r & 15);
        u32 a = ((ld16(q) | (ld16(q + 2) << 16)) >> sh) & 0x0F0F0F0Fu, c = ((ld16(q + 4) | (ld16(q + 6) << 16)) >> sh) & 0x0F0F0F0Fu;
        if (T == 6) {
            u32 qh = (ld16(p + 2) | (ld16(p + 4) << 16)) >> r;
            a |= (((qh & 15) * 0x00204081u) & 0x01010101u) << 4; c |= ((((qh >> 4) & 15) * 0x00204081u) & 0x01010101u) << 4;
        }
        u32 off = T == 2 ? 0x08080808u : 0x10101010u;
        lo = (int)__vsub4(a, off); hi = (int)__vsub4(c, off);
    }
};
template <> struct QI<2> : QI40<2> {};
template <> struct QI<6> : QI40<6> {};
template <int T> __device__ __forceinline__ void deq8_q40(const u8* b, int sub, float* o) {
    int lo, hi; float d, m;
    QI40<T>::get(b, sub, lo, hi, d, m);
    for (int i = 0; i < 8; i++) o[i] = d * (float)(signed char)((i < 4 ? lo : hi) >> (8 * (i & 3)));
}
template <> __device__ __forceinline__ void deq8<2>(const u8* b, int sub, float* o) { deq8_q40<2>(b, sub, o); }  // Q4_0
template <> __device__ __forceinline__ void deq8<6>(const u8* b, int sub, float* o) { deq8_q40<6>(b, sub, o); }  // Q5_0
template <> struct QI<40> {  // NVFP4, 4 blocks of 36: 4 UE4M3 scales (one per 16 values), then 32 bytes of codes
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        // Values 16 s + j and 16 s + 8 + j of a block are the low and high nibbles of code byte 8 s + j.
        const u8* p = b + 36 * (sub >> 3);
        int s = (sub & 7) >> 1;
        u32 sh = 4 * (sub & 1);
        d = ue4m3(p[s]);
        lo = lut16h(ldu32(p + 4 + 8 * s), sh, FP4_T); hi = lut16h(ldu32(p + 8 + 8 * s), sh, FP4_T);
    }
};
template <> __device__ __forceinline__ void deq8<40>(const u8* b, int sub, float* o) {
    int lo, hi; float d, m;
    QI<40>::get(b, sub, lo, hi, d, m);
    for (int i = 0; i < 8; i++) o[i] = d * (float)(signed char)((i < 4 ? lo : hi) >> (8 * (i & 3)));
}
template <> struct QI<39> {  // MXFP4, 8 blocks of 17: an E8M0 scale, then 16 code bytes; byte 1 + j holds values j and 16 + j
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        // Blocks start at any byte, so the codes are read bytewise.
        const u8* p = b + 17 * (sub >> 2);
        int r = (sub & 3) * 8;
        d = mxfp4_scale(p[0]);
        const u8* q = p + 1 + (r & 15);
        u32 sh = r < 16 ? 0 : 4;
        u32 a = (u32)q[0] | (u32)q[1] << 8 | (u32)q[2] << 16 | (u32)q[3] << 24;
        u32 c = (u32)q[4] | (u32)q[5] << 8 | (u32)q[6] << 16 | (u32)q[7] << 24;
        lo = lut16h(a, sh, FP4_T); hi = lut16h(c, sh, FP4_T);
    }
};
template <> __device__ __forceinline__ void deq8<39>(const u8* b, int sub, float* o) {
    int lo, hi; float d, m;
    QI<39>::get(b, sub, lo, hi, d, m);
    for (int i = 0; i < 8; i++) o[i] = d * (float)(signed char)((i < 4 ? lo : hi) >> (8 * (i & 3)));
}
template <> struct QI<20> {  // IQ4_NL, 8 blocks of 18 (2-byte aligned: ld16 only)
    static constexpr bool MIN = false;
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        const u8* p = b + 18 * (sub >> 2);
        int r = (sub & 3) * 8;
        d = ldh(p);
        const u8* q = p + 2 + (r & 15);
        u32 sh = r < 16 ? 0 : 4;
        lo = lut16h(ld16(q) | (ld16(q + 2) << 16), sh, IQ4NL_T); hi = lut16h(ld16(q + 4) | (ld16(q + 6) << 16), sh, IQ4NL_T);
    }
};

#ifndef LLAMA_Q8
#define LLAMA_Q8 0
#endif
// q8_K scale over the lanes that share one 256-block (all 32 for 8 values per lane, the 16 of a half-warp for 16):
// lane holds candidate value v at index i (largest |v| of its values, lowest index); the block keeps the largest
// |v|, lowest index on ties, as llama.cpp's quantize_row_q8_K does. id = -127 / v, d = 1 / id.
// |id v| <= 127 for every value of the block, so llama.cpp's clamp to 127 never fires and is left out.
template <int LANES = 32>
__device__ __forceinline__ void q8k_scale(float v, int i, float& d, float& id) {
    unsigned mask = __activemask();  // quant_q8 can leave a half-warp idle
    #pragma unroll
    for (int o = 1; o < LANES; o <<= 1) {
        float ov = __shfl_xor_sync(mask, v, o); int oi = __shfl_xor_sync(mask, i, o);
        if (fabsf(ov) > fabsf(v) || (fabsf(ov) == fabsf(v) && oi < i)) { v = ov; i = oi; }
    }
    id = v != 0.0f ? -127.0f / v : 0.0f;
    d = v != 0.0f ? 1.0f / id : 0.0f;
}

// Quantize the 8 values a, c at x + i into qs + i and, by the lane with i % 32 == 0, its scale into xd[i / 32]; the
// warp's 32 lanes cover 256 consecutive values (or the lanes in m, whole groups of 4).
__device__ __forceinline__ void quant8(float4 a, float4 c, int i, signed char* qs, float* xd, unsigned m = 0xffffffff) {
    float mx = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                     fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)), fmaxf(fabsf(c.z), fabsf(c.w))));
#if LLAMA_Q8
    float d, id;
    {  // llama.cpp q8_K: one scale per 256 (the warp), -127 / the signed value of largest magnitude
        float sv = 0.f; int si = 1 << 30;
        float vv[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
        for (int j = 0; j < 8; j++) if (fabsf(vv[j]) == mx && si > i + j) { sv = vv[j]; si = i + j; }
        q8k_scale(sv, si, d, id);
    }
#else
    mx = fmaxf(mx, __shfl_xor_sync(m, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(m, mx, 2));
    float d = mx / 127.0f, id = mx > 0.0f ? 127.0f / mx : 0.0f;
#endif
    int2 q = make_int2(pack4(__float2int_rn(a.x * id), __float2int_rn(a.y * id), __float2int_rn(a.z * id), __float2int_rn(a.w * id)),
                       pack4(__float2int_rn(c.x * id), __float2int_rn(c.y * id), __float2int_rn(c.z * id), __float2int_rn(c.w * id)));
    *(int2*)(qs + i) = q;
    if ((threadIdx.x & 3) == 0) xd[i >> 5] = d;
}

// Quantize x[0, n) into shared int8 qs[n] and per-32 scales xd[n / 32]; the whole block participates.
// n is a multiple of 32: with n % 256 != 0 the lanes of a warp past n idle in whole groups of 4 (a ballot mask; the
// full-mask path is kept apart, as a variable shuffle mask costs ~2% of decode).
template <bool P = true>
__device__ __forceinline__ void quant_x(const float* __restrict__ x, int n, signed char* qs, float* xd) {
    if (P && (n & 255)) {
        for (int i0 = 0; i0 < n; i0 += blockDim.x * 8) {
            int i = i0 + threadIdx.x * 8;
            unsigned m = __ballot_sync(0xffffffff, i < n);
            if (i < n) quant8(*(const float4*)(x + i), *(const float4*)(x + i + 4), i, qs, xd, m);
        }
    } else {
        for (int i = threadIdx.x * 8; i < n; i += blockDim.x * 8)
            quant8(*(const float4*)(x + i), *(const float4*)(x + i + 4), i, qs, xd);
    }
    __syncthreads();
}

// quant_xq: quant_x of nt rows (row t at x + t * xs, block t) into the gemvn shared-memory layout at out: all int8 rows, then
// all scales. gemvn and moe_gemv read it in place of quantizing x per block.
extern "C" __global__ void quant_xq(const float* x, int xs, int n, signed char* out) {
    int t = blockIdx.x;
    quant_x(x + (size_t)t * xs, n, out + (size_t)t * n, (float*)(out + (size_t)gridDim.x * n) + t * (n / 32));
}

// IQ2_XS and IQ3_XXS for the MoE GEMV with their grid and sign tables in shared memory: each lane looks up random
// entries, which shared memory serves in fewer passes than L1.
__shared__ u64 s_iq2xs_grid[512];
__shared__ u32 s_iq3xxs_grid[256];
__shared__ u8 s_ksigns_iq2xs[128];
template <int T> struct QS : QI<T> { static constexpr bool SH = false; __device__ static void load() {} };
// NVFP4 for the GEMV with its 256 scale values in shared memory: the table costs one load, ue4m3 a chain of selects.
__shared__ float s_ue4m3[256];
template <> struct QS<40> : QI<40> {
    static constexpr bool SH = true;
    __device__ static void load() { for (int i = threadIdx.x; i < 256; i += blockDim.x) s_ue4m3[i] = ue4m3(i); }
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        QI<40>::get(b, sub, lo, hi, d, m);
        d = s_ue4m3[b[36 * (sub >> 3) + ((sub & 7) >> 1)]];
    }
};
__device__ __forceinline__ void load_ksigns() { for (int i = threadIdx.x; i < 128; i += blockDim.x) s_ksigns_iq2xs[i] = ksigns_iq2xs[i]; }
template <> struct QS<17> : QI<17> {
    static constexpr bool SH = true;
    __device__ static void load() { for (int i = threadIdx.x; i < 512; i += blockDim.x) s_iq2xs_grid[i] = iq2xs_grid[i]; load_ksigns(); }
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int ib = sub >> 2, l = sub & 3;
        u32 q = ld16(b + 2 + 2 * (4 * ib + l));
        u64 g = s_iq2xs_grid[q & 511];
        u32 sg = s_ksigns_iq2xs[q >> 9], sc = b[66 + ib];
        d = ldh(b) * (0.5f + (float)(l < 2 ? sc & 0xF : sc >> 4)) * 0.25f;
        lo = apply_signs((u32)g, sg & 15); hi = apply_signs((u32)(g >> 32), sg >> 4);
    }
};
template <> struct QS<18> : QI<18> {
    static constexpr bool SH = true;
    __device__ static void load() { for (int i = threadIdx.x; i < 256; i += blockDim.x) s_iq3xxs_grid[i] = iq3xxs_grid[i]; load_ksigns(); }
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int ib = sub >> 2, l = sub & 3;
        u32 aux = ld16(b + 66 + 4 * ib) | (ld16(b + 68 + 4 * ib) << 16);
        d = ldh(b) * (0.5f + (float)(aux >> 28)) * 0.5f;
        u32 sg = s_ksigns_iq2xs[(aux >> (7 * l)) & 127], qq = ld16(b + 2 + 8 * ib + 2 * l);
        lo = apply_signs(s_iq3xxs_grid[qq & 255], sg & 15); hi = apply_signs(s_iq3xxs_grid[qq >> 8], sg >> 4);
    }
};
// IQ2_XXS for the GEMV paths, the same shared-memory lookups as IQ2_XS above (Qwen4 UD-IQ2_XXS experts). The prefill
// GEMM's explicit QS list does not name 16, so it keeps QI<16> and the global tables.
__shared__ u64 s_iq2xxs_grid[256];
template <> struct QS<16> : QI<16> {
    static constexpr bool SH = true;
    __device__ static void load() { for (int i = threadIdx.x; i < 256; i += blockDim.x) s_iq2xxs_grid[i] = iq2xxs_grid[i]; load_ksigns(); }
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int ib = sub >> 2, l = sub & 3;
        u32 aux = ld16(b + 6 + 8 * ib) | (ld16(b + 8 + 8 * ib) << 16);
        d = ldh(b) * (0.5f + (float)(aux >> 28)) * 0.25f;
        u64 g = s_iq2xxs_grid[b[2 + 8 * ib + l]];
        u32 sg = s_ksigns_iq2xs[(aux >> (7 * l)) & 127];
        lo = apply_signs((u32)g, sg & 15); hi = apply_signs((u32)(g >> 32), sg >> 4);
    }
};

__shared__ u32 s_iq3s_grid[512];
template <> struct QS<21> : QI<21> {
    static constexpr bool SH = true;
    __device__ static void load() { for (int i = threadIdx.x; i < 512; i += blockDim.x) s_iq3s_grid[i] = iq3s_grid[i]; }
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int ib = sub >> 2, l = sub & 3;
        u32 hb = b[66 + ib], sg = b[74 + 4 * ib + l], qq = ld16(b + 2 + 8 * ib + 2 * l);
        d = ldh(b) * (float)(1 + 2 * ((b[106 + ib / 2] >> (4 * (ib & 1))) & 0xF));
        lo = apply_signs(s_iq3s_grid[(qq & 255) | ((hb << (8 - 2 * l)) & 256)], sg & 15);
        hi = apply_signs(s_iq3s_grid[(qq >> 8) | ((hb << (7 - 2 * l)) & 256)], sg >> 4);
    }
};
__shared__ u64 s_iq2s_grid[1024];
template <> struct QS<22> : QI<22> {
    static constexpr bool SH = true;
    __device__ static void load() { for (int i = threadIdx.x; i < 1024; i += blockDim.x) s_iq2s_grid[i] = iq2s_grid[i]; }
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        int ib = sub >> 2, l = sub & 3;
        u64 g = s_iq2s_grid[b[2 + 4 * ib + l] | ((b[66 + ib] << (8 - 2 * l)) & 0x300)];
        u32 sg = b[34 + 4 * ib + l], sc = b[74 + ib];
        d = ldh(b) * (0.5f + (float)(l < 2 ? sc & 0xF : sc >> 4)) * 0.25f;
        lo = apply_signs((u32)g, sg & 15); hi = apply_signs((u32)(g >> 32), sg >> 4);
    }
};

#if GEMV_LOADW
// M2-T5 candidate (`STRATA_GEMV_LOADW=1`): the Q4_K GEMV reads its 16-byte header/scale block as one vector load,
// where `QI<12>::get` issues four 4-byte ones. A Q4_K row is 144 B (a multiple of 16), so the row pointer decides:
// 16-aligned base -> one `ld.global.v4.b32`, otherwise the byte-for-byte original. The four words are the same, so
// the result is bit-identical; only the GEMV path changes (`gemv_row_q` takes `QS<T>`, the prefill GEMM calls
// `QI<T>::get`/`get2` directly).
template <> struct QS<12> : QI<12> {
    static constexpr bool SH = false;
    __device__ static void load() {}
    __device__ static void get(const u8* b, int sub, int& lo, int& hi, float& d, float& m) {
        if (((size_t)b & 15) == 0) {
            int e = sub * 8, j = e >> 6, h = (e >> 5) & 1, l = e & 31;
            uint4 s = *(const uint4*)b;
            k4_dm_w(s.x, s.y, s.z, s.w, 2 * j + h, d, m);
            const u8* q = b + 16 + 32 * j + l;
            lo = (int)((ldu32(q) >> (4 * h)) & 0x0F0F0F0Fu);
            hi = (int)((ldu32(q + 4) >> (4 * h)) & 0x0F0F0F0Fu);
        } else QI<12>::get(b, sub, lo, hi, d, m);
    }
};
#endif

template <int T, int SBB, bool P, class Q = QI<T>>
__device__ __forceinline__ void gemv_row_q(const u8* __restrict__ w, const signed char* qs, const float* xd, float* y, int row, int cols, float sc = 1.0f, float hsc = 0.0f) {
    int lane = threadIdx.x & 31;
    float acc = 0.0f;
    auto sb = [&](int s) {
        int lo, hi; float d, m = 0.0f;
        Q::get(w + (size_t)s * SBB, lane, lo, hi, d, m);
        int2 xq = *(const int2*)(qs + s * 256 + lane * 8);
        float dx = xd[s * 8 + (lane >> 2)];
        acc += d * dx * (float)__dp4a(lo, xq.x, __dp4a(hi, xq.y, 0));
        if (QI<T>::MIN) acc -= m * dx * (float)__dp4a(0x01010101, xq.x, __dp4a(0x01010101, xq.y, 0));
    };
#if !STRATA_HIP && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
#pragma unroll 2
#else
#pragma unroll 4
#endif
    for (int s = 0; s < cols >> 8; s++) sb(s);
    if (P && (cols & 255) > lane * 8) sb(cols >> 8);
    acc = warp_sum(acc);
    // hsc != 0: hc_silu fused into the store, silu(y * hsc) of the stored y (the bits of the two kernels).
    if (lane == 0) { float v = acc * sc; y[row] = hsc != 0.0f ? silu(v * hsc) : v; }
}

// A super-block read split in two for gemv_rows_q: load() issues the lane's loads only, dec() decodes the words
// held. The default keeps QS<T>::get whole (dec does the loads); Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS and MXFP4 split, so a warp's
// NR rows of loads go out together. The decode is QI<T>::get's, bit for bit.
template <int T> struct QR {
    static constexpr bool SPLIT = false;  // gemv_rows_q pays only where the loads split (an unsplit Q6_K head: 1871 -> 2123 us)
    const u8* b;
    __device__ __forceinline__ void load(const u8* p, int) { b = p; }
    __device__ __forceinline__ void dec(int sub, int& lo, int& hi, float& d, float& m) const { QS<T>::get(b, sub, lo, hi, d, m); }
};
template <> struct QR<8> {  // Q8_0: the scale and the 8 quant bytes as 2-byte loads (blocks are 2-aligned)
    static constexpr bool SPLIT = true;
    u32 d, a, b, c, e;
    __device__ __forceinline__ void load(const u8* p, int sub) {
        const u8* q = p + 34 * (sub >> 2);
        d = ld16(q); q += 2 + (sub & 3) * 8;
        a = ld16(q); b = ld16(q + 2); c = ld16(q + 4); e = ld16(q + 6);
    }
    __device__ __forceinline__ void dec(int, int& lo, int& hi, float& dd, float&) const {
        dd = h2f((u16)d); lo = (int)(a | (b << 16)); hi = (int)(c | (e << 16));
    }
};
template <> struct QR<12> {
    static constexpr bool SPLIT = true;
    u32 dm, w0, w1, w2, q0, q1;
    __device__ __forceinline__ void load(const u8* p, int sub) {
        int e = sub * 8, j = e >> 6, l = e & 31;
        dm = ldu32(p); w0 = ldu32(p + 4); w1 = ldu32(p + 8); w2 = ldu32(p + 12);
        q0 = ldu32(p + 16 + 32 * j + l); q1 = ldu32(p + 20 + 32 * j + l);
    }
    __device__ __forceinline__ void dec(int sub, int& lo, int& hi, float& d, float& m) const {
        int e = sub * 8, j = e >> 6, h = (e >> 5) & 1;
        k4_dm_w(dm, w0, w1, w2, 2 * j + h, d, m);
        lo = (int)((q0 >> (4 * h)) & 0x0F0F0F0Fu); hi = (int)((q1 >> (4 * h)) & 0x0F0F0F0Fu);
    }
};
template <> struct QR<13> {
    static constexpr bool SPLIT = true;
    u32 dm, w0, w1, w2, h0, h1, q0, q1;
    __device__ __forceinline__ void load(const u8* p, int sub) {
        int e = sub * 8, j = e >> 6, l = e & 31;
        dm = ldu32(p); w0 = ldu32(p + 4); w1 = ldu32(p + 8); w2 = ldu32(p + 12);
        h0 = ldu32(p + 16 + l); h1 = ldu32(p + 20 + l);
        q0 = ldu32(p + 48 + 32 * j + l); q1 = ldu32(p + 52 + 32 * j + l);
    }
    __device__ __forceinline__ void dec(int sub, int& lo, int& hi, float& d, float& m) const {
        int e = sub * 8, j = e >> 6, h = (e >> 5) & 1, bit = 2 * j + h;
        k4_dm_w(dm, w0, w1, w2, bit, d, m);
        lo = (int)(((q0 >> (4 * h)) & 0x0F0F0F0Fu) | (((h0 >> bit) & 0x01010101u) << 4));
        hi = (int)(((q1 >> (4 * h)) & 0x0F0F0F0Fu) | (((h1 >> bit) & 0x01010101u) << 4));
    }
};
template <> struct QR<14> {  // Q6_K: ld8a2's three words for ql and for qh, the scale byte and d
    static constexpr bool SPLIT = true;
    u32 l0, l1, l2, h0, h1, h2, d, sh; int sc;
    __device__ __forceinline__ void load(const u8* p, int sub) {
        int e = sub * 8, n = e >> 7, r = e & 127, qt = r >> 5, l = r & 31;
        const u8* ql = p + 64 * n + (qt & 1) * 32 + l;
        // ql and qh are a multiple of 32 apart, so one align offset serves both. Off as pointer arithmetic: see ld8a2.
        size_t off = (size_t)ql & 3;
        const u8 *a = ql - off, *c = p + 128 + 32 * n + l - off;
        sh = (u32)off * 8;
        l0 = ldu32(a); l1 = ldu32(a + 4); l2 = ldu32(a + (off ? 8 : 4));
        h0 = ldu32(c); h1 = ldu32(c + 4); h2 = ldu32(c + (off ? 8 : 4));
        sc = ((const signed char*)p)[192 + 8 * n + (l >> 4) + 2 * qt];
        d = ld16(p + 208);  // not a word: 4 bytes at 208 end 2 past the last row
    }
    __device__ __forceinline__ void dec(int sub, int& lo, int& hi, float& dd, float&) const {
        int qt = ((sub * 8) & 127) >> 5, ns = 4 * (qt >> 1), hs = 2 * qt;
        u32 a = ((__funnelshift_r(l0, l1, sh) >> ns) & 0x0F0F0F0Fu) | (((__funnelshift_r(h0, h1, sh) >> hs) & 0x03030303u) << 4);
        u32 c = ((__funnelshift_r(l1, l2, sh) >> ns) & 0x0F0F0F0Fu) | (((__funnelshift_r(h1, h2, sh) >> hs) & 0x03030303u) << 4);
        dd = h2f((u16)d) * (float)sc;
        lo = (int)__vsub4(a, 0x20202020u); hi = (int)__vsub4(c, 0x20202020u);
    }
};
template <> struct QR<23> {  // IQ4_XS: QI<23>::get's two 8-byte loads, the header and the lane's quants
    static constexpr bool SPLIT = true;
    uint2 hd, w;
    __device__ __forceinline__ void load(const u8* p, int sub) {
        hd = *(const uint2*)p; w = *(const uint2*)(p + 8 + 16 * (sub >> 2) + ((sub & 1) * 8));
    }
    __device__ __forceinline__ void dec(int sub, int& lo, int& hi, float& d, float&) const {
        int ib = sub >> 2, r = (sub & 3) * 8;
        int ls = ((hd.y >> (4 * ib)) & 0xF) | (((hd.x >> (16 + 2 * ib)) & 3) << 4);
        d = h2f((u16)hd.x) * (float)(ls - 32);
        u32 sh = r < 16 ? 0 : 4;  // the half of iq4nl_lut this lane uses: QI<23>::get looks up both and drops one
        lo = lut16h(w.x, sh, IQ4NL_T); hi = lut16h(w.y, sh, IQ4NL_T);
    }
};
// MXFP4: the scale byte and the lane's 8 code bytes as three aligned words, as Q6_K's ld8a2 (17-byte blocks start at
// any byte). QI<39>::get reads the 8 bytewise. The decode is its, bit for bit.
template <> struct QR<39> {
    static constexpr bool SPLIT = true;
    u32 l0, l1, l2, sh, e;
    __device__ __forceinline__ void load(const u8* p, int sub) {
        const u8* b = p + 17 * (sub >> 2);
        const u8* q = b + 1 + ((sub & 1) * 8);
        // The word at a + 8 holds a byte the lane needs whenever off != 0, so the read stays in that word's 4 bytes.
        size_t off = (size_t)q & 3;
        const u8* a = q - off;
        sh = (u32)off * 8;
        e = b[0];
        l0 = ldu32(a); l1 = ldu32(a + 4); l2 = ldu32(a + (off ? 8 : 4));
    }
    __device__ __forceinline__ void dec(int sub, int& lo, int& hi, float& d, float&) const {
        u32 h = (sub & 2) ? 4 : 0;  // r = (sub & 3) * 8: the high nibbles for r >= 16
        d = mxfp4_scale(e);
        lo = lut16h(__funnelshift_r(l0, l1, sh), h, FP4_T); hi = lut16h(__funnelshift_r(l1, l2, sh), h, FP4_T);
    }
};

// Whether gemv_ and moe_gemv take the multi-row path for rows of `cols` columns. MXFP4 only below 1024 columns: on the 9070 XT it took
// moe_gemv 4096x768 from 45.9 to 39.1 us, but 768x4096 from 33.6 to 38.2 us and a 4096x3072 gemv from 411 to 335 GB/s.
template <int T> __device__ __forceinline__ bool split_rows(int cols) { return QR<T>::SPLIT && (T != 39 || cols < 1024); }

// gemv_row_q over NR rows of one warp at once (rows row, row + nw, ...; weights rowb bytes apart): every row's loads
// of a super-block go out before any of them is used, so a warp keeps NR rows of reads in flight instead of one. A
// short row (the MoE experts: 2 to 8 super-blocks) leaves too few reads in flight row by row to cover DRAM latency
// on an integrated GPU. Each row sums in the order gemv_row_q does, so the result is the same bit for bit.
template <int T, int SBB, bool P, class Q, int NR>
__device__ __forceinline__ void gemv_rows_q(const u8* __restrict__ w, size_t rowb, int nw, const signed char* qs, const float* xd,
                                            float* y, int row, int cols, float sc = 1.0f, float hsc = 0.0f) {
    int lane = threadIdx.x & 31;
    float acc[NR] = {};
    auto sb = [&](int s) {
        QR<T> raw[NR];
#pragma unroll
        for (int r = 0; r < NR; r++) raw[r].load(w + (size_t)r * nw * rowb + (size_t)s * SBB, lane);
        int2 xq = *(const int2*)(qs + s * 256 + lane * 8);
        float dx = xd[s * 8 + (lane >> 2)];
#if STRATA_HIP
        __builtin_amdgcn_sched_barrier(0);  // every load above goes out before the first decode below
#endif
        int lo[NR], hi[NR]; float d[NR], m[NR];
#pragma unroll
        for (int r = 0; r < NR; r++) { m[r] = 0.0f; raw[r].dec(lane, lo[r], hi[r], d[r], m[r]); }
#pragma unroll
        for (int r = 0; r < NR; r++) {
            acc[r] += d[r] * dx * (float)__dp4a(lo[r], xq.x, __dp4a(hi[r], xq.y, 0));
            if (QI<T>::MIN) acc[r] -= m[r] * dx * (float)__dp4a(0x01010101, xq.x, __dp4a(0x01010101, xq.y, 0));
        }
    };
#pragma unroll 2
    for (int s = 0; s < cols >> 8; s++) sb(s);
    if (P && (cols & 255) > lane * 8) sb(cols >> 8);
#pragma unroll
    for (int r = 0; r < NR; r++) {
        float a = warp_sum(acc[r]);
        if (lane == 0) { float v = a * sc; y[row + r * nw] = hsc != 0.0f ? silu(v * hsc) : v; }
    }
}

// gemv_row_q for nt <= 4 inputs: x t is qs + t * cols with scales xd + t * cols / 32; y t is y + t * ys.
template <int T, int SBB, bool P, int NT>
__device__ __forceinline__ void gemv_row_qn(const u8* __restrict__ w, const signed char* qs, const float* xd, float* y, int ys,
                                            int row, int cols, float sc = 1.0f, float hsc = 0.0f) {
    int lane = threadIdx.x & 31;
    float acc[NT] = {};
    auto sb = [&](int s) {
        int lo, hi; float d, m = 0.0f;
        QI<T>::get(w + (size_t)s * SBB, lane, lo, hi, d, m);
#pragma unroll
        for (int t = 0; t < NT; t++) {
            int2 xq = *(const int2*)(qs + t * cols + s * 256 + lane * 8);
            float dx = xd[t * (cols >> 5) + s * 8 + (lane >> 2)];
            acc[t] += d * dx * (float)__dp4a(lo, xq.x, __dp4a(hi, xq.y, 0));
            if (QI<T>::MIN) acc[t] -= m * dx * (float)__dp4a(0x01010101, xq.x, __dp4a(0x01010101, xq.y, 0));
        }
    };
#if !STRATA_HIP && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
#pragma unroll 2
#else
#pragma unroll 4
#endif
    for (int s = 0; s < cols >> 8; s++) sb(s);
    if (P && (cols & 255) > lane * 8) sb(cols >> 8);
#pragma unroll
    for (int t = 0; t < NT; t++) {
        float a = warp_sum(acc[t]);
        if (lane == 0) { float v = a * sc; y[(size_t)t * ys + row] = hsc != 0.0f ? silu(v * hsc) : v; }  // hsc: as gemv_row_q
    }
}

#if STRATA_HIP
// gemv_row_qn over NR rows of one warp at once, as gemv_rows_q is to gemv_row_q: the NR rows' loads of a super-block
// go out together and each (row, input) sums in gemv_row_qn's order, so the result is the same bit for bit. Row by
// row, a verify forward of 2 to 4 tokens left the card waiting on one row's reads at a time. HIP only: this block
// and GEMVN_ROWS are preprocessed out of the CUDA build, whose source is unchanged by them.
template <int T, int SBB, bool P, int NR, int NT>
__device__ __forceinline__ void gemv_rows_qn(const u8* __restrict__ w, size_t rowb, int nw, const signed char* qs, const float* xd,
                                             float* y, int ys, int row, int cols, float sc = 1.0f, float hsc = 0.0f) {
    int lane = threadIdx.x & 31;
    float acc[NR][NT] = {};
    auto sb = [&](int s) {
        QR<T> raw[NR];
#pragma unroll
        for (int r = 0; r < NR; r++) raw[r].load(w + (size_t)r * nw * rowb + (size_t)s * SBB, lane);
        int2 xq[NT]; float dx[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
            xq[t] = *(const int2*)(qs + t * cols + s * 256 + lane * 8);
            dx[t] = xd[t * (cols >> 5) + s * 8 + (lane >> 2)];
        }
        __builtin_amdgcn_sched_barrier(0);  // every load above goes out before the first decode below
#pragma unroll
        for (int r = 0; r < NR; r++) {
            int lo, hi; float d, m = 0.0f;
            raw[r].dec(lane, lo, hi, d, m);
#pragma unroll
            for (int t = 0; t < NT; t++) {
                acc[r][t] += d * dx[t] * (float)__dp4a(lo, xq[t].x, __dp4a(hi, xq[t].y, 0));
                if (QI<T>::MIN) acc[r][t] -= m * dx[t] * (float)__dp4a(0x01010101, xq[t].x, __dp4a(0x01010101, xq[t].y, 0));
            }
        }
    };
    // No `#pragma unroll 2` as in gemv_rows_q: with it gemvn_q5_k spills 24 registers for no gain (gfx1100, ROCm 10.2).
    for (int s = 0; s < cols >> 8; s++) sb(s);
    if (P && (cols & 255) > lane * 8) sb(cols >> 8);
#pragma unroll
    for (int r = 0; r < NR; r++)
#pragma unroll
        for (int t = 0; t < NT; t++) {
            float a = warp_sum(acc[r][t]);
            if (lane == 0) { float v = a * sc; y[(size_t)t * ys + row + r * nw] = hsc != 0.0f ? silu(v * hsc) : v; }
        }
}
// In gemvn_*: the rows of this warp that fill groups of 4, then of 2, advancing r0 past them; the row-by-row loop
// after it takes what is left. Types whose loads do not split (QR<T>::SPLIT) keep the row-by-row loop, as in gemv_*,
// and so does an nt outside 2 to 4, which that loop runs as one input.
#define GEMVN_ROWS_(T, SBB, P, NT) {                                                                            \
            for (; r0 + 3 * nw < r1; r0 += 4 * nw) gemv_rows_qn<T, SBB, P, 4, NT>(w + r0 * rb, rb, nw, xs, xd, y, ys, r0, cols, sc, GEMV_ACT); \
            for (; r0 + nw < r1; r0 += 2 * nw) gemv_rows_qn<T, SBB, P, 2, NT>(w + r0 * rb, rb, nw, xs, xd, y, ys, r0, cols, sc, GEMV_ACT); \
        }
#define GEMVN_ROWS(T, SBB, P)                                                                                   \
        if constexpr (QR<T>::SPLIT && T != 39) {  /* MXFP4: see split_rows; gemvn has no rows that short */         \
            size_t rb = ROWB(cols, SBB);                                                                        \
            if (nt == 2) GEMVN_ROWS_(T, SBB, P, 2) else if (nt == 3) GEMVN_ROWS_(T, SBB, P, 3) else if (nt == 4) GEMVN_ROWS_(T, SBB, P, 4) \
        }
#else
#define GEMVN_ROWS(T, SBB, P)
#endif

#define FTYPES(X) X(0, f32, 1024) X(30, bf16, 512) X(43, f8_e4m3, 256) X(144, tq2_t, 68) X(145, tqk6, 52) X(146, tqk7, 60)
#define ITYPES(X) X(8, q8_0, 272) X(10, q2_k, 84) X(11, q3_k, 110) X(12, q4_k, 144) X(13, q5_k, 176) X(14, q6_k, 210) \
    X(19, iq1_s, 50) X(29, iq1_m, 56) X(16, iq2_xxs, 66) X(17, iq2_xs, 74) X(22, iq2_s, 82) X(18, iq3_xxs, 98) X(21, iq3_s, 110) X(23, iq4_xs, 136) X(20, iq4_nl, 144) X(42, q2_0, 72) X(34, tq1_0, 54) X(143, ptq1_0, 56) X(35, tq2_0, 66) X(2, q4_0, 144) X(6, q5_0, 176) \
    X(3, q4_1, 160) X(7, q5_1, 192) X(40, nvfp4, 144) X(39, mxfp4, 136)
#define QTYPES(X) FTYPES(X) ITYPES(X)

#define DEF_DEQUANT(T, NAME, SBB)                                                                                 \
    extern "C" __global__ void dequant_##NAME(const u8* w, float* out, int cols, float sc) {                      \
        const u8* r = w + blockIdx.x * ROWB(cols, SBB);                                                         \
        for (int s = threadIdx.x; s < cols / 8; s += blockDim.x) {                                              \
            float v[8];                                                                                         \
            deq8<T>(r + (size_t)(s >> 5) * SBB, s & 31, v);                                                     \
            float* dst = out + (size_t)blockIdx.x * cols + s * 8;                                               \
            for (int i = 0; i < 8; i++) dst[i] = v[i] * sc;                                                     \
        }                                                                                                       \
    }
QTYPES(DEF_DEQUANT)
#if STRATA_HIP
DEF_DEQUANT(141, mxfp8, 264)
#endif

// HIP's gemv_* and gemvn_* take a trailing hsc: hc_silu fused into the store of the first matrix (gemv_row_q). CUDA
// keeps its signatures; its float GEMV fuses the silu through `act` instead.
#if STRATA_HIP
#define GEMV_ACT_PARAM , float hsc
#define GEMV_ACT (blockIdx.z ? 0.0f : hsc)
#else
#define GEMV_ACT_PARAM
#define GEMV_ACT 0.0f
#endif
// Float types and the trellis types (their codebook is float) read x directly.
#define DEF_FGEMV(T, NAME, SBB) DEF_FGEMV_(T, NAME, SBB, false) DEF_FGEMV_(T, NAME##_p, SBB, true)
// The trellis types (is_tq) load the shared codebook, then each warp takes rpw rows (tq_rows; Gpu::gemv_cfg).
#define DEF_FGEMV_(T, NAME, SBB, P)                                                                                   \
    extern "C" __global__ void gemv_##NAME(const u8* w, const float* x, float* y, int rows, int cols, int rpw, \
                                           const signed char* act, long long w2, long long y2, int rows2,       \
                                           float sc1, float sc2 GEMV_ACT_PARAM) {                               \
        int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;                                                 \
        float sc = blockIdx.z ? sc2 : sc1;                                                                      \
        bool silu_out = act == (const signed char*)1 && blockIdx.z == 0;                                        \
        w += blockIdx.z * w2; y = (float*)((char*)y + blockIdx.z * y2); if (blockIdx.z) rows = rows2;           \
        if constexpr (T == 30 && !P) { /* BF16 only: gemv_cfg_sk is the one source of rpw > 1 here */             \
            if (rpw > 1) { /* split-K: rpw warps share a row, the block holds blockDim / 32 / rpw rows */        \
                __shared__ float red[32];                                                                       \
                int S = rpw, nw = blockDim.x >> 5, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;            \
                int rl = warp / S, part = warp % S, r = blockIdx.x * (nw / S) + rl;                             \
                int nsb = cols >> 8, per = (nsb + S - 1) / S, s0 = part * per, s1 = min(nsb, s0 + per);         \
                const u8* wr = w + (size_t)min(r, rows - 1) * ROWB(cols, SBB);                                  \
                float acc = 0.0f, v[8];                                                                         \
                _Pragma("unroll 4")                                                                             \
                for (int s = s0; s < s1; s++) {                                                                 \
                    const float4* xs = (const float4*)(x + s * 256 + lane * 8);                                 \
                    float4 a = xs[0], c = xs[1];                                                                \
                    deq8<T>(wr + (size_t)s * SBB, lane, v);                                                     \
                    acc += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * c.x + v[5] * c.y + v[6] * c.z + v[7] * c.w; \
                }                                                                                               \
                acc = warp_sum(acc);                                                                            \
                if (lane == 0) red[warp] = acc;                                                                 \
                __syncthreads();                                                                                \
                if (lane == 0 && part == 0 && r < rows) {                                                       \
                    float t = 0.0f;                                                                             \
                    for (int q = 0; q < S; q++) t += red[rl * S + q];                                           \
                    y[r] = silu_out ? silu(t * sc) : t * sc;                                                    \
                }                                                                                               \
                return;                                                                                         \
            }                                                                                                   \
        }                                                                                                       \
        if constexpr (is_tq<T>()) {                                                                             \
            tq_rows_lut(rpw);                                                                                   \
            tq_rows<T, SBB, P>(w, x, y, blockIdx.x * blockDim.x / 32 * max(rpw, 1), rows, cols, rpw, 0, 0, sc, silu_out); \
        } else if (row < rows) gemv_row<T, SBB, P>(w + row * ROWB(cols, SBB), x, y, row, cols, 0, 0, sc, 1, 0, silu_out); \
    }                                                                                                           \
    extern "C" __global__ void moe_gemv_##NAME(const u8* w, const int* ids, long long stride, const float* x,  \
                                               int x_stride, int xg, float* y, int rows, int cols, int rpw,     \
                                               long long w2, long long y2) {                                   \
        int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, k = blockIdx.y;                                 \
        int e = ids[k];                                                                                         \
        if (e < 0) return;                                                                                      \
        const u8* we;                                                                                           \
        if (stride < 0) {                                                                                       \
            unsigned long long sb = ((const unsigned long long*)w)[e];                                          \
            if (!sb) return;                                                                                    \
            we = (const u8*)(sb + ((unsigned long long)stride & ~(1ULL << 63))) + blockIdx.z * w2;              \
        } else {                                                                                                \
            we = w + (size_t)e * (size_t)stride + blockIdx.z * w2;                                              \
        }                                                                                                       \
        y = (float*)((char*)y + blockIdx.z * y2);                                                               \
        if constexpr (is_tq<T>()) {                                                                             \
            tq_rows_lut(rpw);                                                                                   \
            tq_rows<T, SBB, P>(we, x + (size_t)(k / xg) * x_stride, y + (size_t)k * rows,                       \
                               blockIdx.x * blockDim.x / 32 * max(rpw, 1), rows, cols, rpw);                    \
        } else if (row < rows)                                                                                  \
            gemv_row<T, SBB, P>(we + row * ROWB(cols, SBB), x + (size_t)(k / xg) * x_stride,                    \
                             y + (size_t)k * rows, row, cols);                                                   \
    }                                                                                                           \
    extern "C" __global__ void gemvn_##NAME(const u8* w, const float* x, int xs, float* y, int ys, int rows, int cols, \
                                            int rpw, int nt, const signed char*, long long w2, long long y2, int rows2, \
                                            float sc1, float sc2, long long GEMV_ACT_PARAM) {                   \
        int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;                                                 \
        float sc = blockIdx.z ? sc2 : sc1;                                                                      \
        w += blockIdx.z * w2; y = (float*)((char*)y + blockIdx.z * y2); if (blockIdx.z) rows = ys = rows2;      \
        if constexpr (is_tq<T>()) {                                                                             \
            tq_rows_lut(rpw);                                                                                   \
            int r0 = blockIdx.x * blockDim.x / 32 * max(rpw, 1);                                                \
            if (nt == 2) tq_rows<T, SBB, P, 2>(w, x, y, r0, rows, cols, rpw, xs, ys, sc);                       \
            else if (nt == 3) tq_rows<T, SBB, P, 3>(w, x, y, r0, rows, cols, rpw, xs, ys, sc);                  \
            else if (nt == 4) tq_rows<T, SBB, P, 4>(w, x, y, r0, rows, cols, rpw, xs, ys, sc);                  \
            else tq_rows<T, SBB, P, 1>(w, x, y, r0, rows, cols, rpw, xs, ys, sc);                               \
            return;                                                                                             \
        }                                                                                                       \
        if (row >= rows) return;                                                                                \
        const u8* wr = w + row * ROWB(cols, SBB);                                                             \
        if (nt == 2) gemv_row<T, SBB, P, 2>(wr, x, y, row, cols, xs, ys, sc);                                   \
        else if (nt == 3) gemv_row<T, SBB, P, 3>(wr, x, y, row, cols, xs, ys, sc);                              \
        else if (nt == 4) gemv_row<T, SBB, P, 4>(wr, x, y, row, cols, xs, ys, sc);                              \
        else gemv_row<T, SBB, P, 1>(wr, x, y, row, cols, xs, ys, sc);                                           \
    }
FTYPES(DEF_FGEMV)
#if STRATA_HIP
DEF_FGEMV(141, mxfp8, 264)
#endif

// Quantized types: dynamic shared memory holds x as int8 (cols bytes) then its scales ((cols >> 5) floats).
// Each block covers (warps per block) * rpw rows (warp w: rows w, w + nw, ...) so small matrices amortize the x
// quantization; nw = blockDim.x / 32, so STRATA_GEMV_BLOCK (128/256/512) only changes the launch shape.
// moe_gemv: grid.y = k; weights at w + ids[k] * stride (skipped when ids[k] < 0), input x + (k / xg) * x_stride,
// output y + k * rows. grid.z = 2 also runs a second matrix at byte offset w2 into output at byte offset y2.
#define DEF_IGEMV(T, NAME, SBB) DEF_IGEMV_(T, NAME, SBB, false) DEF_IGEMV_(T, NAME##_p, SBB, true)
#define DEF_IGEMV_(T, NAME, SBB, P)                                                                                   \
    extern "C" __global__ void gemv_##NAME(const u8* w, const float* x, float* y, int rows, int cols, int rpw,   \
                                           const signed char* xq, long long w2, long long y2, int rows2,        \
                                           float sc1, float sc2 GEMV_ACT_PARAM) {                               \
        extern __shared__ __align__(16) signed char sx[];                                                       \
        QS<T>::load();                                                                                          \
        if (!xq) quant_x<P>(x, cols, sx, (float*)(sx + cols));                                           \
        else if (QS<T>::SH) __syncthreads();                                                                    \
        float sc = blockIdx.z ? sc2 : sc1;                                                                      \
        w += blockIdx.z * w2; y = (float*)((char*)y + blockIdx.z * y2); if (blockIdx.z) rows = rows2;           \
        int nw = blockDim.x >> 5, warp = threadIdx.x >> 5;                                                      \
        int r0 = blockIdx.x * nw * rpw + warp, r1 = min(rows, r0 - warp + nw * rpw), row = r0;                  \
        size_t rb = ROWB(cols, SBB);                                                                            \
        /* Called once with the global xq and once with the shared sx, never with a pointer chosen between them: */ \
        /* that would be a generic pointer, read with flat loads on HIP. */                                     \
        auto run = [&](const signed char* xs, const float* xd) {                                                \
            if (STRATA_HIP ? split_rows<T>(cols) : T == 143) {  /* as moe_gemv: a warp's rows read together (PTQ1_0 on CUDA: 23.9 -> 25.0 tok/s) */ \
                for (; row + 3 * nw < r1; row += 4 * nw) gemv_rows_q<T, SBB, P, QS<T>, 4>(w + row * rb, rb, nw, xs, xd, y, row, cols, sc, GEMV_ACT); \
                for (; row + nw < r1; row += 2 * nw) gemv_rows_q<T, SBB, P, QS<T>, 2>(w + row * rb, rb, nw, xs, xd, y, row, cols, sc, GEMV_ACT); \
            }                                                                                                   \
            for (; row < r1; row += nw) gemv_row_q<T, SBB, P, QS<T>>(w + row * rb, xs, xd, y, row, cols, sc, GEMV_ACT); \
        };                                                                                                      \
        if (xq) run(xq, (const float*)(xq + cols)); else run(sx, (const float*)(sx + cols));                    \
    }                                                                                                           \
    extern "C" __global__ void moe_gemv_##NAME(const u8* w, const int* ids, long long stride, const float* x,  \
                                               int x_stride, int xg, float* y, int rows, int cols, int rpw,      \
                                               long long w2, long long y2, const signed char* xq) {            \
        extern __shared__ __align__(16) signed char sx[];                                                       \
        int k = blockIdx.y, e = ids[k];                                                                         \
        if (e < 0) return;                                                                                      \
        const u8* we;                                                                                           \
        if (stride < 0) {                                                                                       \
            unsigned long long sb = ((const unsigned long long*)w)[e];                                          \
            if (!sb) return;                                                                                    \
            we = (const u8*)(sb + ((unsigned long long)stride & ~(1ULL << 63))) + blockIdx.z * w2;              \
        } else {                                                                                                \
            we = w + (size_t)e * (size_t)stride + blockIdx.z * w2;                                              \
        }                                                                                                       \
        QS<T>::load();                                                                                          \
        y = (float*)((char*)y + blockIdx.z * y2);                                                               \
        int nw = blockDim.x >> 5, warp = threadIdx.x >> 5;                                                      \
        int r0 = blockIdx.x * nw * rpw + warp, r1 = min(rows, r0 - warp + nw * rpw), row = r0;                  \
        size_t rb = ROWB(cols, SBB); float* yk = y + (size_t)k * rows;                                          \
        auto run = [&](const signed char* xs, const float* xd) {  /* as gemv_: xq and sx stay apart */         \
            /* CUDA keeps one row at a time: the multi-row read is measured on gfx1151 only. Q6_K and IQ4_XS */ \
            /* too: their split reads came later and no expert matrix of either has been timed with one. */     \
            if (STRATA_HIP && split_rows<T>(cols) && T != 14 && T != 23) {                                         \
                for (; row + 3 * nw < r1; row += 4 * nw) gemv_rows_q<T, SBB, P, QS<T>, 4>(we + row * rb, rb, nw, xs, xd, yk, row, cols); \
                for (; row + nw < r1; row += 2 * nw) gemv_rows_q<T, SBB, P, QS<T>, 2>(we + row * rb, rb, nw, xs, xd, yk, row, cols); \
            }                                                                                                   \
            for (; row < r1; row += nw) gemv_row_q<T, SBB, P, QS<T>>(we + row * rb, xs, xd, yk, row, cols);   \
        };                                                                                                      \
        if (xq) {                                                                                               \
            int t = k / xg;                                                                                     \
            if (QS<T>::SH) __syncthreads();                                                                     \
            run(xq + (size_t)t * cols, (const float*)(xq + (size_t)gridDim.y / xg * cols) + t * (cols >> 5));   \
        } else {                                                                                                \
            quant_x<P>(x + (size_t)(k / xg) * x_stride, cols, sx, (float*)(sx + cols));                         \
            run(sx, (const float*)(sx + cols));                                                                 \
        }                                                                                                       \
    }
ITYPES(DEF_IGEMV)

// gemvn: y[t] = W x[t] for t < nt <= 4 (x t at x + t * xs, y t at y + t * ys); each weight block is read once.
// A given xq has its scales xdo bytes after it (a 4-row part of a larger quantized batch keeps that batch's layout).
// grid.z = 2 also runs a second matrix of rows2 <= rows rows at byte offset w2 into output at byte offset y2, whose
// token stride is rows2 (gemv and float types too).
#if !STRATA_HIP && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
// Cap registers to <= 64 (100% occupancy on sm_75) only for the K-quant types that otherwise spill past 64 regs,
// avoiding unnecessary NVRTC compile time on the remaining types.
#define SM75_IGEMVN_LB_12 __launch_bounds__(512, 2)
#define SM75_IGEMVN_LB_13 __launch_bounds__(512, 2)
#define SM75_IGEMVN_LB_14 __launch_bounds__(512, 2)
#define SM75_IGEMVN_LB_8
#define SM75_IGEMVN_LB_10
#define SM75_IGEMVN_LB_11
#define SM75_IGEMVN_LB_19
#define SM75_IGEMVN_LB_29
#define SM75_IGEMVN_LB_16
#define SM75_IGEMVN_LB_17
#define SM75_IGEMVN_LB_22
#define SM75_IGEMVN_LB_18
#define SM75_IGEMVN_LB_21
#define SM75_IGEMVN_LB_23
#define SM75_IGEMVN_LB_20
#define SM75_IGEMVN_LB_42
#define SM75_IGEMVN_LB_34
#define SM75_IGEMVN_LB_143
#define SM75_IGEMVN_LB_35
#define SM75_IGEMVN_LB_2
#define SM75_IGEMVN_LB_6
#define SM75_IGEMVN_LB_3
#define SM75_IGEMVN_LB_7
#define SM75_IGEMVN_LB_40
#define SM75_IGEMVN_LB_39
#define SM75_IGEMVN_LB(T) SM75_IGEMVN_LB_##T
#else
#define SM75_IGEMVN_LB(T)
#endif
#define DEF_IGEMVN(T, NAME, SBB) DEF_IGEMVN_(T, NAME, SBB, false) DEF_IGEMVN_(T, NAME##_p, SBB, true)
#define DEF_IGEMVN_(T, NAME, SBB, P)                                                                                  \
    extern "C" __global__ void SM75_IGEMVN_LB(T) gemvn_##NAME(const u8* w, const float* x, int xs_, float* y, int ys, int rows, int cols, \
                                            int rpw, int nt, const signed char* xq, long long w2, long long y2, \
                                            int rows2, float sc1, float sc2, long long xdo GEMV_ACT_PARAM) {    \
        extern __shared__ __align__(16) signed char sx[];                                                       \
        float sc = blockIdx.z ? sc2 : sc1;                                                                      \
        w += blockIdx.z * w2; y = (float*)((char*)y + blockIdx.z * y2); if (blockIdx.z) rows = ys = rows2;      \
        if (!xq) for (int t = 0; t < nt; t++)                                                                   \
            quant_x<P>(x + (size_t)t * xs_, cols, sx + t * cols, (float*)(sx + nt * cols) + t * (cols >> 5)); \
        int nw = blockDim.x >> 5, warp = threadIdx.x >> 5;                                                      \
        int r0 = blockIdx.x * nw * rpw + warp, r1 = min(rows, r0 - warp + nw * rpw);                            \
        auto run = [&](const signed char* xs, const float* xd) {  /* as gemv_: xq and sx stay apart */         \
            GEMVN_ROWS(T, SBB, P)                                                                               \
            for (int row = r0; row < r1; row += nw) {                                                           \
                const u8* wr = w + row * ROWB(cols, SBB);                                                       \
                if (nt == 2) gemv_row_qn<T, SBB, P, 2>(wr, xs, xd, y, ys, row, cols, sc, GEMV_ACT);             \
                else if (nt == 3) gemv_row_qn<T, SBB, P, 3>(wr, xs, xd, y, ys, row, cols, sc, GEMV_ACT);        \
                else if (nt == 4) gemv_row_qn<T, SBB, P, 4>(wr, xs, xd, y, ys, row, cols, sc, GEMV_ACT);        \
                else gemv_row_qn<T, SBB, P, 1>(wr, xs, xd, y, ys, row, cols, sc, GEMV_ACT);                     \
            }                                                                                                   \
        };                                                                                                      \
        if (xq) run(xq, (const float*)(xq + xdo)); else run(sx, (const float*)(sx + (long long)nt * cols));     \
    }
ITYPES(DEF_IGEMVN)

// gemvr: gemvn over an indexed subset of rows: y[t * rows + i] = W[ids[i]] x[t] for i < rows, t < nt <= 4 (the MTP
// draft head's shortlist). x as in gemvn: quantized into shared memory here, or pre-quantized (xq, scales xdo bytes on).
#define DEF_IGEMVR(T, NAME, SBB) DEF_IGEMVR_(T, NAME, SBB, false) DEF_IGEMVR_(T, NAME##_p, SBB, true)
#define DEF_IGEMVR_(T, NAME, SBB, P)                                                                                  \
    extern "C" __global__ void SM75_IGEMVN_LB(T) gemvr_##NAME(const u8* w, const int* ids, const float* x, int xs_, float* y, int rows,  \
                                            int cols, int rpw, int nt, const signed char* xq, long long xdo,       \
                                            float sc) {                                                         \
        extern __shared__ __align__(16) signed char sx[];                                                       \
        if (!xq) for (int t = 0; t < nt; t++)                                                                   \
            quant_x<P>(x + (size_t)t * xs_, cols, sx + t * cols, (float*)(sx + nt * cols) + t * (cols >> 5)); \
        int nw = blockDim.x >> 5, warp = threadIdx.x >> 5;                                                      \
        int r0 = blockIdx.x * nw * rpw + warp, r1 = min(rows, r0 - warp + nw * rpw);                            \
        auto run = [&](const signed char* xs, const float* xd) {  /* as gemv_: xq and sx stay apart */         \
            for (int row = r0; row < r1; row += nw) {                                                           \
                const u8* wr = w + (size_t)ids[row] * ROWB(cols, SBB);                                          \
                if (nt == 2) gemv_row_qn<T, SBB, P, 2>(wr, xs, xd, y, rows, row, cols, sc);                     \
                else if (nt == 3) gemv_row_qn<T, SBB, P, 3>(wr, xs, xd, y, rows, row, cols, sc);                \
                else if (nt == 4) gemv_row_qn<T, SBB, P, 4>(wr, xs, xd, y, rows, row, cols, sc);                \
                else gemv_row_qn<T, SBB, P, 1>(wr, xs, xd, y, rows, row, cols, sc);                             \
            }                                                                                                   \
        };                                                                                                      \
        if (xq) run(xq, (const float*)(xq + xdo)); else run(sx, (const float*)(sx + (long long)nt * cols));     \
    }
ITYPES(DEF_IGEMVR)

// ---- prefill GEMM: Y[m, n] = sum_k X[m, k] W[n, k] on tensor cores (fp16 inputs, fp32 accumulate) ----
// Work is a list of tiles of up to GEMM_BM consecutive positions m0 .. m0 + cnt, each with its own weight matrix (so one
// launch covers every expert of a MoE layer). X row of position m is xrow[m] (or m when xrow is null).
// grid = (ceil(rows / 64), tiles), block = 2 * GEMM_BM.
struct GemmTile { const u8* w; int m0, cnt; };

__device__ __forceinline__ u32 ld_s32(const u16* p) { return *(const u32*)p; }
// Four 8x8 f16 matrices from shared memory; lane l gives the row address for matrix l / 8 (.trans transposes each).
//
// sm_75+ uses ldmatrix.x4. On sm_70 (Volta) ldmatrix does not exist, so the same fragments are loaded per lane with
// plain shared loads. `p` is the lane's own matrix origin (lane l addresses matrix l / 8, row l & 7); its position
// relative to the four matrices depends on the matrix order `RM` used by the call site. `my = l >> 3`, `mr = l & 7`,
// and relative to the lane's own matrix origin:
//
//   RM = true : own_row = (my & 1) * 8, own_col = (my >> 1) * 8;  m_row = (m & 1) * 8, m_col = (m >> 1) * 8
//   RM = false: own_row = (my >> 1) * 8, own_col = (my & 1) * 8;  m_row = (m >> 1) * 8, m_col = (m & 1) * 8
//
// ldmatrix register m of lane l holds matrix m, row l >> 2, columns 2*(l & 3), 2*(l & 3) + 1 (low half first):
//   plain:  addr(m) = p + (m_row + (l >> 2) - own_row - mr) * PQ + (m_col + 2*(l & 3) - own_col)
//   trans:  the matrix is transposed, so register m of lane l holds matrix m rows 2*(l & 3), 2*(l & 3) + 1 at
//           column l >> 2. Those two halves are one row apart, so two 16-bit loads:
//   trans:  addr(m) = p + (m_row + 2*(l & 3) - own_row - mr) * PQ + (m_col + (l >> 2) - own_col), high at +PQ
//
// The loads are warp-synchronous plain loads (no __syncwarp()): every lane reads only elements it will own, and the
// tile is published by the __syncthreads() before the loop. The plain case is a 4-byte load because the two halves
// are adjacent and the address is even; the transposed halves are not contiguous and use 16-bit loads.
template <int PQ, bool RM>
__device__ __forceinline__ void ldsm4(u32* r, const u16* p) {
#if __CUDA_ARCH__ < 750
    int l = threadIdx.x & 31, my = l >> 3, mr = l & 7;
    int own_row = (RM ? (my & 1) : (my >> 1)) * 8, own_col = (RM ? (my >> 1) : (my & 1)) * 8;
    int row = (l >> 2) - own_row - mr, col = 2 * (l & 3) - own_col;
#pragma unroll
    for (int m = 0; m < 4; m++) {
        int m_row = (RM ? (m & 1) : (m >> 1)) * 8, m_col = (RM ? (m >> 1) : (m & 1)) * 8;
#if STRATA_HIP
        r[m] = *(const u32*)(p + (m_row + row) * PQ + m_col + col);
#else
        unsigned a = (unsigned)__cvta_generic_to_shared(p + (m_row + row) * PQ + m_col + col);
        asm("ld.shared.b32 %0, [%1];" : "=r"(r[m]) : "r"(a));
#endif
    }
#else
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#endif
}
template <int PQ, bool RM>
__device__ __forceinline__ void ldsm4t(u32* r, const u16* p) {
#if __CUDA_ARCH__ < 750
    int l = threadIdx.x & 31, my = l >> 3, mr = l & 7;
    int own_row = (RM ? (my & 1) : (my >> 1)) * 8, own_col = (RM ? (my >> 1) : (my & 1)) * 8;
    int row = 2 * (l & 3) - own_row - mr, col = (l >> 2) - own_col;
#pragma unroll
    for (int m = 0; m < 4; m++) {
        int m_row = (RM ? (m & 1) : (m >> 1)) * 8, m_col = (RM ? (m >> 1) : (m & 1)) * 8;
#if STRATA_HIP
        const u16* a = p + (m_row + row) * PQ + m_col + col;
        r[m] = (u32)a[0] | ((u32)a[PQ] << 16);
#else
        unsigned a = (unsigned)__cvta_generic_to_shared(p + (m_row + row) * PQ + m_col + col);
        unsigned short lo, hi;
        asm("ld.shared.u16 %0, [%1];" : "=h"(lo) : "r"(a));
        asm("ld.shared.u16 %0, [%1];" : "=h"(hi) : "r"(a + 2 * PQ));
        r[m] = (u32)lo | ((u32)hi << 16);
#endif
    }
#else
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#endif
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#if __CUDA_ARCH__ >= 750 && !MMA_FMA
    // Turing (sm_75) has no m16n8k16 f16 mma: the same product is two m16n8k8 steps, k = 0..7 and k = 8..15
    // (the a0/a1, a2/a3 and b0, b1 fragments are those half-K fragments of the k16 layout).
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a2), "r"(a3), "r"(b1));
#else
    // Also taken on sm_75 with MMA_FMA: the GTX 16 series (TU116/TU117) has no tensor cores and runs m16n8k8 far
    // slower than this CUDA-core version (see `turing_fma` in mod.rs).
    // D[16,8] += A[16,16] * B[16,8] on CUDA cores. mma.sync.aligned.m16n8k16 is sm_80+ (unlike ldmatrix, which is
    // sm_75+, hence the different guard). Lane l = 4*g + t (g = l >> 2, t = l & 3) owns A rows g / g+8 at the
    // k-halves {2t, 2t+1, 2t+8, 2t+9}, and B column g at those same k. The four accumulators are sums over all 16
    // k, so A of rows g / g+8 comes from lanes 4*g + tp and B of columns 2t / 2t+1 from lanes 4*n + tp
    // (n = 2t, 2t+1), i.e. 8*t + tp and 8*t + 4 + tp. Accumulation order is k = 0,1,8,9, 2,3,10,11,
    // 4,5,12,13, 6,7,14,15 (tp = 0..3): the only difference vs the tensor core is f32 summation order, the f16
    // inputs are the same values. Every lane computes every accumulator, so this must stay in warp-uniform
    // control flow: gemm_q's `wm < tl.cnt` (wm is per warp) and attn_prefill_t's `!skip` (`__any_sync`) are.
    int l = threadIdx.x & 31, g = l >> 2, t = l & 3;
#pragma unroll
    for (int tp = 0; tp < 4; tp++) {
        u32 sa0 = __shfl_sync(0xffffffff, a0, 4 * g + tp);      // A[g][2tp], A[g][2tp+1]
        u32 sa2 = __shfl_sync(0xffffffff, a2, 4 * g + tp);      // A[g][2tp+8], A[g][2tp+9]
        u32 sa1 = __shfl_sync(0xffffffff, a1, 4 * g + tp);      // A[g+8][2tp], A[g+8][2tp+1]
        u32 sa3 = __shfl_sync(0xffffffff, a3, 4 * g + tp);      // A[g+8][2tp+8], A[g+8][2tp+9]
        u32 sb0 = __shfl_sync(0xffffffff, b0, 8 * t + tp);      // B[2tp][2t], B[2tp+1][2t]
        u32 sb1 = __shfl_sync(0xffffffff, b1, 8 * t + tp);      // B[2tp+8][2t], B[2tp+9][2t]
        u32 sc0 = __shfl_sync(0xffffffff, b0, 8 * t + 4 + tp);  // B[2tp][2t+1], B[2tp+1][2t+1]
        u32 sc1 = __shfl_sync(0xffffffff, b1, 8 * t + 4 + tp);  // B[2tp+8][2t+1], B[2tp+9][2t+1]
        // The four k values 2tp, 2tp+1, 2tp+8, 2tp+9 of A (row g in ar, row g+8 in ar8) and of B (column 2t in
        // bc, column 2t+1 in bc1), low half first.
#if STRATA_HIP && MMA_AMD == 1 && __has_builtin(__builtin_amdgcn_fdot2)
        c[0] = strata_hip::fdot2(sa0, sb0, c[0]); c[0] = strata_hip::fdot2(sa2, sb1, c[0]);
        c[1] = strata_hip::fdot2(sa0, sc0, c[1]); c[1] = strata_hip::fdot2(sa2, sc1, c[1]);
        c[2] = strata_hip::fdot2(sa1, sb0, c[2]); c[2] = strata_hip::fdot2(sa3, sb1, c[2]);
        c[3] = strata_hip::fdot2(sa1, sc0, c[3]); c[3] = strata_hip::fdot2(sa3, sc1, c[3]);
#else
        float ar[4] = {h2f((u16)sa0), h2f((u16)(sa0 >> 16)), h2f((u16)sa2), h2f((u16)(sa2 >> 16))};
        float ar8[4] = {h2f((u16)sa1), h2f((u16)(sa1 >> 16)), h2f((u16)sa3), h2f((u16)(sa3 >> 16))};
        float bc[4] = {h2f((u16)sb0), h2f((u16)(sb0 >> 16)), h2f((u16)sb1), h2f((u16)(sb1 >> 16))};
        float bc1[4] = {h2f((u16)sc0), h2f((u16)(sc0 >> 16)), h2f((u16)sc1), h2f((u16)(sc1 >> 16))};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            c[0] = fmaf(ar[i], bc[i], c[0]);
            c[1] = fmaf(ar[i], bc1[i], c[1]);
            c[2] = fmaf(ar8[i], bc[i], c[2]);
            c[3] = fmaf(ar8[i], bc1[i], c[3]);
        }
#endif
    }
#endif
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
#if __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800 && !STRATA_HIP
// D[8,8] += A[8,4] * B[4,8] with the four independent computations of mma.m8n8k4 (Volta, SASS HMMA.884) selected
// by g & 3. PTX ISA 8.5 §9.7.13.4.1: lane l = 4*g + t owns A row t + 4*(g >= 4) at k 0..3 and D elements by the
// column/row formulas implemented in gemm_q's sm_70 path. mma.m16n8k16 is sm_80+, so this helper only exists for
// the Volta build: the guard keeps the sm_80+ preprocessed source byte-identical and omits mma on sm_61.
__device__ __forceinline__ void mma884(float* d, u32 a0, u32 a1, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif
__device__ __forceinline__ u32 h2pack(float a, float b) { return (u32)f2h(a) | ((u32)f2h(b) << 16); }
#if !STRATA_HIP && !STRATA_PASCAL
__device__ __forceinline__ u32 fma_f16x2(u32 a, u32 b, u32 c) {
    u32 r;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
#endif

// act: 0 = store, 1 = y = silu(y) * result (SwiGLU over a gate already in y), 2 = y += result.
// tiles = null: one dense matrix wd over positions 0 .. nd, tile blockIdx.y = positions BM * blockIdx.y ...
// BM positions x 64 rows per block, K in steps of BK; warps form a (BM / 32) x 2 grid, each owning 32 x 32 outputs.
// SM (gemms_*, tile lists only): the tiles of at most 32 positions (most expert tiles), which the SM = false kernel
// skips; their 32 x 64 outputs go 16 x 16 per warp (positions wm, rows wn, in acc[0][0..1]). Each output sums the
// same products in the same order either way. (A runtime branch in one kernel costs the big tiles a third.)
// SMX (SM, mma16816 path only): 32-position halves a block, each warp taking 16 x 16 outputs in each half.
// XH: x holds halves (x_to_f16), x_stride counted in halves.
template <int T, int SBB, int BM, int BK, bool SM, int SMX = 1, bool XH = false>
__device__ __forceinline__ void gemm_q(const GemmTile* tiles, const u8* wd, int nd, const float* __restrict__ x, int x_stride,
                                       const int* xrow, float* y, int y_stride, int rows, int n64, int act, float sc,
                                       float* yo = nullptr, int yo_stride = 0, int yact = 0, int* cnt = nullptr) {
    constexpr bool PF = SM;  // X prefetch (below)
    constexpr int P = BK + 8, NT = BM * 2, SUBS = BK / 8, XM = SM ? 32 * SMX : BM;  // smem pitch in halves (padding: conflict-free fragments)
    __shared__ __align__(16) u16 xs[XM * P], ws[64 * P];
    GemmTile tl = tiles ? tiles[blockIdx.y] : GemmTile{wd, (int)blockIdx.y * XM, min(XM, nd - (int)blockIdx.y * XM)};
    if (tiles && (tl.cnt <= 32) != SM) return;
    int n0 = blockIdx.x * 64, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int wm = SM ? 16 * (warp & 1) : (warp >> 1) * 32, wn = SM ? 16 * (warp >> 1) : (warp & 1) * 32;
    const float* xr[XM * BK / 4 / NT];  // row pointers of the X elements this thread loads (null past cnt)
    #pragma unroll
    for (int q = 0; q < XM * BK / 4 / NT; q++) {
        int r = (tid + q * NT) / (BK / 4);
        size_t off = (size_t)(xrow ? xrow[tl.m0 + r] : tl.m0 + r) * x_stride;
        xr[q] = r >= tl.cnt ? nullptr : XH ? (const float*)((const u16*)x + off) : x + off;
    }
    float acc[2][4][4] = {};
#if __CUDA_ARCH__ < 800 && GEMM_TC
    // Same 32 f32 storage as acc, seen as 4 m8 tiles x 8 D registers: accv[j][i] == &acc[0][0][0][j*8+i].
    float (&accv)[4][8] = reinterpret_cast<float (&)[4][8]>(acc);
#endif
#if GEMM_WMMA
    // The same 32 f32 as 4 WMMA tiles of 8 results: accw[t][i] is tile t, result i of this lane.
    float (&accw)[4][8] = reinterpret_cast<float (&)[4][8]>(acc);
#endif
    // W step kb is decoded into registers (as halves) during step kb - 1's mma and stored after it.
    constexpr int WQ = 64 * SUBS / NT;
    static_assert(64 * SUBS % NT == 0, "whole W groups per thread");
    uint4 wv[WQ];
    auto ldw = [&](int kb) {
        int sb = kb / (256 / BK), part = kb % (256 / BK);
        #pragma unroll
        for (int q = 0; q < WQ; q++) {
            int i = tid + q * NT, r = i / SUBS, j = i % SUBS;
            float v[8] = {};
            const u8* blk = tl.w + (size_t)(n0 + r) * ROWB(n64 * 64, SBB) + (size_t)sb * SBB;
            if (n0 + r >= rows) {
            } else if constexpr (T == 17 || T == 18 || T == 21 || T == 22) {  // QS tables; same values as deq8: d times the signed grid bytes
                int lo, hi; float d, m;
                QS<T>::get(blk, part * SUBS + j, lo, hi, d, m);
                for (int e = 0; e < 4; e++) v[e] = d * (float)(signed char)(lo >> 8 * e), v[4 + e] = d * (float)(signed char)(hi >> 8 * e);
            } else deq8s<T>(blk, part * SUBS + j, v);
            wv[q] = make_uint4(h2pack(v[0], v[1]), h2pack(v[2], v[3]), h2pack(v[4], v[5]), h2pack(v[6], v[7]));
        }
    };
    auto stw = [&]() {
        #pragma unroll
        for (int q = 0; q < WQ; q++) { int i = tid + q * NT; *(uint4*)(ws + (i / SUBS) * P + (i % SUBS) * 8) = wv[q]; }
    };
    // Split K (gemm_raw, a batched decode step of few blocks): grid.z segments of the K steps, segment z writing
    // its partial sums at y + z * nd * y_stride for gemm_splitk_sum to add up in a fixed order.
    const int nk = n64 * 64 / BK, kb0 = nk * blockIdx.z / gridDim.z, kb1 = nk * (blockIdx.z + 1) / gridDim.z;
    y += (size_t)blockIdx.z * nd * y_stride;
    if constexpr (T == 17 || T == 18 || T == 21 || T == 22) { QS<T>::load(); __syncthreads(); }
    if constexpr (is_tq<T>()) { tq_lut_load(); __syncthreads(); }
    // SM: X step kb + 1 is loaded into registers with W's, during step kb's mma (2 float4 a thread; the big tile's
    // 8 cost more registers than they save: 48 rows of a batched BF16 step took 57.7 ms against 50.4).
    float4 xv[XM * BK / 4 / NT];
    uint2 xh[XM * BK / 4 / NT];
    auto ldx = [&](int kb) {
        #pragma unroll
        for (int q = 0; q < XM * BK / 4 / NT; q++) {
            int c = kb * BK + (tid + q * NT) % (BK / 4) * 4;
            if constexpr (XH) xh[q] = xr[q] ? *(const uint2*)((const u16*)xr[q] + c) : make_uint2(0, 0);
            else xv[q] = xr[q] ? *(const float4*)(xr[q] + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    ldw(kb0);
    if constexpr (PF) ldx(kb0);
    stw();
    for (int kb = kb0; kb < kb1; kb++) {
        if constexpr (!PF) ldx(kb);
        #pragma unroll
        for (int q = 0; q < XM * BK / 4 / NT; q++) {
            int i = tid + q * NT, r = i / (BK / 4), c = (i % (BK / 4)) * 4;
            *(uint2*)(xs + r * P + c) = XH ? xh[q] : make_uint2(h2pack(xv[q].x, xv[q].y), h2pack(xv[q].z, xv[q].w));
        }
        __syncthreads();
        if (kb + 1 < kb1) { ldw(kb + 1); if constexpr (PF) ldx(kb + 1); }
        // Expert tiles are often part full; a warp whose 32 positions are all past cnt has nothing to multiply.
        if (wm < tl.cnt)
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
#if GEMM_WMMA
            // AMD matrix cores: the tile in xs (positions, rows = m) and ws (rows = n) is fed straight in as A and B
            // of D[16x16] += A * B^T. A warp owns MT x NT 16x16 tiles: (32 positions, 32 rows) for the big kernel and
            // one (16 positions, 16 rows) for the small-tile one, whose 8 warps cover 32 positions x 64 rows. Each lane holds 8 results of every tile.
            const int l16 = lane & 15, w0 = STRATA_WMMA_K0(lane);
            constexpr int MT = SM ? 1 : 2, NTW = SM ? 1 : 2;
            strata_hip::strata_hk wa[MT], wb[NTW];
#pragma unroll
            for (int mt = 0; mt < MT; mt++) wa[mt] = strata_hip::strata_ld_wmma(xs + (wm + mt * 16 + l16) * P + kk + w0);
#pragma unroll
            for (int nt = 0; nt < NTW; nt++) wb[nt] = strata_hip::strata_ld_wmma(ws + (wn + nt * 16 + l16) * P + kk + w0);
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NTW; nt++) {
                    float* t = accw[mt * NTW + nt];
                    strata_hip::strata_f8 c, r;
#pragma unroll
                    for (int i = 0; i < 8; i++) c[i] = t[i];
                    r = strata_hip::strata_wmma(wa[mt], wb[nt], c);
#pragma unroll
                    for (int i = 0; i < 8; i++) t[i] = r[i];
                }
#elif __CUDA_ARCH__ < 800 && GEMM_TC
            // Volta: eight m8n8k4 ops replace one m16n8k16 for the same 16-deep k step. The four computations of
            // each instruction are selected by c = g & 3: SM == false maps them to the four n8 tiles (m8 = j, n8 =
            // c, 32 f32 per lane in accv[0..3]); SM == true maps them to the four 8x8 quadrants of the 16x16 warp
            // tile (m8 = c >> 1, n8 = c & 1, accv[0] only). A depends on m8 only (broadcast across c), B on n8.
            const int c = g & 3, hi = g >> 2;
            #pragma unroll
            for (int j = 0; j < (SM ? 1 : 4); j++) {
                int m8 = SM ? (c >> 1) : j, n8 = SM ? (c & 1) : c;
                const u16* pa = xs + (wm + 8 * m8 + t + 4 * hi) * P + kk;
                const u16* pb = ws + (wn + 8 * n8 + t + 4 * hi) * P + kk;
                #pragma unroll
                for (int ks = 0; ks < 4; ks++) {
                    u32 a0 = ld_s32(pa + 4 * ks), a1 = ld_s32(pa + 4 * ks + 2);
                    u32 b0 = ld_s32(pb + 4 * ks), b1 = ld_s32(pb + 4 * ks + 2);
                    mma884(accv[j], a0, a1, b0, b1);
                }
            }
#else
            constexpr int MT = SM ? SMX : 2, NT8 = SM ? 2 : 4, MS = SM ? 32 : 16;
            u32 a[2][4], b[4][2];
            #pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                const u16* p = xs + (wm + mt * MS + g) * P + kk + 2 * t;
                a[mt][0] = ld_s32(p); a[mt][1] = ld_s32(p + 8 * P); a[mt][2] = ld_s32(p + 8); a[mt][3] = ld_s32(p + 8 * P + 8);
            }
            #pragma unroll
            for (int nt = 0; nt < NT8; nt++) {
                const u16* p = ws + (wn + nt * 8 + g) * P + kk + 2 * t;
                b[nt][0] = ld_s32(p); b[nt][1] = ld_s32(p + 8);
            }
            #pragma unroll
            for (int mt = 0; mt < MT; mt++)
                #pragma unroll
                for (int nt = 0; nt < NT8; nt++) mma16816(acc[mt][nt], a[mt][0], a[mt][1], a[mt][2], a[mt][3], b[nt][0], b[nt][1]);
#endif
        }
        __syncthreads();
        if (kb + 1 < kb1) stw();
    }
#if GEMM_WMMA
    // D layout of the AMD WMMA: the lane keeps column lane & 15 and rows STRATA_WMMA_ROW(lane, 0..7) of each tile.
    {
        const int l16 = lane & 15;
        constexpr int MT = SM ? 1 : 2, NTW = SM ? 1 : 2;
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < NTW; nt++) {
                int n = n0 + wn + nt * 16 + l16;
                if (n >= rows) continue;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    int r = wm + mt * 16 + STRATA_WMMA_ROW(lane, i);
                    if (r >= tl.cnt) continue;
                    float* yr = y + (size_t)(tl.m0 + r) * y_stride;
                    float v = accw[mt * NTW + nt][i] * sc;
                    yr[n] = act == 0 ? v : act == 1 ? silu(yr[n]) * v : yr[n] + v;
                }
            }
    }
#elif __CUDA_ARCH__ < 800 && GEMM_TC
    // m8n8k4 D layout (PTX ISA 8.5 §9.7.13.4.1): register i = 4*p4 + 2*p2 + e sits at row (t & 1) + 2*p2 + 4*hi
    // and column (t & 2) + 4*p4 + e of the 8x8 tile. For each fixed c, lanes {4c..4c+3} and {16+4c..19+4c} cover
    // that tile exactly once; the tile itself is picked by c (n8 = c) and j (m8 = j), or by c alone for SM.
    const int c = g & 3, hi = g >> 2;
    #pragma unroll
    for (int j = 0; j < (SM ? 1 : 4); j++)
        #pragma unroll
        for (int p4 = 0; p4 < 2; p4++)
            #pragma unroll
            for (int p2 = 0; p2 < 2; p2++) {
                int r = wm + 8 * (SM ? (c >> 1) : j) + (t & 1) + 2 * p2 + 4 * hi;
                int n = n0 + wn + 8 * (SM ? (c & 1) : c) + (t & 2) + 4 * p4;
                if (r >= tl.cnt) continue;
                float* yr = y + (size_t)(tl.m0 + r) * y_stride;
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    if (n + e >= rows) break;
                    float v = accv[j][4 * p4 + 2 * p2 + e] * sc;
                    yr[n + e] = act == 0 ? v : act == 1 ? silu(yr[n + e]) * v : yr[n + e] + v;
                }
            }
#else
    #pragma unroll
    for (int mt = 0; mt < (SM ? SMX : 2); mt++)
        #pragma unroll
        for (int nt = 0; nt < (SM ? 2 : 4); nt++)
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                int r = wm + mt * (SM ? 32 : 16) + g + 8 * h, n = n0 + wn + nt * 8 + 2 * t;
                if (r >= tl.cnt) continue;
                float* yr = y + (size_t)(tl.m0 + r) * y_stride;
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    if (n + e >= rows) break;
                    float v = acc[mt][nt][2 * h + e] * sc;
                    yr[n + e] = act == 0 ? v : act == 1 ? silu(yr[n + e]) * v : yr[n + e] + v;
                }
            }
#endif
    // Split K with cnt: the last segment of a tile to finish adds the partial sums of all segments into yo, in
    // gemm_splitk_sum's order (the same bits), and clears the tile's counter for the next launch.
    if (cnt && gridDim.z > 1) {
        __shared__ int last;
        __threadfence();
        __syncthreads();
        int* c = cnt + blockIdx.y * gridDim.x + blockIdx.x;
        if (tid == 0) last = atomicAdd(c, 1) == (int)gridDim.z - 1;
        __syncthreads();
        if (!last) return;
        __threadfence();
        const float* part = y - (size_t)blockIdx.z * nd * y_stride;
        // 4 consecutive results a thread, all segments' loads in flight before the adds (gemm_raw splits at most 8).
        const int ks = gridDim.z;
        for (int i = tid * 4; i < tl.cnt * 64; i += NT * 4) {
            int r = tl.m0 + i / 64, n = n0 + i % 64;
            if (n >= rows) continue;
            float4 p[8];
            #pragma unroll
            for (int z = 0; z < 8; z++)
                if (z < ks) p[z] = __ldcg((const float4*)(part + (size_t)z * nd * y_stride + (size_t)r * y_stride + n));
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            #pragma unroll
            for (int z = 0; z < 8; z++)
                if (z < ks) { v.x += p[z].x; v.y += p[z].y; v.z += p[z].z; v.w += p[z].w; }
            float* yr = yo + (size_t)r * yo_stride + n;
            float vv[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int e = 0; e < 4; e++)
                if (n + e < rows) yr[e] = yact == 0 ? vv[e] : yact == 1 ? silu(yr[e]) * vv[e] : yr[e] + vv[e];
        }
        if (tid == 0) *c = 0;
    }
}

#ifndef GEMM_BM
#define GEMM_BM 128
#endif
#ifndef MMA_AMD
#define MMA_AMD 0
#endif
#ifndef GEMM_BK
#define GEMM_BK 64
#endif
#ifndef GEMM_MIN_BLOCKS
#define GEMM_MIN_BLOCKS 1
#endif
static_assert(GEMM_BM % 32 == 0, "GEMM_BM must be a multiple of 32 (warp rows)");
static_assert(GEMM_BK % 8 == 0, "GEMM_BK must be a multiple of 8 (one super-block sub-tile)");
static_assert((64 * (GEMM_BK / 8)) % (2 * GEMM_BM) == 0, "whole W groups per thread");
#if GEMM_MIN_BLOCKS > 1
#define GEMM_LAUNCH_BOUNDS __launch_bounds__(GEMM_BM * 2, GEMM_MIN_BLOCKS)
#else
#define GEMM_LAUNCH_BOUNDS __launch_bounds__(GEMM_BM * 2)
#endif
// gemmm_* (batched decode of 33 to 64 positions, tiles == 0): 64 positions a block, x as halves (x_to_f16). With mma16816, the SM layout
// over two 32-position halves; elsewhere gemm_*'s big tile.
#if GEMM_WMMA || (__CUDA_ARCH__ < 800 && GEMM_TC)
#define GEMMM_BODY(T, SBB) gemm_q<T, SBB, GEMM_BM, GEMM_BK, false, 1, true>(tiles, wd, nd, x, x_stride, xrow, y, y_stride, rows, n64, act, sc, yo, yo_stride, yact, cnt)
#else
#define GEMMM_BODY(T, SBB) gemm_q<T, SBB, GEMM_BM, GEMM_BK, true, 2, true>(tiles, wd, nd, x, x_stride, xrow, y, y_stride, rows, n64, act, sc, yo, yo_stride, yact, cnt)
#endif
#define DEF_GEMM(T, NAME, SBB)                                                                                    \
    extern "C" __global__ void GEMM_LAUNCH_BOUNDS gemm_##NAME(const GemmTile* tiles, const u8* wd, int nd,         \
            const float* x, int x_stride, const int* xrow, float* y, int y_stride, int rows, int n64, int act, float sc) {  \
        gemm_q<T, SBB, GEMM_BM, GEMM_BK, false>(tiles, wd, nd, x, x_stride, xrow, y, y_stride, rows, n64, act, sc); \
    }                                                                                                             \
    extern "C" __global__ void GEMM_LAUNCH_BOUNDS gemms_##NAME(const GemmTile* tiles, const u8* wd, int nd,        \
            const float* x, int x_stride, const int* xrow, float* y, int y_stride, int rows, int n64, int act, float sc) {  \
        gemm_q<T, SBB, GEMM_BM, GEMM_BK, true>(tiles, wd, nd, x, x_stride, xrow, y, y_stride, rows, n64, act, sc);  \
    }                                                                                                             \
    extern "C" __global__ void __launch_bounds__(GEMM_BM * 2, 3) gemmm_##NAME(const GemmTile* tiles, const u8* wd, int nd,  \
            const float* x, int x_stride, const int* xrow, float* y, int y_stride, int rows, int n64, int act, float sc,  \
            float* yo, int yo_stride, int yact, int* cnt) {                                                             \
        GEMMM_BODY(T, SBB);                                                                                             \
    }
QTYPES(DEF_GEMM)
#if STRATA_HIP
DEF_GEMM(141, mxfp8, 264)  // the f16 inputs and sums of the BF16 GEMM of the same values: its bits

// x rows for gemmf8_mxfp8: cols E4M3 codes a row, then (after all n rows) a power of two a row. The largest value of a
// row lands in 128 .. 256 of E4M3's 448; the rest round to the nearest code, ties to even (Basalt's 8-bit activations, as
// papillon's Vulkan quant_f8a).
extern "C" __global__ void quant_f8x(const float* x, int x_stride, u8* out, int n, int cols) {
    const int r = blockIdx.x;
    const float4* xr = (const float4*)(x + (size_t)r * x_stride);
    float m = 0.0f;
    for (int c = threadIdx.x; c < cols / 4; c += blockDim.x) {
        float4 a = xr[c];
        m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
    }
    m = block_max(m);
    int ex = 0;
    if (m > 0.0f) frexpf(m, &ex);
    const int k = m > 0.0f ? min(max(8 - ex, -120), 120) : 0;
    const float f = __uint_as_float((u32)(127 + k) << 23);
    if (threadIdx.x == 0) ((float*)(out + (size_t)n * cols))[r] = __uint_as_float((u32)(127 - k) << 23);
    for (int c = threadIdx.x; c < cols / 4; c += blockDim.x) {
        const float4 a = xr[c];
        const float v[4] = {a.x * f, a.y * f, a.z * f, a.w * f};
        u32 w = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            // Adding 2^(e + 20) leaves 3 bits after v's leading one (e >= -6: subnormals keep steps of 2^-9). The result
            // times 2^-8 is an f16 whose exponent and top 3 mantissa bits are the code.
            const float av = fabsf(v[i]), big = __uint_as_float((max(__float_as_uint(av) >> 23, 121u) + 20) << 23);
            const float q = (av + big) - big;
            w |= ((u32)f2h(q * (1.0f / 256.0f)) >> 7 | (__float_as_uint(v[i]) >> 24 & 0x80u)) << (8 * i);
        }
        ((u32*)(out + (size_t)r * cols))[c] = w;
    }
}

// gemm_q's dense product (tiles == 0) of an MXFP8 matrix on the E4M3 matrix cores: x from quant_f8x, the weight codes as
// they are. The two 16-deep products of a block of 32 run from zero and are added times the block's scale. The weights go
// from VRAM into registers and shared memory carries only x (papillon's gemm_f8d, after Radiance); the next K step is
// always loaded, the last one again, without a branch. Grid, block, SM and act as gemm_q. The codes 0x7F and 0xFF, which
// `repack_fp8` never writes, would be NaN.
#if GEMM_WMMA && STRATA_WMMA_FP8
template <bool SM>
__device__ __forceinline__ void gemm_f8(const u8* w, int nd, const u8* x, const float* xsc, float* y, int y_stride, int rows, int n64, int act, float sc) {
    constexpr int P = 72, XM = SM ? 32 : 128, MT = SM ? 1 : 2, NT = SM ? 1 : 2, XB = XM * 64 / 256;  // P: no two of 16 rows in one bank
    __shared__ __align__(16) signed char xs[XM * P];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, l16 = lane & 15, w0 = STRATA_WMMA_K0(lane), cols = n64 * 64;
    const int wm = SM ? 16 * (warp & 1) : (warp >> 1) * 32, wn = SM ? 16 * (warp >> 1) : (warp & 1) * 32;
    const int m0 = blockIdx.y * XM, n0 = blockIdx.x * 64, cnt = min(XM, nd - m0);
    // X: XB bytes a thread, row xr, from byte xo of a step. Rows past cnt read the last one; their results are not stored.
    const int xr = tid / (64 / XB), xo = tid % (64 / XB) * XB;
    const u8* xp = x + (size_t)(m0 + min(xr, cnt - 1)) * cols + xo;
    const u8* wp[NT];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) wp[nt] = w + (size_t)min(n0 + wn + nt * 16 + l16, rows - 1) * (cols / 32 * 33);
    struct Step { uint2 x[XB / 8], w[NT][4]; u32 e[NT][2]; } s, next;
    auto load = [&](Step& t, int kb) {
#pragma unroll
        for (int i = 0; i < XB / 8; i++) t.x[i] = *(const uint2*)(xp + kb * 64 + 8 * i);
#pragma unroll
        for (int nt = 0; nt < NT; nt++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const u8* b = wp[nt] + 33 * (2 * kb + h);
                t.e[nt][h] = b[0];
                t.w[nt][2 * h] = ld8u(b + 1 + w0); t.w[nt][2 * h + 1] = ld8u(b + 17 + w0);
            }
    };
    strata_hip::strata_f8 acc[MT][NT], zero;
#pragma unroll
    for (int i = 0; i < 8; i++) zero[i] = 0.0f;
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) acc[mt][nt] = zero;
    load(s, 0);
    for (int kb = 0; kb < n64; kb++) {
#pragma unroll
        for (int i = 0; i < XB / 8; i++) *(uint2*)(xs + xr * P + xo + 8 * i) = s.x[i];
        __syncthreads();
        load(next, min(kb + 1, n64 - 1));
        if (wm < cnt)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            strata_hip::strata_ik a[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int j = 0; j < 2; j++) a[mt][j] = strata_hip::strata_ld_wmma_i8(xs + (wm + mt * 16 + l16) * P + 32 * h + 16 * j + w0);
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                strata_hip::strata_ik b[2];
#pragma unroll
                for (int j = 0; j < 2; j++) { b[j][0] = (int)s.w[nt][2 * h + j].x; b[j][1] = (int)s.w[nt][2 * h + j].y; }
                const float d = e8m0(s.e[nt][h]);
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    strata_hip::strata_f8 p = strata_hip::strata_wmma_fp8(a[mt][1], b[1], strata_hip::strata_wmma_fp8(a[mt][0], b[0], zero));
#pragma unroll
                    for (int i = 0; i < 8; i++) acc[mt][nt][i] += p[i] * d;
                }
            }
        }
        __syncthreads();
        s = next;
    }
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int n = n0 + wn + nt * 16 + l16;
            if (n >= rows) continue;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int r = wm + mt * 16 + STRATA_WMMA_ROW(lane, i);
                if (r >= cnt) continue;
                float* yr = y + (size_t)(m0 + r) * y_stride;
                const float v = acc[mt][nt][i] * (xsc[m0 + r] * sc);
                yr[n] = act == 0 ? v : act == 1 ? silu(yr[n]) * v : yr[n] + v;
            }
        }
}
extern "C" __global__ void __launch_bounds__(256) gemmf8_mxfp8(const u8* w, int nd, const u8* x, const float* xsc, float* y, int y_stride, int rows, int n64, int act, float sc) { gemm_f8<false>(w, nd, x, xsc, y, y_stride, rows, n64, act, sc); }
extern "C" __global__ void __launch_bounds__(256) gemmf8s_mxfp8(const u8* w, int nd, const u8* x, const float* xsc, float* y, int y_stride, int rows, int n64, int act, float sc) { gemm_f8<true>(w, nd, x, xsc, y, y_stride, rows, n64, act, sc); }
#endif
#endif

// x (nd rows of cols floats, cols % 4 == 0) as halves for gemmm_*: the same h2pack rounding gemm_q applies.
extern "C" __global__ void x_to_f16(const float* x, int x_stride, int nd, int cols, u16* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, c4 = cols / 4;
    if (i >= nd * c4) return;
    int r = i / c4, c = i % c4 * 4;
    float4 v = *(const float4*)(x + (size_t)r * x_stride + c);
    *(uint2*)(out + (size_t)r * cols + c) = make_uint2(h2pack(v.x, v.y), h2pack(v.z, v.w));
}

// Sums the ks segments of a split-K gemm (part: ks x nd x rows) in order into y, with gemm_q's act.
extern "C" __global__ void gemm_splitk_sum(const float* part, int ks, int nd, int rows, float* y, int y_stride, int act) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nd * rows) return;
    float v = 0.f;
    for (int z = 0; z < ks; z++) v += part[(size_t)z * nd * rows + i];
    float* yr = y + (size_t)(i / rows) * y_stride + i % rows;
    *yr = act == 0 ? v : act == 1 ? silu(*yr) * v : *yr + v;
}

// ---- prefill GEMM on int8 tensor cores (integer weight types) ----
// X is first quantized by quant_q8 into q8 rows: cols int8, then cols / 32 f32 scales, then cols / 16 f32 sums of the
// dequantized values (row bytes Q8_ROW(cols)). Weights come from QI<T> as int8 with a scale (and min) per 16, and each
// 16-deep int32 mma result is scaled into f32 accumulators: y += dx dw sum(qx qw) - m_w sum(dx qx).
// Same tiles, grid and block as gemm_q; K steps of 64 with X double-buffered by cp.async.
#define Q8_ROW(cols) ((cols) + (cols) / 8 + (cols) / 4)

// The q8 row `o` (Q8_ROW(cols) bytes) of the 16 values v[0..16) at columns i.. : int8, the scale of its 32 (or, under
// LLAMA_Q8, 16) and the sum of its dequantized values. The two threads holding neighbouring 16-blocks (i / 16 even and
// odd) both call it, in one warp. quant_q8 and the kernels that quantize what they produce share it, so the rows are the same bits.
__device__ __forceinline__ void q8_row16(const float* v, int i, u8* o, int cols) {
    float mx = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; j++) mx = fmaxf(mx, fabsf(v[j]));
#if LLAMA_Q8
    float d, id;
    {
        float sv = 0.f; int si = 1 << 30;
        for (int j = 0; j < 16; j++) if (fabsf(v[j]) == mx && si > i + j) { sv = v[j]; si = i + j; }
        q8k_scale<16>(sv, si, d, id);
    }
#else
    mx = fmaxf(mx, __shfl_xor_sync(__activemask(), mx, 1));  // lanes 2k, 2k + 1 share one 32-block
    float d = mx / 127.0f, id = mx > 0.0f ? 127.0f / mx : 0.0f;
#endif
    int q[16], sum = 0;
    #pragma unroll
    for (int j = 0; j < 16; j++) { q[j] = __float2int_rn(v[j] * id); sum += q[j]; }
    *(int4*)(o + i) = make_int4(pack4(q[0], q[1], q[2], q[3]), pack4(q[4], q[5], q[6], q[7]),
                                pack4(q[8], q[9], q[10], q[11]), pack4(q[12], q[13], q[14], q[15]));
    if (!(i & 16)) ((float*)(o + cols))[i / 32] = d;
    ((float*)(o + cols + cols / 8))[i / 16] = d * (float)sum;
}

// grid = rows of x, block = 256: q8 row r of out = x row r.
extern "C" __global__ void quant_q8(const float* x, int x_stride, u8* out, int cols) {
    const float* xr = x + (size_t)blockIdx.x * x_stride;
    u8* o = out + (size_t)blockIdx.x * Q8_ROW(cols);
    for (int i = threadIdx.x * 16; i < cols; i += blockDim.x * 16) {
        float v[16];
        #pragma unroll
        for (int j = 0; j < 4; j++) *(float4*)(v + 4 * j) = *(const float4*)(xr + i + 4 * j);
        q8_row16(v, i, o, cols);
    }
}

// int8 tensor-core mma (sm_80+). On Turing the int8 path is not built: gemm_raw uses the f16 GEMM there.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_s8_16816(int* c, u32 a0, u32 a1, u32 b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void mma_s8_16832(int* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// int -> float for |c| < 2^22 without the quarter-rate I2F: 2^23 + 2^22 + c has c in its low mantissa bits.
__device__ __forceinline__ float i2f_small(int c) { return __int_as_float(0x4B400000 + c) - 12582912.0f; }
// The mma with every accumulator starting at I2F_BIAS: d = I2F_BIAS + sum, so i2f_small's integer add comes free.
#define I2F_BIAS 0x4B400000
__device__ __forceinline__ void mma_s8_16816_b(int* d, u32 a0, u32 a1, u32 b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a0), "r"(a1), "r"(b0), "r"(I2F_BIAS));
}
__device__ __forceinline__ void mma_s8_16832_b(int* d, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(I2F_BIAS));
}
#endif  // __CUDA_ARCH__ >= 800
// Weight types whose scale (and min) is constant over 32 weights: one 32-deep mma per scale.
template <int T> __host__ __device__ constexpr bool scale32() { return T == 42 || T == 34 || T == 143 || T == 35 || T == 2 || T == 3 || T == 6 || T == 7 || T == 8 || T == 12 || T == 13 || T == 16 || T == 19 || T == 18 || T == 21 || T == 23 || T == 39; }
// Volta (sm_70) has no cp.async (sm_80+). There the copy is a synchronous typed load/store by the same thread,
// which is also why the "wait" sites need no thread barrier (see the audit at attn_decode_t / attn_prefill_t).
// Zero fill: with `ok == false` the source is not read at all (cp.async's size operand 0 contract) and `dst`
// receives zeros. The explicit `if (ok)` branch keeps ptxas from hoisting an unconditional ld.global; all current
// sm_70 call sites pass a valid source anyway (prefill clamps the row to `last`, decode always passes true), so
// the branch is a contract, not a hot path. The store is a typed C++ store through the same pointer type the
// reader uses (uint4/uint2, like ldh_raw), so the compiler sees the alias; st.shared asm would hide it and let
// the typed reads be reordered. The trailing empty asm is a compiler barrier only (not a thread barrier): no
// reader can be hoisted above the store.
#if __CUDA_ARCH__ < 800
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool ok) {
    uint4 v = make_uint4(0, 0, 0, 0);
    if (ok) v = *(const uint4*)src;
    *(uint4*)dst = v;
    asm volatile("" ::: "memory");
}
__device__ __forceinline__ void cp_async8(void* dst, const void* src, bool ok) {
    uint2 v = make_uint2(0, 0);
    if (ok) v = *(const uint2*)src;
    *(uint2*)dst = v;
    asm volatile("" ::: "memory");
}
__device__ __forceinline__ void cp_async_commit() {}
template <int N> __device__ __forceinline__ void cp_async_wait() {}
#else
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // No cp.async before sm_80: copy through registers. A predicated-off cp.async still zero-fills its 16 bytes,
    // and the kernels rely on that for rows past the last one, so the fallback writes zeros too.
    if (ok) *(uint4*)dst = *(const uint4*)src; else *(uint4*)dst = make_uint4(0, 0, 0, 0);
#else
    unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(ok ? 16 : 0));
#endif
}
__device__ __forceinline__ void cp_async8(void* dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    if (ok) *(uint2*)dst = *(const uint2*)src; else *(uint2*)dst = make_uint2(0, 0);
#else
    unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(d), "l"(src), "r"(ok ? 8 : 0));
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;");
#endif
}
template <int N> __device__ __forceinline__ void cp_async_wait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(N));
#endif
}
#endif

// sm_80+ int8 tensor-core path, and TU116/TU117 (MMA_FMA) native __dp4a path, and RDNA3/4 (gfx11/gfx12) int8 WMMA.
// SM: as in gemm_q (gemmis_*, the tiles of at most 32 positions, 16 x 16 outputs per warp).
// HIP has neither mma.sync nor CUDA's int8 tensor cores: it takes the __dp4a body or, where compat.h has the 8-bit
// WMMA intrinsic, the GEMMI_WMMA body. Both keep the selection inside this family: a global MMA_FMA define would
// also flip the f16 prefill attention's CUDA-core branch, whose guards exclude STRATA_HIP but whose comment then lies
// about why.
#if STRATA_HIP
#define GEMMI_DP4A 1
#else
#define GEMMI_DP4A MMA_FMA
#endif
// The 8-bit WMMA (compat.h): ~3 cycles a 16x16x16 tile against the f16 form's 16, but it accumulates int32, so a
// weight scale needs its own fold. It runs where the card has the intrinsic and STRATA_HIP_WMMA is on.
#if STRATA_HIP && STRATA_WMMA && GEMM_WMMA
#define GEMMI_WMMA 1
#else
#define GEMMI_WMMA 0
#endif
// gfx1200 and gfx1201: gemmi_r_* (below) instead of gemmi_*. `gemmi_r_arch` in src/hip/mod.rs is the same condition.
#if GEMMI_WMMA && STRATA_WMMA_K == 8
#define GEMMI_R 1
#else
#define GEMMI_R 0
#endif
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800 || GEMMI_DP4A
template <int T, int SBB, int BM, bool SM, bool RP = false>
__device__ __forceinline__ void gemmi_q(const GemmTile* tiles, const u8* wd, int nd, const u8* __restrict__ x,
                                        const int* xrow, float* y, int y_stride, int rows, int n64, int act, float sc) {
    // smem pitch in bytes: 64 int8 + 16 of padding, which keeps rows 16-byte aligned for the vector copies. The
    // pitch is not bank-conflict free (80 / 4 = 20 words, period 8, so rows r and r + 8 collide); a 72-byte pitch
    // would separate all sixteen rows, but this body is fold-bound rather than fragment-read-bound, and the CUDA
    // tensor-core branch shares the layout.
    constexpr int P = 80, XM = SM ? 32 : BM;
#if GEMMI_DP4A || GEMMI_WMMA
    constexpr int NB = 1;
#else
    constexpr int NB = 2;
#endif
    static_assert(BM == 128, "one X row half per thread");
    __shared__ __align__(16) signed char xq[NB][XM * P], wq[64 * P];
    __shared__ __align__(16) float xd[NB][XM][2], xsum[NB][XM][4];
    __shared__ __align__(16) float2 wdm[4][64];  // W scale and min per 16 weights: [16-group][row]
    GemmTile tl = tiles ? tiles[blockIdx.y] : GemmTile{wd, (int)blockIdx.y * XM, min(XM, nd - (int)blockIdx.y * XM)};
    if (tiles && (tl.cnt <= 32) != SM) return;
    int n0 = blockIdx.x * 64, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int wm = SM ? 16 * (warp & 1) : (warp >> 1) * 32, wn = SM ? 16 * (warp >> 1) : (warp & 1) * 32, cols = n64 * 64;
    // X: thread copies 32 int8 (half of the row's 64) of row xr_, plus the row's scales (xh = 0) or sums (xh = 1).
    int xr_ = tid >> 1, xh = tid & 1;
    bool xok = xr_ < tl.cnt;
    const u8* xp = x + (size_t)(xok ? (xrow ? xrow[tl.m0 + xr_] : tl.m0 + xr_) : 0) * Q8_ROW(cols);
    auto ldx = [&](int kb) {
#if GEMMI_DP4A || GEMMI_WMMA
        int b = 0;
#else
        int b = kb & 1;
#endif
        if (SM && xr_ >= XM) { cp_async_commit(); return; }
        cp_async16(&xq[b][xr_ * P + xh * 32], xp + kb * 64 + xh * 32, xok);
        cp_async16(&xq[b][xr_ * P + xh * 32 + 16], xp + kb * 64 + xh * 32 + 16, xok);
        if (xh) cp_async16(&xsum[b][xr_][0], xp + cols + cols / 8 + kb * 16, xok);
        else cp_async8(&xd[b][xr_][0], xp + cols + kb * 8, xok);
        cp_async_commit();
    };
    // W: thread decodes the 16 weights (subs 2 wi, 2 wi + 1 of the step) of row wr_.
    int wr_ = tid >> 2, wi = tid & 3;
    const size_t rp_stride = (size_t)(((cols + cols / 16 + cols / 128) + 15) & ~15);
    const u8* wp = n0 + wr_ < rows ? tl.w + (size_t)(n0 + wr_) * (RP ? rp_stride : ROWB(cols, SBB)) : nullptr;
    const bool v16 = ((size_t)tl.w & 15) == 0 && ROWB(cols, SBB) % 16 == 0;  // QI::get2's 16-byte loads
    float acc[2][4][4] = {};
#if GEMMI_WMMA
    // The WMMA path's own f32 accumulator, a float2 per slot as the 8-bit intrinsic's output: accw[t * NTW + nt][i]
    // is position STRATA_WMMA_ROW(lane, i) of tile t, weight row wn + nt * 16 + (lane & 15) — the layout the tail of
    // this function stores. It is separate from `acc` because a sum of int32 (the WMMA's D) is folded here with the
    // activation and weight scales, while `acc` keeps the dp4a and tensor-core paths' per-lane shape untouched.
    float accw[4][8] = {};
#endif
    const int nk = n64;
    // W step kb is decoded into registers during step kb - 1's mma and stored after it.
    int lo0, hi0, lo1, hi1; float wd0, wm0;
    auto ldw = [&](int kb) {
        lo0 = hi0 = lo1 = hi1 = 0; wd0 = wm0 = 0.f;
        float d1, m1;
        if (wp) {
            if constexpr (RP) {
                // Repacked Q6_K row: cols int8, cols/16 int8 scales, cols/128 bytes of per-256 f16 d, padded to a
                // 16-byte stride. The bytes are the QI<14>::get outputs; d*sc is the same product as unrepacked.
                const u8* row = tl.w + (size_t)(n0 + wr_) * rp_stride;
                const int4 q = *(const int4*)(row + kb * 64 + wi * 16);
                lo0 = q.x; hi0 = q.y; lo1 = q.z; hi1 = q.w;
                wd0 = ldh(row + cols + cols / 16 + 2 * (kb >> 2)) * (float)((const signed char*)(row + cols))[kb * 4 + wi];
            } else {
            const u8* sbp = wp + (size_t)(kb >> 2) * SBB;
            int sub = (kb & 3) * 8 + 2 * wi;
            if constexpr (T == 12) {
                if (v16) { QI<12>::get2(sbp, sub, lo0, hi0, lo1, hi1, wd0, wm0); return; }
            }
            QI<T>::get(sbp, sub, lo0, hi0, wd0, wm0);
            QI<T>::get(sbp, sub + 1, lo1, hi1, d1, m1);
            }
        }
    };
    auto stw = [&]() {
        *(int4*)(wq + wr_ * P + wi * 16) = make_int4(lo0, hi0, lo1, hi1);
        wdm[wi][wr_] = make_float2(wd0, wm0);
    };
    ldx(0);
    ldw(0);
    stw();
    for (int kb = 0; kb < nk; kb++) {
#if !GEMMI_DP4A && !GEMMI_WMMA
        if (kb + 1 < nk) ldx(kb + 1);
        if (kb + 1 < nk) cp_async_wait<1>(); else cp_async_wait<0>();
#endif
        __syncthreads();
        if (kb + 1 < nk) ldw(kb + 1);
#if GEMMI_DP4A || GEMMI_WMMA
        const int b = 0;
#else
        const int b = kb & 1;
#endif
        constexpr int KS = scale32<T>() ? 32 : 16;  // depth of one mma (one weight scale)
        constexpr int MT = SM ? 1 : 2, NT8 = SM ? 2 : 4;
        // The three bodies below fold the same int32 sums into acc[mt][nt][i]; GEMMI_WMMA writes the 8-bit WMMA's
        // slots directly (i2f_small) and leaves the per-i scale to the store, since a lane's 8 slots share one X row.
        // X scales and sums of the step for this thread's rows (g, g + 8 of each mt), one vector load each.
        float2 xdv[2][2]; float4 xsv[2][2];
        #pragma unroll
        for (int mt = 0; mt < MT; mt++)
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int r = wm + mt * 16 + g + 8 * i;
                xdv[mt][i] = *(const float2*)xd[b][r];
                if (QI<T>::MIN) xsv[mt][i] = *(const float4*)xsum[b][r];
            }
#if GEMMI_DP4A && !GEMMI_WMMA
        #pragma unroll
        for (int h = 0; h < 64 / KS; h++) if (wm < tl.cnt) {
            float da[2][2], sa[2][2], dbv[4][2], mb[4][2];
            #pragma unroll
            for (int mt = 0; mt < MT; mt++)
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    const float* xs = (const float*)&xsv[mt][i];
                    da[mt][i] = h * KS / 32 ? xdv[mt][i].y : xdv[mt][i].x;
                    if (QI<T>::MIN) sa[mt][i] = KS == 32 ? xs[2 * h] + xs[2 * h + 1] : xs[h];
                }
            #pragma unroll
            for (int nt = 0; nt < NT8; nt++) {
                int n = wn + nt * 8;
                float4 q = *(const float4*)&wdm[h * KS / 16][n + 2 * t];
                dbv[nt][0] = q.x; mb[nt][0] = q.y; dbv[nt][1] = q.z; mb[nt][1] = q.w;
            }
            int sum[MT][NT8][4] = {};
            #pragma unroll
            for (int kk = 0; kk < KS; kk += 16) {
                int4 av[MT][2], bv[NT8][2];
                #pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    int r = wm + mt * 16 + g;
                    av[mt][0] = *(const int4*)&xq[0][r * P + h * KS + kk];
                    av[mt][1] = *(const int4*)&xq[0][(r + 8) * P + h * KS + kk];
                }
                #pragma unroll
                for (int nt = 0; nt < NT8; nt++) {
                    int n = wn + nt * 8 + 2 * t;
                    bv[nt][0] = *(const int4*)&wq[n * P + h * KS + kk];
                    bv[nt][1] = *(const int4*)&wq[(n + 1) * P + h * KS + kk];
                }
                #pragma unroll
                for (int mt = 0; mt < MT; mt++)
                    #pragma unroll
                    for (int nt = 0; nt < NT8; nt++)
                        #pragma unroll
                        for (int ri = 0; ri < 2; ri++)
                            #pragma unroll
                            for (int ci = 0; ci < 2; ci++) {
                                int s = sum[mt][nt][2 * ri + ci];
                                s = __dp4a(av[mt][ri].x, bv[nt][ci].x, s);
                                s = __dp4a(av[mt][ri].y, bv[nt][ci].y, s);
                                s = __dp4a(av[mt][ri].z, bv[nt][ci].z, s);
                                s = __dp4a(av[mt][ri].w, bv[nt][ci].w, s);
                                sum[mt][nt][2 * ri + ci] = s;
                            }
            }
            #pragma unroll
            for (int mt = 0; mt < MT; mt++)
                #pragma unroll
                for (int nt = 0; nt < NT8; nt++)
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        float f = (float)sum[mt][nt][i] * (da[mt][i >> 1] * dbv[nt][i & 1]);
                        if (QI<T>::MIN) f -= sa[mt][i >> 1] * mb[nt][i & 1];
                        acc[mt][nt][i] += f;
                    }
        }
        __syncthreads();
        if (kb + 1 < nk) { ldx(kb + 1); stw(); }
#elif GEMMI_WMMA
        // One int8 WMMA per 16 columns, its int32 sum folded into the f32 accumulator with this position's activation
        // scale and the 16-group's weight scale d (and min m). A lane's 8 slots are 8 positions of one weight row:
        // accw[mt * NTW + nt][i] is position STRATA_WMMA_ROW(lane, i) of tile mt, weight row wn + nt * 16 + (lane & 15).
        constexpr int NTW = SM ? 1 : 2;
        const int l16 = lane & 15, w0 = STRATA_WMMA_K0(lane);
        #pragma unroll
        for (int h = 0; h < 64 / KS; h++) if (wm < tl.cnt) {
            strata_hip::strata_i8 sum[2][NTW];
            #pragma unroll
            for (int s = 0; s < KS / 16; s++) {
                const int kk = h * KS + s * 16;
                #pragma unroll
                for (int mt = 0; mt < MT; mt++)
                    #pragma unroll
                    for (int nt = 0; nt < NTW; nt++) {
                        strata_hip::strata_ik a = strata_hip::strata_ld_wmma_i8(&xq[0][(wm + mt * 16 + l16) * P + kk + w0]);
                        strata_hip::strata_ik bw = strata_hip::strata_ld_wmma_i8(&wq[(wn + nt * 16 + l16) * P + kk + w0]);
                        // A 32-column weight scale chains its two 16-column steps in int32: exact (32 * 127^2 < 2^22)
                        // and one fold instead of two. A 16-column scale folds inside the s step instead.
                        sum[mt][nt] = strata_hip::strata_wmma_i8(a, bw, s == 0 ? strata_hip::strata_i8_zero() : sum[mt][nt]);
                    }
                if constexpr (KS == 16) {
                    #pragma unroll
                    for (int mt = 0; mt < MT; mt++)
                        #pragma unroll
                        for (int nt = 0; nt < NTW; nt++) {
                            const float2 dm = *(const float2*)&wdm[h][wn + nt * 16 + l16];
                            #pragma unroll
                            for (int i = 0; i < 8; i++) {
                                const int r = wm + mt * 16 + STRATA_WMMA_ROW(lane, i);
                                const float2 xs = *(const float2*)&xd[0][r];
                                float f = (float)sum[mt][nt][i] * ((kk % 64 >= 32 ? xs.y : xs.x) * dm.x);
                                if (QI<T>::MIN) f -= ((const float*)&xsum[0][r])[h] * dm.y;
                                accw[mt * NTW + nt][i] += f;
                            }
                        }
                }
            }
            if constexpr (KS == 32) {
                // The group's scale is one pair (wdm[h] for both halves: QI<T>::get indexes d/m by e / 32) and the
                // min term needs the two per-16 X sums of the 32 columns, side by side.
                #pragma unroll
                for (int mt = 0; mt < MT; mt++)
                    #pragma unroll
                    for (int nt = 0; nt < NTW; nt++) {
                        // wdm is indexed by 16 columns, the scale is one per 32: entry 2h holds both halves' d and m.
                        const float2 dm = *(const float2*)&wdm[2 * h][wn + nt * 16 + l16];
                        #pragma unroll
                        for (int i = 0; i < 8; i++) {
                            const int r = wm + mt * 16 + STRATA_WMMA_ROW(lane, i);
                            const float2 xs = *(const float2*)&xd[0][r];
                            float f = (float)sum[mt][nt][i] * ((h & 1 ? xs.y : xs.x) * dm.x);
                            if (QI<T>::MIN) {
                                const float* xsv = (const float*)&xsum[0][r];
                                f -= (xsv[2 * h] + xsv[2 * h + 1]) * dm.y;
                            }
                            accw[mt * NTW + nt][i] += f;
                        }
                    }
            }
        }
        __syncthreads();
        if (kb + 1 < nk) { ldx(kb + 1); stw(); }
#else
        #pragma unroll
        for (int h = 0; h < 64 / KS; h++) if (wm < tl.cnt) {
            u32 a[2][4], bw[4][2];
            float da[2][2], sa[2][2], dbv[4][2], mb[4][2];
            #pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                int r = wm + mt * 16 + g;
                const signed char* p = &xq[b][r * P + h * KS + 4 * t];
                a[mt][0] = *(const u32*)p; a[mt][1] = *(const u32*)(p + 8 * P);
                if (KS == 32) { a[mt][2] = *(const u32*)(p + 16); a[mt][3] = *(const u32*)(p + 8 * P + 16); }
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    const float* xs = (const float*)&xsv[mt][i];
                    da[mt][i] = h * KS / 32 ? xdv[mt][i].y : xdv[mt][i].x;
                    if (QI<T>::MIN) sa[mt][i] = KS == 32 ? xs[2 * h] + xs[2 * h + 1] : xs[h];
                }
            }
            #pragma unroll
            for (int nt = 0; nt < NT8; nt++) {
                int n = wn + nt * 8;
                const signed char* p = wq + (n + g) * P + h * KS + 4 * t;
                bw[nt][0] = *(const u32*)p;
                if (KS == 32) bw[nt][1] = *(const u32*)(p + 16);
                float4 q = *(const float4*)&wdm[h * KS / 16][n + 2 * t];
                dbv[nt][0] = q.x; mb[nt][0] = q.y; dbv[nt][1] = q.z; mb[nt][1] = q.w;
            }
            #pragma unroll
            for (int mt = 0; mt < MT; mt++)
                #pragma unroll
                for (int nt = 0; nt < NT8; nt++) {
                    int c[4];
                    if (KS == 32) mma_s8_16832_b(c, a[mt][0], a[mt][1], a[mt][2], a[mt][3], bw[nt][0], bw[nt][1]);
                    else mma_s8_16816_b(c, a[mt][0], a[mt][1], bw[nt][0]);
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        float f = (__int_as_float(c[i]) - 12582912.0f) * (da[mt][i >> 1] * dbv[nt][i & 1]);  // i2f_small
                        if (QI<T>::MIN) f -= sa[mt][i >> 1] * mb[nt][i & 1];
                        acc[mt][nt][i] += f;
                    }
                }
        }
        __syncthreads();
        if (kb + 1 < nk) stw();
#endif
    }
#if GEMMI_WMMA
    // [mt][nt] slot i is weight row n0 + wn + nt * 16 + (lane & 15) of position wm + mt * 16 +
    // STRATA_WMMA_ROW(lane, i); the two differently-shaped tiles (SM's 32 x 32, the big one's 64 x 64) fall out of
    // (NTW, MT) alone.
    {
        constexpr int NTW = SM ? 1 : 2, MTT = SM ? 1 : 2;
        const int l16 = lane & 15;
        #pragma unroll
        for (int mt = 0; mt < MTT; mt++)
            #pragma unroll
            for (int nt = 0; nt < NTW; nt++) {
                int n = n0 + wn + nt * 16 + l16;
                if (n >= rows) continue;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    int r = wm + mt * 16 + STRATA_WMMA_ROW(lane, i);
                    if (r >= tl.cnt) continue;
                    float* yr = y + (size_t)(tl.m0 + r) * y_stride;
                    float v = (float)accw[mt * NTW + nt][i] * sc;
                    yr[n] = act == 0 ? v : act == 1 ? silu(yr[n]) * v : yr[n] + v;
                }
            }
    }
#else
    #pragma unroll
    for (int mt = 0; mt < (SM ? 1 : 2); mt++)
        #pragma unroll
        for (int nt = 0; nt < (SM ? 2 : 4); nt++)
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                int r = wm + mt * 16 + g + 8 * h, n = n0 + wn + nt * 8 + 2 * t;
                if (r >= tl.cnt) continue;
                float* yr = y + (size_t)(tl.m0 + r) * y_stride;
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    if (n + e >= rows) break;
                    float v = acc[mt][nt][2 * h + e] * sc;
                    yr[n + e] = act == 0 ? v : act == 1 ? silu(yr[n + e]) * v : yr[n + e] + v;
                }
            }
#endif
}

// gemmi_q in steps of S (64-deep K steps per barrier), taken only by gemmis_q6_k on sm_80+. Its loop shape makes ptxas
// give gemmis_q6_k 64-76 registers instead of 48: RTX 3060, gemm_expert_throughput, GigaChat4 Q6_K down 3.58 -> 2.54 ms
// at 21 positions an expert (8: 3.21 -> 2.06). Q4_K and the other types stay on gemmi_q: this form made gemmis_q4_k
// 3-5% slower (91 registers, or 76 with __launch_bounds__(256, 3)). S = 2 and 4 were slower than S = 1 for both types
// (21 an expert: Q4_K gate 1.65 -> 1.72 / 1.96 ms, Q6_K down 2.53 -> 2.82 / 2.74 ms).
template <int T, int SBB, int BM, bool SM, int S = 1>
__device__ __forceinline__ void gemmi_qs(const GemmTile* tiles, const u8* wd, int nd, const u8* __restrict__ x,
                                        const int* xrow, float* y, int y_stride, int rows, int n64, int act, float sc) {
    constexpr int P = 64 * S + 16, XM = SM ? 32 : BM;  // smem pitch in bytes: S * 64 int8 + padding (conflict-free fragments, 16-byte aligned rows)
#if GEMMI_DP4A
    constexpr int NB = 1;
    static_assert(S == 1, "the dp4a path steps 64 deep");
#else
    constexpr int NB = 2;
#endif
    static_assert(BM == 128, "one X row half per thread");
    __shared__ __align__(16) signed char xq[NB][XM * P], wq[64 * P];
    __shared__ __align__(16) float xd[NB][XM][2 * S], xsum[NB][XM][4 * S];
    __shared__ __align__(16) float2 wdm[4 * S][64];  // W scale and min per 16 weights: [16-group][row]
    GemmTile tl = tiles ? tiles[blockIdx.y] : GemmTile{wd, (int)blockIdx.y * XM, min(XM, nd - (int)blockIdx.y * XM)};
    if (tiles && (tl.cnt <= 32) != SM) return;
    int n0 = blockIdx.x * 64, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int wm = SM ? 16 * (warp & 1) : (warp >> 1) * 32, wn = SM ? 16 * (warp >> 1) : (warp & 1) * 32, cols = n64 * 64;
    const int nk = n64;
    // X: per step, thread copies 32 int8 (half of the row's 64) of row xr_, plus the row's scales (xh = 0) or sums
    // (xh = 1). Steps past the last (a partial group of S) read zeros.
    int xr_ = tid >> 1, xh = tid & 1;
    bool xok = xr_ < tl.cnt;
    const u8* xp = x + (size_t)(xok ? (xrow ? xrow[tl.m0 + xr_] : tl.m0 + xr_) : 0) * Q8_ROW(cols);
    auto ldx = [&](int kb) {
#if GEMMI_DP4A
        int b = 0;
#else
        int b = (kb / S) & 1;
#endif
        if (SM && xr_ >= XM) { cp_async_commit(); return; }
        #pragma unroll
        for (int s = 0; s < S; s++) {
            bool ok = xok && kb + s < nk;
            cp_async16(&xq[b][xr_ * P + s * 64 + xh * 32], xp + (kb + s) * 64 + xh * 32, ok);
            cp_async16(&xq[b][xr_ * P + s * 64 + xh * 32 + 16], xp + (kb + s) * 64 + xh * 32 + 16, ok);
            if (xh) cp_async16(&xsum[b][xr_][4 * s], xp + cols + cols / 8 + (kb + s) * 16, ok);
            else cp_async8(&xd[b][xr_][2 * s], xp + cols + (kb + s) * 8, ok);
        }
        cp_async_commit();
    };
    // W: per step, thread decodes the 16 weights (subs 2 wi, 2 wi + 1 of the step) of row wr_.
    int wr_ = tid >> 2, wi = tid & 3;
    const u8* wp = n0 + wr_ < rows ? tl.w + (size_t)(n0 + wr_) * ROWB(cols, SBB) : nullptr;
    const bool v16 = ((size_t)tl.w & 15) == 0 && ROWB(cols, SBB) % 16 == 0;  // QI::get2's 16-byte loads
    float acc[2][4][4] = {};
    // W steps kb .. kb + S - 1 are decoded into registers during the previous group's mma and stored after it.
    int lo0[S], hi0[S], lo1[S], hi1[S]; float wd0[S], wm0[S];
    auto ldw = [&](int kb) {
        #pragma unroll
        for (int s = 0; s < S; s++) {
            lo0[s] = hi0[s] = lo1[s] = hi1[s] = 0; wd0[s] = wm0[s] = 0.f;
            float d1, m1;
            if (wp && kb + s < nk) {
                const u8* sbp = wp + (size_t)((kb + s) >> 2) * SBB;
                int sub = ((kb + s) & 3) * 8 + 2 * wi;
                if constexpr (T == 12) {
                    if (v16) { QI<12>::get2(sbp, sub, lo0[s], hi0[s], lo1[s], hi1[s], wd0[s], wm0[s]); continue; }
                }
                QI<T>::get(sbp, sub, lo0[s], hi0[s], wd0[s], wm0[s]);
                QI<T>::get(sbp, sub + 1, lo1[s], hi1[s], d1, m1);
            }
        }
    };
    auto stw = [&]() {
        #pragma unroll
        for (int s = 0; s < S; s++) {
            *(int4*)(wq + wr_ * P + s * 64 + wi * 16) = make_int4(lo0[s], hi0[s], lo1[s], hi1[s]);
            wdm[4 * s + wi][wr_] = make_float2(wd0[s], wm0[s]);
        }
    };
    ldx(0);
    ldw(0);
    stw();
    for (int kb = 0; kb < nk; kb += S) {
#if !GEMMI_DP4A
        if (kb + S < nk) ldx(kb + S);
        if (kb + S < nk) cp_async_wait<1>(); else cp_async_wait<0>();
#endif
        __syncthreads();
        if (kb + S < nk) ldw(kb + S);
#if GEMMI_DP4A
        const int b = 0;
#else
        const int b = (kb / S) & 1;
#endif
        constexpr int KS = scale32<T>() ? 32 : 16;  // depth of one mma (one weight scale)
        constexpr int MT = SM ? 1 : 2, NT8 = SM ? 2 : 4;
        #pragma unroll
        for (int s = 0; s < S; s++) {
        // X scales and sums of the step for this thread's rows (g, g + 8 of each mt), one vector load each.
        float2 xdv[2][2]; float4 xsv[2][2];
        #pragma unroll
        for (int mt = 0; mt < MT; mt++)
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                int r = wm + mt * 16 + g + 8 * i;
                xdv[mt][i] = *(const float2*)&xd[b][r][2 * s];
                if (QI<T>::MIN) xsv[mt][i] = *(const float4*)&xsum[b][r][4 * s];
            }
#if GEMMI_DP4A
        #pragma unroll
        for (int h = 0; h < 64 / KS; h++) if (wm < tl.cnt) {
            float da[2][2], sa[2][2], dbv[4][2], mb[4][2];
            #pragma unroll
            for (int mt = 0; mt < MT; mt++)
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    const float* xs = (const float*)&xsv[mt][i];
                    da[mt][i] = h * KS / 32 ? xdv[mt][i].y : xdv[mt][i].x;
                    if (QI<T>::MIN) sa[mt][i] = KS == 32 ? xs[2 * h] + xs[2 * h + 1] : xs[h];
                }
            #pragma unroll
            for (int nt = 0; nt < NT8; nt++) {
                int n = wn + nt * 8;
                float4 q = *(const float4*)&wdm[h * KS / 16][n + 2 * t];
                dbv[nt][0] = q.x; mb[nt][0] = q.y; dbv[nt][1] = q.z; mb[nt][1] = q.w;
            }
            int sum[MT][NT8][4] = {};
            #pragma unroll
            for (int kk = 0; kk < KS; kk += 16) {
                int4 av[MT][2], bv[NT8][2];
                #pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    int r = wm + mt * 16 + g;
                    av[mt][0] = *(const int4*)&xq[0][r * P + h * KS + kk];
                    av[mt][1] = *(const int4*)&xq[0][(r + 8) * P + h * KS + kk];
                }
                #pragma unroll
                for (int nt = 0; nt < NT8; nt++) {
                    int n = wn + nt * 8 + 2 * t;
                    bv[nt][0] = *(const int4*)&wq[n * P + h * KS + kk];
                    bv[nt][1] = *(const int4*)&wq[(n + 1) * P + h * KS + kk];
                }
                #pragma unroll
                for (int mt = 0; mt < MT; mt++)
                    #pragma unroll
                    for (int nt = 0; nt < NT8; nt++)
                        #pragma unroll
                        for (int ri = 0; ri < 2; ri++)
                            #pragma unroll
                            for (int ci = 0; ci < 2; ci++) {
                                int v = sum[mt][nt][2 * ri + ci];
                                v = __dp4a(av[mt][ri].x, bv[nt][ci].x, v);
                                v = __dp4a(av[mt][ri].y, bv[nt][ci].y, v);
                                v = __dp4a(av[mt][ri].z, bv[nt][ci].z, v);
                                v = __dp4a(av[mt][ri].w, bv[nt][ci].w, v);
                                sum[mt][nt][2 * ri + ci] = v;
                            }
            }
            #pragma unroll
            for (int mt = 0; mt < MT; mt++)
                #pragma unroll
                for (int nt = 0; nt < NT8; nt++)
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        float f = (float)sum[mt][nt][i] * (da[mt][i >> 1] * dbv[nt][i & 1]);
                        if (QI<T>::MIN) f -= sa[mt][i >> 1] * mb[nt][i & 1];
                        acc[mt][nt][i] += f;
                    }
        }
#else
        #pragma unroll
        for (int h = 0; h < 64 / KS; h++) if (wm < tl.cnt) {
            u32 a[2][4], bw[4][2];
            float da[2][2], sa[2][2], dbv[4][2], mb[4][2];
            const int k0 = s * 64 + h * KS;
            #pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                int r = wm + mt * 16 + g;
                const signed char* p = &xq[b][r * P + k0 + 4 * t];
                a[mt][0] = *(const u32*)p; a[mt][1] = *(const u32*)(p + 8 * P);
                if (KS == 32) { a[mt][2] = *(const u32*)(p + 16); a[mt][3] = *(const u32*)(p + 8 * P + 16); }
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    const float* xs = (const float*)&xsv[mt][i];
                    da[mt][i] = h * KS / 32 ? xdv[mt][i].y : xdv[mt][i].x;
                    if (QI<T>::MIN) sa[mt][i] = KS == 32 ? xs[2 * h] + xs[2 * h + 1] : xs[h];
                }
            }
            #pragma unroll
            for (int nt = 0; nt < NT8; nt++) {
                int n = wn + nt * 8;
                const signed char* p = wq + (n + g) * P + k0 + 4 * t;
                bw[nt][0] = *(const u32*)p;
                if (KS == 32) bw[nt][1] = *(const u32*)(p + 16);
                float4 q = *(const float4*)&wdm[k0 / 16][n + 2 * t];
                dbv[nt][0] = q.x; mb[nt][0] = q.y; dbv[nt][1] = q.z; mb[nt][1] = q.w;
            }
            #pragma unroll
            for (int mt = 0; mt < MT; mt++)
                #pragma unroll
                for (int nt = 0; nt < NT8; nt++) {
                    int c[4];
                    if (KS == 32) mma_s8_16832_b(c, a[mt][0], a[mt][1], a[mt][2], a[mt][3], bw[nt][0], bw[nt][1]);
                    else mma_s8_16816_b(c, a[mt][0], a[mt][1], bw[nt][0]);
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        float f = (__int_as_float(c[i]) - 12582912.0f) * (da[mt][i >> 1] * dbv[nt][i & 1]);  // i2f_small
                        if (QI<T>::MIN) f -= sa[mt][i >> 1] * mb[nt][i & 1];
                        acc[mt][nt][i] += f;
                    }
                }
        }
#endif
        }
        __syncthreads();
#if GEMMI_DP4A
        if (kb + 1 < nk) { ldx(kb + 1); stw(); }
#else
        if (kb + S < nk) stw();
#endif
    }
    #pragma unroll
    for (int mt = 0; mt < (SM ? 1 : 2); mt++)
        #pragma unroll
        for (int nt = 0; nt < (SM ? 2 : 4); nt++)
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                int r = wm + mt * 16 + g + 8 * h, n = n0 + wn + nt * 8 + 2 * t;
                if (r >= tl.cnt) continue;
                float* yr = y + (size_t)(tl.m0 + r) * y_stride;
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    if (n + e >= rows) break;
                    float v = acc[mt][nt][2 * h + e] * sc;
                    yr[n + e] = act == 0 ? v : act == 1 ? silu(yr[n + e]) * v : yr[n + e] + v;
                }
            }
}

#if GEMMI_DP4A
#define GEMMIS_S 0
#elif GEMMI_WMMA
#define GEMMIS_S 0  // gemmi_qs has no int8 WMMA body yet
#else
#define GEMMIS_S 1  // gemmis_q6_k takes gemmi_qs (not measured on the dp4a path)
#endif

#if GEMMI_R
// gemmi for gfx12 without weights in shared memory (as Vulkan's gemmi_r): a lane decodes the int8 its WMMA operand needs straight into
// registers. The lane that holds column n of an accumulator also holds weight row n, so the row's scale is in its registers too. A warp
// multiplies all 128 positions by 16 weight rows, so a block of 128 x 128 decodes each weight once. The same int32 sums, scaled and added
// in the same order and with the same roundings as gemmi_q's WMMA body, so the same bits.

// A lane's weights of a K step of 64: 8 int8 for each 16 columns, and the scale and min of each of the N runs with one scale.
template <int N> struct GemmiRW { strata_hip::strata_ik q[4]; float d[N], m[N]; };
__device__ __forceinline__ strata_hip::strata_ik ik2(int lo, int hi) { strata_hip::strata_ik v; v[0] = lo; v[1] = hi; return v; }
// 8 and 16 bytes at a 2-aligned address in one load (amdhsa runs with unaligned access).
struct __attribute__((packed, aligned(2))) Un2 { u32 x, y; };
struct __attribute__((packed, aligned(2))) Un4 { u32 x, y, z, w; };
// Lane half wh of step kb of weight row wr. With N = 2 the two products of a run take its columns 0-7 with 16-23 and 8-15 with 24-31
// (x alike, see ldx), so a lane reads 16 codes in a row.
template <int T, int SBB, int N> __device__ __forceinline__ void gemmi_r_ldw(GemmiRW<N>& o, const u8* wr, int wh, int kb) {
    const u8* b = wr + (size_t)(kb >> 2) * SBB;
    if constexpr (T == 11) {  // Q3_K: both halves of a step are bit planes of the same bytes
        const int n = (kb >> 1) & 1;
        const Un4 s = *(const Un4*)(b + 94);  // the last 2 code bytes, the 12 of the scales, d
        const u32 s0 = (s.x >> 16) | (s.y << 16), s1 = (s.y >> 16) | (s.z << 16), s2 = (s.z >> 16) | (s.w << 16);
        const float d = h2f((u16)(s.w >> 16));
        #pragma unroll
        for (int g = 0; g < 2; g++) {
            const int i0 = 16 * g + 8 * wh;
            const Un2 q = *(const Un2*)(b + 32 + 32 * n + i0), hi = *(const Un2*)(b + i0);
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const int j = 2 * (kb & 1) + h, k = 2 * j + g, is = 8 * n + k;  // QI<11>::get's
                const u32 sl = ((k & 4 ? s1 : s0) >> (8 * (k & 3) + 4 * n)) & 0xF, sh = (s2 >> (8 * (is & 3) + 2 * (is >> 2))) & 3;
                o.d[2 * h + g] = d * (float)((int)(sl | (sh << 4)) - 32);
                o.q[2 * h + g] = ik2(__vsub4(((q.x >> (2 * j)) & 0x03030303u) | (((hi.x >> (4 * n + j)) & 0x01010101u) << 2), 0x04040404u),
                                     __vsub4(((q.y >> (2 * j)) & 0x03030303u) | (((hi.y >> (4 * n + j)) & 0x01010101u) << 2), 0x04040404u));
            }
        }
    } else if constexpr (T == 14) {  // Q6_K: both halves of a step share the bytes of the high bits
        const int n = (kb >> 1) & 1, q0 = 2 * (kb & 1);
        const u8* sc = b + 192 + 8 * n + 2 * q0;
        const u32 s = ld16(sc) | (ld16(sc + 2) << 16);
        const float d = ldh(b + 208);
        #pragma unroll
        for (int g = 0; g < 2; g++) {
            const int l = 16 * g + 8 * wh;
            const Un2 hi = *(const Un2*)(b + 128 + 32 * n + l);
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const Un2 q = *(const Un2*)(b + 64 * n + 32 * h + l);
                const int qt = q0 + h, k = 2 * h + g;  // QI<14>::get's qt
                o.d[k] = d * (float)(signed char)(s >> (8 * k));
                o.q[k] = ik2(__vsub4(((q.x >> (2 * q0)) & 0x0F0F0F0Fu) | (((hi.x >> (2 * qt)) & 0x03030303u) << 4), 0x20202020u),
                             __vsub4(((q.y >> (2 * q0)) & 0x0F0F0F0Fu) | (((hi.y >> (2 * qt)) & 0x03030303u) << 4), 0x20202020u));
            }
        }
    } else {
        #pragma unroll
        for (int f = 0; f < 4; f++) {
            int lo, hi; float d, m = 0.f;
            QI<T>::get(b, (kb & 3) * 8 + (N == 2 ? 4 * (f >> 1) + 2 * wh + (f & 1) : 2 * f + wh), lo, hi, d, m);
            o.q[f] = ik2(lo, hi); o.d[f * N / 4] = d; o.m[f * N / 4] = m;
        }
    }
}
template <int T, int SBB>
__device__ __forceinline__ void gemmi_r(const GemmTile* tiles, const u8* wd, int nd, const u8* __restrict__ x,
                                        const int* xrow, float* y, int y_stride, int rows, int n64, int act, float sc) {
    constexpr int BM = 128, P = 80, KS = scale32<T>() ? 32 : 16, RUNS = 64 / KS, FR = KS / 16;  // P: as in gemmi_q
    constexpr bool MIN = QI<T>::MIN;
    __shared__ __align__(16) signed char xq[2][BM * P];
    __shared__ __align__(16) float xd[2][2][BM], xsum[2][RUNS][BM];  // by run, then by row
    const GemmTile tl = tiles ? tiles[blockIdx.y] : GemmTile{wd, (int)blockIdx.y * BM, min(BM, nd - (int)blockIdx.y * BM)};
    if (tiles && tl.cnt <= 32) return;  // gemmis_*
    const int tid = threadIdx.x, lane = tid & 31, l16 = lane & 15, wh = lane >> 4, cols = n64 * 64, n = blockIdx.x * BM + 16 * (tid >> 5) + l16;
    // Rows past the end repeat the last one and are not stored. The cast says that the weights are global: a pointer read from the tile
    // list has no address space, and its loads would be flat.
    const u8* wr = (const u8*)(const __attribute__((address_space(1))) u8*)tl.w + (size_t)min(n, rows - 1) * ROWB(cols, SBB);
    const int xr = tid >> 1, xh = tid & 1, xi = tl.m0 + min(xr, tl.cnt - 1);
    const u8* xp = x + (size_t)(xrow ? xrow[xi] : xi) * Q8_ROW(cols);
    // X: a thread's 32 int8 (half of the row's 64) and the row's scales (xh = 0) or sums (xh = 1), loaded during a step's products and
    // stored after them in the other buffer.
    uint4 xa, xb, xs;
    auto ldx = [&](int kb) {
        xa = *(const uint4*)(xp + kb * 64 + xh * 32); xb = *(const uint4*)(xp + kb * 64 + xh * 32 + 16);
        xs = *(const uint4*)(xh ? xp + cols + cols / 8 + kb * 16 : xp + cols + (kb & ~1) * 8);  // the scales of two steps
        if (!xh && (kb & 1)) { xs.x = xs.z; xs.y = xs.w; }
    };
    auto stx = [&](int b) {
        signed char* o = &xq[b][xr * P + xh * 32];
        *(uint4*)o = KS == 32 ? make_uint4(xa.x, xa.y, xb.x, xb.y) : xa;
        *(uint4*)(o + 16) = KS == 32 ? make_uint4(xa.z, xa.w, xb.z, xb.w) : xb;
        if (!xh) { xd[b][0][xr] = __uint_as_float(xs.x); xd[b][1][xr] = __uint_as_float(xs.y); }
        else if (MIN) {
            const float v[4] = {__uint_as_float(xs.x), __uint_as_float(xs.y), __uint_as_float(xs.z), __uint_as_float(xs.w)};
            #pragma unroll
            for (int h = 0; h < RUNS; h++) xsum[b][h][xr] = KS == 32 ? v[2 * h] + v[2 * h + 1] : v[h];
        }
    };
    float acc[BM / 16][8] = {};  // [i][e]: position 16 i + 8 wh + e
    GemmiRW<RUNS> w, wn;
    gemmi_r_ldw<T, SBB>(w, wr, wh, 0);
    ldx(0);
    stx(0);
    for (int kb = 0; kb < n64; kb++) {
        const int b = kb & 1, nx = min(kb + 1, n64 - 1);
        __syncthreads();
        ldx(nx);
        gemmi_r_ldw<T, SBB>(wn, wr, wh, nx);
        #pragma unroll
        for (int i = 0; i < BM / 16; i++) if (16 * i < tl.cnt) {
            const int r = 16 * i + 8 * wh;
            #pragma unroll
            for (int h = 0; h < RUNS; h++) {
                strata_hip::strata_i8 sum = strata_hip::strata_i8_zero();
                #pragma unroll
                for (int g = 0; g < FR; g++)
                    sum = strata_hip::strata_wmma_i8(strata_hip::strata_ld_wmma_i8(&xq[b][(16 * i + l16) * P + h * KS + 16 * g + 8 * wh]), w.q[h * FR + g], sum);
                float4 dx[2], sx[2];
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    dx[e] = *(const float4*)&xd[b][h * KS / 32][r + 4 * e];
                    if (MIN) sx[e] = *(const float4*)&xsum[b][h][r + 4 * e];
                }
                #pragma unroll
                for (int e = 0; e < 8; e++) {
                    float f = (float)sum[e] * (((const float*)dx)[e] * w.d[h]);
                    if (MIN) f -= ((const float*)sx)[e] * w.m[h];
                    acc[i][e] += f;
                }
                // Ends a scheduling region. Without it the compiler moves the products of the whole step to its front: 32 results of
                // 8 registers each, which spill to scratch (a tenth of the speed).
                if (h & 1) asm volatile("" : "+v"(acc[i][0]), "+v"(acc[i][1]), "+v"(acc[i][2]), "+v"(acc[i][3]),
                                             "+v"(acc[i][4]), "+v"(acc[i][5]), "+v"(acc[i][6]), "+v"(acc[i][7]) :: "memory");
            }
        }
        stx(b ^ 1);
        w = wn;
    }
    if (n >= rows) return;
    #pragma unroll
    for (int i = 0; i < BM / 16; i++)
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            const int r = 16 * i + 8 * wh + e;
            if (r >= tl.cnt) continue;
            float* yr = y + (size_t)(tl.m0 + r) * y_stride;
            const float v = acc[i][e] * sc;
            yr[n] = act == 0 ? v : act == 1 ? silu(yr[n]) * v : yr[n] + v;
        }
}
#define DEF_GEMMI_BIG(T, NAME, SBB)                                                                               \
    extern "C" __global__ void __launch_bounds__(256) gemmi_r_##NAME(const GemmTile* tiles, const u8* wd, int nd, \
            const u8* x, const int* xrow, float* y, int y_stride, int rows, int n64, int act, float sc) {         \
        gemmi_r<T, SBB>(tiles, wd, nd, x, xrow, y, y_stride, rows, n64, act, sc);                                 \
    }
#else
#define DEF_GEMMI_BIG(T, NAME, SBB)                                                                               \
    extern "C" __global__ void __launch_bounds__(256, 2) gemmi_##NAME(const GemmTile* tiles, const u8* wd, int nd,\
            const u8* x, const int* xrow, float* y, int y_stride, int rows, int n64, int act, float sc) {         \
        gemmi_q<T, SBB, 128, false>(tiles, wd, nd, x, xrow, y, y_stride, rows, n64, act, sc);                     \
    }
#endif
#define DEF_GEMMI(T, NAME, SBB) DEF_GEMMI_BIG(T, NAME, SBB)                                                       \
    extern "C" __global__ void __launch_bounds__(256) gemmis_##NAME(const GemmTile* tiles, const u8* wd, int nd,  \
            const u8* x, const int* xrow, float* y, int y_stride, int rows, int n64, int act, float sc) {         \
        if constexpr (T == 14 && GEMMIS_S) gemmi_qs<T, SBB, 128, true>(tiles, wd, nd, x, xrow, y, y_stride, rows, n64, act, sc);\
        else gemmi_q<T, SBB, 128, true>(tiles, wd, nd, x, xrow, y, y_stride, rows, n64, act, sc);                 \
    }
ITYPES(DEF_GEMMI)

// Dense Q6_K repack (STRATA_Q6K_REPACK=1): rows of int8 (the QI<14>::get bytes), cols/16 int8 scales and per-256
// f16 d, padded to 16 bytes a row. gemmi_q6_k_r / gemmis_q6_k_r read this layout with the same fold as gemmi_q6_k.
extern "C" __global__ void repack_q6k(const u8* w, int rows, int cols, u8* out) {
    const size_t rb = (size_t)cols * 210 / 256;
    const size_t stride = ((size_t)(cols + cols / 16 + cols / 128) + 15) & ~(size_t)15;
    const int r = blockIdx.x;
    if (r >= rows) return;
    const u8* b = w + (size_t)r * rb;
    u8* o = out + (size_t)r * stride;
    signed char* sc = (signed char*)(o + cols);
    u16* dout = (u16*)(o + cols + cols / 16);
    for (int e0 = threadIdx.x * 16; e0 < cols; e0 += blockDim.x * 16) {
        const u8* sbp = b + (size_t)(e0 >> 8) * 210;
        int sub = (e0 & 255) >> 3, l = (sub * 8) & 31, qt = ((sub * 8) & 127) >> 5;
        int lo0, hi0, lo1, hi1; float d, m, d1, m1;
        QI<14>::get(sbp, sub, lo0, hi0, d, m);
        QI<14>::get(sbp, sub + 1, lo1, hi1, d1, m1);
        *(int4*)(o + e0) = make_int4(lo0, hi0, lo1, hi1);
        int n = (sub * 8) >> 7;
        sc[e0 / 16] = (signed char)sbp[192 + 8 * n + (l >> 4) + 2 * qt];
        if ((e0 & 255) == 0) dout[e0 >> 8] = (u16)ld16(sbp + 208);
    }
}
#if GEMMI_WMMA && !GEMMI_R  // gemmi_r_q6_k is faster
extern "C" __global__ void __launch_bounds__(256, 2) gemmi_q6_k_r(const GemmTile* tiles, const u8* wd, int nd, const u8* x,
        const int* xrow, float* y, int y_stride, int rows, int n64, int act, float sc) {
    gemmi_q<14, 210, 128, false, true>(tiles, wd, nd, x, xrow, y, y_stride, rows, n64, act, sc);
}
extern "C" __global__ void __launch_bounds__(256) gemmis_q6_k_r(const GemmTile* tiles, const u8* wd, int nd, const u8* x,
        const int* xrow, float* y, int y_stride, int rows, int n64, int act, float sc) {
    gemmi_q<14, 210, 128, true, true>(tiles, wd, nd, x, xrow, y, y_stride, rows, n64, act, sc);
}
#endif
#endif

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

// ---- small-batch int8 GEMM (batched decode: at most 64 positions) ----
// grid = ks * ceil(rows / 128), block = 256, dynamic shared memory (Gpu::gemm_raw has the size); pb = 8, 16, 32 or 64
// is nd rounded up.
// A warp owns 16 W rows as the mma A operand. Lane (g, t) decodes the 8 weights 32 q + 8 t .. of rows g and g + 8
// from global memory itself, so W is not staged in shared memory and the K loop has no barrier per step
// (gemmi_q: two barriers per 64 columns and every warp of the block decodes for the mmas of half of them).
// Both operands permute the k index of the mma the same way (column 8 t + j is k 4 t + j, column 8 t + 4 + j is
// k 16 + 4 t + j), so a lane's 8 weights are one QI get and its 8 x values one load. A type with a scale per 16 runs
// two mmas per 32 columns, each with the lanes of the other half zeroed.
// X (q8 rows) is the B operand, from a shared-memory window of GEMMD_XW(pb) columns that cp.async double-buffers: one
// barrier per window.
// ks > 1: ks blocks (seg 0 .. ks - 1) share 128 rows, each over a ks-th of the column windows (Gpu::gemm_raw has the
// rule and the measurement). Every block stores its partial sums in scr ([seg][position][row]); the one that ends last
// (flag: the count of blocks done for these rows, reset to 0 by that block) adds them in segment order and writes y,
// so the result does not depend on which block that is.
#define GEMMD_XW(pb) ((pb) >= 32 ? 128 : 4096 / (pb))
// XW: the window width when it is known at compile time (its pitch then makes the x loads' offsets immediates), else 0.
// FULL: 64 positions, so every one of the 8 tiles has positions (no test a tile).
template <int T, int SBB, int XW, bool FULL = false>
__device__ __forceinline__ void gemmd_qx(const u8* w, const u8* __restrict__ x, int nd, int pb, int ks, float* scr, int* flag,
                                         float* y, int y_stride, int rows, int cols, int act, float sc) {
    // One window: pb rows of xw + 32 int8 (the pitch puts two lanes on a bank, the least an 8-byte load allows),
    // then xw / 32 scales and xw / 16 sums per row. Two windows, then pk.
    extern __shared__ __align__(16) signed char gemmd_s[];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int seg = blockIdx.x % ks, rb = blockIdx.x / ks, bs = blockDim.x, ts = tid;
    int xw = XW ? XW : GEMMD_XW(pb), lx = 31 - __clz(xw), pitch = xw + 32, od = pb * pitch, os = od + pb * (xw >> 3), xb_ = os + pb * (xw >> 2);
    int nq = cols / 32, qw = xw >> 5, nwin = (cols + xw - 1) >> lx, nws = (nwin + ks - 1) / ks, w0 = seg * nws;
    signed char* gx = gemmd_s;
    float* pk = (float*)(gx + 2 * xb_);  // per (position pair, 32 columns): d0, d1, s0, s1, then the four half sums
    int np = nd, npt = (np + 7) >> 3, r0 = (rb * (bs >> 5) + warp) * 16;
    const u8* xr = x;
    int nc0 = pb * (xw >> 4), nc1 = nc0 + pb * (xw >> 7), nc2 = nc1 + pb * (xw >> 6);
    auto ldx = [&](int wi) {  // window wi of this block's columns
        signed char* d = gx + (wi & 1) * xb_;
        int k0 = (w0 + wi) * xw;
        for (int c = ts; c < nc2; c += bs) {  // 16-byte chunks: int8, then scales, then sums
            int pos, o; const u8* src; signed char* dst; bool ok;
            if (c < nc0) {
                pos = c >> (lx - 4); o = (c & ((xw >> 4) - 1)) * 16;
                src = xr + (size_t)pos * Q8_ROW(cols) + k0 + o; dst = d + pos * pitch + o; ok = k0 + o < cols;
            } else if (c < nc1) {
                pos = (c - nc0) >> (lx - 7); o = ((c - nc0) & ((xw >> 7) - 1)) * 16;
                src = xr + (size_t)pos * Q8_ROW(cols) + cols + (k0 >> 3) + o; dst = d + od + pos * (xw >> 3) + o; ok = k0 + o * 8 < cols;
            } else {
                pos = (c - nc1) >> (lx - 6); o = ((c - nc1) & ((xw >> 6) - 1)) * 16;
                src = xr + (size_t)pos * Q8_ROW(cols) + cols + cols / 8 + (k0 >> 2) + o; dst = d + os + pos * (xw >> 2) + o; ok = k0 + o * 4 < cols;
            }
            cp_async16(dst, src, ok && pos < np);
        }
        cp_async_commit();
    };
    const bool live = r0 < rows;
    const u8* pa = w + (size_t)min(r0 + g, rows - 1) * ROWB(cols, SBB);
    const u8* pb_ = w + (size_t)min(r0 + g + 8, rows - 1) * ROWB(cols, SBB);
    constexpr int KS = scale32<T>() ? 32 : 16;
    float acc[8][4] = {};
    const signed char* xb;
    // The scales and sums of window wi, from the staged q8 rows into pk: one load per mma instead of four.
    auto pack = [&](int wi) {
        const float* xd = (const float*)(gx + (wi & 1) * xb_ + od); const float* xs = (const float*)(gx + (wi & 1) * xb_ + os);
        for (int c = ts; c < (pb >> 1) * qw; c += bs) {
            int p = 2 * (c % (pb >> 1)), kw = c / (pb >> 1);  // [kw][pair]: the four t of a warp load from 16 banks
            float* o = pk + c * 8;
            *(float2*)o = make_float2(xd[p * qw + kw], xd[(p + 1) * qw + kw]);
            if (QI<T>::MIN) {
                float2 s0 = *(const float2*)(xs + p * 2 * qw + 2 * kw), s1 = *(const float2*)(xs + (p + 1) * 2 * qw + 2 * kw);
                *(float2*)(o + 2) = make_float2(s0.x + s0.y, s1.x + s1.y);
                *(float4*)(o + 4) = make_float4(s0.x, s0.y, s1.x, s1.y);
            }
        }
        __syncthreads();
    };
    // The mmas of one 32-column block (kw in the window): A fragment a0..a3, W scale and min of rows g and g + 8.
    auto blk = [&](int kw, u32 a0, u32 a1, u32 a2, u32 a3, float wda, float wma, float wdb, float wmb) {
        // Scale per 16: lanes t < 2 hold the first 16 columns of the 32, lane t ^ 2 the scale of the other 16.
        float oda = 0.f, oma = 0.f, odb = 0.f, omb = 0.f;
        if (KS == 16) {
            oda = __shfl_xor_sync(0xffffffffu, wda, 2); odb = __shfl_xor_sync(0xffffffffu, wdb, 2);
            if (QI<T>::MIN) { oma = __shfl_xor_sync(0xffffffffu, wma, 2); omb = __shfl_xor_sync(0xffffffffu, wmb, 2); }
        }
        // Scale per 16: a 16-deep mma per half h, its A fragment in the mma's own order (lane t: columns 16 h + 4 t ..,
        // which lane 2 h + t / 2 holds), so no lane is zero. The integer sums are the same as with 32-deep mmas.
        u32 n0[2] = {0, 0}, n1[2] = {0, 0};
        if (KS == 16) {
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const int src = (lane & ~3) | (2 * h + (t >> 1));
                const u32 l0 = __shfl_sync(0xffffffffu, a0, src), h0 = __shfl_sync(0xffffffffu, a2, src);
                const u32 l1 = __shfl_sync(0xffffffffu, a1, src), h1 = __shfl_sync(0xffffffffu, a3, src);
                n0[h] = t & 1 ? h0 : l0; n1[h] = t & 1 ? h1 : l1;
            }
        }
        #pragma unroll
        for (int pt = 0; pt < 8; pt++) {  // 8 positions an mma
            if (!FULL && pt >= npt) break;
            const signed char* xp = xb + (pt * 8 + g) * pitch + kw * 32;
            const uint2 bx = KS == 32 ? *(const uint2*)(xp + 8 * t) : make_uint2(*(const u32*)(xp + 4 * t), *(const u32*)(xp + 16 + 4 * t));
            const float* o = pk + (kw * (pb >> 1) + pt * 4 + t) * 8;
            float dx[2], s32[2] = {0.f, 0.f};
            float2 sx[2] = {make_float2(0.f, 0.f), make_float2(0.f, 0.f)};
            if (QI<T>::MIN && KS == 32) { const float4 v = *(const float4*)o; dx[0] = v.x; dx[1] = v.y; s32[0] = v.z; s32[1] = v.w; }
            else {
                const float2 v = *(const float2*)o; dx[0] = v.x; dx[1] = v.y;
                if (QI<T>::MIN) { const float4 u = *(const float4*)(o + 4); sx[0] = make_float2(u.x, u.y); sx[1] = make_float2(u.z, u.w); }
            }
            #pragma unroll
            for (int h = 0; h < 32 / KS; h++) {
                const bool mine = KS == 32 || (t >> 1) == h;
                int c[4];
                if (KS == 32) mma_s8_16832_b(c, a0, a1, a2, a3, bx.x, bx.y);
                else mma_s8_16816_b(c, n0[h], n1[h], h ? bx.y : bx.x);
                const float dw[2] = {mine ? wda : oda, mine ? wdb : odb}, mw[2] = {mine ? wma : oma, mine ? wmb : omb};
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    // Two fmas into the sum (a product, a subtraction and an add cost one instruction more).
                    acc[pt][i] = fmaf(__int_as_float(c[i]) - 12582912.0f, dx[i & 1] * dw[i >> 1], acc[pt][i]);  // i2f_small
                    if (QI<T>::MIN) acc[pt][i] = fmaf(-(KS == 32 ? s32[i & 1] : h ? sx[i & 1].y : sx[i & 1].x), mw[i >> 1], acc[pt][i]);
                }
            }
        }
    };
    // Generic: block q + 1 is decoded during block q's mmas.
    int la = 0, ha = 0, lb = 0, hb = 0; float da = 0.f, ma = 0.f, db = 0.f, mb = 0.f;
    auto dec = [&](int q) {
        ma = mb = 0.f;
        int sub = (q & 7) * 4 + t; size_t o = (size_t)(q >> 3) * SBB;
        QI<T>::get(pa + o, sub, la, ha, da, ma);
        QI<T>::get(pb_ + o, sub, lb, hb, db, mb);
    };
    // Q4_K: 64 columns of a row are 32 bytes of nibbles (low: the first 32 columns), so the lane's two blocks are one
    // 8-byte load a row; the pair after is loaded before this pair's mmas.
    const bool k4 = T == 12 && ((size_t)w & 15) == 0 && cols % 256 == 0;
    uint4 sa_ = make_uint4(0, 0, 0, 0), sb_ = sa_; uint2 ua = make_uint2(0, 0), ub = ua;
    float sda = 0.f, sma = 0.f, sdb = 0.f, smb = 0.f;
    auto ldp = [&](int p, bool hdr) {  // hdr: the pair is the first of its super-block that this block reads
        size_t o = (size_t)(p >> 2) * 144; int j = 16 + 32 * (p & 3) + 8 * t;
        if (hdr) { sa_ = *(const uint4*)(pa + o); sb_ = *(const uint4*)(pb_ + o); }
        ua = *(const uint2*)(pa + o + j); ub = *(const uint2*)(pb_ + o + j);
    };
    // Q6_K: a half super-block (128 columns: a window holds whole ones) is loaded at once, the next during this one.
    const bool k6 = T == 14 && cols % 256 == 0;
    H6 h6a, h6b;
    auto ld6 = [&](int hf) { size_t o = (size_t)(hf >> 1) * 210; h6_ld(pa + o, hf & 1, t, h6a); h6_ld(pb_ + o, hf & 1, t, h6b); };
    ldx(0);
    cp_async_wait<0>();
    __syncthreads();
    pack(0);
    if (live && w0 * qw < nq) { if (k4) ldp(w0 * qw / 2, true); else if (k6) ld6(w0 * qw / 4); else dec(w0 * qw); }
    for (int wi = 0; wi < nws; wi++) {
        if (wi + 1 < nws) ldx(wi + 1);  // into the buffer of window wi - 1: every thread passed the barrier below
        xb = gx + (wi & 1) * xb_;
        int qa = (w0 + wi) * qw, q1 = min(nq, qa + qw);
        if (live && k4) {
            for (int p = qa / 2; p < q1 / 2; p++) {
                const uint4 ca = sa_, cb = sb_; const uint2 va = ua, vb = ub;
                if (p + 1 < nq / 2) ldp(p + 1, !((p + 1) & 3));
                // The four lanes of a row would decode the same scale: at an even pair (a window starts at one: it
                // is 128 columns or more) lane t decodes the scale of block t of the next four, and a shuffle
                // hands each block's scale to the row's lanes.
                if (!(p & 1)) {
                    k4_dm_w(ca.x, ca.y, ca.z, ca.w, 2 * (p & 2) + t, sda, sma);
                    k4_dm_w(cb.x, cb.y, cb.z, cb.w, 2 * (p & 2) + t, sdb, smb);
                }
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int from = (lane & ~3) | (2 * (p & 1) + h);
                    const float wda = __shfl_sync(0xffffffffu, sda, from), wma = __shfl_sync(0xffffffffu, sma, from);
                    const float wdb = __shfl_sync(0xffffffffu, sdb, from), wmb = __shfl_sync(0xffffffffu, smb, from);
                    blk(2 * p + h - qa, (va.x >> (4 * h)) & 0x0F0F0F0Fu, (vb.x >> (4 * h)) & 0x0F0F0F0Fu,
                        (va.y >> (4 * h)) & 0x0F0F0F0Fu, (vb.y >> (4 * h)) & 0x0F0F0F0Fu, wda, wma, wdb, wmb);
                }
            }
        } else if (live && k6) {
            for (int hf = qa / 4; hf < q1 / 4; hf++) {
                const H6 ca = h6a, cb = h6b;
                if (hf + 1 < nq / 4) ld6(hf + 1);
                #pragma unroll
                for (int qt = 0; qt < 4; qt++) {
                    int a0, a1, a2, a3; float wda, wdb;
                    h6_get(ca, qt, t, a0, a2, wda); h6_get(cb, qt, t, a1, a3, wdb);
                    blk(4 * hf + qt - qa, a0, a1, a2, a3, wda, 0.f, wdb, 0.f);
                }
            }
        } else if (live) {
            for (int q = qa; q < q1; q++) {
                const u32 a0 = la, a1 = lb, a2 = ha, a3 = hb;
                const float wda = da, wma = ma, wdb = db, wmb = mb;
                if (q + 1 < nq) dec(q + 1);
                blk(q - qa, a0, a1, a2, a3, wda, wma, wdb, wmb);
            }
        }
        cp_async_wait<0>(); __syncthreads();
        if (wi + 1 < nws) pack(wi + 1);
    }
    if (ks > 1) {
        float* mine = scr + (size_t)seg * nd * rows;
        const volatile float* all = scr;  // other blocks' stores: not cached
        if (live) {
            #pragma unroll
            for (int j = 0; j < 32; j++) {
                int r = r0 + g + 8 * ((j >> 1) & 1), p = (j >> 2) * 8 + 2 * t + (j & 1);
                if (r < rows && p < np) mine[(size_t)p * rows + r] = acc[j >> 2][j & 3];
            }
        }
        __threadfence();  // every thread's sums are in memory before the count says so
        __syncthreads();
        int* last = (int*)gemmd_s;
        if (tid == 0) {
            *last = atomicAdd(flag + rb, 1) == ks - 1;
            if (*last) flag[rb] = 0;  // every block of these rows has counted: the next launch starts from 0
        }
        __syncthreads();
        if (!*last) return;
        if (live && ks == 2) {  // a + b is b + a: the other block's sums onto this one's
            #pragma unroll
            for (int j = 0; j < 32; j++) {
                int r = r0 + g + 8 * ((j >> 1) & 1), p = (j >> 2) * 8 + 2 * t + (j & 1);
                if (r < rows && p < np) acc[j >> 2][j & 3] += all[((size_t)(seg ^ 1) * nd + p) * rows + r];
            }
        } else if (live) {
            // Every segment from scr in segment order, whichever block ends last: the result does not depend on it.
            for (int j = 0; j < 32; j++) {
                int r = r0 + g + 8 * ((j >> 1) & 1), p = (j >> 2) * 8 + 2 * t + (j & 1);
                if (r >= rows || p >= np) continue;
                const volatile float* q = all + (size_t)p * rows + r;
                float s = q[0];
                for (int sg = 1; sg < ks; sg++) s += q[(size_t)sg * nd * rows];
                float* yp = y + (size_t)p * y_stride + r;
                float v = s * sc;
                *yp = act == 0 ? v : act == 1 ? silu(*yp) * v : *yp + v;
            }
            return;
        }
    }
    if (live) {
        #pragma unroll
        for (int pt = 0; pt < 8; pt++)
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                int r = r0 + g + 8 * (i >> 1), p = pt * 8 + 2 * t + (i & 1);
                if (r >= rows || p >= np) continue;
                float* yp = y + (size_t)p * y_stride + r;
                float v = acc[pt][i] * sc;
                *yp = act == 0 ? v : act == 1 ? silu(*yp) * v : *yp + v;
            }
    }
}
#define DEF_GEMMD(T, NAME, SBB)                                                                                    \
    extern "C" __global__ void __launch_bounds__(256, 2) gemmd_##NAME(const u8* w, const u8* x, int nd, int pb,        \
            int ks, float* scr, int* flag, float* y, int y_stride, int rows, int cols, int act, float sc) {       \
        if (nd == 64) gemmd_qx<T, SBB, GEMMD_XW(32), true>(w, x, nd, pb, ks, scr, flag, y, y_stride, rows, cols, act, sc); \
        else if (pb >= 32) gemmd_qx<T, SBB, GEMMD_XW(32)>(w, x, nd, pb, ks, scr, flag, y, y_stride, rows, cols, act, sc); \
        else gemmd_qx<T, SBB, 0>(w, x, nd, pb, ks, scr, flag, y, y_stride, rows, cols, act, sc);                   \
    }
ITYPES(DEF_GEMMD)
#endif

// ---- elementwise / norm ----

// grid = rows. out[r] = rmsnorm(x[r]) * w (same w for every row). xq (optional): out also quantized as quant_xq does.
// Row r takes gamma row r % wr of w (wr > 1: hyper-connection streams, one gamma per stream).
extern "C" __global__ void rms_norm(float* x, int x_stride, const float* w, float* out, int out_stride, int n, float eps,
                                    signed char* xq, const float* res, int wr) {
    w += (size_t)(blockIdx.x % wr) * n;
    float* xr = x + (size_t)blockIdx.x * x_stride;
    float* o = out + (size_t)blockIdx.x * out_stride;
    float s = 0.0f;
    // The sum keeps the order of a 256-thread block (bit-identical results); all threads scale. Four loads in flight
    // per step; the output values are all loaded before any store, as out may alias x. With res, x += res first.
    if (threadIdx.x < 256 && res) {
        const float* rr = res + (size_t)blockIdx.x * x_stride;
        int i = threadIdx.x;
        for (; i + 768 < n; i += 1024) {
            float a = xr[i] + rr[i], b = xr[i + 256] + rr[i + 256], c = xr[i + 512] + rr[i + 512], d = xr[i + 768] + rr[i + 768];
            xr[i] = a; xr[i + 256] = b; xr[i + 512] = c; xr[i + 768] = d;
            s += a * a; s += b * b; s += c * c; s += d * d;
        }
        for (; i < n; i += 256) { float a = xr[i] + rr[i]; xr[i] = a; s += a * a; }
    } else if (threadIdx.x < 256) {
        int i = threadIdx.x;
        for (; i + 768 < n; i += 1024) {
            float a = xr[i], b = xr[i + 256], c = xr[i + 512], d = xr[i + 768];
            s += a * a; s += b * b; s += c * c; s += d * d;
        }
        for (; i < n; i += 256) s += xr[i] * xr[i];
    }
    float sc = 1.0f / sqrtf(block_sum(s) / (float)n + eps);
    if (xq) {  // each thread scales, stores and quantizes its own 8 values, as quant_x would map them
        signed char* q = xq + (size_t)blockIdx.x * n;
        float* qd = (float*)(xq + (size_t)gridDim.x * n) + blockIdx.x * (n / 32);
        for (int i0 = 0; i0 < n; i0 += blockDim.x * 8) {
            int i = i0 + threadIdx.x * 8;
            unsigned m = __ballot_sync(0xffffffff, i < n);
            if (i >= n) continue;
            float4 a = *(const float4*)(xr + i), c = *(const float4*)(xr + i + 4);
            float4 wa = *(const float4*)(w + i), wc = *(const float4*)(w + i + 4);
            a = make_float4(a.x * sc * wa.x, a.y * sc * wa.y, a.z * sc * wa.z, a.w * sc * wa.w);
            c = make_float4(c.x * sc * wc.x, c.y * sc * wc.y, c.z * sc * wc.z, c.w * sc * wc.w);
            *(float4*)(o + i) = a; *(float4*)(o + i + 4) = c;
            quant8(a, c, i, q, qd, m);
        }
        return;
    }
    int i = threadIdx.x, bd = blockDim.x;
    for (; i + 3 * bd < n; i += 4 * bd) {
        float a = xr[i] * sc * w[i], b = xr[i + bd] * sc * w[i + bd], c = xr[i + 2 * bd] * sc * w[i + 2 * bd], d = xr[i + 3 * bd] * sc * w[i + 3 * bd];
        o[i] = a; o[i + bd] = b; o[i + 2 * bd] = c; o[i + 3 * bd] = d;
    }
    for (; i < n; i += bd) o[i] = xr[i] * sc * w[i];
}

#if STRATA_HIP
// rms_norm over the hc streams of a token (rows of n, gamma `w` of hc x n, as rms_norm_streams launches it: grid =
// tokens x hc, block 512, x and out rows n apart) that also writes its output as the q8 row (cols = hc * n) of the
// token, as quant_q8 would from `out`. n must be a multiple of 512 (whole warps hold the 16-blocks). HIP only: CUDA
// keeps the separate quant_q8.
extern "C" __global__ void rms_norm_streams_q8(const float* x, const float* w, float* out, int n, float eps, int hc, u8* q8) {
    w += (size_t)(blockIdx.x % hc) * n;
    const float* xr = x + (size_t)blockIdx.x * n;
    float* o = out + (size_t)blockIdx.x * n;
    float s = 0.0f;
    if (threadIdx.x < 256) {
        int i = threadIdx.x;
        for (; i + 768 < n; i += 1024) {
            float a = xr[i], b = xr[i + 256], c = xr[i + 512], d = xr[i + 768];
            s += a * a; s += b * b; s += c * c; s += d * d;
        }
        for (; i < n; i += 256) s += xr[i] * xr[i];
    }
    float sc = 1.0f / sqrtf(block_sum(s) / (float)n + eps);
    int cols = hc * n, c0 = (blockIdx.x % hc) * n;
    u8* qr = q8 + (size_t)(blockIdx.x / hc) * Q8_ROW(cols);
    for (int i = threadIdx.x * 16; i < n; i += blockDim.x * 16) {
        float v[16];
        #pragma unroll
        for (int j = 0; j < 16; j++) v[j] = xr[i + j] * sc * w[i + j];
        #pragma unroll
        for (int j = 0; j < 4; j++) *(float4*)(o + i + 4 * j) = *(const float4*)(v + 4 * j);
        q8_row16(v, c0 + i, qr, cols);
    }
}
#endif

// Block-wide (largest b, first bi on ties) of the threads' (b, bi), in thread 0; bi == n marks no value yet.
__device__ void amax_reduce(float& b, int& bi, int n) {
    for (int o = 16; o > 0; o >>= 1) {
        float v = __shfl_xor_sync(0xffffffff, b, o); int vi = __shfl_xor_sync(0xffffffff, bi, o);
        if (v > b || (v == b && vi < bi)) { b = v; bi = vi; }
    }
    __shared__ float sv[32]; __shared__ int si[32];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) { sv[w] = b; si[w] = bi; }
    __syncthreads();
    if (w == 0) {
        b = lane < (blockDim.x >> 5) ? sv[lane] : __int_as_float(0xff800000); bi = lane < (blockDim.x >> 5) ? si[lane] : n;
        for (int o = 16; o > 0; o >>= 1) {
            float v = __shfl_xor_sync(0xffffffff, b, o); int vi = __shfl_xor_sync(0xffffffff, bi, o);
            if (v > b || (v == b && vi < bi)) { b = v; bi = vi; }
        }
    }
}

// grid = (parts, rows). part[r * parts + p] = (largest x, its index) of row r over i = p * blockDim + t + k * parts * blockDim.
extern "C" __global__ void argmax_part(const float* x, int n, int2* part) {
    const float* xr = x + (size_t)blockIdx.y * n;
    float b = __int_as_float(0xff800000); int bi = n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) if (xr[i] > b || bi == n) { b = xr[i]; bi = i; }
    amax_reduce(b, bi, n);
    if (threadIdx.x == 0) part[blockIdx.y * gridDim.x + blockIdx.x] = make_int2(__float_as_int(b), bi);
}

// grid = rows, block = parts. out[r] = index of the largest x in row r (first one on ties, like ops::argmax).
extern "C" __global__ void argmax_rows(const int2* part, int n, int* out) {
    int2 p = part[blockIdx.x * blockDim.x + threadIdx.x];
    float b = __int_as_float(p.x); int bi = p.y;
    amax_reduce(b, bi, n);
    if (threadIdx.x == 0) out[blockIdx.x] = bi;
}

// Total-order key matching Rust `f32::total_cmp` across all IEEE-754 bit patterns (including NaN and -0.0/+0.0).
__device__ __forceinline__ unsigned int f32_total_key(float v) {
    unsigned int b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

__device__ __forceinline__ int total_key_to_bits(unsigned int k) {
    return (int)((k & 0x80000000u) ? (k ^ 0x80000000u) : ~k);
}

__device__ __forceinline__ bool topk_better(unsigned int ka, int ia, unsigned int kb, int ib, int n) {
    if (ia >= n) return false;
    if (ib >= n) return true;
    return ka > kb || (ka == kb && ia < ib);
}

__device__ __forceinline__ void topk_reduce(unsigned int& bk, int& bi, int n) {
    for (int o = 16; o > 0; o >>= 1) {
        unsigned int vk = __shfl_xor_sync(0xffffffff, bk, o);
        int vi = __shfl_xor_sync(0xffffffff, bi, o);
        if (topk_better(vk, vi, bk, bi, n)) { bk = vk; bi = vi; }
    }
    __shared__ unsigned int sk[32]; __shared__ int si[32];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) { sk[w] = bk; si[w] = bi; }
    __syncthreads();
    if (w == 0) {
        bk = lane < (blockDim.x >> 5) ? sk[lane] : 0u;
        bi = lane < (blockDim.x >> 5) ? si[lane] : n;
        for (int o = 16; o > 0; o >>= 1) {
            unsigned int vk = __shfl_xor_sync(0xffffffff, bk, o);
            int vi = __shfl_xor_sync(0xffffffff, bi, o);
            if (topk_better(vk, vi, bk, bi, n)) { bk = vk; bi = vi; }
        }
    }
}

// Stage 1 of GPU top-k (1 <= k <= 32): grid = (parts, rows), block = 256.
// Single coalesced read of each row; maintains per-thread sorted registers (compile-time unrolled, zero local spill)
// and writes `k` descending (total_key, idx) pairs per block into `part`.
template<int K>
__device__ __forceinline__ void topk_part_k(const float* __restrict__ xr, int n, int k, int2* __restrict__ part) {
    unsigned int lk[K];
    int li[K];
    #pragma unroll
    for (int m = 0; m < K; ++m) { lk[m] = 0u; li[m] = n; }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned int vk = f32_total_key(xr[i]);
        if (topk_better(vk, i, lk[K - 1], li[K - 1], n)) {
            lk[K - 1] = vk;
            li[K - 1] = i;
            #pragma unroll
            for (int m = K - 1; m > 0; --m) {
                if (topk_better(lk[m], li[m], lk[m - 1], li[m - 1], n)) {
                    unsigned int tk = lk[m - 1]; lk[m - 1] = lk[m]; lk[m] = tk;
                    int ti = li[m - 1]; li[m - 1] = li[m]; li[m] = ti;
                }
            }
        }
    }
    __shared__ int s_win;
    for (int j = 0; j < k; ++j) {
        unsigned int bk = lk[0];
        int bi = li[0];
        topk_reduce(bk, bi, n);
        if (threadIdx.x == 0) {
            part[(blockIdx.y * gridDim.x + blockIdx.x) * k + j] = make_int2((int)bk, bi);
            s_win = bi;
        }
        __syncthreads();
        if (s_win < n && li[0] == s_win) {
            #pragma unroll
            for (int m = 0; m < K - 1; ++m) { lk[m] = lk[m + 1]; li[m] = li[m + 1]; }
            lk[K - 1] = 0u;
            li[K - 1] = n;
        }
        __syncthreads();
    }
}

extern "C" __global__ void topk_part(const float* x, int n, int k, int2* part) {
    const float* xr = x + (size_t)blockIdx.y * n;
    if (k <= 16) {
        topk_part_k<16>(xr, n, k, part);
    } else {
        topk_part_k<32>(xr, n, k, part);
    }
}

// Stage 2 of GPU top-k: grid = rows, block = 256, parts * k <= 1024.
// Writes global top-k (val_bits, idx) per row in descending total order (first index on ties).
extern "C" __global__ void topk_rows(const int2* part, int n, int k, int parts, int2* out) {
    const int m_tot = parts * k;
    const int2* row_p = part + (size_t)blockIdx.x * m_tot;
    __shared__ unsigned int cand_k[1024];
    __shared__ int cand_i[1024];
    __shared__ int s_win;
    for (int p = threadIdx.x; p < m_tot; p += blockDim.x) {
        int2 c = row_p[p];
        cand_k[p] = (unsigned int)c.x;
        cand_i[p] = c.y;
    }
    __syncthreads();
    for (int j = 0; j < k; ++j) {
        unsigned int bk = 0u; int bi = n;
        for (int p = threadIdx.x; p < m_tot; p += blockDim.x) {
            unsigned int vk = cand_k[p]; int idx = cand_i[p];
            if (topk_better(vk, idx, bk, bi, n)) { bk = vk; bi = idx; }
        }
        topk_reduce(bk, bi, n);
        if (threadIdx.x == 0) {
            out[blockIdx.x * k + j] = make_int2(bi < n ? total_key_to_bits(bk) : (int)0xff800000u, bi);
            s_win = bi;
        }
        __syncthreads();
        if (s_win < n) {
            for (int p = threadIdx.x; p < m_tot; p += blockDim.x) {
                if (cand_i[p] == s_win) { cand_k[p] = 0u; cand_i[p] = n; }
            }
        }
        __syncthreads();
    }
}

// grid = rows, in place. Row r is vector r % per of token r / per (tokens `stride` floats apart).
extern "C" __global__ void l2_norm(float* x, int n, int per, int stride, float eps) {
    float* xr = x + (size_t)(blockIdx.x / per) * stride + (size_t)(blockIdx.x % per) * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    float sc = 1.0f / fmaxf(sqrtf(block_sum(s)), eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) xr[i] *= sc;
}

// Per-token values live in device memory so a captured graph can replay: step[0] = position, step[1] = CPU worker seq.

// grid = tokens (each rotates its per heads), block = n_rot / 2. NEOX pairs (i, i + n_rot/2), only lo <= i < hi (M-RoPE
// rotates each section of pairs by its own position). Token t sits at position step[0] + t.
extern "C" __global__ void rope_neox(float* x, int stride, int per, int n_rot, const int* step, float base, int lo, int hi,
                                     unsigned nt, unsigned ny, unsigned nx, unsigned period, unsigned mask) {
    int pos = step[0] + blockIdx.x;
    if (period) {
        unsigned j = threadIdx.x % period, axis = j % 3;
        if (j / 3 >= (axis == 0 ? nt : axis == 1 ? ny : nx)) axis = 3;
        pos = step[2 * axis] + (((mask >> axis) & 1) ? blockIdx.x : 0);
    }
    int i = threadIdx.x, half = n_rot / 2;
    if (i < lo || i >= hi) return;
    double theta = (double)pos * pow((double)base, -2.0 * i / n_rot);  // f64 is slow: once per token, not per head
    float s = (float)sin(theta), c = (float)cos(theta);
    for (int hd = 0; hd < per; hd++) {
        float* h = x + (size_t)(blockIdx.x * per + hd) * stride;
        float a = h[i], b = h[i + half];
        h[i] = a * c - b * s;
        h[i + half] = a * s + b * c;
    }
}

#if !STRATA_HIP
// A warp reuses one key across four consecutive queries. Keep each dot
// and head sum in the same order as the single-query decode path.
extern "C" __global__ void nemo_scores(const float* q, const float* w, const float* k,
                                        unsigned* scores, int nt, int nk, float scale) {
    int t0 = blockIdx.y * 4, j = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (j > nk - nt + min(nt-1, t0+3)) return;
    float key[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) key[i] = k[j*128 + lane + 32*i];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int t = t0+r;
        if (t >= nt || j > nk - nt + t || nk - nt + t < 2048) continue;
        float sum = 0;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            float s = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) s += q[(t*4+h)*128 + lane + 32*i] * key[i];
            sum += fmaxf(0.0f, warp_sum(s)) * w[t*4+h] * scale;
        }
        unsigned u = __float_as_uint(sum);
        if (!lane) scores[t*nk+j] = u ^ (u >> 31 ? 0xffffffffu : 0x80000000u);
    }
}

// One block per query. Find the 2048th greatest score by descending bytes.
// Emit in position order, admitting earlier positions first on threshold ties.
extern "C" __global__ void nemo_select(const unsigned* scores, unsigned* ids, int nt, int nk) {
    int t = blockIdx.x, i = threadIdx.x, n = nk - nt + t + 1;
    ids += t * 2048;
    if (n <= 2048) {
        for (int j = i; j < n; j += 256) ids[j] = j;
        return;
    }
    scores += t * nk;
    __shared__ unsigned hist[256], ties[256], threshold, rank;
    if (i == 0) { threshold = 0; rank = 2048; }
    __syncthreads();
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[i] = 0;
        __syncthreads();
        for (int j = i; j < n; j += 256) {
            unsigned v = scores[j];
            if ((v & mask) == threshold) atomicAdd(&hist[(v >> shift) & 255], 1u);
        }
        __syncthreads();
        if (i == 0) {
            unsigned r = rank;
            for (int b = 255; b >= 0; --b) {
                if (r <= hist[b]) { threshold |= (unsigned)b << shift; rank = r; break; }
                r -= hist[b];
            }
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    int begin = n*i/256, end = n*(i+1)/256;
    unsigned gt = 0, eq = 0;
    for (int j = begin; j < end; ++j) {
        gt += scores[j] > threshold;
        eq += scores[j] == threshold;
    }
    hist[i] = gt; ties[i] = eq;
    __syncthreads();
    if (i == 0) {
        unsigned at = 0, left = rank;
        for (int b = 0; b < 256; ++b) {
            unsigned take = min(left, ties[b]), count = hist[b] + take;
            hist[b] = at; ties[b] = take;
            at += count; left -= take;
        }
    }
    __syncthreads();
    unsigned pos = hist[i], left = ties[i];
    for (int j = begin; j < end; ++j) {
        unsigned v = scores[j];
        if (v > threshold || (v == threshold && left)) {
            ids[pos++] = j;
            if (v == threshold) --left;
        }
    }
}

// Device cache rows for indexed attention. Keep the same rounded keys as nemo_kv.
extern "C" __global__ void nemo_kv_rows(const float* k, const float* v, const float* ik, const float* nw, const float* nb,
        u16* kc, u16* vc, float* ic, const float* wi, float* wo, float* hk, float* hv, float* hi,
        int hd, int id, int ih, float eps, float ws) {
    int t = blockIdx.x, i = threadIdx.x, j = t*hd+i, a = t*id+i;
    if (i < hd) {
        u16 x = f2h(k[j]), y = f2h(v[j]);
        kc[j] = x;
        vc[j] = y;
        if (hk) hk[j] = h2f(x);
        if (hv) hv[j] = h2f(y);
    }
    if (i < ih) wo[t*ih+i] = wi[t*ih+i]*ws;
    float x = i < id ? ik[a] : 0.0f;
    float mean = block_sum(x)/id;
    float d = i < id ? x-mean : 0.0f;
    float inv = 1.0f/sqrtf(block_sum(d*d)/id+eps);
    if (i < id) {
        float key = h2f(f2h(d*inv*nw[i]+nb[i]));
        ic[a] = key;
        if (hi) hi[a] = key;
    }
}

// NemoChonk's 16 query heads share one K/V head. Four warps gather each 32-key
// tile once. Each warp scores eight positions for all heads, normalizes four
// heads and accumulates 64 columns of the output. Reuse K storage for V.
extern "C" __global__ void nemo_attn_tc(const float* q, const u16* kc, const u16* vc,
        const unsigned* idx, const int* cnt, float* out, int ns, float scale, int chunk) {
    constexpr int stride = 264;
    __shared__ __align__(16) u16 qs[16][stride], kv[32][stride], ps[16][40];
    __shared__ float scores[16][33], alpha[16];
    int t = blockIdx.x, tid = threadIdx.x, w = tid / 32, l = tid % 32, g = l / 4, u = l % 4;
    int z = blockIdx.y, splits = gridDim.y;
    int n = min(cnt[t], (z+1)*chunk);
    const unsigned* sel = idx + (size_t)t * ns;
    const float neg = __int_as_float(0xff800000);
    float acc[8][4] = {}, mx[4] = {neg, neg, neg, neg}, sum[4] = {};
    for (int i = tid; i < 16*256; i += 128) qs[i/256][i%256] = f2h(q[(size_t)t*4096 + i]);
    for (int base = z*chunk; base < n; base += 32) {
        __syncthreads();
        #pragma unroll
        for (int r = w; r < 32; r += 4) {
            uint4 v = make_uint4(0,0,0,0);
            if (base+r < n) v = ((const uint4*)kc)[(size_t)sel[base+r]*32 + l];
            ((uint4*)kv[r])[l] = v;
        }
        __syncthreads();
        float s[4] = {};
        #pragma unroll
        for (int k = 0; k < 256; k += 16) {
            const u32* a = (const u32*)&qs[g][k+2*u];
            const u32* b = (const u32*)&kv[w*8+g][k+2*u];
            mma16816(s, a[0], a[4*stride], a[4], a[4*stride+4], b[0], b[4]);
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) scores[g+8*(j/2)][w*8+2*u+j%2] = s[j] * scale;
        __syncthreads();
        #pragma unroll
        for (int r = w; r < 32; r += 4) {
            uint4 v = make_uint4(0,0,0,0);
            if (base+r < n) v = ((const uint4*)vc)[(size_t)sel[base+r]*32 + l];
            ((uint4*)kv[r])[l] = v;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int h = 4*w+j;
            float x = base+l < n ? scores[h][l] : neg;
            float m = fmaxf(mx[j], warp_max(x));
            float a = expf(mx[j]-m), p = expf(x-m);
            sum[j] = a*sum[j] + warp_sum(p);
            mx[j] = m;
            ps[h][l] = f2h(p);
            if (!l) alpha[h] = a;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= alpha[g+8*(i/2)];
            #pragma unroll
            for (int k = 0; k < 32; k += 16) {
                const u32* a = (const u32*)&ps[g][k+2*u];
                const u16* b = &kv[k+2*u][w*64+8*j+g];
                mma16816(acc[j], a[0], a[160], a[4], a[164],
                    (u32)b[0] | ((u32)b[stride]<<16), (u32)b[8*stride] | ((u32)b[9*stride]<<16));
            }
        }
    }
    __syncthreads();
    if (!l) for (int j = 0; j < 4; j++) {
        int h = 4*w+j;
        if (splits > 1) {
            float* dst = out + (((size_t)t*16+h)*splits+z)*258;
            dst[0] = mx[j];
            dst[1] = sum[j];
        }
        alpha[h] = splits > 1 ? 1.0f : (n ? 1.0f/sum[j] : 0.0f);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int h = g+8*(i/2);
            size_t th = (size_t)t*16+h;
            size_t start = splits > 1 ? (th*splits+z)*258+2 : th*256;
            out[start + w*64+8*j+2*u+i%2] = acc[j][i]*alpha[h];
        }
    }
}

extern "C" __global__ void nemo_attend(const float* q, const float* k, const float* v,
    const unsigned* ids, float* out, int p0, int nh, float scale) {
    int t = blockIdx.y, at = (t*nh + blockIdx.x)*256, i = threadIdx.x;
    int n = min(p0 + t + 1, 2048);
    __shared__ float sc[2048];
    __shared__ unsigned sel[2048];
    for (int j = i; j < n; j += 256) sel[j] = ids[t*2048+j];
    __syncthreads();
    for (int j = i/32; j < n; j += 8) {
        float s = 0;
        #pragma unroll
        for (int d = i%32; d < 256; d += 32) s += q[at+d] * k[sel[j]*256+d];
        s = warp_sum(s);
        if (i%32 == 0) sc[j] = s * scale;
    }
    __syncthreads();
    float mx = -3.4e38f;
    for (int j = i; j < n; j += 256) mx = fmaxf(mx, sc[j]);
    mx = block_max(mx);
    float z = 0;
    for (int j = i; j < n; j += 256) { sc[j] = expf(sc[j]-mx); z += sc[j]; }
    z = block_sum(z);
    __syncthreads();
    float acc = 0;
    #pragma unroll 8
    for (int j = 0; j < n; ++j) acc += sc[j] * v[sel[j]*256+i];
    out[at+i] = acc/z;
}
#endif

// Q and the three keys use sqrt(sum(x*x) + eps), unlike conv_silu's floor.
extern "C" __global__ void nemo_l2(float* mixed, int ch) {
    float* p = mixed + (size_t)blockIdx.y * ch + 128 * blockIdx.x + threadIdx.x;
    float x = *p;
    *p = x / sqrtf(block_sum(x * x) + 1e-6f);
}

// Four independent value rows per block. For prompt chunks give each
// row a warp so every lane has just four serial FMAs per update. Keep
// the narrower decode reduction for one or two tokens.
template<int W>
__device__ __forceinline__ void nemo_scan_rows(const float* mixed, const float* al, const float* be, const float* gt,
    const float* dtb, const float* a, float* state, float* out, int h, int dv, int nt, int ch,
    float scale, float dmin, int clamp_decay) {
    int lane = threadIdx.x % W;
    int row = blockIdx.x * 4 + threadIdx.x / W;
    int head = row / dv;
    float s[128/W];
    #pragma unroll
    for (int i = 0; i < 128/W; ++i) s[i] = state[row * 128 + lane + W*i];
    for (int t = 0; t < nt; ++t) {
        const float* x = mixed + (size_t)t * ch;
        float g = softplus(al[t*h + head] + dtb[head]) * a[head];
        float decay = expf(clamp_decay ? fminf(0.0f, fmaxf(dmin, g)) : g);
        #pragma unroll
        for (int i = 0; i < 128/W; ++i) s[i] *= decay;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* k = x + ((j == 3 ? 0 : j+1) * h + head) * 128 + lane;
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 128/W; ++i) dot += s[i] * k[W*i];
            #pragma unroll
            for (int m = 1; m < W; m *= 2) dot += __shfl_xor_sync(0xffffffff, dot, m, W);
            if (j < 3) {
                float v = x[4*h*128 + j*h*dv + row];
                float delta = (v - dot) * sigmoid(be[(3*t+j)*h + head]);
                #pragma unroll
                for (int i = 0; i < 128/W; ++i) s[i] += delta * k[W*i];
            } else if (lane == 0) {
                int at = t*h*dv + row;
                out[at] = dot * scale * silu(gt[at]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 128/W; ++i) state[row * 128 + lane + W*i] = s[i];
}

extern "C" __global__ void nemo_scan(const float* mixed, const float* al, const float* be, const float* gt,
    const float* dtb, const float* a, float* state, float* out, int h, int dv, int nt, int ch,
    float scale, float dmin, int clamp_decay) {
    if (blockDim.x == 128) nemo_scan_rows<32>(mixed, al, be, gt, dtb, a, state, out, h, dv, nt, ch, scale, dmin, clamp_decay);
    else nemo_scan_rows<8>(mixed, al, be, gt, dtb, a, state, out, h, dv, nt, ch, scale, dmin, clamp_decay);
}

extern "C" __global__ void nemo_norm(float* out, const float* norm, int h, int dv, float eps) {
    int i = blockIdx.x * dv + threadIdx.x;
    int at = blockIdx.y * h * dv + i;
    float x = threadIdx.x < dv ? out[at] : 0.0f;
    float ms = block_sum(x*x) / dv;
    if (threadIdx.x < dv) out[at] = x / sqrtf(ms + eps) * norm[i];
}

// NemoChonk's shared and routed experts. Keep the intermediate on the device.
#if !STRATA_HIP
// Match cpu_moe::quantize_q8k even when the regular GEMM uses per-32 scales.
// One warp quantizes one 256-element block, with ties going to the first value.
extern "C" __global__ void nemo_q8k(const float* x, int* q, int blocks) {
    int b = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (b >= blocks) return;
    float v[8], peak = 0.f;
    int pos = 256;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int i = lane + 32*j;
        v[j] = x[b*256+i];
        if (fabsf(v[j]) > fabsf(peak)) { peak = v[j]; pos = i; }
    }
    float d, id;
    q8k_scale(peak, pos, d, id);
    if (!lane) q[blocks*64+b] = __float_as_int(d);
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        ((signed char*)q)[b*256+lane+32*j] = (signed char)__float2int_rn(v[j]*id);
}

// Each group of eight lanes mirrors one AVX2 accumulator. Reuse the decoded
// weights across up to four routed tokens. IQ1_S keeps its delta sum separate.
template<int T>
__device__ void nemo_iq_dot(const u64* tiles, const int* ids, const int* q, float* out,
                            int rows, int nb, int blocks) {
    int lane = threadIdx.x % 8, row = blockIdx.x*16 + threadIdx.x/8;
    const u64* tile = tiles + 2*blockIdx.y;
    int first = (int)tile[1], count = tile[1] >> 32;
    const int bytes = T == 16 ? 66 : T == 17 ? 74 : T == 22 ? 82 : 50;
    const u8* w = (const u8*)tile[0] + row*nb*bytes;
    int src[4];
    float sum[4] = {}, delta[4] = {};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = first + (j < count ? j : 0);
        src[j] = (ids ? ids[i] : i)*nb;
    }
    for (int i = 0; i < nb; ++i) {
        const u8* b = w + i*bytes;
        int acc[4] = {}, bias[4] = {};
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            int l = lane/2, scale, sign = 0;
            u64 grid;
            if (T == 19) {
                int h = ld16(b + 34 + 2*ib);
                grid = iq1s_grid[b[2+4*ib+l] | (((h >> (3*l)) & 7) << 8)];
                scale = 2*((h >> 12) & 7)+1;
                sign = (h & 32768) ? -scale : scale;
            } else if (T == 16) {
                u32 h = ld16(b+6+8*ib) | (ld16(b+8+8*ib)<<16);
                grid = iq2xxs_grid[b[2+8*ib+l]];
                scale = 2*(h >> 28)+1;
                sign = ksigns_iq2xs[(h >> (7*l)) & 127];
            } else if (T == 17) {
                int h = ld16(b+2+8*ib+2*l);
                grid = iq2xs_grid[h & 511];
                scale = 2*((b[66+ib] >> (4*(l/2))) & 15)+1;
                sign = ksigns_iq2xs[h >> 9];
            } else {
                grid = iq2s_grid[b[2+4*ib+l] | ((b[66+ib] << (8-2*l)) & 768)];
                scale = 2*((b[74+ib] >> (4*(l/2))) & 15)+1;
                sign = b[34+4*ib+l];
            }
            int g = (int)(grid >> (32*(lane & 1)));
            if (T != 19) g = apply_signs(g, (sign >> (4*(lane & 1))) & 15);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int x = q[(src[j]+i)*64+ib*8+lane];
                acc[j] += scale*__dp4a(g, x, 0);
                if (T == 19) bias[j] += sign*__dp4a(0x01010101, x, 0);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float d = ldh(b)*__int_as_float(q[blocks*64+src[j]+i]);
            sum[j] = fmaf(d, (float)acc[j], sum[j]);
            if (T == 19) {
                int z = bias[j];
                for (int step = 4; step; step >>= 1) z += __shfl_xor_sync(0xffffffff, z, step, 8);
                delta[j] = __fadd_rn(delta[j], __fmul_rn(d*0.125f, (float)z));
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float s = sum[j];
        for (int step = 4; step; step >>= 1) s += __shfl_xor_sync(0xffffffff, s, step, 8);
        if (!lane && j < count) out[(first+j)*rows+row] = T == 19 ? s+delta[j] : s*0.125f;
    }
}

extern "C" __global__ void nemo_iq(int ty, const u64* tiles, const int* ids, const int* q,
                                   float* out, int rows, int nb, int blocks) {
    if (ty == 16) nemo_iq_dot<16>(tiles, ids, q, out, rows, nb, blocks);
    if (ty == 17) nemo_iq_dot<17>(tiles, ids, q, out, rows, nb, blocks);
    if (ty == 19) nemo_iq_dot<19>(tiles, ids, q, out, rows, nb, blocks);
    if (ty == 22) nemo_iq_dot<22>(tiles, ids, q, out, rows, nb, blocks);
}
#endif

extern "C" __global__ void nemo_relu_sqr(float* x, int n, float lim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    if (lim > 0.0f) v = lim * tanhf(v / lim);
    v = fmaxf(v, 0.0f);
    x[i] = v * v;
}

extern "C" __global__ void add(float* x, const float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

extern "C" __global__ void swiglu(float* g, const float* u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = silu(g[i]) * u[i];
}

extern "C" __global__ void gather_mul(float* w, const int* ids, const float* table, int k) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < k) w[j] *= table[ids[j]];
}
extern "C" __global__ void wsum(float* y, const float* ye, const float* w, int k, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float a = 0.0f; for (int j = 0; j < k; j++) a += w[j] * ye[(size_t)j * n + i]; y[i] = a; }
}
extern "C" __global__ void add_scale(float* x, const float* y, int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = (x[i] + y[i]) * s;
}

// Row r of n: g[r * gs + i] = gelu_tanh(g[r * gs + i]) * u[r * us + i] (Gemma 4).
extern "C" __global__ void geglu(float* g, const float* u, int gs, int us, int n, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (i < n && r < rows) {
        float x = g[(size_t)r * gs + i];
        g[(size_t)r * gs + i] = 0.5f * x * (1.0f + tanhf(0.7978845608028654f * x * (1.0f + 0.044715f * x * x))) * u[(size_t)r * us + i];
    }
}

// g = silu(min(g, lim)) * clamp(u, -lim, lim) (ggml swiglu with limit).
extern "C" __global__ void swiglu_clamp(float* g, const float* u, int n, float lim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = silu(fminf(g[i], lim)) * fminf(fmaxf(u[i], -lim), lim);
}

#if !STRATA_HIP && defined(STRATA_DS_PREFILL_CHAIN)
// Swap token and output-group axes, preserving every payload bit.
extern "C" __global__ void ds_transpose(const u32* x, u32* y, int outer, int inner, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= outer * inner * width) return;
    int row = i / width;
    y[i] = x[((row % outer) * inner + row / outer) * width + i % width];
}
#endif

// DeepSeek-V4.1 query/output rows for `mla_attn`: row r of x (hd floats, xs apart) times `scale` into row r of y
// (ow floats, ys apart), its last n_rot dims rotated in adjacent pairs by cs (cos, sin of each pair; `inverse`
// de-ropes), dims hd..ow zero but dim sink + r % nh, which is 1 (sink 0: no sink dims).
extern "C" __global__ void ds_rope(const float* x, int xs, float* y, int ys, int rows, int nh, int hd, int ow, int n_rot,
                                   const float* cs, int inverse, float scale, int sink) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * ow || n_rot < 0 || n_rot > hd) return;  // no negative offsets
    int r = i / ow, j = i % ow, off = hd - n_rot;
    const float* xr = x + (size_t)r * xs;
    float v;
    if (j >= hd) v = (sink > 0 && j == sink + r % nh) ? 1.f : 0.f;
    else if (j < off) v = xr[j] * scale;
    else {
        int p = (j - off) / 2;
#if !STRATA_HIP && defined(STRATA_DS_PREFILL_CHAIN)
        // Prefill uses host Rope::cs per token. Match the separate CPU products
        // and add/subtract before scaling. Decode keeps its original expression.
        if (rows > nh) {
            const float* pair = cs + (r / nh) * n_rot + 2 * p;
            float a = xr[off + 2 * p], b = xr[off + 2 * p + 1];
            float sign = inverse ? -1.f : 1.f;
            float val = (j - off) % 2 == 0
                ? __fsub_rn(__fmul_rn(a, pair[0]), __fmul_rn(__fmul_rn(sign, b), pair[1]))
                : __fadd_rn(__fmul_rn(__fmul_rn(a, pair[1]), sign), __fmul_rn(b, pair[0]));
            y[(size_t)r * ys + j] = __fmul_rn(val, scale);
            return;
        }
#endif
        float c = cs[2 * p], s = inverse ? -cs[2 * p + 1] : cs[2 * p + 1], a = xr[off + 2 * p], b = xr[off + 2 * p + 1];
        v = ((j - off) % 2 == 0 ? a * c - b * s : a * s + b * c) * scale;
    }
    y[(size_t)r * ys + j] = v;
}

// Inkling's SITU on rows of 2n floats, n gates then n ups: gate = beta*tanh(gate/beta) * sigmoid(gate) * lb*tanh(up/lb)
// (lb not above 0: times the up as it is). Gate and up are first multiplied by sc[row] (sc null: by 1).
extern "C" __global__ void situ(float* y, int n, int rows, const float* sc, float beta, float lb) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * rows) return;
    float* g = y + (size_t)(i / n) * 2 * n + i % n;
    float s = sc ? sc[i / n] : 1.f, gv = *g * s, u = g[n] * s;
    if (lb > 0.f) u = lb * tanhf(u / lb);
    *g = beta * tanhf(gv / beta) / (1.f + expf(-gv)) * u;
}

extern "C" __global__ void situ_q(const float* y, int n, const float* sc, float beta, float lb, signed char* out) {
    size_t row = blockIdx.y;
    int c = blockIdx.x * 256, i = threadIdx.x * 8;
    bool valid = c + i < n;
    float s = sc ? sc[row] : 1.f;
    auto act = [=](float gg, float uu) -> float {
        gg *= s; uu *= s;
        if (lb > 0.f) uu = lb * tanhf(uu / lb);
        return beta * tanhf(gg / beta) / (1.f + expf(-gg)) * uu;
    };
    float4 ga = make_float4(0.f, 0.f, 0.f, 0.f), gc = make_float4(0.f, 0.f, 0.f, 0.f);
    if (valid) {
        const float* g = y + row * 2 * n + c + i;
        const float* u = g + n;
        ga = *(const float4*)g; gc = *(const float4*)(g + 4);
        float4 ua = *(const float4*)u, uc = *(const float4*)(u + 4);
        ga = make_float4(act(ga.x, ua.x), act(ga.y, ua.y), act(ga.z, ua.z), act(ga.w, ua.w));
        gc = make_float4(act(gc.x, uc.x), act(gc.y, uc.y), act(gc.z, uc.z), act(gc.w, uc.w));
    }
    size_t o = row * n + c;
    signed char* qs = out + o;
    float* xd = (float*)(out + (size_t)gridDim.y * n) + o / 32;
#if LLAMA_Q8
    float d, id;
    {
        float vv[8] = {ga.x, ga.y, ga.z, ga.w, gc.x, gc.y, gc.z, gc.w};
        float mx = 0.f, sv = 0.f; int si = 1 << 30;
        for (int j = 0; j < 8; j++) mx = fmaxf(mx, fabsf(vv[j]));
        if (valid) for (int j = 0; j < 8; j++) if (fabsf(vv[j]) == mx && si > i + j) { sv = vv[j]; si = i + j; }
        q8k_scale<32>(sv, si, d, id);
    }
    if (valid) {
        int2 q = make_int2(pack4(__float2int_rn(ga.x * id), __float2int_rn(ga.y * id), __float2int_rn(ga.z * id), __float2int_rn(ga.w * id)),
                           pack4(__float2int_rn(gc.x * id), __float2int_rn(gc.y * id), __float2int_rn(gc.z * id), __float2int_rn(gc.w * id)));
        *(int2*)(qs + i) = q;
        if ((threadIdx.x & 3) == 0) xd[i >> 5] = d;
    }
#else
    unsigned m = c + 256 > n ? __ballot_sync(0xffffffff, valid) : 0xffffffff;
    if (valid) quant8(ga, gc, i, qs, xd, m);
#endif
}

extern "C" __global__ void softcap(float* x, int n, float cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

// ---- Inkling 2's decode token on the device (inkling2::device); the host math is in src/inkling2/forward.rs ----

// Depth mix, one block of 256 per (query row, token): softmax-weighted sum of the RMS-normed states (the nb blocks
// of shape [nb][nt][n], then cur [nt][n]; at most 5), scored by state . query / sqrt(n).
extern "C" __global__ void ink_mix(const float* blocks, int nb, const float* cur, const float* q, float* out, int n, int nt) {
    int qid = blockIdx.x, tok = blockIdx.y;
    const float* qr = q + (size_t)qid * n;
    float sc[5], lg[5], mx = -3.0e38f, z = 0.f;
    for (int s = 0; s <= nb; s++) {
        const float* x = s < nb ? blocks + ((size_t)s * nt + tok) * n : cur + (size_t)tok * n;
        float ss = 0.f, d = 0.f;
        for (int i = threadIdx.x; i < n; i += 256) { ss += x[i] * x[i]; d += x[i] * qr[i]; }
        sc[s] = 1.f / sqrtf(block_sum(ss) / (float)n + 1e-6f);
        lg[s] = block_sum(d) * sc[s] / sqrtf((float)n);
        mx = fmaxf(mx, lg[s]);
    }
    for (int s = 0; s <= nb; s++) { lg[s] = expf(lg[s] - mx); z += lg[s]; }
    size_t oo = ((size_t)qid * nt + tok) * n;
    for (int i = threadIdx.x; i < n; i += 256) {
        float o = 0.f;
        for (int s = 0; s <= nb; s++) {
            float v = s < nb ? blocks[((size_t)s * nt + tok) * n + i] : cur[(size_t)tok * n + i];
            o += lg[s] / z * sc[s] * v;
        }
        out[oo + i] = o;
    }
}

// Loop controllers, the gates across nt tokens: block (r, j, tok). cur [min(nins, count)][nt][n], msg [count][nt][n].
extern "C" __global__ void ink_ctrl_gate(const u16* down, const float* cur, int nins, const float* msg, float* gate,
                                          int n, int rank, int nt) {
    int r = blockIdx.x, j = blockIdx.y, tok = blockIdx.z, count = gridDim.y;
    const u16* w = down + ((size_t)j * rank + r) * 2 * n;
    const float* c = cur + ((size_t)min(j, nins - 1) * nt + tok) * n;
    const float* m = msg + ((size_t)j * nt + tok) * n;
    float a = 0.f, b = 0.f, sa = 0.f, sb = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) {
        a += h2f(w[i]) * c[i]; b += h2f(w[n + i]) * m[i];
        sa += c[i] * c[i]; sb += m[i] * m[i];
    }
    a = block_sum(a); b = block_sum(b); sa = block_sum(sa); sb = block_sum(sb);
    if (threadIdx.x == 0)
        gate[((size_t)tok * count + j) * rank + r] = a / sqrtf(sa / (float)n + 1e-6f) + b / sqrtf(sb / (float)n + 1e-6f);
}

// Loop controllers, the update across nt tokens: block (x, j, tok).
extern "C" __global__ void ink_ctrl_out(const u16* gain, const u16* forget, const float* gate, const float* cur, int nins,
                                         const float* msg, float* out, int n, int rank, int nt) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y, tok = blockIdx.z, count = gridDim.y;
    if (c >= n) return;
    const u16* gw = gain + (size_t)j * rank * n + c;
    const u16* fw = forget + (size_t)j * rank * n + c;
    float g = 0.f, f = 0.f;
    for (int r = 0; r < rank; r++) {
        float t = gate[((size_t)tok * count + j) * rank + r];
        g += t * h2f(gw[(size_t)r * n]); f += t * h2f(fw[(size_t)r * n]);
    }
    size_t co = ((size_t)min(j, nins - 1) * nt + tok) * n + c;
    size_t mo = ((size_t)j * nt + tok) * n + c;
    float x = cur[co];
    f = fminf(fmaxf(f, -10.f), 10.f);
    g = fminf(fmaxf(g, -10.f), 10.f);
    out[mo] = x - tanhf(f) * x + tanhf(g) * msg[mo];
}

// The same two controllers for a prompt chunk, tiled over tokens: a block holds 64 tokens of one controller and all
// `rank` rows (a 64 x 64 output tile), so a weight row is read once per 64 tokens where the per-token kernels above
// read it once per token (32x the traffic of the tile, and a block reduction per output). 16 x 16 threads, 4 x 4
// outputs each; both read and write the layout of the per-token pair, so nothing outside these four kernels changes.
extern "C" __global__ void __launch_bounds__(256) ink_ctrl_gate_b(const u16* down, const float* cur, int nins,
                                                                  const float* msg, float* gate, int n, int rank, int nt) {
    constexpr int BT = 64;
    __shared__ __align__(16) float xs[BT][65];
    __shared__ __align__(16) u16 ws[BT][65];
    __shared__ float sc[BT][2];
    const int j = blockIdx.x, t0 = blockIdx.y * BT, tw = 2 * n, count = gridDim.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* ccur = cur + (size_t)min(j, nins - 1) * nt * n;
    const float* cmsg = msg + (size_t)j * nt * n;
    // The RMS of both inputs of each token, one warp a token: the per-token kernel folds this into its one dot.
    for (int tt = warp; tt < BT; tt += 8) {
        const int t = t0 + tt;
        float sa = 0.f, sb = 0.f;
        if (t < nt) {
            const float* c = ccur + (size_t)t * n;
            const float* m = cmsg + (size_t)t * n;
            for (int i = lane; i < n; i += 32) { sa += c[i] * c[i]; sb += m[i] * m[i]; }
        }
        sa = warp_sum(sa); sb = warp_sum(sb);
        if (lane == 0) { sc[tt][0] = rsqrtf(sa / (float)n + 1e-6f); sc[tt][1] = rsqrtf(sb / (float)n + 1e-6f); }
    }
    __syncthreads();
    const int ty = tid >> 4, tx = tid & 15;
    float acc[4][4];
    for (int i = 0; i < 4; i++) for (int r = 0; r < 4; r++) acc[i][r] = 0.f;
    for (int k0 = 0; k0 < tw; k0 += 64) {
        for (int i = tid; i < BT * 64; i += 256) {
            const int tt = i >> 6, kk = i & 63, t = t0 + tt, k = k0 + kk;
            float v = 0.f;
            if (t < nt) {
                const float* c = ccur + (size_t)t * n;
                const float* m = cmsg + (size_t)t * n;
                v = k < n ? c[k] * sc[tt][0] : m[k - n] * sc[tt][1];
            }
            xs[tt][kk] = v;
        }
        for (int i = tid; i < 64 * 64; i += 256) {
            const int r = i >> 6, kk = i & 63;
            ws[r][kk] = r < rank && k0 + kk < tw ? down[((size_t)j * rank + r) * tw + k0 + kk] : (u16)0;
        }
        __syncthreads();
        for (int k = 0; k < 64; k++) {
            float xv[4], wv[4];
#pragma unroll
            for (int i = 0; i < 4; i++) xv[i] = xs[ty * 4 + i][k];
#pragma unroll
            for (int r = 0; r < 4; r++) wv[r] = h2f(ws[tx * 4 + r][k]);
#pragma unroll
            for (int i = 0; i < 4; i++) {
#pragma unroll
                for (int r = 0; r < 4; r++) acc[i][r] = fmaf(xv[i], wv[r], acc[i][r]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int t = t0 + ty * 4 + i;
        if (t >= nt) break;
#pragma unroll
        for (int r = 0; r < 4; r++) {
            if (tx * 4 + r < rank) gate[((size_t)t * count + j) * rank + tx * 4 + r] = acc[i][r];
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) ink_ctrl_out_b(const u16* gain, const u16* forget, const float* gate,
                                                                 const float* cur, int nins, const float* msg, float* out,
                                                                 int n, int rank, int nt) {
    constexpr int BT = 64;
    __shared__ __align__(16) float gs[BT][65];
    __shared__ __align__(16) u16 ws[2][BT][65];
    const int j = blockIdx.x, c0 = blockIdx.y * BT, t0 = blockIdx.z * BT, count = gridDim.x;
    const int tid = threadIdx.x;
    for (int i = tid; i < BT * 64; i += 256) {
        const int tt = i >> 6, r = i & 63, t = t0 + tt;
        gs[tt][r] = t < nt && r < rank ? gate[((size_t)t * count + j) * rank + r] : 0.f;
    }
    for (int i = tid; i < BT * 64; i += 256) {
        const int r = i >> 6, cc = i & 63, c = c0 + cc;
        const bool in = r < rank && c < n;
        const size_t at = ((size_t)j * rank + r) * n + c;
        ws[0][r][cc] = in ? gain[at] : (u16)0;
        ws[1][r][cc] = in ? forget[at] : (u16)0;
    }
    __syncthreads();
    const int ty = tid >> 4, tx = tid & 15;
    float ag[4][4], af[4][4];
    for (int i = 0; i < 4; i++) for (int cc = 0; cc < 4; cc++) { ag[i][cc] = 0.f; af[i][cc] = 0.f; }
    for (int r = 0; r < rank; r++) {
        float gv[4], wg[4], wf[4];
#pragma unroll
        for (int i = 0; i < 4; i++) gv[i] = gs[ty * 4 + i][r];
#pragma unroll
        for (int cc = 0; cc < 4; cc++) { wg[cc] = h2f(ws[0][r][tx * 4 + cc]); wf[cc] = h2f(ws[1][r][tx * 4 + cc]); }
#pragma unroll
        for (int i = 0; i < 4; i++) {
#pragma unroll
            for (int cc = 0; cc < 4; cc++) { ag[i][cc] = fmaf(gv[i], wg[cc], ag[i][cc]); af[i][cc] = fmaf(gv[i], wf[cc], af[i][cc]); }
        }
    }
    for (int i = 0; i < 4; i++) {
        const int t = t0 + ty * 4 + i;
        if (t >= nt) break;
        const int c = c0 + tx * 4;
        if (c >= n) continue;
        float* o = out + ((size_t)j * nt + t) * n + c;
        const float* x = cur + ((size_t)min(j, nins - 1) * nt + t) * n + c;
        const float* m = msg + ((size_t)j * nt + t) * n + c;
        const int cnt = min(4, n - c);
        for (int cc = 0; cc < cnt; cc++) {
            const float f = fminf(fmaxf(af[i][cc], -10.f), 10.f), g = fminf(fmaxf(ag[i][cc], -10.f), 10.f);
            o[cc] = x[cc] - tanhf(f) * x[cc] + tanhf(g) * m[cc];
        }
    }
}

// Short causal convolution with a residual (nc at most 8; out may be cur): hist holds the last nc - 1 inputs, the
// oldest first, and is advanced by cur. taps ([c / per][lag], lag 0 the current input) may be null.
extern "C" __global__ void ink_conv(const float* cur, const float* w, const float* taps, float* hist, float* out, int n, int nc, int per) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    float x[8], o = 0.f;
    for (int k = 0; k + 1 < nc; k++) x[k] = hist[(size_t)k * n + c];
    x[nc - 1] = cur[c];
    for (int k = 0; k < nc; k++) o += x[k] * w[c * nc + k];
    if (taps) for (int lag = 0; lag < nc; lag++) o += x[nc - 1 - lag] * taps[c / per * nc + lag];
    out[c] = (x[nc - 1] + o) / sqrtf((float)((taps ? 2 * nc : nc) + 1));
    for (int k = 0; k + 1 < nc; k++) hist[(size_t)k * n + c] = x[k + 1];
}

// Batched causal short convolution for Inkling 2 prefill (o != cur).
// mode 0 (grid [ceil(n/256), nt]): writes o[tok, c]; mode 1 (grid [ceil(n/256), 1]): advances hist.
extern "C" __global__ void ink_conv_batch(const float* cur, const float* w, const float* taps, float* hist, float* o,
                                          int n, int nc, int per, int nt, int mode) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    if (mode != 0) {
        float old[8];
        for (int k = 0; k + 1 < nc; k++) old[k] = hist[(size_t)k * n + c];
        for (int k = 0; k + 1 < nc; k++) {
            int src = nt - (nc - 1) + k;
            hist[(size_t)k * n + c] = src >= 0 ? cur[(size_t)src * n + c] : old[(nc - 1) + src];
        }
        return;
    }
    int tok = blockIdx.y;
    float x[8], acc = 0.f;
    for (int k = 0; k < nc; k++) {
        int s = tok - (nc - 1) + k;
        float xv = s < 0 ? hist[(size_t)((nc - 1) + s) * n + c] : cur[(size_t)s * n + c];
        x[k] = xv;
        acc += xv * w[c * nc + k];
    }
    if (taps) {
        int nheads = n / per;
        size_t tp_base = ((size_t)tok * nheads + c / per) * nc;
        for (int lag = 0; lag < nc; lag++) acc += x[nc - 1 - lag] * taps[tp_base + lag];
    }
    o[(size_t)tok * n + c] = (x[nc - 1] + acc) / sqrtf((float)((taps ? 2 * nc : nc) + 1));
}

// acc[tok] = (cpu ? cpu[tok] : 0) + sum_{e < ne} wts[tok, e] * d[(tok * ne + e) * n + c]. blockIdx.y = tok.
extern "C" __global__ void ink_ffn_sum(float* acc, const float* d, const float* wts, int ne, int n, const float* cpu) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, tok = blockIdx.y;
    if (c >= n) return;
    float o = cpu ? cpu[(size_t)tok * n + c] : 0.f;
    size_t db = (size_t)tok * ne * n + c, wb = (size_t)tok * ne;
    for (int e = 0; e < ne; e++) o += wts[wb + e] * d[db + (size_t)e * n];
    acc[(size_t)tok * n + c] = o;
}

// Absorbed MLA attention (GigaChat 4): one latent K/V row of hd f16 a position, read by every head; V is its first
// vd values. Block = (query t, blockDim.x / 32 heads, key split z), one warp a head. A tile of 32 rows sits in shared memory as
// words of two f16 with rows of hd / 2 + 1 words (an odd stride, so the 32 lanes that each read one row hit 32
// banks) and serves as K and as V. Query t sees cnt[t] keys: positions idx[t * ns + j], or j when idx is null; split z
// of nsp takes a run of them. q is pre-scaled f32 [t][head][hd]. With nsp 1, out f32 [t][head][vd] gets the result;
// else part [t][head][z] gets (max, sum, unnormalized V sum) for `mla_combine`. Lane c keeps V values 2c, 2c + 1 of
// each 64. Needs hd % 2 == 0, vd % 64 == 0, vd <= 512, nh a multiple of the heads a block.
extern "C" __global__ void mla_attn(const float* q, const u16* kc, const unsigned* idx, const int* cnt, float* out,
                                    float* part, int nh, int hd, int vd, int ns, int nsp) {
    extern __shared__ float sm[];
    int nw = blockDim.x >> 5, t = blockIdx.x, h0 = blockIdx.y * nw, z = blockIdx.z, w = threadIdx.x >> 5, c = threadIdx.x & 31, n = cnt[t];
    int hw = hd / 2, st = hw + 1, nv = vd / 64;
    float* qs = sm;
    unsigned* kt = (unsigned*)(qs + nw * hd);
    for (int i = threadIdx.x; i < nw * hd; i += blockDim.x) qs[i] = q[((size_t)t * nh + h0) * hd + i];
    const unsigned* sel = idx ? idx + (size_t)t * ns : nullptr;
    int per = ((n + nsp - 1) / nsp + 31) & ~31, jb = z * per, je = min(n, jb + per);
    float2 acc[8];
    for (int k = 0; k < 8; k++) acc[k] = make_float2(0.0f, 0.0f);
    float m = __int_as_float(0xff800000), l = 0.0f;
    for (int j0 = jb; j0 < je; j0 += 32) {
        __syncthreads();
        for (int r = w; r < 32; r += nw) {
            int j = j0 + r;
            const unsigned* src = j < je ? (const unsigned*)(kc + (size_t)(sel ? sel[j] : j) * hd) : nullptr;
            for (int i = c; i < hw; i += 32) kt[r * st + i] = src ? src[i] : 0u;
        }
        __syncthreads();
        float s = __int_as_float(0xff800000);
        if (j0 + c < je) {
            const float2* qh = (const float2*)(qs + w * hd);
            const unsigned* kr = kt + c * st;
            float d0 = 0.0f, d1 = 0.0f;
            for (int i = 0; i < hw; i++) {
                float2 k = ink_h2f2(kr[i]), qq = qh[i];
                d0 = fmaf(qq.x, k.x, d0);
                d1 = fmaf(qq.y, k.y, d1);
            }
            s = d0 + d1;
        }
        float mx = s;
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        float mn = fmaxf(m, mx), a = expf(m - mn), p = j0 + c < je ? expf(s - mn) : 0.0f, ps = p;
        for (int o = 16; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffff, ps, o);
        l = l * a + ps;
        m = mn;
        for (int k = 0; k < nv; k++) { acc[k].x *= a; acc[k].y *= a; }
        int nj = min(32, je - j0);
        for (int j = 0; j < nj; j++) {
            float pj = __shfl_sync(0xffffffff, p, j);
            const unsigned* vr = kt + j * st;
            for (int k = 0; k < nv; k++) {
                float2 v = ink_h2f2(vr[c + 32 * k]);
                acc[k].x = fmaf(pj, v.x, acc[k].x);
                acc[k].y = fmaf(pj, v.y, acc[k].y);
            }
        }
    }
    size_t th = (size_t)t * nh + h0 + w;
    if (nsp == 1) {
        float* o = out + th * vd;
        for (int k = 0; k < nv; k++) { o[64 * k + 2 * c] = acc[k].x / l; o[64 * k + 2 * c + 1] = acc[k].y / l; }
        return;
    }
    float* o = part + (th * nsp + z) * (vd + 2);
    if (c == 0) { o[0] = m; o[1] = l; }
    for (int k = 0; k < nv; k++) { o[2 + 64 * k + 2 * c] = acc[k].x; o[2 + 64 * k + 2 * c + 1] = acc[k].y; }
}

// `mla_attn` for prompts on the tensor cores (mma m16n8k16, f16 in, f32 sums): block = (query t, 32 heads, key
// split z), 8 warps. Q (f16) and a tile of 32 key rows sit in shared memory with rows of hd + 8 halves; warp w takes
// heads 16 (w & 1) .. +16 and, for S = Q K^T, keys 8 (w >> 1) .. +8 of the tile, for O += P V, a quarter of vd.
// The online softmax goes through shared memory (S f32, P f16), warp w keeping max and sum of heads 4w .. 4w + 3.
// Same inputs and outputs as `mla_attn`, Q scaled by qsc; with qp the dims from vd on come from qp (rows qps apart,
// one a (query, head)) and q holds only the first vd dims (rows vd apart). Needs hd % 16 == 0, vd % 32 == 0, vd <= 512, nh % 32 == 0.
extern "C" __global__ void __launch_bounds__(256) mla_attn_tc(const float* q, const u16* kc, const unsigned* idx, const int* cnt, float* out,
                                                              float* part, int nh, int hd, int vd, int ns, int nsp, const float* qp, int qps, float qsc) {
    extern __shared__ float sm[];
    const float ninf = __int_as_float(0xff800000);
    int t = blockIdx.x, h0 = blockIdx.y * 32, z = blockIdx.z, w = threadIdx.x >> 5, l = threadIdx.x & 31, g = l >> 2, tq = l & 3, n = cnt[t];
    int hs = hd + 8, mt = w & 1, nq = vd / 32;
    u16* qs = (u16*)sm;
    u16* ks = qs + 32 * hs;
    float* ss = (float*)(ks + 32 * hs);  // [32][33]
    u16* ps = (u16*)(ss + 32 * 33);      // [32][40]
    float* al = (float*)(ps + 32 * 40);  // [32] rescale of the step, at the end the sums
    float* mm = al + 32;                 // [32] the maxima at the end
    for (int i = threadIdx.x; i < 32 * hd; i += 256) {
        int r = i / hd, d = i % hd;
        size_t th = (size_t)t * nh + h0 + r;
        qs[r * hs + d] = f2h((qp ? (d >= vd ? qp[th * qps + d - vd] : q[th * vd + d]) : q[th * hd + d]) * qsc);
    }
    const unsigned* sel = idx ? idx + (size_t)t * ns : nullptr;
    int per = ((n + nsp - 1) / nsp + 31) & ~31, jb = z * per, je = min(n, jb + per), hw = hd / 8;
    float acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    float rm[4] = {ninf, ninf, ninf, ninf}, rl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j0 = jb; j0 < je; j0 += 32) {
        __syncthreads();
        for (int i = threadIdx.x; i < 32 * hw; i += 256) {
            int r = i / hw, c = i % hw, j = j0 + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (j < je) v = ((const uint4*)(kc + (size_t)(sel ? sel[j] : j) * hd))[c];
            *(uint4*)(ks + r * hs + 8 * c) = v;
        }
        __syncthreads();
        {
            float c4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const u16* qa = qs + (mt * 16 + g) * hs + 2 * tq;
            const u16* kb = ks + ((w >> 1) * 8 + g) * hs + 2 * tq;
            for (int k0 = 0; k0 < hd; k0 += 16)
                mma16816(c4, *(const u32*)(qa + k0), *(const u32*)(qa + 8 * hs + k0), *(const u32*)(qa + k0 + 8), *(const u32*)(qa + 8 * hs + k0 + 8),
                         *(const u32*)(kb + k0), *(const u32*)(kb + k0 + 8));
            int r0 = mt * 16 + g, cc = (w >> 1) * 8 + 2 * tq;
            ss[r0 * 33 + cc] = c4[0]; ss[r0 * 33 + cc + 1] = c4[1]; ss[(r0 + 8) * 33 + cc] = c4[2]; ss[(r0 + 8) * 33 + cc + 1] = c4[3];
        }
        __syncthreads();
        bool ok = j0 + l < je;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = 4 * w + i;
            float s = ok ? ss[r * 33 + l] : ninf, mx = s;
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
            float mn = fmaxf(rm[i], mx), a = expf(rm[i] - mn), p = ok ? expf(s - mn) : 0.0f, sum = p;
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
            rl[i] = rl[i] * a + sum;
            rm[i] = mn;
            ps[r * 40 + l] = f2h(p);
            if (l == 0) al[r] = a;
        }
        __syncthreads();
        float alo = al[mt * 16 + g], ahi = al[mt * 16 + g + 8];
#pragma unroll
        for (int j = 0; j < 16; j++) if (j < nq) { acc[j][0] *= alo; acc[j][1] *= alo; acc[j][2] *= ahi; acc[j][3] *= ahi; }
        const u16* pa = ps + (mt * 16 + g) * 40 + 2 * tq;
#pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 16) {
            u32 a0 = *(const u32*)(pa + k0), a1 = *(const u32*)(pa + 8 * 40 + k0), a2 = *(const u32*)(pa + k0 + 8), a3 = *(const u32*)(pa + 8 * 40 + k0 + 8);
            const u16* v0 = ks + (k0 + 2 * tq) * hs + (w >> 1) * (vd / 4) + g;
#pragma unroll
            for (int j = 0; j < 16; j++) if (j < nq) {
                const u16* v = v0 + 8 * j;
                mma16816(acc[j], a0, a1, a2, a3, (u32)v[0] | ((u32)v[hs] << 16), (u32)v[8 * hs] | ((u32)v[9 * hs] << 16));
            }
        }
    }
    __syncthreads();
    if (l == 0) for (int i = 0; i < 4; i++) { mm[4 * w + i] = rm[i]; al[4 * w + i] = rl[i]; }
    __syncthreads();
    int r0 = mt * 16 + g, cb = (w >> 1) * (vd / 4) + 2 * tq;
    size_t lo = (size_t)t * nh + h0 + r0, hi = lo + 8;
    if (nsp == 1) {
        float il = 1.0f / al[r0], ih = 1.0f / al[r0 + 8];
#pragma unroll
        for (int j = 0; j < 16; j++) if (j < nq) {
            int c = cb + 8 * j;
            out[lo * vd + c] = acc[j][0] * il; out[lo * vd + c + 1] = acc[j][1] * il;
            out[hi * vd + c] = acc[j][2] * ih; out[hi * vd + c + 1] = acc[j][3] * ih;
        }
        return;
    }
    float* plo = part + (lo * nsp + z) * (vd + 2) + 2;
    float* phi = part + (hi * nsp + z) * (vd + 2) + 2;
#pragma unroll
    for (int j = 0; j < 16; j++) if (j < nq) {
        int c = cb + 8 * j;
        plo[c] = acc[j][0]; plo[c + 1] = acc[j][1]; phi[c] = acc[j][2]; phi[c + 1] = acc[j][3];
    }
    if (threadIdx.x < 32) {
        float* o = part + (((size_t)t * nh + h0 + threadIdx.x) * nsp + z) * (vd + 2);
        o[0] = mm[threadIdx.x]; o[1] = al[threadIdx.x];
    }
}

#if STRATA_HIP
// `mla_attn_tc` on the WMMA matrix cores (gfx11/12, the HIP backend): same inputs and outputs, block = (query t, 32
// heads, key split z), 8 waves, a tile of 32 keys in shared memory with rows of hd + 8 halves (48.6 KiB at hd 576, where
// `mla_attn_tc`'s Q tile would not fit a 64 KiB block). Wave w takes heads 16 (w & 1) .. +16 throughout; for S = Q K^T
// it holds its own f16 Q rows in registers for half of hd (w >> 2) and computes the 16 x 16 score tile of keys
// 16 ((w >> 1) & 1) .. +16, and the two halves are added in a fixed order in shared memory. The online softmax is
// `mla_attn_tc`'s (wave w keeps max and sum of heads 4w .. 4w + 3). For O += P V wave w takes the value dims
// (w >> 1) vd / 4 .. +vd / 4, 16 at a time, its results in AMD's layout (rows STRATA_WMMA_ROW). Needs nh % 32 == 0,
// hd % 32 == 0, hd <= 576, vd % 64 == 0, vd <= 512.
extern "C" __global__ void __launch_bounds__(256) mla_attn_wmma(const float* q, const u16* kc, const unsigned* idx, const int* cnt, float* out,
                                                                float* part, int nh, int hd, int vd, int ns, int nsp, const float* qp, int qps, float qsc) {
#if GEMM_WMMA
    extern __shared__ float sm[];
    const float ninf = __int_as_float(0xff800000);
    const int t = blockIdx.x, h0 = blockIdx.y * 32, z = blockIdx.z, w = threadIdx.x >> 5, l = threadIdx.x & 31, l16 = l & 15;
    const int w0 = STRATA_WMMA_K0(l), n = cnt[t], hs = hd + 8, mt = w & 1, nt = (w >> 1) & 1, kh = w >> 2, dq = w >> 1;
    const int nks = hd / 32, nq = vd / 64, half = hd / 2;
    u16* ks = (u16*)sm;                  // [32][hs] keys of the tile
    float* sp = (float*)(ks + 32 * hs);  // [2][32][33] scores, one plane per half of hd
    u16* ps = (u16*)(sp + 2 * 32 * 33);  // [32][40] P in halves
    float* al = (float*)(ps + 32 * 40);  // [32] rescale of the step, at the end the sums
    float* mm = al + 32;                 // [32] the maxima at the end
    strata_hip::strata_hk qa[18];
    {
        size_t th = (size_t)t * nh + h0 + mt * 16 + l16;
#pragma unroll
        for (int s = 0; s < 18; s++) if (s < nks)
#pragma unroll
            for (int e = 0; e < STRATA_WMMA_K; e++) {
                int d = kh * half + 16 * s + w0 + e;
                float v = qp ? (d >= vd ? qp[th * qps + d - vd] : q[th * vd + d]) : q[th * hd + d];
                qa[s][e] = (_Float16)(v * qsc);
            }
    }
    const unsigned* sel = idx ? idx + (size_t)t * ns : nullptr;
    const int per = ((n + nsp - 1) / nsp + 31) & ~31, jb = z * per, je = min(n, jb + per), hw = hd / 8;
    strata_hip::strata_f8 acc[8];
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
        for (int i = 0; i < 8; i++) acc[j][i] = 0.0f;
    float rm[4] = {ninf, ninf, ninf, ninf}, rl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j0 = jb; j0 < je; j0 += 32) {
        __syncthreads();
        for (int i = threadIdx.x; i < 32 * hw; i += 256) {
            int r = i / hw, c = i % hw, j = j0 + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (j < je) v = ((const uint4*)(kc + (size_t)(sel ? sel[j] : j) * hd))[c];
            *(uint4*)(ks + r * hs + 8 * c) = v;
        }
        __syncthreads();
        {
            strata_hip::strata_f8 c;
#pragma unroll
            for (int i = 0; i < 8; i++) c[i] = 0.0f;
            const u16* kb = ks + (nt * 16 + l16) * hs + kh * half + w0;
#pragma unroll
            for (int s = 0; s < 18; s++) if (s < nks) c = strata_hip::strata_wmma(qa[s], strata_hip::strata_ld_wmma(kb + 16 * s), c);
#pragma unroll
            for (int i = 0; i < 8; i++) sp[(kh * 32 + mt * 16 + STRATA_WMMA_ROW(l, i)) * 33 + nt * 16 + l16] = c[i];
        }
        __syncthreads();
        bool ok = j0 + l < je;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int r = 4 * w + i;
            float s = ok ? sp[r * 33 + l] + sp[(32 + r) * 33 + l] : ninf, mx = s;
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
            float mn = fmaxf(rm[i], mx), a = expf(rm[i] - mn), p = ok ? expf(s - mn) : 0.0f, sum = p;
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
            rl[i] = rl[i] * a + sum;
            rm[i] = mn;
            ps[r * 40 + l] = f2h(p);
            if (l == 0) al[r] = a;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float a = al[mt * 16 + STRATA_WMMA_ROW(l, i)];
#pragma unroll
            for (int j = 0; j < 8; j++) if (j < nq) acc[j][i] *= a;
        }
#pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 16) {
            strata_hip::strata_hk pa = strata_hip::strata_ld_wmma(ps + (mt * 16 + l16) * 40 + k0 + w0);
            const u16* vb = ks + (k0 + w0) * hs + dq * (vd / 4) + l16;
#pragma unroll
            for (int j = 0; j < 8; j++) if (j < nq) acc[j] = strata_hip::strata_wmma(pa, strata_hip::strata_ld_wmma_t(vb + 16 * j, hs), acc[j]);
        }
    }
    __syncthreads();
    if (l == 0) for (int i = 0; i < 4; i++) { mm[4 * w + i] = rm[i]; al[4 * w + i] = rl[i]; }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int r = mt * 16 + STRATA_WMMA_ROW(l, i);
        size_t th = (size_t)t * nh + h0 + r;
#pragma unroll
        for (int j = 0; j < 8; j++) if (j < nq) {
            int d = dq * (vd / 4) + 16 * j + l16;
            if (nsp == 1) out[th * vd + d] = acc[j][i] / al[r];
            else part[(th * nsp + z) * (vd + 2) + 2 + d] = acc[j][i];
        }
    }
    if (nsp > 1 && threadIdx.x < 32) {
        float* o = part + (((size_t)t * nh + h0 + threadIdx.x) * nsp + z) * (vd + 2);
        o[0] = mm[threadIdx.x]; o[1] = al[threadIdx.x];
    }
#endif
}
#endif

// Lightning-indexer scores (GigaChat 4): out[t][j] = sum_h max(q[t][h] . k[j], 0) * w[t][h], head dim 128. Block =
// (64 keys, 64 queries), thread = 4 keys x 4 queries. The key tile stays in shared memory as [dim][key]; each head's
// queries come in 4 slices of 32 dims as [dim][query], so a thread reads its 4 keys and its 4 queries as one float4
// each. Every score sums its dims in order with fmaf, then its heads in order: the same arithmetic as one thread a
// score. The queries are the last nt positions of the nk keys; a tile of keys after every query of the block is not
// written (the caller reads each query's scores only up to its own position). Rows of 68 in shared memory keep the
// transposing stores off one bank.
extern "C" __global__ void idx_score(const float* q, const float* w, const float* k, float* out, int nt, int nk, int nh) {
    __shared__ __align__(16) float ks[128 * 68];
    __shared__ __align__(16) float qs[32 * 68];
    int j0 = blockIdx.x * 64, t0 = blockIdx.y * 64, tid = threadIdx.x, kx = (tid & 15) * 4, qy = (tid >> 4) * 4;
    if (j0 > nk - nt + t0 + 63) return;
    for (int i = tid; i < 64 * 128; i += 256) {
        int r = i >> 7, d = i & 127;
        ks[d * 68 + r] = j0 + r < nk ? k[(size_t)(j0 + r) * 128 + d] : 0.0f;
    }
    float s[4][4] = {};
    for (int h = 0; h < nh; h++) {
        float d[4][4] = {};
        for (int c = 0; c < 128; c += 32) {
            __syncthreads();
            for (int i = tid; i < 64 * 32; i += 256) {
                int qt = i >> 5, dd = i & 31;
                qs[dd * 68 + qt] = t0 + qt < nt ? q[((size_t)(t0 + qt) * nh + h) * 128 + c + dd] : 0.0f;
            }
            __syncthreads();
#pragma unroll 8
            for (int i = 0; i < 32; i++) {
                float4 kv = *(const float4*)(ks + (c + i) * 68 + kx);
                float4 qv = *(const float4*)(qs + i * 68 + qy);
                float kk[4] = {kv.x, kv.y, kv.z, kv.w}, qq[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
                for (int a = 0; a < 4; a++)
#pragma unroll
                    for (int b = 0; b < 4; b++) d[a][b] = fmaf(qq[a], kk[b], d[a][b]);
            }
        }
#pragma unroll
        for (int a = 0; a < 4; a++) {
            float wv = t0 + qy + a < nt ? w[(size_t)(t0 + qy + a) * nh + h] : 0.0f;
#pragma unroll
            for (int b = 0; b < 4; b++) s[a][b] = fmaf(fmaxf(d[a][b], 0.0f), wv, s[a][b]);
        }
    }
    for (int a = 0; a < 4; a++) if (t0 + qy + a < nt)
        for (int b = 0; b < 4; b++) if (j0 + kx + b < nk) out[(size_t)(t0 + qy + a) * nk + j0 + kx + b] = s[a][b];
}

#if STRATA_HIP
// `idx_score` on the WMMA matrix cores (gfx11/12, the HIP backend): block = (64 keys, 64 queries), 8 waves. The key
// tile and one head's queries sit in shared memory as f16 rows of 136 halves, the head weights of the 64 queries as f32.
// Per head, wave w computes the 16 x 16 score tiles of queries 16 (w >> 1) .. +16 and keys 32 (w & 1) .. +32 over the
// 128 dims (f16 products, f32 sums) and adds max(score, 0) * weight to its sums, heads in order. The products are
// rounded to f16 where `idx_score` multiplies in f32, so near-equal scores can change order. Needs nh <= 64.
extern "C" __global__ void __launch_bounds__(256) idx_score_wmma(const float* q, const float* w, const float* k, float* out, int nt, int nk, int nh) {
#if GEMM_WMMA
    __shared__ __align__(16) u16 ks[64 * 136];
    __shared__ __align__(16) u16 qs[64 * 136];
    __shared__ float ws[64 * 64];
    const int j0 = blockIdx.x * 64, t0 = blockIdx.y * 64, tid = threadIdx.x, wv = tid >> 5, l = tid & 31, l16 = l & 15;
    const int w0 = STRATA_WMMA_K0(l), qt = wv >> 1, kt0 = 2 * (wv & 1);
    if (j0 > nk - nt + t0 + 63) return;
    for (int i = tid; i < 64 * 32; i += 256) {
        int r = i >> 5, c = (i & 31) * 4;
        float4 v = j0 + r < nk ? *(const float4*)(k + (size_t)(j0 + r) * 128 + c) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *(u32*)(ks + r * 136 + c) = f2h(v.x) | (u32)f2h(v.y) << 16;
        *(u32*)(ks + r * 136 + c + 2) = f2h(v.z) | (u32)f2h(v.w) << 16;
    }
    for (int i = tid; i < 64 * nh; i += 256) {
        int r = i / nh, h = i % nh;
        ws[r * 64 + h] = t0 + r < nt ? w[(size_t)(t0 + r) * nh + h] : 0.0f;
    }
    strata_hip::strata_f8 sum[2];
#pragma unroll
    for (int b = 0; b < 2; b++)
#pragma unroll
        for (int i = 0; i < 8; i++) sum[b][i] = 0.0f;
    for (int h = 0; h < nh; h++) {
        __syncthreads();
        for (int i = tid; i < 64 * 32; i += 256) {
            int r = i >> 5, c = (i & 31) * 4;
            float4 v = t0 + r < nt ? *(const float4*)(q + ((size_t)(t0 + r) * nh + h) * 128 + c) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *(u32*)(qs + r * 136 + c) = f2h(v.x) | (u32)f2h(v.y) << 16;
            *(u32*)(qs + r * 136 + c + 2) = f2h(v.z) | (u32)f2h(v.w) << 16;
        }
        __syncthreads();
        strata_hip::strata_hk qa[8];
#pragma unroll
        for (int s = 0; s < 8; s++) qa[s] = strata_hip::strata_ld_wmma(qs + (qt * 16 + l16) * 136 + 16 * s + w0);
#pragma unroll
        for (int b = 0; b < 2; b++) {
            strata_hip::strata_f8 c;
#pragma unroll
            for (int i = 0; i < 8; i++) c[i] = 0.0f;
            const u16* kr = ks + ((kt0 + b) * 16 + l16) * 136 + w0;
#pragma unroll
            for (int s = 0; s < 8; s++) c = strata_hip::strata_wmma(qa[s], strata_hip::strata_ld_wmma(kr + 16 * s), c);
#pragma unroll
            for (int i = 0; i < 8; i++) sum[b][i] = fmaf(fmaxf(c[i], 0.0f), ws[(qt * 16 + STRATA_WMMA_ROW(l, i)) * 64 + h], sum[b][i]);
        }
    }
#pragma unroll
    for (int b = 0; b < 2; b++) {
        int j = j0 + (kt0 + b) * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int t = t0 + qt * 16 + STRATA_WMMA_ROW(l, i);
            if (t < nt && j < nk) out[(size_t)t * nk + j] = sum[b][i];
        }
    }
#endif
}
#endif

// `idx_score` for a few queries (decode): block = (32 keys, one query), warp w takes heads w*nh/8.. of the 32 keys
// (lane = key), up to 8 heads at once for ILP, then lane 0..31 sums its key's heads in order. Same fmaf order per key
// as `idx_score`, so the scores are bit-identical. nh a multiple of 8, at most 64.
extern "C" __global__ void idx_score_dec(const float* __restrict__ q, const float* __restrict__ w, const float* __restrict__ k, float* out, int nk, int nh) {
    __shared__ float ks[32 * 129];
    __shared__ float ds[64 * 32];
    int j0 = blockIdx.x * 32, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, hpw = nh >> 3, h0 = (tid >> 5) * hpw;
    for (int i = tid; i < 32 * 128; i += 256) {
        int r = i >> 7, d = i & 127;
        ks[r * 129 + d] = j0 + r < nk ? k[(size_t)(j0 + r) * 128 + d] : 0.0f;
    }
    __syncthreads();
    const float* qt = q + ((size_t)t * nh + h0) * 128;
    const float* kr = ks + lane * 129;
    float d[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 128; i++) {
        float kv = kr[i];
#pragma unroll
        for (int hh = 0; hh < 8; hh++) if (hh < hpw) d[hh] = fmaf(qt[hh * 128 + i], kv, d[hh]);
    }
#pragma unroll
    for (int hh = 0; hh < 8; hh++) if (hh < hpw) ds[(h0 + hh) * 32 + lane] = d[hh];
    __syncthreads();
    if (tid < 32 && j0 + tid < nk) {
        float s = 0.0f;
        for (int h = 0; h < nh; h++) s = fmaf(fmaxf(ds[h * 32 + tid], 0.0f), w[(size_t)t * nh + h], s);
        out[(size_t)t * nk + j0 + tid] = s;
    }
}

#if STRATA_HIP
// The query rows of `mla_attn` built from the inputs `mla_attn_tc` takes (the HIP backend, which has no
// `mla_attn_tc`): out f32 [nth][hd] = q scaled by qsc, with qp the dims from vd on taken from qp (rows qps apart, one a
// (query, head)) and q holding only the first vd dims (rows vd apart). One thread a value.
extern "C" __global__ void mla_qpack(const float* q, const float* qp, int qps, float qsc, float* out, int nth, int hd, int vd) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)nth * hd) return;
    size_t th = i / hd;
    int d = (int)(i % hd);
    out[i] = (qp ? (d >= vd ? qp[th * qps + d - vd] : q[th * vd + d]) : q[i]) * qsc;
}
#endif

// The key splits of `mla_attn` merged: block = one (query, head), thread = one value of vd.
extern "C" __global__ void mla_combine(const float* part, float* out, int vd, int nsp) {
    size_t th = blockIdx.x;
    const float* p = part + th * nsp * (vd + 2);
    float mx = __int_as_float(0xff800000);
    for (int z = 0; z < nsp; z++) if (p[z * (vd + 2) + 1] > 0.0f) mx = fmaxf(mx, p[z * (vd + 2)]);
    for (int v = threadIdx.x; v < vd; v += blockDim.x) {
        float l = 0.0f, s = 0.0f;
        for (int z = 0; z < nsp; z++) {
            const float* q = p + z * (vd + 2);
            if (q[1] <= 0.0f) continue;
            float e = expf(q[0] - mx);
            l += e * q[1];
            s += e * q[2 + v];
        }
        out[th * vd + v] = s / l;
    }
}

// Attention of each query over its own list of keys (Kolibri sparse layers). Block = (query t, K/V head g); the
// `per` = nh / nkv query heads of g are one warp each, so a tile of 32 keys is read once for all of them.
// q: f32 [t][head][hd]; kc, vc: f16 rows [(pos * nkv + g) * hd]; idx: ns key positions per query, the first cnt[t]
// valid. Online softmax: each head keeps its running maximum m, sum l and weighted V sum (hd / 32 values a thread).
// A key row of the tile takes hd + 1 floats, so the 32 lanes that read one dimension of 32 keys hit 32 banks.
// Shared memory: (per + 64) * hd + per * 32 + 32 floats.
extern "C" __global__ void attn_sel(const float* q, const u16* kc, const u16* vc, const unsigned* idx, const int* cnt,
                                    float* out, int nh, int nkv, int hd, int ns, float scale) {
    extern __shared__ float sm[];
    int t = blockIdx.x, g = blockIdx.y, per = nh / nkv;
    int tid = threadIdx.x, h = tid >> 5, c = tid & 31, nthr = per * 32, n = cnt[t], nd = hd / 32;
    float* qs = sm;
    float* kt = qs + per * hd;
    float* vt = kt + 32 * (hd + 1);
    float* ps = vt + 32 * hd;
    const float* qg = q + ((size_t)t * nh + (size_t)g * per) * hd;
    for (int i = tid; i < per * hd; i += nthr) qs[i] = qg[i];
    const unsigned* sel = idx + (size_t)t * ns;
    float acc[8];
    for (int i = 0; i < 8; i++) acc[i] = 0.0f;
    float m = __int_as_float(0xff800000), l = 0.0f;
    for (int j0 = 0; j0 < n; j0 += 32) {
        __syncthreads();
        for (int i = tid; i < 32 * hd; i += nthr) {
            int j = j0 + i / hd;
            if (j < n) {
                size_t row = ((size_t)sel[j] * nkv + g) * hd + i % hd;
                kt[i + i / hd] = h2f(kc[row]);
                vt[i] = h2f(vc[row]);
            } else {
                kt[i + i / hd] = 0.0f;
                vt[i] = 0.0f;
            }
        }
        __syncthreads();
        float s = __int_as_float(0xff800000);
        if (j0 + c < n) {
            const float* qh = qs + h * hd;
            const float* kr = kt + c * (hd + 1);
            float d = 0.0f;
            for (int i = 0; i < hd; i++) d = fmaf(qh[i], kr[i], d);
            s = d * scale;
        }
        float mx = s;
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        float mn = fmaxf(m, mx);
        float a = expf(m - mn);
        float p = expf(s - mn);
        float sum = p;
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
        l = l * a + sum;
        m = mn;
        ps[tid] = p;
        __syncwarp();
        const float* ph = ps + h * 32;
        for (int r = 0; r < nd; r++) {
            float v = 0.0f;
            for (int k = 0; k < 32; k++) v = fmaf(ph[k], vt[k * hd + c + 32 * r], v);
            acc[r] = acc[r] * a + v;
        }
    }
    float* o = out + ((size_t)t * nh + (size_t)g * per + h) * hd;
    for (int r = 0; r < nd; r++) o[c + 32 * r] = l > 0.0f ? acc[r] / l : 0.0f;  // no key: zeros
}

#if STRATA_HIP
// n words between pinned host memory and VRAM, for a transfer that must not wait on the copy engine: every
// hipMemcpyAsync over 16 KB queues there behind the copies of all other streams.
extern "C" __global__ void copy_words(const unsigned* a, unsigned* o, unsigned n) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 4 <= n) { *(uint4*)(o + i) = *(const uint4*)(a + i); return; }
    for (; i < n; i++) o[i] = a[i];
}

// attn_sel for a 64 KB shared memory: only the tile of 32 K rows is staged (hd + 1 floats a row, per * 32 + 32 floats of
// softmax weights); a query head reads its q (one wave per head, so the address is uniform) and the tile's V rows from
// memory. 4 * (32 * (hd + 1) + per * 32 + 32) bytes: 37 KB at 32 heads of 256. A query without keys writes zeros.
extern "C" __global__ void attn_sel_hip(const float* q, const u16* kc, const u16* vc, const unsigned* idx, const int* cnt,
                                        float* out, int nh, int nkv, int hd, int ns, float scale) {
    extern __shared__ float sm[];
    int t = blockIdx.x, g = blockIdx.y, per = nh / nkv;
    int tid = threadIdx.x, h = tid >> 5, c = tid & 31, nthr = per * 32, n = cnt[t], nd = hd / 32;
    float* kt = sm;
    float* ps = kt + 32 * (hd + 1);
    const float* qh = q + ((size_t)t * nh + (size_t)g * per + h) * hd;
    const unsigned* sel = idx + (size_t)t * ns;
    float acc[8];
    for (int i = 0; i < 8; i++) acc[i] = 0.0f;
    float m = __int_as_float(0xff800000), l = 0.0f;
    for (int j0 = 0; j0 < n; j0 += 32) {
        __syncthreads();
        for (int i = tid; i < 32 * hd; i += nthr) {
            int j = j0 + i / hd;
            kt[i + i / hd] = j < n ? h2f(kc[((size_t)sel[j] * nkv + g) * hd + i % hd]) : 0.0f;
        }
        __syncthreads();
        float s = __int_as_float(0xff800000);
        if (j0 + c < n) {
            const float* kr = kt + c * (hd + 1);
            float d = 0.0f;
            for (int i = 0; i < hd; i++) d = fmaf(qh[i], kr[i], d);
            s = d * scale;
        }
        float mx = s;
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        float mn = fmaxf(m, mx);
        float a = expf(m - mn);
        float p = expf(s - mn);
        float sum = p;
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
        l = l * a + sum;
        m = mn;
        ps[tid] = p;
        __syncwarp();
        const float* ph = ps + h * 32;
        for (int r = 0; r < nd; r++) {
            float v = 0.0f;
            for (int k = 0; k < 32; k++) {
                int j = j0 + k;
                if (j < n) v = fmaf(ph[k], h2f(vc[((size_t)sel[j] * nkv + g) * hd + c + 32 * r]), v);
            }
            acc[r] = acc[r] * a + v;
        }
        __syncwarp();
    }
    float* o = out + ((size_t)t * nh + (size_t)g * per + h) * hd;
    for (int r = 0; r < nd; r++) o[c + 32 * r] = l > 0.0f ? acc[r] / l : 0.0f;
}

// Indexer key selection (`nemo_select` on HIP, after its scores): block = row r of 1024 threads, the query at
// position base + r, which sees keys 0 ..= base + r. With at most `top` of them all are kept; else the `top` highest
// scores in f32::total_cmp order, ties to the lower position. The kept positions go ascending to idx[r * top ..]; the
// scores become their order-preserving keys in place (`idx_key`). A radix select over digits of 11, 11 and 10 bits of the
// key finds the cutoff key T and how many of the keys equal to T are kept (the first ones by position); a pass in
// position order then compacts. A thread takes 4 keys at a time, so a round covers 4096: one query over a long context
// is this one block, and its time is the rounds' memory latency and barriers.
__device__ __forceinline__ unsigned idx_key(float x) {
    unsigned u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ int block_scan(int v, int* tot);
// The keys j .. j + 3 of a row of n; those past its end are 0, the lowest key, at positions after all others, so the
// top keys of a longer row never include them.
__device__ __forceinline__ void idx_load4(const unsigned* s, unsigned j, unsigned n, unsigned* u) {
    if (j + 4 <= n) { u[0] = s[j]; u[1] = s[j + 1]; u[2] = s[j + 2]; u[3] = s[j + 3]; }
    else for (unsigned i = 0; i < 4; i++) u[i] = j + i < n ? s[j + i] : 0u;
}
extern "C" __global__ void __launch_bounds__(1024) idx_select(unsigned* score, unsigned* idx, unsigned base, unsigned sst, unsigned top) {
    __shared__ unsigned hist[2048];
    __shared__ unsigned sh_digit;
    __shared__ int sh_k;
    const unsigned r = blockIdx.x, tid = threadIdx.x, nthr = blockDim.x;
    const unsigned n = base + r + 1;
    unsigned* s = score + (size_t)r * sst;
    unsigned* out = idx + (size_t)r * top;
    if (n <= top) {
        for (unsigned j = tid; j < n; j += nthr) out[j] = j;
        return;
    }
    unsigned prefix = 0, u[4];
    int k = (int)top, tot;
    for (int pass = 0; pass < 3; pass++) {
        const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const unsigned digit = pass == 2 ? 1023u : 2047u, mask = pass == 0 ? 0u : pass == 1 ? ~0u << 21 : ~0u << 10;
        for (unsigned i = tid; i < 2048; i += nthr) hist[i] = 0;
        __syncthreads();
        for (unsigned j = 4 * tid; j < n; j += 4 * nthr) {
            idx_load4(s, j, n, u);
#pragma unroll
            for (unsigned i = 0; i < 4; i++) {
                if (j + i >= n) break;
                if (pass == 0) { u[i] = idx_key(__uint_as_float(u[i])); s[j + i] = u[i]; }
                if ((u[i] & mask) == prefix) atomicAdd(&hist[(u[i] >> shift) & digit], 1u);
            }
        }
        __syncthreads();
        // The highest bin whose count, with the bins above it, reaches k: two bins a thread, from the top.
        const int b = 2047 - 2 * (int)tid, hi = (int)hist[b], lo = (int)hist[b - 1], e = block_scan(hi + lo, &tot);
        if (e < k && e + hi + lo >= k) {  // true for one thread
            const bool first = e + hi >= k;
            sh_digit = (unsigned)(first ? b : b - 1);
            sh_k = k - (first ? e : e + hi);
        }
        __syncthreads();
        prefix |= sh_digit << shift;
        k = sh_k;
        __syncthreads();
    }
    // prefix is the cutoff key; the first k of the keys equal to it are kept. A key's place is the kept keys before it:
    // those above the cutoff, counted in the low half of the scan, and the equal ones, in the high half, up to k.
    int run_gt = 0, run_eq = 0;
    for (unsigned j0 = 0; j0 < n; j0 += 4 * nthr) {
        const unsigned j = j0 + 4 * tid;
        int c = 0;
        u[0] = u[1] = u[2] = u[3] = 0u;
        if (j < n) idx_load4(s, j, n, u);
#pragma unroll
        for (unsigned i = 0; i < 4; i++) c += (u[i] > prefix ? 1 : 0) + (j + i < n && u[i] == prefix ? 1 << 16 : 0);
        const int ex = block_scan(c, &tot);
        int gt = run_gt + (ex & 0xffff), eq = run_eq + (ex >> 16);
#pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            if (u[i] > prefix) { out[gt + min(eq, k)] = j + i; gt++; }
            else if (j + i < n && u[i] == prefix) { if (eq < k) out[gt + eq] = j + i; eq++; }
        }
        run_gt += tot & 0xffff;
        run_eq += tot >> 16;
    }
}
#endif

// Vision encoder layer norm with bias: block = row of n (256 threads), out = (x - mean) / sqrt(var + eps) * w + b.
extern "C" __global__ void vit_norm(const float* x, float* out, const float* w, const float* b, int n, float eps) {
    const float* xr = x + (size_t)blockIdx.x * n;
    float* o = out + (size_t)blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) s += xr[i];
    const float mean = block_sum(s) / (float)n;
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) { float d = xr[i] - mean; v += d * d; }
    const float inv = 1.0f / sqrtf(block_sum(v) / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += 256) o[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

// y[r][c] = act(y[r][c] + bias[c]) for rows blockIdx.y, rows `stride` floats apart. act: 0 none, 1 GELU (tanh),
// 2 GELU (erf, Abramowitz-Stegun 7.1.26 as the CPU encoder), 3 quick GELU, 4 SiLU.
extern "C" __global__ void vit_bias(float* y, int stride, const float* bias, int cols, int act) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= cols) return;
    float* p = y + (size_t)blockIdx.y * stride + c;
    float x = *p + bias[c];
    if (act == 1) x = 0.5f * x * (1.0f + tanhf(0.79788456f * x * (1.0f + 0.044715f * x * x)));
    else if (act == 2) {
        const float z = x * 0.70710678f, t = 1.0f / (1.0f + 0.3275911f * fabsf(z));
        const float e = 1.0f - (((((1.0614054f * t - 1.4531521f) * t) + 1.4214138f) * t - 0.28449672f) * t + 0.2548296f) * t * expf(-z * z);
        x = 0.5f * x * (1.0f + (z >= 0.0f ? e : -e));
    } else if (act == 3) x = x / (1.0f + expf(-1.702f * x));
    else if (act == 4) x = silu(x);
    *p = x;
}

// Qwen3-VL vision RoPE (ops::rope_vision) of the nh heads of token blockIdx.x, x [n][nh][hd]. The tokens are in 2x2
// merge-block order: token t is patch (w2 m + dx, h2 m + dy) of a grid `mx` blocks wide. Pairs (i, i + hd/2); the first
// hd/4 turn by the row, the rest by the column, each section with its own exponent.
extern "C" __global__ void vit_rope(float* x, int nh, int hd, int m, int mx, float base) {
    const int t = blockIdx.x, half = hd / 2, sec = half / 2;
    const int dx = t % m, dy = (t / m) % m, blk = t / (m * m);
    const int px = (blk % mx) * m + dx, py = (blk / mx) * m + dy;
    const float ts = powf(base, -2.0f / (float)half);
    float* xr = x + (size_t)t * nh * hd;
    for (int j = threadIdx.x; j < nh * half; j += blockDim.x) {
        const int h = j / half, i = j % half;
        const int pos = i < sec ? py : px, loc = i < sec ? i : i - sec;
        float sn, cs;
        sincosf((float)pos * powf(ts, (float)loc), &sn, &cs);
        float* r = xr + h * hd;
        const float a = r[i], b = r[i + half];
        r[i] = a * cs - b * sn;
        r[i + half] = a * sn + b * cs;
    }
}

// Two floats as f16 at `out`; with `rest` also what that leaves of them, times 2048, as f16 there.
__device__ __forceinline__ void put_f16(float a, float b, u32* out, u32* rest) {
    const u16 ha = f2h(a), hb = f2h(b);
    *out = (u32)ha | (u32)hb << 16;
    if (rest) *rest = h2pack((a - h2f(ha)) * 2048.0f, (b - h2f(hb)) * 2048.0f);
}

// The heads of row t = blockIdx.x with their neighbouring pairs (2i, 2i + 1) turned by the angles of that row, as f16:
// x rows of [nh][hd] floats xs apart, tab [n][hd / 2][cos, sin], out [n][nh][hd].
extern "C" __global__ void vit_rope_tab(const float* x, int xs, const float* tab, u32* out, int nh, int hd) {
    const int t = blockIdx.x, ld = nh * hd;
    const float *xr = x + (size_t)t * xs, *tr = tab + (size_t)t * hd;
    u32* o = out + (size_t)t * ld / 2;
    for (int j = 2 * threadIdx.x; j < ld; j += 2 * blockDim.x) {
        const float a = xr[j], b = xr[j + 1], cs = tr[j % hd], sn = tr[j % hd + 1];
        put_f16(a * cs - b * sn, a * sn + b * cs, o + j / 2, nullptr);
    }
}

// 2n floats as f16; with `rest` also what the rounding leaves, times 2048.
extern "C" __global__ void to_f16(const float* x, u32* out, u32* rest, int n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t)n) put_f16(x[2 * i], x[2 * i + 1], out + i, rest ? rest + i : nullptr);
}

// For row blockIdx.y of 2n floats, a gate and its input: out = silu(x[0, n)) * x[n, 2n) * s as f16; with `rest` as to_f16.
extern "C" __global__ void swiglu_f16(const float* x, u32* out, u32* rest, int n, float s) {
    const int i = blockIdx.x * 512 + 2 * threadIdx.x;
    if (i >= n) return;
    const float* g = x + (size_t)blockIdx.y * 2 * n + i;
    const size_t at = ((size_t)blockIdx.y * n + i) / 2;
    put_f16(silu(g[0]) * g[n] * s, silu(g[1]) * g[n + 1] * s, out + at, rest ? rest + at : nullptr);
}

// Vision encoder attention: each of the n query rows sees all n keys, no mask. q, k, v and out are f32 [n][nh][hd],
// A block takes 32 query rows of head blockIdx.y (8 a warp) and walks the keys 32 at a time through shared memory,
// one key a lane, with an online softmax. The 8 rows of a warp share each K and V load; the probabilities go through
// shared memory, and each lane keeps its own part of the softmax sum until the end. A key row takes hd + 1 floats so
// the 32 lanes, each on its own key, hit 32 banks; the V rows take the K rows' place, so a head of 128 fits the 48 KiB of
// a block. Shared memory: (32 * hd + 32 * (hd + 1) + 1024) floats.
extern "C" __global__ void vit_attn(const float* q, const float* k, const float* v, float* out, int n, int nh, int hd, float scale) {
    extern __shared__ float sm[];
    float* qs = sm;
    float* ks = qs + 32 * hd;
    const int h = blockIdx.y, q0 = blockIdx.x * 32, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    float* ps = ks + 32 * (hd + 1) + w * 256;
    const float* qw = qs + w * 8 * hd;
    const size_t ld = (size_t)nh * hd;
    for (int i = threadIdx.x; i < 32 * hd; i += blockDim.x) {
        const int r = i / hd, d = i - r * hd;
        qs[i] = q0 + r < n ? q[(q0 + r) * ld + h * hd + d] * scale : 0.f;
    }
    float m[8], l[8], o[8][4];
#pragma unroll
    for (int r = 0; r < 8; r++) {
        m[r] = __int_as_float(0xff800000); l[r] = 0.f;
#pragma unroll
        for (int c = 0; c < 4; c++) o[r][c] = 0.f;
    }
    for (int k0 = 0; k0 < n; k0 += 32) {
        __syncthreads();
        for (int i = threadIdx.x; i < 32 * hd; i += blockDim.x) {
            const int r = i / hd, d = i - r * hd;
            ks[r * (hd + 1) + d] = k0 + r < n ? k[(k0 + r) * ld + h * hd + d] : 0.f;
        }
        __syncthreads();
        const bool valid = k0 + lane < n;
        const float* kr = ks + lane * (hd + 1);
        float s[8];
#pragma unroll
        for (int r = 0; r < 8; r++) s[r] = 0.f;
        for (int d = 0; d < hd; d++) {
            const float kd = kr[d];
#pragma unroll
            for (int r = 0; r < 8; r++) s[r] += qw[r * hd + d] * kd;
        }
#pragma unroll
        for (int r = 0; r < 8; r++) {
            // The first tile always holds key 0, so mn is finite from then on and corr is 0 on the first tile.
            const float mn = fmaxf(m[r], warp_max(valid ? s[r] : __int_as_float(0xff800000)));
            const float p = valid ? __expf(s[r] - mn) : 0.f;
            const float corr = __expf(m[r] - mn);
            l[r] = l[r] * corr + p;
            m[r] = mn;
#pragma unroll
            for (int c = 0; c < 4; c++) o[r][c] *= corr;
            ps[r * 32 + lane] = p;
        }
        __syncthreads();
        for (int i = threadIdx.x; i < 32 * hd; i += blockDim.x) {
            const int r = i / hd, d = i - r * hd;
            ks[r * (hd + 1) + d] = k0 + r < n ? v[(k0 + r) * ld + h * hd + d] : 0.f;
        }
        __syncthreads();
        for (int j = 0; j < 32; j++) {
            const float* vr = ks + j * (hd + 1);
#pragma unroll
            for (int c = 0; c < 4; c++) {
                if (lane + 32 * c >= hd) continue;
                const float vv = vr[lane + 32 * c];
#pragma unroll
                for (int r = 0; r < 8; r++) o[r][c] += ps[r * 32 + j] * vv;
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int r = 0; r < 8; r++) {
        const int t = q0 + w * 8 + r;
        const float lt = warp_sum(l[r]);
        if (t >= n) continue;
#pragma unroll
        for (int c = 0; c < 4; c++) if (lane + 32 * c < hd) out[t * ld + h * hd + lane + 32 * c] = o[r][c] / lt;
    }
}

// vit_attn on the tensor cores (sm_80+): flash attention over f16 copies of q, k and v, f32 softmax and output.
// A block takes 64 query rows of head blockIdx.y (16 a warp) and walks the keys 32 at a time, as attn_prefill_t's
// mma16816 path but without a mask (only the keys past n) and with the head padded to HP (a multiple of 16) by zero
// columns. hd % 4 == 0 (float4 loads). Other GPUs, and HIP, run the scalar vit_attn (the launcher picks).
template <int HP>
__device__ __forceinline__ void vit_attn_tc_t(const float* q, const float* k, const float* v, float* out, int n, int nh, int hd, float scale) {
#if !STRATA_HIP && __CUDA_ARCH__ >= 800
    constexpr int BQ = 64, BK = 32, PQ = HP + 8;
    __shared__ __align__(16) u16 qs[BQ * PQ], ks[BK * PQ], vs[BK * PQ];
    const int h = blockIdx.y, q0 = blockIdx.x * BQ, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3, lr = (lane & 7) + ((lane >> 3) & 1) * 8, lc = (lane >> 4) * 8;
    const size_t ld = (size_t)nh * hd;
    const int c4 = hd >> 2;  // float4 chunks a row
    // The pad columns hd .. HP are never written by the tile loads: zero them once.
    for (int i = tid; i < (BQ + 2 * BK) * (HP - hd); i += blockDim.x) {
        const int r = i / (HP - hd), d = hd + i % (HP - hd);
        if (r < BQ) qs[r * PQ + d] = 0;
        else if (r < BQ + BK) ks[(r - BQ) * PQ + d] = 0;
        else vs[(r - BQ - BK) * PQ + d] = 0;
    }
    auto tile = [&](u16* dst, const float* src, int r0, int rows, float mul) {
        for (int i = tid; i < rows * c4; i += blockDim.x) {
            const int r = i / c4, d = (i - r * c4) * 4;
            float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r0 + r < n) x = *(const float4*)(src + (size_t)(r0 + r) * ld + h * hd + d);
            u32* p = (u32*)(dst + r * PQ + d);
            p[0] = h2pack(x.x * mul, x.y * mul);
            p[1] = h2pack(x.z * mul, x.w * mul);
        }
    };
    tile(qs, q, q0, BQ, scale);
    __syncthreads();
    u32 a[HP / 16][4];
#pragma unroll
    for (int kk = 0; kk < HP / 16; kk++) ldsm4<PQ, true>(a[kk], qs + (warp * 16 + lr) * PQ + kk * 16 + lc);
    float o[HP / 8][4], m[2] = {__int_as_float(0xff800000), __int_as_float(0xff800000)}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int d = 0; d < HP / 8; d++) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    for (int k0 = 0; k0 < n; k0 += BK) {
        __syncthreads();
        tile(ks, k, k0, BK, 1.f);
        tile(vs, v, k0, BK, 1.f);
        __syncthreads();
        float s[BK / 8][4];
#pragma unroll
        for (int nt = 0; nt < BK / 8; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < HP / 16; kk++)
#pragma unroll
            for (int nt = 0; nt < BK / 8; nt += 2) {
                u32 b[4];  // keys nt*8 / dims kk, keys nt*8 / dims kk+8, keys nt*8+8 / dims kk, keys nt*8+8 / dims kk+8
                ldsm4<PQ, false>(b, ks + (nt * 8 + (lane & 7) + (lane >> 4) * 8) * PQ + kk * 16 + ((lane >> 3) & 1) * 8);
                mma16816(s[nt], a[kk][0], a[kk][1], a[kk][2], a[kk][3], b[0], b[1]);
                mma16816(s[nt + 1], a[kk][0], a[kk][1], a[kk][2], a[kk][3], b[2], b[3]);
            }
        float mx[2] = {m[0], m[1]};
#pragma unroll
        for (int nt = 0; nt < BK / 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                if (k0 + nt * 8 + 2 * t4 + (e & 1) >= n) s[nt][e] = __int_as_float(0xff800000);
                mx[e >> 1] = fmaxf(mx[e >> 1], s[nt][e]);
            }
        float c[2];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            // Key k0 < n is in every tile, so mx is finite; c is 0 on the first tile (m = -inf).
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 2));
            c[r] = __expf(m[r] - mx[r]);
            m[r] = mx[r];
            l[r] *= c[r];
        }
#pragma unroll
        for (int nt = 0; nt < BK / 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) { const float p = __expf(s[nt][e] - mx[e >> 1]); s[nt][e] = p; l[e >> 1] += p; }
#pragma unroll
        for (int d = 0; d < HP / 8; d++) { o[d][0] *= c[0]; o[d][1] *= c[0]; o[d][2] *= c[1]; o[d][3] *= c[1]; }
#pragma unroll
        for (int kb = 0; kb < BK / 16; kb++) {
            const u32 a0 = h2pack(s[2 * kb][0], s[2 * kb][1]), a1 = h2pack(s[2 * kb][2], s[2 * kb][3]);
            const u32 a2 = h2pack(s[2 * kb + 1][0], s[2 * kb + 1][1]), a3 = h2pack(s[2 * kb + 1][2], s[2 * kb + 1][3]);
#pragma unroll
            for (int d = 0; d < HP / 8; d += 2) {
                u32 b[4];  // transposed: keys kb*16 / dims d*8, keys +8 / dims d*8, keys / dims d*8+8, keys +8 / dims d*8+8
                ldsm4t<PQ, true>(b, vs + (kb * 16 + lr) * PQ + d * 8 + lc);
                mma16816(o[d], a0, a1, a2, a3, b[0], b[1]);
                mma16816(o[d + 1], a0, a1, a2, a3, b[2], b[3]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        l[r] += __shfl_xor_sync(0xffffffff, l[r], 1);
        l[r] += __shfl_xor_sync(0xffffffff, l[r], 2);
        const int t = q0 + warp * 16 + g + 8 * r;
        if (t >= n) continue;
        float* orow = out + (size_t)t * ld + h * hd;
#pragma unroll
        for (int d = 0; d < HP / 8; d++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int col = d * 8 + 2 * t4 + e;
                if (col < hd) orow[col] = o[d][2 * r + e] / l[r];
            }
    }
#endif
}
extern "C" __global__ void __launch_bounds__(128) vit_attn_tc_80(const float* q, const float* k, const float* v, float* out, int n, int nh, int hd, float scale) {
    vit_attn_tc_t<80>(q, k, v, out, n, nh, hd, scale);
}
extern "C" __global__ void __launch_bounds__(128) vit_attn_tc_128(const float* q, const float* k, const float* v, float* out, int n, int nh, int hd, float scale) {
    vit_attn_tc_t<128>(q, k, v, out, n, nh, hd, scale);
}

// Inkling 2 decode, after ink_route: the expert pool lookup of the k routed experts (slots[j] = table[ids[j]], -1 =
// on the CPU; wh[j] = wts[j] on a hit, else 0), the routing copied to the host-mapped mailbox `mb` (cpu_worker's
// layout for one token), and the request flag raised with the activation `h` when an expert missed, else only the
// skip flag. One block; step[1] is the CPU worker's sequence number.
extern "C" __global__ void ink_slots(const int* ids, const float* wts, const int* table, int* slots, float* wh,
                                     const float* h, unsigned int* mb, int nh, int h_off, const int* step, int k) {
    __shared__ int miss;
    unsigned int seq = step[1];
    if (threadIdx.x == 0) miss = 0;
    __syncthreads();
    if (threadIdx.x < k) {
        int j = threadIdx.x, id = ids[j], s = table[id];
        float w = wts[j];
        slots[j] = s; wh[j] = s >= 0 ? w : 0.0f;
        mb[32 + j] = id; mb[32 + k + j] = __float_as_uint(w); mb[32 + 2 * k + j] = s;
        if (s < 0) miss = 1;
    }
    __syncthreads();
    if (threadIdx.x == 0) mb[1] = 1;
    if (!miss) { if (threadIdx.x == 0) ((volatile unsigned int*)mb)[2] = seq; return; }
    for (int i = threadIdx.x; i < nh; i += blockDim.x) mb[h_off + i] = __float_as_uint(h[i]);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned int*)mb = seq;
}

// ink_ffn_sum of the pool's experts (wh, 0 for an expert on the CPU) plus, when one missed, the CPU worker's sum at
// word y_off of the mailbox, once its done flag is step[1].
extern "C" __global__ void ink_ffn_sum_mb(float* acc, const float* d, const float* wh, int k, int n, const unsigned int* mb,
                                          int y_off, const int* step, const int* slots) {
    unsigned int seq = step[1];
    __shared__ int miss;
    if (threadIdx.x == 0) {
        int m = 0;
        for (int j = 0; j < k; j++) m |= slots[j] < 0;
        if (m) {
            unsigned int spins = 0;
            while (((volatile const unsigned int*)mb)[16] != seq) {
                strata_nanosleep(100);
                if (++spins == (1u << 27)) __trap();  // ~15 s: CPU worker gone
            }
            __threadfence_system();
        }
        miss = m;
    }
    __syncthreads();
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    float o = miss ? __uint_as_float(((volatile const unsigned int*)mb)[y_off + c]) : 0.f;
    for (int e = 0; e < k; e++) if (wh[e] != 0.f) o += wh[e] * d[(size_t)e * n + c];
    acc[c] = o;
}

__device__ __forceinline__ unsigned ink_f2key(float x) {
    unsigned u = __float_as_uint(x == 0.0f ? 0.0f : x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

extern "C" __global__ void ink_route(const float* logits, const float* bias, int* ids, float* wts,
                                     const float* gu_sc, const float* dn_sc, float* gsc_out,
                                     int n, int k, float exp_scale) {
    int row = blockIdx.x, lane = threadIdx.x & 31;
    const int R = 16;
    float p_arr[R], s_arr[R];
    for (int r = 0; r < R; r++) {
        int i = lane + 32 * r;
        if (i < n) {
            float pr = 1.0f / (1.0f + expf(-logits[(size_t)row * n + i]));
            p_arr[r] = pr;
            s_arr[r] = pr + (bias ? bias[i] : 0.0f);
        } else {
            p_arr[r] = 0.0f;
            s_arr[r] = __int_as_float(0xff800000);
        }
    }
    unsigned taken = 0u;
    float sum = 0.0f, mine = 0.0f;
    int id = 0;
    for (int j = 0; j < k; j++) {
        unsigned bk = 0u, bi = 0xffffffffu;
        for (int r = 0; r < R; r++) {
            int i = lane + 32 * r;
            if (i < n && ((taken >> r) & 1u) == 0u) {
                unsigned key = ink_f2key(s_arr[r]);
                if (key > bk) { bk = key; bi = (unsigned)i; }
            }
        }
        unsigned mk = bk;
        for (int o = 16; o > 0; o >>= 1) mk = max(mk, __shfl_xor_sync(0xffffffff, mk, o));
        unsigned cand = (bk == mk) ? bi : 0xffffffffu;
        for (int o = 16; o > 0; o >>= 1) cand = min(cand, __shfl_xor_sync(0xffffffff, cand, o));
        unsigned wlane = cand & 31u, wr = cand >> 5;
        float wp = 0.0f;
        if ((unsigned)lane == wlane) {
            taken |= 1u << wr;
            for (int r = 0; r < R; r++) if (r == (int)wr) wp = p_arr[r];
        }
        wp = __shfl_sync(0xffffffff, wp, (int)wlane);
        if (lane == j) { id = (int)cand; mine = wp; }
        sum += wp;
    }
    float scale = exp_scale / (sum + 1e-20f);
    if (lane < k) {
        ids[row * k + lane] = id;
        float dn = dn_sc ? dn_sc[id] : 1.0f;
        wts[row * k + lane] = mine * scale * dn;
        if (gsc_out) {
            gsc_out[row * k + lane] = gu_sc ? gu_sc[id] : 1.0f;
        }
    }
}

// Gyro files (config::Hadamard): the routed experts read H (s x) in place of x, H the normalized Sylvester-Walsh-
// Hadamard matrix over blocks of bs values (a power of two, at most 4096) and s the n signs of a row. One block of
// min(bs, 1024) threads per block of values, one butterfly stage per barrier, in the order of the CPU's transform
// (the same bits). With `u`, x is silu(x) * u first (the SwiGLU before the down matrix). With `perm` (n indices),
// value c of a row is x[perm[c]] of that row (config::Hadamard::ssm_out_perm), and then `out` must not be x;
// otherwise `out` may be x.
extern "C" __global__ void hadamard(const float* x, const float* u, const float* s, const unsigned* perm, float* out, int n, int bs, float scale) {
    __shared__ float sh[4096];
    size_t b0 = (size_t)blockIdx.x * bs, r0 = b0 / n * n;
    for (int j = threadIdx.x; j < bs; j += blockDim.x) {
        size_t i = b0 + j;
        int c = (int)(i - r0);
        float v = x[perm ? r0 + perm[c] : i];
        if (u) v = silu(v) * u[i];
        sh[j] = v * s[c];
    }
    __syncthreads();
    for (int len = 1; len < bs; len <<= 1) {
        for (int q = threadIdx.x; q < bs / 2; q += blockDim.x) {
            int a = q / len * 2 * len + q % len;
            float va = sh[a], vb = sh[a + len];
            sh[a] = va + vb;
            sh[a + len] = va - vb;
        }
        __syncthreads();
    }
    for (int j = threadIdx.x; j < bs; j += blockDim.x) out[b0 + j] = sh[j] * scale;
}

// swiglu on rows of n (a multiple of 32) quantized as quant_xq does into out; g is left as is. Block (c, t) of one
// warp: values c * 256 .. of row t.
extern "C" __global__ void swiglu_q(const float* g, const float* u, int n, signed char* out) {
    size_t o = (size_t)blockIdx.y * n + blockIdx.x * 256;
    int i = threadIdx.x * 8;
    // The partial last block of a row (n % 256 != 0) masks its shuffles (see quant_x).
    bool part = (int)blockIdx.x * 256 + 256 > n;
    unsigned m = part ? __ballot_sync(0xffffffff, blockIdx.x * 256 + i < n) : 0xffffffff;
    if (blockIdx.x * 256 + i >= n) return;
    float4 a = *(const float4*)(g + o + i), c = *(const float4*)(g + o + i + 4);
    float4 ua = *(const float4*)(u + o + i), uc = *(const float4*)(u + o + i + 4);
    a = make_float4(silu(a.x) * ua.x, silu(a.y) * ua.y, silu(a.z) * ua.z, silu(a.w) * ua.w);
    c = make_float4(silu(c.x) * uc.x, silu(c.y) * uc.y, silu(c.z) * uc.z, silu(c.w) * uc.w);
    float* d = (float*)(out + (size_t)gridDim.y * n) + o / 32;
    if (part) quant8(a, c, i, out + o, d, m); else quant8(a, c, i, out + o, d);
}

#if STRATA_HIP
// swiglu_q of two row sets in one launch (HIP: the routed experts' and the shared expert's SwiGLU; a launch costs ~3 us
// of dispatch gap on gfx1151). blockIdx.z picks the set; its blocks do what swiglu_q's do, blocks past its grid return.
__device__ __forceinline__ void swiglu_q_set(const float* g, const float* u, int n, int rows, signed char* out) {
    if ((int)blockIdx.x * 256 >= n || (int)blockIdx.y >= rows) return;
    size_t o = (size_t)blockIdx.y * n + blockIdx.x * 256;
    int i = threadIdx.x * 8;
    bool part = (int)blockIdx.x * 256 + 256 > n;
    unsigned m = part ? __ballot_sync(0xffffffff, blockIdx.x * 256 + i < n) : 0xffffffff;
    if (blockIdx.x * 256 + i >= n) return;
    float4 a = *(const float4*)(g + o + i), c = *(const float4*)(g + o + i + 4);
    float4 ua = *(const float4*)(u + o + i), uc = *(const float4*)(u + o + i + 4);
    a = make_float4(silu(a.x) * ua.x, silu(a.y) * ua.y, silu(a.z) * ua.z, silu(a.w) * ua.w);
    c = make_float4(silu(c.x) * uc.x, silu(c.y) * uc.y, silu(c.z) * uc.z, silu(c.w) * uc.w);
    float* d = (float*)(out + (size_t)rows * n) + o / 32;
    if (part) quant8(a, c, i, out + o, d, m); else quant8(a, c, i, out + o, d);
}
extern "C" __global__ void swiglu_q2(const float* g0, const float* u0, int n0, int r0, signed char* o0,
                                     const float* g1, const float* u1, int n1, int r1, signed char* o1) {
    if (blockIdx.z == 0) swiglu_q_set(g0, u0, n0, r0, o0); else swiglu_q_set(g1, u1, n1, r1, o1);
}
#endif

// ---- Gated DeltaNet ----

// n = tokens * nv values; per-head parameters repeat every nv.
extern "C" __global__ void ssm_gates(float* beta, float* g, const float* dt_bias, const float* a, int n, int nv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, h = i % nv;
    if (i < n) { beta[i] = sigmoid(beta[i]); g[i] = softplus(g[i] + dt_bias[h]) * a[h]; }
}

// Causal depthwise conv over [state..., current] then SiLU; state keeps the last kw-1 inputs, oldest first.
// Block = 128 channels; the first nn blocks are then l2-normalized as l2_norm does (the decode q and k heads).
// tab: grid.y rows, row r at qkv and y + r * ch with its state at tab[2r] (the layer's part of Batch::kvt).
extern "C" __global__ void conv_silu(const float* qkv, float* state, const float* w, float* y, int ch, int kw, int nn,
                                     float eps, const u64* tab) {
    if (tab) { state = (float*)tab[2 * blockIdx.y]; qkv += (size_t)blockIdx.y * ch; y += (size_t)blockIdx.y * ch; }
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0.0f;
    if (c < ch) {
        float acc = 0.0f;
        for (int k = 0; k < kw - 1; k++) acc += state[k * ch + c] * w[c * kw + k];
        acc += qkv[c] * w[c * kw + kw - 1];
        v = silu(acc);
        for (int k = 0; k < kw - 2; k++) state[k * ch + c] = state[(k + 1) * ch + c];
        state[(kw - 2) * ch + c] = qkv[c];
    }
    if ((int)blockIdx.x < nn) v *= 1.0f / fmaxf(sqrtf(block_sum(v * v)), eps);
    if (c < ch) y[c] = v;
}

// Parallel over tokens for a chunk: y[t] = silu(conv over inputs t-kw+1 .. t), inputs before the chunk from state.
extern "C" __global__ void conv_seq(const float* qkv, const float* state, const float* w, float* y, int ch, int kw, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * ch) return;
    int t = i / ch, c = i % ch;
    float acc = 0.0f;
    for (int k = 0; k < kw; k++) {
        int s = t - (kw - 1) + k;  // input index; < 0 reads state slot kw - 1 + s
        acc += (s < 0 ? state[(kw - 1 + s) * ch + c] : qkv[(size_t)s * ch + c]) * w[c * kw + k];
    }
    y[i] = silu(acc);
}

// After conv_seq: state = last kw-1 inputs. One thread per channel, ascending slots read only higher ones.
// Also writes the state after each of the first min(nsnap, T - 1) tokens to snap (one state each), for rollback.
extern "C" __global__ void conv_state(const float* qkv, float* state, int ch, int kw, int T, float* snap, int nsnap) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    for (int n = 1; n <= min(nsnap, T - 1); n++)
        for (int k = 0; k < kw - 1; k++) {
            int s = n - (kw - 1) + k;
            snap[((size_t)(n - 1) * (kw - 1) + k) * ch + c] = s < 0 ? state[(kw - 1 + s) * ch + c] : qkv[(size_t)s * ch + c];
        }
    for (int k = 0; k < kw - 1; k++) {
        int s = T - (kw - 1) + k;
        state[k * ch + c] = s < 0 ? state[(kw - 1 + s) * ch + c] : qkv[(size_t)s * ch + c];
    }
}

extern "C" __global__ void dflash2_conv(const float* x, const float* dyn, const float* base, float* out,
                                        int H, int gs, int K, int T, int part) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i >= H || t >= T) return;
    int g = i / gs, G = H / gs;
    float acc = 0.0f;
    for (int off = 0; off < K; off++) {
        if (t >= off) {
            float k_val = base[((size_t)part * K + off) * H + i]
                        + dyn[((size_t)(t * 2 + part) * K + off) * G + g];
            acc = fmaf(k_val, x[(size_t)(t - off) * H + i], acc);
        }
    }
    out[(size_t)t * H + i] = acc;
}

// grid = (value heads, dv / (8 * R)), block = 256. Each state row (dk floats, dk in 32/64/128/256) lives in the
// registers of L = dk / 16 lanes, 16 floats each (float4 chunks s, s + L, ...), so a warp holds R = 32 / L rows and
// row dot products reduce over L lanes. The warp scans the T tokens in order.
// Token t: y + t * ych = [q | k | v] after conv and l2 norm; beta, g at t * nv; output at o + t * nv * dv.
// With dtb set, beta and g are raw and get ssm_gates' gates here (dtb, ga as its dt_bias, a).
// The state after each of the first min(nsnap, T - 1) tokens also goes to snap (S's layout, one state each).
// tab: grid.z rows of one token, row r as token r of y, beta, g and o, with its state at tab[2r + 1].
// The block's k, q, v, beta and g go through shared memory C tokens at a time, and k and q are read from there in
// the sums, which keeps the registers low enough (48, was 119) for 5 blocks an SM: on a 28-SM card all 128 blocks of a 32-head layer run at
// once instead of in 3 waves. The arithmetic per token is unchanged (bit-identical to the register version).
// ponytail: sequential scan (latency-bound per token); a chunked WY form would use tensor cores for long prompts.
#if !STRATA_HIP && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
// Turing (sm_75) allows at most 1024 threads/SM (4x256); (256, 5) exceeds that and lets ptxas emit 80 regs (2 blocks/SM).
// Capping kq to 2048 floats (10.5 KiB total smem) lets 4 blocks/SM fit at <= 64 regs/thread (100% occupancy).
#define DELTANET_LB __launch_bounds__(256, 4)
#define DELTANET_KQ_FLOATS 2048
#else
#define DELTANET_LB __launch_bounds__(256, 5)
#define DELTANET_KQ_FLOATS 4096
#endif
extern "C" __global__ void DELTANET_LB deltanet_seq(const float* y, float* S, const float* beta, const float* g, float* o,
                                        int nk, int nv, int ilv, int dk, int dv, float scale, int T, int ych, float* snap, int nsnap,
                                        const float* dtb, const float* ga, const u64* tab) {
    __shared__ __align__(16) float kq[DELTANET_KQ_FLOATS];  // [C][k dk | q dk]
    __shared__ float vs[512];                 // [C][rows of the block]
    __shared__ float gb[64];                  // [C] raw g, then [C] raw beta
    if (tab) {
        size_t r = blockIdx.z;
        S = (float*)tab[2 * r + 1]; y += r * ych; beta += r * nv; g += r * nv; o += r * nv * dv;
    }
    int L = dk >> 4, R = 32 / L, lane = threadIdx.x & 31, s = lane % L, vh = blockIdx.x, kh = ilv ? vh / (nv / nk) : vh % nk;
    int jb = blockIdx.y * 8 * R, rb = 8 * R, j0 = jb + (threadIdx.x >> 5) * R, j = j0 + lane / L, h4 = dk >> 2;
    // C tokens a stage: C (2 dk) <= DELTANET_KQ_FLOATS and C rb <= 512 (rb = 4096 / dk).
    const int C = min((DELTANET_KQ_FLOATS / 2) / dk, dk / 8);
    bool act = j0 < dv;  // R divides dv: a warp is all in or all out
    float r[16];
    float4* row = (float4*)(S + ((size_t)vh * dv + (act ? j : 0)) * dk);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float4 v = act ? row[s + L * i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        r[4 * i] = v.x; r[4 * i + 1] = v.y; r[4 * i + 2] = v.z; r[4 * i + 3] = v.w;
    }
    for (int t0 = 0; t0 < T; t0 += C) {
        int n = min(C, T - t0);
        __syncthreads();
        for (int i = threadIdx.x; i < n * 2 * h4; i += 256) {
            int tt = i / (2 * h4), c = i % (2 * h4);
            const float* yt = y + (size_t)(t0 + tt) * ych;
            ((float4*)kq)[i] = c < h4 ? ((const float4*)(yt + nk * dk + kh * dk))[c] : ((const float4*)(yt + kh * dk))[c - h4];
        }
        for (int i = threadIdx.x; i < n * rb; i += 256) {
            int tt = i / rb, c = i % rb;
            vs[i] = jb + c < dv ? y[(size_t)(t0 + tt) * ych + 2 * nk * dk + vh * dv + jb + c] : 0.0f;
        }
        if (threadIdx.x < n) gb[threadIdx.x] = g[(t0 + threadIdx.x) * nv + vh];
        else if (threadIdx.x >= 32 && threadIdx.x < 32 + n) gb[threadIdx.x] = beta[(t0 + threadIdx.x - 32) * nv + vh];
        __syncthreads();
        if (!act) continue;
        for (int u = 0; u < n; u++) {
            int tok = t0 + u;
            const float4* k4 = (const float4*)(kq + u * 2 * dk) + s;
            const float4* q4 = k4 + h4;
            float ng = gb[u], bt = gb[32 + u], vt = vs[u * rb + j - jb], sk = 0.0f, oq = 0.0f;
            if (dtb) { ng = softplus(ng + dtb[vh]) * ga[vh]; bt = sigmoid(bt); }
            float decay = expf(ng);
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float4 kv = k4[L * i];
                r[4 * i] *= decay; sk += r[4 * i] * kv.x;
                r[4 * i + 1] *= decay; sk += r[4 * i + 1] * kv.y;
                r[4 * i + 2] *= decay; sk += r[4 * i + 2] * kv.z;
                r[4 * i + 3] *= decay; sk += r[4 * i + 3] * kv.w;
            }
            for (int off = L >> 1; off; off >>= 1) sk += __shfl_xor_sync(0xffffffff, sk, off);
            float d = bt * (vt - sk);
            if (o) {
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    float4 kv = k4[L * i], qv = q4[L * i];
                    r[4 * i] += d * kv.x; oq += r[4 * i] * qv.x;
                    r[4 * i + 1] += d * kv.y; oq += r[4 * i + 1] * qv.y;
                    r[4 * i + 2] += d * kv.z; oq += r[4 * i + 2] * qv.z;
                    r[4 * i + 3] += d * kv.w; oq += r[4 * i + 3] * qv.w;
                }
                for (int off = L >> 1; off; off >>= 1) oq += __shfl_xor_sync(0xffffffff, oq, off);
                if (s == 0) o[(size_t)tok * nv * dv + vh * dv + j] = oq * scale;
            } else {
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    float4 kv = k4[L * i];
                    r[4 * i] += d * kv.x; r[4 * i + 1] += d * kv.y; r[4 * i + 2] += d * kv.z; r[4 * i + 3] += d * kv.w;
                }
            }
            if (tok < min(nsnap, T - 1)) {
                float4* sr = (float4*)(snap + (size_t)tok * nv * dv * dk + ((size_t)vh * dv + j) * dk);
#pragma unroll
                for (int i = 0; i < 4; i++) sr[s + L * i] = make_float4(r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]);
            }
        }
    }
    if (!act) return;
#pragma unroll
    for (int i = 0; i < 4; i++) row[s + L * i] = make_float4(r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]);
}

// grid = heads: out = rmsnorm(o_h) * w * silu(z_h) (sigmoid(z_h) when sig), in place on o. xq not null: also quant_xq's layout of out (heads of
// a token are contiguous, so its rows are tokens) for the out GEMV.
extern "C" __global__ void norm_gate(float* o, const float* w, const float* z, int n, float eps, signed char* xq, int sig) {
    float* h = o + (size_t)blockIdx.x * n;
    const float* zh = z + (size_t)blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += h[i] * h[i];
    float sc = 1.0f / sqrtf(block_sum(s) / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[i] = h[i] * sc * w[i] * (sig ? sigmoid(zh[i]) : silu(zh[i]));
    if (!xq) return;
    __syncthreads();
    size_t b = (size_t)blockIdx.x * n;
    for (int i0 = 0; i0 < n; i0 += blockDim.x * 8) {
        int i = i0 + threadIdx.x * 8;
        unsigned m = __ballot_sync(0xffffffff, i < n);
        if (i < n) quant8(*(const float4*)(h + i), *(const float4*)(h + i + 4), i, xq + b, (float*)(xq + (size_t)gridDim.x * n) + b / 32, m);
    }
}

// ---- qwen4exp hyper-connections: the residual is hc streams of n values per token (rows of hc * n) ----

// x = silu(x * sc) over n values.
extern "C" __global__ void hc_silu(float* x, float sc, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = silu(x[i] * sc);
}

// Fold hc_mix and the scatter into one launch per target layer. The gate is constant across tokens.
extern "C" __global__ void dflash_capture(const float* x, float* dst, const float* gate, int n, int hc, int nt, int layers) {
    size_t j = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= (size_t)nt * n) return;
    size_t t = j / n, i = j % n;
    float s = 0.0f;
    if (hc == 0) s = x[j];
    else for (int c = 0; c < hc; c++) {
        size_t k = (size_t)c * n + i;
        s += x[t * hc * n + k] * sigmoid(gate[k]) / (float)hc;
    }
    dst[t * layers * n + i] = s;
}

// grid.y = tokens: out[t][i] = sum over streams c of xn[t][c n + i] * sigmoid(g[t][c n + i]) / hc (or mHC branch when hc & 0x100).
extern "C" __global__ void hc_mix(const float* xn, const float* g, float* out, int n, int hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    if ((hc & 0x100) != 0) {
        int streams = hc & 0xFF;
        int out_dim = (hc >> 16) & 0xFF;
        size_t b = (size_t)t * streams * n + i;
        int loff = 32 + t * out_dim;
        float s = 0.0f;
        for (int c = 0; c < streams; c++) s += sigmoid(g[c] + g[loff + c]) * xn[b + (size_t)c * n];
        out[(size_t)t * n + i] = s;
        return;
    }
    size_t b = (size_t)t * hc * n + i;
    float s = 0.0f;
    for (int c = 0; c < hc; c++) s += xn[b + (size_t)c * n] * sigmoid(g[b + (size_t)c * n]) / (float)hc;
    out[(size_t)t * n + i] = s;
}

// hc_write (plain streams) and then rms_norm_streams of the streams it wrote, in one launch with the bits of the two:
// grid = (hc, tokens), block 512, block (c, t) on stream c of token t. It adds `out` to its stream, then runs
// rms_norm's code on it. `out` is cleared (clear) by the last block of the token to finish (ticket counter `cnt`,
// which that block puts back to 0), so no block clears it while another still reads it.
// xq not null: the norm also goes there as quant_xq writes tokens of hc * n, with rms_norm's code for it.
extern "C" __global__ void hc_write_norm(float* r, float* out, const float* inj, const float* w, float* xn, int n, int hc,
                                         int clear, float eps, unsigned int* cnt, signed char* xq) {
    int c = blockIdx.x, t = blockIdx.y;
    float* xr = r + ((size_t)t * hc + c) * n;
    float* ot = out + (size_t)t * n;
    float gc = 2.0f * sigmoid(inj[t * hc + c] / (float)hc);
    for (int i = threadIdx.x; i < n; i += blockDim.x) xr[i] += ot[i] * gc;
    __syncthreads();
    w += (size_t)c * n;
    float* o = xn + ((size_t)t * hc + c) * n;
    float s = 0.0f;
    if (threadIdx.x < 256) {
        int i = threadIdx.x;
        for (; i + 768 < n; i += 1024) {
            float a = xr[i], b = xr[i + 256], cc = xr[i + 512], d = xr[i + 768];
            s += a * a; s += b * b; s += cc * cc; s += d * d;
        }
        for (; i < n; i += 256) s += xr[i] * xr[i];
    }
    float sc = 1.0f / sqrtf(block_sum(s) / (float)n + eps);
    if (xq) {
        int row = t * hc + c;
        signed char* q = xq + (size_t)row * n;
        float* qd = (float*)(xq + (size_t)gridDim.y * hc * n) + row * (n / 32);
        for (int i0 = 0; i0 < n; i0 += blockDim.x * 8) {
            int i = i0 + threadIdx.x * 8;
            unsigned m = __ballot_sync(0xffffffff, i < n);
            if (i >= n) continue;
            float4 a = *(const float4*)(xr + i), b = *(const float4*)(xr + i + 4);
            float4 wa = *(const float4*)(w + i), wb = *(const float4*)(w + i + 4);
            a = make_float4(a.x * sc * wa.x, a.y * sc * wa.y, a.z * sc * wa.z, a.w * sc * wa.w);
            b = make_float4(b.x * sc * wb.x, b.y * sc * wb.y, b.z * sc * wb.z, b.w * sc * wb.w);
            *(float4*)(o + i) = a; *(float4*)(o + i + 4) = b;
            quant8(a, b, i, q, qd, m);
        }
    } else {
        int i = threadIdx.x, bd = blockDim.x;
        for (; i + 3 * bd < n; i += 4 * bd) {
            float a = xr[i] * sc * w[i], b = xr[i + bd] * sc * w[i + bd], cc = xr[i + 2 * bd] * sc * w[i + 2 * bd], d = xr[i + 3 * bd] * sc * w[i + 3 * bd];
            o[i] = a; o[i + bd] = b; o[i + 2 * bd] = cc; o[i + 3 * bd] = d;
        }
        for (; i < n; i += bd) o[i] = xr[i] * sc * w[i];
    }
    if (!clear) return;
    __shared__ unsigned int ticket;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) ticket = atomicAdd(cnt + t, 1u);
    __syncthreads();
    if (ticket != (unsigned)hc - 1) return;
    for (int j = threadIdx.x; j < n; j += blockDim.x) ot[j] = 0.0f;
    if (threadIdx.x == 0) cnt[t] = 0;
}

// One stream's term of hc_mix for 8 values: a, c += x * sigmoid(g) / hc. hc_mix_q and hc_up_mix_q8_0 both mix through
// it, so the two round alike.
__device__ __forceinline__ void hc_mix8(float4& a, float4& c, const float* x, const float* g, int hc) {
    float4 xa = *(const float4*)x, xc = *(const float4*)(x + 4);
    float4 ga = *(const float4*)g, gc = *(const float4*)(g + 4);
    a.x += xa.x * sigmoid(ga.x) / (float)hc; a.y += xa.y * sigmoid(ga.y) / (float)hc;
    a.z += xa.z * sigmoid(ga.z) / (float)hc; a.w += xa.w * sigmoid(ga.w) / (float)hc;
    c.x += xc.x * sigmoid(gc.x) / (float)hc; c.y += xc.y * sigmoid(gc.y) / (float)hc;
    c.z += xc.z * sigmoid(gc.z) / (float)hc; c.w += xc.w * sigmoid(gc.w) / (float)hc;
}

// hc_mix (plain streams) and then quant_xq of its output in one launch, with the bits of the two: each thread mixes 8
// values and quantizes them as quant_x maps them (4 threads a 32-value scale). grid = (n / 256 rounded up, tokens),
// one warp a block; the int8 rows of the nt tokens then their scales at xq, as quant_xq writes them.
extern "C" __global__ void hc_mix_q(const float* xn, const float* g, float* out, int n, int hc, signed char* xq, int nt) {
    int t = blockIdx.y, i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    unsigned m = __ballot_sync(0xffffffff, i < n);
    if (i >= n) return;
    size_t b = (size_t)t * hc * n + i;
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f), c = a;
    for (int k = 0; k < hc; k++) hc_mix8(a, c, xn + b + (size_t)k * n, g + b + (size_t)k * n, hc);
    float* o = out + (size_t)t * n + i;
    *(float4*)o = a; *(float4*)(o + 4) = c;
    quant8(a, c, i, xq + (size_t)t * n, (float*)(xq + (size_t)nt * n) + t * (n / 32), m);
}

#if STRATA_HIP
// The Q8_0 `up` GEMV of a hyper-connection read (g = W lo) and then hc_mix_q in one launch, with the bits of the two
// (HIP: one launch fewer a read). grid = (n / 32, tokens): a block owns 32 mixed values of one token. It quantizes the
// token's lo as gemv_q8_0 does, computes rows c * n + i0 .. + 32 of each stream c with gemv_q8_0's row helpers into
// shared memory, where hc_mix_q reads g, then 4 lanes mix 8 values each and quantize the 32 as hc_mix_q does.
// Shared memory: cols + cols / 8 bytes (x and its scales), then hc * 32 floats. cols % 256 == 0, n % 32 == 0.
extern "C" __global__ void hc_up_mix_q8_0(const u8* w, const float* lo, int cols, float sc, const float* xn, float* out,
                                          int n, int hc, signed char* xq, int nt) {
    extern __shared__ __align__(16) signed char sx[];
    const float* xd = (const float*)(sx + cols);
    float* sg = (float*)(sx + cols + cols / 8);
    int t = blockIdx.y, i0 = blockIdx.x * 32;
    quant_x<false>(lo + (size_t)t * cols, cols, sx, (float*)(sx + cols));
    int nw = blockDim.x >> 5, warp = threadIdx.x >> 5;
    size_t rb = ROWB(cols, 272);
    for (int k = 0; k < hc; k++) {
        const u8* wk = w + ((size_t)k * n + i0) * rb;
        float* yk = sg + k * 32;
        int row = warp;
        for (; row + 3 * nw < 32; row += 4 * nw) gemv_rows_q<8, 272, false, QS<8>, 4>(wk + row * rb, rb, nw, sx, xd, yk, row, cols, sc);
        for (; row + nw < 32; row += 2 * nw) gemv_rows_q<8, 272, false, QS<8>, 2>(wk + row * rb, rb, nw, sx, xd, yk, row, cols, sc);
        for (; row < 32; row += nw) gemv_row_q<8, 272, false, QS<8>>(wk + row * rb, sx, xd, yk, row, cols, sc);
    }
    __syncthreads();
    if (threadIdx.x >= 4) return;
    int i = i0 + threadIdx.x * 8;
    size_t b = (size_t)t * hc * n + i;
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f), c = a;
    for (int k = 0; k < hc; k++) hc_mix8(a, c, xn + b + (size_t)k * n, sg + k * 32 + threadIdx.x * 8, hc);
    float* o = out + (size_t)t * n + i;
    *(float4*)o = a; *(float4*)(o + 4) = c;
    quant8(a, c, i, xq + (size_t)t * n, (float*)(xq + (size_t)nt * n) + t * (n / 32), 0xFu);
}
#endif

// grid.y = tokens: stream c of r[t] += out[t] * 2 sigmoid(inj[t][c] / hc); clear: out[t] = 0 afterwards (or mHC enter/merge/leave when hc & 0x100).
extern "C" __global__ void hc_write(float* r, float* out, const float* inj, int n, int hc, int clear) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if ((hc & 0x100) != 0) {
        int streams = hc & 0xFF;
        if ((hc & 0x400) != 0) {
            if (i >= n) return;
            float o = out[(size_t)t * n + i];
            for (int c = 0; c < streams; c++) r[((size_t)t * streams + c) * n + i] = o;
            return;
        }
        __shared__ float s_post[4];
        __shared__ float s_mix[16];
        if (threadIdx.x == 0) {
            int out_dim = (hc >> 16) & 0xFF;
            int loff = 32 + t * out_dim;
            for (int c = 0; c < streams; c++) s_post[c] = 2.0f * sigmoid(inj[streams + c] + inj[loff + streams + c]);
            if (out_dim <= 2 * streams) {
                for (int r0 = 0; r0 < streams; r0++)
                    for (int c0 = 0; c0 < streams; c0++)
                        s_mix[r0 * streams + c0] = (r0 == c0) ? 1.0f : 0.0f;
            } else {
                float m[16];
                int moff = 2 * streams;
                for (int k = 0; k < streams * streams; k++) m[k] = inj[moff + k] + inj[loff + moff + k];
                for (int it = 0; it < 20; it++) {
                    for (int r0 = 0; r0 < streams; r0++) {
                        float mx = m[r0 * streams];
                        for (int c0 = 1; c0 < streams; c0++) mx = fmaxf(mx, m[r0 * streams + c0]);
                        float se = 0.0f;
                        for (int c0 = 0; c0 < streams; c0++) se += expf(m[r0 * streams + c0] - mx);
                        float lse = mx + logf(se);
                        for (int c0 = 0; c0 < streams; c0++) m[r0 * streams + c0] -= lse;
                    }
                    for (int c0 = 0; c0 < streams; c0++) {
                        float mx = m[c0];
                        for (int r0 = 1; r0 < streams; r0++) mx = fmaxf(mx, m[r0 * streams + c0]);
                        float se = 0.0f;
                        for (int r0 = 0; r0 < streams; r0++) se += expf(m[r0 * streams + c0] - mx);
                        float lse = mx + logf(se);
                        for (int r0 = 0; r0 < streams; r0++) m[r0 * streams + c0] -= lse;
                    }
                }
                for (int k = 0; k < streams * streams; k++) s_mix[k] = expf(m[k]);
            }
        }
        __syncthreads();
        if (i >= n) return;
        float o = out[(size_t)t * n + i];
        float old_r[4];
        for (int c = 0; c < streams; c++) old_r[c] = r[((size_t)t * streams + c) * n + i];
        float mean_s = 0.0f;
        for (int r0 = 0; r0 < streams; r0++) {
            float acc = s_post[r0] * o;
            for (int c0 = 0; c0 < streams; c0++) acc += s_mix[r0 * streams + c0] * old_r[c0];
            r[((size_t)t * streams + r0) * n + i] = acc;
            mean_s += acc;
        }
        if ((hc & 0x200) != 0) out[(size_t)t * n + i] = mean_s / (float)streams;
        else if (clear) out[(size_t)t * n + i] = 0.0f;
        return;
    }
    if (i >= n) return;
    float o = out[(size_t)t * n + i];
    for (int c = 0; c < hc; c++) r[((size_t)t * hc + c) * n + i] += o * (2.0f * sigmoid(inj[t * hc + c] / (float)hc));
    if (clear) out[(size_t)t * n + i] = 0.0f;
}

// Control vector on the residual stream (one block per (stream, token), 256 threads):
//   mode == 0 (project): r <- r - s_l * (r . v_l) * v_l    (v_l unit, s_l = |d_l|)
//   mode == 1 (add):     r <- r + v_l                      (v_l = d_l, s_l = 1)
// on_stride == 0 broadcasts on[0]; on_stride == 1 reads on[t] (for --parallel batching).
extern "C" __global__ void cvec_apply(
    float* __restrict__ R,
    const float* __restrict__ dir,
    const float* __restrict__ s_l,
    const int* __restrict__ on,
    int mode,
    int layer,
    int n,
    int hc,
    int on_stride
) {
    float s = s_l[layer];
    int c = blockIdx.x, t = blockIdx.y;
    if (on[t * on_stride] == 0 || s == 0.0f) return;
    float* r = R + ((size_t)t * hc + c) * n;
    const float* v = dir + (size_t)layer * n;
    if (mode == 0) {
        float dot = 0.0f;
        for (int d = threadIdx.x; d < n; d += blockDim.x) dot = fmaf(r[d], v[d], dot);
        float proj = block_sum(dot) * s;
        for (int d = threadIdx.x; d < n; d += blockDim.x) r[d] = fmaf(-proj, v[d], r[d]);
    } else {
        for (int d = threadIdx.x; d < n; d += blockDim.x) r[d] += v[d];
    }
}

// PLE gate. Block (c, t): s = key . query over stream c of token t (rows of hc * n) / sqrt(n),
// gated[t][c n + i] = value[t][i] * sigmoid(sign(s) sqrt(max(|s|, 1e-6))).
extern "C" __global__ void ple_gate(const float* key, const float* query, const float* value, float* gated, int n) {
    size_t b = ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += key[b + i] * query[b + i];
    s = block_sum(s) / sqrtf((float)n);
    float gate = sigmoid((s > 0.0f ? 1.0f : s < 0.0f ? -1.0f : 0.0f) * sqrtf(fmaxf(fabsf(s), 1e-6f)));
    for (int i = threadIdx.x; i < n; i += blockDim.x) gated[b + i] = value[(size_t)blockIdx.y * n + i] * gate;
}

// PLE causal conv of d channels (4 taps, dilation 3) for nt tokens at positions step[0] ..: the normalized rows of
// earlier positions live in `ring` (16 rows of d, position p in row p % 16; none before position 0).
// r[t][i] += gated[t][i] + silu(kw[i][3] norm[t][i] + sum_k<3 kw[i][k] row(p - 9 + 3k)[i]), then row p = norm[t].
extern "C" __global__ void ple_conv(float* r, const float* gated, const float* norm, const float* kw, float* ring,
                                    const int* step, int d, int nt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    for (int t = 0; t < nt; t++) {
        int p = step[0] + t;
        size_t o = (size_t)t * d + i;
        float acc = kw[i * 4 + 3] * norm[o];
        for (int k = 0; k < 3; k++) {
            int q = p - 9 + 3 * k;
            if (q >= 0) acc += kw[i * 4 + k] * ring[(size_t)(q & 15) * d + i];
        }
        r[o] += gated[o] + silu(acc);
        ring[(size_t)(p & 15) * d + i] = norm[o];
    }
}

// ---- attention ----

// KV cache rows (one per position and KV head) hold hd f16 values (mode 0), hd int8 values followed by hd / 32 f16
// scales (mode 1, `--kv q8`), hd / 2 packed nibbles + hd / 32 f16 scales (mode 2, `--kv q4`), or affine 2-bit codes
// (hd / 4 B) + hd / 32 f16 scales + hd / 32 f16 mins (mode 3, `--kv q2`). Offsets below count values. Turbo modes
// (4/5/6) store the WHT-128-rotated vector in the nibble layout with one fp16 norm per 128-value group; Q is rotated
// by the same WHT in attention and only the output is inverse-rotated (TheTom's llama-cpp-turboquant design).
// K_MODE and V_MODE are independent: each half picks its own quantizer and bit width.
// Forward declarations so the mode-dispatched templates below parse even when neither side is turbo.
template<int B> __device__ __forceinline__ int tq_nearest(float v);
template<int B> __device__ __forceinline__ float tq_centroid(int q);
#if TURBO(K_MODE) || TURBO(V_MODE)
template<int BITS> __device__ __forceinline__ void kv_put_tq(u16* c, size_t e, int hd, float x, float norm, bool active = true);
#ifndef TQ_KBITS
#define TQ_KBITS 4
#endif
#ifndef TQ_VBITS
#define TQ_VBITS 4
#endif
// TurboQuant follows TheTom's llama-cpp-turboquant: unit-L2 normalize, WHT, Lloyd-Max, store the
// reconstruction-corrected norm; K/V stay rotated and only the attention output is de-rotated.
static __constant__ unsigned TQ_S1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};
static __constant__ unsigned TQ_S2[4] = {0x16ACEE90u, 0x3F628FDCu, 0xB7A5357Au, 0xBEA56562u};
static __constant__ float TQ_C4[16] = {
    -0.241529f,-0.182877f,-0.143016f,-0.111036f,-0.083292f,-0.058050f,-0.034299f,-0.011349f,
     0.011349f, 0.034299f, 0.058050f, 0.083292f, 0.111036f, 0.143016f, 0.182877f, 0.241529f};
static __constant__ float TQ_M4[15] = {
    -0.212203f,-0.162947f,-0.127026f,-0.097164f,-0.070671f,-0.046174f,-0.022824f,0.0f,
     0.022824f, 0.046174f, 0.070671f, 0.097164f, 0.127026f, 0.162947f, 0.212203f};
static __constant__ float TQ_C3[8] = {
    -0.190207f,-0.118786f,-0.066822f,-0.021663f, 0.021663f, 0.066822f, 0.118786f, 0.190207f};
static __constant__ float TQ_M3[7] = {
    -0.154496f,-0.092804f,-0.044243f,0.0f, 0.044243f, 0.092804f, 0.154496f};
static __constant__ float TQ_C2[4] = { -0.133462f, -0.039994f, 0.039994f, 0.133462f };
static __constant__ float TQ_M2[3] = { -0.086728f, 0.0f, 0.086728f };
template<> __device__ __forceinline__ int tq_nearest<4>(float v) { int i=0; for(;i<15;i++) if(v<TQ_M4[i]) break; return i; }
template<> __device__ __forceinline__ float tq_centroid<4>(int q) { return TQ_C4[q]; }
template<> __device__ __forceinline__ int tq_nearest<3>(float v) { int i=0; for(;i<7;i++) if(v<TQ_M3[i]) break; return i; }
template<> __device__ __forceinline__ float tq_centroid<3>(int q) { return TQ_C3[q]; }
template<> __device__ __forceinline__ int tq_nearest<2>(float v) { int i=0; for(;i<3;i++) if(v<TQ_M2[i]) break; return i; }
template<> __device__ __forceinline__ float tq_centroid<2>(int q) { return TQ_C2[q]; }
__device__ __forceinline__ float tq_flip(float x, unsigned b) { return __uint_as_float(__float_as_uint(x) ^ (b << 31)); }
__device__ __forceinline__ unsigned tq_bits(const unsigned* s, int lane) { return s[lane >> 3] >> (4 * (lane & 7)); }
__device__ __forceinline__ void tq_wht4(float4& v, int lane, bool inv) {
    unsigned a = tq_bits(inv ? TQ_S2 : TQ_S1, lane);
    v.x = tq_flip(v.x, a & 1u); v.y = tq_flip(v.y, (a >> 1) & 1u);
    v.z = tq_flip(v.z, (a >> 2) & 1u); v.w = tq_flip(v.w, (a >> 3) & 1u);
    { float x = v.x, y = v.y; v.x = x + y; v.y = x - y;
      float z = v.z, w = v.w; v.z = z + w; v.w = z - w; }
    { float x = v.x, z = v.z; v.x = x + z; v.z = x - z;
      float y = v.y, w = v.w; v.y = y + w; v.w = y - w; }
#define TQ_STAGE(m) { \
    float px = __shfl_xor_sync(0xffffffff, v.x, (m)), py = __shfl_xor_sync(0xffffffff, v.y, (m)); \
    float pz = __shfl_xor_sync(0xffffffff, v.z, (m)), pw = __shfl_xor_sync(0xffffffff, v.w, (m)); \
    bool hi = (lane & (m)) != 0; \
    v.x = hi ? px - v.x : v.x + px; v.y = hi ? py - v.y : v.y + py; \
    v.z = hi ? pz - v.z : v.z + pz; v.w = hi ? pw - v.w : v.w + pw; }
    TQ_STAGE(1) TQ_STAGE(2) TQ_STAGE(4) TQ_STAGE(8) TQ_STAGE(16)
#undef TQ_STAGE
    constexpr float k = 0.08838834764831845f;
    unsigned b = tq_bits(inv ? TQ_S1 : TQ_S2, lane);
    v.x = tq_flip(v.x * k, b & 1u); v.y = tq_flip(v.y * k, (b >> 1) & 1u);
    v.z = tq_flip(v.z * k, (b >> 2) & 1u); v.w = tq_flip(v.w * k, (b >> 3) & 1u);
}
__device__ __forceinline__ unsigned tq_bit(const unsigned* s, int e) { return (s[e >> 5] >> (e & 31)) & 1u; }
__device__ __forceinline__ void tq_wht2(float2& v, int lane, bool inv) {
    const unsigned* sa = inv ? TQ_S2 : TQ_S1;
    unsigned a = tq_bit(sa, 2 * lane) | (tq_bit(sa, 2 * lane + 1) << 1);
    v.x = tq_flip(v.x, a & 1u); v.y = tq_flip(v.y, (a >> 1) & 1u);
    { float x = v.x, y = v.y; v.x = x + y; v.y = x - y; }
#define TQ_STAGE2(m) { \
    float px = __shfl_xor_sync(0xffffffff, v.x, (m)), py = __shfl_xor_sync(0xffffffff, v.y, (m)); \
    bool hi = (lane & (m)) != 0; v.x = hi ? px - v.x : v.x + px; v.y = hi ? py - v.y : v.y + py; }
    TQ_STAGE2(1) TQ_STAGE2(2) TQ_STAGE2(4) TQ_STAGE2(8) TQ_STAGE2(16)
#undef TQ_STAGE2
    const unsigned* sb = inv ? TQ_S1 : TQ_S2;
    unsigned b = tq_bit(sb, 2 * lane) | (tq_bit(sb, 2 * lane + 1) << 1);
    constexpr float k = 0.125f;
    v.x = tq_flip(v.x * k, b & 1u); v.y = tq_flip(v.y * k, (b >> 1) & 1u);
}
// Sum cs over the 128 threads that own one WHT group. All 128 threads of the group call this with the same g.
// A 256-thread caller with hd=128 sends its upper 128 threads through group 0 with identical cs; the duplicate
// shared writes carry the same value, so the result and the single norm slot are unchanged.
__device__ __forceinline__ float tq_group_sum(float cs, int g) {
    float v = warp_sum(cs);
    __shared__ float s[16];  // at most 4 groups per head, 4 warps each
    int lane = threadIdx.x & 31, w = (threadIdx.x & 127) >> 5;
    if (lane == 0) s[4 * g + w] = v;
    __syncthreads();
    float t = lane < 4 ? s[4 * g + lane] : 0.0f;
    __syncthreads();  // every thread has read the partials before a later call reuses s
    return warp_sum(t);
}
template<int BITS> __device__ __forceinline__ void kv_put_tq(u16* c, size_t e, int hd, float x, float norm, bool active) {
    float qnorm = norm;
    if constexpr (BITS == 3) {
        // The 3-bit centroids are calibrated for N(0, 1/128), the coordinates of a unit-L2 128-value WHT group. A
        // 64-value group has twice that variance, so scale the norm by sqrt(128 / group) before quantizing and store
        // the corrected norm in the same scaled units. Dequant then needs no width-dependent correction. Other bit
        // widths keep the unscaled norm, so turbo4/turbo2 store exactly the values they did before this scaling.
        int gw = hd >= 128 ? 128 : hd;
        qnorm = norm * sqrtf(128.0f / (float)gw);
    }
    int q = tq_nearest<BITS>(x / qnorm);
    int we = e % hd;
    int w = we & 127;   // value within this 128-wide WHT group
    int g = we >> 7;    // WHT group within the head (0 when hd <= 128)
    float recon = sqrtf(tq_group_sum(active ? tq_centroid<BITS>(q) * tq_centroid<BITS>(q) : 0.f, g));
    // The reference stores norm / ||reconstructed centroids||; without it dequant is systematically low.
    // Inactive lanes of a short head width still join the reduction but contribute no centroid energy.
    if constexpr (BITS == 3) {
        // True 3-bit layout: a 2-bit code plane (4 values per byte) and a 1-bit sign plane (8 per byte),
        // followed by one fp16 corrected norm per 128 values. 50 B per group instead of 66.
        unsigned mag = (unsigned)(q & 3), sign = (unsigned)(q >> 2);
        unsigned char* r = (unsigned char*)c + e / hd * (3 * hd / 8 + 2 * ((hd + 127) / 128));
        unsigned m4 = mag | (__shfl_xor_sync(0xffffffffu, mag, 1) << 2)
                          | (__shfl_xor_sync(0xffffffffu, mag, 2) << 4)
                          | (__shfl_xor_sync(0xffffffffu, mag, 3) << 6);
        unsigned s8 = sign | (__shfl_xor_sync(0xffffffffu, sign, 1) << 1)
                           | (__shfl_xor_sync(0xffffffffu, sign, 2) << 2)
                           | (__shfl_xor_sync(0xffffffffu, sign, 3) << 3)
                           | (__shfl_xor_sync(0xffffffffu, sign, 4) << 4)
                           | (__shfl_xor_sync(0xffffffffu, sign, 5) << 5)
                           | (__shfl_xor_sync(0xffffffffu, sign, 6) << 6)
                           | (__shfl_xor_sync(0xffffffffu, sign, 7) << 7);
        if (active && (we & 3) == 0) r[we / 4] = (unsigned char)m4;
        if (active && (we & 7) == 0) r[hd / 4 + we / 8] = (unsigned char)s8;
        if (active && w == 0) *(u16*)(r + 3 * hd / 8 + 2 * g) = f2h(norm / fmaxf(recon, 1e-6f));
    } else {
        unsigned nib = (unsigned)q;
        unsigned pair = nib | (__shfl_xor_sync(0xffffffffu, nib, 1) << 4);
        unsigned char* r = (unsigned char*)c + e / hd * (hd / 2 + hd / 16);
        if (active && (we & 1) == 0) r[we / 2] = (unsigned char)pair;
        if (active && w == 0) *(u16*)(r + hd / 2 + 2 * g) = f2h(norm / fmaxf(recon, 1e-6f));
    }
}
#endif
#if !STRATA_HIP
__device__ __forceinline__ float warp_min(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
#endif
// One value into the cache at value offset e. M is this half's cache mode; BITS matters only for turbo modes.
template <int M, int BITS = TQ_KBITS>
__device__ __forceinline__ void kv_put(u16* c, size_t e, int hd, float x) {
    if constexpr (M == 3) {
        u16 mn_h = f2h(warp_min(x));
        float mn = h2f(mn_h), mx = warp_max(x), dr = fmaxf(0.0f, mx - mn) / 3.0f;
        u16 d_h = f2h(dr);
        float d = h2f(d_h), y = d == 0.0f ? 0.0f : (x - mn) / d;
        int q = (int)roundf(y);
        q = q < 0 ? 0 : (q > 3 ? 3 : q);
        unsigned uq = (unsigned)q;
        unsigned packed = uq
            | (__shfl_xor_sync(0xffffffff, uq, 1) << 2)
            | (__shfl_xor_sync(0xffffffff, uq, 2) << 4)
            | (__shfl_xor_sync(0xffffffff, uq, 3) << 6);
        int w = e % hd;
        unsigned char* r = (unsigned char*)c + e / hd * (3 * hd / 8);
        if ((w & 3) == 0) r[w / 4] = (unsigned char)packed;
        if ((w & 31) == 0) {
            *(u16*)(r + hd / 4 + 2 * (w / 32)) = d_h;
            *(u16*)(r + hd / 4 + hd / 16 + 2 * (w / 32)) = mn_h;
        }
    } else if constexpr (M == 2) {
        // The 32 lanes of the warp hold one 32-value block.
        float d = warp_max(fabsf(x)) / 7.0f;
        float y = d == 0.0f ? 0.0f : x / d;
        int q = (int)roundf(y);
        q = q < -7 ? -7 : (q > 7 ? 7 : q);
        unsigned nib = (unsigned)(q + 8);
        unsigned pair = nib | (__shfl_xor_sync(0xffffffff, nib, 1) << 4);
        int w = e % hd;
        unsigned char* r = (unsigned char*)c + e / hd * (hd / 2 + hd / 16);
        if ((w & 1) == 0) r[w / 2] = (unsigned char)pair;
        if ((w & 31) == 0) *(u16*)(r + hd / 2 + 2 * (w / 32)) = f2h(d);
    } else if constexpr (M == 1) {
        // The 32 lanes of the warp hold one 32-value block.
        float d = warp_max(fabsf(x)) / 127.0f;
        int w = e % hd;
        char* r = (char*)c + e / hd * (hd + hd / 16);
        r[w] = (signed char)(d == 0.0f ? 0.0f : roundf(x / d));
        if ((w & 31) == 0) *(u16*)(r + hd + 2 * (w / 32)) = f2h(d);
    } else if constexpr (M == 7) {
        // The 32 lanes of the warp hold one Q5_0 block of 32 values: f16 d @0, u32 qh @2 (the high bit of each code,
        // one bit per element position), 16 low-nibble bytes @6. Element j is the lo nibble of byte j and its
        // hi nibble carries element j + 16; value = (code - 16) * d. hd a multiple of 32.
        float mx = warp_max(fabsf(x));
        float d = mx / 16.0f;   // signed range [-16d, +15d]
        int q = (int)roundf(d == 0.0f ? 16.0f : x / d + 16.0f);
        q = q < 0 ? 0 : (q > 31 ? 31 : q);
        unsigned low4 = (unsigned)(q & 15u), hbit = (unsigned)((q >> 4) & 1u);
        // Elements j and j + 16 share byte j: lanes l and l ^ 16 exchange their codes.
        unsigned their_low4 = __shfl_xor_sync(0xffffffffu, low4, 16);
        int w = e % hd;
        int bp = w & 31;   // block position == lane index (hd a multiple of 32)
        unsigned char* r = (unsigned char*)c + e / hd * ((hd / 32) * 22) + (w >> 5) * 22;
        if (bp < 16) r[6 + bp] = (unsigned char)(low4 | (their_low4 << 4));
        unsigned qh = __ballot_sync(0xffffffffu, hbit);
        if ((w & 31) == 0) {
            *(u16*)r = f2h(d);
            r[2] = (unsigned char)(qh & 0xffu);
            r[3] = (unsigned char)((qh >> 8) & 0xffu);
            r[4] = (unsigned char)((qh >> 16) & 0xffu);
            r[5] = (unsigned char)(qh >> 24);
        }
    } else {
        c[e] = f2h(x);
    }
}

// Single store entry for both halves: `norm` is each group's L2 norm under turbo modes, ignored otherwise.
template <int M, int BITS>
__device__ __forceinline__ void kv_store_one(u16* c, size_t e, int hd, float x, float norm) {
#if (TURBO(K_MODE) || TURBO(V_MODE))
    if constexpr (TURBO(M)) kv_put_tq<BITS>(c, e, hd, x, norm);
    else kv_put<M, BITS>(c, e, hd, x);
#else
    kv_put<M, BITS>(c, e, hd, x);
#endif
}

// Store `total` values (consecutive tokens of n each, n a multiple of 32) starting at position step[0].
extern "C" __global__ void kv_store(const float* k, const float* v, u16* kc, u16* vc, int n, int total, const int* step,
                                     int hd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, pos = step[0];
    if (i < total) {
        kv_store_one<K_MODE, TQ_KBITS>(kc, (size_t)pos * n + i, hd, k[i], 1.0f);
        kv_store_one<V_MODE, TQ_VBITS>(vc, (size_t)pos * n + i, hd, v[i], 1.0f);
    }
}

// kv_store into the layer's paged pool: each written cell's position resolves through the page table (the written
// pages are resident by the host's placement, so their entries are pool slots; the resolver handles a streamed page's
// entry too, and clamps the absent-page marker), and the K/V rows land at the pool's physical rows, position-major
// like the contiguous cache (row `phys` at `phys * n`). The contiguous kernel's flat `pos * n + i` only works because
// a ubatch's positions are consecutive; here each cell resolves its own row. Supports KV_MODE 0..3; the turbo modes
// are not in yet (the host gate rejects them).
extern "C" __global__ void kv_store_paged(const float* k, const float* v, u16* pool_k, u16* pool_v, int n, int total,
                                          const int* step, int hd, const int* page_table, int page_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        int pos = step[0] + i / n, val = i % n;
        int slot = page_table[pos / page_size];
        int sp = slot >= 0 ? slot : (slot < -2147483647 ? 0 : -1 - slot);
        size_t off = (size_t)(sp * page_size + pos % page_size) * n + val;
        kv_store_one<K_MODE, TQ_KBITS>(pool_k, off, hd, k[i], 1.0f);
        kv_store_one<V_MODE, TQ_VBITS>(pool_v, off, hd, v[i], 1.0f);
    }
}

// One 128-value KV block per 128-thread block (2 blocks per 256-wide row): unit-L2 normalize, signed-Walsh
// rotate, Lloyd-Max quantize. Each half uses its own mode and bit width; a non-turbo half stores its raw value.
// Defined for every mode combination so the eager kernel loader always finds the symbol.
extern "C" __global__ void __launch_bounds__(128) kv_store_turbo(const float* k, const float* v, u16* kc, u16* vc,
                                                                  int n, int total, const int* step, int hd) {
#if TURBO(K_MODE) || TURBO(V_MODE)
    __shared__ float kq[128], vq[128];
    int t = threadIdx.x;
    size_t e = (size_t)blockIdx.x * 128 + t;
    float kv = k[e], vv = v[e];
    kq[t] = kv; vq[t] = vv;
    __syncthreads();
    float sk = 1.0f, sv = 1.0f;
    if constexpr (TURBO(K_MODE)) sk = sqrtf(block_sum(kq[t] * kq[t]));
    if constexpr (TURBO(V_MODE)) sv = sqrtf(block_sum(vq[t] * vq[t]));
    if constexpr (TURBO(K_MODE) || TURBO(V_MODE)) {
        if (t < 32) {
            float4 a = make_float4(kq[4*t], kq[4*t+1], kq[4*t+2], kq[4*t+3]);
            float4 b = make_float4(vq[4*t], vq[4*t+1], vq[4*t+2], vq[4*t+3]);
            if constexpr TURBO(K_MODE) tq_wht4(a, t, false);
            if constexpr TURBO(V_MODE) tq_wht4(b, t, false);
            kq[4*t]=a.x; kq[4*t+1]=a.y; kq[4*t+2]=a.z; kq[4*t+3]=a.w;
            vq[4*t]=b.x; vq[4*t+1]=b.y; vq[4*t+2]=b.z; vq[4*t+3]=b.w;
        }
        __syncthreads();
    }
    size_t off = (size_t)step[0] * n + e;
    if constexpr (TURBO(K_MODE)) kv_put_tq<TQ_KBITS>(kc, off, hd, kq[t], sk);
    else kv_store_one<K_MODE, TQ_KBITS>(kc, off, hd, kv, sk);
    __syncthreads();
    if constexpr (TURBO(V_MODE)) kv_put_tq<TQ_VBITS>(vc, off, hd, vq[t], sv);
    else kv_store_one<V_MODE, TQ_VBITS>(vc, off, hd, vv, sv);
#endif
}

// grid = rows (heads of n), block 256 (or 128 when n <= 128): rms_norm (out rows of n) then rope_neox of the head, in one launch with the same
// bits. Head r belongs to token r / per. With kc, then kv_store of the head and its v (v rows of n, like out).
// Blocks below qrows do the q heads (from qx etc., no cache store); the rest do x etc.
__device__ __forceinline__ double rope_f(float base, int i, int n_rot) { return pow((double)base, -2.0 * i / n_rot); }
// fr[i] = rope_f(base, i, n_rot) for i < n_rot / 2, made once so rms_norm_rope skips the f64 pow.
extern "C" __global__ void rope_freq(double* fr, float base, int n_rot) {
    for (int i = threadIdx.x; i < n_rot / 2; i += blockDim.x) fr[i] = rope_f(base, i, n_rot);
}
// cs[t * (n_rot / 2) + i] = (sin, cos) of angle i of token t, as rms_norm_rope computes them (tok and pos as there):
// once a token instead of once a head (the f64 sincos is slow on consumer cards).
extern "C" __global__ void rope_cs(float2* cs, const int* step, const u64* kvt, int nt, int n_rot, const double* fr) {
    int half = n_rot / 2, e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nt * half) return;
    int tok = e / half, pos = kvt ? step[2 * tok] : step[0] + tok;
    double ds, dc;
    sincos((double)pos * fr[e % half], &ds, &dc);
    cs[e] = make_float2((float)ds, (float)dc);
}
// fr: the rope_freq table of base and n_rot, or null to compute it here. cs: the rope_cs table of these tokens, or null.
extern "C" __global__ void rms_norm_rope(const float* x, int x_stride, const float* w, float* out, int n, float eps, int per,
                                         int n_rot, const int* step, float base, const float* v, u16* kc, u16* vc,
                                         int qrows, const float* qx, int q_stride, const float* qw, float* qo, int qper,
                                         const double* fr, const u64* kvt, const float2* cs) {
    int b = (int)blockIdx.x - qrows;
    bool store = kc || kvt;
    if (b < 0) { b = blockIdx.x; x = qx; x_stride = q_stride; w = qw; out = qo; per = qper; store = false; }
    // kvt: token t is a row of its own sequence, at position step[2t], with its caches at kvt[2t] and kvt[2t + 1].
    int tok = b / per, pos = kvt ? step[2 * tok] : step[0] + tok;
    const float* xr = x + (size_t)b * x_stride;
    float* o = out + (size_t)b * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) s += xr[i] * xr[i];
    float sc = 1.0f / sqrtf(block_sum(s) / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += 256) o[i] = xr[i] * sc * w[i];
    __syncthreads();
    int i = threadIdx.x, half = n_rot / 2;
    if (i < half) {
        float sn, c;
        if (cs) { float2 v = cs[tok * half + i]; sn = v.x; c = v.y; }
        else {
            double theta = (double)pos * (fr ? fr[i] : rope_f(base, i, n_rot));
            double ds, dc;
            sincos(theta, &ds, &dc);
            sn = (float)ds; c = (float)dc;
        }
        float a = o[i], b = o[i + half];
        o[i] = a * c - b * sn;
        o[i + half] = a * sn + b * c;
    }
    if (!store) return;
    __syncthreads();
    if (kvt) { kc = (u16*)kvt[2 * tok]; vc = (u16*)kvt[2 * tok + 1]; }
    const float* vr = v + (size_t)b * n;
    size_t e = ((size_t)pos * per + b % per) * n;
#if TURBO(K_MODE) || TURBO(V_MODE)
    // The general-engine attention kernels rotate Q with the same WHT, so the cached K/V must be rotated too.
    // Stage one head in shared memory, rotate each 128-value group with one warp, then quantize with a norm
    // per group. All 256 threads take part in the reductions: at n = 128 the upper half wraps onto the same
    // values, and n = 512 is handled as two full 256-thread chunks.
    __shared__ float tqk[512], tqv[512];
    for (int j = threadIdx.x; j < n; j += 256) { tqk[j] = o[j]; tqv[j] = vr[j]; }
    __syncthreads();
    if (threadIdx.x < 32) {
        for (int gi = 0; gi < n / 128; gi++) {
            int base = gi * 128 + 4 * threadIdx.x;
            if constexpr (TURBO(K_MODE)) {
                float4 q = make_float4(tqk[base], tqk[base + 1], tqk[base + 2], tqk[base + 3]);
                tq_wht4(q, threadIdx.x, false);
                tqk[base] = q.x; tqk[base + 1] = q.y; tqk[base + 2] = q.z; tqk[base + 3] = q.w;
            }
            if constexpr (TURBO(V_MODE)) {
                float4 q = make_float4(tqv[base], tqv[base + 1], tqv[base + 2], tqv[base + 3]);
                tq_wht4(q, threadIdx.x, false);
                tqv[base] = q.x; tqv[base + 1] = q.y; tqv[base + 2] = q.z; tqv[base + 3] = q.w;
            }
        }
    }
    __syncthreads();
    {
        int chunks = n <= 256 ? 1 : n / 256;
        for (int ch = 0; ch < chunks; ch++) {
            int j = ch * 256 + threadIdx.x;
            if (n == 128) j &= 127;
            int g = j >> 7;
            float xk = tqk[j], xv = tqv[j];
            float nk = 1.0f, nv = 1.0f;
            if constexpr (TURBO(K_MODE)) nk = sqrtf(tq_group_sum(xk * xk, g));
            if constexpr (TURBO(V_MODE)) nv = sqrtf(tq_group_sum(xv * xv, g));
            kv_store_one<K_MODE, TQ_KBITS>(kc, e + j, n, xk, nk);
            kv_store_one<V_MODE, TQ_VBITS>(vc, e + j, n, xv, nv);
        }
    }
#else
    for (int j = threadIdx.x; j < n; j += 256) {
        kv_store_one<K_MODE, TQ_KBITS>(kc, e + j, n, o[j], 1.0f);
        kv_store_one<V_MODE, TQ_VBITS>(vc, e + j, n, vr[j], 1.0f);
    }
#endif
}

#define INFINITY __int_as_float(0x7f800000)
// PER consecutive f16 values (p aligned to 2 * PER bytes) as PER / 2 words, with vector loads.
template <int PER> __device__ __forceinline__ void ldh_raw(const u16* p, unsigned* o) {
    if constexpr (PER >= 8) {
        for (int c = 0; c < PER / 8; c++) {
            uint4 v = ((const uint4*)p)[c];
            o[4 * c] = v.x; o[4 * c + 1] = v.y; o[4 * c + 2] = v.z; o[4 * c + 3] = v.w;
        }
    } else if constexpr (PER == 4) {
        uint2 v = *(const uint2*)p;
        o[0] = v.x; o[1] = v.y;
    } else {
        o[0] = *(const unsigned*)p;
    }
}
// PER consecutive cache values from value offset off (off a multiple of PER, PER <= 32) as f16 words, like ldh_raw.
template <int M, int PER, int BITS = TQ_KBITS> __device__ __forceinline__ void ldkv(const u16* c, size_t off, int hd, unsigned* o) {
    if constexpr (M == 7) {
        // Q5_0 block of 32 values: f16 d @blk * 22 + 0, LE u32 qh @+2 (high bit per element position), byte j at
        // +6 holds element j in its lo nibble and element j + 16 in its hi nibble. hd a multiple of 32.
        int w = off % hd;
        const unsigned char* r = (const unsigned char*)c + off / hd * ((hd / 32) * 22);
        for (int i = 0; i < PER / 2; i++) {
            auto elem = [&](int p) -> float {
                int bp = p & 31, j = bp & 15;
                const unsigned char* rb = r + (p >> 5) * 22;
                float d = h2f(*(const u16*)rb);
                unsigned qhw = (unsigned)rb[2] | ((unsigned)rb[3] << 8) | ((unsigned)rb[4] << 16) | ((unsigned)rb[5] << 24);
                int bb = rb[6 + j], clow = bp < 16 ? (bb & 0x0f) : ((bb >> 4) & 0x0f);
                int code = clow | (((qhw >> bp) & 1u) << 4);
                return (float)(code - 16) * d;
            };
            int p = w + 2 * i;
            o[i] = (unsigned)f2h(elem(p)) | ((unsigned)f2h(elem(p + 1)) << 16);
        }
    } else if constexpr (TURBO(M)) {
        // Dequantize to the rotated domain; Q is rotated in attention, so no inverse here.
        int we = off % hd;
        if constexpr (BITS == 3) {
            const unsigned char* r = (const unsigned char*)c + off / hd * (3 * hd / 8 + 2 * ((hd + 127) / 128));
            float norm = h2f(*(const u16*)(r + 3 * hd / 8 + 2 * (we >> 7)));
            for (int i = 0; i < PER / 2; i++) {
                int a = we + 2 * i, b = a + 1;
                int q0 = ((r[a / 4] >> (2 * (a & 3))) & 3) | (((r[hd / 4 + a / 8] >> (a & 7)) & 1) << 2);
                int q1 = ((r[b / 4] >> (2 * (b & 3))) & 3) | (((r[hd / 4 + b / 8] >> (b & 7)) & 1) << 2);
                o[i] = (unsigned)f2h(tq_centroid<BITS>(q0) * norm) | ((unsigned)f2h(tq_centroid<BITS>(q1) * norm) << 16);
            }
        } else {
            const unsigned char* r = (const unsigned char*)c + off / hd * (hd / 2 + hd / 16);
            float norm = h2f(*(const u16*)(r + hd / 2 + 2 * (we >> 7)));
            for (int i = 0; i < PER / 2; i++) {
                unsigned b = r[we / 2 + i];
                int q0 = b & 15, q1 = b >> 4;
                o[i] = (unsigned)f2h(tq_centroid<BITS>(q0) * norm) | ((unsigned)f2h(tq_centroid<BITS>(q1) * norm) << 16);
            }
        }
    } else if constexpr (M == 3) {
        int w = off % hd;
        const unsigned char* r = (const unsigned char*)c + off / hd * (3 * hd / 8);
        float d = h2f(*(const u16*)(r + hd / 4 + 2 * (w / 32)));
        float mn = h2f(*(const u16*)(r + hd / 4 + hd / 16 + 2 * (w / 32)));
        for (int i = 0; i < PER / 2; i++) {
            int wi = w + 2 * i;
            unsigned b = r[wi / 4];
            int s = (b >> (2 * (wi & 2))) & 15;
            int q0 = s & 3, q1 = s >> 2;
            o[i] = (unsigned)f2h(fmaf((float)q0, d, mn)) | ((unsigned)f2h(fmaf((float)q1, d, mn)) << 16);
        }
    } else if constexpr (M == 2) {
        int w = off % hd;
        const unsigned char* r = (const unsigned char*)c + off / hd * (hd / 2 + hd / 16);
        float d = h2f(*(const u16*)(r + hd / 2 + 2 * (w / 32)));
        for (int i = 0; i < PER / 2; i++) {
            unsigned b = r[w / 2 + i];
            int q0 = (int)(b & 15u) - 8, q1 = (int)(b >> 4) - 8;
            o[i] = (unsigned)f2h((float)q0 * d) | ((unsigned)f2h((float)q1 * d) << 16);
        }
    } else if constexpr (M == 1) {
        int w = off % hd;
        const char* r = (const char*)c + off / hd * (hd + hd / 16);
        unsigned d = *(const u16*)(r + hd + 2 * (w / 32)) * 0x10001u;  // scale in both halves
        // Byte q (flipped to q + 128) under exponent byte 0x64 is the f16 1024 + q + 128; minus 1152 gives q exactly, and
        // q * d rounded once to f16 equals f2h((float)q * d).
        auto deq = [&](unsigned x, unsigned sel) {
            unsigned h = __byte_perm(x ^ 0x80808080u, 0x64646464u, sel), r;
#if STRATA_HIP
            // Same two f16 lanes without <hip_fp16.h>: a 2-element _Float16 vector (the ISA's packed f16 sub/mul).
            typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
            unsigned c64 = 0x64806480u;
            f16x2 hh = *(f16x2*)&h, cc = *(f16x2*)&c64, dd = *(f16x2*)&d, rr;
            rr[0] = (hh[0] - cc[0]) * dd[0];
            rr[1] = (hh[1] - cc[1]) * dd[1];
            r = *(unsigned*)&rr;
#else
            asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(h) : "r"(h), "r"(0x64806480u));
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(h), "r"(d));
#endif
            return r;
        };
        if (PER % 8 == 0 && hd % 128 == 0) {  // rows 8-byte aligned
            for (int i = 0; i < PER / 8; i++) {
                uint2 x = ((const uint2*)(r + w))[i];
                o[4 * i] = deq(x.x, 0x4140); o[4 * i + 1] = deq(x.x, 0x4342); o[4 * i + 2] = deq(x.y, 0x4140); o[4 * i + 3] = deq(x.y, 0x4342);
            }
        } else if constexpr (PER % 4 == 0) {
            for (int i = 0; i < PER / 4; i++) {
                unsigned x = ((const unsigned*)(r + w))[i];
                o[2 * i] = deq(x, 0x4140); o[2 * i + 1] = deq(x, 0x4342);
            }
        } else {
            for (int i = 0; i < PER / 2; i++) o[i] = deq(*(const u16*)(r + w + 2 * i), 0x4140);
        }
    } else {
        ldh_raw<PER>(c + off, o);
    }
}
// f16 value d of words loaded by ldh_raw.
__device__ __forceinline__ float hraw(const unsigned* r, int d) { return h2f((u16)(r[d >> 1] >> (16 * (d & 1)))); }

// Sum v[0 .. N) over the warp; lane l returns the sum of v[l / (32 / N)]. Lanes trade halves of v instead of
// reducing each value alone: 31 shuffles for N = 32 instead of 160. Recursion on the half size S keeps every
// index constant, so v stays in registers.
#if STRATA_HIP
template <int O> __device__ __forceinline__ float xor_sum_down(float r) {
    if constexpr (O >= 1) { r += xor_lanes<O>(r); return xor_sum_down<O / 2>(r); }
    return r;
}
#endif
template <int N, int S = N / 2> __device__ __forceinline__ float warp_sum_scatter(float* v) {
    if constexpr (S >= 1) {
        bool hi = threadIdx.x & (S * 32 / N);
#pragma unroll
        for (int i = 0; i < S; i++) {
            const float vi = v[i], vs = v[i + S], keep = hi ? vs : vi, send = hi ? vi : vs;
#if STRATA_HIP
            v[i] = keep + xor_lanes<S * 32 / N>(send);
#else
            v[i] = keep + __shfl_xor_sync(0xffffffff, send, S * 32 / N);
#endif
        }
        return warp_sum_scatter<N, S / 2>(v);
    } else {
        float r = v[0];
#if STRATA_HIP
        return xor_sum_down<16 / N>(r);
#else
#pragma unroll
        for (int o = 16 / N; o >= 1; o /= 2) r += __shfl_xor_sync(0xffffffff, r, o);
        return r;
#endif
    }
}

// --llama-numerics decode attention, as llama.cpp's CPU flash_attn_ext_f16_one_chunk computes it: q rounded to f16,
// positions in order, the V accumulator rounded to f16 after every scale and add. The KV length is padded to 256 and,
// from 512 on, split into LLAMA_NTH equal chunks (one per CPU thread) merged in f32; split s of the grid takes chunk s.
// Slow (one position at a time); for parity runs only.
#define LLAMA_NTH 6
__device__ __forceinline__ float rh(float x) { return h2f(f2h(x)); }

// Scalar KV element load matching GLSL ldkv(): value w (0 <= w < hd) of cache row `row`, hd values a row.
template <int M, int BITS = TQ_KBITS> __device__ __forceinline__ float ldkv1_at(const u16* c, size_t row, unsigned w, int hd) {
    if constexpr (M == 7) {
        // Q5_0: value (code - 16) * d with code = low-nibble of the byte holding this element + its high bit from u32 qh.
        const unsigned char* r = (const unsigned char*)c + row * ((hd / 32) * 22);
        int bp = w & 31, j = bp & 15;
        const unsigned char* rb = r + (w >> 5) * 22;
        float d = h2f(*(const u16*)rb);
        unsigned qhw = (unsigned)rb[2] | ((unsigned)rb[3] << 8) | ((unsigned)rb[4] << 16) | ((unsigned)rb[5] << 24);
        int bb = rb[6 + j], clow = bp < 16 ? (bb & 0x0f) : ((bb >> 4) & 0x0f);
        int code = clow | (((qhw >> bp) & 1u) << 4);
        return rh((float)(code - 16) * d);
    } else if constexpr (TURBO(M)) {
        if constexpr (BITS == 3) {
            const unsigned char* r = (const unsigned char*)c + row * (3 * hd / 8 + 2 * ((hd + 127) / 128));
            float norm = h2f(*(const u16*)(r + 3 * hd / 8 + 2 * (w >> 7)));
            int q = ((r[w / 4] >> (2 * (w & 3))) & 3) | (((r[hd / 4 + w / 8] >> (w & 7)) & 1) << 2);
            return rh(tq_centroid<BITS>(q) * norm);
        } else {
            const unsigned char* r = (const unsigned char*)c + row * (hd / 2 + hd / 16);
            float norm = h2f(*(const u16*)(r + hd / 2 + 2 * (w >> 7)));
            unsigned b = r[w / 2];
            int q = (w & 1) == 0 ? (int)(b & 15u) : (int)(b >> 4);
            return rh(tq_centroid<BITS>(q) * norm);
        }
    } else if constexpr (M == 3) {
        const unsigned char* r = (const unsigned char*)c + row * (3 * hd / 8);
        unsigned b = r[w / 4];
        float d = h2f(*(const u16*)(r + hd / 4 + 2 * (w / 32)));
        float mn = h2f(*(const u16*)(r + hd / 4 + hd / 16 + 2 * (w / 32)));
        int q = (b >> (2 * (w & 3))) & 3;
        return rh(fmaf((float)q, d, mn));
    } else if constexpr (M == 2) {
        const unsigned char* r = (const unsigned char*)c + row * (hd / 2 + hd / 16);
        unsigned b = r[w / 2];
        float d = h2f(*(const u16*)(r + hd / 2 + 2 * (w / 32)));
        int q = (int)((w & 1) == 0 ? (b & 15u) : (b >> 4)) - 8;
        return rh((float)q * d);
    } else if constexpr (M == 1) {
        const signed char* r = (const signed char*)c + row * (hd + hd / 16);
        float d = h2f(*(const u16*)(r + hd + 2 * (w / 32)));
        return rh((float)r[w] * d);
    } else {
        return h2f(c[row * hd + w]);
    }
}
// The same value by its flat offset. On a quantized cache that is `off / hd` and `off % hd`, a division by the runtime
// hd for every value (the card has no integer divide), so a kernel that walks the rows calls ldkv1_at: ink_attn on a
// q4 cache took 2.03 ms a launch at 29k positions through this one and takes 0.98 (24 heads on 8, RTX 3060 Ti).
template <int M, int BITS = TQ_KBITS> __device__ __forceinline__ float ldkv1(const u16* c, size_t off, int hd) {
    if constexpr (M == 0) return h2f(c[off]);
    else return ldkv1_at<M, BITS>(c, off / hd, (unsigned)(off % hd), hd);
}

// One block of 128 per (row, tok) of w values (w at most 128, w % 32 == 0 when a side is quantized and dst != 0).
#if TURBO(K_MODE) || TURBO(V_MODE)
template <int BITS> __device__ __forceinline__ void ink_tq_store(u16* dst, size_t dat, int t, int w, float v, float* tq, float norm, bool active) {
    tq[t] = v;
    __syncthreads();
    if (t < 32) {
        if (w == 64) {  // one WHT-64 block: two dims per lane
            float2 q = make_float2(tq[2*t], tq[2*t+1]);
            tq_wht2(q, t, false);
            tq[2*t]=q.x; tq[2*t+1]=q.y;
        } else if (w == 128) {  // one WHT-128 block: four dims per lane
            float4 q = make_float4(tq[4*t], tq[4*t+1], tq[4*t+2], tq[4*t+3]);
            tq_wht4(q, t, false);
            tq[4*t]=q.x; tq[4*t+1]=q.y; tq[4*t+2]=q.z; tq[4*t+3]=q.w;
        }
        // w < 64 has no WHT group: ink_attn leaves Q unrotated for it too.
    }
    __syncthreads();
    kv_put_tq<BITS>(dst, dat, w, tq[t], norm, active);
}
#endif
extern "C" __global__ void ink_clip(float* x, const float* scale, int w, float thr, float eps, float mul, u16* dst,
                                     int dst_at0, int dst_ring, int pos0, float log_alpha, float log_floor, const int* pos_ptr) {
#if TURBO(K_MODE) || TURBO(V_MODE)
    __shared__ float tq[128];
#endif
    int t = threadIdx.x, row = blockIdx.x, tok = blockIdx.y, rows = gridDim.x;
    size_t at = ((size_t)tok * rows + row) * w + t, sc_at = (size_t)row * w + t;
    float v = 0.f;
    if (t < w) { v = x[at]; if (scale) v *= scale[sc_at]; }
    float ss = block_sum(v * v);
    int eff_pos0 = pos_ptr ? *pos_ptr : pos0;
    int eff_dst_at0 = pos_ptr ? (eff_pos0 % dst_ring) : dst_at0;
    float eff_mul = mul;
    if (log_alpha != 0.f) eff_mul *= 1.f + log_alpha * logf(fmaxf((float)(eff_pos0 + tok + 1) / log_floor, 1.f));
    float f = (thr > 0.f ? fminf(thr / (sqrtf(ss) + 1e-6f), 1.f) : 1.f / sqrtf(ss / (float)w + eps)) * eff_mul;
    if (t < w) { v *= f; x[at] = v; }
    if (dst) {
        size_t dst_pos = (size_t)((eff_dst_at0 + tok) % dst_ring);
        size_t dat = (dst_pos * rows + row) * w + t;
        bool active = t < w;
        // thr > 0 selects the K clip, otherwise the V clip; each half has its own cache mode.
        // Turbo lanes past w still join the group reduction (it has block barriers) but write nothing.
        if (thr > 0.f) {
#if TURBO(K_MODE)
            ink_tq_store<TQ_KBITS>(dst, dat, t, w, v, tq, sqrtf(ss) * f, active);
#else
            if (active) kv_store_one<K_MODE, TQ_KBITS>(dst, dat, w, v, 1.0f);
#endif
        } else {
#if TURBO(V_MODE)
            ink_tq_store<TQ_VBITS>(dst, dat, t, w, v, tq, sqrtf(ss) * f, active);
#else
            if (active) kv_store_one<V_MODE, TQ_VBITS>(dst, dat, w, v, 1.0f);
#endif
        }
    }
}

// Paged clip + store: the paged half of `ink_clip`. The same clip (block-sum norm + the log-alpha position scaling) +
// the in-place write-back of the clipped value, but the KV row is resolved through the page table instead of a
// contiguous ring: the cell this token writes is `pos0 + tok`, its page's pool slot is `page_table[page]` (>= 0, the
// written cells' pages are resident by `prepare`), so the value offset is `(phys * rows + row) * w + t` with
// `phys = slot * page_size + within` ‒ the same `(phys * nkv + kh) * hd + col` the paged attention kernels read, so
// `kv_store_one` writes the bytes `ldkv1_at` reads back. `which` selects the K (0) or V (1) cache half. Supports
// KV_MODE 0/1/2/3 (f16/q8/q4/q2); the turbo modes' rotation is not in here yet.
extern "C" __global__ void ink_clip_paged(float* x, const float* scale, int w, float thr, float eps, float mul,
                                          u16* dst, const int* page_table, int pos0, float log_alpha, float log_floor,
                                          int which, const int* pos_ptr, int page_size) {
    int t = threadIdx.x, row = blockIdx.x, tok = blockIdx.y, rows = gridDim.x;
    size_t at = ((size_t)tok * rows + row) * w + t, sc_at = (size_t)row * w + t;
    float v = 0.f;
    if (t < w) { v = x[at]; if (scale) v *= scale[sc_at]; }
    float ss = block_sum(v * v);
    int eff_pos0 = pos_ptr ? *pos_ptr : pos0;
    float eff_mul = mul;
    if (log_alpha != 0.f) eff_mul *= 1.f + log_alpha * logf(fmaxf((float)(eff_pos0 + tok + 1) / log_floor, 1.f));
    float f = (thr > 0.f ? fminf(thr / (sqrtf(ss) + 1e-6f), 1.f) : 1.f / sqrtf(ss / (float)w + eps)) * eff_mul;
    if (t < w) { v *= f; x[at] = v; }
    if (dst) {
        // The cell this token writes, its page's pool slot through the page table, + the physical row in the pool.
        int cell = eff_pos0 + tok;
        int page = cell / page_size, within = cell % page_size;
        int slot = page_table[page];
        int phys = slot * page_size + within;   // the written cells' pages are resident (slot >= 0)
        size_t dat = ((size_t)phys * rows + row) * w + t;
        bool active = t < w;
        // mode < 4 (f16/q8/q4/q2): kv_store_one quantizes + stores the clipped value; turbo is not in here yet.
        if (which == 0) {
            if (active) kv_store_one<K_MODE, TQ_KBITS>(dst, dat, w, v, 1.0f);
        } else {
            if (active) kv_store_one<V_MODE, TQ_VBITS>(dst, dat, w, v, 1.0f);
        }
    }
}

// Attention of one token in two launches. Supports KV_MODE 0/1/2/3 via ldkv1_at().
template <int HEAD>
__device__ __forceinline__ void ink_attn_scalar(const float* q, const float* r, const float* sink, const u16* k, const u16* v,
        const float* bias, float* sc, int rows, int at, int ring, int nkv, int runtime_hd, int nr, int ext, const int* pos_ptr) {
    const int hd = HEAD == 0 ? runtime_hd : HEAD;
    __shared__ float qs[128], ps[64], acc[128];
    int h = blockIdx.x, kh = h / (gridDim.x / nkv), t = threadIdx.x, lane = t & 31;
    if (pos_ptr) {
        int pos = *pos_ptr;
        rows = min(pos + 1, ring);
        at = pos % ring;
    }
    int i0 = blockIdx.y * 64, n = i0 < rows ? min(64, rows - i0) : 0;
    if (t < hd) qs[t] = q[h * hd + t];
    __syncthreads();
#if TURBO(K_MODE)
    // Rotate Q into the KV domain; the scores below are <R q, R k> = <q, k>.
    for (int g = 0; g < hd / 128; g++) {
        int base = g * 128 + 4 * t;
        if (t < 32) {
            float4 v = make_float4(qs[base], qs[base+1], qs[base+2], qs[base+3]);
            tq_wht4(v, t, false);
            qs[base]=v.x; qs[base+1]=v.y; qs[base+2]=v.z; qs[base+3]=v.w;
        }
    }
    if (hd == 64 && t < 32) { float2 v = make_float2(qs[2*t], qs[2*t+1]); tq_wht2(v, t, false); qs[2*t]=v.x; qs[2*t+1]=v.y; }
    __syncthreads();
#endif
    // Keep the runtime scale calculation when the head stride is specialized.
    float scale = 1.f / sqrtf((float)runtime_hd);
    for (int j = t >> 5; j < n; j += 4) {
        int i = i0 + j, dist = at - i < 0 ? at - i + rows : at - i;
        size_t kr = (size_t)i * nkv + kh;  // the cache row of this key and head: no division a value to find it
        float d = 0.f;
        for (int c = lane; c < hd; c += 32) d += qs[c] * ldkv1_at<K_MODE, TQ_KBITS>(k, kr, c, hd);
        d *= scale;
        if (dist < ext) for (int c = lane; c < nr; c += 32) d += r[h * nr + c] * bias[dist * nr + c];
        d = warp_sum(d);
        if (lane == 0) ps[j] = d - sink[h];
    }
    __syncthreads();
    float mx = -3.0e38f;
    for (int j = 0; j < n; j++) mx = fmaxf(mx, ps[j]);
    __syncthreads();
    if (t < n) ps[t] = expf(ps[t] - mx);
    __syncthreads();
    int c = t % hd, parts = 128 / hd;
    float a = 0.f;
    size_t vr = (size_t)(i0 + t / hd) * nkv + kh;  // the cache row of this thread's first key; its next key is parts keys on
    for (int j = t / hd; j < n; j += parts, vr += parts * nkv) a += ps[j] * ldkv1_at<V_MODE, TQ_VBITS>(v, vr, c, hd);
    acc[t] = a;
    __syncthreads();
    float* o = sc + ((size_t)h * gridDim.y + blockIdx.y) * (hd + 2);
#if TURBO(V_MODE)
    if (t < hd) {
        float s = 0.f;
        for (int p = 0; p < parts; p++) s += acc[p * hd + t];
        acc[t] = s;
    }
    __syncthreads();
    // Only the attention output is inverse-rotated: one WHT per 128-value group instead of one per KV load.
    // The unrotated copy must not overwrite the rotated output for lanes that did not take part in the WHT.
    if (hd >= 128) {
        for (int g = 0; g < hd / 128; g++) {
            int base = g * 128 + 4 * t;
            if (t < 32) {
                float4 v = make_float4(acc[base], acc[base+1], acc[base+2], acc[base+3]);
                tq_wht4(v, t, true);
                o[2+base]=v.x; o[2+base+1]=v.y; o[2+base+2]=v.z; o[2+base+3]=v.w;
            }
        }
    } else if (hd == 64 && t < 32) { float2 v = make_float2(acc[2*t], acc[2*t+1]); tq_wht2(v, t, true); o[2+2*t]=v.x; o[2+2*t+1]=v.y; }
    else if (t < hd) o[2 + t] = acc[t];
#else
    if (t < hd) {
        float s = 0.f;
        for (int p = 0; p < parts; p++) s += acc[p * hd + t];
        o[2 + t] = s;
    }
#endif
    if (t == 0) {
        float z = 0.f;
        for (int j = 0; j < n; j++) z += ps[j];
        o[0] = mx;
        o[1] = z;
    }
}

extern "C" __global__ void ink_attn(const float* q, const float* r, const float* sink, const u16* k, const u16* v,
        const float* bias, float* sc, int rows, int at, int ring, int nkv, int hd, int nr, int ext, const int* pos_ptr) {
    ink_attn_scalar<0>(q, r, sink, k, v, bias, sc, rows, at, ring, nkv, hd, nr, ext, pos_ptr);
}

#if K_MODE == 1 && V_MODE == 1
extern "C" __global__ void ink_attn_q8_hd128(const float* q, const float* r, const float* sink, const u16* k, const u16* v,
        const float* bias, float* sc, int rows, int at, int ring, int nkv, int hd, int nr, int ext, const int* pos_ptr) {
    ink_attn_scalar<128>(q, r, sink, k, v, bias, sc, rows, at, ring, nkv, hd, nr, ext, pos_ptr);
}
#endif

// Resolve the cache row of kv head `kh` at logical position `logical` through the paged KV page table: a resident
// page's row is in the device pool at physical position `slot * page_size + within`, a streamed page's in the layer's
// ring slot at `(-1 - slot) * page_size + within`. `table[page]` is >= 0 for a pool slot and `-1 - ring` for a
// streamed ring page (the fork's encoding, see KvBus::page_table); an absent page (i32::MIN) must not be attended, so
// the host only ever points this at resident or streamed pages. Returns the u16* of the row's start, in the cache
// mode's row format, for ldkv1_at to read with row 0; `row_bytes` is the mode's bytes per row (q8: hd + hd / 16).
__device__ __forceinline__ const u16* paged_kv_row(const u16* pool, const u16* ring, const int* table,
        int logical, int kh, int nkv, int page_size, int row_bytes) {
    int page = logical / page_size;
    int within = logical % page_size;
    int slot = table[page];
    // An absent page is marked with the int minimum (i32::MIN on the host) + must not be attended. Guard it so a stray
    // entry cannot overflow `-1 - slot` (signed-overflow UB) or compute a wild pointer: `slot < -2147483647` is exactly
    // that marker (the only int below it), clamped to page 0, which is in bounds.
    int slot_page = slot >= 0 ? slot : (slot < -2147483647 ? 0 : -1 - slot);
    int phys = slot_page * page_size + within;
    const unsigned char* base = (const unsigned char*)(slot >= 0 ? pool : ring);
    return (const u16*)(base + ((size_t)phys * nkv + kh) * (size_t)row_bytes);
}

// Paged decode attention: the two-launch attention of `ink_attn`, but its K/V rows are resolved through a page table
// instead of a contiguous ring. A resident page's rows are in the device pool, a streamed page's in the layer's ring
// slot, and `page_table[logical / page_size]` says where (>= 0 a pool slot, < 0 `-1 - ring` a ring-slot page). This is
// the decode kernel of the paged KV stream (a ubatch up to decode_max_tokens): one query token per head, the keys
// resolved a page at a time, with the online softmax and the partials exactly as `ink_attn`'s, so `ink_attn_merge`
// combines them unchanged. Logit q.k / sqrt(hd) + r.bias[pos - i] (distance < `ext`) - sink. `sc`:
// `nh * rows.div_ceil(64) * (hd + 2)` floats (mx, z, weighted V sum per (head, chunk)). Reads K/V mode < 4 (f16/q8);
// the turbo modes' inverse-rotation path is not in here yet.
extern "C" __global__ void ink_attn_paged(const float* q, const float* r, const float* sink,
        const u16* pool_k, const u16* pool_v, const u16* ring_k, const u16* ring_v, const int* page_table,
        const float* bias, float* sc, int rows, int pos, int nkv, int hd, int nr, int ext,
        int page_size, int k_row, int v_row) {
    __shared__ float qs[128], ps[64], acc[128];
    int h = blockIdx.x, kh = h / (gridDim.x / nkv), t = threadIdx.x, lane = t & 31;
    int i0 = blockIdx.y * 64, n = i0 < rows ? min(64, rows - i0) : 0;
    if (t < hd) qs[t] = q[h * hd + t];
    __syncthreads();
    float scale = 1.f / sqrtf((float)hd);
    for (int j = t >> 5; j < n; j += 4) {
        int i = i0 + j, dist = pos - i;
        const u16* krow = paged_kv_row(pool_k, ring_k, page_table, i, kh, nkv, page_size, k_row);
        float d = 0.f;
        for (int c = lane; c < hd; c += 32) d += qs[c] * ldkv1_at<K_MODE, TQ_KBITS>(krow, 0, c, hd);
        d *= scale;
        if (dist >= 0 && dist < ext) for (int c = lane; c < nr; c += 32) d += r[h * nr + c] * bias[dist * nr + c];
        d = warp_sum(d);
        if (lane == 0) ps[j] = d - sink[h];
    }
    __syncthreads();
    float mx = -3.0e38f;
    for (int j = 0; j < n; j++) mx = fmaxf(mx, ps[j]);
    __syncthreads();
    if (t < n) ps[t] = expf(ps[t] - mx);
    __syncthreads();
    int c = t % hd, parts = 128 / hd;
    float a = 0.f;
    for (int j = t / hd; j < n; j += parts) {
        const u16* vrow = paged_kv_row(pool_v, ring_v, page_table, i0 + j, kh, nkv, page_size, v_row);
        a += ps[j] * ldkv1_at<V_MODE, TQ_VBITS>(vrow, 0, c, hd);
    }
    acc[t] = a;
    __syncthreads();
    float* o = sc + ((size_t)h * gridDim.y + blockIdx.y) * (hd + 2);
    if (t < hd) {
        float s = 0.f;
        for (int p = 0; p < parts; p++) s += acc[p * hd + t];
        o[2 + t] = s;
    }
    if (t == 0) {
        float z = 0.f;
        for (int j = 0; j < n; j++) z += ps[j];
        o[0] = mx;
        o[1] = z;
    }
}

#if KV_MODE == 0
// Decode attention for head_dim 128, one query per head, restructured for bandwidth. A 128-thread block owns 128 key
// positions and stages their K rows in shared memory with coalesced 16-byte loads; lane i of warp w scores key
// 32w + i with sixteen 16-byte loads and 128 FMAs, so there is no shuffle per key (one block max and one block sum
// per 128 keys), and V is read 8 bytes a lane, one key at a time, which is coalesced as it is. The kernel above walks
// one key at a time through ldkv1 (a 2-byte load per lane per element) and reads K/V at about 95 GB/s of the card's
// 360: 8.4 ms a token at 24.5k positions, and most of the 21 ms it takes at 200k.
extern "C" __global__ void __launch_bounds__(128) ink_attn_128(const float* q, const float* r, const float* sink,
        const u16* k, const u16* v, const float* bias, float* sc, int rows, int at, int ring, int nkv, int hd,
        int nr, int ext, const int* pos_ptr) {
    constexpr int HD = 128, PQ = HD + 8;
    __shared__ __align__(16) float qs[HD], rs[32], lg[128], ac[4][HD];
    __shared__ __align__(16) u16 ks[128 * PQ];
    int h = blockIdx.x, kh = h / (gridDim.x / nkv), kw = nkv * HD;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (pos_ptr) { int pos = *pos_ptr; rows = min(pos + 1, ring); at = pos % ring; }
    int i0 = blockIdx.y * 128, n = i0 < rows ? min(128, rows - i0) : 0;
    float* o = sc + ((size_t)h * gridDim.y + blockIdx.y) * (HD + 2);
    if (n == 0) {  // a chunk past the keys: a neutral partial for the merge (exp(-3e38) is 0)
        if (tid < HD) o[2 + tid] = 0.f;
        if (tid == 0) { o[0] = -3.0e38f; o[1] = 0.f; }
        return;
    }
    if (tid < HD) qs[tid] = q[h * HD + tid] * rsqrtf((float)HD);
    if (tid < nr) rs[tid] = r[h * nr + tid];
    for (int i = tid; i < 128 * 16; i += 128) {
        int row = i >> 4, part = i & 15;
        uint4 x = make_uint4(0u, 0u, 0u, 0u);
        if (row < n) x = *(const uint4*)(k + (size_t)(i0 + row) * kw + kh * HD + part * 8);
        *(uint4*)(ks + row * PQ + part * 8) = x;
    }
    __syncthreads();
    int i = i0 + warp * 32 + lane;
    float l = -3.0e38f;
    if (i < i0 + n) {
        const u16* kr = ks + (warp * 32 + lane) * PQ;
        float d = 0.f;
        for (int m = 0; m < HD / 8; m++) {
            uint4 w = *(const uint4*)(kr + 8 * m);
            float2 a = ink_h2f2(w.x), b = ink_h2f2(w.y), c = ink_h2f2(w.z), e = ink_h2f2(w.w);
            d += qs[8 * m + 0] * a.x + qs[8 * m + 1] * a.y + qs[8 * m + 2] * b.x + qs[8 * m + 3] * b.y
               + qs[8 * m + 4] * c.x + qs[8 * m + 5] * c.y + qs[8 * m + 6] * e.x + qs[8 * m + 7] * e.y;
        }
        int dist = at - i; if (dist < 0) dist += rows;
        if (dist < ext) for (int c = 0; c < nr; c++) d += rs[c] * bias[(size_t)dist * nr + c];
        l = d - sink[h];
    }
    float mx = block_max(l);
    float p = i < i0 + n ? expf(l - mx) : 0.f;
    lg[tid] = p;
    float z = block_sum(p);
    __syncthreads();
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int j = warp; j < n; j += 4) {
        float pj = lg[j];
        uint2 vw = *(const uint2*)(v + (size_t)(i0 + j) * kw + kh * HD + 4 * lane);
        float2 v01 = ink_h2f2(vw.x), v23 = ink_h2f2(vw.y);
        a0 += pj * v01.x; a1 += pj * v01.y; a2 += pj * v23.x; a3 += pj * v23.y;
    }
    *(float4*)&ac[warp][4 * lane] = make_float4(a0, a1, a2, a3);
    __syncthreads();
    if (tid < HD) o[2 + tid] = ac[0][tid] + ac[1][tid] + ac[2][tid] + ac[3][tid];
    if (tid == 0) { o[0] = mx; o[1] = z; }
}
#else
// A quantized KV cache keeps the scalar kernel: this entry point is never selected (see ink_attn in cuda/mod.rs).
extern "C" __global__ void __launch_bounds__(128) ink_attn_128(const float*, const float*, const float*, const u16*,
        const u16*, const float*, float*, int, int, int, int, int, int, int, const int*) { __trap(); }
#endif

#if K_MODE <= 1 && V_MODE <= 1
// ink_attn_128 with the GQA group combined: the three query heads that share a KV head (nh = 3 nkv) run in one
// block, so each K chunk is staged and each V chunk is walked once per block instead of three times. Per-head
// scores, softmax and PV keep the exact operation order of the per-head kernel. K and V may each be f16 or q8
// (K_MODE/V_MODE 0/1, any mix): a q8 row is 136 B (128 int8 values, four f16 scales per 32 values), staged
// padded to 144 B, and every value is dequantized as rh(q * scale), exactly what ldkv1_at gives.
extern "C" __global__ void __launch_bounds__(128) ink_attn_128_g3(const float* q, const float* r, const float* sink,
        const u16* k, const u16* v, const float* bias, float* sc, int rows, int at, int ring, int nkv, int hd,
        int nr, int ext, const int* pos_ptr) {
    constexpr int HD = 128, PQ = HD + 8, G = 3;
    // A q8 row: 128 signed-byte values + four f16 block scales = 136 B; the staged row pads to 144 B (PK words).
    constexpr int KB = HD + HD / 16, PK = (KB + 8) / 2;
    __shared__ __align__(16) float qs[G * HD], rs[G * 32], lg[G * 128], ac[G][4][HD];
    __shared__ __align__(16) u16 ks[64 * (K_MODE == 1 ? PK : PQ)];
    int h0 = blockIdx.x * G;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (pos_ptr) { int pos = *pos_ptr; rows = min(pos + 1, ring); at = pos % ring; }
    int i0 = blockIdx.y * 128, n = i0 < rows ? min(128, rows - i0) : 0;
    if (n == 0) {  // a chunk past the keys: neutral partials for the merge (exp(-3e38) is 0)
        for (int g = 0; g < G; g++) {
            float* o = sc + ((size_t)(h0 + g) * gridDim.y + blockIdx.y) * (HD + 2);
            if (tid < HD) o[2 + tid] = 0.f;
            if (tid == 0) { o[0] = -3.0e38f; o[1] = 0.f; }
        }
        return;
    }
    for (int g = 0; g < G; g++) {
        if (tid < HD) qs[g * HD + tid] = q[(h0 + g) * HD + tid] * rsqrtf((float)HD);
        if (tid < nr) rs[g * 32 + tid] = r[(h0 + g) * nr + tid];
    }
    int i = i0 + warp * 32 + lane;
    bool live = i < i0 + n;
    // Two phases of 64 rows: warps 0-1 stage and score the chunk's first half, warps 2-3 the second, each warp
    // reading only rows it staged itself (a warp barrier publishes them). The tile holds 64 rows instead of 128,
    // which halves shared memory to ~28 KiB: two blocks live per CU, and their eight waves hide the load latencies
    // that a single block leaves fully exposed.
    float d[G];
#pragma unroll
    for (int g = 0; g < G; g++) d[g] = live ? 0.f : -3.0e38f;
    __syncthreads();  // qs/rs staged by all four warps must be visible before any warp's QK
#pragma unroll
    for (int ph = 0; ph < 2; ph++) {
        if ((warp >> 1) == ph) {
            if constexpr (K_MODE == 0) {
                // Loads in batches of four: each round issues four outstanding global loads before the shared
                // stores consume them, so the DRAM latency overlaps instead of serializing per row.
                int kw = nkv * HD;
#pragma unroll
                for (int b = 0; b < 8; b++) {
                    uint4 x[4]; int rr[4], pp[4];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        int s2 = lane + 32 * (b * 4 + j), row = s2 >> 4, part = s2 & 15, key = ph * 64 + row;
                        rr[j] = row; pp[j] = part;
                        x[j] = key < n ? *(const uint4*)(k + (size_t)(i0 + key) * kw + blockIdx.x * HD + part * 8)
                                       : make_uint4(0u, 0u, 0u, 0u);
                    }
#pragma unroll
                    for (int j = 0; j < 4; j++) *(uint4*)(ks + rr[j] * PQ + pp[j] * 8) = x[j];
                }
            } else if (n == 128) {
                // A full chunk: all 64 rows are live, so only the slots past the 1088 units of the tile guard.
#pragma unroll
                for (int b = 0; b < 9; b++) {
                    uint2 x[4]; int rr[4], pp[4];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        int s2 = lane + 32 * (b * 4 + j), row = s2 / 17, part = s2 - row * 17;
                        rr[j] = row; pp[j] = part;
                        x[j] = s2 < 64 * 17 ? *(const uint2*)((const unsigned char*)k + ((size_t)(i0 + ph * 64 + row) * nkv + blockIdx.x) * KB + part * 8)
                                            : make_uint2(0u, 0u);
                    }
#pragma unroll
                    for (int j = 0; j < 4; j++) if (rr[j] < 64) *(uint2*)(ks + rr[j] * PK + pp[j] * 4) = x[j];
                }
            } else {
                // q8 rows stage as 17 eight-byte units: 16 value units, then one holding the four f16 scales.
#pragma unroll
                for (int b = 0; b < 9; b++) {
                    uint2 x[4]; int rr[4], pp[4]; bool ok[4];
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        int s2 = lane + 32 * (b * 4 + j), row = s2 / 17, part = s2 - row * 17, key = ph * 64 + row;
                        ok[j] = s2 < 64 * 17 && key < n;
                        rr[j] = row; pp[j] = part;
                        x[j] = ok[j] ? *(const uint2*)((const unsigned char*)k + ((size_t)(i0 + key) * nkv + blockIdx.x) * KB + part * 8)
                                     : make_uint2(0u, 0u);
                    }
#pragma unroll
                    for (int j = 0; j < 4; j++) if (rr[j] < 64) *(uint2*)(ks + rr[j] * PK + pp[j] * 4) = x[j];
                }
            }
            __syncwarp();
            if (live) {
                if constexpr (K_MODE == 0) {
                    const u16* kr = ks + ((warp & 1) * 32 + lane) * PQ;
                    for (int m = 0; m < HD / 8; m++) {
                        uint4 w = *(const uint4*)(kr + 8 * m);
                        float2 a = ink_h2f2(w.x), b = ink_h2f2(w.y), c = ink_h2f2(w.z), e = ink_h2f2(w.w);
#pragma unroll
                        for (int g = 0; g < G; g++) {
                            const float* qh = qs + g * HD;
                            d[g] += qh[8 * m + 0] * a.x + qh[8 * m + 1] * a.y + qh[8 * m + 2] * b.x + qh[8 * m + 3] * b.y
                                 + qh[8 * m + 4] * c.x + qh[8 * m + 5] * c.y + qh[8 * m + 6] * e.x + qh[8 * m + 7] * e.y;
                        }
                    }
                } else {
                    const unsigned char* kr = (const unsigned char*)ks + ((warp & 1) * 32 + lane) * (PK * 2);
                    uint4 sw = *(const uint4*)(kr + HD);  // the four block scales of the row in one load
                    float2 sc01 = ink_h2f2(sw.x), sc23 = ink_h2f2(sw.y);
                    float sc[4] = { sc01.x, sc01.y, sc23.x, sc23.y };
#pragma unroll
                    for (int m = 0; m < HD / 16; m++) {
                        uint4 w = *(const uint4*)(kr + 16 * m);  // two eight-value groups
                        float s = sc[m >> 1];
                        unsigned lo = w.x, hi = w.y;
                        float v0 = rh((signed char)(lo & 0xff) * s), v1 = rh((signed char)(lo >> 8 & 0xff) * s),
                              v2 = rh((signed char)(lo >> 16 & 0xff) * s), v3 = rh((signed char)((lo >> 24) & 0xff) * s),
                              v4 = rh((signed char)(hi & 0xff) * s), v5 = rh((signed char)(hi >> 8 & 0xff) * s),
                              v6 = rh((signed char)(hi >> 16 & 0xff) * s), v7 = rh((signed char)((hi >> 24) & 0xff) * s);
#pragma unroll
                        for (int g = 0; g < G; g++) {
                            const float* qh = qs + g * HD;
                            d[g] += qh[16 * m + 0] * v0 + qh[16 * m + 1] * v1 + qh[16 * m + 2] * v2 + qh[16 * m + 3] * v3
                                 + qh[16 * m + 4] * v4 + qh[16 * m + 5] * v5 + qh[16 * m + 6] * v6 + qh[16 * m + 7] * v7;
                        }
                        lo = w.z, hi = w.w;
                        v0 = rh((signed char)(lo & 0xff) * s), v1 = rh((signed char)(lo >> 8 & 0xff) * s),
                        v2 = rh((signed char)(lo >> 16 & 0xff) * s), v3 = rh((signed char)((lo >> 24) & 0xff) * s),
                        v4 = rh((signed char)(hi & 0xff) * s), v5 = rh((signed char)(hi >> 8 & 0xff) * s),
                        v6 = rh((signed char)(hi >> 16 & 0xff) * s), v7 = rh((signed char)((hi >> 24) & 0xff) * s);
#pragma unroll
                        for (int g = 0; g < G; g++) {
                            const float* qh = qs + g * HD;
                            d[g] += qh[16 * m + 8] * v0 + qh[16 * m + 9] * v1 + qh[16 * m + 10] * v2 + qh[16 * m + 11] * v3
                                 + qh[16 * m + 12] * v4 + qh[16 * m + 13] * v5 + qh[16 * m + 14] * v6 + qh[16 * m + 15] * v7;
                        }
                    }
                }
                int dist = at - i; if (dist < 0) dist += rows;
                if (dist < ext) {
                    const float* br = bias + (size_t)dist * nr;
                    for (int c0 = 0; c0 < nr; c0 += 4) {
                        float bv[4];
#pragma unroll
                        for (int q = 0; q < 4; q++) bv[q] = (c0 + q < nr) ? br[c0 + q] : 0.f;
#pragma unroll
                        for (int q = 0; q < 4; q++) {
                            d[0] += rs[c0 + q] * bv[q]; d[1] += rs[32 + c0 + q] * bv[q]; d[2] += rs[64 + c0 + q] * bv[q];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (live) { d[0] -= sink[h0]; d[1] -= sink[h0 + 1]; d[2] -= sink[h0 + 2]; }
    float wmax[G], wsum[G];
#pragma unroll
    for (int g = 0; g < G; g++) wmax[g] = warp_max(d[g]);
    __shared__ __align__(16) float sm[G][2][32];
    __syncthreads();
    if (lane == 0)
        for (int g = 0; g < G; g++) sm[g][0][warp] = wmax[g];
    __syncthreads();
    float mx[G], z[G];
#pragma unroll
    for (int g = 0; g < G; g++) {
        mx[g] = warp_max(lane < 4 ? sm[g][0][lane] : -3.0e38f);
        float p = live ? expf(d[g] - mx[g]) : 0.f;
        lg[g * 128 + tid] = p;
        wsum[g] = warp_sum(p);
    }
    __syncthreads();
    if (lane == 0)
        for (int g = 0; g < G; g++) sm[g][1][warp] = wsum[g];
    __syncthreads();
#pragma unroll
    for (int g = 0; g < G; g++) z[g] = warp_sum(lane < 4 ? sm[g][1][lane] : 0.0f);
    __syncthreads();
    float a0[G], a1[G], a2[G], a3[G];
#pragma unroll
    for (int g = 0; g < G; g++) { a0[g] = 0.f; a1[g] = 0.f; a2[g] = 0.f; a3[g] = 0.f; }
    // Same batching for the V walk: eight row loads in flight before their products run.
    if constexpr (V_MODE == 0) {
        int kw = nkv * HD;
        for (int j0 = warp; j0 < n; j0 += 4 * 8) {
            uint2 vw[8]; int jj[8];
#pragma unroll
            for (int b = 0; b < 8; b++) {
                int j = j0 + b * 4; jj[b] = j;
                vw[b] = j < n ? *(const uint2*)(v + (size_t)(i0 + j) * kw + blockIdx.x * HD + 4 * lane) : make_uint2(0u, 0u);
            }
#pragma unroll
            for (int b = 0; b < 8; b++) {
                int j = jj[b];
                if (j >= n) continue;
                float2 v01 = ink_h2f2(vw[b].x), v23 = ink_h2f2(vw[b].y);
#pragma unroll
                for (int g = 0; g < G; g++) {
                    float pj = lg[g * 128 + j];
                    a0[g] += pj * v01.x; a1[g] += pj * v01.y; a2[g] += pj * v23.x; a3[g] += pj * v23.y;
                }
            }
        }
    } else {
        for (int j0 = warp; j0 < n; j0 += 4 * 8) {
            unsigned vw[8]; float vs[8]; int jj[8];
#pragma unroll
            for (int b = 0; b < 8; b++) {
                int j = j0 + b * 4; jj[b] = j;
                if (j < n) {
                    const unsigned char* vr = (const unsigned char*)v + ((size_t)(i0 + j) * nkv + blockIdx.x) * KB;
                    vw[b] = *(const unsigned*)(vr + 4 * lane);
                    vs[b] = h2f(*(const u16*)(vr + HD + 2 * (lane >> 3)));
                } else { vw[b] = 0u; vs[b] = 0.f; }
            }
#pragma unroll
            for (int b = 0; b < 8; b++) {
                int j = jj[b];
                if (j >= n) continue;
                float v0 = rh((signed char)(vw[b] & 0xff) * vs[b]), v1 = rh((signed char)(vw[b] >> 8 & 0xff) * vs[b]),
                      v2 = rh((signed char)(vw[b] >> 16 & 0xff) * vs[b]), v3 = rh((signed char)((vw[b] >> 24) & 0xff) * vs[b]);
#pragma unroll
                for (int g = 0; g < G; g++) {
                    float pj = lg[g * 128 + j];
                    a0[g] += pj * v0; a1[g] += pj * v1; a2[g] += pj * v2; a3[g] += pj * v3;
                }
            }
        }
    }
#pragma unroll
    for (int g = 0; g < G; g++)
        *(float4*)&ac[g][warp][4 * lane] = make_float4(a0[g], a1[g], a2[g], a3[g]);
    __syncthreads();
#pragma unroll
    for (int g = 0; g < G; g++) {
        float* o = sc + ((size_t)(h0 + g) * gridDim.y + blockIdx.y) * (HD + 2);
        if (tid < HD) o[2 + tid] = ac[g][0][tid] + ac[g][1][tid] + ac[g][2][tid] + ac[g][3][tid];
        if (tid == 0) { o[0] = mx[g]; o[1] = z[g]; }
    }
}
#else
extern "C" __global__ void __launch_bounds__(128) ink_attn_128_g3(const float*, const float*, const float*, const u16*,
        const u16*, const float*, float*, int, int, int, int, int, int, int, const int*) { __trap(); }
#endif

#if K_MODE == 2 && V_MODE == 2
// ink_attn_128 on a q4 cache, whose row of 128 values is 72 bytes: the nibbles, then the four block scales. A 128-thread
// block owns 128 key positions and stages their K rows in shared memory with coalesced 8-byte loads; lane i of warp w
// scores key 32w + i from 4-byte words of 8 nibbles, so there is no shuffle per key, and V is read 2 bytes (4 values) a
// lane, one key at a time. Every value is the f16 ldkv1_at gives (rh of nibble times block scale): the output differs
// from ink_attn's only by the order of the sums. ink_attn reads one nibble a lane a step, with a byte load, a scale
// load and the index arithmetic for each: 0.98 ms a launch at 29k positions (24 heads on 8, RTX 3060 Ti) against
// 0.29 here.
extern "C" __global__ void __launch_bounds__(128) ink_attn_128_q4(const float* q, const float* r, const float* sink,
        const u16* k, const u16* v, const float* bias, float* sc, int rows, int at, int ring, int nkv, int hd,
        int nr, int ext, const int* pos_ptr) {
    constexpr int HD = 128, RB = HD / 2 + HD / 16;
    __shared__ __align__(16) float qs[HD], rs[32], lg[128], ac[4][HD];
    __shared__ __align__(8) unsigned char ks[128 * RB];
    int h = blockIdx.x, kh = h / (gridDim.x / nkv);
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (pos_ptr) { int pos = *pos_ptr; rows = min(pos + 1, ring); at = pos % ring; }
    int i0 = blockIdx.y * 128, n = i0 < rows ? min(128, rows - i0) : 0;
    float* o = sc + ((size_t)h * gridDim.y + blockIdx.y) * (HD + 2);
    if (n == 0) {  // a chunk past the keys: a neutral partial for the merge (exp(-3e38) is 0)
        if (tid < HD) o[2 + tid] = 0.f;
        if (tid == 0) { o[0] = -3.0e38f; o[1] = 0.f; }
        return;
    }
    if (tid < HD) qs[tid] = q[h * HD + tid] * rsqrtf((float)HD);
    if (tid < nr) rs[tid] = r[h * nr + tid];
    // Row kh of key i0 in each cache, and the bytes from one key to the next.
    const unsigned char* kb = (const unsigned char*)k + ((size_t)i0 * nkv + kh) * RB;
    const unsigned char* vb = (const unsigned char*)v + ((size_t)i0 * nkv + kh) * RB;
    size_t step = (size_t)nkv * RB;
    for (int i = tid; i < 128 * (RB / 8); i += 128) {
        int row = i / (RB / 8), part = i % (RB / 8);
        unsigned long long x = 0;
        if (row < n) x = *(const unsigned long long*)(kb + (size_t)row * step + part * 8);
        *(unsigned long long*)(ks + row * RB + part * 8) = x;
    }
    __syncthreads();
    int i = i0 + tid;
    float l = -3.0e38f;
    if (tid < n) {
        const unsigned char* kr = ks + tid * RB;
        float d = 0.f;
        for (int g = 0; g < HD / 32; g++) {
            float s = h2f(*(const u16*)(kr + HD / 2 + 2 * g));
            for (int m = 0; m < 4; m++) {
                unsigned w = *(const unsigned*)(kr + 16 * g + 4 * m);
                const float* qq = qs + 32 * g + 8 * m;
                for (int e = 0; e < 8; e++) d += qq[e] * rh((float)((int)((w >> (4 * e)) & 15u) - 8) * s);
            }
        }
        int dist = at - i; if (dist < 0) dist += rows;
        if (dist < ext) for (int c = 0; c < nr; c++) d += rs[c] * bias[(size_t)dist * nr + c];
        l = d - sink[h];
    }
    float mx = block_max(l);
    float p = tid < n ? expf(l - mx) : 0.f;
    lg[tid] = p;
    float z = block_sum(p);
    __syncthreads();
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int j = warp; j < n; j += 4) {
        float pj = lg[j];
        const unsigned char* vr = vb + (size_t)j * step;
        unsigned w = *(const u16*)(vr + 2 * lane);
        float s = h2f(*(const u16*)(vr + HD / 2 + 2 * (lane >> 3)));
        a0 += pj * rh((float)((int)(w & 15u) - 8) * s); a1 += pj * rh((float)((int)((w >> 4) & 15u) - 8) * s);
        a2 += pj * rh((float)((int)((w >> 8) & 15u) - 8) * s); a3 += pj * rh((float)((int)(w >> 12) - 8) * s);
    }
    *(float4*)&ac[warp][4 * lane] = make_float4(a0, a1, a2, a3);
    __syncthreads();
    if (tid < HD) o[2 + tid] = ac[0][tid] + ac[1][tid] + ac[2][tid] + ac[3][tid];
    if (tid == 0) { o[0] = mx; o[1] = z; }
}
#else
// Another cache format keeps its kernel: this entry point is never selected (see ink_attn_pick in cuda/mod.rs).
extern "C" __global__ void __launch_bounds__(128) ink_attn_128_q4(const float*, const float*, const float*, const u16*,
        const u16*, const float*, float*, int, int, int, int, int, int, int, const int*) { __trap(); }
#endif

#if K_MODE == 7 && V_MODE == 7
// ink_attn_128 on a q5 cache (Q5_0 blocks of 32, the layout ldkv1_at reads: an f16 scale d, a u32 qh of high bits,
// then 16 nibble bytes with element j in the lo nibble and j + 16 in the hi), whose row of 128 values is 88 bytes.
// The block stages its 128 key rows in shared memory with the same coalesced 8-byte loads as ink_attn_128_q4; a lane
// scores key 32w + i and reads V 4 values at a time, one key at a time. Every value is the f16 ldkv1_at gives
// ((code - 16) times d): the output differs from ink_attn's only by the order of the sums.
extern "C" __global__ void __launch_bounds__(128) ink_attn_128_q5(const float* q, const float* r, const float* sink,
        const u16* k, const u16* v, const float* bias, float* sc, int rows, int at, int ring, int nkv, int hd,
        int nr, int ext, const int* pos_ptr) {
    constexpr int HD = 128, RB = (HD / 32) * 22;
    __shared__ __align__(16) float qs[HD], rs[32], lg[128], ac[4][HD];
    __shared__ __align__(8) unsigned char ks[128 * RB];
    int h = blockIdx.x, kh = h / (gridDim.x / nkv);
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (pos_ptr) { int pos = *pos_ptr; rows = min(pos + 1, ring); at = pos % ring; }
    int i0 = blockIdx.y * 128, n = i0 < rows ? min(128, rows - i0) : 0;
    float* o = sc + ((size_t)h * gridDim.y + blockIdx.y) * (HD + 2);
    if (n == 0) {  // a chunk past the keys: a neutral partial for the merge (exp(-3e38) is 0)
        if (tid < HD) o[2 + tid] = 0.f;
        if (tid == 0) { o[0] = -3.0e38f; o[1] = 0.f; }
        return;
    }
    if (tid < HD) qs[tid] = q[h * HD + tid] * rsqrtf((float)HD);
    if (tid < nr) rs[tid] = r[h * nr + tid];
    // Row kh of key i0 in each cache, and the bytes from one key to the next.
    const unsigned char* kb = (const unsigned char*)k + ((size_t)i0 * nkv + kh) * RB;
    const unsigned char* vb = (const unsigned char*)v + ((size_t)i0 * nkv + kh) * RB;
    size_t step = (size_t)nkv * RB;
    for (int i = tid; i < 128 * (RB / 8); i += 128) {
        int row = i / (RB / 8), part = i % (RB / 8);
        unsigned long long x = 0;
        if (row < n) x = *(const unsigned long long*)(kb + (size_t)row * step + part * 8);
        *(unsigned long long*)(ks + row * RB + part * 8) = x;
    }
    __syncthreads();
    int i = i0 + tid;
    float l = -3.0e38f;
    if (tid < n) {
        const unsigned char* kr = ks + tid * RB;
        float d = 0.f;
        for (int g = 0; g < HD / 32; g++) {
            const unsigned char* rb = kr + 22 * g;
            float s = h2f(*(const u16*)rb);
            unsigned qhw = (unsigned)rb[2] | ((unsigned)rb[3] << 8) | ((unsigned)rb[4] << 16) | ((unsigned)rb[5] << 24);
            for (int j = 0; j < 16; j++) {
                unsigned bb = rb[6 + j];
                int code0 = (bb & 15u) | (int)(((qhw >> j) & 1u) << 4);
                int code1 = (bb >> 4) | (int)(((qhw >> (j + 16)) & 1u) << 4);
                d += qs[32 * g + j] * rh((float)(code0 - 16) * s);
                d += qs[32 * g + 16 + j] * rh((float)(code1 - 16) * s);
            }
        }
        int dist = at - i; if (dist < 0) dist += rows;
        if (dist < ext) for (int c = 0; c < nr; c++) d += rs[c] * bias[(size_t)dist * nr + c];
        l = d - sink[h];
    }
    float mx = block_max(l);
    float p = tid < n ? expf(l - mx) : 0.f;
    lg[tid] = p;
    float z = block_sum(p);
    __syncthreads();
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int j = warp; j < n; j += 4) {
        float pj = lg[j];
        const unsigned char* rb = vb + (size_t)j * step + 22 * (lane >> 3);
        float s = h2f(*(const u16*)rb);
        unsigned qhw = (unsigned)rb[2] | ((unsigned)rb[3] << 8) | ((unsigned)rb[4] << 16) | ((unsigned)rb[5] << 24);
        int bp = (lane & 7) * 4;
        // The lane's four values at 4 * lane: each takes its nibble (lo below 16, hi at or above) and its high bit
        // from qh, all inside the 32-value block at lane >> 3.
        auto deq = [&](int e) -> float {
            int w = bp + e, j = w & 15;
            unsigned bb = rb[6 + j];
            int code = (w < 16 ? (bb & 15) : (bb >> 4)) | (int)(((qhw >> w) & 1u) << 4);
            return rh((float)(code - 16) * s);
        };
        a0 += pj * deq(0); a1 += pj * deq(1); a2 += pj * deq(2); a3 += pj * deq(3);
    }
    *(float4*)&ac[warp][4 * lane] = make_float4(a0, a1, a2, a3);
    __syncthreads();
    if (tid < HD) o[2 + tid] = ac[0][tid] + ac[1][tid] + ac[2][tid] + ac[3][tid];
    if (tid == 0) { o[0] = mx; o[1] = z; }
}
#else
// Another cache format keeps its kernel: this entry point is never selected (see ink_attn_pick in cuda/mod.rs).
extern "C" __global__ void __launch_bounds__(128) ink_attn_128_q5(const float*, const float*, const float*, const u16*,
        const u16*, const float*, float*, int, int, int, int, int, int, int, const int*) { __trap(); }
#endif

// The merge sums the chunk partials of one head, in the per-thread chunk order CUDA's greedy outputs are pinned
// to. It is the default on all backends, CUDA's and HIP's old-kernel paths alike; HIP runs the scan warp-strided
// in ink_attn_merge_ws below only with STRATA_DS_ATTN_G3=1.
extern "C" __global__ void ink_attn_merge(const float* sc, const float* gate, float* out, int chunks, int hd) {
    int h = blockIdx.x, t = threadIdx.x;
    const float* p = sc + (size_t)h * chunks * (hd + 2);
    float mx = 0.f;
    for (int j = 0; j < chunks; j++) mx = fmaxf(mx, p[j * (hd + 2)]);
    float z = expf(-mx), o = 0.f;
    for (int j = 0; j < chunks; j++) {
        float e = expf(p[j * (hd + 2)] - mx);
        z += p[j * (hd + 2) + 1] * e;
        if (t < hd) o += p[j * (hd + 2) + 2 + t] * e;
    }
    if (t < hd) out[h * hd + t] = o / z * sigmoid(gate[h * hd + t]);
}

// ink_attn_merge with the chunk scan warp-strided: four warps, a quarter of the chunks each, four dims a thread.
// The same partials in another summation order, so another last-bit result: HIP's fast decode only with
// STRATA_DS_ATTN_G3=1.
extern "C" __global__ void ink_attn_merge_ws(const float* sc, const float* gate, float* out, int chunks, int hd) {
    int h = blockIdx.x, t = threadIdx.x, lane = t & 31, w = t >> 5;
    __shared__ float red[4], oacc[4][128];
    const float* p = sc + (size_t)h * chunks * (hd + 2);
    // The chunk scan runs warp-strided: every warp covers a quarter of the chunks for all 128 dims (four dims
    // per thread), so each staging row is fully written and the cross-warp sums below are safe.
    float mx = 0.f;
    for (int j = w; j < chunks; j += 4) mx = fmaxf(mx, p[j * (hd + 2)]);
    mx = warp_max(mx);
    if (lane == 0) red[w] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    float z = 0.f, o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;  // sink logit 0 added once below
    __syncthreads();  // red is reused for the z stage: every warp must have read mx before any warp writes z
    for (int j = w; j < chunks; j += 4) {
        const float* pj = p + j * (hd + 2);
        float e = expf(pj[0] - mx);
        z += pj[1] * e;
        o0 += pj[2 + lane] * e;
        o1 += (lane + 32 < hd) ? pj[2 + lane + 32] * e : 0.f;
        o2 += (lane + 64 < hd) ? pj[2 + lane + 64] * e : 0.f;
        o3 += (lane + 96 < hd) ? pj[2 + lane + 96] * e : 0.f;
    }
    // All lanes of a warp hold the same z, so one lane stages it; the four dim partials fill the row.
    if (lane == 0) red[w] = z;
    oacc[w][lane] = o0;
    if (lane + 32 < hd) oacc[w][lane + 32] = o1;
    if (lane + 64 < hd) oacc[w][lane + 64] = o2;
    if (lane + 96 < hd) oacc[w][lane + 96] = o3;
    __syncthreads();
    z = expf(-mx) + red[0] + red[1] + red[2] + red[3];
    if (t < hd) out[h * hd + t] = (oacc[0][t] + oacc[1][t] + oacc[2][t] + oacc[3][t]) / z * sigmoid(gate[h * hd + t]);
}

// Inkling 2 causal prefill attention with online softmax + virtual sink logit 0.
template <int PER>
__device__ void ink_attn_prefill_t(const float* q, const float* r, const float* sink, const float* gate,
                                   const u16* kc, const u16* vc, const u16* kc_new, const u16* vc_new,
                                   const float* bias, float* outp,
                                   int pos, int nt, int nh, int nkv, int nr, int ext, int ring, int win, int tbase) {
    int t = tbase + (threadIdx.x >> 5), h = blockIdx.y, lane = threadIdx.x & 31;
    if (t >= nt) return;
    constexpr int HD = 32 * PER;
    int kh = h / (nh / nkv), kw = nkv * HD;
    int q_pos = pos + t;
    int start = (win > 0 && q_pos + 1 > win) ? (q_pos + 1 - win) : 0;
    float scale = 1.f / sqrtf((float)HD);
    float qv[PER], acc[PER];
    // The legacy cache uses main's strided lane + 32*j layout for every head size. Only a TurboQuant half uses the
    // contiguous four-dims-per-lane layout its WHT sign diagonals are defined on (one group per 128 dims).
    // K and V are indexed independently so a mixed cache keeps the f16 half bit-identical to main.
#if TURBO(K_MODE)
    // A 64-wide WHT group gives each lane two dims; a 128-wide group gives it four.
    auto kidx = [&](int j) { if constexpr (PER == 2) return 2 * lane + (j & 1); else return (j >> 2) * 128 + 4 * lane + (j & 3); };
#else
    auto kidx = [&](int j) { return lane + 32 * j; };
#endif
#if TURBO(V_MODE)
    auto vidx = [&](int j) { if constexpr (PER == 2) return 2 * lane + (j & 1); else return (j >> 2) * 128 + 4 * lane + (j & 3); };
#else
    auto vidx = [&](int j) { return lane + 32 * j; };
#endif
    for (int j = 0; j < PER; j++) {
        qv[j] = q[((size_t)t * nh + h) * HD + kidx(j)] * scale;
        acc[j] = 0.f;
    }
#if TURBO(K_MODE)
    for (int g = 0; g < PER / 4; g++) {
        float4 v = {qv[4*g], qv[4*g+1], qv[4*g+2], qv[4*g+3]};
        tq_wht4(v, lane, false);
        qv[4*g]=v.x; qv[4*g+1]=v.y; qv[4*g+2]=v.z; qv[4*g+3]=v.w;
    }
    if (PER == 2) { float2 v = {qv[0], qv[1]}; tq_wht2(v, lane, false); qv[0]=v.x; qv[1]=v.y; }
#endif
    float sink_val = sink[(size_t)t * nh + h];
    float r_reg = (nr <= 32 && lane < nr) ? r[((size_t)t * nh + h) * nr + lane] : 0.f;
    float m = 0.f, l = 1.f;
    // Row of the key in the old rows: a ring of `ring` rows on a sliding layer, counted (no division a key).
    int old_row = win > 0 ? start % ring : start;
    for (int kp = start; kp <= q_pos; kp++) {
        bool use_new = kc_new && kp >= pos;
        const u16* kbuf = use_new ? kc_new : kc;
        const u16* vbuf = use_new ? vc_new : vc;
        size_t row = use_new ? (size_t)(kp - pos) : (size_t)old_row;
        if (++old_row == ring) old_row = 0;
        size_t kbase = row * kw + (size_t)kh * HD;
        float s = 0.f;
        for (int j = 0; j < PER; j++) s += qv[j] * ldkv1<K_MODE, TQ_KBITS>(kbuf, kbase + kidx(j), HD);
        s = warp_sum(s);
        int dist = q_pos - kp;
        float b = 0.f;
        if (dist < ext) {
            if (nr <= 32) {
                b = lane < nr ? r_reg * bias[dist * nr + lane] : 0.f;
            } else {
                for (int c = lane; c < nr; c += 32) b += r[((size_t)t * nh + h) * nr + c] * bias[dist * nr + c];
            }
            b = warp_sum(b);
        }
        float logit = s + b - sink_val;
        float mn = fmaxf(m, logit), c = expf(m - mn), e = expf(logit - mn);
        l = l * c + e;
        for (int j = 0; j < PER; j++) acc[j] = e * ldkv1<V_MODE, TQ_VBITS>(vbuf, kbase + vidx(j), HD) + acc[j] * c;
        m = mn;
    }
    float inv = 1.f / l;
    float ov[PER];
    for (int j = 0; j < PER; j++) ov[j] = acc[j] * inv;
#if TURBO(V_MODE)
    for (int g = 0; g < PER / 4; g++) {
        float4 v = {ov[4*g], ov[4*g+1], ov[4*g+2], ov[4*g+3]};
        tq_wht4(v, lane, true);
        ov[4*g]=v.x; ov[4*g+1]=v.y; ov[4*g+2]=v.z; ov[4*g+3]=v.w;
    }
    if (PER == 2) { float2 v = {ov[0], ov[1]}; tq_wht2(v, lane, true); ov[0]=v.x; ov[1]=v.y; }
#endif
    for (int j = 0; j < PER; j++) {
        int col = vidx(j);
        size_t idx = ((size_t)t * nh + h) * HD + col;
        outp[idx] = ov[j] * sigmoid(gate[idx]);
    }
}
#define DEF_INK_PREFILL(HD) \
    extern "C" __global__ void __launch_bounds__(128) ink_attn_prefill_##HD( \
            const float* q, const float* r, const float* sink, const float* gate, \
            const u16* kc, const u16* vc, const u16* kc_new, const u16* vc_new, \
            const float* bias, float* outp, \
            int pos, int nt, int nh, int nkv, int nr, int ext, int ring, int win) { \
        ink_attn_prefill_t<HD / 32>(q, r, sink, gate, kc, vc, kc_new, vc_new, bias, outp, pos, nt, nh, nkv, nr, ext, ring, win, blockIdx.x * 4); \
    }
DEF_INK_PREFILL(32) DEF_INK_PREFILL(64) DEF_INK_PREFILL(128)

// The u16 words one cache row of `hd` values occupies in mode `m` — the row stride `paged_kv_row` steps between
// physical rows by (mirrors `cuda::kv_mode_words` on the host; q8's row is hd + hd / 16 bytes).
__device__ __forceinline__ int kv_row_bytes(int m, int hd) {
    switch (m) {
        case 1: return 2 * (hd * 17 / 32);
        case 2: case 4: case 6: return 2 * (hd * 9 / 32);
        case 3: return 2 * (hd * 3 / 16);
        case 5: return 2 * (3 * hd / 16 + (hd + 127) / 128);
        case 7: return 2 * (hd * 11 / 32);
        default: return 2 * hd;
    }
}

// Paged Inkling 2 causal prefill attention: `ink_attn_prefill_t` with each key's K/V row resolved through the page
// table instead of read from a contiguous cache, and no sliding window (a paged layer is a full-attention one — the
// host keeps the SWA layers on the contiguous caches, so `kc_new`/`vc_new` have nothing to stage here). Query token
// t sits at position `pos + t` and attends to keys 0 .. pos + t. The online softmax starts from the virtual sink
// logit 0 / value 0, the rel-pos bias (distance < `ext`) and the gate-sigmoid output are `ink_attn_prefill_t`'s, so
// over the same bytes the two agree bit for bit. `page_table[key / page_size]` is >= 0 a pool slot, < 0 `-1 - ring`
// a ring-slot page (see `paged_kv_row`). Non-turbo: the host gate rejects mode >= 4, as `ink_attn_paged` does — the
// rotated halves' Q rotation and inverse-rotated output are not in here yet.
template <int PER>
__device__ void ink_attn_prefill_paged_t(const float* q, const float* r, const float* sink, const float* gate,
                                         const u16* pool_k, const u16* pool_v, const u16* ring_k, const u16* ring_v,
                                         const int* page_table, const float* bias, float* outp,
                                         int pos, int nt, int nh, int nkv, int nr, int ext, int page_size, int tbase) {
    int t = tbase + (threadIdx.x >> 5), h = blockIdx.y, lane = threadIdx.x & 31;
    if (t >= nt) return;
    constexpr int HD = 32 * PER;
    int kh = h / (nh / nkv);
    int q_pos = pos + t;
    float scale = 1.f / sqrtf((float)HD);
    // A non-turbo half indexes its row the legacy strided way, as `ink_attn_prefill_t` does.
    auto kidx = [&](int j) { return lane + 32 * j; };
    float qv[PER], acc[PER];
    for (int j = 0; j < PER; j++) {
        qv[j] = q[((size_t)t * nh + h) * HD + kidx(j)] * scale;
        acc[j] = 0.f;
    }
    float sink_val = sink[(size_t)t * nh + h];
    float r_reg = (nr <= 32 && lane < nr) ? r[((size_t)t * nh + h) * nr + lane] : 0.f;
    int k_row = kv_row_bytes(K_MODE, HD), v_row = kv_row_bytes(V_MODE, HD);
    float mx = 0.f, l = 1.f;
    for (int kp = 0; kp <= q_pos; kp++) {
        const u16* krow = paged_kv_row(pool_k, ring_k, page_table, kp, kh, nkv, page_size, k_row);
        const u16* vrow = paged_kv_row(pool_v, ring_v, page_table, kp, kh, nkv, page_size, v_row);
        float s = 0.f;
        for (int j = 0; j < PER; j++) s += qv[j] * ldkv1<K_MODE, TQ_KBITS>(krow, kidx(j), HD);
        s = warp_sum(s);
        int dist = q_pos - kp;
        float b = 0.f;
        if (dist < ext) {
            if (nr <= 32) {
                b = lane < nr ? r_reg * bias[dist * nr + lane] : 0.f;
            } else {
                for (int c = lane; c < nr; c += 32) b += r[((size_t)t * nh + h) * nr + c] * bias[dist * nr + c];
            }
            b = warp_sum(b);
        }
        float logit = s + b - sink_val;
        float mn = fmaxf(mx, logit), rc = expf(mx - mn), e = expf(logit - mn);
        l = l * rc + e;
        for (int j = 0; j < PER; j++) acc[j] = e * ldkv1<V_MODE, TQ_VBITS>(vrow, kidx(j), HD) + acc[j] * rc;
        mx = mn;
    }
    float inv = 1.f / l;
    for (int j = 0; j < PER; j++) {
        size_t idx = ((size_t)t * nh + h) * HD + kidx(j);
        outp[idx] = acc[j] * inv * sigmoid(gate[idx]);
    }
}
#define DEF_INK_PREFILL_PAGED(HD) \
    extern "C" __global__ void __launch_bounds__(128) ink_attn_prefill_paged_##HD( \
            const float* q, const float* r, const float* sink, const float* gate, \
            const u16* pool_k, const u16* pool_v, const u16* ring_k, const u16* ring_v, const int* page_table, \
            const float* bias, float* outp, \
            int pos, int nt, int nh, int nkv, int nr, int ext, int page_size) { \
        ink_attn_prefill_paged_t<HD / 32>(q, r, sink, gate, pool_k, pool_v, ring_k, ring_v, page_table, bias, outp, \
                                          pos, nt, nh, nkv, nr, ext, page_size, blockIdx.x * 4); \
    }
DEF_INK_PREFILL_PAGED(32) DEF_INK_PREFILL_PAGED(64) DEF_INK_PREFILL_PAGED(128)
#if KV_MODE == 0
// Key-parallel prefill attention for hd = 128 and an f16 cache, QPB queries a warp. The old kernel gave a warp one
// (query, head) and walked the keys one at a time: two warp reductions and a dozen shuffles per key. Here the block's
// four warps share a 32-key K/V tile in shared memory, lane i scores key i of the tile (the 128-long dot product is
// its own, no shuffles), and a warp reduces once per tile for the online softmax. QPB=1 is one query a warp (four a
// block), QPB=4 is four a warp (sixteen a block). Same math, summed in another order. Needs nr <= 32 and
// nr % 4 == 0 (the relative-bias rows are read as float4).
__device__ __forceinline__ float ink_warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
template <int QPB>
__device__ void ink_attn_prefill_kp_t(const float* q, const float* r, const float* sink, const float* gate,
                                      const u16* kc, const u16* vc, const u16* kc_new, const u16* vc_new,
                                      const float* bias, float* outp,
                                      int pos, int nt, int nh, int nkv, int nr, int ext, int ring, int win) {
    constexpr int HD = 128, PQ = HD + 8, QB = 4 * QPB;
    __shared__ __align__(16) u16 ks[32 * PQ], vs[32 * PQ];
    __shared__ __align__(16) float qs[QB][HD], rs[QB][32], ps[QB][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, h = blockIdx.y;
    const int t0 = blockIdx.x * QB, qh = warp * QPB;
    const int kh = h / (nh / nkv), kw = nkv * HD;
    const float scale = 1.f / sqrtf((float)HD);
    int start[QPB], qpos[QPB], valid_t[QPB];
    float sk[QPB];
    for (int j = 0; j < QPB; j++) {
        const int t = t0 + qh + j;
        valid_t[j] = t < nt;
        qpos[j] = pos + t;
        start[j] = (win > 0 && qpos[j] + 1 > win) ? (qpos[j] + 1 - win) : 0;
        sk[j] = 0.f;
        if (!valid_t[j]) continue;
        const float* qr = q + ((size_t)t * nh + h) * HD;
        for (int d = lane; d < HD; d += 32) qs[qh + j][d] = qr[d] * scale;
        rs[qh + j][lane] = lane < nr ? r[((size_t)t * nh + h) * nr + lane] : 0.f;
        sk[j] = sink[(size_t)t * nh + h];
    }
    const int kmax = pos + min(t0 + QB - 1, nt - 1);
    const int kmin = (win > 0 && pos + t0 + 1 > win) ? (pos + t0 + 1 - win) : 0;
    float m[QPB], l[QPB], acc[QPB][4];
    for (int j = 0; j < QPB; j++) {
        m[j] = 0.f; l[j] = 1.f;
        for (int i = 0; i < 4; i++) acc[j][i] = 0.f;
    }
    const int kp_last = qpos[QPB - 1];
    for (int k0 = kmin; k0 <= kmax; k0 += 32) {
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; n++) {
            const int i = tid + n * 128, rr = i >> 4, c = (i & 15) * 8, kp = k0 + rr;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
            if (kp <= kmax) {
                const bool un = kc_new && kp >= pos;
                const size_t row = un ? (size_t)(kp - pos) : (win > 0 ? (size_t)(kp % ring) : (size_t)kp);
                const size_t off = row * kw + (size_t)kh * HD + c;
                kv = *(const uint4*)((un ? kc_new : kc) + off);
                vv = *(const uint4*)((un ? vc_new : vc) + off);
            }
            *(uint4*)(ks + rr * PQ + c) = kv;
            *(uint4*)(vs + rr * PQ + c) = vv;
        }
        __syncthreads();
        const int kp = k0 + lane;
        const u16* kr = ks + lane * PQ;
        uint4 krow[HD / 8];
#pragma unroll
        for (int mm = 0; mm < HD / 8; mm++) krow[mm] = *(const uint4*)(kr + 8 * mm);
#pragma unroll
        for (int j = 0; j < QPB; j++) {
            if (!valid_t[j]) continue;
            const float* qj = qs[qh + j];
            float sd = 0.f;
#pragma unroll
            for (int mm = 0; mm < HD / 8; mm++) {
                const uint4 w = krow[mm];
                const float2 a = ink_h2f2(w.x), b = ink_h2f2(w.y), c2 = ink_h2f2(w.z), e = ink_h2f2(w.w);
                sd += qj[8 * mm + 0] * a.x + qj[8 * mm + 1] * a.y + qj[8 * mm + 2] * b.x + qj[8 * mm + 3] * b.y
                    + qj[8 * mm + 4] * c2.x + qj[8 * mm + 5] * c2.y + qj[8 * mm + 6] * e.x + qj[8 * mm + 7] * e.y;
            }
            const bool valid = kp >= start[j] && kp <= qpos[j];
            const int dist = qpos[j] - kp;
            float b = 0.f;
            if (valid && dist < ext) {
                const float4* br = (const float4*)(bias + (size_t)dist * nr);
                for (int c = 0; c < nr; c += 4) {
                    const float4 bv = br[c >> 2];
                    b += rs[qh + j][c] * bv.x + rs[qh + j][c + 1] * bv.y + rs[qh + j][c + 2] * bv.z + rs[qh + j][c + 3] * bv.w;
                }
            }
            const float logit = valid ? sd + b - sk[j] : -INFINITY;
            const float mn = fmaxf(m[j], ink_warp_max(logit));
            const float cc = expf(m[j] - mn);
            const float p = valid ? expf(logit - mn) : 0.f;
            l[j] = l[j] * cc + warp_sum(p);
            m[j] = mn;
            acc[j][0] *= cc; acc[j][1] *= cc; acc[j][2] *= cc; acc[j][3] *= cc;
            ps[qh + j][lane] = p;
        }
        __syncwarp();
        const int nk = min(32, kp_last - k0 + 1);
        for (int i = 0; i < nk; i++) {
            const uint2 vw = *(const uint2*)(vs + i * PQ + 4 * lane);
            const float2 v01 = ink_h2f2(vw.x), v23 = ink_h2f2(vw.y);
#pragma unroll
            for (int j = 0; j < QPB; j++) {
                if (!valid_t[j]) continue;
                const float pi = ps[qh + j][i];
                acc[j][0] += pi * v01.x; acc[j][1] += pi * v01.y; acc[j][2] += pi * v23.x; acc[j][3] += pi * v23.y;
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int j = 0; j < QPB; j++) {
        if (!valid_t[j]) continue;
        const int t = t0 + qh + j;
        const float inv = 1.f / l[j];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const size_t idx = ((size_t)t * nh + h) * HD + 4 * lane + i;
            outp[idx] = acc[j][i] * inv * sigmoid(gate[idx]);
        }
    }
}

// The old kernel stays reachable as ink_attn_prefill_128_old (STRATA_DS_ATTN_OLD=1) and takes the shapes the new one does not.
extern "C" __global__ void __launch_bounds__(128) ink_attn_prefill_128_old(
        const float* q, const float* r, const float* sink, const float* gate,
        const u16* kc, const u16* vc, const u16* kc_new, const u16* vc_new,
        const float* bias, float* outp,
        int pos, int nt, int nh, int nkv, int nr, int ext, int ring, int win) {
    ink_attn_prefill_t<4>(q, r, sink, gate, kc, vc, kc_new, vc_new, bias, outp, pos, nt, nh, nkv, nr, ext, ring, win, blockIdx.x * 4);
}
extern "C" __global__ void __launch_bounds__(128) ink_attn_prefill_128_kp(
        const float* q, const float* r, const float* sink, const float* gate,
        const u16* kc, const u16* vc, const u16* kc_new, const u16* vc_new,
        const float* bias, float* outp,
        int pos, int nt, int nh, int nkv, int nr, int ext, int ring, int win) {
    if (nr <= 32 && (nr & 3) == 0) ink_attn_prefill_kp_t<1>(q, r, sink, gate, kc, vc, kc_new, vc_new, bias, outp, pos, nt, nh, nkv, nr, ext, ring, win);
    else ink_attn_prefill_t<4>(q, r, sink, gate, kc, vc, kc_new, vc_new, bias, outp, pos, nt, nh, nkv, nr, ext, ring, win, blockIdx.x * 4);
}
extern "C" __global__ void __launch_bounds__(128) ink_attn_prefill_128_kp16(
        const float* q, const float* r, const float* sink, const float* gate,
        const u16* kc, const u16* vc, const u16* kc_new, const u16* vc_new,
        const float* bias, float* outp,
        int pos, int nt, int nh, int nkv, int nr, int ext, int ring, int win) {
    if (nr <= 32 && (nr & 3) == 0) ink_attn_prefill_kp_t<4>(q, r, sink, gate, kc, vc, kc_new, vc_new, bias, outp, pos, nt, nh, nkv, nr, ext, ring, win);
    // The 4-query kernel writes four tokens a block; the host launches this entry point with a 16-token grid, so a
    // fallback that calls it once would leave tokens 4..15 of every tile unwritten. Four calls cover the whole tile.
    else for (int q0 = 0; q0 < 16; q0 += 4)
        ink_attn_prefill_t<4>(q, r, sink, gate, kc, vc, kc_new, vc_new, bias, outp, pos, nt, nh, nkv, nr, ext, ring, win, blockIdx.x * 16 + q0);
}
// Tensor-core prompt attention for hd = 128, an f16 cache, nr = 16 and up to three query heads a K/V head (Inkling 2
// Mini: 24 heads over 8 K/V heads). A block is 32 queries of every head of one K/V head: a warp is 16 queries of one
// head, and the 32-key K/V tile in shared memory is read by all of them. The scores are mma.m16n8k16 (f16 in, f32
// accumulate), the softmax is online as in `ink_attn_prefill_kp_t` (the same virtual key of logit 0 starts it, the same
// sink is subtracted), P goes back through an f16 A fragment into the P*V mma.
// The relative bias b(q, k) = sum_c r[q][c] * bias[q - k][c] depends on the distance only, so a warp computes it for the
// distances its 16 x 32 tile spans (47 of them) as one small mma, T[i][d] = r_i . bias[dlo + d], into shared memory and
// each score reads its diagonal element: 16 FMAs a score on CUDA cores would cost as much as the whole tensor-core
// product. Tiles farther back than `ext` skip it. Needs sm_80 (the launcher checks), nr == 16, hd == 128.
extern "C" __global__ void __launch_bounds__(192) ink_attn_prefill_128_tc(
        const float* q, const float* r, const float* sink, const float* gate,
        const u16* kc, const u16* vc, const u16* kc_new, const u16* vc_new,
        const float* bias, float* outp,
        int pos, int nt, int nh, int nkv, int nr, int ext, int ring, int win) {
#if !STRATA_HIP && __CUDA_ARCH__ >= 800
    constexpr int HD = 128, PQ = HD + 8, BK = 32, TS = 49;
    __shared__ __align__(16) u16 ks[BK * PQ], vs[BK * PQ];
    __shared__ float ts[6][16 * TS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = nh / nkv, kh = blockIdx.y, qt = warp / g, h = kh * g + warp % g;
    const int t0b = blockIdx.x * 32, t0w = t0b + qt * 16;
    const int gr = lane >> 2, t4 = lane & 3;
    const int lr = (lane & 7) + ((lane >> 3) & 1) * 8, lc = (lane >> 4) * 8;
    const size_t kw = (size_t)nkv * HD;
    const float scale = 1.f / sqrtf((float)HD);
    int tr[2], qpos[2], start[2];
    bool ok[2];
    float sk[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        tr[i] = t0w + gr + 8 * i;
        ok[i] = tr[i] < nt;
        qpos[i] = ok[i] ? pos + tr[i] : -1;
        start[i] = (win > 0 && qpos[i] + 1 > win) ? qpos[i] + 1 - win : 0;
        sk[i] = ok[i] ? sink[(size_t)tr[i] * nh + h] : 0.f;
    }
    u32 qa[HD / 16][4], ra[4];
#pragma unroll
    for (int kk = 0; kk < HD / 16; kk++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = j & 1, d = kk * 16 + 2 * t4 + (j >> 1) * 8;
            float2 x = make_float2(0.f, 0.f);
            if (ok[i]) x = *(const float2*)(q + ((size_t)tr[i] * nh + h) * HD + d);
            qa[kk][j] = h2pack(x.x * scale, x.y * scale);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int i = j & 1, c = 2 * t4 + (j >> 1) * 8;
        float2 x = make_float2(0.f, 0.f);
        if (ok[i]) x = *(const float2*)(r + ((size_t)tr[i] * nh + h) * 16 + c);
        ra[j] = h2pack(x.x, x.y);
    }
    float o[HD / 8][4], m[2] = {0.f, 0.f}, l[2] = {t4 == 0 ? 1.f : 0.f, t4 == 0 ? 1.f : 0.f};
#pragma unroll
    for (int d = 0; d < HD / 8; d++) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
    const int kmax = pos + min(t0b + 31, nt - 1);
    const int kmin = (win > 0 && pos + t0b + 1 > win) ? pos + t0b + 1 - win : 0;
    float* tw = ts[warp];
    for (int k0 = kmin; k0 <= kmax; k0 += BK) {
        __syncthreads();
        for (int i = tid; i < BK * (HD / 8); i += blockDim.x) {
            const int rr = i >> 4, c = (i & 15) * 8, kp = k0 + rr;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
            if (kp <= kmax) {
                const bool un = kc_new && kp >= pos;
                const size_t row = un ? (size_t)(kp - pos) : (win > 0 ? (size_t)(kp % ring) : (size_t)kp);
                const size_t off = row * kw + (size_t)kh * HD + c;
                kv = *(const uint4*)((un ? kc_new : kc) + off);
                vv = *(const uint4*)((un ? vc_new : vc) + off);
            }
            *(uint4*)(ks + rr * PQ + c) = kv;
            *(uint4*)(vs + rr * PQ + c) = vv;
        }
        __syncthreads();
        float s[BK / 8][4];
#pragma unroll
        for (int n = 0; n < BK / 8; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < HD / 16; kk++)
#pragma unroll
            for (int n = 0; n < BK / 8; n += 2) {
                u32 b[4];
                ldsm4<PQ, false>(b, ks + (n * 8 + (lane & 7) + (lane >> 4) * 8) * PQ + kk * 16 + ((lane >> 3) & 1) * 8);
                mma16816(s[n], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b[0], b[1]);
                mma16816(s[n + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b[2], b[3]);
            }
        // Distances this warp's tile spans: dlo (row 0, key 31) to dlo + 46 (row 15, key 0).
        const int dlo = pos + t0w - (k0 + BK - 1);
        const bool use_b = pos + t0w + 15 - k0 >= 0 && dlo < ext;
        if (use_b) {
#pragma unroll
            for (int nb = 0; nb < 6; nb++) {
                float tc[4] = {0.f, 0.f, 0.f, 0.f};
                const int dist = dlo + nb * 8 + gr;
                u32 b0 = 0, b1 = 0;
                if (dist >= 0 && dist < ext) {
                    const float* br = bias + (size_t)dist * 16;
                    const float2 x = *(const float2*)(br + 2 * t4), y = *(const float2*)(br + 2 * t4 + 8);
                    b0 = h2pack(x.x, x.y); b1 = h2pack(y.x, y.y);
                }
                mma16816(tc, ra[0], ra[1], ra[2], ra[3], b0, b1);
                tw[gr * TS + nb * 8 + 2 * t4] = tc[0];
                tw[gr * TS + nb * 8 + 2 * t4 + 1] = tc[1];
                tw[(gr + 8) * TS + nb * 8 + 2 * t4] = tc[2];
                tw[(gr + 8) * TS + nb * 8 + 2 * t4 + 1] = tc[3];
            }
            __syncwarp();
        }
        float mx[2] = {m[0], m[1]};
#pragma unroll
        for (int n = 0; n < BK / 8; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int i = e >> 1, kp = k0 + n * 8 + 2 * t4 + (e & 1), dist = qpos[i] - kp;
                if (ok[i] && kp >= start[i] && dist >= 0) {
                    const float b = (use_b && dist < ext) ? tw[(gr + 8 * i) * TS + dist - dlo] : 0.f;
                    s[n][e] = s[n][e] + b - sk[i];
                    mx[i] = fmaxf(mx[i], s[n][e]);
                } else {
                    s[n][e] = -INFINITY;
                }
            }
        float c[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffff, mx[i], 1));
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffff, mx[i], 2));
            c[i] = __expf(m[i] - mx[i]);
            m[i] = mx[i];
            l[i] *= c[i];
        }
#pragma unroll
        for (int n = 0; n < BK / 8; n++)
#pragma unroll
            for (int e = 0; e < 4; e++) { const float p = __expf(s[n][e] - mx[e >> 1]); s[n][e] = p; l[e >> 1] += p; }
#pragma unroll
        for (int d = 0; d < HD / 8; d++) { o[d][0] *= c[0]; o[d][1] *= c[0]; o[d][2] *= c[1]; o[d][3] *= c[1]; }
#pragma unroll
        for (int kb = 0; kb < BK / 16; kb++) {
            const u32 a0 = h2pack(s[2 * kb][0], s[2 * kb][1]), a1 = h2pack(s[2 * kb][2], s[2 * kb][3]);
            const u32 a2 = h2pack(s[2 * kb + 1][0], s[2 * kb + 1][1]), a3 = h2pack(s[2 * kb + 1][2], s[2 * kb + 1][3]);
#pragma unroll
            for (int d = 0; d < HD / 8; d += 2) {
                u32 b[4];
                ldsm4t<PQ, true>(b, vs + (kb * 16 + lr) * PQ + d * 8 + lc);
                mma16816(o[d], a0, a1, a2, a3, b[0], b[1]);
                mma16816(o[d + 1], a0, a1, a2, a3, b[2], b[3]);
            }
        }
        __syncwarp();
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        float li = l[i] + __shfl_xor_sync(0xffffffff, l[i], 1);
        li += __shfl_xor_sync(0xffffffff, li, 2);
        if (!ok[i]) continue;
        const float inv = 1.f / li;
#pragma unroll
        for (int d = 0; d < HD / 8; d++)
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const size_t idx = ((size_t)tr[i] * nh + h) * HD + d * 8 + 2 * t4 + e;
                outp[idx] = o[d][2 * i + e] * inv * sigmoid(gate[idx]);
            }
    }
#endif
}
#else
extern "C" __global__ void __launch_bounds__(128) ink_attn_prefill_128_old(
        const float* q, const float* r, const float* sink, const float* gate,
        const u16* kc, const u16* vc, const u16* kc_new, const u16* vc_new,
        const float* bias, float* outp,
        int pos, int nt, int nh, int nkv, int nr, int ext, int ring, int win) {
    ink_attn_prefill_t<4>(q, r, sink, gate, kc, vc, kc_new, vc_new, bias, outp, pos, nt, nh, nkv, nr, ext, ring, win, blockIdx.x * 4);
}
extern "C" __global__ void __launch_bounds__(128) ink_attn_prefill_128_kp(
        const float* q, const float* r, const float* sink, const float* gate,
        const u16* kc, const u16* vc, const u16* kc_new, const u16* vc_new,
        const float* bias, float* outp,
        int pos, int nt, int nh, int nkv, int nr, int ext, int ring, int win) {
    ink_attn_prefill_t<4>(q, r, sink, gate, kc, vc, kc_new, vc_new, bias, outp, pos, nt, nh, nkv, nr, ext, ring, win, blockIdx.x * 4);
}
extern "C" __global__ void __launch_bounds__(128) ink_attn_prefill_128_kp16(
        const float* q, const float* r, const float* sink, const float* gate,
        const u16* kc, const u16* vc, const u16* kc_new, const u16* vc_new,
        const float* bias, float* outp,
        int pos, int nt, int nh, int nkv, int nr, int ext, int ring, int win) {
    for (int q0 = 0; q0 < 16; q0 += 4)
        ink_attn_prefill_t<4>(q, r, sink, gate, kc, vc, kc_new, vc_new, bias, outp, pos, nt, nh, nkv, nr, ext, ring, win, blockIdx.x * 16 + q0);
}
extern "C" __global__ void __launch_bounds__(192) ink_attn_prefill_128_tc(
        const float* q, const float* r, const float* sink, const float* gate,
        const u16* kc, const u16* vc, const u16* kc_new, const u16* vc_new,
        const float* bias, float* outp,
        int pos, int nt, int nh, int nkv, int nr, int ext, int ring, int win) {}
#endif
#if STRATA_HIP && GEMM_WMMA && K_MODE <= 1 && V_MODE <= 1
// Flash-style Inkling 2 prefill attention for head_dim 128 on the f16 or q8 cache (K_MODE/V_MODE 0/1, any mix):
// the tile layout and matrix-core path of attn_prefill_t (64 queries a block, 32-key K/V tiles, scores staged
// through f32 shared memory), carrying the Inkling extras: the relative-bias rows, the new-token K/V split, ring
// rows, a per-token sink and the output gate. A quantized side loads raw 136 B rows (128 int8 values + four f16
// scales) with 8-byte cp.async and dequantizes them in place into the f16 tile before each WMMA read.
extern "C" __global__ void __launch_bounds__(128) ink_attn_prefill_128_wm(
        const float* q, const float* r, const float* sink, const float* gate,
        const u16* kc, const u16* vc, const u16* kc_new, const u16* vc_new,
        const float* bias, float* outp,
        int pos, int nt, int nh, int nkv, int nr, int ext, int ring, int win) {
    constexpr int HD = 128, PQ = HD + 8, BQ = 64, BK = 32, PW = BK + 8;
    extern __shared__ __align__(16) u16 wm_sm[];
    u16* qs = wm_sm;
    u16* ks = qs + BQ * PQ;
    u16* vs = ks + BK * PQ;
    u16* ps = vs + BK * PQ;
    float* st = (float*)(ps + BQ * PW);
    float* rs = st + BQ * PW;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    // A q8 K/V row: 128 signed-byte values + four f16 block scales = 136 B, loaded packed and expanded in place.
    constexpr int KB = HD + HD / 16;
    int q0 = (gridDim.x - 1 - blockIdx.x) * BQ, h = blockIdx.y, kvh = h / (nh / nkv);
    constexpr int kwr = K_MODE == 1 ? KB / 2 : HD, vwr = V_MODE == 1 ? KB / 2 : HD;
    int kvd = nkv * kwr, kvd_v = nkv * vwr;
    const float scale = 1.f / sqrtf((float)HD);
    for (int i = tid; i < BQ * HD / 4; i += 128) {
        int rr = i / (HD / 4), c = (i % (HD / 4)) * 4;
        float4 v = q0 + rr < nt ? *(const float4*)(q + (size_t)(q0 + rr) * nh * HD + h * HD + c) : make_float4(0.f, 0.f, 0.f, 0.f);
        *(uint2*)(qs + rr * PQ + c) = make_uint2(h2pack(v.x * scale, v.y * scale), h2pack(v.z * scale, v.w * scale));
    }
    for (int i = tid; i < BQ * 32; i += 128) {
        int rr = i >> 5, c = i & 31, t = q0 + rr;
        rs[rr * 32 + c] = (c < nr && t < nt) ? r[((size_t)t * nh + h) * nr + c] : 0.f;
    }
    int last = pos + min(q0 + BQ, nt) - 1;
    int kmin = (win > 0 && pos + q0 + 1 > win) ? (pos + q0 + 1 - win) : 0;
    int qp[2] = {pos + q0 + warp * 16 + g, pos + q0 + warp * 16 + g + 8};
    float o[HD / 8][4] = {}, m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    auto sr = [&](const u16* cache, const u16* fresh, int kp) -> const u16* {
        if (fresh && kp >= pos) return fresh + (size_t)(kp - pos) * kvd + kvh * kwr;
        return cache + (size_t)(win > 0 ? kp % ring : kp) * kvd + kvh * kwr;
    };
    auto sr_v = [&](const u16* cache, const u16* fresh, int kp) -> const u16* {
        if (fresh && kp >= pos) return fresh + (size_t)(kp - pos) * kvd_v + kvh * vwr;
        return cache + (size_t)(win > 0 ? kp % ring : kp) * kvd_v + kvh * vwr;
    };
    constexpr int N = BK * HD / 8 / 128;
    auto ld = [&](int k0, u16* dst, const u16* cache, const u16* fresh) {
        if constexpr (K_MODE == 0) {
#pragma unroll
            for (int n = 0; n < N; n++) {
                int i = tid + n * 128, rr = i / (HD / 8), c = (i % (HD / 8)) * 8, kp = k0 + rr;
                cp_async16(dst + rr * PQ + c, sr(cache, fresh, min(kp, last)) + c, kp <= last);
            }
        } else {
            // 17 eight-byte units a row: rows packed at KB bytes, expanded to the PQ-word tile by deq().
#pragma unroll
            for (int n = 0; n < 5; n++) {
                int i = tid + n * 128, rr = i / 17, u = i - rr * 17, kp = k0 + rr;
                cp_async8((unsigned char*)dst + rr * KB + u * 8,
                          (const unsigned char*)sr(cache, fresh, min(kp, last)) + u * 8, i < BK * 17 && kp <= last);
            }
        }
        cp_async_commit();
    };
    auto ld_v = [&](int k0, u16* dst, const u16* cache, const u16* fresh) {
        if constexpr (V_MODE == 0) {
#pragma unroll
            for (int n = 0; n < N; n++) {
                int i = tid + n * 128, rr = i / (HD / 8), c = (i % (HD / 8)) * 8, kp = k0 + rr;
                cp_async16(dst + rr * PQ + c, sr_v(cache, fresh, min(kp, last)) + c, kp <= last);
            }
        } else {
#pragma unroll
            for (int n = 0; n < 5; n++) {
                int i = tid + n * 128, rr = i / 17, u = i - rr * 17, kp = k0 + rr;
                cp_async8((unsigned char*)dst + rr * KB + u * 8,
                          (const unsigned char*)sr_v(cache, fresh, min(kp, last)) + u * 8, i < BK * 17 && kp <= last);
            }
        }
        cp_async_commit();
    };
    // Expand a packed q8 tile (17 eight-byte units a row, KB bytes rows) into the f16 tile (PQ words a row) in
    // place: every thread first pulls its units and scales into registers, a barrier separates the read phase
    // from the write phase, so the wider f16 footprint can never clobber an unread source byte.
    auto deq = [&](u16* tile) {
        unsigned lo[5], hi[5]; float sc[5];
#pragma unroll
        for (int rbk = BK * 17 - 1 - tid, n = 0; rbk >= 0; rbk -= 128, n++) {
            int rr = rbk / 17, u = rbk - rr * 17;
            const unsigned char* src = (const unsigned char*)tile + rr * KB;
            lo[n] = *(const unsigned*)(src + u * 8);
            hi[n] = *(const unsigned*)(src + u * 8 + 4);
            sc[n] = h2f(*(const u16*)(src + HD + 2 * (u >> 2)));
        }
        __syncthreads();
#pragma unroll
        for (int rbk = BK * 17 - 1 - tid, n = 0; rbk >= 0; rbk -= 128, n++) {
            int rr = rbk / 17, u = rbk - rr * 17, v = rr * PQ + u * 8;
            float s = sc[n]; unsigned x = lo[n], y = hi[n];
            *(u32*)(tile + v) = h2pack(rh((signed char)(x & 0xff) * s), rh((signed char)(x >> 8 & 0xff) * s));
            *(u32*)(tile + v + 2) = h2pack(rh((signed char)(x >> 16 & 0xff) * s), rh((signed char)((x >> 24) & 0xff) * s));
            *(u32*)(tile + v + 4) = h2pack(rh((signed char)(y & 0xff) * s), rh((signed char)(y >> 8 & 0xff) * s));
            *(u32*)(tile + v + 6) = h2pack(rh((signed char)(y >> 16 & 0xff) * s), rh((signed char)((y >> 24) & 0xff) * s));
        }
    };
    ld(kmin, ks, kc, kc_new);
    ld_v(kmin, vs, vc, vc_new);
    for (int k0 = kmin; k0 <= last; k0 += BK) {
        cp_async_wait<1>();
        __syncthreads();
        if constexpr (K_MODE == 1) {
            deq(ks);
            __syncthreads();
        }
        float s[BK / 8][4] = {};
        {
            const int l16 = lane & 15, w0 = STRATA_WMMA_K0(lane);
            float* sw = st + warp * 16 * PW;
            const u16* qrow = qs + (warp * 16 + l16) * PQ + w0;
#pragma unroll
            for (int kg = 0; kg < BK / 16; kg++) {
                strata_hip::strata_f8 acc;
#pragma unroll
                for (int i = 0; i < 8; i++) acc[i] = 0.0f;
                const u16* krow = ks + (kg * 16 + l16) * PQ + w0;
#pragma unroll
                for (int kk = 0; kk < HD; kk += 16)
                    acc = strata_hip::strata_wmma(strata_hip::strata_ld_wmma(qrow + kk), strata_hip::strata_ld_wmma(krow + kk), acc);
#pragma unroll
                for (int i = 0; i < 8; i++) sw[STRATA_WMMA_ROW(lane, i) * PW + kg * 16 + l16] = acc[i];
            }
            __syncwarp();
#pragma unroll
            for (int ng = 0; ng < BK / 8; ng++)
#pragma unroll
                for (int i = 0; i < 4; i++)
                    s[ng][i] = sw[(g + 8 * (i >> 1)) * PW + ng * 8 + 2 * t4 + (i & 1)];
        }
        __syncthreads();
        if (k0 + BK <= last) ld(k0 + BK, ks, kc, kc_new);
        else cp_async_commit();
        float mx[2] = {m[0], m[1]};
        for (int ng = 0; ng < BK / 8; ng++)
            for (int e = 0; e < 4; e++) {
                int key = k0 + ng * 8 + 2 * t4 + (e & 1), rw = e >> 1;
                if (key > qp[rw] || (win > 0 && key + win <= qp[rw])) {
                    s[ng][e] = -INFINITY;
                } else {
                    int dist = qp[rw] - key;
                    if (dist < ext) {
                        const float* rrow = rs + (warp * 16 + g + 8 * rw) * 32;
                        const float* br = bias + (size_t)dist * nr;
                        float b = 0.f;
                        for (int c = 0; c < nr; c++) b += rrow[c] * br[c];
                        s[ng][e] += b;
                    }
                }
                mx[rw] = fmaxf(mx[rw], s[ng][e]);
            }
        float c[2], ms[2];
        for (int rw = 0; rw < 2; rw++) {
            mx[rw] = fmaxf(mx[rw], __shfl_xor_sync(0xffffffff, mx[rw], 1));
            mx[rw] = fmaxf(mx[rw], __shfl_xor_sync(0xffffffff, mx[rw], 2));
            ms[rw] = mx[rw] == -INFINITY ? 0.0f : mx[rw];
            c[rw] = expf(m[rw] - ms[rw]);
            m[rw] = mx[rw];
            l[rw] *= c[rw];
        }
        for (int ng = 0; ng < BK / 8; ng++)
            for (int e = 0; e < 4; e++) { float p = expf(s[ng][e] - ms[e >> 1]); s[ng][e] = p; l[e >> 1] += p; }
#pragma unroll
        for (int d = 0; d < HD / 8; d++) { o[d][0] *= c[0]; o[d][1] *= c[0]; o[d][2] *= c[1]; o[d][3] *= c[1]; }
        cp_async_wait<1>();
        __syncthreads();
        if constexpr (V_MODE == 1) {
            deq(vs);
            __syncthreads();
        }
        {
            const int l16 = lane & 15, w0 = STRATA_WMMA_K0(lane);
#pragma unroll
            for (int ng = 0; ng < BK / 8; ng++) {
                *(u32*)(ps + (warp * 16 + g) * PW + ng * 8 + 2 * t4) = h2pack(s[ng][0], s[ng][1]);
                *(u32*)(ps + (warp * 16 + g + 8) * PW + ng * 8 + 2 * t4) = h2pack(s[ng][2], s[ng][3]);
            }
            __syncwarp();
            float* sw = st + warp * 256;
#pragma unroll
            for (int dt = 0; dt < HD / 16; dt++) {
                strata_hip::strata_f8 acc;
#pragma unroll
                for (int i = 0; i < 8; i++) acc[i] = 0.0f;
#pragma unroll
                for (int kg = 0; kg < BK / 16; kg++) {
                    const u16* pa = ps + (warp * 16 + l16) * PW + kg * 16 + w0;
                    const u16* pb = vs + (kg * 16 + w0) * PQ + dt * 16 + l16;
                    acc = strata_hip::strata_wmma(strata_hip::strata_ld_wmma(pa), strata_hip::strata_ld_wmma_t(pb, PQ), acc);
                }
#pragma unroll
                for (int i = 0; i < 8; i++) sw[STRATA_WMMA_ROW(lane, i) * 16 + l16] = acc[i];
                __syncwarp();
#pragma unroll
                for (int rw = 0; rw < 2; rw++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        o[2 * dt][2 * rw + e] += sw[(g + 8 * rw) * 16 + 2 * t4 + e];
                        o[2 * dt + 1][2 * rw + e] += sw[(g + 8 * rw) * 16 + 8 + 2 * t4 + e];
                    }
                __syncwarp();
            }
        }
        __syncthreads();
        if (k0 + BK <= last) ld_v(k0 + BK, vs, vc, vc_new);
        else cp_async_commit();
    }
    for (int rw = 0; rw < 2; rw++) {
        l[rw] += __shfl_xor_sync(0xffffffff, l[rw], 1);
        l[rw] += __shfl_xor_sync(0xffffffff, l[rw], 2);
    }
#pragma unroll
    for (int rw = 0; rw < 2; rw++) {
        int t = q0 + warp * 16 + g + 8 * rw;
        if (t >= nt) continue;
        float* orow = outp + (size_t)t * nh * HD + h * HD;
        const float* gt = gate + (size_t)t * nh * HD + h * HD;
        float sk = sink[(size_t)t * nh + h];
        float M = fmaxf(m[rw], sk);
        float sc = m[rw] == -INFINITY ? 0.0f : expf(m[rw] - M);
        float den = l[rw] * sc + expf(sk - M);
        float inv = den > 0.0f ? sc / den : 0.0f;
#pragma unroll
        for (int d = 0; d < HD / 8; d++)
            for (int e = 0; e < 2; e++) {
                int col = d * 8 + 2 * t4 + e;
                orow[col] = o[d][2 * rw + e] * inv * sigmoid(gt[col]);
            }
    }
}
#else
extern "C" __global__ void __launch_bounds__(128) ink_attn_prefill_128_wm(const float*, const float*, const float*,
        const float*, const u16*, const u16*, const u16*, const u16*, const float*, float*, int, int, int, int,
        int, int, int, int) { __trap(); }
#endif
// The same attention for a layer that sees every key, where the K/V rows of a long prompt do not stay in the cache.
// The arithmetic of a (query, key) pair and the order of the keys are those of ink_attn_prefill_t: same bits.
template <int PER>
__device__ void ink_attn_prefill_sh_t(const float* q, const float* r, const float* sink, const float* gate,
                                   const u16* kc, const u16* vc, const u16* kc_new, const u16* vc_new,
                                   const float* bias, float* outp,
                                   int pos, int nt, int nh, int nkv, int nr, int ext, int ring, int win) {
    // A block is one K/V head and a group of tokens: one warp for each (token, query head of the K/V head). The
    // block reads the K and V rows of 32 keys once, into shared memory, and every warp takes them from there
    // (each warp read them from the cache itself: the same rows, once a warp).
    constexpr int HD = 32 * PER, TK = 32;
    extern __shared__ float skv[];  // TK * HD values of K, then TK * HD values of V
    float* sk = skv; float* sv = skv + TK * HD;
    int g = nh / nkv, kh = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31, tb = (blockDim.x >> 5) / g;
    int t0 = blockIdx.x * tb, t = t0 + w / g, h = kh * g + w % g, kw = nkv * HD;
    bool live = t < nt;
    if (!live) t = nt - 1;
    int q_pos = pos + t;
    int start = (win > 0 && q_pos + 1 > win) ? (q_pos + 1 - win) : 0;
    int kbeg = (win > 0 && pos + t0 + 1 > win) ? (pos + t0 + 1 - win) : 0, kend = pos + min(nt, t0 + tb) - 1;
    float scale = 1.f / sqrtf((float)HD);
    float qv[PER], acc[PER];
    for (int j = 0; j < PER; j++) {
        qv[j] = q[((size_t)t * nh + h) * HD + lane + 32 * j] * scale;
        acc[j] = 0.f;
    }
    float sink_val = sink[(size_t)t * nh + h];
    float r_reg = (nr <= 32 && lane < nr) ? r[((size_t)t * nh + h) * nr + lane] : 0.f;
    float m = 0.f, l = 1.f;
    for (int k0 = kbeg; k0 <= kend; k0 += TK) {
        int n = min(TK, kend + 1 - k0);
        // Row of key k0 in the old rows: a ring of `ring` rows on a sliding layer.
        int r0 = win > 0 ? k0 % ring : k0;
        for (int i = threadIdx.x; i < n * HD; i += blockDim.x) {
            int key = i / HD, kp = k0 + key;
            bool use_new = kc_new && kp >= pos;
            size_t row = use_new ? (size_t)(kp - pos) : (size_t)(r0 + key >= ring ? r0 + key - ring : r0 + key);
            size_t off = row * kw + (size_t)kh * HD + i % HD;
            sk[i] = ldkv1<K_MODE, TQ_KBITS>(use_new ? kc_new : kc, off, HD);
            sv[i] = ldkv1<V_MODE, TQ_VBITS>(use_new ? vc_new : vc, off, HD);
        }
        __syncthreads();
        if (live) for (int i = max(start - k0, 0); i < n && k0 + i <= q_pos; i++) {
            const float* kr = sk + i * HD + lane;
            const float* vr = sv + i * HD + lane;
            float s = 0.f;
            for (int j = 0; j < PER; j++) s += qv[j] * kr[32 * j];
            s = warp_sum(s);
            int dist = q_pos - k0 - i;
            float b = 0.f;
            if (dist < ext) {
                if (nr <= 32) {
                    b = lane < nr ? r_reg * bias[dist * nr + lane] : 0.f;
                } else {
                    for (int c = lane; c < nr; c += 32) b += r[((size_t)t * nh + h) * nr + c] * bias[dist * nr + c];
                }
                b = warp_sum(b);
            }
            float logit = s + b - sink_val;
            float mn = fmaxf(m, logit), c = expf(m - mn), e = expf(logit - mn);
            l = l * c + e;
            for (int j = 0; j < PER; j++) acc[j] = e * vr[32 * j] + acc[j] * c;
            m = mn;
        }
        __syncthreads();
    }
    if (!live) return;
    float inv = 1.f / l;
    for (int j = 0; j < PER; j++) {
        int col = lane + 32 * j;
        size_t idx = ((size_t)t * nh + h) * HD + col;
        outp[idx] = acc[j] * inv * sigmoid(gate[idx]);
    }
}
#define DEF_INK_PREFILL_SH(HD) \
    extern "C" __global__ void __launch_bounds__(1024) ink_attn_prefill_sh_##HD( \
            const float* q, const float* r, const float* sink, const float* gate, \
            const u16* kc, const u16* vc, const u16* kc_new, const u16* vc_new, \
            const float* bias, float* outp, \
            int pos, int nt, int nh, int nkv, int nr, int ext, int ring, int win) { \
        ink_attn_prefill_sh_t<HD / 32>(q, r, sink, gate, kc, vc, kc_new, vc_new, bias, outp, pos, nt, nh, nkv, nr, ext, ring, win); \
    }
DEF_INK_PREFILL_SH(32) DEF_INK_PREFILL_SH(64) DEF_INK_PREFILL_SH(128)
template <int HD, int G>
__device__ void attn_decode_llama(const float* q, const u16* kc, const u16* vc, float* part, const int* step,
                                  const int* sel, int nh, int nkv, float scale, int bx, int win) {
    constexpr int R = (HD + 255) / 256;
    if (sel && sel[0] < 0) sel = nullptr;
    int base = sel ? 0 : (win > 0 ? max(step[0] + 1 - win, 0) : 0);
    int n_pos = sel ? sel[0] : step[0] + 1 - base, ns = gridDim.y, n_kv = (n_pos + 255) / 256 * 256;
    int nc = n_kv >= 512 ? LLAMA_NTH : 1, cs = (n_kv + nc - 1) / nc;
    int p0 = blockIdx.y * cs, p1 = blockIdx.y < nc ? min(n_pos, p0 + cs) : 0;
    int h0 = bx * G, g = h0 / (nh / nkv), w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    extern __shared__ float sqh[];  // G * HD rounded query values (the launch gives 8 * hd floats)
    __shared__ float ss[G][32];
    for (int i = threadIdx.x; i < G * HD; i += blockDim.x) sqh[i] = rh(q[h0 * HD + i]);
    float acc[G][R], m[G], l[G];
    for (int i = 0; i < G; i++) { m[i] = -INFINITY; l[i] = 0.0f; for (int r = 0; r < R; r++) acc[i][r] = 0.0f; }
    __syncthreads();
    for (int t0 = p0; t0 < p1; t0 += 32) {
        int n = min(32, p1 - t0);
        for (int j = w; j < n; j += nw) {
            const u16* kr = kc + ((size_t)(sel ? sel[1 + t0 + j] : base + t0 + j) * nkv + g) * HD;
            for (int i = 0; i < G; i++) {
                float s = 0.0f;
                for (int d = lane; d < HD; d += 32) s += sqh[i * HD + d] * h2f(kr[d]);
                s = warp_sum(s);
                if (lane == 0) ss[i][j] = s * scale;
            }
        }
        __syncthreads();
        for (int j = 0; j < n; j++) {
            const u16* vr = vc + ((size_t)(sel ? sel[1 + t0 + j] : base + t0 + j) * nkv + g) * HD;
            for (int i = 0; i < G; i++) {
                float s = ss[i][j], ms = 1.0f, vs = 1.0f;
                if (s > m[i]) { ms = expf(m[i] - s); m[i] = s; for (int r = 0; r < R; r++) acc[i][r] = rh(acc[i][r] * ms); }
                else vs = expf(s - m[i]);
                for (int r = 0; r < R; r++) {
                    int d = threadIdx.x + 256 * r;
                    if (d < HD) acc[i][r] = rh(fmaf(h2f(vr[d]), vs, acc[i][r]));
                }
                l[i] = l[i] * ms + vs;
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < G; i++) {
        float* pp = part + ((size_t)(h0 + i) * ns + blockIdx.y) * (HD + 2);
        for (int r = 0; r < R; r++) { int d = threadIdx.x + 256 * r; if (d < HD) pp[d] = acc[i][r]; }
        if (threadIdx.x == 0) { pp[HD] = m[i]; pp[HD + 1] = l[i]; }
    }
}

// Split-position decode attention. grid = (nh / G, ns splits): block (b, s) serves the G query heads b*G .. b*G+G-1
// (one KV head) over an ns-th of the positions, so each K/V row is read once for all G heads. The block walks its
// share in chunks of 32 positions (4 per warp, lane owns PER = hd / 32 consecutive dims): warps compute the chunk's
// scores, warp h runs the online softmax of head h over the chunk, then warps add the weighted V rows. All warps
// share one running max per head, so their partials just add up. The block writes per head its unnormalized partial
// [acc (hd) | max | sum] to part; attn_merge combines the splits.
// CP (f16 cache, the GQA entry point, head_dim 128 or 256): each lane copies its own slice of the next two chunks
// into shared memory while the block works on this one (cp.async on sm_80+, a synchronous store on sm_70, at the
// same program point). Only the lane that copies a slice reads it, so the copies need no barriers of their own.
// KV1: one chunk buffer, whose K and V halves each lane refills with the next chunk as soon as it has read them
// into registers.
// sel (QSA): when not null and sel[0] >= 0, the block attends to the sel[0] cells sel[1 ..] instead of 0 ..= step[0].
// PAGED: kc/vc are the layer's pool K/V bases and each key position resolves through the page table to a pool slot
// (>= 0) or the ring slot (-1 - ring); the resolved physical position feeds the same flat (phys * nkv + kh) * hd
// addressing, so only the row source differs (paged_kv_row's math, per position). A separate template instantiation,
// so the contiguous codegen is untouched; the paged params are dead (and dropped) in the contiguous one.
template <int PER, int G, bool CP = false, bool KV1 = false, bool PAGED = false>
__device__ void attn_decode_t(const float* q, const u16* kc, const u16* vc, float* part, const int* step,
                              const int* sel, int nh, int nkv, float scale, int bx, int win,
                              const u16* ring_k, const u16* ring_v, const int* page_table, int page_size) {
    constexpr int hd = PER * 32, C = 32, J = C / 8;  // positions per chunk, per warp
#if LLAMA_Q8
    return attn_decode_llama<hd, G>(q, kc, vc, part, step, sel, nh, nkv, scale, bx, win);
#endif
    // At least 16 positions per split: short contexts use few blocks instead of many near-empty ones.
    if (sel && sel[0] < 0) sel = nullptr;
    int base = sel ? 0 : (win > 0 ? max(step[0] + 1 - win, 0) : 0);
    auto cell = [&](int i) { return sel ? sel[1 + i] : base + i; };
    int n_pos = sel ? sel[0] : step[0] + 1 - base, ns = gridDim.y, per_s = max((n_pos + ns - 1) / ns, 16);
    int p0 = blockIdx.y * per_s, p1 = min(n_pos, p0 + per_s);
    if (p0 >= n_pos) {  // empty split
        for (int i = 0; i < G; i++)
            for (int d = threadIdx.x; d < hd + 2; d += blockDim.x)
                part[((size_t)(bx * G + i) * ns + blockIdx.y) * (hd + 2) + d] = d == hd ? -INFINITY : 0.0f;
        return;
    }
    extern __shared__ float sq[];  // G * hd query values, then nw * hd warp partials; with CP the K/V chunks at 8 * hd
    constexpr int ST = KV1 ? 1 : 2;
    u16* kb = (u16*)(sq + 8 * hd);  // [ST][K, V][C][hd]
    __shared__ float ss[G][C], sc[G], sm[G], sl[G];
    int h0 = bx * G, g = h0 / (nh / nkv), w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    // The K / V row start of logical position `pos` for this block's KV head (`g`), as ldkv/cp_async take it:
    // PAGED resolves the position through the page table to the pool (slot >= 0) or the ring slab (-1 - ring), and
    // the physical position feeds the same flat (phys * nkv + g) row addressing; contiguous is the cache base at
    // the logical position. The row stride is the side's KV mode's layout in u16 units (hd f16 values, hd i8 +
    // hd/32 f16 scales, hd/2 nibbles + scales, 3hd/8 codes + scales + mins, or the turbo layout), so the returned
    // base sits at the row's byte start and ldkv's within-row offset (lane * PER) lands on the right values — the
    // flat-offset form ldkv's quantized branches expect, resolved per position for the paged case.
    auto stride_u16 = [](int mode) {
        if (mode == 0) return hd;
        if (mode == 1) return (hd + hd / 16) / 2;
        if (mode == 3) return 3 * hd / 16;
        if (mode == 5) return 3 * hd / 16 + (hd + 127) / 128;  // turbo3
        if (mode == 7) return 11 * hd / 32;                    // q5
        return (hd / 2 + hd / 16) / 2;  // modes 2, 4, 6: packed codes + scales
    };
    auto krow = [&](int pos) -> const u16* {
        if constexpr (PAGED) {
            int slot = page_table[pos / page_size];
            int sp = slot >= 0 ? slot : (slot < -2147483647 ? 0 : -1 - slot);
            return (slot >= 0 ? kc : ring_k) + ((size_t)(sp * page_size + pos % page_size) * nkv + g) * stride_u16(K_MODE);
        }
        return kc + ((size_t)pos * nkv + g) * stride_u16(K_MODE);
    };
    auto vrow = [&](int pos) -> const u16* {
        if constexpr (PAGED) {
            int slot = page_table[pos / page_size];
            int sp = slot >= 0 ? slot : (slot < -2147483647 ? 0 : -1 - slot);
            return (slot >= 0 ? vc : ring_v) + ((size_t)(sp * page_size + pos % page_size) * nkv + g) * stride_u16(V_MODE);
        }
        return vc + ((size_t)pos * nkv + g) * stride_u16(V_MODE);
    };
    for (int i = threadIdx.x; i < G * hd; i += blockDim.x) sq[i] = q[h0 * hd + i];
#if TURBO(K_MODE)
    __syncthreads();
    if (w == 0) {
        for (int i = 0; i < G; i++) {
            for (int gg = 0; gg < hd / 128; gg++) {
                int base = i * hd + gg * 128 + 4 * lane;
                float4 v = make_float4(sq[base], sq[base+1], sq[base+2], sq[base+3]);
                tq_wht4(v, lane, false);
                sq[base]=v.x; sq[base+1]=v.y; sq[base+2]=v.z; sq[base+3]=v.w;
            }
        }
    }
    __syncthreads();
#endif
    float acc[G][PER], m = -INFINITY, l = 0.0f;  // m, l: running max and sum of head w (warps w < G)
#pragma unroll
    for (int i = 0; i < G; i++)
        for (int d = 0; d < PER; d++) acc[i][d] = 0.0f;
    // Positions past p1 copy or load the row p1 - 1 and keep zeros: a select, not a branch around the loads.
    // cp(c0, b, kv): copy this lane's K (kv bit 0) and V (bit 1) slices of the chunk at c0 into buffer b, as one
    // cp.async group on sm_80+ (no group to commit on sm_70, where the copies are synchronous).
    auto cp = [&](int c0, int b, int kv) {
        if (c0 < p1)
#pragma unroll
            for (int j = 0; j < J; j++) {
                int pos = cell(min(c0 + w * J + j, p1 - 1));
                const u16* sk = krow(pos) + lane * PER, *sv = vrow(pos) + lane * PER;
                u16 *dk = kb + ((b * 2) * C + w * J + j) * hd + lane * PER, *dv = dk + C * hd;
                if constexpr (PER == 8) { if (kv & 1) cp_async16(dk, sk, true); if (kv & 2) cp_async16(dv, sv, true); }
                else { if (kv & 1) cp_async8(dk, sk, true); if (kv & 2) cp_async8(dv, sv, true); }
            }
        cp_async_commit();
    };
    if constexpr (KV1) { cp(p0, 0, 1); cp(p0, 0, 2); }
    else if constexpr (CP) { cp(p0, 0, 3); cp(p0 + C, 1, 3); }
    __syncthreads();
    for (int c0 = p0, it = 0; c0 < p1; c0 += C, it++) {
        unsigned kr[J][PER / 2], vr[J][PER / 2];
        // Two stages: groups commit as chunks 0 1 2 ..., so all but the newest gives this chunk. KV1 (one stage):
        // groups commit as K0 V0 K1 V1 ..., so all but the newest gives this chunk's K here and its V further down.
        // On sm_70 cp_async_wait is empty and each copy already happened in this lane's program order: no barrier.
        if constexpr (CP) {
            cp_async_wait<1>();  // sm_80+: chunk it%2 landed; sm_70: same-lane copy, no barrier needed
            asm volatile("" ::: "memory");  // the reads below stay after the wait
        }
#pragma unroll
        for (int j = 0; j < J; j++) {
            int t = c0 + w * J + j;
            if constexpr (CP) {
                const u16* sk = kb + (((it % ST) * 2) * C + w * J + j) * hd + lane * PER;
                ldh_raw<PER>(sk, kr[j]);
                if constexpr (!KV1) ldh_raw<PER>(sk + C * hd, vr[j]);
            } else {
                int pos = cell(min(t, p1 - 1));
                ldkv<K_MODE, PER, TQ_KBITS>(krow(pos), lane * PER, hd, kr[j]);
                ldkv<V_MODE, PER, TQ_VBITS>(vrow(pos), lane * PER, hd, vr[j]);
            }
            for (int d = 0; d < PER / 2; d++) if (t >= p1) kr[j][d] = vr[j][d] = 0;
        }
        if constexpr (KV1) {
            asm volatile("" ::: "memory");
            cp(c0 + C, 0, 1);
        }
        float kf[J][PER], p[J * G];
#pragma unroll
        for (int j = 0; j < J; j++)
            for (int d = 0; d < PER; d++) kf[j][d] = hraw(kr[j], d);
#pragma unroll
        for (int i = 0; i < G; i++) {
            float qv[PER];
            for (int d = 0; d < PER; d += 2) *(float2*)&qv[d] = *(const float2*)&sq[i * hd + lane * PER + d];
#pragma unroll
            for (int j = 0; j < J; j++) {
                float s = 0.0f;
                for (int d = 0; d < PER; d++) s += qv[d] * kf[j][d];
                p[j * G + i] = s;
            }
        }
        {
            constexpr int L = 32 / (J * G);  // lanes holding each score
            float s = warp_sum_scatter<J * G>(p);
            int k = lane / L, j = k / G;
            if (lane % L == 0) ss[k % G][w * J + j] = c0 + w * J + j < p1 ? s * scale : -INFINITY;
        }
        __syncthreads();
        if (w < G) {  // the chunk holds at least one position, so mn is finite
            float s = ss[w][lane], mn = fmaxf(m, warp_max(s)), e = expf(s - mn), cs = expf(m - mn);
            ss[w][lane] = e;
            l = l * cs + warp_sum(e); m = mn;
            if (lane == 0) sc[w] = cs;
        }
        __syncthreads();
        // V here, not between the rescale and the adds below: the refill's branch would split them, and they would
        // contract into other FMAs than in the two-stage path.
        if constexpr (KV1) {
            cp_async_wait<1>();  // sm_80+: this chunk's V landed; sm_70: same-lane copy, no barrier needed
            asm volatile("" ::: "memory");
#pragma unroll
            for (int j = 0; j < J; j++) {
                ldh_raw<PER>(kb + (C + w * J + j) * hd + lane * PER, vr[j]);
                for (int d = 0; d < PER / 2; d++) if (c0 + w * J + j >= p1) vr[j][d] = 0;
            }
            asm volatile("" ::: "memory");
            cp(c0 + C, 0, 2);
        }
#pragma unroll
        for (int i = 0; i < G; i++) {
            float cs = sc[i];
            for (int d = 0; d < PER; d++) acc[i][d] *= cs;
        }
#pragma unroll
        for (int j = 0; j < J; j++)
#pragma unroll
            for (int i = 0; i < G; i++) {
                float e = ss[i][w * J + j];
                for (int d = 0; d < PER; d++) acc[i][d] += e * hraw(vr[j], d);
            }
        __syncthreads();  // every lane has read buffer it%2 (lines above), so refilling it cannot clobber a live read
        if constexpr (CP && !KV1) cp(c0 + 2 * C, it % 2, 3);
    }
    if (w < G && lane == 0) { sm[w] = m; sl[w] = l; }
    float* sacc = sq;  // the queries are no longer needed (the loop ends on a barrier)
    // With CP the K/V buffers are free too (no copy is pending), so the partials of all G heads fit at once.
    if constexpr (CP && G * 8 <= 8 + 32 * ST) {
#pragma unroll
        for (int i = 0; i < G; i++)
            for (int d = 0; d < PER; d++) sacc[(i * nw + w) * hd + lane * PER + d] = acc[i][d];
        __syncthreads();
        for (int x = threadIdx.x; x < G * hd; x += blockDim.x) {
            int i = x / hd, d = x % hd;
            float o = 0.0f;
            for (int k = 0; k < nw; k++) o += sacc[(i * nw + k) * hd + d];
            part[((size_t)(h0 + i) * ns + blockIdx.y) * (hd + 2) + d] = o;
        }
        if (threadIdx.x < G) {
            float* pp = part + ((size_t)(h0 + threadIdx.x) * ns + blockIdx.y) * (hd + 2);
            pp[hd] = sm[threadIdx.x]; pp[hd + 1] = sl[threadIdx.x];
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < G; i++) {
        for (int d = 0; d < PER; d++) sacc[w * hd + lane * PER + d] = acc[i][d];
        __syncthreads();
        float* pp = part + ((size_t)(h0 + i) * ns + blockIdx.y) * (hd + 2);
        for (int d = threadIdx.x; d < hd; d += blockDim.x) {
            float o = 0.0f;
            for (int k = 0; k < nw; k++) o += sacc[k * hd + d];
            pp[d] = o;
        }
        if (threadIdx.x == 0) { pp[hd] = sm[i]; pp[hd + 1] = sl[i]; }
        __syncthreads();
    }
}

// Two kernels, both in the decode graph unless gq_min fixes the regime; exactly one does work for a given context length. Below gq_min positions,
// nt query tokens: block x serves token x % nt and head block x / nt (tokens side by side, so their blocks run at
// the same time and share K/V rows in L2), with q, part and step at that token's offsets (pz part floats per token).
// attn_decode (grid (nh, ns1 splits)) serves one head per block. From gq_min on, attn_decode_gqa (grid (nh / G, splits))
// serves the G query heads of a KV head per block, reading each K/V row once; it needs ~230 registers per thread,
// so it is a separate entry point to keep attn_decode's occupancy. Both have one entry point per head size
// (attn_decode_128, ...): a switch over hd would give every size the registers of the largest.
#define ATT_ARGS const float* q, const u16* kc, const u16* vc, float* part, const int* step, int nh, int nkv, int hd, \
                 float scale, int gq_min, int pz, int nt, const int* sel, int sst, const float* sink, int win, const u64* kvt
// kvt: token t reads its own sequence's caches, kvt[2t] and kvt[2t + 1] (see rms_norm_rope).
#define ATT_TOK int t = blockIdx.x % nt; q += (size_t)t * nh * hd; part += (size_t)t * pz; step += 2 * t; if (sel) sel += (size_t)t * sst; \
                if (kvt) { kc = (const u16*)kvt[2 * t]; vc = (const u16*)kvt[2 * t + 1]; }
#define ATT_RUN(G) attn_decode_t<PER, G>(q, kc, vc, part, step, sel, nh, nkv, scale, blockIdx.x / nt, win, nullptr, nullptr, nullptr, 0)
// The HIP launcher has no cp.async staging and asks for no K/V shared chunks (src/hip/mod.rs), so the HIP build must
// not instantiate them: a CP kernel would write past the end of that block's shared memory.
#define ATT_RUN_CP(G) attn_decode_t<PER, G, !STRATA_HIP && (K_MODE == 0 && V_MODE == 0) && (PER == 4 || (PER == 8 && __CUDA_ARCH__ >= 800))>(q, kc, vc, part, step, sel, nh, nkv, scale, blockIdx.x / nt, win, nullptr, nullptr, nullptr, 0)
#define DEF_ATT(HD)                                                                                          \
    extern "C" __global__ void attn_decode_##HD(ATT_ARGS) {                                                  \
        constexpr int PER = HD / 32; ATT_TOK                                                                 \
        if (step[0] + 1 < gq_min) ATT_RUN(1);                                                                \
    }                                                                                                        \
    extern "C" __global__ void attn_decode_gqa_##HD(ATT_ARGS) {                                              \
        constexpr int PER = HD / 32; ATT_TOK                                                                 \
        if (step[0] + 1 < gq_min) return;                                                                    \
        switch (nh * nt / gridDim.x) {                                                                       \
            case 1: ATT_RUN_CP(1); break;                                                                    \
            case 2: ATT_RUN_CP(2); break;                                                                    \
            case 4: if constexpr (PER <= 16) ATT_RUN_CP(4); break;                                           \
            case 8: if constexpr (PER <= 8) ATT_RUN_CP(8); break;                                            \
        }                                                                                                    \
    }
DEF_ATT(64) DEF_ATT(128) DEF_ATT(256) DEF_ATT(512)

// The paged decode entries: kc/vc are the layer's pool bases, and each key position resolves through the page table
// to a pool slot or the ring slab (attn_decode_t's PAGED instantiation). The two-launch shape, the QSA sel lists, the
// splits and attn_merge are attn_decode's; kvt stays null (one sequence). Separate entry points, so the contiguous
// codegen above is untouched.
#define ATT_ARGS_PAGED ATT_ARGS, const u16* ring_k, const u16* ring_v, const int* page_table, int page_size
#define ATT_RUN_P(G) attn_decode_t<PER, G, false, false, true>(q, kc, vc, part, step, sel, nh, nkv, scale, blockIdx.x / nt, win, ring_k, ring_v, page_table, page_size)
#define DEF_ATT_PAGED(HD)                                                                                     \
    extern "C" __global__ void attn_decode_paged_##HD(ATT_ARGS_PAGED) {                                     \
        constexpr int PER = HD / 32; ATT_TOK                                                                 \
        if (step[0] + 1 < gq_min) ATT_RUN_P(1);                                                              \
    }                                                                                                       \
    extern "C" __global__ void attn_decode_gqa_paged_##HD(ATT_ARGS_PAGED) {                                 \
        constexpr int PER = HD / 32; ATT_TOK                                                                 \
        if (step[0] + 1 < gq_min) return;                                                                    \
        switch (nh * nt / gridDim.x) {                                                                       \
            case 1: ATT_RUN_P(1); break;                                                                     \
            case 2: ATT_RUN_P(2); break;                                                                     \
            case 4: if constexpr (PER <= 16) ATT_RUN_P(4); break;                                           \
            case 8: if constexpr (PER <= 8) ATT_RUN_P(8); break;                                            \
        }                                                                                                   \
    }
DEF_ATT_PAGED(64) DEF_ATT_PAGED(128) DEF_ATT_PAGED(256) DEF_ATT_PAGED(512)
// attn_decode_gqa for G = 4 at head_dim 128 with the f16 cache (Qwen3-4B and 8B, Llama 3 8B): one K/V stage
// refilled as soon as a lane has read it, and 80 registers, so 3 blocks share an SM (72 to 61 us per layer for
// Qwen3-4B at 4K on a 3060).
// Other group sizes lose with it: G = 8 spills its 32 accumulators, G = 2 gains nothing from the third block.
extern "C" __global__ void __launch_bounds__(256, 3) attn_decode_gqa4_128(ATT_ARGS) {
    constexpr int PER = 4; ATT_TOK
    if (step[0] + 1 < gq_min) return;
    if constexpr (K_MODE == 0 && V_MODE == 0) attn_decode_t<PER, 4, true, true>(q, kc, vc, part, step, sel, nh, nkv, scale, blockIdx.x / nt, win, nullptr, nullptr, nullptr, 0);
}

// grid = query heads: out = (sum of split partials) / (sum of split sums) * sigmoid(gate), gate skipped when qg is null. Split 0 is never empty.
// xq not null: out is also quantized there as quant_xq does (not under LLAMA_Q8, whose scales span 256 values).
extern "C" __global__ void attn_merge(const float* part, const float* qg, float* out, int hd, int ns, const int* step,
                                       int ns1, int gq_min, signed char* xq, const float* sink) {
    int h = blockIdx.x;
    part += (size_t)blockIdx.z * gridDim.x * ns * (hd + 2); step += 2 * blockIdx.z;
    if (qg) qg += (size_t)blockIdx.z * gridDim.x * 2 * hd;
    out += (size_t)blockIdx.z * gridDim.x * hd;
    if (step[0] + 1 < gq_min) ns = ns1;  // attn_decode ran, not attn_decode_gqa
    const float* pp = part + (size_t)h * ns * (hd + 2);
    __shared__ float ws[256];  // split max, then split weight (ns <= blockDim.x <= 256)
#if TURBO(V_MODE)
    __shared__ float ro[512];  // ungated attention output in the rotated domain (hd <= 512)
#endif
    if (threadIdx.x < ns) ws[threadIdx.x] = pp[threadIdx.x * (hd + 2) + hd];
    __syncthreads();
    float M = -INFINITY, L = 0.0f;
    for (int s = 0; s < ns; s++) M = fmaxf(M, ws[s]);
    if (sink) M = fmaxf(M, sink[h]);
    __syncthreads();
    if (threadIdx.x < ns) ws[threadIdx.x] = expf(ws[threadIdx.x] - M);
    __syncthreads();
    for (int s = 0; s < ns; s++) L += pp[s * (hd + 2) + hd + 1] * ws[s];
    if (sink) L += expf(sink[h] - M);
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float o = 0.0f;
        for (int s = 0; s < ns; s++) o += pp[s * (hd + 2) + d] * ws[s];
        o = o / L;
#if TURBO(V_MODE)
        ro[d] = o;  // keep the ungated value: inverse WHT must run before the Q gate
#else
        // Match main exactly: apply the Q gate before both the output write and the int8 copy.
        o = o * (qg ? sigmoid(qg[h * 2 * hd + hd + d]) : 1.0f);
        out[h * hd + d] = o;
        if (xq) {  // hd is a multiple of 32: a warp holds one scale's 32 values
            float mx = warp_max(fabsf(o)), id = mx > 0.0f ? 127.0f / mx : 0.0f;
            size_t n = (size_t)gridDim.x * hd, i = blockIdx.z * n + h * hd + d;
            xq[i] = (signed char)__float2int_rn(o * id);
            if ((threadIdx.x & 31) == 0) ((float*)(xq + gridDim.z * n))[i >> 5] = mx / 127.0f;
        }
#endif
    }
#if TURBO(V_MODE)
    __syncthreads();
    for (int g = 0; g < hd / 128; g++) {
        int base = g * 128 + 4 * threadIdx.x;
        if (threadIdx.x < 32) {
            float4 v = make_float4(ro[base], ro[base+1], ro[base+2], ro[base+3]);
            tq_wht4(v, threadIdx.x, true);
            ro[base]=v.x; ro[base+1]=v.y; ro[base+2]=v.z; ro[base+3]=v.w;
        }
    }
    __syncthreads();
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float o = ro[d] * (qg ? sigmoid(qg[h * 2 * hd + hd + d]) : 1.0f);
        out[h * hd + d] = o;
        if (xq) {
            float mx = warp_max(fabsf(o)), id = mx > 0.0f ? 127.0f / mx : 0.0f;
            size_t n = (size_t)gridDim.x * hd, i = blockIdx.z * n + h * hd + d;
            xq[i] = (signed char)__float2int_rn(o * id);
            if ((threadIdx.x & 31) == 0) ((float*)(xq + gridDim.z * n))[i >> 5] = mx / 127.0f;
        }
    }
#endif
}

// ---- MoE ----

// One warp routes one token: softmax over n logits, top-k (ties to the lower index), renormalized weights. Lane
// j < k gets the j-th expert's id and weight. The n <= 32 * TOPK_R logits stay in registers (lane holds
// i = lane + 32 r).
#define TOPK_R 16
// MiniCPM5 ranks sigmoid(logit)+bias but combines experts with sigmoid(logit), without the bias.
template<int R>
__device__ void minicpm5_select(const float* p, const float* bias, int n, int k, float extra_scale, int lane, int& id, float& w) {
    float prob[R];
    unsigned keys[R];
    for (int r = 0; r < R; r++) {
        int i = lane + 32 * r;
        prob[r] = i < n ? 1.0f / (1.0f + expf(-p[i])) : 0.0f;
        keys[r] = i < n ? ink_f2key(prob[r] + bias[i]) : 0;
    }
    float sum = 0.0f, mine = 0.0f;
    id = 0;
    for (int j = 0; j < k; j++) {
        unsigned bk = 0, bi = 0xffffffffu;
        for (int r = 0; r < R; r++) {
            unsigned i = lane + 32 * r;
            unsigned key = keys[r];
            if (key > bk) { bk = key; bi = i; }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        unsigned mk = warp_max_u(bk);
        bi = warp_min_u(bk == mk ? bi : 0xffffffffu);
#else
        unsigned mk = __reduce_max_sync(0xffffffff, bk);
        bi = __reduce_min_sync(0xffffffff, bk == mk ? bi : 0xffffffffu);
#endif
        float selected = 0.0f;
        // Keep the five candidates per lane in registers. A zero key cannot win.
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (bi == lane + 32 * r) { keys[r] = 0; selected = prob[r]; }
        }
        selected = __shfl_sync(0xffffffff, selected, bi & 31);
        if (lane == j) { id = bi; mine = selected; }
        sum += selected;
    }
    float scale = 1.0f / fmaxf(sum, 6.103515625e-5f);
    if (extra_scale != 0.0f) scale *= extra_scale;
    w = mine * scale;
}

__device__ void minicpm5_topk_warp(const float* p, const float* bias, int n, int k, float extra_scale, int lane, int& id, float& w) {
    if (n == 160) minicpm5_select<5>(p, bias, 160, k, extra_scale, lane, id, w);
    else minicpm5_select<TOPK_R>(p, bias, n, k, extra_scale, lane, id, w);
}

extern "C" __global__ void minicpm5_sigmoid_mul(float* x, const float* gate, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= sigmoid(gate[i]);
}

// grid = heads of n (256 threads): rms_norm in place, then RoPE on the neighbours (2i, 2i + 1). Head r is of token
// r / per, at position pos + r / per. fr: rope_freq's table, null for no rotation.
extern "C" __global__ void rms_norm_rope_pairs(float* x, const float* w, int n, float eps, int per, int pos, const double* fr) {
    float* o = x + (size_t)blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) s += o[i] * o[i];
    float sc = 1.0f / sqrtf(block_sum(s) / (float)n + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < n / 2; i += 256) {
        float a = o[2 * i] * sc * w[2 * i], b = o[2 * i + 1] * sc * w[2 * i + 1];
        if (fr) {
            double ds, dc;
            sincos((double)(pos + (int)blockIdx.x / per) * fr[i], &ds, &dc);
            float sn = (float)ds, c = (float)dc, r = a * c - b * sn;
            b = a * sn + b * c;
            a = r;
        }
        o[2 * i] = a;
        o[2 * i + 1] = b;
    }
}

extern "C" __global__ void minicpm5_router_topk(const float* p, const float* bias, int n, int k, float extra_scale, int* ids, float* wts) {
    int row = blockIdx.x, lane = threadIdx.x & 31, id;
    float weight;
    minicpm5_topk_warp(p + (size_t)row * n, bias, n, k, extra_scale, lane, id, weight);
    if (lane < k) { ids[(size_t)row * k + lane] = id; wts[(size_t)row * k + lane] = weight; }
}

__device__ void topk_warp(const float* p, int n, int k, float extra_scale, int lane, int& id, float& w, int sigmoid) {
    float v[TOPK_R];
#pragma unroll
    for (int r = 0; r < TOPK_R; r++) { int i = lane + 32 * r; v[r] = i < n ? p[i] : -INFINITY; }
    if (sigmoid) {
#pragma unroll
        for (int r = 0; r < TOPK_R; r++) v[r] = 1.0f / (1.0f + expf(-v[r]));
    } else {
        float m = -INFINITY;
#pragma unroll
        for (int r = 0; r < TOPK_R; r++) m = fmaxf(m, v[r]);
        m = warp_max(m);
        float s = 0.0f;
#pragma unroll
        for (int r = 0; r < TOPK_R; r++) if (lane + 32 * r < n) { v[r] = expf(v[r] - m); s += v[r]; }
        s = warp_sum(s);
#pragma unroll
        for (int r = 0; r < TOPK_R; r++) v[r] /= s;
    }
    unsigned taken = 0;
    float sum = 0.0f, mine = 0.0f;
    id = 0;
    for (int j = 0; j < k; j++) {
        // v >= 0, so its bits order like it; key = bits + 1 leaves 0 for "none". Max key, then the lowest index of it.
        unsigned bk = 0, bi = 0xffffffffu;
#pragma unroll
        for (int r = 0; r < TOPK_R; r++) {
            unsigned i = lane + 32 * r, key = __float_as_uint(v[r]) + 1;
            if (i < n && !(taken >> r & 1) && key > bk) { bk = key; bi = i; }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
        unsigned mk = warp_max_u(bk);
        bi = warp_min_u(bk == mk ? bi : 0xffffffffu);
#else
        unsigned mk = __reduce_max_sync(0xffffffff, bk);
        bi = __reduce_min_sync(0xffffffff, bk == mk ? bi : 0xffffffffu);
#endif
        float bv = __uint_as_float(mk - 1);
        if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
        if (lane == j) { id = bi; mine = bv; }
        sum += bv;
    }
    float scale = 1.0f / fmaxf(sum, 6.103515625e-5f);
    if (extra_scale != 0.0f) scale *= extra_scale;
    w = mine * scale;
}

// One warp per token (grid = tokens).
extern "C" __global__ void router_topk(const float* p, int n, int k, float extra_scale, int* ids, float* wts, int sigmoid) {
    int id, o = blockIdx.x * k + threadIdx.x;
    float w;
    topk_warp(p + (size_t)blockIdx.x * n, n, k, extra_scale, threadIdx.x, id, w, sigmoid);
    if (threadIdx.x < k) { ids[o] = id; wts[o] = w; }
}

// Decode routing of T tokens in one block (warp i routes tokens i, i + 8, ...): router_topk, the expert cache lookup
// (slots = table[ids], -1 = not resident; wh = weight of hits, else 0), then the routing (and h, if an expert missed)
// copied to the host-mapped mailbox `mb`, T stored in word 1 and the request flag raised. `mb` = 0: the cache is fully
// resident, there is no CPU part to tell, so every mailbox store is skipped (the ids, weights, slots and wh stay valid
// for moe_gemv/moe_combine). `pid` (may be 0): last token's ids, the next token's prefetch prediction.
//
// Host share (`hid` non-null, `hmin` > 0): when a token routes at least `hmin` experts that missed the cache, its last
// such expert is computed on the GPU from host memory (moe_gemv over the pinned weights, `GpuModel::host_exp`): hid
// holds its id (-1 elsewhere), wh its weight as for a hit, and the mailbox slot -2, which the CPU worker skips. hmin
// >= 2 leaves the CPU at least one expert, so the request and the combine's wait stay as they are.
extern "C" __global__ void moe_route(const float* p, int n, int k, float extra_scale, const int* table, int* ids,
                                     float* wts, int* slots, float* wh, const float* h, unsigned int* mb, int nh,
                                     int h_off, const int* step, int T, int* pid, int sigmoid, int* hid, int hmin) {
    __shared__ int miss;
    int lane = threadIdx.x & 31, kt = k * T;
    unsigned int seq = step[1];
    if (threadIdx.x == 0) miss = 0;
    __syncthreads();
    for (int t = threadIdx.x >> 5; t < T; t += blockDim.x >> 5) {
        int id;
        float w;
        topk_warp(p + (size_t)t * n, n, k, extra_scale, lane, id, w, sigmoid);
        int s = lane < k ? table[id] : 0;
        unsigned missed = __ballot_sync(0xffffffffu, lane < k && s < 0);
        int host = hid && hmin > 0 && __popc(missed) >= hmin ? 31 - __clz(missed) : -1;
        if (lane < k) {
            int o = t * k + lane;
            ids[o] = id; wts[o] = w; slots[o] = s; wh[o] = s >= 0 || lane == host ? w : 0.0f;
            if (hid) hid[o] = lane == host ? id : -1;
            if (mb) { mb[32 + o] = id; mb[32 + kt + o] = __float_as_uint(w); mb[32 + 2 * kt + o] = lane == host ? -2 : s; }
            if (pid && t == T - 1) pid[lane] = id;
            if (s < 0) miss = 1;
        }
    }
    __syncthreads();
    // No CPU part and so no flag to raise: nobody reads this layer's words (R2 of issue #34).
    if (!mb) return;
    if (threadIdx.x == 0) mb[1] = T;  // also read by routing() after the token
    // No miss: nobody waits on this layer. Raise only the skip flag, without the ~4 us system fence.
    if (!miss) { if (threadIdx.x == 0) ((volatile unsigned int*)mb)[2] = seq; return; }
    for (int i = threadIdx.x; i < nh * T; i += blockDim.x) mb[h_off + i] = __float_as_uint(h[i]);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned int*)mb = seq;
}

// Same mailbox and host-share path with MiniCPM5 biased expert selection.
extern "C" __global__ void minicpm5_moe_route(const float* p, int n, int k, float extra_scale, const int* table, int* ids,
                                     float* wts, int* slots, float* wh, const float* h, unsigned int* mb, int nh,
                                     int h_off, const int* step, int T, int* pid, int sigmoid, int* hid, int hmin, const float* bias) {
    __shared__ int miss;
    int lane = threadIdx.x & 31, kt = k * T;
    unsigned int seq = step[1];
    if (threadIdx.x == 0) miss = 0;
    __syncthreads();
    for (int t = threadIdx.x >> 5; t < T; t += blockDim.x >> 5) {
        int id;
        float w;
        minicpm5_topk_warp(p + (size_t)t * n, bias, n, k, extra_scale, lane, id, w);
        int s = lane < k ? table[id] : 0;
        unsigned missed = __ballot_sync(0xffffffffu, lane < k && s < 0);
        int host = hid && hmin > 0 && __popc(missed) >= hmin ? 31 - __clz(missed) : -1;
        if (lane < k) {
            int o = t * k + lane;
            ids[o] = id; wts[o] = w; slots[o] = s; wh[o] = s >= 0 || lane == host ? w : 0.0f;
            if (hid) hid[o] = lane == host ? id : -1;
            if (mb) { mb[32 + o] = id; mb[32 + kt + o] = __float_as_uint(w); mb[32 + 2 * kt + o] = lane == host ? -2 : s; }
            if (pid && t == T - 1) pid[lane] = id;
            if (s < 0) miss = 1;
        }
    }
    __syncthreads();
    // No CPU part and so no flag to raise: nobody reads this layer's words (R2 of issue #34).
    if (!mb) return;
    if (threadIdx.x == 0) mb[1] = T;  // also read by routing() after the token
    // No miss: nobody waits on this layer. Raise only the skip flag, without the ~4 us system fence.
    if (!miss) { if (threadIdx.x == 0) ((volatile unsigned int*)mb)[2] = seq; return; }
    for (int i = threadIdx.x; i < nh * T; i += blockDim.x) mb[h_off + i] = __float_as_uint(h[i]);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned int*)mb = seq;
}

// Hint into L2 the cached expert of each of the `k` experts `ids` (the previous token's routing of a layer), whole
// slot lines: the next layer's GEMVs may then find their rows in L2. `table[e] < 0` (expert on the CPU) is skipped.
// One block per expert (grid.y) and line range (grid.x). STRATA_MOE_PREFETCH=1 only; a hint, never a correctness
// dependency. Volta: prefetch.global.L2 exists since sm_20.
extern "C" __global__ void moe_prefetch(const int* ids, int k, const int* table, const char* base, int stride, int bytes) {
#if STRATA_HIP
    // AMD has no L2 prefetch instruction to give: on HIP this hint does nothing.
    (void)ids; (void)k; (void)table; (void)base; (void)stride; (void)bytes;
#else
    int j = blockIdx.y;
    if (j >= k) return;
    int s = table[ids[j]];
    if (s < 0) return;
    const char* p = base + (size_t)((unsigned int)s * (unsigned int)stride);
    int lines = bytes >> 7;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < lines; i += gridDim.x * blockDim.x)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + ((size_t)i << 7)));
#endif
}

// Read the next layer's dense weights into L2 / the Infinity Cache while the GPU would wait for the CPU worker (HIP,
// STRATA_DENSE_PREFETCH). Launched right before moe_combine on the same stream. A layer whose `kt` slots all hit
// returns at once. Else each block touches one 128-byte line per thread for the ranges in `ranges` (nr pairs of
// device address and byte length, in the order the next layer reads them), a round of gridDim.x * blockDim.x lines at a
// time, and stops as soon as the worker's done flag (mb[16] == step[1]) shows up. A hint only: no output.
#if STRATA_HIP
extern "C" __global__ void dense_prefetch(const unsigned int* mb, const int* slots, int kt, const int* step,
                                          const unsigned long long* ranges, int nr) {
    __shared__ int go;
    if (threadIdx.x == 0) {
        int m = 0;
        for (int j = 0; j < kt; j++) m |= slots[j] < 0;
        go = m && ((volatile const unsigned int*)mb)[16] != (unsigned int)step[1];
    }
    __syncthreads();
    if (!go) return;
    unsigned int acc = 0;
    const int per_round = gridDim.x * blockDim.x;
    for (int r = 0; r < nr; r++) {
        const char* p = (const char*)ranges[2 * r];
        const long long lines = (long long)(ranges[2 * r + 1] >> 7);
        for (long long base = 0; base < lines; base += per_round) {
            // One poll of the host mailbox per round and block, not per thread.
            if (threadIdx.x == 0) go = ((volatile const unsigned int*)mb)[16] != (unsigned int)step[1];
            __syncthreads();
            if (!go) { r = nr; break; }
            long long i = base + blockIdx.x * blockDim.x + threadIdx.x;
            if (i < lines) acc ^= *(const unsigned int*)(p + (i << 7));
            __syncthreads();
        }
    }
    asm volatile("" ::"v"(acc));
}
#endif

// x += sum_j w[j] ye[j] + sigmoid(sg) sh + cpu. If a slot missed, wait for the CPU worker's done flag first.
// grid.y = token: x, ye, w, slots, sh, sg and the CPU result advance by one token's worth.
extern "C" __global__ void moe_combine(float* x, const float* ye, const float* w, int k, const float* sh,
                                       const float* sg, const unsigned int* mb, int y_off, const int* step,
                                       const int* slots, int n) {
    unsigned int seq = step[1];
    int tk = blockIdx.y;
    // Every pointer offset is size_t. On sm_120 (NVRTC 13.0) compute-sanitizer showed a read through a pointer cut
    // to its low 32 bits here (#34); `w` and `sg` were the two with an int offset and one address for all threads.
    x += (size_t)tk * n; ye += (size_t)tk * k * n; w += (size_t)tk * k; slots += (size_t)tk * k; y_off += tk * n;
    if (sh) { sh += (size_t)tk * n; if (sg) sg += (size_t)tk; }
    __shared__ int miss;
    if (threadIdx.x == 0) {
        int m = 0;
        if (mb) for (int j = 0; j < k; j++) m |= slots[j] < 0;
        if (m) {
            unsigned int spins = 0;
            while (((volatile const unsigned int*)mb)[16] != seq) {
                strata_nanosleep(100);
                if (++spins == (1u << 27)) __trap();  // ~15 s: CPU worker gone
            }
            __threadfence_system();
        }
        miss = m;
    }
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float y = 0.0f;
    for (int j = 0; j < k; j++) if (w[j] != 0.0f) y += w[j] * ye[(size_t)j * n + i];
    if (miss) y += __uint_as_float(((volatile const unsigned int*)mb)[y_off + i]);
    if (sh) y += (sg ? sigmoid(sg[0]) : 1.0f) * sh[i];
    x[i] += y;
}

// Prefill combine over T tokens: x[t] += sum_j wts[t, j] ye[inv[t, j]] + sigmoid(sg[t]) sh[t] (sh may be null).
extern "C" __global__ void moe_combine_seq(float* x, const float* ye, const float* wts, const int* inv, int k,
                                           const float* sh, const float* sg, int n, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * n) return;
    int t = i / n, d = i % n;
    float y = 0.0f;
    for (int j = 0; j < k; j++) y += wts[t * k + j] * ye[(size_t)inv[t * k + j] * n + d];
    if (sh) y += (sg ? sigmoid(sg[t]) : 1.0f) * sh[i];
    x[i] += y;
}

// LoRA on expert rows, first half: tmp[row, r] = A_e[r] . x[row], 0 for a row that is skipped (gate[row] < 0 or e
// out of range; e = ids[row], or 0 when the adapter has one expert slice). x rows of n floats, or with xq the int8
// rows of quant_xq for `rows` rows. Grid (rows, rank).
extern "C" __global__ void lora_a(const float* A, int rank, int n, int nexp, const float* x, const signed char* xq,
                                  int rows, const int* ids, const int* gate, float* tmp) {
    int row = blockIdx.x, r = blockIdx.y, e = nexp == 1 ? 0 : ids[row];
    if (gate[row] < 0 || e < 0 || e >= nexp) { if (threadIdx.x == 0) tmp[row * rank + r] = 0.0f; return; }
    const float* a = A + ((size_t)e * rank + r) * n;
    float s = 0.0f;
    if (xq) {
        const signed char* q = xq + (size_t)row * n;
        const float* sc = (const float*)(xq + (size_t)rows * n) + (size_t)row * (n / 32);
        for (int i = threadIdx.x; i < n; i += blockDim.x) s += a[i] * ((float)q[i] * sc[i >> 5]);
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) s += a[i] * x[(size_t)row * n + i];
    }
    s = block_sum(s);
    if (threadIdx.x == 0) tmp[row * rank + r] = s;
}

// Second half: y[d, o] += mult * sum over rows d*group .. of wts[row] * B_e[o] . tmp[row] (wts null: 1). Grid
// (output rows, n / 256 rounded up): prefill has chunk * k rows, past the 65535 limit of y.
extern "C" __global__ void lora_b(const float* B, int rank, int n, int nexp, const int* ids, const int* gate,
                                  const float* wts, float mult, const float* tmp, int group, float* y) {
    int o = blockIdx.y * blockDim.x + threadIdx.x, d = blockIdx.x;
    if (o >= n) return;
    float s = 0.0f;
    for (int j = 0; j < group; j++) {
        int row = d * group + j, e = nexp == 1 ? 0 : ids[row];
        if (gate[row] < 0 || e < 0 || e >= nexp) continue;
        const float* b = B + ((size_t)e * n + o) * rank;
        float t = 0.0f;
        for (int r = 0; r < rank; r++) t += b[r] * tmp[row * rank + r];
        s += (wts ? wts[row] : 1.0f) * t;
    }
    y[(size_t)d * n + o] += mult * s;
}

extern "C" __global__ void kv_to_h(const u16* kc, const u16* vc, u16* k16, u16* v16, int rows, int n, int hd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n / 8) return;
    size_t off = (size_t)(i / (hd / 8)) * hd + (i % (hd / 8)) * 8;
    unsigned o[4];
    ldkv<K_MODE, 8>(kc, off, hd, o);
    *(uint4*)(k16 + off) = *(uint4*)o;
    ldkv<V_MODE, 8>(vc, off, hd, o);
    *(uint4*)(v16 + off) = *(uint4*)o;
}

extern "C" __global__ void q_to_h(const float* q, u16* out, int n, float scale) {
    int i = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    float4 v = *(const float4*)(q + i);
    *(uint2*)(out + i) = make_uint2(h2pack(v.x * scale, v.y * scale), h2pack(v.z * scale, v.w * scale));
}

#if STRATA_HIP
__device__ __forceinline__ float att_exp(float x) {
    float y = x * 1.442695041f, r;
    asm volatile("v_exp_f32 %0, %1" : "=v"(r) : "0"(y));
    return r;
}
#define ATT_EXP(x) att_exp(x)
#else
#define ATT_EXP(x) __expf(x)
#endif

template <bool MASKED>
__device__ __forceinline__ void att_softmax_wave(u16* row, float* inv, int n, int L, const unsigned* mr) {
    const int lane = threadIdx.x & 31, nv = L >> 3;
    auto bits = [&](int k) { return mr[k >> 7] >> ((k >> 2) & 31); };
    float m = -3.402823466e38f;
    for (int v = lane; v < nv; v += 32) {
        int k = v << 3;
        unsigned w = 3u;
        if constexpr (MASKED) {
            w = bits(k);
            if (!(w & 3u)) continue;
        }
        uint4 x = *(const uint4*)(row + k);
        float f[8] = {h2f((u16)x.x), h2f((u16)(x.x >> 16)), h2f((u16)x.y), h2f((u16)(x.y >> 16)),
                      h2f((u16)x.z), h2f((u16)(x.z >> 16)), h2f((u16)x.w), h2f((u16)(x.w >> 16))};
        if (k + 8 <= n) {
#pragma unroll
            for (int j = 0; j < 8; j++)
                if (w >> (j >> 2) & 1u) m = fmaxf(m, f[j]);
        } else {
#pragma unroll
            for (int j = 0; j < 8; j++)
                if (k + j < n && (w >> (j >> 2) & 1u)) m = fmaxf(m, f[j]);
        }
    }
    for (int k = (nv << 3) + lane; k < n; k += 32)
        if (!MASKED || (bits(k) & 1u)) m = fmaxf(m, h2f(row[k]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    float sum = 0.f;
    for (int v = lane; v < nv; v += 32) {
        int k = v << 3;
        unsigned w = 3u;
        if constexpr (MASKED) {
            w = bits(k);
            if (!(w & 3u)) { *(uint4*)(row + k) = make_uint4(0u, 0u, 0u, 0u); continue; }
        }
        uint4 x = *(const uint4*)(row + k);
        float f[8] = {h2f((u16)x.x), h2f((u16)(x.x >> 16)), h2f((u16)x.y), h2f((u16)(x.y >> 16)),
                      h2f((u16)x.z), h2f((u16)(x.z >> 16)), h2f((u16)x.w), h2f((u16)(x.w >> 16))};
        unsigned p[4] = {};
        if (k + 8 <= n) {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float e = (w >> (j >> 2) & 1u) ? ATT_EXP(f[j] - m) : 0.f;
                sum += e;
                p[j >> 1] |= (unsigned)f2h(e) << (16 * (j & 1));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                float e = k + j < n && (w >> (j >> 2) & 1u) ? ATT_EXP(f[j] - m) : 0.f;
                sum += e;
                p[j >> 1] |= (unsigned)f2h(e) << (16 * (j & 1));
            }
        }
        *(uint4*)(row + k) = make_uint4(p[0], p[1], p[2], p[3]);
    }
    for (int k = (nv << 3) + lane; k < n; k += 32) {
        float e = !MASKED || (bits(k) & 1u) ? ATT_EXP(h2f(row[k]) - m) : 0.f;
        sum += e;
        row[k] = f2h(e);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) *inv = sum > 0.f ? 1.f / sum : 0.f;
}

extern "C" __global__ void att_softmax(u16* s, float* inv, int qb, int L, int pos, int q0, int nh, int rows,
                                       const unsigned* qm, int mw) {
    int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    int i = r / nh, n = pos + q0 + i + 1;
    u16* row = s + (size_t)(r % nh) * qb * L + (size_t)i * L;
    if (qm) att_softmax_wave<true>(row, inv + r, n, L, qm + (size_t)(q0 + i) * mw);
    else att_softmax_wave<false>(row, inv + r, n, L, 0);
}

extern "C" __global__ void att_scale(float* out, const float* inv, const float* qg, int nh, int hd, int n) {
    int i = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    float4 v = *(float4*)(out + i);
    float s = inv[i / hd];
    if (qg) {
        const float* g = qg + (size_t)(i / (nh * hd)) * nh * 2 * hd + (size_t)((i / hd) % nh) * 2 * hd + hd + i % hd;
        v.x *= s * sigmoid(g[0]); v.y *= s * sigmoid(g[1]); v.z *= s * sigmoid(g[2]); v.w *= s * sigmoid(g[3]);
    } else {
        v.x *= s; v.y *= s; v.z *= s; v.w *= s;
    }
    *(float4*)(out + i) = v;
}

extern "C" __global__ void blas_scatter(const u16* c, const u64* m0, const u64* cnt, int P, int rows, float* y,
                                        int y_stride, int act, int n) {
    int i = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    int d = i % rows, r = (i / rows) % P, e = i / (P * rows);
    if ((u64)r >= cnt[e]) return;
    uint2 a = *(const uint2*)(c + i);
    float4 v = make_float4(h2f((u16)a.x), h2f((u16)(a.x >> 16)), h2f((u16)a.y), h2f((u16)(a.y >> 16)));
    float* yr = y + (size_t)((int)m0[e] + r) * y_stride + d;
    yr[0] = act == 0 ? v.x : act == 1 ? silu(yr[0]) * v.x : yr[0] + v.x;
    yr[1] = act == 0 ? v.y : act == 1 ? silu(yr[1]) * v.y : yr[1] + v.y;
    yr[2] = act == 0 ? v.z : act == 1 ? silu(yr[2]) * v.z : yr[2] + v.z;
    yr[3] = act == 0 ? v.w : act == 1 ? silu(yr[3]) * v.w : yr[3] + v.w;
}

#define DEF_DEQUANT_H(T, NAME, SBB)                                                                               \
    extern "C" __global__ void dequant_h_##NAME(const u8* w, u16* out, int cols, float sc) {                   \
        const u8* r = w + blockIdx.x * ROWB(cols, SBB);                                                           \
        for (int s = threadIdx.x; s < cols / 8; s += blockDim.x) {                                                \
            float v[8];                                                                                           \
            deq8<T>(r + (size_t)(s >> 5) * SBB, s & 31, v);                                                       \
            u16* dst = out + (size_t)blockIdx.x * cols + s * 8;                                                \
            for (int i = 0; i < 8; i++) dst[i] = f2h(v[i] * sc);                                         \
        }                                                                                                         \
    }                                                                                                             \
                                              \
    extern "C" __global__ void dequant_hg_##NAME(const u64* ws, u16* out, int rows, int cols, float sc) {      \
        const u8* r = (const u8*)ws[blockIdx.x / rows] + (size_t)(blockIdx.x % rows) * ROWB(cols, SBB);            \
        u16* o = out + (size_t)blockIdx.x * cols;                                                               \
        for (int s = threadIdx.x; s < cols / 8; s += blockDim.x) {                                                 \
            float v[8];                                                                                           \
            deq8<T>(r + (size_t)(s >> 5) * SBB, s & 31, v);                                                        \
            for (int i = 0; i < 8; i++) o[s * 8 + i] = f2h(v[i] * sc);                                     \
        }                                                                                                         \
    }
QTYPES(DEF_DEQUANT_H)
#if STRATA_HIP
DEF_DEQUANT_H(141, mxfp8, 264)
#endif

extern "C" __global__ void x_gather_h(const float* x, int x_stride, const int* xrow, int m0, int cnt, int cols,
                                      u16* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt * cols) return;
    int r = i / cols, c = i % cols;
    int row = xrow ? xrow[m0 + r] : m0 + r;
    out[(size_t)r * cols + c] = f2h(x[(size_t)row * x_stride + c]);
}

extern "C" __global__ void x_gather_hg(const float* x, int x_stride, const int* xrow, const u64* m0, const u64* cnt,
                                       int P, int cols, int n, u16* out) {
    int i = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    int c = i % cols, r = (i / cols) % P, e = i / (P * cols);
    uint2 z = make_uint2(0u, 0u);
    if ((u64)r < cnt[e]) {
        int row = xrow ? xrow[(int)m0[e] + r] : (int)m0[e] + r;
        float4 v = *(const float4*)(x + (size_t)row * x_stride + c);
        z = make_uint2((u32)f2h(v.x) | ((u32)f2h(v.y) << 16), (u32)f2h(v.z) | ((u32)f2h(v.w) << 16));
    }
    *(uint2*)(out + i) = z;
}

extern "C" __global__ void x_to_h(const float* x, int x_stride, int cols, int n, u16* out) {
    int i = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    int c = i % cols, r = i / cols;
    float4 v = *(const float4*)(x + (size_t)r * x_stride + c);
    *(uint2*)(out + i) = make_uint2((u32)f2h(v.x) | ((u32)f2h(v.y) << 16), (u32)f2h(v.z) | ((u32)f2h(v.w) << 16));
}

extern "C" __global__ void blas_scatter_d(const u16* c, float* y, int y_stride, int rows, int act, int n) {
    int i = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    int d = i % rows, r = i / rows;
    uint2 a = *(const uint2*)(c + i);
    float4 v = make_float4(h2f((u16)a.x), h2f((u16)(a.x >> 16)), h2f((u16)a.y), h2f((u16)(a.y >> 16)));
    float* yr = y + (size_t)r * y_stride + d;
    yr[0] = act == 0 ? v.x : act == 1 ? silu(yr[0]) * v.x : yr[0] + v.x;
    yr[1] = act == 0 ? v.y : act == 1 ? silu(yr[1]) * v.y : yr[1] + v.y;
    yr[2] = act == 0 ? v.z : act == 1 ? silu(yr[2]) * v.z : yr[2] + v.z;
    yr[3] = act == 0 ? v.w : act == 1 ? silu(yr[3]) * v.w : yr[3] + v.w;
}

// ---- attention prefill (flash, tensor cores) ----

// grid = (ceil(T / 64), heads), block = 128: warp w owns queries 16w .. 16w + 15 of the tile. Query t (position
// step[0] + t) attends to cached keys 0 .. step[0] + t. q is [T, nh * HD] after rope, qg [T, nh * 2 * HD] holds the
// gate at +HD per head; out [T, nh * HD] = softmax(q K^T * scale) V * sigmoid(gate). Shared: Q, K and V tiles, all
// row-major; mma fragments come from ldmatrix (.trans for V).
#ifndef FA_BQ
#define FA_BQ 64
#endif
#define FA_BK_DEFAULT FA_BK
// Turing's 64 KB shared memory cannot hold the HD = 256 tile at 32 keys either: 16 fit (the kernel keeps the same
// 64 queries a block and four warps). The HIP build has the same 64 KB a workgroup, and its score staging tile comes
// on top of the qs/ks/vs/ps sizes, so it takes the same 16-key tile. Pascal's 48 KB shared memory fits HD = 256 at
// 32 queries (two warps, 64 threads) and 16 keys (35,328 B dynamic, 128 B static; +2,048 B for TurboQuant V_MODE >= 4).
// --llama-numerics (LLAMA_Q8) uses attn_prefill_llama (128 threads, >48 KB at HD = 256) and keeps the 64/128 geometry.
#if STRATA_PASCAL && !STRATA_HIP && !LLAMA_Q8
#define FA_BQ_FOR(HD) ((HD) == 256 ? 32 : FA_BQ)
#define FA_BK_FOR(HD) ((HD) == 256 ? 16 : FA_BK_DEFAULT)
#elif (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800) || STRATA_HIP
#define FA_BQ_FOR(HD) FA_BQ
#define FA_BK_FOR(HD) ((HD) == 256 ? 16 : FA_BK_DEFAULT)
#else
#define FA_BQ_FOR(HD) FA_BQ
#define FA_BK_FOR(HD) FA_BK_DEFAULT
#endif
#define FA_THREADS_FOR(HD) ((FA_BQ_FOR(HD) / 16) * 32)
#ifndef FA_BK
#define FA_BK 32
#endif
static_assert(FA_BQ == 16 * (128 / 32), "FA_BQ must be 16 query rows per warp of the 128-thread block");
// QSA mask (see qsa_select): whether query row t (mw words a row) sees key position `key`. The mask has rows for the
// tile padding past T too (their output is dropped).
__device__ __forceinline__ bool qsa_bit(const unsigned* qm, int mw, int t, int key) {
    return (qm[(size_t)t * mw + (key >> 7)] >> ((key >> 2) & 31)) & 1;
}
// PAGED: kc/vc are the layer's pool bases and each key position resolves through the page table to a pool slot
// (>= 0) or the ring slab (-1 - ring) — the physical position feeds the same flat phys * kvd + kvh * HD addressing
// (paged_kv_row's math); a separate instantiation, so the contiguous codegen is untouched.
template <int HD, bool PAGED = false, int BQ = FA_BQ_FOR(HD)>
__device__ __forceinline__ void attn_prefill_t(const float* q, const u16* kc, const u16* vc, const float* qg, float* out,
                                               const int* step, int T, int nh, int nkv, float scale, const unsigned* qm, int mw,
                                               const float* sink, int win, int ts,
                                               const u16* ring_k, const u16* ring_v, const int* page_table, int page_size) {
    constexpr int PQ = HD + 8;
    constexpr int FA_BQL = BQ;
    constexpr int FA_BKL = FA_BK_FOR(HD);
    constexpr int FA_WARPS = FA_BQL / 16;
    constexpr int FA_THREADS = FA_WARPS * 32;
#if TURBO(V_MODE)
    // query half x warp x 128 dims: one WHT group per warp, reused across its eight rows.
    __shared__ float tro[2][FA_WARPS][128];
#endif
    extern __shared__ __align__(16) u16 fa_sm[];
    u16 *qs = fa_sm, *ks = qs + FA_BQL * PQ, *vs = ks + FA_BKL * PQ;
#if __CUDA_ARCH__ < 800 && GEMM_TC
    // Volta only: warp-private P tile for the PV A fragments (see the staging in the PV step below). Appended after
    // `vs` so the qs/ks/vs offsets above do not move; FA_BQ * (FA_BKL + 8) halves = 5120 B.
    u16* ps = vs + FA_BKL * PQ;
#endif
#if GEMM_WMMA
    // HIP: the P staging tile in halves (the PV A fragments, as on Volta) and, after it, the f32 tile the matrix-core
    // scores are staged through before they are read in the m16n8k16 layout the softmax below is written for. Both
    // sit after `vs` so the qs/ks/vs offsets do not move; `hip::Gpu::attn_prefill_m` adds the f32 tile to the block's
    // dynamic shared memory (FA_BQ * (FA_BKL + 8) floats: 10 KiB at 32 keys, 6 KiB at 16).
    u16* ps = vs + FA_BKL * PQ;
    float* st = (float*)(ps + FA_BQL * (FA_BKL + 8));
#endif
    // The last query tiles see the most keys: start them first so the short ones fill the tail.
    int pos0 = step[0], q0 = (gridDim.x - 1 - blockIdx.x) * FA_BQL, h = blockIdx.y, kvh = h / (nh / nkv), kvd = nkv * HD;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    int lr = (lane & 7) + ((lane >> 3) & 1) * 8, lc = (lane >> 4) * 8;  // ldmatrix row / column offsets of this lane
    for (int i = tid; i < FA_BQL * HD / 4; i += FA_THREADS) {
        int r = i / (HD / 4), c = (i % (HD / 4)) * 4;
        float4 v = q0 + r < T ? *(const float4*)(q + (size_t)(q0 + r) * nh * HD + h * HD + c) : make_float4(0.f, 0.f, 0.f, 0.f);
#if TURBO(K_MODE)
        tq_wht4(v, (c >> 2) & 31, false);  // lane owns 4 dims of one 128-value WHT group (group = (c >> 2) >> 5)
#endif
        *(uint2*)(qs + r * PQ + c) = make_uint2(h2pack(v.x * scale, v.y * scale), h2pack(v.z * scale, v.w * scale));
    }
    int last = pos0 + min(q0 + FA_BQL, T) - 1;  // last key any query of the tile sees
    int qp[2] = {pos0 + q0 + warp * 16 + g, pos0 + q0 + warp * 16 + g + 8};
    float o[HD / 8][4] = {}, m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
#if TURBO(V_MODE)
    float invr[2] = {1.f, 1.f};
#endif
#if __CUDA_ARCH__ < 800 && GEMM_TC
    // Same storage as o / extra softmax state for the m8n8k4 layout (PTX ISA 8.5 §9.7.13.4.1). o2[j][grp][i] ==
    // &o[0][0][j * HD / 4 + grp * 8 + i]: the lane owns 4 rows (query half j, p2), so m and l need four entries each;
    // the m16n8k16 m / l above are dead here.
    float (&o2)[2][HD / 32][8] = reinterpret_cast<float (&)[2][HD / 32][8]>(o);
    float mT[2][2] = {{-INFINITY, -INFINITY}, {-INFINITY, -INFINITY}}, lT[2][2] = {};
#endif
    static_assert((FA_BKL * HD) % (8 * FA_THREADS) == 0, "K/V tile must divide evenly across block threads");
    constexpr int N = FA_BKL * HD / 8 / FA_THREADS;
#if K_MODE == 0 && V_MODE == 0
    // f16: copy the V tile while the scores use K, and the next K tile while the sums use V (one block per SM,
    // so nothing else hides the loads); cp.async on sm_80+, a blocking copy at the same program point on sm_70.
    // Rows past `last` are zero-filled (synchronous path: the source is not read at all).
    auto ld = [&](int k0, u16* dst, const u16* poolb, const u16* ringb) {
#pragma unroll
        for (int n = 0; n < N; n++) {
            int i = tid + n * FA_THREADS, r = i / (HD / 8), c = (i % (HD / 8)) * 8;
            int pos = min(k0 + r, last);
            const u16* b = poolb;
            size_t off = (size_t)pos * kvd + kvh * HD + c;
            if constexpr (PAGED) {
                int slot = page_table[pos / page_size];
                int sp = slot >= 0 ? slot : (slot < -2147483647 ? 0 : -1 - slot);
                b = slot >= 0 ? poolb : ringb;
                off = (size_t)(sp * page_size + pos % page_size) * kvd + kvh * HD + c;
            }
            cp_async16(dst + r * PQ + c, b + off, k0 + r <= last);
        }
        cp_async_commit();
    };
#endif
    // QSA tile skip (ts, with a mask): a key tile none of the block's 64 mask rows can see is skipped by every warp
    // below (`skip`), which leaves all of a warp's state untouched, so the block need not load it or wait on it either.
    // `next_on(k)` is the first tile at or after k that some row sees, from the OR of the rows' mask words, built 32
    // words (4096 keys) at a time in shared memory. The tiles that remain run in the same order with the same
    // arithmetic, so the output is the sweep's to the bit. Every row the warps read is ORed, padding rows included.
    constexpr unsigned VM = (1u << (FA_BKL / 4)) - 1;
#if !STRATA_HIP
    __shared__ unsigned su[32];
    int sw0 = -32;  // no window yet: every word index is outside [sw0, sw0 + 32)
    const bool tl = ts && qm;
    auto next_on = [&](int k) {
        while (k <= last) {
            int wi = k >> 7;
            if (wi < sw0 || wi >= sw0 + 32) {
                sw0 = wi & ~31;
                __syncthreads();  // every thread is done reading the previous window
                if (tid < 32) su[tid] = 0;
                __syncthreads();
                int j = tid & 31, r0 = (tid >> 5) * 16;
                unsigned acc = 0;
                if (sw0 + j <= (last >> 7))
                    for (int r = r0; r < r0 + 16; r++) acc |= qm[(size_t)(q0 + r) * mw + sw0 + j];
                if (acc) atomicOr(&su[j], acc);
                __syncthreads();
            }
            unsigned w = su[wi - sw0] >> ((k >> 2) & 31);
            if (w & VM) break;
            k = w ? k + FA_BKL : (k | 127) + 1;  // no row sees the rest of this word: go to the next word
        }
        return k;
    };
    int k0 = tl ? next_on(0) : 0;
#else
    int k0 = 0;
#endif
#if K_MODE == 0 && V_MODE == 0
    if (k0 <= last) { ld(k0, ks, kc, ring_k); ld(k0, vs, vc, ring_v); }  // no copy left in flight when no row sees any tile
#endif
    while (k0 <= last) {
#if !STRATA_HIP
        const int kn = tl ? next_on(k0 + FA_BKL) : k0 + FA_BKL;  // the tile after this one
#else
        const int kn = k0 + FA_BKL;
#endif
#if K_MODE > 0 || V_MODE > 0
        __syncthreads();
        // All of a thread's loads, then its stores: with q8 the dequant between them kept the compiler from
        // overlapping the loads. Rows past `last` load the row `last` and store zeros.
        uint4 kv[N], vv[N];
#pragma unroll
        for (int n = 0; n < N; n++) {
            int i = tid + n * FA_THREADS, r = i / (HD / 8), c = (i % (HD / 8)) * 8;
            int pos = min(k0 + r, last);
            size_t off = (size_t)pos * kvd + kvh * HD + c;
            const u16* bkk = kc, *bvv = vc;
            if constexpr (PAGED) {
                int slot = page_table[pos / page_size];
                int sp = slot >= 0 ? slot : (slot < -2147483647 ? 0 : -1 - slot);
                bkk = slot >= 0 ? kc : ring_k; bvv = slot >= 0 ? vc : ring_v;
                off = (size_t)(sp * page_size + pos % page_size) * kvd + kvh * HD + c;
            }
            ldkv<K_MODE, 8, TQ_KBITS>(bkk, off, HD, (unsigned*)&kv[n]); ldkv<V_MODE, 8, TQ_VBITS>(bvv, off, HD, (unsigned*)&vv[n]);
        }
#pragma unroll
        for (int n = 0; n < N; n++) {
            int i = tid + n * FA_THREADS, r = i / (HD / 8), c = (i % (HD / 8)) * 8;
            uint4 z = make_uint4(0, 0, 0, 0);
            *(uint4*)(ks + r * PQ + c) = k0 + r <= last ? kv[n] : z;
            *(uint4*)(vs + r * PQ + c) = k0 + r <= last ? vv[n] : z;
        }
#else
        cp_async_wait<1>();  // sm_80+: this K tile, its V tile may still be in flight; sm_70: already copied here
#endif
        __syncthreads();
        // QSA: the tile's FA_BKL / 4 blocks are bits (k0 >> 2) & 31 .. + FA_BKL / 4 - 1 of one mask word per row,
        // shifted down so bit (key - k0) >> 2 is the block of `key`. At 16-key tiles k0 is not a multiple of 32, so
        // the shifted word must be read tile-relative and cut to the tile's 4 blocks. A warp whose 16 rows see none
        // of them skips the tile (its keys would add exactly nothing).
        // (VM, the tile's block bits, is defined above the loop.)
#if __CUDA_ARCH__ < 800 && GEMM_TC
        // m8n8k4 query rows: the lane owns rows 8*j + (t & 1) + 2*p2 + 4*hi of the warp tile, so four `vis` words.
        int qp2[2][2];
        unsigned vis2[2][2];
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int p2 = 0; p2 < 2; p2++) {
                qp2[j][p2] = pos0 + q0 + warp * 16 + 8 * j + (t4 & 1) + 2 * p2 + 4 * (g >> 2);
                vis2[j][p2] = VM;
            }
        if (qm)
            for (int j = 0; j < 2; j++)
                for (int p2 = 0; p2 < 2; p2++)
                    vis2[j][p2] = (qm[(size_t)(qp2[j][p2] - pos0) * mw + (k0 >> 7)] >> ((k0 >> 2) & 31)) & VM;
        bool skip = qm && !__any_sync(0xffffffff, (vis2[0][0] | vis2[0][1] | vis2[1][0] | vis2[1][1]) != 0);
#else
        unsigned vis[2] = {VM, VM};
        if (qm)
            for (int r = 0; r < 2; r++) vis[r] = (qm[(size_t)(qp[r] - pos0) * mw + (k0 >> 7)] >> ((k0 >> 2) & 31)) & VM;
        bool skip = qm && !__any_sync(0xffffffff, (vis[0] | vis[1]) != 0);
#endif
        float s[FA_BKL / 8][4] = {};
#if GEMM_WMMA
        // Q K^T on the matrix cores: one 16-query x 16-key tile per instruction against the 16-half qs/ks rows, then
        // staged and read back so the softmax keeps its m16n8k16 lane layout (row g / g + 8, keys 2t / 2t + 1). The
        // warp writes and reads only its own 16 rows of the tile, so a warp barrier publishes it.
        if (!skip) {
            const int l16 = lane & 15, w0 = STRATA_WMMA_K0(lane), PW = FA_BKL + 8;
            float* sw = st + warp * 16 * PW;
            const u16* qrow = qs + (warp * 16 + l16) * PQ + w0;
#pragma unroll
            for (int kg = 0; kg < FA_BKL / 16; kg++) {
                strata_hip::strata_f8 acc;
#pragma unroll
                for (int i = 0; i < 8; i++) acc[i] = 0.0f;
                const u16* krow = ks + (kg * 16 + l16) * PQ + w0;
#pragma unroll
                for (int kk = 0; kk < HD; kk += 16)
                    acc = strata_hip::strata_wmma(strata_hip::strata_ld_wmma(qrow + kk), strata_hip::strata_ld_wmma(krow + kk), acc);
#pragma unroll
                for (int i = 0; i < 8; i++) sw[STRATA_WMMA_ROW(lane, i) * PW + kg * 16 + l16] = acc[i];
            }
            __syncwarp();
#pragma unroll
            for (int ng = 0; ng < FA_BKL / 8; ng++)
#pragma unroll
                for (int i = 0; i < 4; i++)
                    s[ng][i] = sw[(g + 8 * (i >> 1)) * PW + ng * 8 + 2 * t4 + (i & 1)];
        }
#elif __CUDA_ARCH__ < 800 && GEMM_TC
        // Same 16 f32 storage as s, seen as m8n8k4 D registers: s2[ng][j][4*p4 + 2*p2 + e] is S[8*j + (t & 1) +
        // 2*p2 + 4*hi][8*(4*ng + c) + (t & 2) + 4*p4 + e] of the 16 x FA_BKL score tile. Every lane holds the four
        // computations its c selects, so the warp must stay in uniform control flow (`skip` is warp-uniform).
        float (&s2)[FA_BKL / 32][2][8] = reinterpret_cast<float (&)[FA_BKL / 32][2][8]>(s);
        if (!skip) {
            const int c = g & 3, hi = g >> 2;
#pragma unroll
            for (int kg = 0; kg < FA_BKL / 32; kg++)
#pragma unroll
                for (int kk = 0; kk < HD; kk += 16)
#pragma unroll
                    for (int j = 0; j < 2; j++) {
                        // A = Q rows 8*j + t + 4*hi of the warp tile, B = K row 8*(4*kg + c) + t + 4*hi, both at
                        // k 4*ks4 .. 4*ks4 + 3 ({a0,a1} = k 0..3 of the 8 x 4 A / 4 x 8 B fragments).
                        const u16* pa = qs + (warp * 16 + 8 * j + t4 + 4 * hi) * PQ + kk;
                        const u16* pb = ks + (8 * (4 * kg + c) + t4 + 4 * hi) * PQ + kk;
#pragma unroll
                        for (int ks4 = 0; ks4 < 4; ks4++)
                            mma884(s2[kg][j], ld_s32(pa + 4 * ks4), ld_s32(pa + 4 * ks4 + 2),
                                                ld_s32(pb + 4 * ks4), ld_s32(pb + 4 * ks4 + 2));
                    }
        }
#elif MMA_FMA && !STRATA_HIP && !STRATA_PASCAL
        if (!skip) {
            const u16* qr0 = qs + (warp * 16 + g) * PQ;
            const u16* qr1 = qs + (warp * 16 + g + 8) * PQ;
#pragma unroll 2
            for (int kk = 0; kk < HD; kk += 4) {
                uint2 qa = *(const uint2*)(qr0 + kk);
                uint2 qb = *(const uint2*)(qr1 + kk);
                float q00 = h2f((u16)qa.x), q01 = h2f((u16)(qa.x >> 16)), q02 = h2f((u16)qa.y), q03 = h2f((u16)(qa.y >> 16));
                float q10 = h2f((u16)qb.x), q11 = h2f((u16)(qb.x >> 16)), q12 = h2f((u16)qb.y), q13 = h2f((u16)(qb.y >> 16));
#pragma unroll
                for (int nt = 0; nt < FA_BKL / 8; nt++) {
                    const u16* kr0 = ks + (nt * 8 + 2 * t4) * PQ + kk;
                    const u16* kr1 = ks + (nt * 8 + 2 * t4 + 1) * PQ + kk;
                    uint2 ka = *(const uint2*)kr0;
                    uint2 kb = *(const uint2*)kr1;
                    // Accumulate Q*K directly in FP32 (matching tensor-core mma.f32.f16.f16.f32) so outlier channels
                    // cannot lose logit precision or overflow f16 before softmax (qs is pre-scaled by 1/sqrt(HD)).
                    float k00 = h2f((u16)ka.x), k01 = h2f((u16)(ka.x >> 16)), k02 = h2f((u16)ka.y), k03 = h2f((u16)(ka.y >> 16));
                    float k10 = h2f((u16)kb.x), k11 = h2f((u16)(kb.x >> 16)), k12 = h2f((u16)kb.y), k13 = h2f((u16)(kb.y >> 16));
                    s[nt][0] = fmaf(q00, k00, fmaf(q01, k01, fmaf(q02, k02, fmaf(q03, k03, s[nt][0]))));
                    s[nt][1] = fmaf(q00, k10, fmaf(q01, k11, fmaf(q02, k12, fmaf(q03, k13, s[nt][1]))));
                    s[nt][2] = fmaf(q10, k00, fmaf(q11, k01, fmaf(q12, k02, fmaf(q13, k03, s[nt][2]))));
                    s[nt][3] = fmaf(q10, k10, fmaf(q11, k11, fmaf(q12, k12, fmaf(q13, k13, s[nt][3]))));
                }
            }
        }
#else
        if (!skip)
#pragma unroll
        for (int kk = 0; kk < HD; kk += 16) {
            u32 a[4], b[4];
            ldsm4<PQ, true>(a, qs + (warp * 16 + lr) * PQ + kk + lc);
            for (int nt = 0; nt < FA_BKL / 8; nt += 2) {
                // matrices: keys nt*8 / dims kk, keys nt*8 / dims kk+8, keys nt*8+8 / dims kk, keys nt*8+8 / dims kk+8
                ldsm4<PQ, false>(b, ks + (nt * 8 + (lane & 7) + (lane >> 4) * 8) * PQ + kk + ((lane >> 3) & 1) * 8);
                mma16816(s[nt], a[0], a[1], a[2], a[3], b[0], b[1]);
                mma16816(s[nt + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
            }
        }
#endif
#if K_MODE == 0 && V_MODE == 0
        __syncthreads();
        if (kn <= last) ld(kn, ks, kc, ring_k);
        else cp_async_commit();  // keep one group per tile for the waits (sm_80+; nothing to commit on sm_70)
#endif
#if __CUDA_ARCH__ < 800 && GEMM_TC
        if (!skip) {
        const int c = g & 3, hi = g >> 2;
        // Mask, then the row max over the lane's keys and the three shuffles that reach the other eight lanes holding
        // this row (xor 2 swaps t & 2, xor 4 and 8 swap c: together they split the FA_BKL keys of the row). keep is
        // the rescale factor of each of the lane's four rows; lT is left unreduced inside the loop.
        float keep[2][2], ms2[2][2];
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int p2 = 0; p2 < 2; p2++) {
                float mx = mT[j][p2];
#pragma unroll
                for (int kg = 0; kg < FA_BKL / 32; kg++)
#pragma unroll
                    for (int p4 = 0; p4 < 2; p4++)
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            float& v = s2[kg][j][4 * p4 + 2 * p2 + e];
                            int key = k0 + 8 * (4 * kg + c) + (t4 & 2) + 4 * p4 + e;
                            if (key > qp2[j][p2] || (win > 0 && key + win <= qp2[j][p2]) || !((vis2[j][p2] >> ((key - k0) >> 2)) & 1)) v = -INFINITY;
                            mx = fmaxf(mx, v);
                        }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
                // mx is -inf while a QSA mask has hidden every key so far (key 0 is visible without one).
                ms2[j][p2] = mx == -INFINITY ? 0.0f : mx;
                keep[j][p2] = expf(mT[j][p2] - ms2[j][p2]);
                mT[j][p2] = mx;
                lT[j][p2] *= keep[j][p2];
            }
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int p2 = 0; p2 < 2; p2++)
#pragma unroll
                for (int kg = 0; kg < FA_BKL / 32; kg++)
#pragma unroll
                    for (int p4 = 0; p4 < 2; p4++)
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            float p = expf(s2[kg][j][4 * p4 + 2 * p2 + e] - ms2[j][p2]);
                            s2[kg][j][4 * p4 + 2 * p2 + e] = p;
                            lT[j][p2] += p;
                        }
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int grp = 0; grp < HD / 32; grp++)
#pragma unroll
                for (int p4 = 0; p4 < 2; p4++)
#pragma unroll
                    for (int p2 = 0; p2 < 2; p2++) {
                        o2[j][grp][4 * p4 + 2 * p2] *= keep[j][p2];
                        o2[j][grp][4 * p4 + 2 * p2 + 1] *= keep[j][p2];
                    }
        }
#else
        if (!skip) {
        float mx[2] = {m[0], m[1]};
        for (int nt = 0; nt < FA_BKL / 8; nt++)
            for (int e = 0; e < 4; e++) {
                int key = k0 + nt * 8 + 2 * t4 + (e & 1), r = e >> 1;
                if (key > qp[r] || (win > 0 && key + win <= qp[r]) || !((vis[r] >> ((key - k0) >> 2)) & 1)) s[nt][e] = -INFINITY;
                mx[r] = fmaxf(mx[r], s[nt][e]);
            }
        float c[2], ms[2];
        for (int r = 0; r < 2; r++) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 2));
            // mx is -inf while a QSA mask has hidden every key so far (key 0 is visible without one).
            ms[r] = mx[r] == -INFINITY ? 0.0f : mx[r];
            c[r] = expf(m[r] - ms[r]);
            m[r] = mx[r];
            l[r] *= c[r];
        }
        for (int nt = 0; nt < FA_BKL / 8; nt++)
            for (int e = 0; e < 4; e++) { float p = expf(s[nt][e] - ms[e >> 1]); s[nt][e] = p; l[e >> 1] += p; }
#pragma unroll
        for (int d = 0; d < HD / 8; d++) { o[d][0] *= c[0]; o[d][1] *= c[0]; o[d][2] *= c[1]; o[d][3] *= c[1]; }
        }
#endif
#if K_MODE == 0 && V_MODE == 0
        cp_async_wait<1>();  // sm_80+: this V tile, the next K tile may still be in flight; sm_70: already copied here
#endif
#if (K_MODE == 0 && V_MODE == 0) || GEMM_WMMA
        // The P * V stores below overlay `st`, which another warp may still be reading its scores from: the block waits
        // here whatever the cache type (a quantized cache has no async copy to wait on, but needs this barrier too).
        __syncthreads();
#endif
#if GEMM_WMMA
        // P * V on the matrix cores, the way the scores are: A = P (this warp's 16 query rows x the tile's keys, in
        // halves), B = V^T (16 head dimensions x the same keys, one half a tile row apart). The lane's 8 results land
        // in AMD's layout again (query rows STRATA_WMMA_ROW(lane, i), dim column lane & 15), so each 16 x 16 result tile is
        // staged in f32 and read back as the two m16n8k16 dim tiles the rescale above, the epilogue below and the
        // score stage all use (`st` is free again by now: it held the scores of this tile).
        if (!skip) {
            const int l16 = lane & 15, w0 = STRATA_WMMA_K0(lane), PW = FA_BKL + 8;
#pragma unroll
            for (int ng = 0; ng < FA_BKL / 8; ng++) {
                // P in halves, one 32-bit store a half pair (keys 2t / 2t+1 are adjacent in this lane's registers)
                *(u32*)(ps + (warp * 16 + g) * PW + ng * 8 + 2 * t4) = h2pack(s[ng][0], s[ng][1]);
                *(u32*)(ps + (warp * 16 + g + 8) * PW + ng * 8 + 2 * t4) = h2pack(s[ng][2], s[ng][3]);
            }
            __syncwarp();
            float* sw = st + warp * 256;
#pragma unroll
            for (int dt = 0; dt < HD / 16; dt++) {
                strata_hip::strata_f8 acc;
#pragma unroll
                for (int i = 0; i < 8; i++) acc[i] = 0.0f;
#pragma unroll
                for (int kg = 0; kg < FA_BKL / 16; kg++) {
                    const u16* pa = ps + (warp * 16 + l16) * PW + kg * 16 + w0;
                    const u16* pb = vs + (kg * 16 + w0) * PQ + dt * 16 + l16;
                    acc = strata_hip::strata_wmma(strata_hip::strata_ld_wmma(pa), strata_hip::strata_ld_wmma_t(pb, PQ), acc);
                }
#pragma unroll
                for (int i = 0; i < 8; i++) sw[STRATA_WMMA_ROW(lane, i) * 16 + l16] = acc[i];
                __syncwarp();
#pragma unroll
                for (int r = 0; r < 2; r++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        o[2 * dt][2 * r + e] += sw[(g + 8 * r) * 16 + 2 * t4 + e];
                        o[2 * dt + 1][2 * r + e] += sw[(g + 8 * r) * 16 + 8 + 2 * t4 + e];
                    }
                __syncwarp();
            }
        }
#elif __CUDA_ARCH__ < 800 && GEMM_TC
        // P -> the warp-private staging tile: the m8n8k4 A fragment of the PV product wants row t + 4*hi and four
        // contiguous keys per lane, which the QK^T D layout does not give for free. One 32-bit store per half pair;
        // the __syncwarp() publishes the tile to the mma step below (the next tile's stores follow the loop's
        // __syncthreads(), so no other barrier is needed).
        if (!skip) {
            const int c = g & 3, hi = g >> 2;
#pragma unroll
            for (int kg = 0; kg < FA_BKL / 32; kg++)
#pragma unroll
                for (int j = 0; j < 2; j++)
#pragma unroll
                    for (int p2 = 0; p2 < 2; p2++)
#pragma unroll
                        for (int p4 = 0; p4 < 2; p4++)
                            *(u32*)(ps + (warp * 16 + 8 * j + (t4 & 1) + 2 * p2 + 4 * hi) * (FA_BKL + 8)
                                       + 8 * (4 * kg + c) + (t4 & 2) + 4 * p4) =
                                h2pack(s2[kg][j][4 * p4 + 2 * p2], s2[kg][j][4 * p4 + 2 * p2 + 1]);
            __syncwarp();
            // O[8*j + (t & 1) + 2*p2 + 4*hi][8*(4*grp + c) + (t & 2) + 4*p4 + e] += sum over the tile's keys of
            // P * V: A from ps (four contiguous keys per lane), B is the transposed V tile, column t + 4*hi, key
            // 4*kg + 0..3 as two half-pairs (the same two 16-bit loads per register that ldsm4t emulation costs).
#pragma unroll
            for (int kg = 0; kg < FA_BKL / 4; kg++)
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const u16* pa = ps + (warp * 16 + 8 * j + t4 + 4 * hi) * (FA_BKL + 8) + 4 * kg;
                    u32 a0 = ld_s32(pa), a1 = ld_s32(pa + 2);
#pragma unroll
                    for (int grp = 0; grp < HD / 32; grp++) {
                        const u16* pb = vs + 4 * kg * PQ + 8 * (4 * grp + c) + t4 + 4 * hi;
                        u32 b0 = (u32)pb[0] | ((u32)pb[PQ] << 16);
                        u32 b1 = (u32)pb[2 * PQ] | ((u32)pb[3 * PQ] << 16);
                        mma884(o2[j][grp], a0, a1, b0, b1);
                    }
                }
        }
#elif MMA_FMA && !STRATA_HIP && !STRATA_PASCAL
        if (!skip) {
            u32 p0[FA_BKL], p1[FA_BKL];
#pragma unroll
            for (int nt = 0; nt < FA_BKL / 8; nt++) {
                u32 e0 = h2pack(s[nt][0], s[nt][1]), e1 = h2pack(s[nt][2], s[nt][3]);
#pragma unroll
                for (int src = 0; src < 4; src++) {
                    u32 w0 = __shfl_sync(0xffffffff, e0, 4 * g + src);
                    u32 w1 = __shfl_sync(0xffffffff, e1, 4 * g + src);
                    p0[nt * 8 + 2 * src]     = (w0 & 0xffffu) | ((w0 & 0xffffu) << 16);
                    p0[nt * 8 + 2 * src + 1] = (w0 >> 16) | (w0 & 0xffff0000u);
                    p1[nt * 8 + 2 * src]     = (w1 & 0xffffu) | ((w1 & 0xffffu) << 16);
                    p1[nt * 8 + 2 * src + 1] = (w1 >> 16) | (w1 & 0xffff0000u);
                }
            }
#pragma unroll
            for (int d = 0; d < HD / 8; d++) {
                const u16* vp = vs + d * 8 + 2 * t4;
                // Widen PV partial sums to FP32 every 8 keys to keep rounding tight across tiles.
#pragma unroll
                for (int ks8 = 0; ks8 < FA_BKL; ks8 += 8) {
                    u32 oh0 = 0, oh1 = 0;
#pragma unroll
                    for (int k = ks8; k < ks8 + 8; k++) {
                        u32 v2 = *(const u32*)(vp + k * PQ);
                        oh0 = fma_f16x2(p0[k], v2, oh0);
                        oh1 = fma_f16x2(p1[k], v2, oh1);
                    }
                    o[d][0] += h2f((u16)oh0);
                    o[d][1] += h2f((u16)(oh0 >> 16));
                    o[d][2] += h2f((u16)oh1);
                    o[d][3] += h2f((u16)(oh1 >> 16));
                }
            }
        }
#else
        if (!skip)
#pragma unroll
        for (int kb = 0; kb < FA_BKL / 16; kb++) {
            u32 a0 = h2pack(s[2 * kb][0], s[2 * kb][1]), a1 = h2pack(s[2 * kb][2], s[2 * kb][3]);
            u32 a2 = h2pack(s[2 * kb + 1][0], s[2 * kb + 1][1]), a3 = h2pack(s[2 * kb + 1][2], s[2 * kb + 1][3]);
#pragma unroll
            for (int d = 0; d < HD / 8; d += 2) {
                u32 b[4];  // transposed: keys kb*16 / dims d*8, keys +8 / dims d*8, keys / dims d*8+8, keys +8 / dims d*8+8
                ldsm4t<PQ, true>(b, vs + (kb * 16 + lr) * PQ + d * 8 + lc);
                mma16816(o[d], a0, a1, a2, a3, b[0], b[1]);
                mma16816(o[d + 1], a0, a1, a2, a3, b[2], b[3]);
            }
        }
#endif
#if K_MODE == 0 && V_MODE == 0
        __syncthreads();
        if (kn <= last) ld(kn, vs, vc, ring_v);
        else cp_async_commit();  // keep one group per tile for the waits (sm_80+; nothing to commit on sm_70)
#endif
        k0 = kn;
    }
#if __CUDA_ARCH__ < 800 && GEMM_TC
    const int c = g & 3, hi = g >> 2;
    // One reduction of the lane's row sums after the last tile: the eight lanes holding a row split its keys.
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
        for (int p2 = 0; p2 < 2; p2++) {
            lT[j][p2] += __shfl_xor_sync(0xffffffff, lT[j][p2], 2);
            lT[j][p2] += __shfl_xor_sync(0xffffffff, lT[j][p2], 4);
            lT[j][p2] += __shfl_xor_sync(0xffffffff, lT[j][p2], 8);
        }
    // gemm_q's sm_70 store loop: register i = 4*p4 + 2*p2 + e sits at row (t & 1) + 2*p2 + 4*hi and column
    // (t & 2) + 4*p4 + e of the 8x8 tile.
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
        for (int grp = 0; grp < HD / 32; grp++)
#pragma unroll
            for (int p2 = 0; p2 < 2; p2++) {
                int row = q0 + warp * 16 + 8 * j + (t4 & 1) + 2 * p2 + 4 * hi;
                if (row >= T) continue;
                float* orow = out + (size_t)row * nh * HD + h * HD;
                const float* gate = qg ? qg + (size_t)row * nh * 2 * HD + h * 2 * HD + HD : nullptr;
                float sk = sink ? sink[h] : -INFINITY;
                float M = fmaxf(mT[j][p2], sk);
                float sc = mT[j][p2] == -INFINITY ? 0.0f : expf(mT[j][p2] - M);
                float den = lT[j][p2] * sc + (sk == -INFINITY ? 0.0f : expf(sk - M));
                float inv = den > 0.0f ? sc / den : 0.0f;
#pragma unroll
                for (int p4 = 0; p4 < 2; p4++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        int col = 8 * (4 * grp + c) + (t4 & 2) + 4 * p4 + e;
                        orow[col] = o2[j][grp][4 * p4 + 2 * p2 + e] * inv * (gate ? sigmoid(gate[col]) : 1.0f);
                    }
            }
#else
    for (int r = 0; r < 2; r++) {
        l[r] += __shfl_xor_sync(0xffffffff, l[r], 1);
        l[r] += __shfl_xor_sync(0xffffffff, l[r], 2);
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        int t = q0 + warp * 16 + g + 8 * r;
        if (t >= T) continue;
        float* orow = out + (size_t)t * nh * HD + h * HD;
        const float* gate = qg ? qg + (size_t)t * nh * 2 * HD + h * 2 * HD + HD : nullptr;
        float sk = sink ? sink[h] : -INFINITY;
        float M = fmaxf(m[r], sk);
        float sc = m[r] == -INFINITY ? 0.0f : expf(m[r] - M);
        float den = l[r] * sc + (sk == -INFINITY ? 0.0f : expf(sk - M));
        float inv = den > 0.0f ? sc / den : 0.0f;
#if TURBO(V_MODE)
        invr[r] = inv;  // store after each 128-value group is rotated below
#else
#pragma unroll
        for (int d = 0; d < HD / 8; d++)
            for (int e = 0; e < 2; e++) {
                int col = d * 8 + 2 * t4 + e;
                orow[col] = o[d][2 * r + e] * inv * (gate ? sigmoid(gate[col]) : 1.0f);
            }
#endif
    }
#if TURBO(V_MODE)
    // Every warp rotates one of its own query rows at a time, so all four warps work in parallel. tro is indexed by
    // warp, not by the four-lane group that produced the values: the four lanes g == gi own the row's 128 dims.
    // Two barriers per WHT group instead of three per (warp, row, group, half): 17 at head_dim 128, 34 at 256.
    for (int gi = 0; gi < 8; gi++)
        for (int gg = 0; gg < HD / 128; gg++) {
#pragma unroll
            for (int r = 0; r < 2; r++)
                if (g == gi)
                    for (int d = 16 * gg; d < 16 * gg + 16; d++)
                        for (int e = 0; e < 2; e++) {
                            int col = d * 8 + 2 * t4 + e;
                            tro[r][warp][col & 127] = o[d][2 * r + e] * invr[r];
                        }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 2; r++) {
                float4 v = make_float4(tro[r][warp][4*lane], tro[r][warp][4*lane+1],
                                       tro[r][warp][4*lane+2], tro[r][warp][4*lane+3]);
                tq_wht4(v, lane, true);
                tro[r][warp][4*lane]=v.x; tro[r][warp][4*lane+1]=v.y;
                tro[r][warp][4*lane+2]=v.z; tro[r][warp][4*lane+3]=v.w;
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 2; r++)
                if (g == gi) {
                    int t = q0 + warp * 16 + gi + 8 * r;
                    if (t < T) {
                        float* orow = out + (size_t)t * nh * HD + h * HD;
                        const float* gate = qg ? qg + (size_t)t * nh * 2 * HD + h * 2 * HD + HD : nullptr;
                        for (int d = 16 * gg; d < 16 * gg + 16; d++)
                            for (int e = 0; e < 2; e++) {
                                int col = d * 8 + 2 * t4 + e;
                                orow[col] = tro[r][warp][col & 127] * (gate ? sigmoid(gate[col]) : 1.0f);
                            }
                    }
                }
            __syncthreads();  // the staging cells are free before the next gi
        }
#endif
#endif
}
// Four f32 from shared memory, a load the compiler may not hoist: in attn_prefill_llama it would lift every query
// load out of the key loop and spill them.
__device__ __forceinline__ float4 lds4_keep(const float* p) {
#if STRATA_HIP
    const volatile float* v = p;
    return make_float4(v[0], v[1], v[2], v[3]);
#else
    float4 v;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
    return v;
#endif
}
// warp_sum's xor tree over the lane partials of a one-warp dot (lane l: q[d] k[d] summed over d = l, l + 32, ..),
// replayed in one thread for 4 queries (q: rows of 16 queries per dim, 4 adjacent) against one key row. Subtree C0 at
// level L holds the lanes whose 5-bit reversal is C0 .. C0 + 2^L - 1: level 1 pairs lanes l, l + 16, level 5 is the sum.
template <int HD, int L, int C0>
__device__ __forceinline__ void llama_dot_tree(const float* q, const u16* k, float* o) {
    if constexpr (L == 0) {
        constexpr int l = (C0 & 1) << 4 | (C0 & 2) << 2 | (C0 & 4) | (C0 & 8) >> 2 | (C0 & 16) >> 4;
#pragma unroll
        for (int u = 0; u < 4; u++) o[u] = 0.0f;
#pragma unroll
        for (int i = 0; i < HD / 32; i++) {
            float kv = h2f(k[32 * i + l]);
            float4 qv = lds4_keep(q + (32 * i + l) * 16);
            o[0] += qv.x * kv; o[1] += qv.y * kv; o[2] += qv.z * kv; o[3] += qv.w * kv;
        }
    } else {
        float a[4], b[4];
        llama_dot_tree<HD, L - 1, C0>(q, k, a);
        llama_dot_tree<HD, L - 1, C0 + (1 << (L - 1))>(q, k, b);
#pragma unroll
        for (int u = 0; u < 4; u++) o[u] = a[u] + b[u];
    }
}
// --llama-numerics prefill attention: f32 throughout, like llama.cpp's CPU tiled path (the tensor-core kernel above
// rounds q and the softmax weights to f16). Every query keeps the float operations of a one-query-at-a-time sweep in
// their order: per 32-key chunk the score is the lane-strided dot plus warp_sum's xor tree, then the online softmax
// and the V sum key by key. The block shares each K/V chunk between Q queries and takes each exp once.
template <int HD>
__device__ void attn_prefill_llama(const float* q, const u16* kc, const u16* vc, const float* qg, float* out,
                                   const int* step, int T, int nh, int nkv, float scale, const unsigned* qm, int mw,
                                   const float* sink, int win) {
    constexpr int R = (HD + 127) / 128, Q = 16, C = 32, KP = HD + 2;  // KP: odd word stride, lanes read distinct K rows
    // 2 (Q + 2 C) HD + 4 C + 8 Q C bytes: fits attn_prefill_smem_bk at every head_dim, also bk 16
    extern __shared__ __align__(16) u16 fa_sm[];
    float* sq = (float*)fa_sm;           // HD x Q queries
    float* es = sq + HD * Q;             // Q x C scores
    float* ex = es + Q * C;              // C x Q their exps
    u16* ks = (u16*)(ex + C * Q);        // C x KP keys
    u16* vs = ks + C * KP;               // C x HD values
    __shared__ float sm_m[Q], sm_mn[Q], sm_l[Q], sm_cs[Q];
    __shared__ int sm_n[Q];
    int h = blockIdx.y, kvh = h / (nh / nkv), tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    int tb1 = min(T, (int)blockIdx.x * FA_BQ + FA_BQ);
    for (int t0 = blockIdx.x * FA_BQ; t0 < tb1; t0 += Q) {
        int nq = min(Q, tb1 - t0), pmax = step[0] + t0 + nq - 1;
        __syncthreads();
        for (int i = tid; i < nq * HD; i += blockDim.x) sq[(i % HD) * Q + i / HD] = q[(size_t)(t0 + i / HD) * nh * HD + h * HD + i % HD];
        if (tid < Q) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
        float acc[Q][R];
#pragma unroll
        for (int qi = 0; qi < Q; qi++)
#pragma unroll
            for (int r = 0; r < R; r++) acc[qi][r] = 0.0f;
        for (int k0 = 0; k0 <= pmax; k0 += C) {
            int nk = min(C, pmax + 1 - k0);
            __syncthreads();
            for (int i = tid; i < nk * HD / 2; i += blockDim.x) {
                int j = i / (HD / 2), d = 2 * (i % (HD / 2));
                size_t o = ((size_t)(k0 + j) * nkv + kvh) * HD + d;
                *(unsigned*)(ks + j * KP + d) = *(const unsigned*)(kc + o);
                *(unsigned*)(vs + j * HD + d) = *(const unsigned*)(vc + o);
            }
            __syncthreads();
            // Scores: lane j, queries 4 w + u, each key value read once for the 4 (see llama_dot_tree).
            if (k0 + lane <= step[0] + t0 + min(nq - 1, 4 * w + 3)) {
                float sc4[4];
                llama_dot_tree<HD, 5, 0>(sq + 4 * w, ks + lane * KP, sc4);
#pragma unroll
                for (int u = 0; u < 4; u++) {
                    int qi = 4 * w + u, t = t0 + qi, p = step[0] + t, j = lane;
                    if (qi < nq && k0 + j <= p)
                        es[qi * C + j] = (qm && !qsa_bit(qm, mw, t, k0 + j)) || (win > 0 && k0 + j + win <= p) ? -INFINITY : sc4[u] * scale;
                }
            }
            __syncthreads();
            // Online softmax: lanes take the exps of warp w's queries, then one thread a query sums l key by key.
#pragma unroll
            for (int u = 0; u < 4; u++) {
                int qi = 4 * w + u, n = min(C, step[0] + t0 + qi + 1 - k0);
                if (qi >= nq || n <= 0) continue;
                const float* e = es + qi * C;
                float mn = sm_m[qi];
                for (int j = 0; j < n; j++) mn = fmaxf(mn, e[j]);
                if (lane < n) ex[lane * Q + qi] = mn == -INFINITY ? 0.0f : expf(e[lane] - mn);
                if (lane == 0) sm_mn[qi] = mn;
            }
            __syncthreads();
            if (tid < nq) {
                int n = min(C, step[0] + t0 + tid + 1 - k0), nn = 0;
                if (n > 0 && sm_mn[tid] != -INFINITY) {  // else every key so far hidden by the QSA mask
                    float mn = sm_mn[tid], cs = expf(sm_m[tid] - mn), l = sm_l[tid] * cs;
                    for (int j = 0; j < n; j++) l += ex[j * Q + tid];
                    sm_l[tid] = l; sm_cs[tid] = cs; sm_m[tid] = mn; nn = n;
                }
                sm_n[tid] = nn;
            }
            __syncthreads();
            int nqk[Q], nmax = 0;
#pragma unroll
            for (int qi = 0; qi < Q; qi++) {
                nqk[qi] = qi < nq ? sm_n[qi] : 0;
                nmax = max(nmax, nqk[qi]);
                if (!nqk[qi]) continue;
#pragma unroll
                for (int r = 0; r < R; r++) acc[qi][r] *= sm_cs[qi];
            }
            for (int j = 0; j < nmax; j++) {  // per query still key by key; each V value serves every query
                __align__(16) float e[Q];  // written four values at a time through float4 below
#pragma unroll
                for (int c = 0; c < Q / 4; c++) *(float4*)(e + 4 * c) = *(const float4*)(ex + j * Q + 4 * c);
#pragma unroll
                for (int r = 0; r < R; r++) {
                    if (tid + 128 * r >= HD) continue;
                    float vv = h2f(vs[j * HD + tid + 128 * r]);
#pragma unroll
                    for (int qi = 0; qi < Q; qi++)
                        if (j < nqk[qi]) acc[qi][r] += e[qi] * vv;
                }
            }
        }
#pragma unroll
        for (int qi = 0; qi < Q; qi++) {
            if (qi >= nq) continue;
            int t = t0 + qi;
            float m = sm_m[qi], l = sm_l[qi];
            const float* gate = qg ? qg + (size_t)t * nh * 2 * HD + h * 2 * HD + HD : nullptr;
            float sk = sink ? sink[h] : -INFINITY;
            float M = fmaxf(m, sk);
            float sc = m == -INFINITY ? 0.0f : expf(m - M);
            float den = l * sc + (sk == -INFINITY ? 0.0f : expf(sk - M));
            float inv = den > 0.0f ? sc / den : 0.0f;
#pragma unroll
            for (int r = 0; r < R; r++) {
                int d = tid + 128 * r;
                if (d < HD) out[(size_t)t * nh * HD + h * HD + d] = acc[qi][r] * inv * (gate ? sigmoid(gate[d]) : 1.0f);
            }
        }
    }
}
#define DEF_FA(HD) \
    extern "C" __global__ void __launch_bounds__(FA_THREADS_FOR(HD)) attn_prefill_##HD(const float* q, const u16* kc, const u16* vc, \
            const float* qg, float* out, const int* step, int T, int nh, int nkv, float scale, const unsigned* qm, int mw, \
            const float* sink, int win, int ts) { \
        if (LLAMA_Q8) attn_prefill_llama<HD>(q, kc, vc, qg, out, step, T, nh, nkv, scale, qm, mw, sink, win);         \
        else attn_prefill_t<HD>(q, kc, vc, qg, out, step, T, nh, nkv, scale, qm, mw, sink, win, ts, nullptr, nullptr, nullptr, 0); \
    }
DEF_FA(64) DEF_FA(128) DEF_FA(256)

// Double the number of queries sharing each K/V tile on Ampere and newer.
// The key order and each warp's 16-row computation stay unchanged.
#if __CUDA_ARCH__ >= 800 && K_MODE == 0 && V_MODE == 0
extern "C" __global__ void __launch_bounds__(256) attn_wide_256(const float* q, const u16* kc, const u16* vc,
        const float* qg, float* out, const int* step, int T, int nh, int nkv, float scale) {
    attn_prefill_t<256, false, 128>(q, kc, vc, qg, out, step, T, nh, nkv, scale,
        nullptr, 0, nullptr, 0, 0, nullptr, nullptr, nullptr, 0);
}
#endif

// The paged prefill entries: kc/vc are the layer's pool bases, each key position resolving through the page table
// (attn_prefill_t's PAGED instantiation); the QSA mask, sink and window are attn_prefill_'s. Llama numerics are not
// paged (the host gate rejects them). Separate entry points, so the contiguous codegen above is untouched.
#define DEF_FA_PAGED(HD) \
    extern "C" __global__ void __launch_bounds__(FA_THREADS_FOR(HD)) attn_prefill_paged_##HD(const float* q, const u16* kc, const u16* vc, \
            const float* qg, float* out, const int* step, int T, int nh, int nkv, float scale, const unsigned* qm, int mw, \
            const float* sink, int win, int ts, const u16* ring_k, const u16* ring_v, const int* page_table, int page_size) { \
        attn_prefill_t<HD, true>(q, kc, vc, qg, out, step, T, nh, nkv, scale, qm, mw, sink, win, ts, ring_k, ring_v, page_table, page_size); \
    }
DEF_FA_PAGED(64) DEF_FA_PAGED(128) DEF_FA_PAGED(256)

// ---- QSA gather prefill (head_dim 256) ----
// grid = (T, nkv), block = 128 (4 warps): token qi = blockIdx.x (position step[0] + qi) attends only its `sel` row of
// cells (qsa_select's cell-list mode: [count, cells...], count -1 = dense row 0 ..= pos), so the block's cost is flat
// in depth instead of sweeping the tile range. The structure is attn_decode_t's sel consumption (cell-list loads
// through ldkv, per-lane slices, warp-summed scores, online softmax in chunks of C cells) with attn_prefill_t's
// geometry: each block is one KV head, all G = nh / nkv query heads of it. hd = 256 (PER = 8: 32 lanes x 8 dims).
// K/V are dequantized by ldkv exactly as attn_decode_t does; turbo modes rotate Q once into shared memory before
// the dot products and inverse-rotate the merged output once before the gate, as attn_decode_t's epilogue does.
template <int G>
__device__ __forceinline__ void attn_prefill_gather_t(const float* q, const u16* kc, const u16* vc, const float* qg,
                                                      float* out, const int* step, int nh, int nkv, float scale,
                                                      const int* sel, int sst) {
    constexpr int hd = 256, PER = 8, C = 32, W = 4, J = C / W;  // cells per chunk, per warp
    extern __shared__ float ga_sm[];
    float* sq = ga_sm;                  // G * hd query values
    float* sacc = sq + G * hd;          // W * hd block partials of the epilogue
    float* ss = sacc + W * hd;          // G * C scores of the chunk, then their weights
    float* sc = ss + G * C;             // G rescale factors
    float* sm = sc + G;                 // G running maxima
    float* sl = sm + G;                 // G running sums
    const int qi = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int* s = sel + (size_t)qi * sst;
    int n = s[0], dense = n < 0;
    if (dense) n = step[0] + qi + 1;
    auto cell = [&](int i) { return dense ? i : s[1 + i]; };
    for (int i = tid; i < G * hd; i += 128) sq[i] = q[(size_t)qi * nh * hd + kvh * G * hd + i];
    if (tid < G) { sm[tid] = -INFINITY; sl[tid] = 0.0f; }
    __syncthreads();
#if TURBO(K_MODE)
    // Rotate Q into the stored K domain once, as attn_decode_t does: warp 0 walks every head and 128-value group.
    if (w == 0) {
        for (int i = 0; i < G; i++) {
            for (int gg = 0; gg < hd / 128; gg++) {
                int base = i * hd + gg * 128 + 4 * lane;
                float4 v = make_float4(sq[base], sq[base+1], sq[base+2], sq[base+3]);
                tq_wht4(v, lane, false);
                sq[base]=v.x; sq[base+1]=v.y; sq[base+2]=v.z; sq[base+3]=v.w;
            }
        }
    }
    __syncthreads();
#endif
    float acc[G][PER];
    for (int i = 0; i < G; i++)
        for (int d = 0; d < PER; d++) acc[i][d] = 0.0f;
    for (int c0 = 0; c0 < n; c0 += C) {
        // This warp's J cells of the chunk: each lane the 8 dims at lane * 8 (ascending dims, as attn_decode_t).
        unsigned kr[J][PER / 2];
        float kf[J][PER];
#pragma unroll
        for (int j = 0; j < J; j++) {
            int t = c0 + w * J + j;
            for (int d = 0; d < PER / 2; d++) kr[j][d] = 0;
            if (t < n) {
                size_t r = ((size_t)cell(t) * nkv + kvh) * hd + lane * PER;
                ldkv<K_MODE, PER, TQ_KBITS>(kc, r, hd, kr[j]);
            }
            for (int d = 0; d < PER; d++) kf[j][d] = hraw(kr[j], d);
        }
#pragma unroll
        for (int j = 0; j < J; j++)
#pragma unroll
            for (int i = 0; i < G; i++) {
                float s = 0.0f;
                for (int d = 0; d < PER; d++) s += sq[i * hd + lane * PER + d] * kf[j][d];
                s = warp_sum(s);
                int t = c0 + w * J + j;
                if (lane == 0) ss[i * C + w * J + j] = t < n ? s * scale : -INFINITY;
            }
        __syncthreads();
        // Online softmax: warp w owns heads w, w + W, ...; it reads all C cells the four warps wrote.
        for (int i = w; i < G; i += W) {
            float mn = fmaxf(sm[i], warp_max(ss[i * C + lane]));
            float cs = sm[i] == -INFINITY ? 0.0f : expf(sm[i] - mn);
            float e = expf(ss[i * C + lane] - mn);
            ss[i * C + lane] = e;
            float l = sl[i] * cs + warp_sum(e);
            if (lane == 0) { sm[i] = mn; sl[i] = l; sc[i] = cs; }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < G; i++)
            for (int d = 0; d < PER; d++) acc[i][d] *= sc[i];
#pragma unroll
        for (int j = 0; j < J; j++) {
            int t = c0 + w * J + j;
            if (t >= n) continue;
            unsigned vr[PER / 2];
            size_t r = ((size_t)cell(t) * nkv + kvh) * hd + lane * PER;
            ldkv<V_MODE, PER, TQ_VBITS>(vc, r, hd, vr);
            float e[G];
            for (int i = 0; i < G; i++) e[i] = ss[i * C + w * J + j];
#pragma unroll
            for (int i = 0; i < G; i++)
                for (int d = 0; d < PER; d++) acc[i][d] += e[i] * hraw(vr, d);
        }
        __syncthreads();
    }
    // Epilogue: sum the four warps' cell partials, normalize as attn_prefill_t does (inv = sc / den, no sink here).
#pragma unroll
    for (int i = 0; i < G; i++) {
        for (int d = 0; d < PER; d++) sacc[w * hd + lane * PER + d] = acc[i][d];
        __syncthreads();
        float inv = sl[i] > 0.0f ? 1.0f / sl[i] : 0.0f;
#if TURBO(V_MODE)
        // Inverse-rotate the merged output once per 128-value group before the gate, as attn_decode_t's epilogue does.
        for (int x = tid; x < hd; x += 128)
            sq[x] = (sacc[x] + sacc[hd + x] + sacc[2 * hd + x] + sacc[3 * hd + x]) * inv;
        __syncthreads();
        if (w == 0) {
            for (int gg = 0; gg < hd / 128; gg++) {
                int base = gg * 128 + 4 * lane;
                float4 v = make_float4(sq[base], sq[base+1], sq[base+2], sq[base+3]);
                tq_wht4(v, lane, true);
                sq[base]=v.x; sq[base+1]=v.y; sq[base+2]=v.z; sq[base+3]=v.w;
            }
        }
        __syncthreads();
        for (int x = tid; x < hd; x += 128) {
            float gate = qg ? sigmoid(qg[(size_t)qi * nh * 2 * hd + (kvh * G + i) * 2 * hd + hd + x]) : 1.0f;
            out[(size_t)qi * nh * hd + (kvh * G + i) * hd + x] = sq[x] * gate;
        }
#else
        for (int x = tid; x < hd; x += 128) {
            float o = sacc[x] + sacc[hd + x] + sacc[2 * hd + x] + sacc[3 * hd + x];
            float gate = qg ? sigmoid(qg[(size_t)qi * nh * 2 * hd + (kvh * G + i) * 2 * hd + hd + x]) : 1.0f;
            out[(size_t)qi * nh * hd + (kvh * G + i) * hd + x] = o * inv * gate;
        }
#endif
        __syncthreads();
    }
}
// QSA cell lists only exist for hd = 256; the launcher bails on anything else. G is the query group of a KV head
// (nh / nkv): a switch rather than a runtime loop, so the per-thread accumulator stays in registers.
extern "C" __global__ void __launch_bounds__(128) attn_prefill_gather(const float* q, const u16* kc, const u16* vc,
                                                                     const float* qg, float* out, const int* step, int T,
                                                                     int nh, int nkv, float scale, const int* sel, int sst) {
    switch (nh / nkv) {
        case 1: attn_prefill_gather_t<1>(q, kc, vc, qg, out, step, nh, nkv, scale, sel, sst); break;
        case 2: attn_prefill_gather_t<2>(q, kc, vc, qg, out, step, nh, nkv, scale, sel, sst); break;
        case 4: attn_prefill_gather_t<4>(q, kc, vc, qg, out, step, nh, nkv, scale, sel, sst); break;
        case 8: attn_prefill_gather_t<8>(q, kc, vc, qg, out, step, nh, nkv, scale, sel, sst); break;
        case 12: attn_prefill_gather_t<12>(q, kc, vc, qg, out, step, nh, nkv, scale, sel, sst); break;
        case 16: attn_prefill_gather_t<16>(q, kc, vc, qg, out, step, nh, nkv, scale, sel, sst); break;
        default: __trap();
    }
}

#if STRATA_HIP
#if STRATA_HIP
template <int G>
__device__ __forceinline__ void attn_prefill_gather_w32_t(const float* q, const u16* kc, const u16* vc, const float* qg,
                                                          float* out, const int* step, int nh, int nkv, float scale,
                                                          const int* sel, int sst) {
    constexpr int hd = 256, PER = 8, ST = hd / PER, C = 32;
    __shared__ uint4 sq[G][ST];
    __shared__ float sp[C][G];
    __shared__ float sm_[G], sl_[G];
    const int qi = blockIdx.x, kvh = blockIdx.y, lane = threadIdx.x;
    const int* s = sel + (size_t)qi * sst;
    int n = s[0];
    const bool dense = n < 0;
    if (dense) n = step[0] + qi + 1;
    auto cell = [&](int i) -> int { return dense ? i : s[1 + i]; };
    const size_t qbase = ((size_t)qi * nh + kvh * G) * hd;
    for (int i = lane; i < G * ST; i += 32) {
        const int g = i / ST, a = i % ST;
        const float* qp = q + qbase + g * hd + a * PER;
        sq[g][a] = make_uint4(h2pack(qp[0] * scale, qp[1] * scale), h2pack(qp[2] * scale, qp[3] * scale),
                              h2pack(qp[4] * scale, qp[5] * scale), h2pack(qp[6] * scale, qp[7] * scale));
    }
    if (lane < G) { sm_[lane] = -INFINITY; sl_[lane] = 0.0f; }
    __syncwarp();
    float acc[G][PER];
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
        for (int d = 0; d < PER; d++) acc[g][d] = 0.0f;
    for (int c0 = 0; c0 < n; c0 += C) {
        const int t = c0 + lane;
        float sc[G];
#pragma unroll
        for (int g = 0; g < G; g++) sc[g] = -INFINITY;
        if (t < n) {
            const size_t r0 = ((size_t)cell(t) * nkv + kvh) * hd;
#pragma unroll
            for (int g = 0; g < G; g++) sc[g] = 0.0f;
#pragma unroll 1
            for (int a = 0; a < ST; a++) {
                unsigned kr[PER / 2];
                ldkv<K_MODE, PER, TQ_KBITS>(kc, r0 + a * PER, hd, kr);
#pragma unroll
                for (int g = 0; g < G; g++) {
                    const uint4 qv = sq[g][a];
                    sc[g] = strata_hip::fdot2(kr[0], qv.x, sc[g]);
                    sc[g] = strata_hip::fdot2(kr[1], qv.y, sc[g]);
                    sc[g] = strata_hip::fdot2(kr[2], qv.z, sc[g]);
                    sc[g] = strata_hip::fdot2(kr[3], qv.w, sc[g]);
                }
            }
        }
        float e[G];
#pragma unroll
        for (int g = 0; g < G; g++) {
            const float mg = sm_[g];
            const float cm = warp_max(sc[g]);
            const float mn = fmaxf(mg, cm);
            const float cs = mg == -INFINITY ? 0.0f : __expf(mg - mn);
            const float ev = sc[g] == -INFINITY ? 0.0f : __expf(sc[g] - mn);
            e[g] = ev;
            const float lg = sl_[g] * cs + warp_sum(ev);
            if (lane == 0) { sm_[g] = mn; sl_[g] = lg; }
#pragma unroll
            for (int d = 0; d < PER; d++) acc[g][d] *= cs;
        }
#pragma unroll
        for (int g = 0; g < G; g++) sp[lane][g] = e[g];
        __syncwarp();
#pragma unroll 2
        for (int j = 0; j < C; j++) {
            if (c0 + j >= n) break;
            unsigned vr[PER / 2];
            ldkv<V_MODE, PER, TQ_VBITS>(vc, ((size_t)cell(c0 + j) * nkv + kvh) * hd + lane * PER, hd, vr);
            float vf[PER];
#pragma unroll
            for (int d = 0; d < PER; d++) vf[d] = hraw(vr, d);
            float ej[G];
#pragma unroll
            for (int g = 0; g < G; g++) ej[g] = sp[j][g];
#pragma unroll
            for (int g = 0; g < G; g++)
#pragma unroll
                for (int d = 0; d < PER; d++) acc[g][d] = fmaf(ej[g], vf[d], acc[g][d]);
        }
        __syncwarp();
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
        const float lg = sl_[g];
        const float inv = lg > 0.0f ? __fdividef(1.0f, lg) : 0.0f;
        const size_t hrow = (size_t)qi * nh + kvh * G + g;
        float* orow = out + hrow * hd + lane * PER;
        const float* grow = qg ? qg + hrow * 2 * hd + hd + lane * PER : nullptr;
#pragma unroll
        for (int d = 0; d < PER; d++) {
            float v = acc[g][d] * inv;
            if (grow) v *= sigmoid(grow[d]);
            orow[d] = v;
        }
    }
}


extern "C" __global__ void __launch_bounds__(32) attn_prefill_gather_w32(const float* q, const u16* kc, const u16* vc,
                                                                         const float* qg, float* out, const int* step, int T,
                                                                         int nh, int nkv, float scale, const int* sel, int sst) {
    attn_prefill_gather_w32_t<8>(q, kc, vc, qg, out, step, nh, nkv, scale, sel, sst);
}
#endif

// A pair of signed q8 bytes (low byte first, the cache's even-then-odd order) times one block scale, as two f16
// values: q * d rounded once to f16, which is ldkv's M == 1 result.
__device__ __forceinline__ u32 q8_h2(u32 x, float s) {
    return (u32)f2h((float)(signed char)(x & 0xffu) * s) | ((u32)f2h((float)(signed char)((x >> 8) & 0xffu) * s) << 16);
}
// `attn_prefill_gather` on the WMMA matrix cores (HIP gfx12, opt-in with STRATA_QSA_GATHER_WMMA=1; the design of hipfire's
// indexed_attention_gathered_wmma_f16_gfx1201, Apache-2.0). f16 or q8 K and V caches (K_MODE/V_MODE 0/1, any mix), hd
// 256, G = nh / nkv <= 16 only; the launcher keeps everything else on the scalar kernel. Same grid (T, nkv), block 128
// (4 waves). The G query heads are the 16 rows of the WMMA M side (zero rows past G). Per tile of TK = 64 selected cells:
//   S: wave w takes cells 16 w .. +16: S[head][cell] = Q K^T, Q as f16 fragments in registers, K rows straight from the
//      cache (one lane a cell; a q8 row dequantized to f16 fragments in registers before the WMMA), 16 WMMA over hd;
//      scaled and written to shared memory (-inf past the list's end).
//   softmax: 8 lanes a head, fp32 online softmax (running max and sum in registers); P goes to shared memory as f16.
//   O += P V: the tile's V rows are staged through shared memory ([cell][hd + 8]) as f16 (a q8 row dequantized while
//      staged) and read as the transposed B operand; wave w owns dims 64 w .. +64 (4 accumulator tiles). Products are
//      f16, sums f32; the sum of the weights is f32.
extern "C" __global__ void __launch_bounds__(128) attn_prefill_gather_wmma(const float* q, const u16* kc, const u16* vc,
                                                                          const float* qg, float* out, const int* step, int T,
                                                                          int nh, int nkv, float scale, const int* sel, int sst) {
#if GEMM_WMMA && K_MODE <= 1 && V_MODE <= 1
    constexpr int hd = 256, TK = 64, VS = hd + 8, PP = TK + 8, SS = TK + 1;
    constexpr int KB = hd + hd / 16;            // bytes of a q8 cache row (256 int8 + eight f16 block scales)
    __shared__ __align__(16) u16 vs[TK * VS];   // the tile's V rows
    __shared__ __align__(16) u16 ps[16 * PP];   // P, 16 heads x TK cells, f16
    __shared__ float ss[16 * SS];               // scaled scores
    __shared__ float al[16], sl[16];            // rescale of the tile, final sums
    const float ninf = __int_as_float(0xff800000);
    const int qi = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, l16 = lane & 15;
    const int w0 = STRATA_WMMA_K0(lane), G = nh / nkv;
    const int* s = sel + (size_t)qi * sst;
    int n = s[0];
    const bool dense = n < 0;
    if (dense) n = step[0] + qi + 1;
    strata_hip::strata_hk qa[16];
    {
        const float* qp = q + (size_t)qi * nh * hd + (size_t)(kvh * G + l16) * hd + w0;
#pragma unroll
        for (int k = 0; k < 16; k++)
#pragma unroll
            for (int e = 0; e < STRATA_WMMA_K; e++) qa[k][e] = (_Float16)(l16 < G ? qp[16 * k + e] : 0.0f);
    }
    strata_hip::strata_f8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int i = 0; i < 8; i++) acc[j][i] = 0.0f;
    const int h = tid >> 3, sub = tid & 7;
    float m = ninf, l = 0.0f;
    for (int c0 = 0; c0 < n; c0 += TK) {
        __syncthreads();
        if constexpr (V_MODE == 0) {
            for (int i = tid; i < TK * 32; i += 128) {
                const int r = i >> 5, c = i & 31, t = c0 + r;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (t < n) v = *(const uint4*)(vc + ((size_t)(dense ? t : s[1 + t]) * nkv + kvh) * hd + 8 * c);
                *(uint4*)(vs + r * VS + 8 * c) = v;
            }
        } else {
            // Two threads a q8 row, four 32-value blocks each: read the block's bytes and scale, write the f16 values.
            const int r = tid >> 1, b0 = (tid & 1) * (hd / 64), t = c0 + r;
            const u16* dst = vs + r * VS + 32 * b0;
            if (t < n) {
                const unsigned char* row = (const unsigned char*)(vc + ((size_t)(dense ? t : s[1 + t]) * nkv + kvh) * (KB / 2));
#pragma unroll
                for (int b = 0; b < hd / 64; b++) {
                    const float sc = h2f(*(const u16*)(row + hd + 2 * (b0 + b)));
                    const unsigned char* src = row + 32 * (b0 + b);
                    u32* out = (u32*)(dst + 32 * b);
#pragma unroll
                    for (int u = 0; u < 4; u++) {
                        // 8-byte loads: a q8 row is 136 B, so a row starts 8- but not 16-byte aligned.
                        const uint2 x = *(const uint2*)(src + 8 * u);
                        out[4 * u] = q8_h2(x.x, sc);
                        out[4 * u + 1] = q8_h2(x.x >> 16, sc);
                        out[4 * u + 2] = q8_h2(x.y, sc);
                        out[4 * u + 3] = q8_h2(x.y >> 16, sc);
                    }
                }
            } else {
                for (int u = 0; u < 32 * hd / 64 / 8; u++) *(uint4*)(dst + 8 * u) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        {
            const int t = c0 + 16 * w + l16;
            const bool ok = t < n;
            const size_t row = (size_t)(ok ? (dense ? t : s[1 + t]) : 0) * nkv + kvh;
            if constexpr (K_MODE == 0) {
                const u16* kr = kc + row * hd + w0;
                strata_hip::strata_f8 c;
#pragma unroll
                for (int i = 0; i < 8; i++) c[i] = 0.0f;
#pragma unroll
                for (int k = 0; k < 16; k++) c = strata_hip::strata_wmma(qa[k], strata_hip::strata_ld_wmma(kr + 16 * k), c);
#pragma unroll
                for (int i = 0; i < 8; i++) ss[STRATA_WMMA_ROW(lane, i) * SS + 16 * w + l16] = ok ? c[i] * scale : ninf;
            } else {
                // A q8 K row: the f16 fragments are dequantized from the row's 128 bytes + 8 scales into registers.
                const unsigned char* row8 = (const unsigned char*)(kc + row * (KB / 2));
                strata_hip::strata_f8 c;
#pragma unroll
                for (int i = 0; i < 8; i++) c[i] = 0.0f;
#pragma unroll
                for (int k = 0; k < 16; k++) {
                    // The fragment's STRATA_WMMA_K dims start at 16 k + w0 (8- or 16-aligned), inside one 32-value block.
                    const int d0 = 16 * k + w0;
                    const float sc = h2f(*(const u16*)(row8 + hd + 2 * (d0 >> 5)));
                    unsigned w4[STRATA_WMMA_K / 4];
#pragma unroll
                    for (int i = 0; i < STRATA_WMMA_K / 4; i++) w4[i] = *(const unsigned*)(row8 + d0 + 4 * i);
                    strata_hip::strata_hk kb;
#pragma unroll
                    for (int i = 0; i < STRATA_WMMA_K / 4; i++)
#pragma unroll
                        for (int b = 0; b < 4; b++)
                            kb[4 * i + b] = (_Float16)((float)(signed char)((w4[i] >> (8 * b)) & 0xffu) * sc);
                    c = strata_hip::strata_wmma(qa[k], kb, c);
                }
#pragma unroll
                for (int i = 0; i < 8; i++) ss[STRATA_WMMA_ROW(lane, i) * SS + 16 * w + l16] = ok ? c[i] * scale : ninf;
            }
        }
        __syncthreads();
        {
            float x[8], mx = ninf;
#pragma unroll
            for (int j = 0; j < 8; j++) { x[j] = ss[h * SS + sub * 8 + j]; mx = fmaxf(mx, x[j]); }
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
            const float mn = fmaxf(m, mx), a = m == ninf ? 0.0f : expf(m - mn);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; j++) { float p = expf(x[j] - mn); sum += p; ps[h * PP + sub * 8 + j] = f2h(p); }
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
            l = l * a + sum;
            m = mn;
            if (sub == 0) al[h] = a;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const float a = al[STRATA_WMMA_ROW(lane, i)];
#pragma unroll
            for (int j = 0; j < 4; j++) acc[j][i] *= a;
        }
#pragma unroll
        for (int k0 = 0; k0 < TK; k0 += 16) {
            const strata_hip::strata_hk pa = strata_hip::strata_ld_wmma(ps + l16 * PP + k0 + w0);
            const u16* vb = vs + (k0 + w0) * VS + w * 64 + l16;
#pragma unroll
            for (int j = 0; j < 4; j++) acc[j] = strata_hip::strata_wmma(pa, strata_hip::strata_ld_wmma_t(vb + 16 * j, VS), acc[j]);
        }
    }
    if (sub == 0) sl[h] = l;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int r = STRATA_WMMA_ROW(lane, i);
        if (r >= G) continue;
        const float inv = sl[r] > 0.0f ? 1.0f / sl[r] : 0.0f;
        const size_t hh = (size_t)qi * nh + kvh * G + r;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int d = w * 64 + 16 * j + l16;
            const float gate = qg ? sigmoid(qg[hh * 2 * hd + hd + d]) : 1.0f;
            out[hh * hd + d] = acc[j][i] * inv * gate;
        }
    }
#endif
}
#endif

// ---- QSA sparse attention indexer (qwen4exp, see Model::qsa) ----
// Raw indexer keys (128 dims) are pooled per block of 4 positions: mean, rms norm, NEOX rope at the block's first
// position. A query row scores each complete block by sum over its 4 heads of relu(q . k) / sqrt(128) and attends to
// the top `top` blocks plus the tail of its incomplete block; rows with at most `top` complete blocks stay dense.
#define QSA_D 128
#define QSA_H 4

// grid = t / 4 + 1, block = 128 (thread d owns dim d). t raw keys at positions p0 = step[0] ..; CTA i pools block
// p0 / 4 + i if this call completes it. Members before p0 come from `ring` (the raw keys of the last 32 positions,
// slot = position % 32); CTA 0, the only one reading the ring, then stores this call's keys. 32 rows, more than a
// verify writes: after a rollback the keys of the kept positions are still there.
// `off`: the positions a K/V window dropped (a multiple of 128): step[0] is a cache row, the block's RoPE position is
// its first row + off.
extern "C" __global__ void qsa_pool(const float* ik, float* ring, float* pool, const float* w, const int* step, int t,
                                    int n_rot, float base, float eps, int off) {
    int d = threadIdx.x, p0 = step[0], b = p0 / 4 + blockIdx.x;
    __shared__ float sx[QSA_D];
    if (4 * b + 4 <= p0 + t) {
        float x = 0.0f;
        for (int m = 0; m < 4; m++) {
            int p = 4 * b + m;
            x += (p >= p0 ? ik[(size_t)(p - p0) * QSA_D + d] : ring[(p & 31) * QSA_D + d]) / 4.0f;
        }
        float ss = block_sum(x * x);
        sx[d] = x * (1.0f / sqrtf(ss / QSA_D + eps)) * w[d];
        __syncthreads();
        int half = n_rot / 2, i = d < half ? d : d - half;
        float y = sx[d];
        if (d < n_rot) {
            double theta = (double)(4 * b + off) * pow((double)base, -2.0 * i / n_rot);
            float s = (float)sin(theta), c = (float)cos(theta);
            y = d < half ? sx[d] * c - sx[d + half] * s : sx[d - half] * s + sx[d] * c;
        }
        pool[(size_t)b * QSA_D + d] = y;
    }
    if (blockIdx.x == 0)
        for (int p = max(p0, p0 + t - 32); p < p0 + t; p++) ring[(p & 31) * QSA_D + d] = ik[(size_t)(p - p0) * QSA_D + d];
}

// Lane `lane`'s share of a QSA dot product: dims 4 * lane .. + 3, in this order and with this contraction. qsa_score and
// qsa_score_s both call it, so both compile it to the same instructions and their scores agree bit for bit.
__device__ __forceinline__ float qsa_dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

// grid = (64, ceil(rows / 8)), block = 256: warp w of CTA (x, y) scores blocks x * 8 + w, + 512, ... for query rows
// 8y .. 8y + 7 (row r at position step[0] + r0 + r, QSA_H normed and roped heads of QSA_D at q + r * QSA_H * QSA_D)
// into score[r * nbs + b]; the 8 rows share each pool read.
extern "C" __global__ void qsa_score(const float* q, const float* pool, float* score, const int* step, int r0, int rows,
                                     int nbs, int top) {
    __shared__ float4 sq[8 * QSA_H * QSA_D / 4];
    int r1 = blockIdx.y * 8, n = min(8, rows - r1), p0 = step[0] + r0 + r1, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nbm = (p0 + n) / 4;  // blocks of the tile's last row
    if (nbm <= top) return;
    for (int i = threadIdx.x; i < n * QSA_H * QSA_D / 4; i += blockDim.x) sq[i] = ((const float4*)(q + (size_t)r1 * QSA_H * QSA_D))[i];
    __syncthreads();
    for (int b = blockIdx.x * 8 + w; b < nbm; b += gridDim.x * 8) {
        float4 k = *(const float4*)(pool + (size_t)b * QSA_D + 4 * lane);
        for (int j = 0; j < n; j++) {
            int nb = (p0 + j + 1) / 4;
            if (nb <= top || b >= nb) continue;
            float s = 0.0f;
            for (int h = 0; h < QSA_H; h++) {
                float4 qv = sq[(j * QSA_H + h) * (QSA_D / 4) + lane];
                s += fmaxf(warp_sum(qsa_dot4(qv, k)), 0.0f);
            }
            if (lane == 0) score[(size_t)(r1 + j) * nbs + b] = s / sqrtf((float)QSA_D);
        }
    }
}

// qsa_score for prefill chunks, with the same arithmetic: every score is bit-identical to qsa_score's. grid =
// (64, ceil(rows / R)), block = 256, R * QSA_H * QSA_D floats of dynamic shared memory (R a multiple of 32 / QSA_H).
// Two changes, neither touching the arithmetic of a score:
// - R rows a CTA instead of 8: each pooled key is read once for R rows.
// - The lane partials (qsa_dot4, the same lane -> dims mapping) of 32 / QSA_H rows x QSA_H heads are summed by one
//   warp_sum_scatter: 31 shuffles for 32 sums instead of 5 each. It pairs lanes by the same xor offsets in the same
//   order (16, 8, .., 1) as warp_sum, and a float add is commutative, so each sum is warp_sum's to the bit. The relu,
//   the head sum (heads 0 .. QSA_H - 1 in order, from 0.0f) and the final division are qsa_score's.
extern "C" __global__ void __launch_bounds__(256) qsa_score_s(const float* q, const float* pool, float* score, const int* step, int r0,
                                                              int rows, int nbs, int top, int R) {
    constexpr int G = 32 / QSA_H;  // rows a scatter
    extern __shared__ float4 sqs[];
    int r1 = blockIdx.y * R, n = min(R, rows - r1), p0 = step[0] + r0 + r1, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nbm = (p0 + n) / 4;  // blocks of the tile's last row
    if (nbm <= top) return;
    for (int i = threadIdx.x; i < n * QSA_H * QSA_D / 4; i += blockDim.x) sqs[i] = ((const float4*)(q + (size_t)r1 * QSA_H * QSA_D))[i];
    __syncthreads();
    int jo = lane / QSA_H, h0 = lane & ~(QSA_H - 1);  // the sum lane `lane` ends with: row g + jo, head lane - h0
    for (int b = blockIdx.x * 8 + w; b < nbm; b += gridDim.x * 8) {
        float4 k = *(const float4*)(pool + (size_t)b * QSA_D + 4 * lane);
        for (int g = 0; g < n; g += G) {
            // Row j scores blocks below nb_j = (p0 + j + 1) / 4 once nb_j > top (qsa_score's skips). nb_j grows with j,
            // so when the group's last row skips block b, every row does; the test is the same for the whole warp.
            int nl = (p0 + min(g + G, n)) / 4;
            if (nl <= top || b >= nl) continue;
            float p[32];
#pragma unroll
            for (int i = 0; i < 32; i++) {
                int j = g + i / QSA_H;
                p[i] = j < n ? qsa_dot4(sqs[(j * QSA_H + i % QSA_H) * (QSA_D / 4) + lane], k) : 0.0f;
            }
            float r = fmaxf(warp_sum_scatter<32>(p), 0.0f);
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < QSA_H; h++) s += __shfl_sync(0xffffffff, r, h0 + h);
            int j = g + jo, nb = (p0 + j + 1) / 4;
            if (lane == h0 && j < n && nb > top && b < nb) score[(size_t)(r1 + j) * nbs + b] = s / sqrtf((float)QSA_D);
        }
    }
}

// Exclusive prefix sum over the block (1024 threads); `tot` gets the total.
__device__ int block_scan(int v, int* tot) {
    __shared__ int ws[32];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, x = v;
    for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
    __syncthreads();
    if (lane == 31) ws[w] = x;
    __syncthreads();
    if (w == 0) {
        int s = ws[lane];
        for (int o = 1; o < 32; o <<= 1) { int y = __shfl_up_sync(0xffffffff, s, o); if (lane >= o) s += y; }
        ws[lane] = s;
    }
    __syncthreads();
    *tot = ws[31];
    return x - v + (w ? ws[w - 1] : 0);
}

// grid = rows, block = 1024: the top `top` blocks of row r by score (ties to the lower block), in block order.
// mw = 0: sel row r (sst ints) = [cell count, cells...] with the 4 cells of each block, then the tail, or count -1
// for a dense row. mw > 0: bit b of mask row r (mw words) set for each selected block and the tail block (all bits
// for a dense row); the caller's causal check hides the cells past the row's position.
// win > 0 (a sliding K/V window): only the complete blocks inside the row's last `win` positions compete, from block
// lo on; a row with at most `top` of them is dense, and the attention's own `win` bounds it.
extern "C" __global__ void __launch_bounds__(1024) qsa_select(const float* score, int* sel, unsigned* mask, const int* step,
                                                              int r0, int nbs, int top, int sst, int mw, int win) {
    int r = blockIdx.x, pos = step[0] + r0 + r, nb = (pos + 1) / 4, tid = threadIdx.x;
    int lo = win > 0 && pos + 1 > win ? (pos + 1 - win + 3) / 4 : 0;
    const unsigned* u = (const unsigned*)score + (size_t)r * nbs;  // scores are >= +0: their bits order as the values
    sel += (size_t)r * sst; mask += (size_t)r * mw;
    if (nb - lo <= top) {
        if (mw) for (int i = tid; i < mw; i += blockDim.x) mask[i] = ~0u;
        else if (tid == 0) sel[0] = -1;
        return;
    }
    // Radix select, 8 bits a pass from the top: thr = the top-th largest bits, kk = how many equal to thr to take.
    __shared__ int hist[256];
    __shared__ unsigned sthr;
    __shared__ int skk;
    unsigned thr = 0, hi = 0;
    int kk = top;
    for (int sh = 24; sh >= 0; sh -= 8) {
        for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int i = lo + tid; i < nb; i += blockDim.x) if ((u[i] & hi) == thr) atomicAdd(&hist[(u[i] >> sh) & 255], 1);
        __syncthreads();
        if (tid == 0) {
            int bin = 255;
            for (; bin > 0 && kk > hist[bin]; bin--) kk -= hist[bin];
            sthr = thr | (unsigned)bin << sh; skk = kk;
        }
        __syncthreads();
        thr = sthr; kk = skk; hi |= 255u << sh;
        __syncthreads();
    }
    if (mw) {
        for (int i = tid; i < mw; i += blockDim.x) mask[i] = 0;
        __syncthreads();
    }
    // Ordered compaction: thread tid walks blocks [tid * cs, ...) knowing the selections before its chunk.
    int cs = (nb - lo + blockDim.x - 1) / blockDim.x, i0 = min(nb, lo + tid * cs), i1 = min(nb, i0 + cs), gt = 0, eq = 0, tg, te;
    for (int i = i0; i < i1; i++) { gt += u[i] > thr; eq += u[i] == thr; }
    gt = block_scan(gt, &tg);
    eq = block_scan(eq, &te);
    for (int i = i0; i < i1; i++) {
        bool take = u[i] > thr || (u[i] == thr && eq < kk);
        if (take) {
            int o = gt + min(eq, kk);
            if (mw) atomicOr(&mask[i >> 5], 1u << (i & 31));
            else for (int m = 0; m < 4; m++) sel[1 + 4 * o + m] = 4 * i + m;
        }
        gt += u[i] > thr; eq += u[i] == thr;
    }
    if (mw) { if (tid == 0) atomicOr(&mask[nb >> 5], 1u << (nb & 31)); }
    else {
        for (int p = 4 * nb + tid; p <= pos; p += blockDim.x) sel[1 + 4 * top + p - 4 * nb] = p;
        if (tid == 0) sel[0] = 4 * top + pos + 1 - 4 * nb;
    }
}

#if STRATA_HIP
// ---- qsa_select's cell lists for a decode or verify step, on every CU ----
// qsa_select is one block a row, so a step of 1 to 3 rows selects on 1 to 3 CUs and its time grows with the context.
// Here block (g, r) of a (G, rows) grid, G <= QSEL_G, owns slice g of row r's competing blocks [lo, nb). A block
// cannot wait for another one, so every round of the radix select that the slices must agree on is a launch:
// qsa_sel_hist with d = 0, 1, 2 (digits of 10, 11 and 11 bits from the top), qsa_sel_count, qsa_sel_write, all with
// the same grid and block = 1024. thr, kk and the cells are qsa_select's, whatever the digit widths.
// `scr`: QSEL_ROW ints a row.
// - [d * 2048 ..): the row's histogram of digit d. All zero between calls: qsa_sel_write clears them.
// - [QSEL_PUB + 2 * d ..): (thr, kk) once digit d is known.
// - [QSEL_CNT + 2 * g ..): how many of slice g's scores are above thr, and how many equal it.
constexpr int QSEL_G = 256, QSEL_PUB = 3 * 2048, QSEL_CNT = QSEL_PUB + 8, QSEL_ROW = QSEL_CNT + 2 * QSEL_G;

// The row of this block (blockIdx.y): its position, its competing blocks [lo, *nb) as qsa_select has them, and this
// block's slice [*i0, *i1) of them. False for a dense row.
__device__ __forceinline__ bool qsel_slice(const int* step, int r0, int top, int win, int* pos, int* nb, int* i0, int* i1) {
    *pos = step[0] + r0 + blockIdx.y; *nb = (*pos + 1) / 4;
    int lo = win > 0 && *pos + 1 > win ? (*pos + 1 - win + 3) / 4 : 0, n = *nb - lo, sl = (n + gridDim.x - 1) / gridDim.x;
    *i0 = min(*nb, lo + blockIdx.x * sl); *i1 = min(*nb, *i0 + sl);
    return n > top;
}

// thr and *kk of the radix select once digit d is known, from the row's finished histogram of that digit: the highest
// bin whose count, with the bins above it, reaches kk (qsa_select's walk). Every block of the row computes the same
// values; block 0 leaves them in `row` for the next launch, which starts from them.
__device__ unsigned qsel_digit(int* row, int d, int top, int* kk) {
    __shared__ int sbin, skk;
    unsigned thr = d ? (unsigned)row[QSEL_PUB + 2 * d - 2] : 0u;
    int k = d ? row[QSEL_PUB + 2 * d - 1] : top;
    const int* h = row + d * 2048;
    int b = 2047 - 2 * threadIdx.x, tot, e = block_scan(h[b] + h[b - 1], &tot);  // 2 bins a thread, from the top
    if (e < k && e + h[b] + h[b - 1] >= k) {  // true for one thread
        bool first = e + h[b] >= k;
        sbin = first ? b : b - 1; skk = k - (first ? e : e + h[b]);
    }
    __syncthreads();
    thr |= (unsigned)sbin << (22 - 11 * d); *kk = skk;
    if (blockIdx.x == 0 && threadIdx.x == 0) { row[QSEL_PUB + 2 * d] = thr; row[QSEL_PUB + 2 * d + 1] = skk; }
    return thr;
}

// Adds this slice's histogram of digit d, over the scores that match the digits above it, to the row's.
extern "C" __global__ void __launch_bounds__(1024) qsa_sel_hist(const float* score, int* scr, const int* step, int r0, int nbs, int top,
                                                                int win, int d) {
    __shared__ int hist[2048];
    int pos, nb, i0, i1, kk, tid = threadIdx.x, sh = 22 - 11 * d;
    if (!qsel_slice(step, r0, top, win, &pos, &nb, &i0, &i1)) return;
    const unsigned* u = (const unsigned*)score + (size_t)blockIdx.y * nbs;
    int* row = scr + blockIdx.y * QSEL_ROW;
    unsigned thr = d ? qsel_digit(row, d - 1, top, &kk) : 0u, hi = d ? ~0u << (sh + 11) : 0u;
    for (int b = tid; b < 2048; b += blockDim.x) hist[b] = 0;
    __syncthreads();
    for (int i = i0 + tid; i < i1; i += blockDim.x) if ((u[i] & hi) == thr) atomicAdd(&hist[(u[i] >> sh) & 2047], 1);
    __syncthreads();
    for (int b = tid; b < 2048; b += blockDim.x) if (hist[b]) atomicAdd(&row[d * 2048 + b], hist[b]);
}

// Counts this slice's scores above and equal to the final thr.
extern "C" __global__ void __launch_bounds__(1024) qsa_sel_count(const float* score, int* scr, const int* step, int r0, int nbs, int top,
                                                                 int win) {
    int pos, nb, i0, i1, kk, gt = 0, eq = 0, tg, te;
    if (!qsel_slice(step, r0, top, win, &pos, &nb, &i0, &i1)) return;
    const unsigned* u = (const unsigned*)score + (size_t)blockIdx.y * nbs;
    int* row = scr + blockIdx.y * QSEL_ROW;
    unsigned thr = qsel_digit(row, 2, top, &kk);
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) { gt += u[i] > thr; eq += u[i] == thr; }
    block_scan(gt, &tg);
    block_scan(eq, &te);
    if (threadIdx.x == 0) { row[QSEL_CNT + 2 * blockIdx.x] = tg; row[QSEL_CNT + 2 * blockIdx.x + 1] = te; }
}

// Writes this slice's selected cells where qsa_select puts them (its mw = 0 output; block 0 adds the tail and the
// count), and clears the row's histograms for the next call.
extern "C" __global__ void __launch_bounds__(1024) qsa_sel_write(const float* score, int* sel, int* scr, const int* step, int r0, int nbs,
                                                                 int top, int sst, int win) {
    int pos, nb, s0, s1, tid = threadIdx.x, g = blockIdx.x, bg, be, tg, te;
    sel += (size_t)blockIdx.y * sst;
    if (!qsel_slice(step, r0, top, win, &pos, &nb, &s0, &s1)) {
        if (g == 0 && tid == 0) sel[0] = -1;
        return;
    }
    const unsigned* u = (const unsigned*)score + (size_t)blockIdx.y * nbs;
    int* row = scr + blockIdx.y * QSEL_ROW;
    unsigned thr = (unsigned)row[QSEL_PUB + 4];
    int kk = row[QSEL_PUB + 5];
    // The selections of the slices before this one, then qsa_select's ordered compaction inside the slice.
    block_scan(tid < g ? row[QSEL_CNT + 2 * tid] : 0, &bg);
    block_scan(tid < g ? row[QSEL_CNT + 2 * tid + 1] : 0, &be);
    int cs = (s1 - s0 + blockDim.x - 1) / blockDim.x, i0 = min(s1, s0 + tid * cs), i1 = min(s1, i0 + cs), gt = 0, eq = 0;
    for (int i = i0; i < i1; i++) { gt += u[i] > thr; eq += u[i] == thr; }
    gt = bg + block_scan(gt, &tg);
    eq = be + block_scan(eq, &te);
    for (int i = i0; i < i1; i++) {
        if (u[i] > thr || (u[i] == thr && eq < kk)) {
            int o = gt + min(eq, kk);
            for (int m = 0; m < 4; m++) sel[1 + 4 * o + m] = 4 * i + m;
        }
        gt += u[i] > thr; eq += u[i] == thr;
    }
    if (g) return;
    for (int p = 4 * nb + tid; p <= pos; p += blockDim.x) sel[1 + 4 * top + p - 4 * nb] = p;
    if (tid == 0) sel[0] = 4 * top + pos + 1 - 4 * nb;
    for (int i = tid; i < QSEL_PUB; i += blockDim.x) row[i] = 0;
}
#endif

// ---- The vision encoder on f16 inputs, for thousands of patches (`gemm_x16`, `vit_v_tiles`, `vit_attn_x16` of the backend) ----

// For row = block of n values (at most 4096): x += y, then out = x / sqrt(mean(x^2) + eps) * w as f16. 256 threads keep the sums.
extern "C" __global__ void add_norm_f16(float* x, const float* y, const float* w, u16* out, int n, float eps) {
    const size_t at = (size_t)blockIdx.x * n;
    float v[16], s = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const int i = threadIdx.x + 256 * j;
        v[j] = 0.0f;
        if (i < n) { v[j] = x[at + i] + y[at + i]; x[at + i] = v[j]; s += v[j] * v[j]; }
    }
    const float inv = 1.0f / sqrtf(block_sum(s) / (float)n + eps);
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const int i = threadIdx.x + 256 * j;
        if (i < n) out[at + i] = f2h(v[j] * inv * w[i]);
    }
}

// V of vit_attn_x16: rows of [nh][128] floats, vs apart, as f16 in tiles of 64 keys, a tile transposed: out [n / 64][nh][128][64]
// (keys past n are 0). Block (x, y): 8 dims of the tile x / 16 of head y.
extern "C" __global__ void vit_v_tiles(const float* v, int vs, u32* out, int n, int nh) {
    const int i = threadIdx.x, tile = blockIdx.x / 16, h = blockIdx.y, d = 8 * (blockIdx.x % 16) + i / 32, k = 2 * (i % 32), a = tile * 64 + k;
    const float* p = v + (size_t)a * vs + h * 128 + d;
    out[((size_t)(tile * nh + h) * 128 + d) * 32 + k / 2] = h2pack(a < n ? p[0] : 0.0f, a + 1 < n ? p[vs] : 0.0f);
}

#if STRATA_HIP && GEMM_WMMA
// The dense GEMM of an f16 matrix on rows of x that are f16 too: y[m] = W x[m] for m < nd, f32 sums, rows of x `xs`
// halves apart, of y `ys` floats; cols a multiple of 64. Block: 256 positions x 256 matrix rows, wave w 64 x 64 of it, K steps of 32
// through shared memory, the next one loaded into registers while the products of this one run.
extern "C" __global__ void __launch_bounds__(512) gemm_x16(const u16* wd, const u16* x, float* y, int nd, int xs, int ys, int rows, int cols, float sc) {
    constexpr int BM = 256, BN = 256, KS = 32, P = KS + 8;
    __shared__ __align__(16) u16 xa[BM * P], wb[BN * P];
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, l16 = l & 15, w0 = STRATA_WMMA_K0(l);
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM, cnt = min(BM, nd - m0), nr = min(BN, rows - n0);
    // Thread (r, h) stages values 16 h .. 16 h + 15 of a step in row r of x and of W.
    const int r = tid >> 1, h = 16 * (tid & 1), bm = (w >> 2) * 64, bn = (w & 3) * 64;
    const u16* xr = x + (size_t)(m0 + min(r, cnt - 1)) * xs + h;
    const u16* wr = wd + (size_t)(n0 + min(r, nr - 1)) * cols + h;
    strata_hip::strata_f8 c[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 8; e++) c[i][j][e] = 0.0f;
    uint4 xv[2], wv[2];
    auto load = [&](int k) {
#pragma unroll
        for (int i = 0; i < 2; i++) { xv[i] = *(const uint4*)(xr + k + 8 * i); wv[i] = *(const uint4*)(wr + k + 8 * i); }
    };
    load(0);
    for (int k = 0; k < cols; k += KS) {
#pragma unroll
        for (int i = 0; i < 2; i++) {
            *(uint4*)(xa + r * P + h + 8 * i) = r < cnt ? xv[i] : make_uint4(0, 0, 0, 0);
            *(uint4*)(wb + r * P + h + 8 * i) = r < nr ? wv[i] : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        if (k + KS < cols) load(k + KS);
        if (bm < cnt && bn < nr)
#pragma unroll
            for (int kk = 0; kk < KS; kk += 16) {
                strata_hip::strata_hk b[4];
#pragma unroll
                for (int j = 0; j < 4; j++) b[j] = strata_hip::strata_ld_wmma(wb + (bn + 16 * j + l16) * P + kk + w0);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const strata_hip::strata_hk a = strata_hip::strata_ld_wmma(xa + (bm + 16 * i + l16) * P + kk + w0);
#pragma unroll
                    for (int j = 0; j < 4; j++) c[i][j] = strata_hip::strata_wmma(a, b[j], c[i][j]);
                }
            }
        __syncthreads();
    }
    // A 16 x 16 sum goes through the wave's part of the (now free) staging, then 4 adjacent floats of a row at once.
    float* f = (float*)xa + w * 256;
    const int rr = l >> 1, cc = 8 * (l & 1);
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
            for (int e = 0; e < 8; e++) f[STRATA_WMMA_ROW(l, e) * 16 + l16] = c[i][j][e] * sc;
            __syncwarp();
            const float4 v0 = *(const float4*)(f + rr * 16 + cc), v1 = *(const float4*)(f + rr * 16 + cc + 4);
            __syncwarp();
            const int m = bm + 16 * i + rr, nn = bn + 16 * j + cc;
            if (m < cnt && nn < nr) {
                float4* o = (float4*)(y + (size_t)(m0 + m) * ys + n0 + nn);
                o[0] = v0; o[1] = v1;
            }
        }
}

// Attention of a vision encoder, heads of 128: every query row sees all n keys, no mask; q and k are f16 [n][nh][128], v the
// tiles of vit_v_tiles, out [n][nh][128], f32 or f16 (`half`). Block (x, h): queries 256 x .. + 255 of head h, 16 a wave, the keys 64 at a time
// through shared memory with an online softmax in base 2 (`scale` includes log2(e)). The products are transposed, S^T = K Q^T and
// O^T = V^T P^T: a lane's results are a column, so it has one query throughout and the softmax stays in registers.
extern "C" __global__ void __launch_bounds__(512) vit_attn_x16(const u16* q, const u16* k, const u16* v, float* out, int n, int nh, float scale, int half) {
    constexpr int HD = 128, BK = 64, KP = HD + 8, VP = BK + 8, D = HD / 16, T = BK / 16;
    // K, then V.
    constexpr int VS = BK * KP;
    __shared__ __align__(16) u16 ks[VS + HD * VP];
    const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, l16 = l & 15, w0 = STRATA_WMMA_K0(l), h = blockIdx.y;
    const int me = blockIdx.x * 256 + 16 * w + l16;
    const size_t ld = (size_t)nh * HD, hb = (size_t)h * HD;
    strata_hip::strata_hk qt[D];
    strata_hip::strata_f8 o[D];
#pragma unroll
    for (int d = 0; d < D; d++) {
        qt[d] = strata_hip::strata_ld_wmma(q + min(me, n - 1) * ld + hb + 16 * d + w0);
#pragma unroll
        for (int e = 0; e < 8; e++) o[d][e] = 0.0f;
    }
    const float ninf = __int_as_float(0xff800000);
    float m = ninf, sum = 0.0f;
    // Staging: a thread has 32 values of row sr of 128: 64 keys, then 64 pairs of dims of V.
    const int sr = tid >> 2, sc = tid & 3;
    uint4 nx0, nx1, nx2, nx3;
    auto load = [&](int b) {
        const size_t a = sr < BK ? min(b + sr, n - 1) * ld + hb : ((size_t)(b / BK * nh + h) * HD + 2 * (sr - BK)) * BK;
        const uint4* p = (const uint4*)((sr < BK ? k : v) + a + 32 * sc);
        nx0 = p[0]; nx1 = p[1]; nx2 = p[2]; nx3 = p[3];
    };
    // Where the four go: a row of K, or of V keys 8 (c % 8) .. of dim 2 (sr - BK) + c / 8 for c = 4 sc ..
    const int to = sr < BK ? sr * KP + 32 * sc : VS + (2 * (sr - BK) + sc / 2) * VP + 32 * (sc & 1);
    load(0);
    for (int b = 0; b < n; b += BK) {
        *(uint4*)(ks + to) = nx0; *(uint4*)(ks + to + 8) = nx1; *(uint4*)(ks + to + 16) = nx2; *(uint4*)(ks + to + 24) = nx3;
        __syncthreads();
        if (b + BK < n) load(b + BK);
        const bool part = b + BK > n;  // keys past the end in this tile
        strata_hip::strata_f8 s[T];
        float mx = m;
#pragma unroll
        for (int t = 0; t < T; t++) {
            strata_hip::strata_f8 st;
#pragma unroll
            for (int e = 0; e < 8; e++) st[e] = 0.0f;
#pragma unroll
            for (int d = 0; d < D; d++) st = strata_hip::strata_wmma(strata_hip::strata_ld_wmma(ks + (16 * t + l16) * KP + 16 * d + w0), qt[d], st);
            if (part)
#pragma unroll
                for (int e = 0; e < 8; e++) if (b + 16 * t + STRATA_WMMA_ROW(l, e) >= n) st[e] = ninf;
#pragma unroll
            for (int e = 0; e < 8; e++) mx = fmaxf(mx, st[e]);
            s[t] = st;
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
        // Key b is in every tile, so mx is finite; a is 0 on the first tile (m = -inf).
        const float a = __builtin_amdgcn_exp2f((m - mx) * scale), top = -mx * scale;
        m = mx;
        sum *= a;
#pragma unroll
        for (int d = 0; d < D; d++)
#pragma unroll
            for (int e = 0; e < 8; e++) o[d][e] *= a;
#pragma unroll
        for (int t = 0; t < T; t++) {
            strata_hip::strata_hk pt;
#pragma unroll
            for (int e = 0; e < 8; e++) {
                const float pe = __builtin_amdgcn_exp2f(fmaf(s[t][e], scale, top));
                sum += pe;
#if STRATA_WMMA_K == 8
                pt[e] = (_Float16)pe;
#else
                // gfx11 takes the 16 keys from every lane and has them in two.
                pt[STRATA_WMMA_ROW(l, e)] = (_Float16)pe;
                pt[STRATA_WMMA_ROW(l ^ 16, e)] = (_Float16)__shfl_xor_sync(0xffffffff, pe, 16);
#endif
            }
#pragma unroll
            for (int d = 0; d < D; d++) o[d] = strata_hip::strata_wmma(strata_hip::strata_ld_wmma(ks + VS + (16 * d + l16) * VP + 16 * t + w0), pt, o[d]);
        }
        __syncthreads();
    }
    sum += __shfl_xor_sync(0xffffffff, sum, 16);
    if (me >= n) return;
    const float inv = 1.0f / sum;
    if (half) {
#pragma unroll
        for (int d = 0; d < D; d++) {
            u16* at = (u16*)out + me * ld + hb + 16 * d;
#if STRATA_WMMA_K == 8
            union { strata_hip::strata_hk h; uint4 u; } r;
#pragma unroll
            for (int e = 0; e < 8; e++) r.h[e] = (_Float16)(o[d][e] * inv);
            *(uint4*)(at + 8 * (l >> 4)) = r.u;
#else
#pragma unroll
            for (int e = 0; e < 8; e++) ((_Float16*)at)[STRATA_WMMA_ROW(l, e)] = (_Float16)(o[d][e] * inv);
#endif
        }
        return;
    }
#pragma unroll
    for (int d = 0; d < D; d++)
#pragma unroll
        for (int e = 0; e < 8; e++) out[me * ld + hb + 16 * d + STRATA_WMMA_ROW(l, e)] = o[d][e] * inv;
}
#endif

#if !STRATA_HIP && __CUDA_ARCH__ >= 800
// `gemm_x16` as above on the tensor cores. Block: 128 positions x 128 matrix rows, warp w 32 x 64 of it, K steps of 64.
extern "C" __global__ void __launch_bounds__(256) gemm_x16(const u16* wd, const u16* x, float* y, int nd, int xs, int ys, int rows, int cols, float sc) {
    constexpr int B = 128, KS = 64, P = KS + 8, Q = B * KS / 8 / 256;
    __shared__ __align__(16) u16 xa[B * P], wb[B * P];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int lr = (lane & 7) + ((lane >> 3) & 1) * 8, lc = (lane >> 4) * 8, br = (lane & 7) + (lane >> 4) * 8, bc = ((lane >> 3) & 1) * 8;
    const int n0 = blockIdx.x * B, m0 = blockIdx.y * B, cnt = min(B, nd - m0), nr = min(B, rows - n0), bm = (w >> 1) * 32, bn = (w & 1) * 64;
    float c[2][8][4] = {};
    uint4 xv[Q], wv[Q];
    // Thread tid stages 8 values each at (row, column) of tid, tid + 256 .. counted along the rows of 64.
    auto load = [&](int k) {
#pragma unroll
        for (int q = 0; q < Q; q++) {
            const int i = tid + 256 * q, r = i / (KS / 8), h = i % (KS / 8) * 8;
            xv[q] = r < cnt ? *(const uint4*)(x + (size_t)(m0 + r) * xs + k + h) : make_uint4(0, 0, 0, 0);
            wv[q] = r < nr ? *(const uint4*)(wd + (size_t)(n0 + r) * cols + k + h) : make_uint4(0, 0, 0, 0);
        }
    };
    load(0);
    for (int k = 0; k < cols; k += KS) {
#pragma unroll
        for (int q = 0; q < Q; q++) {
            const int i = tid + 256 * q, r = i / (KS / 8), h = i % (KS / 8) * 8;
            *(uint4*)(xa + r * P + h) = xv[q];
            *(uint4*)(wb + r * P + h) = wv[q];
        }
        __syncthreads();
        if (k + KS < cols) load(k + KS);
        if (bm < cnt && bn < nr)
#pragma unroll
            for (int kk = 0; kk < KS; kk += 16) {
                u32 a[2][4];
#pragma unroll
                for (int i = 0; i < 2; i++) ldsm4<P, true>(a[i], xa + (bm + 16 * i + lr) * P + kk + lc);
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    u32 b[4];
                    ldsm4<P, false>(b, wb + (bn + 8 * j + br) * P + kk + bc);
#pragma unroll
                    for (int i = 0; i < 2; i++) {
                        mma16816(c[i][j], a[i][0], a[i][1], a[i][2], a[i][3], b[0], b[1]);
                        mma16816(c[i][j + 1], a[i][0], a[i][1], a[i][2], a[i][3], b[2], b[3]);
                    }
                }
            }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int m = bm + 16 * i + g + 8 * (e >> 1), n = bn + 8 * j + 2 * t4 + (e & 1);
                if (m < cnt && n < nr) y[(size_t)(m0 + m) * ys + n0 + n] = c[i][j][e] * sc;
            }
}

// `vit_attn_x16` as above on the tensor cores. Block (x, h): queries 128 x .. + 127 of head h, 16 a warp; the products are not
// transposed (S = Q K^T, O = P V), a lane has queries g and g + 8 as in vit_attn_tc_t.
extern "C" __global__ void __launch_bounds__(256) vit_attn_x16(const u16* q, const u16* k, const u16* v, float* out, int n, int nh, float scale, int half) {
    constexpr int HD = 128, BQ = 128, BK = 64, KP = HD + 8, VP = BK + 8, VS = BK * KP;
    __shared__ __align__(16) u16 sm[VS + HD * VP];  // K rows, then V rows (one a dim); at the start the queries
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3, h = blockIdx.y, q0 = blockIdx.x * BQ;
    const int lr = (lane & 7) + ((lane >> 3) & 1) * 8, lc = (lane >> 4) * 8, br = (lane & 7) + (lane >> 4) * 8, bc = ((lane >> 3) & 1) * 8;
    const size_t ld = (size_t)nh * HD, hb = (size_t)h * HD;
    const uint4 zero = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int i = tid + 256 * j, r = i / 16, c = i % 16 * 8;
        *(uint4*)(sm + r * KP + c) = q0 + r < n ? *(const uint4*)(q + (q0 + r) * ld + hb + c) : zero;
    }
    __syncthreads();
    u32 a[HD / 16][4];
#pragma unroll
    for (int d = 0; d < HD / 16; d++) ldsm4<KP, true>(a[d], sm + (w * 16 + lr) * KP + d * 16 + lc);
    float o[HD / 8][4] = {}, m[2] = {__int_as_float(0xff800000), __int_as_float(0xff800000)}, l[2] = {0.f, 0.f};
    uint4 kn[4], vn[4];
    auto load = [&](int b) {
        const u16* vt = v + ((size_t)(b / BK) * nh + h) * HD * BK;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = tid + 256 * j;
            kn[j] = b + i / 16 < n ? *(const uint4*)(k + (b + i / 16) * ld + hb + i % 16 * 8) : zero;
            vn[j] = ((const uint4*)vt)[i];
        }
    };
    load(0);
    for (int b0 = 0; b0 < n; b0 += BK) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int i = tid + 256 * j;
            *(uint4*)(sm + i / 16 * KP + i % 16 * 8) = kn[j];
            *(uint4*)(sm + VS + i / 8 * VP + i % 8 * 8) = vn[j];
        }
        __syncthreads();
        if (b0 + BK < n) load(b0 + BK);
        float s[BK / 8][4] = {};
#pragma unroll
        for (int d = 0; d < HD / 16; d++)
#pragma unroll
            for (int nt = 0; nt < BK / 8; nt += 2) {
                u32 b[4];
                ldsm4<KP, false>(b, sm + (nt * 8 + br) * KP + d * 16 + bc);
                mma16816(s[nt], a[d][0], a[d][1], a[d][2], a[d][3], b[0], b[1]);
                mma16816(s[nt + 1], a[d][0], a[d][1], a[d][2], a[d][3], b[2], b[3]);
            }
        float mx[2] = {m[0], m[1]}, c[2];
        const bool part = b0 + BK > n;  // keys past the end in this tile
#pragma unroll
        for (int nt = 0; nt < BK / 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                if (part && b0 + nt * 8 + 2 * t4 + (e & 1) >= n) s[nt][e] = __int_as_float(0xff800000);
                mx[e >> 1] = fmaxf(mx[e >> 1], s[nt][e]);
            }
#pragma unroll
        for (int r = 0; r < 2; r++) {
            // Key b0 is in every tile, so mx is finite; c is 0 on the first tile (m = -inf).
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 2));
            c[r] = exp2f((m[r] - mx[r]) * scale);
            m[r] = mx[r];
            l[r] *= c[r];
        }
#pragma unroll
        for (int nt = 0; nt < BK / 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) { s[nt][e] = exp2f((s[nt][e] - mx[e >> 1]) * scale); l[e >> 1] += s[nt][e]; }
#pragma unroll
        for (int d = 0; d < HD / 8; d++) { o[d][0] *= c[0]; o[d][1] *= c[0]; o[d][2] *= c[1]; o[d][3] *= c[1]; }
#pragma unroll
        for (int kb = 0; kb < BK / 16; kb++) {
            const u32 a0 = h2pack(s[2 * kb][0], s[2 * kb][1]), a1 = h2pack(s[2 * kb][2], s[2 * kb][3]);
            const u32 a2 = h2pack(s[2 * kb + 1][0], s[2 * kb + 1][1]), a3 = h2pack(s[2 * kb + 1][2], s[2 * kb + 1][3]);
#pragma unroll
            for (int d = 0; d < HD / 8; d += 2) {
                u32 b[4];
                ldsm4<VP, false>(b, sm + VS + (d * 8 + br) * VP + kb * 16 + bc);
                mma16816(o[d], a0, a1, a2, a3, b[0], b[1]);
                mma16816(o[d + 1], a0, a1, a2, a3, b[2], b[3]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; r++) {
        l[r] += __shfl_xor_sync(0xffffffff, l[r], 1);
        l[r] += __shfl_xor_sync(0xffffffff, l[r], 2);
        const int t = q0 + w * 16 + g + 8 * r;
        if (t >= n) continue;
        const float inv = 1.0f / l[r];
#pragma unroll
        for (int d = 0; d < HD / 8; d++) {
            const size_t at = t * ld + hb + d * 8 + 2 * t4;
            const float x0 = o[d][2 * r] * inv, x1 = o[d][2 * r + 1] * inv;
            if (half) *(u32*)((u16*)out + at) = h2pack(x0, x1); else { out[at] = x0; out[at + 1] = x1; }
        }
    }
}
#endif

// ---- CPU decode attention over a host-RAM KV cache (src/host_attn.rs), through a mapped mailbox ----
// ha_post copies the queries and positions into mapped memory, then raises the request (word 0) with a fresh
// sequence number and the layer's context address (words 4-5). The CPU worker spins on it, computes, writes the
// partials and raises done (word 16). ha_wait holds the stream until then, so the next launch reads the partials.
extern "C" __global__ void ha_post(const float* q, const int* step, float* mq, int* ms, int nq, int ns,
                                   unsigned int* mb, unsigned int* seq, unsigned long long ctx) {
    for (int i = threadIdx.x; i < nq; i += blockDim.x) mq[i] = q[i];
    for (int i = threadIdx.x; i < ns; i += blockDim.x) ms[i] = step[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int s = seq[0] + 1;
        seq[0] = s;
        *(volatile unsigned long long*)(mb + 4) = ctx;
        __threadfence_system();
        *(volatile unsigned int*)mb = s;
    }
}
extern "C" __global__ void ha_wait(const unsigned int* mb, const unsigned int* seq) {
    unsigned int s = seq[0], spins = 0;
    while (((volatile const unsigned int*)mb)[16] != s) {
        strata_nanosleep(64);
        if (++spins == (1u << 28)) __trap();  // tens of seconds: the CPU worker is gone
    }
    __threadfence_system();
}

#if STRATA_HIP
// ---- NemoChonk: the HIP port of the Vulkan shaders src/vulkan/shaders/nemo_*.comp and relu_sqr.comp ----
// Same inputs and math as the shaders: warp_sum/warp_max are the shader's subgroupShuffleXor sums, block_sum/block_max
// the workgroup reductions, nemo_r16 the f16 round of nemo_kv.comp. CUDA shares the stream and attention kernels.

// x = relu(lim * tanh(x / lim))^2 (lim <= 0: no clamp).
extern "C" __global__ void relu_sqr(float* x, int n, float lim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    if (lim > 0.0f) v = lim * tanhf(v / lim);
    v = fmaxf(v, 0.0f);
    x[i] = v * v;
}

#endif

// NemoChonk block input, one token (or token blockIdx.y of a chunk): o = rms_norm(w[0] x[0] + w[1] x[1] + w[2] x[2]) * norm, over the three streams
// x[s * n ..]. One workgroup, 256 threads.
extern "C" __global__ void nemo_read(const float* x, const float* w, const float* norm, float* o, int n, float eps) {
    x += (size_t)blockIdx.y * 3 * n; o += (size_t)blockIdx.y * n;  // token blockIdx.y of a chunk (grid y is 1 for one token)
    float w0 = w[0], w1 = w[1], w2 = w[2];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) { float v = w0 * x[i] + w1 * x[n + i] + w2 * x[2 * n + i]; s += v * v; }
    float inv = 1.0f / sqrtf(block_sum(s) / (float)n + eps);
    for (int i = threadIdx.x; i < n; i += 256) { float v = w0 * x[i] + w1 * x[n + i] + w2 * x[2 * n + i]; o[i] = v * inv * norm[i]; }
}

// NemoChonk block output, one token: x'[o] = sum_i mix[o * 3 + i] x[i] + wr[o] u, per element, on the three streams in place.
extern "C" __global__ void nemo_write(float* x, const float* mix, const float* wr, const float* u, int n) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    x += (size_t)blockIdx.y * 3 * n; u += (size_t)blockIdx.y * n;  // token blockIdx.y of a chunk
    float old0 = x[e], old1 = x[n + e], old2 = x[2 * n + e], uu = u[e];
    for (int o = 0; o < 3; o++) {
        float m = mix[o * 3] * old0 + mix[o * 3 + 1] * old1 + mix[o * 3 + 2] * old2;
        x[o * n + e] = m + wr[o] * uu;
    }
}

// x rounded to the nearest f16 value, ties to even (the shader's r16).
__device__ __forceinline__ float nemo_r16(float x) {
    unsigned u = __float_as_uint(x), sign = u & 0x80000000u, a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return x;
    if (a >= 0x477ff000u) return __uint_as_float(sign | 0x7f800000u);
    if (a < 0x38800000u) return rintf(x * 16777216.0f) * 5.9604645e-8f;
    return __uint_as_float(sign | ((a + 0x0fffu + ((a >> 13) & 1u)) & 0xffffe000u));
}

// NemoChonk attention layer, one token: row `pos` of the K, V and indexer-key caches. K and V are rounded to f16 and
// stored as f32; the indexer key goes through a layer norm with weight and bias first, then the same rounding.
extern "C" __global__ void nemo_kv(const float* k, const float* v, const float* ik, const float* nw, const float* nb,
                                   float* kc, float* vc, float* ic, int pos, int hd, int id, float eps) {
    int t = threadIdx.x;
    for (int i = t; i < hd; i += 256) { kc[(size_t)pos * hd + i] = nemo_r16(k[i]); vc[(size_t)pos * hd + i] = nemo_r16(v[i]); }
    float x = t < id ? ik[t] : 0.0f;
    float mean = block_sum(x) / (float)id;
    float d = t < id ? x - mean : 0.0f;
    float inv = 1.0f / sqrtf(block_sum(d * d) / (float)id + eps);
    if (t < id) ic[(size_t)pos * id + t] = nemo_r16(d * inv * nw[t] + nb[t]);
}

#if STRATA_HIP
// NemoChonk attention layer, `nt` tokens: block t puts token t's K, V and indexer-key rows into the caches the attention
// past 2048 keys reads, rounded as `nemo_kv` rounds them: K and V as halves (`kc`, `vc`, row t), the indexer key
// layer-normed with weight and bias and kept as f32 (`ic`). With `hk` set the same values go there as f32 as well (rows
// of hd, hd and id floats at `hk`, `hv`, `hi`), for the host's copy of the cache. The token's `ih` indexer weights `wi`
// are multiplied by `ws` into `wo`. The shader's work with the host's arithmetic (`layer_norm` in forward.rs): the sums in
// order, one operation a statement so that none fuses, and f32 division and square root, which hiprtc rounds correctly.
extern "C" __global__ void nemo_kv_rows(const float* k, const float* v, const float* ik, const float* nw, const float* nb,
                                        u16* kc, u16* vc, float* ic, const float* wi, float* wo, float* hk, float* hv, float* hi,
                                        int hd, int id, int ih, float eps, float ws) {
    __shared__ float row[256];
    __shared__ float stat[2];
    const int l = threadIdx.x;
    const size_t t = blockIdx.x;
    for (int i = l; i < hd; i += 256) {
        size_t a = t * hd + i;
        float x = nemo_r16(k[a]), y = nemo_r16(v[a]);
        kc[a] = f2h(x); vc[a] = f2h(y);
        if (hk) { hk[a] = x; hv[a] = y; }
    }
    if (l < id) row[l] = ik[t * id + l];
    __syncthreads();
    if (l == 0) {
        float s = 0.0f, var = 0.0f;
        for (int i = 0; i < id; i++) s += row[i];
        float mean = s / (float)id;
        for (int i = 0; i < id; i++) { float d = row[i] - mean; float d2 = d * d; var += d2; }
        var = var / (float)id;
        var = var + eps;
        var = sqrtf(var);
        stat[0] = mean; stat[1] = 1.0f / var;
    }
    __syncthreads();
    if (l < id) {
        float y = row[l] - stat[0];
        y = y * stat[1];
        y = y * nw[l];
        y = y + nb[l];
        y = nemo_r16(y);
        ic[t * id + l] = y;
        if (hk) hi[t * id + l] = y;
    }
    if (l < ih) wo[t * ih + l] = wi[t * ih + l] * ws;
}

// The indexer's scores of a few queries (decode): out[t][j] = sum_h max(q[t][h] . k[j], 0) w[t][h] for NemoChonk's 4
// heads of 128, as `idx_score` gives them but for the order of the sums. idx_score_dec.comp's layout, which is Basalt's
// decode scorer (idx_scores_decode_kernel, sdsa.cu): block (128 keys, query t), 8 lanes a key, so a key's row is read
// whole, 128 contiguous bytes a load of theirs, the heads' query parts in registers, the 8 partial dots added by
// shuffles. A group of 8 lanes takes 4 keys and issues all its loads before the products.
extern "C" __global__ void nemo_score_dec(const float* __restrict__ q, const float* __restrict__ w, const float* __restrict__ k, float* __restrict__ out, int nk) {
    const int tid = threadIdx.x, g = tid >> 3, sub = tid & 7, t = blockIdx.y, j0 = blockIdx.x * 128 + g;
    const float4* q4 = (const float4*)(q + (size_t)t * 512);
    const float4* k4 = (const float4*)k;
    float4 qr[16], kr[16];
#pragma unroll
    for (int i = 0; i < 16; i++) qr[i] = q4[(i >> 2) * 32 + 8 * (i & 3) + sub];
#pragma unroll
    for (int i = 0; i < 16; i++) kr[i] = k4[(size_t)min(j0 + 32 * (i >> 2), nk - 1) * 32 + 8 * (i & 3) + sub];
    const float* wt = w + 4 * t;
#pragma unroll
    for (int r = 0; r < 4; r++) {
        float s = 0.0f;  // +0 first, so a sum of zeros is +0 for either sign of the weights
#pragma unroll
        for (int h = 0; h < 4; h++) {
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                float4 a = qr[h * 4 + i], b = kr[r * 4 + i];
                d = fmaf(a.x, b.x, d); d = fmaf(a.y, b.y, d); d = fmaf(a.z, b.z, d); d = fmaf(a.w, b.w, d);
            }
            d += xor_lanes<1>(d); d += xor_lanes<2>(d); d += xor_lanes<4>(d);
            s = fmaf(fmaxf(d, 0.0f), wt[h], s);
        }
        int j = j0 + 32 * r;
        if (sub == 0 && j < nk) out[(size_t)t * nk + j] = s;
    }
}

// `attn_sel` for a few queries (decode) at NemoChonk's shape, 16 query heads of 256 on one K/V head, on the WMMA matrix
// cores (gfx11/12): block (query t, chunk c) takes the keys c * chunk .. + chunk - 1 of the query's list, so one query
// spreads over the card (Basalt's decode split, attend_kernel and merge_kernel of sdsa.cu; attn_sel_cm.comp with SPLIT
// in the Vulkan backend). It writes its unnormalized output, running max and sum to `part` as `attn_merge` reads them,
// [t][head][c][256 | max | sum]; a chunk past the list leaves 0, -inf and 0. 8 waves, 32 keys at a time, their K and V rows
// in shared memory. Q K^T: wave w takes the 16 keys of half w & 1 over the dims 64 (w >> 1) .. + 63 with its Q in
// registers, and the four partial scores of a key are added in a fixed order. Softmax: wave w keeps the max and sum of
// heads 2w and 2w + 1. P V: wave w takes the output dims 32w .. + 31. Q (scaled) and P are rounded to f16, the sums are f32.
extern "C" __global__ void __launch_bounds__(256) attn_sel_split_wmma(const float* q, const u16* kc, const u16* vc, const unsigned* idx, const int* cnt,
                                                                      float* part, int ns, float scale, int chunk) {
#if GEMM_WMMA
    constexpr int HD = 256, NH = 16, HS = HD + 8;
    __shared__ uint4 kst[32 * HS / 8], vst[32 * HS / 8];  // [32][HS] halves, a row padded by 8 against bank conflicts
    __shared__ float ss[4 * NH * 33];                     // partial scores [dim quarter][head][key]
    __shared__ uint4 pst[NH * 5];                         // P [head][40] in halves
    __shared__ float al[NH];                              // rescale of the step
    const float ninf = __int_as_float(0xff800000);
    const int t = blockIdx.x, c = blockIdx.y, nc = gridDim.y, tid = threadIdx.x, w = tid >> 5, l = tid & 31, l16 = l & 15;
    const int w0 = STRATA_WMMA_K0(l), kt = w & 1, dq = w >> 1;
    const int n = cnt[t], b0 = min(n, c * chunk), b1 = min(n, b0 + chunk);
    const unsigned* sel = idx + (size_t)t * ns;
    const u16 *ks = (const u16*)kst, *vs = (const u16*)vst;
    u16* ps = (u16*)pst;
    strata_hip::strata_hk qa[4];
    const float* qr = q + ((size_t)t * NH + l16) * HD + 64 * dq + w0;
#pragma unroll
    for (int s = 0; s < 4; s++)
#pragma unroll
        for (int e = 0; e < STRATA_WMMA_K; e++) qa[s][e] = (_Float16)(qr[16 * s + e] * scale);
    strata_hip::strata_f8 acc[2];
#pragma unroll
    for (int i = 0; i < 8; i++) { acc[0][i] = 0.0f; acc[1][i] = 0.0f; }
    float rm[2] = {ninf, ninf}, rl[2] = {0.0f, 0.0f};
    for (int j0 = b0; j0 < b1; j0 += 32) {
        uint4 kv[4], vv[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            // Past the list the rows repeat its last key: their weight is 0.
            size_t a = (size_t)sel[min(j0 + w + 8 * i, b1 - 1)] * (HD / 8) + l;
            kv[i] = ((const uint4*)kc)[a]; vv[i] = ((const uint4*)vc)[a];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; i++) { int a = (w + 8 * i) * (HS / 8) + l; kst[a] = kv[i]; vst[a] = vv[i]; }
        __syncthreads();
        {
            strata_hip::strata_f8 d;
#pragma unroll
            for (int i = 0; i < 8; i++) d[i] = 0.0f;
            const u16* kb = ks + (kt * 16 + l16) * HS + 64 * dq + w0;
#pragma unroll
            for (int s = 0; s < 4; s++) d = strata_hip::strata_wmma(qa[s], strata_hip::strata_ld_wmma(kb + 16 * s), d);
#pragma unroll
            for (int i = 0; i < 8; i++) ss[(dq * NH + STRATA_WMMA_ROW(l, i)) * 33 + kt * 16 + l16] = d[i];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int h = 2 * w + i;
            const bool ok = j0 + l < b1;
            float s = ok ? (ss[h * 33 + l] + ss[(NH + h) * 33 + l]) + (ss[(2 * NH + h) * 33 + l] + ss[(3 * NH + h) * 33 + l]) : ninf;
            float mn = fmaxf(rm[i], warp_max(s)), a = expf(rm[i] - mn), p = ok ? expf(s - mn) : 0.0f;
            rl[i] = fmaf(rl[i], a, warp_sum(p));
            rm[i] = mn;
            ps[h * 40 + l] = f2h(p);
            if (l == 0) al[h] = a;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) { float a = al[STRATA_WMMA_ROW(l, i)]; acc[0][i] *= a; acc[1][i] *= a; }
#pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 16) {
            strata_hip::strata_hk pa = strata_hip::strata_ld_wmma(ps + l16 * 40 + k0 + w0);
            const u16* vb = vs + (k0 + w0) * HS + 32 * w + l16;
#pragma unroll
            for (int m = 0; m < 2; m++) acc[m] = strata_hip::strata_wmma(pa, strata_hip::strata_ld_wmma_t(vb + 16 * m, HS), acc[m]);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        float* o = part + (((size_t)t * NH + STRATA_WMMA_ROW(l, i)) * nc + c) * (HD + 2) + 32 * w + l16;
        o[0] = acc[0][i]; o[16] = acc[1][i];
    }
    if (l < 2) {
        float* o = part + (((size_t)t * NH + 2 * w + l) * nc + c) * (HD + 2) + HD;
        o[0] = rm[l]; o[1] = rl[l];
    }
#endif
}

// `attn_sel` for a prompt chunk at the shape of `attn_sel_split_wmma`: block = query over its whole list, the same
// arithmetic, normalized and written in place (attn_sel_cm.comp without SPLIT in the Vulkan backend, after Basalt's prompt
// attention, sdsa_attend.cuh). A step's K and V rows are loaded one step ahead and their numbers two, so no step waits
// for its own; past the list they repeat its last key. A query without keys writes zeros.
extern "C" __global__ void __launch_bounds__(256) attn_sel_wmma(const float* q, const uint4* kc, const uint4* vc, const unsigned* idx, const int* cnt,
                                                                float* out, int ns, float scale) {
#if GEMM_WMMA
    constexpr int HD = 256, NH = 16, HS = HD + 8;
    __shared__ uint4 kst[32 * HS / 8], vst[32 * HS / 8];  // [32][HS] halves, a row padded by 8 against bank conflicts
    __shared__ float ss[4 * NH * 33];                     // partial scores [dim quarter][head][key]
    __shared__ uint4 pst[NH * 5];                         // P [head][40] in halves
    __shared__ float al[NH];                              // rescale of the step; at the end the heads' sums
    const float ninf = __int_as_float(0xff800000);
    const int t = blockIdx.x, tid = threadIdx.x, w = tid >> 5, l = tid & 31, l16 = l & 15;
    const int w0 = STRATA_WMMA_K0(l), kt = w & 1, dq = w >> 1, n = cnt[t];
    const unsigned* sel = idx + (size_t)t * ns;
    const u16 *ks = (const u16*)kst, *vs = (const u16*)vst;
    u16* ps = (u16*)pst;
    strata_hip::strata_hk qa[4];
    const float* qr = q + ((size_t)t * NH + l16) * HD + 64 * dq + w0;
#pragma unroll
    for (int s = 0; s < 4; s++)
#pragma unroll
        for (int e = 0; e < STRATA_WMMA_K; e++) qa[s][e] = (_Float16)(qr[16 * s + e] * scale);
    strata_hip::strata_f8 acc[2];
#pragma unroll
    for (int i = 0; i < 8; i++) { acc[0][i] = 0.0f; acc[1][i] = 0.0f; }
    float rm[2] = {ninf, ninf}, rl[2] = {0.0f, 0.0f};
    uint4 kv[4], vv[4];
    unsigned rn[4];
    // Row j0 + w + 8 i of the list, eight halves a lane.
    auto rows = [&](int j0) {
#pragma unroll
        for (int i = 0; i < 4; i++) rn[i] = sel[max(min(j0 + w + 8 * i, n - 1), 0)];
    };
    auto load = [&]() {
#pragma unroll
        for (int i = 0; i < 4; i++) { size_t a = (size_t)rn[i] * (HD / 8) + l; kv[i] = kc[a]; vv[i] = vc[a]; }
    };
    rows(0);
    if (n <= 0) {
        float* o = out + ((size_t)t * NH + 2 * w) * HD;
        for (int i = l; i < 2 * HD; i += 32) o[i] = 0.0f;
        return;
    }
    load();
    rows(32);
    for (int j0 = 0; j0 < n; j0 += 32) {
#pragma unroll
        for (int i = 0; i < 4; i++) { int a = (w + 8 * i) * (HS / 8) + l; kst[a] = kv[i]; vst[a] = vv[i]; }
        load();
        rows(j0 + 64);
        __syncthreads();
        {
            strata_hip::strata_f8 d;
#pragma unroll
            for (int i = 0; i < 8; i++) d[i] = 0.0f;
            const u16* kb = ks + (kt * 16 + l16) * HS + 64 * dq + w0;
#pragma unroll
            for (int s = 0; s < 4; s++) d = strata_hip::strata_wmma(qa[s], strata_hip::strata_ld_wmma(kb + 16 * s), d);
#pragma unroll
            for (int i = 0; i < 8; i++) ss[(dq * NH + STRATA_WMMA_ROW(l, i)) * 33 + kt * 16 + l16] = d[i];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int h = 2 * w + i;
            const bool ok = j0 + l < n;
            float s = ok ? (ss[h * 33 + l] + ss[(NH + h) * 33 + l]) + (ss[(2 * NH + h) * 33 + l] + ss[(3 * NH + h) * 33 + l]) : ninf;
            float mn = fmaxf(rm[i], warp_max(s)), a = expf(rm[i] - mn), p = ok ? expf(s - mn) : 0.0f;
            rl[i] = fmaf(rl[i], a, warp_sum(p));
            rm[i] = mn;
            ps[h * 40 + l] = f2h(p);
            if (l == 0) al[h] = a;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) { float a = al[STRATA_WMMA_ROW(l, i)]; acc[0][i] *= a; acc[1][i] *= a; }
#pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 16) {
            strata_hip::strata_hk pa = strata_hip::strata_ld_wmma(ps + l16 * 40 + k0 + w0);
            const u16* vb = vs + (k0 + w0) * HS + 32 * w + l16;
#pragma unroll
            for (int m = 0; m < 2; m++) acc[m] = strata_hip::strata_wmma(pa, strata_hip::strata_ld_wmma_t(vb + 16 * m, HS), acc[m]);
        }
        __syncthreads();
    }
    if (l < 2) al[2 * w + l] = rl[l];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int h = STRATA_WMMA_ROW(l, i);
        float* o = out + ((size_t)t * NH + h) * HD + 32 * w + l16;
        o[0] = acc[0][i] / al[h]; o[16] = acc[1][i] / al[h];
    }
#endif
}

#endif

// NemoChonk attention, one token: block = query head. One K/V head, no positions, softmax over the n cached keys
// (n <= 2048). q [nh * hd], caches [n * hd] (f16-rounded f32), o [nh * hd].
extern "C" __global__ void nemo_attn(const float* q, const float* kc, const float* vc, float* o, int n, int hd, float scale) {
    __shared__ float sc[2048];
    int h = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5, nw = blockDim.x >> 5;
    const float* qh = q + (size_t)h * hd;
    // Scores: a warp takes every nw-th key, its lanes the head's elements.
    for (int j = warp; j < n; j += nw) {
        float s = 0.0f;
        for (int e = lane; e < hd; e += 32) s += qh[e] * kc[(size_t)j * hd + e];
        s = warp_sum(s);
        if (lane == 0) sc[j] = s * scale;
    }
    __syncthreads();
    float m = -3.0e38f;
    for (int j = t; j < n; j += 256) m = fmaxf(m, sc[j]);
    m = block_max(m);
    float z = 0.0f;
    for (int j = t; j < n; j += 256) { float e = expf(sc[j] - m); sc[j] = e; z += e; }
    z = block_sum(z);
    __syncthreads();
    if (t < hd) {
        float acc = 0.0f;
        for (int j = 0; j < n; j++) acc += (sc[j] / z) * vc[(size_t)j * hd + t];
        o[(size_t)h * hd + t] = acc;
    }
}

// NemoChonk attention, a chunk of queries: block (query head h, token t) attends keys 0 .. p0 + t (n = p0 + t + 1,
// plain causal attention over all preceding keys). q [(t * nh + h) * hd], caches [n * hd], o [(t * nh + h) * hd].
// n <= 2048, hd <= 256.
extern "C" __global__ void nemo_attn_chunk(const float* q, const float* kc, const float* vc, float* o,
                                           int p0, int nh, int hd, float scale) {
    __shared__ float sc[2048];
    int h = blockIdx.x, t = blockIdx.y, n = p0 + t + 1, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    size_t qa = ((size_t)t * nh + h) * hd;
    const float* qh = q + qa;
    for (int j = warp; j < n; j += nw) {
        float s = 0.0f;
        for (int e = lane; e < hd; e += 32) s += qh[e] * kc[(size_t)j * hd + e];
        s = warp_sum(s);
        if (lane == 0) sc[j] = s * scale;
    }
    __syncthreads();
    float m = -3.0e38f;
    for (int j = tid; j < n; j += 256) m = fmaxf(m, sc[j]);
    m = block_max(m);
    float z = 0.0f;
    for (int j = tid; j < n; j += 256) { float e = expf(sc[j] - m); sc[j] = e; z += e; }
    z = block_sum(z);
    __syncthreads();
    for (int j = tid; j < n; j += 256) sc[j] = sc[j] / z;
    __syncthreads();
    for (int d = tid; d < hd; d += 256) {
        float acc = 0.0f;
        for (int j = 0; j < n; j++) acc += sc[j] * vc[(size_t)j * hd + d];
        o[qa + d] = acc;
    }
}

#if STRATA_HIP
// Sum over the 8 lanes of a sub-group: the shader's lsum (xor 1, 2, 4 in order, each on the running value).
__device__ __forceinline__ float nemo_lsum8(float v) {
    v += xor_lanes<1>(v);
    v += xor_lanes<2>(v);
    v += xor_lanes<4>(v);
    return v;
}

// NemoChonk recurrent layer, one token: gates, r Householder updates of the delta-net state, the read, the output
// gate and the per-head RMS norm. Block = one head, 64 threads; thread j = state row j of that head (dk floats).
// `mixed` is the conv output of one token: q [h * dk], k [r * h * dk] (update-major), v [r * h * dv]. q and k are
// l2-normalized here (x / sqrt(sum x^2 + 1e-6)). The decay is applied before the first update only.
extern "C" __global__ void nemo_gdp(const float* mixed, const float* al, const float* be, const float* gt, const float* dtb,
                                    const float* a, const float* norm, float* state, float* o,
                                    int h, int dk, int dv, int r, float scale, float eps, float dmin, int has_min) {
    __shared__ float qs[128];
    __shared__ float ks[3][128];
    int hd = blockIdx.x, j = threadIdx.x;
    for (int v = 0; v <= r; v++) {
        float s = 0.0f;
        int base = v == 0 ? hd * dk : h * dk + (v - 1) * h * dk + hd * dk;
        for (int i = j; i < dk; i += 64) { float x = mixed[base + i]; s += x * x; }
        float inv = 1.0f / sqrtf(block_sum(s) + 1e-6f);
        for (int i = j; i < dk; i += 64) {
            float x = mixed[base + i] * inv;
            if (v == 0) qs[i] = x; else ks[v - 1][i] = x;
        }
    }
    __syncthreads();
    float g = softplus(al[hd] + dtb[hd]) * a[hd];
    if (has_min) g = fminf(fmaxf(g, dmin), 0.0f);
    float e = expf(g);
    // dv < 64: threads j >= dv own no state row; they only join the block sums with zero.
    bool on = j < dv;
    size_t row = ((size_t)hd * dv + (on ? j : 0)) * dk;
    float st[128];
    if (on) for (int i = 0; i < dk; i++) st[i] = state[row + i] * e;
    for (int step = 0; step < r && on; step++) {
        float d = 0.0f;
        for (int i = 0; i < dk; i++) d += st[i] * ks[step][i];
        float vv = mixed[h * dk * (1 + r) + step * h * dv + hd * dv + j];
        float delta = (vv - d) * sigmoid(be[step * h + hd]);
        for (int i = 0; i < dk; i++) st[i] += delta * ks[step][i];
    }
    float res = 0.0f;
    if (on) for (int i = 0; i < dk; i++) { res += st[i] * qs[i]; state[row + i] = st[i]; }
    res *= scale;
    // Gate first, then the RMS norm over the head's value width and its weight.
    if (on) res *= silu(gt[hd * dv + j]);
    float ms = block_sum(res * res) / (float)dv;
    if (on) o[hd * dv + j] = res * (1.0f / sqrtf(ms + eps)) * norm[hd * dv + j];
}

// NemoChonk recurrent layer, a chunk of nt tokens, step 1: the causal conv (4 taps) and SiLU over [3 state rows, the
// chunk's rows], then the l2 norm of the first `nn` groups of 128 channels (q, then the r updates of k), as nemo_gdp
// does for one token: x / sqrt(sum x^2 + 1e-6). qkv and y are [nt][ch]; st is [3][ch], oldest row first.
// mode 0: y = conv(qkv), grid (ceil(ch/128), nt); mode 1: st = last 3 input rows, grid (ceil(ch/128), 1).
extern "C" __global__ void nemo_conv_chunk(const float* qkv, float* st, const float* w, float* y,
                                           int ch, int nt, int nn, int mode) {
    int c = blockIdx.x * 128 + threadIdx.x;
    if (mode == 1) {
        if (c >= ch) return;
        float a = (nt + 0 < 3) ? st[(nt + 0) * ch + c] : qkv[(size_t)(nt + 0 - 3) * ch + c];
        float b = (nt + 1 < 3) ? st[(nt + 1) * ch + c] : qkv[(size_t)(nt + 1 - 3) * ch + c];
        float d = (nt + 2 < 3) ? st[(nt + 2) * ch + c] : qkv[(size_t)(nt + 2 - 3) * ch + c];
        st[c] = a; st[ch + c] = b; st[2 * ch + c] = d;
        return;
    }
    int t = blockIdx.y;
    float v = 0.0f;
    if (c < ch) {
        float acc = 0.0f;
        for (int k = 0; k < 4; k++) acc += w[c * 4 + k] * (t + k < 3 ? st[(t + k) * ch + c] : qkv[(size_t)(t + k - 3) * ch + c]);
        v = silu(acc);
    }
    if ((int)blockIdx.x < nn) v *= 1.0f / sqrtf(block_sum(v * v) + 1e-6f);
    if (c < ch) y[(size_t)t * ch + c] = v;
}

// NemoChonk recurrent layer, a chunk of nt tokens, step 2: per token the decay, the r Householder updates of the
// delta-net state, the read and the output gate, as nemo_gdp does for one token (the per-head RMS norm is
// nemo_gdp_norm's). `mixed` is nemo_conv_chunk's output [nt][ch] with q and k already normalized. al [nt][h], be [nt][r * h]
// and gt [nt][h * dv] are the raw alpha, beta and gate projections; o is [nt][h * dv].
// A state row (dk = 128 floats) lives in 8 lanes, 16 floats each (element sub + 8 m); a workgroup is one wave of 4 rows of
// one head, so the token loop has no barrier. Grid = h * dv / 4 blocks of 32.
extern "C" __global__ void nemo_gdp_scan(const float* mixed, const float* al, const float* be, const float* gt,
                                         const float* dtb, const float* a, float* state, float* o,
                                         int h, int dv, int nt, int ch, float scale, float dmin, int has_min) {
    const int DK = 128, EPL = 16;
    int lane = threadIdx.x, sub = lane & 7;
    int row = blockIdx.x * 4 + (lane >> 3);
    int hd = row / dv, j = row % dv;
    float st[EPL], q[EPL], k0[EPL], k1[EPL], k2[EPL];
    for (int m = 0; m < EPL; m++) st[m] = state[(size_t)row * DK + sub + 8 * m];
    for (int t = 0; t < nt; t++) {
        int tb = t * ch;
        for (int m = 0; m < EPL; m++) {
            int i = hd * DK + sub + 8 * m;
            q[m] = mixed[tb + i];
            k0[m] = mixed[tb + h * DK + i];
            k1[m] = mixed[tb + 2 * h * DK + i];
            k2[m] = mixed[tb + 3 * h * DK + i];
        }
        float g = softplus(al[t * h + hd] + dtb[hd]) * a[hd];
        if (has_min) g = fminf(fmaxf(g, dmin), 0.0f);
        float e = expf(g);
        int vb = tb + 4 * h * DK + hd * dv + j;
        float v0 = mixed[vb], v1 = mixed[vb + h * dv], v2 = mixed[vb + 2 * h * dv];
        float b0 = sigmoid(be[(t * 3) * h + hd]), b1 = sigmoid(be[(t * 3 + 1) * h + hd]), b2 = sigmoid(be[(t * 3 + 2) * h + hd]);
        float d = 0.0f;
        for (int m = 0; m < EPL; m++) { st[m] *= e; d += st[m] * k0[m]; }
        float delta = (v0 - nemo_lsum8(d)) * b0;
        d = 0.0f;
        for (int m = 0; m < EPL; m++) { st[m] += delta * k0[m]; d += st[m] * k1[m]; }
        delta = (v1 - nemo_lsum8(d)) * b1;
        d = 0.0f;
        for (int m = 0; m < EPL; m++) { st[m] += delta * k1[m]; d += st[m] * k2[m]; }
        delta = (v2 - nemo_lsum8(d)) * b2;
        d = 0.0f;
        for (int m = 0; m < EPL; m++) { st[m] += delta * k2[m]; d += st[m] * q[m]; }
        float res = nemo_lsum8(d) * scale;
        res *= silu(gt[(t * h + hd) * dv + j]);
        if (sub == 0) o[(t * h + hd) * dv + j] = res;
    }
    for (int m = 0; m < EPL; m++) state[(size_t)row * DK + sub + 8 * m] = st[m];
}

// NemoChonk recurrent layer, a chunk: the per-head RMS norm over the value width of nemo_gdp_scan's gated read, in place.
// Block (head, token), 64 threads; thread j = value row j.
extern "C" __global__ void nemo_gdp_norm(float* o, const float* norm, int h, int dv, float eps) {
    int hd = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    size_t at = ((size_t)t * h + hd) * dv + j;
    float res = j < dv ? o[at] : 0.0f;
    float ms = block_sum(res * res) / (float)dv;
    if (j < dv) o[at] = res * (1.0f / sqrtf(ms + eps)) * norm[hd * dv + j];
}

// ---- NemoChonk: a decode token whose routed experts are chosen on the card ----
// The HIP port of papillon's shaders quant_f8, nemo_moe_route, nemo_moe_f8_dev, nemo_down_col and nemo_moe_combine
// (the kernels and the column layout follow Basalt, https://github.com/jesdga95/basalt). Where a shader
// says fma the kernel says fmaf, and the lanes, warps and sums keep its order: that order is the result's bits. Weight
// addresses come out of a table in memory, so they are cast to global pointers: a plain pointer would load flat.
typedef const __attribute__((address_space(1))) u32* nemo_w32;
typedef const __attribute__((address_space(1))) u8* nemo_w8;

// v (|v| below 464) to E4M3, to nearest even; `back` is the value the code stands for. Anything larger, and NaN, gives
// the NaN code 0x7F, as RADV's conversion does.
__device__ __forceinline__ u32 nemo_to_e4m3(float v, float& back) {
    u32 u = __float_as_uint(v), sign = u & 0x80000000u, a = u & 0x7fffffffu;
    if (a < 0x3C800000u) {  // below 2^-6: steps of 2^-9
        float r = rintf(__uint_as_float(a) * 512.0f);
        back = __uint_as_float(__float_as_uint(r * (1.0f / 512.0f)) | sign);
        return (sign >> 24) | (u32)r;
    }
    a = (a + 0x7FFFFu + ((a >> 20) & 1u)) & 0xFFF00000u;
    if (a > 0x43E00000u) { back = __uint_as_float(0x7fc00000u | sign); return (sign >> 24) | 0x7Fu; }
    back = __uint_as_float(a | sign);
    return (sign >> 24) | ((a >> 20) - 960u);
}

// Rows of floats, or of halves (`f16`), to E4M3: row r from input row idx[r] (idx 0: r) at x + xs idx[r] values, scaled
// by the power of two that brings its largest |value| into [128, 256); s[r] gets the factor that undoes it, and what the
// rounding left goes, rounded too, `cols` bytes further on. Block = row; cols and xs multiples of 4, qs in words.
extern "C" __global__ void quant_f8(const void* x, u32* q, float* s, const int* idx, int cols, int xs, int qs, int f16) {
    int r = blockIdx.x, tid = threadIdx.x;
    size_t xo = (size_t)(idx ? idx[r] : r) * xs;
    const float* xf = (const float*)x + xo;
    const u32* xh = (const u32*)((const u16*)x + xo);
    float m = 0.0f;
    for (int c = tid; c < cols / 4; c += 256) {
        float2 a, b;
        if (f16) { a = ink_h2f2(xh[2 * c]); b = ink_h2f2(xh[2 * c + 1]); }
        else { a = make_float2(xf[4 * c], xf[4 * c + 1]); b = make_float2(xf[4 * c + 2], xf[4 * c + 3]); }
        m = fmaxf(m, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
    }
    m = block_max(m);
    // frexp's exponent: m in [2^(ex - 1), 2^ex); 0 for infinity, as the instruction has it. A subnormal m counts as
    // zero, as on RADV, which flushes it.
    int e = (int)(__float_as_uint(m) >> 23), ex = e == 255 ? 0 : e - 126;
    int k = e > 0 ? min(max(8 - ex, -120), 120) : 0;
    float f = __uint_as_float((u32)(127 + k) << 23);
    if (tid == 0) s[r] = __uint_as_float((u32)(127 - k) << 23);
    u32* o = q + (size_t)r * qs;
    for (int c = tid; c < cols / 4; c += 256) {
        float v[4];
        if (f16) { float2 a = ink_h2f2(xh[2 * c]), b = ink_h2f2(xh[2 * c + 1]); v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y; }
        else for (int i = 0; i < 4; i++) v[i] = xf[4 * c + i];
        u32 hi = 0, lo = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float w = v[i] * f, h, l;
            hi |= nemo_to_e4m3(w, h) << (8 * i);
            lo |= nemo_to_e4m3(w - h, l) << (8 * i);
        }
        o[c] = hi;
        o[cols / 4 + c] = lo;
    }
}

// The router and the expert table lookup in one launch, one or two rows, a warp a row: ink_route's sigmoid top-k (its
// order, ties and weights), then per pick the slot (1 in VRAM, else -1) and the card's weight, all of it copied to the CPU
// worker's mailbox. When a pick of any row missed: the latents too, and the request word raised last.
extern "C" __global__ void nemo_moe_route(const float* logits, const float* bias, const int* res, int* ids, float* wts,
                                          int* slots, float* wh, const float* lat, u32* mb, u32* miss, int k, int n_expert,
                                          int nl, int h_off, u32 seq, int rows, float exp_scale) {
    const int R = 16;
    __shared__ int sh_miss;
    int lane = threadIdx.x & 31, row = threadIdx.x >> 5;
    if (threadIdx.x == 0) sh_miss = 0;
    __syncthreads();
    if (row < rows) {
        float p_arr[R], s_arr[R];
        for (int r = 0; r < R; r++) {
            int i = lane + 32 * r;
            if (i < n_expert) {
                float pr = sigmoid(logits[(size_t)row * n_expert + i]);
                p_arr[r] = pr;
                s_arr[r] = pr + (bias ? bias[i] : 0.0f);
            } else {
                p_arr[r] = 0.0f;
                s_arr[r] = __int_as_float(0xff800000);
            }
        }
        u32 taken = 0u;
        float sum = 0.0f, mine = 0.0f;
        int id = 0;
        for (int j = 0; j < k; j++) {
            u32 bk = 0u, bi = 0xffffffffu;
            for (int r = 0; r < R; r++) {
                int i = lane + 32 * r;
                if (i < n_expert && ((taken >> r) & 1u) == 0u) {
                    u32 key = ink_f2key(s_arr[r]);
                    if (key > bk) { bk = key; bi = (u32)i; }
                }
            }
            u32 mk = warp_max_u(bk);
            bi = warp_min_u(bk == mk ? bi : 0xffffffffu);
            u32 wlane = bi & 31u, wr = bi >> 5;
            float wp = 0.0f;
            if ((u32)lane == wlane) {
                taken |= 1u << wr;
                for (int r = 0; r < R; r++) if (r == (int)wr) wp = p_arr[r];
            }
            wp = __shfl_sync(0xffffffff, wp, (int)wlane);
            if (lane == j) { id = (int)bi; mine = wp; }
            sum += wp;
        }
        float scale = exp_scale / (sum + 1e-20f);
        int kt = k * rows;
        u32 missed = 0u;
        if (lane < k) {
            int gi = row * k + lane;
            float wt = mine * scale;
            int s = res[id] > 0 ? 1 : -1;
            ids[gi] = id; wts[gi] = wt; slots[gi] = s; wh[gi] = s >= 0 ? wt : 0.0f;
            mb[32 + gi] = (u32)id; mb[32 + kt + gi] = __float_as_uint(wt); mb[32 + 2 * kt + gi] = (u32)s;
            if (s < 0) { missed = 1u; atomicAdd(miss + id, 1u); }
        }
        if (warp_max_u(missed)) {
            if (lane == 0) sh_miss = 1;  // both rows write the same value
            for (int i = lane; i < nl; i += 32) mb[h_off + row * nl + i] = __float_as_uint(lat[row * nl + i]);
        }
    }
    __syncthreads();
    bool any = sh_miss != 0;
    if (threadIdx.x == 0) { mb[8] = 0u; mb[1] = (u32)rows; }
    if (!any) return;  // nobody waits for this layer: no system fence
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile u32*)mb = seq;
}

// E2M1 code value times 2.
__device__ __forceinline__ float nemo_fp4(u32 nib) {
    u64 t = nib < 8u ? 0x0C08060403020100ull : 0xF4F8FAFCFDFEFF00ull;
    return (float)(int)(signed char)(t >> (8u * (nib & 7u)));
}

// The end of an expert row, as moe_f8 has it: the clamped squared ReLU as a half (`act`), else the float.
__device__ __forceinline__ void nemo_moe_out(void* y, size_t yi, float v, int act, float lim) {
    if (act) {
        if (lim > 0.0f) v = lim * tanhf(v / lim);
        v = fmaxf(v, 0.0f);
        ((u16*)y)[yi] = f2h(v * v);
    } else {
        ((float*)y)[yi] = v;
    }
}

// Four E4M3 bytes of u as two half words: a holds bytes 0 and 2, b bytes 1 and 3, each the value times 2^-8 (0x7F and
// 0xFF read as 0).
__device__ __forceinline__ void nemo_e4m3x4(u32 u, u32& a, u32& b) {
    u32 t = u & 0x7F7F7F7Fu, bad = (t + 0x01010101u) & 0x80808080u;
    t ^= bad - (bad >> 7);
    a = ((t << 7) & 0x3F803F80u) | ((u << 8) & 0x80008000u);
    b = ((t >> 1) & 0x3F803F80u) | (u & 0x80008000u);
}
// Four MXFP4 codes of u (one a byte, the low nibbles when lo, else the high ones) in the same form, times 2^-14.
__device__ __forceinline__ void nemo_codes4(u32 u, bool lo, u32& a, u32& b) {
    if (lo) {
        a = ((u << 9) & 0x0E000E00u) | ((u << 12) & 0x80008000u);
        b = ((u << 1) & 0x0E000E00u) | ((u << 4) & 0x80008000u);
    } else {
        a = ((u << 5) & 0x0E000E00u) | ((u << 8) & 0x80008000u);
        b = ((u >> 3) & 0x0E000E00u) | (u & 0x80008000u);
    }
}
// x of 8 columns from their hi and lo words (0: columns 0 .. 3, 1: columns 16 .. 19), in the order the products are added.
__device__ __forceinline__ void nemo_x8(const u32* h, const u32* l, float* x) {
#pragma unroll
    for (int i = 0; i < 2; i++) {
        u32 ha, hb, la, lb;
        nemo_e4m3x4(h[i], ha, hb);
        nemo_e4m3x4(l[i], la, lb);
        float2 p = ink_h2f2(ha), q = ink_h2f2(la), r = ink_h2f2(hb), t = ink_h2f2(lb);
        x[4 * i] = p.x + q.x; x[4 * i + 1] = p.y + q.y; x[4 * i + 2] = r.x + t.x; x[4 * i + 3] = r.y + t.y;
    }
}

// Routed experts of one decode token with the picks on the card: pick j (block y) is expert ids[j], skipped when slots[j] < 0
// (it runs on the CPU), its matrix at tab[2 id + side] (0 up, 1 down). A warp takes 4 rows at once, so x is decoded once for
// them; its lanes cover 8 blocks of 32 values a step, 4 lanes a block, a lane the 8 values of one code word (the low
// nibbles are columns 4q .., the high ones 16 + 4q ..). `split` warps take the same rows and share the column blocks.
extern "C" __global__ void nemo_moe_f8_dev(const u64* tab, const int* ids, const int* slots, const u32* x, const float* s,
                                           void* y, int rows, int cols, int side, int per_slot, int act, float lim, int split) {
    const int R = 4, NW = 8;
    __shared__ float red[NW * R];
    int j = blockIdx.y;
    if (slots[j] < 0) return;
    u64 waddr = tab[2 * (size_t)ids[j] + side];
    if (!waddr) return;
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nb = cols >> 5;
    int rg = w / split, part = w % split;
    int row0 = (blockIdx.x * (NW / split) + rg) * R;
    bool rok = row0 < rows;
    int xr = per_slot ? j : 0, xq = 4 * (lane & 3);
    float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (rok) {
        const u32* xw = x + (size_t)xr * (cols / 2);
        nemo_w8 wr = (nemo_w8)waddr + (size_t)row0 * nb * 17;
        for (int cb = part * 8 + (lane >> 2); cb < nb; cb += 8 * split) {
            int c = (32 * cb + xq) >> 2;
            u32 h[2] = {xw[c], xw[c + 4]}, l[2] = {xw[cols / 4 + c], xw[cols / 4 + c + 4]};
            float xv[8];
            nemo_x8(h, l, xv);
#pragma unroll
            for (int r = 0; r < R; r++) {
                // The block's scale byte, then 16 code bytes, read as the aligned words around them.
                nemo_w8 ab = wr + (r * nb + cb) * 17;
                u32 sh = (u32)(u64)ab & 3u;
                nemo_w32 qw = (nemo_w32)(ab - sh);
                float d = mxfp4_scale((qw[0] >> (8u * sh)) & 0xFFu);
                u32 ca = 1u + xq + sh, ci = ca >> 2;
                u32 u = __funnelshift_r(qw[ci], qw[min(ci + 1u, 4u)], 8u * (ca & 3u));
                float t = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    u32 a, b;
                    nemo_codes4(u, i == 0, a, b);
                    float2 pa = ink_h2f2(a), pb = ink_h2f2(b);
                    t = fmaf(pa.x, xv[4 * i], t); t = fmaf(pa.y, xv[4 * i + 1], t);
                    t = fmaf(pb.x, xv[4 * i + 2], t); t = fmaf(pb.y, xv[4 * i + 3], t);
                }
                acc[r] = fmaf(t, d, acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) { float v = warp_sum(acc[r]); if (lane == 0) red[w * R + r] = v; }
    __syncthreads();
    if (part != 0 || lane != 0 || !rok) return;
    // x is E4M3 * 2^-8, a code E2M1 * 2^-14 and d 2^(e - 128): the product needs 2^23 more.
    float sc = s[xr] * 8388608.0f;
    for (int r = 0; r < R; r++) {
        float v = 0.0f;
        for (int sp = 0; sp < split; sp++) v += red[(rg * split + sp) * R + r];
        nemo_moe_out(y, (size_t)j * rows + row0 + r, v * sc, act, lim);
    }
}

// The down side of nemo_moe_f8_dev (x row j a pick, no activation) for weights by column (cpu_moe::mxfp4_cols): 32 columns
// are an exponent a row, then a column after the other, 64 bytes for 128 rows each, whose word i holds rows 4i .. in the low
// nibbles and 64 + 4i .. in the high ones. The same warps, lanes and order of sums, so the same bits; a column whose x is zero, which
// leaves a sum as it is, is not read. x of the next block is loaded beside a block's columns.
extern "C" __global__ void nemo_down_col(const u64* tab, const int* ids, const int* slots, const u32* x, const float* s,
                                         float* y, int rows, int cols, int split) {
    const int R = 4, NW = 8;
    __shared__ float red[NW * R];
    int j = blockIdx.y;
    if (slots[j] < 0) return;
    u64 waddr = tab[2 * (size_t)ids[j] + 1];
    if (!waddr) return;
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nb = cols >> 5;
    int rg = w / split, part = w % split;
    int row0 = (blockIdx.x * (NW / split) + rg) * R;
    bool rok = row0 < rows;
    const u32* xw = x + (size_t)j * (cols / 2);
    int q = lane & 3, rq = (row0 & 127) >> 2;
    // The bytes of 32 columns and of one.
    const size_t block = 17 * (size_t)rows, cs = (size_t)(rows >> 1);
    int r128 = row0 >> 7;
    bool lo = rq < 16;
    float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f};
    int cb = part * 8 + (lane >> 2), step = 8 * split;
    u32 h[2] = {0, 0}, l[2] = {0, 0}, ew = 0;
#define NEMO_LOADX(cb) { int c = 8 * (cb) + q; \
        h[0] = xw[c]; h[1] = xw[c + 4]; l[0] = xw[cols / 4 + c]; l[1] = xw[cols / 4 + c + 4]; \
        ew = *(nemo_w32)((nemo_w8)waddr + (size_t)(cb) * block + 128 * r128 + 4 * rq); }
    if (rok && cb < nb) NEMO_LOADX(cb)
    if (rok) for (; cb < nb; cb += step) {
        u32 e = ew, m = 0;
        float xv[8], t[R] = {0.0f, 0.0f, 0.0f, 0.0f};
        nemo_x8(h, l, xv);
#pragma unroll
        for (int i = 0; i < 8; i++) if (xv[i] != 0.0f) m |= 1u << i;
        nemo_w8 cw = (nemo_w8)waddr + (size_t)cb * block + rows + cs * (4 * q) + 64 * r128 + 4 * (rq & 15);
        bool more = cb + step < nb, first = true;
        do {
            u32 k[4], u[4];
#pragma unroll
            for (int i = 0; i < 4; i++) { k[i] = m ? (u32)__ffs((int)m) - 1u : 8u; m &= m - 1u; }
            // Column k of the order: 0 2 1 3, then 16 further.
#pragma unroll
            for (int i = 0; i < 4; i++) u[i] = k[i] < 8u ? *(nemo_w32)(cw + cs * (((0x3120u >> (4u * (k[i] & 3u))) & 3u) + 4u * (k[i] & 4u))) : 0u;
            if (first && more) NEMO_LOADX(cb + step)
            first = false;
#pragma unroll
            for (int i = 0; i < 4; i++) if (k[i] < 8u) {
                u32 a, b;
                nemo_codes4(u[i], lo, a, b);
                float2 pa = ink_h2f2(a), pb = ink_h2f2(b);
                float xk = xv[k[i]];
                t[0] = fmaf(pa.x, xk, t[0]); t[1] = fmaf(pb.x, xk, t[1]); t[2] = fmaf(pa.y, xk, t[2]); t[3] = fmaf(pb.y, xk, t[3]);
            }
        } while (m);
#pragma unroll
        for (int r = 0; r < R; r++) acc[r] = fmaf(t[r], mxfp4_scale((e >> (8 * r)) & 0xFFu), acc[r]);
    }
#undef NEMO_LOADX
#pragma unroll
    for (int r = 0; r < R; r++) { float v = warp_sum(acc[r]); if (lane == 0) red[w * R + r] = v; }
    __syncthreads();
    if (part != 0 || lane != 0 || !rok) return;
    float sc = s[j] * 8388608.0f;
    for (int r = 0; r < R; r++) {
        float v = 0.0f;
        for (int sp = 0; sp < split; sp++) v += red[(rg * split + sp) * R + r];
        y[(size_t)j * rows + row0 + r] = v * sc;
    }
}

// The MoE sum of a decode token, block = row: x = rms_norm(sum_j wh[j] ye[j], plus the CPU worker's sum from the mailbox when a
// pick has slots[j] < 0) times rnorm. Only then it waits for the worker's done word, one thread polling. A queued kernel cannot be
// skipped here, so where the shader gives up this one goes on waiting: after `ticks` of the 100 MHz clock, or when the
// `abort` word is set, the first row with a miss leaves `seq` in the mailbox's word 8 and its number `nr` in `err`, and takes that back
// once the answer is there (Gpu::wait_route). After `limit` ticks err becomes ~0: nobody will answer, and the row stays as it was.
extern "C" __global__ void nemo_moe_combine(float* x, const float* ye, const float* wh, const int* slots, u32* mb,
                                            const u32* abort, u32* err, int k, int nl, int y_off, u32 seq, u32 nr,
                                            const float* rnorm, float eps, long long ticks, long long limit) {
    __shared__ int sh_ok, sh_miss;
    __shared__ float sy[1024];
    int tid = threadIdx.x, row = blockIdx.x;
    if (tid == 0) {
        int m = 0, above = 0, ok = 1;
        for (int j = 0; j < row * k; j++) above |= slots[j];
#pragma unroll 8
        for (int j = 0; j < k; j++) m |= slots[row * k + j];
        m = m < 0;
        if (m) {
            const long long t0 = wall_clock64();
            bool told = false;
            for (u32 i = 1; ((volatile const u32*)mb)[16] != seq; i++) {
                if ((i & 0xffu) == 0u) {
                    const long long t = wall_clock64() - t0;
                    if (!told && above >= 0 && (t > ticks || *(volatile const u32*)abort)) {
                        ((volatile u32*)mb)[8] = seq;
                        __threadfence_system();
                        *(volatile u32*)err = nr;
                        __threadfence_system();
                        told = true;
                    }
                    if (t > limit || *(volatile const u32*)err == ~0u) { *(volatile u32*)err = ~0u; ok = 0; break; }
                }
                strata_nanosleep(100);
            }
            __threadfence_system();
            if (told && ok) *(volatile u32*)err = 0u;
        }
        sh_ok = ok; sh_miss = m;
    }
    __syncthreads();
    if (!sh_ok) return;
    ye += (size_t)row * k * nl; wh += (size_t)row * k; y_off += row * nl;
    bool miss = sh_miss != 0;
    float ss = 0.0f;
    for (int i = tid; i < nl; i += 256) {
        float v = 0.0f;
        // Eight picks' loads at once: one after the other, each behind the test of its weight, a launch took 10 us in place of 6.
        for (int j0 = 0; j0 < k; j0 += 8) {
            float w[8], e[8];
#pragma unroll
            for (int j = 0; j < 8; j++) { int at = min(j0 + j, k - 1); w[j] = j0 + j < k ? wh[at] : 0.0f; e[j] = ye[(size_t)at * nl + i]; }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int j = 0; j < 8; j++) v = w[j] != 0.0f ? fmaf(w[j], e[j], v) : v;
        }
        if (miss) v += __uint_as_float(((volatile const u32*)mb)[y_off + i]);
        sy[i] = v;
        ss += v * v;
    }
    float inv = 1.0f / sqrtf(block_sum(ss) / (float)nl + eps);
    for (int i = tid; i < nl; i += 256) x[(size_t)row * nl + i] = sy[i] * inv * rnorm[i];
}
#endif

// Hy4 compressed attention. idx[t]..idx[t+1] names the selected key rows,
// including the open group. The sink contributes only to the denominator.
extern "C" __global__ void hy4_attn(const float* qn, const float* q, const float* kv,
                                    const float* sink, const unsigned* idx, float* out) {
    __shared__ float score[2048];
    int h = blockIdx.x, t = blockIdx.y, i = t * gridDim.x + h;
    int a = idx[t], n = idx[t + 1] - a, tid = threadIdx.x, lane = tid & 31;
    float query[18];
    #pragma unroll
    for (int j = 0; j < 16; ++j) query[j] = qn[i * 512 + j * 32 + lane];
    #pragma unroll
    for (int j = 0; j < 2; ++j) query[j + 16] = q[i * 256 + 192 + j * 32 + lane];
    float mx = sink[h];
    for (int j = tid / 32; j < n; j += 8) {
        unsigned row = idx[a + j] * 576;
        float d = 0;
        #pragma unroll
        for (int k = 0; k < 18; ++k) d += query[k] * kv[row + k * 32 + lane];
        d = warp_sum(d) * 0.0625f;
        if (lane == 0) score[j] = d;
        mx = fmaxf(mx, d);
    }
    mx = block_max(mx);
    float z = tid == 0 ? expf(sink[h] - mx) : 0;
    for (int j = tid; j < n; j += 256) {
        score[j] = expf(score[j] - mx);
        z += score[j];
    }
    z = block_sum(z);
    float x = 0, y = 0;
    for (int j = 0; j < n; ++j) {
        unsigned row = idx[a + j] * 576 + tid;
        x += score[j] * kv[row];
        y += score[j] * kv[row + 256];
    }
    out[i * 512 + tid] = x / z;
    out[i * 512 + tid + 256] = y / z;
}

#if !STRATA_HIP
// Cascade 3 30B. Input rows are [gate, X, B, C, dt]. The four-tap convolution
// reads the original projection; only the last three input rows leave the chunk.
extern "C" __global__ void cascade_conv(const float *p, const float *params, const float *hist,
                                        float *new_hist, float *xbc, int nt) {
    int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    const float *r = p + t * 10304 + 4096 + i;
    const float *w = params + 4*i;
    float a = t < 3 ? hist[3*i+t] : r[-3*10304];
    float b = t < 2 ? hist[3*i+t+1] : r[-2*10304];
    float c = t < 1 ? hist[3*i+2] : r[-10304];
    xbc[t*6144+i] = silu(a*w[0] + b*w[1] + c*w[2] + r[0]*w[3] + params[24576+i]);
    if (t == nt-1) {
        new_hist[3*i] = b;
        new_hist[3*i+1] = c;
        new_hist[3*i+2] = r[0];
    }
    if (i < 64) {
        float v = r[6144] + params[30720+i];
        float dt = v > 20.f ? v : log1pf(expf(v));
        xbc[nt*6144+t*128+i] = dt;
        xbc[nt*6144+t*128+64+i] = expf(params[30784+i]*dt);
    }
}

// One warp keeps a channel's 128 recurrent values in registers for the chunk.
extern "C" __global__ void cascade_scan(const float *p, const float *params, const float *xbc,
                                        float *state, float *out, int nt) {
    int ch = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int head = ch / 64, off = (head / 8) * 128 + lane;
    float s[4];
    #pragma unroll
    for (int j=0; j<4; ++j) s[j] = state[ch*128 + lane + 32*j];
    float d = params[30848+head];
    for (int t=0; t<nt; ++t) {
        const float *row = xbc + t*6144;
        const float *dt = xbc + nt*6144 + t*128 + head;
        float x = row[ch], input = x*dt[0], decay = dt[64], sum = 0.f;
        #pragma unroll
        for (int j=0; j<4; ++j) {
            s[j] = decay*s[j] + row[4096+off+32*j]*input;
            sum += s[j]*row[5120+off+32*j];
        }
        #pragma unroll
        for (int j=16; j; j>>=1) sum += __shfl_down_sync(0xffffffff, sum, j);
        if (!lane) out[t*4096 + ch] = silu(p[t*10304+ch])*(sum + d*x);
    }
    #pragma unroll
    for (int j=0; j<4; ++j) state[ch*128 + lane + 32*j] = s[j];
}
#endif

// ---- NemoChonk: the routed experts of a prompt chunk on 8-bit float matrix cores ----
#if STRATA_HIP && GEMM_WMMA && STRATA_WMMA_F8
// The HIP port of papillon's shader moe_f8 (W4A8, after Basalt's prompt GEMM): MXFP4 weights widened to E5M2 times rows
// that quant_f8 rounded to E4M3, over a tile list as gemmi's (at most TB rows a tile). A weight row's MX block scales are
// folded into its E5M2 values: code c of a block with scale exponent e goes in as E2M1(c) 2^(e - emax + 1) (emax: the row's
// largest exponent), exact for e >= emax - 16, so the whole K sum runs in the products (f32 sums) and the row's
// 2^(emax - 128) and the x row's scale s are applied once at the end; a block further below is rounded to subnormal E5M2.
// An x row holds two E4M3 parts, hi (bytes 0 .. cols) and lo (cols .. 2 cols), both multiplied in. act 1: y = relu(lim
// tanh(v / lim))^2 as halves (lim <= 0 skips the clamp), else y = v as floats. Row r of a tile reads x row
// xrow[first + r] (xrow 0: first + r) and its scale, and writes y row first + r.
// Block: TB rows x 128 weight rows in 2 TB threads, the first 256 decoding W; warp w does 32 x 64 of it (2 x 4 tiles of
// 16 x 16 x 16), K steps of 64 (two MX blocks). Step kb is stored, a barrier, step kb + 1 loaded into registers while kb's
// products run, a barrier.

// Four codes to E5M2 bytes for a block d = e - emax >= -16 binades below the row's largest; sv: 2^(15 + d) in both halves.
// A code's magnitude bits go to bits 9 .. 11 of a half (its E2M1 value times 2^-14); one packed multiply scales two codes
// and leaves E5M2 in each half's top byte (exact: one mantissa bit). lo: the low nibbles of u's bytes, else the high ones.
__device__ __forceinline__ u32 moef8_w4(u32 u, strata_hip::strata_h2 sv, bool lo) {
    union { u32 u; strata_hip::strata_h2 h; } a, b;
    a.u = (lo ? u << 9 : u << 5) & 0x0E000E00u;
    b.u = (lo ? u << 1 : u >> 3) & 0x0E000E00u;
    a.h *= sv; b.h *= sv;
    return ((a.u >> 8) & 0x00FF00FFu) | (b.u & 0xFF00FF00u) | ((lo ? u << 4 : u) & 0x80808080u);
}
// The same for d < -16 (codes in the low nibbles): every value is under 2^-13, where E5M2 steps by 2^-16 and the byte is
// the count of steps, rounded to nearest even.
__device__ __forceinline__ u32 moef8_w4_slow(u32 u, int d) {
    u32 r = 0;
    float f = __uint_as_float((u32)(127 + max(d + 16, -126)) << 23);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        u32 c = (u >> (8 * j)) & 15u, m = (0xC8643210u >> (4 * (c & 7u))) & 15u;  // twice the E2M1 value
        r |= ((u32)rintf((float)m * f) | ((c & 8u) << 4)) << (8 * j);
    }
    return r;
}

// moef8_w4 for weights by column: u's bytes are four rows of a column, each with its own scale (s02: rows 0 and 2, s13: rows
// 1 and 3). slow: a row has d < -16, and those take moef8_w4_slow's rounding.
__device__ __forceinline__ u32 moef8_w4c(u32 u, const int* d, strata_hip::strata_h2 s02, strata_hip::strata_h2 s13, bool lo, bool slow) {
    union { u32 u; strata_hip::strata_h2 h; } a, b;
    a.u = (lo ? u << 9 : u << 5) & 0x0E000E00u;
    b.u = (lo ? u << 1 : u >> 3) & 0x0E000E00u;
    a.h *= s02; b.h *= s13;
    u32 r = ((a.u >> 8) & 0x00FF00FFu) | (b.u & 0xFF00FF00u) | ((lo ? u << 4 : u) & 0x80808080u);
    if (slow) {
        const u32 v = (lo ? u : u >> 4) & 0x0F0F0F0Fu;
#pragma unroll
        for (int j = 0; j < 4; j++) if (d[j] < -16) { const u32 m = 0xFFu << (8 * j); r = (r & ~m) | (moef8_w4_slow(v, d[j]) & m); }
    }
    return r;
}

// COL: the weights by column (cpu_moe::mxfp4_cols, papillon's shader moe_f8_col): 32 columns are an exponent a row, then
// the columns whole, 64 bytes for every 128 rows (rows 0 .. 63 in the low nibbles, 64 .. 127 in the high). A
// decoding thread takes four columns of eight rows and turns them, so that wb holds what it holds from the weights by row.
template <int TB, bool COL>
__device__ __forceinline__ void moef8_t(const GemmTile* tiles, const u8* __restrict__ x, const float* s, const int* xrow,
                                        float* __restrict__ y, int xs, int ys, int rows, int nk, int act, float lim) {
    const int BN = 128, PS = 20;  // PS: a tile row in words, 64 bytes of a K step and 16 of padding
    __shared__ __align__(16) u32 xa[2 * TB * PS], wb[BN * PS];
    __shared__ float rsc[TB], wsc[BN];
    __shared__ int wem[COL ? BN : 1];
    typedef const __attribute__((address_space(1))) u8* gp8;
    typedef const __attribute__((address_space(1))) u32* gp32;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, n0 = blockIdx.x * BN, cols = nk * 64;
    const GemmTile t = tiles[blockIdx.y];
    const int m0 = t.m0, cnt = t.cnt;
    // W: thread (wr, wbk) decodes the 32 codes of block wbk of a step in row wr (17 bytes a block: its scale exponent, then
    // byte j holding codes j and 16 + j), loaded as the 5 aligned words around it (each holds a byte of the block).
    const int wr = (tid & 255) >> 1, wbk = tid & 1, rowb = cols / 32 * 17;
    const bool wdec = tid < 256, wok = wdec && n0 + wr < rows;
    const size_t wo = (size_t)(n0 + wr) * rowb;
    const gp8 w8 = (gp8)t.w;
    // By column: word ci of cq's four columns holds rows 4 ci .. 4 ci + 3 and 64 more.
    const int ci = tid & 15, cq = (tid & 255) >> 4;
    // The exponents of these 128 rows and their part of the columns, and the steps to the next 32 columns and to the next one.
    const gp8 we = w8 + 128 * (size_t)blockIdx.x, wc = w8 + rows + 64 * (size_t)blockIdx.x;
    const size_t block = 17 * (size_t)rows, cstep = (size_t)(rows >> 1);
    int emax = 0;
    if (COL) {
        // The rows' largest exponents: 32 threads hold the 128 rows, 8 sets of them share the tiles.
        const int ei = tid & 31, eg = (tid & 255) >> 5;
        if (wdec) {
            int m[4] = {0, 0, 0, 0};
            for (int g = eg; g < 2 * nk; g += 64) {
                u32 v[8];
#pragma unroll
                for (int i = 0; i < 8; i++) v[i] = g + 8 * i < 2 * nk ? *(gp32)(we + (size_t)(g + 8 * i) * block + 4 * ei) : 0u;
#pragma unroll
                for (int i = 0; i < 8; i++)
#pragma unroll
                    for (int j = 0; j < 4; j++) m[j] = max(m[j], (int)((v[i] >> (8 * j)) & 0xFFu));
            }
#pragma unroll
            for (int j = 0; j < 4; j++) wb[eg * 128 + 4 * ei + j] = (u32)m[j];
        }
        __syncthreads();
        if (tid < 128) {
            int m = 0;
#pragma unroll
            for (int i = 0; i < 8; i++) m = max(m, (int)wb[i * 128 + tid]);
            wem[tid] = m;
            wsc[tid] = ldexpf(1.0f, m - 128);
        }
        __syncthreads();
    } else if (wok) for (int b = wbk; b < 2 * nk; b += 16) {
        int v[8];
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = b + 2 * i < 2 * nk ? (int)w8[wo + (size_t)(b + 2 * i) * 17] : 0;
#pragma unroll
        for (int i = 0; i < 8; i++) emax = max(emax, v[i]);
    }
    if (!COL) emax = max(emax, xor_lanes<1>(emax));
    if (!COL && wdec && wbk == 0) wsc[wr] = ldexpf(1.0f, emax - 128);
    // X: thread (xr, xh) copies 32 bytes (half a step) of tile row xr, of each part.
    const int xr = tid >> 1, xh = tid & 1;
    const bool xok = xr < cnt;
    // A row past the tile's last reads the first one again: its sums are not stored, and hiprtc 7.2.3 crashes on a load
    // under a condition here (clang 22, Machine Copy Propagation).
    const int xi = m0 + (xok ? xr : 0), xro = xrow ? xrow[xi] : xi;
    if (xh == 0) rsc[xr] = xok ? s[xro] : 0.0f;
    const u8* xb = x + (size_t)xro * xs + 32 * xh;
    const int bm = (w >> 1) * 32, bn = (w & 1) * 64, l16 = lane & 15, k0 = STRATA_WMMA_K0(lane);
    strata_hip::strata_f8 c[2][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) c[i][j] = 0.0f;
    uint4 xv[2][2];
    u32 ww[6];
    int sh = 0;
    auto load = [&](int kb) {
#pragma unroll
        for (int g = 0; g < 2; g++) {
            const uint4* xp = (const uint4*)(xb + g * cols + kb * 64);
            xv[g][0] = xp[0]; xv[g][1] = xp[1];
        }
        if (COL && wdec) {
            const size_t tb = (size_t)(kb * 2 + (cq >> 3)) * block;
            const gp8 tg = we + tb;
#pragma unroll
            for (int i = 0; i < 4; i++) ww[i] = *(gp32)(wc + tb + cstep * (4 * (cq & 7) + i) + 4 * ci);
            ww[4] = *(gp32)(tg + 4 * ci);
            ww[5] = *(gp32)(tg + 64 + 4 * ci);
        }
        if (!COL && wdec) {
            const size_t bo = wo + (size_t)(kb * 2 + wbk) * 17;
            const gp32 p = (gp32)(w8 + (bo & ~(size_t)3));
            sh = 8 * (int)(bo & 3);
#pragma unroll
            for (int i = 0; i < 5; i++) ww[i] = wok ? p[i] : 0u;
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int g = 0; g < 2; g++) {
            uint4* o = (uint4*)(xa + (g * TB + xr) * PS + 8 * xh);
            o[0] = xv[g][0]; o[1] = xv[g][1];
        }
        if (!wdec) return;
        if (COL) {
#pragma unroll
            for (int hl = 0; hl < 2; hl++) {
                const int r0 = 64 * hl + 4 * ci;
                int d[4];
                bool slow = false;
#pragma unroll
                for (int j = 0; j < 4; j++) { d[j] = (int)((ww[4 + hl] >> (8 * j)) & 0xFFu) - wem[r0 + j]; slow |= d[j] < -16; }
                union { u32 u; strata_hip::strata_h2 h; } s02, s13;
                s02.u = (u32)(30 + max(d[0], -16)) << 10 | (u32)(30 + max(d[2], -16)) << 26;
                s13.u = (u32)(30 + max(d[1], -16)) << 10 | (u32)(30 + max(d[3], -16)) << 26;
                u32 q[4];
#pragma unroll
                for (int i = 0; i < 4; i++) q[i] = moef8_w4c(ww[i], d, s02.h, s13.h, hl == 0, slow);
                // Columns to rows.
                const u32 E = 0x00FF00FFu;
                const u32 a = (q[0] & E) | ((q[1] & E) << 8), b = ((q[0] >> 8) & E) | (q[1] & ~E);
                const u32 c2 = (q[2] & E) | ((q[3] & E) << 8), e2 = ((q[2] >> 8) & E) | (q[3] & ~E);
                u32* o = wb + r0 * PS + cq;
                o[0] = (a & 0xFFFFu) | (c2 << 16);
                o[PS] = (b & 0xFFFFu) | (e2 << 16);
                o[2 * PS] = (a >> 16) | (c2 & 0xFFFF0000u);
                o[3 * PS] = (b >> 16) | (e2 & 0xFFFF0000u);
            }
            return;
        }
        const int d = (int)((ww[0] >> sh) & 0xFFu) - emax;
        u32 q[4], *o = wb + wr * PS + 8 * wbk;
#pragma unroll
        for (int i = 0; i < 4; i++) q[i] = __funnelshift_rc(ww[i], ww[i + 1], sh + 8);
        if (d >= -16) {
            union { u32 u; strata_hip::strata_h2 h; } sv;
            sv.u = (u32)(30 + d) * 0x04000400u;
#pragma unroll
            for (int i = 0; i < 4; i++) { o[i] = moef8_w4(q[i], sv.h, true); o[4 + i] = moef8_w4(q[i], sv.h, false); }
        } else {
#pragma unroll
            for (int i = 0; i < 4; i++) { o[i] = moef8_w4_slow(q[i] & 0x0F0F0F0Fu, d); o[4 + i] = moef8_w4_slow((q[i] >> 4) & 0x0F0F0F0Fu, d); }
        }
    };
    load(0);
    for (int kb = 0; kb < nk; kb++) {
        store();
        __syncthreads();
        if (kb + 1 < nk) load(kb + 1);
        if (bm < cnt) {
#pragma unroll
            for (int h = 0; h < 4; h++) {
                strata_hip::strata_ik b[4];
#pragma unroll
                for (int j = 0; j < 4; j++) b[j] = strata_hip::strata_ld_wmma_i8((const signed char*)(wb + (bn + 16 * j + l16) * PS + 4 * h) + k0);
#pragma unroll
                for (int g = 0; g < 2; g++) {
                    strata_hip::strata_ik a[2];
#pragma unroll
                    for (int i = 0; i < 2; i++) a[i] = strata_hip::strata_ld_wmma_i8((const signed char*)(xa + (g * TB + bm + 16 * i + l16) * PS + 4 * h) + k0);
#pragma unroll
                    for (int i = 0; i < 2; i++)
#pragma unroll
                        for (int j = 0; j < 4; j++) c[i][j] = strata_hip::strata_wmma_f8(a[i], b[j], c[i][j]);
                }
            }
        }
        __syncthreads();
    }
    if (bm >= cnt) return;
    // Each 16 x 16 sum through the warp's 1 KB of the (now free) X buffer, so that a thread holds 8 adjacent values of a
    // row: scaled, the squared ReLU applied (act 1), stored as 8 halves (act 1) or floats in one go.
    const int rr = lane >> 1, cc = 8 * (lane & 1);
    float* so = (float*)xa + w * 256;
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
#pragma unroll
            for (int q = 0; q < 8; q++) so[STRATA_WMMA_ROW(lane, q) * 16 + l16] = c[i][j][q];
            asm volatile("" ::: "memory");
            __syncwarp();
            asm volatile("" ::: "memory");
            const int r = bm + 16 * i + rr, nl = bn + 16 * j + cc, n = n0 + nl;
            float v[8];
#pragma unroll
            for (int q = 0; q < 8; q++) v[q] = so[rr * 16 + cc + q];
            asm volatile("" ::: "memory");
            __syncwarp();
            asm volatile("" ::: "memory");
            if (r >= cnt || n >= rows) continue;
#pragma unroll
            for (int q = 0; q < 8; q++) {
                v[q] *= rsc[r] * wsc[nl + q];
                if (act) {
                    if (lim > 0.0f) v[q] = lim * tanhf(v[q] / lim);
                    v[q] = fmaxf(v[q], 0.0f);
                    v[q] *= v[q];
                }
            }
            const size_t o = (size_t)(m0 + r) * ys + n;
            if (act) *(uint4*)((u16*)y + o) = make_uint4(h2pack(v[0], v[1]), h2pack(v[2], v[3]), h2pack(v[4], v[5]), h2pack(v[6], v[7]));
            else { ((float4*)(y + o))[0] = make_float4(v[0], v[1], v[2], v[3]); ((float4*)(y + o))[1] = make_float4(v[4], v[5], v[6], v[7]); }
        }
}
extern "C" __global__ void moe_f8(const GemmTile* tiles, const u8* x, const float* s, const int* xrow, float* y, int xs, int ys, int rows,
                                  int nk, int act, float lim) { moef8_t<128, false>(tiles, x, s, xrow, y, xs, ys, rows, nk, act, lim); }
// Tiles of up to 256 rows: the weights decoded once for twice the rows.
extern "C" __global__ void moe_f8_256(const GemmTile* tiles, const u8* x, const float* s, const int* xrow, float* y, int xs, int ys, int rows,
                                      int nk, int act, float lim) { moef8_t<256, false>(tiles, x, s, xrow, y, xs, ys, rows, nk, act, lim); }
// The same bits from weights by column.
extern "C" __global__ void moe_f8_col(const GemmTile* tiles, const u8* x, const float* s, const int* xrow, float* y, int xs, int ys, int rows,
                                      int nk, int act, float lim) { moef8_t<128, true>(tiles, x, s, xrow, y, xs, ys, rows, nk, act, lim); }
extern "C" __global__ void moe_f8_256_col(const GemmTile* tiles, const u8* x, const float* s, const int* xrow, float* y, int xs, int ys, int rows,
                                          int nk, int act, float lim) { moef8_t<256, true>(tiles, x, s, xrow, y, xs, ys, rows, nk, act, lim); }
#endif

#if !STRATA_HIP
// One block per head. The frequency table is shared by every layer in a graph.
extern "C" __global__ void rope_neox_qk(float* q, float* k, int hd, int nh, int nkv, int nr, const float* gate, float* packed,
                                        const int* step, float base, const double* fr) {
    int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    float* x = h < nh ? q + (size_t)(t * nh + h) * hd : k + (size_t)(t * nkv + h - nh) * hd;
    // Pack the independent gate into the layout already consumed by attn_merge.
    if (h < nh) {
        int row = t * nh + h;
        for (int d = i; d < hd; d += blockDim.x)
            packed[(2 * row + 1) * hd + d] = gate[row * hd + d];
    }
    double theta = (double)(step[0] + t) * (fr ? fr[i] : rope_f(base, i, nr));
    float a = x[i], b = x[i + nr / 2], s = (float)sin(theta), c = (float)cos(theta);
    x[i] = a * c - b * s;
    x[i + nr / 2] = a * s + b * c;
}

// Prequantized Q8_32 input. Keep the same per-lane superblock order and warp reduction.
#define CPM_MV(NAME,T,SBB,ROWS,COLS,NR,XG) \
extern "C" __global__ void NAME(const u8* w, const int* ids, long long stride, float* y, \
                                long long w2, long long y2, const signed char* xq) { \
    int k = blockIdx.y, e = ids[k], t = k / XG; \
    if (e < 0) return; \
    int row = blockIdx.x * (4 * NR) + threadIdx.x / 32; \
    constexpr int rb = COLS / 256 * SBB; \
    const u8* we = w + e * stride + blockIdx.z * w2 + row * rb; \
    float* out = (float*)((char*)y + blockIdx.z * y2) + k * ROWS; \
    const float* scales = (const float*)(xq + (16 / XG) * COLS) + t * (COLS / 32); \
    gemv_rows_q<T, SBB, false, QS<T>, NR>(we, rb, 4, xq + t * COLS, scales, out, row, COLS); \
}
CPM_MV(cpm_gu, 12, 144, 512, 2048, 2, 16)
CPM_MV(cpm_d4, 12, 144, 2048, 512, 4, 1)
CPM_MV(cpm_d6, 14, 210, 2048, 512, 4, 1)
#undef CPM_MV

// One grid for the four projections. The small K/V matrices occupy just
// their own rows, even when V is quantized differently from the others.
extern "C" __global__ void cpm_qkvg(const u8* q, const u8* k, const u8* v, const u8* gate,
                                  float* qo, float* ko, float* vo, float* go, const signed char* xq, int v6) {
    int r = blockIdx.x * 4 + threadIdx.x / 32;
    const float* d = (const float*)(xq + 2048);
    if (r >= 8448 && v6) {
        r -= 8448;
        gemv_row_q<14, 210, false>(v + r * (8 * 210), xq, d, vo, r, 2048);
        return;
    }
    const u8* w;
    float* out;
    if (r < 4096) { w = q; out = qo; }
    else if (r < 8192) { w = gate; out = go; r -= 4096; }
    else if (r < 8448) { w = k; out = ko; r -= 8192; }
    else { w = v; out = vo; r -= 8448; }
    gemv_row_q<12, 144, false>(w + r * (8 * 144), xq, d, out, r, 2048);
}

extern "C" __global__ void cpm_out(const u8* w, const signed char* xq, float* y, float scale) {
    int r = blockIdx.x * 4 + threadIdx.x / 32;
    gemv_row_q<12, 144, false>(w + r * (16 * 144), xq, (const float*)(xq + 4096), y, r, 4096, scale);
}
#endif
