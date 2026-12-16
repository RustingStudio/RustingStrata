#include <metal_stdlib>
using namespace metal;

inline float expf_(float x) {
    return (x < -104.0f) ? 0.0f : exp(x);
}

inline float fdiv(float a, float b) {
    return a / b;
}

inline float silu(float x) {
    return x / (1.0f + expf_(-x));
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf_(-x));
}

inline float softplus(float x) {
    if (x > 20.0f) return x;
    float e = expf_(x);
    return (e < 1e-6f) ? e : log(1.0f + e);
}

// IEEE-754 f32 -> f16 bits rounded to nearest even (matches half::f16::from_f32 bit-for-bit).
inline uint16_t f2h(float x) {
    uint b = as_type<uint>(x);
    uint s = (b >> 16) & 0x8000u;
    uint a = b & 0x7fffffffu;
    if (a > 0x7f800000u) return uint16_t(s | 0x7e00u);
    if (a >= 0x477ff000u) return uint16_t(s | 0x7c00u);
    if (a < 0x38800000u) return uint16_t(s | uint(rint(as_type<float>(a) * 16777216.0f)));
    uint r = a - 0x38000000u;
    return uint16_t(s | ((r + 0xfffu + ((r >> 13) & 1u)) >> 13));
}

inline float h2f(uint16_t bits) {
    return float(as_type<half>(bits));
}

inline float block_sum(float v, uint tid, threadgroup float* sm) {
    v = simd_sum(v);
    if ((tid & 31u) == 0u) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float s = (tid < 8u) ? sm[tid] : 0.0f;
        s = simd_sum(s);
        if (tid == 0u) sm[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm[0];
}

// Double-float (NO_FP64) sin/cos for RoPE (requires fast-math disabled in ops compile options).
inline float2 df_fast_sum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return float2(s, e);
}

inline float2 df_two_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return float2(s, e);
}

inline float2 df_split(float a) {
    float t = 4097.0f * a;
    float hi = t - (t - a);
    float lo = a - hi;
    return float2(hi, lo);
}

inline float2 df_two_prod(float a, float b) {
    float p = a * b;
    float2 sa = df_split(a);
    float2 sb = df_split(b);
    float e = ((sa.x * sb.x - p) + sa.x * sb.y + sa.y * sb.x) + sa.y * sb.y;
    return float2(p, e);
}

inline float2 df_add(float2 a, float2 b) {
    float2 s = df_two_sum(a.x, b.x);
    float e = s.y + (a.y + b.y);
    return df_fast_sum(s.x, e);
}

inline float2 df_mul(float2 a, float2 b) {
    float2 p = df_two_prod(a.x, b.x);
    float e = p.y + (a.x * b.y + a.y * b.x);
    return df_fast_sum(p.x, e);
}

inline float2 df_mulf(float2 a, float b) {
    float2 p = df_two_prod(a.x, b);
    float e = p.y + a.y * b;
    return df_fast_sum(p.x, e);
}

constant float PIO2_1 = 1.57079637f;
constant float PIO2_2 = -4.37113883e-08f;
constant float PIO2_3 = -1.71512451e-15f;
constant float2 ROPE_S[8] = {
    float2(0.166666672f, -4.96705388e-09f), float2(0.0500000007f, -7.45058071e-10f),
    float2(0.0238095243f, -4.43486942e-10f), float2(0.013888889f, -1.03480287e-10f),
    float2(0.0090909088f, 2.87863344e-10f), float2(0.00641025649f, -8.3580233e-11f),
    float2(0.00476190494f, -1.81829649e-10f), float2(0.0036764706f, -1.36959203e-11f)
};
constant float2 ROPE_C[8] = {
    float2(0.5f, 0.0f), float2(0.0833333358f, -2.48352694e-09f),
    float2(0.0333333351f, -1.73846881e-09f), float2(0.0178571437f, -7.982765e-10f),
    float2(0.0111111114f, -2.69048755e-10f), float2(0.0075757578f, -2.25775176e-10f),
    float2(0.00549450563f, -1.38163245e-10f), float2(0.00416666688f, -2.17308602e-10f)
};

inline void rope_cs(float pos, float2 ts, uint i, thread float& sn, thread float& cs) {
    float2 f = float2(1.0f, 0.0f), b = ts;
    for (uint e = i; e > 0u; e >>= 1u, b = df_mul(b, b)) {
        if ((e & 1u) != 0u) f = df_mul(f, b);
    }
    float2 theta = df_mulf(f, pos);
    float k = rint(theta.x * 0.63661977236758134f);
    float2 y = df_add(theta, -df_two_prod(k, PIO2_1));
    y = df_add(y, -df_two_prod(k, PIO2_2));
    float k3 = -k * PIO2_3;
    y = df_add(y, float2(k3, 0.0f));
    float2 y2 = df_mul(y, y);
    float2 s = float2(1.0f, 0.0f), c = float2(1.0f, 0.0f);
    for (int j = 8; j >= 1; --j) {
        s = df_add(float2(1.0f, 0.0f), -df_mul(df_mul(y2, ROPE_S[j - 1]), s));
        c = df_add(float2(1.0f, 0.0f), -df_mul(df_mul(y2, ROPE_C[j - 1]), c));
    }
    s = df_mul(s, y);
    int q = int(k) & 3;
    sn = (q == 0) ? s.x : (q == 1) ? c.x : (q == 2) ? -s.x : -c.x;
    cs = (q == 0) ? c.x : (q == 1) ? -s.x : (q == 2) ? -c.x : s.x;
}

// KV cache store/load (mode 0 = f16, mode 1 = q8)
inline float warp_max_val(float v) {
    v = max(v, simd_shuffle_xor(v, 16u));
    v = max(v, simd_shuffle_xor(v, 8u));
    v = max(v, simd_shuffle_xor(v, 4u));
    v = max(v, simd_shuffle_xor(v, 2u));
    v = max(v, simd_shuffle_xor(v, 1u));
    return v;
}

inline void kv_put(device uint16_t* c, uint e, uint hd, float x, uint mode) {
    if (mode == 0u) {
        c[e] = f2h(x);
        return;
    }
    // Mode 1 (Q8): warp-32 block, round half away from zero
    float d = warp_max_val(abs(x)) / 127.0f;
    float y = (d == 0.0f) ? 0.0f : (x / d);
    float q = trunc(y);
    if (abs(y - q) >= 0.5f) q += (y >= 0.0f ? 1.0f : -1.0f);
    uint w = e % hd;
    uint r = (e / hd) * (hd + hd / 16u);
    ((device uint8_t*)c)[r + w] = uint8_t(int(q) & 255);
    if ((w & 31u) == 0u) c[(r + hd) / 2u + (w >> 5)] = f2h(d);
}

inline float ldkv(const device uint16_t* c, uint off, uint hd, uint mode) {
    if (mode == 0u) return h2f(c[off]);
    uint w = off % hd;
    uint r = (off / hd) * (hd + hd / 16u);
    float d = h2f(c[(r + hd) / 2u + (w >> 5)]);
    int8_t q = ((const device int8_t*)c)[r + w];
    return float(half(float(q) * d));
}
