// KV cache store/load helpers for all 7 KV formats:
// 0 = F16, 1 = Q8_0, 2 = Q4_0, 3 = Q2, 4 = Turbo4, 5 = Turbo3, 6 = Turbo2.

inline float warp_min_val(float v) {
    v = min(v, simd_shuffle_xor(v, 16u));
    v = min(v, simd_shuffle_xor(v, 8u));
    v = min(v, simd_shuffle_xor(v, 4u));
    v = min(v, simd_shuffle_xor(v, 2u));
    v = min(v, simd_shuffle_xor(v, 1u));
    return v;
}

inline float tq_flip(float x, uint b) {
    return as_type<float>(as_type<uint>(x) ^ (b << 31));
}

inline uint tq_sw(uint lane, bool inv) {
    uint i = lane >> 3u;
    if (inv) {
        return (i == 0u) ? 0x16ACEE90u : (i == 1u) ? 0x3F628FDCu : (i == 2u) ? 0xB7A5357Au : 0xBEA56562u;
    }
    return (i == 0u) ? 0xE46A0359u : (i == 1u) ? 0x42F85949u : (i == 2u) ? 0xA4C63BBBu : 0x49F250A9u;
}

inline uint tq_sw64(uint lane, bool inv) {
    uint i = lane >> 4u;
    return inv ? ((i == 0u) ? 0x16ACEE90u : 0x3F628FDCu) : ((i == 0u) ? 0xE46A0359u : 0x42F85949u);
}

// 128-element signed Walsh-Hadamard Transform across one 32-lane simdgroup (4 dims/lane).
inline float4 tq_wht4(float4 vin, uint lane, bool inv) {
    float4 v = vin;
    uint a = (tq_sw(lane, inv) >> (4u * (lane & 7u))) & 15u;
    v.x = tq_flip(v.x, a & 1u);
    v.y = tq_flip(v.y, (a >> 1u) & 1u);
    v.z = tq_flip(v.z, (a >> 2u) & 1u);
    v.w = tq_flip(v.w, (a >> 3u) & 1u);
    {
        float x = v.x, y = v.y; v.x = x + y; v.y = x - y;
        float z = v.z, w = v.w; v.z = z + w; v.w = z - w;
    }
    {
        float x = v.x, z = v.z; v.x = x + z; v.z = x - z;
        float y = v.y, w = v.w; v.y = y + w; v.w = y - w;
    }
    for (uint m = 1u; m <= 16u; m <<= 1u) {
        float4 p = float4(
            simd_shuffle_xor(v.x, m),
            simd_shuffle_xor(v.y, m),
            simd_shuffle_xor(v.z, m),
            simd_shuffle_xor(v.w, m)
        );
        bool hi = (lane & m) != 0u;
        v = hi ? (p - v) : (v + p);
    }
    uint b = (tq_sw(lane, !inv) >> (4u * (lane & 7u))) & 15u;
    v *= 0.08838834764831845f; // 1 / sqrt(128)
    v.x = tq_flip(v.x, b & 1u);
    v.y = tq_flip(v.y, (b >> 1u) & 1u);
    v.z = tq_flip(v.z, (b >> 2u) & 1u);
    v.w = tq_flip(v.w, (b >> 3u) & 1u);
    return v;
}

inline float2 tq_wht2(float2 vin, uint lane, bool inv) {
    float2 v = vin;
    uint a = (tq_sw64(lane, inv) >> ((2u * lane) & 31u)) & 3u;
    v.x = tq_flip(v.x, a & 1u);
    v.y = tq_flip(v.y, (a >> 1u) & 1u);
    {
        float x = v.x, y = v.y; v.x = x + y; v.y = x - y;
    }
    for (uint m = 1u; m <= 16u; m <<= 1u) {
        float2 p = float2(simd_shuffle_xor(v.x, m), simd_shuffle_xor(v.y, m));
        bool hi = (lane & m) != 0u;
        v = hi ? (p - v) : (v + p);
    }
    uint b = (tq_sw64(lane, !inv) >> ((2u * lane) & 31u)) & 3u;
    v *= 0.125f; // 1 / sqrt(64)
    v.x = tq_flip(v.x, b & 1u);
    v.y = tq_flip(v.y, (b >> 1u) & 1u);
    return v;
}

inline int tq_q4(float v) {
    int q = 0;
    q += int(v >= -0.212203f); q += int(v >= -0.162947f); q += int(v >= -0.127026f);
    q += int(v >= -0.097164f); q += int(v >= -0.070671f); q += int(v >= -0.046174f);
    q += int(v >= -0.022824f); q += int(v >= 0.0f);
    q += int(v >=  0.022824f); q += int(v >=  0.046174f); q += int(v >=  0.070671f);
    q += int(v >=  0.097164f); q += int(v >=  0.127026f); q += int(v >=  0.162947f);
    q += int(v >=  0.212203f);
    return q;
}

inline int tq_q3(float v) {
    int q = 0;
    q += int(v >= -0.154496f); q += int(v >= -0.092804f); q += int(v >= -0.044243f);
    q += int(v >=  0.0f);      q += int(v >=  0.044243f); q += int(v >=  0.092804f);
    q += int(v >=  0.154496f);
    return q;
}

inline int tq_q2(float v) {
    return int(v >= -0.086728f) + int(v >= 0.0f) + int(v >= 0.086728f);
}

inline float tq_mag4(uint k) {
    return (k == 0u) ? 0.011349f : (k == 1u) ? 0.034299f : (k == 2u) ? 0.058050f : (k == 3u) ? 0.083292f :
           (k == 4u) ? 0.111036f : (k == 5u) ? 0.143016f : (k == 6u) ? 0.182877f : 0.241529f;
}

inline float tq_mag3(uint k) {
    return (k == 0u) ? 0.021663f : (k == 1u) ? 0.066822f : (k == 2u) ? 0.118786f : 0.190207f;
}

inline float tq_c4(int q) {
    bool p = q >= 8;
    float m = tq_mag4(p ? uint(q - 8) : uint(7 - q));
    return p ? m : -m;
}

inline float tq_c3(int q) {
    bool p = q >= 4;
    float m = tq_mag3(p ? uint(q - 4) : uint(3 - q));
    return p ? m : -m;
}

inline float tq_c2(int q) {
    float m = (q == 0 || q == 3) ? 0.133462f : 0.039994f;
    return (q >= 2) ? m : -m;
}

inline int tq_nearest(uint bits, float v) {
    return (bits == 3u) ? tq_q3(v) : ((bits == 2u) ? tq_q2(v) : tq_q4(v));
}

inline float tq_centroid(uint bits, int q) {
    return (bits == 3u) ? tq_c3(q) : ((bits == 2u) ? tq_c2(q) : tq_c4(q));
}

inline uint tq_bits_for_mode(uint mode) {
    return (mode == 5u) ? 3u : ((mode == 6u) ? 2u : 4u);
}

inline float tq_group_reduce(float cs, uint tid, uint slot, threadgroup float* tq_red) {
    float v = simd_sum(cs);
    uint lane = tid & 31u;
    uint w = (tid & 127u) >> 5u;
    if (lane == 0u) tq_red[4u * slot + w] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = (lane < 4u) ? tq_red[4u * slot + lane] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(t);
}

inline void tq_put(
    device uint16_t* c,
    uint64_t e,
    uint hd,
    float x,
    float norm,
    bool valid,
    uint bits,
    uint tid,
    uint slot,
    threadgroup float* tq_red)
{
    float qnorm = norm;
    if (bits == 3u) {
        uint gw = (hd >= 128u) ? 128u : hd;
        qnorm = norm * sqrt(128.0f / float(gw));
    }
    int q = tq_nearest(bits, (qnorm > 0.0f) ? (x / qnorm) : 0.0f);
    uint64_t row_idx = e / uint64_t(hd);
    uint we = uint(e - row_idx * uint64_t(hd));
    uint g = we >> 7u, w = we & 127u;
    float cen = tq_centroid(bits, q);
    float recon = sqrt(tq_group_reduce(valid ? (cen * cen) : 0.0f, tid, slot, tq_red));
    if (bits == 3u) {
        uint mag = uint(q & 3), sign = uint(q >> 2);
        uint64_t r = row_idx * uint64_t(3u * hd / 8u + 2u * ((hd + 127u) / 128u));
        uint m4 = mag
            | (simd_shuffle_xor(mag, 1u) << 2)
            | (simd_shuffle_xor(mag, 2u) << 4)
            | (simd_shuffle_xor(mag, 3u) << 6);
        uint s8 = sign
            | (simd_shuffle_xor(sign, 1u) << 1)
            | (simd_shuffle_xor(sign, 2u) << 2)
            | (simd_shuffle_xor(sign, 3u) << 3)
            | (simd_shuffle_xor(sign, 4u) << 4)
            | (simd_shuffle_xor(sign, 5u) << 5)
            | (simd_shuffle_xor(sign, 6u) << 6)
            | (simd_shuffle_xor(sign, 7u) << 7);
        if (valid && (we & 3u) == 0u) ((device uint8_t*)c)[r + uint64_t(we >> 2)] = uint8_t(m4);
        if (valid && (we & 7u) == 0u) ((device uint8_t*)c)[r + uint64_t(hd >> 2) + uint64_t(we >> 3)] = uint8_t(s8);
        if (valid && w == 0u) c[(r + uint64_t(3u * hd / 8u)) / 2ul + uint64_t(g)] = f2h(norm / max(recon, 1e-6f));
        return;
    }
    uint nib = uint(q);
    uint pair = nib | (simd_shuffle_xor(nib, 1u) << 4);
    uint64_t r = row_idx * uint64_t(hd / 2u + hd / 16u);
    if (valid && (we & 1u) == 0u) ((device uint8_t*)c)[r + uint64_t(we >> 1)] = uint8_t(pair);
    if (valid && w == 0u) c[(r + uint64_t(hd / 2u)) / 2ul + uint64_t(g)] = f2h(norm / max(recon, 1e-6f));
}

inline void kv_put_ex(
    device uint16_t* c,
    uint64_t e,
    uint hd,
    float x,
    float norm,
    bool valid,
    uint mode,
    uint tid,
    uint slot,
    threadgroup float* tq_red)
{
    if (mode >= 4u) {
        tq_put(c, e, hd, x, norm, valid, tq_bits_for_mode(mode), tid, slot, tq_red);
        return;
    }
    if (mode == 0u) {
        if (valid) c[e] = f2h(x);
        return;
    }
    if (mode == 3u) {
        uint16_t mnh = f2h(warp_min_val(x));
        float mn = h2f(mnh);
        float mx = warp_max_val(x);
        uint16_t dh = f2h(max(0.0f, mx - mn) / 3.0f);
        float d = h2f(dh);
        float y = (d == 0.0f) ? 0.0f : ((x - mn) / d);
        float qf = trunc(y);
        if (abs(y - qf) >= 0.5f) qf += (y >= 0.0f ? 1.0f : -1.0f);
        uint uq = uint(clamp(int(qf), 0, 3));
        uint packed = uq
            | (simd_shuffle_xor(uq, 1u) << 2)
            | (simd_shuffle_xor(uq, 2u) << 4)
            | (simd_shuffle_xor(uq, 3u) << 6);
        if (valid) {
            uint64_t row_idx = e / uint64_t(hd);
            uint w = uint(e - row_idx * uint64_t(hd));
            uint64_t r = row_idx * uint64_t(3u * hd / 8u);
            if ((w & 3u) == 0u) ((device uint8_t*)c)[r + uint64_t(w >> 2)] = uint8_t(packed);
            if ((w & 31u) == 0u) {
                c[(r + uint64_t(hd / 4u)) / 2ul + uint64_t(w >> 5)] = dh;
                c[(r + uint64_t(hd / 4u + hd / 16u)) / 2ul + uint64_t(w >> 5)] = mnh;
            }
        }
        return;
    }
    if (mode == 2u) {
        float d = warp_max_val(abs(x)) / 7.0f;
        float y = (d == 0.0f) ? 0.0f : (x / d);
        float qf = trunc(y);
        if (abs(y - qf) >= 0.5f) qf += (y >= 0.0f ? 1.0f : -1.0f);
        uint nib = uint(clamp(int(qf), -7, 7) + 8);
        uint pair = nib | (simd_shuffle_xor(nib, 1u) << 4);
        if (valid) {
            uint64_t row_idx = e / uint64_t(hd);
            uint w = uint(e - row_idx * uint64_t(hd));
            uint64_t r = row_idx * uint64_t(hd / 2u + hd / 16u);
            if ((w & 1u) == 0u) ((device uint8_t*)c)[r + uint64_t(w >> 1)] = uint8_t(pair);
            if ((w & 31u) == 0u) c[(r + uint64_t(hd / 2u)) / 2ul + uint64_t(w >> 5)] = f2h(d);
        }
        return;
    }
    // Mode 1 (Q8_0)
    float d = warp_max_val(abs(x)) / 127.0f;
    float y = (d == 0.0f) ? 0.0f : (x / d);
    float q = trunc(y);
    if (abs(y - q) >= 0.5f) q += (y >= 0.0f ? 1.0f : -1.0f);
    if (valid) {
        uint64_t row_idx = e / uint64_t(hd);
        uint w = uint(e - row_idx * uint64_t(hd));
        uint64_t r = row_idx * uint64_t(hd + hd / 16u);
        ((device uint8_t*)c)[r + uint64_t(w)] = uint8_t(int(q) & 255);
        if ((w & 31u) == 0u) c[(r + uint64_t(hd)) / 2ul + uint64_t(w >> 5)] = f2h(d);
    }
}

inline float ldkv(const device uint16_t* c, uint64_t off, uint hd, uint mode) {
    if (mode == 0u) return h2f(c[off]);
    if (mode >= 4u) {
        uint bits = tq_bits_for_mode(mode);
        uint64_t row_idx = off / uint64_t(hd);
        uint we = uint(off - row_idx * uint64_t(hd));
        if (bits == 3u) {
            uint64_t r = row_idx * uint64_t(3u * hd / 8u + 2u * ((hd + 127u) / 128u));
            float norm = h2f(c[(r + uint64_t(3u * hd / 8u)) / 2ul + uint64_t(we >> 7u)]);
            uint m = (uint(((const device uint8_t*)c)[r + uint64_t(we >> 2)]) >> (2u * (we & 3u))) & 3u;
            uint s = (uint(((const device uint8_t*)c)[r + uint64_t(hd >> 2) + uint64_t(we >> 3)]) >> (we & 7u)) & 1u;
            return float(half(tq_centroid(3u, int(m | (s << 2u))) * norm));
        }
        uint64_t r = row_idx * uint64_t(hd / 2u + hd / 16u);
        float norm = h2f(c[(r + uint64_t(hd / 2u)) / 2ul + uint64_t(we >> 7u)]);
        uint b = uint(((const device uint8_t*)c)[r + uint64_t(we >> 1)]);
        int q = int(((we & 1u) == 0u) ? (b & 15u) : (b >> 4));
        return float(half(tq_centroid(bits, q) * norm));
    }
    if (mode == 3u) {
        uint64_t row_idx = off / uint64_t(hd);
        uint w = uint(off - row_idx * uint64_t(hd));
        uint64_t r = row_idx * uint64_t(3u * hd / 8u);
        uint b = uint(((const device uint8_t*)c)[r + uint64_t(w >> 2)]);
        float d = h2f(c[(r + uint64_t(hd / 4u)) / 2ul + uint64_t(w >> 5)]);
        float mn = h2f(c[(r + uint64_t(hd / 4u + hd / 16u)) / 2ul + uint64_t(w >> 5)]);
        uint q = (b >> (2u * (w & 3u))) & 3u;
        return float(half(fma(float(q), d, mn)));
    }
    if (mode == 2u) {
        uint64_t row_idx = off / uint64_t(hd);
        uint w = uint(off - row_idx * uint64_t(hd));
        uint64_t r = row_idx * uint64_t(hd / 2u + hd / 16u);
        uint b = uint(((const device uint8_t*)c)[r + uint64_t(w >> 1)]);
        float d = h2f(c[(r + uint64_t(hd / 2u)) / 2ul + uint64_t(w >> 5)]);
        int q = int(((w & 1u) == 0u) ? (b & 15u) : (b >> 4)) - 8;
        return float(half(float(q) * d));
    }
    // Mode 1 (Q8_0)
    uint64_t row_idx = off / uint64_t(hd);
    uint w = uint(off - row_idx * uint64_t(hd));
    uint64_t r = row_idx * uint64_t(hd + hd / 16u);
    float d = h2f(c[(r + uint64_t(hd)) / 2ul + uint64_t(w >> 5)]);
    int8_t q = ((const device int8_t*)c)[r + uint64_t(w)];
    return float(half(float(q) * d));
}
