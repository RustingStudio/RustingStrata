// One subgroup routes one token: softmax over the n <= 32 * R logits at p[b ..] (lane holds i = lane + 32 r), top-k
// (ties to the lower index), renormalized weights. Lane j < k gets the j-th expert's id and weight.
// R = ceil(n / 32): the host passes 8 for up to 256 experts, which halves the registers the loops below hold (16 = up to 512).
layout(constant_id = 1) const uint R = 16;
// PRECISE: Mellum-aligned FP64 (or double-float without shaderFloat64) softmax sum/reciprocal, top-k sum, `-inf` guard, and IEEE division.
layout(constant_id = 2) const bool PRECISE = false;

#ifdef NO_FP64
vec2 warp_sum_precise(vec2 v) {
    for (uint o = 16; o > 0; o >>= 1) {
        vec2 other = vec2(subgroupShuffleXor(v.x, o), subgroupShuffleXor(v.y, o));
        v = df_add(v, other);
    }
    return v;
}
float rcp_precise(vec2 s) {
    float q0 = fdiv(1.0, s.x);
    vec2 r = df_add(vec2(1.0, 0.0), -df_mulf(s, q0));
    return df_add(vec2(q0, 0.0), df_mulf(r, q0)).x;
}
#else
double warp_sum_precise(double v) {
    for (uint o = 16; o > 0; o >>= 1) {
        uvec2 u = unpackDouble2x32(v);
        v += packDouble2x32(uvec2(subgroupShuffleXor(u.x, o), subgroupShuffleXor(u.y, o)));
    }
    return v;
}
float rcp_precise(double s) { return float(1.0LF / s); }
#endif

void topk_pick(float v[R], uint n, uint k, float extra_scale, uint lane, out int id, out float w) {
    float sum = 0.0, mine = 0.0;
#ifdef NO_FP64
    vec2 sum_p = vec2(0.0, 0.0);
#else
    double sum_p = 0.0LF;
#endif
    id = 0;
    // v >= 0, so its bits order like it; key = bits + 1 leaves 0 for "none" (also for the lanes past n). A taken element's key is
    // cleared. Max key, then the lowest index of it: the lowest r of the lane with the key, then the lowest lane.
    uint key[R];
    [[unroll]] for (uint r = 0; r < R; r++) key[r] = lane + 32 * r < n ? floatBitsToUint(v[r]) + 1 : 0;
    for (uint j = 0; j < k; j++) {
        uint bk = 0;
        [[unroll]] for (uint r = 0; r < R; r++) bk = max(bk, key[r]);
        uint mk = warp_max_uint(bk), bi = 0xffffffffu;
        if (mk != 0) { [[unroll]] for (uint r = R; r > 0; r--) if (key[r - 1] == mk) bi = lane + 32 * (r - 1); }
        bi = warp_min_uint(bi);
        float bv = uintBitsToFloat(mk - 1);
        if ((bi & 31) == lane) { [[unroll]] for (uint r = 0; r < R; r++) if (r == (bi >> 5)) key[r] = 0; }
        if (lane == j) { id = int(bi); mine = bv; }
        if (PRECISE) {
#ifdef NO_FP64
            sum_p = df_add(sum_p, vec2(bv, 0.0));
#else
            sum_p += double(bv);
#endif
        } else {
            sum += bv;
        }
    }
    if (PRECISE) {
#ifdef NO_FP64
        float sum_f = sum_p.x;
#else
        float sum_f = float(sum_p);
#endif
        float divisor = max(sum_f, 6.103515625e-5);
        w = fdiv(mine, divisor);
        if (extra_scale != 0.0 && extra_scale != 1.0) w *= extra_scale;
    } else {
        float scale = fdiv(1.0, max(sum, 6.103515625e-5));
        if (extra_scale != 0.0) scale *= extra_scale;
        w = mine * scale;
    }
}

void topk(F32 p, uint b, uint n, uint k, float extra_scale, uint lane, out int id, out float w, uint sigmoid) {
    float v[R];
    [[unroll]] for (uint r = 0; r < R; r++) { uint i = lane + 32 * r; v[r] = i < n ? p.v[b + i] : -1.0 / 0.0; }
    if (sigmoid != 0) {
        [[unroll]] for (uint r = 0; r < R; r++) v[r] = fdiv(1.0, 1.0 + expf_(-v[r]));
    } else {
        float m = -1.0 / 0.0;
        [[unroll]] for (uint r = 0; r < R; r++) m = max(m, v[r]);
        m = warp_max(m);
        if (PRECISE) {
            if (isinf(m) && m < 0.0) {
                [[unroll]] for (uint r = 0; r < R; r++) v[r] = 0.0;
            } else {
#ifdef NO_FP64
                vec2 s = vec2(0.0, 0.0);
                [[unroll]] for (uint r = 0; r < R; r++) if (lane + 32 * r < n) { v[r] = expf_(v[r] - m); s = df_add(s, vec2(v[r], 0.0)); }
#else
                double s = 0.0LF;
                [[unroll]] for (uint r = 0; r < R; r++) if (lane + 32 * r < n) { v[r] = expf_(v[r] - m); s += double(v[r]); }
#endif
                float inv = rcp_precise(warp_sum_precise(s));
                [[unroll]] for (uint r = 0; r < R; r++) v[r] *= inv;
            }
        } else {
            float s = 0.0;
            [[unroll]] for (uint r = 0; r < R; r++) if (lane + 32 * r < n) { v[r] = expf_(v[r] - m); s += v[r]; }
            s = warp_sum(s);
            [[unroll]] for (uint r = 0; r < R; r++) v[r] = fdiv(v[r], s);
        }
    }
    topk_pick(v, n, k, extra_scale, lane, id, w);
}
