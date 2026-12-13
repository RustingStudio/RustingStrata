// One subgroup routes one token: softmax over the n <= 32 * R logits at p[b ..] (lane holds i = lane + 32 r), top-k
// (ties to the lower index), renormalized weights. Lane j < k gets the j-th expert's id and weight.
// R = ceil(n / 32): the host passes 8 for up to 256 experts, which halves the registers the loops below hold (16 = up to 512).
layout(constant_id = 1) const uint R = 16;
void topk_pick(float v[R], uint n, uint k, float extra_scale, uint lane, out int id, out float w) {
    float sum = 0.0, mine = 0.0;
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
        sum += bv;
    }
    float scale = fdiv(1.0, max(sum, 6.103515625e-5));
    if (extra_scale != 0.0) scale *= extra_scale;
    w = mine * scale;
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
        float s = 0.0;
        [[unroll]] for (uint r = 0; r < R; r++) if (lane + 32 * r < n) { v[r] = expf_(v[r] - m); s += v[r]; }
        s = warp_sum(s);
        [[unroll]] for (uint r = 0; r < R; r++) v[r] = fdiv(v[r], s);
    }
    topk_pick(v, n, k, extra_scale, lane, id, w);
}
