// NemoChonk and sparse-attention kernels for Metal (MSL 3.2).

inline float nemo_lsum8(float v) {
    v += simd_shuffle_xor(v, 1u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 4u);
    return v;
}

inline float nemo_block_sum_64(float v, uint tid, threadgroup float* sm) {
    v = simd_sum(v);
    if ((tid & 31u) == 0u) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = sm[0] + sm[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

inline float nemo_block_sum_128(float v, uint tid, threadgroup float* sm) {
    v = simd_sum(v);
    if ((tid & 31u) == 0u) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float s = (tid < 4u) ? sm[tid] : 0.0f;
        s = simd_sum(s);
        if (tid == 0u) sm[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm[0];
}

inline float nemo_block_max_256(float v, uint tid, threadgroup float* sm) {
    v = simd_max(v);
    if ((tid & 31u) == 0u) sm[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float s = (tid < 8u) ? sm[tid] : -INFINITY;
        s = simd_max(s);
        if (tid == 0u) sm[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm[0];
}

inline float nemo_r16(float x) {
    return h2f(f2h(x));
}

struct NemoReadArgs {
    uint64_t x_ptr;
    uint64_t w_ptr;
    uint64_t norm_ptr;
    uint64_t o_ptr;
    uint32_t n;
    float eps;
};

kernel void nemo_read_op(
    constant NemoReadArgs& a [[buffer(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint n = a.n;
    const device float* x = (const device float*)a.x_ptr + uint64_t(row) * 3ul * uint64_t(n);
    const device float* w = (const device float*)a.w_ptr;
    const device float* norm = (const device float*)a.norm_ptr;
    device float* o = (device float*)a.o_ptr + uint64_t(row) * uint64_t(n);
    float w0 = w[0], w1 = w[1], w2 = w[2];
    float s = 0.0f;
    for (uint i = tid; i < n; i += 256u) {
        float v = w0 * x[i] + w1 * x[n + i] + w2 * x[2u * n + i];
        s += v * v;
    }
    threadgroup float sm[8];
    float inv = rsqrt(block_sum(s, tid, sm) / float(n) + a.eps);
    for (uint i = tid; i < n; i += 256u) {
        float v = w0 * x[i] + w1 * x[n + i] + w2 * x[2u * n + i];
        o[i] = v * inv * norm[i];
    }
}

struct NemoWriteArgs {
    uint64_t x_ptr;
    uint64_t mix_ptr;
    uint64_t wr_ptr;
    uint64_t u_ptr;
    uint32_t n;
    uint32_t _pad;
};

kernel void nemo_write_op(
    constant NemoWriteArgs& a [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint e = gid.x;
    uint n = a.n;
    if (e >= n) return;
    uint row = gid.y;
    device float* x = (device float*)a.x_ptr + uint64_t(row) * 3ul * uint64_t(n);
    const device float* mix = (const device float*)a.mix_ptr;
    const device float* wr = (const device float*)a.wr_ptr;
    const device float* u = (const device float*)a.u_ptr + uint64_t(row) * uint64_t(n);
    float old0 = x[e], old1 = x[n + e], old2 = x[2u * n + e], uu = u[e];
    for (uint o = 0u; o < 3u; ++o) {
        float m = mix[o * 3u] * old0 + mix[o * 3u + 1u] * old1 + mix[o * 3u + 2u] * old2;
        x[o * n + e] = m + wr[o] * uu;
    }
}

struct NemoKvArgs {
    uint64_t k_ptr;
    uint64_t v_ptr;
    uint64_t ik_ptr;
    uint64_t nw_ptr;
    uint64_t nb_ptr;
    uint64_t kc_ptr;
    uint64_t vc_ptr;
    uint64_t ic_ptr;
    uint32_t pos;
    uint32_t hd;
    uint32_t id;
    float eps;
};

kernel void nemo_kv_op(
    constant NemoKvArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]])
{
    const device float* k = (const device float*)a.k_ptr;
    const device float* v = (const device float*)a.v_ptr;
    const device float* ik = (const device float*)a.ik_ptr;
    const device float* nw = (const device float*)a.nw_ptr;
    const device float* nb = (const device float*)a.nb_ptr;
    device float* kc = (device float*)a.kc_ptr + uint64_t(a.pos) * uint64_t(a.hd);
    device float* vc = (device float*)a.vc_ptr + uint64_t(a.pos) * uint64_t(a.hd);
    device float* ic = (device float*)a.ic_ptr + uint64_t(a.pos) * uint64_t(a.id);
    for (uint i = tid; i < a.hd; i += 256u) {
        kc[i] = nemo_r16(k[i]);
        vc[i] = nemo_r16(v[i]);
    }
    threadgroup float sm[8];
    float x = (tid < a.id) ? ik[tid] : 0.0f;
    float mean = block_sum(x, tid, sm) / float(a.id);
    float d = (tid < a.id) ? (x - mean) : 0.0f;
    float inv = rsqrt(block_sum(d * d, tid, sm) / float(a.id) + a.eps);
    if (tid < a.id) {
        ic[tid] = nemo_r16(d * inv * nw[tid] + nb[tid]);
    }
}

struct NemoAttnArgs {
    uint64_t q_ptr;
    uint64_t kc_ptr;
    uint64_t vc_ptr;
    uint64_t o_ptr;
    uint32_t p0;
    uint32_t nh;
    uint32_t hd;
    float scale;
};

// Handles both nemo_attn (p0 = n-1, nt = 1) and nemo_attn_chunk (causal over 0..=p0+t).
// One threadgroup (256 threads) per (head, token). Supports arbitrary key counts via online softmax.
kernel void nemo_attn_op(
    constant NemoAttnArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    uint n = a.p0 + t + 1u;
    uint hd = a.hd;
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    uint64_t qa = (uint64_t(t) * uint64_t(a.nh) + h) * uint64_t(hd);
    const device float* qh = (const device float*)a.q_ptr + qa;
    const device float* kc = (const device float*)a.kc_ptr;
    const device float* vc = (const device float*)a.vc_ptr;
    device float* o = (device float*)a.o_ptr + qa;

    threadgroup float sc_tile[256];
    threadgroup float sm[8];
    float m = -INFINITY;
    float z = 0.0f;
    float acc = 0.0f;
    // Process keys in tiles of 256 so arbitrary sequence lengths work with minimal threadgroup memory.
    for (uint j0 = 0u; j0 < n; j0 += 256u) {
        uint cnt = min(256u, n - j0);
        for (uint jj = warp; jj < cnt; jj += 8u) {
            uint j = j0 + jj;
            float s = 0.0f;
            for (uint e = lane; e < hd; e += 32u) {
                s += qh[e] * kc[uint64_t(j) * uint64_t(hd) + e];
            }
            s = simd_sum(s);
            if (lane == 0u) sc_tile[jj] = s * a.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sv = (tid < cnt) ? sc_tile[tid] : -INFINITY;
        float tile_m = nemo_block_max_256(sv, tid, sm);
        float new_m = max(m, tile_m);
        float alpha = (m == -INFINITY) ? 0.0f : expf_(m - new_m);
        float ev = (tid < cnt) ? expf_(sv - new_m) : 0.0f;
        float tile_z = block_sum(ev, tid, sm);
        sc_tile[tid] = ev;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < hd) {
            float v_acc = 0.0f;
            for (uint jj = 0u; jj < cnt; ++jj) {
                v_acc += sc_tile[jj] * vc[uint64_t(j0 + jj) * uint64_t(hd) + tid];
            }
            acc = acc * alpha + v_acc;
        }
        z = z * alpha + tile_z;
        m = new_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < hd) {
        o[tid] = (z > 0.0f) ? (acc / z) : 0.0f;
    }
}

struct NemoGdpArgs {
    uint64_t mixed_ptr;
    uint64_t al_ptr;
    uint64_t be_ptr;
    uint64_t gt_ptr;
    uint64_t dtb_ptr;
    uint64_t a_ptr;
    uint64_t norm_ptr;
    uint64_t state_ptr;
    uint64_t o_ptr;
    uint32_t h;
    uint32_t dk;
    uint32_t dv;
    uint32_t r;
    float scale;
    float eps;
    float dmin;
    int32_t has_min;
};

kernel void nemo_gdp_op(
    constant NemoGdpArgs& p [[buffer(0)]],
    uint hd [[threadgroup_position_in_grid]],
    uint j [[thread_index_in_threadgroup]])
{
    threadgroup float qs[128];
    threadgroup float ks[3][128];
    threadgroup float sm[2];
    const device float* mixed = (const device float*)p.mixed_ptr;
    const device float* al = (const device float*)p.al_ptr;
    const device float* be = (const device float*)p.be_ptr;
    const device float* gt = (const device float*)p.gt_ptr;
    const device float* dtb = (const device float*)p.dtb_ptr;
    const device float* a = (const device float*)p.a_ptr;
    const device float* norm = (const device float*)p.norm_ptr;
    device float* state = (device float*)p.state_ptr;
    device float* o = (device float*)p.o_ptr;

    uint h = p.h, dk = p.dk, dv = p.dv, r = p.r;
    for (uint v = 0u; v <= r; ++v) {
        float s = 0.0f;
        uint base = (v == 0u) ? (hd * dk) : (h * dk + (v - 1u) * h * dk + hd * dk);
        for (uint i = j; i < dk; i += 64u) {
            float x = mixed[base + i];
            s += x * x;
        }
        float inv = rsqrt(nemo_block_sum_64(s, j, sm) + 1e-6f);
        for (uint i = j; i < dk; i += 64u) {
            float x = mixed[base + i] * inv;
            if (v == 0u) qs[i] = x;
            else ks[v - 1u][i] = x;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = softplus(al[hd] + dtb[hd]) * a[hd];
    if (p.has_min != 0) g = clamp(g, p.dmin, 0.0f);
    float e = expf_(g);
    bool on = j < dv;
    uint64_t row = (uint64_t(hd) * uint64_t(dv) + (on ? j : 0u)) * uint64_t(dk);
    float st[128];
    if (on) {
        for (uint i = 0u; i < dk; ++i) st[i] = state[row + i] * e;
    }
    for (uint step = 0u; step < r && on; ++step) {
        float d = 0.0f;
        for (uint i = 0u; i < dk; ++i) d += st[i] * ks[step][i];
        float vv = mixed[h * dk * (1u + r) + step * h * dv + hd * dv + j];
        float delta = (vv - d) * sigmoid(be[step * h + hd]);
        for (uint i = 0u; i < dk; ++i) st[i] += delta * ks[step][i];
    }
    float res = 0.0f;
    if (on) {
        for (uint i = 0u; i < dk; ++i) {
            res += st[i] * qs[i];
            state[row + i] = st[i];
        }
        res *= p.scale;
        res *= silu(gt[hd * dv + j]);
    }
    float ms = nemo_block_sum_64(res * res, j, sm) / float(dv);
    if (on) {
        o[hd * dv + j] = res * rsqrt(ms + p.eps) * norm[hd * dv + j];
    }
}

struct NemoConvChunkArgs {
    uint64_t qkv_ptr;
    uint64_t st_ptr;
    uint64_t w_ptr;
    uint64_t y_ptr;
    uint32_t ch;
    uint32_t nt;
    uint32_t nn;
    uint32_t mode;
};

kernel void nemo_conv_chunk_op(
    constant NemoConvChunkArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint c = tgid.x * 128u + tid;
    uint ch = a.ch, nt = a.nt;
    const device float* qkv = (const device float*)a.qkv_ptr;
    device float* st = (device float*)a.st_ptr;
    if (a.mode == 1u) {
        if (c >= ch) return;
        float s0 = (nt + 0u < 3u) ? st[(nt + 0u) * ch + c] : qkv[uint64_t(nt + 0u - 3u) * ch + c];
        float s1 = (nt + 1u < 3u) ? st[(nt + 1u) * ch + c] : qkv[uint64_t(nt + 1u - 3u) * ch + c];
        float s2 = (nt + 2u < 3u) ? st[(nt + 2u) * ch + c] : qkv[uint64_t(nt + 2u - 3u) * ch + c];
        st[c] = s0;
        st[ch + c] = s1;
        st[2u * ch + c] = s2;
        return;
    }
    const device float* w = (const device float*)a.w_ptr;
    device float* y = (device float*)a.y_ptr;
    uint t = tgid.y;
    float v = 0.0f;
    if (c < ch) {
        float acc = 0.0f;
        for (uint k = 0u; k < 4u; ++k) {
            float src = (t + k < 3u) ? st[(t + k) * ch + c] : qkv[uint64_t(t + k - 3u) * ch + c];
            acc += w[c * 4u + k] * src;
        }
        v = silu(acc);
    }
    if (tgid.x < a.nn) {
        threadgroup float sm[4];
        v *= rsqrt(nemo_block_sum_128(v * v, tid, sm) + 1e-6f);
    }
    if (c < ch) y[uint64_t(t) * ch + c] = v;
}

struct NemoGdpScanArgs {
    uint64_t mixed_ptr;
    uint64_t al_ptr;
    uint64_t be_ptr;
    uint64_t gt_ptr;
    uint64_t dtb_ptr;
    uint64_t a_ptr;
    uint64_t state_ptr;
    uint64_t o_ptr;
    uint32_t h;
    uint32_t dv;
    uint32_t nt;
    uint32_t ch;
    float scale;
    float dmin;
    int32_t has_min;
    uint32_t _pad;
};

kernel void nemo_gdp_scan_op(
    constant NemoGdpScanArgs& p [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const uint DK = 128u, EPL = 16u;
    uint sub = lane & 7u;
    uint row = tgid * 4u + (lane >> 3);
    uint h = p.h, dv = p.dv, nt = p.nt, ch = p.ch;
    if (row >= h * dv) return;
    uint hd = row / dv;
    uint j = row % dv;
    const device float* mixed = (const device float*)p.mixed_ptr;
    const device float* al = (const device float*)p.al_ptr;
    const device float* be = (const device float*)p.be_ptr;
    const device float* gt = (const device float*)p.gt_ptr;
    const device float* dtb = (const device float*)p.dtb_ptr;
    const device float* a = (const device float*)p.a_ptr;
    device float* state = (device float*)p.state_ptr;
    device float* o = (device float*)p.o_ptr;

    float st[16], q[16], k0[16], k1[16], k2[16];
    for (uint m = 0u; m < EPL; ++m) st[m] = state[uint64_t(row) * DK + sub + 8u * m];
    for (uint t = 0u; t < nt; ++t) {
        uint64_t tb = uint64_t(t) * ch;
        for (uint m = 0u; m < EPL; ++m) {
            uint i = hd * DK + sub + 8u * m;
            q[m] = mixed[tb + i];
            k0[m] = mixed[tb + h * DK + i];
            k1[m] = mixed[tb + 2u * h * DK + i];
            k2[m] = mixed[tb + 3u * h * DK + i];
        }
        float g = softplus(al[t * h + hd] + dtb[hd]) * a[hd];
        if (p.has_min != 0) g = clamp(g, p.dmin, 0.0f);
        float e = expf_(g);
        uint64_t vb = tb + 4ul * h * DK + hd * dv + j;
        float v0 = mixed[vb], v1 = mixed[vb + h * dv], v2 = mixed[vb + 2u * h * dv];
        float b0 = sigmoid(be[(t * 3u) * h + hd]);
        float b1 = sigmoid(be[(t * 3u + 1u) * h + hd]);
        float b2 = sigmoid(be[(t * 3u + 2u) * h + hd]);
        float d = 0.0f;
        for (uint m = 0u; m < EPL; ++m) { st[m] *= e; d += st[m] * k0[m]; }
        float delta = (v0 - nemo_lsum8(d)) * b0;
        d = 0.0f;
        for (uint m = 0u; m < EPL; ++m) { st[m] += delta * k0[m]; d += st[m] * k1[m]; }
        delta = (v1 - nemo_lsum8(d)) * b1;
        d = 0.0f;
        for (uint m = 0u; m < EPL; ++m) { st[m] += delta * k1[m]; d += st[m] * k2[m]; }
        delta = (v2 - nemo_lsum8(d)) * b2;
        d = 0.0f;
        for (uint m = 0u; m < EPL; ++m) { st[m] += delta * k2[m]; d += st[m] * q[m]; }
        float res = nemo_lsum8(d) * p.scale * silu(gt[(t * h + hd) * dv + j]);
        if (sub == 0u) o[(t * h + hd) * dv + j] = res;
    }
    for (uint m = 0u; m < EPL; ++m) state[uint64_t(row) * DK + sub + 8u * m] = st[m];
}

struct NemoGdpNormArgs {
    uint64_t o_ptr;
    uint64_t norm_ptr;
    uint32_t h;
    uint32_t dv;
    float eps;
    uint32_t _pad;
};

kernel void nemo_gdp_norm_op(
    constant NemoGdpNormArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint j [[thread_index_in_threadgroup]])
{
    uint hd = tgid.x, t = tgid.y;
    uint dv = a.dv;
    uint64_t at = (uint64_t(t) * uint64_t(a.h) + hd) * uint64_t(dv) + j;
    device float* o = (device float*)a.o_ptr;
    const device float* norm = (const device float*)a.norm_ptr;
    float res = (j < dv) ? o[at] : 0.0f;
    threadgroup float sm[2];
    float ms = nemo_block_sum_64(res * res, j, sm) / float(dv);
    if (j < dv) o[at] = res * rsqrt(ms + a.eps) * norm[hd * dv + j];
}

struct IdxScoreArgs {
    uint64_t q_ptr;
    uint64_t w_ptr;
    uint64_t k_ptr;
    uint64_t out_ptr;
    uint32_t nt;
    uint32_t nk;
    uint32_t nh;
    uint32_t hd;
};

kernel void idx_score_op(
    constant IdxScoreArgs& a [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x;
    uint t = gid.y;
    if (j >= a.nk || t >= a.nt) return;
    const device float* q = (const device float*)a.q_ptr;
    const device float* w = (const device float*)a.w_ptr;
    const device float* k = (const device float*)a.k_ptr + uint64_t(j) * uint64_t(a.hd);
    float sum = 0.0f;
    for (uint h = 0u; h < a.nh; ++h) {
        const device float* qh = q + (uint64_t(t) * uint64_t(a.nh) + h) * uint64_t(a.hd);
        float d = 0.0f;
        for (uint i = 0u; i < a.hd; ++i) d = fma(qh[i], k[i], d);
        sum = fma(max(d, 0.0f), w[uint64_t(t) * uint64_t(a.nh) + h], sum);
    }
    ((device float*)a.out_ptr)[uint64_t(t) * uint64_t(a.nk) + j] = sum;
}

struct AttnSelArgs {
    uint64_t q_ptr;
    uint64_t kc_ptr;
    uint64_t vc_ptr;
    uint64_t idx_ptr;
    uint64_t cnt_ptr;
    uint64_t out_ptr;
    uint32_t nh;
    uint32_t nkv;
    uint32_t hd;
    uint32_t ns;
    float scale;
    uint32_t _pad;
};

// One threadgroup (per * 32 threads) per (t, kv_head g); one simdgroup per query head h.
kernel void attn_sel_op(
    constant AttnSelArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint t = tgid.x;
    uint g = tgid.y;
    uint per = a.nh / a.nkv;
    uint h = tid >> 5;
    uint c = tid & 31u;
    uint hd = a.hd;
    uint nd = hd / 32u;
    int n_signed = ((const device int*)a.cnt_ptr)[t];
    uint n = (n_signed > 0) ? uint(n_signed) : 0u;
    device float* o = (device float*)a.out_ptr + ((uint64_t(t) * uint64_t(a.nh) + uint64_t(g) * per + h) * uint64_t(hd));
    if (n == 0u) {
        for (uint r = 0u; r < nd; ++r) o[c + 32u * r] = 0.0f;
        return;
    }
    const device float* qh = (const device float*)a.q_ptr + ((uint64_t(t) * uint64_t(a.nh) + uint64_t(g) * per + h) * uint64_t(hd));
    const device uint16_t* kc = (const device uint16_t*)a.kc_ptr;
    const device uint16_t* vc = (const device uint16_t*)a.vc_ptr;
    const device uint32_t* sel = (const device uint32_t*)a.idx_ptr + uint64_t(t) * uint64_t(a.ns);

    float qv[8];
    float acc[8];
    for (uint r = 0u; r < nd; ++r) {
        qv[r] = qh[c + 32u * r];
        acc[r] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;
    for (uint j0 = 0u; j0 < n; j0 += 32u) {
        bool valid = (j0 + c < n);
        uint key_pos = valid ? sel[j0 + c] : 0u;
        uint64_t krow = (uint64_t(key_pos) * uint64_t(a.nkv) + g) * uint64_t(hd);
        float d = 0.0f;
        for (uint r = 0u; r < nd; ++r) {
            uint idx = r * 32u;
            for (uint k = 0u; k < 32u; ++k) {
                float q_broadcast = simd_shuffle(qv[r], k);
                if (valid) {
                    d = fma(q_broadcast, h2f(kc[krow + idx + k]), d);
                }
            }
        }
        float s = valid ? (d * a.scale) : -INFINITY;
        float mx = simd_max(s);
        float mn = max(m, mx);
        float alpha = (m == -INFINITY) ? 0.0f : expf_(m - mn);
        float p = valid ? expf_(s - mn) : 0.0f;
        l = l * alpha + simd_sum(p);
        m = mn;
        uint cnt = min(32u, n - j0);
        for (uint r = 0u; r < nd; ++r) {
            float v_acc = 0.0f;
            for (uint k = 0u; k < cnt; ++k) {
                float pk = simd_shuffle(p, k);
                uint kp = simd_shuffle(key_pos, k);
                uint64_t vrow = (uint64_t(kp) * uint64_t(a.nkv) + g) * uint64_t(hd);
                v_acc = fma(pk, h2f(vc[vrow + c + 32u * r]), v_acc);
            }
            acc[r] = acc[r] * alpha + v_acc;
        }
    }
    for (uint r = 0u; r < nd; ++r) o[c + 32u * r] = (l > 0.0f) ? (acc[r] / l) : 0.0f;
}

struct NemoScoresArgs {
    uint64_t q_ptr;
    uint64_t w_ptr;
    uint64_t k_ptr;
    uint64_t scores_ptr;
    uint32_t nt;
    uint32_t nk;
    float scale;
    uint32_t _pad;
};

kernel void nemo_scores_op(
    constant NemoScoresArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint t = tgid.y;
    uint j = tgid.x * 8u + (tid >> 5);
    uint lane = tid & 31u;
    if (j > a.nk - a.nt + t) return;
    const device float* q = (const device float*)a.q_ptr;
    const device float* w = (const device float*)a.w_ptr;
    const device float* k = (const device float*)a.k_ptr;
    float sum = 0.0f;
    for (uint h = 0u; h < 4u; ++h) {
        float s = 0.0f;
        for (uint i = lane; i < 128u; i += 32u) {
            s += q[(uint64_t(t) * 4u + h) * 128u + i] * k[uint64_t(j) * 128u + i];
        }
        sum += max(0.0f, simd_sum(s)) * w[uint64_t(t) * 4u + h] * a.scale;
    }
    if (lane == 0u) {
        uint u = as_type<uint>(sum);
        ((device uint32_t*)a.scores_ptr)[uint64_t(t) * uint64_t(a.nk) + j] = u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
    }
}

struct NemoSelectArgs {
    uint64_t scores_ptr;
    uint64_t ids_ptr;
    uint32_t nt;
    uint32_t nk;
};

kernel void nemo_select_op(
    constant NemoSelectArgs& a [[buffer(0)]],
    uint t [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_threadgroup]])
{
    uint n = a.nk - a.nt + t + 1u;
    device uint32_t* ids = (device uint32_t*)a.ids_ptr + uint64_t(t) * 2048ul;
    if (n <= 2048u) {
        for (uint j = i; j < n; j += 256u) ids[j] = j;
        return;
    }
    const device uint32_t* scores = (const device uint32_t*)a.scores_ptr + uint64_t(t) * uint64_t(a.nk);
    threadgroup atomic_uint hist_a[256];
    threadgroup uint hist[256];
    threadgroup uint ties[256];
    threadgroup uint threshold;
    threadgroup uint rank;
    if (i == 0u) { threshold = 0u; rank = 2048u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist_a[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = i; j < n; j += 256u) {
            uint v = scores[j];
            if ((v & mask) == threshold) {
                atomic_fetch_add_explicit(&hist_a[(v >> uint(shift)) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i == 0u) {
            uint r = rank;
            for (int b = 255; b >= 0; --b) {
                uint c = atomic_load_explicit(&hist_a[b], memory_order_relaxed);
                if (r <= c) { threshold |= uint(b) << uint(shift); rank = r; break; }
                r -= c;
            }
        }
        mask |= 255u << uint(shift);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint begin = uint((uint64_t(n) * uint64_t(i)) / 256ul);
    uint end = uint((uint64_t(n) * uint64_t(i + 1u)) / 256ul);
    uint gt = 0u, eq = 0u;
    for (uint j = begin; j < end; ++j) {
        gt += uint(scores[j] > threshold);
        eq += uint(scores[j] == threshold);
    }
    hist[i] = gt;
    ties[i] = eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i == 0u) {
        uint at = 0u, left = rank;
        for (uint b = 0u; b < 256u; ++b) {
            uint take = min(left, ties[b]);
            uint count = hist[b] + take;
            hist[b] = at;
            ties[b] = take;
            at += count;
            left -= take;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = hist[i], left = ties[i];
    for (uint j = begin; j < end; ++j) {
        uint v = scores[j];
        if (v > threshold || (v == threshold && left > 0u)) {
            ids[pos++] = j;
            if (v == threshold) --left;
        }
    }
}

struct NemoAttendArgs {
    uint64_t q_ptr;
    uint64_t k_ptr;
    uint64_t v_ptr;
    uint64_t ids_ptr;
    uint64_t out_ptr;
    uint32_t p0;
    uint32_t nh;
    float scale;
    uint32_t _pad;
};

kernel void nemo_attend_op(
    constant NemoAttendArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    uint64_t at = (uint64_t(t) * uint64_t(a.nh) + h) * 256ul;
    uint n = min(a.p0 + t + 1u, 2048u);
    const device float* q = (const device float*)a.q_ptr + at;
    const device float* k = (const device float*)a.k_ptr;
    const device float* v = (const device float*)a.v_ptr;
    const device uint32_t* ids = (const device uint32_t*)a.ids_ptr + uint64_t(t) * 2048ul;
    device float* out = (device float*)a.out_ptr + at;

    threadgroup float sc[2048];
    threadgroup uint sel[2048];
    threadgroup float sm[8];
    for (uint j = tid; j < n; j += 256u) sel[j] = ids[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lane = tid & 31u;
    uint warp = tid >> 5;
    for (uint j = warp; j < n; j += 8u) {
        float s = 0.0f;
        uint64_t krow = uint64_t(sel[j]) * 256ul;
        for (uint d = lane; d < 256u; d += 32u) s += q[d] * k[krow + d];
        s = simd_sum(s);
        if (lane == 0u) sc[j] = s * a.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = -INFINITY;
    for (uint j = tid; j < n; j += 256u) mx = max(mx, sc[j]);
    mx = nemo_block_max_256(mx, tid, sm);
    float z = 0.0f;
    for (uint j = tid; j < n; j += 256u) {
        float e = expf_(sc[j] - mx);
        sc[j] = e;
        z += e;
    }
    z = block_sum(z, tid, sm);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    for (uint j = 0u; j < n; ++j) acc += sc[j] * v[uint64_t(sel[j]) * 256ul + tid];
    out[tid] = (z > 0.0f) ? (acc / z) : 0.0f;
}
