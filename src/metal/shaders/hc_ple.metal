// Hyper-Connections (qwen4exp & mHC) and Per-Layer Embedding (PLE) kernels.

struct HcSiluArgs {
    uint64_t x_ptr;
    float sc;
    uint n;
};

kernel void hc_silu_op(
    constant HcSiluArgs& p [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    device float* x = (device float*)p.x_ptr;
    x[gid] = silu(x[gid] * p.sc);
}

struct HcMixArgs {
    uint64_t xn_ptr;
    uint64_t g_ptr;
    uint64_t out_ptr;
    uint n;
    uint hc;
};

kernel void hc_mix_op(
    constant HcMixArgs& p [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 wgid [[threadgroup_position_in_grid]]
) {
    uint i = gid.x;
    uint t = wgid.y;
    if (i >= p.n) return;
    const device float* xn = (const device float*)p.xn_ptr;
    const device float* g = (const device float*)p.g_ptr;
    device float* out_ = (device float*)p.out_ptr;
    if ((p.hc & 0x100u) != 0u) {
        uint streams = p.hc & 0xFFu;
        uint out_dim = (p.hc >> 16) & 0xFFu;
        uint b = t * streams * p.n + i;
        uint loff = 32u + t * out_dim;
        float s = 0.0f;
        for (uint c = 0u; c < streams; c++) {
            s += sigmoid(g[c] + g[loff + c]) * xn[b + c * p.n];
        }
        out_[t * p.n + i] = s;
        return;
    }
    uint b = t * p.hc * p.n + i;
    float s = 0.0f;
    float inv_hc = 1.0f / float(p.hc);
    for (uint c = 0u; c < p.hc; c++) {
        s += (xn[b + c * p.n] * sigmoid(g[b + c * p.n])) * inv_hc;
    }
    out_[t * p.n + i] = s;
}

struct HcWriteArgs {
    uint64_t r_ptr;
    uint64_t out_ptr;
    uint64_t inj_ptr;
    uint n;
    uint hc;
    uint clear;
    uint _pad;
};

kernel void hc_write_op(
    constant HcWriteArgs& p [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 wgid [[threadgroup_position_in_grid]]
) {
    threadgroup float s_post[4];
    threadgroup float s_mix[16];
    uint i = gid.x;
    uint t = wgid.y;
    device float* r = (device float*)p.r_ptr;
    device float* out_ = (device float*)p.out_ptr;
    const device float* inj = (const device float*)p.inj_ptr;

    if ((p.hc & 0x100u) != 0u) {
        uint streams = p.hc & 0xFFu;
        if ((p.hc & 0x400u) != 0u) {
            if (i >= p.n) return;
            float o = out_[t * p.n + i];
            for (uint c = 0u; c < streams; c++) {
                r[(t * streams + c) * p.n + i] = o;
            }
            return;
        }
        if (lid.x == 0u) {
            uint out_dim = (p.hc >> 16) & 0xFFu;
            uint loff = 32u + t * out_dim;
            for (uint c = 0u; c < streams; c++) {
                s_post[c] = 2.0f * sigmoid(inj[streams + c] + inj[loff + streams + c]);
            }
            if (out_dim <= 2u * streams) {
                for (uint r0 = 0u; r0 < streams; r0++) {
                    for (uint c0 = 0u; c0 < streams; c0++) {
                        s_mix[r0 * streams + c0] = (r0 == c0) ? 1.0f : 0.0f;
                    }
                }
            } else {
                float m[16];
                uint moff = 2u * streams;
                for (uint k = 0u; k < streams * streams; k++) {
                    m[k] = inj[moff + k] + inj[loff + moff + k];
                }
                for (uint it = 0u; it < 20u; it++) {
                    for (uint r0 = 0u; r0 < streams; r0++) {
                        float mx = m[r0 * streams];
                        for (uint c0 = 1u; c0 < streams; c0++) mx = max(mx, m[r0 * streams + c0]);
                        float se = 0.0f;
                        for (uint c0 = 0u; c0 < streams; c0++) se += expf_(m[r0 * streams + c0] - mx);
                        float lse = mx + log(se);
                        for (uint c0 = 0u; c0 < streams; c0++) m[r0 * streams + c0] -= lse;
                    }
                    for (uint c0 = 0u; c0 < streams; c0++) {
                        float mx = m[c0];
                        for (uint r0 = 1u; r0 < streams; r0++) mx = max(mx, m[r0 * streams + c0]);
                        float se = 0.0f;
                        for (uint r0 = 0u; r0 < streams; r0++) se += expf_(m[r0 * streams + c0] - mx);
                        float lse = mx + log(se);
                        for (uint r0 = 0u; r0 < streams; r0++) m[r0 * streams + c0] -= lse;
                    }
                }
                for (uint k = 0u; k < streams * streams; k++) s_mix[k] = expf_(m[k]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i >= p.n) return;
        float o = out_[t * p.n + i];
        float old_r[4];
        for (uint c = 0u; c < streams; c++) old_r[c] = r[(t * streams + c) * p.n + i];
        float mean_s = 0.0f;
        for (uint r0 = 0u; r0 < streams; r0++) {
            float acc = s_post[r0] * o;
            for (uint c0 = 0u; c0 < streams; c0++) acc += s_mix[r0 * streams + c0] * old_r[c0];
            r[(t * streams + r0) * p.n + i] = acc;
            mean_s += acc;
        }
        if ((p.hc & 0x200u) != 0u) {
            out_[t * p.n + i] = fdiv(mean_s, float(streams));
        } else if (p.clear != 0u) {
            out_[t * p.n + i] = 0.0f;
        }
        return;
    }

    if (i >= p.n) return;
    float o = out_[t * p.n + i];
    float inv_hc = 1.0f / float(p.hc);
    for (uint c = 0u; c < p.hc; c++) {
        r[(t * p.hc + c) * p.n + i] += o * (2.0f * sigmoid(inj[t * p.hc + c] * inv_hc));
    }
    if (p.clear != 0u) {
        out_[t * p.n + i] = 0.0f;
    }
}

struct PleGateArgs {
    uint64_t key_ptr;
    uint64_t query_ptr;
    uint64_t value_ptr;
    uint64_t gated_ptr;
    uint n;
    uint hc;
};

kernel void ple_gate_op(
    constant PleGateArgs& p [[buffer(0)]],
    uint3 wgid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]
) {
    threadgroup float sm[8];
    uint tid = lid.x;
    uint c = wgid.x;
    uint t = wgid.y;
    uint b = (t * p.hc + c) * p.n;
    const device float* key = (const device float*)p.key_ptr;
    const device float* query = (const device float*)p.query_ptr;
    const device float* value = (const device float*)p.value_ptr;
    device float* gated = (device float*)p.gated_ptr;

    float s = 0.0f;
    for (uint i = tid; i < p.n; i += 256u) {
        s += key[b + i] * query[b + i];
    }
    s = fdiv(block_sum(s, tid, sm), sqrt(float(p.n)));
    float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float gate = sigmoid(sgn * sqrt(max(abs(s), 1e-6f)));
    uint vb = t * p.n;
    for (uint i = tid; i < p.n; i += 256u) {
        gated[b + i] = value[vb + i] * gate;
    }
}

struct PleConvArgs {
    uint64_t r_ptr;
    uint64_t gated_ptr;
    uint64_t norm_ptr;
    uint64_t kw_ptr;
    uint64_t ring_ptr;
    uint64_t step_ptr;
    uint d;
    uint nt;
};

kernel void ple_conv_op(
    constant PleConvArgs& p [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    uint i = gid;
    if (i >= p.d) return;
    device float* r = (device float*)p.r_ptr;
    const device float* gated = (const device float*)p.gated_ptr;
    const device float* norm = (const device float*)p.norm_ptr;
    const device float* kw = (const device float*)p.kw_ptr;
    device float* ring = (device float*)p.ring_ptr;
    const device int* step = (const device int*)p.step_ptr;

    float kw0 = kw[i * 4u + 0u];
    float kw1 = kw[i * 4u + 1u];
    float kw2 = kw[i * 4u + 2u];
    float kw3 = kw[i * 4u + 3u];
    int pos0 = step[0];

    for (uint t = 0u; t < p.nt; t++) {
        int q = pos0 + int(t);
        uint o = t * p.d + i;
        float cur = norm[o];
        float acc = kw3 * cur;
        int q0 = q - 9;
        if (q0 >= 0) acc += kw0 * ring[uint(q0 & 15) * p.d + i];
        int q1 = q - 6;
        if (q1 >= 0) acc += kw1 * ring[uint(q1 & 15) * p.d + i];
        int q2 = q - 3;
        if (q2 >= 0) acc += kw2 * ring[uint(q2 & 15) * p.d + i];
        r[o] += gated[o] + silu(acc);
        ring[uint(q & 15) * p.d + i] = cur;
    }
}
