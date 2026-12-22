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

inline float hc_warp_max_4(float v) {
    v = max(v, simd_shuffle_xor(v, 1u));
    v = max(v, simd_shuffle_xor(v, 2u));
    return v;
}

struct RmsNormStreamsArgs {
    uint64_t x_ptr;
    uint64_t w_ptr;
    uint64_t o_ptr;
    uint64_t q_ptr;
    uint32_t n;
    uint32_t hc;
    uint32_t nt;
    float eps;
};

kernel void rms_norm_streams_op(
    constant RmsNormStreamsArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint s = tgid.x;
    uint t = tgid.y;
    uint64_t off = (uint64_t(t) * uint64_t(a.hc) + uint64_t(s)) * uint64_t(a.n);
    const device float* x = (const device float*)a.x_ptr + off;
    const device float* w = (const device float*)a.w_ptr + uint64_t(s) * uint64_t(a.n);
    device float* o = (device float*)a.o_ptr + off;
    threadgroup float sm[8];

    float sum = 0.0f;
    for (uint i = tid; i < a.n; i += 256u) {
        float v = x[i];
        sum += v * v;
    }
    float sc = 1.0f / sqrt(block_sum(sum, tid, sm) / float(a.n) + a.eps);

    if (a.q_ptr != 0ul && (a.n & 31u) == 0u) {
        uint simd_id = tid >> 5;
        uint lane = tid & 31u;
        uint d = a.hc * a.n;
        device int8_t* q_out = (device int8_t*)a.q_ptr + off;
        device float* d_out = (device float*)((device uint8_t*)a.q_ptr + uint64_t(a.nt) * uint64_t(d))
            + (off >> 5);
        for (uint c = simd_id * 256u; c < a.n; c += 2048u) {
            uint rem = min(256u, a.n - c);
            uint start = lane * 8u;
            uint rem_l = (start < rem) ? min(8u, rem - start) : 0u;
            float v[8];
            float mx = 0.0f;
            for (uint j = 0u; j < rem_l; ++j) {
                uint idx = c + start + j;
                float val = (x[idx] * sc) * w[idx];
                o[idx] = val;
                v[j] = val;
                mx = max(mx, abs(val));
            }
            mx = hc_warp_max_4(mx);
            float dd = mx / 127.0f;
            float id = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            for (uint j = 0u; j < rem_l; ++j) {
                q_out[c + start + j] = int8_t(int(rint(v[j] * id)));
            }
            if ((lane & 3u) == 0u && start < rem) {
                d_out[(c >> 5) + (lane >> 2)] = dd;
            }
        }
    } else {
        for (uint i = tid; i < a.n; i += 256u) {
            o[i] = (x[i] * sc) * w[i];
        }
    }
}

struct HcWriteNormArgs {
    uint64_t r_ptr;
    uint64_t out_ptr;
    uint64_t inj_ptr;
    uint64_t w_ptr;
    uint64_t xn_ptr;
    uint64_t q_ptr;
    uint64_t cnt_ptr;
    uint32_t n;
    uint32_t hc;
    uint32_t nt;
    uint32_t clear;
    float eps;
    float _pad;
};

// Multi-core fused hc_write + rms_norm_streams: grid = [hc, nt, 1], threads = [256, 1, 1].
// Each threadgroup owns one stream s of token t (4x GPU core parallelism for hc=4).
// When clear != 0, an atomic counter per token elects the last threadgroup (after reading `out`)
// to clear `out` and reset cnt[t] = 0.
kernel void hc_write_norm_op(
    constant HcWriteNormArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint s = tgid.x;
    uint t = tgid.y;
    device float* out_ = (device float*)a.out_ptr + uint64_t(t) * uint64_t(a.n);
    const device float* inj = (const device float*)a.inj_ptr;
    uint64_t off = (uint64_t(t) * uint64_t(a.hc) + uint64_t(s)) * uint64_t(a.n);
    device float* rs = (device float*)a.r_ptr + off;
    const device float* ws = (const device float*)a.w_ptr + uint64_t(s) * uint64_t(a.n);
    device float* xns = (device float*)a.xn_ptr + off;

    threadgroup float sm[8];
    threadgroup uint tg_clear_last;

    float gain = 2.0f * sigmoid(inj[t * a.hc + s] / float(a.hc));
    float ss = 0.0f;

    if (a.q_ptr == 0ul && a.n == 2048u) {
        // Hold all 8 elements/thread in registers across the single barrier (zero 2nd read of r).
        float v0 = rs[0u * 256u + tid] + out_[0u * 256u + tid] * gain; rs[0u * 256u + tid] = v0; ss += v0 * v0;
        float v1 = rs[1u * 256u + tid] + out_[1u * 256u + tid] * gain; rs[1u * 256u + tid] = v1; ss += v1 * v1;
        float v2 = rs[2u * 256u + tid] + out_[2u * 256u + tid] * gain; rs[2u * 256u + tid] = v2; ss += v2 * v2;
        float v3 = rs[3u * 256u + tid] + out_[3u * 256u + tid] * gain; rs[3u * 256u + tid] = v3; ss += v3 * v3;
        float v4 = rs[4u * 256u + tid] + out_[4u * 256u + tid] * gain; rs[4u * 256u + tid] = v4; ss += v4 * v4;
        float v5 = rs[5u * 256u + tid] + out_[5u * 256u + tid] * gain; rs[5u * 256u + tid] = v5; ss += v5 * v5;
        float v6 = rs[6u * 256u + tid] + out_[6u * 256u + tid] * gain; rs[6u * 256u + tid] = v6; ss += v6 * v6;
        float v7 = rs[7u * 256u + tid] + out_[7u * 256u + tid] * gain; rs[7u * 256u + tid] = v7; ss += v7 * v7;

        uint simd_id = tid >> 5;
        uint lane = tid & 31u;
        ss = simd_sum(ss);
        if (lane == 0u) sm[simd_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        float sc = 1.0f / sqrt(tot * (1.0f / 2048.0f) + a.eps);

        xns[0u * 256u + tid] = (v0 * sc) * ws[0u * 256u + tid];
        xns[1u * 256u + tid] = (v1 * sc) * ws[1u * 256u + tid];
        xns[2u * 256u + tid] = (v2 * sc) * ws[2u * 256u + tid];
        xns[3u * 256u + tid] = (v3 * sc) * ws[3u * 256u + tid];
        xns[4u * 256u + tid] = (v4 * sc) * ws[4u * 256u + tid];
        xns[5u * 256u + tid] = (v5 * sc) * ws[5u * 256u + tid];
        xns[6u * 256u + tid] = (v6 * sc) * ws[6u * 256u + tid];
        xns[7u * 256u + tid] = (v7 * sc) * ws[7u * 256u + tid];

        if (a.clear != 0u) {
            if (tid == 0u) {
                uint is_last = 0u;
                if (a.hc == 1u) {
                    is_last = 1u;
                } else {
                    device atomic_uint* cnt = (device atomic_uint*)a.cnt_ptr;
                    uint prev = atomic_fetch_add_explicit(&cnt[t], 1u, memory_order_relaxed);
                    if (prev + 1u == a.hc) {
                        atomic_store_explicit(&cnt[t], 0u, memory_order_relaxed);
                        is_last = 1u;
                    }
                }
                tg_clear_last = is_last;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tg_clear_last != 0u) {
                device float4* o4 = (device float4*)out_;
                o4[tid] = float4(0.0f);
                o4[tid + 256u] = float4(0.0f);
            }
        }
        return;
    }

    for (uint i = tid; i < a.n; i += 256u) {
        float rv = rs[i] + out_[i] * gain;
        rs[i] = rv;
        ss += rv * rv;
    }
    float sc = 1.0f / sqrt(block_sum(ss, tid, sm) / float(a.n) + a.eps);

    if (a.clear != 0u) {
        if (tid == 0u) {
            uint is_last = 0u;
            if (a.hc == 1u) {
                is_last = 1u;
            } else {
                device atomic_uint* cnt = (device atomic_uint*)a.cnt_ptr;
                uint prev = atomic_fetch_add_explicit(&cnt[t], 1u, memory_order_relaxed);
                if (prev + 1u == a.hc) {
                    atomic_store_explicit(&cnt[t], 0u, memory_order_relaxed);
                    is_last = 1u;
                }
            }
            tg_clear_last = is_last;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_clear_last != 0u) {
            for (uint i = tid; i < a.n; i += 256u) {
                out_[i] = 0.0f;
            }
        }
    }

    if (a.q_ptr != 0ul && (a.n & 31u) == 0u) {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        uint simd_id = tid >> 5;
        uint lane = tid & 31u;
        uint d = a.hc * a.n;
        device int8_t* q_out = (device int8_t*)a.q_ptr + off;
        device float* d_out = (device float*)((device uint8_t*)a.q_ptr + uint64_t(a.nt) * uint64_t(d))
            + (off >> 5);
        for (uint cb = simd_id * 256u; cb < a.n; cb += 2048u) {
            uint rem = min(256u, a.n - cb);
            uint start = lane * 8u;
            uint rem_l = (start < rem) ? min(8u, rem - start) : 0u;
            float v[8];
            float mx = 0.0f;
            for (uint j = 0u; j < rem_l; ++j) {
                uint idx = cb + start + j;
                float val = (rs[idx] * sc) * ws[idx];
                xns[idx] = val;
                v[j] = val;
                mx = max(mx, abs(val));
            }
            mx = hc_warp_max_4(mx);
            float dd = mx / 127.0f;
            float id = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            for (uint j = 0u; j < rem_l; ++j) {
                q_out[cb + start + j] = int8_t(int(rint(v[j] * id)));
            }
            if ((lane & 3u) == 0u && start < rem) {
                d_out[(cb >> 5) + (lane >> 2)] = dd;
            }
        }
    } else {
        for (uint i = tid; i < a.n; i += 256u) {
            xns[i] = (rs[i] * sc) * ws[i];
        }
    }
}

struct HcUpMixQ8Args {
    uint64_t w_ptr;
    uint64_t lo_ptr;
    uint64_t xn_ptr;
    uint64_t out_ptr;
    uint32_t n;
    uint32_t hc;
    uint32_t rank;
    float scale;
};

// Fused Q8_0 hc_up GEMV (rank = 256, 8 blocks/row) + hc_mix for nt = 1, hc = 4.
// Each 16-lane half-warp handles one output element i across all 4 streams, reusing lo[0..255]
// across all 4 weight rows and eliminating the intermediate 8192-float buffer and hc_mix_op launch.
kernel void hc_up_mix_q8_r256_op(
    constant HcUpMixQ8Args& a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint half_w = lane >> 4;
    uint i = (tgid * 4u + simd_id) * 2u + half_w;
    if (i >= a.n) return;

    uint bi = (lane >> 1) & 7u;
    uint hb = lane & 1u;
    const device float4* x4 = (const device float4*)((const device float*)a.lo_ptr + bi * 32u + hb * 16u);
    float4 xv0 = x4[0], xv1 = x4[1], xv2 = x4[2], xv3 = x4[3];

    const device uint8_t* w_base = (const device uint8_t*)a.w_ptr;
    const device float* xn = (const device float*)a.xn_ptr;
    device float* out_ = (device float*)a.out_ptr;
    constexpr uint64_t rb = 8ul * 34ul;

    float v0, v1, v2, v3;
    #define HC_UP_LOAD_DOT(C, DST) { \
        const device uint8_t* blk = w_base + uint64_t((C) * a.n + i) * rb + uint64_t(bi) * 34ul; \
        float d = float(*((const device half*)blk)); \
        ushort4 u0 = ushort4(*(const device packed_ushort4*)(blk + 2u + hb * 16u)); \
        ushort4 u1 = ushort4(*(const device packed_ushort4*)(blk + 10u + hb * 16u)); \
        uint q0x = uint(u0.x) | (uint(u0.y) << 16); \
        uint q0y = uint(u0.z) | (uint(u0.w) << 16); \
        uint q1x = uint(u1.x) | (uint(u1.y) << 16); \
        uint q1y = uint(u1.z) | (uint(u1.w) << 16); \
        DST = d * ( \
            dot(float4(as_type<char4>(q0x)), xv0) + \
            dot(float4(as_type<char4>(q0y)), xv1) + \
            dot(float4(as_type<char4>(q1x)), xv2) + \
            dot(float4(as_type<char4>(q1y)), xv3) \
        ); \
    }
    HC_UP_LOAD_DOT(0u, v0);
    HC_UP_LOAD_DOT(1u, v1);
    HC_UP_LOAD_DOT(2u, v2);
    HC_UP_LOAD_DOT(3u, v3);
    #undef HC_UP_LOAD_DOT

    v0 += simd_shuffle_xor(v0, 8u); v0 += simd_shuffle_xor(v0, 4u); v0 += simd_shuffle_xor(v0, 2u); v0 += simd_shuffle_xor(v0, 1u);
    v1 += simd_shuffle_xor(v1, 8u); v1 += simd_shuffle_xor(v1, 4u); v1 += simd_shuffle_xor(v1, 2u); v1 += simd_shuffle_xor(v1, 1u);
    v2 += simd_shuffle_xor(v2, 8u); v2 += simd_shuffle_xor(v2, 4u); v2 += simd_shuffle_xor(v2, 2u); v2 += simd_shuffle_xor(v2, 1u);
    v3 += simd_shuffle_xor(v3, 8u); v3 += simd_shuffle_xor(v3, 4u); v3 += simd_shuffle_xor(v3, 2u); v3 += simd_shuffle_xor(v3, 1u);
    float g0 = v0 * a.scale, g1 = v1 * a.scale, g2 = v2 * a.scale, g3 = v3 * a.scale;

    if ((lane & 15u) == 0u) {
        float s = 0.0f;
        s += (xn[0u * a.n + i] * sigmoid(g0)) * 0.25f;
        s += (xn[1u * a.n + i] * sigmoid(g1)) * 0.25f;
        s += (xn[2u * a.n + i] * sigmoid(g2)) * 0.25f;
        s += (xn[3u * a.n + i] * sigmoid(g3)) * 0.25f;
        out_[i] = s;
    }
}
