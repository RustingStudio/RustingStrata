constant bool FC_FINAL [[function_constant(0)]];
constant uint FC_K_MODE [[function_constant(1)]];
constant uint FC_V_MODE [[function_constant(2)]];

inline float warp_max_4(float v) {
    v = max(v, simd_shuffle_xor(v, 1u));
    v = max(v, simd_shuffle_xor(v, 2u));
    return v;
}

inline float l2_block_sum_128(float v, uint tid, threadgroup float* sm) {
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

struct QuantXqArgs {
    uint64_t x_ptr;
    uint64_t u_ptr;
    uint64_t out_ptr;
    uint32_t x_stride;
    uint32_t n;
};

kernel void quant_xq(
    constant QuantXqArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 grid_dim [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t = tgid.y;
    uint nt = grid_dim.y;
    uint c = tgid.x * 256u;
    if (c >= a.n) return;
    uint rem = min(256u, a.n - c);
    uint start = lane * 8u;
    uint rem_l = (start < rem) ? min(8u, rem - start) : 0u;

    const device float* xp = (const device float*)a.x_ptr + uint64_t(t) * uint64_t(a.x_stride) + c + start;
    const device float* up = (a.u_ptr != 0ul)
        ? ((const device float*)a.u_ptr + uint64_t(t) * uint64_t(a.x_stride) + c + start)
        : nullptr;
    device int8_t* q_out = (device int8_t*)a.out_ptr + uint64_t(t) * uint64_t(a.n) + c + start;
    device float* d_out = (device float*)((device uint8_t*)a.out_ptr + uint64_t(nt) * uint64_t(a.n));

    float v[8];
    float mx = 0.0f;
    for (uint j = 0u; j < rem_l; ++j) {
        float val = xp[j];
        if (up != nullptr) val = silu(val) * up[j];
        v[j] = val;
        mx = max(mx, abs(val));
    }
    mx = warp_max_4(mx);

    float dd = mx / 127.0f;
    float id = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    for (uint j = 0u; j < rem_l; ++j) {
        q_out[j] = int8_t(int(rint(v[j] * id)));
    }
    if ((lane & 3u) == 0u && start < rem) {
        d_out[(uint64_t(t) * uint64_t(a.n) + c) / 32u + (lane >> 2)] = dd;
    }
}

struct RmsNormArgs {
    uint64_t x_ptr;
    uint64_t w_ptr;
    uint64_t o_ptr;
    uint64_t q_ptr;
    uint64_t res_ptr;
    uint64_t step_ptr;
    uint64_t v_ptr;
    uint64_t kc_ptr;
    uint64_t vc_ptr;
    uint64_t kvt_ptr;
    uint32_t x_stride;
    uint32_t out_stride;
    uint32_t n;
    uint32_t per;
    uint32_t n_rot;
    float eps;
    float ts_hi;
    float ts_lo;
};

kernel void rms_norm_q(
    constant RmsNormArgs& a [[buffer(0)]],
    uint r [[threadgroup_position_in_grid]],
    uint rows [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    device float* x = (device float*)a.x_ptr + uint64_t(r) * uint64_t(a.x_stride);
    const device float* w = (const device float*)a.w_ptr;
    device float* o = (device float*)a.o_ptr + uint64_t(r) * uint64_t(a.out_stride);
    threadgroup float sm[8];

    float s = 0.0f;
    if (a.res_ptr != 0ul) {
        const device float* res = (const device float*)a.res_ptr + uint64_t(r) * uint64_t(a.x_stride);
        for (uint i = tid; i < a.n; i += 256u) {
            float v = x[i] + res[i];
            x[i] = v;
            s += v * v;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    } else {
        for (uint i = tid; i < a.n; i += 256u) {
            float v = x[i];
            s += v * v;
        }
    }
    float sc = 1.0f / sqrt(block_sum(s, tid, sm) / float(a.n) + a.eps);

    if (a.q_ptr != 0ul && (a.n & 31u) == 0u) {
        uint simd_id = tid >> 5;
        uint lane = tid & 31u;
        device int8_t* q_out = (device int8_t*)a.q_ptr + uint64_t(r) * uint64_t(a.n);
        device float* d_out = (device float*)((device uint8_t*)a.q_ptr + uint64_t(rows) * uint64_t(a.n))
            + uint64_t(r) * uint64_t(a.n >> 5);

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
            mx = warp_max_4(mx);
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
        uint tail = a.n & ~1023u;
        for (uint i = tid; i < tail; i += 1024u) {
            float v0 = (x[i] * sc) * w[i];
            float v1 = (x[i + 256u] * sc) * w[i + 256u];
            float v2 = (x[i + 512u] * sc) * w[i + 512u];
            float v3 = (x[i + 768u] * sc) * w[i + 768u];
            o[i] = v0; o[i + 256u] = v1; o[i + 512u] = v2; o[i + 768u] = v3;
        }
        for (uint i = tail + tid; i < a.n; i += 256u) {
            o[i] = (x[i] * sc) * w[i];
        }
    }
}

kernel void rms_norm_rope_kv(
    constant RmsNormArgs& a [[buffer(0)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const device float* x = (const device float*)a.x_ptr + uint64_t(r) * uint64_t(a.x_stride);
    const device float* w = (const device float*)a.w_ptr;
    device float* o = (device float*)a.o_ptr + uint64_t(r) * uint64_t(a.out_stride);
    threadgroup float sm[8];

    float s = 0.0f;
    for (uint i = tid; i < a.n; i += 256u) {
        float v = x[i];
        s += v * v;
    }
    float sc = 1.0f / sqrt(block_sum(s, tid, sm) / float(a.n) + a.eps);

    uint h = min(a.n_rot, a.n) >> 1u;
    bool rows_mode = (a.kvt_ptr != 0ul);
    uint tok = r / a.per;
    float pos = float(rows_mode
        ? ((const device int*)a.step_ptr)[2u * tok]
        : (((const device int*)a.step_ptr)[0] + int(tok)));
    for (uint i = tid; i < h; i += 256u) {
        float sn, cs;
        float av = (x[i] * sc) * w[i];
        float bv = (x[i + h] * sc) * w[i + h];
        rope_cs(pos, float2(a.ts_hi, a.ts_lo), i, sn, cs);
        o[i] = av * cs - bv * sn;
        o[i + h] = av * sn + bv * cs;
    }
    for (uint i = 2u * h + tid; i < a.n; i += 256u) {
        o[i] = (x[i] * sc) * w[i];
    }

    if (a.kc_ptr != 0ul || (rows_mode && a.v_ptr != 0ul)) {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const device uint64_t* kvt = (const device uint64_t*)a.kvt_ptr;
        uint64_t e0 = rows_mode
            ? (uint64_t(uint(((const device int*)a.step_ptr)[2u * tok])) * uint64_t(a.per) + uint64_t(r % a.per)) * uint64_t(a.n)
            : (uint64_t(uint(((const device int*)a.step_ptr)[0])) * uint64_t(a.per) + uint64_t(r)) * uint64_t(a.n);
        device uint16_t* kc = (device uint16_t*)(rows_mode ? kvt[2u * tok] : a.kc_ptr);
        device uint16_t* vc = (device uint16_t*)(rows_mode ? kvt[2u * tok + 1u] : a.vc_ptr);
        const device float* vp = (const device float*)a.v_ptr + uint64_t(r) * uint64_t(a.n);

        threadgroup float tqk[512];
        threadgroup float tqv[512];
        threadgroup float tq_red[8];
        bool tq_k = (FC_K_MODE >= 4u);
        bool tq_v = (FC_V_MODE >= 4u);
        if (tq_k || tq_v) {
            for (uint i = tid; i < a.n; i += 256u) {
                tqk[i] = o[i];
                tqv[i] = vp[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint g = tid >> 5u;
            uint lane = tid & 31u;
            if (g < a.n / 128u) {
                uint base = g * 128u + 4u * lane;
                if (tq_k) {
                    float4 kv = float4(tqk[base], tqk[base + 1u], tqk[base + 2u], tqk[base + 3u]);
                    kv = tq_wht4(kv, lane, false);
                    tqk[base] = kv.x; tqk[base + 1u] = kv.y; tqk[base + 2u] = kv.z; tqk[base + 3u] = kv.w;
                }
                if (tq_v) {
                    float4 vv = float4(tqv[base], tqv[base + 1u], tqv[base + 2u], tqv[base + 3u]);
                    vv = tq_wht4(vv, lane, false);
                    tqv[base] = vv.x; tqv[base + 1u] = vv.y; tqv[base + 2u] = vv.z; tqv[base + 3u] = vv.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint n_it = ((a.n + 255u) / 256u) * 256u;
        uint slot = tid >> 7u;
        for (uint i = tid; i < n_it; i += 256u) {
            bool valid = (i < a.n);
            float ko = valid ? (tq_k ? tqk[i] : o[i]) : 0.0f;
            float vo = valid ? (tq_v ? tqv[i] : vp[i]) : 0.0f;
            float sk = tq_k ? sqrt(tq_group_reduce(valid ? ko * ko : 0.0f, tid, slot, tq_red)) : 1.0f;
            float sv = tq_v ? sqrt(tq_group_reduce(valid ? vo * vo : 0.0f, tid, slot, tq_red)) : 1.0f;
            uint64_t ei = e0 + uint64_t(min(i, a.n - 1u));
            kv_put_ex(kc, ei, a.n, ko, sk, valid, FC_K_MODE, tid, slot, tq_red);
            kv_put_ex(vc, ei, a.n, vo, sv, valid, FC_V_MODE, tid, slot, tq_red);
        }
    }
}

struct L2NormArgs {
    uint64_t x_ptr;
    uint32_t n;
    uint32_t per;
    uint32_t stride;
    float eps;
};

kernel void l2_norm(
    constant L2NormArgs& a [[buffer(0)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint64_t xo = uint64_t(r / a.per) * uint64_t(a.stride) + uint64_t(r % a.per) * uint64_t(a.n);
    device float* x = (device float*)a.x_ptr + xo;
    threadgroup float sm[4];
    float s = 0.0f;
    for (uint i = tid; i < a.n; i += 128u) {
        float v = x[i];
        s += v * v;
    }
    float sc = 1.0f / max(sqrt(l2_block_sum_128(s, tid, sm)), a.eps);
    for (uint i = tid; i < a.n; i += 128u) x[i] *= sc;
}

struct RopeArgs {
    uint64_t x_ptr;
    uint64_t step_ptr;
    uint32_t stride;
    uint32_t per;
    uint32_t n_rot;
    uint32_t lo;
    uint32_t hi;
    float ts_hi;
    float ts_lo;
};

kernel void rope_pairs(
    constant RopeArgs& a [[buffer(0)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    device float* x = (device float*)a.x_ptr;
    float pos = float(((const device int*)a.step_ptr)[0] + int(t));
    uint half_ = a.n_rot >> 1u;
    uint hi = min(a.hi, half_);
    for (uint i = a.lo + tid; i < hi && half_ + i < a.stride; i += 64u) {
        float sn, cs;
        rope_cs(pos, float2(a.ts_hi, a.ts_lo), i, sn, cs);
        for (uint hd = 0u; hd < a.per; ++hd) {
            uint64_t h = (uint64_t(t) * uint64_t(a.per) + hd) * uint64_t(a.stride);
            float av = x[h + i];
            float bv = x[h + i + half_];
            x[h + i] = av * cs - bv * sn;
            x[h + i + half_] = av * sn + bv * cs;
        }
    }
}

struct KvStoreArgs {
    uint64_t k_ptr;
    uint64_t v_ptr;
    uint64_t kc_ptr;
    uint64_t vc_ptr;
    uint64_t step_ptr;
    uint32_t n;
    uint32_t total;
    uint32_t hd;
};

kernel void kv_store(
    constant KvStoreArgs& a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint i = tgid * 256u + tid;
    bool valid = (i < a.total);
    uint64_t e = uint64_t(uint(((const device int*)a.step_ptr)[0])) * uint64_t(a.n) + uint64_t(valid ? i : (a.total - 1u));
    float kv = valid ? ((const device float*)a.k_ptr)[i] : 0.0f;
    float vv = valid ? ((const device float*)a.v_ptr)[i] : 0.0f;

    threadgroup float kq[256];
    threadgroup float vq[256];
    threadgroup float tq_red[8];
    bool tq_k = (FC_K_MODE >= 4u);
    bool tq_v = (FC_V_MODE >= 4u);
    if (tq_k || tq_v) {
        kq[tid] = kv;
        vq[tid] = vv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tid & 127u) < 32u) {
            uint lane = tid & 31u;
            uint base = (tid >> 7u) * 128u + 4u * lane;
            if (tq_k) {
                float4 ka = float4(kq[base], kq[base + 1u], kq[base + 2u], kq[base + 3u]);
                ka = tq_wht4(ka, lane, false);
                kq[base] = ka.x; kq[base + 1u] = ka.y; kq[base + 2u] = ka.z; kq[base + 3u] = ka.w;
            }
            if (tq_v) {
                float4 va = float4(vq[base], vq[base + 1u], vq[base + 2u], vq[base + 3u]);
                va = tq_wht4(va, lane, false);
                vq[base] = va.x; vq[base + 1u] = va.y; vq[base + 2u] = va.z; vq[base + 3u] = va.w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint slot = tid >> 7u;
    float krot = valid ? (tq_k ? kq[tid] : kv) : 0.0f;
    float vrot = valid ? (tq_v ? vq[tid] : vv) : 0.0f;
    float sk = tq_k ? sqrt(tq_group_reduce(krot * krot, tid, slot, tq_red)) : 1.0f;
    float sv = tq_v ? sqrt(tq_group_reduce(vrot * vrot, tid, slot, tq_red)) : 1.0f;
    kv_put_ex((device uint16_t*)a.kc_ptr, e, a.hd, krot, sk, valid, FC_K_MODE, tid, slot, tq_red);
    kv_put_ex((device uint16_t*)a.vc_ptr, e, a.hd, vrot, sv, valid, FC_V_MODE, tid, slot, tq_red);
}

struct VecPairArgs {
    uint64_t a_ptr;
    uint64_t b_ptr;
    uint32_t n;
    uint32_t _pad;
};

kernel void vec_add(constant VecPairArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i < a.n) ((device float*)a.a_ptr)[i] += ((const device float*)a.b_ptr)[i];
}

kernel void vec_swiglu(constant VecPairArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i < a.n) {
        device float* g = (device float*)a.a_ptr;
        g[i] = silu(g[i]) * ((const device float*)a.b_ptr)[i];
    }
}

struct SituArgs {
    uint64_t y_ptr;
    uint64_t s_ptr;
    uint32_t n;
    uint32_t rows;
    float beta;
    float lb;
};

kernel void situ_op(constant SituArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.n * a.rows) return;
    uint row = i / a.n;
    uint col = i % a.n;
    uint64_t idx = uint64_t(row) * 2ul * uint64_t(a.n) + col;
    float s = (a.s_ptr != 0ul) ? ((const device float*)a.s_ptr)[row] : 1.0f;
    device float* y = (device float*)a.y_ptr;
    float g = y[idx] * s;
    float u = y[idx + a.n] * s;
    if (a.lb > 0.0f) u = a.lb * tanh(clamp(u / a.lb, -10.0f, 10.0f));
    y[idx] = a.beta * tanh(clamp(g / a.beta, -10.0f, 10.0f)) / (1.0f + expf_(-g)) * u;
}

struct NormGateArgs {
    uint64_t o_ptr;
    uint64_t w_ptr;
    uint64_t z_ptr;
    uint64_t q_ptr;
    uint32_t n;
    uint32_t sig;
    float eps;
    float _pad;
};

kernel void norm_gate_op(
    constant NormGateArgs& a [[buffer(0)]],
    uint r [[threadgroup_position_in_grid]],
    uint heads [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint64_t ho = uint64_t(r) * uint64_t(a.n);
    device float* o = (device float*)a.o_ptr + ho;
    const device float* w = (const device float*)a.w_ptr;
    const device float* z = (const device float*)a.z_ptr + ho;
    threadgroup float sm[4];
    float s = 0.0f;
    for (uint i = tid; i < a.n; i += 128u) { float v = o[i]; s += v * v; }
    float sc = 1.0f / sqrt(l2_block_sum_128(s, tid, sm) / float(a.n) + a.eps);
    for (uint i = tid; i < a.n; i += 128u) {
        float g = (a.sig != 0u) ? sigmoid(z[i]) : silu(z[i]);
        o[i] = (o[i] * sc) * w[i] * g;
    }
    if (a.q_ptr != 0ul && (a.n & 31u) == 0u) {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        uint simd_id = tid >> 5;
        uint lane = tid & 31u;
        device int8_t* q_out = (device int8_t*)a.q_ptr + ho;
        device float* d_out = (device float*)((device uint8_t*)a.q_ptr + uint64_t(heads) * uint64_t(a.n))
            + uint64_t(r) * uint64_t(a.n >> 5);
        for (uint c = simd_id * 256u; c < a.n; c += 1024u) {
            uint rem = min(256u, a.n - c);
            uint start = lane * 8u;
            uint rem_l = (start < rem) ? min(8u, rem - start) : 0u;
            float v[8];
            float mx = 0.0f;
            for (uint j = 0u; j < rem_l; ++j) {
                float val = o[c + start + j];
                v[j] = val;
                mx = max(mx, abs(val));
            }
            mx = warp_max_4(mx);
            float dd = mx / 127.0f;
            float id = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            for (uint j = 0u; j < rem_l; ++j) q_out[c + start + j] = int8_t(int(rint(v[j] * id)));
            if ((lane & 3u) == 0u && start < rem) d_out[(c >> 5) + (lane >> 2)] = dd;
        }
    }
}

struct SsmGatesArgs {
    uint64_t beta_ptr;
    uint64_t g_ptr;
    uint64_t dt_ptr;
    uint64_t a_ptr;
    uint32_t n;
    uint32_t nv;
};

kernel void ssm_gates_op(constant SsmGatesArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    uint h = i % a.nv;
    device float* beta = (device float*)a.beta_ptr;
    device float* g = (device float*)a.g_ptr;
    float dt = ((const device float*)a.dt_ptr)[h];
    float av = ((const device float*)a.a_ptr)[h];
    beta[i] = sigmoid(beta[i]);
    g[i] = softplus(g[i] + dt) * av;
}

struct ConvSiluArgs {
    uint64_t qkv_ptr;
    uint64_t state_ptr;
    uint64_t w_ptr;
    uint64_t y_ptr;
    uint32_t ch;
    uint32_t kw;
    uint32_t nn;
    float eps;
};

kernel void conv_silu_op(
    constant ConvSiluArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint c = tgid.x * 128u + tid;
    device float* state = (device float*)a.state_ptr;
    const device float* qkv = (const device float*)a.qkv_ptr;
    const device float* w = (const device float*)a.w_ptr;
    device float* y = (device float*)a.y_ptr;
    threadgroup float sm[4];
    float v = 0.0f;
    if (c < a.ch) {
        float acc = 0.0f;
        for (uint k = 0u; k + 1u < a.kw; ++k) {
            acc += state[uint64_t(k) * uint64_t(a.ch) + c] * w[uint64_t(c) * uint64_t(a.kw) + k];
        }
        float q_in = qkv[c];
        acc += q_in * w[uint64_t(c) * uint64_t(a.kw) + a.kw - 1u];
        v = silu(acc);
        for (uint k = 0u; k + 2u < a.kw; ++k) {
            state[uint64_t(k) * uint64_t(a.ch) + c] = state[uint64_t(k + 1u) * uint64_t(a.ch) + c];
        }
        if (a.kw >= 2u) {
            state[uint64_t(a.kw - 2u) * uint64_t(a.ch) + c] = q_in;
        }
    }
    if (tgid.x < a.nn) {
        v *= 1.0f / max(sqrt(l2_block_sum_128(v * v, tid, sm)), a.eps);
    }
    if (c < a.ch) y[c] = v;
}

struct ArgmaxArgs {
    uint64_t x_ptr;
    uint64_t part_ptr;
    uint64_t o_ptr;
    uint32_t n;
    uint32_t _pad;
};

inline uint f32_total_key(float x) {
    uint bits = as_type<uint>(x);
    return bits ^ (-(bits >> 31u) | 0x80000000u);
}

inline void take_max(thread uint& bk, thread uint& bi, uint vk, uint vi, uint n) {
    if (vi < n && (bi == n || vk > bk || (vk == bk && vi < bi))) {
        bk = vk; bi = vi;
    }
}

inline void argmax_reduce(thread uint& bk, thread uint& bi, uint n) {
    for (uint o = 16u; o > 0u; o >>= 1u) {
        uint ov = simd_shuffle_xor(bk, o);
        uint oi = simd_shuffle_xor(bi, o);
        take_max(bk, bi, ov, oi, n);
    }
}

kernel void argmax_rows_op(
    constant ArgmaxArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint w [[simdgroup_index_in_threadgroup]])
{
    const uint PARTS = 64u;
    uint r = FC_FINAL ? tgid.x : tgid.y;
    uint64_t xo = uint64_t(r) * uint64_t(a.n);
    const device float* x = (const device float*)a.x_ptr + xo;
    device uint* part = (device uint*)a.part_ptr;
    device int* o = (device int*)a.o_ptr;

    uint n = a.n;
    uint bi = n;
    uint bk = 0u;

    if (FC_FINAL) {
        if (tid < PARTS) {
            uint64_t pi = 2ul * (uint64_t(r) * PARTS + tid);
            bk = part[pi];
            bi = part[pi + 1ul];
        }
    } else {
        uint i = tgid.x * 256u + tid;
        if (i < a.n) {
            bk = f32_total_key(x[i]);
            bi = i;
            for (i += 256u * PARTS; i < a.n; i += 256u * PARTS) {
                uint vk = f32_total_key(x[i]);
                if (vk > bk) { bk = vk; bi = i; }
            }
        }
    }

    argmax_reduce(bk, bi, n);
    threadgroup uint sv[8];
    threadgroup uint si[8];
    if (lane == 0u) { sv[w] = bk; si[w] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (w == 0u) {
        bk = (lane < 8u) ? sv[lane] : 0u;
        bi = (lane < 8u) ? si[lane] : n;
        argmax_reduce(bk, bi, n);
        if (lane == 0u) {
            if (FC_FINAL) {
                o[r] = int(bi);
            } else {
                uint64_t pi = 2ul * (uint64_t(r) * PARTS + tgid.x);
                part[pi] = bk;
                part[pi + 1ul] = bi;
            }
        }
    }
}

struct CopyBytesArgs {
    uint64_t src_ptr;
    uint64_t dst_ptr;
    uint64_t count;
    uint32_t mode;
    uint32_t _pad;
};

kernel void copy_bytes_op(constant CopyBytesArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(i);
    if (idx >= a.count) return;
    if (a.mode == 0u) {
        ((device uint4*)a.dst_ptr)[idx] = ((const device uint4*)a.src_ptr)[idx];
    } else if (a.mode == 1u) {
        ((device uint*)a.dst_ptr)[idx] = ((const device uint*)a.src_ptr)[idx];
    } else {
        ((device uint8_t*)a.dst_ptr)[idx] = ((const device uint8_t*)a.src_ptr)[idx];
    }
}

struct ZeroBytesArgs {
    uint64_t dst_ptr;
    uint64_t count;
    uint32_t mode;
    uint32_t _pad;
};

kernel void zero_bytes_op(constant ZeroBytesArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint64_t idx = uint64_t(i);
    if (idx >= a.count) return;
    if (a.mode == 0u) {
        ((device uint4*)a.dst_ptr)[idx] = uint4(0u);
    } else if (a.mode == 1u) {
        ((device uint*)a.dst_ptr)[idx] = 0u;
    } else {
        ((device uint8_t*)a.dst_ptr)[idx] = 0u;
    }
}

struct LoraAArgs {
    uint64_t a_ptr;
    uint64_t x_ptr;
    uint64_t xq_ptr;
    uint64_t ids_ptr;
    uint64_t gate_ptr;
    uint64_t tmp_ptr;
    uint32_t rank;
    uint32_t n;
    uint32_t nexp;
    uint32_t rows;
};

kernel void lora_a_op(
    constant LoraAArgs& p [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint row = tgid.x;
    uint r = tgid.y;
    int e = (p.nexp == 1u) ? 0 : ((const device int*)p.ids_ptr)[row];
    int g = ((const device int*)p.gate_ptr)[row];
    device float* tmp = (device float*)p.tmp_ptr;
    if (g < 0 || e < 0 || uint(e) >= p.nexp) {
        if (tid == 0u) tmp[uint64_t(row) * uint64_t(p.rank) + r] = 0.0f;
        return;
    }
    const device float* ap = (const device float*)p.a_ptr + (uint64_t(e) * uint64_t(p.rank) + r) * uint64_t(p.n);
    float s = 0.0f;
    if (p.xq_ptr != 0ul) {
        const device int8_t* q = (const device int8_t*)p.xq_ptr + uint64_t(row) * uint64_t(p.n);
        const device float* sc = (const device float*)((const device uint8_t*)p.xq_ptr + uint64_t(p.rows) * uint64_t(p.n))
            + uint64_t(row) * uint64_t(p.n >> 5);
        for (uint i = tid; i < p.n; i += 128u) {
            s += ap[i] * (float(q[i]) * sc[i >> 5]);
        }
    } else {
        const device float* xp = (const device float*)p.x_ptr + uint64_t(row) * uint64_t(p.n);
        for (uint i = tid; i < p.n; i += 128u) {
            s += ap[i] * xp[i];
        }
    }
    threadgroup float sm[4];
    s = l2_block_sum_128(s, tid, sm);
    if (tid == 0u) tmp[uint64_t(row) * uint64_t(p.rank) + r] = s;
}

struct LoraBArgs {
    uint64_t b_ptr;
    uint64_t ids_ptr;
    uint64_t gate_ptr;
    uint64_t wts_ptr;
    uint64_t tmp_ptr;
    uint64_t y_ptr;
    uint64_t row_ids_ptr;
    uint32_t rank;
    uint32_t ne;
    uint32_t b_rows;
    uint32_t nexp;
    uint32_t group;
    float mult;
};

kernel void lora_b_op(
    constant LoraBArgs& p [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint d = tgid.x;
    uint o = tgid.y * 256u + tid;
    if (o >= p.ne) return;
    uint bo = (p.row_ids_ptr != 0ul) ? uint(((const device int*)p.row_ids_ptr)[o]) : o;
    const device int* ids = (const device int*)p.ids_ptr;
    const device int* gate = (const device int*)p.gate_ptr;
    const device float* wts = (const device float*)p.wts_ptr;
    const device float* tmp = (const device float*)p.tmp_ptr;
    float s = 0.0f;
    for (uint j = 0u; j < p.group; ++j) {
        uint row = d * p.group + j;
        int e = (p.nexp == 1u) ? 0 : ids[row];
        if (gate[row] < 0 || e < 0 || uint(e) >= p.nexp) continue;
        const device float* bp = (const device float*)p.b_ptr + (uint64_t(e) * uint64_t(p.b_rows) + bo) * uint64_t(p.rank);
        const device float* tp = tmp + uint64_t(row) * uint64_t(p.rank);
        float t = 0.0f;
        for (uint r = 0u; r < p.rank; ++r) {
            t += bp[r] * tp[r];
        }
        s += ((p.wts_ptr != 0ul) ? wts[row] : 1.0f) * t;
    }
    ((device float*)p.y_ptr)[uint64_t(d) * uint64_t(p.ne) + o] += p.mult * s;
}

struct GegluArgs {
    uint64_t g_ptr;
    uint64_t u_ptr;
    uint32_t gs;
    uint32_t us;
    uint32_t n;
    uint32_t rows;
};

kernel void geglu_op(constant GegluArgs& a [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.n || gid.y >= a.rows) return;
    device float* g = (device float*)a.g_ptr;
    const device float* u = (const device float*)a.u_ptr;
    uint64_t gi = uint64_t(gid.y) * uint64_t(a.gs) + gid.x;
    uint64_t ui = uint64_t(gid.y) * uint64_t(a.us) + gid.x;
    float x = g[gi];
    float z = clamp(0.7978845608028654f * x * (1.0f + 0.044715f * x * x), -20.0f, 20.0f);
    g[gi] = 0.5f * x * (1.0f + precise::tanh(z)) * u[ui];
}

struct ReluSqrArgs {
    uint64_t x_ptr;
    uint32_t n;
    float lim;
};

kernel void relu_sqr_op(constant ReluSqrArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    device float* x = (device float*)a.x_ptr;
    float v = x[i];
    if (a.lim > 0.0f) v = a.lim * precise::tanh(clamp(v / a.lim, -20.0f, 20.0f));
    v = max(v, 0.0f);
    x[i] = v * v;
}

struct CvecArgs {
    uint64_t r_ptr;
    uint64_t dir_ptr;
    uint64_t s_ptr;
    uint64_t on_ptr;
    int32_t mode;
    int32_t layer;
    uint32_t n;
    uint32_t hc;
    int32_t on_stride;
    uint32_t _pad;
};

kernel void cvec_apply_op(
    constant CvecArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    float s = ((const device float*)a.s_ptr)[a.layer];
    uint c = tgid.x;
    uint t = tgid.y;
    if (((const device int*)a.on_ptr)[int64_t(t) * int64_t(a.on_stride)] == 0 || s == 0.0f) return;
    device float* r = (device float*)a.r_ptr + (uint64_t(t) * uint64_t(a.hc) + c) * uint64_t(a.n);
    const device float* v = (const device float*)a.dir_ptr + uint64_t(a.layer) * uint64_t(a.n);
    if (a.mode == 0) {
        threadgroup float sm[4];
        float dot_val = 0.0f;
        for (uint d = tid; d < a.n; d += 128u) {
            dot_val = fma(r[d], v[d], dot_val);
        }
        float proj = l2_block_sum_128(dot_val, tid, sm) * s;
        for (uint d = tid; d < a.n; d += 128u) {
            r[d] = fma(-proj, v[d], r[d]);
        }
    } else {
        for (uint d = tid; d < a.n; d += 128u) {
            r[d] += v[d];
        }
    }
}

struct GatherMulArgs {
    uint64_t w_ptr;
    uint64_t ids_ptr;
    uint64_t tab_ptr;
    uint32_t k;
    uint32_t _pad;
};

kernel void gather_mul_op(constant GatherMulArgs& a [[buffer(0)]], uint j [[thread_position_in_grid]]) {
    if (j >= a.k) return;
    int id = ((const device int*)a.ids_ptr)[j];
    ((device float*)a.w_ptr)[j] *= ((const device float*)a.tab_ptr)[id];
}

struct WsumArgs {
    uint64_t y_ptr;
    uint64_t ye_ptr;
    uint64_t w_ptr;
    uint32_t k;
    uint32_t n;
};

kernel void wsum_op(constant WsumArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    const device float* ye = (const device float*)a.ye_ptr;
    const device float* w = (const device float*)a.w_ptr;
    float acc = 0.0f;
    for (uint j = 0u; j < a.k; ++j) {
        acc += w[j] * ye[uint64_t(j) * uint64_t(a.n) + i];
    }
    ((device float*)a.y_ptr)[i] = acc;
}

struct AddScaleArgs {
    uint64_t x_ptr;
    uint64_t y_ptr;
    uint32_t n;
    float s;
};

kernel void add_scale_op(constant AddScaleArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    device float* x = (device float*)a.x_ptr;
    const device float* y = (const device float*)a.y_ptr;
    x[i] = (x[i] + y[i]) * a.s;
}
