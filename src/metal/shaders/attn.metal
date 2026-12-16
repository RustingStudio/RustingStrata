constant uint FC_PER [[function_constant(0)]];
constant uint FC_G [[function_constant(1)]];
constant bool FC_GQA [[function_constant(2)]];
constant uint FC_K_MODE [[function_constant(3)]];
constant uint FC_V_MODE [[function_constant(4)]];

struct FillStepsArgs {
    uint64_t step0_ptr;
    uint64_t out_ptr;
    uint32_t t;
    uint32_t _pad;
};

kernel void fill_prefill_steps(constant FillStepsArgs& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.t) return;
    int pos0 = ((const device int*)a.step0_ptr)[0];
    device int* out = (device int*)a.out_ptr;
    out[2u * i] = pos0 + int(i);
    out[2u * i + 1u] = 0;
}

struct AttnDecodeArgs {
    uint64_t q_ptr;
    uint64_t kc_ptr;
    uint64_t vc_ptr;
    uint64_t part_ptr;
    uint64_t step_ptr;
    uint64_t sel_ptr;
    uint64_t kvt_ptr;
    uint32_t sst;
    uint32_t nh;
    uint32_t nkv;
    float scale;
    int32_t gq_min;
    uint32_t pz;
    uint32_t nt;
    int32_t win;
};

template <uint PER, uint G>
inline void attn_decode_impl(
    constant AttnDecodeArgs& a,
    threadgroup float* sq,
    threadgroup float* ss,
    threadgroup float* sc,
    threadgroup float* sm,
    threadgroup float* sl,
    uint2 tgid,
    uint2 grid_dim,
    uint tid,
    uint w,
    uint lane)
{
    constexpr uint C = 32u, J = 4u, NW = 8u;
    constexpr uint HD = PER * 32u;
    uint t = tgid.x % a.nt;
    uint bx = tgid.x / a.nt;
    uint sy = tgid.y;
    uint ns = grid_dim.y;
    uint64_t qo = uint64_t(t) * uint64_t(a.nh) * HD;
    uint64_t po = uint64_t(t) * uint64_t(a.pz);

    int pos = ((const device int*)a.step_ptr)[2u * t];
    if ((pos + 1 >= a.gq_min) != FC_GQA) return;

    float ninf = as_type<float>(0xff800000u);
    uint so = t * a.sst;
    const device int* sel = (const device int*)a.sel_ptr;
    bool sp = (a.sel_ptr != 0ul) && (sel[so] >= 0);
    uint base = sp ? 0u : ((a.win > 0) ? uint(max(pos + 1 - a.win, 0)) : 0u);
    uint n_pos = sp ? uint(sel[so]) : (uint(pos) + 1u - base);
    uint per_s = max((n_pos + ns - 1u) / ns, 16u);
    uint p0 = sy * per_s;
    uint p1 = min(n_pos, p0 + per_s);
    uint h0 = bx * G;

    device float* part = (device float*)a.part_ptr;
    if (p0 >= n_pos) {
        for (uint i = 0u; i < G; ++i) {
            uint64_t pp = po + uint64_t((h0 + i) * ns + sy) * uint64_t(HD + 2u);
            for (uint d = tid; d < HD + 2u; d += 256u) {
                part[pp + d] = (d == HD) ? ninf : 0.0f;
            }
        }
        return;
    }

    uint g = h0 / (a.nh / a.nkv);
    bool rows = (a.kvt_ptr != 0ul);
    const device uint64_t* kvt = (const device uint64_t*)a.kvt_ptr;
    const device uint16_t* kc = (const device uint16_t*)(rows ? kvt[2u * t] : a.kc_ptr);
    const device uint16_t* vc = (const device uint16_t*)(rows ? kvt[2u * t + 1u] : a.vc_ptr);
    const device float* q = (const device float*)a.q_ptr + qo + uint64_t(h0) * HD;

    float q_reg[G * PER];
    if (FC_K_MODE >= 4u && HD >= 128u) {
        for (uint i = tid; i < G * HD; i += 256u) sq[i] = q[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr uint NG = (HD >= 128u) ? (HD / 128u) : 1u;
        for (uint i = 0u; i < G; ++i) {
            for (uint gg = 0u; gg < NG; ++gg) {
                if (w == (i * NG + gg) % 8u) {
                    uint base = i * HD + gg * 128u + 4u * lane;
                    float4 qv = float4(sq[base], sq[base + 1u], sq[base + 2u], sq[base + 3u]);
                    qv = tq_wht4(qv, lane, false);
                    sq[base] = qv.x; sq[base + 1u] = qv.y; sq[base + 2u] = qv.z; sq[base + 3u] = qv.w;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < G; ++i) {
            for (uint d = 0u; d < PER; ++d) q_reg[i * PER + d] = sq[i * HD + lane * PER + d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        for (uint i = 0u; i < G; ++i) {
            const device float* qi = q + uint64_t(i) * HD + lane * PER;
            for (uint d = 0u; d < PER; ++d) q_reg[i * PER + d] = qi[d];
        }
    }

    float acc[G * PER];
    for (uint i = 0u; i < G * PER; ++i) acc[i] = 0.0f;
    float l = 0.0f;
    float m = ninf;

    for (uint c0 = p0; c0 < p1; c0 += C) {
        float s_part[J * G];
        for (uint j = 0u; j < J; ++j) {
            uint tt = c0 + w * J + j;
            uint c_idx = min(tt, p1 - 1u);
            uint cell_pos = sp ? uint(sel[so + 1u + c_idx]) : (base + c_idx);
            uint64_t elem_off = (uint64_t(cell_pos) * uint64_t(a.nkv) + g) * HD + lane * PER;
            float kf[PER];
            if (tt >= p1) {
                for (uint d = 0u; d < PER; ++d) kf[d] = 0.0f;
            } else if (FC_K_MODE == 0u) {
                if (PER == 2u) {
                    half2 hv = *((const device half2*)(kc + elem_off));
                    kf[0] = float(hv.x);
                    kf[1] = float(hv.y);
                } else {
                    const device half4* kh = (const device half4*)(kc + elem_off);
                    for (uint d = 0u; d < PER / 4u; ++d) {
                        half4 hv = kh[d];
                        kf[4u * d] = float(hv.x);
                        kf[4u * d + 1u] = float(hv.y);
                        kf[4u * d + 2u] = float(hv.z);
                        kf[4u * d + 3u] = float(hv.w);
                    }
                }
            } else {
                for (uint d = 0u; d < PER; ++d) kf[d] = ldkv(kc, uint(elem_off + d), HD, FC_K_MODE);
            }
            for (uint i = 0u; i < G; ++i) {
                float s = 0.0f;
                for (uint d = 0u; d < PER; ++d) s = fma(q_reg[i * PER + d], kf[d], s);
                s_part[j * G + i] = s;
            }
        }
        {
            constexpr uint N = J * G;
            constexpr uint L = 32u / N;
            for (uint S = N / 2u; S >= 1u; S /= 2u) {
                uint mask = S * L;
                bool hi = (lane & mask) != 0u;
                for (uint i = 0u; i < S; ++i) {
                    float keep = hi ? s_part[i + S] : s_part[i];
                    float send = hi ? s_part[i] : s_part[i + S];
                    s_part[i] = keep + simd_shuffle_xor(send, mask);
                }
            }
            float s = s_part[0];
            for (uint o = L / 2u; o >= 1u; o /= 2u) s += simd_shuffle_xor(s, o);
            uint k = lane / L, j = k / G;
            if ((lane % L) == 0u) {
                ss[(k % G) * C + w * J + j] = (c0 + w * J + j < p1) ? (s * a.scale) : ninf;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (w < G) {
            float s = ss[w * C + lane];
            float mx = warp_max_val(s);
            float mn = max(m, mx);
            float e = expf_(s - mn);
            float cs = expf_(m - mn);
            ss[w * C + lane] = e;
            l = fma(l, cs, simd_sum(e));
            m = mn;
            if (lane == 0u) sc[w] = cs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0u; j < J; ++j) {
            uint tt = c0 + w * J + j;
            uint c_idx = min(tt, p1 - 1u);
            uint cell_pos = sp ? uint(sel[so + 1u + c_idx]) : (base + c_idx);
            uint64_t elem_off = (uint64_t(cell_pos) * uint64_t(a.nkv) + g) * HD + lane * PER;
            float vf[PER];
            if (tt >= p1) {
                for (uint d = 0u; d < PER; ++d) vf[d] = 0.0f;
            } else if (FC_V_MODE == 0u) {
                if (PER == 2u) {
                    half2 hv = *((const device half2*)(vc + elem_off));
                    vf[0] = float(hv.x);
                    vf[1] = float(hv.y);
                } else {
                    const device half4* vh = (const device half4*)(vc + elem_off);
                    for (uint d = 0u; d < PER / 4u; ++d) {
                        half4 hv = vh[d];
                        vf[4u * d] = float(hv.x);
                        vf[4u * d + 1u] = float(hv.y);
                        vf[4u * d + 2u] = float(hv.z);
                        vf[4u * d + 3u] = float(hv.w);
                    }
                }
            } else {
                for (uint d = 0u; d < PER; ++d) vf[d] = ldkv(vc, uint(elem_off + d), HD, FC_V_MODE);
            }
            for (uint i = 0u; i < G; ++i) {
                float e = ss[i * C + w * J + j];
                float sci = sc[i];
                for (uint d = 0u; d < PER; ++d) {
                    acc[i * PER + d] = (j == 0u)
                        ? fma(acc[i * PER + d], sci, e * vf[d])
                        : fma(e, vf[d], acc[i * PER + d]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (w < G && lane == 0u) { sm[w] = m; sl[w] = l; }
    for (uint i = 0u; i < G; ++i) {
        for (uint d = 0u; d < PER; ++d) {
            sq[w * HD + lane * PER + d] = acc[i * PER + d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint64_t pp = po + uint64_t((h0 + i) * ns + sy) * uint64_t(HD + 2u);
        for (uint d = tid; d < HD; d += 256u) {
            float o = 0.0f;
            for (uint k = 0u; k < NW; ++k) o += sq[k * HD + d];
            part[pp + d] = o;
        }
        if (tid == 0u) {
            part[pp + HD] = sm[i];
            part[pp + HD + 1u] = sl[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void attn_decode_op(
    constant AttnDecodeArgs& a [[buffer(0)]],
    threadgroup float* sq [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 grid_dim [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint w [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float ss[4u * 32u];
    threadgroup float sc[4], sm[4], sl[4];
    if (FC_PER == 2u) {
        if (FC_G == 1u) attn_decode_impl<2u, 1u>(a, sq, ss, sc, sm, sl, tgid, grid_dim, tid, w, lane);
        else if (FC_G == 2u) attn_decode_impl<2u, 2u>(a, sq, ss, sc, sm, sl, tgid, grid_dim, tid, w, lane);
        else attn_decode_impl<2u, 4u>(a, sq, ss, sc, sm, sl, tgid, grid_dim, tid, w, lane);
    } else if (FC_PER == 4u) {
        if (FC_G == 1u) attn_decode_impl<4u, 1u>(a, sq, ss, sc, sm, sl, tgid, grid_dim, tid, w, lane);
        else if (FC_G == 2u) attn_decode_impl<4u, 2u>(a, sq, ss, sc, sm, sl, tgid, grid_dim, tid, w, lane);
        else attn_decode_impl<4u, 4u>(a, sq, ss, sc, sm, sl, tgid, grid_dim, tid, w, lane);
    } else if (FC_PER == 8u) {
        if (FC_G == 1u) attn_decode_impl<8u, 1u>(a, sq, ss, sc, sm, sl, tgid, grid_dim, tid, w, lane);
        else attn_decode_impl<8u, 2u>(a, sq, ss, sc, sm, sl, tgid, grid_dim, tid, w, lane);
    } else {
        attn_decode_impl<16u, 1u>(a, sq, ss, sc, sm, sl, tgid, grid_dim, tid, w, lane);
    }
}

struct AttnMergeArgs {
    uint64_t part_ptr;
    uint64_t qg_ptr;
    uint64_t out_ptr;
    uint64_t step_ptr;
    uint64_t xq_ptr;
    uint64_t sink_ptr;
    uint32_t hd;
    uint32_t ns;
    uint32_t ns1;
    int32_t gq_min;
};

kernel void attn_merge_op(
    constant AttnMergeArgs& a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 grid_dim [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x, nh = grid_dim.x, z = tgid.z, hd = a.hd;
    const device int* step = (const device int*)a.step_ptr;
    uint ns = (step[2u * z] + 1 < a.gq_min) ? a.ns1 : a.ns;
    uint64_t pp = (uint64_t(z) * uint64_t(nh) * uint64_t(a.ns) + uint64_t(h) * uint64_t(ns)) * uint64_t(hd + 2u);
    const device float* part = (const device float*)a.part_ptr;
    const device float* sink = (const device float*)a.sink_ptr;
    const device float* qg = (const device float*)a.qg_ptr;
    device float* out = (device float*)a.out_ptr;

    float ninf = as_type<float>(0xff800000u);
    float sk = (a.sink_ptr != 0ul) ? sink[h] : ninf;
    threadgroup float ws[256];
    if (tid < ns) ws[tid] = part[pp + tid * (hd + 2u) + hd];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float M = sk;
    for (uint s = 0u; s < ns; ++s) M = max(M, ws[s]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < ns) ws[tid] = expf_(ws[tid] - M);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float L = 0.0f;
    for (uint s = 0u; s < ns; ++s) L = fma(part[pp + s * (hd + 2u) + hd + 1u], ws[s], L);
    if (a.sink_ptr != 0ul) L += expf_(sk - M);

    uint nt = grid_dim.z;
    uint n_total = nh * hd;
    if (FC_V_MODE >= 4u) {
        threadgroup float ro_s[512];
        for (uint d = tid; d < hd; d += 256u) {
            float o = 0.0f;
            for (uint s = 0u; s < ns; ++s) o = fma(part[pp + s * (hd + 2u) + d], ws[s], o);
            ro_s[d] = o / L;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0u; g < hd / 128u; ++g) {
            if (tid < 32u) {
                uint base = g * 128u + 4u * tid;
                float4 vv = float4(ro_s[base], ro_s[base + 1u], ro_s[base + 2u], ro_s[base + 3u]);
                vv = tq_wht4(vv, tid, true);
                ro_s[base] = vv.x; ro_s[base + 1u] = vv.y; ro_s[base + 2u] = vv.z; ro_s[base + 3u] = vv.w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint d = tid; d < hd; d += 256u) {
            float gate = (a.qg_ptr != 0ul) ? sigmoid(qg[(uint64_t(z) * uint64_t(nh) + h) * 2ul * hd + hd + d]) : 1.0f;
            float v = ro_s[d] * gate;
            uint64_t out_i = (uint64_t(z) * uint64_t(nh) + h) * hd + d;
            out[out_i] = v;
            if (a.xq_ptr != 0ul) {
                float mx = warp_max_val(abs(v));
                float id = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                ((device int8_t*)a.xq_ptr)[out_i] = int8_t(int(rint(v * id)));
                if ((lane & 31u) == 0u) {
                    device float* xd = (device float*)((device uint8_t*)a.xq_ptr + uint64_t(nt) * uint64_t(n_total));
                    xd[out_i >> 5] = mx / 127.0f;
                }
            }
        }
    } else {
        for (uint d = tid; d < hd; d += 256u) {
            float o = 0.0f;
            for (uint s = 0u; s < ns; ++s) o = fma(part[pp + s * (hd + 2u) + d], ws[s], o);
            float ro = o / L;
            float gate = (a.qg_ptr != 0ul) ? sigmoid(qg[(uint64_t(z) * uint64_t(nh) + h) * 2ul * hd + hd + d]) : 1.0f;
            float v = ro * gate;
            uint64_t out_i = (uint64_t(z) * uint64_t(nh) + h) * hd + d;
            out[out_i] = v;
            if (a.xq_ptr != 0ul) {
                float mx = warp_max_val(abs(v));
                float id = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                ((device int8_t*)a.xq_ptr)[out_i] = int8_t(int(rint(v * id)));
                if ((lane & 31u) == 0u) {
                    device float* xd = (device float*)((device uint8_t*)a.xq_ptr + uint64_t(nt) * uint64_t(n_total));
                    xd[out_i >> 5] = mx / 127.0f;
                }
            }
        }
    }
}


// FlashAttention Prefill using simdgroup_multiply_accumulate (BQ=16, BK=16, 4 simdgroups, <= 20 KiB smem).
// Supports HD in {64, 128, 256}, QSA block mask (qm/mw), attention sinks, sliding window, and Q-gate.
struct AttnPrefillArgs {
    uint64_t q_ptr;
    uint64_t kc_ptr;
    uint64_t vc_ptr;
    uint64_t qg_ptr;
    uint64_t out_ptr;
    uint64_t step_ptr;
    uint64_t qm_ptr;
    uint64_t sink_ptr;
    uint32_t t;
    uint32_t nh;
    uint32_t nkv;
    uint32_t mw;
    float scale;
    uint32_t win;
};

inline bool qsa_bit_check(const device uint* qm, uint mw, uint row, uint key) {
    return ((qm[uint64_t(row) * uint64_t(mw) + uint64_t(key >> 7)] >> ((key >> 2) & 31u)) & 1u) != 0u;
}

template <uint HD>
inline void attn_prefill_impl(
    constant AttnPrefillArgs& a,
    threadgroup half* Qs,
    threadgroup half* KVs,
    threadgroup float* Ss,
    threadgroup half* Ps,
    threadgroup float* m_s,
    threadgroup float* l_s,
    threadgroup float* sc_s,
    threadgroup uint& any_vis,
    uint2 tgid,
    uint tid,
    uint w,
    uint lane
) {
    constexpr uint BQ = 16u;
    constexpr uint BK = 16u;
    constexpr uint D_SG = HD / 4u;       // 16, 32, or 64
    constexpr uint N_DT = D_SG / 8u;     // 2, 4, or 8 tiles of 8x8 along D per simdgroup

    uint q0 = tgid.x * BQ;
    if (q0 >= a.t) return;
    uint cur_q = min(BQ, a.t - q0);
    uint h = tgid.y;
    uint g = h / (a.nh / a.nkv);
    int pos0 = ((const device int*)a.step_ptr)[0];
    uint k_end = uint(pos0) + q0 + cur_q; // exclusive upper bound of keys attended by this Q tile
    uint k_start = 0u;
    if (a.win > 0u) {
        int lo_i = pos0 + int(q0) + 1 - int(a.win);
        if (lo_i > 0) k_start = uint(lo_i) & ~15u;
    }

    const device float* Q = (const device float*)a.q_ptr;
    const device uint16_t* KC = (const device uint16_t*)a.kc_ptr;
    const device uint16_t* VC = (const device uint16_t*)a.vc_ptr;
    const device uint* QM = (const device uint*)a.qm_ptr;
    const device float* QG = (const device float*)a.qg_ptr;
    const device float* SINK = (const device float*)a.sink_ptr;
    device float* OUT = (device float*)a.out_ptr;

    float ninf = as_type<float>(0xff800000u);

    // Load Q[q0..q0+cur_q, h, 0..HD] into Qs[16 * HD] (with WHT forward rotation when FC_K_MODE >= 4)
    if (FC_K_MODE >= 4u && HD >= 128u) {
        constexpr uint NG = (HD >= 128u) ? (HD / 128u) : 1u;
        for (uint idx = w; idx < BQ * NG; idx += 4u) {
            uint r = idx / NG;
            uint gg = idx - r * NG;
            uint d0 = gg * 128u + 4u * lane;
            uint dst = r * HD + d0;
            if (r < cur_q) {
                const device float4* qp = (const device float4*)(Q + (uint64_t(q0 + r) * uint64_t(a.nh) + h) * HD + d0);
                float4 qv = tq_wht4(qp[0], lane, false);
                Qs[dst + 0u] = half(qv.x);
                Qs[dst + 1u] = half(qv.y);
                Qs[dst + 2u] = half(qv.z);
                Qs[dst + 3u] = half(qv.w);
            } else {
                Qs[dst + 0u] = half(0.0h);
                Qs[dst + 1u] = half(0.0h);
                Qs[dst + 2u] = half(0.0h);
                Qs[dst + 3u] = half(0.0h);
            }
        }
    } else {
        for (uint i = tid; i < BQ * HD; i += 128u) {
            uint r = i / HD;
            uint d = i - r * HD;
            if (r < cur_q) {
                Qs[i] = half(Q[(uint64_t(q0 + r) * uint64_t(a.nh) + h) * HD + d]);
            } else {
                Qs[i] = half(0.0h);
            }
        }
    }
    if (tid < BQ) {
        m_s[tid] = ninf;
        l_s[tid] = 0.0f;
        sc_s[tid] = 1.0f;
    }

    // Per-lane FP32 output accumulator for this simdgroup's 16 x D_SG block:
    // Each 8x8 tile has 64 elems -> 2 elems per lane (e = lane, lane + 32).
    // Across 2 vertical tiles (mi = 0, 1) and N_DT horizontal tiles (ni = 0..N_DT-1):
    // 2 * N_DT * 2 = 4 * N_DT floats/lane (8 for HD=64, 16 for HD=128, 32 for HD=256).
    float o_reg[4u * N_DT];
    for (uint i = 0u; i < 4u * N_DT; i++) o_reg[i] = 0.0f;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        // QSA tile skip: if qm != 0, check if any query row in this tile attends any block in [k0, k0+16).
        if (a.qm_ptr != 0ul) {
            if (tid == 0u) any_vis = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < cur_q) {
                uint qr = q0 + tid;
                uint row_max_k = uint(pos0) + qr;
                uint hit = 0u;
                for (uint b = 0u; b < 4u; b++) {
                    uint kp = k0 + b * 4u;
                    if (kp <= row_max_k && qsa_bit_check(QM, a.mw, qr, kp)) {
                        hit = 1u;
                        break;
                    }
                }
                if (hit != 0u) any_vis = 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (any_vis == 0u) continue;
        }

        // Load K tile [BK x HD] into KVs
        for (uint i = tid; i < BK * HD; i += 128u) {
            uint kr = i / HD;
            uint d = i - kr * HD;
            uint kp = k0 + kr;
            if (kp < k_end) {
                uint64_t off = (uint64_t(kp) * uint64_t(a.nkv) + g) * HD + d;
                KVs[i] = (FC_K_MODE == 0u) ? as_type<half>(KC[off]) : half(ldkv(KC, uint(off), HD, FC_K_MODE));
            } else {
                KVs[i] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q * K^T (16 x 16): 4 simdgroups each compute one 8x8 quadrant (qi = w >> 1, ki = w & 1)
        {
            uint qi = (w >> 1) * 8u;
            uint ki = (w & 1u) * 8u;
            simdgroup_matrix<float, 8, 8> s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d0 = 0u; d0 < HD; d0 += 8u) {
                simdgroup_matrix<half, 8, 8> qm_t, km_t;
                simdgroup_load(qm_t, Qs + qi * HD + d0, HD, ulong2(0, 0), false);
                simdgroup_load(km_t, KVs + ki * HD + d0, HD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc, qm_t, km_t, s_acc);
            }
            simdgroup_store(s_acc, Ss + qi * BK + ki, BK);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax on Ss[16 x 16] -> Ps[16 x 16] (half) and sc_s[16]
        if (tid < cur_q) {
            uint r = tid;
            uint qr = q0 + r;
            int pos_r = pos0 + int(qr);
            float row_s[BK];
            float mx = ninf;
            for (uint j = 0u; j < BK; j++) {
                uint kp = k0 + j;
                bool valid = (int(kp) <= pos_r)
                    && (a.win == 0u || int(kp) + int(a.win) > pos_r)
                    && (a.qm_ptr == 0ul || qsa_bit_check(QM, a.mw, qr, kp));
                float v = valid ? (Ss[r * BK + j] * a.scale) : ninf;
                row_s[j] = v;
                mx = max(mx, v);
            }
            if (mx == ninf) {
                sc_s[r] = 1.0f;
                for (uint j = 0u; j < BK; j++) Ps[r * BK + j] = half(0.0h);
            } else {
                float m_old = m_s[r];
                float mn = max(m_old, mx);
                float alpha = expf_(m_old - mn);
                float row_l = 0.0f;
                for (uint j = 0u; j < BK; j++) {
                    float pv = expf_(row_s[j] - mn);
                    row_l += pv;
                    Ps[r * BK + j] = half(pv);
                }
                l_s[r] = fma(l_s[r], alpha, row_l);
                m_s[r] = mn;
                sc_s[r] = alpha;
            }
        } else if (tid < BQ) {
            sc_s[tid] = 1.0f;
            for (uint j = 0u; j < BK; j++) Ps[tid * BK + j] = half(0.0h);
        }

        // Load V tile [BK x HD] into KVs (safe: S already computed from K)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < BK * HD; i += 128u) {
            uint vr = i / HD;
            uint d = i - vr * HD;
            uint kp = k0 + vr;
            if (kp < k_end) {
                uint64_t off = (uint64_t(kp) * uint64_t(a.nkv) + g) * HD + d;
                KVs[i] = (FC_V_MODE == 0u) ? as_type<half>(VC[off]) : half(ldkv(VC, uint(off), HD, FC_V_MODE));
            } else {
                KVs[i] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // PV = P * V: simdgroup w owns columns [w * D_SG .. (w+1) * D_SG) across all 16 Q rows.
        // Reuse Ss (256 floats = 4 * 64) as per-simdgroup 8x8 float scratch!
        threadgroup float* my_os = Ss + w * 64u;
        for (uint mi = 0u; mi < 2u; mi++) {
            simdgroup_matrix<half, 8, 8> p0, p1;
            simdgroup_load(p0, Ps + (mi * 8u) * BK + 0u, BK, ulong2(0, 0), false);
            simdgroup_load(p1, Ps + (mi * 8u) * BK + 8u, BK, ulong2(0, 0), false);
            for (uint ni = 0u; ni < N_DT; ni++) {
                uint d_col = w * D_SG + ni * 8u;
                simdgroup_matrix<half, 8, 8> v0, v1;
                simdgroup_load(v0, KVs + 0u * HD + d_col, HD, ulong2(0, 0), false);
                simdgroup_load(v1, KVs + 8u * HD + d_col, HD, ulong2(0, 0), false);
                simdgroup_matrix<float, 8, 8> pv = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(pv, p0, v0, pv);
                simdgroup_multiply_accumulate(pv, p1, v1, pv);
                simdgroup_store(pv, my_os, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint st = 0u; st < 2u; st++) {
                    uint e = lane + st * 32u;
                    uint r = mi * 8u + (e >> 3);
                    uint idx = (mi * N_DT + ni) * 2u + st;
                    o_reg[idx] = fma(o_reg[idx], sc_s[r], my_os[e]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: sink, normalize by l_s[r], optional TurboQuant V inverse-WHT, optional Q-gate sigmoid, store to OUT
    float sk = (a.sink_ptr != 0ul) ? SINK[h] : ninf;
    if (FC_V_MODE >= 4u && HD >= 128u) {
        for (uint mi = 0u; mi < 2u; mi++) {
            for (uint ni = 0u; ni < N_DT; ni++) {
                uint d_col = w * D_SG + ni * 8u;
                for (uint st = 0u; st < 2u; st++) {
                    uint e = lane + st * 32u;
                    uint r = mi * 8u + (e >> 3);
                    uint d = d_col + (e & 7u);
                    if (r < cur_q) {
                        float mr = m_s[r];
                        float lr = l_s[r];
                        float o_val = o_reg[(mi * N_DT + ni) * 2u + st];
                        if (a.sink_ptr != 0ul) {
                            float mn = max(mr, sk);
                            float cs = expf_(mr - mn);
                            lr = fma(lr, cs, expf_(sk - mn));
                            o_val *= cs;
                        }
                        float ro = (lr > 0.0f) ? (o_val / lr) : 0.0f;
                        Qs[r * HD + d] = half(ro);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr uint NG = (HD >= 128u) ? (HD / 128u) : 1u;
        for (uint idx = w; idx < cur_q * NG; idx += 4u) {
            uint r = idx / NG;
            uint gg = idx - r * NG;
            uint d0 = gg * 128u + 4u * lane;
            uint src = r * HD + d0;
            float4 ov = float4(float(Qs[src + 0u]), float(Qs[src + 1u]), float(Qs[src + 2u]), float(Qs[src + 3u]));
            ov = tq_wht4(ov, lane, true);
            uint qr = q0 + r;
            uint64_t out_base = (uint64_t(qr) * uint64_t(a.nh) + h) * HD + d0;
            if (a.qg_ptr != 0ul) {
                uint64_t qg_base = (uint64_t(qr) * uint64_t(a.nh) + h) * 2ul * HD + HD + d0;
                ov.x *= sigmoid(QG[qg_base + 0u]);
                ov.y *= sigmoid(QG[qg_base + 1u]);
                ov.z *= sigmoid(QG[qg_base + 2u]);
                ov.w *= sigmoid(QG[qg_base + 3u]);
            }
            OUT[out_base + 0u] = ov.x;
            OUT[out_base + 1u] = ov.y;
            OUT[out_base + 2u] = ov.z;
            OUT[out_base + 3u] = ov.w;
        }
    } else {
        for (uint mi = 0u; mi < 2u; mi++) {
            for (uint ni = 0u; ni < N_DT; ni++) {
                uint d_col = w * D_SG + ni * 8u;
                for (uint st = 0u; st < 2u; st++) {
                    uint e = lane + st * 32u;
                    uint r = mi * 8u + (e >> 3);
                    uint d = d_col + (e & 7u);
                    if (r < cur_q) {
                        uint qr = q0 + r;
                        float mr = m_s[r];
                        float lr = l_s[r];
                        float o_val = o_reg[(mi * N_DT + ni) * 2u + st];
                        if (a.sink_ptr != 0ul) {
                            float mn = max(mr, sk);
                            float cs = expf_(mr - mn);
                            lr = fma(lr, cs, expf_(sk - mn));
                            o_val *= cs;
                        }
                        float ro = (lr > 0.0f) ? (o_val / lr) : 0.0f;
                        if (a.qg_ptr != 0ul) {
                            float gval = QG[(uint64_t(qr) * uint64_t(a.nh) + h) * 2ul * HD + HD + d];
                            ro *= sigmoid(gval);
                        }
                        OUT[(uint64_t(qr) * uint64_t(a.nh) + h) * HD + d] = ro;
                    }
                }
            }
        }
    }
}

kernel void attn_prefill_hd64(
    constant AttnPrefillArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint w [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half Qs[16u * 64u];
    threadgroup half KVs[16u * 64u];
    threadgroup float Ss[16u * 16u];
    threadgroup half Ps[16u * 16u];
    threadgroup float m_s[16], l_s[16], sc_s[16];
    threadgroup uint any_vis;
    attn_prefill_impl<64u>(a, Qs, KVs, Ss, Ps, m_s, l_s, sc_s, any_vis, tgid, tid, w, lane);
}

kernel void attn_prefill_hd128(
    constant AttnPrefillArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint w [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half Qs[16u * 128u];
    threadgroup half KVs[16u * 128u];
    threadgroup float Ss[16u * 16u];
    threadgroup half Ps[16u * 16u];
    threadgroup float m_s[16], l_s[16], sc_s[16];
    threadgroup uint any_vis;
    attn_prefill_impl<128u>(a, Qs, KVs, Ss, Ps, m_s, l_s, sc_s, any_vis, tgid, tid, w, lane);
}

kernel void attn_prefill_hd256(
    constant AttnPrefillArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint w [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half Qs[16u * 256u];
    threadgroup half KVs[16u * 256u];
    threadgroup float Ss[16u * 16u];
    threadgroup half Ps[16u * 16u];
    threadgroup float m_s[16], l_s[16], sc_s[16];
    threadgroup uint any_vis;
    attn_prefill_impl<256u>(a, Qs, KVs, Ss, Ps, m_s, l_s, sc_s, any_vis, tgid, tid, w, lane);
}
