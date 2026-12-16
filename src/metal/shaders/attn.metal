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
    uint64_t so = uint64_t(t) * uint64_t(a.sst);
    const device int* sel = (const device int*)a.sel_ptr;
    bool sp = (a.sel_ptr != 0ul) && (sel[so] >= 0);
    uint base = 0u;
    uint sp_lo = 0u;
    uint n_pos = 0u;
    if (sp) {
        uint sel_len = uint(sel[so]);
        uint sp_hi = sel_len;
        if (a.win > 0 && sel_len > 0u) {
            int lo_pos = max(pos + 1 - a.win, 0);
            uint lo = 0u, hi = sel_len;
            while (lo < hi) {
                uint mid = lo + ((hi - lo) >> 1u);
                if (sel[so + 1ul + uint64_t(mid)] < lo_pos) lo = mid + 1u;
                else hi = mid;
            }
            sp_lo = lo;
            lo = sp_lo;
            hi = sel_len;
            while (lo < hi) {
                uint mid = lo + ((hi - lo) >> 1u);
                if (sel[so + 1ul + uint64_t(mid)] <= pos) lo = mid + 1u;
                else hi = mid;
            }
            sp_hi = lo;
        }
        n_pos = sp_hi - sp_lo;
    } else {
        base = (a.win > 0) ? uint(max(pos + 1 - a.win, 0)) : 0u;
        n_pos = uint(pos) + 1u - base;
    }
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
            uint cell_pos = sp ? uint(sel[so + 1ul + uint64_t(sp_lo + c_idx)]) : (base + c_idx);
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
            } else if (FC_K_MODE == 1u) {
                uint64_t row_idx = uint64_t(cell_pos) * uint64_t(a.nkv) + g;
                uint64_t row_off = row_idx * uint64_t(HD + HD / 16u);
                const device uint8_t* rp = (const device uint8_t*)kc + row_off;
                half d_sc = ((const device half*)(rp + HD))[(lane * PER) >> 5u];
                const device int8_t* qp = (const device int8_t*)(rp + lane * PER);
                if (PER == 2u) {
                    char2 qv = *((const device char2*)qp);
                    float2 kv = float2(half2(qv) * d_sc);
                    kf[0] = kv.x;
                    kf[1] = kv.y;
                } else {
                    const device char4* q4 = (const device char4*)qp;
                    for (uint d = 0u; d < PER / 4u; ++d) {
                        char4 qv = q4[d];
                        float4 kv = float4(half4(qv) * d_sc);
                        kf[4u * d] = kv.x;
                        kf[4u * d + 1u] = kv.y;
                        kf[4u * d + 2u] = kv.z;
                        kf[4u * d + 3u] = kv.w;
                    }
                }
            } else {
                for (uint d = 0u; d < PER; ++d) kf[d] = ldkv(kc, elem_off + uint64_t(d), HD, FC_K_MODE);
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
            float e = (mn == ninf) ? 0.0f : expf_(s - mn);
            float cs = (mn == ninf) ? 1.0f : expf_(m - mn);
            ss[w * C + lane] = e;
            l = fma(l, cs, simd_sum(e));
            m = mn;
            if (lane == 0u) sc[w] = cs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0u; j < J; ++j) {
            uint tt = c0 + w * J + j;
            uint c_idx = min(tt, p1 - 1u);
            uint cell_pos = sp ? uint(sel[so + 1ul + uint64_t(sp_lo + c_idx)]) : (base + c_idx);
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
            } else if (FC_V_MODE == 1u) {
                uint64_t row_idx = uint64_t(cell_pos) * uint64_t(a.nkv) + g;
                uint64_t row_off = row_idx * uint64_t(HD + HD / 16u);
                const device uint8_t* rp = (const device uint8_t*)vc + row_off;
                half d_sc = ((const device half*)(rp + HD))[(lane * PER) >> 5u];
                const device int8_t* qp = (const device int8_t*)(rp + lane * PER);
                if (PER == 2u) {
                    char2 qv = *((const device char2*)qp);
                    float2 vv = float2(half2(qv) * d_sc);
                    vf[0] = vv.x;
                    vf[1] = vv.y;
                } else {
                    const device char4* q4 = (const device char4*)qp;
                    for (uint d = 0u; d < PER / 4u; ++d) {
                        char4 qv = q4[d];
                        float4 vv = float4(half4(qv) * d_sc);
                        vf[4u * d] = vv.x;
                        vf[4u * d + 1u] = vv.y;
                        vf[4u * d + 2u] = vv.z;
                        vf[4u * d + 3u] = vv.w;
                    }
                }
            } else {
                for (uint d = 0u; d < PER; ++d) vf[d] = ldkv(vc, elem_off + uint64_t(d), HD, FC_V_MODE);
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
    bool empty = (M == ninf);
    if (tid < ns) ws[tid] = empty ? 0.0f : expf_(ws[tid] - M);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float L = 0.0f;
    if (!empty) {
        for (uint s = 0u; s < ns; ++s) L = fma(part[pp + s * (hd + 2u) + hd + 1u], ws[s], L);
        if (a.sink_ptr != 0ul) L += expf_(sk - M);
    }

    uint nt = grid_dim.z;
    uint n_total = nh * hd;
    if (empty || L == 0.0f) {
        for (uint d = tid; d < hd; d += 256u) {
            uint64_t out_i = (uint64_t(z) * uint64_t(nh) + h) * hd + d;
            out[out_i] = 0.0f;
            if (a.xq_ptr != 0ul) {
                ((device int8_t*)a.xq_ptr)[out_i] = int8_t(0);
                if ((lane & 31u) == 0u) {
                    device float* xd = (device float*)((device uint8_t*)a.xq_ptr + uint64_t(nt) * uint64_t(n_total));
                    xd[out_i >> 5] = 0.0f;
                }
            }
        }
        return;
    }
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
inline void load_kv_tile(
    threadgroup half* KVs,
    const device uint16_t* base_ptr,
    uint mode,
    uint k0,
    uint k_end,
    uint nkv,
    uint g,
    uint tid
) {
    constexpr uint PER_LD = HD / 16u;
    uint kr = tid >> 4u;
    uint d0 = (tid & 15u) * PER_LD;
    uint kp = k0 + kr;
    threadgroup half4* dst4 = (threadgroup half4*)(KVs + kr * HD + d0);
    if (kp >= k_end) {
        for (uint j = 0u; j < PER_LD / 4u; ++j) dst4[j] = half4(0.0h);
        return;
    }
    if (mode == 0u) {
        uint64_t off = (uint64_t(kp) * uint64_t(nkv) + g) * HD + d0;
        const device half4* src4 = (const device half4*)(base_ptr + off);
        for (uint j = 0u; j < PER_LD / 4u; ++j) dst4[j] = src4[j];
    } else if (mode == 1u) {
        uint64_t row_idx = uint64_t(kp) * uint64_t(nkv) + g;
        uint64_t row_off = row_idx * uint64_t(HD + HD / 16u);
        const device uint8_t* rp = (const device uint8_t*)base_ptr + row_off;
        half d_h = ((const device half*)(rp + HD))[d0 >> 5u];
        const device char4* q4 = (const device char4*)(rp + d0);
        for (uint j = 0u; j < PER_LD / 4u; ++j) dst4[j] = half4(q4[j]) * d_h;
    } else {
        uint64_t off = (uint64_t(kp) * uint64_t(nkv) + g) * HD + d0;
        for (uint j = 0u; j < PER_LD; ++j) {
            KVs[kr * HD + d0 + j] = half(ldkv(base_ptr, off + uint64_t(j), HD, mode));
        }
    }
}

template <uint HD, uint QH>
inline void attn_prefill_impl(
    constant AttnPrefillArgs& a,
    threadgroup half* Qs,
    threadgroup half* KVs,
    threadgroup float* Ss,
    threadgroup half* Ps,
    threadgroup float* m_s,
    threadgroup float* l_s,
    threadgroup float* sc_s,
    threadgroup uint* any_vis,
    threadgroup uint* skip_pv_blk,
    threadgroup uint* rescale_blk,
    threadgroup uint* tok_vis,
    uint2 tgid,
    uint tid,
    uint w,
    uint lane
) {
    constexpr uint BQ = 32u;
    constexpr uint QT = BQ / QH;         // query tokens per TG: 32 (QH=1), 8 (QH=4), 4 (QH=8)
    constexpr uint BK = 16u;
    constexpr uint D_SG = HD / 4u;       // 16, 32, or 64
    constexpr uint N_DT = D_SG / 8u;     // 2, 4, or 8 tiles of 8x8 along D per simdgroup

    uint q0 = tgid.x * QT;
    if (q0 >= a.t) return;
    uint cur_qt = min(QT, a.t - q0);
    uint h0 = tgid.y * QH;
    uint g = h0 / (a.nh / a.nkv);
    int pos0 = ((const device int*)a.step_ptr)[0];
    uint k_end = uint(pos0) + q0 + cur_qt; // exclusive upper bound of keys attended by this Q tile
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

    // Load Q[q0..q0+cur_qt, h0..h0+QH, 0..HD] into Qs[32 * HD] (with WHT forward rotation when FC_K_MODE >= 4)
    if (FC_K_MODE >= 4u && HD >= 128u) {
        constexpr uint NG = (HD >= 128u) ? (HD / 128u) : 1u;
        for (uint idx = w; idx < BQ * NG; idx += 8u) {
            uint r = idx / NG;
            uint gg = idx - r * NG;
            uint qt = r / QH;
            uint qh = r - qt * QH;
            uint d0 = gg * 128u + 4u * lane;
            uint dst = r * HD + d0;
            if (qt < cur_qt) {
                const device float4* qp = (const device float4*)(Q + (uint64_t(q0 + qt) * uint64_t(a.nh) + (h0 + qh)) * HD + d0);
                float4 qv = tq_wht4(qp[0], lane, false);
                ((threadgroup half4*)(Qs + dst))[0] = half4(qv);
            } else {
                ((threadgroup half4*)(Qs + dst))[0] = half4(0.0h);
            }
        }
    } else {
        constexpr uint HD4 = HD / 4u;
        threadgroup half4* Qs4 = (threadgroup half4*)Qs;
        for (uint v = tid; v < BQ * HD4; v += 256u) {
            uint r = v / HD4;
            uint d4 = v - r * HD4;
            uint qt = r / QH;
            uint qh = r - qt * QH;
            if (qt < cur_qt) {
                const device float4* qp = (const device float4*)(Q + (uint64_t(q0 + qt) * uint64_t(a.nh) + (h0 + qh)) * HD);
                Qs4[v] = half4(qp[d4]);
            } else {
                Qs4[v] = half4(0.0h);
            }
        }
    }
    if (tid < BQ) {
        m_s[tid] = ninf;
        l_s[tid] = 0.0f;
        sc_s[tid] = 1.0f;
    }
    if (tid < 4u) {
        tok_vis[tid] = 1u;
    }

    // Persistent FP32 simdgroup_matrix accumulators: 8 simdgroups arranged as 2 Q-halves x 4 D-quarters.
    uint wg_m = w >> 2u;
    uint wg_n = w & 3u;
    simdgroup_matrix<float, 8, 8> o_acc[2u * N_DT];
    for (uint i = 0u; i < 2u * N_DT; ++i) {
        o_acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint qsa_iter = 0u;
    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        // QSA tile skip with 128-key word fast-skip and 16-key nibble check (1 barrier per skipped region).
        if (a.qm_ptr != 0ul) {
            uint par = (qsa_iter++) & 1u;
            if (tid < 32u) {
                uint word = 0u;
                uint nib = 0u;
                if (tid < cur_qt) {
                    uint qr = q0 + tid;
                    uint row_max_k = uint(pos0) + qr;
                    if (k0 <= row_max_k) {
                        word = QM[uint64_t(qr) * uint64_t(a.mw) + uint64_t(k0 >> 7u)];
                        if (word != 0u) {
                            uint n = (word >> ((k0 >> 2u) & 28u)) & 0xFu;
                            if (k0 + 12u > row_max_k) {
                                uint max_b = (row_max_k - k0) >> 2u;
                                n &= ((1u << (max_b + 1u)) - 1u);
                            }
                            nib = n;
                        }
                    }
                }
                if (QH == 8u && tid < 4u) {
                    tok_vis[tid] = (nib != 0u) ? 1u : 0u;
                }
                uint any_w = simd_any(word != 0u) ? 1u : 0u;
                uint any_n = simd_any(nib != 0u) ? 1u : 0u;
                if (tid == 0u) {
                    if ((k0 & 127u) == 0u && any_w == 0u) {
                        any_vis[par] = 2u; // skip full 128-key super-tile
                    } else {
                        any_vis[par] = any_n;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint av = any_vis[par];
            if (av == 2u) {
                k0 += 112u;
                continue;
            }
            if (av == 0u) continue;
        }

        // Vectorized load K tile [16 x HD] into KVs
        load_kv_tile<HD>(KVs, KC, FC_K_MODE, k0, k_end, a.nkv, g, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q * K^T (32 x 16): 8 simdgroups each compute one 8x8 tile (qi = (w>>1)*8, ki = (w&1)*8)
        {
            uint qb = w >> 1u;
            if (QH != 8u || a.qm_ptr == 0ul || tok_vis[qb] != 0u) {
                uint qi = qb * 8u;
                uint ki = (w & 1u) * 8u;
                simdgroup_matrix<float, 8, 8> s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (uint d0 = 0u; d0 < HD; d0 += 16u) {
                    simdgroup_matrix<half, 8, 8> qm0, km0, qm1, km1;
                    simdgroup_load(qm0, Qs + qi * HD + d0, HD, ulong2(0, 0), false);
                    simdgroup_load(km0, KVs + ki * HD + d0, HD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_acc, qm0, km0, s_acc);
                    simdgroup_load(qm1, Qs + qi * HD + d0 + 8u, HD, ulong2(0, 0), false);
                    simdgroup_load(km1, KVs + ki * HD + d0 + 8u, HD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_acc, qm1, km1, s_acc);
                }
                simdgroup_store(s_acc, Ss + qi * BK + ki, BK);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax on Ss[32 x 16] -> Ps[32 x 16] (simdgroup 0) overlapped with V tile load (all threads)
        if (tid < BQ) {
            uint r = tid;
            uint qt = r / QH;
            bool has_valid = false;
            bool need_rescale = false;
            if (qt < cur_qt && (QH != 8u || a.qm_ptr == 0ul || tok_vis[qt] != 0u)) {
                uint qr = q0 + qt;
                int pos_r = pos0 + int(qr);
                uint qsa_nib = 0xFu;
                if (a.qm_ptr != 0ul) {
                    qsa_nib = (QM[uint64_t(qr) * uint64_t(a.mw) + uint64_t(k0 >> 7u)] >> ((k0 >> 2u) & 28u)) & 0xFu;
                }
                float row_s[BK];
                float mx = ninf;
                for (uint j = 0u; j < BK; j++) {
                    uint kp = k0 + j;
                    bool valid = (int(kp) <= pos_r)
                        && (a.win == 0u || int(kp) + int(a.win) > pos_r)
                        && (((qsa_nib >> (j >> 2u)) & 1u) != 0u);
                    float v = valid ? (Ss[r * BK + j] * a.scale) : ninf;
                    row_s[j] = v;
                    mx = max(mx, v);
                }
                if (mx == ninf) {
                    sc_s[r] = 1.0f;
                    for (uint j = 0u; j < BK; j++) Ps[r * BK + j] = half(0.0h);
                } else {
                    has_valid = true;
                    float m_old = m_s[r];
                    float mn = max(m_old, mx);
                    float alpha = expf_(m_old - mn);
                    need_rescale = (alpha != 1.0f);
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
            } else {
                sc_s[r] = 1.0f;
                for (uint j = 0u; j < BK; j++) Ps[r * BK + j] = half(0.0h);
            }
            uint v_any = has_valid ? 1u : 0u;
            v_any |= simd_shuffle_xor(v_any, 1u);
            v_any |= simd_shuffle_xor(v_any, 2u);
            v_any |= simd_shuffle_xor(v_any, 4u);
            uint r_any = need_rescale ? 1u : 0u;
            r_any |= simd_shuffle_xor(r_any, 1u);
            r_any |= simd_shuffle_xor(r_any, 2u);
            r_any |= simd_shuffle_xor(r_any, 4u);
            if ((tid & 7u) == 0u) {
                uint qb = tid >> 3u;
                skip_pv_blk[qb] = (v_any == 0u) ? 1u : 0u;
                rescale_blk[qb] = r_any;
            }
        }

        // Load V tile [16 x HD] into KVs (KVs is dead after S = Q * K^T)
        load_kv_tile<HD>(KVs, VC, FC_V_MODE, k0, k_end, a.nkv, g, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // PV = P * V: persistent simdgroup_matrix accumulators with lazy rescale and per-block QSA skip.
        // Ss (512 floats = 8 * 64) serves as per-simdgroup 8x8 scratch only when rescaling.
        threadgroup float* my_os = Ss + w * 64u;
        for (uint mi = 0u; mi < 2u; ++mi) {
            uint qb = wg_m * 2u + mi;
            if (skip_pv_blk[qb] != 0u) continue;
            if (rescale_blk[qb] != 0u) {
                for (uint ni = 0u; ni < N_DT; ++ni) {
                    simdgroup_store(o_acc[mi * N_DT + ni], my_os, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint st = 0u; st < 2u; ++st) {
                        uint e = lane + st * 32u;
                        my_os[e] *= sc_s[qb * 8u + (e >> 3u)];
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_load(o_acc[mi * N_DT + ni], my_os, 8u);
                }
            }
            simdgroup_matrix<half, 8, 8> p0, p1;
            simdgroup_load(p0, Ps + (qb * 8u) * BK + 0u, BK, ulong2(0, 0), false);
            simdgroup_load(p1, Ps + (qb * 8u) * BK + 8u, BK, ulong2(0, 0), false);
            for (uint ni = 0u; ni < N_DT; ++ni) {
                uint d_col = wg_n * D_SG + ni * 8u;
                simdgroup_matrix<half, 8, 8> v0, v1;
                simdgroup_load(v0, KVs + 0u * HD + d_col, HD, ulong2(0, 0), false);
                simdgroup_load(v1, KVs + 8u * HD + d_col, HD, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_acc[mi * N_DT + ni], p0, v0, o_acc[mi * N_DT + ni]);
                simdgroup_multiply_accumulate(o_acc[mi * N_DT + ni], p1, v1, o_acc[mi * N_DT + ni]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: flush persistent o_acc through my_os, apply sink / norm / optional TurboQuant WHT / Q-gate
    threadgroup float* my_os = Ss + w * 64u;
    if (FC_V_MODE >= 4u && HD >= 128u) {
        for (uint mi = 0u; mi < 2u; ++mi) {
            uint qb = wg_m * 2u + mi;
            for (uint ni = 0u; ni < N_DT; ++ni) {
                simdgroup_store(o_acc[mi * N_DT + ni], my_os, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint d_col = wg_n * D_SG + ni * 8u;
                for (uint st = 0u; st < 2u; ++st) {
                    uint e = lane + st * 32u;
                    uint r = qb * 8u + (e >> 3u);
                    uint qt = r / QH;
                    uint qh = r - qt * QH;
                    uint d = d_col + (e & 7u);
                    if (qt < cur_qt) {
                        uint h = h0 + qh;
                        float sk = (a.sink_ptr != 0ul) ? SINK[h] : ninf;
                        float mr = m_s[r];
                        float lr = l_s[r];
                        float o_val = my_os[e];
                        if (a.sink_ptr != 0ul) {
                            float mn = max(mr, sk);
                            if (mn != ninf) {
                                float cs = expf_(mr - mn);
                                lr = fma(lr, cs, expf_(sk - mn));
                                o_val *= cs;
                            }
                        }
                        float ro = (lr > 0.0f) ? (o_val / lr) : 0.0f;
                        Qs[r * HD + d] = half(ro);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr uint NG = (HD >= 128u) ? (HD / 128u) : 1u;
        for (uint idx = w; idx < cur_qt * QH * NG; idx += 8u) {
            uint r = idx / NG;
            uint gg = idx - r * NG;
            uint qt = r / QH;
            uint qh = r - qt * QH;
            uint d0 = gg * 128u + 4u * lane;
            uint src = r * HD + d0;
            float4 ov = float4(float(Qs[src + 0u]), float(Qs[src + 1u]), float(Qs[src + 2u]), float(Qs[src + 3u]));
            ov = tq_wht4(ov, lane, true);
            uint qr = q0 + qt;
            uint h = h0 + qh;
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
        for (uint mi = 0u; mi < 2u; ++mi) {
            uint qb = wg_m * 2u + mi;
            for (uint ni = 0u; ni < N_DT; ++ni) {
                simdgroup_store(o_acc[mi * N_DT + ni], my_os, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint d_col = wg_n * D_SG + ni * 8u;
                for (uint st = 0u; st < 2u; ++st) {
                    uint e = lane + st * 32u;
                    uint r = qb * 8u + (e >> 3u);
                    uint qt = r / QH;
                    uint qh = r - qt * QH;
                    uint d = d_col + (e & 7u);
                    if (qt < cur_qt) {
                        uint qr = q0 + qt;
                        uint h = h0 + qh;
                        float sk = (a.sink_ptr != 0ul) ? SINK[h] : ninf;
                        float mr = m_s[r];
                        float lr = l_s[r];
                        float o_val = my_os[e];
                        if (a.sink_ptr != 0ul) {
                            float mn = max(mr, sk);
                            if (mn != ninf) {
                                float cs = expf_(mr - mn);
                                lr = fma(lr, cs, expf_(sk - mn));
                                o_val *= cs;
                            }
                        }
                        float ro = (lr > 0.0f) ? (o_val / lr) : 0.0f;
                        if (a.qg_ptr != 0ul) {
                            float gval = QG[(uint64_t(qr) * uint64_t(a.nh) + h) * 2ul * HD + HD + d];
                            ro *= sigmoid(gval);
                        }
                        OUT[(uint64_t(qr) * uint64_t(a.nh) + h) * HD + d] = ro;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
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
    threadgroup half Qs[32u * 64u];
    threadgroup half KVs[16u * 64u];
    threadgroup float Ss[32u * 16u];
    threadgroup half Ps[32u * 16u];
    threadgroup float m_s[32], l_s[32], sc_s[32];
    threadgroup uint any_vis[2], skip_pv_blk[4], rescale_blk[4], tok_vis[4];
    attn_prefill_impl<64u, 1u>(a, Qs, KVs, Ss, Ps, m_s, l_s, sc_s, any_vis, skip_pv_blk, rescale_blk, tok_vis, tgid, tid, w, lane);
}

kernel void attn_prefill_hd128(
    constant AttnPrefillArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint w [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half Qs[32u * 128u];
    threadgroup half KVs[16u * 128u];
    threadgroup float Ss[32u * 16u];
    threadgroup half Ps[32u * 16u];
    threadgroup float m_s[32], l_s[32], sc_s[32];
    threadgroup uint any_vis[2], skip_pv_blk[4], rescale_blk[4], tok_vis[4];
    attn_prefill_impl<128u, 1u>(a, Qs, KVs, Ss, Ps, m_s, l_s, sc_s, any_vis, skip_pv_blk, rescale_blk, tok_vis, tgid, tid, w, lane);
}

kernel void attn_prefill_hd128_g4(
    constant AttnPrefillArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint w [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half Qs[32u * 128u];
    threadgroup half KVs[16u * 128u];
    threadgroup float Ss[32u * 16u];
    threadgroup half Ps[32u * 16u];
    threadgroup float m_s[32], l_s[32], sc_s[32];
    threadgroup uint any_vis[2], skip_pv_blk[4], rescale_blk[4], tok_vis[4];
    attn_prefill_impl<128u, 4u>(a, Qs, KVs, Ss, Ps, m_s, l_s, sc_s, any_vis, skip_pv_blk, rescale_blk, tok_vis, tgid, tid, w, lane);
}

kernel void attn_prefill_hd128_g8(
    constant AttnPrefillArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint w [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half Qs[32u * 128u];
    threadgroup half KVs[16u * 128u];
    threadgroup float Ss[32u * 16u];
    threadgroup half Ps[32u * 16u];
    threadgroup float m_s[32], l_s[32], sc_s[32];
    threadgroup uint any_vis[2], skip_pv_blk[4], rescale_blk[4], tok_vis[4];
    attn_prefill_impl<128u, 8u>(a, Qs, KVs, Ss, Ps, m_s, l_s, sc_s, any_vis, skip_pv_blk, rescale_blk, tok_vis, tgid, tid, w, lane);
}

kernel void attn_prefill_hd256(
    constant AttnPrefillArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint w [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half Qs[32u * 256u];
    threadgroup half KVs[16u * 256u];
    threadgroup float Ss[32u * 16u];
    threadgroup half Ps[32u * 16u];
    threadgroup float m_s[32], l_s[32], sc_s[32];
    threadgroup uint any_vis[2], skip_pv_blk[4], rescale_blk[4], tok_vis[4];
    attn_prefill_impl<256u, 1u>(a, Qs, KVs, Ss, Ps, m_s, l_s, sc_s, any_vis, skip_pv_blk, rescale_blk, tok_vis, tgid, tid, w, lane);
}

kernel void attn_prefill_hd256_g4(
    constant AttnPrefillArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint w [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half Qs[32u * 256u];
    threadgroup half KVs[16u * 256u];
    threadgroup float Ss[32u * 16u];
    threadgroup half Ps[32u * 16u];
    threadgroup float m_s[32], l_s[32], sc_s[32];
    threadgroup uint any_vis[2], skip_pv_blk[4], rescale_blk[4], tok_vis[4];
    attn_prefill_impl<256u, 4u>(a, Qs, KVs, Ss, Ps, m_s, l_s, sc_s, any_vis, skip_pv_blk, rescale_blk, tok_vis, tgid, tid, w, lane);
}

kernel void attn_prefill_hd256_g8(
    constant AttnPrefillArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint w [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half Qs[32u * 256u];
    threadgroup half KVs[16u * 256u];
    threadgroup float Ss[32u * 16u];
    threadgroup half Ps[32u * 16u];
    threadgroup float m_s[32], l_s[32], sc_s[32];
    threadgroup uint any_vis[2], skip_pv_blk[4], rescale_blk[4], tok_vis[4];
    attn_prefill_impl<256u, 8u>(a, Qs, KVs, Ss, Ps, m_s, l_s, sc_s, any_vis, skip_pv_blk, rescale_blk, tok_vis, tgid, tid, w, lane);
}
