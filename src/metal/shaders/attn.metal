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
    for (uint i = 0u; i < G; ++i) {
        const device float* qi = q + uint64_t(i) * HD + lane * PER;
        for (uint d = 0u; d < PER; ++d) q_reg[i * PER + d] = qi[d];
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
