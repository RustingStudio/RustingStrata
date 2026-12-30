// Gated DeltaNet recurrent scan and causal sequence convolution kernels.

struct ConvSeqArgs {
    uint64_t qkv_ptr;
    uint64_t state_ptr;
    uint64_t w_ptr;
    uint64_t y_ptr;
    uint ch;
    uint kw;
    uint t;
    uint _pad;
};

kernel void conv_seq_op(
    constant ConvSeqArgs& p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint tok = gid.y;
    if (c >= p.ch || tok >= p.t) return;
    const device float* qkv = (const device float*)p.qkv_ptr;
    const device float* state = (const device float*)p.state_ptr;
    const device float* w = (const device float*)p.w_ptr;
    device float* y = (device float*)p.y_ptr;

    if (p.kw == 4u) {
        float4 ww = ((const device float4*)w)[c];
        float v0 = (tok >= 3u) ? qkv[(tok - 3u) * p.ch + c] : state[tok * p.ch + c];
        float v1 = (tok >= 2u) ? qkv[(tok - 2u) * p.ch + c] : state[(tok + 1u) * p.ch + c];
        float v2 = (tok >= 1u) ? qkv[(tok - 1u) * p.ch + c] : state[(tok + 2u) * p.ch + c];
        float v3 = qkv[tok * p.ch + c];
        float acc = fma(v3, ww.w, fma(v2, ww.z, fma(v1, ww.y, v0 * ww.x)));
        y[tok * p.ch + c] = silu(acc);
        return;
    }

    int kw_i = int(p.kw);
    float acc = 0.0f;
    for (int k = 0; k < kw_i; k++) {
        int s = int(tok) - (kw_i - 1) + k;
        float v = (s < 0) ? state[uint(kw_i - 1 + s) * p.ch + c] : qkv[uint(s) * p.ch + c];
        acc = fma(v, w[c * p.kw + uint(k)], acc);
    }
    y[tok * p.ch + c] = silu(acc);
}

struct ConvStateArgs {
    uint64_t qkv_ptr;
    uint64_t state_ptr;
    uint64_t snap_ptr;
    uint ch;
    uint kw;
    uint t;
    uint nsnap;
};

kernel void conv_state_op(
    constant ConvStateArgs& p [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c = gid;
    if (c >= p.ch) return;
    const device float* qkv = (const device float*)p.qkv_ptr;
    device float* state = (device float*)p.state_ptr;
    device float* snap = (device float*)p.snap_ptr;

    int kw_i = int(p.kw);
    int k1 = kw_i - 1;
    uint ns = (p.t > 1u) ? min(p.nsnap, p.t - 1u) : 0u;
    for (uint n = 1u; n <= ns; n++) {
        for (int k = 0; k < k1; k++) {
            int s = int(n) - k1 + k;
            float v = (s < 0) ? state[uint(k1 + s) * p.ch + c] : qkv[uint(s) * p.ch + c];
            snap[((n - 1u) * uint(k1) + uint(k)) * p.ch + c] = v;
        }
    }
    for (int k = 0; k < k1; k++) {
        int s = int(p.t) - k1 + k;
        float v = (s < 0) ? state[uint(k1 + s) * p.ch + c] : qkv[uint(s) * p.ch + c];
        state[uint(k) * p.ch + c] = v;
    }
}

struct DeltaNetArgs {
    uint64_t y_ptr;
    uint64_t s_ptr;
    uint64_t beta_ptr;
    uint64_t g_ptr;
    uint64_t o_ptr;
    uint64_t snap_ptr;
    uint64_t dtb_ptr;
    uint64_t ga_ptr;
    uint64_t tab_ptr;
    uint nk;
    uint nv;
    uint ilv;
    uint dk;
    uint dv;
    float scale;
    uint t;
    uint ych;
    uint nsnap;
    uint snap_stride;
};

// Zero-barrier, low-register DeltaNet recurrent kernel:
// Holds only the state row `r4[NC]` in registers (~24 regs/thread) and reads per-token `k`/`q`
// directly from L1 cache with zero prefetch arrays and zero threadgroup barriers.
template <uint DK, uint NC, uint WARPS>
inline void deltanet_impl(
    constant DeltaNetArgs& p,
    uint3 wgid,
    uint tid
) {
    constexpr uint L = DK / (4u * NC);
    constexpr uint R = 32u / L;

    uint64_t y_addr = p.y_ptr;
    uint64_t s_addr = p.s_ptr;
    uint64_t bt_addr = p.beta_ptr;
    uint64_t g_addr = p.g_ptr;
    uint64_t o_addr = p.o_ptr;
    if (p.tab_ptr != 0ul) {
        uint z = wgid.z;
        const device uint64_t* tab = (const device uint64_t*)p.tab_ptr;
        s_addr = tab[2u * z + 1u];
        y_addr += 4ul * uint64_t(z) * uint64_t(p.ych);
        bt_addr += 4ul * uint64_t(z) * uint64_t(p.nv);
        g_addr += 4ul * uint64_t(z) * uint64_t(p.nv);
        if (o_addr != 0ul) {
            o_addr += 4ul * uint64_t(z) * uint64_t(p.nv) * uint64_t(p.dv);
        }
    }

    uint warp = tid >> 5;
    uint lane = tid & 31u;
    uint s = lane & (L - 1u);
    uint vh = wgid.x;
    uint kh = (p.ilv != 0u) ? (vh / (p.nv / p.nk)) : (vh % p.nk);
    uint j0 = (wgid.y * WARPS + warp) * R;
    uint j = j0 + (lane / L);
    if (j >= p.dv) return;

    const device float* Y = (const device float*)y_addr;
    device float4* SS4 = (device float4*)s_addr;
    const device float* BT = (const device float*)bt_addr;
    const device float* GG = (const device float*)g_addr;
    device float* OO = (device float*)o_addr;
    device float4* SNAP4 = (device float4*)p.snap_ptr;
    bool need_q = (o_addr != 0ul);
    bool y_base_aligned = ((y_addr & 15ul) == 0ul);
    float dtb_v = (p.dtb_ptr != 0ul) ? ((const device float*)p.dtb_ptr)[vh] : 0.0f;
    float ga_v  = (p.dtb_ptr != 0ul) ? ((const device float*)p.ga_ptr)[vh] : 1.0f;

    uint row = (vh * p.dv + j) * DK;
    uint row4 = row >> 2;
    float4 r4[NC];
    for (uint i = 0u; i < NC; ++i) {
        r4[i] = SS4[row4 + s + L * i];
    }

    uint stride = (p.snap_stride > 0u) ? p.snap_stride : 1u;
    uint k_off = p.nk * DK + kh * DK;
    uint q_off = kh * DK;
    uint v_off = 2u * p.nk * DK + vh * p.dv + j;
    for (uint tok = 0u; tok < p.t; ++tok) {
        uint64_t yt = uint64_t(tok) * uint64_t(p.ych);
        bool y_aligned = y_base_aligned && ((uint(yt) & 3u) == 0u);
        const device float* Yk = Y + yt + uint64_t(k_off);
        const device float* Yq = Y + yt + uint64_t(q_off);
        const device float4* Yk4 = (const device float4*)Yk;
        const device float4* Yq4 = (const device float4*)Yq;
        float g = GG[tok * p.nv + vh];
        float bt = BT[tok * p.nv + vh];
        if (p.dtb_ptr != 0ul) {
            g = softplus(g + dtb_v) * ga_v;
            bt = sigmoid(bt);
        }
        float decay = expf_(g);
        float vt = Y[yt + uint64_t(v_off)];

        float sk = 0.0f;
        if (y_aligned) {
            for (uint i = 0u; i < NC; ++i) {
                float4 st = r4[i] * decay;
                r4[i] = st;
                sk += dot(st, Yk4[s + L * i]);
            }
        } else {
            for (uint i = 0u; i < NC; ++i) {
                float4 st = r4[i] * decay;
                r4[i] = st;
                sk += dot(st, float4(*(const device packed_float4*)(Yk + 4u * (s + L * i))));
            }
        }
        for (uint off = L >> 1; off > 0u; off >>= 1) {
            sk += simd_shuffle_xor(sk, off);
        }
        float d = bt * (vt - sk);

        if (need_q) {
            float oq = 0.0f;
            if (y_aligned) {
                for (uint i = 0u; i < NC; ++i) {
                    float4 st = fma(d, Yk4[s + L * i], r4[i]);
                    r4[i] = st;
                    oq += dot(st, Yq4[s + L * i]);
                }
            } else {
                for (uint i = 0u; i < NC; ++i) {
                    uint off = 4u * (s + L * i);
                    float4 st = fma(d, float4(*(const device packed_float4*)(Yk + off)), r4[i]);
                    r4[i] = st;
                    oq += dot(st, float4(*(const device packed_float4*)(Yq + off)));
                }
            }
            for (uint off = L >> 1; off > 0u; off >>= 1) {
                oq += simd_shuffle_xor(oq, off);
            }
            if (s == 0u) {
                OO[tok * p.nv * p.dv + vh * p.dv + j] = oq * p.scale;
            }
        } else {
            if (y_aligned) {
                for (uint i = 0u; i < NC; ++i) {
                    r4[i] = fma(d, Yk4[s + L * i], r4[i]);
                }
            } else {
                for (uint i = 0u; i < NC; ++i) {
                    r4[i] = fma(d, float4(*(const device packed_float4*)(Yk + 4u * (s + L * i))), r4[i]);
                }
            }
        }

        if ((tok % stride) == 0u && tok + 1u < p.t && (tok / stride) < p.nsnap) {
            uint snap_row4 = (((tok / stride) * p.nv * p.dv * DK) + row) >> 2;
            for (uint i = 0u; i < NC; ++i) {
                SNAP4[snap_row4 + s + L * i] = r4[i];
            }
        }
    }

    for (uint i = 0u; i < NC; ++i) {
        SS4[row4 + s + L * i] = r4[i];
    }
}

kernel void deltanet_dk32(
    constant DeltaNetArgs& p [[buffer(0)]],
    uint3 wgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    deltanet_impl<32u, 1u, 8u>(p, wgid, tid);
}

kernel void deltanet_dk64(
    constant DeltaNetArgs& p [[buffer(0)]],
    uint3 wgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    deltanet_impl<64u, 2u, 8u>(p, wgid, tid);
}

kernel void deltanet_dk128(
    constant DeltaNetArgs& p [[buffer(0)]],
    uint3 wgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    deltanet_impl<128u, 4u, 8u>(p, wgid, tid);
}

kernel void deltanet_dk128_w4(
    constant DeltaNetArgs& p [[buffer(0)]],
    uint3 wgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    deltanet_impl<128u, 4u, 4u>(p, wgid, tid);
}

kernel void deltanet_dk256(
    constant DeltaNetArgs& p [[buffer(0)]],
    uint3 wgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    deltanet_impl<256u, 4u, 8u>(p, wgid, tid);
}
