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
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.t * p.ch;
    if (gid >= total) return;
    const device float* qkv = (const device float*)p.qkv_ptr;
    const device float* state = (const device float*)p.state_ptr;
    const device float* w = (const device float*)p.w_ptr;
    device float* y = (device float*)p.y_ptr;

    uint tok = gid / p.ch;
    uint c = gid - tok * p.ch;
    int kw_i = int(p.kw);
    float acc = 0.0f;
    for (int k = 0; k < kw_i; k++) {
        int s = int(tok) - (kw_i - 1) + k;
        float v = (s < 0) ? state[uint(kw_i - 1 + s) * p.ch + c] : qkv[uint(s) * p.ch + c];
        acc = fma(v, w[c * p.kw + uint(k)], acc);
    }
    y[gid] = silu(acc);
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

template <uint NC>
inline void deltanet_load(
    constant DeltaNetArgs& p,
    const device float* Y,
    const device float* BT,
    const device float* GG,
    bool need_q,
    uint tok,
    uint kh,
    uint vh,
    uint j,
    uint s,
    uint L,
    thread float4 (&k4)[NC],
    thread float4 (&q4)[NC],
    thread float& g,
    thread float& b,
    thread float& v
) {
    uint dk = p.dk;
    uint yt = tok * p.ych;
    const device float4* Y4 = (const device float4*)Y;
    uint kbase = (yt + p.nk * dk + kh * dk) >> 2;
    uint qbase = (yt + kh * dk) >> 2;
    for (uint i = 0u; i < NC; i++) {
        k4[i] = Y4[kbase + s + L * i];
        q4[i] = need_q ? Y4[qbase + s + L * i] : float4(0.0f);
    }
    g = GG[tok * p.nv + vh];
    b = BT[tok * p.nv + vh];
    v = Y[yt + 2u * p.nk * dk + vh * p.dv + j];
    if (p.dtb_ptr != 0ul) {
        const device float* dtb = (const device float*)p.dtb_ptr;
        const device float* ga = (const device float*)p.ga_ptr;
        g = softplus(g + dtb[vh]) * ga[vh];
        b = sigmoid(b);
    }
}

template <uint DK, uint NC>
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
    uint j0 = (wgid.y * 8u + warp) * R;
    uint j = j0 + (lane / L);
    if (j >= p.dv) return;

    const device float* Y = (const device float*)y_addr;
    device float4* SS4 = (device float4*)s_addr;
    const device float* BT = (const device float*)bt_addr;
    const device float* GG = (const device float*)g_addr;
    device float* OO = (device float*)o_addr;
    device float4* SNAP4 = (device float4*)p.snap_ptr;
    bool need_q = (o_addr != 0ul);

    uint row = (vh * p.dv + j) * DK;
    uint row4 = row >> 2;
    float r[4u * NC];
    for (uint i = 0u; i < NC; i++) {
        float4 tmp = SS4[row4 + s + L * i];
        r[4u * i + 0u] = tmp.x;
        r[4u * i + 1u] = tmp.y;
        r[4u * i + 2u] = tmp.z;
        r[4u * i + 3u] = tmp.w;
    }

    float4 nk4[NC], nq4[NC];
    float ng = 0.0f, nb = 0.0f, nvv = 0.0f;
    deltanet_load<NC>(p, Y, BT, GG, need_q, 0u, kh, vh, j, s, L, nk4, nq4, ng, nb, nvv);

    uint stride = (p.snap_stride > 0u) ? p.snap_stride : 1u;
    for (uint tok = 0u; tok < p.t; tok++) {
        float kk[4u * NC];
        float qv[4u * NC];
        float decay = expf_(ng);
        float bt = nb;
        float vt = nvv;
        for (uint i = 0u; i < NC; i++) {
            kk[4u * i + 0u] = nk4[i].x;
            kk[4u * i + 1u] = nk4[i].y;
            kk[4u * i + 2u] = nk4[i].z;
            kk[4u * i + 3u] = nk4[i].w;
            qv[4u * i + 0u] = nq4[i].x;
            qv[4u * i + 1u] = nq4[i].y;
            qv[4u * i + 2u] = nq4[i].z;
            qv[4u * i + 3u] = nq4[i].w;
        }
        if (tok + 1u < p.t) {
            deltanet_load<NC>(p, Y, BT, GG, need_q, tok + 1u, kh, vh, j, s, L, nk4, nq4, ng, nb, nvv);
        }

        float sk = 0.0f;
        for (uint e = 0u; e < 4u * NC; e++) {
            r[e] *= decay;
            sk = fma(r[e], kk[e], sk);
        }
        for (uint off = L >> 1; off > 0u; off >>= 1) {
            sk += simd_shuffle_xor(sk, off);
        }
        float d = bt * (vt - sk);

        if (need_q) {
            float oq = 0.0f;
            for (uint e = 0u; e < 4u * NC; e++) {
                r[e] = fma(d, kk[e], r[e]);
                oq = fma(r[e], qv[e], oq);
            }
            for (uint off = L >> 1; off > 0u; off >>= 1) {
                oq += simd_shuffle_xor(oq, off);
            }
            if (s == 0u) {
                OO[tok * p.nv * p.dv + vh * p.dv + j] = oq * p.scale;
            }
        } else {
            for (uint e = 0u; e < 4u * NC; e++) {
                r[e] = fma(d, kk[e], r[e]);
            }
        }

        if ((tok % stride) == 0u && tok + 1u < p.t && (tok / stride) < p.nsnap) {
            uint snap_row4 = (((tok / stride) * p.nv * p.dv * DK) + row) >> 2;
            for (uint i = 0u; i < NC; i++) {
                SNAP4[snap_row4 + s + L * i] = float4(
                    r[4u * i + 0u], r[4u * i + 1u], r[4u * i + 2u], r[4u * i + 3u]
                );
            }
        }
    }

    for (uint i = 0u; i < NC; i++) {
        SS4[row4 + s + L * i] = float4(
            r[4u * i + 0u], r[4u * i + 1u], r[4u * i + 2u], r[4u * i + 3u]
        );
    }
}

kernel void deltanet_dk32(
    constant DeltaNetArgs& p [[buffer(0)]],
    uint3 wgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    deltanet_impl<32u, 1u>(p, wgid, tid);
}

kernel void deltanet_dk64(
    constant DeltaNetArgs& p [[buffer(0)]],
    uint3 wgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    deltanet_impl<64u, 2u>(p, wgid, tid);
}

kernel void deltanet_dk128(
    constant DeltaNetArgs& p [[buffer(0)]],
    uint3 wgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    deltanet_impl<128u, 4u>(p, wgid, tid);
}

kernel void deltanet_dk256(
    constant DeltaNetArgs& p [[buffer(0)]],
    uint3 wgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    deltanet_impl<256u, 4u>(p, wgid, tid);
}
