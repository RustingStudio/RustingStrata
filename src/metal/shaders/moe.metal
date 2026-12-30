// Mixture-of-Experts routing, mailbox handshake, and combine kernels.

template <uint R>
inline void topk_warp(
    const device float* p,
    uint64_t b,
    uint n,
    uint k,
    float extra_scale,
    uint lane,
    uint use_sigmoid,
    thread int& id,
    thread float& w
) {
    float ninf = as_type<float>(0xff800000u);
    float v[R];
    for (uint r = 0u; r < R; r++) {
        uint i = lane + 32u * r;
        v[r] = (i < n) ? p[b + i] : ninf;
    }
    if (use_sigmoid != 0u) {
        for (uint r = 0u; r < R; r++) {
            uint i = lane + 32u * r;
            v[r] = (i < n) ? sigmoid(v[r]) : 0.0f;
        }
    } else {
        float m = ninf;
        for (uint r = 0u; r < R; r++) m = max(m, v[r]);
        m = simd_max(m);
        float s = 0.0f;
        for (uint r = 0u; r < R; r++) {
            uint i = lane + 32u * r;
            if (i < n) {
                v[r] = expf_(v[r] - m);
                s += v[r];
            } else {
                v[r] = 0.0f;
            }
        }
        s = simd_sum(s);
        for (uint r = 0u; r < R; r++) v[r] = fdiv(v[r], s);
    }

    uint taken = 0u;
    float sum = 0.0f;
    float mine = 0.0f;
    id = -1;
    for (uint j = 0u; j < k; j++) {
        uint bk = 0u;
        uint bi = 0xffffffffu;
        for (uint r = 0u; r < R; r++) {
            uint i = lane + 32u * r;
            uint key = as_type<uint>(v[r]) + 1u;
            if (i < n && ((taken >> r) & 1u) == 0u && key > bk) {
                bk = key;
                bi = i;
            }
        }
        uint mk = simd_max(bk);
        if (mk == 0u) break;
        uint cand = (bk == mk) ? bi : 0xffffffffu;
        bi = simd_min(cand);
        if (bi == 0xffffffffu) break;
        float bv = as_type<float>(mk - 1u);
        if ((bi & 31u) == lane) taken |= (1u << (bi >> 5));
        if (lane == j) {
            id = int(bi);
            mine = bv;
        }
        sum += bv;
    }
    float scale = fdiv(1.0f, max(sum, 6.103515625e-5f));
    if (extra_scale != 0.0f) scale *= extra_scale;
    w = (id >= 0) ? (mine * scale) : 0.0f;
}

struct RouterTopkArgs {
    uint64_t p_ptr;
    uint64_t ids_ptr;
    uint64_t wts_ptr;
    uint n;
    uint k;
    float extra_scale;
    uint use_sigmoid;
};

template <uint R>
inline void router_topk_impl(
    constant RouterTopkArgs& a,
    uint t,
    uint lane
) {
    const device float* p = (const device float*)a.p_ptr;
    device int* ids = (device int*)a.ids_ptr;
    device float* wts = (device float*)a.wts_ptr;
    int id;
    float w;
    topk_warp<R>(p, uint64_t(t) * uint64_t(a.n), a.n, a.k, a.extra_scale, lane, a.use_sigmoid, id, w);
    if (lane < a.k) {
        uint64_t o = uint64_t(t) * uint64_t(a.k) + uint64_t(lane);
        ids[o] = id;
        wts[o] = w;
    }
}

kernel void router_topk_r8(
    constant RouterTopkArgs& a [[buffer(0)]],
    uint wgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    router_topk_impl<8u>(a, wgid, lane);
}

kernel void router_topk_r16(
    constant RouterTopkArgs& a [[buffer(0)]],
    uint wgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    router_topk_impl<16u>(a, wgid, lane);
}

struct MoeRouteArgs {
    uint64_t p_ptr;
    uint64_t table_ptr;
    uint64_t ids_ptr;
    uint64_t wts_ptr;
    uint64_t slots_ptr;
    uint64_t wh_ptr;
    uint64_t h_ptr;
    uint64_t mb_ptr;
    uint64_t step_ptr;
    uint n;
    uint k;
    float extra_scale;
    uint nh;
    uint h_off;
    uint t_cnt;
    uint use_sigmoid;
    uint write_flag;
};

template <uint R>
inline void moe_route_impl(
    constant MoeRouteArgs& a,
    threadgroup atomic_uint& tg_miss,
    uint tid,
    uint warp,
    uint lane
) {
    const device float* p = (const device float*)a.p_ptr;
    const device int* table = (const device int*)a.table_ptr;
    device int* ids = (device int*)a.ids_ptr;
    device float* wts = (device float*)a.wts_ptr;
    device int* slots = (device int*)a.slots_ptr;
    device float* wh = (device float*)a.wh_ptr;
    const device float* h = (const device float*)a.h_ptr;
    device atomic_uint* mb_a = (device atomic_uint*)a.mb_ptr;
    const device int* step = (const device int*)a.step_ptr;

    bool mbx = (a.mb_ptr != 0ul);
    uint64_t kt = uint64_t(a.k) * uint64_t(a.t_cnt);
    if (tid == 0u) atomic_store_explicit(&tg_miss, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = warp; t < a.t_cnt; t += 8u) {
        int id;
        float w;
        topk_warp<R>(p, uint64_t(t) * uint64_t(a.n), a.n, a.k, a.extra_scale, lane, a.use_sigmoid, id, w);
        if (lane < a.k) {
            uint64_t o = uint64_t(t) * uint64_t(a.k) + uint64_t(lane);
            int s = (id >= 0) ? table[id] : -1;
            ids[o] = id;
            wts[o] = w;
            slots[o] = s;
            wh[o] = (s >= 0) ? w : 0.0f;
            if (mbx) {
                atomic_exchange_explicit(&mb_a[32ul + o], uint(id), memory_order_relaxed);
                atomic_exchange_explicit(&mb_a[32ul + kt + o], as_type<uint>(w), memory_order_relaxed);
                atomic_exchange_explicit(&mb_a[32ul + 2ul * kt + o], uint(s), memory_order_relaxed);
                if (s < 0) atomic_fetch_or_explicit(&tg_miss, 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!mbx) return;

    bool miss = (atomic_load_explicit(&tg_miss, memory_order_relaxed) != 0u);
    if (miss) {
        uint64_t total_h = uint64_t(a.nh) * uint64_t(a.t_cnt);
        for (uint64_t i = uint64_t(tid); i < total_h; i += 256ul) {
            atomic_exchange_explicit(&mb_a[uint64_t(a.h_off) + i], as_type<uint>(h[i]), memory_order_relaxed);
        }
    }
    if (tid == 0u) {
        atomic_exchange_explicit(&mb_a[1], a.t_cnt, memory_order_relaxed);
        atomic_exchange_explicit(&mb_a[8], 0u, memory_order_relaxed);
    }
    if (a.write_flag != 0u) {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint flag_idx = miss ? 0u : 2u;
            atomic_exchange_explicit(&mb_a[flag_idx], uint(step[1]), memory_order_relaxed);
        }
    }
}

struct MoeRouteSignalArgs {
    uint64_t slots_ptr;
    uint64_t mb_ptr;
    uint64_t step_ptr;
    uint kt;
    uint _pad;
};

kernel void moe_route_signal_op(
    constant MoeRouteSignalArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid != 0u) return;
    const device int* slots = (const device int*)a.slots_ptr;
    const device int* step = (const device int*)a.step_ptr;
    device atomic_uint* mb_a = (device atomic_uint*)a.mb_ptr;
    bool miss = false;
    for (uint i = 0u; i < a.kt; i++) {
        if (slots[i] < 0) {
            miss = true;
            break;
        }
    }
    uint flag_idx = miss ? 0u : 2u;
    atomic_exchange_explicit(&mb_a[flag_idx], uint(step[1]), memory_order_relaxed);
}

kernel void moe_route_r8(
    constant MoeRouteArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint tg_miss;
    moe_route_impl<8u>(a, tg_miss, tid, warp, lane);
}

kernel void moe_route_r16(
    constant MoeRouteArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint tg_miss;
    moe_route_impl<16u>(a, tg_miss, tid, warp, lane);
}

struct MoeCombineArgs {
    uint64_t x_ptr;
    uint64_t ye_ptr;
    uint64_t w_ptr;
    uint64_t sh_ptr;
    uint64_t sg_ptr;
    uint64_t mb_ptr;
    uint64_t step_ptr;
    uint64_t slots_ptr;
    uint64_t err_ptr;
    uint k;
    uint y_off;
    uint n;
    uint nt;
};

kernel void moe_combine_op(
    constant MoeCombineArgs& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]],
    uint3 wgid [[threadgroup_position_in_grid]]
) {
    uint i = gid.x;
    uint tk = wgid.y;
    uint k = a.k;
    uint n = a.n;
    if (i >= n) return;

    device float* x = (device float*)a.x_ptr;
    const device float* ye = (const device float*)a.ye_ptr;
    const device float* w = (const device float*)a.w_ptr;
    const device float* sh = (const device float*)a.sh_ptr;
    const device float* sg = (const device float*)a.sg_ptr;

    uint64_t tk64 = uint64_t(tk);
    uint64_t k64 = uint64_t(k);
    uint64_t n64 = uint64_t(n);
    uint64_t i64 = uint64_t(i);
    float y = 0.0f;
    for (uint j = 0u; j < k; j++) {
        uint64_t slot_idx = tk64 * k64 + uint64_t(j);
        float wj = w[slot_idx];
        if (wj != 0.0f) {
            y = fma(wj, ye[slot_idx * n64 + i64], y);
        }
    }
    if (a.mb_ptr != 0ul) {
        const device int* slots = (const device int*)a.slots_ptr;
        bool miss = false;
        for (uint j = 0u; j < k; j++) {
            if (slots[tk64 * k64 + uint64_t(j)] < 0) {
                miss = true;
                break;
            }
        }
        if (miss) {
            const device uint* mb = (const device uint*)a.mb_ptr;
            y += as_type<float>(mb[uint64_t(a.y_off) + tk64 * n64 + i64]);
        }
    }
    uint64_t out_idx = tk64 * n64 + i64;
    if (a.sh_ptr != 0ul) {
        y = (a.sg_ptr != 0ul)
            ? fma(sigmoid(sg[tk]), sh[out_idx], y)
            : (y + sh[out_idx]);
    }
    x[out_idx] += y;
}

struct MoeCombineSeqArgs {
    uint64_t x_ptr;
    uint64_t ye_ptr;
    uint64_t wts_ptr;
    uint64_t inv_ptr;
    uint64_t sh_ptr;
    uint64_t sg_ptr;
    uint k;
    uint n;
    uint t;
    uint _pad;
};

kernel void moe_combine_seq_op(
    constant MoeCombineSeqArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]]
) {
    uint64_t n64 = uint64_t(a.n);
    uint64_t total = uint64_t(a.t) * n64;
    uint64_t gid64 = uint64_t(gid);
    if (gid64 >= total) return;
    uint64_t tok = gid64 / n64;
    uint64_t d = gid64 - tok * n64;
    device float* x = (device float*)a.x_ptr;
    const device float* ye = (const device float*)a.ye_ptr;
    const device float* wts = (const device float*)a.wts_ptr;
    const device int* inv = (const device int*)a.inv_ptr;
    const device float* sh = (const device float*)a.sh_ptr;
    const device float* sg = (const device float*)a.sg_ptr;

    float y = 0.0f;
    for (uint j = 0u; j < a.k; j++) {
        uint64_t slot_idx = tok * uint64_t(a.k) + uint64_t(j);
        uint64_t idx = uint64_t(uint(inv[slot_idx]));
        y = fma(wts[slot_idx], ye[idx * n64 + d], y);
    }
    if (a.sh_ptr != 0ul) {
        y = (a.sg_ptr != 0ul)
            ? fma(sigmoid(sg[tok]), sh[gid64], y)
            : (y + sh[gid64]);
    }
    x[gid64] += y;
}
