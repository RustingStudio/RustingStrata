// QSA sparse attention indexer pooling, block scoring, and radix top-k selection kernels.

struct QsaPoolArgs {
    uint64_t ik_ptr;
    uint64_t ring_ptr;
    uint64_t pool_ptr;
    uint64_t w_ptr;
    uint64_t step_ptr;
    float ts_hi;
    float ts_lo;
    uint t;
    uint n_rot;
    float eps;
    uint off;
};

kernel void qsa_pool_op(
    constant QsaPoolArgs& p [[buffer(0)]],
    uint wgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sx[128];
    threadgroup float sm[4];
    uint d = tid;
    const device float* ik = (const device float*)p.ik_ptr;
    device float* ring = (device float*)p.ring_ptr;
    device float* pool = (device float*)p.pool_ptr;
    const device float* w = (const device float*)p.w_ptr;
    const device int* step = (const device int*)p.step_ptr;

    uint p0 = uint(step[0]);
    uint b = (p0 >> 2) + wgid;
    if (4u * b + 4u <= p0 + p.t) {
        float x = 0.0f;
        for (uint m = 0u; m < 4u; m++) {
            uint q = 4u * b + m;
            x += ((q >= p0) ? ik[(q - p0) * 128u + d] : ring[(q & 31u) * 128u + d]) * 0.25f;
        }
        float v = simd_sum(x * x);
        if ((d & 31u) == 0u) sm[d >> 5] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d < 32u) {
            float s = (d < 4u) ? sm[d] : 0.0f;
            s = simd_sum(s);
            if (d == 0u) sm[0] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ss = sm[0];
        sx[d] = x * fdiv(1.0f, sqrt(ss / 128.0f + p.eps)) * w[d];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint half_ = min(p.n_rot, 128u) >> 1u;
        uint rot_end = 2u * half_;
        float y = sx[d];
        if (d < rot_end) {
            uint i = (d < half_) ? d : (d - half_);
            float sn, cs;
            rope_cs(float(4u * b + p.off), float2(p.ts_hi, p.ts_lo), i, sn, cs);
            y = (d < half_)
                ? (sx[d] * cs - sx[d + half_] * sn)
                : (sx[d - half_] * sn + sx[d] * cs);
        }
        pool[b * 128u + d] = y;
    }
    if (wgid == 0u) {
        uint keep = min(p.t, 32u);
        uint start = p0 + p.t - keep;
        for (uint q = start; q < p0 + p.t; q++) {
            ring[(q & 31u) * 128u + d] = ik[(q - p0) * 128u + d];
        }
    }
}

struct QsaScoreArgs {
    uint64_t q_ptr;
    uint64_t pool_ptr;
    uint64_t score_ptr;
    uint64_t step_ptr;
    int r0;
    uint rows;
    uint nbs;
    uint top;
};

kernel void qsa_score_op(
    constant QsaScoreArgs& p [[buffer(0)]],
    uint2 wgid [[threadgroup_position_in_grid]],
    uint2 grid_dim [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint w [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 sq[8u * 4u * 32u];
    const device float* q = (const device float*)p.q_ptr;
    const device float* pool = (const device float*)p.pool_ptr;
    device float* score = (device float*)p.score_ptr;
    const device int* step = (const device int*)p.step_ptr;

    uint r1 = wgid.y * 8u;
    uint n = min(8u, p.rows - r1);
    uint p0 = uint(step[0] + p.r0) + r1;
    uint nbm = (p0 + n) >> 2;
    if (nbm <= p.top) return;

    for (uint i = tid; i < n * 128u; i += 256u) {
        uint o = r1 * 512u + 4u * i;
        sq[i] = float4(q[o], q[o + 1u], q[o + 2u], q[o + 3u]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_sqrt_128 = fdiv(1.0f, sqrt(128.0f));
    for (uint b = wgid.x * 8u + w; b < nbm; b += grid_dim.x * 8u) {
        uint o = b * 128u + 4u * lane;
        float4 k = float4(pool[o], pool[o + 1u], pool[o + 2u], pool[o + 3u]);
        for (uint j = 0u; j < n; j++) {
            uint nb = (p0 + j + 1u) >> 2;
            if (nb <= p.top || b >= nb) continue;
            float s = 0.0f;
            for (uint h = 0u; h < 4u; h++) {
                float4 qv = sq[(j * 4u + h) * 32u + lane];
                float dp = simd_sum(qv.x * k.x + qv.y * k.y + qv.z * k.z + qv.w * k.w);
                s += max(dp, 0.0f);
            }
            if (lane == 0u) {
                score[(r1 + j) * p.nbs + b] = s * inv_sqrt_128;
            }
        }
    }
}

struct QsaSelectArgs {
    uint64_t score_ptr;
    uint64_t sel_ptr;
    uint64_t mask_ptr;
    uint64_t step_ptr;
    int r0;
    uint nbs;
    uint top;
    uint sst;
    uint mw;
    uint win;
};

inline uint qsa_block_scan_256(
    uint v,
    uint w,
    uint lane,
    threadgroup uint* ws,
    thread uint& tot
) {
    uint x = simd_prefix_inclusive_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 31u) ws[w] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (w == 0u) {
        uint wv = (lane < 8u) ? ws[lane] : 0u;
        uint wp = simd_prefix_inclusive_sum(wv);
        if (lane < 8u) ws[lane] = wp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tot = ws[7];
    return x - v + ((w > 0u) ? ws[w - 1u] : 0u);
}

kernel void qsa_select_op(
    constant QsaSelectArgs& p [[buffer(0)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint w [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint hist[256];
    threadgroup uint sthr, skk;
    threadgroup uint ws[8];

    const device float* score = (const device float*)p.score_ptr;
    device int* sel = (device int*)p.sel_ptr;
    device uint* mask = (device uint*)p.mask_ptr;
    device atomic_uint* mask_a = (device atomic_uint*)p.mask_ptr;
    const device int* step = (const device int*)p.step_ptr;

    constexpr uint N = 256u;
    uint pos = uint(step[0] + p.r0) + r;
    uint nb = (pos + 1u) >> 2;
    uint lo = (p.win > 0u && pos + 1u > p.win) ? ((pos + 1u - p.win + 3u) >> 2) : 0u;
    uint so = r * p.sst;
    uint mo = r * p.mw;
    uint uo = r * p.nbs;

    if (nb <= lo + p.top) {
        if (p.mw > 0u) {
            for (uint i = tid; i < p.mw; i += N) mask[mo + i] = ~0u;
        } else if (tid == 0u) {
            sel[so] = -1;
        }
        return;
    }

    uint thr = 0u, hi = 0u, kk = p.top;
    for (int sh = 24; sh >= 0; sh -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lo + tid; i < nb; i += N) {
            uint u = as_type<uint>(score[uo + i]);
            if ((u & hi) == thr) {
                atomic_fetch_add_explicit(&hist[(u >> uint(sh)) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint bin = 255u;
            for (; bin > 0u && kk > atomic_load_explicit(&hist[bin], memory_order_relaxed); bin--) {
                kk -= atomic_load_explicit(&hist[bin], memory_order_relaxed);
            }
            sthr = thr | (bin << uint(sh));
            skk = kk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        thr = sthr;
        kk = skk;
        hi |= (255u << uint(sh));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.mw > 0u) {
        for (uint i = tid; i < p.mw; i += N) {
            atomic_store_explicit(&mask_a[mo + i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    uint span = nb - lo;
    uint cs = (span + N - 1u) / N;
    uint i0 = min(nb, lo + tid * cs);
    uint i1 = min(nb, i0 + cs);
    uint gt = 0u, eq = 0u, tg = 0u, te = 0u;
    for (uint i = i0; i < i1; i++) {
        uint u = as_type<uint>(score[uo + i]);
        gt += (u > thr) ? 1u : 0u;
        eq += (u == thr) ? 1u : 0u;
    }
    gt = qsa_block_scan_256(gt, w, lane, ws, tg);
    eq = qsa_block_scan_256(eq, w, lane, ws, te);
    for (uint i = i0; i < i1; i++) {
        uint u = as_type<uint>(score[uo + i]);
        if (u > thr || (u == thr && eq < kk)) {
            uint o = gt + min(eq, kk);
            if (p.mw > 0u) {
                atomic_fetch_or_explicit(&mask_a[mo + (i >> 5)], 1u << (i & 31u), memory_order_relaxed);
            } else {
                for (uint m = 0u; m < 4u; m++) {
                    sel[so + 1u + 4u * o + m] = int(4u * i + m);
                }
            }
        }
        gt += (u > thr) ? 1u : 0u;
        eq += (u == thr) ? 1u : 0u;
    }

    if (p.mw > 0u) {
        if (tid == 0u && ((pos + 1u) & 3u) != 0u && (nb >> 5) < p.mw) {
            atomic_fetch_or_explicit(&mask_a[mo + (nb >> 5)], 1u << (nb & 31u), memory_order_relaxed);
        }
    } else {
        for (uint q = 4u * nb + tid; q <= pos; q += N) {
            sel[so + 1u + 4u * p.top + q - 4u * nb] = int(q);
        }
        if (tid == 0u) {
            sel[so] = int(4u * p.top + pos + 1u - 4u * nb);
        }
    }
}
