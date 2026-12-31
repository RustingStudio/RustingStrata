// Flash attention prefill, as attn_prefill_t in kernels.cu, with cooperative matrices in place of mma.sync (the same
// 16 x 16 x 16 f16 products summed in f32, in the same order) and the softmax done per lane as CUDA's fragment layout
// assigns it, so results match bit for bit. Include after defining HD. Workgroup (x, h): queries 64x' .. 64x' + 63
// of head h, x' = gridX - 1 - x (the longest tiles first, ~2% at 32K); subgroup w owns queries 16w .. 16w + 15.
// Query t (position step[0] + t) attends to cached keys 0 .. step[0] + t. out = softmax(q K^T * scale) V *
// sigmoid(gate), the gate at +HD per head of qg (qg may be null).
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_EXT_control_flow_attributes : require
layout(local_size_x = 128) in;
#include "common.glsl"
layout(buffer_reference, std430, buffer_reference_align = 16) buffer UV4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer FV4 { vec4 v[]; };
layout(push_constant) uniform P { F32 q; U16 kc; U16 vc; F32 qg; F32 o; I32 step; uint t; uint nh; uint nkv; float scale; U32 qm; uint mw; uint q_off; F32 sink; int win; U32 page_table; U32 ring_k; U32 ring_v; uint page_size; } p;
// PAGED: kc/vc are the layer's pool K/V bases; each key row resolves through the page table (page_table) to a
// physical row, and a streamed page's rows read from the ring slot bases (ring_k/ring_v) instead. The tile's rows are
// resolved like ink_attn_prefill_paged does (the same phys = slot * page_size + within).
layout(constant_id = 1) const bool PAGED = false;
// Dense causal heads can drop the QSA and sliding-window branches from the
// inner loop. Keep the diagonal mask for partial tiles and chunk offsets.
#if HD == 256
layout(constant_id = 2) const bool DENSE = false;
#else
const bool DENSE = false;
#endif
// PQ: tile rows in uvec4 (8 halves).
const uint BQ = 64, BK = 32, PQ = HD / 8 + 1, PP = BK + 8;
#define ACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
// The Q tile at the start, then the K and V tiles of each key block (BQ = 2 * BK rows either way).
shared uvec4 kvs[BQ * PQ];
shared float ss[4 * 16 * BK];      // scores of each subgroup; at the start the row and column index matrices
shared float16_t ps[4 * 16 * PP];  // softmax weights of each subgroup
shared float rs[4 * 16];           // per row: the rescale factor, at the end the sum l
shared float rm[4 * 16];           // per row: the final max
shared uint qsk[2][4];             // QSA: per subgroup, the key block's mask bits ORed over its rows (by block parity)

void main() {
    uint pos0 = uint(p.step.v[0]), q0 = (gl_NumWorkGroups.x - 1 - gl_WorkGroupID.x) * BQ, h = gl_WorkGroupID.y, kvh = h / (p.nh / p.nkv), kvd = p.nkv * HD;
    uint tid = gl_LocalInvocationID.x, w = WARP, lane = LANE, g = lane >> 2, t4 = lane & 3;
    float ninf = uintBitsToFloat(0xff800000u);
    for (uint i = tid; i < BQ * HD / 8; i += 128) {
        uint r = i / (HD / 8), c = i % (HD / 8), o = ((q0 + r) * p.nh * HD + h * HD) / 4 + 2 * c;
        uvec4 u;
        [[unroll]] for (uint j = 0; j < 2; j++) {
            vec4 v = q0 + r < p.t ? FV4(uint64_t(p.q)).v[o + j] * p.scale : vec4(0.0);
            u[2 * j] = packFloat2x16(f16vec2(v.xy));
            u[2 * j + 1] = packFloat2x16(f16vec2(v.zw));
        }
        kvs[r * PQ + c] = u;
    }
    for (uint i = tid; i < 256; i += 128) {
        ss[i] = float(i / 16); ss[256 + i] = float(i % 16);
        ps[i] = float16_t(i / 16); ps[256 + i] = float16_t(i % 16);
    }
    barrier();
    if (TQ_K) {
        // Rotate Q in place inside kvs (0 extra shared memory): each lane owns 4 dims (half a uvec4) and shuffles
        // with lane ^ 1 so even lanes write full uvec4s race-free. Keeps attn_prefill_256 under 48 KiB LDS on gfx1150.
        for (uint r = 0u; r < 16u; r++) {
            uint row = w * 16u + r;
            for (uint gg = 0u; gg < HD / 128u; gg++) {
                uint col = gg * 16u + (lane >> 1u);
                uvec4 u = kvs[row * PQ + col];
                bool hi = (lane & 1u) != 0u;
                vec2 p0 = unpackFloat2x16(hi ? u.z : u.x);
                vec2 p1 = unpackFloat2x16(hi ? u.w : u.y);
                vec4 v = tq_wht4(vec4(p0, p1), lane, false);
                uint q0 = packFloat2x16(f16vec2(v.xy));
                uint q1 = packFloat2x16(f16vec2(v.zw));
                uint peer0 = subgroupShuffleXor(q0, 1u);
                uint peer1 = subgroupShuffleXor(q1, 1u);
                if (!hi) kvs[row * PQ + col] = uvec4(q0, q1, peer0, peer1);
            }
        }
        barrier();
    }
    // Pack the 8 (row, col) indices in 0..15 of this lane's accumulator elements into 2 uint VGPRs instead of keeping 16 float VGPRs live.
    uint r_pack = 0u, c_pack = 0u;
    bool nv;
    {
        ACC ri, ci;
        coopMatLoad(ri, ss, 0, 16, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(ci, ss, 256, 16, gl_CooperativeMatrixLayoutRowMajor);
        nv = ri.length() == 8;
        [[unroll]] for (uint i = 0; i < ri.length(); i++) {
            uint rv = uint(ri[i]), cv = uint(ci[i]);
            nv = nv && rv == g + 8 * (i >> 2) && cv == 2 * t4 + (i & 1) + 8 * ((i >> 1) & 1);
            r_pack |= (rv & 15u) << (4u * i);
            c_pack |= (cv & 15u) << (4u * i);
        }
        nv = subgroupAll(nv);
    }
    // nva: A matrices in mma.sync's layout too (element i at row g + 8 ((i >> 1) & 1), column 2 t4 + (i & 1) +
    // 8 (i >> 2)), so the softmax weights go into the PV products from registers.
    bool nva;
    {
        coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> ra, ca;
        coopMatLoad(ra, ps, 0, 16, gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(ca, ps, 256, 16, gl_CooperativeMatrixLayoutRowMajor);
        nva = nv && ra.length() == 8;
        [[unroll]] for (uint i = 0; i < ra.length(); i++) nva = nva && uint(ra[i]) == g + 8 * ((i >> 1) & 1) && uint(ca[i]) == 2 * t4 + (i & 1) + 8 * (i >> 2);
        nva = subgroupAll(nva);
    }
    barrier();  // ps is rewritten below
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> qa[HD / 16];
    [[unroll]] for (uint kk = 0; kk < HD / 16; kk++) coopMatLoad(qa[kk], kvs, w * 16 * PQ + kk * 2, PQ, gl_CooperativeMatrixLayoutRowMajor);
    ACC acc[HD / 16];
    [[unroll]] for (uint d = 0; d < HD / 16; d++) acc[d] = ACC(0.0);
    uint last = pos0 + p.q_off + min(q0 + BQ, p.t) - 1;  // last key any query of the tile sees
    uint qp[2] = {pos0 + p.q_off + q0 + w * 16 + g, pos0 + p.q_off + q0 + w * 16 + g + 8};
    float m[2] = {ninf, ninf}, ms[2];
    precise float l[2] = {0.0, 0.0};
    uint sb = w * 16 * BK, pb = w * 16 * PP, rb = w * 16;
    bool qsa = !DENSE && uint64_t(p.qm) != 0;
    for (uint k0 = 0, it = 0; k0 <= last; k0 += BK, it++) {
        // QSA: a key block no query row of the tile selected adds exactly nothing (its weights are 0, the rescale 1),
        // so the whole workgroup skips it: deep in a long prompt most blocks are. Each subgroup ORs its rows' 8 mask
        // bits of the block, the barrier below publishes them, and every invocation reads the same OR. The flags
        // alternate by block parity: the next write to a slot comes after the next barrier, past every read of it.
        // Only blocks of earlier chunks: the chunk's own keys are nearly all selected, and checking them cost 3% at
        // position 0.
        bool chk = qsa && k0 + BK <= pos0;
        if (chk) {
            uint b = 0u;
            if (tid < BQ && q0 + tid < p.t) b = (p.qm.v[(p.q_off + q0 + tid) * p.mw + (k0 >> 7)] >> ((k0 >> 2) & 31u)) & 0xffu;
            b = subgroupOr(b);
            if (subgroupElect()) qsk[it & 1u][gl_SubgroupID] = b;
        }
        barrier();
        if (chk) {
            uint a = 0u;
            for (uint i = 0u; i < gl_NumSubgroups; i++) a |= qsk[it & 1u][i];
            if (a == 0u) continue;
        }
        // All of a thread's loads, then its stores, so the loads overlap (#279) for HD <= 128; at HD > 128 load/store per
        // iteration to avoid holding 64 VGPRs for kl[N]/vl[N].
        const uint N = BK * HD / 8 / 128;
        if (HD > 128) {
            for (uint n = 0; n < N; n++) {
                uint i = tid + n * 128, r = i / (HD / 8), c = i % (HD / 8);
                // The key row's physical position through the page table when PAGED, read from the pool or ring base.
                uint phys = min(k0 + r, last); bool rk = false;
                if (PAGED) kv_resolve(phys, uint64_t(p.page_table), p.page_size, phys, rk);
                U16 kb = p.kc, vb = p.vc;
                if (rk) { kb = U16(uint64_t(p.ring_k)); vb = U16(uint64_t(p.ring_v)); }
                uint off = (phys * kvd + kvh * HD) / 8 + c, o = off * 8;
                bool in_ = k0 + r <= last;
                uvec4 kl = K_MODE > 0u ? uvec4(ldkv4_k(kb, o, HD), ldkv4_k(kb, o + 4, HD)) : UV4(uint64_t(kb)).v[off];
                uvec4 vl = V_MODE > 0u ? uvec4(ldkv4_v(vb, o, HD), ldkv4_v(vb, o + 4, HD)) : UV4(uint64_t(vb)).v[off];
                kvs[r * PQ + c] = in_ ? kl : uvec4(0);
                kvs[(BK + r) * PQ + c] = in_ ? vl : uvec4(0);
            }
        } else {
            uvec4 kl[N], vl[N];
            [[unroll]] for (uint n = 0; n < N; n++) {
                uint i = tid + n * 128, r = i / (HD / 8), c = i % (HD / 8);
                uint phys = min(k0 + r, last); bool rk = false;
                if (PAGED) kv_resolve(phys, uint64_t(p.page_table), p.page_size, phys, rk);
                U16 kb = p.kc, vb = p.vc;
                if (rk) { kb = U16(uint64_t(p.ring_k)); vb = U16(uint64_t(p.ring_v)); }
                uint off = (phys * kvd + kvh * HD) / 8 + c, o = off * 8;
                kl[n] = K_MODE > 0u ? uvec4(ldkv4_k(kb, o, HD), ldkv4_k(kb, o + 4, HD)) : UV4(uint64_t(kb)).v[off];
                vl[n] = V_MODE > 0u ? uvec4(ldkv4_v(vb, o, HD), ldkv4_v(vb, o + 4, HD)) : UV4(uint64_t(vb)).v[off];
            }
            [[unroll]] for (uint n = 0; n < N; n++) {
                uint i = tid + n * 128, r = i / (HD / 8), c = i % (HD / 8);
                bool in_ = k0 + r <= last;
                kvs[r * PQ + c] = in_ ? kl[n] : uvec4(0);
                kvs[(BK + r) * PQ + c] = in_ ? vl[n] : uvec4(0);
            }
        }
        barrier();
        ACC s0 = ACC(0.0), s1 = ACC(0.0);
        [[unroll]] for (uint kk = 0; kk < HD / 16; kk++) {
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> b0, b1;
            coopMatLoad(b0, kvs, kk * 2, PQ, gl_CooperativeMatrixLayoutColumnMajor);
            coopMatLoad(b1, kvs, 16 * PQ + kk * 2, PQ, gl_CooperativeMatrixLayoutColumnMajor);
            s0 = coopMatMulAdd(qa[kk], b0, s0);
            s1 = coopMatMulAdd(qa[kk], b1, s1);
            if (HD > 128 && (kk & 1u) == 1u) subgroupMemoryBarrierShared();
        }
        // CUDA's lane holds s[nt][e]: row g + 8 (e >> 1), key nt * 8 + 2 t4 + (e & 1).
        float s[4][4], mx[2] = {m[0], m[1]}, c[2];
        if (nv) {
            [[unroll]] for (uint i = 0; i < 8; i++) {
                uint nt = (i >> 1) & 1, e = (i & 1) + 2 * (i >> 2);
                s[nt][e] = s0[i];
                s[nt + 2][e] = s1[i];
            }
        } else {
            coopMatStore(s0, ss, sb, BK, gl_CooperativeMatrixLayoutRowMajor);
            coopMatStore(s1, ss, sb + 16, BK, gl_CooperativeMatrixLayoutRowMajor);
            subgroupMemoryBarrierShared();
            subgroupBarrier();
            [[unroll]] for (uint nt = 0; nt < 4; nt++)
                [[unroll]] for (uint e = 0; e < 4; e++) s[nt][e] = ss[sb + (g + 8 * (e >> 1)) * BK + nt * 8 + 2 * t4 + (e & 1)];
        }
        [[unroll]] for (uint nt = 0; nt < 4; nt++)
            [[unroll]] for (uint e = 0; e < 4; e++) {
                uint col = nt * 8 + 2 * t4 + (e & 1), r = e >> 1;
                // Rows past the slice (the tile's tail) read the last valid row's mask: their output is discarded.
                uint mr = min(qp[r] - pos0, p.q_off + p.t - 1);
                float x = s[nt][e];
                if (k0 + col > qp[r] || (!DENSE && p.win > 0 && k0 + col + uint(p.win) <= qp[r]) || (qsa && !qsa_bit(p.qm, p.mw, mr, k0 + col))) x = ninf;
                s[nt][e] = x;
                mx[r] = max(mx[r], x);
            }
        [[unroll]] for (uint r = 0; r < 2; r++) {
            mx[r] = max(mx[r], subgroupShuffleXor(mx[r], 1));
            mx[r] = max(mx[r], subgroupShuffleXor(mx[r], 2));
            // A row's keys so far can all be masked (QSA): then subtract 0 so the weights are 0, not NaN.
            ms[r] = mx[r] == ninf ? 0.0 : mx[r];
            c[r] = expf_(m[r] - ms[r]);
            m[r] = mx[r];
        }
        [[unroll]] for (uint nt = 0; nt < 4; nt++)
            [[unroll]] for (uint e = 0; e < 4; e++) {
                uint r = e >> 1;
                float pe = expf_(s[nt][e] - ms[r]);
                // l *= c fuses into the first add, as nvcc compiles it.
                l[r] = nt == 0 && (e & 1) == 0 ? fma(l[r], c[r], pe) : l[r] + pe;
                s[nt][e] = pe;
                // The software f2h here: the hardware conversion took the shader from 168 to 239 registers.
                if (!nva) ps[pb + (g + 8 * r) * PP + nt * 8 + 2 * t4 + (e & 1)] = uint16BitsToHalf(uint16_t(f2h(pe)));
            }
        if (!nva) {
            if (!nv && t4 == 0) { rs[rb + g] = c[0]; rs[rb + g + 8] = c[1]; }
            subgroupMemoryBarrierShared();
            subgroupBarrier();
        }
        [[unroll]] for (uint d = 0; d < HD / 16; d++)
            [[unroll]] for (uint i = 0; i < acc[d].length(); i++) acc[d][i] *= nv ? c[i >> 2] : rs[rb + ((r_pack >> (4u * i)) & 15u)];
        [[unroll]] for (uint kb = 0; kb < BK / 16; kb++) {
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> pa;
            if (nva) {
                [[unroll]] for (uint i = 0; i < 8; i++) pa[i] = float16_t(s[2 * kb + (i >> 2)][i & 3]);
            } else coopMatLoad(pa, ps, pb + kb * 16, PP, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint d = 0; d < HD / 16; d++) {
                coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> vb;
                coopMatLoad(vb, kvs, (BK + kb * 16) * PQ + d * 2, PQ, gl_CooperativeMatrixLayoutRowMajor);
                acc[d] = coopMatMulAdd(pa, vb, acc[d]);
                if (HD > 128 && (d & 1u) == 1u) subgroupMemoryBarrierShared();
            }
        }
    }
    [[unroll]] for (uint r = 0; r < 2; r++) {
        l[r] += subgroupShuffleXor(l[r], 1);
        l[r] += subgroupShuffleXor(l[r], 2);
    }
    subgroupBarrier();
    if (t4 == 0) { rs[rb + g] = l[0]; rs[rb + g + 8] = l[1]; rm[rb + g] = m[0]; rm[rb + g + 8] = m[1]; }
    subgroupMemoryBarrierShared();
    subgroupBarrier();
    float sk = uint64_t(p.sink) != 0 ? p.sink.v[h] : ninf;
    if (TQ_V) {
        // Reuse this subgroup's dead ss[sb .. sb + 512) f32 slice row-by-row for inverse WHT (0 extra shared memory).
        for (uint r = 0u; r < 16u; r++) {
            uint t = q0 + w * 16u + r;
            if (t >= p.t) continue;
            float mx = rm[rb + r];
            float M = max(mx, sk), sc = mx == ninf ? 0.0 : expf_(mx - M);
            float den = rs[rb + r] * sc + (sk == ninf ? 0.0 : expf_(sk - M));
            float inv = den > 0.0 ? fdiv(sc, den) : 0.0;
            [[unroll]] for (uint i = 0u; i < acc[0].length(); i++) {
                if (((r_pack >> (4u * i)) & 15u) == r) {
                    uint c0 = (c_pack >> (4u * i)) & 15u;
                    [[unroll]] for (uint d = 0u; d < HD / 16u; d++)
                        ss[sb + d * 16u + c0] = acc[d][i] * inv;
                }
            }
            subgroupMemoryBarrierShared();
            subgroupBarrier();
            for (uint gg = 0u; gg < HD / 128u; gg++) {
                uint base = sb + gg * 128u + 4u * lane;
                vec4 v = vec4(ss[base], ss[base + 1u], ss[base + 2u], ss[base + 3u]);
                v = tq_wht4(v, lane, true);
                ss[base] = v.x; ss[base + 1u] = v.y; ss[base + 2u] = v.z; ss[base + 3u] = v.w;
            }
            subgroupMemoryBarrierShared();
            subgroupBarrier();
            for (uint col = lane; col < HD; col += 32u) {
                float gate = uint64_t(p.qg) != 0 ? sigmoid(p.qg.v[t * p.nh * 2 * HD + h * 2 * HD + HD + col]) : 1.0;
                p.o.v[t * p.nh * HD + h * HD + col] = ss[sb + col] * gate;
            }
            subgroupMemoryBarrierShared();
            subgroupBarrier();
        }
        return;
    }
    [[unroll]] for (uint d = 0; d < HD / 16; d++)
        [[unroll]] for (uint i = 0; i < acc[d].length(); i++) {
            uint row = (r_pack >> (4u * i)) & 15u, col = d * 16 + ((c_pack >> (4u * i)) & 15u), t = q0 + w * 16 + row;
            if (t >= p.t) continue;
            float mx = rm[rb + row];
            float M = max(mx, sk), sc = mx == ninf ? 0.0 : expf_(mx - M);
            float den = rs[rb + row] * sc + (sk == ninf ? 0.0 : expf_(sk - M));
            float inv = den > 0.0 ? fdiv(sc, den) : 0.0;
            float gate = uint64_t(p.qg) != 0 ? sigmoid(p.qg.v[t * p.nh * 2 * HD + h * 2 * HD + HD + col]) : 1.0;
            p.o.v[t * p.nh * HD + h * HD + col] = acc[d][i] * inv * gate;
        }
}
