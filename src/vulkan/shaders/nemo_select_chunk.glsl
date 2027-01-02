#pragma use_vulkan_memory_model
#define LS 512   // lanes of a workgroup
#define STEP 16  // bits of a score below a bin of the histogram
#define F 4      // blocks of 128 keys a subgroup reads at once
layout(local_size_x = LS) in;
#extension GL_KHR_shader_subgroup_ballot : require
#include "common.glsl"
// nemo_select, same picks: query t keeps the 2048 greatest of its n keys (ties to the earlier position) and writes their positions in order.
// A sample of the row gives a bound L below the 2048th greatest; one pass over the row keeps the keys from L on (CAP at most) in shared
// memory with their positions, in any order; the exact choice is made there, and a mask of the row puts the picks in order. A bound that leaves
// too few or too many keys costs four passes over the row instead (`whole_row`, as nemo_select does it). Subgroups of 32.
// LONG: rows of more than 65536 keys. A second sample of an eighth of the row sharpens the bound, and the pass and the order go by windows of 65536 keys,
// so that positions stay 16 bits and the masks the same size.
layout(push_constant) uniform P { U32 scores; U32 ids; uint nt; uint nk; } p;
const uint CAP = 4096, NW = LS / 32, TARGET = 2816;
shared uint ky[CAP];            // the kept keys in any order; then two masks of the row, 2048 words each: keys above and at thr; in whole_row the histogram
shared uint16_t ps[CAP];        // their positions; then the picks
#ifdef LONG
shared uint from[17];           // the first kept key of each window
#endif
shared uint hist[1024], ws[32], cnt, smax, smin, sthr, skk;

uint block_scan(uint v, out uint tot) {
    uint x = subgroupInclusiveAdd(v), w = WARP;
    barrier();
    if (LANE == 31) ws[w] = x;
    barrier();
    if (w == 0) ws[LANE] = subgroupInclusiveAdd(LANE < NW ? ws[LANE] : 0);
    barrier();
    tot = ws[NW - 1];
    return x - v + (w > 0 ? ws[w - 1] : 0);
}
// The highest bin whose count, with the bins above it, reaches kk: into sthr; what is left of kk in it: into skk.
#define WALK(h, nbin, kk) { \
        const uint per = nbin / LS; uint i_ = gl_LocalInvocationID.x, c_ = 0, t_; \
        [[unroll]] for (uint b = 0; b < per; b++) c_ += h[nbin - 1 - per * i_ - b]; \
        uint e_ = block_scan(c_, t_); \
        if (e_ < kk && e_ + c_ >= kk) { \
            uint b = 0, v_ = h[nbin - 1 - per * i_]; \
            while (e_ + v_ < kk) { e_ += v_; b++; v_ = h[nbin - 1 - per * i_ - b]; } \
            sthr = nbin - 1 - per * i_ - b; skk = kk - e_; \
        } \
        barrier(); }

void whole_row(uint t, uint i, uint n, uint o) {
    uint thr = 0, hi = 0, kk = 2048;
    for (uint d = 0; d < 3; d++) {
        uint sh = d == 0 ? 21 : d == 1 ? 10 : 0, nbin = d == 2 ? 1024 : 2048;
        for (uint j = i; j < 2048; j += LS) ky[j] = 0;
        barrier();
        for (uint j = i; j < n; j += LS) { uint u = p.scores.v[o + j]; if ((u & hi) == thr) atomicAdd(ky[(u >> sh) & (nbin - 1)], 1); }
        barrier();
        WALK(ky, 2048, kk)
        uint a = sthr, b = skk;
        barrier();
        thr |= a << sh; kk = b; hi |= (nbin - 1) << sh;
    }
    uint bg = 0, be = 0;
    for (uint j0 = 0; j0 < n; j0 += LS) {
        uint j = j0 + i, u = j < n ? p.scores.v[o + j] : 0;
        uint g = j < n && u > thr ? 1 : 0, e = j < n && u == thr ? 1 : 0, tot;
        uint x = block_scan(g << 16 | e, tot);
        uint gt = bg + (x >> 16), eq = be + (x & 0xffffu);
        if (g == 1 || (e == 1 && eq < kk)) p.ids.v[t*2048 + gt + min(eq, kk)] = j;
        bg += tot >> 16; be += tot & 0xffffu;
    }
}
uvec4 masks(bvec4 k) { return uvec4(subgroupBallot(k.x).x, subgroupBallot(k.y).x, subgroupBallot(k.z).x, subgroupBallot(k.w).x); }
uint bits(uvec4 m) { uvec4 c = bitCount(m); return c.x + c.y + c.z + c.w; }

void main() {
    uint t = gl_WorkGroupID.x, i = gl_LocalInvocationID.x, n = p.nk - p.nt + t + 1, o = t * p.nk, w = WARP, l = LANE;
    if (n <= 2048) {
        for (uint j = i; j < n; j += LS) p.ids.v[t*2048+j] = j;
        return;
    }
#ifdef LONG
    if (n > 1048576) { whole_row(t, i, n, o); return; }
#else
    if (n > 65536) { whole_row(t, i, n, o); return; }
#endif
    if (i == 0) { cnt = 0; smax = 0; smin = 0xffffffffu; }
    uint L = 0;
    if (n > CAP) {
        // 512 lines of 16 keys spread over the row, 4 keys a lane.
        uint nl = n / 16, st = (nl + 511) / 512, ns = 16 * min(512, nl / st), mx = 0, mn = 0xffffffffu;
        uvec4 a[2048 / LS];
        [[unroll]] for (uint e = 0; e < 2048 / LS; e++) {
            uint q = i + LS * e, at = o + q / 4 * st * 16 + 4 * (q % 4);
            a[e] = q * 4 < ns ? uvec4(p.scores.v[at], p.scores.v[at + 1], p.scores.v[at + 2], p.scores.v[at + 3]) : uvec4(0);
            mx = max(mx, max(max(a[e].x, a[e].y), max(a[e].z, a[e].w)));
            if (q * 4 < ns) mn = min(mn, min(min(a[e].x, a[e].y), min(a[e].z, a[e].w)));
        }
        for (uint j = i; j < 1024; j += LS) hist[j] = 0;
        barrier();
        mx = subgroupMax(mx); mn = subgroupMin(mn);
        if (l == 0) { atomicMax(smax, mx); atomicMin(smin, mn); }
        barrier();
        // 8 octaves below the greatest in steps of 2^16 (0.4 to 0.8 %).
        uint lo = smax - min(smax, (1024u << STEP) - 1);
        [[unroll]] for (uint e = 0; e < 2048 / LS; e++) [[unroll]] for (uint b = 0; b < 4; b++) if (a[e][b] > lo) atomicAdd(hist[(a[e][b] - lo) >> STEP], 1);
        if (i == 0) sthr = 0;
        barrier();
        uint want = TARGET * ns / n;
        WALK(hist, 1024, want)
        bool below = sthr == 0;
        barrier();
        if (below) {
            // The bound is not among them (a head's weight can be negative, and often fewer than 2048 scores are positive): the 8 octaves above the
            // least, with all that lies over them in the last bin.
            lo = smin;
            for (uint j = i; j < 1024; j += LS) hist[j] = 0;
            barrier();
            [[unroll]] for (uint e = 0; e < 2048 / LS; e++) if ((i + LS * e) * 4 < ns) [[unroll]] for (uint b = 0; b < 4; b++) atomicAdd(hist[min((a[e][b] - lo) >> STEP, 1023)], 1);
            if (i == 0) sthr = 0;
            barrier();
            WALK(hist, 1024, want)
        }
        L = sthr == 0 ? 0 : lo + (sthr << STEP);
#ifdef LONG
        if (n > 65536 && L != 0) {
            // One line of 16 keys in 8, counted down to an octave below the first bound.
            uint lines = n / 128, least = sthr - min(sthr, 128);
            barrier();
            for (uint j = i; j < 1024; j += LS) hist[j] = 0;
            barrier();
            for (uint j0 = i / 4; j0 < lines; j0 += LS) {
                uvec4 x[4];
                [[unroll]] for (uint f = 0; f < 4; f++) {
                    uint j = j0 + f * (LS / 4), at = o + 128 * j + 16 * (j & 7) + 4 * (i % 4);
                    x[f] = j < lines ? uvec4(p.scores.v[at], p.scores.v[at + 1], p.scores.v[at + 2], p.scores.v[at + 3]) : uvec4(0);
                }
                [[unroll]] for (uint f = 0; f < 4; f++) [[unroll]] for (uint b = 0; b < 4; b++) if (x[f][b] > lo) {
                    uint d = min((x[f][b] - lo) >> STEP, 1023);
                    if (d >= least) atomicAdd(hist[d], 1);
                }
            }
            if (i == 0) sthr = 0;
            barrier();
            want = TARGET * (16 * lines) / n;
            WALK(hist, 1024, want)
            if (sthr != 0) L = lo + (sthr << STEP);
        }
#endif
        barrier();
        if (i == 0) smax = 0;
        barrier();
    } else barrier();
    // The pass over the row.
    uint nb = (n + 127) / 128, mx = 0;
#ifdef LONG
    if (i == 0) from[0] = 0;
    for (uint win = 0; win * 512 < nb; win++) {
    for (uint j0 = w + 512 * win; j0 < min(nb, 512 * win + 512); j0 += F * NW) {
#else
    for (uint j0 = w; j0 < nb; j0 += F * NW) {
#endif
        uvec4 a[F], m[F];
        [[unroll]] for (uint f = 0; f < F; f++) {
            uint q = (j0 + f * NW) * 128, at = o + q + 4 * l;
            a[f] = q + 128 <= n ? uvec4(p.scores.v[at], p.scores.v[at + 1], p.scores.v[at + 2], p.scores.v[at + 3]) : uvec4(0);
            if (q < n && q + 128 > n) { [[unroll]] for (uint b = 0; b < 4; b++) if (q + 4 * l + b < n) a[f][b] = p.scores.v[at + b]; }
        }
        uint c = 0;
        [[unroll]] for (uint f = 0; f < F; f++) {
            uint q = (j0 + f * NW) * 128;
            bvec4 k = bvec4(a[f].x >= L, a[f].y >= L, a[f].z >= L, a[f].w >= L);
            if (q + 128 > n) k = bvec4(k.x && q + 4 * l < n, k.y && q + 4 * l + 1 < n, k.z && q + 4 * l + 2 < n, k.w && q + 4 * l + 3 < n);
            m[f] = masks(k); c += bits(m[f]);
        }
        if (c == 0) continue;
        uint r0 = l == 0 ? atomicAdd(cnt, c) : 0;
        r0 = subgroupBroadcastFirst(r0);
        [[unroll]] for (uint f = 0; f < F; f++) [[unroll]] for (uint b = 0; b < 4; b++) {
            uint r = r0 + subgroupBallotExclusiveBitCount(uvec4(m[f][b], 0, 0, 0));
            if (subgroupInverseBallot(uvec4(m[f][b], 0, 0, 0)) && r < CAP) { ky[r] = a[f][b]; ps[r] = uint16_t((j0 + f * NW) * 128 + 4 * l + b); mx = max(mx, a[f][b]); }
            r0 += bitCount(m[f][b]);
        }
    }
#ifdef LONG
        barrier();
        if (i == 0) from[win + 1] = cnt;
        barrier();
    }
#endif
    mx = subgroupMax(mx);
    if (l == 0) atomicMax(smax, mx);
    barrier();
    uint C = cnt, top = smax - L;
    if (C < 2048 || C > CAP) { barrier(); whole_row(t, i, n, o); return; }
    // thr: the 2048th greatest, kk: how many equal to it to take; digits of 10 bits from the highest bit the kept keys differ in.
    uint v[CAP / LS];
    [[unroll]] for (uint e = 0; e < CAP / LS; e++) v[e] = ky[i + LS * e] - L;
    uint left = uint(findMSB(top) + 1), thr = 0, kk = 2048;
    while (left > 0) {
        uint d = min(left, 10), sh = left - d;
        for (uint j = i; j < 1024; j += LS) hist[j] = 0;
        barrier();
        [[unroll]] for (uint e = 0; e < CAP / LS; e++) if (i + LS * e < C && (v[e] >> sh >> d) == thr) atomicAdd(hist[(v[e] >> sh) & ((1u << d) - 1)], 1);
        barrier();
        WALK(hist, 1024, kk)
        uint a = sthr, b = skk;
        barrier();
        thr = thr << d | a; kk = b; left = sh;
    }
    uint q[CAP / LS];
    [[unroll]] for (uint e = 0; e < CAP / LS; e++) q[e] = uint(ps[i + LS * e]);
#ifdef LONG
    const uint per = 2048 / LS;
    uint gt0 = 0, eq0 = 0;
    for (uint win = 0; win * 512 < nb; win++) {
        uint a0 = from[win], a1 = from[win + 1];
        if (a0 == a1) continue;
        barrier();
        for (uint j = i; j < CAP; j += LS) ky[j] = 0;
        barrier();
        [[unroll]] for (uint e = 0; e < CAP / LS; e++) { uint r = i + LS * e; if (r >= a0 && r < a1 && v[e] >= thr) atomicOr(ky[q[e] / 32 + (v[e] == thr ? 2048 : 0)], 1u << (q[e] & 31)); }
        barrier();
        uint g[per], u[per], s = 0, tot;
        [[unroll]] for (uint e = 0; e < per; e++) { g[e] = ky[per * i + e]; u[e] = ky[2048 + per * i + e]; s += bitCount(g[e]) << 16 | bitCount(u[e]); }
        uint x = block_scan(s, tot), gt = gt0 + (x >> 16), eq = eq0 + (x & 0xffffu);
        [[unroll]] for (uint e = 0; e < per; e++) for (uint m = g[e] | u[e]; m != 0; m &= m - 1) {
            uint b = findLSB(m);
            bool a = (g[e] >> b & 1) == 1;
            if (a || eq < kk) p.ids.v[t * 2048 + gt + min(eq, kk)] = 65536 * win + (per * i + e) * 32 + b;
            if (a) gt++; else eq++;
        }
        gt0 += tot >> 16; eq0 += tot & 0xffffu;
    }
#else
    barrier();
    for (uint j = i; j < CAP; j += LS) ky[j] = 0;
    barrier();
    [[unroll]] for (uint e = 0; e < CAP / LS; e++) if (i + LS * e < C && v[e] >= thr) atomicOr(ky[q[e] / 32 + (v[e] == thr ? 2048 : 0)], 1u << (q[e] & 31));
    barrier();
    const uint per = 2048 / LS;
    uint g[per], u[per], s = 0, tot;
    [[unroll]] for (uint e = 0; e < per; e++) { g[e] = ky[per * i + e]; u[e] = ky[2048 + per * i + e]; s += bitCount(g[e]) << 16 | bitCount(u[e]); }
    uint x = block_scan(s, tot), gt = x >> 16, eq = x & 0xffffu;
    [[unroll]] for (uint e = 0; e < per; e++) for (uint m = g[e] | u[e]; m != 0; m &= m - 1) {
        uint b = findLSB(m);
        bool a = (g[e] >> b & 1) == 1;
        if (a || eq < kk) ps[gt + min(eq, kk)] = uint16_t((per * i + e) * 32 + b);
        if (a) gt++; else eq++;
    }
    barrier();
    for (uint j = i; j < 512; j += LS) {
        uint at = t * 2048 + 4 * j;
        p.ids.v[at] = uint(ps[4 * j]); p.ids.v[at + 1] = uint(ps[4 * j + 1]); p.ids.v[at + 2] = uint(ps[4 * j + 2]); p.ids.v[at + 3] = uint(ps[4 * j + 3]);
    }
#endif
}
