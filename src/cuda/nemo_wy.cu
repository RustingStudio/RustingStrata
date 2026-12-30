// Adapted from Strata ncx_gdp_prefill.cuh (60ae5d1). The inputs here are already
// normalized, with the three rank updates stored rank-major. Gate the FP32 output.
/*
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
typedef unsigned short bf16;
__device__ __forceinline__ bf16 f2bf_u(float f) {
    bf16 b;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(f));
    return b;
}
__device__ __forceinline__ float bf2f_u(bf16 b) { return __uint_as_float(unsigned(b) << 16); }
__device__ __forceinline__ float silu(float v) { return v / (1.f + expf(-v)); }

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Per-(chunk, head) workspace layout for C=16 (M=48) 2-stage TC Chunkwise WY GDP scan (all 16-byte aligned).
constexpr size_t WY_W_OFF     = 0;                       // [48, 128] bf16 = 12288 B
constexpr size_t WY_KEND_OFF  = WY_W_OFF + 12288;        // [48, 128] bf16 = 12288 B
constexpr size_t WY_QEFF_OFF  = WY_KEND_OFF + 12288;     // [16, 128] bf16 = 4096 B
constexpr size_t WY_U0_OFF    = WY_QEFF_OFF + 4096;      // [48,  64] bf16 = 6144 B
constexpr size_t WY_O0_OFF    = WY_U0_OFF + 6144;        // [16,  64] bf16 = 2048 B
constexpr size_t WY_GTOT_OFF  = WY_O0_OFF + 2048;        // [1] f32 (16 B padded)
constexpr size_t WY_CHUNK_BYTES = WY_GTOT_OFF + 16;      // 36880 B

// Stage 1: Parallel chunkwise WY preparation (C = 16 tokens, M = 48 HH steps, grid(sub_chunks, H), 128 threads/block).
// All chunks run 100% in parallel with BF16 TC Gram + FP32 parallel forward-substitution (zero cuBLAS!).
extern "C" __global__ void __launch_bounds__(128, 2) k_gdp_wy_prep_c16(
    const float* __restrict__ mixed, const float* al, const float* be,
    const float* __restrict__ decay, const float* __restrict__ dt_bias,
    unsigned char* __restrict__ ws_base,
    int t_base, int T, int H, float decay_lower_bound, float q_scale) {
    const int ch = blockIdx.x;
    const int h = blockIdx.y;
    const int t0 = t_base + ch * 16;
    const int tc = min(16, T - t0);
    if (tc <= 0) return;
    const int mc = tc * 3;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    unsigned char* cws = ws_base + ((size_t)ch * H + h) * WY_CHUNK_BYTES;
    bf16* ws_W    = reinterpret_cast<bf16*>(cws + WY_W_OFF);
    bf16* ws_Kend = reinterpret_cast<bf16*>(cws + WY_KEND_OFF);
    bf16* ws_Qeff = reinterpret_cast<bf16*>(cws + WY_QEFF_OFF);
    bf16* ws_U0   = reinterpret_cast<bf16*>(cws + WY_U0_OFF);
    bf16* ws_O0   = reinterpret_cast<bf16*>(cws + WY_O0_OFF);
    float* ws_gtot         = reinterpret_cast<float*>(cws + WY_GTOT_OFF);

    __shared__ float sG[64][49];
    __shared__ union {
        bf16 sKQ[64][136];
        float sW[48][129];
    } sh;
    __shared__ bf16 sQ_save[16][128];
    __shared__ float s_beta[48];
    __shared__ float s_gp[16];
    __shared__ float s_ge[16];
    __shared__ float s_gr[16][16];

    const float neg_exp_a = decay[h];
    const float bias_h = dt_bias[h];

    // 1a. Cumulative intra-chunk decays
    if (tid < 16) {
        float g_val = 1.0f;
        if (tid < tc) {
            const float d_in = al[(t0 + tid) * H + h] + bias_h;
            g_val = expf(fmaxf(neg_exp_a * (d_in > 20.f ? d_in : log1pf(expf(d_in))), decay_lower_bound));
        }
        s_gp[tid] = g_val;
    }
    __syncthreads();
    if (tid < 16) {
        float f = 1.0f;
        for (int b = tid; b >= 0; --b) {
            s_gr[tid][b] = f;
            f *= s_gp[b];
        }
        s_ge[tid] = f;
    }
    __syncthreads();
    if (tid < 16) {
        const float gp_t = s_ge[tid];
        s_gp[tid] = gp_t;
        s_ge[tid] = (tid < tc) ? s_gr[tc - 1][tid] : 1.0f;
    }
    __syncthreads();

    // 1b. Load pre-normalized K[0..mc-1] + Q[0..tc-1]; write K_end directly to workspace
    for (int idx = wid; idx < 64; idx += 4) {
        if (idx < 48) {
            if (idx < mc) {
                const int tl = idx / 3;
                const int u = idx - tl * 3;
                const float4 kv = *reinterpret_cast<const float4*>(mixed + (size_t)(t0 + tl) * H * 704 + ((u + 1) * H + h) * 128 + lane * 4);
                const float kx = kv.x, ky = kv.y, kz = kv.z, kw = kv.w;
                sh.sKQ[idx][lane * 4 + 0] = f2bf_u(kx);
                sh.sKQ[idx][lane * 4 + 1] = f2bf_u(ky);
                sh.sKQ[idx][lane * 4 + 2] = f2bf_u(kz);
                sh.sKQ[idx][lane * 4 + 3] = f2bf_u(kw);
                const float ge = s_ge[tl];
                ws_Kend[idx * 128 + lane * 4 + 0] = f2bf_u(kx * ge);
                ws_Kend[idx * 128 + lane * 4 + 1] = f2bf_u(ky * ge);
                ws_Kend[idx * 128 + lane * 4 + 2] = f2bf_u(kz * ge);
                ws_Kend[idx * 128 + lane * 4 + 3] = f2bf_u(kw * ge);
                if (lane == 0) {
                    s_beta[idx] = 1.f / (1.f + expf(-be[((t0 + tl) * 3 + u) * H + h]));
                }
            } else {
                *reinterpret_cast<uint2*>(&sh.sKQ[idx][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&ws_Kend[idx * 128 + lane * 4]) = make_uint2(0u, 0u);
                if (lane == 0) s_beta[idx] = 0.f;
            }
        } else {
            const int ql = idx - 48;
            if (ql < tc) {
                const float4 qv = *reinterpret_cast<const float4*>(mixed + (size_t)(t0 + ql) * H * 704 + h * 128 + lane * 4);
                const bf16 b0 = f2bf_u(qv.x * q_scale), b1 = f2bf_u(qv.y * q_scale);
                const bf16 b2 = f2bf_u(qv.z * q_scale), b3 = f2bf_u(qv.w * q_scale);
                sh.sKQ[idx][lane * 4 + 0] = b0; sh.sKQ[idx][lane * 4 + 1] = b1;
                sh.sKQ[idx][lane * 4 + 2] = b2; sh.sKQ[idx][lane * 4 + 3] = b3;
                sQ_save[ql][lane * 4 + 0] = b0; sQ_save[ql][lane * 4 + 1] = b1;
                sQ_save[ql][lane * 4 + 2] = b2; sQ_save[ql][lane * 4 + 3] = b3;
            } else {
                *reinterpret_cast<uint2*>(&sh.sKQ[idx][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sQ_save[ql][lane * 4]) = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    // 2. BF16 Tensor Core Gram: 18 non-upper-triangular 16x8 tiles of KQ[64,128] @ K^T[128,48]
    static constexpr unsigned char kTiles[18][2] = {
        {0,0}, {0,1},
        {1,0}, {1,1}, {1,2}, {1,3},
        {2,0}, {2,1}, {2,2}, {2,3}, {2,4}, {2,5},
        {3,0}, {3,1}, {3,2}, {3,3}, {3,4}, {3,5}
    };
    for (int ti = wid; ti < 18; ti += 4) {
        const int m0 = (int)kTiles[ti][0] * 16;
        const int n0 = (int)kTiles[ti][1] * 8;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            unsigned a[4];
            a[0] = *reinterpret_cast<const unsigned*>(&sh.sKQ[m0 + r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const unsigned*>(&sh.sKQ[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const unsigned*>(&sh.sKQ[m0 + r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const unsigned*>(&sh.sKQ[m0 + r + 8][k0 + 2 * c + 8]);
            const unsigned b0 = *reinterpret_cast<const unsigned*>(&sh.sKQ[n0 + r][k0 + 2 * c]);
            const unsigned b1 = *reinterpret_cast<const unsigned*>(&sh.sKQ[n0 + r][k0 + 2 * c + 8]);
            mma_m16n8k16_bf16(acc, a, b0, b1);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int row = m0 + r + (p >> 1) * 8;
            const int col = n0 + 2 * c + (p & 1);
            float val = 0.f;
            if (row < 48) {
                if (col < row) val = s_beta[row] * s_gr[row / 3][col / 3] * acc[p];
            } else {
                const int q = row - 48;
                if (col < 3 * (q + 1)) val = s_gr[q][col / 3] * acc[p];
            }
            sG[row][col] = val;
        }
    }
    __syncthreads();

    // 3. Parallel FP32 forward-sub for U_0[48,64] + intra-chunk output O_0[16,64] (64 threads in parallel)
    if (tid < 64) {
        const int dv = tid;
        for (int i = 0; i < mc; ++i) {
            const int tl = i / 3;
            const int u = i - tl * 3;
            float v = s_beta[i] * mixed[(size_t)(t0 + tl) * H * 704 + H * 512 + (u * H + h) * 64 + dv];
            for (int j = 0; j < i; ++j) v = fmaf(-sG[i][j], sh.sW[j][dv], v);
            sh.sW[i][dv] = v;
            ws_U0[i * 64 + dv] = f2bf_u(v);
        }
        for (int i = mc; i < 48; ++i) ws_U0[i * 64 + dv] = f2bf_u(0.f);
        for (int q = 0; q < tc; ++q) {
            float o = 0.f;
            const int jend = 3 * (q + 1);
            for (int j = 0; j < jend; ++j) o = fmaf(sG[48 + q][j], sh.sW[j][dv], o);
            ws_O0[q * 64 + dv] = f2bf_u(o);
        }
    }
    __syncthreads();

    // 4. Parallel FP32 forward-sub for W[48,128] + effective query Q_eff[16,128] (ALL 128 threads in parallel)
    {
        const int dk = tid;
        for (int i = 0; i < mc; ++i) {
            const int tl = i / 3;
            const int u = i - tl * 3;
            const float kn = mixed[(size_t)(t0 + tl) * H * 704 + ((u + 1) * H + h) * 128 + dk];
            float w = s_beta[i] * s_gp[tl] * kn;
            for (int j = 0; j < i; ++j) w = fmaf(-sG[i][j], sh.sW[j][dk], w);
            sh.sW[i][dk] = w;
            ws_W[i * 128 + dk] = f2bf_u(w);
        }
        for (int i = mc; i < 48; ++i) ws_W[i * 128 + dk] = f2bf_u(0.f);
        for (int q = 0; q < tc; ++q) {
            float qe = s_gp[q] * bf2f_u(sQ_save[q][dk]);
            const int jend = 3 * (q + 1);
            for (int j = 0; j < jend; ++j) qe = fmaf(-sG[48 + q][j], sh.sW[j][dk], qe);
            ws_Qeff[q * 128 + dk] = f2bf_u(qe);
        }
        for (int q = tc; q < 16; ++q) ws_Qeff[q * 128 + dk] = f2bf_u(0.f);
    }
    if (tid == 0) *ws_gtot = s_gp[tc - 1];
}

// Stage 2: Ultra-fast BF16 Tensor-Core chunkwise state scan (C = 16 tokens/step, grid(H, 8) = 192 blocks x 128 threads).
// Zero Gram, zero triangular solve, 100% symmetric 4-warp BF16 m16n8k16 MMAs (only 14 MMAs/warp per 16 tokens = 0.875 MMAs/token!).
// SMEM = ~20.5 KiB -> 4 CTAs/SM on sm_80/86/89/120! Persistent state S^T[128,8] kept in full FP32 registers (st_acc[2][4]).
extern "C" __global__ void __launch_bounds__(128, 4) k_gdp_wy_scan_c16(
    const unsigned char* __restrict__ ws_base,
    float* __restrict__ ssm_state,
    float* __restrict__ out, const float* gate,
    int t_base, int T, int sub_chunks, int H) {
    const int h = blockIdx.x;
    const int dv0 = blockIdx.y * 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    __shared__ __align__(16) bf16 sMat[64][136];  // W[48,128] + Q_eff[16,128], then K_end[48,128] (17.4 KiB)
    __shared__ __align__(16) bf16 sS[8][136];     // BF16 mirror of S[dv0..dv0+7][0..127] (2.1 KiB)
    __shared__ __align__(16) bf16 sU[8][56];      // U[8,48] padded to 56 (0.9 KiB)

    float* head_state = ssm_state + (size_t)h * 64 * 128;
    float st_acc[2][4];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dk0 = wid * 32 + t * 16 + r;
        const int dk1 = dk0 + 8;
        const int dvc0 = 2 * c, dvc1 = dvc0 + 1;
        st_acc[t][0] = head_state[(size_t)(dv0 + dvc0) * 128 + dk0];
        st_acc[t][1] = head_state[(size_t)(dv0 + dvc1) * 128 + dk0];
        st_acc[t][2] = head_state[(size_t)(dv0 + dvc0) * 128 + dk1];
        st_acc[t][3] = head_state[(size_t)(dv0 + dvc1) * 128 + dk1];
        sS[dvc0][dk0] = f2bf_u(st_acc[t][0]);
        sS[dvc1][dk0] = f2bf_u(st_acc[t][1]);
        sS[dvc0][dk1] = f2bf_u(st_acc[t][2]);
        sS[dvc1][dk1] = f2bf_u(st_acc[t][3]);
    }
    __syncthreads();

    for (int ch = 0; ch < sub_chunks; ++ch) {
        const int t0 = t_base + ch * 16;
        const int tc = min(16, T - t0);
        const int mc = tc * 3;
        const unsigned char* cws = ws_base + ((size_t)ch * H + h) * WY_CHUNK_BYTES;
        const bf16* ws_W    = reinterpret_cast<const bf16*>(cws + WY_W_OFF);
        const bf16* ws_Kend = reinterpret_cast<const bf16*>(cws + WY_KEND_OFF);
        const bf16* ws_Qeff = reinterpret_cast<const bf16*>(cws + WY_QEFF_OFF);
        const bf16* ws_U0   = reinterpret_cast<const bf16*>(cws + WY_U0_OFF);
        const bf16* ws_O0   = reinterpret_cast<const bf16*>(cws + WY_O0_OFF);
        const float g_tot            = *reinterpret_cast<const float*>(cws + WY_GTOT_OFF);

        // 1. Coalesced 8-bf16 (uint4) copy of W[48,128] + Q_eff[16,128] -> sMat[0..63] (16 rows/warp, 1 uint4/lane for 2 rows)
        for (int row = wid; row < 64; row += 4) {
            const bf16* src = (row < 48) ? (ws_W + row * 128 + lane * 4) : (ws_Qeff + (row - 48) * 128 + lane * 4);
            *reinterpret_cast<uint2*>(&sMat[row][lane * 4]) = *reinterpret_cast<const uint2*>(src);
        }
        __syncthreads();

        // 2. 4-warp symmetric BF16 m16n8k16 projection (8 MMAs/warp!): Warps 0..2 compute W @ S^T, Warp 3 computes Q_eff @ S^T
        const int m0 = wid * 16;
        float d0[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            unsigned a[4];
            a[0] = *reinterpret_cast<const unsigned*>(&sMat[m0 + r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const unsigned*>(&sMat[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const unsigned*>(&sMat[m0 + r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const unsigned*>(&sMat[m0 + r + 8][k0 + 2 * c + 8]);
            const unsigned b0 = *reinterpret_cast<const unsigned*>(&sS[r][k0 + 2 * c]);
            const unsigned b1 = *reinterpret_cast<const unsigned*>(&sS[r][k0 + 2 * c + 8]);
            mma_m16n8k16_bf16(d0, a, b0, b1);
        }

        if (wid == 3) {
            const int dvc0 = 2 * c, dvc1 = dvc0 + 1;
            if (r < tc) {
                const size_t ob = ((size_t)(t0 + r) * H + h) * 64 + dv0;
                out[ob + dvc0] = (bf2f_u(ws_O0[r * 64 + dv0 + dvc0]) + d0[0]) * silu(gate[ob + dvc0]);
                out[ob + dvc1] = (bf2f_u(ws_O0[r * 64 + dv0 + dvc1]) + d0[1]) * silu(gate[ob + dvc1]);
            }
            if (r + 8 < tc) {
                const size_t ob = ((size_t)(t0 + r + 8) * H + h) * 64 + dv0;
                out[ob + dvc0] = (bf2f_u(ws_O0[(r + 8) * 64 + dv0 + dvc0]) + d0[2]) * silu(gate[ob + dvc0]);
                out[ob + dvc1] = (bf2f_u(ws_O0[(r + 8) * 64 + dv0 + dvc1]) + d0[3]) * silu(gate[ob + dvc1]);
            }
        } else {
            const int i0 = m0 + r, i1 = i0 + 8;
            const int dvc0 = 2 * c, dvc1 = dvc0 + 1;
            sU[dvc0][i0] = (i0 < mc) ? f2bf_u(bf2f_u(ws_U0[i0 * 64 + dv0 + dvc0]) - d0[0]) : f2bf_u(0.f);
            sU[dvc1][i0] = (i0 < mc) ? f2bf_u(bf2f_u(ws_U0[i0 * 64 + dv0 + dvc1]) - d0[1]) : f2bf_u(0.f);
            sU[dvc0][i1] = (i1 < mc) ? f2bf_u(bf2f_u(ws_U0[i1 * 64 + dv0 + dvc0]) - d0[2]) : f2bf_u(0.f);
            sU[dvc1][i1] = (i1 < mc) ? f2bf_u(bf2f_u(ws_U0[i1 * 64 + dv0 + dvc1]) - d0[3]) : f2bf_u(0.f);
        }
        __syncthreads();

        // 3. Copy K_end[48,128] -> sMat[0..47]
        for (int row = wid; row < 48; row += 4) {
            *reinterpret_cast<uint2*>(&sMat[row][lane * 4]) = *reinterpret_cast<const uint2*>(ws_Kend + row * 128 + lane * 4);
        }
        __syncthreads();

        // 4. Rank-48 BF16 m16n8k16 state update: S^T = g_tot * S^T + K_end^T @ U^T (ONLY 6 MMAs/warp!)
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            st_acc[t][0] *= g_tot; st_acc[t][1] *= g_tot;
            st_acc[t][2] *= g_tot; st_acc[t][3] *= g_tot;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 48; k0 += 16) {
            const unsigned b0 = *reinterpret_cast<const unsigned*>(&sU[r][k0 + 2 * c]);
            const unsigned b1 = *reinterpret_cast<const unsigned*>(&sU[r][k0 + 2 * c + 8]);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int dk0 = wid * 32 + t * 16 + r;
                const int dk1 = dk0 + 8;
                unsigned a[4];
                a[0] = unsigned(sMat[k0 + 2 * c + 0][dk0]) |
                       (unsigned(sMat[k0 + 2 * c + 1][dk0]) << 16);
                a[1] = unsigned(sMat[k0 + 2 * c + 0][dk1]) |
                       (unsigned(sMat[k0 + 2 * c + 1][dk1]) << 16);
                a[2] = unsigned(sMat[k0 + 2 * c + 8][dk0]) |
                       (unsigned(sMat[k0 + 2 * c + 9][dk0]) << 16);
                a[3] = unsigned(sMat[k0 + 2 * c + 8][dk1]) |
                       (unsigned(sMat[k0 + 2 * c + 9][dk1]) << 16);
                mma_m16n8k16_bf16(st_acc[t], a, b0, b1);
            }
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dk0 = wid * 32 + t * 16 + r;
            const int dk1 = dk0 + 8;
            const int dvc0 = 2 * c, dvc1 = dvc0 + 1;
            sS[dvc0][dk0] = f2bf_u(st_acc[t][0]);
            sS[dvc1][dk0] = f2bf_u(st_acc[t][1]);
            sS[dvc0][dk1] = f2bf_u(st_acc[t][2]);
            sS[dvc1][dk1] = f2bf_u(st_acc[t][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dk0 = wid * 32 + t * 16 + r;
        const int dk1 = dk0 + 8;
        const int dvc0 = 2 * c, dvc1 = dvc0 + 1;
        head_state[(size_t)(dv0 + dvc0) * 128 + dk0] = st_acc[t][0];
        head_state[(size_t)(dv0 + dvc1) * 128 + dk0] = st_acc[t][1];
        head_state[(size_t)(dv0 + dvc0) * 128 + dk1] = st_acc[t][2];
        head_state[(size_t)(dv0 + dvc1) * 128 + dk1] = st_acc[t][3];
    }
}

// One warp per 32 activations. Fuse the capped squared ReLU with the down
// projection's Q8 packing so the intermediate never makes a round trip to VRAM.
extern "C" __global__ void nemo_relu_q8(const float* x, unsigned char* dst, int cols, float lim) {
    const int row = blockIdx.x;
    unsigned char* o = dst + (size_t)row * (cols + cols / 8 + cols / 4);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = x[(size_t)row * cols + i];
        if (lim > 0.f) v = lim * tanhf(v / lim);
        v = fmaxf(v, 0.f);
        v *= v;
        float mx = v;
        #pragma unroll
        for (int j = 16; j; j >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, j));
        const float d = mx / 127.f;
        int q = __float2int_rn(v * (mx > 0.f ? 127.f / mx : 0.f));
        o[i] = (unsigned char)q;
        #pragma unroll
        for (int j = 8; j; j >>= 1) q += __shfl_xor_sync(0xffffffff, q, j);
        if (!(i & 31)) ((float*)(o + cols))[i / 32] = d;
        if (!(i & 15)) ((float*)(o + cols + cols / 8))[i / 16] = q * d;
    }
}
