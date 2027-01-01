// Qwen3-4B folded codec. All offsets are in elements unless noted.
typedef unsigned short H;
typedef unsigned char U;
__device__ float fp(H h) {
    float x;
    asm("cvt.f32.f16 %0,%1;" : "=f"(x) : "h"(h));
    return x;
}
__device__ H half_rn(float x) {
    H h;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(h) : "f"(x));
    return h;
}
__device__ int coord(int j, int start) { return j < 256 ? j : 256 + (start - 256 + j - 256) % 3840; }

__device__ float mean(const float *mu, int j, int pos) {
    int i = j & 63;
    float s, c;
    sincosf(pos * exp2f(-19.931568569324174f * (i / 64.f)), &s, &c);
    return mu[j] * c + mu[j ^ 64] * (j & 64 ? s : -s);
}
extern "C" __global__ void prepare(const H *k, const H *v, const float *mu, H *x, int pos,
                                   const int *positions) {
    int t = blockIdx.x, i = threadIdx.x + 256 * blockIdx.y;
    int row = positions ? positions[t] : t;
    x[t * 2048 + i] = half_rn(fp(k[row * 1024 + i]) - mean(mu, i, positions ? row : t + pos));
    x[t * 2048 + 1024 + i] = v[row * 1024 + i];
}
extern "C" __global__ void init_bias(float *h, const float *bias) {
    int i = blockIdx.x * 256 + threadIdx.x;
    h[i] = bias[i % 4096];
}
extern "C" __global__ void scatter(float *h, const float *p, const int *layer) {
    int t = blockIdx.x, i = threadIdx.x + 256 * blockIdx.y;
    int j = coord(i, layer[0]);
    float *dst = h + t * 4096 + j;
    *dst += p[t * 1536 + i] * __int_as_float(layer[1]);
}
__device__ int nibble(float x) { return max(0, min(15, __float2int_rn((x + 15.f) * .5f))); }
extern "C" __global__ void pack(const float *h, U *z, const int *positions) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int j = positions ? (positions[i / 2048] - 4) * 4096 + 2 * (i % 2048) : 2 * i;
    z[i] = nibble(h[j]) | (nibble(h[j + 1]) << 4);
}
extern "C" __global__ void store(const float *k, const float *v, H *kc, H *vc, const int *step, int base) {
    int pos = *step;
    int row = pos < 132 ? pos : 4 + (pos - base) % 128;
    int i = threadIdx.x + 256 * blockIdx.x;
    kc[row * 1024 + i] = half_rn(k[i]);
    vc[row * 1024 + i] = half_rn(v[i]);
}
// Store the position table once for the extra 128-dimensional RoPE product.
extern "C" __global__ void angles(H *table, const int *positions, int kept, int dropped) {
    int i = threadIdx.x, t = blockIdx.x;
    float s, c;
    int pos = t < kept ? positions[t] : t + 4 + dropped;
    sincosf(pos * exp2f(-19.931568569324174f * (i / 64.f)), &s, &c);
    table[t * 128 + i] = half_rn(c);
    table[t * 128 + i + 64] = half_rn(s);
}

constexpr int EX = 136;
constexpr float SCALE = 1.4426950408889634f / 11.313708499f;
__device__ float warp_sum(float a) {
    for (int d = 16; d; d /= 2)
        a += __shfl_xor_sync(0xffffffff, a, d);
    return a;
}
// Each group of four queries shares the same WK. The last block projects
// the rotated mean onto cos/sin coefficients and folds in the key bias.
extern "C" __global__ void query(const float *q, const H *wk, const float *sk, H *qh, const float *mu,
                                 const float *ck, float *ex) {
    int h = blockIdx.y, j = blockIdx.x * 128 + threadIdx.x;
    if (blockIdx.x == 12) {
        int b = 4 * h + threadIdx.x / 32, lane = threadIdx.x % 32;
        float bias = 0;
        for (int i = lane; i < 64; i += 32) {
            float x = q[b * 128 + i], y = q[b * 128 + i + 64];
            int a = h * 128 + i;
            bias += x * ck[a] + y * ck[a + 64];
            qh[b * 1664 + 1536 + i] = half_rn((x * mu[a] + y * mu[a + 64]) * SCALE);
            qh[b * 1664 + 1600 + i] = half_rn((y * mu[a] - x * mu[a + 64]) * SCALE);
        }
        bias = warp_sum(bias);
        if (!lane)
            ex[b * EX + 130] = bias;
        return;
    }
    float sum[4] = {};
    for (int i = 0; i < 128; i++) {
        float w = fp(wk[(h * 128 + i) * 1536 + j]);
#pragma unroll
        for (int g = 0; g < 4; g++)
            sum[g] += w * q[(h * 4 + g) * 128 + i];
    }
    for (int g = 0; g < 4; g++)
        qh[(h * 4 + g) * 1664 + j] = half_rn(sum[g] * sk[h] * 2.f);
}

// Exact ring numerator, maximum and denominator in base 2.
extern "C" __global__ void exact(const float *q, const H *kc, const H *vc, float *ex, const int *step) {
    __shared__ float p[160];
    int h = blockIdx.x, i = threadIdx.x, lane = i % 32, k = h / 4 * 128;
    int count = min(132, *step + 1);
    for (int t = i / 32; t < count; t += 8) {
        float a = 0;
        for (int j = lane; j < 128; j += 32)
            a += q[h * 128 + j] * fp(kc[t * 1024 + k + j]);
        a = warp_sum(a);
        if (!lane)
            p[t] = a * SCALE;
    }
    __syncthreads();
    if (i < 32) {
        float m = -1.e30f;
        for (int t = i; t < count; t += 32)
            m = fmaxf(m, p[t]);
        for (int d = 16; d; d /= 2)
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, d));
        float a = 0;
        for (int t = i; t < count; t += 32) {
            float w = exp2f(p[t] - m);
            p[t] = w;
            a += w;
        }
        a = warp_sum(a);
        if (!i) {
            ex[h * EX + 128] = m;
            ex[h * EX + 129] = a;
        }
    }
    __syncthreads();
    float val = 0;
    for (int t = i / 128; t < count; t += 2)
        val += fp(vc[t * 1024 + k + i % 128]) * p[t];
    __syncthreads();
    if (i >= 128)
        p[i - 128] = val;
    __syncthreads();
    if (i < 128)
        ex[h * EX + i] = val + p[i];
}

using W = unsigned;
__device__ __forceinline__ W pair(const H *p) { return *reinterpret_cast<const W *>(p); }
__device__ __forceinline__ W transpose(W v) {
    W r;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0,%1;" : "=r"(r) : "r"(v));
    return r;
}
__device__ __forceinline__ void product(float *s, const W *a, W b0, W b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Two adjacent codes to half2. Inject the four-bit values into mantissas
// at exponent 10, where the unit is 1. Query and WV supply the factor 2.
template <int HI> __device__ __forceinline__ W decode(W x) {
    W a = 0x64006400u | ((x >> (4 * HI)) & 0x000f000fu);
    W b;
    asm("sub.f16x2 %0,%1,%2;" : "=r"(b) : "r"(a), "r"(0x64076407u));
    asm("sub.f16x2 %0,%1,%2;" : "=r"(a) : "r"(b), "r"(0x38003800u));
    return a;
}

// Split the context across CTAs. Twelve warps span the 768 selected bytes,
// the first eight also compute the position correction. Keep packed bytes in registers
// until both QK and the transposed probability product have consumed them.
extern "C" __global__ void __launch_bounds__(384)
    online(const H *qh, const U *codes, const int *layer, const H *rot, float *partial, float *stats,
           const float *ex, const int *step, int dropped) {
    __shared__ float sums[12][16][18];
    __shared__ uint4 buf[3][384];
    __shared__ H prob[16][16];
    __shared__ float scale[16];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, r = lane / 4, c = lane % 4;
    int idx = blockIdx.y * gridDim.x + blockIdx.x;
    int head = 16 * (idx % 2), h = head + r, split = idx / 2;
    int n = *step + 1 - 132 - dropped;
    int col = coord(warp * 128 + c * 32, layer[0]) / 2;
    W q[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = warp * 64 + (i / 4) * 768 + c * 16 + (i % 4) * 4;
        const H *p = qh + h * 1664 + j;
        int d = 2;
        q[i][0] = pair(p);
        q[i][1] = pair(p + 8 * 1664);
        q[i][2] = pair(p + d);
        q[i][3] = pair(p + 8 * 1664 + d);
    }
    const H *rp = qh + h * 1664 + 1536 + (warp % 8) * 16 + 2 * c;
    W rq[4] = {pair(rp), pair(rp + 8 * 1664), pair(rp + 8), pair(rp + 8 * 1664 + 8)};
    float acc[8][2][4] = {};
    int row = threadIdx.x / 16, t = lane % 16;
    float mx = ex[(head + row % 16) * EX + 128], den = 0.f;
    float bias = ex[(head + row % 16) * EX + 130];
    auto prefetch = [&](int start) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const U *src = codes + (start + r + j * 8) * 2048 + col;
            W dst = __cvta_generic_to_shared(&buf[j][threadIdx.x]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
        }
        // Each lane copies 8 adjacent coefficients for one position.
        const H *src = rot + (start + lane / 2) * 128 + (warp % 8) * 16 + (lane % 2) * 8;
        W dst = __cvta_generic_to_shared(&buf[2][threadIdx.x]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
        asm volatile("cp.async.commit_group;");
    };
    if (split * 16 < n)
        prefetch(split * 16);
    for (int start = split * 16; start < n; start += 16 * gridDim.x) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        uint4 rowData[2] = {buf[0][threadIdx.x], buf[1][threadIdx.x]};
        W angles[2][2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const H *p = reinterpret_cast<const H *>(&buf[2][warp * 32 + 2 * r + 16 * j]) + 2 * c;
            angles[j][0] = pair(p);
            angles[j][1] = pair(p + 8);
        }
        __syncwarp();
        if (start + 16 * gridDim.x < n)
            prefetch(start + 16 * gridDim.x);
        float s[2][4] = {};
        W z[2][8][2];
        {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const uint4 a = rowData[j];
                W v[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    W lo = __byte_perm(v[i], 0, 0x4140), hi = __byte_perm(v[i], 0, 0x4342);
                    z[j][i][0] = decode<0>(lo);
                    z[j][i][1] = decode<0>(hi);
                    z[j][i + 4][0] = decode<1>(lo);
                    z[j][i + 4][1] = decode<1>(hi);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; i++) {
#pragma unroll
                for (int j = 0; j < 2; j++)
                    product(s[j], q[i], z[j][i][0], z[j][i][1]);
            }
        }
        if (warp < 8) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                product(s[j], rq, angles[j][0], angles[j][1]);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; j++) {
#pragma unroll
            for (int k = 0; k < 4; k++)
                sums[warp][r + 8 * (k / 2)][8 * j + 2 * c + k % 2] = s[j][k];
        }
        __syncthreads();
        if (row < 16) {
            float v = bias;
#pragma unroll
            for (int i = 0; i < 12; i++)
                v += sums[i][row][t];
            if (start + t >= n)
                v = -1.e30f;
            float m = fmaxf(v, mx);
            for (int i = 8; i; i /= 2)
                m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, i, 16));
            float a = exp2f(mx - m), p = exp2f(v - m);
            prob[row][t] = half_rn(p * 8192.f);
            if (!t)
                scale[row] = a;
            den = den * a + p;
            mx = m;
        }
        __syncthreads();
        {
            W a[4] = {pair(&prob[r][2 * c]), pair(&prob[r + 8][2 * c]), pair(&prob[r][2 * c + 8]),
                      pair(&prob[r + 8][2 * c + 8])};
#pragma unroll
            for (int i = 0; i < 8; i++) {
#pragma unroll
                for (int j = 0; j < 2; j++) {
#pragma unroll
                    for (int k = 0; k < 4; k++)
                        acc[i][j][k] *= scale[r + 8 * (k / 2)];
                    product(acc[i][j], a, transpose(z[0][i][j]), transpose(z[1][i][j]));
                }
            }
        }
    }
    if (row < 16) {
        for (int i = 8; i; i /= 2)
            den += __shfl_xor_sync(0xffffffff, den, i, 16);
        if (!t) {
            stats[(split * 32 + head + row) * 2] = mx;
            stats[(split * 32 + head + row) * 2 + 1] = den;
        }
    }
    {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int b = warp * 64 + (i / 4) * 768 + c * 16 + (i % 4) * 4;
#pragma unroll
            for (int j = 0; j < 2; j++) {
#pragma unroll
                for (int k = 0; k < 4; k++)
                    partial[(split * 32 + h + 8 * (k / 2)) * 1536 + b + 2 * j + k % 2] =
                        acc[i][j][k] * (2.f / 8192.f);
            }
        }
    }
}

extern "C" __global__ void merge(const float *partial, float *u, const float *stats, float *ex, int parts) {
    int h = blockIdx.y, i = blockIdx.x * 128 + threadIdx.x;
    float m = ex[h * EX + 128];
    for (int z = 0; z < parts; z++)
        m = fmaxf(m, stats[(z * 32 + h) * 2]);
    float a = 0, den = 0;
    for (int z = 0; z < parts; z++) {
        float f = exp2f(stats[(z * 32 + h) * 2] - m);
        den += stats[(z * 32 + h) * 2 + 1] * f;
        a += partial[(z * 32 + h) * 1536 + i] * f;
    }
    float b = exp2f(ex[h * EX + 128] - m);
    float norm = 1.f / (den + b * ex[h * EX + 129]);
    u[h * 1536 + i] = a * norm;
    if (i == 0) {
        ex[h * EX + 131] = den * norm;
        ex[h * EX + 132] = b * norm;
    }
}
extern "C" __global__ void value(const float *u, const H *wv, float *partial) {
    int h = blockIdx.y, j = threadIdx.x;
    float a[4] = {};
    for (int i = blockIdx.x * 64; i < (blockIdx.x + 1) * 64; i++) {
        float w = fp(wv[(h * 1536 + i) * 128 + j]);
#pragma unroll
        for (int g = 0; g < 4; g++)
            a[g] += w * u[(h * 4 + g) * 1536 + i];
    }
    for (int g = 0; g < 4; g++)
        partial[(blockIdx.x * 32 + 4 * h + g) * 128 + j] = a[g];
}
extern "C" __global__ void output(const float *partial, const float *sv, const float *cv, const float *ex,
                                  float *out) {
    int h = blockIdx.x, i = threadIdx.x, j = h * 128 + i, k = (h / 4) * 128 + i;
    float a = 0;
    for (int z = 0; z < 24; z++)
        a += partial[z * 4096 + j];
    out[j] = a * sv[h / 4] + cv[k] * ex[h * EX + 131] + ex[h * EX + i] * ex[h * EX + 132];
}

// Rank historical prompt rows by attention from the last eight queries.
// Each warp reads one key for the four query heads in its GQA group.
extern "C" __global__ void score_rows(const float *q, const H *kc, float *scores, int n) {
    int t = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (t >= n)
        return;
    int head = blockIdx.y * 4 + blockIdx.z * 32;
    float a[4] = {};
    for (int i = lane; i < 128; i += 32) {
        float key = fp(kc[(t + 4) * 1024 + blockIdx.y * 128 + i]);
        for (int j = 0; j < 4; j++)
            a[j] += q[(head + j) * 128 + i] * key;
    }
    for (int j = 0; j < 4; j++) {
        float dot = warp_sum(a[j]);
        if (!lane)
            scores[(head + j) * n + t] = dot * SCALE;
    }
}
template <bool MAX> __device__ float reduce(float x) {
    __shared__ float buf[8];
    int i = threadIdx.x;
    for (int d = 16; d; d /= 2) {
        float y = __shfl_xor_sync(0xffffffff, x, d);
        x = MAX ? fmaxf(x, y) : x + y;
    }
    if (i % 32 == 0)
        buf[i / 32] = x;
    __syncthreads();
    x = buf[i % 8];
    for (int d = 4; d; d /= 2) {
        float y = __shfl_xor_sync(0xffffffff, x, d);
        x = MAX ? fmaxf(x, y) : x + y;
    }
    return x;
}
extern "C" __global__ void normalize_rows(float *scores, int n) {
    float *p = scores + blockIdx.x * n;
    float m = -1.e30f;
    for (int i = threadIdx.x; i < n; i += 256)
        m = fmaxf(p[i], m);
    m = reduce<true>(m);
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += 256) {
        p[i] = exp2f(p[i] - m);
        sum += p[i];
    }
    sum = reduce<false>(sum);
    for (int i = threadIdx.x; i < n; i += 256)
        p[i] /= sum;
}
extern "C" __global__ void accumulate_rows(const float *scores, float *votes, int n, int heads) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n)
        return;
    float sum = 0;
    for (int h = 0; h < heads; h++)
        sum += scores[h * n + i];
    votes[i] += sum;
}
