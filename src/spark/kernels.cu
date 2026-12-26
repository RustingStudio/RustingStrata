// SparkV1.1. Row-major FP32 weights, activations and caches.
#define KERNEL extern "C" __global__ void
__device__ float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float sum(float v) {
    for (int s = 16; s; s >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, s);
    return v;
}
__device__ float reduce(float v) {
    __shared__ float partial[32];
    int i = threadIdx.x;
    v = sum(v);
    if (!(i % 32))
        partial[i / 32] = v;
    __syncthreads();
    float result = sum(i % 32 < blockDim.x / 32 ? partial[i % 32] : 0.f);
    __syncthreads();
    return result;
}

// One warp per output for decode. All input widths are multiples of 32.
KERNEL mv(const float *w, const float *x, float *y, int k, int m) {
    int r = blockIdx.x * 4 + threadIdx.x / 32;
    if (r >= m)
        return;
    x += blockIdx.y * k;
    float a = 0;
    for (int i = threadIdx.x % 32; i < k; i += 32)
        a += w[r * k + i] * x[i];
    a = sum(a);
    if (!(threadIdx.x % 32))
        y[blockIdx.y * m + r] = a;
}

// 32 tokens x 32 outputs per tile, four outputs and four tokens per thread.
KERNEL mm(const float *w, const float *x, float *y, int k, int m, int n) {
    __shared__ float a[16][33], b[16][33];
    int t = threadIdx.x, r = blockIdx.x * 32, c = blockIdx.y * 32;
    float acc[4][4] = {};
    for (int p = 0; p < k; p += 16) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int u = t / 16 + 4 * i, j = t % 16;
            a[j][u] = w[(r + u) * k + p + j];
            b[j][u] = c + u < n ? x[(c + u) * k + p + j] : 0;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 16; j++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
#pragma unroll
                for (int l = 0; l < 4; l++)
                    acc[i][l] += a[j][t % 8 + 8 * l] * b[j][t / 8 + 8 * i];
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; i++)
        if (c + t / 8 + 8 * i < n)
            for (int l = 0; l < 4; l++)
                y[(c + t / 8 + 8 * i) * m + r + t % 8 + 8 * l] = acc[i][l];
}
KERNEL spark_norm(const float *x, const float *w, float *out) {
    int i = threadIdx.x;
    float v = x[blockIdx.x * blockDim.x + i];
    out[blockIdx.x * blockDim.x + i] = v * rsqrtf(reduce(v * v) / blockDim.x + 1e-6f) * w[i];
}
KERNEL residual(float *x, const float *y, const float *gate, int mode) {
    int t = blockIdx.x, i = t * 512 + threadIdx.x;
    float g = mode ? gate[t] : 1.f;
    if (g > 0)
        x[i] += y[i] * (mode == 2 ? g : 1.f);
}
KERNEL swiglu(float *a, const float *b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    a[i] *= sig(a[i]) * b[i];
}
KERNEL route(float *x, const float *w, float threshold, float *g, float *saved) {
    int i = blockIdx.x * 512 + threadIdx.x;
    saved[i] = x[i];
    float v = .1f * sig(reduce(x[i] * w[threadIdx.x]));
    if (!threadIdx.x)
        g[blockIdx.x] = v > threshold ? v : 0.f;
}
KERNEL fuse(float *x, const float *k, const float *v, const float *kb, const float *vb, const float *qn,
            const float *kn, const float *gate, int repeat) {
    if (repeat && !gate[blockIdx.x])
        return;
    int j = threadIdx.x, i = blockIdx.x * 512 + j;
    float a = x[i], b = k[i] + kb[j];
    float q = a * rsqrtf(reduce(a * a) / 512 + 1e-6f) * qn[j];
    float key = b * rsqrtf(reduce(b * b) / 512 + 1e-6f) * kn[j];
    float s = reduce(q * key) * rsqrtf(512.f);
    x[i] += sig(s == 0 ? 0 : copysignf(sqrtf(fmaxf(fabsf(s), 1e-6f)), s)) * (v[i] + vb[j]);
}

// The first three rows hold the previous chunk's raw convolution inputs.
KERNEL conv(const float *raw, const float *w, float *y) {
    int j = blockIdx.y * 64 + threadIdx.x, i = blockIdx.x * 1024 + j;
    float s = 0;
    for (int l = 0; l < 4; l++)
        s += raw[i + (3 - l) * 1024] * w[j * 4 + l];
    s *= sig(s);
    if (j < 512)
        s /= fmaxf(sqrtf(reduce(s * s)), 1e-6f);
    y[i] = s;
}
KERNEL history(float *raw, int n) {
    int i = blockIdx.x * 1024 + threadIdx.x;
    // One thread owns all three lags when the ranges overlap.
    for (int l = 0; l < 3; l++)
        raw[l * 1024 + i] = raw[(n + l) * 1024 + i];
}
KERNEL delta(const float *y, const float *decay, const float *write, const float *bias, const float *scale,
             float *state, float *out, int n) {
    int j = blockIdx.x * 4 + threadIdx.x / 32, h = j / 128, l = threadIdx.x % 32;
    state += j * 64 + l;
    float a = state[0], b = state[32];
    for (int t = 0; t < n; t++, y += 1024) {
        float z = decay[4 * t + h] + bias[h];
        float alpha = expf(-expf(scale[h]) * (z > 20 ? z : log1pf(expf(z))));
        a *= alpha;
        b *= alpha;
        const float *q = y + h * 64 + l;
        float k = q[256], kk = q[288];
        float d = sig(write[4 * t + h]) * (y[512 + j] - sum(a * k + b * kk));
        a += d * k;
        b += d * kk;
        float v = sum(a * q[0] + b * q[32]);
        if (!l)
            out[t * 512 + j] = v;
    }
    state[0] = a;
    state[32] = b;
}
KERNEL delta_gate(float *x, const float *g, const float *w) {
    int i = blockIdx.x * 128 + threadIdx.x;
    float a = x[i];
    x[i] = a * rsqrtf(reduce(a * a) / 128 + 1e-6f) * w[threadIdx.x] * sig(g[i]);
}
KERNEL rope(float *x, int pos, int stride, int offset) {
    int j = threadIdx.x;
    x += blockIdx.x * stride + offset + (64 + offset) * blockIdx.y + j;
    float s, c;
    sincosf((pos + blockIdx.x) * powf(500000.f, -j / 32.f), &s, &c);
    float a = x[0], b = x[32];
    x[0] = a * c - b * s;
    x[32] = b * c + a * s;
}

// Each warp streams a disjoint stripe of the causal prefix. MLA stores
// expanded content keys/values and one shared rotary key per position.
KERNEL attention(const float *q, const float *k, const float *v, const float *rot, float *out, int pos,
                 int mla, int parts) {
    int h = blockIdx.y / parts, part = blockIdx.y % parts, t = blockIdx.x, l = threadIdx.x % 32,
        w = threadIdx.x / 32;
    int d = mla ? 128 : 64, kv = mla ? h : h / 4;
    q += t * 512 + h * d + l;
    int end = pos + t + 1;
    float best = -1e30f, z = 0, a[4] = {};
    for (int i = (mla ? 0 : max(0, end - 1024)) + w + 8 * part; i < end; i += 8 * parts) {
        const float *key = k + i * (mla ? 256 : 128) + kv * 64 + l;
        float s = q[0] * key[0] + q[32] * key[32];
        if (mla)
            s += q[64] * rot[i * 64 + l] + q[96] * rot[i * 64 + l + 32];
        s = sum(s) * (mla ? 0.08838834765f : 0.125f);
        float m = fmaxf(best, s), old = expf(best - m), p = expf(s - m);
        z = z * old + p;
        best = m;
#pragma unroll
        for (int j = 0; j < 4; j++)
            if (j * 32 < d)
                a[j] = a[j] * old + p * v[i * (mla ? 512 : 128) + kv * d + j * 32 + l];
    }
    __shared__ float buf[8][128], mx[8], den[8];
    if (!l) {
        mx[w] = best;
        den[w] = z;
    }
    for (int j = 0; j < 4; j++)
        buf[w][j * 32 + l] = a[j];
    __syncthreads();
    int r = threadIdx.x;
    if (r >= d)
        return;
    float m = mx[0];
    for (int i = 1; i < 8; i++)
        m = fmaxf(m, mx[i]);
    float num = 0, total = 0;
    for (int i = 0; i < 8; i++) {
        float p = expf(mx[i] - m);
        num += buf[i][r] * p;
        total += den[i] * p;
    }
    if (parts == 1)
        out[t * 512 + h * d + r] = num / total;
    else {
        float *tile = out + blockIdx.y * 130;
        tile[r] = num;
        if (!r) {
            tile[128] = m;
            tile[129] = total;
        }
    }
}

// Merge partial softmax numerators and denominators in a common scale.
KERNEL merge(const float *tiles, float *out, int parts) {
    int j = threadIdx.x;
    tiles += blockIdx.x * parts * 130;
    __shared__ float weight[64], den;
    if (!j) {
        float best = tiles[128];
        for (int i = 1; i < parts; i++)
            best = fmaxf(best, tiles[i * 130 + 128]);
        float z = 0;
        for (int i = 0; i < parts; i++) {
            weight[i] = expf(tiles[i * 130 + 128] - best);
            z += weight[i] * tiles[i * 130 + 129];
        }
        den = z;
    }
    __syncthreads();
    float v = 0;
    for (int i = 0; i < parts; i++)
        v += tiles[i * 130 + j] * weight[i];
    out[blockIdx.x * blockDim.x + j] = v / den;
}
