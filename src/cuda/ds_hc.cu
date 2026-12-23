// DeepSeek-V4.1's hyper-connections on a prompt chunk, to the bit of `deepseek::ops`: every product and sum is rounded
// on its own and taken in the host's order. A token has four residual streams of n in x and 24 coefficients in c:
// pre[4], post[4], comb[4][4]. Compiled after kernels.cu with STRATA_DS_PREFILL_RESIDENT=1.

// ops::hc_collapse
extern "C" __global__ void ds_hc_collapse(const float *x, const float *c, float *y, int rows, int n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * n) return;
    size_t t = i / n, j = i % n;
    float v = -0.0f;
    for (int s = 0; s < 4; ++s) v = __fadd_rn(v, __fmul_rn(x[(4 * t + s) * n + j], c[t * 24 + s]));
    y[i] = v;
}

// ops::rms_norm (w = 0) and rms_norm_w: a warp a row, four rows a block. Every lane adds the squares of the warp's 32
// columns one after the other, so all hold the serial sum.
extern "C" __global__ void ds_hc_rms(const float *x, const float *w, float *y, int rows, int n, float eps) {
    size_t t = (size_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    if (t >= (size_t)rows) return;
    int lane = threadIdx.x & 31;
    x += t * n;
    y += t * n;
    float sum = -0.0f;
    int base = 0;
    for (; base + 32 <= n; base += 32) {
        float v = x[base + lane], sq = __fmul_rn(v, v);
        #pragma unroll
        for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, __shfl_sync(0xffffffffu, sq, k));
    }
    if (base < n) {
        float v = base + lane < n ? x[base + lane] : 0.0f, sq = __fmul_rn(v, v);
        for (int k = 0; k < n - base; ++k) sum = __fadd_rn(sum, __shfl_sync(0xffffffffu, sq, k));
    }
    float scale = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, (float)n), eps)));
    // x and y may be the same rows: every lane has read before any writes.
    __syncwarp();
    for (int j = lane; j < n; j += 32) {
        float z = __fmul_rn(x[j], scale);
        y[j] = w ? __fmul_rn(z, w[j]) : z;
    }
}

// ops::hc_post in place: a thread owns a column of a token's four streams and reads it whole before it writes.
extern "C" __global__ void ds_hc_post(float *x, const float *f, const float *c, int rows, int n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * n) return;
    size_t t = i / n, j = i % n;
    float old[4];
    for (int s = 0; s < 4; ++s) old[s] = x[(4 * t + s) * n + j];
    for (int d = 0; d < 4; ++d) {
        float v = __fmul_rn(f[i], c[t * 24 + 4 + d]);
        for (int s = 0; s < 4; ++s) v = __fadd_rn(v, __fmul_rn(old[s], c[t * 24 + 8 + d + 4 * s]));
        x[(4 * t + d) * n + j] = v;
    }
}
