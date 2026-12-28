"""Run the shared Q2_K device arithmetic on a host C++20 compiler with a 32-lane shuffle shim."""

import os
import subprocess
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "src/cuda/kernels.cu"
source = SOURCE.read_text()
device = source[source.index("struct Q2MmqX"):source.index("// The q8 row")]
weight = source[source.index("template <> struct QI<10>"):source.index("template <> struct QI<11>")]

SHIM = r"""
#include <algorithm>
#include <array>
#include <barrier>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#define __device__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define ROWB(cols, bytes) (size_t(cols) * (bytes) / 256)
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using std::min;
struct float2 { float x, y; };
float2 make_float2(float x, float y) { return {x, y}; }
struct GemmTile { const u8* w; int m0, cnt; };
struct Dim { int x, y, z; };
thread_local Dim threadIdx, blockIdx;
std::barrier sync_lanes(32);
std::array<u32, 32> shuffle_words;

void __syncwarp() { sync_lanes.arrive_and_wait(); }
template<class T> T __shfl_xor_sync(unsigned, T val, int offset) {
    const int lane = threadIdx.x & 31;
    shuffle_words[lane] = std::bit_cast<u32>(val);
    __syncwarp();
    const T result = std::bit_cast<T>(shuffle_words[lane ^ offset]);
    __syncwarp();
    return result;
}
u16 f2h(float x) { return std::bit_cast<u16>(_Float16(x)); }
float h2f(u16 x) { return std::bit_cast<_Float16>(x); }
u32 ldu32(const u8* p) { u32 x; std::memcpy(&x, p, 4); return x; }
int pack4(int a, int b, int c, int d) {
    return int(u32(u8(a)) | (u32(u8(b)) << 8) | (u32(u8(c)) << 16) | (u32(u8(d)) << 24));
}
int __dp4a(int a, int b, int s) {
    for (int i = 0; i < 4; ++i)
        s += int(int8_t(u32(a) >> (8*i))) * int(int8_t(u32(b) >> (8*i)));
    return s;
}
float silu(float x) { return x / (1.0f + std::exp(-x)); }
template<int> struct QI;

template<class F> void wave(int warp, Dim block, F f) {
    std::vector<std::jthread> threads;
    for (int lane = 0; lane < 32; ++lane)
        threads.emplace_back([=, &f] {
            threadIdx = {32 * warp + lane, 0, 0};
            blockIdx = block;
            f(lane);
        });
}
"""

FIXTURE = r"""
struct Activation {
    std::array<int, 128> q{};
    std::array<u16, 8> ds{};
    std::array<int, 8> sum{};
};
Activation reference(const float* row, int n) {
    Activation out;
    for (int half = 0; half < 2; ++half) {
        const int base = half * 64;
        float peak = 0.0;
        for (int i = base; i < n && i < base + 64; ++i) peak = std::max(peak, std::abs(row[i]));
        if (!peak) continue;
        const float inv = 127.0f / peak;
        const float scale = 1.0f / inv;
        out.ds[half] = f2h(scale);
        for (int i = base; i < n && i < base + 64; ++i) {
            out.q[i] = int(std::round(row[i] * inv));
            out.sum[i / 16] += out.q[i];
        }
        for (int group = base / 16; group < std::min(base / 16 + 4, 6); ++group)
            out.ds[2 + group] = f2h(scale * out.sum[group]);
    }
    return out;
}

void check_quant(int cols) {
    std::vector<float> x(cols);
    std::fill_n(x.begin(), 128, 0.0f); // a whole zero block
    x[128] = 127; x[129] = 0.5f; x[130] = -0.5f; x[131] = 2.5f; x[132] = -2.5f;
    x[160] = 63.5f; x[161] = 1.5f; // shares the scale set by x[128], across the old 32-value boundary
    x[192] = 63.5f; x[193] = 0.25f; x[194] = -0.25f;
    for (int i = 256; i < cols; ++i) x[i] = float(i % 397 - 198) * (1.0f / 23);
    for (int base = 0; base < cols; base += 128) {
        Q2MmqX actual{};
        wave(0, {}, [&](int lane) { q2k_mmq_quant(x.data() + base, cols - base, lane, actual); });
        auto want = reference(x.data() + base, std::min(128, cols - base));
        for (int i = 0; i < 8; ++i) assert(actual.ds[i] == want.ds[i]);
        for (int i = 0; i < 128; ++i)
            assert(int8_t(u32(actual.qs[i / 4]) >> (8 * (i % 4))) == want.q[i]);
        if (base == 128) {
            assert(actual.ds[0] == 0x3c00 && actual.ds[1] == 0x3800);
            assert(u32(actual.qs[0]) == 0x03ff017f && u32(actual.qs[16]) == 0x00ff017f);
            assert(u32(actual.qs[8]) == 0x00000240 && actual.ds[4] == f2h(66.0f));
            assert(actual.ds[2] == f2h(127.0f) && actual.ds[6] == f2h(63.5f));
        }
    }
}

void check_gemm() {
    constexpr int cols = 2304, rows = 33, tokens = 9, stride = 2308;
    const u16 d = f2h(0.1537f), m = f2h(0.05973f);
    std::vector<u8> w(rows * ROWB(cols, 84));
    std::vector<float> x(tokens * stride, 999.0f);
    std::vector<float> y(tokens * (rows + 1), -123.0f);
    for (size_t base = 0; base < w.size(); base += 84) {
        for (int i = 0; i < 16; ++i) w[base + i] = u8(0x18 + (i % 8) * 0x11);
        std::fill_n(w.data() + base + 16, 64, 0xaa); // all Q2_K codes = 2
        std::memcpy(w.data() + base + 80, &d, 2);
        std::memcpy(w.data() + base + 82, &m, 2);
    }
    for (int j = 0; j < tokens; ++j)
        for (int i = 0; i < cols; ++i) x[j*stride+i] = float((i * 19 + j * 73) % 521 - 260) / (19 + j);
    int route[tokens] = {8, 3, 1, 6, 2, 0, 5, 7, 4};
    GemmTile tile{w.data(), 0, tokens};
    for (int j = 0; j < tokens; ++j)
        for (int bx = 0; bx < 2; ++bx)
            wave(j % 8, {bx, 0, j / 8}, [&](int) {
                gemmi_q2_k_d2s6(&tile, nullptr, 0, x.data(), stride, route, y.data(), rows + 1, rows, cols, 0, 1.0f);
            });
    double maximum = 0;
    for (int j = 0; j < tokens; ++j) {
        double expected = 0;
        for (int base = 0; base < cols; base += 128) {
            const auto q = reference(x.data() + route[j]*stride + base, 128);
            for (int group = 0; group < 8; ++group) {
                const u8 packed = w[(base % 256) / 16 + group];
                const float wd = h2f(f2h(h2f(d) * (packed & 15)));
                const float wm = h2f(f2h(h2f(m) * (packed >> 4)));
                const double scale = h2f(q.ds[group/4]);
                const double sum = group < 6 ? h2f(q.ds[2+group]) : scale * q.sum[group];
                expected += scale * (2 * q.sum[group]) * wd - sum * wm;
            }
        }
        for (int row = 0; row < rows; ++row) {
            const double error = std::abs(expected - y[j*(rows+1)+row]);
            maximum = std::max(maximum, error);
            assert(error < 0.003);
        }
        assert(y[j*(rows+1)+rows] == -123.0f);
    }
    std::printf("maximum absolute dot error against wide D2S6 reference: %.9g\n", maximum);
}

// An independent float32 fold fixture distinguishes the three reference operation orders by their result bits.
void check_order() {
    const int dot[8] = {-1384, -3230, 5203, -3803, -2539, -4443, -3847, -2145};
    const int sums[2] = {304, 297};
    const u16 ds[8] = {0x2d14, 0x30e8, 0xd783, 0x550e, 0xd2fe, 0xd6f9, 0x5cae, 0x5415};
    const u16 dd[8] = {0x224c, 0x295a, 0x295a, 0x295a, 0x248f, 0x248f, 0x2cdd, 0x248f};
    const u16 mm[8] = {0x339e, 0x339e, 0x2946, 0x339e, 0x2345, 0x2946, 0x36b8, 0x2345};
    float2 dm[8];
    for (int i = 0; i < 8; ++i) dm[i] = {h2f(dd[i]), h2f(mm[i])};
    assert(std::bit_cast<u32>(q2k_mmq_fold<0>(0, dot, sums, dm, ds)) == 0xc28434da);
    assert(std::bit_cast<u32>(q2k_mmq_fold<1>(0, dot, sums, dm, ds)) == 0xc28434db);
    assert(std::bit_cast<u32>(q2k_mmq_fold<2>(0, dot, sums, dm, ds)) == 0xc28434d9);
}

int main() {
    for (int width : {896, 897, 2304, 2305}) check_quant(width);
    check_order();
    check_gemm();
}
"""

with tempfile.TemporaryDirectory(prefix="strata-q2k-mmq-") as tmp:
    path = Path(tmp) / "test.cpp"
    path.write_text(SHIM + weight + device + FIXTURE)
    for label, flags in (
        ("Pascal/Volta", ["-DSTRATA_HIP=0", "-D__CUDA_ARCH__=610"]),
        ("NVIDIA MMA", ["-DSTRATA_HIP=0", "-D__CUDA_ARCH__=800"]),
        ("AMD WMMA", ["-DSTRATA_HIP=1", "-DSTRATA_WMMA=1"]),
    ):
        exe = str(Path(tmp) / "test")
        print(label, flush=True)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", *flags,
                        str(path), "-o", exe], check=True)
        subprocess.run([exe], check=True)
