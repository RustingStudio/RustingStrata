//! Hardware capability probes and Q4_K GEMV microbenchmarks (Q8_32 vs direct FP32) on Apple Silicon Metal.

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("metal_probe_bench is macOS-only.");
}

#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    macos::run()
}

#[cfg(target_os = "macos")]
mod macos {
    use half::f16;
    use memmap2::{Mmap, MmapMut};
    use rusting_strata::backend::{Backend, Buf, WeightUse};
    use rusting_strata::gguf::sys_page_size;
    use rusting_strata::memory::{available_ram, total_ram};
    use rusting_strata::metal::pipeline::MetalConst;
    use rusting_strata::metal::Metal;
    use rusting_strata::quant::GgmlType;
    use rusting_strata::weights::Tensor;
    use std::io::Write;
    use std::time::{Duration, Instant};

    struct TempFileGuard(std::path::PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn create_exclusive_temp_file(prefix: &str) -> anyhow::Result<(TempFileGuard, std::fs::File)> {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        use std::os::unix::fs::OpenOptionsExt;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::{SystemTime, UNIX_EPOCH};

        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        for _ in 0..64 {
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let mut h = RandomState::new().build_hasher();
            h.write_u64(seq);
            let rnd = h.finish();
            let path = dir.join(format!("{prefix}_{pid}_{ts}_{seq}_{rnd:016x}.bin"));
            match std::fs::OpenOptions::new()
                .create_new(true)
                .read(true)
                .write(true)
                .mode(0o600)
                .open(&path)
            {
                Ok(file) => return Ok((TempFileGuard(path), file)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
        anyhow::bail!("failed to create unique temporary file in {}", dir.display())
    }

    const PROBE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct IndirectArgs {
    uint64_t ptr_table;
    uint64_t out_ptr;
    uint32_t n;
};

kernel void indirect_add(
    constant IndirectArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= a.n) return;
    const device uint64_t* tbl = (const device uint64_t*)a.ptr_table;
    const device float* x = (const device float*)tbl[0];
    const device float* y = (const device float*)tbl[1];
    device float* out = (device float*)a.out_ptr;
    out[gid] = x[gid] + 2.0f * y[gid];
}

struct NoCopyArgs {
    uint64_t src_ptr;
    uint64_t out_ptr;
    uint32_t n_u32;
};

kernel void nocopy_checksum(
    constant NoCopyArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= a.n_u32) return;
    const device uint8_t* src = (const device uint8_t*)a.src_ptr;
    device uint32_t* out = (device uint32_t*)a.out_ptr;
    // Read single bytes at stride to cover arbitrary partial tail pages cleanly.
    uint8_t b = src[gid];
    atomic_fetch_add_explicit((device atomic_uint*)out, (uint)b, memory_order_relaxed);
}

struct StreamArgs {
    uint64_t src_ptr;
    uint64_t out_ptr;
    uint32_t n_vec4;
};

// 512 MiB coalesced uint4 streaming read baseline (128B/thread per loop iteration via 8x unroll).
kernel void stream_read_u4(
    constant StreamArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint nthreads [[threads_per_grid]])
{
    const device uint4* p = (const device uint4*)a.src_ptr;
    uint4 acc = uint4(0);
    uint stride = nthreads;
    uint i = gid;
    for (; i + 3 * stride < a.n_vec4; i += 4 * stride) {
        acc ^= p[i];
        acc ^= p[i + stride];
        acc ^= p[i + 2 * stride];
        acc ^= p[i + 3 * stride];
    }
    for (; i < a.n_vec4; i += stride) {
        acc ^= p[i];
    }
    uint s = acc.x ^ acc.y ^ acc.z ^ acc.w;
    s ^= simd_shuffle_xor(s, 16);
    s ^= simd_shuffle_xor(s, 8);
    s ^= simd_shuffle_xor(s, 4);
    s ^= simd_shuffle_xor(s, 2);
    s ^= simd_shuffle_xor(s, 1);
    if (simd_lane == 0 && s == 0xdeadbeefu) {
        ((device uint*)a.out_ptr)[gid] = s;
    }
}

kernel void noop_kernel(
    constant uint64_t& out_ptr [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0x7fffffffu) {
        *((device uint*)out_ptr) = gid;
    }
}

kernel void pso_bm64_skeleton(
    constant uint64_t& out_ptr [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint gid [[thread_position_in_grid]])
{
    // 64 * (32 + 8) * 2 * 2 = 10240 B
    threadgroup half xs[64 * 40];
    threadgroup half ws[64 * 40];
    xs[tid] = (half)tid;
    ws[tid] = (half)1.0h;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid == 0) {
        *((device float*)out_ptr) = float(xs[0]) + float(ws[0]);
    }
}

kernel void pso_hd256_skeleton(
    constant uint64_t& out_ptr [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint gid [[thread_position_in_grid]])
{
    // Exact HD256_SERIAL_KV budget: 8448 + 8448 + 1024 + 768 + 192 = 18880 B
    threadgroup half q_tile[16 * 264];
    threadgroup half kv_tile[16 * 264];
    threadgroup float scores[16 * 16];
    threadgroup half probs[16 * 24];
    threadgroup float state[16 * 3];
    q_tile[tid] = (half)1.0h;
    kv_tile[tid] = (half)1.0h;
    if (tid < 256) scores[tid] = 0.0f;
    if (tid < 384) probs[tid] = (half)0.0h;
    if (tid < 48) state[tid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid == 0) {
        *((device float*)out_ptr) = float(q_tile[0]) + float(kv_tile[0]) + scores[0] + float(probs[0]) + state[0];
    }
}
"#;

    const Q4K_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant uint FC_ROWS_PER_SG [[function_constant(0)]];
constant uint FC_UNROLL [[function_constant(1)]];

struct QuantXqArgs {
    uint64_t x_ptr;
    uint64_t out_ptr;
    uint32_t n;
};

// Matches src/cuda/kernels.cu & tests/kernels.rs `as_seen`: 32 elements per group, rint(v * (127 / max_abs)).
kernel void quant_xq_32(
    constant QuantXqArgs& a [[buffer(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint blk = gid;
    if (blk * 32 >= a.n) return;
    const device float* x = (const device float*)a.x_ptr + blk * 32;
    device int8_t* q_out = (device int8_t*)a.out_ptr + blk * 32;
    device float* d_out = (device float*)(a.out_ptr + a.n) + blk;

    float v = x[lane];
    float mx = simd_max(abs(v));
    float id = mx > 0.0f ? (127.0f / mx) : 0.0f;
    int q = (int)rint(v * id);
    q_out[lane] = (int8_t)q;
    if (lane == 0) {
        d_out[0] = mx / 127.0f;
    }
}

struct GemvQ4KArgs {
    uint64_t w_ptr;
    uint64_t x_ptr;
    uint64_t y_ptr;
    uint32_t rows;
    uint32_t cols;
};

inline void unpack_scale_min_k4(uint j, const device uint8_t* sc, thread uint& s, thread uint& m) {
    if (j < 4) {
        s = sc[j] & 63u;
        m = sc[j + 4] & 63u;
    } else {
        s = (sc[j + 4] & 0xFu) | ((sc[j - 4] >> 6) << 4);
        m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
}

// Q8_32 xq path: reads quant_xq (int8 + f32 scale/32), emulates dp4a in int32 (short4 unpack -> int sum, zero overflow).
// 1 simdgroup (32 lanes) per row; lane L handles 8 consecutive elements at offset 8*L within each 256-elem Q4_K block.
kernel void gemv_q4_k_xq(
    constant GemvQ4KArgs& a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]])
{
    uint row = tgid * simds_per_tg + simd_id;
    if (row >= a.rows) return;
    uint nsb = a.cols >> 8;
    const device uint8_t* w = (const device uint8_t*)a.w_ptr + (uint64_t)row * (uint64_t)(nsb * 144u);
    const device int8_t* xq = (const device int8_t*)a.x_ptr;
    const device float* xd = (const device float*)(a.x_ptr + a.cols);
    device float* y = (device float*)a.y_ptr;

    uint sub_pair = lane >> 3;        // 0..3 (which 64-elem chunk)
    uint hi_half = (lane >> 2) & 1u;  // 0: low nibble, 1: high nibble
    uint byte_off = (lane & 3u) * 8u; // 0, 8, 16, 24 within 32B chunk
    uint sc_idx = 2u * sub_pair + hi_half;

    float acc = 0.0f;
    for (uint sb = 0; sb < nsb; ++sb) {
        const device uint8_t* b = w + (uint64_t)sb * 144u;
        half d0 = *((const device half*)b);
        half dmin0 = *((const device half*)(b + 2));
        uint s_i, m_i;
        unpack_scale_min_k4(sc_idx, b + 4, s_i, m_i);
        float d = float(d0) * float(s_i);
        float mn = float(dmin0) * float(m_i);

        const device uint* q_u32 = (const device uint*)(b + 16u + sub_pair * 32u + byte_off);
        uint w0 = q_u32[0];
        uint w1 = q_u32[1];
        if (hi_half != 0u) {
            w0 = (w0 >> 4) & 0x0F0F0F0Fu;
            w1 = (w1 >> 4) & 0x0F0F0F0Fu;
        } else {
            w0 &= 0x0F0F0F0Fu;
            w1 &= 0x0F0F0F0Fu;
        }

        const device int8_t* xp = xq + sb * 256u + lane * 8u;
        int4 x0 = int4((int)xp[0], (int)xp[1], (int)xp[2], (int)xp[3]);
        int4 x1 = int4((int)xp[4], (int)xp[5], (int)xp[6], (int)xp[7]);
        int4 wv0 = int4((int)(w0 & 0xFFu), (int)((w0 >> 8) & 0xFFu), (int)((w0 >> 16) & 0xFFu), (int)((w0 >> 24) & 0xFFu));
        int4 wv1 = int4((int)(w1 & 0xFFu), (int)((w1 >> 8) & 0xFFu), (int)((w1 >> 16) & 0xFFu), (int)((w1 >> 24) & 0xFFu));
        int dot = x0[0]*wv0[0] + x0[1]*wv0[1] + x0[2]*wv0[2] + x0[3]*wv0[3]
                + x1[0]*wv1[0] + x1[1]*wv1[1] + x1[2]*wv1[2] + x1[3]*wv1[3];
        int sx = x0[0] + x0[1] + x0[2] + x0[3] + x1[0] + x1[1] + x1[2] + x1[3];
        float dx = xd[sb * 8u + (lane >> 2)];
        acc = fma(d * dx, float(dot), acc);
        acc = fma(-(mn * dx), float(sx), acc);
    }
    float row_sum = simd_sum(acc);
    if (lane == 0) {
        y[row] = row_sum;
    }
}

// Direct FP32 x path: reads FP32 x directly, unpacks Q4_K weights in registers, FP32 FMA accumulation.
// FC_ROWS_PER_SG (1, 2, or 4) rows per simdgroup, FC_UNROLL (1, 2, or 4) superblocks per step.
inline float q4k_sb_step(
    const device uint8_t* b,
    uint sub_pair,
    uint hi_half,
    uint byte_off,
    uint sc_idx,
    float4 xv0,
    float4 xv1,
    float sx)
{
    half2 dm = *((const device half2*)b);
    uint s_i, m_i;
    unpack_scale_min_k4(sc_idx, b + 4, s_i, m_i);
    float d = float(dm.x) * float(s_i);
    float mn = float(dm.y) * float(m_i);
    const device uint2* q2 = (const device uint2*)(b + 16u + sub_pair * 32u + byte_off);
    uint2 qw = *q2;
    uint sh = hi_half * 4u;
    uint p0 = (qw.x >> sh) & 0x0F0F0F0Fu;
    uint p1 = (qw.y >> sh) & 0x0F0F0F0Fu;
    float dot = fma(float(p0 & 0xFFu), xv0.x,
                fma(float((p0 >> 8) & 0xFFu), xv0.y,
                fma(float((p0 >> 16) & 0xFFu), xv0.z,
                fma(float((p0 >> 24) & 0xFFu), xv0.w,
                fma(float(p1 & 0xFFu), xv1.x,
                fma(float((p1 >> 8) & 0xFFu), xv1.y,
                fma(float((p1 >> 16) & 0xFFu), xv1.z,
                    float((p1 >> 24) & 0xFFu) * xv1.w)))))));
    return fma(d, dot, fma(-mn, sx, 0.0f));
}

// Fast bitmask-assisted unpack: converts 4 low-nibbles packed in 0x0F0F0F0F into 4 floats without shifts/masks per lane.
// Matches `as_float(0x4B000000 | byte) - 8388608.0f` or direct nibble->half4 conversion.
inline float q4k_sb_step_fast(
    const device uint8_t* b,
    uint sub_pair,
    uint hi_half,
    uint byte_off,
    uint sc_idx,
    float4 xv0,
    float4 xv1,
    float sx)
{
    half2 dm = *((const device half2*)b);
    // Load 12 scale bytes as 3 uint32s (b is 16B aligned -> b+4 is 4B aligned!).
    const device uint* sc32 = (const device uint*)(b + 4);
    uint w0 = sc32[0], w1 = sc32[1], w2 = sc32[2];
    uint s_i, m_i;
    if (sc_idx < 4u) {
        uint sh = sc_idx * 8u;
        s_i = (w0 >> sh) & 63u;
        m_i = (w1 >> sh) & 63u;
    } else {
        uint j = sc_idx - 4u;
        uint sh = j * 8u;
        uint b_hi = (w2 >> sh) & 0xFFu;
        s_i = (b_hi & 0xFu) | (((w0 >> (sh + 6u)) & 3u) << 4);
        m_i = (b_hi >> 4) | (((w1 >> (sh + 6u)) & 3u) << 4);
    }
    float d = float(dm.x) * float(s_i);
    float mn = float(dm.y) * float(m_i);

    const device uint2* q2 = (const device uint2*)(b + 16u + sub_pair * 32u + byte_off);
    uint2 qw = *q2;
    uint sh = hi_half * 4u;
    uint p0 = (qw.x >> sh) & 0x0F0F0F0Fu;
    uint p1 = (qw.y >> sh) & 0x0F0F0F0Fu;

    // IEEE-754 float magic: 0x3F800000 + (nibble << 23)? No, 0x4B000000 | n = 8388608.0 + n (exact for integers 0..15).
    // Even simpler in Metal: uchar4 cast to float4!
    uchar4 u0 = as_type<uchar4>(p0);
    uchar4 u1 = as_type<uchar4>(p1);
    float4 f0 = float4(u0);
    float4 f1 = float4(u1);
    float dprod = dot(f0, xv0) + dot(f1, xv1);
    return fma(d, dprod, -mn * sx);
}

kernel void gemv_q4_k_f32(
    constant GemvQ4KArgs& a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]])
{
    uint r0 = (tgid * simds_per_tg + simd_id) * FC_ROWS_PER_SG;
    if (r0 >= a.rows) return;
    uint nsb = a.cols >> 8;
    const uint64_t row_bytes = (uint64_t)nsb * 144u;
    const device float4* x4 = (const device float4*)a.x_ptr;
    device float* y = (device float*)a.y_ptr;

    uint sub_pair = lane >> 3;
    uint hi_half = (lane >> 2) & 1u;
    uint byte_off = (lane & 3u) * 8u;
    uint sc_idx = 2u * sub_pair + hi_half;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device uint8_t* w_base = (const device uint8_t*)a.w_ptr + (uint64_t)r0 * row_bytes;

    uint sb = 0;
    if (FC_UNROLL == 4u) {
        for (; sb + 3u < nsb; sb += 4u) {
            uint x_idx0 = sb * 64u + lane * 2u;
            float4 xv0_0 = x4[x_idx0], xv1_0 = x4[x_idx0 + 1u];
            float4 xv0_1 = x4[x_idx0 + 64u], xv1_1 = x4[x_idx0 + 65u];
            float4 xv0_2 = x4[x_idx0 + 128u], xv1_2 = x4[x_idx0 + 129u];
            float4 xv0_3 = x4[x_idx0 + 192u], xv1_3 = x4[x_idx0 + 193u];
            float sx0 = dot(xv0_0 + xv1_0, float4(1.0f));
            float sx1 = dot(xv0_1 + xv1_1, float4(1.0f));
            float sx2 = dot(xv0_2 + xv1_2, float4(1.0f));
            float sx3 = dot(xv0_3 + xv1_3, float4(1.0f));
            for (uint rr = 0; rr < FC_ROWS_PER_SG; ++rr) {
                if (r0 + rr < a.rows) {
                    const device uint8_t* b = w_base + (uint64_t)rr * row_bytes + (uint64_t)sb * 144u;
                    acc[rr] += q4k_sb_step_fast(b, sub_pair, hi_half, byte_off, sc_idx, xv0_0, xv1_0, sx0);
                    acc[rr] += q4k_sb_step_fast(b + 144u, sub_pair, hi_half, byte_off, sc_idx, xv0_1, xv1_1, sx1);
                    acc[rr] += q4k_sb_step_fast(b + 288u, sub_pair, hi_half, byte_off, sc_idx, xv0_2, xv1_2, sx2);
                    acc[rr] += q4k_sb_step_fast(b + 432u, sub_pair, hi_half, byte_off, sc_idx, xv0_3, xv1_3, sx3);
                }
            }
        }
    } else if (FC_UNROLL == 2u) {
        for (; sb + 1u < nsb; sb += 2u) {
            uint x_idx0 = sb * 64u + lane * 2u;
            float4 xv0_0 = x4[x_idx0], xv1_0 = x4[x_idx0 + 1u];
            float4 xv0_1 = x4[x_idx0 + 64u], xv1_1 = x4[x_idx0 + 65u];
            float sx0 = dot(xv0_0 + xv1_0, float4(1.0f));
            float sx1 = dot(xv0_1 + xv1_1, float4(1.0f));
            for (uint rr = 0; rr < FC_ROWS_PER_SG; ++rr) {
                if (r0 + rr < a.rows) {
                    const device uint8_t* b = w_base + (uint64_t)rr * row_bytes + (uint64_t)sb * 144u;
                    acc[rr] += q4k_sb_step_fast(b, sub_pair, hi_half, byte_off, sc_idx, xv0_0, xv1_0, sx0);
                    acc[rr] += q4k_sb_step_fast(b + 144u, sub_pair, hi_half, byte_off, sc_idx, xv0_1, xv1_1, sx1);
                }
            }
        }
    }
    for (; sb < nsb; ++sb) {
        uint x_idx = sb * 64u + lane * 2u;
        float4 xv0 = x4[x_idx];
        float4 xv1 = x4[x_idx + 1u];
        float sx = dot(xv0 + xv1, float4(1.0f));
        for (uint rr = 0; rr < FC_ROWS_PER_SG; ++rr) {
            if (r0 + rr < a.rows) {
                const device uint8_t* b = w_base + (uint64_t)rr * row_bytes + (uint64_t)sb * 144u;
                acc[rr] += q4k_sb_step_fast(b, sub_pair, hi_half, byte_off, sc_idx, xv0, xv1, sx);
            }
        }
    }

    for (uint rr = 0; rr < FC_ROWS_PER_SG; ++rr) {
        if (r0 + rr < a.rows) {
            float s = simd_sum(acc[rr]);
            if (lane == 0) y[r0 + rr] = s;
        }
    }
}

// Split-K direct FP32 path: each row is split across 2 or 4 simdgroups (good for 4096x4096 when 1x per-row underfills cores).
// Partial results reduced in threadgroup memory (when all splits in same TG: e.g. 4 simdgroups = 1 row/TG -> 0 extra kernel!).
kernel void gemv_q4_k_f32_split(
    constant GemvQ4KArgs& a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]])
{
    uint rows_per_tg = simds_per_tg / FC_ROWS_PER_SG; // here FC_ROWS_PER_SG = splits_per_row (e.g. 2 or 4)
    uint splits = FC_ROWS_PER_SG;
    uint row = tgid * rows_per_tg + simd_id / splits;
    uint part = simd_id % splits;
    if (row >= a.rows) return;
    uint nsb = a.cols >> 8;
    const uint64_t row_bytes = (uint64_t)nsb * 144u;
    const device float4* x4 = (const device float4*)a.x_ptr;
    device float* y = (device float*)a.y_ptr;

    uint sub_pair = lane >> 3;
    uint hi_half = (lane >> 2) & 1u;
    uint byte_off = (lane & 3u) * 8u;
    uint sc_idx = 2u * sub_pair + hi_half;

    float acc = 0.0f;
    const device uint8_t* w_base = (const device uint8_t*)a.w_ptr + (uint64_t)row * row_bytes;
    for (uint sb = part; sb < nsb; sb += splits) {
        uint x_idx = sb * 64u + lane * 2u;
        float4 xv0 = x4[x_idx];
        float4 xv1 = x4[x_idx + 1u];
        float sx = dot(xv0 + xv1, float4(1.0f));
        acc += q4k_sb_step_fast(w_base + (uint64_t)sb * 144u, sub_pair, hi_half, byte_off, sc_idx, xv0, xv1, sx);
    }
    float psum = simd_sum(acc);
    threadgroup float red[8];
    if (lane == 0) red[simd_id] = psum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0 && lane == 0) {
        float tot = 0.0f;
        for (uint k = 0; k < splits; ++k) tot += red[simd_id + k];
        y[row] = tot;
    }
}

// Coalesced 16B uint4 direct FP32 path: 8 lanes cover one 144B Q4_K superblock (4 superblocks in parallel per 32-lane simdgroup).
// hdr = *(uint4*)b (dm + 12B scales), qs = *(uint4*)(b + 16 + k*16) (0 duplicate qs reads across lanes!).
inline float q4k_coal_step(
    const device uint8_t* b,
    uint k,
    thread const float4 x_lo[4],
    thread const float4 x_hi[4],
    float sx_lo,
    float sx_hi)
{
    uint4 hdr = *((const device uint4*)b);
    uint4 qs  = *((const device uint4*)(b + 16u + k * 16u));

    uint chunk = k >> 1;
    uint s_lo, m_lo, s_hi, m_hi;
    if (chunk < 2u) {
        uint sh = chunk * 16u;
        s_lo = (hdr.y >> sh) & 63u;
        s_hi = (hdr.y >> (sh + 8u)) & 63u;
        m_lo = (hdr.z >> sh) & 63u;
        m_hi = (hdr.z >> (sh + 8u)) & 63u;
    } else {
        uint sh = (chunk - 2u) * 16u;
        uint b_lo = (hdr.w >> sh) & 0xFFu;
        uint b_hi = (hdr.w >> (sh + 8u)) & 0xFFu;
        s_lo = (b_lo & 0xFu) | (((hdr.y >> (sh + 6u)) & 3u) << 4);
        m_lo = (b_lo >> 4)   | (((hdr.z >> (sh + 6u)) & 3u) << 4);
        s_hi = (b_hi & 0xFu) | (((hdr.y >> (sh + 14u)) & 3u) << 4);
        m_hi = (b_hi >> 4)   | (((hdr.z >> (sh + 14u)) & 3u) << 4);
    }
    half2 dm = as_type<half2>(hdr.x);
    float d0 = float(dm.x) * float(s_lo);
    float mn0 = float(dm.y) * float(m_lo);
    float d1 = float(dm.x) * float(s_hi);
    float mn1 = float(dm.y) * float(m_hi);

    float sum_lo = 0.0f;
    float sum_hi = 0.0f;
    for (uint w = 0; w < 4u; ++w) {
        uint v = qs[w];
        float4 f_lo = float4(as_type<uchar4>(v & 0x0F0F0F0Fu));
        float4 f_hi = float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu));
        sum_lo += dot(f_lo, x_lo[w]);
        sum_hi += dot(f_hi, x_hi[w]);
    }
    return fma(d0, sum_lo, -mn0 * sx_lo) + fma(d1, sum_hi, -mn1 * sx_hi);
}

kernel void gemv_q4_k_f32_coal(
    constant GemvQ4KArgs& a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]])
{
    uint r0 = (tgid * simds_per_tg + simd_id) * FC_ROWS_PER_SG;
    if (r0 >= a.rows) return;
    uint nsb = a.cols >> 8;
    const uint64_t row_bytes = (uint64_t)nsb * 144u;
    const device float4* x4 = (const device float4*)a.x_ptr;
    device float* y = (device float*)a.y_ptr;

    uint sg_sb = lane >> 3;
    uint k = lane & 7u;
    uint chunk = k >> 1;
    uint half_c = k & 1u;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const device uint8_t* w_base = (const device uint8_t*)a.w_ptr + (uint64_t)r0 * row_bytes;

    for (uint sb_base = 0; sb_base < nsb; sb_base += 4u) {
        uint sb = sb_base + sg_sb;
        if (sb < nsb) {
            uint x4_base = sb * 64u + chunk * 16u + half_c * 4u;
            float4 x_lo[4] = { x4[x4_base], x4[x4_base + 1u], x4[x4_base + 2u], x4[x4_base + 3u] };
            float4 x_hi[4] = { x4[x4_base + 8u], x4[x4_base + 9u], x4[x4_base + 10u], x4[x4_base + 11u] };
            float sx_lo = dot(x_lo[0] + x_lo[1] + x_lo[2] + x_lo[3], float4(1.0f));
            float sx_hi = dot(x_hi[0] + x_hi[1] + x_hi[2] + x_hi[3], float4(1.0f));
            for (uint rr = 0; rr < FC_ROWS_PER_SG; ++rr) {
                if (r0 + rr < a.rows) {
                    const device uint8_t* b = w_base + (uint64_t)rr * row_bytes + (uint64_t)sb * 144u;
                    acc[rr] += q4k_coal_step(b, k, x_lo, x_hi, sx_lo, sx_hi);
                }
            }
        }
    }
    for (uint rr = 0; rr < FC_ROWS_PER_SG; ++rr) {
        if (r0 + rr < a.rows) {
            float s = simd_sum(acc[rr]);
            if (lane == 0) y[r0 + rr] = s;
        }
    }
}

kernel void gemv_q4_k_f32_coal_split(
    constant GemvQ4KArgs& a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simds_per_tg [[simdgroups_per_threadgroup]])
{
    uint splits = FC_ROWS_PER_SG; // splits_per_row (e.g. 2 or 4)
    uint rows_per_tg = simds_per_tg / splits;
    uint row = tgid * rows_per_tg + simd_id / splits;
    uint part = simd_id % splits;
    if (row >= a.rows) return;
    uint nsb = a.cols >> 8;
    const uint64_t row_bytes = (uint64_t)nsb * 144u;
    const device float4* x4 = (const device float4*)a.x_ptr;
    device float* y = (device float*)a.y_ptr;

    uint sg_sb = lane >> 3;
    uint k = lane & 7u;
    uint chunk = k >> 1;
    uint half_c = k & 1u;

    float acc = 0.0f;
    const device uint8_t* w_base = (const device uint8_t*)a.w_ptr + (uint64_t)row * row_bytes;
    for (uint sb_base = part * 4u; sb_base < nsb; sb_base += splits * 4u) {
        uint sb = sb_base + sg_sb;
        if (sb < nsb) {
            uint x4_base = sb * 64u + chunk * 16u + half_c * 4u;
            float4 x_lo[4] = { x4[x4_base], x4[x4_base + 1u], x4[x4_base + 2u], x4[x4_base + 3u] };
            float4 x_hi[4] = { x4[x4_base + 8u], x4[x4_base + 9u], x4[x4_base + 10u], x4[x4_base + 11u] };
            float sx_lo = dot(x_lo[0] + x_lo[1] + x_lo[2] + x_lo[3], float4(1.0f));
            float sx_hi = dot(x_hi[0] + x_hi[1] + x_hi[2] + x_hi[3], float4(1.0f));
            acc += q4k_coal_step(w_base + (uint64_t)sb * 144u, k, x_lo, x_hi, sx_lo, sx_hi);
        }
    }
    float psum = simd_sum(acc);
    threadgroup float red[8];
    if (lane == 0) red[simd_id] = psum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0 && lane == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < splits; ++s) tot += red[simd_id + s];
        y[row] = tot;
    }
}
"#;

    fn struct_bytes<T: Copy>(v: &T) -> &[u8] {
        unsafe { std::slice::from_raw_parts((v as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
    }

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        let num: f64 = a.iter().zip(b).map(|(&x, &y)| { let d = f64::from(x - y); d * d }).sum();
        let den: f64 = b.iter().map(|&y| { let d = f64::from(y); d * d }).sum();
        (num / den.max(1e-30)).sqrt() as f32
    }

    fn as_seen_q8_32(x: &[f32]) -> Vec<f32> {
        x.chunks(32)
            .flat_map(|b| {
                let mx = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                let id = if mx > 0.0 { 127.0 / mx } else { 0.0 };
                b.iter().map(move |v| (v * id).round_ties_even() * (mx / 127.0))
            })
            .collect()
    }

    fn make_synthetic_q4_k(rows: usize, cols: usize) -> Vec<u8> {
        assert_eq!(cols % 256, 0);
        let nsb = cols / 256;
        let mut out = vec![0u8; rows * nsb * 144];
        for r in 0..rows {
            for sb in 0..nsb {
                let idx = (r * nsb + sb) * 144;
                let seed = ((r * 131 + sb * 17 + 7) % 97) as f32;
                let d = f16::from_f32(0.015 + seed * 0.0003);
                let dmin = f16::from_f32(0.008 + seed * 0.00015);
                out[idx..idx + 2].copy_from_slice(&d.to_le_bytes());
                out[idx + 2..idx + 4].copy_from_slice(&dmin.to_le_bytes());
                for j in 0..12 {
                    out[idx + 4 + j] = (((r * 7 + sb * 13 + j * 29) & 0xFF) as u8) | 0x05;
                }
                for j in 0..128 {
                    out[idx + 16 + j] = ((r * 31 + sb * 53 + j * 19) & 0xFF) as u8;
                }
            }
        }
        out
    }

    fn make_x(cols: usize) -> Vec<f32> {
        (0..cols)
            .map(|i| ((i as f32 * 0.754_877_7).fract() - 0.5) * 2.0)
            .collect()
    }

    fn median_ns(mut v: Vec<u128>) -> u128 {
        v.sort_unstable();
        v[v.len() / 2]
    }

    pub fn run() -> anyhow::Result<()> {
        println!("=== RustingStrata Metal Hardware Probes ===");
        let m = Metal::new(0)?;
        let (name, reg_id, uma, rec_ws, max_buf, max_tg) = m.device_info();
        let tot_ram = total_ram().unwrap_or(0);
        let avail_ram = available_ram().unwrap_or(0);
        let (mem_free, mem_tot) = m.mem_info()?;

        println!("\n[Probe 1] Device & UMA");
        println!("  GPU: {name} (registryID={reg_id:#x}, unifiedMemory={uma})");
        println!("  recommendedMaxWorkingSetSize: {:.2} GiB", rec_ws as f64 / (1u64 << 30) as f64);
        println!("  maxBufferLength: {:.2} GiB, maxThreadgroupMemoryLength: {} B", max_buf as f64 / (1u64 << 30) as f64, max_tg);
        println!("  sys_page_size: {} B, total_ram: {:.2} GiB, available_ram: {:.2} GiB", sys_page_size(), tot_ram as f64 / (1u64 << 30) as f64, avail_ram as f64 / (1u64 << 30) as f64);
        println!("  Backend::mem_info(): free={:.2} GiB, total={:.2} GiB", mem_free as f64 / (1u64 << 30) as f64, mem_tot as f64 / (1u64 << 30) as f64);
        println!("  gemv_input(Q4K)={:?}, weight_storage_type(F16, Matrix)={:?}, weight_storage_type(F16, Norm)={:?}",
            m.gemv_input(GgmlType::Q4K),
            m.weight_storage_type(GgmlType::F16, WeightUse::Matrix),
            m.weight_storage_type(GgmlType::F16, WeightUse::Norm));

        let t_cold_lib = m.compile_library("probe", PROBE_MSL)?;
        let (p_ind, _) = m.get_pipeline("probe", "indirect_add", &[], 64, 0)?;

        // Probe 2: 2-level pointer indirection + ResidencySet + RetiredAllocation
        println!("\n[Probe 2] gpuAddress 2-level indirection + ResidencySet + RetiredAllocation");
        {
            let n = 1024usize;
            let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
            let y: Vec<f32> = (0..n).map(|i| (i as f32) + 1.0).collect();
            let bx = m.alloc(n * 4)?;
            let by = m.alloc(n * 4)?;
            let bout = m.alloc(n * 4)?;
            let btbl = m.alloc(16)?;
            (&m as &dyn Backend).put(&x, &bx, 0)?;
            (&m as &dyn Backend).put(&y, &by, 0)?;
            (&m as &dyn Backend).put(&[bx.addr(), by.addr()], &btbl, 0)?;

            #[repr(C)]
            #[derive(Clone, Copy)]
            struct IndirectArgs { ptr_table: u64, out_ptr: u64, n: u32, _pad: u32 }
            let args = IndirectArgs { ptr_table: btbl.addr(), out_ptr: bout.addr(), n: n as u32, _pad: 0 };
            m.dispatch_compiled(&p_ind, struct_bytes(&args), [n.div_ceil(64), 1, 1], [64, 1, 1], 0)?;
            // Drop input buffers prior to sync to exercise RetiredAllocation deferred reclamation.
            drop(bx);
            drop(by);
            drop(btbl);
            let retired_before_sync = m.retired_buffer_count();
            let got = (&m as &dyn Backend).get::<f32>(&bout, 0, n)?;
            m.sync_freed()?;
            let retired_after_sync = m.retired_buffer_count();
            for i in 0..n {
                let want = x[i] + 2.0 * y[i];
                assert!((got[i] - want).abs() < 1e-6, "indirect_add mismatch at {i}: {} != {want}", got[i]);
            }
            println!("  PASS: 2-level gpuAddress read exact ({n} floats); retired before/after sync: {retired_before_sync} -> {retired_after_sync}");
        }

        // Probe 3: newBufferWithBytesNoCopy (MmapMut anon + read-only file Mmap with trailing partial page)
        println!("\n[Probe 3] newBufferWithBytesNoCopy (anon MmapMut + read-only file Mmap)");
        {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct NoCopyArgs { src_ptr: u64, out_ptr: u64, n_u32: u32, _pad: u32 }
            let (p_nc, _) = m.get_pipeline("probe", "nocopy_checksum", &[], 64, 0)?;

            // (a) Anonymous writable mapping
            let anon_len = 64 * 1024 + 123;
            let mut anon = MmapMut::map_anon(anon_len)?;
            for (i, b) in anon.iter_mut().enumerate() { *b = ((i * 13 + 5) & 0x7F) as u8; }
            let anon_slice: &[u8] = &anon;
            let pinned_anon = m.pin_host(anon_slice)?;
            let anon_gpu = m.host_ptr(anon_slice);
            let mut anon_ok = false;
            if pinned_anon && anon_gpu.is_some() {
                let out = m.alloc(4)?;
                let args = NoCopyArgs { src_ptr: anon_gpu.unwrap(), out_ptr: out.addr(), n_u32: anon_len as u32, _pad: 0 };
                m.dispatch_compiled(&p_nc, struct_bytes(&args), [anon_len.div_ceil(64), 1, 1], [64, 1, 1], 0)?;
                let got = (&m as &dyn Backend).get::<u32>(&out, 0, 1)?[0];
                let want: u32 = anon_slice.iter().map(|&b| u32::from(b)).sum();
                anon_ok = got == want;
                println!("  anon MmapMut ({anon_len} B): pinned={pinned_anon}, gpu_sum={got}, host_sum={want}, match={anon_ok}");
                m.unpin_host(anon_slice);
            } else {
                println!("  anon MmapMut ({anon_len} B): pinned={pinned_anon}, host_ptr={anon_gpu:?} (FAILED)");
            }

            // (b) File read-only mmap with trailing partial page
            let file_len: usize = 128 * 1024 + 512;
            {
                let (_tmp_guard, mut f) = create_exclusive_temp_file("strata_metal_nocopy")?;
                let data: Vec<u8> = (0..file_len).map(|i| ((i * 7 + 3) & 0x7F) as u8).collect();
                f.write_all(&data)?;
                f.sync_all()?;
                let ro_map = unsafe { Mmap::map(&f)? };
                let ro_slice: &[u8] = &ro_map;
                let pinned_ro = m.pin_host(ro_slice)?;
                let ro_gpu = m.host_ptr(ro_slice);
                if pinned_ro && ro_gpu.is_some() {
                    let out = m.alloc(4)?;
                    let args = NoCopyArgs { src_ptr: ro_gpu.unwrap(), out_ptr: out.addr(), n_u32: file_len as u32, _pad: 0 };
                    m.dispatch_compiled(&p_nc, struct_bytes(&args), [file_len.div_ceil(64), 1, 1], [64, 1, 1], 0)?;
                    let got = (&m as &dyn Backend).get::<u32>(&out, 0, 1)?[0];
                    let want: u32 = ro_slice.iter().map(|&b| u32::from(b)).sum();
                    println!("  read-only file Mmap ({file_len} B): pinned={pinned_ro}, gpu_sum={got}, host_sum={want}, match={}", got == want);
                    m.unpin_host(ro_slice);
                } else {
                    println!("  read-only file Mmap ({file_len} B): pinned={pinned_ro}, host_ptr={ro_gpu:?} (fallback required)");
                }
            }
            assert!(anon_ok, "anon MmapMut NoCopy failed");
        }

        // Probe 4: Raw Streaming Read Bandwidth Baseline (512 MiB >> SLC)
        println!("\n[Probe 4] Raw Streaming Read Bandwidth (512 MiB buffer >> SLC)");
        let stream_gbs = {
            let bytes = 512usize << 20;
            let buf = m.alloc(bytes)?;
            let out = m.alloc(4 * 65536)?;
            let (p_st, _) = m.get_pipeline("probe", "stream_read_u4", &[], 256, 0)?;
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct StreamArgs { src_ptr: u64, out_ptr: u64, n_vec4: u32, _pad: u32 }
            let n_vec4 = (bytes / 16) as u32;
            let args = StreamArgs { src_ptr: buf.addr(), out_ptr: out.addr(), n_vec4, _pad: 0 };
            // 16384 threadgroups * 256 threads = 4M threads -> each thread streams 8 uint4s = 128 B
            let grid = [16384usize, 1, 1];
            let threads = [256usize, 1, 1];
            for _ in 0..3 {
                m.dispatch_compiled(&p_st, struct_bytes(&args), grid, threads, 0)?;
                m.sync()?;
            }
            let mut gpu_ns = Vec::new();
            let mut wall_ns = Vec::new();
            for _ in 0..10 {
                let t0 = Instant::now();
                m.dispatch_compiled(&p_st, struct_bytes(&args), grid, threads, 0)?;
                let dt = m.sync_timed()?;
                wall_ns.push(t0.elapsed().as_nanos());
                if let Some(d) = dt {
                    gpu_ns.push(d.as_nanos());
                }
            }
            let med_gpu = median_ns(gpu_ns);
            let med_wall = median_ns(wall_ns);
            let gbs_gpu = bytes as f64 / (med_gpu as f64);
            let gbs_wall = bytes as f64 / (med_wall as f64);
            println!("  512 MiB uint4 streaming read: GPU={:.2} GB/s ({:.3} ms), Wall={:.2} GB/s ({:.3} ms)",
                gbs_gpu, med_gpu as f64 / 1e6, gbs_wall, med_wall as f64 / 1e6);
            gbs_gpu
        };

        // Probe 5: Dispatch & Barrier Latency Baseline
        println!("\n[Probe 5] Dispatch & Barrier Latency Baseline (1,000 dispatches)");
        {
            let out = m.alloc(4)?;
            let (p_noop, _) = m.get_pipeline("probe", "noop_kernel", &[], 32, 0)?;
            let addr = out.addr();
            let args = struct_bytes(&addr);

            // Warmup
            m.dispatch_compiled(&p_noop, args, [1, 1, 1], [32, 1, 1], 0)?;
            m.sync()?;

            // (a) 1 concurrent encoder, 0 barriers (batch)
            let t0 = Instant::now();
            m.batch(&mut || {
                for _ in 0..1000 {
                    m.dispatch_compiled(&p_noop, args, [1, 1, 1], [32, 1, 1], 0)?;
                }
                Ok(())
            })?;
            let gpu_a = m.sync_timed()?.unwrap_or(Duration::ZERO);
            let wall_a = t0.elapsed();

            // (b) 1 concurrent encoder, 1,000 barriers
            let t0 = Instant::now();
            for _ in 0..1000 {
                m.dispatch_compiled(&p_noop, args, [1, 1, 1], [32, 1, 1], 0)?;
            }
            let gpu_b = m.sync_timed()?.unwrap_or(Duration::ZERO);
            let wall_b = t0.elapsed();

            // (c) 100 separate CommandBuffers (kick each, wait final)
            let t0 = Instant::now();
            for _ in 0..100 {
                m.dispatch_compiled(&p_noop, args, [1, 1, 1], [32, 1, 1], 0)?;
                m.kick()?;
            }
            let _ = m.sync_timed()?;
            let wall_c = t0.elapsed();

            println!("  (a) 1000 dispatches (0 barriers, concurrent): GPU={:.3} us/op, Wall={:.3} us/op",
                gpu_a.as_secs_f64() * 1e3, wall_a.as_secs_f64() * 1e3);
            println!("  (b) 1000 dispatches (1000 barriers, concurrent): GPU={:.3} us/op, Wall={:.3} us/op (barrier delta GPU={:.3} us)",
                gpu_b.as_secs_f64() * 1e3, wall_b.as_secs_f64() * 1e3,
                (gpu_b.as_secs_f64() - gpu_a.as_secs_f64()) * 1e3);
            println!("  (c) 100 separate CB commits: Wall={:.3} us/CB", wall_c.as_secs_f64() * 1e4);
        }

        // Probe 6: 10 KiB BM64 & 18.88 KiB HD256 PSO + BinaryArchive Cold vs Warm
        println!("\n[Probe 6] 10 KiB BM64 & 18.88 KiB HD256 PSO + MTLBinaryArchive");
        {
            let out = m.alloc(4)?;
            let addr = out.addr();
            let args = struct_bytes(&addr);
            let t0 = Instant::now();
            let (p64, _) = m.get_pipeline("probe", "pso_bm64_skeleton", &[], 128, 0)?;
            let c64 = t0.elapsed();
            let t1 = Instant::now();
            let (p256, _) = m.get_pipeline("probe", "pso_hd256_skeleton", &[], 128, 0)?;
            let c256 = t1.elapsed();
            m.dispatch_compiled(&p64, args, [1, 1, 1], [128, 1, 1], 0)?;
            m.dispatch_compiled(&p256, args, [1, 1, 1], [128, 1, 1], 0)?;
            m.sync()?;
            m.flush_binary_archive()?;

            m.clear_pipeline_cache();
            let tw0 = Instant::now();
            let t_lib_warm = m.compile_library("probe", PROBE_MSL)?;
            let (p64_w, _) = m.get_pipeline("probe", "pso_bm64_skeleton", &[], 128, 0)?;
            let w64 = tw0.elapsed();
            let tw1 = Instant::now();
            let (p256_w, _) = m.get_pipeline("probe", "pso_hd256_skeleton", &[], 128, 0)?;
            let w256 = tw1.elapsed();

            println!("  probe lib cold compile: {:.2} ms (warm: {:.2} ms), archive={}",
                t_cold_lib.as_secs_f64() * 1e3, t_lib_warm.as_secs_f64() * 1e3, m.archive_path().display());
            println!("  BM64 static_smem={} B (max_threads={}): cold_pso={:.2} ms, warm_with_lib={:.2} ms",
                p64_w.static_smem(), p64_w.max_threads(), c64.as_secs_f64() * 1e3, w64.as_secs_f64() * 1e3);
            println!("  HD256 static_smem={} B (max_threads={}): cold_pso={:.2} ms, warm_with_lib={:.2} ms",
                p256_w.static_smem(), p256_w.max_threads(), c256.as_secs_f64() * 1e3, w256.as_secs_f64() * 1e3);
        }

        // Probe 7: MTLSharedEvent CPU-GPU Round-Trip Latency
        println!("\n[Probe 7] MTLSharedEvent CPU-GPU Round-Trip Latency (100 iters)");
        {
            let mut rtts = Vec::with_capacity(100);
            for i in 0..110 {
                let s_gpu = m.next_event_value();
                let s_cpu = m.next_event_value();
                let t0 = Instant::now();
                m.commit_and_signal_event(s_gpu)?;
                assert!(m.wait_shared_event_cpu(s_gpu, 1000), "shared event timeout");
                m.signal_shared_event_cpu(s_cpu);
                m.encode_wait_event(s_cpu)?;
                m.sync()?;
                if i >= 10 {
                    rtts.push(t0.elapsed().as_nanos());
                }
            }
            rtts.sort_unstable();
            println!("  MTLSharedEvent round-trip: median={:.2} us, p95={:.2} us, min={:.2} us",
                rtts[50] as f64 / 1e3, rtts[95] as f64 / 1e3, rtts[0] as f64 / 1e3);
        }

        // Probe 8: Real Q4_K GEMV Microbenchmark — Q8_32 (xq) vs Direct FP32
        println!("\n[Probe 8] Q4_K GEMV Correctness & Bandwidth (Q8_32 xq vs Direct FP32)");
        let t_q4k_lib = m.compile_library("q4k", Q4K_MSL)?;
        println!("  q4k library compile: {:.2} ms", t_q4k_lib.as_secs_f64() * 1e3);
        let (p_qxq, _) = m.get_pipeline("q4k", "quant_xq_32", &[], 32, 0)?;
        let (p_xq_128, _) = m.get_pipeline("q4k", "gemv_q4_k_xq", &[], 128, 0)?;
        let (p_f32_64_r1, _) = m.get_pipeline("q4k", "gemv_q4_k_f32", &[MetalConst::U32(0, 1), MetalConst::U32(1, 2)], 64, 0)?;
        let (p_f32_128_r1, _) = m.get_pipeline("q4k", "gemv_q4_k_f32", &[MetalConst::U32(0, 1), MetalConst::U32(1, 4)], 128, 0)?;
        let (p_f32_256_r1, _) = m.get_pipeline("q4k", "gemv_q4_k_f32", &[MetalConst::U32(0, 1), MetalConst::U32(1, 4)], 256, 0)?;
        let (p_f32_128_r2, _) = m.get_pipeline("q4k", "gemv_q4_k_f32", &[MetalConst::U32(0, 2), MetalConst::U32(1, 4)], 128, 0)?;
        let (p_f32_128_r4, _) = m.get_pipeline("q4k", "gemv_q4_k_f32", &[MetalConst::U32(0, 4), MetalConst::U32(1, 2)], 128, 0)?;
        let (p_f32_split2, _) = m.get_pipeline("q4k", "gemv_q4_k_f32_split", &[MetalConst::U32(0, 2)], 128, 0)?;
        let (p_f32_split4, _) = m.get_pipeline("q4k", "gemv_q4_k_f32_split", &[MetalConst::U32(0, 4)], 128, 0)?;
        let (p_coal_r1, _) = m.get_pipeline("q4k", "gemv_q4_k_f32_coal", &[MetalConst::U32(0, 1)], 128, 0)?;
        let (p_coal_r2, _) = m.get_pipeline("q4k", "gemv_q4_k_f32_coal", &[MetalConst::U32(0, 2)], 128, 0)?;
        let (p_coal_r4, _) = m.get_pipeline("q4k", "gemv_q4_k_f32_coal", &[MetalConst::U32(0, 4)], 128, 0)?;
        let (p_coal_split2, _) = m.get_pipeline("q4k", "gemv_q4_k_f32_coal_split", &[MetalConst::U32(0, 2)], 128, 0)?;

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct QuantXqArgs { x_ptr: u64, out_ptr: u64, n: u32, _pad: u32 }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct GemvArgs { w_ptr: u64, x_ptr: u64, y_ptr: u64, rows: u32, cols: u32 }

        for &(rows, cols) in &[(4096usize, 4096usize), (14336usize, 4096usize)] {
            let w_bytes = make_synthetic_q4_k(rows, cols);
            let x = make_x(cols);
            let t = Tensor { ty: GgmlType::Q4K, rows, cols, data: &w_bytes, scale: 1.0 };

            let mut want_a = vec![0f32; rows];
            t.matvec(&as_seen_q8_32(&x), &mut want_a);
            let mut want_b = vec![0f32; rows];
            t.matvec(&x, &mut want_b);

            let bw = m.alloc(w_bytes.len())?;
            let bx = m.alloc(cols * 4)?;
            let bxq = m.alloc(cols * 9 / 8)?;
            let by = m.alloc(rows * 4)?;
            m.htod(&w_bytes, &bw, 0)?;
            (&m as &dyn Backend).put(&x, &bx, 0)?;

            // Correctness check Q8_32 xq
            let qargs = QuantXqArgs { x_ptr: bx.addr(), out_ptr: bxq.addr(), n: cols as u32, _pad: 0 };
            let args_a = GemvArgs { w_ptr: bw.addr(), x_ptr: bxq.addr(), y_ptr: by.addr(), rows: rows as u32, cols: cols as u32 };
            m.dispatch_compiled(&p_qxq, struct_bytes(&qargs), [cols / 32, 1, 1], [32, 1, 1], 0)?;
            m.dispatch_compiled(&p_xq_128, struct_bytes(&args_a), [rows.div_ceil(4), 1, 1], [128, 1, 1], 0)?;
            let got_a = (&m as &dyn Backend).get::<f32>(&by, 0, rows)?;
            let err_a = rel_l2(&got_a, &want_a);
            assert!(err_a <= 1e-4, "Q8_32 xq Q4_K rel_l2 {err_a} > 1e-4");

            // Correctness check direct FP32
            let args_b = GemvArgs { w_ptr: bw.addr(), x_ptr: bx.addr(), y_ptr: by.addr(), rows: rows as u32, cols: cols as u32 };
            m.dispatch_compiled(&p_f32_128_r1, struct_bytes(&args_b), [rows.div_ceil(4), 1, 1], [128, 1, 1], 0)?;
            let got_b = (&m as &dyn Backend).get::<f32>(&by, 0, rows)?;
            let err_b = rel_l2(&got_b, &want_b);
            assert!(err_b <= 1e-4, "Direct FP32 Q4_K rel_l2 {err_b} > 1e-4");

            // Timing helper: 8 dispatches per CB to isolate kernel throughput from CB submit, PLUS single-dispatch end-to-end
            let total_bytes = w_bytes.len() + cols * 4 + rows * 4;
            println!("  Shape {rows}x{cols} (W={:.2} MiB): err_xq={err_a:.2e}, err_f32={err_b:.2e}", w_bytes.len() as f64 / 1048576.0);

            // Benchmark Q8_32 xq path (with quant_xq + barrier)
            let mut a_gpu = Vec::new();
            for rep in 0..25 {
                for _ in 0..4 {
                    m.dispatch_compiled(&p_qxq, struct_bytes(&qargs), [cols / 32, 1, 1], [32, 1, 1], 0)?;
                    m.dispatch_compiled(&p_xq_128, struct_bytes(&args_a), [rows.div_ceil(4), 1, 1], [128, 1, 1], 0)?;
                }
                let dt = m.sync_timed()?.unwrap();
                if rep >= 5 { a_gpu.push(dt.as_nanos() / 4); }
            }
            let med_a = median_ns(a_gpu);
            let gbs_a = w_bytes.len() as f64 / med_a as f64;
            println!("    Q8_32 xq (quant_xq + barrier + tg=128 r1): {:.2} us/op, W-eff={:.2} GB/s ({:.1}% of stream)",
                med_a as f64 / 1e3, gbs_a, 100.0 * gbs_a / stream_gbs);

            // Benchmark direct FP32 variants (measured inside batch to isolate kernel bandwidth without artificial barriers)
            // Distinct output buffer per concurrent dispatch so unordered dispatches never alias output writes.
            let hot_by: Vec<Buf> = (0..8).map(|_| m.alloc(rows * 4)).collect::<anyhow::Result<_>>()?;
            for &(label, pipe, grid_x, tpg) in &[
                ("FP32 (tg=64  r1 u2)", &p_f32_64_r1, rows.div_ceil(2), 64usize),
                ("FP32 (tg=128 r1 u4)", &p_f32_128_r1, rows.div_ceil(4), 128),
                ("FP32 (tg=256 r1 u4)", &p_f32_256_r1, rows.div_ceil(8), 256),
                ("FP32 (tg=128 r2 u4)", &p_f32_128_r2, rows.div_ceil(8), 128),
                ("FP32 (tg=128 r4 u2)", &p_f32_128_r4, rows.div_ceil(16), 128),
                ("FP32 (split2 tg=128)", &p_f32_split2, rows.div_ceil(2), 128),
                ("FP32 (split4 tg=128)", &p_f32_split4, rows, 128),
                ("FP32 coal (r1 tg=128)", &p_coal_r1, rows.div_ceil(4), 128),
                ("FP32 coal (r2 tg=128)", &p_coal_r2, rows.div_ceil(8), 128),
                ("FP32 coal (r4 tg=128)", &p_coal_r4, rows.div_ceil(16), 128),
                ("FP32 coal (split2)",    &p_coal_split2, rows.div_ceil(2), 128),
            ] {
                let grid = [grid_x, 1, 1];
                m.dispatch_compiled(pipe, struct_bytes(&args_b), grid, [tpg, 1, 1], 0)?;
                let got_v = (&m as &dyn Backend).get::<f32>(&by, 0, rows)?;
                let err_v = rel_l2(&got_v, &want_b);
                assert!(err_v <= 1e-4, "{label} rel_l2 {err_v} > 1e-4");
                let mut b_gpu = Vec::new();
                for rep in 0..25 {
                    m.batch(&mut || {
                        for y_buf in &hot_by {
                            let args_i = GemvArgs { y_ptr: y_buf.addr(), ..args_b };
                            m.dispatch_compiled(pipe, struct_bytes(&args_i), grid, [tpg, 1, 1], 0)?;
                        }
                        Ok(())
                    })?;
                    let dt = m.sync_timed()?.unwrap();
                    if rep >= 5 { b_gpu.push(dt.as_nanos() / hot_by.len() as u128); }
                }
                let med_b = median_ns(b_gpu);
                let gbs_b = w_bytes.len() as f64 / med_b as f64;
                let tot_gbs_b = total_bytes as f64 / med_b as f64;
                println!("    [Hot-SLC batch]  {label}: {:.2} us/op, W-eff={:.2} GB/s ({:.1}% of stream), total={:.2} GB/s",
                    med_b as f64 / 1e3, gbs_b, 100.0 * gbs_b / stream_gbs, tot_gbs_b);
            }
            drop(hot_by);

            // Cold-DRAM Ring (>= 80 MiB across distinct buffers so every op misses ~24 MiB SLC)
            let ring_slots = (80usize << 20).div_ceil(w_bytes.len()).max(3);
            let ring_mib = (ring_slots * w_bytes.len()) as f64 / 1048576.0;
            println!("  Cold-DRAM Ring ({ring_slots} slots x {:.2} MiB = {ring_mib:.2} MiB >> SLC):",
                w_bytes.len() as f64 / 1048576.0);
            let mut ring_bw = Vec::with_capacity(ring_slots);
            let mut ring_by = Vec::with_capacity(ring_slots);
            for _ in 0..ring_slots {
                let bw_i = m.alloc(w_bytes.len())?;
                m.htod(&w_bytes, &bw_i, 0)?;
                ring_bw.push(bw_i);
                ring_by.push(m.alloc(rows * 4)?);
            }
            m.sync()?;

            // Q8_32 xq on Cold-DRAM Ring (with quant_xq + barrier per op)
            let mut ring_idx = 0usize;
            let mut cold_a_ns = Vec::new();
            let ring_ops = ring_slots.max(4);
            for rep in 0..16 {
                for _ in 0..ring_ops {
                    let s = ring_idx % ring_slots;
                    ring_idx += 1;
                    let a_s = GemvArgs { w_ptr: ring_bw[s].addr(), x_ptr: bxq.addr(), y_ptr: ring_by[s].addr(), rows: rows as u32, cols: cols as u32 };
                    m.dispatch_compiled(&p_qxq, struct_bytes(&qargs), [cols / 32, 1, 1], [32, 1, 1], 0)?;
                    m.dispatch_compiled(&p_xq_128, struct_bytes(&a_s), [rows.div_ceil(4), 1, 1], [128, 1, 1], 0)?;
                }
                let dt = m.sync_timed()?.unwrap();
                if rep >= 4 { cold_a_ns.push(dt.as_nanos() / ring_ops as u128); }
            }
            let med_ca = median_ns(cold_a_ns);
            let gbs_ca = w_bytes.len() as f64 / med_ca as f64;
            println!("    [Cold-DRAM bar]  Q8_32 xq (quant_xq + barrier + tg=128 r1): {:.2} us/op, W-eff={:.2} GB/s ({:.1}% of stream)",
                med_ca as f64 / 1e3, gbs_ca, 100.0 * gbs_ca / stream_gbs);

            // Top direct-FP32 candidates on Cold-DRAM Ring (both barrier-separated single-op realism AND concurrent batch throughput)
            for &(label, pipe, grid_x, tpg) in &[
                ("FP32 (tg=128 r4 u2)", &p_f32_128_r4, rows.div_ceil(16), 128usize),
                ("FP32 (split2 tg=128)", &p_f32_split2, rows.div_ceil(2), 128),
                ("FP32 coal (r1 tg=128)", &p_coal_r1, rows.div_ceil(4), 128),
                ("FP32 coal (r2 tg=128)", &p_coal_r2, rows.div_ceil(8), 128),
                ("FP32 coal (r4 tg=128)", &p_coal_r4, rows.div_ceil(16), 128),
                ("FP32 coal (split2)",    &p_coal_split2, rows.div_ceil(2), 128),
            ] {
                let grid = [grid_x, 1, 1];
                let mut cold_bar_ns = Vec::new();
                for rep in 0..16 {
                    for _ in 0..ring_ops {
                        let s = ring_idx % ring_slots;
                        ring_idx += 1;
                        let b_s = GemvArgs { w_ptr: ring_bw[s].addr(), x_ptr: bx.addr(), y_ptr: ring_by[s].addr(), rows: rows as u32, cols: cols as u32 };
                        m.dispatch_compiled(pipe, struct_bytes(&b_s), grid, [tpg, 1, 1], 0)?;
                    }
                    let dt = m.sync_timed()?.unwrap();
                    if rep >= 4 { cold_bar_ns.push(dt.as_nanos() / ring_ops as u128); }
                }
                // Cap each unordered batch to `ring_slots` so every concurrent dispatch reads a distinct
                // Cold-DRAM weight slot and writes a distinct output slot (no write-write hazard).
                let bat_ops = ring_slots;
                let mut cold_bat_ns = Vec::new();
                for rep in 0..16 {
                    m.batch(&mut || {
                        for _ in 0..bat_ops {
                            let s = ring_idx % ring_slots;
                            ring_idx += 1;
                            let b_s = GemvArgs { w_ptr: ring_bw[s].addr(), x_ptr: bx.addr(), y_ptr: ring_by[s].addr(), rows: rows as u32, cols: cols as u32 };
                            m.dispatch_compiled(pipe, struct_bytes(&b_s), grid, [tpg, 1, 1], 0)?;
                        }
                        Ok(())
                    })?;
                    let dt = m.sync_timed()?.unwrap();
                    if rep >= 4 { cold_bat_ns.push(dt.as_nanos() / bat_ops as u128); }
                }
                let med_bar = median_ns(cold_bar_ns);
                let med_bat = median_ns(cold_bat_ns);
                let gbs_bar = w_bytes.len() as f64 / med_bar as f64;
                let gbs_bat = w_bytes.len() as f64 / med_bat as f64;
                println!("    [Cold-DRAM]      {label}: barrier={:.2} us ({:.2} GB/s, {:.1}%), batch={:.2} us ({:.2} GB/s, {:.1}%)",
                    med_bar as f64 / 1e3, gbs_bar, 100.0 * gbs_bar / stream_gbs,
                    med_bat as f64 / 1e3, gbs_bat, 100.0 * gbs_bat / stream_gbs);
            }
            drop(ring_bw);
            drop(ring_by);
            let _ = m.sync_freed();
        }

        println!("\n=== Metal Probes Complete ===");
        Ok(())
    }
}
