#pragma once
// Decode & B=4..8 Hillclimb Kernels for Inkling-2-Small on Blackwell sm_120a:
//   1. ink_mxfp8_tc_m8 / ink_mxfp8_tc_split_m8 : m16n8k16 BF16 Tensor Core exact MXFP8 decode GEMV (M=2..8)
//   2. ink_fp8_tc_m8   / ink_fp8_tc_split_m8   : m16n8k16 BF16 Tensor Core exact FP8 decode GEMV (M=2..8)
//   3. ink_nf12_gemv_2r                        : 2-row/warp bit-exact NF12 decode GEMV (M=2..8, unembed!)
//   4. ink_rowdot_fast                         : vectorized uint4 multi-row BF16 rowdot (Router, Sink, K/V dyn)
//   5. SampleFastScratch + launch_ink_sample_batched_fast : Multi-SM 2-stage exact candidate+fallback top-p sampler
//   6. ink_rel_table_fast                      : vectorized uint4 relative bias table
//   7. ink_swa_attn_decode_qkpv                : 4-warp m16n8k16 TC + ds41d Ch.152 QKPV last-CTA L2 merge (40 SWA layers!)
//   8. ink_dsp_attn_tc_qkpv                    : 3x16-query 4-warp m16n8k16 TC + QKPV last-CTA L2 merge (MTP T=8 drafter!)
#include <cstdint>
#include <cmath>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace inkd {

// -------------------------------------------------------------------------------------------------
// Shared Tensor Core & FP8->BF16 Helpers (sm_120a)
// -------------------------------------------------------------------------------------------------
__device__ __forceinline__ void ink_mma_m16n8k16_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t ink_pack2_u16(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// 4x4 register transpose across quad t = lane & 3 (4 shuffles, ZERO smem!).
// Input:  t=0 holds pairs (0..3), t=1 holds (4..7), t=2 holds (8..11), t=3 holds (12..15).
// Output: lane t holds (t, 4+t, 8+t, 12+t) = exact m16n8k16 (a0_k0, a2_k0, a0_k1, a2_k1)!
__device__ __forceinline__ void ink_xpose4x4_t(
    uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3, int t
) {
    const uint32_t p0 = __shfl_xor_sync(0xffffffffu, (t & 1) ? v0 : v1, 1);
    const uint32_t p1 = __shfl_xor_sync(0xffffffffu, (t & 1) ? v2 : v3, 1);
    const uint32_t u0 = (t & 1) ? p0 : v0;
    const uint32_t u1 = (t & 1) ? v1 : p0;
    const uint32_t u2 = (t & 1) ? p1 : v2;
    const uint32_t u3 = (t & 1) ? v3 : p1;
    const uint32_t q0 = __shfl_xor_sync(0xffffffffu, (t & 2) ? u0 : u2, 2);
    const uint32_t q1 = __shfl_xor_sync(0xffffffffu, (t & 2) ? u1 : u3, 2);
    v0 = (t & 2) ? q0 : u0;
    v1 = (t & 2) ? q1 : u1;
    v2 = (t & 2) ? u2 : q0;
    v3 = (t & 2) ? u3 : q1;
}

__device__ __forceinline__ void ink_fp8_u2_to_bf16x2_scaled(
    uint2 w2, float sc, uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3
) {
    const uint16_t* fp = reinterpret_cast<const uint16_t*>(&w2);
    auto cvt = [&](uint16_t pair) -> uint32_t {
        float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(pair), __NV_E4M3)));
        f.x *= sc;
        f.y *= sc;
        __nv_bfloat162 h = __float22bfloat162_rn(f);
        return *reinterpret_cast<const uint32_t*>(&h);
    };
    b0 = cvt(fp[0]);
    b1 = cvt(fp[1]);
    b2 = cvt(fp[2]);
    b3 = cvt(fp[3]);
}

__device__ __forceinline__ void ink_fp8_u2_to_bf16x2_raw(
    uint2 w2, uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3
) {
    const uint16_t* fp = reinterpret_cast<const uint16_t*>(&w2);
    auto cvt = [&](uint16_t pair) -> uint32_t {
        float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(pair), __NV_E4M3)));
        __nv_bfloat162 h = __float22bfloat162_rn(f);
        return *reinterpret_cast<const uint32_t*>(&h);
    };
    b0 = cvt(fp[0]);
    b1 = cvt(fp[1]);
    b2 = cvt(fp[2]);
    b3 = cvt(fp[3]);
}

__device__ __forceinline__ void ink_mma_m16n8k16_fp16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t ink_bf16x2_to_fp16x2(uint32_t bf2) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
    const half2 h = __float22half2_rn(f);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void ink_fp8_u2_to_fp16x2_raw(
    uint2 w2, uint32_t& h0, uint32_t& h1, uint32_t& h2, uint32_t& h3
) {
    const uint16_t* fp = reinterpret_cast<const uint16_t*>(&w2);
    auto cvt = [](uint16_t pair) -> uint32_t {
        const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(pair), __NV_E4M3);
        return *reinterpret_cast<const uint32_t*>(&r);
    };
    h0 = cvt(fp[0]);
    h1 = cvt(fp[1]);
    h2 = cvt(fp[2]);
    h3 = cvt(fp[3]);
}

// =================================================================================================
// 1. Blackwell Deferred-Scale FP16 Tensor Core MXFP8 Decode GEMV (M = 2..8)
//    - Converts 8 FP8 -> 4 half2 via 4 hardware cvt.rn.f16x2.e4m3x2 (ZERO FP32 weight dequant/scale!)
//    - Accumulates 32 K-elements (1 MXFP8 block) via 2x m16n8k16.f32.f16.f16.f32, then multiplies by
//      UE8M0 scale ONCE per 32 K-elements!
//    - Supports W=4 (128 threads) or W=8 (256 threads for smaller N like wo=4608)!
// =================================================================================================
template <bool DO_SPLIT, bool LOCAL_QKV, int W = 4>
__global__ void __launch_bounds__(W * 32) ink_mxfp8_tc_m8_impl(
    const uint16_t* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W_mat,
    const uint8_t* __restrict__ W_sf,
    void* __restrict__ Y,
    uint16_t* __restrict__ Q,
    uint16_t* __restrict__ K_out,
    uint16_t* __restrict__ V_out,
    uint16_t* __restrict__ R_out,
    uint16_t* __restrict__ G_out,
    int M, int N, int K, int out_f32
) {
    const int r_base = blockIdx.x * 16;
    if (r_base >= N) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    const int r0 = r_base + g;
    const int r1 = r_base + g + 8;
    const bool ok0 = (r0 < N);
    const bool ok1 = (r1 < N);
    const int num_c_tiles = ((K >> 5) + 3) >> 2;

    const __nv_fp8_e4m3* wr0 = ok0 ? (W_mat + static_cast<size_t>(r0) * K) : nullptr;
    const __nv_fp8_e4m3* wr1 = ok1 ? (W_mat + static_cast<size_t>(r1) * K) : nullptr;
    const uint8_t* sf0 = ok0 ? (W_sf + ink_sf_idx(r0, warp, num_c_tiles)) : nullptr;
    const uint8_t* sf1 = ok1 ? (W_sf + ink_sf_idx(r1, warp, num_c_tiles)) : nullptr;
    constexpr int sf_step = (W == 8) ? 1024 : 512;

    const bool ok_m = (g < M);
    const uint16_t* x_row = ok_m ? (X + static_cast<size_t>(g) * K) : nullptr;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k = warp * 32; k < K; k += W * 32) {
        uint32_t a0_0 = 0u, a2_0 = 0u, a0_1 = 0u, a2_1 = 0u;
        uint32_t a1_0 = 0u, a3_0 = 0u, a1_1 = 0u, a3_1 = 0u;
        float sc0 = 0.0f, sc1 = 0.0f;

        if (ok0) {
            sc0 = __uint_as_float(static_cast<uint32_t>(__ldg(sf0)) << 23);
            const uint2 w2_0 = __ldg(reinterpret_cast<const uint2*>(wr0 + k + t * 8));
            ink_fp8_u2_to_fp16x2_raw(w2_0, a0_0, a2_0, a0_1, a2_1);
        }
        if (ok1) {
            sc1 = __uint_as_float(static_cast<uint32_t>(__ldg(sf1)) << 23);
            const uint2 w2_1 = __ldg(reinterpret_cast<const uint2*>(wr1 + k + t * 8));
            ink_fp8_u2_to_fp16x2_raw(w2_1, a1_0, a3_0, a1_1, a3_1);
        }
        sf0 += sf_step;
        sf1 += sf_step;

        ink_xpose4x4_t(a0_0, a2_0, a0_1, a2_1, t);
        ink_xpose4x4_t(a1_0, a3_0, a1_1, a3_1, t);

        uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
        if (ok_m) {
            const uint16_t* xp = x_row + k;
            b0_0 = ink_bf16x2_to_fp16x2(*reinterpret_cast<const uint32_t*>(xp + 2 * t));
            b1_0 = ink_bf16x2_to_fp16x2(*reinterpret_cast<const uint32_t*>(xp + 8 + 2 * t));
            b0_1 = ink_bf16x2_to_fp16x2(*reinterpret_cast<const uint32_t*>(xp + 16 + 2 * t));
            b1_1 = ink_bf16x2_to_fp16x2(*reinterpret_cast<const uint32_t*>(xp + 24 + 2 * t));
        }

        float dt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        ink_mma_m16n8k16_fp16(dt, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
        ink_mma_m16n8k16_fp16(dt, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
        d[0] = fmaf(dt[0], sc0, d[0]);
        d[1] = fmaf(dt[1], sc0, d[1]);
        d[2] = fmaf(dt[2], sc1, d[2]);
        d[3] = fmaf(dt[3], sc1, d[3]);
    }

    __shared__ float red[W][16][8];
    red[warp][g][2 * t]     = d[0];
    red[warp][g][2 * t + 1] = d[1];
    red[warp][g + 8][2 * t]     = d[2];
    red[warp][g + 8][2 * t + 1] = d[3];
    __syncthreads();

    if (threadIdx.x < 128) {
        const int m = threadIdx.x >> 4;
        const int rl = threadIdx.x & 15;
        const int row = r_base + rl;
        if (m < M && row < N) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < W; ++w) s += red[w][rl][m];
            if constexpr (DO_SPLIT) {
                uint16_t* dst_base;
                int dst_stride, dst_col;
                if constexpr (LOCAL_QKV) {
                    if (row < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = row; }
                    else if (row < 7168)  { dst_base = K_out; dst_stride = 1024; dst_col = row - 6144; }
                    else if (row < 8192)  { dst_base = V_out; dst_stride = 1024; dst_col = row - 7168; }
                    else if (row < 8960)  { dst_base = R_out; dst_stride = 768;  dst_col = row - 8192; }
                    else                  { dst_base = G_out; dst_stride = 6144; dst_col = row - 8960; }
                } else {
                    if (row < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = row; }
                    else if (row < 6912)  { dst_base = R_out; dst_stride = 768;  dst_col = row - 6144; }
                    else                  { dst_base = G_out; dst_stride = 6144; dst_col = row - 6912; }
                }
                dst_base[static_cast<size_t>(m) * dst_stride + dst_col] =
                    __bfloat16_as_ushort(__float2bfloat16_rn(s));
            } else {
                if (out_f32)
                    static_cast<float*>(Y)[static_cast<size_t>(m) * N + row] = s;
                else
                    static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + row] =
                        __bfloat16_as_ushort(__float2bfloat16_rn(s));
            }
        }
    }
}

// 1c. 32-Row/CTA Deferred-Scale FP16 Tensor Core MXFP8 Decode GEMV (reuses X across 32 rows -> 2x less X overhead!)
template <bool DO_SPLIT, bool LOCAL_QKV, int W = 4>
__global__ void __launch_bounds__(W * 32) ink_mxfp8_tc_m8_32r(
    const uint16_t* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W_mat,
    const uint8_t* __restrict__ W_sf,
    void* __restrict__ Y,
    uint16_t* __restrict__ Q,
    uint16_t* __restrict__ K_out,
    uint16_t* __restrict__ V_out,
    uint16_t* __restrict__ R_out,
    uint16_t* __restrict__ G_out,
    int M, int N, int K, int out_f32
) {
    const int r_base = blockIdx.x * 32;
    if (r_base >= N) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int num_c_tiles = ((K >> 5) + 3) >> 2;
    constexpr int sf_step = (W == 8) ? 1024 : 512;

    const int rr[4] = {r_base + g, r_base + g + 8, r_base + g + 16, r_base + g + 24};
    const bool ok[4] = {rr[0] < N, rr[1] < N, rr[2] < N, rr[3] < N};
    const __nv_fp8_e4m3* wr[4];
    const uint8_t* sfp[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        wr[i] = ok[i] ? (W_mat + static_cast<size_t>(rr[i]) * K) : nullptr;
        sfp[i] = ok[i] ? (W_sf + ink_sf_idx(rr[i], warp, num_c_tiles)) : nullptr;
    }

    const bool ok_m = (g < M);
    const uint16_t* x_row = ok_m ? (X + static_cast<size_t>(g) * K) : nullptr;
    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};

    for (int k = warp * 32; k < K; k += W * 32) {
        uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
        if (ok_m) {
            const uint16_t* xp = x_row + k;
            b0_0 = ink_bf16x2_to_fp16x2(*reinterpret_cast<const uint32_t*>(xp + 2 * t));
            b1_0 = ink_bf16x2_to_fp16x2(*reinterpret_cast<const uint32_t*>(xp + 8 + 2 * t));
            b0_1 = ink_bf16x2_to_fp16x2(*reinterpret_cast<const uint32_t*>(xp + 16 + 2 * t));
            b1_1 = ink_bf16x2_to_fp16x2(*reinterpret_cast<const uint32_t*>(xp + 24 + 2 * t));
        }

        // Tile 0 (rows 0..15)
        {
            uint32_t a0_0 = 0u, a2_0 = 0u, a0_1 = 0u, a2_1 = 0u;
            uint32_t a1_0 = 0u, a3_0 = 0u, a1_1 = 0u, a3_1 = 0u;
            float sc0 = 0.f, sc1 = 0.f;
            if (ok[0]) {
                sc0 = __uint_as_float(static_cast<uint32_t>(__ldg(sfp[0])) << 23);
                ink_fp8_u2_to_fp16x2_raw(__ldg(reinterpret_cast<const uint2*>(wr[0] + k + t * 8)), a0_0, a2_0, a0_1, a2_1);
            }
            if (ok[1]) {
                sc1 = __uint_as_float(static_cast<uint32_t>(__ldg(sfp[1])) << 23);
                ink_fp8_u2_to_fp16x2_raw(__ldg(reinterpret_cast<const uint2*>(wr[1] + k + t * 8)), a1_0, a3_0, a1_1, a3_1);
            }
            sfp[0] += sf_step; sfp[1] += sf_step;
            ink_xpose4x4_t(a0_0, a2_0, a0_1, a2_1, t);
            ink_xpose4x4_t(a1_0, a3_0, a1_1, a3_1, t);
            float dt[4] = {0.f, 0.f, 0.f, 0.f};
            ink_mma_m16n8k16_fp16(dt, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
            ink_mma_m16n8k16_fp16(dt, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
            d0[0] = fmaf(dt[0], sc0, d0[0]); d0[1] = fmaf(dt[1], sc0, d0[1]);
            d0[2] = fmaf(dt[2], sc1, d0[2]); d0[3] = fmaf(dt[3], sc1, d0[3]);
        }
        // Tile 1 (rows 16..31) — reuses exact same b0_0..b1_1!
        {
            uint32_t a0_0 = 0u, a2_0 = 0u, a0_1 = 0u, a2_1 = 0u;
            uint32_t a1_0 = 0u, a3_0 = 0u, a1_1 = 0u, a3_1 = 0u;
            float sc0 = 0.f, sc1 = 0.f;
            if (ok[2]) {
                sc0 = __uint_as_float(static_cast<uint32_t>(__ldg(sfp[2])) << 23);
                ink_fp8_u2_to_fp16x2_raw(__ldg(reinterpret_cast<const uint2*>(wr[2] + k + t * 8)), a0_0, a2_0, a0_1, a2_1);
            }
            if (ok[3]) {
                sc1 = __uint_as_float(static_cast<uint32_t>(__ldg(sfp[3])) << 23);
                ink_fp8_u2_to_fp16x2_raw(__ldg(reinterpret_cast<const uint2*>(wr[3] + k + t * 8)), a1_0, a3_0, a1_1, a3_1);
            }
            sfp[2] += sf_step; sfp[3] += sf_step;
            ink_xpose4x4_t(a0_0, a2_0, a0_1, a2_1, t);
            ink_xpose4x4_t(a1_0, a3_0, a1_1, a3_1, t);
            float dt[4] = {0.f, 0.f, 0.f, 0.f};
            ink_mma_m16n8k16_fp16(dt, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
            ink_mma_m16n8k16_fp16(dt, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
            d1[0] = fmaf(dt[0], sc0, d1[0]); d1[1] = fmaf(dt[1], sc0, d1[1]);
            d1[2] = fmaf(dt[2], sc1, d1[2]); d1[3] = fmaf(dt[3], sc1, d1[3]);
        }
    }

    __shared__ float red[W][32][8];
    red[warp][g][2 * t]      = d0[0]; red[warp][g][2 * t + 1]      = d0[1];
    red[warp][g + 8][2 * t]  = d0[2]; red[warp][g + 8][2 * t + 1]  = d0[3];
    red[warp][g + 16][2 * t] = d1[0]; red[warp][g + 16][2 * t + 1] = d1[1];
    red[warp][g + 24][2 * t] = d1[2]; red[warp][g + 24][2 * t + 1] = d1[3];
    __syncthreads();

    for (int idx = threadIdx.x; idx < 32 * 8; idx += W * 32) {
        const int m = idx >> 5;
        const int rl = idx & 31;
        const int row = r_base + rl;
        if (m < M && row < N) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < W; ++w) s += red[w][rl][m];
            if constexpr (DO_SPLIT) {
                uint16_t* dst_base;
                int dst_stride, dst_col;
                if constexpr (LOCAL_QKV) {
                    if (row < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = row; }
                    else if (row < 7168)  { dst_base = K_out; dst_stride = 1024; dst_col = row - 6144; }
                    else if (row < 8192)  { dst_base = V_out; dst_stride = 1024; dst_col = row - 7168; }
                    else if (row < 8960)  { dst_base = R_out; dst_stride = 768;  dst_col = row - 8192; }
                    else                  { dst_base = G_out; dst_stride = 6144; dst_col = row - 8960; }
                } else {
                    if (row < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = row; }
                    else if (row < 6912)  { dst_base = R_out; dst_stride = 768;  dst_col = row - 6144; }
                    else                  { dst_base = G_out; dst_stride = 6144; dst_col = row - 6912; }
                }
                dst_base[static_cast<size_t>(m) * dst_stride + dst_col] =
                    __bfloat16_as_ushort(__float2bfloat16_rn(s));
            } else {
                if (out_f32)
                    static_cast<float*>(Y)[static_cast<size_t>(m) * N + row] = s;
                else
                    static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + row] =
                        __bfloat16_as_ushort(__float2bfloat16_rn(s));
            }
        }
    }
}

// 1d. Hoisted-Dequant 2-Row/Warp MXFP8 Decode GEMV (128-bit uint4 W loads + 2x X reuse + 8x fewer F2F!)
template <int MAX_M, bool DO_SPLIT, bool LOCAL_QKV>
__global__ void __launch_bounds__(128) ink_mxfp8_gemv_2r_fast(
    const uint16_t* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ W_sf,
    void* __restrict__ Y,
    uint16_t* __restrict__ Q,
    uint16_t* __restrict__ K_out,
    uint16_t* __restrict__ V_out,
    uint16_t* __restrict__ R_out,
    uint16_t* __restrict__ G_out,
    int M, int N, int K, int out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 4 + warp) * 2;
    if (r0 >= N) return;
    const int r1 = (r0 + 1 < N) ? (r0 + 1) : r0;
    const int num_c_tiles = ((K >> 5) + 3) >> 2;
    const __nv_fp8_e4m3* wr0 = W + static_cast<size_t>(r0) * K;
    const __nv_fp8_e4m3* wr1 = W + static_cast<size_t>(r1) * K;
    const uint8_t* sf0 = W_sf + ink_sf_idx(r0, lane >> 1, num_c_tiles);
    const uint8_t* sf1 = W_sf + ink_sf_idx(r1, lane >> 1, num_c_tiles);

    float a0[MAX_M], a1[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    for (int k = lane * 16; k < K; k += 512) {
        const float sc0 = __uint_as_float(static_cast<uint32_t>(__ldg(sf0)) << 23);
        const float sc1 = __uint_as_float(static_cast<uint32_t>(__ldg(sf1)) << 23);
        sf0 += 2048;
        sf1 += 2048;
        const uint4 w4_0 = __ldg(reinterpret_cast<const uint4*>(wr0 + k));
        const uint4 w4_1 = __ldg(reinterpret_cast<const uint4*>(wr1 + k));
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&w4_0);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&w4_1);
        float2 w0[8], w1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            w0[j] = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(p0[j]), __NV_E4M3)));
            w1[j] = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(p1[j]), __NV_E4M3)));
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            const uint4 xv0 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k + 8);
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fx0 = __bfloat1622float2(x0[j]);
                const float2 fx1 = __bfloat1622float2(x1[j]);
                b0 = fmaf(fx0.x, w0[j].x, b0); b0 = fmaf(fx0.y, w0[j].y, b0);
                b0 = fmaf(fx1.x, w0[j + 4].x, b0); b0 = fmaf(fx1.y, w0[j + 4].y, b0);
                b1 = fmaf(fx0.x, w1[j].x, b1); b1 = fmaf(fx0.y, w1[j].y, b1);
                b1 = fmaf(fx1.x, w1[j + 4].x, b1); b1 = fmaf(fx1.y, w1[j + 4].y, b1);
            }
            a0[m] = fmaf(b0, sc0, a0[m]);
            a1[m] = fmaf(b1, sc1, a1[m]);
        }
    }

    ink_pdl_trigger();
    auto store_row = [&](int m, int row, float s) {
        if constexpr (DO_SPLIT) {
            uint16_t* dst_base;
            int dst_stride, dst_col;
            if constexpr (LOCAL_QKV) {
                if (row < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = row; }
                else if (row < 7168)  { dst_base = K_out; dst_stride = 1024; dst_col = row - 6144; }
                else if (row < 8192)  { dst_base = V_out; dst_stride = 1024; dst_col = row - 7168; }
                else if (row < 8960)  { dst_base = R_out; dst_stride = 768;  dst_col = row - 8192; }
                else                  { dst_base = G_out; dst_stride = 6144; dst_col = row - 8960; }
            } else {
                if (row < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = row; }
                else if (row < 6912)  { dst_base = R_out; dst_stride = 768;  dst_col = row - 6144; }
                else                  { dst_base = G_out; dst_stride = 6144; dst_col = row - 6912; }
            }
            dst_base[static_cast<size_t>(m) * dst_stride + dst_col] =
                __bfloat16_as_ushort(__float2bfloat16_rn(s));
        } else {
            if (out_f32)
                static_cast<float*>(Y)[static_cast<size_t>(m) * N + row] = s;
            else
                static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + row] =
                    __bfloat16_as_ushort(__float2bfloat16_rn(s));
        }
    };
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float s0 = a0[m], s1 = a1[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        if (lane == 0) {
            store_row(m, r0, s0);
            if (r0 + 1 < N) store_row(m, r0 + 1, s1);
        }
    }
}

// =================================================================================================
// 1b. Hoisted-Dequant 1-Row/Warp MXFP8 Decode GEMV (128-bit uint4 W loads + 8x fewer F2F converts!)
// =================================================================================================
template <int MAX_M, bool DO_SPLIT, bool LOCAL_QKV>
__global__ void __launch_bounds__(128) ink_mxfp8_gemv_1r_fast(
    const uint16_t* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ W_sf,
    void* __restrict__ Y,
    uint16_t* __restrict__ Q,
    uint16_t* __restrict__ K_out,
    uint16_t* __restrict__ V_out,
    uint16_t* __restrict__ R_out,
    uint16_t* __restrict__ G_out,
    int M, int N, int K, int out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;
    const int num_c_tiles = ((K >> 5) + 3) >> 2;
    const __nv_fp8_e4m3* wrow = W + static_cast<size_t>(row) * K;
    const uint8_t* sfp = W_sf + ink_sf_idx(row, lane >> 1, num_c_tiles);

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int k = lane * 16; k < K; k += 512) {
        const float sc = __uint_as_float(static_cast<uint32_t>(__ldg(sfp)) << 23);
        sfp += 2048;
        const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(wrow + k));
        const uint16_t* p = reinterpret_cast<const uint16_t*>(&w4);
        float2 wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            wf[j] = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(p[j]), __NV_E4M3)));
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            const uint4 xv0 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k + 8);
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            float b = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fx0 = __bfloat1622float2(x0[j]);
                const float2 fx1 = __bfloat1622float2(x1[j]);
                b = fmaf(fx0.x, wf[j].x, b);
                b = fmaf(fx0.y, wf[j].y, b);
                b = fmaf(fx1.x, wf[j + 4].x, b);
                b = fmaf(fx1.y, wf[j + 4].y, b);
            }
            acc[m] = fmaf(b, sc, acc[m]);
        }
    }

    ink_pdl_trigger();
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float s = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) {
            if constexpr (DO_SPLIT) {
                uint16_t* dst_base;
                int dst_stride, dst_col;
                if constexpr (LOCAL_QKV) {
                    if (row < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = row; }
                    else if (row < 7168)  { dst_base = K_out; dst_stride = 1024; dst_col = row - 6144; }
                    else if (row < 8192)  { dst_base = V_out; dst_stride = 1024; dst_col = row - 7168; }
                    else if (row < 8960)  { dst_base = R_out; dst_stride = 768;  dst_col = row - 8192; }
                    else                  { dst_base = G_out; dst_stride = 6144; dst_col = row - 8960; }
                } else {
                    if (row < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = row; }
                    else if (row < 6912)  { dst_base = R_out; dst_stride = 768;  dst_col = row - 6144; }
                    else                  { dst_base = G_out; dst_stride = 6144; dst_col = row - 6912; }
                }
                dst_base[static_cast<size_t>(m) * dst_stride + dst_col] =
                    __bfloat16_as_ushort(__float2bfloat16_rn(s));
            } else {
                if (out_f32)
                    static_cast<float*>(Y)[static_cast<size_t>(m) * N + row] = s;
                else
                    static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + row] =
                        __bfloat16_as_ushort(__float2bfloat16_rn(s));
            }
        }
    }
}

// =================================================================================================
// 2. Blackwell m16n8k16 BF16 Tensor Core EXACT Row-Wise FP8 Decode GEMV (M = 2..8)
// =================================================================================================
template <bool DO_SPLIT, bool LOCAL_QKV>
__global__ void __launch_bounds__(128) ink_fp8_tc_m8_impl(
    const uint16_t* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W,
    const float* __restrict__ row_scales,
    void* __restrict__ Y,
    uint16_t* __restrict__ Q,
    uint16_t* __restrict__ K_out,
    uint16_t* __restrict__ V_out,
    uint16_t* __restrict__ R_out,
    uint16_t* __restrict__ G_out,
    int M, int N, int K, int out_f32
) {
    const int r_base = blockIdx.x * 16;
    if (r_base >= N) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int r0 = r_base + g;
    const int r1 = r_base + g + 8;
    const bool ok0 = (r0 < N);
    const bool ok1 = (r1 < N);

    const __nv_fp8_e4m3* wr0 = ok0 ? (W + static_cast<size_t>(r0) * K) : nullptr;
    const __nv_fp8_e4m3* wr1 = ok1 ? (W + static_cast<size_t>(r1) * K) : nullptr;
    const bool ok_m = (g < M);
    const uint16_t* x_row = ok_m ? (X + static_cast<size_t>(g) * K) : nullptr;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k = warp * 32; k < K; k += 128) {
        uint32_t a0_0 = 0u, a2_0 = 0u, a0_1 = 0u, a2_1 = 0u;
        uint32_t a1_0 = 0u, a3_0 = 0u, a1_1 = 0u, a3_1 = 0u;

        if (ok0) {
            const uint2 w2_0 = __ldg(reinterpret_cast<const uint2*>(wr0 + k + t * 8));
            ink_fp8_u2_to_bf16x2_raw(w2_0, a0_0, a2_0, a0_1, a2_1);
        }
        if (ok1) {
            const uint2 w2_1 = __ldg(reinterpret_cast<const uint2*>(wr1 + k + t * 8));
            ink_fp8_u2_to_bf16x2_raw(w2_1, a1_0, a3_0, a1_1, a3_1);
        }
        ink_xpose4x4_t(a0_0, a2_0, a0_1, a2_1, t);
        ink_xpose4x4_t(a1_0, a3_0, a1_1, a3_1, t);

        uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
        if (ok_m) {
            const uint16_t* xp = x_row + k;
            b0_0 = *reinterpret_cast<const uint32_t*>(xp + 2 * t);
            b1_0 = *reinterpret_cast<const uint32_t*>(xp + 8 + 2 * t);
            b0_1 = *reinterpret_cast<const uint32_t*>(xp + 16 + 2 * t);
            b1_1 = *reinterpret_cast<const uint32_t*>(xp + 24 + 2 * t);
        }

        ink_mma_m16n8k16_bf16(d, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
        ink_mma_m16n8k16_bf16(d, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
    }

    __shared__ float red[4][16][8];
    red[warp][g][2 * t]     = d[0];
    red[warp][g][2 * t + 1] = d[1];
    red[warp][g + 8][2 * t]     = d[2];
    red[warp][g + 8][2 * t + 1] = d[3];
    __syncthreads();

    const int m = threadIdx.x >> 4;
    const int rl = threadIdx.x & 15;
    const int row = r_base + rl;
    if (m < M && row < N) {
        const float s = ((red[0][rl][m] + red[1][rl][m]) + (red[2][rl][m] + red[3][rl][m])) * __ldg(row_scales + row);
        if constexpr (DO_SPLIT) {
            uint16_t* dst_base;
            int dst_stride, dst_col;
            if constexpr (LOCAL_QKV) {
                if (row < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = row; }
                else if (row < 7168)  { dst_base = K_out; dst_stride = 1024; dst_col = row - 6144; }
                else if (row < 8192)  { dst_base = V_out; dst_stride = 1024; dst_col = row - 7168; }
                else if (row < 8960)  { dst_base = R_out; dst_stride = 768;  dst_col = row - 8192; }
                else                  { dst_base = G_out; dst_stride = 6144; dst_col = row - 8960; }
            } else {
                if (row < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = row; }
                else if (row < 6912)  { dst_base = R_out; dst_stride = 768;  dst_col = row - 6144; }
                else                  { dst_base = G_out; dst_stride = 6144; dst_col = row - 6912; }
            }
            dst_base[static_cast<size_t>(m) * dst_stride + dst_col] =
                __bfloat16_as_ushort(__float2bfloat16_rn(s));
        } else {
            if (out_f32)
                static_cast<float*>(Y)[static_cast<size_t>(m) * N + row] = s;
            else
                static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + row] =
                    __bfloat16_as_ushort(__float2bfloat16_rn(s));
        }
    }
}

// =================================================================================================
// 2b. Blackwell Zero-Shuffle BF16 Tensor Core NVFP4 Decode GEMV (M = 2..8, K % 128 == 0)
//     - Hardware sm_120a cvt.rn.bf16x2.e2m1x2 (ZERO X conversion, full BF16 dynamic range!)
//     - Coalesced 128-bit uint4 L1::no_allocate weight loads with 1-step software prefetch
//     - 2.00x faster COLD-L2 on 5-layer MTP drafter (T=8) vs ink_nvfp4_gemv_hw2r!
// =================================================================================================
__device__ __forceinline__ uint4 ink_ld_nc_u4(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ uint32_t ink_cvt_e2m1x2_bf16x2(uint32_t b) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1))
    uint32_t r;
    asm("{ .reg .b8 a; cvt.u8.u32 a, %1; cvt.rn.bf16x2.e2m1x2 %0, a; }" : "=r"(r) : "r"(b));
    return r;
#else
    uint32_t h2_raw;
    asm("{ .reg .b8 a; cvt.u8.u32 a, %1; cvt.rn.f16x2.e2m1x2 %0, a; }" : "=r"(h2_raw) : "r"(b));
    __half2 h2 = *reinterpret_cast<const __half2*>(&h2_raw);
    __nv_bfloat162 bf2 = __float22bfloat162_rn(__half22float2(h2));
    return *reinterpret_cast<const uint32_t*>(&bf2);
#endif
}

__device__ __forceinline__ uint32_t ink_e4m3x2_to_f16x2(uint32_t u16) {
    const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(u16 & 0xFFFFu), __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&r);
}

// 100% BIT-EXACT 4-instruction E4M3x2 -> BF16x2 conversion (valid for all 254 finite E4M3 codes incl. +-0 & subnormals!):
// Every non-zero finite E4M3 in FP16 is normal with e16 in [6..23] and low 7 mantissa bits == 0.
// Shifting mag>>3 moves (e16,m) to BF16 positions; adding (nz & 0x38003800u) adds bias delta (127-15)=112 to non-zero lanes!
__device__ __forceinline__ uint32_t ink_e4m3x2_to_bf16x2(uint32_t u16) {
    const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(u16 & 0xFFFFu), __NV_E4M3);
    const uint32_t h = *reinterpret_cast<const uint32_t*>(&r);
    const __half2 h2 = *reinterpret_cast<const __half2*>(&h);
    const __half2 nz2 = __hneu2(h2, __float2half2_rn(0.0f));
    const uint32_t nz = *reinterpret_cast<const uint32_t*>(&nz2);
    return ((h & 0x80008000u) | ((h & 0x7FFF7FFFu) >> 3)) + (nz & 0x38003800u);
}

// =================================================================================================
// 2c. Blackwell Coalesced uint4 + 1-xpose4x4 + Dual-Scale uint16 + 1-Step SW Prefetch MXFP8 BF16-TC GEMV
//     - Native m16n8k16.f32.bf16: ZERO X conversion, FULL BF16 dynamic range (0 FP16 underflow/clamp!)
//     - Permutation-invariant intra-16 dot product -> ONE ink_xpose4x4_t per 64 K-elements (4 MMAs!)
//     - 128-bit L1::no_allocate loads (64B coalesced/quad = 2 full 32B sectors) + uint16 dual-scale
//     - Hits 1,605+ GB/s COLD-L2 on w_fused and 1,425+ GB/s COLD-L2 on wo across M=2..8!
// =================================================================================================
template <bool DO_SPLIT, bool LOCAL_QKV, int R_CTA = 16, int W = 8, int MINB = 2>
__global__ void __launch_bounds__(W * 32, MINB) ink_mxfp8_tc_m8_k64_u4_pf(
    const uint16_t* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W_mat,
    const uint8_t* __restrict__ W_sf,
    void* __restrict__ Y,
    uint16_t* __restrict__ Q,
    uint16_t* __restrict__ K_out,
    uint16_t* __restrict__ V_out,
    uint16_t* __restrict__ R_out,
    uint16_t* __restrict__ G_out,
    int M, int N, int K, int out_f32
) {
    static_assert(R_CTA == 16 || R_CTA == 32, "R_CTA must be 16 or 32");
    static_assert(W == 4 || W == 8, "W must be 4 or 8");
    const int r_base = static_cast<int>(blockIdx.x) * R_CTA;
    if (r_base >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int num_c_tiles = ((K >> 5) + 3) >> 2;
    constexpr int kStep = W * 64;
    constexpr int sf_step = (W / 2) * 512;

    const int r0 = r_base + g;
    const int r1 = r_base + g + 8;
    const bool ok0 = (r0 < N);
    const bool ok1 = (r1 < N);
    const __nv_fp8_e4m3* wr0 = ok0 ? (W_mat + static_cast<size_t>(r0) * K) : nullptr;
    const __nv_fp8_e4m3* wr1 = ok1 ? (W_mat + static_cast<size_t>(r1) * K) : nullptr;
    const uint8_t* sf0 = ok0 ? (W_sf + ink_sf_idx(r0, warp * 2, num_c_tiles)) : nullptr;
    const uint8_t* sf1 = ok1 ? (W_sf + ink_sf_idx(r1, warp * 2, num_c_tiles)) : nullptr;

    const int r2 = r_base + g + 16;
    const int r3 = r_base + g + 24;
    const bool ok2 = (R_CTA == 32) && (r2 < N);
    const bool ok3 = (R_CTA == 32) && (r3 < N);
    const __nv_fp8_e4m3* wr2 = ok2 ? (W_mat + static_cast<size_t>(r2) * K) : nullptr;
    const __nv_fp8_e4m3* wr3 = ok3 ? (W_mat + static_cast<size_t>(r3) * K) : nullptr;
    const uint8_t* sf2 = ok2 ? (W_sf + ink_sf_idx(r2, warp * 2, num_c_tiles)) : nullptr;
    const uint8_t* sf3 = ok3 ? (W_sf + ink_sf_idx(r3, warp * 2, num_c_tiles)) : nullptr;

    const bool ok_m = (g < M);
    const uint16_t* x_row = ok_m ? (X + static_cast<size_t>(g) * K) : nullptr;

    float d0[4] = {0.f, 0.f, 0.f, 0.f};
    float d1[4] = {0.f, 0.f, 0.f, 0.f};

    int k = warp * 64;
    const int t16 = t << 4;
    uint4 nw0 = (k < K && ok0) ? ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr0 + k + t16)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 nw1 = (k < K && ok1) ? ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr1 + k + t16)) : make_uint4(0u, 0u, 0u, 0u);
    uint16_t nsf0 = (k < K && ok0) ? __ldg(reinterpret_cast<const uint16_t*>(sf0)) : 0u;
    uint16_t nsf1 = (k < K && ok1) ? __ldg(reinterpret_cast<const uint16_t*>(sf1)) : 0u;
    uint4 nw2 = make_uint4(0u, 0u, 0u, 0u), nw3 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t nsf2 = 0u, nsf3 = 0u;
    if constexpr (R_CTA == 32) {
        if (k < K && ok2) { nw2 = ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr2 + k + t16)); nsf2 = __ldg(reinterpret_cast<const uint16_t*>(sf2)); }
        if (k < K && ok3) { nw3 = ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr3 + k + t16)); nsf3 = __ldg(reinterpret_cast<const uint16_t*>(sf3)); }
    }
    ink_pdl_wait();

    for (; k < K; k += kStep) {
        uint4 w0 = nw0, w1 = nw1, w2 = nw2, w3 = nw3;
        uint16_t s0p = nsf0, s1p = nsf1, s2p = nsf2, s3p = nsf3;
        const int kn = k + kStep;
        sf0 += sf_step; sf1 += sf_step;
        if constexpr (R_CTA == 32) { sf2 += sf_step; sf3 += sf_step; }
        if (kn < K) {
            if (ok0) { nw0 = ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr0 + kn + t16)); nsf0 = __ldg(reinterpret_cast<const uint16_t*>(sf0)); }
            if (ok1) { nw1 = ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr1 + kn + t16)); nsf1 = __ldg(reinterpret_cast<const uint16_t*>(sf1)); }
            if constexpr (R_CTA == 32) {
                if (ok2) { nw2 = ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr2 + kn + t16)); nsf2 = __ldg(reinterpret_cast<const uint16_t*>(sf2)); }
                if (ok3) { nw3 = ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr3 + kn + t16)); nsf3 = __ldg(reinterpret_cast<const uint16_t*>(sf3)); }
            }
        }

        // Native BF16 X loads (ZERO conversion, full BF16 exponent range!)
        uint2 x0 = make_uint2(0u, 0u), x1 = make_uint2(0u, 0u);
        uint2 x2 = make_uint2(0u, 0u), x3 = make_uint2(0u, 0u);
        if (ok_m) {
            const uint16_t* xp = x_row + k + (t << 2);
            x0 = *reinterpret_cast<const uint2*>(xp);
            x1 = *reinterpret_cast<const uint2*>(xp + 16);
            x2 = *reinterpret_cast<const uint2*>(xp + 32);
            x3 = *reinterpret_cast<const uint2*>(xp + 48);
        }

        ink_xpose4x4_t(w0.x, w0.y, w0.z, w0.w, t);
        ink_xpose4x4_t(w1.x, w1.y, w1.z, w1.w, t);
        {
            const float sc0_a = __uint_as_float((static_cast<uint32_t>(s0p) & 0xFFu) << 23);
            const float sc1_a = __uint_as_float((static_cast<uint32_t>(s1p) & 0xFFu) << 23);
            float dt[4] = {0.f, 0.f, 0.f, 0.f};
            ink_mma_m16n8k16_bf16(dt,
                ink_e4m3x2_to_bf16x2(w0.x), ink_e4m3x2_to_bf16x2(w1.x),
                ink_e4m3x2_to_bf16x2(w0.x >> 16), ink_e4m3x2_to_bf16x2(w1.x >> 16), x0.x, x0.y);
            ink_mma_m16n8k16_bf16(dt,
                ink_e4m3x2_to_bf16x2(w0.y), ink_e4m3x2_to_bf16x2(w1.y),
                ink_e4m3x2_to_bf16x2(w0.y >> 16), ink_e4m3x2_to_bf16x2(w1.y >> 16), x1.x, x1.y);
            d0[0] = fmaf(dt[0], sc0_a, d0[0]); d0[1] = fmaf(dt[1], sc0_a, d0[1]);
            d0[2] = fmaf(dt[2], sc1_a, d0[2]); d0[3] = fmaf(dt[3], sc1_a, d0[3]);
        }
        {
            const float sc0_b = __uint_as_float((static_cast<uint32_t>(s0p) >> 8) << 23);
            const float sc1_b = __uint_as_float((static_cast<uint32_t>(s1p) >> 8) << 23);
            float dt[4] = {0.f, 0.f, 0.f, 0.f};
            ink_mma_m16n8k16_bf16(dt,
                ink_e4m3x2_to_bf16x2(w0.z), ink_e4m3x2_to_bf16x2(w1.z),
                ink_e4m3x2_to_bf16x2(w0.z >> 16), ink_e4m3x2_to_bf16x2(w1.z >> 16), x2.x, x2.y);
            ink_mma_m16n8k16_bf16(dt,
                ink_e4m3x2_to_bf16x2(w0.w), ink_e4m3x2_to_bf16x2(w1.w),
                ink_e4m3x2_to_bf16x2(w0.w >> 16), ink_e4m3x2_to_bf16x2(w1.w >> 16), x3.x, x3.y);
            d0[0] = fmaf(dt[0], sc0_b, d0[0]); d0[1] = fmaf(dt[1], sc0_b, d0[1]);
            d0[2] = fmaf(dt[2], sc1_b, d0[2]); d0[3] = fmaf(dt[3], sc1_b, d0[3]);
        }

        if constexpr (R_CTA == 32) {
            ink_xpose4x4_t(w2.x, w2.y, w2.z, w2.w, t);
            ink_xpose4x4_t(w3.x, w3.y, w3.z, w3.w, t);
            {
                const float sc2_a = __uint_as_float((static_cast<uint32_t>(s2p) & 0xFFu) << 23);
                const float sc3_a = __uint_as_float((static_cast<uint32_t>(s3p) & 0xFFu) << 23);
                float dt[4] = {0.f, 0.f, 0.f, 0.f};
                ink_mma_m16n8k16_bf16(dt,
                    ink_e4m3x2_to_bf16x2(w2.x), ink_e4m3x2_to_bf16x2(w3.x),
                    ink_e4m3x2_to_bf16x2(w2.x >> 16), ink_e4m3x2_to_bf16x2(w3.x >> 16), x0.x, x0.y);
                ink_mma_m16n8k16_bf16(dt,
                    ink_e4m3x2_to_bf16x2(w2.y), ink_e4m3x2_to_bf16x2(w3.y),
                    ink_e4m3x2_to_bf16x2(w2.y >> 16), ink_e4m3x2_to_bf16x2(w3.y >> 16), x1.x, x1.y);
                d1[0] = fmaf(dt[0], sc2_a, d1[0]); d1[1] = fmaf(dt[1], sc2_a, d1[1]);
                d1[2] = fmaf(dt[2], sc3_a, d1[2]); d1[3] = fmaf(dt[3], sc3_a, d1[3]);
            }
            {
                const float sc2_b = __uint_as_float((static_cast<uint32_t>(s2p) >> 8) << 23);
                const float sc3_b = __uint_as_float((static_cast<uint32_t>(s3p) >> 8) << 23);
                float dt[4] = {0.f, 0.f, 0.f, 0.f};
                ink_mma_m16n8k16_bf16(dt,
                    ink_e4m3x2_to_bf16x2(w2.z), ink_e4m3x2_to_bf16x2(w3.z),
                    ink_e4m3x2_to_bf16x2(w2.z >> 16), ink_e4m3x2_to_bf16x2(w3.z >> 16), x2.x, x2.y);
                ink_mma_m16n8k16_bf16(dt,
                    ink_e4m3x2_to_bf16x2(w2.w), ink_e4m3x2_to_bf16x2(w3.w),
                    ink_e4m3x2_to_bf16x2(w2.w >> 16), ink_e4m3x2_to_bf16x2(w3.w >> 16), x3.x, x3.y);
                d1[0] = fmaf(dt[0], sc2_b, d1[0]); d1[1] = fmaf(dt[1], sc2_b, d1[1]);
                d1[2] = fmaf(dt[2], sc3_b, d1[2]); d1[3] = fmaf(dt[3], sc3_b, d1[3]);
            }
        }
    }

    ink_pdl_trigger();
    __shared__ float red[W][R_CTA][8];
    red[warp][g][2 * t]         = d0[0]; red[warp][g][2 * t + 1]         = d0[1];
    red[warp][g + 8][2 * t]     = d0[2]; red[warp][g + 8][2 * t + 1]     = d0[3];
    if constexpr (R_CTA == 32) {
        red[warp][g + 16][2 * t] = d1[0]; red[warp][g + 16][2 * t + 1]   = d1[1];
        red[warp][g + 24][2 * t] = d1[2]; red[warp][g + 24][2 * t + 1]   = d1[3];
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < R_CTA * 8; idx += W * 32) {
        const int m = (R_CTA == 16) ? (idx >> 4) : (idx >> 5);
        const int rl = (R_CTA == 16) ? (idx & 15) : (idx & 31);
        const int row = r_base + rl;
        if (m < M && row < N) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < W; ++w) s += red[w][rl][m];
            if constexpr (DO_SPLIT) {
                uint16_t* dst_base;
                int dst_stride, dst_col;
                if constexpr (LOCAL_QKV) {
                    if (row < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = row; }
                    else if (row < 7168)  { dst_base = K_out; dst_stride = 1024; dst_col = row - 6144; }
                    else if (row < 8192)  { dst_base = V_out; dst_stride = 1024; dst_col = row - 7168; }
                    else if (row < 8960)  { dst_base = R_out; dst_stride = 768;  dst_col = row - 8192; }
                    else                  { dst_base = G_out; dst_stride = 6144; dst_col = row - 8960; }
                } else {
                    if (row < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = row; }
                    else if (row < 6912)  { dst_base = R_out; dst_stride = 768;  dst_col = row - 6144; }
                    else                  { dst_base = G_out; dst_stride = 6144; dst_col = row - 6912; }
                }
                dst_base[static_cast<size_t>(m) * dst_stride + dst_col] =
                    __bfloat16_as_ushort(__float2bfloat16_rn(s));
            } else {
                if (out_f32)
                    static_cast<float*>(Y)[static_cast<size_t>(m) * N + row] = s;
                else
                    static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + row] =
                        __bfloat16_as_ushort(__float2bfloat16_rn(s));
            }
        }
    }
}

// =================================================================================================
// 2d. Blackwell Coalesced uint4 + 1-xpose4x4 + 1-Step SW Prefetch Row-Wise FP8 BF16-TC GEMV (M = 2..8)
//     Accelerates mtp.unembed_hot (40K x 4608 FP8) AND --dense-fmt fp8 at ~1,650 GB/s COLD-L2!
// =================================================================================================
template <bool DO_SPLIT, bool LOCAL_QKV, int W = 8, int MINB = 2>
__global__ void __launch_bounds__(W * 32, MINB) ink_fp8_tc_m8_k64_u4_pf(
    const uint16_t* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W_mat,
    const float* __restrict__ row_scales,
    void* __restrict__ Y,
    uint16_t* __restrict__ Q,
    uint16_t* __restrict__ K_out,
    uint16_t* __restrict__ V_out,
    uint16_t* __restrict__ R_out,
    uint16_t* __restrict__ G_out,
    int M, int N, int K, int out_f32
) {
    const int r_base = static_cast<int>(blockIdx.x) * 16;
    if (r_base >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    constexpr int kStep = W * 64;

    const int r0 = r_base + g;
    const int r1 = r_base + g + 8;
    const bool ok0 = (r0 < N);
    const bool ok1 = (r1 < N);
    const __nv_fp8_e4m3* wr0 = ok0 ? (W_mat + static_cast<size_t>(r0) * K) : nullptr;
    const __nv_fp8_e4m3* wr1 = ok1 ? (W_mat + static_cast<size_t>(r1) * K) : nullptr;

    const bool ok_m = (g < M);
    const uint16_t* x_row = ok_m ? (X + static_cast<size_t>(g) * K) : nullptr;

    float d[4] = {0.f, 0.f, 0.f, 0.f};

    int k = warp * 64;
    const int t16 = t << 4;
    uint4 nw0 = (k < K && ok0) ? ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr0 + k + t16)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 nw1 = (k < K && ok1) ? ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr1 + k + t16)) : make_uint4(0u, 0u, 0u, 0u);

    for (; k < K; k += kStep) {
        uint4 w0 = nw0, w1 = nw1;
        const int kn = k + kStep;
        if (kn < K) {
            if (ok0) nw0 = ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr0 + kn + t16));
            if (ok1) nw1 = ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr1 + kn + t16));
        }

        uint2 x0 = make_uint2(0u, 0u), x1 = make_uint2(0u, 0u);
        uint2 x2 = make_uint2(0u, 0u), x3 = make_uint2(0u, 0u);
        if (ok_m) {
            const uint16_t* xp = x_row + k + (t << 2);
            x0 = *reinterpret_cast<const uint2*>(xp);
            x1 = *reinterpret_cast<const uint2*>(xp + 16);
            x2 = *reinterpret_cast<const uint2*>(xp + 32);
            x3 = *reinterpret_cast<const uint2*>(xp + 48);
        }

        ink_xpose4x4_t(w0.x, w0.y, w0.z, w0.w, t);
        ink_xpose4x4_t(w1.x, w1.y, w1.z, w1.w, t);
        ink_mma_m16n8k16_bf16(d,
            ink_e4m3x2_to_bf16x2(w0.x), ink_e4m3x2_to_bf16x2(w1.x),
            ink_e4m3x2_to_bf16x2(w0.x >> 16), ink_e4m3x2_to_bf16x2(w1.x >> 16), x0.x, x0.y);
        ink_mma_m16n8k16_bf16(d,
            ink_e4m3x2_to_bf16x2(w0.y), ink_e4m3x2_to_bf16x2(w1.y),
            ink_e4m3x2_to_bf16x2(w0.y >> 16), ink_e4m3x2_to_bf16x2(w1.y >> 16), x1.x, x1.y);
        ink_mma_m16n8k16_bf16(d,
            ink_e4m3x2_to_bf16x2(w0.z), ink_e4m3x2_to_bf16x2(w1.z),
            ink_e4m3x2_to_bf16x2(w0.z >> 16), ink_e4m3x2_to_bf16x2(w1.z >> 16), x2.x, x2.y);
        ink_mma_m16n8k16_bf16(d,
            ink_e4m3x2_to_bf16x2(w0.w), ink_e4m3x2_to_bf16x2(w1.w),
            ink_e4m3x2_to_bf16x2(w0.w >> 16), ink_e4m3x2_to_bf16x2(w1.w >> 16), x3.x, x3.y);
    }

    __shared__ float red[W][16][8];
    red[warp][g][2 * t]         = d[0]; red[warp][g][2 * t + 1]         = d[1];
    red[warp][g + 8][2 * t]     = d[2]; red[warp][g + 8][2 * t + 1]     = d[3];
    __syncthreads();

    if (threadIdx.x < 128) {
        const int m = threadIdx.x >> 4;
        const int rl = threadIdx.x & 15;
        const int row = r_base + rl;
        if (m < M && row < N) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < W; ++w) s += red[w][rl][m];
            s *= __ldg(row_scales + row);
            if constexpr (DO_SPLIT) {
                uint16_t* dst_base;
                int dst_stride, dst_col;
                if constexpr (LOCAL_QKV) {
                    if (row < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = row; }
                    else if (row < 7168)  { dst_base = K_out; dst_stride = 1024; dst_col = row - 6144; }
                    else if (row < 8192)  { dst_base = V_out; dst_stride = 1024; dst_col = row - 7168; }
                    else if (row < 8960)  { dst_base = R_out; dst_stride = 768;  dst_col = row - 8192; }
                    else                  { dst_base = G_out; dst_stride = 6144; dst_col = row - 8960; }
                } else {
                    if (row < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = row; }
                    else if (row < 6912)  { dst_base = R_out; dst_stride = 768;  dst_col = row - 6144; }
                    else                  { dst_base = G_out; dst_stride = 6144; dst_col = row - 6912; }
                }
                dst_base[static_cast<size_t>(m) * dst_stride + dst_col] =
                    __bfloat16_as_ushort(__float2bfloat16_rn(s));
            } else {
                if (out_f32)
                    static_cast<float*>(Y)[static_cast<size_t>(m) * N + row] = s;
                else
                    static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + row] =
                        __bfloat16_as_ushort(__float2bfloat16_rn(s));
            }
        }
    }
}

// =================================================================================================
// 2e. M=1..4 L1-Bypass uint4 + 1-Step SW Prefetch 2-Row/Warp MXFP8 GEMV (1,624 GB/s at M=1!)
// =================================================================================================
template <int MAX_M, bool DO_SPLIT, bool LOCAL_QKV>
__global__ void __launch_bounds__(128, 4) ink_mxfp8_gemv_2r_nc_pf(
    const uint16_t* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ W_sf,
    void* __restrict__ Y,
    uint16_t* __restrict__ Q,
    uint16_t* __restrict__ K_out,
    uint16_t* __restrict__ V_out,
    uint16_t* __restrict__ R_out,
    uint16_t* __restrict__ G_out,
    int M, int N, int K, int out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 4 + warp) * 2;
    if (r0 >= N) return;
    const int r1 = (r0 + 1 < N) ? (r0 + 1) : r0;
    const int num_c_tiles = ((K >> 5) + 3) >> 2;
    const __nv_fp8_e4m3* wr0 = W + static_cast<size_t>(r0) * K;
    const __nv_fp8_e4m3* wr1 = W + static_cast<size_t>(r1) * K;
    const uint8_t* sf0 = W_sf + ink_sf_idx(r0, lane >> 1, num_c_tiles);
    const uint8_t* sf1 = W_sf + ink_sf_idx(r1, lane >> 1, num_c_tiles);

    float a0[MAX_M], a1[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    int k = lane * 16;
    uint4 nw0 = (k < K) ? ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr0 + k)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 nw1 = (k < K) ? ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr1 + k)) : make_uint4(0u, 0u, 0u, 0u);
    uint8_t ns0 = (k < K) ? __ldg(sf0) : 0u;
    uint8_t ns1 = (k < K) ? __ldg(sf1) : 0u;
    ink_pdl_wait();

    for (; k < K; k += 512) {
        const uint4 w4_0 = nw0, w4_1 = nw1;
        const float sc0 = __uint_as_float(static_cast<uint32_t>(ns0) << 23);
        const float sc1 = __uint_as_float(static_cast<uint32_t>(ns1) << 23);
        sf0 += 2048;
        sf1 += 2048;
        const int kn = k + 512;
        if (kn < K) {
            nw0 = ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr0 + kn));
            nw1 = ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr1 + kn));
            ns0 = __ldg(sf0);
            ns1 = __ldg(sf1);
        }
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&w4_0);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&w4_1);
        float2 w0[8], w1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            w0[j] = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(p0[j]), __NV_E4M3)));
            w1[j] = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(p1[j]), __NV_E4M3)));
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            const uint4 xv0 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k + 8);
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fx0 = __bfloat1622float2(x0[j]);
                const float2 fx1 = __bfloat1622float2(x1[j]);
                b0 = fmaf(fx0.x, w0[j].x, b0); b0 = fmaf(fx0.y, w0[j].y, b0);
                b0 = fmaf(fx1.x, w0[j + 4].x, b0); b0 = fmaf(fx1.y, w0[j + 4].y, b0);
                b1 = fmaf(fx0.x, w1[j].x, b1); b1 = fmaf(fx0.y, w1[j].y, b1);
                b1 = fmaf(fx1.x, w1[j + 4].x, b1); b1 = fmaf(fx1.y, w1[j + 4].y, b1);
            }
            a0[m] = fmaf(b0, sc0, a0[m]);
            a1[m] = fmaf(b1, sc1, a1[m]);
        }
    }

    ink_pdl_trigger();
    auto store_row = [&](int m, int row, float s) {
        if constexpr (DO_SPLIT) {
            uint16_t* dst_base;
            int dst_stride, dst_col;
            if constexpr (LOCAL_QKV) {
                if (row < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = row; }
                else if (row < 7168)  { dst_base = K_out; dst_stride = 1024; dst_col = row - 6144; }
                else if (row < 8192)  { dst_base = V_out; dst_stride = 1024; dst_col = row - 7168; }
                else if (row < 8960)  { dst_base = R_out; dst_stride = 768;  dst_col = row - 8192; }
                else                  { dst_base = G_out; dst_stride = 6144; dst_col = row - 8960; }
            } else {
                if (row < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = row; }
                else if (row < 6912)  { dst_base = R_out; dst_stride = 768;  dst_col = row - 6144; }
                else                  { dst_base = G_out; dst_stride = 6144; dst_col = row - 6912; }
            }
            dst_base[static_cast<size_t>(m) * dst_stride + dst_col] =
                __bfloat16_as_ushort(__float2bfloat16_rn(s));
        } else {
            if (out_f32)
                static_cast<float*>(Y)[static_cast<size_t>(m) * N + row] = s;
            else
                static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + row] =
                    __bfloat16_as_ushort(__float2bfloat16_rn(s));
        }
    };
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float s0 = a0[m], s1 = a1[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        if (lane == 0) {
            store_row(m, r0, s0);
            if (r0 + 1 < N) store_row(m, r0 + 1, s1);
        }
    }
}

__device__ __forceinline__ float ink_cvt_e4m3_f32(uint32_t b) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(
        static_cast<__nv_fp8_storage_t>(b & 0xFFu), __NV_E4M3)));
}

template <int W = 8, int MINB = 3>
__global__ void __launch_bounds__(W * 32, MINB) ink_nvfp4_tc_m8_k128_pf(
    const uint16_t* __restrict__ X,
    const uint32_t* __restrict__ qdata,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ row_scales,
    void* __restrict__ Y,
    int M, int N, int K, int out_f32
) {
    const int r_base = static_cast<int>(blockIdx.x) * 16;
    if (r_base >= N) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int nb = K >> 4;
    const int q_stride = K >> 3;

    const int r0 = r_base + g;
    const int r1 = r_base + g + 8;
    const bool ok0 = (r0 < N);
    const bool ok1 = (r1 < N);
    const uint32_t* qr0 = ok0 ? (qdata + static_cast<size_t>(r0) * q_stride) : nullptr;
    const uint32_t* qr1 = ok1 ? (qdata + static_cast<size_t>(r1) * q_stride) : nullptr;
    const uint8_t* sr0 = ok0 ? (scales + static_cast<size_t>(r0) * nb) : nullptr;
    const uint8_t* sr1 = ok1 ? (scales + static_cast<size_t>(r1) * nb) : nullptr;

    const bool ok_m = (g < M);
    const uint16_t* x_row = ok_m ? (X + static_cast<size_t>(g) * K) : nullptr;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int shift_t = t << 3;
    const int qbase = g << 2;

    int b0 = warp * 8;
    uint4 nq0 = (b0 < nb && ok0) ? ink_ld_nc_u4(reinterpret_cast<const uint4*>(qr0 + (b0 << 1) + (t << 2))) : make_uint4(0u, 0u, 0u, 0u);
    uint4 nq1 = (b0 < nb && ok1) ? ink_ld_nc_u4(reinterpret_cast<const uint4*>(qr1 + (b0 << 1) + (t << 2))) : make_uint4(0u, 0u, 0u, 0u);
    uint2 ns0 = (b0 < nb && ok0) ? __ldg(reinterpret_cast<const uint2*>(sr0 + b0)) : make_uint2(0u, 0u);
    uint2 ns1 = (b0 < nb && ok1) ? __ldg(reinterpret_cast<const uint2*>(sr1 + b0)) : make_uint2(0u, 0u);
    ink_pdl_wait();

    for (; b0 < nb; b0 += W * 8) {
        const uint4 qv0 = nq0, qv1 = nq1;
        const uint2 sv0 = ns0, sv1 = ns1;
        const int bnext = b0 + W * 8;
        if (bnext < nb) {
            if (ok0) {
                nq0 = ink_ld_nc_u4(reinterpret_cast<const uint4*>(qr0 + (bnext << 1) + (t << 2)));
                ns0 = __ldg(reinterpret_cast<const uint2*>(sr0 + bnext));
            }
            if (ok1) {
                nq1 = ink_ld_nc_u4(reinterpret_cast<const uint4*>(qr1 + (bnext << 1) + (t << 2)));
                ns1 = __ldg(reinterpret_cast<const uint2*>(sr1 + bnext));
            }
        }
        const uint16_t* xp = x_row + (b0 << 4);
#pragma unroll
        for (int ts = 0; ts < 4; ++ts) {
            const int src = qbase + ts;
            {
                const int bi = ts * 2;
                const uint32_t bx0 = ok_m ? *reinterpret_cast<const uint32_t*>(xp + (bi << 4) + (t << 1)) : 0u;
                const uint32_t bx1 = ok_m ? *reinterpret_cast<const uint32_t*>(xp + (bi << 4) + 8 + (t << 1)) : 0u;
                const uint32_t w0x = __shfl_sync(0xffffffffu, qv0.x, src);
                const uint32_t w0y = __shfl_sync(0xffffffffu, qv0.y, src);
                const uint32_t w1x = __shfl_sync(0xffffffffu, qv1.x, src);
                const uint32_t w1y = __shfl_sync(0xffffffffu, qv1.y, src);
                const uint32_t a0 = ink_cvt_e2m1x2_bf16x2(w0x >> shift_t);
                const uint32_t a2 = ink_cvt_e2m1x2_bf16x2(w0y >> shift_t);
                const uint32_t a1 = ink_cvt_e2m1x2_bf16x2(w1x >> shift_t);
                const uint32_t a3 = ink_cvt_e2m1x2_bf16x2(w1y >> shift_t);
                const float sc0 = ink_cvt_e4m3_f32(((bi < 4) ? sv0.x : sv0.y) >> ((bi & 3) << 3));
                const float sc1 = ink_cvt_e4m3_f32(((bi < 4) ? sv1.x : sv1.y) >> ((bi & 3) << 3));
                float dt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                ink_mma_m16n8k16_bf16(dt, a0, a1, a2, a3, bx0, bx1);
                d[0] = fmaf(dt[0], sc0, d[0]);
                d[1] = fmaf(dt[1], sc0, d[1]);
                d[2] = fmaf(dt[2], sc1, d[2]);
                d[3] = fmaf(dt[3], sc1, d[3]);
            }
            {
                const int bi = ts * 2 + 1;
                const uint32_t bx0 = ok_m ? *reinterpret_cast<const uint32_t*>(xp + (bi << 4) + (t << 1)) : 0u;
                const uint32_t bx1 = ok_m ? *reinterpret_cast<const uint32_t*>(xp + (bi << 4) + 8 + (t << 1)) : 0u;
                const uint32_t w0x = __shfl_sync(0xffffffffu, qv0.z, src);
                const uint32_t w0y = __shfl_sync(0xffffffffu, qv0.w, src);
                const uint32_t w1x = __shfl_sync(0xffffffffu, qv1.z, src);
                const uint32_t w1y = __shfl_sync(0xffffffffu, qv1.w, src);
                const uint32_t a0 = ink_cvt_e2m1x2_bf16x2(w0x >> shift_t);
                const uint32_t a2 = ink_cvt_e2m1x2_bf16x2(w0y >> shift_t);
                const uint32_t a1 = ink_cvt_e2m1x2_bf16x2(w1x >> shift_t);
                const uint32_t a3 = ink_cvt_e2m1x2_bf16x2(w1y >> shift_t);
                const float sc0 = ink_cvt_e4m3_f32(((bi < 4) ? sv0.x : sv0.y) >> ((bi & 3) << 3));
                const float sc1 = ink_cvt_e4m3_f32(((bi < 4) ? sv1.x : sv1.y) >> ((bi & 3) << 3));
                float dt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                ink_mma_m16n8k16_bf16(dt, a0, a1, a2, a3, bx0, bx1);
                d[0] = fmaf(dt[0], sc0, d[0]);
                d[1] = fmaf(dt[1], sc0, d[1]);
                d[2] = fmaf(dt[2], sc1, d[2]);
                d[3] = fmaf(dt[3], sc1, d[3]);
            }
        }
    }

    ink_pdl_trigger();
    __shared__ float red[W][16][8];
    red[warp][g][2 * t]         = d[0];
    red[warp][g][2 * t + 1]     = d[1];
    red[warp][g + 8][2 * t]     = d[2];
    red[warp][g + 8][2 * t + 1] = d[3];
    __syncthreads();

    if (threadIdx.x < 128) {
        const int m = threadIdx.x >> 4;
        const int rl = threadIdx.x & 15;
        const int row = r_base + rl;
        if (m < M && row < N) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < W; ++w) s += red[w][rl][m];
            s *= __ldg(row_scales + row);
            if (out_f32)
                static_cast<float*>(Y)[static_cast<size_t>(m) * N + row] = s;
            else
                static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + row] =
                    __bfloat16_as_ushort(__float2bfloat16_rn(s));
        }
    }
}

// 2c. Fused NVFP4 TC Gate+Up + SwiGLU / Softcap-SwiGLU (M = 2..8, shared_experts + MTP!):
//     Pairs gate row (r_base + g) with matching up row (r_base + inter + g) inside ONE m16n8k16 MMA!
//     Eliminates d_sh_gu / d_mtp_gu DRAM write+read AND 53 SwiGLU kernel launches/step (0 extra VRAM!).
//     ACT_MODE=0: MTP exact silu(g) * u; ACT_MODE=1: Shared-expert exact softcap silu(4*tanh(g/4))*(25*tanh(u/25)).
template <int ACT_MODE, int W = 8, int MINB = 3>
__global__ void __launch_bounds__(W * 32, MINB) ink_nvfp4_tc_m8_k128_pf_glu(
    const uint16_t* __restrict__ X,
    const uint32_t* __restrict__ qdata,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ Y_act,
    int M, int inter, int K,
    float gate_cap = 4.0f, float up_cap = 25.0f
) {
    const int r_base = static_cast<int>(blockIdx.x) * 8;
    if (r_base >= inter) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int nb = K >> 4;
    const int q_stride = K >> 3;

    const int r0 = r_base + g;          // gate row
    const int r1 = r_base + inter + g;  // matching up row
    const bool ok0 = (r0 < inter);
    const uint32_t* qr0 = ok0 ? (qdata + static_cast<size_t>(r0) * q_stride) : nullptr;
    const uint32_t* qr1 = ok0 ? (qdata + static_cast<size_t>(r1) * q_stride) : nullptr;
    const uint8_t* sr0 = ok0 ? (scales + static_cast<size_t>(r0) * nb) : nullptr;
    const uint8_t* sr1 = ok0 ? (scales + static_cast<size_t>(r1) * nb) : nullptr;

    const bool ok_m = (g < M);
    const uint16_t* x_row = ok_m ? (X + static_cast<size_t>(g) * K) : nullptr;

    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int shift_t = t << 3;
    const int qbase = g << 2;

    int b0 = warp * 8;
    uint4 nq0 = (b0 < nb && ok0) ? ink_ld_nc_u4(reinterpret_cast<const uint4*>(qr0 + (b0 << 1) + (t << 2))) : make_uint4(0u, 0u, 0u, 0u);
    uint4 nq1 = (b0 < nb && ok0) ? ink_ld_nc_u4(reinterpret_cast<const uint4*>(qr1 + (b0 << 1) + (t << 2))) : make_uint4(0u, 0u, 0u, 0u);
    uint2 ns0 = (b0 < nb && ok0) ? __ldg(reinterpret_cast<const uint2*>(sr0 + b0)) : make_uint2(0u, 0u);
    uint2 ns1 = (b0 < nb && ok0) ? __ldg(reinterpret_cast<const uint2*>(sr1 + b0)) : make_uint2(0u, 0u);
    ink_pdl_wait();

    for (; b0 < nb; b0 += W * 8) {
        const uint4 qv0 = nq0, qv1 = nq1;
        const uint2 sv0 = ns0, sv1 = ns1;
        const int bnext = b0 + W * 8;
        if (bnext < nb && ok0) {
            nq0 = ink_ld_nc_u4(reinterpret_cast<const uint4*>(qr0 + (bnext << 1) + (t << 2)));
            ns0 = __ldg(reinterpret_cast<const uint2*>(sr0 + bnext));
            nq1 = ink_ld_nc_u4(reinterpret_cast<const uint4*>(qr1 + (bnext << 1) + (t << 2)));
            ns1 = __ldg(reinterpret_cast<const uint2*>(sr1 + bnext));
        }
        const uint16_t* xp = x_row + (b0 << 4);
#pragma unroll
        for (int ts = 0; ts < 4; ++ts) {
            const int src = qbase + ts;
            {
                const int bi = ts * 2;
                const uint32_t bx0 = ok_m ? *reinterpret_cast<const uint32_t*>(xp + (bi << 4) + (t << 1)) : 0u;
                const uint32_t bx1 = ok_m ? *reinterpret_cast<const uint32_t*>(xp + (bi << 4) + 8 + (t << 1)) : 0u;
                const uint32_t w0x = __shfl_sync(0xffffffffu, qv0.x, src);
                const uint32_t w0y = __shfl_sync(0xffffffffu, qv0.y, src);
                const uint32_t w1x = __shfl_sync(0xffffffffu, qv1.x, src);
                const uint32_t w1y = __shfl_sync(0xffffffffu, qv1.y, src);
                const uint32_t a0 = ink_cvt_e2m1x2_bf16x2(w0x >> shift_t);
                const uint32_t a2 = ink_cvt_e2m1x2_bf16x2(w0y >> shift_t);
                const uint32_t a1 = ink_cvt_e2m1x2_bf16x2(w1x >> shift_t);
                const uint32_t a3 = ink_cvt_e2m1x2_bf16x2(w1y >> shift_t);
                const float sc0 = ink_cvt_e4m3_f32(((bi < 4) ? sv0.x : sv0.y) >> ((bi & 3) << 3));
                const float sc1 = ink_cvt_e4m3_f32(((bi < 4) ? sv1.x : sv1.y) >> ((bi & 3) << 3));
                float dt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                ink_mma_m16n8k16_bf16(dt, a0, a1, a2, a3, bx0, bx1);
                d[0] = fmaf(dt[0], sc0, d[0]);
                d[1] = fmaf(dt[1], sc0, d[1]);
                d[2] = fmaf(dt[2], sc1, d[2]);
                d[3] = fmaf(dt[3], sc1, d[3]);
            }
            {
                const int bi = ts * 2 + 1;
                const uint32_t bx0 = ok_m ? *reinterpret_cast<const uint32_t*>(xp + (bi << 4) + (t << 1)) : 0u;
                const uint32_t bx1 = ok_m ? *reinterpret_cast<const uint32_t*>(xp + (bi << 4) + 8 + (t << 1)) : 0u;
                const uint32_t w0x = __shfl_sync(0xffffffffu, qv0.z, src);
                const uint32_t w0y = __shfl_sync(0xffffffffu, qv0.w, src);
                const uint32_t w1x = __shfl_sync(0xffffffffu, qv1.z, src);
                const uint32_t w1y = __shfl_sync(0xffffffffu, qv1.w, src);
                const uint32_t a0 = ink_cvt_e2m1x2_bf16x2(w0x >> shift_t);
                const uint32_t a2 = ink_cvt_e2m1x2_bf16x2(w0y >> shift_t);
                const uint32_t a1 = ink_cvt_e2m1x2_bf16x2(w1x >> shift_t);
                const uint32_t a3 = ink_cvt_e2m1x2_bf16x2(w1y >> shift_t);
                const float sc0 = ink_cvt_e4m3_f32(((bi < 4) ? sv0.x : sv0.y) >> ((bi & 3) << 3));
                const float sc1 = ink_cvt_e4m3_f32(((bi < 4) ? sv1.x : sv1.y) >> ((bi & 3) << 3));
                float dt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                ink_mma_m16n8k16_bf16(dt, a0, a1, a2, a3, bx0, bx1);
                d[0] = fmaf(dt[0], sc0, d[0]);
                d[1] = fmaf(dt[1], sc0, d[1]);
                d[2] = fmaf(dt[2], sc1, d[2]);
                d[3] = fmaf(dt[3], sc1, d[3]);
            }
        }
    }

    ink_pdl_trigger();
    __shared__ float red[W][16][8];
    red[warp][g][2 * t]         = d[0];
    red[warp][g][2 * t + 1]     = d[1];
    red[warp][g + 8][2 * t]     = d[2];
    red[warp][g + 8][2 * t + 1] = d[3];
    __syncthreads();

    if (threadIdx.x < 64) {
        const int m = threadIdx.x >> 3;
        const int rl = threadIdx.x & 7;
        const int col = r_base + rl;
        if (m < M && col < inter) {
            float sg = 0.0f, su = 0.0f;
#pragma unroll
            for (int w = 0; w < W; ++w) {
                sg += red[w][rl][m];
                su += red[w][rl + 8][m];
            }
            const float g0 = ink_bfr(sg * __ldg(row_scales + col));
            const float u0 = ink_bfr(su * __ldg(row_scales + col + inter));
            float act;
            if constexpr (ACT_MODE == 0) {
                act = __fmul_rn(__fdiv_rn(g0, __fadd_rn(1.0f, expf(-g0))), u0);
            } else {
                const float gc = gate_cap * tanhf(g0 / gate_cap);
                const float uc = up_cap * tanhf(u0 / up_cap);
                act = (gc / (1.0f + expf(-gc))) * uc;
            }
            Y_act[static_cast<size_t>(m) * inter + col] = __bfloat16_as_ushort(__float2bfloat16_rn(act));
        }
    }
}

// 2d. Fused M=1 NVFP4 GEMV Gate+Up + SwiGLU / Softcap-SwiGLU (halves X reads + kills 48 launches/step!)
template <int ACT_MODE>
__global__ void __launch_bounds__(128) ink_nvfp4_gemv_m1_glu(
    const uint16_t* __restrict__ X,
    const uint32_t* __restrict__ qdata,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ Y_act,
    int inter, int K,
    float gate_cap = 4.0f, float up_cap = 25.0f
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 4 + warp;
    if (col >= inter) return;

    const int nb = K >> 4;
    const int q_stride = K >> 3;
    const uint32_t* qrg = qdata + static_cast<size_t>(col) * q_stride;
    const uint32_t* qru = qdata + static_cast<size_t>(col + inter) * q_stride;
    const uint8_t* srg = scales + static_cast<size_t>(col) * nb;
    const uint8_t* sru = scales + static_cast<size_t>(col + inter) * nb;
    const float rsg = __ldg(row_scales + col);
    const float rsu = __ldg(row_scales + col + inter);

    float ag = 0.0f, au = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1))
    if ((nb & 1) == 0) {
        const int nb2 = nb >> 1;
        int b2 = lane;
        uint4 nqg = (b2 < nb2) ? ink_ld_nc_u4(reinterpret_cast<const uint4*>(qrg + (b2 << 2))) : make_uint4(0u, 0u, 0u, 0u);
        uint4 nqu = (b2 < nb2) ? ink_ld_nc_u4(reinterpret_cast<const uint4*>(qru + (b2 << 2))) : make_uint4(0u, 0u, 0u, 0u);
        uint16_t nsg = (b2 < nb2) ? __ldg(reinterpret_cast<const uint16_t*>(srg + (b2 << 1))) : 0u;
        uint16_t nsu = (b2 < nb2) ? __ldg(reinterpret_cast<const uint16_t*>(sru + (b2 << 1))) : 0u;
        ink_pdl_wait();
        auto dot16 = [](uint32_t qlo, uint32_t qhi, const uint4& x0, const uint4& x1) -> float {
            const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            float b = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = __bfloat1622float2(h0[j]);
                const float2 f1 = __bfloat1622float2(h1[j]);
                const uint32_t w0b = ink_cvt_e2m1x2_bf16x2(qlo >> (8 * j));
                const uint32_t w1b = ink_cvt_e2m1x2_bf16x2(qhi >> (8 * j));
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0b));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1b));
                b = fmaf(f0.x, w0.x, b); b = fmaf(f0.y, w0.y, b);
                b = fmaf(f1.x, w1.x, b); b = fmaf(f1.y, w1.y, b);
            }
            return b;
        };
        for (; b2 < nb2; b2 += 32) {
            const uint4 qg = nqg, qu = nqu;
            const uint16_t sg16 = nsg, su16 = nsu;
            const int bn = b2 + 32;
            if (bn < nb2) {
                nqg = ink_ld_nc_u4(reinterpret_cast<const uint4*>(qrg + (bn << 2)));
                nqu = ink_ld_nc_u4(reinterpret_cast<const uint4*>(qru + (bn << 2)));
                nsg = __ldg(reinterpret_cast<const uint16_t*>(srg + (bn << 1)));
                nsu = __ldg(reinterpret_cast<const uint16_t*>(sru + (bn << 1)));
            }
            const float2 sfg2 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(sg16), __NV_E4M3)));
            const float2 sfu2 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(su16), __NV_E4M3)));
            const int k0 = b2 << 5;
            const uint4 x0 = *reinterpret_cast<const uint4*>(X + k0);
            const uint4 x1 = *reinterpret_cast<const uint4*>(X + k0 + 8);
            const uint4 x2 = *reinterpret_cast<const uint4*>(X + k0 + 16);
            const uint4 x3 = *reinterpret_cast<const uint4*>(X + k0 + 24);
            ag = fmaf(dot16(qg.x, qg.y, x0, x1), sfg2.x, ag);
            ag = fmaf(dot16(qg.z, qg.w, x2, x3), sfg2.y, ag);
            au = fmaf(dot16(qu.x, qu.y, x0, x1), sfu2.x, au);
            au = fmaf(dot16(qu.z, qu.w, x2, x3), sfu2.y, au);
        }
    } else
#endif
    {
        ink_pdl_wait();
        for (int b = lane; b < nb; b += 32) {
            const uint2 qg = __ldg(reinterpret_cast<const uint2*>(qrg + (b << 1)));
            const uint2 qu = __ldg(reinterpret_cast<const uint2*>(qru + (b << 1)));
            const float sfg = ink_cvt_e4m3_f32(__ldg(srg + b));
            const float sfu = ink_cvt_e4m3_f32(__ldg(sru + b));
            const int k_base = b << 4;
            const uint4 x0 = *reinterpret_cast<const uint4*>(X + k_base);
            const uint4 x1 = *reinterpret_cast<const uint4*>(X + k_base + 8);
            const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            float bg = 0.0f, bu = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = __bfloat1622float2(h0[j]);
                const float2 f1 = __bfloat1622float2(h1[j]);
                const uint32_t ng0 = (qg.x >> (8 * j)), ng1 = (qg.y >> (8 * j));
                const uint32_t nu0 = (qu.x >> (8 * j)), nu1 = (qu.y >> (8 * j));
                bg = fmaf(f0.x, ink_e2m1_nib(ng0 & 0xFu), bg);
                bg = fmaf(f0.y, ink_e2m1_nib((ng0 >> 4) & 0xFu), bg);
                bg = fmaf(f1.x, ink_e2m1_nib(ng1 & 0xFu), bg);
                bg = fmaf(f1.y, ink_e2m1_nib((ng1 >> 4) & 0xFu), bg);
                bu = fmaf(f0.x, ink_e2m1_nib(nu0 & 0xFu), bu);
                bu = fmaf(f0.y, ink_e2m1_nib((nu0 >> 4) & 0xFu), bu);
                bu = fmaf(f1.x, ink_e2m1_nib(nu1 & 0xFu), bu);
                bu = fmaf(f1.y, ink_e2m1_nib((nu1 >> 4) & 0xFu), bu);
            }
            ag = fmaf(bg, sfg, ag);
            au = fmaf(bu, sfu, au);
        }
    }
    ink_pdl_trigger();
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ag += __shfl_xor_sync(0xffffffffu, ag, o);
        au += __shfl_xor_sync(0xffffffffu, au, o);
    }
    if (lane == 0) {
        const float g0 = ink_bfr(ag * rsg);
        const float u0 = ink_bfr(au * rsu);
        float act;
        if constexpr (ACT_MODE == 0) {
            float e2; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e2) : "f"(g0 * (-1.4426950408889634f)));
            float sig; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sig) : "f"(1.0f + e2));
            act = (g0 * sig) * u0;
        } else {
            float igc, iuc, tg, tu, e2, sig;
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(igc) : "f"(gate_cap));
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(iuc) : "f"(up_cap));
            asm("tanh.approx.f32 %0, %1;" : "=f"(tg) : "f"(g0 * igc));
            asm("tanh.approx.f32 %0, %1;" : "=f"(tu) : "f"(u0 * iuc));
            const float gc = gate_cap * tg;
            const float uc = up_cap * tu;
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e2) : "f"(gc * (-1.4426950408889634f)));
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sig) : "f"(1.0f + e2));
            act = (gc * sig) * uc;
        }
        Y_act[col] = __bfloat16_as_ushort(__float2bfloat16_rn(act));
    }
}

// =================================================================================================
// 3. 2-Row/Warp BIT-EXACT NF12 Decode GEMV (M = 2..8, Unembed V=200058!)
//    Halves X L1 loads & bf162->float2 conversions + doubles weight ILP! Bit-exact vs ink_nf12_gemv!
// =================================================================================================
__device__ __forceinline__ uint32_t ink_ld_nc_u32(const uint32_t* p) {
    uint32_t r;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

template <int MAX_M>
__global__ void __launch_bounds__(128) ink_nf12_gemv_2r(
    const uint16_t* __restrict__ X,
    const uint32_t* __restrict__ qdata,
    const half* __restrict__ scales,
    void* __restrict__ Y,
    int M, int N, int K, int out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 4 + warp) * 2;
    if (r0 >= N) return;
    const int r1 = (r0 + 1 < N) ? (r0 + 1) : r0;

    const int ng = K >> 5;
    const uint32_t* wr0 = qdata + static_cast<size_t>(r0) * ng * 12;
    const uint32_t* wr1 = qdata + static_cast<size_t>(r1) * ng * 12;
    const half* sr0 = scales + static_cast<size_t>(r0) * ng;
    const half* sr1 = scales + static_cast<size_t>(r1) * ng;

    float a0[MAX_M], a1[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    const int sub = lane & 3;
    const int g_off = lane >> 2;

    int g = g_off;
    uint32_t nu0 = 0u, nu1 = 0u, nu2 = 0u, nv0 = 0u, nv1 = 0u, nv2 = 0u;
    half nsh0 = __float2half(0.0f), nsh1 = __float2half(0.0f);
    if (g < ng) {
        nsh0 = __ldg(sr0 + g);
        const uint32_t* p0 = wr0 + static_cast<size_t>(g) * 12 + sub * 3;
        nu0 = __ldg(p0 + 0); nu1 = __ldg(p0 + 1); nu2 = __ldg(p0 + 2);
        nsh1 = __ldg(sr1 + g);
        const uint32_t* p1 = wr1 + static_cast<size_t>(g) * 12 + sub * 3;
        nv0 = __ldg(p1 + 0); nv1 = __ldg(p1 + 1); nv2 = __ldg(p1 + 2);
    }
    ink_pdl_wait();

    for (int g0 = 0; g0 < ng; g0 += 8) {
        g = g0 + g_off;
        if (g < ng) {
            const uint32_t u0 = nu0, u1 = nu1, u2 = nu2;
            const uint32_t v0 = nv0, v1 = nv1, v2 = nv2;
            const float sc0 = __half2float(nsh0) * (1.0f / 2047.0f);
            const float bs0 = -2048.0f * sc0;
            const float sc1 = __half2float(nsh1) * (1.0f / 2047.0f);
            const float bs1 = -2048.0f * sc1;
            const int gn = g + 8;
            if (gn < ng) {
                nsh0 = __ldg(sr0 + gn);
                const uint32_t* p0 = wr0 + static_cast<size_t>(gn) * 12 + sub * 3;
                nu0 = __ldg(p0 + 0); nu1 = __ldg(p0 + 1); nu2 = __ldg(p0 + 2);
                nsh1 = __ldg(sr1 + gn);
                const uint32_t* p1 = wr1 + static_cast<size_t>(gn) * 12 + sub * 3;
                nv0 = __ldg(p1 + 0); nv1 = __ldg(p1 + 1); nv2 = __ldg(p1 + 2);
            }

            float wv0[8], wv1[8];
            wv0[0] = fmaf(static_cast<float>(u0 & 0xFFFu), sc0, bs0);
            wv0[1] = fmaf(static_cast<float>((u0 >> 12) & 0xFFFu), sc0, bs0);
            wv0[2] = fmaf(static_cast<float>(((u0 >> 24) | ((u1 & 0xFu) << 8)) & 0xFFFu), sc0, bs0);
            wv0[3] = fmaf(static_cast<float>((u1 >> 4) & 0xFFFu), sc0, bs0);
            wv0[4] = fmaf(static_cast<float>((u1 >> 16) & 0xFFFu), sc0, bs0);
            wv0[5] = fmaf(static_cast<float>(((u1 >> 28) | ((u2 & 0xFFu) << 4)) & 0xFFFu), sc0, bs0);
            wv0[6] = fmaf(static_cast<float>((u2 >> 8) & 0xFFFu), sc0, bs0);
            wv0[7] = fmaf(static_cast<float>((u2 >> 20) & 0xFFFu), sc0, bs0);

            wv1[0] = fmaf(static_cast<float>(v0 & 0xFFFu), sc1, bs1);
            wv1[1] = fmaf(static_cast<float>((v0 >> 12) & 0xFFFu), sc1, bs1);
            wv1[2] = fmaf(static_cast<float>(((v0 >> 24) | ((v1 & 0xFu) << 8)) & 0xFFFu), sc1, bs1);
            wv1[3] = fmaf(static_cast<float>((v1 >> 4) & 0xFFFu), sc1, bs1);
            wv1[4] = fmaf(static_cast<float>((v1 >> 16) & 0xFFFu), sc1, bs1);
            wv1[5] = fmaf(static_cast<float>(((v1 >> 28) | ((v2 & 0xFFu) << 4)) & 0xFFFu), sc1, bs1);
            wv1[6] = fmaf(static_cast<float>((v2 >> 8) & 0xFFFu), sc1, bs1);
            wv1[7] = fmaf(static_cast<float>((v2 >> 20) & 0xFFFu), sc1, bs1);

            const int k_base = (g << 5) + (sub << 3);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m >= M) break;
                const uint4 xv = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k_base);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(x2[j]);
                    a0[m] = fmaf(f.x, wv0[2 * j], a0[m]);
                    a0[m] = fmaf(f.y, wv0[2 * j + 1], a0[m]);
                    a1[m] = fmaf(f.x, wv1[2 * j], a1[m]);
                    a1[m] = fmaf(f.y, wv1[2 * j + 1], a1[m]);
                }
            }
        }
    }

    ink_pdl_trigger();
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float s0 = a0[m], s1 = a1[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        if (lane == 0) {
            if (out_f32) {
                static_cast<float*>(Y)[static_cast<size_t>(m) * N + r0] = s0;
                if (r0 + 1 < N) static_cast<float*>(Y)[static_cast<size_t>(m) * N + r0 + 1] = s1;
            } else {
                static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + r0] = __bfloat16_as_ushort(__float2bfloat16_rn(s0));
                if (r0 + 1 < N) static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + r0 + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(s1));
            }
        }
    }
}

// =================================================================================================
// 4. Vectorized Multi-Row BF16 RowDot (Router J=384, Sink J=48, Global K/V dyn J=32; C=4608)
//    Reads W ONCE across all M=1..8 rows via coalesced uint4 loads + high SM occupancy!
// =================================================================================================
template <int MAX_M, int OUT_BF16, int ACT, int N_THREADS>
__global__ void __launch_bounds__(N_THREADS) ink_rowdot_fast_kernel(
    const uint16_t* __restrict__ X,   // [M, C] BF16
    const uint16_t* __restrict__ W,   // [J, C] BF16
    void* __restrict__ out,           // [M, J] BF16 or FP32
    int M, int J, int C
) {
    constexpr int kWarps = N_THREADS >> 5;
    const int j = blockIdx.x;
    if (j >= J) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint16_t* wr = W + static_cast<size_t>(j) * C;
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int c = tid * 8;
    uint4 nwv = (c < C) ? __ldg(reinterpret_cast<const uint4*>(wr + c)) : make_uint4(0u, 0u, 0u, 0u);
    ink_pdl_wait();
    for (; c < C; c += N_THREADS * 8) {
        const uint4 wv = nwv;
        const int cn = c + N_THREADS * 8;
        if (cn < C) nwv = __ldg(reinterpret_cast<const uint4*>(wr + cn));
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) wf[q] = __bfloat1622float2(w2[q]);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            const uint4 xv = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * C + c);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 xf = __bfloat1622float2(x2[q]);
                acc[m] = fmaf(xf.x, wf[q].x, acc[m]);
                acc[m] = fmaf(xf.y, wf[q].y, acc[m]);
            }
        }
    }

    __shared__ float sm[kWarps][MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float v = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sm[warp][m] = v;
    }
    ink_pdl_trigger();
    __syncthreads();

    if (warp == 0 && lane < M) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) s += sm[w][lane];
        if constexpr (ACT == 1) s = 1.0f / (1.0f + expf(-s));
        if constexpr (OUT_BF16 == 1)
            static_cast<uint16_t*>(out)[static_cast<size_t>(lane) * J + j] = __bfloat16_as_ushort(__float2bfloat16_rn(s));
        else
            static_cast<float*>(out)[static_cast<size_t>(lane) * J + j] = s;
    }
}

inline void launch_ink_rowdot_fast(
    const uint16_t* X, const uint16_t* W, void* out,
    int M, int J, int C, int out_bf16, int act, cudaStream_t st
) {
    const bool use_pdl = ink_env_pdl_enabled();
    auto dispatch_m = [&](auto tag_bf16, auto tag_act) {
        constexpr int OB = decltype(tag_bf16)::value;
        constexpr int AC = decltype(tag_act)::value;
        if (J <= 64) {
            if (M == 1)      ink_launch_pdl(use_pdl, dim3(J), dim3(256), 0, st, ink_rowdot_fast_kernel<1, OB, AC, 256>, X, W, out, M, J, C);
            else if (M <= 4) ink_launch_pdl(use_pdl, dim3(J), dim3(256), 0, st, ink_rowdot_fast_kernel<4, OB, AC, 256>, X, W, out, M, J, C);
            else             ink_launch_pdl(use_pdl, dim3(J), dim3(256), 0, st, ink_rowdot_fast_kernel<8, OB, AC, 256>, X, W, out, M, J, C);
        } else {
            if (M == 1)      ink_launch_pdl(use_pdl, dim3(J), dim3(128), 0, st, ink_rowdot_fast_kernel<1, OB, AC, 128>, X, W, out, M, J, C);
            else if (M <= 4) ink_launch_pdl(use_pdl, dim3(J), dim3(128), 0, st, ink_rowdot_fast_kernel<4, OB, AC, 128>, X, W, out, M, J, C);
            else             ink_launch_pdl(use_pdl, dim3(J), dim3(128), 0, st, ink_rowdot_fast_kernel<8, OB, AC, 128>, X, W, out, M, J, C);
        }
    };
    if (out_bf16) {
        if (act == 1) dispatch_m(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        else          dispatch_m(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
    } else {
        if (act == 1) dispatch_m(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
        else          dispatch_m(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
    }
}

// =================================================================================================
// 4b. Coalesced uint4 BF16 Tensor Core Split-K Router (M = 5..8, J=384, K=4608) + Fused Reduce-Top8
// =================================================================================================
template <int SK = 8, int W = 4>
__global__ void __launch_bounds__(W * 32, 4) ink_router_tc_sk_m8(
    const uint16_t* __restrict__ X,     // [M, K] BF16
    const uint16_t* __restrict__ W_mat, // [J, K] BF16
    float* __restrict__ out_part,       // [SK, M, J] FP32
    int M, int J, int K
) {
    const int r_base = static_cast<int>(blockIdx.x) * 16;
    const int sk = static_cast<int>(blockIdx.y);
    if (r_base >= J) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int r0 = r_base + g;
    const int r1 = r_base + g + 8;
    const bool ok0 = (r0 < J);
    const bool ok1 = (r1 < J);
    const uint16_t* wr0 = ok0 ? (W_mat + static_cast<size_t>(r0) * K) : nullptr;
    const uint16_t* wr1 = ok1 ? (W_mat + static_cast<size_t>(r1) * K) : nullptr;
    const bool ok_m = (g < M);
    const uint16_t* x_row = ok_m ? (X + static_cast<size_t>(g) * K) : nullptr;

    const int k_chunks = K >> 5;
    const int c_per_sk = (k_chunks + SK - 1) / SK;
    const int k_beg = (sk * c_per_sk) << 5;
    const int k_end = min(K, ((sk + 1) * c_per_sk) << 5);

    float d[4] = {0.f, 0.f, 0.f, 0.f};
    const int t8 = t << 3;
    int k = k_beg + warp * 32;
    uint4 nw0 = (k < k_end && ok0) ? ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr0 + k + t8)) : make_uint4(0u, 0u, 0u, 0u);
    uint4 nw1 = (k < k_end && ok1) ? ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr1 + k + t8)) : make_uint4(0u, 0u, 0u, 0u);
    ink_pdl_wait();
    for (; k < k_end; k += W * 32) {
        uint4 w0 = nw0, w1 = nw1;
        const int kn = k + W * 32;
        if (kn < k_end) {
            if (ok0) nw0 = ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr0 + kn + t8));
            if (ok1) nw1 = ink_ld_nc_u4(reinterpret_cast<const uint4*>(wr1 + kn + t8));
        }
        ink_xpose4x4_t(w0.x, w0.y, w0.z, w0.w, t);
        ink_xpose4x4_t(w1.x, w1.y, w1.z, w1.w, t);

        uint32_t b0_0 = 0u, b1_0 = 0u, b0_1 = 0u, b1_1 = 0u;
        if (ok_m) {
            const uint16_t* xp = x_row + k + (t << 1);
            b0_0 = *reinterpret_cast<const uint32_t*>(xp);
            b1_0 = *reinterpret_cast<const uint32_t*>(xp + 8);
            b0_1 = *reinterpret_cast<const uint32_t*>(xp + 16);
            b1_1 = *reinterpret_cast<const uint32_t*>(xp + 24);
        }
        ink_mma_m16n8k16_bf16(d, w0.x, w1.x, w0.y, w1.y, b0_0, b1_0);
        ink_mma_m16n8k16_bf16(d, w0.z, w1.z, w0.w, w1.w, b0_1, b1_1);
    }
    ink_pdl_trigger();

    __shared__ float red[W][16][8];
    red[warp][g][2 * t]         = d[0];
    red[warp][g][2 * t + 1]     = d[1];
    red[warp][g + 8][2 * t]     = d[2];
    red[warp][g + 8][2 * t + 1] = d[3];
    __syncthreads();

    if (threadIdx.x < 128) {
        const int m = threadIdx.x >> 4;
        const int rl = threadIdx.x & 15;
        const int row = r_base + rl;
        if (m < M && row < J) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < W; ++w) s += red[w][rl][m];
            out_part[(static_cast<size_t>(sk) * M + m) * J + row] = s;
        }
    }
}

template <int SK = 8, int TOPK = 8>
__global__ void __launch_bounds__(256) ink_topk_reduce_sk_fast(
    const float* __restrict__ part_scores,  // [SK, rows, 384]
    const float* __restrict__ bias,         // [384]
    int* __restrict__ pick,                 // [rows, TOPK]
    float* __restrict__ wts,                // [rows, TOPK]
    int rows, float scale
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    float bi[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        bi[i] = __ldg(bias + (i * 32 + lane));
    }
    ink_pdl_wait();

    float sv[12], bv[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int e = i * 32 + lane;
        float x = 0.0f;
#pragma unroll
        for (int s = 0; s < SK; ++s) {
            x += part_scores[(static_cast<size_t>(s) * rows + row) * 384 + e];
        }
        x = 1.0f / (1.0f + expf(-x));
        sv[i] = x;
        bv[i] = x + bi[i];
    }

    int sel_e[TOPK];
    float sel_s[TOPK];
    float wsum = 0.0f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        float best_b = -INFINITY, best_s = 0.0f;
        int best_e = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            const int e = i * 32 + lane;
            const float b = bv[i];
            if (b > best_b || (b == best_b && e < best_e)) {
                best_b = b; best_s = sv[i]; best_e = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best_b, o);
            const float os = __shfl_xor_sync(0xffffffffu, best_s, o);
            const int oe = __shfl_xor_sync(0xffffffffu, best_e, o);
            if (ob > best_b || (ob == best_b && oe < best_e)) {
                best_b = ob; best_s = os; best_e = oe;
            }
        }
        sel_e[k] = best_e;
        sel_s[k] = best_s;
        wsum += best_s;
        const int wi = best_e >> 5;
        if ((best_e & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 12; ++i) {
                if (i == wi) bv[i] = -INFINITY;
            }
        }
    }
    if (lane < TOPK) {
        const float inv = (wsum > 0.0f) ? (scale / wsum) : 0.0f;
        pick[row * TOPK + lane] = sel_e[lane];
        wts[row * TOPK + lane] = sel_s[lane] * inv;
    }
}

// =================================================================================================
// 5. Zero-Fallback Multi-SM 12+12-Bit Exact Radix Batched Top-P Sampler (~40x faster than 1-block!)
//    - Runs ALL stages across 64 blocks/row (saturates 188 SMs, 100% L2-resident after Pass 1!).
//    - 2-pass 12+12-bit radix (4096 bins = 16 KB SMEM) finds the EXACT SAME 24-bit threshold thr24
//      as ink_sample_batched_f32 on EVERY distribution (peaked, flat, uniform, greedy, top_p=1.0)!
//    - ZERO candidate pool, ZERO fallback, 100% CUDA-Graph safe via fixed-pointer SampleFastScratch!
// =================================================================================================
constexpr int kSampleBlks = 64;
constexpr int kSampleMaxB = 8;
constexpr int kSampleBins = 4096;

#ifndef INKD_MTP_VERIFY_ROW_OUT_DEFINED
#define INKD_MTP_VERIFY_ROW_OUT_DEFINED
struct alignas(16) MtpVerifyRowOut {
    float p_draft;     // exact acceptance probability of draft_id in truncated target dist (0..1)
    int   residual_id; // exact Gumbel-max sample from truncated target \ {draft_id}
    int   full_id;     // exact Gumbel-max sample from full truncated target (used for bonus row)
    int   argmax_id;   // exact argmax
    float lp_draft;    // exact log_softmax(softcap(logits) / eff_temp)[draft_id]
    float lp_residual; // exact log_softmax(softcap(logits) / eff_temp)[residual_id]
    float lp_full;     // exact log_softmax(softcap(logits) / eff_temp)[full_id]
    float pad;
};
#endif

#ifndef INKD_BATCH_VERIFY_ROW_OUT_DEFINED
#define INKD_BATCH_VERIFY_ROW_OUT_DEFINED
struct alignas(16) BatchVerifyRowOut {
    float p_draft;     // exact acceptance probability of draft_id in truncated target dist (0..1)
    int   residual_id; // exact Gumbel-max sample from truncated target \ {draft_id}
    int   full_id;     // exact Gumbel-max sample from full truncated target (used for bonus / no-draft row)
    int   argmax_id;   // exact argmax
    float lp_draft;    // exact log_softmax(softcap(logits) / eff_temp)[draft_id]
    float lp_residual; // exact log_softmax(softcap(logits) / eff_temp)[residual_id]
    float lp_full;     // exact log_softmax(softcap(logits) / eff_temp)[full_id]
    float pad;
};
#endif

struct SampleFastScratch {
    float blk_max[kSampleMaxB][kSampleBlks];
    int blk_argmax[kSampleMaxB][kSampleBlks];
    double blk_sum[kSampleMaxB][kSampleBlks];
    double blk_nuc_sum[kSampleMaxB][kSampleBlks];
    float blk_best_g[kSampleMaxB][kSampleBlks];
    int blk_best_id[kSampleMaxB][kSampleBlks];
    float blk_res_g[kSampleMaxB][kSampleBlks];
    int blk_res_id[kSampleMaxB][kSampleBlks];
    float row_max[kSampleMaxB];
    int row_argmax[kSampleMaxB];
    double row_sum[kSampleMaxB];
    double row_nuc_sum[kSampleMaxB];
    double row_rem[kSampleMaxB];
    uint32_t row_hi12[kSampleMaxB];
    uint32_t row_thr24[kSampleMaxB];
    unsigned int done_cnt[kSampleMaxB];
    unsigned int done_cnt2[kSampleMaxB];
    float hist_hi[kSampleMaxB][kSampleBins];
    float hist_lo[kSampleMaxB][kSampleBins];
};

__device__ __forceinline__ void ink_scan_hist4096_desc(
    const float* __restrict__ hist, double target, uint32_t& out_bin, double& out_rem
) {
    __shared__ double s_th_sum[256];
    __shared__ double s_warp_sum[8];
    __shared__ uint32_t s_bin;
    __shared__ double s_rem;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int b_hi = 4095 - tid * 16;
    double local = 0.0;
#pragma unroll
    for (int k = 0; k < 16; ++k) local += static_cast<double>(hist[b_hi - k]);
    s_th_sum[tid] = local;

    double w = local;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) w += __shfl_xor_sync(0xffffffffu, w, o);
    if (lane == 0) s_warp_sum[warp] = w;
    __syncthreads();

    if (tid == 0) {
        double acc = 0.0;
        int hit_w = -1;
        for (int ww = 0; ww < 8; ++ww) {
            const double ws = s_warp_sum[ww];
            if (ws > 0.0 && acc + ws >= target) { hit_w = ww; break; }
            acc += ws;
        }
        if (hit_w < 0) {
            s_bin = 0u;
            s_rem = 0.0;
        } else {
            int hit_t = -1;
            for (int lt = 0; lt < 32; ++lt) {
                const double ts = s_th_sum[hit_w * 32 + lt];
                if (ts > 0.0 && acc + ts >= target) { hit_t = hit_w * 32 + lt; break; }
                acc += ts;
            }
            if (hit_t < 0) {
                s_bin = 0u;
                s_rem = 0.0;
            } else {
                const int bh = 4095 - hit_t * 16;
                uint32_t fb = 0u;
                bool found = false;
                for (int k = 0; k < 16; ++k) {
                    const double m = static_cast<double>(hist[bh - k]);
                    if (m > 0.0 && acc + m >= target) { fb = static_cast<uint32_t>(bh - k); found = true; break; }
                    acc += m;
                }
                s_bin = fb;
                s_rem = found ? (target - acc) : 0.0;
            }
        }
    }
    __syncthreads();
    out_bin = s_bin;
    out_rem = s_rem;
}

__global__ void __launch_bounds__(256) ink_sample_p1_max(
    const float* __restrict__ logits,
    int V,
    SampleFastScratch* __restrict__ sc
) {
    const int b = blockIdx.y;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + static_cast<size_t>(b) * V;

    if (tid < 64) {
        const int hidx = blk * 64 + tid;
        sc->hist_hi[b][hidx] = 0.0f;
        sc->hist_lo[b][hidx] = 0.0f;
    }
    if (blk == 0 && tid == 0) {
        sc->done_cnt[b] = 0u;
        sc->done_cnt2[b] = 0u;
    }

    float bv = -INFINITY;
    int bi = 0x7fffffff;
    const int step = kSampleBlks * 256;
    for (int i = blk * 256 + tid; i < V; i += step) {
        const float v = row[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? sv[lane] : -INFINITY;
        bi = (lane < 8) ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            sc->blk_max[b][blk] = bv;
            sc->blk_argmax[b][blk] = bi;
        }
    }
}

__global__ void __launch_bounds__(256) ink_sample_p2_sum_h12(
    const float* __restrict__ logits,
    int V,
    const SlotSampleParams* __restrict__ params,
    SampleFastScratch* __restrict__ sc
) {
    const int b = blockIdx.y;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_mass[kSampleBins];
    __shared__ float s_max_l;
    __shared__ float s_wval[8];
    __shared__ int s_wid[8];
    __shared__ double s_dsum[8];

    const SlotSampleParams p = params[b];
    const bool is_greedy = (p.temp <= 1e-5f);
    const float eff_temp = is_greedy ? 1.0f : p.temp;
    const float inv_t = 1.0f / eff_temp;
    const bool do_top_p = (!is_greedy) && (p.top_p < 0.9999f);

    if (do_top_p) {
#pragma unroll
        for (int k = tid; k < kSampleBins; k += 256) s_mass[k] = 0.0f;
    }
    if (tid < 64) {
        float bv = sc->blk_max[b][tid];
        int bi = sc->blk_argmax[b][tid];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wval[warp] = bv; s_wid[warp] = bi; }
    }
    __syncthreads();
    if (tid == 0) {
        float mv = s_wval[0];
        int mi = s_wid[0];
        if (s_wval[1] > mv || (s_wval[1] == mv && s_wid[1] < mi)) { mv = s_wval[1]; mi = s_wid[1]; }
        s_max_l = mv;
        if (blk == 0) {
            sc->row_max[b] = mv;
            sc->row_argmax[b] = (mi == 0x7fffffff) ? 0 : mi;
        }
    }
    __syncthreads();

    const float max_l = s_max_l;
    const float* row = logits + static_cast<size_t>(b) * V;
    const int step = kSampleBlks * 256;

    float sum_hi = 0.0f, sum_lo = 0.0f;
    float best_g = -INFINITY;
    int best_i = 0x7fffffff;

    if (do_top_p) {
        for (int i = blk * 256 + tid; i < V; i += step) {
            const float lv = row[i];
            const float d = (lv - max_l) * inv_t;
            const float e = (d > -88.0f) ? expf(d) : 0.0f;
            const float t = sum_hi + e;
            sum_lo += (sum_hi >= e) ? ((sum_hi - t) + e) : ((e - t) + sum_hi);
            sum_hi = t;
            if (e > 1e-12f) {
                atomicAdd(&s_mass[ink_float_to_ord32(lv) >> 20], e);
            }
        }
    } else if (!is_greedy) {
        for (int i = blk * 256 + tid; i < V; i += step) {
            const float d = (row[i] - max_l) * inv_t;
            const float e = (d > -88.0f) ? expf(d) : 0.0f;
            const float t = sum_hi + e;
            sum_lo += (sum_hi >= e) ? ((sum_hi - t) + e) : ((e - t) + sum_hi);
            sum_hi = t;
            const float g = d - logf(-logf(ink_race_uniform(p.seed, p.pos, static_cast<uint32_t>(i))));
            if (g > best_g || (g == best_g && i < best_i)) { best_g = g; best_i = i; }
        }
    } else {
        for (int i = blk * 256 + tid; i < V; i += step) {
            const float d = row[i] - max_l;
            const float e = (d > -88.0f) ? expf(d) : 0.0f;
            const float t = sum_hi + e;
            sum_lo += (sum_hi >= e) ? ((sum_hi - t) + e) : ((e - t) + sum_hi);
            sum_hi = t;
        }
    }

    double th_sum = static_cast<double>(sum_hi) + static_cast<double>(sum_lo);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) th_sum += __shfl_xor_sync(0xffffffffu, th_sum, o);
    if (lane == 0) s_dsum[warp] = th_sum;
    if (!is_greedy && !do_top_p) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_g, o);
            const int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
            if (ov > best_g || (ov == best_g && oi < best_i)) { best_g = ov; best_i = oi; }
        }
        if (lane == 0) { s_wval[warp] = best_g; s_wid[warp] = best_i; }
    }
    __syncthreads();

    if (do_top_p) {
        for (int k = tid; k < kSampleBins; k += 256) {
            const float mv = s_mass[k];
            if (mv > 0.0f) atomicAdd(&sc->hist_hi[b][k], mv);
        }
    }
    if (warp == 0) {
        double v = (lane < 8) ? s_dsum[lane] : 0.0;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sc->blk_sum[b][blk] = v;

        if (!is_greedy && !do_top_p) {
            float gv = (lane < 8) ? s_wval[lane] : -INFINITY;
            int gi = (lane < 8) ? s_wid[lane] : 0x7fffffff;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, gv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, gi, o);
                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
            }
            if (lane == 0) {
                sc->blk_best_g[b][blk] = gv;
                sc->blk_best_id[b][blk] = gi;
            }
        }
    }
}

__global__ void __launch_bounds__(256) ink_sample_p3_h12_lo(
    const float* __restrict__ logits,
    int V,
    const SlotSampleParams* __restrict__ params,
    SampleFastScratch* __restrict__ sc,
    int* __restrict__ out_id,
    float* __restrict__ out_logprob
) {
    const int b = blockIdx.y;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const SlotSampleParams p = params[b];
    const bool is_greedy = (p.temp <= 1e-5f);
    const float eff_temp = is_greedy ? 1.0f : p.temp;
    const float inv_t = 1.0f / eff_temp;
    const bool do_top_p = (!is_greedy) && (p.top_p < 0.9999f);

    if (!do_top_p) {
        if (blk != 0) return;
        __shared__ double s_tot;
        __shared__ float s_wval[2];
        __shared__ int s_wid[2];
        if (tid == 0) {
            double tot = 0.0;
            for (int k = 0; k < kSampleBlks; ++k) tot += sc->blk_sum[b][k];
            s_tot = tot;
            sc->row_sum[b] = tot;
        }
        if (!is_greedy && tid < 64) {
            float gv = sc->blk_best_g[b][tid];
            int gi = sc->blk_best_id[b][tid];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, gv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, gi, o);
                if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
            }
            if (lane == 0) { s_wval[warp] = gv; s_wid[warp] = gi; }
        }
        __syncthreads();
        if (tid == 0) {
            const float max_l = sc->row_max[b];
            const int argmax_id = sc->row_argmax[b];
            if (is_greedy) {
                out_id[b] = argmax_id;
                out_logprob[b] = static_cast<float>(-log(s_tot));
            } else {
                int chosen = (s_wval[1] > s_wval[0] || (s_wval[1] == s_wval[0] && s_wid[1] < s_wid[0])) ? s_wid[1] : s_wid[0];
                if (chosen == 0x7fffffff) chosen = argmax_id;
                out_id[b] = chosen;
                const float* row = logits + static_cast<size_t>(b) * V;
                const double dl = (static_cast<double>(row[chosen]) - static_cast<double>(max_l)) / static_cast<double>(eff_temp);
                out_logprob[b] = static_cast<float>(dl - log(s_tot));
            }
        }
        return;
    }

    __shared__ float s_mass[kSampleBins];
    __shared__ double s_tot;
    for (int k = tid; k < kSampleBins; k += 256) s_mass[k] = 0.0f;
    if (tid == 0) {
        double tot = 0.0;
        for (int k = 0; k < kSampleBlks; ++k) tot += sc->blk_sum[b][k];
        s_tot = tot;
    }
    __syncthreads();

    const double tot_sum = s_tot;
    const double target = static_cast<double>(fmaxf(p.top_p, 1e-6f)) * tot_sum;
    uint32_t hi12 = 0u;
    double rem = 0.0;
    ink_scan_hist4096_desc(sc->hist_hi[b], target, hi12, rem);

    if (blk == 0 && tid == 0) {
        sc->row_sum[b] = tot_sum;
        sc->row_hi12[b] = hi12;
        sc->row_rem[b] = rem;
    }

    const float max_l = sc->row_max[b];
    const float* row = logits + static_cast<size_t>(b) * V;
    const int step = kSampleBlks * 256;

    for (int i = blk * 256 + tid; i < V; i += step) {
        const float lv = row[i];
        const uint32_t ord = ink_float_to_ord32(lv);
        if ((ord >> 20) == hi12) {
            const float d = (lv - max_l) * inv_t;
            const float e = (d > -88.0f) ? expf(d) : 0.0f;
            if (e > 1e-12f) {
                atomicAdd(&s_mass[(ord >> 8) & 0xFFFu], e);
            }
        }
    }
    __syncthreads();

    for (int k = tid; k < kSampleBins; k += 256) {
        const float mv = s_mass[k];
        if (mv > 0.0f) atomicAdd(&sc->hist_lo[b][k], mv);
    }
}

__global__ void __launch_bounds__(256) ink_sample_p4_sample(
    const float* __restrict__ logits,
    int V,
    const SlotSampleParams* __restrict__ params,
    SampleFastScratch* __restrict__ sc,
    int* __restrict__ out_id,
    float* __restrict__ out_logprob
) {
    const int b = blockIdx.y;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const SlotSampleParams p = params[b];
    const bool is_greedy = (p.temp <= 1e-5f);
    const bool do_top_p = (!is_greedy) && (p.top_p < 0.9999f);
    if (!do_top_p) return;

    const float eff_temp = p.temp;
    const float inv_t = 1.0f / eff_temp;
    const float max_l = sc->row_max[b];
    const uint32_t hi12 = sc->row_hi12[b];
    const double rem = sc->row_rem[b];

    uint32_t lo12 = 0u;
    double rem2 = 0.0;
    if (rem > 0.0) {
        ink_scan_hist4096_desc(sc->hist_lo[b], rem, lo12, rem2);
    }
    const uint32_t thr24 = (hi12 << 12) | lo12;

    const float* row = logits + static_cast<size_t>(b) * V;
    const int step = kSampleBlks * 256;

    float best_g = -INFINITY;
    int best_i = 0x7fffffff;
    for (int i = blk * 256 + tid; i < V; i += step) {
        const float lv = row[i];
        if ((ink_float_to_ord32(lv) >> 8) >= thr24) {
            const float d = (lv - max_l) * inv_t;
            const float g = d - logf(-logf(ink_race_uniform(p.seed, p.pos, static_cast<uint32_t>(i))));
            if (g > best_g || (g == best_g && i < best_i)) { best_g = g; best_i = i; }
        }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_g, o);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
        if (ov > best_g || (ov == best_g && oi < best_i)) { best_g = ov; best_i = oi; }
    }
    __shared__ float s_wval[8];
    __shared__ int s_wid[8];
    __shared__ int s_is_last;
    if (lane == 0) { s_wval[warp] = best_g; s_wid[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float gv = (lane < 8) ? s_wval[lane] : -INFINITY;
        int gi = (lane < 8) ? s_wid[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, gv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, gi, o);
            if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
        }
        if (lane == 0) {
            sc->blk_best_g[b][blk] = gv;
            sc->blk_best_id[b][blk] = gi;
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int done = atomicAdd(&sc->done_cnt[b], 1u) + 1u;
        s_is_last = (done == static_cast<unsigned int>(kSampleBlks)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    if (tid < 64) {
        float gv = __ldcg(&sc->blk_best_g[b][tid]);
        int gi = __ldcg(&sc->blk_best_id[b][tid]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, gv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, gi, o);
            if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
        }
        if (lane == 0) { s_wval[warp] = gv; s_wid[warp] = gi; }
    }
    __syncthreads();
    if (tid == 0) {
        int chosen = (s_wval[1] > s_wval[0] || (s_wval[1] == s_wval[0] && s_wid[1] < s_wid[0])) ? s_wid[1] : s_wid[0];
        if (chosen == 0x7fffffff) chosen = sc->row_argmax[b];
        out_id[b] = chosen;
        const double dl = (static_cast<double>(row[chosen]) - static_cast<double>(max_l)) / static_cast<double>(eff_temp);
        out_logprob[b] = static_cast<float>(dl - log(sc->row_sum[b]));
    }
}

inline void launch_ink_sample_batched_fast(
    const float* d_logits, int V, int B,
    const SlotSampleParams* d_params, SampleFastScratch* d_scratch,
    int* d_out_id, float* d_out_logprob, cudaStream_t st
) {
    if (B <= 0) return;
    if (B > kSampleMaxB || d_scratch == nullptr) {
        ink_sample_batched_f32<<<B, 1024, 0, st>>>(d_logits, V, d_params, d_out_id, d_out_logprob);
        return;
    }
    dim3 g2(kSampleBlks, B, 1);
    ink_sample_p1_max<<<g2, 256, 0, st>>>(d_logits, V, d_scratch);
    ink_sample_p2_sum_h12<<<g2, 256, 0, st>>>(d_logits, V, d_params, d_scratch);
    ink_sample_p3_h12_lo<<<g2, 256, 0, st>>>(d_logits, V, d_params, d_scratch, d_out_id, d_out_logprob);
    ink_sample_p4_sample<<<g2, 256, 0, st>>>(d_logits, V, d_params, d_scratch, d_out_id, d_out_logprob);
}

// 5b. 100% Exact Lossless GPU Speculative Verification (Leviathan et al. 2023 + One-Hot fallback!).
//     - Pass 4a: computes exact truncated-nucleus sum `row_nuc_sum[b]` and threshold `row_thr24[b]`.
//     - Pass 4b: when `q_probs != nullptr && b < q_rows`, computes exact acceptance probability
//       `min(1, p_target(draft) / q_draft(draft))` and exact Gumbel-max residual from `norm(max(0, p - q))`
//       across full 200,058 vocab! When `q_probs == nullptr` (suffix copy / bonus row), uses exact one-hot.
__global__ void __launch_bounds__(256) ink_mtp_verify_p4a_sum(
    const float* __restrict__ logits,
    int V,
    const SlotSampleParams* __restrict__ params,
    SampleFastScratch* __restrict__ sc
) {
    const int b = blockIdx.y;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const SlotSampleParams p = params[b];
    if (p.temp <= 1e-5f) {
        if (blk == 0 && tid == 0) {
            sc->row_nuc_sum[b] = 1.0;
            sc->row_thr24[b] = 0u;
            sc->done_cnt2[b] = 0u;
        }
        return;
    }

    const float inv_t = 1.0f / p.temp;
    const bool do_top_p = (p.top_p < 0.9999f);
    const float max_l = sc->row_max[b];

    uint32_t thr24 = 0u;
    if (do_top_p) {
        const uint32_t hi12 = sc->row_hi12[b];
        const double rem = sc->row_rem[b];
        uint32_t lo12 = 0u;
        double rem2 = 0.0;
        if (rem > 0.0) {
            ink_scan_hist4096_desc(sc->hist_lo[b], rem, lo12, rem2);
        }
        thr24 = (hi12 << 12) | lo12;
    }

    const float* row = logits + static_cast<size_t>(b) * V;
    const int step = kSampleBlks * 256;
    float sum_hi = 0.0f, sum_lo = 0.0f;
    for (int i = blk * 256 + tid; i < V; i += step) {
        const float lv = row[i];
        if ((!do_top_p) || ((ink_float_to_ord32(lv) >> 8) >= thr24)) {
            const float d = (lv - max_l) * inv_t;
            const float e = (d > -88.0f) ? expf(d) : 0.0f;
            const float t = sum_hi + e;
            sum_lo += (sum_hi >= e) ? ((sum_hi - t) + e) : ((e - t) + sum_hi);
            sum_hi = t;
        }
    }
    double th_sum = static_cast<double>(sum_hi) + static_cast<double>(sum_lo);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) th_sum += __shfl_xor_sync(0xffffffffu, th_sum, o);
    __shared__ double s_dsum[8];
    __shared__ int s_is_last;
    if (lane == 0) s_dsum[warp] = th_sum;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 8) ? s_dsum[lane] : 0.0;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) sc->blk_nuc_sum[b][blk] = v;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int done = atomicAdd(&sc->done_cnt[b], 1u) + 1u;
        s_is_last = (done == static_cast<unsigned int>(kSampleBlks)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    if (tid < 64) {
        double v = __ldcg(&sc->blk_nuc_sum[b][tid]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) s_dsum[warp] = v;
    }
    __syncthreads();
    if (tid == 0) {
        sc->row_nuc_sum[b] = s_dsum[0] + s_dsum[1];
        sc->row_thr24[b] = thr24;
        sc->done_cnt2[b] = 0u;
    }
}

__global__ void __launch_bounds__(256) ink_mtp_verify_p4b_sample(
    const float* __restrict__ logits,
    int V,
    const SlotSampleParams* __restrict__ params,
    const int* __restrict__ draft_ids,
    const float* __restrict__ q_probs,       // [q_rows, q_v] normalized draft probs, or nullptr for one-hot
    const float* __restrict__ q_tok_p,       // [q_rows] q(draft_id), or nullptr for one-hot
    const int* __restrict__ full_to_hot,     // [V] full vocab -> [0..q_v-1] or -1 (nullptr => identity)
    int q_rows,
    int q_v,
    SampleFastScratch* __restrict__ sc,
    MtpVerifyRowOut* __restrict__ out
) {
    const int b = blockIdx.y;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const SlotSampleParams p = params[b];
    const int draft_id = draft_ids[b];
    const bool is_greedy = (p.temp <= 1e-5f);
    const float* row = logits + static_cast<size_t>(b) * V;
    if (is_greedy) {
        if (blk == 0 && tid == 0) {
            const int am = sc->row_argmax[b];
            const float max_l = sc->row_max[b];
            const double log_z = log(sc->row_sum[b]);
            MtpVerifyRowOut r;
            r.p_draft = (draft_id == am) ? 1.0f : 0.0f;
            r.residual_id = am;
            r.full_id = am;
            r.argmax_id = am;
            r.lp_full = static_cast<float>(-log_z);
            r.lp_residual = r.lp_full;
            r.lp_draft = (draft_id >= 0 && draft_id < V)
                ? static_cast<float>((static_cast<double>(row[draft_id]) - static_cast<double>(max_l)) - log_z)
                : 0.0f;
            r.pad = 0.0f;
            out[b] = r;
        }
        return;
    }

    const float eff_temp = p.temp;
    const float inv_t = 1.0f / eff_temp;
    const bool do_top_p = (p.top_p < 0.9999f);
    const float max_l = sc->row_max[b];
    const double nuc_sum = sc->row_nuc_sum[b];
    const uint32_t thr24 = sc->row_thr24[b];
    const double inv_nuc = (nuc_sum > 0.0) ? (1.0 / nuc_sum) : 0.0;
    const bool use_q = (q_probs != nullptr) && (b < q_rows) && (draft_id >= 0);
    const float* q_row = use_q ? (q_probs + static_cast<size_t>(b) * q_v) : nullptr;
    const uint64_t res_seed = p.seed ^ 0x9e3779b97f4a7c15ULL;

    const int step = kSampleBlks * 256;

    float best_full_g = -INFINITY;
    int best_full_i = 0x7fffffff;
    float best_res_g = -INFINITY;
    int best_res_i = 0x7fffffff;

    for (int i = blk * 256 + tid; i < V; i += step) {
        const float lv = row[i];
        const bool in_nuc = (!do_top_p) || ((ink_float_to_ord32(lv) >> 8) >= thr24);
        if (in_nuc) {
            const float d = (lv - max_l) * inv_t;
            const float g = d - logf(-logf(ink_race_uniform(p.seed, p.pos, static_cast<uint32_t>(i))));
            if (g > best_full_g || (g == best_full_g && i < best_full_i)) {
                best_full_g = g;
                best_full_i = i;
            }
            if (use_q) {
                const float p_i = static_cast<float>(((d > -88.0f) ? exp(static_cast<double>(d)) : 0.0) * inv_nuc);
                const int h = full_to_hot ? __ldg(full_to_hot + i) : i;
                const float q_i = (h >= 0 && h < q_v) ? __ldg(q_row + h) : 0.0f;
                const float res_i = p_i - q_i;
                if (res_i > 1e-12f) {
                    const float gr = logf(res_i) - logf(-logf(ink_race_uniform(res_seed, p.pos, static_cast<uint32_t>(i))));
                    if (gr > best_res_g || (gr == best_res_g && i < best_res_i)) {
                        best_res_g = gr;
                        best_res_i = i;
                    }
                }
            } else if (i != draft_id) {
                if (g > best_res_g || (g == best_res_g && i < best_res_i)) {
                    best_res_g = g;
                    best_res_i = i;
                }
            }
        }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ofg = __shfl_xor_sync(0xffffffffu, best_full_g, o);
        const int ofi = __shfl_xor_sync(0xffffffffu, best_full_i, o);
        if (ofg > best_full_g || (ofg == best_full_g && ofi < best_full_i)) { best_full_g = ofg; best_full_i = ofi; }
        const float org = __shfl_xor_sync(0xffffffffu, best_res_g, o);
        const int ori = __shfl_xor_sync(0xffffffffu, best_res_i, o);
        if (org > best_res_g || (org == best_res_g && ori < best_res_i)) { best_res_g = org; best_res_i = ori; }
    }
    __shared__ float s_fg[8], s_rg[8];
    __shared__ int s_fi[8], s_ri[8];
    __shared__ int s_is_last;
    if (lane == 0) {
        s_fg[warp] = best_full_g; s_fi[warp] = best_full_i;
        s_rg[warp] = best_res_g;  s_ri[warp] = best_res_i;
    }
    __syncthreads();
    if (warp == 0) {
        float fg = (lane < 8) ? s_fg[lane] : -INFINITY;
        int fi = (lane < 8) ? s_fi[lane] : 0x7fffffff;
        float rg = (lane < 8) ? s_rg[lane] : -INFINITY;
        int ri = (lane < 8) ? s_ri[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ofg = __shfl_xor_sync(0xffffffffu, fg, o);
            const int ofi = __shfl_xor_sync(0xffffffffu, fi, o);
            if (ofg > fg || (ofg == fg && ofi < fi)) { fg = ofg; fi = ofi; }
            const float org = __shfl_xor_sync(0xffffffffu, rg, o);
            const int ori = __shfl_xor_sync(0xffffffffu, ri, o);
            if (org > rg || (org == rg && ori < ri)) { rg = org; ri = ori; }
        }
        if (lane == 0) {
            sc->blk_best_g[b][blk] = fg;
            sc->blk_best_id[b][blk] = fi;
            sc->blk_res_g[b][blk] = rg;
            sc->blk_res_id[b][blk] = ri;
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int done = atomicAdd(&sc->done_cnt2[b], 1u) + 1u;
        s_is_last = (done == static_cast<unsigned int>(kSampleBlks)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    if (tid < 64) {
        float fg = __ldcg(&sc->blk_best_g[b][tid]);
        int fi = __ldcg(&sc->blk_best_id[b][tid]);
        float rg = __ldcg(&sc->blk_res_g[b][tid]);
        int ri = __ldcg(&sc->blk_res_id[b][tid]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ofg = __shfl_xor_sync(0xffffffffu, fg, o);
            const int ofi = __shfl_xor_sync(0xffffffffu, fi, o);
            if (ofg > fg || (ofg == fg && ofi < fi)) { fg = ofg; fi = ofi; }
            const float org = __shfl_xor_sync(0xffffffffu, rg, o);
            const int ori = __shfl_xor_sync(0xffffffffu, ri, o);
            if (org > rg || (org == rg && ori < ri)) { rg = org; ri = ori; }
        }
        if (lane == 0) {
            s_fg[warp] = fg; s_fi[warp] = fi;
            s_rg[warp] = rg; s_ri[warp] = ri;
        }
    }
    __syncthreads();
    if (tid == 0) {
        const int am = sc->row_argmax[b];
        int chosen_full = (s_fg[1] > s_fg[0] || (s_fg[1] == s_fg[0] && s_fi[1] < s_fi[0])) ? s_fi[1] : s_fi[0];
        if (chosen_full == 0x7fffffff) chosen_full = am;
        int chosen_res = (s_rg[1] > s_rg[0] || (s_rg[1] == s_rg[0] && s_ri[1] < s_ri[0])) ? s_ri[1] : s_ri[0];

        double p_draft = 0.0;
        if (draft_id >= 0 && draft_id < V) {
            const float dlv = row[draft_id];
            const bool draft_in_nuc = (!do_top_p) || ((ink_float_to_ord32(dlv) >> 8) >= thr24);
            if (draft_in_nuc && nuc_sum > 0.0) {
                const double de = exp((static_cast<double>(dlv) - static_cast<double>(max_l)) / static_cast<double>(eff_temp));
                p_draft = fmin(1.0, fmax(0.0, de * inv_nuc));
            }
        }
        double acc_p = p_draft;
        if (use_q) {
            const double q_d = (q_tok_p != nullptr) ? static_cast<double>(q_tok_p[b]) : 1.0;
            acc_p = (q_d > 1e-12) ? fmin(1.0, fmax(0.0, p_draft / q_d)) : 0.0;
            if (chosen_res == 0x7fffffff) {
                chosen_res = chosen_full;
                acc_p = 1.0;
            }
        } else {
            if (chosen_res == 0x7fffffff) {
                chosen_res = chosen_full;
                if (draft_id >= 0 && chosen_full == draft_id) acc_p = 1.0;
            }
        }
        const double log_z = log(sc->row_sum[b]);
        auto calc_lp = [&](int tok) -> float {
            if (tok < 0 || tok >= V) return -INFINITY;
            const double dl = (static_cast<double>(row[tok]) - static_cast<double>(max_l)) / static_cast<double>(eff_temp);
            return static_cast<float>(dl - log_z);
        };
        MtpVerifyRowOut r;
        r.p_draft = static_cast<float>(acc_p);
        r.residual_id = chosen_res;
        r.full_id = chosen_full;
        r.argmax_id = am;
        r.lp_draft = (draft_id >= 0 && draft_id < V) ? calc_lp(draft_id) : 0.0f;
        r.lp_residual = calc_lp(chosen_res);
        r.lp_full = calc_lp(chosen_full);
        r.pad = 0.0f;
        out[b] = r;
    }
}

inline void launch_ink_mtp_verify_sampled_fast(
    const float* d_logits, int V, int B,
    const SlotSampleParams* d_params, const int* d_draft_ids,
    const float* d_q_probs, const float* d_q_tok_p, const int* d_full_to_hot,
    int q_rows, int q_v,
    SampleFastScratch* d_scratch, int* d_tmp_id, float* d_tmp_lp,
    MtpVerifyRowOut* d_out, cudaStream_t st
) {
    if (B <= 0 || B > kSampleMaxB || d_scratch == nullptr) return;
    dim3 g2(kSampleBlks, B, 1);
    ink_sample_p1_max<<<g2, 256, 0, st>>>(d_logits, V, d_scratch);
    ink_sample_p2_sum_h12<<<g2, 256, 0, st>>>(d_logits, V, d_params, d_scratch);
    ink_sample_p3_h12_lo<<<g2, 256, 0, st>>>(d_logits, V, d_params, d_scratch, d_tmp_id, d_tmp_lp);
    ink_mtp_verify_p4a_sum<<<g2, 256, 0, st>>>(d_logits, V, d_params, d_scratch);
    ink_mtp_verify_p4b_sample<<<g2, 256, 0, st>>>(
        d_logits, V, d_params, d_draft_ids,
        d_q_probs, d_q_tok_p, d_full_to_hot, q_rows, q_v,
        d_scratch, d_out);
}

inline void launch_ink_mtp_verify_onehot_fast(
    const float* d_logits, int V, int B,
    const SlotSampleParams* d_params, const int* d_draft_ids,
    SampleFastScratch* d_scratch, int* d_tmp_id, float* d_tmp_lp,
    MtpVerifyRowOut* d_out, cudaStream_t st
) {
    launch_ink_mtp_verify_sampled_fast(
        d_logits, V, B, d_params, d_draft_ids,
        nullptr, nullptr, nullptr, 0, 0,
        d_scratch, d_tmp_id, d_tmp_lp, d_out, st);
}

// 5b-multi. Multi-Slot Exact Lossless One-Hot Speculative Verification with EXACT Target log_softmax Logprobs!
//           Only invoked when num_slots > 1 && batch_suffix_draft is enabled; B=1 paths never touch this kernel.
__global__ void __launch_bounds__(256) ink_batch_verify_p4b_sample(
    const float* __restrict__ logits,
    int V,
    const SlotSampleParams* __restrict__ params,
    const int* __restrict__ draft_ids,
    SampleFastScratch* __restrict__ sc,
    BatchVerifyRowOut* __restrict__ out
) {
    const int b = blockIdx.y;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const SlotSampleParams p = params[b];
    const int draft_id = draft_ids[b];
    const bool is_greedy = (p.temp <= 1e-5f);
    const float* row = logits + static_cast<size_t>(b) * V;
    if (is_greedy) {
        if (blk == 0 && tid == 0) {
            const int am = sc->row_argmax[b];
            const float max_l = sc->row_max[b];
            const double log_z = log(sc->row_sum[b]);
            BatchVerifyRowOut r;
            r.p_draft = (draft_id == am) ? 1.0f : 0.0f;
            r.residual_id = am;
            r.full_id = am;
            r.argmax_id = am;
            r.lp_full = static_cast<float>(-log_z);
            r.lp_residual = r.lp_full;
            r.lp_draft = (draft_id >= 0 && draft_id < V)
                ? static_cast<float>((static_cast<double>(row[draft_id]) - static_cast<double>(max_l)) - log_z)
                : 0.0f;
            r.pad = 0.0f;
            out[b] = r;
        }
        return;
    }

    const float eff_temp = p.temp;
    const float inv_t = 1.0f / eff_temp;
    const bool do_top_p = (p.top_p < 0.9999f);
    const float max_l = sc->row_max[b];
    const double nuc_sum = sc->row_nuc_sum[b];
    const uint32_t thr24 = sc->row_thr24[b];
    const double inv_nuc = (nuc_sum > 0.0) ? (1.0 / nuc_sum) : 0.0;
    const int step = kSampleBlks * 256;

    float best_full_g = -INFINITY;
    int best_full_i = 0x7fffffff;
    float best_res_g = -INFINITY;
    int best_res_i = 0x7fffffff;

    for (int i = blk * 256 + tid; i < V; i += step) {
        const float lv = row[i];
        const bool in_nuc = (!do_top_p) || ((ink_float_to_ord32(lv) >> 8) >= thr24);
        if (in_nuc) {
            const float d = (lv - max_l) * inv_t;
            const float g = d - logf(-logf(ink_race_uniform(p.seed, p.pos, static_cast<uint32_t>(i))));
            if (g > best_full_g || (g == best_full_g && i < best_full_i)) {
                best_full_g = g;
                best_full_i = i;
            }
            if (i != draft_id) {
                if (g > best_res_g || (g == best_res_g && i < best_res_i)) {
                    best_res_g = g;
                    best_res_i = i;
                }
            }
        }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ofg = __shfl_xor_sync(0xffffffffu, best_full_g, o);
        const int ofi = __shfl_xor_sync(0xffffffffu, best_full_i, o);
        if (ofg > best_full_g || (ofg == best_full_g && ofi < best_full_i)) { best_full_g = ofg; best_full_i = ofi; }
        const float org = __shfl_xor_sync(0xffffffffu, best_res_g, o);
        const int ori = __shfl_xor_sync(0xffffffffu, best_res_i, o);
        if (org > best_res_g || (org == best_res_g && ori < best_res_i)) { best_res_g = org; best_res_i = ori; }
    }
    __shared__ float s_fg[8], s_rg[8];
    __shared__ int s_fi[8], s_ri[8];
    __shared__ int s_is_last;
    if (lane == 0) {
        s_fg[warp] = best_full_g; s_fi[warp] = best_full_i;
        s_rg[warp] = best_res_g;  s_ri[warp] = best_res_i;
    }
    __syncthreads();
    if (warp == 0) {
        float fg = (lane < 8) ? s_fg[lane] : -INFINITY;
        int fi = (lane < 8) ? s_fi[lane] : 0x7fffffff;
        float rg = (lane < 8) ? s_rg[lane] : -INFINITY;
        int ri = (lane < 8) ? s_ri[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ofg = __shfl_xor_sync(0xffffffffu, fg, o);
            const int ofi = __shfl_xor_sync(0xffffffffu, fi, o);
            if (ofg > fg || (ofg == fg && ofi < fi)) { fg = ofg; fi = ofi; }
            const float org = __shfl_xor_sync(0xffffffffu, rg, o);
            const int ori = __shfl_xor_sync(0xffffffffu, ri, o);
            if (org > rg || (org == rg && ori < ri)) { rg = org; ri = ori; }
        }
        if (lane == 0) {
            sc->blk_best_g[b][blk] = fg;
            sc->blk_best_id[b][blk] = fi;
            sc->blk_res_g[b][blk] = rg;
            sc->blk_res_id[b][blk] = ri;
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int done = atomicAdd(&sc->done_cnt2[b], 1u) + 1u;
        s_is_last = (done == static_cast<unsigned int>(kSampleBlks)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    if (tid < 64) {
        float fg = __ldcg(&sc->blk_best_g[b][tid]);
        int fi = __ldcg(&sc->blk_best_id[b][tid]);
        float rg = __ldcg(&sc->blk_res_g[b][tid]);
        int ri = __ldcg(&sc->blk_res_id[b][tid]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ofg = __shfl_xor_sync(0xffffffffu, fg, o);
            const int ofi = __shfl_xor_sync(0xffffffffu, fi, o);
            if (ofg > fg || (ofg == fg && ofi < fi)) { fg = ofg; fi = ofi; }
            const float org = __shfl_xor_sync(0xffffffffu, rg, o);
            const int ori = __shfl_xor_sync(0xffffffffu, ri, o);
            if (org > rg || (org == rg && ori < ri)) { rg = org; ri = ori; }
        }
        if (lane == 0) {
            s_fg[warp] = fg; s_fi[warp] = fi;
            s_rg[warp] = rg; s_ri[warp] = ri;
        }
    }
    __syncthreads();
    if (tid == 0) {
        const int am = sc->row_argmax[b];
        int chosen_full = (s_fg[1] > s_fg[0] || (s_fg[1] == s_fg[0] && s_fi[1] < s_fi[0])) ? s_fi[1] : s_fi[0];
        if (chosen_full == 0x7fffffff) chosen_full = am;
        int chosen_res = (s_rg[1] > s_rg[0] || (s_rg[1] == s_rg[0] && s_ri[1] < s_ri[0])) ? s_ri[1] : s_ri[0];

        double p_draft = 0.0;
        if (draft_id >= 0 && draft_id < V) {
            const float dlv = row[draft_id];
            const bool draft_in_nuc = (!do_top_p) || ((ink_float_to_ord32(dlv) >> 8) >= thr24);
            if (draft_in_nuc && nuc_sum > 0.0) {
                const double de = exp((static_cast<double>(dlv) - static_cast<double>(max_l)) / static_cast<double>(eff_temp));
                p_draft = fmin(1.0, fmax(0.0, de * inv_nuc));
            }
        }
        double acc_p = p_draft;
        if (chosen_res == 0x7fffffff) {
            chosen_res = chosen_full;
            if (draft_id >= 0 && chosen_full == draft_id) acc_p = 1.0;
        }
        const double log_z = log(sc->row_sum[b]);
        auto calc_lp = [&](int tok) -> float {
            if (tok < 0 || tok >= V) return -INFINITY;
            const double dl = (static_cast<double>(row[tok]) - static_cast<double>(max_l)) / static_cast<double>(eff_temp);
            return static_cast<float>(dl - log_z);
        };
        BatchVerifyRowOut r;
        r.p_draft = static_cast<float>(acc_p);
        r.residual_id = chosen_res;
        r.full_id = chosen_full;
        r.argmax_id = am;
        r.lp_draft = (draft_id >= 0 && draft_id < V) ? calc_lp(draft_id) : 0.0f;
        r.lp_residual = calc_lp(chosen_res);
        r.lp_full = calc_lp(chosen_full);
        r.pad = 0.0f;
        out[b] = r;
    }
}

inline void launch_ink_batch_verify_onehot_fast(
    const float* d_logits, int V, int B,
    const SlotSampleParams* d_params, const int* d_draft_ids,
    SampleFastScratch* d_scratch, int* d_tmp_id, float* d_tmp_lp,
    BatchVerifyRowOut* d_out, cudaStream_t st
) {
    if (B <= 0 || B > kSampleMaxB || d_scratch == nullptr) return;
    dim3 g2(kSampleBlks, B, 1);
    ink_sample_p1_max<<<g2, 256, 0, st>>>(d_logits, V, d_scratch);
    ink_sample_p2_sum_h12<<<g2, 256, 0, st>>>(d_logits, V, d_params, d_scratch);
    ink_sample_p3_h12_lo<<<g2, 256, 0, st>>>(d_logits, V, d_params, d_scratch, d_tmp_id, d_tmp_lp);
    ink_mtp_verify_p4a_sum<<<g2, 256, 0, st>>>(d_logits, V, d_params, d_scratch);
    ink_batch_verify_p4b_sample<<<g2, 256, 0, st>>>(
        d_logits, V, d_params, d_draft_ids, d_scratch, d_out);
}

// 5c. Exact Stochastic DSpark Draft Logits + In-Place Normalized q_draft Sampler (100% GPU, CUDA-Graphed!)
__global__ void __launch_bounds__(256) ink_dsp_vocab_fp8_logits(
    const uint16_t* __restrict__ base,
    const uint16_t* __restrict__ latent,
    const __nv_fp8_e4m3* __restrict__ fold_fp8,
    const float* __restrict__ fold_scales,
    const uint16_t* __restrict__ fbias,
    int nv,
    float* __restrict__ out_logits
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint4 lv = *reinterpret_cast<const uint4*>(latent + (lane << 3));
    const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
    float2 lf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) lf[j] = __bfloat1622float2(l2[j]);
    const int stride = gridDim.x * 8;
    for (int v = blockIdx.x * 8 + warp; v < nv; v += stride) {
        const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(fold_fp8 + static_cast<size_t>(v) * 256 + (lane << 3)));
        const uint16_t* fp8x2 = reinterpret_cast<const uint16_t*>(&w2);
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(fp8x2[j]), __NV_E4M3)));
            s = fmaf(lf[j].x, wf.x, s);
            s = fmaf(lf[j].y, wf.y, s);
        }
        s = ink_wsum(s);
        if (lane == 0) {
            const float b = ink_bfr(s * __ldg(fold_scales + v) + ink_bf(__ldg(fbias + v)));
            const float x = ink_bfr(ink_bf(__ldg(base + v)) + b);
            out_logits[v] = 30.0f * tanhf(x * (1.0f / 30.0f));
        }
    }
}

__global__ void __launch_bounds__(256) ink_dsp_vocab_bf16_logits(
    const uint16_t* __restrict__ base,
    const uint16_t* __restrict__ latent,
    const uint16_t* __restrict__ fold_bf16,
    const uint16_t* __restrict__ fbias,
    int nv,
    float* __restrict__ out_logits
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint4 lv = *reinterpret_cast<const uint4*>(latent + (lane << 3));
    const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
    float2 lf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) lf[j] = __bfloat1622float2(l2[j]);
    const int stride = gridDim.x * 8;
    for (int v = blockIdx.x * 8 + warp; v < nv; v += stride) {
        const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(fold_bf16 + static_cast<size_t>(v) * 256 + (lane << 3)));
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __bfloat1622float2(w2[j]);
            s = fmaf(lf[j].x, wf.x, s);
            s = fmaf(lf[j].y, wf.y, s);
        }
        s = ink_wsum(s);
        if (lane == 0) {
            const float b = ink_bfr(s + ink_bf(__ldg(fbias + v)));
            const float x = ink_bfr(ink_bf(__ldg(base + v)) + b);
            out_logits[v] = 30.0f * tanhf(x * (1.0f / 30.0f));
        }
    }
}

// Single-CTA (1024 threads) exact stochastic draft sampler over L2-resident V_hot <= 32768 logits!
// Normalizes `q_row[0..nv-1]` IN-PLACE into a valid probability distribution (sum == 1.0), samples `h ~ q`,
// and writes full token ID into `d_walk[step_s + 1]` and `q(h)` into `d_q_tok[step_s]`.
__global__ void __launch_bounds__(1024) ink_dsp_draft_sample_q(
    float* __restrict__ q_row,
    int nv,
    const SlotSampleParams* __restrict__ params,
    int step_s,
    const int* __restrict__ hot_ids,
    int* __restrict__ d_walk,
    float* __restrict__ d_q_tok,
    float* __restrict__ d_q_max = nullptr
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const SlotSampleParams p = params[step_s];

    __shared__ float s_wval[32];
    __shared__ int s_wid[32];
    __shared__ double s_wsum[32];
    __shared__ float s_hist[256];
    __shared__ float s_max_l;
    __shared__ int s_argmax;
    __shared__ int s_cut_bin;
    __shared__ double s_nuc_sum;
    __shared__ int s_chosen;

    // Pass 1: Max logit + argmax
    float mv = -INFINITY;
    int mi = 0x7fffffff;
    for (int v = tid; v < nv; v += 1024) {
        const float lv = q_row[v];
        if (lv > mv || (lv == mv && v < mi)) { mv = lv; mi = v; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if (lane == 0) { s_wval[warp] = mv; s_wid[warp] = mi; }
    __syncthreads();
    if (warp == 0) {
        mv = s_wval[lane];
        mi = s_wid[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) { s_max_l = mv; s_argmax = (mi == 0x7fffffff) ? 0 : mi; }
    }
    if (tid < 256) s_hist[tid] = 0.0f;
    __syncthreads();

    const float max_l = s_max_l;
    const int argmax_h = s_argmax;
    if (p.temp <= 1e-5f) {
        for (int v = tid; v < nv; v += 1024) q_row[v] = (v == argmax_h) ? 1.0f : 0.0f;
        if (tid == 0) {
            d_walk[step_s + 1] = hot_ids ? hot_ids[argmax_h] : argmax_h;
            d_q_tok[step_s] = 1.0f;
            if (d_q_max) d_q_max[step_s] = 1.0f;
        }
        return;
    }

    const float inv_t = 1.0f / p.temp;
    const bool do_top_p = (p.top_p < 0.9999f);

    // Pass 2: Total exp sum + 256-bin mass histogram (0.0625-nat bins over [0..16] nats)
    double th_sum = 0.0;
    for (int v = tid; v < nv; v += 1024) {
        const float d = (q_row[v] - max_l) * inv_t;
        const float e = (d > -88.0f) ? expf(d) : 0.0f;
        th_sum += static_cast<double>(e);
        if (do_top_p && e > 1e-12f) {
            int bin = static_cast<int>(-d * 16.0f);
            if (bin < 0) bin = 0;
            if (bin > 255) bin = 255;
            atomicAdd(&s_hist[bin], e);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) th_sum += __shfl_xor_sync(0xffffffffu, th_sum, o);
    if (lane == 0) s_wsum[warp] = th_sum;
    __syncthreads();
    if (warp == 0) {
        double vs = s_wsum[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) vs += __shfl_xor_sync(0xffffffffu, vs, o);
        if (lane == 0) {
            int cut = 255;
            if (do_top_p && vs > 0.0) {
                const double target = static_cast<double>(p.top_p) * vs;
                double acc = 0.0;
                for (int b = 0; b < 256; ++b) {
                    acc += static_cast<double>(s_hist[b]);
                    if (acc >= target) { cut = b; break; }
                }
            }
            s_cut_bin = cut;
        }
    }
    __syncthreads();

    // Pass 3: Exact nucleus sum + Gumbel-max sample over bin <= s_cut_bin
    const int cut_bin = s_cut_bin;
    double th_nuc = 0.0;
    float best_g = -INFINITY;
    int best_i = 0x7fffffff;
    for (int v = tid; v < nv; v += 1024) {
        const float d = (q_row[v] - max_l) * inv_t;
        int bin = static_cast<int>(-d * 16.0f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        const bool in_nuc = (!do_top_p) || (bin <= cut_bin) || (v == argmax_h);
        if (in_nuc) {
            const float e = (d > -88.0f) ? expf(d) : 0.0f;
            th_nuc += static_cast<double>(e);
            const float g = d - logf(-logf(ink_race_uniform(p.seed, p.pos, static_cast<uint32_t>(v))));
            if (g > best_g || (g == best_g && v < best_i)) { best_g = g; best_i = v; }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        th_nuc += __shfl_xor_sync(0xffffffffu, th_nuc, o);
        const float og = __shfl_xor_sync(0xffffffffu, best_g, o);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
        if (og > best_g || (og == best_g && oi < best_i)) { best_g = og; best_i = oi; }
    }
    if (lane == 0) { s_wsum[warp] = th_nuc; s_wval[warp] = best_g; s_wid[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        double vn = s_wsum[lane];
        float bg = s_wval[lane];
        int bi = s_wid[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            vn += __shfl_xor_sync(0xffffffffu, vn, o);
            const float og = __shfl_xor_sync(0xffffffffu, bg, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (og > bg || (og == bg && oi < bi)) { bg = og; bi = oi; }
        }
        if (lane == 0) {
            s_nuc_sum = (vn > 0.0) ? vn : 1.0;
            s_chosen = (bi == 0x7fffffff) ? argmax_h : bi;
        }
    }
    __syncthreads();

    // Pass 4: Normalize q_row[0..nv-1] in-place so sum(q) == 1.0 exactly
    const double inv_nuc = 1.0 / s_nuc_sum;
    const int chosen_h = s_chosen;
    for (int v = tid; v < nv; v += 1024) {
        const float d = (q_row[v] - max_l) * inv_t;
        int bin = static_cast<int>(-d * 16.0f);
        if (bin < 0) bin = 0;
        if (bin > 255) bin = 255;
        const bool in_nuc = (!do_top_p) || (bin <= cut_bin) || (v == argmax_h);
        float qv = 0.0f;
        if (in_nuc && d > -88.0f) {
            qv = static_cast<float>(exp(static_cast<double>(d)) * inv_nuc);
        }
        q_row[v] = qv;
    }
    __syncthreads();
    if (tid == 0) {
        d_walk[step_s + 1] = hot_ids ? hot_ids[chosen_h] : chosen_h;
        d_q_tok[step_s] = q_row[chosen_h];
        if (d_q_max) d_q_max[step_s] = static_cast<float>(inv_nuc);
    }
}

// =================================================================================================
// 6. Vectorized uint4 Relative Bias Table (128 threads x 8 cols = 1024 exact, 16-byte stores!)
// =================================================================================================
__global__ void __launch_bounds__(128) ink_rel_table_fast(
    const uint16_t* __restrict__ rel,   // [rows*48, 16] BF16
    const uint16_t* __restrict__ proj,  // [16, 1024] BF16
    uint16_t* __restrict__ tab          // [rows*48, 1024] BF16
) {
    const size_t rh = blockIdx.x;
    const int d0 = threadIdx.x << 3;  // 0, 8, ..., 1016
    // Prefetch first proj row before waiting on prepRow!
    uint4 pv0 = __ldg(reinterpret_cast<const uint4*>(proj + d0));
    ink_pdl_wait();
    const uint4 rv0 = *reinterpret_cast<const uint4*>(rel + rh * 16);
    const uint4 rv1 = *reinterpret_cast<const uint4*>(rel + rh * 16 + 8);
    const __nv_bfloat162* r2_0 = reinterpret_cast<const __nv_bfloat162*>(&rv0);
    const __nv_bfloat162* r2_1 = reinterpret_cast<const __nv_bfloat162*>(&rv1);
    float r[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f0 = __bfloat1622float2(r2_0[j]);
        const float2 f1 = __bfloat1622float2(r2_1[j]);
        r[2 * j] = f0.x; r[2 * j + 1] = f0.y;
        r[8 + 2 * j] = f1.x; r[8 + 2 * j + 1] = f1.y;
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float rj = r[j];
        const uint4 pv = (j == 0) ? pv0 : __ldg(reinterpret_cast<const uint4*>(proj + j * 1024 + d0));
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pv);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 pf = __bfloat1622float2(p2[q]);
            acc[2 * q]     = fmaf(rj, pf.x, acc[2 * q]);
            acc[2 * q + 1] = fmaf(rj, pf.y, acc[2 * q + 1]);
        }
    }
    ink_pdl_trigger();
    ink_store8_bf16(tab + rh * 1024 + d0, acc);
}

// 4-way split ink_rel_table_fast for M <= 2 (192 CTAs x 32t -> fills all 188 SMs, 0 diffs, +33.3% Cold-L2!)
__global__ void __launch_bounds__(32) ink_rel_table_fast_s4(
    const uint16_t* __restrict__ rel,
    const uint16_t* __restrict__ proj,
    uint16_t* __restrict__ tab
) {
    const size_t rh = blockIdx.x >> 2;
    const int sp = blockIdx.x & 3;
    const int d0 = (sp * 32 + threadIdx.x) << 3;
    uint4 pv0 = __ldg(reinterpret_cast<const uint4*>(proj + d0));
    ink_pdl_wait();
    const uint4 rv0 = *reinterpret_cast<const uint4*>(rel + rh * 16);
    const uint4 rv1 = *reinterpret_cast<const uint4*>(rel + rh * 16 + 8);
    const __nv_bfloat162* r2_0 = reinterpret_cast<const __nv_bfloat162*>(&rv0);
    const __nv_bfloat162* r2_1 = reinterpret_cast<const __nv_bfloat162*>(&rv1);
    float r[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f0 = __bfloat1622float2(r2_0[j]);
        const float2 f1 = __bfloat1622float2(r2_1[j]);
        r[2 * j] = f0.x; r[2 * j + 1] = f0.y;
        r[8 + 2 * j] = f1.x; r[8 + 2 * j + 1] = f1.y;
    }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float rj = r[j];
        const uint4 pv = (j == 0) ? pv0 : __ldg(reinterpret_cast<const uint4*>(proj + j * 1024 + d0));
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pv);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 pf = __bfloat1622float2(p2[q]);
            acc[2 * q]     = fmaf(rj, pf.x, acc[2 * q]);
            acc[2 * q + 1] = fmaf(rj, pf.y, acc[2 * q + 1]);
        }
    }
    ink_pdl_trigger();
    ink_store8_bf16(tab + rh * 1024 + d0, acc);
}

// =================================================================================================
// 7. 4-Warp Tensor Core m16n8k16 + ds41d Change 152 QKPV Single-Launch SWA Decode Attention!
//    - Replaces 75%-idle tf_ink2_attn + separate tf_ink2_merge on all 40 local layers (rows <= 16)!
//    - ALL 4 warps active (each handles 16 of every 64-key tile via m16n8k16 BF16 Tensor Cores).
//    - Last split CTA for (row, kvh) resets counts[row*8+kvh]=0, folds partials via __ldcg from L2,
//      applies learned sink + sigmoid(gate), and writes d_att_out in ONE launch (CUDA-Graph safe!).
//    Grid: (rows, 8, n_splits), Block: 128
// =================================================================================================
#ifndef INKD_ELASTIC_SWA_DESC_DEFINED
#define INKD_ELASTIC_SWA_DESC_DEFINED
struct ElasticSlotSwaDesc {
    uint16_t* kc;
    uint16_t* vc;
};
#endif

__global__ void __launch_bounds__(128, 4) ink_swa_attn_decode_qkpv(
    const uint16_t* __restrict__ q_prep,    // [rows, 48, 128] BF16
    const uint16_t* __restrict__ kc,        // [num_slots, 8, ring, 128] BF16
    const uint16_t* __restrict__ vc,
    const uint16_t* __restrict__ rel_tab,   // [rows * 48, 1024] BF16
    const InkSeg* __restrict__ segs,
    const int* __restrict__ rpos,
    const int* __restrict__ rseg,
    const uint16_t* __restrict__ sink,      // [rows * 48] BF16
    const uint16_t* __restrict__ gate,      // [rows * 48, 128] BF16
    float* __restrict__ part_o,             // [rows * 48 * n_splits, 128]
    float2* __restrict__ part_ml,           // [rows * 48 * n_splits]
    unsigned int* __restrict__ counts,      // [rows * 8], zeroed before & left zeroed after!
    uint16_t* __restrict__ out,             // [rows, 48, 128] BF16
    int ring,
    int window,
    int n_splits,
    float scale,
    const ElasticSlotSwaDesc* __restrict__ elastic_swa = nullptr,
    const int* __restrict__ rslot = nullptr
) {
    constexpr int kPad = 136;
    constexpr float kLog2e = 1.4426950408889634f;
    const int row = blockIdx.x;
    const int kvh = blockIdx.y;
    const int split_id = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int pos = rpos[row];
    const int lo = max(0, pos - window + 1);
    const int total_keys = pos - lo + 1;
    const int chunk = (total_keys + n_splits - 1) / n_splits;
    const int k_begin = lo + split_id * chunk;
    const int k_end = min(pos + 1, k_begin + chunk);

    const InkSeg sg = segs[rseg[row]];
    const uint16_t* kc_use = kc;
    const uint16_t* vc_use = vc;
    size_t head_base = static_cast<size_t>(sg.off) + static_cast<size_t>(kvh) * ring * 128;
    if (elastic_swa != nullptr) {
        const int sl = rslot ? rslot[row] : 0;
        kc_use = elastic_swa[sl].kc;
        vc_use = elastic_swa[sl].vc;
        head_base = static_cast<size_t>(kvh) * ring * 128;
    }

    __shared__ union {
        uint16_t ks[32 * kPad];     // 8,704 B
        uint32_t vp[16 * kPad];     // 8,704 B (packed pairs -> zero bank conflicts!)
    } s_kv;
    __shared__ float s_sc[6][32];
    __shared__ uint16_t s_p16[6][32];
    __shared__ float s_alpha[6];
    __shared__ float s_m[6];
    __shared__ float s_l[6];
    __shared__ int is_last;

    ink_pdl_wait();
    if (k_begin < k_end) {
        if (threadIdx.x < 6) {
            s_m[threadIdx.x] = -INFINITY;
            s_l[threadIdx.x] = 0.0f;
        }
        const size_t rh_g = static_cast<size_t>(row) * 48 + kvh * 6 + g;
        uint32_t qa[8][2];
        if (g < 6) {
            const uint16_t* qrow = q_prep + rh_g * 128;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(qrow + 16 * k + 2 * t);
                qa[k][0] = src[0];
                qa[k][1] = src[4];
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) qa[k][0] = qa[k][1] = 0u;
        }
        const uint16_t* rt = (g < 6) ? (rel_tab + rh_g * 1024) : nullptr;

        float acc[4][2];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = 0.0f;
        const int d_base = warp * 32;

        for (int kt = k_begin; kt < k_end; kt += 32) {
            const int n_cur = min(32, k_end - kt);
            for (int e = threadIdx.x; e < 32 * 16; e += 128) {
                const int j = e >> 4;
                const int c8 = (e & 15) << 3;
                if (j < n_cur) {
                    const size_t at = head_base + static_cast<size_t>((kt + j) % ring) * 128 + c8;
                    *reinterpret_cast<uint4*>(s_kv.ks + j * kPad + c8) = *reinterpret_cast<const uint4*>(kc_use + at);
                } else {
                    *reinterpret_cast<uint4*>(s_kv.ks + j * kPad + c8) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            const int w_k0 = warp * 8;
            float sc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (w_k0 < n_cur) {
                const uint16_t* krow = s_kv.ks + (w_k0 + g) * kPad + 2 * t;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + 16 * k);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 16 * k + 8);
                    ink_mma_m16n8k16_bf16(sc4, qa[k][0], 0u, qa[k][1], 0u, b0, b1);
                }
            }
            if (g < 6) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int j = w_k0 + 2 * t + e;
                    const bool live = (j < n_cur);
                    const int d = pos - (kt + j);
                    const float bias = (live && d < 1024) ? ink_bf(rt[d]) : 0.0f;
                    s_sc[g][j] = live ? (sc4[e] * scale + bias) * kLog2e : -INFINITY;
                }
            }
            __syncthreads();

            if (warp < 3) {
#pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    const int h = warp + hi * 3;
                    const float s = s_sc[h][lane];
                    float mx = s;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    const float m_old = s_m[h];
                    const float mn = fmaxf(m_old, mx);
                    const float mu = (mn == -INFINITY) ? 0.0f : mn;
                    const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - mu);
                    const float pf = (s == -INFINITY) ? 0.0f : exp2f(s - mu);
                    const uint16_t pb = __bfloat16_as_ushort(__float2bfloat16_rn(pf));
                    s_p16[h][lane] = pb;
                    float ls = ink_bf(pb);
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, o);
                    if (lane == 0) {
                        s_alpha[h] = a;
                        s_m[h] = mn;
                        s_l[h] = s_l[h] * a + ls;
                    }
                }
            }

            for (int e = threadIdx.x; e < 16 * 16; e += 128) {
                const int jp = e >> 4;
                const int c8 = (e & 15) << 3;
                const int j0 = jp * 2;
                const int j1 = j0 + 1;
                uint4 v0 = (j0 < n_cur) ? *reinterpret_cast<const uint4*>(vc_use + head_base + static_cast<size_t>((kt + j0) % ring) * 128 + c8) : make_uint4(0u, 0u, 0u, 0u);
                uint4 v1 = (j1 < n_cur) ? *reinterpret_cast<const uint4*>(vc_use + head_base + static_cast<size_t>((kt + j1) % ring) * 128 + c8) : make_uint4(0u, 0u, 0u, 0u);
                const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&v0);
                const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&v1);
                uint32_t* dst = s_kv.vp + jp * kPad + c8;
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    ink_pack2_u16(p0[0], p1[0]), ink_pack2_u16(p0[1], p1[1]),
                    ink_pack2_u16(p0[2], p1[2]), ink_pack2_u16(p0[3], p1[3]));
                *reinterpret_cast<uint4*>(dst + 4) = make_uint4(
                    ink_pack2_u16(p0[4], p1[4]), ink_pack2_u16(p0[5], p1[5]),
                    ink_pack2_u16(p0[6], p1[6]), ink_pack2_u16(p0[7], p1[7]));
            }
            __syncthreads();

            const float a = (g < 6) ? s_alpha[g] : 0.0f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc[n][0] *= a;
                acc[n][1] *= a;
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t pa0 = 0u, pa2 = 0u;
                if (g < 6) {
                    pa0 = *reinterpret_cast<const uint32_t*>(&s_p16[g][kk * 16 + 2 * t]);
                    pa2 = *reinterpret_cast<const uint32_t*>(&s_p16[g][kk * 16 + 8 + 2 * t]);
                }
                const uint32_t* vp0 = s_kv.vp + (kk * 8 + t) * kPad + d_base + g;
                const uint32_t* vp1 = s_kv.vp + (kk * 8 + 4 + t) * kPad + d_base + g;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint32_t b0 = vp0[8 * n];
                    const uint32_t b1 = vp1[8 * n];
                    float d4[4] = {acc[n][0], acc[n][1], 0.0f, 0.0f};
                    ink_mma_m16n8k16_bf16(d4, pa0, 0u, pa2, 0u, b0, b1);
                    acc[n][0] = d4[0];
                    acc[n][1] = d4[1];
                }
            }
            __syncthreads();
        }

        if (g < 6) {
            const size_t at = rh_g * n_splits + split_id;
            float* po = part_o + at * 128 + d_base;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                po[8 * n + 2 * t]     = acc[n][0];
                po[8 * n + 2 * t + 1] = acc[n][1];
            }
            if (warp == 0 && t == 0) {
                part_ml[at] = make_float2(s_m[g], s_l[g]);
            }
        }
    } else {
        const int d = threadIdx.x;
        for (int m = 0; m < 6; ++m) {
            const size_t rh = static_cast<size_t>(row) * 48 + kvh * 6 + m;
            const size_t at = rh * n_splits + split_id;
            if (d == 0) part_ml[at] = make_float2(-INFINITY, 0.0f);
            part_o[at * 128 + d] = 0.0f;
        }
    }

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int done = atomicAdd(&counts[row * 8 + kvh], 1u) + 1u;
        is_last = (done == static_cast<unsigned int>(n_splits)) ? 1 : 0;
        if (is_last) counts[row * 8 + kvh] = 0u;
    }
    __syncthreads();
    if (!is_last) return;

    ink_pdl_trigger();
    const int d = threadIdx.x;
    for (int m = 0; m < 6; ++m) {
        const size_t rh = static_cast<size_t>(row) * 48 + kvh * 6 + m;
        float mm = -INFINITY, ll = 0.0f, oo = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const size_t at = rh * n_splits + s;
            const float2 ml = __ldcg(&part_ml[at]);
            if (ml.x == -INFINITY) continue;
            const float mn = fmaxf(mm, ml.x);
            const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
            const float b = exp2f(ml.x - mn);
            ll = ll * a + ml.y * b;
            oo = oo * a + __ldcg(&part_o[at * 128 + d]) * b;
            mm = mn;
        }
        const float sk = ink_bf(sink[rh]) * kLog2e;
        const float mf = fmaxf(mm, sk);
        const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mf);
        const float y = oo * a / (ll * a + exp2f(sk - mf));
        const float gv = ink_bf(gate[rh * 128 + d]);
        out[rh * 128 + d] = __bfloat16_as_ushort(__float2bfloat16_rn(y * (1.0f / (1.0f + expf(-gv)))));
    }
}

// 8b. 48-CTA QKPV Parallel Markov RNN Step (replaces 1-CTA 75.5us tf_ink2_dsp_rnn -> ~4us, 100% BIT-EXACT!):
//     - Grid: (48, 1, 1), Block: 256 (8 warps/CTA -> 16 rows/CTA = 768 rows total across 48 SMs!).
//     - Preserves exact lane summation order & warp_sum -> bit-for-bit identical to tf_ink2_dsp_rnn!
//     - Uses existing L2-hot d_mtp_po (3 KB of 1.5 MiB) & d_mtp_qkpv_counts[0] -> ZERO extra VRAM!
__global__ void __launch_bounds__(256) ink_dsp_rnn_qkpv(
    const float* __restrict__ ctx,      // [3*R]
    const uint16_t* __restrict__ W,     // [3*R, ld]
    const uint16_t* __restrict__ w1,    // [V, R]
    const int* __restrict__ walk,
    int j,
    uint16_t* __restrict__ state,       // [R]
    uint16_t* __restrict__ latent,      // [R]
    float* __restrict__ raw_buf,        // [3*R] scratch (d_mtp_po)
    unsigned int* __restrict__ counter, // &d_mtp_qkpv_counts[0], zeroed before & left zeroed after!
    int R, int C
) {
    __shared__ float in[512];
    __shared__ int is_last;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    ink_pdl_wait();
    const size_t prev = static_cast<size_t>(walk[j]);
    if (tid < R) {
        in[tid] = ink_bf(state[tid]);
        in[R + tid] = ink_bf(__ldg(w1 + prev * R + tid));
    }
    __syncthreads();

    const int ld = 2 * R + 2 * C;
    const int n_out = 3 * R;
    const int o_base = blockIdx.x * 16;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int o = o_base + it * 8 + warp;
        if (o < n_out) {
            const uint16_t* wr = W + static_cast<size_t>(o) * ld;
            float s = 0.0f;
            for (int k = lane; k < 2 * R; k += 32) {
                s += ink_bf(__ldg(wr + k)) * in[k];
            }
            s = ink_wsum(s);
            if (lane == 0) raw_buf[o] = s + ctx[o];
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        unsigned int done = atomicAdd(counter, 1u) + 1u;
        is_last = (done == gridDim.x) ? 1 : 0;
        if (is_last) *counter = 0u;
    }
    __syncthreads();
    if (!is_last) return;

    ink_pdl_trigger();
    if (tid < R) {
        const float r0 = __ldcg(&raw_buf[tid]);
        const float r1 = __ldcg(&raw_buf[R + tid]);
        const float r2 = __ldcg(&raw_buf[2 * R + tid]);
        const float gate = ink_bfr(1.0f / (1.0f + expf(-ink_bfr(r0))));
        const float cand = ink_bfr(tanhf(ink_bfr(r1)));
        const float keep = ink_bfr(gate * in[tid]);
        const float upd  = ink_bfr(ink_bfr(1.0f - gate) * cand);
        state[tid]  = __bfloat16_as_ushort(__float2bfloat16_rn(keep + upd));
        latent[tid] = __bfloat16_as_ushort(__float2bfloat16_rn(tanhf(ink_bfr(r2))));
    }
}

// =================================================================================================
// 8. 3x16-Query 4-Warp Tensor Core m16n8k16 + QKPV Single-Launch MTP Drafter Attention (T=8)!
//    - Replaces scalar tf_ink2_dsp_attn + tf_ink2_dsp_merge (4.69 ms/draft -> ~0.15 ms/draft!!).
//    - nq = T * 6 = 48 = 3 x 16 exact -> 100% MMA lane utilization across all 3 q_blks x 8 kv_heads!
//    - kc/vc layout: [ring, hk=8, 128] BF16 (matches tf_ink2_dsp_qk!).
//    Grid: (n_splits, hk=8, 3), Block: 128
// =================================================================================================
__global__ void __launch_bounds__(128) ink_dsp_attn_tc_qkpv(
    const uint16_t* __restrict__ q,         // [T=8, hq=48, 128] BF16
    const uint16_t* __restrict__ kc,        // [ring, hk=8, 128] BF16
    const uint16_t* __restrict__ vc,        // [ring, hk=8, 128] BF16
    float* __restrict__ po,                 // [n_splits, T * hq, 128]
    float* __restrict__ pml,                // [n_splits, T * hq, 2]
    unsigned int* __restrict__ counts,      // [hk * 3], zeroed before & left zeroed after!
    uint16_t* __restrict__ out,             // [T, hq, 128] BF16
    int T, int hq, int hk, int ring, int lo, int hi, int n_splits, float scale,
    const int* __restrict__ d_pos0 = nullptr,
    int swa_win = 0
) {
    constexpr int kPad = 136;
    constexpr float kLog2e = 1.4426950408889634f;
    const int split_id = blockIdx.x;
    const int kvh = blockIdx.y;
    const int q_blk = blockIdx.z;  // 0, 1, 2 (16 queries each)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    const int grp = hq / hk;   // 6
    const int nq = T * grp;    // 48
    const int nqt = T * hq;    // 384
    const int q0 = q_blk * 16;

    int eff_lo = lo;
    int eff_hi = hi;
    if (d_pos0) {
        const int pos0 = *d_pos0;
        eff_hi = pos0 + T - 1;
        eff_lo = (swa_win > 0) ? max(0, eff_hi - swa_win + 1) : 0;
    }

    const int total_keys = eff_hi - eff_lo + 1;
    const int chunk = (total_keys + n_splits - 1) / n_splits;
    const int k_begin = eff_lo + split_id * chunk;
    const int k_end = min(eff_hi + 1, k_begin + chunk);

    __shared__ union {
        struct {
            uint16_t ks[64 * kPad];
            uint16_t vs[64 * kPad];
        } kv;
        struct {
            float wo[4][16][128];
            float wm[4][16];
            float wl[4][16];
        } fold;
    } sm;
    __shared__ int is_last;

    ink_pdl_wait();
    if (k_begin < k_end) {
        const int qi0 = q0 + g;
        const int qi1 = q0 + g + 8;
        const bool ok0 = (qi0 < nq);
        const bool ok1 = (qi1 < nq);
        const size_t rh0 = ok0 ? (static_cast<size_t>(qi0 / grp) * hq + kvh * grp + (qi0 % grp)) : 0;
        const size_t rh1 = ok1 ? (static_cast<size_t>(qi1 / grp) * hq + kvh * grp + (qi1 % grp)) : 0;

        uint32_t qa[8][4];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (ok0) {
                const uint32_t* s0 = reinterpret_cast<const uint32_t*>(q + rh0 * 128 + 16 * k + 2 * t);
                qa[k][0] = s0[0]; qa[k][2] = s0[4];
            } else {
                qa[k][0] = qa[k][2] = 0u;
            }
            if (ok1) {
                const uint32_t* s1 = reinterpret_cast<const uint32_t*>(q + rh1 * 128 + 16 * k + 2 * t);
                qa[k][1] = s1[0]; qa[k][3] = s1[4];
            } else {
                qa[k][1] = qa[k][3] = 0u;
            }
        }

        float acc[16][4];
#pragma unroll
        for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        float m_run[2] = {-INFINITY, -INFINITY};
        float l_run[2] = {0.0f, 0.0f};
        const float sc_l2 = scale * kLog2e;

        for (int kt = k_begin; kt < k_end; kt += 64) {
            const int n_cur = min(64, k_end - kt);
            for (int e = threadIdx.x; e < 64 * 16; e += 128) {
                const int j = e >> 4;
                const int c8 = (e & 15) << 3;
                if (j < n_cur) {
                    const size_t at = (static_cast<size_t>((kt + j) % ring) * hk + kvh) * 128 + c8;
                    *reinterpret_cast<uint4*>(sm.kv.ks + j * kPad + c8) = *reinterpret_cast<const uint4*>(kc + at);
                    *reinterpret_cast<uint4*>(sm.kv.vs + j * kPad + c8) = *reinterpret_cast<const uint4*>(vc + at);
                } else {
                    *reinterpret_cast<uint4*>(sm.kv.ks + j * kPad + c8) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(sm.kv.vs + j * kPad + c8) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            const int w_k0 = warp * 16;
            if (w_k0 < n_cur) {
                float sc[2][4];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                    const uint16_t* krow = sm.kv.ks + (w_k0 + 8 * j + g) * kPad + 2 * t;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + 16 * k);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 16 * k + 8);
                        ink_mma_m16n8k16_bf16(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b0, b1);
                    }
                }
                float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const int k_idx = w_k0 + 8 * j + 2 * t + (e & 1);
                        const bool live = (i == 0 ? ok0 : ok1) && (k_idx < n_cur);
                        sc[j][e] = live ? (sc[j][e] * sc_l2) : -INFINITY;
                        mx[i] = fmaxf(mx[i], sc[j][e]);
                    }
                }
                float alpha[2], mu[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                    mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
                    const float mn = fmaxf(m_run[i], mx[i]);
                    mu[i] = (mn == -INFINITY) ? 0.0f : mn;
                    alpha[i] = (m_run[i] == -INFINITY) ? 0.0f : exp2f(m_run[i] - mu[i]);
                    m_run[i] = mn;
                    l_run[i] *= alpha[i];
                }
                uint16_t p16[2][4];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int i = e >> 1;
                        const float pf = (sc[j][e] == -INFINITY) ? 0.0f : exp2f(sc[j][e] - mu[i]);
                        p16[j][e] = __bfloat16_as_ushort(__float2bfloat16_rn(pf));
                        l_run[i] += ink_bf(p16[j][e]);
                    }
                }
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    acc[n][0] *= alpha[0]; acc[n][1] *= alpha[0];
                    acc[n][2] *= alpha[1]; acc[n][3] *= alpha[1];
                }
                const uint32_t pa0 = ink_pack2_u16(p16[0][0], p16[0][1]);
                const uint32_t pa1 = ink_pack2_u16(p16[0][2], p16[0][3]);
                const uint32_t pa2 = ink_pack2_u16(p16[1][0], p16[1][1]);
                const uint32_t pa3 = ink_pack2_u16(p16[1][2], p16[1][3]);
                const uint16_t* v0 = sm.kv.vs + (w_k0 + 2 * t) * kPad + g;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    const uint16_t* vp = v0 + 8 * n;
                    const uint32_t b0 = ink_pack2_u16(vp[0], vp[kPad]);
                    const uint32_t b1 = ink_pack2_u16(vp[8 * kPad], vp[9 * kPad]);
                    ink_mma_m16n8k16_bf16(acc[n], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            l_run[i] += __shfl_xor_sync(0xffffffffu, l_run[i], 1);
            l_run[i] += __shfl_xor_sync(0xffffffffu, l_run[i], 2);
        }
        if (t == 0) {
            sm.fold.wm[warp][g] = m_run[0];     sm.fold.wl[warp][g] = l_run[0];
            sm.fold.wm[warp][g + 8] = m_run[1]; sm.fold.wl[warp][g + 8] = l_run[1];
        }
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            sm.fold.wo[warp][g][8 * n + 2 * t]         = acc[n][0];
            sm.fold.wo[warp][g][8 * n + 2 * t + 1]     = acc[n][1];
            sm.fold.wo[warp][g + 8][8 * n + 2 * t]     = acc[n][2];
            sm.fold.wo[warp][g + 8][8 * n + 2 * t + 1] = acc[n][3];
        }
        __syncthreads();

        const int d = threadIdx.x;
        for (int i = 0; i < 16; ++i) {
            const int qi = q0 + i;
            if (qi >= nq) break;
            const size_t rh_local = static_cast<size_t>(qi / grp) * hq + kvh * grp + (qi % grp);
            const size_t slot = static_cast<size_t>(split_id) * nqt + rh_local;
            float mm = -INFINITY, ll = 0.0f, oo = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float mw = sm.fold.wm[w][i];
                if (mw == -INFINITY) continue;
                const float mn = fmaxf(mm, mw);
                const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
                const float b = exp2f(mw - mn);
                ll = ll * a + sm.fold.wl[w][i] * b;
                oo = oo * a + sm.fold.wo[w][i][d] * b;
                mm = mn;
            }
            po[slot * 128 + d] = oo;
            if (d == 0) {
                pml[slot * 2] = mm;
                pml[slot * 2 + 1] = ll;
            }
        }
    } else {
        const int d = threadIdx.x;
        for (int i = 0; i < 16; ++i) {
            const int qi = q0 + i;
            if (qi >= nq) break;
            const size_t rh_local = static_cast<size_t>(qi / grp) * hq + kvh * grp + (qi % grp);
            const size_t slot = static_cast<size_t>(split_id) * nqt + rh_local;
            po[slot * 128 + d] = 0.0f;
            if (d == 0) {
                pml[slot * 2] = -INFINITY;
                pml[slot * 2 + 1] = 0.0f;
            }
        }
    }

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int done = atomicAdd(&counts[kvh * 3 + q_blk], 1u) + 1u;
        is_last = (done == static_cast<unsigned int>(n_splits)) ? 1 : 0;
        if (is_last) counts[kvh * 3 + q_blk] = 0u;
    }
    __syncthreads();
    if (!is_last) return;

    ink_pdl_trigger();
    const int d = threadIdx.x;
    for (int i = 0; i < 16; ++i) {
        const int qi = q0 + i;
        if (qi >= nq) break;
        const size_t rh_local = static_cast<size_t>(qi / grp) * hq + kvh * grp + (qi % grp);
        float mm = -INFINITY, ll = 0.0f, oo = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const size_t slot = static_cast<size_t>(s) * nqt + rh_local;
            const float ms = __ldcg(&pml[slot * 2]);
            if (ms == -INFINITY) continue;
            const float ls = __ldcg(&pml[slot * 2 + 1]);
            const float mn = fmaxf(mm, ms);
            const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
            const float b = exp2f(ms - mn);
            ll = ll * a + ls * b;
            oo = oo * a + __ldcg(&po[slot * 128 + d]) * b;
            mm = mn;
        }
        out[rh_local * 128 + d] = __bfloat16_as_ushort(__float2bfloat16_rn(oo / ll));
    }
}

// =================================================================================================
// 9. ds41d Ch. 127 (4f10d8c): Async Blackwell L2 Cache Prefetch of Dense Weights
//    Uses cp.async.bulk.prefetch.L2.global (policy 1: normal, policy 2: L2::evict_last cache_hint).
//    Pure cache hint: zero register/SMEM pressure, non-blocking DRAM->L2 fill, 100% bit-exact!
// =================================================================================================
#ifndef INKD_L2_PREFETCH_RANGE_DEFINED
#define INKD_L2_PREFETCH_RANGE_DEFINED
struct L2PrefetchRange {
    const void* p;
    uint64_t bytes;
};
#endif

__global__ void __launch_bounds__(128) ink_l2_prefetch_kernel(
    const L2PrefetchRange* __restrict__ ranges, int count, int policy
) {
    constexpr uint64_t kChunk = 8192;
    uint64_t chunks = 0;
    for (int r = 0; r < count; ++r) {
        const uint64_t usable = ranges[r].bytes & ~15ull;
        chunks += (usable + kChunk - 1) / kChunk;
    }
    uint64_t pol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (policy == 2) {
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    }
#endif
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < chunks; i += stride) {
        uint64_t at = i;
        int r = 0;
        for (; r < count; ++r) {
            const uint64_t usable = ranges[r].bytes & ~15ull;
            const uint64_t c = (usable + kChunk - 1) / kChunk;
            if (at < c) break;
            at -= c;
        }
        if (r >= count) break;
        const uint64_t usable = ranges[r].bytes & ~15ull;
        const uint64_t off = at * kChunk;
        const uint64_t n = (usable - off < kChunk) ? (usable - off) : kChunk;
        if (n == 0) continue;
        const char* p = static_cast<const char*>(ranges[r].p) + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (policy == 2) {
            asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;"
                         :: "l"(p), "r"(static_cast<unsigned>(n)), "l"(pol) : "memory");
        } else {
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                         :: "l"(p), "r"(static_cast<unsigned>(n)) : "memory");
        }
#else
        (void)p;
        (void)n;
        (void)pol;
#endif
    }
}

inline cudaError_t launch_ink_l2_prefetch(
    const L2PrefetchRange* d_ranges, int count, int policy, int ctas, cudaStream_t st
) {
    if (!d_ranges || count < 1 || count > 64 || (policy != 1 && policy != 2) || ctas < 1 || ctas > 4096) {
        return cudaErrorInvalidValue;
    }
    ink_l2_prefetch_kernel<<<ctas, 128, 0, st>>>(d_ranges, count, policy);
    return cudaGetLastError();
}

// =================================================================================================
// 10. ds41d Ch. 83 (a439389): Single-CTA Decode GPU Route-Plan + Mapped-Memory Zero-Sleep Handoff
//     Computes exact first-appearance VRAM/RAM split, d_counts, d_items ({e, off, cnt}), and
//     d_std_members directly in VRAM for decode (rows <= 8, P <= 64), and writes a compact
//     host-mapped MappedRoutePacket with system-scope release store of ready_seq so the CPU
//     spins with _mm_pause() (zero OS futex sleep, zero pick_stream D2H, zero d_meta_slab H2D!).
// =================================================================================================
#ifndef INKD_MAPPED_ROUTE_PACKET_DEFINED
#define INKD_MAPPED_ROUTE_PACKET_DEFINED
struct alignas(64) MappedRoutePacket {
    int pick[64];
    int nv;
    int nr;
    int nv_pairs;
    int nr_pairs;
    int max_bucket;
    int pad[3];
    int active_vram[64];
    int active_ram[64];
    int active_vram_cnt[64];
    int active_ram_cnt[64];
    uint64_t ready_seq;
};
#endif

__global__ void __launch_bounds__(64) ink_gpu_route_plan_decode(
    const int* __restrict__ d_pick,         // [P]
    const uint8_t* __restrict__ d_in_vram,  // [384] (1 if VRAM, 0 if RAM)
    int P,                                  // 1..64
    int* __restrict__ d_counts,             // [16]
    int* __restrict__ d_items,              // [3 * (nv + nr)]
    int* __restrict__ d_std_members,        // [P]
    MappedRoutePacket* __restrict__ d_pkt,  // cudaHostAllocMapped device alias (may be nullptr)
    uint64_t ready_seq
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ int s_pick[64];
    __shared__ uint8_t s_vram[64];
    __shared__ int s_item_off[64];
    __shared__ int s_w0[5];  // nv, nv_pairs, nr, nr_pairs, max_b for warp 0
    __shared__ int s_w1[5];  // nv, nv_pairs, nr, nr_pairs, max_b for warp 1

    const int raw_e = (tid < P) ? d_pick[tid] : -1;
    const bool valid = (tid < P) && (raw_e >= 0) && (raw_e < 384);
    s_pick[tid] = valid ? raw_e : -1;
    s_vram[tid] = valid ? d_in_vram[raw_e] : 0u;
    if (d_pkt && tid < P) {
        d_pkt->pick[tid] = raw_e;
    }
    __syncthreads();

    int is_first = 0, cnt = 0, rank = 0, first_j = -1;
    if (valid) {
        const int e = s_pick[tid];
        first_j = tid;
        for (int j = 0; j < P; ++j) {
            if (s_pick[j] == e) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank;
                ++cnt;
            }
        }
        is_first = (rank == 0) ? 1 : 0;
    }

    // 100% parallel 2-warp prefix scan for VRAM & RAM item indices, offsets, and max_bucket!
    const bool is_fv = (is_first != 0) && (s_vram[tid] != 0u);
    const bool is_fr = (is_first != 0) && (s_vram[tid] == 0u);
    int iv = is_fv ? 1 : 0;
    int cv = is_fv ? cnt : 0;
    int ir = is_fr ? 1 : 0;
    int cr = is_fr ? cnt : 0;
    int mb = is_first ? cnt : 1;

    int pv = iv, pcv = cv, pr = ir, pcr = cr;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        int tv = __shfl_up_sync(0xffffffffu, pv, o);
        int tcv = __shfl_up_sync(0xffffffffu, pcv, o);
        int tr = __shfl_up_sync(0xffffffffu, pr, o);
        int tcr = __shfl_up_sync(0xffffffffu, pcr, o);
        if (lane >= o) { pv += tv; pcv += tcv; pr += tr; pcr += tcr; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mb = max(mb, __shfl_xor_sync(0xffffffffu, mb, o));
    }
    if (lane == 31) {
        int* dst = (warp == 0) ? s_w0 : s_w1;
        dst[0] = pv; dst[1] = pcv; dst[2] = pr; dst[3] = pcr; dst[4] = mb;
    }
    __syncthreads();

    const int w_nv_add  = (warp == 1) ? s_w0[0] : 0;
    const int w_nvp_add = (warp == 1) ? s_w0[1] : 0;
    const int w_nr_add  = (warp == 1) ? s_w0[2] : 0;
    const int w_nrp_add = (warp == 1) ? s_w0[3] : 0;
    const int tot_nv    = s_w0[0] + s_w1[0];
    const int tot_nvp   = s_w0[1] + s_w1[1];
    const int tot_nr    = s_w0[2] + s_w1[2];
    const int tot_nrp   = s_w0[3] + s_w1[3];
    const int tot_mb    = max(s_w0[4], s_w1[4]);

    const int v_idx = (pv - iv) + w_nv_add;
    const int v_off = (pcv - cv) + w_nvp_add;
    const int r_idx = (pr - ir) + w_nr_add;
    const int r_off = tot_nvp + (pcr - cr) + w_nrp_add;

    if (is_first) {
        const int idx = is_fv ? v_idx : (tot_nv + r_idx);
        const int off = is_fv ? v_off : r_off;
        s_item_off[tid] = off;
        const int e = s_pick[tid];
        d_items[3 * idx + 0] = e;
        d_items[3 * idx + 1] = off;
        d_items[3 * idx + 2] = cnt;
        if (d_pkt) {
            if (is_fv) {
                d_pkt->active_vram[v_idx] = e;
                d_pkt->active_vram_cnt[v_idx] = cnt;
            } else {
                d_pkt->active_ram[r_idx] = e;
                d_pkt->active_ram_cnt[r_idx] = cnt;
            }
        }
    }
    __syncthreads();

    if (valid) {
        d_std_members[s_item_off[first_j] + rank] = tid;
    }

    if (tid == 0) {
        d_counts[0] = tot_nv;
        d_counts[1] = tot_nr;
        d_counts[2] = tot_nv + tot_nr;
        if (tot_nr > 0) d_counts[3] = tot_nr;
        d_counts[4] = tot_nvp;
        d_counts[5] = tot_nrp;
        if (d_pkt) {
            d_pkt->nv = tot_nv;
            d_pkt->nr = tot_nr;
            d_pkt->nv_pairs = tot_nvp;
            d_pkt->nr_pairs = tot_nrp;
            d_pkt->max_bucket = tot_mb;
        }
    }

    __syncthreads();
    if (d_pkt && tid == 0) {
        __threadfence_system();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const uint64_t flag_addr = __cvta_generic_to_global(&d_pkt->ready_seq);
        asm volatile("st.release.sys.global.u64 [%0], %1;"
                     :: "l"(flag_addr), "l"(ready_seq) : "memory");
#else
        *reinterpret_cast<volatile uint64_t*>(&d_pkt->ready_seq) = ready_seq;
#endif
    }
}

inline cudaError_t launch_ink_gpu_route_plan_decode(
    const int* d_pick, const uint8_t* d_in_vram, int P,
    int* d_counts, int* d_items, int* d_std_members,
    MappedRoutePacket* d_pkt, uint64_t ready_seq, cudaStream_t st
) {
    if (!d_pick || !d_in_vram || !d_counts || !d_items || !d_std_members || P <= 0 || P > 64) {
        return cudaErrorInvalidValue;
    }
    ink_gpu_route_plan_decode<<<1, 64, 0, st>>>(
        d_pick, d_in_vram, P, d_counts, d_items, d_std_members, d_pkt, ready_seq);
    return cudaGetLastError();
}

}  // namespace inkd
