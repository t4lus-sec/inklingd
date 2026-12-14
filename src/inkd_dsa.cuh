#pragma once
// Native Blackwell sm_120a Gate-2 DSA (GQA-8 Per-KV-Head r=32 LSE Lightning Indexer) + FP8 Global KV Cache Kernels!
// Architecture:
//   - Exclusively attached to Inkling-2-Small's 8 Global Attention layers {5, 11, 17, 23, 29, 35, 41, 47}.
//   - All 40 SWA local layers stay 100% untouched exact BF16 W=1024.
//   - Always keeps W_SINK=64 initial tokens + W_LOCAL=1024 exact local window (preserving 100% of rel_bias!)
//     + K_far (default 2048) per-KV-head top-ranked far keys from [W_SINK, pos - W_LOCAL].
//   - For short positions (pos < W_SINK + W_LOCAL + K_far), runs 100% exact dense attention with zero overhead.
#include <cstdint>
#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace inkd {

constexpr int kDsaR = 32;
constexpr int kDsaWSink = 64;
constexpr int kDsaWLocal = 1024;
constexpr float kDsaLog2e = 1.4426950408889634f;

__device__ __forceinline__ float dsa_bf(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}
__device__ __forceinline__ uint16_t dsa_tobf(float f) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}
__device__ __forceinline__ float dsa_wsum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float dsa_wmax(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ uint16_t dsa_float_to_ord16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(u >> 31)) | 0x80000000u;
    return static_cast<uint16_t>((u ^ mask) >> 16);
}
__device__ __forceinline__ float dsa_fp8_to_f32(__nv_fp8_e4m3 x) {
    return static_cast<float>(x);
}

// =================================================================================================
// 1. Global Layer Prep -> BF16 q_out/rel_out + Per-Vector FP8 E4M3 Global K/V Cache (4.06 GiB @ 256K!)
//    Grid: (rows, 48 + 8 + 8), Block: 32 (1 warp per head; bit-exact Q/rel prep vs tf_ink2_prep!)
// =================================================================================================
__global__ void ink_prep_global_fp8(
    const uint16_t* __restrict__ q_raw,
    const uint16_t* __restrict__ k_raw,
    const uint16_t* __restrict__ v_raw,
    const uint16_t* __restrict__ rel_raw,
    const uint16_t* __restrict__ q_scale,
    const uint16_t* __restrict__ rel_scale,
    const int* __restrict__ rpos,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ rel_out,
    __nv_fp8_e4m3* __restrict__ kc_fp8,
    half* __restrict__ kc_sf,
    __nv_fp8_e4m3* __restrict__ vc_fp8,
    half* __restrict__ vc_sf,
    int heads,
    int kv_heads,
    int ring,
    float qk_clip,
    float rel_clip,
    float floor_pos,
    float alpha,
    float eps
) {
    const int row = blockIdx.x;
    const int y = blockIdx.y;
    const int lane = threadIdx.x;
    const int pos = rpos[row];
    const float tau = 1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f));
    float x[4];

    if (y < heads) {
        const uint16_t* src = q_raw + (static_cast<size_t>(row) * heads + y) * 128;
        for (int i = 0; i < 4; ++i) x[i] = dsa_bf(src[lane * 4 + i]) * dsa_bf(q_scale[y * 128 + lane * 4 + i]);
        const float norm = sqrtf(dsa_wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
        const float f = fminf(qk_clip / (norm + 1e-6f), 1.0f);
        uint16_t* dst = q_out + (static_cast<size_t>(row) * heads + y) * 128;
        for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = dsa_tobf(dsa_bf(dsa_tobf(x[i] * f)) * tau);

        float r = (lane < 16) ? dsa_bf(rel_raw[(static_cast<size_t>(row) * heads + y) * 16 + lane]) *
                                    dsa_bf(rel_scale[y * 16 + lane])
                              : 0.0f;
        const float rnorm = sqrtf(dsa_wsum(r * r));
        r *= fminf(rel_clip / (rnorm + 1e-6f), 1.0f);
        if (lane < 16) {
            rel_out[(static_cast<size_t>(row) * heads + y) * 16 + lane] = dsa_tobf(dsa_bf(dsa_tobf(r)) * tau);
        }
        return;
    }

    const bool is_key = (y < heads + kv_heads);
    const int h = is_key ? (y - heads) : (y - heads - kv_heads);
    const uint16_t* src = (is_key ? k_raw : v_raw) + (static_cast<size_t>(row) * kv_heads + h) * 128;
    for (int i = 0; i < 4; ++i) x[i] = dsa_bf(src[lane * 4 + i]);
    if (is_key) {
        const float norm = sqrtf(dsa_wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
        const float f = fminf(qk_clip / (norm + 1e-6f), 1.0f);
        for (int i = 0; i < 4; ++i) x[i] *= f;
    } else {
        const float inv = rsqrtf(dsa_wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) / 128.0f + eps);
        for (int i = 0; i < 4; ++i) x[i] *= inv;
    }
    const float local_am = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    const float amax = fmaxf(dsa_wmax(local_am), 1e-6f);
    const float sc = amax / 448.0f;
    const float inv_sc = 448.0f / amax;
    const size_t slot_idx = static_cast<size_t>(h) * ring + (pos % ring);
    __nv_fp8_e4m3* dst = (is_key ? kc_fp8 : vc_fp8) + slot_idx * 128 + lane * 4;
    for (int i = 0; i < 4; ++i) {
        float v = fminf(fmaxf(x[i] * inv_sc, -448.0f), 448.0f);
        dst[i] = __nv_fp8_e4m3(v);
    }
    if (lane == 0) {
        (is_key ? kc_sf : vc_sf)[slot_idx] = __float2half(sc);
    }
}

// =================================================================================================
// 2. Indexer Key Projection: k_cache[kvh, pos, 128] @ wk[kvh, 128, 32] -> FP8 idx_k[kvh, pos, 32] + sf
//    Grid: (rows, 8), Block: 32 (1 warp per (row, kvh); lane r computes output dim r in 0..31!)
// =================================================================================================
template <bool KV_FP8>
__global__ void ink_dsa_project_k(
    const void* __restrict__ kc_ptr,
    const half* __restrict__ kc_sf,
    const float* __restrict__ wk,      // [8, 128, 32] row-major (contiguous r=32!)
    const int* __restrict__ rpos,
    __nv_fp8_e4m3* __restrict__ idx_k, // [8, ring, 32]
    half* __restrict__ idx_ks,         // [8, ring]
    int ring
) {
    const int row = blockIdx.x;
    const int kvh = blockIdx.y;
    const int lane = threadIdx.x;  // 0..31 == r!
    const int slot = rpos[row] % ring;
    const size_t slot_idx = static_cast<size_t>(kvh) * ring + slot;

    __shared__ float ks[128];
    if constexpr (KV_FP8) {
        const __nv_fp8_e4m3* src = static_cast<const __nv_fp8_e4m3*>(kc_ptr) + slot_idx * 128;
        const float ksc = __half2float(kc_sf[slot_idx]);
        for (int i = 0; i < 4; ++i) ks[lane * 4 + i] = dsa_fp8_to_f32(src[lane * 4 + i]) * ksc;
    } else {
        const uint16_t* src = static_cast<const uint16_t*>(kc_ptr) + slot_idx * 128;
        for (int i = 0; i < 4; ++i) ks[lane * 4 + i] = dsa_bf(src[lane * 4 + i]);
    }
    __syncwarp();

    const float* w_base = wk + static_cast<size_t>(kvh) * 128 * 32 + lane;
    float acc = 0.0f;
#pragma unroll 8
    for (int d = 0; d < 128; ++d) {
        acc = fmaf(ks[d], w_base[d * 32], acc);
    }
    const float amax = fmaxf(dsa_wmax(fabsf(acc)), 1e-6f);
    const float sc = amax / 448.0f;
    const float qv = fminf(fmaxf(acc * (448.0f / amax), -448.0f), 448.0f);
    idx_k[slot_idx * 32 + lane] = __nv_fp8_e4m3(qv);
    if (lane == 0) idx_ks[slot_idx] = __float2half(sc);
}

// =================================================================================================
// 3. Indexer Query Projection: q_prep[row, 48, 128] @ wq[8, 6, 128, 32] -> FP8 idx_q + pre-scaled idx_qs
//    Grid: (rows, 48), Block: 32 (1 warp per (row, head); lane r computes output dim r in 0..31!)
// =================================================================================================
__global__ void ink_dsa_project_q(
    const uint16_t* __restrict__ q_prep, // [rows, 48, 128] BF16
    const float* __restrict__ wq,        // [48, 128, 32] row-major
    const float* __restrict__ alpha,     // [48] pre-computed softplus(ww) * scale!
    __nv_fp8_e4m3* __restrict__ idx_q,   // [rows, 48, 32]
    float* __restrict__ idx_qs           // [rows, 48] = alpha[h] * (amax / 448.0f)
) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const uint16_t* src = q_prep + (static_cast<size_t>(row) * 48 + h) * 128;

    __shared__ float qs[128];
    for (int i = 0; i < 4; ++i) qs[lane * 4 + i] = dsa_bf(src[lane * 4 + i]);
    __syncwarp();

    const float* w_base = wq + static_cast<size_t>(h) * 128 * 32 + lane;
    float acc = 0.0f;
#pragma unroll 8
    for (int d = 0; d < 128; ++d) {
        acc = fmaf(qs[d], w_base[d * 32], acc);
    }
    const float amax = fmaxf(dsa_wmax(fabsf(acc)), 1e-6f);
    const float sc = amax / 448.0f;
    const float qv = fminf(fmaxf(acc * (448.0f / amax), -448.0f), 448.0f);
    idx_q[(static_cast<size_t>(row) * 48 + h) * 32 + lane] = __nv_fp8_e4m3(qv);
    if (lane == 0) idx_qs[static_cast<size_t>(row) * 48 + h] = alpha[h] * sc;
}

// =================================================================================================
// 4. Unified Blackwell sm_120a FP8 Tensor Core (mma.m16n8k32.e4m3.e4m3) Indexer Scoring Kernel!
//    Scores M_tile query rows [row_off .. row_off + m_count - 1] against far keys [W_SINK .. max_far_hi]
//    for all 8 KV heads, fusing 6-head LogSumExp in warp registers + outputting uint16_t ord16 scores!
//    Grid: (n_k_blocks, 8, (m_count + 7) / 8), Block: 128 (4 warps = 8 queries/block, 2 queries/warp!)
// =================================================================================================
__global__ void __launch_bounds__(128) ink_dsa_score_fp8_tc(
    const __nv_fp8_e4m3* __restrict__ idx_q, // [total_rows, 48, 32]
    const float* __restrict__ idx_qs,        // [total_rows, 48] (pre-multiplied by alpha!)
    const __nv_fp8_e4m3* __restrict__ idx_k, // [8, ring, 32]
    const half* __restrict__ idx_ks,         // [8, ring]
    const float* __restrict__ qb,            // [48]
    const int* __restrict__ rpos,            // [total_rows]
    uint16_t* __restrict__ out_scores,       // [m_count, 8, score_stride] ordered-BF16 uint16!
    int row_off,
    int m_count,
    int ring,
    int k_blk,                               // keys per blockIdx.x (e.g. 2048, multiple of 64)
    int max_far_hi,                          // inclusive max far key across this tile (e.g. pos_hi - W_LOCAL)
    int score_stride                         // >= (max_far_hi - W_SINK + 1)
) {
    const int kvh = blockIdx.y;
    const int q_grp = blockIdx.z * 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;   // 0..7 (heads 0..5 active, 6..7 dummy!)
    const int t = lane & 3;    // 0..3 (key pairs 2t, 2t+1)

    const int lrow0 = q_grp + warp * 2;
    const int lrow1 = lrow0 + 1;
    const bool ok0 = (lrow0 < m_count);
    const bool ok1 = (lrow1 < m_count);
    const int grow0 = row_off + lrow0;
    const int grow1 = row_off + lrow1;
    const int far_hi0 = ok0 ? (rpos[grow0] - kDsaWLocal) : -1;
    const int far_hi1 = ok1 ? (rpos[grow1] - kDsaWLocal) : -1;

    // Early-exit entire block if all 8 queries in this block have far_hi < k_start!
    const int k_start = kDsaWSink + blockIdx.x * k_blk;
    const int k_end = min(max_far_hi + 1, k_start + k_blk);
    if (k_start >= k_end) return;

    const int last_lrow = min(m_count - 1, q_grp + 7);
    const int blk_max_far_hi = rpos[row_off + last_lrow] - kDsaWLocal;
    if (k_start > blk_max_far_hi) return;

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float qs0 = 0.0f, qs1 = 0.0f;
    const float qb_g = (g < 6) ? qb[kvh * 6 + g] : 0.0f;
    if (ok0 && g < 6) {
        const size_t qh = static_cast<size_t>(grow0) * 48 + kvh * 6 + g;
        const uint8_t* qp = reinterpret_cast<const uint8_t*>(idx_q + qh * 32);
        a0 = *reinterpret_cast<const uint32_t*>(qp + 4 * t);
        a2 = *reinterpret_cast<const uint32_t*>(qp + 16 + 4 * t);
        qs0 = idx_qs[qh];
    }
    if (ok1 && g < 6) {
        const size_t qh = static_cast<size_t>(grow1) * 48 + kvh * 6 + g;
        const uint8_t* qp = reinterpret_cast<const uint8_t*>(idx_q + qh * 32);
        a1 = *reinterpret_cast<const uint32_t*>(qp + 4 * t);
        a3 = *reinterpret_cast<const uint32_t*>(qp + 16 + 4 * t);
        qs1 = idx_qs[qh];
    }

    uint16_t* dst0 = ok0 ? (out_scores + (static_cast<size_t>(lrow0) * 8 + kvh) * score_stride) : nullptr;
    uint16_t* dst1 = ok1 ? (out_scores + (static_cast<size_t>(lrow1) * 8 + kvh) * score_stride) : nullptr;

    __shared__ __align__(16) uint8_t s_k[64 * 32];
    __shared__ float s_ks[64];
    const uint8_t* k_base_ptr = reinterpret_cast<const uint8_t*>(idx_k + static_cast<size_t>(kvh) * ring * 32);
    const half* ks_base_ptr = idx_ks + static_cast<size_t>(kvh) * ring;

    const int warp_max_far_hi = max(far_hi0, far_hi1);
    const int load_end = min(k_end, blk_max_far_hi + 1);

    for (int kt = k_start; kt < load_end; kt += 64) {
        // 128 threads cooperatively load 64 keys x 32 bytes (1 uint4 = 16 B per thread, 100% coalesced!)
        const int key_i = threadIdx.x >> 1;
        const int half_i = threadIdx.x & 1;
        const int kp = kt + key_i;
        if (kp < load_end) {
            const int slot = kp % ring;
            *reinterpret_cast<uint4*>(s_k + key_i * 32 + half_i * 16) =
                *reinterpret_cast<const uint4*>(k_base_ptr + static_cast<size_t>(slot) * 32 + half_i * 16);
            if (half_i == 0) s_ks[key_i] = __half2float(ks_base_ptr[slot]);
        } else {
            *reinterpret_cast<uint4*>(s_k + key_i * 32 + half_i * 16) = make_uint4(0u, 0u, 0u, 0u);
            if (half_i == 0) s_ks[key_i] = 0.0f;
        }
        __syncthreads();

        if ((ok0 || ok1) && kt <= warp_max_far_hi) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int kb = 8 * j;
                const int kp0 = kt + kb + 2 * t;
                const int kp1 = kp0 + 1;
                if (kt + kb > warp_max_far_hi) break;
                const uint8_t* ks_row = s_k + (kb + g) * 32;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(ks_row + 4 * t);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(ks_row + 16 + 4 * t);

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if __CUDA_ARCH__ >= 890
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
                const float ksc0 = s_ks[kb + 2 * t];
                const float ksc1 = s_ks[kb + 2 * t + 1];

                // Warp-register 6-head LogSumExp for query 0 (lanes g=0..5 share fixed t!)
                if (ok0 && kt + kb <= far_hi0) {
                    const float v0 = (g < 6) ? fmaf(d0 * qs0, ksc0, qb_g) : -1e30f;
                    const float v1 = (g < 6) ? fmaf(d1 * qs0, ksc1, qb_g) : -1e30f;
                    float m0 = v0, m1 = v1;
                    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
                    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
                    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
                    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
                    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
                    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
                    float e0 = (g < 6) ? expf(v0 - m0) : 0.0f;
                    float e1 = (g < 6) ? expf(v1 - m1) : 0.0f;
                    e0 += __shfl_xor_sync(0xffffffffu, e0, 4);
                    e0 += __shfl_xor_sync(0xffffffffu, e0, 8);
                    e0 += __shfl_xor_sync(0xffffffffu, e0, 16);
                    e1 += __shfl_xor_sync(0xffffffffu, e1, 4);
                    e1 += __shfl_xor_sync(0xffffffffu, e1, 8);
                    e1 += __shfl_xor_sync(0xffffffffu, e1, 16);
                    if (g == 0) {
                        if (kp0 <= far_hi0) dst0[kp0 - kDsaWSink] = dsa_float_to_ord16(m0 + logf(e0));
                        if (kp1 <= far_hi0) dst0[kp1 - kDsaWSink] = dsa_float_to_ord16(m1 + logf(e1));
                    }
                }
                // Warp-register 6-head LogSumExp for query 1
                if (ok1 && kt + kb <= far_hi1) {
                    const float v2 = (g < 6) ? fmaf(d2 * qs1, ksc0, qb_g) : -1e30f;
                    const float v3 = (g < 6) ? fmaf(d3 * qs1, ksc1, qb_g) : -1e30f;
                    float m2 = v2, m3 = v3;
                    m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, 4));
                    m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, 8));
                    m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, 16));
                    m3 = fmaxf(m3, __shfl_xor_sync(0xffffffffu, m3, 4));
                    m3 = fmaxf(m3, __shfl_xor_sync(0xffffffffu, m3, 8));
                    m3 = fmaxf(m3, __shfl_xor_sync(0xffffffffu, m3, 16));
                    float e2 = (g < 6) ? expf(v2 - m2) : 0.0f;
                    float e3 = (g < 6) ? expf(v3 - m3) : 0.0f;
                    e2 += __shfl_xor_sync(0xffffffffu, e2, 4);
                    e2 += __shfl_xor_sync(0xffffffffu, e2, 8);
                    e2 += __shfl_xor_sync(0xffffffffu, e2, 16);
                    e3 += __shfl_xor_sync(0xffffffffu, e3, 4);
                    e3 += __shfl_xor_sync(0xffffffffu, e3, 8);
                    e3 += __shfl_xor_sync(0xffffffffu, e3, 16);
                    if (g == 0) {
                        if (kp0 <= far_hi1) dst1[kp0 - kDsaWSink] = dsa_float_to_ord16(m2 + logf(e2));
                        if (kp1 <= far_hi1) dst1[kp1 - kDsaWSink] = dsa_float_to_ord16(m3 + logf(e3));
                    }
                }
            }
        }
        __syncthreads();
    }
}

// =================================================================================================
// 5. O(L) 2-Pass 256-Bin Radix-Histogram Top-K_far Selection Kernel (ZERO sorting, 1 KiB smem!)
//    Grid: (m_count, 8), Block: 256
// =================================================================================================
__global__ void __launch_bounds__(256) ink_dsa_topk_hist(
    const uint16_t* __restrict__ scores, // [m_count, 8, score_stride] ordered-BF16
    const int* __restrict__ rpos,        // [total_rows]
    int* __restrict__ topk_idx,          // [m_count, 8, k_far]
    int row_off,
    int score_stride,
    int k_far
) {
    const int lrow = blockIdx.x;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = rpos[row_off + lrow];
    const int n_far = (pos - kDsaWLocal) - kDsaWSink + 1;
    if (n_far <= k_far) return;  // short query uses exact dense attention!

    const uint16_t* sc = scores + (static_cast<size_t>(lrow) * 8 + kvh) * score_stride;
    int* out = topk_idx + (static_cast<size_t>(lrow) * 8 + kvh) * k_far;

    __shared__ int hist[256];
    __shared__ int s_bhi, s_thr16, s_ntie, s_out_cnt, s_tie_cnt;

    // Pass 1: Top-8-bit histogram
    hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n_far; i += 256) {
        atomicAdd(&hist[sc[i] >> 8], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        int b_hi = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + hist[b] >= k_far) {
                b_hi = b;
                break;
            }
            acc += hist[b];
        }
        s_bhi = b_hi;
        s_ntie = k_far - acc;  // remaining count needed inside bin b_hi
    }
    __syncthreads();

    // Pass 2: Low-8-bit histogram inside cutoff bin s_bhi
    const int b_hi = s_bhi;
    hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n_far; i += 256) {
        const uint16_t v = sc[i];
        if ((v >> 8) == b_hi) atomicAdd(&hist[v & 0xFF], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int rem = s_ntie;
        int b_lo = 0;
        int acc = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + hist[b] >= rem) {
                b_lo = b;
                break;
            }
            acc += hist[b];
        }
        s_thr16 = (b_hi << 8) | b_lo;
        s_ntie = rem - acc;   // exact number of == thr16 items to emit
        s_out_cnt = 0;
        s_tie_cnt = 0;
    }
    __syncthreads();

    // Pass 3: Emit exact k_far global key indices in [W_SINK, pos - W_LOCAL]
    const uint16_t thr16 = static_cast<uint16_t>(s_thr16);
    const int max_ties = s_ntie;
    for (int i = tid; i < n_far; i += 256) {
        const uint16_t v = sc[i];
        if (v > thr16) {
            int p = atomicAdd(&s_out_cnt, 1);
            if (p < k_far) out[p] = kDsaWSink + i;
        } else if (v == thr16) {
            int t = atomicAdd(&s_tie_cnt, 1);
            if (t < max_ties) {
                int p = atomicAdd(&s_out_cnt, 1);
                if (p < k_far) out[p] = kDsaWSink + i;
            }
        }
    }
}

// =================================================================================================
// 6. Native Blackwell Sparse Global Attention (Prefill fused & Decode split-K, BF16 AND FP8 KV!)
//    192 threads = 6 warps (1 warp per Q-head m in 0..5); all 6 warps share every 32-key smem K/V tile!
//    Tile-level online softmax: 1 rescale per 32 keys, exact rel_bias for d < 1024, exact sink & gate!
// =================================================================================================
template <bool KV_FP8, bool SPLIT_MODE>
__global__ void __launch_bounds__(192) ink_dsa_attn_sparse(
    const uint16_t* __restrict__ q_prep,   // [total_rows, 48, 128] BF16
    const void* __restrict__ kc_ptr,       // [8, ring, 128] BF16 or FP8
    const half* __restrict__ kc_sf,        // [8, ring] (if KV_FP8)
    const void* __restrict__ vc_ptr,       // [8, ring, 128] BF16 or FP8
    const half* __restrict__ vc_sf,        // [8, ring] (if KV_FP8)
    const uint16_t* __restrict__ rel_tab,  // [total_rows * 48, 1024] BF16
    const uint16_t* __restrict__ sink,     // [total_rows * 48] BF16
    const uint16_t* __restrict__ gate,     // [total_rows * 48, 128] BF16
    const int* __restrict__ rpos,          // [total_rows]
    const int* __restrict__ topk_idx,      // [m_count, 8, k_far] (nullable if !use_dsa)
    uint16_t* __restrict__ out,            // [total_rows, 48, 128] BF16 (used when !SPLIT_MODE)
    float* __restrict__ part_o,            // [total_rows * 48 * n_splits, 128] (when SPLIT_MODE)
    float2* __restrict__ part_ml,          // [total_rows * 48 * n_splits] (when SPLIT_MODE)
    int row_off,
    int ring,
    int k_far,
    int use_dsa,
    int n_splits,
    float scale
) {
    const int lrow = blockIdx.x;
    const int grow = row_off + lrow;
    const int kvh = blockIdx.y;
    const int split_id = SPLIT_MODE ? blockIdx.z : 0;
    const int warp = threadIdx.x >> 5;   // 0..5 == Q-head m in group!
    const int lane = threadIdx.x & 31;   // 0..31 -> dims lane*4 .. lane*4+3!
    const int h = kvh * 6 + warp;
    const size_t rh = static_cast<size_t>(grow) * 48 + h;
    const int pos = rpos[grow];

    const bool sparse = (use_dsa != 0) && (pos >= kDsaWSink + kDsaWLocal + k_far);
    const int total_keys = sparse ? (kDsaWSink + k_far + kDsaWLocal) : (pos + 1);

    int k_begin = 0, k_end = total_keys;
    if constexpr (SPLIT_MODE) {
        const int chunk = (total_keys + n_splits - 1) / n_splits;
        k_begin = split_id * chunk;
        k_end = min(total_keys, k_begin + chunk);
        if (k_begin >= k_end) {
            const size_t at = rh * n_splits + split_id;
            if (lane == 0) part_ml[at] = make_float2(-INFINITY, 0.0f);
            float* po = part_o + at * 128 + lane * 4;
            po[0] = po[1] = po[2] = po[3] = 0.0f;
            return;
        }
    }

    // Load this warp's 128-dim Q vector into registers (4 floats/lane, pre-scaled by inv_sqrt_128 * log2e!)
    const uint16_t* qp = q_prep + rh * 128 + lane * 4;
    const float qscale_l2 = scale * kDsaLog2e;
    float qv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = dsa_bf(qp[i]) * qscale_l2;

    const uint16_t* rt = rel_tab + rh * 1024;
    const int* tk = sparse ? (topk_idx + (static_cast<size_t>(lrow) * 8 + kvh) * k_far) : nullptr;
    const size_t head_base = static_cast<size_t>(kvh) * ring;

    // Tile smem: 32 keys x 128 dims!
    // For FP8: 4 KiB K + 4 KiB V + 256 B scales + 128 B kpos = 8.4 KiB!
    // For BF16: 8 KiB K + 8 KiB V + 128 B kpos = 16.1 KiB!
    __shared__ __align__(16) uint8_t s_kv_buf[KV_FP8 ? (2 * 32 * 128) : (2 * 32 * 128 * 2)];
    __shared__ float s_ks[32];
    __shared__ float s_vs[32];
    __shared__ int s_kp[32];

    float m_run = -INFINITY;
    float l_run = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int local_start_pos = pos - kDsaWLocal + 1;

    for (int kt = k_begin; kt < k_end; kt += 32) {
        const int n_cur = min(32, k_end - kt);
        // Resolve the 32 key positions into s_kp
        if (threadIdx.x < 32) {
            int idx = kt + threadIdx.x;
            int kp = -1;
            if (threadIdx.x < n_cur) {
                if (!sparse) {
                    kp = idx;
                } else if (idx < kDsaWSink) {
                    kp = idx;
                } else if (idx < kDsaWSink + k_far) {
                    kp = tk[idx - kDsaWSink];
                } else {
                    kp = local_start_pos + (idx - kDsaWSink - k_far);
                }
            }
            s_kp[threadIdx.x] = kp;
            if constexpr (KV_FP8) {
                if (kp >= 0) {
                    const size_t sl = head_base + (kp % ring);
                    s_ks[threadIdx.x] = __half2float(kc_sf[sl]);
                    s_vs[threadIdx.x] = __half2float(vc_sf[sl]);
                } else {
                    s_ks[threadIdx.x] = 0.0f;
                    s_vs[threadIdx.x] = 0.0f;
                }
            }
        }
        __syncthreads();

        // Cooperatively load K and V tiles into smem across all 192 threads (100% coalesced uint4 loads!)
        if constexpr (KV_FP8) {
            const __nv_fp8_e4m3* kc8 = static_cast<const __nv_fp8_e4m3*>(kc_ptr);
            const __nv_fp8_e4m3* vc8 = static_cast<const __nv_fp8_e4m3*>(vc_ptr);
            uint8_t* sk = s_kv_buf;
            uint8_t* sv = s_kv_buf + 32 * 128;
            // 32 keys * (128/16 = 8) uint4s = 256 uint4s total -> 2 iterations for 192 threads
            for (int e = threadIdx.x; e < n_cur * 8; e += 192) {
                const int j = e >> 3;
                const int c16 = (e & 7) << 4;
                const size_t sl = head_base + (s_kp[j] % ring);
                *reinterpret_cast<uint4*>(sk + j * 128 + c16) =
                    *reinterpret_cast<const uint4*>(kc8 + sl * 128 + c16);
                *reinterpret_cast<uint4*>(sv + j * 128 + c16) =
                    *reinterpret_cast<const uint4*>(vc8 + sl * 128 + c16);
            }
        } else {
            const uint16_t* kc16 = static_cast<const uint16_t*>(kc_ptr);
            const uint16_t* vc16 = static_cast<const uint16_t*>(vc_ptr);
            uint16_t* sk = reinterpret_cast<uint16_t*>(s_kv_buf);
            uint16_t* sv = sk + 32 * 128;
            // 32 keys * (128/8 = 16) uint4s = 512 uint4s total -> 3 iterations for 192 threads
            for (int e = threadIdx.x; e < n_cur * 16; e += 192) {
                const int j = e >> 4;
                const int c8 = (e & 15) << 3;
                const size_t sl = head_base + (s_kp[j] % ring);
                *reinterpret_cast<uint4*>(sk + j * 128 + c8) =
                    *reinterpret_cast<const uint4*>(kc16 + sl * 128 + c8);
                *reinterpret_cast<uint4*>(sv + j * 128 + c8) =
                    *reinterpret_cast<const uint4*>(vc16 + sl * 128 + c8);
            }
        }
        __syncthreads();

        // Phase A: Compute all n_cur scores for this warp's Q-head + tile max!
        float sc[32];
        float tmax = -INFINITY;
        for (int j = 0; j < n_cur; ++j) {
            float dot = 0.0f;
            if constexpr (KV_FP8) {
                const uint8_t* kp_s = s_kv_buf + j * 128 + lane * 4;
                const uint32_t w4 = *reinterpret_cast<const uint32_t*>(kp_s);
                const half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3));
                const half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3));
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                dot = fmaf(qv[0], f0.x, fmaf(qv[1], f0.y, fmaf(qv[2], f1.x, qv[3] * f1.y))) * s_ks[j];
            } else {
                const uint16_t* kp_s = reinterpret_cast<const uint16_t*>(s_kv_buf) + j * 128 + lane * 4;
                const uint2 w2 = *reinterpret_cast<const uint2*>(kp_s);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&w2);
                const float2 f0 = __bfloat1622float2(b2[0]);
                const float2 f1 = __bfloat1622float2(b2[1]);
                dot = fmaf(qv[0], f0.x, fmaf(qv[1], f0.y, fmaf(qv[2], f1.x, qv[3] * f1.y)));
            }
            float s_val = dsa_wsum(dot);
            const int d = pos - s_kp[j];
            if (d < 1024) s_val += dsa_bf(rt[d]) * kDsaLog2e;
            sc[j] = s_val;
            tmax = fmaxf(tmax, s_val);
        }

        // Phase B: Single online-softmax rescale per 32-key tile + V accumulation!
        const float m_new = fmaxf(m_run, tmax);
        const float alpha = (m_run == -INFINITY) ? 0.0f : exp2f(m_run - m_new);
        l_run *= alpha;
        o[0] *= alpha; o[1] *= alpha; o[2] *= alpha; o[3] *= alpha;
        m_run = m_new;

        for (int j = 0; j < n_cur; ++j) {
            const float p = exp2f(sc[j] - m_new);
            l_run += p;
            if constexpr (KV_FP8) {
                const float ps = p * s_vs[j];
                const uint8_t* vp_s = s_kv_buf + 32 * 128 + j * 128 + lane * 4;
                const uint32_t w4 = *reinterpret_cast<const uint32_t*>(vp_s);
                const half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3));
                const half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3));
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                o[0] = fmaf(ps, f0.x, o[0]);
                o[1] = fmaf(ps, f0.y, o[1]);
                o[2] = fmaf(ps, f1.x, o[2]);
                o[3] = fmaf(ps, f1.y, o[3]);
            } else {
                const uint16_t* vp_s = reinterpret_cast<const uint16_t*>(s_kv_buf) + 32 * 128 + j * 128 + lane * 4;
                const uint2 w2 = *reinterpret_cast<const uint2*>(vp_s);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&w2);
                const float2 f0 = __bfloat1622float2(b2[0]);
                const float2 f1 = __bfloat1622float2(b2[1]);
                o[0] = fmaf(p, f0.x, o[0]);
                o[1] = fmaf(p, f0.y, o[1]);
                o[2] = fmaf(p, f1.x, o[2]);
                o[3] = fmaf(p, f1.y, o[3]);
            }
        }
        __syncthreads();
    }

    if constexpr (SPLIT_MODE) {
        const size_t at = rh * n_splits + split_id;
        if (lane == 0) part_ml[at] = make_float2(m_run, l_run);
        float* po = part_o + at * 128 + lane * 4;
        po[0] = o[0]; po[1] = o[1]; po[2] = o[2]; po[3] = o[3];
    } else {
        // Direct fused sink + sigmoid gate output!
        const float sk = dsa_bf(sink[rh]) * kDsaLog2e;
        const float mf = fmaxf(m_run, sk);
        const float a = (m_run == -INFINITY) ? 0.0f : exp2f(m_run - mf);
        const float inv_den = 1.0f / (l_run * a + exp2f(sk - mf));
        const uint16_t* gp = gate + rh * 128 + lane * 4;
        uint16_t* op = out + rh * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = o[i] * a * inv_den;
            const float gv = dsa_bf(gp[i]);
            op[i] = dsa_tobf(y * (1.0f / (1.0f + expf(-gv))));
        }
    }
}

// =================================================================================================
// 7. Split-K Merge for Decode Sparse Global Attention (folds n_splits + learned sink + sigmoid gate!)
//    Grid: (rows * 48), Block: 128
// =================================================================================================
__global__ void ink_dsa_merge_splits(
    const float* __restrict__ part_o,    // [rows * 48 * n_splits, 128]
    const float2* __restrict__ part_ml,  // [rows * 48 * n_splits]
    const uint16_t* __restrict__ sink,   // [rows * 48]
    const uint16_t* __restrict__ gate,   // [rows * 48, 128]
    uint16_t* __restrict__ out,          // [rows * 48, 128]
    int n_splits
) {
    const size_t rh = blockIdx.x;
    const int d = threadIdx.x;
    float mm = -INFINITY, ll = 0.0f, oo = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t at = rh * n_splits + s;
        const float2 ml = part_ml[at];
        if (ml.x == -INFINITY) continue;
        const float mn = fmaxf(mm, ml.x);
        const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
        const float b = exp2f(ml.x - mn);
        ll = ll * a + ml.y * b;
        oo = oo * a + part_o[at * 128 + d] * b;
        mm = mn;
    }
    const float sk = dsa_bf(sink[rh]) * kDsaLog2e;
    const float mf = fmaxf(mm, sk);
    const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mf);
    const float y = oo * a / (ll * a + exp2f(sk - mf));
    const float gv = dsa_bf(gate[rh * 128 + d]);
    out[rh * 128 + d] = dsa_tobf(y * (1.0f / (1.0f + expf(-gv))));
}

}  // namespace inkd
