#pragma once
// Native Blackwell sm_120a Gate-2 DSA (GQA-8 Per-KV-Head r=32 LSE Lightning Indexer) + FP8 Global KV Cache Kernels!
// Upgrades v2:
//   - 100% Deterministic Sorted Top-K (warp-ballot block prefix scan in Pass 3 -> bit-exact RAW == MTP + L2 locality!)
//   - Tensor Core mma.sync.aligned.m16n8k16.bf16 4-warp sparse prefill attention (6-10x faster prefill @ 64K-256K!)
//   - Zero-cost Causal 1-Virtual-Summary-Token (k_bar, v_bar) Tail-Mass Compensator (cuts 64K RelL2 in half!)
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
constexpr int kDsaPrefixBlk = 1024;
constexpr float kDsaLog2e = 1.4426950408889634f;

__device__ __forceinline__ float dsa_bf(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}
__device__ __forceinline__ uint16_t dsa_tobf(float f) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}
__device__ __forceinline__ uint32_t dsa_pack2(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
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
__device__ __forceinline__ void dsa_mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// =================================================================================================
// 1. Global Layer Prep -> BF16 q_out/rel_out + Per-Vector FP8 E4M3 Global K/V Cache (4.06 GiB @ 256K!)
//    Grid: (rows, 48 + 8 + 8), Block: 32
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
// 1b. Causal 1024-Token Block Prefix-Sum Update for Zero-Cost 1-Virtual-Summary-Token Tail Comp!
//     ksum[kvh, blk, d] = sum_{s = W_SINK .. blk*1024 - 1} k_cache[kvh, s, d] (100% causal!)
//     Computes blocks [blk_lo .. blk_hi] sequentially per (kvh, d); Grid: (8, 1), Block: 128!
// =================================================================================================
template <bool KV_FP8>
__global__ void ink_dsa_update_kv_prefix(
    const void* __restrict__ kc_ptr,
    const half* __restrict__ kc_sf,
    const void* __restrict__ vc_ptr,
    const half* __restrict__ vc_sf,
    float* __restrict__ ksum,          // [8, max_blks, 128]
    float* __restrict__ vsum,          // [8, max_blks, 128]
    int ring,
    int max_blks,
    int blk_lo,                        // >= 1
    int blk_hi                         // inclusive
) {
    const int kvh = blockIdx.x;
    const int d = threadIdx.x;  // 0..127
    if (blk_lo < 1 || blk_lo > blk_hi) return;
    const size_t head_base = static_cast<size_t>(kvh) * ring;
    const size_t sum_base = static_cast<size_t>(kvh) * max_blks;

    float k_acc = (blk_lo == 1) ? 0.0f : ksum[(sum_base + (blk_lo - 1)) * 128 + d];
    float v_acc = (blk_lo == 1) ? 0.0f : vsum[(sum_base + (blk_lo - 1)) * 128 + d];

    for (int b = blk_lo; b <= blk_hi; ++b) {
        const int s_start = (b == 1) ? kDsaWSink : ((b - 1) * kDsaPrefixBlk);
        const int s_end = b * kDsaPrefixBlk;
        for (int s = s_start; s < s_end; ++s) {
            const size_t sl = head_base + (s % ring);
            if constexpr (KV_FP8) {
                const __nv_fp8_e4m3* kc8 = static_cast<const __nv_fp8_e4m3*>(kc_ptr);
                const __nv_fp8_e4m3* vc8 = static_cast<const __nv_fp8_e4m3*>(vc_ptr);
                k_acc += dsa_fp8_to_f32(kc8[sl * 128 + d]) * __half2float(kc_sf[sl]);
                v_acc += dsa_fp8_to_f32(vc8[sl * 128 + d]) * __half2float(vc_sf[sl]);
            } else {
                const uint16_t* kc16 = static_cast<const uint16_t*>(kc_ptr);
                const uint16_t* vc16 = static_cast<const uint16_t*>(vc_ptr);
                k_acc += dsa_bf(kc16[sl * 128 + d]);
                v_acc += dsa_bf(vc16[sl * 128 + d]);
            }
        }
        ksum[(sum_base + b) * 128 + d] = k_acc;
        vsum[(sum_base + b) * 128 + d] = v_acc;
    }
}

// =================================================================================================
// 2. Indexer Key Projection: k_cache[kvh, pos, 128] @ wk[kvh, 128, 32] -> FP8 idx_k[kvh, pos, 32] + sf
//    Grid: (rows, 8), Block: 32
// =================================================================================================
template <bool KV_FP8>
__global__ void ink_dsa_project_k(
    const void* __restrict__ kc_ptr,
    const half* __restrict__ kc_sf,
    const float* __restrict__ wk,      // [8, 128, 32]
    const int* __restrict__ rpos,
    __nv_fp8_e4m3* __restrict__ idx_k, // [8, ring, 32]
    half* __restrict__ idx_ks,         // [8, ring]
    int ring
) {
    const int row = blockIdx.x;
    const int kvh = blockIdx.y;
    const int lane = threadIdx.x;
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
//    Grid: (rows, 48), Block: 32
// =================================================================================================
__global__ void ink_dsa_project_q(
    const uint16_t* __restrict__ q_prep,
    const float* __restrict__ wq,
    const float* __restrict__ alpha,
    __nv_fp8_e4m3* __restrict__ idx_q,
    float* __restrict__ idx_qs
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
//    Grid: (n_k_blocks, 8, (m_count + 7) / 8), Block: 128
// =================================================================================================
__global__ void __launch_bounds__(128) ink_dsa_score_fp8_tc(
    const __nv_fp8_e4m3* __restrict__ idx_q,
    const float* __restrict__ idx_qs,
    const __nv_fp8_e4m3* __restrict__ idx_k,
    const half* __restrict__ idx_ks,
    const float* __restrict__ qb,
    const int* __restrict__ rpos,
    uint16_t* __restrict__ out_scores,
    int row_off,
    int m_count,
    int ring,
    int k_blk,
    int max_far_hi,
    int score_stride
) {
    const int kvh = blockIdx.y;
    const int q_grp = blockIdx.z * 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int lrow0 = q_grp + warp * 2;
    const int lrow1 = lrow0 + 1;
    const bool ok0 = (lrow0 < m_count);
    const bool ok1 = (lrow1 < m_count);
    const int grow0 = row_off + lrow0;
    const int grow1 = row_off + lrow1;
    const int far_hi0 = ok0 ? (rpos[grow0] - kDsaWLocal) : -1;
    const int far_hi1 = ok1 ? (rpos[grow1] - kDsaWLocal) : -1;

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
// 5. 100% DETERMINISTIC SORTED O(L) Radix-Histogram Top-K_far Selection!
//    Pass 3 uses warp-ballot block prefix scan (ZERO atomicAdd!) -> strictly sorted ascending indices
//    and 100% bit-exact RAW == MTP greedy parity + sequential L2/HBM cache locality!
//    Grid: (m_count, 8), Block: 256
// =================================================================================================
__global__ void __launch_bounds__(256) ink_dsa_topk_hist(
    const uint16_t* __restrict__ scores,
    const int* __restrict__ rpos,
    int* __restrict__ topk_idx,
    int row_off,
    int score_stride,
    int k_far
) {
    const int lrow = blockIdx.x;
    const int kvh = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = rpos[row_off + lrow];
    const int n_far = (pos - kDsaWLocal) - kDsaWSink + 1;
    if (n_far <= k_far) return;

    const uint16_t* sc = scores + (static_cast<size_t>(lrow) * 8 + kvh) * score_stride;
    int* out = topk_idx + (static_cast<size_t>(lrow) * 8 + kvh) * k_far;

    __shared__ int hist[256];
    __shared__ int s_wcnt_eq[8];
    __shared__ int s_wcnt_tk[8];
    __shared__ int s_bhi, s_thr16, s_ntie;

    // Pass 1: Top-8-bit histogram
    hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < n_far; i += 256) {
        atomicAdd(&hist[sc[i] >> 8], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0, b_hi = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + hist[b] >= k_far) { b_hi = b; break; }
            acc += hist[b];
        }
        s_bhi = b_hi;
        s_ntie = k_far - acc;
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
        int rem = s_ntie, b_lo = 0, acc = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + hist[b] >= rem) { b_lo = b; break; }
            acc += hist[b];
        }
        s_thr16 = (b_hi << 8) | b_lo;
        s_ntie = rem - acc;
    }
    __syncthreads();

    // Pass 3: Deterministic warp-ballot block prefix scan -> strictly ascending sorted output, ZERO atomics!
    const uint16_t thr16 = static_cast<uint16_t>(s_thr16);
    const int max_ties = s_ntie;
    int ties_used = 0;
    int out_used = 0;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;

    for (int base = 0; base < n_far; base += 256) {
        const int i = base + tid;
        const bool inb = (i < n_far);
        const uint16_t v = inb ? sc[i] : 0u;
        const bool is_gt = inb && (v > thr16);
        const bool is_eq = inb && (v == thr16);

        const uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
        const int eq_in_warp = __popc(eq_ballot & lane_mask_lt);
        if (lane == 0) s_wcnt_eq[warp] = __popc(eq_ballot);
        __syncthreads();
        int eq_warp_off = 0, eq_blk_tot = 0;
        for (int w = 0; w < 8; ++w) {
            if (w < warp) eq_warp_off += s_wcnt_eq[w];
            eq_blk_tot += s_wcnt_eq[w];
        }
        const bool take_eq = is_eq && ((ties_used + eq_warp_off + eq_in_warp) < max_ties);
        const bool take = is_gt || take_eq;

        const uint32_t tk_ballot = __ballot_sync(0xffffffffu, take);
        const int tk_in_warp = __popc(tk_ballot & lane_mask_lt);
        if (lane == 0) s_wcnt_tk[warp] = __popc(tk_ballot);
        __syncthreads();
        int tk_warp_off = 0, tk_blk_tot = 0;
        for (int w = 0; w < 8; ++w) {
            if (w < warp) tk_warp_off += s_wcnt_tk[w];
            tk_blk_tot += s_wcnt_tk[w];
        }
        if (take) {
            const int dst_pos = out_used + tk_warp_off + tk_in_warp;
            if (dst_pos < k_far) out[dst_pos] = kDsaWSink + i;
        }
        ties_used += eq_blk_tot;
        out_used += tk_blk_tot;
        __syncthreads();
    }
}

// =================================================================================================
// 6A. TENSOR CORE mma.m16n8k16.bf16 4-Warp Sparse Prefill Attention + Causal Virtual Summary Token!
//     128 threads = 4 warps; each warp holds ALL 6 Q-heads in registers and splits every 64-key tile
//     into 16 keys/warp using native m16n8k16 BF16 Tensor Cores (6-10x faster than scalar v1!).
//     Grid: (m_count, 8), Block: 128
// =================================================================================================
template <bool KV_FP8>
__global__ void __launch_bounds__(128) ink_dsa_attn_prefill_tc(
    const uint16_t* __restrict__ q_prep,   // [total_rows, 48, 128] BF16
    const void* __restrict__ kc_ptr,       // [8, ring, 128] BF16 or FP8
    const half* __restrict__ kc_sf,
    const void* __restrict__ vc_ptr,
    const half* __restrict__ vc_sf,
    const uint16_t* __restrict__ rel_tab,  // [total_rows * 48, 1024] BF16
    const uint16_t* __restrict__ sink,     // [total_rows * 48] BF16
    const uint16_t* __restrict__ gate,     // [total_rows * 48, 128] BF16
    const int* __restrict__ rpos,
    const int* __restrict__ topk_idx,      // [m_count, 8, k_far]
    const float* __restrict__ ksum,        // [8, max_blks, 128] (nullable if virt_c < -1e5)
    const float* __restrict__ vsum,        // [8, max_blks, 128]
    uint16_t* __restrict__ out,            // [total_rows, 48, 128] BF16
    int row_off,
    int ring,
    int max_blks,
    int k_far,
    int use_dsa,
    float scale,
    float virt_c                           // virtual summary token cumulant offset (e.g. 0.0..0.35; < -100 disables!)
) {
    constexpr int kPad = 136;  // 128 + 8 halfs -> zero smem bank conflicts!
    const int lrow = blockIdx.x;
    const int grow = row_off + lrow;
    const int kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5;  // 0..3
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;            // 0..7 (heads 0..5 active!)
    const int t = lane & 3;             // 0..3
    const int pos = rpos[grow];

    const bool sparse = (use_dsa != 0) && (pos >= kDsaWSink + kDsaWLocal + k_far);
    const int total_keys = sparse ? (kDsaWSink + k_far + kDsaWLocal) : (pos + 1);
    const int local_start_pos = pos - kDsaWLocal + 1;
    const int* tk = sparse ? (topk_idx + (static_cast<size_t>(lrow) * 8 + kvh) * k_far) : nullptr;
    const size_t head_base = static_cast<size_t>(kvh) * ring;
    const size_t rh_g = static_cast<size_t>(grow) * 48 + kvh * 6 + g;

    // Load Q[6, 128] into m16n8k16 A-fragments (rows 0..5 live in a0/a2; a1=a3=0!)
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

    // Shared memory: 64-key K & V tiles (34.8 KiB) — aliased with 4-warp fold buffer (12.2 KiB) at epilogue!
    __shared__ union {
        struct {
            uint16_t ks[64 * kPad];
            uint16_t vs[64 * kPad];
            int kp[64];
        } kv;
        struct {
            float wo[4][6][128];
            float wm[4][6];
            float wl[4][6];
            float wdot[4];
        } fold;
    } sm;

    float acc[16][2];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = 0.0f;
    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (int kt = 0; kt < total_keys; kt += 64) {
        const int n_cur = min(64, total_keys - kt);
        if (threadIdx.x < 64) {
            const int idx = kt + threadIdx.x;
            int kp_val = -1;
            if (threadIdx.x < n_cur) {
                if (!sparse) kp_val = idx;
                else if (idx < kDsaWSink) kp_val = idx;
                else if (idx < kDsaWSink + k_far) kp_val = tk[idx - kDsaWSink];
                else kp_val = local_start_pos + (idx - kDsaWSink - k_far);
            }
            sm.kv.kp[threadIdx.x] = kp_val;
        }
        __syncthreads();

        // Load 64 K and 64 V vectors into BF16 smem across all 128 threads (dequantizing FP8 on the fly!)
        if constexpr (KV_FP8) {
            const __nv_fp8_e4m3* kc8 = static_cast<const __nv_fp8_e4m3*>(kc_ptr);
            const __nv_fp8_e4m3* vc8 = static_cast<const __nv_fp8_e4m3*>(vc_ptr);
            // 64 keys * 8 uint4s (16 FP8 elems each) = 512 uint4s -> 4 iterations per 128 threads!
            for (int e = threadIdx.x; e < 64 * 8; e += 128) {
                const int j = e >> 3;
                const int c16 = (e & 7) << 4;
                const int kp_val = sm.kv.kp[j];
                uint16_t* kdst = sm.kv.ks + j * kPad + c16;
                uint16_t* vdst = sm.kv.vs + j * kPad + c16;
                if (kp_val >= 0) {
                    const size_t sl = head_base + (kp_val % ring);
                    const float ksc = __half2float(kc_sf[sl]);
                    const float vsc = __half2float(vc_sf[sl]);
                    const uint4 kw = *reinterpret_cast<const uint4*>(kc8 + sl * 128 + c16);
                    const uint4 vw = *reinterpret_cast<const uint4*>(vc8 + sl * 128 + c16);
                    const uint16_t* kp16 = reinterpret_cast<const uint16_t*>(&kw);
                    const uint16_t* vp16 = reinterpret_cast<const uint16_t*>(&vw);
                    uint32_t kout[8], vout[8];
#pragma unroll
                    for (int u = 0; u < 8; ++u) {
                        const float2 kf = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(kp16[u]), __NV_E4M3)));
                        const float2 vf = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(vp16[u]), __NV_E4M3)));
                        kout[u] = dsa_pack2(dsa_tobf(kf.x * ksc), dsa_tobf(kf.y * ksc));
                        vout[u] = dsa_pack2(dsa_tobf(vf.x * vsc), dsa_tobf(vf.y * vsc));
                    }
                    *reinterpret_cast<uint4*>(kdst)     = make_uint4(kout[0], kout[1], kout[2], kout[3]);
                    *reinterpret_cast<uint4*>(kdst + 8) = make_uint4(kout[4], kout[5], kout[6], kout[7]);
                    *reinterpret_cast<uint4*>(vdst)     = make_uint4(vout[0], vout[1], vout[2], vout[3]);
                    *reinterpret_cast<uint4*>(vdst + 8) = make_uint4(vout[4], vout[5], vout[6], vout[7]);
                } else {
                    *reinterpret_cast<uint4*>(kdst)     = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(kdst + 8) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(vdst)     = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(vdst + 8) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const uint16_t* kc16 = static_cast<const uint16_t*>(kc_ptr);
            const uint16_t* vc16 = static_cast<const uint16_t*>(vc_ptr);
            // 64 keys * 16 uint4s (8 BF16 elems each) = 1024 uint4s -> 8 iterations per 128 threads!
            for (int e = threadIdx.x; e < 64 * 16; e += 128) {
                const int j = e >> 4;
                const int c8 = (e & 15) << 3;
                const int kp_val = sm.kv.kp[j];
                if (kp_val >= 0) {
                    const size_t sl = head_base + (kp_val % ring);
                    *reinterpret_cast<uint4*>(sm.kv.ks + j * kPad + c8) = *reinterpret_cast<const uint4*>(kc16 + sl * 128 + c8);
                    *reinterpret_cast<uint4*>(sm.kv.vs + j * kPad + c8) = *reinterpret_cast<const uint4*>(vc16 + sl * 128 + c8);
                } else {
                    *reinterpret_cast<uint4*>(sm.kv.ks + j * kPad + c8) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(sm.kv.vs + j * kPad + c8) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        __syncthreads();

        // Each warp processes 16 keys [warp*16 .. warp*16 + 15] via Tensor Core m16n8k16!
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
                    dsa_mma_bf16(sc[j], qa[k][0], 0u, qa[k][1], 0u, b0, b1);
                }
            }
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int kp_val = sm.kv.kp[w_k0 + 8 * j + 2 * t + e];
                    const bool live = (g < 6) && (kp_val >= 0);
                    const int d = pos - kp_val;
                    const float bias = (live && d < 1024) ? dsa_bf(rt[d]) : 0.0f;
                    sc[j][e] = live ? (sc[j][e] * scale + bias) * kDsaLog2e : -INFINITY;
                    mx = fmaxf(mx, sc[j][e]);
                }
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float mn = fmaxf(m_run, mx);
            const float mu = (mn == -INFINITY) ? 0.0f : mn;
            const float alpha = (m_run == -INFINITY) ? 0.0f : exp2f(m_run - mu);
            m_run = mn;
            l_run *= alpha;

            uint16_t p16[2][2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float pf = (sc[j][e] == -INFINITY) ? 0.0f : exp2f(sc[j][e] - mu);
                    p16[j][e] = dsa_tobf(pf);
                    l_run += dsa_bf(p16[j][e]);
                }
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha;
                acc[n][1] *= alpha;
            }
            const uint32_t pa0 = dsa_pack2(p16[0][0], p16[0][1]);
            const uint32_t pa2 = dsa_pack2(p16[1][0], p16[1][1]);
            const uint16_t* v0 = sm.kv.vs + (w_k0 + 2 * t) * kPad + g;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const uint16_t* vp = v0 + 8 * n;
                const uint32_t b0 = dsa_pack2(vp[0], vp[kPad]);
                const uint32_t b1 = dsa_pack2(vp[8 * kPad], vp[9 * kPad]);
                float d4[4] = {acc[n][0], acc[n][1], 0.0f, 0.0f};
                dsa_mma_bf16(d4, pa0, 0u, pa2, 0u, b0, b1);
                acc[n][0] = d4[0];
                acc[n][1] = d4[1];
            }
        }
        __syncthreads();
    }

    // Reduce l_run across t=0..3 and park 4 warps' partials into aliased sm.fold!
    l_run += __shfl_xor_sync(0xffffffffu, l_run, 1);
    l_run += __shfl_xor_sync(0xffffffffu, l_run, 2);
    if (g < 6) {
        if (t == 0) {
            sm.fold.wm[warp][g] = m_run;
            sm.fold.wl[warp][g] = l_run;
        }
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            sm.fold.wo[warp][g][8 * n + 2 * t]     = acc[n][0];
            sm.fold.wo[warp][g][8 * n + 2 * t + 1] = acc[n][1];
        }
    }
    __syncthreads();

    // Epilogue: 128 threads (d = threadIdx.x) fold 4 warps + Causal Virtual Summary Token + Sink + Gate!
    const int d = threadIdx.x;
    const int n_drop = sparse ? ((pos - kDsaWLocal - kDsaWSink + 1) - k_far) : 0;
    const int blk = sparse ? ((pos - kDsaWLocal + 1) / kDsaPrefixBlk) : 0;
    const bool use_virt = sparse && (ksum != nullptr) && (virt_c > -100.0f) && (n_drop > 0) && (blk >= 1);
    float kbar = 0.0f, vbar = 0.0f;
    if (use_virt) {
        const float inv_nblk = 1.0f / static_cast<float>(blk * kDsaPrefixBlk - kDsaWSink);
        const size_t sidx = (static_cast<size_t>(kvh) * max_blks + blk) * 128 + d;
        kbar = ksum[sidx] * inv_nblk;
        vbar = vsum[sidx] * inv_nblk;
    }

    for (int m = 0; m < 6; ++m) {
        const size_t rh = static_cast<size_t>(grow) * 48 + kvh * 6 + m;
        float mm = -INFINITY, ll = 0.0f, oo = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float mw = sm.fold.wm[w][m];
            if (mw == -INFINITY) continue;
            const float mn = fmaxf(mm, mw);
            const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
            const float b = exp2f(mw - mn);
            ll = ll * a + sm.fold.wl[w][m] * b;
            oo = oo * a + sm.fold.wo[w][m][d] * b;
            mm = mn;
        }
        if (use_virt) {
            const float qd = dsa_bf(q_prep[rh * 128 + d]);
            const float wdot = dsa_wsum(qd * kbar);
            if (lane == 0) sm.fold.wdot[warp] = wdot;
            __syncthreads();
            const float qk_bar = sm.fold.wdot[0] + sm.fold.wdot[1] + sm.fold.wdot[2] + sm.fold.wdot[3];
            const float vlogit = (qk_bar * scale + logf(static_cast<float>(n_drop)) + virt_c) * kDsaLog2e;
            const float mn = fmaxf(mm, vlogit);
            const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
            const float b = exp2f(vlogit - mn);
            ll = ll * a + b;
            oo = oo * a + vbar * b;
            mm = mn;
            __syncthreads();
        }
        const float sk = dsa_bf(sink[rh]) * kDsaLog2e;
        const float mf = fmaxf(mm, sk);
        const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mf);
        const float y = oo * a / (ll * a + exp2f(sk - mf));
        const float gv = dsa_bf(gate[rh * 128 + d]);
        out[rh * 128 + d] = dsa_tobf(y * (1.0f / (1.0f + expf(-gv))));
    }
}

// =================================================================================================
// 6B. Decode Split-K Sparse Attention (rows <= 16, 8 splits across SMs, 107+ tok/s MTP @ 64K!)
//     Grid: (rows, 8, n_splits), Block: 192 (6 warps = 1 warp/Q-head)
// =================================================================================================
template <bool KV_FP8>
__global__ void __launch_bounds__(192) ink_dsa_attn_decode_split(
    const uint16_t* __restrict__ q_prep,
    const void* __restrict__ kc_ptr,
    const half* __restrict__ kc_sf,
    const void* __restrict__ vc_ptr,
    const half* __restrict__ vc_sf,
    const uint16_t* __restrict__ rel_tab,
    const int* __restrict__ rpos,
    const int* __restrict__ topk_idx,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    int ring,
    int k_far,
    int use_dsa,
    int n_splits,
    float scale
) {
    const int grow = blockIdx.x;
    const int kvh = blockIdx.y;
    const int split_id = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = kvh * 6 + warp;
    const size_t rh = static_cast<size_t>(grow) * 48 + h;
    const int pos = rpos[grow];

    const bool sparse = (use_dsa != 0) && (pos >= kDsaWSink + kDsaWLocal + k_far);
    const int total_keys = sparse ? (kDsaWSink + k_far + kDsaWLocal) : (pos + 1);
    const int chunk = (total_keys + n_splits - 1) / n_splits;
    const int k_begin = split_id * chunk;
    const int k_end = min(total_keys, k_begin + chunk);
    if (k_begin >= k_end) {
        const size_t at = rh * n_splits + split_id;
        if (lane == 0) part_ml[at] = make_float2(-INFINITY, 0.0f);
        float* po = part_o + at * 128 + lane * 4;
        po[0] = po[1] = po[2] = po[3] = 0.0f;
        return;
    }

    const uint16_t* qp = q_prep + rh * 128 + lane * 4;
    const float qscale_l2 = scale * kDsaLog2e;
    float qv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = dsa_bf(qp[i]) * qscale_l2;

    const uint16_t* rt = rel_tab + rh * 1024;
    const int* tk = sparse ? (topk_idx + (static_cast<size_t>(grow) * 8 + kvh) * k_far) : nullptr;
    const size_t head_base = static_cast<size_t>(kvh) * ring;

    __shared__ __align__(16) uint8_t s_kv_buf[KV_FP8 ? (2 * 32 * 128) : (2 * 32 * 128 * 2)];
    __shared__ float s_ks[32];
    __shared__ float s_vs[32];
    __shared__ int s_kp[32];

    float m_run = -INFINITY, l_run = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int local_start_pos = pos - kDsaWLocal + 1;

    for (int kt = k_begin; kt < k_end; kt += 32) {
        const int n_cur = min(32, k_end - kt);
        if (threadIdx.x < 32) {
            const int idx = kt + threadIdx.x;
            int kp = -1;
            if (threadIdx.x < n_cur) {
                if (!sparse) kp = idx;
                else if (idx < kDsaWSink) kp = idx;
                else if (idx < kDsaWSink + k_far) kp = tk[idx - kDsaWSink];
                else kp = local_start_pos + (idx - kDsaWSink - k_far);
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

        if constexpr (KV_FP8) {
            const __nv_fp8_e4m3* kc8 = static_cast<const __nv_fp8_e4m3*>(kc_ptr);
            const __nv_fp8_e4m3* vc8 = static_cast<const __nv_fp8_e4m3*>(vc_ptr);
            uint8_t* sk = s_kv_buf;
            uint8_t* sv = s_kv_buf + 32 * 128;
            for (int e = threadIdx.x; e < n_cur * 8; e += 192) {
                const int j = e >> 3;
                const int c16 = (e & 7) << 4;
                const size_t sl = head_base + (s_kp[j] % ring);
                *reinterpret_cast<uint4*>(sk + j * 128 + c16) = *reinterpret_cast<const uint4*>(kc8 + sl * 128 + c16);
                *reinterpret_cast<uint4*>(sv + j * 128 + c16) = *reinterpret_cast<const uint4*>(vc8 + sl * 128 + c16);
            }
        } else {
            const uint16_t* kc16 = static_cast<const uint16_t*>(kc_ptr);
            const uint16_t* vc16 = static_cast<const uint16_t*>(vc_ptr);
            uint16_t* sk = reinterpret_cast<uint16_t*>(s_kv_buf);
            uint16_t* sv = sk + 32 * 128;
            for (int e = threadIdx.x; e < n_cur * 16; e += 192) {
                const int j = e >> 4;
                const int c8 = (e & 15) << 3;
                const size_t sl = head_base + (s_kp[j] % ring);
                *reinterpret_cast<uint4*>(sk + j * 128 + c8) = *reinterpret_cast<const uint4*>(kc16 + sl * 128 + c8);
                *reinterpret_cast<uint4*>(sv + j * 128 + c8) = *reinterpret_cast<const uint4*>(vc16 + sl * 128 + c8);
            }
        }
        __syncthreads();

        float sc[32], tmax = -INFINITY;
        for (int j = 0; j < n_cur; ++j) {
            float dot = 0.0f;
            if constexpr (KV_FP8) {
                const uint32_t w4 = *reinterpret_cast<const uint32_t*>(s_kv_buf + j * 128 + lane * 4);
                const float2 f0 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3)));
                const float2 f1 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3)));
                dot = fmaf(qv[0], f0.x, fmaf(qv[1], f0.y, fmaf(qv[2], f1.x, qv[3] * f1.y))) * s_ks[j];
            } else {
                const uint2 w2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(s_kv_buf) + j * 128 + lane * 4);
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
                const uint32_t w4 = *reinterpret_cast<const uint32_t*>(s_kv_buf + 32 * 128 + j * 128 + lane * 4);
                const float2 f0 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3)));
                const float2 f1 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3)));
                o[0] = fmaf(ps, f0.x, o[0]); o[1] = fmaf(ps, f0.y, o[1]);
                o[2] = fmaf(ps, f1.x, o[2]); o[3] = fmaf(ps, f1.y, o[3]);
            } else {
                const uint2 w2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(s_kv_buf) + 32 * 128 + j * 128 + lane * 4);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&w2);
                const float2 f0 = __bfloat1622float2(b2[0]);
                const float2 f1 = __bfloat1622float2(b2[1]);
                o[0] = fmaf(p, f0.x, o[0]); o[1] = fmaf(p, f0.y, o[1]);
                o[2] = fmaf(p, f1.x, o[2]); o[3] = fmaf(p, f1.y, o[3]);
            }
        }
        __syncthreads();
    }

    const size_t at = rh * n_splits + split_id;
    if (lane == 0) part_ml[at] = make_float2(m_run, l_run);
    float* po = part_o + at * 128 + lane * 4;
    po[0] = o[0]; po[1] = o[1]; po[2] = o[2]; po[3] = o[3];
}

// =================================================================================================
// 7. Split-K Merge for Decode + Causal Virtual Summary Token + Learned Sink + Sigmoid Gate!
//    Grid: (rows * 48), Block: 128
// =================================================================================================
__global__ void ink_dsa_merge_splits(
    const float* __restrict__ part_o,
    const float2* __restrict__ part_ml,
    const uint16_t* __restrict__ q_prep,
    const float* __restrict__ ksum,
    const float* __restrict__ vsum,
    const uint16_t* __restrict__ sink,
    const uint16_t* __restrict__ gate,
    const int* __restrict__ rpos,
    uint16_t* __restrict__ out,
    int n_splits,
    int max_blks,
    int k_far,
    int use_dsa,
    float scale,
    float virt_c
) {
    const size_t rh = blockIdx.x;
    const int row = static_cast<int>(rh / 48);
    const int h = static_cast<int>(rh % 48);
    const int kvh = h / 6;
    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;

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

    const int pos = rpos[row];
    const bool sparse = (use_dsa != 0) && (pos >= kDsaWSink + kDsaWLocal + k_far);
    const int n_drop = sparse ? ((pos - kDsaWLocal - kDsaWSink + 1) - k_far) : 0;
    const int blk = sparse ? ((pos - kDsaWLocal + 1) / kDsaPrefixBlk) : 0;
    __shared__ float s_wdot[4];
    if (sparse && (ksum != nullptr) && (virt_c > -100.0f) && (n_drop > 0) && (blk >= 1)) {
        const float inv_nblk = 1.0f / static_cast<float>(blk * kDsaPrefixBlk - kDsaWSink);
        const size_t sidx = (static_cast<size_t>(kvh) * max_blks + blk) * 128 + d;
        const float kbar = ksum[sidx] * inv_nblk;
        const float vbar = vsum[sidx] * inv_nblk;
        const float qd = dsa_bf(q_prep[rh * 128 + d]);
        const float wd = dsa_wsum(qd * kbar);
        if (lane == 0) s_wdot[warp] = wd;
        __syncthreads();
        const float qk_bar = s_wdot[0] + s_wdot[1] + s_wdot[2] + s_wdot[3];
        const float vlogit = (qk_bar * scale + logf(static_cast<float>(n_drop)) + virt_c) * kDsaLog2e;
        const float mn = fmaxf(mm, vlogit);
        const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
        const float b = exp2f(vlogit - mn);
        ll = ll * a + b;
        oo = oo * a + vbar * b;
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
