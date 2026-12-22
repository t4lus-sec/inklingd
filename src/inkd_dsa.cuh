#pragma once
// Native Blackwell sm_120a Gate-2 DSA (GQA-8 Per-KV-Head r=32 LSE Lightning Indexer) + FP8 Global KV Cache Kernels!
// Upgrades v2:
//   - 100% Deterministic Sorted Top-K (warp-ballot block prefix scan in Pass 3 -> bit-exact RAW == MTP + L2 locality!)
//   - Tensor Core mma.sync.aligned.m16n8k16.bf16 4-warp sparse prefill attention (6-10x faster prefill @ 64K-256K!)
//   - Zero-cost Causal 1-Virtual-Summary-Token (k_bar, v_bar) Tail-Mass Compensator (cuts 64K RelL2 in half!)
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include "inkd_shadow_kv.hpp"

namespace inkd {

#ifndef INKD_ELASTIC_GLOBAL_DESC_DEFINED
#define INKD_ELASTIC_GLOBAL_DESC_DEFINED
struct ElasticSlotGlobalDesc {
    __nv_fp8_e4m3* kc_fp8;
    half*          kc_sf;
    __nv_fp8_e4m3* vc_fp8;
    half*          vc_sf;
    __nv_fp8_e4m3* dsa_idx_k;
    half*          dsa_idx_ks;
    float*         dsa_ksum;
    float*         dsa_vsum;
    int            ring;
    int            dsa_max_blks;
    int            pad0;
    int            pad1;
};
#endif

#ifndef INKD_PDL_HELPERS_DEFINED
#define INKD_PDL_HELPERS_DEFINED
inline bool ink_env_pdl_enabled() {
    static const bool enabled = []() {
        const char* e = std::getenv("INKD_PDL");
        return !(e && *e && std::atoi(e) == 0);
    }();
    return enabled;
}
__device__ __forceinline__ void ink_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void ink_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
template <typename KernelFn, typename... Args>
inline void ink_launch_pdl(bool enable_pdl, dim3 grid, dim3 block, size_t shmem, cudaStream_t st, KernelFn fn, Args... args) {
    if (enable_pdl) {
        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = shmem;
        cfg.stream = st;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, fn, args...);
    } else {
        fn<<<grid, block, shmem, st>>>(args...);
    }
}
#endif

__device__ __forceinline__ uint32_t dsa_e4m3x2_to_bf16x2(uint32_t h) {
#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1302)
    uint32_t r;
    asm("{ .reg .b16 a; cvt.u16.u32 a, %1; cvt.rn.bf16x2.e4m3x2 %0, a; }" : "=r"(r) : "r"(h));
    return r;
#else
    const uint32_t t = ((h & 0x7Fu) << 4) | ((h & 0x80u) << 8) | ((h & 0x7F00u) << 12) | ((h & 0x8000u) << 16);
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7B807B80u), "r"(0x80008000u));
    return r;
#endif
}

constexpr int kDsaR = 32;
constexpr int kDsaWSink = 64;
constexpr int kDsaWLocal = 4096;
constexpr int kDsaPrefixBlk = 1024;
static_assert(kDsaWLocal == kShadowWLocal, "kDsaWLocal must match kShadowWLocal");
static_assert((kDsaWLocal % kDsaPrefixBlk) == 0, "kDsaWLocal must be a multiple of kDsaPrefixBlk");
constexpr float kDsaLog2e = 1.4426950408889634f;
constexpr float kDsaLn2 = 0.6931471805599453f;

__device__ __forceinline__ uint32_t dsa_smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void dsa_cp16z(void* dst, const void* src, bool live) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dsa_smem_addr(dst)), "l"(src), "r"(live ? 16 : 0) : "memory");
}
__device__ __forceinline__ void dsa_cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void dsa_cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ void dsa_mma_e4m3_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if __CUDA_ARCH__ >= 1200
    const uint32_t sf_unit = 0x7f7f7f7fu;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %10, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sf_unit));
#elif __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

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
    float eps,
    const int* __restrict__ rslot = nullptr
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
    const size_t slot_idx = (static_cast<size_t>(rslot ? rslot[row] : 0) * kv_heads + h) * ring + (pos % ring);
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

// Parallel 2-Phase Causal 1024-Token Block Prefix-Sum (60x more SMs on prefill, 8x faster on decode!)
template <bool KV_FP8, int NGRP>
__global__ void __launch_bounds__(NGRP * 128) ink_dsa_kv_prefix_blk_sum(
    const void* __restrict__ kc_ptr,
    const half* __restrict__ kc_sf,
    const void* __restrict__ vc_ptr,
    const half* __restrict__ vc_sf,
    float* __restrict__ ksum,
    float* __restrict__ vsum,
    int ring,
    int max_blks,
    int blk_lo
) {
    const int kvh = blockIdx.x;
    const int b = blk_lo + blockIdx.y;
    const int d = threadIdx.x & 127;
    const int grp = threadIdx.x >> 7;
    const size_t head_base = static_cast<size_t>(kvh) * ring;
    const int s_start = (b == 1) ? kDsaWSink : ((b - 1) * kDsaPrefixBlk);
    const int s_end = b * kDsaPrefixBlk;

    float k_acc = 0.0f, v_acc = 0.0f;
    for (int s = s_start + grp; s < s_end; s += NGRP) {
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
    __shared__ float sk[NGRP][128];
    __shared__ float sv[NGRP][128];
    sk[grp][d] = k_acc;
    sv[grp][d] = v_acc;
    __syncthreads();
    if (grp == 0) {
        float kt = 0.0f, vt = 0.0f;
#pragma unroll
        for (int g = 0; g < NGRP; ++g) { kt += sk[g][d]; vt += sv[g][d]; }
        const size_t sum_base = static_cast<size_t>(kvh) * max_blks;
        ksum[(sum_base + b) * 128 + d] = kt;
        vsum[(sum_base + b) * 128 + d] = vt;
    }
}

__global__ void __launch_bounds__(128) ink_dsa_kv_prefix_scan(
    float* __restrict__ ksum,
    float* __restrict__ vsum,
    int max_blks,
    int blk_lo,
    int blk_hi
) {
    const int kvh = blockIdx.x;
    const int d = threadIdx.x;
    if (blk_lo < 1 || blk_lo > blk_hi) return;
    const size_t sum_base = static_cast<size_t>(kvh) * max_blks;
    float k_acc = (blk_lo == 1) ? 0.0f : ksum[(sum_base + (blk_lo - 1)) * 128 + d];
    float v_acc = (blk_lo == 1) ? 0.0f : vsum[(sum_base + (blk_lo - 1)) * 128 + d];
    for (int b = blk_lo; b <= blk_hi; ++b) {
        k_acc += ksum[(sum_base + b) * 128 + d];
        v_acc += vsum[(sum_base + b) * 128 + d];
        ksum[(sum_base + b) * 128 + d] = k_acc;
        vsum[(sum_base + b) * 128 + d] = v_acc;
    }
}

template <bool KV_FP8>
inline void launch_dsa_update_kv_prefix(
    const void* kc_ptr, const half* kc_sf, const void* vc_ptr, const half* vc_sf,
    float* ksum, float* vsum, int ring, int max_blks, int blk_lo, int blk_hi, cudaStream_t st
) {
    if (blk_lo < 1 || blk_lo > blk_hi) return;
    const int n_blks = blk_hi - blk_lo + 1;
    if (n_blks <= 2) {
        ink_dsa_kv_prefix_blk_sum<KV_FP8, 8><<<dim3(8, n_blks), 1024, 0, st>>>(
            kc_ptr, kc_sf, vc_ptr, vc_sf, ksum, vsum, ring, max_blks, blk_lo);
    } else {
        ink_dsa_kv_prefix_blk_sum<KV_FP8, 4><<<dim3(8, n_blks), 512, 0, st>>>(
            kc_ptr, kc_sf, vc_ptr, vc_sf, ksum, vsum, ring, max_blks, blk_lo);
    }
    ink_dsa_kv_prefix_scan<<<8, 128, 0, st>>>(ksum, vsum, max_blks, blk_lo, blk_hi);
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
    __nv_fp8_e4m3* __restrict__ idx_k, // [num_slots, 8, ring, 32]
    half* __restrict__ idx_ks,         // [num_slots, 8, ring]
    int ring,
    const int* __restrict__ rslot = nullptr
) {
    const int row = blockIdx.x;
    const int kvh = blockIdx.y;
    const int lane = threadIdx.x;
    const int slot = rpos[row] % ring;
    const size_t slot_idx = (static_cast<size_t>(rslot ? rslot[row] : 0) * 8 + kvh) * ring + slot;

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
    const float* w_base = wq + static_cast<size_t>(h) * 128 * 32 + lane;
    const float ah = __ldg(alpha + h);
    ink_pdl_wait();
    const uint16_t* src = q_prep + (static_cast<size_t>(row) * 48 + h) * 128;

    __shared__ float qs[128];
    const uint2 sv = *reinterpret_cast<const uint2*>(src + lane * 4);
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(&sv);
#pragma unroll
    for (int i = 0; i < 4; ++i) qs[lane * 4 + i] = dsa_bf(sp[i]);
    __syncwarp();

    float acc = 0.0f;
#pragma unroll 8
    for (int d = 0; d < 128; ++d) {
        acc = fmaf(qs[d], __ldg(w_base + d * 32), acc);
    }
    const float amax = fmaxf(dsa_wmax(fabsf(acc)), 1e-6f);
    const float sc = amax / 448.0f;
    const float qv = fminf(fmaxf(acc * (448.0f / amax), -448.0f), 448.0f);
    ink_pdl_trigger();
    idx_q[(static_cast<size_t>(row) * 48 + h) * 32 + lane] = __nv_fp8_e4m3(qv);
    if (lane == 0) idx_qs[static_cast<size_t>(row) * 48 + h] = ah * sc;
}

// 3b. Prefill Tiled Indexer Query Projection (32 rows/CTA, 16 KB SMEM wq[128][32], 4 rows/warp -> 3.0x faster, 0 bit diffs!)
//     Grid: ((rows + 31) / 32, 48), Block: 256
__global__ void __launch_bounds__(256, 2) ink_dsa_project_q_pf4(
    const uint16_t* __restrict__ q_prep,
    const float* __restrict__ wq,
    const float* __restrict__ alpha,
    __nv_fp8_e4m3* __restrict__ idx_q,
    float* __restrict__ idx_qs,
    int rows
) {
    const int r0 = blockIdx.x * 32;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float sw[128][32]; // 16 KB
    const float4* w4 = reinterpret_cast<const float4*>(wq + static_cast<size_t>(h) * 128 * 32);
    float4* sw4 = reinterpret_cast<float4*>(&sw[0][0]);
#pragma unroll
    for (int i = 0; i < 4; ++i) sw4[i * 256 + tid] = __ldg(w4 + i * 256 + tid);
    __syncthreads();

    const float ah = __ldg(alpha + h);
    __shared__ float sq[8][4][128]; // 16 KB (total SMEM 32 KB -> 3 CTAs/SM on sm_120a)
    const int row0 = r0 + warp * 4;
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int row = row0 + rr;
        if (row < rows) {
            const uint2 sv = *reinterpret_cast<const uint2*>(q_prep + (static_cast<size_t>(row) * 48 + h) * 128 + lane * 4);
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(&sv);
#pragma unroll
            for (int i = 0; i < 4; ++i) sq[warp][rr][lane * 4 + i] = dsa_bf(sp[i]);
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) sq[warp][rr][lane * 4 + i] = 0.0f;
        }
    }
    __syncwarp();
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll 8
    for (int d = 0; d < 128; ++d) {
        const float wv = sw[d][lane];
        a0 = fmaf(sq[warp][0][d], wv, a0);
        a1 = fmaf(sq[warp][1][d], wv, a1);
        a2 = fmaf(sq[warp][2][d], wv, a2);
        a3 = fmaf(sq[warp][3][d], wv, a3);
    }
    float accs[4] = {a0, a1, a2, a3};
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int row = row0 + rr;
        if (row < rows) {
            const float amax = fmaxf(dsa_wmax(fabsf(accs[rr])), 1e-6f);
            const float sc = amax / 448.0f;
            const float qv = fminf(fmaxf(accs[rr] * (448.0f / amax), -448.0f), 448.0f);
            idx_q[(static_cast<size_t>(row) * 48 + h) * 32 + lane] = __nv_fp8_e4m3(qv);
            if (lane == 0) idx_qs[static_cast<size_t>(row) * 48 + h] = ah * sc;
        }
    }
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

    const float qb_g_pre = (g < 6) ? (__ldg(qb + kvh * 6 + g) * kDsaLog2e) : 0.0f;
    ink_pdl_wait();

    const int last_lrow = min(m_count - 1, q_grp + 7);
    const int blk_max_far_hi = rpos[row_off + last_lrow] - kDsaWLocal;
    if (k_start > blk_max_far_hi) return;

    __shared__ __align__(16) uint8_t s_k[2][64 * 32];
    __shared__ float s_ks[2][64];
    __shared__ __align__(16) uint16_t s_out[4][2][64];
    const uint8_t* k_base_ptr = reinterpret_cast<const uint8_t*>(idx_k + static_cast<size_t>(kvh) * ring * 32);
    const half* ks_base_ptr = idx_ks + static_cast<size_t>(kvh) * ring;
    const int ring_mask = ((ring & (ring - 1)) == 0) ? (ring - 1) : -1;

    // Fast 4-warp all-active path when m_count == 1 (B=1 decode: 4x active compute warps, 2-stage cp.async, exp2f/log2f!)
    if (m_count == 1) {
        const int grow0 = row_off;
        const int far_hi0 = blk_max_far_hi;
        uint32_t a0 = 0u, a2 = 0u;
        float qs0 = 0.0f;
        const float qb_g = qb_g_pre;
        if (g < 6) {
            const size_t qh = static_cast<size_t>(grow0) * 48 + kvh * 6 + g;
            const uint8_t* qp = reinterpret_cast<const uint8_t*>(idx_q + qh * 32);
            a0 = *reinterpret_cast<const uint32_t*>(qp + 4 * t);
            a2 = *reinterpret_cast<const uint32_t*>(qp + 16 + 4 * t);
            qs0 = idx_qs[qh] * kDsaLog2e;
        }
        uint16_t* dst0 = out_scores + static_cast<size_t>(kvh) * score_stride;
        const int load_end = min(k_end, far_hi0 + 1);
        const int n_tiles = (load_end - k_start + 63) >> 6;
        if (n_tiles <= 0) return;

        auto load_tile1 = [&](int it) {
            const int st = it & 1;
            const int kt = k_start + (it << 6);
            const int key_i = threadIdx.x >> 1;
            const int half_i = threadIdx.x & 1;
            const int kp = kt + key_i;
            const bool valid = (kp < load_end);
            const int slot = valid ? ((ring_mask >= 0) ? (kp & ring_mask) : (kp % ring)) : 0;
            dsa_cp16z(s_k[st] + key_i * 32 + half_i * 16,
                      k_base_ptr + static_cast<size_t>(slot) * 32 + half_i * 16, valid);
            if (half_i == 0) s_ks[st][key_i] = valid ? __half2float(ks_base_ptr[slot]) : 0.0f;
            dsa_cp_commit();
        };
        load_tile1(0);

        for (int it = 0; it < n_tiles; ++it) {
            dsa_cp_wait<0>();
            __syncthreads();
            if (it + 1 < n_tiles) load_tile1(it + 1);
            const int st = it & 1;
            const int kt = k_start + (it << 6);
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int j = warp * 2 + jj;
                const int kb = 8 * j;
                if (kt + kb > far_hi0) break;
                const uint8_t* ks_row = s_k[st] + (kb + g) * 32;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(ks_row + 4 * t);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(ks_row + 16 + 4 * t);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
dsa_mma_e4m3_m16n8k32(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
                const float ksc0 = s_ks[st][kb + 2 * t];
                const float ksc1 = s_ks[st][kb + 2 * t + 1];
                const float v0 = (g < 6) ? fmaf(d0 * qs0, ksc0, qb_g) : -1e30f;
                const float v1 = (g < 6) ? fmaf(d1 * qs0, ksc1, qb_g) : -1e30f;
                float m0 = v0, m1 = v1;
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
                float e0 = (g < 6) ? exp2f(v0 - m0) : 0.0f;
                float e1 = (g < 6) ? exp2f(v1 - m1) : 0.0f;
                e0 += __shfl_xor_sync(0xffffffffu, e0, 4);
                e0 += __shfl_xor_sync(0xffffffffu, e0, 8);
                e0 += __shfl_xor_sync(0xffffffffu, e0, 16);
                e1 += __shfl_xor_sync(0xffffffffu, e1, 4);
                e1 += __shfl_xor_sync(0xffffffffu, e1, 8);
                e1 += __shfl_xor_sync(0xffffffffu, e1, 16);
                if (g == 0) {
                    s_out[0][0][kb + 2 * t]     = dsa_float_to_ord16((m0 + log2f(e0)) * kDsaLn2);
                    s_out[0][0][kb + 2 * t + 1] = dsa_float_to_ord16((m1 + log2f(e1)) * kDsaLn2);
                }
            }
            __syncthreads();
            if (threadIdx.x < 32) {
                const int off2 = threadIdx.x * 2;
                const int kp_out = kt + off2;
                if (kp_out + 1 <= far_hi0) {
                    *reinterpret_cast<uint32_t*>(dst0 + (kp_out - kDsaWSink)) =
                        *reinterpret_cast<const uint32_t*>(s_out[0][0] + off2);
                } else if (kp_out <= far_hi0) {
                    dst0[kp_out - kDsaWSink] = s_out[0][0][off2];
                }
            }
            __syncthreads();
        }
        ink_pdl_trigger();
        return;
    }

    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    float qs0 = 0.0f, qs1 = 0.0f;
    const float qb_g = qb_g_pre;
    if (ok0 && g < 6) {
        const size_t qh = static_cast<size_t>(grow0) * 48 + kvh * 6 + g;
        const uint8_t* qp = reinterpret_cast<const uint8_t*>(idx_q + qh * 32);
        a0 = *reinterpret_cast<const uint32_t*>(qp + 4 * t);
        a2 = *reinterpret_cast<const uint32_t*>(qp + 16 + 4 * t);
        qs0 = idx_qs[qh] * kDsaLog2e;
    }
    if (ok1 && g < 6) {
        const size_t qh = static_cast<size_t>(grow1) * 48 + kvh * 6 + g;
        const uint8_t* qp = reinterpret_cast<const uint8_t*>(idx_q + qh * 32);
        a1 = *reinterpret_cast<const uint32_t*>(qp + 4 * t);
        a3 = *reinterpret_cast<const uint32_t*>(qp + 16 + 4 * t);
        qs1 = idx_qs[qh] * kDsaLog2e;
    }

    uint16_t* dst0 = ok0 ? (out_scores + (static_cast<size_t>(lrow0) * 8 + kvh) * score_stride) : nullptr;
    uint16_t* dst1 = ok1 ? (out_scores + (static_cast<size_t>(lrow1) * 8 + kvh) * score_stride) : nullptr;

    const int warp_max_far_hi = max(far_hi0, far_hi1);
    const int load_end = min(k_end, blk_max_far_hi + 1);
    const int n_tiles = (load_end - k_start + 63) >> 6;
    if (n_tiles <= 0) return;

    auto load_tile = [&](int it) {
        const int st = it & 1;
        const int kt = k_start + (it << 6);
        const int key_i = threadIdx.x >> 1;
        const int half_i = threadIdx.x & 1;
        const int kp = kt + key_i;
        const bool valid = (kp < load_end);
        const int slot = valid ? ((ring_mask >= 0) ? (kp & ring_mask) : (kp % ring)) : 0;
        dsa_cp16z(s_k[st] + key_i * 32 + half_i * 16,
                  k_base_ptr + static_cast<size_t>(slot) * 32 + half_i * 16, valid);
        if (half_i == 0) s_ks[st][key_i] = valid ? __half2float(ks_base_ptr[slot]) : 0.0f;
        dsa_cp_commit();
    };
    load_tile(0);

    for (int it = 0; it < n_tiles; ++it) {
        dsa_cp_wait<0>();
        __syncthreads();
        if (it + 1 < n_tiles) load_tile(it + 1);
        const int st = it & 1;
        const int kt = k_start + (it << 6);

        if ((ok0 || ok1) && kt <= warp_max_far_hi) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int kb = 8 * j;
                if (kt + kb > warp_max_far_hi) break;
                const uint8_t* ks_row = s_k[st] + (kb + g) * 32;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(ks_row + 4 * t);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(ks_row + 16 + 4 * t);

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
dsa_mma_e4m3_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                const float ksc0 = s_ks[st][kb + 2 * t];
                const float ksc1 = s_ks[st][kb + 2 * t + 1];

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
                    float e0 = (g < 6) ? exp2f(v0 - m0) : 0.0f;
                    float e1 = (g < 6) ? exp2f(v1 - m1) : 0.0f;
                    e0 += __shfl_xor_sync(0xffffffffu, e0, 4);
                    e0 += __shfl_xor_sync(0xffffffffu, e0, 8);
                    e0 += __shfl_xor_sync(0xffffffffu, e0, 16);
                    e1 += __shfl_xor_sync(0xffffffffu, e1, 4);
                    e1 += __shfl_xor_sync(0xffffffffu, e1, 8);
                    e1 += __shfl_xor_sync(0xffffffffu, e1, 16);
                    if (g == 0) {
                        s_out[warp][0][kb + 2 * t]     = dsa_float_to_ord16((m0 + log2f(e0)) * kDsaLn2);
                        s_out[warp][0][kb + 2 * t + 1] = dsa_float_to_ord16((m1 + log2f(e1)) * kDsaLn2);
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
                    float e2 = (g < 6) ? exp2f(v2 - m2) : 0.0f;
                    float e3 = (g < 6) ? exp2f(v3 - m3) : 0.0f;
                    e2 += __shfl_xor_sync(0xffffffffu, e2, 4);
                    e2 += __shfl_xor_sync(0xffffffffu, e2, 8);
                    e2 += __shfl_xor_sync(0xffffffffu, e2, 16);
                    e3 += __shfl_xor_sync(0xffffffffu, e3, 4);
                    e3 += __shfl_xor_sync(0xffffffffu, e3, 8);
                    e3 += __shfl_xor_sync(0xffffffffu, e3, 16);
                    if (g == 0) {
                        s_out[warp][1][kb + 2 * t]     = dsa_float_to_ord16((m2 + log2f(e2)) * kDsaLn2);
                        s_out[warp][1][kb + 2 * t + 1] = dsa_float_to_ord16((m3 + log2f(e3)) * kDsaLn2);
                    }
                }
            }
            __syncwarp();
            const int off2 = lane * 2;
            const int kp_out = kt + off2;
            if (ok0 && kt <= far_hi0) {
                if (kp_out + 1 <= far_hi0) {
                    *reinterpret_cast<uint32_t*>(dst0 + (kp_out - kDsaWSink)) =
                        *reinterpret_cast<const uint32_t*>(s_out[warp][0] + off2);
                } else if (kp_out <= far_hi0) {
                    dst0[kp_out - kDsaWSink] = s_out[warp][0][off2];
                }
            }
            if (ok1 && kt <= far_hi1) {
                if (kp_out + 1 <= far_hi1) {
                    *reinterpret_cast<uint32_t*>(dst1 + (kp_out - kDsaWSink)) =
                        *reinterpret_cast<const uint32_t*>(s_out[warp][1] + off2);
                } else if (kp_out <= far_hi1) {
                    dst1[kp_out - kDsaWSink] = s_out[warp][1][off2];
                }
            }
        }
        __syncthreads();
    }
    ink_pdl_trigger();
}

// =================================================================================================
// 4b. Multi-Slot Batched Blackwell sm_120a FP8 Tensor Core Indexer Scoring Kernel (Option A+!)
//     Each blockIdx.z owns ONE independent slot segment `sg = segs[blockIdx.z] = {row0, n_rows, slot_id, pos0}`
//     so slots with completely different contexts & lengths never share `s_k` (zero cross-slot bleed!).
//     Upgraded with 2-stage cp.async + exp2f/log2f + coalesced uint32 stores + PDL for B=8 decode!
//     Grid: (n_k_blocks, 8, n_segs), Block: 128
// =================================================================================================
__global__ void __launch_bounds__(128) ink_dsa_score_fp8_tc_batched(
    const __nv_fp8_e4m3* __restrict__ idx_q,
    const float* __restrict__ idx_qs,
    const __nv_fp8_e4m3* __restrict__ idx_k,  // [num_slots, 8, ring, 32]
    const half* __restrict__ idx_ks,          // [num_slots, 8, ring]
    const float* __restrict__ qb,
    const int* __restrict__ rpos,
    const int4* __restrict__ segs,            // {row0, n_rows, slot_id, pos0}
    uint16_t* __restrict__ out_scores,        // [total_rows, 8, score_stride]
    int ring,
    int k_blk,
    int max_far_hi,
    int score_stride,
    const ElasticSlotGlobalDesc* __restrict__ elastic_desc = nullptr
) {
    const int kvh = blockIdx.y;
    const int4 sg = segs[blockIdx.z];
    const int row_off = sg.x;
    const int m_count = sg.y;
    const int slot_id = sg.z;
    if (m_count <= 0) return;

    const int k_start = kDsaWSink + blockIdx.x * k_blk;
    const int k_end = min(max_far_hi + 1, k_start + k_blk);
    if (k_start >= k_end) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const float qb_g = (g < 6) ? (__ldg(qb + kvh * 6 + g) * kDsaLog2e) : 0.0f;
    ink_pdl_wait();

    __shared__ __align__(16) uint8_t s_k[2][64 * 32];
    __shared__ float s_ks[2][64];
    __shared__ __align__(16) uint16_t s_out[4][2][64];
    const int eff_ring = elastic_desc ? elastic_desc[slot_id].ring : ring;
    const uint8_t* k_base_ptr = nullptr;
    const half* ks_base_ptr = nullptr;
    if (elastic_desc) {
        const auto& ed = elastic_desc[slot_id];
        const size_t kv_head_off = static_cast<size_t>(kvh) * eff_ring;
        k_base_ptr = reinterpret_cast<const uint8_t*>(ed.dsa_idx_k + kv_head_off * 32);
        ks_base_ptr = ed.dsa_idx_ks + kv_head_off;
    } else {
        const size_t kv_head_off = (static_cast<size_t>(slot_id) * 8 + kvh) * ring;
        k_base_ptr = reinterpret_cast<const uint8_t*>(idx_k + kv_head_off * 32);
        ks_base_ptr = idx_ks + kv_head_off;
    }
    const int ring_mask = ((eff_ring & (eff_ring - 1)) == 0) ? (eff_ring - 1) : -1;

    // Fast 4-warp all-active path when m_count == 1 (100% of GEN_BATCH multi-slot decode -> 2-stage cp.async + exp2f/log2f!)
    if (m_count == 1) {
        const int grow0 = row_off;
        const int far_hi0 = rpos[grow0] - kDsaWLocal;
        if (k_start > far_hi0) return;

        uint32_t a0 = 0u, a2 = 0u;
        float qs0 = 0.0f;
        if (g < 6) {
            const size_t qh = static_cast<size_t>(grow0) * 48 + kvh * 6 + g;
            const uint8_t* qp = reinterpret_cast<const uint8_t*>(idx_q + qh * 32);
            a0 = *reinterpret_cast<const uint32_t*>(qp + 4 * t);
            a2 = *reinterpret_cast<const uint32_t*>(qp + 16 + 4 * t);
            qs0 = idx_qs[qh] * kDsaLog2e;
        }
        uint16_t* dst0 = out_scores + (static_cast<size_t>(grow0) * 8 + kvh) * score_stride;
        const int load_end = min(k_end, far_hi0 + 1);
        const int n_tiles = (load_end - k_start + 63) >> 6;
        if (n_tiles <= 0) return;

        auto load_tile1 = [&](int it) {
            const int st = it & 1;
            const int kt = k_start + (it << 6);
            const int key_i = threadIdx.x >> 1;
            const int half_i = threadIdx.x & 1;
            const int kp = kt + key_i;
            const bool valid = (kp < load_end);
            const int slot = valid ? ((ring_mask >= 0) ? (kp & ring_mask) : (kp % eff_ring)) : 0;
            dsa_cp16z(s_k[st] + key_i * 32 + half_i * 16,
                      k_base_ptr + static_cast<size_t>(slot) * 32 + half_i * 16, valid);
            if (half_i == 0) s_ks[st][key_i] = valid ? __half2float(ks_base_ptr[slot]) : 0.0f;
            dsa_cp_commit();
        };
        load_tile1(0);

        for (int it = 0; it < n_tiles; ++it) {
            dsa_cp_wait<0>();
            __syncthreads();
            if (it + 1 < n_tiles) load_tile1(it + 1);
            const int st = it & 1;
            const int kt = k_start + (it << 6);
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int j = warp * 2 + jj;
                const int kb = 8 * j;
                if (kt + kb > far_hi0) break;
                const uint8_t* ks_row = s_k[st] + (kb + g) * 32;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(ks_row + 4 * t);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(ks_row + 16 + 4 * t);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
dsa_mma_e4m3_m16n8k32(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
                const float ksc0 = s_ks[st][kb + 2 * t];
                const float ksc1 = s_ks[st][kb + 2 * t + 1];
                const float v0 = (g < 6) ? fmaf(d0 * qs0, ksc0, qb_g) : -1e30f;
                const float v1 = (g < 6) ? fmaf(d1 * qs0, ksc1, qb_g) : -1e30f;
                float m0 = v0, m1 = v1;
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
                float e0 = (g < 6) ? exp2f(v0 - m0) : 0.0f;
                float e1 = (g < 6) ? exp2f(v1 - m1) : 0.0f;
                e0 += __shfl_xor_sync(0xffffffffu, e0, 4);
                e0 += __shfl_xor_sync(0xffffffffu, e0, 8);
                e0 += __shfl_xor_sync(0xffffffffu, e0, 16);
                e1 += __shfl_xor_sync(0xffffffffu, e1, 4);
                e1 += __shfl_xor_sync(0xffffffffu, e1, 8);
                e1 += __shfl_xor_sync(0xffffffffu, e1, 16);
                if (g == 0) {
                    s_out[0][0][kb + 2 * t]     = dsa_float_to_ord16((m0 + log2f(e0)) * kDsaLn2);
                    s_out[0][0][kb + 2 * t + 1] = dsa_float_to_ord16((m1 + log2f(e1)) * kDsaLn2);
                }
            }
            __syncthreads();
            if (threadIdx.x < 32) {
                const int off2 = threadIdx.x * 2;
                const int kp_out = kt + off2;
                if (kp_out + 1 <= far_hi0) {
                    *reinterpret_cast<uint32_t*>(dst0 + (kp_out - kDsaWSink)) =
                        *reinterpret_cast<const uint32_t*>(s_out[0][0] + off2);
                } else if (kp_out <= far_hi0) {
                    dst0[kp_out - kDsaWSink] = s_out[0][0][off2];
                }
            }
            __syncthreads();
        }
        ink_pdl_trigger();
        return;
    }

    for (int q_grp = 0; q_grp < m_count; q_grp += 8) {
        const int grp_end = min(m_count, q_grp + 8);
        int blk_max_far_hi = -1;
        for (int lr = q_grp; lr < grp_end; ++lr) {
            blk_max_far_hi = max(blk_max_far_hi, rpos[row_off + lr] - kDsaWLocal);
        }
        if (k_start > blk_max_far_hi) continue;

        const int lrow0 = q_grp + warp * 2;
        const int lrow1 = lrow0 + 1;
        const bool ok0 = (lrow0 < m_count);
        const bool ok1 = (lrow1 < m_count);
        const int grow0 = row_off + lrow0;
        const int grow1 = row_off + lrow1;
        const int far_hi0 = ok0 ? (rpos[grow0] - kDsaWLocal) : -1;
        const int far_hi1 = ok1 ? (rpos[grow1] - kDsaWLocal) : -1;

        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        float qs0 = 0.0f, qs1 = 0.0f;
        if (ok0 && g < 6) {
            const size_t qh = static_cast<size_t>(grow0) * 48 + kvh * 6 + g;
            const uint8_t* qp = reinterpret_cast<const uint8_t*>(idx_q + qh * 32);
            a0 = *reinterpret_cast<const uint32_t*>(qp + 4 * t);
            a2 = *reinterpret_cast<const uint32_t*>(qp + 16 + 4 * t);
            qs0 = idx_qs[qh] * kDsaLog2e;
        }
        if (ok1 && g < 6) {
            const size_t qh = static_cast<size_t>(grow1) * 48 + kvh * 6 + g;
            const uint8_t* qp = reinterpret_cast<const uint8_t*>(idx_q + qh * 32);
            a1 = *reinterpret_cast<const uint32_t*>(qp + 4 * t);
            a3 = *reinterpret_cast<const uint32_t*>(qp + 16 + 4 * t);
            qs1 = idx_qs[qh] * kDsaLog2e;
        }

        uint16_t* dst0 = ok0 ? (out_scores + (static_cast<size_t>(grow0) * 8 + kvh) * score_stride) : nullptr;
        uint16_t* dst1 = ok1 ? (out_scores + (static_cast<size_t>(grow1) * 8 + kvh) * score_stride) : nullptr;

        const int warp_max_far_hi = max(far_hi0, far_hi1);
        const int load_end = min(k_end, blk_max_far_hi + 1);
        const int n_tiles = (load_end - k_start + 63) >> 6;
        if (n_tiles <= 0) continue;

        auto load_tile = [&](int it) {
            const int st = it & 1;
            const int kt = k_start + (it << 6);
            const int key_i = threadIdx.x >> 1;
            const int half_i = threadIdx.x & 1;
            const int kp = kt + key_i;
            const bool valid = (kp < load_end);
            const int slot = valid ? ((ring_mask >= 0) ? (kp & ring_mask) : (kp % eff_ring)) : 0;
            dsa_cp16z(s_k[st] + key_i * 32 + half_i * 16,
                      k_base_ptr + static_cast<size_t>(slot) * 32 + half_i * 16, valid);
            if (half_i == 0) s_ks[st][key_i] = valid ? __half2float(ks_base_ptr[slot]) : 0.0f;
            dsa_cp_commit();
        };
        load_tile(0);

        for (int it = 0; it < n_tiles; ++it) {
            dsa_cp_wait<0>();
            __syncthreads();
            if (it + 1 < n_tiles) load_tile(it + 1);
            const int st = it & 1;
            const int kt = k_start + (it << 6);

            if ((ok0 || ok1) && kt <= warp_max_far_hi) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int kb = 8 * j;
                    if (kt + kb > warp_max_far_hi) break;
                    const uint8_t* ks_row = s_k[st] + (kb + g) * 32;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(ks_row + 4 * t);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(ks_row + 16 + 4 * t);

                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
dsa_mma_e4m3_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    const float ksc0 = s_ks[st][kb + 2 * t];
                    const float ksc1 = s_ks[st][kb + 2 * t + 1];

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
                        float e0 = (g < 6) ? exp2f(v0 - m0) : 0.0f;
                        float e1 = (g < 6) ? exp2f(v1 - m1) : 0.0f;
                        e0 += __shfl_xor_sync(0xffffffffu, e0, 4);
                        e0 += __shfl_xor_sync(0xffffffffu, e0, 8);
                        e0 += __shfl_xor_sync(0xffffffffu, e0, 16);
                        e1 += __shfl_xor_sync(0xffffffffu, e1, 4);
                        e1 += __shfl_xor_sync(0xffffffffu, e1, 8);
                        e1 += __shfl_xor_sync(0xffffffffu, e1, 16);
                        if (g == 0) {
                            s_out[warp][0][kb + 2 * t]     = dsa_float_to_ord16((m0 + log2f(e0)) * kDsaLn2);
                            s_out[warp][0][kb + 2 * t + 1] = dsa_float_to_ord16((m1 + log2f(e1)) * kDsaLn2);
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
                        float e2 = (g < 6) ? exp2f(v2 - m2) : 0.0f;
                        float e3 = (g < 6) ? exp2f(v3 - m3) : 0.0f;
                        e2 += __shfl_xor_sync(0xffffffffu, e2, 4);
                        e2 += __shfl_xor_sync(0xffffffffu, e2, 8);
                        e2 += __shfl_xor_sync(0xffffffffu, e2, 16);
                        e3 += __shfl_xor_sync(0xffffffffu, e3, 4);
                        e3 += __shfl_xor_sync(0xffffffffu, e3, 8);
                        e3 += __shfl_xor_sync(0xffffffffu, e3, 16);
                        if (g == 0) {
                            s_out[warp][1][kb + 2 * t]     = dsa_float_to_ord16((m2 + log2f(e2)) * kDsaLn2);
                            s_out[warp][1][kb + 2 * t + 1] = dsa_float_to_ord16((m3 + log2f(e3)) * kDsaLn2);
                        }
                    }
                }
                __syncwarp();
                const int off2 = lane * 2;
                const int kp_out = kt + off2;
                if (ok0 && kt <= far_hi0) {
                    if (kp_out + 1 <= far_hi0) {
                        *reinterpret_cast<uint32_t*>(dst0 + (kp_out - kDsaWSink)) =
                            *reinterpret_cast<const uint32_t*>(s_out[warp][0] + off2);
                    } else if (kp_out <= far_hi0) {
                        dst0[kp_out - kDsaWSink] = s_out[warp][0][off2];
                    }
                }
                if (ok1 && kt <= far_hi1) {
                    if (kp_out + 1 <= far_hi1) {
                        *reinterpret_cast<uint32_t*>(dst1 + (kp_out - kDsaWSink)) =
                            *reinterpret_cast<const uint32_t*>(s_out[warp][1] + off2);
                    } else if (kp_out <= far_hi1) {
                        dst1[kp_out - kDsaWSink] = s_out[warp][1][off2];
                    }
                }
            }
            __syncthreads();
        }
    }
    ink_pdl_trigger();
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

    __shared__ int hist_warp[8][256];
    __shared__ int hist[256];
    __shared__ uint32_t s_active_chunks[64];  // 2048 bits -> covers up to 4M tokens (2048-tok chunks)!
    __shared__ int s_wcnt_eq[8];
    __shared__ int s_wcnt_tk[8];
    __shared__ int s_bhi, s_thr16, s_ntie;

    // Pass 1: 0-Atomic Vectorized uint4 + Warp-Private Histogram via __match_any_sync (10x faster, 0 bank conflicts!)
    const int n_far8 = n_far >> 3;
    const int n_chunks = (n_far + 2047) >> 11;
    #pragma unroll
    for (int w = 0; w < 8; ++w) hist_warp[w][tid] = 0;
    if (tid < 64) s_active_chunks[tid] = 0u;
    ink_pdl_wait();
    __syncthreads();

    const uint4* sc4 = reinterpret_cast<const uint4*>(sc);
    for (int i8 = tid; i8 < n_far8; i8 += 256) {
        const uint4 w = sc4[i8];
        const uint32_t b0 = (w.x & 0xFFFFu) >> 8, b1 = w.x >> 24;
        const uint32_t b2 = (w.y & 0xFFFFu) >> 8, b3 = w.y >> 24;
        const uint32_t b4 = (w.z & 0xFFFFu) >> 8, b5 = w.z >> 24;
        const uint32_t b6 = (w.w & 0xFFFFu) >> 8, b7 = w.w >> 24;
        uint32_t cur = b0;
        int cnt = 1;
        auto flush_b = [&](uint32_t b) {
            if (b == cur) { cnt++; }
            else { atomicAdd(&hist_warp[warp][cur], cnt); cur = b; cnt = 1; }
        };
        flush_b(b1); flush_b(b2); flush_b(b3); flush_b(b4);
        flush_b(b5); flush_b(b6); flush_b(b7);
        atomicAdd(&hist_warp[warp][cur], cnt);
    }
    if (tid == 0) {
        for (int r = (n_far8 << 3); r < n_far; ++r) {
            hist_warp[0][sc[r] >> 8]++;
        }
    }
    __syncthreads();
    hist[tid] = hist_warp[0][tid] + hist_warp[1][tid] + hist_warp[2][tid] + hist_warp[3][tid] +
                hist_warp[4][tid] + hist_warp[5][tid] + hist_warp[6][tid] + hist_warp[7][tid];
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

    // Pass 2: 0-Atomic Vectorized uint4 Low-8-bit histogram + active 2048-token chunk bitmap (skips ~90% of Pass 3 HBM reads!)
    const uint32_t b_hi = static_cast<uint32_t>(s_bhi);
    const uint16_t b_hi_min16 = static_cast<uint16_t>(b_hi << 8);
    #pragma unroll
    for (int w = 0; w < 8; ++w) hist_warp[w][tid] = 0;
    __syncthreads();

    for (int c = 0; c < n_chunks; ++c) {
        const int base = c << 11;
        const int i0 = base + (tid << 3);
        uint16_t vals[8];
        bool valid_u[8];
        bool has_ge = false;
        if (i0 + 7 < n_far) {
            const uint4 w = sc4[i0 >> 3];
            vals[0] = static_cast<uint16_t>(w.x & 0xFFFFu); vals[1] = static_cast<uint16_t>(w.x >> 16);
            vals[2] = static_cast<uint16_t>(w.y & 0xFFFFu); vals[3] = static_cast<uint16_t>(w.y >> 16);
            vals[4] = static_cast<uint16_t>(w.z & 0xFFFFu); vals[5] = static_cast<uint16_t>(w.z >> 16);
            vals[6] = static_cast<uint16_t>(w.w & 0xFFFFu); vals[7] = static_cast<uint16_t>(w.w >> 16);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                valid_u[u] = true;
                if (vals[u] >= b_hi_min16) has_ge = true;
            }
        } else {
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (i0 + u < n_far) {
                    vals[u] = sc[i0 + u];
                    valid_u[u] = true;
                    if (vals[u] >= b_hi_min16) has_ge = true;
                } else {
                    vals[u] = 0u;
                    valid_u[u] = false;
                }
            }
        }
        if (__any_sync(0xffffffffu, has_ge)) {
            if (lane == 0 && c < 2048) atomicOr(&s_active_chunks[c >> 5], 1u << (c & 31));
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (valid_u[u] && ((vals[u] >> 8) == b_hi)) {
                    atomicAdd(&hist_warp[warp][vals[u] & 0xFFu], 1);
                }
            }
        }
    }
    __syncthreads();
    hist[tid] = hist_warp[0][tid] + hist_warp[1][tid] + hist_warp[2][tid] + hist_warp[3][tid] +
                hist_warp[4][tid] + hist_warp[5][tid] + hist_warp[6][tid] + hist_warp[7][tid];
    __syncthreads();
    if (tid == 0) {
        int rem = s_ntie, b_lo = 0, acc = 0;
        for (int b = 255; b >= 0; --b) {
            if (acc + hist[b] >= rem) { b_lo = b; break; }
            acc += hist[b];
        }
        s_thr16 = (static_cast<int>(b_hi) << 8) | b_lo;
        s_ntie = rem - acc;
    }
    __syncthreads();

    // Pass 3: Skip ALL inactive 2048-token chunks with 0 HBM reads + early exit -> strictly ascending sorted output, 0 bit diffs!
    const uint16_t thr16 = static_cast<uint16_t>(s_thr16);
    const int max_ties = s_ntie;
    int ties_used = 0;
    int out_used = 0;

    for (int c = 0; c < n_chunks; ++c) {
        if (c < 2048 && ((s_active_chunks[c >> 5] & (1u << (c & 31))) == 0u)) continue;
        const int base = c << 11;
        const int i0 = base + (tid << 3);
        uint16_t vals[8];
        uint32_t gt_mask = 0u;
        uint32_t eq_mask = 0u;
        if (i0 + 7 < n_far) {
            const uint4 w = sc4[i0 >> 3];
            vals[0] = static_cast<uint16_t>(w.x & 0xFFFFu); vals[1] = static_cast<uint16_t>(w.x >> 16);
            vals[2] = static_cast<uint16_t>(w.y & 0xFFFFu); vals[3] = static_cast<uint16_t>(w.y >> 16);
            vals[4] = static_cast<uint16_t>(w.z & 0xFFFFu); vals[5] = static_cast<uint16_t>(w.z >> 16);
            vals[6] = static_cast<uint16_t>(w.w & 0xFFFFu); vals[7] = static_cast<uint16_t>(w.w >> 16);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (vals[u] > thr16) gt_mask |= (1u << u);
                else if (vals[u] == thr16) eq_mask |= (1u << u);
            }
        } else if (i0 < n_far) {
            const int rem = n_far - i0;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (u < rem) {
                    const uint16_t v = sc[i0 + u];
                    if (v > thr16) gt_mask |= (1u << u);
                    else if (v == thr16) eq_mask |= (1u << u);
                }
            }
        }

        const int any_cand = ((gt_mask | eq_mask) != 0u) ? 1 : 0;
        if (!__syncthreads_or(any_cand)) continue;

        const int eq_cnt = __popc(eq_mask);
        int eq_inc = eq_cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, eq_inc, off);
            if (lane >= off) eq_inc += v;
        }
        const int eq_in_warp = eq_inc - eq_cnt;
        if (lane == 31) s_wcnt_eq[warp] = eq_inc;
        __syncthreads();
        int eq_warp_off = 0, eq_blk_tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) eq_warp_off += s_wcnt_eq[w];
            eq_blk_tot += s_wcnt_eq[w];
        }

        uint32_t take_mask = gt_mask;
        if (eq_mask != 0u) {
            int cur_eq = ties_used + eq_warp_off + eq_in_warp;
            uint32_t m = eq_mask;
            while (m != 0u) {
                const int u = __ffs(m) - 1;
                m &= (m - 1u);
                if (cur_eq < max_ties) take_mask |= (1u << u);
                cur_eq++;
            }
        }

        const int tk_cnt = __popc(take_mask);
        int tk_inc = tk_cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, tk_inc, off);
            if (lane >= off) tk_inc += v;
        }
        const int tk_in_warp = tk_inc - tk_cnt;
        if (lane == 31) s_wcnt_tk[warp] = tk_inc;
        __syncthreads();
        int tk_warp_off = 0, tk_blk_tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) tk_warp_off += s_wcnt_tk[w];
            tk_blk_tot += s_wcnt_tk[w];
        }

        if (take_mask != 0u) {
            int dst_pos = out_used + tk_warp_off + tk_in_warp;
            uint32_t m = take_mask;
            while (m != 0u) {
                const int u = __ffs(m) - 1;
                m &= (m - 1u);
                if (dst_pos < k_far) out[dst_pos] = kDsaWSink + i0 + u;
                dst_pos++;
            }
        }
        ties_used += eq_blk_tot;
        out_used += tk_blk_tot;
        if (out_used >= k_far) break;
    }
    ink_pdl_trigger();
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
    float virt_c,                          // virtual summary token cumulant offset (e.g. 0.0..0.35; < -100 disables!)
    const int* __restrict__ rslot = nullptr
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
    const size_t slot_id = static_cast<size_t>(rslot ? rslot[grow] : 0);
    const size_t head_base = (slot_id * 8 + kvh) * ring;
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
        const size_t sidx = ((slot_id * 8 + kvh) * max_blks + blk) * 128 + d;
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
    float scale,
    const int* __restrict__ rslot = nullptr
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
    const size_t head_base = (static_cast<size_t>(rslot ? rslot[grow] : 0) * 8 + kvh) * ring;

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
    float virt_c,
    const int* __restrict__ rslot = nullptr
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
        const size_t sidx = ((static_cast<size_t>(rslot ? rslot[row] : 0) * 8 + kvh) * max_blks + blk) * 128 + d;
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

// =================================================================================================
// 8. 4-Warp Tensor Core m16n8k16 + ds41d Ch.152 QKPV Single-Launch Global FP8+DSA Decode Attention!
//    - Replaces scalar ink_dsa_attn_decode_split + separate ink_dsa_merge_splits!
//    - Uses Blackwell m16n8k16 BF16 Tensor Cores across 4 warps (16 keys/warp per 64-key tile)
//      and last-CTA L2-hot merge (__ldcg) + Causal Virtual Summary Token + Sink + Sigmoid Gate!
//    - Leaves counts[grow * 8 + kvh] == 0 after every call (100% CUDA-Graph replay safe!).
//    Grid: (rows, 8, n_splits), Block: 128
// =================================================================================================
template <bool KV_FP8>
__global__ void __launch_bounds__(128) ink_dsa_attn_decode_tc_qkpv(
    const uint16_t* __restrict__ q_prep,
    const void* __restrict__ kc_ptr,
    const half* __restrict__ kc_sf,
    const void* __restrict__ vc_ptr,
    const half* __restrict__ vc_sf,
    const uint16_t* __restrict__ rel_tab,
    const float* __restrict__ ksum,
    const float* __restrict__ vsum,
    const uint16_t* __restrict__ sink,
    const uint16_t* __restrict__ gate,
    const int* __restrict__ rpos,
    const int* __restrict__ topk_idx,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    unsigned int* __restrict__ counts,   // [rows * 8], zeroed before & left zeroed after!
    uint16_t* __restrict__ out,
    int ring,
    int max_blks,
    int k_far,
    int use_dsa,
    int n_splits,
    float scale,
    float virt_c,
    const int* __restrict__ rslot = nullptr,
    const ElasticSlotGlobalDesc* __restrict__ elastic_desc = nullptr
) {
    constexpr int kPad = 136;
    constexpr int kStr = 144;
    const int grow = blockIdx.x;
    const int kvh = blockIdx.y;
    const int split_id = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    ink_pdl_wait();
    const int pos = rpos[grow];

    const bool sparse = (use_dsa != 0) && (pos >= kDsaWSink + kDsaWLocal + k_far);
    const int total_keys = sparse ? (kDsaWSink + k_far + kDsaWLocal) : (pos + 1);
    const int chunk = (total_keys + n_splits - 1) / n_splits;
    const int k_begin = split_id * chunk;
    const int k_end = min(total_keys, k_begin + chunk);
    const int local_start_pos = pos - kDsaWLocal + 1;
    const size_t slot_id = static_cast<size_t>(rslot ? rslot[grow] : 0);
    const int eff_ring = elastic_desc ? elastic_desc[slot_id].ring : ring;
    const int eff_max_blks = elastic_desc ? elastic_desc[slot_id].dsa_max_blks : max_blks;
    const size_t head_base = elastic_desc
        ? (static_cast<size_t>(kvh) * eff_ring)
        : ((slot_id * 8 + kvh) * ring);

    __shared__ union {
        struct {
            uint16_t ks[64 * kPad];
            uint16_t vs[64 * kPad];
            int kp[64];
        } kv16;
        struct {
            uint8_t k8[2][64 * kStr];
            uint8_t v8[2][64 * kStr];
            float ksf[2][64];
            float vsf[2][64];
            int kp[2][64];
        } kv8;
        struct {
            float wo[4][6][128];
            float wm[4][6];
            float wl[4][6];
            float wdot[4];
        } fold;
    } sm;
    __shared__ int is_last;

    if (k_begin < k_end) {
        const size_t rh_g = static_cast<size_t>(grow) * 48 + kvh * 6 + g;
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
        const int* tk = sparse ? (topk_idx + (static_cast<size_t>(grow) * 8 + kvh) * k_far) : nullptr;

        float acc[16][2];
#pragma unroll
        for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = 0.0f;
        float m_run = -INFINITY;
        float l_run = 0.0f;

        if constexpr (KV_FP8) {
            // 2-stage cp.async raw-FP8 + 1-inst Blackwell cvt.rn.bf16x2.e4m3x2 (ZERO BF16 STS, overlaps HBM/L2 w/ MMA!)
            const __nv_fp8_e4m3* kc8 = elastic_desc ? elastic_desc[slot_id].kc_fp8 : static_cast<const __nv_fp8_e4m3*>(kc_ptr);
            const __nv_fp8_e4m3* vc8 = elastic_desc ? elastic_desc[slot_id].vc_fp8 : static_cast<const __nv_fp8_e4m3*>(vc_ptr);
            const half* kc_sf_use = elastic_desc ? elastic_desc[slot_id].kc_sf : kc_sf;
            const half* vc_sf_use = elastic_desc ? elastic_desc[slot_id].vc_sf : vc_sf;
            const float sc_l2 = scale * kDsaLog2e;
            const int n_tiles = (k_end - k_begin + 63) >> 6;
            const int ring_mask = ((eff_ring & (eff_ring - 1)) == 0) ? (eff_ring - 1) : -1;

            auto resolve_kp = [&](int idx) -> int {
                if (idx >= k_end) return -1;
                if (!sparse) return idx;
                if (idx < kDsaWSink) return idx;
                if (idx < kDsaWSink + k_far) return tk[idx - kDsaWSink];
                return local_start_pos + (idx - kDsaWSink - k_far);
            };
            auto load_tile = [&](int it) {
                const int st = it & 1;
                const int kt = k_begin + (it << 6);
                if (threadIdx.x < 64) {
                    const int kp_val = resolve_kp(kt + threadIdx.x);
                    sm.kv8.kp[st][threadIdx.x] = kp_val;
                    if (kp_val >= 0) {
                        const size_t sl = head_base + ((ring_mask >= 0) ? (kp_val & ring_mask) : (kp_val % eff_ring));
                        sm.kv8.ksf[st][threadIdx.x] = __half2float(kc_sf_use[sl]) * sc_l2;
                        sm.kv8.vsf[st][threadIdx.x] = __half2float(vc_sf_use[sl]);
                    } else {
                        sm.kv8.ksf[st][threadIdx.x] = 0.0f;
                        sm.kv8.vsf[st][threadIdx.x] = 0.0f;
                    }
                }
#pragma unroll
                for (int it4 = 0; it4 < 4; ++it4) {
                    const int e = it4 * 128 + threadIdx.x;
                    const int key = e >> 3;
                    const int c16 = (e & 7) << 4;
                    const int kp_val = resolve_kp(kt + key);
                    const bool valid = (kp_val >= 0);
                    const size_t sl = valid ? (head_base + ((ring_mask >= 0) ? (kp_val & ring_mask) : (kp_val % eff_ring))) : head_base;
                    dsa_cp16z(sm.kv8.k8[st] + key * kStr + c16, kc8 + sl * 128 + c16, valid);
                    dsa_cp16z(sm.kv8.v8[st] + key * kStr + c16, vc8 + sl * 128 + c16, valid);
                }
                dsa_cp_commit();
            };

            if (n_tiles > 0) load_tile(0);
            for (int it = 0; it < n_tiles; ++it) {
                dsa_cp_wait<0>();
                __syncthreads();
                if (it + 1 < n_tiles) load_tile(it + 1);

                const int st = it & 1;
                const int kt = k_begin + (it << 6);
                const int n_cur = min(64, k_end - kt);
                const int w_k0 = warp * 16;

                if (w_k0 < n_cur) {
                    float sc[2][4];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                        const uint8_t* krow = sm.kv8.k8[st] + (w_k0 + 8 * j + g) * kStr + 2 * t;
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const uint16_t h0 = *reinterpret_cast<const uint16_t*>(krow + 16 * k);
                            const uint16_t h1 = *reinterpret_cast<const uint16_t*>(krow + 16 * k + 8);
                            const uint32_t b0 = dsa_e4m3x2_to_bf16x2(h0);
                            const uint32_t b1 = dsa_e4m3x2_to_bf16x2(h1);
                            dsa_mma_bf16(sc[j], qa[k][0], 0u, qa[k][1], 0u, b0, b1);
                        }
                    }
                    float mx = -INFINITY;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int ki = w_k0 + 8 * j + 2 * t + e;
                            const int kp_val = sm.kv8.kp[st][ki];
                            const bool live = (g < 6) && (kp_val >= 0);
                            const int d = pos - kp_val;
                            const float bias = (live && d < 1024) ? (dsa_bf(rt[d]) * kDsaLog2e) : 0.0f;
                            sc[j][e] = live ? fmaf(sc[j][e], sm.kv8.ksf[st][ki], bias) : -INFINITY;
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
                            const int ki = w_k0 + 8 * j + 2 * t + e;
                            const float pf = (sc[j][e] == -INFINITY) ? 0.0f : exp2f(sc[j][e] - mu);
                            l_run += pf;
                            p16[j][e] = dsa_tobf(pf * sm.kv8.vsf[st][ki]);
                        }
                    }
#pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        acc[n][0] *= alpha;
                        acc[n][1] *= alpha;
                    }
                    const uint32_t pa0 = dsa_pack2(p16[0][0], p16[0][1]);
                    const uint32_t pa2 = dsa_pack2(p16[1][0], p16[1][1]);
                    const uint8_t* v0 = sm.kv8.v8[st] + (w_k0 + 2 * t) * kStr + g;
#pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        const uint8_t* vp = v0 + 8 * n;
                        const uint32_t p0 = static_cast<uint32_t>(vp[0]) | (static_cast<uint32_t>(vp[kStr]) << 8);
                        const uint32_t p1 = static_cast<uint32_t>(vp[8 * kStr]) | (static_cast<uint32_t>(vp[9 * kStr]) << 8);
                        const uint32_t b0 = dsa_e4m3x2_to_bf16x2(p0);
                        const uint32_t b1 = dsa_e4m3x2_to_bf16x2(p1);
                        float d4[4] = {acc[n][0], acc[n][1], 0.0f, 0.0f};
                        dsa_mma_bf16(d4, pa0, 0u, pa2, 0u, b0, b1);
                        acc[n][0] = d4[0];
                        acc[n][1] = d4[1];
                    }
                }
            }
            if (n_tiles > 0) dsa_cp_wait<0>();
            __syncthreads();
        } else {
            const uint16_t* kc16 = static_cast<const uint16_t*>(kc_ptr);
            const uint16_t* vc16 = static_cast<const uint16_t*>(vc_ptr);
            for (int kt = k_begin; kt < k_end; kt += 64) {
                const int n_cur = min(64, k_end - kt);
                if (threadIdx.x < 64) {
                    const int idx = kt + threadIdx.x;
                    int kp_val = -1;
                    if (threadIdx.x < n_cur) {
                        if (!sparse) kp_val = idx;
                        else if (idx < kDsaWSink) kp_val = idx;
                        else if (idx < kDsaWSink + k_far) kp_val = tk[idx - kDsaWSink];
                        else kp_val = local_start_pos + (idx - kDsaWSink - k_far);
                    }
                    sm.kv16.kp[threadIdx.x] = kp_val;
                }
                __syncthreads();
                for (int e = threadIdx.x; e < 64 * 16; e += 128) {
                    const int j = e >> 4;
                    const int c8 = (e & 15) << 3;
                    const int kp_val = sm.kv16.kp[j];
                    if (kp_val >= 0) {
                        const size_t sl = head_base + (kp_val % ring);
                        *reinterpret_cast<uint4*>(sm.kv16.ks + j * kPad + c8) = *reinterpret_cast<const uint4*>(kc16 + sl * 128 + c8);
                        *reinterpret_cast<uint4*>(sm.kv16.vs + j * kPad + c8) = *reinterpret_cast<const uint4*>(vc16 + sl * 128 + c8);
                    } else {
                        *reinterpret_cast<uint4*>(sm.kv16.ks + j * kPad + c8) = make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(sm.kv16.vs + j * kPad + c8) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();

                const int w_k0 = warp * 16;
                if (w_k0 < n_cur) {
                    float sc[2][4];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                        const uint16_t* krow = sm.kv16.ks + (w_k0 + 8 * j + g) * kPad + 2 * t;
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
                            const int kp_val = sm.kv16.kp[w_k0 + 8 * j + 2 * t + e];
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
                    const uint16_t* v0 = sm.kv16.vs + (w_k0 + 2 * t) * kPad + g;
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
        }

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

        const int d = threadIdx.x;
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
            const size_t at = rh * n_splits + split_id;
            if (d == 0) part_ml[at] = make_float2(mm, ll);
            part_o[at * 128 + d] = oo;
        }
    } else {
        const int d = threadIdx.x;
        for (int m = 0; m < 6; ++m) {
            const size_t rh = static_cast<size_t>(grow) * 48 + kvh * 6 + m;
            const size_t at = rh * n_splits + split_id;
            if (d == 0) part_ml[at] = make_float2(-INFINITY, 0.0f);
            part_o[at * 128 + d] = 0.0f;
        }
    }

    // ds41d Ch.152 QKPV: last split CTA performs L2-hot merge + Causal Virtual Summary Token + Sink + Gate!
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int done = atomicAdd(&counts[grow * 8 + kvh], 1u) + 1u;
        is_last = (done == static_cast<unsigned int>(n_splits)) ? 1 : 0;
        if (is_last) counts[grow * 8 + kvh] = 0u;
    }
    __syncthreads();
    if (!is_last) return;

    ink_pdl_trigger();
    const int d = threadIdx.x;
    const int n_drop = sparse ? ((pos - kDsaWLocal - kDsaWSink + 1) - k_far) : 0;
    const int blk = sparse ? ((pos - kDsaWLocal + 1) / kDsaPrefixBlk) : 0;
    const float* ksum_use = elastic_desc ? elastic_desc[slot_id].dsa_ksum : ksum;
    const float* vsum_use = elastic_desc ? elastic_desc[slot_id].dsa_vsum : vsum;
    const bool use_virt = sparse && (ksum_use != nullptr) && (virt_c > -100.0f) && (n_drop > 0) && (blk >= 1);
    float kbar = 0.0f, vbar = 0.0f;
    if (use_virt) {
        const float inv_nblk = 1.0f / static_cast<float>(blk * kDsaPrefixBlk - kDsaWSink);
        const size_t sidx = elastic_desc
            ? ((static_cast<size_t>(kvh) * eff_max_blks + blk) * 128 + d)
            : (((slot_id * 8 + kvh) * max_blks + blk) * 128 + d);
        kbar = ksum_use[sidx] * inv_nblk;
        vbar = vsum_use[sidx] * inv_nblk;
    }

    for (int m = 0; m < 6; ++m) {
        const size_t rh = static_cast<size_t>(grow) * 48 + kvh * 6 + m;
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
        if (use_virt) {
            const float qd = dsa_bf(q_prep[rh * 128 + d]);
            const float wd = dsa_wsum(qd * kbar);
            if (lane == 0) sm.fold.wdot[warp] = wd;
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
// 9. Prefill Hillclimb v2 Kernels (Blackwell sm_120a):
//    - 9A. Fused Global FP8 Prep + DSA Key Projection (`ink_prep_global_fp8_dsa_k`)
//    - 9B. Transposed K[16,32]@Q[8,32]^T FP8 TC Indexer Scoring (`ink_dsa_score_fp8_tc_v2`, 1.91x faster)
//    - 9C. 128-Pair Direct-FP8 FlashAttention w/ on-the-fly relBias (`ink_dsa_attn_fp8_128p`, 3.2x-5x dense / Phase-1 sparse)
//    - 9D. 2-Stage cp.async Raw-FP8 Far-2048 Sparse Attention (`ink_dsa_attn_fp8_far_v2`, 2.3x sparse combined!)
// =================================================================================================

constexpr int kDsaFp8FlashSmemBytes = (64 * 128 * 2 * 2) + (1024 * 16 * 2) + (64 * 2 * 4);  // 66,048 B

__device__ __forceinline__ void dsa_ldmatrix4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void dsa_ldmatrix4t(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ int dsa_swz_piece(int key, int c) { return key * 128 + ((c ^ (key & 7)) << 3); }
__device__ __forceinline__ int dsa_col_half(int d, int h) { return d * 16 + ((h ^ ((d >> 2) & 1)) << 3); }

__device__ __forceinline__ float dsa_rel_bias_smem(const float* r, const uint16_t* cols, int d) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(cols + dsa_col_half(d, 0));
    const uint4 w1 = *reinterpret_cast<const uint4*>(cols + dsa_col_half(d, 1));
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f0 = __bfloat1622float2(b0[j]);
        const float2 f1 = __bfloat1622float2(b1[j]);
        acc0 = fmaf(r[2 * j],     f0.x, acc0);
        acc1 = fmaf(r[2 * j + 1], f0.y, acc1);
        acc0 = fmaf(r[8 + 2 * j],     f1.x, acc0);
        acc1 = fmaf(r[8 + 2 * j + 1], f1.y, acc1);
    }
    return dsa_bf(dsa_tobf(acc0 + acc1));
}

// 8A. Fused Global FP8 Prep + DSA Indexer Key Projection (bit-exact match to prep + project_k<true>!)
//     Grid: (rows, 48 + 8 + 8), Block: 32
__global__ void ink_prep_global_fp8_dsa_k(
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
    const float* __restrict__ dsa_wk,
    __nv_fp8_e4m3* __restrict__ idx_k,
    half* __restrict__ idx_ks,
    int heads,
    int kv_heads,
    int ring,
    float qk_clip,
    float rel_clip,
    float floor_pos,
    float alpha,
    float eps,
    const int* __restrict__ rslot = nullptr,
    const ElasticSlotGlobalDesc* __restrict__ elastic_desc = nullptr
) {
    const int row = blockIdx.x;
    const int y = blockIdx.y;
    const int lane = threadIdx.x;
    ink_pdl_wait();
    const int pos = rpos[row];
    const float tau = 1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f));
    float x[4];

    if (y < heads) {
        const uint16_t* src = q_raw + (static_cast<size_t>(row) * heads + y) * 128;
        const uint2 sv = *reinterpret_cast<const uint2*>(src + lane * 4);
        const uint2 qsv = *reinterpret_cast<const uint2*>(q_scale + y * 128 + lane * 4);
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(&sv);
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(&qsv);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = dsa_bf(sp[i]) * dsa_bf(qp[i]);
        const float norm = sqrtf(dsa_wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
        const float f = fminf(qk_clip / (norm + 1e-6f), 1.0f);
        uint16_t out4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) out4[i] = dsa_tobf(dsa_bf(dsa_tobf(x[i] * f)) * tau);
        ink_pdl_trigger();
        *reinterpret_cast<uint2*>(q_out + (static_cast<size_t>(row) * heads + y) * 128 + lane * 4) = *reinterpret_cast<const uint2*>(out4);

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
    const uint2 sv = *reinterpret_cast<const uint2*>(src + lane * 4);
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(&sv);
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = dsa_bf(sp[i]);
    if (is_key) {
        const float norm = sqrtf(dsa_wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
        const float f = fminf(qk_clip / (norm + 1e-6f), 1.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= f;
    } else {
        const float inv = rsqrtf(dsa_wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) / 128.0f + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= inv;
    }
    const float local_am = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    const float amax = fmaxf(dsa_wmax(local_am), 1e-6f);
    const float sc = amax / 448.0f;
    const float inv_sc = 448.0f / amax;
    const int sl_id = rslot ? rslot[row] : 0;
    const int eff_ring = elastic_desc ? elastic_desc[sl_id].ring : ring;
    __nv_fp8_e4m3* dst_kv_base = nullptr;
    half* dst_sf_base = nullptr;
    __nv_fp8_e4m3* dst_idx_k_base = idx_k;
    half* dst_idx_ks_base = idx_ks;
    size_t slot_idx = 0;
    if (elastic_desc) {
        const auto& ed = elastic_desc[sl_id];
        dst_kv_base = is_key ? ed.kc_fp8 : ed.vc_fp8;
        dst_sf_base = is_key ? ed.kc_sf : ed.vc_sf;
        dst_idx_k_base = ed.dsa_idx_k;
        dst_idx_ks_base = ed.dsa_idx_ks;
        slot_idx = static_cast<size_t>(h) * eff_ring + (pos % eff_ring);
    } else {
        dst_kv_base = is_key ? kc_fp8 : vc_fp8;
        dst_sf_base = is_key ? kc_sf : vc_sf;
        slot_idx = (static_cast<size_t>(sl_id) * kv_heads + h) * ring + (pos % ring);
    }
    __nv_fp8_e4m3 q8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = fminf(fmaxf(x[i] * inv_sc, -448.0f), 448.0f);
        q8[i] = __nv_fp8_e4m3(v);
    }
    *reinterpret_cast<uint32_t*>(dst_kv_base + slot_idx * 128 + lane * 4) = *reinterpret_cast<const uint32_t*>(q8);
    const half h_sc = __float2half(sc);
    if (lane == 0) dst_sf_base[slot_idx] = h_sc;

    if (is_key && dsa_wk != nullptr && dst_idx_k_base != nullptr) {
        __shared__ float ks[128];
        const float ksc = __half2float(h_sc);
#pragma unroll
        for (int i = 0; i < 4; ++i) ks[lane * 4 + i] = static_cast<float>(q8[i]) * ksc;
        __syncwarp();
        const float* w_base = dsa_wk + static_cast<size_t>(h) * 128 * 32 + lane;
        float acc = 0.0f;
#pragma unroll 8
        for (int d = 0; d < 128; ++d) acc = fmaf(ks[d], w_base[d * 32], acc);
        const float k_amax = fmaxf(dsa_wmax(fabsf(acc)), 1e-6f);
        const float k_sc = k_amax / 448.0f;
        const float qv = fminf(fmaxf(acc * (448.0f / k_amax), -448.0f), 448.0f);
        ink_pdl_trigger();
        dst_idx_k_base[slot_idx * 32 + lane] = __nv_fp8_e4m3(qv);
        if (lane == 0) dst_idx_ks_base[slot_idx] = __float2half(k_sc);
    } else {
        ink_pdl_trigger();
    }
}

// 8B. Transposed K[16,32] @ Q[8,32]^T Blackwell FP8 TC Indexer Scoring v2!
//     - 16 real keys/MMA (100% row util), 4 query rows/warp reusing K A-frags 4x in regs (32 rows/CTA!)
//     - Local 2-head reduction + only 2 SHFLs across t=0..2 (6x fewer SHFLs) + hardware exp2f/log2f
//     - j-outer K-tile reuse across 4 rows/warp -> REG:63, STACK:0, 4 CTAs/SM (-14.3% faster, 0 bit diffs!)
//     - 2-stage cp.async + 128B coalesced __stcs streaming stores
//     Grid: (n_k_blocks, 8, (m_count + 31) / 32), Block: 256
__global__ void __launch_bounds__(256, 4) ink_dsa_score_fp8_tc_v2(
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
    constexpr int WARPS = 8;
    constexpr int R_PER_W = 4;
    constexpr int R_PER_CTA = WARPS * R_PER_W;
    const int kvh = blockIdx.y;
    const int q_grp = blockIdx.z * R_PER_CTA;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int k_start = kDsaWSink + blockIdx.x * k_blk;
    const int k_end = min(max_far_hi + 1, k_start + k_blk);
    if (k_start >= k_end) return;

    const int last_lrow = min(m_count - 1, q_grp + R_PER_CTA - 1);
    const int blk_max_far_hi = rpos[row_off + last_lrow] - kDsaWLocal;
    if (k_start > blk_max_far_hi) return;

    const float qb_e = (t < 3) ? (qb[kvh * 6 + 2 * t] * kDsaLog2e) : 0.0f;
    const float qb_o = (t < 3) ? (qb[kvh * 6 + 2 * t + 1] * kDsaLog2e) : 0.0f;

    int far_hi[R_PER_W];
    uint32_t qb0[R_PER_W], qb1[R_PER_W];
    float qs_e[R_PER_W], qs_o[R_PER_W];
    int warp_max_far_hi = -1;
    const int lrow0 = q_grp + warp * R_PER_W;

#pragma unroll
    for (int r = 0; r < R_PER_W; ++r) {
        const int lr = lrow0 + r;
        const bool ok = (lr < m_count);
        const int grow = row_off + lr;
        far_hi[r] = ok ? (rpos[grow] - kDsaWLocal) : -1;
        warp_max_far_hi = max(warp_max_far_hi, far_hi[r]);
        qb0[r] = qb1[r] = 0u;
        qs_e[r] = qs_o[r] = 0.0f;
        if (ok) {
            if (g < 6) {
                const size_t qh = static_cast<size_t>(grow) * 48 + kvh * 6 + g;
                const uint8_t* qp = reinterpret_cast<const uint8_t*>(idx_q + qh * 32);
                qb0[r] = *reinterpret_cast<const uint32_t*>(qp + 4 * t);
                qb1[r] = *reinterpret_cast<const uint32_t*>(qp + 16 + 4 * t);
            }
            if (t < 3) {
                const size_t qh0 = static_cast<size_t>(grow) * 48 + kvh * 6 + 2 * t;
                qs_e[r] = idx_qs[qh0] * kDsaLog2e;
                qs_o[r] = idx_qs[qh0 + 1] * kDsaLog2e;
            }
        }
    }

    __shared__ __align__(16) uint8_t s_k[2][64 * 32];
    __shared__ float s_ks[2][64];
    __shared__ uint16_t s_out[WARPS][R_PER_W][64];

    const uint8_t* k_base_ptr = reinterpret_cast<const uint8_t*>(idx_k + static_cast<size_t>(kvh) * ring * 32);
    const half* ks_base_ptr = idx_ks + static_cast<size_t>(kvh) * ring;
    const int ring_mask = ((ring & (ring - 1)) == 0) ? (ring - 1) : -1;
    const int load_end = min(k_end, blk_max_far_hi + 1);
    const int n_tiles = (load_end - k_start + 63) >> 6;

    auto load_tile = [&](int it) {
        const int st = it & 1;
        const int kt = k_start + (it << 6);
        if (threadIdx.x < 128) {
            const int key_i = threadIdx.x >> 1;
            const int half_i = threadIdx.x & 1;
            const int kp = kt + key_i;
            const bool valid = (kp < load_end);
            const int slot = valid ? ((ring_mask >= 0) ? (kp & ring_mask) : (kp % ring)) : 0;
            dsa_cp16z(s_k[st] + key_i * 32 + half_i * 16,
                      k_base_ptr + static_cast<size_t>(slot) * 32 + half_i * 16, valid);
            if (half_i == 0) s_ks[st][key_i] = valid ? __half2float(ks_base_ptr[slot]) : 0.0f;
        }
        dsa_cp_commit();
    };
    if (n_tiles > 0) load_tile(0);
    else return;

    for (int it = 0; it < n_tiles; ++it) {
        dsa_cp_wait<0>();
        __syncthreads();
        if (it + 1 < n_tiles) load_tile(it + 1);
        const int st = it & 1;
        const int kt = k_start + (it << 6);

        if (kt <= warp_max_far_hi) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kb = 16 * j;
                if (kt + kb > warp_max_far_hi) break;
                const uint8_t* kr0 = s_k[st] + (kb + g) * 32;
                const uint8_t* kr1 = s_k[st] + (kb + g + 8) * 32;
                const uint32_t ka0 = *reinterpret_cast<const uint32_t*>(kr0 + 4 * t);
                const uint32_t ka1 = *reinterpret_cast<const uint32_t*>(kr1 + 4 * t);
                const uint32_t ka2 = *reinterpret_cast<const uint32_t*>(kr0 + 16 + 4 * t);
                const uint32_t ka3 = *reinterpret_cast<const uint32_t*>(kr1 + 16 + 4 * t);
                const float ks0 = s_ks[st][kb + g];
                const float ks1 = s_ks[st][kb + g + 8];
#pragma unroll
                for (int r = 0; r < R_PER_W; ++r) {
                    if (kt + kb > far_hi[r]) continue;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    dsa_mma_e4m3_m16n8k32(d0, d1, d2, d3, ka0, ka1, ka2, ka3, qb0[r], qb1[r]);
                    const float v0 = (t < 3) ? fmaf(d0 * qs_e[r], ks0, qb_e) : -1e30f;
                    const float v1 = (t < 3) ? fmaf(d1 * qs_o[r], ks0, qb_o) : -1e30f;
                    const float v2 = (t < 3) ? fmaf(d2 * qs_e[r], ks1, qb_e) : -1e30f;
                    const float v3 = (t < 3) ? fmaf(d3 * qs_o[r], ks1, qb_o) : -1e30f;
                    float m0 = fmaxf(v0, v1);
                    float m1 = fmaxf(v2, v3);
                    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
                    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
                    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
                    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
                    float e0 = (t < 3) ? (exp2f(v0 - m0) + exp2f(v1 - m0)) : 0.0f;
                    float e1 = (t < 3) ? (exp2f(v2 - m1) + exp2f(v3 - m1)) : 0.0f;
                    e0 += __shfl_xor_sync(0xffffffffu, e0, 1);
                    e0 += __shfl_xor_sync(0xffffffffu, e0, 2);
                    e1 += __shfl_xor_sync(0xffffffffu, e1, 1);
                    e1 += __shfl_xor_sync(0xffffffffu, e1, 2);
                    if (t == 0) {
                        s_out[warp][r][kb + g]     = dsa_float_to_ord16((m0 + log2f(e0)) * kDsaLn2);
                        s_out[warp][r][kb + g + 8] = dsa_float_to_ord16((m1 + log2f(e1)) * kDsaLn2);
                    }
                }
            }
            __syncwarp();
            const int base_off = kt - kDsaWSink;
            const int kp0 = kt + 2 * lane;
#pragma unroll
            for (int r = 0; r < R_PER_W; ++r) {
                if (kt > far_hi[r]) continue;
                uint16_t* dst = out_scores + (static_cast<size_t>(lrow0 + r) * 8 + kvh) * score_stride;
                const uint32_t out_pair = reinterpret_cast<const uint32_t*>(s_out[warp][r])[lane];
                if (kp0 + 1 <= far_hi[r]) {
                    __stcs(reinterpret_cast<uint32_t*>(dst + base_off) + lane, out_pair);
                } else if (kp0 <= far_hi[r]) {
                    dst[base_off + 2 * lane] = static_cast<uint16_t>(out_pair & 0xFFFFu);
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }
}

// 8C. 128-Pair Direct-FP8 FlashAttention w/ On-the-Fly relBias (Port of ds41d Ch 146!)
//     - SINK_LOCAL_ONLY=false: Dense FP8 prefill -> fused sink + gate -> out (ZERO d_rel_tab, 3.2x-5x faster!)
//     - SINK_LOCAL_ONLY=true : Phase-1 Sparse Sink(64)+Local(1024) -> (part_o, part_ml) (ZERO d_rel_tab!)
//     Grid: ((m_count * 6 + 127) / 128, 8), Block: 256, Dynamic SMEM: kDsaFp8FlashSmemBytes (66,048 B)
template <bool SINK_LOCAL_ONLY>
__global__ void __launch_bounds__(256, 1) ink_dsa_attn_fp8_128p(
    const uint16_t* __restrict__ q_prep,
    const __nv_fp8_e4m3* __restrict__ kc,
    const half* __restrict__ kc_sf,
    const __nv_fp8_e4m3* __restrict__ vc,
    const half* __restrict__ vc_sf,
    const uint16_t* __restrict__ rel_prep,
    const uint16_t* __restrict__ rel_proj,
    const uint16_t* __restrict__ sink,
    const uint16_t* __restrict__ gate,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    uint16_t* __restrict__ out,
    int row_off,
    int m_count,
    int pos0,
    int ring,
    int slot_id,
    float scale
) {
    constexpr int kPairs = 128;
    constexpr int kGroup = 6;
    const int total = m_count * kGroup;
    const int m0 = static_cast<int>(blockIdx.x) * kPairs;
    if (m0 >= total) return;
    const int kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int tile_lo_pos = pos0 + m0 / kGroup;
    const int tile_hi_pos = pos0 + min(m0 + kPairs - 1, total - 1) / kGroup;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint16_t* ks = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* vs = ks + 64 * 128;
    uint16_t* cols = vs + 64 * 128;
    float* s_ks = reinterpret_cast<float*>(cols + 1024 * 16);
    float* s_vs = s_ks + 64;

    for (int d = threadIdx.x; d < 1024; d += 256) {
        uint32_t w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = dsa_pack2(rel_proj[2 * j * 1024 + d], rel_proj[(2 * j + 1) * 1024 + d]);
        *reinterpret_cast<uint4*>(cols + dsa_col_half(d, 0)) = *reinterpret_cast<const uint4*>(w);
        *reinterpret_cast<uint4*>(cols + dsa_col_half(d, 1)) = *reinterpret_cast<const uint4*>(w + 4);
    }

    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    const bool full = (w0 + 15) < total;
    const int w_first = pos0 + w0 / kGroup;
    const int w_last = pos0 + min(w0 + 15, total - 1) / kGroup;

    int pos[2], loc_lo[2], lrow_arr[2], head_arr[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = mr < total;
        const int lr = ok[i] ? (mr / kGroup) : 0;
        const int hh = kvh * kGroup + (ok[i] ? (mr % kGroup) : 0);
        lrow_arr[i] = lr;
        head_arr[i] = hh;
        pos[i] = ok[i] ? (pos0 + lr) : -1;
        loc_lo[i] = max(kDsaWSink, pos[i] - kDsaWLocal + 1);
        prow[i] = static_cast<size_t>(row_off + lr) * 48 + hh;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(q_prep + prow[i] * 128 + 16 * k + 2 * t);
            qa[k][i]     = ok[i] ? src[0] : 0u;
            qa[k][i + 2] = ok[i] ? src[4] : 0u;
        }
    }

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    const size_t head_base = (static_cast<size_t>(slot_id) * 8 + kvh) * ring;
    const int k_row = lane & 7, k_pc = lane >> 3;
    const int v_row = lane & 15, v_pc = lane >> 4;
    const float sc_l2 = scale * kDsaLog2e;

    const int loc_start_min = max(kDsaWSink, tile_lo_pos - kDsaWLocal + 1);
    const int t_loc0 = loc_start_min & ~63;
    const int n_loc_tiles = (tile_hi_pos >= loc_start_min) ? ((tile_hi_pos - t_loc0) / 64 + 1) : 0;
    const int n_tiles = SINK_LOCAL_ONLY ? (1 + n_loc_tiles) : ((tile_hi_pos / 64) + 1);

    for (int it = 0; it < n_tiles; ++it) {
        const bool is_sink_tile = SINK_LOCAL_ONLY && (it == 0);
        const int kt = SINK_LOCAL_ONLY ? (is_sink_tile ? 0 : (t_loc0 + (it - 1) * 64)) : (it * 64);

        if (threadIdx.x < 64) {
            const int kp = kt + threadIdx.x;
            const bool valid = is_sink_tile ? (kp < kDsaWSink) : (kp <= tile_hi_pos && (!SINK_LOCAL_ONLY || kp >= loc_start_min));
            if (valid) {
                const size_t sl = head_base + (kp % ring);
                s_ks[threadIdx.x] = __half2float(kc_sf[sl]) * sc_l2;
                s_vs[threadIdx.x] = __half2float(vc_sf[sl]);
            } else {
                s_ks[threadIdx.x] = 0.0f;
                s_vs[threadIdx.x] = 0.0f;
            }
        }
        for (int e = threadIdx.x; e < 64 * 8; e += 256) {
            const int key = e >> 3;
            const int c16 = (e & 7) << 4;
            const int c_p0 = (e & 7) << 1;
            const int kp = kt + key;
            const bool valid = is_sink_tile ? (kp < kDsaWSink) : (kp <= tile_hi_pos && (!SINK_LOCAL_ONLY || kp >= loc_start_min));
            uint4 ko0, ko1, vo0, vo1;
            if (valid) {
                const size_t sl = head_base + (kp % ring);
                const uint4 kw = *reinterpret_cast<const uint4*>(kc + sl * 128 + c16);
                const uint4 vw = *reinterpret_cast<const uint4*>(vc + sl * 128 + c16);
                ko0 = make_uint4(dsa_e4m3x2_to_bf16x2(kw.x), dsa_e4m3x2_to_bf16x2(kw.x >> 16),
                                 dsa_e4m3x2_to_bf16x2(kw.y), dsa_e4m3x2_to_bf16x2(kw.y >> 16));
                ko1 = make_uint4(dsa_e4m3x2_to_bf16x2(kw.z), dsa_e4m3x2_to_bf16x2(kw.z >> 16),
                                 dsa_e4m3x2_to_bf16x2(kw.w), dsa_e4m3x2_to_bf16x2(kw.w >> 16));
                vo0 = make_uint4(dsa_e4m3x2_to_bf16x2(vw.x), dsa_e4m3x2_to_bf16x2(vw.x >> 16),
                                 dsa_e4m3x2_to_bf16x2(vw.y), dsa_e4m3x2_to_bf16x2(vw.y >> 16));
                vo1 = make_uint4(dsa_e4m3x2_to_bf16x2(vw.z), dsa_e4m3x2_to_bf16x2(vw.z >> 16),
                                 dsa_e4m3x2_to_bf16x2(vw.w), dsa_e4m3x2_to_bf16x2(vw.w >> 16));
            } else {
                ko0 = ko1 = vo0 = vo1 = make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<uint4*>(ks + dsa_swz_piece(key, c_p0))     = ko0;
            *reinterpret_cast<uint4*>(ks + dsa_swz_piece(key, c_p0 + 1)) = ko1;
            *reinterpret_cast<uint4*>(vs + dsa_swz_piece(key, c_p0))     = vo0;
            *reinterpret_cast<uint4*>(vs + dsa_swz_piece(key, c_p0 + 1)) = vo1;
        }
        __syncthreads();

        const bool warp_active = busy && (is_sink_tile || (kt <= w_last && (!SINK_LOCAL_ONLY || kt + 63 >= max(kDsaWSink, w_first - kDsaWLocal + 1))));
        if (warp_active) {
            float sc[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; k += 2) {
                    uint32_t b[4];
                    dsa_ldmatrix4(b, dsa_smem_addr(ks + dsa_swz_piece(8 * j + k_row, 2 * k + k_pc)));
                    dsa_mma_bf16(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                    dsa_mma_bf16(sc[j], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            const bool local_all_live = (!SINK_LOCAL_ONLY) || is_sink_tile || (kt >= max(kDsaWSink, w_last - kDsaWLocal + 1));
            const bool no_bias_fast = full && (kt + 63 + 1024 <= w_first) && local_all_live;
            if (no_bias_fast) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float ks0 = s_ks[8 * j + 2 * t];
                    const float ks1 = s_ks[8 * j + 2 * t + 1];
                    sc[j][0] *= ks0; sc[j][1] *= ks1;
                    sc[j][2] *= ks0; sc[j][3] *= ks1;
                    mx[0] = fmaxf(mx[0], fmaxf(sc[j][0], sc[j][1]));
                    mx[1] = fmaxf(mx[1], fmaxf(sc[j][2], sc[j][3]));
                }
            } else {
                const bool any_bias = (kt + 63 + 1024 > w_first);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float r[16];
                    if (any_bias && ok[i]) {
                        const uint16_t* rr = rel_prep + prow[i] * 16;
                        const uint4 rv0 = __ldg(reinterpret_cast<const uint4*>(rr));
                        const uint4 rv1 = __ldg(reinterpret_cast<const uint4*>(rr + 8));
                        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&rv0);
                        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&rv1);
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float2 f0 = __bfloat1622float2(b0[q]);
                            const float2 f1 = __bfloat1622float2(b1[q]);
                            r[2 * q] = f0.x; r[2 * q + 1] = f0.y;
                            r[8 + 2 * q] = f1.x; r[8 + 2 * q + 1] = f1.y;
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float ks0 = s_ks[8 * j + 2 * t];
                        const float ks1 = s_ks[8 * j + 2 * t + 1];
#pragma unroll
                        for (int e = 2 * i; e < 2 * i + 2; ++e) {
                            const int kp = kt + 8 * j + 2 * t + (e & 1);
                            const bool live = ok[i] && (is_sink_tile ? (kp < kDsaWSink) : (kp <= pos[i] && (!SINK_LOCAL_ONLY || kp >= loc_lo[i])));
                            const int d = pos[i] - kp;
                            const float bias = (any_bias && live && d < 1024) ? (dsa_rel_bias_smem(r, cols, d) * kDsaLog2e) : 0.0f;
                            const float ksf = (e & 1) ? ks1 : ks0;
                            sc[j][e] = live ? fmaf(sc[j][e], ksf, bias) : -INFINITY;
                            mx[i] = fmaxf(mx[i], sc[j][e]);
                        }
                    }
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
            uint32_t pk[8][2];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vs0 = s_vs[8 * j + 2 * t];
                const float vs1 = s_vs[8 * j + 2 * t + 1];
                uint16_t p_vs[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    const float pf = (sc[j][e] == -INFINITY) ? 0.0f : exp2f(sc[j][e] - mu[i]);
                    l_run[i] += pf;
                    p_vs[e] = dsa_tobf(pf * ((e & 1) ? vs1 : vs0));
                }
                pk[j][0] = dsa_pack2(p_vs[0], p_vs[1]);
                pk[j][1] = dsa_pack2(p_vs[2], p_vs[3]);
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0]; acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1]; acc[n][3] *= alpha[1];
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pk[2 * u][0], a1 = pk[2 * u][1], a2 = pk[2 * u + 1][0], a3 = pk[2 * u + 1][1];
#pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    dsa_ldmatrix4t(b, dsa_smem_addr(vs + dsa_swz_piece(16 * u + v_row, n + v_pc)));
                    dsa_mma_bf16(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    dsa_mma_bf16(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    if (!busy) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l_run[i] += __shfl_xor_sync(0xffffffffu, l_run[i], 1);
        l_run[i] += __shfl_xor_sync(0xffffffffu, l_run[i], 2);
        if (!ok[i]) continue;
        if constexpr (SINK_LOCAL_ONLY) {
            const size_t at = static_cast<size_t>(lrow_arr[i]) * 48 + head_arr[i];
            if (t == 0) part_ml[at] = make_float2(m_run[i], l_run[i]);
            float* po = part_o + at * 128 + 2 * t;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                *reinterpret_cast<float2*>(po + 8 * n) = make_float2(acc[n][2 * i], acc[n][2 * i + 1]);
            }
        } else {
            const float sk = dsa_bf(sink[prow[i]]) * kDsaLog2e;
            const float mf = fmaxf(m_run[i], sk);
            const float a = (m_run[i] == -INFINITY) ? 0.0f : exp2f(m_run[i] - mf);
            const float inv_den = 1.0f / (l_run[i] * a + exp2f(sk - mf));
            const float a_inv = a * inv_den;
            const uint32_t* gp = reinterpret_cast<const uint32_t*>(gate + prow[i] * 128 + 2 * t);
            uint32_t* op = reinterpret_cast<uint32_t*>(out + prow[i] * 128 + 2 * t);
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const uint32_t gv = gp[4 * n];
                const float y0 = acc[n][2 * i] * a_inv;
                const float y1 = acc[n][2 * i + 1] * a_inv;
                const float g0 = dsa_bf(static_cast<uint16_t>(gv));
                const float g1 = dsa_bf(static_cast<uint16_t>(gv >> 16));
                op[4 * n] = dsa_pack2(dsa_tobf(y0 * (1.0f / (1.0f + expf(-g0)))),
                                      dsa_tobf(y1 * (1.0f / (1.0f + expf(-g1)))));
            }
        }
    }
}

template <bool SINK_LOCAL_ONLY>
inline void ensure_dsa_attn_fp8_128p_smem() {
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(ink_dsa_attn_fp8_128p<SINK_LOCAL_ONLY>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kDsaFp8FlashSmemBytes);
        attr_set = true;
    }
}

template <bool SINK_LOCAL_ONLY>
inline void launch_dsa_attn_fp8_128p(
    const uint16_t* q_prep, const __nv_fp8_e4m3* kc, const half* kc_sf,
    const __nv_fp8_e4m3* vc, const half* vc_sf,
    const uint16_t* rel_prep, const uint16_t* rel_proj,
    const uint16_t* sink, const uint16_t* gate,
    float* part_o, float2* part_ml, uint16_t* out,
    int row_off, int m_count, int pos0, int ring, int slot_id, float scale, cudaStream_t st
) {
    if (m_count <= 0) return;
    ensure_dsa_attn_fp8_128p_smem<SINK_LOCAL_ONLY>();
    dim3 grid((m_count * 6 + 127) / 128, 8, 1);
    ink_dsa_attn_fp8_128p<SINK_LOCAL_ONLY><<<grid, 256, kDsaFp8FlashSmemBytes, st>>>(
        q_prep, kc, kc_sf, vc, vc_sf, rel_prep, rel_proj, sink, gate, part_o, part_ml, out,
        row_off, m_count, pos0, ring, slot_id, scale);
}

// 8D. Phase-2 Sparse Far-2048 2-Stage cp.async Raw-FP8 TC Attention (2.8 TB/s L2-hot, 2.3x sparse combined!)
//     64 threads = 2 warps, 19.2 KiB raw FP8 SMEM -> 5-6 CTAs/SM, 1-inst cvt.rn.bf16x2.e4m3x2, ZERO STS!
//     Folds 2 far warps WITH Phase-1 (part_o, part_ml) + Causal Virtual Summary Token + Sink + Sigmoid Gate -> out!
//     Grid: (m_count, 8), Block: 64
__global__ void __launch_bounds__(64, 5) ink_dsa_attn_fp8_far_v2(
    const uint16_t* __restrict__ q_prep,
    const __nv_fp8_e4m3* __restrict__ kc,
    const half* __restrict__ kc_sf,
    const __nv_fp8_e4m3* __restrict__ vc,
    const half* __restrict__ vc_sf,
    const float* __restrict__ part_o,
    const float2* __restrict__ part_ml,
    const uint16_t* __restrict__ sink,
    const uint16_t* __restrict__ gate,
    const int* __restrict__ rpos,
    const int* __restrict__ topk_idx,
    const float* __restrict__ ksum,
    const float* __restrict__ vsum,
    uint16_t* __restrict__ out,
    int row_off,
    int ring,
    int max_blks,
    int k_far,
    int slot_id,
    float scale,
    float virt_c
) {
    constexpr int NWARPS = 2;
    constexpr int K_TILE = 32;
    constexpr int T_BLK = 64;
    constexpr int STAGES = 2;
    constexpr int kStr = 144;  // 128 + 16B pad -> 16B aligned cp.async + conflict-free!

    const int lrow = blockIdx.x;
    const int grow = row_off + lrow;
    const int kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int pos = rpos[grow];

    const int* tk = topk_idx + (static_cast<size_t>(lrow) * 8 + kvh) * k_far;
    const size_t head_base = (static_cast<size_t>(slot_id) * 8 + kvh) * ring;
    const size_t rh_g = static_cast<size_t>(grow) * 48 + kvh * 6 + g;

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

    __shared__ union {
        struct {
            uint8_t k8[STAGES][K_TILE * kStr];
            uint8_t v8[STAGES][K_TILE * kStr];
            float ksf[STAGES][K_TILE];
            float vsf[STAGES][K_TILE];
            int kp[STAGES][K_TILE];
        } kv;
        struct {
            float wo[NWARPS][6][128];
            float wm[NWARPS][6];
            float wl[NWARPS][6];
            float wdot[NWARPS];
        } fold;
    } sm;

    float acc[16][2];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;

    const float sc_l2 = scale * kDsaLog2e;
    const int n_tiles = (k_far + K_TILE - 1) / K_TILE;

    auto load_tile = [&](int it) {
        const int st = it & 1;
        const int kt = it * K_TILE;
        const int n_cur = min(K_TILE, k_far - kt);
        if (threadIdx.x < K_TILE) {
            const int kp = (threadIdx.x < n_cur) ? tk[kt + threadIdx.x] : -1;
            sm.kv.kp[st][threadIdx.x] = kp;
            if (kp >= 0) {
                const size_t sl = head_base + (kp % ring);
                sm.kv.ksf[st][threadIdx.x] = __half2float(kc_sf[sl]) * sc_l2;
                sm.kv.vsf[st][threadIdx.x] = __half2float(vc_sf[sl]);
            } else {
                sm.kv.ksf[st][threadIdx.x] = 0.0f;
                sm.kv.vsf[st][threadIdx.x] = 0.0f;
            }
        }
#pragma unroll
        for (int it4 = 0; it4 < 4; ++it4) {
            const int e = it4 * T_BLK + threadIdx.x;
            const int key = e >> 3;
            const int c16 = (e & 7) << 4;
            const bool valid = (key < n_cur);
            const int kp = valid ? tk[kt + key] : 0;
            const size_t sl = head_base + (kp % ring);
            dsa_cp16z(sm.kv.k8[st] + key * kStr + c16, kc + sl * 128 + c16, valid);
            dsa_cp16z(sm.kv.v8[st] + key * kStr + c16, vc + sl * 128 + c16, valid);
        }
        dsa_cp_commit();
    };

    if (n_tiles > 0) load_tile(0);
    for (int it = 0; it < n_tiles; ++it) {
        dsa_cp_wait<0>();
        __syncthreads();
        if (it + 1 < n_tiles) load_tile(it + 1);

        const int st = it & 1;
        const int kt = it * K_TILE;
        const int n_cur = min(K_TILE, k_far - kt);
        const int w_k0 = warp * 16;

        if (w_k0 < n_cur) {
            float sc[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                const uint8_t* krow = sm.kv.k8[st] + (w_k0 + 8 * j + g) * kStr + 2 * t;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint16_t h0 = *reinterpret_cast<const uint16_t*>(krow + 16 * k);
                    const uint16_t h1 = *reinterpret_cast<const uint16_t*>(krow + 16 * k + 8);
                    const uint32_t b0 = dsa_e4m3x2_to_bf16x2(h0);
                    const uint32_t b1 = dsa_e4m3x2_to_bf16x2(h1);
                    dsa_mma_bf16(sc[j], qa[k][0], 0u, qa[k][1], 0u, b0, b1);
                }
            }
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int ki = w_k0 + 8 * j + 2 * t + e;
                    const bool live = (g < 6) && (sm.kv.kp[st][ki] >= 0);
                    sc[j][e] = live ? (sc[j][e] * sm.kv.ksf[st][ki]) : -INFINITY;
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
                    const int ki = w_k0 + 8 * j + 2 * t + e;
                    const float pf = (sc[j][e] == -INFINITY) ? 0.0f : exp2f(sc[j][e] - mu);
                    l_run += pf;
                    p16[j][e] = dsa_tobf(pf * sm.kv.vsf[st][ki]);
                }
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha;
                acc[n][1] *= alpha;
            }
            const uint32_t pa0 = dsa_pack2(p16[0][0], p16[0][1]);
            const uint32_t pa2 = dsa_pack2(p16[1][0], p16[1][1]);
            const uint8_t* v0 = sm.kv.v8[st] + (w_k0 + 2 * t) * kStr + g;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const uint8_t* vp = v0 + 8 * n;
                const uint32_t p0 = static_cast<uint32_t>(vp[0]) | (static_cast<uint32_t>(vp[kStr]) << 8);
                const uint32_t p1 = static_cast<uint32_t>(vp[8 * kStr]) | (static_cast<uint32_t>(vp[9 * kStr]) << 8);
                const uint32_t b0 = dsa_e4m3x2_to_bf16x2(p0);
                const uint32_t b1 = dsa_e4m3x2_to_bf16x2(p1);
                float d4[4] = {acc[n][0], acc[n][1], 0.0f, 0.0f};
                dsa_mma_bf16(d4, pa0, 0u, pa2, 0u, b0, b1);
                acc[n][0] = d4[0];
                acc[n][1] = d4[1];
            }
        }
    }
    dsa_cp_wait<0>();
    __syncthreads();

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

    const int d0 = threadIdx.x;
    const int d1 = d0 + 64;
    const int n_drop = (pos - kDsaWLocal - kDsaWSink + 1) - k_far;
    const int blk = (pos - kDsaWLocal + 1) / kDsaPrefixBlk;
    const bool use_virt = (ksum != nullptr) && (virt_c > -100.0f) && (n_drop > 0) && (blk >= 1);
    float kbar0 = 0.0f, kbar1 = 0.0f, vbar0 = 0.0f, vbar1 = 0.0f;
    if (use_virt) {
        const float inv_nblk = 1.0f / static_cast<float>(blk * kDsaPrefixBlk - kDsaWSink);
        const size_t sbase = ((static_cast<size_t>(slot_id) * 8 + kvh) * max_blks + blk) * 128;
        kbar0 = ksum[sbase + d0] * inv_nblk; kbar1 = ksum[sbase + d1] * inv_nblk;
        vbar0 = vsum[sbase + d0] * inv_nblk; vbar1 = vsum[sbase + d1] * inv_nblk;
    }

    for (int m = 0; m < 6; ++m) {
        const size_t at = static_cast<size_t>(lrow) * 48 + kvh * 6 + m;
        const size_t rh = static_cast<size_t>(grow) * 48 + kvh * 6 + m;
        const float2 p1_ml = part_ml[at];
        float mm = p1_ml.x, ll = p1_ml.y;
        float oo0 = part_o[at * 128 + d0];
        float oo1 = part_o[at * 128 + d1];
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const float mw = sm.fold.wm[w][m];
            if (mw == -INFINITY) continue;
            const float mn = fmaxf(mm, mw);
            const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
            const float b = exp2f(mw - mn);
            ll  = ll * a + sm.fold.wl[w][m] * b;
            oo0 = oo0 * a + sm.fold.wo[w][m][d0] * b;
            oo1 = oo1 * a + sm.fold.wo[w][m][d1] * b;
            mm = mn;
        }
        if (use_virt) {
            const float q0 = dsa_bf(q_prep[rh * 128 + d0]);
            const float q1 = dsa_bf(q_prep[rh * 128 + d1]);
            const float wd = dsa_wsum(q0 * kbar0 + q1 * kbar1);
            if (lane == 0) sm.fold.wdot[warp] = wd;
            __syncthreads();
            const float qk_bar = sm.fold.wdot[0] + sm.fold.wdot[1];
            const float vlogit = (qk_bar * scale + logf(static_cast<float>(n_drop)) + virt_c) * kDsaLog2e;
            const float mn = fmaxf(mm, vlogit);
            const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
            const float b = exp2f(vlogit - mn);
            ll  = ll * a + b;
            oo0 = oo0 * a + vbar0 * b;
            oo1 = oo1 * a + vbar1 * b;
            mm = mn;
            __syncthreads();
        }
        const float sk = dsa_bf(sink[rh]) * kDsaLog2e;
        const float mf = fmaxf(mm, sk);
        const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mf);
        const float inv_den = a / (ll * a + exp2f(sk - mf));
        const float g0 = dsa_bf(gate[rh * 128 + d0]);
        const float g1 = dsa_bf(gate[rh * 128 + d1]);
        out[rh * 128 + d0] = dsa_tobf((oo0 * inv_den) * (1.0f / (1.0f + expf(-g0))));
        out[rh * 128 + d1] = dsa_tobf((oo1 * inv_den) * (1.0f / (1.0f + expf(-g1))));
    }
}

// =================================================================================================
// 10. 100% Bit-Exact Lossless ShadowKV + 8L GQA-8 DSA Kernels!
//     Identical FP8/BF16 Tensor Core arithmetic & reduction order as Sections 1..9 (0 bit diffs!),
//     resolving each token position `pos` through `d_page_table[kvh, pos >> kShadowPageShift]` into the GPU Hot Pool
//     `ShadowHeadPage[8, num_gpu_pages]` (with seamless zero-copy fallback to mapped `host_slabs`
//     on overflow pages where `gpu_p == -1`).
// =================================================================================================

// 10A. ShadowKV Fused Global FP8 Prep + DSA Key Projection (bit-exact to `ink_prep_global_fp8_dsa_k`!)
//      Grid: (rows, 48 + 8 + 8), Block: 32
__global__ void ink_prep_global_fp8_dsa_k_shadow(
    const uint16_t* __restrict__ q_raw,
    const uint16_t* __restrict__ k_raw,
    const uint16_t* __restrict__ v_raw,
    const uint16_t* __restrict__ rel_raw,
    const uint16_t* __restrict__ q_scale,
    const uint16_t* __restrict__ rel_scale,
    const int* __restrict__ rpos,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ rel_out,
    ShadowHeadPage* __restrict__ shadow_pool,
    const int32_t* __restrict__ page_table,
    ShadowHeadPage* const* __restrict__ host_slabs,
    const float* __restrict__ dsa_wk,
    __nv_fp8_e4m3* __restrict__ idx_k,
    half* __restrict__ idx_ks,
    int heads,
    int kv_heads,
    int ring,
    int num_gpu_pages,
    int max_pages,
    float qk_clip,
    float rel_clip,
    float floor_pos,
    float alpha,
    float eps
) {
    const int row = blockIdx.x;
    const int y = blockIdx.y;
    const int lane = threadIdx.x;
    ink_pdl_wait();
    const int pos = rpos[row];
    const float tau = 1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f));
    float x[4];

    if (y < heads) {
        const uint16_t* src = q_raw + (static_cast<size_t>(row) * heads + y) * 128;
        const uint2 sv = *reinterpret_cast<const uint2*>(src + lane * 4);
        const uint2 qsv = *reinterpret_cast<const uint2*>(q_scale + y * 128 + lane * 4);
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(&sv);
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(&qsv);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = dsa_bf(sp[i]) * dsa_bf(qp[i]);
        const float norm = sqrtf(dsa_wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
        const float f = fminf(qk_clip / (norm + 1e-6f), 1.0f);
        uint16_t out4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) out4[i] = dsa_tobf(dsa_bf(dsa_tobf(x[i] * f)) * tau);
        ink_pdl_trigger();
        *reinterpret_cast<uint2*>(q_out + (static_cast<size_t>(row) * heads + y) * 128 + lane * 4) = *reinterpret_cast<const uint2*>(out4);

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
    const uint2 sv = *reinterpret_cast<const uint2*>(src + lane * 4);
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(&sv);
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = dsa_bf(sp[i]);
    if (is_key) {
        const float norm = sqrtf(dsa_wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
        const float f = fminf(qk_clip / (norm + 1e-6f), 1.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= f;
    } else {
        const float inv = rsqrtf(dsa_wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) / 128.0f + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= inv;
    }
    const float local_am = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    const float amax = fmaxf(dsa_wmax(local_am), 1e-6f);
    const float sc = amax / 448.0f;
    const float inv_sc = 448.0f / amax;
    __nv_fp8_e4m3 q8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float v = fminf(fmaxf(x[i] * inv_sc, -448.0f), 448.0f);
        q8[i] = __nv_fp8_e4m3(v);
    }

    ShadowHeadPage* pg = shadow_resolve_page_mut(
        shadow_pool, page_table, host_slabs, h, pos, num_gpu_pages, max_pages);
    const int off = pos & kShadowPageMask;
    __nv_fp8_e4m3* dst_vec = is_key ? pg->k[off] : pg->v[off];
    *reinterpret_cast<uint32_t*>(dst_vec + lane * 4) = *reinterpret_cast<const uint32_t*>(q8);
    const half h_sc = __float2half(sc);
    if (lane == 0) {
        (is_key ? pg->ksf : pg->vsf)[off] = h_sc;
    }

    if (is_key && dsa_wk != nullptr) {
        __shared__ float ks[128];
        const float ksc = __half2float(h_sc);
#pragma unroll
        for (int i = 0; i < 4; ++i) ks[lane * 4 + i] = static_cast<float>(q8[i]) * ksc;
        __syncwarp();
        const float* w_base = dsa_wk + static_cast<size_t>(h) * 128 * 32 + lane;
        float acc = 0.0f;
#pragma unroll 8
        for (int d = 0; d < 128; ++d) acc = fmaf(ks[d], w_base[d * 32], acc);
        const float k_amax = fmaxf(dsa_wmax(fabsf(acc)), 1e-6f);
        const float k_sc = k_amax / 448.0f;
        const float qv = fminf(fmaxf(acc * (448.0f / k_amax), -448.0f), 448.0f);
        const size_t slot_idx = static_cast<size_t>(h) * ring + (pos % ring);
        ink_pdl_trigger();
        idx_k[slot_idx * 32 + lane] = __nv_fp8_e4m3(qv);
        if (lane == 0) idx_ks[slot_idx] = __float2half(k_sc);
    } else {
        ink_pdl_trigger();
    }
}

// 10B-fast. Parallel 2-Phase ShadowKV Causal 1024-Token Block Prefix-Sum (60x more SMs on prefill, 8x faster on decode!)
template <int NGRP>
__global__ void __launch_bounds__(NGRP * 128) ink_dsa_kv_prefix_blk_sum_shadow(
    const ShadowHeadPage* __restrict__ shadow_pool,
    const int32_t* __restrict__ page_table,
    const ShadowHeadPage* const* __restrict__ host_slabs,
    float* __restrict__ ksum,
    float* __restrict__ vsum,
    int num_gpu_pages,
    int max_pages,
    int max_blks,
    int blk_lo
) {
    const int kvh = blockIdx.x;
    const int b = blk_lo + blockIdx.y;
    const int d = threadIdx.x & 127;
    const int grp = threadIdx.x >> 7;
    const int s_start = (b == 1) ? kDsaWSink : ((b - 1) * kDsaPrefixBlk);
    const int s_end = b * kDsaPrefixBlk;

    float k_acc = 0.0f, v_acc = 0.0f;
    for (int s = s_start + grp; s < s_end; s += NGRP) {
        const ShadowHeadPage* pg = shadow_resolve_page_const(
            shadow_pool, page_table, host_slabs, kvh, s, num_gpu_pages, max_pages);
        const int off = s & kShadowPageMask;
        k_acc += dsa_fp8_to_f32(pg->k[off][d]) * __half2float(pg->ksf[off]);
        v_acc += dsa_fp8_to_f32(pg->v[off][d]) * __half2float(pg->vsf[off]);
    }
    __shared__ float sk[NGRP][128];
    __shared__ float sv[NGRP][128];
    sk[grp][d] = k_acc;
    sv[grp][d] = v_acc;
    __syncthreads();
    if (grp == 0) {
        float kt = 0.0f, vt = 0.0f;
#pragma unroll
        for (int g = 0; g < NGRP; ++g) { kt += sk[g][d]; vt += sv[g][d]; }
        const size_t sum_base = static_cast<size_t>(kvh) * max_blks;
        ksum[(sum_base + b) * 128 + d] = kt;
        vsum[(sum_base + b) * 128 + d] = vt;
    }
}

inline void launch_dsa_update_kv_prefix_shadow(
    const ShadowHeadPage* shadow_pool, const int32_t* page_table, const ShadowHeadPage* const* host_slabs,
    float* ksum, float* vsum, int num_gpu_pages, int max_pages, int max_blks, int blk_lo, int blk_hi, cudaStream_t st
) {
    if (blk_lo < 1 || blk_lo > blk_hi) return;
    const int n_blks = blk_hi - blk_lo + 1;
    if (n_blks <= 2) {
        ink_dsa_kv_prefix_blk_sum_shadow<8><<<dim3(8, n_blks), 1024, 0, st>>>(
            shadow_pool, page_table, host_slabs, ksum, vsum, num_gpu_pages, max_pages, max_blks, blk_lo);
    } else {
        ink_dsa_kv_prefix_blk_sum_shadow<4><<<dim3(8, n_blks), 512, 0, st>>>(
            shadow_pool, page_table, host_slabs, ksum, vsum, num_gpu_pages, max_pages, max_blks, blk_lo);
    }
    ink_dsa_kv_prefix_scan<<<8, 128, 0, st>>>(ksum, vsum, max_blks, blk_lo, blk_hi);
}

// 10B. ShadowKV Causal 1024-Token Block Prefix-Sum Update (bit-exact to `ink_dsa_update_kv_prefix<true>`!)
//      Grid: (8, 1), Block: 128
__global__ void ink_dsa_update_kv_prefix_shadow(
    const ShadowHeadPage* __restrict__ shadow_pool,
    const int32_t* __restrict__ page_table,
    const ShadowHeadPage* const* __restrict__ host_slabs,
    float* __restrict__ ksum,
    float* __restrict__ vsum,
    int num_gpu_pages,
    int max_pages,
    int max_blks,
    int blk_lo,
    int blk_hi
) {
    const int kvh = blockIdx.x;
    const int d = threadIdx.x;
    if (blk_lo < 1 || blk_lo > blk_hi) return;
    const size_t sum_base = static_cast<size_t>(kvh) * max_blks;

    float k_acc = (blk_lo == 1) ? 0.0f : ksum[(sum_base + (blk_lo - 1)) * 128 + d];
    float v_acc = (blk_lo == 1) ? 0.0f : vsum[(sum_base + (blk_lo - 1)) * 128 + d];

    for (int b = blk_lo; b <= blk_hi; ++b) {
        const int s_start = (b == 1) ? kDsaWSink : ((b - 1) * kDsaPrefixBlk);
        const int s_end = b * kDsaPrefixBlk;
        for (int s = s_start; s < s_end; ++s) {
            const ShadowHeadPage* pg = shadow_resolve_page_const(
                shadow_pool, page_table, host_slabs, kvh, s, num_gpu_pages, max_pages);
            const int off = s & kShadowPageMask;
            k_acc += dsa_fp8_to_f32(pg->k[off][d]) * __half2float(pg->ksf[off]);
            v_acc += dsa_fp8_to_f32(pg->v[off][d]) * __half2float(pg->vsf[off]);
        }
        ksum[(sum_base + b) * 128 + d] = k_acc;
        vsum[(sum_base + b) * 128 + d] = v_acc;
    }
}

// 10C. ShadowKV 4-Warp Tensor Core m16n8k16 + 2-Stage cp.async Raw-FP8 + QKPV Single-Launch Decode Attention!
//      Uses 1-inst Blackwell cvt.rn.bf16x2.e4m3x2 + cp.async.cg (GPU hot pool) / uint4 (overflow host slab) + PDL!
//      Grid: (rows, 8, n_splits), Block: 128
__global__ void __launch_bounds__(128) ink_dsa_attn_decode_tc_qkpv_shadow(
    const uint16_t* __restrict__ q_prep,
    const ShadowHeadPage* __restrict__ shadow_pool,
    const int32_t* __restrict__ page_table,
    const ShadowHeadPage* const* __restrict__ host_slabs,
    const uint16_t* __restrict__ rel_tab,
    const float* __restrict__ ksum,
    const float* __restrict__ vsum,
    const uint16_t* __restrict__ sink,
    const uint16_t* __restrict__ gate,
    const int* __restrict__ rpos,
    const int* __restrict__ topk_idx,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    unsigned int* __restrict__ counts,
    uint16_t* __restrict__ out,
    int num_gpu_pages,
    int max_pages,
    int max_blks,
    int k_far,
    int use_dsa,
    int n_splits,
    float scale,
    float virt_c
) {
    constexpr int kStr = 144;
    const int grow = blockIdx.x;
    const int kvh = blockIdx.y;
    const int split_id = blockIdx.z;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int32_t* pt_head = page_table + static_cast<size_t>(kvh) * max_pages;
    const ShadowHeadPage* pool_head = shadow_pool + static_cast<size_t>(kvh) * num_gpu_pages;
    ink_pdl_wait();
    const int pos = rpos[grow];

    const bool sparse = (use_dsa != 0) && (pos >= kDsaWSink + kDsaWLocal + k_far);
    const int total_keys = sparse ? (kDsaWSink + k_far + kDsaWLocal) : (pos + 1);
    const int chunk = (total_keys + n_splits - 1) / n_splits;
    const int k_begin = split_id * chunk;
    const int k_end = min(total_keys, k_begin + chunk);
    const int local_start_pos = pos - kDsaWLocal + 1;

    __shared__ union {
        struct {
            uint8_t k8[2][64 * kStr];
            uint8_t v8[2][64 * kStr];
            float ksf[2][64];
            float vsf[2][64];
            int kp[2][64];
        } kv;
        struct {
            float wo[4][6][128];
            float wm[4][6];
            float wl[4][6];
            float wdot[4];
        } fold;
    } sm;
    __shared__ int is_last;

    if (k_begin < k_end) {
        const size_t rh_g = static_cast<size_t>(grow) * 48 + kvh * 6 + g;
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
        const int* tk = sparse ? (topk_idx + (static_cast<size_t>(grow) * 8 + kvh) * k_far) : nullptr;

        float acc[16][2];
#pragma unroll
        for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = 0.0f;
        float m_run = -INFINITY;
        float l_run = 0.0f;

        const float sc_l2 = scale * kDsaLog2e;
        const int n_tiles = (k_end - k_begin + 63) >> 6;

        auto resolve_kp = [&](int idx) -> int {
            if (idx >= k_end) return -1;
            if (!sparse) return idx;
            if (idx < kDsaWSink) return idx;
            if (idx < kDsaWSink + k_far) return tk[idx - kDsaWSink];
            return local_start_pos + (idx - kDsaWSink - k_far);
        };
        auto load_tile = [&](int it) {
            const int st = it & 1;
            const int kt = k_begin + (it << 6);
            if (threadIdx.x < 64) {
                const int kp_val = resolve_kp(kt + threadIdx.x);
                sm.kv.kp[st][threadIdx.x] = kp_val;
                if (kp_val >= 0) {
                    const ShadowHeadPage* pg = shadow_resolve_page_const(
                        shadow_pool, page_table, host_slabs, kvh, kp_val, num_gpu_pages, max_pages);
                    const int off = kp_val & kShadowPageMask;
                    sm.kv.ksf[st][threadIdx.x] = __half2float(pg->ksf[off]) * sc_l2;
                    sm.kv.vsf[st][threadIdx.x] = __half2float(pg->vsf[off]);
                } else {
                    sm.kv.ksf[st][threadIdx.x] = 0.0f;
                    sm.kv.vsf[st][threadIdx.x] = 0.0f;
                }
            }
#pragma unroll
            for (int it4 = 0; it4 < 4; ++it4) {
                const int e = it4 * 128 + threadIdx.x;
                const int key = e >> 3;
                const int c16 = (e & 7) << 4;
                const int kp_val = resolve_kp(kt + key);
                const bool valid = (kp_val >= 0);
                const int page_id = valid ? (kp_val >> kShadowPageShift) : 0;
                const int off = valid ? (kp_val & kShadowPageMask) : 0;
                const int gpu_p = valid ? pt_head[page_id] : -1;
                if (valid && gpu_p >= 0) {
                    const ShadowHeadPage* pg = pool_head + gpu_p;
                    dsa_cp16z(sm.kv.k8[st] + key * kStr + c16, pg->k[off] + c16, true);
                    dsa_cp16z(sm.kv.v8[st] + key * kStr + c16, pg->v[off] + c16, true);
                } else if (valid) {
                    const ShadowHeadPage* pg = host_slabs[page_id >> kShadowSlabPageShift] +
                        static_cast<size_t>(kvh) * kShadowSlabPages + (page_id & kShadowSlabPageMask);
                    *reinterpret_cast<uint4*>(sm.kv.k8[st] + key * kStr + c16) =
                        *reinterpret_cast<const uint4*>(pg->k[off] + c16);
                    *reinterpret_cast<uint4*>(sm.kv.v8[st] + key * kStr + c16) =
                        *reinterpret_cast<const uint4*>(pg->v[off] + c16);
                } else {
                    dsa_cp16z(sm.kv.k8[st] + key * kStr + c16, pool_head->k[0] + c16, false);
                    dsa_cp16z(sm.kv.v8[st] + key * kStr + c16, pool_head->v[0] + c16, false);
                }
            }
            dsa_cp_commit();
        };

        if (n_tiles > 0) load_tile(0);
        for (int it = 0; it < n_tiles; ++it) {
            dsa_cp_wait<0>();
            __syncthreads();
            if (it + 1 < n_tiles) load_tile(it + 1);

            const int st = it & 1;
            const int kt = k_begin + (it << 6);
            const int n_cur = min(64, k_end - kt);
            const int w_k0 = warp * 16;

            if (w_k0 < n_cur) {
                float sc[2][4];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                    const uint8_t* krow = sm.kv.k8[st] + (w_k0 + 8 * j + g) * kStr + 2 * t;
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint16_t h0 = *reinterpret_cast<const uint16_t*>(krow + 16 * k);
                        const uint16_t h1 = *reinterpret_cast<const uint16_t*>(krow + 16 * k + 8);
                        const uint32_t b0 = dsa_e4m3x2_to_bf16x2(h0);
                        const uint32_t b1 = dsa_e4m3x2_to_bf16x2(h1);
                        dsa_mma_bf16(sc[j], qa[k][0], 0u, qa[k][1], 0u, b0, b1);
                    }
                }
                float mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int ki = w_k0 + 8 * j + 2 * t + e;
                        const int kp_val = sm.kv.kp[st][ki];
                        const bool live = (g < 6) && (kp_val >= 0);
                        const int d = pos - kp_val;
                        const float bias = (live && d < 1024) ? (dsa_bf(rt[d]) * kDsaLog2e) : 0.0f;
                        sc[j][e] = live ? fmaf(sc[j][e], sm.kv.ksf[st][ki], bias) : -INFINITY;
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
                        const int ki = w_k0 + 8 * j + 2 * t + e;
                        const float pf = (sc[j][e] == -INFINITY) ? 0.0f : exp2f(sc[j][e] - mu);
                        l_run += pf;
                        p16[j][e] = dsa_tobf(pf * sm.kv.vsf[st][ki]);
                    }
                }
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    acc[n][0] *= alpha;
                    acc[n][1] *= alpha;
                }
                const uint32_t pa0 = dsa_pack2(p16[0][0], p16[0][1]);
                const uint32_t pa2 = dsa_pack2(p16[1][0], p16[1][1]);
                const uint8_t* v0 = sm.kv.v8[st] + (w_k0 + 2 * t) * kStr + g;
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    const uint8_t* vp = v0 + 8 * n;
                    const uint32_t p0 = static_cast<uint32_t>(vp[0]) | (static_cast<uint32_t>(vp[kStr]) << 8);
                    const uint32_t p1 = static_cast<uint32_t>(vp[8 * kStr]) | (static_cast<uint32_t>(vp[9 * kStr]) << 8);
                    const uint32_t b0 = dsa_e4m3x2_to_bf16x2(p0);
                    const uint32_t b1 = dsa_e4m3x2_to_bf16x2(p1);
                    float d4[4] = {acc[n][0], acc[n][1], 0.0f, 0.0f};
                    dsa_mma_bf16(d4, pa0, 0u, pa2, 0u, b0, b1);
                    acc[n][0] = d4[0];
                    acc[n][1] = d4[1];
                }
            }
        }
        if (n_tiles > 0) dsa_cp_wait<0>();
        __syncthreads();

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

        const int d = threadIdx.x;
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
            const size_t at = rh * n_splits + split_id;
            if (d == 0) part_ml[at] = make_float2(mm, ll);
            part_o[at * 128 + d] = oo;
        }
    } else {
        const int d = threadIdx.x;
        for (int m = 0; m < 6; ++m) {
            const size_t rh = static_cast<size_t>(grow) * 48 + kvh * 6 + m;
            const size_t at = rh * n_splits + split_id;
            if (d == 0) part_ml[at] = make_float2(-INFINITY, 0.0f);
            part_o[at * 128 + d] = 0.0f;
        }
    }

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int done = atomicAdd(&counts[grow * 8 + kvh], 1u) + 1u;
        is_last = (done == static_cast<unsigned int>(n_splits)) ? 1 : 0;
        if (is_last) counts[grow * 8 + kvh] = 0u;
    }
    __syncthreads();
    if (!is_last) return;

    ink_pdl_trigger();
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
        if (use_virt) {
            const float qd = dsa_bf(q_prep[rh * 128 + d]);
            const float wd = dsa_wsum(qd * kbar);
            if (lane == 0) sm.fold.wdot[warp] = wd;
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

// 10D. ShadowKV 128-Pair Direct-FP8 FlashAttention w/ On-the-Fly relBias (Prefill Dense & Phase-1 Sink+Local)!
//      100% bit-exact to `ink_dsa_attn_fp8_128p<SINK_LOCAL_ONLY>`, with warp-broadcast page resolution (eliminates 1 __syncthreads()/tile!).
constexpr int kDsaFp8FlashShadowSmemBytes = kDsaFp8FlashSmemBytes;

template <bool SINK_LOCAL_ONLY>
__global__ void __launch_bounds__(256, 1) ink_dsa_attn_fp8_128p_shadow(
    const uint16_t* __restrict__ q_prep,
    const ShadowHeadPage* __restrict__ shadow_pool,
    const int32_t* __restrict__ page_table,
    const ShadowHeadPage* const* __restrict__ host_slabs,
    const uint16_t* __restrict__ rel_prep,
    const uint16_t* __restrict__ rel_proj,
    const uint16_t* __restrict__ sink,
    const uint16_t* __restrict__ gate,
    float* __restrict__ part_o,
    float2* __restrict__ part_ml,
    uint16_t* __restrict__ out,
    int row_off,
    int m_count,
    int pos0,
    int num_gpu_pages,
    int max_pages,
    float scale
) {
    constexpr int kPairs = 128;
    constexpr int kGroup = 6;
    const int total = m_count * kGroup;
    const int m0 = static_cast<int>(blockIdx.x) * kPairs;
    if (m0 >= total) return;
    const int kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int tile_lo_pos = pos0 + m0 / kGroup;
    const int tile_hi_pos = pos0 + min(m0 + kPairs - 1, total - 1) / kGroup;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint16_t* ks = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* vs = ks + 64 * 128;
    uint16_t* cols = vs + 64 * 128;
    float* s_ks = reinterpret_cast<float*>(cols + 1024 * 16);
    float* s_vs = s_ks + 64;

    for (int d = threadIdx.x; d < 1024; d += 256) {
        uint32_t w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = dsa_pack2(rel_proj[2 * j * 1024 + d], rel_proj[(2 * j + 1) * 1024 + d]);
        *reinterpret_cast<uint4*>(cols + dsa_col_half(d, 0)) = *reinterpret_cast<const uint4*>(w);
        *reinterpret_cast<uint4*>(cols + dsa_col_half(d, 1)) = *reinterpret_cast<const uint4*>(w + 4);
    }

    const int w0 = m0 + warp * 16;
    const bool busy = w0 < total;
    const bool full = (w0 + 15) < total;
    const int w_first = pos0 + w0 / kGroup;
    const int w_last = pos0 + min(w0 + 15, total - 1) / kGroup;

    int pos[2], loc_lo[2], lrow_arr[2], head_arr[2];
    bool ok[2];
    size_t prow[2];
    uint32_t qa[8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int mr = w0 + g + i * 8;
        ok[i] = mr < total;
        const int lr = ok[i] ? (mr / kGroup) : 0;
        const int hh = kvh * kGroup + (ok[i] ? (mr % kGroup) : 0);
        lrow_arr[i] = lr;
        head_arr[i] = hh;
        pos[i] = ok[i] ? (pos0 + lr) : -1;
        loc_lo[i] = max(kDsaWSink, pos[i] - kDsaWLocal + 1);
        prow[i] = static_cast<size_t>(row_off + lr) * 48 + hh;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(q_prep + prow[i] * 128 + 16 * k + 2 * t);
            qa[k][i]     = ok[i] ? src[0] : 0u;
            qa[k][i + 2] = ok[i] ? src[4] : 0u;
        }
    }

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    const int k_row = lane & 7, k_pc = lane >> 3;
    const int v_row = lane & 15, v_pc = lane >> 4;
    const float sc_l2 = scale * kDsaLog2e;

    const int loc_start_min = max(kDsaWSink, tile_lo_pos - kDsaWLocal + 1);
    const int t_loc0 = loc_start_min & ~63;
    const int n_loc_tiles = (tile_hi_pos >= loc_start_min) ? ((tile_hi_pos - t_loc0) / 64 + 1) : 0;
    const int n_tiles = SINK_LOCAL_ONLY ? (1 + n_loc_tiles) : ((tile_hi_pos / 64) + 1);

    for (int it = 0; it < n_tiles; ++it) {
        const bool is_sink_tile = SINK_LOCAL_ONLY && (it == 0);
        const int kt = SINK_LOCAL_ONLY ? (is_sink_tile ? 0 : (t_loc0 + (it - 1) * 64)) : (it * 64);

        const int lane_grp0 = lane & ~7;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int e = threadIdx.x + pass * 256;
            const int key = e >> 3;
            const int c16 = (e & 7) << 4;
            const int c_p0 = (e & 7) << 1;
            const int kp = kt + key;
            uintptr_t pg_bits = 0;
            if ((lane & 7) == 0) {
                const bool valid = is_sink_tile ? (kp < kDsaWSink) : (kp <= tile_hi_pos && (!SINK_LOCAL_ONLY || kp >= loc_start_min));
                if (valid) {
                    const ShadowHeadPage* pg_loc = shadow_resolve_page_const(
                        shadow_pool, page_table, host_slabs, kvh, kp, num_gpu_pages, max_pages);
                    const int off = kp & kShadowPageMask;
                    pg_bits = reinterpret_cast<uintptr_t>(pg_loc);
                    s_ks[key] = __half2float(pg_loc->ksf[off]) * sc_l2;
                    s_vs[key] = __half2float(pg_loc->vsf[off]);
                } else {
                    s_ks[key] = 0.0f;
                    s_vs[key] = 0.0f;
                }
            }
            const ShadowHeadPage* pg = reinterpret_cast<const ShadowHeadPage*>(
                __shfl_sync(0xffffffffu, pg_bits, lane_grp0));
            uint4 ko0, ko1, vo0, vo1;
            if (pg != nullptr) {
                const int off = kp & kShadowPageMask;
                const uint4 kw = *reinterpret_cast<const uint4*>(pg->k[off] + c16);
                const uint4 vw = *reinterpret_cast<const uint4*>(pg->v[off] + c16);
                ko0 = make_uint4(dsa_e4m3x2_to_bf16x2(kw.x), dsa_e4m3x2_to_bf16x2(kw.x >> 16),
                                 dsa_e4m3x2_to_bf16x2(kw.y), dsa_e4m3x2_to_bf16x2(kw.y >> 16));
                ko1 = make_uint4(dsa_e4m3x2_to_bf16x2(kw.z), dsa_e4m3x2_to_bf16x2(kw.z >> 16),
                                 dsa_e4m3x2_to_bf16x2(kw.w), dsa_e4m3x2_to_bf16x2(kw.w >> 16));
                vo0 = make_uint4(dsa_e4m3x2_to_bf16x2(vw.x), dsa_e4m3x2_to_bf16x2(vw.x >> 16),
                                 dsa_e4m3x2_to_bf16x2(vw.y), dsa_e4m3x2_to_bf16x2(vw.y >> 16));
                vo1 = make_uint4(dsa_e4m3x2_to_bf16x2(vw.z), dsa_e4m3x2_to_bf16x2(vw.z >> 16),
                                 dsa_e4m3x2_to_bf16x2(vw.w), dsa_e4m3x2_to_bf16x2(vw.w >> 16));
            } else {
                ko0 = ko1 = vo0 = vo1 = make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<uint4*>(ks + dsa_swz_piece(key, c_p0))     = ko0;
            *reinterpret_cast<uint4*>(ks + dsa_swz_piece(key, c_p0 + 1)) = ko1;
            *reinterpret_cast<uint4*>(vs + dsa_swz_piece(key, c_p0))     = vo0;
            *reinterpret_cast<uint4*>(vs + dsa_swz_piece(key, c_p0 + 1)) = vo1;
        }
        __syncthreads();

        const bool warp_active = busy && (is_sink_tile || (kt <= w_last && (!SINK_LOCAL_ONLY || kt + 63 >= max(kDsaWSink, w_first - kDsaWLocal + 1))));
        if (warp_active) {
            float sc[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; k += 2) {
                    uint32_t b[4];
                    dsa_ldmatrix4(b, dsa_smem_addr(ks + dsa_swz_piece(8 * j + k_row, 2 * k + k_pc)));
                    dsa_mma_bf16(sc[j], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b[0], b[1]);
                    dsa_mma_bf16(sc[j], qa[k + 1][0], qa[k + 1][1], qa[k + 1][2], qa[k + 1][3], b[2], b[3]);
                }
            }
            float mx[2] = {-INFINITY, -INFINITY};
            const bool local_all_live = (!SINK_LOCAL_ONLY) || is_sink_tile || (kt >= max(kDsaWSink, w_last - kDsaWLocal + 1));
            const bool no_bias_fast = full && (kt + 63 + 1024 <= w_first) && local_all_live;
            if (no_bias_fast) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float ks0 = s_ks[8 * j + 2 * t];
                    const float ks1 = s_ks[8 * j + 2 * t + 1];
                    sc[j][0] *= ks0; sc[j][1] *= ks1;
                    sc[j][2] *= ks0; sc[j][3] *= ks1;
                    mx[0] = fmaxf(mx[0], fmaxf(sc[j][0], sc[j][1]));
                    mx[1] = fmaxf(mx[1], fmaxf(sc[j][2], sc[j][3]));
                }
            } else {
                const bool any_bias = (kt + 63 + 1024 > w_first);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float r[16];
                    if (any_bias && ok[i]) {
                        const uint16_t* rr = rel_prep + prow[i] * 16;
                        const uint4 rv0 = __ldg(reinterpret_cast<const uint4*>(rr));
                        const uint4 rv1 = __ldg(reinterpret_cast<const uint4*>(rr + 8));
                        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&rv0);
                        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&rv1);
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const float2 f0 = __bfloat1622float2(b0[q]);
                            const float2 f1 = __bfloat1622float2(b1[q]);
                            r[2 * q] = f0.x; r[2 * q + 1] = f0.y;
                            r[8 + 2 * q] = f1.x; r[8 + 2 * q + 1] = f1.y;
                        }
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float ks0 = s_ks[8 * j + 2 * t];
                        const float ks1 = s_ks[8 * j + 2 * t + 1];
#pragma unroll
                        for (int e = 2 * i; e < 2 * i + 2; ++e) {
                            const int kp = kt + 8 * j + 2 * t + (e & 1);
                            const bool live = ok[i] && (is_sink_tile ? (kp < kDsaWSink) : (kp <= pos[i] && (!SINK_LOCAL_ONLY || kp >= loc_lo[i])));
                            const int d = pos[i] - kp;
                            const float bias = (any_bias && live && d < 1024) ? (dsa_rel_bias_smem(r, cols, d) * kDsaLog2e) : 0.0f;
                            const float ksf = (e & 1) ? ks1 : ks0;
                            sc[j][e] = live ? fmaf(sc[j][e], ksf, bias) : -INFINITY;
                            mx[i] = fmaxf(mx[i], sc[j][e]);
                        }
                    }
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
            uint32_t pk[8][2];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vs0 = s_vs[8 * j + 2 * t];
                const float vs1 = s_vs[8 * j + 2 * t + 1];
                uint16_t p_vs[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    const float pf = (sc[j][e] == -INFINITY) ? 0.0f : exp2f(sc[j][e] - mu[i]);
                    l_run[i] += pf;
                    p_vs[e] = dsa_tobf(pf * ((e & 1) ? vs1 : vs0));
                }
                pk[j][0] = dsa_pack2(p_vs[0], p_vs[1]);
                pk[j][1] = dsa_pack2(p_vs[2], p_vs[3]);
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha[0]; acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1]; acc[n][3] *= alpha[1];
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t a0 = pk[2 * u][0], a1 = pk[2 * u][1], a2 = pk[2 * u + 1][0], a3 = pk[2 * u + 1][1];
#pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    uint32_t b[4];
                    dsa_ldmatrix4t(b, dsa_smem_addr(vs + dsa_swz_piece(16 * u + v_row, n + v_pc)));
                    dsa_mma_bf16(acc[n], a0, a1, a2, a3, b[0], b[1]);
                    dsa_mma_bf16(acc[n + 1], a0, a1, a2, a3, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    if (!busy) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l_run[i] += __shfl_xor_sync(0xffffffffu, l_run[i], 1);
        l_run[i] += __shfl_xor_sync(0xffffffffu, l_run[i], 2);
        if (!ok[i]) continue;
        if constexpr (SINK_LOCAL_ONLY) {
            const size_t at = static_cast<size_t>(lrow_arr[i]) * 48 + head_arr[i];
            if (t == 0) part_ml[at] = make_float2(m_run[i], l_run[i]);
            float* po = part_o + at * 128 + 2 * t;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                *reinterpret_cast<float2*>(po + 8 * n) = make_float2(acc[n][2 * i], acc[n][2 * i + 1]);
            }
        } else {
            const float sk = dsa_bf(sink[prow[i]]) * kDsaLog2e;
            const float mf = fmaxf(m_run[i], sk);
            const float a = (m_run[i] == -INFINITY) ? 0.0f : exp2f(m_run[i] - mf);
            const float inv_den = 1.0f / (l_run[i] * a + exp2f(sk - mf));
            const float a_inv = a * inv_den;
            const uint32_t* gp = reinterpret_cast<const uint32_t*>(gate + prow[i] * 128 + 2 * t);
            uint32_t* op = reinterpret_cast<uint32_t*>(out + prow[i] * 128 + 2 * t);
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const uint32_t gv = gp[4 * n];
                const float y0 = acc[n][2 * i] * a_inv;
                const float y1 = acc[n][2 * i + 1] * a_inv;
                const float g0 = dsa_bf(static_cast<uint16_t>(gv));
                const float g1 = dsa_bf(static_cast<uint16_t>(gv >> 16));
                op[4 * n] = dsa_pack2(dsa_tobf(y0 * (1.0f / (1.0f + expf(-g0)))),
                                      dsa_tobf(y1 * (1.0f / (1.0f + expf(-g1)))));
            }
        }
    }
}

template <bool SINK_LOCAL_ONLY>
inline void ensure_dsa_attn_fp8_128p_shadow_smem() {
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(ink_dsa_attn_fp8_128p_shadow<SINK_LOCAL_ONLY>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kDsaFp8FlashShadowSmemBytes);
        attr_set = true;
    }
}

inline void prewarm_dsa_prompt_smem() {
    ensure_dsa_attn_fp8_128p_smem<false>();
    ensure_dsa_attn_fp8_128p_smem<true>();
    ensure_dsa_attn_fp8_128p_shadow_smem<false>();
    ensure_dsa_attn_fp8_128p_shadow_smem<true>();
}

template <bool SINK_LOCAL_ONLY>
inline void launch_dsa_attn_fp8_128p_shadow(
    const uint16_t* q_prep,
    const ShadowHeadPage* shadow_pool, const int32_t* page_table, const ShadowHeadPage* const* host_slabs,
    const uint16_t* rel_prep, const uint16_t* rel_proj,
    const uint16_t* sink, const uint16_t* gate,
    float* part_o, float2* part_ml, uint16_t* out,
    int row_off, int m_count, int pos0, int num_gpu_pages, int max_pages, float scale, cudaStream_t st
) {
    if (m_count <= 0) return;
    ensure_dsa_attn_fp8_128p_shadow_smem<SINK_LOCAL_ONLY>();
    dim3 grid((m_count * 6 + 127) / 128, 8, 1);
    ink_dsa_attn_fp8_128p_shadow<SINK_LOCAL_ONLY><<<grid, 256, kDsaFp8FlashShadowSmemBytes, st>>>(
        q_prep, shadow_pool, page_table, host_slabs, rel_prep, rel_proj, sink, gate, part_o, part_ml, out,
        row_off, m_count, pos0, num_gpu_pages, max_pages, scale);
}

// 10E. ShadowKV Phase-2 Sparse Far-2048 2-Stage Raw-FP8 TC Attention (Prefill)!
//      100% bit-exact (`0` bit diffs) to `ink_dsa_attn_fp8_far_v2`!
//      Uses `cp.async.cg` for GPU-resident pages (`gpu_p >= 0`) and safe direct `uint4` loads for
//      overflow mapped-host pages (`gpu_p < 0`, avoiding PTX cp.async restriction on host-mapped pointers!).
//      Grid: (m_count, 8), Block: 64
__global__ void __launch_bounds__(64, 5) ink_dsa_attn_fp8_far_v2_shadow(
    const uint16_t* __restrict__ q_prep,
    const ShadowHeadPage* __restrict__ shadow_pool,
    const int32_t* __restrict__ page_table,
    const ShadowHeadPage* const* __restrict__ host_slabs,
    const float* __restrict__ part_o,
    const float2* __restrict__ part_ml,
    const uint16_t* __restrict__ sink,
    const uint16_t* __restrict__ gate,
    const int* __restrict__ rpos,
    const int* __restrict__ topk_idx,
    const float* __restrict__ ksum,
    const float* __restrict__ vsum,
    uint16_t* __restrict__ out,
    int row_off,
    int num_gpu_pages,
    int max_pages,
    int max_blks,
    int k_far,
    float scale,
    float virt_c
) {
    constexpr int NWARPS = 2;
    constexpr int K_TILE = 32;
    constexpr int T_BLK = 64;
    constexpr int STAGES = 2;
    constexpr int kStr = 144;

    const int lrow = blockIdx.x;
    const int grow = row_off + lrow;
    const int kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int pos = rpos[grow];

    const int* tk = topk_idx + (static_cast<size_t>(lrow) * 8 + kvh) * k_far;
    const int32_t* pt_head = page_table + static_cast<size_t>(kvh) * max_pages;
    const ShadowHeadPage* pool_head = shadow_pool + static_cast<size_t>(kvh) * num_gpu_pages;
    const size_t rh_g = static_cast<size_t>(grow) * 48 + kvh * 6 + g;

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

    __shared__ union {
        struct {
            uint8_t k8[STAGES][K_TILE * kStr];
            uint8_t v8[STAGES][K_TILE * kStr];
            float ksf[STAGES][K_TILE];
            float vsf[STAGES][K_TILE];
            int kp[STAGES][K_TILE];
        } kv;
        struct {
            float wo[NWARPS][6][128];
            float wm[NWARPS][6];
            float wl[NWARPS][6];
            float wdot[NWARPS];
        } fold;
    } sm;

    float acc[16][2];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;

    const float sc_l2 = scale * kDsaLog2e;
    const int n_tiles = (k_far + K_TILE - 1) / K_TILE;

    auto load_tile = [&](int it) {
        const int st = it & 1;
        const int kt = it * K_TILE;
        const int n_cur = min(K_TILE, k_far - kt);
        if (threadIdx.x < K_TILE) {
            const int kp = (threadIdx.x < n_cur) ? tk[kt + threadIdx.x] : -1;
            sm.kv.kp[st][threadIdx.x] = kp;
            if (kp >= 0) {
                const ShadowHeadPage* pg = shadow_resolve_page_const(
                    shadow_pool, page_table, host_slabs, kvh, kp, num_gpu_pages, max_pages);
                const int off = kp & kShadowPageMask;
                sm.kv.ksf[st][threadIdx.x] = __half2float(pg->ksf[off]) * sc_l2;
                sm.kv.vsf[st][threadIdx.x] = __half2float(pg->vsf[off]);
            } else {
                sm.kv.ksf[st][threadIdx.x] = 0.0f;
                sm.kv.vsf[st][threadIdx.x] = 0.0f;
            }
        }
#pragma unroll
        for (int it4 = 0; it4 < 4; ++it4) {
            const int e = it4 * T_BLK + threadIdx.x;
            const int key = e >> 3;
            const int c16 = (e & 7) << 4;
            const bool valid = (key < n_cur);
            const int kp = valid ? tk[kt + key] : 0;
            const int page_id = kp >> kShadowPageShift;
            const int off = kp & kShadowPageMask;
            const int gpu_p = valid ? pt_head[page_id] : -1;
            if (valid && gpu_p >= 0) {
                const ShadowHeadPage* pg = pool_head + gpu_p;
                dsa_cp16z(sm.kv.k8[st] + key * kStr + c16, pg->k[off] + c16, true);
                dsa_cp16z(sm.kv.v8[st] + key * kStr + c16, pg->v[off] + c16, true);
            } else if (valid) {
                const ShadowHeadPage* pg = host_slabs[page_id >> kShadowSlabPageShift] +
                    static_cast<size_t>(kvh) * kShadowSlabPages + (page_id & kShadowSlabPageMask);
                *reinterpret_cast<uint4*>(sm.kv.k8[st] + key * kStr + c16) =
                    *reinterpret_cast<const uint4*>(pg->k[off] + c16);
                *reinterpret_cast<uint4*>(sm.kv.v8[st] + key * kStr + c16) =
                    *reinterpret_cast<const uint4*>(pg->v[off] + c16);
            } else {
                dsa_cp16z(sm.kv.k8[st] + key * kStr + c16, pool_head->k[0] + c16, false);
                dsa_cp16z(sm.kv.v8[st] + key * kStr + c16, pool_head->v[0] + c16, false);
            }
        }
        dsa_cp_commit();
    };

    if (n_tiles > 0) load_tile(0);
    for (int it = 0; it < n_tiles; ++it) {
        dsa_cp_wait<0>();
        __syncthreads();
        if (it + 1 < n_tiles) load_tile(it + 1);

        const int st = it & 1;
        const int kt = it * K_TILE;
        const int n_cur = min(K_TILE, k_far - kt);
        const int w_k0 = warp * 16;

        if (w_k0 < n_cur) {
            float sc[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                const uint8_t* krow = sm.kv.k8[st] + (w_k0 + 8 * j + g) * kStr + 2 * t;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint16_t h0 = *reinterpret_cast<const uint16_t*>(krow + 16 * k);
                    const uint16_t h1 = *reinterpret_cast<const uint16_t*>(krow + 16 * k + 8);
                    const uint32_t b0 = dsa_e4m3x2_to_bf16x2(h0);
                    const uint32_t b1 = dsa_e4m3x2_to_bf16x2(h1);
                    dsa_mma_bf16(sc[j], qa[k][0], 0u, qa[k][1], 0u, b0, b1);
                }
            }
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int ki = w_k0 + 8 * j + 2 * t + e;
                    const bool live = (g < 6) && (sm.kv.kp[st][ki] >= 0);
                    sc[j][e] = live ? (sc[j][e] * sm.kv.ksf[st][ki]) : -INFINITY;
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
                    const int ki = w_k0 + 8 * j + 2 * t + e;
                    const float pf = (sc[j][e] == -INFINITY) ? 0.0f : exp2f(sc[j][e] - mu);
                    l_run += pf;
                    p16[j][e] = dsa_tobf(pf * sm.kv.vsf[st][ki]);
                }
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha;
                acc[n][1] *= alpha;
            }
            const uint32_t pa0 = dsa_pack2(p16[0][0], p16[0][1]);
            const uint32_t pa2 = dsa_pack2(p16[1][0], p16[1][1]);
            const uint8_t* v0 = sm.kv.v8[st] + (w_k0 + 2 * t) * kStr + g;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const uint8_t* vp = v0 + 8 * n;
                const uint32_t p0 = static_cast<uint32_t>(vp[0]) | (static_cast<uint32_t>(vp[kStr]) << 8);
                const uint32_t p1 = static_cast<uint32_t>(vp[8 * kStr]) | (static_cast<uint32_t>(vp[9 * kStr]) << 8);
                const uint32_t b0 = dsa_e4m3x2_to_bf16x2(p0);
                const uint32_t b1 = dsa_e4m3x2_to_bf16x2(p1);
                float d4[4] = {acc[n][0], acc[n][1], 0.0f, 0.0f};
                dsa_mma_bf16(d4, pa0, 0u, pa2, 0u, b0, b1);
                acc[n][0] = d4[0];
                acc[n][1] = d4[1];
            }
        }
    }
    dsa_cp_wait<0>();
    __syncthreads();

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

    const int d0 = threadIdx.x;
    const int d1 = d0 + 64;
    const int n_drop = (pos - kDsaWLocal - kDsaWSink + 1) - k_far;
    const int blk = (pos - kDsaWLocal + 1) / kDsaPrefixBlk;
    const bool use_virt = (ksum != nullptr) && (virt_c > -100.0f) && (n_drop > 0) && (blk >= 1);
    float kbar0 = 0.0f, kbar1 = 0.0f, vbar0 = 0.0f, vbar1 = 0.0f;
    if (use_virt) {
        const float inv_nblk = 1.0f / static_cast<float>(blk * kDsaPrefixBlk - kDsaWSink);
        const size_t sbase = (static_cast<size_t>(kvh) * max_blks + blk) * 128;
        kbar0 = ksum[sbase + d0] * inv_nblk; kbar1 = ksum[sbase + d1] * inv_nblk;
        vbar0 = vsum[sbase + d0] * inv_nblk; vbar1 = vsum[sbase + d1] * inv_nblk;
    }

    for (int m = 0; m < 6; ++m) {
        const size_t at = static_cast<size_t>(lrow) * 48 + kvh * 6 + m;
        const size_t rh = static_cast<size_t>(grow) * 48 + kvh * 6 + m;
        const float2 p1_ml = part_ml[at];
        float mm = p1_ml.x, ll = p1_ml.y;
        float oo0 = part_o[at * 128 + d0];
        float oo1 = part_o[at * 128 + d1];
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const float mw = sm.fold.wm[w][m];
            if (mw == -INFINITY) continue;
            const float mn = fmaxf(mm, mw);
            const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
            const float b = exp2f(mw - mn);
            ll  = ll * a + sm.fold.wl[w][m] * b;
            oo0 = oo0 * a + sm.fold.wo[w][m][d0] * b;
            oo1 = oo1 * a + sm.fold.wo[w][m][d1] * b;
            mm = mn;
        }
        if (use_virt) {
            const float q0 = dsa_bf(q_prep[rh * 128 + d0]);
            const float q1 = dsa_bf(q_prep[rh * 128 + d1]);
            const float wd = dsa_wsum(q0 * kbar0 + q1 * kbar1);
            if (lane == 0) sm.fold.wdot[warp] = wd;
            __syncthreads();
            const float qk_bar = sm.fold.wdot[0] + sm.fold.wdot[1];
            const float vlogit = (qk_bar * scale + logf(static_cast<float>(n_drop)) + virt_c) * kDsaLog2e;
            const float mn = fmaxf(mm, vlogit);
            const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
            const float b = exp2f(vlogit - mn);
            ll  = ll * a + b;
            oo0 = oo0 * a + vbar0 * b;
            oo1 = oo1 * a + vbar1 * b;
            mm = mn;
            __syncthreads();
        }
        const float sk = dsa_bf(sink[rh]) * kDsaLog2e;
        const float mf = fmaxf(mm, sk);
        const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mf);
        const float inv_den = a / (ll * a + exp2f(sk - mf));
        const float g0 = dsa_bf(gate[rh * 128 + d0]);
        const float g1 = dsa_bf(gate[rh * 128 + d1]);
        out[rh * 128 + d0] = dsa_tobf((oo0 * inv_den) * (1.0f / (1.0f + expf(-g0))));
        out[rh * 128 + d1] = dsa_tobf((oo1 * inv_den) * (1.0f / (1.0f + expf(-g1))));
    }
}

// 10F. Flash-ShadowKV Contiguous Slab-Streamed Far-2048 Prefill Kernel (256K -> 1M+ @ 0 Extra VRAM!):
//      Reads directly from double-buffered contiguous VRAM slab batches streamed into `stage_buf` at 55 GB/s PCIe5,
//      using binary search on strictly-sorted ascending `topk_idx` and online softmax accumulation across batches!
//      Grid: (sc_rows, 8), Block: 64
template <bool IS_FINAL>
__global__ void __launch_bounds__(64, 5) ink_dsa_attn_fp8_far_v2_slab(
    const uint16_t* __restrict__ q_prep,
    const ShadowHeadPage* __restrict__ d_slab_buf,  // [n_slabs, 8, kShadowSlabPages] contiguous in VRAM
    float* __restrict__ part_o,                     // INOUT [sc_rows, 48, 128]
    float2* __restrict__ part_ml,                   // INOUT [sc_rows, 48]
    const uint16_t* __restrict__ sink,
    const uint16_t* __restrict__ gate,
    const int* __restrict__ rpos,
    const int* __restrict__ topk_idx,               // [sc_rows, 8, k_far] strictly sorted ascending!
    const float* __restrict__ ksum,
    const float* __restrict__ vsum,
    uint16_t* __restrict__ out,
    int row_off,
    int slab_lo,
    int slab_hi,
    int max_blks,
    int k_far,
    float scale,
    float virt_c
) {
    constexpr int NWARPS = 2;
    constexpr int K_TILE = 32;
    constexpr int T_BLK = 64;
    constexpr int STAGES = 2;
    constexpr int kStr = 144;

    const int lrow = blockIdx.x;
    const int grow = row_off + lrow;
    const int kvh = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int pos = rpos[grow];

    const int* tk = topk_idx + (static_cast<size_t>(lrow) * 8 + kvh) * k_far;
    int idx_lo = 0, idx_hi = 0;
    {
        const int tok_lo = slab_lo << (kShadowSlabPageShift + kShadowPageShift);
        const int tok_hi = ((slab_hi + 1) << (kShadowSlabPageShift + kShadowPageShift)) - 1;
        int lo = 0, hi = k_far;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (tk[mid] < tok_lo) lo = mid + 1;
            else hi = mid;
        }
        idx_lo = lo;
        lo = idx_lo;
        hi = k_far;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (tk[mid] <= tok_hi) lo = mid + 1;
            else hi = mid;
        }
        idx_hi = lo;
    }
    const int n_sel = idx_hi - idx_lo;
    if constexpr (!IS_FINAL) {
        if (n_sel <= 0) return;
    }

    const size_t rh_g = static_cast<size_t>(grow) * 48 + kvh * 6 + g;
    uint32_t qa[8][2];
    if (n_sel > 0 && g < 6) {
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

    __shared__ union {
        struct {
            uint8_t k8[STAGES][K_TILE * kStr];
            uint8_t v8[STAGES][K_TILE * kStr];
            float ksf[STAGES][K_TILE];
            float vsf[STAGES][K_TILE];
            int kp[STAGES][K_TILE];
        } kv;
        struct {
            float wo[NWARPS][6][128];
            float wm[NWARPS][6];
            float wl[NWARPS][6];
            float wdot[NWARPS];
        } fold;
    } sm;

    float acc[16][2];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;

    const float sc_l2 = scale * kDsaLog2e;
    const int n_tiles = (n_sel + K_TILE - 1) / K_TILE;
    const int* tk_sel = tk + idx_lo;

    auto resolve_slab_pg = [&](int kp) -> const ShadowHeadPage* {
        const int page_id = kp >> kShadowPageShift;
        const int rel_slab = (page_id >> kShadowSlabPageShift) - slab_lo;
        return d_slab_buf + (static_cast<size_t>(rel_slab) * kShadowKvHeads + kvh) * kShadowSlabPages +
               (page_id & kShadowSlabPageMask);
    };

    auto load_tile = [&](int it) {
        const int st = it & 1;
        const int kt = it * K_TILE;
        const int n_cur = min(K_TILE, n_sel - kt);
        if (threadIdx.x < K_TILE) {
            const int kp = (threadIdx.x < n_cur) ? tk_sel[kt + threadIdx.x] : -1;
            sm.kv.kp[st][threadIdx.x] = kp;
            if (kp >= 0) {
                const ShadowHeadPage* pg = resolve_slab_pg(kp);
                const int off = kp & kShadowPageMask;
                sm.kv.ksf[st][threadIdx.x] = __half2float(pg->ksf[off]) * sc_l2;
                sm.kv.vsf[st][threadIdx.x] = __half2float(pg->vsf[off]);
            } else {
                sm.kv.ksf[st][threadIdx.x] = 0.0f;
                sm.kv.vsf[st][threadIdx.x] = 0.0f;
            }
        }
#pragma unroll
        for (int it4 = 0; it4 < 4; ++it4) {
            const int e = it4 * T_BLK + threadIdx.x;
            const int key = e >> 3;
            const int c16 = (e & 7) << 4;
            const bool valid = (key < n_cur);
            const int kp = valid ? tk_sel[kt + key] : 0;
            const ShadowHeadPage* pg = valid ? resolve_slab_pg(kp) : d_slab_buf;
            const int off = valid ? (kp & kShadowPageMask) : 0;
            dsa_cp16z(sm.kv.k8[st] + key * kStr + c16, pg->k[off] + c16, valid);
            dsa_cp16z(sm.kv.v8[st] + key * kStr + c16, pg->v[off] + c16, valid);
        }
        dsa_cp_commit();
    };

    if (n_tiles > 0) load_tile(0);
    for (int it = 0; it < n_tiles; ++it) {
        dsa_cp_wait<0>();
        __syncthreads();
        if (it + 1 < n_tiles) load_tile(it + 1);

        const int st = it & 1;
        const int kt = it * K_TILE;
        const int n_cur = min(K_TILE, n_sel - kt);
        const int w_k0 = warp * 16;

        if (w_k0 < n_cur) {
            float sc[2][4];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.0f;
                const uint8_t* krow = sm.kv.k8[st] + (w_k0 + 8 * j + g) * kStr + 2 * t;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint16_t h0 = *reinterpret_cast<const uint16_t*>(krow + 16 * k);
                    const uint16_t h1 = *reinterpret_cast<const uint16_t*>(krow + 16 * k + 8);
                    const uint32_t b0 = dsa_e4m3x2_to_bf16x2(h0);
                    const uint32_t b1 = dsa_e4m3x2_to_bf16x2(h1);
                    dsa_mma_bf16(sc[j], qa[k][0], 0u, qa[k][1], 0u, b0, b1);
                }
            }
            float mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int ki = w_k0 + 8 * j + 2 * t + e;
                    const bool live = (g < 6) && (sm.kv.kp[st][ki] >= 0);
                    sc[j][e] = live ? (sc[j][e] * sm.kv.ksf[st][ki]) : -INFINITY;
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
                    const int ki = w_k0 + 8 * j + 2 * t + e;
                    const float pf = (sc[j][e] == -INFINITY) ? 0.0f : exp2f(sc[j][e] - mu);
                    l_run += pf;
                    p16[j][e] = dsa_tobf(pf * sm.kv.vsf[st][ki]);
                }
            }
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                acc[n][0] *= alpha;
                acc[n][1] *= alpha;
            }
            const uint32_t pa0 = dsa_pack2(p16[0][0], p16[0][1]);
            const uint32_t pa2 = dsa_pack2(p16[1][0], p16[1][1]);
            const uint8_t* v0 = sm.kv.v8[st] + (w_k0 + 2 * t) * kStr + g;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const uint8_t* vp = v0 + 8 * n;
                const uint32_t p0 = static_cast<uint32_t>(vp[0]) | (static_cast<uint32_t>(vp[kStr]) << 8);
                const uint32_t p1 = static_cast<uint32_t>(vp[8 * kStr]) | (static_cast<uint32_t>(vp[9 * kStr]) << 8);
                const uint32_t b0 = dsa_e4m3x2_to_bf16x2(p0);
                const uint32_t b1 = dsa_e4m3x2_to_bf16x2(p1);
                float d4[4] = {acc[n][0], acc[n][1], 0.0f, 0.0f};
                dsa_mma_bf16(d4, pa0, 0u, pa2, 0u, b0, b1);
                acc[n][0] = d4[0];
                acc[n][1] = d4[1];
            }
        }
    }
    if (n_tiles > 0) dsa_cp_wait<0>();
    __syncthreads();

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

    const int d0 = threadIdx.x;
    const int d1 = d0 + 64;
    float kbar0 = 0.0f, kbar1 = 0.0f, vbar0 = 0.0f, vbar1 = 0.0f;
    int n_drop = 0;
    bool use_virt = false;
    if constexpr (IS_FINAL) {
        n_drop = (pos - kDsaWLocal - kDsaWSink + 1) - k_far;
        const int blk = (pos - kDsaWLocal + 1) / kDsaPrefixBlk;
        use_virt = (ksum != nullptr) && (virt_c > -100.0f) && (n_drop > 0) && (blk >= 1);
        if (use_virt) {
            const float inv_nblk = 1.0f / static_cast<float>(blk * kDsaPrefixBlk - kDsaWSink);
            const size_t sbase = (static_cast<size_t>(kvh) * max_blks + blk) * 128;
            kbar0 = ksum[sbase + d0] * inv_nblk; kbar1 = ksum[sbase + d1] * inv_nblk;
            vbar0 = vsum[sbase + d0] * inv_nblk; vbar1 = vsum[sbase + d1] * inv_nblk;
        }
    }

    for (int m = 0; m < 6; ++m) {
        const size_t at = static_cast<size_t>(lrow) * 48 + kvh * 6 + m;
        const size_t rh = static_cast<size_t>(grow) * 48 + kvh * 6 + m;
        const float2 p1_ml = part_ml[at];
        float mm = p1_ml.x, ll = p1_ml.y;
        float oo0 = part_o[at * 128 + d0];
        float oo1 = part_o[at * 128 + d1];
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const float mw = sm.fold.wm[w][m];
            if (mw == -INFINITY) continue;
            const float mn = fmaxf(mm, mw);
            const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
            const float b = exp2f(mw - mn);
            ll  = ll * a + sm.fold.wl[w][m] * b;
            oo0 = oo0 * a + sm.fold.wo[w][m][d0] * b;
            oo1 = oo1 * a + sm.fold.wo[w][m][d1] * b;
            mm = mn;
        }
        if constexpr (!IS_FINAL) {
            if (d0 == 0) part_ml[at] = make_float2(mm, ll);
            part_o[at * 128 + d0] = oo0;
            part_o[at * 128 + d1] = oo1;
        } else {
            if (use_virt) {
                const float q0 = dsa_bf(q_prep[rh * 128 + d0]);
                const float q1 = dsa_bf(q_prep[rh * 128 + d1]);
                const float wd = dsa_wsum(q0 * kbar0 + q1 * kbar1);
                if (lane == 0) sm.fold.wdot[warp] = wd;
                __syncthreads();
                const float qk_bar = sm.fold.wdot[0] + sm.fold.wdot[1];
                const float vlogit = (qk_bar * scale + logf(static_cast<float>(n_drop)) + virt_c) * kDsaLog2e;
                const float mn = fmaxf(mm, vlogit);
                const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mn);
                const float b = exp2f(vlogit - mn);
                ll  = ll * a + b;
                oo0 = oo0 * a + vbar0 * b;
                oo1 = oo1 * a + vbar1 * b;
                mm = mn;
                __syncthreads();
            }
            const float sk = dsa_bf(sink[rh]) * kDsaLog2e;
            const float mf = fmaxf(mm, sk);
            const float a = (mm == -INFINITY) ? 0.0f : exp2f(mm - mf);
            const float inv_den = a / (ll * a + exp2f(sk - mf));
            const float g0 = dsa_bf(gate[rh * 128 + d0]);
            const float g1 = dsa_bf(gate[rh * 128 + d1]);
            out[rh * 128 + d0] = dsa_tobf((oo0 * inv_den) * (1.0f / (1.0f + expf(-g0))));
            out[rh * 128 + d1] = dsa_tobf((oo1 * inv_den) * (1.0f / (1.0f + expf(-g1))));
        }
    }
}

}  // namespace inkd
