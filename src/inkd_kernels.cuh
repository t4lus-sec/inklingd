#pragma once
// Inkling-2-Small CUDA glue + NF12 / FP8-KV / MTP-quant hillclimb kernels (sm_120a).
#include <cstdint>
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>

namespace inkd {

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


// Exact AttnRes boundary update (matches small_ops.metal:237):
// if boundary > 0: blocks[row, boundary-1, d] = p[row, d]; t[row, d] = float(x[row, d])
// else:            t[row, d] = float(p[row, d]) + float(x[row, d])
__global__ void ink_attention_partial(
    const uint16_t* __restrict__ p,
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ blocks,  // [max_rows, 8, H] or [8][max_rows, H]? Layout: blocks[slot][row * H + d]!
    float* __restrict__ t,
    int rows,
    int H,
    int boundary_slot,  // -1 if not boundary, else 0..7
    int max_rows_stride // stride in rows between block pointers if contiguous
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * H;
    if (i >= total) return;
    const float pv = __uint_as_float(static_cast<uint32_t>(p[i]) << 16);
    const float xv = __uint_as_float(static_cast<uint32_t>(x[i]) << 16);
    if (boundary_slot >= 0) {
        t[i] = xv;
        blocks[static_cast<size_t>(boundary_slot) * max_rows_stride * H + i] = p[i];
    } else {
        t[i] = pv + xv;
    }
}

// Post-MLP residual update: p[i] = bf16(t[i] + float(x[i]))
__global__ void ink_mlp_partial(
    const float* __restrict__ t,
    const uint16_t* __restrict__ x,
    uint16_t* __restrict__ p,
    int count
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float xv = __uint_as_float(static_cast<uint32_t>(x[i]) << 16);
    p[i] = __bfloat16_as_ushort(__float2bfloat16_rn(t[i] + xv));
}

// Capture DSpark tap channel ch (0..7) into taps[row, ch, d] ([rows, 8, H] BF16)
__global__ void ink_capture_tap(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ taps,
    int rows,
    int H,
    int ch,
    int n_taps
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * H;
    if (i >= total) return;
    const size_t row = i / H;
    const size_t d = i % H;
    taps[(row * n_taps + ch) * H + d] = src[i];
}

// On-the-fly FP32 tap accumulation for MTP Global L2 (exact tap order ch = 0..7 -> 0.0 ULP vs tf_ink2_dsp_mix!)
__global__ void ink_accum_tap_g2_f32(
    const uint16_t* __restrict__ src,
    const float* __restrict__ d_alpha_ptr,
    float* __restrict__ dst_f32,
    int rows,
    int H,
    bool is_first
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(H);
    if (i >= total) return;
    const float a = *d_alpha_ptr;
    const float x = __uint_as_float(static_cast<uint32_t>(src[i]) << 16);
    if (is_first) {
        dst_f32[i] = x * a;
    } else {
        dst_f32[i] = dst_f32[i] + x * a;
    }
}

// Split packed local [rows, Q+KV+KV+REL+Q] -> separate contiguous buffers (skipped when rows==1 via zero-copy!)
__global__ void ink_split_qkvrg(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ q,
    uint16_t* __restrict__ k,
    uint16_t* __restrict__ vv,
    uint16_t* __restrict__ rel,
    uint16_t* __restrict__ gate,
    int rows
) {
    const int row = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = 6144 + 1024 + 1024 + 768 + 6144;  // 15104
    if (row >= rows || c >= total) return;
    const uint16_t v = src[static_cast<size_t>(row) * total + c];
    if (c < 6144) q[static_cast<size_t>(row) * 6144 + c] = v;
    else if (c < 7168) k[static_cast<size_t>(row) * 1024 + (c - 6144)] = v;
    else if (c < 8192) vv[static_cast<size_t>(row) * 1024 + (c - 7168)] = v;
    else if (c < 8960) rel[static_cast<size_t>(row) * 768 + (c - 8192)] = v;
    else gate[static_cast<size_t>(row) * 6144 + (c - 8960)] = v;
}

__global__ void ink_split_qrg(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ q,
    uint16_t* __restrict__ rel,
    uint16_t* __restrict__ gate,
    int rows
) {
    const int row = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = 6144 + 768 + 6144;  // 13056
    if (row >= rows || c >= total) return;
    const uint16_t v = src[static_cast<size_t>(row) * total + c];
    if (c < 6144) q[static_cast<size_t>(row) * 6144 + c] = v;
    else if (c < 6912) rel[static_cast<size_t>(row) * 768 + (c - 6144)] = v;
    else gate[static_cast<size_t>(row) * 6144 + (c - 6912)] = v;
}

// Vectorized uint4 SwiGLU over packed [rows, 2 * inter] where each row is [gate(inter), up(inter)]
__global__ void ink_swiglu_packed_bf16(
    const uint16_t* __restrict__ gu,
    uint16_t* __restrict__ out,
    int rows, int inter
) {
    const int row = blockIdx.y;
    const int c8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int inter8 = inter >> 3;
    if (row >= rows || c8 >= inter8) return;
    const uint16_t* r = gu + static_cast<size_t>(row) * (2 * inter);
    const uint4 gv = *reinterpret_cast<const uint4*>(r + (c8 << 3));
    const uint4 uv = *reinterpret_cast<const uint4*>(r + inter + (c8 << 3));
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 fg = __bfloat1622float2(g2[j]);
        const float2 fu = __bfloat1622float2(u2[j]);
        const float y0 = __fmul_rn(__fdiv_rn(fg.x, __fadd_rn(1.0f, expf(-fg.x))), fu.x);
        const float y1 = __fmul_rn(__fdiv_rn(fg.y, __fadd_rn(1.0f, expf(-fg.y))), fu.y);
        o2[j] = __float22bfloat162_rn(make_float2(y0, y1));
    }
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * inter + (c8 << 3)) = ov;
}

// Convert FP32 -> BF16
__global__ void ink_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __bfloat16_as_ushort(__float2bfloat16_rn(src[i]));
}

// Convert BF16 -> FP32
__global__ void ink_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __uint_as_float(static_cast<uint32_t>(src[i]) << 16);
}

// ============================================================================
// HILLCLIMB STEP 1: Custom Blackwell sm_120a NF12 (12-bit Block-Packed Float)
// Packs 2 x 12-bit signed-magnitude/quantized values per 3 bytes (32 values = 48B + 2B fp16 scale = 50B -> 12.5 bpw!)
// Wait: for ultra-fast 128-bit coalesced vector loads on sm_120a, pack 32 values into:
//   - 12 x uint32_t (48 bytes = 384 bits = 32 x 12-bit signed integers in [-2047, +2047])
//   - 1 x half scale per 32-element group (stored in separate coalesced scale array [N, K/32] FP16!)
//   - Effective footprint: 12.5 bits/weight (saves 21.9% VRAM & bandwidth vs BF16, max quantization error ~2.4e-4 -> KL < 0.0001!!)
// ============================================================================

// Quantize BF16 weight matrix W [N, K] (K % 32 == 0) -> qdata [N, (K/32)*12] uint32 + scales [N, K/32] half
__global__ void ink_quantize_nf12(
    const uint16_t* __restrict__ W,
    uint32_t* __restrict__ qdata,
    half* __restrict__ scales,
    int N,
    int K
) {
    const int row = blockIdx.x;
    const int g = blockIdx.y * blockDim.x + threadIdx.x;
    const int ng = K >> 5;
    if (row >= N || g >= ng) return;

    const uint16_t* wr = W + static_cast<size_t>(row) * K + (g << 5);
    float vals[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        vals[i] = __uint_as_float(static_cast<uint32_t>(wr[i]) << 16);
        amax = fmaxf(amax, fabsf(vals[i]));
    }
    // Store full-precision FP16 amax (avoids FP16 subnormal underflow on amax/2047!)
    const half h_amax = __float2half(amax);
    const float q_amax = __half2float(h_amax);
    const float inv_sc = (q_amax > 0.0f) ? (2047.0f / q_amax) : 0.0f;
    scales[static_cast<size_t>(row) * ng + g] = h_amax;

    // Pack 32 x 12-bit signed integers (biased +2048 -> [1..4095], 12 bits unsigned) into 12 uint32s
    // 8 values = 96 bits = 3 uint32s! Repeat 4 times (4 x 3 = 12 uint32s).
    uint32_t* out = qdata + (static_cast<size_t>(row) * ng + g) * 12;
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        uint32_t q[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int v = __float2int_rn(vals[blk * 8 + j] * inv_sc);
            v = max(-2047, min(2047, v));
            q[j] = static_cast<uint32_t>(v + 2048);  // 12-bit unsigned
        }
        // Pack 8 x 12b = 96b into 3 x 32b:
        // w0 = q0[11:0] | (q1[11:0] << 12) | (q2[7:0] << 24)
        // w1 = q2[11:8] | (q3[11:0] << 4)  | (q4[11:0] << 16) | (q5[3:0] << 28)
        // w2 = q5[11:4] | (q6[11:0] << 8)  | (q7[11:0] << 20)
        out[blk * 3 + 0] = q[0] | (q[1] << 12) | ((q[2] & 0xFFu) << 24);
        out[blk * 3 + 1] = (q[2] >> 8) | (q[3] << 4) | (q[4] << 16) | ((q[5] & 0xFu) << 28);
        out[blk * 3 + 2] = (q[5] >> 4) | (q[6] << 8) | (q[7] << 20);
    }
}

// High-bandwidth sm_120a NF12 GEMV (for decode M=1..8):
// 1 warp per output row (4 warps/block = 128 threads/block), coalesced uint32 loads, FMA in fp32!
template <int MAX_M>
__global__ void __launch_bounds__(128) ink_nf12_gemv(
    const uint16_t* __restrict__ X,     // [M, K] BF16
    const uint32_t* __restrict__ qdata, // [N, (K/32)*12]
    const half* __restrict__ scales,    // [N, K/32]
    void* __restrict__ Y,               // [M, N] BF16 or FP32
    int M, int N, int K, int out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int ng = K >> 5;
    const uint32_t* wrow = qdata + static_cast<size_t>(row) * ng * 12;
    const half* srow = scales + static_cast<size_t>(row) * ng;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    // Each lane handles groups g = lane, lane+32, ... -> wait: for coalescing across a warp on 1 row,
    // each lane handles 1 group of 32 elements? Better: 4 lanes per group (each lane unpacks 8 values = 3 uint32s)!
    // 32 lanes / 4 = 8 groups processed per warp iteration -> 96 contiguous uint32s = 384B coalesced!
    const int sub = lane & 3;       // 0..3 -> 8 values (3 uint32s)
    const int g_off = lane >> 2;    // 0..7 -> group index within 8-group stride

    for (int g0 = 0; g0 < ng; g0 += 8) {
        const int g = g0 + g_off;
        if (g < ng) {
            const float sc = __half2float(__ldg(srow + g)) * (1.0f / 2047.0f);
            const float bias = -2048.0f * sc;
            const uint32_t* p = wrow + static_cast<size_t>(g) * 12 + sub * 3;
            const uint32_t w0 = __ldg(p + 0);
            const uint32_t w1 = __ldg(p + 1);
            const uint32_t w2 = __ldg(p + 2);

            float wv[8];
            wv[0] = fmaf(static_cast<float>(w0 & 0xFFFu), sc, bias);
            wv[1] = fmaf(static_cast<float>((w0 >> 12) & 0xFFFu), sc, bias);
            wv[2] = fmaf(static_cast<float>(((w0 >> 24) | ((w1 & 0xFu) << 8)) & 0xFFFu), sc, bias);
            wv[3] = fmaf(static_cast<float>((w1 >> 4) & 0xFFFu), sc, bias);
            wv[4] = fmaf(static_cast<float>((w1 >> 16) & 0xFFFu), sc, bias);
            wv[5] = fmaf(static_cast<float>(((w1 >> 28) | ((w2 & 0xFFu) << 4)) & 0xFFFu), sc, bias);
            wv[6] = fmaf(static_cast<float>((w2 >> 8) & 0xFFFu), sc, bias);
            wv[7] = fmaf(static_cast<float>((w2 >> 20) & 0xFFFu), sc, bias);

            const int k_base = (g << 5) + (sub << 3);
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m >= M) break;
                const uint4 xv = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k_base);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(x2[j]);
                    acc[m] = fmaf(f.x, wv[2 * j], acc[m]);
                    acc[m] = fmaf(f.y, wv[2 * j + 1], acc[m]);
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float s = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) {
            if (out_f32)
                static_cast<float*>(Y)[static_cast<size_t>(m) * N + row] = s;
            else
                static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + row] = __bfloat16_as_ushort(__float2bfloat16_rn(s));
        }
    }
}

// Dequantize NF12 -> BF16 (for prefill GEMM via cublasLt Tensor Cores when M > 8!)
__global__ void ink_dequant_nf12_to_bf16(
    const uint32_t* __restrict__ qdata,
    const half* __restrict__ scales,
    uint16_t* __restrict__ W_bf16,
    int N, int K
) {
    const int row = blockIdx.x;
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;  // each thread unpacks 1 block of 8 elements
    const int total_blks = K >> 3;
    if (row >= N || idx >= total_blks) return;
    const int g = idx >> 2;
    const int sub = idx & 3;
    const int ng = K >> 5;
    const float sc = __half2float(__ldg(scales + static_cast<size_t>(row) * ng + g)) * (1.0f / 2047.0f);
    const uint32_t* p = qdata + (static_cast<size_t>(row) * ng + g) * 12 + sub * 3;
    const uint32_t w0 = __ldg(p + 0);
    const uint32_t w1 = __ldg(p + 1);
    const uint32_t w2 = __ldg(p + 2);

    uint16_t out[8];
    out[0] = __bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(static_cast<int>(w0 & 0xFFFu) - 2048) * sc));
    out[1] = __bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(static_cast<int>((w0 >> 12) & 0xFFFu) - 2048) * sc));
    out[2] = __bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(static_cast<int>(((w0 >> 24) | ((w1 & 0xFu) << 8)) & 0xFFFu) - 2048) * sc));
    out[3] = __bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(static_cast<int>((w1 >> 4) & 0xFFFu) - 2048) * sc));
    out[4] = __bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(static_cast<int>((w1 >> 16) & 0xFFFu) - 2048) * sc));
    out[5] = __bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(static_cast<int>(((w1 >> 28) | ((w2 & 0xFFu) << 4)) & 0xFFFu) - 2048) * sc));
    out[6] = __bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(static_cast<int>((w2 >> 8) & 0xFFFu) - 2048) * sc));
    out[7] = __bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(static_cast<int>((w2 >> 20) & 0xFFFu) - 2048) * sc));
    *reinterpret_cast<uint4*>(W_bf16 + static_cast<size_t>(row) * K + (idx << 3)) = *reinterpret_cast<const uint4*>(out);
}

// ============================================================================
// HILLCLIMB STEP 2: FP8 E4M3 Weight Quantization (for MTP Drafter 2x speedup!)
// Per-row FP32 scale + FP8 E4M3 weight -> 2x lower VRAM (3.19 -> 1.60 GiB) & 2x faster GEMV!
// ============================================================================
__global__ void ink_quantize_fp8_rowwise(
    const uint16_t* __restrict__ W,
    __nv_fp8_e4m3* __restrict__ W_fp8,
    float* __restrict__ row_scales,
    int N, int K
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    __shared__ float smax[32];
    const uint16_t* wr = W + static_cast<size_t>(row) * K;
    float mx = 0.0f;
    for (int c = threadIdx.x; c < K; c += blockDim.x) {
        mx = fmaxf(mx, fabsf(__uint_as_float(static_cast<uint32_t>(wr[c]) << 16)));
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) g = fmaxf(g, smax[w]);
        smax[0] = (g > 0.0f) ? (g / 448.0f) : 1.0f;
        row_scales[row] = smax[0];
    }
    __syncthreads();
    const float inv_sc = 1.0f / smax[0];
    __nv_fp8_e4m3* out = W_fp8 + static_cast<size_t>(row) * K;
    for (int c = threadIdx.x; c < K; c += blockDim.x) {
        float v = __uint_as_float(static_cast<uint32_t>(wr[c]) << 16) * inv_sc;
        out[c] = __nv_fp8_e4m3(v);
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128) ink_fp8_gemv(
    const uint16_t* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W,
    const float* __restrict__ row_scales,
    void* __restrict__ Y,
    int M, int N, int K, int out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const __nv_fp8_e4m3* wrow = W + static_cast<size_t>(row) * K;
    const float sc = row_scales[row];
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    // 16 elements/lane per step -> 512 elements/warp step (128-bit uint4 FP8 load + hardware cvt.rn.f16x2.e4m3x2!)
    for (int k = lane * 16; k < K; k += 512) {
        const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(wrow + k));
        const uint16_t* fp8x2 = reinterpret_cast<const uint16_t*>(&w4);
        float2 w2[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            w2[j] = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(fp8x2[j]), __NV_E4M3)));
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            const uint4 xv0 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k + 8);
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = __bfloat1622float2(x0[j]);
                const float2 f1 = __bfloat1622float2(x1[j]);
                acc[m] = fmaf(f0.x, w2[j].x, acc[m]);
                acc[m] = fmaf(f0.y, w2[j].y, acc[m]);
                acc[m] = fmaf(f1.x, w2[j + 4].x, acc[m]);
                acc[m] = fmaf(f1.y, w2[j + 4].y, acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float s = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) {
            s *= sc;
            if (out_f32)
                static_cast<float*>(Y)[static_cast<size_t>(m) * N + row] = s;
            else
                static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + row] = __bfloat16_as_ushort(__float2bfloat16_rn(s));
        }
    }
}

// 2-warp/block FP8 GEMV for small-N projections (wk/wv N=1024 -> 512 blocks on 188 SMs, wo N=4608 -> 2304 blocks!)
template <int MAX_M>
__global__ void __launch_bounds__(64) ink_fp8_gemv_2w(
    const uint16_t* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W,
    const float* __restrict__ row_scales,
    void* __restrict__ Y,
    int M, int N, int K, int out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 2 + warp;
    if (row >= N) return;

    const __nv_fp8_e4m3* wrow = W + static_cast<size_t>(row) * K;
    const float sc = row_scales[row];
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int k = lane * 16; k < K; k += 512) {
        const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(wrow + k));
        const uint16_t* fp8x2 = reinterpret_cast<const uint16_t*>(&w4);
        float2 w2[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            w2[j] = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(fp8x2[j]), __NV_E4M3)));
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            const uint4 xv0 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k + 8);
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = __bfloat1622float2(x0[j]);
                const float2 f1 = __bfloat1622float2(x1[j]);
                acc[m] = fmaf(f0.x, w2[j].x, acc[m]);
                acc[m] = fmaf(f0.y, w2[j].y, acc[m]);
                acc[m] = fmaf(f1.x, w2[j + 4].x, acc[m]);
                acc[m] = fmaf(f1.y, w2[j + 4].y, acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float s = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) {
            s *= sc;
            if (out_f32)
                static_cast<float*>(Y)[static_cast<size_t>(m) * N + row] = s;
            else
                static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + row] = __bfloat16_as_ushort(__float2bfloat16_rn(s));
        }
    }
}

// Fast vectorized FP8 -> BF16 dequantize for prefill Tensor Core GEMM (M > 8)
__global__ void ink_dequant_fp8_to_bf16(
    const __nv_fp8_e4m3* __restrict__ W_fp8,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ W_bf16,
    int N, int K
) {
    const int row = blockIdx.x;
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;
    const int total_blks = K >> 3;
    if (row >= N || idx >= total_blks) return;
    const float sc = __ldg(row_scales + row);
    const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(W_fp8 + static_cast<size_t>(row) * K + (idx << 3)));
    const uint16_t* fp8x2 = reinterpret_cast<const uint16_t*>(&w2);
    __nv_bfloat162 out2[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(fp8x2[j]), __NV_E4M3)));
        f.x *= sc;
        f.y *= sc;
        out2[j] = __float22bfloat162_rn(f);
    }
    *reinterpret_cast<uint4*>(W_bf16 + static_cast<size_t>(row) * K + (idx << 3)) = *reinterpret_cast<const uint4*>(out2);
}

// In-place FP32 sigmoid for Tensor-Core prefill router GEMM
__global__ void ink_sigmoid_f32(float* __restrict__ x, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 1.0f / (1.0f + expf(-x[i]));
}

// ============================================================================
// HILLCLIMB STEP 2B: Blackwell sm_120a Four-Over-Six NVFP4 (4.5 bpw exact!)
// E2M1 nibbles (8/uint32) + block-16 FP8 E4M3 micro-scales + per-row FP32 global scale.
// Cuts 5L MTP drafter from 3.08 GiB -> 0.87 GiB (+2.21 GiB VRAM handed back to MoE experts!)
// ============================================================================
__device__ __forceinline__ uint32_t ink_e2m1_code(float v) {
    const float a = fabsf(v);
    uint32_t c;
    if (a <= 0.25f) c = 0;
    else if (a < 0.75f) c = 1;
    else if (a <= 1.25f) c = 2;
    else if (a < 1.75f) c = 3;
    else if (a <= 2.5f) c = 4;
    else if (a < 3.5f) c = 5;
    else if (a <= 5.0f) c = 6;
    else c = 7;
    return (v < 0.0f && c != 0) ? (c | 8u) : c;
}

__device__ __forceinline__ float ink_e2m1_mag(uint32_t c) {
    switch (c & 7u) {
        case 0: return 0.0f;
        case 1: return 0.5f;
        case 2: return 1.0f;
        case 3: return 1.5f;
        case 4: return 2.0f;
        case 5: return 3.0f;
        case 6: return 4.0f;
        default: return 6.0f;
    }
}

// Exact branchless E2M1 nibble decode (bits [3:0] -> float, zero LUT bank conflicts, preserves 0.5 subnormal!)
__device__ __forceinline__ float ink_e2m1_nib(uint32_t nib) {
    const uint32_t placed = ((nib & 7u) << 22) | ((nib & 8u) << 28);
    float v;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(v) : "f"(__uint_as_float(placed)), "f"(0x1p126f));
    return v;
}

// Quantize BF16 W [N, K] (K % 16 == 0) -> Four-Over-Six NVFP4:
//   qdata [N, K/8] uint32 + scales [N, K/16] uint8 (E4M3) + row_scales [N] fp32
__global__ void ink_quantize_nvfp4(
    const uint16_t* __restrict__ W,
    uint32_t* __restrict__ qdata,
    uint8_t* __restrict__ scales,
    float* __restrict__ row_scales,
    int N, int K
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    __shared__ float smax[32];
    const uint16_t* wr = W + static_cast<size_t>(row) * K;

    // 1. Find row amax -> per-row global scale maps max block scale right to E4M3 max (448.0)
    float rmx = 0.0f;
    for (int c = threadIdx.x; c < K; c += blockDim.x) {
        rmx = fmaxf(rmx, fabsf(__uint_as_float(static_cast<uint32_t>(wr[c]) << 16)));
    }
    for (int o = 16; o > 0; o >>= 1) rmx = fmaxf(rmx, __shfl_xor_sync(0xffffffffu, rmx, o));
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = rmx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) g = fmaxf(g, smax[w]);
        // row_scale = g / (6.0 * 448.0); inv_global = 1 / row_scale
        const float rsc = (g > 0.0f) ? (g / (6.0f * 448.0f)) : 1.0f;
        smax[0] = rsc;
        row_scales[row] = rsc;
    }
    __syncthreads();

    const float rsc = smax[0];
    const float inv_g = 1.0f / rsc;
    const int nb = K >> 4;  // 16 weights per NVFP4 block
    uint32_t* qrow = qdata + static_cast<size_t>(row) * (K >> 3);
    uint8_t* srow = scales + static_cast<size_t>(row) * nb;

    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        const uint16_t* wb = wr + (b << 4);
        float vals[16];
        float bmax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i] = __uint_as_float(static_cast<uint32_t>(wb[i]) << 16);
            bmax = fmaxf(bmax, fabsf(vals[i]));
        }
        // Four-Over-Six MAE selection between amax/6 and amax/4 block scales!
        const __nv_fp8_storage_t sf6_8 = __nv_cvt_float_to_fp8(inv_g * (bmax * (1.0f / 6.0f)), __NV_SATFINITE, __NV_E4M3);
        const float sf6 = __half2float(__half(__nv_cvt_fp8_to_halfraw(sf6_8, __NV_E4M3)));
        const float mul6 = (sf6 > 0.0f) ? (inv_g / sf6) : 0.0f;

        __nv_fp8_storage_t best_sf8 = sf6_8;
        float best_mul = mul6;
        if (bmax > 0.0f) {
            const __nv_fp8_storage_t sf4_8 = __nv_cvt_float_to_fp8(inv_g * (bmax * (1.0f / 4.0f)), __NV_SATFINITE, __NV_E4M3);
            const float sf4 = __half2float(__half(__nv_cvt_fp8_to_halfraw(sf4_8, __NV_E4M3)));
            if (sf4_8 != sf6_8 && sf4 > 0.0f) {
                const float mul4 = inv_g / sf4;
                const float deq6 = sf6 * rsc;
                const float deq4 = sf4 * rsc;
                float mae6 = 0.0f, mae4 = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float a = fabsf(vals[i]);
                    mae6 += fabsf(a - ink_e2m1_mag(ink_e2m1_code(a * mul6)) * deq6);
                    mae4 += fabsf(a - ink_e2m1_mag(ink_e2m1_code(a * mul4)) * deq4);
                }
                if (mae4 < mae6) {
                    best_sf8 = sf4_8;
                    best_mul = mul4;
                }
            }
        }
        srow[b] = static_cast<uint8_t>(best_sf8);
        uint32_t p0 = 0, p1 = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            p0 |= (ink_e2m1_code(vals[i] * best_mul) << (4 * i));
            p1 |= (ink_e2m1_code(vals[i + 8] * best_mul) << (4 * i));
        }
        qrow[b * 2 + 0] = p0;
        qrow[b * 2 + 1] = p1;
    }
}

// High-bandwidth Blackwell sm_120a NVFP4 GEMV (M=1..8): 1 warp/row, 16 weights/lane -> 512 weights/iter!
template <int MAX_M>
__global__ void __launch_bounds__(128) ink_nvfp4_gemv(
    const uint16_t* __restrict__ X,
    const uint32_t* __restrict__ qdata,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ row_scales,
    void* __restrict__ Y,
    int M, int N, int K, int out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int nb = K >> 4;
    const uint32_t* qrow = qdata + static_cast<size_t>(row) * (K >> 3);
    const uint8_t* srow = scales + static_cast<size_t>(row) * nb;
    const float rsc = row_scales[row];

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        uint2 q2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1))
        asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];\n"
                     : "=r"(q2.x), "=r"(q2.y) : "l"(qrow + (b << 1)));
#else
        q2 = __ldg(reinterpret_cast<const uint2*>(qrow + (b << 1)));
#endif
        const float sf = __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(__ldg(srow + b)), __NV_E4M3)));
        const int k_base = b << 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1))
        if constexpr (MAX_M == 1) {
            const uint4 x0 = *reinterpret_cast<const uint4*>(X + k_base);
            const uint4 x1 = *reinterpret_cast<const uint4*>(X + k_base + 8);
            const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            float loc = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = __bfloat1622float2(h0[j]);
                const float2 f1 = __bfloat1622float2(h1[j]);
                uint32_t w0b, w1b;
                asm("{ .reg .b8 a; cvt.u8.u32 a, %1; cvt.rn.bf16x2.e2m1x2 %0, a; }" : "=r"(w0b) : "r"(q2.x >> (8 * j)));
                asm("{ .reg .b8 a; cvt.u8.u32 a, %1; cvt.rn.bf16x2.e2m1x2 %0, a; }" : "=r"(w1b) : "r"(q2.y >> (8 * j)));
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0b));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1b));
                loc = fmaf(f0.x, w0.x, loc); loc = fmaf(f0.y, w0.y, loc);
                loc = fmaf(f1.x, w1.x, loc); loc = fmaf(f1.y, w1.y, loc);
            }
            acc[0] = fmaf(loc, sf, acc[0]);
        } else {
#endif
        float wv[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wv[i] = ink_e2m1_nib((q2.x >> (4 * i)) & 0xFu) * sf;
            wv[i + 8] = ink_e2m1_nib((q2.y >> (4 * i)) & 0xFu) * sf;
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            const uint4 x0 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k_base);
            const uint4 x1 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k_base + 8);
            const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = __bfloat1622float2(h0[j]);
                const float2 f1 = __bfloat1622float2(h1[j]);
                acc[m] = fmaf(f0.x, wv[2 * j], acc[m]);
                acc[m] = fmaf(f0.y, wv[2 * j + 1], acc[m]);
                acc[m] = fmaf(f1.x, wv[8 + 2 * j], acc[m]);
                acc[m] = fmaf(f1.y, wv[8 + 2 * j + 1], acc[m]);
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 1))
        }
#endif
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float s = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) {
            s *= rsc;
            if (out_f32)
                static_cast<float*>(Y)[static_cast<size_t>(m) * N + row] = s;
            else
                static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + row] = __bfloat16_as_ushort(__float2bfloat16_rn(s));
        }
    }
}

// Weighted reduction of per-slot FP32 expert outputs y [rows * slots, D] -> out [rows, D] (matches tf_exl3_down_combine!)
__global__ void ink_weighted_sum_f32(
    const float* __restrict__ y,
    const float* __restrict__ wts,
    float* __restrict__ out,
    int rows,
    int D,
    int slots
) {
    const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    const int D4 = D >> 2;
    if (r >= rows || d4 >= D4) return;
    const float4* y4 = reinterpret_cast<const float4*>(y);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const size_t base = static_cast<size_t>(r) * slots;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        if (q >= slots) break;
        const float w = wts[base + q];
        const float4 u = y4[(base + q) * D4 + d4];
        acc.x = fmaf(w, u.x, acc.x);
        acc.y = fmaf(w, u.y, acc.y);
        acc.z = fmaf(w, u.z, acc.z);
        acc.w = fmaf(w, u.w, acc.w);
    }
    reinterpret_cast<float4*>(out)[static_cast<size_t>(r) * D4 + d4] = acc;
}

// Fused FP8 GEMV + direct Q/K/V/R/G scatter (eliminates 40 ink_split_qkvrg launches + DRAM roundtrips per MTP decode!)
template <int MAX_M, bool LOCAL_QKV>
__global__ void __launch_bounds__(128) ink_fp8_gemv_split(
    const uint16_t* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ Q,
    uint16_t* __restrict__ K_out,
    uint16_t* __restrict__ V_out,
    uint16_t* __restrict__ R_out,
    uint16_t* __restrict__ G_out,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const __nv_fp8_e4m3* wrow = W + static_cast<size_t>(row) * K;
    const float sc = row_scales[row];
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int k = lane * 16; k < K; k += 512) {
        const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(wrow + k));
        const uint16_t* fp8x2 = reinterpret_cast<const uint16_t*>(&w4);
        float2 w2[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            w2[j] = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(fp8x2[j]), __NV_E4M3)));
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            const uint4 xv0 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k + 8);
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = __bfloat1622float2(x0[j]);
                const float2 f1 = __bfloat1622float2(x1[j]);
                acc[m] = fmaf(f0.x, w2[j].x, acc[m]);
                acc[m] = fmaf(f0.y, w2[j].y, acc[m]);
                acc[m] = fmaf(f1.x, w2[j + 4].x, acc[m]);
                acc[m] = fmaf(f1.y, w2[j + 4].y, acc[m]);
            }
        }
    }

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

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float s = acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) {
            dst_base[static_cast<size_t>(m) * dst_stride + dst_col] =
                __bfloat16_as_ushort(__float2bfloat16_rn(s * sc));
        }
    }
}

// Per-token BF16 -> FP8 E4M3 activation quantization for native Blackwell cublasLt FP8 prefill GEMM!
__global__ void ink_quantize_act_fp8_rowwise(
    const uint16_t* __restrict__ X,
    __nv_fp8_e4m3* __restrict__ X_fp8,
    float* __restrict__ row_scales,
    int M, int K
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float smax[32];
    const uint16_t* xr = X + static_cast<size_t>(row) * K;
    float mx = 0.0f;
    for (int c = threadIdx.x * 8; c < K; c += blockDim.x * 8) {
        const uint4 xv = *reinterpret_cast<const uint4*>(xr + c);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(x2[j]);
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) g = fmaxf(g, smax[w]);
        smax[0] = (g > 0.0f) ? (g / 448.0f) : 1.0f;
        row_scales[row] = smax[0];
    }
    __syncthreads();
    const float inv_sc = 1.0f / smax[0];
    __nv_fp8_e4m3* out = X_fp8 + static_cast<size_t>(row) * K;
    for (int c = threadIdx.x * 8; c < K; c += blockDim.x * 8) {
        const uint4 xv = *reinterpret_cast<const uint4*>(xr + c);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        uint16_t fp8p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(x2[j]);
            f.x *= inv_sc;
            f.y *= inv_sc;
            fp8p[j] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3));
        }
        *reinterpret_cast<uint2*>(out + c) = *reinterpret_cast<const uint2*>(fp8p);
    }
}

// In-place row*col scaling of cublasLt FP8 output Y[M, N] (BF16) by x_scales[M] * w_scales[N]
__global__ void ink_scale_bf16_rc(
    uint16_t* __restrict__ Y,
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    int M, int N
) {
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int r = blockIdx.y;
    if (r >= M || c >= N) return;
    const float xs = __ldg(x_scales + r);
    const float4 ws = __ldg(reinterpret_cast<const float4*>(w_scales + c));
    uint2 yv = *reinterpret_cast<uint2*>(Y + static_cast<size_t>(r) * N + c);
    __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&yv);
    float2 f0 = __bfloat1622float2(y2[0]);
    float2 f1 = __bfloat1622float2(y2[1]);
    f0.x *= xs * ws.x; f0.y *= xs * ws.y;
    f1.x *= xs * ws.z; f1.y *= xs * ws.w;
    y2[0] = __float22bfloat162_rn(f0);
    y2[1] = __float22bfloat162_rn(f1);
    *reinterpret_cast<uint2*>(Y + static_cast<size_t>(r) * N + c) = yv;
}

// Vectorized 4-elem/thread fused scale + split for prefill FP8 w_fused -> Q/K/V/R/G (4x fewer threads, uint2 coalesced!)
__global__ void ink_split_qkvrg_scaled(
    const uint16_t* __restrict__ src,
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    uint16_t* __restrict__ Q, uint16_t* __restrict__ K, uint16_t* __restrict__ V,
    uint16_t* __restrict__ R, uint16_t* __restrict__ G, int rows
) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = c4 << 2;
    const int r = blockIdx.y;
    if (r >= rows || c >= 15104) return;
    const float xs = __ldg(x_scales + r);
    const float4 ws = __ldg(reinterpret_cast<const float4*>(w_scales + c));
    uint2 sv = *reinterpret_cast<const uint2*>(src + static_cast<size_t>(r) * 15104 + c);
    __nv_bfloat162* s2 = reinterpret_cast<__nv_bfloat162*>(&sv);
    float2 f0 = __bfloat1622float2(s2[0]);
    float2 f1 = __bfloat1622float2(s2[1]);
    f0.x *= xs * ws.x; f0.y *= xs * ws.y;
    f1.x *= xs * ws.z; f1.y *= xs * ws.w;
    s2[0] = __float22bfloat162_rn(f0);
    s2[1] = __float22bfloat162_rn(f1);
    if (c < 6144)       *reinterpret_cast<uint2*>(Q + static_cast<size_t>(r) * 6144 + c) = sv;
    else if (c < 7168)  *reinterpret_cast<uint2*>(K + static_cast<size_t>(r) * 1024 + (c - 6144)) = sv;
    else if (c < 8192)  *reinterpret_cast<uint2*>(V + static_cast<size_t>(r) * 1024 + (c - 7168)) = sv;
    else if (c < 8960)  *reinterpret_cast<uint2*>(R + static_cast<size_t>(r) * 768 + (c - 8192)) = sv;
    else                *reinterpret_cast<uint2*>(G + static_cast<size_t>(r) * 6144 + (c - 8960)) = sv;
}

__global__ void ink_split_qrg_scaled(
    const uint16_t* __restrict__ src,
    const float* __restrict__ x_scales,
    const float* __restrict__ w_scales,
    uint16_t* __restrict__ Q, uint16_t* __restrict__ R, uint16_t* __restrict__ G, int rows
) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = c4 << 2;
    const int r = blockIdx.y;
    if (r >= rows || c >= 13056) return;
    const float xs = __ldg(x_scales + r);
    const float4 ws = __ldg(reinterpret_cast<const float4*>(w_scales + c));
    uint2 sv = *reinterpret_cast<const uint2*>(src + static_cast<size_t>(r) * 13056 + c);
    __nv_bfloat162* s2 = reinterpret_cast<__nv_bfloat162*>(&sv);
    float2 f0 = __bfloat1622float2(s2[0]);
    float2 f1 = __bfloat1622float2(s2[1]);
    f0.x *= xs * ws.x; f0.y *= xs * ws.y;
    f1.x *= xs * ws.z; f1.y *= xs * ws.w;
    s2[0] = __float22bfloat162_rn(f0);
    s2[1] = __float22bfloat162_rn(f1);
    if (c < 6144)       *reinterpret_cast<uint2*>(Q + static_cast<size_t>(r) * 6144 + c) = sv;
    else if (c < 6912)  *reinterpret_cast<uint2*>(R + static_cast<size_t>(r) * 768 + (c - 6144)) = sv;
    else                *reinterpret_cast<uint2*>(G + static_cast<size_t>(r) * 6144 + (c - 6912)) = sv;
}

// Broadcast mask_embed into MTP resid rows 1..T-1 in a single launch (replaces 7 cudaMemcpyAsync calls!)
__global__ void ink_broadcast_mask_embed(
    const uint16_t* __restrict__ mask_embed,
    uint16_t* __restrict__ resid,
    int T, int H
) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y + 1;
    const int H8 = H >> 3;
    if (r >= T || c4 >= H8) return;
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(mask_embed) + c4);
    ink_pdl_trigger();
    reinterpret_cast<uint4*>(resid + static_cast<size_t>(r) * H)[c4] = v;
}

// ============================================================================
// HILLCLIMB STEP 5D: Fused High-Bandwidth Kernels (sm_120a)
//   1. ink_mix_fast<NQ>       : Coalesced uint4 2-pass AttnRes + RMSNorm (C=4608, 576t, 5 syncs vs 38!)
//   2. ink_conv_static_fast   : Hoisted uint2 weight static short conv (100% bit-identical to tf_ink2_conv!)
//   3. ink_topk_fast          : 1-warp/row fused sigmoid + top-8 router (0 shared mem, 0 __syncthreads()!)
//   4. ink_quantize_act_fp8_1pass : Single-pass register-cached BF16->FP8 act quant (K=4608/6144!)
//   5. ink_dsp_vocab_fp8_top1 : FP8 folded Markov vocab + fused multi-block argmax (0 tanhf, 0 d_logits!)
//   6. ink_top1_fast          : 2-stage 64-block/row argmax for Step 3 unembed (saturates all 188 SMs!)
//   7. ink_dequant_nvfp4_to_bf16 : Fast NVFP4->BF16 dequant for prefill Tensor Core GEMM (M > 8!)
// ============================================================================

__device__ __forceinline__ float ink_bf(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}
__device__ __forceinline__ float ink_bfr(float f) {
    return ink_bf(__bfloat16_as_ushort(__float2bfloat16_rn(f)));
}
__device__ __forceinline__ float ink_wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ void ink_unpack8_bf16(const uint4 v, float out[8]) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b2[i]);
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}
__device__ __forceinline__ void ink_load8_bf16(const uint16_t* __restrict__ ptr, float out[8]) {
    ink_unpack8_bf16(*reinterpret_cast<const uint4*>(ptr), out);
}
__device__ __forceinline__ void ink_load8_f32(const float* __restrict__ ptr, float out[8]) {
    const float4 v0 = *reinterpret_cast<const float4*>(ptr);
    const float4 v1 = *reinterpret_cast<const float4*>(ptr + 4);
    out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
    out[4] = v1.x; out[5] = v1.y; out[6] = v1.z; out[7] = v1.w;
}
__device__ __forceinline__ void ink_store8_bf16(uint16_t* __restrict__ ptr, const float in[8]) {
    uint4 v;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        b2[i] = __float22bfloat162_rn(make_float2(in[2 * i], in[2 * i + 1]));
    }
    *reinterpret_cast<uint4*>(ptr) = v;
}

// 1a. Fused AttnRes Boundary Commit + Exact FP32 Inverse-RMS Cache (replaces cudaMemcpyAsync at l = 0, 6, 12, ...):
//     Copies d_p [rows, 4608] -> d_blk_dst [rows, 4608] bit-for-bit AND caches d_rrs_dst[row] = rsqrt(mean(d_p^2)+1e-6)
//     using the exact 576-thread uint4 reduction tree as ink_mix_fast (100% bit-exact, ~0.25 MiB VRAM at chunk=8192!).
__global__ void __launch_bounds__(576) ink_commit_block_rrs(
    const uint16_t* __restrict__ d_p,
    uint16_t* __restrict__ d_blk_dst,
    float* __restrict__ d_rrs_dst,
    int rows
) {
    constexpr int kWarps = 18;
    __shared__ float sh[kWarps];
    const size_t row = blockIdx.x;
    if (row >= static_cast<size_t>(rows)) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c0 = tid << 3;

    const uint4 v = *reinterpret_cast<const uint4*>(d_p + row * 4608 + c0);
    *reinterpret_cast<uint4*>(d_blk_dst + row * 4608 + c0) = v;
    float x[8];
    ink_unpack8_bf16(v, x);
    float sq = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) sq = fmaf(x[e], x[e], sq);
    sq = ink_wsum(sq);
    if (lane == 0) sh[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < kWarps) ? sh[lane] : 0.0f;
        val = ink_wsum(val);
        if (lane == 0) d_rrs_dst[row] = rsqrtf(val * (1.0f / 4608.0f) + 1e-6f);
    }
}

// Optional zero-extra-VRAM BF16 pre-normalized block commit: V_b = bf16(d_p * rsqrt(mean(d_p^2) + 1e-6)).
__global__ void __launch_bounds__(576) ink_commit_block_prenorm(
    const uint16_t* __restrict__ d_p,
    uint16_t* __restrict__ d_blk_dst,
    int rows
) {
    constexpr int kWarps = 18;
    __shared__ float sh[kWarps];
    __shared__ float s_rrs;
    const size_t row = blockIdx.x;
    if (row >= static_cast<size_t>(rows)) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c0 = tid << 3;

    float x[8];
    ink_load8_bf16(d_p + row * 4608 + c0, x);
    float sq = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) sq = fmaf(x[e], x[e], sq);
    sq = ink_wsum(sq);
    if (lane == 0) sh[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < kWarps) ? sh[lane] : 0.0f;
        val = ink_wsum(val);
        if (lane == 0) s_rrs = rsqrtf(val * (1.0f / 4608.0f) + 1e-6f);
    }
    __syncthreads();
    const float rrs = s_rrs;
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= rrs;
    ink_store8_bf16(d_blk_dst + row * 4608 + c0, x);
}

// 1b. Original 2-pass reference AttnRes + RMSNorm (kept for exact parity & before-vs-after microbenchmarking)
template <int NQ>
__global__ void __launch_bounds__(576) ink_mix_fast_2pass_ref(const __grid_constant__ InkMixArgs a) {
    constexpr int kWarps = 18;  // 576 / 32
    __shared__ float sh[36 * kWarps];
    __shared__ float s_red[36];
    __shared__ float w_eff[NQ][9];
    __shared__ float s_r[NQ];

    const size_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c0 = tid << 3;
    const int n = a.n_blocks + 1;

    auto load_src = [&](int j, float dst[8]) {
        if (j < a.n_blocks) {
            ink_load8_bf16(a.blocks[j] + row * 4608 + c0, dst);
        } else if (a.partial_bf16) {
            ink_load8_bf16(static_cast<const uint16_t*>(a.partial) + row * 4608 + c0, dst);
        } else {
            ink_load8_f32(static_cast<const float*>(a.partial) + row * 4608 + c0, dst);
        }
    };

    if (!a.query) {
        float x[8];
        load_src(a.n_blocks, x);
        float sq = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) sq = fmaf(x[e], x[e], sq);
        sq = ink_wsum(sq);
        if (lane == 0) sh[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < kWarps) ? sh[lane] : 0.0f;
            v = ink_wsum(v);
            if (lane == 0) s_r[0] = rsqrtf(v * (1.0f / 4608.0f) + a.eps);
        }
        __syncthreads();
        const float r0 = s_r[0];
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float nw[8], out[8];
            ink_load8_bf16(a.norm[q] + c0, nw);
#pragma unroll
            for (int e = 0; e < 8; ++e) out[e] = nw[e] * (x[e] * r0);
            ink_store8_bf16(a.out + (static_cast<size_t>(q) * a.rows + row) * 4608 + c0, out);
        }
        return;
    }

    float q_reg[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        ink_load8_f32(a.query + static_cast<size_t>(q) * 4608 + c0, q_reg[q]);
    }
    float ss[9];
    float dots[NQ][9];
    for (int j = 0; j < n; ++j) {
        float x[8];
        load_src(j, x);
        float s0 = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) s0 = fmaf(x[e], x[e], s0);
        ss[j] = s0;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float d0 = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) d0 = fmaf(q_reg[q][e], x[e], d0);
            dots[q][j] = d0;
        }
    }
    for (int j = 0; j < n; ++j) {
        float v = ink_wsum(ss[j]);
        if (lane == 0) sh[j * kWarps + warp] = v;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float dv = ink_wsum(dots[q][j]);
            if (lane == 0) sh[(n + q * n + j) * kWarps + warp] = dv;
        }
    }
    __syncthreads();
    const int total_items = n * (1 + NQ);
    for (int item = warp; item < total_items; item += kWarps) {
        float v = (lane < kWarps) ? sh[item * kWarps + lane] : 0.0f;
        v = ink_wsum(v);
        if (lane == 0) s_red[item] = v;
    }
    __syncthreads();
    if (tid < NQ) {
        const float inv_sqrt_c = rsqrtf(4608.0f);
        float rrs[9], lg[9];
        float m = -INFINITY;
        for (int j = 0; j < n; ++j) {
            rrs[j] = rsqrtf(s_red[j] * (1.0f / 4608.0f) + 1e-6f);
            lg[j] = s_red[n + tid * n + j] * rrs[j] * inv_sqrt_c;
            m = fmaxf(m, lg[j]);
        }
        float t = 0.0f;
        for (int j = 0; j < n; ++j) {
            lg[j] = expf(lg[j] - m);
            t += lg[j];
        }
        const float inv_t = 1.0f / t;
        for (int j = 0; j < n; ++j) {
            w_eff[tid][j] = (lg[j] * inv_t) * rrs[j];
        }
    }
    __syncthreads();

    float h[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
#pragma unroll
        for (int e = 0; e < 8; ++e) h[q][e] = 0.0f;
    }
    for (int j = 0; j < n; ++j) {
        float x[8];
        load_src(j, x);
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float w = w_eff[q][j];
#pragma unroll
            for (int e = 0; e < 8; ++e) h[q][e] = fmaf(w, x[e], h[q][e]);
        }
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float sq = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) sq = fmaf(h[q][e], h[q][e], sq);
        sq = ink_wsum(sq);
        if (lane == 0) sh[q * kWarps + warp] = sq;
    }
    __syncthreads();
    if (warp < NQ) {
        float v = (lane < kWarps) ? sh[warp * kWarps + lane] : 0.0f;
        v = ink_wsum(v);
        if (lane == 0) s_r[warp] = rsqrtf(v * (1.0f / 4608.0f) + a.eps);
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float nw[8];
        ink_load8_bf16(a.norm[q] + c0, nw);
        const float rq = s_r[q];
#pragma unroll
        for (int e = 0; e < 8; ++e) h[q][e] = nw[e] * (h[q][e] * rq);
        ink_store8_bf16(a.out + (static_cast<size_t>(q) * a.rows + row) * 4608 + c0, h[q]);
    }
}

// 1c. High-Occupancy (2 CTAs/SM, 0-spill, 0-stack!) Block-Cached Pre-Normalized AttnRes + RMSNorm:
//     - Keeps live `partial` px[8] in registers (eliminates Pass-2 FP32 partial re-read = 2x bigger than BF16 blocks!)
//     - Skips ALL n_blocks redundant sum_sq + warp/block reductions + rsqrtf when BLOCKS_PRENORMED=true!
//     - Uses <= 56 regs/thread -> 2 CTAs/SM (1152 threads/SM) across ALL n_blocks = 1..8 and NQ = 1, 3!
//     - EMIT_MXFP8_Q0=true: fuses exact MXFP8 quant of q==0 directly from registers (kills ink_quantize_mxfp8_2d_v2!)
__host__ __device__ __forceinline__ size_t ink_sf_idx_early(int r, int sc, int num_c_tiles) {
    const int tr = r >> 7, tc = sc >> 2;
    const int rr = r & 127;
    const int r32 = rr & 31, sub4 = rr >> 5, c4 = sc & 3;
    return (static_cast<size_t>(tr) * num_c_tiles + tc) * 512 + r32 * 16 + sub4 * 4 + c4;
}

__device__ __forceinline__ void ink_store8_bf16_and_mxfp8_4608(
    uint16_t* dst_bf16, __nv_fp8_e4m3* dst_fp8, uint8_t* dst_sf,
    size_t row, int tid, const float (&v)[8]
) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6], v[7]);
    uint4 pack;
    pack.x = *reinterpret_cast<const uint32_t*>(&b0);
    pack.y = *reinterpret_cast<const uint32_t*>(&b1);
    pack.z = *reinterpret_cast<const uint32_t*>(&b2);
    pack.w = *reinterpret_cast<const uint32_t*>(&b3);
    *reinterpret_cast<uint4*>(dst_bf16) = pack;

    float2 f0 = __bfloat1622float2(b0);
    float2 f1 = __bfloat1622float2(b1);
    float2 f2 = __bfloat1622float2(b2);
    float2 f3 = __bfloat1622float2(b3);
    float mx = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                     fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    uint32_t e = 127u;
    if (mx > 0.0f) {
        const uint32_t u = __float_as_uint(mx * (1.0f / 448.0f));
        const int ex = static_cast<int>((u + 0x7FFFFFu) >> 23);
        e = static_cast<uint32_t>(max(1, min(254, ex)));
    }
    const float inv_sc = __uint_as_float((254u - e) << 23);
    if ((tid & 3) == 0) dst_sf[ink_sf_idx_early(static_cast<int>(row), tid >> 2, 36)] = static_cast<uint8_t>(e);
    f0.x *= inv_sc; f0.y *= inv_sc;
    f1.x *= inv_sc; f1.y *= inv_sc;
    f2.x *= inv_sc; f2.y *= inv_sc;
    f3.x *= inv_sc; f3.y *= inv_sc;
    const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3));
    const uint16_t p2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E4M3));
    const uint16_t p3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f3, __NV_SATFINITE, __NV_E4M3));
    const uint32_t lo = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    const uint32_t hi = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
    *reinterpret_cast<uint2*>(dst_fp8 + row * 4608 + (tid << 3)) = make_uint2(lo, hi);
}

template <int NQ, bool BLOCKS_PRENORMED = true, bool EMIT_MXFP8_Q0 = false>
__global__ void __launch_bounds__(576, 2) ink_mix_fast_hiocc(
    const __grid_constant__ InkMixArgs a,
    const float* __restrict__ block_rrs = nullptr,
    int rrs_stride = 0,
    __nv_fp8_e4m3* __restrict__ dst_fp8 = nullptr,
    uint8_t* __restrict__ dst_sf = nullptr
) {
    constexpr int kWarps = 18;
    constexpr int kRedItems = BLOCKS_PRENORMED ? (1 + 9 * NQ) : (9 * (1 + NQ));
    constexpr int kShItems = (kRedItems > NQ) ? kRedItems : NQ;
    __shared__ float sh[kShItems * kWarps];
    __shared__ float s_red[kRedItems];
    __shared__ float w_eff[NQ][9];
    __shared__ float s_r[NQ];

    const size_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if constexpr (EMIT_MXFP8_Q0) {
        if (row >= static_cast<size_t>(a.rows)) {
            if ((tid & 3) == 0) dst_sf[ink_sf_idx_early(static_cast<int>(row), tid >> 2, 36)] = 127u;
            return;
        }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c0 = tid << 3;
    const int n = a.n_blocks + 1;

    if (!a.query) {
        float x[8];
        if (a.partial_bf16) ink_load8_bf16(static_cast<const uint16_t*>(a.partial) + row * 4608 + c0, x);
        else                ink_load8_f32(static_cast<const float*>(a.partial) + row * 4608 + c0, x);
        float sq = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) sq = fmaf(x[e], x[e], sq);
        sq = ink_wsum(sq);
        if (lane == 0) sh[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < kWarps) ? sh[lane] : 0.0f;
            v = ink_wsum(v);
            if (lane == 0) s_r[0] = rsqrtf(v * (1.0f / 4608.0f) + a.eps);
        }
        __syncthreads();
        const float r0 = s_r[0];
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float nw[8], out[8];
            ink_load8_bf16(a.norm[q] + c0, nw);
#pragma unroll
            for (int e = 0; e < 8; ++e) out[e] = nw[e] * (x[e] * r0);
            uint16_t* dst_b = a.out + (static_cast<size_t>(q) * a.rows + row) * 4608 + c0;
            if constexpr (EMIT_MXFP8_Q0) {
                if (q == 0) ink_store8_bf16_and_mxfp8_4608(dst_b, dst_fp8, dst_sf, row, tid, out);
                else        ink_store8_bf16(dst_b, out);
            } else {
                ink_store8_bf16(dst_b, out);
            }
        }
        return;
    }

    float q_reg[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        ink_load8_f32(a.query + static_cast<size_t>(q) * 4608 + c0, q_reg[q]);
    }
    const int base_dot = BLOCKS_PRENORMED ? 1 : n;
    for (int j = 0; j < a.n_blocks; ++j) {
        float x[8];
        ink_load8_bf16(a.blocks[j] + row * 4608 + c0, x);
        if constexpr (!BLOCKS_PRENORMED) {
            float s0 = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) s0 = fmaf(x[e], x[e], s0);
            s0 = ink_wsum(s0);
            if (lane == 0) sh[j * kWarps + warp] = s0;
        }
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float d0 = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) d0 = fmaf(q_reg[q][e], x[e], d0);
            d0 = ink_wsum(d0);
            if (lane == 0) sh[(base_dot + q * n + j) * kWarps + warp] = d0;
        }
    }
    // Keep live partial in registers across Pass 1 -> Pass 2 (eliminates FP32 partial re-read!)
    float px[8];
    if (a.partial_bf16) ink_load8_bf16(static_cast<const uint16_t*>(a.partial) + row * 4608 + c0, px);
    else                ink_load8_f32(static_cast<const float*>(a.partial) + row * 4608 + c0, px);
    {
        float sp = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) sp = fmaf(px[e], px[e], sp);
        sp = ink_wsum(sp);
        if (lane == 0) sh[(BLOCKS_PRENORMED ? 0 : a.n_blocks) * kWarps + warp] = sp;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float d0 = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) d0 = fmaf(q_reg[q][e], px[e], d0);
            d0 = ink_wsum(d0);
            if (lane == 0) sh[(base_dot + q * n + a.n_blocks) * kWarps + warp] = d0;
        }
    }
    __syncthreads();
    const int total_items = BLOCKS_PRENORMED ? (1 + n * NQ) : (n * (1 + NQ));
    for (int item = warp; item < total_items; item += kWarps) {
        float v = (lane < kWarps) ? sh[item * kWarps + lane] : 0.0f;
        v = ink_wsum(v);
        if (lane == 0) s_red[item] = v;
    }
    __syncthreads();
    // Compute softmax weights in registers using 0 stack bytes (reusing sh[0..2*9*NQ) as scratch if needed, or scalar pass)!
    if (tid < NQ) {
        const float inv_sqrt_c = rsqrtf(4608.0f);
        const float rrs_p = rsqrtf(s_red[BLOCKS_PRENORMED ? 0 : a.n_blocks] * (1.0f / 4608.0f) + 1e-6f);
        float m = -INFINITY;
        for (int j = 0; j < n; ++j) {
            float rj;
            if constexpr (BLOCKS_PRENORMED) {
                rj = (j < a.n_blocks)
                    ? (block_rrs ? block_rrs[static_cast<size_t>(j) * rrs_stride + row] : 1.0f)
                    : rrs_p;
            } else {
                rj = (j < a.n_blocks) ? rsqrtf(s_red[j] * (1.0f / 4608.0f) + 1e-6f) : rrs_p;
            }
            const float lj = s_red[base_dot + tid * n + j] * rj * inv_sqrt_c;
            w_eff[tid][j] = lj;
            m = fmaxf(m, lj);
        }
        float t = 0.0f;
        for (int j = 0; j < n; ++j) {
            const float ej = expf(w_eff[tid][j] - m);
            w_eff[tid][j] = ej;
            t += ej;
        }
        const float inv_t = 1.0f / t;
        for (int j = 0; j < n; ++j) {
            float rj;
            if constexpr (BLOCKS_PRENORMED) {
                rj = (j < a.n_blocks)
                    ? (block_rrs ? block_rrs[static_cast<size_t>(j) * rrs_stride + row] : 1.0f)
                    : rrs_p;
            } else {
                rj = (j < a.n_blocks) ? rsqrtf(s_red[j] * (1.0f / 4608.0f) + 1e-6f) : rrs_p;
            }
            w_eff[tid][j] = (w_eff[tid][j] * inv_t) * rj;
        }
    }
    __syncthreads();

    // Pass 2: Accumulate committed blocks (L2-hot!) + register-cached partial (ZERO partial re-read!) -> RMSNorm -> store!
    float h[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
#pragma unroll
        for (int e = 0; e < 8; ++e) h[q][e] = 0.0f;
    }
    for (int j = 0; j < a.n_blocks; ++j) {
        float x[8];
        ink_load8_bf16(a.blocks[j] + row * 4608 + c0, x);
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float w = w_eff[q][j];
#pragma unroll
            for (int e = 0; e < 8; ++e) h[q][e] = fmaf(w, x[e], h[q][e]);
        }
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const float w = w_eff[q][a.n_blocks];
#pragma unroll
        for (int e = 0; e < 8; ++e) h[q][e] = fmaf(w, px[e], h[q][e]);
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float sq = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) sq = fmaf(h[q][e], h[q][e], sq);
        sq = ink_wsum(sq);
        if (lane == 0) sh[q * kWarps + warp] = sq;
    }
    __syncthreads();
    if (warp < NQ) {
        float v = (lane < kWarps) ? sh[warp * kWarps + lane] : 0.0f;
        v = ink_wsum(v);
        if (lane == 0) s_r[warp] = rsqrtf(v * (1.0f / 4608.0f) + a.eps);
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float nw[8];
        ink_load8_bf16(a.norm[q] + c0, nw);
        const float rq = s_r[q];
#pragma unroll
        for (int e = 0; e < 8; ++e) h[q][e] = nw[e] * (h[q][e] * rq);
        uint16_t* dst_b = a.out + (static_cast<size_t>(q) * a.rows + row) * 4608 + c0;
        if constexpr (EMIT_MXFP8_Q0) {
            if (q == 0) ink_store8_bf16_and_mxfp8_4608(dst_b, dst_fp8, dst_sf, row, tid, h[q]);
            else        ink_store8_bf16(dst_b, h[q]);
        } else {
            ink_store8_bf16(dst_b, h[q]);
        }
    }
}

// 1. Single-Pass Register-Cached Fused AttnRes + RMSNorm with Block-Cached Pre-Normalization!
//    - Keeps packed uint4 bx[MAX_B] + float px[8] in registers across Pass 1 -> Pass 2 (ZERO Pass-2 HBM re-reads!)
//    - MAX_B=4 fits in 56 regs (2 CTAs/SM = 1152t/SM!); MAX_B=8 is optimal for rows <= 512 (decode & short prefill)!
template <int NQ, bool BLOCKS_PRENORMED = false, int MAX_B = 8, bool EMIT_MXFP8_Q0 = false>
__global__ void __launch_bounds__(576) ink_mix_fast(
    const __grid_constant__ InkMixArgs a,
    const float* __restrict__ block_rrs = nullptr,
    int rrs_stride = 0,
    __nv_fp8_e4m3* __restrict__ dst_fp8 = nullptr,
    uint8_t* __restrict__ dst_sf = nullptr
) {
    constexpr int kWarps = 18;  // 576 / 32
    constexpr int kRedItems = BLOCKS_PRENORMED ? (1 + (MAX_B + 1) * NQ) : ((MAX_B + 1) * (1 + NQ));
    constexpr int kShItems = (kRedItems > NQ) ? kRedItems : NQ;
    __shared__ float sh[kShItems * kWarps];
    __shared__ float s_red[kRedItems];
    __shared__ float w_eff[NQ][MAX_B + 1];
    __shared__ float s_r[NQ];

    const size_t row = blockIdx.x;
    const int tid = threadIdx.x;
    if constexpr (EMIT_MXFP8_Q0) {
        if (row >= static_cast<size_t>(a.rows)) {
            if ((tid & 3) == 0) dst_sf[ink_sf_idx_early(static_cast<int>(row), tid >> 2, 36)] = 127u;
            return;
        }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c0 = tid << 3;
    const int n = a.n_blocks + 1;

    if (!a.query) {
        // Layer 0 (no AttnRes mix): 1 single coalesced pass!
        ink_pdl_wait();
        float x[8];
        if (a.partial_bf16) {
            ink_load8_bf16(static_cast<const uint16_t*>(a.partial) + row * 4608 + c0, x);
        } else {
            ink_load8_f32(static_cast<const float*>(a.partial) + row * 4608 + c0, x);
        }
        float sq = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) sq = fmaf(x[e], x[e], sq);
        sq = ink_wsum(sq);
        if (lane == 0) sh[warp] = sq;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < kWarps) ? sh[lane] : 0.0f;
            v = ink_wsum(v);
            if (lane == 0) s_r[0] = rsqrtf(v * (1.0f / 4608.0f) + a.eps);
        }
        __syncthreads();
        ink_pdl_trigger();
        const float r0 = s_r[0];
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float nw[8], out[8];
            ink_load8_bf16(a.norm[q] + c0, nw);
#pragma unroll
            for (int e = 0; e < 8; ++e) out[e] = nw[e] * (x[e] * r0);
            uint16_t* dst_b = a.out + (static_cast<size_t>(q) * a.rows + row) * 4608 + c0;
            if constexpr (EMIT_MXFP8_Q0) {
                if (q == 0) ink_store8_bf16_and_mxfp8_4608(dst_b, dst_fp8, dst_sf, row, tid, out);
                else        ink_store8_bf16(dst_b, out);
            } else {
                ink_store8_bf16(dst_b, out);
            }
        }
        return;
    }

    // Pass 1 (ONLY HBM pass!): load packed uint4 blocks + partial ONCE into registers, immediately warp-reduce into sh!
    float q_reg[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        ink_load8_f32(a.query + static_cast<size_t>(q) * 4608 + c0, q_reg[q]);
    }
    const int base_dot = BLOCKS_PRENORMED ? 1 : n;
    uint4 bx[MAX_B];
#pragma unroll
    for (int j = 0; j < MAX_B; ++j) {
        if (j < a.n_blocks) {
            const uint4 v = *reinterpret_cast<const uint4*>(a.blocks[j] + row * 4608 + c0);
            bx[j] = v;
            float x[8];
            ink_unpack8_bf16(v, x);
            if constexpr (!BLOCKS_PRENORMED) {
                float s0 = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) s0 = fmaf(x[e], x[e], s0);
                s0 = ink_wsum(s0);
                if (lane == 0) sh[j * kWarps + warp] = s0;
            }
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                float d0 = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) d0 = fmaf(q_reg[q][e], x[e], d0);
                d0 = ink_wsum(d0);
                if (lane == 0) sh[(base_dot + q * n + j) * kWarps + warp] = d0;
            }
        }
    }
    ink_pdl_wait();
    float px[8];
    if (a.partial_bf16) {
        ink_load8_bf16(static_cast<const uint16_t*>(a.partial) + row * 4608 + c0, px);
    } else {
        ink_load8_f32(static_cast<const float*>(a.partial) + row * 4608 + c0, px);
    }
    {
        float sp = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) sp = fmaf(px[e], px[e], sp);
        sp = ink_wsum(sp);
        if (lane == 0) sh[(BLOCKS_PRENORMED ? 0 : a.n_blocks) * kWarps + warp] = sp;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            float d0 = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) d0 = fmaf(q_reg[q][e], px[e], d0);
            d0 = ink_wsum(d0);
            if (lane == 0) sh[(base_dot + q * n + a.n_blocks) * kWarps + warp] = d0;
        }
    }
    __syncthreads();
    const int total_items = BLOCKS_PRENORMED ? (1 + n * NQ) : (n * (1 + NQ));
    for (int item = warp; item < total_items; item += kWarps) {
        float v = (lane < kWarps) ? sh[item * kWarps + lane] : 0.0f;
        v = ink_wsum(v);
        if (lane == 0) s_red[item] = v;
    }
    __syncthreads();
    if (tid < NQ) {
        const float inv_sqrt_c = rsqrtf(4608.0f);
        const float rrs_p = rsqrtf(s_red[BLOCKS_PRENORMED ? 0 : a.n_blocks] * (1.0f / 4608.0f) + 1e-6f);
        float m = -INFINITY;
        for (int j = 0; j < n; ++j) {
            float rj;
            if constexpr (BLOCKS_PRENORMED) {
                rj = (j < a.n_blocks)
                    ? (block_rrs ? block_rrs[static_cast<size_t>(j) * rrs_stride + row] : 1.0f)
                    : rrs_p;
            } else {
                rj = (j < a.n_blocks) ? rsqrtf(s_red[j] * (1.0f / 4608.0f) + 1e-6f) : rrs_p;
            }
            const float lj = s_red[base_dot + tid * n + j] * rj * inv_sqrt_c;
            w_eff[tid][j] = lj;
            m = fmaxf(m, lj);
        }
        float t = 0.0f;
        for (int j = 0; j < n; ++j) {
            const float ej = expf(w_eff[tid][j] - m);
            w_eff[tid][j] = ej;
            t += ej;
        }
        const float inv_t = 1.0f / t;
        for (int j = 0; j < n; ++j) {
            float rj;
            if constexpr (BLOCKS_PRENORMED) {
                rj = (j < a.n_blocks)
                    ? (block_rrs ? block_rrs[static_cast<size_t>(j) * rrs_stride + row] : 1.0f)
                    : rrs_p;
            } else {
                rj = (j < a.n_blocks) ? rsqrtf(s_red[j] * (1.0f / 4608.0f) + 1e-6f) : rrs_p;
            }
            w_eff[tid][j] = (w_eff[tid][j] * inv_t) * rj;
        }
    }
    __syncthreads();

    ink_pdl_trigger();
    // Pass 2: ZERO global loads! Mix straight from register-cached bx[0..MAX_B-1] + px[8] -> RMSNorm -> store!
    float h[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
#pragma unroll
        for (int e = 0; e < 8; ++e) h[q][e] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < MAX_B; ++j) {
        if (j < a.n_blocks) {
            float x[8];
            ink_unpack8_bf16(bx[j], x);
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float w = w_eff[q][j];
#pragma unroll
                for (int e = 0; e < 8; ++e) h[q][e] = fmaf(w, x[e], h[q][e]);
            }
        }
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const float w = w_eff[q][a.n_blocks];
#pragma unroll
        for (int e = 0; e < 8; ++e) h[q][e] = fmaf(w, px[e], h[q][e]);
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float sq = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) sq = fmaf(h[q][e], h[q][e], sq);
        sq = ink_wsum(sq);
        if (lane == 0) sh[q * kWarps + warp] = sq;
    }
    __syncthreads();
    if (warp < NQ) {
        float v = (lane < kWarps) ? sh[warp * kWarps + lane] : 0.0f;
        v = ink_wsum(v);
        if (lane == 0) s_r[warp] = rsqrtf(v * (1.0f / 4608.0f) + a.eps);
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float nw[8];
        ink_load8_bf16(a.norm[q] + c0, nw);
        const float rq = s_r[q];
#pragma unroll
        for (int e = 0; e < 8; ++e) h[q][e] = nw[e] * (h[q][e] * rq);
        uint16_t* dst_b = a.out + (static_cast<size_t>(q) * a.rows + row) * 4608 + c0;
        if constexpr (EMIT_MXFP8_Q0) {
            if (q == 0) ink_store8_bf16_and_mxfp8_4608(dst_b, dst_fp8, dst_sf, row, tid, h[q]);
            else        ink_store8_bf16(dst_b, h[q]);
        } else {
            ink_store8_bf16(dst_b, h[q]);
        }
    }
}

// 2. Hoisted-Weight Static Short Causal Conv (100% bit-identical to tf_ink2_conv for static parts=1, segs=null!)
//    Optional HAS_SH_ADD=true fuses shared_experts BF16 add directly on the fly (eliminates ink_add_bf16_to_f32!)
template <bool X_BF16, int MODE, bool HAS_SH_ADD = false>
__global__ void __launch_bounds__(256) ink_conv_static_fast(
    const void* __restrict__ x_ptr,
    float* __restrict__ state,
    const uint16_t* __restrict__ w_ptr,
    const uint16_t* __restrict__ base,
    float* __restrict__ resid,
    uint16_t* __restrict__ out,
    float* __restrict__ hist,
    int round_in, int C, int rows,
    const uint16_t* __restrict__ sh_add = nullptr
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r0 = blockIdx.z * 32;
    if (c >= C || r0 >= rows) return;

    // Hoist all 4 BF16 tap weights ONCE into registers via 1 coalesced uint2 load!
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w_ptr + static_cast<size_t>(c) * 4));
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 wf0 = __bfloat1622float2(w2[0]);
    const float2 wf1 = __bfloat1622float2(w2[1]);
    const float w0 = wf0.x, w1 = wf0.y, w2f = wf1.x, w3 = wf1.y;

    auto read_x = [&](int t) -> float {
        const size_t at = static_cast<size_t>(t) * C + c;
        if constexpr (X_BF16) {
            return ink_bf(static_cast<const uint16_t*>(x_ptr)[at]);
        } else {
            float xv = static_cast<const float*>(x_ptr)[at];
            if constexpr (HAS_SH_ADD) {
                xv += ink_bf(sh_add[at]);
            }
            return round_in ? ink_bfr(xv) : xv;
        }
    };

    const int t1 = min(rows, r0 + 32);
    if (r0 != 0) ink_pdl_wait();
    float h0 = (r0 == 0) ? state[c] : read_x(r0 - 3);
    float h1 = (r0 == 0) ? state[C + c] : read_x(r0 - 2);
    float h2 = (r0 == 0) ? state[2 * C + c] : read_x(r0 - 1);
    if (r0 == 0) ink_pdl_wait();

    for (int t = r0; t < t1; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        const float x = read_x(t);
        if (hist) hist[at] = x;
        float y = w0 * h0 + w1 * h1;
        y += w2f * h2;
        y += w3 * x;
        y = (y + x) / 2.2360679774997896f;
        if constexpr (MODE == 0) {
            out[at] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
        } else if constexpr (MODE == 1) {
            resid[at] = (base ? ink_bf(base[at]) : 0.0f) + ink_bfr(y);
        } else {
            out[at] = __bfloat16_as_ushort(__float2bfloat16_rn(resid[at] + ink_bfr(y)));
        }
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    if (r0 != 0) return;
    ink_pdl_trigger();
    if (t1 == rows) {
        state[c] = h0;
        state[C + c] = h1;
        state[2 * C + c] = h2;
    } else {
        state[c] = read_x(rows - 3);
        state[C + c] = read_x(rows - 2);
        state[2 * C + c] = read_x(rows - 1);
    }
}

// 2a. Fused Local K + V Static Short Causal Conv (1 launch of 8 CTAs instead of 2 launches of 4 CTAs; 100% bit-exact!)
__global__ void __launch_bounds__(256) ink_conv_static_kv_fast(
    const uint16_t* __restrict__ k_in, float* __restrict__ k_state, const uint16_t* __restrict__ k_w,
    uint16_t* __restrict__ k_out, float* __restrict__ k_hist,
    const uint16_t* __restrict__ v_in, float* __restrict__ v_state, const uint16_t* __restrict__ v_w,
    uint16_t* __restrict__ v_out, float* __restrict__ v_hist,
    int C, int rows
) {
    const int is_v = static_cast<int>(blockIdx.y);
    const uint16_t* x_ptr = is_v ? v_in : k_in;
    float* state          = is_v ? v_state : k_state;
    const uint16_t* w_ptr = is_v ? v_w : k_w;
    uint16_t* out         = is_v ? v_out : k_out;
    float* hist           = is_v ? v_hist : k_hist;

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r0 = blockIdx.z * 32;
    if (c >= C || r0 >= rows) return;

    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w_ptr + static_cast<size_t>(c) * 4));
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 wf0 = __bfloat1622float2(w2[0]);
    const float2 wf1 = __bfloat1622float2(w2[1]);
    const float w0 = wf0.x, w1 = wf0.y, w2f = wf1.x, w3 = wf1.y;

    auto read_x = [&](int t) -> float {
        return ink_bf(x_ptr[static_cast<size_t>(t) * C + c]);
    };

    const int t1 = min(rows, r0 + 32);
    if (r0 != 0) ink_pdl_wait();
    float h0 = (r0 == 0) ? state[c] : read_x(r0 - 3);
    float h1 = (r0 == 0) ? state[C + c] : read_x(r0 - 2);
    float h2 = (r0 == 0) ? state[2 * C + c] : read_x(r0 - 1);
    if (r0 == 0) ink_pdl_wait();

    for (int t = r0; t < t1; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        const float x = read_x(t);
        if (hist) hist[at] = x;
        float y = w0 * h0 + w1 * h1;
        y += w2f * h2;
        y += w3 * x;
        y = (y + x) / 2.2360679774997896f;
        out[at] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    if (r0 != 0) return;
    if (t1 == rows) {
        state[c] = h0;
        state[C + c] = h1;
        state[2 * C + c] = h2;
    } else {
        state[c] = read_x(rows - 3);
        state[C + c] = read_x(rows - 2);
        state[2 * C + c] = read_x(rows - 1);
    }
}

// 2b. Multi-Slot Hoisted-Weight Static Short Causal Conv (Option A+: independent per-slot [slot, 3, C] states, bit-identical to ink_conv_static_fast!)
//     Grid: ((C + 255) / 256, n_segs, (max_seg_rows + 31) / 32), Block: 256
template <bool X_BF16, int MODE>
__global__ void __launch_bounds__(256) ink_conv_static_batched(
    const void* __restrict__ x_ptr,
    float* __restrict__ state_base,      // [B_max, 3, C]
    const uint16_t* __restrict__ w_ptr,
    const uint16_t* __restrict__ base,
    float* __restrict__ resid,
    uint16_t* __restrict__ out,
    float* __restrict__ hist,
    const int4* __restrict__ segs,       // {row0, n_rows, slot_id, pos0}
    long long state_stride,              // = 3 * C
    int round_in, int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int4 sg = segs[blockIdx.y];
    const int r0 = blockIdx.z * 32;
    if (c >= C || r0 >= sg.y) return;

    float* state = state_base + static_cast<size_t>(sg.z) * static_cast<size_t>(state_stride);

    // Hoist all 4 BF16 tap weights ONCE into registers via 1 coalesced uint2 load!
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w_ptr + static_cast<size_t>(c) * 4));
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 wf0 = __bfloat1622float2(w2[0]);
    const float2 wf1 = __bfloat1622float2(w2[1]);
    const float w0 = wf0.x, w1 = wf0.y, w2f = wf1.x, w3 = wf1.y;

    auto read_x = [&](int t) -> float {
        const size_t at = static_cast<size_t>(t) * C + c;
        if constexpr (X_BF16) {
            return ink_bf(static_cast<const uint16_t*>(x_ptr)[at]);
        } else {
            const float xv = static_cast<const float*>(x_ptr)[at];
            return round_in ? ink_bfr(xv) : xv;
        }
    };

    const int t0 = sg.x + r0;
    const int t1 = sg.x + min(sg.y, r0 + 32);
    const int end = sg.x + sg.y;
    if (r0 != 0) ink_pdl_wait();
    float h0 = (r0 == 0) ? state[c] : read_x(t0 - 3);
    float h1 = (r0 == 0) ? state[C + c] : read_x(t0 - 2);
    float h2 = (r0 == 0) ? state[2 * C + c] : read_x(t0 - 1);
    if (r0 == 0) ink_pdl_wait();

    for (int t = t0; t < t1; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        const float x = read_x(t);
        if (hist) hist[at] = x;
        float y = w0 * h0 + w1 * h1;
        y += w2f * h2;
        y += w3 * x;
        y = (y + x) / 2.2360679774997896f;
        if constexpr (MODE == 0) {
            out[at] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
        } else if constexpr (MODE == 1) {
            resid[at] = (base ? ink_bf(base[at]) : 0.0f) + ink_bfr(y);
        } else {
            out[at] = __bfloat16_as_ushort(__float2bfloat16_rn(resid[at] + ink_bfr(y)));
        }
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    if (r0 != 0) return;
    ink_pdl_trigger();
    if (t1 == end) {
        state[c] = h0;
        state[C + c] = h1;
        state[2 * C + c] = h2;
    } else {
        state[c] = read_x(end - 3);
        state[C + c] = read_x(end - 2);
        state[2 * C + c] = read_x(end - 1);
    }
}

// 2c. Fused Multi-Slot K+V Static Short Causal Conv + PDL (halves 80 K/V launches/step -> 40 on B=8!)
//     Grid: ((C + 255) / 256, 2 * n_segs, (max_seg_rows + 31) / 32), Block: 256
__global__ void __launch_bounds__(256) ink_conv_static_kv_batched(
    const uint16_t* __restrict__ k_in,
    const uint16_t* __restrict__ v_in,
    float* __restrict__ k_state_base,
    float* __restrict__ v_state_base,
    const uint16_t* __restrict__ k_w,
    const uint16_t* __restrict__ v_w,
    uint16_t* __restrict__ k_out,
    uint16_t* __restrict__ v_out,
    float* __restrict__ k_hist,
    float* __restrict__ v_hist,
    const int4* __restrict__ segs,
    int n_segs,
    long long state_stride,
    int C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int is_v = (static_cast<int>(blockIdx.y) >= n_segs) ? 1 : 0;
    const int s_idx = is_v ? (static_cast<int>(blockIdx.y) - n_segs) : static_cast<int>(blockIdx.y);
    const int4 sg = segs[s_idx];
    const int r0 = blockIdx.z * 32;
    if (c >= C || r0 >= sg.y) return;

    const uint16_t* x_ptr = is_v ? v_in : k_in;
    float* state = (is_v ? v_state_base : k_state_base) + static_cast<size_t>(sg.z) * static_cast<size_t>(state_stride);
    const uint16_t* w_ptr = is_v ? v_w : k_w;
    uint16_t* out = is_v ? v_out : k_out;
    float* hist = is_v ? v_hist : k_hist;

    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w_ptr + static_cast<size_t>(c) * 4));
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 wf0 = __bfloat1622float2(w2[0]);
    const float2 wf1 = __bfloat1622float2(w2[1]);
    const float w0 = wf0.x, w1 = wf0.y, w2f = wf1.x, w3 = wf1.y;

    const int t0 = sg.x + r0;
    const int t1 = sg.x + min(sg.y, r0 + 32);
    const int end = sg.x + sg.y;
    if (r0 != 0) ink_pdl_wait();
    float h0 = (r0 == 0) ? state[c] : ink_bf(x_ptr[static_cast<size_t>(t0 - 3) * C + c]);
    float h1 = (r0 == 0) ? state[C + c] : ink_bf(x_ptr[static_cast<size_t>(t0 - 2) * C + c]);
    float h2 = (r0 == 0) ? state[2 * C + c] : ink_bf(x_ptr[static_cast<size_t>(t0 - 1) * C + c]);
    if (r0 == 0) ink_pdl_wait();

    for (int t = t0; t < t1; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        const float x = ink_bf(x_ptr[at]);
        if (hist) hist[at] = x;
        float y = w0 * h0 + w1 * h1;
        y += w2f * h2;
        y += w3 * x;
        y = (y + x) / 2.2360679774997896f;
        out[at] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    if (r0 != 0) return;
    ink_pdl_trigger();
    if (t1 == end) {
        state[c] = h0;
        state[C + c] = h1;
        state[2 * C + c] = h2;
    } else {
        state[c] = ink_bf(x_ptr[static_cast<size_t>(end - 3) * C + c]);
        state[C + c] = ink_bf(x_ptr[static_cast<size_t>(end - 2) * C + c]);
        state[2 * C + c] = ink_bf(x_ptr[static_cast<size_t>(end - 1) * C + c]);
    }
}

// 3. 1-Warp/Row Fused Sigmoid + Top-K Router (E=384 exact = 32 lanes x 12 regs, ZERO smem, ZERO __syncthreads!)
template <bool APPLY_SIGMOID, int TOPK = 8>
__global__ void __launch_bounds__(256) ink_topk_fast(
    const float* __restrict__ scores,
    const float* __restrict__ bias,
    int* __restrict__ pick,
    float* __restrict__ wts,
    int rows,
    float scale
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    const float* sr = scores + static_cast<size_t>(row) * 384;
    float sel[12];
    float raw[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int e = lane + (i << 5);
        float sc = sr[e];
        if constexpr (APPLY_SIGMOID) sc = 1.0f / (1.0f + expf(-sc));
        const float s = sc + __ldg(bias + e);
        sel[i] = (s == s) ? s : -INFINITY;
        raw[i] = sc;
    }

    int chosen_id[TOPK];
    float chosen_sc[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        float bsc = 0.0f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            const int e = lane + (i << 5);
            if (sel[i] > bv || (sel[i] == bv && e < bi)) {
                bv = sel[i];
                bsc = raw[i];
                bi = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const float osc = __shfl_xor_sync(0xffffffffu, bsc, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bsc = osc;
                bi = oi;
            }
        }
        const int win_id = __shfl_sync(0xffffffffu, bi, 0);
        const float win_sc = __shfl_sync(0xffffffffu, bsc, 0);
        if (lane == 0) {
            chosen_id[k] = win_id;
            chosen_sc[k] = win_sc;
        }
        if ((win_id & 31) == lane) sel[win_id >> 5] = -INFINITY;
    }

    if (lane == 0) {
        float t = 0.0f;
#pragma unroll
        for (int k = 0; k < TOPK; ++k) t += chosen_sc[k];
        const float inv_t = scale / (t + 1e-20f);
#pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            pick[static_cast<size_t>(row) * TOPK + k] = chosen_id[k];
            wts[static_cast<size_t>(row) * TOPK + k] = chosen_sc[k] * inv_t;
        }
    }
}

// Helper kernels for Stage-1 Shared-Expert Grafting (Phase 1A extractor + top-6+1 shared inference)
__global__ void ink_make_k6_unit_wts(const float* __restrict__ wts8, float* __restrict__ wts6_unit, int rows) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* s = wts8 + static_cast<size_t>(r) * 8;
    float* d = wts6_unit + static_cast<size_t>(r) * 8;
    float sum6 = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) sum6 += s[k];
    const float inv = 1.0f / (sum6 + 1e-20f);
#pragma unroll
    for (int k = 0; k < 6; ++k) d[k] = s[k] * inv;
    d[6] = 0.0f;
    d[7] = 0.0f;
}

__global__ void ink_swiglu_softcap_bf16(
    const uint16_t* __restrict__ gu,   // [rows, 2 * inter] BF16 (first inter = gate, second inter = up)
    uint16_t* __restrict__ out,        // [rows, inter] BF16
    int rows, int inter, float gate_cap, float up_cap
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(inter);
    if (idx >= total) return;
    const size_t r = idx / static_cast<size_t>(inter);
    const size_t c = idx - r * static_cast<size_t>(inter);
    const float g0 = ink_bf(gu[r * static_cast<size_t>(2 * inter) + c]);
    const float u0 = ink_bf(gu[r * static_cast<size_t>(2 * inter) + static_cast<size_t>(inter) + c]);
    const float g = gate_cap * tanhf(g0 / gate_cap);
    const float u = up_cap * tanhf(u0 / up_cap);
    const float sg = g / (1.0f + expf(-g));
    out[idx] = __bfloat16_as_ushort(__float2bfloat16_rn(sg * u));
}

__global__ void ink_add_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += ink_bf(src[i]);
}

// 4. Single-Pass Register-Cached BF16 -> FP8 E4M3 Activation Quantizer (blockDim.x == K / 8, e.g. 576 or 768!)
__global__ void ink_quantize_act_fp8_1pass(
    const uint16_t* __restrict__ X,
    __nv_fp8_e4m3* __restrict__ X_fp8,
    float* __restrict__ row_scales,
    int M, int K
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float smax[32];
    const int c = threadIdx.x << 3;
    const uint4 xv = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(row) * K + c);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f[4];
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        f[j] = __bfloat1622float2(x2[j]);
        mx = fmaxf(mx, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) g = fmaxf(g, smax[w]);
        smax[0] = (g > 0.0f) ? (g / 448.0f) : 1.0f;
        row_scales[row] = smax[0];
    }
    __syncthreads();
    const float inv_sc = 1.0f / smax[0];
    uint16_t fp8p[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        f[j].x *= inv_sc;
        f[j].y *= inv_sc;
        fp8p[j] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f[j], __NV_SATFINITE, __NV_E4M3));
    }
    *reinterpret_cast<uint2*>(X_fp8 + static_cast<size_t>(row) * K + c) = *reinterpret_cast<const uint2*>(fp8p);
}

// 5. Fused FP8 Folded Markov Vocab + Multi-Block Top1+Top2 Margin (512 blocks x 256t; 0 tanhf, 0 d_logits DRAM!)
__global__ void __launch_bounds__(256) ink_dsp_vocab_fp8_top1_p1(
    const uint16_t* __restrict__ base,
    const uint16_t* __restrict__ latent,
    const __nv_fp8_e4m3* __restrict__ fold_fp8,
    const float* __restrict__ fold_scales,
    const uint16_t* __restrict__ fbias,
    int nv,
    float* __restrict__ blk_val,
    float* __restrict__ blk_val2,
    int* __restrict__ blk_id
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // Load latent[lane*8 .. lane*8+7] ONCE into registers for the entire grid-stride loop!
    const uint4 lv = *reinterpret_cast<const uint4*>(latent + (lane << 3));
    const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
    float2 lf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) lf[j] = __bfloat1622float2(l2[j]);

    float bv = -INFINITY, bv2 = -INFINITY;
    int bi = 0x7fffffff;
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
            if (x > bv || (x == bv && v < bi)) {
                bv2 = bv;
                bv = x;
                bi = v;
            } else if (x > bv2) {
                bv2 = x;
            }
        }
    }

    __shared__ float sv[8], sv2[8];
    __shared__ int si[8];
    if (lane == 0) {
        sv[warp] = bv;
        sv2[warp] = bv2;
        si[warp] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mv = sv[0], mv2 = sv2[0];
        int mi = si[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > mv || (sv[w] == mv && si[w] < mi)) {
                mv2 = fmaxf(mv, sv2[w]);
                mv = sv[w];
                mi = si[w];
            } else {
                mv2 = fmaxf(mv2, sv[w]);
            }
        }
        blk_val[blockIdx.x] = mv;
        blk_val2[blockIdx.x] = mv2;
        blk_id[blockIdx.x] = mi;
    }
}

// 5b. Single-Launch QKPV FP8 Folded Markov Vocab + Last-CTA L2 Argmax + PDL!
//     Eliminates p1->p2 launch gap x 4 draft steps (0 extra VRAM, reuses d_mtp_qkpv_counts[1]!).
__global__ void __launch_bounds__(256) ink_dsp_vocab_fp8_top1_qkpv(
    const uint16_t* __restrict__ base,
    const uint16_t* __restrict__ latent,
    const __nv_fp8_e4m3* __restrict__ fold_fp8,
    const float* __restrict__ fold_scales,
    const uint16_t* __restrict__ fbias,
    int nv,
    float* __restrict__ blk_val,
    float* __restrict__ blk_val2,
    int* __restrict__ blk_id,
    unsigned int* __restrict__ counter,
    int* __restrict__ out_id,
    float* __restrict__ out_margin,
    const int* __restrict__ vocab_ids = nullptr
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    ink_pdl_wait();
    const uint4 lv = *reinterpret_cast<const uint4*>(latent + (lane << 3));
    const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
    float2 lf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) lf[j] = __bfloat1622float2(l2[j]);

    float bv = -INFINITY, bv2 = -INFINITY;
    int bi = 0x7fffffff;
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
            if (x > bv || (x == bv && v < bi)) {
                bv2 = bv;
                bv = x;
                bi = v;
            } else if (x > bv2) {
                bv2 = x;
            }
        }
    }

    __shared__ float sv[8], sv2[8];
    __shared__ int si[8];
    __shared__ int is_last;
    if (lane == 0) {
        sv[warp] = bv;
        sv2[warp] = bv2;
        si[warp] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float mv = sv[0], mv2 = sv2[0];
        int mi = si[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > mv || (sv[w] == mv && si[w] < mi)) {
                mv2 = fmaxf(mv, sv2[w]);
                mv = sv[w];
                mi = si[w];
            } else {
                mv2 = fmaxf(mv2, sv[w]);
            }
        }
        blk_val[blockIdx.x] = mv;
        blk_val2[blockIdx.x] = mv2;
        blk_id[blockIdx.x] = mi;
        __threadfence();
        unsigned int done = atomicAdd(counter, 1u) + 1u;
        is_last = (done == gridDim.x) ? 1 : 0;
        if (is_last) *counter = 0u;
    }
    __syncthreads();
    if (!is_last) return;

    // Last CTA reduces all gridDim.x block partials straight from L2 (__ldcg)!
    const int n_blks = static_cast<int>(gridDim.x);
    float rv = -INFINITY, rv2 = -INFINITY;
    int ri = 0x7fffffff;
    for (int i = tid; i < n_blks; i += 256) {
        const float ov = __ldcg(&blk_val[i]);
        const float ov2 = __ldcg(&blk_val2[i]);
        const int oi = __ldcg(&blk_id[i]);
        if (oi == ri) {
            rv2 = fmaxf(rv2, ov2);
        } else if (ov > rv || (ov == rv && oi < ri)) {
            rv2 = fmaxf(rv, ov2);
            rv = ov;
            ri = oi;
        } else {
            rv2 = fmaxf(rv2, ov);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, rv, o);
        const float ov2 = __shfl_xor_sync(0xffffffffu, rv2, o);
        const int oi = __shfl_xor_sync(0xffffffffu, ri, o);
        if (oi == ri) {
            rv2 = fmaxf(rv2, ov2);
        } else if (ov > rv || (ov == rv && oi < ri)) {
            rv2 = fmaxf(rv, ov2);
            rv = ov;
            ri = oi;
        } else {
            rv2 = fmaxf(rv2, ov);
        }
    }
    if (lane == 0) { sv[warp] = rv; sv2[warp] = rv2; si[warp] = ri; }
    __syncthreads();
    if (warp == 0) {
        rv = (lane < 8) ? sv[lane] : -INFINITY;
        rv2 = (lane < 8) ? sv2[lane] : -INFINITY;
        ri = (lane < 8) ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, rv, o);
            const float ov2 = __shfl_xor_sync(0xffffffffu, rv2, o);
            const int oi = __shfl_xor_sync(0xffffffffu, ri, o);
            if (oi == ri) {
                rv2 = fmaxf(rv2, ov2);
            } else if (ov > rv || (ov == rv && oi < ri)) {
                rv2 = fmaxf(rv, ov2);
                rv = ov;
                ri = oi;
            } else {
                rv2 = fmaxf(rv2, ov);
            }
        }
        ink_pdl_trigger();
        if (lane == 0) {
            const int local_id = (ri == 0x7fffffff ? 0 : ri);
            *out_id = (vocab_ids != nullptr) ? vocab_ids[local_id] : local_id;
            *out_margin = (rv2 > -1e20f) ? (rv - rv2) : 20.0f;
        }
    }
}

__global__ void __launch_bounds__(512) ink_dsp_vocab_top1_p2(
    const float* __restrict__ blk_val,
    const float* __restrict__ blk_val2,
    const int* __restrict__ blk_id,
    int n_blks,
    int* __restrict__ out_id,
    float* __restrict__ out_margin,
    const int* __restrict__ vocab_ids = nullptr
) {
    __shared__ float sv[16], sv2[16];
    __shared__ int si[16];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float bv = (tid < n_blks) ? blk_val[tid] : -INFINITY;
    float bv2 = (tid < n_blks) ? blk_val2[tid] : -INFINITY;
    int bi = (tid < n_blks) ? blk_id[tid] : 0x7fffffff;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const float ov2 = __shfl_xor_sync(0xffffffffu, bv2, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (oi == bi) {
            bv2 = fmaxf(bv2, ov2);
        } else if (ov > bv || (ov == bv && oi < bi)) {
            bv2 = fmaxf(bv, ov2);
            bv = ov;
            bi = oi;
        } else {
            bv2 = fmaxf(bv2, ov);
        }
    }
    if (lane == 0) { sv[warp] = bv; sv2[warp] = bv2; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        const int nw = blockDim.x >> 5;
        bv = (lane < nw) ? sv[lane] : -INFINITY;
        bv2 = (lane < nw) ? sv2[lane] : -INFINITY;
        bi = (lane < nw) ? si[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const float ov2 = __shfl_xor_sync(0xffffffffu, bv2, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (oi == bi) {
                bv2 = fmaxf(bv2, ov2);
            } else if (ov > bv || (ov == bv && oi < bi)) {
                bv2 = fmaxf(bv, ov2);
                bv = ov;
                bi = oi;
            } else {
                bv2 = fmaxf(bv2, ov);
            }
        }
        if (lane == 0) {
            const int local_id = (bi == 0x7fffffff ? 0 : bi);
            *out_id = (vocab_ids != nullptr) ? vocab_ids[local_id] : local_id;
            *out_margin = (bv2 > -1e20f) ? (bv - bv2) : 20.0f;
        }
    }
}

// 6. 2-Stage Multi-Block Argmax for Step 3 Unembed (64 blocks/row -> saturates all 188 SMs!)
__global__ void __launch_bounds__(256) ink_top1_fast_p1(
    const float* __restrict__ x,
    long long stride,
    int n,
    float* __restrict__ blk_val,
    int* __restrict__ blk_id
) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int row = blockIdx.y;
    const float* r = x + static_cast<size_t>(row) * stride;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    const int step = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += step) {
        const float v = r[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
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
            blk_val[row * gridDim.x + blockIdx.x] = bv;
            blk_id[row * gridDim.x + blockIdx.x] = bi;
        }
    }
}

__global__ void __launch_bounds__(64) ink_top1_fast_p2(
    const float* __restrict__ blk_val,
    const int* __restrict__ blk_id,
    int n_blks,
    float* __restrict__ out_val,
    int* __restrict__ out_id
) {
    __shared__ float sv[2];
    __shared__ int si[2];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float bv = (tid < n_blks) ? blk_val[row * n_blks + tid] : -INFINITY;
    int bi = (tid < n_blks) ? blk_id[row * n_blks + tid] : 0x7fffffff;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float mv = sv[0]; int mi = si[0];
        if (sv[1] > mv || (sv[1] == mv && si[1] < mi)) { mv = sv[1]; mi = si[1]; }
        out_val[row] = mv;
        out_id[row] = (mi == 0x7fffffff ? 0 : mi);
    }
}

// 6b. GPU Batched Stochastic Top-P / Gumbel-Max / Greedy Sampler + Exact FP32 Log-Prob (Option A+ RLVR TIS-CISPO!)
//     Grid: (B_active), Block: 1024. CUDA-Graph safe via fixed `params` device buffer.
#ifndef INKD_SLOT_SAMPLE_PARAMS_DEFINED
#define INKD_SLOT_SAMPLE_PARAMS_DEFINED
struct SlotSampleParams {
    float temp;       // <= 1e-5f -> exact greedy argmax (logprob evaluated at T=1.0)
    float top_p;      // (0, 1]; >= 0.9999f -> pure temperature Gumbel-Max
    uint64_t seed;    // per-slot RNG seed
    uint32_t pos;     // slot's token position (salts keyed uniform)
    uint32_t pad;
};
#endif

__device__ __forceinline__ uint64_t ink_sample_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float ink_race_uniform(uint64_t seed, uint32_t pos, uint32_t id) {
    uint64_t x = ink_sample_mix64(seed + 0x9E3779B97F4A7C15ull);
    x = ink_sample_mix64(x ^ (static_cast<uint64_t>(pos) * 0xD1B54A32D192ED03ull));
    x = ink_sample_mix64(x ^ static_cast<uint64_t>(id));
    const float u = (static_cast<float>(static_cast<uint32_t>(x >> 40)) + 0.5f) * (1.0f / 16777216.0f);
    return fminf(u, __uint_as_float(0x3F7FFFFFu));
}

__device__ __forceinline__ uint32_t ink_float_to_ord32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(u >> 31)) | 0x80000000u;
    return u ^ mask;
}

__global__ void __launch_bounds__(1024) ink_sample_batched_f32(
    const float* __restrict__ logits,        // [B, V] softcapped FP32
    int V,
    const SlotSampleParams* __restrict__ params,
    int* __restrict__ out_id,
    float* __restrict__ out_logprob
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + static_cast<size_t>(b) * V;
    const SlotSampleParams p = params[b];
    const bool is_greedy = (p.temp <= 1e-5f);
    const float eff_temp = is_greedy ? 1.0f : p.temp;
    const float inv_t = 1.0f / eff_temp;
    const bool do_top_p = (!is_greedy) && (p.top_p < 0.9999f);

    __shared__ float s_val[32];
    __shared__ int s_id[32];
    __shared__ double s_dsum[32];
    __shared__ float s_mass[256];
    __shared__ float s_max_l;
    __shared__ int s_argmax;
    __shared__ double s_sum_exp;
    __shared__ uint32_t s_b3, s_b2, s_thr24;
    __shared__ double s_rem;

    // Pass 1: exact block-wide max_l and argmax_id (lowest id breaks ties)
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = tid; i < V; i += 1024) {
        const float v = row[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_val[warp] = bv; s_id[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = s_val[lane];
        bi = s_id[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            s_max_l = bv;
            s_argmax = (bi == 0x7fffffff) ? 0 : bi;
        }
    }
    __syncthreads();
    const float max_l = s_max_l;
    const int argmax_id = s_argmax;

    auto reduce_sum_exp = [&](double thread_sum) -> double {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            thread_sum += __shfl_xor_sync(0xffffffffu, thread_sum, o);
        }
        if (lane == 0) s_dsum[warp] = thread_sum;
        __syncthreads();
        if (warp == 0) {
            double v = s_dsum[lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, o);
            }
            if (lane == 0) s_sum_exp = v;
        }
        __syncthreads();
        return s_sum_exp;
    };

    auto reduce_best_tok = [&](float gv, int gid) -> int {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, gv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, gid, o);
            if (ov > gv || (ov == gv && oi < gid)) { gv = ov; gid = oi; }
        }
        if (lane == 0) { s_val[warp] = gv; s_id[warp] = gid; }
        __syncthreads();
        if (warp == 0) {
            gv = s_val[lane];
            gid = s_id[lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, gv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, gid, o);
                if (ov > gv || (ov == gv && oi < gid)) { gv = ov; gid = oi; }
            }
            if (lane == 0) s_id[0] = (gid == 0x7fffffff) ? argmax_id : gid;
        }
        __syncthreads();
        return s_id[0];
    };

    if (is_greedy) {
        float sum_hi = 0.0f, sum_lo = 0.0f;
        for (int i = tid; i < V; i += 1024) {
            const float d = row[i] - max_l;
            const float e = (d > -88.0f) ? expf(d) : 0.0f;
            const float t = sum_hi + e;
            sum_lo += (sum_hi >= e) ? ((sum_hi - t) + e) : ((e - t) + sum_hi);
            sum_hi = t;
        }
        const double tot_sum = reduce_sum_exp(static_cast<double>(sum_hi) + static_cast<double>(sum_lo));
        if (tid == 0) {
            out_id[b] = argmax_id;
            out_logprob[b] = static_cast<float>(-log(tot_sum));
        }
        return;
    }

    if (!do_top_p) {
        float sum_hi = 0.0f, sum_lo = 0.0f;
        float best_g = -INFINITY;
        int best_i = 0x7fffffff;
        for (int i = tid; i < V; i += 1024) {
            const float d = (row[i] - max_l) * inv_t;
            const float e = (d > -88.0f) ? expf(d) : 0.0f;
            const float t = sum_hi + e;
            sum_lo += (sum_hi >= e) ? ((sum_hi - t) + e) : ((e - t) + sum_hi);
            sum_hi = t;
            const float g = d - logf(-logf(ink_race_uniform(p.seed, p.pos, static_cast<uint32_t>(i))));
            if (g > best_g || (g == best_g && i < best_i)) { best_g = g; best_i = i; }
        }
        const double tot_sum = reduce_sum_exp(static_cast<double>(sum_hi) + static_cast<double>(sum_lo));
        const int chosen = reduce_best_tok(best_g, best_i);
        if (tid == 0) {
            out_id[b] = chosen;
            const double dl = (static_cast<double>(row[chosen]) - static_cast<double>(max_l)) / static_cast<double>(eff_temp);
            out_logprob[b] = static_cast<float>(dl - log(tot_sum));
        }
        return;
    }

    // Top-p (nucleus) path: 3-pass 24-bit ordered-float probability-mass histogram + Keyed Gumbel-Max race
    if (tid < 256) s_mass[tid] = 0.0f;
    __syncthreads();
    float sum_hi = 0.0f, sum_lo = 0.0f;
    for (int i = tid; i < V; i += 1024) {
        const float lv = row[i];
        const float d = (lv - max_l) * inv_t;
        const float e = (d > -88.0f) ? expf(d) : 0.0f;
        const float t = sum_hi + e;
        sum_lo += (sum_hi >= e) ? ((sum_hi - t) + e) : ((e - t) + sum_hi);
        sum_hi = t;
        if (e > 1e-12f) {
            const uint32_t ord = ink_float_to_ord32(lv);
            atomicAdd(&s_mass[ord >> 24], e);
        }
    }
    const double tot_sum = reduce_sum_exp(static_cast<double>(sum_hi) + static_cast<double>(sum_lo));
    if (tid == 0) {
        const double target = static_cast<double>(fmaxf(p.top_p, 1e-6f)) * tot_sum;
        double acc = 0.0;
        uint32_t b3 = 0;
        bool found = false;
        for (int bin = 255; bin >= 0; --bin) {
            const double m = static_cast<double>(s_mass[bin]);
            if (m > 0.0 && acc + m >= target) { b3 = static_cast<uint32_t>(bin); found = true; break; }
            acc += m;
        }
        s_b3 = b3;
        s_rem = found ? (target - acc) : 0.0;
    }
    __syncthreads();

    const uint32_t b3 = s_b3;
    if (tid < 256) s_mass[tid] = 0.0f;
    __syncthreads();
    for (int i = tid; i < V; i += 1024) {
        const float lv = row[i];
        const uint32_t ord = ink_float_to_ord32(lv);
        if ((ord >> 24) == b3) {
            const float d = (lv - max_l) * inv_t;
            const float e = (d > -88.0f) ? expf(d) : 0.0f;
            if (e > 1e-12f) atomicAdd(&s_mass[(ord >> 16) & 0xFFu], e);
        }
    }
    __syncthreads();
    if (tid == 0) {
        const double target = s_rem;
        if (target <= 0.0) {
            s_b2 = 0;
            s_rem = 0.0;
        } else {
            double acc = 0.0;
            uint32_t b2 = 0;
            bool found = false;
            for (int bin = 255; bin >= 0; --bin) {
                const double m = static_cast<double>(s_mass[bin]);
                if (m > 0.0 && acc + m >= target) { b2 = static_cast<uint32_t>(bin); found = true; break; }
                acc += m;
            }
            s_b2 = b2;
            s_rem = found ? (target - acc) : 0.0;
        }
    }
    __syncthreads();

    const uint32_t hi16 = (b3 << 8) | s_b2;
    if (tid < 256) s_mass[tid] = 0.0f;
    __syncthreads();
    for (int i = tid; i < V; i += 1024) {
        const float lv = row[i];
        const uint32_t ord = ink_float_to_ord32(lv);
        if ((ord >> 16) == hi16) {
            const float d = (lv - max_l) * inv_t;
            const float e = (d > -88.0f) ? expf(d) : 0.0f;
            if (e > 1e-12f) atomicAdd(&s_mass[(ord >> 8) & 0xFFu], e);
        }
    }
    __syncthreads();
    if (tid == 0) {
        const double target = s_rem;
        uint32_t b1 = 0;
        if (target > 0.0) {
            double acc = 0.0;
            for (int bin = 255; bin >= 0; --bin) {
                const double m = static_cast<double>(s_mass[bin]);
                if (m > 0.0 && acc + m >= target) { b1 = static_cast<uint32_t>(bin); break; }
                acc += m;
            }
        }
        s_thr24 = (hi16 << 8) | b1;
    }
    __syncthreads();

    const uint32_t thr24 = s_thr24;
    float best_g = -INFINITY;
    int best_i = 0x7fffffff;
    for (int i = tid; i < V; i += 1024) {
        const float lv = row[i];
        if ((ink_float_to_ord32(lv) >> 8) >= thr24) {
            const float d = (lv - max_l) * inv_t;
            const float g = d - logf(-logf(ink_race_uniform(p.seed, p.pos, static_cast<uint32_t>(i))));
            if (g > best_g || (g == best_g && i < best_i)) { best_g = g; best_i = i; }
        }
    }
    const int chosen = reduce_best_tok(best_g, best_i);
    if (tid == 0) {
        out_id[b] = chosen;
        const double dl = (static_cast<double>(row[chosen]) - static_cast<double>(max_l)) / static_cast<double>(eff_temp);
        out_logprob[b] = static_cast<float>(dl - log(tot_sum));
    }
}

// 7. Fast NVFP4 -> BF16 Dequantize for Prefill Tensor Core GEMM (M > 8, e.g. mtp_absorb!)
__global__ void ink_dequant_nvfp4_to_bf16(
    const uint32_t* __restrict__ qdata,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ W_bf16,
    int N, int K
) {
    const int row = blockIdx.x;
    const int b = blockIdx.y * blockDim.x + threadIdx.x;
    const int nb = K >> 4;
    if (row >= N || b >= nb) return;
    const float rsc = __ldg(row_scales + row);
    const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(qdata + static_cast<size_t>(row) * (K >> 3) + (b << 1)));
    const float sf = rsc * __half2float(__half(__nv_cvt_fp8_to_halfraw(
        static_cast<__nv_fp8_storage_t>(__ldg(scales + static_cast<size_t>(row) * nb + b)), __NV_E4M3)));
    uint4 o0, o1;
    __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p0[i] = __float22bfloat162_rn(make_float2(
            ink_e2m1_nib((q2.x >> (8 * i)) & 0xFu) * sf,
            ink_e2m1_nib((q2.x >> (8 * i + 4)) & 0xFu) * sf));
        p1[i] = __float22bfloat162_rn(make_float2(
            ink_e2m1_nib((q2.y >> (8 * i)) & 0xFu) * sf,
            ink_e2m1_nib((q2.y >> (8 * i + 4)) & 0xFu) * sf));
    }
    uint16_t* dst = W_bf16 + static_cast<size_t>(row) * K + (b << 4);
    *reinterpret_cast<uint4*>(dst) = o0;
    *reinterpret_cast<uint4*>(dst + 8) = o1;
}

// Direct NVFP4 (block-16 E2M1 + E4M3 + row_scale) -> MXFP8 (block-32 E4M3 + swizzled 128x4 UE8M0) weight dequant!
// Enables native 624 TFLOPS Blackwell cublasLt MXFP8 GEMM for shared_experts prefill with 0 extra VRAM!
// Grid: ((N + 127) & ~127, ((K >> 5) + 127) / 128, 1), Block: 128
__global__ void __launch_bounds__(128) ink_dequant_nvfp4_to_mxfp8(
    const uint32_t* __restrict__ qdata,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ row_scales,
    __nv_fp8_e4m3* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sf,
    int N, int K
) {
    const int row = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y) * 128 + static_cast<int>(threadIdx.x);
    const int ng = K >> 5;
    if (g >= ng) return;
    const int num_c_tiles = (ng + 3) >> 2;
    if (row >= N) {
        dst_sf[ink_sf_idx_early(row, g, num_c_tiles)] = 127u;
        return;
    }
    const float rsc = __ldg(row_scales + row);
    const uint4 q4 = __ldg(reinterpret_cast<const uint4*>(qdata + static_cast<size_t>(row) * (K >> 3) + (g << 2)));
    const uint16_t s01 = __ldg(reinterpret_cast<const uint16_t*>(scales + static_cast<size_t>(row) * (K >> 4) + (g << 1)));
    const float sf0 = rsc * __half2float(__half(__nv_cvt_fp8_to_halfraw(
        static_cast<__nv_fp8_storage_t>(s01 & 0xFFu), __NV_E4M3)));
    const float sf1 = rsc * __half2float(__half(__nv_cvt_fp8_to_halfraw(
        static_cast<__nv_fp8_storage_t>(s01 >> 8), __NV_E4M3)));

    const uint32_t qw[4] = {q4.x, q4.y, q4.z, q4.w};
    float w[32];
    float mx = 0.0f;
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const float sf = (wi < 2) ? sf0 : sf1;
        const uint32_t word = qw[wi];
#pragma unroll
        for (int nib = 0; nib < 8; ++nib) {
            const float val = ink_e2m1_nib((word >> (4 * nib)) & 0xFu) * sf;
            w[wi * 8 + nib] = val;
            mx = fmaxf(mx, fabsf(val));
        }
    }
    uint32_t e = 127u;
    if (mx > 0.0f) {
        const uint32_t u = __float_as_uint(mx * (1.0f / 448.0f));
        const int ex = static_cast<int>((u + 0x7FFFFFu) >> 23);
        e = static_cast<uint32_t>(max(1, min(254, ex)));
    }
    const float inv_sc = __uint_as_float((254u - e) << 23);
    dst_sf[ink_sf_idx_early(row, g, num_c_tiles)] = static_cast<uint8_t>(e);

    uint32_t out_u32[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 a0 = make_float2(w[4 * j] * inv_sc, w[4 * j + 1] * inv_sc);
        const float2 a1 = make_float2(w[4 * j + 2] * inv_sc, w[4 * j + 3] * inv_sc);
        const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(a0, __NV_SATFINITE, __NV_E4M3));
        const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(a1, __NV_SATFINITE, __NV_E4M3));
        out_u32[j] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    }
    __nv_fp8_e4m3* dst = dst_fp8 + static_cast<size_t>(row) * K + (g << 5);
    *reinterpret_cast<uint4*>(dst)      = make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
    *reinterpret_cast<uint4*>(dst + 16) = make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]);
}

// Fused Softcap-SwiGLU [rows, 2*inter] BF16 -> direct MXFP8 [rows, inter] (E4M3 + swizzled 128x4 UE8M0)!
// Eliminates intermediate sh_mid BF16 DRAM roundtrip + separate ink_quantize_mxfp8_2d_v2!
// Grid: (((inter >> 3) + 255) / 256, (rows + 127) & ~127, 1), Block: 256
__global__ void __launch_bounds__(256) ink_swiglu_softcap_bf16_to_mxfp8(
    const uint16_t* __restrict__ gu,
    __nv_fp8_e4m3* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sf,
    int rows, int inter,
    float gate_cap, float up_cap
) {
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int g = tid >> 2;
    const int sub = tid & 3;
    const int ng = inter >> 5;
    if (g >= ng) return;
    const int num_c_tiles = (ng + 3) >> 2;
    if (row >= rows) {
        if (sub == 0) dst_sf[ink_sf_idx_early(row, g, num_c_tiles)] = 127u;
        return;
    }
    const int col = (g << 5) + (sub << 3);
    const size_t rbase = static_cast<size_t>(row) * static_cast<size_t>(2 * inter);
    const uint4 gv = *reinterpret_cast<const uint4*>(gu + rbase + col);
    const uint4 uv = *reinterpret_cast<const uint4*>(gu + rbase + inter + col);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);

    const float inv_gcap = 1.0f / gate_cap;
    const float inv_ucap = 1.0f / up_cap;
    float2 f[4];
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 gf = __bfloat1622float2(g2[j]);
        const float2 uf = __bfloat1622float2(u2[j]);
        auto calc = [&](float g0, float u0) -> float {
            const float gc = gate_cap * tanhf(g0 * inv_gcap);
            const float uc = up_cap * tanhf(u0 * inv_ucap);
            return ink_bfr((gc / (1.0f + expf(-gc))) * uc);
        };
        f[j].x = calc(gf.x, uf.x);
        f[j].y = calc(gf.y, uf.y);
        mx = fmaxf(mx, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    uint32_t e = 127u;
    if (mx > 0.0f) {
        const uint32_t u = __float_as_uint(mx * (1.0f / 448.0f));
        const int ex = static_cast<int>((u + 0x7FFFFFu) >> 23);
        e = static_cast<uint32_t>(max(1, min(254, ex)));
    }
    const float inv_sc = __uint_as_float((254u - e) << 23);
    if (sub == 0) dst_sf[ink_sf_idx_early(row, g, num_c_tiles)] = static_cast<uint8_t>(e);
#pragma unroll
    for (int j = 0; j < 4; ++j) { f[j].x *= inv_sc; f[j].y *= inv_sc; }
    const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f[0], __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f[1], __NV_SATFINITE, __NV_E4M3));
    const uint16_t p2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f[2], __NV_SATFINITE, __NV_E4M3));
    const uint16_t p3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f[3], __NV_SATFINITE, __NV_E4M3));
    const uint32_t lo = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    const uint32_t hi = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
    *reinterpret_cast<uint2*>(dst_fp8 + static_cast<size_t>(row) * inter + col) = make_uint2(lo, hi);
}

// ============================================================================
// HILLCLIMB STEP 5E: 2-Row/Warp FP8 + HW sm_120a FP4 GEMVs + Vec4 BF16 Markov + Native MXFP8!
// ============================================================================

// 1. 2-Row/Warp FP8 GEMV for M=2..8 (halves X L1 loads & BF16->FP32 cvts; verified 1.15x faster cold-L2!)
template <int MAX_M>
__global__ void __launch_bounds__(128) ink_fp8_gemv_2r(
    const uint16_t* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W,
    const float* __restrict__ row_scales,
    void* __restrict__ Y,
    int M, int N, int K, int out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 4 + warp) * 2;
    if (r0 >= N) return;
    const int r1 = (r0 + 1 < N) ? (r0 + 1) : r0;
    const __nv_fp8_e4m3* wr0 = W + static_cast<size_t>(r0) * K;
    const __nv_fp8_e4m3* wr1 = W + static_cast<size_t>(r1) * K;

    float a0[MAX_M], a1[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    for (int k = lane * 16; k < K; k += 512) {
        const uint4 w4_0 = __ldg(reinterpret_cast<const uint4*>(wr0 + k));
        const uint4 w4_1 = __ldg(reinterpret_cast<const uint4*>(wr1 + k));
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&w4_0);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&w4_1);
        half2 h0[8], h1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            h0[j] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p0[j]), __NV_E4M3));
            h1[j] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p1[j]), __NV_E4M3));
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            const uint4 xv0 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k + 8);
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fx0 = __bfloat1622float2(x0[j]);
                const float2 fx1 = __bfloat1622float2(x1[j]);
                const float2 w0a = __half22float2(h0[j]), w0b = __half22float2(h0[j + 4]);
                const float2 w1a = __half22float2(h1[j]), w1b = __half22float2(h1[j + 4]);
                a0[m] = fmaf(fx0.x, w0a.x, a0[m]); a0[m] = fmaf(fx0.y, w0a.y, a0[m]);
                a0[m] = fmaf(fx1.x, w0b.x, a0[m]); a0[m] = fmaf(fx1.y, w0b.y, a0[m]);
                a1[m] = fmaf(fx0.x, w1a.x, a1[m]); a1[m] = fmaf(fx0.y, w1a.y, a1[m]);
                a1[m] = fmaf(fx1.x, w1b.x, a1[m]); a1[m] = fmaf(fx1.y, w1b.y, a1[m]);
            }
        }
    }

    const float sc0 = row_scales[r0], sc1 = row_scales[r1];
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
                static_cast<float*>(Y)[static_cast<size_t>(m) * N + r0] = s0 * sc0;
                if (r0 + 1 < N) static_cast<float*>(Y)[static_cast<size_t>(m) * N + r0 + 1] = s1 * sc1;
            } else {
                static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + r0] = __bfloat16_as_ushort(__float2bfloat16_rn(s0 * sc0));
                if (r0 + 1 < N) static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + r0 + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(s1 * sc1));
            }
        }
    }
}

// 2-Row/Warp FP8 Fused Split GEMV for w_fused (M=2..8; r0 is always even so r0 & r0+1 sit in same output partition!)
template <int MAX_M, bool LOCAL_QKV>
__global__ void __launch_bounds__(128) ink_fp8_gemv_split_2r(
    const uint16_t* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W,
    const float* __restrict__ row_scales,
    uint16_t* __restrict__ Q,
    uint16_t* __restrict__ K_out,
    uint16_t* __restrict__ V_out,
    uint16_t* __restrict__ R_out,
    uint16_t* __restrict__ G_out,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 4 + warp) * 2;
    if (r0 >= N) return;
    const __nv_fp8_e4m3* wr0 = W + static_cast<size_t>(r0) * K;
    const __nv_fp8_e4m3* wr1 = W + static_cast<size_t>(r0 + 1) * K;

    float a0[MAX_M], a1[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    for (int k = lane * 16; k < K; k += 512) {
        const uint4 w4_0 = __ldg(reinterpret_cast<const uint4*>(wr0 + k));
        const uint4 w4_1 = __ldg(reinterpret_cast<const uint4*>(wr1 + k));
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&w4_0);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&w4_1);
        half2 h0[8], h1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            h0[j] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p0[j]), __NV_E4M3));
            h1[j] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p1[j]), __NV_E4M3));
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            const uint4 xv0 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k + 8);
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fx0 = __bfloat1622float2(x0[j]);
                const float2 fx1 = __bfloat1622float2(x1[j]);
                const float2 w0a = __half22float2(h0[j]), w0b = __half22float2(h0[j + 4]);
                const float2 w1a = __half22float2(h1[j]), w1b = __half22float2(h1[j + 4]);
                a0[m] = fmaf(fx0.x, w0a.x, a0[m]); a0[m] = fmaf(fx0.y, w0a.y, a0[m]);
                a0[m] = fmaf(fx1.x, w0b.x, a0[m]); a0[m] = fmaf(fx1.y, w0b.y, a0[m]);
                a1[m] = fmaf(fx0.x, w1a.x, a1[m]); a1[m] = fmaf(fx0.y, w1a.y, a1[m]);
                a1[m] = fmaf(fx1.x, w1b.x, a1[m]); a1[m] = fmaf(fx1.y, w1b.y, a1[m]);
            }
        }
    }

    uint16_t* dst_base;
    int dst_stride, dst_col;
    if constexpr (LOCAL_QKV) {
        if (r0 < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = r0; }
        else if (r0 < 7168)  { dst_base = K_out; dst_stride = 1024; dst_col = r0 - 6144; }
        else if (r0 < 8192)  { dst_base = V_out; dst_stride = 1024; dst_col = r0 - 7168; }
        else if (r0 < 8960)  { dst_base = R_out; dst_stride = 768;  dst_col = r0 - 8192; }
        else                 { dst_base = G_out; dst_stride = 6144; dst_col = r0 - 8960; }
    } else {
        if (r0 < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = r0; }
        else if (r0 < 6912)  { dst_base = R_out; dst_stride = 768;  dst_col = r0 - 6144; }
        else                 { dst_base = G_out; dst_stride = 6144; dst_col = r0 - 6912; }
    }

    const float sc0 = row_scales[r0], sc1 = row_scales[r0 + 1];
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
            uint16_t* dp = dst_base + static_cast<size_t>(m) * dst_stride + dst_col;
            dp[0] = __bfloat16_as_ushort(__float2bfloat16_rn(s0 * sc0));
            dp[1] = __bfloat16_as_ushort(__float2bfloat16_rn(s1 * sc1));
        }
    }
}

// 2. Blackwell sm_120a HW cvt.rn.f16x2.e2m1x2 + __hfma2 2-Row/Warp NVFP4 GEMV (1.47x faster cold-L2!)
template <int MAX_M>
__global__ void __launch_bounds__(128) ink_nvfp4_gemv_hw2r(
    const uint16_t* __restrict__ X,
    const uint32_t* __restrict__ qdata,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ row_scales,
    void* __restrict__ Y,
    int M, int N, int K, int out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 4 + warp) * 2;
    if (r0 >= N) return;
    const int r1 = (r0 + 1 < N) ? (r0 + 1) : r0;
    const int nb = K >> 4;

    float a0[MAX_M], a1[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    for (int b = lane; b < nb; b += 32) {
        const uint2 q0 = __ldg(reinterpret_cast<const uint2*>(qdata + static_cast<size_t>(r0) * (K >> 3) + (b << 1)));
        const uint2 q1 = __ldg(reinterpret_cast<const uint2*>(qdata + static_cast<size_t>(r1) * (K >> 3) + (b << 1)));
        const float sf0 = __half2float(__half(__nv_cvt_fp8_to_halfraw(
            static_cast<__nv_fp8_storage_t>(__ldg(scales + static_cast<size_t>(r0) * nb + b)), __NV_E4M3)));
        const float sf1 = __half2float(__half(__nv_cvt_fp8_to_halfraw(
            static_cast<__nv_fp8_storage_t>(__ldg(scales + static_cast<size_t>(r1) * nb + b)), __NV_E4M3)));
        half2 w0[8], w1[8];
        w0[0] = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(q0.x & 0xFFu), __NV_E2M1));
        w0[1] = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((q0.x >> 8) & 0xFFu), __NV_E2M1));
        w0[2] = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((q0.x >> 16) & 0xFFu), __NV_E2M1));
        w0[3] = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((q0.x >> 24) & 0xFFu), __NV_E2M1));
        w0[4] = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(q0.y & 0xFFu), __NV_E2M1));
        w0[5] = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((q0.y >> 8) & 0xFFu), __NV_E2M1));
        w0[6] = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((q0.y >> 16) & 0xFFu), __NV_E2M1));
        w0[7] = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((q0.y >> 24) & 0xFFu), __NV_E2M1));

        w1[0] = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(q1.x & 0xFFu), __NV_E2M1));
        w1[1] = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((q1.x >> 8) & 0xFFu), __NV_E2M1));
        w1[2] = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((q1.x >> 16) & 0xFFu), __NV_E2M1));
        w1[3] = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((q1.x >> 24) & 0xFFu), __NV_E2M1));
        w1[4] = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(q1.y & 0xFFu), __NV_E2M1));
        w1[5] = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((q1.y >> 8) & 0xFFu), __NV_E2M1));
        w1[6] = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((q1.y >> 16) & 0xFFu), __NV_E2M1));
        w1[7] = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((q1.y >> 24) & 0xFFu), __NV_E2M1));

        const int kb = b << 4;
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            const uint4 x0 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + kb);
            const uint4 x1 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + kb + 8);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            half2 hx[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                hx[j]     = __float22half2_rn(__bfloat1622float2(b0[j]));
                hx[j + 4] = __float22half2_rn(__bfloat1622float2(b1[j]));
            }
            half2 p0 = __float2half2_rn(0.0f), p1 = __float2half2_rn(0.0f);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                p0 = __hfma2(hx[j], w0[j], p0);
                p1 = __hfma2(hx[j], w1[j], p1);
            }
            const float2 f0 = __half22float2(p0);
            const float2 f1 = __half22float2(p1);
            a0[m] = fmaf(f0.x + f0.y, sf0, a0[m]);
            a1[m] = fmaf(f1.x + f1.y, sf1, a1[m]);
        }
    }

    const float rs0 = row_scales[r0], rs1 = row_scales[r1];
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
                static_cast<float*>(Y)[static_cast<size_t>(m) * N + r0] = s0 * rs0;
                if (r0 + 1 < N) static_cast<float*>(Y)[static_cast<size_t>(m) * N + r0 + 1] = s1 * rs1;
            } else {
                static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + r0] = __bfloat16_as_ushort(__float2bfloat16_rn(s0 * rs0));
                if (r0 + 1 < N) static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + r0 + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(s1 * rs1));
            }
        }
    }
}

// 3. Vectorized uint4 Markov context projection (replaces scalar stride-32 tf_ink2_dsp_ctx!) + PDL + fused rnn_state zero!
__global__ void __launch_bounds__(256) ink_dsp_ctx_fast(
    const uint16_t* __restrict__ hidden,
    const uint16_t* __restrict__ frnn,
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ bias,
    float* __restrict__ out,
    int rows, int C, int R,
    uint16_t* __restrict__ rnn_state_zero = nullptr
) {
    if (rnn_state_zero && blockIdx.x == 0 && threadIdx.x < R) {
        rnn_state_zero[threadIdx.x] = 0;
    }
    const int o = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (o >= 3 * R) return;
    const uint16_t* w = W + static_cast<size_t>(o) * (2 * R + 2 * C) + 2 * R;
    const float bo = ink_bf(__ldg(bias + o));
    float acc[8] = {};
    float fr_acc = 0.0f;
    ink_pdl_wait();
    for (int k = lane * 8; k < C; k += 256) {
        const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(w + k));
        const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(w + C + k));
        const uint4 fv = __ldg(reinterpret_cast<const uint4*>(frnn + k));
        const __nv_bfloat162* w0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        const __nv_bfloat162* w1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        const __nv_bfloat162* f2 = reinterpret_cast<const __nv_bfloat162*>(&fv);
        float2 wf0[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wf0[j] = __bfloat1622float2(w0[j]);
            const float2 wf1 = __bfloat1622float2(w1[j]);
            const float2 ff = __bfloat1622float2(f2[j]);
            fr_acc = fmaf(wf1.x, ff.x, fr_acc);
            fr_acc = fmaf(wf1.y, ff.y, fr_acc);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r >= rows) break;
            const uint4 hv = *reinterpret_cast<const uint4*>(hidden + static_cast<size_t>(r) * C + k);
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 hf = __bfloat1622float2(h2[j]);
                acc[r] = fmaf(wf0[j].x, hf.x, acc[r]);
                acc[r] = fmaf(wf0[j].y, hf.y, acc[r]);
            }
        }
    }
    const float b_plus_fr = ink_wsum(fr_acc) + bo;
    ink_pdl_trigger();
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r >= rows) break;
        const float s = ink_wsum(acc[r]);
        if (lane == 0) out[static_cast<size_t>(r) * (3 * R) + o] = s + b_plus_fr;
    }
}

// 4. Coalesced uint4 EXACT BF16 Folded Markov Vocab + Multi-Block Top1+Top2 Margin (0 tanhf, 0 d_logits!)
__global__ void __launch_bounds__(256) ink_dsp_vocab_bf16_top1_p1(
    const uint16_t* __restrict__ base,
    const uint16_t* __restrict__ latent,
    const uint16_t* __restrict__ fold_bf16,
    const uint16_t* __restrict__ fbias,
    int nv,
    float* __restrict__ blk_val,
    float* __restrict__ blk_val2,
    int* __restrict__ blk_id
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint4 lv = *reinterpret_cast<const uint4*>(latent + (lane << 3));
    const __nv_bfloat162* l2 = reinterpret_cast<const __nv_bfloat162*>(&lv);
    float2 lf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) lf[j] = __bfloat1622float2(l2[j]);

    float bv = -INFINITY, bv2 = -INFINITY;
    int bi = 0x7fffffff;
    const int stride = gridDim.x * 8;
    for (int v = blockIdx.x * 8 + warp; v < nv; v += stride) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(fold_bf16 + static_cast<size_t>(v) * 256 + (lane << 3)));
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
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
            if (x > bv || (x == bv && v < bi)) {
                bv2 = bv;
                bv = x;
                bi = v;
            } else if (x > bv2) {
                bv2 = x;
            }
        }
    }
    __shared__ float sv[8], sv2[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp] = bv; sv2[warp] = bv2; si[warp] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mv = sv[0], mv2 = sv2[0]; int mi = si[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > mv || (sv[w] == mv && si[w] < mi)) {
                mv2 = fmaxf(mv, sv2[w]);
                mv = sv[w];
                mi = si[w];
            } else {
                mv2 = fmaxf(mv2, sv[w]);
            }
        }
        blk_val[blockIdx.x] = mv;
        blk_val2[blockIdx.x] = mv2;
        blk_id[blockIdx.x] = mi;
    }
}

// 5. Native Blackwell sm_120a MXFP8 (VEC32_UE8M0, 737.6 TFLOPS cublasLt, ZERO post-scale pass!)
__host__ __device__ __forceinline__ size_t ink_sf_idx(int r, int sc, int num_c_tiles) {
    const int tr = r >> 7, tc = sc >> 2;
    const int rr = r & 127;
    const int r32 = rr & 31, sub4 = rr >> 5, c4 = sc & 3;
    return (static_cast<size_t>(tr) * num_c_tiles + tc) * 512 + r32 * 16 + sub4 * 4 + c4;
}
__host__ __device__ __forceinline__ size_t ink_mxfp8_scale_bytes(int rows, int K) {
    const size_t rt = (static_cast<size_t>(rows) + 127) >> 7;
    const size_t ct = ((static_cast<size_t>(K) >> 5) + 3) >> 2;
    return rt * ct * 512;
}

// Vectorized 4-elem/thread BF16 -> MXFP8 + swizzled 128x4 UE8M0 (8 threads/32-elem block, 3.5x faster, 0 log2f, 0 div!)
__global__ void __launch_bounds__(256) ink_quantize_mxfp8_2d(
    const uint16_t* __restrict__ src,
    __nv_fp8_e4m3* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sf,
    int rows, int K
) {
    const int row = blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = tid >> 3;    // 8 threads per 32-elem MXFP8 block
    const int sub = tid & 7;   // 4 contiguous elems per thread
    const int ng = K >> 5;
    if (row >= rows || g >= ng) return;
    const int num_c_tiles = (ng + 3) >> 2;
    const size_t base = static_cast<size_t>(row) * K + (g << 5) + (sub << 2);
    const uint2 xv = *reinterpret_cast<const uint2*>(src + base);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f0 = __bfloat1622float2(x2[0]);
    float2 f1 = __bfloat1622float2(x2[1]);
    float mx = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    uint32_t e = 127u;
    if (mx > 0.0f) {
        const uint32_t u = __float_as_uint(mx * (1.0f / 448.0f));
        const int ex = static_cast<int>((u + 0x7FFFFFu) >> 23);
        e = static_cast<uint32_t>(max(1, min(254, ex)));
    }
    const float inv_sc = __uint_as_float((254u - e) << 23);  // exact 2^(127-e) = 1 / 2^(e-127)!
    if (sub == 0) dst_sf[ink_sf_idx(row, g, num_c_tiles)] = static_cast<uint8_t>(e);
    f0.x *= inv_sc; f0.y *= inv_sc;
    f1.x *= inv_sc; f1.y *= inv_sc;
    const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3));
    *reinterpret_cast<uint32_t*>(dst_fp8 + base) = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
}

// Upgraded uint4 (8 BF16/thread, 4 threads/32-elem block) BF16 -> MXFP8 + swizzled 128x4 UE8M0:
// 2x fewer threads & shfls, 128-bit coalesced reads, 64-bit FP8 writes, AND fills padded tail rows
// [rows .. ((rows+127)&~127)) with scale=127 (1.0f) so universal non-128-aligned M >= 16 cublasLt MXFP8 is 100% safe!
// Launch with Grid: (((K >> 3) + 255) / 256, (rows + 127) & ~127), Block: 256
__global__ void __launch_bounds__(256) ink_quantize_mxfp8_2d_v2(
    const uint16_t* __restrict__ src,
    __nv_fp8_e4m3* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sf,
    int rows, int K
) {
    const int row = blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = tid >> 2;    // 4 threads per 32-elem MXFP8 block
    const int sub = tid & 3;   // 8 contiguous BF16 elems per thread
    const int ng = K >> 5;
    if (g >= ng) return;
    const int num_c_tiles = (ng + 3) >> 2;
    if (row >= rows) {
        if (sub == 0) dst_sf[ink_sf_idx(row, g, num_c_tiles)] = 127u;
        return;
    }
    const size_t base = static_cast<size_t>(row) * K + (g << 5) + (sub << 3);
    const uint4 xv = *reinterpret_cast<const uint4*>(src + base);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f0 = __bfloat1622float2(x2[0]);
    float2 f1 = __bfloat1622float2(x2[1]);
    float2 f2 = __bfloat1622float2(x2[2]);
    float2 f3 = __bfloat1622float2(x2[3]);
    float mx0 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    float mx1 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
    float mx = fmaxf(mx0, mx1);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    uint32_t e = 127u;
    if (mx > 0.0f) {
        const uint32_t u = __float_as_uint(mx * (1.0f / 448.0f));
        const int ex = static_cast<int>((u + 0x7FFFFFu) >> 23);
        e = static_cast<uint32_t>(max(1, min(254, ex)));
    }
    const float inv_sc = __uint_as_float((254u - e) << 23);
    if (sub == 0) dst_sf[ink_sf_idx(row, g, num_c_tiles)] = static_cast<uint8_t>(e);
    f0.x *= inv_sc; f0.y *= inv_sc;
    f1.x *= inv_sc; f1.y *= inv_sc;
    f2.x *= inv_sc; f2.y *= inv_sc;
    f3.x *= inv_sc; f3.y *= inv_sc;
    const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3));
    const uint16_t p2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E4M3));
    const uint16_t p3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f3, __NV_SATFINITE, __NV_E4M3));
    const uint2 out2 = make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                                  static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
    *reinterpret_cast<uint2*>(dst_fp8 + base) = out2;
}

// Unscaled uint4 split for MXFP8 prefill w_fused (8 BF16/thread -> zero scale multiply!)
__global__ void ink_split_qkvrg_vec4(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ Q, uint16_t* __restrict__ K, uint16_t* __restrict__ V,
    uint16_t* __restrict__ R, uint16_t* __restrict__ G, int rows
) {
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) << 3;
    const int r = blockIdx.y;
    if (r >= rows || c >= 15104) return;
    const uint4 sv = __ldcs(reinterpret_cast<const uint4*>(src + static_cast<size_t>(r) * 15104 + c));
    if (c < 6144)       __stcs(reinterpret_cast<uint4*>(Q + static_cast<size_t>(r) * 6144 + c), sv);
    else if (c < 7168)  __stcs(reinterpret_cast<uint4*>(K + static_cast<size_t>(r) * 1024 + (c - 6144)), sv);
    else if (c < 8192)  __stcs(reinterpret_cast<uint4*>(V + static_cast<size_t>(r) * 1024 + (c - 7168)), sv);
    else if (c < 8960)  __stcs(reinterpret_cast<uint4*>(R + static_cast<size_t>(r) * 768 + (c - 8192)), sv);
    else                __stcs(reinterpret_cast<uint4*>(G + static_cast<size_t>(r) * 6144 + (c - 8960)), sv);
}

__global__ void ink_split_qrg_vec4(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ Q, uint16_t* __restrict__ R, uint16_t* __restrict__ G, int rows
) {
    const int c = (blockIdx.x * blockDim.x + threadIdx.x) << 3;
    const int r = blockIdx.y;
    if (r >= rows || c >= 13056) return;
    const uint4 sv = __ldcs(reinterpret_cast<const uint4*>(src + static_cast<size_t>(r) * 13056 + c));
    if (c < 6144)       __stcs(reinterpret_cast<uint4*>(Q + static_cast<size_t>(r) * 6144 + c), sv);
    else if (c < 6912)  __stcs(reinterpret_cast<uint4*>(R + static_cast<size_t>(r) * 768 + (c - 6144)), sv);
    else                __stcs(reinterpret_cast<uint4*>(G + static_cast<size_t>(r) * 6144 + (c - 6912)), sv);
}

// MXFP8 -> BF16 dequant for fallback M (8 < M < 64 or odd M)
__global__ void ink_dequant_mxfp8_to_bf16(
    const __nv_fp8_e4m3* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_sf,
    uint16_t* __restrict__ W_bf16,
    int N, int K
) {
    const int row = blockIdx.x;
    const int idx = blockIdx.y * blockDim.x + threadIdx.x;
    const int total_blks = K >> 3;
    if (row >= N || idx >= total_blks) return;
    const int g = idx >> 2;
    const int num_c_tiles = ((K >> 5) + 3) >> 2;
    const float sc = __uint_as_float(static_cast<uint32_t>(__ldg(W_sf + ink_sf_idx(row, g, num_c_tiles))) << 23);
    const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(W_fp8 + static_cast<size_t>(row) * K + (idx << 3)));
    const uint16_t* fp8x2 = reinterpret_cast<const uint16_t*>(&w2);
    __nv_bfloat162 out2[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(fp8x2[j]), __NV_E4M3)));
        f.x *= sc; f.y *= sc;
        out2[j] = __float22bfloat162_rn(f);
    }
    *reinterpret_cast<uint4*>(W_bf16 + static_cast<size_t>(row) * K + (idx << 3)) = *reinterpret_cast<const uint4*>(out2);
}

// MXFP8 Decode GEMV: 1-row/warp (M=1) and 2-row/warp (M=2..8)! Every lane's 16 weights sit in 1 UE8M0 block (g=k>>5)!
template <int MAX_M>
__global__ void __launch_bounds__(128) ink_mxfp8_gemv_1r(
    const uint16_t* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ W_sf,
    void* __restrict__ Y,
    int M, int N, int K, int out_f32
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= N) return;
    const int num_c_tiles = ((K >> 5) + 3) >> 2;
    const __nv_fp8_e4m3* wrow = W + static_cast<size_t>(row) * K;
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int k = lane * 16; k < K; k += 512) {
        const float sc = __uint_as_float(static_cast<uint32_t>(__ldg(W_sf + ink_sf_idx(row, k >> 5, num_c_tiles))) << 23);
        const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(wrow + k));
        const uint16_t* fp = reinterpret_cast<const uint16_t*>(&w4);
        float2 w2[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            w2[j] = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(fp[j]), __NV_E4M3)));
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m >= M) break;
            const uint4 xv0 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k);
            const uint4 xv1 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + k + 8);
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            float ba = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f0 = __bfloat1622float2(x0[j]);
                const float2 f1 = __bfloat1622float2(x1[j]);
                ba = fmaf(f0.x, w2[j].x, ba); ba = fmaf(f0.y, w2[j].y, ba);
                ba = fmaf(f1.x, w2[j + 4].x, ba); ba = fmaf(f1.y, w2[j + 4].y, ba);
            }
            acc[m] = fmaf(ba, sc, acc[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float s = ink_wsum(acc[m]);
        if (lane == 0) {
            if (out_f32) static_cast<float*>(Y)[static_cast<size_t>(m) * N + row] = s;
            else static_cast<uint16_t*>(Y)[static_cast<size_t>(m) * N + row] = __bfloat16_as_ushort(__float2bfloat16_rn(s));
        }
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128) ink_mxfp8_gemv_2r(
    const uint16_t* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ W_sf,
    void* __restrict__ Y,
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
    float a0[MAX_M], a1[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    for (int k = lane * 16; k < K; k += 512) {
        const int g = k >> 5;
        const float sc0 = __uint_as_float(static_cast<uint32_t>(__ldg(W_sf + ink_sf_idx(r0, g, num_c_tiles))) << 23);
        const float sc1 = __uint_as_float(static_cast<uint32_t>(__ldg(W_sf + ink_sf_idx(r1, g, num_c_tiles))) << 23);
        const uint4 w4_0 = __ldg(reinterpret_cast<const uint4*>(wr0 + k));
        const uint4 w4_1 = __ldg(reinterpret_cast<const uint4*>(wr1 + k));
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&w4_0);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&w4_1);
        half2 h0[8], h1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            h0[j] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p0[j]), __NV_E4M3));
            h1[j] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p1[j]), __NV_E4M3));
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
                const float2 w0a = __half22float2(h0[j]), w0b = __half22float2(h0[j + 4]);
                const float2 w1a = __half22float2(h1[j]), w1b = __half22float2(h1[j + 4]);
                b0 = fmaf(fx0.x, w0a.x, b0); b0 = fmaf(fx0.y, w0a.y, b0);
                b0 = fmaf(fx1.x, w0b.x, b0); b0 = fmaf(fx1.y, w0b.y, b0);
                b1 = fmaf(fx0.x, w1a.x, b1); b1 = fmaf(fx0.y, w1a.y, b1);
                b1 = fmaf(fx1.x, w1b.x, b1); b1 = fmaf(fx1.y, w1b.y, b1);
            }
            a0[m] = fmaf(b0, sc0, a0[m]);
            a1[m] = fmaf(b1, sc1, a1[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float s0 = ink_wsum(a0[m]), s1 = ink_wsum(a1[m]);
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

template <int MAX_M, bool LOCAL_QKV>
__global__ void __launch_bounds__(128) ink_mxfp8_gemv_split_2r(
    const uint16_t* __restrict__ X,
    const __nv_fp8_e4m3* __restrict__ W,
    const uint8_t* __restrict__ W_sf,
    uint16_t* __restrict__ Q,
    uint16_t* __restrict__ K_out,
    uint16_t* __restrict__ V_out,
    uint16_t* __restrict__ R_out,
    uint16_t* __restrict__ G_out,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * 4 + warp) * 2;
    if (r0 >= N) return;
    const int num_c_tiles = ((K >> 5) + 3) >> 2;
    const __nv_fp8_e4m3* wr0 = W + static_cast<size_t>(r0) * K;
    const __nv_fp8_e4m3* wr1 = W + static_cast<size_t>(r0 + 1) * K;
    float a0[MAX_M], a1[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    for (int k = lane * 16; k < K; k += 512) {
        const int g = k >> 5;
        const float sc0 = __uint_as_float(static_cast<uint32_t>(__ldg(W_sf + ink_sf_idx(r0, g, num_c_tiles))) << 23);
        const float sc1 = __uint_as_float(static_cast<uint32_t>(__ldg(W_sf + ink_sf_idx(r0 + 1, g, num_c_tiles))) << 23);
        const uint4 w4_0 = __ldg(reinterpret_cast<const uint4*>(wr0 + k));
        const uint4 w4_1 = __ldg(reinterpret_cast<const uint4*>(wr1 + k));
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&w4_0);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&w4_1);
        half2 h0[8], h1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            h0[j] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p0[j]), __NV_E4M3));
            h1[j] = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p1[j]), __NV_E4M3));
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
                const float2 w0a = __half22float2(h0[j]), w0b = __half22float2(h0[j + 4]);
                const float2 w1a = __half22float2(h1[j]), w1b = __half22float2(h1[j + 4]);
                b0 = fmaf(fx0.x, w0a.x, b0); b0 = fmaf(fx0.y, w0a.y, b0);
                b0 = fmaf(fx1.x, w0b.x, b0); b0 = fmaf(fx1.y, w0b.y, b0);
                b1 = fmaf(fx0.x, w1a.x, b1); b1 = fmaf(fx0.y, w1a.y, b1);
                b1 = fmaf(fx1.x, w1b.x, b1); b1 = fmaf(fx1.y, w1b.y, b1);
            }
            a0[m] = fmaf(b0, sc0, a0[m]);
            a1[m] = fmaf(b1, sc1, a1[m]);
        }
    }

    uint16_t* dst_base;
    int dst_stride, dst_col;
    if constexpr (LOCAL_QKV) {
        if (r0 < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = r0; }
        else if (r0 < 7168)  { dst_base = K_out; dst_stride = 1024; dst_col = r0 - 6144; }
        else if (r0 < 8192)  { dst_base = V_out; dst_stride = 1024; dst_col = r0 - 7168; }
        else if (r0 < 8960)  { dst_base = R_out; dst_stride = 768;  dst_col = r0 - 8192; }
        else                 { dst_base = G_out; dst_stride = 6144; dst_col = r0 - 8960; }
    } else {
        if (r0 < 6144)       { dst_base = Q;     dst_stride = 6144; dst_col = r0; }
        else if (r0 < 6912)  { dst_base = R_out; dst_stride = 768;  dst_col = r0 - 6144; }
        else                 { dst_base = G_out; dst_stride = 6144; dst_col = r0 - 6912; }
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m >= M) break;
        float s0 = ink_wsum(a0[m]), s1 = ink_wsum(a1[m]);
        if (lane == 0) {
            uint16_t* dp = dst_base + static_cast<size_t>(m) * dst_stride + dst_col;
            dp[0] = __bfloat16_as_ushort(__float2bfloat16_rn(s0));
            dp[1] = __bfloat16_as_ushort(__float2bfloat16_rn(s1));
        }
    }
}

// =================================================================================================
// Native StepFun B5 (L30..35) Pass-1 KV Read-Only Loop Kernels
//   1. ink_b5_halt_and_carry_in          : Fused single-read RMSNorm carry-in + halt MLP -> p_loop
//   2. ink_b5_blend_out                  : Per-channel tanh(alpha_out) blend (0-diff at alpha_out=0!)
//   3. ink_conv_static_pass2_ro          : Read-only Pass-2 static sconv(k=4) (0 state mutation!)
//   4. ink_conv_static_pass2_ro_batched  : Multi-slot read-only Pass-2 static sconv(k=4)
//   5. ink_prep_q_only                   : Q+Rel L2-clip & optional global tau (0 KV/DSA writes!)
//   6. ink_f32_to_bf16                   : Chunked prefill Pass-1 mlp_out snapshot helper
// =================================================================================================

__global__ void __launch_bounds__(256) ink_b5_halt_and_carry_in(
    const uint16_t* __restrict__ h1,           // [rows, H] BF16 (Pass-1 B5 output)
    const uint16_t* __restrict__ step_embed,   // [H] BF16
    const uint16_t* __restrict__ carry_norm_w, // [H] BF16
    const uint16_t* __restrict__ halt_norm_w,  // [H] BF16
    const uint16_t* __restrict__ halt_w1,      // [halt_h, H] BF16
    const uint16_t* __restrict__ halt_b1,      // [halt_h] BF16
    const uint16_t* __restrict__ halt_w2,      // [halt_h] BF16
    const uint16_t* __restrict__ halt_b2,      // [1] BF16
    uint16_t* __restrict__ h_in_2,             // [rows, H] BF16 (Pass-2 entry state)
    float* __restrict__ d_p_loop,              // [rows] F32
    float* __restrict__ d_p_loop_mapped,       // optional [rows] F32 mapped host ptr
    int H,
    int halt_h,
    float eps
) {
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(H);

    __shared__ float s_red[8];
    __shared__ alignas(16) uint16_t s_x[4608];

    // 1. Single-pass RMS reduction of h1[r, :]
    float ss = 0.0f;
    for (int c = tid; c < H; c += 256) {
        const float v = ink_bf(h1[row_off + c]);
        ss = fmaf(v, v, ss);
    }
    ss = ink_wsum(ss);
    if (lane == 0) s_red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float rms = s_red[0];

    // 2. Write Pass-2 carry-in AND stage BF16-rounded halt RMSNorm input into SMEM
    for (int c = tid; c < H; c += 256) {
        const float v = ink_bf(h1[row_off + c]);
        const float carry_val = v * rms * ink_bf(carry_norm_w[c]) + ink_bf(step_embed[c]);
        h_in_2[row_off + c] = __bfloat16_as_ushort(__float2bfloat16_rn(carry_val));
        const float halt_val = v * rms * ink_bf(halt_norm_w[c]);
        s_x[c] = __bfloat16_as_ushort(__float2bfloat16_rn(halt_val));
    }
    __syncthreads();

    // 3. Two-layer SiLU halt MLP -> sigmoid(logit)
    float local_logit = 0.0f;
    const bool vec8_ok = ((H & 7) == 0);
    for (int k = warp; k < halt_h; k += 8) {
        const uint16_t* w1_row = halt_w1 + static_cast<size_t>(k) * static_cast<size_t>(H);
        float dot = 0.0f;
        if (vec8_ok && ((reinterpret_cast<uintptr_t>(w1_row) & 15u) == 0u)) {
            const int h8 = H >> 3;
            for (int i = lane; i < h8; i += 32) {
                const uint4 xv = *reinterpret_cast<const uint4*>(s_x + (i << 3));
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w1_row + (i << 3)));
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 xf = __bfloat1622float2(x2[q]);
                    const float2 wf = __bfloat1622float2(w2[q]);
                    dot = fmaf(xf.x, wf.x, dot);
                    dot = fmaf(xf.y, wf.y, dot);
                }
            }
        } else {
            for (int c = lane; c < H; c += 32) {
                dot = fmaf(ink_bf(s_x[c]), ink_bf(w1_row[c]), dot);
            }
        }
        dot = ink_wsum(dot);
        if (lane == 0) {
            const float z = dot + ink_bf(halt_b1[k]);
            const float u = z / (1.0f + expf(-z));
            local_logit = fmaf(u, ink_bf(halt_w2[k]), local_logit);
        }
    }
    if (lane == 0) s_red[warp] = local_logit;
    __syncthreads();
    if (tid == 0) {
        float logit = ink_bf(halt_b2[0]);
#pragma unroll
        for (int w = 0; w < 8; ++w) logit += s_red[w];
        const float p = 1.0f / (1.0f + expf(-logit));
        d_p_loop[r] = p;
        if (d_p_loop_mapped) d_p_loop_mapped[r] = p;
    }
}

// Multi-CTA Split-K QKPV variant of ink_b5_halt_and_carry_in for small-batch decode (M=1..16):
// Splits halt_w1 across SP=16 CTAs per row -> 16x SM parallelism (87 us -> ~10 us directly off L35 critical path!).
// Uses unused tail of d_p_loop (offset 64) and d_qkpv_counts[0..rows-1] (0 extra VRAM, deterministic order!).
template <int SP = 16>
__global__ void __launch_bounds__(256) ink_b5_halt_and_carry_in_split(
    const uint16_t* __restrict__ h1,           // [rows, H] BF16
    const uint16_t* __restrict__ step_embed,   // [H] BF16
    const uint16_t* __restrict__ carry_norm_w, // [H] BF16
    const uint16_t* __restrict__ halt_norm_w,  // [H] BF16
    const uint16_t* __restrict__ halt_w1,      // [halt_h, H] BF16
    const uint16_t* __restrict__ halt_b1,      // [halt_h] BF16
    const uint16_t* __restrict__ halt_w2,      // [halt_h] BF16
    const uint16_t* __restrict__ halt_b2,      // [1] BF16
    uint16_t* __restrict__ h_in_2,             // [rows, H] BF16
    float* __restrict__ d_p_loop,              // [rows_cap] F32 (tail +64 used as [rows, SP] partial logits)
    float* __restrict__ d_p_loop_mapped,       // optional [rows] F32 mapped host ptr
    unsigned int* __restrict__ counts,         // [rows], zeroed before & left zeroed after!
    int H,
    int halt_h,
    float eps
) {
    const int r = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(H);

    __shared__ float s_red[8];
    __shared__ alignas(16) uint16_t s_x[4608];
    __shared__ int is_last;

    ink_pdl_wait();
    float ss = 0.0f;
    for (int c = tid; c < H; c += 256) {
        const float v = ink_bf(h1[row_off + c]);
        ss = fmaf(v, v, ss);
    }
    ss = ink_wsum(ss);
    if (lane == 0) s_red[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float rms = s_red[0];

    if (sp == 0) {
        for (int c = tid; c < H; c += 256) {
            const float v = ink_bf(h1[row_off + c]);
            const float carry_val = v * rms * ink_bf(__ldg(carry_norm_w + c)) + ink_bf(__ldg(step_embed + c));
            h_in_2[row_off + c] = __bfloat16_as_ushort(__float2bfloat16_rn(carry_val));
            const float halt_val = v * rms * ink_bf(__ldg(halt_norm_w + c));
            s_x[c] = __bfloat16_as_ushort(__float2bfloat16_rn(halt_val));
        }
    } else {
        for (int c = tid; c < H; c += 256) {
            const float v = ink_bf(h1[row_off + c]);
            const float halt_val = v * rms * ink_bf(__ldg(halt_norm_w + c));
            s_x[c] = __bfloat16_as_ushort(__float2bfloat16_rn(halt_val));
        }
    }
    __syncthreads();

    const int k_chunk = (halt_h + SP - 1) / SP;
    const int k_lo = sp * k_chunk;
    const int k_hi = min(halt_h, k_lo + k_chunk);

    float local_logit = 0.0f;
    const bool vec8_ok = ((H & 7) == 0);
    for (int k = k_lo + warp; k < k_hi; k += 8) {
        const uint16_t* w1_row = halt_w1 + static_cast<size_t>(k) * static_cast<size_t>(H);
        float dot = 0.0f;
        if (vec8_ok && ((reinterpret_cast<uintptr_t>(w1_row) & 15u) == 0u)) {
            const int h8 = H >> 3;
            for (int i = lane; i < h8; i += 32) {
                const uint4 xv = *reinterpret_cast<const uint4*>(s_x + (i << 3));
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w1_row + (i << 3)));
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 xf = __bfloat1622float2(x2[q]);
                    const float2 wf = __bfloat1622float2(w2[q]);
                    dot = fmaf(xf.x, wf.x, dot);
                    dot = fmaf(xf.y, wf.y, dot);
                }
            }
        } else {
            for (int c = lane; c < H; c += 32) {
                dot = fmaf(ink_bf(s_x[c]), ink_bf(w1_row[c]), dot);
            }
        }
        dot = ink_wsum(dot);
        if (lane == 0) {
            const float z = dot + ink_bf(__ldg(halt_b1 + k));
            const float u = z / (1.0f + expf(-z));
            local_logit = fmaf(u, ink_bf(__ldg(halt_w2 + k)), local_logit);
        }
    }
    if (lane == 0) s_red[warp] = local_logit;
    __syncthreads();

    float* part_logits = d_p_loop + 64;
    if (tid == 0) {
        float sp_tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sp_tot += s_red[w];
        part_logits[r * SP + sp] = sp_tot;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        unsigned int done = atomicAdd(&counts[r], 1u) + 1u;
        is_last = (done == static_cast<unsigned int>(SP)) ? 1 : 0;
        if (is_last) counts[r] = 0u;
    }
    __syncthreads();
    if (!is_last) return;

    ink_pdl_trigger();
    if (tid == 0) {
        float logit = ink_bf(__ldg(halt_b2));
#pragma unroll
        for (int s = 0; s < SP; ++s) logit += __ldcg(&part_logits[r * SP + s]);
        const float p = 1.0f / (1.0f + expf(-logit));
        d_p_loop[r] = p;
        if (d_p_loop_mapped) d_p_loop_mapped[r] = p;
    }
}

__global__ void __launch_bounds__(256) ink_b5_blend_out(
    const uint16_t* __restrict__ h_p1,      // [rows, H] BF16
    uint16_t* __restrict__ d_p,             // [rows, H] BF16 (h_2 in -> h_final out)
    const uint16_t* __restrict__ alpha_out, // [H] BF16
    const float* __restrict__ d_p_loop,     // [rows] F32
    const uint8_t* __restrict__ d_action,   // [rows] U8 (used when mode == 2)
    float tau_halt,
    int mode,                               // 0=tau_halt adaptive, 1=prefill_t2 (gate=1), 2=discrete action
    int rows,
    int H
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (c >= H || r >= rows) return;

    float gate_row = 0.0f;
    if (mode == 1) {
        gate_row = 1.0f;
    } else if (mode == 2) {
        gate_row = (d_action && d_action[r] != 0) ? 1.0f : 0.0f;
    } else if (mode == 3) {
        const uint8_t a = d_action ? d_action[r] : 0u;
        gate_row = (a == 2u) ? 1.0f : ((a == 1u) ? d_p_loop[r] : 0.0f);
    } else {
        const float p = d_p_loop[r];
        gate_row = (p >= tau_halt) ? p : 0.0f;
    }

    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(H) + static_cast<size_t>(c);
    const float g = gate_row * tanhf(ink_bf(alpha_out[c]));
    if (g == 0.0f) {
        d_p[idx] = h_p1[idx];
        return;
    }
    const float h1 = ink_bf(h_p1[idx]);
    const float h2 = ink_bf(d_p[idx]);
    d_p[idx] = __bfloat16_as_ushort(__float2bfloat16_rn(fmaf(g, h2 - h1, h1)));
}

// Sparse active-row Pass-2 compaction helpers (100% bit-exact to dense Pass-2; skips halted MTP draft rows!)
__global__ void __launch_bounds__(256) ink_b5_save_blocks(
    const uint16_t* __restrict__ d_blocks,     // [>=5, block_row_stride, H]
    const float* __restrict__ d_block_rrs,     // optional [>=5, block_row_stride]
    const uint16_t* __restrict__ d_p,          // [orig_rows, H]
    uint16_t* __restrict__ d_saved_blocks,     // [5, max_compact, H]
    float* __restrict__ d_saved_rrs,           // [5, max_compact]
    uint16_t* __restrict__ d_p2_tmp,           // [max_compact, H]
    int orig_rows,
    int block_row_stride,
    int max_compact,
    int H
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int slot = static_cast<int>(blockIdx.z);  // 0..4 = blocks[0..4], 5 = d_p
    if (c >= H || r >= orig_rows) return;
    if (slot < 5) {
        d_saved_blocks[(static_cast<size_t>(slot) * max_compact + r) * H + c] =
            d_blocks[(static_cast<size_t>(slot) * block_row_stride + r) * H + c];
        if (c == 0 && d_block_rrs != nullptr) {
            d_saved_rrs[static_cast<size_t>(slot) * max_compact + r] =
                d_block_rrs[static_cast<size_t>(slot) * block_row_stride + r];
        }
    } else {
        d_p2_tmp[static_cast<size_t>(r) * H + c] = d_p[static_cast<size_t>(r) * H + c];
    }
}

__global__ void __launch_bounds__(256) ink_b5_gather_compact(
    const uint16_t* __restrict__ d_saved_blocks, // [5, max_compact, H]
    const float* __restrict__ d_saved_rrs,       // [5, max_compact]
    const uint16_t* __restrict__ d_p2_tmp,       // [max_compact, H]
    uint16_t* __restrict__ d_blocks,             // [>=5, block_row_stride, H]
    float* __restrict__ d_block_rrs,             // optional [>=5, block_row_stride]
    uint16_t* __restrict__ d_p,                  // [k, H]
    const int4* __restrict__ sparse_rows,        // [k] {orig_r, orig_seg_r0, orig_slot, 0}
    int k,
    int block_row_stride,
    int max_compact,
    int H
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int j = static_cast<int>(blockIdx.y);
    const int slot = static_cast<int>(blockIdx.z);  // 0..4 = blocks[0..4], 5 = d_p
    if (c >= H || j >= k) return;
    const int orig_r = sparse_rows[j].x;
    if (slot < 5) {
        d_blocks[(static_cast<size_t>(slot) * block_row_stride + j) * H + c] =
            d_saved_blocks[(static_cast<size_t>(slot) * max_compact + orig_r) * H + c];
        if (c == 0 && d_block_rrs != nullptr) {
            d_block_rrs[static_cast<size_t>(slot) * block_row_stride + j] =
                d_saved_rrs[static_cast<size_t>(slot) * max_compact + orig_r];
        }
    } else {
        d_p[static_cast<size_t>(j) * H + c] = d_p2_tmp[static_cast<size_t>(orig_r) * H + c];
    }
}

__global__ void __launch_bounds__(256) ink_b5_restore_blocks_and_copy_p2(
    const uint16_t* __restrict__ d_saved_blocks, // [5, max_compact, H]
    const float* __restrict__ d_saved_rrs,       // [5, max_compact]
    const uint16_t* __restrict__ d_p,            // [k, H] compacted Pass-2 output
    uint16_t* __restrict__ d_blocks,             // [>=5, block_row_stride, H]
    float* __restrict__ d_block_rrs,             // optional [>=5, block_row_stride]
    uint16_t* __restrict__ d_p2_tmp,             // [k, H] copy of Pass-2 output before scatter
    int orig_rows,
    int k,
    int block_row_stride,
    int max_compact,
    int H
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int slot = static_cast<int>(blockIdx.z);  // 0..4 = blocks[0..4], 5 = d_p -> d_p2_tmp
    if (c >= H) return;
    if (slot < 5) {
        if (r >= orig_rows) return;
        d_blocks[(static_cast<size_t>(slot) * block_row_stride + r) * H + c] =
            d_saved_blocks[(static_cast<size_t>(slot) * max_compact + r) * H + c];
        if (c == 0 && d_block_rrs != nullptr) {
            d_block_rrs[static_cast<size_t>(slot) * block_row_stride + r] =
                d_saved_rrs[static_cast<size_t>(slot) * max_compact + r];
        }
    } else {
        if (r >= k) return;
        d_p2_tmp[static_cast<size_t>(r) * H + c] = d_p[static_cast<size_t>(r) * H + c];
    }
}

__global__ void __launch_bounds__(256) ink_b5_scatter_blend_out(
    const uint16_t* __restrict__ h_p1,        // [orig_rows, H] BF16
    const uint16_t* __restrict__ p2_compact,  // [k, H] BF16 (compacted Pass-2 outputs)
    uint16_t* __restrict__ d_p,               // [orig_rows, H] BF16 (pre-initialized to h_p1)
    const uint16_t* __restrict__ alpha_out,   // [H] BF16
    const float* __restrict__ d_p_loop,       // [orig_rows] F32
    const uint8_t* __restrict__ d_action,     // [orig_rows] U8 (used when mode == 2)
    const int4* __restrict__ sparse_rows,     // [k] {orig_r, orig_seg_r0, orig_slot, 0}
    float tau_halt,
    int mode,
    int k,
    int H
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int j = static_cast<int>(blockIdx.y);
    if (c >= H || j >= k) return;
    const int r = sparse_rows[j].x;

    float gate_row = 0.0f;
    if (mode == 1) {
        gate_row = 1.0f;
    } else if (mode == 2) {
        gate_row = (d_action && d_action[r] != 0) ? 1.0f : 0.0f;
    } else if (mode == 3) {
        const uint8_t a = d_action ? d_action[r] : 0u;
        gate_row = (a == 2u) ? 1.0f : ((a == 1u) ? d_p_loop[r] : 0.0f);
    } else {
        const float p = d_p_loop[r];
        gate_row = (p >= tau_halt) ? p : 0.0f;
    }

    const size_t dst_idx = static_cast<size_t>(r) * static_cast<size_t>(H) + static_cast<size_t>(c);
    const float g = gate_row * tanhf(ink_bf(alpha_out[c]));
    if (g == 0.0f) {
        d_p[dst_idx] = h_p1[dst_idx];
        return;
    }
    const float h1 = ink_bf(h_p1[dst_idx]);
    const float h2 = ink_bf(p2_compact[static_cast<size_t>(j) * static_cast<size_t>(H) + static_cast<size_t>(c)]);
    d_p[dst_idx] = __bfloat16_as_ushort(__float2bfloat16_rn(fmaf(g, h2 - h1, h1)));
}

// Sparse-row Read-Only Pass-2 static short causal conv(k=4): 100% bit-exact to dense Pass-2 ro sconv!
template <bool X_BF16, int MODE>
__global__ void __launch_bounds__(256) ink_conv_static_pass2_ro_sparse(
    const void* __restrict__ x2_ptr,           // [k, C] compacted Pass-2 input
    const float* __restrict__ state_pre_base,  // [B_max, 3, C] F32
    const uint16_t* __restrict__ p1_src,       // [orig_rows, C] BF16 (Pass-1 chunk input)
    const uint16_t* __restrict__ w_ptr,        // [C, 4] BF16
    const uint16_t* __restrict__ base,         // [k, C] BF16 (or nullptr)
    float* __restrict__ resid,                 // [k, C] F32
    uint16_t* __restrict__ out,                // [k, C] BF16
    const int4* __restrict__ sparse_rows,      // [k] {orig_r, orig_seg_r0, orig_slot, 0}
    long long state_stride,                    // = 3 * C
    int round_in,
    int C,
    int k
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int j = static_cast<int>(blockIdx.y);
    if (c >= C || j >= k) return;

    const int4 info = sparse_rows[j];
    const int orig_r = info.x;
    const int seg_r0 = info.y;
    const int sl = info.z;
    const int lt = orig_r - seg_r0;
    const float* state_pre = state_pre_base + static_cast<size_t>(sl) * static_cast<size_t>(state_stride);

    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w_ptr + static_cast<size_t>(c) * 4));
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 wf0 = __bfloat1622float2(w2[0]);
    const float2 wf1 = __bfloat1622float2(w2[1]);
    const float w0 = wf0.x, w1 = wf0.y, w2f = wf1.x, w3 = wf1.y;

    auto read_p1 = [&](int t) -> float {
        if (t < 0) return state_pre[static_cast<size_t>(t + 3) * C + c];
        return ink_bf(p1_src[static_cast<size_t>(seg_r0 + t) * C + c]);
    };

    const size_t at = static_cast<size_t>(j) * C + c;
    float x = 0.0f;
    if constexpr (X_BF16) {
        x = ink_bf(static_cast<const uint16_t*>(x2_ptr)[at]);
    } else {
        const float xv = static_cast<const float*>(x2_ptr)[at];
        x = round_in ? ink_bfr(xv) : xv;
    }

    const float h0 = read_p1(lt - 3);
    const float h1 = read_p1(lt - 2);
    const float h2 = read_p1(lt - 1);
    float y = w0 * h0 + w1 * h1;
    y += w2f * h2;
    y += w3 * x;
    y = (y + x) / 2.2360679774997896f;
    if constexpr (MODE == 0) {
        out[at] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
    } else if constexpr (MODE == 1) {
        resid[at] = (base ? ink_bf(base[at]) : 0.0f) + ink_bfr(y);
    } else {
        out[at] = __bfloat16_as_ushort(__float2bfloat16_rn(resid[at] + ink_bfr(y)));
    }
}

// Read-only Pass-2 static short causal conv(k=4): reads frozen Pass-1 history (state_pre + p1_src),
// combines with Pass-2 x2_ptr, and NEVER mutates d_conv_a / d_conv_m!
template <bool X_BF16, int MODE, bool HAS_SH_ADD = false>
__global__ void __launch_bounds__(256) ink_conv_static_pass2_ro(
    const void* __restrict__ x2_ptr,
    const float* __restrict__ state_pre,    // [3, C] F32 (pre-step Pass-1 conv state)
    const uint16_t* __restrict__ p1_src,    // [rows, C] BF16 (Pass-1 chunk input; unused when rows == 1)
    const uint16_t* __restrict__ w_ptr,     // [C, 4] BF16
    const uint16_t* __restrict__ base,
    float* __restrict__ resid,
    uint16_t* __restrict__ out,
    int round_in,
    int C,
    int rows,
    const uint16_t* __restrict__ sh_add = nullptr
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int r0 = static_cast<int>(blockIdx.z) * 32;
    if (c >= C || r0 >= rows) return;

    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w_ptr + static_cast<size_t>(c) * 4));
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 wf0 = __bfloat1622float2(w2[0]);
    const float2 wf1 = __bfloat1622float2(w2[1]);
    const float w0 = wf0.x, w1 = wf0.y, w2f = wf1.x, w3 = wf1.y;

    auto read_x2 = [&](int t) -> float {
        const size_t at = static_cast<size_t>(t) * C + c;
        if constexpr (X_BF16) {
            return ink_bf(static_cast<const uint16_t*>(x2_ptr)[at]);
        } else {
            float xv = static_cast<const float*>(x2_ptr)[at];
            if constexpr (HAS_SH_ADD) {
                xv += ink_bf(sh_add[at]);
            }
            return round_in ? ink_bfr(xv) : xv;
        }
    };
    auto read_p1 = [&](int t) -> float {
        if (t < 0) return state_pre[static_cast<size_t>(t + 3) * C + c];
        return ink_bf(p1_src[static_cast<size_t>(t) * C + c]);
    };

    const int t1 = min(rows, r0 + 32);
    float h0 = read_p1(r0 - 3);
    float h1 = read_p1(r0 - 2);
    float h2 = read_p1(r0 - 1);

    for (int t = r0; t < t1; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        const float x = read_x2(t);
        float y = w0 * h0 + w1 * h1;
        y += w2f * h2;
        y += w3 * x;
        y = (y + x) / 2.2360679774997896f;
        if constexpr (MODE == 0) {
            out[at] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
        } else if constexpr (MODE == 1) {
            resid[at] = (base ? ink_bf(base[at]) : 0.0f) + ink_bfr(y);
        } else {
            out[at] = __bfloat16_as_ushort(__float2bfloat16_rn(resid[at] + ink_bfr(y)));
        }
        if (t + 1 < t1) {
            h0 = h1;
            h1 = h2;
            h2 = read_p1(t);
        }
    }
}

template <bool X_BF16, int MODE>
__global__ void __launch_bounds__(256) ink_conv_static_pass2_ro_batched(
    const void* __restrict__ x2_ptr,
    const float* __restrict__ state_pre_base,  // [B_max, 3, C] F32
    const uint16_t* __restrict__ p1_src,       // [rows, C] BF16
    const uint16_t* __restrict__ w_ptr,        // [C, 4] BF16
    const uint16_t* __restrict__ base,
    float* __restrict__ resid,
    uint16_t* __restrict__ out,
    const int4* __restrict__ segs,             // {row0, n_rows, slot_id, pos0}
    long long state_stride,                    // = 3 * C
    int round_in,
    int C
) {
    const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int4 sg = segs[blockIdx.y];
    const int r0 = static_cast<int>(blockIdx.z) * 32;
    if (c >= C || r0 >= sg.y) return;

    const float* state_pre = state_pre_base + static_cast<size_t>(sg.z) * static_cast<size_t>(state_stride);

    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w_ptr + static_cast<size_t>(c) * 4));
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 wf0 = __bfloat1622float2(w2[0]);
    const float2 wf1 = __bfloat1622float2(w2[1]);
    const float w0 = wf0.x, w1 = wf0.y, w2f = wf1.x, w3 = wf1.y;

    auto read_x2 = [&](int gt) -> float {
        const size_t at = static_cast<size_t>(gt) * C + c;
        if constexpr (X_BF16) {
            return ink_bf(static_cast<const uint16_t*>(x2_ptr)[at]);
        } else {
            const float xv = static_cast<const float*>(x2_ptr)[at];
            return round_in ? ink_bfr(xv) : xv;
        }
    };
    auto read_p1 = [&](int lt) -> float {
        if (lt < 0) return state_pre[static_cast<size_t>(lt + 3) * C + c];
        return ink_bf(p1_src[static_cast<size_t>(sg.x + lt) * C + c]);
    };

    const int lt1 = min(sg.y, r0 + 32);
    float h0 = read_p1(r0 - 3);
    float h1 = read_p1(r0 - 2);
    float h2 = read_p1(r0 - 1);

    for (int lt = r0; lt < lt1; ++lt) {
        const int gt = sg.x + lt;
        const size_t at = static_cast<size_t>(gt) * C + c;
        const float x = read_x2(gt);
        float y = w0 * h0 + w1 * h1;
        y += w2f * h2;
        y += w3 * x;
        y = (y + x) / 2.2360679774997896f;
        if constexpr (MODE == 0) {
            out[at] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
        } else if constexpr (MODE == 1) {
            resid[at] = (base ? ink_bf(base[at]) : 0.0f) + ink_bfr(y);
        } else {
            out[at] = __bfloat16_as_ushort(__float2bfloat16_rn(resid[at] + ink_bfr(y)));
        }
        if (lt + 1 < lt1) {
            h0 = h1;
            h1 = h2;
            h2 = read_p1(lt);
        }
    }
}

// Q + Rel L2-clip & optional global log-scaling ONLY (ZERO KV / DSA key writes!)
__global__ void __launch_bounds__(32) ink_prep_q_only(
    const uint16_t* __restrict__ q_raw,
    const uint16_t* __restrict__ rel_raw,
    const uint16_t* __restrict__ q_scale,
    const uint16_t* __restrict__ rel_scale,
    const int* __restrict__ rpos,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ rel_out,
    int heads,
    int is_global,
    float qk_clip,
    float rel_clip,
    float floor_pos,
    float alpha
) {
    const int row = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (h >= heads) return;

    const int pos = rpos[row];
    const float tau = is_global ? (1.0f + alpha * logf(fmaxf(static_cast<float>(pos + 1) / floor_pos, 1.0f))) : 1.0f;

    const uint16_t* src = q_raw + (static_cast<size_t>(row) * heads + h) * 128;
    const uint2 sv = *reinterpret_cast<const uint2*>(src + lane * 4);
    const uint2 qsv = *reinterpret_cast<const uint2*>(q_scale + h * 128 + lane * 4);
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(&sv);
    const uint16_t* qp = reinterpret_cast<const uint16_t*>(&qsv);
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = ink_bf(sp[i]) * ink_bf(qp[i]);
    const float norm = sqrtf(ink_wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
    const float f = fminf(qk_clip / (norm + 1e-6f), 1.0f);
    uint16_t out4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint16_t q1 = __bfloat16_as_ushort(__float2bfloat16_rn(x[i] * f));
        out4[i] = is_global ? __bfloat16_as_ushort(__float2bfloat16_rn(ink_bf(q1) * tau)) : q1;
    }
    *reinterpret_cast<uint2*>(q_out + (static_cast<size_t>(row) * heads + h) * 128 + lane * 4) = *reinterpret_cast<const uint2*>(out4);

    float r = (lane < 16)
        ? (ink_bf(rel_raw[(static_cast<size_t>(row) * heads + h) * 16 + lane]) * ink_bf(rel_scale[h * 16 + lane]))
        : 0.0f;
    const float rnorm = sqrtf(ink_wsum(r * r));
    r *= fminf(rel_clip / (rnorm + 1e-6f), 1.0f);
    if (lane < 16) {
        const uint16_t r1 = __bfloat16_as_ushort(__float2bfloat16_rn(r));
        rel_out[(static_cast<size_t>(row) * heads + h) * 16 + lane] =
            is_global ? __bfloat16_as_ushort(__float2bfloat16_rn(ink_bf(r1) * tau)) : r1;
    }
}

__global__ void __launch_bounds__(256) ink_f32_to_bf16(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    size_t n
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat16_as_ushort(__float2bfloat16_rn(src[i]));
}

__global__ void __launch_bounds__(256) ink_f32_add_bf16_to_bf16(
    const float* __restrict__ src,
    const uint16_t* __restrict__ sh_add,
    uint16_t* __restrict__ dst,
    size_t n
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat16_as_ushort(__float2bfloat16_rn(src[i] + ink_bf(sh_add[i])));
}

#ifndef INKD_ELASTIC_SWA_DESC_DEFINED
#define INKD_ELASTIC_SWA_DESC_DEFINED
struct ElasticSlotSwaDesc {
    uint16_t* kc;
    uint16_t* vc;
};
#endif

// Elastic Bank-1 SWA Q/K/V/Rel prep kernel: writes per-slot SWA ring buffers via ElasticSlotSwaDesc[slot_id]
// in ONE CUDA-Graph-safe launch with 0 bit-drift vs tf_ink2_prep (global=0).
// Grid: (rows, heads + 2 * kv_heads), Block: 32
__global__ void __launch_bounds__(32) ink_prep_swa_elastic(
    const uint16_t* __restrict__ q_raw,
    const uint16_t* __restrict__ k_raw,
    const uint16_t* __restrict__ v_raw,
    const uint16_t* __restrict__ rel_raw,
    const uint16_t* __restrict__ q_scale,
    const uint16_t* __restrict__ rel_scale,
    const int* __restrict__ rpos,
    const int* __restrict__ rslot,
    uint16_t* __restrict__ q_out,
    uint16_t* __restrict__ rel_out,
    const ElasticSlotSwaDesc* __restrict__ elastic_swa,
    int heads,
    int kv_heads,
    int ring,
    float qk_clip,
    float rel_clip,
    float eps
) {
    const int row = static_cast<int>(blockIdx.x);
    const int y = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    auto wsum = [](float v) -> float {
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        return v;
    };
    ink_pdl_wait();
    float x[4];
    if (y < heads) {
        const uint2 sv = *reinterpret_cast<const uint2*>(q_raw + (static_cast<size_t>(row) * heads + y) * 128 + lane * 4);
        const uint2 qsv = *reinterpret_cast<const uint2*>(q_scale + y * 128 + lane * 4);
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(&sv);
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(&qsv);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = ink_bf(sp[i]) * ink_bf(qp[i]);
        const float norm = sqrtf(wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
        const float f = fminf(qk_clip / (norm + 1e-6f), 1.0f);
        float r = (lane < 16)
                      ? ink_bf(rel_raw[(static_cast<size_t>(row) * heads + y) * 16 + lane]) * ink_bf(rel_scale[y * 16 + lane])
                      : 0.0f;
        const float rnorm = sqrtf(wsum(r * r));
        r *= fminf(rel_clip / (rnorm + 1e-6f), 1.0f);
        ink_pdl_trigger();
        uint16_t out_q[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) out_q[i] = __bfloat16_as_ushort(__float2bfloat16_rn(x[i] * f));
        *reinterpret_cast<uint2*>(q_out + (static_cast<size_t>(row) * heads + y) * 128 + lane * 4) =
            *reinterpret_cast<const uint2*>(out_q);
        if (lane < 16) {
            rel_out[(static_cast<size_t>(row) * heads + y) * 16 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(r));
        }
        return;
    }
    const bool is_key = (y < heads + kv_heads);
    const int h = is_key ? (y - heads) : (y - heads - kv_heads);
    const int pos = rpos[row];
    const int sl = rslot ? rslot[row] : 0;
    const uint2 kvv = *reinterpret_cast<const uint2*>((is_key ? k_raw : v_raw) + (static_cast<size_t>(row) * kv_heads + h) * 128 + lane * 4);
    const uint16_t* kp = reinterpret_cast<const uint16_t*>(&kvv);
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = ink_bf(kp[i]);
    if (is_key) {
        const float norm = sqrtf(wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]));
        const float f = fminf(qk_clip / (norm + 1e-6f), 1.0f);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= f;
    } else {
        const float inv = rsqrtf(wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) / 128.0f + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] *= inv;
    }
    ink_pdl_trigger();
    uint16_t out_kv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) out_kv[i] = __bfloat16_as_ushort(__float2bfloat16_rn(x[i]));
    uint16_t* base = is_key ? elastic_swa[sl].kc : elastic_swa[sl].vc;
    uint16_t* dst = base + (static_cast<size_t>(h) * ring + (pos % ring)) * 128 + lane * 4;
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(out_kv);
}

}  // namespace inkd

#include "inkd_decode_fast.cuh"
