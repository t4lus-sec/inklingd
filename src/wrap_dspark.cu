#include "inkling2/dspark.cu"
#include "tf_launchers.hpp"
#include <cstdlib>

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

void launch_dsp_mix(const uint16_t* taps, const float* alpha, const uint16_t* w, uint16_t* out, int rows, int taps_n, int C, float eps, cudaStream_t st) {
    tf_ink2_dsp_mix<<<rows, 512, 0, st>>>(taps, alpha, w, out, taps_n, C, eps);
}

// Bit-exact RMSNorm companion to `ink_accum_tap_g2_f32` (identical 512-thread `ink2d::blockSum` + `rsqrtf` + `tobf` as `tf_ink2_dsp_mix`)
extern "C" __global__ void __launch_bounds__(512) ink_dsp_rmsnorm_f32_to_bf16_kern(
    const float* __restrict__ src_f32,
    const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out,
    int C,
    float eps
) {
    using namespace ink2d;
    __shared__ float sh[32];
    const size_t row = blockIdx.x;
    const float* x = src_f32 + row * static_cast<size_t>(C);
    float ss = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float m = x[c];
        ss += m * m;
    }
    const float r = rsqrtf(blockSum(ss, sh) / C + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        out[row * static_cast<size_t>(C) + c] = tobf(x[c] * r * bf(w[c]));
    }
}

void launch_dsp_rmsnorm_f32_to_bf16(const float* src_f32, const uint16_t* w, uint16_t* out, int rows, int C, float eps, cudaStream_t st) {
    if (rows <= 0) return;
    ink_dsp_rmsnorm_f32_to_bf16_kern<<<rows, 512, 0, st>>>(src_f32, w, out, C, eps);
}

void launch_dsp_addnorm(uint16_t* resid, const float* parts, int nparts, long long part_stride, const uint16_t* w, uint16_t* out, int rows, int C, float eps, cudaStream_t st) {
    ink_launch_pdl(ink_env_pdl_enabled() && rows <= 16, dim3(rows), dim3(512), 0, st,
                   tf_ink2_dsp_addnorm, resid, parts, nparts, part_stride, w, out, C, eps);
}

// Device-scalar pos0 variant of tf_ink2_dsp_qk for full 5-layer MTP CUDA-Graph replay (ds41d Ch. 154) + PDL prologue overlap!
extern "C" __global__ void __launch_bounds__(64) ink_dsp_qk_dev(QkArgs a, const int* __restrict__ d_pos0) {
    using namespace ink2d;
    __shared__ float sh[32];
    const int row = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const bool isq = h < a.hq;
    // Hoist weight loads + powf + sincosf BEFORE ink_pdl_wait() so they overlap 100% with qkv_proj tail!
    const uint16_t* w = isq ? a.qw : a.kw;
    const float w0 = bf(__ldg(w + i)), w1 = bf(__ldg(w + i + 64));
    const int pos = (d_pos0 ? *d_pos0 : a.pos0) + row;
    const float f = static_cast<float>(pos) * (1.0f / powf(a.theta, static_cast<float>(2 * i) / kD));
    float si, co;
    sincosf(f, &si, &co);
    ink_pdl_wait();
    const uint16_t* x = a.x + row * a.ld + static_cast<long long>(h) * kD;
    const float x0 = bf(x[i]), x1 = bf(x[i + 64]);
    const float inv = 1.0f / sqrtf(blockSum(x0 * x0 + x1 * x1, sh) / kD + a.eps);
    const float y0 = bfr(x0 * inv * w0), y1 = bfr(x1 * inv * w1);
    const uint16_t o0 = tobf(y0 * co - y1 * si), o1 = tobf(y1 * co + y0 * si);
    ink_pdl_trigger();
    if (isq) {
        uint16_t* q = a.q + (static_cast<size_t>(row) * a.hq + h) * kD;
        q[i] = o0;
        q[i + 64] = o1;
        return;
    }
    const int j = h - a.hq;
    const size_t at = (static_cast<size_t>(pos % a.ring) * a.hk + j) * kD;
    a.kc[at + i] = o0;
    a.kc[at + i + 64] = o1;
    const uint16_t* v = a.x + row * a.ld + static_cast<long long>(a.hq + a.hk + j) * kD;
    a.vc[at + i] = v[i];
    a.vc[at + i + 64] = v[i + 64];
}

void launch_dsp_qk(const uint16_t* x, const uint16_t* qw, const uint16_t* kw, uint16_t* q, uint16_t* kc, uint16_t* vc, long long ld, int rows, int hq, int hk, int ring, int pos0, float eps, float theta, cudaStream_t st, const int* d_pos0) {
    QkArgs qa{x, qw, kw, q, kc, vc, ld, hq, hk, ring, pos0, eps, theta};
    dim3 grid(rows, hq + hk, 1);
    if (d_pos0) {
        ink_launch_pdl(ink_env_pdl_enabled(), grid, dim3(64), 0, st, ink_dsp_qk_dev, qa, d_pos0);
    } else {
        tf_ink2_dsp_qk<<<grid, 64, 0, st>>>(qa);
    }
}

void launch_dsp_attn(const uint16_t* q, const uint16_t* kc, const uint16_t* vc, float* po, float* pml, uint16_t* out, int T, int hq, int hk, int ring, int lo, int hi, float scale, cudaStream_t st) {
    int c0 = lo / 1024;
    int chunks = hi / 1024 - c0 + 1;
    AttnArgs aa{q, kc, vc, po, pml, T, hq, hk, ring, lo, hi, c0, scale};
    dim3 grid(chunks, hk, 1);
    tf_ink2_dsp_attn<<<grid, 256, 0, st>>>(aa);
    tf_ink2_dsp_merge<<<T * hq, 128, 0, st>>>(po, pml, chunks, T * hq, out);
}

void launch_dsp_ctx(const uint16_t* hidden, const uint16_t* frnn, const uint16_t* W, const uint16_t* bias, float* out, int rows, int C, int R, cudaStream_t st) {
    tf_ink2_dsp_ctx<<<(3 * R + 7) / 8, 256, 0, st>>>(hidden, frnn, W, bias, out, rows, C, R);
}

void launch_dsp_rnn(const float* ctx, const uint16_t* W, const uint16_t* w1, const int* walk, int j, uint16_t* state, uint16_t* latent, int R, int C, cudaStream_t st) {
    tf_ink2_dsp_rnn<<<1, R, 0, st>>>(ctx, W, w1, walk, j, state, latent, R, C);
}

void launch_dsp_vocab(const uint16_t* base, const uint16_t* latent, const uint16_t* fold, const uint16_t* fbias, float cap, int valid, int nv, float* out, cudaStream_t st) {
    tf_ink2_dsp_vocab<<<(nv + 7) / 8, 256, 0, st>>>(base, latent, fold, fbias, cap, valid, nv, out);
}

void launch_dsp_mini_hidden(const uint16_t* y, long long ystride, const uint16_t* latent, const uint16_t* w, const uint16_t* bias, uint16_t* out, int width, int rank, cudaStream_t st) {
    dim3 grid((width + 7) / 8, 1, 1);
    tf_ink2_mini_hidden<<<grid, 256, 0, st>>>(y, ystride, latent, w, bias, out, width, rank);
}

}  // namespace inkd
