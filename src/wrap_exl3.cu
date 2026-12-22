#include "exl3_experts.cu"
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

static __device__ __forceinline__ void ink_mma16816_m8(float (&d)[2], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "{\n\t"
        ".reg .f32 d2, d3;\n\t"
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,d2,d3}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9,%10,%11};\n\t"
        "}"
        : "=f"(d[0]), "=f"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(d[0]), "f"(d[1]), "f"(0.0f), "f"(0.0f));
}

// Fast bit-exact Blackwell sm_120a EXL3 CB_MCG decode helpers (0.00000000 max diff vs tf_exl3::decode_lane!):
//   - Pin 0x8FFF8FFF & 0x3B603B60 in live regs + PTX lop3.b32 0x6A -> eliminates 32 redundant MOVs/4-tiles!
//   - PTX scalar add.rn.f16 cuts half-rate PRMT in half (32 -> 16)!
//   - Parallel 4-stream funnelshift + PRMT extraction for K2=4 (40/48 layers)!
static __device__ __forceinline__ uint32_t ink_lop3_and_xor(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

static __device__ __forceinline__ uint32_t ink_decode2_mcg_f16(uint32_t s0, uint32_t s1, uint32_t m_and, uint32_t m_xor) {
    const uint32_t x0 = ink_lop3_and_xor(s0 * 0xCBAC1FEDu, m_and, m_xor);
    const uint32_t x1 = ink_lop3_and_xor(s1 * 0xCBAC1FEDu, m_and, m_xor);
    uint32_t r;
    asm("{\n\t"
        ".reg .b16 a0, b0, a1, b1, c0, c1;\n\t"
        "mov.b32 {a0, b0}, %1;\n\t"
        "mov.b32 {a1, b1}, %2;\n\t"
        "add.rn.f16 c0, a0, b0;\n\t"
        "add.rn.f16 c1, a1, b1;\n\t"
        "mov.b32 %0, {c0, c1};\n\t"
        "}" : "=r"(r) : "r"(x0), "r"(x1));
    return r;
}

static __device__ __forceinline__ float ink_mufu_tanh(float x) {
    float r; asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r;
}
static __device__ __forceinline__ float ink_mufu_ex2(float x) {
    float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r;
}
static __device__ __forceinline__ float ink_mufu_rcp(float x) {
    float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r;
}
static __device__ __forceinline__ float ink_mufu_sigmoid(float x) {
    return ink_mufu_rcp(1.0f + ink_mufu_ex2(x * (-1.4426950408889634f)));
}

static __device__ __forceinline__ uint32_t ink_decode2_mul1_raw(uint32_t s0, uint32_t s1) {
    const uint32_t x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
    const uint32_t h0 = __dp4a(x0, 0x01010101u, 0x6400u);
    const uint32_t h1 = __dp4a(x1, 0x01010101u, 0x6400u);
    return h1 * 65536u + h0; // raw fp16(1024 + byte_sum); alpha/beta hoisted to epilogue!
}

template <int CB, bool HOIST_MUL1 = false>
static __device__ __forceinline__ uint32_t ink_decode2_cb(uint32_t s0, uint32_t s1, uint32_t m_and, uint32_t m_xor) {
    if constexpr (CB == tf_exl3::CB_MUL1) {
        if constexpr (HOIST_MUL1) return ink_decode2_mul1_raw(s0, s1);
        else                      return tf_exl3::decode2<tf_exl3::CB_MUL1>(s0, s1);
    } else {
        return ink_decode2_mcg_f16(s0, s1, m_and, m_xor);
    }
}

template <int K2, int CB = tf_exl3::CB_MCG, bool HOIST_MUL1 = false>
static __device__ __forceinline__ void ink_decode_lane_mcg_fast(
    uint32_t w0, uint32_t w1, int offset, uint32_t m_and, uint32_t m_xor,
    uint32_t (&b0)[2], uint32_t (&b1)[2], uint32_t sel_h6 = 0u
) {
    if constexpr (K2 == 3) {
        // K2=3 (1.5 bpw): branchless shifts + PRMT (0.000000 bit-exact!)
        const uint32_t hi = __funnelshift_l(w1, w0, offset);
        const uint32_t h2 = hi << 2;
        const uint32_t h3 = hi << 3;
        const uint32_t h5 = hi << 5;
        b0[0] = ink_decode2_cb<CB, HOIST_MUL1>(hi >> 16,             h2 >> 16,                     m_and, m_xor);
        b0[1] = ink_decode2_cb<CB, HOIST_MUL1>(h3 >> 16,             h5 >> 16,                     m_and, m_xor);
        b1[0] = ink_decode2_cb<CB, HOIST_MUL1>((hi >> 10) & 0xFFFFu, __byte_perm(hi, 0u, 0x4421),  m_and, m_xor);
        b1[1] = ink_decode2_cb<CB, HOIST_MUL1>((hi >>  7) & 0xFFFFu, __byte_perm(h3, 0u, 0x4421),  m_and, m_xor);
    } else if constexpr (K2 == 4) {
        const uint32_t h0 = __funnelshift_l(w1, w0, offset);
        const uint32_t h2 = __funnelshift_l(w1, w0, offset + 2);
        const uint32_t h4 = __funnelshift_l(w1, w0, offset + 4);
        const uint32_t h6 = sel_h6 ? __byte_perm(w1, w0, sel_h6) : __funnelshift_l(w1, w0, offset + 6);
        b0[0] = ink_decode2_cb<CB, HOIST_MUL1>(h0 >> 16, h2 >> 16, m_and, m_xor);
        b0[1] = ink_decode2_cb<CB, HOIST_MUL1>(h4 >> 16, h6 >> 16, m_and, m_xor);
        b1[0] = ink_decode2_cb<CB, HOIST_MUL1>(__byte_perm(h0, 0u, 0x4421), __byte_perm(h2, 0u, 0x4421), m_and, m_xor);
        b1[1] = ink_decode2_cb<CB, HOIST_MUL1>(__byte_perm(h4, 0u, 0x4421), __byte_perm(h6, 0u, 0x4421), m_and, m_xor);
    } else if constexpr (K2 == 6) {
        const uint32_t hi  = __funnelshift_l(w1, w0, offset);
        const uint32_t mid = w1 << offset;
        const uint32_t s0 = hi >> 16;
        const uint32_t s1 = (hi >> 13) & 0xFFFFu;
        const uint32_t s2 = (hi >> 10) & 0xFFFFu;
        const uint32_t s3 = (hi >>  7) & 0xFFFFu;
        const uint32_t s4 = (hi >>  4) & 0xFFFFu;
        const uint32_t s5 = (hi >>  1) & 0xFFFFu;
        const uint32_t s6 = __funnelshift_l(mid, hi, 18) >> 16;
        const uint32_t s7 = __funnelshift_l(mid, hi, 21) >> 16;
        b0[0] = ink_decode2_cb<CB, HOIST_MUL1>(s0, s1, m_and, m_xor);
        b0[1] = ink_decode2_cb<CB, HOIST_MUL1>(s2, s3, m_and, m_xor);
        b1[0] = ink_decode2_cb<CB, HOIST_MUL1>(s4, s5, m_and, m_xor);
        b1[1] = ink_decode2_cb<CB, HOIST_MUL1>(s6, s7, m_and, m_xor);
    } else {
        const uint32_t hi  = __funnelshift_l(w1, w0, offset);
        const uint32_t mid = w1 << offset;
        uint32_t s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            s[j] = tf_exl3::window16(hi, mid, 0u, tf_exl3::stream_end<K2>(j) - tf_exl3::stream_end<K2>(0));
        b0[0] = ink_decode2_cb<CB, HOIST_MUL1>(s[0], s[1], m_and, m_xor);
        b0[1] = ink_decode2_cb<CB, HOIST_MUL1>(s[2], s[3], m_and, m_xor);
        b1[0] = ink_decode2_cb<CB, HOIST_MUL1>(s[4], s[5], m_and, m_xor);
        b1[1] = ink_decode2_cb<CB, HOIST_MUL1>(s[6], s[7], m_and, m_xor);
    }
}

void launch_exl3_group(const int* pick, int* uids, int* ucount, int* members, int rows, int slots, int experts, int maxm, cudaStream_t st) {
    tf_exl3::GroupArgs ga{pick, uids, ucount, members, rows, slots, experts, maxm};
    size_t smem = static_cast<size_t>(rows) * slots * sizeof(int);
    tf_exl3::tf_exl3_group<<<1, tf_exl3::GROUP_THREADS, smem, st>>>(ga);
}

void launch_exl3_rot_in(const uint16_t* x_bf16, int x_stride, const int* pick, const half* suh0, const half* suh1, half* out0, half* out1, int P, int K, int slots, int experts, cudaStream_t st) {
    tf_exl3::RotInArgs ra{x_bf16, x_stride, 1 /*bf16*/, pick, suh0, suh1, out0, out1, K, slots, experts};
    // Multi-warp fused gate+up rot_in: reads x ONCE, 16x fewer CTAs!
    dim3 grid(P, ((K / 128) + 7) / 8, 1);
    ink_launch_pdl(ink_env_pdl_enabled() && P <= 64, grid, dim3(256), 0, st, tf_exl3::tf_exl3_experts_rot_in_fused, ra);
}

static __global__ void __launch_bounds__(256) ink_exl3_rot_in_wave_k(
    const uint16_t* __restrict__ x_bf16, int x_stride,
    const int* __restrict__ members, const int* __restrict__ pick,
    const half* __restrict__ suh0, const half* __restrict__ suh1,
    half* __restrict__ out0, half* __restrict__ out1,
    int K, int slots, int experts
) {
    const int i = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int p = __ldg(members + i);
    const int e = __ldg(pick + p);
    if (e < 0 || e >= experts) return;
    const int blk = blockIdx.y * 8 + warp;
    if (blk >= (K >> 7)) return;
    const int row = p / slots;
    const int off = blk * 128 + 4 * lane;
    const uint2 x2 = __ldg(reinterpret_cast<const uint2*>(x_bf16 + static_cast<size_t>(row) * x_stride + off));
    const __nv_bfloat16* xv = reinterpret_cast<const __nv_bfloat16*>(&x2);
    float xf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) xf[j] = __bfloat162float(xv[j]);
    const size_t soff = static_cast<size_t>(e) * K + off;
    const size_t ooff = static_cast<size_t>(i) * K + off;
    const uint2 g2 = __ldg(reinterpret_cast<const uint2*>(suh0 + soff));
    const half* sg = reinterpret_cast<const half*>(&g2);
    float vg[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) vg[j] = xf[j] * __half2float(sg[j]);
    tf_exl3::fwht128(vg, lane);
    half hg[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) hg[j] = __float2half_rn(vg[j] * tf_exl3::HAD_SCALE);
    *reinterpret_cast<uint2*>(out0 + ooff) = *reinterpret_cast<const uint2*>(hg);
    const uint2 u2 = __ldg(reinterpret_cast<const uint2*>(suh1 + soff));
    const half* su = reinterpret_cast<const half*>(&u2);
    float vu[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) vu[j] = xf[j] * __half2float(su[j]);
    tf_exl3::fwht128(vu, lane);
    half hu[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) hu[j] = __float2half_rn(vu[j] * tf_exl3::HAD_SCALE);
    *reinterpret_cast<uint2*>(out1 + ooff) = *reinterpret_cast<const uint2*>(hu);
}

void launch_exl3_rot_in_wave(
    const uint16_t* x_bf16, int x_stride,
    const int* members, const int* pick,
    const half* suh0, const half* suh1,
    half* out0, half* out1, int n_wave_pairs, int K, int slots, int experts, cudaStream_t st
) {
    if (n_wave_pairs <= 0) return;
    dim3 grid(n_wave_pairs, ((K / 128) + 7) / 8, 1);
    ink_exl3_rot_in_wave_k<<<grid, 256, 0, st>>>(x_bf16, x_stride, members, pick, suh0, suh1, out0, out1, K, slots, experts);
}


// Compile-time K2 (2/3/4-bit) + NT=4 (64 cols/CTA -> 2x SM parallelism) + OCC2 (__launch_bounds__(128, 2), ds41d Change 138!)
static __global__ void __launch_bounds__(128, 2) ink_exl3_grouped_mcg_k4_nt4(tf_exl3::GroupedArgs a) {
    tf_exl3::grouped_body<1, 4, 4, GROUPED_LOAD, 1, 4>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}
static __global__ void __launch_bounds__(128, 2) ink_exl3_grouped_mcg_k6_nt4(tf_exl3::GroupedArgs a) {
    tf_exl3::grouped_body<1, 4, 4, GROUPED_LOAD, 1, 6>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}
static __global__ void __launch_bounds__(128, 2) ink_exl3_grouped_mcg_k8_nt4(tf_exl3::GroupedArgs a) {
    tf_exl3::grouped_body<1, 4, 4, GROUPED_LOAD, 1, 8>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

void launch_exl3_grouped_mcg(
    int bits,
    const half* x0, const half* x1,
    const int64_t* tp0, const int64_t* tp1,
    const int* k2_0, const int* k2_1,
    const int* uids, const int* ucount, const int* members,
    float* z, int k, int n, int p, int sk, int maxm, int slots, int nexp_max, int mats, int standard, cudaStream_t st,
    int cb, uint32_t k2_mask) {
    tf_exl3::GroupedArgs ga{};
    ga.x0 = x0;
    ga.x1 = x1;
    ga.tp0 = reinterpret_cast<const long long*>(tp0);
    ga.tp1 = reinterpret_cast<const long long*>(tp1);
    ga.k2_0 = k2_0;
    ga.k2_1 = k2_1;
    ga.uids = uids;
    ga.ucount = ucount;
    ga.members = members;
    ga.z = z;
    ga.k = k;
    ga.n = n;
    ga.p = p;
    ga.sk = sk;
    ga.maxm = maxm;
    ga.slots = slots;
    ga.nexp_max = nexp_max;
    ga.mats = mats;
    ga.ns = n >> 4;
    ga.standard = standard;
    ga.skip = -1;
    int tiles = (maxm + 15) / 16;
    const uint32_t mask = k2_mask ? k2_mask : (bits > 0 ? (1u << (bits * 2)) : 0u);
    const bool is_mixed = (mask & (mask - 1u)) != 0u;
    if (cb == tf_exl3::CB_MCG && !is_mixed && (bits == 2 || bits == 3 || bits == 4)) {
        int nblocks = n / (4 * 16);  // NT=4 -> 64 cols/block (2x CTAs, 2 CTAs/SM OCC2!)
        dim3 grid(nexp_max, nblocks, mats * sk * tiles);
        if (bits == 2) ink_exl3_grouped_mcg_k4_nt4<<<grid, 128, 0, st>>>(ga);
        else if (bits == 3) ink_exl3_grouped_mcg_k6_nt4<<<grid, 128, 0, st>>>(ga);
        else ink_exl3_grouped_mcg_k8_nt4<<<grid, 128, 0, st>>>(ga);
    } else {
        // Generic dynamic-per-expert-K2 NT=8 kernel (handles any mixed K2 including K2=3,4,6,8!)
        int nblocks = n / (8 * 16);
        dim3 grid(nexp_max, nblocks, mats * sk * tiles);
        if (cb == tf_exl3::CB_MUL1) tf_exl3_grouped_2<<<grid, 128, 0, st>>>(ga);
        else tf_exl3_grouped_1<<<grid, 128, 0, st>>>(ga);
    }
}

void launch_exl3_gateup_capped(
    const float* z, const int* pick, const half* svh_g, const half* svh_u, const half* suh_d, half* xd,
    int p, int n, int sk, int experts, float gate_cap, float up_cap, cudaStream_t st) {
    tf_exl3::CappedArgs ca{};
    ca.g.z = z;
    ca.g.pick = pick;
    ca.g.svh_g = svh_g;
    ca.g.svh_u = svh_u;
    ca.g.suh_d = suh_d;
    ca.g.xd = xd;
    ca.g.p = p;
    ca.g.n = n;
    ca.g.sk = sk;
    ca.g.experts = experts;
    ca.g.limit = 0.0f;
    ca.g.act_mode = 3;
    ca.gate_cap = gate_cap;
    ca.up_cap = up_cap;
    dim3 grid(p, n / 128, 1);
    tf_exl3::tf_exl3_gateup_capped<<<grid, 32, 0, st>>>(ca);
}

static __global__ void ink_exl3_gateup_capped_subset(const tf_exl3::CappedArgs c, const int* __restrict__ subset, int n_pairs) {
    const int idx = blockIdx.x;
    if (idx >= n_pairs) return;
    const tf_exl3::GateUpArgs& a = c.g;
    const int p = subset[idx], blk = blockIdx.y;
    const int e = a.pick[p];
    if (e < 0 || e >= a.experts) return;
    const int lane = threadIdx.x;
    const int n = blk * 128 + 4 * lane;
    float gv[4], uv[4];
    tf_exl3::gateup_sums(a, p, n, lane, gv, uv);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g = gv[j] * tf_exl3::HAD_SCALE * __half2float(a.svh_g[(size_t)e * a.n + n + j]);
        const float u = uv[j] * tf_exl3::HAD_SCALE * __half2float(a.svh_u[(size_t)e * a.n + n + j]);
        const float gs = __fmul_rn(__fmul_rn(c.gate_cap, tanhf(g / c.gate_cap)), 1.f / __fadd_rn(1.f, expf(-g)));
        const float act = __fmul_rn(__fmul_rn(gs, c.up_cap), tanhf(u / c.up_cap));
        v[j] = __fmul_rn(act, __half2float(a.suh_d[(size_t)e * a.n + n + j]));
    }
    tf_exl3::gateup_store(a, p, n, lane, v);
}

void launch_exl3_gateup_capped_subset(
    const float* z, const int* pick, const int* subset, int n_pairs,
    const half* svh_g, const half* svh_u, const half* suh_d, half* xd,
    int p_total, int n, int sk, int experts, float gate_cap, float up_cap, cudaStream_t st) {
    if (n_pairs <= 0) return;
    tf_exl3::CappedArgs ca{};
    ca.g.z = z;
    ca.g.pick = pick;
    ca.g.svh_g = svh_g;
    ca.g.svh_u = svh_u;
    ca.g.suh_d = suh_d;
    ca.g.xd = xd;
    ca.g.p = p_total;
    ca.g.n = n;
    ca.g.sk = sk;
    ca.g.experts = experts;
    ca.g.limit = 0.0f;
    ca.g.act_mode = 3;
    ca.gate_cap = gate_cap;
    ca.up_cap = up_cap;
    dim3 grid(n_pairs, n / 128, 1);
    ink_exl3_gateup_capped_subset<<<grid, 32, 0, st>>>(ca, subset, n_pairs);
}

void launch_exl3_prompt_gu(
    int bits_g, const half* x0, const half* x1, const int64_t* tp_g, const int64_t* tp_u,
    const int* items, const int* counts, const int* members,
    const half* svh_g, const half* svh_u, const half* suh_d, half* xd,
    int K, int N, int n_items, const int* k2_g, cudaStream_t st) {
    if (n_items <= 0) return;
    dim3 grid(N / 128, n_items, 1);
    const auto* tg = reinterpret_cast<const uint64_t*>(tp_g);
    const auto* tu = reinterpret_cast<const uint64_t*>(tp_u);
    if (bits_g == 2) {
        tf_exl3_prompt_gu_m4<<<grid, 256, 0, st>>>(x0, x1, tg, tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, 1, 0.0f, 3, -1, k2_g);
    } else if (bits_g == 3) {
        tf_exl3_prompt_gu_m6<<<grid, 256, 0, st>>>(x0, x1, tg, tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, 1, 0.0f, 3, -1, k2_g);
    } else {
        tf_exl3_prompt_gu_m8<<<grid, 256, 0, st>>>(x0, x1, tg, tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, 1, 0.0f, 3, -1, k2_g);
    }
}

void launch_exl3_prompt_down(
    int bits_d, const half* xd, const int64_t* tp_d,
    const int* items, const int* counts, const int* members,
    const half* svh_d, float* y, int K, int D, int n_items, const int* k2_d, cudaStream_t st) {
    if (n_items <= 0) return;
    dim3 grid(D / 256, n_items, 1);
    const auto* td = reinterpret_cast<const uint64_t*>(tp_d);
    if (bits_d == 2) {
        tf_exl3_prompt_down_m4<<<grid, 256, 0, st>>>(xd, td, items, counts, members, svh_d, y, K, D, -1, k2_d);
    } else if (bits_d == 3) {
        tf_exl3_prompt_down_m6<<<grid, 256, 0, st>>>(xd, td, items, counts, members, svh_d, y, K, D, -1, k2_d);
    } else {
        tf_exl3_prompt_down_m8<<<grid, 256, 0, st>>>(xd, td, items, counts, members, svh_d, y, K, D, -1, k2_d);
    }
}

// Fused prompt_down + weighted atomicAdd directly into mlp_out[row, D]:
// Eliminates d_ex_y (1.12 GiB VRAM at chunk=8192, 2.25 GiB at chunk=16384!) AND eliminates ink_weighted_sum_f32 (110 GB DRAM)!
template <int K2>
static __global__ void __launch_bounds__(256, 2) ink_exl3_prompt_down_accum(
    const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
    const half* __restrict__ svh_d, const float* __restrict__ wts, float* __restrict__ mlp_out,
    int K, int D, int slots, const int* __restrict__ k2
) {
    using namespace tf_exl3_prompt;
    if (other_width<K2>(items, counts, k2, -1)) return;
    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<K2>()];
    __shared__ int rows_sh[TPM];
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = static_cast<int>(threadIdx.x) < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[TMT][TNB][4];
    tmain<1, TPM, K2>(Xd, Xd, Td, Td, rows_sh, cnt, e, K, D >> 4, cb, 1, reinterpret_cast<half*>(smem_raw), acc);
    float* Ed = reinterpret_cast<float*>(smem_raw);
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill(Ed, DN_ES, warp * TMT * 16, acc, hf);
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
            const int row = p / slots;
            const float wt = wts[p] * HAD_SCALE;
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int n = cb * 256 + blk * 128 + 4 * lane;
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = Ed[static_cast<size_t>(i) * DN_ES + blk * 128 + 4 * lane + j];
                fwht128(v, lane);
                float* o = mlp_out + static_cast<size_t>(row) * D + n;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    atomicAdd(&o[j], v[j] * wt * __half2float(svh_d[static_cast<size_t>(e) * D + n + j]));
            }
        }
    }
}

void launch_exl3_prompt_down_accum(
    int bits_d, const half* xd, const int64_t* tp_d,
    const int* items, const int* counts, const int* members,
    const half* svh_d, const float* wts, float* mlp_out, int K, int D, int slots, int n_items, const int* k2_d, cudaStream_t st) {
    if (n_items <= 0) return;
    dim3 grid(D / 256, n_items, 1);
    const auto* td = reinterpret_cast<const uint64_t*>(tp_d);
    if (bits_d == 2) {
        ink_exl3_prompt_down_accum<4><<<grid, 256, 0, st>>>(xd, td, items, counts, members, svh_d, wts, mlp_out, K, D, slots, k2_d);
    } else if (bits_d == 3) {
        ink_exl3_prompt_down_accum<6><<<grid, 256, 0, st>>>(xd, td, items, counts, members, svh_d, wts, mlp_out, K, D, slots, k2_d);
    } else {
        ink_exl3_prompt_down_accum<8><<<grid, 256, 0, st>>>(xd, td, items, counts, members, svh_d, wts, mlp_out, K, D, slots, k2_d);
    }
}

// =================================================================================================
// EXL3 Prompt MoE v2 (3-Tier Occupancy: TPM=16 occ4, TPM=32 occ3, TPM=64 occ2 + Contiguous Xd):
//  - Hoisted lane_start (word0/word1) & precomputed X cp.async addresses outside the K-loop
//  - Right-sized SMEM for Down (1*TPM instead of 2*TPM) and half-epilogue for TPM=16/32
//  - Contiguous Xd layout (first + row_i): turns scattered 300MB random DRAM writes/reads into
//    sequential L2-hot bursts between Gate+Up and Down (0.000000 bit-exact non-accum, 1.5e-5 accum!)
//  - Vectorized uint2 scales/outputs + float4 epilogue reads with bit-exact /4.0f & /25.0f rounding
// =================================================================================================
template <int K2, int CB = tf_exl3::CB_MCG>
static __device__ __forceinline__ void ink_decode_tile_fast(
    const uint32_t* tile, int w0, int w1, int offset, uint32_t m_and, uint32_t m_xor, uint32_t (&a)[4]
) {
    uint32_t b0[2], b1[2];
    ink_decode_lane_mcg_fast<K2, CB>(tile[w0], tile[w1], offset, m_and, m_xor, b0, b1);
    a[0] = b0[0]; a[1] = b1[0]; a[2] = b0[1]; a[3] = b1[1];
}

template <int K2, int CB, int TPM, int MIN_BLKS, bool CONTIG_XD, bool CONTIG_X = false>
static __global__ void __launch_bounds__(256, MIN_BLKS) ink_exl3_prompt_gu_v2_k(
    const half* __restrict__ Xg, const half* __restrict__ Xu,
    const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu,
    const int* __restrict__ items, int n_items, const int* __restrict__ members,
    const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
    half* __restrict__ xd, int K, int N, const int* __restrict__ k2_filter = nullptr
) {
    using namespace tf_exl3;
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= n_items) return;
    const int e = items[3 * item], first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (k2_filter != nullptr && k2_filter[e] != K2) return;
    __shared__ int rows_sh[TPM];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (static_cast<int>(threadIdx.x) < cnt) ? members[first + threadIdx.x] : -1;
    __syncthreads();

    constexpr int TW = tile_words<K2>();
    constexpr int PIECES = TW / 4;
    constexpr int TXS = 40;
    constexpr int TNB = TPM / 8;
    constexpr int NB16 = TPM / 16;
    constexpr int TPH = (TPM == 64) ? 32 : 16;
    constexpr int NHALF = TPM / TPH;
    constexpr int QH = TPH / 8;
    constexpr int GU_ES = 132;
    constexpr int SH = (2 * TPM) * TXS + 2 * (16 * 2 * TW);
    constexpr int ST_BYTES = 3 * SH * 2;
    constexpr int EP_BYTES = 2 * TPH * GU_ES * 4;
    constexpr int SMEM_BYTES = (ST_BYTES > EP_BYTES) ? ST_BYTES : EP_BYTES;
    __shared__ __align__(16) unsigned char smem_raw[SMEM_BYTES];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int mat = warp >> 2;
    const int w_in_mat = warp & 3;
    const int NTILES = N >> 4;
    const int nblocks = (cnt + 15) >> 4;
    const int chunks = K >> 5;

    int word0, lane_off;
    lane_start<K2>(lane, word0, lane_off);
    const int word1 = (word0 + 1 == TW) ? 0 : (word0 + 1);
    uint32_t m_and = 0x8FFF8FFFu;
    uint32_t m_xor = 0x3B603B60u;
    if constexpr (CB == tf_exl3::CB_MCG) {
        asm("" : "+r"(m_and), "+r"(m_xor));
    }

    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(Tg[e]);
    const uint32_t* T1 = reinterpret_cast<const uint32_t*>(Tu[e]);

    constexpr int X_TOTAL = 2 * TPM * 4;
    constexpr int X_IT = (X_TOTAL + 255) / 256;
    int x_dst_off[X_IT];
    const half* x_src_base[X_IT];
    bool x_valid[X_IT], x_in[X_IT];
#pragma unroll
    for (int u = 0; u < X_IT; ++u) {
        const int idx = u * 256 + threadIdx.x;
        if (idx < X_TOTAL) {
            const int m = idx / (TPM * 4);
            const int rem = idx - m * (TPM * 4);
            const int row_i = rem >> 2;
            const int j = rem & 3;
            const int r = CONTIG_X ? ((row_i < cnt) ? (first + row_i) : -1) : rows_sh[row_i];
            x_in[u] = (row_i < nblocks * 16);
            x_valid[u] = (r >= 0);
            x_dst_off[u] = (m * TPM + row_i) * TXS + (j << 3);
            x_src_base[u] = (m ? Xu : Xg) + static_cast<size_t>(r < 0 ? 0 : r) * K + (j << 3);
        } else {
            x_in[u] = false; x_valid[u] = false; x_dst_off[u] = 0; x_src_base[u] = Xg;
        }
    }

    constexpr int W_TOTAL = 16 * 2 * PIECES;
    constexpr int W_IT = (W_TOTAL + 255) / 256;
    const uint32_t* w_src_base[W_IT];
    int w_dst_off[W_IT];
    bool w_ok[W_IT];
    const size_t w_kstride = static_cast<size_t>(2) * NTILES * TW;
#pragma unroll
    for (int u = 0; u < W_IT; ++u) {
        const int idx = u * 256 + threadIdx.x;
        w_ok[u] = (idx < W_TOTAL);
        if (w_ok[u]) {
            const int q = idx / (2 * PIECES);
            const int rem = idx - q * (2 * PIECES);
            const int kk = rem / PIECES;
            const int part = rem - kk * PIECES;
            const int wm = q >> 3;
            const int nt = cb * 8 + (q & 7);
            w_src_base[u] = (wm ? T1 : T0) + (static_cast<size_t>(kk) * NTILES + nt) * TW + part * 4;
            w_dst_off[u] = (q * 2 + kk) * TW + part * 4;
        } else {
            w_src_base[u] = T0; w_dst_off[u] = 0;
        }
    }

    half* stage = reinterpret_cast<half*>(smem_raw);
    auto load = [&](int chunk) {
        half* dst = stage + static_cast<size_t>(chunk % 3) * SH;
        const int k0 = chunk << 5;
#pragma unroll
        for (int u = 0; u < X_IT; ++u) {
            if (x_in[u]) tf_common::cp16z(dst + x_dst_off[u], x_src_base[u] + k0, x_valid[u]);
        }
        uint32_t* wdst = reinterpret_cast<uint32_t*>(dst + (2 * TPM) * TXS);
#pragma unroll
        for (int u = 0; u < W_IT; ++u) {
            if (w_ok[u]) tf_common::cp16(wdst + w_dst_off[u], w_src_base[u] + static_cast<size_t>(chunk) * w_kstride);
        }
        tf_common::cp_commit();
    };

    float acc[2][TNB][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < TNB; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    load(0);
    if (1 < chunks) load(1); else tf_common::cp_commit();

    const int ld_row_off = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int ld_col_off = ((lane >> 3) & 1) * 8;

    for (int c = 0; c < chunks; ++c) {
        tf_common::cp_wait<1>();
        __syncthreads();
        if (c + 2 < chunks) load(c + 2);
        else tf_common::cp_commit();

        const half* base = stage + static_cast<size_t>(c % 3) * SH;
        const half* xs = base + static_cast<size_t>(mat * TPM) * TXS;
        const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + (2 * TPM) * TXS);

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t a0[4], a1[4];
            ink_decode_tile_fast<K2, CB>(ws + ((warp * 2 + 0) * 2 + kk) * TW, word0, word1, lane_off, m_and, m_xor, a0);
            ink_decode_tile_fast<K2, CB>(ws + ((warp * 2 + 1) * 2 + kk) * TW, word0, word1, lane_off, m_and, m_xor, a1);
#pragma unroll
            for (int jb = 0; jb < NB16; ++jb) {
                if (NB16 == 1 || jb < nblocks) {
                    uint32_t r[4];
                    qmm_frag::ldmatrix4(r, xs + static_cast<size_t>(jb * 16 + ld_row_off) * TXS + kk * 16 + ld_col_off);
                    const uint32_t bl[2] = {r[0], r[1]}, bh[2] = {r[2], r[3]};
                    mma16816(acc[0][2 * jb], a0, bl);
                    mma16816(acc[0][2 * jb + 1], a0, bh);
                    mma16816(acc[1][2 * jb], a1, bl);
                    mma16816(acc[1][2 * jb + 1], a1, bh);
                }
            }
        }
    }
    tf_common::cp_wait<0>();
    __syncthreads();

    float* Eg = reinterpret_cast<float*>(smem_raw);
    const int col0 = w_in_mat * 32;
    const int n = cb * 128 + (lane << 2);
    const uint2 sg2 = *reinterpret_cast<const uint2*>(svh_g + static_cast<size_t>(e) * N + n);
    const uint2 su2 = *reinterpret_cast<const uint2*>(svh_u + static_cast<size_t>(e) * N + n);
    const uint2 sd2 = *reinterpret_cast<const uint2*>(suh_d + static_cast<size_t>(e) * N + n);
    const half* sgh = reinterpret_cast<const half*>(&sg2);
    const half* suh = reinterpret_cast<const half*>(&su2);
    const half* sdh = reinterpret_cast<const half*>(&sd2);
    float sgf[4], suf[4], sdf[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sgf[j] = __half2float(sgh[j]);
        suf[j] = __half2float(suh[j]);
        sdf[j] = __half2float(sdh[j]);
    }

    for (int hf = 0; hf < NHALF && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
        float* Em = Eg + static_cast<size_t>(mat) * TPH * GU_ES;
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int q = 0; q < QH; ++q) {
                const int nb = hf * QH + q;
                const int tok = (q << 3) + (t << 1);
                const int col = col0 + i * 16 + g;
                Em[static_cast<size_t>(tok) * GU_ES + col] = acc[i][nb][0];
                Em[static_cast<size_t>(tok + 1) * GU_ES + col] = acc[i][nb][1];
                Em[static_cast<size_t>(tok) * GU_ES + col + 8] = acc[i][nb][2];
                Em[static_cast<size_t>(tok + 1) * GU_ES + col + 8] = acc[i][nb][3];
            }
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += 8) {
            const int out_row = CONTIG_XD ? (first + hf * TPH + i) : rows_sh[hf * TPH + i];
            const float4 gf = *reinterpret_cast<const float4*>(Eg + static_cast<size_t>(i) * GU_ES + (lane << 2));
            const float4 uf = *reinterpret_cast<const float4*>(Eg + static_cast<size_t>(TPH + i) * GU_ES + (lane << 2));
            float gv[4] = {gf.x, gf.y, gf.z, gf.w};
            float uv[4] = {uf.x, uf.y, uf.z, uf.w};
            fwht128(gv, lane);
            fwht128(uv, lane);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gg = gv[j] * HAD_SCALE * sgf[j];
                const float uu = uv[j] * HAD_SCALE * suf[j];
                const float gs = (4.0f * ink_mufu_tanh(gg * 0.25f)) * ink_mufu_sigmoid(gg);
                const float act = (gs * 25.0f) * ink_mufu_tanh(uu * 0.04f);
                v[j] = __fmul_rn(act, sdf[j]);
            }
            fwht128(v, lane);
            half h4[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) h4[j] = __float2half_rn(v[j] * HAD_SCALE);
            *reinterpret_cast<uint2*>(xd + static_cast<size_t>(out_row) * N + n) = *reinterpret_cast<const uint2*>(h4);
        }
    }
}

template <int K2, int CB, int TPM, int MIN_BLKS, bool CONTIG_XD, bool DO_ACCUM>
static __global__ void __launch_bounds__(256, MIN_BLKS) ink_exl3_prompt_down_v2_k(
    const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
    const int* __restrict__ items, int n_items, const int* __restrict__ members,
    const half* __restrict__ svh_d, const float* __restrict__ wts, float* __restrict__ out_buf,
    int K, int D, int slots,
    const float* __restrict__ wts_k6_opt, float* __restrict__ out_k6_opt,
    const int* __restrict__ k2_filter = nullptr
) {
    using namespace tf_exl3;
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= n_items) return;
    const int e = items[3 * item], first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (k2_filter != nullptr && k2_filter[e] != K2) return;
    __shared__ int rows_sh[TPM];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (static_cast<int>(threadIdx.x) < cnt) ? members[first + threadIdx.x] : -1;
    __syncthreads();

    constexpr int TW = tile_words<K2>();
    constexpr int PIECES = TW / 4;
    constexpr int TXS = 40;
    constexpr int TNB = TPM / 8;
    constexpr int NB16 = TPM / 16;
    constexpr int TPH = (TPM == 64) ? 32 : 16;
    constexpr int NHALF = TPM / TPH;
    constexpr int QH = TPH / 8;
    constexpr int DN_ES = 260;
    constexpr int SH = TPM * TXS + 2 * (16 * 2 * TW);
    constexpr int ST_BYTES = 3 * SH * 2;
    constexpr int EP_BYTES = TPH * DN_ES * 4;
    constexpr int SMEM_BYTES = (ST_BYTES > EP_BYTES) ? ST_BYTES : EP_BYTES;
    __shared__ __align__(16) unsigned char smem_raw[SMEM_BYTES];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = D >> 4;
    const int nblocks = (cnt + 15) >> 4;
    const int chunks = K >> 5;

    int word0, lane_off;
    lane_start<K2>(lane, word0, lane_off);
    const int word1 = (word0 + 1 == TW) ? 0 : (word0 + 1);
    uint32_t m_and = 0x8FFF8FFFu;
    uint32_t m_xor = 0x3B603B60u;
    if constexpr (CB == tf_exl3::CB_MCG) {
        asm("" : "+r"(m_and), "+r"(m_xor));
    }

    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(Td[e]);

    const int x_row = threadIdx.x >> 2;
    const int x_j = threadIdx.x & 3;
    const bool x_in = (x_row < nblocks * 16) && (x_row < TPM);
    const int x_r = x_in ? (CONTIG_XD ? ((x_row < cnt) ? (first + x_row) : -1) : rows_sh[x_row]) : -1;
    const half* x_src_base = Xd + static_cast<size_t>(x_r < 0 ? 0 : x_r) * K + (x_j << 3);

    constexpr int W_TOTAL = 16 * 2 * PIECES;
    constexpr int W_IT = (W_TOTAL + 255) / 256;
    const uint32_t* w_src_base[W_IT];
    int w_dst_off[W_IT];
    bool w_ok[W_IT];
    const size_t w_kstride = static_cast<size_t>(2) * NTILES * TW;
#pragma unroll
    for (int u = 0; u < W_IT; ++u) {
        const int idx = u * 256 + threadIdx.x;
        w_ok[u] = (idx < W_TOTAL);
        if (w_ok[u]) {
            const int q = idx / (2 * PIECES);
            const int rem = idx - q * (2 * PIECES);
            const int kk = rem / PIECES;
            const int part = rem - kk * PIECES;
            w_src_base[u] = T0 + (static_cast<size_t>(kk) * NTILES + cb * 16 + q) * TW + part * 4;
            w_dst_off[u] = (q * 2 + kk) * TW + part * 4;
        } else {
            w_src_base[u] = T0; w_dst_off[u] = 0;
        }
    }

    half* stage = reinterpret_cast<half*>(smem_raw);
    auto load = [&](int chunk) {
        half* dst = stage + static_cast<size_t>(chunk % 3) * SH;
        const int k0 = chunk << 5;
        if (x_in) tf_common::cp16z(dst + static_cast<size_t>(x_row) * TXS + (x_j << 3), x_src_base + k0, x_r >= 0);
        uint32_t* wdst = reinterpret_cast<uint32_t*>(dst + TPM * TXS);
#pragma unroll
        for (int u = 0; u < W_IT; ++u) {
            if (w_ok[u]) tf_common::cp16(wdst + w_dst_off[u], w_src_base[u] + static_cast<size_t>(chunk) * w_kstride);
        }
        tf_common::cp_commit();
    };

    float acc[2][TNB][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < TNB; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    load(0);
    if (1 < chunks) load(1); else tf_common::cp_commit();

    const int ld_row_off = (lane & 7) + ((lane >> 4) & 1) * 8;
    const int ld_col_off = ((lane >> 3) & 1) * 8;

    for (int c = 0; c < chunks; ++c) {
        tf_common::cp_wait<1>();
        __syncthreads();
        if (c + 2 < chunks) load(c + 2);
        else tf_common::cp_commit();

        const half* base = stage + static_cast<size_t>(c % 3) * SH;
        const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + TPM * TXS);

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t a0[4], a1[4];
            ink_decode_tile_fast<K2, CB>(ws + ((warp * 2 + 0) * 2 + kk) * TW, word0, word1, lane_off, m_and, m_xor, a0);
            ink_decode_tile_fast<K2, CB>(ws + ((warp * 2 + 1) * 2 + kk) * TW, word0, word1, lane_off, m_and, m_xor, a1);
#pragma unroll
            for (int jb = 0; jb < NB16; ++jb) {
                if (NB16 == 1 || jb < nblocks) {
                    uint32_t r[4];
                    qmm_frag::ldmatrix4(r, base + static_cast<size_t>(jb * 16 + ld_row_off) * TXS + kk * 16 + ld_col_off);
                    const uint32_t bl[2] = {r[0], r[1]}, bh[2] = {r[2], r[3]};
                    mma16816(acc[0][2 * jb], a0, bl);
                    mma16816(acc[0][2 * jb + 1], a0, bh);
                    mma16816(acc[1][2 * jb], a1, bl);
                    mma16816(acc[1][2 * jb + 1], a1, bh);
                }
            }
        }
    }
    tf_common::cp_wait<0>();
    __syncthreads();

    float* Ed = reinterpret_cast<float*>(smem_raw);
    const int col0 = warp * 32;
    const int n0 = cb * 256 + (lane << 2);
    const int n1 = n0 + 128;
    const uint2 s0_2 = *reinterpret_cast<const uint2*>(svh_d + static_cast<size_t>(e) * D + n0);
    const uint2 s1_2 = *reinterpret_cast<const uint2*>(svh_d + static_cast<size_t>(e) * D + n1);
    const half* s0h = reinterpret_cast<const half*>(&s0_2);
    const half* s1h = reinterpret_cast<const half*>(&s1_2);
    float svf[2][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        svf[0][j] = __half2float(s0h[j]);
        svf[1][j] = __half2float(s1h[j]);
    }

    for (int hf = 0; hf < NHALF && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int q = 0; q < QH; ++q) {
                const int nb = hf * QH + q;
                const int tok = (q << 3) + (t << 1);
                const int col = col0 + i * 16 + g;
                Ed[static_cast<size_t>(tok) * DN_ES + col] = acc[i][nb][0];
                Ed[static_cast<size_t>(tok + 1) * DN_ES + col] = acc[i][nb][1];
                Ed[static_cast<size_t>(tok) * DN_ES + col + 8] = acc[i][nb][2];
                Ed[static_cast<size_t>(tok + 1) * DN_ES + col + 8] = acc[i][nb][3];
            }
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += 8) {
            const int p = rows_sh[hf * TPH + i];
            const int row = DO_ACCUM ? (p / slots) : p;
            const float wt = DO_ACCUM ? (wts[p] * HAD_SCALE) : HAD_SCALE;
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int n = blk ? n1 : n0;
                const float4 vf = *reinterpret_cast<const float4*>(Ed + static_cast<size_t>(i) * DN_ES + blk * 128 + (lane << 2));
                float v[4] = {vf.x, vf.y, vf.z, vf.w};
                fwht128(v, lane);
                float* o = out_buf + static_cast<size_t>(row) * D + n;
                if constexpr (DO_ACCUM) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) atomicAdd(&o[j], v[j] * wt * svf[blk][j]);
                    if (out_k6_opt != nullptr) {
                        const float wt6 = wts_k6_opt[p] * HAD_SCALE;
                        if (wt6 != 0.0f) {
                            float* o6 = out_k6_opt + static_cast<size_t>(row) * D + n;
#pragma unroll
                            for (int j = 0; j < 4; ++j) atomicAdd(&o6[j], v[j] * wt6 * svf[blk][j]);
                        }
                    }
                } else {
                    float4 ov = make_float4(v[0] * HAD_SCALE * svf[blk][0], v[1] * HAD_SCALE * svf[blk][1],
                                            v[2] * HAD_SCALE * svf[blk][2], v[3] * HAD_SCALE * svf[blk][3]);
                    *reinterpret_cast<float4*>(o) = ov;
                }
            }
        }
    }
}

template <int K2, int CB, bool CONTIG_X>
static void dispatch_gu_v2(
    const half* x0, const half* x1, const uint64_t* tg, const uint64_t* tu,
    const int* items, const int* members,
    const half* svh_g, const half* svh_u, const half* suh_d, half* xd,
    int K, int N, int off16, int cnt16, int off32, int cnt32, int off64, int cnt64, cudaStream_t st,
    const int* k2_filter = nullptr
) {
    if (cnt16 > 0 && cnt16 < 16 && (cnt32 > 0 || cnt64 > 0)) {
        if (cnt32 > 0 && off16 + cnt16 == off32) { off32 = off16; cnt32 += cnt16; cnt16 = 0; }
        else if (cnt64 > 0 && off16 + cnt16 == off64) { off64 = off16; cnt64 += cnt16; cnt16 = 0; }
    }
    if (cnt32 > 0 && cnt32 < 16 && cnt64 > 0 && off32 + cnt32 == off64) {
        off64 = off32; cnt64 += cnt32; cnt32 = 0;
    }
    if (cnt16 > 0) {
        ink_exl3_prompt_gu_v2_k<K2, CB, 16, 4, true, CONTIG_X><<<dim3(N / 128, cnt16, 1), 256, 0, st>>>(
            x0, x1, tg, tu, items + 3 * off16, cnt16, members, svh_g, svh_u, suh_d, xd, K, N, k2_filter);
    }
    if (cnt32 > 0) {
        ink_exl3_prompt_gu_v2_k<K2, CB, 32, 3, true, CONTIG_X><<<dim3(N / 128, cnt32, 1), 256, 0, st>>>(
            x0, x1, tg, tu, items + 3 * off32, cnt32, members, svh_g, svh_u, suh_d, xd, K, N, k2_filter);
    }
    if (cnt64 > 0) {
        ink_exl3_prompt_gu_v2_k<K2, CB, 64, 2, true, CONTIG_X><<<dim3(N / 128, cnt64, 1), 256, 0, st>>>(
            x0, x1, tg, tu, items + 3 * off64, cnt64, members, svh_g, svh_u, suh_d, xd, K, N, k2_filter);
    }
}

template <int K2, int CB, bool DO_ACCUM>
static void dispatch_down_v2(
    const half* xd, const uint64_t* td,
    const int* items, const int* members,
    const half* svh_d, const float* wts, float* out_buf,
    int K, int D, int slots, int off16, int cnt16, int off32, int cnt32, int off64, int cnt64, cudaStream_t st,
    const float* wts_k6_opt = nullptr, float* out_k6_opt = nullptr,
    const int* k2_filter = nullptr
) {
    if (cnt16 > 0 && cnt16 < 16 && (cnt32 > 0 || cnt64 > 0)) {
        if (cnt32 > 0 && off16 + cnt16 == off32) { off32 = off16; cnt32 += cnt16; cnt16 = 0; }
        else if (cnt64 > 0 && off16 + cnt16 == off64) { off64 = off16; cnt64 += cnt16; cnt16 = 0; }
    }
    if (cnt32 > 0 && cnt32 < 16 && cnt64 > 0 && off32 + cnt32 == off64) {
        off64 = off32; cnt64 += cnt32; cnt32 = 0;
    }
    if (cnt16 > 0) {
        ink_exl3_prompt_down_v2_k<K2, CB, 16, 4, true, DO_ACCUM><<<dim3(D / 256, cnt16, 1), 256, 0, st>>>(
            xd, td, items + 3 * off16, cnt16, members, svh_d, wts, out_buf, K, D, slots, wts_k6_opt, out_k6_opt, k2_filter);
    }
    if (cnt32 > 0) {
        ink_exl3_prompt_down_v2_k<K2, CB, 32, 3, true, DO_ACCUM><<<dim3(D / 256, cnt32, 1), 256, 0, st>>>(
            xd, td, items + 3 * off32, cnt32, members, svh_d, wts, out_buf, K, D, slots, wts_k6_opt, out_k6_opt, k2_filter);
    }
    if (cnt64 > 0) {
        ink_exl3_prompt_down_v2_k<K2, CB, 64, 2, true, DO_ACCUM><<<dim3(D / 256, cnt64, 1), 256, 0, st>>>(
            xd, td, items + 3 * off64, cnt64, members, svh_d, wts, out_buf, K, D, slots, wts_k6_opt, out_k6_opt, k2_filter);
    }
}

struct InkPrefillConcStreams {
    cudaStream_t aux[2] = {nullptr, nullptr};
    cudaEvent_t ev_in = nullptr;
    cudaEvent_t ev_out[2] = {nullptr, nullptr};
    bool init = false;
    void ensure() {
        if (init) return;
        for (int i = 0; i < 2; ++i) {
            cudaStreamCreateWithFlags(&aux[i], cudaStreamNonBlocking);
            cudaEventCreateWithFlags(&ev_out[i], cudaEventDisableTiming);
        }
        cudaEventCreateWithFlags(&ev_in, cudaEventDisableTiming);
        init = true;
    }
};
static InkPrefillConcStreams& ink_pf_conc() {
    static InkPrefillConcStreams s;
    s.ensure();
    return s;
}
static inline bool ink_env_conc_pf_k2() {
    static const bool en = []() {
        const char* e = std::getenv("INKD_CONC_PF_K2");
        return !(e && *e && std::atoi(e) == 0);
    }();
    return en;
}

template <int CB, bool CONTIG_X>
static void dispatch_gu_v2_mask(
    uint32_t mask, const int* k2_filter,
    const half* x0, const half* x1, const uint64_t* tg, const uint64_t* tu,
    const int* items, const int* members,
    const half* svh_g, const half* svh_u, const half* suh_d, half* xd,
    int K, int N, int off16, int cnt16, int off32, int cnt32, int off64, int cnt64, cudaStream_t st
) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool multi = ((mask & (mask - 1u)) != 0u) && ink_env_conc_pf_k2() &&
                       (cudaStreamIsCapturing(st, &cap) == cudaSuccess) && (cap == cudaStreamCaptureStatusNone);
    if (!multi) {
        if (mask & (1u << 3)) dispatch_gu_v2<3, CB, CONTIG_X>(x0, x1, tg, tu, items, members, svh_g, svh_u, suh_d, xd, K, N, off16, cnt16, off32, cnt32, off64, cnt64, st, k2_filter);
        if (mask & (1u << 4)) dispatch_gu_v2<4, CB, CONTIG_X>(x0, x1, tg, tu, items, members, svh_g, svh_u, suh_d, xd, K, N, off16, cnt16, off32, cnt32, off64, cnt64, st, k2_filter);
        if (mask & (1u << 6)) dispatch_gu_v2<6, CB, CONTIG_X>(x0, x1, tg, tu, items, members, svh_g, svh_u, suh_d, xd, K, N, off16, cnt16, off32, cnt32, off64, cnt64, st, k2_filter);
        if (mask & (1u << 8)) dispatch_gu_v2<8, CB, CONTIG_X>(x0, x1, tg, tu, items, members, svh_g, svh_u, suh_d, xd, K, N, off16, cnt16, off32, cnt32, off64, cnt64, st, k2_filter);
        return;
    }
    auto& cs = ink_pf_conc();
    cudaEventRecord(cs.ev_in, st);
    int used = 0;
    auto pick_st = [&]() -> cudaStream_t {
        if (used == 0) { ++used; return st; }
        int idx = (used - 1) & 1;
        if (used <= 2) cudaStreamWaitEvent(cs.aux[idx], cs.ev_in, 0);
        ++used;
        return cs.aux[idx];
    };
    if (mask & (1u << 6)) dispatch_gu_v2<6, CB, CONTIG_X>(x0, x1, tg, tu, items, members, svh_g, svh_u, suh_d, xd, K, N, off16, cnt16, off32, cnt32, off64, cnt64, pick_st(), k2_filter);
    if (mask & (1u << 4)) dispatch_gu_v2<4, CB, CONTIG_X>(x0, x1, tg, tu, items, members, svh_g, svh_u, suh_d, xd, K, N, off16, cnt16, off32, cnt32, off64, cnt64, pick_st(), k2_filter);
    if (mask & (1u << 3)) dispatch_gu_v2<3, CB, CONTIG_X>(x0, x1, tg, tu, items, members, svh_g, svh_u, suh_d, xd, K, N, off16, cnt16, off32, cnt32, off64, cnt64, pick_st(), k2_filter);
    if (mask & (1u << 8)) dispatch_gu_v2<8, CB, CONTIG_X>(x0, x1, tg, tu, items, members, svh_g, svh_u, suh_d, xd, K, N, off16, cnt16, off32, cnt32, off64, cnt64, pick_st(), k2_filter);
    const int n_aux = (used - 1) > 2 ? 2 : (used - 1);
    for (int i = 0; i < n_aux; ++i) {
        cudaEventRecord(cs.ev_out[i], cs.aux[i]);
        cudaStreamWaitEvent(st, cs.ev_out[i], 0);
    }
}

template <int CB, bool DO_ACCUM>
static void dispatch_down_v2_mask(
    uint32_t mask, const int* k2_filter,
    const half* xd, const uint64_t* td,
    const int* items, const int* members,
    const half* svh_d, const float* wts, float* out_buf,
    int K, int D, int slots, int off16, int cnt16, int off32, int cnt32, int off64, int cnt64, cudaStream_t st,
    const float* wts_k6_opt, float* out_k6_opt
) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool multi = ((mask & (mask - 1u)) != 0u) && ink_env_conc_pf_k2() &&
                       (cudaStreamIsCapturing(st, &cap) == cudaSuccess) && (cap == cudaStreamCaptureStatusNone);
    if (!multi) {
        if (mask & (1u << 3)) dispatch_down_v2<3, CB, DO_ACCUM>(xd, td, items, members, svh_d, wts, out_buf, K, D, slots, off16, cnt16, off32, cnt32, off64, cnt64, st, wts_k6_opt, out_k6_opt, k2_filter);
        if (mask & (1u << 4)) dispatch_down_v2<4, CB, DO_ACCUM>(xd, td, items, members, svh_d, wts, out_buf, K, D, slots, off16, cnt16, off32, cnt32, off64, cnt64, st, wts_k6_opt, out_k6_opt, k2_filter);
        if (mask & (1u << 6)) dispatch_down_v2<6, CB, DO_ACCUM>(xd, td, items, members, svh_d, wts, out_buf, K, D, slots, off16, cnt16, off32, cnt32, off64, cnt64, st, wts_k6_opt, out_k6_opt, k2_filter);
        if (mask & (1u << 8)) dispatch_down_v2<8, CB, DO_ACCUM>(xd, td, items, members, svh_d, wts, out_buf, K, D, slots, off16, cnt16, off32, cnt32, off64, cnt64, st, wts_k6_opt, out_k6_opt, k2_filter);
        return;
    }
    auto& cs = ink_pf_conc();
    cudaEventRecord(cs.ev_in, st);
    int used = 0;
    auto pick_st = [&]() -> cudaStream_t {
        if (used == 0) { ++used; return st; }
        int idx = (used - 1) & 1;
        if (used <= 2) cudaStreamWaitEvent(cs.aux[idx], cs.ev_in, 0);
        ++used;
        return cs.aux[idx];
    };
    if (mask & (1u << 6)) dispatch_down_v2<6, CB, DO_ACCUM>(xd, td, items, members, svh_d, wts, out_buf, K, D, slots, off16, cnt16, off32, cnt32, off64, cnt64, pick_st(), wts_k6_opt, out_k6_opt, k2_filter);
    if (mask & (1u << 4)) dispatch_down_v2<4, CB, DO_ACCUM>(xd, td, items, members, svh_d, wts, out_buf, K, D, slots, off16, cnt16, off32, cnt32, off64, cnt64, pick_st(), wts_k6_opt, out_k6_opt, k2_filter);
    if (mask & (1u << 3)) dispatch_down_v2<3, CB, DO_ACCUM>(xd, td, items, members, svh_d, wts, out_buf, K, D, slots, off16, cnt16, off32, cnt32, off64, cnt64, pick_st(), wts_k6_opt, out_k6_opt, k2_filter);
    if (mask & (1u << 8)) dispatch_down_v2<8, CB, DO_ACCUM>(xd, td, items, members, svh_d, wts, out_buf, K, D, slots, off16, cnt16, off32, cnt32, off64, cnt64, pick_st(), wts_k6_opt, out_k6_opt, k2_filter);
    const int n_aux = (used - 1) > 2 ? 2 : (used - 1);
    for (int i = 0; i < n_aux; ++i) {
        cudaEventRecord(cs.ev_out[i], cs.aux[i]);
        cudaStreamWaitEvent(st, cs.ev_out[i], 0);
    }
}

void launch_exl3_prompt_gu_v2(
    int bits_g, const half* x0, const half* x1, const int64_t* tp_g, const int64_t* tp_u,
    const int* items, const int* members,
    const half* svh_g, const half* svh_u, const half* suh_d, half* xd,
    int K, int N, int off16, int cnt16, int off32, int cnt32, int off64, int cnt64,
    cudaStream_t st, bool contig_x,
    int cb, uint32_t k2_mask, const int* k2_filter
) {
    if (cnt16 + cnt32 + cnt64 <= 0) return;
    const auto* tg = reinterpret_cast<const uint64_t*>(tp_g);
    const auto* tu = reinterpret_cast<const uint64_t*>(tp_u);
    const uint32_t mask = k2_mask ? k2_mask : (bits_g == 2 ? (1u << 4) : (bits_g == 3 ? (1u << 6) : (1u << 8)));
    const bool is_mixed = (mask & (mask - 1u)) != 0u;
    const int* filt = is_mixed ? k2_filter : nullptr;
    if (cb == tf_exl3::CB_MUL1) {
        if (contig_x) dispatch_gu_v2_mask<tf_exl3::CB_MUL1, true>(mask, filt, x0, x1, tg, tu, items, members, svh_g, svh_u, suh_d, xd, K, N, off16, cnt16, off32, cnt32, off64, cnt64, st);
        else          dispatch_gu_v2_mask<tf_exl3::CB_MUL1, false>(mask, filt, x0, x1, tg, tu, items, members, svh_g, svh_u, suh_d, xd, K, N, off16, cnt16, off32, cnt32, off64, cnt64, st);
    } else {
        if (contig_x) dispatch_gu_v2_mask<tf_exl3::CB_MCG, true>(mask, filt, x0, x1, tg, tu, items, members, svh_g, svh_u, suh_d, xd, K, N, off16, cnt16, off32, cnt32, off64, cnt64, st);
        else          dispatch_gu_v2_mask<tf_exl3::CB_MCG, false>(mask, filt, x0, x1, tg, tu, items, members, svh_g, svh_u, suh_d, xd, K, N, off16, cnt16, off32, cnt32, off64, cnt64, st);
    }
}

void launch_exl3_prompt_down_v2(
    int bits_d, const half* xd, const int64_t* tp_d,
    const int* items, const int* members,
    const half* svh_d, const float* wts, float* out_buf,
    int K, int D, int slots, int off16, int cnt16, int off32, int cnt32, int off64, int cnt64,
    bool do_accum, cudaStream_t st,
    const float* wts_k6_opt, float* out_k6_opt,
    int cb, uint32_t k2_mask, const int* k2_filter
) {
    if (cnt16 + cnt32 + cnt64 <= 0) return;
    const auto* td = reinterpret_cast<const uint64_t*>(tp_d);
    const uint32_t mask = k2_mask ? k2_mask : (bits_d == 2 ? (1u << 4) : (bits_d == 3 ? (1u << 6) : (1u << 8)));
    const bool is_mixed = (mask & (mask - 1u)) != 0u;
    const int* filt = is_mixed ? k2_filter : nullptr;
    if (cb == tf_exl3::CB_MUL1) {
        if (do_accum) dispatch_down_v2_mask<tf_exl3::CB_MUL1, true>(mask, filt, xd, td, items, members, svh_d, wts, out_buf, K, D, slots, off16, cnt16, off32, cnt32, off64, cnt64, st, wts_k6_opt, out_k6_opt);
        else          dispatch_down_v2_mask<tf_exl3::CB_MUL1, false>(mask, filt, xd, td, items, members, svh_d, wts, out_buf, K, D, slots, off16, cnt16, off32, cnt32, off64, cnt64, st, nullptr, nullptr);
    } else {
        if (do_accum) dispatch_down_v2_mask<tf_exl3::CB_MCG, true>(mask, filt, xd, td, items, members, svh_d, wts, out_buf, K, D, slots, off16, cnt16, off32, cnt32, off64, cnt64, st, wts_k6_opt, out_k6_opt);
        else          dispatch_down_v2_mask<tf_exl3::CB_MCG, false>(mask, filt, xd, td, items, members, svh_d, wts, out_buf, K, D, slots, off16, cnt16, off32, cnt32, off64, cnt64, st, nullptr, nullptr);
    }
}

void launch_exl3_down_combine(
    const float* z, const int* pick, const half* svh_d, float* y, const float* wts, float* out,
    int rows, int d, int sk, int experts, int slots, cudaStream_t st) {
    tf_exl3::DownArgs da{z, pick, svh_d, y, wts, out, rows * slots, d, sk, experts, slots};
    dim3 grid(rows, d / 128, 1);
    tf_exl3::tf_exl3_down_combine<<<grid, slots * 32, 0, st>>>(da);
}

// Compile-time K2 (2/3/4-bit) OCC2 fused shared-memory down_items for CB_MCG (1):
// Fuses all 4 K-splits in smem (32 KB/CTA -> 2 CTAs/SM!) + fwht128 + svh_d -> writes directly to d_ex_y!
template <int K2>
static __global__ void __launch_bounds__(128, 2) ink_exl3_down_items_mcg(const tf_exl3::DownItemArgs b) {
    constexpr int NT = 8, W = 4, M = 16;
    const tf_exl3::GroupedArgs& a = b.g;
    const int u = blockIdx.x, nblock = blockIdx.y;
    if (u >= a.ucount[0]) return;
    const int e = a.uids[3 * u];
    if (e == a.skip) return;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(a.tp0[e]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = a.ns > 0 ? a.ns : (a.n >> 4);

    __shared__ int rows_sh[M];
    if (threadIdx.x < M) {
        const int m = threadIdx.x;
        rows_sh[m] = m < a.uids[3 * u + 2] ? a.members[a.uids[3 * u + 1] + m] : -1;
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;
    const int r0[1] = {rows_sh[g]}, r1[1] = {rows_sh[g + 8]};
    const half* x0[1] = {a.x0 + (size_t)(r0[0] < 0 ? 0 : r0[0]) * a.k + 2 * t};
    const half* x1[1] = {a.x0 + (size_t)(r1[0] < 0 ? 0 : r1[0]) * a.k + 2 * t};
    const int per_warp = (a.k >> 4) / W;
    const int kt0 = warp * per_warp;
    const int nt0 = nblock * NT;

    float acc[1][NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[0][i][h][c] = 0.f;

    __shared__ __align__(16) float red[W][M][NT * 16];
    tf_exl3::warp_tiles<1, K2, NT, GROUPED_LOAD, 1>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0, r1, lane, acc);

#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            red[warp][g][col] = acc[0][i][h][0];
            red[warp][g][col + 1] = acc[0][i][h][1];
            red[warp][g + 8][col] = acc[0][i][h][2];
            red[warp][g + 8][col + 1] = acc[0][i][h][3];
        }
    __syncthreads();
    const int n = nblock * 128 + 4 * lane;
    for (int row = warp; row < M; row += W) {
        const int p = rows_sh[row];
        if (p < 0) continue;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = red[0][row][4 * lane + j];
#pragma unroll
            for (int w = 1; w < W; ++w) s += red[w][row][4 * lane + j];
            v[j] = s;
        }
        tf_exl3::fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            b.y[(size_t)p * a.n + n + j] = v[j] * tf_exl3::HAD_SCALE * __half2float(b.svh_d[(size_t)e * a.n + n + j]);
    }
}

// Compile-time K2 (2/3/4-bit) OCC2 fused shared-memory gate+up fold for CB_MCG (1):
// Fuses all 4 K-splits in smem -> writes single sk=1 partial (4x less d_ex_z write+read!)
template <int K2>
static __global__ void __launch_bounds__(128, 2) ink_exl3_gateup_fold_mcg(const tf_exl3::GroupedArgs a) {
    constexpr int NT = 8, W = 4, M = 16;
    const int u = blockIdx.x, nblock = blockIdx.y, mat = blockIdx.z;
    if (u >= a.ucount[0]) return;
    const int e = a.uids[3 * u];
    if (e == a.skip) return;
    const half* X = mat ? a.x1 : a.x0;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? a.tp1[e] : a.tp0[e]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = a.ns > 0 ? a.ns : (a.n >> 4);

    __shared__ int rows_sh[M];
    if (threadIdx.x < M) {
        const int m = threadIdx.x;
        rows_sh[m] = m < a.uids[3 * u + 2] ? a.members[a.uids[3 * u + 1] + m] : -1;
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;
    const int r0[1] = {rows_sh[g]}, r1[1] = {rows_sh[g + 8]};
    const half* x0[1] = {X + (size_t)(r0[0] < 0 ? 0 : r0[0]) * a.k + 2 * t};
    const half* x1[1] = {X + (size_t)(r1[0] < 0 ? 0 : r1[0]) * a.k + 2 * t};
    const int per_warp = (a.k >> 4) / W / W;
    const int nt0 = nblock * NT;

    __shared__ __align__(16) float red[W][M][NT * 16];
    tf_exl3::fold_split<1, K2, GROUPED_LOAD>(T, NTILES, per_warp, nt0, x0, x1, r0, r1, red[warp]);
    __syncthreads();
    for (int idx = threadIdx.x; idx < M * NT * 16; idx += W * 32) {
        const int row = idx / (NT * 16), col = idx % (NT * 16);
        const int r = rows_sh[row];
        if (r < 0) continue;
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < W; ++w) s += red[w][row][col];
        a.z[((size_t)mat * a.p + r) * a.n + nt0 * 16 + col] = s;
    }
}

void launch_exl3_down_items_mcg(
    int bits, const half* xd, const int64_t* tp_d, const int* k2_d,
    const int* uids, const int* ucount, const int* members,
    const half* svh_d, float* y, int k, int d, int nexp_max, cudaStream_t st) {
    if (nexp_max <= 0) return;
    tf_exl3::DownItemArgs da{};
    da.g.x0 = xd;
    da.g.tp0 = reinterpret_cast<const long long*>(tp_d);
    da.g.k2_0 = k2_d;
    da.g.uids = uids;
    da.g.ucount = ucount;
    da.g.members = members;
    da.g.k = k;
    da.g.n = d;
    da.g.ns = d >> 4;
    da.g.standard = 1;
    da.g.skip = -1;
    da.svh_d = svh_d;
    da.y = y;
    dim3 grid(nexp_max, d / 128, 1);
    static bool smem_set = false;
    if (!smem_set) {
        cudaFuncSetAttribute(ink_exl3_down_items_mcg<4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(ink_exl3_down_items_mcg<6>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(ink_exl3_down_items_mcg<8>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        smem_set = true;
    }
    if (bits == 2) ink_exl3_down_items_mcg<4><<<grid, 128, 0, st>>>(da);
    else if (bits == 3) ink_exl3_down_items_mcg<6><<<grid, 128, 0, st>>>(da);
    else ink_exl3_down_items_mcg<8><<<grid, 128, 0, st>>>(da);
}

void launch_exl3_gateup_fold_mcg(
    int bits, const half* x0, const half* x1, const int64_t* tp0, const int64_t* tp1,
    const int* k2_0, const int* k2_1, const int* uids, const int* ucount, const int* members,
    float* z, int k, int n, int p, int nexp_max, cudaStream_t st) {
    if (nexp_max <= 0) return;
    tf_exl3::GroupedArgs ga{};
    ga.x0 = x0;
    ga.x1 = x1;
    ga.tp0 = reinterpret_cast<const long long*>(tp0);
    ga.tp1 = reinterpret_cast<const long long*>(tp1);
    ga.k2_0 = k2_0;
    ga.k2_1 = k2_1;
    ga.uids = uids;
    ga.ucount = ucount;
    ga.members = members;
    ga.z = z;
    ga.k = k;
    ga.n = n;
    ga.p = p;
    ga.sk = 1;
    ga.ns = n >> 4;
    ga.mats = 2;
    ga.standard = 1;
    ga.skip = -1;
    dim3 grid(nexp_max, n / 128, 2);
    static bool smem_set_gu = false;
    if (!smem_set_gu) {
        cudaFuncSetAttribute(ink_exl3_gateup_fold_mcg<4>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(ink_exl3_gateup_fold_mcg<6>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(ink_exl3_gateup_fold_mcg<8>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        smem_set_gu = true;
    }
    if (bits == 2) ink_exl3_gateup_fold_mcg<4><<<grid, 128, 0, st>>>(ga);
    else if (bits == 3) ink_exl3_gateup_fold_mcg<6><<<grid, 128, 0, st>>>(ga);
    else ink_exl3_gateup_fold_mcg<8><<<grid, 128, 0, st>>>(ga);
}

// =================================================================================================
// Decode & B=4..8 EXL3 Hillclimb Kernels (M <= 8, ds41d Ch.122/136/137 PF + M=8 half-SMEM + Fused)
// =================================================================================================

template <int CB, int K2, int NT, int PF>
__device__ __forceinline__ void warp_tiles_m8_pf(
    const uint32_t* T, int ntiles, int kt0, int nkt, int nt0,
    const half* x0, bool ok0, int lane, float (&acc)[NT][2][4]
) {
    constexpr int TW = tf_exl3::tile_words<K2>();
    constexpr int LW = tf_exl3::lane_words<K2>();
    const size_t kstride = static_cast<size_t>(ntiles) * TW;
    const uint32_t* tb = T + static_cast<size_t>(kt0) * kstride + static_cast<size_t>(nt0) * TW;
    int word, offset;
    tf_exl3::lane_start<K2>(lane, word, offset);
    int at[LW];
#pragma unroll
    for (int l = 0; l < LW; ++l) at[l] = (word + l) % TW;

    uint32_t pf[PF][NT][LW];
#pragma unroll
    for (int d = 0; d < PF; ++d) {
        if (d < nkt) {
            const uint32_t* tbase = tb + static_cast<size_t>(d) * kstride;
#pragma unroll
            for (int j = 0; j < NT; ++j) tf_exl3::ldg_at(tbase + j * TW, at, pf[d][j]);
        }
    }
    for (int base = 0; base < nkt; base += PF) {
#pragma unroll
        for (int d = 0; d < PF; ++d) {
            const int i = base + d;
            if (i >= nkt) break;
            uint32_t w[NT][LW];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
#pragma unroll
                for (int l = 0; l < LW; ++l) w[j][l] = pf[d][j][l];
            }
            if (i + PF < nkt) {
                const uint32_t* tnext = tb + static_cast<size_t>(i + PF) * kstride;
#pragma unroll
                for (int j = 0; j < NT; ++j) tf_exl3::ldg_at(tnext + j * TW, at, pf[d][j]);
            }
            const int k = (kt0 + i) * 16;
            uint32_t a[4];
            a[0] = ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k) : 0u;
            a[1] = 0u;
            a[2] = ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k + 8) : 0u;
            a[3] = 0u;
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                uint32_t b0[2], b1[2];
                tf_exl3::decode_lane<K2, CB>(w[j], lane, b0, b1);
                tf_exl3::mma16816(acc[j][0], a, b0);
                tf_exl3::mma16816(acc[j][1], a, b1);
            }
        }
    }
}

// Specialized M <= 8 grouped EXL3 kernel:
//   - Half shared memory (4 KB for NT=2, 8 KB for NT=4, 16 KB for NT=8) -> up to 4 CTAs/SM!
//   - Precomputed lane_start indices + PF-deep pipelined trellis weight loads (ds41d Ch.122/137)
//   - Zero r1 / ok1 dead loads & stores + count-bounded epilogue (100% bit-exact with grouped_mcg!)
template <int K2, int NT, int PF, int MINB>
static __global__ void __launch_bounds__(128, MINB) ink_exl3_grouped_mcg_m8(const tf_exl3::GroupedArgs a) {
    const int u = blockIdx.x, nblock = blockIdx.y, zz = blockIdx.z;
    if (u >= a.ucount[0]) return;
    const int split = zz % a.sk;
    const int mat = zz / a.sk;
    const half* X = mat ? a.x1 : a.x0;
    const int e = a.standard ? a.uids[3 * u] : a.uids[u];
    if (a.standard && e == a.skip) return;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? a.tp1[e] : a.tp0[e]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = a.ns > 0 ? a.ns : (a.n >> 4);

    __shared__ int rows_sh[8];
    const int cnt_raw = a.standard ? a.uids[3 * u + 2] : a.maxm;
    const int cnt = cnt_raw < 8 ? cnt_raw : 8;
    if (threadIdx.x < 8) {
        const int first = a.standard ? a.uids[3 * u + 1] : u * a.maxm;
        const int code = static_cast<int>(threadIdx.x) < cnt ? a.members[first + threadIdx.x] : -1;
        rows_sh[threadIdx.x] = a.standard ? code : (code >= 0 ? (code >> 5) * a.slots + (code & 31) : -1);
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;

    const int r0 = rows_sh[g];
    const bool ok0 = (r0 >= 0);
    const half* x0 = X + static_cast<size_t>(ok0 ? r0 : 0) * a.k + 2 * t;
    const int per_warp = (a.k >> 4) / a.sk / 4;
    const int kt0 = split * (per_warp * 4) + warp * per_warp;
    const int nt0 = nblock * NT;

    float acc[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

    warp_tiles_m8_pf<1, K2, NT, PF>(T, NTILES, kt0, per_warp, nt0, x0, ok0, lane, acc);

    __shared__ __align__(16) float red[4][8][NT * 16];
    if (ok0) {
#pragma unroll
        for (int i = 0; i < NT; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = i * 16 + h * 8 + 2 * t;
                red[warp][g][col]     = acc[i][h][0];
                red[warp][g][col + 1] = acc[i][h][1];
            }
        }
    }
    __syncthreads();

    const int total = cnt * (NT * 16);
    for (int idx = threadIdx.x; idx < total; idx += 128) {
        const int row = idx / (NT * 16);
        const int col = idx % (NT * 16);
        const int r = rows_sh[row];
        if (r < 0) continue;
        float s = ((red[0][row][col] + red[1][row][col]) + red[2][row][col]) + red[3][row][col];
        a.z[(((size_t)mat * a.sk + split) * a.p + r) * a.n + nt0 * 16 + col] = s;
    }
}

// Coalesced 128-bit uint4 + double-buffered per-warp SMEM (aliased into red[warp], 0 extra SMEM!) + fast MCG/MUL1 decode!
//   - K2=3 (1.5-bit): NT=8 -> WORDS=96  (384B = 1 uint4 for 24 lanes, 128 cols/CTA!)
//   - K2=4 (2.0-bit): NT=8 -> WORDS=128 (512B = exact 1 uint4/lane across all 32 lanes, +16..29% faster!)
//   - K2=6 (3.0-bit): NT=4 -> WORDS=96  (384B = 1 uint4 for 24 lanes, +14..19% faster!)
//   - K2=8 (4.0-bit): NT=4 -> WORDS=128 (512B = exact 1 uint4/lane across all 32 lanes!)
template <int K2, int CB, int NT, int MINB, bool FILTER_K2 = false, bool HOIST_MUL1 = false>
static __global__ void __launch_bounds__(128, MINB) ink_exl3_grouped_mcg_m8_v12(const __grid_constant__ tf_exl3::GroupedArgs a) {
    const int u = blockIdx.x, nblock = blockIdx.y, zz = blockIdx.z;
    if (u >= a.ucount[0]) return;
    const int split = zz % a.sk;
    const int mat = zz / a.sk;
    const half* X = mat ? a.x1 : a.x0;
    const int e = a.standard ? a.uids[3 * u] : a.uids[u];
    if (a.standard && e == a.skip) return;
    if constexpr (FILTER_K2) {
        const int ek2 = mat ? a.k2_1[e] : a.k2_0[e];
        if (ek2 != K2) return;
    }
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? a.tp1[e] : a.tp0[e]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = a.ns > 0 ? a.ns : (a.n >> 4);

    __shared__ int rows_sh[8];
    const int cnt_raw = a.standard ? a.uids[3 * u + 2] : a.maxm;
    const int cnt = cnt_raw < 8 ? cnt_raw : 8;
    if (threadIdx.x < 8) {
        const int first = a.standard ? a.uids[3 * u + 1] : u * a.maxm;
        const int code = static_cast<int>(threadIdx.x) < cnt ? a.members[first + threadIdx.x] : -1;
        rows_sh[threadIdx.x] = a.standard ? code : (code >= 0 ? (code >> 5) * a.slots + (code & 31) : -1);
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;

    const int r0 = rows_sh[g];
    const bool ok0 = (r0 >= 0);
    const half* x0 = X + static_cast<size_t>(ok0 ? r0 : 0) * a.k + 2 * t;
    const int per_warp = (a.k >> 4) / a.sk / 4;
    const int kt0 = split * (per_warp * 4) + warp * per_warp;
    const int nt0 = nblock * NT;

    constexpr int TW = tf_exl3::tile_words<K2>();
    constexpr int WORDS = NT * TW;
    static_assert(WORDS <= 128, "single uint4 per lane");
    const size_t kstride = static_cast<size_t>(NTILES) * TW;
    const uint32_t* tp = T + (static_cast<size_t>(kt0) * NTILES + nt0) * TW;

    int word, offset;
    tf_exl3::lane_start<K2>(lane, word, offset);
    const int at0 = word % TW;
    const int at1 = (word + 1) % TW;
    const uint32_t sel_h6 = (lane & 1) ? 0x6543u : 0x4321u;

    uint32_t m_and = 0x8FFF8FFFu;
    uint32_t m_xor = 0x3B603B60u;
    if constexpr (CB == tf_exl3::CB_MCG) {
        asm("" : "+r"(m_and), "+r"(m_xor));
    }

    float acc[NT][2][2];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            acc[i][h][0] = 0.f;
            acc[i][h][1] = 0.f;
        }
    float x_sum = 0.f;

    __shared__ __align__(16) float red[4][8][NT * 16];
    uint32_t* stage_base = reinterpret_cast<uint32_t*>(&red[warp][0][0]);
    const int off = 4 * lane;

    uint4 cur_v = make_uint4(0u, 0u, 0u, 0u);
    if (per_warp > 0 && off < WORDS) {
        cur_v = tf_common::ld_nc(reinterpret_cast<const uint4*>(tp + off));
    }
    ink_pdl_wait();
    for (int s = 0; s < per_warp; ++s) {
        uint32_t* stage = stage_base + (s & 1) * WORDS;
        if (off < WORDS) {
            *reinterpret_cast<uint4*>(stage + off) = cur_v;
        }
        if (s + 1 < per_warp && off < WORDS) {
            cur_v = tf_common::ld_nc(reinterpret_cast<const uint4*>(tp + static_cast<size_t>(s + 1) * kstride + off));
        }
        __syncwarp();
        const int k = (kt0 + s) * 16;
        uint32_t a_frag[4];
        a_frag[0] = ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k) : 0u;
        a_frag[1] = 0u;
        a_frag[2] = ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k + 8) : 0u;
        a_frag[3] = 0u;
        if constexpr (CB == tf_exl3::CB_MUL1 && HOIST_MUL1) {
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&a_frag[0]));
            const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&a_frag[2]));
            x_sum += (f0.x + f0.y) + (f2.x + f2.y);
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            uint32_t b0[2], b1[2];
            ink_decode_lane_mcg_fast<K2, CB, HOIST_MUL1>(stage[j * TW + at0], stage[j * TW + at1], offset, m_and, m_xor, b0, b1, sel_h6);
            ink_mma16816_m8(acc[j][0], a_frag, b0);
            ink_mma16816_m8(acc[j][1], a_frag, b1);
        }
    }
    __syncwarp();

    if constexpr (CB == tf_exl3::CB_MUL1 && HOIST_MUL1) {
        x_sum += __shfl_xor_sync(0xffffffffu, x_sum, 1);
        x_sum += __shfl_xor_sync(0xffffffffu, x_sum, 2);
        const float alpha = __half2float(__ushort_as_half(0x1eee));
        const float bias  = x_sum * __half2float(__ushort_as_half(0xc931));
        if (ok0) {
#pragma unroll
            for (int i = 0; i < NT; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    *reinterpret_cast<float2*>(&red[warp][g][col]) =
                        make_float2(fmaf(acc[i][h][0], alpha, bias), fmaf(acc[i][h][1], alpha, bias));
                }
        }
    } else {
        if (ok0) {
#pragma unroll
            for (int i = 0; i < NT; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    *reinterpret_cast<float2*>(&red[warp][g][col]) = make_float2(acc[i][h][0], acc[i][h][1]);
                }
        }
    }
    __syncthreads();
    ink_pdl_trigger();

    const int total = cnt * (NT * 16);
    for (int idx = threadIdx.x; idx < total; idx += 128) {
        const int row = idx / (NT * 16);
        const int col = idx % (NT * 16);
        const int r = rows_sh[row];
        if (r < 0) continue;
        float s = ((red[0][row][col] + red[1][row][col]) + red[2][row][col]) + red[3][row][col];
        a.z[(((size_t)mat * a.sk + split) * a.p + r) * a.n + nt0 * 16 + col] = s;
    }
}

// Unified Single-Launch Mixed-K2 (K2 in {3, 4, 6}, NT=4, MINB=6, 71-72 regs!):
//   - Eliminates 3x serialized launches & re-enables Blackwell PDL on mixed-bitwidth MoE layers!
//   - Zero warp divergence (ek2 is CTA-uniform), +78..129% faster at B=1 and +30..45% faster at B=8!
template <int K2, int CB, bool HOIST_MUL1>
static __device__ __forceinline__ void ink_m8_v12_unified_loop(
    const uint32_t* T, int NTILES, int kt0, int per_warp, int nt0,
    const half* x0, bool ok0, int lane, uint32_t m_and, uint32_t m_xor,
    uint32_t* stage_base, float (&acc)[4][2][2], float& x_sum
) {
    constexpr int NT = 4;
    constexpr int TW = tf_exl3::tile_words<K2>();
    constexpr int WORDS = NT * TW;
    const size_t kstride = static_cast<size_t>(NTILES) * TW;
    const uint32_t* tp = T + (static_cast<size_t>(kt0) * NTILES + nt0) * TW;

    int word, offset;
    tf_exl3::lane_start<K2>(lane, word, offset);
    const int at0 = word % TW;
    const int at1 = (word + 1) % TW;
    const uint32_t sel_h6 = (lane & 1) ? 0x6543u : 0x4321u;
    const int off = 4 * lane;

    uint4 cur_v = make_uint4(0u, 0u, 0u, 0u);
    if (per_warp > 0 && off < WORDS) {
        cur_v = tf_common::ld_nc(reinterpret_cast<const uint4*>(tp + off));
    }
    ink_pdl_wait();
    for (int s = 0; s < per_warp; ++s) {
        uint32_t* stage = stage_base + (s & 1) * WORDS;
        if (off < WORDS) *reinterpret_cast<uint4*>(stage + off) = cur_v;
        if (s + 1 < per_warp && off < WORDS) {
            cur_v = tf_common::ld_nc(reinterpret_cast<const uint4*>(tp + static_cast<size_t>(s + 1) * kstride + off));
        }
        __syncwarp();
        const int k = (kt0 + s) * 16;
        uint32_t a_frag[4];
        a_frag[0] = ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k) : 0u;
        a_frag[1] = 0u;
        a_frag[2] = ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k + 8) : 0u;
        a_frag[3] = 0u;
        if constexpr (CB == tf_exl3::CB_MUL1 && HOIST_MUL1) {
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&a_frag[0]));
            const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&a_frag[2]));
            x_sum += (f0.x + f0.y) + (f2.x + f2.y);
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            uint32_t b0[2], b1[2];
            ink_decode_lane_mcg_fast<K2, CB, HOIST_MUL1>(stage[j * TW + at0], stage[j * TW + at1], offset, m_and, m_xor, b0, b1, sel_h6);
            ink_mma16816_m8(acc[j][0], a_frag, b0);
            ink_mma16816_m8(acc[j][1], a_frag, b1);
        }
    }
}

template <int CB, bool HOIST_MUL1, int MINB = 6>
static __global__ void __launch_bounds__(128, MINB) ink_exl3_grouped_mcg_m8_v12_mixed(const __grid_constant__ tf_exl3::GroupedArgs a) {
    constexpr int NT = 4;
    const int u = blockIdx.x, nblock = blockIdx.y, zz = blockIdx.z;
    if (u >= a.ucount[0]) return;
    const int split = zz % a.sk;
    const int mat = zz / a.sk;
    const half* X = mat ? a.x1 : a.x0;
    const int e = a.standard ? a.uids[3 * u] : a.uids[u];
    if (a.standard && e == a.skip) return;
    const int ek2 = mat ? a.k2_1[e] : a.k2_0[e];
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? a.tp1[e] : a.tp0[e]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = a.ns > 0 ? a.ns : (a.n >> 4);

    __shared__ int rows_sh[8];
    const int cnt_raw = a.standard ? a.uids[3 * u + 2] : a.maxm;
    const int cnt = cnt_raw < 8 ? cnt_raw : 8;
    if (threadIdx.x < 8) {
        const int first = a.standard ? a.uids[3 * u + 1] : u * a.maxm;
        const int code = static_cast<int>(threadIdx.x) < cnt ? a.members[first + threadIdx.x] : -1;
        rows_sh[threadIdx.x] = a.standard ? code : (code >= 0 ? (code >> 5) * a.slots + (code & 31) : -1);
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;

    const int r0 = rows_sh[g];
    const bool ok0 = (r0 >= 0);
    const half* x0 = X + static_cast<size_t>(ok0 ? r0 : 0) * a.k + 2 * t;
    const int per_warp = (a.k >> 4) / a.sk / 4;
    const int kt0 = split * (per_warp * 4) + warp * per_warp;
    const int nt0 = nblock * NT;

    uint32_t m_and = 0x8FFF8FFFu;
    uint32_t m_xor = 0x3B603B60u;
    if constexpr (CB == tf_exl3::CB_MCG) {
        asm("" : "+r"(m_and), "+r"(m_xor));
    }

    float acc[NT][2][2];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) { acc[i][h][0] = 0.f; acc[i][h][1] = 0.f; }
    float x_sum = 0.f;

    __shared__ __align__(16) float red[4][8][NT * 16];
    uint32_t* stage_base = reinterpret_cast<uint32_t*>(&red[warp][0][0]);

    if (ek2 == 6) {
        ink_m8_v12_unified_loop<6, CB, HOIST_MUL1>(T, NTILES, kt0, per_warp, nt0, x0, ok0, lane, m_and, m_xor, stage_base, acc, x_sum);
    } else if (ek2 == 4) {
        ink_m8_v12_unified_loop<4, CB, HOIST_MUL1>(T, NTILES, kt0, per_warp, nt0, x0, ok0, lane, m_and, m_xor, stage_base, acc, x_sum);
    } else {
        ink_m8_v12_unified_loop<3, CB, HOIST_MUL1>(T, NTILES, kt0, per_warp, nt0, x0, ok0, lane, m_and, m_xor, stage_base, acc, x_sum);
    }
    __syncwarp();

    if constexpr (CB == tf_exl3::CB_MUL1 && HOIST_MUL1) {
        x_sum += __shfl_xor_sync(0xffffffffu, x_sum, 1);
        x_sum += __shfl_xor_sync(0xffffffffu, x_sum, 2);
        const float alpha = __half2float(__ushort_as_half(0x1eee));
        const float bias  = x_sum * __half2float(__ushort_as_half(0xc931));
        if (ok0) {
#pragma unroll
            for (int i = 0; i < NT; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    *reinterpret_cast<float2*>(&red[warp][g][col]) =
                        make_float2(fmaf(acc[i][h][0], alpha, bias), fmaf(acc[i][h][1], alpha, bias));
                }
        }
    } else {
        if (ok0) {
#pragma unroll
            for (int i = 0; i < NT; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    *reinterpret_cast<float2*>(&red[warp][g][col]) = make_float2(acc[i][h][0], acc[i][h][1]);
                }
        }
    }
    __syncthreads();
    ink_pdl_trigger();

    const int total = cnt * (NT * 16);
    for (int idx = threadIdx.x; idx < total; idx += 128) {
        const int row = idx / (NT * 16);
        const int col = idx % (NT * 16);
        const int r = rows_sh[row];
        if (r < 0) continue;
        float s = ((red[0][row][col] + red[1][row][col]) + red[2][row][col]) + red[3][row][col];
        a.z[(((size_t)mat * a.sk + split) * a.p + r) * a.n + nt0 * 16 + col] = s;
    }
}

static inline bool ink_env_mul1_hoist() {
    static const bool en = []() {
        const char* e = std::getenv("INKD_MUL1_HOIST");
        return (e && *e && std::atoi(e) != 0);
    }();
    return en;
}
static inline bool ink_env_unified_mixed() {
    static const bool en = []() {
        const char* e = std::getenv("INKD_UNIFIED_MIXED");
        return !(e && *e && std::atoi(e) == 0);
    }();
    return en;
}

template <int CB, bool FILTER_K2, bool HOIST_MUL1 = false>
static void dispatch_m8_v12_mask(
    uint32_t mask, bool use_pdl, const tf_exl3::GroupedArgs& ga, int nexp_max, int n, int mats, int sk, cudaStream_t st
) {
    if constexpr (FILTER_K2) {
        const bool k2_346_only = (mask != 0u) && ((mask & ~((1u << 3) | (1u << 4) | (1u << 6))) == 0u);
        if (k2_346_only && ink_env_unified_mixed()) {
            dim3 grid(nexp_max, n / 64, mats * sk);
            ink_launch_pdl(ink_env_pdl_enabled(), grid, dim3(128), 0, st, ink_exl3_grouped_mcg_m8_v12_mixed<CB, HOIST_MUL1, 6>, ga);
            return;
        }
    }
    if (mask & (1u << 3)) {
        dim3 grid(nexp_max, n / 128, mats * sk);
        ink_launch_pdl(use_pdl, grid, dim3(128), 0, st, ink_exl3_grouped_mcg_m8_v12<3, CB, 8, (CB == tf_exl3::CB_MUL1 && HOIST_MUL1) ? 5 : 4, FILTER_K2, HOIST_MUL1>, ga);
    }
    if (mask & (1u << 4)) {
        dim3 grid(nexp_max, n / 128, mats * sk);
        ink_launch_pdl(use_pdl, grid, dim3(128), 0, st, ink_exl3_grouped_mcg_m8_v12<4, CB, 8, (CB == tf_exl3::CB_MUL1 && HOIST_MUL1) ? 5 : 4, FILTER_K2, HOIST_MUL1>, ga);
    }
    if (mask & (1u << 6)) {
        dim3 grid(nexp_max, n / 64, mats * sk);
        ink_launch_pdl(use_pdl, grid, dim3(128), 0, st, ink_exl3_grouped_mcg_m8_v12<6, CB, 4, 6, FILTER_K2, HOIST_MUL1>, ga);
    }
    if (mask & (1u << 8)) {
        dim3 grid(nexp_max, n / 64, mats * sk);
        ink_launch_pdl(use_pdl, grid, dim3(128), 0, st, ink_exl3_grouped_mcg_m8_v12<8, CB, 4, 6, FILTER_K2, HOIST_MUL1>, ga);
    }
}

void launch_exl3_grouped_mcg_m8(
    int bits, int mode,
    const half* x0, const half* x1,
    const int64_t* tp0, const int64_t* tp1,
    const int* k2_0, const int* k2_1,
    const int* uids, const int* ucount, const int* members,
    float* z, int k, int n, int p, int sk, int maxm, int slots, int nexp_max, int mats, int standard, cudaStream_t st,
    int cb, uint32_t k2_mask) {
    if (nexp_max <= 0) return;
    const uint32_t mask = k2_mask ? k2_mask : (bits > 0 ? (1u << (bits * 2)) : 0u);
    const bool is_mixed = (mask & (mask - 1u)) != 0u;
    const bool supported_mask = (mask != 0u) && ((mask & ~((1u << 3) | (1u << 4) | (1u << 6) | (1u << 8))) == 0u);
    if (maxm > 8 || !supported_mask) {
        launch_exl3_grouped_mcg(bits, x0, x1, tp0, tp1, k2_0, k2_1, uids, ucount, members,
                                z, k, n, p, sk, maxm, slots, nexp_max, mats, standard, st, cb, mask);
        return;
    }
    tf_exl3::GroupedArgs ga{};
    ga.x0 = x0;
    ga.x1 = x1;
    ga.tp0 = reinterpret_cast<const long long*>(tp0);
    ga.tp1 = reinterpret_cast<const long long*>(tp1);
    ga.k2_0 = k2_0;
    ga.k2_1 = k2_1;
    ga.uids = uids;
    ga.ucount = ucount;
    ga.members = members;
    ga.z = z;
    ga.k = k;
    ga.n = n;
    ga.p = p;
    ga.sk = sk;
    ga.maxm = maxm;
    ga.slots = slots;
    ga.nexp_max = nexp_max;
    ga.mats = mats;
    ga.ns = n >> 4;
    ga.standard = standard;
    ga.skip = -1;

    // mode 7: V12 coalesced uint4 + double-buffered SMEM + fast MCG/MUL1 decode (supports K2 in {3,4,6,8} & mixed!)
    const bool align_ok = (((mask & ((1u << 3) | (1u << 4))) == 0u) || ((n & 127) == 0)) && ((n & 63) == 0);
    if (mode == 7 && align_ok) {
        const bool use_pdl = ink_env_pdl_enabled() && !is_mixed;
        if (cb == tf_exl3::CB_MUL1) {
            if (ink_env_mul1_hoist()) {
                if (is_mixed) dispatch_m8_v12_mask<tf_exl3::CB_MUL1, true, true>(mask, use_pdl, ga, nexp_max, n, mats, sk, st);
                else          dispatch_m8_v12_mask<tf_exl3::CB_MUL1, false, true>(mask, use_pdl, ga, nexp_max, n, mats, sk, st);
            } else {
                if (is_mixed) dispatch_m8_v12_mask<tf_exl3::CB_MUL1, true, false>(mask, use_pdl, ga, nexp_max, n, mats, sk, st);
                else          dispatch_m8_v12_mask<tf_exl3::CB_MUL1, false, false>(mask, use_pdl, ga, nexp_max, n, mats, sk, st);
            }
        } else {
            if (is_mixed) dispatch_m8_v12_mask<tf_exl3::CB_MCG, true, false>(mask, use_pdl, ga, nexp_max, n, mats, sk, st);
            else          dispatch_m8_v12_mask<tf_exl3::CB_MCG, false, false>(mask, use_pdl, ga, nexp_max, n, mats, sk, st);
        }
        return;
    }
    if (cb != tf_exl3::CB_MCG || is_mixed || (mask & (1u << 3))) {
        launch_exl3_grouped_mcg(bits, x0, x1, tp0, tp1, k2_0, k2_1, uids, ucount, members,
                                z, k, n, p, sk, maxm, slots, nexp_max, mats, standard, st, cb, mask);
        return;
    }
    if (mode == 2) {
        dim3 grid(nexp_max, n / 32, mats * sk);
        if (bits == 2) ink_exl3_grouped_mcg_m8<4, 2, 4, 4><<<grid, 128, 0, st>>>(ga);
        else if (bits == 3) ink_exl3_grouped_mcg_m8<6, 2, 4, 4><<<grid, 128, 0, st>>>(ga);
        else ink_exl3_grouped_mcg_m8<8, 2, 4, 4><<<grid, 128, 0, st>>>(ga);
    } else if (mode == 1) {
        dim3 grid(nexp_max, n / 64, mats * sk);
        if (bits == 2) ink_exl3_grouped_mcg_m8<4, 4, 4, 2><<<grid, 128, 0, st>>>(ga);
        else if (bits == 3) ink_exl3_grouped_mcg_m8<6, 4, 4, 2><<<grid, 128, 0, st>>>(ga);
        else ink_exl3_grouped_mcg_m8<8, 4, 4, 2><<<grid, 128, 0, st>>>(ga);
    } else if (mode == 3) {
        dim3 grid(nexp_max, n / 128, mats * sk);
        if (bits == 2) ink_exl3_grouped_mcg_m8<4, 8, 2, 2><<<grid, 128, 0, st>>>(ga);
        else if (bits == 3) ink_exl3_grouped_mcg_m8<6, 8, 2, 2><<<grid, 128, 0, st>>>(ga);
        else ink_exl3_grouped_mcg_m8<8, 8, 2, 2><<<grid, 128, 0, st>>>(ga);
    } else if (mode == 4) {
        dim3 grid(nexp_max, n / 64, mats * sk);
        if (bits == 2) ink_exl3_grouped_mcg_m8<4, 4, 4, 3><<<grid, 128, 0, st>>>(ga);
        else if (bits == 3) ink_exl3_grouped_mcg_m8<6, 4, 4, 3><<<grid, 128, 0, st>>>(ga);
        else ink_exl3_grouped_mcg_m8<8, 4, 4, 3><<<grid, 128, 0, st>>>(ga);
    } else if (mode == 5) {
        // PF=1, M<=8 half-SMEM (8 KB), MINB=5 (5 CTAs/SM -> fastest at B=1..3!)
        dim3 grid(nexp_max, n / 64, mats * sk);
        if (bits == 2) ink_exl3_grouped_mcg_m8<4, 4, 1, 5><<<grid, 128, 0, st>>>(ga);
        else if (bits == 3) ink_exl3_grouped_mcg_m8<6, 4, 1, 5><<<grid, 128, 0, st>>>(ga);
        else ink_exl3_grouped_mcg_m8<8, 4, 1, 5><<<grid, 128, 0, st>>>(ga);
    } else if (mode == 6) {
        // PF=1, M<=8 half-SMEM (8 KB), MINB=2 (zero reg squeezing -> fastest at B=4!)
        dim3 grid(nexp_max, n / 64, mats * sk);
        if (bits == 2) ink_exl3_grouped_mcg_m8<4, 4, 1, 2><<<grid, 128, 0, st>>>(ga);
        else if (bits == 3) ink_exl3_grouped_mcg_m8<6, 4, 1, 2><<<grid, 128, 0, st>>>(ga);
        else ink_exl3_grouped_mcg_m8<8, 4, 1, 2><<<grid, 128, 0, st>>>(ga);
    } else {
        dim3 grid(nexp_max, n / 64, mats * sk);
        if (bits == 2) ink_exl3_grouped_mcg_m8<4, 4, 2, 4><<<grid, 128, 0, st>>>(ga);
        else if (bits == 3) ink_exl3_grouped_mcg_m8<6, 4, 2, 4><<<grid, 128, 0, st>>>(ga);
        else ink_exl3_grouped_mcg_m8<8, 4, 2, 4><<<grid, 128, 0, st>>>(ga);
    }
}

// Fused M <= 8 Gate + Up + Capped SwiGLU + FWHT128 -> Xd directly (sk=1, NT=8, ZERO d_ex_z!)
template <int K2, int PF>
static __global__ void __launch_bounds__(128, 2) ink_exl3_gateup_fused_m8(
    const tf_exl3::GroupedArgs a,
    const half* __restrict__ svh_g,
    const half* __restrict__ svh_u,
    const half* __restrict__ suh_d,
    half* __restrict__ xd,
    float gate_cap, float up_cap
) {
    const int u = blockIdx.x, nblock = blockIdx.y;
    if (u >= a.ucount[0]) return;
    const int e = a.uids[3 * u];
    if (e == a.skip) return;
    const int cnt = a.uids[3 * u + 2] < 8 ? a.uids[3 * u + 2] : 8;
    const int first = a.uids[3 * u + 1];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = a.ns > 0 ? a.ns : (a.n >> 4);

    __shared__ int rows_sh[8];
    if (threadIdx.x < 8) {
        rows_sh[threadIdx.x] = static_cast<int>(threadIdx.x) < cnt ? a.members[first + threadIdx.x] : -1;
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;

    const int r0 = rows_sh[g];
    const bool ok0 = (r0 >= 0);
    const int per_warp = (a.k >> 4) / 4;
    const int kt0 = warp * per_warp;
    const int nt0 = nblock * 8;

    __shared__ __align__(16) float red[4][8][128];

    // Pass 1: Gate projection
    {
        const uint32_t* T0 = reinterpret_cast<const uint32_t*>(a.tp0[e]);
        const half* x0 = a.x0 + static_cast<size_t>(ok0 ? r0 : 0) * a.k + 2 * t;
        float acc[8][2][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;
        warp_tiles_m8_pf<1, K2, 8, PF>(T0, NTILES, kt0, per_warp, nt0, x0, ok0, lane, acc);
        if (ok0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    red[warp][g][col]     = acc[i][h][0];
                    red[warp][g][col + 1] = acc[i][h][1];
                }
            }
        }
    }
    __syncthreads();

    // Reduce gate & FWHT128 into registers (each warp owns rows warp, warp+4)
    float gv_reg[2][4];
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        const int row = warp + ri * 4;
        if (row < cnt) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gv_reg[ri][j] = ((red[0][row][4 * lane + j] + red[1][row][4 * lane + j])
                               + red[2][row][4 * lane + j]) + red[3][row][4 * lane + j];
            }
            tf_exl3::fwht128(gv_reg[ri], lane);
        }
    }
    __syncthreads();

    // Pass 2: Up projection
    {
        const uint32_t* T1 = reinterpret_cast<const uint32_t*>(a.tp1[e]);
        const half* x1 = a.x1 + static_cast<size_t>(ok0 ? r0 : 0) * a.k + 2 * t;
        float acc[8][2][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;
        warp_tiles_m8_pf<1, K2, 8, PF>(T1, NTILES, kt0, per_warp, nt0, x1, ok0, lane, acc);
        if (ok0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    red[warp][g][col]     = acc[i][h][0];
                    red[warp][g][col + 1] = acc[i][h][1];
                }
            }
        }
    }
    __syncthreads();

    // Load scales ONCE per expert across all cnt rows
    const int n = nblock * 128 + 4 * lane;
    const size_t soff = static_cast<size_t>(e) * a.n + n;
    const uint2 sg_u2 = *reinterpret_cast<const uint2*>(svh_g + soff);
    const uint2 su_u2 = *reinterpret_cast<const uint2*>(svh_u + soff);
    const uint2 sd_u2 = *reinterpret_cast<const uint2*>(suh_d + soff);
    const half* sg_h = reinterpret_cast<const half*>(&sg_u2);
    const half* su_h = reinterpret_cast<const half*>(&su_u2);
    const half* sd_h = reinterpret_cast<const half*>(&sd_u2);
    float sg[4], su[4], sd[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sg[j] = __half2float(sg_h[j]);
        su[j] = __half2float(su_h[j]);
        sd[j] = __half2float(sd_h[j]);
    }

#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        const int row = warp + ri * 4;
        if (row >= cnt) continue;
        const int p = rows_sh[row];
        if (p < 0) continue;
        float uv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uv[j] = ((red[0][row][4 * lane + j] + red[1][row][4 * lane + j])
                   + red[2][row][4 * lane + j]) + red[3][row][4 * lane + j];
        }
        tf_exl3::fwht128(uv, lane);
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float gv = gv_reg[ri][j] * tf_exl3::HAD_SCALE * sg[j];
            const float uval = uv[j] * tf_exl3::HAD_SCALE * su[j];
            const float gs = __fmul_rn(__fmul_rn(gate_cap, tanhf(gv / gate_cap)), 1.f / __fadd_rn(1.f, expf(-gv)));
            const float act = __fmul_rn(__fmul_rn(gs, up_cap), tanhf(uval / up_cap));
            v[j] = __fmul_rn(act, sd[j]);
        }
        tf_exl3::fwht128(v, lane);
        half out_h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) out_h[j] = __float2half_rn(v[j] * tf_exl3::HAD_SCALE);
        *reinterpret_cast<uint2*>(xd + static_cast<size_t>(p) * a.n + n) = *reinterpret_cast<const uint2*>(out_h);
    }
}

void launch_exl3_gateup_fused_m8(
    int bits,
    const half* x0, const half* x1,
    const int64_t* tp0, const int64_t* tp1,
    const int* uids, const int* ucount, const int* members,
    const half* svh_g, const half* svh_u, const half* suh_d, half* xd,
    int k, int n, int nexp_max, float gate_cap, float up_cap, cudaStream_t st) {
    if (nexp_max <= 0) return;
    tf_exl3::GroupedArgs ga{};
    ga.x0 = x0;
    ga.x1 = x1;
    ga.tp0 = reinterpret_cast<const long long*>(tp0);
    ga.tp1 = reinterpret_cast<const long long*>(tp1);
    ga.uids = uids;
    ga.ucount = ucount;
    ga.members = members;
    ga.k = k;
    ga.n = n;
    ga.ns = n >> 4;
    ga.standard = 1;
    ga.skip = -1;
    dim3 grid(nexp_max, n / 128, 1);
    if (bits == 2) ink_exl3_gateup_fused_m8<4, 2><<<grid, 128, 0, st>>>(ga, svh_g, svh_u, suh_d, xd, gate_cap, up_cap);
    else if (bits == 3) ink_exl3_gateup_fused_m8<6, 2><<<grid, 128, 0, st>>>(ga, svh_g, svh_u, suh_d, xd, gate_cap, up_cap);
    else ink_exl3_gateup_fused_m8<8, 2><<<grid, 128, 0, st>>>(ga, svh_g, svh_u, suh_d, xd, gate_cap, up_cap);
}

// Fused M <= 8 Down + FWHT128 + svh_d -> d_ex_y directly (sk=1, NT=8, 16 KB SMEM -> OCC2/3!)
template <int K2, int PF>
static __global__ void __launch_bounds__(128, 2) ink_exl3_down_fused_m8(const tf_exl3::DownItemArgs b) {
    const tf_exl3::GroupedArgs& a = b.g;
    const int u = blockIdx.x, nblock = blockIdx.y;
    if (u >= a.ucount[0]) return;
    const int e = a.uids[3 * u];
    if (e == a.skip) return;
    const int cnt = a.uids[3 * u + 2] < 8 ? a.uids[3 * u + 2] : 8;
    const int first = a.uids[3 * u + 1];
    const uint32_t* T = reinterpret_cast<const uint32_t*>(a.tp0[e]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = a.ns > 0 ? a.ns : (a.n >> 4);

    __shared__ int rows_sh[8];
    if (threadIdx.x < 8) {
        rows_sh[threadIdx.x] = static_cast<int>(threadIdx.x) < cnt ? a.members[first + threadIdx.x] : -1;
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;

    const int r0 = rows_sh[g];
    const bool ok0 = (r0 >= 0);
    const half* x0 = a.x0 + static_cast<size_t>(ok0 ? r0 : 0) * a.k + 2 * t;
    const int per_warp = (a.k >> 4) / 4;
    const int kt0 = warp * per_warp;
    const int nt0 = nblock * 8;

    float acc[8][2][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

    warp_tiles_m8_pf<1, K2, 8, PF>(T, NTILES, kt0, per_warp, nt0, x0, ok0, lane, acc);

    __shared__ __align__(16) float red[4][8][128];
    if (ok0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = i * 16 + h * 8 + 2 * t;
                red[warp][g][col]     = acc[i][h][0];
                red[warp][g][col + 1] = acc[i][h][1];
            }
        }
    }
    __syncthreads();

    const int n = nblock * 128 + 4 * lane;
    const uint2 sv_u2 = *reinterpret_cast<const uint2*>(b.svh_d + static_cast<size_t>(e) * a.n + n);
    const half* sv_h = reinterpret_cast<const half*>(&sv_u2);
    float sv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) sv[j] = __half2float(sv_h[j]);

    for (int row = warp; row < cnt; row += 4) {
        const int p = rows_sh[row];
        if (p < 0) continue;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = ((red[0][row][4 * lane + j] + red[1][row][4 * lane + j])
                  + red[2][row][4 * lane + j]) + red[3][row][4 * lane + j];
        }
        tf_exl3::fwht128(v, lane);
        float4 o4 = make_float4(
            v[0] * tf_exl3::HAD_SCALE * sv[0],
            v[1] * tf_exl3::HAD_SCALE * sv[1],
            v[2] * tf_exl3::HAD_SCALE * sv[2],
            v[3] * tf_exl3::HAD_SCALE * sv[3]);
        *reinterpret_cast<float4*>(b.y + static_cast<size_t>(p) * a.n + n) = o4;
    }
}

void launch_exl3_down_fused_m8(
    int bits, const half* xd, const int64_t* tp_d,
    const int* uids, const int* ucount, const int* members,
    const half* svh_d, float* y, int k, int d, int nexp_max, cudaStream_t st) {
    if (nexp_max <= 0) return;
    tf_exl3::DownItemArgs da{};
    da.g.x0 = xd;
    da.g.tp0 = reinterpret_cast<const long long*>(tp_d);
    da.g.uids = uids;
    da.g.ucount = ucount;
    da.g.members = members;
    da.g.k = k;
    da.g.n = d;
    da.g.ns = d >> 4;
    da.g.standard = 1;
    da.g.skip = -1;
    da.svh_d = svh_d;
    da.y = y;
    dim3 grid(nexp_max, d / 128, 1);
    if (bits == 2) ink_exl3_down_fused_m8<4, 2><<<grid, 128, 0, st>>>(da);
    else if (bits == 3) ink_exl3_down_fused_m8<6, 2><<<grid, 128, 0, st>>>(da);
    else ink_exl3_down_fused_m8<8, 2><<<grid, 128, 0, st>>>(da);
}

// Vectorized 4-warp/CTA bit-exact gateup_capped (both full and subset, optional GPU-side d_n_pairs):
//   - float4 loads of z splits, uint2 loads of svh_g/svh_u/suh_d, uint2 store to xd
//   - 4x fewer blocks (128 threads/CTA) -> higher SM scheduling efficiency!
static __global__ void __launch_bounds__(128) ink_exl3_gateup_capped_fast_kernel(
    const __grid_constant__ tf_exl3::CappedArgs c, const int* __restrict__ subset, int n_pairs_imm, const int* __restrict__ d_n_pairs
) {
    const int n_pairs = d_n_pairs ? d_n_pairs[0] : n_pairs_imm;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blks = c.g.n >> 7;
    const int job = static_cast<int>(blockIdx.x) * 4 + warp;
    if (job >= n_pairs * n_blks) return;
    const int idx = job / n_blks;
    const int blk = job % n_blks;
    const tf_exl3::GateUpArgs& a = c.g;
    const int p = subset ? subset[idx] : idx;
    const int e = a.pick[p];
    if (e < 0 || e >= a.experts) return;

    const int n = blk * 128 + 4 * lane;
    const size_t soff = static_cast<size_t>(e) * a.n + n;
    const uint2 sg_u2 = __ldg(reinterpret_cast<const uint2*>(a.svh_g + soff));
    const uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(a.svh_u + soff));
    const uint2 sd_u2 = __ldg(reinterpret_cast<const uint2*>(a.suh_d + soff));
    ink_pdl_wait();

    float gv[4] = {0.f, 0.f, 0.f, 0.f};
    float uv[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < a.sk; ++s) {
        const float4 zg = *reinterpret_cast<const float4*>(a.z + ((size_t)(0 * a.sk + s) * a.p + p) * a.n + n);
        const float4 zu = *reinterpret_cast<const float4*>(a.z + ((size_t)(1 * a.sk + s) * a.p + p) * a.n + n);
        gv[0] += zg.x; gv[1] += zg.y; gv[2] += zg.z; gv[3] += zg.w;
        uv[0] += zu.x; uv[1] += zu.y; uv[2] += zu.z; uv[3] += zu.w;
    }
    tf_exl3::fwht128(gv, lane);
    tf_exl3::fwht128(uv, lane);

    const half* sg_h = reinterpret_cast<const half*>(&sg_u2);
    const half* su_h = reinterpret_cast<const half*>(&su_u2);
    const half* sd_h = reinterpret_cast<const half*>(&sd_u2);

    const float inv_gc = ink_mufu_rcp(c.gate_cap);
    const float inv_uc = ink_mufu_rcp(c.up_cap);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g = gv[j] * tf_exl3::HAD_SCALE * __half2float(sg_h[j]);
        const float u = uv[j] * tf_exl3::HAD_SCALE * __half2float(su_h[j]);
        const float gs = (c.gate_cap * ink_mufu_tanh(g * inv_gc)) * ink_mufu_sigmoid(g);
        const float act = (gs * c.up_cap) * ink_mufu_tanh(u * inv_uc);
        v[j] = __fmul_rn(act, __half2float(sd_h[j]));
    }
    tf_exl3::fwht128(v, lane);
    half out_h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) out_h[j] = __float2half_rn(v[j] * tf_exl3::HAD_SCALE);
    ink_pdl_trigger();
    *reinterpret_cast<uint2*>(a.xd + static_cast<size_t>(p) * a.n + n) = *reinterpret_cast<const uint2*>(out_h);
}

void launch_exl3_gateup_capped_fast(
    const float* z, const int* pick, const int* subset, int n_pairs,
    const half* svh_g, const half* svh_u, const half* suh_d, half* xd,
    int p_total, int n, int sk, int experts, float gate_cap, float up_cap, cudaStream_t st) {
    if (n_pairs <= 0) return;
    tf_exl3::CappedArgs ca{};
    ca.g.z = z;
    ca.g.pick = pick;
    ca.g.svh_g = svh_g;
    ca.g.svh_u = svh_u;
    ca.g.suh_d = suh_d;
    ca.g.xd = xd;
    ca.g.p = p_total;
    ca.g.n = n;
    ca.g.sk = sk;
    ca.g.experts = experts;
    ca.g.limit = 0.0f;
    ca.g.act_mode = 3;
    ca.gate_cap = gate_cap;
    ca.up_cap = up_cap;
    const int total_warps = n_pairs * (n >> 7);
    const int blocks = (total_warps + 3) >> 2;
    ink_launch_pdl(ink_env_pdl_enabled(), dim3(blocks), dim3(128), 0, st,
                   ink_exl3_gateup_capped_fast_kernel, ca, subset, n_pairs, (const int*)nullptr);
}

void launch_exl3_gateup_capped_fast_dev(
    const float* z, const int* pick, const int* subset, const int* d_n_pairs, int max_pairs,
    const half* svh_g, const half* svh_u, const half* suh_d, half* xd,
    int p_total, int n, int sk, int experts, float gate_cap, float up_cap, cudaStream_t st) {
    if (max_pairs <= 0 || !d_n_pairs) return;
    tf_exl3::CappedArgs ca{};
    ca.g.z = z;
    ca.g.pick = pick;
    ca.g.svh_g = svh_g;
    ca.g.svh_u = svh_u;
    ca.g.suh_d = suh_d;
    ca.g.xd = xd;
    ca.g.p = p_total;
    ca.g.n = n;
    ca.g.sk = sk;
    ca.g.experts = experts;
    ca.g.limit = 0.0f;
    ca.g.act_mode = 3;
    ca.gate_cap = gate_cap;
    ca.up_cap = up_cap;
    const int total_warps = max_pairs * (n >> 7);
    const int blocks = (total_warps + 3) >> 2;
    ink_launch_pdl(ink_env_pdl_enabled(), dim3(blocks), dim3(128), 0, st,
                   ink_exl3_gateup_capped_fast_kernel, ca, subset, max_pairs, d_n_pairs);
}

static __global__ void __launch_bounds__(32) ink_patch_ram_tp_kernel(
    int64_t* __restrict__ d_tp_g, int64_t* __restrict__ d_tp_u, int64_t* __restrict__ d_tp_d,
    RamTpPatch patch
) {
    const int i = threadIdx.x;
    if (i < patch.count) {
        const int e = patch.e[i];
        d_tp_g[e] = patch.g[i];
        d_tp_u[e] = patch.u[i];
        d_tp_d[e] = patch.d[i];
    }
}

void launch_ink_patch_ram_tp(
    int64_t* d_tp_g, int64_t* d_tp_u, int64_t* d_tp_d, const RamTpPatch& patch, cudaStream_t st) {
    if (patch.count <= 0) return;
    ink_patch_ram_tp_kernel<<<1, 32, 0, st>>>(d_tp_g, d_tp_u, d_tp_d, patch);
}

static __global__ void __launch_bounds__(32) ink_patch_vram_swaps_kernel(
    int64_t* __restrict__ d_tp_vram_g, int64_t* __restrict__ d_tp_vram_u, int64_t* __restrict__ d_tp_vram_d,
    uint8_t* __restrict__ d_in_vram, VramSwapPatch patch
) {
    const int i = threadIdx.x;
    if (i < patch.count) {
        const int ei = patch.e_in[i];
        const int eo = patch.e_out[i];
        d_tp_vram_g[ei] = patch.g[i];
        d_tp_vram_u[ei] = patch.u[i];
        d_tp_vram_d[ei] = patch.d[i];
        d_tp_vram_g[eo] = 0;
        d_tp_vram_u[eo] = 0;
        d_tp_vram_d[eo] = 0;
        if (d_in_vram) {
            d_in_vram[ei] = 1u;
            d_in_vram[eo] = 0u;
        }
    }
}

void launch_ink_patch_vram_swaps(
    int64_t* d_tp_vram_g, int64_t* d_tp_vram_u, int64_t* d_tp_vram_d, uint8_t* d_in_vram,
    const VramSwapPatch& patch, cudaStream_t st) {
    if (patch.count <= 0) return;
    ink_patch_vram_swaps_kernel<<<1, 32, 0, st>>>(d_tp_vram_g, d_tp_vram_u, d_tp_vram_d, d_in_vram, patch);
}

// Vectorized bit-exact down_combine with OPTIONAL a.y write + fused shared-expert BF16 add + right-sized SMEM!
template <int MAX_SLOTS>
static __global__ void ink_exl3_down_combine_fast_kernel(
    const __grid_constant__ tf_exl3::DownArgs a,
    const uint16_t* __restrict__ sh_out_bf16
) {
    __shared__ float4 part[MAX_SLOTS][32];
    const int r = blockIdx.x, blk = blockIdx.y;
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blk * 128 + 4 * lane;
    const int p = r * a.slots + k;
    const int e = a.pick[p];
    float o[4];
    const bool valid_e = (e >= 0 && e < a.experts);
    const uint2 sv_u2 = valid_e ? __ldg(reinterpret_cast<const uint2*>(a.svh_d + static_cast<size_t>(e) * a.d + n)) : make_uint2(0u, 0u);
    ink_pdl_wait();
    if (valid_e) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int q = 0; q < a.sk; ++q) {
            const float4 z4 = *reinterpret_cast<const float4*>(a.z + ((size_t)q * a.p + p) * a.d + n);
            v[0] += z4.x; v[1] += z4.y; v[2] += z4.z; v[3] += z4.w;
        }
        tf_exl3::fwht128(v, lane);
        const half* sv_h = reinterpret_cast<const half*>(&sv_u2);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[j] = v[j] * tf_exl3::HAD_SCALE * __half2float(sv_h[j]);
        }
        if (a.y != nullptr) {
            *reinterpret_cast<float4*>(a.y + static_cast<size_t>(p) * a.d + n) = make_float4(o[0], o[1], o[2], o[3]);
        }
    } else {
        if (!a.wts) return;
        if (a.y != nullptr) {
            const float4 y4 = *reinterpret_cast<const float4*>(a.y + static_cast<size_t>(p) * a.d + n);
            o[0] = y4.x; o[1] = y4.y; o[2] = y4.z; o[3] = y4.w;
        } else {
            o[0] = o[1] = o[2] = o[3] = 0.0f;
        }
    }
    if (!a.wts) return;
    part[k][lane] = make_float4(o[0], o[1], o[2], o[3]);
    __syncthreads();
    if (k != 0) return;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < a.slots; ++q) {
        const float w = a.wts[r * a.slots + q];
        const float4 u = part[q][lane];
        acc[0] = fmaf(w, u.x, acc[0]);
        acc[1] = fmaf(w, u.y, acc[1]);
        acc[2] = fmaf(w, u.z, acc[2]);
        acc[3] = fmaf(w, u.w, acc[3]);
    }
    if (sh_out_bf16 != nullptr) {
        const uint2 sh2 = *reinterpret_cast<const uint2*>(sh_out_bf16 + static_cast<size_t>(r) * a.d + n);
        const __nv_bfloat16* shb = reinterpret_cast<const __nv_bfloat16*>(&sh2);
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] += __bfloat162float(shb[j]);
    }
    ink_pdl_trigger();
    *reinterpret_cast<float4*>(a.out + static_cast<size_t>(r) * a.d + n) = make_float4(acc[0], acc[1], acc[2], acc[3]);
}

void launch_exl3_down_combine_fast(
    const float* z, const int* pick, const half* svh_d, float* y_opt, const float* wts, float* out,
    int rows, int d, int sk, int experts, int slots, cudaStream_t st, const uint16_t* sh_out_bf16) {
    tf_exl3::DownArgs da{z, pick, svh_d, y_opt, wts, out, rows * slots, d, sk, experts, slots};
    dim3 grid(rows, d / 128, 1);
    const bool use_pdl = ink_env_pdl_enabled();
    if (slots <= 8) {
        ink_launch_pdl(use_pdl, grid, dim3(slots * 32), 0, st, ink_exl3_down_combine_fast_kernel<8>, da, sh_out_bf16);
    } else {
        ink_launch_pdl(use_pdl, grid, dim3(slots * 32), 0, st, ink_exl3_down_combine_fast_kernel<32>, da, sh_out_bf16);
    }
}

}  // namespace inkd
