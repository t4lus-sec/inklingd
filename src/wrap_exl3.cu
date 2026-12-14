#include "exl3_experts.cu"
#include "tf_launchers.hpp"

namespace inkd {

void launch_exl3_group(const int* pick, int* uids, int* ucount, int* members, int rows, int slots, int experts, int maxm, cudaStream_t st) {
    tf_exl3::GroupArgs ga{pick, uids, ucount, members, rows, slots, experts, maxm};
    size_t smem = static_cast<size_t>(rows) * slots * sizeof(int);
    tf_exl3::tf_exl3_group<<<1, tf_exl3::GROUP_THREADS, smem, st>>>(ga);
}

void launch_exl3_rot_in(const uint16_t* x_bf16, int x_stride, const int* pick, const half* suh0, const half* suh1, half* out0, half* out1, int P, int K, int slots, int experts, cudaStream_t st) {
    tf_exl3::RotInArgs ra{x_bf16, x_stride, 1 /*bf16*/, pick, suh0, suh1, out0, out1, K, slots, experts};
    // Multi-warp fused gate+up rot_in: reads x ONCE, 16x fewer CTAs!
    dim3 grid(P, ((K / 128) + 7) / 8, 1);
    tf_exl3::tf_exl3_experts_rot_in_fused<<<grid, 256, 0, st>>>(ra);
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
    float* z, int k, int n, int p, int sk, int maxm, int slots, int nexp_max, int mats, int standard, cudaStream_t st) {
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
    if (bits == 2 || bits == 3 || bits == 4) {
        int nblocks = n / (4 * 16);  // NT=4 -> 64 cols/block (2x CTAs, 2 CTAs/SM OCC2!)
        dim3 grid(nexp_max, nblocks, mats * sk * tiles);
        if (bits == 2) ink_exl3_grouped_mcg_k4_nt4<<<grid, 128, 0, st>>>(ga);
        else if (bits == 3) ink_exl3_grouped_mcg_k6_nt4<<<grid, 128, 0, st>>>(ga);
        else ink_exl3_grouped_mcg_k8_nt4<<<grid, 128, 0, st>>>(ga);
    } else {
        int nblocks = n / (8 * 16);  // fallback generic NT=8
        dim3 grid(nexp_max, nblocks, mats * sk * tiles);
        tf_exl3_grouped_1<<<grid, 128, 0, st>>>(ga);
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

}  // namespace inkd
