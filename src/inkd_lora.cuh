#pragma once
// Hot-loadable L0..47 LoRA (arbitrary rank r <= 64) + unfrozen BF16 router + AttnRes query adapter support for inkd.
//
// Safetensors adapter format (`adapter_rl_48l.safetensors`):
//   Optional __metadata__:
//     "lora_alpha": "<float>"  (default: float(lora_rank), so scale = alpha / rank = 1.0)
//     "lora_rank":  "<int>"    (default: inferred from loaded lora_A tensors, must be in [1..64])
//   Optional LoRA pairs (BF16, l in 0..47, proj in {q, k, v, o, gate}):
//     "layers.{l}.{proj}.lora_A" : [r, K] BF16
//     "layers.{l}.{proj}.lora_B" : [N, r] BF16
//     where:
//       q, gate: K = 4608, N = 6144  (residual-added onto q_ptr / g_ptr)
//       k, v:    K = 4608, N = 1024  (residual-added onto k_ptr / v_ptr)
//       o:       K = 6144, N = 4608  (residual-added onto d_attn_dense)
//   Optional updated native weights:
//     "layers.{l}.mlp.gate.weight" : [384, 4608] BF16
//     "layers.{l}.mlp.gate.bias"   : [384] F32
//     "layers.{l}.attn_q"          : [1, 4608] or [4608] (local, l > 0) or [3, 4608] (global, l % 6 == 5) F32
//     "layers.{l}.mlp_q"           : [1, 4608] or [4608] F32
//     "output_query"               : [4608] or [1, 4608] F32
//
// CUDA-Graph Safety:
//   All LoRA device buffers (d_slab, d_scales, d_h_tmp) are allocated once with fixed device pointers
//   at kLoraMaxRank = 64 capacity. On reload_adapter(), weights, scales, routers, and AttnRes queries
//   are updated IN-PLACE without changing device pointers, keeping captured decode graphs valid!

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <thread>
#ifdef __linux__
#include <sys/mman.h>
#endif
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "expert_store.hpp"
#include "safetensors.hpp"

namespace inkd {

constexpr int kLoraMaxRank = 64;

enum LoraProj : int {
    kLoraQ = 0,
    kLoraK = 1,
    kLoraV = 2,
    kLoraO = 3,
    kLoraGate = 4,
    kNumLoraProjs = 5,
};

inline const char* lora_proj_name(int p) {
    static constexpr const char* kNames[kNumLoraProjs] = {"q", "k", "v", "o", "gate"};
    return (p >= 0 && p < kNumLoraProjs) ? kNames[p] : "";
}

inline void lora_proj_dims(int p, int& N, int& K) {
    switch (p) {
        case kLoraQ:    N = 6144; K = 4608; break;
        case kLoraK:    N = 1024; K = 4608; break;
        case kLoraV:    N = 1024; K = 4608; break;
        case kLoraO:    N = 4608; K = 6144; break;
        case kLoraGate: N = 6144; K = 4608; break;
        default:        N = 0;    K = 0;    break;
    }
}

struct AdapterBaseBackup {
    bool captured = false;
    std::vector<float> output_query;
    std::vector<uint16_t> router_w[kNumLayers];
    std::vector<float> router_bias[kNumLayers];
    std::vector<float> attn_q[kNumLayers];
    std::vector<float> mlp_q[kNumLayers];
};

struct LoraLoadStats {
    int rank = 0;
    float alpha = 0.0f;
    int n_lora_pairs = 0;
    int n_router_w = 0;
    int n_router_bias = 0;
    int n_attn_q = 0;
    int n_mlp_q = 0;
    bool has_output_query = false;
    bool has_loop_b5 = false;
    int loop_b5_p2_rank = 0;
    int loop_b5_halt_h = 0;
};

struct LoraAdapterState {
    bool allocated = false;
    bool active = false;
    int rank = 0;
    float alpha = 0.0f;
    int max_rows_cap = 0;
    std::string loaded_path;

    // Single contiguous fixed-pointer device slab for all 48 * 5 (A, B) pairs at kLoraMaxRank capacity.
    uint16_t* d_slab = nullptr;
    size_t slab_bytes = 0;
    uint16_t* d_A[kNumLayers][kNumLoraProjs] = {};
    uint16_t* d_B[kNumLayers][kNumLoraProjs] = {};

    // Fixed-pointer device scale array [kNumLayers * kNumLoraProjs] (0.0f disables a projection in-place!).
    float* d_scales = nullptr;
    float h_scales[kNumLayers][kNumLoraProjs] = {};
    bool has_proj[kNumLayers][kNumLoraProjs] = {};

    // Fixed-pointer FP32 intermediate scratch [max_rows_cap, kLoraMaxRank] for X @ A^T.
    float* d_h_tmp = nullptr;

    void ensure_allocated(int max_batch_rows) {
        if (allocated) {
            if (max_batch_rows > max_rows_cap) {
                throw std::runtime_error("LoraAdapterState max_batch_rows exceeds allocated capacity");
            }
            return;
        }
        auto al128_el = [](size_t n) -> size_t { return (n + 127ull) & ~127ull; };
        size_t total_el = 0;
        for (int l = 0; l < kNumLayers; ++l) {
            for (int p = 0; p < kNumLoraProjs; ++p) {
                int N = 0, K = 0;
                lora_proj_dims(p, N, K);
                total_el += al128_el(static_cast<size_t>(kLoraMaxRank) * K);
                total_el += al128_el(static_cast<size_t>(N) * kLoraMaxRank);
            }
        }
        slab_bytes = total_el * sizeof(uint16_t);
        INKD_CUDA_CHECK(cudaMalloc(&d_slab, slab_bytes));
        INKD_CUDA_CHECK(cudaMemset(d_slab, 0, slab_bytes));

        size_t off = 0;
        for (int l = 0; l < kNumLayers; ++l) {
            for (int p = 0; p < kNumLoraProjs; ++p) {
                int N = 0, K = 0;
                lora_proj_dims(p, N, K);
                d_A[l][p] = d_slab + off;
                off += al128_el(static_cast<size_t>(kLoraMaxRank) * K);
                d_B[l][p] = d_slab + off;
                off += al128_el(static_cast<size_t>(N) * kLoraMaxRank);
            }
        }

        INKD_CUDA_CHECK(cudaMalloc(&d_scales, static_cast<size_t>(kNumLayers) * kNumLoraProjs * sizeof(float)));
        INKD_CUDA_CHECK(cudaMemset(d_scales, 0, static_cast<size_t>(kNumLayers) * kNumLoraProjs * sizeof(float)));

        max_rows_cap = std::max(max_batch_rows, 64);
        INKD_CUDA_CHECK(cudaMalloc(&d_h_tmp, static_cast<size_t>(max_rows_cap) * kLoraMaxRank * sizeof(float)));
        INKD_CUDA_CHECK(cudaMemset(d_h_tmp, 0, static_cast<size_t>(max_rows_cap) * kLoraMaxRank * sizeof(float)));

        std::memset(h_scales, 0, sizeof(h_scales));
        std::memset(has_proj, 0, sizeof(has_proj));
        allocated = true;
    }

    const float* scale_ptr(int l, int p) const {
        return d_scales ? (d_scales + l * kNumLoraProjs + p) : nullptr;
    }

    void free_dev() {
        if (d_slab) { cudaFree(d_slab); d_slab = nullptr; }
        if (d_scales) { cudaFree(d_scales); d_scales = nullptr; }
        if (d_h_tmp) { cudaFree(d_h_tmp); d_h_tmp = nullptr; }
        std::memset(d_A, 0, sizeof(d_A));
        std::memset(d_B, 0, sizeof(d_B));
        std::memset(h_scales, 0, sizeof(h_scales));
        std::memset(has_proj, 0, sizeof(has_proj));
        slab_bytes = 0;
        allocated = false;
        active = false;
        rank = 0;
        alpha = 0.0f;
        max_rows_cap = 0;
        loaded_path.clear();
    }
};

// Native StepFun B5 (L30..35) Pass-1 KV Read-Only Loop Adapter State.
//   - Zero extra KV cache VRAM (0 bytes): Pass 2 queries frozen Pass-1 KV causally.
//   - Fixed-pointer weights & scratch (allocated lazily only when --loop-b5=1 or adapter contains loop_b5.*).
//   - 100% backwards-compatible: Phase-1 adapters without loop_b5.* leave active=false with 0 overhead!
struct LoopB5State {
    static constexpr int kLStart = 30;
    static constexpr int kLEnd = 35;
    static constexpr int kNL = 6;
    static constexpr int kMaxR2 = 32;
    static constexpr int kMaxHaltH = 256;
    static constexpr int kMaxPrefillChunk = 1024; // Wrap-free max chunk with default SWA_RING=2048 (multi-slot / fallback)
    static constexpr int kFastP1Rows = 16;        // Fast VRAM slab cap for decode/MTP/sparse Pass-2 (1.69 MiB VRAM, 0 PCIe copies!)
    static constexpr int kMaxCompactRows = 16;    // Max rows for sparse active-row Pass-2 compaction (MTP_BLOCK=8)

    bool allocated = false;
    bool active = false;
    int p2_rank = 0;
    float p2_alpha = 0.0f;
    float p2_scale = 0.0f;
    int halt_h = 128;
    int rows_cap = 0;
    int slots_cap = 0;
    int p1_stage_cap = 0;

    // Single contiguous fixed-pointer BF16 weight slab (~7.0 MiB max).
    uint16_t* d_w_slab = nullptr;
    size_t w_slab_bytes = 0;
    uint16_t* d_step_embed = nullptr;    // [4608]
    uint16_t* d_carry_norm_w = nullptr;  // [4608]
    uint16_t* d_alpha_out = nullptr;     // [4608]
    uint16_t* d_halt_norm_w = nullptr;   // [4608]
    uint16_t* d_halt_w1 = nullptr;       // [kMaxHaltH, 4608] (uses [halt_h, 4608])
    uint16_t* d_halt_b1 = nullptr;       // [kMaxHaltH] (uses [halt_h])
    uint16_t* d_halt_w2 = nullptr;       // [1, kMaxHaltH] (uses [halt_h])
    uint16_t* d_halt_b2 = nullptr;       // [1]
    uint16_t* d_p2_A[kNL][2] = {};       // [0]=q [r2, 4608], [1]=o [r2, 6144]
    uint16_t* d_p2_B[kNL][2] = {};       // [0]=q [6144, r2], [1]=o [4608, r2]
    bool has_p2_proj[kNL][2] = {};
    float* d_p2_scales = nullptr;        // [kNL * 2] fixed device scalars (0.0f disables in-place)
    float h_p2_scales[kNL][2] = {};
    float* d_p2_h_tmp = nullptr;         // [rows_cap, kMaxR2] FP32 scratch for p2_lora

    // Fixed-pointer runtime scratch (zero KV allocation!).
    uint16_t* d_h_p1 = nullptr;          // [rows_cap, 4608] BF16 (Pass-1 B5 output)
    uint16_t* d_prelude_blk = nullptr;   // [rows_cap, 4608] BF16 (backup of d_blocks[5])
    float* d_prelude_rrs = nullptr;      // [rows_cap] F32 (backup of d_block_rrs[5])
    float* d_conv_pre_slab = nullptr;    // contiguous [2 * kNL, slots_cap, 3, 4608] F32
    float* d_conv_a_pre[kNL] = {};       // [slots_cap, 3, 4608] F32 per B5 layer
    float* d_conv_m_pre[kNL] = {};       // [slots_cap, 3, 4608] F32 per B5 layer
    // Decode/MTP fast VRAM slab (rows <= kFastP1Rows=16): 12 * 16 * 4608 * 2B = 1.69 MiB VRAM, 100% CUDA-graph safe!
    uint16_t* d_p1_fast_slab = nullptr;  // contiguous [2 * kNL, kFastP1Rows, 4608] BF16
    uint16_t* d_p1_attn[kNL] = {};       // [kFastP1Rows, 4608] BF16 (fast VRAM Pass-1 attn_dense for rows <= 16)
    uint16_t* d_p1_mlp[kNL] = {};        // [kFastP1Rows, 4608] BF16 (fast VRAM Pass-1 BF16 mlp_out for rows <= 16)
    // Large-chunk prefill (rows > kFastP1Rows): lazy prefill-only pinned host RAM slab (0 idle/decode RAM, 0 VRAM!) + ONE shared VRAM staging buffer!
    mutable uint16_t* h_p1_prefill_slab = nullptr; // pinned host [2 * kNL, h_p1_slab_rows, 4608] BF16 (allocated lazily on large prefill, freed after prefill)
    mutable int h_p1_slab_rows = 0;
    mutable size_t h_p1_slab_bytes = 0;
    mutable size_t h_p1_slice_bytes = 0;
    mutable int h_p1_reg_slices = 0;
    mutable bool h_p1_slab_is_mmap = false;
    mutable uint16_t* h_p1_attn[kNL] = {};         // [h_p1_slab_rows, 4608] BF16 pinned host
    mutable uint16_t* h_p1_mlp[kNL] = {};          // [h_p1_slab_rows, 4608] BF16 pinned host
    uint16_t* d_p1_stage = nullptr;        // [p1_stage_cap, 4608] BF16 single reusable VRAM staging buffer (72 MiB @ 8192!)
    float* d_p_loop = nullptr;           // [rows_cap] F32
    float* h_p_loop_pin = nullptr;       // host-pinned mapped [rows_cap] F32
    float* d_p_loop_mapped = nullptr;    // device alias of h_p_loop_pin (zero extra D2H memcpy!)
    uint8_t* d_action = nullptr;         // [rows_cap] U8 (for stochastic Bernoulli or discrete gating)
    uint8_t* h_action_pin = nullptr;     // host-pinned [rows_cap] U8
    cudaEvent_t halt_done_ev = nullptr;  // zero-sleep spin-wait event replacing cudaStreamSynchronize(st)!
    // Async Pass-1 D2H & Pre-staged Pass-2 H2D events for large prefill chunks (rows > p1_stage_cap / 12)
    cudaEvent_t ev_p1_src = nullptr;
    cudaEvent_t ev_p1_d2h = nullptr;
    cudaEvent_t ev_p2_h2d = nullptr;
    cudaEvent_t ev_p2_stage_free = nullptr;
    mutable bool p1_d2h_busy = false;
    mutable int p2_staged_attn_li = -1;
    mutable int p2_staged_mlp_li = -1;
    // Sparse active-row Pass-2 compaction scratch (~864 KiB VRAM total, fixed pointers for CUDA Graphs!)
    int4* d_sparse_rows = nullptr;       // [kMaxCompactRows] {orig_r, orig_seg_r0, orig_slot, 0}
    int4* h_sparse_rows_pin = nullptr;   // host-pinned [kMaxCompactRows]
    uint16_t* d_p2_tmp = nullptr;        // [kMaxCompactRows, 4608] BF16
    uint16_t* d_saved_blocks = nullptr;  // [5, kMaxCompactRows, 4608] BF16
    float* d_saved_rrs = nullptr;        // [5, kMaxCompactRows] F32
    uint8_t* h_sp_meta_pin = nullptr;    // 4 KiB disjoint pinned host staging for sparse Pass-2 metadata H2D

    const float* p2_scale_ptr(int li, int p) const {
        return d_p2_scales ? (d_p2_scales + li * 2 + p) : nullptr;
    }

    inline bool use_vram_pack(int rows) const {
        return (rows > kFastP1Rows) && (d_p1_stage != nullptr) &&
               (static_cast<size_t>(2 * kNL) * static_cast<size_t>(rows) <= static_cast<size_t>(p1_stage_cap));
    }

    inline uint16_t* vram_pack_attn(int li, int rows) const {
        return d_p1_stage + static_cast<size_t>(li) * static_cast<size_t>(rows) * static_cast<size_t>(kHidden);
    }

    inline uint16_t* vram_pack_mlp(int li, int rows) const {
        return d_p1_stage + static_cast<size_t>(kNL + li) * static_cast<size_t>(rows) * static_cast<size_t>(kHidden);
    }

    inline void wait_p1_d2h_done(cudaStream_t st) const {
        if (p1_d2h_busy && ev_p1_d2h) {
            INKD_CUDA_CHECK(cudaStreamWaitEvent(st, ev_p1_d2h, 0));
            p1_d2h_busy = false;
        }
    }

    inline void ensure_p1_host_slab(int min_rows = 0) const {
        if (p1_stage_cap <= 0) return;
        const int want = (min_rows > 0 && min_rows < p1_stage_cap) ? min_rows : p1_stage_cap;
        if (h_p1_prefill_slab && h_p1_slab_rows >= want) return;
        if (h_p1_prefill_slab) release_p1_host_slab();
        const size_t p1_pf_layer_el = static_cast<size_t>(want) * static_cast<size_t>(kHidden);
        const size_t raw_bytes = static_cast<size_t>(2 * kNL) * p1_pf_layer_el * sizeof(uint16_t);
        size_t slice_bytes = (p1_pf_layer_el * sizeof(uint16_t) + 4095ull) & ~4095ull;
        bool ok_mmap = false;
#ifdef __linux__
        {
            const size_t map_bytes = static_cast<size_t>(2 * kNL) * slice_bytes;
            void* p = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
                // Parallel 4 KiB page-fault touch OUTSIDE CUDA driver context mutex (no MADV_HUGEPAGE -> 0 compaction stall!)
                const int nt = static_cast<int>(std::min<size_t>(8, std::max<size_t>(1, map_bytes / (16ull << 20))));
                if (nt > 1) {
                    std::vector<std::thread> th;
                    th.reserve(static_cast<size_t>(nt));
                    for (int ti = 0; ti < nt; ++ti) {
                        const size_t b = ((map_bytes / static_cast<size_t>(nt)) * static_cast<size_t>(ti)) & ~4095ull;
                        const size_t e = (ti + 1 == nt) ? map_bytes : (((map_bytes / static_cast<size_t>(nt)) * static_cast<size_t>(ti + 1)) & ~4095ull);
                        th.emplace_back([p, b, e]() {
                            volatile char* cp = static_cast<volatile char*>(p);
                            for (size_t off = b; off < e; off += 4096ull) cp[off] = 0;
                        });
                    }
                    for (auto& t : th) t.join();
                } else {
                    volatile char* cp = static_cast<volatile char*>(p);
                    for (size_t off = 0; off < map_bytes; off += 4096ull) cp[off] = 0;
                }
                // Register in 2*kNL independent page-aligned slices (~4 ms CUDA mutex per slice -> 0 GPU queue drain!)
                int reg = 0;
                for (; reg < 2 * kNL; ++reg) {
                    if (cudaHostRegister(static_cast<char*>(p) + static_cast<size_t>(reg) * slice_bytes,
                                         slice_bytes, cudaHostRegisterPortable) != cudaSuccess) {
                        break;
                    }
                    std::this_thread::yield();
                }
                if (reg == 2 * kNL) {
                    h_p1_prefill_slab = static_cast<uint16_t*>(p);
                    h_p1_slab_bytes = map_bytes;
                    h_p1_slice_bytes = slice_bytes;
                    h_p1_reg_slices = reg;
                    h_p1_slab_is_mmap = true;
                    ok_mmap = true;
                } else {
                    for (int r = 0; r < reg; ++r) {
                        cudaHostUnregister(static_cast<char*>(p) + static_cast<size_t>(r) * slice_bytes);
                    }
                    munmap(p, map_bytes);
                }
            }
        }
#endif
        if (!ok_mmap) {
            INKD_CUDA_CHECK(cudaHostAlloc(&h_p1_prefill_slab, raw_bytes, cudaHostAllocDefault));
            h_p1_slab_bytes = raw_bytes;
            h_p1_slice_bytes = 0;
            h_p1_reg_slices = 0;
            h_p1_slab_is_mmap = false;
        }
        h_p1_slab_rows = want;
        if (ok_mmap) {
            for (int li = 0; li < kNL; ++li) {
                h_p1_attn[li] = reinterpret_cast<uint16_t*>(reinterpret_cast<char*>(h_p1_prefill_slab) + static_cast<size_t>(li) * slice_bytes);
                h_p1_mlp[li]  = reinterpret_cast<uint16_t*>(reinterpret_cast<char*>(h_p1_prefill_slab) + static_cast<size_t>(kNL + li) * slice_bytes);
            }
        } else {
            for (int li = 0; li < kNL; ++li) {
                h_p1_attn[li] = h_p1_prefill_slab + static_cast<size_t>(li) * p1_pf_layer_el;
                h_p1_mlp[li]  = h_p1_prefill_slab + static_cast<size_t>(kNL + li) * p1_pf_layer_el;
            }
        }
    }

    inline void release_p1_host_slab(cudaStream_t st = nullptr) const {
        if (!h_p1_prefill_slab) return;
        if (st) INKD_CUDA_CHECK(cudaStreamSynchronize(st));
        if (p1_d2h_busy && ev_p1_d2h) {
            INKD_CUDA_CHECK(cudaEventSynchronize(ev_p1_d2h));
            p1_d2h_busy = false;
        }
        if ((p2_staged_attn_li >= 0 || p2_staged_mlp_li >= 0) && ev_p2_h2d) {
            INKD_CUDA_CHECK(cudaEventSynchronize(ev_p2_h2d));
        }
        if (ev_p2_stage_free) {
            INKD_CUDA_CHECK(cudaEventSynchronize(ev_p2_stage_free));
        }
        p2_staged_attn_li = -1;
        p2_staged_mlp_li = -1;
#ifdef __linux__
        if (h_p1_slab_is_mmap) {
            for (int r = 0; r < h_p1_reg_slices; ++r) {
                cudaHostUnregister(reinterpret_cast<char*>(h_p1_prefill_slab) + static_cast<size_t>(r) * h_p1_slice_bytes);
            }
            munmap(h_p1_prefill_slab, h_p1_slab_bytes);
        } else {
            cudaFreeHost(h_p1_prefill_slab);
        }
#else
        cudaFreeHost(h_p1_prefill_slab);
#endif
        h_p1_prefill_slab = nullptr;
        h_p1_slab_rows = 0;
        h_p1_slab_bytes = 0;
        h_p1_slice_bytes = 0;
        h_p1_reg_slices = 0;
        h_p1_slab_is_mmap = false;
        for (int li = 0; li < kNL; ++li) {
            h_p1_attn[li] = nullptr;
            h_p1_mlp[li] = nullptr;
        }
    }

    inline void snapshot_p1_attn(int li, const uint16_t* d_attn_dense, int rows, cudaStream_t st, cudaStream_t async_d2h_st = nullptr) const {
        if (rows <= 1) return;
        const size_t bytes = static_cast<size_t>(rows) * static_cast<size_t>(kHidden) * sizeof(uint16_t);
        if (rows <= kFastP1Rows) {
            INKD_CUDA_CHECK(cudaMemcpyAsync(d_p1_attn[li], d_attn_dense, bytes, cudaMemcpyDeviceToDevice, st));
        } else if (use_vram_pack(rows)) {
            wait_p1_d2h_done(st);
            INKD_CUDA_CHECK(cudaMemcpyAsync(vram_pack_attn(li, rows), d_attn_dense, bytes, cudaMemcpyDeviceToDevice, st));
        } else {
            if (rows > p1_stage_cap) {
                throw std::runtime_error("LoopB5State::snapshot_p1_attn rows exceeds p1_stage_cap");
            }
            ensure_p1_host_slab(rows);
            if (!h_p1_attn[li]) {
                throw std::runtime_error("LoopB5State::snapshot_p1_attn host slab unavailable");
            }
            if (async_d2h_st && d_p1_stage && ev_p1_src && ev_p1_d2h) {
                wait_p1_d2h_done(st);
                INKD_CUDA_CHECK(cudaMemcpyAsync(d_p1_stage, d_attn_dense, bytes, cudaMemcpyDeviceToDevice, st));
                INKD_CUDA_CHECK(cudaEventRecord(ev_p1_src, st));
                INKD_CUDA_CHECK(cudaStreamWaitEvent(async_d2h_st, ev_p1_src, 0));
                INKD_CUDA_CHECK(cudaMemcpyAsync(h_p1_attn[li], d_p1_stage, bytes, cudaMemcpyDeviceToHost, async_d2h_st));
                INKD_CUDA_CHECK(cudaEventRecord(ev_p1_d2h, async_d2h_st));
                p1_d2h_busy = true;
            } else {
                INKD_CUDA_CHECK(cudaMemcpyAsync(h_p1_attn[li], d_attn_dense, bytes, cudaMemcpyDeviceToHost, st));
            }
        }
    }

    inline void prestage_p2_attn_async(int li, int rows, cudaStream_t copy_st, bool wait_stage_free) const {
        if (rows <= kFastP1Rows || use_vram_pack(rows)) return;
        if (rows > p1_stage_cap || !d_p1_stage || !h_p1_attn[li]) return;
        wait_p1_d2h_done(copy_st);
        if (wait_stage_free && ev_p2_stage_free) {
            INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_st, ev_p2_stage_free, 0));
        }
        const size_t bytes = static_cast<size_t>(rows) * static_cast<size_t>(kHidden) * sizeof(uint16_t);
        INKD_CUDA_CHECK(cudaMemcpyAsync(d_p1_stage, h_p1_attn[li], bytes, cudaMemcpyHostToDevice, copy_st));
        INKD_CUDA_CHECK(cudaEventRecord(ev_p2_h2d, copy_st));
        p2_staged_attn_li = li;
        p2_staged_mlp_li = -1;
    }

    inline void prestage_p2_mlp_async(int li, int rows, cudaStream_t copy_st, bool wait_stage_free) const {
        if (rows <= kFastP1Rows || use_vram_pack(rows)) return;
        if (rows > p1_stage_cap || !d_p1_stage || !h_p1_mlp[li]) return;
        wait_p1_d2h_done(copy_st);
        if (wait_stage_free && ev_p2_stage_free) {
            INKD_CUDA_CHECK(cudaStreamWaitEvent(copy_st, ev_p2_stage_free, 0));
        }
        const size_t bytes = static_cast<size_t>(rows) * static_cast<size_t>(kHidden) * sizeof(uint16_t);
        INKD_CUDA_CHECK(cudaMemcpyAsync(d_p1_stage, h_p1_mlp[li], bytes, cudaMemcpyHostToDevice, copy_st));
        INKD_CUDA_CHECK(cudaEventRecord(ev_p2_h2d, copy_st));
        p2_staged_mlp_li = li;
        p2_staged_attn_li = -1;
    }

    inline void mark_p2_stage_free(cudaStream_t st) const {
        if (ev_p2_stage_free) {
            INKD_CUDA_CHECK(cudaEventRecord(ev_p2_stage_free, st));
        }
    }

    inline const uint16_t* stage_p1_attn(int li, int rows, cudaStream_t st) const {
        if (rows <= kFastP1Rows) return d_p1_attn[li];
        if (use_vram_pack(rows)) return vram_pack_attn(li, rows);
        if (rows > p1_stage_cap || !d_p1_stage || !h_p1_attn[li]) {
            throw std::runtime_error("LoopB5State::stage_p1_attn rows exceeds p1_stage_cap");
        }
        if (p2_staged_attn_li == li && ev_p2_h2d) {
            INKD_CUDA_CHECK(cudaStreamWaitEvent(st, ev_p2_h2d, 0));
            p2_staged_attn_li = -1;
            return d_p1_stage;
        }
        wait_p1_d2h_done(st);
        const size_t bytes = static_cast<size_t>(rows) * static_cast<size_t>(kHidden) * sizeof(uint16_t);
        INKD_CUDA_CHECK(cudaMemcpyAsync(d_p1_stage, h_p1_attn[li], bytes, cudaMemcpyHostToDevice, st));
        return d_p1_stage;
    }

    inline uint16_t* p1_mlp_write_dst(int li, int rows, cudaStream_t st = nullptr) const {
        if (rows <= kFastP1Rows) return d_p1_mlp[li];
        if (use_vram_pack(rows)) {
            if (st) wait_p1_d2h_done(st);
            return vram_pack_mlp(li, rows);
        }
        if (rows > p1_stage_cap || !d_p1_stage) {
            throw std::runtime_error("LoopB5State::p1_mlp_write_dst rows exceeds p1_stage_cap");
        }
        if (st) wait_p1_d2h_done(st);
        return d_p1_stage;
    }

    inline void finish_p1_mlp_snapshot(int li, int rows, cudaStream_t st, cudaStream_t async_d2h_st = nullptr) const {
        if (rows <= kFastP1Rows || use_vram_pack(rows)) return;
        if (rows > p1_stage_cap || !d_p1_stage) {
            throw std::runtime_error("LoopB5State::finish_p1_mlp_snapshot rows exceeds p1_stage_cap");
        }
        ensure_p1_host_slab(rows);
        if (!h_p1_mlp[li]) {
            throw std::runtime_error("LoopB5State::finish_p1_mlp_snapshot host slab unavailable");
        }
        const size_t bytes = static_cast<size_t>(rows) * static_cast<size_t>(kHidden) * sizeof(uint16_t);
        if (async_d2h_st && ev_p1_src && ev_p1_d2h) {
            INKD_CUDA_CHECK(cudaEventRecord(ev_p1_src, st));
            INKD_CUDA_CHECK(cudaStreamWaitEvent(async_d2h_st, ev_p1_src, 0));
            INKD_CUDA_CHECK(cudaMemcpyAsync(h_p1_mlp[li], d_p1_stage, bytes, cudaMemcpyDeviceToHost, async_d2h_st));
            INKD_CUDA_CHECK(cudaEventRecord(ev_p1_d2h, async_d2h_st));
            p1_d2h_busy = true;
        } else {
            INKD_CUDA_CHECK(cudaMemcpyAsync(h_p1_mlp[li], d_p1_stage, bytes, cudaMemcpyDeviceToHost, st));
        }
    }

    inline const uint16_t* stage_p1_mlp(int li, int rows, cudaStream_t st) const {
        if (rows <= kFastP1Rows) return d_p1_mlp[li];
        if (use_vram_pack(rows)) return vram_pack_mlp(li, rows);
        if (rows > p1_stage_cap || !d_p1_stage || !h_p1_mlp[li]) {
            throw std::runtime_error("LoopB5State::stage_p1_mlp rows exceeds p1_stage_cap");
        }
        if (p2_staged_mlp_li == li && ev_p2_h2d) {
            INKD_CUDA_CHECK(cudaStreamWaitEvent(st, ev_p2_h2d, 0));
            p2_staged_mlp_li = -1;
            return d_p1_stage;
        }
        wait_p1_d2h_done(st);
        const size_t bytes = static_cast<size_t>(rows) * static_cast<size_t>(kHidden) * sizeof(uint16_t);
        INKD_CUDA_CHECK(cudaMemcpyAsync(d_p1_stage, h_p1_mlp[li], bytes, cudaMemcpyHostToDevice, st));
        return d_p1_stage;
    }

    void ensure_allocated(int max_batch_rows, int num_slots = 1, int loop_b5_max_rows = 0) {
        const int eff_max = (loop_b5_max_rows > 0)
            ? std::min(max_batch_rows, loop_b5_max_rows)
            : ((num_slots <= 1) ? max_batch_rows : std::min(max_batch_rows, kMaxPrefillChunk));
        const int want_rows = std::max(64, eff_max);
        const int want_slots = std::max(1, num_slots);
        const int want_stage = (eff_max > kFastP1Rows) ? eff_max : 0;
        if (allocated) {
            if (want_rows > rows_cap || want_slots > slots_cap || want_stage > p1_stage_cap) {
                throw std::runtime_error("LoopB5State requested capacity exceeds allocated capacity");
            }
            return;
        }
        auto al128_el = [](size_t n) -> size_t { return (n + 127ull) & ~127ull; };
        constexpr size_t H_DIM = static_cast<size_t>(kHidden);
        constexpr size_t Q_DIM = 6144ull;

        size_t total_el = 0;
        total_el += al128_el(H_DIM);                                // step_embed
        total_el += al128_el(H_DIM);                                // carry_norm_w
        total_el += al128_el(H_DIM);                                // alpha_out
        total_el += al128_el(H_DIM);                                // halt_norm_w
        total_el += al128_el(static_cast<size_t>(kMaxHaltH) * H_DIM);  // halt_w1
        total_el += al128_el(static_cast<size_t>(kMaxHaltH));          // halt_b1
        total_el += al128_el(static_cast<size_t>(kMaxHaltH));          // halt_w2
        total_el += al128_el(1ull);                                    // halt_b2
        for (int li = 0; li < kNL; ++li) {
            total_el += al128_el(static_cast<size_t>(kMaxR2) * H_DIM); // q.lora_A
            total_el += al128_el(Q_DIM * kMaxR2);                      // q.lora_B
            total_el += al128_el(static_cast<size_t>(kMaxR2) * Q_DIM); // o.lora_A
            total_el += al128_el(H_DIM * kMaxR2);                      // o.lora_B
        }
        w_slab_bytes = total_el * sizeof(uint16_t);
        INKD_CUDA_CHECK(cudaMalloc(&d_w_slab, w_slab_bytes));
        INKD_CUDA_CHECK(cudaMemset(d_w_slab, 0, w_slab_bytes));

        size_t off = 0;
        d_step_embed   = d_w_slab + off; off += al128_el(H_DIM);
        d_carry_norm_w = d_w_slab + off; off += al128_el(H_DIM);
        d_alpha_out    = d_w_slab + off; off += al128_el(H_DIM);
        d_halt_norm_w  = d_w_slab + off; off += al128_el(H_DIM);
        d_halt_w1      = d_w_slab + off; off += al128_el(static_cast<size_t>(kMaxHaltH) * H_DIM);
        d_halt_b1      = d_w_slab + off; off += al128_el(static_cast<size_t>(kMaxHaltH));
        d_halt_w2      = d_w_slab + off; off += al128_el(static_cast<size_t>(kMaxHaltH));
        d_halt_b2      = d_w_slab + off; off += al128_el(1ull);
        for (int li = 0; li < kNL; ++li) {
            d_p2_A[li][0] = d_w_slab + off; off += al128_el(static_cast<size_t>(kMaxR2) * H_DIM);
            d_p2_B[li][0] = d_w_slab + off; off += al128_el(Q_DIM * kMaxR2);
            d_p2_A[li][1] = d_w_slab + off; off += al128_el(static_cast<size_t>(kMaxR2) * Q_DIM);
            d_p2_B[li][1] = d_w_slab + off; off += al128_el(H_DIM * kMaxR2);
        }

        INKD_CUDA_CHECK(cudaMalloc(&d_p2_scales, static_cast<size_t>(kNL * 2) * sizeof(float)));
        INKD_CUDA_CHECK(cudaMemset(d_p2_scales, 0, static_cast<size_t>(kNL * 2) * sizeof(float)));
        std::memset(h_p2_scales, 0, sizeof(h_p2_scales));
        std::memset(has_p2_proj, 0, sizeof(has_p2_proj));

        rows_cap = want_rows;
        slots_cap = want_slots;
        INKD_CUDA_CHECK(cudaMalloc(&d_p2_h_tmp, static_cast<size_t>(rows_cap) * kMaxR2 * sizeof(float)));
        INKD_CUDA_CHECK(cudaMalloc(&d_h_p1, static_cast<size_t>(rows_cap) * H_DIM * sizeof(uint16_t)));
        INKD_CUDA_CHECK(cudaMalloc(&d_prelude_blk, static_cast<size_t>(rows_cap) * H_DIM * sizeof(uint16_t)));
        INKD_CUDA_CHECK(cudaMalloc(&d_prelude_rrs, static_cast<size_t>(rows_cap) * sizeof(float)));

        const size_t conv_layer_el = static_cast<size_t>(slots_cap) * 3ull * H_DIM;
        INKD_CUDA_CHECK(cudaMalloc(&d_conv_pre_slab, static_cast<size_t>(2 * kNL) * conv_layer_el * sizeof(float)));
        INKD_CUDA_CHECK(cudaMemset(d_conv_pre_slab, 0, static_cast<size_t>(2 * kNL) * conv_layer_el * sizeof(float)));
        for (int li = 0; li < kNL; ++li) {
            d_conv_a_pre[li] = d_conv_pre_slab + static_cast<size_t>(li) * conv_layer_el;
            d_conv_m_pre[li] = d_conv_pre_slab + static_cast<size_t>(kNL + li) * conv_layer_el;
        }

        const size_t p1_fast_layer_el = static_cast<size_t>(kFastP1Rows) * H_DIM;
        INKD_CUDA_CHECK(cudaMalloc(&d_p1_fast_slab, static_cast<size_t>(2 * kNL) * p1_fast_layer_el * sizeof(uint16_t)));
        for (int li = 0; li < kNL; ++li) {
            d_p1_attn[li] = d_p1_fast_slab + static_cast<size_t>(li) * p1_fast_layer_el;
            d_p1_mlp[li]  = d_p1_fast_slab + static_cast<size_t>(kNL + li) * p1_fast_layer_el;
        }
        p1_stage_cap = want_stage;
        if (p1_stage_cap > 0) {
            const size_t p1_pf_layer_el = static_cast<size_t>(p1_stage_cap) * H_DIM;
            INKD_CUDA_CHECK(cudaMalloc(&d_p1_stage, p1_pf_layer_el * sizeof(uint16_t)));
            // h_p1_prefill_slab is allocated lazily only during large prefills (rows > p1_stage_cap / 12)
            // and released immediately when prefill completes -> 0 MiB pinned RAM at idle/decode!
            h_p1_prefill_slab = nullptr;
            for (int li = 0; li < kNL; ++li) {
                h_p1_attn[li] = nullptr;
                h_p1_mlp[li]  = nullptr;
            }
        }

        INKD_CUDA_CHECK(cudaMalloc(&d_p_loop, static_cast<size_t>(rows_cap) * sizeof(float)));
        INKD_CUDA_CHECK(cudaHostAlloc(&h_p_loop_pin, static_cast<size_t>(rows_cap) * sizeof(float), cudaHostAllocMapped));
        INKD_CUDA_CHECK(cudaHostGetDevicePointer(&d_p_loop_mapped, h_p_loop_pin, 0));
        INKD_CUDA_CHECK(cudaMalloc(&d_action, static_cast<size_t>(rows_cap) * sizeof(uint8_t)));
        INKD_CUDA_CHECK(cudaHostAlloc(&h_action_pin, static_cast<size_t>(rows_cap) * sizeof(uint8_t), cudaHostAllocDefault));
        std::memset(h_p_loop_pin, 0, static_cast<size_t>(rows_cap) * sizeof(float));
        std::memset(h_action_pin, 0, static_cast<size_t>(rows_cap) * sizeof(uint8_t));
        INKD_CUDA_CHECK(cudaEventCreateWithFlags(&halt_done_ev, cudaEventDisableTiming));
        INKD_CUDA_CHECK(cudaEventCreateWithFlags(&ev_p1_src, cudaEventDisableTiming));
        INKD_CUDA_CHECK(cudaEventCreateWithFlags(&ev_p1_d2h, cudaEventDisableTiming));
        INKD_CUDA_CHECK(cudaEventCreateWithFlags(&ev_p2_h2d, cudaEventDisableTiming));
        INKD_CUDA_CHECK(cudaEventCreateWithFlags(&ev_p2_stage_free, cudaEventDisableTiming));
        p1_d2h_busy = false;
        p2_staged_attn_li = -1;
        p2_staged_mlp_li = -1;
        INKD_CUDA_CHECK(cudaMalloc(&d_sparse_rows, static_cast<size_t>(kMaxCompactRows) * sizeof(int4)));
        INKD_CUDA_CHECK(cudaHostAlloc(&h_sparse_rows_pin, static_cast<size_t>(kMaxCompactRows) * sizeof(int4), cudaHostAllocDefault));
        INKD_CUDA_CHECK(cudaMalloc(&d_p2_tmp, static_cast<size_t>(kMaxCompactRows) * H_DIM * sizeof(uint16_t)));
        INKD_CUDA_CHECK(cudaMalloc(&d_saved_blocks, static_cast<size_t>(5 * kMaxCompactRows) * H_DIM * sizeof(uint16_t)));
        INKD_CUDA_CHECK(cudaMalloc(&d_saved_rrs, static_cast<size_t>(5 * kMaxCompactRows) * sizeof(float)));
        INKD_CUDA_CHECK(cudaHostAlloc(&h_sp_meta_pin, 4096, cudaHostAllocDefault));

        allocated = true;
    }

    void clear_active() {
        active = false;
        p2_rank = 0;
        p2_alpha = 0.0f;
        p2_scale = 0.0f;
        std::memset(h_p2_scales, 0, sizeof(h_p2_scales));
        std::memset(has_p2_proj, 0, sizeof(has_p2_proj));
        if (allocated && d_p2_scales) {
            INKD_CUDA_CHECK(cudaMemset(d_p2_scales, 0, static_cast<size_t>(kNL * 2) * sizeof(float)));
        }
    }

    void free_dev() {
        if (d_w_slab) { cudaFree(d_w_slab); d_w_slab = nullptr; }
        if (d_p2_scales) { cudaFree(d_p2_scales); d_p2_scales = nullptr; }
        if (d_p2_h_tmp) { cudaFree(d_p2_h_tmp); d_p2_h_tmp = nullptr; }
        if (d_h_p1) { cudaFree(d_h_p1); d_h_p1 = nullptr; }
        if (d_prelude_blk) { cudaFree(d_prelude_blk); d_prelude_blk = nullptr; }
        if (d_prelude_rrs) { cudaFree(d_prelude_rrs); d_prelude_rrs = nullptr; }
        if (d_conv_pre_slab) { cudaFree(d_conv_pre_slab); d_conv_pre_slab = nullptr; }
        if (d_p1_fast_slab) { cudaFree(d_p1_fast_slab); d_p1_fast_slab = nullptr; }
        if (d_p1_stage) { cudaFree(d_p1_stage); d_p1_stage = nullptr; }
        if (h_p1_prefill_slab) { release_p1_host_slab(); }
        if (d_p_loop) { cudaFree(d_p_loop); d_p_loop = nullptr; }
        if (h_p_loop_pin) { cudaFreeHost(h_p_loop_pin); h_p_loop_pin = nullptr; }
        d_p_loop_mapped = nullptr;
        if (d_action) { cudaFree(d_action); d_action = nullptr; }
        if (h_action_pin) { cudaFreeHost(h_action_pin); h_action_pin = nullptr; }
        if (halt_done_ev) { cudaEventDestroy(halt_done_ev); halt_done_ev = nullptr; }
        if (ev_p1_src) { cudaEventDestroy(ev_p1_src); ev_p1_src = nullptr; }
        if (ev_p1_d2h) { cudaEventDestroy(ev_p1_d2h); ev_p1_d2h = nullptr; }
        if (ev_p2_h2d) { cudaEventDestroy(ev_p2_h2d); ev_p2_h2d = nullptr; }
        if (ev_p2_stage_free) { cudaEventDestroy(ev_p2_stage_free); ev_p2_stage_free = nullptr; }
        p1_d2h_busy = false;
        p2_staged_attn_li = -1;
        p2_staged_mlp_li = -1;
        if (d_sparse_rows) { cudaFree(d_sparse_rows); d_sparse_rows = nullptr; }
        if (h_sparse_rows_pin) { cudaFreeHost(h_sparse_rows_pin); h_sparse_rows_pin = nullptr; }
        if (d_p2_tmp) { cudaFree(d_p2_tmp); d_p2_tmp = nullptr; }
        if (d_saved_blocks) { cudaFree(d_saved_blocks); d_saved_blocks = nullptr; }
        if (d_saved_rrs) { cudaFree(d_saved_rrs); d_saved_rrs = nullptr; }
        if (h_sp_meta_pin) { cudaFreeHost(h_sp_meta_pin); h_sp_meta_pin = nullptr; }
        d_step_embed = d_carry_norm_w = d_alpha_out = d_halt_norm_w = nullptr;
        d_halt_w1 = d_halt_b1 = d_halt_w2 = d_halt_b2 = nullptr;
        std::memset(d_p2_A, 0, sizeof(d_p2_A));
        std::memset(d_p2_B, 0, sizeof(d_p2_B));
        std::memset(d_conv_a_pre, 0, sizeof(d_conv_a_pre));
        std::memset(d_conv_m_pre, 0, sizeof(d_conv_m_pre));
        std::memset(d_p1_attn, 0, sizeof(d_p1_attn));
        std::memset(d_p1_mlp, 0, sizeof(d_p1_mlp));
        std::memset(h_p1_attn, 0, sizeof(h_p1_attn));
        std::memset(h_p1_mlp, 0, sizeof(h_p1_mlp));
        std::memset(h_p2_scales, 0, sizeof(h_p2_scales));
        std::memset(has_p2_proj, 0, sizeof(has_p2_proj));
        w_slab_bytes = 0;
        allocated = false;
        active = false;
        p2_rank = 0;
        p2_alpha = 0.0f;
        p2_scale = 0.0f;
        halt_h = 128;
        rows_cap = 0;
        slots_cap = 0;
        p1_stage_cap = 0;
    }
};

// Helper: find tensor in safetensors with exact canonical name or optional "model.llm." prefix fallback.
inline const TensorInfo* find_adapter_tensor(const MappedSafetensors& ms, const std::string& canonical) {
    auto it = ms.tensors.find(canonical);
    if (it != ms.tensors.end()) return &it->second;
    auto it2 = ms.tensors.find("model.llm." + canonical);
    if (it2 != ms.tensors.end()) return &it2->second;
    return nullptr;
}

inline void copy_f32_tensor_to_dev(
    const MappedSafetensors& ms,
    const TensorInfo& ti,
    float* d_dst,
    int64_t expected_numel,
    const std::string& label
) {
    if (ti.numel() != expected_numel) {
        throw std::runtime_error("Adapter tensor " + label + " numel mismatch: got " +
                                 std::to_string(ti.numel()) + ", expected " + std::to_string(expected_numel));
    }
    if (ti.dtype == "F32") {
        INKD_CUDA_CHECK(cudaMemcpy(d_dst, ms.data_ptr(ti), static_cast<size_t>(expected_numel) * sizeof(float), cudaMemcpyHostToDevice));
    } else if (ti.dtype == "BF16") {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(ms.data_ptr(ti));
        std::vector<float> tmp(static_cast<size_t>(expected_numel));
        for (int64_t i = 0; i < expected_numel; ++i) {
            uint32_t u = static_cast<uint32_t>(src[i]) << 16;
            std::memcpy(&tmp[i], &u, sizeof(float));
        }
        INKD_CUDA_CHECK(cudaMemcpy(d_dst, tmp.data(), static_cast<size_t>(expected_numel) * sizeof(float), cudaMemcpyHostToDevice));
    } else {
        throw std::runtime_error("Adapter tensor " + label + " unsupported dtype: " + ti.dtype + " (expected F32)");
    }
}

inline void copy_bf16_tensor_to_dev(
    const MappedSafetensors& ms,
    const TensorInfo& ti,
    uint16_t* d_dst,
    int64_t expected_numel,
    const std::string& label
) {
    if (ti.numel() != expected_numel) {
        throw std::runtime_error("Adapter tensor " + label + " numel mismatch: got " +
                                 std::to_string(ti.numel()) + ", expected " + std::to_string(expected_numel));
    }
    if (ti.dtype == "BF16") {
        INKD_CUDA_CHECK(cudaMemcpy(d_dst, ms.data_ptr(ti), static_cast<size_t>(expected_numel) * sizeof(uint16_t), cudaMemcpyHostToDevice));
    } else if (ti.dtype == "F32") {
        const float* src = reinterpret_cast<const float*>(ms.data_ptr(ti));
        std::vector<uint16_t> tmp(static_cast<size_t>(expected_numel));
        for (int64_t i = 0; i < expected_numel; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &src[i], sizeof(float));
            tmp[static_cast<size_t>(i)] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        }
        INKD_CUDA_CHECK(cudaMemcpy(d_dst, tmp.data(), static_cast<size_t>(expected_numel) * sizeof(uint16_t), cudaMemcpyHostToDevice));
    } else {
        throw std::runtime_error("Adapter tensor " + label + " unsupported dtype: " + ti.dtype + " (expected BF16)");
    }
}

// Lightweight header-only peek to check whether an adapter safetensors file activates Loop-B5.
inline bool adapter_has_loop_b5(const std::string& adapter_path) {
    if (adapter_path.empty()) return false;
    MappedSafetensors ms;
    ms.open_file(adapter_path, 0, /*do_mmap=*/false);
    return find_adapter_tensor(ms, "loop_b5.step_embed") != nullptr;
}

// Optional StepFun B5 (L30..35) loop tensor loader. Leaves loop_b5.active=false if no loop_b5.* tensors exist.
inline bool load_loop_b5_tensors(
    const MappedSafetensors& ms,
    int max_batch_rows,
    int num_slots,
    LoopB5State& lb,
    LoraLoadStats& stats,
    int loop_b5_max_rows = 0
) {
    const TensorInfo* t_se  = find_adapter_tensor(ms, "loop_b5.step_embed");
    const TensorInfo* t_cnw = find_adapter_tensor(ms, "loop_b5.carry_norm_weight");
    const TensorInfo* t_ao  = find_adapter_tensor(ms, "loop_b5.alpha_out");
    const TensorInfo* t_hnw = find_adapter_tensor(ms, "loop_b5.halt_norm_weight");
    const TensorInfo* t_hw1 = find_adapter_tensor(ms, "loop_b5.halt_w1");
    const TensorInfo* t_hb1 = find_adapter_tensor(ms, "loop_b5.halt_b1");
    const TensorInfo* t_hw2 = find_adapter_tensor(ms, "loop_b5.halt_w2");
    const TensorInfo* t_hb2 = find_adapter_tensor(ms, "loop_b5.halt_b2");
    const bool any_req = (t_se || t_cnw || t_ao || t_hnw || t_hw1 || t_hb1 || t_hw2 || t_hb2);
    if (!any_req) {
        lb.clear_active();
        return false;
    }
    if (!(t_se && t_cnw && t_ao && t_hnw && t_hw1 && t_hb1 && t_hw2 && t_hb2)) {
        throw std::runtime_error("Incomplete loop_b5.* tensor set in adapter safetensors");
    }
    if (t_hw1->shape.size() != 2 || t_hw1->shape[1] != kHidden) {
        throw std::runtime_error("loop_b5.halt_w1 must have shape [halt_h, 4608]");
    }
    const int halt_h = static_cast<int>(t_hw1->shape[0]);
    if (halt_h <= 0 || halt_h > LoopB5State::kMaxHaltH) {
        throw std::runtime_error("loop_b5.halt_w1 halt_h out of range [1.." +
                                 std::to_string(LoopB5State::kMaxHaltH) + "]: " + std::to_string(halt_h));
    }

    // Parse optional __metadata__ for p2_lora
    int meta_r2 = 0;
    float meta_a2 = -1.0f;
    {
        auto it = ms.metadata.find("loop_b5_p2_lora_rank");
        if (it != ms.metadata.end() && !it->second.empty()) {
            meta_r2 = std::stoi(it->second);
            if (meta_r2 < 0 || meta_r2 > LoopB5State::kMaxR2) {
                throw std::runtime_error("loop_b5_p2_lora_rank out of range [0.." +
                                         std::to_string(LoopB5State::kMaxR2) + "]: " + std::to_string(meta_r2));
            }
        }
        auto it_a = ms.metadata.find("loop_b5_p2_lora_alpha");
        if (it_a != ms.metadata.end() && !it_a->second.empty()) {
            meta_a2 = std::stof(it_a->second);
        }
    }

    // Validate optional p2_lora pairs on L30..35 {q, o}
    struct PendingP2 {
        int li;
        int p;  // 0=q, 1=o
        int N;
        int K;
        const TensorInfo* ta;
        const TensorInfo* tb;
    };
    std::vector<PendingP2> p2_pairs;
    p2_pairs.reserve(LoopB5State::kNL * 2);
    int det_r2 = meta_r2;
    for (int li = 0; li < LoopB5State::kNL; ++li) {
        const int l = LoopB5State::kLStart + li;
        for (int p = 0; p < 2; ++p) {
            const char* pname = (p == 0) ? "q" : "o";
            const int N = (p == 0) ? 6144 : kHidden;
            const int K = (p == 0) ? kHidden : 6144;
            std::string pfx = "loop_b5.p2_lora.layers." + std::to_string(l) + "." + pname;
            const TensorInfo* ta = find_adapter_tensor(ms, pfx + ".lora_A");
            const TensorInfo* tb = find_adapter_tensor(ms, pfx + ".lora_B");
            if (!ta && !tb) continue;
            if (!ta || !tb) {
                throw std::runtime_error("Incomplete loop_b5 p2_lora pair for " + pfx);
            }
            if (ta->shape.size() != 2 || tb->shape.size() != 2) {
                throw std::runtime_error("loop_b5 p2_lora tensors must be 2D: " + pfx);
            }
            const int r_a = static_cast<int>(ta->shape[0]);
            const int k_a = static_cast<int>(ta->shape[1]);
            const int n_b = static_cast<int>(tb->shape[0]);
            const int r_b = static_cast<int>(tb->shape[1]);
            if (k_a != K || n_b != N || r_a != r_b || r_a <= 0 || r_a > LoopB5State::kMaxR2) {
                throw std::runtime_error("loop_b5 p2_lora shape mismatch for " + pfx);
            }
            if (det_r2 == 0) det_r2 = r_a;
            else if (det_r2 != r_a) {
                throw std::runtime_error("Inconsistent loop_b5 p2_lora rank at " + pfx);
            }
            p2_pairs.push_back(PendingP2{li, p, N, K, ta, tb});
        }
    }

    lb.ensure_allocated(max_batch_rows, num_slots, loop_b5_max_rows);
    lb.clear_active();
    lb.halt_h = halt_h;

    copy_bf16_tensor_to_dev(ms, *t_se,  lb.d_step_embed,   kHidden, "loop_b5.step_embed");
    copy_bf16_tensor_to_dev(ms, *t_cnw, lb.d_carry_norm_w, kHidden, "loop_b5.carry_norm_weight");
    copy_bf16_tensor_to_dev(ms, *t_ao,  lb.d_alpha_out,    kHidden, "loop_b5.alpha_out");
    copy_bf16_tensor_to_dev(ms, *t_hnw, lb.d_halt_norm_w,  kHidden, "loop_b5.halt_norm_weight");
    copy_bf16_tensor_to_dev(ms, *t_hw1, lb.d_halt_w1, static_cast<int64_t>(halt_h) * kHidden, "loop_b5.halt_w1");
    copy_bf16_tensor_to_dev(ms, *t_hb1, lb.d_halt_b1, static_cast<int64_t>(halt_h), "loop_b5.halt_b1");
    copy_bf16_tensor_to_dev(ms, *t_hw2, lb.d_halt_w2, static_cast<int64_t>(halt_h), "loop_b5.halt_w2");
    copy_bf16_tensor_to_dev(ms, *t_hb2, lb.d_halt_b2, 1, "loop_b5.halt_b2");

    if (!p2_pairs.empty()) {
        const float eff_a2 = (meta_a2 >= 0.0f) ? meta_a2 : static_cast<float>(det_r2);
        const float eff_s2 = eff_a2 / static_cast<float>(det_r2);
        for (int li = 0; li < LoopB5State::kNL; ++li) {
            INKD_CUDA_CHECK(cudaMemset(lb.d_p2_B[li][0], 0, static_cast<size_t>(6144) * det_r2 * sizeof(uint16_t)));
            INKD_CUDA_CHECK(cudaMemset(lb.d_p2_B[li][1], 0, static_cast<size_t>(kHidden) * det_r2 * sizeof(uint16_t)));
        }
        for (const auto& pp : p2_pairs) {
            const int l = LoopB5State::kLStart + pp.li;
            const char* pname = (pp.p == 0) ? "q" : "o";
            std::string pfx = "loop_b5.p2_lora.layers." + std::to_string(l) + "." + pname;
            copy_bf16_tensor_to_dev(ms, *pp.ta, lb.d_p2_A[pp.li][pp.p], static_cast<int64_t>(det_r2) * pp.K, pfx + ".lora_A");
            copy_bf16_tensor_to_dev(ms, *pp.tb, lb.d_p2_B[pp.li][pp.p], static_cast<int64_t>(pp.N) * det_r2, pfx + ".lora_B");
            lb.has_p2_proj[pp.li][pp.p] = true;
            lb.h_p2_scales[pp.li][pp.p] = eff_s2;
        }
        INKD_CUDA_CHECK(cudaMemcpy(lb.d_p2_scales, &lb.h_p2_scales[0][0],
                                   static_cast<size_t>(LoopB5State::kNL * 2) * sizeof(float),
                                   cudaMemcpyHostToDevice));
        lb.p2_rank = det_r2;
        lb.p2_alpha = eff_a2;
        lb.p2_scale = eff_s2;
    }

    lb.active = true;
    stats.has_loop_b5 = true;
    stats.loop_b5_p2_rank = lb.p2_rank;
    stats.loop_b5_halt_h = lb.halt_h;
    return true;
}

// Host-side restore of native routers + AttnRes queries to pristine stock weights (zero drift!).
struct NativeAdapterTargets {
    float* d_output_query = nullptr;
    uint16_t* d_router_w[kNumLayers] = {};
    float* d_router_bias[kNumLayers] = {};
    float* d_attn_q[kNumLayers] = {};
    float* d_mlp_q[kNumLayers] = {};
};

inline void restore_native_from_backup(const AdapterBaseBackup& bak, const NativeAdapterTargets& dst) {
    if (!bak.captured) return;
    if (dst.d_output_query && !bak.output_query.empty()) {
        INKD_CUDA_CHECK(cudaMemcpy(dst.d_output_query, bak.output_query.data(),
                                   bak.output_query.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    for (int l = 0; l < kNumLayers; ++l) {
        if (dst.d_router_w[l] && !bak.router_w[l].empty()) {
            INKD_CUDA_CHECK(cudaMemcpy(dst.d_router_w[l], bak.router_w[l].data(),
                                       bak.router_w[l].size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }
        if (dst.d_router_bias[l] && !bak.router_bias[l].empty()) {
            INKD_CUDA_CHECK(cudaMemcpy(dst.d_router_bias[l], bak.router_bias[l].data(),
                                       bak.router_bias[l].size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        if (dst.d_attn_q[l] && !bak.attn_q[l].empty()) {
            INKD_CUDA_CHECK(cudaMemcpy(dst.d_attn_q[l], bak.attn_q[l].data(),
                                       bak.attn_q[l].size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        if (dst.d_mlp_q[l] && !bak.mlp_q[l].empty()) {
            INKD_CUDA_CHECK(cudaMemcpy(dst.d_mlp_q[l], bak.mlp_q[l].data(),
                                       bak.mlp_q[l].size() * sizeof(float), cudaMemcpyHostToDevice));
        }
    }
}

// Atomic, zero-drift loader for `adapter_rl_48l.safetensors` (or stock reset when `adapter_path` is empty).
inline LoraLoadStats load_adapter_safetensors(
    const std::string& adapter_path,
    int max_batch_rows,
    LoraAdapterState& lora,
    const AdapterBaseBackup& bak,
    const NativeAdapterTargets& native_dst,
    LoopB5State* loop_b5 = nullptr,
    int num_slots = 1,
    bool allow_loop_b5 = true,
    int loop_b5_max_rows = 0
) {
    LoraLoadStats stats{};

    // Always restore pristine native weights first so omitted tensors cleanly revert to stock!
    restore_native_from_backup(bak, native_dst);

    // Clear host & device LoRA active scales.
    std::memset(lora.h_scales, 0, sizeof(lora.h_scales));
    std::memset(lora.has_proj, 0, sizeof(lora.has_proj));
    if (lora.allocated && lora.d_scales) {
        INKD_CUDA_CHECK(cudaMemset(lora.d_scales, 0, static_cast<size_t>(kNumLayers) * kNumLoraProjs * sizeof(float)));
    }
    if (loop_b5) {
        loop_b5->clear_active();
    }

    if (adapter_path.empty()) {
        lora.active = false;
        lora.rank = 0;
        lora.alpha = 0.0f;
        lora.loaded_path.clear();
        return stats;
    }

    MappedSafetensors ms;
    ms.open_file(adapter_path, 0, /*do_mmap=*/true);

    // Parse optional __metadata__ ("lora_rank", "lora_alpha")
    int meta_rank = 0;
    float meta_alpha = -1.0f;
    {
        auto it_r = ms.metadata.find("lora_rank");
        if (it_r != ms.metadata.end() && !it_r->second.empty()) {
            meta_rank = std::stoi(it_r->second);
            if (meta_rank < 0 || meta_rank > kLoraMaxRank) {
                throw std::runtime_error("Adapter lora_rank out of range [0.." + std::to_string(kLoraMaxRank) +
                                         "]: " + std::to_string(meta_rank));
            }
        }
        auto it_a = ms.metadata.find("lora_alpha");
        if (it_a != ms.metadata.end() && !it_a->second.empty()) {
            meta_alpha = std::stof(it_a->second);
        }
    }

    // Pass 1: Validate all present LoRA pairs and infer/verify unified rank r in [1..64].
    int detected_rank = meta_rank;
    struct PendingPair {
        int l;
        int p;
        int N;
        int K;
        const TensorInfo* ta;
        const TensorInfo* tb;
    };
    std::vector<PendingPair> pairs;
    pairs.reserve(kNumLayers * kNumLoraProjs);

    for (int l = 0; l < kNumLayers; ++l) {
        for (int p = 0; p < kNumLoraProjs; ++p) {
            std::string pfx = "layers." + std::to_string(l) + "." + lora_proj_name(p);
            const TensorInfo* ta = find_adapter_tensor(ms, pfx + ".lora_A");
            const TensorInfo* tb = find_adapter_tensor(ms, pfx + ".lora_B");
            if (!ta && !tb) continue;
            if (!ta || !tb) {
                throw std::runtime_error("Incomplete LoRA pair for " + pfx + " (both lora_A and lora_B required)");
            }
            if (ta->dtype != "BF16" || tb->dtype != "BF16") {
                throw std::runtime_error("LoRA pair " + pfx + " must be BF16 (got A=" + ta->dtype + ", B=" + tb->dtype + ")");
            }
            int N = 0, K = 0;
            lora_proj_dims(p, N, K);
            if (ta->shape.size() != 2 || tb->shape.size() != 2) {
                throw std::runtime_error("LoRA pair " + pfx + " must be 2D tensors");
            }
            int r_a = static_cast<int>(ta->shape[0]);
            int k_a = static_cast<int>(ta->shape[1]);
            int n_b = static_cast<int>(tb->shape[0]);
            int r_b = static_cast<int>(tb->shape[1]);
            if (k_a != K || n_b != N || r_a != r_b || r_a <= 0 || r_a > kLoraMaxRank) {
                throw std::runtime_error("LoRA shape mismatch for " + pfx +
                                         ": A=[" + std::to_string(r_a) + "," + std::to_string(k_a) +
                                         "], B=[" + std::to_string(n_b) + "," + std::to_string(r_b) +
                                         "], expected [r," + std::to_string(K) + "] & [" + std::to_string(N) + ",r] with 1<=r<=" +
                                         std::to_string(kLoraMaxRank));
            }
            if (detected_rank == 0) {
                detected_rank = r_a;
            } else if (detected_rank != r_a) {
                throw std::runtime_error("Inconsistent LoRA rank across tensors at " + pfx +
                                         ": got " + std::to_string(r_a) + ", expected " + std::to_string(detected_rank));
            }
            pairs.push_back(PendingPair{l, p, N, K, ta, tb});
        }
    }

    float eff_alpha = (meta_alpha >= 0.0f) ? meta_alpha : static_cast<float>(std::max(1, detected_rank));
    float eff_scale = (detected_rank > 0) ? (eff_alpha / static_cast<float>(detected_rank)) : 0.0f;

    // Pass 2: Upload LoRA pairs into fixed device slab (allocated once; pointers NEVER change!).
    if (!pairs.empty()) {
        lora.ensure_allocated(max_batch_rows);
        // Zero all B slots first so any omitted projection is guaranteed 0 in-place even inside captured graphs.
        for (int l = 0; l < kNumLayers; ++l) {
            for (int p = 0; p < kNumLoraProjs; ++p) {
                int N = 0, K = 0;
                lora_proj_dims(p, N, K);
                INKD_CUDA_CHECK(cudaMemset(lora.d_B[l][p], 0, static_cast<size_t>(N) * detected_rank * sizeof(uint16_t)));
            }
        }
        for (const auto& pp : pairs) {
            copy_bf16_tensor_to_dev(ms, *pp.ta, lora.d_A[pp.l][pp.p],
                                    static_cast<int64_t>(detected_rank) * pp.K,
                                    "layers." + std::to_string(pp.l) + "." + lora_proj_name(pp.p) + ".lora_A");
            copy_bf16_tensor_to_dev(ms, *pp.tb, lora.d_B[pp.l][pp.p],
                                    static_cast<int64_t>(pp.N) * detected_rank,
                                    "layers." + std::to_string(pp.l) + "." + lora_proj_name(pp.p) + ".lora_B");
            lora.has_proj[pp.l][pp.p] = true;
            lora.h_scales[pp.l][pp.p] = eff_scale;
        }
        INKD_CUDA_CHECK(cudaMemcpy(lora.d_scales, &lora.h_scales[0][0],
                                   static_cast<size_t>(kNumLayers) * kNumLoraProjs * sizeof(float),
                                   cudaMemcpyHostToDevice));
    }

    // Pass 3: Upload optional native updated weights (routers + AttnRes queries + output_query) in-place!
    for (int l = 0; l < kNumLayers; ++l) {
        std::string lpfx = "layers." + std::to_string(l) + ".";
        if (const TensorInfo* ti = find_adapter_tensor(ms, lpfx + "mlp.gate.weight")) {
            if (native_dst.d_router_w[l]) {
                copy_bf16_tensor_to_dev(ms, *ti, native_dst.d_router_w[l],
                                        static_cast<int64_t>(kNumExperts) * kHidden, lpfx + "mlp.gate.weight");
                stats.n_router_w++;
            }
        }
        if (const TensorInfo* ti = find_adapter_tensor(ms, lpfx + "mlp.gate.bias")) {
            if (native_dst.d_router_bias[l]) {
                copy_f32_tensor_to_dev(ms, *ti, native_dst.d_router_bias[l],
                                       static_cast<int64_t>(kNumExperts), lpfx + "mlp.gate.bias");
                stats.n_router_bias++;
            }
        }
        if (const TensorInfo* ti = find_adapter_tensor(ms, lpfx + "attn_q")) {
            if (l > 0 && native_dst.d_attn_q[l]) {
                int64_t expected_nq = ((l % 6) == 5) ? 3 : 1;
                copy_f32_tensor_to_dev(ms, *ti, native_dst.d_attn_q[l],
                                       expected_nq * kHidden, lpfx + "attn_q");
                stats.n_attn_q++;
            }
        }
        if (const TensorInfo* ti = find_adapter_tensor(ms, lpfx + "mlp_q")) {
            if (native_dst.d_mlp_q[l]) {
                copy_f32_tensor_to_dev(ms, *ti, native_dst.d_mlp_q[l],
                                       static_cast<int64_t>(kHidden), lpfx + "mlp_q");
                stats.n_mlp_q++;
            }
        }
    }
    if (const TensorInfo* ti = find_adapter_tensor(ms, "output_query")) {
        if (native_dst.d_output_query) {
            copy_f32_tensor_to_dev(ms, *ti, native_dst.d_output_query,
                                   static_cast<int64_t>(kHidden), "output_query");
            stats.has_output_query = true;
        }
    }

    if (loop_b5 && allow_loop_b5) {
        load_loop_b5_tensors(ms, max_batch_rows, num_slots, *loop_b5, stats, loop_b5_max_rows);
    }

    lora.active = !pairs.empty();
    lora.rank = lora.active ? detected_rank : 0;
    lora.alpha = lora.active ? eff_alpha : 0.0f;
    lora.loaded_path = adapter_path;

    stats.rank = lora.rank;
    stats.alpha = lora.alpha;
    stats.n_lora_pairs = static_cast<int>(pairs.size());
    return stats;
}

#ifdef __CUDACC__

// =================================================================================================
// Fast Blackwell sm_120a LoRA Residual-Add Kernels (`Y += scale * (X @ A^T) @ B^T`)
//   - Decode / MTP verify (rows <= 8): 100% CUDA-Graph safe via device-side `*d_scale` & fixed ptrs.
//   - Prefill (rows > 8): cuBLAS BF16->FP32 Tensor Core GEMM for X @ A^T + bank-conflict-free
//     tiled FP32-accumulating `ink_lora_up_add_prefill` for Y += scale * H @ B^T.
// =================================================================================================

template <int MAX_M>
__global__ void ink_lora_down_small_m(
    const uint16_t* __restrict__ X,     // [M, K] BF16
    const uint16_t* __restrict__ A,     // [r, K] BF16
    float* __restrict__ H_mid,          // [M, r] FP32
    const float* __restrict__ d_scale,  // optional device scalar
    float scale_imm,
    int M, int K, int r
) {
    const float sc = (d_scale != nullptr) ? *d_scale : scale_imm;
    if (sc == 0.0f) return;

    const int j = blockIdx.x;
    if (j >= r) return;
    const int tid = threadIdx.x;

    const uint16_t* a_row = A + static_cast<size_t>(j) * K;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const bool vec8_ok = ((K & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(a_row) & 15u) == 0u);
    if (vec8_ok) {
        const int k8 = K >> 3;
        for (int i = tid; i < k8; i += 256) {
            uint4 av = *reinterpret_cast<const uint4*>(a_row + (i << 3));
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
            float af[8];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 f2 = __bfloat1622float2(a2[q]);
                af[2 * q]     = f2.x;
                af[2 * q + 1] = f2.y;
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    uint4 xv = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + (i << 3));
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float2 xf = __bfloat1622float2(x2[q]);
                        acc[m] = fmaf(xf.x, af[2 * q], acc[m]);
                        acc[m] = fmaf(xf.y, af[2 * q + 1], acc[m]);
                    }
                }
            }
        }
    } else {
        for (int k = tid; k < K; k += 256) {
            float af = __bfloat162float(__ushort_as_bfloat16(a_row[k]));
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    float xf = __bfloat162float(__ushort_as_bfloat16(X[static_cast<size_t>(m) * K + k]));
                    acc[m] = fmaf(xf, af, acc[m]);
                }
            }
        }
    }

    __shared__ float smem[8][MAX_M];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) smem[warp][m] = v;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < M) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += smem[w][lane];
        H_mid[static_cast<size_t>(lane) * r + j] = sum;
    }
}

template <int MAX_M>
__global__ void ink_lora_up_add_small_m(
    const float* __restrict__ H_mid,    // [M, r] FP32
    const uint16_t* __restrict__ B,     // [N, r] BF16
    uint16_t* __restrict__ Y,           // [M, N] BF16 (in-place add!)
    const float* __restrict__ d_scale,  // optional device scalar
    float scale_imm,
    int M, int N, int r
) {
    const float sc = (d_scale != nullptr) ? *d_scale : scale_imm;
    if (sc == 0.0f) return;

    __shared__ float sh[MAX_M][kLoraMaxRank];
    const int tid = threadIdx.x;
    const int mr = M * r;
    for (int idx = tid; idx < mr; idx += 256) {
        int m = idx / r;
        int j = idx % r;
        sh[m][j] = H_mid[idx];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    const uint16_t* b_row = B + static_cast<size_t>(n) * r;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int j = lane; j < r; j += 32) {
        float bv = __bfloat162float(__ushort_as_bfloat16(b_row[j]));
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) acc[m] = fmaf(sh[m][j], bv, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0 && v != 0.0f) {
                size_t y_idx = static_cast<size_t>(m) * N + n;
                float yv = __bfloat162float(__ushort_as_bfloat16(Y[y_idx]));
                Y[y_idx] = __bfloat16_as_ushort(__float2bfloat16_rn(fmaf(sc, v, yv)));
            }
        }
    }
}

__global__ void ink_lora_up_add_prefill(
    const float* __restrict__ H_mid,    // [M, r] FP32
    const uint16_t* __restrict__ B,     // [N, r] BF16
    uint16_t* __restrict__ Y,           // [M, N] BF16 (in-place add!)
    const float* __restrict__ d_scale,  // optional device scalar
    float scale_imm,
    int M, int N, int r
) {
    const float sc = (d_scale != nullptr) ? *d_scale : scale_imm;
    if (sc == 0.0f) return;

    // Tile BM=32, BN=64 with 256 threads (16x16), padded stride 65 for zero SMEM bank conflicts!
    __shared__ float sH[32][kLoraMaxRank + 1];
    __shared__ float sB[64][kLoraMaxRank + 1];

    const int tid = threadIdx.x;
    const int ty = tid >> 4;   // 0..15
    const int tx = tid & 15;   // 0..15
    const int m_tile = blockIdx.y * 32;
    const int n_tile = blockIdx.x * 64;

    const int tot_h = 32 * r;
    for (int idx = tid; idx < tot_h; idx += 256) {
        int lm = idx / r;
        int j  = idx % r;
        int gm = m_tile + lm;
        sH[lm][j] = (gm < M) ? H_mid[static_cast<size_t>(gm) * r + j] : 0.0f;
    }
    const int tot_b = 64 * r;
    for (int idx = tid; idx < tot_b; idx += 256) {
        int ln = idx / r;
        int j  = idx % r;
        int gn = n_tile + ln;
        sB[ln][j] = (gn < N) ? __bfloat162float(__ushort_as_bfloat16(B[static_cast<size_t>(gn) * r + j])) : 0.0f;
    }
    __syncthreads();

    float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;
    for (int j = 0; j < r; ++j) {
        float h0 = sH[ty][j];
        float h1 = sH[ty + 16][j];
        float b0 = sB[tx][j];
        float b1 = sB[tx + 16][j];
        float b2 = sB[tx + 32][j];
        float b3 = sB[tx + 48][j];
        acc00 = fmaf(h0, b0, acc00);
        acc01 = fmaf(h0, b1, acc01);
        acc02 = fmaf(h0, b2, acc02);
        acc03 = fmaf(h0, b3, acc03);
        acc10 = fmaf(h1, b0, acc10);
        acc11 = fmaf(h1, b1, acc11);
        acc12 = fmaf(h1, b2, acc12);
        acc13 = fmaf(h1, b3, acc13);
    }

    auto store_if_nz = [&](int gm, int gn, float v) {
        if (gm < M && gn < N && v != 0.0f) {
            size_t y_idx = static_cast<size_t>(gm) * N + gn;
            float yv = __bfloat162float(__ushort_as_bfloat16(Y[y_idx]));
            Y[y_idx] = __bfloat16_as_ushort(__float2bfloat16_rn(fmaf(sc, v, yv)));
        }
    };
    const int gm0 = m_tile + ty;
    const int gm1 = gm0 + 16;
    const int gn0 = n_tile + tx;
    store_if_nz(gm0, gn0,      acc00);
    store_if_nz(gm0, gn0 + 16, acc01);
    store_if_nz(gm0, gn0 + 32, acc02);
    store_if_nz(gm0, gn0 + 48, acc03);
    store_if_nz(gm1, gn0,      acc10);
    store_if_nz(gm1, gn0 + 16, acc11);
    store_if_nz(gm1, gn0 + 32, acc12);
    store_if_nz(gm1, gn0 + 48, acc13);
}

// Vectorized coalesced up-add for r % 8 == 0 (r=8,16,32,64):
//   - 32 output rows per CTA, 128 threads (4 threads/row, uint4 loads of B -> 4x wider loads, 2 shuffles)
//   - 100% coalesced BF16 RMW of Y across 32 contiguous columns per warp!
template <int MAX_M>
__global__ void __launch_bounds__(128) ink_lora_up_add_vec8_small_m(
    const float* __restrict__ H_mid,    // [M, r] FP32
    const uint16_t* __restrict__ B,     // [N, r] BF16 (16B aligned, r % 8 == 0)
    uint16_t* __restrict__ Y,           // [M, N] BF16 (in-place add!)
    const float* __restrict__ d_scale,
    float scale_imm,
    int M, int N, int r
) {
    const float sc = (d_scale != nullptr) ? *d_scale : scale_imm;
    if (sc == 0.0f) return;

    __shared__ float sh[MAX_M][kLoraMaxRank];
    const int tid = threadIdx.x;
    const int mr = M * r;
    for (int idx = tid; idx < mr; idx += 128) {
        sh[idx / r][idx % r] = H_mid[idx];
    }
    __syncthreads();

    const int n_base = static_cast<int>(blockIdx.x) * 32;
    const int ln = tid >> 2;   // 0..31
    const int sub = tid & 3;   // 0..3
    const int n = n_base + ln;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if (n < N) {
        const uint16_t* b_row = B + static_cast<size_t>(n) * r;
        for (int j = sub * 8; j < r; j += 32) {
            uint4 bv = *reinterpret_cast<const uint4*>(b_row + j);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float bf[8];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 f2 = __bfloat1622float2(b2[q]);
                bf[2 * q]     = f2.x;
                bf[2 * q + 1] = f2.y;
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const float* hm = &sh[m][j];
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        acc[m] = fmaf(hm[q], bf[q], acc[m]);
                    }
                }
            }
        }
    }

    __shared__ float out_sh[MAX_M][32];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (sub == 0) out_sh[m][ln] = v;
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = n_base + lane;
    if (col < N) {
        for (int m = warp; m < M; m += 4) {
            float v = out_sh[m][lane];
            if (v != 0.0f) {
                size_t y_idx = static_cast<size_t>(m) * N + col;
                float yv = __bfloat162float(__ushort_as_bfloat16(Y[y_idx]));
                Y[y_idx] = __bfloat16_as_ushort(__float2bfloat16_rn(fmaf(sc, v, yv)));
            }
        }
    }
}

__device__ __forceinline__ uint4 ink_lora_ld_nc_u4(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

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

// Fused 4-projection attention LoRA (works for BOTH local single-X AND global per-proj X[4]!).
// Cuts 8 launches/layer -> 2 launches/layer across ALL 48 layers + Split-K down + compact tile grid!
struct LoraProj4Args {
    const uint16_t* X[4];
    const uint16_t* A[4];
    const uint16_t* B[4];
    uint16_t* Y[4];
    const float* d_scale[4];
    float scale_imm[4];
    int N[4];
    int tile_off[5];
};

template <int MAX_M, int SK, bool EXACT_M = false>
__global__ void __launch_bounds__(256) ink_lora_down_sk_small_m(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ A,
    float* __restrict__ H_part,       // [SK, M, r]
    const float* __restrict__ d_scale,
    float scale_imm,
    int M, int K, int r
) {
    const float sc = (d_scale != nullptr) ? *d_scale : scale_imm;
    if (sc == 0.0f) return;
    const int j = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.y);
    if (j >= r) return;
    const int tid = threadIdx.x;
    const uint16_t* a_row = A + static_cast<size_t>(j) * K;
    const int k8 = K >> 3;
    const int c_per = (k8 + SK - 1) / SK;
    const int i_beg = sk * c_per;
    const int i_end = min(k8, (sk + 1) * c_per);
    const int M_eff = EXACT_M ? MAX_M : M;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int i = i_beg + tid;
    uint4 nav = (i < i_end) ? ink_lora_ld_nc_u4(reinterpret_cast<const uint4*>(a_row + (i << 3))) : make_uint4(0u, 0u, 0u, 0u);
    ink_pdl_wait();
    for (; i < i_end; i += 256) {
        const uint4 av = nav;
        const int inxt = i + 256;
        if (inxt < i_end) nav = ink_lora_ld_nc_u4(reinterpret_cast<const uint4*>(a_row + (inxt << 3)));
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        float2 af[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) af[q] = __bfloat1622float2(a2[q]);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (EXACT_M || m < M_eff) {
                const uint4 xv = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + (i << 3));
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 xf = __bfloat1622float2(x2[q]);
                    acc[m] = fmaf(xf.x, af[q].x, acc[m]);
                    acc[m] = fmaf(xf.y, af[q].y, acc[m]);
                }
            }
        }
    }

    __shared__ float smem[8][MAX_M];
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (EXACT_M || m < M_eff) {
            float v = acc[m];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) smem[warp][m] = v;
        }
    }
    ink_pdl_trigger();
    __syncthreads();
    if (warp == 0 && lane < M_eff) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += smem[w][lane];
        H_part[(static_cast<size_t>(sk) * M_eff + lane) * r + j] = sum;
    }
}

template <int MAX_M, int SK, bool EXACT_M = false>
__global__ void __launch_bounds__(128) ink_lora_up_add_vec8_sk_small_m(
    const float* __restrict__ H_part,
    const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y,
    const float* __restrict__ d_scale,
    float scale_imm,
    int M, int N, int r
) {
    const float sc = (d_scale != nullptr) ? *d_scale : scale_imm;
    if (sc == 0.0f) return;

    const int M_eff = EXACT_M ? MAX_M : M;
    const int tid = threadIdx.x;
    const int n_base = static_cast<int>(blockIdx.x) * 32;
    const int ln = tid >> 2;
    const int sub = tid & 3;
    const int n = n_base + ln;
    const uint16_t* b_row = (n < N) ? (B + static_cast<size_t>(n) * r) : nullptr;
    uint4 bv0 = (n < N && sub * 8 < r) ? ink_lora_ld_nc_u4(reinterpret_cast<const uint4*>(b_row + sub * 8)) : make_uint4(0u, 0u, 0u, 0u);

    __shared__ float sh[MAX_M][kLoraMaxRank];
    const int mr = M_eff * r;
    ink_pdl_wait();
    for (int idx = tid; idx < mr; idx += 128) {
        float s = 0.0f;
#pragma unroll
        for (int sk = 0; sk < SK; ++sk) s += H_part[static_cast<size_t>(sk) * mr + idx];
        sh[idx / r][idx % r] = s;
    }
    __syncthreads();

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if (n < N) {
        for (int j = sub * 8; j < r; j += 32) {
            const uint4 bv = (j == sub * 8) ? bv0 : ink_lora_ld_nc_u4(reinterpret_cast<const uint4*>(b_row + j));
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float bf[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f2 = __bfloat1622float2(b2[q]);
                bf[2 * q] = f2.x; bf[2 * q + 1] = f2.y;
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (EXACT_M || m < M_eff) {
                    const float* hm = &sh[m][j];
#pragma unroll
                    for (int q = 0; q < 8; ++q) acc[m] = fmaf(hm[q], bf[q], acc[m]);
                }
            }
        }
    }

    __shared__ float out_sh[MAX_M][32];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (EXACT_M || m < M_eff) {
            float v = acc[m];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (sub == 0) out_sh[m][ln] = v;
        }
    }
    ink_pdl_trigger();
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = n_base + lane;
    if (col < N) {
        for (int m = warp; m < M_eff; m += 4) {
            const float v = out_sh[m][lane];
            if (v != 0.0f) {
                const size_t y_idx = static_cast<size_t>(m) * N + col;
                const float yv = __bfloat162float(__ushort_as_bfloat16(Y[y_idx]));
                Y[y_idx] = __bfloat16_as_ushort(__float2bfloat16_rn(fmaf(sc, v, yv)));
            }
        }
    }
}

template <int MAX_M, int SK, bool EXACT_M = false>
__global__ void __launch_bounds__(256) ink_lora_down_4_sk_small_m(
    LoraProj4Args pa,
    float* __restrict__ H_part4,      // [4, SK, M, r]
    int M, int K, int r
) {
    const int p = static_cast<int>(blockIdx.y);
    const float sc = (pa.d_scale[p] != nullptr) ? *pa.d_scale[p] : pa.scale_imm[p];
    if (sc == 0.0f) return;
    const int j = static_cast<int>(blockIdx.x);
    const int sk = static_cast<int>(blockIdx.z);
    if (j >= r) return;

    const int tid = threadIdx.x;
    const uint16_t* X = pa.X[p];
    const uint16_t* a_row = pa.A[p] + static_cast<size_t>(j) * K;
    const int k8 = K >> 3;
    const int c_per = (k8 + SK - 1) / SK;
    const int i_beg = sk * c_per;
    const int i_end = min(k8, (sk + 1) * c_per);
    const int M_eff = EXACT_M ? MAX_M : M;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    int i = i_beg + tid;
    uint4 nav = (i < i_end) ? ink_lora_ld_nc_u4(reinterpret_cast<const uint4*>(a_row + (i << 3))) : make_uint4(0u, 0u, 0u, 0u);
    ink_pdl_wait();
    for (; i < i_end; i += 256) {
        const uint4 av = nav;
        const int inxt = i + 256;
        if (inxt < i_end) nav = ink_lora_ld_nc_u4(reinterpret_cast<const uint4*>(a_row + (inxt << 3)));
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        float2 af[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) af[q] = __bfloat1622float2(a2[q]);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (EXACT_M || m < M_eff) {
                const uint4 xv = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + (i << 3));
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float2 xf = __bfloat1622float2(x2[q]);
                    acc[m] = fmaf(xf.x, af[q].x, acc[m]);
                    acc[m] = fmaf(xf.y, af[q].y, acc[m]);
                }
            }
        }
    }

    __shared__ float smem[8][MAX_M];
    const int warp = tid >> 5;
    const int lane = tid & 31;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (EXACT_M || m < M_eff) {
            float v = acc[m];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
            if (lane == 0) smem[warp][m] = v;
        }
    }
    ink_pdl_trigger();
    __syncthreads();
    if (warp == 0 && lane < M_eff) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += smem[w][lane];
        H_part4[((static_cast<size_t>(p) * SK + sk) * M_eff + lane) * r + j] = sum;
    }
}

template <int MAX_M, int SK, bool EXACT_M = false>
__global__ void __launch_bounds__(128) ink_lora_up_add_4_compact_sk_small_m(
    const float* __restrict__ H_part4,
    LoraProj4Args pa,
    int M, int r
) {
    const int blk = static_cast<int>(blockIdx.x);
    int p = 0;
    if (blk >= pa.tile_off[2]) p = (blk >= pa.tile_off[3]) ? 3 : 2;
    else                       p = (blk >= pa.tile_off[1]) ? 1 : 0;
    const int n_base = (blk - pa.tile_off[p]) * 32;
    const int N = pa.N[p];
    if (n_base >= N) return;
    const float sc = (pa.d_scale[p] != nullptr) ? *pa.d_scale[p] : pa.scale_imm[p];
    if (sc == 0.0f) return;

    const int M_eff = EXACT_M ? MAX_M : M;
    const int tid = threadIdx.x;
    const int ln = tid >> 2;
    const int sub = tid & 3;
    const int n = n_base + ln;
    const uint16_t* b_row = (n < N) ? (pa.B[p] + static_cast<size_t>(n) * r) : nullptr;
    uint4 bv0 = (n < N && sub * 8 < r) ? ink_lora_ld_nc_u4(reinterpret_cast<const uint4*>(b_row + sub * 8)) : make_uint4(0u, 0u, 0u, 0u);

    __shared__ float sh[MAX_M][kLoraMaxRank];
    const int mr = M_eff * r;
    const float* Hp = H_part4 + static_cast<size_t>(p) * SK * mr;
    ink_pdl_wait();
    for (int idx = tid; idx < mr; idx += 128) {
        float s = 0.0f;
#pragma unroll
        for (int sk = 0; sk < SK; ++sk) s += Hp[static_cast<size_t>(sk) * mr + idx];
        sh[idx / r][idx % r] = s;
    }
    __syncthreads();

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if (n < N) {
        for (int j = sub * 8; j < r; j += 32) {
            const uint4 bv = (j == sub * 8) ? bv0 : ink_lora_ld_nc_u4(reinterpret_cast<const uint4*>(b_row + j));
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float bf[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f2 = __bfloat1622float2(b2[q]);
                bf[2 * q] = f2.x; bf[2 * q + 1] = f2.y;
            }
#pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (EXACT_M || m < M_eff) {
                    const float* hm = &sh[m][j];
#pragma unroll
                    for (int q = 0; q < 8; ++q) acc[m] = fmaf(hm[q], bf[q], acc[m]);
                }
            }
        }
    }

    __shared__ float out_sh[MAX_M][32];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (EXACT_M || m < M_eff) {
            float v = acc[m];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (sub == 0) out_sh[m][ln] = v;
        }
    }
    ink_pdl_trigger();
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = n_base + lane;
    if (col < N) {
        uint16_t* Y = pa.Y[p];
        for (int m = warp; m < M_eff; m += 4) {
            const float v = out_sh[m][lane];
            if (v != 0.0f) {
                const size_t y_idx = static_cast<size_t>(m) * N + col;
                const float yv = __bfloat162float(__ushort_as_bfloat16(Y[y_idx]));
                Y[y_idx] = __bfloat16_as_ushort(__float2bfloat16_rn(fmaf(sc, v, yv)));
            }
        }
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(256) ink_lora_down_4_small_m(
    const uint16_t* __restrict__ X,     // [M, K] BF16
    LoraProj4Args pa,
    float* __restrict__ H_mid4,         // [4, M, r] FP32
    int M, int K, int r
) {
    const int p = static_cast<int>(blockIdx.y);
    const float sc = (pa.d_scale[p] != nullptr) ? *pa.d_scale[p] : pa.scale_imm[p];
    if (sc == 0.0f) return;

    const int j = static_cast<int>(blockIdx.x);
    if (j >= r) return;
    const int tid = threadIdx.x;
    const uint16_t* a_row = pa.A[p] + static_cast<size_t>(j) * K;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int k8 = K >> 3;
    for (int i = tid; i < k8; i += 256) {
        uint4 av = *reinterpret_cast<const uint4*>(a_row + (i << 3));
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
        float af[8];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float2 f2 = __bfloat1622float2(a2[q]);
            af[2 * q]     = f2.x;
            af[2 * q + 1] = f2.y;
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                uint4 xv = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + (i << 3));
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float2 xf = __bfloat1622float2(x2[q]);
                    acc[m] = fmaf(xf.x, af[2 * q], acc[m]);
                    acc[m] = fmaf(xf.y, af[2 * q + 1], acc[m]);
                }
            }
        }
    }

    __shared__ float smem[8][MAX_M];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) smem[warp][m] = v;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < M) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += smem[w][lane];
        H_mid4[(static_cast<size_t>(p) * M + lane) * r + j] = sum;
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128) ink_lora_up_add_4_vec8_small_m(
    const float* __restrict__ H_mid4,
    LoraProj4Args pa,
    int M, int r
) {
    const int p = static_cast<int>(blockIdx.y);
    const int N = pa.N[p];
    const int n_base = static_cast<int>(blockIdx.x) * 32;
    if (n_base >= N) return;
    const float sc = (pa.d_scale[p] != nullptr) ? *pa.d_scale[p] : pa.scale_imm[p];
    if (sc == 0.0f) return;

    __shared__ float sh[MAX_M][kLoraMaxRank];
    const int tid = threadIdx.x;
    const float* H_mid = H_mid4 + static_cast<size_t>(p) * M * r;
    const int mr = M * r;
    for (int idx = tid; idx < mr; idx += 128) {
        sh[idx / r][idx % r] = H_mid[idx];
    }
    __syncthreads();

    const int ln = tid >> 2;
    const int sub = tid & 3;
    const int n = n_base + ln;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    if (n < N) {
        const uint16_t* b_row = pa.B[p] + static_cast<size_t>(n) * r;
        for (int j = sub * 8; j < r; j += 32) {
            uint4 bv = *reinterpret_cast<const uint4*>(b_row + j);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float bf[8];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 f2 = __bfloat1622float2(b2[q]);
                bf[2 * q]     = f2.x;
                bf[2 * q + 1] = f2.y;
            }
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const float* hm = &sh[m][j];
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        acc[m] = fmaf(hm[q], bf[q], acc[m]);
                    }
                }
            }
        }
    }

    __shared__ float out_sh[MAX_M][32];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (sub == 0) out_sh[m][ln] = v;
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = n_base + lane;
    if (col < N) {
        uint16_t* Y = pa.Y[p];
        for (int m = warp; m < M; m += 4) {
            float v = out_sh[m][lane];
            if (v != 0.0f) {
                size_t y_idx = static_cast<size_t>(m) * N + col;
                float yv = __bfloat162float(__ushort_as_bfloat16(Y[y_idx]));
                Y[y_idx] = __bfloat16_as_ushort(__float2bfloat16_rn(fmaf(sc, v, yv)));
            }
        }
    }
}

inline void ink_lora_residual_add(
    cublasHandle_t cublas,
    const uint16_t* d_x,
    const uint16_t* d_A,
    const uint16_t* d_B,
    uint16_t* d_y,
    float* d_h_f32,
    const float* d_scale,
    float scale_imm,
    int M, int N, int K, int r,
    cudaStream_t st,
    int h_cap_rows = 0
) {
    if (M <= 0 || r <= 0) return;
    if (r > kLoraMaxRank) {
        throw std::runtime_error("ink_lora_residual_add rank exceeds kLoraMaxRank (" + std::to_string(r) + ")");
    }
    if (M <= 8) {
        const bool vec8_a = ((K & 7) == 0) &&
                            ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(d_A) & 15u) == 0u);
        const bool vec8_b = ((r & 7) == 0) && ((reinterpret_cast<uintptr_t>(d_B) & 15u) == 0u);
        const int up_blocks_vec = (N + 31) / 32;
        const int up_blocks_ref = (N + 7) / 8;
        const bool sk4_ok = vec8_a && vec8_b && (h_cap_rows >= 4 * M) && (K >= 2048);
        if (sk4_ok) {
            dim3 g_dn(r, 4, 1);
            const bool use_pdl = ink_env_pdl_enabled();
            if (M == 1) {
                ink_launch_pdl(use_pdl, g_dn, dim3(256), 0, st, ink_lora_down_sk_small_m<1, 4, true>, d_x, d_A, d_h_f32, d_scale, scale_imm, M, K, r);
                ink_launch_pdl(use_pdl, dim3(up_blocks_vec), dim3(128), 0, st, ink_lora_up_add_vec8_sk_small_m<1, 4, true>, d_h_f32, d_B, d_y, d_scale, scale_imm, M, N, r);
            } else if (M <= 4) {
                ink_launch_pdl(use_pdl, g_dn, dim3(256), 0, st, ink_lora_down_sk_small_m<4, 4, false>, d_x, d_A, d_h_f32, d_scale, scale_imm, M, K, r);
                ink_launch_pdl(use_pdl, dim3(up_blocks_vec), dim3(128), 0, st, ink_lora_up_add_vec8_sk_small_m<4, 4, false>, d_h_f32, d_B, d_y, d_scale, scale_imm, M, N, r);
            } else if (M == 5) {
                ink_launch_pdl(use_pdl, g_dn, dim3(256), 0, st, ink_lora_down_sk_small_m<5, 4, true>, d_x, d_A, d_h_f32, d_scale, scale_imm, M, K, r);
                ink_launch_pdl(use_pdl, dim3(up_blocks_vec), dim3(128), 0, st, ink_lora_up_add_vec8_sk_small_m<5, 4, true>, d_h_f32, d_B, d_y, d_scale, scale_imm, M, N, r);
            } else if (M == 8) {
                ink_launch_pdl(use_pdl, g_dn, dim3(256), 0, st, ink_lora_down_sk_small_m<8, 4, true>, d_x, d_A, d_h_f32, d_scale, scale_imm, M, K, r);
                ink_launch_pdl(use_pdl, dim3(up_blocks_vec), dim3(128), 0, st, ink_lora_up_add_vec8_sk_small_m<8, 4, true>, d_h_f32, d_B, d_y, d_scale, scale_imm, M, N, r);
            } else {
                ink_launch_pdl(use_pdl, g_dn, dim3(256), 0, st, ink_lora_down_sk_small_m<8, 4, false>, d_x, d_A, d_h_f32, d_scale, scale_imm, M, K, r);
                ink_launch_pdl(use_pdl, dim3(up_blocks_vec), dim3(128), 0, st, ink_lora_up_add_vec8_sk_small_m<8, 4, false>, d_h_f32, d_B, d_y, d_scale, scale_imm, M, N, r);
            }
            return;
        }
        if (M == 1) {
            ink_lora_down_small_m<1><<<r, 256, 0, st>>>(d_x, d_A, d_h_f32, d_scale, scale_imm, M, K, r);
            if (vec8_b) ink_lora_up_add_vec8_small_m<1><<<up_blocks_vec, 128, 0, st>>>(d_h_f32, d_B, d_y, d_scale, scale_imm, M, N, r);
            else        ink_lora_up_add_small_m<1><<<up_blocks_ref, 256, 0, st>>>(d_h_f32, d_B, d_y, d_scale, scale_imm, M, N, r);
        } else if (M <= 4) {
            ink_lora_down_small_m<4><<<r, 256, 0, st>>>(d_x, d_A, d_h_f32, d_scale, scale_imm, M, K, r);
            if (vec8_b) ink_lora_up_add_vec8_small_m<4><<<up_blocks_vec, 128, 0, st>>>(d_h_f32, d_B, d_y, d_scale, scale_imm, M, N, r);
            else        ink_lora_up_add_small_m<4><<<up_blocks_ref, 256, 0, st>>>(d_h_f32, d_B, d_y, d_scale, scale_imm, M, N, r);
        } else {
            ink_lora_down_small_m<8><<<r, 256, 0, st>>>(d_x, d_A, d_h_f32, d_scale, scale_imm, M, K, r);
            if (vec8_b) ink_lora_up_add_vec8_small_m<8><<<up_blocks_vec, 128, 0, st>>>(d_h_f32, d_B, d_y, d_scale, scale_imm, M, N, r);
            else        ink_lora_up_add_small_m<8><<<up_blocks_ref, 256, 0, st>>>(d_h_f32, d_B, d_y, d_scale, scale_imm, M, N, r);
        }
        return;
    }

    // Prefill (M > 8): BOTH down (X[M,K] @ A[r,K]^T -> H[M,r] BF16) AND up-add (Y += scale * H @ B^T)
    // on Blackwell Tensor Cores via cuBLAS GemmEx (CUBLAS_COMPUTE_32F, beta=1.0 -> 15x faster than scalar kernel!)
    if (scale_imm == 0.0f) return;
    float alpha1 = 1.0f, beta0 = 0.0f, alpha_sc = scale_imm, beta1 = 1.0f;
    uint16_t* d_h_bf16 = reinterpret_cast<uint16_t*>(d_h_f32);
    cublasStatus_t cs = cublasSetStream(cublas, st);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasSetStream failed in ink_lora_residual_add");
    }
    cs = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        r, M, K,
        &alpha1,
        d_A, CUDA_R_16BF, K,
        d_x, CUDA_R_16BF, K,
        &beta0,
        d_h_bf16, CUDA_R_16BF, r,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasGemmEx(down) failed in ink_lora_residual_add: " + std::to_string(static_cast<int>(cs)));
    }
    cs = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, r,
        &alpha_sc,
        d_B, CUDA_R_16BF, r,
        d_h_bf16, CUDA_R_16BF, r,
        &beta1,
        d_y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasGemmEx(up) failed in ink_lora_residual_add: " + std::to_string(static_cast<int>(cs)));
    }
}

inline void ink_lora_residual_add_qkvg_fused(
    cublasHandle_t cublas,
    LoraProj4Args pa,
    float* d_h_f32,
    int M, int K, int r,
    int h_cap_rows,
    cudaStream_t st
) {
    if (M <= 0 || r <= 0) return;
    bool aligned = true;
    pa.tile_off[0] = 0;
    for (int p = 0; p < 4; ++p) {
        aligned = aligned && ((reinterpret_cast<uintptr_t>(pa.X[p]) & 15u) == 0u) &&
                  ((reinterpret_cast<uintptr_t>(pa.A[p]) & 15u) == 0u) &&
                  ((reinterpret_cast<uintptr_t>(pa.B[p]) & 15u) == 0u);
        pa.tile_off[p + 1] = pa.tile_off[p] + (pa.N[p] + 31) / 32;
    }
    const bool fused_ok = (M <= 8) && ((r & 7) == 0) && ((K & 7) == 0) && aligned && (h_cap_rows >= 4 * 2 * M);
    if (fused_ok) {
        dim3 g_dn(r, 4, 2);
        const int tot_tiles = pa.tile_off[4];
        const bool use_pdl = ink_env_pdl_enabled();
        if (M == 1) {
            ink_launch_pdl(use_pdl, g_dn, dim3(256), 0, st, ink_lora_down_4_sk_small_m<1, 2, true>, pa, d_h_f32, M, K, r);
            ink_launch_pdl(use_pdl, dim3(tot_tiles), dim3(128), 0, st, ink_lora_up_add_4_compact_sk_small_m<1, 2, true>, d_h_f32, pa, M, r);
        } else if (M <= 4) {
            ink_launch_pdl(use_pdl, g_dn, dim3(256), 0, st, ink_lora_down_4_sk_small_m<4, 2, false>, pa, d_h_f32, M, K, r);
            ink_launch_pdl(use_pdl, dim3(tot_tiles), dim3(128), 0, st, ink_lora_up_add_4_compact_sk_small_m<4, 2, false>, d_h_f32, pa, M, r);
        } else if (M == 5) {
            ink_launch_pdl(use_pdl, g_dn, dim3(256), 0, st, ink_lora_down_4_sk_small_m<5, 2, true>, pa, d_h_f32, M, K, r);
            ink_launch_pdl(use_pdl, dim3(tot_tiles), dim3(128), 0, st, ink_lora_up_add_4_compact_sk_small_m<5, 2, true>, d_h_f32, pa, M, r);
        } else if (M == 8) {
            ink_launch_pdl(use_pdl, g_dn, dim3(256), 0, st, ink_lora_down_4_sk_small_m<8, 2, true>, pa, d_h_f32, M, K, r);
            ink_launch_pdl(use_pdl, dim3(tot_tiles), dim3(128), 0, st, ink_lora_up_add_4_compact_sk_small_m<8, 2, true>, d_h_f32, pa, M, r);
        } else {
            ink_launch_pdl(use_pdl, g_dn, dim3(256), 0, st, ink_lora_down_4_sk_small_m<8, 2, false>, pa, d_h_f32, M, K, r);
            ink_launch_pdl(use_pdl, dim3(tot_tiles), dim3(128), 0, st, ink_lora_up_add_4_compact_sk_small_m<8, 2, false>, d_h_f32, pa, M, r);
        }
        return;
    }
    for (int p = 0; p < 4; ++p) {
        ink_lora_residual_add(cublas, pa.X[p], pa.A[p], pa.B[p], pa.Y[p], d_h_f32,
                              pa.d_scale[p], pa.scale_imm[p], M, pa.N[p], K, r, st, h_cap_rows);
    }
}

inline void ink_lora_residual_add_qkvg_local(
    cublasHandle_t cublas,
    const uint16_t* d_x,
    const LoraProj4Args& pa_in,
    float* d_h_f32,
    int M, int K, int r,
    cudaStream_t st
) {
    if (M <= 0 || r <= 0) return;
    LoraProj4Args pa = pa_in;
    for (int p = 0; p < 4; ++p) pa.X[p] = d_x;
    bool aligned = ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u);
    for (int p = 0; p < 4; ++p) {
        aligned = aligned && ((reinterpret_cast<uintptr_t>(pa.A[p]) & 15u) == 0u) &&
                  ((reinterpret_cast<uintptr_t>(pa.B[p]) & 15u) == 0u);
    }
    const bool fused_ok = (M <= 8) && ((r & 7) == 0) && ((K & 7) == 0) && aligned;
    if (fused_ok) {
        int max_n = std::max(std::max(pa.N[0], pa.N[1]), std::max(pa.N[2], pa.N[3]));
        dim3 g_dn(r, 4, 1);
        dim3 g_up((max_n + 31) / 32, 4, 1);
        if (M == 1) {
            ink_lora_down_4_small_m<1><<<g_dn, 256, 0, st>>>(d_x, pa, d_h_f32, M, K, r);
            ink_lora_up_add_4_vec8_small_m<1><<<g_up, 128, 0, st>>>(d_h_f32, pa, M, r);
        } else if (M <= 4) {
            ink_lora_down_4_small_m<4><<<g_dn, 256, 0, st>>>(d_x, pa, d_h_f32, M, K, r);
            ink_lora_up_add_4_vec8_small_m<4><<<g_up, 128, 0, st>>>(d_h_f32, pa, M, r);
        } else {
            ink_lora_down_4_small_m<8><<<g_dn, 256, 0, st>>>(d_x, pa, d_h_f32, M, K, r);
            ink_lora_up_add_4_vec8_small_m<8><<<g_up, 128, 0, st>>>(d_h_f32, pa, M, r);
        }
        return;
    }
    for (int p = 0; p < 4; ++p) {
        ink_lora_residual_add(cublas, d_x, pa.A[p], pa.B[p], pa.Y[p], d_h_f32,
                              pa.d_scale[p], pa.scale_imm[p], M, pa.N[p], K, r, st);
    }
}

#endif  // __CUDACC__

}  // namespace inkd
